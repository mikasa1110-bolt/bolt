/*
 * Copyright (c) ByteDance Ltd. and/or its affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "bolt/exec/bm/BmHashTable.h"
#include <algorithm>
#include <type_traits>
#include "bolt/common/base/tests/GTestUtils.h"
#include "bolt/common/memory/bm/file/tests/FileSegmentAllocatorTestUtil.h"
#include "bolt/common/testutil/TestValue.h"
#include "bolt/exec/bm/BmRowContainer.h"
#include "bolt/vector/tests/utils/VectorTestBase.h"

namespace bytedance::bolt::exec {
namespace {
static_assert(std::is_final_v<bm::BmHashTable>);
static_assert(std::is_base_of_v<BaseHashTable, bm::BmHashTable>);

class BmHashTableTest : public testing::Test,
                        public bolt::test::VectorTestBase {
 protected:
  static void SetUpTestSuite() {
    BOLT_TEST_VALUE_ENABLE();
    memory::MemoryManager::testingSetInstance({});
  }
  struct Fixture {
    std::shared_ptr<memory::MemoryPool> root;
    std::shared_ptr<memory::bm::BufferManager> manager;
    std::shared_ptr<bm::BmRowContainer> rows;
    std::vector<char*> addresses;

    bm::BmJoinBuildRows buildRows() const {
      std::vector<bm::BmRowSpan> spans;
      const uint32_t stride = rows ? rows->rowSize() : 0;
      for (char* row : addresses) {
        if (!spans.empty() && stride > 0 &&
            spans.back().base +
                    static_cast<size_t>(spans.back().count) * stride ==
                row) {
          ++spans.back().count;
        } else {
          spans.push_back(
              bm::BmRowSpan{.base = row, .count = 1, .stride = stride});
        }
      }
      return bm::BmJoinBuildRows{rows, std::move(spans)};
    }
  };
  Fixture makeRows(
      const RowVectorPtr& input,
      bool cached = false,
      folly::Range<const uint64_t*> hashes = {},
      bool hasNextRowPointer = true) {
    Fixture f;
    f.root = memory::memoryManager()->addRootPool(
        "bm-table", 64 << 20, memory::MemoryReclaimer::create());
    memory::bm::BufferManagerConfig config;
    config.poolName = f.root->name();
    config.spillStoreConfig.fileAllocatorConfig =
        memory::bm::test::ValidConfigWithDirectory(
            memory::bm::test::UniqueTempDir(f.root->name()));
    f.manager = memory::bm::BufferManager::Create(*f.root, std::move(config));
    f.rows = std::make_shared<bm::BmRowContainer>(
        std::vector<TypePtr>{input->childAt(0)->type(), BIGINT()},
        std::vector<bool>{true, false},
        1,
        f.manager,
        memory::bm::MemoryTag::kTesting,
        1024,
        1024,
        nullptr,
        0,
        hasNextRowPointer,
        true,
        cached);
    f.rows->appendBatch(input, bm::kDefaultPartition, &f.addresses, hashes);
    return f;
  }
  std::vector<std::unique_ptr<VectorHasher>> hashers(TypePtr type) {
    std::vector<std::unique_ptr<VectorHasher>> result;
    result.push_back(std::make_unique<VectorHasher>(type, 0));
    return result;
  }
  std::unique_ptr<bm::BmHashTable> direct(
      Fixture& f,
      TypePtr keyType,
      BaseHashTable::HashMode mode = BaseHashTable::HashMode::kHash,
      bool ignoreNullKeys = true,
      bool allowDuplicates = true) {
    return std::make_unique<bm::BmHashTable>(
        hashers(keyType),
        ignoreNullKeys,
        allowDuplicates,
        true,
        mode,
        1000,
        pool(),
        f.buildRows());
  }
  using Results = std::vector<std::pair<int32_t, std::optional<int64_t>>>;
  Results probe(bm::BmHashTable& table, const RowVectorPtr& input) {
    SelectivityVector rows(input->size());
    HashLookup lookup(table.hashers(), false);
    table.prepareForJoinProbe(lookup, input, rows, true);
    table.joinProbe(lookup);
    BaseHashTable::JoinResultIterator iter;
    iter.reset(lookup);
    Results result;
    while (!iter.atEnd()) {
      vector_size_t inputs[2];
      char* hits[2];
      auto n = table.listJoinResults(iter, true, {inputs, 2}, {hits, 2});
      BOLT_CHECK_GT(n, 0);
      auto values = BaseVector::create(BIGINT(), n, pool());
      table.extractJoinColumn(hits, n, 1, values);
      for (int i = 0; i < n; ++i) {
        result.emplace_back(
            inputs[i],
            values->isNullAt(i)
                ? std::nullopt
                : std::optional<int64_t>(
                      values->asFlatVector<int64_t>()->valueAt(i)));
      }
    }
    std::sort(result.begin(), result.end());
    return result;
  }
  void assertRetainedNullKeys(
      const VectorPtr& buildKeys,
      const VectorPtr& probeKeys) {
    for (auto mode :
         {BaseHashTable::HashMode::kHash,
          BaseHashTable::HashMode::kArray,
          BaseHashTable::HashMode::kNormalizedKey}) {
      for (bool ignoreNullKeys : {false, true}) {
        SCOPED_TRACE(BaseHashTable::modeString(mode));
        SCOPED_TRACE(ignoreNullKeys);
        auto f = makeRows(makeRowVector(
            {buildKeys, makeFlatVector<int64_t>({5, 10, 11, 20, 99})}));
        auto table = direct(f, buildKeys->type(), mode, ignoreNullKeys);
        ASSERT_EQ(mode, table->hashMode());
        EXPECT_EQ(
            (Results{{0, 5}, {1, 10}, {1, 11}, {2, 20}}),
            probe(*table, makeRowVector({probeKeys})));

        BaseHashTable::NullKeyRowsIterator nullIter;
        char* nullRows[2];
        ASSERT_EQ(1, table->listNullKeyRows(&nullIter, 2, nullRows));
        EXPECT_EQ(f.addresses.back(), nullRows[0]);
        EXPECT_EQ(0, table->listNullKeyRows(&nullIter, 2, nullRows));
        char* allRows[5];
        BaseHashTable::RowsIterator allIter;
        EXPECT_EQ(5, table->listAllRows(&allIter, 5, 0, allRows));
        table->setProbedFlag(f.addresses.data(), 4);
        BaseHashTable::RowsIterator unprobedIter;
        ASSERT_EQ(1, table->listNotProbedRows(&unprobedIter, 5, 0, allRows));
        EXPECT_EQ(f.addresses.back(), allRows[0]);
      }
    }
  }
  void assertNullDuplicatesAndProbed(
      const VectorPtr& buildKeys,
      const VectorPtr& probeKeys) {
    auto input =
        makeRowVector({buildKeys, makeFlatVector<int64_t>({10, 11, 20, 99})});
    auto probes = makeRowVector({probeKeys});
    auto f = makeRows(input);
    auto table = direct(f, buildKeys->type());
    EXPECT_EQ(
        (Results{{0, 10}, {0, 11}, {1, 20}, {2, std::nullopt}}),
        probe(*table, probes));
    char* matched[] = {f.addresses[0], f.addresses[1]};
    table->setProbedFlag(matched, 2);
    auto flags = BaseVector::create(BOOLEAN(), f.addresses.size(), pool());
    table->extractProbedFlags(
        f.addresses.data(), f.addresses.size(), false, false, flags);
    auto* flat = flags->asFlatVector<bool>();
    EXPECT_TRUE(flat->valueAt(0));
    EXPECT_TRUE(flat->valueAt(1));
    EXPECT_FALSE(flat->valueAt(2));
    EXPECT_FALSE(flat->valueAt(3));
  }
};

TEST_F(BmHashTableTest, fixedNullDuplicateAndProbed) {
  assertNullDuplicatesAndProbed(
      makeNullableFlatVector<int64_t>({1, 1, 2, std::nullopt}),
      makeNullableFlatVector<int64_t>({1, 2, 3, std::nullopt}));
}

TEST_F(BmHashTableTest, stringNullDuplicateAndProbed) {
  assertNullDuplicatesAndProbed(
      makeNullableFlatVector<std::string>(
          {"long-key-aaaaaaaaaaaa",
           "long-key-aaaaaaaaaaaa",
           "b",
           std::nullopt}),
      makeNullableFlatVector<std::string>(
          {"long-key-aaaaaaaaaaaa", "b", "missing", std::nullopt}));
}

TEST_F(BmHashTableTest, complexNullDuplicateAndProbed) {
  auto build = makeArrayVector<int64_t>({{1, 2}, {1, 2}, {3}, {}});
  auto probes = makeArrayVector<int64_t>({{1, 2}, {3}, {8}, {}});
  build->setNull(3, true);
  probes->setNull(3, true);
  assertNullDuplicatesAndProbed(build, probes);
}

TEST_F(BmHashTableTest, retainedNullKeyDoesNotMatchZero) {
  assertRetainedNullKeys(
      makeNullableFlatVector<int64_t>({0, 1, 1, 2, std::nullopt}),
      makeNullableFlatVector<int64_t>({0, 1, 2, std::nullopt}));
}

TEST_F(BmHashTableTest, retainedNullKeyDoesNotMatchEmptyString) {
  assertRetainedNullKeys(
      makeNullableFlatVector<std::string>({"", "a", "a", "b", std::nullopt}),
      makeNullableFlatVector<std::string>({"", "a", "b", std::nullopt}));
}

TEST_F(
    BmHashTableTest,
    nonInlineStringsAtBlockStartWorkInArrayAndNormalizedKey) {
  // First string is >12 bytes so it sits at offset 0 of the BM heap block with
  // no HashStringAllocator header preceding it.
  const std::string kFirst = "block-start-non-inline-string-0001";
  const std::string kSecond = "block-start-non-inline-string-0002";
  const std::string kThird = "block-start-non-inline-string-0003";
  const std::string kMissing = "block-start-non-inline-string-miss";

  for (auto mode :
       {BaseHashTable::HashMode::kArray,
        BaseHashTable::HashMode::kNormalizedKey}) {
    SCOPED_TRACE(BaseHashTable::modeString(mode));
    auto buildKeys = makeNullableFlatVector<std::string>(
        {kFirst, kFirst, kSecond, kThird, std::nullopt});
    auto probeKeys = makeNullableFlatVector<std::string>(
        {kFirst, kSecond, kThird, kMissing, std::nullopt});
    auto f = makeRows(makeRowVector(
        {buildKeys, makeFlatVector<int64_t>({10, 11, 20, 30, 99})}));
    auto table = direct(f, VARCHAR(), mode, /*ignoreNullKeys=*/false);
    ASSERT_EQ(mode, table->hashMode());
    EXPECT_EQ(4u, table->numDistinct());
    EXPECT_EQ(5u, table->numRows());
    // kArray/kNormalizedKey drop probe keys absent from the value-ID dictionary
    // during prepareForJoinProbe, so kMissing and null are not emitted.
    EXPECT_EQ(
        (Results{{0, 10}, {0, 11}, {1, 20}, {2, 30}}),
        probe(*table, makeRowVector({probeKeys})));

    BaseHashTable::NullKeyRowsIterator nullIter;
    char* nullRows[2];
    ASSERT_EQ(1, table->listNullKeyRows(&nullIter, 2, nullRows));
    EXPECT_EQ(f.addresses.back(), nullRows[0]);
  }
}

TEST_F(BmHashTableTest, numDistinctAndNumRowsTrackDuplicatesAccurately) {
  for (auto mode :
       {BaseHashTable::HashMode::kHash,
        BaseHashTable::HashMode::kArray,
        BaseHashTable::HashMode::kNormalizedKey}) {
    SCOPED_TRACE(BaseHashTable::modeString(mode));
    auto input = makeRowVector(
        {makeFlatVector<int64_t>({1, 1, 2, 2, 2, 3}),
         makeFlatVector<int64_t>({10, 11, 20, 21, 22, 30})});

    {
      auto f = makeRows(input, false, {}, /*hasNextRowPointer=*/true);
      auto table = direct(f, BIGINT(), mode, true, /*allowDuplicates=*/true);
      ASSERT_EQ(mode, table->hashMode());
      EXPECT_EQ(3u, table->numDistinct());
      EXPECT_EQ(6u, table->numRows());
      EXPECT_TRUE(table->hasDuplicateKeys());
    }

    {
      auto f = makeRows(input, false, {}, /*hasNextRowPointer=*/false);
      auto table = direct(f, BIGINT(), mode, true, /*allowDuplicates=*/false);
      ASSERT_EQ(mode, table->hashMode());
      EXPECT_EQ(3u, table->numDistinct());
      EXPECT_EQ(3u, table->numRows());
      EXPECT_FALSE(table->hasDuplicateKeys());
    }
  }
}

TEST_F(BmHashTableTest, cachedFullHashControlsPlacement) {
  auto input = makeRowVector(
      {makeFlatVector<int64_t>({1, 2}), makeFlatVector<int64_t>({10, 20})});
  const uint64_t incorrectHashes[] = {0, 0};
  auto f = makeRows(input, true, {incorrectHashes, 2});
  auto table = direct(f, BIGINT());
  auto results =
      probe(*table, makeRowVector({makeFlatVector<int64_t>({1, 2})}));
  EXPECT_EQ((Results{{0, std::nullopt}, {1, std::nullopt}}), results);
}

TEST_F(BmHashTableTest, largeSingleBigintRangeSelectsNormalizedKey) {
  constexpr vector_size_t kRangeSize = 20000;
  constexpr int64_t kMissingInRangeKey = 12345;
  std::vector<int64_t> keys;
  std::vector<int64_t> payloads;
  keys.reserve(kRangeSize + 3);
  payloads.reserve(kRangeSize + 3);
  for (int64_t k = 0; k < kRangeSize; ++k) {
    if (k == kMissingInRangeKey) {
      continue;
    }
    keys.push_back(k);
    payloads.push_back(k * 10);
  }
  for (int64_t dupKey : {int64_t{0}, int64_t{100}, int64_t{kRangeSize - 1}}) {
    keys.push_back(dupKey);
    payloads.push_back(dupKey * 10 + 1);
  }
  auto input = makeRowVector(
      {makeFlatVector<int64_t>(keys), makeFlatVector<int64_t>(payloads)});
  auto f = makeRows(input);
  auto table = direct(f, BIGINT(), BaseHashTable::HashMode::kNormalizedKey);
  ASSERT_EQ(BaseHashTable::HashMode::kNormalizedKey, table->hashMode());
  EXPECT_EQ(static_cast<uint64_t>(kRangeSize - 1), table->numDistinct());
  EXPECT_EQ(static_cast<uint64_t>(keys.size()), table->numRows());
  auto probes = makeRowVector({makeFlatVector<int64_t>(
      {0, 100, 12344, kRangeSize - 1, kMissingInRangeKey})});
  Results expected{
      {0, 0},
      {0, 1},
      {1, 1000},
      {1, 1001},
      {2, 123440},
      {3, (kRangeSize - 1) * 10},
      {3, (kRangeSize - 1) * 10 + 1},
      {4, std::nullopt}};
  EXPECT_EQ(expected, probe(*table, probes));
}

TEST_F(BmHashTableTest, multiColumnValueIdArrayFallback) {
  constexpr vector_size_t kNumRows = 1000;
  constexpr vector_size_t kNumStrings = 200;
  std::vector<std::string> strKeys;
  std::vector<int64_t> intKeys;
  std::vector<int64_t> payloads;
  strKeys.reserve(kNumRows);
  intKeys.reserve(kNumRows);
  payloads.reserve(kNumRows);
  for (vector_size_t i = 0; i < kNumRows; ++i) {
    strKeys.push_back(fmt::format("long-key-{:06d}", i % kNumStrings));
    intKeys.push_back(static_cast<int64_t>(i) * 19);
    payloads.push_back(static_cast<int64_t>(i) * 10);
  }
  auto input = makeRowVector({
      makeFlatVector<std::string>(strKeys),
      makeFlatVector<int64_t>(intKeys),
      makeFlatVector<int64_t>(payloads),
  });

  Fixture f;
  f.root = memory::memoryManager()->addRootPool(
      "bm-table-multicolumn-array",
      64 << 20,
      memory::MemoryReclaimer::create());
  memory::bm::BufferManagerConfig config;
  config.poolName = f.root->name();
  config.spillStoreConfig.fileAllocatorConfig =
      memory::bm::test::ValidConfigWithDirectory(
          memory::bm::test::UniqueTempDir(f.root->name()));
  f.manager = memory::bm::BufferManager::Create(*f.root, std::move(config));
  f.rows = std::make_shared<bm::BmRowContainer>(
      std::vector<TypePtr>{VARCHAR(), BIGINT(), BIGINT()},
      std::vector<bool>{false, false, false},
      2,
      f.manager,
      memory::bm::MemoryTag::kTesting,
      4096,
      4096,
      nullptr,
      0,
      /*hasNextRowPointer=*/true,
      /*hasProbedFlag=*/true,
      /*hasCachedHash=*/false);
  f.rows->appendBatch(input, bm::kDefaultPartition, &f.addresses, {});

  std::vector<std::unique_ptr<VectorHasher>> tableHashers;
  tableHashers.push_back(std::make_unique<VectorHasher>(VARCHAR(), 0));
  tableHashers.push_back(std::make_unique<VectorHasher>(BIGINT(), 1));
  auto table = std::make_unique<bm::BmHashTable>(
      std::move(tableHashers),
      /*ignoreNullKeys=*/true,
      /*allowDuplicates=*/true,
      /*trackProbed=*/true,
      BaseHashTable::HashMode::kArray,
      kNumRows,
      pool(),
      f.buildRows());

  ASSERT_EQ(BaseHashTable::HashMode::kArray, table->hashMode());
  EXPECT_EQ(static_cast<uint64_t>(kNumRows), table->numDistinct());
  EXPECT_EQ(static_cast<uint64_t>(kNumRows), table->numRows());

  auto probeInput = makeRowVector({
      makeFlatVector<std::string>({
          "long-key-000000",
          "long-key-000001",
          "long-key-000199",
          "long-key-000000",
          "long-key-999999",
      }),
      makeFlatVector<int64_t>({
          0,
          19,
          static_cast<int64_t>(kNumRows - 1) * 19,
          19,
          0,
      }),
  });
  SelectivityVector rows(probeInput->size());
  HashLookup lookup(table->hashers(), false);
  table->prepareForJoinProbe(lookup, probeInput, rows, true);
  table->joinProbe(lookup);
  BaseHashTable::JoinResultIterator iter;
  iter.reset(lookup);
  Results result;
  while (!iter.atEnd()) {
    vector_size_t inputs[2];
    char* hits[2];
    auto n = table->listJoinResults(iter, true, {inputs, 2}, {hits, 2});
    BOLT_CHECK_GT(n, 0);
    auto values = BaseVector::create(BIGINT(), n, pool());
    table->extractJoinColumn(hits, n, 2, values);
    for (int i = 0; i < n; ++i) {
      result.emplace_back(
          inputs[i],
          values->isNullAt(i)
              ? std::nullopt
              : std::optional<int64_t>(
                    values->asFlatVector<int64_t>()->valueAt(i)));
    }
  }
  std::sort(result.begin(), result.end());
  EXPECT_EQ(
      (Results{
          {0, 0},
          {1, 10},
          {2, static_cast<int64_t>(kNumRows - 1) * 10},
          {3, std::nullopt}}),
      result);
}

TEST(BmHashTableAdmissionTest, estimateBmJoinTableDirectoryBytes) {
  constexpr uint64_t kPageSize = memory::AllocationTraits::kPageSize;
  constexpr uint64_t kSlotSize = sizeof(char*);

  EXPECT_EQ(
      bm::BmHashTable::estimateBmJoinTableDirectoryBytes(0),
      bits::roundUp(uint64_t{2048} * kSlotSize, kPageSize));
  EXPECT_EQ(
      bm::BmHashTable::estimateBmJoinTableDirectoryBytes(1),
      bits::roundUp(uint64_t{2048} * kSlotSize, kPageSize));
  EXPECT_EQ(
      bm::BmHashTable::estimateBmJoinTableDirectoryBytes(1792),
      bits::roundUp(uint64_t{2048} * kSlotSize, kPageSize));
  EXPECT_EQ(
      bm::BmHashTable::estimateBmJoinTableDirectoryBytes(1793),
      bits::roundUp(uint64_t{4096} * kSlotSize, kPageSize));
  constexpr uint64_t kLargeSlots = uint64_t{1} << 24;
  constexpr uint64_t kLargeThreshold = kLargeSlots - kLargeSlots / 8;
  EXPECT_EQ(
      bm::BmHashTable::estimateBmJoinTableDirectoryBytes(uint64_t{1} << 23),
      bits::roundUp(kLargeSlots * kSlotSize, kPageSize));
  EXPECT_EQ(
      bm::BmHashTable::estimateBmJoinTableDirectoryBytes(kLargeThreshold),
      bits::roundUp(kLargeSlots * kSlotSize, kPageSize));
  EXPECT_EQ(
      bm::BmHashTable::estimateBmJoinTableDirectoryBytes(kLargeThreshold + 1),
      bits::roundUp(kLargeSlots * 2 * kSlotSize, kPageSize));

  EXPECT_THROW(
      bm::BmHashTable::estimateBmJoinTableDirectoryBytes(
          std::numeric_limits<uint64_t>::max()),
      BoltException);
  EXPECT_THROW(
      bm::BmHashTable::estimateBmJoinTableDirectoryBytes(
          (uint64_t{1} << 62) + 1),
      BoltException);
}

TEST(
    BmHashTableAdmissionTest,
    admissionEstimateIncludesRowPointersHashesAndModeGuard) {
  constexpr uint64_t kPageSize = memory::AllocationTraits::kPageSize;
  const auto arrayBytes = BaseHashTable::kArrayHashMaxSize * sizeof(void*);
  for (const auto rows : {uint64_t{0}, uint64_t{1}, uint64_t{1} << 22}) {
    const auto estimate =
        bm::BmHashTable::estimateBmJoinTableAdmission(rows, 17, 3);
    EXPECT_EQ(
        bm::BmHashTable::estimateBmJoinTableDirectoryBytes(rows),
        estimate.genericDirectoryBytes);
    EXPECT_EQ(arrayBytes, estimate.arrayDirectoryBytes);
    EXPECT_EQ(
        std::max(estimate.genericDirectoryBytes, arrayBytes),
        estimate.directoryBytes);
    EXPECT_EQ(51, estimate.outputHeadroomBytes);
    const uint64_t hashBatchRows =
        std::min<uint64_t>(rows, bm::BmHashTable::kBuildHashBatchSize);
    const uint64_t expectedHashScratch = rows == 0
        ? uint64_t{0}
        : bits::nextPowerOfTwo(
              hashBatchRows * sizeof(uint64_t) + 2 * simd::kPadding);
    EXPECT_EQ(0, estimate.rowPointerBytes);
    EXPECT_EQ(expectedHashScratch, estimate.buildHashScratchBytes);
    EXPECT_EQ(
        bits::roundUp(
            estimate.directoryBytes + 51 + expectedHashScratch, kPageSize),
        estimate.reservationBytes);
    EXPECT_EQ(0, estimate.reservationBytes % kPageSize);

    const auto hashOnly = bm::BmHashTable::estimateBmJoinTableAdmission(
        rows, 17, 3, BaseHashTable::HashMode::kHash);
    EXPECT_EQ(0, hashOnly.arrayDirectoryBytes);
    EXPECT_EQ(hashOnly.genericDirectoryBytes, hashOnly.directoryBytes);
    EXPECT_EQ(0, hashOnly.rowPointerBytes);
    EXPECT_EQ(expectedHashScratch, hashOnly.buildHashScratchBytes);
    EXPECT_EQ(
        bits::roundUp(
            hashOnly.genericDirectoryBytes + 51 + expectedHashScratch,
            kPageSize),
        hashOnly.reservationBytes);
  }

  const auto max = std::numeric_limits<uint64_t>::max();
  EXPECT_THROW(
      bm::BmHashTable::estimateBmJoinTableAdmission(max, 0, 0), BoltException);
  EXPECT_THROW(
      bm::BmHashTable::estimateBmJoinTableAdmission(1, max, 2), BoltException);
  EXPECT_THROW(
      bm::BmHashTable::estimateBmJoinTableAdmission(1, max, 1), BoltException);
  EXPECT_THROW(
      bm::BmHashTable::estimateBmJoinTableAdmission(1, max - arrayBytes, 1),
      BoltException);
}

TEST_F(BmHashTableTest, rebuildHashTableTracksTemporaryHashesInPool) {
  constexpr vector_size_t kNumRows = 10000;
  std::vector<int64_t> keys(kNumRows);
  std::vector<int64_t> payloads(kNumRows);
  for (vector_size_t i = 0; i < kNumRows; ++i) {
    keys[i] = i;
    payloads[i] = static_cast<int64_t>(i) * 10;
  }
  auto input = makeRowVector(
      {makeFlatVector<int64_t>(keys), makeFlatVector<int64_t>(payloads)});
  auto f = makeRows(input);
  auto tablePool = f.root->addLeafChild("bm-table-hashes-pool");
  std::vector<std::unique_ptr<VectorHasher>> hashers;
  hashers.push_back(std::make_unique<VectorHasher>(BIGINT(), 0));
  auto table = bm::createHashTableForJoinRows<true>(
      std::move(hashers),
      {BIGINT()},
      /*allowDuplicates=*/true,
      /*hasProbedFlag=*/true,
      BaseHashTable::HashMode::kHash,
      /*minTableSizeForParallelJoinBuild=*/0,
      tablePool.get(),
      f.buildRows());

  const uint64_t batchedHashScratch = bits::nextPowerOfTwo(
      bm::BmHashTable::kBuildHashBatchSize * sizeof(uint64_t) +
      2 * simd::kPadding);
  const uint64_t unbatchedHashScratch =
      bits::nextPowerOfTwo(kNumRows * sizeof(uint64_t) + 2 * simd::kPadding);
  EXPECT_GE(
      static_cast<uint64_t>(tablePool->peakBytes()),
      static_cast<uint64_t>(tablePool->currentBytes()) + batchedHashScratch);
  EXPECT_LT(
      static_cast<uint64_t>(tablePool->peakBytes()),
      static_cast<uint64_t>(tablePool->currentBytes()) + unbatchedHashScratch);
  EXPECT_EQ(kNumRows, table->numDistinct());
}

TEST_F(
    BmHashTableTest,
    arrayModeDowngradesGracefullyWhenPoolCannotAffordArrayTable) {
  // Subcase 1: range array directory (40 KiB) exceeds generic directory
  // (16 KiB) and maybeReserve rounds up to 8 MiB, exceeding the 4 MiB pool cap.
  {
    constexpr vector_size_t kNumRows = 500;
    std::vector<int64_t> keys(kNumRows);
    std::vector<int64_t> payloads(kNumRows);
    for (vector_size_t i = 0; i < kNumRows; ++i) {
      keys[i] = static_cast<int64_t>(i) * 10;
      payloads[i] = static_cast<int64_t>(i) * 100;
    }
    auto f = makeRows(makeRowVector(
        {makeFlatVector<int64_t>(keys), makeFlatVector<int64_t>(payloads)}));
    auto tightRoot = memory::memoryManager()->addRootPool(
        "bm-array-downgrade-1", 4ULL << 20, memory::MemoryReclaimer::create());
    auto tightLeaf = tightRoot->addLeafChild("bm-array-downgrade-leaf-1");

    std::vector<std::unique_ptr<VectorHasher>> tableHashers;
    tableHashers.push_back(std::make_unique<VectorHasher>(BIGINT(), 0));
    auto table = std::make_unique<bm::BmHashTable>(
        std::move(tableHashers),
        /*ignoreNullKeys=*/true,
        /*allowDuplicates=*/true,
        /*hasProbedFlag=*/true,
        BaseHashTable::HashMode::kArray,
        kNumRows,
        tightLeaf.get(),
        f.buildRows());

    ASSERT_EQ(BaseHashTable::HashMode::kNormalizedKey, table->hashMode());
    EXPECT_EQ(kNumRows, table->numDistinct());
    auto probes = makeRowVector({makeFlatVector<int64_t>({0, 10, 4990, 5})});
    EXPECT_EQ(
        (Results{{0, 0}, {1, 100}, {2, 49900}, {3, std::nullopt}}),
        probe(*table, probes));
    table.reset();
    EXPECT_EQ(0, tightLeaf->currentBytes());
    EXPECT_EQ(0, tightLeaf->reservedBytes());
  }

  // Subcase 2: Branch 1 (rangesWithReserve = 1'000'001) fails affordability
  // without mutating hashers_, so Branch 2 selects compact value-ID kArray.
  {
    auto f = makeRows(makeRowVector(
        {makeFlatVector<int64_t>({0, 1'000'000}),
         makeFlatVector<int64_t>({11, 22})}));
    auto tightRoot = memory::memoryManager()->addRootPool(
        "bm-array-downgrade-2", 4ULL << 20, memory::MemoryReclaimer::create());
    auto tightLeaf = tightRoot->addLeafChild("bm-array-downgrade-leaf-2");

    std::vector<std::unique_ptr<VectorHasher>> tableHashers;
    tableHashers.push_back(std::make_unique<VectorHasher>(BIGINT(), 0));
    auto table = std::make_unique<bm::BmHashTable>(
        std::move(tableHashers),
        /*ignoreNullKeys=*/true,
        /*allowDuplicates=*/true,
        /*hasProbedFlag=*/true,
        BaseHashTable::HashMode::kArray,
        100,
        tightLeaf.get(),
        f.buildRows());

    ASSERT_EQ(BaseHashTable::HashMode::kArray, table->hashMode());
    EXPECT_EQ(2u, table->numDistinct());
    auto probes =
        makeRowVector({makeFlatVector<int64_t>({0, 500'000, 1'000'000})});
    // prepareForJoinProbe drops probe keys absent from the value-ID dictionary
    // in kArray mode, so only matching rows 0 and 2 are returned.
    EXPECT_EQ((Results{{0, 11}, {2, 22}}), probe(*table, probes));
    table.reset();
    EXPECT_EQ(0, tightLeaf->currentBytes());
    EXPECT_EQ(0, tightLeaf->reservedBytes());
  }
}

TEST_F(
    BmHashTableTest,
    hashersAlreadyAnalyzedAndIndependentMultiKeyFilterPreservation) {
  // Key 0 has 10 small distinct BIGINTs; key 1 carries >1 MiB of distinct long
  // strings so its VectorHasher hits both rangeOverflow_ and distinctOverflow_.
  constexpr vector_size_t kNumRows = 2000;
  std::vector<int64_t> intKeys(kNumRows);
  std::vector<std::string> strKeys;
  std::vector<int64_t> payloads(kNumRows);
  strKeys.reserve(kNumRows);
  for (vector_size_t i = 0; i < kNumRows; ++i) {
    intKeys[i] = i % 10;
    strKeys.push_back(
        fmt::format("overflow-key-{:06d}-{}", i, std::string(600, 'x')));
    payloads[i] = static_cast<int64_t>(i);
  }
  auto input = makeRowVector({
      makeFlatVector<int64_t>(intKeys),
      makeFlatVector<std::string>(strKeys),
      makeFlatVector<int64_t>(payloads),
  });

  Fixture f;
  f.root = memory::memoryManager()->addRootPool(
      "bm-table-analyzed-hashers", 64 << 20, memory::MemoryReclaimer::create());
  memory::bm::BufferManagerConfig config;
  config.poolName = f.root->name();
  config.spillStoreConfig.fileAllocatorConfig =
      memory::bm::test::ValidConfigWithDirectory(
          memory::bm::test::UniqueTempDir(f.root->name()));
  f.manager = memory::bm::BufferManager::Create(*f.root, std::move(config));
  f.rows = std::make_shared<bm::BmRowContainer>(
      std::vector<TypePtr>{BIGINT(), VARCHAR(), BIGINT()},
      std::vector<bool>{false, false, false},
      2,
      f.manager,
      memory::bm::MemoryTag::kTesting,
      4096,
      65536,
      nullptr,
      0,
      /*hasNextRowPointer=*/true,
      /*hasProbedFlag=*/true,
      /*hasCachedHash=*/false);
  f.rows->appendBatch(input, bm::kDefaultPartition, &f.addresses, {});

  std::vector<std::unique_ptr<VectorHasher>> tableHashers;
  tableHashers.push_back(std::make_unique<VectorHasher>(BIGINT(), 0));
  tableHashers.push_back(std::make_unique<VectorHasher>(VARCHAR(), 1));
  SelectivityVector allRows(kNumRows, true);
  raw_vector<uint64_t> scratch(kNumRows);
  for (size_t k = 0; k < tableHashers.size(); ++k) {
    tableHashers[k]->decode(*input->childAt(k), allRows);
    if (VectorHasher::typeKindSupportsValueIds(tableHashers[k]->typeKind()) &&
        tableHashers[k]->mayUseValueIds()) {
      tableHashers[k]->computeValueIds(allRows, scratch);
    }
  }
  EXPECT_TRUE(tableHashers[0]->mayUseValueIds());
  EXPECT_FALSE(tableHashers[1]->mayUseValueIds());

  auto table = std::make_unique<bm::BmHashTable>(
      std::move(tableHashers),
      /*ignoreNullKeys=*/true,
      /*allowDuplicates=*/true,
      /*hasProbedFlag=*/true,
      BaseHashTable::HashMode::kArray,
      kNumRows,
      pool(),
      f.buildRows(),
      /*hashersAlreadyAnalyzed=*/true);

  ASSERT_EQ(BaseHashTable::HashMode::kHash, table->hashMode());
  EXPECT_NE(nullptr, table->hashers()[0]->getFilter(false));
  EXPECT_EQ(kNumRows, table->numDistinct());

  auto probeInput = makeRowVector({
      makeFlatVector<int64_t>({0, 5, 9, 42}),
      makeFlatVector<std::string>(
          {strKeys[0], strKeys[5], strKeys[1999], strKeys[0]}),
  });
  SelectivityVector probeRows(probeInput->size());
  HashLookup lookup(table->hashers(), false);
  table->prepareForJoinProbe(lookup, probeInput, probeRows, true);
  table->joinProbe(lookup);
  BaseHashTable::JoinResultIterator iter;
  iter.reset(lookup);
  Results result;
  while (!iter.atEnd()) {
    vector_size_t inputs[4];
    char* hits[4];
    auto n = table->listJoinResults(iter, true, {inputs, 4}, {hits, 4});
    BOLT_CHECK_GT(n, 0);
    auto values = BaseVector::create(BIGINT(), n, pool());
    table->extractJoinColumn(hits, n, 2, values);
    for (int i = 0; i < n; ++i) {
      result.emplace_back(
          inputs[i],
          values->isNullAt(i)
              ? std::nullopt
              : std::optional<int64_t>(
                    values->asFlatVector<int64_t>()->valueAt(i)));
    }
  }
  std::sort(result.begin(), result.end());
  EXPECT_EQ((Results{{0, 0}, {1, 5}, {2, 1999}, {3, std::nullopt}}), result);
}

TEST_F(BmHashTableTest, exactSizeFalseReusesStringBuffersOnExtract) {
  constexpr vector_size_t kNumRows = 200;
  std::vector<int64_t> keys(kNumRows);
  std::vector<std::string> vals;
  vals.reserve(kNumRows);
  for (vector_size_t i = 0; i < kNumRows; ++i) {
    keys[i] = i;
    vals.push_back(fmt::format(
        "non-inline-value-{:04d}-{}", i, std::string(48, 'a' + (i % 26))));
  }
  auto input = makeRowVector({
      makeFlatVector<int64_t>(keys),
      makeFlatVector<std::string>(vals),
  });

  Fixture f;
  f.root = memory::memoryManager()->addRootPool(
      "bm-table-exactsize-false", 64 << 20, memory::MemoryReclaimer::create());
  memory::bm::BufferManagerConfig config;
  config.poolName = f.root->name();
  config.spillStoreConfig.fileAllocatorConfig =
      memory::bm::test::ValidConfigWithDirectory(
          memory::bm::test::UniqueTempDir(f.root->name()));
  f.manager = memory::bm::BufferManager::Create(*f.root, std::move(config));
  f.rows = std::make_shared<bm::BmRowContainer>(
      std::vector<TypePtr>{BIGINT(), VARCHAR()},
      std::vector<bool>{false, false},
      1,
      f.manager,
      memory::bm::MemoryTag::kTesting,
      4096,
      4096,
      nullptr,
      0,
      /*hasNextRowPointer=*/true,
      /*hasProbedFlag=*/true,
      /*hasCachedHash=*/false);
  f.rows->appendBatch(input, bm::kDefaultPartition, &f.addresses, {});

  auto table = direct(f, BIGINT(), BaseHashTable::HashMode::kHash, true, true);
  auto outJoin = BaseVector::create(VARCHAR(), kNumRows, pool());
  auto outCol = BaseVector::create(VARCHAR(), kNumRows, pool());
  table->extractJoinColumn(f.addresses.data(), kNumRows, 1, outJoin);
  table->extractColumn(
      folly::Range<char* const*>(f.addresses.data(), f.addresses.size()),
      1,
      outCol);
  // Release source BM storage to prove extracted strings own their 32 KiB
  // copied pages.
  table.reset();
  f.rows.reset();
  f.manager.reset();

  for (const auto& out : {outJoin, outCol}) {
    auto* flat = out->asFlatVector<StringView>();
    ASSERT_NE(nullptr, flat);
    EXPECT_LT(flat->stringBuffers().size(), static_cast<size_t>(kNumRows));
    for (vector_size_t i = 0; i < kNumRows; ++i) {
      EXPECT_EQ(vals[i], flat->valueAt(i).str());
    }
  }
}

#ifndef NDEBUG
TEST_F(
    BmHashTableTest,
    arrayComputeHashesFallbackToHashResetsDirtyNextPointers) {
  constexpr vector_size_t kNumRows = bm::BmHashTable::kBuildHashBatchSize + 10;
  std::vector<int64_t> keys(kNumRows);
  std::vector<int64_t> payloads(kNumRows);
  for (vector_size_t i = 0; i < kNumRows; ++i) {
    keys[i] = i % 50;
    payloads[i] = static_cast<int64_t>(i);
  }
  auto input = makeRowVector(
      {makeFlatVector<int64_t>(keys), makeFlatVector<int64_t>(payloads)});

  for (int failOnCall : {1, 2}) {
    SCOPED_TRACE(fmt::format("failOnCall={}", failOnCall));
    auto f = makeRows(input);
    const auto nextOffset = f.rows->layout().nextRowPointerOffset();
    const uintptr_t kSentinel = 0xdeadbeefULL;
    for (auto* row : f.addresses) {
      std::memcpy(row + nextOffset, &kSentinel, sizeof(kSentinel));
    }

    int callCount = 0;
    std::unique_ptr<bm::BmHashTable> table;
    {
      SCOPED_TESTVALUE_SET(
          "bytedance::bolt::exec::BmHashTable::computeValueIdsForRows",
          std::function<void(bool*)>([&](bool* forceFailure) {
            if (++callCount == failOnCall) {
              *forceFailure = true;
            }
          }));
      table = direct(f, BIGINT(), BaseHashTable::HashMode::kArray, true, true);
    }
    EXPECT_GE(callCount, failOnCall);
    ASSERT_EQ(BaseHashTable::HashMode::kHash, table->hashMode());
    EXPECT_EQ(50u, table->numDistinct());
    EXPECT_EQ(static_cast<uint64_t>(kNumRows), table->numRows());

    auto probeInput = makeRowVector({makeFlatVector<int64_t>({0, 1, 49, 999})});
    auto got = probe(*table, probeInput);
    Results expected;
    for (vector_size_t i = 0; i < kNumRows; ++i) {
      if (keys[i] == 0) {
        expected.emplace_back(0, i);
      } else if (keys[i] == 1) {
        expected.emplace_back(1, i);
      } else if (keys[i] == 49) {
        expected.emplace_back(2, i);
      }
    }
    expected.emplace_back(3, std::nullopt);
    std::sort(expected.begin(), expected.end());
    EXPECT_EQ(expected, got);
  }
}
#endif

TEST_F(BmHashTableTest, kWayInterleavedDuplicateChainWalkAndNoDupFastPath) {
  // 1. Unique-keys fast path (!hasDuplicates_.check() with
  // allowDuplicates=true)
  {
    auto f = makeRows(makeRowVector({
        makeFlatVector<int64_t>({10, 20, 30, 40}),
        makeFlatVector<int64_t>({100, 200, 300, 400}),
    }));
    auto table =
        direct(f, BIGINT(), BaseHashTable::HashMode::kHash, true, true);
    ASSERT_FALSE(table->hasDuplicateKeys());

    auto probeVec =
        makeRowVector({makeFlatVector<int64_t>({99, 20, 88, 40, 77})});
    auto matchFlags = makeFlatVector<bool>({true, false, false, false, true});

    for (bool includeMisses : {false, true}) {
      for (bool useFlags : {false, true}) {
        for (int32_t batchCap : {1, 2, 5, 16}) {
          SelectivityVector rows(probeVec->size());
          HashLookup lookup(table->hashers(), false);
          table->prepareForJoinProbe(lookup, probeVec, rows, true);
          table->joinProbe(lookup);

          BaseHashTable::JoinResultIterator iter;
          iter.reset(lookup);
          Results got;
          std::vector<vector_size_t> outInputs(batchCap);
          std::vector<char*> outHits(batchCap);
          while (!iter.atEnd()) {
            const auto n = table->listJoinResults(
                iter,
                includeMisses,
                {outInputs.data(), static_cast<size_t>(batchCap)},
                {outHits.data(), static_cast<size_t>(batchCap)},
                useFlags ? matchFlags.get() : nullptr);
            if (n == 0) {
              EXPECT_TRUE(iter.atEnd());
              break;
            }
            auto vals = BaseVector::create(BIGINT(), n, pool());
            table->extractJoinColumn(outHits.data(), n, 1, vals);
            for (int32_t i = 0; i < n; ++i) {
              got.emplace_back(
                  outInputs[i],
                  vals->isNullAt(i)
                      ? std::nullopt
                      : std::optional<int64_t>(
                            vals->asFlatVector<int64_t>()->valueAt(i)));
            }
          }
          Results expected;
          if (includeMisses && !useFlags) {
            expected.emplace_back(0, std::nullopt);
          }
          expected.emplace_back(1, 200);
          if (includeMisses) {
            expected.emplace_back(2, std::nullopt);
          }
          expected.emplace_back(3, 400);
          if (includeMisses && !useFlags) {
            expected.emplace_back(4, std::nullopt);
          }
          EXPECT_EQ(expected, got);
        }
      }
    }
  }

  // 2. K-way (8x8) duplicate chain walker across mixed chain lengths (0..25),
  //    multi-chunk row blocks, arbitrary output batch splits, matchFlags, and
  //    mid-stream iter.reset(lookup) restart.
  const std::vector<int32_t> chainLengths = {
      0, 1, 3, 0, 8, 9, 25, 2, 0, 1, 17, 4, 0, 12, 1, 6, 0, 0};
  std::vector<int64_t> buildKeys;
  std::vector<int64_t> buildPayloads;
  std::vector<std::vector<int64_t>> expectedByKey(chainLengths.size());
  int64_t nextPayload = 1000;
  // Interleave build rows across keys so duplicate chains jump across 1 KiB
  // chunks.
  int32_t maxLen = 25;
  for (int32_t step = 0; step < maxLen; ++step) {
    for (size_t k = 0; k < chainLengths.size(); ++k) {
      if (step < chainLengths[k]) {
        buildKeys.push_back(static_cast<int64_t>(k * 10));
        buildPayloads.push_back(nextPayload);
        expectedByKey[k].push_back(nextPayload);
        ++nextPayload;
      }
    }
  }

  auto buildInput = makeRowVector({
      makeFlatVector<int64_t>(buildKeys),
      makeFlatVector<int64_t>(buildPayloads),
  });
  std::vector<int64_t> probeKeys(chainLengths.size());
  std::vector<bool> flagBits(chainLengths.size(), false);
  for (size_t k = 0; k < chainLengths.size(); ++k) {
    probeKeys[k] = static_cast<int64_t>(k * 10);
    flagBits[k] = (k % 2 == 0);
  }
  auto probeInput = makeRowVector({makeFlatVector<int64_t>(probeKeys)});
  auto matchFlags = makeFlatVector<bool>(flagBits);

  for (auto mode :
       {BaseHashTable::HashMode::kHash, BaseHashTable::HashMode::kArray}) {
    SCOPED_TRACE(BaseHashTable::modeString(mode));
    auto f = makeRows(buildInput);
    auto table = direct(f, BIGINT(), mode, true, true);
    ASSERT_TRUE(table->hasDuplicateKeys());

    SelectivityVector rows(probeInput->size());
    HashLookup lookup(table->hashers(), false);
    table->prepareForJoinProbe(lookup, probeInput, rows, true);
    table->joinProbe(lookup);

    BaseHashTable::JoinResultIterator iter;
    // Exercise mid-stream abandonment + iter.reset(lookup) on the SAME
    // iter/lookup addresses!
    {
      iter.reset(lookup);
      vector_size_t partialIn[3];
      char* partialHits[3];
      ASSERT_EQ(
          3,
          table->listJoinResults(iter, true, {partialIn, 3}, {partialHits, 3}));
      ASSERT_FALSE(iter.atEnd());
    }

    for (bool includeMisses : {false, true}) {
      for (bool useFlags : {false, true}) {
        for (int32_t batchCap : {1, 2, 3, 7, 8, 9, 16, 128}) {
          iter.reset(lookup);
          std::vector<vector_size_t> outInputs(batchCap);
          std::vector<char*> outHits(batchCap);
          std::vector<int32_t> emittedProbeRows;
          std::map<int32_t, std::vector<std::optional<int64_t>>> gotByProbeRow;

          while (!iter.atEnd()) {
            const auto n = table->listJoinResults(
                iter,
                includeMisses,
                {outInputs.data(), static_cast<size_t>(batchCap)},
                {outHits.data(), static_cast<size_t>(batchCap)},
                useFlags ? matchFlags.get() : nullptr);
            if (n == 0) {
              EXPECT_TRUE(iter.atEnd());
              break;
            }
            auto vals = BaseVector::create(BIGINT(), n, pool());
            table->extractJoinColumn(outHits.data(), n, 1, vals);
            for (int32_t i = 0; i < n; ++i) {
              emittedProbeRows.push_back(outInputs[i]);
              gotByProbeRow[outInputs[i]].push_back(
                  vals->isNullAt(i)
                      ? std::nullopt
                      : std::optional<int64_t>(
                            vals->asFlatVector<int64_t>()->valueAt(i)));
            }
          }

          // Probe rows MUST be emitted in strictly non-decreasing order!
          EXPECT_TRUE(
              std::is_sorted(emittedProbeRows.begin(), emittedProbeRows.end()));

          for (size_t k = 0; k < chainLengths.size(); ++k) {
            const int32_t pRow = static_cast<int32_t>(k);
            if (chainLengths[k] == 0) {
              // Note: in kArray mode, keys absent from dictionary are filtered
              // only if out of range; here keys 0..170 are in range [10..150]
              // except 0, 160, 170 which are dropped by prepareForJoinProbe in
              // kArray!
              const bool selectedInLookup = std::binary_search(
                  lookup.rows.begin(), lookup.rows.end(), pRow);
              const bool expectMiss = selectedInLookup && includeMisses &&
                  !(useFlags && flagBits[k]);
              if (expectMiss) {
                ASSERT_EQ(1u, gotByProbeRow[pRow].size());
                EXPECT_EQ(std::nullopt, gotByProbeRow[pRow][0]);
              } else {
                EXPECT_EQ(0u, gotByProbeRow.count(pRow));
              }
            } else {
              auto gotVals = gotByProbeRow[pRow];
              std::vector<int64_t> unwrapped;
              for (auto v : gotVals) {
                ASSERT_TRUE(v.has_value());
                unwrapped.push_back(*v);
              }
              std::sort(unwrapped.begin(), unwrapped.end());
              auto exp = expectedByKey[k];
              std::sort(exp.begin(), exp.end());
              EXPECT_EQ(exp, unwrapped);
            }
          }
        }
      }
    }
  }
}

TEST_F(
    BmHashTableTest,
    simdHashBucketHandlesMixedComplexFallbackVarbinaryAndTightMemory) {
  // 1. Mixed composite key (BIGINT, ARRAY<BIGINT>, VARBINARY) in SIMD kHash:
  //    BIGINT + VARBINARY use raw SIMD key comparison while ARRAY<BIGINT>
  //    exercises BuildFallbackCompare / ProbeFallbackCompare via
  //    BmJoinRowAccess!
  {
    auto k0 = makeNullableFlatVector<int64_t>({10, 10, 20, std::nullopt});
    auto k1 = makeArrayVector<int64_t>({{1, 2}, {1, 2}, {3, 4}, {9}});
    k1->setNull(3, true);
    auto k2 = makeFlatVector<StringView>(
        {StringView("varbinary-long-key-0001"),
         StringView("varbinary-long-key-0001"),
         StringView("varbinary-long-key-0002"),
         StringView("varbinary-long-key-null")},
        VARBINARY());
    auto payload = makeFlatVector<int64_t>({100, 101, 200, 999});
    auto buildBatch = makeRowVector({k0, k1, k2, payload});

    Fixture f;
    f.root = memory::memoryManager()->addRootPool(
        "bm-simd-mixed-complex", 64 << 20, memory::MemoryReclaimer::create());
    memory::bm::BufferManagerConfig config;
    config.poolName = f.root->name();
    config.spillStoreConfig.fileAllocatorConfig =
        memory::bm::test::ValidConfigWithDirectory(
            memory::bm::test::UniqueTempDir(f.root->name()));
    f.manager = memory::bm::BufferManager::Create(*f.root, std::move(config));
    f.rows = std::make_shared<bm::BmRowContainer>(
        std::vector<TypePtr>{BIGINT(), ARRAY(BIGINT()), VARBINARY(), BIGINT()},
        std::vector<bool>{true, true, true, false},
        3,
        f.manager,
        memory::bm::MemoryTag::kTesting,
        4096,
        4096,
        nullptr,
        0,
        /*hasNextRowPointer=*/true,
        /*hasProbedFlag=*/true,
        /*hasCachedHash=*/false);
    f.rows->appendBatch(buildBatch, bm::kDefaultPartition, &f.addresses, {});

    std::vector<std::unique_ptr<VectorHasher>> tableHashers;
    tableHashers.push_back(std::make_unique<VectorHasher>(BIGINT(), 0));
    tableHashers.push_back(std::make_unique<VectorHasher>(ARRAY(BIGINT()), 1));
    tableHashers.push_back(std::make_unique<VectorHasher>(VARBINARY(), 2));
    auto table = std::make_unique<bm::BmHashTable>(
        std::move(tableHashers),
        /*ignoreNullKeys=*/false,
        /*allowDuplicates=*/true,
        /*hasProbedFlag=*/true,
        BaseHashTable::HashMode::kHash,
        100,
        pool(),
        f.buildRows(),
        /*hashersAlreadyAnalyzed=*/false,
        /*enableSimd=*/true);

    ASSERT_EQ(BaseHashTable::HashMode::kHash, table->hashMode());
    if (process::hasAvx2()) {
      EXPECT_TRUE(table->testingSimdHashLayoutActive());
    }
    EXPECT_EQ(3u, table->numDistinct());

    // Wrap probe keys in nested DICTIONARY over DICTIONARY to also exercise
    // ProbeFallbackCompare on multi-layer non-flat probe encodings!
    auto pk0Base = makeNullableFlatVector<int64_t>({20, 10, 10, std::nullopt});
    auto pk1Base = makeArrayVector<int64_t>({{3, 4}, {1, 99}, {1, 2}, {9}});
    pk1Base->setNull(3, true);
    auto pk2Base = makeFlatVector<StringView>(
        {StringView("varbinary-long-key-0002"),
         StringView("varbinary-long-key-0001"),
         StringView("varbinary-long-key-0001"),
         StringView("varbinary-long-key-null")},
        VARBINARY());
    auto idx1 = makeIndices({3, 2, 1, 0});
    auto idx2 = makeIndices(
        {2,
         1,
         3}); // selects base rows {1 (miss), 2 (hit 100/101), 0 (hit 200)}
    auto probeBatch = makeRowVector({
        wrapInDictionary(idx2, wrapInDictionary(idx1, pk0Base)),
        wrapInDictionary(idx2, wrapInDictionary(idx1, pk1Base)),
        wrapInDictionary(idx2, wrapInDictionary(idx1, pk2Base)),
    });

    SelectivityVector rows(probeBatch->size());
    HashLookup lookup(table->hashers(), false);
    table->prepareForJoinProbe(lookup, probeBatch, rows, true);
    table->joinProbe(lookup);
    BaseHashTable::JoinResultIterator iter;
    iter.reset(lookup);
    Results got;
    while (!iter.atEnd()) {
      vector_size_t inputs[4];
      char* hits[4];
      const auto n = table->listJoinResults(iter, true, {inputs, 4}, {hits, 4});
      ASSERT_GT(n, 0);
      auto values = BaseVector::create(BIGINT(), n, pool());
      table->extractJoinColumn(hits, n, 3, values);
      for (int i = 0; i < n; ++i) {
        got.emplace_back(
            inputs[i],
            values->isNullAt(i)
                ? std::nullopt
                : std::optional<int64_t>(
                      values->asFlatVector<int64_t>()->valueAt(i)));
      }
    }
    std::sort(got.begin(), got.end());
    EXPECT_EQ((Results{{0, std::nullopt}, {1, 100}, {1, 101}, {2, 200}}), got);
  }

  // 2. Tight-memory (80%, 87.5%] load band (1700 rows in 2048 slots = 83.0%):
  //    when pool cap (4 MiB) rejects doubling via maybeReserve (8 MiB quantum),
  //    BmHashTable gracefully falls back to compact F14 7/8 bucket layout!
  {
    constexpr vector_size_t kRows = 1700;
    std::vector<int64_t> keys(kRows);
    std::vector<int64_t> vals(kRows);
    for (vector_size_t i = 0; i < kRows; ++i) {
      keys[i] = i;
      vals[i] = i * 10;
    }
    auto f = makeRows(makeRowVector(
        {makeFlatVector<int64_t>(keys), makeFlatVector<int64_t>(vals)}));
    auto tightRoot = memory::memoryManager()->addRootPool(
        "bm-simd-tight-fallback",
        4ULL << 20,
        memory::MemoryReclaimer::create());
    auto tightLeaf = tightRoot->addLeafChild("bm-simd-tight-fallback-leaf");

    auto table = std::make_unique<bm::BmHashTable>(
        hashers(BIGINT()),
        /*ignoreNullKeys=*/true,
        /*allowDuplicates=*/true,
        /*hasProbedFlag=*/true,
        BaseHashTable::HashMode::kHash,
        100,
        tightLeaf.get(),
        f.buildRows(),
        /*hashersAlreadyAnalyzed=*/false,
        /*enableSimd=*/true);
    ASSERT_EQ(BaseHashTable::HashMode::kHash, table->hashMode());
    EXPECT_FALSE(table->testingSimdHashLayoutActive());
    EXPECT_EQ(2048u, table->capacity());
    EXPECT_EQ(
        (Results{{0, 0}, {1, 16990}, {2, std::nullopt}}),
        probe(
            *table, makeRowVector({makeFlatVector<int64_t>({0, 1699, 9999})})));
  }
  // 3. HashMode::kNormalizedKey (> 2M range single BIGINT key) ALSO uses the
  //    16-bit tag SIMD bucket layout!
  {
    auto f = makeRows(makeRowVector(
        {makeFlatVector<int64_t>({0, 5'000'000}),
         makeFlatVector<int64_t>({42, 84})}));
    auto table = std::make_unique<bm::BmHashTable>(
        hashers(BIGINT()),
        /*ignoreNullKeys=*/true,
        /*allowDuplicates=*/true,
        /*hasProbedFlag=*/true,
        BaseHashTable::HashMode::kNormalizedKey,
        100,
        pool(),
        f.buildRows(),
        /*hashersAlreadyAnalyzed=*/false,
        /*enableSimd=*/true);
    ASSERT_EQ(BaseHashTable::HashMode::kNormalizedKey, table->hashMode());
    if (process::hasAvx2()) {
      EXPECT_TRUE(table->testingSimdHashLayoutActive());
    }
    EXPECT_EQ(
        (Results{{0, 42}, {1, 84}, {2, std::nullopt}}),
        probe(
            *table,
            makeRowVector({makeFlatVector<int64_t>({0, 5'000'000, 12345})})));
  }
}

TEST_F(
    BmHashTableTest,
    protectedHeadroomPreventsSimdDoublingFromConsumingProbeHeadroom) {
  {
    constexpr vector_size_t kRows = 1700;
    std::vector<int64_t> keys(kRows);
    std::vector<int64_t> vals(kRows);
    for (vector_size_t i = 0; i < kRows; ++i) {
      keys[i] = i;
      vals[i] = i * 10;
    }
    auto f = makeRows(makeRowVector(
        {makeFlatVector<int64_t>(keys), makeFlatVector<int64_t>(vals)}));
    constexpr uint64_t kPreReserved = 8ULL << 20;
    constexpr uint64_t kProtectedHeadroom = kPreReserved - (32ULL << 10);

    // 1. Tight 8 MiB root: availableReservation() holds protected probe
    //    headroom, so doubling SIMD buckets in the (80%, 87.5%] band must fall
    //    back to F14 7/8 instead of consuming protected headroom.
    {
      auto tightRoot = memory::memoryManager()->addRootPool(
          "bm-simd-protected-tight",
          8ULL << 20,
          memory::MemoryReclaimer::create());
      auto tightLeaf = tightRoot->addLeafChild("bm-simd-protected-tight-leaf");
      ASSERT_TRUE(tightLeaf->maybeReserve(kPreReserved));

      auto table = std::make_unique<bm::BmHashTable>(
          hashers(BIGINT()),
          /*ignoreNullKeys=*/true,
          /*allowDuplicates=*/true,
          /*hasProbedFlag=*/true,
          BaseHashTable::HashMode::kHash,
          100,
          tightLeaf.get(),
          f.buildRows(),
          /*hashersAlreadyAnalyzed=*/false,
          /*enableSimd=*/true,
          kProtectedHeadroom);
      ASSERT_EQ(BaseHashTable::HashMode::kHash, table->hashMode());
      EXPECT_FALSE(table->testingSimdHashLayoutActive());
      EXPECT_EQ(2048u, table->capacity());
      EXPECT_EQ(
          (Results{{0, 0}, {1, 16990}, {2, std::nullopt}}),
          probe(
              *table,
              makeRowVector({makeFlatVector<int64_t>({0, 1699, 9999})})));
      table.reset();
      tightLeaf->release();
    }

    // 2. Abundant 16 MiB root: extra reservation succeeds above protected
    //    headroom, allowing SIMD doubling and releasing unused reservation
    //    above the quantized allocation floor after build.
    {
      auto abundantRoot = memory::memoryManager()->addRootPool(
          "bm-simd-protected-abundant",
          16ULL << 20,
          memory::MemoryReclaimer::create());
      auto abundantLeaf =
          abundantRoot->addLeafChild("bm-simd-protected-abundant-leaf");
      ASSERT_TRUE(abundantLeaf->maybeReserve(kPreReserved));

      auto table = std::make_unique<bm::BmHashTable>(
          hashers(BIGINT()),
          /*ignoreNullKeys=*/true,
          /*allowDuplicates=*/true,
          /*hasProbedFlag=*/true,
          BaseHashTable::HashMode::kHash,
          100,
          abundantLeaf.get(),
          f.buildRows(),
          /*hashersAlreadyAnalyzed=*/false,
          /*enableSimd=*/true,
          kProtectedHeadroom);
      ASSERT_EQ(BaseHashTable::HashMode::kHash, table->hashMode());
      if (process::hasAvx2()) {
        EXPECT_TRUE(table->testingSimdHashLayoutActive());
        EXPECT_EQ(4096u, table->capacity());
      }
      EXPECT_EQ(0, abundantLeaf->releasableReservation());
      EXPECT_LT(
          static_cast<uint64_t>(abundantLeaf->availableReservation()),
          1ULL << 20);
      EXPECT_EQ(
          (Results{{0, 0}, {1, 16990}, {2, std::nullopt}}),
          probe(
              *table,
              makeRowVector({makeFlatVector<int64_t>({0, 1699, 9999})})));
    }
  }

  // 3. Empty probe lookup in kNormalizedKey must be a safe no-op.
  {
    auto fNorm = makeRows(makeRowVector(
        {makeFlatVector<int64_t>({0, 5'000'000}),
         makeFlatVector<int64_t>({42, 84})}));
    auto table = std::make_unique<bm::BmHashTable>(
        hashers(BIGINT()),
        /*ignoreNullKeys=*/true,
        /*allowDuplicates=*/true,
        /*hasProbedFlag=*/true,
        BaseHashTable::HashMode::kNormalizedKey,
        100,
        pool(),
        fNorm.buildRows(),
        /*hashersAlreadyAnalyzed=*/false,
        /*enableSimd=*/true);
    ASSERT_EQ(BaseHashTable::HashMode::kNormalizedKey, table->hashMode());
    HashLookup emptyLookup(table->hashers(), false);
    emptyLookup.rows.clear();
    table->joinProbe(emptyLookup);
  }
}

TEST_F(BmHashTableTest, semiJoinReservePctDoesNotInflateArrayRange) {
  // Range is 1'500'001 (< kArrayHashMaxSize = 2 Mi). With the legacy +50%
  // streaming reservePct(), rangeSize would exceed kArrayHashMaxSize and drop
  // out of range kArray mode for read-only Semi/Anti tables.
  auto f = makeRows(
      makeRowVector(
          {makeFlatVector<int64_t>({0, 1'500'000}),
           makeFlatVector<int64_t>({11, 22})}),
      /*cached=*/false,
      /*hashes=*/{},
      /*hasNextRowPointer=*/false);
  auto table = std::make_unique<bm::BmHashTable>(
      hashers(BIGINT()),
      /*ignoreNullKeys=*/true,
      /*allowDuplicates=*/false,
      /*hasProbedFlag=*/true,
      BaseHashTable::HashMode::kArray,
      100,
      pool(),
      f.buildRows());
  ASSERT_EQ(BaseHashTable::HashMode::kArray, table->hashMode());
  EXPECT_TRUE(table->hashers()[0]->isRange());
  EXPECT_EQ(2u, table->numDistinct());
  EXPECT_EQ(
      (Results{{0, 11}, {1, std::nullopt}, {2, 22}}),
      probe(
          *table,
          makeRowVector({makeFlatVector<int64_t>({0, 500'000, 1'500'000})})));
}

} // namespace
} // namespace bytedance::bolt::exec
