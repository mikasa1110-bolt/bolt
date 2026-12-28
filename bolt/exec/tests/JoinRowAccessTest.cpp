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

#include "bolt/common/base/BitUtil.h"
#include "bolt/common/memory/Memory.h"
#include "bolt/common/memory/bm/file/tests/FileSegmentAllocatorTestUtil.h"
#include "bolt/exec/JoinRowTypes.h"
#include "bolt/exec/RowContainer.h"
#include "bolt/exec/bm/BmJoinRowAccess.h"
#include "bolt/exec/bm/BmRowContainer.h"
#include "bolt/exec/tests/utils/LegacyJoinRowAccess.h"
#include "bolt/type/HugeInt.h"
#include "bolt/type/Timestamp.h"
#include "bolt/vector/tests/utils/VectorTestBase.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace bytedance::bolt::exec::test {
namespace {

using bytedance::bolt::BoltRuntimeError;
using bytedance::bolt::memory::bm::MemoryTag;

class JoinRowAccessTest : public testing::Test,
                          public bytedance::bolt::test::VectorTestBase {
 protected:
  static constexpr const char* kLongDictionaryKey =
      "dictionary-backed-non-inline-join-key-xxxxxxxxxxxxxxxx";

  struct LegacyHarness {
    std::unique_ptr<RowContainer> container;
    std::unique_ptr<LegacyJoinRowAccess> access;
    std::vector<char*> rows;
  };

  struct BmHarness {
    std::unique_ptr<bm::BmRowContainer> container;
    std::unique_ptr<BmJoinRowAccess> access;
    std::vector<char*> rows;
  };

  static void SetUpTestSuite() {
    memory::MemoryManager::testingSetInstance({});
  }

  void SetUp() override {
    root_ = memory::memoryManager()->addRootPool(
        "join-row-access-test", 64 << 20, memory::MemoryReclaimer::create());

    memory::bm::BufferManagerConfig config;
    config.poolName = root_->name();
    config.spillStoreConfig.fileAllocatorConfig =
        memory::bm::test::ValidConfigWithDirectory(
            memory::bm::test::UniqueTempDir(root_->name()));
    bufferManager_ =
        memory::bm::BufferManager::Create(*root_, std::move(config));
  }

  LegacyHarness makeLegacyHarness(
      const RowVectorPtr& input,
      bool nullableKeys,
      uint32_t numKeyColumns,
      bool hasNext,
      bool hasProbedFlag) {
    std::vector<TypePtr> keyTypes;
    keyTypes.reserve(numKeyColumns);
    for (auto column = 0; column < numKeyColumns; ++column) {
      keyTypes.push_back(input->childAt(column)->type());
    }

    std::vector<TypePtr> dependentTypes;
    dependentTypes.reserve(input->childrenSize() - numKeyColumns);
    for (auto column = numKeyColumns; column < input->childrenSize();
         ++column) {
      dependentTypes.push_back(input->childAt(column)->type());
    }

    auto container = std::make_unique<RowContainer>(
        keyTypes,
        nullableKeys,
        std::vector<Accumulator>{},
        dependentTypes,
        hasNext,
        true,
        hasProbedFlag,
        false,
        false,
        pool());

    SelectivityVector rows(input->size());
    std::vector<DecodedVector> decoded(input->childrenSize());
    for (auto column = 0; column < input->childrenSize(); ++column) {
      decoded[column].decode(*input->childAt(column), rows);
    }

    std::vector<char*> stored;
    stored.reserve(input->size());
    for (auto row = 0; row < input->size(); ++row) {
      auto* storedRow = container->newRow();
      for (auto column = 0; column < input->childrenSize(); ++column) {
        container->store(decoded[column], row, storedRow, column);
      }
      stored.push_back(storedRow);
    }

    auto access = std::make_unique<LegacyJoinRowAccess>(*container);
    return LegacyHarness{
        std::move(container),
        std::move(access),
        std::move(stored),
    };
  }

  BmHarness makeBmHarness(
      const RowVectorPtr& input,
      const std::vector<bool>& nullable,
      uint32_t numKeyColumns,
      bool hasNext,
      bool hasProbedFlag) {
    std::vector<TypePtr> types;
    types.reserve(input->childrenSize());
    for (auto column = 0; column < input->childrenSize(); ++column) {
      types.push_back(input->childAt(column)->type());
    }

    auto container = std::make_unique<bm::BmRowContainer>(
        std::move(types),
        nullable,
        numKeyColumns,
        bufferManager_,
        MemoryTag::kTesting,
        1024,
        1024,
        nullptr,
        0,
        hasNext,
        hasProbedFlag);

    std::vector<char*> rows;
    container->appendBatch(input, bm::kDefaultPartition, &rows);

    auto access = std::make_unique<BmJoinRowAccess>(*container);
    return BmHarness{
        std::move(container),
        std::move(access),
        std::move(rows),
    };
  }

  template <typename Access>
  std::vector<char*> collectRows(
      Access& access,
      const std::vector<char*>& rows,
      JoinRowListMode mode,
      int32_t batchSize = 2) {
    JoinRowRangeIterator iter{0};
    std::vector<char*> output(batchSize);
    std::vector<char*> collected;
    for (;;) {
      int32_t numRows = 0;
      switch (mode) {
        case JoinRowListMode::kAll:
          numRows = access.template listRows<JoinRowListMode::kAll>(
              folly::Range<char* const*>(rows.data(), rows.size()),
              &iter,
              batchSize,
              output.data());
          break;
        case JoinRowListMode::kProbed:
          numRows = access.template listRows<JoinRowListMode::kProbed>(
              folly::Range<char* const*>(rows.data(), rows.size()),
              &iter,
              batchSize,
              output.data());
          break;
        case JoinRowListMode::kNotProbed:
          numRows = access.template listRows<JoinRowListMode::kNotProbed>(
              folly::Range<char* const*>(rows.data(), rows.size()),
              &iter,
              batchSize,
              output.data());
          break;
        case JoinRowListMode::kNullKey:
          numRows = access.template listRows<JoinRowListMode::kNullKey>(
              folly::Range<char* const*>(rows.data(), rows.size()),
              &iter,
              batchSize,
              output.data());
          break;
      }

      if (numRows == 0) {
        return collected;
      }
      collected.insert(
          collected.end(), output.begin(), output.begin() + numRows);
    }
  }

  template <typename Access>
  std::vector<int64_t> collectPayloadsForMode(
      Access& access,
      const std::vector<char*>& rows,
      JoinRowListMode mode) {
    auto listed = collectRows(access, rows, mode);
    std::vector<int64_t> payloads;
    payloads.reserve(listed.size());
    for (auto* row : listed) {
      auto payload = BaseVector::create(BIGINT(), 1, pool());
      access.extractColumn(&row, 1, 1, payload, true);
      payloads.push_back(payload->asFlatVector<int64_t>()->valueAt(0));
    }
    return payloads;
  }

  template <typename Access>
  void expectEqualityParityWithDecoded(
      Access& access,
      const std::vector<char*>& rows,
      const VectorPtr& probe,
      const std::vector<std::pair<int32_t, vector_size_t>>& matches,
      const std::vector<std::pair<int32_t, vector_size_t>>& mismatches) {
    SelectivityVector probeRows(probe->size());
    DecodedVector decoded(*probe, probeRows);
    for (const auto& [rowIndex, decodedIndex] : matches) {
      EXPECT_TRUE(
          access.equalsDecoded(rows[rowIndex], 0, decoded, decodedIndex))
          << "expected match for row " << rowIndex << " decoded "
          << decodedIndex << " type " << probe->type()->toString();
    }
    for (const auto& [rowIndex, decodedIndex] : mismatches) {
      EXPECT_FALSE(
          access.equalsDecoded(rows[rowIndex], 0, decoded, decodedIndex))
          << "expected mismatch for row " << rowIndex << " decoded "
          << decodedIndex << " type " << probe->type()->toString();
    }
  }

  template <typename Access>
  std::vector<int64_t> collectPayloadsForModeOnSpan(
      Access& access,
      folly::Range<char* const*> span,
      JoinRowListMode mode) {
    JoinRowRangeIterator iter{0};
    std::vector<char*> output(2);
    std::vector<int64_t> payloads;
    for (;;) {
      int32_t numRows = 0;
      switch (mode) {
        case JoinRowListMode::kAll:
          numRows = access.template listRows<JoinRowListMode::kAll>(
              span, &iter, output.size(), output.data());
          break;
        case JoinRowListMode::kProbed:
          numRows = access.template listRows<JoinRowListMode::kProbed>(
              span, &iter, output.size(), output.data());
          break;
        case JoinRowListMode::kNotProbed:
          numRows = access.template listRows<JoinRowListMode::kNotProbed>(
              span, &iter, output.size(), output.data());
          break;
        case JoinRowListMode::kNullKey:
          numRows = access.template listRows<JoinRowListMode::kNullKey>(
              span, &iter, output.size(), output.data());
          break;
      }

      if (numRows == 0) {
        return payloads;
      }
      for (auto i = 0; i < numRows; ++i) {
        auto payload = BaseVector::create(BIGINT(), 1, pool());
        access.extractColumn(&output[i], 1, 1, payload, true);
        payloads.push_back(payload->asFlatVector<int64_t>()->valueAt(0));
      }
    }
  }

  // Explicit equality classes and vector hashes provide independent oracles
  // for the two row-storage adapters. The last column is payload, not a key.
  void checkStoredKeys(
      const std::vector<VectorPtr>& keys,
      const std::vector<std::vector<int32_t>>& classes,
      bool nullable = true,
      const std::vector<std::vector<uint64_t>>& bmExpectedHashes = {}) {
    ASSERT_FALSE(keys.empty());
    ASSERT_EQ(keys.size(), classes.size());
    const auto size = keys.front()->size();
    ASSERT_GE(size, 2);
    ASSERT_TRUE(
        bmExpectedHashes.empty() || bmExpectedHashes.size() == keys.size());
    for (auto column = 0; column < keys.size(); ++column) {
      ASSERT_EQ(size, keys[column]->size());
      ASSERT_EQ(size, classes[column].size());
      if (!bmExpectedHashes.empty()) {
        ASSERT_EQ(size, bmExpectedHashes[column].size());
      }
    }
    auto columns = keys;
    columns.push_back(
        makeFlatVector<int64_t>(size, [](auto row) { return row + 100; }));
    auto input = makeRowVector(columns);
    auto legacy = makeLegacyHarness(input, nullable, keys.size(), false, false);
    auto nullability = std::vector<bool>(keys.size(), nullable);
    nullability.push_back(false);
    auto bm = makeBmHarness(input, nullability, keys.size(), false, false);
    for (auto column = 0; column < keys.size(); ++column) {
      SCOPED_TRACE(column);
      SCOPED_TRACE(keys[column]->type()->toString());
      for (auto left = 0; left < size; ++left) {
        for (auto right = 0; right < size; ++right) {
          SCOPED_TRACE(::testing::Message() << left << ", " << right);
          const bool equal = classes[column][left] == classes[column][right];
          EXPECT_EQ(
              equal,
              legacy.access->equalsStored(
                  legacy.rows[left], legacy.rows[right], column));
          EXPECT_EQ(
              equal,
              bm.access->equalsStored(bm.rows[left], bm.rows[right], column));
        }
      }
    }
    std::vector<int32_t> identity(size);
    std::iota(identity.begin(), identity.end(), 0);
    const std::vector<std::vector<int32_t>> batches{
        identity, {size - 1, 0, size - 1, 1}, {1}, {}};
    for (const auto& batch : batches) {
      std::vector<char*> legacyRows;
      std::vector<char*> bmRows;
      for (auto row : batch) {
        legacyRows.push_back(legacy.rows[row]);
        bmRows.push_back(bm.rows[row]);
      }
      for (bool mixFirst : {false, true}) {
        // Surround the output with sentinels, including for empty batches.
        const uint64_t guard = 0x123456789abcdef0ULL;
        std::vector<uint64_t> expected(batch.size() + 2, guard);
        for (auto row = 0; row < batch.size(); ++row) {
          expected[row + 1] = guard + row;
        }
        auto expectedBm = expected;
        auto legacyHashes = expected;
        auto bmHashes = expected;
        for (auto column = 0; column < keys.size(); ++column) {
          const bool mix = mixFirst || column > 0;
          for (auto row = 0; row < batch.size(); ++row) {
            const auto hash = keys[column]->hashValueAt(batch[row]);
            expected[row + 1] =
                mix ? bits::hashMix(expected[row + 1], hash) : hash;
            const auto bmHash = bmExpectedHashes.empty()
                ? hash
                : bmExpectedHashes[column][batch[row]];
            expectedBm[row + 1] =
                mix ? bits::hashMix(expectedBm[row + 1], bmHash) : bmHash;
          }
          legacy.access->hashRows(
              folly::Range<char**>(legacyRows.data(), legacyRows.size()),
              column,
              mix,
              legacyHashes.data() + 1);
          bm.access->hashRows(
              folly::Range<char**>(bmRows.data(), bmRows.size()),
              column,
              mix,
              bmHashes.data() + 1);
          SCOPED_TRACE(
              ::testing::Message() << "column=" << column << ", mix=" << mix
                                   << ", batch=" << batch.size());
          EXPECT_EQ(expected, legacyHashes);
          EXPECT_EQ(expectedBm, bmHashes);
        }
      }
    }
  }

  // Check both implementations against an explicit oracle, including every
  // build/probe pair, so a shared mistake cannot pass as agreement.
  void checkColumnEquality(
      const RowVectorPtr& build,
      const VectorPtr& probe,
      const std::vector<bool>& nullable,
      uint32_t numKeys,
      int32_t keyColumn,
      const std::vector<std::vector<bool>>& expected) {
    ASSERT_EQ(build->childrenSize(), nullable.size());
    ASSERT_LT(keyColumn, numKeys);
    ASSERT_EQ(build->size(), expected.size());
    for (const auto& row : expected) {
      ASSERT_EQ(probe->size(), row.size());
    }
    bool nullableLegacyKeys = false;
    for (uint32_t key = 0; key < numKeys; ++key) {
      nullableLegacyKeys = nullableLegacyKeys || nullable[key];
    }
    auto legacy =
        makeLegacyHarness(build, nullableLegacyKeys, numKeys, false, false);
    auto bm = makeBmHarness(build, nullable, numKeys, false, false);
    SelectivityVector probeRows(probe->size());
    DecodedVector decoded(*probe, probeRows);
    SCOPED_TRACE(probe->type()->toString());
    SCOPED_TRACE(keyColumn);
    for (vector_size_t stored = 0; stored < build->size(); ++stored) {
      SCOPED_TRACE(::testing::Message() << "build row " << stored);
      for (vector_size_t index = 0; index < probe->size(); ++index) {
        SCOPED_TRACE(::testing::Message() << "probe row " << index);
        EXPECT_EQ(
            expected[stored][index],
            legacy.access->equalsDecoded(
                legacy.rows[stored], keyColumn, decoded, index))
            << "legacy";
        EXPECT_EQ(
            expected[stored][index],
            bm.access->equalsDecoded(
                bm.rows[stored], keyColumn, decoded, index))
            << "BM";
      }
    }
  }

  void checkKeyEquality(
      const VectorPtr& buildKey,
      const VectorPtr& probeKey,
      const std::vector<std::vector<bool>>& expected,
      bool nullableBuild = true) {
    auto build = makeRowVector({
        buildKey,
        makeFlatVector<int64_t>(buildKey->size(), [](auto row) { return row; }),
    });
    checkColumnEquality(
        build, probeKey, {nullableBuild, false}, 1, 0, expected);
  }

  std::shared_ptr<memory::MemoryPool> root_;
  std::shared_ptr<memory::bm::BufferManager> bufferManager_;
};

TEST_F(JoinRowAccessTest, BmJoinStateOptionalFieldsAndBitmapBoundaries) {
  for (int32_t nullableColumns : {0, 1, 7, 8, 9, 15, 16}) {
    std::vector<VectorPtr> columns;
    std::vector<bool> nullable;
    for (int32_t column = 0; column < std::max(1, nullableColumns); ++column) {
      columns.push_back(
          nullableColumns == 0
              ? makeFlatVector<int64_t>({10, 20})
              : makeNullableFlatVector<int64_t>({std::nullopt, 20 + column}));
      nullable.push_back(nullableColumns != 0);
    }
    auto input = makeRowVector(columns);
    for (bool hasNext : {false, true}) {
      for (bool hasProbed : {false, true}) {
        SCOPED_TRACE(
            ::testing::Message() << nullableColumns << ", next=" << hasNext
                                 << ", probed=" << hasProbed);
        auto bm =
            makeBmHarness(input, nullable, columns.size(), hasNext, hasProbed);
        const auto layout = bm.access->layout();
        EXPECT_EQ(columns.size(), layout.numColumns);
        EXPECT_EQ(columns.size(), layout.numKeyColumns);
        EXPECT_EQ(hasNext, layout.hasNextPointer);
        EXPECT_EQ(hasProbed, layout.hasProbedFlag);
        if (hasNext) {
          for (const auto* row : bm.rows) {
            ASSERT_EQ(
                0,
                reinterpret_cast<uintptr_t>(row + layout.nextPointerOffset) %
                    alignof(char*));
          }
          bm.access->setNext(bm.rows[0], bm.rows[1]);
          bm.access->setNext(bm.rows[1], bm.rows[0]);
          EXPECT_EQ(bm.rows[1], bm.access->next(bm.rows[0]));
        } else {
#ifndef NDEBUG
          EXPECT_THROW(bm.access->next(bm.rows[0]), BoltRuntimeError);
          EXPECT_THROW(
              bm.access->setNext(bm.rows[0], nullptr), BoltRuntimeError);
#endif
        }
        if (hasProbed) {
          EXPECT_EQ(nullableColumns, layout.probedFlagOffset);
          EXPECT_EQ(1U << (nullableColumns % 8), layout.probedFlagMask);
          char* marked[] = {bm.rows[0], nullptr, bm.rows[1], bm.rows[0]};
          bm.access->setProbedFlag(marked, 4);
        }
        // Repeated initialization affects only the supplied row and must not
        // clear neighboring null bits or touch the other row's join metadata.
        std::array<char*, 1> reset{bm.rows[0]};
        bm.access->initializeJoinState({reset.data(), reset.size()});
        bm.access->initializeJoinState({reset.data(), reset.size()});
        bm.access->initializeJoinState({reset.data(), size_t{0}});
        if (hasNext) {
          EXPECT_EQ(nullptr, bm.access->next(bm.rows[0]));
          EXPECT_EQ(bm.rows[0], bm.access->next(bm.rows[1]));
        }
        if (hasProbed) {
          auto flags = BaseVector::create(BOOLEAN(), 0, pool());
          bm.access->extractProbedFlags(bm.rows.data(), 2, false, false, flags);
          bytedance::bolt::test::assertEqualVectors(
              makeFlatVector<bool>({false, true}), flags);
        }
        for (int32_t column = 0; column < columns.size(); ++column) {
          auto values = BaseVector::create(columns[column]->type(), 0, pool());
          bm.access->extractColumn(bm.rows.data(), 2, column, values);
          bytedance::bolt::test::assertEqualVectors(columns[column], values);
        }
      }
    }
  }
}

TEST_F(JoinRowAccessTest, ProbedFlagTruthTableAndOutputReuse) {
  auto input = makeRowVector(
      {makeNullableFlatVector<int64_t>(
           {1, std::nullopt, 3, 4, std::nullopt, 6}),
       makeNullableFlatVector<std::string>(
           {"a", "b", std::nullopt, "d", std::nullopt, "f"}),
       makeNullableFlatVector<int64_t>({std::nullopt, 20, 30, 40, 50, 60})});
  auto legacy = makeLegacyHarness(input, true, 2, true, true);
  auto bm = makeBmHarness(input, {true, true, true}, 2, true, true);
  const std::array<bool, 6> hasNullKey{false, true, true, false, true, false};
  const std::array<bool, 6> probed{true, false, true, false, true, false};
  const auto check = [&](auto& harness) {
    char* marked[] = {
        harness.rows[0],
        nullptr,
        harness.rows[2],
        harness.rows[4],
        harness.rows[0]};
    harness.access->setProbedFlag(marked, 5);
    harness.access->setProbedFlag(marked, 0);
    auto flags = BaseVector::create(BOOLEAN(), 0, pool());
    for (bool nullKeys : {true, false}) {
      for (bool nullUnprobed : {true, false}) {
        for (const auto& indices : std::vector<std::vector<int32_t>>{
                 {5, 4, 3, 2, 1, 0, 2}, {0}, {}, {0, 1, 2, 3, 4, 5}}) {
          std::vector<char*> selected;
          std::vector<std::optional<bool>> expected;
          for (auto index : indices) {
            selected.push_back(harness.rows[index]);
            expected.push_back(
                (nullKeys && hasNullKey[index]) ||
                        (nullUnprobed && !probed[index])
                    ? std::nullopt
                    : std::optional<bool>(probed[index]));
          }
          harness.access->extractProbedFlags(
              selected.data(), selected.size(), nullKeys, nullUnprobed, flags);
          bytedance::bolt::test::assertEqualVectors(
              makeNullableFlatVector<bool>(expected), flags);
          BaseVector::prepareForReuse(flags, 0);
        }
      }
    }
  };
  check(legacy);
  check(bm);
}

TEST_F(JoinRowAccessTest, ListingPaginationRespectsCursorAndOutputBounds) {
  auto input = makeRowVector(
      {makeNullableFlatVector<int64_t>(
           {1, std::nullopt, 3, 4, std::nullopt, 6}),
       makeFlatVector<int64_t>({10, 20, 30, 40, 50, 60})});
  auto legacy = makeLegacyHarness(input, true, 1, true, true);
  auto bm = makeBmHarness(input, {true, false}, 1, true, true);
  const auto check = [&](auto& harness) {
    char* marked[] = {harness.rows[0], harness.rows[4]};
    harness.access->setProbedFlag(marked, 2);
    // Keep duplicate rows and skip nonmatching rows without losing the cursor.
    std::vector<char*> span{
        harness.rows[5],
        harness.rows[1],
        harness.rows[4],
        harness.rows[0],
        harness.rows[4],
        harness.rows[2]};
    const auto checkMode = [&]<JoinRowListMode mode>(
                               const std::vector<int32_t>& kept) {
      for (int32_t limit : {1, 2, 10}) {
        JoinRowRangeIterator iter{0};
        const auto guard = harness.rows[3];
        std::vector<char*> output(limit + 2, guard);
        EXPECT_EQ(
            0,
            harness.access->template listRows<mode>(
                {span.data(), span.size()}, &iter, 0, output.data() + 1));
        EXPECT_EQ(0, iter);
        EXPECT_EQ(std::vector<char*>(limit + 2, guard), output);
        std::vector<char*> collected;
        for (int32_t call = 0; call <= span.size(); ++call) {
          std::fill(output.begin(), output.end(), guard);
          const auto previous = iter;
          const auto count = harness.access->template listRows<mode>(
              {span.data(), span.size()}, &iter, limit, output.data() + 1);
          ASSERT_GE(count, 0);
          ASSERT_LE(count, limit);
          EXPECT_EQ(guard, output.front());
          for (int32_t position = count + 1; position < output.size();
               ++position) {
            EXPECT_EQ(guard, output[position]);
          }
          collected.insert(
              collected.end(), output.begin() + 1, output.begin() + count + 1);
          if (count == 0) {
            break;
          }
          ASSERT_GT(iter, previous);
        }
        EXPECT_EQ(span.size(), iter);
        std::vector<char*> expected;
        for (auto index : kept) {
          expected.push_back(span[index]);
        }
        EXPECT_EQ(expected, collected);
        EXPECT_EQ(
            0,
            harness.access->template listRows<mode>(
                {span.data(), span.size()}, &iter, limit, output.data() + 1));
        iter = {};
        EXPECT_EQ(
            0,
            harness.access->template listRows<mode>(
                {span.data(), size_t{0}}, &iter, limit, output.data() + 1));
        EXPECT_EQ(0, iter);
      }
    };
    checkMode.template operator()<JoinRowListMode::kAll>({0, 1, 2, 3, 4, 5});
    checkMode.template operator()<JoinRowListMode::kProbed>({2, 3, 4});
    checkMode.template operator()<JoinRowListMode::kNotProbed>({0, 1, 5});
    checkMode.template operator()<JoinRowListMode::kNullKey>({1, 2, 4});
  };
  check(legacy);
  check(bm);
}

TEST_F(JoinRowAccessTest, BmLayoutHandlesAbsentOptionalMetadata) {
  auto input = makeRowVector({makeFlatVector<int64_t>({1, 2})});

  auto noMetadata = makeBmHarness(input, {false}, 1, false, false);
  const auto noMetadataLayout = noMetadata.access->layout();
  EXPECT_FALSE(noMetadataLayout.hasNextPointer);
  EXPECT_FALSE(noMetadataLayout.hasProbedFlag);
  EXPECT_EQ(0, noMetadataLayout.nextPointerOffset);
  EXPECT_EQ(0, noMetadataLayout.probedFlagOffset);
  EXPECT_EQ(0, noMetadataLayout.probedFlagMask);

  auto nextOnly = makeBmHarness(input, {false}, 1, true, false);
  const auto nextOnlyLayout = nextOnly.access->layout();
  EXPECT_TRUE(nextOnlyLayout.hasNextPointer);
  EXPECT_FALSE(nextOnlyLayout.hasProbedFlag);
  EXPECT_GT(nextOnlyLayout.nextPointerOffset, 0);
  EXPECT_EQ(0, nextOnlyLayout.probedFlagOffset);
  EXPECT_EQ(0, nextOnlyLayout.probedFlagMask);

  auto probedOnly = makeBmHarness(input, {false}, 1, false, true);
  const auto probedOnlyLayout = probedOnly.access->layout();
  EXPECT_FALSE(probedOnlyLayout.hasNextPointer);
  EXPECT_TRUE(probedOnlyLayout.hasProbedFlag);
  EXPECT_EQ(0, probedOnlyLayout.nextPointerOffset);
  EXPECT_GT(probedOnlyLayout.probedFlagMask, 0);
}

TEST_F(JoinRowAccessTest, LegacyAndBmShareLayoutEqualityHashAndExtraction) {
  const std::string longKey =
      "this-is-a-non-inline-string-key-for-join-row-access";
  auto input = makeRowVector({
      makeNullableFlatVector<std::string>(
          {"tiny", "tiny", longKey, longKey, std::nullopt}),
      makeFlatVector<int64_t>({101, 102, 201, 202, -1}),
  });

  auto legacy = makeLegacyHarness(input, true, 1, true, true);
  auto bm = makeBmHarness(input, {true, false}, 1, true, true);

  const auto legacyLayout = legacy.access->layout();
  const auto bmLayout = bm.access->layout();
  EXPECT_EQ(input->childrenSize(), legacyLayout.numColumns);
  EXPECT_EQ(legacyLayout.numColumns, bmLayout.numColumns);
  EXPECT_EQ(1, legacyLayout.numKeyColumns);
  EXPECT_EQ(legacyLayout.numKeyColumns, bmLayout.numKeyColumns);
  EXPECT_TRUE(legacyLayout.hasNextPointer);
  EXPECT_TRUE(bmLayout.hasNextPointer);
  EXPECT_TRUE(legacyLayout.hasProbedFlag);
  EXPECT_TRUE(bmLayout.hasProbedFlag);
  EXPECT_GT(legacyLayout.nextPointerOffset, 0);
  EXPECT_GT(bmLayout.nextPointerOffset, 0);
  EXPECT_GT(legacyLayout.probedFlagMask, 0);
  EXPECT_GT(bmLayout.probedFlagMask, 0);

  auto probe = makeNullableFlatVector<std::string>(
      {"tiny", longKey, std::nullopt, "missing"});
  SelectivityVector probeRows(probe->size());
  DecodedVector decoded(*probe, probeRows);

  for (auto i : {0, 2, 4}) {
    EXPECT_EQ(
        legacy.access->equalsDecoded(legacy.rows[i], 0, decoded, i / 2),
        bm.access->equalsDecoded(bm.rows[i], 0, decoded, i / 2));
  }
  EXPECT_FALSE(legacy.access->equalsDecoded(legacy.rows[0], 0, decoded, 3));
  EXPECT_FALSE(bm.access->equalsDecoded(bm.rows[0], 0, decoded, 3));

  EXPECT_TRUE(legacy.access->equalsStored(legacy.rows[0], legacy.rows[1], 0));
  EXPECT_TRUE(bm.access->equalsStored(bm.rows[0], bm.rows[1], 0));
  EXPECT_FALSE(legacy.access->equalsStored(legacy.rows[0], legacy.rows[2], 0));
  EXPECT_FALSE(bm.access->equalsStored(bm.rows[0], bm.rows[2], 0));

  std::vector<uint64_t> legacyHashes(legacy.rows.size());
  std::vector<uint64_t> bmHashes(bm.rows.size());
  legacy.access->hashRows(
      folly::Range<char**>(legacy.rows.data(), legacy.rows.size()),
      0,
      false,
      legacyHashes.data());
  bm.access->hashRows(
      folly::Range<char**>(bm.rows.data(), bm.rows.size()),
      0,
      false,
      bmHashes.data());
  EXPECT_EQ(legacyHashes, bmHashes);

  for (auto i = 0; i < legacyHashes.size(); ++i) {
    legacyHashes[i] = 0x9e3779b97f4a7c15ULL + i;
    bmHashes[i] = 0x9e3779b97f4a7c15ULL + i;
  }
  legacy.access->hashRows(
      folly::Range<char**>(legacy.rows.data(), legacy.rows.size()),
      0,
      true,
      legacyHashes.data());
  bm.access->hashRows(
      folly::Range<char**>(bm.rows.data(), bm.rows.size()),
      0,
      true,
      bmHashes.data());
  EXPECT_EQ(legacyHashes, bmHashes);

  auto legacyKeys = BaseVector::create(VARCHAR(), legacy.rows.size(), pool());
  auto legacyPayloads =
      BaseVector::create(BIGINT(), legacy.rows.size(), pool());
  auto bmKeys = BaseVector::create(VARCHAR(), bm.rows.size(), pool());
  auto bmPayloads = BaseVector::create(BIGINT(), bm.rows.size(), pool());
  legacy.access->extractColumn(
      legacy.rows.data(), legacy.rows.size(), 0, legacyKeys, true);
  legacy.access->extractColumn(
      legacy.rows.data(), legacy.rows.size(), 1, legacyPayloads, true);
  bm.access->extractColumn(bm.rows.data(), bm.rows.size(), 0, bmKeys, true);
  bm.access->extractColumn(bm.rows.data(), bm.rows.size(), 1, bmPayloads, true);
  bytedance::bolt::test::assertEqualVectors(legacyKeys, bmKeys);
  bytedance::bolt::test::assertEqualVectors(legacyPayloads, bmPayloads);
}

TEST_F(JoinRowAccessTest, InitializeJoinStateAndExtractProbedFlagsMatchLegacy) {
  auto input = makeRowVector({
      makeNullableFlatVector<int64_t>({1, 2, std::nullopt, 4}),
      makeFlatVector<int64_t>({10, 20, 30, 40}),
  });

  auto legacy = makeLegacyHarness(input, true, 1, true, true);
  auto bm = makeBmHarness(input, {true, false}, 1, true, true);

  legacy.access->setNext(legacy.rows[0], legacy.rows[1]);
  legacy.access->setNext(legacy.rows[1], legacy.rows[2]);
  legacy.access->setNext(legacy.rows[2], legacy.rows[3]);
  legacy.access->setNext(legacy.rows[3], legacy.rows[0]);
  bm.access->setNext(bm.rows[0], bm.rows[1]);
  bm.access->setNext(bm.rows[1], bm.rows[2]);
  bm.access->setNext(bm.rows[2], bm.rows[3]);
  bm.access->setNext(bm.rows[3], bm.rows[0]);

  std::array<char*, 3> probedLegacy{
      legacy.rows[0], legacy.rows[2], legacy.rows[3]};
  std::array<char*, 3> probedBm{bm.rows[0], bm.rows[2], bm.rows[3]};
  legacy.access->setProbedFlag(probedLegacy.data(), probedLegacy.size());
  bm.access->setProbedFlag(probedBm.data(), probedBm.size());

  auto legacyFlags = BaseVector::create(BOOLEAN(), legacy.rows.size(), pool());
  auto bmFlags = BaseVector::create(BOOLEAN(), bm.rows.size(), pool());
  legacy.access->extractProbedFlags(
      legacy.rows.data(), legacy.rows.size(), true, false, legacyFlags);
  bm.access->extractProbedFlags(
      bm.rows.data(), bm.rows.size(), true, false, bmFlags);
  bytedance::bolt::test::assertEqualVectors(legacyFlags, bmFlags);

  std::array<char*, 3> initLegacy{
      legacy.rows[0], legacy.rows[1], legacy.rows[2]};
  std::array<char*, 3> initBm{bm.rows[0], bm.rows[1], bm.rows[2]};
  legacy.access->initializeJoinState(
      folly::Range<char**>(initLegacy.data(), initLegacy.size()));
  bm.access->initializeJoinState(
      folly::Range<char**>(initBm.data(), initBm.size()));

  for (auto i : {0, 1, 2}) {
    EXPECT_EQ(nullptr, legacy.access->next(legacy.rows[i]));
    EXPECT_EQ(nullptr, bm.access->next(bm.rows[i]));
  }
  EXPECT_EQ(legacy.rows[0], legacy.access->next(legacy.rows[3]));
  EXPECT_EQ(bm.rows[0], bm.access->next(bm.rows[3]));

  auto legacyAfter = BaseVector::create(BOOLEAN(), legacy.rows.size(), pool());
  auto bmAfter = BaseVector::create(BOOLEAN(), bm.rows.size(), pool());
  legacy.access->extractProbedFlags(
      legacy.rows.data(), legacy.rows.size(), true, false, legacyAfter);
  bm.access->extractProbedFlags(
      bm.rows.data(), bm.rows.size(), true, false, bmAfter);
  bytedance::bolt::test::assertEqualVectors(legacyAfter, bmAfter);
}

TEST_F(JoinRowAccessTest, FilteredRowListingMatchesAcrossLegacyAndBm) {
  auto input = makeRowVector({
      makeNullableFlatVector<int64_t>({1, std::nullopt, 3, 4, std::nullopt}),
      makeFlatVector<int64_t>({10, 20, 30, 40, 50}),
  });

  auto legacy = makeLegacyHarness(input, true, 1, true, true);
  auto bm = makeBmHarness(input, {true, false}, 1, true, true);

  std::array<char*, 2> probedLegacy{legacy.rows[0], legacy.rows[3]};
  std::array<char*, 2> probedBm{bm.rows[0], bm.rows[3]};
  legacy.access->setProbedFlag(probedLegacy.data(), probedLegacy.size());
  bm.access->setProbedFlag(probedBm.data(), probedBm.size());

  const std::vector<std::pair<JoinRowListMode, std::vector<int64_t>>> expected{
      {JoinRowListMode::kAll, {10, 20, 30, 40, 50}},
      {JoinRowListMode::kProbed, {10, 40}},
      {JoinRowListMode::kNotProbed, {20, 30, 50}},
      {JoinRowListMode::kNullKey, {20, 50}},
  };

  for (const auto& [mode, expectedPayloads] : expected) {
    EXPECT_EQ(
        expectedPayloads,
        collectPayloadsForMode(*legacy.access, legacy.rows, mode));
    EXPECT_EQ(
        expectedPayloads, collectPayloadsForMode(*bm.access, bm.rows, mode));
  }
}

TEST_F(
    JoinRowAccessTest,
    ListingWithoutProbedFieldSupportsAllAndNullKeyModesForLegacyAndBm) {
  auto input = makeRowVector({
      makeNullableFlatVector<int64_t>({1, std::nullopt, 3, 4, std::nullopt}),
      makeFlatVector<int64_t>({10, 20, 30, 40, 50}),
  });

  auto legacy = makeLegacyHarness(input, true, 1, true, false);
  auto bm = makeBmHarness(input, {true, false}, 1, true, false);

  const std::vector<std::pair<JoinRowListMode, std::vector<int64_t>>> expected{
      {JoinRowListMode::kAll, {10, 20, 30, 40, 50}},
      {JoinRowListMode::kNullKey, {20, 50}},
  };

  for (const auto& [mode, expectedPayloads] : expected) {
    EXPECT_EQ(
        expectedPayloads,
        collectPayloadsForMode(*legacy.access, legacy.rows, mode));
    EXPECT_EQ(
        expectedPayloads, collectPayloadsForMode(*bm.access, bm.rows, mode));
  }
}

TEST_F(JoinRowAccessTest, StoredKeyStringSharedPrefixLengths) {
  for (const auto& type : std::vector<TypePtr>{VARCHAR(), VARBINARY()}) {
    // Equal prefixes must not hide length differences across inline storage.
    checkStoredKeys(
        {makeNullableFlatVector<std::string>(
            {std::string(11, 'p'),
             std::string(12, 'p'),
             std::string(13, 'p'),
             std::string(14, 'p'),
             std::string(13, 'p'),
             std::string(80, 'p'),
             std::string(81, 'p'),
             std::nullopt},
            type)},
        {{0, 1, 2, 3, 2, 4, 5, 6}});
  }
}

TEST_F(JoinRowAccessTest, StoredKeyStringFirstAndLastByteDifferences) {
  for (const auto& type : std::vector<TypePtr>{VARCHAR(), VARBINARY()}) {
    for (const auto length : {12, 13, 80}) {
      SCOPED_TRACE(length);
      const std::string original(length, 'x');
      auto first = original;
      auto last = original;
      first.front() = 'y';
      last.back() = 'y';
      checkStoredKeys(
          {makeFlatVector<std::string>(
              {original, first, last, original, first, last}, type)},
          {{0, 1, 2, 0, 1, 2}},
          false);
    }
  }
}

TEST_F(JoinRowAccessTest, StoredKeyStringEmbeddedNullSuffixes) {
  for (const auto& type : std::vector<TypePtr>{VARCHAR(), VARBINARY()}) {
    // Every non-empty value has the same prefix up to its first NUL byte.
    for (const auto prefixLength : {0, 4, 16}) {
      SCOPED_TRACE(prefixLength);
      const std::string prefix(prefixLength, 'a');
      const auto nul = prefix + std::string("\0", 1);
      const auto suffixA = prefix + std::string("\0a", 2);
      const auto suffixB = prefix + std::string("\0b", 2);
      checkStoredKeys(
          {makeNullableFlatVector<std::string>(
              {prefix,
               nul,
               suffixA,
               suffixB,
               suffixA,
               prefix + std::string("\0a\0", 3),
               std::nullopt},
              type)},
          {{0, 1, 2, 3, 2, 4, 5}});
    }
  }
}

TEST_F(JoinRowAccessTest, StoredKeyLargeStringTailAndLength) {
  // Differences lie well beyond the stored prefix and normal page size.
  const std::string original(65536, 'q');
  auto last = original;
  last.back() = 'r';
  auto middle = original;
  middle[32768] = '\0';
  for (const auto& type : std::vector<TypePtr>{VARCHAR(), VARBINARY()}) {
    checkStoredKeys(
        {makeFlatVector<std::string>(
            {original, last, original + "q", middle, original, middle}, type)},
        {{0, 1, 2, 3, 0, 3}},
        false);
  }
}

TEST_F(JoinRowAccessTest, StoredKeyFloatingAdjacentFiniteValues) {
  const auto check = [&](auto sample) {
    using T = decltype(sample);
    const auto one = T(1);
    const auto below = std::nextafter(one, T(0));
    const auto above = std::nextafter(one, T(2));
    const auto maximum = std::numeric_limits<T>::max();
    const auto belowMaximum = std::nextafter(maximum, T(0));
    checkStoredKeys(
        {makeFlatVector<T>(
            {one,
             below,
             above,
             -one,
             -below,
             -above,
             maximum,
             belowMaximum,
             one,
             above})},
        {{0, 1, 2, 3, 4, 5, 6, 7, 0, 2}},
        false);
  };
  check(float{});
  check(double{});
}

TEST_F(JoinRowAccessTest, StoredKeyFloatingSubnormalBoundaries) {
  const auto check = [&](auto sample) {
    using T = decltype(sample);
    const auto smallest = std::numeric_limits<T>::denorm_min();
    const auto second = std::nextafter(smallest, T(1));
    const auto normal = std::numeric_limits<T>::min();
    const auto largestSubnormal = std::nextafter(normal, T(0));
    checkStoredKeys(
        {makeNullableFlatVector<T>(
            {T(0),
             -T(0),
             smallest,
             second,
             -smallest,
             -second,
             largestSubnormal,
             normal,
             -largestSubnormal,
             -normal,
             smallest,
             std::nullopt,
             std::nullopt})},
        {{0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 1, 9, 9}});
  };
  check(float{});
  check(double{});
}

TEST_F(JoinRowAccessTest, StoredKeyFloatingNanPayloads) {
  const auto check =
      [&](auto sample, auto firstBits, auto secondBits, auto negativeBits) {
        using T = decltype(sample);
        static_assert(sizeof(T) == sizeof(firstBits));
        T first;
        T second;
        T negative;
        std::memcpy(&first, &firstBits, sizeof(T));
        std::memcpy(&second, &secondBits, sizeof(T));
        std::memcpy(&negative, &negativeBits, sizeof(T));
        ASSERT_TRUE(std::isnan(first));
        ASSERT_TRUE(std::isnan(second));
        ASSERT_TRUE(std::isnan(negative));
        auto input = makeNullableFlatVector<T>(
            {first, second, negative, first, T(0), T(1), std::nullopt});
        auto canonical =
            makeFlatVector<T>({std::numeric_limits<T>::quiet_NaN()});
        std::vector<uint64_t> bmHashes(input->size());
        for (auto row = 0; row < input->size(); ++row) {
          // BM normalizes all scalar NaN payloads; vector/legacy retain their
          // bits.
          bmHashes[row] =
              row < 4 ? canonical->hashValueAt(0) : input->hashValueAt(row);
        }
        checkStoredKeys({input}, {{0, 0, 0, 0, 1, 2, 3}}, true, {bmHashes});
      };
  check(
      float{},
      uint32_t(0x7fc00001),
      uint32_t(0x7fc12345),
      uint32_t(0xffc00002));
  check(
      double{},
      uint64_t(0x7ff8000000000001ULL),
      uint64_t(0x7ff8123456789abcULL),
      uint64_t(0xfff8000000000002ULL));
}

TEST_F(JoinRowAccessTest, StoredKeyHugeintLimitsAndLowWordCarry) {
  const auto minimum = std::numeric_limits<int128_t>::lowest();
  const auto maximum = std::numeric_limits<int128_t>::max();
  const auto lowWordMaximum = HugeInt::build(0, UINT64_MAX);
  const auto highWordOne = HugeInt::build(1, 0);
  checkStoredKeys(
      {makeNullableFlatVector<int128_t>(
          {minimum,
           minimum + 1,
           maximum,
           maximum - 1,
           lowWordMaximum,
           highWordOne,
           -lowWordMaximum,
           -highWordOne,
           minimum,
           maximum,
           std::nullopt},
          HUGEINT())},
      {{0, 1, 2, 3, 4, 5, 6, 7, 0, 2, 8}});
}

TEST_F(JoinRowAccessTest, StoredKeyDecimalMaximumPrecisionAndScale) {
  const auto check = [&](auto sample, int precision) {
    using T = decltype(sample);
    T bound = 1;
    for (auto digit = 0; digit < precision; ++digit) {
      bound *= 10;
    }
    --bound;
    for (auto scale : {0, precision}) {
      SCOPED_TRACE(scale);
      checkStoredKeys(
          {makeFlatVector<T>(
              {-bound,
               -bound + 1,
               T(-1),
               T(0),
               T(1),
               bound - 1,
               bound,
               -bound,
               bound},
              DECIMAL(precision, scale))},
          {{0, 1, 2, 3, 4, 5, 6, 0, 6}},
          false);
    }
  };
  check(int64_t{}, 18);
  check(int128_t{}, 38);
}

TEST_F(JoinRowAccessTest, StoredKeyTimestampLimitsAndSecondBoundaries) {
  checkStoredKeys(
      {makeNullableFlatVector<Timestamp>(
          {Timestamp(Timestamp::kMinSeconds, 0),
           Timestamp(Timestamp::kMinSeconds, 1),
           Timestamp(Timestamp::kMaxSeconds, Timestamp::kMaxNanos),
           Timestamp(Timestamp::kMaxSeconds, Timestamp::kMaxNanos - 1),
           Timestamp(-1, Timestamp::kMaxNanos),
           Timestamp(0, 0),
           Timestamp(0, 1),
           Timestamp(0, Timestamp::kMaxNanos),
           Timestamp(1, 0),
           Timestamp(Timestamp::kMinSeconds, 0),
           Timestamp(Timestamp::kMaxSeconds, Timestamp::kMaxNanos),
           std::nullopt},
          TIMESTAMP())},
      {{0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 2, 9}});
}

TEST_F(JoinRowAccessTest, StoredKeyDictionaryOwnNullsOverrideValues) {
  auto integers = BaseVector::wrapInDictionary(
      makeNulls({false, true, false, false, true, false}),
      makeIndices({1, 1, 0, 1, 2, 2}),
      6,
      makeNullableFlatVector<int64_t>({std::nullopt, 41, 73}));
  checkStoredKeys({integers}, {{0, 1, 1, 0, 1, 2}});
  auto strings = BaseVector::wrapInDictionary(
      makeNulls({false, true, false, false, true, false}),
      makeIndices({1, 1, 0, 1, 2, 2}),
      6,
      makeNullableFlatVector<std::string>(
          {std::nullopt, std::string(80, 'a'), "inline"}));
  checkStoredKeys({strings}, {{0, 1, 1, 0, 1, 2}});
}

TEST_F(JoinRowAccessTest, StoredKeyNestedDictionaryNullsAndRemappedIndices) {
  auto inner = BaseVector::wrapInDictionary(
      makeNulls({false, true, false, false, false}),
      makeIndices({2, 0, 3, 1, 2}),
      5,
      makeNullableFlatVector<int64_t>({11, std::nullopt, 22, 33}));
  auto middle = BaseVector::wrapInDictionary(
      makeNulls({false, false, false, false, true, false}),
      makeIndices({2, 0, 1, 3, 0, 4}),
      6,
      inner);
  auto outer = BaseVector::wrapInDictionary(
      makeNulls({false, false, false, false, false, true, false, false}),
      makeIndices({5, 3, 0, 2, 4, 0, 1, 0}),
      8,
      middle);
  // Nulls originate in the base and in all three dictionary layers.
  checkStoredKeys({outer}, {{0, 1, 2, 1, 1, 1, 0, 2}});
}

TEST_F(JoinRowAccessTest, StoredKeyConstantNonzeroIndicesAcrossKinds) {
  checkStoredKeys(
      {BaseVector::wrapInConstant(
          5, 2, makeFlatVector<int64_t>({91, 92, -17, 93}))},
      {{0, 0, 0, 0, 0}},
      false);
  checkStoredKeys(
      {BaseVector::wrapInConstant(
          5, 1, makeFlatVector<bool>({false, true, false}))},
      {{0, 0, 0, 0, 0}},
      false);
  auto arrays = makeNullableArrayVector<int64_t>(
      {{{{91}}}, {{{17, std::nullopt, -3}}}, std::nullopt});
  checkStoredKeys(
      {BaseVector::wrapInConstant(5, 1, arrays)}, {{0, 0, 0, 0, 0}}, false);
  checkStoredKeys(
      {BaseVector::wrapInConstant(5, 2, arrays)}, {{0, 0, 0, 0, 0}});
}

TEST_F(JoinRowAccessTest, StoredKeyConstantsOverDictionaryNullSources) {
  auto dictionary = BaseVector::wrapInDictionary(
      makeNulls({false, false, true, false, false}),
      makeIndices({2, 3, 1, 0, 1}),
      5,
      makeNullableFlatVector<std::string>(
          {std::nullopt, "inline", "unused", std::string(96, 'd')}));
  // Select a long value, a dictionary null, a base null, and an inline value.
  for (vector_size_t index : {1, 2, 3, 4}) {
    SCOPED_TRACE(index);
    checkStoredKeys(
        {BaseVector::wrapInConstant(4, index, dictionary)}, {{0, 0, 0, 0}});
  }
}

TEST_F(JoinRowAccessTest, StoredKeyMixedNullabilityCrossesBitmapBytes) {
  constexpr int32_t kKeys = 24;
  constexpr int32_t kRows = 6;
  std::vector<VectorPtr> keys;
  std::vector<bool> nullable;
  std::vector<std::vector<int32_t>> classes;
  for (int32_t column = 0; column < kKeys; ++column) {
    const bool canBeNull = column % 4 != 0;
    nullable.push_back(canBeNull);
    const int64_t value = 1000 + column;
    if (canBeNull && column % 2 == 0) {
      keys.push_back(makeNullableFlatVector<int64_t>(
          {value, std::nullopt, value + 1, value, std::nullopt, value + 1}));
      classes.push_back({0, 1, 2, 0, 1, 2});
    } else if (canBeNull) {
      keys.push_back(makeNullableFlatVector<int64_t>(
          {std::nullopt, value, value + 1, std::nullopt, value, value + 1}));
      classes.push_back({0, 1, 2, 0, 1, 2});
    } else {
      keys.push_back(makeFlatVector<int64_t>(
          {value, value, value + 1, value, value, value + 1}));
      classes.push_back({0, 0, 1, 0, 0, 1});
    }
  }
  auto columns = keys;
  columns.push_back(makeFlatVector<int64_t>({0, 1, 2, 3, 4, 5}));
  nullable.push_back(false);
  auto input = makeRowVector(columns);
  auto legacy = makeLegacyHarness(input, true, kKeys, true, true);
  auto bm = makeBmHarness(input, nullable, kKeys, true, true);
  // Eighteen nullable keys require three bitmap bytes despite interleaved
  // non-nullable keys. Different payloads must not affect key equality.
  for (int32_t column = 0; column < kKeys; ++column) {
    SCOPED_TRACE(column);
    for (int32_t left = 0; left < kRows; ++left) {
      for (int32_t right = 0; right < kRows; ++right) {
        const bool equal = classes[column][left] == classes[column][right];
        EXPECT_EQ(
            equal,
            legacy.access->equalsStored(
                legacy.rows[left], legacy.rows[right], column));
        EXPECT_EQ(
            equal,
            bm.access->equalsStored(bm.rows[left], bm.rows[right], column));
      }
    }
    std::vector<uint64_t> expected(kRows + 2, 0xfedcba9876543210ULL);
    for (int32_t row = 0; row < kRows; ++row) {
      expected[row + 1] = keys[column]->hashValueAt(row);
    }
    auto legacyHashes = std::vector<uint64_t>(kRows + 2, expected.front());
    auto bmHashes = legacyHashes;
    legacy.access->hashRows(
        folly::Range<char**>(legacy.rows.data(), legacy.rows.size()),
        column,
        false,
        legacyHashes.data() + 1);
    bm.access->hashRows(
        folly::Range<char**>(bm.rows.data(), bm.rows.size()),
        column,
        false,
        bmHashes.data() + 1);
    EXPECT_EQ(expected, legacyHashes);
    EXPECT_EQ(expected, bmHashes);
  }
}

TEST_F(JoinRowAccessTest, StoredKeyHashOverwriteAtNonzeroColumns) {
  std::vector<VectorPtr> keys{
      makeFlatVector<int64_t>({11, 12, 13, 14}),
      makeNullableFlatVector<std::string>(
          {std::string(80, 's'), std::nullopt, "inline", ""}),
      makeNullableArrayVector<int64_t>(
          {{{{1, std::nullopt}}},
           std::nullopt,
           std::vector<std::optional<int64_t>>{},
           {{{3, 2}}}})};
  auto input = makeRowVector(keys);
  auto legacy = makeLegacyHarness(input, true, keys.size(), false, false);
  auto bm =
      makeBmHarness(input, {false, true, true}, keys.size(), false, false);
  const uint64_t max = std::numeric_limits<uint64_t>::max();
  const auto check = [&](auto& harness) {
    std::vector<uint64_t> hashes{0x1234, 0, max, 1ULL << 63, max - 1, 0x5678};
    auto expected = hashes;
    // Reordering and repeating columns exercises replacement of prior output.
    for (int32_t column : {2, 1, 2, 0, 1}) {
      SCOPED_TRACE(column);
      for (int32_t row = 0; row < input->size(); ++row) {
        expected[row + 1] = keys[column]->hashValueAt(row);
      }
      harness.access->hashRows(
          folly::Range<char**>(harness.rows.data(), harness.rows.size()),
          column,
          false,
          hashes.data() + 1);
      EXPECT_EQ(expected, hashes);
    }
  };
  check(legacy);
  check(bm);
}

TEST_F(JoinRowAccessTest, StoredKeyHashRepeatedMixAndResetWithExtremeSeeds) {
  std::vector<VectorPtr> keys{
      makeNullableFlatVector<int64_t>({1, std::nullopt, -1, 0}),
      makeNullableFlatVector<std::string>(
          {std::nullopt, "", std::string(80, 'x'), "same"}),
      makeFlatVector<int32_t>({31, 32, 33, 34})};
  auto input = makeRowVector(keys);
  auto legacy = makeLegacyHarness(input, true, keys.size(), false, false);
  auto bm =
      makeBmHarness(input, {true, true, false}, keys.size(), false, false);
  const uint64_t max = std::numeric_limits<uint64_t>::max();
  const auto check = [&](auto& harness) {
    std::vector<uint64_t> hashes{0x1234, 0, max, 1ULL << 63, max - 1, 0x5678};
    auto expected = hashes;
    for (const auto& [column, mix] : std::vector<std::pair<int32_t, bool>>{
             {1, true},
             {1, true},
             {2, true},
             {1, false},
             {0, true},
             {2, false},
             {2, true},
             {0, false},
             {0, false}}) {
      SCOPED_TRACE(::testing::Message() << column << ", mix=" << mix);
      for (int32_t row = 0; row < input->size(); ++row) {
        const auto hash = keys[column]->hashValueAt(row);
        expected[row + 1] = mix ? bits::hashMix(expected[row + 1], hash) : hash;
      }
      harness.access->hashRows(
          folly::Range<char**>(harness.rows.data(), harness.rows.size()),
          column,
          mix,
          hashes.data() + 1);
      EXPECT_EQ(expected, hashes);
    }
  };
  check(legacy);
  check(bm);
}

TEST_F(JoinRowAccessTest, StoredKeyHashLargeScatterSubrangesAndOutputOffsets) {
  constexpr vector_size_t kRows = 257;
  std::vector<VectorPtr> keys{
      makeFlatVector<int64_t>(kRows, [](auto row) { return row % 23; }),
      makeFlatVector<int32_t>(kRows, [](auto row) { return row * 31 - 1000; })};
  for (vector_size_t row = 0; row < kRows; row += 11) {
    keys[1]->setNull(row, true);
  }
  auto input = makeRowVector(keys);
  auto legacy = makeLegacyHarness(input, true, keys.size(), false, false);
  auto bm = makeBmHarness(input, {false, true}, keys.size(), false, false);
  std::vector<vector_size_t> selected;
  for (vector_size_t index = 0; index < 2 * kRows + 3; ++index) {
    selected.push_back((index * 67 + 19) % kRows);
  }
  const auto check = [&](auto& harness) {
    std::vector<char*> rows;
    for (auto index : selected) {
      rows.push_back(harness.rows[index]);
    }
    for (const auto& [begin, count] : std::vector<std::pair<size_t, size_t>>{
             {0, selected.size()},
             {3, 257},
             {256, 1},
             {selected.size() - 5, 5}}) {
      for (bool mix : {false, true}) {
        SCOPED_TRACE(
            ::testing::Message() << begin << ", " << count << ", " << mix);
        const uint64_t guard = 0x87654321fedcba98ULL;
        std::vector<uint64_t> hashes(count + 9, guard);
        for (size_t index = 0; index < count; ++index) {
          hashes[index + 4] = index % 2 == 0
              ? std::numeric_limits<uint64_t>::max() - index
              : index;
        }
        auto expected = hashes;
        for (size_t index = 0; index < count; ++index) {
          const auto hash = keys[1]->hashValueAt(selected[begin + index]);
          expected[index + 4] =
              mix ? bits::hashMix(expected[index + 4], hash) : hash;
        }
        harness.access->hashRows(
            folly::Range<char**>(rows.data() + begin, count),
            1,
            mix,
            hashes.data() + 4);
        EXPECT_EQ(expected, hashes);
      }
    }
  };
  check(legacy);
  check(bm);
}

TEST_F(JoinRowAccessTest, StoredKeyHashEmptyRangePreservesAllOutput) {
  auto input = makeRowVector(
      {makeFlatVector<int64_t>({11, 22}),
       makeNullableFlatVector<std::string>({std::nullopt, "x"})});
  auto legacy = makeLegacyHarness(input, true, 2, false, false);
  auto bm = makeBmHarness(input, {false, true}, 2, false, false);
  const auto check = [&](auto& harness) {
    std::vector<uint64_t> hashes{0, std::numeric_limits<uint64_t>::max(), 42};
    const auto expected = hashes;
    for (int32_t column : {0, 1}) {
      for (bool mix : {false, true}) {
        // An empty subrange at the end must not touch surrounding output.
        harness.access->hashRows(
            folly::Range<char**>(
                harness.rows.data() + harness.rows.size(), size_t{0}),
            column,
            mix,
            hashes.data() + 1);
        EXPECT_EQ(expected, hashes);
      }
    }
  };
  check(legacy);
  check(bm);
}

TEST_F(JoinRowAccessTest, StoredKeyNestedArrayDistinguishesNullAndEmpty) {
  auto elements = makeNullableArrayVector<int64_t>(
      {std::nullopt,
       std::vector<std::optional<int64_t>>{},
       std::vector<std::optional<int64_t>>{},
       std::vector<std::optional<int64_t>>{std::nullopt}});
  // [null], [[]], [], null, [[]], [[null]].
  auto arrays = makeArrayVector({0, 1, 2, 2, 2, 3}, elements, {3});
  checkStoredKeys({arrays}, {{0, 1, 2, 3, 1, 4}});
}

TEST_F(JoinRowAccessTest, StoredKeyMapArrayValuesPreserveNullAndOrder) {
  auto values = makeNullableArrayVector<int64_t>(
      {{{{1, 2}}},
       std::nullopt,
       std::nullopt,
       {{{1, 2}}},
       {{{2, 1}}},
       std::nullopt,
       {{{1, 2}}},
       std::vector<std::optional<int64_t>>{}});
  auto keys = makeFlatVector<int64_t>({1, 2, 2, 1, 1, 2, 1, 2});
  auto maps = makeMapVector({0, 2, 4, 6, 8, 8}, keys, values, {5});
  // Reordering map entries is equal; reordering an array value is not.
  checkStoredKeys({maps}, {{0, 0, 1, 2, 3, 4}});
}

TEST_F(JoinRowAccessTest, StoredKeyArrayOfMapsPreservesElementOrder) {
  auto maps = makeNullableMapVector<int64_t, int64_t>(
      {{{{1, 10}, {2, 20}}},
       {{{3, std::nullopt}}},
       {{{2, 20}, {1, 10}}},
       {{{3, std::nullopt}}},
       {{{3, std::nullopt}}},
       {{{1, 10}, {2, 20}}},
       std::nullopt,
       std::vector<std::pair<int64_t, std::optional<int64_t>>>{}});
  auto arrays = makeArrayVector({0, 2, 4, 6, 7, 8, 8}, maps, {6});
  checkStoredKeys({arrays}, {{0, 0, 1, 2, 3, 4, 5}});
}

TEST_F(JoinRowAccessTest, StoredKeyRowAllNullFieldsDifferFromNullRow) {
  auto rows = makeRowVector(
      {makeNullableFlatVector<int64_t>(
           {std::nullopt, std::nullopt, 7, 7, std::nullopt, std::nullopt}),
       makeNullableFlatVector<std::string>(
           {std::nullopt, std::nullopt, "x", "x", "", std::nullopt})});
  rows->setNull(1, true);
  rows->setNull(2, true);
  checkStoredKeys({rows}, {{0, 1, 1, 2, 3, 0}});
}

TEST_F(JoinRowAccessTest, StoredKeyNestedRowNullMasks) {
  auto inner = makeRowVector(
      {makeNullableFlatVector<int64_t>(
           {std::nullopt, std::nullopt, std::nullopt, 9, std::nullopt}),
       makeNullableFlatVector<std::string>(
           {std::nullopt, std::nullopt, std::nullopt, "x", std::nullopt})});
  inner->setNull(1, true);
  inner->setNull(3, true);
  auto outer = makeRowVector({inner, makeFlatVector<int64_t>({1, 1, 1, 1, 1})});
  outer->setNull(4, true);
  checkStoredKeys({outer}, {{0, 1, 0, 1, 2}});
}

TEST_F(JoinRowAccessTest, StoredKeyComplexDictionaryOwnNulls) {
  auto arrays = makeNullableArrayVector<int64_t>(
      {{{{1, std::nullopt}}},
       {{{2}}},
       std::nullopt,
       std::vector<std::optional<int64_t>>{}});
  auto dictionary = BaseVector::wrapInDictionary(
      makeNulls(7, [](auto row) { return row == 1 || row == 5; }),
      makeIndices({0, 0, 2, 0, 3, 1, 1}),
      7,
      arrays);
  checkStoredKeys({dictionary}, {{0, 1, 1, 0, 2, 1, 3}});
  auto nested = wrapInDictionary(makeIndices({6, 5, 3, 2, 0, 4}), dictionary);
  checkStoredKeys({nested}, {{0, 1, 2, 1, 2, 3}});
}

TEST_F(JoinRowAccessTest, StoredKeyComplexConstantEncodings) {
  auto arrays =
      makeNullableArrayVector<int64_t>({{{{1, std::nullopt}}}, std::nullopt});
  auto maps = makeNullableMapVector<int64_t, int64_t>(
      {{{{1, std::nullopt}, {2, 3}}}, std::nullopt});
  auto rows = makeRowVector({makeFlatVector<int64_t>({7, 8}), arrays, maps});
  rows->setNull(1, true);
  for (const VectorPtr& values : std::vector<VectorPtr>{arrays, maps, rows}) {
    SCOPED_TRACE(values->type()->toString());
    checkStoredKeys(
        {BaseVector::wrapInConstant(4, 0, values)}, {{0, 0, 0, 0}}, false);
    checkStoredKeys({BaseVector::wrapInConstant(4, 1, values)}, {{0, 0, 0, 0}});
  }
}

TEST_F(JoinRowAccessTest, StoredKeyComplexLongStringSerialization) {
  const std::string longString(4097, 's');
  auto changedSuffix = longString;
  changedSuffix.back() = 't';
  auto changedPrefix = longString;
  changedPrefix.front() = 't';
  const std::string binary("a\0b\0c", 5);
  auto arrays = makeNullableArrayVector<std::string>(
      {{{{longString, binary, std::nullopt}}},
       {{{longString, binary, std::nullopt}}},
       {{{changedSuffix, binary, std::nullopt}}},
       {{{changedPrefix, binary, std::nullopt}}},
       {{{longString, "a", std::nullopt}}}});
  auto maps = makeMapVector<int64_t, std::string>(
      {{{1, longString}, {2, binary}},
       {{2, binary}, {1, longString}},
       {{1, changedSuffix}, {2, binary}},
       {{1, changedPrefix}, {2, binary}},
       {{1, longString}, {2, "a"}}});
  auto rows = makeRowVector({arrays, maps});
  checkStoredKeys(
      {arrays, maps, rows},
      {{0, 0, 1, 2, 3}, {0, 0, 1, 2, 3}, {0, 0, 1, 2, 3}},
      false);
}

TEST_F(JoinRowAccessTest, StoredKeyComplexEqualityAndHashAfterReload) {
  const std::string longString(4097, 'r');
  auto arrays = makeNullableArrayVector<std::string>(
      {{{{longString, std::nullopt}}},
       {{{longString, std::nullopt}}},
       std::vector<std::optional<std::string>>{},
       std::nullopt,
       {{{"different"}}}});
  auto maps = makeNullableMapVector<int64_t, int64_t>(
      {{{{1, 10}, {2, std::nullopt}}},
       {{{2, std::nullopt}, {1, 10}}},
       std::vector<std::pair<int64_t, std::optional<int64_t>>>{},
       std::nullopt,
       {{{1, 20}}}});
  auto nested = makeRowVector({arrays, maps});
  nested->setNull(3, true);
  std::vector<VectorPtr> keys{
      arrays,
      maps,
      nested,
      makeNullableFlatVector<std::string>(
          {longString, longString, "", std::nullopt, "different"})};
  auto input = makeRowVector(keys);
  auto bm = makeBmHarness(input, {true, true, true, true}, 4, false, false);
  const std::vector<int32_t> classes{0, 0, 1, 2, 3};
  const auto check = [&](const std::vector<char*>& rows) {
    ASSERT_EQ(input->size(), rows.size());
    for (auto column = 0; column < keys.size(); ++column) {
      SCOPED_TRACE(column);
      for (auto left = 0; left < rows.size(); ++left) {
        for (auto right = 0; right < rows.size(); ++right) {
          EXPECT_EQ(
              classes[left] == classes[right],
              bm.access->equalsStored(rows[left], rows[right], column));
        }
      }
    }
    std::vector<char*> reordered{rows[4], rows[0], rows[3], rows[0], rows[2]};
    const std::array<int32_t, 5> indices{4, 0, 3, 0, 2};
    for (bool mixFirst : {false, true}) {
      std::vector<uint64_t> hashes(indices.size(), 0x1234);
      auto expected = hashes;
      for (auto column = 0; column < keys.size(); ++column) {
        const bool mix = mixFirst || column > 0;
        for (auto index = 0; index < indices.size(); ++index) {
          const auto hash = keys[column]->hashValueAt(indices[index]);
          expected[index] = mix ? bits::hashMix(expected[index], hash) : hash;
        }
        bm.access->hashRows(
            {reordered.data(), reordered.size()}, column, mix, hashes.data());
        EXPECT_EQ(expected, hashes);
      }
    }
  };
  check(bm.rows);
  auto segment = bm.container->spillActiveSegment();
  // Only use pointers owned by the active read session after spilling.
  bm.rows.clear();
  for (auto pass = 0; pass < 2; ++pass) {
    auto session = bm.container->beginBulkReadSegments({&segment, 1});
    auto loaded = session.loadRows();
    check(loaded);
  }
  bm.container->releaseSegment(segment);
}

TEST_F(JoinRowAccessTest, StoredKeyEqualityAcrossPinnedSegments) {
  auto arrays = makeNullableArrayVector<std::string>(
      {{{{std::string(4097, 'p'), std::nullopt}}},
       std::nullopt,
       std::vector<std::optional<std::string>>{}});
  auto input = makeRowVector({arrays});
  auto bm = makeBmHarness(input, {true}, 1, false, false);
  auto first = bm.container->spillActiveSegment();
  bm.rows.clear();
  auto reordered =
      makeRowVector({wrapInDictionary(makeIndices({2, 0, 1}), arrays)});
  bm.container->appendBatch(reordered, bm::kDefaultPartition);
  auto second = bm.container->spillActiveSegment();
  auto firstSession = bm.container->beginBulkReadSegments({&first, 1});
  auto secondSession = bm.container->beginBulkReadSegments({&second, 1});
  auto firstRows = firstSession.loadRows();
  auto secondRows = secondSession.loadRows();
  ASSERT_EQ(3, firstRows.size());
  ASSERT_EQ(3, secondRows.size());
  const std::array<int32_t, 3> secondClasses{2, 0, 1};
  for (auto left = 0; left < firstRows.size(); ++left) {
    for (auto right = 0; right < secondRows.size(); ++right) {
      const bool equal = left == secondClasses[right];
      EXPECT_EQ(
          equal,
          bm.access->equalsStored(firstRows[left], secondRows[right], 0));
      EXPECT_EQ(
          equal,
          bm.access->equalsStored(secondRows[right], firstRows[left], 0));
    }
  }
  std::vector<char*> mixed{
      firstRows[0],
      secondRows[1],
      firstRows[1],
      secondRows[2],
      firstRows[2],
      secondRows[0]};
  for (bool mix : {false, true}) {
    std::vector<uint64_t> hashes(mixed.size(), 0x4567);
    auto expected = hashes;
    for (auto index = 0; index < mixed.size(); ++index) {
      const auto hash = arrays->hashValueAt(index / 2);
      expected[index] = mix ? bits::hashMix(expected[index], hash) : hash;
    }
    bm.access->hashRows({mixed.data(), mixed.size()}, 0, mix, hashes.data());
    EXPECT_EQ(expected, hashes);
  }
  firstSession = {};
  secondSession = {};
  bm.container->releaseSegment(first);
  bm.container->releaseSegment(second);
}

TEST_F(JoinRowAccessTest, StoredKeyEqualityAndHashScalarBoundaries) {
  checkStoredKeys(
      {makeNullableFlatVector<bool>(
          {false, true, false, std::nullopt, std::nullopt})},
      {{0, 1, 0, 2, 2}});
  const auto checkIntegers = [&](auto sample) {
    using T = decltype(sample);
    const auto min = std::numeric_limits<T>::lowest();
    const auto max = std::numeric_limits<T>::max();
    checkStoredKeys(
        {makeNullableFlatVector<T>(
            {min, max, 0, min, -1, std::nullopt, std::nullopt})},
        {{0, 1, 2, 0, 3, 4, 4}});
    checkStoredKeys(
        {makeFlatVector<T>({min, max, 0, min, -1})}, {{0, 1, 2, 0, 3}}, false);
  };
  checkIntegers(int8_t{});
  checkIntegers(int16_t{});
  checkIntegers(int32_t{});
  checkIntegers(int64_t{});
  for (const auto& type : std::vector<TypePtr>{HUGEINT(), DECIMAL(30, 2)}) {
    checkStoredKeys(
        {makeNullableFlatVector<int128_t>(
            {HugeInt::build(1, 7),
             HugeInt::build(2, 7),
             HugeInt::build(1, 8),
             HugeInt::build(1, 7),
             -HugeInt::build(1, 7),
             std::nullopt},
            type)},
        {{0, 1, 2, 0, 3, 4}});
  }
  checkStoredKeys(
      {makeNullableFlatVector<int64_t>(
          {-9999999999LL, 0, 9999999999LL, 0, std::nullopt}, DECIMAL(10, 2))},
      {{0, 1, 2, 1, 3}});
  checkStoredKeys(
      {makeNullableFlatVector<int32_t>({-1, 0, 1, -1, std::nullopt}, DATE())},
      {{0, 1, 2, 0, 3}});
  checkStoredKeys(
      {makeNullableFlatVector<Timestamp>(
          {Timestamp(1, 7),
           Timestamp(1, 8),
           Timestamp(2, 7),
           Timestamp(1, 7),
           std::nullopt},
          TIMESTAMP())},
      {{0, 1, 2, 0, 3}});
}

TEST_F(JoinRowAccessTest, StoredKeyEqualityAndHashNanAndSignedZero) {
  const auto check = [&](auto sample) {
    using T = decltype(sample);
    const auto nan = std::numeric_limits<T>::quiet_NaN();
    const auto inf = std::numeric_limits<T>::infinity();
    auto input = makeNullableFlatVector<T>(
        {nan,
         -nan,
         T(0),
         -T(0),
         inf,
         -inf,
         std::numeric_limits<T>::max(),
         std::numeric_limits<T>::denorm_min(),
         std::nullopt,
         std::nullopt});
    std::vector<uint64_t> bmHashes(input->size());
    for (auto row = 0; row < input->size(); ++row) {
      bmHashes[row] = input->hashValueAt(row);
    }
    // BM canonicalizes scalar NaNs; legacy/vector hashing preserves their
    // representation. Preserve both existing contracts rather than requiring
    // cross-backend hash parity for non-canonical NaNs.
    bmHashes[1] = bmHashes[0];
    checkStoredKeys(
        {input}, {{0, 0, 1, 1, 2, 3, 4, 5, 6, 6}}, true, {bmHashes});
  };
  check(float{});
  check(double{});
}

TEST_F(JoinRowAccessTest, StoredKeyEqualityAndHashStringsAndEncodings) {
  const std::string longKey(80, 'x');
  const std::string binary("a\0b", 3);
  for (const auto& type : std::vector<TypePtr>{VARCHAR(), VARBINARY()}) {
    auto base = makeNullableFlatVector<std::string>(
        {"",
         "inline",
         longKey,
         binary,
         longKey,
         std::nullopt,
         std::string(12, 'x'),
         std::string(13, 'x'),
         std::string(80, 'y')},
        type);
    checkStoredKeys({base}, {{0, 1, 2, 3, 2, 4, 5, 6, 7}});
    auto dictionary = wrapInDictionary(makeIndices({5, 4, 1, 2, 0, 5}), base);
    checkStoredKeys({dictionary}, {{0, 1, 2, 1, 3, 0}});
    auto nested = wrapInDictionary(makeIndices({3, 0, 1, 2}), dictionary);
    checkStoredKeys({nested}, {{0, 1, 0, 2}});
    checkStoredKeys(
        {BaseVector::wrapInConstant(3, 2, base)}, {{0, 0, 0}}, false);
    checkStoredKeys({BaseVector::wrapInConstant(3, 5, base)}, {{0, 0, 0}});
  }
}

TEST_F(JoinRowAccessTest, StoredKeyEqualityAndHashComplexValues) {
  auto arrays = makeNullableArrayVector<std::string>(
      {{{{std::string(80, 'a'), std::nullopt, "x"}}},
       {{{"x", std::nullopt, std::string(80, 'a')}}},
       {{{std::string(80, 'a'), std::nullopt, "x"}}},
       std::vector<std::optional<std::string>>{},
       std::nullopt,
       std::nullopt});
  checkStoredKeys({arrays}, {{0, 1, 0, 2, 3, 3}});
  auto maps = makeNullableMapVector<int64_t, std::string>(
      {{{{1, std::string(80, 'm')}, {2, std::nullopt}}},
       {{{2, std::nullopt}, {1, std::string(80, 'm')}}},
       {{{1, "different"}, {2, std::nullopt}}},
       std::vector<std::pair<int64_t, std::optional<std::string>>>{},
       std::nullopt,
       std::nullopt});
  checkStoredKeys({maps}, {{0, 0, 1, 2, 3, 3}});
  auto rows = makeRowVector(
      {makeNullableFlatVector<int64_t>(
           {1, 1, 1, 2, std::nullopt, std::nullopt}),
       arrays});
  checkStoredKeys({rows}, {{0, 1, 0, 2, 3, 3}});
  rows->setNull(4, true);
  checkStoredKeys({rows}, {{0, 1, 0, 2, 3, 4}});
  checkStoredKeys(
      {wrapInDictionary(makeIndices({4, 2, 0, 1}), rows)}, {{0, 1, 1, 2}});
}

TEST_F(JoinRowAccessTest, StoredKeyHashMixesSelectedColumnsInOrder) {
  checkStoredKeys(
      {makeNullableFlatVector<int64_t>({1, 1, 2, std::nullopt, 1}),
       makeNullableFlatVector<std::string>({"a", "b", "a", "a", std::nullopt}),
       makeNullableFlatVector<int64_t>({3, 3, 3, 3, 4})},
      {{0, 0, 1, 2, 0}, {0, 1, 0, 0, 2}, {0, 0, 0, 0, 1}});
}

TEST_F(JoinRowAccessTest, BmEqualsDecodedMatchesLegacyForWrappedInputs) {
  auto booleanInput = makeRowVector({
      makeNullableFlatVector<bool>({true, false, std::nullopt, true}),
      makeFlatVector<int64_t>({10, 11, 12, 13}),
  });
  auto booleanLegacy = makeLegacyHarness(booleanInput, true, 1, true, true);
  auto booleanBm = makeBmHarness(booleanInput, {true, false}, 1, true, true);
  auto booleanProbeBase =
      makeNullableFlatVector<bool>({std::nullopt, false, true, false});
  auto booleanProbe =
      wrapInDictionary(makeIndices({2, 1, 0, 3}), booleanProbeBase);
  expectEqualityParityWithDecoded(
      *booleanLegacy.access,
      booleanLegacy.rows,
      booleanProbe,
      {{0, 0}, {1, 1}, {2, 2}},
      {{0, 1}, {1, 0}, {3, 1}});
  expectEqualityParityWithDecoded(
      *booleanBm.access,
      booleanBm.rows,
      booleanProbe,
      {{0, 0}, {1, 1}, {2, 2}},
      {{0, 1}, {1, 0}, {3, 1}});

  auto integerInput = makeRowVector({
      makeNullableFlatVector<int32_t>({17, -3, std::nullopt, 99}),
      makeFlatVector<int64_t>({20, 21, 22, 23}),
  });
  auto integerLegacy = makeLegacyHarness(integerInput, true, 1, true, true);
  auto integerBm = makeBmHarness(integerInput, {true, false}, 1, true, true);
  auto integerProbe = BaseVector::wrapInConstant(
      integerInput->size(),
      1,
      makeNullableFlatVector<int32_t>({17, -3, 44, std::nullopt}));
  expectEqualityParityWithDecoded(
      *integerLegacy.access,
      integerLegacy.rows,
      integerProbe,
      {{1, 0}},
      {{0, 0}, {2, 0}, {3, 0}});
  expectEqualityParityWithDecoded(
      *integerBm.access,
      integerBm.rows,
      integerProbe,
      {{1, 0}},
      {{0, 0}, {2, 0}, {3, 0}});

  auto hugeintInput = makeRowVector({
      makeNullableFlatVector<int128_t>(
          {HugeInt::build(0, 11), HugeInt::build(2, 7), std::nullopt},
          DECIMAL(20, 0)),
      makeFlatVector<int64_t>({30, 31, 32}),
  });
  auto hugeintLegacy = makeLegacyHarness(hugeintInput, true, 1, true, true);
  auto hugeintBm = makeBmHarness(hugeintInput, {true, false}, 1, true, true);
  auto hugeintProbeBase = makeNullableFlatVector<int128_t>(
      {HugeInt::build(2, 7), HugeInt::build(0, 11), std::nullopt},
      DECIMAL(20, 0));
  auto hugeintProbe =
      wrapInDictionary(makeIndices({1, 0, 2}), hugeintProbeBase);
  expectEqualityParityWithDecoded(
      *hugeintLegacy.access,
      hugeintLegacy.rows,
      hugeintProbe,
      {{0, 0}, {1, 1}, {2, 2}},
      {{0, 1}, {1, 0}});
  expectEqualityParityWithDecoded(
      *hugeintBm.access,
      hugeintBm.rows,
      hugeintProbe,
      {{0, 0}, {1, 1}, {2, 2}},
      {{0, 1}, {1, 0}});

  auto realNan = std::numeric_limits<float>::quiet_NaN();
  auto realInput = makeRowVector({
      makeNullableFlatVector<float>({1.5f, realNan, std::nullopt, -2.0f}),
      makeFlatVector<int64_t>({40, 41, 42, 43}),
  });
  auto realLegacy = makeLegacyHarness(realInput, true, 1, true, true);
  auto realBm = makeBmHarness(realInput, {true, false}, 1, true, true);
  auto realProbeBase =
      makeNullableFlatVector<float>({realNan, 1.5f, std::nullopt, 11.0f});
  auto realProbe = wrapInDictionary(makeIndices({1, 0, 2, 3}), realProbeBase);
  expectEqualityParityWithDecoded(
      *realLegacy.access,
      realLegacy.rows,
      realProbe,
      {{0, 0}, {1, 1}, {2, 2}},
      {{3, 0}, {0, 1}});
  expectEqualityParityWithDecoded(
      *realBm.access,
      realBm.rows,
      realProbe,
      {{0, 0}, {1, 1}, {2, 2}},
      {{3, 0}, {0, 1}});

  auto timestampInput = makeRowVector({
      makeNullableFlatVector<Timestamp>(
          {Timestamp(10, 3), Timestamp(20, 7), std::nullopt}, TIMESTAMP()),
      makeFlatVector<int64_t>({50, 51, 52}),
  });
  auto timestampLegacy = makeLegacyHarness(timestampInput, true, 1, true, true);
  auto timestampBm =
      makeBmHarness(timestampInput, {true, false}, 1, true, true);
  auto timestampProbeBase = makeNullableFlatVector<Timestamp>(
      {Timestamp(20, 7), Timestamp(10, 3), std::nullopt}, TIMESTAMP());
  auto timestampProbe =
      wrapInDictionary(makeIndices({1, 0, 2}), timestampProbeBase);
  expectEqualityParityWithDecoded(
      *timestampLegacy.access,
      timestampLegacy.rows,
      timestampProbe,
      {{0, 0}, {1, 1}, {2, 2}},
      {{0, 1}, {1, 0}});
  expectEqualityParityWithDecoded(
      *timestampBm.access,
      timestampBm.rows,
      timestampProbe,
      {{0, 0}, {1, 1}, {2, 2}},
      {{0, 1}, {1, 0}});

  auto varbinaryInput = makeRowVector({
      makeNullableFlatVector<std::string>(
          {"ab", kLongDictionaryKey, std::nullopt}, VARBINARY()),
      makeFlatVector<int64_t>({60, 61, 62}),
  });
  auto varbinaryLegacy = makeLegacyHarness(varbinaryInput, true, 1, true, true);
  auto varbinaryBm =
      makeBmHarness(varbinaryInput, {true, false}, 1, true, true);
  auto varbinaryProbe = BaseVector::wrapInConstant(
      varbinaryInput->size(),
      1,
      makeNullableFlatVector<std::string>(
          {"zz", kLongDictionaryKey}, VARBINARY()));
  expectEqualityParityWithDecoded(
      *varbinaryLegacy.access,
      varbinaryLegacy.rows,
      varbinaryProbe,
      {{1, 0}},
      {{0, 0}, {2, 0}});
  expectEqualityParityWithDecoded(
      *varbinaryBm.access,
      varbinaryBm.rows,
      varbinaryProbe,
      {{1, 0}},
      {{0, 0}, {2, 0}});

  auto arrayInput = makeRowVector({
      makeNullableArrayVector<int64_t>({
          {{1, 2, std::nullopt}},
          {{4, 5}},
          std::nullopt,
      }),
      makeFlatVector<int64_t>({70, 71, 72}),
  });
  auto arrayLegacy = makeLegacyHarness(arrayInput, true, 1, true, true);
  auto arrayBm = makeBmHarness(arrayInput, {true, false}, 1, true, true);
  auto arrayProbeBase = makeNullableArrayVector<int64_t>({
      {{4, 5}},
      {{1, 2, std::nullopt}},
      std::nullopt,
  });
  auto arrayProbe = wrapInDictionary(makeIndices({1, 0, 2}), arrayProbeBase);
  expectEqualityParityWithDecoded(
      *arrayLegacy.access,
      arrayLegacy.rows,
      arrayProbe,
      {{0, 0}, {1, 1}, {2, 2}},
      {{0, 1}, {1, 0}});
  expectEqualityParityWithDecoded(
      *arrayBm.access,
      arrayBm.rows,
      arrayProbe,
      {{0, 0}, {1, 1}, {2, 2}},
      {{0, 1}, {1, 0}});

  auto mapInput = makeRowVector({
      makeNullableMapVector<int64_t, int64_t>({
          {{{2, 20}, {1, 10}}},
          {{{5, std::nullopt}}},
          std::nullopt,
      }),
      makeFlatVector<int64_t>({80, 81, 82}),
  });
  auto mapLegacy = makeLegacyHarness(mapInput, true, 1, true, true);
  auto mapBm = makeBmHarness(mapInput, {true, false}, 1, true, true);
  auto mapProbeBase = makeNullableMapVector<int64_t, int64_t>({
      {{{1, 10}, {2, 20}}},
      {{{5, std::nullopt}}},
      std::nullopt,
  });
  auto mapProbe = wrapInDictionary(makeIndices({0, 1, 2}), mapProbeBase);
  expectEqualityParityWithDecoded(
      *mapLegacy.access,
      mapLegacy.rows,
      mapProbe,
      {{0, 0}, {1, 1}, {2, 2}},
      {{0, 1}, {1, 0}});
  expectEqualityParityWithDecoded(
      *mapBm.access,
      mapBm.rows,
      mapProbe,
      {{0, 0}, {1, 1}, {2, 2}},
      {{0, 1}, {1, 0}});

  auto rowInput = makeRowVector({
      makeRowVector(
          {makeNullableFlatVector<int64_t>({7, 8, std::nullopt}),
           makeNullableFlatVector<std::string>({"x", "y", std::nullopt})}),
      makeFlatVector<int64_t>({90, 91, 92}),
  });
  auto rowLegacy = makeLegacyHarness(rowInput, true, 1, true, true);
  auto rowBm = makeBmHarness(rowInput, {true, false}, 1, true, true);
  EXPECT_TRUE(reinterpret_cast<const StringView*>(
                  rowBm.container->layout().valueAddress(rowBm.rows[2], 0))
                  ->isInline());
  auto rowProbeBase = makeRowVector(
      {makeNullableFlatVector<int64_t>({8, 7, std::nullopt}),
       makeNullableFlatVector<std::string>({"y", "x", std::nullopt})});
  auto rowProbe = wrapInDictionary(makeIndices({1, 0, 2}), rowProbeBase);
  expectEqualityParityWithDecoded(
      *rowLegacy.access,
      rowLegacy.rows,
      rowProbe,
      {{0, 0}, {1, 1}, {2, 2}},
      {{0, 1}, {1, 0}});
  expectEqualityParityWithDecoded(
      *rowBm.access,
      rowBm.rows,
      rowProbe,
      {{0, 0}, {1, 1}, {2, 2}},
      {{0, 1}, {1, 0}});
}

TEST_F(JoinRowAccessTest, BmDirectExtractionOwnsAllTypesAndSupportsReuse) {
  auto nested = makeRowVector({
      makeNullableFlatVector<int64_t>({1, std::nullopt, -3}),
      makeNullableFlatVector<std::string>(
          {std::string(64, 'r'), std::nullopt, "inline"}),
  });
  std::vector<VectorPtr> columns{
      makeFlatVector<bool>({true, false, true}),
      makeFlatVector<int8_t>({1, -2, 3}),
      makeFlatVector<int16_t>({1, -2, 3}),
      makeFlatVector<int32_t>({1, -2, 3}),
      makeFlatVector<int64_t>({1, -2, 3}),
      makeFlatVector<int128_t>(
          {HugeInt::build(1, 7), HugeInt::build(2, 8), 0}, DECIMAL(30, 2)),
      makeFlatVector<float>({1.5, -2.5, 0}),
      makeFlatVector<double>({1.5, -2.5, 0}),
      makeFlatVector<Timestamp>(
          {Timestamp(1, 7), Timestamp(2, 8), Timestamp(3, 9)}, TIMESTAMP()),
      makeFlatVector<int32_t>({1, -2, 3}, DATE()),
      makeFlatVector<int64_t>({1, -2, 3}, DECIMAL(10, 2)),
      makeFlatVector<std::string>({"", "inline", std::string(80, 's')}),
      makeFlatVector<std::string>(
          {std::string("a\0b", 3), "inline", std::string(80, '\0')},
          VARBINARY()),
      makeNullableArrayVector<std::string>({
          {{{std::string(80, 'a'), std::nullopt, "inline"}}},
          {{{"short"}}},
          {{{std::string(64, 'b')}}},
      }),
      makeNullableMapVector<int64_t, std::string>({
          {{{1, std::string(80, 'm')}, {2, std::nullopt}}},
          {{{3, "inline"}}},
          {{{4, std::string(64, 'n')}}},
      }),
      nested};
  auto input = makeRowVector(columns);
  for (bool nullable : {false, true}) {
    for (auto& column : columns) {
      column->setNull(1, nullable);
    }
    for (bool exactSize : {false, true}) {
      auto bm = makeBmHarness(
          input, std::vector<bool>(columns.size(), nullable), 1, true, true);
      auto segment = bm.container->spillActiveSegment();
      auto session = bm.container->beginBulkReadSegments({&segment, 1});
      auto loaded = session.loadRows();
      ASSERT_EQ(3, loaded.size());
      std::vector<VectorPtr> outputs;
      for (const auto& column : columns) {
        outputs.push_back(BaseVector::create(column->type(), 1, pool()));
      }
      // Reorder, duplicate and omit build rows across shrinking/growing
      // batches.
      const std::vector<std::vector<int32_t>> batches{
          {2, -1, 1, 0, 2}, {0}, {}, {1, 2, 0, -1, 2, 0}};
      for (const auto& batch : batches) {
        std::vector<const char*> rows;
        for (auto index : batch) {
          rows.push_back(index < 0 ? nullptr : loaded[index]);
        }
        for (auto column = 0; column < columns.size(); ++column) {
          SCOPED_TRACE(columns[column]->type()->toString());
          bm.access->extractColumn(
              rows.data(), rows.size(), column, outputs[column], exactSize);
          ASSERT_EQ(batch.size(), outputs[column]->size());
          for (auto row = 0; row < batch.size(); ++row) {
            if (batch[row] < 0) {
              EXPECT_TRUE(outputs[column]->isNullAt(row));
            } else {
              EXPECT_TRUE(outputs[column]->equalValueAt(
                  columns[column].get(), row, batch[row]));
            }
          }
        }
      }
      // Exercise the same reuse contract as HashProbe::prepareOutput.
      for (auto column = 0; column < columns.size(); ++column) {
        BaseVector::prepareForReuse(outputs[column], loaded.size());
        bm.access->extractColumn(
            loaded.data(), loaded.size(), column, outputs[column], exactSize);
        bytedance::bolt::test::assertEqualVectors(
            columns[column], outputs[column]);
        if (columns[column]->typeKind() == TypeKind::VARCHAR ||
            columns[column]->typeKind() == TypeKind::VARBINARY) {
          // Verify ownership while the source allocations are still alive.
          const auto* strings = outputs[column]->asFlatVector<StringView>();
          for (vector_size_t row = 0; row < loaded.size(); ++row) {
            if (columns[column]->isNullAt(row)) {
              continue;
            }
            const auto& source = *reinterpret_cast<const StringView*>(
                bm.container->layout().valueAddress(loaded[row], column));
            if (!source.isInline()) {
              EXPECT_NE(
                  static_cast<const void*>(source.data()),
                  static_cast<const void*>(strings->valueAt(row).data()));
            }
          }
        }
      }
      // Retire every owner for both exactSize modes before reading outputs.
      session = {};
      bm.container->releaseSegment(segment);
      bm.access.reset();
      bm.container.reset();
      for (auto column = 0; column < columns.size(); ++column) {
        bytedance::bolt::test::assertEqualVectors(
            columns[column], outputs[column]);
      }
    }
  }
}

TEST_F(JoinRowAccessTest, BmExtractionSurvivesSegmentRelease) {
  auto arrays = makeNullableArrayVector<std::string>({
      {{{"one", std::nullopt, std::string(40, 'x')}}},
      {{{"two", "three"}}},
  });
  auto input = makeRowVector({
      makeFlatVector<std::string>({"alpha", "beta"}),
      arrays,
  });

  auto bm = makeBmHarness(input, {false, false}, 1, true, true);

  auto segment = bm.container->spillActiveSegment();
  auto session = bm.container->beginBulkReadSegments({&segment, 1});
  auto loaded = session.loadRows();
  ASSERT_EQ(input->size(), loaded.size());

  auto extractedKeys = BaseVector::create(VARCHAR(), loaded.size(), pool());
  auto extractedArrays =
      BaseVector::create(arrays->type(), loaded.size(), pool());
  bm.access->extractColumn(
      loaded.data(), loaded.size(), 0, extractedKeys, true);
  bm.access->extractColumn(
      loaded.data(), loaded.size(), 1, extractedArrays, true);

  session = {};
  bm.container->releaseSegment(segment);

  bytedance::bolt::test::assertEqualVectors(input->childAt(0), extractedKeys);
  bytedance::bolt::test::assertEqualVectors(arrays, extractedArrays);
}

TEST_F(JoinRowAccessTest, DictionaryBuildInputExtractionSurvivesRelease) {
  auto keyBase = makeFlatVector<StringView>(
      {StringView("tiny"),
       StringView(kLongDictionaryKey),
       StringView("gamma")});
  auto keyDictionary = wrapInDictionary(makeIndices({1, 0, 1}), keyBase);

  auto arrayBase = makeNullableArrayVector<std::string>({
      {{{"one", std::string(48, 'q')}}},
      {{{"two", std::nullopt, "three"}}},
      {{{"unused"}}},
  });
  auto arrayDictionary = wrapInDictionary(makeIndices({1, 0, 1}), arrayBase);
  auto rowDictionaryInput = makeRowVector({keyDictionary, arrayDictionary});

  auto bm = makeBmHarness(rowDictionaryInput, {false, false}, 1, true, true);

  auto segment = bm.container->spillActiveSegment();
  auto session = bm.container->beginBulkReadSegments({&segment, 1});
  auto loaded = session.loadRows();
  ASSERT_EQ(rowDictionaryInput->size(), loaded.size());

  auto extractedKeys = BaseVector::create(VARCHAR(), loaded.size(), pool());
  auto extractedArrays =
      BaseVector::create(arrayDictionary->type(), loaded.size(), pool());
  bm.access->extractColumn(
      loaded.data(), loaded.size(), 0, extractedKeys, true);
  bm.access->extractColumn(
      loaded.data(), loaded.size(), 1, extractedArrays, true);

  session = {};
  bm.container->releaseSegment(segment);

  bytedance::bolt::test::assertEqualVectors(keyDictionary, extractedKeys);
  bytedance::bolt::test::assertEqualVectors(arrayDictionary, extractedArrays);
}

TEST_F(
    JoinRowAccessTest,
    ListingHonorsCallerSuppliedSubsetAndReorderedSpanAcrossModes) {
  auto input = makeRowVector({
      makeNullableFlatVector<int64_t>({1, std::nullopt, 3, 4, std::nullopt}),
      makeFlatVector<int64_t>({10, 20, 30, 40, 50}),
  });

  auto legacy = makeLegacyHarness(input, true, 1, true, true);
  auto bm = makeBmHarness(input, {true, false}, 1, true, true);

  std::array<char*, 2> probedLegacy{legacy.rows[0], legacy.rows[3]};
  std::array<char*, 2> probedBm{bm.rows[0], bm.rows[3]};
  legacy.access->setProbedFlag(probedLegacy.data(), probedLegacy.size());
  bm.access->setProbedFlag(probedBm.data(), probedBm.size());

  std::array<char*, 4> reorderedLegacy{
      legacy.rows[4], legacy.rows[0], legacy.rows[3], legacy.rows[1]};
  std::array<char*, 4> reorderedBm{
      bm.rows[4], bm.rows[0], bm.rows[3], bm.rows[1]};

  const std::vector<std::pair<JoinRowListMode, std::vector<int64_t>>> expected{
      {JoinRowListMode::kAll, {50, 10, 40, 20}},
      {JoinRowListMode::kProbed, {10, 40}},
      {JoinRowListMode::kNotProbed, {50, 20}},
      {JoinRowListMode::kNullKey, {50, 20}},
  };

  for (const auto& [mode, expectedPayloads] : expected) {
    EXPECT_EQ(
        expectedPayloads,
        collectPayloadsForModeOnSpan(
            *legacy.access,
            folly::Range<char* const*>(
                reorderedLegacy.data(), reorderedLegacy.size()),
            mode));
    EXPECT_EQ(
        expectedPayloads,
        collectPayloadsForModeOnSpan(
            *bm.access,
            folly::Range<char* const*>(reorderedBm.data(), reorderedBm.size()),
            mode));
  }
}

TEST_F(
    JoinRowAccessTest,
    ProbedOperationsRejectMissingProbedFieldForLegacyAndBm) {
  auto input = makeRowVector({
      makeNullableFlatVector<int64_t>({1, 2, std::nullopt, 4}),
      makeFlatVector<int64_t>({10, 20, 30, 40}),
  });

  auto legacy = makeLegacyHarness(input, true, 1, true, false);
  auto bm = makeBmHarness(input, {true, false}, 1, true, false);

  char* legacyRows[] = {legacy.rows[0], legacy.rows[2]};
  char* bmRows[] = {bm.rows[0], bm.rows[2]};

  auto legacyFlags = BaseVector::create(BOOLEAN(), legacy.rows.size(), pool());
  auto bmFlags = BaseVector::create(BOOLEAN(), bm.rows.size(), pool());

  EXPECT_THROW(legacy.access->setProbedFlag(legacyRows, 2), BoltRuntimeError);
  EXPECT_THROW(bm.access->setProbedFlag(bmRows, 2), BoltRuntimeError);

  EXPECT_THROW(
      legacy.access->extractProbedFlags(
          legacy.rows.data(), legacy.rows.size(), true, false, legacyFlags),
      BoltRuntimeError);
  EXPECT_THROW(
      bm.access->extractProbedFlags(
          bm.rows.data(), bm.rows.size(), true, false, bmFlags),
      BoltRuntimeError);

  JoinRowRangeIterator legacyIter{0};
  JoinRowRangeIterator bmIter{0};
  std::array<char*, 4> legacyOutput{};
  std::array<char*, 4> bmOutput{};

  EXPECT_THROW(
      legacy.access->listRows<JoinRowListMode::kProbed>(
          folly::Range<char* const*>(legacy.rows.data(), legacy.rows.size()),
          &legacyIter,
          legacyOutput.size(),
          legacyOutput.data()),
      BoltRuntimeError);
  EXPECT_THROW(
      bm.access->listRows<JoinRowListMode::kProbed>(
          folly::Range<char* const*>(bm.rows.data(), bm.rows.size()),
          &bmIter,
          bmOutput.size(),
          bmOutput.data()),
      BoltRuntimeError);

  legacyIter = {};
  bmIter = {};
  EXPECT_THROW(
      legacy.access->listRows<JoinRowListMode::kNotProbed>(
          folly::Range<char* const*>(legacy.rows.data(), legacy.rows.size()),
          &legacyIter,
          legacyOutput.size(),
          legacyOutput.data()),
      BoltRuntimeError);
  EXPECT_THROW(
      bm.access->listRows<JoinRowListMode::kNotProbed>(
          folly::Range<char* const*>(bm.rows.data(), bm.rows.size()),
          &bmIter,
          bmOutput.size(),
          bmOutput.data()),
      BoltRuntimeError);
}

TEST_F(JoinRowAccessTest, BmEqualsDecodedBooleanTruthTable) {
  checkKeyEquality(
      makeNullableFlatVector<bool>({false, true, std::nullopt}),
      makeNullableFlatVector<bool>({true, std::nullopt, false}),
      {{false, false, true}, {true, false, false}, {false, true, false}});
}

TEST_F(JoinRowAccessTest, BmEqualsDecodedSignedIntegerBoundaries) {
  const auto check = [&](auto sample) {
    using T = decltype(sample);
    const T min = std::numeric_limits<T>::lowest();
    const T max = std::numeric_limits<T>::max();
    auto build = makeFlatVector<T>({min, -1, 0, 1, T(max - 1), max});
    auto probe = makeNullableFlatVector<T>(
        {max, T(max - 1), 1, 0, -1, min, std::nullopt});
    const std::vector<std::vector<bool>> expected = {
        {false, false, false, false, false, true, false},
        {false, false, false, false, true, false, false},
        {false, false, false, true, false, false, false},
        {false, false, true, false, false, false, false},
        {false, true, false, false, false, false, false},
        {true, false, false, false, false, false, false}};
    SCOPED_TRACE(build->type()->toString());
    checkKeyEquality(build, probe, expected);
    checkKeyEquality(build, probe, expected, false);
  };
  check(int8_t{0});
  check(int16_t{0});
  check(int32_t{0});
  check(int64_t{0});
}

TEST_F(JoinRowAccessTest, BmEqualsDecodedRealNanPayloadsAndSignedZeros) {
  const uint32_t firstNanBits = 0x7fc00001;
  const uint32_t secondNanBits = 0xffc00002;
  float firstNan;
  float secondNan;
  std::memcpy(&firstNan, &firstNanBits, sizeof(firstNan));
  std::memcpy(&secondNan, &secondNanBits, sizeof(secondNan));
  ASSERT_TRUE(std::isnan(firstNan));
  ASSERT_TRUE(std::isnan(secondNan));
  // NaNs form one equality class regardless of payload or sign.
  checkKeyEquality(
      makeNullableFlatVector<float>(
          {firstNan, secondNan, 0.0f, -0.0f, std::nullopt}),
      makeNullableFlatVector<float>(
          {secondNan, firstNan, -0.0f, 0.0f, 1.0f, std::nullopt}),
      {{true, true, false, false, false, false},
       {true, true, false, false, false, false},
       {false, false, true, true, false, false},
       {false, false, true, true, false, false},
       {false, false, false, false, false, true}});
}

TEST_F(JoinRowAccessTest, BmEqualsDecodedDoubleNanPayloadsAndSignedZeros) {
  const uint64_t firstNanBits = 0x7ff8000000000001ULL;
  const uint64_t secondNanBits = 0xfff8000000000002ULL;
  double firstNan;
  double secondNan;
  std::memcpy(&firstNan, &firstNanBits, sizeof(firstNan));
  std::memcpy(&secondNan, &secondNanBits, sizeof(secondNan));
  ASSERT_TRUE(std::isnan(firstNan));
  ASSERT_TRUE(std::isnan(secondNan));
  checkKeyEquality(
      makeNullableFlatVector<double>(
          {firstNan, secondNan, 0.0, -0.0, std::nullopt}),
      makeNullableFlatVector<double>(
          {secondNan, firstNan, -0.0, 0.0, 1.0, std::nullopt}),
      {{true, true, false, false, false, false},
       {true, true, false, false, false, false},
       {false, false, true, true, false, false},
       {false, false, true, true, false, false},
       {false, false, false, false, false, true}});
}

TEST_F(JoinRowAccessTest, BmEqualsDecodedRealFiniteExtremesAndInfinities) {
  const float infinity = std::numeric_limits<float>::infinity();
  const float max = std::numeric_limits<float>::max();
  const float min = std::numeric_limits<float>::min();
  const float denorm = std::numeric_limits<float>::denorm_min();
  // Adjacent normal values and subnormal values must not be rounded together.
  checkKeyEquality(
      makeFlatVector<float>(
          {-infinity, -max, -denorm, 0, denorm, min, max, infinity}),
      makeFlatVector<float>(
          {infinity,
           max,
           min,
           denorm,
           0,
           -denorm,
           -max,
           -infinity,
           std::nextafter(min, infinity)}),
      {{false, false, false, false, false, false, false, true, false},
       {false, false, false, false, false, false, true, false, false},
       {false, false, false, false, false, true, false, false, false},
       {false, false, false, false, true, false, false, false, false},
       {false, false, false, true, false, false, false, false, false},
       {false, false, true, false, false, false, false, false, false},
       {false, true, false, false, false, false, false, false, false},
       {true, false, false, false, false, false, false, false, false}});
}

TEST_F(JoinRowAccessTest, BmEqualsDecodedDoubleFiniteExtremesAndInfinities) {
  const double infinity = std::numeric_limits<double>::infinity();
  const double max = std::numeric_limits<double>::max();
  const double min = std::numeric_limits<double>::min();
  const double denorm = std::numeric_limits<double>::denorm_min();
  checkKeyEquality(
      makeFlatVector<double>(
          {-infinity, -max, -denorm, 0, denorm, min, max, infinity}),
      makeFlatVector<double>(
          {infinity,
           max,
           min,
           denorm,
           0,
           -denorm,
           -max,
           -infinity,
           std::nextafter(min, infinity)}),
      {{false, false, false, false, false, false, false, true, false},
       {false, false, false, false, false, false, true, false, false},
       {false, false, false, false, false, true, false, false, false},
       {false, false, false, false, true, false, false, false, false},
       {false, false, false, true, false, false, false, false, false},
       {false, false, true, false, false, false, false, false, false},
       {false, true, false, false, false, false, false, false, false},
       {true, false, false, false, false, false, false, false, false}});
}

TEST_F(JoinRowAccessTest, BmEqualsDecodedHugeintBothHalvesAndSign) {
  const auto min = HugeInt::build(0x8000000000000000ULL, 0);
  const auto max = HugeInt::build(0x7fffffffffffffffULL, 0xffffffffffffffffULL);
  const auto highOne = HugeInt::build(1, 7);
  const auto highTwo = HugeInt::build(2, 7);
  const auto lowEight = HugeInt::build(1, 8);
  checkKeyEquality(
      makeNullableFlatVector<int128_t>(
          {min, max, highOne, highTwo, lowEight, -highOne, 0, std::nullopt}),
      makeNullableFlatVector<int128_t>(
          {max, min, highTwo, highOne, -highOne, lowEight, 0, std::nullopt}),
      {{false, true, false, false, false, false, false, false},
       {true, false, false, false, false, false, false, false},
       {false, false, false, true, false, false, false, false},
       {false, false, true, false, false, false, false, false},
       {false, false, false, false, false, true, false, false},
       {false, false, false, false, true, false, false, false},
       {false, false, false, false, false, false, true, false},
       {false, false, false, false, false, false, false, true}});
}

TEST_F(JoinRowAccessTest, BmEqualsDecodedShortDecimalUnscaledValues) {
  constexpr int64_t max = 999999999999999999LL;
  checkKeyEquality(
      makeNullableFlatVector<int64_t>(
          {-max, -1, 0, 1, max, std::nullopt}, DECIMAL(18, 7)),
      makeNullableFlatVector<int64_t>(
          {max, 1, 0, -1, -max, max - 1, std::nullopt}, DECIMAL(18, 7)),
      {{false, false, false, false, true, false, false},
       {false, false, false, true, false, false, false},
       {false, false, true, false, false, false, false},
       {false, true, false, false, false, false, false},
       {true, false, false, false, false, false, false},
       {false, false, false, false, false, false, true}});
}

TEST_F(JoinRowAccessTest, BmEqualsDecodedLongDecimalPrecisionAndBothHalves) {
  const auto max =
      HugeInt::fromString("99999999999999999999999999999999999999");
  const auto highOne = HugeInt::build(1, 7);
  const auto highTwo = HugeInt::build(2, 7);
  checkKeyEquality(
      makeNullableFlatVector<int128_t>(
          {-max, max, highOne, highTwo, -highOne, 0, std::nullopt},
          DECIMAL(38, 12)),
      makeNullableFlatVector<int128_t>(
          {max, -max, highTwo, highOne, -highOne, 0, max - 1, std::nullopt},
          DECIMAL(38, 12)),
      {{false, true, false, false, false, false, false, false},
       {true, false, false, false, false, false, false, false},
       {false, false, false, true, false, false, false, false},
       {false, false, true, false, false, false, false, false},
       {false, false, false, false, true, false, false, false},
       {false, false, false, false, false, true, false, false},
       {false, false, false, false, false, false, false, true}});
}

TEST_F(JoinRowAccessTest, BmEqualsDecodedTimestampSecondsAndNanoseconds) {
  checkKeyEquality(
      makeNullableFlatVector<Timestamp>(
          {Timestamp(-1, 999999999),
           Timestamp(0, 0),
           Timestamp(0, 1),
           Timestamp(10, 123456789),
           Timestamp(10, 123456788),
           std::nullopt}),
      makeNullableFlatVector<Timestamp>(
          {Timestamp(10, 123456788),
           Timestamp(10, 123456789),
           Timestamp(0, 1),
           Timestamp(0, 0),
           Timestamp(-1, 999999999),
           Timestamp(11, 123456789),
           std::nullopt}),
      {{false, false, false, false, true, false, false},
       {false, false, false, true, false, false, false},
       {false, false, true, false, false, false, false},
       {false, true, false, false, false, false, false},
       {true, false, false, false, false, false, false},
       {false, false, false, false, false, false, true}});
}

TEST_F(JoinRowAccessTest, BmEqualsDecodedNullTruthTable) {
  checkKeyEquality(
      makeNullableFlatVector<int64_t>({std::nullopt, 7}),
      makeNullableFlatVector<int64_t>({std::nullopt, 7, 8}),
      {{true, false, false}, {false, true, false}});
}

TEST_F(JoinRowAccessTest, BmEqualsDecodedNonNullableBuildWithNullProbe) {
  auto build = makeFlatVector<int64_t>({7, 8});
  std::vector<std::pair<std::string, VectorPtr>> probes{
      {"flat", makeNullableFlatVector<int64_t>({std::nullopt, 8, 9})},
      {"dictionary",
       wrapInDictionary(
           makeIndices({2, 0, 1}),
           makeNullableFlatVector<int64_t>({8, 9, std::nullopt}))}};
  for (const auto& [name, probe] : probes) {
    SCOPED_TRACE(name);
    checkKeyEquality(
        build, probe, {{false, false, false}, {false, true, false}}, false);
  }
  SCOPED_TRACE("null constant");
  checkKeyEquality(
      build,
      makeNullConstant(TypeKind::BIGINT, 3),
      {{false, false, false}, {false, false, false}},
      false);
}

TEST_F(JoinRowAccessTest, BmEqualsDecodedNullConstantBuildAndProbe) {
  {
    SCOPED_TRACE("constant build");
    checkKeyEquality(
        makeNullConstant(TypeKind::BIGINT, 3),
        makeNullableFlatVector<int64_t>({std::nullopt, 9, 0}),
        {{true, false, false}, {true, false, false}, {true, false, false}});
  }
  {
    SCOPED_TRACE("constant probe");
    checkKeyEquality(
        makeNullableFlatVector<int64_t>({std::nullopt, 9, std::nullopt}),
        makeNullConstant(TypeKind::BIGINT, 2),
        {{true, true}, {false, false}, {true, true}});
  }
}

TEST_F(JoinRowAccessTest, BmEqualsDecodedAllNullEncodingCombinations) {
  std::vector<std::pair<std::string, VectorPtr>> vectors{
      {"flat", makeNullableFlatVector<int64_t>({std::nullopt, std::nullopt})},
      {"dictionary",
       BaseVector::wrapInDictionary(
           makeNulls({true, true}),
           makeIndices({1, 0}),
           2,
           makeFlatVector<int64_t>({11, 22}))},
      {"constant", makeNullConstant(TypeKind::BIGINT, 2)}};
  for (const auto& [buildName, build] : vectors) {
    for (const auto& [probeName, probe] : vectors) {
      SCOPED_TRACE("build=" + buildName + " probe=" + probeName);
      checkKeyEquality(build, probe, {{true, true}, {true, true}});
    }
  }
}

TEST_F(JoinRowAccessTest, BmEqualsDecodedEncodingCombinations) {
  std::vector<std::pair<std::string, VectorPtr>> builds{
      {"flat", makeFlatVector<int64_t>({11, 22, 11})},
      {"dictionary",
       wrapInDictionary(
           makeIndices({1, 0, 1}), makeFlatVector<int64_t>({22, 11, 99}))},
      {"constant",
       BaseVector::wrapInConstant(
           3, 1, makeFlatVector<int64_t>({99, 11, 22}))}};
  std::vector<std::pair<std::string, VectorPtr>> probes{
      {"flat", makeFlatVector<int64_t>({22, 11, 33})},
      {"dictionary",
       wrapInDictionary(
           makeIndices({1, 2, 0}), makeFlatVector<int64_t>({33, 22, 11}))},
      {"constant",
       BaseVector::wrapInConstant(
           3, 2, makeFlatVector<int64_t>({33, 11, 22}))}};
  const std::vector<std::vector<bool>> varyingBuildVaryingProbe{
      {false, true, false}, {true, false, false}, {false, true, false}};
  const std::vector<std::vector<bool>> varyingBuildConstantProbe{
      {false, false, false}, {true, true, true}, {false, false, false}};
  const std::vector<std::vector<bool>> constantBuildVaryingProbe{
      {false, true, false}, {false, true, false}, {false, true, false}};
  const std::vector<std::vector<bool>> constantBuildConstantProbe{
      {false, false, false}, {false, false, false}, {false, false, false}};
  for (bool nullable : {false, true}) {
    SCOPED_TRACE(nullable ? "nullable build" : "non-nullable build");
    for (size_t buildIndex = 0; buildIndex < builds.size(); ++buildIndex) {
      for (size_t probeIndex = 0; probeIndex < probes.size(); ++probeIndex) {
        SCOPED_TRACE(
            "build=" + builds[buildIndex].first +
            " probe=" + probes[probeIndex].first);
        const auto& expected = buildIndex == 2
            ? (probeIndex == 2 ? constantBuildConstantProbe
                               : constantBuildVaryingProbe)
            : (probeIndex == 2 ? varyingBuildConstantProbe
                               : varyingBuildVaryingProbe);
        checkKeyEquality(
            builds[buildIndex].second,
            probes[probeIndex].second,
            expected,
            nullable);
      }
    }
  }
}

TEST_F(JoinRowAccessTest, BmEqualsDecodedNestedDictionariesWithOwnNulls) {
  auto buildInner = BaseVector::wrapInDictionary(
      makeNulls({false, true, false, false}),
      makeIndices({2, 0, 3, 1}),
      4,
      makeNullableFlatVector<int64_t>({11, std::nullopt, 22, 33}));
  auto build = BaseVector::wrapInDictionary(
      makeNulls({false, false, false, false, true}),
      makeIndices({2, 0, 1, 3, 0}),
      5,
      buildInner);
  auto probeInner = BaseVector::wrapInDictionary(
      makeNulls({true, false, false, false}),
      makeIndices({2, 0, 1, 3}),
      4,
      makeNullableFlatVector<int64_t>({33, 22, 11, std::nullopt}));
  auto probe = BaseVector::wrapInDictionary(
      makeNulls({false, false, false, false, true}),
      makeIndices({2, 3, 1, 0, 1}),
      5,
      probeInner);
  // Build is [33, 22, null, null, null]; probe is [22, null, 33, null, null].
  // Nulls originate separately in the base and in each dictionary layer.
  checkKeyEquality(
      build,
      probe,
      {{false, false, true, false, false},
       {true, false, false, false, false},
       {false, true, false, true, true},
       {false, true, false, true, true},
       {false, true, false, true, true}});
}

TEST_F(JoinRowAccessTest, BmEqualsDecodedMultipleKeyColumnsAndNullableLayouts) {
  auto build = makeRowVector({
      makeFlatVector<int8_t>({1, 2, 3}),
      makeNullableFlatVector<int64_t>({std::nullopt, 29, 11}),
      makeFlatVector<int32_t>({11, 29, 31}),
      makeFlatVector<int64_t>({101, 102, 103}),
  });
  const std::vector<std::vector<bool>> layouts{
      {false, true, false, true},
      {true, true, true, false},
      {true, true, true, true}};
  for (size_t layoutIndex = 0; layoutIndex < layouts.size(); ++layoutIndex) {
    SCOPED_TRACE("nullable layout=" + std::to_string(layoutIndex));
    checkColumnEquality(
        build,
        makeNullableFlatVector<int8_t>({3, std::nullopt, 1}),
        layouts[layoutIndex],
        3,
        0,
        {{false, false, true}, {false, false, false}, {true, false, false}});
    checkColumnEquality(
        build,
        wrapInDictionary(
            makeIndices({2, 0, 1}),
            makeNullableFlatVector<int64_t>({11, 29, std::nullopt})),
        layouts[layoutIndex],
        3,
        1,
        {{true, false, false}, {false, false, true}, {false, true, false}});
    checkColumnEquality(
        build,
        makeNullableFlatVector<int32_t>({29, std::nullopt, 11}),
        layouts[layoutIndex],
        3,
        2,
        {{false, false, true}, {true, false, false}, {false, false, false}});
  }
}

TEST_F(JoinRowAccessTest, BmEqualsDecodedNullableKeyAcrossNullBitmapBytes) {
  std::vector<VectorPtr> children;
  for (int32_t column = 0; column < 9; ++column) {
    children.push_back(makeNullableFlatVector<int64_t>(
        {100 + column, std::nullopt, 200 + column}));
  }
  children.push_back(makeNullableFlatVector<int64_t>({std::nullopt, 17, 29}));
  auto build = makeRowVector(children);
  auto probe = makeNullableFlatVector<int64_t>({29, std::nullopt, 17});
  checkColumnEquality(
      build,
      probe,
      std::vector<bool>(10, true),
      10,
      9,
      {{false, true, false}, {false, false, true}, {true, false, false}});
}

TEST_F(JoinRowAccessTest, BmEqualsDecodedStringInlineBoundaries) {
  const std::string belowInline(StringView::kInlineSize - 1, 'p');
  const std::string atInline(StringView::kInlineSize, 'p');
  const std::string aboveInline(StringView::kInlineSize + 1, 'p');
  const std::string longPrefix(257, 'p');
  for (const auto& type : std::array<TypePtr, 2>{VARCHAR(), VARBINARY()}) {
    SCOPED_TRACE(type->toString());
    auto build = makeNullableFlatVector<std::string>(
        {"", belowInline, atInline, aboveInline, longPrefix + "a"}, type);
    auto probe = makeNullableFlatVector<std::string>(
        {longPrefix + "b",
         aboveInline,
         atInline,
         belowInline,
         "",
         longPrefix + "a"},
        type);
    checkKeyEquality(
        build,
        probe,
        {{false, false, false, false, true, false},
         {false, false, false, true, false, false},
         {false, false, true, false, false, false},
         {false, true, false, false, false, false},
         {false, false, false, false, false, true}},
        false);
  }
}

TEST_F(JoinRowAccessTest, BmEqualsDecodedStringsPreserveEmbeddedNullBytes) {
  const std::string embeddedNull("a\0b", 3);
  const std::string differentTail("a\0c", 3);
  const std::string longEmbeddedNull =
      std::string(64, 'x') + std::string("\0\xffz", 3);
  for (const auto& type : std::array<TypePtr, 2>{VARCHAR(), VARBINARY()}) {
    SCOPED_TRACE(type->toString());
    auto build = makeNullableFlatVector<std::string>(
        {embeddedNull, "a", longEmbeddedNull, std::nullopt}, type);
    auto probe = makeNullableFlatVector<std::string>(
        {differentTail, embeddedNull, "a", longEmbeddedNull, std::nullopt, ""},
        type);
    checkKeyEquality(
        build,
        probe,
        {{false, true, false, false, false, false},
         {false, false, true, false, false, false},
         {false, false, false, true, false, false},
         {false, false, false, false, true, false}});
  }
}

TEST_F(JoinRowAccessTest, BmEqualsDecodedArrayNullAndEmptyBoundaries) {
  using Elements = std::vector<std::optional<int64_t>>;
  auto build =
      makeNullableArrayVector<int64_t>(std::vector<std::optional<Elements>>{
          Elements{},
          std::nullopt,
          Elements{std::nullopt},
          Elements{1, std::nullopt},
          Elements{std::nullopt, 1}});
  auto probe =
      makeNullableArrayVector<int64_t>(std::vector<std::optional<Elements>>{
          std::nullopt,
          Elements{},
          Elements{std::nullopt},
          Elements{std::nullopt, 1},
          Elements{1, std::nullopt},
          Elements{1}});
  checkKeyEquality(
      build,
      probe,
      {{false, true, false, false, false, false},
       {true, false, false, false, false, false},
       {false, false, true, false, false, false},
       {false, false, false, false, true, false},
       {false, false, false, true, false, false}});
}

TEST_F(JoinRowAccessTest, BmEqualsDecodedLongArraysPreserveOrderAndLength) {
  std::vector<int64_t> ascending(128);
  std::iota(ascending.begin(), ascending.end(), 0);
  auto swappedTail = ascending;
  std::swap(swappedTail[126], swappedTail[127]);
  auto shorter = ascending;
  shorter.pop_back();
  auto longer = ascending;
  longer.push_back(128);
  checkKeyEquality(
      makeArrayVector<int64_t>({ascending, swappedTail, shorter}),
      makeArrayVector<int64_t>({swappedTail, longer, ascending, shorter}),
      {{false, false, true, false},
       {true, false, false, false},
       {false, false, false, true}},
      false);
}

TEST_F(JoinRowAccessTest, BmEqualsDecodedMapNullEmptyAndKeyOrder) {
  using Entries = std::vector<std::pair<int64_t, std::optional<int64_t>>>;
  auto build = makeNullableMapVector<int64_t, int64_t>(
      std::vector<std::optional<Entries>>{
          Entries{},
          std::nullopt,
          Entries{{2, 20}, {1, 10}},
          Entries{{1, std::nullopt}},
          Entries{{1, 0}}});
  auto probe = makeNullableMapVector<int64_t, int64_t>(
      std::vector<std::optional<Entries>>{
          std::nullopt,
          Entries{},
          Entries{{1, 10}, {2, 20}},
          Entries{{1, std::nullopt}},
          Entries{{1, 0}},
          Entries{{1, 10}, {2, 21}},
          Entries{{1, 10}, {3, 20}}});
  checkKeyEquality(
      build,
      probe,
      {{false, true, false, false, false, false, false},
       {true, false, false, false, false, false, false},
       {false, false, true, false, false, false, false},
       {false, false, false, true, false, false, false},
       {false, false, false, false, true, false, false}});
}

TEST_F(JoinRowAccessTest, BmEqualsDecodedRowNullAndSerializedStorage) {
  const std::string longValue(257, 'r');
  auto build = makeRowVector(
      {makeNullableFlatVector<int64_t>({std::nullopt, std::nullopt, 7, 7}),
       makeNullableFlatVector<std::string>(
           {std::nullopt, std::nullopt, "x", longValue})},
      [](vector_size_t row) { return row == 0; });
  auto probe = makeRowVector(
      {makeNullableFlatVector<int64_t>({std::nullopt, 7, 123, 7, 7}),
       makeNullableFlatVector<std::string>(
           {std::nullopt, longValue, "ignored", "x", longValue + "x"})},
      [](vector_size_t row) { return row == 2; });
  checkKeyEquality(
      build,
      probe,
      {{false, false, true, false, false},
       {true, false, false, false, false},
       {false, false, false, true, false},
       {false, true, false, false, false}});

  // Confirm that both serialized representations are exercised.
  auto bm = makeBmHarness(makeRowVector({build}), {true}, 1, false, false);
  EXPECT_TRUE(reinterpret_cast<const StringView*>(
                  bm.container->layout().valueAddress(bm.rows[1], 0))
                  ->isInline());
  EXPECT_FALSE(reinterpret_cast<const StringView*>(
                   bm.container->layout().valueAddress(bm.rows[3], 0))
                   ->isInline());
}

TEST_F(JoinRowAccessTest, BmEqualsDecodedNestedRowChildren) {
  const std::string longValue(128, 'n');
  auto makeNestedKey = [&](bool reverseMapKeys) {
    auto arrays = makeNullableArrayVector<int64_t>(
        std::vector<std::vector<std::optional<int64_t>>>{
            {1, std::nullopt},
            {std::nullopt, 1},
            {1, std::nullopt},
            {1, std::nullopt},
            {1, std::nullopt}});
    std::vector<std::vector<std::pair<int64_t, std::optional<int64_t>>>>
        entries(5, {{2, std::nullopt}, {1, 10}});
    entries[2][1].second = 11;
    if (reverseMapKeys) {
      for (auto& map : entries) {
        std::swap(map[0], map[1]);
      }
    }
    auto nestedRows = makeRowVector(
        {makeFlatVector<int64_t>({7, 7, 7, 7, 7}),
         makeFlatVector<std::string>(
             {longValue, longValue, longValue, longValue + "x", longValue})},
        [](vector_size_t row) { return row == 4; });
    return makeRowVector(
        {arrays, makeMapVector<int64_t, int64_t>(entries), nestedRows});
  };
  // Each mismatch changes only one nested child; map key order is immaterial.
  checkKeyEquality(
      makeNestedKey(false),
      makeNestedKey(true),
      {{true, false, false, false, false},
       {false, true, false, false, false},
       {false, false, true, false, false},
       {false, false, false, true, false},
       {false, false, false, false, true}},
      false);
}

TEST_F(JoinRowAccessTest, BmEqualsDecodedMapWithNullableArrayValues) {
  using Elements = std::vector<std::optional<int64_t>>;
  auto build = makeMapVector(
      {0, 2, 3},
      makeFlatVector<int64_t>({2, 1, 1, 1}),
      makeNullableArrayVector<int64_t>(std::vector<std::optional<Elements>>{
          Elements{std::nullopt, 2},
          Elements{},
          std::nullopt,
          Elements{std::nullopt}}));
  auto probe = makeMapVector(
      {0, 2, 3, 4},
      makeFlatVector<int64_t>({1, 2, 1, 1, 1, 2}),
      makeNullableArrayVector<int64_t>(std::vector<std::optional<Elements>>{
          Elements{},
          Elements{std::nullopt, 2},
          Elements{std::nullopt},
          std::nullopt,
          Elements{},
          Elements{2, std::nullopt}}));
  checkKeyEquality(
      build,
      probe,
      {{true, false, false, false},
       {false, false, true, false},
       {false, true, false, false}},
      false);
}

TEST_F(JoinRowAccessTest, BmEqualsDecodedDictionaryStrings) {
  const std::string prefix(257, 'd');
  for (const auto& type : std::array<TypePtr, 2>{VARCHAR(), VARBINARY()}) {
    SCOPED_TRACE(type->toString());
    auto buildBase = makeNullableFlatVector<std::string>(
        {"short", prefix + "a", std::nullopt, prefix + "b"}, type);
    auto build = wrapInDictionary(makeIndices({3, 1, 2, 0, 1}), buildBase);
    auto probeBase = makeNullableFlatVector<std::string>(
        {prefix + "b", std::nullopt, "short", prefix + "a", prefix + "c"},
        type);
    auto probe = wrapInDictionary(makeIndices({3, 0, 2, 1, 4}), probeBase);
    checkKeyEquality(
        build,
        probe,
        {{false, true, false, false, false},
         {true, false, false, false, false},
         {false, false, false, true, false},
         {false, false, true, false, false},
         {true, false, false, false, false}});

    // A constant over the dictionary must preserve its non-identity mapping.
    auto constantProbe = BaseVector::wrapInConstant(3, 0, probe);
    checkKeyEquality(
        build,
        constantProbe,
        {{false, false, false},
         {true, true, true},
         {false, false, false},
         {false, false, false},
         {true, true, true}});
  }
}

} // namespace
} // namespace bytedance::bolt::exec::test
