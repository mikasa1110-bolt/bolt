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

#include "bolt/exec/bm/BmRestoreBuild.h"

#include <numeric>
#include <set>
#include <string>
#include <vector>

#include "bolt/common/base/tests/GTestUtils.h"
#include "bolt/common/testutil/TestValue.h"
#include "bolt/exec/bm/BmHashTable.h"
#include "bolt/exec/bm/BmJoinStore.h"
#include "bolt/exec/bm/detail/BmHashBuildCommon.h"
#include "bolt/exec/bm/tests/BmRowContainerTestBase.h"

namespace bytedance::bolt::exec::bm {
namespace {

class BmBuildStagesTest : public BmRowContainerTest {
 protected:
  static void SetUpTestSuite() {
    BOLT_TEST_VALUE_ENABLE();
    BmRowContainerTest::SetUpTestSuite();
  }

  void SetUp() override {
    BmRowContainerTest::SetUp();
    // ValidConfig() limits each bucket file to 64 KiB (2 files); enlarge it so
    // multi-chunk composite-key and skew tests do not exhaust spill files.
    bufferManager_.reset();
    memory::bm::BufferManagerConfig config;
    config.poolName = root_->name();
    config.spillStoreConfig.fileAllocatorConfig =
        memory::bm::test::ValidConfigWithDirectory(
            memory::bm::test::UniqueTempDir(root_->name()));
    config.spillStoreConfig.fileAllocatorConfig.file_size_limit_bytes =
        64 * 1024 * 1024;
    config.spillStoreConfig.fileAllocatorConfig.max_open_files_per_bucket = 4;
    bufferManager_ =
        memory::bm::BufferManager::Create(*root_, std::move(config));
  }

  struct CappedPool {
    memory::MemoryManager manager;
    std::shared_ptr<memory::MemoryPool> root;
    std::shared_ptr<memory::MemoryPool> leaf;

    CappedPool(const std::string& name, uint64_t capacity)
        : manager([] {
            memory::MemoryManager::Options opts;
            opts.useMemoryPoolForGluten = false;
            return opts;
          }()),
          root(manager.addRootPool(
              name,
              capacity,
              memory::MemoryReclaimer::create())),
          leaf(root->addLeafChild(name + "-leaf")) {}
  };

  std::shared_ptr<const core::HashJoinNode> makeJoinNode(
      core::JoinType joinType,
      const RowTypePtr& leftType,
      const RowTypePtr& rightType,
      const std::vector<std::string>& keyNames) {
    std::vector<std::string> leftNames;
    std::vector<TypePtr> leftTypes;
    leftNames.reserve(leftType->size());
    leftTypes.reserve(leftType->size());
    for (column_index_t i = 0; i < leftType->size(); ++i) {
      leftNames.push_back("l_" + leftType->nameOf(i));
      leftTypes.push_back(leftType->childAt(i));
    }
    auto uniqueLeftType = ROW(std::move(leftNames), std::move(leftTypes));
    auto left = std::make_shared<core::ValuesNode>(
        "left",
        std::vector<RowVectorPtr>{std::dynamic_pointer_cast<RowVector>(
            BaseVector::create(uniqueLeftType, 0, pool()))});
    auto right = std::make_shared<core::ValuesNode>(
        "right",
        std::vector<RowVectorPtr>{std::dynamic_pointer_cast<RowVector>(
            BaseVector::create(rightType, 0, pool()))});
    std::vector<core::FieldAccessTypedExprPtr> leftKeys;
    std::vector<core::FieldAccessTypedExprPtr> rightKeys;
    for (const auto& name : keyNames) {
      leftKeys.push_back(std::make_shared<core::FieldAccessTypedExpr>(
          leftType->findChild(name), "l_" + name));
      rightKeys.push_back(std::make_shared<core::FieldAccessTypedExpr>(
          rightType->findChild(name), name));
    }
    return std::make_shared<core::HashJoinNode>(
        "join",
        joinType,
        /*nullAware=*/false,
        leftKeys,
        rightKeys,
        nullptr,
        left,
        right,
        uniqueLeftType);
  }

  std::shared_ptr<BmJoinStore> makeStoreForSchema(
      const detail::BmHashBuildSchema& schema,
      const std::shared_ptr<memory::MemoryPool>& root,
      const std::shared_ptr<memory::bm::BufferManager>& bm,
      uint32_t rowBlockSize = 4096,
      uint32_t heapBlockSize = 4096) {
    return BmJoinStore::create(
        schema.tableType->children(),
        schema.nullableColumns,
        schema.keyTypes.size(),
        root,
        bm,
        rowBlockSize,
        heapBlockSize,
        schema.hasNextRowPointer,
        schema.hasProbedFlag,
        schema.cacheHash);
  }

  std::pair<std::shared_ptr<BmHashJoinBridge>, BmRestoreItem>
  publishAndTakeFirst(
      const detail::BmHashBuildSchema& schema,
      const std::vector<BmStoredRows>& roots,
      HashBitRange bits,
      std::optional<BmSiblingStats> siblingStats = std::nullopt) {
    auto bridge = std::make_shared<BmHashJoinBridge>();
    bridge->start();
    std::vector<BmRestoreItem> items;
    items.reserve(roots.size());
    for (const auto& root : roots) {
      if (root.numRows() > 0) {
        items.push_back(BmRestoreItem{root, 0, siblingStats});
      }
    }
    bridge->publishRouteOnly(
        detail::makeBmPublicationMetadata(schema, bits, true),
        {true, false, true},
        std::move(items));
    auto route = bridge->acquirePublication(nullptr);
    bridge->finishRound(std::move(route->publication));
    auto next = bridge->restoreInputOrFuture(nullptr);
    BOLT_CHECK(next.has_value() && next->item.has_value());
    return {std::move(bridge), std::move(*next->item)};
  }
};

TEST_F(BmBuildStagesTest, CompositeKeysSelectExpectedHashModes) {
  // 1) (VARCHAR, BIGINT) composite key caches hash, yet still selects kArray.
  {
    auto type = ROW({"k1", "k2", "v"}, {BIGINT(), VARCHAR(), BIGINT()});
    auto node = makeJoinNode(core::JoinType::kInner, type, type, {"k1", "k2"});
    auto schema = detail::makeBmHashBuildSchema(node);
    ASSERT_TRUE(schema.cacheHash);
    EXPECT_TRUE(detail::allKeysSupportValueIds(schema));

    auto store = makeStoreForSchema(schema, root_, bufferManager_);
    store->preparePartitions({0, 0});
    auto batch = makeRowVector({
        makeFlatVector<int64_t>({1, 2, 3, 4}),
        makeFlatVector<std::string>(
            {"long-string-value-000001",
             "long-string-value-000002",
             "long-string-value-000003",
             "long-string-value-000004"}),
        makeFlatVector<int64_t>({10, 20, 30, 40}),
    });
    std::vector<uint64_t> hashes{11, 22, 33, 44};
    store->appendBatch(0, batch, {hashes.data(), hashes.size()});
    auto roots = store->spillAll();
    auto [bridge, item] = publishAndTakeFirst(schema, roots, {0, 0});

    BmRestoreBuild restore(
        schema,
        store,
        bridge,
        pool(),
        BmRestorePolicy{},
        item,
        {true, false, true});
    restore.run();
    auto pub = bridge->acquirePublication(nullptr);
    ASSERT_TRUE(pub.has_value() && pub->publication->hasHashTable());
    EXPECT_EQ(
        BaseHashTable::HashMode::kArray, pub->publication->table->hashMode());
    EXPECT_EQ(4, pub->publication->table->numDistinct());
    bridge->finishRound(std::move(pub->publication));
    EXPECT_TRUE(roots[0].consumed());
  }

  // 2) (BIGINT, BIGINT) composite key caches hash and hits kNormalizedKey
  //    when both range and distinct products exceed kArrayHashMaxSize.
  {
    auto type = ROW({"k1", "k2"}, {BIGINT(), BIGINT()});
    auto node = makeJoinNode(core::JoinType::kInner, type, type, {"k1", "k2"});
    auto schema = detail::makeBmHashBuildSchema(node);
    ASSERT_TRUE(schema.cacheHash);
    EXPECT_TRUE(detail::allKeysSupportValueIds(schema));

    auto store = makeStoreForSchema(schema, root_, bufferManager_);
    store->preparePartitions({0, 0});
    constexpr int32_t kNumRows = 2000;
    std::vector<int64_t> k1(kNumRows);
    std::vector<int64_t> k2(kNumRows);
    std::vector<uint64_t> hashes(kNumRows);
    for (int32_t i = 0; i < kNumRows; ++i) {
      k1[i] = i;
      k2[i] = static_cast<int64_t>(i) * kNumRows;
      hashes[i] = static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ULL;
    }
    store->appendBatch(
        0,
        makeRowVector({
            makeFlatVector<int64_t>(k1),
            makeFlatVector<int64_t>(k2),
        }),
        {hashes.data(), hashes.size()});
    auto roots = store->spillAll();
    auto [bridge, item] = publishAndTakeFirst(schema, roots, {0, 0});

    BmRestoreBuild restore(
        schema,
        store,
        bridge,
        pool(),
        BmRestorePolicy{},
        item,
        {true, false, true});
    restore.run();
    auto pub = bridge->acquirePublication(nullptr);
    ASSERT_TRUE(pub.has_value() && pub->publication->hasHashTable());
    EXPECT_EQ(
        BaseHashTable::HashMode::kNormalizedKey,
        pub->publication->table->hashMode());
    EXPECT_EQ(kNumRows, pub->publication->table->numDistinct());
    bridge->finishRound(std::move(pub->publication));
  }

  // 3) (DOUBLE, BIGINT) composite key omits unreachable 16 MiB array
  //    directory in admission while createBmBuildTable still passes kArray and
  //    falls back cleanly to kHash (DOUBLE does not support ValueIds).
  {
    auto type = ROW({"k1", "k2"}, {DOUBLE(), BIGINT()});
    auto node = makeJoinNode(core::JoinType::kInner, type, type, {"k1", "k2"});
    auto schema = detail::makeBmHashBuildSchema(node);
    ASSERT_TRUE(schema.cacheHash);
    EXPECT_FALSE(detail::allKeysSupportValueIds(schema));

    const auto largeEstimate = detail::estimateBmBuildTableAdmission(
        schema, 100, 10ULL << 20, 8, 256ULL << 20);
    EXPECT_EQ(0, largeEstimate.arrayDirectoryBytes);
    EXPECT_EQ(80ULL << 20, largeEstimate.outputHeadroomBytes);

    const auto smallEstimate = detail::estimateBmBuildTableAdmission(
        schema, 100, 10ULL << 20, 8, 200ULL << 10);
    EXPECT_EQ(0, smallEstimate.arrayDirectoryBytes);
    EXPECT_EQ(100ULL << 10, smallEstimate.outputHeadroomBytes);

    auto store = makeStoreForSchema(schema, root_, bufferManager_);
    store->preparePartitions({0, 0});
    auto batch = makeRowVector({
        makeFlatVector<double>({1.5, 2.5, 3.5}),
        makeFlatVector<int64_t>({1, 2, 3}),
    });
    std::vector<uint64_t> hashes{101, 102, 103};
    store->appendBatch(0, batch, {hashes.data(), hashes.size()});
    auto roots = store->spillAll();
    auto [bridge, item] = publishAndTakeFirst(schema, roots, {0, 0});

    BmRestoreBuild restore(
        schema,
        store,
        bridge,
        pool(),
        BmRestorePolicy{},
        item,
        {true, false, true});
    restore.run();
    auto pub = bridge->acquirePublication(nullptr);
    ASSERT_TRUE(pub.has_value() && pub->publication->hasHashTable());
    EXPECT_EQ(
        BaseHashTable::HashMode::kHash, pub->publication->table->hashMode());
    EXPECT_EQ(3, pub->publication->table->numDistinct());
    bridge->finishRound(std::move(pub->publication));
  }
}

TEST_F(BmBuildStagesTest, RestoreDownsizesReservationForSiblingProbePool) {
  auto type = ROW({"k"}, {BIGINT()});
  auto node = makeJoinNode(core::JoinType::kInner, type, type, {"k"});
  auto schema = detail::makeBmHashBuildSchema(node);
  auto store = makeStoreForSchema(schema, root_, bufferManager_);
  store->preparePartitions({0, 0});
  std::vector<int64_t> keys(128);
  std::iota(keys.begin(), keys.end(), 1);
  store->appendBatch(0, makeRowVector({makeFlatVector<int64_t>(keys)}));
  auto roots = store->spillAll();
  auto [bridge, item] = publishAndTakeFirst(schema, roots, {0, 0});

  CappedPool shared("shared-restore-probe", 128ULL << 20);
  auto probePool = shared.root->addLeafChild("probe-leaf");
  BmRestorePolicy policy;
  policy.preferredOutputBatchBytes = 10ULL << 20;
  policy.outputReservationMultiple = 8; // 80 MiB output headroom.

  BmRestoreBuild restore(
      schema,
      store,
      bridge,
      shared.leaf.get(),
      policy,
      item,
      {true, false, true});
  restore.run();

  // After publishProbeTable, the 80 MiB output headroom must be released so
  // the sibling probe pool can allocate 64 MiB from the same 128 MiB root.
  EXPECT_LT(
      shared.leaf->reservedBytes() - shared.leaf->currentBytes(), 8ULL << 20);
  EXPECT_LT(shared.leaf->availableReservation(), 8ULL << 20);
  void* probeBuf = probePool->allocate(64ULL << 20);
  ASSERT_NE(nullptr, probeBuf);
  probePool->free(probeBuf, 64ULL << 20);

  auto pub = bridge->acquirePublication(nullptr);
  ASSERT_TRUE(pub.has_value() && pub->publication->hasHashTable());
  bridge->finishRound(std::move(pub->publication));
}

// 7(a): Single-key pure skew (7 of 8 buckets empty -> median == 0) hits
// direct range split at depth 0 without wasting a repartition pass.
TEST_F(BmBuildStagesTest, SingleKeyPureSkewHitsMedianZeroDirectRangeSplit) {
  auto type = ROW({"k"}, {BIGINT()});
  auto node = makeJoinNode(core::JoinType::kInner, type, type, {"k"});
  auto schema = detail::makeBmHashBuildSchema(node);
  auto store = makeStoreForSchema(schema, root_, bufferManager_);
  store->preparePartitions({0, 3});
  store->appendBatch(
      0,
      makeRowVector({makeFlatVector<int64_t>(std::vector<int64_t>(200, 42))}));
  auto roots = store->spillAll();
  const auto siblingStats = computeBmSiblingStats(roots);
  ASSERT_TRUE(siblingStats.has_value());
  EXPECT_EQ(0, siblingStats->medianRows);
  auto [bridge, item] =
      publishAndTakeFirst(schema, roots, {0, 3}, siblingStats);

  CappedPool tightPool("single-key-pure-skew", 1024);
  BmRestorePolicy policy;
  policy.supportSkew = true;
  policy.spillNumPartitionBits = 2;
  BmRestoreBuild restore(
      schema,
      store,
      bridge,
      tightPool.leaf.get(),
      policy,
      item,
      {true, false, true});
  restore.run();
  EXPECT_EQ(0, restore.stats().repartitionCount);
  EXPECT_EQ(1, restore.stats().rangeSplitCount);

  int rangesBuilt = 0;
  for (;;) {
    auto next = bridge->restoreInputOrFuture(nullptr);
    ASSERT_TRUE(next.has_value());
    if (next->noMore) {
      break;
    }
    EXPECT_EQ(BmJoinStore::DescriptorKind::kRange, next->item->rows.kind());
    BmRestoreBuild rangeRestore(
        schema,
        store,
        bridge,
        pool(),
        BmRestorePolicy{},
        *next->item,
        {true, false, true});
    rangeRestore.run();
    auto pub = bridge->acquirePublication(nullptr);
    ASSERT_TRUE(pub.has_value() && pub->publication->hasHashTable());
    bridge->finishRound(std::move(pub->publication));
    ++rangesBuilt;
  }
  EXPECT_GE(rangesBuilt, 2);
  EXPECT_TRUE(roots[0].consumed());
}

// 7(b): Sparse 1-row bucket noise (max/min == 200) and 2-partition 75%/25%
// mild skew must NOT false-trigger range splitting under lower median.
TEST_F(
    BmBuildStagesTest,
    SparseSmallBucketAndTwoPartitionMildSkewDoNotFalseTrigger) {
  auto type = ROW({"k"}, {BIGINT()});
  auto node = makeJoinNode(core::JoinType::kInner, type, type, {"k"});
  auto schema = detail::makeBmHashBuildSchema(node);

  // Subcase 1: 8 buckets, P0..P6 each have 200 distinct rows, P7 has 1 row.
  {
    auto store = makeStoreForSchema(schema, root_, bufferManager_);
    store->preparePartitions({0, 3});
    for (PartitionId p = 0; p < 7; ++p) {
      std::vector<int64_t> keys(200);
      std::iota(keys.begin(), keys.end(), static_cast<int64_t>(p) * 1000 + 1);
      store->appendBatch(p, makeRowVector({makeFlatVector<int64_t>(keys)}));
    }
    store->appendBatch(7, makeRowVector({makeFlatVector<int64_t>({999999})}));
    auto roots = store->spillAll();
    const auto siblingStats = computeBmSiblingStats(roots);
    ASSERT_TRUE(siblingStats.has_value());
    EXPECT_EQ(200, siblingStats->medianRows);
    auto [bridge, item] =
        publishAndTakeFirst(schema, roots, {0, 3}, siblingStats);

    CappedPool tightPool("sparse-bucket-noise", 1024);
    BmRestorePolicy policy;
    policy.supportSkew = true;
    policy.spillNumPartitionBits = 2;
    BmRestoreBuild restore(
        schema,
        store,
        bridge,
        tightPool.leaf.get(),
        policy,
        item,
        {true, false, true});
    restore.run();
    EXPECT_EQ(0, restore.stats().rangeSplitCount);
    EXPECT_EQ(1, restore.stats().repartitionCount);
    bridge->cancel();
    for (size_t i = 1; i < roots.size(); ++i) {
      if (roots[i].numRows() > 0 && !roots[i].consumed()) {
        store->consume(roots[i]);
      }
    }
  }

  // Subcase 2: 2 buckets (numBits = 1), 75 vs 25 -> ratio 3x < 4x.
  {
    auto store = makeStoreForSchema(schema, root_, bufferManager_);
    store->preparePartitions({0, 1});
    std::vector<int64_t> p0Keys(75);
    std::iota(p0Keys.begin(), p0Keys.end(), 1);
    std::vector<int64_t> p1Keys(25);
    std::iota(p1Keys.begin(), p1Keys.end(), 1001);
    store->appendBatch(0, makeRowVector({makeFlatVector<int64_t>(p0Keys)}));
    store->appendBatch(1, makeRowVector({makeFlatVector<int64_t>(p1Keys)}));
    auto roots = store->spillAll();
    const auto siblingStats = computeBmSiblingStats(roots);
    ASSERT_TRUE(siblingStats.has_value());
    EXPECT_EQ(25, siblingStats->medianRows);
    auto [bridge, item] =
        publishAndTakeFirst(schema, roots, {0, 1}, siblingStats);

    CappedPool tightPool("mild-skew-pool", 1024);
    BmRestorePolicy policy;
    policy.supportSkew = true;
    policy.spillNumPartitionBits = 2;
    BmRestoreBuild restore(
        schema,
        store,
        bridge,
        tightPool.leaf.get(),
        policy,
        item,
        {true, false, true});
    restore.run();
    EXPECT_EQ(0, restore.stats().rangeSplitCount);
    EXPECT_EQ(1, restore.stats().repartitionCount);
    bridge->cancel();
    if (roots[1].numRows() > 0 && !roots[1].consumed()) {
      store->consume(roots[1]);
    }
  }
}

// 7(c): Wide VARCHAR byte skew triggers range split when row ratio is only 2x
// (< 4x) and respects skewMedianRatioThreshold and supportSkew.
TEST_F(
    BmBuildStagesTest,
    WideVarcharByteSkewTriggersRangeSplitAndRespectsThresholds) {
  EXPECT_FALSE(
      detail::bmJoinSupportsSkewPartition(core::JoinType::kAnti, true));
  EXPECT_FALSE(detail::bmJoinSupportsSkewPartition(
      core::JoinType::kLeftSemiFilter, true));
  EXPECT_TRUE(
      detail::bmJoinSupportsSkewPartition(core::JoinType::kInner, true));
  EXPECT_TRUE(detail::bmJoinSupportsSkewPartition(core::JoinType::kLeft, true));
  EXPECT_TRUE(
      detail::bmJoinSupportsSkewPartition(core::JoinType::kRight, true));
  EXPECT_TRUE(detail::bmJoinSupportsSkewPartition(core::JoinType::kFull, true));

  auto type = ROW({"k", "v"}, {BIGINT(), VARCHAR()});
  auto node = makeJoinNode(core::JoinType::kInner, type, type, {"k"});
  auto schema = detail::makeBmHashBuildSchema(node);

  auto makeByteSkewStore = [&]() {
    auto store = makeStoreForSchema(
        schema,
        root_,
        bufferManager_,
        /*rowBlockSize=*/4096,
        /*heapBlockSize=*/4096);
    store->preparePartitions({0, 3});
    std::vector<int64_t> hotKeys(40);
    std::iota(hotKeys.begin(), hotKeys.end(), 1);
    std::vector<std::string> wideStrings;
    wideStrings.reserve(40);
    for (int i = 0; i < 40; ++i) {
      wideStrings.push_back(std::string(512, 'a' + (i % 26)));
    }
    store->appendBatch(
        0,
        makeRowVector({
            makeFlatVector<int64_t>(hotKeys),
            makeFlatVector<std::string>(wideStrings),
        }));
    for (PartitionId p = 1; p < 8; ++p) {
      std::vector<int64_t> keys(20);
      std::iota(keys.begin(), keys.end(), static_cast<int64_t>(p) * 1000 + 1);
      store->appendBatch(
          p,
          makeRowVector({
              makeFlatVector<int64_t>(keys),
              makeFlatVector<std::string>(std::vector<std::string>(20, "abcd")),
          }));
    }
    return store;
  };

  // Default policy: byte ratio >= 4x triggers direct range split even when row
  // ratio is only 2x.
  {
    auto store = makeByteSkewStore();
    auto roots = store->spillAll();
    const auto siblingStats = computeBmSiblingStats(roots);
    ASSERT_TRUE(siblingStats.has_value());
    EXPECT_EQ(20, siblingStats->medianRows);
    EXPECT_LT(
        roots[0].numRows(),
        siblingStats->medianRows * static_cast<uint64_t>(4));
    EXPECT_GE(
        roots[0].logicalBytes(),
        siblingStats->medianLogicalBytes * static_cast<uint64_t>(4));

    auto [bridge, item] =
        publishAndTakeFirst(schema, roots, {0, 3}, siblingStats);
    CappedPool tightPool("byte-skew-hit", 1024);
    BmRestorePolicy policy;
    policy.supportSkew = true;
    policy.spillNumPartitionBits = 2;
    BmRestoreBuild restore(
        schema,
        store,
        bridge,
        tightPool.leaf.get(),
        policy,
        item,
        {true, false, true});
    restore.run();
    EXPECT_EQ(0, restore.stats().repartitionCount);
    EXPECT_EQ(1, restore.stats().rangeSplitCount);
    bridge->cancel();
    for (size_t i = 1; i < roots.size(); ++i) {
      if (roots[i].numRows() > 0 && !roots[i].consumed()) {
        store->consume(roots[i]);
      }
    }
  }

  // Raising skewMedianRatioThreshold disables the byte-skew trigger.
  {
    auto store = makeByteSkewStore();
    auto roots = store->spillAll();
    const auto siblingStats = computeBmSiblingStats(roots);
    auto [bridge, item] =
        publishAndTakeFirst(schema, roots, {0, 3}, siblingStats);
    CappedPool tightPool("byte-skew-high-threshold", 1024);
    BmRestorePolicy policy;
    policy.supportSkew = true;
    policy.skewMedianRatioThreshold = 10000;
    policy.spillNumPartitionBits = 2;
    BmRestoreBuild restore(
        schema,
        store,
        bridge,
        tightPool.leaf.get(),
        policy,
        item,
        {true, false, true});
    restore.run();
    EXPECT_EQ(0, restore.stats().rangeSplitCount);
    EXPECT_EQ(1, restore.stats().repartitionCount);
    bridge->cancel();
    for (size_t i = 1; i < roots.size(); ++i) {
      if (roots[i].numRows() > 0 && !roots[i].consumed()) {
        store->consume(roots[i]);
      }
    }
  }

  // supportSkew = false forces repartition even under byte skew.
  {
    auto store = makeByteSkewStore();
    auto roots = store->spillAll();
    const auto siblingStats = computeBmSiblingStats(roots);
    auto [bridge, item] =
        publishAndTakeFirst(schema, roots, {0, 3}, siblingStats);
    CappedPool tightPool("byte-skew-disabled", 1024);
    BmRestorePolicy policy;
    policy.supportSkew = false;
    policy.spillNumPartitionBits = 2;
    BmRestoreBuild restore(
        schema,
        store,
        bridge,
        tightPool.leaf.get(),
        policy,
        item,
        {true, false, true});
    restore.run();
    EXPECT_EQ(0, restore.stats().rangeSplitCount);
    EXPECT_EQ(1, restore.stats().repartitionCount);
    bridge->cancel();
    for (size_t i = 1; i < roots.size(); ++i) {
      if (roots[i].numRows() > 0 && !roots[i].consumed()) {
        store->consume(roots[i]);
      }
    }
  }
}

// 7(d): Dual 49% hotspots mixed with ordinary keys both direct-split into
// ranges at depth 0 (repartitionCount == 0 for both).
TEST_F(
    BmBuildStagesTest,
    Dual49PercentHotspotsBothDirectRangeSplitAtDepthZero) {
  auto type = ROW({"k"}, {BIGINT()});
  auto node = makeJoinNode(core::JoinType::kInner, type, type, {"k"});
  auto schema = detail::makeBmHashBuildSchema(node);
  auto store = makeStoreForSchema(schema, root_, bufferManager_);
  store->preparePartitions({0, 3});

  auto makeHotKeys = [](int64_t hotKey, int64_t baseOrdinary) {
    std::vector<int64_t> keys(970, hotKey);
    for (int64_t i = 0; i < 10; ++i) {
      keys.push_back(baseOrdinary + i);
    }
    return keys;
  };
  store->appendBatch(
      0, makeRowVector({makeFlatVector<int64_t>(makeHotKeys(1000, 1))}));
  store->appendBatch(
      1, makeRowVector({makeFlatVector<int64_t>(makeHotKeys(2000, 11))}));
  for (PartitionId p = 2; p < 8; ++p) {
    std::vector<int64_t> keys(7);
    std::iota(keys.begin(), keys.end(), static_cast<int64_t>(p) * 100 + 1);
    store->appendBatch(p, makeRowVector({makeFlatVector<int64_t>(keys)}));
  }

  auto roots = store->spillAll();
  const auto siblingStats = computeBmSiblingStats(roots);
  ASSERT_TRUE(siblingStats.has_value());
  EXPECT_EQ(7, siblingStats->medianRows);

  auto bridge = std::make_shared<BmHashJoinBridge>();
  bridge->start();
  std::vector<BmRestoreItem> rootItems;
  rootItems.reserve(roots.size());
  for (const auto& root : roots) {
    if (root.numRows() > 0) {
      rootItems.push_back(BmRestoreItem{root, 0, siblingStats});
    }
  }
  bridge->publishRouteOnly(
      detail::makeBmPublicationMetadata(schema, {0, 3}, true),
      {true, false, true},
      std::move(rootItems));
  auto route = bridge->acquirePublication(nullptr);
  bridge->finishRound(std::move(route->publication));

  CappedPool tightPool("dual-hotspot-tight", 1024);
  BmRestorePolicy splitPolicy;
  splitPolicy.supportSkew = true;
  splitPolicy.spillNumPartitionBits = 2;

  for (int hotIdx = 0; hotIdx < 2; ++hotIdx) {
    auto next = bridge->restoreInputOrFuture(nullptr);
    ASSERT_TRUE(next.has_value() && next->item.has_value());
    EXPECT_TRUE(next->item->rows.sameIdentity(roots[hotIdx]));

    BmRestoreBuild hotRestore(
        schema,
        store,
        bridge,
        tightPool.leaf.get(),
        splitPolicy,
        *next->item,
        {true, false, true});
    hotRestore.run();
    EXPECT_EQ(0, hotRestore.stats().repartitionCount);
    EXPECT_EQ(1, hotRestore.stats().rangeSplitCount);

    uint64_t builtRows = 0;
    for (;;) {
      auto rangeNext = bridge->restoreInputOrFuture(nullptr);
      ASSERT_TRUE(rangeNext.has_value() && rangeNext->item.has_value());
      if (rangeNext->item->rows.kind() != BmJoinStore::DescriptorKind::kRange) {
        // Done with current hotspot ranges; verify we consumed it before P1.
        EXPECT_EQ(0, hotIdx);
        EXPECT_TRUE(rangeNext->item->rows.sameIdentity(roots[1]));
        EXPECT_EQ(980, builtRows);
        EXPECT_TRUE(roots[hotIdx].consumed());

        // Handle P1 immediately in this loop iteration.
        BmRestoreBuild secondHotRestore(
            schema,
            store,
            bridge,
            tightPool.leaf.get(),
            splitPolicy,
            *rangeNext->item,
            {true, false, true});
        secondHotRestore.run();
        EXPECT_EQ(0, secondHotRestore.stats().repartitionCount);
        EXPECT_EQ(1, secondHotRestore.stats().rangeSplitCount);
        uint64_t secondBuiltRows = 0;
        for (;;) {
          auto p1Next = bridge->restoreInputOrFuture(nullptr);
          ASSERT_TRUE(p1Next.has_value() && p1Next->item.has_value());
          if (p1Next->item->rows.kind() !=
              BmJoinStore::DescriptorKind::kRange) {
            break;
          }
          BmRestoreBuild rangeBuild(
              schema,
              store,
              bridge,
              pool(),
              BmRestorePolicy{},
              *p1Next->item,
              {true, false, true});
          rangeBuild.run();
          auto pub = bridge->acquirePublication(nullptr);
          ASSERT_TRUE(pub.has_value() && pub->publication->hasHashTable());
          secondBuiltRows += static_cast<uint64_t>(
              static_cast<const BmHashTable*>(pub->publication->table.get())
                  ->numRows());
          bridge->finishRound(std::move(pub->publication));
        }
        EXPECT_EQ(980, secondBuiltRows);
        EXPECT_TRUE(roots[1].consumed());
        hotIdx = 2;
        break;
      }
      BmRestoreBuild rangeBuild(
          schema,
          store,
          bridge,
          pool(),
          BmRestorePolicy{},
          *rangeNext->item,
          {true, false, true});
      rangeBuild.run();
      auto pub = bridge->acquirePublication(nullptr);
      ASSERT_TRUE(pub.has_value() && pub->publication->hasHashTable());
      builtRows += static_cast<uint64_t>(
          static_cast<const BmHashTable*>(pub->publication->table.get())
              ->numRows());
      bridge->finishRound(std::move(pub->publication));
    }
  }

  bridge->cancel();
  for (size_t i = 2; i < roots.size(); ++i) {
    if (roots[i].numRows() > 0 && !roots[i].consumed()) {
      store->consume(roots[i]);
    }
  }
}

TEST_F(BmBuildStagesTest, RepartitionSizesWindowToMaxChunkAndEvictsParent) {
  auto type = ROW({"k", "v"}, {BIGINT(), VARCHAR()});
  auto node = makeJoinNode(core::JoinType::kInner, type, type, {"k"});
  auto schema = detail::makeBmHashBuildSchema(node);
  auto store = makeStoreForSchema(
      schema,
      root_,
      bufferManager_,
      /*rowBlockSize=*/65536,
      /*heapBlockSize=*/65536);
  store->preparePartitions({0, 0});
  std::vector<int64_t> keys(200);
  std::iota(keys.begin(), keys.end(), 1);
  std::vector<std::string> vals;
  vals.reserve(200);
  for (int i = 0; i < 200; ++i) {
    vals.push_back(std::string(64, 'a' + (i % 26)));
  }
  store->appendBatch(
      0,
      makeRowVector({
          makeFlatVector<int64_t>(keys),
          makeFlatVector<std::string>(vals),
      }));
  auto roots = store->spillAll();
  ASSERT_GT(roots[0].chunkInfos().front().capacityBytes, 1024);

  auto [bridge, item] = publishAndTakeFirst(schema, roots, {0, 0});
  CappedPool tightPool("tight-table-pool", 1024);

  BmRestorePolicy policy;
  policy.preferredOutputBatchBytes = 1024;
  policy.spillNumPartitionBits = 2;
  policy.supportSkew = true;

  bool sawRepartitionWriting = false;
  tsan_atomic<bool> nonReclaimable{true};
  BmRestoreBuild* restorePtr = nullptr;
  {
    SCOPED_TESTVALUE_SET(
        "bytedance::bolt::exec::bm::BmRestoreBuild::repartitionHash",
        std::function<void(BmRestoreBuild*)>([&](BmRestoreBuild* r) {
          EXPECT_EQ(restorePtr, r);
          sawRepartitionWriting = r->isRepartitionWriting();
          EXPECT_FALSE(tsanAtomicValue(nonReclaimable));
        }));
    BmRestoreBuild restore(
        schema,
        store,
        bridge,
        tightPool.leaf.get(),
        policy,
        item,
        {true, false, true},
        &nonReclaimable);
    restorePtr = &restore;
    restore.run();
    EXPECT_FALSE(restore.isRepartitionWriting());
    EXPECT_TRUE(tsanAtomicValue(nonReclaimable));
    EXPECT_EQ(1, restore.stats().repartitionCount);
    EXPECT_GT(restore.stats().repartitionWindows, 0);
  }
#ifndef NDEBUG
  EXPECT_TRUE(sawRepartitionWriting);
#endif
  EXPECT_TRUE(roots[0].consumed());
  auto childRoute = bridge->acquirePublication(nullptr);
  ASSERT_TRUE(childRoute.has_value());
  EXPECT_EQ(BmRoundKind::kRouteOnly, childRoute->publication->roundKind);
  EXPECT_GE(childRoute->publication->pending.size(), 2);
  EXPECT_EQ(
      policy.spillStartPartitionBit,
      childRoute->publication->metadata.partitionBits.begin());
  EXPECT_EQ(
      policy.spillNumPartitionBits,
      childRoute->publication->metadata.partitionBits.numBits());
  bridge->finishRound(std::move(childRoute->publication));
  bridge->cancel();
}

TEST_F(BmBuildStagesTest, ReversedAdmissionSkipsDiskReadOnTableReserveFailure) {
  auto type = ROW({"k"}, {BIGINT()});
  auto node = makeJoinNode(core::JoinType::kInner, type, type, {"k"});
  auto schema = detail::makeBmHashBuildSchema(node);
  auto store = makeStoreForSchema(schema, root_, bufferManager_);
  store->preparePartitions({0, 0});
  std::vector<int64_t> keys(64);
  std::iota(keys.begin(), keys.end(), 1);
  store->appendBatch(0, makeRowVector({makeFlatVector<int64_t>(keys)}));
  auto roots = store->spillAll();

  auto [bridge, item] = publishAndTakeFirst(schema, roots, {0, 0});
  CappedPool tightPool("tight-admission-pool", 1024);

  BmRestorePolicy policy;
  policy.maxSpillLevel = 0;
  policy.supportSkew = false;

  const auto beforeReads = bufferManager_->stats().spillReadCount;
  BmRestoreBuild restore(
      schema,
      store,
      bridge,
      tightPool.leaf.get(),
      policy,
      item,
      {true, false, true});
  BOLT_ASSERT_THROW(restore.run(), "cannot repartition further");
  EXPECT_EQ(beforeReads, bufferManager_->stats().spillReadCount);
  bridge->cancel();
  store->consume(roots[0]);
}

TEST_F(BmBuildStagesTest, NonRootSingleKeySkewFallsBackToRanges) {
  auto type = ROW({"k"}, {BIGINT()});
  auto node = makeJoinNode(core::JoinType::kInner, type, type, {"k"});
  auto schema = detail::makeBmHashBuildSchema(node);
  auto store = makeStoreForSchema(schema, root_, bufferManager_);
  store->preparePartitions({0, 0});
  store->appendBatch(
      0, makeRowVector({makeFlatVector<int64_t>({42, 42, 42, 42, 42, 42})}));
  auto roots = store->spillAll();
  auto [bridge, rootItem] = publishAndTakeFirst(schema, roots, {0, 0});

  store->preparePartitions({0, 1}, &roots[0]);
  store->appendBatch(
      0, makeRowVector({makeFlatVector<int64_t>({42, 42, 42, 42, 42, 42})}));
  auto children = store->spillAll();
  ASSERT_TRUE(bridge->commitRepartitionRoute(
      rootItem.rows,
      detail::makeBmPublicationMetadata(schema, {0, 1}, true),
      {true, false, true},
      {BmRestoreItem{children[0], 1, std::nullopt}},
      [&] { store->commitChildren(roots[0]); }));
  auto childRoute = bridge->acquirePublication(nullptr);
  bridge->finishRound(std::move(childRoute->publication));
  auto childNext = bridge->restoreInputOrFuture(nullptr);
  ASSERT_TRUE(childNext.has_value() && childNext->item.has_value());
  EXPECT_EQ(1, childNext->item->depth);

  CappedPool tightPool("skew-tight-pool", 1024);

  BmRestorePolicy noSkewPolicy;
  noSkewPolicy.supportSkew = false;
  BmRestoreBuild failRestore(
      schema,
      store,
      bridge,
      tightPool.leaf.get(),
      noSkewPolicy,
      *childNext->item,
      {true, false, true});
  BOLT_ASSERT_THROW(failRestore.run(), "no progress");

  BmRestorePolicy skewPolicy;
  skewPolicy.supportSkew = true;
  BmRestoreBuild skewRestore(
      schema,
      store,
      bridge,
      tightPool.leaf.get(),
      skewPolicy,
      *childNext->item,
      {true, false, true});
  skewRestore.run();
  EXPECT_EQ(1, skewRestore.stats().rangeSplitCount);

  int rangesBuilt = 0;
  for (;;) {
    auto next = bridge->restoreInputOrFuture(nullptr);
    ASSERT_TRUE(next.has_value());
    if (next->noMore) {
      break;
    }
    EXPECT_EQ(1, next->item->depth);
    EXPECT_EQ(BmJoinStore::DescriptorKind::kRange, next->item->rows.kind());
    BmRestoreBuild rangeRestore(
        schema,
        store,
        bridge,
        pool(),
        BmRestorePolicy{},
        *next->item,
        {true, false, true});
    rangeRestore.run();
    auto pub = bridge->acquirePublication(nullptr);
    ASSERT_TRUE(pub.has_value() && pub->publication->hasHashTable());
    bridge->finishRound(std::move(pub->publication));
    ++rangesBuilt;
  }
  EXPECT_GE(rangesBuilt, 2);
  EXPECT_TRUE(children[0].consumed());
}

TEST_F(BmBuildStagesTest, RangeAdmissionFailureThrowsMemCapExceeded) {
  auto type = ROW({"k"}, {BIGINT()});
  auto node = makeJoinNode(core::JoinType::kInner, type, type, {"k"});
  auto schema = detail::makeBmHashBuildSchema(node);
  auto store = makeStoreForSchema(schema, root_, bufferManager_);
  store->preparePartitions({0, 0});
  store->appendBatch(0, makeRowVector({makeFlatVector<int64_t>({1, 2, 3, 4})}));
  auto roots = store->spillAll();
  auto [bridge, rootItem] = publishAndTakeFirst(schema, roots, {0, 0});

  const auto seg = roots[0].segments()[0];
  auto draft = store->prepareRanges(roots[0], {{{seg, 0, 2}}, {{seg, 2, 2}}});
  auto ranges = draft.descriptors();
  ASSERT_TRUE(bridge->commitRanges(
      rootItem.rows,
      {BmRestoreItem{ranges[0], 0, std::nullopt},
       BmRestoreItem{ranges[1], 0, std::nullopt}},
      [&] { store->commitRanges(std::move(draft)); }));
  auto next = bridge->restoreInputOrFuture(nullptr);
  ASSERT_TRUE(next.has_value() && next->item.has_value());

  CappedPool tightPool("range-tight-pool", 1024);
  BmRestoreBuild firstRestore(
      schema,
      store,
      bridge,
      tightPool.leaf.get(),
      BmRestorePolicy{},
      *next->item,
      {true, false, true});
  firstRestore.run();
  EXPECT_EQ(1, firstRestore.stats().rangeSplitCount);

  auto splitNext = bridge->restoreInputOrFuture(nullptr);
  ASSERT_TRUE(splitNext.has_value() && splitNext->item.has_value());
  EXPECT_EQ(1, splitNext->item->rows.numRows());
  BmRestoreBuild restore(
      schema,
      store,
      bridge,
      tightPool.leaf.get(),
      BmRestorePolicy{},
      *splitNext->item,
      {true, false, true});
  BOLT_ASSERT_THROW(restore.run(), "BM range restore failed");
  bridge->cancel();
  store->consume(splitNext->item->rows);
  store->consume(ranges[1]);
}

TEST_F(BmBuildStagesTest, ReferenceBudgetExcludesSelfStorePoolUsage) {
  CappedPool shared("budget-test", 100ULL << 20);
  auto joinNode = shared.root->addAggregateChild("join-node");
  auto opPool = joinNode->addLeafChild("build-op");
  auto storePool = shared.root->addLeafChild("bm-store");
  auto siblingPool = shared.root->addLeafChild("sibling");

  void* b1 = opPool->allocate(10ULL << 20);
  void* b2 = storePool->allocate(20ULL << 20);
  void* b3 = siblingPool->allocate(30ULL << 20);

  // Only siblingPool (30 MiB) should be subtracted from 100 MiB -> 70 MiB.
  EXPECT_EQ(
      70ULL << 20,
      detail::computeBmReferenceBudgetBytes(
          shared.root.get(), joinNode.get(), 0, storePool.get()));
  EXPECT_EQ(
      40ULL << 20,
      detail::computeBmReferenceBudgetBytes(
          shared.root.get(), joinNode.get(), 40ULL << 20, storePool.get()));

  opPool->free(b1, 10ULL << 20);
  storePool->free(b2, 20ULL << 20);
  siblingPool->free(b3, 30ULL << 20);
}

TEST_F(
    BmBuildStagesTest,
    MaxSpillLevelNegativeOneAllowsUnlimitedRepartitionDepth) {
  auto type = ROW({"k"}, {BIGINT()});
  auto node = makeJoinNode(core::JoinType::kInner, type, type, {"k"});
  auto schema = detail::makeBmHashBuildSchema(node);
  auto store = makeStoreForSchema(schema, root_, bufferManager_);
  store->preparePartitions({0, 0});
  std::vector<int64_t> keys(64);
  std::iota(keys.begin(), keys.end(), 1);
  store->appendBatch(0, makeRowVector({makeFlatVector<int64_t>(keys)}));
  auto roots = store->spillAll();
  auto [bridge, item] = publishAndTakeFirst(schema, roots, {0, 0});
  // Simulate a deep partition; maxSpillLevel = -1 must mean unlimited depth.
  item.depth = 5;

  CappedPool tightPool("unlimited-depth-pool", 1024);
  BmRestorePolicy policy;
  policy.maxSpillLevel = -1;
  policy.supportSkew = false;
  policy.spillNumPartitionBits = 2;

  BmRestoreBuild restore(
      schema,
      store,
      bridge,
      tightPool.leaf.get(),
      policy,
      item,
      {true, false, true});
  restore.run();
  EXPECT_EQ(1, restore.stats().repartitionCount);

  auto childRoute = bridge->acquirePublication(nullptr);
  ASSERT_TRUE(childRoute.has_value());
  EXPECT_EQ(BmRoundKind::kRouteOnly, childRoute->publication->roundKind);
  bridge->finishRound(std::move(childRoute->publication));
  auto childNext = bridge->restoreInputOrFuture(nullptr);
  ASSERT_TRUE(childNext.has_value() && childNext->item.has_value());
  EXPECT_EQ(6, childNext->item->depth);
  bridge->cancel();
}

TEST_F(
    BmBuildStagesTest,
    RepartitionAbortGuardReleasesReaderBeforeAbortingChildren) {
  auto type = ROW({"k", "v"}, {BIGINT(), VARCHAR()});
  auto node = makeJoinNode(core::JoinType::kInner, type, type, {"k"});
  auto schema = detail::makeBmHashBuildSchema(node);

  auto makeLocalEnv = [&](uint64_t capBytes) {
    auto localRoot = memory::memoryManager()->addRootPool(
        fmt::format(
            "bm-repart-abort-{}",
            testing::UnitTest::GetInstance()->current_test_info()->name()),
        capBytes,
        memory::MemoryReclaimer::create());
    memory::bm::BufferManagerConfig config;
    config.poolName = localRoot->name();
    config.spillStoreConfig.fileAllocatorConfig =
        memory::bm::test::ValidConfigWithDirectory(
            memory::bm::test::UniqueTempDir(localRoot->name()));
    auto localBm =
        memory::bm::BufferManager::Create(*localRoot, std::move(config));
    auto store = makeStoreForSchema(
        schema,
        localRoot,
        localBm,
        /*rowBlockSize=*/65536,
        /*heapBlockSize=*/65536);
    return std::make_tuple(
        std::move(localRoot), std::move(localBm), std::move(store));
  };

  // Subcase 1 (Release + Debug): OOM during repartition while reader is live.
  {
    auto [localRoot, localBm, store] = makeLocalEnv(4ULL << 20);
    store->preparePartitions({0, 0});
    std::vector<int64_t> keys(200);
    std::iota(keys.begin(), keys.end(), 1);
    std::vector<std::string> vals(200, std::string(64, 'z'));
    store->appendBatch(
        0,
        makeRowVector({
            makeFlatVector<int64_t>(keys),
            makeFlatVector<std::string>(vals),
        }));
    auto roots = store->spillAll();
    auto [bridge, item] = publishAndTakeFirst(schema, roots, {0, 0});

    // Leave just enough room for nextWindow to load one 64 KiB chunk, but not
    // enough for 4 child partitions to allocate their blocks during
    // repartition.
    auto pressurePool = localRoot->addLeafChild("repart-pressure");
    const uint64_t leaveFree = 256ULL << 10;
    const uint64_t currentReserved =
        static_cast<uint64_t>(std::max<int64_t>(0, localRoot->reservedBytes()));
    const uint64_t fillBytes = (4ULL << 20) > currentReserved + leaveFree
        ? (4ULL << 20) - currentReserved - leaveFree
        : 0;
    void* pressureBuf =
        fillBytes > 0 ? pressurePool->allocate(fillBytes) : nullptr;

    CappedPool tightPool("repart-abort-table", 1024);
    BmRestorePolicy policy;
    policy.preferredOutputBatchBytes = 1024;
    policy.spillNumPartitionBits = 2;
    policy.supportSkew = true;
    BmRestoreBuild restore(
        schema,
        store,
        bridge,
        tightPool.leaf.get(),
        policy,
        item,
        {true, false, true});
    EXPECT_THROW(restore.run(), BoltRuntimeError);

    if (pressureBuf != nullptr) {
      pressurePool->free(pressureBuf, fillBytes);
    }
    EXPECT_FALSE(roots[0].consumed());
    // abortChildren must have cleared parent_ and reset roundState_ to kIdle.
    EXPECT_NO_THROW(store->preparePartitions({0, 1}));
    bridge->cancel();
    EXPECT_NO_THROW(store->consume(roots[0]));
  }

#ifndef NDEBUG
  // Subcase 2 (Debug): cancellation inside repartitionHash also aborts cleanly.
  {
    auto [localRoot, localBm, store] = makeLocalEnv(16ULL << 20);
    store->preparePartitions({0, 0});
    std::vector<int64_t> keys(200);
    std::iota(keys.begin(), keys.end(), 1);
    std::vector<std::string> vals(200, std::string(64, 'y'));
    store->appendBatch(
        0,
        makeRowVector({
            makeFlatVector<int64_t>(keys),
            makeFlatVector<std::string>(vals),
        }));
    auto roots = store->spillAll();
    auto [bridge, item] = publishAndTakeFirst(schema, roots, {0, 0});

    CappedPool tightPool("repart-cancel-table", 1024);
    BmRestorePolicy policy;
    policy.preferredOutputBatchBytes = 1024;
    policy.spillNumPartitionBits = 2;
    policy.supportSkew = true;
    BmRestoreBuild restore(
        schema,
        store,
        bridge,
        tightPool.leaf.get(),
        policy,
        item,
        {true, false, true});
    SCOPED_TESTVALUE_SET(
        "bytedance::bolt::exec::bm::BmRestoreBuild::repartitionHash",
        std::function<void(BmRestoreBuild*)>([&](BmRestoreBuild* r) {
          if (r == &restore) {
            r->cancel();
          }
        }));
    restore.run();
    EXPECT_EQ(0, restore.stats().repartitionCount);
    EXPECT_FALSE(roots[0].consumed());
    EXPECT_NO_THROW(store->preparePartitions({0, 1}));
    bridge->cancel();
    EXPECT_NO_THROW(store->consume(roots[0]));
  }
#endif
}

TEST_F(
    BmBuildStagesTest,
    PrepareRoundTableOomReleasesBulkReadPinsBeforeFallback) {
  auto type = ROW({"k1", "k2", "v"}, {DOUBLE(), BIGINT(), VARCHAR()});
  auto node = makeJoinNode(core::JoinType::kInner, type, type, {"k1", "k2"});
  auto schema = detail::makeBmHashBuildSchema(node);

  auto localRoot = memory::memoryManager()->addRootPool(
      "bm-prepare-oom-pin-release",
      8ULL << 20,
      memory::MemoryReclaimer::create());
  memory::bm::BufferManagerConfig config;
  config.poolName = localRoot->name();
  config.spillStoreConfig.fileAllocatorConfig =
      memory::bm::test::ValidConfigWithDirectory(
          memory::bm::test::UniqueTempDir(localRoot->name()));
  auto localBm =
      memory::bm::BufferManager::Create(*localRoot, std::move(config));
  auto store = makeStoreForSchema(
      schema,
      localRoot,
      localBm,
      /*rowBlockSize=*/4096,
      /*heapBlockSize=*/65536);

  store->preparePartitions({0, 0});
  constexpr int32_t kNumRows = 256;
  std::vector<double> k1(kNumRows);
  std::vector<int64_t> k2(kNumRows);
  std::vector<std::string> vals;
  std::vector<uint64_t> hashes(kNumRows);
  vals.reserve(kNumRows);
  for (int32_t i = 0; i < kNumRows; ++i) {
    k1[i] = static_cast<double>(i);
    k2[i] = i;
    vals.push_back(std::string(1024, 'a' + (i % 26)));
    hashes[i] = static_cast<uint64_t>(i) + 1;
  }
  store->appendBatch(
      0,
      makeRowVector({
          makeFlatVector<double>(k1),
          makeFlatVector<int64_t>(k2),
          makeFlatVector<std::string>(vals),
      }),
      {hashes.data(), hashes.size()});
  auto roots = store->spillAll();
  ASSERT_GT(roots[0].chunkInfos().size(), 1);
  ASSERT_EQ(0, localBm->stats().pinnedResidentBytes);

  auto [bridge, item] = publishAndTakeFirst(schema, roots, {0, 0});
  CappedPool tablePool("prepare-oom-table-pool", 16ULL << 20);
  BmRestorePolicy policy;
  policy.preferredOutputBatchBytes = 0;
  policy.outputReservationMultiple = 0;
  policy.maxSpillLevel = 0;
  policy.supportSkew = true;

  BmRestoreBuild restore(
      schema,
      store,
      bridge,
      tablePool.leaf.get(),
      policy,
      item,
      {true, false, true});

#ifndef NDEBUG
  auto pressurePool = localRoot->addLeafChild("pin-pressure");
  void* pressureBuf = nullptr;
  uint64_t pressureBytes = 0;
  bool injectedPressure = false;
  {
    SCOPED_TESTVALUE_SET(
        "bytedance::bolt::exec::bm::BmJoinStoreReader::created",
        std::function<void(BmJoinStoreReader*)>([&](BmJoinStoreReader*) {
          if (injectedPressure) {
            return;
          }
          injectedPressure = true;
          // Leave enough room to pin chunk 0 but not all chunks, forcing
          // loadMutableRows() to throw kMemCapExceeded with pins held.
          const uint64_t used = static_cast<uint64_t>(
              std::max<int64_t>(0, localRoot->reservedBytes()));
          const uint64_t leaveFree = 131072;
          if ((8ULL << 20) > used + leaveFree) {
            pressureBytes = (8ULL << 20) - used - leaveFree;
            pressureBuf = pressurePool->allocate(pressureBytes);
          }
        }));
    restore.run();
  }
  EXPECT_TRUE(injectedPressure);
  EXPECT_EQ(1, restore.stats().rangeSplitCount);
  EXPECT_EQ(0, localBm->stats().pinnedResidentBytes);
  if (pressureBuf != nullptr) {
    pressurePool->free(pressureBuf, pressureBytes);
  }
  bridge->cancel();
#else
  restore.run();
  auto pub = bridge->acquirePublication(nullptr);
  ASSERT_TRUE(pub.has_value() && pub->publication->hasHashTable());
  bridge->finishRound(std::move(pub->publication));
  EXPECT_EQ(0, localBm->stats().pinnedResidentBytes);
#endif
}

TEST_F(
    BmBuildStagesTest,
    RangeSplitPacksWholeChunksWithoutCrossingChunkBoundaries) {
  auto type = ROW({"k"}, {BIGINT()});
  auto node = makeJoinNode(core::JoinType::kInner, type, type, {"k"});
  auto schema = detail::makeBmHashBuildSchema(node);
  auto store = makeStoreForSchema(
      schema,
      root_,
      bufferManager_,
      /*rowBlockSize=*/1024,
      /*heapBlockSize=*/1024);
  store->preparePartitions({0, 0});
  std::vector<int64_t> keys(300);
  std::iota(keys.begin(), keys.end(), 1);
  store->appendBatch(0, makeRowVector({makeFlatVector<int64_t>(keys)}));
  auto roots = store->spillAll();
  ASSERT_GE(roots[0].chunkInfos().size(), 4);

  auto [bridge, item] = publishAndTakeFirst(schema, roots, {0, 0});
  CappedPool tightPool("chunk-aligned-split", 1024);
  BmRestorePolicy policy;
  policy.supportSkew = true;
  policy.maxSpillLevel = 0;
  BmRestoreBuild restore(
      schema,
      store,
      bridge,
      tightPool.leaf.get(),
      policy,
      item,
      {true, false, true});
  restore.run();
  EXPECT_EQ(1, restore.stats().rangeSplitCount);

  std::set<std::pair<SegmentId, RowNumber>> seenChunks;
  uint64_t totalRangeRows = 0;
  int rangeCount = 0;
  for (;;) {
    auto next = bridge->restoreInputOrFuture(nullptr);
    ASSERT_TRUE(next.has_value());
    if (next->noMore) {
      break;
    }
    EXPECT_EQ(BmJoinStore::DescriptorKind::kRange, next->item->rows.kind());
    totalRangeRows += next->item->rows.numRows();
    ++rangeCount;
    for (const auto& chunk : next->item->rows.chunkInfos()) {
      const auto key = std::make_pair(chunk.rows.segment, chunk.rows.begin);
      EXPECT_TRUE(seenChunks.insert(key).second)
          << "Chunk (" << chunk.rows.segment << ", " << chunk.rows.begin
          << ") was shared across sibling kRange descriptors";
    }
    BmRestoreBuild rangeRestore(
        schema,
        store,
        bridge,
        pool(),
        BmRestorePolicy{},
        *next->item,
        {true, false, true});
    rangeRestore.run();
    auto pub = bridge->acquirePublication(nullptr);
    ASSERT_TRUE(pub.has_value() && pub->publication->hasHashTable());
    bridge->finishRound(std::move(pub->publication));
  }
  EXPECT_EQ(2, rangeCount);
  EXPECT_EQ(300, totalRangeRows);
  EXPECT_EQ(roots[0].chunkInfos().size(), seenChunks.size());
}

TEST_F(
    BmBuildStagesTest,
    RangeRestoreSplitsReactivelyOnAdmissionFailureWhenBudgetIsZero) {
  constexpr uint64_t kRootCapacity = 72ULL << 20;
  auto localRoot = memory::memoryManager()->addRootPool(
      "bm-range-reactive-split",
      kRootCapacity,
      memory::MemoryReclaimer::create());
  memory::bm::BufferManagerConfig config;
  config.poolName = localRoot->name();
  config.spillStoreConfig.fileAllocatorConfig =
      memory::bm::test::ValidConfigWithDirectory(
          memory::bm::test::UniqueTempDir(localRoot->name()));
  config.spillStoreConfig.fileAllocatorConfig.file_size_limit_bytes =
      64 * 1024 * 1024;
  config.spillStoreConfig.fileAllocatorConfig.max_open_files_per_bucket = 4;
  auto localBm =
      memory::bm::BufferManager::Create(*localRoot, std::move(config));

  auto type = ROW({"k", "v"}, {BIGINT(), VARCHAR()});
  auto node = makeJoinNode(core::JoinType::kInner, type, type, {"k"});
  auto schema = detail::makeBmHashBuildSchema(node);
  auto store = makeStoreForSchema(
      schema,
      localRoot,
      localBm,
      /*rowBlockSize=*/8192,
      /*heapBlockSize=*/2ULL << 20);
  store->preparePartitions({0, 3});

  constexpr int32_t kNumRows = 4800;
  constexpr int32_t kBatchSize = 1200;
  for (int32_t base = 0; base < kNumRows; base += kBatchSize) {
    std::vector<int64_t> keys(kBatchSize, 42);
    std::vector<std::string> vals;
    vals.reserve(kBatchSize);
    for (int32_t i = 0; i < kBatchSize; ++i) {
      vals.push_back(std::string(8192, 'a' + ((base + i) % 26)));
    }
    store->appendBatch(
        0,
        makeRowVector({
            makeFlatVector<int64_t>(keys),
            makeFlatVector<std::string>(vals),
        }));
  }
  auto roots = store->spillAll();
  ASSERT_GE(roots[0].chunkInfos().size(), 12);
  const auto rootId = roots[0].id();
  const auto siblingStats = computeBmSiblingStats(roots);
  ASSERT_TRUE(siblingStats.has_value());
  EXPECT_EQ(0, siblingStats->medianRows);

  auto [bridge, item] =
      publishAndTakeFirst(schema, roots, {0, 3}, siblingStats);

  auto pressurePool = localRoot->addLeafChild("reactive-sibling-pressure");
  const uint64_t leaveFree = 20ULL << 20;
  const uint64_t used = static_cast<uint64_t>(std::max<int64_t>(
      0, std::max(localRoot->reservedBytes(), localRoot->currentBytes())));
  ASSERT_GT(kRootCapacity, used + leaveFree);
  const uint64_t fillBytes = kRootCapacity - used - leaveFree;
  void* pressureBuf = pressurePool->allocate(fillBytes);
  ASSERT_NE(nullptr, pressureBuf);
  auto pressureGuard =
      folly::makeGuard([&]() { pressurePool->free(pressureBuf, fillBytes); });

  auto tablePool = localRoot->addLeafChild("reactive-table-pool");
  BmRestorePolicy policy;
  policy.supportSkew = true;
  policy.preferredOutputBatchBytes = 0;
  policy.outputReservationMultiple = 0;

  BmRestoreBuild initialRestore(
      schema,
      store,
      bridge,
      tablePool.get(),
      policy,
      item,
      {true, false, true});
  initialRestore.run();
  EXPECT_EQ(0, initialRestore.stats().repartitionCount);
  EXPECT_EQ(1, initialRestore.stats().rangeSplitCount);

  uint64_t totalBuiltRows = 0;
  int rangesBuilt = 0;
  int reactiveSplits = 0;
  int lastRangesSeen = 0;
  std::set<std::pair<SegmentId, RowNumber>> seenChunks;
  for (;;) {
    auto next = bridge->restoreInputOrFuture(nullptr);
    ASSERT_TRUE(next.has_value());
    if (next->noMore) {
      break;
    }
    EXPECT_EQ(BmJoinStore::DescriptorKind::kRange, next->item->rows.kind());
    EXPECT_EQ(rootId, next->item->rows.parentId());
    BmRestoreBuild rangeRestore(
        schema,
        store,
        bridge,
        tablePool.get(),
        policy,
        *next->item,
        {true, false, true});
    rangeRestore.run();
    if (rangeRestore.stats().rangeSplitCount > 0) {
      reactiveSplits += static_cast<int>(rangeRestore.stats().rangeSplitCount);
      continue;
    }
    for (const auto& chunk : next->item->rows.chunkInfos()) {
      const auto key = std::make_pair(chunk.rows.segment, chunk.rows.begin);
      EXPECT_TRUE(seenChunks.insert(key).second)
          << "Chunk (" << chunk.rows.segment << ", " << chunk.rows.begin
          << ") was shared across sibling kRange descriptors";
    }
    if (next->item->rows.isLastRange()) {
      ++lastRangesSeen;
    }
    auto pub = bridge->acquirePublication(nullptr);
    ASSERT_TRUE(pub.has_value() && pub->publication->hasHashTable());
    totalBuiltRows += static_cast<uint64_t>(
        static_cast<const BmHashTable*>(pub->publication->table.get())
            ->numRows());
    bridge->finishRound(std::move(pub->publication));
    ++rangesBuilt;
  }
  EXPECT_GT(reactiveSplits, 0);
  EXPECT_GE(rangesBuilt, 4);
  EXPECT_EQ(1, lastRangesSeen);
  EXPECT_EQ(kNumRows, totalBuiltRows);
  EXPECT_TRUE(roots[0].consumed());
}

TEST_F(
    BmBuildStagesTest,
    SingleChunkRangeBulkReadFailureThrowsWithoutInfiniteSplit) {
  constexpr uint64_t kRootCapacity = 24ULL << 20;
  auto localRoot = memory::memoryManager()->addRootPool(
      "bm-single-chunk-range-fail",
      kRootCapacity,
      memory::MemoryReclaimer::create());
  memory::bm::BufferManagerConfig config;
  config.poolName = localRoot->name();
  config.spillStoreConfig.fileAllocatorConfig =
      memory::bm::test::ValidConfigWithDirectory(
          memory::bm::test::UniqueTempDir(localRoot->name()));
  config.spillStoreConfig.fileAllocatorConfig.file_size_limit_bytes =
      64 * 1024 * 1024;
  auto localBm =
      memory::bm::BufferManager::Create(*localRoot, std::move(config));

  auto type = ROW({"k", "v"}, {BIGINT(), VARCHAR()});
  auto node = makeJoinNode(core::JoinType::kInner, type, type, {"k"});
  auto schema = detail::makeBmHashBuildSchema(node);
  auto store = makeStoreForSchema(
      schema,
      localRoot,
      localBm,
      /*rowBlockSize=*/4ULL << 20,
      /*heapBlockSize=*/2ULL << 20);
  store->preparePartitions({0, 0});
  std::vector<int64_t> keys(10);
  std::iota(keys.begin(), keys.end(), 1);
  store->appendBatch(
      0,
      makeRowVector({
          makeFlatVector<int64_t>(keys),
          makeFlatVector<std::string>(
              std::vector<std::string>(10, std::string(1024, 'x'))),
      }));
  auto roots = store->spillAll();
  ASSERT_EQ(1, roots[0].chunkInfos().size());
  const auto seg = roots[0].segments()[0];
  auto draft = store->prepareRanges(roots[0], {{{seg, 0, 5}}, {{seg, 5, 5}}});
  auto ranges = draft.descriptors();
  store->commitRanges(std::move(draft));

  auto bridge = std::make_shared<BmHashJoinBridge>();
  bridge->start();
  bridge->publishRouteOnly(
      detail::makeBmPublicationMetadata(schema, {0, 0}, true),
      {true, false, true},
      {BmRestoreItem{ranges[0], 0, std::nullopt}});
  auto route = bridge->acquirePublication(nullptr);
  bridge->finishRound(std::move(route->publication));
  auto next = bridge->restoreInputOrFuture(nullptr);
  ASSERT_TRUE(next.has_value() && next->item.has_value());

  auto pressurePool = localRoot->addLeafChild("single-chunk-pressure");
  const uint64_t used = static_cast<uint64_t>(std::max<int64_t>(
      0, std::max(localRoot->reservedBytes(), localRoot->currentBytes())));
  // Leave enough room for tablePool's 8 MiB reservation quantum, but less than
  // the 6 MiB (4 MiB row + 2 MiB heap) single chunk so canBulkRead(1) fails.
  const uint64_t fillBytes = kRootCapacity - used - (9ULL << 20);
  void* pressureBuf = pressurePool->allocate(fillBytes);
  ASSERT_NE(nullptr, pressureBuf);
  auto pressureGuard =
      folly::makeGuard([&]() { pressurePool->free(pressureBuf, fillBytes); });

  auto tablePool = localRoot->addLeafChild("single-chunk-table-pool");
  BmRestorePolicy policy;
  policy.preferredOutputBatchBytes = 0;
  policy.outputReservationMultiple = 0;
  BmRestoreBuild restore(
      schema,
      store,
      bridge,
      tablePool.get(),
      policy,
      *next->item,
      {true, false, true});
  try {
    restore.run();
    FAIL() << "Expected kMemCapExceeded";
  } catch (const BoltRuntimeError& error) {
    EXPECT_EQ(error_code::kMemCapExceeded, error.errorCode());
  }
  EXPECT_EQ(0, restore.stats().rangeSplitCount);
  bridge->cancel();
}

TEST_F(BmBuildStagesTest, RepartitionDeduplicatesHotKeySemiAndAnti) {
  for (auto joinType :
       {core::JoinType::kLeftSemiFilter, core::JoinType::kAnti}) {
    SCOPED_TRACE(core::joinTypeName(joinType));
    // Single hot key repeated across >16 MiB of chunks so table reservation
    // (8 MiB quantum) succeeds while canBulkRead(1) fails (requests 24 MiB)
    // under 16 MiB free, deterministically forcing repartition(). Dedup
    // collapses every row into 1 row inside 1 child partition, which must count
    // as progress.
    constexpr uint64_t kRootCapacity = 48ULL << 20;
    auto localRoot = memory::memoryManager()->addRootPool(
        fmt::format("bm-repart-dedup-{}", static_cast<int>(joinType)),
        kRootCapacity,
        memory::MemoryReclaimer::create());
    memory::bm::BufferManagerConfig config;
    config.poolName = localRoot->name();
    config.spillStoreConfig.fileAllocatorConfig =
        memory::bm::test::ValidConfigWithDirectory(
            memory::bm::test::UniqueTempDir(localRoot->name()));
    config.spillStoreConfig.fileAllocatorConfig.file_size_limit_bytes =
        64 * 1024 * 1024;
    auto localBm =
        memory::bm::BufferManager::Create(*localRoot, std::move(config));

    auto type = ROW({"k"}, {VARCHAR()});
    auto node = makeJoinNode(joinType, type, type, {"k"});
    auto schema = detail::makeBmHashBuildSchema(node);
    ASSERT_TRUE(schema.dropDuplicates);
    auto store = makeStoreForSchema(
        schema,
        localRoot,
        localBm,
        /*rowBlockSize=*/64 * 1024,
        /*heapBlockSize=*/64 * 1024);
    store->preparePartitions({0, 0});

    constexpr int32_t kRowsPerBatch = 10000;
    constexpr int32_t kNumBatches = 14;
    const std::string hotKey(128, 'h');
    auto batch = makeRowVector({makeFlatVector<std::string>(
        std::vector<std::string>(kRowsPerBatch, hotKey))});
    const std::vector<uint64_t> hotHashes(kRowsPerBatch, 0x1234ULL);
    for (int32_t b = 0; b < kNumBatches; ++b) {
      store->appendBatch(0, batch, hotHashes);
    }
    auto roots = store->spillAll();
    ASSERT_EQ(1u, roots.size());
    ASSERT_EQ(kRowsPerBatch * kNumBatches, roots[0].numRows());

    auto bridge = std::make_shared<BmHashJoinBridge>();
    bridge->start();
    bridge->publishRouteOnly(
        detail::makeBmPublicationMetadata(schema, {0, 0}, true),
        {true, false, true},
        {BmRestoreItem{roots[0], 0, std::nullopt}});
    auto route = bridge->acquirePublication(nullptr);
    bridge->finishRound(std::move(route->publication));
    auto firstItem = bridge->restoreInputOrFuture(nullptr);
    ASSERT_TRUE(firstItem.has_value() && firstItem->item.has_value());

    uint64_t totalChunkBytes = 0;
    for (const auto& c : firstItem->item->rows.chunkInfos()) {
      totalChunkBytes += c.capacityBytes;
    }
    ASSERT_GT(totalChunkBytes, 16ULL << 20);

    auto tablePool = localRoot->addLeafChild("repart-dedup-table");
    BmRestorePolicy policy;
    policy.supportSkew = false;
    policy.spillStartPartitionBit = 48;
    policy.spillNumPartitionBits = 3;
    policy.maxSpillLevel = 4;
    policy.preferredOutputBatchBytes = 1ULL << 20;
    policy.outputReservationMultiple = 0;

    auto pressurePool = localRoot->addLeafChild("repart-dedup-pressure");
    const uint64_t used = static_cast<uint64_t>(std::max<int64_t>(
        0, std::max(localRoot->reservedBytes(), localRoot->currentBytes())));
    const uint64_t targetFree = 16ULL << 20;
    ASSERT_GT(totalChunkBytes, targetFree);
    ASSERT_GT(kRootCapacity, used + targetFree);
    const uint64_t fillBytes =
        (kRootCapacity - used - targetFree) & ~((8ULL << 20) - 1);
    void* buf = pressurePool->allocate(fillBytes);
    ASSERT_NE(nullptr, buf);
    auto guard =
        folly::makeGuard([&]() { pressurePool->free(buf, fillBytes); });

    BmRestoreBuild restore(
        schema,
        store,
        bridge,
        tablePool.get(),
        policy,
        *firstItem->item,
        {true, false, true});
    restore.run();
    EXPECT_EQ(1u, restore.stats().repartitionCount);
    auto childRoute = bridge->acquirePublication(nullptr);
    ASSERT_TRUE(childRoute.has_value());
    EXPECT_EQ(BmRoundKind::kRouteOnly, childRoute->publication->roundKind);
    bridge->finishRound(std::move(childRoute->publication));
    auto childItem = bridge->restoreInputOrFuture(nullptr);
    ASSERT_TRUE(childItem.has_value() && childItem->item.has_value());
    EXPECT_EQ(1u, childItem->item->rows.numRows());
    bridge->cancel();
  }
}

TEST_F(BmBuildStagesTest, RepartitionDedupAbandonsEarlyOnLowDuplication) {
  constexpr uint64_t kRootCapacity = 48ULL << 20;
  auto localRoot = memory::memoryManager()->addRootPool(
      "bm-repart-dedup-early-abandon",
      kRootCapacity,
      memory::MemoryReclaimer::create());
  memory::bm::BufferManagerConfig config;
  config.poolName = localRoot->name();
  config.spillStoreConfig.fileAllocatorConfig =
      memory::bm::test::ValidConfigWithDirectory(
          memory::bm::test::UniqueTempDir(localRoot->name()));
  config.spillStoreConfig.fileAllocatorConfig.file_size_limit_bytes =
      64 * 1024 * 1024;
  auto localBm =
      memory::bm::BufferManager::Create(*localRoot, std::move(config));

  auto type = ROW({"k"}, {VARCHAR()});
  auto node = makeJoinNode(core::JoinType::kLeftSemiFilter, type, type, {"k"});
  auto schema = detail::makeBmHashBuildSchema(node);
  ASSERT_TRUE(schema.dropDuplicates);
  auto store = makeStoreForSchema(
      schema,
      localRoot,
      localBm,
      /*rowBlockSize=*/64 * 1024,
      /*heapBlockSize=*/64 * 1024);
  store->preparePartitions({0, 0});

  constexpr int32_t kTotalRows = 10000;
  constexpr int32_t kEarlyDupStart = 1000;
  constexpr int32_t kEarlyDups = 46;
  constexpr int32_t kTailDups = 50;
  constexpr int32_t kTailDupStart = kTotalRows - kTailDups;
  const std::string pad(1600, 'k');
  std::vector<std::string> keys;
  keys.reserve(kTotalRows);
  std::vector<uint64_t> hashes;
  hashes.reserve(kTotalRows);
  for (int32_t i = 0; i < kTotalRows; ++i) {
    if (i >= kEarlyDupStart && i < kEarlyDupStart + kEarlyDups) {
      keys.push_back(fmt::format("uk_{:06d}_{}", i - kEarlyDupStart, pad));
    } else if (i >= kTailDupStart) {
      keys.push_back(fmt::format("uk_{:06d}_{}", i - kTailDupStart, pad));
    } else {
      keys.push_back(fmt::format("uk_{:06d}_{}", i, pad));
    }
    hashes.push_back(std::hash<std::string>{}(keys.back()));
  }
  store->appendBatch(
      0, makeRowVector({makeFlatVector<std::string>(keys)}), hashes);
  auto roots = store->spillAll();
  ASSERT_EQ(1u, roots.size());
  ASSERT_EQ(kTotalRows, roots[0].numRows());

  auto bridge = std::make_shared<BmHashJoinBridge>();
  bridge->start();
  bridge->publishRouteOnly(
      detail::makeBmPublicationMetadata(schema, {0, 0}, true),
      {true, false, true},
      {BmRestoreItem{roots[0], 0, std::nullopt}});
  auto route = bridge->acquirePublication(nullptr);
  bridge->finishRound(std::move(route->publication));
  auto firstItem = bridge->restoreInputOrFuture(nullptr);
  ASSERT_TRUE(firstItem.has_value() && firstItem->item.has_value());

  uint64_t totalChunkBytes = 0;
  for (const auto& c : firstItem->item->rows.chunkInfos()) {
    totalChunkBytes += c.capacityBytes;
  }
  ASSERT_GT(totalChunkBytes, 16ULL << 20);

  // Separate tablePool from localRoot so canBulkRead(1) (>16 MiB) fails under
  // localRoot's 12 MiB free cap and forces repartition(), while dedup_ has
  // ample headroom on tablePool to reach shouldAbandonEarly() cleanly.
  CappedPool tablePool("repart-early-abandon-table", 32ULL << 20);
  BmRestorePolicy policy;
  policy.supportSkew = false;
  policy.spillStartPartitionBit = 48;
  policy.spillNumPartitionBits = 2;
  policy.maxSpillLevel = 4;
  policy.preferredOutputBatchBytes = 1ULL << 20;
  policy.outputReservationMultiple = 0;
  policy.abandonBuildNoDupHashMinRows = 4000;
  policy.abandonBuildNoDupHashMinPct = 80;

  auto pressurePool = localRoot->addLeafChild("repart-early-abandon-pressure");
  const uint64_t used = static_cast<uint64_t>(std::max<int64_t>(
      0, std::max(localRoot->reservedBytes(), localRoot->currentBytes())));
  const uint64_t targetFree = 12ULL << 20;
  ASSERT_GT(kRootCapacity, used + targetFree);
  const uint64_t fillBytes =
      (kRootCapacity - used - targetFree) & ~((1ULL << 20) - 1);
  void* buf = pressurePool->allocate(fillBytes);
  ASSERT_NE(nullptr, buf);
  auto guard = folly::makeGuard([&]() { pressurePool->free(buf, fillBytes); });

  BmRestoreBuild restore(
      schema,
      store,
      bridge,
      tablePool.leaf.get(),
      policy,
      *firstItem->item,
      {true, false, true});
  restore.run();
  EXPECT_EQ(1u, restore.stats().repartitionCount);
  EXPECT_EQ(1u, restore.stats().dedupEarlyAbandonCount);

  auto childRoute = bridge->acquirePublication(nullptr);
  ASSERT_TRUE(childRoute.has_value());
  EXPECT_EQ(BmRoundKind::kRouteOnly, childRoute->publication->roundKind);
  EXPECT_GE(childRoute->publication->pending.size(), 2u);
  uint64_t totalChildRows = 0;
  for (const auto& child : childRoute->publication->pending) {
    totalChildRows += child.numRows();
  }
  // Early duplicates (rows 1000..1045) are dropped before shouldAbandonEarly
  // fires after row 4000 (>= 80% unique), so tail duplicates (rows 9950..9999)
  // pass through un-dropped.
  EXPECT_EQ(static_cast<uint64_t>(kTotalRows - kEarlyDups), totalChildRows);
  bridge->finishRound(std::move(childRoute->publication));
  bridge->cancel();
}

TEST_F(
    BmBuildStagesTest,
    FiftyPercentSingleKeySkewDirectRangeSplitsAtDepthZero) {
  auto type = ROW({"k"}, {BIGINT()});
  auto node = makeJoinNode(core::JoinType::kInner, type, type, {"k"});
  auto schema = detail::makeBmHashBuildSchema(node);
  auto store = makeStoreForSchema(schema, root_, bufferManager_);
  store->preparePartitions({0, 3});

  // Bucket 0: 800 hot rows + 100 normal rows = 900 rows (9.0x lower median).
  std::vector<int64_t> hotBucket(800, 42);
  for (int64_t i = 0; i < 100; ++i) {
    hotBucket.push_back(1000 + i);
  }
  store->appendBatch(0, makeRowVector({makeFlatVector<int64_t>(hotBucket)}));
  for (PartitionId p = 1; p < 8; ++p) {
    std::vector<int64_t> keys(100);
    std::iota(keys.begin(), keys.end(), static_cast<int64_t>(p) * 1000 + 1);
    store->appendBatch(p, makeRowVector({makeFlatVector<int64_t>(keys)}));
  }

  auto roots = store->spillAll();
  const auto siblingStats = computeBmSiblingStats(roots);
  ASSERT_TRUE(siblingStats.has_value());
  EXPECT_EQ(100, siblingStats->medianRows);
  auto [bridge, item] =
      publishAndTakeFirst(schema, roots, {0, 3}, siblingStats);

  CappedPool tightPool("fifty-pct-skew", 1024);
  BmRestorePolicy policy;
  policy.supportSkew = true;
  policy.spillNumPartitionBits = 3;
  BmRestoreBuild restore(
      schema,
      store,
      bridge,
      tightPool.leaf.get(),
      policy,
      item,
      {true, false, true});
  restore.run();
  EXPECT_EQ(0, restore.stats().repartitionCount);
  EXPECT_EQ(1, restore.stats().rangeSplitCount);
  bridge->cancel();
  for (size_t i = 1; i < roots.size(); ++i) {
    if (roots[i].numRows() > 0 && !roots[i].consumed()) {
      store->consume(roots[i]);
    }
  }
}

TEST_F(
    BmBuildStagesTest,
    ReplaceWithRangesBisectsUnevenChunksIntoExactlyTwoRanges) {
  auto type = ROW({"k"}, {BIGINT()});
  auto node = makeJoinNode(core::JoinType::kInner, type, type, {"k"});
  auto schema = detail::makeBmHashBuildSchema(node);
  auto store = makeStoreForSchema(
      schema,
      root_,
      bufferManager_,
      /*rowBlockSize=*/1024,
      /*heapBlockSize=*/1024);
  store->preparePartitions({0, 0});

  // Determine exact rows per chunk, then append 7 full chunks + 1 partial tail
  // chunk (8 chunks total). Previously buildRangeDirectory() greedily packed
  // these into 3+3+2 = 3 ranges when referenceBudgetBytes == 0.
  const auto rowSize = store->sharedContainer()->rowSize();
  ASSERT_GT(rowSize, 0u);
  const auto rowsPerChunk = std::max<uint32_t>(1, 1024 / rowSize);
  const uint32_t tailRows = std::max<uint32_t>(1, rowsPerChunk / 2);
  const uint32_t totalRows = rowsPerChunk * 7 + tailRows;
  std::vector<int64_t> keys(totalRows);
  std::iota(keys.begin(), keys.end(), 1);
  store->appendBatch(0, makeRowVector({makeFlatVector<int64_t>(keys)}));
  auto roots = store->spillAll();
  const auto& chunks = roots[0].chunkInfos();
  ASSERT_EQ(8u, chunks.size());
  ASSERT_LT(chunks[7].rows.count, chunks[0].rows.count);

  auto [bridge, item] = publishAndTakeFirst(schema, roots, {0, 0});
  CappedPool tightPool("uneven-8-chunks-bisect", 1024);
  BmRestorePolicy policy;
  policy.supportSkew = true;
  policy.maxSpillLevel = 0;
  BmRestoreBuild restore(
      schema,
      store,
      bridge,
      tightPool.leaf.get(),
      policy,
      item,
      {true, false, true});
  restore.run();
  EXPECT_EQ(1, restore.stats().rangeSplitCount);

  std::set<std::pair<SegmentId, RowNumber>> seenChunks;
  uint64_t totalRangeRows = 0;
  int rangeCount = 0;
  std::vector<bool> lastFlags;
  for (;;) {
    auto next = bridge->restoreInputOrFuture(nullptr);
    ASSERT_TRUE(next.has_value());
    if (next->noMore) {
      break;
    }
    EXPECT_EQ(BmJoinStore::DescriptorKind::kRange, next->item->rows.kind());
    totalRangeRows += next->item->rows.numRows();
    lastFlags.push_back(next->item->rows.isLastRange());
    ++rangeCount;
    for (const auto& chunk : next->item->rows.chunkInfos()) {
      const auto key = std::make_pair(chunk.rows.segment, chunk.rows.begin);
      EXPECT_TRUE(seenChunks.insert(key).second)
          << "Chunk (" << chunk.rows.segment << ", " << chunk.rows.begin
          << ") was shared across sibling kRange descriptors";
    }
    BmRestoreBuild rangeRestore(
        schema,
        store,
        bridge,
        pool(),
        BmRestorePolicy{},
        *next->item,
        {true, false, true});
    rangeRestore.run();
    auto pub = bridge->acquirePublication(nullptr);
    ASSERT_TRUE(pub.has_value() && pub->publication->hasHashTable());
    bridge->finishRound(std::move(pub->publication));
  }
  EXPECT_EQ(2, rangeCount);
  EXPECT_EQ(8u, seenChunks.size());
  EXPECT_EQ(totalRows, totalRangeRows);
  ASSERT_EQ(2u, lastFlags.size());
  EXPECT_FALSE(lastFlags[0]);
  EXPECT_TRUE(lastFlags[1]);
  EXPECT_TRUE(roots[0].consumed());
}

} // namespace
} // namespace bytedance::bolt::exec::bm
