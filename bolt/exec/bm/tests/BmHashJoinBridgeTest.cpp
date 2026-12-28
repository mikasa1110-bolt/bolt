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

#include "bolt/exec/bm/BmHashJoinBridge.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "bolt/common/base/tests/GTestUtils.h"
#include "bolt/exec/bm/BmHashTable.h"
#include "bolt/exec/bm/BmJoinStore.h"
#include "bolt/exec/bm/tests/BmRowContainerTestBase.h"

namespace bytedance::bolt::exec::bm {
namespace {

class RecordingBacking final : public PublicationBacking {
 public:
  RecordingBacking(std::vector<std::string>& events, std::string tag = "")
      : events_(events), tag_(std::move(tag)) {}

  ~RecordingBacking() override {
    events_.push_back(tag_ + "backing_destroyed");
  }

  void releaseReadResources() noexcept override {
    events_.push_back(tag_ + "read_resources_released");
  }

 private:
  std::vector<std::string>& events_;
  std::string tag_;
};

class BmHashJoinBridgeTest : public BmRowContainerTest {
 protected:
  std::shared_ptr<BmJoinStore> makeStore() {
    return BmJoinStore::create(
        {BIGINT()},
        {false},
        1,
        root_,
        bufferManager_,
        1024,
        1024,
        /*hasNextRowPointer=*/true,
        /*hasProbedFlag=*/false,
        /*hasCachedHash=*/false);
  }

  std::vector<BmStoredRows> spillPartitions(
      const std::shared_ptr<BmJoinStore>& store,
      const std::vector<std::vector<int64_t>>& valuesByPartition,
      uint8_t numBits = 1) {
    store->preparePartitions({0, numBits});
    for (PartitionId p = 0; p < valuesByPartition.size(); ++p) {
      if (!valuesByPartition[p].empty()) {
        store->appendBatch(
            p, makeRowVector({makeFlatVector<int64_t>(valuesByPartition[p])}));
      }
    }
    return store->spillAll();
  }

  BmPublicationMetadata makeMetadata(HashBitRange bits = {0, 0}) {
    return BmPublicationMetadata{
        .tableType = ROW({"k"}, {BIGINT()}),
        .sourceKeyChannels = {0},
        .partitionBits = bits,
        .hasAnyBuildRows = true,
    };
  }

  std::shared_ptr<BaseHashTable> makeEmptyTable(
      const std::shared_ptr<BmJoinStore>& store) {
    std::vector<std::unique_ptr<VectorHasher>> hashers;
    hashers.push_back(std::make_unique<VectorHasher>(BIGINT(), 0));
    return createHashTableForJoinRows<true>(
        std::move(hashers),
        {},
        /*allowDuplicates=*/true,
        /*hasProbedFlag=*/false,
        BaseHashTable::HashMode::kHash,
        0,
        pool(),
        BmJoinBuildRows{store->sharedContainer(), {}});
  }
};

TEST_F(BmHashJoinBridgeTest, ResidentPublishEnforcesReleaseOrder) {
  auto store = makeStore();
  auto bridge = std::make_shared<BmHashJoinBridge>();
  bridge->start();
  EXPECT_EQ(BmHashJoinBridge::State::kIdle, bridge->state());

  ContinueFuture probeWait = ContinueFuture::makeEmpty();
  EXPECT_FALSE(bridge->acquirePublication(&probeWait).has_value());
  ASSERT_TRUE(probeWait.valid());
  EXPECT_FALSE(probeWait.isReady());

  std::vector<std::string> events;
  auto ownedTable = makeEmptyTable(store);
  auto* rawTable = ownedTable.get();
  std::shared_ptr<BaseHashTable> table(
      rawTable,
      [owned = std::move(ownedTable), &events](BaseHashTable*) mutable {
        owned.reset();
        events.push_back("table_destroyed");
      });

  bridge->publishResident(
      makeMetadata(),
      {true, false, true},
      std::move(table),
      std::make_unique<RecordingBacking>(events));
  EXPECT_TRUE(probeWait.isReady());
  EXPECT_EQ(BmHashJoinBridge::State::kPublished, bridge->state());

  auto acquired = bridge->acquirePublication(nullptr);
  ASSERT_TRUE(acquired.has_value());
  EXPECT_FALSE(acquired->finished);
  ASSERT_NE(nullptr, acquired->publication);
  EXPECT_TRUE(acquired->publication->hasHashTable());

  bridge->finishRound(std::move(acquired->publication));
  EXPECT_EQ(BmHashJoinBridge::State::kFinished, bridge->state());
  EXPECT_EQ(
      (std::vector<std::string>{
          "table_destroyed", "read_resources_released", "backing_destroyed"}),
      events);

  auto after = bridge->acquirePublication(nullptr);
  ASSERT_TRUE(after.has_value());
  EXPECT_TRUE(after->finished);
  EXPECT_EQ(nullptr, after->publication);
}

TEST_F(BmHashJoinBridgeTest, FinishRoundRejectsDanglingTableReference) {
  auto store = makeStore();
  auto bridge = std::make_shared<BmHashJoinBridge>();
  bridge->start();
  std::vector<std::string> events;
  auto table = makeEmptyTable(store);
  auto leakedTableRef = table;

  bridge->publishResident(
      makeMetadata(),
      {true, false, true},
      std::move(table),
      std::make_unique<RecordingBacking>(events));
  auto acquired = bridge->acquirePublication(nullptr);
  ASSERT_TRUE(acquired.has_value());
  EXPECT_THROW(
      bridge->finishRound(std::move(acquired->publication)), BoltRuntimeError);
  leakedTableRef.reset();
  bridge->cancel();
}

TEST_F(BmHashJoinBridgeTest, EarlyTerminationTransitionsToFinished) {
  auto bridge = std::make_shared<BmHashJoinBridge>();
  bridge->start();
  bridge->publishEarlyTermination(makeMetadata(), {true, true, true});
  EXPECT_EQ(BmHashJoinBridge::State::kPublished, bridge->state());

  auto acquired = bridge->acquirePublication(nullptr);
  ASSERT_TRUE(acquired.has_value());
  ASSERT_NE(nullptr, acquired->publication);
  EXPECT_FALSE(acquired->publication->hasHashTable());
  EXPECT_TRUE(acquired->publication->buildSummary.hasNullKeys);
  EXPECT_TRUE(acquired->publication->buildSummary.inputComplete);

  bridge->finishRound(std::move(acquired->publication));
  EXPECT_EQ(BmHashJoinBridge::State::kFinished, bridge->state());
}

TEST_F(BmHashJoinBridgeTest, RouteOnlyAndRestoreLoopConsumeAfterReadRelease) {
  auto store = makeStore();
  auto partitions = spillPartitions(store, {{1, 2}, {3, 4}}, /*numBits=*/1);
  ASSERT_EQ(2, partitions.size());

  auto bridge = std::make_shared<BmHashJoinBridge>();
  bridge->start();
  bridge->publishRouteOnly(
      makeMetadata({0, 1}),
      {true, false, true},
      {BmRestoreItem{partitions[0], 0, std::nullopt},
       BmRestoreItem{partitions[1], 0, std::nullopt}});
  EXPECT_EQ(BmHashJoinBridge::State::kPublished, bridge->state());

  ContinueFuture buildWait = ContinueFuture::makeEmpty();
  EXPECT_FALSE(bridge->restoreInputOrFuture(&buildWait).has_value());
  ASSERT_TRUE(buildWait.valid());
  EXPECT_FALSE(buildWait.isReady());

  auto route = bridge->acquirePublication(nullptr);
  ASSERT_TRUE(route.has_value());
  EXPECT_EQ(BmRoundKind::kRouteOnly, route->publication->roundKind);
  EXPECT_EQ(2, route->publication->pending.size());
  bridge->finishRound(std::move(route->publication));
  EXPECT_TRUE(buildWait.isReady());
  EXPECT_EQ(BmHashJoinBridge::State::kRestoring, bridge->state());

  for (size_t i = 0; i < 2; ++i) {
    auto restore = bridge->restoreInputOrFuture(nullptr);
    ASSERT_TRUE(restore.has_value());
    EXPECT_FALSE(restore->noMore);
    ASSERT_TRUE(restore->item.has_value());
    EXPECT_TRUE(restore->item->rows.sameIdentity(partitions[i]));

    // Mismatched expectedParent must be rejected by sameIdentity().
    EXPECT_THROW(
        bridge->publishProbeTable(
            partitions[1 - i],
            makeMetadata({0, 1}),
            {true, false, true},
            makeEmptyTable(store),
            nullptr),
        BoltRuntimeError);

    std::vector<std::string> events;
    bridge->publishProbeTable(
        restore->item->rows,
        makeMetadata({0, 1}),
        {true, false, true},
        makeEmptyTable(store),
        std::make_unique<RecordingBacking>(events));

    auto probe = bridge->acquirePublication(nullptr);
    ASSERT_TRUE(probe.has_value());
    EXPECT_FALSE(partitions[i].consumed());
    bridge->finishRound(std::move(probe->publication));
    EXPECT_TRUE(partitions[i].consumed());
    ASSERT_GE(events.size(), 2);
    EXPECT_EQ("read_resources_released", events[0]);
    EXPECT_EQ("backing_destroyed", events[1]);
  }

  auto done = bridge->restoreInputOrFuture(nullptr);
  ASSERT_TRUE(done.has_value());
  EXPECT_TRUE(done->noMore);
  EXPECT_FALSE(done->item.has_value());
  EXPECT_EQ(BmHashJoinBridge::State::kFinished, bridge->state());
}

TEST_F(BmHashJoinBridgeTest, ConsumeThrowCancelsBridgeAndWakesWaitingBuild) {
  auto store = makeStore();
  auto partitions = spillPartitions(store, {{10}}, /*numBits=*/0);
  auto bridge = std::make_shared<BmHashJoinBridge>();
  bridge->start();

  bridge->publishRouteOnly(
      makeMetadata({0, 0}),
      {true, false, true},
      {BmRestoreItem{partitions[0], 0, std::nullopt}});
  auto route = bridge->acquirePublication(nullptr);
  bridge->finishRound(std::move(route->publication));

  auto restore = bridge->restoreInputOrFuture(nullptr);
  ASSERT_TRUE(restore.has_value() && restore->item.has_value());
  std::vector<std::string> events;
  bridge->publishProbeTable(
      restore->item->rows,
      makeMetadata({0, 0}),
      {true, false, true},
      makeEmptyTable(store),
      std::make_unique<RecordingBacking>(events));

  auto leaseHolder = partitions[0].openScan();
  ContinueFuture buildWait = ContinueFuture::makeEmpty();
  EXPECT_FALSE(bridge->restoreInputOrFuture(&buildWait).has_value());
  ASSERT_TRUE(buildWait.valid());

  auto probe = bridge->acquirePublication(nullptr);
  EXPECT_THROW(
      bridge->finishRound(std::move(probe->publication)), BoltRuntimeError);
  EXPECT_EQ(BmHashJoinBridge::State::kCancelled, bridge->state());
  EXPECT_TRUE(buildWait.isReady());
  EXPECT_FALSE(partitions[0].consumed());
  leaseHolder.reset();
  store->consume(partitions[0]);
}

TEST_F(BmHashJoinBridgeTest, CancelInEveryStateWakesWaitersWithoutConsuming) {
  // kIdle
  {
    auto bridge = std::make_shared<BmHashJoinBridge>();
    ContinueFuture probeWait = ContinueFuture::makeEmpty();
    ContinueFuture buildWait = ContinueFuture::makeEmpty();
    EXPECT_FALSE(bridge->acquirePublication(&probeWait).has_value());
    EXPECT_FALSE(bridge->restoreInputOrFuture(&buildWait).has_value());
    bridge->cancel();
    EXPECT_EQ(BmHashJoinBridge::State::kCancelled, bridge->state());
    EXPECT_TRUE(probeWait.isReady());
    EXPECT_TRUE(buildWait.isReady());
  }

  // kPublished
  {
    auto store = makeStore();
    auto partitions = spillPartitions(store, {{1}, {2}}, /*numBits=*/1);
    auto bridge = std::make_shared<BmHashJoinBridge>();
    bridge->publishRouteOnly(
        makeMetadata({0, 1}),
        {true, false, true},
        {BmRestoreItem{partitions[0], 0, std::nullopt},
         BmRestoreItem{partitions[1], 0, std::nullopt}});
    ContinueFuture buildWait = ContinueFuture::makeEmpty();
    EXPECT_FALSE(bridge->restoreInputOrFuture(&buildWait).has_value());
    bridge->cancel();
    EXPECT_TRUE(buildWait.isReady());
    EXPECT_FALSE(partitions[0].consumed());
    EXPECT_FALSE(partitions[1].consumed());
    store->consume(partitions[0]);
    store->consume(partitions[1]);
  }

  // kRestoring
  {
    auto store = makeStore();
    auto partitions = spillPartitions(store, {{1}, {2}}, /*numBits=*/1);
    auto bridge = std::make_shared<BmHashJoinBridge>();
    bridge->publishRouteOnly(
        makeMetadata({0, 1}),
        {true, false, true},
        {BmRestoreItem{partitions[0], 0, std::nullopt},
         BmRestoreItem{partitions[1], 0, std::nullopt}});
    auto route = bridge->acquirePublication(nullptr);
    bridge->finishRound(std::move(route->publication));
    auto restore = bridge->restoreInputOrFuture(nullptr);
    ASSERT_TRUE(restore.has_value() && restore->item.has_value());

    ContinueFuture probeWait = ContinueFuture::makeEmpty();
    EXPECT_FALSE(bridge->acquirePublication(&probeWait).has_value());
    bridge->cancel();
    EXPECT_TRUE(probeWait.isReady());
    EXPECT_FALSE(partitions[0].consumed());
    EXPECT_FALSE(partitions[1].consumed());
    store->consume(partitions[0]);
    store->consume(partitions[1]);
  }
}

TEST_F(BmHashJoinBridgeTest, CommitRepartitionRouteRollbackAndDfsOrder) {
  auto store = makeStore();
  auto roots = spillPartitions(store, {{1, 2}, {3}}, /*numBits=*/1);
  auto bridge = std::make_shared<BmHashJoinBridge>();
  bridge->publishRouteOnly(
      makeMetadata({0, 1}),
      {true, false, true},
      {BmRestoreItem{roots[0], 0, std::nullopt},
       BmRestoreItem{roots[1], 0, std::nullopt}});
  auto route = bridge->acquirePublication(nullptr);
  bridge->finishRound(std::move(route->publication));

  auto restore = bridge->restoreInputOrFuture(nullptr);
  ASSERT_TRUE(restore.has_value() && restore->item.has_value());

  store->preparePartitions({1, 1}, &roots[0]);
  store->appendBatch(0, makeRowVector({makeFlatVector<int64_t>({1})}));
  store->appendBatch(1, makeRowVector({makeFlatVector<int64_t>({2})}));
  auto children = store->spillAll();
  std::vector<BmRestoreItem> childItems{
      BmRestoreItem{children[0], 1, std::nullopt},
      BmRestoreItem{children[1], 1, std::nullopt},
  };

  EXPECT_THROW(
      bridge->commitRepartitionRoute(
          restore->item->rows,
          makeMetadata({1, 2}),
          {true, false, true},
          childItems,
          [] { throw std::runtime_error("injected commit failure"); }),
      std::runtime_error);
  EXPECT_EQ(BmHashJoinBridge::State::kRestoring, bridge->state());

  ASSERT_TRUE(bridge->commitRepartitionRoute(
      restore->item->rows,
      makeMetadata({1, 2}),
      {true, false, true},
      std::move(childItems),
      [&] { store->commitChildren(roots[0]); }));
  EXPECT_EQ(BmHashJoinBridge::State::kPublished, bridge->state());
  EXPECT_TRUE(roots[0].consumed());

  auto childRoute = bridge->acquirePublication(nullptr);
  ASSERT_TRUE(childRoute.has_value());
  EXPECT_EQ(2, childRoute->publication->pending.size());
  bridge->finishRound(std::move(childRoute->publication));

  for (const auto& expected : {children[0], children[1], roots[1]}) {
    auto next = bridge->restoreInputOrFuture(nullptr);
    ASSERT_TRUE(next.has_value() && next->item.has_value());
    EXPECT_TRUE(next->item->rows.sameIdentity(expected));
    bridge->publishProbeTable(
        next->item->rows,
        makeMetadata({1, 2}),
        {true, false, true},
        makeEmptyTable(store),
        nullptr);
    auto probe = bridge->acquirePublication(nullptr);
    bridge->finishRound(std::move(probe->publication));
  }
  EXPECT_EQ(BmHashJoinBridge::State::kFinished, bridge->state());
}

TEST_F(BmHashJoinBridgeTest, CommitRangesRollbackSpliceAndNonRootPartition) {
  auto store = makeStore();
  auto roots = spillPartitions(store, {{1, 2, 3, 4}}, /*numBits=*/0);
  auto bridge = std::make_shared<BmHashJoinBridge>();
  bridge->publishRouteOnly(
      makeMetadata({0, 0}),
      {true, false, true},
      {BmRestoreItem{roots[0], 0, std::nullopt}});
  auto route = bridge->acquirePublication(nullptr);
  bridge->finishRound(std::move(route->publication));

  auto rootRestore = bridge->restoreInputOrFuture(nullptr);
  ASSERT_TRUE(rootRestore.has_value() && rootRestore->item.has_value());

  // Repartition into depth-1 child partition and split that non-root child.
  store->preparePartitions({0, 1}, &roots[0]);
  store->appendBatch(0, makeRowVector({makeFlatVector<int64_t>({1, 2, 3, 4})}));
  auto children = store->spillAll();
  ASSERT_TRUE(bridge->commitRepartitionRoute(
      rootRestore->item->rows,
      makeMetadata({0, 1}),
      {true, false, true},
      {BmRestoreItem{children[0], 1, std::nullopt}},
      [&] { store->commitChildren(roots[0]); }));
  auto childRoute = bridge->acquirePublication(nullptr);
  bridge->finishRound(std::move(childRoute->publication));

  auto childRestore = bridge->restoreInputOrFuture(nullptr);
  ASSERT_TRUE(childRestore.has_value() && childRestore->item.has_value());
  EXPECT_EQ(1, childRestore->item->depth);

  const auto seg = children[0].segments()[0];
  auto draft =
      store->prepareRanges(children[0], {{{seg, 0, 2}}, {{seg, 2, 2}}});
  auto ranges = draft.descriptors();
  std::vector<BmRestoreItem> rangeItems{
      BmRestoreItem{ranges[0], 1, std::nullopt},
      BmRestoreItem{ranges[1], 1, std::nullopt},
  };

  EXPECT_THROW(
      bridge->commitRanges(
          childRestore->item->rows,
          rangeItems,
          [] { throw std::runtime_error("range failure"); }),
      std::runtime_error);
  EXPECT_EQ(BmHashJoinBridge::State::kRestoring, bridge->state());

  ASSERT_TRUE(bridge->commitRanges(
      childRestore->item->rows, std::move(rangeItems), [&] {
        store->commitRanges(std::move(draft));
      }));
  for (const auto& expected : ranges) {
    auto next = bridge->restoreInputOrFuture(nullptr);
    ASSERT_TRUE(next.has_value() && next->item.has_value());
    EXPECT_TRUE(next->item->rows.sameIdentity(expected));
    EXPECT_EQ(BmJoinStore::DescriptorKind::kRange, next->item->rows.kind());
    EXPECT_EQ(1, next->item->depth);
    bridge->publishProbeTable(
        next->item->rows,
        makeMetadata({0, 1}),
        {true, false, true},
        makeEmptyTable(store),
        nullptr);
    auto probe = bridge->acquirePublication(nullptr);
    bridge->finishRound(std::move(probe->publication));
  }
  EXPECT_TRUE(children[0].consumed());
  EXPECT_EQ(BmHashJoinBridge::State::kFinished, bridge->state());

  // Cancelled bridge skips commitStorage and returns false.
  auto cancelledStore = makeStore();
  auto cancelledRoots = spillPartitions(cancelledStore, {{5}}, /*numBits=*/0);
  auto cancelledBridge = std::make_shared<BmHashJoinBridge>();
  cancelledBridge->publishRouteOnly(
      makeMetadata({0, 0}),
      {true, false, true},
      {BmRestoreItem{cancelledRoots[0], 0, std::nullopt}});
  auto cancelledRoute = cancelledBridge->acquirePublication(nullptr);
  cancelledBridge->finishRound(std::move(cancelledRoute->publication));
  auto cancelledRestore = cancelledBridge->restoreInputOrFuture(nullptr);
  cancelledBridge->cancel();
  bool invoked = false;
  EXPECT_FALSE(cancelledBridge->commitRanges(
      cancelledRestore->item->rows,
      {BmRestoreItem{cancelledRoots[0], 0, std::nullopt}},
      [&] { invoked = true; }));
  EXPECT_FALSE(invoked);
  cancelledStore->consume(cancelledRoots[0]);
}

TEST_F(BmHashJoinBridgeTest, ComputeBmSiblingStatsLowerMedianAcrossAllBuckets) {
  EXPECT_FALSE(computeBmSiblingStats({}).has_value());

  // 1) 8 buckets, only 1 non-empty (7 empty = 0) -> lower median is 0.
  {
    auto store = makeStore();
    auto parts = spillPartitions(
        store, {{1, 2, 3, 4}, {}, {}, {}, {}, {}, {}, {}}, /*numBits=*/3);
    const auto stats = computeBmSiblingStats(parts);
    ASSERT_TRUE(stats.has_value());
    EXPECT_EQ(4, stats->totalRows);
    EXPECT_EQ(0, stats->medianRows);
    EXPECT_EQ(0, stats->medianLogicalBytes);
    for (auto& part : parts) {
      store->consume(part);
    }
  }

  // 2) 8 buckets, 7 buckets of 200 rows + 1 bucket of 1 row -> index 3 is 200.
  {
    auto store = makeStore();
    std::vector<std::vector<int64_t>> data(8);
    for (int p = 0; p < 7; ++p) {
      data[p].assign(200, p);
    }
    data[7] = {999};
    auto parts = spillPartitions(store, data, /*numBits=*/3);
    const auto stats = computeBmSiblingStats(parts);
    ASSERT_TRUE(stats.has_value());
    EXPECT_EQ(1401, stats->totalRows);
    EXPECT_EQ(200, stats->medianRows);
    EXPECT_EQ(parts[0].logicalBytes(), stats->medianLogicalBytes);
    for (auto& part : parts) {
      store->consume(part);
    }
  }

  // 3) 8 buckets, 2 hotspot buckets of 100 rows + 6 buckets of 2 rows ->
  //    index 3 is 2.
  {
    auto store = makeStore();
    std::vector<std::vector<int64_t>> data(8);
    data[0].assign(100, 1);
    data[1].assign(100, 2);
    for (int p = 2; p < 8; ++p) {
      data[p].assign(2, p);
    }
    auto parts = spillPartitions(store, data, /*numBits=*/3);
    const auto stats = computeBmSiblingStats(parts);
    ASSERT_TRUE(stats.has_value());
    EXPECT_EQ(212, stats->totalRows);
    EXPECT_EQ(2, stats->medianRows);
    EXPECT_EQ(parts[2].logicalBytes(), stats->medianLogicalBytes);
    for (auto& part : parts) {
      store->consume(part);
    }
  }

  // 4) 2 buckets, 75 vs 25 -> lower median index 0 is 25.
  {
    auto store = makeStore();
    auto parts = spillPartitions(
        store,
        {std::vector<int64_t>(75, 1), std::vector<int64_t>(25, 2)},
        /*numBits=*/1);
    const auto stats = computeBmSiblingStats(parts);
    ASSERT_TRUE(stats.has_value());
    EXPECT_EQ(100, stats->totalRows);
    EXPECT_EQ(25, stats->medianRows);
    EXPECT_EQ(parts[1].logicalBytes(), stats->medianLogicalBytes);
    for (auto& part : parts) {
      store->consume(part);
    }
  }
}

} // namespace
} // namespace bytedance::bolt::exec::bm
