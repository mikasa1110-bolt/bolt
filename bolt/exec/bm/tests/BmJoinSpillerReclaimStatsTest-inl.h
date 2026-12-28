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

// Included within BmJoinStoreTest.cpp's test namespace.
TEST_F(BmJoinStoreTest, ReclaimStatsZeroTargetSpillsAllActivePartitions) {
  auto store = makeStore();
  store->preparePartitions({0, 2});
  store->appendBatch(0, input({1}));
  store->appendBatch(1, input({2, 3}));
  store->appendBatch(2, input({4, 5, 6}));
  const auto capacity = store->reclaimableBytes();
  uint64_t used = 0;
  for (PartitionId partition = 0; partition < 3; ++partition) {
    const auto container = store->sharedContainer();
    const auto segment = container->activeSegmentId(partition);
    used += container->logicalUsedBytes({&segment, 1});
  }
  const auto before = bufferManager_->stats();
  EXPECT_EQ(capacity, store->reclaim(0));
  const auto after = bufferManager_->stats();
  const auto stats = store->reclaimStats();
  EXPECT_EQ(1, stats.callCount);
  EXPECT_EQ(1, stats.zeroTargetCount);
  EXPECT_EQ(0, stats.failureCount);
  EXPECT_EQ(0, stats.requestedBytes);
  EXPECT_EQ(capacity, stats.reclaimablePinnedBytes);
  EXPECT_EQ(capacity, stats.reclaimedBytes);
  EXPECT_EQ(3, stats.spilledPartitions);
  EXPECT_EQ(3, stats.spilledSegments);
  EXPECT_EQ(used, stats.logicalUsedBytes);
  EXPECT_EQ(capacity, stats.capacityBytes);
  EXPECT_DOUBLE_EQ(
      static_cast<double>(used) / capacity, stats.weightedUtilization());
  EXPECT_EQ(
      after.spillPhysicalWriteBytes - before.spillPhysicalWriteBytes,
      stats.physicalWriteBytes);
  EXPECT_EQ(0, stats.overReclaimedBytes);
  EXPECT_EQ(0, stats.maxOverReclaimedBytes);
  EXPECT_DOUBLE_EQ(0, stats.maxActualTargetRatio);
  EXPECT_EQ(0, store->reclaimableBytes());
  EXPECT_EQ(0, store->reclaim(0));
  EXPECT_EQ(capacity, store->reclaimStats().reclaimedBytes);
  EXPECT_EQ(3, store->reclaimStats().spilledPartitions);
  auto partitions = store->spillAll();
  verify(partitions[0], {1});
  verify(partitions[1], {2, 3});
  verify(partitions[2], {4, 5, 6});
}

TEST_F(BmJoinStoreTest, ReclaimStatsPositiveTargetStopsAfterMeetingTarget) {
  auto store = makeStore();
  store->preparePartitions({0, 2});
  store->appendBatch(0, input({1}));
  store->appendBatch(1, input({2, 3}));
  store->appendBatch(2, input({4, 5, 6}));
  const auto totalCapacity = store->reclaimableBytes();
  const auto partition0Capacity = activePartitionCapacity(store, 0);
  const auto partition1Capacity = activePartitionCapacity(store, 1);
  const auto partition2Capacity = activePartitionCapacity(store, 2);
  ASSERT_GT(partition0Capacity, 0);
  ASSERT_GT(partition1Capacity, 0);
  ASSERT_GT(partition2Capacity, 0);
  const auto target = partition2Capacity + 1;
  ASSERT_GT(partition2Capacity + partition1Capacity, target);

  std::vector<PartitionId> visited;
  SCOPED_TESTVALUE_SET(
      "bytedance::bolt::exec::bm::BmJoinSpiller::reclaimPartition",
      std::function<void(PartitionId*)>(
          [&](PartitionId* partition) { visited.push_back(*partition); }));

  const auto before = bufferManager_->stats();
  const auto reclaimed = store->reclaim(target);
  const auto after = bufferManager_->stats();
  const auto stats = store->reclaimStats();

#ifndef NDEBUG
  EXPECT_EQ((std::vector<PartitionId>{2, 1}), visited);
#endif
  EXPECT_EQ(partition2Capacity + partition1Capacity, reclaimed);
  EXPECT_EQ(1, stats.callCount);
  EXPECT_EQ(0, stats.zeroTargetCount);
  EXPECT_EQ(0, stats.failureCount);
  EXPECT_EQ(target, stats.requestedBytes);
  EXPECT_EQ(totalCapacity, stats.reclaimablePinnedBytes);
  EXPECT_EQ(reclaimed, stats.reclaimedBytes);
  EXPECT_EQ(2, stats.spilledPartitions);
  EXPECT_EQ(2, stats.spilledSegments);
  EXPECT_EQ(
      after.spillPhysicalWriteBytes - before.spillPhysicalWriteBytes,
      stats.physicalWriteBytes);
  EXPECT_EQ(reclaimed - target, stats.overReclaimedBytes);
  EXPECT_EQ(reclaimed - target, stats.maxOverReclaimedBytes);
  EXPECT_DOUBLE_EQ(
      static_cast<double>(reclaimed) / target, stats.maxActualTargetRatio);
  EXPECT_EQ(partition0Capacity, store->reclaimableBytes());

  auto partitions = store->spillAll();
  verify(partitions[0], {1});
  verify(partitions[1], {2, 3});
  verify(partitions[2], {4, 5, 6});
}

DEBUG_ONLY_TEST_F(
    BmJoinStoreTest,
    ReclaimStatsPrioritizeSpillHistoryAndAdvanceRoundRobinCursor) {
  auto store = makeStore();
  store->preparePartitions({0, 2});
  store->appendBatch(0, input({11}));
  store->appendBatch(1, input({12}));
  store->appendBatch(2, input({13}));
  store->appendBatch(3, input({14}));
  const auto partition1Capacity = activePartitionCapacity(store, 1);
  const auto partition3Capacity = activePartitionCapacity(store, 3);

  store->spill(0);
  store->spill(2);
  store->appendBatch(0, input({21}));
  store->appendBatch(2, input({23}));
  const auto partition0Capacity = activePartitionCapacity(store, 0);
  const auto partition2Capacity = activePartitionCapacity(store, 2);
  ASSERT_GT(partition0Capacity, 0);
  ASSERT_GT(partition2Capacity, 0);

  std::vector<PartitionId> visited;
  const auto runTargetedReclaim = [&](uint64_t target) {
    visited.clear();
    SCOPED_TESTVALUE_SET(
        "bytedance::bolt::exec::bm::BmJoinSpiller::reclaimPartition",
        std::function<void(PartitionId*)>(
            [&](PartitionId* partition) { visited.push_back(*partition); }));
    return store->reclaim(target);
  };

  EXPECT_EQ(partition0Capacity, runTargetedReclaim(1));
  EXPECT_EQ((std::vector<PartitionId>{0}), visited);
  EXPECT_EQ(partition2Capacity, runTargetedReclaim(1));
  EXPECT_EQ((std::vector<PartitionId>{2}), visited);
  EXPECT_EQ(partition3Capacity, runTargetedReclaim(1));
  EXPECT_EQ((std::vector<PartitionId>{3}), visited);
  EXPECT_EQ(partition1Capacity, runTargetedReclaim(1));
  EXPECT_EQ((std::vector<PartitionId>{1}), visited);
  EXPECT_EQ(0, store->reclaimableBytes());

  const auto stats = store->reclaimStats();
  EXPECT_EQ(4, stats.callCount);
  EXPECT_EQ(0, stats.zeroTargetCount);
  EXPECT_EQ(0, stats.failureCount);
  EXPECT_EQ(4, stats.spilledPartitions);
  EXPECT_EQ(4, stats.spilledSegments);
  EXPECT_EQ(
      partition0Capacity + partition2Capacity + partition3Capacity +
          partition1Capacity,
      stats.reclaimedBytes);
  EXPECT_EQ(4, store->successfulReclaimCount());

  auto partitions = store->spillAll();
  verify(partitions[0], {11, 21});
  verify(partitions[1], {12});
  verify(partitions[2], {13, 23});
  verify(partitions[3], {14});
}

DEBUG_ONLY_TEST_F(BmJoinStoreTest, ReclaimStatsZeroTargetDoesNotAdvanceCursor) {
  auto store = makeStore();
  store->preparePartitions({0, 1});
  store->appendBatch(0, input({1}));
  store->appendBatch(1, input({2}));
  store->spill(0);
  store->spill(1);
  store->appendBatch(0, input({10}));
  store->appendBatch(1, input({20}));
  const auto partition0Capacity = activePartitionCapacity(store, 0);
  const auto partition1Capacity = activePartitionCapacity(store, 1);
  ASSERT_GT(partition0Capacity, 0);
  ASSERT_GT(partition1Capacity, 0);

  std::vector<PartitionId> visited;
  const auto observeReclaim = [&](uint64_t target) {
    visited.clear();
    SCOPED_TESTVALUE_SET(
        "bytedance::bolt::exec::bm::BmJoinSpiller::reclaimPartition",
        std::function<void(PartitionId*)>(
            [&](PartitionId* partition) { visited.push_back(*partition); }));
    return store->reclaim(target);
  };

  EXPECT_EQ(partition0Capacity + partition1Capacity, observeReclaim(0));
  EXPECT_EQ((std::vector<PartitionId>{0, 1}), visited);
  store->appendBatch(0, input({100}));
  store->appendBatch(1, input({200}));
  EXPECT_EQ(partition0Capacity, observeReclaim(1));
  EXPECT_EQ((std::vector<PartitionId>{0}), visited);

  auto partitions = store->spillAll();
  verify(partitions[0], {1, 10, 100});
  verify(partitions[1], {2, 20, 200});
}

DEBUG_ONLY_TEST_F(
    BmJoinStoreTest,
    ReclaimStatsIgnoreGlobalPinnedStatsInterference) {
  auto store = makeNumericStore();
  store->preparePartitions({0, 2});
  store->appendBatch(0, numericInput({1}));
  std::vector<int64_t> partition1Values(200);
  std::iota(partition1Values.begin(), partition1Values.end(), 1000);
  store->appendBatch(1, numericInput(partition1Values));
  store->appendBatch(2, numericInput({2}));
  const auto partition0Capacity = activePartitionCapacity(store, 0);
  const auto partition1Capacity = activePartitionCapacity(store, 1);
  const auto partition2Capacity = activePartitionCapacity(store, 2);
  ASSERT_GT(partition0Capacity, 0);
  ASSERT_GT(partition1Capacity, partition0Capacity);
  ASSERT_GT(partition2Capacity, 0);

  auto interferingStore = makeNumericStore();
  interferingStore->preparePartitions({0, 0});
  interferingStore->appendBatch(0, numericInput({99}));
  ASSERT_GT(activePartitionCapacity(interferingStore, 0), 0);

  const auto target = partition1Capacity + 1;
  std::vector<PartitionId> visited;
  bool interfered = false;
  SCOPED_TESTVALUE_SET(
      "bytedance::bolt::exec::bm::BmJoinSpiller::reclaimPartition",
      std::function<void(PartitionId*)>([&](PartitionId* partition) {
        visited.push_back(*partition);
        if (!interfered && *partition == 1) {
          interferingStore->spill(0);
          interfered = true;
        }
      }));

  const auto reclaimed = store->reclaim(target);
  const auto stats = store->reclaimStats();
  EXPECT_EQ((std::vector<PartitionId>{1, 0}), visited);
  EXPECT_EQ(partition1Capacity + partition0Capacity, reclaimed);
  EXPECT_EQ(partition1Capacity + partition0Capacity, stats.reclaimedBytes);
  EXPECT_EQ(2, stats.spilledPartitions);
  EXPECT_EQ(partition2Capacity, store->reclaimableBytes());
  EXPECT_EQ(0, interferingStore->reclaimableBytes());
}

DEBUG_ONLY_TEST_F(
    BmJoinStoreTest,
    ReclaimStatsAdvanceCursorAfterExhaustingPositiveTarget) {
  auto store = makeStore();
  store->preparePartitions({0, 2});
  store->appendBatch(0, input({1}));
  store->appendBatch(1, input({2}));
  store->appendBatch(2, input({3}));
  store->appendBatch(3, input({4}));
  store->spill(0);
  store->spill(1);
  store->spill(2);
  store->spill(3);
  store->appendBatch(0, input({10}));
  store->appendBatch(1, input({20}));
  store->appendBatch(2, input({30}));
  store->appendBatch(3, input({40}));

  std::vector<PartitionId> visited;
  const auto runTargetedReclaim = [&](uint64_t target) {
    visited.clear();
    SCOPED_TESTVALUE_SET(
        "bytedance::bolt::exec::bm::BmJoinSpiller::reclaimPartition",
        std::function<void(PartitionId*)>(
            [&](PartitionId* partition) { visited.push_back(*partition); }));
    return store->reclaim(target);
  };

  EXPECT_GT(runTargetedReclaim(1), 0);
  EXPECT_EQ((std::vector<PartitionId>{0}), visited);
  store->appendBatch(0, input({50}));
  EXPECT_GT(runTargetedReclaim(1), 0);
  EXPECT_EQ((std::vector<PartitionId>{1}), visited);
  const auto partition0Capacity = activePartitionCapacity(store, 0);
  const auto partition2Capacity = activePartitionCapacity(store, 2);
  const auto partition3Capacity = activePartitionCapacity(store, 3);
  ASSERT_GT(partition0Capacity, 0);
  const auto target =
      partition0Capacity + partition2Capacity + partition3Capacity + 1;
  EXPECT_EQ(
      partition0Capacity + partition2Capacity + partition3Capacity,
      runTargetedReclaim(target));
  EXPECT_EQ((std::vector<PartitionId>{2, 3, 0}), visited);

  store->appendBatch(0, input({1000}));
  store->appendBatch(1, input({2000}));
  store->appendBatch(3, input({3000}));
  EXPECT_GT(runTargetedReclaim(1), 0);
  EXPECT_EQ((std::vector<PartitionId>{1}), visited);
}

DEBUG_ONLY_TEST_F(BmJoinStoreTest, ReclaimStatsRetainPartialFailureProgress) {
  auto store = makeStore();
  store->preparePartitions({0, 2});
  store->appendBatch(0, input({1}));
  store->appendBatch(1, input({2}));
  store->appendBatch(2, input({3}));
  const auto capacity = store->reclaimableBytes();
  const auto partition0Capacity = activePartitionCapacity(store, 0);
  const auto partition1Capacity = activePartitionCapacity(store, 1);
  const auto target = partition0Capacity + partition1Capacity + 1;
  const auto before = bufferManager_->stats();
  {
    SCOPED_TESTVALUE_SET(
        "bytedance::bolt::exec::bm::BmJoinSpiller::spillPartitionReleased",
        std::function<void(PartitionId*)>([](PartitionId* partition) {
          if (*partition == 1) {
            throw std::runtime_error("partial reclaim failure");
          }
        }));
    try {
      store->reclaim(target);
      FAIL() << "Expected injected reclaim failure";
    } catch (const std::runtime_error& error) {
      EXPECT_STREQ("partial reclaim failure", error.what());
    }
  }
  const auto after = bufferManager_->stats();
  const auto stats = store->reclaimStats();
  EXPECT_EQ(1, stats.callCount);
  EXPECT_EQ(1, stats.failureCount);
  EXPECT_EQ(2, stats.spilledPartitions);
  EXPECT_EQ(2, stats.spilledSegments);
  EXPECT_EQ(capacity, stats.reclaimablePinnedBytes);
  EXPECT_EQ(partition0Capacity + partition1Capacity, stats.reclaimedBytes);
  EXPECT_EQ(
      partition0Capacity + partition1Capacity,
      before.pinnedResidentBytes - after.pinnedResidentBytes);
  EXPECT_GT(stats.reclaimedBytes, 0);
  EXPECT_LT(stats.reclaimedBytes, capacity);
  EXPECT_EQ(0, stats.overReclaimedBytes);
  EXPECT_DOUBLE_EQ(
      static_cast<double>(stats.reclaimedBytes) / target,
      stats.maxActualTargetRatio);
  EXPECT_EQ(
      after.spillPhysicalWriteBytes - before.spillPhysicalWriteBytes,
      stats.physicalWriteBytes);
  const auto remaining = store->reclaimableBytes();
  EXPECT_EQ(capacity - stats.reclaimedBytes, remaining);
  EXPECT_EQ(remaining, store->reclaim(0));
  const auto cumulative = store->reclaimStats();
  EXPECT_EQ(2, cumulative.callCount);
  EXPECT_EQ(1, cumulative.failureCount);
  EXPECT_EQ(1, cumulative.zeroTargetCount);
  EXPECT_EQ(capacity, cumulative.reclaimedBytes);
  EXPECT_EQ(3, cumulative.spilledPartitions);
  EXPECT_EQ(1, store->successfulReclaimCount());
  EXPECT_EQ(stats.overReclaimedBytes, cumulative.overReclaimedBytes);
  EXPECT_EQ(stats.maxActualTargetRatio, cumulative.maxActualTargetRatio);
}

DEBUG_ONLY_TEST_F(BmJoinStoreTest, ReclaimStatsFailureBeforeAnyRelease) {
  auto store = makeStore();
  store->preparePartitions({0, 0});
  store->appendBatch(0, input({1}));
  const auto capacity = store->reclaimableBytes();
  {
    SCOPED_TESTVALUE_SET(
        "bytedance::bolt::exec::bm::BmJoinSpiller::reclaimPartition",
        std::function<void(PartitionId*)>(
            [](PartitionId*) { throw std::runtime_error("no release"); }));
    EXPECT_THROW(store->reclaim(0), std::runtime_error);
  }
  const auto stats = store->reclaimStats();
  EXPECT_EQ(1, stats.callCount);
  EXPECT_EQ(1, stats.zeroTargetCount);
  EXPECT_EQ(1, stats.failureCount);
  EXPECT_EQ(capacity, stats.reclaimablePinnedBytes);
  EXPECT_EQ(0, stats.reclaimedBytes);
  EXPECT_EQ(0, stats.spilledPartitions);
  EXPECT_EQ(0, stats.spilledSegments);
  EXPECT_EQ(0, stats.physicalWriteBytes);
  EXPECT_EQ(0, stats.overReclaimedBytes);
  EXPECT_DOUBLE_EQ(0, stats.maxActualTargetRatio);
  EXPECT_EQ(capacity, store->reclaimableBytes());
}
