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

#include "bolt/common/base/tests/GTestUtils.h"
#include "bolt/common/memory/bm/io/IoBuffer.h"
#include "bolt/common/testutil/TestValue.h"
#include "bolt/exec/bm/BmJoinStore.h"
#include "bolt/exec/bm/tests/BmRowContainerTestBase.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <future>
#include <limits>
#include <mutex>
#include <numeric>
#include <thread>
#include <type_traits>

namespace bytedance::bolt::exec::bm {
namespace {

std::vector<char*> flattenSpans(const std::vector<BmRowSpan>& spans) {
  std::vector<char*> out;
  size_t total = 0;
  for (const auto& s : spans) {
    total += s.count;
  }
  out.reserve(total);
  for (const auto& s : spans) {
    for (uint32_t i = 0; i < s.count; ++i) {
      out.push_back(s.rowAt(i));
    }
  }
  return out;
}

using Store = BmJoinStore;
static_assert(!std::is_copy_constructible_v<Store>);
static_assert(!std::is_move_constructible_v<Store>);
static_assert(!std::is_copy_assignable_v<Store>);
static_assert(!std::is_move_assignable_v<Store>);

class TestBarrier {
 public:
  void arrive() {
    {
      std::lock_guard<std::mutex> l(mutex_);
      arrived_ = true;
    }
    cv_.notify_all();
  }

  void waitForArrival() {
    std::unique_lock<std::mutex> l(mutex_);
    cv_.wait(l, [&] { return arrived_; });
  }

  bool arrived() const {
    std::lock_guard<std::mutex> l(mutex_);
    return arrived_;
  }

  void release() {
    {
      std::lock_guard<std::mutex> l(mutex_);
      released_ = true;
    }
    cv_.notify_all();
  }

  void waitForRelease() {
    std::unique_lock<std::mutex> l(mutex_);
    cv_.wait(l, [&] { return released_; });
  }

 private:
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  bool arrived_{false};
  bool released_{false};
};

class BmJoinStoreTest : public BmRowContainerTest {
 protected:
  static void SetUpTestSuite() {
    BOLT_TEST_VALUE_ENABLE();
    BmRowContainerTest::SetUpTestSuite();
  }

  std::shared_ptr<Store> makeStore() {
    return Store::create(
        {BIGINT(), VARCHAR()},
        {false, false},
        1,
        root_,
        bufferManager_,
        1024,
        1024);
  }

  std::shared_ptr<Store> makeNumericStore() {
    return Store::create(
        {BIGINT()}, {false}, 1, root_, bufferManager_, 1024, 1024);
  }

  RowVectorPtr input(std::vector<int64_t> values) {
    std::vector<std::string> strings;
    for (auto value : values) {
      strings.push_back(fmt::format("partition-long-string-value-{}", value));
    }
    return makeRowVector(
        {makeFlatVector<int64_t>(values),
         makeFlatVector<std::string>(strings)});
  }

  RowVectorPtr numericInput(std::vector<int64_t> values) {
    return makeRowVector({makeFlatVector<int64_t>(values)});
  }

  uint64_t activePartitionCapacity(
      const std::shared_ptr<Store>& store,
      PartitionId partition) {
    const auto container = store->sharedContainer();
    return container->activePinnedBlockCapacityBytes({&partition, 1});
  }

  void verify(const BmStoredRows& partition, std::vector<int64_t> values) {
    auto reader = partition.openBulkRead();
    const auto rows = reader->loadRows();
    ASSERT_EQ(values.size(), rows.size());
    auto numbers = BaseVector::create(BIGINT(), rows.size(), pool());
    auto strings = BaseVector::create(VARCHAR(), rows.size(), pool());
    reader->extractColumn({rows.data(), rows.size()}, 0, numbers);
    reader->extractColumn({rows.data(), rows.size()}, 1, strings);
    for (size_t i = 0; i < values.size(); ++i) {
      EXPECT_EQ(values[i], numbers->asFlatVector<int64_t>()->valueAt(i));
      EXPECT_EQ(
          fmt::format("partition-long-string-value-{}", values[i]),
          strings->asFlatVector<StringView>()->valueAt(i).str());
    }
    reader->releaseLoadedChunks();
  }
};

TEST_F(BmJoinStoreTest, AppendedRowsPreservePartitionOrderAndOwnInput) {
  const auto baseline = bufferManager_->stats();
  auto store = Store::create(
      {BIGINT(), VARCHAR()}, {false, false}, 1, root_, bufferManager_, 64, 64);
  store->preparePartitions({0, 2});
  store->appendBatch(2, input({20, 21}));
  store->appendBatch(0, input({0}));
  store->appendBatch(2, input({22}));
  store->appendBatch(3, input({30}));
  store->appendBatch(0, input({1, 2}));
  EXPECT_TRUE(store->canUseAppendedRows());
  EXPECT_THROW(store->takeResidentRows(), BoltRuntimeError);
  auto descriptors = store->finalizeRetainingPins();
  ASSERT_EQ(4, descriptors.size());
  const auto beforeTake = bufferManager_->stats();
  auto rows = flattenSpans(store->takeResidentRows());
  EXPECT_FALSE(store->canUseAppendedRows());
  EXPECT_THROW(store->takeResidentRows(), BoltRuntimeError);
  const std::vector<int64_t> expected{0, 1, 2, 20, 21, 22, 30};
  ASSERT_EQ(expected.size(), rows.size());
  auto container = store->sharedContainer();
  auto numbers = BaseVector::create(BIGINT(), rows.size(), pool());
  auto strings = BaseVector::create(VARCHAR(), rows.size(), pool());
  container->extractColumnResident(rows.data(), rows.size(), 0, numbers);
  container->extractColumnResident(rows.data(), rows.size(), 1, strings);
  for (size_t i = 0; i < rows.size(); ++i) {
    EXPECT_EQ(expected[i], numbers->asFlatVector<int64_t>()->valueAt(i));
    EXPECT_EQ(
        fmt::format("partition-long-string-value-{}", expected[i]),
        strings->asFlatVector<StringView>()->valueAt(i).str());
  }
  EXPECT_EQ(
      beforeTake.pinnedResidentBytes,
      bufferManager_->stats().pinnedResidentBytes);
  EXPECT_EQ(baseline.spillReadCount, bufferManager_->stats().spillReadCount);
  EXPECT_EQ(baseline.spillWriteCount, bufferManager_->stats().spillWriteCount);
  // The input vectors have already been destroyed. Retaining the container
  // keeps the original pinned rows valid even after all other owners release.
  descriptors.clear();
  store.reset();
  container->extractColumnResident(rows.data(), rows.size(), 1, strings);
  EXPECT_EQ(
      "partition-long-string-value-30",
      strings->asFlatVector<StringView>()->valueAt(6).str());
  container.reset();
  EXPECT_EQ(baseline.liveBlocks, bufferManager_->stats().liveBlocks);
  EXPECT_EQ(
      baseline.pinnedResidentBytes,
      bufferManager_->stats().pinnedResidentBytes);
}

TEST_F(BmJoinStoreTest, EmptyInitialRoundTransfersNoRows) {
  auto store = makeNumericStore();
  store->preparePartitions({0, 2});
  EXPECT_TRUE(store->canUseAppendedRows());
  store->finalizeRetainingPins();
  EXPECT_TRUE(store->takeResidentRows().empty());
  EXPECT_FALSE(store->canUseAppendedRows());
  EXPECT_THROW(store->takeResidentRows(), BoltRuntimeError);
  EXPECT_EQ(0, bufferManager_->stats().liveBlocks);
}

TEST_F(BmJoinStoreTest, ResidentAddressTransferRequiresClosedReaderLease) {
  auto store = makeStore();
  store->preparePartitions({0, 0});
  store->appendBatch(0, input({5, 6}));
  auto descriptors = store->finalizeRetainingPins();
  auto reader = descriptors[0].openScan();
  EXPECT_THROW(store->takeResidentRows(), BoltRuntimeError);
  reader.reset();
  // A rejected transfer must leave the complete address set available.
  auto rows = flattenSpans(store->takeResidentRows());
  ASSERT_EQ(2, rows.size());
  auto result = BaseVector::create(BIGINT(), rows.size(), pool());
  store->sharedContainer()->extractColumnResident(
      rows.data(), rows.size(), 0, result);
  EXPECT_EQ(5, result->asFlatVector<int64_t>()->valueAt(0));
  EXPECT_EQ(6, result->asFlatVector<int64_t>()->valueAt(1));
}

TEST_F(BmJoinStoreTest, ConsumingPartitionInvalidatesUntakenAddresses) {
  auto store = makeStore();
  store->preparePartitions({0, 1});
  store->appendBatch(0, input({5}));
  store->appendBatch(1, input({6}));
  auto descriptors = store->finalizeRetainingPins();
  store->consume(descriptors[0]);
  EXPECT_FALSE(store->canUseAppendedRows());
  EXPECT_THROW(store->takeResidentRows(), BoltRuntimeError);
  store->consume(descriptors[1]);
  EXPECT_EQ(0, bufferManager_->stats().liveBlocks);
}

TEST_F(BmJoinStoreTest, SpillInvalidatesAllAppendedRowsAndLaterBatches) {
  auto store = makeStore();
  store->preparePartitions({0, 1});
  store->appendBatch(0, input({0}));
  store->appendBatch(1, input({10}));
  store->spill(0);
  // Explicit spill does not update the reclaimer's success count. Eligibility
  // must reflect address validity rather than that metric alone.
  EXPECT_EQ(0, store->successfulReclaimCount());
  EXPECT_FALSE(store->canUseAppendedRows());
  store->appendBatch(1, input({11}));
  auto descriptors = store->finalizeRetainingPins();
  EXPECT_THROW(store->takeResidentRows(), BoltRuntimeError);
  verify(descriptors[0], {0});
  verify(descriptors[1], {10, 11});
  store->consume(descriptors[0]);
  store->consume(descriptors[1]);
  store->preparePartitions({0, 0});
  store->appendBatch(0, input({42}));
  EXPECT_TRUE(store->canUseAppendedRows());
  store->finalizeRetainingPins();
  EXPECT_EQ(1, flattenSpans(store->takeResidentRows()).size());
}

TEST_F(BmJoinStoreTest, RestoreChildrenDoNotCollectResidentAddresses) {
  auto store = makeStore();
  store->preparePartitions({0, 0});
  store->appendBatch(0, input({7, 8}));
  auto parents = store->spillAll();
  store->preparePartitions({1, 1}, &parents[0]);
  store->appendBatch(0, input({7}));
  store->appendBatch(1, input({8}));
  EXPECT_FALSE(store->canUseAppendedRows());
  EXPECT_THROW(store->takeResidentRows(), BoltRuntimeError);
  auto children = store->spillAll();
  store->commitChildren(parents[0]);
  verify(children[0], {7});
  verify(children[1], {8});
}

DEBUG_ONLY_TEST_F(
    BmJoinStoreTest,
    ReclaimSafeScopeDrainsBeforeAppendAndSnapshot) {
  auto store = makeStore();
  store->preparePartitions({0, 0});
  store->appendBatch(0, input({1, 2}));
  ASSERT_GT(store->reclaimableBytes(), 0);

  TestBarrier claimed;
  SCOPED_TESTVALUE_SET(
      "bytedance::bolt::exec::bm::BmJoinSpiller::reclaimClaimed",
      std::function<void(Store*)>([&](Store* observed) {
        EXPECT_EQ(store.get(), observed);
        claimed.arrive();
        claimed.waitForRelease();
      }));

  std::promise<void> reclaimStarted;
  auto reclaimDone = reclaimStarted.get_future();
  std::thread reclaimThread([&] {
    reclaimStarted.set_value();
    EXPECT_GT(store->reclaim(0), 0);
  });
  reclaimDone.wait();
  claimed.waitForArrival();

  std::atomic<bool> appendReturned{false};
  TestBarrier disarmEntered;
  SCOPED_TESTVALUE_SET(
      "bytedance::bolt::exec::bm::BmJoinSpiller::disarmAndWait",
      std::function<void(Store*)>([&](Store* observed) {
        EXPECT_EQ(store.get(), observed);
        disarmEntered.arrive();
      }));
  std::thread appendThread([&] {
    store->appendBatch(0, input({3}));
    appendReturned = true;
  });

  disarmEntered.waitForArrival();
  EXPECT_FALSE(appendReturned.load())
      << "append must drain the claimed reclaim callback before taking its "
         "estimate snapshot or mutating the active catalog";

  claimed.release();
  reclaimThread.join();
  appendThread.join();
  ASSERT_TRUE(appendReturned.load());

  auto partitions = store->finalizeRetainingPins();
  ASSERT_EQ(1, partitions.size());
  EXPECT_EQ(3, partitions[0].numRows());
  ASSERT_EQ(2, partitions[0].segments().size())
      << "the callback must spill the pre-append active segment before append "
         "continues into a fresh active segment";
  verify(partitions[0], {1, 2, 3});
}

DEBUG_ONLY_TEST_F(
    BmJoinStoreTest,
    ReclaimSafeScopeDrainsBeforeResidentSnapshot) {
  auto store = makeStore();
  store->preparePartitions({0, 0});
  store->appendBatch(0, input({1, 2}));

  TestBarrier claimed;
  SCOPED_TESTVALUE_SET(
      "bytedance::bolt::exec::bm::BmJoinSpiller::reclaimClaimed",
      std::function<void(Store*)>([&](Store* observed) {
        EXPECT_EQ(store.get(), observed);
        claimed.arrive();
        claimed.waitForRelease();
      }));
  std::thread reclaimThread([&] { EXPECT_GT(store->reclaim(0), 0); });
  claimed.waitForArrival();

  TestBarrier disarmEntered;
  SCOPED_TESTVALUE_SET(
      "bytedance::bolt::exec::bm::BmJoinSpiller::disarmAndWait",
      std::function<void(Store*)>([&](Store* observed) {
        EXPECT_EQ(store.get(), observed);
        disarmEntered.arrive();
      }));
  std::atomic<bool> snapshotReturned{false};
  std::vector<BmStoredRows> partitions;
  std::thread snapshotThread([&] {
    partitions = store->finalizeRetainingPins();
    snapshotReturned = true;
  });
  disarmEntered.waitForArrival();
  EXPECT_FALSE(snapshotReturned.load());

  claimed.release();
  reclaimThread.join();
  snapshotThread.join();
  ASSERT_TRUE(snapshotReturned.load());
  ASSERT_EQ(1, partitions.size());
  EXPECT_EQ(2, partitions[0].numRows());
  ASSERT_EQ(1, partitions[0].segments().size());
  verify(partitions[0], {1, 2});
}

DEBUG_ONLY_TEST_F(BmJoinStoreTest, ThrowingReclaimCallbackDrainsAndNotifies) {
  auto store = makeStore();
  store->preparePartitions({0, 0});
  store->appendBatch(0, input({10}));
  ASSERT_GT(store->reclaimableBytes(), 0);

  TestBarrier claimed;
  TestBarrier releaseFailure;
  std::atomic<bool> injectFailure{true};
  SCOPED_TESTVALUE_SET(
      "bytedance::bolt::exec::bm::BmJoinSpiller::reclaimClaimed",
      std::function<void(Store*)>([&](Store* observed) {
        EXPECT_EQ(store.get(), observed);
        claimed.arrive();
        if (injectFailure.exchange(false)) {
          releaseFailure.waitForRelease();
          throw std::runtime_error("injected reclaim failure");
        }
      }));

  std::thread reclaimThread(
      [&] { EXPECT_THROW(store->reclaim(0), std::runtime_error); });
  claimed.waitForArrival();

  TestBarrier disarmEntered;
  SCOPED_TESTVALUE_SET(
      "bytedance::bolt::exec::bm::BmJoinSpiller::disarmAndWait",
      std::function<void(Store*)>([&](Store* observed) {
        EXPECT_EQ(store.get(), observed);
        disarmEntered.arrive();
      }));
  std::atomic<bool> disarmReturned{false};
  std::thread disarmThread([&] {
    store->closeWriting();
    disarmReturned = true;
  });
  disarmEntered.waitForArrival();
  EXPECT_FALSE(disarmReturned.load());
  releaseFailure.release();
  reclaimThread.join();
  disarmThread.join();
  EXPECT_TRUE(disarmReturned.load());

  auto parents = store->spillAll();
  store->preparePartitions({1, 0}, &parents[0]);
  store->appendBatch(0, input({10}));
  EXPECT_GT(store->reclaim(0), 0)
      << "a throwing callback must clear in-flight state and notify waiters";
}

TEST_F(BmJoinStoreTest, DisarmedReclaimIsNoOp) {
  auto store = makeStore();
  store->preparePartitions({0, 0});
  store->appendBatch(0, input({7, 8}));
  const auto before = bufferManager_->stats();

  store->closeWriting();

  EXPECT_EQ(0, store->reclaimableBytes());
  EXPECT_EQ(0, store->reclaim(0));
  EXPECT_EQ(before.spillWriteCount, bufferManager_->stats().spillWriteCount);
  EXPECT_EQ(
      before.pinnedResidentBytes, bufferManager_->stats().pinnedResidentBytes);
  auto parents = store->spillAll();
  store->preparePartitions({1, 0}, &parents[0]);
  store->appendBatch(0, input({7, 8}));
  EXPECT_GT(store->reclaimableBytes(), 0);
}

// Removing the in-flight admission check admits a second reclaimer; failing
// to release on return or unwind prevents the next real spill.
DEBUG_ONLY_TEST_F(BmJoinStoreTest, ConcurrentReclaimsReleaseAndReadmit) {
  for (const bool failFirst : {false, true}) {
    auto store = makeStore();
    store->preparePartitions({0, 0});
    store->appendBatch(0, input({10}));
    TestBarrier claimed;
    std::atomic<int> admissions{0};
    SCOPED_TESTVALUE_SET(
        "bytedance::bolt::exec::bm::BmJoinSpiller::reclaimClaimed",
        std::function<void(Store*)>([&](Store*) {
          if (++admissions == 1) {
            claimed.arrive();
            claimed.waitForRelease();
            if (failFirst) {
              throw std::runtime_error("reclaim unwind");
            }
          }
        }));
    std::thread first([&]() {
      if (failFirst) {
        EXPECT_THROW(store->reclaim(0), std::runtime_error);
      } else {
        EXPECT_GT(store->reclaim(0), 0);
      }
    });
    claimed.waitForArrival();
    auto cleanup = folly::makeGuard([&]() {
      claimed.release();
      first.join();
    });
    EXPECT_EQ(0, store->reclaim(0));
    EXPECT_EQ(1, store->reclaimStats().skippedCount);
    EXPECT_EQ(0, store->reclaimableBytes());
    claimed.release();
    first.join();
    cleanup.dismiss();
    if (!failFirst) {
      store->appendBatch(0, input({20}));
    }
    EXPECT_GT(store->reclaimableBytes(), 0);
    EXPECT_GT(store->reclaim(0), 0);
    auto partitions = store->finalizeRetainingPins();
    ASSERT_EQ(1, partitions.size());
    verify(
        partitions[0],
        failFirst ? std::vector<int64_t>{10} : std::vector<int64_t>{10, 20});
  }
}

TEST_F(BmJoinStoreTest, NestedSafeScopePreservesOuterDisarmedState) {
  auto store = makeStore();
  store->preparePartitions({0, 0});
  store->appendBatch(0, input({7, 8}));
  store->closeWriting();

  // Append's internal SafeScope must preserve the closed outer phase.
  store->appendBatch(0, input({9}));
  EXPECT_EQ(0, store->reclaimableBytes());
  EXPECT_EQ(0, store->reclaim(0));
  auto parents = store->spillAll();
  EXPECT_EQ(0, store->reclaimableBytes());
  store->preparePartitions({1, 0}, &parents[0]);
  store->appendBatch(0, input({7, 8, 9}));
  EXPECT_GT(store->reclaimableBytes(), 0);
}

TEST_F(BmJoinStoreTest, NewWritingRoundRearmsAfterSpilledRound) {
  auto store = makeStore();
  store->preparePartitions({0, 0});
  store->appendBatch(0, input({1, 2}));
  auto parents = store->spillAll();
  ASSERT_EQ(1, parents.size());
  EXPECT_EQ(0, store->reclaimableBytes());

  store->preparePartitions({1, 0}, &parents[0]);
  store->appendBatch(0, input({1, 2}));
  EXPECT_GT(store->reclaimableBytes(), 0);
}

TEST_F(BmJoinStoreTest, RestoreDescriptorFreezesLogicalBytesAndIdentity) {
  auto first = makeStore();
  first->preparePartitions({3, 1});
  first->appendBatch(0, input({1}));
  first->spill(0);
  first->appendBatch(0, input({2}));
  auto firstPartitions = first->spillAll();
  ASSERT_EQ(2, firstPartitions.size());
  const auto descriptor = firstPartitions[0];
  const auto descriptorCopy = descriptor;
  const auto expectedLogicalBytes =
      2 * first->sharedContainer()->layout().rowSize() +
      std::string("partition-long-string-value-1").size() +
      std::string("partition-long-string-value-2").size();
  ASSERT_EQ(expectedLogicalBytes, descriptor.logicalBytes());
  EXPECT_EQ(0, firstPartitions[1].logicalBytes());
  const auto frozenLogicalBytes = descriptor.logicalBytes();

  EXPECT_TRUE(descriptor.sameIdentity(descriptorCopy));
  EXPECT_TRUE(descriptorCopy.sameIdentity(descriptor));
  EXPECT_TRUE(descriptor.sameOwner(firstPartitions[1]));
  EXPECT_FALSE(descriptor.sameIdentity(firstPartitions[1]))
      << "a sibling descriptor with a distinct id is not the same identity";

  {
    auto reader = descriptor.openBulkRead();
    EXPECT_EQ(2, reader->loadRows().size());
  }
  EXPECT_EQ(frozenLogicalBytes, descriptor.logicalBytes())
      << "loading rows and changing residency must not change the snapshot";

  auto second = makeStore();
  second->preparePartitions({3, 1});
  second->appendBatch(0, input({1, 2}));
  auto secondPartitions = second->spillAll();
  ASSERT_EQ(descriptor.partition(), secondPartitions[0].partition());
  ASSERT_EQ(descriptor.id(), secondPartitions[0].id());
  ASSERT_EQ(descriptor.parentId(), secondPartitions[0].parentId());
  EXPECT_FALSE(descriptor.sameIdentity(secondPartitions[0]))
      << "owner/store identity must distinguish otherwise-equal descriptors";
  EXPECT_FALSE(descriptor.sameOwner(secondPartitions[0]));

  first->preparePartitions({4, 1}, &firstPartitions[0]);
  first->appendBatch(0, input({1, 2}));
  auto children = first->spillAll();
  ASSERT_EQ(2, children.size());
  ASSERT_EQ(descriptor.partition(), children[0].partition());
  ASSERT_NE(descriptor.id(), children[0].id());
  ASSERT_EQ(descriptor.id(), children[0].parentId());
  EXPECT_FALSE(descriptor.sameIdentity(children[0]))
      << "same-owner partition reuse with a child id/parent is not identity";
  first->commitChildren(firstPartitions[0]);
  EXPECT_TRUE(descriptor.consumed());
  EXPECT_TRUE(descriptor.sameIdentity(descriptorCopy));
  EXPECT_EQ(frozenLogicalBytes, descriptor.logicalBytes())
      << "logical bytes are an immutable publication snapshot";
}

TEST_F(BmJoinStoreTest, ChunkInfosCoverDescriptorExactly) {
  auto store = makeStore();
  store->preparePartitions({3, 0});
  std::vector<int64_t> values(80);
  std::iota(values.begin(), values.end(), 0);
  store->appendBatch(0, input(values));
  auto partitions = store->spillAll();
  ASSERT_EQ(1, partitions.size());
  const auto& parent = partitions.front();

  const auto before = bufferManager_->stats();
  const auto& chunks = parent.chunkInfos();
  const auto after = bufferManager_->stats();
  ASSERT_GT(chunks.size(), 1);
  EXPECT_EQ(before.pinnedResidentBytes, after.pinnedResidentBytes);
  EXPECT_EQ(before.spillReadCount, after.spillReadCount);
  EXPECT_EQ(before.liveBlocks, after.liveBlocks);

  uint64_t rows = 0;
  uint64_t heapUsedBytes = 0;
  SegmentId segment = kNoSegment;
  RowNumber nextRow = 0;
  for (const auto& chunk : chunks) {
    EXPECT_GT(chunk.rows.count, 0);
    EXPECT_GT(chunk.capacityBytes, 0);
    EXPECT_LE(chunk.heapUsedBytes, chunk.capacityBytes);
    if (chunk.rows.segment != segment) {
      segment = chunk.rows.segment;
      nextRow = 0;
    }
    EXPECT_EQ(nextRow, chunk.rows.begin);
    nextRow += chunk.rows.count;
    rows += chunk.rows.count;
    heapUsedBytes += chunk.heapUsedBytes;
  }
  EXPECT_EQ(parent.numRows(), rows);
  EXPECT_EQ(
      parent.numRows() * store->sharedContainer()->rowSize() + heapUsedBytes,
      parent.logicalBytes());

  const auto& firstChunk = chunks.front();
  ASSERT_GT(firstChunk.rows.count, 1);
  std::vector<std::vector<SegmentRowRange>> directory;
  directory.push_back(
      {SegmentRowRange{firstChunk.rows.segment, firstChunk.rows.begin, 1}});
  directory.push_back({SegmentRowRange{
      firstChunk.rows.segment,
      static_cast<RowNumber>(firstChunk.rows.begin + 1),
      static_cast<RowNumber>(firstChunk.rows.count - 1)}});
  for (size_t i = 1; i < chunks.size(); ++i) {
    directory.back().push_back(chunks[i].rows);
  }

  auto rangeDraft = store->prepareRanges(parent, directory);
  auto ranges = rangeDraft.descriptors();
  store->commitRanges(std::move(rangeDraft));
  ASSERT_EQ(2, ranges.size());
  ASSERT_FALSE(ranges[0].chunkInfos().empty());
  ASSERT_FALSE(ranges[1].chunkInfos().empty());
  EXPECT_EQ(
      firstChunk.rows.segment, ranges[0].chunkInfos().front().rows.segment);
  EXPECT_EQ(firstChunk.rows.begin, ranges[0].chunkInfos().front().rows.begin);
  EXPECT_EQ(firstChunk.rows.count, ranges[0].chunkInfos().front().rows.count);
  EXPECT_EQ(
      firstChunk.rows.segment, ranges[1].chunkInfos().front().rows.segment);
  EXPECT_EQ(firstChunk.rows.begin, ranges[1].chunkInfos().front().rows.begin);
  EXPECT_EQ(firstChunk.rows.count, ranges[1].chunkInfos().front().rows.count);
  EXPECT_EQ(
      store->sharedContainer()->rowSize() + firstChunk.heapUsedBytes,
      ranges[0].logicalBytes());
  EXPECT_EQ(
      parent.logicalBytes() - store->sharedContainer()->rowSize(),
      ranges[1].logicalBytes());
  store->consume(ranges[0]);
  store->consume(ranges[1]);
}

TEST_F(BmJoinStoreTest, AbortRangesLeavesParentReadableAndAllowsRetry) {
  auto store = makeStore();
  store->preparePartitions({2, 0});
  store->appendBatch(0, input({1, 2, 3, 4}));
  auto parents = store->spillAll();
  ASSERT_EQ(1, parents.size());
  const auto segment = parents[0].segmentRanges().front().segment;
  const std::vector<std::vector<SegmentRowRange>> directory{
      {{segment, 0, 2}}, {{segment, 2, 2}}};
  auto draft = store->prepareRanges(parents[0], directory);
  const auto ranges = draft.descriptors();
  ASSERT_EQ(2, ranges.size());
  verify(parents[0], {1, 2, 3, 4});
  EXPECT_THROW(ranges[0].openScan(), BoltRuntimeError);
  EXPECT_THROW(ranges[1].openScan(), BoltRuntimeError);

  store->abortRanges(std::move(draft));
  EXPECT_FALSE(parents[0].consumed());
  for (const auto& range : ranges) {
    EXPECT_TRUE(range.consumed());
    EXPECT_THROW(range.openScan(), BoltRuntimeError);
  }
  verify(parents[0], {1, 2, 3, 4});

  auto retryDraft = store->prepareRanges(parents[0], directory);
  auto retry = retryDraft.descriptors();
  store->commitRanges(std::move(retryDraft));
  ASSERT_EQ(2, retry.size());
  store->consume(retry[0]);
  EXPECT_FALSE(parents[0].consumed());
  store->consume(retry[1]);
  EXPECT_TRUE(parents[0].consumed());
}

TEST_F(BmJoinStoreTest, DroppedRangeDraftRollsBackAndAllowsRetry) {
  auto store = makeStore();
  store->preparePartitions({2, 0});
  store->appendBatch(0, input({1, 2, 3, 4}));
  auto parents = store->spillAll();
  ASSERT_EQ(1, parents.size());
  const auto segment = parents[0].segmentRanges().front().segment;
  const std::vector<std::vector<SegmentRowRange>> directory{
      {{segment, 0, 2}}, {{segment, 2, 2}}};

  {
    auto dropped = store->prepareRanges(parents[0], directory);
    ASSERT_EQ(2, dropped.descriptors().size());
  }

  EXPECT_FALSE(parents[0].consumed());
  verify(parents[0], {1, 2, 3, 4});
  auto retry = store->prepareRanges(parents[0], directory);
  const auto ranges = retry.descriptors();
  store->commitRanges(std::move(retry));
  store->consume(ranges[0]);
  store->consume(ranges[1]);
  EXPECT_TRUE(parents[0].consumed());
}

TEST_F(BmJoinStoreTest, PrepareThenCommitPublishesRanges) {
  auto store = makeStore();
  const auto makeDirectory = [](const BmStoredRows& parent) {
    const auto segment = parent.segmentRanges().front().segment;
    return std::vector<std::vector<SegmentRowRange>>{
        {{segment, 0, 2}}, {{segment, 2, 2}}};
  };
  auto makeParent = [&]() {
    store->preparePartitions({2, 0});
    store->appendBatch(0, input({1, 2, 3, 4}));
    auto parents = store->spillAll();
    EXPECT_EQ(1, parents.size());
    return parents.front();
  };
  auto draftParent = makeParent();
  auto draft = store->prepareRanges(draftParent, makeDirectory(draftParent));
  const auto viaDraft = draft.descriptors();
  ASSERT_EQ(2, viaDraft.size());
  EXPECT_EQ(draftParent.id(), viaDraft[0].parentId());
  EXPECT_EQ(draftParent.id(), viaDraft[1].parentId());
  EXPECT_EQ(2, viaDraft[0].numRows());
  EXPECT_EQ(2, viaDraft[1].numRows());
  EXPECT_EQ(0, viaDraft[0].rangeOrdinal());
  EXPECT_EQ(1, viaDraft[1].rangeOrdinal());
  EXPECT_FALSE(viaDraft[0].isLastRange());
  EXPECT_TRUE(viaDraft[1].isLastRange());

  store->commitRanges(std::move(draft));
  for (const auto& range : viaDraft) {
    auto reader = range.openScan();
    EXPECT_EQ(range.numRows(), reader->loadRows().size());
    reader.reset();
    store->consume(range);
  }
  EXPECT_TRUE(draftParent.consumed());
}

TEST_F(BmJoinStoreTest, ReclaimableBytesMatchesAllActivePinnedBlocks) {
  constexpr uint32_t kRowBlockSize = 64;
  constexpr uint32_t kHeapBlockSize = 64;
  auto store = Store::create(
      {BIGINT(), VARCHAR()},
      {false, false},
      1,
      root_,
      bufferManager_,
      kRowBlockSize,
      kHeapBlockSize);
  store->preparePartitions({0, 0});
  const auto baseline = bufferManager_->stats().pinnedResidentBytes;
  store->appendBatch(
      0,
      makeRowVector({
          makeFlatVector<int64_t>({1, 2, 3, 4, 5, 6}),
          makeFlatVector<std::string>({
              std::string(20, 'a'),
              std::string(20, 'b'),
              std::string(100, 'c'),
              std::string(20, 'd'),
              std::string(20, 'e'),
              std::string(100, 'f'),
          }),
      }));
  const auto before = bufferManager_->stats().pinnedResidentBytes;
  ASSERT_GT(before, baseline);
  const auto advertised = store->reclaimableBytes();
  EXPECT_EQ(before - baseline, advertised);

  const auto reclaimed = store->reclaim(0);
  const auto after = bufferManager_->stats().pinnedResidentBytes;
  EXPECT_EQ(advertised, reclaimed);
  EXPECT_EQ(advertised, before - after);
}

DEBUG_ONLY_TEST_F(BmJoinStoreTest, ReclaimTeardownDrainsBeforeRelease) {
  auto first = makeStore();
  first->preparePartitions({0, 0});
  first->appendBatch(0, input({100, 101}));

  TestBarrier claimed;
  SCOPED_TESTVALUE_SET(
      "bytedance::bolt::exec::bm::BmJoinSpiller::reclaimClaimed",
      std::function<void(Store*)>([&](Store* observed) {
        EXPECT_EQ(first.get(), observed);
        claimed.arrive();
        claimed.waitForRelease();
      }));

  std::thread reclaimThread([&] { EXPECT_GT(first->reclaim(0), 0); });
  claimed.waitForArrival();

  std::atomic<bool> teardownReturned{false};
  TestBarrier disarmEntered;
  auto* const firstRaw = first.get();
  SCOPED_TESTVALUE_SET(
      "bytedance::bolt::exec::bm::BmJoinSpiller::disarmAndWait",
      std::function<void(Store*)>([&](Store* observed) {
        if (observed == firstRaw) {
          disarmEntered.arrive();
        }
      }));
  std::thread teardownThread([&] {
    first->closeWriting();
    first.reset();
    teardownReturned = true;
  });

  disarmEntered.waitForArrival();
  EXPECT_FALSE(teardownReturned.load())
      << "teardown must wait for an already-claimed reclaim before unregister "
         "and release";

  claimed.release();
  reclaimThread.join();
  teardownThread.join();
  EXPECT_TRUE(teardownReturned.load());
}

TEST_F(BmJoinStoreTest, SharedContainerAliasesStoreLifetimeAndJoinLayout) {
  const auto baseline = bufferManager_->stats();
  auto store = Store::create(
      {BIGINT(), VARCHAR()},
      {false, true},
      1,
      root_,
      bufferManager_,
      1024,
      1024,
      true,
      true,
      true);
  ASSERT_NE(nullptr, store);

  auto alias = store->sharedContainer();
  auto sameContainerAlias = store->sharedContainer();
  ASSERT_NE(nullptr, alias);
  ASSERT_NE(nullptr, sameContainerAlias);
  EXPECT_EQ(alias.get(), sameContainerAlias.get())
      << "each alias must refer to the spiller's one BmRowContainer";
  EXPECT_EQ(2, alias->numColumns());
  EXPECT_EQ(1, alias->numKeyColumns());

  const auto& layout = alias->layout();
  EXPECT_TRUE(layout.hasNextRowPointer());
  EXPECT_TRUE(layout.hasProbedFlag());
  EXPECT_TRUE(layout.hasCachedHash());
  EXPECT_LT(layout.column(0).offset, layout.column(1).offset);
  EXPECT_NE(0, layout.nextRowPointerOffset());
  EXPECT_NE(0, layout.probedFlagMask());
  EXPECT_NE(0, layout.cachedHashOffset());
  EXPECT_GE(
      layout.cachedHashOffset(), layout.nextRowPointerOffset() + sizeof(char*));
  EXPECT_EQ(0, layout.cachedHashOffset() % alignof(uint64_t));
  EXPECT_GE(layout.rowSize(), layout.cachedHashOffset() + sizeof(uint64_t));

  store->preparePartitions({0, 0});
  const std::array<uint64_t, 3> fullHashes{101, 102, 103};
  store->appendBatch(0, input({11, 12, 13}), fullHashes);
  auto resident = store->finalizeRetainingPins();
  ASSERT_EQ(1, resident.size());
  EXPECT_EQ(3, resident[0].numRows());
  EXPECT_NE(kNoSegment, alias->activeSegmentId(0));
  EXPECT_GT(
      bufferManager_->stats().pinnedResidentBytes,
      baseline.pinnedResidentBytes);

  auto reader = resident[0].openBulkRead();
  const auto rows = flattenSpans(reader->loadMutableRows());
  ASSERT_EQ(3, rows.size());
  EXPECT_EQ(3, alias->numRows());
  reader.reset();

  std::weak_ptr<Store> weakStore = store;
  store.reset();
  ASSERT_FALSE(weakStore.expired())
      << "sharedContainer() must alias the spiller owner, not copy or borrow "
         "the embedded BmRowContainer";
  EXPECT_EQ(3, alias->numRows());

  // Readers and descriptors must release before the alias can become the last
  // observable owner. This is the ResidentBmPublicationOwner destruction
  // order: readers, descriptors, then spiller/container owner.
  resident.clear();
  sameContainerAlias.reset();
  ASSERT_FALSE(weakStore.expired());
  EXPECT_EQ(3, alias->numRows());

  alias.reset();
  EXPECT_TRUE(weakStore.expired())
      << "the alias must be the final observable owner after descriptors and "
         "readers are released";
  EXPECT_EQ(baseline.liveBlocks, bufferManager_->stats().liveBlocks);
  EXPECT_EQ(
      baseline.pinnedResidentBytes,
      bufferManager_->stats().pinnedResidentBytes);
}

TEST_F(BmJoinStoreTest, AppendBatchesReleasesReservationOnSuccess) {
  auto store = Store::create(
      {BIGINT(), VARCHAR()},
      {false, false},
      1,
      root_,
      bufferManager_,
      1024,
      1024,
      false,
      false,
      false);
  store->preparePartitions({0, 0});
  store->appendBatch(0, input({1}));
  const auto reservedBefore = root_->reservedBytes();
  const auto currentBefore = root_->currentBytes();
  const auto availableBefore = root_->availableReservation();

  // This batch stays within the active chunk and existing heap block, so the
  // one-shot append admission over-reserves versus the actual allocation.
  // Without ReleaseUnusedReservation() the pool would retain extra slack here.
  std::array<Store::PartitionBatch, 1> batches{
      Store::PartitionBatch{0, input({2}), {}}};

  store->appendBatches({batches.data(), batches.size()});

  EXPECT_EQ(currentBefore, root_->currentBytes());
  EXPECT_EQ(reservedBefore, root_->reservedBytes());
  EXPECT_EQ(availableBefore, root_->availableReservation());
  auto partitions = store->finalizeRetainingPins();
  ASSERT_EQ(1, partitions.size());
  EXPECT_EQ(2, partitions[0].numRows());
}

TEST_F(BmJoinStoreTest, AppendBatchesReleasesReservationOnException) {
  auto store = Store::create(
      {BIGINT(), VARCHAR()},
      {false, false},
      1,
      root_,
      bufferManager_,
      1024,
      1024,
      false,
      false,
      true);
  store->preparePartitions({0, 0});
  const auto reservedBefore = root_->reservedBytes();
  const auto currentBefore = root_->currentBytes();
  const auto availableBefore = root_->availableReservation();
  std::array<Store::PartitionBatch, 1> batches{
      Store::PartitionBatch{0, input({1, 2}), {}}};

  EXPECT_THROW(
      store->appendBatches({batches.data(), batches.size()}), BoltRuntimeError);
  EXPECT_EQ(currentBefore, root_->currentBytes());
  EXPECT_EQ(reservedBefore, root_->reservedBytes());
  EXPECT_EQ(availableBefore, root_->availableReservation());
}

TEST_F(BmJoinStoreTest, AppendBatchesActualOomPreventsPublication) {
  constexpr int64_t kCapacity = 16 << 20;
  memory::MemoryManager::Options options;
  options.useMemoryPoolForGluten = false;
  memory::MemoryManager manager(options);
  auto root = manager.addRootPool(
      "bm-append-admission", kCapacity, memory::MemoryReclaimer::create());
  memory::bm::BufferManagerConfig config;
  config.poolName = root->name();
  config.spillStoreConfig.fileAllocatorConfig =
      memory::bm::test::ValidConfigWithDirectory(
          memory::bm::test::UniqueTempDir(root->name()));
  auto bm = memory::bm::BufferManager::Create(*root, std::move(config));
  auto store = Store::create(
      {BIGINT(), VARCHAR()}, {false, false}, 1, root, bm, 1024, 1024);
  store->preparePartitions({1, 1});
  store->appendBatch(0, input({7}));

  // The advisory reserve fails, then real allocations exhaust capacity.
  // Partial private rows are permitted, but this round must not be published.
  auto pressurePool = root->addLeafChild("bm-append-admission-pressure");
  auto pressure =
      memory::bm::IoBuffer::allocateFromPool(pressurePool.get(), 12 << 20);
  auto largeInput = makeRowVector({
      makeFlatVector<int64_t>({8}),
      // A whole hugepage multiple keeps this test focused on pool capacity.
      makeFlatVector<std::string>({std::string(4 << 20, 'x')}),
  });
  std::array<Store::PartitionBatch, 2> batches{
      Store::PartitionBatch{0, largeInput, {}},
      Store::PartitionBatch{1, largeInput, {}},
  };

  try {
    store->appendBatches({batches.data(), batches.size()});
    FAIL() << "Expected actual allocation to exceed pool capacity";
  } catch (const BoltRuntimeError& error) {
    EXPECT_EQ(error_code::kMemCapExceeded, error.errorCode());
  }
  EXPECT_EQ(1, store->appendStats().reserveFailureCount);
  EXPECT_EQ(1, store->appendStats().allocationFailureCount);
  EXPECT_FALSE(store->canUseAppendedRows());
  EXPECT_THROW(store->takeResidentRows(), BoltRuntimeError);
  EXPECT_THROW(store->finalizeRetainingPins(), BoltRuntimeError);
  EXPECT_THROW(store->spillAll(), BoltRuntimeError);
  EXPECT_THROW(store->appendBatch(0, input({9})), BoltRuntimeError);
  EXPECT_EQ(0, store->reclaimableBytes());
  store.reset();
  EXPECT_EQ(0, bm->stats().liveBlocks);
  EXPECT_EQ(0, bm->stats().pinnedResidentBytes);
  EXPECT_EQ(0, bm->stats().unpinnedResidentBytes);
}

TEST_F(BmJoinStoreTest, AdvisoryReserveDenialAllowsSmallAllocation) {
  memory::MemoryManager::Options options;
  options.useMemoryPoolForGluten = false;
  memory::MemoryManager manager(options);
  auto root = manager.addRootPool(
      "bm-advisory-reserve", 16 << 20, memory::MemoryReclaimer::create());
  memory::bm::BufferManagerConfig config;
  config.poolName = root->name();
  config.spillStoreConfig.fileAllocatorConfig =
      memory::bm::test::ValidConfigWithDirectory(
          memory::bm::test::UniqueTempDir(root->name()));
  auto bm = memory::bm::BufferManager::Create(*root, std::move(config));
  auto pressurePool = root->addLeafChild("pressure");
  auto pressure =
      memory::bm::IoBuffer::allocateFromPool(pressurePool.get(), 12 << 20);
  auto store = Store::create(
      {BIGINT(), VARCHAR()}, {false, false}, 1, root, bm, 1024, 1024);
  store->preparePartitions({0, 0});
  store->appendBatch(0, input({42}));
  const auto stats = store->appendStats();
  EXPECT_EQ(1, stats.reserveFailureCount);
  EXPECT_EQ(0, stats.reserveSuccessCount);
  EXPECT_EQ(0, stats.allocationFailureCount);
  EXPECT_GT(stats.netAllocatedBytes, 0);
  EXPECT_GT(stats.actualEstimateRatio(), 0);
  auto partitions = store->finalizeRetainingPins();
  ASSERT_EQ(1, partitions.size());
  verify(partitions[0], {42});
  partitions[0].consume();
}

TEST_F(BmJoinStoreTest, AppendReusesExistingReservation) {
  auto store = makeStore();
  store->preparePartitions({0, 0});
  ASSERT_TRUE(store->allocationPool()->maybeReserve(1 << 20));
  const auto available = store->allocationPool()->availableReservation();
  store->appendBatch(0, input({1}));
  const auto stats = store->appendStats();
  EXPECT_EQ(1, stats.reusedReservationCount);
  EXPECT_EQ(0, stats.reserveRequestedBytes);
  EXPECT_EQ(0, stats.reserveSuccessCount);
  EXPECT_GT(store->allocationPool()->availableReservation(), 0);
  EXPECT_LT(store->allocationPool()->availableReservation(), available);
  store->allocationPool()->release();
}

TEST_F(
    BmJoinStoreTest,
    SkewedDictionaryBatchReservesFullBatchVarBytesAndReclaims) {
  constexpr int64_t kCapacity = 24ULL << 20;
  memory::MemoryManager::Options options;
  options.useMemoryPoolForGluten = false;
  memory::MemoryManager manager(options);
  auto root = manager.addRootPool(
      "bm-skewed-dict-reserve", kCapacity, memory::MemoryReclaimer::create());
  memory::bm::BufferManagerConfig config;
  config.poolName = root->name();
  config.spillStoreConfig.fileAllocatorConfig =
      memory::bm::test::ValidConfigWithDirectory(
          memory::bm::test::UniqueTempDir(root->name()));
  config.spillStoreConfig.fileAllocatorConfig.file_size_limit_bytes = 64 << 20;
  auto bm = memory::bm::BufferManager::Create(*root, std::move(config));

  auto store = Store::create(
      {BIGINT(), VARCHAR()},
      {false, false},
      1,
      root,
      bm,
      1ULL << 20,
      1ULL << 20);
  store->preparePartitions({0, 2});

  // Populate partition 2 first so it is reclaimable when partition 0 receives
  // skewed large strings.
  store->appendBatch(
      2,
      makeRowVector({
          makeFlatVector<int64_t>({100, 101}),
          makeFlatVector<std::string>(
              {std::string(3ULL << 20, 'p'), std::string(3ULL << 20, 'q')}),
      }));
  ASSERT_GT(store->reclaimableBytes(), 0);

  // Build an 8-row batch where 2 rows carry 4 MiB strings (all routed to
  // partition 0) and 6 rows carry tiny strings (routed to partition 1).
  // DictionaryVector::estimateFlatSize() averages the whole batch (~1 MiB/row),
  // which would severely under-estimate partition 0's 8 MiB payload.
  std::vector<int64_t> keys{0, 1, 2, 3, 4, 5, 6, 7};
  std::vector<std::string> vals{
      std::string(4ULL << 20, 'a'),
      std::string(4ULL << 20, 'b'),
      "s2",
      "s3",
      "s4",
      "s5",
      "s6",
      "s7",
  };
  auto batch = makeRowVector(
      {makeFlatVector<int64_t>(keys), makeFlatVector<std::string>(vals)});
  const uint64_t totalVarBytes = batch->estimateFlatSize();
  auto idx0 = makeIndices({0, 1});
  auto idx1 = makeIndices({2, 3, 4, 5, 6, 7});
  auto part0Dict = makeRowVector({
      wrapInDictionary(idx0, batch->childAt(0)),
      wrapInDictionary(idx0, batch->childAt(1)),
  });
  auto part1Dict = makeRowVector({
      wrapInDictionary(idx1, batch->childAt(0)),
      wrapInDictionary(idx1, batch->childAt(1)),
  });
  ASSERT_NE(nullptr, part0Dict);
  ASSERT_NE(nullptr, part1Dict);

  // Occupy headroom so partition 0 must reserve and reclaim rather than
  // coasting on the averaged estimate.
  auto pressurePool = root->addLeafChild("bm-skewed-dict-pressure");
  {
    auto pressure =
        memory::bm::IoBuffer::allocateFromPool(pressurePool.get(), 8ULL << 20);

    std::array<Store::PartitionBatch, 2> batches{
        Store::PartitionBatch{0, part0Dict, {}},
        Store::PartitionBatch{1, part1Dict, {}},
    };
    store->appendBatches({batches.data(), batches.size()}, totalVarBytes);
    EXPECT_GT(store->reclaimStats().reclaimedBytes, 0);
    EXPECT_GE(store->appendStats().reserveRequestedBytes, totalVarBytes);
    EXPECT_EQ(0, store->appendStats().allocationFailureCount);
  }
  pressurePool->release();

  auto partitions = store->finalizeRetainingPins();
  ASSERT_EQ(4, partitions.size());
  EXPECT_EQ(2, partitions[0].numRows());
  EXPECT_EQ(6, partitions[1].numRows());
  EXPECT_EQ(2, partitions[2].numRows());
  {
    auto reader = partitions[0].openBulkRead();
    auto rows = reader->loadRows();
    ASSERT_EQ(2, rows.size());
    auto strings = BaseVector::create(VARCHAR(), 2, pool());
    reader->extractColumn({rows.data(), rows.size()}, 1, strings);
    EXPECT_EQ(
        4ULL << 20, strings->asFlatVector<StringView>()->valueAt(0).size());
    EXPECT_EQ(
        4ULL << 20, strings->asFlatVector<StringView>()->valueAt(1).size());
  }
  for (const auto& p : partitions) {
    store->consume(p);
  }
}

TEST_F(BmJoinStoreTest, AdvisoryAppendSupportsEncodingsAndComplexNulls) {
  const auto numbers = makeNullableFlatVector<int64_t>({1, std::nullopt, 3});
  const auto strings = makeNullableFlatVector<std::string>(
      {std::string(100, 'a'), std::nullopt, "short"});
  const auto arrays = makeArrayVector<int64_t>({{1, 2}, {}, {3, 4, 5}});
  const auto maps = makeMapVector<int64_t, int64_t>({{{1, 10}}, {}, {{3, 30}}});
  for (int encoding = 0; encoding < 3; ++encoding) {
    std::vector<VectorPtr> columns{numbers, strings, arrays, maps};
    for (auto& column : columns) {
      if (encoding == 1) {
        column = wrapInDictionary(makeIndices({2, 1, 0}), column);
      } else if (encoding == 2) {
        column = BaseVector::wrapInConstant(3, 0, column);
      }
    }
    auto batch = makeRowVector(columns);
    auto store = Store::create(
        batch->type()->asRow().children(),
        {true, true, true, true},
        1,
        root_,
        bufferManager_,
        1024,
        1024);
    store->preparePartitions({0, 0});
    store->appendBatch(0, batch);
    const auto stats = store->appendStats();
    EXPECT_EQ(1, stats.appendCount);
    EXPECT_GT(stats.estimatedBytes, 0);
    EXPECT_EQ(0, stats.allocationFailureCount);
    auto partitions = store->finalizeRetainingPins();
    auto reader = partitions[0].openBulkRead();
    auto rows = reader->loadRows();
    ASSERT_EQ(3, rows.size());
    for (int column = 0; column < columns.size(); ++column) {
      auto result = BaseVector::create(columns[column]->type(), 3, pool());
      reader->extractColumn({rows.data(), rows.size()}, column, result);
      test::assertEqualVectors(columns[column], result);
    }
  }
}

DEBUG_ONLY_TEST_F(BmJoinStoreTest, AppendDisarmedExcludesReclaim) {
  auto store = makeStore();
  store->preparePartitions({0, 0});
  store->appendBatch(0, input({1}));
  bool checked = false;
  SCOPED_TESTVALUE_SET(
      "bytedance::bolt::exec::bm::BmJoinSpiller::appendDisarmed",
      std::function<void(Store*)>([&](Store* observed) {
        checked = true;
        EXPECT_EQ(store.get(), observed);
        EXPECT_EQ(0, observed->reclaimableBytes());
        EXPECT_EQ(0, observed->reclaim(1));
      }));
  store->appendBatch(0, input({2}));
  EXPECT_TRUE(checked);
  auto partitions = store->finalizeRetainingPins();
  verify(partitions[0], {1, 2});
}

TEST_F(BmJoinStoreTest, IndependentRangesRestoreAndReleaseTogether) {
  auto store = makeStore();
  store->preparePartitions({5, 1});
  store->appendBatch(0, input({10, 11, 12}));
  store->spill(0);
  store->appendBatch(0, input({13, 14, 15}));
  auto parents = store->spillAll();
  const auto first = parents[0].segments()[0];
  const auto second = parents[0].segments()[1];
  auto draft = store->prepareRanges(
      parents[0],
      {{{first, 0, 2}}, {{first, 2, 1}, {second, 0, 1}}, {{second, 1, 2}}});
  auto ranges = draft.descriptors();
  store->commitRanges(std::move(draft));
  ASSERT_EQ(3, ranges.size());
  EXPECT_EQ(Store::DescriptorKind::kPartition, parents[0].kind());
  EXPECT_FALSE(parents[0].isLastRange());
  EXPECT_THROW(parents[0].openScan(), BoltRuntimeError);
  EXPECT_THROW(parents[0].openBulkRead(), BoltRuntimeError);
  EXPECT_THROW(parents[0].canBulkRead(), BoltRuntimeError);
  EXPECT_THROW(store->consume(parents[0]), BoltRuntimeError);
  EXPECT_THROW(store->prepareRanges(parents[0], {}), BoltRuntimeError);
  EXPECT_THROW(store->preparePartitions({6, 1}, &parents[0]), BoltRuntimeError);
  EXPECT_THROW(store->preparePartitions({6, 1}, &ranges[0]), BoltRuntimeError);
  const auto live = bufferManager_->stats().liveBlocks;
  for (size_t i = 0; i < ranges.size(); ++i) {
    const auto& range = ranges[i];
    EXPECT_EQ(Store::DescriptorKind::kRange, range.kind());
    EXPECT_EQ(i, range.rangeOrdinal());
    EXPECT_EQ(i == 2, range.isLastRange());
    EXPECT_EQ(2, range.numRows());
    EXPECT_EQ(parents[0].id(), range.parentId());
    EXPECT_EQ(parents[0].partition(), range.partition());
    EXPECT_EQ(5, range.partitionBits().begin);
    EXPECT_EQ(1, range.partitionBits().count);
    EXPECT_NE(parents[0].id(), range.id());
    if (i != 0) {
      EXPECT_NE(ranges[i - 1].id(), range.id());
    }
    EXPECT_TRUE(range.canBulkRead());
    EXPECT_THROW(store->prepareRanges(range, {}), BoltRuntimeError);
    {
      auto reader = range.openScan();
      auto rows = reader->loadRows();
      ASSERT_EQ(2, rows.size());
      auto numbers = BaseVector::create(BIGINT(), 2, pool());
      auto strings = BaseVector::create(VARCHAR(), 2, pool());
      reader->extractColumn({rows.data(), rows.size()}, 0, numbers);
      reader->extractColumn({rows.data(), rows.size()}, 1, strings);
      for (size_t j = 0; j < 2; ++j) {
        const int64_t value = 10 + i * 2 + j;
        EXPECT_EQ(value, numbers->asFlatVector<int64_t>()->valueAt(j));
        EXPECT_EQ(
            fmt::format("partition-long-string-value-{}", value),
            strings->asFlatVector<StringView>()->valueAt(j).str());
      }
      const auto windows = range.segmentRanges();
      EXPECT_EQ(2, reader->loadRows({windows.data(), windows.size()}).size());
      EXPECT_GT(reader->releaseLoadedChunks(), 0);
      EXPECT_EQ(0, bufferManager_->stats().pinnedResidentBytes);
    }
    const auto copy = range;
    store->consume(range);
    EXPECT_TRUE(copy.consumed());
    EXPECT_THROW(store->consume(copy), BoltRuntimeError);
    EXPECT_THROW(copy.openScan(), BoltRuntimeError);
    if (i == 0) {
      EXPECT_EQ(live, bufferManager_->stats().liveBlocks);
    } else if (i == 1) {
      EXPECT_GT(bufferManager_->stats().liveBlocks, 0);
      EXPECT_LT(bufferManager_->stats().liveBlocks, live);
    } else {
      EXPECT_EQ(0, bufferManager_->stats().liveBlocks);
    }
    EXPECT_EQ(i == 2, parents[0].consumed());
  }
  store->consume(parents[1]);
}

TEST_F(BmJoinStoreTest, ComplexMapKeyRestoresCanonicalOrder) {
  auto maps = makeMapVector<int64_t, int64_t>({{{2, 20}, {1, 10}}});
  auto input = makeRowVector({maps});
  auto store = Store::create(
      {maps->type()}, {false}, 1, root_, bufferManager_, 1024, 1024);
  store->preparePartitions({0, 0});
  store->appendBatch(0, input);
  auto partitions = store->spillAll();
  ASSERT_EQ(1, partitions.size());

  auto reader = partitions[0].openBulkRead();
  const auto rows = reader->loadRows();
  ASSERT_EQ(1, rows.size());
  auto result = BaseVector::create(maps->type(), 1, pool());
  reader->extractColumn({rows.data(), rows.size()}, 0, result);
  auto* restored = result->as<MapVector>();
  ASSERT_NE(nullptr, restored);
  EXPECT_EQ(1, restored->mapKeys()->asFlatVector<int64_t>()->valueAt(0));
  EXPECT_EQ(2, restored->mapKeys()->asFlatVector<int64_t>()->valueAt(1));
}

TEST_F(BmJoinStoreTest, RangeLeaseAndBoundsRejectBeforeIo) {
  auto store = makeStore();
  store->preparePartitions({0, 0});
  store->appendBatch(0, input({1, 2, 3, 4}));
  auto parents = store->spillAll();
  const auto segment = parents[0].segments()[0];
  auto draft =
      store->prepareRanges(parents[0], {{{segment, 0, 2}}, {{segment, 2, 2}}});
  auto ranges = draft.descriptors();
  store->commitRanges(std::move(draft));
  ASSERT_EQ(2, ranges.size());
  {
    auto reader = ranges[0].openScan();
    EXPECT_THROW(ranges[0].openScan(), BoltRuntimeError);
    EXPECT_THROW(ranges[1].openScan(), BoltRuntimeError);
    EXPECT_THROW(store->consume(ranges[0]), BoltRuntimeError);
    EXPECT_THROW(store->consume(ranges[1]), BoltRuntimeError);
    const auto before = bufferManager_->stats();
    const auto parentRanges = parents[0].segmentRanges();
    EXPECT_THROW(
        reader->loadRows({parentRanges.data(), parentRanges.size()}),
        BoltRuntimeError);
    const std::vector<SegmentRowRange> bad{{segment, 0, 1}, {segment, 2, 1}};
    EXPECT_THROW(reader->loadRows({bad.data(), bad.size()}), BoltRuntimeError);
    const SegmentRowRange overflow{
        segment, std::numeric_limits<RowNumber>::max(), 2};
    EXPECT_THROW(reader->loadRows({&overflow, 1}), BoltRuntimeError);
    const auto after = bufferManager_->stats();
    EXPECT_EQ(before.spillReadCount, after.spillReadCount);
    EXPECT_EQ(before.pinnedResidentBytes, after.pinnedResidentBytes);
    const auto rows = reader->loadRows();
    ASSERT_EQ(2, rows.size());
    auto numbers = BaseVector::create(BIGINT(), 2, pool());
    reader->extractColumn({rows.data(), rows.size()}, 0, numbers);
    EXPECT_EQ(1, numbers->asFlatVector<int64_t>()->valueAt(0));
    EXPECT_EQ(2, numbers->asFlatVector<int64_t>()->valueAt(1));
    EXPECT_GT(reader->releaseLoadedChunks(), 0);
  }
  // Consuming the last-marked range first must retain all shared parent blocks.
  const auto live = bufferManager_->stats().liveBlocks;
  store->consume(ranges[1]);
  EXPECT_EQ(live, bufferManager_->stats().liveBlocks);
  EXPECT_FALSE(parents[0].consumed());
  {
    auto reader = ranges[0].openScan();
    EXPECT_EQ(2, reader->loadRows().size());
  }
  store->consume(ranges[0]);
  EXPECT_EQ(0, bufferManager_->stats().liveBlocks);
}

TEST_F(BmJoinStoreTest, InvalidRangeDirectoriesPreserveParent) {
  auto store = makeStore();
  store->preparePartitions({0, 1});
  store->appendBatch(0, input({1, 2}));
  store->spill(0);
  store->appendBatch(0, input({3, 4}));
  auto parents = store->spillAll();
  const auto a = parents[0].segments()[0];
  const auto b = parents[0].segments()[1];
  using Directory = std::vector<std::vector<SegmentRowRange>>;
  const std::vector<Directory> invalid{
      {},
      {{}},
      {{{a, 0, 0}}},
      {{{a, 0, 1}}},
      {{{a, 1, 1}}, {{b, 0, 2}}},
      {{{a, 0, 2}}, {{a, 1, 1}}, {{b, 0, 2}}},
      {{{a, 0, 3}}, {{b, 0, 2}}},
      {{{b, 0, 2}}, {{a, 0, 2}}},
      {{{kNoSegment, 0, 2}}, {{b, 0, 2}}},
      {{{a, 0, 2}}, {{b, 0, std::numeric_limits<RowNumber>::max()}}},
      {{{a, 0, 2}}, {{b, std::numeric_limits<RowNumber>::max(), 2}}}};
  for (const auto& directory : invalid) {
    const auto before = bufferManager_->stats();
    EXPECT_THROW(store->prepareRanges(parents[0], directory), BoltRuntimeError);
    EXPECT_FALSE(parents[0].consumed());
    EXPECT_EQ(before.spillReadCount, bufferManager_->stats().spillReadCount);
    EXPECT_EQ(before.liveBlocks, bufferManager_->stats().liveBlocks);
    verify(parents[0], {1, 2, 3, 4});
  }
  const Directory valid{{{a, 0, 2}}, {{b, 0, 2}}};
  auto foreign = makeStore();
  EXPECT_THROW(foreign->prepareRanges(parents[0], valid), BoltRuntimeError);
  EXPECT_THROW(store->prepareRanges(parents[1], valid), BoltRuntimeError);
  {
    auto reader = parents[0].openScan();
    EXPECT_THROW(store->prepareRanges(parents[0], valid), BoltRuntimeError);
  }
  auto draft = store->prepareRanges(parents[0], valid);
  auto ranges = draft.descriptors();
  store->commitRanges(std::move(draft));
  ASSERT_EQ(2, ranges.size());
  for (const auto& range : ranges) {
    store->consume(range);
  }
  EXPECT_THROW(store->prepareRanges(parents[0], valid), BoltRuntimeError);
}

TEST_F(BmJoinStoreTest, RangePublicationRejectsPendingReplacement) {
  auto store = makeStore();
  store->preparePartitions({0, 0});
  store->appendBatch(0, input({1, 2}));
  auto parents = store->spillAll();
  store->preparePartitions({0, 0}, &parents[0]);
  store->appendBatch(0, input({1, 2}));
  auto children = store->spillAll();
  EXPECT_THROW(
      store->prepareRanges(parents[0], {parents[0].segmentRanges()}),
      BoltRuntimeError);
  EXPECT_THROW(
      store->prepareRanges(children[0], {children[0].segmentRanges()}),
      BoltRuntimeError);
  verify(parents[0], {1, 2});
  store->commitChildren(parents[0]);
  auto draft = store->prepareRanges(children[0], {children[0].segmentRanges()});
  auto ranges = draft.descriptors();
  store->commitRanges(std::move(draft));
  ASSERT_EQ(1, ranges.size());
  EXPECT_TRUE(ranges[0].isLastRange());
  store->consume(ranges[0]);
}

TEST_F(BmJoinStoreTest, RangesSurvivePartitionReuseAndRetainOwner) {
  auto store = makeStore();
  std::weak_ptr<Store> weak = store;
  std::weak_ptr<memory::MemoryPool> weakPool = root_;
  std::weak_ptr<memory::bm::BufferManager> weakBm = bufferManager_;
  store->preparePartitions({0, 0});
  store->appendBatch(0, input({42, 43}));
  auto parents = store->spillAll();
  auto draft = store->prepareRanges(parents[0], {parents[0].segmentRanges()});
  auto ranges = draft.descriptors();
  store->commitRanges(std::move(draft));
  ASSERT_EQ(1, ranges.size());
  store->preparePartitions({0, 0});
  store->appendBatch(0, input({99}));
  auto reused = store->spillAll();
  EXPECT_NE(reused[0].segments()[0], ranges[0].segments()[0]);
  verify(reused[0], {99});
  store->consume(reused[0]);
  auto reader = ranges[0].openScan();
  parents.clear();
  reused.clear();
  ranges.clear();
  store.reset();
  bufferManager_.reset();
  root_.reset();
  EXPECT_FALSE(weak.expired());
  EXPECT_FALSE(weakPool.expired());
  EXPECT_FALSE(weakBm.expired());
  auto rows = reader->loadRows();
  ASSERT_EQ(2, rows.size());
  auto numbers = BaseVector::create(BIGINT(), 2, pool());
  auto strings = BaseVector::create(VARCHAR(), 2, pool());
  reader->extractColumn({rows.data(), rows.size()}, 0, numbers);
  reader->extractColumn({rows.data(), rows.size()}, 1, strings);
  EXPECT_EQ(42, numbers->asFlatVector<int64_t>()->valueAt(0));
  EXPECT_EQ(
      "partition-long-string-value-43",
      strings->asFlatVector<StringView>()->valueAt(1).str());
  reader.reset();
  EXPECT_TRUE(weak.expired());
  EXPECT_TRUE(weakPool.expired());
  EXPECT_TRUE(weakBm.expired());
}

TEST_F(BmJoinStoreTest, RetainedRangeReadersPreserveParentUntilConsumed) {
  auto store = makeStore();
  store->preparePartitions({0, 0});
  store->appendBatch(0, input({1, 2}));
  auto parents = store->finalizeRetainingPins();
  const auto segment = parents[0].segments()[0];
  auto draft =
      store->prepareRanges(parents[0], {{{segment, 0, 1}}, {{segment, 1, 1}}});
  auto ranges = draft.descriptors();
  store->commitRanges(std::move(draft));
  ASSERT_EQ(2, ranges.size());
  {
    auto reader = ranges[0].openScan();
    EXPECT_EQ(1, reader->loadRows().size());
    EXPECT_EQ(0, reader->releaseLoadedChunks());
    EXPECT_THROW(store->spillAll(), BoltRuntimeError);
  }
  EXPECT_THROW(store->spillAll(), BoltRuntimeError);
  store->consume(ranges[0]);
  {
    auto reader = ranges[1].openScan();
    const auto rows = reader->loadRows();
    ASSERT_EQ(1, rows.size());
    auto result = BaseVector::create(BIGINT(), 1, pool());
    reader->extractColumn({rows.data(), rows.size()}, 0, result);
    EXPECT_EQ(2, result->asFlatVector<int64_t>()->valueAt(0));
  }
  store->consume(ranges[1]);
  EXPECT_TRUE(parents[0].consumed());
  EXPECT_EQ(0, bufferManager_->stats().liveBlocks);
}

TEST_F(BmJoinStoreTest, SmallRangeUsesChunkBudgetAfterParentDenial) {
  constexpr int64_t kCapacity = 16 << 20;
  memory::MemoryManager::Options options;
  options.useMemoryPoolForGluten = false;
  memory::MemoryManager manager(options);
  auto root = manager.addRootPool(
      "bm-range-budget", kCapacity, memory::MemoryReclaimer::create());
  memory::bm::BufferManagerConfig config;
  config.poolName = root->name();
  config.spillStoreConfig.fileAllocatorConfig =
      memory::bm::test::ValidConfigWithDirectory(
          memory::bm::test::UniqueTempDir(root->name()));
  auto bm = memory::bm::BufferManager::Create(*root, std::move(config));
  auto store = Store::create(
      {BIGINT(), VARCHAR()}, {false, false}, 1, root, bm, 1 << 20, 1 << 20);
  store->preparePartitions({0, 0});
  std::vector<int64_t> values(50000);
  std::iota(values.begin(), values.end(), 0);
  const auto batch = input(values);
  for (int i = 0; i < 3; ++i) {
    store->appendBatch(0, batch);
  }
  auto parents = store->spillAll();
  // Proactively reclaiming on advisory reserve denial may split the parent
  // across multiple spilled segments while still keeping all rows intact.
  ASSERT_GE(parents[0].segments().size(), 1);
  auto pressurePool = root->addLeafChild("bm-range-budget-pressure");
  auto pressure =
      memory::bm::IoBuffer::allocateFromPool(pressurePool.get(), 8 << 20);
  const auto before = bm->stats();
  EXPECT_FALSE(parents[0].canBulkRead());
  EXPECT_EQ(before.spillReadCount, bm->stats().spillReadCount);
  auto remainder = parents[0].segmentRanges();
  const auto first = remainder[0].segment;
  ++remainder[0].begin;
  --remainder[0].count;
  auto draft = store->prepareRanges(parents[0], {{{first, 0, 1}}, remainder});
  auto ranges = draft.descriptors();
  store->commitRanges(std::move(draft));
  ASSERT_EQ(2, ranges.size());
  {
    auto reader = ranges[0].openScan();
    EXPECT_EQ(before.spillReadCount, bm->stats().spillReadCount);
    const auto rows = reader->loadRows();
    ASSERT_EQ(1, rows.size());
    auto number = BaseVector::create(BIGINT(), 1, pool());
    auto string = BaseVector::create(VARCHAR(), 1, pool());
    reader->extractColumn({rows.data(), rows.size()}, 0, number);
    reader->extractColumn({rows.data(), rows.size()}, 1, string);
    EXPECT_EQ(0, number->asFlatVector<int64_t>()->valueAt(0));
    EXPECT_EQ(
        "partition-long-string-value-0",
        string->asFlatVector<StringView>()->valueAt(0).str());
    EXPECT_GT(bm->stats().pinnedResidentBytes, 0);
    EXPECT_LT(bm->stats().spillReadBytes, before.spillWriteBytes);
    EXPECT_GT(reader->releaseLoadedChunks(), 0);
    EXPECT_EQ(0, bm->stats().pinnedResidentBytes);
  }
  store->consume(ranges[0]);
  EXPECT_EQ(before.liveBlocks, bm->stats().liveBlocks);
  store->consume(ranges[1]);
  EXPECT_EQ(0, bm->stats().liveBlocks);
}

TEST_F(BmJoinStoreTest, ActiveReadDoesNotSpillAndRoundIsFinished) {
  auto store = makeStore();
  store->preparePartitions({4, 1});
  store->appendBatch(0, input({11, 22}));
  const auto before = bufferManager_->stats();
  auto partitions = store->finalizeRetainingPins();
  ASSERT_EQ(2, partitions.size());
  EXPECT_EQ(2, partitions[0].numRows());
  EXPECT_TRUE(partitions[0].canBulkRead());
  verify(partitions[0], {11, 22});
  {
    auto reader = partitions[0].openScan();
    const auto& ranges = partitions[0].segmentRanges();
    EXPECT_EQ(2, reader->loadRows({ranges.data(), ranges.size()}).size());
    EXPECT_EQ(0, reader->releaseLoadedChunks());
  }
  verify(partitions[1], {});
  EXPECT_THROW(store->appendBatch(0, input({33})), BoltRuntimeError);
  EXPECT_THROW(store->spill(0), BoltRuntimeError);
  EXPECT_THROW(store->finalizeRetainingPins(), BoltRuntimeError);
  EXPECT_THROW(store->preparePartitions({5, 1}), BoltRuntimeError);
  EXPECT_EQ(before.spillWriteCount, bufferManager_->stats().spillWriteCount);
  EXPECT_EQ(before.spillReadCount, bufferManager_->stats().spillReadCount);
  EXPECT_EQ(
      before.spillPhysicalWriteBytes,
      bufferManager_->stats().spillPhysicalWriteBytes);
  EXPECT_EQ(
      before.spillPhysicalReadBytes,
      bufferManager_->stats().spillPhysicalReadBytes);
  store->consume(partitions[0]);
  store->consume(partitions[1]);
  EXPECT_EQ(0, bufferManager_->stats().liveBlocks);
  store->preparePartitions({5, 1});
}

TEST_F(BmJoinStoreTest, RetainedRoundRejectsSpillAllWithoutIo) {
  auto store = makeStore();
  store->preparePartitions({0, 0});
  store->appendBatch(0, input({1, 2}));
  auto resident = store->finalizeRetainingPins();
  const auto before = bufferManager_->stats();
  EXPECT_THROW(store->spillAll(), BoltRuntimeError);
  EXPECT_EQ(before.spillWriteCount, bufferManager_->stats().spillWriteCount);
  EXPECT_EQ(before.spillReadCount, bufferManager_->stats().spillReadCount);
  verify(resident[0], {1, 2});
  store->consume(resident[0]);
  EXPECT_EQ(0, bufferManager_->stats().liveBlocks);
}

TEST_F(BmJoinStoreTest, ConsumeReclaimsMixedSegmentsAfterReadback) {
  for (bool releaseWindowPins : {false, true}) {
    SCOPED_TRACE(releaseWindowPins);
    auto store = makeStore();
    store->preparePartitions({0, 0});
    store->appendBatch(0, input({11, 12}));
    store->spill(0);
    store->appendBatch(0, input({13, 14}));
    auto resident = store->finalizeRetainingPins();
    const auto ids = resident[0].segments();
    const auto ranges = resident[0].segmentRanges();
    verify(resident[0], {11, 12, 13, 14});
    {
      if (releaseWindowPins) {
        auto reader = resident[0].openScan();
        EXPECT_EQ(4, reader->loadRows({ranges.data(), ranges.size()}).size());
        EXPECT_GT(reader->releaseLoadedChunks(), 0);
        EXPECT_GT(bufferManager_->stats().unpinnedResidentBytes, 0);
      } else {
        auto reader = resident[0].openBulkRead();
        EXPECT_EQ(4, reader->loadRows().size());
      }
    }
    const auto beforeConsume = bufferManager_->stats();
    EXPECT_EQ(ids, resident[0].segments());
    store->consume(resident[0]);
    EXPECT_EQ(
        beforeConsume.spillReadCount, bufferManager_->stats().spillReadCount);
    EXPECT_EQ(
        beforeConsume.spillWriteCount, bufferManager_->stats().spillWriteCount);
    EXPECT_EQ(0, bufferManager_->stats().pinnedResidentBytes);
    EXPECT_EQ(0, bufferManager_->stats().unpinnedResidentBytes);
    EXPECT_EQ(0, bufferManager_->stats().liveBlocks);
  }
}

TEST_F(BmJoinStoreTest, ReusedPartitionsKeepExactSegmentsAcrossParents) {
  auto store = makeStore();
  store->preparePartitions({8, 1});
  store->appendBatch(0, input({10, 11}));
  store->spill(0);
  store->spill(0);
  store->appendBatch(0, input({12}));
  store->appendBatch(1, input({20, 21}));
  auto roots = store->spillAll();
  ASSERT_EQ(2, roots[0].segments().size());
  ASSERT_EQ(1, roots[1].segments().size());
  const auto parentSegments = roots[0].segments();
  store->preparePartitions({9, 2}, &roots[0]);
  store->appendBatch(0, input({10, 12}));
  store->appendBatch(3, input({11}));
  auto children = store->spillAll();
  ASSERT_EQ(4, children.size());
  EXPECT_NE(roots[0].id(), children[0].id());
  EXPECT_EQ(roots[0].id(), children[0].parentId());
  EXPECT_EQ(0, children[0].partition());
  EXPECT_EQ(9, children[0].partitionBits().begin);
  EXPECT_EQ(2, children[0].partitionBits().count);
  EXPECT_NE(parentSegments[0], children[0].segments()[0]);
  EXPECT_NE(parentSegments[1], children[0].segments()[0]);
  EXPECT_THROW(children[0].openBulkRead(), BoltRuntimeError);
  verify(roots[0], {10, 11, 12});
  EXPECT_THROW(store->consume(roots[0]), BoltRuntimeError);
  EXPECT_THROW(store->consume(children[0]), BoltRuntimeError);
  EXPECT_THROW(store->preparePartitions({9, 1}, &roots[1]), BoltRuntimeError);
  {
    auto parentReader = roots[0].openBulkRead();
    EXPECT_THROW(store->commitChildren(roots[0]), BoltRuntimeError);
  }
  store->commitChildren(roots[0]);
  EXPECT_TRUE(roots[0].consumed());
  EXPECT_THROW(roots[0].openBulkRead(), BoltRuntimeError);
  EXPECT_THROW(store->commitChildren(roots[0]), BoltRuntimeError);
  verify(children[0], {10, 12});
  verify(children[3], {11});
  verify(roots[1], {20, 21});

  store->preparePartitions({9, 1}, &roots[1]);
  store->appendBatch(0, input({21}));
  store->appendBatch(1, input({20}));
  auto otherChildren = store->spillAll();
  store->commitChildren(roots[1]);
  EXPECT_NE(children[0].id(), otherChildren[0].id());
  EXPECT_NE(children[0].segments()[0], otherChildren[0].segments()[0]);
  verify(children[0], {10, 12});
  verify(children[3], {11});
  verify(otherChildren[0], {21});
  verify(otherChildren[1], {20});
  for (const auto& child : children) {
    store->consume(child);
  }
  verify(otherChildren[0], {21});
  for (const auto& child : otherChildren) {
    store->consume(child);
  }
  EXPECT_EQ(0, bufferManager_->stats().liveBlocks);
}

TEST_F(BmJoinStoreTest, ResidentChildrenAcrossWindowsAndReclaimedSegments) {
  bufferManager_.reset();
  memory::bm::BufferManagerConfig config;
  config.poolName = root_->name();
  config.spillStoreConfig.fileAllocatorConfig =
      memory::bm::test::ValidConfigWithDirectory(
          memory::bm::test::UniqueTempDir(root_->name()));
  // Parent and reclaimed child records coexist until commitChildren. The
  // fixture's two 64 KiB files provide only 32 slots in the 4 KiB bucket.
  config.spillStoreConfig.fileAllocatorConfig.file_size_limit_bytes = 1 << 20;
  bufferManager_ = memory::bm::BufferManager::Create(*root_, std::move(config));
  auto store = makeStore();
  store->preparePartitions({0, 0});
  std::vector<int64_t> values(300);
  std::iota(values.begin(), values.end(), 0);
  store->appendBatch(0, input(values));
  auto parents = store->spillAll();
  store->preparePartitions({0, 2}, &parents[0]);
  auto reader = parents[0].openScan();
  std::array<std::vector<int64_t>, 2> expected;
  uint64_t windows = 0;
  for (;;) {
    auto window = reader->nextWindow(8192);
    if (window.empty()) {
      break;
    }
    ++windows;
    std::array<std::vector<const char*>, 2> rows;
    for (const auto* row : window.rows) {
      int64_t value;
      std::memcpy(
          &value,
          store->sharedContainer()->layout().valueAddress(row, 0),
          sizeof(value));
      rows[value % 2].push_back(row);
      expected[value % 2].push_back(value);
    }
    const std::array<Store::ResidentPartitionBatch, 2> batches{{
        {0, {rows[0].data(), rows[0].size()}},
        {1, {rows[1].data(), rows[1].size()}},
    }};
    store->appendResidentBatches(batches, window.loadedBytes);
    // The entire parent window remains pinned while child blocks are reclaimed.
    EXPECT_GT(store->reclaim(1), 0);
    reader->releaseLoadedChunks();
  }
  EXPECT_GT(windows, 1);
  reader.reset();
  auto children = store->spillAll();
  EXPECT_THROW(children[0].openScan(), BoltRuntimeError);
  store->commitChildren(parents[0]);
  EXPECT_TRUE(parents[0].consumed());
  EXPECT_GT(children[0].segments().size() + children[1].segments().size(), 2);
  verify(children[0], expected[0]);
  verify(children[1], expected[1]);
  EXPECT_EQ(0, children[2].numRows());
  EXPECT_EQ(0, children[3].numRows());
  for (const auto& child : children) {
    store->consume(child);
  }
  EXPECT_EQ(0, bufferManager_->stats().liveBlocks);
  EXPECT_EQ(0, bufferManager_->stats().pinnedResidentBytes);
}

DEBUG_ONLY_TEST_F(
    BmJoinStoreTest,
    ResidentCopyFailureAbortsOnlyPrivateChildren) {
  auto store = makeStore();
  store->preparePartitions({0, 0});
  store->appendBatch(0, input({1, 2, 3}));
  auto parents = store->spillAll();
  const auto parentBlocks = bufferManager_->stats().liveBlocks;
  for (const bool allocationFailure : {false, true}) {
    store->preparePartitions({0, 1}, &parents[0]);
    auto reader = parents[0].openScan();
    auto window = reader->nextWindow(1 << 20);
    const Store::ResidentPartitionBatch batch{
        0, {window.rows.data(), window.rows.size()}};
    int copied = 0;
    {
      SCOPED_TESTVALUE_SET(
          "bytedance::bolt::exec::bm::BmJoinSpiller::appendResidentDisarmed",
          std::function<void(Store*)>([&](Store*) {
            ++copied;
            if (allocationFailure) {
              throw std::bad_alloc();
            }
            BOLT_FAIL("injected resident copy failure");
          }));
      EXPECT_ANY_THROW(
          store->appendResidentBatches({&batch, 1}, window.loadedBytes));
    }
    EXPECT_EQ(1, copied);
    EXPECT_THROW(store->spillAll(), BoltRuntimeError);
    reader->releaseLoadedChunks();
    reader.reset();
    store->abortChildren(parents[0]);
    EXPECT_FALSE(parents[0].consumed());
    EXPECT_EQ(parentBlocks, bufferManager_->stats().liveBlocks);
    EXPECT_EQ(0, bufferManager_->stats().pinnedResidentBytes);
    verify(parents[0], {1, 2, 3});
    auto releaseReader = parents[0].openBulkRead();
    releaseReader->loadRows();
    releaseReader->releaseLoadedChunks();
  }
  EXPECT_EQ(1, store->appendStats().allocationFailureCount);
}

DEBUG_ONLY_TEST_F(
    BmJoinStoreTest,
    ResidentReserveAllowsReclaimAndCopyExcludesIt) {
  auto store = makeStore();
  store->preparePartitions({0, 0});
  store->appendBatch(0, input({1, 2}));
  auto parents = store->spillAll();
  store->preparePartitions({0, 1}, &parents[0]);
  auto reader = parents[0].openScan();
  auto window = reader->nextWindow(1 << 20);
  const Store::ResidentPartitionBatch first{0, {window.rows.data(), 1}};
  store->appendResidentBatches({&first, 1}, window.loadedBytes);
  bool reserveChecked = false;
  bool copyChecked = false;
  SCOPED_TESTVALUE_SET(
      "bytedance::bolt::exec::bm::BmJoinSpiller::residentBeforeReserve",
      std::function<void(Store*)>([&](Store* observed) {
        reserveChecked = true;
        EXPECT_GT(observed->reclaimableBytes(), 0);
        EXPECT_GT(observed->reclaim(1), 0);
      }));
  SCOPED_TESTVALUE_SET(
      "bytedance::bolt::exec::bm::BmJoinSpiller::appendResidentDisarmed",
      std::function<void(Store*)>([&](Store* observed) {
        copyChecked = true;
        EXPECT_EQ(0, observed->reclaim(1));
        EXPECT_EQ(0, observed->reclaimableBytes());
      }));
  const Store::ResidentPartitionBatch second{0, {window.rows.data() + 1, 1}};
  store->appendResidentBatches({&second, 1}, window.loadedBytes);
  EXPECT_TRUE(reserveChecked);
  EXPECT_TRUE(copyChecked);
  reader->releaseLoadedChunks();
  reader.reset();
  auto children = store->spillAll();
  EXPECT_EQ(2, children[0].segments().size());
  store->commitChildren(parents[0]);
  verify(children[0], {1, 2});
}

TEST_F(
    BmJoinStoreTest,
    ResidentAdvisoryReserveFailureStillCopiesAndAbortSpilledChildren) {
  auto store = makeStore();
  store->preparePartitions({0, 0});
  store->appendBatch(0, input({1, 2, 3}));
  auto parents = store->spillAll();
  const auto parentBlocks = bufferManager_->stats().liveBlocks;
  store->preparePartitions({0, 1}, &parents[0]);
  auto reader = parents[0].openScan();
  auto window = reader->nextWindow(1 << 20);
  const Store::ResidentPartitionBatch batch{
      0, {window.rows.data(), window.rows.size()}};
  const auto before = store->appendStats();
  // A conservative window estimate can exceed the pool although the actual
  // target is small. A failed hint is advisory and must not reject the copy.
  store->appendResidentBatches({&batch, 1}, 128 << 20);
  const auto after = store->appendStats();
  EXPECT_EQ(before.reserveFailureCount + 1, after.reserveFailureCount);
  EXPECT_EQ(before.allocationFailureCount, after.allocationFailureCount);
  reader->releaseLoadedChunks();
  reader.reset();
  auto children = store->spillAll();
  EXPECT_EQ(3, children[0].numRows());
  EXPECT_THROW(children[0].openScan(), BoltRuntimeError);
  store->abortChildren(parents[0]);
  EXPECT_FALSE(parents[0].consumed());
  EXPECT_EQ(parentBlocks, bufferManager_->stats().liveBlocks);
  EXPECT_EQ(0, bufferManager_->stats().pinnedResidentBytes);
  verify(parents[0], {1, 2, 3});
}

DEBUG_ONLY_TEST_F(
    BmJoinStoreTest,
    ResidentChildSpillAndPartialSpillAllFailureKeepParent) {
  auto store = makeStore();
  store->preparePartitions({0, 0});
  store->appendBatch(0, input({1, 2, 3}));
  auto parents = store->spillAll();
  const auto parentBlocks = bufferManager_->stats().liveBlocks;
  for (const bool failSpillAll : {false, true}) {
    store->preparePartitions({0, 1}, &parents[0]);
    auto reader = parents[0].openScan();
    auto window = reader->nextWindow(1 << 20);
    ASSERT_EQ(3, window.rows.size());
    const std::array<Store::ResidentPartitionBatch, 2> batches{{
        {0, {window.rows.data(), 1}},
        {1, {window.rows.data() + 1, 2}},
    }};
    store->appendResidentBatches(batches, window.loadedBytes);
    reader->releaseLoadedChunks();
    reader.reset();
    int spills = 0;
    {
      SCOPED_TESTVALUE_SET(
          "bytedance::bolt::exec::bm::BmJoinSpiller::spillPartition",
          std::function<void(Store*)>([&](Store*) {
            if (++spills == (failSpillAll ? 2 : 1)) {
              BOLT_FAIL("injected child spill failure");
            }
          }));
      if (failSpillAll) {
        EXPECT_THROW(store->spillAll(), BoltRuntimeError);
      } else {
        EXPECT_THROW(store->spill(0), BoltRuntimeError);
      }
    }
    store->abortChildren(parents[0]);
    EXPECT_FALSE(parents[0].consumed());
    EXPECT_EQ(parentBlocks, bufferManager_->stats().liveBlocks);
    EXPECT_EQ(0, bufferManager_->stats().pinnedResidentBytes);
    verify(parents[0], {1, 2, 3});
    auto releaseReader = parents[0].openBulkRead();
    releaseReader->loadRows();
    releaseReader->releaseLoadedChunks();
  }
}

TEST_F(BmJoinStoreTest, ResidentEmptyBatchDoesNotAllocate) {
  auto store = makeStore();
  store->preparePartitions({0, 0});
  const Store::ResidentPartitionBatch empty{0, {}};
  store->appendResidentBatches({&empty, 1}, 0);
  auto partitions = store->spillAll();
  EXPECT_EQ(0, partitions[0].numRows());
  EXPECT_TRUE(partitions[0].segments().empty());
  EXPECT_EQ(0, bufferManager_->stats().liveBlocks);
}

TEST_F(BmJoinStoreTest, IncompleteChildrenCannotConsumeParent) {
  auto store = makeStore();
  store->preparePartitions({0, 0});
  store->appendBatch(0, input({1, 2, 3}));
  auto parents = store->spillAll();
  store->preparePartitions({0, 1}, &parents[0]);
  store->appendBatch(0, input({1}));
  EXPECT_THROW(store->commitChildren(parents[0]), BoltRuntimeError);
  EXPECT_THROW(store->consume(parents[0]), BoltRuntimeError);
  EXPECT_THROW(store->finalizeRetainingPins(), BoltRuntimeError);
  auto children = store->spillAll();
  EXPECT_THROW(store->commitChildren(parents[0]), BoltRuntimeError);
  EXPECT_FALSE(parents[0].consumed());
  EXPECT_THROW(children[0].openBulkRead(), BoltRuntimeError);
  verify(parents[0], {1, 2, 3});
}

TEST_F(BmJoinStoreTest, AbortChildrenLeavesParentReadableAndAllowsRetry) {
  auto store = makeStore();
  store->preparePartitions({0, 0});
  store->appendBatch(0, input({1, 2, 3}));
  auto parents = store->spillAll();

  store->preparePartitions({1, 1}, &parents[0]);
  store->appendBatch(0, input({1}));
  const auto liveWithDraft = bufferManager_->stats().liveBlocks;
  EXPECT_GT(liveWithDraft, parents[0].segments().size());
  store->abortChildren(parents[0]);
  EXPECT_FALSE(parents[0].consumed());
  verify(parents[0], {1, 2, 3});

  store->preparePartitions({1, 1}, &parents[0]);
  store->appendBatch(0, input({1, 2}));
  store->appendBatch(1, input({3}));
  auto children = store->spillAll();
  store->commitChildren(parents[0]);
  EXPECT_TRUE(parents[0].consumed());
  verify(children[0], {1, 2});
  verify(children[1], {3});
  store->consume(children[0]);
  store->consume(children[1]);
  EXPECT_EQ(0, bufferManager_->stats().liveBlocks);
}

TEST_F(BmJoinStoreTest, DescriptorAndReaderRetainOwnerWithoutCycle) {
  auto store = makeStore();
  std::weak_ptr<Store> weak = store;
  std::weak_ptr<memory::MemoryPool> weakPool = root_;
  std::weak_ptr<memory::bm::BufferManager> weakBm = bufferManager_;
  store->preparePartitions({0, 0});
  store->appendBatch(0, input({42}));
  auto partitions = store->spillAll();
  store.reset();
  EXPECT_FALSE(weak.expired());
  verify(partitions[0], {42});
  auto reader = partitions[0].openBulkRead();
  partitions.clear();
  bufferManager_.reset();
  root_.reset();
  EXPECT_FALSE(weak.expired());
  EXPECT_FALSE(weakPool.expired());
  EXPECT_FALSE(weakBm.expired());
  auto rows = reader->loadRows();
  ASSERT_EQ(1, rows.size());
  auto result = BaseVector::create(BIGINT(), 1, pool());
  reader->extractColumn({rows.data(), rows.size()}, 0, result);
  EXPECT_EQ(42, result->asFlatVector<int64_t>()->valueAt(0));
  reader.reset();
  EXPECT_TRUE(weak.expired());
  EXPECT_TRUE(weakPool.expired());
  EXPECT_TRUE(weakBm.expired());
}

TEST_F(BmJoinStoreTest, SharedBufferManagerKeepsStoreOwnersIndependent) {
  auto first = makeStore();
  auto second = makeStore();
  std::weak_ptr<Store> weakFirst = first;
  std::weak_ptr<Store> weakSecond = second;
  std::weak_ptr<memory::MemoryPool> weakPool = root_;
  std::weak_ptr<memory::bm::BufferManager> weakBm = bufferManager_;
  first->preparePartitions({0, 1});
  second->preparePartitions({0, 1});
  first->appendBatch(0, input({11, 12}));
  first->appendBatch(1, input({13}));
  second->appendBatch(0, input({21}));
  second->appendBatch(1, input({22, 23}));
  auto firstPartitions = first->spillAll();
  auto secondPartitions = second->spillAll();

  first->consume(firstPartitions[0]);
  verify(secondPartitions[0], {21});
  verify(secondPartitions[1], {22, 23});
  second->consume(secondPartitions[0]);
  verify(firstPartitions[1], {13});
  const auto beforeDestroy = bufferManager_->stats().liveBlocks;
  first.reset();
  EXPECT_FALSE(weakFirst.expired());
  firstPartitions.clear();
  EXPECT_TRUE(weakFirst.expired());
  EXPECT_LT(bufferManager_->stats().liveBlocks, beforeDestroy);
  EXPECT_GT(bufferManager_->stats().liveBlocks, 0);
  verify(secondPartitions[1], {22, 23});

  second.reset();
  EXPECT_FALSE(weakSecond.expired());
  verify(secondPartitions[1], {22, 23});
  secondPartitions.clear();
  EXPECT_TRUE(weakSecond.expired());
  EXPECT_EQ(0, bufferManager_->stats().liveBlocks);
  bufferManager_.reset();
  root_.reset();
  EXPECT_TRUE(weakPool.expired());
  EXPECT_TRUE(weakBm.expired());
}

TEST_F(BmJoinStoreTest, GenericPoolBudgetDenialPreservesDescriptor) {
  constexpr int64_t kCapacity = 16 << 20;
  memory::MemoryManager::Options options;
  options.useMemoryPoolForGluten = false;
  memory::MemoryManager manager(options);
  auto root = manager.addRootPool(
      "bm-join-budget", kCapacity, memory::MemoryReclaimer::create());
  memory::bm::BufferManagerConfig config;
  config.poolName = root->name();
  config.spillStoreConfig.fileAllocatorConfig =
      memory::bm::test::ValidConfigWithDirectory(
          memory::bm::test::UniqueTempDir(root->name()));
  auto bm = memory::bm::BufferManager::Create(*root, std::move(config));
  auto store = Store::create(
      {BIGINT(), VARCHAR()}, {false, false}, 1, root, bm, 1024, 1024);
  store->preparePartitions({0, 0});
  store->appendBatch(0, input({31, 32, 33}));
  auto partitions = store->spillAll();
  const auto segments = partitions[0].segments();
  ASSERT_TRUE(partitions[0].canBulkRead());
  auto pressurePool = root->addLeafChild("bm-join-budget-pressure");
  {
    // The real allocation leaves less than the pool's 8 MiB reserve quantum.
    auto pressure =
        memory::bm::IoBuffer::allocateFromPool(pressurePool.get(), 12 << 20);
    ASSERT_EQ(kCapacity, root->capacity());
    ASSERT_EQ(12 << 20, pressurePool->usedBytes());
    const auto before = bm->stats();
    ASSERT_GT(before.spilledBytes, 0);
    EXPECT_FALSE(partitions[0].canBulkRead());
    EXPECT_FALSE(partitions[0].consumed());
    EXPECT_EQ(segments, partitions[0].segments());
    EXPECT_EQ(3, partitions[0].numRows());
    const auto after = bm->stats();
    EXPECT_EQ(before.spillReadCount, after.spillReadCount);
    EXPECT_EQ(before.spillReadBytes, after.spillReadBytes);
    EXPECT_EQ(before.spillPhysicalReadBytes, after.spillPhysicalReadBytes);
    EXPECT_EQ(before.liveBlocks, after.liveBlocks);
    EXPECT_EQ(0, after.pinnedResidentBytes);
  }
  pressurePool->release();
  ASSERT_EQ(0, pressurePool->usedBytes());
  ASSERT_TRUE(partitions[0].canBulkRead());
  verify(partitions[0], {31, 32, 33});
  store->consume(partitions[0]);
  EXPECT_EQ(0, bm->stats().liveBlocks);
}

TEST_F(BmJoinStoreTest, ReaderLeaseGuardsConsumptionAndWindowPins) {
  auto store = makeStore();
  store->preparePartitions({1, 0});
  store->appendBatch(0, input({5, 6, 7}));
  auto partitions = store->spillAll();
  const auto copy = partitions[0];
  {
    auto reader = copy.openScan();
    EXPECT_THROW(copy.openScan(), BoltRuntimeError);
    EXPECT_THROW(copy.openBulkRead(), BoltRuntimeError);
    EXPECT_THROW(store->consume(copy), BoltRuntimeError);
    const auto ranges = copy.segmentRanges();
    ASSERT_EQ(1, ranges.size());
    EXPECT_EQ(3, ranges[0].count);
    SegmentRowRange middle{ranges[0].segment, 1, 1};
    const auto middleRows = reader->loadRows({&middle, 1});
    ASSERT_EQ(1, middleRows.size());
    SegmentRowRange first{ranges[0].segment, 0, 1};
    auto rows = reader->loadRows({&first, 1});
    auto result = BaseVector::create(BIGINT(), 1, pool());
    reader->extractColumn({rows.data(), rows.size()}, 0, result);
    EXPECT_EQ(5, result->asFlatVector<int64_t>()->valueAt(0));
    EXPECT_GT(reader->releaseLoadedChunks(), 0);
    SegmentRowRange last{ranges[0].segment, 2, 1};
    rows = reader->loadRows({&last, 1});
    reader->extractColumn({rows.data(), rows.size()}, 0, result);
    EXPECT_EQ(7, result->asFlatVector<int64_t>()->valueAt(0));
  }
  verify(copy, {5, 6, 7});
  store->consume(partitions[0]);
  EXPECT_TRUE(copy.consumed());
  EXPECT_THROW(copy.openScan(), BoltRuntimeError);
  EXPECT_THROW(copy.canBulkRead(), BoltRuntimeError);
  EXPECT_THROW(store->consume(copy), BoltRuntimeError);
  EXPECT_EQ(0, bufferManager_->stats().liveBlocks);
}

TEST_F(BmJoinStoreTest, WindowEvictionReclaimsAndRestoresRows) {
  auto store = makeStore();
  store->preparePartitions({0, 0});
  store->appendBatch(0, input({21, 22}));
  auto partitions = store->spillAll();
  {
    auto reader = partitions[0].openScan();
    const auto windows = partitions[0].segmentRanges();
    auto rows = reader->loadRows({windows.data(), windows.size()});
    ASSERT_EQ(2, rows.size());
    const auto beforeEvict = bufferManager_->stats();
    EXPECT_GT(reader->evictLoadedChunks(), 0);
    EXPECT_EQ(
        beforeEvict.spillReadCount, bufferManager_->stats().spillReadCount);
    EXPECT_EQ(0, bufferManager_->stats().pinnedResidentBytes);
    EXPECT_EQ(0, bufferManager_->stats().unpinnedResidentBytes);
    const auto before = bufferManager_->stats();
    rows = reader->loadRows({windows.data(), windows.size()});
    EXPECT_GT(bufferManager_->stats().spillReadCount, before.spillReadCount);
    auto strings = BaseVector::create(VARCHAR(), 2, pool());
    reader->extractColumn({rows.data(), rows.size()}, 1, strings);
    EXPECT_EQ(
        "partition-long-string-value-22",
        strings->asFlatVector<StringView>()->valueAt(1).str());
    EXPECT_GT(reader->evictLoadedChunks(), 0);
    EXPECT_EQ(0, reader->evictLoadedChunks());
  }
  {
    auto reader = partitions[0].openBulkRead();
    EXPECT_THROW(reader->evictLoadedChunks(), BoltRuntimeError);
  }
  verify(partitions[0], {21, 22});
  store->consume(partitions[0]);
  EXPECT_EQ(0, bufferManager_->stats().liveBlocks);
}

TEST_F(BmJoinStoreTest, NextWindowUsesChunkBoundaries) {
  auto store =
      Store::create({BIGINT()}, {false}, 1, root_, bufferManager_, 64, 64);
  store->preparePartitions({0, 0});
  store->appendBatch(0, numericInput({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}));
  auto partitions = store->spillAll();
  ASSERT_EQ(1, partitions.size());

  auto reader = partitions[0].openScan();
  std::vector<int64_t> restored;
  for (;;) {
    auto window = reader->nextWindow(64);
    if (window.empty()) {
      break;
    }
    EXPECT_LE(window.loadedBytes, 64);
    EXPECT_THROW(reader->nextWindow(64), BoltRuntimeError);

    auto values = BaseVector::create(BIGINT(), window.rows.size(), pool());
    reader->extractColumn({window.rows.data(), window.rows.size()}, 0, values);
    for (vector_size_t row = 0; row < values->size(); ++row) {
      restored.push_back(values->asFlatVector<int64_t>()->valueAt(row));
    }
    EXPECT_EQ(
        window.loadedBytes, reader->releaseLoadedChunks(window.loadedBytes));
  }
  EXPECT_EQ(
      (std::vector<int64_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}), restored);

  reader.reset();
  auto oversized = partitions[0].openScan();
  EXPECT_THROW(oversized->nextWindow(63), BoltRuntimeError);
}

TEST_F(BmJoinStoreTest, ActiveResidentNextWindowAdvancesAfterFiniteRelease) {
  auto store =
      Store::create({BIGINT()}, {false}, 1, root_, bufferManager_, 64, 64);
  store->preparePartitions({0, 0});
  store->appendBatch(0, numericInput({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}));
  auto partitions = store->finalizeRetainingPins();
  ASSERT_EQ(1, partitions.size());

  auto reader = partitions[0].openScan();
  auto first = reader->nextWindow(64);
  ASSERT_FALSE(first.empty());
  EXPECT_EQ(0, reader->releaseLoadedChunks(first.loadedBytes));
  EXPECT_FALSE(reader->nextWindow(64).empty());
}

TEST_F(BmJoinStoreTest, RangeNextWindowIntersectsPhysicalChunkWithDescriptor) {
  auto store =
      Store::create({BIGINT()}, {false}, 1, root_, bufferManager_, 64, 64);
  store->preparePartitions({0, 0});
  store->appendBatch(0, numericInput({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}));
  auto partitions = store->spillAll();
  ASSERT_EQ(1, partitions.size());
  const auto& chunks = partitions[0].chunkInfos();
  ASSERT_FALSE(chunks.empty());
  const auto& firstChunk = chunks.front();
  ASSERT_GT(firstChunk.rows.count, 1);

  std::vector<std::vector<SegmentRowRange>> directory;
  directory.push_back({{firstChunk.rows.segment, firstChunk.rows.begin, 1}});
  directory.push_back(
      {{firstChunk.rows.segment,
        static_cast<RowNumber>(firstChunk.rows.begin + 1),
        static_cast<RowNumber>(firstChunk.rows.count - 1)}});
  for (size_t i = 1; i < chunks.size(); ++i) {
    directory.back().push_back(chunks[i].rows);
  }
  auto draft = store->prepareRanges(partitions[0], directory);
  auto ranges = draft.descriptors();
  store->commitRanges(std::move(draft));
  ASSERT_EQ(2, ranges.size());

  const auto chunkBytes = firstChunk.capacityBytes;
  {
    auto reader = ranges[0].openScan();
    auto window = reader->nextWindow(chunkBytes);
    EXPECT_EQ(chunkBytes, window.loadedBytes);
    ASSERT_EQ(1, window.rows.size());
    auto values = BaseVector::create(BIGINT(), 1, pool());
    reader->extractColumn({window.rows.data(), window.rows.size()}, 0, values);
    EXPECT_EQ(0, values->asFlatVector<int64_t>()->valueAt(0));
    EXPECT_GT(reader->releaseLoadedChunks(), 0);
    EXPECT_TRUE(reader->nextWindow(chunkBytes).empty());
  }

  store->consume(ranges[0]);
  store->consume(ranges[1]);
}

TEST_F(BmJoinStoreTest, RangeScanLoadsOnlyRequestedChunks) {
  auto store = makeStore();
  store->preparePartitions({0, 0});
  std::vector<int64_t> values(400);
  std::iota(values.begin(), values.end(), 0);
  store->appendBatch(0, input(values));
  auto partitions = store->spillAll();
  const auto before = bufferManager_->stats();
  ASSERT_EQ(0, before.pinnedResidentBytes);
  ASSERT_GT(before.liveBlocks, 4);
  auto reader = partitions[0].openScan();
  const auto& ranges = partitions[0].segmentRanges();
  ASSERT_EQ(1, ranges.size());
  auto result = BaseVector::create(BIGINT(), 1, pool());
  for (RowNumber offset : {0, 399}) {
    const SegmentRowRange range{ranges[0].segment, offset, 1};
    const auto rows = reader->loadRows({&range, 1});
    ASSERT_EQ(1, rows.size());
    reader->extractColumn({rows.data(), rows.size()}, 0, result);
    EXPECT_EQ(offset, result->asFlatVector<int64_t>()->valueAt(0));
    const auto loaded = bufferManager_->stats();
    EXPECT_GT(loaded.pinnedResidentBytes, 0);
    EXPECT_LT(loaded.pinnedResidentBytes, before.spillWriteBytes);
    EXPECT_GT(reader->releaseLoadedChunks(), 0);
    EXPECT_EQ(0, bufferManager_->stats().pinnedResidentBytes);
  }
  EXPECT_LT(bufferManager_->stats().spillReadBytes, before.spillWriteBytes);
  reader.reset();
  store->consume(partitions[0]);
  EXPECT_EQ(0, bufferManager_->stats().liveBlocks);
}

TEST_F(BmJoinStoreTest, ReadOnlyRangeLoadDoesNotMarkRowBlocksDirty) {
  auto store = makeNumericStore();
  store->preparePartitions({0, 0});
  store->appendBatch(0, numericInput({10, 20, 30}));
  auto partitions = store->spillAll();
  const auto writesBeforeRead = bufferManager_->stats().spillWriteCount;

  auto reader = partitions[0].openScan();
  const auto& ranges = partitions[0].segmentRanges();
  ASSERT_EQ(1, ranges.size());
  ASSERT_EQ(3, reader->loadRows({ranges.data(), ranges.size()}).size());
  EXPECT_GT(reader->evictLoadedChunks(), 0);
  EXPECT_EQ(writesBeforeRead, bufferManager_->stats().spillWriteCount);

  reader.reset();
  store->consume(partitions[0]);
}

TEST_F(BmJoinStoreTest, MutableRangeLoadMarksTouchedRowBlocksDirtyOnce) {
  auto store = makeStore();
  store->preparePartitions({0, 0});
  std::vector<int64_t> values(400);
  std::iota(values.begin(), values.end(), 0);
  store->appendBatch(0, input(values));
  auto partitions = store->spillAll();

  auto reader = partitions[0].openBulkRead();
  const auto& ranges = partitions[0].segmentRanges();
  ASSERT_EQ(1, ranges.size());

  const SegmentRowRange first{ranges[0].segment, 0, 1};
  const SegmentRowRange sameChunk{ranges[0].segment, 1, 1};
  const SegmentRowRange otherChunk{ranges[0].segment, 399, 1};

  const auto initialWrites = bufferManager_->stats().spillWriteCount;
  auto rows = flattenSpans(reader->loadMutableRows({&first, 1}));
  ASSERT_EQ(1, rows.size());
  EXPECT_GT(reader->releaseLoadedChunks(), 0);
  EXPECT_GT(bufferManager_->Reclaim(kUnlimitedBytes), 0);
  const auto afterFirstEvict = bufferManager_->stats();
  EXPECT_GT(afterFirstEvict.spillWriteCount, initialWrites);

  rows = flattenSpans(reader->loadMutableRows({&sameChunk, 1}));
  ASSERT_EQ(1, rows.size());
  EXPECT_GT(reader->releaseLoadedChunks(), 0);
  EXPECT_GT(bufferManager_->Reclaim(kUnlimitedBytes), 0);
  const auto afterSameChunkEvict = bufferManager_->stats();
  EXPECT_GT(
      afterSameChunkEvict.spillWriteCount, afterFirstEvict.spillWriteCount);

  std::array<SegmentRowRange, 2> bothChunks{first, otherChunk};
  rows = flattenSpans(
      reader->loadMutableRows({bothChunks.data(), bothChunks.size()}));
  ASSERT_EQ(2, rows.size());
  EXPECT_GT(reader->releaseLoadedChunks(), 0);
  EXPECT_GT(bufferManager_->Reclaim(kUnlimitedBytes), 0);
  const auto afterBothChunksEvict = bufferManager_->stats();
  EXPECT_GT(
      afterBothChunksEvict.spillWriteCount,
      afterSameChunkEvict.spillWriteCount);

  EXPECT_EQ(0, reader->releaseLoadedChunks());
  reader.reset();
  store->consume(partitions[0]);
}

TEST_F(
    BmJoinStoreTest,
    MutableRangeLoadHandlesEmptyAndDuplicateSameChunkRangesSafely) {
  auto store = makeNumericStore();
  store->preparePartitions({0, 0});
  std::vector<int64_t> values(400);
  std::iota(values.begin(), values.end(), 0);
  store->appendBatch(0, numericInput(values));
  auto partitions = store->spillAll();

  auto reader = partitions[0].openBulkRead();
  const auto& ranges = partitions[0].segmentRanges();
  ASSERT_EQ(1, ranges.size());

  const SegmentRowRange empty{ranges[0].segment, 0, 0};
  const SegmentRowRange first{ranges[0].segment, 0, 1};
  const SegmentRowRange duplicate{ranges[0].segment, 0, 1};
  const SegmentRowRange sameChunk{ranges[0].segment, 1, 1};
  const SegmentRowRange otherChunk{ranges[0].segment, 399, 1};

  const auto beforeEmpty = bufferManager_->stats();
  EXPECT_TRUE(reader->loadMutableRows({&empty, 1}).empty());
  EXPECT_EQ(0, reader->releaseLoadedChunks());
  const auto afterEmpty = bufferManager_->stats();
  EXPECT_EQ(beforeEmpty.spillReadCount, afterEmpty.spillReadCount);
  EXPECT_EQ(beforeEmpty.spillWriteCount, afterEmpty.spillWriteCount);

  std::array<SegmentRowRange, 3> sameChunkRanges{first, duplicate, sameChunk};
  const auto writesBeforeSameChunk = bufferManager_->stats().spillWriteCount;
  auto mutableRows = flattenSpans(reader->loadMutableRows(
      {sameChunkRanges.data(), sameChunkRanges.size()}));
  ASSERT_EQ(3, mutableRows.size());
  EXPECT_EQ(mutableRows[0], mutableRows[1]);
  EXPECT_NE(mutableRows[0], mutableRows[2]);
  const std::vector<const char*> sameChunkRows{
      mutableRows.begin(), mutableRows.end()};
  auto sameChunkValues =
      BaseVector::create(BIGINT(), sameChunkRows.size(), pool());
  reader->extractColumn(
      {sameChunkRows.data(), sameChunkRows.size()}, 0, sameChunkValues);
  EXPECT_EQ(0, sameChunkValues->asFlatVector<int64_t>()->valueAt(0));
  EXPECT_EQ(0, sameChunkValues->asFlatVector<int64_t>()->valueAt(1));
  EXPECT_EQ(1, sameChunkValues->asFlatVector<int64_t>()->valueAt(2));
  EXPECT_GT(reader->releaseLoadedChunks(), 0);
  EXPECT_GT(bufferManager_->Reclaim(kUnlimitedBytes), 0);
  const auto writesAfterSameChunk = bufferManager_->stats().spillWriteCount;
  EXPECT_EQ(1, writesAfterSameChunk - writesBeforeSameChunk);

  std::array<SegmentRowRange, 2> twoChunkRanges{first, otherChunk};
  const auto writesBeforeTwoChunks = bufferManager_->stats().spillWriteCount;
  mutableRows = flattenSpans(
      reader->loadMutableRows({twoChunkRanges.data(), twoChunkRanges.size()}));
  ASSERT_EQ(2, mutableRows.size());
  EXPECT_GT(reader->releaseLoadedChunks(), 0);
  EXPECT_GT(bufferManager_->Reclaim(kUnlimitedBytes), 0);
  const auto writesAfterTwoChunks = bufferManager_->stats().spillWriteCount;
  EXPECT_EQ(2, writesAfterTwoChunks - writesBeforeTwoChunks);

  EXPECT_EQ(0, reader->releaseLoadedChunks());
  reader.reset();
  store->consume(partitions[0]);
}

TEST_F(
    BmJoinStoreTest,
    MutableRangeLoadSupportsActiveResidentRowsWithoutForcingSpillIo) {
  auto store = makeNumericStore();
  store->preparePartitions({0, 0});
  store->appendBatch(0, numericInput({10, 20, 30}));
  const auto before = bufferManager_->stats();
  auto partitions = store->finalizeRetainingPins();

  ASSERT_EQ(1, partitions.size());
  auto reader = partitions[0].openBulkRead();
  const auto& ranges = partitions[0].segmentRanges();
  ASSERT_EQ(1, ranges.size());

  auto mutableRows = flattenSpans(reader->loadMutableRows());
  ASSERT_EQ(3, mutableRows.size());
  const int64_t updated = 2000;
  std::memcpy(mutableRows[1], &updated, sizeof(updated));

  const std::vector<const char*> rows{mutableRows.begin(), mutableRows.end()};
  auto values = BaseVector::create(BIGINT(), rows.size(), pool());
  reader->extractColumn({rows.data(), rows.size()}, 0, values);
  EXPECT_EQ(10, values->asFlatVector<int64_t>()->valueAt(0));
  EXPECT_EQ(updated, values->asFlatVector<int64_t>()->valueAt(1));
  EXPECT_EQ(30, values->asFlatVector<int64_t>()->valueAt(2));
  EXPECT_EQ(0, reader->releaseLoadedChunks());

  const auto after = bufferManager_->stats();
  EXPECT_EQ(before.spillReadCount, after.spillReadCount);
  EXPECT_EQ(before.spillWriteCount, after.spillWriteCount);
  EXPECT_EQ(before.spillPhysicalReadBytes, after.spillPhysicalReadBytes);
  EXPECT_EQ(before.spillPhysicalWriteBytes, after.spillPhysicalWriteBytes);

  reader.reset();
  store->consume(partitions[0]);
}

TEST_F(
    BmJoinStoreTest,
    MutableRangeLoadDoesNotAlterSiblingRangeInSharedPhysicalChunk) {
  auto store = makeNumericStore();
  store->preparePartitions({0, 0});
  store->appendBatch(0, numericInput({0, 1, 2, 3}));
  auto partitions = store->spillAll();
  const auto segment = partitions[0].segments()[0];
  auto draft = store->prepareRanges(
      partitions[0], {{{segment, 0, 2}}, {{segment, 2, 2}}});
  auto ranges = draft.descriptors();
  store->commitRanges(std::move(draft));

  ASSERT_EQ(2, ranges.size());
  {
    auto reader = ranges[0].openBulkRead();
    auto mutableRows = flattenSpans(reader->loadMutableRows());
    ASSERT_EQ(2, mutableRows.size());
    const int64_t updated = 1111;
    std::memcpy(mutableRows[0], &updated, sizeof(updated));
    EXPECT_GT(reader->releaseLoadedChunks(), 0);
    EXPECT_GT(bufferManager_->Reclaim(kUnlimitedBytes), 0);
  }

  {
    auto reader = ranges[0].openScan();
    const auto rows = reader->loadRows();
    ASSERT_EQ(2, rows.size());
    auto values = BaseVector::create(BIGINT(), rows.size(), pool());
    reader->extractColumn({rows.data(), rows.size()}, 0, values);
    EXPECT_EQ(1111, values->asFlatVector<int64_t>()->valueAt(0));
    EXPECT_EQ(1, values->asFlatVector<int64_t>()->valueAt(1));
    EXPECT_GT(reader->releaseLoadedChunks(), 0);
  }

  {
    auto reader = ranges[1].openScan();
    const auto rows = reader->loadRows();
    ASSERT_EQ(2, rows.size());
    auto values = BaseVector::create(BIGINT(), rows.size(), pool());
    reader->extractColumn({rows.data(), rows.size()}, 0, values);
    EXPECT_EQ(2, values->asFlatVector<int64_t>()->valueAt(0));
    EXPECT_EQ(3, values->asFlatVector<int64_t>()->valueAt(1));
    EXPECT_GT(reader->releaseLoadedChunks(), 0);
  }

  store->consume(ranges[0]);
  store->consume(ranges[1]);
}

TEST_F(BmJoinStoreTest, ValidatesHashPartitionBitsPartitionsAndForeignOwners) {
  auto store = makeStore();
  EXPECT_THROW(store->preparePartitions({0, 13}), BoltRuntimeError);
  EXPECT_THROW(store->preparePartitions({64, 1}), BoltRuntimeError);
  EXPECT_THROW(store->preparePartitions({65, 0}), BoltRuntimeError);
  store->preparePartitions({60, 2});
  EXPECT_THROW(store->preparePartitions({0, 1}), BoltRuntimeError);
  EXPECT_THROW(store->appendBatch(4, input({1})), BoltRuntimeError);
  EXPECT_THROW(store->spill(kMaxPartitions), BoltRuntimeError);
  store->appendBatch(0, input({8}));
  auto parents = store->spillAll();
  auto foreign = makeStore();
  EXPECT_THROW(foreign->consume(parents[0]), BoltRuntimeError);
  EXPECT_THROW(
      foreign->preparePartitions({62, 1}, &parents[0]), BoltRuntimeError);
  EXPECT_THROW(
      store->preparePartitions({61, 1}, &parents[0]), BoltRuntimeError);
  store->preparePartitions({62, 2}, &parents[0]);
  store->appendBatch(0, input({8}));
  auto children = store->spillAll();
  EXPECT_THROW(store->commitChildren(parents[1]), BoltRuntimeError);
  EXPECT_THROW(foreign->commitChildren(parents[0]), BoltRuntimeError);
  store->commitChildren(parents[0]);
  verify(children[0], {8});
}

#include "bolt/exec/bm/tests/BmJoinSpillerReclaimStatsTest-inl.h"

TEST_F(BmJoinStoreTest, FailedAppendRejectsWritesAndRestart) {
  auto store = makeStore();
  store->preparePartitions({0, 0});
  auto invalidInput = makeRowVector(
      {makeFlatVector<int64_t>({1}), makeFlatVector<int64_t>({2})});
  // The second column fails after row storage has already been reserved.
  BOLT_ASSERT_THROW(store->appendBatch(0, invalidInput), "type mismatch");
  EXPECT_THROW(store->appendBatch(0, input({3})), BoltRuntimeError);

  auto container = store->sharedContainer();
  // Column type validation happens before reserving row storage.
  EXPECT_EQ(kNoSegment, container->activeSegmentId(0));
  // Failed rounds remain unusable even with no active segment allocated.
  EXPECT_THROW(store->appendBatch(0, input({4})), BoltRuntimeError);
  EXPECT_THROW(store->preparePartitions({0, 0}), BoltRuntimeError);
}

TEST_F(BmJoinStoreTest, ChunkHeapTargetBytesForwardsToContainer) {
  constexpr uint64_t kHeapTargetBytes = 4096;
  auto store = Store::create(
      {BIGINT(), VARCHAR()},
      {false, false},
      1,
      root_,
      bufferManager_,
      64 << 10,
      4096,
      false,
      false,
      false,
      kHeapTargetBytes);
  store->preparePartitions({0, 0});
  std::vector<int64_t> expected;
  for (int i = 0; i < 4; ++i) {
    const int64_t key = i;
    expected.push_back(key);
    store->appendBatch(
        0,
        makeRowVector({
            makeFlatVector<int64_t>({key}),
            makeFlatVector<std::string>({std::string(6000, 'a' + i)}),
        }));
  }
  EXPECT_GT(store->sharedContainer()->heapTargetSealedChunks(), 0);
  auto partitions = store->finalizeRetainingPins();
  ASSERT_EQ(1, partitions.size());
  auto reader = partitions[0].openBulkRead();
  auto rows = reader->loadRows();
  ASSERT_EQ(4, rows.size());
  auto keys = BaseVector::create(BIGINT(), 4, pool());
  auto strings = BaseVector::create(VARCHAR(), 4, pool());
  reader->extractColumn({rows.data(), rows.size()}, 0, keys);
  reader->extractColumn({rows.data(), rows.size()}, 1, strings);
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(expected[i], keys->asFlatVector<int64_t>()->valueAt(i));
    EXPECT_EQ(
        std::string(6000, 'a' + i),
        strings->asFlatVector<StringView>()->valueAt(i).str());
  }
  reader->releaseLoadedChunks();
  reader.reset();
  store->consume(partitions[0]);
}

TEST_F(
    BmJoinStoreTest,
    ReclaimPrioritizesLargestActivePartitionOverTinySpillHistory) {
  auto store = makeStore();
  store->preparePartitions({0, 1});
  // Partition 0 has spill history but only 1 tiny active row.
  store->appendBatch(0, input({1}));
  store->spill(0);
  store->appendBatch(0, input({2}));
  // Partition 1 has no spill history but significantly more logical bytes.
  std::vector<int64_t> largeValues(200);
  std::iota(largeValues.begin(), largeValues.end(), 100);
  store->appendBatch(1, input(largeValues));

  auto container = store->sharedContainer();
  const auto p0Seg = container->activeSegmentId(0);
  const auto p1Seg = container->activeSegmentId(1);
  ASSERT_GT(
      container->logicalUsedBytes({&p1Seg, 1}),
      container->logicalUsedBytes({&p0Seg, 1}));

  std::vector<PartitionId> visited;
  {
    SCOPED_TESTVALUE_SET(
        "bytedance::bolt::exec::bm::BmJoinSpiller::reclaimPartition",
        std::function<void(PartitionId*)>(
            [&](PartitionId* partition) { visited.push_back(*partition); }));
    EXPECT_GT(store->reclaim(1), 0);
  }
#ifndef NDEBUG
  ASSERT_EQ((std::vector<PartitionId>{1}), visited);
#endif
  EXPECT_NE(kNoSegment, container->activeSegmentId(0));
  EXPECT_EQ(kNoSegment, container->activeSegmentId(1));

  auto partitions = store->spillAll();
  verify(partitions[0], {1, 2});
  verify(partitions[1], largeValues);
}

TEST_F(BmJoinStoreTest, MutableLoadPersistsDirtyMetadataOnPartitionAndRange) {
  auto store = Store::create(
      {BIGINT()},
      {false},
      1,
      root_,
      bufferManager_,
      1024,
      1024,
      /*hasNextRowPointer=*/true,
      /*hasProbedFlag=*/true,
      /*hasCachedHash=*/false);
  store->preparePartitions({0, 0});
  store->appendBatch(0, numericInput({10, 20, 30, 40}));
  auto partitions = store->spillAll();
  auto container = store->sharedContainer();
  ASSERT_TRUE(container->layout().hasNextRowPointer());
  ASSERT_TRUE(container->layout().hasProbedFlag());
  const auto nextOff = container->layout().nextRowPointerOffset();
  const auto probedByteOff = container->layout().probedFlagByteOffset();
  const auto probedMask = container->layout().probedFlagMask();

  // kPartition: mutate metadata via openBulkRead()->loadMutableRows(), release,
  // reclaim, reload, and verify mutations survived.
  {
    auto reader = partitions[0].openBulkRead();
    auto rows = flattenSpans(reader->loadMutableRows());
    ASSERT_EQ(4, rows.size());
    char* const sentinel = reinterpret_cast<char*>(uintptr_t{0x12340});
    std::memcpy(rows[0] + nextOff, &sentinel, sizeof(sentinel));
    rows[0][probedByteOff] |= probedMask;
    EXPECT_GT(reader->releaseLoadedChunks(), 0);
    EXPECT_GT(bufferManager_->Reclaim(kUnlimitedBytes), 0);
  }
  {
    auto reader = partitions[0].openBulkRead();
    auto rows = flattenSpans(reader->loadMutableRows());
    ASSERT_EQ(4, rows.size());
    char* loadedNext = nullptr;
    std::memcpy(&loadedNext, rows[0] + nextOff, sizeof(loadedNext));
    EXPECT_EQ(reinterpret_cast<char*>(uintptr_t{0x12340}), loadedNext);
    EXPECT_NE(0, rows[0][probedByteOff] & probedMask);
    EXPECT_GT(reader->releaseLoadedChunks(), 0);
  }

  // kRange: split parent and verify openBulkRead()->loadMutableRows() persists
  // dirty metadata across reclaim and reload.
  const auto segment = partitions[0].segments()[0];
  auto draft = store->prepareRanges(
      partitions[0], {{{segment, 0, 2}}, {{segment, 2, 2}}});
  auto ranges = draft.descriptors();
  store->commitRanges(std::move(draft));
  ASSERT_EQ(2, ranges.size());
  {
    auto reader = ranges[0].openBulkRead();
    auto rows = flattenSpans(reader->loadMutableRows());
    ASSERT_EQ(2, rows.size());
    char* const sentinel = reinterpret_cast<char*>(uintptr_t{0x56780});
    std::memcpy(rows[1] + nextOff, &sentinel, sizeof(sentinel));
    rows[1][probedByteOff] |= probedMask;
    EXPECT_GT(reader->releaseLoadedChunks(), 0);
    EXPECT_GT(bufferManager_->Reclaim(kUnlimitedBytes), 0);
  }
  {
    auto reader = ranges[0].openBulkRead();
    auto rows = flattenSpans(reader->loadMutableRows());
    ASSERT_EQ(2, rows.size());
    char* loadedNext = nullptr;
    std::memcpy(&loadedNext, rows[1] + nextOff, sizeof(loadedNext));
    EXPECT_EQ(reinterpret_cast<char*>(uintptr_t{0x56780}), loadedNext);
    EXPECT_NE(0, rows[1][probedByteOff] & probedMask);
    EXPECT_GT(reader->releaseLoadedChunks(), 0);
  }
  store->consume(ranges[0]);
  store->consume(ranges[1]);
}

TEST_F(BmJoinStoreTest, RangeCanBulkReadAdmission) {
  constexpr uint64_t kCapacity = 8ULL << 20;
  memory::MemoryManager::Options options;
  options.useMemoryPoolForGluten = false;
  memory::MemoryManager manager(options);
  auto root = manager.addRootPool(
      "bm-range-can-bulk-read", kCapacity, memory::MemoryReclaimer::create());
  memory::bm::BufferManagerConfig config;
  config.poolName = root->name();
  config.spillStoreConfig.fileAllocatorConfig =
      memory::bm::test::ValidConfigWithDirectory(
          memory::bm::test::UniqueTempDir(root->name()));
  auto bm = memory::bm::BufferManager::Create(*root, std::move(config));
  auto store = Store::create(
      {BIGINT(), VARCHAR()}, {false, false}, 1, root, bm, 1024, 1024);
  store->preparePartitions({0, 0});
  std::vector<int64_t> values(200);
  std::iota(values.begin(), values.end(), 0);
  store->appendBatch(0, input(values));
  auto parents = store->spillAll();
  const auto segment = parents[0].segments()[0];
  auto draft = store->prepareRanges(
      parents[0], {{{segment, 0, 100}}, {{segment, 100, 100}}});
  auto ranges = draft.descriptors();
  store->commitRanges(std::move(draft));
  ASSERT_EQ(2, ranges.size());

  EXPECT_TRUE(ranges[0].canBulkRead());
  auto pressurePool = root->addLeafChild("pressure");
  {
    auto pressure = memory::bm::IoBuffer::allocateFromPool(
        pressurePool.get(), kCapacity - (1024));
    EXPECT_FALSE(ranges[0].canBulkRead());
  }
  EXPECT_TRUE(ranges[0].canBulkRead());

  store->consume(ranges[0]);
  store->consume(ranges[1]);
}

TEST_F(BmJoinStoreTest, TakeResidentRowsFastPathZeroIoAndGuards) {
  auto store = makeStore();
  store->preparePartitions({0, 1});
  store->appendBatch(1, input({20, 21}));
  store->appendBatch(0, input({10}));
  auto descriptors = store->finalizeRetainingPins();
  ASSERT_EQ(2, descriptors.size());
  EXPECT_TRUE(store->canUseAppendedRows());

  const auto before = bufferManager_->stats();
  auto rows = flattenSpans(store->takeResidentRows());
  const auto after = bufferManager_->stats();
  ASSERT_EQ(3, rows.size());
  EXPECT_EQ(before.spillReadCount, after.spillReadCount);
  EXPECT_EQ(before.spillWriteCount, after.spillWriteCount);
  EXPECT_EQ(before.pinnedResidentBytes, after.pinnedResidentBytes);

  auto keys = BaseVector::create(BIGINT(), 3, pool());
  std::vector<const char*> constRows(rows.begin(), rows.end());
  store->sharedContainer()->extractColumnResident(
      constRows.data(), 3, 0, keys, true);
  EXPECT_EQ(10, keys->asFlatVector<int64_t>()->valueAt(0));
  EXPECT_EQ(20, keys->asFlatVector<int64_t>()->valueAt(1));
  EXPECT_EQ(21, keys->asFlatVector<int64_t>()->valueAt(2));

  EXPECT_FALSE(store->canUseAppendedRows());
  EXPECT_THROW(store->takeResidentRows(), BoltRuntimeError);

  for (const auto& d : descriptors) {
    store->consume(d);
  }
}

TEST_F(BmJoinStoreTest, CanBulkReadRespectsAdmissionMultiplier) {
  constexpr uint64_t kCapacity = 20ULL << 20;
  memory::MemoryManager::Options options;
  options.useMemoryPoolForGluten = false;
  memory::MemoryManager manager(options);
  auto root = manager.addRootPool(
      "bm-can-bulk-read-multiplier",
      kCapacity,
      memory::MemoryReclaimer::create());
  memory::bm::BufferManagerConfig config;
  config.poolName = root->name();
  config.spillStoreConfig.fileAllocatorConfig =
      memory::bm::test::ValidConfigWithDirectory(
          memory::bm::test::UniqueTempDir(root->name()));
  config.spillStoreConfig.fileAllocatorConfig.file_size_limit_bytes = 64 << 20;
  auto bm = memory::bm::BufferManager::Create(*root, std::move(config));
  auto store = Store::create(
      {BIGINT(), VARCHAR()}, {false, false}, 1, root, bm, 1 << 20, 1 << 20);
  store->preparePartitions({0, 0});
  // Write 9 rows each with a ~900 KiB string so all 9 rows pack into 1 chunk
  // of 1 MiB row + 9 MiB heap = 10 MiB total capacity.
  for (int i = 0; i < 9; ++i) {
    store->appendBatch(
        0,
        makeRowVector({
            makeFlatVector<int64_t>({i}),
            makeFlatVector<std::string>({std::string(900 * 1024, 'a' + i)}),
        }));
  }
  auto parents = store->spillAll();
  ASSERT_EQ(1, parents.size());
  ASSERT_EQ(1, parents[0].segments().size());
  uint64_t totalCapacity = 0;
  for (const auto& chunk : parents[0].chunkInfos()) {
    totalCapacity += chunk.capacityBytes;
  }
  ASSERT_EQ(10ULL << 20, totalCapacity);

  // Under 20 MiB cap: multiplier=2 requires 20 MiB rounded to 24 MiB (false),
  // multiplier=1 requires 10 MiB rounded to 16 MiB (true).
  EXPECT_FALSE(parents[0].canBulkRead());
  EXPECT_FALSE(parents[0].canBulkRead(2));
  EXPECT_TRUE(parents[0].canBulkRead(1));

  // Verify the same contract on a kRange descriptor touching that 10 MiB chunk.
  const auto seg = parents[0].segments()[0];
  auto draft = store->prepareRanges(parents[0], {{{seg, 0, 5}}, {{seg, 5, 4}}});
  auto ranges = draft.descriptors();
  store->commitRanges(std::move(draft));
  ASSERT_EQ(2, ranges.size());
  EXPECT_FALSE(ranges[0].canBulkRead());
  EXPECT_FALSE(ranges[0].canBulkRead(2));
  EXPECT_TRUE(ranges[0].canBulkRead(1));
  store->consume(ranges[0]);
  store->consume(ranges[1]);
}

TEST_F(
    BmJoinStoreTest,
    ConsumeRangeReleasesExclusiveDirtyChunksWithoutRespill) {
  auto store = makeNumericStore();
  store->preparePartitions({0, 0});
  store->appendBatch(0, numericInput({10, 11}));
  store->spill(0);
  store->appendBatch(0, numericInput({20, 21}));
  auto parents = store->spillAll();
  ASSERT_EQ(1, parents.size());
  ASSERT_EQ(2, parents[0].segments().size());

  const auto seg0 = parents[0].segments()[0];
  const auto seg1 = parents[0].segments()[1];
  auto draft =
      store->prepareRanges(parents[0], {{{seg0, 0, 2}}, {{seg1, 0, 2}}});
  auto ranges = draft.descriptors();
  store->commitRanges(std::move(draft));
  ASSERT_EQ(2, ranges.size());

  {
    auto reader = ranges[0].openBulkRead();
    auto rows = flattenSpans(reader->loadMutableRows());
    ASSERT_EQ(2, rows.size());
    EXPECT_GT(reader->releaseLoadedChunks(), 0);
  }

  const auto writesBeforeConsume = bufferManager_->stats().spillWriteCount;
  store->consume(ranges[0]);
  EXPECT_EQ(writesBeforeConsume, bufferManager_->stats().spillWriteCount);
  EXPECT_EQ(0, bufferManager_->stats().unpinnedResidentBytes);
  EXPECT_EQ(0, store->allocationPool()->usedBytes());
  EXPECT_FALSE(parents[0].consumed());

  {
    auto reader = ranges[1].openBulkRead();
    auto mutableRows = flattenSpans(reader->loadMutableRows());
    ASSERT_EQ(2, mutableRows.size());
    std::vector<const char*> rows(mutableRows.begin(), mutableRows.end());
    auto values = BaseVector::create(BIGINT(), 2, pool());
    reader->extractColumn({rows.data(), rows.size()}, 0, values);
    EXPECT_EQ(20, values->asFlatVector<int64_t>()->valueAt(0));
    EXPECT_EQ(21, values->asFlatVector<int64_t>()->valueAt(1));
    EXPECT_GT(reader->releaseLoadedChunks(), 0);
  }

  store->consume(ranges[1]);
  EXPECT_TRUE(parents[0].consumed());
  EXPECT_EQ(0, bufferManager_->stats().liveBlocks);
}

TEST_F(
    BmJoinStoreTest,
    AppendBatchesCountsHotChunkBoundaryCrossingsAndExactFullChunk) {
  constexpr uint32_t kRowBlockSize = 1024;
  auto store = Store::create(
      {BIGINT()},
      {false},
      1,
      root_,
      bufferManager_,
      kRowBlockSize,
      kRowBlockSize);
  store->preparePartitions({0, 2});
  const uint32_t rowSize = store->sharedContainer()->rowSize();
  const uint64_t rowsPerChunk = kRowBlockSize / rowSize;
  ASSERT_GE(rowsPerChunk, 2);

  auto makeIntBatch = [&](int64_t base, vector_size_t count) {
    std::vector<int64_t> keys(count);
    std::iota(keys.begin(), keys.end(), base);
    return makeRowVector({makeFlatVector<int64_t>(keys)});
  };

  // Fill P0 to an exact chunk boundary (modRows == 0), and P1/P2 to one row
  // short of a chunk boundary.
  store->appendBatch(0, makeIntBatch(0, rowsPerChunk));
  store->appendBatch(1, makeIntBatch(1000, rowsPerChunk - 1));
  store->appendBatch(2, makeIntBatch(2000, rowsPerChunk - 1));
  EXPECT_EQ(
      0,
      store->sharedContainer()->activeSegmentNextRowNumber(0) % rowsPerChunk);

  const uint64_t beforeEst = store->appendStats().estimatedBytes;
  auto b0 = makeIntBatch(3000, 2);
  auto b1 = makeIntBatch(4000, 2);
  auto b2 = makeIntBatch(5000, 2);
  const std::array<Store::PartitionBatch, 3> batches{{
      {0, b0, {}},
      {1, b1, {}},
      {2, b2, {}},
  }};
  store->appendBatches(batches);
  const uint64_t deltaEst = store->appendStats().estimatedBytes - beforeEst;
  // All 3 hot partitions cross into a new 1024-byte row block simultaneously.
  EXPECT_GE(deltaEst, 3 * kRowBlockSize);

  auto parts = store->spillAll();
  EXPECT_EQ(rowsPerChunk + 2, parts[0].numRows());
  EXPECT_EQ(rowsPerChunk + 1, parts[1].numRows());
  EXPECT_EQ(rowsPerChunk + 1, parts[2].numRows());
  for (const auto& p : parts) {
    store->consume(p);
  }
}

TEST_F(
    BmJoinStoreTest,
    SplitRangePropagatesRootOwnershipLastRangeAndChunkRefCounts) {
  auto store = makeNumericStore();
  store->preparePartitions({0, 0});
  std::vector<int64_t> values(400);
  std::iota(values.begin(), values.end(), 0);
  store->appendBatch(0, numericInput(values));
  auto parents = store->spillAll();
  ASSERT_EQ(1, parents.size());
  ASSERT_GE(parents[0].chunkInfos().size(), 3);
  const auto& chunks = parents[0].chunkInfos();
  const auto rootId = parents[0].id();

  // Create initial 2 ranges: [chunk0], [chunk1..end].
  std::vector<SegmentRowRange> tailRanges;
  for (size_t i = 1; i < chunks.size(); ++i) {
    tailRanges.push_back(chunks[i].rows);
  }
  auto draft0 =
      store->prepareRanges(parents[0], {{chunks[0].rows}, tailRanges});
  auto topRanges = draft0.descriptors();
  store->commitRanges(std::move(draft0));
  ASSERT_EQ(2, topRanges.size());
  EXPECT_EQ(rootId, topRanges[0].parentId());
  EXPECT_FALSE(topRanges[0].isLastRange());
  EXPECT_EQ(rootId, topRanges[1].parentId());
  EXPECT_TRUE(topRanges[1].isLastRange());

  // Split non-last range [chunk0] in half, verify abort leaves it intact.
  const auto c0 = chunks[0].rows;
  ASSERT_GT(c0.count, 2);
  const RowNumber mid0 = c0.count / 2;
  {
    auto abortedDraft = store->prepareSplitRange(
        topRanges[0],
        {{{c0.segment, c0.begin, mid0}},
         {{c0.segment,
           static_cast<RowNumber>(c0.begin + mid0),
           static_cast<RowNumber>(c0.count - mid0)}}});
    store->abortRanges(std::move(abortedDraft));
  }
  EXPECT_FALSE(topRanges[0].consumed());

  // Commit split of non-last range: neither child becomes lastRange.
  auto split0Draft = store->prepareSplitRange(
      topRanges[0],
      {{{c0.segment, c0.begin, mid0}},
       {{c0.segment,
         static_cast<RowNumber>(c0.begin + mid0),
         static_cast<RowNumber>(c0.count - mid0)}}});
  auto sub0 = split0Draft.descriptors();
  store->commitRanges(std::move(split0Draft));
  EXPECT_TRUE(topRanges[0].consumed());
  ASSERT_EQ(2, sub0.size());
  EXPECT_EQ(rootId, sub0[0].parentId());
  EXPECT_EQ(rootId, sub0[1].parentId());
  EXPECT_FALSE(sub0[0].isLastRange());
  EXPECT_FALSE(sub0[1].isLastRange());

  // Split last range [chunk1..end] into [chunk1], [chunk2..end].
  std::vector<SegmentRowRange> tail2;
  for (size_t i = 2; i < chunks.size(); ++i) {
    tail2.push_back(chunks[i].rows);
  }
  auto split1Draft =
      store->prepareSplitRange(topRanges[1], {{chunks[1].rows}, tail2});
  auto sub1 = split1Draft.descriptors();
  store->commitRanges(std::move(split1Draft));
  EXPECT_TRUE(topRanges[1].consumed());
  ASSERT_EQ(2, sub1.size());
  EXPECT_EQ(rootId, sub1[0].parentId());
  EXPECT_EQ(rootId, sub1[1].parentId());
  EXPECT_FALSE(sub1[0].isLastRange());
  EXPECT_TRUE(sub1[1].isLastRange());

  // Recursively split sub1[0] ([chunk1]) and verify shared chunk lifetime.
  const auto c1 = chunks[1].rows;
  ASSERT_GT(c1.count, 2);
  const RowNumber mid1 = c1.count / 2;
  auto splitRecDraft = store->prepareSplitRange(
      sub1[0],
      {{{c1.segment, c1.begin, mid1}},
       {{c1.segment,
         static_cast<RowNumber>(c1.begin + mid1),
         static_cast<RowNumber>(c1.count - mid1)}}});
  auto sub1Rec = splitRecDraft.descriptors();
  store->commitRanges(std::move(splitRecDraft));
  EXPECT_TRUE(sub1[0].consumed());
  EXPECT_FALSE(sub1Rec[0].isLastRange());
  EXPECT_FALSE(sub1Rec[1].isLastRange());

  // Consuming all sub-ranges releases root only on the final range.
  store->consume(sub0[0]);
  EXPECT_FALSE(parents[0].consumed());
  store->consume(sub0[1]);
  EXPECT_FALSE(parents[0].consumed());
  store->consume(sub1Rec[0]);
  EXPECT_FALSE(parents[0].consumed());
  store->consume(sub1Rec[1]);
  EXPECT_FALSE(parents[0].consumed());
  store->consume(sub1[1]);
  EXPECT_TRUE(parents[0].consumed());
  EXPECT_EQ(0, bufferManager_->stats().liveBlocks);
}

} // namespace
} // namespace bytedance::bolt::exec::bm
