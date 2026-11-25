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

#include "bolt/common/memory/bm/SpillWriteSession.h"

#include "bolt/common/memory/Memory.h"
#include "bolt/common/memory/bm/BlockMemory.h"
#include "bolt/common/memory/bm/BufferManager.h"
#include "bolt/common/memory/bm/BufferManagerStats.h"
#include "bolt/common/memory/bm/SpillStore.h"
#include "bolt/common/memory/bm/compress/CompressionConfig.h"
#include "bolt/common/memory/bm/compress/CompressionRecord.h"
#include "bolt/common/memory/bm/file/tests/FileSegmentAllocatorTestUtil.h"
#include "bolt/common/memory/bm/io/IoBuffer.h"

#include <fmt/format.h>
#include <folly/ScopeGuard.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <future>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace bytedance::bolt::memory::bm {
namespace {

class SpillWriteSessionTest : public testing::Test {
 protected:
  void SetUp() override {
    root_ = manager_.addRootPool(
        fmt::format(
            "bm-spill-session-root-{}",
            testing::UnitTest::GetInstance()->current_test_info()->name()),
        kMaxMemory,
        MemoryReclaimer::create());
  }

  void TearDown() override {
    for (const auto& dir : tempDirs_) {
      std::error_code error;
      std::filesystem::remove_all(dir, error);
    }
  }

  std::shared_ptr<BufferManager> makeBufferManager(
      const std::string& name,
      uint32_t maxInflight = 128,
      compress::CompressionKind compressionKind =
          compress::CompressionKind::kZstdFrame,
      size_t minCompressBytes = 1) {
    const auto directory =
        test::UniqueTempDir(fmt::format("bolt-bm-spill-session-{}", name));
    std::filesystem::remove_all(directory);
    tempDirs_.push_back(directory);

    BufferManagerConfig config;
    config.poolName = fmt::format("bm-session-{}", name);
    config.maxReclaimWriteInflight = maxInflight;
    config.spillStoreConfig.fileAllocatorConfig =
        test::ValidConfigWithDirectory(directory);
    config.spillStoreConfig.compressionConfig.kind = compressionKind;
    config.spillStoreConfig.compressionConfig.minCompressBytes =
        minCompressBytes;
    return BufferManager::Create(*root_, std::move(config));
  }

  MemoryManager manager_;
  std::shared_ptr<MemoryPool> root_;
  std::vector<std::string> tempDirs_;
};

bool isIoUringUnavailable(const std::exception& e) {
  const std::string message = e.what();
  return message.find("io_uring_queue_init failed") != std::string::npos ||
      message.find("IO_URING_SUPPORTED") != std::string::npos;
}

struct ThreadJoiner {
  std::thread thread;

  ~ThreadJoiner() {
    if (thread.joinable()) {
      thread.join();
    }
  }
};

std::vector<char> makePattern(size_t size, uint8_t seed) {
  std::vector<char> data(size);
  for (size_t i = 0; i < size; ++i) {
    data[i] = static_cast<char>((seed + i * 31) & 0x7f);
  }
  return data;
}

class TrackingSegmentAllocator : public FileSegmentAllocator {
 public:
  FileAllocateResult Allocate(int64_t size) override {
    FileAllocateResult result;
    result.segment.fd = -1;
    result.segment.offset = 0;
    result.segment.requested_size = static_cast<size_t>(size);
    result.segment.allocated_size = static_cast<size_t>(size);
    return result;
  }

  FileFreeResult Free(const FileSegment&) override {
    freed.store(true);
    return FileFreeResult{};
  }

  std::atomic<bool> freed{false};
};

SpillWriteMetadata makeTestWriteMetadata(uint64_t bytes) {
  SpillWriteMetadata metadata;
  metadata.rawBytes = bytes;
  metadata.physicalBytes = bytes;
  return metadata;
}

std::optional<BufferManagerTagStats> findTag(
    const std::vector<BufferManagerTagStats>& tags,
    MemoryTag tag) {
  for (const auto& entry : tags) {
    if (entry.tag == tag) {
      return entry;
    }
  }
  return std::nullopt;
}

} // namespace

TEST_F(SpillWriteSessionTest, DirectSpanWriteReusesCallerBufferAndRoundTrips) {
#ifndef IO_URING_SUPPORTED
  GTEST_SKIP() << "Requires IO_URING_SUPPORTED";
#endif
  auto bm = makeBufferManager("reuse-roundtrip");
  auto leafPool = bm->addOperatorPool("radix-sort-op");

  const std::vector<size_t> sizes{3 * 1024, 5 * 1024, 11 * 1024};
  const std::vector<std::vector<char>> expected{
      makePattern(sizes[0], 1),
      makePattern(sizes[1], 7),
      makePattern(sizes[2], 19),
  };

  std::vector<char> callerBuffer(16 * 1024, 0);
  std::vector<std::shared_ptr<BlockHandle>> blocks;

  try {
    auto session = bm->OpenSpillWriter(MemoryTag::kSort, leafPool);
    EXPECT_TRUE(session.valid());
    EXPECT_FALSE(session.finished());

    for (size_t i = 0; i < expected.size(); ++i) {
      std::memcpy(callerBuffer.data(), expected[i].data(), expected[i].size());
      session.WriteBlock(
          std::span<const char>(callerBuffer.data(), expected[i].size()));
      // Overwrite immediately to verify WriteBlock consumed the input
      // synchronously.
      std::fill(callerBuffer.begin(), callerBuffer.end(), '\x5a');
      EXPECT_EQ(0, leafPool->usedBytes());
    }
    blocks = session.Finish();
    EXPECT_TRUE(session.finished());
    EXPECT_EQ(0, session.pendingCount());
    const auto sessionStats = session.stats();
    EXPECT_EQ(3, sessionStats.writeCount);
    EXPECT_EQ(sizes[0] + sizes[1] + sizes[2], sessionStats.logicalBytes);
    EXPECT_GT(sessionStats.physicalBytes, 0);
  } catch (const std::exception& e) {
    if (isIoUringUnavailable(e)) {
      GTEST_SKIP() << e.what();
    }
    throw;
  }

  ASSERT_EQ(expected.size(), blocks.size());
  EXPECT_EQ(0, leafPool->usedBytes());
  for (size_t i = 0; i < blocks.size(); ++i) {
    EXPECT_EQ(sizes[i], blocks[i]->size());
    EXPECT_EQ(MemoryTag::kSort, blocks[i]->tag());
    EXPECT_TRUE(bm->IsSpilled(blocks[i]));
    EXPECT_TRUE(bm->HasSpillBacking(blocks[i]));
    EXPECT_FALSE(bm->IsDirty(blocks[i]));
  }

  const uint64_t totalBytes = sizes[0] + sizes[1] + sizes[2];
  auto stats = bm->stats();
  EXPECT_EQ(3, stats.allocatedBlocks);
  EXPECT_EQ(3, stats.liveBlocks);
  EXPECT_EQ(0, stats.pinnedResidentBytes);
  EXPECT_EQ(0, stats.unpinnedResidentBytes);
  EXPECT_EQ(totalBytes, stats.spilledBytes);
  EXPECT_EQ(0, stats.spillingBytes);
  EXPECT_EQ(0, stats.reclaimedBytes);
  EXPECT_EQ(3, stats.spillWriteCount);
  EXPECT_EQ(totalBytes, stats.spillWriteBytes);
  const auto sortStats = findTag(bm->tagStats(), MemoryTag::kSort);
  ASSERT_TRUE(sortStats.has_value());
  EXPECT_EQ(0, sortStats->reclaimedBytes);
  EXPECT_EQ(totalBytes, sortStats->spilledBytes);
  EXPECT_EQ(3, sortStats->spillWriteCount);

  auto handles = bm->BatchPin(
      std::span<const std::shared_ptr<BlockHandle>>(blocks.data(), 1));
  {
    std::array<std::shared_ptr<BlockHandle>, 1> prefetchSecond{blocks[1]};
    bm->Prefetch(prefetchSecond);
  }

  for (size_t i = 0; i < blocks.size(); ++i) {
    BufferHandle active = i == 0 ? std::move(handles[0]) : bm->Pin(blocks[i]);
    ASSERT_TRUE(active.valid());
    EXPECT_EQ(0, std::memcmp(active.Ptr(), expected[i].data(), sizes[i]));
    blocks[i].reset();
    active = BufferHandle{};
    if (i + 2 < blocks.size()) {
      std::array<std::shared_ptr<BlockHandle>, 1> nextPrefetch{blocks[i + 2]};
      bm->Prefetch(nextPrefetch);
    }
  }

  stats = bm->stats();
  EXPECT_EQ(0, stats.liveBlocks);
  EXPECT_EQ(0, stats.spilledBytes);
  EXPECT_EQ(0, stats.pinnedResidentBytes);
  EXPECT_EQ(0, stats.unpinnedResidentBytes);
  EXPECT_EQ(0, leafPool->usedBytes());
}

TEST_F(
    SpillWriteSessionTest,
    WindowedSubmissionAndHarvestExceedingMaxInflight) {
#ifndef IO_URING_SUPPORTED
  GTEST_SKIP() << "Requires IO_URING_SUPPORTED";
#endif
  auto bm = makeBufferManager("windowed", 2);
  auto leafPool = bm->addOperatorPool("radix-sort-windowed");

  std::vector<std::vector<char>> expected;
  std::vector<std::shared_ptr<BlockHandle>> blocks;
  try {
    auto session = bm->OpenSpillWriter(MemoryTag::kSort, leafPool);
    for (size_t i = 0; i < 8; ++i) {
      auto pattern = makePattern(2048 + i * 1024, static_cast<uint8_t>(i + 3));
      expected.push_back(pattern);
      session.WriteBlock(pattern);
      EXPECT_LE(session.pendingCount(), 2U);
    }
    blocks = session.Finish();
  } catch (const std::exception& e) {
    if (isIoUringUnavailable(e)) {
      GTEST_SKIP() << e.what();
    }
    throw;
  }

  ASSERT_EQ(8U, blocks.size());
  EXPECT_EQ(8U, bm->stats().spillWriteCount);
  for (size_t i = 0; i < blocks.size(); ++i) {
    EXPECT_TRUE(bm->IsSpilled(blocks[i]));
    auto handle = bm->Pin(blocks[i]);
    EXPECT_EQ(
        0, std::memcmp(handle.Ptr(), expected[i].data(), expected[i].size()));
    blocks[i].reset();
  }
  EXPECT_EQ(0, bm->stats().liveBlocks);
}

TEST_F(SpillWriteSessionTest, EmptySessionFinishMoveAndValidation) {
  auto bm = makeBufferManager("validation");
  auto otherBm = makeBufferManager("validation-other");
  auto leafPool = bm->addOperatorPool("valid-leaf");
  auto foreignPool = otherBm->addOperatorPool("foreign-leaf");

  std::shared_ptr<MemoryPool> nullPool;
  EXPECT_THROW(
      (void)bm->OpenSpillWriter(MemoryTag::kSort, nullPool), std::exception);
  EXPECT_THROW(
      (void)bm->OpenSpillWriter(MemoryTag::kSort, foreignPool), std::exception);

  auto session = bm->OpenSpillWriter(MemoryTag::kSort, leafPool);
  EXPECT_TRUE(session.Finish().empty());
  EXPECT_TRUE(session.finished());
  EXPECT_EQ(0, session.stats().writeCount);
  EXPECT_EQ(0, session.stats().logicalBytes);
  EXPECT_EQ(0, session.stats().physicalBytes);
  EXPECT_THROW((void)session.Finish(), std::exception);

  std::array<char, 8> payload{};
  EXPECT_THROW(session.WriteBlock(payload), std::exception);

  auto movedTo = bm->OpenSpillWriter(MemoryTag::kSort, leafPool);
  SpillWriteSession moveConstructed{std::move(movedTo)};
  EXPECT_FALSE(movedTo.valid());
  EXPECT_EQ(0, movedTo.stats().writeCount);
  EXPECT_EQ(0, movedTo.stats().logicalBytes);
  EXPECT_EQ(0, movedTo.stats().physicalBytes);
  EXPECT_TRUE(moveConstructed.valid());

  SpillWriteSession moveAssigned;
  EXPECT_FALSE(moveAssigned.valid());
  moveAssigned = std::move(moveConstructed);
  EXPECT_FALSE(moveConstructed.valid());
  EXPECT_TRUE(moveAssigned.valid());

  EXPECT_THROW(moveConstructed.WriteBlock(payload), std::exception);
  EXPECT_THROW((void)moveConstructed.Finish(), std::exception);
  EXPECT_THROW(
      moveAssigned.WriteBlock(std::span<const char>{}), std::exception);
  auto invalidDescriptor =
      std::make_shared<const BlockDescriptor>(BlockDescriptor{
          .schemaKind = BlockSchemaKind::kFixedRow,
          .elementCount = 100,
          .schema = FixedRowBlockSchema{.rowStride = 16, .fields = {}},
      });
  EXPECT_THROW(
      moveAssigned.WriteBlock(payload, invalidDescriptor), std::exception);
  EXPECT_TRUE(moveAssigned.Finish().empty());
  EXPECT_EQ(0, bm->stats().liveBlocks);
}

TEST_F(SpillWriteSessionTest, DestructorDrainsPendingWritesWithoutFinish) {
  auto bm = makeBufferManager("dtor-drain");
  auto leafPool = bm->addOperatorPool("dtor-drain-leaf");

  std::vector<char> scratch(4096, 'd');
  auto allocator = std::make_shared<TrackingSegmentAllocator>();
  std::atomic<bool> ioResultBufferReleased{false};
  std::atomic<bool> fulfillStarted{false};
  std::atomic<bool> observedSegmentFreedBeforeFulfill{false};
  std::promise<IoResult> promise;
  auto future = promise.get_future();
  ThreadJoiner joiner;

  {
    auto session = SpillWriteSession::testingCreate(
        bm,
        MemoryTag::kSort,
        leafPool,
        2,
        IoPriority::Medium,
        [&](std::span<const char> data,
            IoPriority,
            const std::shared_ptr<const BlockDescriptor>&) {
          return SpillWriteFuture{
              std::move(future),
              ManagedFileSegment{
                  allocator->Allocate(data.size()).segment, allocator},
              makeTestWriteMetadata(data.size())};
        });
    std::vector<char> input(4096, 'x');
    session.WriteBlock(input);
    EXPECT_EQ(4096, bm->stats().spillingBytes);
    joiner.thread = std::thread([promise = std::move(promise),
                                 allocator,
                                 &scratch,
                                 &fulfillStarted,
                                 &observedSegmentFreedBeforeFulfill,
                                 &ioResultBufferReleased]() mutable {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      observedSegmentFreedBeforeFulfill.store(allocator->freed.load());
      fulfillStarted.store(true);
      IoResult result{scratch.size()};
      result.buffer = IoBuffer::fromOwned(
          scratch.data(),
          scratch.size(),
          0,
          scratch.size(),
          [&ioResultBufferReleased](char*) noexcept {
            ioResultBufferReleased.store(true);
          });
      promise.set_value(std::move(result));
    });
  }

  EXPECT_TRUE(fulfillStarted.load());
  EXPECT_FALSE(observedSegmentFreedBeforeFulfill.load());
  EXPECT_TRUE(allocator->freed.load());
  EXPECT_TRUE(ioResultBufferReleased.load());
  EXPECT_EQ(0, bm->stats().liveBlocks);
  EXPECT_EQ(0, bm->stats().spillingBytes);
  EXPECT_EQ(0, bm->stats().spilledBytes);
}

TEST_F(SpillWriteSessionTest, SubmitAndHarvestFailuresDrainInflightWrites) {
  // Case A: submit failure on the second block drains the first in-flight
  // block and drops any tracked state immediately.
  {
    auto bm = makeBufferManager("submit-failure");
    auto leafPool = bm->addOperatorPool("submit-failure-leaf");

    std::vector<char> scratch(4096, 's');
    auto allocator1 = std::make_shared<TrackingSegmentAllocator>();
    std::atomic<bool> ioResultBufferReleased{false};
    std::atomic<bool> fulfillStarted{false};
    std::atomic<bool> observedSegmentFreedBeforeFulfill{false};
    std::promise<void> allowFulfill;
    auto allowFulfillFuture = allowFulfill.get_future();
    std::atomic<bool> allowFulfillSignaled{false};
    const auto signalAllowFulfill = [&]() noexcept {
      if (!allowFulfillSignaled.exchange(true)) {
        allowFulfill.set_value();
      }
    };
    std::promise<IoResult> promise1;
    auto future1 = promise1.get_future();
    ThreadJoiner joiner;

    size_t submitCount = 0;
    auto session = SpillWriteSession::testingCreate(
        bm,
        MemoryTag::kSort,
        leafPool,
        4,
        IoPriority::Medium,
        [&](std::span<const char> data,
            IoPriority,
            const std::shared_ptr<const BlockDescriptor>&) -> SpillWriteFuture {
          if (submitCount++ == 0) {
            return SpillWriteFuture{
                std::move(future1),
                ManagedFileSegment{
                    allocator1->Allocate(data.size()).segment, allocator1},
                makeTestWriteMetadata(data.size())};
          }
          signalAllowFulfill();
          throw std::runtime_error("submit failed");
        });
    SCOPE_EXIT {
      signalAllowFulfill();
    };

    std::vector<char> input(4096, 'a');
    session.WriteBlock(input);
    joiner.thread =
        std::thread([promise1 = std::move(promise1),
                     allowFulfillFuture = std::move(allowFulfillFuture),
                     allocator1,
                     &scratch,
                     &fulfillStarted,
                     &observedSegmentFreedBeforeFulfill,
                     &ioResultBufferReleased]() mutable {
          allowFulfillFuture.wait();
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
          observedSegmentFreedBeforeFulfill.store(allocator1->freed.load());
          fulfillStarted.store(true);
          IoResult result{scratch.size()};
          result.buffer = IoBuffer::fromOwned(
              scratch.data(),
              scratch.size(),
              0,
              scratch.size(),
              [&ioResultBufferReleased](char*) noexcept {
                ioResultBufferReleased.store(true);
              });
          promise1.set_value(std::move(result));
        });
    EXPECT_THROW(session.WriteBlock(input), std::runtime_error);
    EXPECT_TRUE(fulfillStarted.load());
    EXPECT_FALSE(observedSegmentFreedBeforeFulfill.load());
    EXPECT_TRUE(allocator1->freed.load());
    EXPECT_TRUE(ioResultBufferReleased.load());
    EXPECT_EQ(0, bm->stats().liveBlocks);
    EXPECT_EQ(0, bm->stats().spillingBytes);
    EXPECT_EQ(0, bm->stats().spilledBytes);
    EXPECT_THROW(session.WriteBlock(input), std::exception);
    EXPECT_THROW((void)session.Finish(), std::exception);
  }

  // Case B: harvest failure on block 1 drains in-flight block 2 and releases
  // already-completed block 0 immediately.
  {
    auto bm = makeBufferManager("harvest-failure");
    auto leafPool = bm->addOperatorPool("harvest-failure-leaf");

    std::vector<char> scratch0(4096, 'c');
    std::vector<char> scratch2(4096, 'h');
    auto allocator0 = std::make_shared<TrackingSegmentAllocator>();
    auto allocator1 = std::make_shared<TrackingSegmentAllocator>();
    auto allocator2 = std::make_shared<TrackingSegmentAllocator>();
    std::atomic<bool> ioResultBufferReleased{false};
    std::atomic<bool> fulfillStarted{false};
    std::atomic<bool> observedSegment2FreedBeforeFulfill{false};
    std::promise<IoResult> promise0;
    std::promise<IoResult> promise1;
    std::promise<IoResult> promise2;
    auto future0 = promise0.get_future();
    auto future1 = promise1.get_future();
    auto future2 = promise2.get_future();
    ThreadJoiner joiner;

    size_t submitCount = 0;
    auto session = SpillWriteSession::testingCreate(
        bm,
        MemoryTag::kSort,
        leafPool,
        4,
        IoPriority::Medium,
        [&](std::span<const char> data,
            IoPriority,
            const std::shared_ptr<const BlockDescriptor>&) {
          const size_t idx = submitCount++;
          if (idx == 0) {
            return SpillWriteFuture{
                std::move(future0),
                ManagedFileSegment{
                    allocator0->Allocate(data.size()).segment, allocator0},
                makeTestWriteMetadata(data.size())};
          }
          if (idx == 1) {
            return SpillWriteFuture{
                std::move(future1),
                ManagedFileSegment{
                    allocator1->Allocate(data.size()).segment, allocator1},
                makeTestWriteMetadata(data.size())};
          }
          return SpillWriteFuture{
              std::move(future2),
              ManagedFileSegment{
                  allocator2->Allocate(data.size()).segment, allocator2},
              makeTestWriteMetadata(data.size())};
        });

    std::vector<char> input(4096, 'b');
    session.WriteBlock(input);
    session.WriteBlock(input);
    session.WriteBlock(input);
    {
      IoResult okResult{scratch0.size()};
      okResult.buffer = IoBuffer::fromOwned(
          scratch0.data(),
          scratch0.size(),
          0,
          scratch0.size(),
          [](char*) noexcept {});
      promise0.set_value(std::move(okResult));
    }
    promise1.set_value(IoResult{0, IoErrorCode::BackendIoError, EIO});
    joiner.thread = std::thread([promise2 = std::move(promise2),
                                 allocator2,
                                 &scratch2,
                                 &fulfillStarted,
                                 &observedSegment2FreedBeforeFulfill,
                                 &ioResultBufferReleased]() mutable {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      observedSegment2FreedBeforeFulfill.store(allocator2->freed.load());
      fulfillStarted.store(true);
      IoResult result{scratch2.size()};
      result.buffer = IoBuffer::fromOwned(
          scratch2.data(),
          scratch2.size(),
          0,
          scratch2.size(),
          [&ioResultBufferReleased](char*) noexcept {
            ioResultBufferReleased.store(true);
          });
      promise2.set_value(std::move(result));
    });
    EXPECT_THROW((void)session.Finish(), std::exception);
    EXPECT_TRUE(fulfillStarted.load());
    EXPECT_FALSE(observedSegment2FreedBeforeFulfill.load());
    EXPECT_TRUE(allocator0->freed.load());
    EXPECT_TRUE(allocator1->freed.load());
    EXPECT_TRUE(allocator2->freed.load());
    EXPECT_TRUE(ioResultBufferReleased.load());
    EXPECT_EQ(1, bm->stats().writeIoFailures);
    EXPECT_EQ(0, bm->stats().liveBlocks);
    EXPECT_EQ(0, bm->stats().spillingBytes);
    EXPECT_EQ(0, bm->stats().spilledBytes);
    EXPECT_THROW(session.WriteBlock(input), std::exception);
    EXPECT_THROW((void)session.Finish(), std::exception);
  }
}

TEST_F(SpillWriteSessionTest, DirectSpillStatsLifecycleNoUnderflow) {
  BufferManagerStatsCollector accounting;
  const auto leaf = root_->addLeafChild("stats-leaf");
  const auto zstdKind = compress::CompressionKind::kZstdFrame;

  // Completed direct spill -> prefetch/read -> unpin -> destroy.
  BlockMemory completed{1, 8192, MemoryTag::kSort};
  completed.allocationPool = leaf;
  completed.state = BlockMemoryState::kSpilling;
  accounting.OnDirectSpillStarted(completed);

  auto stats = accounting.stats();
  EXPECT_EQ(1, stats.allocatedBlocks);
  EXPECT_EQ(1, stats.liveBlocks);
  EXPECT_EQ(8192, stats.spillingBytes);
  EXPECT_EQ(0, stats.unpinnedResidentBytes);

  SpillWriteResult write;
  write.rawBytes = 8192;
  write.physicalBytes = 1024;
  write.compressionTimeUs = 45;
  write.futureWaitTimeUs = 12;
  write.compressed = true;
  write.storedKind = zstdKind;
  accounting.OnDirectSpillCompleted(completed, write);
  completed.state = BlockMemoryState::kSpilled;

  stats = accounting.stats();
  EXPECT_EQ(0, stats.spillingBytes);
  EXPECT_EQ(8192, stats.spilledBytes);
  EXPECT_EQ(0, stats.reclaimedBytes);
  EXPECT_EQ(1, stats.spillWriteCount);
  EXPECT_EQ(8192, stats.spillWriteBytes);
  EXPECT_EQ(1024, stats.spillPhysicalWriteBytes);
  auto sortTag = findTag(accounting.tagStats(), MemoryTag::kSort);
  ASSERT_TRUE(sortTag.has_value());
  EXPECT_EQ(0, sortTag->reclaimedBytes);
  EXPECT_EQ(8192, sortTag->spilledBytes);

  accounting.OnReadSubmitted(completed);
  completed.state = BlockMemoryState::kPrefetching;
  accounting.OnReadFutureConsumed(completed);

  SpillReadResult read;
  read.physicalBytes = 1024;
  read.decompressionTimeUs = 20;
  read.futureWaitTimeUs = 5;
  read.storedKind = zstdKind;
  accounting.OnReadCompleted(completed, read);
  completed.state = BlockMemoryState::kInMemory;
  completed.pinCount = 1;

  accounting.OnResidentUnpinned(completed);
  completed.pinCount = 0;
  accounting.OnBlockMemoryDestroy(completed);

  // Aborted direct spill block destroyed while kSpilling.
  BlockMemory aborted{2, 4096, MemoryTag::kSort};
  aborted.allocationPool = leaf;
  aborted.state = BlockMemoryState::kSpilling;
  accounting.OnDirectSpillStarted(aborted);
  accounting.OnBlockMemoryDestroy(aborted);

  stats = accounting.stats();
  EXPECT_EQ(2, stats.allocatedBlocks);
  EXPECT_EQ(0, stats.liveBlocks);
  EXPECT_EQ(0, stats.pinnedResidentBytes);
  EXPECT_EQ(0, stats.unpinnedResidentBytes);
  EXPECT_EQ(0, stats.spilledBytes);
  EXPECT_EQ(0, stats.prefetchingBytes);
  EXPECT_EQ(0, stats.spillingBytes);
  EXPECT_EQ(0, stats.reclaimedBytes);

  sortTag = findTag(accounting.tagStats(), MemoryTag::kSort);
  ASSERT_TRUE(sortTag.has_value());
  EXPECT_EQ(0, sortTag->liveBlocks);
  EXPECT_EQ(0, sortTag->residentBytes);
  EXPECT_EQ(0, sortTag->spilledBytes);
  EXPECT_EQ(0, sortTag->reclaimedBytes);
}

TEST_F(
    SpillWriteSessionTest,
    SpillWriteFutureDestructorAndMoveAssignDrainBeforeSegmentRelease) {
  // Case 1: unconsumed SpillWriteFuture destructor waits before freeing
  // segment.
  {
    auto allocator = std::make_shared<TrackingSegmentAllocator>();
    const auto allocResult = allocator->Allocate(4096);
    std::atomic<bool> fulfillStarted{false};
    std::atomic<bool> observedFreedBeforeFulfill{false};
    std::promise<IoResult> promise;
    auto future = promise.get_future();
    ThreadJoiner joiner;

    {
      SpillWriteFuture writeFuture{
          std::move(future),
          ManagedFileSegment{allocResult.segment, allocator},
          makeTestWriteMetadata(4096)};
      joiner.thread = std::thread([promise = std::move(promise),
                                   allocator,
                                   &fulfillStarted,
                                   &observedFreedBeforeFulfill]() mutable {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        observedFreedBeforeFulfill.store(allocator->freed.load());
        fulfillStarted.store(true);
        promise.set_value(IoResult{4096});
      });
    }

    EXPECT_TRUE(fulfillStarted.load());
    EXPECT_FALSE(observedFreedBeforeFulfill.load());
    EXPECT_TRUE(allocator->freed.load());
  }

  // Case 2: move-assignment drains previous future before replacing segment.
  {
    auto allocator1 = std::make_shared<TrackingSegmentAllocator>();
    auto allocator2 = std::make_shared<TrackingSegmentAllocator>();
    std::atomic<bool> fulfillStarted{false};
    std::atomic<bool> observedFreed1BeforeFulfill{false};
    std::promise<IoResult> promise1;
    std::promise<IoResult> promise2;
    promise2.set_value(IoResult{4096});
    ThreadJoiner joiner;

    SpillWriteFuture target{
        promise1.get_future(),
        ManagedFileSegment{allocator1->Allocate(4096).segment, allocator1},
        makeTestWriteMetadata(4096)};
    SpillWriteFuture replacement{
        promise2.get_future(),
        ManagedFileSegment{allocator2->Allocate(4096).segment, allocator2},
        makeTestWriteMetadata(4096)};
    joiner.thread = std::thread([promise1 = std::move(promise1),
                                 allocator1,
                                 &fulfillStarted,
                                 &observedFreed1BeforeFulfill]() mutable {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      observedFreed1BeforeFulfill.store(allocator1->freed.load());
      fulfillStarted.store(true);
      promise1.set_value(IoResult{4096});
    });
    target = std::move(replacement);

    EXPECT_TRUE(fulfillStarted.load());
    EXPECT_FALSE(observedFreed1BeforeFulfill.load());
    EXPECT_TRUE(allocator1->freed.load());
    EXPECT_FALSE(allocator2->freed.load());
    EXPECT_TRUE(target.get().ok());
    EXPECT_TRUE(allocator2->freed.load());
  }
}

TEST_F(SpillWriteSessionTest, UncompressedNoneAndBelowThresholdRoundTrip) {
#ifndef IO_URING_SUPPORTED
  GTEST_SKIP() << "Requires IO_URING_SUPPORTED";
#endif
  struct Case {
    std::string name;
    compress::CompressionKind kind;
    size_t minCompressBytes;
    size_t payloadSize;
  };
  const std::vector<Case> cases{
      {"none", compress::CompressionKind::kNone, 1, 32 * 1024},
      {"below-threshold",
       compress::CompressionKind::kZstdFrame,
       256 * 1024,
       8 * 1024},
  };

  for (const auto& testCase : cases) {
    SCOPED_TRACE(testCase.name);
    auto bm = makeBufferManager(
        testCase.name, 128, testCase.kind, testCase.minCompressBytes);
    auto leafPool = bm->addOperatorPool("leaf-" + testCase.name);
    const auto expected = makePattern(testCase.payloadSize, 13);

    std::vector<std::shared_ptr<BlockHandle>> blocks;
    SpillWriteSessionStats sessionStats;
    try {
      auto session = bm->OpenSpillWriter(MemoryTag::kSort, leafPool);
      session.WriteBlock(expected);
      blocks = session.Finish();
      sessionStats = session.stats();
    } catch (const std::exception& e) {
      if (isIoUringUnavailable(e)) {
        GTEST_SKIP() << e.what();
      }
      throw;
    }

    ASSERT_EQ(1U, blocks.size());
    EXPECT_EQ(1U, sessionStats.writeCount);
    EXPECT_EQ(testCase.payloadSize, sessionStats.logicalBytes);
    EXPECT_EQ(
        testCase.payloadSize + compress::SpillRecordHeaderSize(),
        sessionStats.physicalBytes);

    const auto bmStats = bm->stats();
    EXPECT_EQ(1U, bmStats.spillUncompressedBlocks);
    EXPECT_EQ(0U, bmStats.spillCompressedBlocks);
    EXPECT_EQ(sessionStats.physicalBytes, bmStats.spillPhysicalWriteBytes);

    auto pinned = bm->Pin(blocks[0]);
    EXPECT_EQ(0, std::memcmp(pinned.Ptr(), expected.data(), expected.size()));
    blocks.clear();
    pinned = BufferHandle{};
    EXPECT_EQ(0, bm->stats().liveBlocks);
    EXPECT_EQ(0, leafPool->usedBytes());
  }
}

TEST_F(
    SpillWriteSessionTest,
    InterleavedReclaimAndCleanDiscardOfDirectSpillBlocks) {
#ifndef IO_URING_SUPPORTED
  GTEST_SKIP() << "Requires IO_URING_SUPPORTED";
#endif
  auto bm = makeBufferManager("interleaved-reclaim");
  auto leafPool = bm->addOperatorPool("interleaved-leaf");
  const auto expected = makePattern(16 * 1024, 29);

  std::shared_ptr<BlockHandle> residentBlock;
  std::vector<std::shared_ptr<BlockHandle>> directBlocks;
  try {
    auto session = bm->OpenSpillWriter(MemoryTag::kSort, leafPool);
    session.WriteBlock(expected);

    {
      auto resident = bm->Allocate(4096, MemoryTag::kTesting, leafPool);
      std::memset(resident.Ptr(), 0x33, 4096);
      residentBlock = resident.block();
    }
    ASSERT_EQ(4096, bm->Reclaim(4096));
    EXPECT_TRUE(bm->IsSpilled(residentBlock));
    EXPECT_EQ(4096, bm->stats().reclaimedBytes);

    directBlocks = session.Finish();
  } catch (const std::exception& e) {
    if (isIoUringUnavailable(e)) {
      GTEST_SKIP() << e.what();
    }
    throw;
  }

  ASSERT_EQ(1U, directBlocks.size());
  EXPECT_EQ(4096, bm->stats().reclaimedBytes);
  EXPECT_EQ(2U, bm->stats().spillWriteCount);

  {
    auto pinned = bm->Pin(directBlocks[0]);
    EXPECT_EQ(0, std::memcmp(pinned.Ptr(), expected.data(), expected.size()));
  }
  EXPECT_TRUE(bm->HasSpillBacking(directBlocks[0]));
  EXPECT_FALSE(bm->IsDirty(directBlocks[0]));
  EXPECT_EQ(expected.size(), bm->stats().unpinnedResidentBytes);

  EXPECT_EQ(expected.size(), bm->DiscardCleanResidentBlocks(directBlocks));
  EXPECT_TRUE(bm->IsSpilled(directBlocks[0]));
  EXPECT_EQ(0, bm->stats().unpinnedResidentBytes);
  EXPECT_EQ(4096 + expected.size(), bm->stats().reclaimedBytes);
  EXPECT_EQ(2U, bm->stats().spillWriteCount);

  {
    auto repinned = bm->Pin(directBlocks[0]);
    EXPECT_EQ(0, std::memcmp(repinned.Ptr(), expected.data(), expected.size()));
  }
  directBlocks.clear();
  residentBlock.reset();
  EXPECT_EQ(0, bm->stats().liveBlocks);
  EXPECT_EQ(0, leafPool->usedBytes());
}

TEST_F(
    SpillWriteSessionTest,
    SessionKeepsBufferManagerAliveThroughFinishAndReadback) {
#ifndef IO_URING_SUPPORTED
  GTEST_SKIP() << "Requires IO_URING_SUPPORTED";
#endif
  auto bm = makeBufferManager("strong-ref-finish");
  auto leafPool = bm->addOperatorPool("strong-ref-finish-leaf");
  const auto expected = makePattern(16 * 1024, 37);

  std::weak_ptr<BufferManager> weakBm = bm;
  SpillWriteSession session;
  std::vector<std::shared_ptr<BlockHandle>> handles;
  try {
    session = bm->OpenSpillWriter(MemoryTag::kSort, leafPool);
    session.WriteBlock(expected);
    leafPool.reset();
    bm.reset();
    EXPECT_FALSE(weakBm.expired());

    handles = session.Finish();
    ASSERT_EQ(1U, handles.size());

    {
      auto lockedBm = weakBm.lock();
      ASSERT_NE(nullptr, lockedBm);
      auto pinned = lockedBm->Pin(handles[0]);
      EXPECT_EQ(0, std::memcmp(pinned.Ptr(), expected.data(), expected.size()));
    }
  } catch (const std::exception& e) {
    if (isIoUringUnavailable(e)) {
      GTEST_SKIP() << e.what();
    }
    throw;
  }

  // Returned handles follow BM's existing rule: release handles before
  // dropping the last owner of BufferManager (the session).
  handles.clear();
  EXPECT_FALSE(weakBm.expired());
  session = SpillWriteSession{};
  EXPECT_TRUE(weakBm.expired());
}

TEST_F(
    SpillWriteSessionTest,
    DestructorDrainsInflightWriteAfterCallerDropsBufferManager) {
  // Subcase 1: deterministic mock I/O verifying BufferManager and its
  // FileSegmentAllocator remain alive until ~SpillWriteSession() finishes
  // draining in-flight writes, then expire cleanly.
  {
    auto bm = makeBufferManager("strong-ref-dtor-mock");
    auto leafPool = bm->addOperatorPool("strong-ref-dtor-mock-leaf");
    std::weak_ptr<BufferManager> weakBm = bm;

    std::vector<char> scratch(4096, 'm');
    auto allocator = std::make_shared<TrackingSegmentAllocator>();
    std::atomic<bool> fulfillStarted{false};
    std::atomic<bool> observedBmExpiredBeforeFulfill{false};
    std::atomic<bool> observedSegmentFreedBeforeFulfill{false};
    std::promise<IoResult> promise;
    auto future = promise.get_future();
    ThreadJoiner joiner;

    {
      auto session = SpillWriteSession::testingCreate(
          bm,
          MemoryTag::kSort,
          leafPool,
          2,
          IoPriority::Medium,
          [&](std::span<const char> data,
              IoPriority,
              const std::shared_ptr<const BlockDescriptor>&) {
            return SpillWriteFuture{
                std::move(future),
                ManagedFileSegment{
                    allocator->Allocate(data.size()).segment, allocator},
                makeTestWriteMetadata(data.size())};
          });
      std::vector<char> input(4096, 'r');
      session.WriteBlock(input);
      leafPool.reset();
      bm.reset();
      EXPECT_FALSE(weakBm.expired());

      joiner.thread =
          std::thread([promise = std::move(promise),
                       allocator,
                       &weakBm,
                       &scratch,
                       &fulfillStarted,
                       &observedBmExpiredBeforeFulfill,
                       &observedSegmentFreedBeforeFulfill]() mutable {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            observedBmExpiredBeforeFulfill.store(weakBm.expired());
            observedSegmentFreedBeforeFulfill.store(allocator->freed.load());
            fulfillStarted.store(true);
            IoResult result{scratch.size()};
            result.buffer = IoBuffer::fromOwned(
                scratch.data(),
                scratch.size(),
                0,
                scratch.size(),
                [](char*) noexcept {});
            promise.set_value(std::move(result));
          });
    }

    EXPECT_TRUE(fulfillStarted.load());
    EXPECT_FALSE(observedBmExpiredBeforeFulfill.load());
    EXPECT_FALSE(observedSegmentFreedBeforeFulfill.load());
    EXPECT_TRUE(allocator->freed.load());
    EXPECT_TRUE(weakBm.expired());
  }

#ifdef IO_URING_SUPPORTED
  // Subcase 2: real OpenSpillWriter dropped without Finish() after caller
  // drops BufferManager releases everything safely without crashing.
  {
    auto bm = makeBufferManager("strong-ref-dtor-real");
    auto leafPool = bm->addOperatorPool("strong-ref-dtor-real-leaf");
    const auto data = makePattern(16 * 1024, 41);
    std::weak_ptr<BufferManager> weakBm = bm;

    try {
      auto session = bm->OpenSpillWriter(MemoryTag::kSort, leafPool);
      session.WriteBlock(data);
      leafPool.reset();
      bm.reset();
      EXPECT_FALSE(weakBm.expired());
      session = SpillWriteSession{};
      EXPECT_TRUE(weakBm.expired());
    } catch (const std::exception& e) {
      leafPool.reset();
      bm.reset();
      if (isIoUringUnavailable(e)) {
        GTEST_SKIP() << e.what();
      }
      throw;
    }
  }
#endif
}

} // namespace bytedance::bolt::memory::bm
