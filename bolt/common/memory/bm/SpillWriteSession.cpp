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

#include "bolt/common/base/Exceptions.h"
#include "bolt/common/memory/bm/BlockMemory.h"
#include "bolt/common/memory/bm/BlockStateMachine.h"
#include "bolt/common/memory/bm/BufferManager.h"
#include "bolt/common/memory/bm/BufferManagerStats.h"
#include "bolt/common/memory/bm/SpillStore.h"

#include <deque>
#include <utility>

namespace bytedance::bolt::memory::bm {

struct SpillWriteSession::State {
  struct PendingWrite {
    std::shared_ptr<BlockMemory> memory;
    SpillWriteFuture write;
  };

  // Declare `manager` first so it is destroyed last (after `pending`,
  // `completed`, `submitWrite`, and `allocationPool`), keeping SpillStore,
  // FileSegmentAllocator, and open fds alive through in-flight I/O drain.
  std::shared_ptr<BufferManager> manager;
  std::shared_ptr<MemoryPool> allocationPool;
  MemoryTag tag{MemoryTag::kUnknown};
  size_t maxInflight{0};
  IoPriority priority{IoPriority::Medium};
  SubmitWrite submitWrite;
  std::deque<PendingWrite> pending;
  std::vector<std::shared_ptr<BlockHandle>> completed;
  SpillWriteSessionStats stats{};
  bool finished{false};
  bool failed{false};
};

SpillWriteSession::SpillWriteSession() noexcept = default;

SpillWriteSession::SpillWriteSession(std::unique_ptr<State> state)
    : state_(std::move(state)) {}

SpillWriteSession::~SpillWriteSession() noexcept {
  drainPending();
}

SpillWriteSession::SpillWriteSession(SpillWriteSession&& other) noexcept =
    default;

SpillWriteSession& SpillWriteSession::operator=(
    SpillWriteSession&& other) noexcept {
  if (this != &other) {
    drainPending();
    state_ = std::move(other.state_);
  }
  return *this;
}

SpillWriteSession SpillWriteSession::Create(
    std::shared_ptr<BufferManager> manager,
    MemoryTag tag,
    std::shared_ptr<MemoryPool> allocationPool,
    size_t maxInflight,
    IoPriority priority) {
  BOLT_CHECK_NOT_NULL(manager);
  auto* managerPtr = manager.get();
  return createWithSubmitWrite(
      std::move(manager),
      tag,
      std::move(allocationPool),
      maxInflight,
      priority,
      [managerPtr](
          std::span<const char> data,
          IoPriority writePriority,
          const std::shared_ptr<const BlockDescriptor>& descriptor) {
        return managerPtr->spillStore_->SubmitWriteBlock(
            data, writePriority, descriptor);
      });
}

SpillWriteSession SpillWriteSession::testingCreate(
    std::shared_ptr<BufferManager> manager,
    MemoryTag tag,
    std::shared_ptr<MemoryPool> allocationPool,
    size_t maxInflight,
    IoPriority priority,
    SubmitWrite submitWrite) {
  return createWithSubmitWrite(
      std::move(manager),
      tag,
      std::move(allocationPool),
      maxInflight,
      priority,
      std::move(submitWrite));
}

SpillWriteSession SpillWriteSession::createWithSubmitWrite(
    std::shared_ptr<BufferManager> manager,
    MemoryTag tag,
    std::shared_ptr<MemoryPool> allocationPool,
    size_t maxInflight,
    IoPriority priority,
    SubmitWrite submitWrite) {
  BOLT_CHECK_NOT_NULL(manager);
  manager->ValidateAllocationPool(allocationPool);
  BOLT_CHECK_GT(maxInflight, 0);
  BOLT_CHECK(static_cast<bool>(submitWrite));

  return SpillWriteSession{std::make_unique<State>(State{
      .manager = std::move(manager),
      .allocationPool = std::move(allocationPool),
      .tag = tag,
      .maxInflight = maxInflight,
      .priority = priority,
      .submitWrite = std::move(submitWrite),
      .pending = {},
      .completed = {},
      .stats = {},
      .finished = false,
      .failed = false,
  })};
}

void SpillWriteSession::WriteBlock(
    std::span<const char> data,
    std::shared_ptr<const BlockDescriptor> descriptor) {
  BOLT_CHECK(state_ != nullptr, "SpillWriteSession is not valid");
  BOLT_CHECK(!state_->finished, "SpillWriteSession is already finished");
  BOLT_CHECK(!state_->failed, "SpillWriteSession has failed");
  BOLT_CHECK(!data.empty(), "BM direct spill block must be non-empty");
  BOLT_CHECK_NOT_NULL(data.data());
  if (descriptor != nullptr) {
    ValidateBlockDescriptor(*descriptor, data.size());
  }

  // Harvest completed writes in FIFO order to preserve block submission order.
  while (!state_->pending.empty() && state_->pending.front().write.isReady()) {
    harvestNext();
  }
  if (state_->pending.size() >= state_->maxInflight) {
    harvestNext();
  }

  try {
    auto future = state_->submitWrite(data, state_->priority, descriptor);
    auto memory = std::make_shared<BlockMemory>(
        state_->manager->nextBlockId_++, data.size(), state_->tag);
    memory->allocationPool = state_->allocationPool;
    memory->descriptor = std::move(descriptor);
    memory->state = BlockMemoryState::kSpilling;
    memory->dirty = false;
    state_->pending.push_back(
        State::PendingWrite{.memory = memory, .write = std::move(future)});
    // Defer setting owner until pending registration succeeds so a bad_alloc in
    // make_shared or push_back unwinds ~BlockMemory() without underflowing
    // BufferManager accounting while ~SpillWriteFuture() drains `future`.
    memory->owner = state_->manager;
    state_->manager->accounting_->OnDirectSpillStarted(*memory);
  } catch (...) {
    state_->failed = true;
    drainPending();
    throw;
  }
}

std::vector<std::shared_ptr<BlockHandle>> SpillWriteSession::Finish() {
  BOLT_CHECK(state_ != nullptr, "SpillWriteSession is not valid");
  BOLT_CHECK(!state_->failed, "SpillWriteSession has failed");
  BOLT_CHECK(!state_->finished, "SpillWriteSession is already finished");

  while (!state_->pending.empty()) {
    harvestNext();
  }
  state_->finished = true;
  auto handles = std::move(state_->completed);
  state_->completed.clear();
  return handles;
}

bool SpillWriteSession::valid() const noexcept {
  return state_ != nullptr;
}

bool SpillWriteSession::finished() const noexcept {
  return state_ != nullptr && state_->finished;
}

size_t SpillWriteSession::pendingCount() const noexcept {
  return state_ != nullptr ? state_->pending.size() : 0;
}

SpillWriteSessionStats SpillWriteSession::stats() const noexcept {
  return state_ != nullptr ? state_->stats : SpillWriteSessionStats{};
}

void SpillWriteSession::harvestNext() {
  BOLT_CHECK(!state_->pending.empty());
  auto pending = std::move(state_->pending.front());
  state_->pending.pop_front();

  SpillWriteResult write;
  try {
    write = pending.write.get();
  } catch (...) {
    state_->failed = true;
    state_->manager->accounting_->RecordWriteIoFailure();
    drainPending();
    throw;
  }

  if (!write.ok()) {
    state_->failed = true;
    state_->manager->accounting_->RecordWriteIoFailure();
    drainPending();
    BOLT_FAIL(
        "BM direct spill write failed, block_id={}, io_error={}, native_error={}, bytes={}",
        pending.memory->id,
        static_cast<int>(write.io.error),
        write.io.nativeErrorCode,
        write.io.bytes);
  }

  try {
    state_->completed.push_back(std::make_shared<BlockHandle>(pending.memory));
  } catch (...) {
    state_->failed = true;
    drainPending();
    throw;
  }

  auto& sessionStats = state_->stats;
  ++sessionStats.writeCount;
  sessionStats.logicalBytes += write.rawBytes;
  sessionStats.physicalBytes += write.physicalBytes;
  sessionStats.compressionTimeUs += write.compressionTimeUs;
  sessionStats.writeWaitTimeUs += write.futureWaitTimeUs;
  state_->manager->accounting_->OnDirectSpillCompleted(*pending.memory, write);
  BlockStateMachine::CompleteSpill(*pending.memory, std::move(write.segment));
}

void SpillWriteSession::drainPending() noexcept {
  if (!state_) {
    return;
  }
  while (!state_->pending.empty()) {
    auto pending = std::move(state_->pending.front());
    state_->pending.pop_front();
    try {
      auto write = pending.write.get();
      if (!write.ok()) {
        state_->manager->accounting_->RecordWriteIoFailure();
      }
    } catch (...) {
      state_->manager->accounting_->RecordWriteIoFailure();
    }
  }
  state_->completed.clear();
}

} // namespace bytedance::bolt::memory::bm
