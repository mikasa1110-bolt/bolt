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

#pragma once

#include "bolt/common/memory/bm/BlockDescriptor.h"
#include "bolt/common/memory/bm/BlockHandle.h"
#include "bolt/common/memory/bm/MemoryTag.h"
#include "bolt/common/memory/bm/io/IoPriority.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace bytedance::bolt::memory {
class MemoryPool;
} // namespace bytedance::bolt::memory

namespace bytedance::bolt::memory::bm {

class BufferManager;
class SpillWriteFuture;

/// Cumulative write statistics observed by a single SpillWriteSession.
struct SpillWriteSessionStats {
  uint64_t writeCount{0};
  uint64_t logicalBytes{0};
  uint64_t physicalBytes{0};
  uint64_t compressionTimeUs{0};
  uint64_t writeWaitTimeUs{0};
};

/// Streaming direct-spill writer session backed by BufferManager.
/// Callers submit packed spans via WriteBlock(); blocks are compressed
/// synchronously according to the BufferManager spill compression configuration
/// and written asynchronously with bounded inflight concurrency. Finish() waits
/// for all writes, transitions every block to kSpilled, and returns the
/// completed BlockHandles in submission order.
/// Holds a strong reference to BufferManager so SpillStore, its allocator, and
/// open fds remain valid while writes are in flight; sessions should be kept
/// short-lived and destroyed promptly after Finish().
class SpillWriteSession {
 public:
  using SubmitWrite = std::function<SpillWriteFuture(
      std::span<const char>,
      IoPriority,
      const std::shared_ptr<const BlockDescriptor>&)>;

  SpillWriteSession() noexcept;
  ~SpillWriteSession() noexcept;

  SpillWriteSession(SpillWriteSession&& other) noexcept;
  SpillWriteSession& operator=(SpillWriteSession&& other) noexcept;

  SpillWriteSession(const SpillWriteSession&) = delete;
  SpillWriteSession& operator=(const SpillWriteSession&) = delete;

  /// Compresses and submits `data` for asynchronous spill write.
  /// `data` is fully consumed before this call returns and may be reused
  /// immediately by the caller.
  void WriteBlock(
      std::span<const char> data,
      std::shared_ptr<const BlockDescriptor> descriptor = nullptr);

  /// Waits for all in-flight writes in this session to finish, transitions
  /// every written block to kSpilled, and returns the completed BlockHandles
  /// in submission order. May only be called once. Returned handles must not
  /// outlive BufferManager; if the session is the last owner of BufferManager,
  /// callers must release the returned handles before destroying the session.
  std::vector<std::shared_ptr<BlockHandle>> Finish();

  bool valid() const noexcept;
  bool finished() const noexcept;
  size_t pendingCount() const noexcept;
  SpillWriteSessionStats stats() const noexcept;

  /// Test-only factory allowing callers to inject a custom SubmitWrite.
  static SpillWriteSession testingCreate(
      std::shared_ptr<BufferManager> manager,
      MemoryTag tag,
      std::shared_ptr<MemoryPool> allocationPool,
      size_t maxInflight,
      IoPriority priority,
      SubmitWrite submitWrite);

 private:
  struct State;
  explicit SpillWriteSession(std::unique_ptr<State> state);

  static SpillWriteSession Create(
      std::shared_ptr<BufferManager> manager,
      MemoryTag tag,
      std::shared_ptr<MemoryPool> allocationPool,
      size_t maxInflight,
      IoPriority priority);
  static SpillWriteSession createWithSubmitWrite(
      std::shared_ptr<BufferManager> manager,
      MemoryTag tag,
      std::shared_ptr<MemoryPool> allocationPool,
      size_t maxInflight,
      IoPriority priority,
      SubmitWrite submitWrite);

  void harvestNext();
  void drainPending() noexcept;

  std::unique_ptr<State> state_;

  friend class BufferManager;
};

} // namespace bytedance::bolt::memory::bm
