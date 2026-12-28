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

#include <atomic>
#include <condition_variable>

#include "bolt/exec/bm/BmJoinStore.h"

namespace bytedance::bolt::exec::bm {
namespace detail {
struct BmJoinReadLease {
  bool active{false};
};
} // namespace detail

class BmJoinStoreReclaimer {
 public:
  using Stats = BmJoinStore::ReclaimStats;

  class SafeScope {
   public:
    explicit SafeScope(BmJoinStoreReclaimer& owner);
    ~SafeScope();
    SafeScope(const SafeScope&) = delete;
    SafeScope& operator=(const SafeScope&) = delete;

    void disarmAndWait();
    void disarmBeforeAppend();
    void reArm();

   private:
    BmJoinStoreReclaimer& owner_;
    bool restoreArmed_{false};
  };

  explicit BmJoinStoreReclaimer(BmJoinStore& store);
  ~BmJoinStoreReclaimer();
  BmJoinStoreReclaimer(const BmJoinStoreReclaimer&) = delete;
  BmJoinStoreReclaimer& operator=(const BmJoinStoreReclaimer&) = delete;

  void disarmAndWait();
  void disarmBeforeAppend();
  void reArm();
  uint64_t reclaimableBytes() const;
  uint64_t reclaim(uint64_t targetBytes);
  Stats stats() const;
  uint64_t successfulReclaimCount() const {
    return successfulReclaimCount_.load();
  }

 private:
  enum class SafeState { kArmed, kDisarming, kDisarmed };

  bool isArmed() const;
  void reArmNoThrow() noexcept;
  bool tryClaim() const;
  void finishClaim() const noexcept;
  std::vector<PartitionId> targetedPartitions(
      folly::Range<const PartitionId*> activePartitions) const;
  void addStats(const Stats& stats) noexcept;

  BmJoinStore& store_;
  mutable std::mutex statsMutex_;
  Stats stats_;
  mutable std::mutex mutex_;
  mutable std::condition_variable cv_;
  mutable SafeState state_{SafeState::kArmed};
  mutable uint32_t inFlight_{0};
  PartitionId cursor_{0};
  std::atomic<uint64_t> successfulReclaimCount_{0};
};

} // namespace bytedance::bolt::exec::bm
