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

#include "bolt/exec/bm/detail/BmJoinStoreInternal.h"

#include "bolt/common/base/Exceptions.h"
#include "bolt/common/testutil/TestValue.h"

#include <folly/ScopeGuard.h>
#include <glog/logging.h>

#include <algorithm>
#include <limits>
#include <optional>

namespace bytedance::bolt::exec::bm {

BmJoinStoreReclaimer::BmJoinStoreReclaimer(BmJoinStore& store)
    : store_(store) {}

BmJoinStoreReclaimer::~BmJoinStoreReclaimer() {
  disarmAndWait();
}

BmJoinStoreReclaimer::SafeScope::SafeScope(BmJoinStoreReclaimer& owner)
    : owner_(owner), restoreArmed_(owner.isArmed()) {}

BmJoinStoreReclaimer::SafeScope::~SafeScope() {
  if (restoreArmed_) {
    owner_.reArmNoThrow();
  } else {
    try {
      owner_.disarmAndWait();
    } catch (...) {
    }
  }
}

void BmJoinStoreReclaimer::SafeScope::disarmAndWait() {
  owner_.disarmAndWait();
}

void BmJoinStoreReclaimer::SafeScope::disarmBeforeAppend() {
  owner_.disarmBeforeAppend();
}

void BmJoinStoreReclaimer::SafeScope::reArm() {
  if (restoreArmed_) {
    owner_.reArm();
  }
}

bool BmJoinStoreReclaimer::isArmed() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return state_ == SafeState::kArmed;
}

void BmJoinStoreReclaimer::disarmAndWait() {
  std::unique_lock<std::mutex> lock(mutex_);
  if (state_ == SafeState::kArmed) {
    state_ = SafeState::kDisarming;
  }
  lock.unlock();
  BOLT_TEST_ADJUST(
      "bytedance::bolt::exec::bm::BmJoinSpiller::disarmAndWait",
      store_.hookOwner());
  lock.lock();
  cv_.wait(lock, [&] { return inFlight_ == 0; });
  state_ = SafeState::kDisarmed;
}

void BmJoinStoreReclaimer::disarmBeforeAppend() {
  disarmAndWait();
}

void BmJoinStoreReclaimer::reArm() {
  std::lock_guard<std::mutex> lock(mutex_);
  BOLT_CHECK_EQ(
      inFlight_, 0, "Cannot arm while a reclaim callback is in flight");
  state_ = SafeState::kArmed;
}

void BmJoinStoreReclaimer::reArmNoThrow() noexcept {
  try {
    reArm();
  } catch (...) {
  }
}

bool BmJoinStoreReclaimer::tryClaim() const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (state_ != SafeState::kArmed || inFlight_ != 0) {
    return false;
  }
  ++inFlight_;
  return true;
}

void BmJoinStoreReclaimer::finishClaim() const noexcept {
  try {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      BOLT_DCHECK_GT(inFlight_, 0);
      --inFlight_;
      if (state_ == SafeState::kDisarming) {
        state_ = SafeState::kDisarmed;
      }
    }
    cv_.notify_all();
  } catch (...) {
  }
}

std::vector<PartitionId> BmJoinStoreReclaimer::targetedPartitions(
    folly::Range<const PartitionId*> activePartitions) const {
  struct Candidate {
    PartitionId partition;
    uint64_t logicalBytes;
    uint64_t pinnedCapacity;
    bool hasSpillHistory;
    uint64_t cursorDistance;
  };
  const uint64_t numPartitions = store_.numRoundPartitions();
  std::vector<Candidate> candidates;
  candidates.reserve(activePartitions.size());
  for (const auto partition : activePartitions) {
    const uint64_t distance = numPartitions == 0
        ? 0
        : (static_cast<uint64_t>(partition) + numPartitions -
           (static_cast<uint64_t>(cursor_) % numPartitions)) %
            numPartitions;
    candidates.push_back(Candidate{
        .partition = partition,
        .logicalBytes = store_.activeLogicalBytes(partition),
        .pinnedCapacity = store_.activePinnedCapacity({&partition, 1}),
        .hasSpillHistory = store_.hasSpillHistory(partition),
        .cursorDistance = distance,
    });
  }
  std::sort(
      candidates.begin(),
      candidates.end(),
      [](const Candidate& a, const Candidate& b) {
        if (a.logicalBytes != b.logicalBytes) {
          return a.logicalBytes > b.logicalBytes;
        }
        if (a.pinnedCapacity != b.pinnedCapacity) {
          return a.pinnedCapacity > b.pinnedCapacity;
        }
        if (a.hasSpillHistory != b.hasSpillHistory) {
          return a.hasSpillHistory > b.hasSpillHistory;
        }
        return a.cursorDistance < b.cursorDistance;
      });
  std::vector<PartitionId> result;
  result.reserve(candidates.size());
  for (const auto& candidate : candidates) {
    result.push_back(candidate.partition);
  }
  return result;
}

uint64_t BmJoinStoreReclaimer::reclaimableBytes() const {
  if (!tryClaim()) {
    return 0;
  }
  auto guard = folly::makeGuard([&]() { finishClaim(); });
  const auto partitions = store_.nonEmptyActivePartitions();
  return store_.activePinnedCapacity({partitions.data(), partitions.size()});
}

uint64_t BmJoinStoreReclaimer::reclaim(uint64_t targetBytes) {
  Stats current;
  current.callCount = 1;
  current.requestedBytes = targetBytes;
  current.zeroTargetCount = targetBytes == 0;
  bool completed = false;
  auto statsGuard = folly::makeGuard([&]() noexcept {
    current.failureCount = !completed;
    if (targetBytes != 0) {
      current.overReclaimedBytes = current.reclaimedBytes > targetBytes
          ? current.reclaimedBytes - targetBytes
          : 0;
      current.maxOverReclaimedBytes = current.overReclaimedBytes;
      current.maxActualTargetRatio =
          static_cast<double>(current.reclaimedBytes) / targetBytes;
    }
    addStats(current);
  });
  if (!tryClaim()) {
    current.skippedCount = 1;
    completed = true;
    return 0;
  }
  auto claimGuard = folly::makeGuard([&]() { finishClaim(); });
  const auto partitions = store_.nonEmptyActivePartitions();
  const auto reclaimPartitions = targetBytes == 0
      ? partitions
      : targetedPartitions({partitions.data(), partitions.size()});
  try {
    current.reclaimablePinnedBytes =
        store_.activePinnedCapacity({partitions.data(), partitions.size()});
    for (const auto partition : partitions) {
      current.logicalUsedBytes += store_.activeLogicalBytes(partition);
      const auto capacity = store_.activePinnedCapacity({&partition, 1});
      current.capacityBytes += capacity;
      VLOG(1) << "BM reclaim partition=" << partition
              << " used=" << store_.activeLogicalBytes(partition)
              << " capacity=" << capacity;
    }
  } catch (...) {
    current.logicalUsedBytes = 0;
    current.capacityBytes = 0;
  }
  const auto writeBefore = store_.spillPhysicalWriteBytes();
  auto writeGuard = folly::makeGuard([&]() noexcept {
    try {
      const auto writeAfter = store_.spillPhysicalWriteBytes();
      current.physicalWriteBytes =
          writeAfter > writeBefore ? writeAfter - writeBefore : 0;
    } catch (...) {
    }
  });
  BOLT_TEST_ADJUST(
      "bytedance::bolt::exec::bm::BmJoinSpiller::reclaimClaimed",
      store_.hookOwner());
  std::optional<PartitionId> lastSuccessfulPartition;
  for (auto partition : reclaimPartitions) {
    const auto before = store_.activePinnedCapacity({&partition, 1});
    BOLT_TEST_ADJUST(
        "bytedance::bolt::exec::bm::BmJoinSpiller::reclaimPartition",
        &partition);
    try {
      store_.spillActivePartition(partition);
      BOLT_TEST_ADJUST(
          "bytedance::bolt::exec::bm::BmJoinSpiller::spillPartitionReleased",
          &partition);
    } catch (...) {
      try {
        const auto after = store_.activePinnedCapacity({&partition, 1});
        if (before > after) {
          current.reclaimedBytes += before - after;
          ++current.spilledPartitions;
          ++current.spilledSegments;
        }
      } catch (...) {
      }
      throw;
    }
    const auto after = store_.activePinnedCapacity({&partition, 1});
    if (before > after) {
      current.reclaimedBytes += before - after;
    }
    ++current.spilledPartitions;
    ++current.spilledSegments;
    lastSuccessfulPartition = partition;
    if (targetBytes != 0 && current.reclaimedBytes >= targetBytes) {
      break;
    }
  }
  if (targetBytes != 0 && lastSuccessfulPartition.has_value()) {
    cursor_ = *lastSuccessfulPartition + 1;
  }
  if (current.reclaimedBytes > 0) {
    ++successfulReclaimCount_;
  }
  completed = true;
  return current.reclaimedBytes;
}

BmJoinStore::ReclaimStats BmJoinStoreReclaimer::stats() const {
  std::lock_guard<std::mutex> lock(statsMutex_);
  return stats_;
}

void BmJoinStoreReclaimer::addStats(const Stats& current) noexcept {
  try {
    std::lock_guard<std::mutex> lock(statsMutex_);
    for (auto field :
         {&Stats::callCount,
          &Stats::zeroTargetCount,
          &Stats::skippedCount,
          &Stats::failureCount,
          &Stats::requestedBytes,
          &Stats::reclaimablePinnedBytes,
          &Stats::reclaimedBytes,
          &Stats::overReclaimedBytes,
          &Stats::spilledPartitions,
          &Stats::spilledSegments,
          &Stats::physicalWriteBytes,
          &Stats::logicalUsedBytes,
          &Stats::capacityBytes}) {
      auto& total = stats_.*field;
      total += std::min(
          current.*field, std::numeric_limits<uint64_t>::max() - total);
    }
    stats_.maxOverReclaimedBytes =
        std::max(stats_.maxOverReclaimedBytes, current.maxOverReclaimedBytes);
    stats_.maxActualTargetRatio =
        std::max(stats_.maxActualTargetRatio, current.maxActualTargetRatio);
  } catch (...) {
  }
}

BmJoinStore::ReclaimStats BmJoinStore::preparePublication() {
  closeWriting();
  return reclaimStats();
}
void BmJoinStore::closeWriting() {
  reclaimer_->disarmAndWait();
}
uint64_t BmJoinStore::reclaimableBytes() const {
  return reclaimer_->reclaimableBytes();
}
uint64_t BmJoinStore::reclaim(uint64_t bytes) {
  return reclaimer_->reclaim(bytes);
}
BmJoinStore::ReclaimStats BmJoinStore::reclaimStats() const {
  return reclaimer_->stats();
}
uint64_t BmJoinStore::successfulReclaimCount() const {
  return reclaimer_->successfulReclaimCount();
}

} // namespace bytedance::bolt::exec::bm
