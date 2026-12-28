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
#include <cstdint>
#include <memory>

#include "bolt/common/base/Portability.h"
#include "bolt/exec/bm/BmHashJoinBridge.h"
#include "bolt/exec/bm/BmJoinStore.h"
#include "bolt/exec/bm/detail/BmHashBuildCommon.h"
#include "bolt/exec/bm/detail/BmKeyDedup.h"

namespace bytedance::bolt::exec::bm {

struct BmRestorePolicy {
  bool supportSkew{true};
  // Skew trigger against sibling lower median (rows and logical bytes). Under
  // 8-way partitioning, >= 4x median means >= 75% of the bucket is skewed
  // excess, so hash repartitioning can shrink the hottest child by at most
  // 21.9%; zero-write range bisection is strictly cheaper.
  uint32_t skewMedianRatioThreshold{4};
  int32_t maxSpillLevel{4};
  uint8_t spillStartPartitionBit{48};
  uint8_t spillNumPartitionBits{3};
  uint64_t preferredOutputBatchBytes{10ULL << 20};
  uint64_t outputReservationMultiple{8};
  uint32_t minTableSizeForParallelJoinBuild{1000};
  bool simdHashTableEnabled{true};
  int32_t abandonBuildNoDupHashMinRows{100'000};
  int32_t abandonBuildNoDupHashMinPct{80};
};

struct BmRestoreStats {
  uint64_t repartitionCount{0};
  uint64_t repartitionWindows{0};
  uint64_t repartitionRows{0};
  uint64_t rangeSplitCount{0};
  uint64_t tableBuildCount{0};
  uint64_t capacityMissCount{0};
  uint64_t dedupEarlyAbandonCount{0};
};

/// Drives a single restore round for one partition or range item from
/// BmHashJoinBridge: either builds and publishes a probe table (reserving table
/// headroom before probing BM bulk-read capacity and downsizing to row pointers
/// before publish), or falls back to hash repartition / universal range
/// splitting on capacity miss.
class BmRestoreBuild {
 public:
  BmRestoreBuild(
      detail::BmHashBuildSchema schema,
      std::shared_ptr<BmJoinStore> store,
      std::shared_ptr<BmHashJoinBridge> bridge,
      memory::MemoryPool* pool,
      BmRestorePolicy policy,
      BmRestoreItem item,
      BuildNullSummary buildSummary,
      tsan_atomic<bool>* nonReclaimableSection = nullptr);

  void run();
  void cancel() noexcept;

  bool isRepartitionWriting() const noexcept {
    return repartitionWriting_.load(std::memory_order_acquire);
  }

  uint64_t dedupMemoryBytes() const noexcept;
  uint64_t dropDedup() noexcept;

  const BmRestoreStats& stats() const noexcept {
    return stats_;
  }

 private:
  void prepareRound();
  void handleCapacityMiss();
  bool isSkewedPartition() const;
  void repartition();
  void replaceWithRanges();
  bool splitRange(bool allowSingleChunkRowSplit);
  uint64_t hashRow(const char* row) const;

  detail::BmHashBuildSchema schema_;
  std::shared_ptr<BmJoinStore> store_;
  std::shared_ptr<BmRowContainer> container_;
  std::shared_ptr<BmHashJoinBridge> bridge_;
  memory::MemoryPool* pool_{nullptr};
  BmRestorePolicy policy_;
  BmRestoreItem item_;
  BuildNullSummary buildSummary_;
  tsan_atomic<bool>* nonReclaimableSection_{nullptr};
  std::unique_ptr<detail::BmKeyDedup> dedup_;
  std::atomic<bool> repartitionWriting_{false};
  std::atomic<bool> cancelled_{false};
  BmRestoreStats stats_;
};

} // namespace bytedance::bolt::exec::bm
