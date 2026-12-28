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

#include <cstdint>
#include <memory>
#include <vector>

#include "bolt/exec/HashBitRange.h"
#include "bolt/exec/Operator.h"
#include "bolt/exec/VectorHasher.h"
#include "bolt/exec/bm/BmHashJoinBridge.h"
#include "bolt/exec/bm/BmJoinStore.h"
#include "bolt/exec/bm/BmRestoreBuild.h"
#include "bolt/exec/bm/detail/BmHashBuildCommon.h"
#include "bolt/exec/bm/detail/BmKeyDedup.h"

namespace bytedance::bolt::exec::bm {

/// Returns true if the given HashJoinNode can execute using the single-driver
/// BufferManager-backed BmHashBuild and BmHashProbe operators.
bool canUseBmHashJoin(
    const std::shared_ptr<const core::HashJoinNode>& joinNode,
    const core::QueryConfig& queryConfig);

struct BmInitialPartitionPlan {
  HashBitRange partitionBits{0, 0};
  uint32_t rowBlockSize{0};
  uint32_t heapBlockSize{0};
  uint64_t chunkHeapTargetBytes{0};
};

/// Single-driver BM-backed hash build operator coordinating with
/// BmHashJoinBridge and BmJoinStore. Uses fixed 4 MiB row blocks and 2 MiB heap
/// blocks (with 1-batch lookahead to place single-batch tables in a single
/// partition), exposes store_->allocationPool() via externalReclaimPool(), and
/// reports BM spill counts during both build and restore phases.
class BmHashBuild final : public Operator {
 public:
  enum class Phase {
    kSampling,
    kWriting,
    kRestoring,
    kWaitForProbe,
    kFinished,
  };

  BmHashBuild(
      int32_t operatorId,
      DriverCtx* FOLLY_NONNULL driverCtx,
      std::shared_ptr<const core::HashJoinNode> joinNode,
      std::shared_ptr<BmHashJoinBridge> joinBridge = nullptr);

  ~BmHashBuild() override;

  void initialize() override;

  bool needsInput() const override {
    return !noMoreInput_ && !earlyTerminated_ && phase_ != Phase::kFinished;
  }

  void addInput(RowVectorPtr input) override;

  void noMoreInput() override;

  RowVectorPtr getOutput() override {
    return nullptr;
  }

  BlockingReason isBlocked(ContinueFuture* FOLLY_NONNULL future) override;

  bool isFinished() override {
    return phase_ == Phase::kFinished;
  }

  bool canReclaim() const override;

  bool reclaimableBytes(uint64_t& reclaimableBytes) const override;

  void reclaim(uint64_t targetBytes, memory::MemoryReclaimer::Stats& stats)
      override;

  void close() override;

  Phase phase() const noexcept {
    return phase_;
  }

  const BmInitialPartitionPlan& initialPlan() const noexcept {
    return initialPlan_;
  }

  std::shared_ptr<BmJoinStore> testingStore() const {
    return store_;
  }

  memory::MemoryPool* testingExternalReclaimPool() const {
    return externalReclaimPool();
  }

  bool testingCanSpill() const {
    return canSpill();
  }

  BmRestorePolicy testingRestorePolicy() const {
    return makeRestorePolicy();
  }

 protected:
  memory::MemoryPool* externalReclaimPool() const override;

 private:
  uint64_t dropDedup(const char* statName);
  void publishEarlyTermination();
  RowVectorPtr prepareTableBatch(
      const RowVectorPtr& input,
      bool& hasNullKeys,
      bool& keysDecodedForBatch);
  void initializeStoreFromSample(bool singleBatch);
  BmInitialPartitionPlan computeInitialPlan(bool singleBatch) const;
  void appendToStore(
      const RowVectorPtr& batch,
      bool keysAlreadyDecoded = false);
  void maybeSpillAtMemoryThreshold();
  void computeBatchHashes(const RowVectorPtr& batch, bool keysAlreadyDecoded);
  bool tryPublishResident();
  void publishSpilledRoute();
  void flushStoreSpillStats(bool checkLimit = true);
  void recordStoreSummaryStats();
  BmRestorePolicy makeRestorePolicy() const;

  const std::shared_ptr<const core::HashJoinNode> joinNode_;
  const detail::BmHashBuildSchema schema_;
  std::shared_ptr<BmHashJoinBridge> joinBridge_;
  std::shared_ptr<memory::bm::BufferManager> bufferManager_;

  const uint64_t spillMemoryThreshold_{0};
  const uint8_t spillStartPartitionBit_{48};
  const uint8_t spillNumPartitionBits_{3};
  const int32_t maxSpillLevel_{4};
  const bool supportSkew_{true};
  const uint64_t preferredOutputBatchBytes_{10ULL << 20};
  const uint64_t outputReservationMultiple_{8};
  const uint32_t minTableSizeForParallelJoinBuild_{1000};
  const bool simdHashTableEnabled_{true};
  const int32_t abandonBuildNoDupHashMinRows_{100000};
  const int32_t abandonBuildNoDupHashMinPct_{80};

  Phase phase_{Phase::kSampling};
  bool analyzeKeys_{false};
  bool dedupActive_{false};
  bool earlyTerminated_{false};
  bool publishedEarlyTermination_{false};
  BuildNullSummary buildSummary_;
  RowVectorPtr pendingFirstBatch_;
  BmInitialPartitionPlan initialPlan_;

  std::unique_ptr<detail::BmKeyDedup> dedup_;
  std::shared_ptr<BmJoinStore> store_;
  std::unique_ptr<BmRestoreBuild> activeRestore_;
  std::vector<std::unique_ptr<VectorHasher>> keyHashers_;
  SelectivityVector activeRows_;
  SelectivityVector nonNullRows_;
  raw_vector<uint64_t> batchHashes_;
  std::vector<std::vector<vector_size_t>> partitionRows_;
  std::vector<std::vector<uint64_t>> partitionHashes_;
  std::vector<uint64_t> partitionVarBytes_;
  uint64_t totalAppendedRows_{0};
  bool reportedSkewRangePartition_{false};
  bool recordedSummaryStats_{false};
  bool closed_{false};
};

} // namespace bytedance::bolt::exec::bm
