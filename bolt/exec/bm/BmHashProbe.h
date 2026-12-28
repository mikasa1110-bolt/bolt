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

#include <folly/container/F14Map.h>
#include <cstdint>
#include <memory>
#include <vector>

#include "bolt/exec/HashPartitionFunction.h"
#include "bolt/exec/HashProbe.h"
#include "bolt/exec/Spiller.h"
#include "bolt/exec/UnorderedStreamReader.h"
#include "bolt/exec/bm/BmHashJoinBridge.h"

namespace bytedance::bolt::exec::bm {

/// Single-driver BM-backed hash probe operator built on HashProbeBase.
/// Coordinates rounds through BmHashJoinBridge using a 3-state machine and
/// indexes spilled probe partitions directly by BmStoredRows descriptor id.
class BmHashProbe final : public exec::HashProbeBase {
 public:
  enum class State : uint8_t {
    kWaitForBuild,
    kRunning,
    kFinish,
  };

  BmHashProbe(
      int32_t operatorId,
      DriverCtx* FOLLY_NONNULL driverCtx,
      const std::shared_ptr<const core::HashJoinNode>& joinNode,
      std::shared_ptr<BmHashJoinBridge> joinBridge = nullptr);

  void initialize() override;

  bool needsInput() const override {
    return state_ == State::kRunning && !noMoreInput_ && !isSpillInput_ &&
        input_ == nullptr && pendingUnmatchedOutput_ == nullptr;
  }

  void addInput(RowVectorPtr input) override;

  void noMoreInput() override {
    Operator::noMoreInput();
  }

  RowVectorPtr getOutput() override;

  BlockingReason isBlocked(ContinueFuture* FOLLY_NONNULL future) override;

  bool isFinished() override {
    return state_ == State::kFinish;
  }

  void close() override;

  void clearDynamicFilters() override;

  State state() const noexcept {
    return state_;
  }

 protected:
  bool isBuildSideGloballyEmpty() const override {
    return !hasAnyBuildRows_;
  }

 private:
  void startRound(std::shared_ptr<BmPublication> publication);
  void processInputBatch(RowVectorPtr batch);
  void routeBatch(RowVectorPtr batch);
  void advanceSpillInput();
  SelectivityVector detectNonNullKeys(const RowVectorPtr& batch);
  RowVectorPtr buildUnmatchedProbeOutput(const RowVectorPtr& batch);
  void finishRouteSpill();
  void recordSpillReadStatsDelta();
  void finishCurrentRound();

  std::shared_ptr<BmHashJoinBridge> joinBridge_;
  State state_{State::kWaitForBuild};
  std::shared_ptr<BmPublication> publication_;

  bool firstRoundSeen_{false};
  bool hasAnyBuildRows_{false};
  bool isSpillInput_{false};
  bool spillInputExhausted_{false};
  bool reusingRangeProbeReader_{false};
  bool closed_{false};

  RowVectorPtr pendingUnmatchedOutput_;

  std::unique_ptr<Spiller> spiller_;
  std::unique_ptr<HashPartitionFunction> spillHashFunction_;
  folly::F14FastMap<uint32_t, uint64_t> pendingBucketToId_;
  folly::F14FastMap<uint64_t, std::unique_ptr<SpillPartition>>
      probeSpillPartitions_;
  std::unique_ptr<UnorderedStreamReader<BatchStream>> spillInputReader_;

  uint64_t lastRecordedSpillReadTimeUs_{0};
  uint64_t lastRecordedSpillDecompressTimeUs_{0};
  std::vector<uint32_t> routePartitions_;
  std::vector<std::vector<vector_size_t>> routeBucketRows_;
  std::vector<vector_size_t> routeUnmatchedRows_;
};

} // namespace bytedance::bolt::exec::bm
