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

#include "bolt/exec/bm/BmHashProbe.h"

#include <algorithm>
#include <numeric>
#include <utility>

#include "bolt/common/base/Exceptions.h"
#include "bolt/exec/OperatorUtils.h"
#include "bolt/exec/Task.h"
#include "bolt/vector/BaseVector.h"
#include "bolt/vector/ConstantVector.h"
#include "bolt/vector/FlatVector.h"

namespace bytedance::bolt::exec::bm {
namespace {

VectorPtr createConstantFalse(vector_size_t size, memory::MemoryPool* pool) {
  return std::make_shared<ConstantVector<bool>>(
      pool, size, /*isNull=*/false, BOOLEAN(), /*value=*/false);
}

} // namespace

BmHashProbe::BmHashProbe(
    int32_t operatorId,
    DriverCtx* driverCtx,
    const std::shared_ptr<const core::HashJoinNode>& joinNode,
    std::shared_ptr<BmHashJoinBridge> joinBridge)
    : HashProbeBase(operatorId, driverCtx, joinNode, "BmHashProbe"),
      joinBridge_(std::move(joinBridge)) {
  // Zero pool() allocations are permitted during construction (kSerial init).
  if (!joinBridge_) {
    joinBridge_ = std::dynamic_pointer_cast<BmHashJoinBridge>(
        operatorCtx_->task()->getCustomJoinBridge(
            driverCtx->splitGroupId, planNodeId()));
  }
  BOLT_CHECK_NOT_NULL(joinBridge_);
}

void BmHashProbe::initialize() {
  initializeCommon(/*enableJitRowEqVectors=*/false);
}

void BmHashProbe::clearDynamicFilters() {
  BOLT_CHECK(!isSpillInput_);
  BOLT_CHECK(publication_ != nullptr && publication_->isTerminalRound);
  if (!isRightSemiFilterJoin(joinType_) && !isRightSemiProjectJoin(joinType_)) {
    maybeEnableReplaceWithDynamicFilter();
  }
  Operator::clearDynamicFilters();
}

BlockingReason BmHashProbe::isBlocked(ContinueFuture* future) {
  if (state_ != State::kWaitForBuild) {
    return BlockingReason::kNotBlocked;
  }
  auto acquired = joinBridge_->acquirePublication(future);
  if (!acquired.has_value()) {
    return BlockingReason::kWaitForJoinBuild;
  }
  if (acquired->finished) {
    state_ = State::kFinish;
    return BlockingReason::kNotBlocked;
  }
  startRound(std::move(acquired->publication));
  return BlockingReason::kNotBlocked;
}

void BmHashProbe::startRound(std::shared_ptr<BmPublication> publication) {
  BOLT_CHECK_NOT_NULL(publication);
  publication_ = std::move(publication);
  if (!firstRoundSeen_) {
    firstRoundSeen_ = true;
    hasAnyBuildRows_ = publication_->metadata.hasAnyBuildRows;
  }
  buildSideHasNullKeys_ =
      buildSideHasNullKeys_ || publication_->buildSummary.hasNullKeys;

  // Scenario A: Early termination (null-aware anti with build nulls, or global
  // empty build side).
  if (publication_->roundKind == BmRoundKind::kProbeTable &&
      !publication_->hasHashTable()) {
    if (isAntiJoin(joinType_) && nullAware_ && !filter_ &&
        buildSideHasNullKeys_) {
      Operator::noMoreInput();
      finishCurrentRound();
      return;
    }
    BOLT_CHECK(!hasAnyBuildRows_);
    isSpillInput_ = false;
    if (skipProbeOnEmptyBuild()) {
      if (operatorCtx_->driverCtx()
              ->queryConfig()
              .hashProbeFinishEarlyOnEmptyBuild()) {
        Operator::noMoreInput();
        finishCurrentRound();
        return;
      }
      skipInput_ = true;
    }
    state_ = State::kRunning;
    return;
  }

  // Scenario B: Route-only round (initial spill routing or recursive
  // repartitioning).
  if (publication_->roundKind == BmRoundKind::kRouteOnly) {
    BOLT_CHECK(!publication_->pending.empty());
    BOLT_CHECK(spillConfig_.has_value());
    if (publication_->restored.has_value()) {
      BOLT_CHECK(
          publication_->restored->kind() ==
              BmJoinStore::DescriptorKind::kPartition,
          "Route-only restore requires a partition descriptor");
      BOLT_CHECK(!reusingRangeProbeReader_);
      auto it = probeSpillPartitions_.find(publication_->restored->id());
      BOLT_CHECK(it != probeSpillPartitions_.end());
      auto partition = std::move(it->second);
      probeSpillPartitions_.erase(it);
      spillInputReader_ = partition->createUnorderedReader(
          pool(), spillConfig_->spillUringEnabled);
      isSpillInput_ = true;
      spillInputExhausted_ = false;
      lastRecordedSpillReadTimeUs_ = 0;
      lastRecordedSpillDecompressTimeUs_ = 0;
    } else {
      isSpillInput_ = false;
    }

    const auto bits = publication_->metadata.partitionBits;
    pendingBucketToId_.clear();
    SpillPartitionNumSet activeBuckets;
    activeBuckets.reserve(publication_->pending.size());
    for (const auto& desc : publication_->pending) {
      const auto bucket = static_cast<uint32_t>(desc.partition());
      pendingBucketToId_[bucket] = desc.id();
      activeBuckets.insert(bucket);
    }

    auto* mutableCfg = const_cast<common::SpillConfig*>(&spillConfig_.value());
    operatorCtx_->adjustSpillCompressionKind(mutableCfg);
    spiller_ = std::make_unique<Spiller>(
        Spiller::Type::kHashJoinProbe,
        probeType_,
        bits,
        &spillConfig_.value(),
        spillConfig_->maxFileSize);
    spiller_->setPartitionsSpilled(activeBuckets);
    if (bits.numPartitions() > 1) {
      spillHashFunction_ = std::make_unique<HashPartitionFunction>(
          bits, probeType_, keyChannels_);
    } else {
      spillHashFunction_.reset();
    }
    state_ = State::kRunning;
    return;
  }

  // Scenario C: Normal resident, restored partition, or range-split probe
  // round.
  BOLT_CHECK(publication_->hasHashTable());
  table_ = publication_->table;
  if (!publication_->restored.has_value()) {
    isSpillInput_ = false;
    if (publication_->isTerminalRound && table_->numDistinct() > 0 &&
        !(isRightSemiProjectJoin(joinType_) && nullAware_)) {
      setupDynamicFilters();
    }
    state_ = State::kRunning;
    return;
  }

  isSpillInput_ = true;
  spillInputExhausted_ = false;
  const auto& restored = *publication_->restored;
  if (restored.kind() == BmJoinStore::DescriptorKind::kPartition) {
    BOLT_CHECK(!reusingRangeProbeReader_);
    auto it = probeSpillPartitions_.find(restored.id());
    BOLT_CHECK(it != probeSpillPartitions_.end());
    auto partition = std::move(it->second);
    probeSpillPartitions_.erase(it);
    spillInputReader_ = partition->createUnorderedReader(
        pool(), spillConfig_->spillUringEnabled);
    lastRecordedSpillReadTimeUs_ = 0;
    lastRecordedSpillDecompressTimeUs_ = 0;
    probeRangePartition_ = false;
    includingMiss_ = true;
  } else {
    BOLT_CHECK(
        restored.kind() == BmJoinStore::DescriptorKind::kRange,
        "Expected a range descriptor");
    if (reusingRangeProbeReader_) {
      BOLT_CHECK_NOT_NULL(spillInputReader_);
      spillInputReader_->reuse();
    } else {
      auto it = probeSpillPartitions_.find(restored.parentId());
      BOLT_CHECK(it != probeSpillPartitions_.end());
      auto partition = std::move(it->second);
      probeSpillPartitions_.erase(it);
      // Use default pread reader (spillUringEnabled = false) so
      // SpillInputStream::reuse() can rewind offset_ = 0 across ranges.
      spillInputReader_ = partition->createUnorderedReader(pool());
      lastRecordedSpillReadTimeUs_ = 0;
      lastRecordedSpillDecompressTimeUs_ = 0;
    }
    const bool isLastRange = restored.isLastRange();
    reusingRangeProbeReader_ = !isLastRange;
    probeRangePartition_ = true;
    includingMiss_ = isLastRange;
    if (!matchFlagType_) {
      matchFlagType_ = ROW({"col_matchflag"}, {BOOLEAN()});
    }
    if (needLastProbeSideOutput()) {
      if (!isLastRange) {
        matchFlagSpiller_ = std::make_unique<Spiller>(
            Spiller::Type::kHashJoinProbeMatchFlag,
            matchFlagType_,
            &spillConfig_.value());
        matchFlagSpiller_->setPartitionsSpilled(SpillPartitionNumSet{0});
      } else {
        matchFlagSpiller_.reset();
      }
    }
  }
  state_ = State::kRunning;
}

SelectivityVector BmHashProbe::detectNonNullKeys(const RowVectorPtr& batch) {
  const auto numRows = batch->size();
  SelectivityVector nonNullRows(numRows, true);
  for (size_t i = 0; i < hashers_.size(); ++i) {
    auto key = batch->childAt(hashers_[i]->channel())->loadedVector();
    hashers_[i]->decode(*key, nonNullRows);
  }
  deselectRowsWithNulls(hashers_, nonNullRows);
  return nonNullRows;
}

RowVectorPtr BmHashProbe::buildUnmatchedProbeOutput(const RowVectorPtr& batch) {
  if (!batch || batch->size() == 0) {
    return nullptr;
  }
  RowVectorPtr outBatch = batch;
  const auto inputSize = batch->size();
  VectorPtr matchCol;

  if (isAntiJoin(joinType_)) {
    if (nullAware_ && !isBuildSideGloballyEmpty()) {
      auto nonNullRows = detectNonNullKeys(batch);
      const auto numSelected = nonNullRows.countSelected();
      if (numSelected == 0) {
        return nullptr;
      }
      if (numSelected < inputSize) {
        auto indices = allocateIndices(numSelected, pool());
        auto* rawIndices = indices->asMutable<vector_size_t>();
        vector_size_t outIdx = 0;
        nonNullRows.applyToSelected(
            [&](vector_size_t row) { rawIndices[outIdx++] = row; });
        outBatch = wrapAndCombineDict(numSelected, indices, batch);
      }
    }
  } else if (isLeftSemiProjectJoin(joinType_)) {
    if (!nullAware_) {
      matchCol = createConstantFalse(inputSize, pool());
    } else if (buildSideHasNullKeys_) {
      matchCol = BaseVector::createNullConstant(BOOLEAN(), inputSize, pool());
    } else if (isBuildSideGloballyEmpty()) {
      matchCol = createConstantFalse(inputSize, pool());
    } else {
      auto nonNullRows = detectNonNullKeys(batch);
      const auto numSelected = nonNullRows.countSelected();
      if (numSelected == inputSize) {
        matchCol = createConstantFalse(inputSize, pool());
      } else if (numSelected == 0) {
        matchCol = BaseVector::createNullConstant(BOOLEAN(), inputSize, pool());
      } else {
        auto flatMatch =
            BaseVector::create<FlatVector<bool>>(BOOLEAN(), inputSize, pool());
        for (vector_size_t i = 0; i < inputSize; ++i) {
          if (nonNullRows.isValid(i)) {
            flatMatch->set(i, false);
          } else {
            flatMatch->setNull(i, true);
          }
        }
        matchCol = std::move(flatMatch);
      }
    }
  }

  const auto outSize = outBatch->size();
  std::vector<VectorPtr> children(outputType_->size());
  for (const auto& projection : projectedInputColumns_) {
    children[projection.outputChannel] = BaseVector::loadedVectorShared(
        outBatch->childAt(projection.inputChannel));
  }
  if (isLeftJoin(joinType_) || isFullJoin(joinType_)) {
    for (const auto& projection : tableOutputProjections_) {
      children[projection.outputChannel] = BaseVector::createNullConstant(
          outputType_->childAt(projection.outputChannel), outSize, pool());
    }
  } else if (isLeftSemiProjectJoin(joinType_)) {
    children.back() = std::move(matchCol);
  }
  // Never write into HashProbeBase::output_ here; ConstantVector match columns
  // would break subsequent kProbeTable rounds expecting FlatVector<bool>.
  return std::make_shared<RowVector>(
      pool(), outputType_, nullptr, outSize, std::move(children));
}

void BmHashProbe::routeBatch(RowVectorPtr batch) {
  const auto numInput = batch->size();
  if (!isSpillInput_ && isRightSemiProjectJoin(joinType_) && nullAware_ &&
      !probeSideHasNullKeys_) {
    auto nonNullRows = detectNonNullKeys(batch);
    if (nonNullRows.countSelected() < numInput) {
      probeSideHasNullKeys_ = true;
    }
  }

  for (size_t i = 0; i < batch->childrenSize(); ++i) {
    batch->childAt(i)->loadedVector();
  }

  if (!spillHashFunction_) {
    BOLT_CHECK(spiller_->isSpilled(0));
    spiller_->spill(0, batch);
    return;
  }

  const auto singlePart =
      spillHashFunction_->partition(*batch, routePartitions_);
  const auto numPartitions = spillHashFunction_->numPartitions();
  if (routeBucketRows_.size() < numPartitions) {
    routeBucketRows_.resize(numPartitions);
  }
  for (uint32_t bucket = 0; bucket < numPartitions; ++bucket) {
    routeBucketRows_[bucket].clear();
  }
  routeUnmatchedRows_.clear();

  for (vector_size_t row = 0; row < numInput; ++row) {
    const auto bucket =
        singlePart.has_value() ? *singlePart : routePartitions_[row];
    if (spiller_->isSpilled(bucket)) {
      routeBucketRows_[bucket].push_back(row);
    } else if (!skipProbeOnEmptyBuild()) {
      routeUnmatchedRows_.push_back(row);
    }
  }

  for (uint32_t bucket = 0; bucket < numPartitions; ++bucket) {
    const auto count =
        static_cast<vector_size_t>(routeBucketRows_[bucket].size());
    if (count == 0) {
      continue;
    }
    if (count == numInput) {
      spiller_->spill(bucket, batch);
    } else {
      auto indices = allocateIndices(count, pool());
      std::copy_n(
          routeBucketRows_[bucket].data(),
          count,
          indices->asMutable<vector_size_t>());
      spiller_->spill(bucket, wrapAndCombineDict(count, indices, batch));
    }
  }

  if (!routeUnmatchedRows_.empty()) {
    BOLT_CHECK_NULL(pendingUnmatchedOutput_);
    const auto numUnmatched =
        static_cast<vector_size_t>(routeUnmatchedRows_.size());
    RowVectorPtr unmatchedBatch;
    if (numUnmatched == numInput) {
      unmatchedBatch = std::move(batch);
    } else {
      auto indices = allocateIndices(numUnmatched, pool());
      std::copy_n(
          routeUnmatchedRows_.data(),
          numUnmatched,
          indices->asMutable<vector_size_t>());
      unmatchedBatch = wrapAndCombineDict(numUnmatched, indices, batch);
    }
    pendingUnmatchedOutput_ = buildUnmatchedProbeOutput(unmatchedBatch);
  }
}

void BmHashProbe::addInput(RowVectorPtr input) {
  if (skipInput_ || !input || input->size() == 0) {
    BOLT_CHECK_NULL(input_);
    return;
  }
  if (!isSpillInput_) {
    noInput_ = false;
  }
  processInputBatch(std::move(input));
}

void BmHashProbe::processInputBatch(RowVectorPtr batch) {
  if (publication_->roundKind == BmRoundKind::kRouteOnly) {
    routeBatch(std::move(batch));
    return;
  }
  if (table_ == nullptr) {
    BOLT_CHECK_NULL(pendingUnmatchedOutput_);
    pendingUnmatchedOutput_ = buildUnmatchedProbeOutput(batch);
    return;
  }

  BOLT_CHECK(!noMatchDetector_.hasLastMissedRow());
  BOLT_CHECK(!leftSemiFilterJoinTracker_.hasPendingRow());
  BOLT_CHECK(!leftSemiProjectJoinTracker_.hasPendingRow());
  input_ = std::move(batch);
  passingInputRowsInitialized_ = false;

  if (canReplaceWithDynamicFilter_) {
    replacedWithDynamicFilter_ = true;
    return;
  }

  if (table_->numDistinct() == 0) {
    if (probeRangePartition_) {
      if (!includingMiss_) {
        if (needLastProbeSideOutput()) {
          BOLT_CHECK_NOT_NULL(matchFlagSpiller_);
          matchFlagSpiller_->spill(0, accumulatedMatchFlag_);
        }
      } else if (needLastProbeSideOutput()) {
        auto* flags = accumulatedMatchFlag_->childAt(0)->as<FlatVector<bool>>();
        const auto numRows = input_->size();
        std::vector<vector_size_t> unmatchedIndices;
        unmatchedIndices.reserve(numRows);
        for (vector_size_t r = 0; r < numRows; ++r) {
          if (!flags->valueAtFast(r)) {
            unmatchedIndices.push_back(r);
          }
        }
        if (!unmatchedIndices.empty()) {
          const auto count =
              static_cast<vector_size_t>(unmatchedIndices.size());
          RowVectorPtr unmatchedBatch;
          if (count == numRows) {
            unmatchedBatch = input_;
          } else {
            auto indices = allocateIndices(count, pool());
            std::copy_n(
                unmatchedIndices.data(),
                count,
                indices->asMutable<vector_size_t>());
            unmatchedBatch = wrapAndCombineDict(count, indices, input_);
          }
          pendingUnmatchedOutput_ = buildUnmatchedProbeOutput(unmatchedBatch);
        }
      }
      input_.reset();
      return;
    }

    if (skipProbeOnEmptyBuild()) {
      if (isRightSemiProjectJoin(joinType_) && nullAware_ &&
          !probeSideHasNullKeys_) {
        auto nonNullRows = detectNonNullKeys(input_);
        if (nonNullRows.countSelected() < input_->size()) {
          probeSideHasNullKeys_ = true;
        }
      }
      input_.reset();
      return;
    }
    if (!filter_) {
      pendingUnmatchedOutput_ = buildUnmatchedProbeOutput(input_);
      input_.reset();
      return;
    }
    if (isLeftSemiProjectJoin(joinType_) || isAntiJoin(joinType_)) {
      decodeAndDetectNonNullKeys();
    }
    return;
  }

  probeCurrentInput(/*hasDecoded=*/false);
}

void BmHashProbe::advanceSpillInput() {
  RowVectorPtr batch;
  while (spillInputReader_->nextBatch(batch)) {
    if (!batch || batch->size() == 0) {
      continue;
    }
    if (probeRangePartition_ && needLastProbeSideOutput()) {
      if (spillMatchFlagReader_ != nullptr) {
        BOLT_CHECK(spillMatchFlagReader_->nextBatch(accumulatedMatchFlag_));
        BOLT_CHECK_EQ(accumulatedMatchFlag_->size(), batch->size());
      } else {
        prepareMatchFlag(batch->size(), accumulatedMatchFlag_);
      }
    }
    processInputBatch(std::move(batch));
    return;
  }

  recordSpillReadStatsDelta();
  if (probeRangePartition_ && needLastProbeSideOutput()) {
    spillMatchFlagReader_.reset();
    if (matchFlagSpiller_ != nullptr) {
      auto flagsPart = matchFlagSpiller_->finishSpill();
      Operator::recordSpillStats(matchFlagSpiller_->stats());
      spillMatchFlagReader_ = flagsPart.createUnorderedReader(pool());
      matchFlagSpiller_.reset();
    } else {
      accumulatedMatchFlag_.reset();
      tmpMatchFlagForFilter_.reset();
    }
  }
  spillInputExhausted_ = true;
}

RowVectorPtr BmHashProbe::getOutput() {
  if (state_ != State::kRunning) {
    return nullptr;
  }
  clearProjectedOutput();
  if (pendingUnmatchedOutput_ != nullptr) {
    return std::move(pendingUnmatchedOutput_);
  }
  if (input_ != nullptr) {
    return getOutputFromCurrentInput();
  }
  if (isSpillInput_ && !spillInputExhausted_) {
    advanceSpillInput();
    if (pendingUnmatchedOutput_ != nullptr) {
      return std::move(pendingUnmatchedOutput_);
    }
    if (input_ != nullptr) {
      return getOutputFromCurrentInput();
    }
    if (!spillInputExhausted_) {
      // Yield back to Driver::runInternal between spilled batches.
      return nullptr;
    }
  }

  const bool inputDone = isSpillInput_ ? spillInputExhausted_ : noMoreInput_;
  if (!inputDone) {
    return nullptr;
  }
  if (table_ != nullptr && needLastProbe()) {
    if (auto output = getBuildSideOutput()) {
      return output;
    }
  }
  if (publication_->roundKind == BmRoundKind::kRouteOnly) {
    finishRouteSpill();
  }
  finishCurrentRound();
  return nullptr;
}

void BmHashProbe::finishRouteSpill() {
  BOLT_CHECK_NOT_NULL(spiller_);
  SpillPartitionSet roundPartitions;
  spiller_->finishSpill(roundPartitions);
  const auto spillStats = spiller_->stats();
  BOLT_CHECK_EQ(spillStats.spillSortTimeUs, 0);
  BOLT_CHECK_EQ(spillStats.spillFillTimeUs, 0);
  Operator::recordSpillStats(spillStats);
  for (auto& [partId, partition] : roundPartitions) {
    const auto it = pendingBucketToId_.find(partId.partitionNumber());
    BOLT_CHECK(it != pendingBucketToId_.end());
    const auto [_, inserted] =
        probeSpillPartitions_.emplace(it->second, std::move(partition));
    BOLT_CHECK(inserted);
  }
}

void BmHashProbe::recordSpillReadStatsDelta() {
  if (!spillInputReader_) {
    return;
  }
  const uint64_t readTime = spillInputReader_->getSpillReadTime();
  const uint64_t decompressTime = spillInputReader_->getSpillDecompressTime();
  common::SpillReadStats delta;
  delta.spillReadTimeUs = readTime >= lastRecordedSpillReadTimeUs_
      ? readTime - lastRecordedSpillReadTimeUs_
      : 0;
  delta.spillDecompressTimeUs =
      decompressTime >= lastRecordedSpillDecompressTimeUs_
      ? decompressTime - lastRecordedSpillDecompressTimeUs_
      : 0;
  lastRecordedSpillReadTimeUs_ = readTime;
  lastRecordedSpillDecompressTimeUs_ = decompressTime;
  if (delta.spillReadTimeUs > 0 || delta.spillDecompressTimeUs > 0) {
    Operator::recordSpillReadStats(delta);
  }
}

void BmHashProbe::finishCurrentRound() {
  const bool wasTerminal = publication_->isTerminalRound;
  // Release HashProbeBase::table_ before finishRound checks use_count() == 1.
  resetProbeRoundState();
  spiller_.reset();
  spillHashFunction_.reset();
  pendingBucketToId_.clear();
  if (!reusingRangeProbeReader_) {
    spillInputReader_.reset();
  }
  joinBridge_->finishRound(std::move(publication_));
  if (wasTerminal ||
      joinBridge_->state() == BmHashJoinBridge::State::kFinished) {
    state_ = State::kFinish;
  } else {
    state_ = State::kWaitForBuild;
  }
}

void BmHashProbe::close() {
  if (closed_) {
    return;
  }
  closed_ = true;
  resetProbeRoundState();
  pendingUnmatchedOutput_.reset();
  spiller_.reset();
  spillHashFunction_.reset();
  pendingBucketToId_.clear();
  spillInputReader_.reset();
  probeSpillPartitions_.clear();
  reusingRangeProbeReader_ = false;
  publication_.reset();
  if (joinBridge_ && state_ != State::kFinish) {
    joinBridge_->cancel();
  }
  joinBridge_.reset();
  closeCommon();
}

} // namespace bytedance::bolt::exec::bm
