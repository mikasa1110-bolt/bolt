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

#include "bolt/exec/bm/BmHashBuild.h"
#include "bolt/common/process/ProcessBase.h"
#include "bolt/exec/HashTableSimd.h"

#include <folly/ScopeGuard.h>
#include <algorithm>
#include <optional>

#include "bolt/common/base/Exceptions.h"
#include "bolt/common/base/SpillStats.h"
#include "bolt/common/memory/bm/AllocateSize.h"
#include "bolt/common/testutil/TestValue.h"
#include "bolt/exec/OperatorUtils.h"
#include "bolt/exec/Task.h"
#include "bolt/exec/bm/BmHashTable.h"
#include "bolt/vector/LazyVector.h"

namespace bytedance::bolt::exec::bm {
namespace {

constexpr uint64_t kChunkHeapTargetBytes = 128ULL << 20;

uint32_t allocateBytes(memory::bm::AllocateSize size) {
  return static_cast<uint32_t>(memory::bm::allocateSizeBytes(size));
}

bool isBmRowContainerSupportedType(const TypePtr& type);

template <TypeKind Kind>
bool isBmRowContainerSupportedTypeKind(const TypePtr& type) {
  if constexpr (
      Kind == TypeKind::ARRAY || Kind == TypeKind::MAP ||
      Kind == TypeKind::ROW) {
    for (uint32_t i = 0; i < type->size(); ++i) {
      if (!isBmRowContainerSupportedType(type->childAt(i))) {
        return false;
      }
    }
    return true;
  } else if constexpr (
      Kind == TypeKind::VARCHAR || Kind == TypeKind::VARBINARY) {
    return true;
  } else if constexpr (
      Kind == TypeKind::UNKNOWN || !TypeTraits<Kind>::isPrimitiveType ||
      !TypeTraits<Kind>::isFixedWidth) {
    return false;
  } else {
    return true;
  }
}

bool isBmRowContainerSupportedType(const TypePtr& type) {
  return BOLT_DYNAMIC_TYPE_DISPATCH_ALL(
      isBmRowContainerSupportedTypeKind, type->kind(), type);
}

} // namespace

bool canUseBmHashJoin(
    const std::shared_ptr<const core::HashJoinNode>& joinNode,
    const core::QueryConfig& queryConfig) {
  if (joinNode == nullptr || !queryConfig.bmHashJoinEnabled() ||
      !queryConfig.bufferManagerEnabled()) {
    return false;
  }
  if (queryConfig.morselDrivenEnabled() || queryConfig.hybridJoinEnabled() ||
      queryConfig.isDataRetentionUpdateEnabled()) {
    return false;
  }
  if (joinNode->reusableHashTable() != nullptr ||
      joinNode->useHashTableCache()) {
    return false;
  }
  const auto schema = detail::makeBmHashBuildSchema(joinNode);
  for (const auto& type : schema.tableType->children()) {
    if (!isBmRowContainerSupportedType(type)) {
      return false;
    }
  }
  return true;
}

BmHashBuild::BmHashBuild(
    int32_t operatorId,
    DriverCtx* driverCtx,
    std::shared_ptr<const core::HashJoinNode> joinNode,
    std::shared_ptr<BmHashJoinBridge> joinBridge)
    : Operator(
          driverCtx,
          nullptr,
          operatorId,
          joinNode->id(),
          "BmHashBuild",
          joinNode->canSpill(driverCtx->queryConfig())
              ? driverCtx->makeSpillConfig(operatorId)
              : std::nullopt),
      joinNode_(std::move(joinNode)),
      schema_(detail::makeBmHashBuildSchema(joinNode_)),
      joinBridge_(std::move(joinBridge)),
      bufferManager_(driverCtx->bufferManager()),
      spillMemoryThreshold_(
          driverCtx->queryConfig().joinSpillMemoryThreshold()),
      spillStartPartitionBit_(
          driverCtx->queryConfig().spillStartPartitionBit()),
      spillNumPartitionBits_(driverCtx->queryConfig().spillNumPartitionBits()),
      maxSpillLevel_(driverCtx->queryConfig().maxSpillLevel()),
      supportSkew_(detail::bmJoinSupportsSkewPartition(
          schema_.joinType,
          driverCtx->queryConfig().isHashJoinSkewedPartitionEnabled())),
      preferredOutputBatchBytes_(
          driverCtx->queryConfig().preferredOutputBatchBytes()),
      outputReservationMultiple_(
          driverCtx->queryConfig().outputBatchMemoryReservationMultiple()),
      minTableSizeForParallelJoinBuild_(
          driverCtx->queryConfig().minTableRowsForParallelJoinBuild()),
      simdHashTableEnabled_(driverCtx->queryConfig().simdHashTableEnabled()),
      abandonBuildNoDupHashMinRows_(
          driverCtx->queryConfig().abandonBuildNoDupHashMinRows()),
      abandonBuildNoDupHashMinPct_(
          driverCtx->queryConfig().abandonBuildNoDupHashMinPct()),
      dedupActive_(schema_.dropDuplicates),
      batchHashes_(pool()) {
  BOLT_CHECK(pool()->trackUsage());
  BOLT_CHECK_NOT_NULL(bufferManager_);
  if (canSpill()) {
    BOLT_USER_CHECK_LE(
        static_cast<uint32_t>(spillStartPartitionBit_) +
            static_cast<uint32_t>(spillNumPartitionBits_),
        uint32_t{64},
        "BM hash join spill partition bits [{}, {}) exceed 64 bits",
        static_cast<uint32_t>(spillStartPartitionBit_),
        static_cast<uint32_t>(spillStartPartitionBit_) +
            static_cast<uint32_t>(spillNumPartitionBits_));
  }
  if (!joinBridge_) {
    joinBridge_ = std::dynamic_pointer_cast<BmHashJoinBridge>(
        operatorCtx_->task()->getCustomJoinBridge(
            driverCtx->splitGroupId, planNodeId()));
  }
  BOLT_CHECK_NOT_NULL(joinBridge_);
  joinBridge_->addBuilder();

  keyHashers_.reserve(schema_.keyTypes.size());
  for (size_t i = 0; i < schema_.keyTypes.size(); ++i) {
    keyHashers_.push_back(VectorHasher::create(
        schema_.keyTypes[i], schema_.sourceKeyChannels[i]));
  }
  analyzeKeys_ = detail::allKeysSupportValueIds(schema_);
  addRuntimeStat(
      "triggerDeduplicateInHashBuild",
      RuntimeCounter(schema_.dropDuplicates ? 1 : 0));
}

BmHashBuild::~BmHashBuild() {
  close();
}

void BmHashBuild::initialize() {
  Operator::initialize();
}

memory::MemoryPool* BmHashBuild::externalReclaimPool() const {
  return store_ ? store_->allocationPool().get() : nullptr;
}

bool BmHashBuild::canReclaim() const {
  if (!canSpill()) {
    return false;
  }
  if (phase_ == Phase::kSampling || phase_ == Phase::kWriting) {
    return true;
  }
  return phase_ == Phase::kRestoring && activeRestore_ != nullptr &&
      activeRestore_->isRepartitionWriting();
}

uint64_t BmHashBuild::dropDedup(const char* statName) {
  if (!dedup_ && !dedupActive_) {
    return 0;
  }
  dedupActive_ = false;
  if (!dedup_) {
    return 0;
  }
  const auto before = std::max<int64_t>(0, pool()->reservedBytes());
  dedup_.reset();
  pool()->release();
  const auto after = std::max<int64_t>(0, pool()->reservedBytes());
  if (statName != nullptr) {
    addRuntimeStat(statName, RuntimeCounter(1));
  }
  return before > after ? static_cast<uint64_t>(before - after) : 0;
}

bool BmHashBuild::reclaimableBytes(uint64_t& reclaimableBytes) const {
  if (!canReclaim()) {
    reclaimableBytes = 0;
    return false;
  }
  if (phase_ == Phase::kSampling) {
    const auto reserved =
        static_cast<uint64_t>(std::max<int64_t>(0, pool()->reservedBytes()));
    const uint64_t dedupBytes = dedup_ ? dedup_->memoryBytes() : 0;
    const uint64_t sampleBytes =
        pendingFirstBatch_ ? pendingFirstBatch_->estimateFlatSize() : 0;
    reclaimableBytes = std::max<uint64_t>(reserved, dedupBytes + sampleBytes);
    return true;
  }
  const uint64_t dedupBytes = (phase_ == Phase::kRestoring && activeRestore_)
      ? activeRestore_->dedupMemoryBytes()
      : (dedup_ ? std::max<uint64_t>(
                      dedup_->memoryBytes(),
                      static_cast<uint64_t>(
                          std::max<int64_t>(0, pool()->reservedBytes())))
                : 0);
  reclaimableBytes = store_->reclaimableBytes() + dedupBytes;
  return true;
}

void BmHashBuild::reclaim(
    uint64_t targetBytes,
    memory::MemoryReclaimer::Stats& /*stats*/) {
  if (!canReclaim()) {
    return;
  }
  if (phase_ == Phase::kRestoring && activeRestore_) {
    const uint64_t freed = activeRestore_->dropDedup();
    if (freed > 0) {
      addRuntimeStat("bmDedupDroppedByReclaim", RuntimeCounter(1));
    }
    if (targetBytes > 0 && freed >= targetBytes) {
      return;
    }
    const uint64_t storeTarget = targetBytes == 0 ? 0 : (targetBytes - freed);
    store_->reclaim(storeTarget);
    store_->allocationPool()->release();
    flushStoreSpillStats();
    return;
  }
  const uint64_t freed = dropDedup("bmDedupDroppedByReclaim");
  if (targetBytes > 0 && freed >= targetBytes) {
    return;
  }
  const bool wasSampling = phase_ == Phase::kSampling;
  if (wasSampling) {
    if (!pendingFirstBatch_) {
      return;
    }
    initializeStoreFromSample(/*singleBatch=*/false);
    // Release transient hash scratch before returning so sampling reclaim
    // cannot leave op->pool() reserved bytes higher than on entry.
    batchHashes_ = raw_vector<uint64_t>(pool());
    pool()->release();
  }
  const uint64_t storeTarget =
      (wasSampling || targetBytes == 0) ? 0 : (targetBytes - freed);
  store_->reclaim(storeTarget);
  store_->allocationPool()->release();
  flushStoreSpillStats();
}

void BmHashBuild::publishEarlyTermination() {
  if (publishedEarlyTermination_) {
    return;
  }
  publishedEarlyTermination_ = true;
  earlyTerminated_ = true;
  pendingFirstBatch_.reset();
  if (store_) {
    flushStoreSpillStats(/*checkLimit=*/false);
    recordStoreSummaryStats();
    store_.reset();
  }
  joinBridge_->publishEarlyTermination(
      detail::makeBmPublicationMetadata(
          schema_, HashBitRange(0, 0), /*hasAnyBuildRows=*/false),
      buildSummary_);
  phase_ = Phase::kWaitForProbe;
}

RowVectorPtr BmHashBuild::prepareTableBatch(
    const RowVectorPtr& input,
    bool& hasNullKeys,
    bool& keysDecodedForBatch) {
  const auto numRows = input->size();
  activeRows_.resize(numRows);
  activeRows_.setAll();
  nonNullRows_.resize(numRows);
  nonNullRows_.setAll();
  hasNullKeys = false;
  keysDecodedForBatch = false;

  std::vector<VectorPtr> loadedKeys;
  loadedKeys.reserve(keyHashers_.size());
  for (size_t i = 0; i < keyHashers_.size(); ++i) {
    const auto channel = schema_.sourceKeyChannels[i];
    auto keyVec = BaseVector::loadedVectorShared(input->childAt(channel));
    keyHashers_[i]->decode(*keyVec, activeRows_);
    loadedKeys.push_back(std::move(keyVec));
  }

  // In retainNullKeys multi-key joins (RIGHT/FULL/RIGHT SEMI PROJECT),
  // deselectRowsWithNulls() shrinks nonNullRows_ after column 0 nulls before
  // calling later columns' decodedVector().nulls(&nonNullRows_), which would
  // cache an incomplete allNulls_ bitmap with stale bits for deselected rows.
  // Materialize full allNulls_ over activeRows_ up front.
  if (schema_.retainNullKeys && keyHashers_.size() > 1) {
    for (auto& hasher : keyHashers_) {
      if (hasher->decodedVector().mayHaveNulls()) {
        hasher->decodedVector().nulls(&activeRows_);
      }
    }
  }
  deselectRowsWithNulls(keyHashers_, nonNullRows_);
  const auto nonNullCount = nonNullRows_.countSelected();
  if (nonNullCount < numRows) {
    hasNullKeys = true;
    buildSummary_.hasNullKeys = true;
    stats_.wlock()->numNullKeys +=
        static_cast<uint64_t>(numRows - nonNullCount);
    if (isAntiJoin(schema_.joinType) && schema_.nullAware &&
        !schema_.hasFilter) {
      return nullptr;
    }
    if (!schema_.retainNullKeys && nonNullCount == 0) {
      return nullptr;
    }
  }

  const bool filterNulls =
      hasNullKeys && !schema_.retainNullKeys && nonNullCount < numRows;

  std::vector<VectorPtr> tableChildren;
  tableChildren.reserve(schema_.tableType->size());
  for (auto& keyVec : loadedKeys) {
    tableChildren.push_back(std::move(keyVec));
  }
  for (const auto channel : schema_.sourceDependentChannels) {
    auto dep = input->childAt(channel);
    if (filterNulls && isLazyNotLoaded(*dep)) {
      LazyVector::ensureLoadedRows(dep, nonNullRows_);
    }
    dep = BaseVector::loadedVectorShared(dep);
    tableChildren.push_back(std::move(dep));
  }

  if (filterNulls) {
    auto indices = allocateIndices(nonNullCount, pool());
    auto* rawIndices = indices->asMutable<vector_size_t>();
    vector_size_t outIdx = 0;
    nonNullRows_.applyToSelected(
        [&](vector_size_t row) { rawIndices[outIdx++] = row; });
    return wrapAndCombineDict(
        nonNullCount, indices, schema_.tableType, tableChildren, pool());
  }

  keysDecodedForBatch = true;
  return std::make_shared<RowVector>(
      pool(), schema_.tableType, nullptr, numRows, std::move(tableChildren));
}

void BmHashBuild::addInput(RowVectorPtr input) {
  if (earlyTerminated_ || !input || input->size() == 0) {
    return;
  }
  buildSummary_.hasAnyInputRows = true;

  bool hasNullKeys = false;
  bool keysDecodedForBatch = false;
  auto tableBatch = prepareTableBatch(input, hasNullKeys, keysDecodedForBatch);
  if (hasNullKeys && isAntiJoin(schema_.joinType) && schema_.nullAware &&
      !schema_.hasFilter) {
    publishEarlyTermination();
    return;
  }
  if (!tableBatch || tableBatch->size() == 0) {
    return;
  }

  if (dedupActive_) {
    if (!dedup_) {
      dedup_ = std::make_unique<detail::BmKeyDedup>(
          schema_.keyTypes, pool(), simdHashTableEnabled_);
    }
    bool reserved = true;
    if (canSpill()) {
      Operator::ReclaimableSectionGuard guard(this);
      reserved = dedup_->reserveFor(tableBatch);
    }
    if (!dedup_) {
      // Arbitration dropped dedup_ via reclaim() during reserveFor(). If we
      // were in kSampling, reclaim() also flushed pendingFirstBatch_ via a
      // stack-local batch that re-bound keyHashers_ and is now destroyed.
      keysDecodedForBatch = false;
      pool()->release();
    } else if (!reserved) {
      dropDedup("bmDedupAbandonedByMemory");
    } else {
      vector_size_t newCount = 0;
      auto newIndices = dedup_->filterNew(tableBatch, newCount);
      pool()->release();
      if (dedup_->shouldAbandonEarly(
              abandonBuildNoDupHashMinRows_, abandonBuildNoDupHashMinPct_)) {
        dropDedup("earlyAbandonDeduplicateInHashBuild");
      }
      if (newCount == 0) {
        return;
      }
      if (newCount < tableBatch->size()) {
        tableBatch = wrapAndCombineDict(newCount, newIndices, tableBatch);
        // Dictionary wrapping invalidates keyHashers_ decode cache.
        keysDecodedForBatch = false;
      }
    }
  }

  // HashProbeBase::setupDynamicFilters() only runs when hashMode() !=
  // HashMode::kHash, and any key with !mayUseValueIds() forces kHash for
  // the whole table. Run after dedup_ so high-duplication inputs only
  // analyze surviving unique rows; stop once any key overflows.
  if (analyzeKeys_) {
    const auto batchRows = tableBatch->size();
    activeRows_.resize(batchRows);
    activeRows_.setAll();
    if (batchHashes_.size() < static_cast<size_t>(batchRows)) {
      batchHashes_.resize(batchRows);
    }
    bool decodedAll = !keysDecodedForBatch;
    for (size_t k = 0; k < keyHashers_.size(); ++k) {
      if (!analyzeKeys_) {
        decodedAll = false;
        break;
      }
      if (!keysDecodedForBatch) {
        keyHashers_[k]->decode(*tableBatch->childAt(k), activeRows_);
      }
      keyHashers_[k]->computeValueIds(activeRows_, batchHashes_);
      analyzeKeys_ = keyHashers_[k]->mayUseValueIds();
    }
    if (decodedAll) {
      keysDecodedForBatch = true;
    }
  }

  if (phase_ == Phase::kSampling) {
    if (!pendingFirstBatch_) {
      pendingFirstBatch_ = std::move(tableBatch);
      return;
    }
    initializeStoreFromSample(/*singleBatch=*/false);
    // initializeStoreFromSample re-decoded pendingFirstBatch_ in keyHashers_.
    keysDecodedForBatch = false;
  }

  appendToStore(tableBatch, keysDecodedForBatch);
}

BmInitialPartitionPlan BmHashBuild::computeInitialPlan(bool singleBatch) const {
  // Matches AllocationTraits::kHugePageSize for 2 MiB THP huge pages while
  // halving average chunk tail waste compared to 4 MiB heap blocks.
  constexpr uint32_t kDefaultJoinHeapBlockSize = 2U << 20;
  const auto referenceBudget = detail::computeBmReferenceBudgetBytes(
      operatorCtx_->task()->pool(),
      pool()->parent(),
      spillMemoryThreshold_,
      store_ ? store_->allocationPool().get() : nullptr);

  BmInitialPartitionPlan plan;
  plan.rowBlockSize = allocateBytes(memory::bm::AllocateSize::kLarge);
  plan.heapBlockSize = kDefaultJoinHeapBlockSize;
  plan.chunkHeapTargetBytes = kChunkHeapTargetBytes;

  const auto flatBytes =
      pendingFirstBatch_ ? pendingFirstBatch_->estimateFlatSize() : uint64_t{0};
  const auto numSampleRows = pendingFirstBatch_
      ? static_cast<uint64_t>(pendingFirstBatch_->size())
      : 0;

  if (singleBatch) {
    bool fitsSinglePartition = !canSpill() || referenceBudget == 0;
    if (!fitsSinglePartition) {
      const auto admission = detail::estimateBmBuildTableAdmission(
          schema_,
          numSampleRows,
          preferredOutputBatchBytes_,
          outputReservationMultiple_,
          flatBytes);
      fitsSinglePartition = flatBytes <= referenceBudget &&
          admission.reservationBytes <= referenceBudget - flatBytes;
    }
    if (fitsSinglePartition) {
      plan.partitionBits = HashBitRange(0, 0);
      return plan;
    }
  }

  const uint8_t numBits = canSpill() ? spillNumPartitionBits_ : 0;
  if (numBits == 0) {
    plan.partitionBits = HashBitRange(0, 0);
  } else {
    const uint32_t endBit = static_cast<uint32_t>(spillStartPartitionBit_) +
        static_cast<uint32_t>(numBits);
    BOLT_CHECK_LE(endBit, uint32_t{64});
    plan.partitionBits =
        HashBitRange(spillStartPartitionBit_, static_cast<uint8_t>(endBit));
  }
  return plan;
}

void BmHashBuild::initializeStoreFromSample(bool singleBatch) {
  BOLT_CHECK(phase_ == Phase::kSampling);
  initialPlan_ = computeInitialPlan(singleBatch);
  const auto numPartitions = initialPlan_.partitionBits.numPartitions();

  store_ = BmJoinStore::create(
      schema_.tableType->children(),
      schema_.nullableColumns,
      static_cast<uint32_t>(schema_.keyTypes.size()),
      operatorCtx_->task()->pool()->shared_from_this(),
      bufferManager_,
      initialPlan_.rowBlockSize,
      initialPlan_.heapBlockSize,
      schema_.hasNextRowPointer,
      schema_.hasProbedFlag,
      schema_.cacheHash,
      initialPlan_.chunkHeapTargetBytes);
  store_->preparePartitions(
      {initialPlan_.partitionBits.begin(),
       initialPlan_.partitionBits.numBits()});
  if (!canSpill()) {
    store_->closeWriting();
  }

  partitionRows_.resize(numPartitions);
  partitionHashes_.resize(numPartitions);
  phase_ = Phase::kWriting;

  auto firstBatch = std::move(pendingFirstBatch_);
  pendingFirstBatch_.reset();
  if (firstBatch && firstBatch->size() > 0) {
    appendToStore(firstBatch);
  }
}

void BmHashBuild::computeBatchHashes(
    const RowVectorPtr& batch,
    bool keysAlreadyDecoded) {
  const auto numRows = batch->size();
  activeRows_.resize(numRows);
  activeRows_.setAll();
  batchHashes_.resize(numRows);

  const bool useSimd = simdHashTableEnabled_ && process::hasAvx2();
  for (size_t k = 0; k < keyHashers_.size(); ++k) {
    if (!keysAlreadyDecoded) {
      keyHashers_[k]->decode(*batch->childAt(k), activeRows_);
    }
    bool handled = false;
    if (useSimd) {
      handled = hash_table_simd::tryHash(
          *keyHashers_[k], activeRows_, k > 0, batchHashes_.data());
    }
    if (!handled) {
      keyHashers_[k]->hash(activeRows_, k > 0, batchHashes_);
    }
  }
}

void BmHashBuild::maybeSpillAtMemoryThreshold() {
  if (!canSpill() || spillMemoryThreshold_ == 0 || store_ == nullptr) {
    return;
  }
  bool spilled = false;
  while (store_->reclaimableBytes() > 0) {
    const uint64_t opUsed =
        static_cast<uint64_t>(std::max<int64_t>(0, pool()->currentBytes()));
    const uint64_t logicalUsed = store_->activeLogicalUsedBytes();
    if (logicalUsed <= spillMemoryThreshold_ &&
        opUsed <= spillMemoryThreshold_ - logicalUsed) {
      break;
    }
    if (store_->reclaim(1) == 0) {
      break;
    }
    spilled = true;
  }
  if (spilled) {
    store_->allocationPool()->release();
  }
}

void BmHashBuild::appendToStore(
    const RowVectorPtr& batch,
    bool keysAlreadyDecoded) {
  const auto numRows = batch->size();
  if (numRows == 0) {
    return;
  }
  // Driver sets nonReclaimableSection_ = true around addInput(); allow the
  // memory arbitrator to reclaim from store_ during BM appends only when
  // spilling is permitted.
  std::optional<Operator::ReclaimableSectionGuard> reclaimGuard;
  if (canSpill()) {
    reclaimGuard.emplace(this);
  }

  const auto numPartitions = initialPlan_.partitionBits.numPartitions();
  const bool needHashes = schema_.cacheHash || numPartitions > 1;
  if (needHashes) {
    computeBatchHashes(batch, keysAlreadyDecoded);
  }

  if (numPartitions == 1) {
    if (schema_.cacheHash) {
      store_->appendBatch(
          0, batch, {batchHashes_.data(), static_cast<size_t>(numRows)});
    } else {
      store_->appendBatch(0, batch);
    }
    totalAppendedRows_ += static_cast<uint64_t>(numRows);
    maybeSpillAtMemoryThreshold();
    BOLT_TEST_ADJUST(
        "bytedance::bolt::exec::bm::BmHashBuild::appendToStore", this);
    flushStoreSpillStats();
    return;
  }

  for (auto& rows : partitionRows_) {
    rows.clear();
  }
  for (auto& hashes : partitionHashes_) {
    hashes.clear();
  }
  for (vector_size_t r = 0; r < numRows; ++r) {
    const auto p =
        initialPlan_.partitionBits.partition(batchHashes_[r], numPartitions);
    BOLT_DCHECK_GE(p, 0);
    partitionRows_[p].push_back(r);
    if (schema_.cacheHash) {
      partitionHashes_[p].push_back(batchHashes_[r]);
    }
  }

  std::vector<BmJoinStore::PartitionBatch> batches;
  batches.reserve(numPartitions);
  for (PartitionId p = 0; p < numPartitions; ++p) {
    if (partitionRows_[p].empty()) {
      continue;
    }
    const auto count = static_cast<vector_size_t>(partitionRows_[p].size());
    RowVectorPtr childBatch;
    if (count == numRows) {
      childBatch = batch;
    } else {
      auto indices = allocateIndices(count, pool());
      std::copy_n(
          partitionRows_[p].data(), count, indices->asMutable<vector_size_t>());
      childBatch = wrapAndCombineDict(count, indices, batch);
    }
    folly::Range<const uint64_t*> hashRange;
    if (schema_.cacheHash) {
      hashRange = {partitionHashes_[p].data(), partitionHashes_[p].size()};
    }
    batches.push_back(BmJoinStore::PartitionBatch{
        .partition = p,
        .input = std::move(childBatch),
        .fullHashes = hashRange,
        .varBytes = std::nullopt,
    });
  }
  if (!batches.empty()) {
    uint64_t totalBatchVarBytes = 0;
    const auto& storePlans = store_->sharedContainer()->layout().columns();
    bool hasVarColumns = false;
    bool allStringVarCols = true;
    for (size_t col = 0; col < storePlans.size(); ++col) {
      if (!storePlans[col].variableWidth) {
        continue;
      }
      hasVarColumns = true;
      const auto kind = schema_.tableType->childAt(col)->kind();
      if (kind != TypeKind::VARCHAR && kind != TypeKind::VARBINARY) {
        allStringVarCols = false;
        break;
      }
    }
    if (hasVarColumns) {
      if (allStringVarCols) {
        partitionVarBytes_.assign(numPartitions, 0);
        activeRows_.resize(numRows);
        activeRows_.setAll();
        DecodedVector decoded;
        for (size_t col = 0; col < storePlans.size(); ++col) {
          if (!storePlans[col].variableWidth) {
            continue;
          }
          decoded.decode(*batch->childAt(col), activeRows_);
          const bool mayHaveNulls =
              storePlans[col].nullable && decoded.mayHaveNulls();
          for (PartitionId p = 0; p < numPartitions; ++p) {
            uint64_t colBytes = 0;
            for (const auto row : partitionRows_[p]) {
              if (mayHaveNulls && decoded.isNullAt(row)) {
                continue;
              }
              const auto sv = decoded.valueAt<StringView>(row);
              if (!sv.isInline()) {
                colBytes += sv.size();
              }
            }
            partitionVarBytes_[p] += colBytes;
          }
        }
        for (auto& pb : batches) {
          pb.varBytes = partitionVarBytes_[pb.partition];
        }
      } else {
        totalBatchVarBytes = batch->estimateFlatSize();
      }
    }
    store_->appendBatches(batches, totalBatchVarBytes);
    totalAppendedRows_ += static_cast<uint64_t>(numRows);
    maybeSpillAtMemoryThreshold();
  }
  BOLT_TEST_ADJUST(
      "bytedance::bolt::exec::bm::BmHashBuild::appendToStore", this);
  flushStoreSpillStats();
}

bool BmHashBuild::tryPublishResident() {
  if (!store_->canUseAppendedRows()) {
    return false;
  }
  // Keep nonReclaimableSection_ = true and disarm the store reclaimer before
  // Phase A reservation so arbitration cannot spill segments out from under
  // takeResidentRows().
  store_->closeWriting();

  const auto estimate = detail::estimateBmBuildTableAdmission(
      schema_,
      totalAppendedRows_,
      preferredOutputBatchBytes_,
      outputReservationMultiple_,
      store_->activeLogicalUsedBytes());
  auto reservation =
      detail::BmTableReservation::tryReserve(pool(), estimate.reservationBytes);
  uint64_t protectedHeadroomBytes = estimate.outputHeadroomBytes;
  if (!reservation) {
    if (canSpill()) {
      return false;
    }
    protectedHeadroomBytes = 0;
    reservation = detail::BmTableReservation::tryReserve(pool(), 0);
  }

  store_->finalizeRetainingPins();
  auto rows = store_->takeResidentRows();
  auto table = detail::createBmBuildTable(
      schema_,
      store_->sharedContainer(),
      std::move(rows),
      pool(),
      minTableSizeForParallelJoinBuild_,
      std::move(keyHashers_),
      /*hashersAlreadyAnalyzed=*/true,
      simdHashTableEnabled_,
      protectedHeadroomBytes);

  // Phase B: release transient build/output headroom immediately; BmRowSpan
  // retains zero O(numRows) row-pointer vector memory.
  reservation->release();

  reservation.reset();
  auto backing = std::make_unique<detail::ResidentBacking>(store_);
  joinBridge_->publishResident(
      detail::makeBmPublicationMetadata(
          schema_, initialPlan_.partitionBits, totalAppendedRows_ > 0),
      buildSummary_,
      std::move(table),
      std::move(backing));
  phase_ = Phase::kWaitForProbe;
  return true;
}

void BmHashBuild::publishSpilledRoute() {
  auto allPartitions = store_->spillAll();
  flushStoreSpillStats();
  std::vector<BmStoredRows> nonEmpty;
  nonEmpty.reserve(allPartitions.size());
  for (auto& part : allPartitions) {
    if (part.numRows() > 0) {
      nonEmpty.push_back(std::move(part));
    }
  }
  if (nonEmpty.empty()) {
    publishEarlyTermination();
    return;
  }
  const auto siblingStats = computeBmSiblingStats(nonEmpty);
  std::vector<BmRestoreItem> rootItems;
  rootItems.reserve(nonEmpty.size());
  for (auto& part : nonEmpty) {
    rootItems.push_back(BmRestoreItem{std::move(part), 0, siblingStats});
  }
  joinBridge_->publishRouteOnly(
      detail::makeBmPublicationMetadata(
          schema_, initialPlan_.partitionBits, totalAppendedRows_ > 0),
      buildSummary_,
      std::move(rootItems));
  phase_ = Phase::kRestoring;
}

void BmHashBuild::noMoreInput() {
  if (noMoreInput_) {
    return;
  }
  Operator::noMoreInput();
  buildSummary_.inputComplete = true;

  if (publishedEarlyTermination_) {
    return;
  }
  dedup_.reset();
  dedupActive_ = false;
  pool()->release();
  if (phase_ == Phase::kSampling) {
    if (!pendingFirstBatch_) {
      publishEarlyTermination();
      return;
    }
    initializeStoreFromSample(/*singleBatch=*/true);
  }
  if (totalAppendedRows_ == 0) {
    publishEarlyTermination();
    return;
  }
  if (!canSpill()) {
    BOLT_CHECK(
        store_->canUseAppendedRows(),
        "Non-spillable BM hash build must not spill during input");
    BOLT_CHECK(tryPublishResident());
    return;
  }
  if (store_->canUseAppendedRows() && tryPublishResident()) {
    return;
  }
  publishSpilledRoute();
}

BmRestorePolicy BmHashBuild::makeRestorePolicy() const {
  return BmRestorePolicy{
      .supportSkew = supportSkew_,
      .maxSpillLevel = maxSpillLevel_,
      .spillStartPartitionBit = spillStartPartitionBit_,
      .spillNumPartitionBits = spillNumPartitionBits_,
      .preferredOutputBatchBytes = preferredOutputBatchBytes_,
      // Initial resident admission uses the full outputReservationMultiple_
      // (default 8) like Legacy HashBuild. During spill restore, the probe
      // upstream is already exhausted and single-driver Probe constructs at
      // most one output batch at a time; cap BM restore headroom at 1 output
      // batch (further bounded by logicalBytes / 2) so Probe stays safe from
      // OOM without needlessly reserving a second batch.
      .outputReservationMultiple =
          std::min<uint64_t>(1, outputReservationMultiple_),
      .minTableSizeForParallelJoinBuild = minTableSizeForParallelJoinBuild_,
      .simdHashTableEnabled = simdHashTableEnabled_,
      .abandonBuildNoDupHashMinRows = abandonBuildNoDupHashMinRows_,
      .abandonBuildNoDupHashMinPct = abandonBuildNoDupHashMinPct_,
  };
}

BlockingReason BmHashBuild::isBlocked(ContinueFuture* future) {
  while (phase_ == Phase::kWaitForProbe || phase_ == Phase::kRestoring) {
    auto polled = joinBridge_->restoreInputOrFuture(future);
    if (!polled.has_value()) {
      return BlockingReason::kWaitForJoinProbe;
    }
    if (polled->noMore) {
      activeRestore_.reset();
      flushStoreSpillStats();
      recordStoreSummaryStats();
      phase_ = Phase::kFinished;
      return BlockingReason::kNotBlocked;
    }
    phase_ = Phase::kRestoring;
    activeRestore_ = std::make_unique<BmRestoreBuild>(
        schema_,
        store_,
        joinBridge_,
        pool(),
        makeRestorePolicy(),
        std::move(*polled->item),
        buildSummary_,
        &nonReclaimableSection_);
    auto restoreGuard = folly::makeGuard([&]() {
      activeRestore_.reset();
      flushStoreSpillStats(/*checkLimit=*/false);
    });
    activeRestore_->run();
    restoreGuard.dismiss();
    if (!reportedSkewRangePartition_ &&
        activeRestore_->stats().rangeSplitCount > 0) {
      reportedSkewRangePartition_ = true;
      addRuntimeStat("skewedHashBuildUsingRangePartition", RuntimeCounter(1));
    }
    activeRestore_.reset();
    flushStoreSpillStats();
  }
  return BlockingReason::kNotBlocked;
}

void BmHashBuild::flushStoreSpillStats(bool checkLimit) {
  if (!store_) {
    return;
  }
  const auto delta = store_->takePendingSpillStats();
  if (delta.spillRuns == 0 && delta.spilledRows == 0 &&
      delta.spilledBytes == 0 && delta.spilledInputBytes == 0) {
    return;
  }
  if (noMoreInput_) {
    Operator::recordSpillStats(delta);
  } else {
    // Operator::recordSpillStats asserts noMoreInput_; during build-time
    // reclaim update the exact same non-time spill fields directly.
    auto lockedStats = stats_.wlock();
    lockedStats->spilledInputBytes += delta.spilledInputBytes;
    lockedStats->spilledBytes += delta.spilledBytes;
    lockedStats->spilledRows += delta.spilledRows;
    lockedStats->spilledPartitions += delta.spilledPartitions;
    lockedStats->spilledFiles += delta.spilledFiles;
    if (delta.spillWrites != 0) {
      lockedStats->addRuntimeStat(
          Operator::kSpillWrites,
          RuntimeCounter{static_cast<int64_t>(delta.spillWrites)});
    }
    if (delta.spillRuns != 0) {
      lockedStats->addRuntimeStat(
          "spillRuns", RuntimeCounter{static_cast<int64_t>(delta.spillRuns)});
      common::updateGlobalSpillRunStats(delta.spillRuns);
    }
  }
  if (checkLimit && spillConfig_.has_value() && delta.spilledBytes > 0) {
    spillConfig_->updateAndCheckSpillLimitCb(delta.spilledBytes);
  }
}

void BmHashBuild::recordStoreSummaryStats() {
  if (recordedSummaryStats_ || !store_) {
    return;
  }
  recordedSummaryStats_ = true;
  const auto appendStats = store_->appendStats();
  const auto reclaimStats = store_->reclaimStats();
  auto lockedStats = stats_.wlock();
  lockedStats->addRuntimeStat(
      "bmAppendCount",
      RuntimeCounter{static_cast<int64_t>(appendStats.appendCount)});
  lockedStats->addRuntimeStat(
      "bmAppendNetAllocatedBytes",
      RuntimeCounter{
          static_cast<int64_t>(appendStats.netAllocatedBytes),
          RuntimeCounter::Unit::kBytes});
  lockedStats->addRuntimeStat(
      "bmReclaimCalls",
      RuntimeCounter{static_cast<int64_t>(reclaimStats.callCount)});
  lockedStats->addRuntimeStat(
      "bmReclaimedBytes",
      RuntimeCounter{
          static_cast<int64_t>(reclaimStats.reclaimedBytes),
          RuntimeCounter::Unit::kBytes});
}

void BmHashBuild::close() {
  if (closed_) {
    return;
  }
  closed_ = true;
  if (activeRestore_) {
    activeRestore_->cancel();
    activeRestore_.reset();
  }
  flushStoreSpillStats(/*checkLimit=*/false);
  recordStoreSummaryStats();
  dedup_.reset();
  dedupActive_ = false;
  pendingFirstBatch_.reset();
  store_.reset();
  if (joinBridge_ && phase_ != Phase::kFinished) {
    joinBridge_->cancel();
  }
  joinBridge_.reset();
  Operator::close();
}

} // namespace bytedance::bolt::exec::bm
