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

#include "bolt/common/base/BitUtil.h"
#include "bolt/common/base/CheckedArithmetic.h"
#include "bolt/common/base/Exceptions.h"
#include "bolt/common/testutil/TestValue.h"
#include "bolt/exec/Driver.h"
#include "bolt/exec/Task.h"

#include <fmt/format.h>
#include <folly/ScopeGuard.h>
#include <folly/small_vector.h>
#include <glog/logging.h>

#include <algorithm>
#include <atomic>
#include <limits>

namespace bytedance::bolt::exec::bm {
namespace {

std::atomic<uint64_t> kNextAllocationPoolId{0};

// Worst-case BM block bytes BmRowContainer can allocate from allocationPool_
// during a single disarmed partition append call (row-block boundary or
// chunkHeapTargetBytes rotation plus variable-width heap blocks).
uint64_t worstCasePartitionAppendBlockBytes(
    uint64_t batchRows,
    uint64_t varBytes,
    uint64_t rowsPerChunk,
    uint32_t rowBlockSize,
    uint32_t heapBlockSize,
    bool hasVarCols,
    uint64_t chunkHeapTargetBytes) {
  if (batchRows == 0) {
    return 0;
  }
  const uint64_t safeHeapBlock = std::max<uint64_t>(1, heapBlockSize);
  const uint64_t extraRowChunks =
      batchRows / std::max<uint64_t>(1, rowsPerChunk);
  const uint64_t extraHeapBlocks = hasVarCols ? (varBytes / safeHeapBlock) : 0;
  const uint64_t extraHeapChunks = (hasVarCols && chunkHeapTargetBytes > 0)
      ? std::min<uint64_t>(batchRows, varBytes / chunkHeapTargetBytes)
      : 0;
  const uint64_t maxNewChunks = checkedPlus<uint64_t>(
      uint64_t{1},
      checkedPlus<uint64_t>(
          extraRowChunks, extraHeapChunks, "BM append chunk count"),
      "BM append max chunks");
  const uint64_t rowBytes = checkedMultiply<uint64_t>(
      maxNewChunks, rowBlockSize, "BM append row block bound");
  if (!hasVarCols) {
    return rowBytes;
  }
  const uint64_t maxNewHeapBlocks = checkedPlus<uint64_t>(
      checkedPlus<uint64_t>(
          uint64_t{1}, maxNewChunks, "BM append base heap blocks"),
      extraHeapBlocks,
      "BM append max heap blocks");
  const uint64_t heapBytes = checkedMultiply<uint64_t>(
      maxNewHeapBlocks, heapBlockSize, "BM append heap block bound");
  return checkedPlus<uint64_t>(rowBytes, heapBytes, "BM append block bound");
}

} // namespace

struct BmJoinStore::PartitionState {
  uint64_t id;
  uint64_t parentId;
  PartitionBitRange bits;
  PartitionId partition;
  uint64_t numRows{0};
  uint64_t logicalBytes{0};
  bool logicalBytesFrozen{false};
  std::vector<SegmentId> segments;
  std::vector<SegmentRowRange> ranges;
  std::vector<ChunkInfo> chunkInfos;
  DescriptorKind kind{DescriptorKind::kPartition};
  struct RangeState {
    uint64_t rangeOrdinal{0};
    bool lastRange{false};
    std::shared_ptr<PartitionState> rangeParent;
    bool rangesPublished{false};
    bool rangesPreparing{false};
    uint64_t remainingRanges{0};
    std::vector<size_t> parentChunkIndices;
    std::vector<std::pair<SegmentId, ChunkId>> chunkIds;
    std::vector<uint32_t> chunkRefCounts;
  };
  RangeState range;
  bool published{false};
  bool consumed{false};
  std::shared_ptr<detail::BmJoinReadLease> readLease =
      std::make_shared<detail::BmJoinReadLease>();
};

BmJoinStoreRangeDraft::BmJoinStoreRangeDraft(
    BmStoredRows parent,
    std::vector<BmStoredRows> descriptors)
    : parent_(std::move(parent)), descriptors_(std::move(descriptors)) {}

BmJoinStoreRangeDraft::BmJoinStoreRangeDraft(
    BmJoinStoreRangeDraft&& other) noexcept
    : parent_(std::move(other.parent_)),
      descriptors_(std::move(other.descriptors_)),
      active_(other.active_) {
  other.active_ = false;
}

BmJoinStoreRangeDraft& BmJoinStoreRangeDraft::operator=(
    BmJoinStoreRangeDraft&& other) noexcept {
  if (this != &other) {
    rollback();
    parent_ = std::move(other.parent_);
    descriptors_ = std::move(other.descriptors_);
    active_ = other.active_;
    other.active_ = false;
  }
  return *this;
}

BmJoinStoreRangeDraft::~BmJoinStoreRangeDraft() {
  rollback();
}

void BmJoinStoreRangeDraft::rollback() noexcept {
  if (!active_) {
    return;
  }
  try {
    parent_.owner_->abortRanges(std::move(*this));
  } catch (...) {
  }
}

std::shared_ptr<BmJoinStore> BmJoinStore::create(
    std::vector<TypePtr> types,
    std::vector<bool> nullable,
    uint32_t numKeyColumns,
    std::shared_ptr<memory::MemoryPool> poolOwner,
    std::shared_ptr<memory::bm::BufferManager> bufferManager,
    uint32_t rowBlockSize,
    uint32_t heapBlockSize,
    bool hasNextRowPointer,
    bool hasProbedFlag,
    bool hasCachedHash,
    uint64_t chunkHeapTargetBytes) {
  BOLT_CHECK_NOT_NULL(poolOwner);
  BOLT_CHECK_NOT_NULL(bufferManager);
  return std::shared_ptr<BmJoinStore>(new BmJoinStore(
      std::move(types),
      std::move(nullable),
      numKeyColumns,
      std::move(poolOwner),
      std::move(bufferManager),
      rowBlockSize,
      heapBlockSize,
      hasNextRowPointer,
      hasProbedFlag,
      hasCachedHash,
      chunkHeapTargetBytes));
}

BmJoinStore::BmJoinStore(
    std::vector<TypePtr> types,
    std::vector<bool> nullable,
    uint32_t numKeyColumns,
    std::shared_ptr<memory::MemoryPool> poolOwner,
    std::shared_ptr<memory::bm::BufferManager> bufferManager,
    uint32_t rowBlockSize,
    uint32_t heapBlockSize,
    bool hasNextRowPointer,
    bool hasProbedFlag,
    bool hasCachedHash,
    uint64_t chunkHeapTargetBytes)
    : poolOwner_(std::move(poolOwner)),
      bufferManager_(bufferManager),
      allocationPool_(bufferManager_->addOperatorPool(fmt::format(
          "bm_join_store_{}",
          kNextAllocationPoolId.fetch_add(1, std::memory_order_relaxed)))),
      container_(
          std::move(types),
          std::move(nullable),
          numKeyColumns,
          std::move(bufferManager),
          memory::bm::MemoryTag::kHashBuild,
          rowBlockSize,
          heapBlockSize,
          allocationPool_,
          chunkHeapTargetBytes,
          hasNextRowPointer,
          hasProbedFlag,
          hasCachedHash),
      reclaimer_(std::make_unique<BmJoinStoreReclaimer>(*this)),
      rowBlockSize_(rowBlockSize),
      heapBlockSize_(heapBlockSize),
      chunkHeapTargetBytes_(chunkHeapTargetBytes) {}

BmJoinStore::~BmJoinStore() = default;

std::shared_ptr<BmRowContainer> BmJoinStore::sharedContainer() {
  return std::shared_ptr<BmRowContainer>(shared_from_this(), &container_);
}

BmJoinStore::PartitionState& BmJoinStore::validate(
    const BmStoredRows& partition) const {
  BOLT_CHECK(partition.owner_.get() == this, "Foreign RestoreDescriptor owner");
  BOLT_CHECK_NOT_NULL(partition.state_);
  BOLT_CHECK(!partition.state_->consumed, "RestoreDescriptor already consumed");
  return *partition.state_;
}

void BmJoinStore::preparePartitions(
    PartitionBitRange bits,
    const BmStoredRows* parent) {
  reclaimer_->disarmAndWait();
  BOLT_CHECK(
      roundState_ != RoundState::kFailed,
      "Cannot restart a failed BM append round");
  BOLT_CHECK(
      roundState_ != RoundState::kWriting, "Previous round is still writing");
  BOLT_CHECK(!parent_, "Previous child round has not been committed");
  BOLT_CHECK_LE(bits.count, 12, "Too many local partitions");
  BOLT_CHECK_LE(static_cast<uint32_t>(bits.begin) + bits.count, 64);
  for (const auto& state : round_) {
    BOLT_CHECK_EQ(
        container_.activeSegmentId(state->partition),
        kNoSegment,
        "Previous round retains an active segment");
  }

  std::shared_ptr<PartitionState> parentState;
  if (parent != nullptr) {
    const auto& state = validate(*parent);
    BOLT_CHECK(state.published, "Parent has not been published");
    BOLT_CHECK(
        state.kind == DescriptorKind::kPartition,
        "Range cannot be repartitioned");
    BOLT_CHECK(!state.range.rangesPublished, "Parent has published ranges");
    BOLT_CHECK_GE(
        bits.begin,
        static_cast<uint32_t>(state.bits.begin) + state.bits.count,
        "Child hash bits overlap parent hash bits");
    parentState = parent->state_;
  }

  std::vector<std::shared_ptr<PartitionState>> nextRound;
  const auto partitions = PartitionId{1} << bits.count;
  nextRound.reserve(partitions);
  for (PartitionId partition = 0; partition < partitions; ++partition) {
    auto state = std::make_shared<PartitionState>();
    state->id = nextId_++;
    state->parentId = parentState ? parentState->id : 0;
    state->bits = bits;
    state->partition = partition;
    nextRound.push_back(std::move(state));
  }
  round_ = std::move(nextRound);
  parent_ = std::move(parentState);
  roundState_ = RoundState::kWriting;
  anyPartitionSpilled_ = (parent_ != nullptr);
  residentRowsTaken_ = false;
  reclaimer_->reArm();
}

BmJoinStore::PartitionState& BmJoinStore::writablePartition(
    PartitionId partition) {
  BOLT_CHECK(
      roundState_ == RoundState::kWriting, "Round is not accepting writes");
  BOLT_CHECK_LT(partition, round_.size(), "Invalid partition");
  return *round_[partition];
}

void BmJoinStore::appendBatch(
    PartitionId partition,
    const RowVectorPtr& input,
    folly::Range<const uint64_t*> fullHashes) {
  const PartitionBatch batch{partition, input, fullHashes, std::nullopt};
  appendBatches({&batch, 1});
}

void BmJoinStore::appendBatches(
    folly::Range<const PartitionBatch*> batches,
    uint64_t totalBatchVarBytes) {
  BOLT_CHECK(!batches.empty(), "BM append batch set is empty");
  AppendStats stats;
  stats.appendCount = 1;
  auto statsGuard = folly::makeGuard([&]() { addAppendStats(stats); });
  BmJoinStoreReclaimer::SafeScope safeScope(*reclaimer_);
  safeScope.disarmAndWait();

  const bool hasVarCols = !container_.layout().variableColumns().empty();
  const uint64_t rowsPerChunk = std::max<uint64_t>(
      1, rowBlockSize_ / std::max<uint32_t>(1, container_.rowSize()));
  folly::small_vector<uint64_t, 8> partNeeds(batches.size(), 0);
  {
    for (size_t i = 0; i < batches.size(); ++i) {
      const auto& batch = batches[i];
      (void)writablePartition(batch.partition);
      BOLT_CHECK_NOT_NULL(batch.input);
      BOLT_CHECK_EQ(batch.input->childrenSize(), container_.numColumns());
      if (batch.input->size() == 0) {
        continue;
      }
      if (container_.layout().hasCachedHash()) {
        BOLT_CHECK_EQ(batch.fullHashes.size(), batch.input->size());
      } else {
        BOLT_CHECK(
            batch.fullHashes.empty(), "Unexpected cached hashes for layout");
      }
      const uint64_t varBytes = hasVarCols
          ? (batch.varBytes.has_value()
                 ? *batch.varBytes
                 : (totalBatchVarBytes > 0 ? totalBatchVarBytes
                                           : batch.input->estimateFlatSize()))
          : uint64_t{0};
      partNeeds[i] = worstCasePartitionAppendBlockBytes(
          static_cast<uint64_t>(batch.input->size()),
          varBytes,
          rowsPerChunk,
          rowBlockSize_,
          heapBlockSize_,
          hasVarCols,
          chunkHeapTargetBytes_);
      stats.estimatedBytes = checkedPlus<uint64_t>(
          stats.estimatedBytes, partNeeds[i], "BM append reservation bytes");
    }
    const auto poolBytes =
        static_cast<uint64_t>(allocationPool_->currentBytes());
    const auto poolLimit =
        static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) - (8 << 20);
    BOLT_CHECK_LE(poolBytes, poolLimit);
    BOLT_CHECK_LE(
        stats.estimatedBytes,
        poolLimit - poolBytes,
        "BM append reservation exceeds pool byte range");
  }

  bool reservedInCall = false;
  auto reservationGuard = folly::makeGuard([&]() {
    if (reservedInCall) {
      allocationPool_->release();
    }
  });
  bool anyReserveAttempted = false;
  bool anyReserveSuccess = false;
  bool anyReserveFailure = false;

  const auto before = static_cast<uint64_t>(allocationPool_->currentBytes());
  auto storeGuard = folly::makeGuard([&]() {
    const auto after = static_cast<uint64_t>(allocationPool_->currentBytes());
    stats.netAllocatedBytes = after > before ? after - before : 0;
    if (anyReserveAttempted) {
      if (anyReserveSuccess) {
        stats.reserveSuccessCount = 1;
      }
      if (anyReserveFailure && !anyReserveSuccess) {
        stats.reserveFailureCount = 1;
      }
    } else if (stats.estimatedBytes != 0) {
      stats.reusedReservationCount = 1;
    }
  });

  try {
    bool adjustFired = false;
    for (size_t i = 0; i < batches.size(); ++i) {
      const auto& batch = batches[i];
      if (batch.input->size() == 0) {
        continue;
      }
      const uint64_t need = partNeeds[i];
      if (need > allocationPool_->availableReservation()) {
        anyReserveAttempted = true;
        stats.reserveRequestedBytes =
            std::max(stats.reserveRequestedBytes, need);
        safeScope.reArm();
        if (allocationPool_->maybeReserve(need)) {
          reservedInCall = true;
          anyReserveSuccess = true;
        } else {
          anyReserveFailure = true;
          if (reclaimer_->reclaimableBytes() > 0) {
            reclaimer_->reclaim(need);
            allocationPool_->release();
          }
        }
        safeScope.disarmBeforeAppend();
      }
      if (!adjustFired) {
        adjustFired = true;
        BOLT_TEST_ADJUST(
            "bytedance::bolt::exec::bm::BmJoinSpiller::appendDisarmed", this);
      }
      auto& state = writablePartition(batch.partition);
      container_.appendBatch(
          batch.input, batch.partition, nullptr, batch.fullHashes);
      state.numRows = checkedPlus<uint64_t>(
          state.numRows, batch.input->size(), "BM append row count");
    }
    if (!adjustFired) {
      BOLT_TEST_ADJUST(
          "bytedance::bolt::exec::bm::BmJoinSpiller::appendDisarmed", this);
    }
  } catch (const BoltRuntimeError& error) {
    anyPartitionSpilled_ = true;
    roundState_ = RoundState::kFailed;
    if (error.errorCode() == error_code::kMemCapExceeded ||
        error.errorCode() == error_code::kMemAllocError ||
        error.errorCode() == error_code::kMemArbitrationFailure ||
        error.errorCode() == error_code::kMemArbitrationTimeout) {
      stats.allocationFailureCount = 1;
    }
    throw;
  } catch (const std::bad_alloc&) {
    anyPartitionSpilled_ = true;
    roundState_ = RoundState::kFailed;
    stats.allocationFailureCount = 1;
    throw;
  } catch (...) {
    anyPartitionSpilled_ = true;
    roundState_ = RoundState::kFailed;
    throw;
  }
}

void BmJoinStore::appendResidentBatches(
    folly::Range<const ResidentPartitionBatch*> batches,
    uint64_t loadedBytes) {
  BOLT_CHECK(!batches.empty(), "BM resident append batch set is empty");
  AppendStats stats;
  stats.appendCount = 1;
  auto statsGuard = folly::makeGuard([&]() { addAppendStats(stats); });
  BmJoinStoreReclaimer::SafeScope safeScope(*reclaimer_);
  safeScope.disarmAndWait();

  const bool hasVarCols = !container_.layout().variableColumns().empty();
  const uint64_t rowsPerChunk = std::max<uint64_t>(
      1, rowBlockSize_ / std::max<uint32_t>(1, container_.rowSize()));
  uint64_t rowCount = 0;
  for (const auto& batch : batches) {
    (void)writablePartition(batch.partition);
    rowCount =
        checkedPlus<uint64_t>(rowCount, batch.rows.size(), "BM resident rows");
  }
  folly::small_vector<uint64_t, 8> partNeeds(batches.size(), 0);
  const uint64_t partVarBytes = hasVarCols ? loadedBytes : uint64_t{0};
  for (size_t i = 0; i < batches.size(); ++i) {
    const auto batchRows = static_cast<uint64_t>(batches[i].rows.size());
    if (batchRows == 0) {
      continue;
    }
    partNeeds[i] = worstCasePartitionAppendBlockBytes(
        batchRows,
        partVarBytes,
        rowsPerChunk,
        rowBlockSize_,
        heapBlockSize_,
        hasVarCols,
        chunkHeapTargetBytes_);
    stats.estimatedBytes = checkedPlus<uint64_t>(
        stats.estimatedBytes, partNeeds[i], "BM resident reservation");
  }
  if (rowCount != 0) {
    const auto poolLimit =
        static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) - (8 << 20);
    const auto poolBytes =
        static_cast<uint64_t>(allocationPool_->currentBytes());
    BOLT_CHECK_LE(poolBytes, poolLimit);
    BOLT_CHECK_LE(stats.estimatedBytes, poolLimit - poolBytes);
  }

  safeScope.reArm();
  BOLT_TEST_ADJUST(
      "bytedance::bolt::exec::bm::BmJoinSpiller::residentBeforeReserve", this);

  bool reservedInCall = false;
  auto reservationGuard = folly::makeGuard([&]() {
    if (reservedInCall) {
      allocationPool_->release();
    }
  });
  bool anyReserveAttempted = false;
  bool anyReserveSuccess = false;
  bool anyReserveFailure = false;

  anyPartitionSpilled_ = true;
  const auto before = static_cast<uint64_t>(allocationPool_->currentBytes());
  auto storeGuard = folly::makeGuard([&]() {
    const auto after = static_cast<uint64_t>(allocationPool_->currentBytes());
    stats.netAllocatedBytes = after > before ? after - before : 0;
    if (anyReserveAttempted) {
      if (anyReserveSuccess) {
        stats.reserveSuccessCount = 1;
      }
      if (anyReserveFailure && !anyReserveSuccess) {
        stats.reserveFailureCount = 1;
      }
    } else if (stats.estimatedBytes != 0) {
      stats.reusedReservationCount = 1;
    }
  });

  try {
    bool adjustFired = false;
    for (size_t i = 0; i < batches.size(); ++i) {
      const auto& batch = batches[i];
      if (batch.rows.empty()) {
        continue;
      }
      const uint64_t need = partNeeds[i];
      if (need > allocationPool_->availableReservation()) {
        anyReserveAttempted = true;
        stats.reserveRequestedBytes =
            std::max(stats.reserveRequestedBytes, need);
        safeScope.reArm();
        if (allocationPool_->maybeReserve(need)) {
          reservedInCall = true;
          anyReserveSuccess = true;
        } else {
          anyReserveFailure = true;
          if (reclaimer_->reclaimableBytes() > 0) {
            reclaimer_->reclaim(need);
            allocationPool_->release();
          }
        }
      }
      safeScope.disarmBeforeAppend();
      if (!adjustFired) {
        adjustFired = true;
        BOLT_TEST_ADJUST(
            "bytedance::bolt::exec::bm::BmJoinSpiller::appendResidentDisarmed",
            this);
      }
      auto& state = writablePartition(batch.partition);
      container_.appendResidentRows(batch.rows, batch.partition);
      state.numRows = checkedPlus<uint64_t>(
          state.numRows, batch.rows.size(), "BM resident append row count");
    }
    if (!adjustFired) {
      safeScope.disarmBeforeAppend();
      BOLT_TEST_ADJUST(
          "bytedance::bolt::exec::bm::BmJoinSpiller::appendResidentDisarmed",
          this);
    }
  } catch (const BoltRuntimeError& error) {
    roundState_ = RoundState::kFailed;
    if (error.errorCode() == error_code::kMemCapExceeded ||
        error.errorCode() == error_code::kMemAllocError ||
        error.errorCode() == error_code::kMemArbitrationFailure ||
        error.errorCode() == error_code::kMemArbitrationTimeout) {
      stats.allocationFailureCount = 1;
    }
    throw;
  } catch (const std::bad_alloc&) {
    roundState_ = RoundState::kFailed;
    stats.allocationFailureCount = 1;
    throw;
  } catch (...) {
    roundState_ = RoundState::kFailed;
    throw;
  }
}

BmJoinStore::AppendStats BmJoinStore::appendStats() const {
  return appendStats_;
}

void BmJoinStore::addAppendStats(const AppendStats& stats) noexcept {
  auto addSaturating = [](uint64_t& dst, uint64_t src) {
    dst += std::min(src, std::numeric_limits<uint64_t>::max() - dst);
  };
  addSaturating(appendStats_.appendCount, stats.appendCount);
  addSaturating(appendStats_.estimatedBytes, stats.estimatedBytes);
  addSaturating(
      appendStats_.reserveRequestedBytes, stats.reserveRequestedBytes);
  addSaturating(appendStats_.reserveSuccessCount, stats.reserveSuccessCount);
  addSaturating(appendStats_.reserveFailureCount, stats.reserveFailureCount);
  addSaturating(
      appendStats_.reusedReservationCount, stats.reusedReservationCount);
  addSaturating(appendStats_.netAllocatedBytes, stats.netAllocatedBytes);
  addSaturating(
      appendStats_.allocationFailureCount, stats.allocationFailureCount);
}

std::vector<PartitionId> BmJoinStore::nonEmptyActivePartitions() const {
  if (roundState_ != RoundState::kWriting) {
    return {};
  }
  std::vector<PartitionId> partitions;
  partitions.reserve(round_.size());
  for (const auto& state : round_) {
    const auto partition = state->partition;
    if (container_.activeSegmentId(partition) != kNoSegment &&
        container_.activeSegmentNextRowNumber(partition) > 0) {
      partitions.push_back(partition);
    }
  }
  return partitions;
}

bool BmJoinStore::hasSpillHistory(PartitionId partition) const {
  return !round_.at(partition)->segments.empty();
}

uint64_t BmJoinStore::activePinnedCapacity(
    folly::Range<const PartitionId*> partitions) const {
  return container_.activePinnedBlockCapacityBytes(partitions);
}

uint64_t BmJoinStore::activeLogicalBytes(PartitionId partition) const {
  const auto segment = container_.activeSegmentId(partition);
  return container_.logicalUsedBytes({&segment, 1});
}

uint64_t BmJoinStore::activeLogicalUsedBytes() const {
  if (roundState_ != RoundState::kWriting) {
    return 0;
  }
  uint64_t total = 0;
  for (const auto& state : round_) {
    const auto segment = container_.activeSegmentId(state->partition);
    if (segment != kNoSegment) {
      total = checkedPlus<uint64_t>(
          total,
          container_.logicalUsedBytes({&segment, 1}),
          "BM active logical used bytes");
    }
  }
  return total;
}

uint64_t BmJoinStore::spillPhysicalWriteBytes() const {
  return bufferManager_->stats().spillPhysicalWriteBytes;
}

common::SpillStats BmJoinStore::takePendingSpillStats() {
  std::lock_guard<std::mutex> lock(spillStatsMutex_);
  auto result = pendingSpillStats_;
  pendingSpillStats_ = {};
  return result;
}

void BmJoinStore::spillActivePartition(PartitionId partition) {
  spillUnsafe(partition);
}

void BmJoinStore::spill(PartitionId partition) {
  BmJoinStoreReclaimer::SafeScope safeScope(*reclaimer_);
  safeScope.disarmAndWait();
  spillUnsafe(partition);
}

void BmJoinStore::spillUnsafe(PartitionId partition) {
  auto& state = writablePartition(partition);
  const auto active = container_.activeSegmentId(partition);
  if (active == kNoSegment) {
    return;
  }
  anyPartitionSpilled_ = true;
  const auto rows = container_.activeSegmentNextRowNumber(partition);
  state.segments.reserve(state.segments.size() + 1);
  state.ranges.reserve(state.ranges.size() + 1);
  BOLT_TEST_ADJUST(
      "bytedance::bolt::exec::bm::BmJoinSpiller::spillPartition", this);
  const auto logicalBytes = container_.logicalUsedBytes({&active, 1});
  const auto bmBefore = bufferManager_->stats();
  const auto segment = container_.spillActivePartitionSegment(partition);
  BOLT_CHECK_EQ(active, segment);
  state.segments.push_back(segment);
  state.ranges.push_back({segment, 0, rows});
  const auto bmAfter = bufferManager_->stats();
  const auto delta = [](uint64_t after, uint64_t before) {
    return after > before ? after - before : uint64_t{0};
  };
  try {
    std::lock_guard<std::mutex> lock(spillStatsMutex_);
    pendingSpillStats_.spilledRows += rows;
    pendingSpillStats_.spilledInputBytes += logicalBytes;
    pendingSpillStats_.spilledBytes += delta(
        bmAfter.spillPhysicalWriteBytes, bmBefore.spillPhysicalWriteBytes);
    const auto writes =
        delta(bmAfter.spillWriteCount, bmBefore.spillWriteCount);
    pendingSpillStats_.spilledFiles += writes;
    pendingSpillStats_.spillWrites += writes;
    if (state.segments.size() == 1) {
      ++pendingSpillStats_.spilledPartitions;
    }
    ++pendingSpillStats_.spillRuns;
  } catch (...) {
  }
}

std::vector<BmRowSpan> BmJoinStore::takeResidentRows() {
  BOLT_CHECK(
      roundState_ == RoundState::kRetainingPins,
      "Finalize the resident round before taking its rows");
  BOLT_CHECK(
      !parent_ && !anyPartitionSpilled_ && !residentRowsTaken_,
      "Resident row addresses are unavailable");
  uint64_t totalRows = 0;
  std::vector<SegmentId> segments;
  for (const auto& state : round_) {
    BOLT_CHECK(!state->consumed, "Resident partition has been consumed");
    BOLT_CHECK(
        !state->readLease->active, "Resident partition has an active reader");
    totalRows = checkedPlus<uint64_t>(
        totalRows, state->numRows, "BM resident build rows");
    segments.insert(
        segments.end(), state->segments.begin(), state->segments.end());
  }
  residentRowsTaken_ = true;
  if (segments.empty()) {
    return {};
  }
  auto session =
      container_.beginBulkReadSegments({segments.data(), segments.size()});
  auto spans = session.loadRowSpans();
  uint64_t spanRows = 0;
  for (const auto& span : spans) {
    spanRows += span.count;
  }
  BOLT_CHECK_EQ(spanRows, totalRows);
  return spans;
}

std::vector<BmStoredRows> BmJoinStore::finalizeRetainingPins() {
  reclaimer_->disarmAndWait();
  return finishRound(false);
}

std::vector<BmStoredRows> BmJoinStore::spillAll() {
  reclaimer_->disarmAndWait();
  return finishRound(true);
}

std::vector<BmStoredRows> BmJoinStore::finishRound(bool spillRows) {
  BOLT_CHECK(
      roundState_ == RoundState::kWriting, "Round is not accepting writes");
  BOLT_CHECK(
      spillRows || !parent_, "Child round must spill before publication");
  std::vector<BmStoredRows> result;
  result.reserve(round_.size());
  for (const auto& state : round_) {
    if (spillRows) {
      spillUnsafe(state->partition);
    } else {
      const auto active = container_.activeSegmentId(state->partition);
      if (active != kNoSegment) {
        state->segments.push_back(active);
        state->ranges.push_back(
            {active,
             0,
             container_.activeSegmentNextRowNumber(state->partition)});
      }
    }
    BOLT_CHECK(!state->logicalBytesFrozen, "Descriptor already published");
    state->logicalBytes = container_.logicalUsedBytes(
        {state->segments.data(), state->segments.size()});
    state->chunkInfos =
        container_.chunkInfos({state->segments.data(), state->segments.size()});
    state->logicalBytesFrozen = true;
    state->published = !parent_;
    result.push_back(BmStoredRows(shared_from_this(), state));
  }
  roundState_ = spillRows ? RoundState::kSpilled : RoundState::kRetainingPins;
  return result;
}

void BmJoinStore::release(PartitionState& state) {
  anyPartitionSpilled_ = true;
  container_.releaseSegments({state.segments.data(), state.segments.size()});
  state.consumed = true;
}

void BmJoinStore::commitChildren(
    const BmStoredRows& parent,
    uint64_t droppedRows) {
  auto& state = validate(parent);
  BOLT_CHECK(
      parent_ == parent.state_, "RestoreDescriptor is not this round's parent");
  BOLT_CHECK(
      roundState_ == RoundState::kSpilled,
      "Child round has not finished spilling");
  BOLT_CHECK(!state.readLease->active, "Parent still has an active reader");
  uint64_t childRows = 0;
  for (const auto& child : round_) {
    BOLT_CHECK_EQ(child->parentId, state.id);
    BOLT_CHECK(!child->published && !child->consumed);
    childRows += child->numRows;
  }
  BOLT_CHECK_LE(
      droppedRows, state.numRows, "Dropped child rows exceed parent row count");
  BOLT_CHECK_EQ(
      childRows, state.numRows - droppedRows, "Incomplete child row set");
  for (const auto& child : round_) {
    child->published = true;
  }
  release(state);
  parent_.reset();
}

void BmJoinStore::abortChildren(const BmStoredRows& parent) {
  reclaimer_->disarmAndWait();
  auto& state = validate(parent);
  BOLT_CHECK(
      parent_ == parent.state_, "RestoreDescriptor is not this round's parent");
  BOLT_CHECK(!state.readLease->active, "Parent still has an active reader");
  for (const auto& child : round_) {
    BOLT_CHECK_EQ(child->parentId, state.id);
    BOLT_CHECK(!child->published && !child->consumed);
    const auto active = container_.activeSegmentId(child->partition);
    if (active != kNoSegment) {
      container_.releaseSegment(active);
    }
    container_.releaseSegments(
        {child->segments.data(), child->segments.size()});
    child->consumed = true;
  }
  round_.clear();
  parent_.reset();
  roundState_ = RoundState::kIdle;
}

BmJoinStoreRangeDraft BmJoinStore::prepareRanges(
    const BmStoredRows& parent,
    const std::vector<std::vector<SegmentRowRange>>& directory) {
  auto& state = validate(parent);
  BOLT_CHECK(state.published, "Parent has not been published");
  BOLT_CHECK(
      state.kind == DescriptorKind::kPartition, "Range cannot publish ranges");
  BOLT_CHECK(
      !state.range.rangesPublished, "Parent has already published ranges");
  BOLT_CHECK(!state.range.rangesPreparing, "Parent range draft already exists");
  BOLT_CHECK(!state.readLease->active, "Parent still has an active reader");
  BOLT_CHECK(parent_ != parent.state_, "Parent replacement is pending");
  BOLT_CHECK_GT(state.numRows, 0, "Empty parent cannot publish ranges");
  BOLT_CHECK(!directory.empty(), "Range directory is empty");
  BOLT_CHECK_LE(
      directory.size(),
      std::numeric_limits<uint64_t>::max() - nextId_,
      "RestoreDescriptor ID overflow");

  size_t segmentIndex = 0;
  uint64_t nextRow = 0;
  uint64_t totalRows = 0;
  for (const auto& ranges : directory) {
    BOLT_CHECK(!ranges.empty(), "Range descriptor is empty");
    for (const auto& range : ranges) {
      BOLT_CHECK_GT(range.count, 0, "Row range is empty");
      BOLT_CHECK_LT(segmentIndex, state.ranges.size(), "Extra row range");
      const auto& full = state.ranges[segmentIndex];
      BOLT_CHECK_EQ(
          range.segment, full.segment, "Range segment is out of order");
      BOLT_CHECK_EQ(range.begin, nextRow, "Range has a gap or overlap");
      const uint64_t end = static_cast<uint64_t>(range.begin) + range.count;
      BOLT_CHECK_LE(end, full.count, "Range exceeds parent segment");
      BOLT_CHECK_LE(
          range.count, state.numRows - totalRows, "Range row count overflow");
      totalRows += range.count;
      nextRow = end;
      if (nextRow == full.count) {
        ++segmentIndex;
        nextRow = 0;
      }
    }
  }
  BOLT_CHECK_EQ(
      segmentIndex, state.ranges.size(), "Incomplete range directory");
  BOLT_CHECK_EQ(totalRows, state.numRows, "Incomplete range row set");

  std::vector<BmStoredRows> result;
  result.reserve(directory.size());
  for (size_t ordinal = 0; ordinal < directory.size(); ++ordinal) {
    auto range = std::make_shared<PartitionState>();
    range->id = nextId_ + ordinal;
    range->parentId = state.id;
    range->bits = state.bits;
    range->partition = state.partition;
    range->kind = DescriptorKind::kRange;
    range->range.rangeOrdinal = ordinal;
    range->range.lastRange = ordinal + 1 == directory.size();
    range->range.rangeParent = parent.state_;
    range->readLease = parent.state_->readLease;
    range->ranges = directory[ordinal];
    range->segments.reserve(range->ranges.size());
    for (const auto& subrange : range->ranges) {
      range->numRows += subrange.count;
      if (range->segments.empty() ||
          range->segments.back() != subrange.segment) {
        range->segments.push_back(subrange.segment);
      }
    }
    uint64_t heapUsedBytes = 0;
    for (size_t chunkIdx = 0; chunkIdx < state.chunkInfos.size(); ++chunkIdx) {
      const auto& chunk = state.chunkInfos[chunkIdx];
      const uint64_t chunkBegin = chunk.rows.begin;
      const uint64_t chunkEnd = chunkBegin + chunk.rows.count;
      const bool touched = std::any_of(
          range->ranges.begin(),
          range->ranges.end(),
          [&](const SegmentRowRange& rows) {
            const uint64_t rowsBegin = rows.begin;
            const uint64_t rowsEnd = rowsBegin + rows.count;
            return rows.segment == chunk.rows.segment && rowsBegin < chunkEnd &&
                chunkBegin < rowsEnd;
          });
      if (!touched) {
        continue;
      }
      range->range.parentChunkIndices.push_back(chunkIdx);
      range->chunkInfos.push_back(chunk);
      heapUsedBytes = checkedPlus<uint64_t>(
          heapUsedBytes, chunk.heapUsedBytes, "BM range heap logical bytes");
    }
    range->logicalBytes = checkedPlus<uint64_t>(
        checkedMultiply<uint64_t>(
            range->numRows, container_.rowSize(), "BM range row logical bytes"),
        heapUsedBytes,
        "BM range logical bytes");
    range->logicalBytesFrozen = true;
    result.push_back(BmStoredRows(shared_from_this(), std::move(range)));
  }
  nextId_ += directory.size();
  state.range.rangesPreparing = true;
  return BmJoinStoreRangeDraft(parent, std::move(result));
}

BmJoinStoreRangeDraft BmJoinStore::prepareSplitRange(
    const BmStoredRows& range,
    const std::vector<std::vector<SegmentRowRange>>& directory) {
  auto& state = validate(range);
  BOLT_CHECK(state.published, "Range has not been published");
  BOLT_CHECK(
      state.kind == DescriptorKind::kRange,
      "prepareSplitRange requires a range descriptor");
  BOLT_CHECK_NOT_NULL(state.range.rangeParent);
  BOLT_CHECK(!state.range.rangesPublished, "Range has already been split");
  BOLT_CHECK(!state.range.rangesPreparing, "Range split draft already exists");
  BOLT_CHECK(!state.readLease->active, "Range still has an active reader");
  BOLT_CHECK(parent_ != range.state_, "Range replacement is pending");
  BOLT_CHECK_GT(state.numRows, 0, "Empty range cannot be split");
  BOLT_CHECK_GE(directory.size(), 2, "Range split directory needs >= 2 items");
  BOLT_CHECK_LE(
      directory.size(),
      std::numeric_limits<uint64_t>::max() - nextId_,
      "RestoreDescriptor ID overflow");

  auto& root = *state.range.rangeParent;
  BOLT_CHECK(!root.consumed, "Range root parent already consumed");
  BOLT_CHECK(root.range.rangesPublished, "Range root parent not published");
  BOLT_CHECK_GT(root.range.remainingRanges, 0);

  size_t segmentIndex = 0;
  uint64_t nextRow = state.ranges.front().begin;
  uint64_t totalRows = 0;
  for (const auto& subranges : directory) {
    BOLT_CHECK(!subranges.empty(), "Split range descriptor is empty");
    for (const auto& sub : subranges) {
      BOLT_CHECK_GT(sub.count, 0, "Split row range is empty");
      BOLT_CHECK_LT(segmentIndex, state.ranges.size(), "Extra split row range");
      const auto& full = state.ranges[segmentIndex];
      BOLT_CHECK_EQ(
          sub.segment, full.segment, "Split range segment is out of order");
      BOLT_CHECK_EQ(sub.begin, nextRow, "Split range has a gap or overlap");
      const uint64_t fullEnd = static_cast<uint64_t>(full.begin) + full.count;
      const uint64_t end = static_cast<uint64_t>(sub.begin) + sub.count;
      BOLT_CHECK_LE(end, fullEnd, "Split range exceeds parent range");
      BOLT_CHECK_LE(
          sub.count, state.numRows - totalRows, "Split range row overflow");
      totalRows += sub.count;
      nextRow = end;
      if (nextRow == fullEnd) {
        ++segmentIndex;
        if (segmentIndex < state.ranges.size()) {
          nextRow = state.ranges[segmentIndex].begin;
        }
      }
    }
  }
  BOLT_CHECK_EQ(
      segmentIndex, state.ranges.size(), "Incomplete split range directory");
  BOLT_CHECK_EQ(totalRows, state.numRows, "Incomplete split range row set");

  std::vector<BmStoredRows> result;
  result.reserve(directory.size());
  for (size_t ordinal = 0; ordinal < directory.size(); ++ordinal) {
    auto child = std::make_shared<PartitionState>();
    child->id = nextId_ + ordinal;
    child->parentId = root.id;
    child->bits = state.bits;
    child->partition = state.partition;
    child->kind = DescriptorKind::kRange;
    child->range.rangeOrdinal = ordinal;
    child->range.lastRange =
        state.range.lastRange && (ordinal + 1 == directory.size());
    child->range.rangeParent = state.range.rangeParent;
    child->readLease = state.readLease;
    child->ranges = directory[ordinal];
    child->segments.reserve(child->ranges.size());
    for (const auto& subrange : child->ranges) {
      child->numRows += subrange.count;
      if (child->segments.empty() ||
          child->segments.back() != subrange.segment) {
        child->segments.push_back(subrange.segment);
      }
    }
    uint64_t heapUsedBytes = 0;
    for (const auto chunkIdx : state.range.parentChunkIndices) {
      BOLT_CHECK_LT(chunkIdx, root.chunkInfos.size());
      const auto& chunk = root.chunkInfos[chunkIdx];
      const uint64_t chunkBegin = chunk.rows.begin;
      const uint64_t chunkEnd = chunkBegin + chunk.rows.count;
      const bool touched = std::any_of(
          child->ranges.begin(),
          child->ranges.end(),
          [&](const SegmentRowRange& rows) {
            const uint64_t rowsBegin = rows.begin;
            const uint64_t rowsEnd = rowsBegin + rows.count;
            return rows.segment == chunk.rows.segment && rowsBegin < chunkEnd &&
                chunkBegin < rowsEnd;
          });
      if (!touched) {
        continue;
      }
      child->range.parentChunkIndices.push_back(chunkIdx);
      child->chunkInfos.push_back(chunk);
      heapUsedBytes = checkedPlus<uint64_t>(
          heapUsedBytes, chunk.heapUsedBytes, "BM range heap logical bytes");
    }
    child->logicalBytes = checkedPlus<uint64_t>(
        checkedMultiply<uint64_t>(
            child->numRows, container_.rowSize(), "BM range row logical bytes"),
        heapUsedBytes,
        "BM range logical bytes");
    child->logicalBytesFrozen = true;
    result.push_back(BmStoredRows(shared_from_this(), std::move(child)));
  }
  nextId_ += directory.size();
  state.range.rangesPreparing = true;
  return BmJoinStoreRangeDraft(range, std::move(result));
}

void BmJoinStore::abortRanges(BmJoinStoreRangeDraft&& draft) {
  if (!draft.active_) {
    return;
  }
  auto& state = validate(draft.parent_);
  BOLT_CHECK(state.range.rangesPreparing, "Parent has no range draft");
  BOLT_CHECK(!state.range.rangesPublished);
  const auto expectedRoot = state.kind == DescriptorKind::kRange
      ? state.range.rangeParent
      : draft.parent_.state_;
  for (const auto& range : draft.descriptors_) {
    auto& child = validate(range);
    BOLT_CHECK(child.range.rangeParent == expectedRoot);
    BOLT_CHECK(!child.readLease->active, "Range still has an active reader");
  }
  for (const auto& range : draft.descriptors_) {
    range.state_->consumed = true;
  }
  state.range.rangesPreparing = false;
  draft.active_ = false;
}

void BmJoinStore::commitRanges(BmJoinStoreRangeDraft&& draft) {
  BOLT_CHECK(draft.active_, "Range draft is inactive");
  auto& state = validate(draft.parent_);
  BOLT_CHECK(state.range.rangesPreparing, "Parent has no range draft");
  BOLT_CHECK(!state.range.rangesPublished);
  BOLT_CHECK(!state.readLease->active, "Parent still has an active reader");
  BOLT_CHECK(!draft.descriptors_.empty());
  if (state.kind == DescriptorKind::kRange) {
    BOLT_CHECK_NOT_NULL(state.range.rangeParent);
    auto& root = *state.range.rangeParent;
    BOLT_CHECK(!root.consumed, "Range root parent already consumed");
    BOLT_CHECK(root.range.rangesPublished, "Range root parent not published");
    BOLT_CHECK_GT(root.range.remainingRanges, 0);
    for (const auto& range : draft.descriptors_) {
      auto& child = validate(range);
      BOLT_CHECK(child.range.rangeParent == state.range.rangeParent);
      BOLT_CHECK(!child.published);
      BOLT_CHECK(!child.consumed);
    }
    for (const auto& range : draft.descriptors_) {
      range.state_->published = true;
    }
    // Increment child refs before decrementing the replaced range so no shared
    // chunk refcount temporarily drops to zero during the split.
    for (const auto& range : draft.descriptors_) {
      for (const auto chunkIdx : range.state_->range.parentChunkIndices) {
        BOLT_CHECK_LT(chunkIdx, root.range.chunkRefCounts.size());
        ++root.range.chunkRefCounts[chunkIdx];
      }
    }
    for (const auto chunkIdx : state.range.parentChunkIndices) {
      BOLT_CHECK_LT(chunkIdx, root.range.chunkRefCounts.size());
      BOLT_CHECK_GT(root.range.chunkRefCounts[chunkIdx], 1);
      --root.range.chunkRefCounts[chunkIdx];
    }
    root.range.remainingRanges += draft.descriptors_.size() - 1;
    state.range.rangesPublished = true;
    state.range.rangesPreparing = false;
    state.consumed = true;
    draft.active_ = false;
    draft.descriptors_.clear();
    draft.parent_.state_.reset();
    draft.parent_.owner_.reset();
    return;
  }
  BOLT_CHECK_EQ(state.range.remainingRanges, 0);
  for (const auto& range : draft.descriptors_) {
    auto& child = validate(range);
    BOLT_CHECK(child.range.rangeParent == draft.parent_.state_);
    BOLT_CHECK(!child.published);
    BOLT_CHECK(!child.consumed);
  }
  for (const auto& range : draft.descriptors_) {
    range.state_->published = true;
  }
  state.range.chunkIds.clear();
  state.range.chunkIds.reserve(state.chunkInfos.size());
  SegmentId prevSeg = kNoSegment;
  ChunkId nextChunkId = 0;
  for (const auto& chunk : state.chunkInfos) {
    if (chunk.rows.segment != prevSeg) {
      prevSeg = chunk.rows.segment;
      nextChunkId = 0;
    }
    state.range.chunkIds.emplace_back(chunk.rows.segment, nextChunkId++);
  }
  state.range.chunkRefCounts.assign(state.chunkInfos.size(), 0);
  for (const auto& range : draft.descriptors_) {
    for (const auto chunkIdx : range.state_->range.parentChunkIndices) {
      BOLT_CHECK_LT(chunkIdx, state.range.chunkRefCounts.size());
      ++state.range.chunkRefCounts[chunkIdx];
    }
  }
  state.range.remainingRanges = draft.descriptors_.size();
  state.range.rangesPublished = true;
  state.range.rangesPreparing = false;
  draft.active_ = false;
  draft.descriptors_.clear();
  draft.parent_.state_.reset();
  draft.parent_.owner_.reset();
}

BmJoinStore::DescriptorKind BmStoredRows::kind() const {
  return state_->kind;
}

uint64_t BmStoredRows::rangeOrdinal() const {
  return state_->range.rangeOrdinal;
}

bool BmStoredRows::isLastRange() const {
  return state_->range.lastRange;
}

void BmJoinStore::consume(const BmStoredRows& partition) {
  auto& state = validate(partition);
  BOLT_CHECK(state.published, "RestoreDescriptor has not been published");
  BOLT_CHECK(parent_ != partition.state_, "Parent replacement is pending");
  BOLT_CHECK(!state.range.rangesPublished, "Parent has published ranges");
  BOLT_CHECK(
      !state.readLease->active, "RestoreDescriptor still has an active reader");
  if (state.range.rangeParent) {
    auto& parent = *state.range.rangeParent;
    BOLT_CHECK_GT(parent.range.remainingRanges, 0);
    if (parent.range.remainingRanges == 1) {
      release(parent);
    } else {
      for (const auto chunkIdx : state.range.parentChunkIndices) {
        BOLT_CHECK_LT(chunkIdx, parent.range.chunkRefCounts.size());
        BOLT_CHECK_GT(parent.range.chunkRefCounts[chunkIdx], 0);
        if (--parent.range.chunkRefCounts[chunkIdx] == 0) {
          anyPartitionSpilled_ = true;
          const auto [seg, chunkId] = parent.range.chunkIds[chunkIdx];
          container_.releaseChunk(seg, chunkId);
        }
      }
    }
    --parent.range.remainingRanges;
    state.consumed = true;
    return;
  }
  release(state);
}

BmStoredRows::BmStoredRows(
    std::shared_ptr<BmJoinStore> owner,
    std::shared_ptr<BmJoinStore::PartitionState> state)
    : owner_(std::move(owner)), state_(std::move(state)) {}

uint64_t BmStoredRows::id() const {
  return state_->id;
}

uint64_t BmStoredRows::parentId() const {
  return state_->parentId;
}

BmJoinStore::PartitionBitRange BmStoredRows::partitionBits() const {
  return state_->bits;
}

PartitionId BmStoredRows::partition() const {
  return state_->partition;
}

uint64_t BmStoredRows::numRows() const {
  return state_->numRows;
}

uint64_t BmStoredRows::logicalBytes() const {
  return state_->logicalBytes;
}

bool BmStoredRows::sameOwner(const BmStoredRows& other) const noexcept {
  return owner_.get() == other.owner_.get();
}

bool BmStoredRows::sameIdentity(const BmStoredRows& other) const noexcept {
  return sameOwner(other) && id() == other.id() &&
      parentId() == other.parentId();
}

void BmStoredRows::consume() const {
  owner_->consume(*this);
}

const std::vector<SegmentId>& BmStoredRows::segments() const {
  return state_->segments;
}

const std::vector<SegmentRowRange>& BmStoredRows::segmentRanges() const {
  return state_->ranges;
}

const std::vector<ChunkInfo>& BmStoredRows::chunkInfos() const {
  return state_->chunkInfos;
}

bool BmStoredRows::consumed() const {
  return state_->consumed;
}

bool BmStoredRows::canBulkRead() const {
  return canBulkRead(/*admissionMultiplier=*/2);
}

bool BmStoredRows::canBulkRead(size_t admissionMultiplier) const {
  BOLT_CHECK_GT(admissionMultiplier, 0);
  const auto& state = owner_->validate(*this);
  BOLT_CHECK(state.published, "RestoreDescriptor has not been published");
  BOLT_CHECK(!state.range.rangesPublished, "Parent has published ranges");
  if (state.kind == BmJoinStore::DescriptorKind::kPartition) {
    return owner_->container_.canBulkRead(
        {state.segments.data(), state.segments.size()}, admissionMultiplier);
  }
  uint64_t bytes = 0;
  for (const auto& chunk : state.chunkInfos) {
    if (owner_->container_.segmentState(chunk.rows.segment) !=
        SegmentState::kActiveResident) {
      bytes = checkedPlus<uint64_t>(
          bytes, chunk.capacityBytes, "BM range bulk read bytes");
    }
  }
  if (bytes == 0) {
    return true;
  }
  const uint64_t requiredBytes = checkedMultiply<uint64_t>(
      bytes, admissionMultiplier, "BM range bulk read admission bytes");
  constexpr uint64_t kProbeGrowthQuantum = 8ULL << 20;
  auto& pool = *owner_->allocationPool_;
  if (requiredBytes <=
          std::numeric_limits<uint64_t>::max() - kProbeGrowthQuantum &&
      !pool.aborted() &&
      pool.freeBytes() >= bits::roundUp(requiredBytes, kProbeGrowthQuantum)) {
    return true;
  }
  const auto* context = exec::driverThreadContext();
  const auto* driverCtx = context != nullptr ? context->driverCtx() : nullptr;
  const auto guard = driverCtx != nullptr
      ? driverCtx->task->maybeScopedDisableMemoryExpansion()
      : std::nullopt;
  const auto reserved = pool.maybeReserve(requiredBytes);
  pool.release();
  return reserved;
}

std::unique_ptr<BmJoinStoreReader> BmStoredRows::openBulkRead() const {
  return owner_->beginRead(*this, BmJoinStoreReader::Mode::kBulk);
}

std::unique_ptr<BmJoinStoreReader> BmStoredRows::openScan() const {
  return owner_->beginRead(*this, BmJoinStoreReader::Mode::kWindow);
}

std::unique_ptr<BmJoinStoreReader> BmJoinStore::beginRead(
    const BmStoredRows& partition,
    BmJoinStoreReader::Mode mode) {
  auto& state = validate(partition);
  BOLT_CHECK(state.published, "RestoreDescriptor has not been published");
  BOLT_CHECK(!state.range.rangesPublished, "Parent has published ranges");
  BOLT_CHECK(
      !state.readLease->active,
      "RestoreDescriptor already has an active reader");
  return std::unique_ptr<BmJoinStoreReader>(new BmJoinStoreReader(
      shared_from_this(),
      container_,
      state.readLease,
      state.segments,
      state.ranges,
      state.chunkInfos,
      state.kind == DescriptorKind::kRange,
      mode));
}

} // namespace bytedance::bolt::exec::bm
