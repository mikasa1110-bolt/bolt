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

#include "bolt/common/base/SpillStats.h"
#include "bolt/exec/bm/BmJoinStoreReader.h"
#include "bolt/exec/bm/BmRowContainer.h"

#include <mutex>
#include <optional>

namespace bytedance::bolt::exec::bm {

class BmStoredRows;
class BmJoinStoreRangeDraft;
class BmJoinStoreReclaimer;

/// Join-local storage with one writer and serial partitioning rounds.
/// Callers choose hash partitions and supply every parent row exactly once on
/// repartition; this layer checks row counts, not the hash values themselves.
/// With a Task-owned BufferManager, callers must finish all restores and
/// release readers, descriptors and store references before the Task is
/// destroyed. Retaining this store does not extend the Task's spill directory
/// lifetime.
class BmJoinStore : public std::enable_shared_from_this<BmJoinStore> {
 private:
  struct PartitionState;
  enum class RoundState { kIdle, kWriting, kFailed, kRetainingPins, kSpilled };

 public:
  struct ReclaimStats {
    uint64_t callCount{0};
    uint64_t zeroTargetCount{0};
    uint64_t skippedCount{0};
    uint64_t failureCount{0};
    uint64_t requestedBytes{0};
    uint64_t reclaimablePinnedBytes{0};
    uint64_t reclaimedBytes{0};
    uint64_t overReclaimedBytes{0};
    uint64_t maxOverReclaimedBytes{0};
    double maxActualTargetRatio{0};
    uint64_t spilledPartitions{0};
    uint64_t spilledSegments{0};
    uint64_t physicalWriteBytes{0};
    uint64_t logicalUsedBytes{0};
    uint64_t capacityBytes{0};

    double weightedUtilization() const {
      return capacityBytes == 0
          ? 0
          : static_cast<double>(logicalUsedBytes) / capacityBytes;
    }
  };

  struct PartitionBitRange {
    uint8_t begin;
    uint8_t count;
  };

  enum class DescriptorKind { kPartition, kRange };

  struct PartitionBatch {
    PartitionId partition;
    RowVectorPtr input;
    folly::Range<const uint64_t*> fullHashes;
    std::optional<uint64_t> varBytes;
  };

  struct ResidentPartitionBatch {
    PartitionId partition;
    folly::Range<const char* const*> rows;
  };

  struct AppendStats {
    uint64_t appendCount{0};
    uint64_t estimatedBytes{0};
    uint64_t reserveRequestedBytes{0};
    uint64_t reserveSuccessCount{0};
    uint64_t reserveFailureCount{0};
    uint64_t reusedReservationCount{0};
    /// Sum of positive allocation pool usage deltas across append calls.
    uint64_t netAllocatedBytes{0};
    uint64_t allocationFailureCount{0};

    double actualEstimateRatio() const {
      return estimatedBytes == 0
          ? 0
          : static_cast<double>(netAllocatedBytes) / estimatedBytes;
    }
  };

  AppendStats appendStats() const;
  common::SpillStats takePendingSpillStats();
  const std::shared_ptr<memory::MemoryPool>& allocationPool() const {
    return allocationPool_;
  }

  BmJoinStore(const BmJoinStore&) = delete;
  BmJoinStore& operator=(const BmJoinStore&) = delete;
  BmJoinStore(BmJoinStore&&) = delete;
  BmJoinStore& operator=(BmJoinStore&&) = delete;

  /// poolOwner must own the pool used to create bufferManager.
  static std::shared_ptr<BmJoinStore> create(
      std::vector<TypePtr> types,
      std::vector<bool> nullable,
      uint32_t numKeyColumns,
      std::shared_ptr<memory::MemoryPool> poolOwner,
      std::shared_ptr<memory::bm::BufferManager> bufferManager,
      uint32_t rowBlockSize = static_cast<uint32_t>(
          memory::bm::allocateSizeBytes(memory::bm::AllocateSize::kLarge)),
      uint32_t heapBlockSize = static_cast<uint32_t>(
          memory::bm::allocateSizeBytes(memory::bm::AllocateSize::kLarge)),
      bool hasNextRowPointer = false,
      bool hasProbedFlag = false,
      bool hasCachedHash = false,
      uint64_t chunkHeapTargetBytes = 0);

  void preparePartitions(
      PartitionBitRange bits,
      const BmStoredRows* parent = nullptr);
  ReclaimStats preparePublication();
  void closeWriting();
  uint64_t reclaimableBytes() const;
  uint64_t activeLogicalUsedBytes() const;
  uint64_t reclaim(uint64_t targetBytes);
  ReclaimStats reclaimStats() const;
  uint64_t successfulReclaimCount() const;
  void appendBatch(
      PartitionId partition,
      const RowVectorPtr& input,
      folly::Range<const uint64_t*> fullHashes = {});
  void appendBatches(
      folly::Range<const PartitionBatch*> batches,
      uint64_t totalBatchVarBytes = 0);
  void appendResidentBatches(
      folly::Range<const ResidentPartitionBatch*> batches,
      uint64_t loadedBytes);
  std::shared_ptr<BmRowContainer> sharedContainer();
  void spill(PartitionId partition);
  std::vector<BmStoredRows> finalizeRetainingPins();

  /// True only while the complete initial-round resident segments are intact
  /// (no spill, no resident-row transfer, no failure, root round only).
  bool canUseAppendedRows() const {
    return !parent_ && !anyPartitionSpilled_ && !residentRowsTaken_ &&
        roundState_ != RoundState::kFailed;
  }

  /// Returns all resident row addresses in partition order via BulkReadSession
  /// linear stride with zero spill IO and zero pin delta. Requires
  /// finalizeRetainingPins, no spill/consume/active reader, and no previous
  /// transfer.
  std::vector<BmRowSpan> takeResidentRows();

  std::vector<BmStoredRows> spillAll();
  void commitChildren(const BmStoredRows& parent, uint64_t droppedRows = 0);
  void abortChildren(const BmStoredRows& parent);
  BmJoinStoreRangeDraft prepareRanges(
      const BmStoredRows& parent,
      const std::vector<std::vector<SegmentRowRange>>& directory);
  BmJoinStoreRangeDraft prepareSplitRange(
      const BmStoredRows& range,
      const std::vector<std::vector<SegmentRowRange>>& directory);
  void abortRanges(BmJoinStoreRangeDraft&& draft);
  void commitRanges(BmJoinStoreRangeDraft&& draft);
  void consume(const BmStoredRows& partition);

  ~BmJoinStore();

 private:
  friend class BmStoredRows;
  friend class BmJoinStoreReclaimer;
  friend class BmJoinStoreReader;
  BmJoinStore(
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
      uint64_t chunkHeapTargetBytes);
  std::vector<BmStoredRows> finishRound(bool spill);
  PartitionState& validate(const BmStoredRows& partition) const;
  PartitionState& writablePartition(PartitionId partition);
  std::unique_ptr<BmJoinStoreReader> beginRead(
      const BmStoredRows& partition,
      BmJoinStoreReader::Mode mode);
  void release(PartitionState& state);
  void spillUnsafe(PartitionId partition);
  void addAppendStats(const AppendStats& stats) noexcept;

  std::vector<PartitionId> nonEmptyActivePartitions() const;
  uint64_t numRoundPartitions() const {
    return static_cast<uint64_t>(round_.size());
  }
  bool hasSpillHistory(PartitionId partition) const;
  uint64_t activePinnedCapacity(
      folly::Range<const PartitionId*> partitions) const;
  uint64_t activeLogicalBytes(PartitionId partition) const;
  uint64_t spillPhysicalWriteBytes() const;
  void spillActivePartition(PartitionId partition);
  void* hookOwner() noexcept {
    return this;
  }

  std::shared_ptr<memory::MemoryPool> poolOwner_;
  std::shared_ptr<memory::bm::BufferManager> bufferManager_;
  std::shared_ptr<memory::MemoryPool> allocationPool_;
  BmRowContainer container_;
  std::unique_ptr<BmJoinStoreReclaimer> reclaimer_;
  const uint32_t rowBlockSize_;
  const uint32_t heapBlockSize_;
  const uint64_t chunkHeapTargetBytes_;
  std::vector<std::shared_ptr<PartitionState>> round_;
  std::shared_ptr<PartitionState> parent_;
  uint64_t nextId_{1};
  RoundState roundState_{RoundState::kIdle};
  bool anyPartitionSpilled_{false};
  bool residentRowsTaken_{false};
  AppendStats appendStats_;
  mutable std::mutex spillStatsMutex_;
  common::SpillStats pendingSpillStats_;
};

/// Immutable metadata describing stored rows. Copies share consumption state
/// and retain the store and its memory pool. Segment IDs never refer to
/// partition history.
class BmStoredRows {
 public:
  BmJoinStore::DescriptorKind kind() const;
  uint64_t rangeOrdinal() const;
  bool isLastRange() const;
  uint64_t id() const;
  uint64_t parentId() const;
  BmJoinStore::PartitionBitRange partitionBits() const;
  PartitionId partition() const;
  uint64_t numRows() const;
  uint64_t logicalBytes() const;
  const void* ownerIdentity() const noexcept {
    return owner_.get();
  }
  const void* descriptorIdentity() const noexcept {
    return state_.get();
  }
  bool sameOwner(const BmStoredRows& other) const noexcept;
  bool sameIdentity(const BmStoredRows& other) const noexcept;
  void consume() const;
  const std::vector<SegmentId>& segments() const;
  const std::vector<SegmentRowRange>& segmentRanges() const;
  const std::vector<ChunkInfo>& chunkInfos() const;
  bool consumed() const;
  bool canBulkRead() const;
  bool canBulkRead(size_t admissionMultiplier) const;
  std::unique_ptr<BmJoinStoreReader> openBulkRead() const;
  std::unique_ptr<BmJoinStoreReader> openScan() const;

 private:
  BmStoredRows(
      std::shared_ptr<BmJoinStore> owner,
      std::shared_ptr<BmJoinStore::PartitionState> state);
  std::shared_ptr<BmJoinStore> owner_;
  std::shared_ptr<BmJoinStore::PartitionState> state_;
  friend class BmJoinStore;
  friend class BmJoinStoreRangeDraft;
};

class BmJoinStoreRangeDraft {
 public:
  BmJoinStoreRangeDraft(BmJoinStoreRangeDraft&& other) noexcept;
  BmJoinStoreRangeDraft& operator=(BmJoinStoreRangeDraft&& other) noexcept;
  ~BmJoinStoreRangeDraft();
  BmJoinStoreRangeDraft(const BmJoinStoreRangeDraft&) = delete;
  BmJoinStoreRangeDraft& operator=(const BmJoinStoreRangeDraft&) = delete;

  const std::vector<BmStoredRows>& descriptors() const {
    return descriptors_;
  }

 private:
  BmJoinStoreRangeDraft(
      BmStoredRows parent,
      std::vector<BmStoredRows> descriptors);
  void rollback() noexcept;

  BmStoredRows parent_;
  std::vector<BmStoredRows> descriptors_;
  bool active_{true};
  friend class BmJoinStore;
};

} // namespace bytedance::bolt::exec::bm
