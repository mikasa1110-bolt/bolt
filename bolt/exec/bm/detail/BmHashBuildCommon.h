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

#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

#include "bolt/common/base/Exceptions.h"
#include "bolt/common/base/Portability.h"
#include "bolt/common/memory/MemoryPool.h"
#include "bolt/core/PlanNode.h"
#include "bolt/exec/HashBitRange.h"
#include "bolt/exec/HashTable.h"
#include "bolt/exec/bm/BmHashJoinBridge.h"
#include "bolt/exec/bm/BmHashTable.h"
#include "bolt/exec/bm/BmJoinStore.h"
#include "bolt/exec/bm/BmRowContainer.h"
#include "bolt/type/Type.h"

namespace bytedance::bolt::exec::bm::detail {

struct BmHashBuildSchema {
  core::JoinType joinType{core::JoinType::kInner};
  bool nullAware{false};
  bool hasFilter{false};
  RowTypePtr inputType;
  RowTypePtr tableType;
  std::vector<column_index_t> sourceKeyChannels;
  std::vector<column_index_t> sourceDependentChannels;
  std::vector<TypePtr> keyTypes;
  std::vector<TypePtr> dependentTypes;
  std::vector<bool> nullableColumns;
  bool dropDuplicates{false};
  bool hasNextRowPointer{true};
  bool hasProbedFlag{false};
  bool cacheHash{false};
  bool retainNullKeys{false};
};

BmHashBuildSchema makeBmHashBuildSchema(
    const std::shared_ptr<const core::HashJoinNode>& joinNode);

/// Returns true iff every key column type supports ValueIds (used solely for
/// admission estimates to avoid reserving an unreachable array directory).
bool allKeysSupportValueIds(const BmHashBuildSchema& schema);

/// Estimates hash-table admission bytes using the guaranteed kHash directory;
/// BmHashTable upgrades to kArray on demand when memory permits. Caps probe
/// output headroom at min(buildDataBytes / 2, preferred * multiple) to match
/// Legacy HashBuild::probeAdmissionExtraReservationBytes() so small builds
/// do not reserve 80 MiB of output slack.
BmHashTable::JoinTableAdmissionEstimate estimateBmBuildTableAdmission(
    const BmHashBuildSchema& schema,
    uint64_t numRows,
    uint64_t preferredOutputBatchBytes,
    uint64_t outputReservationMultiple,
    uint64_t buildDataBytes);

/// Always requests HashMode::kArray so BmHashTable::configureHashMode() freely
/// selects kArray -> kNormalizedKey -> kHash independently of cacheHash.
std::shared_ptr<BaseHashTable> createBmBuildTable(
    const BmHashBuildSchema& schema,
    std::shared_ptr<BmRowContainer> container,
    std::vector<BmRowSpan> spans,
    memory::MemoryPool* pool,
    uint32_t minTableSizeForParallelJoinBuild,
    std::vector<std::unique_ptr<VectorHasher>> hashers = {},
    bool hashersAlreadyAnalyzed = false,
    bool simdHashTableEnabled = true,
    uint64_t protectedHeadroomBytes = 0);

/// Computes the unified memory budget visible to BM join planning. Subtracts
/// non-join sibling usage from taskPool->maxCapacity() (excluding both
/// joinNodePool and storeAllocationPool) and clamps by spillMemoryThreshold
/// when positive. Returns 0 when unbounded.
uint64_t computeBmReferenceBudgetBytes(
    const memory::MemoryPool* taskPool,
    const memory::MemoryPool* joinNodePool,
    uint64_t spillMemoryThreshold,
    const memory::MemoryPool* storeAllocationPool = nullptr);

BmPublicationMetadata makeBmPublicationMetadata(
    const BmHashBuildSchema& schema,
    HashBitRange partitionBits,
    bool hasAnyBuildRows);

bool bmJoinSupportsSkewPartition(
    core::JoinType joinType,
    bool skewConfigEnabled);

/// Temporarily clears an operator's non-reclaimable flag so BM writes or
/// repartition windows can yield memory to the arbitrator.
class BmBuildReclaimableScope {
 public:
  explicit BmBuildReclaimableScope(tsan_atomic<bool>* nonReclaimableSection)
      : nonReclaimableSection_(nonReclaimableSection) {
    if (nonReclaimableSection_ != nullptr) {
      previous_ = *nonReclaimableSection_;
      *nonReclaimableSection_ = false;
    }
  }

  ~BmBuildReclaimableScope() {
    if (nonReclaimableSection_ != nullptr) {
      *nonReclaimableSection_ = previous_;
    }
  }

  BmBuildReclaimableScope(const BmBuildReclaimableScope&) = delete;
  BmBuildReclaimableScope& operator=(const BmBuildReclaimableScope&) = delete;

 private:
  tsan_atomic<bool>* nonReclaimableSection_{nullptr};
  bool previous_{false};
};

/// Two-phase reservation: Phase A reserves full build + output headroom before
/// table construction; Phase B calls release() before publishing so output
/// headroom returns immediately to the Task pool for Probe (BmRowSpan retains
/// no O(numRows) row-pointer vector).
class BmTableReservation {
 public:
  static std::shared_ptr<BmTableReservation> tryReserve(
      memory::MemoryPool* pool,
      uint64_t bytes) {
    BOLT_CHECK_NOT_NULL(pool);
    if (bytes == 0) {
      return std::shared_ptr<BmTableReservation>(
          new BmTableReservation(pool, 0));
    }
    if (!pool->maybeReserve(bytes)) {
      return nullptr;
    }
    return std::shared_ptr<BmTableReservation>(
        new BmTableReservation(pool, bytes));
  }

  ~BmTableReservation() {
    release();
  }

  BmTableReservation(const BmTableReservation&) = delete;
  BmTableReservation& operator=(const BmTableReservation&) = delete;

  uint64_t reservedBytes() const noexcept {
    return reservedBytes_;
  }

  void release() noexcept {
    if (pool_ != nullptr && reservedBytes_ > 0) {
      pool_->release();
      reservedBytes_ = 0;
    }
  }

 private:
  BmTableReservation(memory::MemoryPool* pool, uint64_t reservedBytes)
      : pool_(pool), reservedBytes_(reservedBytes) {}

  memory::MemoryPool* pool_{nullptr};
  uint64_t reservedBytes_{0};
};

/// Retains store ownership while a resident BM hash table is live.
class ResidentBacking final : public PublicationBacking {
 public:
  explicit ResidentBacking(std::shared_ptr<BmJoinStore> store)
      : store_(std::move(store)) {}

  ~ResidentBacking() override {
    releaseReadResources();
    store_.reset();
  }

  void releaseReadResources() noexcept override {}

 private:
  std::shared_ptr<BmJoinStore> store_;
};

/// Retains store and reader pins for a restored BM hash table.
/// releaseReadResources() unpins before descriptor consumption.
class RestoreBacking final : public PublicationBacking {
 public:
  RestoreBacking(
      std::shared_ptr<BmJoinStore> store,
      std::unique_ptr<BmJoinStoreReader> reader)
      : store_(std::move(store)), reader_(std::move(reader)) {}

  ~RestoreBacking() override {
    releaseReadResources();
    store_.reset();
  }

  void releaseReadResources() noexcept override {
    if (reader_) {
      reader_->releaseLoadedChunksNoThrow();
      reader_.reset();
    }
  }

 private:
  std::shared_ptr<BmJoinStore> store_;
  std::unique_ptr<BmJoinStoreReader> reader_;
};

} // namespace bytedance::bolt::exec::bm::detail
