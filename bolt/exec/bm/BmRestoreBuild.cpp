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

#include "bolt/exec/bm/BmRestoreBuild.h"

#include <fmt/format.h>
#include <folly/ScopeGuard.h>
#include <algorithm>
#include <cstring>
#include <optional>
#include <vector>

#include "bolt/common/base/BitUtil.h"
#include "bolt/common/base/Exceptions.h"
#include "bolt/common/memory/MemoryArbitrator.h"
#include "bolt/common/testutil/TestValue.h"
#include "bolt/exec/bm/BmHashTable.h"

namespace bytedance::bolt::exec::bm {
namespace {

bool isMemoryCapacityError(const BoltRuntimeError& error) {
  return error.errorCode() == error_code::kMemCapExceeded ||
      error.errorCode() == error_code::kMemAllocError ||
      error.errorCode() == error_code::kMemArbitrationFailure ||
      error.errorCode() == error_code::kMemArbitrationTimeout;
}

std::optional<uint64_t> computeBisectLeftRowCount(
    const std::vector<ChunkInfo>& chunks,
    const std::vector<SegmentRowRange>& segRanges,
    uint64_t totalRows,
    bool allowSingleChunkRowSplit) {
  if (totalRows <= 1) {
    return std::nullopt;
  }
  if (chunks.size() >= 2) {
    uint64_t totalCap = 0;
    for (const auto& chunk : chunks) {
      totalCap += chunk.capacityBytes;
    }
    const uint64_t halfCap = totalCap / 2;
    uint64_t prefixCap = 0;
    size_t bestSplitIdx = 1;
    uint64_t bestDiff = totalCap;
    for (size_t i = 1; i < chunks.size(); ++i) {
      prefixCap += chunks[i - 1].capacityBytes;
      const uint64_t diff =
          prefixCap >= halfCap ? prefixCap - halfCap : halfCap - prefixCap;
      if (i == 1 || diff < bestDiff) {
        bestDiff = diff;
        bestSplitIdx = i;
      }
    }
    uint64_t leftRowCount = 0;
    for (size_t i = 0; i < bestSplitIdx; ++i) {
      const auto& chunk = chunks[i].rows;
      const uint64_t chunkBegin = chunk.begin;
      const uint64_t chunkEnd = chunkBegin + chunk.count;
      for (const auto& sr : segRanges) {
        if (sr.segment != chunk.segment) {
          continue;
        }
        const uint64_t srBegin = sr.begin;
        const uint64_t srEnd = srBegin + sr.count;
        const uint64_t overlapBegin = std::max(chunkBegin, srBegin);
        const uint64_t overlapEnd = std::min(chunkEnd, srEnd);
        if (overlapEnd > overlapBegin) {
          leftRowCount += overlapEnd - overlapBegin;
        }
      }
    }
    if (leftRowCount == 0 || leftRowCount >= totalRows) {
      return allowSingleChunkRowSplit ? std::optional<uint64_t>{totalRows / 2}
                                      : std::nullopt;
    }
    return leftRowCount;
  }
  if (allowSingleChunkRowSplit) {
    return totalRows / 2;
  }
  return std::nullopt;
}

std::vector<std::vector<SegmentRowRange>> splitSegmentRowRangesAt(
    const std::vector<SegmentRowRange>& ranges,
    uint64_t leftRowCount) {
  std::vector<SegmentRowRange> left;
  std::vector<SegmentRowRange> right;
  uint64_t remainingLeft = leftRowCount;
  for (const auto& range : ranges) {
    if (range.count == 0) {
      continue;
    }
    if (remainingLeft == 0) {
      right.push_back(range);
    } else if (range.count <= remainingLeft) {
      left.push_back(range);
      remainingLeft -= range.count;
    } else {
      const auto take = static_cast<RowNumber>(remainingLeft);
      left.push_back(SegmentRowRange{
          .segment = range.segment, .begin = range.begin, .count = take});
      right.push_back(SegmentRowRange{
          .segment = range.segment,
          .begin = static_cast<RowNumber>(range.begin + take),
          .count = static_cast<RowNumber>(range.count - take)});
      remainingLeft = 0;
    }
  }
  BOLT_CHECK_EQ(remainingLeft, 0);
  BOLT_CHECK(!left.empty() && !right.empty());
  return {std::move(left), std::move(right)};
}

} // namespace

BmRestoreBuild::BmRestoreBuild(
    detail::BmHashBuildSchema schema,
    std::shared_ptr<BmJoinStore> store,
    std::shared_ptr<BmHashJoinBridge> bridge,
    memory::MemoryPool* pool,
    BmRestorePolicy policy,
    BmRestoreItem item,
    BuildNullSummary buildSummary,
    tsan_atomic<bool>* nonReclaimableSection)
    : schema_(std::move(schema)),
      store_(std::move(store)),
      container_(store_ ? store_->sharedContainer() : nullptr),
      bridge_(std::move(bridge)),
      pool_(pool),
      policy_(policy),
      item_(std::move(item)),
      buildSummary_(buildSummary),
      nonReclaimableSection_(nonReclaimableSection) {
  BOLT_CHECK_NOT_NULL(store_);
  BOLT_CHECK_NOT_NULL(container_);
  BOLT_CHECK_NOT_NULL(bridge_);
  BOLT_CHECK_NOT_NULL(pool_);
}

void BmRestoreBuild::cancel() noexcept {
  cancelled_.store(true, std::memory_order_release);
  repartitionWriting_.store(false, std::memory_order_release);
}

uint64_t BmRestoreBuild::dedupMemoryBytes() const noexcept {
  if (!dedup_) {
    return 0;
  }
  const auto reserved =
      static_cast<uint64_t>(std::max<int64_t>(0, pool_->reservedBytes()));
  return std::max<uint64_t>(dedup_->memoryBytes(), reserved);
}

uint64_t BmRestoreBuild::dropDedup() noexcept {
  if (!dedup_) {
    return 0;
  }
  const auto before = std::max<int64_t>(0, pool_->reservedBytes());
  dedup_.reset();
  pool_->release();
  const auto after = std::max<int64_t>(0, pool_->reservedBytes());
  return before > after ? static_cast<uint64_t>(before - after) : 0;
}

void BmRestoreBuild::run() {
  if (cancelled_.load(std::memory_order_acquire)) {
    return;
  }
  BOLT_CHECK(!item_.rows.consumed(), "Restore item has already been consumed");
  prepareRound();
}

void BmRestoreBuild::prepareRound() {
  const bool isRange = item_.rows.kind() == BmJoinStore::DescriptorKind::kRange;
  const auto estimate = detail::estimateBmBuildTableAdmission(
      schema_,
      item_.rows.numRows(),
      policy_.preferredOutputBatchBytes,
      policy_.outputReservationMultiple,
      item_.rows.logicalBytes());

  // Phase A: reserve hash-table + output headroom BEFORE probing BM
  // bulk-read capacity under the shared task limit.
  auto reservation =
      detail::BmTableReservation::tryReserve(pool_, estimate.reservationBytes);
  if (!reservation) {
    if (isRange) {
      if (splitRange(/*allowSingleChunkRowSplit=*/true)) {
        return;
      }
      BOLT_MEM_POOL_CAP_EXCEEDED(fmt::format(
          "BM range restore failed table reservation of {} bytes for {} rows",
          estimate.reservationBytes,
          item_.rows.numRows()));
    }
    handleCapacityMiss();
    return;
  }

  if (!item_.rows.canBulkRead(/*admissionMultiplier=*/1)) {
    reservation->release();
    reservation.reset();
    if (isRange) {
      if (splitRange(/*allowSingleChunkRowSplit=*/false)) {
        return;
      }
      BOLT_MEM_POOL_CAP_EXCEEDED(fmt::format(
          "BM range restore failed bulk-read admission for {} rows ({} bytes)",
          item_.rows.numRows(),
          item_.rows.logicalBytes()));
    }
    handleCapacityMiss();
    return;
  }

  std::unique_ptr<BmJoinStoreReader> reader;
  bool readerTransferred = false;
  auto releaseReader = [&]() noexcept {
    if (reader) {
      reader->releaseLoadedChunksNoThrow();
      reader.reset();
    }
  };
  auto readerGuard = folly::makeGuard([&]() {
    if (!readerTransferred) {
      releaseReader();
    }
  });
  std::shared_ptr<BaseHashTable> table;
  bool memoryMiss = false;
  bool rowsLoaded = false;
  try {
    reader = item_.rows.openBulkRead();
    // Both kPartition and kRange mutate row metadata (nextRowPointer /
    // probedFlag), so load via loadMutableRows() to mark touched row blocks
    // dirty.
    auto rows = reader->loadMutableRows();
    rowsLoaded = true;
    table = detail::createBmBuildTable(
        schema_,
        container_,
        std::move(rows),
        pool_,
        policy_.minTableSizeForParallelJoinBuild,
        {},
        /*hashersAlreadyAnalyzed=*/false,
        policy_.simdHashTableEnabled,
        estimate.outputHeadroomBytes);
  } catch (const BoltRuntimeError& error) {
    if (!isMemoryCapacityError(error)) {
      throw;
    }
    memoryMiss = true;
  } catch (const std::bad_alloc&) {
    memoryMiss = true;
  }
  if (memoryMiss) {
    releaseReader();
    reservation->release();
    reservation.reset();
    if (isRange) {
      if (splitRange(/*allowSingleChunkRowSplit=*/rowsLoaded)) {
        return;
      }
      BOLT_MEM_POOL_CAP_EXCEEDED(fmt::format(
          "BM range restore hit memory capacity limit for {} rows ({} bytes)",
          item_.rows.numRows(),
          item_.rows.logicalBytes()));
    }
    handleCapacityMiss();
    return;
  }

  // Phase B: release transient build/output headroom immediately; BmRowSpan
  // retains zero O(numRows) row-pointer vector memory.
  reservation->release();

  ++stats_.tableBuildCount;
  const auto partitionBits = toHashBitRange(item_.rows.partitionBits());
  readerTransferred = true;
  reservation.reset();
  auto backing =
      std::make_unique<detail::RestoreBacking>(store_, std::move(reader));
  bridge_->publishProbeTable(
      item_.rows,
      detail::makeBmPublicationMetadata(
          schema_, partitionBits, /*hasAnyBuildRows=*/true),
      buildSummary_,
      std::move(table),
      std::move(backing));
}

bool BmRestoreBuild::isSkewedPartition() const {
  if (!policy_.supportSkew || item_.rows.numRows() <= 1 ||
      !item_.siblingStats.has_value() ||
      policy_.skewMedianRatioThreshold == 0) {
    return false;
  }
  const auto& sibling = *item_.siblingStats;
  if (sibling.partitionBits.numPartitions() <= 1 || sibling.totalRows == 0) {
    return false;
  }
  const uint64_t threshold = policy_.skewMedianRatioThreshold;
  const bool rowSkewed = static_cast<unsigned __int128>(item_.rows.numRows()) >=
      static_cast<unsigned __int128>(sibling.medianRows) * threshold;
  const bool byteSkewed =
      static_cast<unsigned __int128>(item_.rows.logicalBytes()) >=
      static_cast<unsigned __int128>(sibling.medianLogicalBytes) * threshold;
  return rowSkewed || byteSkewed;
}

void BmRestoreBuild::handleCapacityMiss() {
  BOLT_CHECK(
      item_.rows.kind() == BmJoinStore::DescriptorKind::kPartition,
      "Range descriptor must not enter handleCapacityMiss");
  ++stats_.capacityMissCount;

  if (isSkewedPartition()) {
    replaceWithRanges();
    return;
  }

  const auto currentBits = toHashBitRange(item_.rows.partitionBits());
  if (currentBits.end() >= 64 ||
      (policy_.maxSpillLevel >= 0 && item_.depth >= policy_.maxSpillLevel)) {
    if (policy_.supportSkew && item_.rows.numRows() > 1) {
      replaceWithRanges();
      return;
    }
    BOLT_MEM_POOL_CAP_EXCEEDED(fmt::format(
        "BM restore cannot fit partition {} (depth={}, bits=[{}, {}), rows={}) "
        "and cannot repartition further",
        item_.rows.id(),
        item_.depth,
        currentBits.begin(),
        currentBits.end(),
        item_.rows.numRows()));
  }

  repartition();
}

uint64_t BmRestoreBuild::hashRow(const char* row) const {
  if (schema_.cacheHash) {
    uint64_t hash = 0;
    std::memcpy(
        &hash, row + container_->layout().cachedHashOffset(), sizeof(hash));
    return hash;
  }
  const auto numKeys = container_->numKeyColumns();
  uint64_t hash = 0;
  for (int32_t k = 0; k < numKeys; ++k) {
    const auto colHash = container_->hash(row, k);
    hash = k == 0 ? colHash : bits::hashMix(hash, colHash);
  }
  return hash;
}

void BmRestoreBuild::repartition() {
  const auto currentBits = toHashBitRange(item_.rows.partitionBits());
  const uint8_t nextBegin = currentBits.numBits() == 0
      ? std::min<uint8_t>(policy_.spillStartPartitionBit, 63)
      : currentBits.end();
  const uint8_t nextCount = std::min<uint8_t>(
      std::max<uint8_t>(1, policy_.spillNumPartitionBits),
      static_cast<uint8_t>(64 - nextBegin));
  const HashBitRange nextBits(
      nextBegin, static_cast<uint8_t>(nextBegin + nextCount));
  const int32_t numChildren = nextBits.numPartitions();

  uint64_t maxChunkBytes = 0;
  for (const auto& chunk : item_.rows.chunkInfos()) {
    maxChunkBytes = std::max<uint64_t>(maxChunkBytes, chunk.capacityBytes);
  }
  const uint64_t windowBudget =
      std::max<uint64_t>(policy_.preferredOutputBatchBytes, maxChunkBytes);

  auto reader = item_.rows.openScan();
  store_->preparePartitions(
      {nextBits.begin(), nextBits.numBits()}, &item_.rows);
  bool committedOrAborted = false;
  auto abortGuard = folly::makeGuard([&]() {
    if (!committedOrAborted) {
      reader.reset();
      try {
        store_->abortChildren(item_.rows);
      } catch (...) {
      }
    }
  });

  // Hoist window buffers outside the loop to avoid per-window heap churn.
  std::vector<std::vector<const char*>> rowsByPartition(numChildren);
  std::vector<BmJoinStore::ResidentPartitionBatch> batches;
  batches.reserve(numChildren);

  if (schema_.dropDuplicates) {
    dedup_ = std::make_unique<detail::BmKeyDedup>(
        schema_.keyTypes, pool_, policy_.simdHashTableEnabled);
  }
  RowVectorPtr keySlice;
  auto dedupGuard = folly::makeGuard([&]() {
    keySlice.reset();
    if (dedup_) {
      dedup_.reset();
      pool_->release();
    }
  });

  const auto keyType =
      ROW(std::vector<std::string>(schema_.keyTypes.size(), ""),
          std::vector<TypePtr>(schema_.keyTypes));
  const auto numKeys = schema_.keyTypes.size();
  constexpr vector_size_t kDedupSliceRows = 4096;

  auto bucketRow = [&](const char* row) {
    const auto h = hashRow(row);
    const auto p = nextBits.partition(h, numChildren);
    BOLT_DCHECK_GE(p, 0);
    rowsByPartition[p].push_back(row);
  };

  uint64_t dedupDroppedRows = 0;

  {
    repartitionWriting_.store(true, std::memory_order_release);
    auto resetWriting = folly::makeGuard(
        [&]() { repartitionWriting_.store(false, std::memory_order_release); });

    for (;;) {
      if (cancelled_.load(std::memory_order_acquire)) {
        return;
      }
      BmJoinStoreReader::Window window;
      {
        std::optional<detail::BmBuildReclaimableScope> reclaimScope;
        if (nonReclaimableSection_ != nullptr) {
          reclaimScope.emplace(nonReclaimableSection_);
        }
        window = reader->nextWindow(windowBudget);
        if (window.empty()) {
          break;
        }
        ++stats_.repartitionWindows;
        stats_.repartitionRows += window.rows.size();

        BOLT_TEST_ADJUST(
            "bytedance::bolt::exec::bm::BmRestoreBuild::repartitionHash", this);
      }

      for (auto& partRows : rowsByPartition) {
        partRows.clear();
      }

      if (dedup_) {
        const size_t totalWindowRows = window.rows.size();
        for (size_t offset = 0; offset < totalWindowRows;
             offset += kDedupSliceRows) {
          if (!dedup_) {
            keySlice.reset();
            for (size_t i = offset; i < totalWindowRows; ++i) {
              bucketRow(window.rows[i]);
            }
            break;
          }
          const auto sliceSize = static_cast<vector_size_t>(
              std::min<size_t>(kDedupSliceRows, totalWindowRows - offset));
          bool reserved = true;
          {
            // Keep keySlice allocation/extraction and reserveFor() reclaimable
            // so arbitration can spill or drop dedup_ under memory pressure.
            std::optional<detail::BmBuildReclaimableScope> reclaimScope;
            if (nonReclaimableSection_ != nullptr) {
              reclaimScope.emplace(nonReclaimableSection_);
            }
            if (!keySlice) {
              std::vector<VectorPtr> children(numKeys);
              for (size_t k = 0; k < numKeys; ++k) {
                children[k] =
                    BaseVector::create(schema_.keyTypes[k], sliceSize, pool_);
              }
              keySlice = std::make_shared<RowVector>(
                  pool_, keyType, nullptr, sliceSize, std::move(children));
            } else {
              for (size_t k = 0; k < numKeys; ++k) {
                BaseVector::prepareForReuse(keySlice->childAt(k), sliceSize);
              }
              keySlice->resize(sliceSize);
            }
            for (size_t k = 0; k < numKeys; ++k) {
              container_->extractColumnResident(
                  window.rows.data() + offset,
                  sliceSize,
                  static_cast<int32_t>(k),
                  0,
                  keySlice->childAt(k));
            }
            if (dedup_) {
              reserved = dedup_->reserveFor(keySlice);
            }
          }
          if (!dedup_) {
            keySlice.reset();
            pool_->release();
            for (size_t i = offset; i < totalWindowRows; ++i) {
              bucketRow(window.rows[i]);
            }
            break;
          }
          if (!reserved) {
            keySlice.reset();
            dropDedup();
            for (size_t i = offset; i < totalWindowRows; ++i) {
              bucketRow(window.rows[i]);
            }
            break;
          }
          vector_size_t newCount = 0;
          auto newIndices = dedup_->filterNew(keySlice, newCount);
          dedupDroppedRows += static_cast<uint64_t>(sliceSize - newCount);
          pool_->release();
          if (newCount == sliceSize) {
            for (vector_size_t j = 0; j < sliceSize; ++j) {
              bucketRow(window.rows[offset + j]);
            }
          } else if (newCount > 0) {
            const auto* rawIdx = newIndices->as<vector_size_t>();
            for (vector_size_t j = 0; j < newCount; ++j) {
              bucketRow(window.rows[offset + rawIdx[j]]);
            }
          }
          if (dedup_->shouldAbandonEarly(
                  policy_.abandonBuildNoDupHashMinRows,
                  policy_.abandonBuildNoDupHashMinPct)) {
            keySlice.reset();
            dropDedup();
            ++stats_.dedupEarlyAbandonCount;
          }
        }
      } else {
        keySlice.reset();
        for (size_t i = 0; i < window.rows.size(); ++i) {
          bucketRow(window.rows[i]);
        }
      }

      batches.clear();
      for (PartitionId p = 0; p < numChildren; ++p) {
        if (!rowsByPartition[p].empty()) {
          batches.push_back(BmJoinStore::ResidentPartitionBatch{
              .partition = p,
              .rows = {rowsByPartition[p].data(), rowsByPartition[p].size()},
          });
        }
      }
      if (!batches.empty()) {
        std::optional<detail::BmBuildReclaimableScope> reclaimScope;
        if (nonReclaimableSection_ != nullptr) {
          reclaimScope.emplace(nonReclaimableSection_);
        }
        store_->appendResidentBatches(batches, window.loadedBytes);
      }
      reader->evictLoadedChunks();
    }
  }

  keySlice.reset();
  dedup_.reset();
  pool_->release();
  dedupGuard.dismiss();

  reader.reset();
  BOLT_TEST_ADJUST(
      "bytedance::bolt::exec::bm::BmRestoreBuild::repartitionSpill", this);

  auto allChildren = store_->spillAll();
  std::vector<BmStoredRows> nonEmptyChildren;
  nonEmptyChildren.reserve(allChildren.size());
  uint64_t totalChildRows = 0;
  for (auto& child : allChildren) {
    if (child.numRows() > 0) {
      totalChildRows += child.numRows();
      nonEmptyChildren.push_back(std::move(child));
    }
  }

  const bool madeProgress = nonEmptyChildren.size() > 1 ||
      (schema_.dropDuplicates && totalChildRows < item_.rows.numRows());
  if (!madeProgress) {
    store_->abortChildren(item_.rows);
    committedOrAborted = true;
    if (policy_.supportSkew && item_.rows.numRows() > 1) {
      replaceWithRanges();
      return;
    }
    const bool isFilteredSemiOrAnti = schema_.hasFilter &&
        (isLeftSemiFilterJoin(schema_.joinType) ||
         isLeftSemiProjectJoin(schema_.joinType) ||
         isAntiJoin(schema_.joinType));
    BOLT_MEM_POOL_CAP_EXCEEDED(fmt::format(
        "BM recursive repartition made no progress{} for partition {} (rows={})",
        isFilteredSemiOrAnti
            ? " (filtered SEMI/ANTI single-key skew does not yet support "
              "range-split fallback)"
            : " and range skew fallback is disabled",
        item_.rows.id(),
        item_.rows.numRows()));
  }

  ++stats_.repartitionCount;
  const auto siblingStats = computeBmSiblingStats(nonEmptyChildren);
  std::vector<BmRestoreItem> childItems;
  childItems.reserve(nonEmptyChildren.size());
  for (auto& child : nonEmptyChildren) {
    childItems.push_back(
        BmRestoreItem{std::move(child), item_.depth + 1, siblingStats});
  }

  const bool committed = bridge_->commitRepartitionRoute(
      item_.rows,
      detail::makeBmPublicationMetadata(
          schema_, nextBits, /*hasAnyBuildRows=*/true),
      buildSummary_,
      std::move(childItems),
      [&] { store_->commitChildren(item_.rows, dedupDroppedRows); });
  if (committed) {
    committedOrAborted = true;
  }
}

void BmRestoreBuild::replaceWithRanges() {
  if (item_.rows.kind() != BmJoinStore::DescriptorKind::kPartition ||
      item_.rows.numRows() <= 1) {
    BOLT_MEM_POOL_CAP_EXCEEDED(fmt::format(
        "BM restore cannot range-split descriptor {} (kind={}, rows={})",
        item_.rows.id(),
        static_cast<int>(item_.rows.kind()),
        item_.rows.numRows()));
  }

  const auto leftRowCount = computeBisectLeftRowCount(
      item_.rows.chunkInfos(),
      item_.rows.segmentRanges(),
      item_.rows.numRows(),
      /*allowSingleChunkRowSplit=*/true);
  BOLT_CHECK(leftRowCount.has_value());
  const auto directory =
      splitSegmentRowRangesAt(item_.rows.segmentRanges(), *leftRowCount);
  auto draft = store_->prepareRanges(item_.rows, directory);
  const auto& descriptors = draft.descriptors();
  std::vector<BmRestoreItem> rangeItems;
  rangeItems.reserve(descriptors.size());
  for (const auto& descriptor : descriptors) {
    rangeItems.push_back(BmRestoreItem{descriptor, item_.depth, std::nullopt});
  }

  ++stats_.rangeSplitCount;
  bridge_->commitRanges(item_.rows, std::move(rangeItems), [&] {
    store_->commitRanges(std::move(draft));
  });
}

bool BmRestoreBuild::splitRange(bool allowSingleChunkRowSplit) {
  BOLT_CHECK(
      item_.rows.kind() == BmJoinStore::DescriptorKind::kRange,
      "splitRange requires a range descriptor");
  const auto leftRowCount = computeBisectLeftRowCount(
      item_.rows.chunkInfos(),
      item_.rows.segmentRanges(),
      item_.rows.numRows(),
      allowSingleChunkRowSplit);
  if (!leftRowCount.has_value()) {
    return false;
  }

  const auto directory =
      splitSegmentRowRangesAt(item_.rows.segmentRanges(), *leftRowCount);
  auto draft = store_->prepareSplitRange(item_.rows, directory);
  const auto& descriptors = draft.descriptors();
  std::vector<BmRestoreItem> rangeItems;
  rangeItems.reserve(descriptors.size());
  for (const auto& descriptor : descriptors) {
    rangeItems.push_back(BmRestoreItem{descriptor, item_.depth, std::nullopt});
  }

  ++stats_.capacityMissCount;
  ++stats_.rangeSplitCount;
  bridge_->commitRanges(item_.rows, std::move(rangeItems), [&] {
    store_->commitRanges(std::move(draft));
  });
  return true;
}

} // namespace bytedance::bolt::exec::bm
