/*
 * Copyright (c) Facebook, Inc. and its affiliates.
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
 *
 * --------------------------------------------------------------------------
 * Copyright (c) ByteDance Ltd. and/or its affiliates.
 * SPDX-License-Identifier: Apache-2.0
 *
 * This file has been modified by ByteDance Ltd. and/or its affiliates on
 * 2026-12-25.
 *
 * Original file was released under the Apache License 2.0,
 * with the full license text available at:
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * This modified file is released under the same license.
 * --------------------------------------------------------------------------
 */

#include "bolt/exec/bm/BmHashTable.h"
#include "bolt/common/process/ProcessBase.h"
#include "bolt/exec/HashTableSimd-inl.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include <boost/sort/pdqsort/pdqsort.hpp>
#include <folly/ScopeGuard.h>
#include "bolt/common/base/CheckedArithmetic.h"
#include "bolt/common/base/Exceptions.h"
#include "bolt/common/base/Portability.h"
#include "bolt/common/base/SimdUtil.h"
#include "bolt/common/testutil/TestValue.h"
#include "bolt/exec/RowContainer.h"
#include "bolt/exec/bm/BmJoinRowAccess.h"

namespace bytedance::bolt::exec::bm {

class BmHashTable::Bucket {
 public:
  static constexpr uint64_t kBucketSize = 128;

  char* pointerAt(int32_t slot) const {
    uint64_t word = 0;
    std::memcpy(&word, &pointers_[kPointerSize * slot], sizeof(word));
    return reinterpret_cast<char*>(word & kPointerMask);
  }

  void setPointer(int32_t slot, char* row) {
    uint64_t word = 0;
    std::memcpy(&word, &pointers_[kPointerSize * slot], sizeof(word));
    word = (word & ~kPointerMask) | reinterpret_cast<uintptr_t>(row);
    std::memcpy(&pointers_[kPointerSize * slot], &word, sizeof(word));
  }

  uint8_t tagAt(int32_t slot) const {
    return reinterpret_cast<const uint8_t*>(&tags_)[slot];
  }

  void setTag(int32_t slot, uint8_t tag) {
    reinterpret_cast<uint8_t*>(&tags_)[slot] = tag;
  }

 private:
  static constexpr uint8_t kPointerSignificantBits = 48;
  static constexpr uint64_t kPointerMask =
      bits::lowMask(kPointerSignificantBits);
  static constexpr int32_t kPointerSize = kPointerSignificantBits / 8;

  TagVector tags_;
  char pointers_[sizeof(TagVector) * kPointerSize];
  char padding_[16];

  static void verifySize() {
    static_assert(sizeof(Bucket) == kBucketSize);
    static_assert(
        offsetof(Bucket, padding_) ==
        offsetof(Bucket, pointers_) + sizeof(pointers_));
    static_assert(sizeof(padding_) >= sizeof(uint64_t) - kPointerSize);
  }
};

// Per-lookup bucket traversal state. Keep these template definitions local
// to the BM table instead of redefining the legacy exec::ProbeState members.
class BmHashTable::ProbeState {
 public:
  enum class Operation { kProbe, kInsert, kErase };

  static constexpr uint8_t kTombstoneTag = 0x7f;
  static constexpr uint8_t kEmptyTag = 0x00;
  static constexpr int32_t kFullMask = 0xffff;

  template <typename Table>
  void preProbe(const Table& table, uint64_t hash, int32_t row) {
    row_ = row;
    bucketOffset_ = table.bucketOffset(hash);
    const auto tag = BaseHashTable::hashTag(hash);
    wantedTags_ = BaseHashTable::TagVector::broadcast(tag);
    group_ = nullptr;
    indexInTags_ = kNotSet;
    __builtin_prefetch(
        reinterpret_cast<uint8_t*>(table.table_) + bucketOffset_);
  }

  template <Operation Op = Operation::kProbe, typename Table>
  void firstProbe(const Table& table, int32_t firstKey) {
    tagsInTable_ = BaseHashTable::loadTags(
        reinterpret_cast<uint8_t*>(table.table_), bucketOffset_);

    hits_ = simd::toBitMask(tagsInTable_ == wantedTags_);
    if (hits_) {
      loadNextHit<Op>(table, firstKey);
    }
  }

  template <Operation Op, typename Compare, typename Insert, typename Table>
  char* fullProbe(
      Table& table,
      int32_t firstKey,
      Compare compare,
      Insert insert,
      int64_t& numTombstones,
      bool extraCheck,
      TableInsertPartitionInfo* partitionInfo = nullptr) {
    BOLT_DCHECK(partitionInfo == nullptr || Op == Operation::kInsert);

    if (group_ && compare(group_, row_)) {
      if (Op == Operation::kErase) {
        eraseHit(table, numTombstones);
      }

      return group_;
    }

    auto* alreadyChecked = group_;
    if (extraCheck) {
      tagsInTable_ = table.loadTags(bucketOffset_);
      hits_ = simd::toBitMask(tagsInTable_ == wantedTags_);
    }

    const int64_t startBucketOffset = bucketOffset_;
    int64_t insertBucketOffset = -1;
    const auto kEmptyGroup = BaseHashTable::TagVector::broadcast(0);
    const auto kTombstoneGroup =
        BaseHashTable::TagVector::broadcast(kTombstoneTag);
    for (int64_t numProbedBuckets = 0; numProbedBuckets < table.numBuckets();
         ++numProbedBuckets) {
      if constexpr (Op == Operation::kInsert) {
        if (partitionInfo != nullptr) {
          if (FOLLY_UNLIKELY(!partitionInfo->inRange(bucketOffset_))) {
            return insert(row_, bucketOffset_);
          }
          if (FOLLY_UNLIKELY(
                  (bucketOffset_ <= startBucketOffset) &&
                  (numProbedBuckets > 0))) {
            return insert(row_, partitionInfo->end);
          }
        }
      }

      while (hits_ > 0) {
        loadNextHit<Op>(table, firstKey);
        if ((!extraCheck || group_ != alreadyChecked) &&
            compare(group_, row_)) {
          if (Op == Operation::kErase) {
            eraseHit(table, numTombstones);
          }

          return group_;
        }
      }

      uint16_t empty = simd::toBitMask(tagsInTable_ == kEmptyGroup) & kFullMask;
      if (empty > 0) {
        if (Op == Operation::kProbe) {
          return nullptr;
        }
        if (Op == Operation::kErase) {
          BOLT_FAIL("Erasing non-existing entry");
        }
        if (indexInTags_ != kNotSet) {
          --numTombstones;
          return insert(row_, insertBucketOffset + indexInTags_);
        }
        auto pos = bits::getAndClearLastSetBit(empty);
        return insert(row_, bucketOffset_ + pos);
      }
      if (Op == Operation::kInsert && indexInTags_ == kNotSet) {
        uint16_t tombstones =
            simd::toBitMask(tagsInTable_ == kTombstoneGroup) & kFullMask;
        if (tombstones > 0) {
          insertBucketOffset = bucketOffset_;
          indexInTags_ = bits::getAndClearLastSetBit(tombstones);
        }
      }
      bucketOffset_ = table.nextBucketOffset(bucketOffset_);
      tagsInTable_ = table.loadTags(bucketOffset_);
      hits_ = simd::toBitMask(tagsInTable_ == wantedTags_);
    }
    BOLT_FAIL(
        "Have looped through all the buckets in table: {}", table.toString());
  }

 private:
  template <Operation Op, typename Table>
  void loadNextHit(Table& table, int32_t firstKey) {
    const int32_t hit = bits::getAndClearLastSetBit(hits_);

    if (Op == Operation::kErase) {
      indexInTags_ = hit;
    }
    group_ = table.row(bucketOffset_, hit);
    __builtin_prefetch(group_ + firstKey);
  }

  template <typename Table>
  void eraseHit(Table& table, int64_t& numTombstones) {
    const auto kEmptyGroup = BaseHashTable::TagVector::broadcast(kEmptyTag);
    const bool hasEmptyGroup =
        simd::toBitMask(tagsInTable_ == kEmptyGroup) != 0;

    table.bucketAt(bucketOffset_)
        ->setTag(indexInTags_, hasEmptyGroup ? 0 : kTombstoneTag);
    numTombstones += !hasEmptyGroup;
  }

  static constexpr uint8_t kNotSet = 0xff;

  char* group_;
  BaseHashTable::TagVector wantedTags_;
  BaseHashTable::TagVector tagsInTable_;
  int32_t row_;
  int64_t bucketOffset_;
  BaseHashTable::MaskType hits_;
  uint8_t indexInTags_ = kNotSet;
};

namespace {

inline uint64_t mixNormalizedKey(uint64_t k, uint8_t /*bits*/) {
  return folly::hasher<uint64_t>()(k);
}

void populateNormalizedKeys(HashLookup& lookup, int8_t sizeBits) {
  if (lookup.rows.empty()) {
    return;
  }
  uint64_t* __restrict hashes = lookup.hashes.data();
  const int32_t end = lookup.rows.back() + 1;
  if (end / 4 < lookup.rows.size()) {
    for (int32_t row = 0; row < end; ++row) {
      hashes[row] = mixNormalizedKey(hashes[row], sizeBits);
    }
    return;
  }
  for (auto row : lookup.rows) {
    hashes[row] = mixNormalizedKey(hashes[row], sizeBits);
  }
}

uint64_t bmJoinTableCapacity(uint64_t numRows) {
  if (numRows > (uint64_t{1} << 63)) {
    BOLT_ARITHMETIC_ERROR(
        "BM join hash table slot count cannot be rounded to a power of two: {}",
        numRows);
  }
  auto capacity = std::max<uint64_t>(2048, bits::nextPowerOfTwo(numRows));
  if (numRows > (capacity - capacity / 8)) {
    if (capacity > (uint64_t{1} << 62)) {
      BOLT_ARITHMETIC_ERROR(
          "BM join hash table slot count cannot be doubled: {}", numRows);
    }
    capacity *= 2;
  }
  return capacity;
}

uint64_t buildHashScratchBytes(uint64_t numRows) {
  if (numRows == 0) {
    return 0;
  }
  const auto batchRows =
      std::min<uint64_t>(numRows, BmHashTable::kBuildHashBatchSize);
  const auto rawHashBytes = checkedPlus<uint64_t>(
      checkedMultiply<uint64_t>(
          batchRows, sizeof(uint64_t), "BM build hash scratch bytes"),
      uint64_t{2 * simd::kPadding},
      "BM build hash scratch padding bytes");
  if (rawHashBytes > (uint64_t{1} << 63)) {
    BOLT_ARITHMETIC_ERROR(
        "BM build hash scratch bytes cannot be rounded to a power of two: {}",
        rawHashBytes);
  }
  return bits::nextPowerOfTwo(rawHashBytes);
}

} // namespace

uint64_t BmHashTable::estimateBmJoinTableDirectoryBytes(uint64_t numRows) {
  const auto bytes = checkedMultiply<uint64_t>(
      bmJoinTableCapacity(numRows),
      sizeof(char*),
      "BM join hash table directory bytes");
  const auto pageSize = uint64_t{memory::AllocationTraits::kPageSize};
  return checkedMultiply<uint64_t>(
      checkedPlus<uint64_t>(
          bytes, pageSize - 1, "BM join hash table page alignment") /
          pageSize,
      pageSize,
      "BM join hash table page-aligned bytes");
}

BmHashTable::JoinTableAdmissionEstimate
BmHashTable::estimateBmJoinTableAdmission(
    uint64_t numRows,
    uint64_t outputBatchBytes,
    uint64_t outputReservationMultiple,
    HashMode requestedMode) {
  JoinTableAdmissionEstimate estimate;
  estimate.genericDirectoryBytes = estimateBmJoinTableDirectoryBytes(numRows);
  estimate.arrayDirectoryBytes = requestedMode == HashMode::kArray
      ? checkedMultiply<uint64_t>(
            kArrayHashMaxSize,
            tableSlotSize(),
            "BM array directory upper bound")
      : uint64_t{0};
  estimate.directoryBytes =
      std::max(estimate.genericDirectoryBytes, estimate.arrayDirectoryBytes);
  estimate.outputHeadroomBytes = checkedMultiply<uint64_t>(
      outputBatchBytes,
      outputReservationMultiple,
      "BM restore output headroom bytes");
  estimate.rowPointerBytes = 0;
  estimate.buildHashScratchBytes = buildHashScratchBytes(numRows);
  auto totalBytes = checkedPlus<uint64_t>(
      estimate.directoryBytes,
      estimate.outputHeadroomBytes,
      "BM restore admission reservation bytes");
  totalBytes = checkedPlus<uint64_t>(
      totalBytes,
      estimate.rowPointerBytes,
      "BM restore row pointer reservation bytes");
  totalBytes = checkedPlus<uint64_t>(
      totalBytes,
      estimate.buildHashScratchBytes,
      "BM restore hash scratch reservation bytes");
  const auto pageSize = uint64_t{memory::AllocationTraits::kPageSize};
  estimate.reservationBytes = checkedMultiply<uint64_t>(
      checkedPlus<uint64_t>(
          totalBytes, pageSize - 1, "BM restore admission page alignment") /
          pageSize,
      pageSize,
      "BM restore admission page-aligned bytes");
  return estimate;
}

// Build the hash index over contiguous chunk-backed BM row spans without
// retaining an O(numRows) row-pointer array; container_ retains shared
// ownership of row storage.
BmHashTable::BmHashTable(
    std::vector<std::unique_ptr<VectorHasher>>&& hashers,
    bool /*ignoreNullKeys*/,
    bool allowDuplicates,
    bool hasProbedFlag,
    HashMode mode,
    uint32_t minTableSizeForParallelJoinBuild,
    memory::MemoryPool* pool,
    BmJoinBuildRows bmRows,
    bool hashersAlreadyAnalyzed,
    bool enableSimd,
    uint64_t protectedHeadroomBytes)
    : BaseHashTable(std::move(hashers)),
      container_(std::move(bmRows.container)),
      access_(*container_),
      spans_(std::move(bmRows.spans)),
      allowDuplicates_(allowDuplicates),
      hasProbedFlag_(hasProbedFlag),
      requestedHashMode_(mode),
      hashMode_(mode),
      hashersSeeded_(hashersAlreadyAnalyzed),
      simdEnabled_(enableSimd),
      keyColumnHasNulls_(container_ ? container_->numKeyColumns() : 0, false),
      minTableSizeForParallelJoinBuild_(minTableSizeForParallelJoinBuild),
      protectedHeadroomBytes_(protectedHeadroomBytes),
      pool_(pool) {
  BOLT_CHECK_NOT_NULL(
      container_,
      "BM-backed HashTable requires typed BmRowContainer ownership");
  BOLT_CHECK_EQ(
      container_->layout().hasNextRowPointer(),
      allowDuplicates_,
      "BM join rows next-pointer layout must match duplicate requirement");
  BOLT_CHECK_EQ(
      container_->layout().hasProbedFlag(),
      hasProbedFlag_,
      "BM join rows probed layout must match probed requirement");
  BOLT_CHECK_EQ(
      container_->numKeyColumns(),
      hashers_.size(),
      "BM join rows key count must match hashers");
  simdRowColumns_.reserve(hashers_.size());
  for (size_t i = 0; i < hashers_.size(); ++i) {
    const auto& col = container_->layout().column(i);
    const int32_t nullBitOffset = col.nullable
        ? static_cast<int32_t>(
              col.nullByte * 8 + std::countr_zero(col.nullMask))
        : RowColumn::kNotNullOffset;
    simdRowColumns_.emplace_back(
        static_cast<int32_t>(col.offset), nullBitOffset);
  }
  for (const auto& span : spans_) {
    totalSpanRows_ = checkedPlus<uint64_t>(
        totalSpanRows_, span.count, "BM join build total span rows");
  }
  if (hasProbedFlag_) {
    access_.clearProbedFlags(
        folly::Range<const bm::BmRowSpan*>(spans_.data(), spans_.size()));
  }
  bool extraArrayReservation = false;
  auto releaseExtraReservation = folly::makeGuard([&]() {
    if (extraArrayReservation) {
      pool_->release();
    }
  });
  configureHashMode(requestedHashMode_, &extraArrayReservation);
  buildHashTable();
}

HashStringAllocator* BmHashTable::stringAllocator() {
  BOLT_FAIL("stringAllocator() is unsupported for BM-backed HashTable");
}

void BmHashTable::groupProbe(HashLookup&) {
  BOLT_FAIL("groupProbe() is unsupported for BM-backed HashTable");
}

void BmHashTable::joinProbe(HashLookup& lookup) {
  bool forceRehash = false;
  BOLT_TEST_ADJUST(
      "bytedance::bolt::exec::BmHashTable::joinProbe", &forceRehash);
  const auto originalMode = hashMode_;
  if (forceRehash) {
    rehash();
  }
  incrementProbes(lookup.rows.size());
  if (hashMode_ != originalMode) {
    std::fill(lookup.hashes.begin(), lookup.hashes.end(), 0);
    if (hashMode_ == HashMode::kHash) {
      SelectivityVector rows(lookup.hits.size(), false);
      for (const auto row : lookup.rows) {
        rows.setValid(row, true);
      }
      rows.updateBounds();
      const bool useSimd = simdActive();
      for (int32_t i = 0; i < hashers_.size(); ++i) {
        bool handled = false;
        if (useSimd) {
          handled = hash_table_simd::tryHash(
              *lookup.hashers[i], rows, i > 0, lookup.hashes.data());
        }
        if (!handled) {
          lookup.hashers[i]->hash(rows, i > 0, lookup.hashes);
        }
      }
    }
  }
  if (hashMode_ == HashMode::kArray) {
    for (const auto row : lookup.rows) {
      const auto index = lookup.hashes[row];
      BOLT_DCHECK_LT(index, capacity_);
      lookup.hits[row] = table_[index];
    }
    return;
  }
  if (hashMode_ == HashMode::kNormalizedKey) {
    populateNormalizedKeys(lookup, sizeBits_);
  }
  if (simdHashLayoutActive()) {
    joinHashProbeSimd(lookup);
    return;
  }
  const int32_t firstKeyOffset = container_->numColumns() > 0
      ? static_cast<int32_t>(container_->layout().column(0).offset)
      : 0;
  constexpr int32_t kPrefetchBatch = 64;
  ProbeState states[kPrefetchBatch];
  const auto numRows = static_cast<int32_t>(lookup.rows.size());
  for (int32_t begin = 0; begin < numRows; begin += kPrefetchBatch) {
    const int32_t count = std::min(kPrefetchBatch, numRows - begin);
    for (int32_t k = 0; k < count; ++k) {
      const auto row = lookup.rows[begin + k];
      states[k].preProbe(*this, lookup.hashes[row], row);
    }
    for (int32_t k = 0; k < count; ++k) {
      states[k].firstProbe<ProbeState::Operation::kProbe>(
          *this, firstKeyOffset);
    }
    for (int32_t k = 0; k < count; ++k) {
      const auto row = lookup.rows[begin + k];
      lookup.hits[row] = states[k].fullProbe<ProbeState::Operation::kProbe>(
          *this,
          firstKeyOffset,
          [&](char* group, int32_t lookupRow) {
            return compareKeys(group, lookup, lookupRow);
          },
          [&](int32_t, uint64_t) { return nullptr; },
          numTombstones_,
          /*extraCheck=*/false);
    }
  }
}

void BmHashTable::directAddRows(
    HashLookup&,
    const RowVectorPtr&,
    SelectivityVector&,
    bool) {
  BOLT_FAIL("directAddRows() is unsupported for BM-backed HashTable");
}

int32_t BmHashTable::listJoinResultsNoDuplicates(
    JoinResultIterator& iter,
    bool includeMisses,
    folly::Range<vector_size_t*> inputRows,
    folly::Range<char**> hits,
    const FlatVector<bool>* flags) {
  const auto maxOut = static_cast<int32_t>(inputRows.size());
  const auto numProbeRows = static_cast<vector_size_t>(iter.rows->size());
  const auto* probeRows = iter.rows->data();
  auto* const* lookupHits = iter.hits->data();

  int32_t numOut = 0;
  if (!includeMisses) {
    while (iter.lastRowIndex < numProbeRows && numOut < maxOut) {
      const auto row = probeRows[iter.lastRowIndex++];
      char* hit = lookupHits[row];
      if (hit != nullptr) {
        inputRows[numOut] = row;
        hits[numOut] = hit;
        ++numOut;
      }
    }
    while (iter.lastRowIndex < numProbeRows &&
           lookupHits[probeRows[iter.lastRowIndex]] == nullptr) {
      ++iter.lastRowIndex;
    }
  } else {
    while (iter.lastRowIndex < numProbeRows && numOut < maxOut) {
      const auto row = probeRows[iter.lastRowIndex++];
      char* hit = lookupHits[row];
      if (hit == nullptr && flags != nullptr && flags->valueAtFast(row)) {
        continue;
      }
      inputRows[numOut] = row;
      hits[numOut] = hit;
      ++numOut;
    }
    if (flags != nullptr) {
      while (iter.lastRowIndex < numProbeRows) {
        const auto row = probeRows[iter.lastRowIndex];
        if (lookupHits[row] != nullptr || !flags->valueAtFast(row)) {
          break;
        }
        ++iter.lastRowIndex;
      }
    }
  }
  iter.nextHit = nullptr;
  return numOut;
}

int32_t BmHashTable::listJoinResultsInterleaved(
    JoinResultIterator& iter,
    bool includeMisses,
    folly::Range<vector_size_t*> inputRows,
    folly::Range<char**> hits,
    const FlatVector<bool>* flags) {
  const auto maxOut = static_cast<int32_t>(inputRows.size());
  const auto numProbeRows = static_cast<vector_size_t>(iter.rows->size());
  const auto* probeRows = iter.rows->data();
  auto* const* lookupHits = iter.hits->data();
  const uint32_t nextOffset = container_->layout().nextRowPointerOffset();

  const auto isExcludedMiss = [&](vector_size_t probeRow,
                                  const char* firstHit) -> bool {
    if (firstHit != nullptr) {
      return false;
    }
    if (!includeMisses) {
      return true;
    }
    return flags != nullptr && flags->valueAtFast(probeRow);
  };

  const bool canResume = walker_.active &&
      !(iter.lastRowIndex == 0 && iter.nextHit == nullptr) &&
      walker_.ownerIter == &iter && walker_.rows == iter.rows &&
      walker_.hits == iter.hits && walker_.includeMisses == includeMisses &&
      walker_.flags == flags &&
      walker_.expectedLastRowIndex == iter.lastRowIndex &&
      walker_.expectedNextHit == iter.nextHit;

  if (!canResume) {
    walker_.active = true;
    walker_.includeMisses = includeMisses;
    walker_.ownerIter = &iter;
    walker_.rows = iter.rows;
    walker_.hits = iter.hits;
    walker_.flags = flags;
    walker_.headSlot = 0;
    walker_.activeSlots = 0;
    walker_.nextAssignIndex = iter.lastRowIndex;
    if (iter.nextHit != nullptr) {
      auto& slot0 = walker_.slots[0];
      slot0.rowIndex = iter.lastRowIndex;
      slot0.probeRow = probeRows[iter.lastRowIndex];
      slot0.nextHit = iter.nextHit;
      slot0.bufferedCount = 0;
      slot0.drainPos = 0;
      slot0.chainDone = false;
      slot0.emitMiss = false;
      slot0.startedEmit = true;
      __builtin_prefetch(iter.nextHit + nextOffset, 0, 3);
      walker_.activeSlots = 1;
      walker_.nextAssignIndex = iter.lastRowIndex + 1;
    }
  }

  int32_t numOut = 0;
  while (numOut < maxOut) {
    while (walker_.activeSlots < InterleavedWalkerState::kNumSlots &&
           walker_.nextAssignIndex < numProbeRows) {
      const vector_size_t rowIdx = walker_.nextAssignIndex++;
      const vector_size_t probeRow = probeRows[rowIdx];
      char* const firstHit = lookupHits[probeRow];
      if (isExcludedMiss(probeRow, firstHit)) {
        continue;
      }
      const int32_t slotIdx = (walker_.headSlot + walker_.activeSlots) &
          InterleavedWalkerState::kSlotMask;
      auto& slot = walker_.slots[slotIdx];
      slot.rowIndex = rowIdx;
      slot.probeRow = probeRow;
      slot.bufferedCount = 0;
      slot.drainPos = 0;
      slot.startedEmit = false;
      if (firstHit == nullptr) {
        slot.nextHit = nullptr;
        slot.chainDone = true;
        slot.emitMiss = true;
      } else {
        slot.nextHit = firstHit;
        slot.chainDone = false;
        slot.emitMiss = false;
        __builtin_prefetch(firstHit + nextOffset, 0, 3);
      }
      ++walker_.activeSlots;
    }

    if (walker_.activeSlots == 0) {
      break;
    }

    auto& head = walker_.slots[walker_.headSlot];
    if (head.emitMiss) {
      inputRows[numOut] = head.probeRow;
      hits[numOut] = nullptr;
      ++numOut;
      walker_.headSlot =
          (walker_.headSlot + 1) & InterleavedWalkerState::kSlotMask;
      --walker_.activeSlots;
      continue;
    }

    if (head.drainPos == head.bufferedCount) {
      head.drainPos = 0;
      head.bufferedCount = 0;
    }
    uint32_t walkingMask = 0;
    for (int32_t i = 0; i < walker_.activeSlots; ++i) {
      const int32_t s =
          (walker_.headSlot + i) & InterleavedWalkerState::kSlotMask;
      if (!walker_.slots[s].chainDone &&
          walker_.slots[s].bufferedCount < InterleavedWalkerState::kBufferCap) {
        walkingMask |= (1u << s);
      }
    }
    const uint32_t headBit = (1u << walker_.headSlot);
    while ((walkingMask & headBit) != 0) {
      uint32_t mask = walkingMask;
      while (mask != 0) {
        const int32_t s = __builtin_ctz(mask);
        mask &= (mask - 1);
        auto& slot = walker_.slots[s];
        char* const cur = slot.nextHit;
        slot.buffer[slot.bufferedCount++] = cur;
        char* const next = detail::loadUnaligned<char*>(cur + nextOffset);
        slot.nextHit = next;
        if (next != nullptr) {
          __builtin_prefetch(next + nextOffset, 0, 3);
        } else {
          slot.chainDone = true;
          walkingMask &= ~(1u << s);
        }
        if (slot.bufferedCount >= InterleavedWalkerState::kBufferCap) {
          walkingMask &= ~(1u << s);
        }
      }
    }

    const int32_t avail = head.bufferedCount - head.drainPos;
    const int32_t take = std::min<int32_t>(avail, maxOut - numOut);
    const vector_size_t pRow = head.probeRow;
    for (int32_t j = 0; j < take; ++j) {
      inputRows[numOut + j] = pRow;
      hits[numOut + j] = head.buffer[head.drainPos + j];
    }
    numOut += take;
    head.drainPos += static_cast<uint8_t>(take);
    head.startedEmit = true;

    if (head.drainPos == head.bufferedCount && head.chainDone) {
      walker_.headSlot =
          (walker_.headSlot + 1) & InterleavedWalkerState::kSlotMask;
      --walker_.activeSlots;
    }
  }

  if (walker_.activeSlots > 0) {
    const auto& curHead = walker_.slots[walker_.headSlot];
    iter.lastRowIndex = curHead.rowIndex;
    if (!curHead.startedEmit) {
      iter.nextHit = nullptr;
    } else {
      iter.nextHit = (curHead.drainPos < curHead.bufferedCount)
          ? curHead.buffer[curHead.drainPos]
          : curHead.nextHit;
      BOLT_DCHECK_NOT_NULL(iter.nextHit);
    }
    walker_.expectedLastRowIndex = iter.lastRowIndex;
    walker_.expectedNextHit = iter.nextHit;
  } else {
    while (walker_.nextAssignIndex < numProbeRows) {
      const vector_size_t probeRow = probeRows[walker_.nextAssignIndex];
      if (!isExcludedMiss(probeRow, lookupHits[probeRow])) {
        break;
      }
      ++walker_.nextAssignIndex;
    }
    iter.lastRowIndex = walker_.nextAssignIndex;
    iter.nextHit = nullptr;
    walker_.active = false;
  }
  return numOut;
}

int32_t BmHashTable::listJoinResults(
    JoinResultIterator& iter,
    bool includeMisses,
    folly::Range<vector_size_t*> inputRows,
    folly::Range<char**> hits,
    const BaseVector* matchFlags) {
  BOLT_CHECK_LE(inputRows.size(), hits.size());
  if (inputRows.empty() || iter.atEnd()) {
    return 0;
  }
  const FlatVector<bool>* flags = nullptr;
  if (matchFlags != nullptr) {
    flags = matchFlags->as<FlatVector<bool>>();
  }
  if (!allowDuplicates_ || !hasDuplicates_.check()) {
    return listJoinResultsNoDuplicates(
        iter, includeMisses, inputRows, hits, flags);
  }
  return listJoinResultsInterleaved(
      iter, includeMisses, inputRows, hits, flags);
}

template <JoinRowListMode mode>
int32_t BmHashTable::listUniqueTableRows(
    JoinRowRangeIterator* iter,
    int32_t maxRows,
    char** rows) const {
  if (maxRows <= 0 || table_ == nullptr || capacity_ <= 0) {
    return 0;
  }
  int32_t count = 0;
  bool hasProbedFlag = false;
  uint32_t byteOffset = 0;
  uint8_t mask = 0;
  if constexpr (
      mode == JoinRowListMode::kProbed || mode == JoinRowListMode::kNotProbed) {
    BOLT_CHECK(
        container_->layout().hasProbedFlag(),
        "bm join row access requires probed flag");
    hasProbedFlag = true;
    byteOffset = container_->layout().probedFlagByteOffset();
    mask = container_->layout().probedFlagMask();
  }
  const uint64_t totalSlots = static_cast<uint64_t>(capacity_);
  while (*iter < totalSlots && count < maxRows) {
    const uint64_t slotIdx = (*iter)++;
    char* row = nullptr;
    if (hashMode_ == HashMode::kArray) {
      row = table_[slotIdx];
    } else if (simdHashLayoutActive()) {
      if (table_[slotIdx] != nullptr) {
        row = hash_table_simd::stripTag(table_[slotIdx]);
      }
    } else {
      const int64_t bOff =
          static_cast<int64_t>(slotIdx / 16) * Bucket::kBucketSize;
      const int32_t sIdx = static_cast<int32_t>(slotIdx & 15);
      const uint8_t tag = bucketAt(bOff)->tagAt(sIdx);
      if (tag != ProbeState::kEmptyTag && tag != ProbeState::kTombstoneTag) {
        row = bucketAt(bOff)->pointerAt(sIdx);
      }
    }
    if (row == nullptr) {
      continue;
    }
    const bool probed = hasProbedFlag && ((row[byteOffset] & mask) != 0);
    bool keep = false;
    if constexpr (mode == JoinRowListMode::kAll) {
      keep = true;
    } else if constexpr (mode == JoinRowListMode::kProbed) {
      keep = probed;
    } else if constexpr (mode == JoinRowListMode::kNotProbed) {
      keep = !probed;
    } else if constexpr (mode == JoinRowListMode::kNullKey) {
      keep = detail::rowHasNullKey(*container_, row);
    }
    if (keep) {
      rows[count++] = row;
    }
  }
  return count;
}

int32_t BmHashTable::listNotProbedRows(
    RowsIterator* iter,
    int32_t maxRows,
    uint64_t /*maxBytes*/,
    char** rows) {
  if (!allowDuplicates_) {
    return listUniqueTableRows<JoinRowListMode::kNotProbed>(
        &iter->joinRowRangeIterator_, maxRows, rows);
  }
  return access_.template listRows<JoinRowListMode::kNotProbed>(
      folly::Range<const bm::BmRowSpan*>(spans_.data(), spans_.size()),
      &iter->joinRowRangeIterator_,
      maxRows,
      rows);
}

int32_t BmHashTable::listProbedRows(
    RowsIterator* iter,
    int32_t maxRows,
    uint64_t /*maxBytes*/,
    char** rows) {
  if (!allowDuplicates_) {
    return listUniqueTableRows<JoinRowListMode::kProbed>(
        &iter->joinRowRangeIterator_, maxRows, rows);
  }
  return access_.template listRows<JoinRowListMode::kProbed>(
      folly::Range<const bm::BmRowSpan*>(spans_.data(), spans_.size()),
      &iter->joinRowRangeIterator_,
      maxRows,
      rows);
}

int32_t BmHashTable::listAllRows(
    RowsIterator* iter,
    int32_t maxRows,
    uint64_t /*maxBytes*/,
    char** rows) {
  if (!allowDuplicates_) {
    return listUniqueTableRows<JoinRowListMode::kAll>(
        &iter->joinRowRangeIterator_, maxRows, rows);
  }
  return access_.template listRows<JoinRowListMode::kAll>(
      folly::Range<const bm::BmRowSpan*>(spans_.data(), spans_.size()),
      &iter->joinRowRangeIterator_,
      maxRows,
      rows);
}

int32_t BmHashTable::listNullKeyRows(
    NullKeyRowsIterator* iter,
    int32_t maxRows,
    char** rows) {
  if (!allowDuplicates_) {
    return listUniqueTableRows<JoinRowListMode::kNullKey>(
        &iter->joinRowRangeIterator_, maxRows, rows);
  }
  return access_.template listRows<JoinRowListMode::kNullKey>(
      folly::Range<const bm::BmRowSpan*>(spans_.data(), spans_.size()),
      &iter->joinRowRangeIterator_,
      maxRows,
      rows);
}

void BmHashTable::prepareJoinTable(
    std::vector<std::unique_ptr<BaseHashTable>>,
    folly::Executor*,
    bool,
    int8_t) {
  BOLT_FAIL("prepareJoinTable() is unsupported for BM-backed HashTable");
}

void BmHashTable::joinTableMayHaveDuplicates() {
  BOLT_FAIL(
      "joinTableMayHaveDuplicates() is unsupported for BM-backed HashTable");
}

int64_t BmHashTable::allocatedBytes() const {
  return sizeof(char*) * capacity_;
}

void BmHashTable::extractJoinColumn(
    const char* const* rows,
    int32_t numRows,
    int32_t visibleColumn,
    const VectorPtr& result) const {
  access_.extractColumn(
      rows, numRows, visibleColumn, result, /*exactSize=*/false);
}

void BmHashTable::setJoinProbed(char** rows, int32_t numRows) {
  access_.setProbedFlag(rows, numRows);
}

void BmHashTable::extractJoinProbedFlags(
    const char* const* rows,
    int32_t numRows,
    bool setNullForNullKeysRow,
    bool setNullForNonProbedRow,
    const VectorPtr& result) const {
  access_.extractProbedFlags(
      rows, numRows, setNullForNullKeysRow, setNullForNonProbedRow, result);
}

void BmHashTable::extractColumn(
    folly::Range<char* const*> rows,
    int32_t columnIndex,
    const VectorPtr& result,
    bool /*hasNullRows*/) {
  access_.extractColumn(
      rows.data(),
      static_cast<int32_t>(rows.size()),
      columnIndex,
      result,
      /*exactSize=*/false);
}

void BmHashTable::setProbedFlag(char** rows, int32_t numRows) {
  setJoinProbed(rows, numRows);
}

void BmHashTable::extractProbedFlags(
    const char* const* rows,
    int32_t numRows,
    bool setNullForNullKeysRow,
    bool setNullForNonProbedRow,
    const VectorPtr& result) const {
  extractJoinProbedFlags(
      rows, numRows, setNullForNullKeysRow, setNullForNonProbedRow, result);
}

void BmHashTable::clear(bool /*freeTable*/) {
  BOLT_FAIL("clear() is unsupported for BM-backed HashTable");
}

uint64_t BmHashTable::capacity() const {
  return capacity_;
}

uint64_t BmHashTable::numDistinct() const {
  return numDistinct_;
}

float BmHashTable::getDistinctRatio() const {
  return numProbeInputs_ == 0 ? 0 : numDistinct_ * 1.0 / numProbeInputs_;
}

HashTableStats BmHashTable::stats() const {
  return HashTableStats{capacity_, 0, numDistinct_, numTombstones_};
}

uint64_t BmHashTable::hashTableSizeIncrease(int32_t numNewDistinct) const {
  if (numDistinct_ + numNewDistinct > rehashSize()) {
    return capacity_ * sizeof(char*);
  }
  return 0;
}

uint64_t BmHashTable::estimateHashTableSize(uint64_t numDistinct) const {
  return BmHashTable::estimateBmJoinTableDirectoryBytes(numDistinct);
}

bool BmHashTable::hasDuplicateKeys() const {
  return hasDuplicates_.check();
}

BmHashTable::HashMode BmHashTable::hashMode() const {
  return hashMode_;
}

void BmHashTable::decideHashMode(int32_t numNew, bool disableRangeArrayHash) {
  if (disableRangeArrayHash && numNew == 0 && disableRangeArrayHash_) {
    return;
  }
  disableRangeArrayHash_ |= disableRangeArrayHash;
  bool extraArrayReservation = false;
  auto releaseExtraReservation = folly::makeGuard([&]() {
    if (extraArrayReservation) {
      pool_->release();
    }
  });
  configureHashMode(requestedHashMode_, &extraArrayReservation);
  if (totalSpanRows_ > 0) {
    rebuildHashTable();
  }
}

void BmHashTable::erase(folly::Range<char**>) {
  BOLT_FAIL("erase() is unsupported for BM-backed HashTable");
}

void BmHashTable::setSimdEnabled(bool enabled) {
  BOLT_CHECK_NULL(
      table_, "Cannot change SIMD setting after BmHashTable allocation");
  simdEnabled_ = enabled;
}

bool BmHashTable::simdActive() const {
  return simdEnabled_ && process::hasAvx2();
}

void BmHashTable::allocateSimdTable(uint64_t size) {
  BOLT_CHECK(bits::isPowerOfTwo(size), "Size is not a power of two: {}", size);
  BOLT_CHECK_GE(size, hash_table_simd::kBucketSize);
  capacity_ = static_cast<int64_t>(size);
  const uint64_t byteSize = size * sizeof(char*);
  sizeMask_ = static_cast<int64_t>(size - 1);
  numBuckets_ = static_cast<int64_t>(size / hash_table_simd::kBucketSize);
  sizeBits_ = __builtin_popcountll(sizeMask_);
  bucketOffsetMask_ = 0;
  numTombstones_ = 0;
  simdLayout_ = true;
  const auto numPages = memory::AllocationTraits::numPages(byteSize);
  pool_->allocateContiguous(numPages, tableAllocation_);
  table_ = tableAllocation_.data<char*>();
  std::memset(table_, 0, byteSize);
}

void BmHashTable::configureBucketTable(HashMode mode, bool* reservedExtra) {
  hashMode_ = mode;
  if (!simdActive() || hashers_.empty()) {
    checkSize(totalSpanRows_);
    return;
  }
  const uint64_t baseEntries = newHashTableEntries(totalSpanRows_);
  if (totalSpanRows_ <= (baseEntries * 4) / 5) {
    allocateSimdTable(baseEntries);
    return;
  }
  if (baseEntries <= (std::numeric_limits<uint64_t>::max() / 2) &&
      canAffordArrayTable(baseEntries * 2, totalSpanRows_, reservedExtra)) {
    allocateSimdTable(baseEntries * 2);
    return;
  }
  // Tight memory budget in the (80%, 87.5%] load band: keep compact F14 7/8
  // layout so single-pass restore admission never regresses.
  checkSize(totalSpanRows_);
}

void BmHashTable::joinHashProbeSimd(HashLookup& lookup) {
  const int32_t numProbes = static_cast<int32_t>(lookup.rows.size());
  if (numProbes == 0) {
    return;
  }

  hash_table_simd::buildKeyColumns</*ignoreNullKeys=*/false>(
      lookup,
      lookup.simdKeyColumns,
      folly::Range<const RowColumn*>(
          simdRowColumns_.data(), simdRowColumns_.size()),
      /*stringsAreContiguous=*/true,
      /*hasStoredNullKeys=*/false,
      keyColumnHasNulls_);

  lookup.simdActiveRows.resize(numProbes);
  lookup.simdActiveSlots.resize(numProbes);
  lookup.simdCandidateRows.resize(numProbes);
  lookup.simdCandidateGroups.resize(numProbes);
  lookup.simdMatchMask.resize(numProbes);
  lookup.simdBothNullMask.resize(numProbes);
  lookup.simdCandidateSlots.resize(numProbes);

  const uint64_t mask = static_cast<uint64_t>(sizeMask_);
  const uint64_t* hashes = lookup.hashes.data();
  const vector_size_t* rows = lookup.rows.data();
  char** hits = lookup.hits.data();
  int32_t* activeRows = lookup.simdActiveRows.data();
  uint64_t* activeSlots = lookup.simdActiveSlots.data();
  auto* candidateRows = lookup.simdCandidateRows.data();
  auto* candidateGroups = lookup.simdCandidateGroups.data();
  uint64_t* candidateSlots = lookup.simdCandidateSlots.data();

  const hash_table_simd::ProbeFallbackCompare fallback{
      .context = &access_,
      .equals = [](const void* ctx,
                   const char* group,
                   const hash_table_simd::KeyColumn& col,
                   vector_size_t probeRow) -> bool {
        return static_cast<const BmJoinRowAccess*>(ctx)->equalsDecoded(
            group, col.columnIndex, *col.decoded, probeRow);
      },
  };

  int numActive = numProbes;
  for (int a = 0; a < numActive; ++a) {
    const int32_t row = rows[a];
    activeSlots[a] = hash_table_simd::bucketStart(hashes[row] & mask);
  }
  const int32_t* activeRowsInput = rows;

  while (numActive > 0) {
    const int numCandidates = hash_table_simd::
        walkAndSplitToCandidates</*kEmitInsert=*/false, /*kWriteHits=*/true>(
            numActive,
            mask,
            activeSlots,
            activeRowsInput,
            hashes,
            table_,
            hits,
            candidateRows,
            candidateGroups,
            candidateSlots,
            /*insertRows=*/nullptr,
            /*insertSlots=*/nullptr,
            /*numInsertsOut=*/nullptr);

    int numNextActive = 0;
    if (numCandidates > 0) {
      int32_t numColumnMismatches = 0;
      hash_table_simd::compareProbeColumns</*ignoreNullKeys=*/false>(
          lookup.simdKeyColumns,
          candidateRows,
          candidateGroups,
          candidateSlots,
          numCandidates,
          activeRows,
          activeSlots,
          numColumnMismatches,
          fallback,
          mask,
          lookup.simdMatchMask.data(),
          lookup.simdBothNullMask.data());
      numNextActive += numColumnMismatches;
    }

    numActive = numNextActive;
    activeRowsInput = activeRows;
  }
}

std::string BmHashTable::toString() {
  return fmt::format(
      "[BmHashTable hash mode: {} capacity: {} distinct count: {} tombstones count: {}]",
      modeString(hashMode_),
      capacity_,
      numDistinct_,
      numTombstones_);
}

std::vector<RowContainer*> BmHashTable::allRows() const {
  BOLT_FAIL("allRows() is unsupported for BM-backed HashTable");
}

std::vector<HybridContainer*> BmHashTable::allHybridContainers() const {
  BOLT_FAIL("allHybridContainers() is unsupported for BM-backed HashTable");
}

BmHashTable::TagVector BmHashTable::loadTags(int64_t bucketOffset) const {
  return BaseHashTable::loadTags(
      reinterpret_cast<uint8_t*>(table_), bucketOffset);
}

int64_t BmHashTable::bucketOffset(uint64_t hash) const {
  return hash & bucketOffsetMask_;
}

int64_t BmHashTable::nextBucketOffset(int64_t bucketOffset) const {
  BOLT_DCHECK_EQ(0, bucketOffset & (Bucket::kBucketSize - 1));
  BOLT_DCHECK_LT(bucketOffset, sizeMask_);
  return sizeMask_ & (bucketOffset + Bucket::kBucketSize);
}

int64_t BmHashTable::numBuckets() const {
  return numBuckets_;
}

char* BmHashTable::row(int64_t bucketOffset, int32_t slotIndex) const {
  return bucketAt(bucketOffset)->pointerAt(slotIndex);
}

void BmHashTable::setHashMode(HashMode mode, int32_t) {
  hashMode_ = mode;
}

int BmHashTable::sizeBits() const {
  return sizeBits_;
}

BmHashTable::Bucket* BmHashTable::bucketAt(int64_t offset) const {
  return reinterpret_cast<Bucket*>(reinterpret_cast<char*>(table_) + offset);
}

void BmHashTable::incrementProbes(int32_t n) {
  numProbeInputs_ += n;
}

void BmHashTable::checkSize(int32_t numNew) {
  if (capacity_ == 0) {
    allocateTables(newHashTableEntries(numNew));
    return;
  }
  if (numDistinct_ + numNew > rehashSize()) {
    rehash();
  }
}

uint64_t BmHashTable::newHashTableEntries(uint64_t numNew) const {
  auto entries = bmJoinTableCapacity(numNew);
  if (numNew <= rehashSize(entries)) {
    return entries;
  }
  return entries * 2;
}

uint64_t BmHashTable::rehashSize(uint64_t capacity) const {
  return capacity * 7 / 8;
}

uint64_t BmHashTable::rehashSize() const {
  return rehashSize(capacity_ - numTombstones_);
}

void BmHashTable::allocateTables(uint64_t size) {
  BOLT_CHECK(bits::isPowerOfTwo(size), "Size is not a power of two: {}", size);
  capacity_ = size;
  const uint64_t byteSize = capacity_ * sizeof(char*);
  BOLT_CHECK_EQ(byteSize % Bucket::kBucketSize, 0);
  numTombstones_ = 0;
  sizeMask_ = byteSize - 1;
  numBuckets_ = byteSize / Bucket::kBucketSize;
  sizeBits_ = __builtin_popcountll(sizeMask_);
  bucketOffsetMask_ = sizeMask_ & ~(Bucket::kBucketSize - 1);
  simdLayout_ = false;
  const auto numPages =
      memory::AllocationTraits::numPages(size * sizeof(char*));
  pool_->allocateContiguous(numPages, tableAllocation_);
  table_ = tableAllocation_.data<char*>();
  memset(table_, 0, capacity_ * sizeof(char*));
}

void BmHashTable::releaseTable() {
  if (!tableAllocation_.empty()) {
    pool_->freeContiguous(tableAllocation_);
    tableAllocation_.clear();
  }
  table_ = nullptr;
  capacity_ = 0;
  sizeMask_ = 0;
  bucketOffsetMask_ = 0;
  numBuckets_ = 0;
  sizeBits_ = 0;
  numTombstones_ = 0;
  simdLayout_ = false;
  walker_.active = false;
}

bool BmHashTable::compareKeys(
    const char* group,
    HashLookup& lookup,
    vector_size_t row) {
  for (int32_t i = 0; i < hashers_.size(); ++i) {
    if (!access_.equalsDecoded(
            group, i, lookup.hashers[i]->decodedVector(), row)) {
      return false;
    }
  }
  return true;
}

bool BmHashTable::compareKeys(const char* group, const char* inserted) {
  for (int32_t i = 0; i < hashers_.size(); ++i) {
    if (!access_.equalsStored(group, inserted, i)) {
      return false;
    }
  }
  return true;
}

void BmHashTable::storeRowPointer(uint64_t index, uint64_t hash, char* row) {
  if (allowDuplicates_) {
    access_.setNext(row, nullptr);
  }
  const int64_t offset = bucketOffset(index);
  auto* bucket = bucketAt(offset);
  const auto slotIndex = index & 15;
  bucket->setTag(slotIndex, hashTag(hash));
  bucket->setPointer(slotIndex, row);
}

void BmHashTable::pushNext(char* row, char* next) {
  hasDuplicates_.set();
  auto previousNext = access_.next(row);
  access_.setNext(row, next);
  access_.setNext(next, previousNext);
}

int32_t BmHashTable::reservePct() const {
  return 0;
}

uint64_t BmHashTable::safeMul(uint64_t a, uint64_t b) {
  constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
  if (a == kMax || b == kMax) {
    return kMax;
  }
  uint64_t result;
  if (__builtin_mul_overflow(a, b, &result)) {
    return kMax;
  }
  return result;
}

bool BmHashTable::supportsValueIds() const {
  for (const auto& hasher : hashers_) {
    if (!VectorHasher::typeKindSupportsValueIds(hasher->typeKind())) {
      return false;
    }
  }
  return true;
}

void BmHashTable::clearUseRange(std::vector<bool>& useRange) const {
  for (auto i = 0; i < hashers_.size(); ++i) {
    useRange[i] = hashers_[i]->typeKind() == TypeKind::BOOLEAN;
  }
}

void BmHashTable::enableRangeWhereCan(
    const std::vector<uint64_t>& rangeSizes,
    const std::vector<uint64_t>& distinctSizes,
    std::vector<bool>& useRange) const {
  std::vector<size_t> indices(rangeSizes.size());
  std::vector<uint64_t> rangeMultipliers(
      rangeSizes.size(), std::numeric_limits<uint64_t>::max());
  for (auto i = 0; i < rangeSizes.size(); ++i) {
    indices[i] = i;
    if (!useRange[i]) {
      rangeMultipliers[i] = rangeSizes[i] / distinctSizes[i];
    }
  }

  boost::sort::pdqsort(indices.begin(), indices.end(), [&](auto i, auto j) {
    return rangeMultipliers[i] < rangeMultipliers[j];
  });

  auto calculateNewMultiplier = [&]() {
    uint64_t multiplier = 1;
    for (auto i = 0; i < rangeSizes.size(); ++i) {
      multiplier =
          safeMul(multiplier, useRange[i] ? rangeSizes[i] : distinctSizes[i]);
    }
    return multiplier;
  };

  for (auto i = 0; i < rangeSizes.size(); ++i) {
    if (!useRange[indices[i]]) {
      useRange[indices[i]] = true;
      if (calculateNewMultiplier() == VectorHasher::kRangeTooLarge) {
        useRange[indices[i]] = false;
        return;
      }
    }
  }
}

void BmHashTable::seedHasherStatsFromRows() {
  char* batchPtrs[kBuildHashBatchSize];
  for (int32_t i = 0; i < hashers_.size(); ++i) {
    auto& hasher = hashers_[i];
    const auto& column = container_->layout().column(i);
    for (const auto& span : spans_) {
      uint32_t offset = 0;
      while (offset < span.count) {
        const uint32_t n = std::min<uint32_t>(
            static_cast<uint32_t>(kBuildHashBatchSize), span.count - offset);
        char* row = span.rowAt(offset);
        for (uint32_t r = 0; r < n; ++r) {
          batchPtrs[r] = row;
          row += span.stride;
        }
        hasher->analyze(
            batchPtrs,
            static_cast<int32_t>(n),
            column.offset,
            column.nullByte,
            column.nullMask);
        offset += n;
        if (!hasher->mayUseValueIds()) {
          return;
        }
      }
    }
  }
}

uint64_t BmHashTable::setHasherMode(
    const std::vector<bool>& useRange,
    const std::vector<uint64_t>& rangeSizes,
    const std::vector<uint64_t>& distinctSizes) {
  uint64_t multiplier = 1;
  for (int32_t i = 0; i < hashers_.size(); ++i) {
    multiplier = useRange.size() > i && useRange[i]
        ? hashers_[i]->enableValueRange(multiplier, reservePct())
        : hashers_[i]->enableValueIds(multiplier, reservePct());
    BOLT_CHECK_NE(multiplier, VectorHasher::kRangeTooLarge);
  }
  return multiplier;
}

void BmHashTable::allocateArrayTable(uint64_t size) {
  BOLT_CHECK_GT(size, 0);
  releaseTable();
  capacity_ = size;
  const auto numPages =
      memory::AllocationTraits::numPages(size * sizeof(char*));
  pool_->allocateContiguous(numPages, tableAllocation_);
  table_ = tableAllocation_.data<char*>();
  std::memset(table_, 0, size * sizeof(char*));
  sizeBits_ = 0;
  sizeMask_ = 0;
  bucketOffsetMask_ = 0;
  numBuckets_ = 0;
  numTombstones_ = 0;
}

bool BmHashTable::canAffordArrayTable(
    uint64_t arraySize,
    uint64_t numRows,
    bool* reservedExtra) const {
  if (arraySize == 0) {
    return false;
  }
  const auto rawArrayBytes = checkedMultiply<uint64_t>(
      arraySize, sizeof(char*), "BM array table bytes");
  const auto pageSize = uint64_t{memory::AllocationTraits::kPageSize};
  const auto arrayBytes = checkedMultiply<uint64_t>(
      checkedPlus<uint64_t>(
          rawArrayBytes, pageSize - 1, "BM array table page alignment") /
          pageSize,
      pageSize,
      "BM array table page-aligned bytes");
  const auto genericBytes = estimateBmJoinTableDirectoryBytes(numRows);
  if (arrayBytes <= genericBytes) {
    return true;
  }
  const auto tableAndScratchBytes = checkedPlus<uint64_t>(
      arrayBytes,
      buildHashScratchBytes(numRows),
      "BM array table admission bytes");
  const auto neededBytes = checkedPlus<uint64_t>(
      tableAndScratchBytes,
      protectedHeadroomBytes_,
      "BM array table protected headroom bytes");
  const auto avail = static_cast<uint64_t>(
      std::max<int64_t>(0, pool_->availableReservation()));
  if (avail >= neededBytes) {
    return true;
  }
  // Pass total neededBytes (not neededBytes - avail): maybeReserve rounds its
  // argument up to the 8 MiB growth quantum and reservationSizeLocked already
  // subtracts availableReservation().
  if (pool_->maybeReserve(neededBytes)) {
    if (reservedExtra != nullptr) {
      *reservedExtra = true;
    }
    return true;
  }
  return false;
}

void BmHashTable::configureHashMode(
    HashMode requestedMode,
    bool* reservedExtra) {
  releaseTable();
  if (totalSpanRows_ == 0) {
    hashMode_ = requestedMode;
    return;
  }

  if (requestedMode == HashMode::kHash || !supportsValueIds()) {
    configureBucketTable(HashMode::kHash, reservedExtra);
    return;
  }

  if (!hashersSeeded_) {
    seedHasherStatsFromRows();
    hashersSeeded_ = true;
  }

  std::vector<uint64_t> rangeSizes(hashers_.size());
  std::vector<uint64_t> distinctSizes(hashers_.size());
  std::vector<bool> preferredUseRange(hashers_.size());
  uint64_t bestWithReserve = 1;
  uint64_t distinctsWithReserve = 1;
  uint64_t rangesWithReserve = 1;
  for (int32_t i = 0; i < hashers_.size(); ++i) {
    hashers_[i]->cardinality(reservePct(), rangeSizes[i], distinctSizes[i]);
    distinctsWithReserve = safeMul(distinctsWithReserve, distinctSizes[i]);
    rangesWithReserve = safeMul(rangesWithReserve, rangeSizes[i]);
    const auto distinctTimes20 = safeMul(distinctSizes[i], 20);
    if (distinctSizes[i] == VectorHasher::kRangeTooLarge &&
        rangeSizes[i] != VectorHasher::kRangeTooLarge) {
      preferredUseRange[i] = true;
      bestWithReserve = safeMul(bestWithReserve, rangeSizes[i]);
    } else if (
        rangeSizes[i] != VectorHasher::kRangeTooLarge &&
        rangeSizes[i] <= distinctTimes20) {
      preferredUseRange[i] = true;
      bestWithReserve = safeMul(bestWithReserve, rangeSizes[i]);
    } else {
      bestWithReserve = safeMul(bestWithReserve, distinctSizes[i]);
    }
  }

  auto configureNormalized = [&]() -> bool {
    if (rangesWithReserve == VectorHasher::kRangeTooLarge &&
        hashers_.size() == 1 && distinctsWithReserve > 10'000) {
      return false;
    }
    if (distinctsWithReserve == VectorHasher::kRangeTooLarge &&
        rangesWithReserve == VectorHasher::kRangeTooLarge) {
      return false;
    }
    auto useRange = preferredUseRange;
    if (rangesWithReserve != VectorHasher::kRangeTooLarge) {
      std::fill(useRange.begin(), useRange.end(), true);
    } else if (bestWithReserve != VectorHasher::kRangeTooLarge) {
      enableRangeWhereCan(rangeSizes, distinctSizes, useRange);
    } else {
      clearUseRange(useRange);
    }
    setHasherMode(useRange, rangeSizes, distinctSizes);
    configureBucketTable(HashMode::kNormalizedKey, reservedExtra);
    return true;
  };

  if (requestedMode == HashMode::kArray && !disableRangeArrayHash_ &&
      rangesWithReserve < kArrayHashMaxSize &&
      canAffordArrayTable(rangesWithReserve, totalSpanRows_, reservedExtra)) {
    auto useRange = preferredUseRange;
    std::fill(useRange.begin(), useRange.end(), true);
    allocateArrayTable(setHasherMode(useRange, rangeSizes, distinctSizes));
    hashMode_ = HashMode::kArray;
    return;
  }

  if (requestedMode == HashMode::kArray &&
      (bestWithReserve < kArrayHashMaxSize ||
       (disableRangeArrayHash_ && bestWithReserve < numDistinct_ * 2)) &&
      canAffordArrayTable(bestWithReserve, totalSpanRows_, reservedExtra)) {
    allocateArrayTable(
        setHasherMode(preferredUseRange, rangeSizes, distinctSizes));
    hashMode_ = HashMode::kArray;
    return;
  }

  if (requestedMode == HashMode::kArray &&
      rangesWithReserve == VectorHasher::kRangeTooLarge &&
      !(hashers_.size() == 1 && distinctsWithReserve > 10'000) &&
      distinctsWithReserve < kArrayHashMaxSize) {
    auto useRange = preferredUseRange;
    clearUseRange(useRange);
    uint64_t targetSize = 1;
    for (size_t i = 0; i < hashers_.size(); ++i) {
      targetSize =
          safeMul(targetSize, useRange[i] ? rangeSizes[i] : distinctSizes[i]);
    }
    if (canAffordArrayTable(targetSize, totalSpanRows_, reservedExtra)) {
      allocateArrayTable(setHasherMode(useRange, rangeSizes, distinctSizes));
      hashMode_ = HashMode::kArray;
      return;
    }
  }

  if (requestedMode == HashMode::kNormalizedKey && configureNormalized()) {
    return;
  }
  if (requestedMode == HashMode::kArray && configureNormalized()) {
    return;
  }

  configureBucketTable(HashMode::kHash, reservedExtra);
}

bool BmHashTable::computeHashes(
    folly::Range<char* const*> rows,
    raw_vector<uint64_t>& hashes) {
  if (rows.empty()) {
    return true;
  }
  hashes.resize(rows.size());
  std::fill(hashes.begin(), hashes.end(), 0);

  if (hashMode_ == HashMode::kHash) {
    if (container_->layout().hasCachedHash()) {
      const auto cachedHashOffset = container_->layout().cachedHashOffset();
      for (auto i = 0; i < rows.size(); ++i) {
        uint64_t cachedHash = 0;
        std::memcpy(
            &cachedHash, rows[i] + cachedHashOffset, sizeof(cachedHash));
        hashes[i] = cachedHash;
      }
    } else {
      const bool useSimd = simdActive();
      for (int32_t key = 0; key < hashers_.size(); ++key) {
        bool handled = false;
        if (useSimd) {
          const auto& col = container_->layout().column(key);
          handled = hash_table_simd::tryRehash(
              hashers_[key]->typeKind(),
              const_cast<char**>(rows.data()),
              static_cast<int32_t>(col.offset),
              static_cast<int32_t>(rows.size()),
              key > 0,
              static_cast<int32_t>(col.nullByte),
              col.nullable ? col.nullMask : uint8_t{0},
              hashes.data());
        }
        if (!handled) {
          access_.hashRows(
              folly::Range<char**>(
                  const_cast<char**>(rows.data()), rows.size()),
              key,
              key > 0,
              hashes.data());
        }
      }
    }
  } else {
    for (int32_t key = 0; key < hashers_.size(); ++key) {
      const auto& column = container_->layout().column(key);
      bool forceFailure = false;
      BOLT_TEST_ADJUST(
          "bytedance::bolt::exec::BmHashTable::computeValueIdsForRows",
          &forceFailure);
      if (forceFailure) {
        return false;
      }
      // BM heap blocks store string payloads contiguously without
      // HashStringAllocator headers. Passing stringsAreContiguous=true avoids
      // reading view.data() - 4 on non-inline strings.
      if (!hashers_[key]->computeValueIdsForRows(
              const_cast<char**>(rows.data()),
              rows.size(),
              column.offset,
              column.nullByte,
              column.nullMask,
              hashes,
              /*stringsAreContiguous=*/true)) {
        return false;
      }
    }
    if (hashMode_ == HashMode::kNormalizedKey) {
      for (auto i = 0; i < rows.size(); ++i) {
        hashes[i] = mixNormalizedKey(hashes[i], sizeBits_);
      }
    }
  }

  return true;
}

bool BmHashTable::arrayPushRow(char* row, uint64_t index) {
  auto existing = table_[index];
  if (allowDuplicates_) {
    access_.setNext(row, existing);
    if (existing != nullptr) {
      hasDuplicates_.set();
    }
  } else if (existing != nullptr) {
    return false;
  }
  table_[index] = row;
  return existing == nullptr;
}

void BmHashTable::rebuildHashTable() {
  if (totalSpanRows_ == 0) {
    numDistinct_ = 0;
    return;
  }

  raw_vector<uint64_t> hashes(pool_);
  hashes.reserve(std::min<uint64_t>(totalSpanRows_, kBuildHashBatchSize));
  char* batchPtrs[kBuildHashBatchSize];
  bool extraRebuildReservation = false;
  auto releaseExtraRebuildReservation = folly::makeGuard([&]() {
    if (extraRebuildReservation) {
      pool_->release();
    }
  });

  for (;;) {
    int64_t numInserted = 0;
    bool restarted = false;

    const int32_t firstKeyOffset = container_->numColumns() > 0
        ? static_cast<int32_t>(container_->layout().column(0).offset)
        : 0;
    constexpr int32_t kPrefetchBatch = 64;
    ProbeState states[kPrefetchBatch];

    // Hoist SIMD build column descriptors and scratch buffers outside the
    // 1024-row batch loop so zero heap allocations happen per batch.
    std::vector<hash_table_simd::KeyColumn> simdBuildCols;
    if (simdHashLayoutActive()) {
      simdBuildCols.reserve(hashers_.size());
      for (int32_t keyIdx = 0; keyIdx < static_cast<int32_t>(hashers_.size());
           ++keyIdx) {
        const auto rowCol = keyColumnHasNulls_[keyIdx]
            ? simdRowColumns_[keyIdx]
            : RowColumn(
                  simdRowColumns_[keyIdx].offset(), RowColumn::kNotNullOffset);
        simdBuildCols.push_back(hash_table_simd::KeyColumn{
            nullptr,
            nullptr,
            rowCol,
            hashers_[keyIdx]->typeKind(),
            keyIdx,
            /*hasNulls=*/false,
            /*isIdentityMapping=*/false,
            nullptr,
            /*useRowCompare=*/false,
            /*stringsAreContiguous=*/true});
      }
    }
    const hash_table_simd::BuildFallbackCompare buildFallback{
        .context = &access_,
        .equals = [](const void* ctx,
                     const char* existingGroup,
                     const char* newGroup,
                     int32_t columnIndex) -> bool {
          return static_cast<const BmJoinRowAccess*>(ctx)->equalsStored(
              existingGroup, newGroup, columnIndex);
        },
    };
    int32_t simdActiveRows[kBuildHashBatchSize];
    uint64_t simdStartSlots[kBuildHashBatchSize];
    uint64_t simdActiveSlots[kBuildHashBatchSize];
    int32_t simdInsertRows[kBuildHashBatchSize];
    uint64_t simdInsertSlots[kBuildHashBatchSize];
    vector_size_t simdCandidateRows[kBuildHashBatchSize];
    char* simdCandidateGroups[kBuildHashBatchSize];
    uint64_t simdCandidateSlots[kBuildHashBatchSize];
    uint8_t simdMatchMask[kBuildHashBatchSize];
    uint8_t simdBothNullMask[kBuildHashBatchSize];
    char* simdNewGroupPointers[kBuildHashBatchSize];

    size_t spanIdx = 0;
    uint32_t inSpanIdx = 0;
    while (spanIdx < spans_.size()) {
      size_t batchSize = 0;
      while (batchSize < kBuildHashBatchSize && spanIdx < spans_.size()) {
        const auto& span = spans_[spanIdx];
        const uint32_t take = std::min<uint32_t>(
            static_cast<uint32_t>(kBuildHashBatchSize - batchSize),
            span.count - inSpanIdx);
        char* row = span.rowAt(inSpanIdx);
        for (uint32_t r = 0; r < take; ++r) {
          batchPtrs[batchSize++] = row;
          row += span.stride;
        }
        inSpanIdx += take;
        if (inSpanIdx >= span.count) {
          ++spanIdx;
          inSpanIdx = 0;
        }
      }
      if (batchSize == 0) {
        break;
      }

      const folly::Range<char* const*> batchRows(batchPtrs, batchSize);
      if (!computeHashes(batchRows, hashes)) {
        BOLT_CHECK_NE(hashMode_, HashMode::kHash);
        releaseTable();
        configureBucketTable(HashMode::kHash, &extraRebuildReservation);
        restarted = true;
        break;
      }

      if (hashMode_ == HashMode::kArray) {
        for (size_t i = 0; i < batchSize; ++i) {
          char* const row = batchRows[i];
          if (arrayPushRow(row, hashes[i])) {
            ++numInserted;
          }
        }
        continue;
      }

      const auto numBatchRows = static_cast<int32_t>(batchSize);
      if (simdHashLayoutActive()) {
        for (size_t keyIdx = 0; keyIdx < hashers_.size(); ++keyIdx) {
          if (keyColumnHasNulls_[keyIdx]) {
            continue;
          }
          const auto& col = container_->layout().column(keyIdx);
          if (!col.nullable) {
            continue;
          }
          uint8_t anyNull = 0;
          for (int32_t r = 0; r < numBatchRows; ++r) {
            anyNull |=
                static_cast<uint8_t>(batchPtrs[r][col.nullByte] & col.nullMask);
          }
          if (anyNull != 0) {
            keyColumnHasNulls_[keyIdx] = true;
            std::construct_at(
                &simdBuildCols[keyIdx].rowColumn, simdRowColumns_[keyIdx]);
          }
        }

        const uint64_t mask = static_cast<uint64_t>(sizeMask_);
        int numActive = numBatchRows;
        for (int a = 0; a < numActive; ++a) {
          simdActiveRows[a] = a;
          const uint64_t slot = hash_table_simd::bucketStart(hashes[a] & mask);
          simdStartSlots[a] = slot;
          simdActiveSlots[a] = slot;
        }

        while (numActive > 0) {
          int numCandidates = 0;
          int numInserts = 0;
          constexpr int kPrefetchDist = hash_table_simd::kProbePrefetchDistance;
          for (int i = 0; i < kPrefetchDist && i < numActive; ++i) {
            __builtin_prefetch(
                &table_[hash_table_simd::bucketStart(simdActiveSlots[i])]);
          }
          for (int a = 0; a < numActive; ++a) {
            if (a + kPrefetchDist < numActive) {
              __builtin_prefetch(&table_[hash_table_simd::bucketStart(
                  simdActiveSlots[a + kPrefetchDist])]);
            }
            const int32_t rowIndex = simdActiveRows[a];
            const uint64_t tag = hash_table_simd::tagFromHash(hashes[rowIndex]);
            char* taggedPointer;
            uint64_t slot;
            hash_table_simd::scanBucketChain(
                simdActiveSlots[a], mask, tag, table_, taggedPointer, slot);
            char* group = hash_table_simd::stripTag(taggedPointer);
            const int nonEmpty = (taggedPointer != nullptr);
            simdCandidateRows[numCandidates] = rowIndex;
            simdCandidateGroups[numCandidates] = group;
            simdCandidateSlots[numCandidates] = slot;
            numCandidates += nonEmpty;
            simdInsertRows[numInserts] = rowIndex;
            simdInsertSlots[numInserts] = slot;
            numInserts += (1 - nonEmpty);
          }

          int numNextActive = 0;
          for (int k = 0; k < numInserts; ++k) {
            const int32_t rowIndex = simdInsertRows[k];
            const uint64_t slot = simdInsertSlots[k];
            if (FOLLY_UNLIKELY(table_[slot] != nullptr)) {
              simdActiveSlots[numNextActive] = slot;
              simdActiveRows[numNextActive++] = rowIndex;
              continue;
            }
            char* const newRow = batchPtrs[rowIndex];
            if (allowDuplicates_) {
              access_.setNext(newRow, nullptr);
            }
            table_[slot] = hash_table_simd::applyTag(newRow, hashes[rowIndex]);
            ++numInserted;
          }

          if (numCandidates > 0) {
            int32_t numColumnMismatches = 0;
            const int32_t numMatches =
                hash_table_simd::compareBuildColumns</*ignoreNullKeys=*/false>(
                    simdBuildCols,
                    batchPtrs,
                    simdCandidateRows,
                    simdCandidateGroups,
                    simdCandidateSlots,
                    numCandidates,
                    simdActiveRows + numNextActive,
                    simdActiveSlots + numNextActive,
                    numColumnMismatches,
                    buildFallback,
                    simdMatchMask,
                    simdBothNullMask,
                    simdNewGroupPointers);

            if (allowDuplicates_) {
              for (int k = 0; k < numMatches; ++k) {
                pushNext(
                    simdCandidateGroups[k], batchPtrs[simdCandidateRows[k]]);
              }
            }

            const int32_t mismatchStart = numNextActive;
            for (int m = 0; m < numColumnMismatches; ++m) {
              const int32_t rowIndex = simdActiveRows[mismatchStart + m];
              const uint64_t nextSlot =
                  (simdActiveSlots[mismatchStart + m] + 1) & mask;
              BOLT_CHECK_NE(
                  nextSlot,
                  simdStartSlots[rowIndex],
                  "BM SIMD hash build: table full, no free slot for row");
              simdActiveSlots[numNextActive] = nextSlot;
              simdActiveRows[numNextActive++] = rowIndex;
            }
          }

          numActive = numNextActive;
        }
        continue;
      }
      for (int32_t begin = 0; begin < numBatchRows; begin += kPrefetchBatch) {
        const int32_t count = std::min(kPrefetchBatch, numBatchRows - begin);
        for (int32_t k = 0; k < count; ++k) {
          const int32_t i = begin + k;
          states[k].preProbe(*this, hashes[i], i);
        }
        for (int32_t k = 0; k < count; ++k) {
          states[k].firstProbe<ProbeState::Operation::kInsert>(
              *this, firstKeyOffset);
        }
        for (int32_t k = 0; k < count; ++k) {
          const int32_t i = begin + k;
          char* const row = batchRows[i];
          bool insertedIntoTable = false;
          states[k].fullProbe<ProbeState::Operation::kInsert>(
              *this,
              firstKeyOffset,
              [&](char* group, int32_t) {
                if (compareKeys(group, row)) {
                  if (allowDuplicates_) {
                    pushNext(group, row);
                  }
                  return true;
                }
                return false;
              },
              [&](int32_t, uint64_t index) {
                storeRowPointer(index, hashes[i], row);
                insertedIntoTable = true;
                return nullptr;
              },
              numTombstones_,
              /*extraCheck=*/true);
          if (insertedIntoTable) {
            ++numInserted;
          }
        }
      }
    }

    if (restarted) {
      continue;
    }
    numDistinct_ = numInserted;
    return;
  }
}

void BmHashTable::buildHashTable() {
  rebuildHashTable();
}

void BmHashTable::rehash() {
  const auto oldCapacity = capacity_;
  const bool wasSimd = simdHashLayoutActive();
  releaseTable();
  if (hashMode_ == HashMode::kArray) {
    allocateArrayTable(oldCapacity);
  } else if (wasSimd) {
    const auto newCapacity = std::max<uint64_t>(
        oldCapacity * 2, newHashTableEntries(totalSpanRows_) * 2);
    allocateSimdTable(newCapacity);
  } else {
    const auto newCapacity = newHashTableEntries(totalSpanRows_) * 2;
    allocateTables(newCapacity);
  }
  rebuildHashTable();
}

BmHashTable::~BmHashTable() {
  BOLT_TEST_ADJUST("bytedance::bolt::exec::BmHashTable::destroy", this);
}

template <bool ignoreNullKeys>
std::unique_ptr<BaseHashTable> createHashTableForJoinRows(
    std::vector<std::unique_ptr<VectorHasher>>&& hashers,
    const std::vector<TypePtr>& dependentTypes,
    bool allowDuplicates,
    bool hasProbedFlag,
    BaseHashTable::HashMode mode,
    uint32_t minTableSizeForParallelJoinBuild,
    memory::MemoryPool* pool,
    BmJoinBuildRows bmRows,
    bool hashersAlreadyAnalyzed,
    bool enableSimd,
    uint64_t protectedHeadroomBytes) {
  static_cast<void>(dependentTypes);
  BOLT_CHECK_NOT_NULL(
      bmRows.container,
      "BM-backed HashTable requires typed BmRowContainer ownership");
  return std::make_unique<BmHashTable>(
      std::move(hashers),
      ignoreNullKeys,
      allowDuplicates,
      hasProbedFlag,
      mode,
      minTableSizeForParallelJoinBuild,
      pool,
      std::move(bmRows),
      hashersAlreadyAnalyzed,
      enableSimd,
      protectedHeadroomBytes);
}

template std::unique_ptr<BaseHashTable> createHashTableForJoinRows<true>(
    std::vector<std::unique_ptr<VectorHasher>>&& hashers,
    const std::vector<TypePtr>& dependentTypes,
    bool allowDuplicates,
    bool hasProbedFlag,
    BaseHashTable::HashMode mode,
    uint32_t minTableSizeForParallelJoinBuild,
    memory::MemoryPool* pool,
    BmJoinBuildRows bmRows,
    bool hashersAlreadyAnalyzed,
    bool enableSimd,
    uint64_t protectedHeadroomBytes);

template std::unique_ptr<BaseHashTable> createHashTableForJoinRows<false>(
    std::vector<std::unique_ptr<VectorHasher>>&& hashers,
    const std::vector<TypePtr>& dependentTypes,
    bool allowDuplicates,
    bool hasProbedFlag,
    BaseHashTable::HashMode mode,
    uint32_t minTableSizeForParallelJoinBuild,
    memory::MemoryPool* pool,
    BmJoinBuildRows bmRows,
    bool hashersAlreadyAnalyzed,
    bool enableSimd,
    uint64_t protectedHeadroomBytes);

} // namespace bytedance::bolt::exec::bm
