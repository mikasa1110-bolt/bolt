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

#pragma once

#include "bolt/exec/HashTable.h"
#include "bolt/exec/bm/BmJoinRowAccess.h"

namespace bytedance::bolt::exec::bm {

struct BmJoinBuildRows {
  std::shared_ptr<bm::BmRowContainer> container;
  std::vector<bm::BmRowSpan> spans;
};

class BmHashTable final : public BaseHashTable {
 public:
  static constexpr uint64_t kBuildHashBatchSize = 1024;

  /// Returns the page-aligned directory bytes needed by a BM generic join
  /// hash table for at most 'numRows' distinct build rows. Throws if the
  /// capacity, slot bytes, or page alignment cannot be represented.
  static uint64_t estimateBmJoinTableDirectoryBytes(uint64_t numRows);

  struct JoinTableAdmissionEstimate {
    uint64_t genericDirectoryBytes{0};
    uint64_t arrayDirectoryBytes{0};
    uint64_t directoryBytes{0};
    uint64_t outputHeadroomBytes{0};
    uint64_t rowPointerBytes{0};
    uint64_t buildHashScratchBytes{0};
    uint64_t reservationBytes{0};
  };

  /// Bounds the directory before hash mode selection and adds output headroom
  /// and build-time hash scratch bytes (rowPointerBytes is always 0 with
  /// BmRowSpan). All arithmetic is checked and the final reservation is page
  /// aligned.
  static JoinTableAdmissionEstimate estimateBmJoinTableAdmission(
      uint64_t numRows,
      uint64_t outputBatchBytes,
      uint64_t outputReservationMultiple,
      HashMode requestedMode = HashMode::kArray);

  ~BmHashTable() override;

  /// Indexes all supplied rows, including retained null keys. Build/probe null
  /// filtering is caller-owned. ignoreNullKeys is kept for call-site
  /// compatibility and does not override the stored rows' physical null bits.
  BmHashTable(
      std::vector<std::unique_ptr<VectorHasher>>&& hashers,
      bool ignoreNullKeys,
      bool allowDuplicates,
      bool hasProbedFlag,
      HashMode mode,
      uint32_t minTableSizeForParallelJoinBuild,
      memory::MemoryPool* pool,
      BmJoinBuildRows bmRows,
      bool hashersAlreadyAnalyzed = false,
      bool enableSimd = true,
      uint64_t protectedHeadroomBytes = 0);

  HashStringAllocator* stringAllocator() override;

  void groupProbe(HashLookup&) override;

  void joinProbe(HashLookup& lookup) override;

  void directAddRows(HashLookup&, const RowVectorPtr&, SelectivityVector&, bool)
      override;

  int32_t listJoinResults(
      JoinResultIterator& iter,
      bool includeMisses,
      folly::Range<vector_size_t*> inputRows,
      folly::Range<char**> hits,
      const BaseVector* matchFlags = nullptr) override;

  int32_t listNotProbedRows(
      RowsIterator* iter,
      int32_t maxRows,
      uint64_t /*maxBytes*/,
      char** rows) override;

  int32_t listProbedRows(
      RowsIterator* iter,
      int32_t maxRows,
      uint64_t /*maxBytes*/,
      char** rows) override;

  int32_t listAllRows(
      RowsIterator* iter,
      int32_t maxRows,
      uint64_t /*maxBytes*/,
      char** rows) override;

  int32_t listNullKeyRows(
      NullKeyRowsIterator* iter,
      int32_t maxRows,
      char** rows) override;

  void prepareJoinTable(
      std::vector<std::unique_ptr<BaseHashTable>>,
      folly::Executor* = nullptr,
      bool = false,
      int8_t = kNoSpillInputStartPartitionBit) override;

  void joinTableMayHaveDuplicates() override;

  int64_t allocatedBytes() const override;

  void extractJoinColumn(
      const char* const* rows,
      int32_t numRows,
      int32_t visibleColumn,
      const VectorPtr& result) const;

  void setJoinProbed(char** rows, int32_t numRows);

  void extractJoinProbedFlags(
      const char* const* rows,
      int32_t numRows,
      bool setNullForNullKeysRow,
      bool setNullForNonProbedRow,
      const VectorPtr& result) const;

  void extractColumn(
      folly::Range<char* const*> rows,
      int32_t columnIndex,
      const VectorPtr& result,
      bool hasNullRows = false) override;

  void setProbedFlag(char** rows, int32_t numRows) override;

  void extractProbedFlags(
      const char* const* rows,
      int32_t numRows,
      bool setNullForNullKeysRow,
      bool setNullForNonProbedRow,
      const VectorPtr& result) const override;

  void clear(bool freeTable = false) override;

  uint64_t capacity() const override;

  uint64_t numDistinct() const override;

  uint64_t numRows() const {
    return allowDuplicates_ ? totalSpanRows_
                            : static_cast<uint64_t>(numDistinct_);
  }

  float getDistinctRatio() const override;

  HashTableStats stats() const override;

  uint64_t hashTableSizeIncrease(int32_t numNewDistinct) const override;

  uint64_t estimateHashTableSize(uint64_t numDistinct) const override;

  bool hasDuplicateKeys() const override;

  HashMode hashMode() const override;

  void decideHashMode(int32_t numNew, bool disableRangeArrayHash = false)
      override;

  void erase(folly::Range<char**>) override;

  void setSimdEnabled(bool enabled) override;

  bool simdActive() const override;

  bool testingSimdHashLayoutActive() const {
    return simdHashLayoutActive();
  }

  std::string toString() override;

  std::vector<RowContainer*> allRows() const override;

  std::vector<HybridContainer*> allHybridContainers() const override;

  TagVector loadTags(int64_t bucketOffset) const;

  int64_t bucketOffset(uint64_t hash) const;

  int64_t nextBucketOffset(int64_t bucketOffset) const;

  int64_t numBuckets() const;

  char* row(int64_t bucketOffset, int32_t slotIndex) const;

 protected:
  void setHashMode(HashMode mode, int32_t) override;

  int sizeBits() const override;

 private:
  // Bucket and ProbeState definitions stay private to BmHashTable.cpp so future
  // SIMD specializations remain cleanly isolated.
  class ProbeState;
  class Bucket;

  Bucket* bucketAt(int64_t offset) const;

  void incrementProbes(int32_t n = 1);

  void checkSize(int32_t numNew);

  uint64_t newHashTableEntries(uint64_t numNew) const;

  uint64_t rehashSize(uint64_t capacity) const;

  uint64_t rehashSize() const;

  bool simdHashLayoutActive() const {
    return simdLayout_ && hashMode_ != HashMode::kArray;
  }

  void allocateTables(uint64_t size);

  void allocateSimdTable(uint64_t size);

  void configureBucketTable(HashMode mode, bool* reservedExtra);

  void joinHashProbeSimd(HashLookup& lookup);

  void releaseTable();

  bool compareKeys(const char* group, HashLookup& lookup, vector_size_t row);

  bool compareKeys(const char* group, const char* inserted);

  void storeRowPointer(uint64_t index, uint64_t hash, char* row);

  void pushNext(char* row, char* next);

  template <JoinRowListMode mode>
  int32_t listUniqueTableRows(
      JoinRowRangeIterator* iter,
      int32_t maxRows,
      char** rows) const;

  int32_t listJoinResultsNoDuplicates(
      JoinResultIterator& iter,
      bool includeMisses,
      folly::Range<vector_size_t*> inputRows,
      folly::Range<char**> hits,
      const FlatVector<bool>* flags);

  int32_t listJoinResultsInterleaved(
      JoinResultIterator& iter,
      bool includeMisses,
      folly::Range<vector_size_t*> inputRows,
      folly::Range<char**> hits,
      const FlatVector<bool>* flags);

  int32_t reservePct() const;

  static uint64_t safeMul(uint64_t a, uint64_t b);

  bool supportsValueIds() const;

  void clearUseRange(std::vector<bool>& useRange) const;

  void enableRangeWhereCan(
      const std::vector<uint64_t>& rangeSizes,
      const std::vector<uint64_t>& distinctSizes,
      std::vector<bool>& useRange) const;

  void seedHasherStatsFromRows();

  uint64_t setHasherMode(
      const std::vector<bool>& useRange,
      const std::vector<uint64_t>& rangeSizes,
      const std::vector<uint64_t>& distinctSizes);

  void allocateArrayTable(uint64_t size);

  bool canAffordArrayTable(
      uint64_t arraySize,
      uint64_t numRows,
      bool* reservedExtra) const;

  void configureHashMode(HashMode requestedMode, bool* reservedExtra = nullptr);

  bool computeHashes(
      folly::Range<char* const*> rows,
      raw_vector<uint64_t>& hashes);

  bool arrayPushRow(char* row, uint64_t index);

  void rebuildHashTable();

  void buildHashTable();

  void rehash();

  struct InterleavedWalkerState {
    static constexpr int32_t kNumSlots = 8;
    static constexpr int32_t kSlotMask = kNumSlots - 1;
    static constexpr int32_t kBufferCap = 8;

    struct Slot {
      vector_size_t rowIndex{0};
      vector_size_t probeRow{0};
      char* nextHit{nullptr};
      uint8_t bufferedCount{0};
      uint8_t drainPos{0};
      bool chainDone{false};
      bool emitMiss{false};
      bool startedEmit{false};
      char* buffer[kBufferCap]{};
    };

    bool active{false};
    bool includeMisses{false};
    const JoinResultIterator* ownerIter{nullptr};
    const raw_vector<vector_size_t>* rows{nullptr};
    const raw_vector<char*>* hits{nullptr};
    const FlatVector<bool>* flags{nullptr};
    vector_size_t expectedLastRowIndex{0};
    char* expectedNextHit{nullptr};

    vector_size_t nextAssignIndex{0};
    int32_t headSlot{0};
    int32_t activeSlots{0};
    Slot slots[kNumSlots]{};
  };

  std::shared_ptr<bm::BmRowContainer> container_;
  BmJoinRowAccess access_;
  std::vector<bm::BmRowSpan> spans_;
  uint64_t totalSpanRows_{0};
  // Single-driver only: concurrent probes would require per-iterator state.
  InterleavedWalkerState walker_;
  const bool allowDuplicates_{false};
  const bool hasProbedFlag_{false};
  const HashMode requestedHashMode_;
  HashMode hashMode_;
  bool hashersSeeded_{false};
  bool disableRangeArrayHash_{false};
  bool simdEnabled_{true};
  bool simdLayout_{false};
  std::vector<RowColumn> simdRowColumns_;
  std::vector<bool> keyColumnHasNulls_;
  const uint32_t minTableSizeForParallelJoinBuild_;
  const uint64_t protectedHeadroomBytes_{0};
  memory::MemoryPool* pool_{nullptr};

  char** table_{nullptr};
  memory::ContiguousAllocation tableAllocation_;
  int8_t sizeBits_{0};
  int64_t capacity_{0};
  int64_t sizeMask_{0};
  int64_t bucketOffsetMask_{0};
  int64_t numBuckets_{0};
  int64_t numDistinct_{0};
  int64_t numProbeInputs_{0};
  int64_t numTombstones_{0};
  OneWayStatusFlag hasDuplicates_;
};

template <bool ignoreNullKeys>
std::unique_ptr<BaseHashTable> createHashTableForJoinRows(
    std::vector<std::unique_ptr<VectorHasher>>&& hashers,
    const std::vector<TypePtr>& dependentTypes,
    bool allowDuplicates,
    bool hasProbedFlag,
    BaseHashTable::HashMode mode = BaseHashTable::HashMode::kArray,
    uint32_t minTableSizeForParallelJoinBuild = 0,
    memory::MemoryPool* pool = nullptr,
    BmJoinBuildRows bmRows = {},
    bool hashersAlreadyAnalyzed = false,
    bool enableSimd = true,
    uint64_t protectedHeadroomBytes = 0);

extern template std::unique_ptr<BaseHashTable> createHashTableForJoinRows<true>(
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

extern template std::unique_ptr<BaseHashTable>
createHashTableForJoinRows<false>(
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
