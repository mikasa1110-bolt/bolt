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

#include "bolt/exec/bm/detail/BmKeyDedup.h"

#include <algorithm>
#include <cstring>

#include "bolt/common/base/BitUtil.h"
#include "bolt/common/base/Exceptions.h"
#include "bolt/common/testutil/TestValue.h"
#include "bolt/exec/VectorHasher.h"
#include "bolt/vector/BaseVector.h"

namespace bytedance::bolt::exec::bm::detail {

BmKeyDedup::BmKeyDedup(
    const std::vector<TypePtr>& keyTypes,
    memory::MemoryPool* pool,
    bool simdHashTableEnabled)
    : pool_(pool) {
  BOLT_CHECK_NOT_NULL(pool_);
  BOLT_CHECK(!keyTypes.empty());

  std::vector<std::unique_ptr<VectorHasher>> hashers;
  hashers.reserve(keyTypes.size());
  for (size_t i = 0; i < keyTypes.size(); ++i) {
    if (!keyTypes[i]->isFixedWidth()) {
      hasVarWidthKeys_ = true;
    }
    hashers.push_back(
        VectorHasher::create(keyTypes[i], static_cast<column_index_t>(i)));
  }

  table_ = HashTable<true>::createForAggregation(
      std::move(hashers),
      std::vector<Accumulator>{},
      pool_,
      /*stringArena=*/nullptr,
      /*jitRowEqVectors=*/false,
      /*useMonotonicStringAllocation=*/true,
      /*simdEnabled=*/simdHashTableEnabled);
  lookup_ = std::make_unique<HashLookup>(
      table_->hashers(), /*jitRowEqVectors=*/false);
}

bool BmKeyDedup::reserveFor(const RowVectorPtr& keys) {
  bool forceFail = false;
  BOLT_TEST_ADJUST(
      "bytedance::bolt::exec::bm::BmKeyDedup::reserveFor", &forceFail);
  if (forceFail) {
    return false;
  }

  const auto numRows = keys ? keys->size() : 0;
  if (numRows == 0) {
    return true;
  }

  const uint64_t flatBytes =
      hasVarWidthKeys_ ? static_cast<uint64_t>(keys->estimateFlatSize()) : 0;
  const uint64_t varBytes = flatBytes + (flatBytes >> 2);
  auto* rows = table_->rows();
  const auto rowIncrement = static_cast<uint64_t>(
      std::max<int64_t>(0, rows->sizeIncrement(numRows, varBytes)));
  auto tableIncrement = static_cast<uint64_t>(
      std::max<int64_t>(0, table_->hashTableSizeIncrease(numRows)));
  if (table_->capacity() == 0) {
    // Non-SIMD HashTable::hashTableSizeIncrease() returns
    // capacity_ * tableSlotSize(), which is 0 before the first allocation.
    tableIncrement = std::max<uint64_t>(
        tableIncrement,
        std::max<uint64_t>(
            2048, bits::nextPowerOfTwo(static_cast<uint64_t>(numRows) * 2)) *
            sizeof(void*));
  }
  const uint64_t increment = rowIncrement + tableIncrement;

  const auto [freeRows, outOfLineFreeBytes] = rows->freeSpace();
  const auto avail = static_cast<uint64_t>(
      std::max<int64_t>(0, pool_->availableReservation()));

  if (table_->capacity() > 0 && tableIncrement == 0 && freeRows > numRows &&
      (!hasVarWidthKeys_ || outOfLineFreeBytes >= varBytes)) {
    return true;
  }
  if (avail >= increment) {
    return true;
  }
  // MemoryPoolImpl::maybeReserve() already subtracts availableReservation()
  // internally after rounding the requested increment up to the 8 MiB quantum.
  return pool_->maybeReserve(increment);
}

BufferPtr BmKeyDedup::filterNew(
    const RowVectorPtr& keys,
    vector_size_t& newCount) {
  const auto numRows = keys->size();
  if (numRows == 0) {
    newCount = 0;
    return nullptr;
  }
  numInputRows_ += numRows;
  activeRows_.resize(numRows);
  activeRows_.setAll();

  // Callers have already excluded rows with null keys (matching
  // HashBuild::addInput), so skip redundant null deselection here.
  table_->prepareForGroupProbe(
      *lookup_,
      keys,
      activeRows_,
      /*ignoreNullKeys=*/false,
      BaseHashTable::kNoSpillInputStartPartitionBit);
  if (lookup_->rows.empty()) {
    newCount = 0;
    return nullptr;
  }
  table_->groupProbe(*lookup_);
  newCount = static_cast<vector_size_t>(lookup_->newGroups.size());
  if (newCount == 0 || newCount == numRows) {
    return nullptr;
  }
  auto indices = allocateIndices(newCount, pool_);
  std::memcpy(
      indices->asMutable<vector_size_t>(),
      lookup_->newGroups.data(),
      static_cast<size_t>(newCount) * sizeof(vector_size_t));
  return indices;
}

uint64_t BmKeyDedup::memoryBytes() const {
  return static_cast<uint64_t>(std::max<int64_t>(0, table_->allocatedBytes()));
}

} // namespace bytedance::bolt::exec::bm::detail
