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

#include <cstdint>
#include <memory>
#include <vector>

#include "bolt/buffer/Buffer.h"
#include "bolt/common/memory/MemoryPool.h"
#include "bolt/exec/HashTable.h"
#include "bolt/type/Type.h"
#include "bolt/vector/ComplexVector.h"
#include "bolt/vector/SelectivityVector.h"

namespace bytedance::bolt::exec::bm::detail {

/// Standalone key-only deduplication index backed by HashTable<true> in
/// aggregation mode. All memory lives in the caller's MemoryPool and never
/// holds raw pointers into BmRowContainer blocks, so dropping the index on
/// early abandon, reservation failure, or memory arbitration reclaim is O(1)
/// and allocation-free.
class BmKeyDedup {
 public:
  BmKeyDedup(
      const std::vector<TypePtr>& keyTypes,
      memory::MemoryPool* pool,
      bool simdHashTableEnabled);

  /// Reserves enough memory on pool_ for probing and inserting 'keys' before
  /// entering a non-reclaimable filterNew() call. Always reserves on batch 1
  /// as well. Callers MUST allow reclamation around this call and MUST re-check
  /// whether the owner still holds this object after it returns.
  bool reserveFor(const RowVectorPtr& keys);

  /// Probes 'keys' (whose columns match keyTypes in order and contain no null
  /// keys) and inserts first-seen keys. Sets 'newCount' to the number of rows
  /// appearing for the first time. Returns a pool-allocated index buffer only
  /// when 0 < newCount < keys->size() (copied out of lookup_->newGroups so
  /// callers never alias internal lookup state).
  BufferPtr filterNew(const RowVectorPtr& keys, vector_size_t& newCount);

  int64_t numDistinct() const {
    return table_->numDistinct();
  }

  int64_t numInputRows() const {
    return numInputRows_;
  }

  uint64_t memoryBytes() const;

  bool shouldAbandonEarly(int32_t minRows, int32_t minPct) const {
    return numInputRows_ > minRows &&
        (100 * table_->numDistinct() / numInputRows_) >= minPct;
  }

 private:
  memory::MemoryPool* pool_{nullptr};
  bool hasVarWidthKeys_{false};
  std::unique_ptr<BaseHashTable> table_;
  std::unique_ptr<HashLookup> lookup_;
  SelectivityVector activeRows_;
  int64_t numInputRows_{0};
};

} // namespace bytedance::bolt::exec::bm::detail
