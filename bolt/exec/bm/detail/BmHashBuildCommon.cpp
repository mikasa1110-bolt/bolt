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

#include "bolt/exec/bm/detail/BmHashBuildCommon.h"

#include <folly/container/F14Map.h>
#include <algorithm>
#include <string>

#include "bolt/common/base/CheckedArithmetic.h"
#include "bolt/exec/HashJoinBridge.h"
#include "bolt/exec/Operator.h"
#include "bolt/exec/VectorHasher.h"
#include "bolt/exec/bm/BmHashTable.h"

namespace bytedance::bolt::exec::bm::detail {

BmHashBuildSchema makeBmHashBuildSchema(
    const std::shared_ptr<const core::HashJoinNode>& joinNode) {
  BOLT_CHECK_NOT_NULL(joinNode);
  BmHashBuildSchema schema;
  schema.joinType = joinNode->joinType();
  schema.nullAware = joinNode->isNullAware();
  schema.hasFilter = joinNode->filter() != nullptr;
  schema.inputType = joinNode->sources()[1]->outputType();

  const auto& rightKeys = joinNode->rightKeys();
  const auto numKeys = rightKeys.size();
  folly::F14FastMap<column_index_t, column_index_t> keyChannelMap;
  keyChannelMap.reserve(numKeys);
  schema.sourceKeyChannels.reserve(numKeys);
  schema.keyTypes.reserve(numKeys);

  std::vector<std::string> tableNames;
  std::vector<TypePtr> tableTypes;
  tableNames.reserve(schema.inputType->size());
  tableTypes.reserve(schema.inputType->size());

  for (size_t i = 0; i < numKeys; ++i) {
    const auto channel = exprToChannel(rightKeys[i].get(), schema.inputType);
    keyChannelMap[channel] = static_cast<column_index_t>(i);
    schema.sourceKeyChannels.push_back(channel);
    auto type = schema.inputType->childAt(channel);
    schema.keyTypes.push_back(type);
    tableNames.push_back(schema.inputType->nameOf(channel));
    tableTypes.push_back(std::move(type));
  }

  schema.dropDuplicates = canDropDuplicates(joinNode);
  schema.hasNextRowPointer = !schema.dropDuplicates;
  schema.hasProbedFlag = joinNode->isRightJoin() || joinNode->isFullJoin() ||
      joinNode->isRightSemiFilterJoin() || joinNode->isRightSemiProjectJoin();
  schema.retainNullKeys = joinNode->isRightJoin() || joinNode->isFullJoin() ||
      joinNode->isRightSemiProjectJoin() ||
      isLeftNullAwareJoinWithFilter(joinNode);

  if (!schema.dropDuplicates) {
    for (column_index_t i = 0; i < schema.inputType->size(); ++i) {
      if (keyChannelMap.find(i) == keyChannelMap.end()) {
        schema.sourceDependentChannels.push_back(i);
        auto type = schema.inputType->childAt(i);
        schema.dependentTypes.push_back(type);
        tableNames.push_back(schema.inputType->nameOf(i));
        tableTypes.push_back(std::move(type));
      }
    }
  }

  schema.nullableColumns.assign(tableTypes.size(), true);
  schema.tableType = ROW(std::move(tableNames), std::move(tableTypes));

  // Cache 64-bit hash in row tail unless a single fixed-width primitive key can
  // be re-hashed cheaply on demand. Decoupled from HashMode selection.
  schema.cacheHash =
      !(schema.keyTypes.size() == 1 && schema.keyTypes[0]->isPrimitiveType() &&
        schema.keyTypes[0]->isFixedWidth());
  return schema;
}

bool allKeysSupportValueIds(const BmHashBuildSchema& schema) {
  for (const auto& keyType : schema.keyTypes) {
    if (!VectorHasher::typeKindSupportsValueIds(keyType->kind())) {
      return false;
    }
  }
  return true;
}

BmHashTable::JoinTableAdmissionEstimate estimateBmBuildTableAdmission(
    const BmHashBuildSchema& schema,
    uint64_t numRows,
    uint64_t preferredOutputBatchBytes,
    uint64_t outputReservationMultiple,
    uint64_t buildDataBytes) {
  static_cast<void>(schema);
  const auto maxOutputHeadroom = checkedMultiply<uint64_t>(
      preferredOutputBatchBytes,
      outputReservationMultiple,
      "BM build output headroom bytes");
  const uint64_t cappedOutputHeadroom =
      std::min<uint64_t>(buildDataBytes / 2, maxOutputHeadroom);
  return BmHashTable::estimateBmJoinTableAdmission(
      numRows,
      cappedOutputHeadroom,
      /*outputReservationMultiple=*/1,
      BaseHashTable::HashMode::kHash);
}

std::shared_ptr<BaseHashTable> createBmBuildTable(
    const BmHashBuildSchema& schema,
    std::shared_ptr<BmRowContainer> container,
    std::vector<BmRowSpan> spans,
    memory::MemoryPool* pool,
    uint32_t minTableSizeForParallelJoinBuild,
    std::vector<std::unique_ptr<VectorHasher>> hashers,
    bool hashersAlreadyAnalyzed,
    bool simdHashTableEnabled,
    uint64_t protectedHeadroomBytes) {
  BOLT_CHECK_NOT_NULL(container);
  if (hashers.empty()) {
    BOLT_CHECK(!hashersAlreadyAnalyzed);
    hashers.reserve(schema.keyTypes.size());
    for (size_t i = 0; i < schema.keyTypes.size(); ++i) {
      hashers.push_back(VectorHasher::create(
          schema.keyTypes[i], schema.sourceKeyChannels[i]));
    }
  } else {
    BOLT_CHECK_EQ(hashers.size(), schema.keyTypes.size());
  }
  BmJoinBuildRows buildRows{std::move(container), std::move(spans)};
  if (schema.retainNullKeys) {
    return createHashTableForJoinRows<false>(
        std::move(hashers),
        schema.dependentTypes,
        schema.hasNextRowPointer,
        schema.hasProbedFlag,
        BaseHashTable::HashMode::kArray,
        minTableSizeForParallelJoinBuild,
        pool,
        std::move(buildRows),
        hashersAlreadyAnalyzed,
        simdHashTableEnabled,
        protectedHeadroomBytes);
  }
  return createHashTableForJoinRows<true>(
      std::move(hashers),
      schema.dependentTypes,
      schema.hasNextRowPointer,
      schema.hasProbedFlag,
      BaseHashTable::HashMode::kArray,
      minTableSizeForParallelJoinBuild,
      pool,
      std::move(buildRows),
      hashersAlreadyAnalyzed,
      simdHashTableEnabled,
      protectedHeadroomBytes);
}

uint64_t computeBmReferenceBudgetBytes(
    const memory::MemoryPool* taskPool,
    const memory::MemoryPool* joinNodePool,
    uint64_t spillMemoryThreshold,
    const memory::MemoryPool* storeAllocationPool) {
  uint64_t budget = 0;
  if (taskPool != nullptr) {
    const auto maxCap = taskPool->maxCapacity();
    if (maxCap > 0 && maxCap < memory::kMaxMemory) {
      const auto taskUsed = std::max<int64_t>(0, taskPool->currentBytes());
      const auto joinUsed = joinNodePool != nullptr
          ? std::max<int64_t>(0, joinNodePool->currentBytes())
          : int64_t{0};
      const auto storeUsed = storeAllocationPool != nullptr
          ? std::max<int64_t>(0, storeAllocationPool->currentBytes())
          : int64_t{0};
      const auto selfUsed = joinUsed + storeUsed;
      const auto siblingUsed =
          taskUsed > selfUsed ? taskUsed - selfUsed : int64_t{0};
      budget = maxCap > siblingUsed
          ? static_cast<uint64_t>(maxCap - siblingUsed)
          : uint64_t{0};
    }
  }
  if (spillMemoryThreshold > 0) {
    budget = budget > 0 ? std::min(budget, spillMemoryThreshold)
                        : spillMemoryThreshold;
  }
  return budget;
}

BmPublicationMetadata makeBmPublicationMetadata(
    const BmHashBuildSchema& schema,
    HashBitRange partitionBits,
    bool hasAnyBuildRows) {
  return BmPublicationMetadata{
      .tableType = schema.tableType,
      .sourceKeyChannels = schema.sourceKeyChannels,
      .sourceDependentChannels = schema.sourceDependentChannels,
      .partitionBits = partitionBits,
      .hasAnyBuildRows = hasAnyBuildRows,
  };
}

bool bmJoinSupportsSkewPartition(
    core::JoinType joinType,
    bool skewConfigEnabled) {
  if (!skewConfigEnabled) {
    return false;
  }
  switch (joinType) {
    case core::JoinType::kInner:
    case core::JoinType::kLeft:
    case core::JoinType::kRight:
    case core::JoinType::kFull:
      return true;
    default:
      return false;
  }
}

} // namespace bytedance::bolt::exec::bm::detail
