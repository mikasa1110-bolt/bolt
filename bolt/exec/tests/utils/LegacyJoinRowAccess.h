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

#include "bolt/common/base/CompareFlags.h"
#include "bolt/exec/JoinRowTypes.h"
#include "bolt/exec/RowContainer.h"
#include "bolt/vector/DecodedVector.h"

#include <folly/Portability.h>
#include <folly/Range.h>

namespace bytedance::bolt::exec {

namespace detail {

FOLLY_ALWAYS_INLINE bool rowHasNullKey(
    const RowContainer& container,
    const char* row) {
  for (auto key = 0; key < container.keyTypes().size(); ++key) {
    if (RowContainer::isNullAt(row, container.columnAt(key))) {
      return true;
    }
  }
  return false;
}

} // namespace detail

class LegacyJoinRowAccess {
 public:
  explicit LegacyJoinRowAccess(RowContainer& rows) : rows_(rows) {}

  FOLLY_ALWAYS_INLINE JoinRowLayout layout() const {
    return JoinRowLayout{
        .numColumns = static_cast<int32_t>(rows_.columnTypes().size()),
        .numKeyColumns = static_cast<int32_t>(rows_.keyTypes().size()),
        .hasNextPointer = rows_.nextOffset() != 0,
        .hasProbedFlag = rows_.probedFlagOffset() != 0,
        .nextPointerOffset = rows_.nextOffset(),
        .probedFlagOffset = rows_.probedFlagOffset(),
        .probedFlagMask = rows_.probedFlagOffset() == 0
            ? static_cast<uint8_t>(0)
            : static_cast<uint8_t>(1U << (rows_.probedFlagOffset() & 7)),
    };
  }

  FOLLY_ALWAYS_INLINE bool equalsDecoded(
      const char* stored,
      int32_t keyColumn,
      const DecodedVector& decoded,
      vector_size_t decodedIndex) const {
    const auto column = rows_.columnAt(keyColumn);
    // The no-null specialization also requires the probe to have no nulls.
    return column.nullMask() == 0 && !decoded.mayHaveNulls()
        ? rows_.equals<false>(stored, column, decoded, decodedIndex)
        : rows_.equals<true>(stored, column, decoded, decodedIndex);
  }

  FOLLY_ALWAYS_INLINE bool
  equalsStored(const char* left, const char* right, int32_t keyColumn) const {
    return rows_.compare(left, right, keyColumn, CompareFlags{true, true}) == 0;
  }

  FOLLY_ALWAYS_INLINE void hashRows(
      folly::Range<char**> rows,
      int32_t keyColumn,
      bool mix,
      uint64_t* hashes) const {
    rows_.hash(keyColumn, rows, mix, hashes);
  }

  FOLLY_ALWAYS_INLINE void extractColumn(
      const char* const* rows,
      int32_t numRows,
      int32_t visibleColumn,
      const VectorPtr& result,
      bool exactSize = false) const {
    rows_.extractColumn(rows, numRows, visibleColumn, result, exactSize);
  }

  FOLLY_ALWAYS_INLINE void initializeJoinState(
      folly::Range<char**> rows) const {
    if (rows_.nextOffset() != 0) {
      for (auto* row : rows) {
        *reinterpret_cast<char**>(row + rows_.nextOffset()) = nullptr;
      }
    }
    if (rows_.probedFlagOffset() != 0) {
      const auto byteOffset = rows_.probedFlagOffset() >> 3;
      const auto mask =
          static_cast<uint8_t>(1U << (rows_.probedFlagOffset() & 7));
      for (auto* row : rows) {
        row[byteOffset] &= static_cast<char>(~mask);
      }
    }
  }

  FOLLY_ALWAYS_INLINE char* next(const char* row) const {
    BOLT_CHECK_NE(rows_.nextOffset(), 0);
    return *reinterpret_cast<char* const*>(row + rows_.nextOffset());
  }

  FOLLY_ALWAYS_INLINE void setNext(char* row, char* next) const {
    BOLT_CHECK_NE(rows_.nextOffset(), 0);
    *reinterpret_cast<char**>(row + rows_.nextOffset()) = next;
  }

  FOLLY_ALWAYS_INLINE void setProbedFlag(char** rows, int32_t numRows) const {
    detail::checkHasProbedFlag(layout(), "legacy");
    rows_.setProbedFlag(rows, numRows);
  }

  FOLLY_ALWAYS_INLINE void extractProbedFlags(
      const char* const* rows,
      int32_t numRows,
      bool setNullForNullKeysRow,
      bool setNullForNonProbedRow,
      const VectorPtr& result) const {
    detail::checkHasProbedFlag(layout(), "legacy");
    rows_.extractProbedFlags(
        rows, numRows, setNullForNullKeysRow, setNullForNonProbedRow, result);
  }

  template <JoinRowListMode mode>
  FOLLY_ALWAYS_INLINE int32_t listRows(
      folly::Range<char* const*> rows,
      JoinRowRangeIterator* iter,
      int32_t maxRows,
      char** output) const {
    int32_t count = 0;
    const auto currentLayout = layout();
    if constexpr (
        mode == JoinRowListMode::kProbed ||
        mode == JoinRowListMode::kNotProbed) {
      detail::checkHasProbedFlag(currentLayout, "legacy");
    }
    const auto byteOffset = currentLayout.probedFlagOffset >> 3;
    const auto mask = currentLayout.probedFlagMask;
    while (*iter < rows.size() && count < maxRows) {
      auto* row = rows[(*iter)++];
      bool keep = false;
      if constexpr (mode == JoinRowListMode::kAll) {
        keep = true;
      } else if constexpr (mode == JoinRowListMode::kProbed) {
        keep = (row[byteOffset] & mask) != 0;
      } else if constexpr (mode == JoinRowListMode::kNotProbed) {
        keep = (row[byteOffset] & mask) == 0;
      } else if constexpr (mode == JoinRowListMode::kNullKey) {
        keep = detail::rowHasNullKey(rows_, row);
      }
      if (keep) {
        output[count++] = row;
      }
    }
    return count;
  }

 private:
  RowContainer& rows_;
};

} // namespace bytedance::bolt::exec
