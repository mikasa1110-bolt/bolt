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

#include "bolt/common/base/BitUtil.h"
#include "bolt/common/base/CompareFlags.h"
#include "bolt/common/memory/ByteStream.h"
#include "bolt/exec/ContainerRowSerde.h"
#include "bolt/exec/JoinRowTypes.h"
#include "bolt/exec/bm/BmRowContainer.h"
#include "bolt/type/HugeInt.h"
#include "bolt/type/StringView.h"
#include "bolt/type/Timestamp.h"
#include "bolt/vector/BaseVector.h"
#include "bolt/vector/DecodedVector.h"
#include "bolt/vector/FlatVector.h"
#include "bolt/vector/SimpleVector.h"

#include <folly/Portability.h>
#include <folly/Range.h>

#include <bit>
#include <cstring>

namespace bytedance::bolt::exec {

namespace detail {

template <typename T>
FOLLY_ALWAYS_INLINE T loadUnaligned(const char* ptr) {
  T value;
  std::memcpy(&value, ptr, sizeof(T));
  return value;
}

template <typename T>
FOLLY_ALWAYS_INLINE void storeUnaligned(char* ptr, T value) {
  std::memcpy(ptr, &value, sizeof(T));
}

FOLLY_ALWAYS_INLINE bool rowHasNullKey(
    const bm::BmRowContainer& container,
    const char* row) {
  for (auto key = 0; key < container.numKeyColumns(); ++key) {
    if (container.isNull(row, key)) {
      return true;
    }
  }
  return false;
}

FOLLY_ALWAYS_INLINE ByteInputStream
inputForBmSerialized(const StringView& value) {
  return ByteInputStream({ByteRange{
      reinterpret_cast<uint8_t*>(const_cast<char*>(value.data())),
      static_cast<int32_t>(value.size()),
      0}});
}

} // namespace detail

class BmJoinRowAccess {
 public:
  explicit BmJoinRowAccess(bm::BmRowContainer& rows) : rows_(rows) {}

  FOLLY_ALWAYS_INLINE JoinRowLayout layout() const {
    return JoinRowLayout{
        .numColumns = rows_.numColumns(),
        .numKeyColumns = rows_.numKeyColumns(),
        .hasNextPointer = rows_.layout().hasNextRowPointer(),
        .hasProbedFlag = rows_.layout().hasProbedFlag(),
        .nextPointerOffset = rows_.layout().hasNextRowPointer()
            ? static_cast<int32_t>(rows_.layout().nextRowPointerOffset())
            : 0,
        .probedFlagOffset = rows_.layout().hasProbedFlag()
            ? static_cast<int32_t>(
                  rows_.layout().probedFlagByteOffset() * 8 +
                  std::countr_zero(rows_.layout().probedFlagMask()))
            : 0,
        .probedFlagMask = rows_.layout().hasProbedFlag()
            ? rows_.layout().probedFlagMask()
            : static_cast<uint8_t>(0),
    };
  }

  // Compare a stored build key with one decoded probe key. Fixed-width values
  // are loaded via memcpy for alignment safety; strings use StringView
  // equality, and serialized complex keys are compared through
  // ContainerRowSerde without constructing an output vector.
  FOLLY_ALWAYS_INLINE bool equalsDecoded(
      const char* stored,
      int32_t keyColumn,
      const DecodedVector& decoded,
      vector_size_t decodedIndex) const {
    if (rows_.isNull(stored, keyColumn)) {
      return decoded.isNullAt(decodedIndex);
    }
    if (decoded.isNullAt(decodedIndex)) {
      return false;
    }
    const auto* storedValue = rows_.layout().valueAddress(stored, keyColumn);
    if (rows_.layout().column(keyColumn).variableWidth &&
        !rows_.layout().storePlan(keyColumn).stringKind) {
      auto stream = detail::inputForBmSerialized(
          detail::loadUnaligned<StringView>(storedValue));
      return ContainerRowSerde::compare(
                 stream,
                 decoded,
                 decodedIndex,
                 CompareFlags{.equalsOnly = true}) == 0;
    }
    switch (rows_.layout().column(keyColumn).type->kind()) {
      case TypeKind::BOOLEAN:
        return SimpleVector<bool>::comparePrimitiveAsc(
                   detail::loadUnaligned<bool>(storedValue),
                   decoded.valueAt<bool>(decodedIndex)) == 0;
      case TypeKind::TINYINT:
        return SimpleVector<int8_t>::comparePrimitiveAsc(
                   detail::loadUnaligned<int8_t>(storedValue),
                   decoded.valueAt<int8_t>(decodedIndex)) == 0;
      case TypeKind::SMALLINT:
        return SimpleVector<int16_t>::comparePrimitiveAsc(
                   detail::loadUnaligned<int16_t>(storedValue),
                   decoded.valueAt<int16_t>(decodedIndex)) == 0;
      case TypeKind::INTEGER:
        return SimpleVector<int32_t>::comparePrimitiveAsc(
                   detail::loadUnaligned<int32_t>(storedValue),
                   decoded.valueAt<int32_t>(decodedIndex)) == 0;
      case TypeKind::BIGINT:
        return SimpleVector<int64_t>::comparePrimitiveAsc(
                   detail::loadUnaligned<int64_t>(storedValue),
                   decoded.valueAt<int64_t>(decodedIndex)) == 0;
      case TypeKind::REAL:
        return SimpleVector<float>::comparePrimitiveAsc(
                   detail::loadUnaligned<float>(storedValue),
                   decoded.valueAt<float>(decodedIndex)) == 0;
      case TypeKind::DOUBLE:
        return SimpleVector<double>::comparePrimitiveAsc(
                   detail::loadUnaligned<double>(storedValue),
                   decoded.valueAt<double>(decodedIndex)) == 0;
      case TypeKind::TIMESTAMP:
        return SimpleVector<Timestamp>::comparePrimitiveAsc(
                   detail::loadUnaligned<Timestamp>(storedValue),
                   decoded.valueAt<Timestamp>(decodedIndex)) == 0;
      case TypeKind::HUGEINT:
        return SimpleVector<int128_t>::comparePrimitiveAsc(
                   HugeInt::deserialize(storedValue),
                   decoded.valueAt<int128_t>(decodedIndex)) == 0;
      case TypeKind::VARCHAR:
      case TypeKind::VARBINARY:
        return detail::loadUnaligned<StringView>(storedValue) ==
            decoded.valueAt<StringView>(decodedIndex);
      default:
        BOLT_NYI(
            "Bm JoinRowAccess currently does not support key type {}",
            rows_.layout().column(keyColumn).type->toString());
    }
  }

  FOLLY_ALWAYS_INLINE bool
  equalsStored(const char* left, const char* right, int32_t keyColumn) const {
    const auto col = static_cast<column_index_t>(keyColumn);
    return rows_.equalKeys(left, right, {&col, 1});
  }

  FOLLY_ALWAYS_INLINE void hashRows(
      folly::Range<char**> rows,
      int32_t keyColumn,
      bool mix,
      uint64_t* hashes) const {
    for (auto i = 0; i < rows.size(); ++i) {
      const auto hash = rows_.hash(rows[i], keyColumn);
      hashes[i] = mix ? bits::hashMix(hashes[i], hash) : hash;
    }
  }

  FOLLY_ALWAYS_INLINE void extractColumn(
      const char* const* rows,
      int32_t numRows,
      int32_t visibleColumn,
      const VectorPtr& result,
      bool exactSize = false) const {
    // Resident extraction copies strings and deserializes complex values into
    // the final vector, which owns its data after the source blocks are
    // released.
    rows_.extractColumnResident(
        rows, numRows, visibleColumn, result, exactSize);
  }

  FOLLY_ALWAYS_INLINE void initializeJoinState(
      folly::Range<char**> rows) const {
    if (rows_.layout().hasNextRowPointer()) {
      for (auto* row : rows) {
        detail::storeUnaligned<char*>(
            row + rows_.layout().nextRowPointerOffset(), nullptr);
      }
    }
    if (rows_.layout().hasProbedFlag()) {
      const auto byteOffset = rows_.layout().probedFlagByteOffset();
      const auto mask = rows_.layout().probedFlagMask();
      for (auto* row : rows) {
        row[byteOffset] &= static_cast<char>(~mask);
      }
    }
  }

  FOLLY_ALWAYS_INLINE void clearProbedFlags(folly::Range<char**> rows) const {
    if (rows_.layout().hasProbedFlag()) {
      const auto byteOffset = rows_.layout().probedFlagByteOffset();
      const auto mask = rows_.layout().probedFlagMask();
      for (auto* row : rows) {
        row[byteOffset] &= static_cast<char>(~mask);
      }
    }
  }

  FOLLY_ALWAYS_INLINE void clearProbedFlags(
      folly::Range<const bm::BmRowSpan*> spans) const {
    if (rows_.layout().hasProbedFlag()) {
      const auto byteOffset = rows_.layout().probedFlagByteOffset();
      const auto clearMask =
          static_cast<char>(~rows_.layout().probedFlagMask());
      for (const auto& span : spans) {
        char* row = span.base;
        for (uint32_t i = 0; i < span.count; ++i) {
          row[byteOffset] &= clearMask;
          row += span.stride;
        }
      }
    }
  }

  FOLLY_ALWAYS_INLINE char* next(const char* row) const {
    BOLT_DCHECK(rows_.layout().hasNextRowPointer());
    return detail::loadUnaligned<char*>(
        row + rows_.layout().nextRowPointerOffset());
  }

  FOLLY_ALWAYS_INLINE void setNext(char* row, char* next) const {
    BOLT_DCHECK(rows_.layout().hasNextRowPointer());
    detail::storeUnaligned<char*>(
        row + rows_.layout().nextRowPointerOffset(), next);
  }

  FOLLY_ALWAYS_INLINE void setProbedFlag(char** rows, int32_t numRows) const {
    checkHasProbedFlag();
    const auto byteOffset = rows_.layout().probedFlagByteOffset();
    const auto mask = rows_.layout().probedFlagMask();
    for (auto i = 0; i < numRows; ++i) {
      if (rows[i] != nullptr) {
        rows[i][byteOffset] |= mask;
      }
    }
  }

  FOLLY_ALWAYS_INLINE void extractProbedFlags(
      const char* const* rows,
      int32_t numRows,
      bool setNullForNullKeysRow,
      bool setNullForNonProbedRow,
      const VectorPtr& result) const {
    checkHasProbedFlag();
    result->resize(numRows);
    result->clearAllNulls();
    auto* flat = result->asFlatVector<bool>();
    BOLT_CHECK_NOT_NULL(flat);
    auto* rawValues = flat->mutableRawValues<uint64_t>();
    const auto byteOffset = rows_.layout().probedFlagByteOffset();
    const auto mask = rows_.layout().probedFlagMask();
    for (auto i = 0; i < numRows; ++i) {
      bool nullResult = false;
      if (setNullForNullKeysRow && detail::rowHasNullKey(rows_, rows[i])) {
        nullResult = true;
      }
      if (nullResult) {
        flat->setNull(i, true);
        continue;
      }
      const bool probed = (rows[i][byteOffset] & mask) != 0;
      if (setNullForNonProbedRow && !probed) {
        flat->setNull(i, true);
      } else {
        bits::setBit(rawValues, i, probed);
      }
    }
  }

  template <JoinRowListMode mode>
  FOLLY_ALWAYS_INLINE int32_t listRows(
      folly::Range<char* const*> rows,
      JoinRowRangeIterator* iter,
      int32_t maxRows,
      char** output) const {
    int32_t count = 0;
    bool hasProbedFlag = false;
    uint32_t byteOffset = 0;
    uint8_t mask = 0;
    if constexpr (
        mode == JoinRowListMode::kProbed ||
        mode == JoinRowListMode::kNotProbed) {
      checkHasProbedFlag();
      hasProbedFlag = true;
      byteOffset = rows_.layout().probedFlagByteOffset();
      mask = rows_.layout().probedFlagMask();
    }
    while (*iter < rows.size() && count < maxRows) {
      auto* row = rows[(*iter)++];
      const bool probed = hasProbedFlag && ((row[byteOffset] & mask) != 0);
      bool keep = false;
      if constexpr (mode == JoinRowListMode::kAll) {
        keep = true;
      } else if constexpr (mode == JoinRowListMode::kProbed) {
        keep = probed;
      } else if constexpr (mode == JoinRowListMode::kNotProbed) {
        keep = !probed;
      } else if constexpr (mode == JoinRowListMode::kNullKey) {
        keep = detail::rowHasNullKey(rows_, row);
      }
      if (keep) {
        output[count++] = row;
      }
    }
    return count;
  }

  template <JoinRowListMode mode>
  FOLLY_ALWAYS_INLINE int32_t listRows(
      folly::Range<const bm::BmRowSpan*> spans,
      JoinRowRangeIterator* iter,
      int32_t maxRows,
      char** output) const {
    if (maxRows <= 0 || spans.empty()) {
      return 0;
    }
    int32_t count = 0;
    bool hasProbedFlag = false;
    uint32_t byteOffset = 0;
    uint8_t mask = 0;
    if constexpr (
        mode == JoinRowListMode::kProbed ||
        mode == JoinRowListMode::kNotProbed) {
      checkHasProbedFlag();
      hasProbedFlag = true;
      byteOffset = rows_.layout().probedFlagByteOffset();
      mask = rows_.layout().probedFlagMask();
    }
    size_t skipped = 0;
    for (const auto& span : spans) {
      if (*iter >= skipped + span.count) {
        skipped += span.count;
        continue;
      }
      uint32_t idx = static_cast<uint32_t>(*iter - skipped);
      char* row = span.rowAt(idx);
      while (idx < span.count && count < maxRows) {
        ++idx;
        ++(*iter);
        const bool probed = hasProbedFlag && ((row[byteOffset] & mask) != 0);
        bool keep = false;
        if constexpr (mode == JoinRowListMode::kAll) {
          keep = true;
        } else if constexpr (mode == JoinRowListMode::kProbed) {
          keep = probed;
        } else if constexpr (mode == JoinRowListMode::kNotProbed) {
          keep = !probed;
        } else if constexpr (mode == JoinRowListMode::kNullKey) {
          keep = detail::rowHasNullKey(rows_, row);
        }
        if (keep) {
          output[count++] = row;
        }
        row += span.stride;
      }
      if (count >= maxRows) {
        break;
      }
      skipped += span.count;
    }
    return count;
  }

 private:
  FOLLY_ALWAYS_INLINE void checkHasProbedFlag() const {
    BOLT_CHECK(
        rows_.layout().hasProbedFlag(),
        "bm join row access requires probed flag");
  }

  bm::BmRowContainer& rows_;
};

} // namespace bytedance::bolt::exec
