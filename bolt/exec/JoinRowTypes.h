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

#include "bolt/common/base/Exceptions.h"
#include "bolt/vector/TypeAliases.h"

#include <folly/Portability.h>

#include <cstdint>
#include <string_view>

namespace bytedance::bolt::exec {

// Metadata shared by join row accessors. Presence flags determine whether
// offsets are usable; a probed flag can validly occupy bit zero in BM rows.
struct JoinRowLayout {
  int32_t numColumns{0};
  int32_t numKeyColumns{0};
  bool hasNextPointer{false};
  bool hasProbedFlag{false};
  int32_t nextPointerOffset{0}; // Byte offset from the row start.
  int32_t probedFlagOffset{0}; // Bit offset from the row start.
  uint8_t probedFlagMask{0};
};

enum class JoinRowListMode { kAll, kProbed, kNotProbed, kNullKey };

// Cursor into the caller-supplied resident row span, including filtered rows.
// Initialize to zero before starting a new scan.
using JoinRowRangeIterator = uint64_t;

namespace detail {

FOLLY_ALWAYS_INLINE void checkHasProbedFlag(
    const JoinRowLayout& layout,
    std::string_view backend) {
  BOLT_CHECK(
      layout.hasProbedFlag, "{} join row access requires probed flag", backend);
}

} // namespace detail

} // namespace bytedance::bolt::exec
