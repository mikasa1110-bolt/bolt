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

#include "bolt/exec/bm/detail/BmJoinStoreInternal.h"

#include "bolt/common/base/CheckedArithmetic.h"
#include "bolt/common/base/Exceptions.h"
#include "bolt/common/testutil/TestValue.h"

#include <glog/logging.h>
#include <algorithm>
#include <utility>

namespace bytedance::bolt::exec::bm {
namespace {

uint64_t chunkKey(SegmentId segment, RowNumber firstRowNumber) {
  return (static_cast<uint64_t>(segment) << 32) | firstRowNumber;
}

} // namespace

BmJoinStoreReader::BmJoinStoreReader(
    std::shared_ptr<const void> storeLifetime,
    BmRowContainer& container,
    std::shared_ptr<detail::BmJoinReadLease> lease,
    std::vector<SegmentId> segments,
    std::vector<SegmentRowRange> descriptorRanges,
    std::vector<ChunkInfo> descriptorChunks,
    bool isRange,
    Mode mode)
    : storeLifetime_(std::move(storeLifetime)),
      container_(container),
      lease_(std::move(lease)),
      segments_(std::move(segments)),
      descriptorRanges_(std::move(descriptorRanges)),
      descriptorChunks_(std::move(descriptorChunks)),
      isRange_(isRange),
      session_(
          mode == Mode::kBulk
              ? std::variant<BulkReadSession, ReadOnlyWindowReadSession>(
                    container_.beginBulkReadSegments(
                        {segments_.data(), segments_.size()}))
              : std::variant<BulkReadSession, ReadOnlyWindowReadSession>(
                    container_.beginReadOnlyWindowReadSegments(
                        {segments_.data(), segments_.size()}))) {
  BOLT_CHECK_NOT_NULL(storeLifetime_);
  BOLT_CHECK_NOT_NULL(lease_);
  BOLT_CHECK(!lease_->active, "RestoreDescriptor already has an active reader");
  BOLT_TEST_ADJUST(
      "bytedance::bolt::exec::bm::BmJoinStoreReader::created", this);
  lease_->active = true;
}

BmJoinStoreReader::~BmJoinStoreReader() {
  currentWindow_.reset();
  activeWindowReads_.clear();
  activeWindowChunkKeys_.clear();
  activeWindowPinnedBytes_ = 0;
  lease_->active = false;
}

std::vector<const char*> BmJoinStoreReader::loadRows() {
  if (auto* bulk = std::get_if<BulkReadSession>(&session_)) {
    if (isRange_) {
      return bulk->loadRows(
          {descriptorRanges_.data(), descriptorRanges_.size()});
    }
    auto rows = bulk->loadRows();
    return {rows.begin(), rows.end()};
  }
  if (isRange_) {
    return loadRows({descriptorRanges_.data(), descriptorRanges_.size()});
  }
  BOLT_FAIL("Full load requires a bulk reader");
}

bool BmJoinStoreReader::contains(const SegmentRowRange& request) const {
  uint64_t next = request.begin;
  const uint64_t end = next + request.count;
  for (const auto& range : descriptorRanges_) {
    const uint64_t rangeEnd = static_cast<uint64_t>(range.begin) + range.count;
    if (range.segment == request.segment && range.begin <= next &&
        next <= rangeEnd) {
      if (end <= rangeEnd) {
        return true;
      }
      next = rangeEnd;
    }
  }
  return false;
}

uint64_t BmJoinStoreReader::trackWindowLoadedBytes(
    folly::Range<const SegmentRowRange*> ranges) {
  uint64_t addedBytes = 0;
  for (const auto& chunk : descriptorChunks_) {
    if (container_.segmentState(chunk.rows.segment) ==
        SegmentState::kActiveResident) {
      continue;
    }
    const uint64_t chunkBegin = chunk.rows.begin;
    const uint64_t chunkEnd = chunkBegin + chunk.rows.count;
    const bool intersects = std::any_of(
        ranges.begin(), ranges.end(), [&](const SegmentRowRange& request) {
          if (request.count == 0 || request.segment != chunk.rows.segment) {
            return false;
          }
          const uint64_t reqBegin = request.begin;
          const uint64_t reqEnd = reqBegin + request.count;
          return reqBegin < chunkEnd && chunkBegin < reqEnd;
        });
    if (!intersects) {
      continue;
    }
    const auto key = chunkKey(chunk.rows.segment, chunk.rows.begin);
    if (activeWindowChunkKeys_.insert(key).second) {
      addedBytes = checkedPlus<uint64_t>(
          addedBytes, chunk.capacityBytes, "BM restore window pinned bytes");
    }
  }
  activeWindowPinnedBytes_ = checkedPlus<uint64_t>(
      activeWindowPinnedBytes_, addedBytes, "BM restore window pinned bytes");
  return addedBytes;
}

std::vector<const char*> BmJoinStoreReader::loadRows(
    folly::Range<const SegmentRowRange*> ranges) {
  auto* window = std::get_if<ReadOnlyWindowReadSession>(&session_);
  BOLT_CHECK_NOT_NULL(window, "Range load requires a window reader");
  if (isRange_) {
    for (const auto& range : ranges) {
      BOLT_CHECK(contains(range), "Row range is outside descriptor range");
    }
  }
  auto scoped = window->loadRowsScoped(ranges);
  trackWindowLoadedBytes(ranges);
  std::vector<const char*> rows(scoped.data(), scoped.data() + scoped.size());
  activeWindowReads_.push_back(std::move(scoped));
  return rows;
}

std::vector<BmRowSpan> BmJoinStoreReader::loadMutableRows() {
  return loadMutableRows({descriptorRanges_.data(), descriptorRanges_.size()});
}

std::vector<BmRowSpan> BmJoinStoreReader::loadMutableRows(
    folly::Range<const SegmentRowRange*> ranges) {
  auto* bulk = std::get_if<BulkReadSession>(&session_);
  BOLT_CHECK_NOT_NULL(bulk, "Mutable load requires a bulk reader");
  if (isRange_) {
    for (const auto& range : ranges) {
      BOLT_CHECK(contains(range), "Row range is outside descriptor range");
    }
  }
  return bulk->loadMutableRowSpans(ranges);
}

BmJoinStoreReader::Window BmJoinStoreReader::nextWindow(uint64_t maxBytes) {
  auto* window = std::get_if<ReadOnlyWindowReadSession>(&session_);
  BOLT_CHECK_NOT_NULL(window, "Window load requires a window reader");
  BOLT_CHECK_GT(maxBytes, 0, "Window byte budget must be positive");
  BOLT_CHECK(
      !windowOutstandingBytes_.has_value(),
      "Release the current read window before requesting the next one");
  if (nextWindowChunk_ == descriptorChunks_.size()) {
    return {};
  }

  auto endChunk = nextWindowChunk_;
  uint64_t loadedBytes = 0;
  while (endChunk < descriptorChunks_.size()) {
    const auto& chunk = descriptorChunks_[endChunk];
    const auto chunkBytes = chunk.capacityBytes;
    const auto nextBytes = checkedPlus<uint64_t>(
        loadedBytes, chunkBytes, "BM restore window bytes");
    if (endChunk == nextWindowChunk_ && nextBytes > maxBytes) {
      BOLT_FAIL(
          "BM restore window chunk requires {} bytes, exceeding budget {}",
          nextBytes,
          maxBytes);
    }
    if (nextBytes > maxBytes) {
      break;
    }
    loadedBytes = nextBytes;
    ++endChunk;
  }

  auto rangeIndex = nextWindowRange_;
  std::vector<SegmentRowRange> selectedRanges;
  for (auto chunkIndex = nextWindowChunk_; chunkIndex < endChunk;
       ++chunkIndex) {
    const auto& chunk = descriptorChunks_[chunkIndex].rows;
    const auto chunkEnd = checkedPlus<uint64_t>(
        chunk.begin, chunk.count, "BM restore window chunk end");
    while (rangeIndex < descriptorRanges_.size()) {
      const auto& descriptor = descriptorRanges_[rangeIndex];
      if (descriptor.segment != chunk.segment) {
        break;
      }
      const auto descriptorEnd = checkedPlus<uint64_t>(
          descriptor.begin,
          descriptor.count,
          "BM restore window descriptor end");
      if (descriptorEnd <= chunk.begin) {
        ++rangeIndex;
        continue;
      }
      if (descriptor.begin >= chunkEnd) {
        break;
      }
      const auto begin = std::max<uint64_t>(chunk.begin, descriptor.begin);
      const auto end = std::min(chunkEnd, descriptorEnd);
      BOLT_CHECK_LT(begin, end);
      selectedRanges.push_back(SegmentRowRange{
          .segment = chunk.segment,
          .begin = static_cast<RowNumber>(begin),
          .count = static_cast<RowNumber>(end - begin)});
      if (descriptorEnd <= chunkEnd) {
        ++rangeIndex;
      } else {
        break;
      }
    }
  }
  BOLT_CHECK(
      !selectedRanges.empty(),
      "BM restore window chunks do not intersect descriptor ranges");

  uint64_t releasableBytes = 0;
  for (auto chunkIndex = nextWindowChunk_; chunkIndex < endChunk;
       ++chunkIndex) {
    const auto& chunk = descriptorChunks_[chunkIndex];
    if (container_.segmentState(chunk.rows.segment) !=
        SegmentState::kActiveResident) {
      releasableBytes = checkedPlus<uint64_t>(
          releasableBytes,
          chunk.capacityBytes,
          "BM restore releasable window bytes");
    }
  }
  currentWindow_ =
      window->loadRowsScoped({selectedRanges.data(), selectedRanges.size()});
  trackWindowLoadedBytes({selectedRanges.data(), selectedRanges.size()});
  windowOutstandingBytes_ = releasableBytes;
  nextWindowChunk_ = endChunk;
  nextWindowRange_ = rangeIndex;
  return Window{
      .rows = {currentWindow_.data(), currentWindow_.size()},
      .loadedBytes = loadedBytes};
}

uint64_t BmJoinStoreReader::releaseLoadedChunks(uint64_t targetBytes) {
  if (targetBytes == 0) {
    return 0;
  }
  if (std::holds_alternative<ReadOnlyWindowReadSession>(session_)) {
    uint64_t released = 0;
    if (!currentWindow_.empty() || !activeWindowReads_.empty()) {
      currentWindow_.reset();
      activeWindowReads_.clear();
      activeWindowChunkKeys_.clear();
      released = std::exchange(activeWindowPinnedBytes_, 0);
    }
    if (windowOutstandingBytes_.has_value()) {
      if (targetBytes == kUnlimitedBytes ||
          released >= *windowOutstandingBytes_) {
        windowOutstandingBytes_.reset();
      } else {
        *windowOutstandingBytes_ -= released;
      }
    }
    return released;
  }
  return std::get<BulkReadSession>(session_).releaseLoadedChunks(targetBytes);
}

void BmJoinStoreReader::releaseLoadedChunksNoThrow() noexcept {
  try {
    releaseLoadedChunks();
  } catch (const std::exception& e) {
    LOG(WARNING) << "Failed to release BM restore loaded chunks: " << e.what();
  } catch (...) {
    LOG(WARNING) << "Failed to release BM restore loaded chunks";
  }
}

uint64_t BmJoinStoreReader::evictLoadedChunks(uint64_t targetBytes) {
  auto* window = std::get_if<ReadOnlyWindowReadSession>(&session_);
  BOLT_CHECK_NOT_NULL(window, "Bulk reader has no window");
  currentWindow_.reset();
  activeWindowReads_.clear();
  activeWindowChunkKeys_.clear();
  activeWindowPinnedBytes_ = 0;
  const auto reclaimed = window->evictLoadedChunks(targetBytes);
  if (windowOutstandingBytes_.has_value()) {
    if (targetBytes == kUnlimitedBytes ||
        reclaimed >= *windowOutstandingBytes_) {
      windowOutstandingBytes_.reset();
    } else {
      *windowOutstandingBytes_ -= reclaimed;
    }
  }
  return reclaimed;
}

void BmJoinStoreReader::extractColumn(
    folly::Range<const char* const*> rows,
    int32_t column,
    const VectorPtr& result) {
  container_.extractColumnResident(rows.data(), rows.size(), column, result);
}

} // namespace bytedance::bolt::exec::bm
