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

#include "bolt/exec/bm/BmRowContainerRead.h"
#include "bolt/vector/BaseVector.h"

#include <folly/Range.h>

#include <memory>
#include <optional>
#include <unordered_set>
#include <variant>
#include <vector>

namespace bytedance::bolt::exec::bm {
class BmJoinStore;
namespace detail {
struct BmJoinReadLease;
}

// A descriptor-bound single-session reader. Each instance holds strictly one
// underlying session (BulkReadSession for kBulk, ReadOnlyWindowReadSession for
// kWindow). The store lifetime and exclusive read lease outlive the session.
class BmJoinStoreReader {
 public:
  enum class Mode { kBulk, kWindow };

  // Zero-copy view backed by currentWindow_; valid until releaseLoadedChunks(),
  // evictLoadedChunks(), nextWindow(), or reader destruction.
  struct Window {
    folly::Range<const char* const*> rows;
    uint64_t loadedBytes{0};

    bool empty() const {
      return rows.empty();
    }
  };

  ~BmJoinStoreReader();
  BmJoinStoreReader(const BmJoinStoreReader&) = delete;
  BmJoinStoreReader& operator=(const BmJoinStoreReader&) = delete;

  std::vector<const char*> loadRows();
  std::vector<const char*> loadRows(
      folly::Range<const SegmentRowRange*> ranges);
  // Loads this descriptor's writable rows for hash-table construction via
  // BulkReadSession::loadMutableRows(ranges), marking every touched row block
  // dirty for both kPartition and kRange descriptors.
  std::vector<BmRowSpan> loadMutableRows();
  std::vector<BmRowSpan> loadMutableRows(
      folly::Range<const SegmentRowRange*> ranges);
  Window nextWindow(uint64_t maxBytes);
  uint64_t releaseLoadedChunks(uint64_t targetBytes = kUnlimitedBytes);
  void releaseLoadedChunksNoThrow() noexcept;
  uint64_t evictLoadedChunks(uint64_t targetBytes = kUnlimitedBytes);
  void extractColumn(
      folly::Range<const char* const*> rows,
      int32_t column,
      const VectorPtr& result);

 private:
  BmJoinStoreReader(
      std::shared_ptr<const void> storeLifetime,
      BmRowContainer& container,
      std::shared_ptr<detail::BmJoinReadLease> lease,
      std::vector<SegmentId> segments,
      std::vector<SegmentRowRange> descriptorRanges,
      std::vector<ChunkInfo> descriptorChunks,
      bool isRange,
      Mode mode);
  bool contains(const SegmentRowRange& request) const;
  uint64_t trackWindowLoadedBytes(folly::Range<const SegmentRowRange*> ranges);

  // Member destruction order matters: currentWindow_ and activeWindowReads_
  // must be destroyed before session_, which must be destroyed before
  // storeLifetime_.
  std::shared_ptr<const void> storeLifetime_;
  BmRowContainer& container_;
  std::shared_ptr<detail::BmJoinReadLease> lease_;
  std::vector<SegmentId> segments_;
  std::vector<SegmentRowRange> descriptorRanges_;
  std::vector<ChunkInfo> descriptorChunks_;
  bool isRange_{false};
  std::variant<BulkReadSession, ReadOnlyWindowReadSession> session_;
  ScopedLoadedRows currentWindow_;
  std::vector<ScopedLoadedRows> activeWindowReads_;
  std::unordered_set<uint64_t> activeWindowChunkKeys_;
  uint64_t activeWindowPinnedBytes_{0};
  std::optional<uint64_t> windowOutstandingBytes_;
  size_t nextWindowChunk_{0};
  size_t nextWindowRange_{0};
  friend class BmJoinStore;
};

} // namespace bytedance::bolt::exec::bm
