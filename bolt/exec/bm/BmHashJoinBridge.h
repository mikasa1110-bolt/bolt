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
#include <functional>
#include <list>
#include <memory>
#include <optional>
#include <vector>

#include "bolt/common/base/CheckedArithmetic.h"
#include "bolt/common/base/Exceptions.h"
#include "bolt/exec/HashBitRange.h"
#include "bolt/exec/JoinBridge.h"
#include "bolt/exec/bm/BmJoinStore.h"
#include "bolt/type/Type.h"

namespace bytedance::bolt::exec {
class BaseHashTable;
}

namespace bytedance::bolt::exec::bm {

/// Converts BM store partition bit metadata into a validated HashBitRange.
inline HashBitRange toHashBitRange(BmJoinStore::PartitionBitRange bits) {
  const auto endBit = checkedPlus<uint16_t>(
      static_cast<uint16_t>(bits.begin),
      static_cast<uint16_t>(bits.count),
      "BM partition bits end");
  BOLT_CHECK_LE(endBit, 64, "BM partition bits end must be at most 64");
  return HashBitRange(bits.begin, static_cast<uint8_t>(endBit));
}

struct BuildNullSummary {
  bool hasAnyInputRows{false};
  bool hasNullKeys{false};
  bool inputComplete{false};
};

struct BmSiblingStats {
  HashBitRange partitionBits{0, 0};
  uint64_t totalRows{0};
  uint64_t totalLogicalBytes{0};
  /// Lower median (index (numPartitions - 1) / 2 across all numPartitions
  /// buckets, treating empty buckets as 0) of rows and logical bytes.
  uint64_t medianRows{0};
  uint64_t medianLogicalBytes{0};
};

/// Aggregates row and logical-byte totals across non-empty sibling partitions.
std::optional<BmSiblingStats> computeBmSiblingStats(
    const std::vector<BmStoredRows>& partitions);

struct BmPublicationMetadata {
  RowTypePtr tableType;
  std::vector<column_index_t> sourceKeyChannels;
  std::vector<column_index_t> sourceDependentChannels;
  HashBitRange partitionBits{0, 0};
  /// True iff at least one build row survived null-key filtering into
  /// BmJoinStore.
  bool hasAnyBuildRows{false};
};

enum class BmRoundKind : uint8_t { kProbeTable, kRouteOnly };

/// Build supplies reader/pins, reservation, and pool lifetimes.
/// releaseReadResources() unpins and releases reservations before descriptor
/// consumption; backing destruction keeps store ownership alive until after
/// consume() completes.
class PublicationBacking {
 public:
  virtual ~PublicationBacking() = default;
  virtual void releaseReadResources() noexcept = 0;
};

struct BmRestoreItem {
  BmStoredRows rows;
  int32_t depth{0};
  std::optional<BmSiblingStats> siblingStats;
};

/// Owns a single published probe or routing round. Destruction releases table,
/// read resources, and backing in strict order and never consumes stored rows
/// implicitly.
struct BmPublication {
  BmPublication() = default;
  ~BmPublication();

  BmPublication(const BmPublication&) = delete;
  BmPublication& operator=(const BmPublication&) = delete;
  BmPublication(BmPublication&&) = delete;
  BmPublication& operator=(BmPublication&&) = delete;

  bool hasHashTable() const noexcept {
    return table != nullptr;
  }

  BmRoundKind roundKind{BmRoundKind::kProbeTable};
  BmPublicationMetadata metadata;
  BuildNullSummary buildSummary;
  std::shared_ptr<BaseHashTable> table;
  std::unique_ptr<PublicationBacking> backing;
  std::vector<BmStoredRows> pending;
  std::optional<BmStoredRows> restored;
  bool consumeRestoredOnFinish{false};
  bool isTerminalRound{false};
};

/// Lightweight 5-state bridge coordinating serial BM hash join build and probe
/// execution.
class BmHashJoinBridge final : public exec::JoinBridge {
 public:
  enum class State {
    kIdle,
    kPublished,
    kRestoring,
    kFinished,
    kCancelled,
  };

  struct AcquireResult {
    bool finished{false};
    std::shared_ptr<BmPublication> publication;
  };

  struct RestoreInput {
    bool noMore{false};
    std::optional<BmRestoreItem> item;
  };

  BmHashJoinBridge();
  ~BmHashJoinBridge() override;

  void start() override;
  void cancel() override;

  void addBuilder();
  uint32_t numBuilders() const;
  State state() const;

  std::optional<AcquireResult> acquirePublication(ContinueFuture* future);
  std::optional<RestoreInput> restoreInputOrFuture(ContinueFuture* future);

  /// Finishes the active published round. Callers must release their table_
  /// reference (e.g. via resetProbeRoundState()) before calling.
  void finishRound(std::shared_ptr<BmPublication>&& probePublication);

  void publishEarlyTermination(
      BmPublicationMetadata metadata,
      BuildNullSummary summary);

  void publishResident(
      BmPublicationMetadata metadata,
      BuildNullSummary summary,
      std::shared_ptr<BaseHashTable> table,
      std::unique_ptr<PublicationBacking> backing);

  void publishRouteOnly(
      BmPublicationMetadata metadata,
      BuildNullSummary summary,
      std::vector<BmRestoreItem> rootItems);

  void publishProbeTable(
      const BmStoredRows& expectedParent,
      BmPublicationMetadata metadata,
      BuildNullSummary summary,
      std::shared_ptr<BaseHashTable> table,
      std::unique_ptr<PublicationBacking> backing);

  /// Commits a repartition storage replacement and publishes a route-only round
  /// for the newly created child partitions. Returns false if cancelled before
  /// committing; throws without mutating bridge state if commitStorage throws.
  bool commitRepartitionRoute(
      const BmStoredRows& expectedParent,
      BmPublicationMetadata metadata,
      BuildNullSummary summary,
      std::vector<BmRestoreItem> children,
      const std::function<void()>& commitStorage);

  /// Commits a range-split storage replacement and splices the returned ranges
  /// at the front of the restore queue. Returns false if cancelled before
  /// committing; throws without mutating bridge state if commitStorage throws.
  bool commitRanges(
      const BmStoredRows& expectedParent,
      std::vector<BmRestoreItem> ranges,
      const std::function<void()>& commitStorage);

 private:
  State state_{State::kIdle};
  std::list<BmRestoreItem> restoreQueue_;
  std::optional<BmRestoreItem> activeRestore_;
  std::shared_ptr<BmPublication> activePublication_;
  std::vector<ContinuePromise> probePromises_;
  std::vector<ContinuePromise> buildPromises_;
  uint32_t numBuilders_{0};
};

} // namespace bytedance::bolt::exec::bm
