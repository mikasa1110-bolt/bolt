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

#include "bolt/exec/bm/BmHashJoinBridge.h"

#include <algorithm>

#include "bolt/exec/HashTable.h"

namespace bytedance::bolt::exec::bm {
namespace {

std::vector<ContinuePromise> mergePromises(
    std::vector<ContinuePromise> first,
    std::vector<ContinuePromise> second) {
  if (first.empty()) {
    return second;
  }
  if (second.empty()) {
    return first;
  }
  first.reserve(first.size() + second.size());
  for (auto& promise : second) {
    first.push_back(std::move(promise));
  }
  return first;
}

} // namespace

std::optional<BmSiblingStats> computeBmSiblingStats(
    const std::vector<BmStoredRows>& partitions) {
  std::optional<BmSiblingStats> stats;
  std::vector<uint64_t> bucketRows;
  std::vector<uint64_t> bucketBytes;
  for (const auto& partition : partitions) {
    if (partition.numRows() == 0) {
      continue;
    }
    const auto range = toHashBitRange(partition.partitionBits());
    if (!stats.has_value()) {
      const auto numPartitions = static_cast<size_t>(range.numPartitions());
      bucketRows.assign(numPartitions, 0);
      bucketBytes.assign(numPartitions, 0);
      stats = BmSiblingStats{
          .partitionBits = range,
          .totalRows = 0,
          .totalLogicalBytes = 0,
      };
    } else {
      BOLT_CHECK(
          stats->partitionBits == range,
          "BM sibling partitions must share the same hash bit range");
    }
    const auto partId = static_cast<size_t>(partition.partition());
    BOLT_CHECK_LT(
        partId,
        bucketRows.size(),
        "BM sibling partition id out of range for hash bit range");
    bucketRows[partId] = checkedPlus<uint64_t>(
        bucketRows[partId], partition.numRows(), "BM sibling bucket rows");
    bucketBytes[partId] = checkedPlus<uint64_t>(
        bucketBytes[partId],
        partition.logicalBytes(),
        "BM sibling bucket logical bytes");
    stats->totalRows = checkedPlus<uint64_t>(
        stats->totalRows, partition.numRows(), "BM sibling total rows");
    stats->totalLogicalBytes = checkedPlus<uint64_t>(
        stats->totalLogicalBytes,
        partition.logicalBytes(),
        "BM sibling total logical bytes");
  }
  if (!stats.has_value()) {
    return std::nullopt;
  }
  std::sort(bucketRows.begin(), bucketRows.end());
  std::sort(bucketBytes.begin(), bucketBytes.end());
  const size_t medianIdx = (bucketRows.size() - 1) / 2;
  stats->medianRows = bucketRows[medianIdx];
  stats->medianLogicalBytes = bucketBytes[medianIdx];
  return stats;
}

BmPublication::~BmPublication() {
  table.reset();
  if (backing) {
    backing->releaseReadResources();
  }
  // Never consume stored rows implicitly during destruction or cancellation.
  backing.reset();
}

BmHashJoinBridge::BmHashJoinBridge() : JoinBridge(/*isMorselDriven=*/false) {}

BmHashJoinBridge::~BmHashJoinBridge() {
  cancel();
}

void BmHashJoinBridge::start() {
  std::lock_guard<std::mutex> l(mutex_);
  started_ = true;
}

void BmHashJoinBridge::cancel() {
  std::shared_ptr<BmPublication> detachedPublication;
  std::optional<BmRestoreItem> detachedActiveRestore;
  std::list<BmRestoreItem> detachedQueue;
  std::vector<ContinuePromise> toNotify;
  {
    std::lock_guard<std::mutex> l(mutex_);
    if (state_ == State::kFinished || state_ == State::kCancelled) {
      return;
    }
    cancelled_ = true;
    state_ = State::kCancelled;
    detachedPublication = std::move(activePublication_);
    activePublication_.reset();
    detachedActiveRestore = std::move(activeRestore_);
    activeRestore_.reset();
    detachedQueue.splice(detachedQueue.end(), restoreQueue_);
    toNotify =
        mergePromises(std::move(probePromises_), std::move(buildPromises_));
    probePromises_.clear();
    buildPromises_.clear();
  }
  detachedPublication.reset();
  detachedActiveRestore.reset();
  detachedQueue.clear();
  notify(std::move(toNotify));
}

void BmHashJoinBridge::addBuilder() {
  std::lock_guard<std::mutex> l(mutex_);
  ++numBuilders_;
}

uint32_t BmHashJoinBridge::numBuilders() const {
  std::lock_guard<std::mutex> l(const_cast<std::mutex&>(mutex_));
  return numBuilders_;
}

BmHashJoinBridge::State BmHashJoinBridge::state() const {
  std::lock_guard<std::mutex> l(const_cast<std::mutex&>(mutex_));
  return state_;
}

std::optional<BmHashJoinBridge::AcquireResult>
BmHashJoinBridge::acquirePublication(ContinueFuture* future) {
  std::lock_guard<std::mutex> l(mutex_);
  if (state_ == State::kPublished && activePublication_ != nullptr) {
    return AcquireResult{.finished = false, .publication = activePublication_};
  }
  if (state_ == State::kFinished || state_ == State::kCancelled) {
    return AcquireResult{.finished = true, .publication = nullptr};
  }
  BOLT_CHECK_NOT_NULL(future);
  auto [promise, f] =
      makeBoltContinuePromiseContract("BmHashJoinBridge::probe");
  probePromises_.push_back(std::move(promise));
  *future = std::move(f);
  return std::nullopt;
}

std::optional<BmHashJoinBridge::RestoreInput>
BmHashJoinBridge::restoreInputOrFuture(ContinueFuture* future) {
  std::vector<ContinuePromise> toNotify;
  std::optional<RestoreInput> result;
  {
    std::lock_guard<std::mutex> l(mutex_);
    if (state_ == State::kFinished || state_ == State::kCancelled) {
      return RestoreInput{.noMore = true, .item = std::nullopt};
    }
    if (state_ == State::kRestoring && !activeRestore_.has_value()) {
      if (restoreQueue_.empty()) {
        state_ = State::kFinished;
        toNotify = std::move(probePromises_);
        probePromises_.clear();
        result = RestoreInput{.noMore = true, .item = std::nullopt};
      } else {
        auto item = std::move(restoreQueue_.front());
        restoreQueue_.pop_front();
        activeRestore_ = item;
        result = RestoreInput{.noMore = false, .item = std::move(item)};
      }
    } else {
      BOLT_CHECK_NOT_NULL(future);
      auto [promise, f] =
          makeBoltContinuePromiseContract("BmHashJoinBridge::build");
      buildPromises_.push_back(std::move(promise));
      *future = std::move(f);
      return std::nullopt;
    }
  }
  notify(std::move(toNotify));
  return result;
}

void BmHashJoinBridge::finishRound(
    std::shared_ptr<BmPublication>&& probePublication) {
  std::shared_ptr<BmPublication> pub;
  bool cancelled = false;
  {
    std::lock_guard<std::mutex> l(mutex_);
    if (state_ == State::kCancelled) {
      cancelled = true;
      pub = std::move(probePublication);
      probePublication.reset();
    } else {
      BOLT_CHECK(
          state_ == State::kPublished && activePublication_ != nullptr &&
              activePublication_.get() == probePublication.get(),
          "finishRound requires the active published round");
      pub = std::move(activePublication_);
      activePublication_.reset();
      probePublication.reset();
    }
  }
  if (!pub) {
    return;
  }
  if (cancelled || state() == State::kCancelled) {
    pub.reset();
    return;
  }

  BOLT_CHECK_EQ(
      pub.use_count(),
      1,
      "No other references to BmPublication may outlive finishRound");
  if (pub->table != nullptr) {
    BOLT_CHECK_EQ(
        pub->table.use_count(),
        1,
        "Probe must release table_ via resetProbeRoundState() before "
        "finishRound()");
    pub->table.reset();
  }
  if (pub->backing) {
    pub->backing->releaseReadResources();
  }
  if (pub->consumeRestoredOnFinish && pub->restored.has_value()) {
    try {
      pub->restored->consume();
    } catch (...) {
      pub->backing.reset();
      cancel();
      throw;
    }
  }
  pub->backing.reset();

  std::vector<ContinuePromise> toNotify;
  {
    std::lock_guard<std::mutex> l(mutex_);
    if (state_ == State::kCancelled) {
      return;
    }
    if (pub->isTerminalRound || restoreQueue_.empty()) {
      state_ = State::kFinished;
      toNotify =
          mergePromises(std::move(probePromises_), std::move(buildPromises_));
      probePromises_.clear();
      buildPromises_.clear();
    } else {
      state_ = State::kRestoring;
      toNotify = std::move(buildPromises_);
      buildPromises_.clear();
    }
  }
  notify(std::move(toNotify));
}

void BmHashJoinBridge::publishEarlyTermination(
    BmPublicationMetadata metadata,
    BuildNullSummary summary) {
  auto pub = std::make_shared<BmPublication>();
  pub->roundKind = BmRoundKind::kProbeTable;
  pub->metadata = std::move(metadata);
  pub->buildSummary = summary;
  pub->isTerminalRound = true;

  std::vector<ContinuePromise> toNotify;
  {
    std::lock_guard<std::mutex> l(mutex_);
    if (state_ == State::kCancelled) {
      return;
    }
    BOLT_CHECK(
        state_ == State::kIdle, "publishEarlyTermination requires kIdle state");
    activePublication_ = std::move(pub);
    state_ = State::kPublished;
    toNotify = std::move(probePromises_);
    probePromises_.clear();
  }
  notify(std::move(toNotify));
}

void BmHashJoinBridge::publishResident(
    BmPublicationMetadata metadata,
    BuildNullSummary summary,
    std::shared_ptr<BaseHashTable> table,
    std::unique_ptr<PublicationBacking> backing) {
  auto pub = std::make_shared<BmPublication>();
  pub->roundKind = BmRoundKind::kProbeTable;
  pub->metadata = std::move(metadata);
  pub->buildSummary = summary;
  pub->table = std::move(table);
  pub->backing = std::move(backing);
  pub->isTerminalRound = true;

  std::vector<ContinuePromise> toNotify;
  {
    std::lock_guard<std::mutex> l(mutex_);
    if (state_ == State::kCancelled) {
      return;
    }
    BOLT_CHECK(state_ == State::kIdle, "publishResident requires kIdle state");
    activePublication_ = std::move(pub);
    state_ = State::kPublished;
    toNotify = std::move(probePromises_);
    probePromises_.clear();
  }
  notify(std::move(toNotify));
}

void BmHashJoinBridge::publishRouteOnly(
    BmPublicationMetadata metadata,
    BuildNullSummary summary,
    std::vector<BmRestoreItem> rootItems) {
  std::list<BmRestoreItem> rootList;
  std::vector<BmStoredRows> pending;
  pending.reserve(rootItems.size());
  for (auto& item : rootItems) {
    pending.push_back(item.rows);
    rootList.push_back(std::move(item));
  }

  auto pub = std::make_shared<BmPublication>();
  pub->roundKind = BmRoundKind::kRouteOnly;
  pub->metadata = std::move(metadata);
  pub->buildSummary = summary;
  pub->pending = std::move(pending);
  pub->isTerminalRound = false;

  std::vector<ContinuePromise> toNotify;
  {
    std::lock_guard<std::mutex> l(mutex_);
    if (state_ == State::kCancelled) {
      return;
    }
    BOLT_CHECK(state_ == State::kIdle, "publishRouteOnly requires kIdle state");
    BOLT_CHECK(!rootList.empty(), "publishRouteOnly requires root items");
    restoreQueue_.splice(restoreQueue_.end(), rootList);
    activePublication_ = std::move(pub);
    state_ = State::kPublished;
    toNotify = std::move(probePromises_);
    probePromises_.clear();
  }
  notify(std::move(toNotify));
}

void BmHashJoinBridge::publishProbeTable(
    const BmStoredRows& expectedParent,
    BmPublicationMetadata metadata,
    BuildNullSummary summary,
    std::shared_ptr<BaseHashTable> table,
    std::unique_ptr<PublicationBacking> backing) {
  auto pub = std::make_shared<BmPublication>();
  pub->roundKind = BmRoundKind::kProbeTable;
  pub->metadata = std::move(metadata);
  pub->buildSummary = summary;
  pub->table = std::move(table);
  pub->backing = std::move(backing);
  pub->consumeRestoredOnFinish = true;
  pub->isTerminalRound = false;

  std::vector<ContinuePromise> toNotify;
  {
    std::lock_guard<std::mutex> l(mutex_);
    if (state_ == State::kCancelled) {
      return;
    }
    BOLT_CHECK(
        state_ == State::kRestoring && activeRestore_.has_value() &&
            activeRestore_->rows.sameIdentity(expectedParent),
        "publishProbeTable parent mismatch or invalid state");
    pub->restored = std::move(activeRestore_->rows);
    activeRestore_.reset();
    activePublication_ = std::move(pub);
    state_ = State::kPublished;
    toNotify = std::move(probePromises_);
    probePromises_.clear();
  }
  notify(std::move(toNotify));
}

bool BmHashJoinBridge::commitRepartitionRoute(
    const BmStoredRows& expectedParent,
    BmPublicationMetadata metadata,
    BuildNullSummary summary,
    std::vector<BmRestoreItem> children,
    const std::function<void()>& commitStorage) {
  // Pre-allocate before locking or committing storage so the post-commit
  // transition is strictly noexcept.
  std::list<BmRestoreItem> childList;
  std::vector<BmStoredRows> pending;
  pending.reserve(children.size());
  for (auto& child : children) {
    pending.push_back(child.rows);
    childList.push_back(std::move(child));
  }
  BOLT_CHECK(!childList.empty(), "commitRepartitionRoute requires children");

  auto pub = std::make_shared<BmPublication>();
  pub->roundKind = BmRoundKind::kRouteOnly;
  pub->metadata = std::move(metadata);
  pub->buildSummary = summary;
  pub->pending = std::move(pending);
  pub->isTerminalRound = false;

  std::vector<ContinuePromise> toNotify;
  {
    std::lock_guard<std::mutex> l(mutex_);
    if (state_ == State::kCancelled) {
      return false;
    }
    BOLT_CHECK(
        state_ == State::kRestoring && activeRestore_.has_value() &&
            activeRestore_->rows.sameIdentity(expectedParent),
        "commitRepartitionRoute parent mismatch or invalid state");
    pub->restored = activeRestore_->rows;

    commitStorage();

    // Pure noexcept transition after storage commit succeeds.
    restoreQueue_.splice(restoreQueue_.begin(), childList);
    activeRestore_.reset();
    activePublication_ = std::move(pub);
    state_ = State::kPublished;
    toNotify = std::move(probePromises_);
    probePromises_.clear();
  }
  notify(std::move(toNotify));
  return true;
}

bool BmHashJoinBridge::commitRanges(
    const BmStoredRows& expectedParent,
    std::vector<BmRestoreItem> ranges,
    const std::function<void()>& commitStorage) {
  // Pre-allocate before locking or committing storage so the post-commit
  // splice is strictly noexcept.
  std::list<BmRestoreItem> rangeList;
  for (auto& range : ranges) {
    rangeList.push_back(std::move(range));
  }
  BOLT_CHECK(!rangeList.empty(), "commitRanges requires ranges");

  std::lock_guard<std::mutex> l(mutex_);
  if (state_ == State::kCancelled) {
    return false;
  }
  BOLT_CHECK(
      state_ == State::kRestoring && activeRestore_.has_value() &&
          activeRestore_->rows.sameIdentity(expectedParent),
      "commitRanges parent mismatch or invalid state");

  commitStorage();

  // Pure noexcept transition after storage commit succeeds.
  restoreQueue_.splice(restoreQueue_.begin(), rangeList);
  activeRestore_.reset();
  return true;
}

} // namespace bytedance::bolt::exec::bm
