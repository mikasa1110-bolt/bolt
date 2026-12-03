/*
 * Copyright (c) ByteDance Ltd. and/or its affiliates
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

#include "bolt/exec/radixsort/RadixSortBuffer.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <limits>
#include <optional>
#include <span>
#include <utility>

#include <folly/ScopeGuard.h>

#include "bolt/common/memory/bm/BufferManager.h"
#include "bolt/common/time/Timer.h"
#include "bolt/exec/MemoryReclaimer.h"
#include "bolt/exec/Operator.h"
#include "bolt/exec/Spill.h"

namespace bytedance::bolt::exec::radixsort {

namespace {

std::atomic<uint64_t> nextBmReadPoolId{0};

bool supportsOrderKey(const Type& type) {
  if (!RadixSortKeyCodec::supportsEncodeDecode(type)) {
    return false;
  }
  switch (type.kind()) {
    case TypeKind::UNKNOWN:
      return true;
    case TypeKind::ARRAY:
      return supportsOrderKey(*type.childAt(0));
    case TypeKind::ROW:
      for (uint32_t child = 0; child < type.size(); ++child) {
        if (!supportsOrderKey(*type.childAt(child))) {
          return false;
        }
      }
      return true;
    case TypeKind::MAP:
      return supportsOrderKey(*type.childAt(0)) &&
          supportsOrderKey(*type.childAt(1));
    case TypeKind::VARIANT:
    case TypeKind::OPAQUE:
    case TypeKind::FUNCTION:
      return false;
    default:
      return type.isOrderable();
  }
}

void cleanupSpillFileNoThrow(const std::string& path) noexcept {
  if (path.empty()) {
    return;
  }
  try {
    auto fs = filesystems::getFileSystem(path, nullptr);
    if (fs->exists(path)) {
      fs->remove(path);
    }
  } catch (const std::exception& error) {
    LOG(WARNING) << "Failed to remove radix sort spill file '" << path
                 << "': " << error.what();
  } catch (...) {
    LOG(WARNING) << "Failed to remove radix sort spill file '" << path << "'";
  }
}

void cleanupSpillFilesNoThrow(
    const std::vector<RadixSortSpillFile>& files) noexcept {
  for (const auto& file : files) {
    cleanupSpillFileNoThrow(file.path);
  }
}

void cleanupSpillRunsNoThrow(
    const std::vector<RadixSortSpillRun>& runs) noexcept {
  for (const auto& run : runs) {
    cleanupSpillFilesNoThrow(run.files);
  }
}

template <TypeKind KIND>
uint64_t fixedWidthValueBytes(vector_size_t rows) {
  if constexpr (KIND == TypeKind::UNKNOWN) {
    return 0;
  } else if constexpr (KIND == TypeKind::BOOLEAN) {
    return BaseVector::byteSize<bool>(rows);
  } else if constexpr (TypeTraits<KIND>::isFixedWidth) {
    return checkedByteSize(
        rows, sizeof(typename TypeTraits<KIND>::NativeType), "output value");
  } else {
    BOLT_FAIL("Expected a fixed-width scalar type");
  }
}

uint64_t spillReadBytesPerRun(common::CompressionKind compressionKind) {
  uint64_t bytes = 2 * kRadixSortSpillBufferSize;
  if (compressionKind != common::CompressionKind_NONE) {
    bytes += kRadixSortSpillBufferSize / 10;
  }
  return bytes;
}

uint64_t spillReaderAllocationBytes(
    memory::MemoryPool* pool,
    uint64_t uncompressedSize,
    uint64_t storedSize,
    common::CompressionKind compressionKind,
    bool spillUringEnabled) {
  BOLT_CHECK_GT(uncompressedSize, 0);
  BOLT_CHECK_GT(storedSize, 0);
  const auto allocationBytes = [&](uint64_t size) {
    return pool->preferredSize(checkedByteSum(
        size, AlignedBuffer::kPaddedSize, "spill reader allocation"));
  };
  auto bytes = checkedByteSize(
      spillUringEnabled ? 2 : 1,
      allocationBytes(kRadixSortSpillBufferSize),
      "spill read buffers");
  bytes = checkedByteSum(
      bytes, allocationBytes(uncompressedSize), "spill reader allocation");
  if (compressionKind != common::CompressionKind_NONE) {
    bytes = checkedByteSum(
        bytes, allocationBytes(storedSize), "spill reader allocation");
  }
  return bytes;
}

bool maybeReserve(
    memory::MemoryPool* pool,
    uint64_t bytes,
    tsan_atomic<bool>* nonReclaimableSection) {
  if (nonReclaimableSection == nullptr) {
    return pool->maybeReserve(bytes);
  }
  memory::ReclaimableSectionGuard guard(nonReclaimableSection);
  return pool->maybeReserve(bytes);
}

} // namespace

RadixSortBuffer::FileSpillCore::~FileSpillCore() {
  cleanupSpillRunsNoThrow(runs_);
}

uint64_t RadixSortBuffer::FileSpillCore::mergeReservationBytes() const {
  const auto bytesPerRun = 2 * spillReadBytesPerRun(config_.compressionKind);
  return checkedMultiply<uint64_t>(numRuns(), bytesPerRun).value_or(0);
}

RadixSortBuffer::SpillWriteResult RadixSortBuffer::FileSpillCore::writeRun(
    const RadixSortRun& run,
    uint64_t beginRow,
    bool outputStage) {
  RadixSortSpillWriter writer(
      fmt::format(
          "{}/{}{}",
          config_.getSpillDirPathCb(),
          config_.fileNamePrefix,
          outputStage ? "-output" : ""),
      config_,
      memory::spillMemoryPool(),
      &stats_);
  const auto before = stats_.copy();
  uint64_t elapsedUs = 0;
  std::vector<RadixSortSpillFile> files;
  {
    MicrosecondTimer timer(&elapsedUs);
    files =
        writer.writeRun(*run.storage(), run.payloadLayout().get(), beginRow);
  }
  auto cleanupFiles =
      folly::makeGuard([&] { cleanupSpillFilesNoThrow(files); });
  BOLT_CHECK(!files.empty(), "Radix sort spill run has no files");
  const auto after = stats_.copy();
  const auto ioTimeUs = after.spillFlushTimeUs - before.spillFlushTimeUs +
      after.spillWriteTimeUs - before.spillWriteTimeUs;
  const auto readerBytes = outputStage
      ? spillReaderAllocationBytes(
            pool_,
            writer.firstBlockUncompressedSize(),
            writer.firstBlockStoredSize(),
            config_.compressionKind,
            config_.spillUringEnabled)
      : 0;
  runs_.emplace_back().files.swap(files);
  cleanupFiles.dismiss();
  return {
      .inputBytes = writer.inputBytes(),
      .serializationTimeUs = elapsedUs > ioTimeUs ? elapsedUs - ioTimeUs : 0,
      .readerReservationBytes = readerBytes};
}

std::vector<std::unique_ptr<RadixSortMergeStream>>
RadixSortBuffer::FileSpillCore::openStreams(
    const RadixSortSpillSectionMeta& meta) {
  auto runs = std::exchange(runs_, {});
  auto cleanupUnopened =
      folly::makeGuard([&] { cleanupSpillRunsNoThrow(runs); });
  std::vector<std::unique_ptr<RadixSortMergeStream>> streams;
  // prepareMerge may append the resident run to these streams.
  streams.reserve(runs.size() + 1);
  for (auto& run : runs) {
    // Copy the metadata while the cleanup guard still owns this run's files.
    auto streamMeta = meta;
    streams.push_back(makeRadixSortSpillMergeStream(
        std::move(run),
        std::move(streamMeta),
        pool_,
        config_.spillUringEnabled,
        &readBufferCache_));
  }
  cleanupUnopened.dismiss();
  return streams;
}

RadixSortBuffer::BmSpillCore::BmSpillCore(
    std::shared_ptr<memory::bm::BufferManager> bufferManager,
    folly::Synchronized<common::SpillStats>& stats)
    : bufferManager_(std::move(bufferManager)), stats_(stats) {}

bool RadixSortBuffer::BmSpillCore::reserveMergeMemory(
    bool hasMemoryRun,
    tsan_atomic<bool>* nonReclaimableSection) const {
  if (runs_.empty()) {
    return true;
  }
  uint64_t targetBytes = 0;
  const auto alignment = readPool_->alignment();
  for (const auto& run : runs_) {
    // A stream pins one decoded block at a time. A later wide block can
    // still compete with the resident run after the first block is consumed.
    auto bytes = run.blocks.front().handle->size();
    if (hasMemoryRun) {
      for (const auto& block : run.blocks) {
        bytes = std::max(bytes, block.handle->size());
      }
    }
    targetBytes = checkedByteSum(
        targetBytes, bits::roundUp(bytes, alignment), "BM merge blocks");
  }
  // Disk-only streams can open their first blocks with existing headroom.
  // With a resident run, maybeReserve sets a minimum for later wide blocks.
  if (!hasMemoryRun &&
      static_cast<uint64_t>(readPool_->availableReservation()) >= targetBytes) {
    return true;
  }
  return maybeReserve(readPool_.get(), targetBytes, nonReclaimableSection);
}

RadixSortBuffer::SpillWriteResult RadixSortBuffer::BmSpillCore::writeRun(
    const RadixSortRun& run,
    uint64_t beginRow,
    bool /*outputStage*/) {
  const auto& storage = *run.storage();
  if (!readPool_) {
    readPool_ = bufferManager_->addOperatorPool(fmt::format(
        "bm.{}.radix_sort.{}",
        storage.pool()->name(),
        nextBmReadPoolId.fetch_add(1, std::memory_order_relaxed)));
  }
  RadixSortBmSpillWriter writer(
      bufferManager_, readPool_, memory::spillMemoryPool());
  auto result = writer.writeRun(storage, run.payloadLayout().get(), beginRow);
  BOLT_CHECK(
      !result.run.blocks.empty(), "Radix sort BM spill run has no blocks");
  runs_.push_back(std::move(result.run));
  const auto& stats = result.stats;
  {
    auto locked = stats_.wlock();
    locked->spillWrites += stats.writeCount;
    locked->spilledBytes += stats.physicalBytes;
    locked->spillFlushTimeUs += stats.compressionTimeUs;
    locked->spillWriteTimeUs += stats.writeWaitTimeUs;
  }
  common::updateGlobalSpillWriteStatsBatch(
      stats.writeCount,
      stats.physicalBytes,
      stats.compressionTimeUs,
      stats.writeWaitTimeUs);
  return {
      .inputBytes = stats.logicalBytes,
      .serializationTimeUs = result.serializationTimeUs,
      .readerReservationBytes = 0};
}

std::vector<std::unique_ptr<RadixSortMergeStream>>
RadixSortBuffer::BmSpillCore::openStreams(
    const RadixSortSpillSectionMeta& meta) {
  return makeRadixSortBmSpillMergeStreams(
      std::exchange(runs_, {}), meta, bufferManager_);
}

RadixSortBuffer::RadixSortBuffer(
    const RowTypePtr& inputType,
    const std::vector<column_index_t>& sortColumnIndices,
    const std::vector<CompareFlags>& sortCompareFlags,
    memory::MemoryPool* pool,
    const common::SpillConfig* spillConfig,
    uint64_t spillMemoryThreshold,
    OperatorCtx* operatorCtx,
    tsan_atomic<bool>* nonReclaimableSection,
    std::shared_ptr<memory::bm::BufferManager> bufferManager)
    : inputType_(inputType),
      pool_(pool),
      nonReclaimableSection_(nonReclaimableSection),
      sortCompareFlags_(sortCompareFlags),
      spillConfig_(spillConfig),
      spillMemoryThreshold_(spillMemoryThreshold),
      operatorCtx_(operatorCtx) {
  std::vector<std::string> keyNames;
  std::vector<TypePtr> keyTypes;
  keyNames.reserve(sortColumnIndices.size());
  keyTypes.reserve(sortColumnIndices.size());
  directKeyChannels_.reserve(sortColumnIndices.size());
  bool validKeyChannels = true;
  bool supportedKeyTypes = true;
  std::string unsupportedKeyType;
  for (const auto channel : sortColumnIndices) {
    if (channel >= inputType_->size()) {
      validKeyChannels = false;
      continue;
    }
    const auto& type = inputType_->childAt(channel);
    if (!supportsOrderKey(*type)) {
      supportedKeyTypes = false;
      unsupportedKeyType = type->toString();
    }
    keyNames.push_back(inputType_->nameOf(channel));
    keyTypes.push_back(type);
    directKeyChannels_.emplace_back(channel);
  }
  BOLT_CHECK(validKeyChannels, "RadixSortBuffer key channel is out of range");
  BOLT_CHECK(
      supportedKeyTypes,
      "RadixSortBuffer does not support ORDER BY key type {}",
      unsupportedKeyType);

  keyType_ = ROW(std::move(keyNames), std::move(keyTypes));
  keyMayHaveNulls_.resize(keyType_->size(), 0);
  run_ = makeRun();
  if (spillConfig_ != nullptr) {
    if (bufferManager) {
      spillBackend_.emplace(
          std::in_place_type<BmSpillCore>, std::move(bufferManager), stats_);
    } else {
      spillBackend_.emplace(
          std::in_place_type<FileSpillCore>, *spillConfig_, pool_, stats_);
    }
  }
}

RadixSortBuffer::~RadixSortBuffer() {
  merger_.reset();
  run_.reset();
  releaseBmReadReservation();
  spillBackend_.reset();
  pool_->release();
}

void RadixSortBuffer::addInput(const VectorPtr& input) {
  BOLT_CHECK(!noMoreInput_, "RadixSortBuffer cannot add input after sorting");
  BOLT_CHECK_NOT_NULL(input);
  const auto* rows = input->as<RowVector>();
  BOLT_CHECK_NOT_NULL(rows, "RadixSortBuffer input must be a RowVector");
  ensureInputFits(input);

  run_->append(*rows);
  inputRows_ += input->size();
}

void RadixSortBuffer::noMoreInput() {
  ensureMergeFits();
  if (run_->state() == RadixSortRunState::kBuilding) {
    run_->finalize();
  }
  estimatedOutputRowSize_ = estimateOutputRowSize();
  noMoreInput_ = true;
  if (numSpillRuns() != 0) {
    prepareMerge();
  }
  pool_->release();
}

RowVectorPtr RadixSortBuffer::getOutput(vector_size_t maxOutputRows) {
  BOLT_CHECK(noMoreInput_, "RadixSortBuffer output requires noMoreInput");
  if (outputRows_ == inputRows_) {
    return nullptr;
  }
  BOLT_CHECK_GT(maxOutputRows, 0);
  const auto count = static_cast<vector_size_t>(std::min<uint64_t>(
      inputRows_ - outputRows_, static_cast<uint64_t>(maxOutputRows)));

  RowVectorPtr result;
  ensureOutputFits(count);
  if (merger_ == nullptr) {
    prepareOutputShell(count);
    result = run_->getOutput(count, pool_, output_);
  } else {
    result = getMergedOutput(count);
  }
  if (result != nullptr) {
    outputRows_ += result->size();
    if (outputRows_ == inputRows_) {
      releaseBmReadReservation();
    }
  }
  return result;
}

bool RadixSortBuffer::canReuseOutput(vector_size_t batchSize) const {
  if (output_ == nullptr || output_.use_count() != 1 ||
      !output_->type()->kindEquals(inputType_) ||
      output_->encoding() != VectorEncoding::Simple::ROW ||
      (output_->nulls() != nullptr && !output_->nulls()->isMutable())) {
    return false;
  }

  const auto& projection = run_->projection();
  for (uint32_t channel = 0; channel < output_->childrenSize(); ++channel) {
    const auto& outputChild = output_->childAt(channel);
    const auto& childType = inputType_->childAt(channel);
    if (outputChild == nullptr || !childType->isFixedWidth() ||
        !outputChild->isFlatEncoding()) {
      // Variable-width and complex children may need new backing storage even
      // when the aggregate retained size looks large enough. Count the full
      // estimated output for these cases instead of under-reserving.
      return false;
    }

    const auto& column = projection.columns()[channel];
    const auto& materialized =
        column.source == RadixSortOutputSource::kDecodedKey
        ? run_->decodedKeysOutput_
        : run_->payloadOutput_;
    const auto& child = materialized == nullptr
        ? outputChild
        : materialized->childAt(column.sourceIndex);
    if (merger_ == nullptr) {
      // Direct output shares each materialized child between the run and the
      // RowVector shell. The shell releases this known alias before reuse.
      if (materialized == nullptr || materialized.use_count() != 1 ||
          child != outputChild || child.use_count() != 2) {
        return false;
      }
    } else if (child.use_count() != 1) {
      return false;
    }
    if (!child->isWritable()) {
      return false;
    }

    const auto valueBytes = BOLT_DYNAMIC_SCALAR_TYPE_DISPATCH(
        fixedWidthValueBytes, childType->kind(), batchSize);
    if (valueBytes != 0 &&
        (child->values() == nullptr ||
         child->values()->capacity() < valueBytes)) {
      return false;
    }
    const bool mayHaveNulls =
        column.source == RadixSortOutputSource::kDecodedKey
        ? run_->keyMayHaveNulls()[column.sourceIndex] != 0
        : run_->payloadMayHaveNulls()[column.sourceIndex] != 0;
    if (!mayHaveNulls) {
      continue;
    }
    const auto nullCount = child->getNullCount();
    if (child->nulls() == nullptr ||
        child->nulls()->capacity() < BaseVector::byteSize<bool>(batchSize) ||
        !nullCount.has_value() || *nullCount == 0) {
      // prepareForReuse() drops an all-not-null bitmap. Count output growth
      // unless cached metadata proves that the bitmap survives reuse.
      return false;
    }
  }
  return true;
}

void RadixSortBuffer::prepareOutputShell(vector_size_t outputBatchSize) {
  if (output_ != nullptr && output_.use_count() == 1 &&
      output_->type()->kindEquals(inputType_) &&
      output_->encoding() == VectorEncoding::Simple::ROW) {
    for (auto& child : output_->children()) {
      child.reset();
    }
    VectorPtr output = std::move(output_);
    BaseVector::prepareForReuse(output, outputBatchSize);
    output_ = std::static_pointer_cast<RowVector>(output);
    return;
  }
  output_ = std::make_shared<RowVector>(
      pool_,
      inputType_,
      nullptr,
      outputBatchSize,
      std::vector<VectorPtr>(inputType_->size()));
}

void RadixSortBuffer::prepareMergeOutputVector(vector_size_t outputBatchSize) {
  if (output_ != nullptr) {
    VectorPtr output = std::move(output_);
    BaseVector::prepareForReuse(output, outputBatchSize);
    output_ = std::static_pointer_cast<RowVector>(output);
    for (auto& child : output_->children()) {
      BOLT_CHECK_NOT_NULL(child);
      child->resize(outputBatchSize);
    }
    return;
  }
  output_ = BaseVector::create<RowVector>(inputType_, outputBatchSize, pool_);
}

RowVectorPtr RadixSortBuffer::getMergedOutput(vector_size_t count) {
  const auto begin = std::chrono::steady_clock::now();
  prepareMergeOutputVector(count);
  const auto selectedViews = run_->prepareMergeOutput(*output_);
  auto abortMergeOutput =
      folly::makeGuard([this]() noexcept { run_->abortMergeOutput(); });
  ensureMergeRowPointerBuffers(count);

  auto** rawKeys = mergeKeyRows_->asMutable<const char*>();
  auto** rawPayloads = mergePayloadRows_ == nullptr
      ? nullptr
      : mergePayloadRows_->asMutable<char*>();
  vector_size_t outputOffset = 0;
  const auto outputCount = merger_->collectRows(
      count,
      rawKeys,
      rawPayloads,
      selectedViews,
      [&](vector_size_t segmentSize) {
        BOLT_DCHECK_GT(segmentSize, 0);
        const auto payloads = rawPayloads == nullptr
            ? std::span<char* const>{}
            : std::span<char* const>(rawPayloads, segmentSize);
        std::span<const EncodedKeyView> externalViews;
        if (!selectedViews.empty()) {
          externalViews = selectedViews.first(segmentSize);
        }
        run_->writeMergeOutput(
            std::span<const char* const>(rawKeys, segmentSize),
            payloads,
            externalViews,
            outputOffset,
            *output_);
        outputOffset += segmentSize;
      });
  BOLT_CHECK_EQ(outputCount, count);
  BOLT_CHECK_EQ(outputOffset, count);
  run_->finishMergeOutput(*output_, count);
  abortMergeOutput.dismiss();
  const auto memoryPosition = merger_->memoryPosition();
  if (memoryPosition.has_value() && *memoryPosition == run_->size()) {
    merger_->removeMemory();
    mergeKeyRows_.reset();
    mergePayloadRows_.reset();
    run_->clear();
  }
  outputTimeUs_ += std::chrono::duration_cast<std::chrono::microseconds>(
                       std::chrono::steady_clock::now() - begin)
                       .count();
  return output_;
}

void RadixSortBuffer::ensureMergeRowPointerBuffers(vector_size_t count) {
  const auto bytes = checkedByteSize(
      static_cast<uint64_t>(count), sizeof(char*), "merge pointer scratch");
  if (mergeKeyRows_ == nullptr || !mergeKeyRows_->isMutable() ||
      mergeKeyRows_->capacity() < bytes) {
    mergeKeyRows_ = AlignedBuffer::allocate<const char*>(count, pool_, nullptr);
  } else {
    mergeKeyRows_->setSize(bytes);
  }

  if (run_->payloadLayout() == nullptr) {
    mergePayloadRows_.reset();
    return;
  }
  if (mergePayloadRows_ == nullptr || !mergePayloadRows_->isMutable() ||
      mergePayloadRows_->capacity() < bytes) {
    mergePayloadRows_ = AlignedBuffer::allocate<char*>(count, pool_, nullptr);
  } else {
    mergePayloadRows_->setSize(bytes);
  }
}

std::optional<common::SortStats> RadixSortBuffer::sortStats() const {
  const auto& metrics = run_->metrics();
  common::SortStats stats;
  stats.sortColToRowTimeUs = appendTimeUs_ + metrics.appendTimeUs;
  stats.sortInSortTimeUs = sortTimeUs_ + metrics.sortTimeUs;
  stats.sortOutputTimeUs = outputTimeUs_ + metrics.outputTimeUs;
  return stats;
}

std::optional<common::SpillReadStats> RadixSortBuffer::spillReadStats() const {
  if (merger_ == nullptr) {
    return std::nullopt;
  }
  common::SpillReadStats stats;
  stats.spillReadTimeUs = merger_->getSpillReadTime();
  stats.spillDecompressTimeUs = merger_->getSpillDecompressTime();
  stats.spillReadIOTimeUs = merger_->getSpillReadIOTime();
  return stats;
}

size_t RadixSortBuffer::numInputRows() const {
  return inputRows_;
}

size_t RadixSortBuffer::numOutputRows() const {
  return outputRows_;
}

std::optional<uint64_t> RadixSortBuffer::estimateOutputRowSize() const {
  if (noMoreInput_) {
    return estimatedOutputRowSize_;
  }
  const auto rows = storedRows_ + run_->size();
  const auto bytes = storedBytes_ + run_->estimatedOutputBytes();
  if (rows == 0 || bytes == 0) {
    return std::nullopt;
  }
  return std::max<uint64_t>(bytes / rows, 1);
}

RadixSortBuffer::BmSpillCore* RadixSortBuffer::bmSpillCore() {
  return spillBackend_ ? std::get_if<BmSpillCore>(&*spillBackend_) : nullptr;
}

void RadixSortBuffer::releaseBmReadReservation() {
  if (auto* bm = bmSpillCore(); bm && bm->readPool()) {
    bm->readPool()->release();
  }
}

void RadixSortBuffer::ensureMergeFits() {
  if (!spillBackend_) {
    return;
  }
  if (auto* bm = bmSpillCore()) {
    if (bm->numRuns() == 0) {
      return;
    }
    // Return unused sort memory before reserving on the sibling BM leaf.
    pool_->release();
    if (run_->size() != 0) {
      const bool reserved = bm->reserveMergeMemory(
          /*hasMemoryRun=*/true, nonReclaimableSection_);
      // Arbitration may already have spilled the resident run. Its new stream
      // then needs a first block even if the previous reservation succeeded.
      if (run_->size() != 0) {
        if (reserved) {
          return;
        }
        spillBuildingRun();
      }
      pool_->release();
      bm->readPool()->release();
    }
    bm->reserveMergeMemory(/*hasMemoryRun=*/false, nonReclaimableSection_);
    return;
  }
  const auto targetIncrementBytes =
      std::get<FileSpillCore>(*spillBackend_).mergeReservationBytes();
  if (targetIncrementBytes == 0) {
    return;
  }

  const auto availableReservationBytes = static_cast<uint64_t>(
      std::max<int64_t>(pool_->availableReservation(), 0));
  if (availableReservationBytes > targetIncrementBytes) {
    return;
  }

  if (maybeReserve(pool_, targetIncrementBytes, nonReclaimableSection_)) {
    return;
  }

  LOG(WARNING) << "Failed to reserve " << succinctBytes(targetIncrementBytes)
               << " before preparing radix sort merge, spill runs: "
               << numSpillRuns() << ", pool: " << pool_->name()
               << ", usage: " << succinctBytes(pool_->currentBytes())
               << ", reservation: " << succinctBytes(pool_->reservedBytes());
}

void RadixSortBuffer::ensureOutputFits(vector_size_t batchSize) {
  if (batchSize <= 0 || spillConfig_ == nullptr) {
    return;
  }
  const auto retainedBytesBefore = run_->retainedBytes();
  reserveOutputForCurrentState(batchSize);
  // A synchronous reclaim clears the resident run and may change the output
  // path and scratch requirements. Recompute once in that case.
  if (run_->retainedBytes() != retainedBytesBefore) {
    reserveOutputForCurrentState(batchSize);
  }
  // Admission must finish before initializing a pending reader because it may
  // synchronously reclaim this buffer and replace the in-memory stream.
  if (FOLLY_UNLIKELY(pendingSpillReaderBytes_.has_value())) {
    finishPendingOutputSpill();
  }
}

uint64_t RadixSortBuffer::OutputAdmissionEstimate::total() const {
  const auto paddedOutputGrowth = checkedByteSum(
      outputGrowth, outputGrowth / 5, "padded output allocation");
  return checkedByteSum(paddedOutputGrowth, scratchGrowth, "output admission");
}

RadixSortBuffer::OutputAdmissionEstimate
RadixSortBuffer::outputAdmissionEstimate(vector_size_t batchSize) {
  const auto rowSize = estimateOutputRowSize();
  if (!rowSize.has_value()) {
    return {};
  }

  const auto rows = static_cast<uint64_t>(batchSize);
  const auto outputBytes = checkedByteSize(*rowSize, rows, "output allocation");
  const auto outputGrowth = canReuseOutput(batchSize) ? 0 : outputBytes;

  const auto needsMerge =
      merger_ != nullptr || pendingSpillReaderBytes_.has_value();
  uint64_t scratchGrowth;
  if (!needsMerge) {
    scratchGrowth = run_->directOutputScratchAllocationBytes(batchSize);
  } else {
    scratchGrowth = run_->mergeOutputScratchAllocationBytes(batchSize);
    scratchGrowth = checkedByteSum(
        scratchGrowth,
        bufferAllocationNeed(
            mergeKeyRows_,
            pool_,
            rows,
            sizeof(char*),
            "merge key pointer scratch"),
        "merge output scratch");
    if (run_->payloadLayout() != nullptr) {
      scratchGrowth = checkedByteSum(
          scratchGrowth,
          bufferAllocationNeed(
              mergePayloadRows_,
              pool_,
              rows,
              sizeof(char*),
              "merge payload pointer scratch"),
          "merge output scratch");
    }
  }

  if (FOLLY_UNLIKELY(pendingSpillReaderBytes_.has_value())) {
    scratchGrowth = checkedByteSum(
        scratchGrowth, *pendingSpillReaderBytes_, "merge output scratch");
  }

  return {outputGrowth, scratchGrowth};
}

void RadixSortBuffer::reserveOutputForCurrentState(vector_size_t batchSize) {
  const auto need = outputAdmissionEstimate(batchSize).total();
  if (need == 0) {
    return;
  }

  const auto availableReservationBytes = static_cast<uint64_t>(
      std::max<int64_t>(pool_->availableReservation(), 0));
  if (availableReservationBytes >= need) {
    return;
  }

  if (maybeReserve(pool_, need, nonReclaimableSection_)) {
    return;
  }

  LOG(WARNING) << "Failed to reserve " << succinctBytes(need)
               << " before producing radix sort output, pool: " << pool_->name()
               << ", usage: " << succinctBytes(pool_->currentBytes())
               << ", reservation: " << succinctBytes(pool_->reservedBytes());
}

std::unique_ptr<RadixSortRun> RadixSortBuffer::makeRun() const {
  RadixSortRunOptions options;
  options.initialKeyMayHaveNulls = keyMayHaveNulls_;
  options.initialPayloadMayHaveNulls = payloadMayHaveNulls_;
  options.initialVariableKeysFitRadixPrefix = variableKeysFitRadixPrefix_;
  return RadixSortRun::create(
      pool_,
      inputType_,
      keyType_,
      sortCompareFlags_,
      directKeyChannels_,
      std::move(options));
}

void RadixSortBuffer::ensureInputFits(const VectorPtr& input) {
  if (spillConfig_ == nullptr || run_->size() == 0) {
    return;
  }
  if (testingTriggerSpill()) {
    spill();
    return;
  }
  if (spillMemoryThreshold_ != 0 &&
      pool_->currentBytes() > spillMemoryThreshold_) {
    spill();
    return;
  }

  const auto currentMemoryUsage =
      static_cast<uint64_t>(std::max<int64_t>(pool_->currentBytes(), 0));
  const auto minReservationBytes =
      currentMemoryUsage * spillConfig_->minSpillableReservationPct / 100;
  const auto availableReservationBytes = static_cast<uint64_t>(
      std::max<int64_t>(pool_->availableReservation(), 0));
  const auto flatInputBytes = input->estimateFlatSize();
  const auto retainedBytes =
      static_cast<uint64_t>(std::max<int64_t>(run_->retainedBytes(), 0));
  const auto averageRetainedBytes =
      run_->size() == 0 ? 0 : retainedBytes / run_->size();
  const auto estimatedRunIncrementBytes =
      checkedMultiply<uint64_t>(averageRetainedBytes, input->size())
          .value_or(std::numeric_limits<uint64_t>::max());
  const auto estimatedIncrementalBytes =
      std::max<uint64_t>(flatInputBytes, estimatedRunIncrementBytes);
  if (estimatedIncrementalBytes == 0) {
    return;
  }
  const auto estimatedReservationBytes =
      estimatedIncrementalBytes > std::numeric_limits<uint64_t>::max() / 2
      ? std::numeric_limits<uint64_t>::max()
      : estimatedIncrementalBytes * 2;
  if (availableReservationBytes > minReservationBytes &&
      availableReservationBytes > estimatedReservationBytes) {
    return;
  }

  const auto growthReservationBytes =
      currentMemoryUsage * spillConfig_->spillableReservationGrowthPct / 100;
  const auto targetIncrementBytes =
      std::max(estimatedReservationBytes, growthReservationBytes);
  bool reserved = false;
  if (nonReclaimableSection_ != nullptr) {
    memory::ReclaimableSectionGuard guard(nonReclaimableSection_);
    reserved = pool_->maybeReserve(targetIncrementBytes);
  } else {
    reserved = pool_->maybeReserve(targetIncrementBytes);
  }
  if (reserved) {
    return;
  }
  LOG(WARNING) << "Failed to reserve " << succinctBytes(targetIncrementBytes)
               << " for memory pool " << pool_->name()
               << ", usage: " << succinctBytes(pool_->currentBytes())
               << ", reservation: " << succinctBytes(pool_->reservedBytes())
               << ", spill current radix sort run before adding input";
  spill();
}

void RadixSortBuffer::spill() {
  BOLT_CHECK_NOT_NULL(spillConfig_, "RadixSortBuffer spill requires config");
  if (operatorCtx_ != nullptr &&
      std::holds_alternative<FileSpillCore>(*spillBackend_)) {
    auto* spillConf = const_cast<common::SpillConfig*>(spillConfig_);
    operatorCtx_->adjustSpillCompressionKind(spillConf);
  }
  if (noMoreInput_) {
    spillMemoryRun();
    return;
  }
  spillBuildingRun();
}

size_t RadixSortBuffer::numSpillRuns() const {
  return spillBackend_
      ? std::visit(
            [](const auto& backend) { return backend.numRuns(); },
            *spillBackend_)
      : 0;
}

RadixSortBuffer::SpillWriteResult RadixSortBuffer::writeSpillRun(
    uint64_t beginRow,
    bool outputStage) {
  return std::visit(
      [&](auto& backend) {
        return backend.writeRun(*run_, beginRow, outputStage);
      },
      *spillBackend_);
}

std::vector<std::unique_ptr<RadixSortMergeStream>>
RadixSortBuffer::openSpillStreams() {
  auto meta = RadixSortSpillSectionMeta::create(
      run_->keyLayout(), run_->payloadLayout().get());
  return std::visit(
      [&](auto& backend) { return backend.openStreams(meta); }, *spillBackend_);
}

void RadixSortBuffer::spillBuildingRun() {
  const auto runRows = run_->size();
  if (runRows == 0) {
    return;
  }
  uint64_t totalTimeUs = 0;
  SpillWriteResult write;
  {
    MicrosecondTimer timer(&totalTimeUs);
    run_->finalize();
    const auto metrics = run_->metrics();
    appendTimeUs_ += metrics.appendTimeUs;
    sortTimeUs_ += metrics.sortTimeUs;
    const auto mergeNullability = [](auto& target, const auto& source) {
      if (target.empty()) {
        target = source;
        return;
      }
      for (uint32_t column = 0; column < target.size(); ++column) {
        target[column] |= source[column];
      }
    };
    if (run_->keyCodec_->hasSpecialValues()) {
      auto flags = run_->keyCodec_->specialValueFlags();
      if (spilledSpecialValueFlags_.empty()) {
        spilledSpecialValueFlags_ = std::move(flags);
      } else {
        BOLT_CHECK_EQ(spilledSpecialValueFlags_.size(), flags.size());
        for (uint32_t index = 0; index < flags.size(); ++index) {
          spilledSpecialValueFlags_[index] |= flags[index];
        }
      }
    }
    mergeNullability(keyMayHaveNulls_, run_->keyMayHaveNulls());
    mergeNullability(payloadMayHaveNulls_, run_->payloadMayHaveNulls());
    if (run_->keyLayout().isVariable()) {
      variableKeysFitRadixPrefix_ &= run_->variableKeysFitRadixPrefix();
    }
    const auto runBytes = run_->estimatedOutputBytes();
    storedRows_ += runRows;
    storedBytes_ += runBytes;

    write = writeSpillRun(0, /*outputStage=*/false);
  }
  const auto runSortTimeUs = run_->metrics().sortTimeUs;
  run_->clear();
  run_ = makeRun();

  bool firstSpilledPartition;
  {
    auto locked = stats_.wlock();
    firstSpilledPartition = locked->spilledPartitions == 0;
    ++locked->spillRuns;
    locked->spilledInputBytes += write.inputBytes;
    locked->spilledRows += runRows;
    BOLT_CHECK_LE(locked->spilledRows, inputRows_);
    locked->spilledPartitions = 1;
    locked->spillSortTimeUs += runSortTimeUs;
    locked->spillSerializationTimeUs += write.serializationTimeUs;
    locked->spillTotalTimeUs += totalTimeUs;
  }
  common::updateGlobalSpillMemoryBytes(write.inputBytes);
  common::updateGlobalSpillAppendStats(runRows, write.serializationTimeUs);
  if (firstSpilledPartition) {
    common::incrementGlobalSpilledPartitionStats();
  }
  common::updateGlobalSpillSortTime(runSortTimeUs);
  common::updateGlobalSpillTotalTime(totalTimeUs);
}

void RadixSortBuffer::spillMemoryRun() {
  BOLT_CHECK(noMoreInput_, "Radix memory spill requires noMoreInput");
  if (run_->retainedBytes() == 0) {
    releaseBmReadReservation();
    pool_->release();
    return;
  }
  std::optional<memory::NonReclaimableSectionGuard> nonReclaimableGuard;
  if (nonReclaimableSection_ != nullptr) {
    nonReclaimableGuard.emplace(nonReclaimableSection_);
  }

  const auto end = run_->size();
  uint64_t begin;
  if (merger_ == nullptr) {
    begin = run_->outputPosition();
  } else {
    const auto memoryPosition = merger_->memoryPosition();
    BOLT_CHECK(memoryPosition.has_value(), "Missing radix memory merge stream");
    begin = *memoryPosition;
  }
  BOLT_CHECK_LE(begin, end);
  BOLT_CHECK_LT(begin, end, "Radix memory spill has no remaining rows");

  uint64_t totalTimeUs = 0;
  SpillWriteResult write;
  {
    MicrosecondTimer timer(&totalTimeUs);
    write = writeSpillRun(begin, /*outputStage=*/true);
  }
  const auto spilledRows = end - begin;
  if (merger_ != nullptr) {
    merger_->detachMemoryStream();
  }
  mergeKeyRows_.reset();
  mergePayloadRows_.reset();
  output_.reset();
  run_->clear();
  pendingSpillReaderBytes_ = write.readerReservationBytes;

  bool firstSpilledPartition;
  {
    auto locked = stats_.wlock();
    firstSpilledPartition = locked->spilledPartitions == 0;
    ++locked->spillRuns;
    locked->spilledInputBytes += write.inputBytes;
    locked->spilledRows += spilledRows;
    BOLT_CHECK_LE(locked->spilledRows, inputRows_);
    locked->spilledPartitions = 1;
    locked->spillSerializationTimeUs += write.serializationTimeUs;
    locked->spillTotalTimeUs += totalTimeUs;
  }
  common::updateGlobalSpillAppendStats(spilledRows, write.serializationTimeUs);
  common::updateGlobalSpillMemoryBytes(write.inputBytes);
  if (firstSpilledPartition) {
    common::incrementGlobalSpilledPartitionStats();
  }
  common::updateGlobalSpillTotalTime(totalTimeUs);
  pool_->release();
}

void RadixSortBuffer::finishPendingOutputSpill() {
  BOLT_DCHECK(pendingSpillReaderBytes_.has_value());
  try {
    if (auto* bm = bmSpillCore()) {
      bm->reserveMergeMemory(/*hasMemoryRun=*/false, nonReclaimableSection_);
    }
    if (merger_ == nullptr) {
      prepareMerge();
    } else {
      auto streams = openSpillStreams();
      BOLT_CHECK_EQ(streams.size(), 1);
      merger_->finishMemoryReplacement(std::move(streams.front()));
    }
    pendingSpillReaderBytes_.reset();
  } catch (...) {
    pendingSpillReaderBytes_.reset();
    merger_.reset();
    throw;
  }
}

void RadixSortBuffer::prepareMerge() {
  auto streams = openSpillStreams();
  std::optional<size_t> memoryIndex;
  if (run_->size() > 0) {
    memoryIndex = streams.size();
    streams.push_back(makeRadixSortMemoryRunMergeStream(*run_->storage()));
  }
  const RadixSortKeyCodec* mergeKeyCodec = nullptr;
  if (!spilledSpecialValueFlags_.empty()) {
    run_->keyCodec_->mergeSpecialValueFlags(spilledSpecialValueFlags_);
    mergeKeyCodec = run_->keyCodec_.get();
  } else if (run_->keyCodec_->hasSpecialValues()) {
    mergeKeyCodec = run_->keyCodec_.get();
  }
  if (mergeKeyCodec != nullptr) {
    mergeKeyCodec->prepareSpecialComparators();
  }
  merger_ = std::make_unique<RadixSortMerger>(
      run_->keyLayout(), std::move(streams), memoryIndex, mergeKeyCodec);
}

} // namespace bytedance::bolt::exec::radixsort
