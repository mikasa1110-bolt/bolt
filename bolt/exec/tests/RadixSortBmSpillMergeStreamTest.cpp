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

#include "bolt/exec/tests/RadixSortBmSpillTestBase.h"

namespace bytedance::bolt::exec::radixsort::test {
namespace {

using CompressionKind = memory::bm::compress::CompressionKind;

class RadixSortBmSpillMergeStreamTest : public RadixSortBmSpillTestBase {
 protected:
  struct Snapshot {
    std::vector<std::string> keys;
    std::vector<std::string> suffixes;
    std::vector<RowVectorPtr> payloads;
  };

  Snapshot collectMergedSnapshot(
      RadixSortMerger& merger,
      const RadixSortSpillSectionMeta& meta,
      const PayloadRowLayout* payloadLayout,
      vector_size_t limit) {
    Snapshot out;
    std::array<const char*, 37> keys;
    std::array<char*, 37> payloads;
    std::array<EncodedKeyView, 37> views;
    auto flush = [&](vector_size_t count) {
      for (vector_size_t i = 0; i < count; ++i) {
        out.keys.emplace_back(keys[i], meta.wireKeyRecordSize);
        if (meta.hasKeyHeap) {
          out.suffixes.emplace_back(views[i].bytes);
        }
        if (meta.hasPayload) {
          RowVectorPtr row;
          PayloadRowReader::gather(
              *payloadLayout, {payloads.data() + i, 1}, verifyPool_.get(), row);
          out.payloads.push_back(std::move(row));
        }
      }
    };
    while (limit > 0) {
      const auto count = merger.collectRows(
          std::min<vector_size_t>(37, limit),
          keys.data(),
          payloads.data(),
          meta.hasKeyHeap ? std::span<EncodedKeyView>(views)
                          : std::span<EncodedKeyView>{},
          flush);
      if (count == 0) {
        break;
      }
      limit -= count;
    }
    return out;
  }

  std::unique_ptr<RadixSortRun> makeRun(int layout, int runIndex = 0) {
    constexpr vector_size_t kRows = 180;
    std::vector<std::optional<int64_t>> keys;
    std::vector<std::optional<std::string>> strKeys;
    std::vector<std::optional<int64_t>> payloadInts;
    std::vector<std::optional<std::string>> payloadStrs;
    keys.reserve(kRows);
    strKeys.reserve(kRows);
    payloadInts.reserve(kRows);
    payloadStrs.reserve(kRows);
    for (vector_size_t r = 0; r < kRows; ++r) {
      const int64_t val =
          (r % 17 == 0) ? (kRows - r) * 4 : (kRows - r) * 4 + runIndex;
      payloadInts.push_back(r * 100 + runIndex);
      payloadStrs.push_back(
          r % 11 == 0
              ? std::nullopt
              : std::optional<std::string>(fmt::format(
                    "pay-{}-{:05d}-{}", runIndex, r, std::string(48, 'p'))));
      if (r % 23 == 0) {
        keys.push_back(std::nullopt);
        strKeys.push_back(std::nullopt);
      } else {
        keys.push_back(val);
        strKeys.push_back(
            fmt::format("key-{:05d}-{}", val, std::string(48, 'k')));
      }
    }
    auto key = layout < 2 ? VectorPtr(makeFlat<int64_t>(BIGINT(), keys))
                          : VectorPtr(makeStrings(strKeys));
    if (layout == 0 || layout == 2) {
      return buildRun({"k"}, {key});
    }
    if (layout == 1) {
      return buildRun(
          {"k", "p"}, {key, makeFlat<int64_t>(BIGINT(), payloadInts)});
    }
    return buildRun(
        {"k", "s", "a"}, {key, makeStrings(payloadStrs), makeArrays(kRows)});
  }

  RadixSortSpillSectionMeta metaFor(const RadixSortRun& run) {
    return RadixSortSpillSectionMeta::create(
        run.storage()->layout(), run.payloadLayout().get());
  }

  template <typename Fn>
  void expectBodySizeMismatch(Fn&& fn, uint64_t actualBytes) {
    try {
      fn();
      FAIL() << "Expected BoltException";
    } catch (const BoltException& e) {
      EXPECT_EQ(e.failingExpression(), "bodyBytes == expectedBodyBytes");
      EXPECT_NE(
          e.message().find(
              fmt::format("({} vs. {})", actualBytes, actualBytes + 1)),
          std::string::npos)
          << e.message();
    }
  }
};

TEST_F(RadixSortBmSpillMergeStreamTest, ValidationAndEmptyRuns) {
  runWithUring([&] {
    auto run = makeRun(0);
    const auto meta = metaFor(*run);
    BOLT_ASSERT_THROW(makeRadixSortBmSpillMergeStream({}, meta, nullptr), "");
    BOLT_ASSERT_THROW(makeRadixSortBmSpillMergeStreams({}, meta, nullptr), "");
    auto dir = exec::test::TempDirectoryPath::create();
    auto bm = makeBm(dir->getPath(), CompressionKind::kNone);
    BOLT_ASSERT_THROW(
        makeRadixSortBmSpillMergeStream({}, meta, bm), "at least one block");
    RadixSortBmSpillRun invalid;
    invalid.blocks.emplace_back();
    BOLT_ASSERT_THROW(makeRadixSortBmSpillMergeStream(invalid, meta, bm), "");
    BOLT_ASSERT_THROW(
        makeRadixSortBmSpillMergeStreams({invalid}, meta, bm), "");
    EXPECT_TRUE(makeRadixSortBmSpillMergeStreams({}, meta, bm).empty());
    EXPECT_TRUE(makeRadixSortBmSpillMergeStreams({{}, {}}, meta, bm).empty());
    auto bmPool = bm->addOperatorPool("validation");
    auto result = RadixSortBmSpillWriter(bm, bmPool, packPool_.get(), 512)
                      .writeRun(*run->storage(), nullptr);
    std::vector<RadixSortBmSpillRun> runs(1);
    runs.push_back(std::move(result.run));
    runs.emplace_back();
    auto streams = makeRadixSortBmSpillMergeStreams(std::move(runs), meta, bm);
    ASSERT_EQ(streams.size(), 1);
    EXPECT_TRUE(streams[0]->hasData());
  });
}

TEST_F(
    RadixSortBmSpillMergeStreamTest,
    SingleAndMultiWayMergeAcrossLayoutsAndCodecs) {
  runWithUring([&] {
    for (auto kind : {CompressionKind::kNone, CompressionKind::kZstdFrame}) {
      for (int layout = 0; layout < 4; ++layout) {
        for (int ways = 1; ways <= 3; ++ways) {
          SCOPED_TRACE(
              fmt::format(
                  "codec={} layout={} ways={}", int(kind), layout, ways));
          auto dir = exec::test::TempDirectoryPath::create();
          auto bm = makeBm(dir->getPath(), kind);
          auto bmPool = bm->addOperatorPool("merge");
          std::vector<std::unique_ptr<RadixSortRun>> runs;
          std::vector<std::unique_ptr<RadixSortMergeStream>> reference;
          std::vector<RadixSortBmSpillRun> spilled;
          size_t totalBlocks = 0;
          for (int i = 0; i < ways; ++i) {
            runs.push_back(makeRun(layout, i));
            auto& run = *runs.back();
            reference.push_back(
                makeRadixSortMemoryRunMergeStream(*run.storage()));
            auto result =
                RadixSortBmSpillWriter(bm, bmPool, packPool_.get(), 512)
                    .writeRun(*run.storage(), run.payloadLayout().get());
            ASSERT_GT(result.run.blocks.size(), 1);
            totalBlocks += result.run.blocks.size();
            spilled.push_back(std::move(result.run));
          }
          const auto meta = metaFor(*runs[0]);
          RadixSortMerger oracle(meta.keyLayout, std::move(reference));
          auto expected = collectMergedSnapshot(
              oracle, meta, runs[0]->payloadLayout().get(), 180 * ways);
          std::vector<std::unique_ptr<RadixSortMergeStream>> streams;
          if (ways == 1) {
            streams.push_back(makeRadixSortBmSpillMergeStream(
                std::move(spilled[0]), meta, bm));
          } else {
            streams =
                makeRadixSortBmSpillMergeStreams(std::move(spilled), meta, bm);
          }
          RadixSortMerger merger(meta.keyLayout, std::move(streams));
          auto actual = collectMergedSnapshot(
              merger, meta, runs[0]->payloadLayout().get(), 180 * ways);
          EXPECT_EQ(actual.keys, expected.keys);
          EXPECT_EQ(actual.suffixes, expected.suffixes);
          ASSERT_EQ(actual.payloads.size(), expected.payloads.size());
          for (size_t i = 0; i < actual.payloads.size(); ++i) {
            EXPECT_TRUE(actual.payloads[i]->equalValueAt(
                expected.payloads[i].get(), 0, 0));
          }
          EXPECT_EQ(actual.keys.size(), 180 * ways);
          EXPECT_EQ(bm->stats().liveBlocks, 0);
          EXPECT_EQ(bmPool->currentBytes(), 0);
          EXPECT_GT(bm->stats().prefetchCount, 0);
          EXPECT_EQ(bm->stats().spillReadCount, totalBlocks);
          EXPECT_EQ(
              merger.getSpillDecompressTime(),
              bm->stats().spillDecompressionTimeUs);
          EXPECT_EQ(
              merger.getSpillReadIOTime(),
              bm->stats().spillReadFutureWaitTimeUs);
        }
      }
    }
  });
}

TEST_F(
    RadixSortBmSpillMergeStreamTest,
    PerBlockReleaseCapsActivePinnedBytesDuringMerge) {
  runWithUring([&] {
    auto dir = exec::test::TempDirectoryPath::create();
    auto bm = makeBm(dir->getPath(), CompressionKind::kNone);
    auto bmPool = bm->addOperatorPool("release");
    auto run = makeRun(3);
    auto result = RadixSortBmSpillWriter(bm, bmPool, packPool_.get(), 512)
                      .writeRun(*run->storage(), run->payloadLayout().get());
    ASSERT_GE(result.run.blocks.size(), 5);
    size_t remaining = result.run.blocks.size();
    uint64_t maxBlockSize = 0;
    for (const auto& block : result.run.blocks) {
      maxBlockSize = std::max<uint64_t>(maxBlockSize, block.handle->size());
    }
    auto stream = makeRadixSortBmSpillMergeStream(
        std::move(result.run), metaFor(*run), bm);
    size_t rows = 0;
    while (stream->hasData()) {
      EXPECT_EQ(bm->stats().liveBlocks, remaining);
      EXPECT_LE(bm->stats().pinnedResidentBytes, maxBlockSize);
      EXPECT_EQ(bm->stats().unpinnedResidentBytes, 0);
      ++rows;
      if (!stream->tryAdvance()) {
        stream->advanceAfterFlush();
        EXPECT_EQ(bm->stats().liveBlocks, --remaining);
      }
    }
    EXPECT_EQ(rows, run->storage()->size());
    EXPECT_EQ(bm->stats().liveBlocks, 0);
    EXPECT_EQ(bm->stats().pinnedResidentBytes, 0);
    EXPECT_EQ(bm->stats().spilledBytes, 0);
    EXPECT_EQ(bmPool->currentBytes(), 0);
  });
}

TEST_F(RadixSortBmSpillMergeStreamTest, EarlyExitDropsPrefetchedBlocksCleanly) {
  runWithUring([&] {
    auto dir = exec::test::TempDirectoryPath::create();
    auto bm = makeBm(dir->getPath(), CompressionKind::kZstdFrame);
    auto bmPool = bm->addOperatorPool("early-exit");
    auto run = makeRun(3);
    std::vector<RadixSortBmSpillRun> runs;
    for (int i = 0; i < 4; ++i) {
      auto result = RadixSortBmSpillWriter(bm, bmPool, packPool_.get(), 2048)
                        .writeRun(*run->storage(), run->payloadLayout().get());
      ASSERT_GE(result.run.blocks.size(), 3);
      runs.push_back(std::move(result.run));
    }
    const auto meta = metaFor(*run);
    {
      RadixSortMerger merger(
          meta.keyLayout,
          makeRadixSortBmSpillMergeStreams(std::move(runs), meta, bm));
      auto snapshot =
          collectMergedSnapshot(merger, meta, run->payloadLayout().get(), 5);
      EXPECT_EQ(snapshot.keys.size(), 5);
      EXPECT_GT(bm->stats().prefetchCount, 0);
      EXPECT_GT(bm->stats().spilledBytes + bm->stats().prefetchingBytes, 0);
    }
    EXPECT_EQ(bm->stats().liveBlocks, 0);
    EXPECT_EQ(bm->stats().pinnedResidentBytes, 0);
    EXPECT_EQ(bm->stats().unpinnedResidentBytes, 0);
    EXPECT_EQ(bm->stats().spilledBytes, 0);
    EXPECT_EQ(bm->stats().prefetchingBytes, 0);
    EXPECT_EQ(bmPool->currentBytes(), 0);
    bm.reset();
    EXPECT_FALSE(hasAnyRegularFile(dir->getPath()));
  });
}

TEST_F(
    RadixSortBmSpillMergeStreamTest,
    CorruptBlockFailsCleanlyWithoutLeakingPinnedBlock) {
  runWithUring([&] {
    auto dir = exec::test::TempDirectoryPath::create();
    auto bm = makeBm(dir->getPath(), CompressionKind::kZstdFrame);
    auto bmPool = bm->addOperatorPool("corrupt");
    auto run = makeRun(3);
    auto result = RadixSortBmSpillWriter(bm, bmPool, packPool_.get(), 512)
                      .writeRun(*run->storage(), run->payloadLayout().get());
    ASSERT_GE(result.run.blocks.size(), 3);
    const auto firstRows = result.run.blocks[0].size.rowCount;
    const auto corruptBlockBytes = result.run.blocks[1].handle->size();
    ++result.run.blocks[1].size.payloadHeapBytes;
    auto stream = makeRadixSortBmSpillMergeStream(
        std::move(result.run), metaFor(*run), bm);
    ASSERT_TRUE(stream->hasData());
    for (uint64_t i = 1; i < firstRows; ++i) {
      ASSERT_TRUE(stream->tryAdvance());
    }
    EXPECT_FALSE(stream->tryAdvance());
    expectBodySizeMismatch(
        [&] { stream->advanceAfterFlush(); }, corruptBlockBytes);
    EXPECT_EQ(bm->stats().pinnedResidentBytes, 0);
    EXPECT_FALSE(stream->hasData());
    stream.reset();
    EXPECT_EQ(bm->stats().liveBlocks, 0);
    EXPECT_EQ(bm->stats().prefetchingBytes, 0);
    EXPECT_EQ(bmPool->currentBytes(), 0);
  });
}

TEST_F(
    RadixSortBmSpillMergeStreamTest,
    InitFailureDrainsRemainingRunsBeforeDroppingLastBufferManager) {
  runWithUring([&] {
    for (const auto& [numRuns, corruptRunIndex] :
         std::array<std::pair<int, int>, 2>{{{2, 0}, {3, 1}}}) {
      SCOPED_TRACE(
          fmt::format(
              "numRuns={} corruptRunIndex={}", numRuns, corruptRunIndex));
      auto dir = exec::test::TempDirectoryPath::create();
      auto bm = makeBm(dir->getPath(), CompressionKind::kZstdFrame);
      auto bmPool = bm->addOperatorPool("init-fail");
      auto run = makeRun(3);
      std::vector<RadixSortBmSpillRun> runs;
      runs.reserve(numRuns);
      for (int i = 0; i < numRuns; ++i) {
        auto result =
            RadixSortBmSpillWriter(bm, bmPool, packPool_.get(), 512)
                .writeRun(*run->storage(), run->payloadLayout().get());
        ASSERT_GE(result.run.blocks.size(), 2);
        runs.push_back(std::move(result.run));
      }
      const auto corruptBlockBytes =
          runs[corruptRunIndex].blocks[0].handle->size();
      ++runs[corruptRunIndex].blocks[0].size.payloadHeapBytes;
      std::weak_ptr<memory::bm::BufferManager> weakBm = bm;
      ASSERT_EQ(bm.use_count(), 1);
      expectBodySizeMismatch(
          [&] {
            makeRadixSortBmSpillMergeStreams(
                std::move(runs), metaFor(*run), std::move(bm));
          },
          corruptBlockBytes);
      EXPECT_TRUE(weakBm.expired());
      EXPECT_EQ(bmPool->currentBytes(), 0);
      bmPool.reset();
      EXPECT_FALSE(hasAnyRegularFile(dir->getPath()));
    }
  });
}

TEST_F(
    RadixSortBmSpillMergeStreamTest,
    PrefetchesNextBlockBeforePinAndReleasesCleanly) {
  runWithUring([&] {
    auto dir = exec::test::TempDirectoryPath::create();
    auto bm = makeBm(dir->getPath(), CompressionKind::kZstdFrame);
    auto bmPool = bm->addOperatorPool("prefetch-before-pin");
    auto run = makeRun(3);
    std::vector<RadixSortBmSpillRun> runs;
    size_t totalBlocks = 0;
    uint64_t expectedInitialPinnedBytes = 0;
    uint64_t expectedInitialPrefetchBytes = 0;
    for (int i = 0; i < 2; ++i) {
      auto result = RadixSortBmSpillWriter(bm, bmPool, packPool_.get(), 512)
                        .writeRun(*run->storage(), run->payloadLayout().get());
      ASSERT_GE(result.run.blocks.size(), 4u);
      totalBlocks += result.run.blocks.size();
      expectedInitialPinnedBytes += result.run.blocks[0].handle->size();
      expectedInitialPrefetchBytes += result.run.blocks[1].handle->size();
      runs.push_back(std::move(result.run));
    }
    const auto meta = metaFor(*run);
    auto streams = makeRadixSortBmSpillMergeStreams(std::move(runs), meta, bm);
    ASSERT_EQ(2u, streams.size());
    // 1 startup Prefetch for block 0 of all runs + 1 lookahead Prefetch per
    // stream issued before Pin(block 0), capping lookahead at exactly 1 block
    // per stream.
    EXPECT_EQ(3u, bm->stats().prefetchCount);
    EXPECT_EQ(expectedInitialPinnedBytes, bm->stats().pinnedResidentBytes);
    EXPECT_EQ(expectedInitialPrefetchBytes, bm->stats().prefetchingBytes);

    RadixSortMerger merger(meta.keyLayout, std::move(streams));
    auto snapshot = collectMergedSnapshot(
        merger, meta, run->payloadLayout().get(), 180 * 2);
    EXPECT_EQ(snapshot.keys.size(), 360u);
    EXPECT_EQ(bm->stats().spillReadCount, totalBlocks);
    EXPECT_EQ(bm->stats().liveBlocks, 0u);
    EXPECT_EQ(bm->stats().prefetchingBytes, 0u);
    EXPECT_EQ(bm->stats().pinnedResidentBytes, 0u);
    EXPECT_EQ(bmPool->currentBytes(), 0);
  });
}

} // namespace
} // namespace bytedance::bolt::exec::radixsort::test
