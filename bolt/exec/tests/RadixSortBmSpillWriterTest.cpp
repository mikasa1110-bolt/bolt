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

class RadixSortBmSpillWriterTest : public RadixSortBmSpillTestBase {
 protected:
  void verifyDecodedRunMatchesStorage(
      memory::bm::BufferManager& bm,
      const RadixSortRun& sourceRun,
      RadixSortBmSpillRun& spilledRun,
      uint64_t beginRow,
      bool resetHandleBeforeDecode) {
    const auto* storage = sourceRun.storage();
    ASSERT_NE(storage, nullptr);
    const auto meta = RadixSortSpillSectionMeta::create(
        storage->layout(), sourceRun.payloadLayout().get());
    const CompareFlags cmpFlags{
        .nullsFirst = true,
        .ascending = true,
        .nullHandlingMode = CompareFlags::NullHandlingMode::kNullAsValue};

    uint64_t rowCursor = beginRow;
    for (auto& block : spilledRun.blocks) {
      ASSERT_NE(block.handle, nullptr);
      ASSERT_GT(block.size.rowCount, 0u);
      ASSERT_LE(rowCursor + block.size.rowCount, storage->size());

      const auto blockSize = block.handle->size();
      auto pinned = bm.Pin(block.handle);
      if (resetHandleBeforeDecode) {
        block.handle.reset();
      }
      const auto view = decodeRadixSortBmSpillBlock(
          std::span<char>(pinned.Ptr(), blockSize), block.size, meta);
      ASSERT_NE(view.keyRecordsBegin, nullptr);

      const char* keyHeapCursor = view.keyHeapBegin;
      const char* const keyHeapEnd =
          view.keyHeapBegin + block.size.keyHeapBytes;
      std::vector<char*> origPayloads;
      std::vector<char*> decPayloads;
      for (uint64_t row = 0; row < block.size.rowCount; ++row) {
        const auto range = storage->keyRangeAt(rowCursor + row, 1);
        ASSERT_EQ(range.count, 1);
        const char* origKey = range.data;
        const char* decKey =
            view.keyRecordsBegin + row * meta.wireKeyRecordSize;
        EXPECT_EQ(std::memcmp(decKey, origKey, meta.wireKeyRecordSize), 0);

        if (meta.hasKeyHeap) {
          const auto encodedSize =
              loadUnaligned<uint64_t>(decKey + meta.keySizeOffset);
          ASSERT_EQ(
              encodedSize,
              loadUnaligned<uint64_t>(origKey + meta.keySizeOffset));
          ASSERT_GT(encodedSize, meta.keyHeapOffset);
          const auto suffix = encodedSize - meta.keyHeapOffset;
          ASSERT_LE(keyHeapCursor + suffix, keyHeapEnd);
          EXPECT_EQ(
              std::memcmp(
                  keyHeapCursor,
                  loadCompactPointer(origKey + *meta.keyLayout.dataOffset()),
                  suffix),
              0);
          keyHeapCursor += suffix;
        }
        if (meta.hasPayload) {
          origPayloads.push_back(
              loadCompactPointer(origKey + *meta.keyLayout.payloadOffset()));
          decPayloads.push_back(
              view.payloadFixedBegin + row * meta.payloadFixedSize);
        }
      }
      EXPECT_EQ(keyHeapCursor, keyHeapEnd);

      if (meta.hasPayload) {
        RowVectorPtr expPayload;
        RowVectorPtr actPayload;
        PayloadRowReader::gather(
            *sourceRun.payloadLayout(),
            origPayloads,
            verifyPool_.get(),
            expPayload);
        PayloadRowReader::gather(
            *sourceRun.payloadLayout(),
            decPayloads,
            verifyPool_.get(),
            actPayload);
        ASSERT_EQ(expPayload->size(), block.size.rowCount);
        ASSERT_EQ(actPayload->size(), block.size.rowCount);
        for (uint32_t col = 0; col < expPayload->childrenSize(); ++col) {
          for (vector_size_t row = 0; row < actPayload->size(); ++row) {
            const auto cmp = expPayload->childAt(col)->compare(
                actPayload->childAt(col).get(), row, row, cmpFlags);
            ASSERT_TRUE(cmp.has_value());
            EXPECT_EQ(*cmp, 0);
          }
        }
      }

      rowCursor += block.size.rowCount;
      pinned = memory::bm::BufferHandle{};
      block.handle.reset();
    }
    EXPECT_EQ(rowCursor, storage->size());
  }

  void verifyRunRoundTrip(
      const std::shared_ptr<memory::bm::BufferManager>& bm,
      const std::shared_ptr<memory::MemoryPool>& bmPool,
      const RadixSortRun& sourceRun,
      const RadixSortBmSpillWriter& writer) {
    auto spilled =
        writer.writeRun(*sourceRun.storage(), sourceRun.payloadLayout().get());
    EXPECT_GT(spilled.run.blocks.size(), 1u);
    EXPECT_EQ(spilled.stats.writeCount, spilled.run.blocks.size());
    EXPECT_GT(spilled.stats.physicalBytes, 0u);

    const auto meta = RadixSortSpillSectionMeta::create(
        sourceRun.storage()->layout(), sourceRun.payloadLayout().get());
    const auto fixedPerRow = meta.fixedWireBytesPerRow();
    uint64_t expectedLogicalBytes = 0;
    for (const auto& block : spilled.run.blocks) {
      expectedLogicalBytes += block.size.totalBytes(fixedPerRow);
    }
    EXPECT_EQ(spilled.stats.logicalBytes, expectedLogicalBytes);

    verifyDecodedRunMatchesStorage(
        *bm, sourceRun, spilled.run, /*beginRow=*/0, /*resetHandle=*/true);
    spilled.run.blocks.clear();

    const auto bmStats = bm->stats();
    EXPECT_EQ(bmStats.liveBlocks, 0u);
    EXPECT_EQ(bmStats.spillingBytes, 0u);
    EXPECT_EQ(bmStats.pinnedResidentBytes, 0u);
    EXPECT_EQ(bmStats.unpinnedResidentBytes, 0u);
    EXPECT_EQ(bmStats.spilledBytes, 0u);
    EXPECT_EQ(bmPool->currentBytes(), 0);
  }
};

TEST_F(RadixSortBmSpillWriterTest, ConstructorAndEmptyRunValidation) {
  auto dir = exec::test::TempDirectoryPath::create();
  auto bm =
      makeBm(dir->getPath(), memory::bm::compress::CompressionKind::kNone);
  auto bmPool = bm->addOperatorPool("bm-validation-leaf");

  BOLT_ASSERT_THROW(
      RadixSortBmSpillWriter(nullptr, bmPool, packPool_.get()), "");
  BOLT_ASSERT_THROW(RadixSortBmSpillWriter(bm, nullptr, packPool_.get()), "");
  BOLT_ASSERT_THROW(RadixSortBmSpillWriter(bm, bmPool, nullptr), "");
  BOLT_ASSERT_THROW(
      RadixSortBmSpillWriter(bm, bmPool, packPool_.get(), 0),
      "must exceed record header size");
  BOLT_ASSERT_THROW(
      RadixSortBmSpillWriter(bm, bmPool, packPool_.get(), 32),
      "must exceed record header size");
  BOLT_ASSERT_THROW(
      RadixSortBmSpillWriter(
          bm, bmPool, packPool_.get(), uint64_t{INT32_MAX} + 1),
      "exceeds int32 max");

  auto emptyRun = buildRun({"k"}, {makeFlat<int64_t>(BIGINT(), {})});
  RadixSortBmSpillWriter writer(bm, bmPool, packPool_.get());
  auto emptyRes =
      writer.writeRun(*emptyRun->storage(), emptyRun->payloadLayout().get());
  EXPECT_TRUE(emptyRes.run.blocks.empty());
  EXPECT_EQ(emptyRes.stats.writeCount, 0u);
  EXPECT_EQ(emptyRes.stats.logicalBytes, 0u);
  EXPECT_EQ(emptyRes.serializationTimeUs, 0u);

  auto nonEmptyRun =
      buildRun({"k"}, {makeFlat<int64_t>(BIGINT(), {10, 20, 30})});
  BOLT_ASSERT_THROW(writer.writeRun(*nonEmptyRun->storage(), nullptr, 4), "");
  auto tailRes = writer.writeRun(*nonEmptyRun->storage(), nullptr, 3);
  EXPECT_TRUE(tailRes.run.blocks.empty());
  EXPECT_EQ(tailRes.stats.writeCount, 0u);
  EXPECT_EQ(tailRes.serializationTimeUs, 0u);
}

TEST_F(RadixSortBmSpillWriterTest, WriterIsReusable) {
  runWithUring([&] {
    auto dir = exec::test::TempDirectoryPath::create();
    auto bm = makeBm(
        dir->getPath(), memory::bm::compress::CompressionKind::kZstdFrame);
    auto bmPool = bm->addOperatorPool("bm-reusable-leaf");

    constexpr vector_size_t kRows = 160;
    std::vector<std::optional<int64_t>> intKeys;
    std::vector<std::optional<std::string>> varKeys;
    std::vector<std::optional<std::string>> varPayloads;
    for (vector_size_t r = 0; r < kRows; ++r) {
      intKeys.push_back(kRows - r);
      varKeys.push_back(fmt::format("rk-{:04d}-{}", r, std::string(40, 'k')));
      varPayloads.push_back(
          r % 5 == 0 ? std::nullopt
                     : std::optional<std::string>(fmt::format(
                           "rp-{:04d}-{}", r, std::string(48, 'p'))));
    }
    auto run1 = buildRun({"k"}, {makeFlat<int64_t>(BIGINT(), intKeys)});
    auto run2 = buildRun(
        {"k", "s", "a"},
        {makeStrings(varKeys), makeStrings(varPayloads), makeArrays(kRows)});

    RadixSortBmSpillWriter writer(bm, bmPool, packPool_.get(), 1024);
    verifyRunRoundTrip(bm, bmPool, *run1, writer);
    verifyRunRoundTrip(bm, bmPool, *run2, writer);
  });
}

TEST_F(
    RadixSortBmSpillWriterTest,
    RoundTripsAllLayoutCategoriesUnderZstdAndNone) {
  runWithUring([&] {
    constexpr vector_size_t kRows = 220;
    std::vector<std::optional<int32_t>> i32Keys;
    std::vector<std::optional<int64_t>> i64Keys;
    std::vector<std::optional<std::string>> varKeys;
    std::vector<std::optional<int64_t>> p1;
    std::vector<std::optional<double>> p2;
    std::vector<std::optional<std::string>> varPayloads;
    for (vector_size_t r = 0; r < kRows; ++r) {
      const bool nullKey = (r % 19 == 0);
      i32Keys.push_back(
          nullKey ? std::nullopt : std::optional<int32_t>(kRows - r));
      i64Keys.push_back(
          nullKey ? std::nullopt : std::optional<int64_t>(kRows - r));
      varKeys.push_back(
          nullKey ? std::nullopt
                  : std::optional<std::string>(fmt::format(
                        "vk-{:04d}-{}", r, std::string(40, 'a' + r % 26))));
      p1.push_back(
          r % 13 == 0 ? std::nullopt : std::optional<int64_t>(r * 17 - 3));
      p2.push_back(
          r % 17 == 0 ? std::nullopt : std::optional<double>(r * 0.25));
      if (r % 11 == 0) {
        varPayloads.push_back(std::nullopt);
      } else if (r % 9 == 0) {
        varPayloads.push_back(std::string(""));
      } else if (r % 3 == 0) {
        varPayloads.push_back(fmt::format("in_{}", r));
      } else {
        varPayloads.push_back(fmt::format(
            "non_inline_{:04d}_{}", r, std::string(48, 'A' + r % 26)));
      }
    }

    struct CaseSpec {
      std::unique_ptr<RadixSortRun> run;
      RadixSortKeyLayoutKind layout;
      uint64_t targetBytes;
    };
    std::vector<CaseSpec> cases;
    cases.push_back(
        {buildRun({"k"}, {makeFlat<int32_t>(INTEGER(), i32Keys)}),
         RadixSortKeyLayoutKind::kKeyOnlyFixed8,
         512});
    cases.push_back(
        {buildRun({"k"}, {makeFlat<int64_t>(BIGINT(), i64Keys)}),
         RadixSortKeyLayoutKind::kKeyOnlyFixed16,
         512});
    cases.push_back(
        {buildRun({"k"}, {makeStrings(varKeys)}),
         RadixSortKeyLayoutKind::kKeyOnlyVariable32,
         2048});
    cases.push_back(
        {buildRun(
             {"k", "p1", "p2"},
             {makeFlat<int64_t>(BIGINT(), i64Keys),
              makeFlat<int64_t>(BIGINT(), p1),
              makeFlat<double>(DOUBLE(), p2)}),
         RadixSortKeyLayoutKind::kKeyWithPayloadFixed16,
         1024});
    cases.push_back(
        {buildRun(
             {"k", "s", "a"},
             {makeFlat<int64_t>(BIGINT(), i64Keys),
              makeStrings(varPayloads),
              makeArrays(kRows)}),
         RadixSortKeyLayoutKind::kKeyWithPayloadFixed16,
         2048});
    cases.push_back(
        {buildRun(
             {"k", "s", "a"},
             {makeStrings(varKeys),
              makeStrings(varPayloads),
              makeArrays(kRows)}),
         RadixSortKeyLayoutKind::kKeyWithPayloadVariable32,
         2048});

    constexpr vector_size_t kBigRows = 2500;
    std::vector<std::optional<int64_t>> bigKeys(kBigRows);
    std::vector<std::optional<std::string>> bigPayloads(kBigRows);
    for (vector_size_t r = 0; r < kBigRows; ++r) {
      bigKeys[r] = kBigRows - r;
      bigPayloads[r] = makeIncompressibleBytes(r + 1, 1024);
    }
    auto incompRun = buildRun(
        {"k", "p"},
        {makeFlat<int64_t>(BIGINT(), bigKeys), makeStrings(bigPayloads)});

    for (const auto kind :
         {memory::bm::compress::CompressionKind::kNone,
          memory::bm::compress::CompressionKind::kZstdFrame}) {
      auto dir = exec::test::TempDirectoryPath::create();
      auto bm = makeBm(dir->getPath(), kind);
      auto bmPool = bm->addOperatorPool("bm-roundtrip-leaf");

      for (const auto& c : cases) {
        ASSERT_EQ(c.run->storage()->layout().kind(), c.layout);
        verifyRunRoundTrip(
            bm, bmPool, *c.run, {bm, bmPool, packPool_.get(), c.targetBytes});
      }

      RadixSortBmSpillWriter defaultWriter(
          bm, bmPool, packPool_.get(), kDefaultRadixSortBmSpillBlockSize);
      auto spilled = defaultWriter.writeRun(
          *incompRun->storage(), incompRun->payloadLayout().get());
      ASSERT_EQ(spilled.run.blocks.size(), 3u);
      EXPECT_GT(spilled.serializationTimeUs, 0u);
      if (kind == memory::bm::compress::CompressionKind::kNone) {
        for (const auto& b : spilled.run.blocks) {
          EXPECT_LE(b.handle->size(), kDefaultRadixSortBmSpillBlockSize - 32);
        }
      }
      verifyDecodedRunMatchesStorage(
          *bm, *incompRun, spilled.run, /*beginRow=*/0, /*resetHandle=*/true);
      EXPECT_EQ(bm->stats().liveBlocks, 0u);
    }
  });
}

TEST_F(
    RadixSortBmSpillWriterTest,
    BeginRowSuffixSpillMatchesTailAcrossKeyBlocks) {
  runWithUring([&] {
    auto dir = exec::test::TempDirectoryPath::create();
    auto bm = makeBm(
        dir->getPath(), memory::bm::compress::CompressionKind::kZstdFrame);
    auto bmPool = bm->addOperatorPool("bm-suffix-leaf");

    constexpr vector_size_t kRows = 4500;
    std::vector<std::optional<std::string>> varKeys(kRows);
    std::vector<std::optional<std::string>> varPayloads(kRows);
    for (vector_size_t r = 0; r < kRows; ++r) {
      varKeys[r] = fmt::format("k-{:05d}-{}", kRows - r, std::string(36, 'k'));
      if (r % 7 != 0) {
        varPayloads[r] = fmt::format("p-{:05d}-{}", r, std::string(30, 'p'));
      }
    }
    auto sourceRun = buildRun(
        {"k", "s", "a"},
        {makeStrings(varKeys), makeStrings(varPayloads), makeArrays(kRows)});
    const uint64_t kpb = sourceRun->storage()->keysPerBlock();
    ASSERT_GT(sourceRun->storage()->keyBlocks().size(), 2u);

    RadixSortBmSpillWriter writer(bm, bmPool, packPool_.get(), 16 * 1024);
    for (const uint64_t beginRow : {uint64_t{7}, kpb, kpb + 55}) {
      auto spilled = writer.writeRun(
          *sourceRun->storage(), sourceRun->payloadLayout().get(), beginRow);
      ASSERT_FALSE(spilled.run.blocks.empty());
      EXPECT_EQ(spilled.stats.writeCount, spilled.run.blocks.size());
      verifyDecodedRunMatchesStorage(
          *bm, *sourceRun, spilled.run, beginRow, /*resetHandle=*/false);
    }
    EXPECT_EQ(bm->stats().liveBlocks, 0u);
    EXPECT_EQ(bm->stats().spillingBytes, 0u);
  });
}

TEST_F(RadixSortBmSpillWriterTest, WideRowsAndOver4MiBRow) {
  runWithUring([&] {
    auto dir = exec::test::TempDirectoryPath::create();
    auto bm = makeBm(
        dir->getPath(), memory::bm::compress::CompressionKind::kZstdFrame);
    auto bmPool = bm->addOperatorPool("bm-wide-leaf");

    std::vector<std::optional<int64_t>> keys;
    std::vector<std::optional<std::string>> payloads;
    for (vector_size_t r = 0; r < 11; ++r) {
      keys.push_back(r);
      payloads.push_back(
          r == 5 ? std::string(12 * 1024, 'W') : std::string(64, 'a' + r));
    }
    auto midRun = buildRun(
        {"k", "p"}, {makeFlat<int64_t>(BIGINT(), keys), makeStrings(payloads)});
    auto midSpilled =
        RadixSortBmSpillWriter(bm, bmPool, packPool_.get(), 4096)
            .writeRun(*midRun->storage(), midRun->payloadLayout().get());
    ASSERT_EQ(midSpilled.run.blocks.size(), 3u);
    EXPECT_EQ(midSpilled.run.blocks[0].size.rowCount, 5u);
    EXPECT_EQ(midSpilled.run.blocks[1].size.rowCount, 1u);
    EXPECT_GT(midSpilled.run.blocks[1].handle->size(), 4096u);
    EXPECT_EQ(midSpilled.run.blocks[2].size.rowCount, 5u);
    verifyDecodedRunMatchesStorage(*bm, *midRun, midSpilled.run, 0, true);
    EXPECT_EQ(bm->stats().liveBlocks, 0u);
    EXPECT_FALSE(hasAnyRegularFile(dir->getPath()));

    auto hugeRun = buildRun(
        {"k", "p"},
        {makeFlat<int64_t>(BIGINT(), {42}),
         makeStrings(
             {makeIncompressibleBytes(777, (4ULL << 20) + (512ULL << 10))})});
    auto hugeSpilled =
        RadixSortBmSpillWriter(
            bm, bmPool, packPool_.get(), kDefaultRadixSortBmSpillBlockSize)
            .writeRun(*hugeRun->storage(), hugeRun->payloadLayout().get());
    ASSERT_EQ(hugeSpilled.run.blocks.size(), 1u);
    EXPECT_EQ(hugeSpilled.run.blocks[0].size.rowCount, 1u);
    EXPECT_GT(hugeSpilled.run.blocks[0].handle->size(), 4ULL << 20);
    verifyDecodedRunMatchesStorage(*bm, *hugeRun, hugeSpilled.run, 0, true);
    EXPECT_EQ(bm->stats().liveBlocks, 0u);
    EXPECT_FALSE(hasAnyRegularFile(dir->getPath()));
  });
}

TEST_F(RadixSortBmSpillWriterTest, DecodeRejectsSizeMismatchAndCorruptedHeap) {
  auto run = buildRun(
      {"k", "s"},
      {makeFlat<int64_t>(BIGINT(), {7}),
       makeStrings({std::string("non_inline_string_value")})});
  const auto* storage = run->storage();
  const auto meta = RadixSortSpillSectionMeta::create(
      storage->layout(), run->payloadLayout().get());
  const auto range = storage->keyRangeAt(0, 1);
  const auto batchSize = RadixSortSpillSections::sizeForSerializeRows(
      meta, range.data, 1, std::numeric_limits<uint64_t>::max());
  ASSERT_EQ(batchSize.rowCount, 1u);

  std::vector<char> validBuf(batchSize.totalBytes(meta.fixedWireBytesPerRow()));
  char* keyRecords = validBuf.data();
  char* keyHeapCursor = keyRecords + meta.wireKeyRecordSize;
  char* payloadFixed = keyHeapCursor + batchSize.keyHeapBytes;
  char* payloadHeapCursor = payloadFixed + meta.payloadFixedSize;
  RadixSortSpillSections::copyRowsToSections(
      meta,
      range.data,
      1,
      batchSize.keyHeapBytes,
      batchSize.payloadHeapBytes,
      keyRecords,
      keyHeapCursor,
      payloadFixed,
      payloadHeapCursor);

  {
    auto buf = validBuf;
    auto view = decodeRadixSortBmSpillBlock(buf, batchSize, meta);
    EXPECT_NE(view.keyRecordsBegin, nullptr);
    EXPECT_NE(view.payloadFixedBegin, nullptr);
  }
  {
    auto buf = validBuf;
    buf.pop_back();
    BOLT_ASSERT_THROW(decodeRadixSortBmSpillBlock(buf, batchSize, meta), "");
  }
  {
    auto buf = validBuf;
    const auto opOffset = meta.wireKeyRecordSize + batchSize.keyHeapBytes +
        meta.payloadVariableOps[0].offset;
    uint32_t hugeLen = 1024;
    std::memcpy(buf.data() + opOffset, &hugeLen, sizeof(hugeLen));
    BOLT_ASSERT_THROW(
        decodeRadixSortBmSpillBlock(buf, batchSize, meta),
        "Invalid radix sort spill payload heap");
  }
}

} // namespace
} // namespace bytedance::bolt::exec::radixsort::test
