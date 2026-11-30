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

#pragma once

#include <fmt/format.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "bolt/common/base/Exceptions.h"
#include "bolt/common/base/tests/GTestUtils.h"
#include "bolt/common/file/FileSystems.h"
#include "bolt/common/memory/Memory.h"
#include "bolt/common/memory/bm/BufferManager.h"
#include "bolt/common/memory/bm/compress/CompressionConfig.h"
#include "bolt/exec/radixsort/PayloadRow.h"
#include "bolt/exec/radixsort/RadixSortRun.h"
#include "bolt/exec/radixsort/RadixSortSpill.h"
#include "bolt/exec/tests/utils/TempDirectoryPath.h"
#include "bolt/vector/ComplexVector.h"
#include "bolt/vector/FlatVector.h"

namespace bytedance::bolt::exec::radixsort::test {

inline uint64_t splitMix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline std::string makeIncompressibleBytes(uint64_t seed, size_t size) {
  std::string out(size, '\0');
  for (size_t offset = 0; offset < size;) {
    const uint64_t word = splitMix64(seed + offset);
    const size_t chunk = std::min(sizeof(word), size - offset);
    std::memcpy(out.data() + offset, &word, chunk);
    offset += chunk;
  }
  return out;
}

inline bool hasAnyRegularFile(const std::string& directory) {
  if (!std::filesystem::exists(directory)) {
    return false;
  }
  for (const auto& entry :
       std::filesystem::recursive_directory_iterator(directory)) {
    if (entry.is_regular_file()) {
      return true;
    }
  }
  return false;
}

// Note: ASSERT_* / GTEST_SKIP() inside `fn` only return from the lambda; keep
// the entire test body inside runWithUring(...) with nothing trailing it.
template <typename Fn>
inline void runWithUring(Fn&& fn) {
#ifndef IO_URING_SUPPORTED
  GTEST_SKIP() << "Requires IO_URING_SUPPORTED";
#else
  try {
    fn();
  } catch (const std::exception& e) {
    const std::string msg = e.what();
    if (msg.find("io_uring_queue_init failed") != std::string::npos ||
        msg.find("IO_URING_SUPPORTED") != std::string::npos) {
      GTEST_SKIP() << "io_uring unavailable: " << msg;
    }
    throw;
  }
#endif
}

class RadixSortBmSpillTestBase : public testing::Test {
 public:
  static void SetUpTestSuite() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
    filesystems::registerLocalFileSystem();
  }

 protected:
  void SetUp() override {
    bmRootPool_ = manager_.addRootPool(
        "bm-radix-test-root",
        memory::kMaxMemory,
        memory::MemoryReclaimer::create());
    opRootPool_ = manager_.addRootPool("radix-test-op-root");
    runPool_ = opRootPool_->addLeafChild("radix-test-run");
    packPool_ = opRootPool_->addLeafChild("radix-test-pack");
    verifyPool_ = opRootPool_->addLeafChild("radix-test-verify");
  }

  std::shared_ptr<memory::bm::BufferManager> makeBm(
      const std::string& dir,
      memory::bm::compress::CompressionKind kind,
      const std::string& poolName = "bm-radix-test") {
    memory::bm::BufferManagerConfig cfg;
    cfg.poolName = poolName;
    cfg.maxReclaimWriteInflight = 64;
    auto& fileCfg = cfg.spillStoreConfig.fileAllocatorConfig;
    fileCfg.directory = dir;
    for (int shift = 15; shift <= 22; ++shift) {
      fileCfg.bucket_sizes.push_back(1LL << shift);
    }
    fileCfg.file_size_limit_bytes = 64LL << 20;
    fileCfg.max_open_files_per_bucket = 16;
    cfg.spillStoreConfig.compressionConfig.kind = kind;
    cfg.spillStoreConfig.compressionConfig.minCompressBytes = 1;
    return memory::bm::BufferManager::Create(*bmRootPool_, std::move(cfg));
  }

  template <typename T, typename U = T>
  FlatVectorPtr<T> makeFlat(
      const TypePtr& type,
      const std::vector<std::optional<U>>& vals) {
    auto out =
        BaseVector::create<FlatVector<T>>(type, vals.size(), runPool_.get());
    for (vector_size_t row = 0; row < vals.size(); ++row) {
      if (vals[row].has_value()) {
        out->set(row, T(*vals[row]));
      } else {
        out->setNull(row, true);
      }
    }
    return out;
  }

  FlatVectorPtr<StringView> makeStrings(
      const std::vector<std::optional<std::string>>& vals) {
    auto out = BaseVector::create<FlatVector<StringView>>(
        VARCHAR(), vals.size(), runPool_.get());
    for (vector_size_t row = 0; row < vals.size(); ++row) {
      if (vals[row].has_value()) {
        out->set(row, StringView(*vals[row]));
      } else {
        out->setNull(row, true);
      }
    }
    return out;
  }

  ArrayVectorPtr makeArrays(vector_size_t rows) {
    auto offBuf = AlignedBuffer::allocate<vector_size_t>(rows, runPool_.get());
    auto szBuf = AlignedBuffer::allocate<vector_size_t>(rows, runPool_.get());
    auto* offs = offBuf->asMutable<vector_size_t>();
    auto* szs = szBuf->asMutable<vector_size_t>();
    std::vector<std::optional<int64_t>> elems;
    vector_size_t off = 0;
    for (vector_size_t r = 0; r < rows; ++r) {
      offs[r] = off;
      szs[r] = (r % 7 == 0) ? 0 : (r % 4) + 1;
      for (vector_size_t i = 0; i < szs[r]; ++i) {
        elems.push_back(
            (r + i) % 5 == 0
                ? std::nullopt
                : std::optional<int64_t>(int64_t{r} * 100 + i - 50));
      }
      off += szs[r];
    }
    auto arrays = std::make_shared<ArrayVector>(
        runPool_.get(),
        ARRAY(BIGINT()),
        nullptr,
        rows,
        std::move(offBuf),
        std::move(szBuf),
        makeFlat<int64_t>(BIGINT(), elems));
    for (vector_size_t r = 3; r < rows; r += 11) {
      arrays->setNull(r, true);
    }
    return arrays;
  }

  std::unique_ptr<RadixSortRun> buildRun(
      std::vector<std::string> names,
      std::vector<VectorPtr> cols,
      const std::vector<column_index_t>& keyChannels = {0}) {
    std::vector<TypePtr> types;
    for (const auto& c : cols) {
      types.push_back(c->type());
    }
    const auto size = cols.empty() ? 0 : cols.front()->size();
    auto rowType = ROW(std::move(names), std::move(types));
    RowVector input(runPool_.get(), rowType, nullptr, size, std::move(cols));
    std::vector<std::string> keyNames;
    std::vector<TypePtr> keyTypes;
    for (const auto ch : keyChannels) {
      keyNames.push_back(rowType->nameOf(ch));
      keyTypes.push_back(rowType->childAt(ch));
    }
    std::vector<CompareFlags> keyFlags(keyChannels.size(), {true, true});
    auto run = RadixSortRun::create(
        runPool_.get(),
        rowType,
        ROW(std::move(keyNames), std::move(keyTypes)),
        keyFlags,
        keyChannels,
        RadixSortRunOptions{});
    run->append(input);
    run->finalize();
    return run;
  }

  memory::MemoryManager manager_;
  std::shared_ptr<memory::MemoryPool> bmRootPool_;
  std::shared_ptr<memory::MemoryPool> opRootPool_;
  std::shared_ptr<memory::MemoryPool> runPool_;
  std::shared_ptr<memory::MemoryPool> packPool_;
  std::shared_ptr<memory::MemoryPool> verifyPool_;
};

} // namespace bytedance::bolt::exec::radixsort::test
