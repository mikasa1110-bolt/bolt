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

#include <fmt/format.h>
#include <folly/init/Init.h>
#include <gflags/gflags.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "bolt/common/base/BitUtil.h"
#include "bolt/common/file/FileSystems.h"
#include "bolt/common/flags/BoltFlags.h"
#include "bolt/common/memory/Memory.h"
#include "bolt/common/memory/MemoryArbitrator.h"
#include "bolt/common/memory/SharedArbitrator.h"
#include "bolt/core/PlanFragment.h"
#include "bolt/core/QueryConfig.h"
#include "bolt/exec/MemoryReclaimer.h"
#include "bolt/exec/Task.h"
#include "bolt/exec/tests/utils/PlanBuilder.h"
#include "bolt/exec/tests/utils/TempDirectoryPath.h"
#include "bolt/functions/prestosql/registration/RegistrationFunctions.h"
#include "bolt/parse/TypeResolver.h"
#include "bolt/serializers/PrestoSerializer.h"
#include "bolt/vector/BaseVector.h"
#include "bolt/vector/ComplexVector.h"
#include "bolt/vector/FlatVector.h"

DEFINE_string(
    bolt_benchmark_bm_hash_join_scenarios,
    "all",
    "Comma-separated scenarios: all,resident,spill,skew");
DEFINE_string(
    bolt_benchmark_bm_hash_join_schemas,
    "all",
    "Comma-separated schemas: all,fixed,fixed_string,complex");
DEFINE_uint64(
    bolt_benchmark_bm_hash_join_build_bytes,
    64ULL << 20,
    "Approximate build-side flat input bytes");
DEFINE_uint64(
    bolt_benchmark_bm_hash_join_probe_bytes,
    16ULL << 20,
    "Approximate probe-side flat input bytes");
DEFINE_uint64(
    bolt_benchmark_bm_hash_join_spill_pool_bytes,
    64ULL << 20,
    "Root memory pool cap for spill scenarios");
DEFINE_uint64(
    bolt_benchmark_bm_hash_join_skew_pool_bytes,
    96ULL << 20,
    "Root memory pool cap for skew spill scenario");
DEFINE_int32(
    bolt_benchmark_bm_hash_join_batch_rows,
    4096,
    "Rows per generated input batch");
DEFINE_uint64(
    bolt_benchmark_bm_hash_join_preferred_output_bytes,
    1ULL << 20,
    "preferred_output_batch_bytes used for both Legacy and BM");
DEFINE_int32(
    bolt_benchmark_bm_hash_join_iterations,
    1,
    "Timed iterations per (scenario, schema, engine) combination");
DEFINE_string(
    bolt_benchmark_bm_hash_join_spill_codec,
    "zstd",
    "Spill compression codec for both Legacy and BM");
DEFINE_string(
    bolt_benchmark_bm_hash_join_engines,
    "all",
    "Comma-separated engines: all,legacy,bm");
DEFINE_string(
    bolt_benchmark_bm_hash_join_join_type,
    "inner",
    "Join type: inner,left,right,full");
DEFINE_bool(
    bolt_benchmark_bm_hash_join_shared_templates,
    false,
    "Use 128 shared random payload template vectors for multi-GiB datasets");
DEFINE_bool(
    bolt_benchmark_bm_hash_join_print_breakdown,
    false,
    "Print bAdd/bFin/pAdd/pOut operator wall ms breakdown");
DEFINE_uint64(
    bolt_benchmark_bm_hash_join_skew_spill_threshold_bytes,
    0,
    "Override join_spill_memory_threshold for skew (0 = 16 MiB for <=256 MiB "
    "cap, else cap/4)");

using namespace bytedance::bolt;
using namespace bytedance::bolt::exec;
using namespace bytedance::bolt::exec::test;

namespace {

enum class Scenario : uint8_t {
  kResident,
  kSpill,
  kSkew,
};

enum class SchemaKind : uint8_t {
  kFixed,
  kFixedString,
  kComplex,
};

enum class Engine : uint8_t {
  kLegacy,
  kBm,
};

const char* scenarioName(Scenario scenario) {
  switch (scenario) {
    case Scenario::kResident:
      return "resident";
    case Scenario::kSpill:
      return "spill";
    case Scenario::kSkew:
      return "skew";
  }
  BOLT_UNREACHABLE();
}

const char* schemaName(SchemaKind schema) {
  switch (schema) {
    case SchemaKind::kFixed:
      return "fixed";
    case SchemaKind::kFixedString:
      return "fixed_string";
    case SchemaKind::kComplex:
      return "complex";
  }
  BOLT_UNREACHABLE();
}

const char* engineName(Engine engine) {
  switch (engine) {
    case Engine::kLegacy:
      return "legacy";
    case Engine::kBm:
      return "bm";
  }
  BOLT_UNREACHABLE();
}

struct Checksum {
  uint64_t rowCount{0};
  uint64_t sumHash{0};
  uint64_t xorHash{0};

  bool operator==(const Checksum& other) const {
    return rowCount == other.rowCount && sumHash == other.sumHash &&
        xorHash == other.xorHash;
  }
};

struct RunMetrics {
  double wallMs{0.0};
  double bAddMs{0.0};
  double bFinMs{0.0};
  double pAddMs{0.0};
  double pOutMs{0.0};
  uint64_t peakMemBytes{0};
  uint64_t buildSpillBytes{0};
  uint64_t buildSpilledRows{0};
  uint64_t probeSpillBytes{0};
  uint64_t probeSpilledRows{0};
  Checksum checksum;
  bool ok{true};
  std::string error;
};

struct Dataset {
  std::vector<RowVectorPtr> leftBatches;
  std::vector<RowVectorPtr> rightBatches;
  std::vector<std::string> leftKeys;
  std::vector<std::string> rightKeys;
  std::vector<std::string> outputLayout;
};

std::string randomLowerString(std::mt19937_64& rng, size_t len) {
  std::string out(len, 'a');
  for (size_t i = 0; i < len; ++i) {
    out[i] = static_cast<char>('a' + (rng() % 26));
  }
  return out;
}

std::unordered_set<std::string> parseListFlag(const std::string& raw) {
  std::unordered_set<std::string> out;
  std::stringstream ss(raw);
  std::string token;
  while (std::getline(ss, token, ',')) {
    if (!token.empty()) {
      out.insert(token);
    }
  }
  return out;
}

core::JoinType parseJoinType(const std::string& raw) {
  if (raw == "inner") {
    return core::JoinType::kInner;
  }
  if (raw == "left") {
    return core::JoinType::kLeft;
  }
  if (raw == "right") {
    return core::JoinType::kRight;
  }
  if (raw == "full") {
    return core::JoinType::kFull;
  }
  BOLT_USER_FAIL(
      "Unsupported join type '{}'; expected inner, left, right, or full", raw);
}

void accumulateChecksumFast(
    const RowVectorPtr& batch,
    Checksum& checksum,
    std::vector<uint64_t>& rowHashes) {
  const auto numRows = batch->size();
  if (numRows == 0) {
    return;
  }
  const auto numCols = batch->childrenSize();
  rowHashes.assign(numRows, 0x9e3779b97f4a7c15ULL);

  for (column_index_t c = 0; c < numCols; ++c) {
    const auto& col = batch->childAt(c);
    const uint64_t colSalt = static_cast<uint64_t>(c) + 0x517cc1b727220a95ULL;
    const uint64_t nullHash = bits::hashMix(0xbf58476d1ce4e5b9ULL ^ c, colSalt);

    if (col->isFlatEncoding() && col->typeKind() == TypeKind::BIGINT) {
      const auto* flat = col->asUnchecked<FlatVector<int64_t>>();
      const auto* raw = flat->rawValues();
      const auto* nulls = flat->rawNulls();
      if (!nulls) {
        for (vector_size_t r = 0; r < numRows; ++r) {
          const uint64_t h =
              bits::hashMix(folly::hasher<int64_t>()(raw[r]), colSalt);
          rowHashes[r] = bits::hashMix(rowHashes[r], h);
        }
      } else {
        for (vector_size_t r = 0; r < numRows; ++r) {
          const uint64_t h = bits::isBitNull(nulls, r)
              ? nullHash
              : bits::hashMix(folly::hasher<int64_t>()(raw[r]), colSalt);
          rowHashes[r] = bits::hashMix(rowHashes[r], h);
        }
      }
    } else if (col->isFlatEncoding() && col->typeKind() == TypeKind::DOUBLE) {
      const auto* flat = col->asUnchecked<FlatVector<double>>();
      const auto* raw = flat->rawValues();
      const auto* nulls = flat->rawNulls();
      for (vector_size_t r = 0; r < numRows; ++r) {
        const uint64_t h = (nulls && bits::isBitNull(nulls, r))
            ? nullHash
            : bits::hashMix(folly::hasher<double>()(raw[r]), colSalt);
        rowHashes[r] = bits::hashMix(rowHashes[r], h);
      }
    } else if (col->isFlatEncoding() && col->typeKind() == TypeKind::VARCHAR) {
      const auto* flat = col->asUnchecked<FlatVector<StringView>>();
      const auto* raw = flat->rawValues();
      const auto* nulls = flat->rawNulls();
      for (vector_size_t r = 0; r < numRows; ++r) {
        const uint64_t h = (nulls && bits::isBitNull(nulls, r))
            ? nullHash
            : bits::hashMix(folly::hasher<StringView>()(raw[r]), colSalt);
        rowHashes[r] = bits::hashMix(rowHashes[r], h);
      }
    } else {
      for (vector_size_t r = 0; r < numRows; ++r) {
        const uint64_t h = col->isNullAt(r)
            ? nullHash
            : bits::hashMix(col->hashValueAt(r), colSalt);
        rowHashes[r] = bits::hashMix(rowHashes[r], h);
      }
    }
  }

  checksum.rowCount += static_cast<uint64_t>(numRows);
  for (vector_size_t r = 0; r < numRows; ++r) {
    checksum.sumHash += rowHashes[r];
    checksum.xorHash ^= rowHashes[r];
  }
}

Dataset generateFixedDataset(
    memory::MemoryPool* pool,
    uint64_t buildBytes,
    uint64_t probeBytes,
    int32_t batchRows,
    bool skewed) {
  // Build row: (rk, r1, r2, r3, r4, r5) ~= 48B flat data.
  // Probe row: (lk, l1, l2) ~= 24B flat data.
  constexpr uint64_t kBuildRowBytes = 48;
  constexpr uint64_t kProbeRowBytes = 24;
  const uint64_t buildRows =
      std::max<uint64_t>(batchRows, buildBytes / kBuildRowBytes);
  const uint64_t probeRows =
      std::max<uint64_t>(batchRows, probeBytes / kProbeRowBytes);
  const uint64_t numBuildKeys = std::max<uint64_t>(100, buildRows / 2);

  std::mt19937_64 rng(skewed ? 0x51e7ULL : 0x1234ULL);
  Dataset ds;
  ds.leftKeys = {"lk"};
  ds.rightKeys = {"rk"};
  ds.outputLayout = {"lk", "l1", "l2", "rk", "r1", "r2", "r3", "r4", "r5"};

  const uint64_t hotRows = skewed ? (buildRows * 60) / 100 : 0;
  uint64_t hotWritten = 0;
  for (uint64_t offset = 0; offset < buildRows; offset += batchRows) {
    const auto n = static_cast<vector_size_t>(
        std::min<uint64_t>(batchRows, buildRows - offset));
    auto rk = BaseVector::create<FlatVector<int64_t>>(BIGINT(), n, pool);
    auto r1 = BaseVector::create<FlatVector<int64_t>>(BIGINT(), n, pool);
    auto r2 = BaseVector::create<FlatVector<int64_t>>(BIGINT(), n, pool);
    auto r3 = BaseVector::create<FlatVector<int64_t>>(BIGINT(), n, pool);
    auto r4 = BaseVector::create<FlatVector<double>>(DOUBLE(), n, pool);
    auto r5 = BaseVector::create<FlatVector<int64_t>>(BIGINT(), n, pool);
    for (vector_size_t i = 0; i < n; ++i) {
      int64_t key = 0;
      if (skewed && hotWritten < hotRows) {
        key = 1;
        ++hotWritten;
      } else {
        key = static_cast<int64_t>(2 + (rng() % numBuildKeys));
      }
      rk->set(i, key);
      if (rng() % 20 == 0) {
        r1->setNull(i, true);
      } else {
        r1->set(i, static_cast<int64_t>(rng()));
      }
      r2->set(i, static_cast<int64_t>(rng()));
      r3->set(i, static_cast<int64_t>(rng()));
      r4->set(i, static_cast<double>(rng() % 1000000) * 0.01);
      r5->set(i, static_cast<int64_t>(rng()));
    }
    ds.rightBatches.push_back(std::make_shared<RowVector>(
        pool,
        ROW({"rk", "r1", "r2", "r3", "r4", "r5"},
            {BIGINT(), BIGINT(), BIGINT(), BIGINT(), DOUBLE(), BIGINT()}),
        nullptr,
        n,
        std::vector<VectorPtr>{rk, r1, r2, r3, r4, r5}));
  }

  // Keep only 2 probe rows matching hot key 1 on skew runs to avoid quadratic
  // join output blow-up while still exercising multi-range match-flag replay.
  uint64_t hotProbeLeft = skewed ? 2 : 0;
  for (uint64_t offset = 0; offset < probeRows; offset += batchRows) {
    const auto n = static_cast<vector_size_t>(
        std::min<uint64_t>(batchRows, probeRows - offset));
    auto lk = BaseVector::create<FlatVector<int64_t>>(BIGINT(), n, pool);
    auto l1 = BaseVector::create<FlatVector<int64_t>>(BIGINT(), n, pool);
    auto l2 = BaseVector::create<FlatVector<int64_t>>(BIGINT(), n, pool);
    for (vector_size_t i = 0; i < n; ++i) {
      int64_t key = 0;
      if (hotProbeLeft > 0) {
        key = 1;
        --hotProbeLeft;
      } else if ((rng() % 100) < 80) {
        key = static_cast<int64_t>(2 + (rng() % numBuildKeys));
      } else {
        key =
            static_cast<int64_t>(numBuildKeys + 1000 + (rng() % numBuildKeys));
      }
      lk->set(i, key);
      if (rng() % 20 == 0) {
        l1->setNull(i, true);
      } else {
        l1->set(i, static_cast<int64_t>(rng()));
      }
      l2->set(i, static_cast<int64_t>(rng()));
    }
    ds.leftBatches.push_back(std::make_shared<RowVector>(
        pool,
        ROW({"lk", "l1", "l2"}, {BIGINT(), BIGINT(), BIGINT()}),
        nullptr,
        n,
        std::vector<VectorPtr>{lk, l1, l2}));
  }
  return ds;
}

Dataset generateFixedStringDataset(
    memory::MemoryPool* pool,
    uint64_t buildBytes,
    uint64_t probeBytes,
    int32_t batchRows) {
  // Build row: (rk1 BIGINT, rk2 VARCHAR 1..64B, r1 BIGINT, r2 VARCHAR 64..128B)
  // ~= 160B flat data. Probe row: (lk1 BIGINT, lk2 VARCHAR 1..64B, l1 BIGINT)
  // ~= 56B flat data. Random per-row a-z strings avoid unrealistic Zstd
  // collapse.
  constexpr uint64_t kBuildRowBytes = 160;
  constexpr uint64_t kProbeRowBytes = 56;
  const uint64_t buildRows =
      std::max<uint64_t>(batchRows, buildBytes / kBuildRowBytes);
  const uint64_t probeRows =
      std::max<uint64_t>(batchRows, probeBytes / kProbeRowBytes);
  const uint64_t numKeys = std::max<uint64_t>(100, buildRows / 2);

  std::mt19937_64 rng(0xbeefULL);
  std::vector<std::string> keyStrings;
  keyStrings.reserve(numKeys);
  for (uint64_t k = 0; k < numKeys; ++k) {
    keyStrings.push_back(randomLowerString(rng, 1 + (rng() % 64)));
  }

  Dataset ds;
  ds.leftKeys = {"lk1", "lk2"};
  ds.rightKeys = {"rk1", "rk2"};
  ds.outputLayout = {"lk1", "lk2", "l1", "rk1", "rk2", "r1", "r2"};

  for (uint64_t offset = 0; offset < buildRows; offset += batchRows) {
    const auto n = static_cast<vector_size_t>(
        std::min<uint64_t>(batchRows, buildRows - offset));
    auto rk1 = BaseVector::create<FlatVector<int64_t>>(BIGINT(), n, pool);
    auto rk2 = BaseVector::create<FlatVector<StringView>>(VARCHAR(), n, pool);
    auto r1 = BaseVector::create<FlatVector<int64_t>>(BIGINT(), n, pool);
    auto r2 = BaseVector::create<FlatVector<StringView>>(VARCHAR(), n, pool);
    for (vector_size_t i = 0; i < n; ++i) {
      const uint64_t keyId = rng() % numKeys;
      rk1->set(i, static_cast<int64_t>(keyId));
      rk2->set(i, StringView(keyStrings[keyId]));
      if (rng() % 20 == 0) {
        r1->setNull(i, true);
      } else {
        r1->set(i, static_cast<int64_t>(rng()));
      }
      const auto payload = randomLowerString(rng, 64 + (rng() % 65));
      r2->set(i, StringView(payload));
    }
    ds.rightBatches.push_back(std::make_shared<RowVector>(
        pool,
        ROW({"rk1", "rk2", "r1", "r2"},
            {BIGINT(), VARCHAR(), BIGINT(), VARCHAR()}),
        nullptr,
        n,
        std::vector<VectorPtr>{rk1, rk2, r1, r2}));
  }

  for (uint64_t offset = 0; offset < probeRows; offset += batchRows) {
    const auto n = static_cast<vector_size_t>(
        std::min<uint64_t>(batchRows, probeRows - offset));
    auto lk1 = BaseVector::create<FlatVector<int64_t>>(BIGINT(), n, pool);
    auto lk2 = BaseVector::create<FlatVector<StringView>>(VARCHAR(), n, pool);
    auto l1 = BaseVector::create<FlatVector<int64_t>>(BIGINT(), n, pool);
    for (vector_size_t i = 0; i < n; ++i) {
      if ((rng() % 100) < 80) {
        const uint64_t keyId = rng() % numKeys;
        lk1->set(i, static_cast<int64_t>(keyId));
        lk2->set(i, StringView(keyStrings[keyId]));
      } else {
        lk1->set(i, static_cast<int64_t>(numKeys + 1000 + (rng() % numKeys)));
        const auto missStr = randomLowerString(rng, 1 + (rng() % 64));
        lk2->set(i, StringView(missStr));
      }
      if (rng() % 20 == 0) {
        l1->setNull(i, true);
      } else {
        l1->set(i, static_cast<int64_t>(rng()));
      }
    }
    ds.leftBatches.push_back(std::make_shared<RowVector>(
        pool,
        ROW({"lk1", "lk2", "l1"}, {BIGINT(), VARCHAR(), BIGINT()}),
        nullptr,
        n,
        std::vector<VectorPtr>{lk1, lk2, l1}));
  }
  return ds;
}

Dataset generateComplexDataset(
    memory::MemoryPool* pool,
    uint64_t buildBytes,
    uint64_t probeBytes,
    int32_t batchRows) {
  // Build row: (rk, r_arr ARRAY(BIGINT), r_map MAP(VARCHAR, BIGINT),
  //             r_row ROW(a BIGINT, b VARCHAR)) ~= 180B flat data.
  // Probe row: (lk, l1) ~= 16B flat data.
  constexpr uint64_t kBuildRowBytes = 180;
  constexpr uint64_t kProbeRowBytes = 16;
  const uint64_t buildRows =
      std::max<uint64_t>(batchRows, buildBytes / kBuildRowBytes);
  const uint64_t probeRows =
      std::max<uint64_t>(batchRows, probeBytes / kProbeRowBytes);
  const uint64_t numKeys = std::max<uint64_t>(100, buildRows / 2);

  std::mt19937_64 rng(0xc0deULL);
  Dataset ds;
  ds.leftKeys = {"lk"};
  ds.rightKeys = {"rk"};
  ds.outputLayout = {"lk", "l1", "rk", "r_arr", "r_map", "r_row"};

  auto rowChildType = ROW({"a", "b"}, {BIGINT(), VARCHAR()});
  for (uint64_t offset = 0; offset < buildRows; offset += batchRows) {
    const auto n = static_cast<vector_size_t>(
        std::min<uint64_t>(batchRows, buildRows - offset));
    auto rk = BaseVector::create<FlatVector<int64_t>>(BIGINT(), n, pool);

    std::vector<vector_size_t> arrLens(n);
    std::vector<vector_size_t> mapLens(n);
    vector_size_t totalArr = 0;
    vector_size_t totalMap = 0;
    for (vector_size_t i = 0; i < n; ++i) {
      arrLens[i] = static_cast<vector_size_t>(2 + (rng() % 5));
      mapLens[i] = static_cast<vector_size_t>(1 + (rng() % 3));
      totalArr += arrLens[i];
      totalMap += mapLens[i];
    }

    auto arrOffsets = AlignedBuffer::allocate<vector_size_t>(n, pool);
    auto arrSizes = AlignedBuffer::allocate<vector_size_t>(n, pool);
    auto arrElems =
        BaseVector::create<FlatVector<int64_t>>(BIGINT(), totalArr, pool);

    auto mapOffsets = AlignedBuffer::allocate<vector_size_t>(n, pool);
    auto mapSizes = AlignedBuffer::allocate<vector_size_t>(n, pool);
    auto mapKeys =
        BaseVector::create<FlatVector<StringView>>(VARCHAR(), totalMap, pool);
    auto mapVals =
        BaseVector::create<FlatVector<int64_t>>(BIGINT(), totalMap, pool);

    auto rowA = BaseVector::create<FlatVector<int64_t>>(BIGINT(), n, pool);
    auto rowB = BaseVector::create<FlatVector<StringView>>(VARCHAR(), n, pool);

    auto* rawArrOff = arrOffsets->asMutable<vector_size_t>();
    auto* rawArrSz = arrSizes->asMutable<vector_size_t>();
    auto* rawMapOff = mapOffsets->asMutable<vector_size_t>();
    auto* rawMapSz = mapSizes->asMutable<vector_size_t>();

    vector_size_t arrPos = 0;
    vector_size_t mapPos = 0;
    for (vector_size_t i = 0; i < n; ++i) {
      rk->set(i, static_cast<int64_t>(rng() % numKeys));

      rawArrOff[i] = arrPos;
      rawArrSz[i] = arrLens[i];
      for (vector_size_t j = 0; j < arrLens[i]; ++j) {
        arrElems->set(arrPos++, static_cast<int64_t>(rng()));
      }

      rawMapOff[i] = mapPos;
      rawMapSz[i] = mapLens[i];
      for (vector_size_t j = 0; j < mapLens[i]; ++j) {
        const auto mk = randomLowerString(rng, 4 + (rng() % 5));
        mapKeys->set(mapPos, StringView(mk));
        mapVals->set(mapPos, static_cast<int64_t>(rng()));
        ++mapPos;
      }

      if (rng() % 20 == 0) {
        rowA->setNull(i, true);
      } else {
        rowA->set(i, static_cast<int64_t>(rng()));
      }
      const auto rb = randomLowerString(rng, 16 + (rng() % 33));
      rowB->set(i, StringView(rb));
    }

    auto arrVec = std::make_shared<ArrayVector>(
        pool, ARRAY(BIGINT()), nullptr, n, arrOffsets, arrSizes, arrElems);
    auto mapVec = std::make_shared<MapVector>(
        pool,
        MAP(VARCHAR(), BIGINT()),
        nullptr,
        n,
        mapOffsets,
        mapSizes,
        mapKeys,
        mapVals);
    auto rowVec = std::make_shared<RowVector>(
        pool, rowChildType, nullptr, n, std::vector<VectorPtr>{rowA, rowB});

    ds.rightBatches.push_back(std::make_shared<RowVector>(
        pool,
        ROW({"rk", "r_arr", "r_map", "r_row"},
            {BIGINT(),
             ARRAY(BIGINT()),
             MAP(VARCHAR(), BIGINT()),
             rowChildType}),
        nullptr,
        n,
        std::vector<VectorPtr>{rk, arrVec, mapVec, rowVec}));
  }

  for (uint64_t offset = 0; offset < probeRows; offset += batchRows) {
    const auto n = static_cast<vector_size_t>(
        std::min<uint64_t>(batchRows, probeRows - offset));
    auto lk = BaseVector::create<FlatVector<int64_t>>(BIGINT(), n, pool);
    auto l1 = BaseVector::create<FlatVector<int64_t>>(BIGINT(), n, pool);
    for (vector_size_t i = 0; i < n; ++i) {
      if ((rng() % 100) < 80) {
        lk->set(i, static_cast<int64_t>(rng() % numKeys));
      } else {
        lk->set(i, static_cast<int64_t>(numKeys + 1000 + (rng() % numKeys)));
      }
      if (rng() % 20 == 0) {
        l1->setNull(i, true);
      } else {
        l1->set(i, static_cast<int64_t>(rng()));
      }
    }
    ds.leftBatches.push_back(std::make_shared<RowVector>(
        pool,
        ROW({"lk", "l1"}, {BIGINT(), BIGINT()}),
        nullptr,
        n,
        std::vector<VectorPtr>{lk, l1}));
  }
  return ds;
}

Dataset generateLargeFixedDataset(
    memory::MemoryPool* pool,
    uint64_t buildBytes,
    uint64_t probeBytes,
    int32_t batchRows,
    bool skewed) {
  constexpr uint64_t kBuildRowBytes = 48;
  constexpr uint64_t kProbeRowBytes = 24;
  const uint64_t numBuildBatches =
      std::max<uint64_t>(2, buildBytes / (kBuildRowBytes * batchRows));
  const uint64_t numProbeBatches =
      std::max<uint64_t>(1, probeBytes / (kProbeRowBytes * batchRows));
  const uint64_t hotBatches = skewed ? (numBuildBatches * 60) / 100 : 0;
  const uint64_t normalBatches =
      std::max<uint64_t>(2, numBuildBatches - hotBatches);
  const uint64_t numNormalGroups = std::max<uint64_t>(1, normalBatches / 2);

  constexpr size_t kTemplates = 128;
  std::mt19937_64 rng(skewed ? 0x51e7106bULL : 0x1234106bULL);

  std::vector<VectorPtr> tplR1(kTemplates), tplR2(kTemplates),
      tplR3(kTemplates), tplR4(kTemplates), tplR5(kTemplates),
      tplL1(kTemplates), tplL2(kTemplates);
  for (size_t t = 0; t < kTemplates; ++t) {
    auto r1 =
        BaseVector::create<FlatVector<int64_t>>(BIGINT(), batchRows, pool);
    auto r2 =
        BaseVector::create<FlatVector<int64_t>>(BIGINT(), batchRows, pool);
    auto r3 =
        BaseVector::create<FlatVector<int64_t>>(BIGINT(), batchRows, pool);
    auto r4 = BaseVector::create<FlatVector<double>>(DOUBLE(), batchRows, pool);
    auto r5 =
        BaseVector::create<FlatVector<int64_t>>(BIGINT(), batchRows, pool);
    auto l1 =
        BaseVector::create<FlatVector<int64_t>>(BIGINT(), batchRows, pool);
    auto l2 =
        BaseVector::create<FlatVector<int64_t>>(BIGINT(), batchRows, pool);
    for (int32_t i = 0; i < batchRows; ++i) {
      if (rng() % 20 == 0) {
        r1->setNull(i, true);
      } else {
        r1->set(i, static_cast<int64_t>(rng()));
      }
      r2->set(i, static_cast<int64_t>(rng()));
      r3->set(i, static_cast<int64_t>(rng()));
      r4->set(i, static_cast<double>(rng() % 1000000) * 0.01);
      r5->set(i, static_cast<int64_t>(rng()));
      if (rng() % 20 == 0) {
        l1->setNull(i, true);
      } else {
        l1->set(i, static_cast<int64_t>(rng()));
      }
      l2->set(i, static_cast<int64_t>(rng()));
    }
    tplR1[t] = std::move(r1);
    tplR2[t] = std::move(r2);
    tplR3[t] = std::move(r3);
    tplR4[t] = std::move(r4);
    tplR5[t] = std::move(r5);
    tplL1[t] = std::move(l1);
    tplL2[t] = std::move(l2);
  }

  VectorPtr hotRk;
  if (skewed) {
    auto flatHot =
        BaseVector::create<FlatVector<int64_t>>(BIGINT(), batchRows, pool);
    for (int32_t i = 0; i < batchRows; ++i) {
      flatHot->set(i, 1);
    }
    hotRk = std::move(flatHot);
  }

  Dataset ds;
  ds.leftKeys = {"lk"};
  ds.rightKeys = {"rk"};
  ds.outputLayout = {"lk", "l1", "l2", "rk", "r1", "r2", "r3", "r4", "r5"};
  auto rightType =
      ROW({"rk", "r1", "r2", "r3", "r4", "r5"},
          {BIGINT(), BIGINT(), BIGINT(), BIGINT(), DOUBLE(), BIGINT()});
  auto leftType = ROW({"lk", "l1", "l2"}, {BIGINT(), BIGINT(), BIGINT()});

  ds.rightBatches.reserve(numBuildBatches);
  uint64_t normalIdx = 0;
  for (uint64_t b = 0; b < numBuildBatches; ++b) {
    const size_t payTpl = (b * 41 + 3) % kTemplates;
    VectorPtr rkVec;
    if (b < hotBatches) {
      rkVec = hotRk;
    } else {
      const uint64_t group = (normalIdx++) % numNormalGroups;
      auto rk =
          BaseVector::create<FlatVector<int64_t>>(BIGINT(), batchRows, pool);
      auto* rawRk = rk->mutableRawValues();
      const int64_t baseKey = static_cast<int64_t>(2 + group * batchRows);
      for (int32_t i = 0; i < batchRows; ++i) {
        rawRk[i] = baseKey + i;
      }
      rkVec = std::move(rk);
    }
    ds.rightBatches.push_back(std::make_shared<RowVector>(
        pool,
        rightType,
        nullptr,
        batchRows,
        std::vector<VectorPtr>{
            rkVec,
            tplR1[payTpl],
            tplR2[payTpl],
            tplR3[payTpl],
            tplR4[payTpl],
            tplR5[payTpl]}));
  }

  int hotProbeLeft = skewed ? 2 : 0;
  ds.leftBatches.reserve(numProbeBatches);
  for (uint64_t pb = 0; pb < numProbeBatches; ++pb) {
    const size_t payTpl = (pb * 29 + 5) % kTemplates;
    const bool isHit = (pb % 5) != 4;
    const uint64_t group = (pb * 2654435761ULL) % numNormalGroups;
    auto lk =
        BaseVector::create<FlatVector<int64_t>>(BIGINT(), batchRows, pool);
    auto* rawLk = lk->mutableRawValues();
    const int64_t baseKey = isHit
        ? static_cast<int64_t>(2 + group * batchRows)
        : static_cast<int64_t>(2 + (numNormalGroups + 1000 + pb) * batchRows);
    for (int32_t i = 0; i < batchRows; ++i) {
      if (hotProbeLeft > 0) {
        rawLk[i] = 1;
        --hotProbeLeft;
      } else {
        rawLk[i] = baseKey + i;
      }
    }
    ds.leftBatches.push_back(std::make_shared<RowVector>(
        pool,
        leftType,
        nullptr,
        batchRows,
        std::vector<VectorPtr>{lk, tplL1[payTpl], tplL2[payTpl]}));
  }
  return ds;
}

Dataset generateLargeFixedStringDataset(
    memory::MemoryPool* pool,
    uint64_t buildBytes,
    uint64_t probeBytes,
    int32_t batchRows) {
  constexpr uint64_t kBuildRowBytes = 160;
  constexpr uint64_t kProbeRowBytes = 56;
  const uint64_t numBuildBatches =
      std::max<uint64_t>(2, buildBytes / (kBuildRowBytes * batchRows));
  const uint64_t numProbeBatches =
      std::max<uint64_t>(1, probeBytes / (kProbeRowBytes * batchRows));
  const uint64_t numKeyGroups = std::max<uint64_t>(1, numBuildBatches / 2);

  constexpr size_t kTemplates = 128;
  std::mt19937_64 rng(0xbeef106bULL);

  std::vector<VectorPtr> tplRk2(kTemplates), tplR1(kTemplates),
      tplR2(kTemplates), tplMissLk2(kTemplates), tplL1(kTemplates);
  for (size_t t = 0; t < kTemplates; ++t) {
    auto rk2 =
        BaseVector::create<FlatVector<StringView>>(VARCHAR(), batchRows, pool);
    auto r1 =
        BaseVector::create<FlatVector<int64_t>>(BIGINT(), batchRows, pool);
    auto r2 =
        BaseVector::create<FlatVector<StringView>>(VARCHAR(), batchRows, pool);
    auto missLk2 =
        BaseVector::create<FlatVector<StringView>>(VARCHAR(), batchRows, pool);
    auto l1 =
        BaseVector::create<FlatVector<int64_t>>(BIGINT(), batchRows, pool);
    for (int32_t i = 0; i < batchRows; ++i) {
      const auto ks = randomLowerString(rng, 1 + (rng() % 64));
      rk2->set(i, StringView(ks));
      if (rng() % 20 == 0) {
        r1->setNull(i, true);
      } else {
        r1->set(i, static_cast<int64_t>(rng()));
      }
      const auto ps = randomLowerString(rng, 64 + (rng() % 65));
      r2->set(i, StringView(ps));

      const auto ms = randomLowerString(rng, 1 + (rng() % 64));
      missLk2->set(i, StringView(ms));
      if (rng() % 20 == 0) {
        l1->setNull(i, true);
      } else {
        l1->set(i, static_cast<int64_t>(rng()));
      }
    }
    tplRk2[t] = std::move(rk2);
    tplR1[t] = std::move(r1);
    tplR2[t] = std::move(r2);
    tplMissLk2[t] = std::move(missLk2);
    tplL1[t] = std::move(l1);
  }

  Dataset ds;
  ds.leftKeys = {"lk1", "lk2"};
  ds.rightKeys = {"rk1", "rk2"};
  ds.outputLayout = {"lk1", "lk2", "l1", "rk1", "rk2", "r1", "r2"};
  auto rightType = ROW(
      {"rk1", "rk2", "r1", "r2"}, {BIGINT(), VARCHAR(), BIGINT(), VARCHAR()});
  auto leftType = ROW({"lk1", "lk2", "l1"}, {BIGINT(), VARCHAR(), BIGINT()});

  ds.rightBatches.reserve(numBuildBatches);
  for (uint64_t b = 0; b < numBuildBatches; ++b) {
    const uint64_t group = b % numKeyGroups;
    const size_t keyTpl = group % kTemplates;
    const size_t payTpl = (b * 37 + 11) % kTemplates;
    auto rk1 =
        BaseVector::create<FlatVector<int64_t>>(BIGINT(), batchRows, pool);
    auto* rawRk1 = rk1->mutableRawValues();
    const int64_t baseKey = static_cast<int64_t>(group * batchRows);
    for (int32_t i = 0; i < batchRows; ++i) {
      rawRk1[i] = baseKey + i;
    }
    ds.rightBatches.push_back(std::make_shared<RowVector>(
        pool,
        rightType,
        nullptr,
        batchRows,
        std::vector<VectorPtr>{
            rk1, tplRk2[keyTpl], tplR1[payTpl], tplR2[payTpl]}));
  }

  ds.leftBatches.reserve(numProbeBatches);
  for (uint64_t pb = 0; pb < numProbeBatches; ++pb) {
    const bool isHitBatch = (pb % 5) != 4;
    const uint64_t group = (pb * 1315423911ULL) % numKeyGroups;
    const size_t keyTpl = group % kTemplates;
    const size_t payTpl = (pb * 53 + 7) % kTemplates;
    auto lk1 =
        BaseVector::create<FlatVector<int64_t>>(BIGINT(), batchRows, pool);
    auto* rawLk1 = lk1->mutableRawValues();
    const int64_t baseKey = isHitBatch
        ? static_cast<int64_t>(group * batchRows)
        : static_cast<int64_t>((numKeyGroups + 1000 + pb) * batchRows);
    for (int32_t i = 0; i < batchRows; ++i) {
      rawLk1[i] = baseKey + i;
    }
    ds.leftBatches.push_back(std::make_shared<RowVector>(
        pool,
        leftType,
        nullptr,
        batchRows,
        std::vector<VectorPtr>{
            lk1,
            isHitBatch ? tplRk2[keyTpl] : tplMissLk2[payTpl],
            tplL1[payTpl]}));
  }
  return ds;
}

Dataset generateLargeComplexDataset(
    memory::MemoryPool* pool,
    uint64_t buildBytes,
    uint64_t probeBytes,
    int32_t batchRows) {
  constexpr uint64_t kBuildRowBytes = 180;
  constexpr uint64_t kProbeRowBytes = 16;
  const uint64_t numBuildBatches =
      std::max<uint64_t>(2, buildBytes / (kBuildRowBytes * batchRows));
  const uint64_t numProbeBatches =
      std::max<uint64_t>(1, probeBytes / (kProbeRowBytes * batchRows));
  const uint64_t numKeyGroups = std::max<uint64_t>(1, numBuildBatches / 2);

  constexpr size_t kTemplates = 128;
  std::mt19937_64 rng(0xc0de106bULL);
  auto rowChildType = ROW({"a", "b"}, {BIGINT(), VARCHAR()});

  std::vector<VectorPtr> tplArr(kTemplates), tplMap(kTemplates),
      tplRow(kTemplates), tplL1(kTemplates);
  for (size_t t = 0; t < kTemplates; ++t) {
    std::vector<vector_size_t> arrLens(batchRows);
    std::vector<vector_size_t> mapLens(batchRows);
    vector_size_t totalArr = 0;
    vector_size_t totalMap = 0;
    for (int32_t i = 0; i < batchRows; ++i) {
      arrLens[i] = static_cast<vector_size_t>(2 + (rng() % 5));
      mapLens[i] = static_cast<vector_size_t>(1 + (rng() % 3));
      totalArr += arrLens[i];
      totalMap += mapLens[i];
    }

    auto arrOffsets = AlignedBuffer::allocate<vector_size_t>(batchRows, pool);
    auto arrSizes = AlignedBuffer::allocate<vector_size_t>(batchRows, pool);
    auto arrElems =
        BaseVector::create<FlatVector<int64_t>>(BIGINT(), totalArr, pool);

    auto mapOffsets = AlignedBuffer::allocate<vector_size_t>(batchRows, pool);
    auto mapSizes = AlignedBuffer::allocate<vector_size_t>(batchRows, pool);
    auto mapKeys =
        BaseVector::create<FlatVector<StringView>>(VARCHAR(), totalMap, pool);
    auto mapVals =
        BaseVector::create<FlatVector<int64_t>>(BIGINT(), totalMap, pool);

    auto rowA =
        BaseVector::create<FlatVector<int64_t>>(BIGINT(), batchRows, pool);
    auto rowB =
        BaseVector::create<FlatVector<StringView>>(VARCHAR(), batchRows, pool);
    auto l1 =
        BaseVector::create<FlatVector<int64_t>>(BIGINT(), batchRows, pool);

    auto* rawArrOff = arrOffsets->asMutable<vector_size_t>();
    auto* rawArrSz = arrSizes->asMutable<vector_size_t>();
    auto* rawMapOff = mapOffsets->asMutable<vector_size_t>();
    auto* rawMapSz = mapSizes->asMutable<vector_size_t>();

    vector_size_t arrPos = 0;
    vector_size_t mapPos = 0;
    for (int32_t i = 0; i < batchRows; ++i) {
      rawArrOff[i] = arrPos;
      rawArrSz[i] = arrLens[i];
      for (vector_size_t j = 0; j < arrLens[i]; ++j) {
        arrElems->set(arrPos++, static_cast<int64_t>(rng()));
      }

      rawMapOff[i] = mapPos;
      rawMapSz[i] = mapLens[i];
      for (vector_size_t j = 0; j < mapLens[i]; ++j) {
        const auto mk = randomLowerString(rng, 4 + (rng() % 5));
        mapKeys->set(mapPos, StringView(mk));
        mapVals->set(mapPos, static_cast<int64_t>(rng()));
        ++mapPos;
      }

      if (rng() % 20 == 0) {
        rowA->setNull(i, true);
      } else {
        rowA->set(i, static_cast<int64_t>(rng()));
      }
      const auto rb = randomLowerString(rng, 16 + (rng() % 33));
      rowB->set(i, StringView(rb));

      if (rng() % 20 == 0) {
        l1->setNull(i, true);
      } else {
        l1->set(i, static_cast<int64_t>(rng()));
      }
    }

    tplArr[t] = std::make_shared<ArrayVector>(
        pool,
        ARRAY(BIGINT()),
        nullptr,
        batchRows,
        arrOffsets,
        arrSizes,
        arrElems);
    tplMap[t] = std::make_shared<MapVector>(
        pool,
        MAP(VARCHAR(), BIGINT()),
        nullptr,
        batchRows,
        mapOffsets,
        mapSizes,
        mapKeys,
        mapVals);
    tplRow[t] = std::make_shared<RowVector>(
        pool,
        rowChildType,
        nullptr,
        batchRows,
        std::vector<VectorPtr>{rowA, rowB});
    tplL1[t] = std::move(l1);
  }

  Dataset ds;
  ds.leftKeys = {"lk"};
  ds.rightKeys = {"rk"};
  ds.outputLayout = {"lk", "l1", "rk", "r_arr", "r_map", "r_row"};
  auto rightType =
      ROW({"rk", "r_arr", "r_map", "r_row"},
          {BIGINT(), ARRAY(BIGINT()), MAP(VARCHAR(), BIGINT()), rowChildType});
  auto leftType = ROW({"lk", "l1"}, {BIGINT(), BIGINT()});

  ds.rightBatches.reserve(numBuildBatches);
  for (uint64_t b = 0; b < numBuildBatches; ++b) {
    const uint64_t group = b % numKeyGroups;
    const size_t payTpl = (b * 43 + 13) % kTemplates;
    auto rk =
        BaseVector::create<FlatVector<int64_t>>(BIGINT(), batchRows, pool);
    auto* rawRk = rk->mutableRawValues();
    const int64_t baseKey = static_cast<int64_t>(group * batchRows);
    for (int32_t i = 0; i < batchRows; ++i) {
      rawRk[i] = baseKey + i;
    }
    ds.rightBatches.push_back(std::make_shared<RowVector>(
        pool,
        rightType,
        nullptr,
        batchRows,
        std::vector<VectorPtr>{
            rk, tplArr[payTpl], tplMap[payTpl], tplRow[payTpl]}));
  }

  ds.leftBatches.reserve(numProbeBatches);
  for (uint64_t pb = 0; pb < numProbeBatches; ++pb) {
    const bool isHitBatch = (pb % 5) != 4;
    const uint64_t group = (pb * 1315423911ULL) % numKeyGroups;
    const size_t payTpl = (pb * 59 + 17) % kTemplates;
    auto lk =
        BaseVector::create<FlatVector<int64_t>>(BIGINT(), batchRows, pool);
    auto* rawLk = lk->mutableRawValues();
    const int64_t baseKey = isHitBatch
        ? static_cast<int64_t>(group * batchRows)
        : static_cast<int64_t>((numKeyGroups + 1000 + pb) * batchRows);
    for (int32_t i = 0; i < batchRows; ++i) {
      rawLk[i] = baseKey + i;
    }
    ds.leftBatches.push_back(std::make_shared<RowVector>(
        pool,
        leftType,
        nullptr,
        batchRows,
        std::vector<VectorPtr>{lk, tplL1[payTpl]}));
  }
  return ds;
}

RunMetrics runOnce(
    const Dataset& ds,
    Scenario scenario,
    Engine engine,
    core::JoinType joinType) {
  RunMetrics metrics;
  auto spillDir = TempDirectoryPath::create();
  const bool isBm = engine == Engine::kBm;
  const bool isSpill = scenario != Scenario::kResident;
  const bool isSkew = scenario == Scenario::kSkew;
  const uint64_t poolCap = scenario == Scenario::kResident
      ? (4ULL << 30)
      : (isSkew ? FLAGS_bolt_benchmark_bm_hash_join_skew_pool_bytes
                : FLAGS_bolt_benchmark_bm_hash_join_spill_pool_bytes);

  auto ids = std::make_shared<core::PlanNodeIdGenerator>();
  core::PlanNodeId joinId;
  auto rightPlan = PlanBuilder(ids).values(ds.rightBatches).planNode();
  auto plan = PlanBuilder(ids)
                  .values(ds.leftBatches)
                  .hashJoin(
                      ds.leftKeys,
                      ds.rightKeys,
                      rightPlan,
                      "",
                      ds.outputLayout,
                      joinType)
                  .capturePlanNodeId(joinId)
                  .planNode();

  std::unordered_map<std::string, std::string> configs = {
      {core::QueryConfig::kBufferManagerEnabled, isBm ? "true" : "false"},
      {core::QueryConfig::kBmHashJoinEnabled, isBm ? "true" : "false"},
      {core::QueryConfig::kSpillEnabled, "true"},
      {core::QueryConfig::kJoinSpillEnabled, "true"},
      {core::QueryConfig::kSpillCompressionKind,
       FLAGS_bolt_benchmark_bm_hash_join_spill_codec},
      {core::QueryConfig::kBufferManagerSpillCompressionKind,
       FLAGS_bolt_benchmark_bm_hash_join_spill_codec},
      {core::QueryConfig::kPreferredOutputBatchBytes,
       std::to_string(
           FLAGS_bolt_benchmark_bm_hash_join_preferred_output_bytes)},
      {core::QueryConfig::kSpillNumPartitionBits, "3"},
  };
  if (isSkew) {
    const uint64_t skewThreshold =
        FLAGS_bolt_benchmark_bm_hash_join_skew_spill_threshold_bytes > 0
        ? FLAGS_bolt_benchmark_bm_hash_join_skew_spill_threshold_bytes
        : (poolCap <= (256ULL << 20) ? (16ULL << 20) : poolCap / 4);
    configs[core::QueryConfig::kHashJoinSkewedPartitionEnabled] = "true";
    configs[core::QueryConfig::kSkewRowCountRatioThreshold] = "100";
    configs[core::QueryConfig::kJoinSpillMemoryThreshold] =
        std::to_string(skewThreshold);
  }

  auto rootPool = memory::memoryManager()->addRootPool(
      fmt::format(
          "bm_hj_bench_{}_{}", scenarioName(scenario), engineName(engine)),
      poolCap,
      exec::MemoryReclaimer::create());
  auto queryCtx =
      core::QueryCtx::create(nullptr, core::QueryConfig{std::move(configs)});
  queryCtx->testingOverrideMemoryPool(rootPool);

  try {
    using Clock = std::chrono::steady_clock;
    uint64_t timedNanos = 0;
    std::vector<uint64_t> scratchHashes;

    auto t0 = Clock::now();
    auto task = Task::create(
        fmt::format(
            "bm_hj_bench_task_{}_{}",
            scenarioName(scenario),
            engineName(engine)),
        core::PlanFragment{plan},
        0,
        std::move(queryCtx),
        Task::ExecutionMode::kSerial,
        Consumer{},
        0,
        common::SpillDiskOptions{
            .spillDirPath = spillDir->path, .spillDirCreated = true});
    timedNanos +=
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0)
            .count();

    for (;;) {
      ContinueFuture future = ContinueFuture::makeEmpty();
      t0 = Clock::now();
      auto batch = task->next(&future);
      timedNanos += std::chrono::duration_cast<std::chrono::nanoseconds>(
                        Clock::now() - t0)
                        .count();
      if (batch) {
        accumulateChecksumFast(batch, metrics.checksum, scratchHashes);
        continue;
      }
      if (future.valid()) {
        t0 = Clock::now();
        future.wait();
        timedNanos += std::chrono::duration_cast<std::chrono::nanoseconds>(
                          Clock::now() - t0)
                          .count();
        continue;
      }
      break;
    }

    metrics.wallMs = timedNanos / 1e6;
    metrics.peakMemBytes = rootPool->stats().peakBytes;
    const auto stats = task->taskStats();
    const std::string buildType = isBm ? "BmHashBuild" : "HashBuild";
    const std::string probeType = isBm ? "BmHashProbe" : "HashProbe";
    for (const auto& pipeline : stats.pipelineStats) {
      for (const auto& op : pipeline.operatorStats) {
        if (op.planNodeId == joinId && op.operatorType == buildType) {
          metrics.buildSpillBytes += op.spilledBytes;
          metrics.buildSpilledRows += op.spilledRows;
          metrics.bAddMs += op.addInputTiming.wallNanos / 1e6;
          metrics.bFinMs +=
              (op.finishTiming.wallNanos + op.isBlockedTiming.wallNanos +
               op.getOutputTiming.wallNanos) /
              1e6;
        } else if (op.planNodeId == joinId && op.operatorType == probeType) {
          metrics.probeSpillBytes += op.spilledBytes;
          metrics.probeSpilledRows += op.spilledRows;
          metrics.pAddMs += op.addInputTiming.wallNanos / 1e6;
          metrics.pOutMs +=
              (op.getOutputTiming.wallNanos + op.finishTiming.wallNanos +
               op.isBlockedTiming.wallNanos) /
              1e6;
        }
      }
    }
    if (isSpill && metrics.buildSpilledRows == 0) {
      metrics.ok = false;
      metrics.error = "expected buildSpilledRows > 0";
    }
    if (isSkew && metrics.probeSpilledRows == 0) {
      metrics.ok = false;
      metrics.error = "expected probeSpilledRows > 0";
    }
  } catch (const std::exception& e) {
    metrics.ok = false;
    metrics.error = e.what();
  }
  return metrics;
}

std::string mib(uint64_t bytes) {
  return fmt::format("{:.2f}", bytes / (1024.0 * 1024.0));
}

} // namespace

int main(int argc, char** argv) {
  FLAGS_bolt_exception_system_stacktrace_enabled = false;
  folly::init(&argc, &argv);
  memory::SharedArbitrator::registerFactory();
  memory::MemoryManager::Options memOptions;
  memOptions.arbitratorKind = "SHARED";
  memOptions.arbitratorCapacity = 32ULL << 30;
  memOptions.allocatorCapacity = 48ULL << 30;
  memOptions.arbitrationStateCheckCb = exec::memoryArbitrationStateCheck;
  using ExtraConfig = memory::SharedArbitrator::ExtraConfig;
  memOptions.extraArbitratorConfigs = {
      {std::string(ExtraConfig::kMemoryPoolInitialCapacity), "64MB"},
      {std::string(ExtraConfig::kGlobalArbitrationEnabled), "true"},
  };
  memory::initializeMemoryManager(memOptions);
  filesystems::registerLocalFileSystem();
  serializer::presto::PrestoVectorSerde::registerVectorSerde();
  functions::prestosql::registerAllScalarFunctions();
  parse::registerTypeResolver();

  const auto scenarioSet =
      parseListFlag(FLAGS_bolt_benchmark_bm_hash_join_scenarios);
  const auto schemaSet =
      parseListFlag(FLAGS_bolt_benchmark_bm_hash_join_schemas);
  const auto engineSet =
      parseListFlag(FLAGS_bolt_benchmark_bm_hash_join_engines);
  const bool allScenarios = scenarioSet.contains("all");
  const bool allSchemas = schemaSet.contains("all");
  const bool runLegacy =
      engineSet.contains("all") || engineSet.contains("legacy");
  const bool runBm = engineSet.contains("all") || engineSet.contains("bm");
  const auto joinType =
      parseJoinType(FLAGS_bolt_benchmark_bm_hash_join_join_type);
  const bool sharedTemplates =
      FLAGS_bolt_benchmark_bm_hash_join_shared_templates;
  const bool printBreakdown = FLAGS_bolt_benchmark_bm_hash_join_print_breakdown;

  auto dataPool = memory::memoryManager()->addLeafPool("bm_hj_bench_data");

  const std::vector<Scenario> allScenarioList = {
      Scenario::kResident,
      Scenario::kSpill,
      Scenario::kSkew,
  };
  const std::vector<SchemaKind> allSchemaList = {
      SchemaKind::kFixed,
      SchemaKind::kFixedString,
      SchemaKind::kComplex,
  };

  std::unordered_map<SchemaKind, Dataset> normalDatasets;
  std::optional<Dataset> skewDataset;

  auto getDataset = [&](Scenario scenario,
                        SchemaKind schema) -> const Dataset& {
    if (scenario == Scenario::kSkew) {
      if (!skewDataset.has_value()) {
        skewDataset = sharedTemplates
            ? generateLargeFixedDataset(
                  dataPool.get(),
                  FLAGS_bolt_benchmark_bm_hash_join_build_bytes,
                  FLAGS_bolt_benchmark_bm_hash_join_probe_bytes,
                  FLAGS_bolt_benchmark_bm_hash_join_batch_rows,
                  /*skewed=*/true)
            : generateFixedDataset(
                  dataPool.get(),
                  FLAGS_bolt_benchmark_bm_hash_join_build_bytes,
                  FLAGS_bolt_benchmark_bm_hash_join_probe_bytes,
                  FLAGS_bolt_benchmark_bm_hash_join_batch_rows,
                  /*skewed=*/true);
      }
      return *skewDataset;
    }
    auto it = normalDatasets.find(schema);
    if (it != normalDatasets.end()) {
      return it->second;
    }
    Dataset ds;
    switch (schema) {
      case SchemaKind::kFixed:
        ds = sharedTemplates
            ? generateLargeFixedDataset(
                  dataPool.get(),
                  FLAGS_bolt_benchmark_bm_hash_join_build_bytes,
                  FLAGS_bolt_benchmark_bm_hash_join_probe_bytes,
                  FLAGS_bolt_benchmark_bm_hash_join_batch_rows,
                  /*skewed=*/false)
            : generateFixedDataset(
                  dataPool.get(),
                  FLAGS_bolt_benchmark_bm_hash_join_build_bytes,
                  FLAGS_bolt_benchmark_bm_hash_join_probe_bytes,
                  FLAGS_bolt_benchmark_bm_hash_join_batch_rows,
                  /*skewed=*/false);
        break;
      case SchemaKind::kFixedString:
        ds = sharedTemplates
            ? generateLargeFixedStringDataset(
                  dataPool.get(),
                  FLAGS_bolt_benchmark_bm_hash_join_build_bytes,
                  FLAGS_bolt_benchmark_bm_hash_join_probe_bytes,
                  FLAGS_bolt_benchmark_bm_hash_join_batch_rows)
            : generateFixedStringDataset(
                  dataPool.get(),
                  FLAGS_bolt_benchmark_bm_hash_join_build_bytes,
                  FLAGS_bolt_benchmark_bm_hash_join_probe_bytes,
                  FLAGS_bolt_benchmark_bm_hash_join_batch_rows);
        break;
      case SchemaKind::kComplex:
        ds = sharedTemplates
            ? generateLargeComplexDataset(
                  dataPool.get(),
                  FLAGS_bolt_benchmark_bm_hash_join_build_bytes,
                  FLAGS_bolt_benchmark_bm_hash_join_probe_bytes,
                  FLAGS_bolt_benchmark_bm_hash_join_batch_rows)
            : generateComplexDataset(
                  dataPool.get(),
                  FLAGS_bolt_benchmark_bm_hash_join_build_bytes,
                  FLAGS_bolt_benchmark_bm_hash_join_probe_bytes,
                  FLAGS_bolt_benchmark_bm_hash_join_batch_rows);
        break;
    }
    return normalDatasets.emplace(schema, std::move(ds)).first->second;
  };

  std::cout << fmt::format(
                   "BM Hash Join Benchmark (single-driver kSerial, join={}, "
                   "codec={}, build_bytes={}, probe_bytes={}, "
                   "spill_pool_bytes={}, skew_pool_bytes={}, "
                   "preferred_output_bytes={}, batch_rows={}, "
                   "shared_templates={}, iterations={})\n\n",
                   FLAGS_bolt_benchmark_bm_hash_join_join_type,
                   FLAGS_bolt_benchmark_bm_hash_join_spill_codec,
                   FLAGS_bolt_benchmark_bm_hash_join_build_bytes,
                   FLAGS_bolt_benchmark_bm_hash_join_probe_bytes,
                   FLAGS_bolt_benchmark_bm_hash_join_spill_pool_bytes,
                   FLAGS_bolt_benchmark_bm_hash_join_skew_pool_bytes,
                   FLAGS_bolt_benchmark_bm_hash_join_preferred_output_bytes,
                   FLAGS_bolt_benchmark_bm_hash_join_batch_rows,
                   sharedTemplates,
                   FLAGS_bolt_benchmark_bm_hash_join_iterations)
            << fmt::format(
                   "{:<10} {:<14} {:<8} {:>10} {:>9} {:>13} {:>15} {:>15} "
                   "{:>10} {:<6}{}\n",
                   "scenario",
                   "schema",
                   "engine",
                   "wall_ms",
                   "speedup",
                   "peak_mem_mib",
                   "build_spill_mib",
                   "probe_spill_mib",
                   "rows",
                   "valid",
                   printBreakdown ? "  bAdd/bFin/pAdd/pOut(ms)" : "");

  bool allValid = true;
  const int32_t iters =
      std::max(1, FLAGS_bolt_benchmark_bm_hash_join_iterations);

  for (const auto scenario : allScenarioList) {
    if (!allScenarios && !scenarioSet.contains(scenarioName(scenario))) {
      continue;
    }
    for (const auto schema : allSchemaList) {
      if (!allSchemas && !schemaSet.contains(schemaName(schema))) {
        continue;
      }
      if (scenario == Scenario::kSkew && schema != SchemaKind::kFixed) {
        continue;
      }

      const auto& ds = getDataset(scenario, schema);
      RunMetrics legacyBest;
      RunMetrics bmBest;
      bool legacyOk = runLegacy;
      bool bmOk = runBm;

      if (runLegacy) {
        for (int32_t it = 0; it < iters; ++it) {
          auto m = runOnce(ds, scenario, Engine::kLegacy, joinType);
          if (!m.ok) {
            legacyOk = false;
            legacyBest = m;
            break;
          }
          if (it == 0 || m.wallMs < legacyBest.wallMs) {
            legacyBest = m;
          }
        }
      }
      if (runBm) {
        for (int32_t it = 0; it < iters; ++it) {
          auto m = runOnce(ds, scenario, Engine::kBm, joinType);
          if (!m.ok) {
            bmOk = false;
            bmBest = m;
            break;
          }
          if (it == 0 || m.wallMs < bmBest.wallMs) {
            bmBest = m;
          }
        }
      }

      const bool bothRequested = runLegacy && runBm;
      const bool checksumMatch = bothRequested
          ? (legacyOk && bmOk && (legacyBest.checksum == bmBest.checksum))
          : true;
      const bool rowValid =
          (!runLegacy || legacyOk) && (!runBm || bmOk) && checksumMatch;
      allValid = allValid && rowValid;

      const std::string speedup = (legacyOk && bmOk && bmBest.wallMs > 0)
          ? fmt::format("{:.2f}x", legacyBest.wallMs / bmBest.wallMs)
          : "-";

      const std::string legacyStatus = !legacyOk
          ? "FAIL"
          : (bothRequested ? (bmOk ? (checksumMatch ? "true" : "MISM") : "OK")
                           : "OK");
      const std::string bmStatus = !bmOk
          ? "FAIL"
          : (bothRequested
                 ? (legacyOk ? (checksumMatch ? "true" : "MISM") : "OK")
                 : "OK");

      auto breakdownStr = [&](const RunMetrics& m) -> std::string {
        if (!printBreakdown) {
          return "";
        }
        return fmt::format(
            "  {:>6.1f}/{:>6.1f}/{:>6.1f}/{:>6.1f}",
            m.bAddMs,
            m.bFinMs,
            m.pAddMs,
            m.pOutMs);
      };

      if (runLegacy) {
        std::cout << fmt::format(
            "{:<10} {:<14} {:<8} {:>10.2f} {:>9} {:>13} {:>15} {:>15} {:>10} "
            "{:<6}{}\n",
            scenarioName(scenario),
            schemaName(schema),
            engineName(Engine::kLegacy),
            legacyBest.wallMs,
            "-",
            mib(legacyBest.peakMemBytes),
            mib(legacyBest.buildSpillBytes),
            mib(legacyBest.probeSpillBytes),
            legacyBest.checksum.rowCount,
            legacyStatus,
            breakdownStr(legacyBest));
      }
      if (runBm) {
        std::cout << fmt::format(
            "{:<10} {:<14} {:<8} {:>10.2f} {:>9} {:>13} {:>15} {:>15} {:>10} "
            "{:<6}{}\n",
            scenarioName(scenario),
            schemaName(schema),
            engineName(Engine::kBm),
            bmBest.wallMs,
            speedup,
            mib(bmBest.peakMemBytes),
            mib(bmBest.buildSpillBytes),
            mib(bmBest.probeSpillBytes),
            bmBest.checksum.rowCount,
            bmStatus,
            breakdownStr(bmBest));
      }
      if (runLegacy && !legacyOk) {
        std::cerr << "  [legacy error] " << legacyBest.error << "\n";
      }
      if (runBm && !bmOk) {
        std::cerr << "  [bm error] " << bmBest.error << "\n";
      }
      if (bothRequested && legacyOk && bmOk && !checksumMatch) {
        std::cerr << fmt::format(
            "  [checksum mismatch] legacy=(rows={}, sum={}, xor={}) "
            "bm=(rows={}, sum={}, xor={})\n",
            legacyBest.checksum.rowCount,
            legacyBest.checksum.sumHash,
            legacyBest.checksum.xorHash,
            bmBest.checksum.rowCount,
            bmBest.checksum.sumHash,
            bmBest.checksum.xorHash);
      }
    }
  }

  return allValid ? 0 : 1;
}
