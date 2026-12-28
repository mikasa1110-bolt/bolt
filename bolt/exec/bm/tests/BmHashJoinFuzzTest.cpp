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

#include <cstdlib>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "bolt/common/memory/Memory.h"
#include "bolt/common/memory/MemoryArbitrator.h"
#include "bolt/core/PlanFragment.h"
#include "bolt/core/QueryConfig.h"
#include "bolt/exec/Operator.h"
#include "bolt/exec/PlanNodeStats.h"
#include "bolt/exec/Task.h"
#include "bolt/exec/bm/BmHashBuild.h"
#include "bolt/exec/bm/detail/BmHashBuildCommon.h"
#include "bolt/exec/tests/utils/AssertQueryBuilder.h"
#include "bolt/exec/tests/utils/HiveConnectorTestBase.h"
#include "bolt/exec/tests/utils/PlanBuilder.h"
#include "bolt/exec/tests/utils/TempDirectoryPath.h"
#include "bolt/vector/LazyVector.h"
#include "bolt/vector/fuzzer/VectorFuzzer.h"

namespace bytedance::bolt::exec::bm {
namespace {

using bytedance::bolt::exec::test::AssertQueryBuilder;
using bytedance::bolt::exec::test::HiveConnectorTestBase;
using bytedance::bolt::exec::test::PlanBuilder;
using bytedance::bolt::exec::test::TempDirectoryPath;

struct JoinSpec {
  core::JoinType joinType;
  bool nullAware;
};

const std::vector<JoinSpec>& allLegalJoinSpecs() {
  static const std::vector<JoinSpec> kSpecs = {
      {core::JoinType::kInner, false},
      {core::JoinType::kLeft, false},
      {core::JoinType::kRight, false},
      {core::JoinType::kFull, false},
      {core::JoinType::kLeftSemiFilter, false},
      {core::JoinType::kLeftSemiProject, false},
      {core::JoinType::kLeftSemiProject, true},
      {core::JoinType::kRightSemiFilter, false},
      {core::JoinType::kRightSemiProject, false},
      {core::JoinType::kRightSemiProject, true},
      {core::JoinType::kAnti, false},
      {core::JoinType::kAnti, true},
  };
  return kSpecs;
}

class SimpleVectorLoader final : public VectorLoader {
 public:
  explicit SimpleVectorLoader(VectorPtr data) : data_(std::move(data)) {}

 protected:
  void loadInternal(
      RowSet /*rows*/,
      ValueHook* /*hook*/,
      vector_size_t /*resultSize*/,
      VectorPtr* result) override {
    *result = data_;
  }

 private:
  VectorPtr data_;
};

bool isDwrfCompatibleType(const TypePtr& type) {
  switch (type->kind()) {
    case TypeKind::HUGEINT:
    case TypeKind::UNKNOWN:
      return false;
    case TypeKind::ARRAY:
    case TypeKind::MAP:
    case TypeKind::ROW:
      for (uint32_t i = 0; i < type->size(); ++i) {
        if (!isDwrfCompatibleType(type->childAt(i))) {
          return false;
        }
      }
      return true;
    default:
      return true;
  }
}

bool isDwrfCompatibleRowType(const RowTypePtr& rowType) {
  for (const auto& child : rowType->children()) {
    if (!isDwrfCompatibleType(child)) {
      return false;
    }
  }
  return true;
}

std::vector<std::string> buildOutputLayout(
    core::JoinType joinType,
    const RowTypePtr& leftType,
    const RowTypePtr& rightType,
    int32_t projectionKind) {
  // projectionKind: 0 = full allowed columns, 1 = keys / left-only, 2 = empty
  // (for *SemiProject joins, PlanBuilder::hashJoin requires trailing "match").
  if (projectionKind == 2) {
    if (isLeftSemiProjectJoin(joinType) || isRightSemiProjectJoin(joinType)) {
      return {"match"};
    }
    return {};
  }
  std::vector<std::string> layout;
  if (isRightSemiFilterJoin(joinType)) {
    if (projectionKind == 0) {
      return rightType->names();
    }
    return {rightType->nameOf(0)};
  }
  if (isRightSemiProjectJoin(joinType)) {
    if (projectionKind == 0) {
      layout = rightType->names();
      layout.push_back("match");
      return layout;
    }
    return {"match"};
  }
  if (isLeftSemiFilterJoin(joinType) || isAntiJoin(joinType)) {
    if (projectionKind == 0) {
      return leftType->names();
    }
    return {leftType->nameOf(0)};
  }
  if (isLeftSemiProjectJoin(joinType)) {
    if (projectionKind == 0) {
      layout = leftType->names();
      layout.push_back("match");
      return layout;
    }
    return {"match"};
  }
  layout = leftType->names();
  if (projectionKind == 0) {
    for (const auto& name : rightType->names()) {
      layout.push_back(name);
    }
  }
  return layout;
}

std::vector<RowVectorPtr> flattenForDwrf(
    const std::vector<RowVectorPtr>& batches,
    memory::MemoryPool* pool) {
  std::vector<RowVectorPtr> out;
  out.reserve(batches.size());
  for (const auto& b : batches) {
    if (!b || b->size() == 0) {
      continue;
    }
    auto flat = BaseVector::create<RowVector>(b->type(), b->size(), pool);
    flat->copy(b.get(), 0, 0, b->size());
    out.push_back(std::move(flat));
  }
  return out;
}

int32_t getFuzzSeedCount() {
  if (const char* env = std::getenv("BOLT_BM_JOIN_FUZZ_SEEDS")) {
    const int32_t parsed = std::atoi(env);
    if (parsed > 0) {
      return parsed;
    }
  }
  return 60;
}

class PausingValuesNode final : public core::PlanNode {
 public:
  PausingValuesNode(
      const core::PlanNodeId& id,
      RowTypePtr outputType,
      std::vector<RowVectorPtr> batches)
      : PlanNode(id),
        outputType_(std::move(outputType)),
        batches_(std::move(batches)) {}

  const RowTypePtr& outputType() const override {
    return outputType_;
  }

  const std::vector<core::PlanNodePtr>& sources() const override {
    static const std::vector<core::PlanNodePtr> kEmpty;
    return kEmpty;
  }

  const std::vector<RowVectorPtr>& batches() const {
    return batches_;
  }

  std::string_view name() const override {
    return "PausingValues";
  }

 private:
  void addDetails(std::stringstream& /*stream*/) const override {}

  const RowTypePtr outputType_;
  const std::vector<RowVectorPtr> batches_;
};

class PausingValuesOperator final : public SourceOperator {
 public:
  PausingValuesOperator(
      int32_t operatorId,
      DriverCtx* driverCtx,
      const std::shared_ptr<const PausingValuesNode>& node)
      : SourceOperator(
            driverCtx,
            node->outputType(),
            operatorId,
            node->id(),
            "PausingValues") {
    batches_.reserve(node->batches().size());
    for (const auto& batch : node->batches()) {
      if (batch && batch->size() > 0) {
        batches_.push_back(batch);
      }
    }
  }

  RowVectorPtr getOutput() override {
    if (waiting_) {
      return nullptr;
    }
    if (index_ < batches_.size()) {
      emittedAny_ = true;
      return batches_[index_++];
    }
    if (!pausedOnce_ && emittedAny_) {
      pausedOnce_ = true;
      waiting_ = true;
    }
    return nullptr;
  }

  BlockingReason isBlocked(ContinueFuture* /*future*/) override {
    return waiting_ ? BlockingReason::kWaitForData
                    : BlockingReason::kNotBlocked;
  }

  void resetBlockingReason() override {
    waiting_ = false;
  }

  bool isFinished() override {
    return index_ >= batches_.size() && !waiting_;
  }

 private:
  std::vector<RowVectorPtr> batches_;
  size_t index_{0};
  bool emittedAny_{false};
  bool pausedOnce_{false};
  bool waiting_{false};
};

class PausingValuesTranslator final : public Operator::PlanNodeTranslator {
 public:
  std::unique_ptr<Operator> toOperator(
      DriverCtx* ctx,
      int32_t id,
      const core::PlanNodePtr& node) override {
    if (auto pausing =
            std::dynamic_pointer_cast<const PausingValuesNode>(node)) {
      return std::make_unique<PausingValuesOperator>(id, ctx, pausing);
    }
    return nullptr;
  }

  std::optional<uint32_t> maxDrivers(const core::PlanNodePtr& node) override {
    if (std::dynamic_pointer_cast<const PausingValuesNode>(node)) {
      return uint32_t{1};
    }
    return std::nullopt;
  }
};

struct SpillRunResult {
  std::vector<RowVectorPtr> results;
  uint64_t buildSpilledRows{0};
  uint64_t probeSpilledRows{0};
};

class BmHashJoinFuzzTest : public HiveConnectorTestBase {
 protected:
  static void SetUpTestCase() {
    HiveConnectorTestBase::SetUpTestCase();
    Operator::registerOperator(std::make_unique<PausingValuesTranslator>());
  }

  void SetUp() override {
    HiveConnectorTestBase::SetUp();
    spillDirectory_ = TempDirectoryPath::create();
  }

  static uint64_t spilledRowsFor(
      const TaskStats& stats,
      const core::PlanNodeId& joinId,
      const std::string& opType) {
    for (const auto& pipeline : stats.pipelineStats) {
      for (const auto& op : pipeline.operatorStats) {
        if (op.planNodeId == joinId && op.operatorType == opType) {
          return op.spilledRows;
        }
      }
    }
    return 0;
  }

  RowVectorPtr runLegacyOracle(
      const JoinSpec& spec,
      const std::vector<RowVectorPtr>& leftBatches,
      const std::vector<RowVectorPtr>& rightBatches,
      const std::vector<std::string>& leftKeys,
      const std::vector<std::string>& rightKeys,
      const std::string& filter,
      const std::vector<std::string>& outputLayout) {
    auto ids = std::make_shared<core::PlanNodeIdGenerator>();
    auto rightPlan = PlanBuilder(ids).values(rightBatches).planNode();
    auto plan = PlanBuilder(ids)
                    .values(leftBatches)
                    .hashJoin(
                        leftKeys,
                        rightKeys,
                        rightPlan,
                        filter,
                        outputLayout,
                        spec.joinType,
                        spec.nullAware)
                    .planNode();
    return AssertQueryBuilder(plan)
        .maxDrivers(1)
        .config(core::QueryConfig::kSpillEnabled, "false")
        .copyResults(pool());
  }

  RowVectorPtr runBmResident(
      const JoinSpec& spec,
      const std::vector<RowVectorPtr>& leftBatches,
      const std::vector<RowVectorPtr>& rightBatches,
      const std::vector<std::string>& leftKeys,
      const std::vector<std::string>& rightKeys,
      const std::string& filter,
      const std::vector<std::string>& outputLayout,
      bool useTableScan) {
    auto ids = std::make_shared<core::PlanNodeIdGenerator>();
    auto rightPlan = PlanBuilder(ids).values(rightBatches).planNode();
    core::PlanNodeId scanId;
    PlanBuilder builder(ids);
    std::vector<std::shared_ptr<test::TempFilePath>> tempFiles;
    std::vector<std::shared_ptr<connector::ConnectorSplit>> splits;
    if (useTableScan) {
      auto flatLeft = flattenForDwrf(leftBatches, pool());
      if (!flatLeft.empty()) {
        tempFiles = makeFilePaths(1);
        writeToFile(tempFiles[0]->getPath(), flatLeft);
        splits = makeHiveConnectorSplits(tempFiles);
      }
      builder.tableScan(asRowType(leftBatches.front()->type()))
          .capturePlanNodeId(scanId);
    } else {
      builder.values(leftBatches);
    }
    auto plan = builder
                    .hashJoin(
                        leftKeys,
                        rightKeys,
                        rightPlan,
                        filter,
                        outputLayout,
                        spec.joinType,
                        spec.nullAware)
                    .planNode();
    AssertQueryBuilder query(plan);
    query.maxDrivers(1)
        .config(core::QueryConfig::kBufferManagerEnabled, "true")
        .config(core::QueryConfig::kBmHashJoinEnabled, "true")
        .config(core::QueryConfig::kSpillEnabled, "true")
        .config(core::QueryConfig::kJoinSpillEnabled, "true")
        .spillDirectory(spillDirectory_->path);
    if (useTableScan) {
      query.splits(scanId, splits);
    }
    return query.copyResults(pool());
  }

  SpillRunResult runBmSerialSpill(
      const JoinSpec& spec,
      const std::vector<RowVectorPtr>& leftBatches,
      const std::vector<RowVectorPtr>& rightBatches,
      const std::vector<std::string>& leftKeys,
      const std::vector<std::string>& rightKeys,
      const std::string& filter,
      const std::vector<std::string>& outputLayout,
      uint64_t poolCapBytes,
      uint32_t spillNumPartitionBits = 3,
      bool supportSkew = true,
      int32_t skewRowRatioThreshold = 100,
      uint64_t joinSpillMemoryThresholdBytes = 0) {
    BOLT_CHECK(!rightBatches.empty() && rightBatches.front() != nullptr);
    auto ids = std::make_shared<core::PlanNodeIdGenerator>();
    core::PlanNodeId joinId;
    auto rightPlan = std::make_shared<PausingValuesNode>(
        ids->next(), asRowType(rightBatches.front()->type()), rightBatches);
    auto plan = PlanBuilder(ids)
                    .values(leftBatches)
                    .hashJoin(
                        leftKeys,
                        rightKeys,
                        rightPlan,
                        filter,
                        outputLayout,
                        spec.joinType,
                        spec.nullAware)
                    .capturePlanNodeId(joinId)
                    .planNode();

    std::unordered_map<std::string, std::string> configs = {
        {core::QueryConfig::kBufferManagerEnabled, "true"},
        {core::QueryConfig::kBmHashJoinEnabled, "true"},
        {core::QueryConfig::kSpillEnabled, "true"},
        {core::QueryConfig::kJoinSpillEnabled, "true"},
        {core::QueryConfig::kSpillNumPartitionBits,
         std::to_string(spillNumPartitionBits)},
        {core::QueryConfig::kPreferredOutputBatchBytes,
         std::to_string(
             joinSpillMemoryThresholdBytes > 0 ? (512ULL << 10)
                                               : (256ULL << 10))},
        {core::QueryConfig::kOutputBatchMemoryReservationMultiple, "2"},
        {core::QueryConfig::kHashJoinSkewedPartitionEnabled,
         supportSkew ? "true" : "false"},
        {core::QueryConfig::kSkewRowCountRatioThreshold,
         std::to_string(skewRowRatioThreshold)},
    };
    if (joinSpillMemoryThresholdBytes > 0) {
      configs[core::QueryConfig::kJoinSpillMemoryThreshold] =
          std::to_string(joinSpillMemoryThresholdBytes);
    }
    // Use nullptr executor to mirror Gluten's single-threaded kSerial mode so
    // Task::resume() does not enqueue drivers onto a background pool.
    auto queryCtx =
        core::QueryCtx::create(nullptr, core::QueryConfig{std::move(configs)});
    queryCtx->testingOverrideMemoryPool(memory::memoryManager()->addRootPool(
        "bm-join-fuzz-spill",
        poolCapBytes > 0 ? poolCapBytes : memory::kMaxMemory,
        memory::MemoryReclaimer::create()));
    auto task = Task::create(
        "bm-join-fuzz-spill-task",
        core::PlanFragment{plan},
        0,
        std::move(queryCtx),
        Task::ExecutionMode::kSerial,
        Consumer{},
        0,
        common::SpillDiskOptions{
            .spillDirPath = spillDirectory_->path, .spillDirCreated = true});
    auto cancelGuard = folly::makeGuard([&]() {
      if (!task->isFinished()) {
        task->requestCancel();
      }
    });
    std::vector<RowVectorPtr> results;
    bool reclaimedOnce = false;
    for (;;) {
      ContinueFuture future = ContinueFuture::makeEmpty();
      auto batch = task->next(&future);
      if (batch) {
        auto copy =
            BaseVector::create<RowVector>(batch->type(), batch->size(), pool());
        copy->copy(batch.get(), 0, 0, batch->size());
        results.push_back(std::move(copy));
        continue;
      }
      if (future.valid()) {
        future.wait();
        continue;
      }
      if (!reclaimedOnce && !task->isFinished()) {
        reclaimedOnce = true;
        task->requestPause().wait();
        auto resumeGuard = folly::makeGuard([&]() { Task::resume(task); });
        memory::ScopedMemoryArbitrationContext arbCtx(task->pool());
        memory::MemoryReclaimer::Stats rStats;
        task->pool()->reclaim(0, 0, rStats);
        continue;
      }
      break;
    }
    EXPECT_TRUE(task->isFinished());
    const auto stats = task->taskStats();
    return SpillRunResult{
        .results = std::move(results),
        .buildSpilledRows = spilledRowsFor(stats, joinId, "BmHashBuild"),
        .probeSpilledRows = spilledRowsFor(stats, joinId, "BmHashProbe"),
    };
  }

  std::shared_ptr<core::HashJoinNode> makeSampleJoinNode(
      const JoinSpec& spec,
      const RowTypePtr& leftType,
      const RowTypePtr& rightType,
      const std::vector<std::string>& leftKeys,
      const std::vector<std::string>& rightKeys) {
    auto left = std::make_shared<core::ValuesNode>(
        "l",
        std::vector<RowVectorPtr>{std::dynamic_pointer_cast<RowVector>(
            BaseVector::create(leftType, 0, pool()))});
    auto right = std::make_shared<core::ValuesNode>(
        "r",
        std::vector<RowVectorPtr>{std::dynamic_pointer_cast<RowVector>(
            BaseVector::create(rightType, 0, pool()))});
    std::vector<core::FieldAccessTypedExprPtr> lk;
    std::vector<core::FieldAccessTypedExprPtr> rk;
    for (size_t i = 0; i < leftKeys.size(); ++i) {
      lk.push_back(std::make_shared<core::FieldAccessTypedExpr>(
          leftType->findChild(leftKeys[i]), leftKeys[i]));
      rk.push_back(std::make_shared<core::FieldAccessTypedExpr>(
          rightType->findChild(rightKeys[i]), rightKeys[i]));
    }
    return std::make_shared<core::HashJoinNode>(
        "j",
        spec.joinType,
        spec.nullAware,
        lk,
        rk,
        nullptr,
        left,
        right,
        ROW({}, {}));
  }

  uint64_t computeSpillPoolCap(
      const JoinSpec& spec,
      const RowTypePtr& leftType,
      const RowTypePtr& rightType,
      const std::vector<std::string>& leftKeys,
      const std::vector<std::string>& rightKeys,
      uint64_t totalRightRows) {
    auto node =
        makeSampleJoinNode(spec, leftType, rightType, leftKeys, rightKeys);
    auto schema = detail::makeBmHashBuildSchema(node);
    const auto est = detail::estimateBmBuildTableAdmission(
        schema,
        std::max<uint64_t>(1, totalRightRows),
        256ULL << 10,
        2,
        /*buildDataBytes=*/1ULL << 20);
    // MemoryPoolImpl::maybeReserve rounds increments up to 8 MiB multiples, and
    // canBulkRead() probes unloadedBytes * 2 (also rounded to >= 8 MiB).
    const uint64_t roundedReserve =
        bits::roundUp(est.reservationBytes, 8ULL << 20);
    return roundedReserve + (12ULL << 20);
  }

  std::shared_ptr<TempDirectoryPath> spillDirectory_;
};

TEST_F(BmHashJoinFuzzTest, DeterministicCornerMatrix) {
  auto leftType = ROW({"lk", "lv"}, {BIGINT(), BIGINT()});
  auto rightType = ROW({"rk", "rv"}, {BIGINT(), BIGINT()});

  struct Dataset {
    std::string name;
    std::vector<RowVectorPtr> left;
    std::vector<RowVectorPtr> right;
    bool expectSpillWhenMultiBatch;
  };

  auto emptyLeft = std::dynamic_pointer_cast<RowVector>(
      BaseVector::create(leftType, 0, pool()));
  auto emptyRight = std::dynamic_pointer_cast<RowVector>(
      BaseVector::create(rightType, 0, pool()));

  std::vector<std::optional<int64_t>> skewRKeys;
  std::vector<std::optional<int64_t>> skewRVals;
  for (int i = 0; i < 90; ++i) {
    skewRKeys.push_back(1);
    skewRVals.push_back(i);
  }
  for (int i = 0; i < 10; ++i) {
    skewRKeys.push_back(i % 2 == 0 ? std::nullopt : std::optional<int64_t>(i));
    skewRVals.push_back(i - 5);
  }
  std::vector<std::optional<int64_t>> skewLKeys;
  std::vector<std::optional<int64_t>> skewLVals;
  for (int i = 0; i < 30; ++i) {
    skewLKeys.push_back(
        i < 15 ? std::optional<int64_t>(1)
               : (i % 3 == 0 ? std::nullopt : std::optional<int64_t>(i)));
    skewLVals.push_back(i - 10);
  }

  // Split multi-batch datasets into >= 2 batches so BmHashBuild uses 8 x 1 MiB
  // partitions and triggers real spill under computeSpillPoolCap().
  const std::vector<Dataset> datasets = {
      {"empty_right",
       {makeRowVector(
           {"lk", "lv"},
           {makeNullableFlatVector<int64_t>({1, std::nullopt, 2}),
            makeNullableFlatVector<int64_t>({5, std::nullopt, -3})})},
       {emptyRight},
       false},
      {"right_null_and_ten_vs_left_one_two",
       {makeRowVector(
           {"lk", "lv"},
           {makeFlatVector<int64_t>({1, 2}),
            makeFlatVector<int64_t>({10, -1})})},
       {makeRowVector(
            {"rk", "rv"},
            {makeNullableFlatVector<int64_t>({std::nullopt}),
             makeNullableFlatVector<int64_t>({1})}),
        makeRowVector(
            {"rk", "rv"},
            {makeNullableFlatVector<int64_t>({10}),
             makeNullableFlatVector<int64_t>({2})})},
       false},
      {"right_null_and_ten_vs_empty_left",
       {emptyLeft},
       {makeRowVector(
           {"rk", "rv"},
           {makeNullableFlatVector<int64_t>({std::nullopt, 10}),
            makeNullableFlatVector<int64_t>({1, 2})})},
       false},
      {"sparse_right_empty_buckets",
       {makeRowVector(
           {"lk", "lv"},
           {makeNullableFlatVector<int64_t>(
                {std::nullopt, 0, 1, 2, 3, 4, 5, 6, 7, 42, 99}),
            makeNullableFlatVector<int64_t>(
                {1, 2, 3, 4, -5, std::nullopt, 7, 8, 9, 10, 11})})},
       {makeRowVector(
            {"rk", "rv"},
            {makeFlatVector<int64_t>({42}), makeFlatVector<int64_t>({3})}),
        makeRowVector(
            {"rk", "rv"},
            {makeFlatVector<int64_t>({99}), makeFlatVector<int64_t>({-4})})},
       false},
      {"many_to_many_duplicates_with_nulls",
       {makeRowVector(
           {"lk", "lv"},
           {makeNullableFlatVector<int64_t>(
                {1, 1, 2, 2, std::nullopt, 3, 4, std::nullopt}),
            makeNullableFlatVector<int64_t>(
                {1, -1, std::nullopt, 2, 3, 4, 0, std::nullopt})})},
       {makeRowVector(
            {"rk", "rv"},
            {makeNullableFlatVector<int64_t>(
                 {1, 1, std::nullopt, 2, 10, 11, 12, 13}),
             makeNullableFlatVector<int64_t>(
                 {2, -2, 1, std::nullopt, 5, 6, 7, 8})}),
        makeRowVector(
            {"rk", "rv"},
            {makeNullableFlatVector<int64_t>(
                 {2, 3, 5, std::nullopt, 14, 15, 16, 17}),
             makeNullableFlatVector<int64_t>({4, 1, 2, -1, 9, 10, 11, 12})})},
       true},
      {"heavy_skew_90pct_and_nulls",
       {makeRowVector(
           {"lk", "lv"},
           {makeNullableFlatVector<int64_t>(skewLKeys),
            makeNullableFlatVector<int64_t>(skewLVals)})},
       {makeRowVector(
            {"rk", "rv"},
            {makeNullableFlatVector<int64_t>(
                 std::vector<std::optional<int64_t>>(
                     skewRKeys.begin(), skewRKeys.begin() + 50)),
             makeNullableFlatVector<int64_t>(
                 std::vector<std::optional<int64_t>>(
                     skewRVals.begin(), skewRVals.begin() + 50))}),
        makeRowVector(
            {"rk", "rv"},
            {makeNullableFlatVector<int64_t>(
                 std::vector<std::optional<int64_t>>(
                     skewRKeys.begin() + 50, skewRKeys.end())),
             makeNullableFlatVector<int64_t>(
                 std::vector<std::optional<int64_t>>(
                     skewRVals.begin() + 50, skewRVals.end()))})},
       true},
  };

  const std::vector<std::string> filters = {
      "",
      "lv + rv > 0",
      "coalesce(lv, -1) <> coalesce(rv, -2)",
  };

  for (const auto& spec : allLegalJoinSpecs()) {
    for (const auto& filter : filters) {
      if (spec.joinType == core::JoinType::kRightSemiProject &&
          spec.nullAware && !filter.empty()) {
        // HashJoinNode forbids extra filter on null-aware RIGHT_SEMI_PROJECT.
        continue;
      }
      const bool canSpill = !(
          (isAntiJoin(spec.joinType) || isLeftSemiProjectJoin(spec.joinType)) &&
          spec.nullAware && !filter.empty());
      for (int32_t proj = 0; proj < 3; ++proj) {
        const auto layout =
            buildOutputLayout(spec.joinType, leftType, rightType, proj);
        for (const auto& ds : datasets) {
          SCOPED_TRACE(fmt::format(
              "join={} nullAware={} filter='{}' proj={} ds={}",
              core::joinTypeName(spec.joinType),
              spec.nullAware,
              filter,
              proj,
              ds.name));
          auto expected = runLegacyOracle(
              spec, ds.left, ds.right, {"lk"}, {"rk"}, filter, layout);
          auto resident = runBmResident(
              spec,
              ds.left,
              ds.right,
              {"lk"},
              {"rk"},
              filter,
              layout,
              /*useTableScan=*/true);
          test::assertEqualResults(
              expected ? std::vector<RowVectorPtr>{expected}
                       : std::vector<RowVectorPtr>{},
              resident ? std::vector<RowVectorPtr>{resident}
                       : std::vector<RowVectorPtr>{});

          if (canSpill) {
            auto spillRes = runBmSerialSpill(
                spec,
                ds.left,
                ds.right,
                {"lk"},
                {"rk"},
                filter,
                layout,
                /*poolCapBytes=*/0);
            const bool hasRetainedBuildRows = ds.name != "empty_right" &&
                !(isAntiJoin(spec.joinType) && spec.nullAware &&
                  filter.empty() && ds.name != "sparse_right_empty_buckets");
            if (hasRetainedBuildRows) {
              EXPECT_GT(spillRes.buildSpilledRows, 0);
            }
            test::assertEqualResults(
                expected ? std::vector<RowVectorPtr>{expected}
                         : std::vector<RowVectorPtr>{},
                spillRes.results);
          }
        }
      }
    }
  }
}

TEST_F(BmHashJoinFuzzTest, SeededVectorFuzzDifferential) {
  const int32_t numSeeds = getFuzzSeedCount();
  const std::vector<std::vector<TypePtr>> keyProfiles = {
      {SMALLINT()}, // kArray
      {INTEGER()}, // kArray
      {BIGINT()}, // kArray / kNormalizedKey
      {DOUBLE(), BIGINT()}, // kNormalizedKey / kHash
      {VARCHAR(), BIGINT()}, // kNormalizedKey / kHash
      {VARCHAR()}, // non-inline strings (>12B) -> kHash / kArray
      {HUGEINT()}, // kHash
      {TIMESTAMP()}, // kHash
      {INTEGER(), SMALLINT(), VARCHAR()}, // 3-column composite
  };
  const std::vector<TypePtr> complexTypes = {
      ARRAY(INTEGER()),
      MAP(VARCHAR(), INTEGER()),
      ROW({"a", "b"}, {INTEGER(), VARCHAR()}),
  };
  const std::vector<double> nullRatios = {0.0, 0.15, 0.5, 1.0};

  for (int32_t seed = 1; seed <= numSeeds; ++seed) {
    std::mt19937 rng(static_cast<uint32_t>(seed));
    const auto& spec = allLegalJoinSpecs()[seed % allLegalJoinSpecs().size()];
    // Null-aware joins allow only 1 join key.
    const auto& keyTypes = spec.nullAware
        ? keyProfiles[seed % 3 == 0 ? 5 : (seed % 3 == 1 ? 2 : 1)]
        : keyProfiles[rng() % keyProfiles.size()];
    const size_t numComplex = rng() % 3;
    const double nullRatio = nullRatios[rng() % nullRatios.size()];

    std::vector<std::string> leftNames;
    std::vector<TypePtr> leftTypes;
    std::vector<std::string> rightNames;
    std::vector<TypePtr> rightTypes;
    std::vector<std::string> leftKeys;
    std::vector<std::string> rightKeys;
    for (size_t i = 0; i < keyTypes.size(); ++i) {
      auto lk = "lk" + std::to_string(i);
      auto rk = "rk" + std::to_string(i);
      leftKeys.push_back(lk);
      rightKeys.push_back(rk);
      leftNames.push_back(lk);
      leftTypes.push_back(keyTypes[i]);
      rightNames.push_back(rk);
      rightTypes.push_back(keyTypes[i]);
    }
    for (size_t i = 0; i < numComplex; ++i) {
      const auto& ct = complexTypes[(seed + i) % complexTypes.size()];
      leftNames.push_back("lc" + std::to_string(i));
      leftTypes.push_back(ct);
      rightNames.push_back("rc" + std::to_string(i));
      rightTypes.push_back(ct);
    }
    auto leftType = ROW(std::move(leftNames), std::move(leftTypes));
    auto rightType = ROW(std::move(rightNames), std::move(rightTypes));

    VectorFuzzer::Options opts;
    opts.nullRatio = nullRatio;
    opts.stringLength = 24;
    opts.stringVariableLength = true;
    opts.containerLength = 4;
    opts.containerVariableLength = true;
    opts.containerHasNulls = true;
    opts.dictionaryHasNulls = true;
    opts.complexElementsMaxSize = 100;
    VectorFuzzer fuzzer(opts, pool(), static_cast<size_t>(seed * 97 + 13));

    const int32_t numLeftBatches = 1 + static_cast<int32_t>(rng() % 5);
    const int32_t numRightBatches = 2 + static_cast<int32_t>(rng() % 4);
    std::vector<RowVectorPtr> leftBatches;
    std::vector<RowVectorPtr> rightBatches;
    uint64_t totalRightRows = 0;
    for (int32_t b = 0; b < numLeftBatches; ++b) {
      const vector_size_t n =
          (b == 1 && numLeftBatches >= 3) ? 0 : (1 + (rng() % 80));
      auto vec = fuzzer.fuzzInputRow(leftType);
      vec->resize(n);
      if (n > 0 && (seed % 3 == 0) && b == 0) {
        std::vector<VectorPtr> children = vec->children();
        children[0] = std::make_shared<LazyVector>(
            pool(),
            children[0]->type(),
            n,
            std::make_unique<SimpleVectorLoader>(children[0]));
        vec = std::make_shared<RowVector>(
            pool(), leftType, nullptr, n, std::move(children));
      }
      leftBatches.push_back(std::move(vec));
    }
    for (int32_t b = 0; b < numRightBatches; ++b) {
      const vector_size_t n = 1 + (rng() % 80);
      auto vec = fuzzer.fuzzInputRow(rightType);
      vec->resize(n);
      if (n > 0 && (seed % 4 == 0) && b == 0) {
        std::vector<VectorPtr> children = vec->children();
        children[0] = std::make_shared<LazyVector>(
            pool(),
            children[0]->type(),
            n,
            std::make_unique<SimpleVectorLoader>(children[0]));
        vec = std::make_shared<RowVector>(
            pool(), rightType, nullptr, n, std::move(children));
      }
      totalRightRows += n;
      rightBatches.push_back(std::move(vec));
    }

    const int32_t projKind = seed % 2;
    const auto layout =
        buildOutputLayout(spec.joinType, leftType, rightType, projKind);
    const bool useTableScan =
        isDwrfCompatibleRowType(leftType) && (seed % 2 == 0);

    SCOPED_TRACE(fmt::format(
        "seed={} join={} nullAware={} nullRatio={} keys={} complex={} "
        "proj={} tableScan={}",
        seed,
        core::joinTypeName(spec.joinType),
        spec.nullAware,
        nullRatio,
        keyTypes.size(),
        numComplex,
        projKind,
        useTableScan));

    auto expected = runLegacyOracle(
        spec, leftBatches, rightBatches, leftKeys, rightKeys, "", layout);
    auto resident = runBmResident(
        spec,
        leftBatches,
        rightBatches,
        leftKeys,
        rightKeys,
        "",
        layout,
        useTableScan);
    test::assertEqualResults(
        expected ? std::vector<RowVectorPtr>{expected}
                 : std::vector<RowVectorPtr>{},
        resident ? std::vector<RowVectorPtr>{resident}
                 : std::vector<RowVectorPtr>{});

    auto spillRes = runBmSerialSpill(
        spec,
        leftBatches,
        rightBatches,
        leftKeys,
        rightKeys,
        "",
        layout,
        /*poolCapBytes=*/0);
    // Compute exact retained build rows rather than approximating from
    // nullRatio (VectorFuzzer can emit constant-NULL key columns).
    const bool retainNullKeys = isRightJoin(spec.joinType) ||
        isFullJoin(spec.joinType) || isRightSemiProjectJoin(spec.joinType) ||
        (isAntiJoin(spec.joinType) && spec.nullAware);
    bool hasAnyNullKey = false;
    uint64_t retainedRightRows = 0;
    for (const auto& batch : rightBatches) {
      if (!batch || batch->size() == 0) {
        continue;
      }
      SelectivityVector nonNull(batch->size(), true);
      DecodedVector decoded;
      for (size_t k = 0; k < rightKeys.size(); ++k) {
        auto keyVec = batch->childAt(k)->loadedVector();
        decoded.decode(*keyVec, nonNull);
        if (decoded.mayHaveNulls()) {
          nonNull.applyToSelected([&](vector_size_t row) {
            if (decoded.isNullAt(row)) {
              nonNull.setValid(row, false);
              hasAnyNullKey = true;
            }
          });
          nonNull.updateBounds();
        }
      }
      retainedRightRows += retainNullKeys
          ? static_cast<uint64_t>(batch->size())
          : static_cast<uint64_t>(nonNull.countSelected());
    }
    const bool shortCircuitsNullAnti =
        isAntiJoin(spec.joinType) && spec.nullAware && hasAnyNullKey;
    if (retainedRightRows > 0 && !shortCircuitsNullAnti) {
      EXPECT_GT(spillRes.buildSpilledRows, 0);
    }
    test::assertEqualResults(
        expected ? std::vector<RowVectorPtr>{expected}
                 : std::vector<RowVectorPtr>{},
        spillRes.results);
  }
}

TEST_F(BmHashJoinFuzzTest, SkewedMultiRangeDifferential) {
  // Build side puts 90,000 rows of hot key rk=1 across 4 batches (~8-12 MiB in
  // one bucket across 3 chunks of 4 MiB) plus 8 normal rows {2..9}.
  // Admission reserves the guaranteed kHash directory (~10 MiB quantized with
  // row pointers) and prepareRound probes canBulkRead(1). After PausingValues
  // triggers real reclaim(0) into kRouteOnly, parent P(1) fails canBulkRead(1)
  // under a 24 MiB cap (10 + 16 = 26 > 24), detects skew
  // (90000 >> median * 100), and splits into chunk-aligned kRange slices
  // (1 chunk = 4 MiB each -> 10 + 8 = 18 <= 24).
  auto leftType = ROW({"lk", "lv"}, {BIGINT(), BIGINT()});
  auto rightType =
      ROW({"rk", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9"},
          {BIGINT(),
           BIGINT(),
           BIGINT(),
           BIGINT(),
           BIGINT(),
           BIGINT(),
           BIGINT(),
           BIGINT(),
           BIGINT(),
           BIGINT()});

  constexpr int32_t kNumSkewBatches = 4;
  constexpr int32_t kSkewRowsPerBatch = 22500;
  std::vector<RowVectorPtr> rightBatches;
  rightBatches.reserve(kNumSkewBatches);
  for (int32_t b = 0; b < kNumSkewBatches; ++b) {
    const int32_t extraRows = (b == 0) ? 8 : 0;
    const int32_t numRows = kSkewRowsPerBatch + extraRows;
    std::vector<int64_t> rk(numRows);
    std::vector<int64_t> r1(numRows);
    std::vector<int64_t> filler(numRows);
    for (int32_t i = 0; i < kSkewRowsPerBatch; ++i) {
      rk[i] = 1;
      r1[i] = ((b + i) % 2 == 0) ? 10 : -10;
      filler[i] = b * kSkewRowsPerBatch + i;
    }
    for (int32_t k = 0; k < extraRows; ++k) {
      rk[kSkewRowsPerBatch + k] = 2 + k;
      r1[kSkewRowsPerBatch + k] = (k % 2 == 0) ? 5 : -5;
      filler[kSkewRowsPerBatch + k] = 100000 + k;
    }
    rightBatches.push_back(makeRowVector(
        rightType->names(),
        {makeFlatVector<int64_t>(rk),
         makeFlatVector<int64_t>(r1),
         makeFlatVector<int64_t>(filler),
         makeFlatVector<int64_t>(filler),
         makeFlatVector<int64_t>(filler),
         makeFlatVector<int64_t>(filler),
         makeFlatVector<int64_t>(filler),
         makeFlatVector<int64_t>(filler),
         makeFlatVector<int64_t>(filler),
         makeFlatVector<int64_t>(filler)}));
  }

  std::vector<std::optional<int64_t>> lKeys = {
      1, 1, 2, 3, 4, 999, std::nullopt};
  std::vector<int64_t> lVals = {5, -20, 1, 2, 3, 4, 5};
  const uint64_t leftRows = lKeys.size();
  std::vector<RowVectorPtr> leftBatches = {makeRowVector(
      {"lk", "lv"},
      {makeNullableFlatVector<int64_t>(lKeys),
       makeFlatVector<int64_t>(lVals)})};

  const std::vector<std::pair<core::JoinType, std::string>> cases = {
      {core::JoinType::kInner, ""},
      {core::JoinType::kLeft, ""},
      {core::JoinType::kLeft, "lv + r1 > 0"},
      {core::JoinType::kRight, ""},
      {core::JoinType::kFull, ""},
  };

  for (const auto& [joinType, filter] : cases) {
    const JoinSpec spec{joinType, false};
    const auto layout = buildOutputLayout(joinType, leftType, rightType, 0);
    SCOPED_TRACE(fmt::format(
        "join={} filter='{}'", core::joinTypeName(joinType), filter));
    auto expected = runLegacyOracle(
        spec, leftBatches, rightBatches, {"lk"}, {"rk"}, filter, layout);
    auto spillRes = runBmSerialSpill(
        spec,
        leftBatches,
        rightBatches,
        {"lk"},
        {"rk"},
        filter,
        layout,
        /*poolCapBytes=*/24ULL << 20,
        /*spillNumPartitionBits=*/3,
        /*supportSkew=*/true,
        /*skewRowRatioThreshold=*/100,
        /*joinSpillMemoryThresholdBytes=*/8ULL << 20);
    EXPECT_GE(spillRes.buildSpilledRows, 90000);
    if (joinType == core::JoinType::kLeft ||
        joinType == core::JoinType::kFull) {
      // matchFlagSpiller_ writes per-slice match flags across >= 3 ranges, so
      // total probe spilled rows strictly exceeds leftRows.
      EXPECT_GT(spillRes.probeSpilledRows, leftRows);
    }
    test::assertEqualResults(
        expected ? std::vector<RowVectorPtr>{expected}
                 : std::vector<RowVectorPtr>{},
        spillRes.results);
  }
}

TEST_F(BmHashJoinFuzzTest, HighDuplicationSemiAndAntiParity) {
  constexpr int32_t kNumBatches = 4;
  constexpr int32_t kRowsPerBatch = 512;

  std::vector<RowVectorPtr> rightBatches;
  for (int32_t b = 0; b < kNumBatches; ++b) {
    std::vector<std::optional<int64_t>> k1(kRowsPerBatch);
    std::vector<std::optional<std::string>> k2(kRowsPerBatch);
    std::vector<std::optional<std::string>> k3(kRowsPerBatch);
    std::vector<int64_t> payload(kRowsPerBatch, b);
    for (int32_t i = 0; i < kRowsPerBatch; ++i) {
      if (i % 37 == 0) {
        k1[i] = std::nullopt;
      } else {
        k1[i] = i % 16;
      }
      if (i % 41 == 0) {
        k2[i] = std::nullopt;
      } else {
        k2[i] = "str_key_payload_" + std::to_string(i % 8);
      }
      k3[i] = "bin_key_" + std::to_string(i % 4);
    }
    auto k3Vec = makeNullableFlatVector<StringView>(
        std::vector<std::optional<StringView>>(kRowsPerBatch), VARBINARY());
    for (int32_t i = 0; i < kRowsPerBatch; ++i) {
      k3Vec->set(i, StringView(*k3[i]));
    }
    rightBatches.push_back(makeRowVector(
        {"rk1", "rk2", "rk3", "rv"},
        {makeNullableFlatVector<int64_t>(k1),
         makeNullableFlatVector<std::string>(k2),
         k3Vec,
         makeFlatVector<int64_t>(payload)}));
  }

  std::vector<std::optional<int64_t>> lk1(64);
  std::vector<std::optional<std::string>> lk2(64);
  auto lk3Vec = makeNullableFlatVector<StringView>(
      std::vector<std::optional<StringView>>(64), VARBINARY());
  std::vector<int64_t> lv(64);
  for (int32_t i = 0; i < 64; ++i) {
    lk1[i] = (i % 13 == 0) ? std::nullopt : std::optional<int64_t>(i % 24);
    lk2[i] = (i % 17 == 0) ? std::nullopt
                           : std::optional<std::string>(
                                 "str_key_payload_" + std::to_string(i % 12));
    auto s = "bin_key_" + std::to_string(i % 6);
    lk3Vec->set(i, StringView(s));
    lv[i] = i;
  }
  std::vector<RowVectorPtr> leftBatches = {makeRowVector(
      {"lk1", "lk2", "lk3", "lv"},
      {makeNullableFlatVector<int64_t>(lk1),
       makeNullableFlatVector<std::string>(lk2),
       lk3Vec,
       makeFlatVector<int64_t>(lv)})};

  auto leftType = asRowType(leftBatches[0]->type());
  auto rightType = asRowType(rightBatches[0]->type());
  const std::vector<JoinSpec> specs = {
      {core::JoinType::kLeftSemiFilter, false},
      {core::JoinType::kLeftSemiProject, false},
      {core::JoinType::kLeftSemiProject, true},
      {core::JoinType::kAnti, false},
      {core::JoinType::kAnti, true},
  };
  for (const auto& spec : specs) {
    const auto layout =
        buildOutputLayout(spec.joinType, leftType, rightType, 0);
    // Null-aware HashJoinNode allows only a single join key.
    const std::vector<std::string> leftKeys = spec.nullAware
        ? std::vector<std::string>{"lk2"}
        : std::vector<std::string>{"lk1", "lk2", "lk3"};
    const std::vector<std::string> rightKeys = spec.nullAware
        ? std::vector<std::string>{"rk2"}
        : std::vector<std::string>{"rk1", "rk2", "rk3"};
    SCOPED_TRACE(fmt::format(
        "join={} nullAware={}",
        core::joinTypeName(spec.joinType),
        spec.nullAware));
    auto expected = runLegacyOracle(
        spec, leftBatches, rightBatches, leftKeys, rightKeys, "", layout);
    auto resident = runBmResident(
        spec,
        leftBatches,
        rightBatches,
        leftKeys,
        rightKeys,
        "",
        layout,
        /*useTableScan=*/true);
    test::assertEqualResults(
        expected ? std::vector<RowVectorPtr>{expected}
                 : std::vector<RowVectorPtr>{},
        resident ? std::vector<RowVectorPtr>{resident}
                 : std::vector<RowVectorPtr>{});

    auto spillRes = runBmSerialSpill(
        spec,
        leftBatches,
        rightBatches,
        leftKeys,
        rightKeys,
        "",
        layout,
        /*poolCapBytes=*/0);
    test::assertEqualResults(
        expected ? std::vector<RowVectorPtr>{expected}
                 : std::vector<RowVectorPtr>{},
        spillRes.results);
  }
}

} // namespace
} // namespace bytedance::bolt::exec::bm
