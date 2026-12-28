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

#include <memory>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

#include "bolt/common/file/FileSystems.h"
#include "bolt/common/memory/Memory.h"
#include "bolt/common/memory/MemoryArbitrator.h"
#include "bolt/core/PlanFragment.h"
#include "bolt/core/QueryConfig.h"
#include "bolt/exec/LocalPlanner.h"
#include "bolt/exec/PlanNodeStats.h"
#include "bolt/exec/RoundRobinPartitionFunction.h"
#include "bolt/exec/Task.h"
#include "bolt/exec/bm/BmHashBuild.h"
#include "bolt/exec/tests/utils/AssertQueryBuilder.h"
#include "bolt/exec/tests/utils/HiveConnectorTestBase.h"
#include "bolt/exec/tests/utils/PlanBuilder.h"
#include "bolt/exec/tests/utils/TempDirectoryPath.h"

namespace bytedance::bolt::exec::bm {
namespace {

using bytedance::bolt::exec::test::AssertQueryBuilder;
using bytedance::bolt::exec::test::HiveConnectorTestBase;
using bytedance::bolt::exec::test::PlanBuilder;
using bytedance::bolt::exec::test::TempDirectoryPath;

class BmHashJoinE2ETest : public HiveConnectorTestBase {
 protected:
  void SetUp() override {
    HiveConnectorTestBase::SetUp();
    spillDirectory_ = TempDirectoryPath::create();
  }

  std::unordered_map<std::string, std::string> bmConfigs(
      std::unordered_map<std::string, std::string> extra = {}) {
    extra[core::QueryConfig::kBufferManagerEnabled] = "true";
    extra[core::QueryConfig::kBmHashJoinEnabled] = "true";
    extra.try_emplace(core::QueryConfig::kSpillEnabled, "true");
    extra.try_emplace(core::QueryConfig::kJoinSpillEnabled, "true");
    return extra;
  }

  static const OperatorStats* findOperatorStats(
      const TaskStats& taskStats,
      const core::PlanNodeId& planNodeId,
      const std::string& operatorType) {
    for (const auto& pipeline : taskStats.pipelineStats) {
      for (const auto& op : pipeline.operatorStats) {
        if (op.planNodeId == planNodeId && op.operatorType == operatorType) {
          return &op;
        }
      }
    }
    return nullptr;
  }

  std::vector<RowVectorPtr> runSerialTask(
      const core::PlanNodePtr& plan,
      std::unordered_map<std::string, std::string> configs,
      uint64_t queryPoolCap,
      std::shared_ptr<Task>& outTask,
      const std::unordered_map<
          core::PlanNodeId,
          std::vector<std::shared_ptr<connector::ConnectorSplit>>>& splits =
          {}) {
    auto queryCtx = core::QueryCtx::create(
        driverExecutor_.get(), core::QueryConfig{std::move(configs)});
    if (queryPoolCap > 0) {
      queryCtx->testingOverrideMemoryPool(memory::memoryManager()->addRootPool(
          "bm-join-e2e-serial",
          queryPoolCap,
          memory::MemoryReclaimer::create()));
    }
    auto task = Task::create(
        "bm-join-e2e-serial-task",
        core::PlanFragment{plan},
        /*destination=*/0,
        std::move(queryCtx),
        Task::ExecutionMode::kSerial,
        Consumer{},
        /*memoryArbitrationPriority=*/0,
        common::SpillDiskOptions{
            .spillDirPath = spillDirectory_->path, .spillDirCreated = true});
    for (const auto& [nodeId, nodeSplits] : splits) {
      for (const auto& split : nodeSplits) {
        auto splitCopy = split;
        task->addSplit(nodeId, exec::Split{std::move(splitCopy)});
      }
      task->noMoreSplits(nodeId);
    }

    std::vector<RowVectorPtr> results;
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
      break;
    }
    outTask = task;
    return results;
  }

  std::shared_ptr<TempDirectoryPath> spillDirectory_;
};

TEST_F(BmHashJoinE2ETest, SerialModeResidentAndForcedSpillDefaultCodec) {
  std::vector<RowVectorPtr> rightBatches;
  std::vector<RowVectorPtr> leftBatches;
  for (int b = 0; b < 4; ++b) {
    std::vector<int64_t> rKeys(256);
    std::iota(rKeys.begin(), rKeys.end(), b * 256);
    std::vector<std::string> rVals(256);
    for (int i = 0; i < 256; ++i) {
      const int id = b * 256 + i;
      rVals[i] = "r_" + std::to_string(id) + "_" +
          std::string(1000, static_cast<char>('a' + (i % 26)));
    }
    rightBatches.push_back(makeRowVector(
        {"rk", "rv"},
        {makeFlatVector<int64_t>(rKeys), makeFlatVector<std::string>(rVals)}));

    std::vector<int64_t> lKeys(256);
    std::iota(lKeys.begin(), lKeys.end(), b * 256 - 64);
    std::vector<std::string> lVals(256);
    for (int i = 0; i < 256; ++i) {
      lVals[i] = "l_" + std::to_string(b * 256 - 64 + i);
    }
    leftBatches.push_back(makeRowVector(
        {"lk", "lv"},
        {makeFlatVector<int64_t>(lKeys), makeFlatVector<std::string>(lVals)}));
  }

  auto ids = std::make_shared<core::PlanNodeIdGenerator>();
  core::PlanNodeId joinId;
  auto rightPlan = PlanBuilder(ids).values(rightBatches).planNode();
  auto plan = PlanBuilder(ids)
                  .values(leftBatches)
                  .hashJoin(
                      {"lk"},
                      {"rk"},
                      rightPlan,
                      "",
                      {"lk", "lv", "rk", "rv"},
                      core::JoinType::kFull)
                  .capturePlanNodeId(joinId)
                  .planNode();

  auto expected = AssertQueryBuilder(plan)
                      .maxDrivers(1)
                      .config(core::QueryConfig::kSpillEnabled, "false")
                      .copyResults(pool());

  // Resident kSerial (default spill_compression_codec = "none").
  {
    std::shared_ptr<Task> task;
    auto actual = runSerialTask(plan, bmConfigs(), /*queryPoolCap=*/0, task);
    test::assertEqualResults({expected}, actual);
    const auto stats = task->taskStats();
    EXPECT_NE(nullptr, findOperatorStats(stats, joinId, "BmHashBuild"));
    EXPECT_NE(nullptr, findOperatorStats(stats, joinId, "BmHashProbe"));
    EXPECT_EQ(0, findOperatorStats(stats, joinId, "BmHashBuild")->spilledRows);
  }

  // Forced-spill kSerial under a capped root pool (no
  // TestScopedSpillInjection). Admission now reserves only the guaranteed kHash
  // directory (quantized to 8 MiB via MemoryPoolImpl::maybeReserve's
  // kGrowthQuantum). With 1000-byte non-inline right strings, heapBlockSize
  // scales to 4 MiB, so 8 resident partitions hold 8 * (1 + 4) = 40 MiB:
  // addInput stays resident (40 + 1 <= 47 MiB, avoiding mid-build spill),
  // tryPublishResident fails (40 + 8 = 48 > 47 MiB -> spills all 1024 rows in
  // one pass), and single-partition restore succeeds (8 + 8 + 1 = 17 <= 47).
  {
    std::shared_ptr<Task> task;
    auto configs = bmConfigs({
        {core::QueryConfig::kSpillNumPartitionBits, "3"},
        {core::QueryConfig::kPreferredOutputBatchBytes,
         std::to_string(512ULL << 10)},
        {core::QueryConfig::kOutputBatchMemoryReservationMultiple, "2"},
    });
    auto actual = runSerialTask(plan, std::move(configs), 47ULL << 20, task);
    test::assertEqualResults({expected}, actual);
    const auto stats = task->taskStats();
    const auto* buildStats = findOperatorStats(stats, joinId, "BmHashBuild");
    const auto* probeStats = findOperatorStats(stats, joinId, "BmHashProbe");
    ASSERT_NE(nullptr, buildStats);
    ASSERT_NE(nullptr, probeStats);
    EXPECT_EQ(1024, buildStats->spilledRows);
    EXPECT_GT(probeStats->spilledRows, 0);
  }
}

TEST_F(BmHashJoinE2ETest, DynamicFiltersAndRightSemiGuards) {
  auto leftType = ROW({"lk"}, {BIGINT()});
  auto rightType = ROW({"rk"}, {BIGINT()});

  // 1) INNER and LEFT_SEMI_FILTER push down dynamic filters and replace join.
  {
    auto leftData = makeRowVector(
        {"lk"}, {makeFlatVector<int64_t>({1, 2, 3, 4, 5, 100, 200, 300})});
    auto rightData = makeRowVector({"rk"}, {makeFlatVector<int64_t>({2, 4})});
    auto files = makeFilePaths(1);
    writeToFile(files[0]->getPath(), {leftData});
    auto splits = makeHiveConnectorSplits(files);

    for (const auto joinType :
         {core::JoinType::kInner, core::JoinType::kLeftSemiFilter}) {
      SCOPED_TRACE(core::joinTypeName(joinType));
      auto ids = std::make_shared<core::PlanNodeIdGenerator>();
      core::PlanNodeId scanId;
      core::PlanNodeId joinId;
      auto rightPlan = PlanBuilder(ids).values({rightData}).planNode();
      auto plan = PlanBuilder(ids)
                      .tableScan(leftType)
                      .capturePlanNodeId(scanId)
                      .hashJoin({"lk"}, {"rk"}, rightPlan, "", {"lk"}, joinType)
                      .capturePlanNodeId(joinId)
                      .planNode();

      std::shared_ptr<Task> task;
      auto actual = AssertQueryBuilder(plan)
                        .maxDrivers(1)
                        .configs(bmConfigs())
                        .spillDirectory(spillDirectory_->path)
                        .splits(scanId, splits)
                        .copyResults(pool(), task);

      auto expectedIds = std::make_shared<core::PlanNodeIdGenerator>();
      auto expected =
          AssertQueryBuilder(
              PlanBuilder(expectedIds)
                  .values({leftData})
                  .hashJoin(
                      {"lk"},
                      {"rk"},
                      PlanBuilder(expectedIds).values({rightData}).planNode(),
                      "",
                      {"lk"},
                      joinType)
                  .planNode())
              .maxDrivers(1)
              .config(core::QueryConfig::kSpillEnabled, "false")
              .copyResults(pool());
      test::assertEqualResults({expected}, {actual});

      const auto stats = task->taskStats();
      const auto* scanStats = findOperatorStats(stats, scanId, "TableScan");
      const auto* probeStats = findOperatorStats(stats, joinId, "BmHashProbe");
      ASSERT_NE(nullptr, scanStats);
      ASSERT_NE(nullptr, probeStats);
      EXPECT_TRUE(
          scanStats->dynamicFilterStats.producerNodeIds.contains(joinId));
      auto replacedIt =
          probeStats->runtimeStats.find("replacedWithDynamicFilterRows");
      EXPECT_NE(replacedIt, probeStats->runtimeStats.end());
      EXPECT_GT(replacedIt->second.sum, 0);
    }
  }

  // 2) RIGHT_SEMI_PROJECT + nullAware: right = [NULL, 10], left = [1, 2].
  // Dynamic filter must NOT filter out all of left and turn NULL into FALSE.
  {
    auto leftData = makeRowVector({"lk"}, {makeFlatVector<int64_t>({1, 2})});
    auto rightData = makeRowVector(
        {"rk"}, {makeNullableFlatVector<int64_t>({std::nullopt, 10})});
    auto files = makeFilePaths(1);
    writeToFile(files[0]->getPath(), {leftData});
    auto splits = makeHiveConnectorSplits(files);

    auto ids = std::make_shared<core::PlanNodeIdGenerator>();
    core::PlanNodeId scanId;
    core::PlanNodeId joinId;
    auto rightPlan = PlanBuilder(ids).values({rightData}).planNode();
    auto plan = PlanBuilder(ids)
                    .tableScan(leftType)
                    .capturePlanNodeId(scanId)
                    .hashJoin(
                        {"lk"},
                        {"rk"},
                        rightPlan,
                        "",
                        {"rk", "match"},
                        core::JoinType::kRightSemiProject,
                        /*nullAware=*/true)
                    .capturePlanNodeId(joinId)
                    .planNode();

    std::shared_ptr<Task> task;
    auto actual = AssertQueryBuilder(plan)
                      .maxDrivers(1)
                      .configs(bmConfigs())
                      .spillDirectory(spillDirectory_->path)
                      .splits(scanId, splits)
                      .copyResults(pool(), task);

    // SQL semantics: NULL IN (1, 2) = NULL, 10 IN (1, 2) = FALSE.
    auto expected = makeRowVector(
        {"rk", "match"},
        {makeNullableFlatVector<int64_t>({std::nullopt, 10}),
         makeNullableFlatVector<bool>({std::nullopt, false})});
    test::assertEqualResults({expected}, {actual});
    const auto stats = task->taskStats();
    const auto* probeStats = findOperatorStats(stats, joinId, "BmHashProbe");
    ASSERT_NE(nullptr, probeStats);
    EXPECT_EQ(
        0, probeStats->runtimeStats.count("replacedWithDynamicFilterRows"));
  }

  // 3) count(*) with RIGHT_SEMI_FILTER / RIGHT_SEMI_PROJECT must not replace
  // join with dynamic filter (would skip setProbedFlag and miscount rows).
  {
    auto leftData = makeRowVector({"lk"}, {makeFlatVector<int64_t>({1, 1, 2})});
    auto rightData = makeRowVector({"rk"}, {makeFlatVector<int64_t>({1, 3})});
    auto files = makeFilePaths(1);
    writeToFile(files[0]->getPath(), {leftData});
    auto splits = makeHiveConnectorSplits(files);

    for (const auto& [joinType, expectedCount] :
         std::vector<std::pair<core::JoinType, int64_t>>{
             {core::JoinType::kRightSemiFilter, 1},
             {core::JoinType::kRightSemiProject, 2}}) {
      SCOPED_TRACE(core::joinTypeName(joinType));
      auto ids = std::make_shared<core::PlanNodeIdGenerator>();
      core::PlanNodeId scanId;
      core::PlanNodeId joinId;
      auto rightPlan = PlanBuilder(ids).values({rightData}).planNode();
      const std::vector<std::string> outputLayout =
          isRightSemiProjectJoin(joinType) ? std::vector<std::string>{"match"}
                                           : std::vector<std::string>{};
      auto plan =
          PlanBuilder(ids)
              .tableScan(leftType)
              .capturePlanNodeId(scanId)
              .hashJoin({"lk"}, {"rk"}, rightPlan, "", outputLayout, joinType)
              .capturePlanNodeId(joinId)
              .singleAggregation({}, {"count(1)"})
              .planNode();

      std::shared_ptr<Task> task;
      auto actual = AssertQueryBuilder(plan)
                        .maxDrivers(1)
                        .configs(bmConfigs())
                        .spillDirectory(spillDirectory_->path)
                        .splits(scanId, splits)
                        .copyResults(pool(), task);
      test::assertEqualResults(
          {makeRowVector({makeFlatVector<int64_t>({expectedCount})})},
          {actual});
      const auto stats = task->taskStats();
      const auto* probeStats = findOperatorStats(stats, joinId, "BmHashProbe");
      ASSERT_NE(nullptr, probeStats);
      EXPECT_EQ(
          0, probeStats->runtimeStats.count("replacedWithDynamicFilterRows"));
    }
  }
}

TEST_F(BmHashJoinE2ETest, MixedMultiJoinConvergesBmPipelinesToSingleDriver) {
  auto left1 = makeRowVector({"lk1"}, {makeFlatVector<int64_t>({1, 2, 3, 4})});
  auto right1 = makeRowVector({"rk1"}, {makeFlatVector<int64_t>({2, 4})});
  auto right2 = makeRowVector({"rk2"}, {makeFlatVector<int64_t>({2, 3})});

  auto ids = std::make_shared<core::PlanNodeIdGenerator>();
  core::PlanNodeId bmJoinId;
  core::PlanNodeId legacyJoinId;

  auto r1Node = PlanBuilder(ids).values({right1}).planNode();
  auto r2Node = PlanBuilder(ids).values({right2}).planNode();
  auto leftNode =
      PlanBuilder(ids).values({left1}, /*parallelizable=*/true).planNode();
  auto join1 = std::make_shared<core::HashJoinNode>(
      ids->next(),
      core::JoinType::kInner,
      /*nullAware=*/false,
      std::vector<core::FieldAccessTypedExprPtr>{
          std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "lk1")},
      std::vector<core::FieldAccessTypedExprPtr>{
          std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "rk1")},
      nullptr,
      leftNode,
      r1Node,
      ROW({"lk1"}, {BIGINT()}));
  bmJoinId = join1->id();
  // useHashTableCache=true forces Legacy HashBuild/HashProbe for join2.
  auto join2 = std::make_shared<core::HashJoinNode>(
      ids->next(),
      core::JoinType::kInner,
      /*nullAware=*/false,
      std::vector<core::FieldAccessTypedExprPtr>{
          std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "lk1")},
      std::vector<core::FieldAccessTypedExprPtr>{
          std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "rk2")},
      nullptr,
      join1,
      r2Node,
      ROW({"lk1"}, {BIGINT()}),
      /*useHashTableCache=*/true);
  legacyJoinId = join2->id();

  std::shared_ptr<Task> task;
  auto actual = AssertQueryBuilder(join2)
                    .maxDrivers(4)
                    .configs(bmConfigs())
                    .spillDirectory(spillDirectory_->path)
                    .copyResults(pool(), task);

  const auto stats = task->taskStats();
  const auto* bmBuild = findOperatorStats(stats, bmJoinId, "BmHashBuild");
  const auto* bmProbe = findOperatorStats(stats, bmJoinId, "BmHashProbe");
  const auto* legBuild = findOperatorStats(stats, legacyJoinId, "HashBuild");
  const auto* legProbe = findOperatorStats(stats, legacyJoinId, "HashProbe");
  ASSERT_NE(nullptr, bmBuild);
  ASSERT_NE(nullptr, bmProbe);
  ASSERT_NE(nullptr, legBuild);
  ASSERT_NE(nullptr, legProbe);
  EXPECT_EQ(1, bmBuild->numDrivers);
  EXPECT_EQ(1, bmProbe->numDrivers);
  EXPECT_GE(actual->size(), 1);
}

TEST_F(BmHashJoinE2ETest, FallbackMatrixUsesLegacyOperators) {
  auto left = makeRowVector({"lk"}, {makeFlatVector<int64_t>({1, 2})});
  auto right = makeRowVector({"rk"}, {makeFlatVector<int64_t>({2, 3})});

  auto runAndCheckLegacy = [&](const std::string& label,
                               std::unordered_map<std::string, std::string> cfg,
                               bool useUnknownCol = false) {
    SCOPED_TRACE(label);
    auto rVec = useUnknownCol
        ? makeRowVector(
              {"rk", "ru"},
              {makeFlatVector<int64_t>({2, 3}),
               BaseVector::createNullConstant(UNKNOWN(), 2, pool())})
        : right;
    auto ids = std::make_shared<core::PlanNodeIdGenerator>();
    core::PlanNodeId joinId;
    auto plan = PlanBuilder(ids)
                    .values({left})
                    .hashJoin(
                        {"lk"},
                        {"rk"},
                        PlanBuilder(ids).values({rVec}).planNode(),
                        "",
                        {"lk"},
                        core::JoinType::kInner)
                    .capturePlanNodeId(joinId)
                    .planNode();
    std::shared_ptr<Task> task;
    auto actual = AssertQueryBuilder(plan)
                      .maxDrivers(1)
                      .configs(std::move(cfg))
                      .spillDirectory(spillDirectory_->path)
                      .copyResults(pool(), task);
    const auto stats = task->taskStats();
    EXPECT_NE(nullptr, findOperatorStats(stats, joinId, "HashBuild"));
    EXPECT_NE(nullptr, findOperatorStats(stats, joinId, "HashProbe"));
    EXPECT_EQ(nullptr, findOperatorStats(stats, joinId, "BmHashBuild"));
    EXPECT_EQ(nullptr, findOperatorStats(stats, joinId, "BmHashProbe"));
    test::assertEqualResults(
        {makeRowVector({"lk"}, {makeFlatVector<int64_t>({2})})}, {actual});
  };

  runAndCheckLegacy(
      "buffer_manager_disabled",
      {{core::QueryConfig::kBmHashJoinEnabled, "true"},
       {core::QueryConfig::kBufferManagerEnabled, "false"}});
  runAndCheckLegacy(
      "bm_hash_join_disabled",
      {{core::QueryConfig::kBmHashJoinEnabled, "false"},
       {core::QueryConfig::kBufferManagerEnabled, "true"}});
  runAndCheckLegacy(
      "morsel_driven",
      bmConfigs({{core::QueryConfig::kEnableMorselDriven, "true"}}));
  runAndCheckLegacy(
      "hybrid_join",
      bmConfigs({{core::QueryConfig::kHybridJoinEnabled, "true"}}));
  runAndCheckLegacy(
      "data_retention_update",
      bmConfigs({{core::QueryConfig::kDataRetentionUpdate, "true"}}));
  runAndCheckLegacy("unknown_column", bmConfigs(), /*useUnknownCol=*/true);

  // Grouped execution fallback check via canUseBmHashJoin / LocalPlanner::plan.
  {
    auto ids = std::make_shared<core::PlanNodeIdGenerator>();
    core::PlanNodeId leftScanId;
    core::PlanNodeId joinId;
    auto plan = PlanBuilder(ids)
                    .tableScan(ROW({"lk"}, {BIGINT()}))
                    .capturePlanNodeId(leftScanId)
                    .hashJoin(
                        {"lk"},
                        {"rk"},
                        PlanBuilder(ids).values({right}).planNode(),
                        "",
                        {"lk"},
                        core::JoinType::kInner)
                    .capturePlanNodeId(joinId)
                    .planNode();
    core::PlanFragment fragment;
    fragment.planNode = plan;
    fragment.executionStrategy = core::ExecutionStrategy::kGrouped;
    fragment.groupedExecutionLeafNodeIds.insert(leftScanId);
    fragment.numSplitGroups = 1;
    std::vector<std::unique_ptr<DriverFactory>> factories;
    LocalPlanner::plan(
        fragment,
        nullptr,
        &factories,
        core::QueryConfig{bmConfigs()},
        /*maxDrivers=*/2,
        /*multiDriverOpen=*/false);
    for (const auto& factory : factories) {
      EXPECT_TRUE(factory->bmHashJoinBridges.empty());
      EXPECT_FALSE(factory->hasBmHashBuildConsumer);
    }
  }
}

TEST_F(BmHashJoinE2ETest, FallbackOnExplicitMultiPartitionLocalPartition) {
  auto left = makeRowVector({"lk"}, {makeFlatVector<int64_t>({1, 2, 3, 4})});
  auto right = makeRowVector({"rk"}, {makeFlatVector<int64_t>({2, 4, 6})});
  auto expected = makeRowVector({"lk"}, {makeFlatVector<int64_t>({2, 4})});

  auto runCase = [&](const std::string& label, bool onBuildSide) {
    SCOPED_TRACE(label);
    auto ids = std::make_shared<core::PlanNodeIdGenerator>();
    auto leftValues = PlanBuilder(ids).values({left}).planNode();
    auto rightValues = PlanBuilder(ids).values({right}).planNode();

    core::PlanNodePtr probeInput = leftValues;
    core::PlanNodePtr buildInput = rightValues;
    auto repartition = [&](core::PlanNodePtr source) {
      return std::make_shared<core::LocalPartitionNode>(
          ids->next(),
          /*numPartitions=*/2,
          core::LocalPartitionNode::Type::kRepartition,
          std::make_shared<RoundRobinPartitionFunctionSpec>(),
          std::vector<core::PlanNodePtr>{std::move(source)});
    };
    if (onBuildSide) {
      buildInput = repartition(buildInput);
    } else {
      probeInput = repartition(probeInput);
    }

    auto join = std::make_shared<core::HashJoinNode>(
        ids->next(),
        core::JoinType::kInner,
        /*nullAware=*/false,
        std::vector<core::FieldAccessTypedExprPtr>{
            std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "lk")},
        std::vector<core::FieldAccessTypedExprPtr>{
            std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "rk")},
        nullptr,
        std::move(probeInput),
        std::move(buildInput),
        ROW({"lk"}, {BIGINT()}));
    const auto joinId = join->id();

    std::shared_ptr<Task> task;
    auto actual = AssertQueryBuilder(join)
                      .maxDrivers(2)
                      .configs(bmConfigs())
                      .spillDirectory(spillDirectory_->path)
                      .copyResults(pool(), task);
    const auto stats = task->taskStats();
    EXPECT_NE(nullptr, findOperatorStats(stats, joinId, "HashBuild"));
    EXPECT_NE(nullptr, findOperatorStats(stats, joinId, "HashProbe"));
    EXPECT_EQ(nullptr, findOperatorStats(stats, joinId, "BmHashBuild"));
    EXPECT_EQ(nullptr, findOperatorStats(stats, joinId, "BmHashProbe"));
    test::assertEqualResults({expected}, {actual});
  };

  runCase("probe_side_multi_partition", /*onBuildSide=*/false);
  runCase("build_side_multi_partition", /*onBuildSide=*/true);
}

} // namespace
} // namespace bytedance::bolt::exec::bm
