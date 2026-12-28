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

#include "bolt/exec/bm/BmHashProbe.h"

#include <algorithm>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "bolt/common/base/tests/GTestUtils.h"
#include "bolt/common/file/FileSystems.h"
#include "bolt/common/memory/bm/BufferManager.h"
#include "bolt/common/memory/bm/file/tests/FileSegmentAllocatorTestUtil.h"
#include "bolt/common/testutil/TestValue.h"
#include "bolt/exec/Driver.h"
#include "bolt/exec/Task.h"
#include "bolt/exec/bm/BmHashBuild.h"
#include "bolt/exec/bm/BmHashJoinBridge.h"
#include "bolt/exec/bm/BmJoinStore.h"
#include "bolt/exec/bm/BmRestoreBuild.h"
#include "bolt/exec/bm/detail/BmHashBuildCommon.h"
#include "bolt/exec/tests/utils/AssertQueryBuilder.h"
#include "bolt/exec/tests/utils/OperatorTestBase.h"
#include "bolt/exec/tests/utils/PlanBuilder.h"
#include "bolt/exec/tests/utils/TempDirectoryPath.h"
#include "bolt/parse/Expressions.h"
#include "bolt/parse/ExpressionsParser.h"
#include "bolt/parse/TypeResolver.h"
#include "bolt/vector/tests/utils/VectorTestBase.h"

namespace bytedance::bolt::exec::bm {
namespace {

using bytedance::bolt::exec::test::AssertQueryBuilder;
using bytedance::bolt::exec::test::OperatorTestBase;
using bytedance::bolt::exec::test::PlanBuilder;
using bytedance::bolt::exec::test::TempDirectoryPath;

struct JoinExecutionResult {
  std::vector<RowVectorPtr> rows;
  common::SpillStats buildSpillStats;
  common::SpillStats probeSpillStats;
};

class BmHashProbeTest : public OperatorTestBase {
 protected:
  static void SetUpTestCase() {
    BOLT_TEST_VALUE_ENABLE();
    OperatorTestBase::SetUpTestCase();
  }

  void SetUp() override {
    OperatorTestBase::SetUp();
    filesystems::registerLocalFileSystem();
    parse::registerTypeResolver();
    spillDirectory_ = TempDirectoryPath::create();
  }

  static RowTypePtr makeJoinOutputType(
      core::JoinType joinType,
      const RowTypePtr& leftType,
      const RowTypePtr& rightType) {
    std::vector<std::string> names;
    std::vector<TypePtr> types;
    if (isRightSemiFilterJoin(joinType)) {
      return rightType;
    }
    if (isRightSemiProjectJoin(joinType)) {
      names = rightType->names();
      types = rightType->children();
      names.push_back("match");
      types.push_back(BOOLEAN());
      return ROW(std::move(names), std::move(types));
    }
    if (isLeftSemiFilterJoin(joinType) || isAntiJoin(joinType)) {
      return leftType;
    }
    if (isLeftSemiProjectJoin(joinType)) {
      names = leftType->names();
      types = leftType->children();
      names.push_back("match");
      types.push_back(BOOLEAN());
      return ROW(std::move(names), std::move(types));
    }
    names = leftType->names();
    types = leftType->children();
    for (column_index_t i = 0; i < rightType->size(); ++i) {
      names.push_back(rightType->nameOf(i));
      types.push_back(rightType->childAt(i));
    }
    return ROW(std::move(names), std::move(types));
  }

  std::shared_ptr<const core::HashJoinNode> makeJoinNode(
      core::JoinType joinType,
      const RowTypePtr& leftType,
      const RowTypePtr& rightType,
      const std::vector<std::string>& leftKeyNames,
      const std::vector<std::string>& rightKeyNames,
      bool nullAware = false,
      core::TypedExprPtr filter = nullptr) {
    auto left = std::make_shared<core::ValuesNode>(
        "left",
        std::vector<RowVectorPtr>{std::dynamic_pointer_cast<RowVector>(
            BaseVector::create(leftType, 0, pool()))});
    auto right = std::make_shared<core::ValuesNode>(
        "right",
        std::vector<RowVectorPtr>{std::dynamic_pointer_cast<RowVector>(
            BaseVector::create(rightType, 0, pool()))});
    std::vector<core::FieldAccessTypedExprPtr> leftKeys;
    std::vector<core::FieldAccessTypedExprPtr> rightKeys;
    for (size_t i = 0; i < leftKeyNames.size(); ++i) {
      leftKeys.push_back(std::make_shared<core::FieldAccessTypedExpr>(
          leftType->findChild(leftKeyNames[i]), leftKeyNames[i]));
      rightKeys.push_back(std::make_shared<core::FieldAccessTypedExpr>(
          rightType->findChild(rightKeyNames[i]), rightKeyNames[i]));
    }
    return std::make_shared<core::HashJoinNode>(
        "join",
        joinType,
        nullAware,
        leftKeys,
        rightKeys,
        std::move(filter),
        left,
        right,
        makeJoinOutputType(joinType, leftType, rightType));
  }

  struct ProbeEnv {
    std::shared_ptr<Task> task;
    std::shared_ptr<Driver> buildDriver;
    std::shared_ptr<Driver> probeDriver;
    std::shared_ptr<BmHashJoinBridge> bridge;
    std::unique_ptr<BmHashBuild> build;
    BmHashProbe* probe{nullptr};

    void close() {
      if (probe != nullptr) {
        probe->close();
        probe = nullptr;
      }
      if (build) {
        build->close();
        build.reset();
      }
      probeDriver.reset();
      buildDriver.reset();
    }
  };

  RowVectorPtr copyToTestPool(const RowVectorPtr& src) {
    auto copy = BaseVector::create<RowVector>(src->type(), src->size(), pool());
    copy->copy(src.get(), 0, 0, src->size());
    return copy;
  }

  ProbeEnv makeEnv(
      const std::shared_ptr<const core::HashJoinNode>& joinNode,
      std::unordered_map<std::string, std::string> configs = {},
      uint64_t queryPoolCap = 0) {
    configs[core::QueryConfig::kBufferManagerEnabled] = "true";
    // The dummy host Task does not call start(), leaving driverFactories_
    // empty; avoid adjustSpillCompressionKind() calling task()->numDrivers()
    // when compression is "none" (default "none" is covered in E2E tests).
    configs.try_emplace(core::QueryConfig::kSpillCompressionKind, "zstd");
    auto plan = PlanBuilder()
                    .values({makeRowVector({makeFlatVector<int64_t>({1})})})
                    .planFragment();
    auto queryCtx = core::QueryCtx::create(
        driverExecutor_.get(), core::QueryConfig{std::move(configs)});
    if (queryPoolCap > 0) {
      queryCtx->testingOverrideMemoryPool(memory::memoryManager()->addRootPool(
          "bm-hash-probe-capped",
          queryPoolCap,
          memory::MemoryReclaimer::create()));
    }
    auto task = Task::create(
        "bm-hash-probe-test",
        std::move(plan),
        0,
        std::move(queryCtx),
        Task::ExecutionMode::kParallel,
        Consumer{},
        0,
        common::SpillDiskOptions{
            .spillDirPath = spillDirectory_->path, .spillDirCreated = true});
    auto buildDriver = Driver::testingCreate(
        std::make_unique<DriverCtx>(task, 0, 0, kUngroupedGroupId, 0));
    auto bridge = std::make_shared<BmHashJoinBridge>();
    bridge->start();
    auto build = std::make_unique<BmHashBuild>(
        0, buildDriver->driverCtx(), joinNode, bridge);
    build->initialize();

    DriverFactory probeFactory;
    probeFactory.planNodes = {joinNode->sources()[0]};
    probeFactory.operatorSupplier = [&](int32_t id, DriverCtx* ctx) {
      return std::make_unique<BmHashProbe>(id, ctx, joinNode, bridge);
    };
    auto probeDriver = probeFactory.createDriver(
        std::make_unique<DriverCtx>(task, 0, 0, kUngroupedGroupId, 0),
        nullptr,
        [](int) { return 1; });
    probeDriver->initializeOperators();
    auto* probe = static_cast<BmHashProbe*>(probeDriver->findOperator(1));
    BOLT_CHECK_NOT_NULL(probe);
    return ProbeEnv{
        .task = std::move(task),
        .buildDriver = std::move(buildDriver),
        .probeDriver = std::move(probeDriver),
        .bridge = std::move(bridge),
        .build = std::move(build),
        .probe = probe,
    };
  }

  static common::SpillStats copySpillStats(const OperatorStats& stats) {
    common::SpillStats result;
    result.spilledInputBytes = stats.spilledInputBytes;
    result.spilledBytes = stats.spilledBytes;
    result.spilledRows = stats.spilledRows;
    result.spilledPartitions = stats.spilledPartitions;
    result.spilledFiles = stats.spilledFiles;
    return result;
  }

  JoinExecutionResult runBmJoin(
      const std::shared_ptr<const core::HashJoinNode>& joinNode,
      const std::vector<RowVectorPtr>& leftBatches,
      const std::vector<RowVectorPtr>& rightBatches,
      std::unordered_map<std::string, std::string> configs = {},
      uint64_t queryPoolCap = 0) {
    auto env = makeEnv(joinNode, std::move(configs), queryPoolCap);
    for (const auto& batch : rightBatches) {
      if (!env.build->needsInput()) {
        break;
      }
      env.build->addInput(batch);
    }
    env.build->noMoreInput();

    size_t leftIdx = 0;
    bool leftDone = false;
    JoinExecutionResult result;
    for (int32_t iter = 0; iter < 100'000; ++iter) {
      if (!env.build->isFinished()) {
        ContinueFuture buildFuture = ContinueFuture::makeEmpty();
        env.build->isBlocked(&buildFuture);
      }
      if (!env.probe->isFinished()) {
        ContinueFuture probeFuture = ContinueFuture::makeEmpty();
        const auto reason = env.probe->isBlocked(&probeFuture);
        if (reason == BlockingReason::kNotBlocked && !env.probe->isFinished()) {
          if (env.probe->needsInput()) {
            if (leftIdx < leftBatches.size()) {
              env.probe->addInput(leftBatches[leftIdx++]);
            } else if (!leftDone) {
              env.probe->noMoreInput();
              leftDone = true;
            }
          }
          if (auto out = env.probe->getOutput()) {
            result.rows.push_back(copyToTestPool(out));
          }
        }
      }
      if (env.build->isFinished() && env.probe->isFinished()) {
        break;
      }
    }
    EXPECT_TRUE(env.build->isFinished());
    EXPECT_TRUE(env.probe->isFinished());
    {
      auto stats = env.build->stats().rlock();
      result.buildSpillStats = copySpillStats(*stats);
    }
    {
      auto stats = env.probe->stats().rlock();
      result.probeSpillStats = copySpillStats(*stats);
    }
    env.close();
    return result;
  }

  std::vector<RowVectorPtr> runLegacyOracle(
      core::JoinType joinType,
      const std::vector<RowVectorPtr>& leftBatches,
      const std::vector<RowVectorPtr>& rightBatches,
      const std::vector<std::string>& leftKeys,
      const std::vector<std::string>& rightKeys,
      const std::string& filter,
      const std::vector<std::string>& outputLayout,
      bool nullAware = false) {
    auto planNodeIdGenerator = std::make_shared<core::PlanNodeIdGenerator>();
    auto rightPlan =
        PlanBuilder(planNodeIdGenerator).values(rightBatches).planNode();
    auto plan = PlanBuilder(planNodeIdGenerator)
                    .values(leftBatches)
                    .hashJoin(
                        leftKeys,
                        rightKeys,
                        rightPlan,
                        filter,
                        outputLayout,
                        joinType,
                        nullAware)
                    .planNode();
    auto result = AssertQueryBuilder(plan)
                      .maxDrivers(1)
                      .config(core::QueryConfig::kSpillEnabled, "false")
                      .copyResults(pool());
    return result ? std::vector<RowVectorPtr>{result}
                  : std::vector<RowVectorPtr>{};
  }

  core::TypedExprPtr parseFilter(
      const std::string& filterSql,
      const RowTypePtr& leftType,
      const RowTypePtr& rightType) {
    if (filterSql.empty()) {
      return nullptr;
    }
    std::vector<std::string> names = leftType->names();
    std::vector<TypePtr> types = leftType->children();
    for (column_index_t i = 0; i < rightType->size(); ++i) {
      names.push_back(rightType->nameOf(i));
      types.push_back(rightType->childAt(i));
    }
    auto combinedType = ROW(std::move(names), std::move(types));
    parse::ParseOptions options;
    auto untyped = parse::parseExpr(filterSql, options);
    return core::Expressions::inferTypes(untyped, combinedType, pool());
  }

  void assertSameResults(
      const std::vector<RowVectorPtr>& expected,
      const std::vector<RowVectorPtr>& actual) {
    test::assertEqualResults(expected, actual);
  }

  void runRangeSplitTest(
      core::JoinType joinType,
      const std::vector<RowVectorPtr>& leftBatches,
      const std::vector<RowVectorPtr>& rightBatches,
      const std::string& filterSql,
      bool emptyProbe = false) {
    auto leftType = asRowType(leftBatches.front()->type());
    auto rightType = asRowType(rightBatches.front()->type());
    auto filterExpr = parseFilter(filterSql, leftType, rightType);
    auto joinNode = makeJoinNode(
        joinType,
        leftType,
        rightType,
        {"lk"},
        {"rk"},
        /*nullAware=*/false,
        filterExpr);
    auto schema = detail::makeBmHashBuildSchema(joinNode);

    auto env = makeEnv(
        joinNode,
        {{core::QueryConfig::kSpillEnabled, "true"},
         {core::QueryConfig::kJoinSpillEnabled, "true"},
         {core::QueryConfig::kSpillNumPartitionBits, "1"}});
    auto bm = env.task->bufferManager();
    auto store = BmJoinStore::create(
        schema.tableType->children(),
        schema.nullableColumns,
        schema.keyTypes.size(),
        env.task->pool()->shared_from_this(),
        bm,
        /*rowBlockSize=*/4096,
        /*heapBlockSize=*/4096,
        schema.hasNextRowPointer,
        schema.hasProbedFlag,
        schema.cacheHash);
    store->preparePartitions({0, 0});
    for (const auto& rb : rightBatches) {
      std::vector<VectorPtr> tableCols;
      for (auto ch : schema.sourceKeyChannels) {
        tableCols.push_back(rb->childAt(ch));
      }
      for (auto ch : schema.sourceDependentChannels) {
        tableCols.push_back(rb->childAt(ch));
      }
      auto tableBatch = std::make_shared<RowVector>(
          pool(), schema.tableType, nullptr, rb->size(), std::move(tableCols));
      store->appendBatch(0, tableBatch);
    }
    auto roots = store->spillAll();
    ASSERT_EQ(1, roots.size());
    const auto& root = roots[0];
    const auto& segRanges = root.segmentRanges();
    ASSERT_GE(root.numRows(), 3);

    // Split into 3 contiguous row ranges over the single stored partition.
    const uint64_t totalRows = root.numRows();
    const uint64_t target1 = totalRows / 3;
    const uint64_t target2 = (2 * totalRows) / 3;
    std::vector<uint64_t> bounds = {0, target1, target2, totalRows};
    std::vector<std::vector<SegmentRowRange>> directory(3);
    uint64_t globalRow = 0;
    size_t sliceIdx = 0;
    for (const auto& sr : segRanges) {
      uint64_t off = sr.begin;
      uint64_t rem = sr.count;
      while (rem > 0) {
        const uint64_t take = std::min(rem, bounds[sliceIdx + 1] - globalRow);
        directory[sliceIdx].push_back(SegmentRowRange{
            .segment = sr.segment,
            .begin = static_cast<RowNumber>(off),
            .count = static_cast<RowNumber>(take),
        });
        off += take;
        rem -= take;
        globalRow += take;
        if (globalRow == bounds[sliceIdx + 1] && sliceIdx < 2) {
          ++sliceIdx;
        }
      }
    }

    // Publish initial route-only round for root partition 0.
    std::vector<BmRestoreItem> rootItems;
    rootItems.push_back(BmRestoreItem{root, 0, std::nullopt});
    env.bridge->publishRouteOnly(
        detail::makeBmPublicationMetadata(schema, HashBitRange(0, 0), true),
        BuildNullSummary{true, false, true},
        std::move(rootItems));

    // Step 1: Probe routes upstream batches into probeSpillPartitions_.
    ContinueFuture f = ContinueFuture::makeEmpty();
    ASSERT_EQ(BlockingReason::kNotBlocked, env.probe->isBlocked(&f));
    if (!emptyProbe) {
      for (const auto& lb : leftBatches) {
        ASSERT_TRUE(env.probe->needsInput());
        env.probe->addInput(lb);
        while (auto out = env.probe->getOutput()) {
          FAIL() << "Unexpected unmatched output on single-partition route";
        }
      }
    }
    env.probe->noMoreInput();
    ASSERT_EQ(nullptr, env.probe->getOutput());

    // Step 2: Take parent from bridge and commit 3 range slices.
    auto restoreInput = env.bridge->restoreInputOrFuture(&f);
    ASSERT_TRUE(restoreInput.has_value() && restoreInput->item.has_value());
    auto parentItem = std::move(*restoreInput->item);
    auto draft = store->prepareRanges(parentItem.rows, directory);
    std::vector<BmRestoreItem> rangeItems;
    for (const auto& desc : draft.descriptors()) {
      rangeItems.push_back(BmRestoreItem{desc, 1, std::nullopt});
    }
    ASSERT_TRUE(
        env.bridge->commitRanges(parentItem.rows, std::move(rangeItems), [&] {
          store->commitRanges(std::move(draft));
        }));

    // Step 3: Drive all 3 range slices through BmHashProbe.
    std::vector<RowVectorPtr> actual;
    for (size_t r = 0; r < 3; ++r) {
      auto nextRange = env.bridge->restoreInputOrFuture(&f);
      ASSERT_TRUE(nextRange.has_value() && nextRange->item.has_value());
      auto item = std::move(*nextRange->item);
      auto reader = item.rows.openBulkRead();
      auto rows = reader->loadMutableRows();
      auto table = detail::createBmBuildTable(
          schema, store->sharedContainer(), std::move(rows), pool(), 1000);
      auto backing =
          std::make_unique<detail::RestoreBacking>(store, std::move(reader));
      env.bridge->publishProbeTable(
          item.rows,
          detail::makeBmPublicationMetadata(schema, HashBitRange(0, 0), true),
          BuildNullSummary{true, false, true},
          std::move(table),
          std::move(backing));

      ASSERT_EQ(BlockingReason::kNotBlocked, env.probe->isBlocked(&f));
      while (env.probe->state() == BmHashProbe::State::kRunning) {
        if (auto out = env.probe->getOutput()) {
          actual.push_back(copyToTestPool(out));
        }
      }
    }
    env.close();

    const auto outputType = makeJoinOutputType(joinType, leftType, rightType);
    const std::vector<RowVectorPtr> oracleLeft = emptyProbe
        ? std::vector<RowVectorPtr>{std::dynamic_pointer_cast<RowVector>(
              BaseVector::create(leftType, 0, pool()))}
        : leftBatches;
    auto expected = runLegacyOracle(
        joinType,
        oracleLeft,
        rightBatches,
        {"lk"},
        {"rk"},
        filterSql,
        outputType->names());
    assertSameResults(expected, actual);
  }

  std::shared_ptr<TempDirectoryPath> spillDirectory_;
};

TEST_F(BmHashProbeTest, ResidentAllJoinTypes) {
  auto leftType = ROW({"lk", "lv"}, {BIGINT(), VARCHAR()});
  auto rightType = ROW({"rk", "rv"}, {BIGINT(), VARCHAR()});

  auto leftBatch = makeRowVector(
      {"lk", "lv"},
      {makeNullableFlatVector<int64_t>({1, 2, 3, std::nullopt, 2, 5}),
       makeNullableFlatVector<std::string>(
           {"l1", "l2a", "l3", "ln", "l2b", "l5"})});
  auto rightBatch = makeRowVector(
      {"rk", "rv"},
      {makeNullableFlatVector<int64_t>({2, 2, 4, 6}),
       makeNullableFlatVector<std::string>({"r2a", "r2b", "r4", "r6"})});
  auto rightWithNull = makeRowVector(
      {"rk", "rv"},
      {makeNullableFlatVector<int64_t>({2, std::nullopt, 4}),
       makeNullableFlatVector<std::string>({"r2", "rn", "r4"})});

  struct Case {
    core::JoinType joinType;
    bool nullAware;
    std::string filter;
    bool withRightNull;
  };
  const std::vector<Case> cases = {
      {core::JoinType::kInner, false, "", false},
      {core::JoinType::kLeft, false, "lv <> 'l2a'", false},
      {core::JoinType::kRight, false, "", true},
      {core::JoinType::kFull, false, "", true},
      {core::JoinType::kLeftSemiFilter, false, "", false},
      {core::JoinType::kLeftSemiProject, false, "", true},
      {core::JoinType::kLeftSemiProject, true, "", false},
      {core::JoinType::kLeftSemiProject, true, "", true},
      {core::JoinType::kRightSemiFilter, false, "", true},
      {core::JoinType::kRightSemiProject, false, "", true},
      {core::JoinType::kRightSemiProject, true, "", true},
      {core::JoinType::kAnti, false, "", true},
      {core::JoinType::kAnti, true, "", false},
      {core::JoinType::kAnti, true, "", true},
  };

  for (const auto& c : cases) {
    SCOPED_TRACE(fmt::format(
        "joinType={} nullAware={} filter='{}' rightNull={}",
        core::joinTypeName(c.joinType),
        c.nullAware,
        c.filter,
        c.withRightNull));
    const auto& rBatch = c.withRightNull ? rightWithNull : rightBatch;
    auto node = makeJoinNode(
        c.joinType,
        leftType,
        rightType,
        {"lk"},
        {"rk"},
        c.nullAware,
        parseFilter(c.filter, leftType, rightType));
    auto res = runBmJoin(node, {leftBatch}, {rBatch});
    const auto outputType = makeJoinOutputType(c.joinType, leftType, rightType);
    auto expected = runLegacyOracle(
        c.joinType,
        {leftBatch},
        {rBatch},
        {"lk"},
        {"rk"},
        c.filter,
        outputType->names(),
        c.nullAware);
    assertSameResults(expected, res.rows);
  }
}

TEST_F(BmHashProbeTest, GlobalEmptyBuildAllTypes) {
  auto leftType = ROW({"lk", "lv"}, {BIGINT(), VARCHAR()});
  auto rightType = ROW({"rk", "rv"}, {BIGINT(), VARCHAR()});
  auto leftBatch = makeRowVector(
      {"lk", "lv"},
      {makeNullableFlatVector<int64_t>({1, std::nullopt, 2}),
       makeFlatVector<std::string>({"a", "b", "c"})});
  auto emptyRight = std::dynamic_pointer_cast<RowVector>(
      BaseVector::create(rightType, 0, pool()));

  struct Case {
    core::JoinType joinType;
    bool nullAware;
  };
  const std::vector<Case> cases = {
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

  for (const auto& c : cases) {
    SCOPED_TRACE(fmt::format(
        "emptyBuild joinType={} nullAware={}",
        core::joinTypeName(c.joinType),
        c.nullAware));
    auto node = makeJoinNode(
        c.joinType, leftType, rightType, {"lk"}, {"rk"}, c.nullAware);
    auto res = runBmJoin(node, {leftBatch}, {emptyRight});
    const auto outputType = makeJoinOutputType(c.joinType, leftType, rightType);
    auto expected = runLegacyOracle(
        c.joinType,
        {leftBatch},
        {emptyRight},
        {"lk"},
        {"rk"},
        "",
        outputType->names(),
        c.nullAware);
    assertSameResults(expected, res.rows);
  }
}

TEST_F(BmHashProbeTest, RouteOnlyEmptyBucketZeroSpillAndNullAwareSemantics) {
  auto leftType = ROW({"lk", "lv"}, {BIGINT(), VARCHAR()});
  auto rightType = ROW({"rk", "rv"}, {BIGINT(), VARCHAR()});

  // Single non-null build key lands in exactly 1 of 8 hash buckets; probe rows
  // hashing to the other 7 buckets must emit directly (or drop) with 0 spill.
  auto rightBatch = makeRowVector(
      {"rk", "rv"},
      {makeFlatVector<int64_t>({42}), makeFlatVector<std::string>({"r42"})});
  std::vector<std::optional<int64_t>> leftKeys = {std::nullopt};
  std::vector<std::string> leftVals = {"null_key"};
  for (int64_t k = 0; k < 200; ++k) {
    leftKeys.push_back(k);
    leftVals.push_back("v" + std::to_string(k));
  }
  auto leftBatch = makeRowVector(
      {"lk", "lv"},
      {makeNullableFlatVector<int64_t>(leftKeys),
       makeFlatVector<std::string>(leftVals)});

  const std::vector<std::pair<core::JoinType, bool>> joinCases = {
      {core::JoinType::kInner, false},
      {core::JoinType::kLeft, false},
      {core::JoinType::kAnti, true},
      {core::JoinType::kLeftSemiProject, true},
      {core::JoinType::kRightSemiProject, true},
  };

  for (const auto& [joinType, nullAware] : joinCases) {
    SCOPED_TRACE(fmt::format(
        "routeEmptyBucket joinType={} nullAware={}",
        core::joinTypeName(joinType),
        nullAware));
    auto node =
        makeJoinNode(joinType, leftType, rightType, {"lk"}, {"rk"}, nullAware);
    auto env = makeEnv(
        node,
        {{core::QueryConfig::kSpillEnabled, "true"},
         {core::QueryConfig::kJoinSpillEnabled, "true"},
         {core::QueryConfig::kSpillNumPartitionBits, "3"}});
    // Force initial build batch to spill via reclaim before noMoreInput.
    env.build->addInput(rightBatch);
    memory::MemoryReclaimer::Stats reclaimStats;
    env.build->reclaim(0, reclaimStats);
    env.build->noMoreInput();

    std::vector<RowVectorPtr> actual;
    size_t leftIdx = 0;
    bool leftDone = false;
    for (int32_t iter = 0; iter < 100'000; ++iter) {
      if (!env.build->isFinished()) {
        ContinueFuture bf = ContinueFuture::makeEmpty();
        env.build->isBlocked(&bf);
      }
      if (!env.probe->isFinished()) {
        ContinueFuture pf = ContinueFuture::makeEmpty();
        if (env.probe->isBlocked(&pf) == BlockingReason::kNotBlocked &&
            !env.probe->isFinished()) {
          if (env.probe->needsInput()) {
            if (leftIdx == 0) {
              env.probe->addInput(leftBatch);
              ++leftIdx;
            } else if (!leftDone) {
              env.probe->noMoreInput();
              leftDone = true;
            }
          }
          if (auto out = env.probe->getOutput()) {
            actual.push_back(copyToTestPool(out));
          }
        }
      }
      if (env.build->isFinished() && env.probe->isFinished()) {
        break;
      }
    }
    // Probe rows hitting the 7 empty buckets must NOT be spilled to disk.
    EXPECT_LT(env.probe->stats().rlock()->spilledRows, leftBatch->size());
    EXPECT_GT(env.build->stats().rlock()->spilledRows, 0);
    env.close();

    const auto outputType = makeJoinOutputType(joinType, leftType, rightType);
    auto expected = runLegacyOracle(
        joinType,
        {leftBatch},
        {rightBatch},
        {"lk"},
        {"rk"},
        "",
        outputType->names(),
        nullAware);
    assertSameResults(expected, actual);
  }
}

TEST_F(BmHashProbeTest, RecursiveRepartitionMatchesOracle) {
  auto leftType = ROW({"lk", "lv"}, {BIGINT(), VARCHAR()});
  auto rightType = ROW({"rk", "rv"}, {BIGINT(), VARCHAR()});
  std::vector<int64_t> rightKeys(400);
  std::iota(rightKeys.begin(), rightKeys.end(), 0);
  std::vector<std::string> rightVals(400);
  for (int i = 0; i < 400; ++i) {
    rightVals[i] = "r_" + std::to_string(i);
  }
  auto rb1 = makeRowVector(
      {"rk", "rv"},
      {makeFlatVector<int64_t>(
           std::vector<int64_t>(rightKeys.begin(), rightKeys.begin() + 200)),
       makeFlatVector<std::string>(std::vector<std::string>(
           rightVals.begin(), rightVals.begin() + 200))});
  auto rb2 = makeRowVector(
      {"rk", "rv"},
      {makeFlatVector<int64_t>(
           std::vector<int64_t>(rightKeys.begin() + 200, rightKeys.end())),
       makeFlatVector<std::string>(std::vector<std::string>(
           rightVals.begin() + 200, rightVals.end()))});

  std::vector<int64_t> leftKeys(500);
  std::iota(leftKeys.begin(), leftKeys.end(), -50);
  std::vector<std::string> leftVals(500);
  for (int i = 0; i < 500; ++i) {
    leftVals[i] = "l_" + std::to_string(i);
  }
  auto lb = makeRowVector(
      {"lk", "lv"},
      {makeFlatVector<int64_t>(leftKeys),
       makeFlatVector<std::string>(leftVals)});

  auto node =
      makeJoinNode(core::JoinType::kFull, leftType, rightType, {"lk"}, {"rk"});
  auto schema = detail::makeBmHashBuildSchema(node);
  auto env = makeEnv(
      node,
      {{core::QueryConfig::kSpillEnabled, "true"},
       {core::QueryConfig::kJoinSpillEnabled, "true"},
       {core::QueryConfig::kSpillNumPartitionBits, "2"}});
  env.build->addInput(rb1);
  memory::MemoryReclaimer::Stats reclaimStats;
  env.build->reclaim(0, reclaimStats);
  env.build->addInput(rb2);
  env.build->noMoreInput();
  auto store = env.build->testingStore();
  ASSERT_NE(nullptr, store);

  std::vector<RowVectorPtr> actual;
  ContinueFuture f = ContinueFuture::makeEmpty();
  // Round 0: probe routes upstream input into root partitions.
  ASSERT_EQ(BlockingReason::kNotBlocked, env.probe->isBlocked(&f));
  env.probe->addInput(lb);
  env.probe->noMoreInput();
  while (env.probe->state() == BmHashProbe::State::kRunning) {
    if (auto out = env.probe->getOutput()) {
      actual.push_back(copyToTestPool(out));
    }
  }

  // Force the very first root partition to recursively repartition via
  // commitRepartitionRoute, exercising recursive kRouteOnly in BmHashProbe.
  bool didRepartition = false;
  for (int32_t iter = 0; iter < 1000; ++iter) {
    auto next = env.bridge->restoreInputOrFuture(&f);
    ASSERT_TRUE(next.has_value());
    if (next->noMore) {
      break;
    }
    auto item = std::move(*next->item);
    if (!didRepartition && item.depth == 0) {
      didRepartition = true;
      BmRestorePolicy policy{
          .supportSkew = false,
          .maxSpillLevel = 4,
          .spillStartPartitionBit = 48,
          .spillNumPartitionBits = 2,
          .preferredOutputBatchBytes = 1ULL << 20,
          .outputReservationMultiple = 8,
      };
      // Use a tiny capped pool for Phase A so prepareRound misses and triggers
      // repartition().
      auto tinyPoolRoot = memory::memoryManager()->addRootPool(
          "bm-probe-repart-tiny", 4096, memory::MemoryReclaimer::create());
      auto tinyLeaf = tinyPoolRoot->addLeafChild("leaf");
      BmRestoreBuild restore(
          schema,
          store,
          env.bridge,
          tinyLeaf.get(),
          policy,
          std::move(item),
          BuildNullSummary{true, false, true});
      restore.run();
      EXPECT_EQ(1, restore.stats().repartitionCount);
    } else {
      auto reader = item.rows.openBulkRead();
      auto rows = reader->loadMutableRows();
      auto table = detail::createBmBuildTable(
          schema, store->sharedContainer(), std::move(rows), pool(), 1000);
      auto backing =
          std::make_unique<detail::RestoreBacking>(store, std::move(reader));
      env.bridge->publishProbeTable(
          item.rows,
          detail::makeBmPublicationMetadata(
              schema, toHashBitRange(item.rows.partitionBits()), true),
          BuildNullSummary{true, false, true},
          std::move(table),
          std::move(backing));
    }
    ASSERT_EQ(BlockingReason::kNotBlocked, env.probe->isBlocked(&f));
    while (env.probe->state() == BmHashProbe::State::kRunning) {
      if (auto out = env.probe->getOutput()) {
        actual.push_back(copyToTestPool(out));
      }
    }
  }
  EXPECT_TRUE(didRepartition);
  EXPECT_GT(env.build->stats().rlock()->spilledRows, 0);
  EXPECT_GT(env.probe->stats().rlock()->spilledRows, 0);
  env.close();

  const auto outputType =
      makeJoinOutputType(core::JoinType::kFull, leftType, rightType);
  auto expected = runLegacyOracle(
      core::JoinType::kFull,
      {lb},
      {rb1, rb2},
      {"lk"},
      {"rk"},
      "",
      outputType->names());
  assertSameResults(expected, actual);
}

TEST_F(BmHashProbeTest, RangeSplitThreeSlicesAndEmptyProbe) {
  auto leftType = ROW({"lk", "lv"}, {BIGINT(), VARCHAR()});
  auto rightType = ROW({"rk", "rv"}, {BIGINT(), VARCHAR()});

  auto leftBatch = makeRowVector(
      {"lk", "lv"},
      {makeNullableFlatVector<int64_t>({1, 2, 3, 4, std::nullopt, 99}),
       makeFlatVector<std::string>({"a", "b", "c", "d", "e", "f"})});
  // Slice 0: all NULL keys; Slice 1: matches 1,2; Slice 2: matches 2,3,5.
  auto rightBatch = makeRowVector(
      {"rk", "rv"},
      {makeNullableFlatVector<int64_t>(
           {std::nullopt, std::nullopt, std::nullopt, 1, 2, 2, 3, 5, 6}),
       makeFlatVector<std::string>(
           {"n1", "n2", "n3", "r1", "r2a", "r2b", "r3", "r5", "r6"})});

  runRangeSplitTest(core::JoinType::kLeft, {leftBatch}, {rightBatch}, "");
  runRangeSplitTest(
      core::JoinType::kLeft, {leftBatch}, {rightBatch}, "rv <> 'r2a'");
  runRangeSplitTest(core::JoinType::kFull, {leftBatch}, {rightBatch}, "");
  // 0-row probe partition + 3-slice range build on RIGHT & FULL joins.
  runRangeSplitTest(
      core::JoinType::kRight,
      {leftBatch},
      {rightBatch},
      "",
      /*emptyProbe=*/true);
  runRangeSplitTest(
      core::JoinType::kFull,
      {leftBatch},
      {rightBatch},
      "",
      /*emptyProbe=*/true);
}

TEST_F(BmHashProbeTest, MidRestoreCloseLeavesNoLeaks) {
  auto leftType = ROW({"lk", "lv"}, {BIGINT(), VARCHAR()});
  auto rightType = ROW({"rk", "rv"}, {BIGINT(), VARCHAR()});
  std::vector<int64_t> keys(128);
  std::iota(keys.begin(), keys.end(), 0);
  auto batch = makeRowVector(
      {"lk", "lv"},
      {makeFlatVector<int64_t>(keys),
       makeFlatVector<std::string>(std::vector<std::string>(128, "p"))});
  auto rBatch = makeRowVector(
      {"rk", "rv"},
      {makeFlatVector<int64_t>(keys),
       makeFlatVector<std::string>(std::vector<std::string>(128, "r"))});
  auto node =
      makeJoinNode(core::JoinType::kInner, leftType, rightType, {"lk"}, {"rk"});
  auto env = makeEnv(
      node,
      {{core::QueryConfig::kSpillEnabled, "true"},
       {core::QueryConfig::kJoinSpillEnabled, "true"},
       {core::QueryConfig::kSpillNumPartitionBits, "2"}});
  env.build->addInput(rBatch);
  memory::MemoryReclaimer::Stats reclaimStats;
  env.build->reclaim(0, reclaimStats);
  env.build->noMoreInput();

  // Complete R_0 (route-only) and begin R_1, then close mid-round.
  ContinueFuture f = ContinueFuture::makeEmpty();
  ASSERT_EQ(BlockingReason::kNotBlocked, env.probe->isBlocked(&f));
  env.probe->addInput(batch);
  env.probe->noMoreInput();
  ASSERT_EQ(nullptr, env.probe->getOutput());

  env.build->isBlocked(&f);
  ASSERT_EQ(BlockingReason::kNotBlocked, env.probe->isBlocked(&f));
  EXPECT_EQ(BmHashProbe::State::kRunning, env.probe->state());

  // Close before draining R_1; must cancel cleanly without leaks/assertions.
  env.probe->close();
  EXPECT_EQ(BmHashJoinBridge::State::kCancelled, env.bridge->state());
  env.close();
}

} // namespace
} // namespace bytedance::bolt::exec::bm
