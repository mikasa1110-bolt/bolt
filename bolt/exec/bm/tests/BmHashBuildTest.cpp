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

#include "bolt/exec/bm/BmHashBuild.h"

#include <cstring>
#include <memory>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

#include "bolt/common/base/tests/GTestUtils.h"
#include "bolt/common/file/FileSystems.h"
#include "bolt/common/memory/MemoryArbitrator.h"
#include "bolt/common/memory/bm/AllocateSize.h"
#include "bolt/common/testutil/TestValue.h"
#include "bolt/exec/Driver.h"
#include "bolt/exec/Task.h"
#include "bolt/exec/tests/utils/OperatorTestBase.h"
#include "bolt/exec/tests/utils/PlanBuilder.h"
#include "bolt/exec/tests/utils/TempDirectoryPath.h"
#include "bolt/vector/LazyVector.h"

namespace bytedance::bolt::exec::bm {
namespace {

using bytedance::bolt::exec::test::OperatorTestBase;
using bytedance::bolt::exec::test::PlanBuilder;
using bytedance::bolt::exec::test::TempDirectoryPath;

class CountingVectorLoader final : public VectorLoader {
 public:
  CountingVectorLoader(VectorPtr data, int32_t& loadCalls)
      : data_(std::move(data)), loadCalls_(loadCalls) {}

 protected:
  void loadInternal(
      RowSet /*rows*/,
      ValueHook* /*hook*/,
      vector_size_t /*resultSize*/,
      VectorPtr* result) override {
    ++loadCalls_;
    *result = data_;
  }

 private:
  VectorPtr data_;
  int32_t& loadCalls_;
};

class BmHashBuildTest : public OperatorTestBase {
 protected:
  static void SetUpTestCase() {
    BOLT_TEST_VALUE_ENABLE();
    OperatorTestBase::SetUpTestCase();
  }

  void SetUp() override {
    OperatorTestBase::SetUp();
    filesystems::registerLocalFileSystem();
    spillDirectory_ = TempDirectoryPath::create();
  }

  std::shared_ptr<const core::HashJoinNode> makeJoinNode(
      core::JoinType joinType,
      const RowTypePtr& leftType,
      const RowTypePtr& rightType,
      const std::vector<std::string>& keyNames,
      bool nullAware = false,
      core::TypedExprPtr filter = nullptr) {
    std::vector<std::string> leftNames;
    std::vector<TypePtr> leftTypes;
    leftNames.reserve(leftType->size());
    leftTypes.reserve(leftType->size());
    for (column_index_t i = 0; i < leftType->size(); ++i) {
      leftNames.push_back("l_" + leftType->nameOf(i));
      leftTypes.push_back(leftType->childAt(i));
    }
    auto uniqueLeftType = ROW(std::move(leftNames), std::move(leftTypes));
    auto left = std::make_shared<core::ValuesNode>(
        "left",
        std::vector<RowVectorPtr>{std::dynamic_pointer_cast<RowVector>(
            BaseVector::create(uniqueLeftType, 0, pool()))});
    auto right = std::make_shared<core::ValuesNode>(
        "right",
        std::vector<RowVectorPtr>{std::dynamic_pointer_cast<RowVector>(
            BaseVector::create(rightType, 0, pool()))});
    std::vector<core::FieldAccessTypedExprPtr> leftKeys;
    std::vector<core::FieldAccessTypedExprPtr> rightKeys;
    for (const auto& name : keyNames) {
      leftKeys.push_back(std::make_shared<core::FieldAccessTypedExpr>(
          leftType->findChild(name), "l_" + name));
      rightKeys.push_back(std::make_shared<core::FieldAccessTypedExpr>(
          rightType->findChild(name), name));
    }
    auto outputType = uniqueLeftType;
    if (joinType == core::JoinType::kLeftSemiProject ||
        joinType == core::JoinType::kRightSemiProject) {
      auto outNames = uniqueLeftType->names();
      auto outTypes = uniqueLeftType->children();
      outNames.push_back("exists");
      outTypes.push_back(BOOLEAN());
      outputType = ROW(std::move(outNames), std::move(outTypes));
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
        std::move(outputType));
  }

  struct TestEnv {
    std::shared_ptr<Task> task;
    std::shared_ptr<Driver> driver;
    std::shared_ptr<BmHashJoinBridge> bridge;
    std::unique_ptr<BmHashBuild> build;
  };

  TestEnv makeEnv(
      const std::shared_ptr<const core::HashJoinNode>& joinNode,
      std::unordered_map<std::string, std::string> configs = {},
      bool withSpillDir = true,
      uint64_t queryPoolCap = 0) {
    configs[core::QueryConfig::kBufferManagerEnabled] = "true";
    auto plan = PlanBuilder()
                    .values({makeRowVector({makeFlatVector<int64_t>({1})})})
                    .planFragment();
    auto queryCtx = core::QueryCtx::create(
        driverExecutor_.get(), core::QueryConfig{std::move(configs)});
    if (queryPoolCap > 0) {
      queryCtx->testingOverrideMemoryPool(memory::memoryManager()->addRootPool(
          "bm-hash-build-capped",
          queryPoolCap,
          memory::MemoryReclaimer::create()));
    }
    std::optional<common::SpillDiskOptions> spillOpts;
    if (withSpillDir) {
      spillOpts = common::SpillDiskOptions{
          .spillDirPath = spillDirectory_->path, .spillDirCreated = true};
    }
    auto task = Task::create(
        "bm-hash-build-test",
        std::move(plan),
        0,
        std::move(queryCtx),
        Task::ExecutionMode::kParallel,
        Consumer{},
        0,
        std::move(spillOpts));
    auto driver = Driver::testingCreate(
        std::make_unique<DriverCtx>(task, 0, 0, kUngroupedGroupId, 0));
    auto bridge = std::make_shared<BmHashJoinBridge>();
    bridge->start();
    auto build =
        std::make_unique<BmHashBuild>(0, driver->driverCtx(), joinNode, bridge);
    build->initialize();
    return TestEnv{
        .task = std::move(task),
        .driver = std::move(driver),
        .bridge = std::move(bridge),
        .build = std::move(build),
    };
  }

  void assertBuildSpillStats(const OperatorStats& stats) {
    EXPECT_GT(stats.spilledBytes, 0);
    EXPECT_GT(stats.spilledInputBytes, 0);
    EXPECT_GT(stats.spilledRows, 0);
    EXPECT_GT(stats.spilledPartitions, 0);
    EXPECT_GT(stats.spilledFiles, 0);
    EXPECT_GT(stats.runtimeStats.count("spillRuns"), 0);
    EXPECT_GT(stats.runtimeStats.count(Operator::kSpillWrites), 0);

    // All spill*Time and spillRead*Time are zero/absent.
    EXPECT_EQ(0, stats.spillTotalTime);
    for (const auto* name : {
             "spillTotalTime",
             "spillFillTime",
             "spillSortTime",
             "spillConvertTime",
             "spillSerializationTime",
             "spillFlushTime",
             "spillWriteTime",
             "spillReadTotalTime",
             "spillDecompressTotalTime",
             "spillReadIOTotalTime",
         }) {
      EXPECT_EQ(0, stats.runtimeStats.count(name))
          << "Unexpected stat: " << name;
    }
  }

  std::shared_ptr<TempDirectoryPath> spillDirectory_;
};

// Regression #1: Real Operator::MemoryReclaimer::reclaim path succeeds during
// addInput even when Driver wraps addInput in NonReclaimableSectionGuard.
TEST_F(BmHashBuildTest, RealArbitrationReclaimWorksInsideAddInput) {
  auto type = ROW({"k", "v"}, {BIGINT(), VARCHAR()});
  auto node = makeJoinNode(core::JoinType::kInner, type, type, {"k"});
  auto env = makeEnv(
      node,
      {{core::QueryConfig::kSpillEnabled, "true"},
       {core::QueryConfig::kJoinSpillEnabled, "true"},
       {core::QueryConfig::kSpillNumPartitionBits, "2"}});

  std::vector<int64_t> keys(128);
  std::iota(keys.begin(), keys.end(), 0);
  auto batch = makeRowVector({
      makeFlatVector<int64_t>(keys),
      makeFlatVector<std::string>(std::vector<std::string>(128, "payload-str")),
  });
  env.build->addInput(batch);
  ASSERT_EQ(BmHashBuild::Phase::kSampling, env.build->phase());

  uint64_t reclaimed = 0;
  memory::MemoryReclaimer::Stats reclaimStats;
#ifndef NDEBUG
  bool hookFired = false;
  {
    SCOPED_TESTVALUE_SET(
        "bytedance::bolt::exec::bm::BmHashBuild::appendToStore",
        std::function<void(BmHashBuild*)>([&](BmHashBuild* op) {
          if (op != env.build.get() || hookFired) {
            return;
          }
          hookFired = true;
          EXPECT_FALSE(op->testingNonReclaimable());
          env.task->requestPause().wait();
          {
            memory::ScopedMemoryArbitrationContext arbCtx(op->pool());
            reclaimed = op->pool()->reclaim(0, 0, reclaimStats);
          }
          Task::resume(env.task);
        }));
    // Simulate Driver::CALL_OPERATOR setting nonReclaimableSection_ = true.
    Operator::NonReclaimableSectionGuard driverGuard(env.build.get());
    env.build->addInput(batch);
  }
  EXPECT_TRUE(hookFired);
#else
  {
    Operator::NonReclaimableSectionGuard driverGuard(env.build.get());
    env.build->addInput(batch);
    Operator::ReclaimableSectionGuard appendGuard(env.build.get());
    EXPECT_FALSE(env.build->testingNonReclaimable());
    env.task->requestPause().wait();
    {
      memory::ScopedMemoryArbitrationContext arbCtx(env.build->pool());
      reclaimed = env.build->pool()->reclaim(0, 0, reclaimStats);
    }
    Task::resume(env.task);
  }
#endif
  EXPECT_GT(reclaimed, 0);
  EXPECT_EQ(0, reclaimStats.numNonReclaimableAttempts);
  {
    const auto stats = env.build->stats().rlock();
    assertBuildSpillStats(*stats);
  }

  env.build->noMoreInput();
  env.build->close();
  env.bridge->cancel();
}

// Regression #2: 1st-batch sampling reclaim() materializes store and spills
// with non-time spill stats (all spill*Time / spillRead*Time == 0).
TEST_F(BmHashBuildTest, FirstBatchSamplingReclaimAndNonTimeSpillStats) {
  auto type = ROW({"k", "v"}, {BIGINT(), VARCHAR()});
  auto node = makeJoinNode(core::JoinType::kInner, type, type, {"k"});
  auto env = makeEnv(
      node,
      {{core::QueryConfig::kSpillEnabled, "true"},
       {core::QueryConfig::kJoinSpillEnabled, "true"},
       {core::QueryConfig::kSpillNumPartitionBits, "2"}});

  std::vector<int64_t> keys(256);
  std::iota(keys.begin(), keys.end(), 0);
  env.build->addInput(makeRowVector({
      makeFlatVector<int64_t>(keys),
      makeFlatVector<std::string>(
          std::vector<std::string>(256, std::string(64, 's'))),
  }));
  ASSERT_FALSE(env.build->testingNoMoreInput());
  ASSERT_EQ(BmHashBuild::Phase::kSampling, env.build->phase());
  EXPECT_TRUE(env.build->canReclaim());

  uint64_t reclaimable = 0;
  ASSERT_TRUE(env.build->reclaimableBytes(reclaimable));
  EXPECT_GT(reclaimable, 0);

  memory::MemoryReclaimer::Stats reclaimStats;
  env.build->reclaim(0, reclaimStats);
  ASSERT_NE(nullptr, env.build->testingStore());
  EXPECT_EQ(
      env.build->testingStore()->allocationPool().get(),
      env.build->testingExternalReclaimPool());
  EXPECT_EQ(BmHashBuild::Phase::kWriting, env.build->phase());

  {
    const auto stats = env.build->stats().rlock();
    assertBuildSpillStats(*stats);
  }

  // Drain through route-only restore loop and verify all keys survive.
  env.build->noMoreInput();
  uint64_t restoredDistinct = 0;
  for (;;) {
    ContinueFuture probeFuture = ContinueFuture::makeEmpty();
    auto acquired = env.bridge->acquirePublication(&probeFuture);
    if (!acquired.has_value()) {
      ContinueFuture buildFuture = ContinueFuture::makeEmpty();
      const auto reason = env.build->isBlocked(&buildFuture);
      if (reason == BlockingReason::kNotBlocked && env.build->isFinished()) {
        break;
      }
      continue;
    }
    if (acquired->finished) {
      break;
    }
    if (acquired->publication->hasHashTable()) {
      restoredDistinct += acquired->publication->table->numDistinct();
    }
    env.bridge->finishRound(std::move(acquired->publication));
  }
  EXPECT_EQ(256, restoredDistinct);
}

// Regression #3: Resident publish releases 80 MiB output headroom so a sibling
// probe pool under the same 128 MiB root pool can allocate 64 MiB.
TEST_F(BmHashBuildTest, ResidentPublishDownsizesOutputHeadroomForProbe) {
  auto type = ROW({"k"}, {BIGINT()});
  auto node = makeJoinNode(core::JoinType::kInner, type, type, {"k"});
  auto env = makeEnv(
      node,
      {{core::QueryConfig::kSpillEnabled, "true"},
       {core::QueryConfig::kJoinSpillEnabled, "true"},
       {core::QueryConfig::kPreferredOutputBatchBytes,
        std::to_string(10ULL << 20)},
       {core::QueryConfig::kOutputBatchMemoryReservationMultiple, "8"}},
      /*withSpillDir=*/true,
      /*queryPoolCap=*/128ULL << 20);

  std::vector<int64_t> keys(128);
  std::iota(keys.begin(), keys.end(), 1);
  env.build->addInput(makeRowVector({makeFlatVector<int64_t>(keys)}));
  env.build->noMoreInput();

  EXPECT_LT(
      env.build->pool()->reservedBytes() - env.build->pool()->currentBytes(),
      8ULL << 20);
  EXPECT_LT(env.build->pool()->availableReservation(), 8ULL << 20);
  auto probePool = env.task->pool()->addLeafChild("sibling-probe");
  void* buf = probePool->allocate(64ULL << 20);
  ASSERT_NE(nullptr, buf);
  probePool->free(buf, 64ULL << 20);

  auto pub = env.bridge->acquirePublication(nullptr);
  ASSERT_TRUE(pub.has_value() && pub->publication->hasHashTable());
  EXPECT_EQ(128, pub->publication->table->numDistinct());
  env.bridge->finishRound(std::move(pub->publication));
}

// Regression #4: Unloaded LazyVector key and dependent columns across multiple
// partitions and null filtering.
TEST_F(BmHashBuildTest, LoadsLazyColumnsAndSkipsDependentOnEarlyExit) {
  auto type = ROW({"k", "dep"}, {BIGINT(), VARCHAR()});

  // 4a) Multi-batch 8-partition build with lazy key and dependent columns.
  {
    auto node = makeJoinNode(core::JoinType::kInner, type, type, {"k"});
    auto env = makeEnv(
        node,
        {{core::QueryConfig::kSpillEnabled, "true"},
         {core::QueryConfig::kJoinSpillEnabled, "true"},
         {core::QueryConfig::kSpillNumPartitionBits, "3"}});

    int32_t keyLoads = 0;
    int32_t depLoads = 0;
    auto makeLazyBatch = [&](std::vector<std::optional<int64_t>> kVals,
                             std::vector<std::string> dVals) {
      auto keyData = makeNullableFlatVector<int64_t>(kVals);
      auto depData = makeFlatVector<std::string>(dVals);
      auto lazyKey = std::make_shared<LazyVector>(
          pool(),
          BIGINT(),
          kVals.size(),
          std::make_unique<CountingVectorLoader>(keyData, keyLoads));
      auto lazyDep = std::make_shared<LazyVector>(
          pool(),
          VARCHAR(),
          dVals.size(),
          std::make_unique<CountingVectorLoader>(depData, depLoads));
      return std::make_shared<RowVector>(
          pool(),
          type,
          nullptr,
          kVals.size(),
          std::vector<VectorPtr>{lazyKey, lazyDep});
    };

    env.build->addInput(
        makeLazyBatch({1, std::nullopt, 2, 3}, {"a", "skip", "b", "c"}));
    env.build->addInput(
        makeLazyBatch({4, 5, std::nullopt, 6}, {"d", "e", "skip", "f"}));
    env.build->noMoreInput();
    EXPECT_EQ(2, keyLoads);
    EXPECT_EQ(2, depLoads);

    auto pub = env.bridge->acquirePublication(nullptr);
    ASSERT_TRUE(pub.has_value() && pub->publication->hasHashTable());
    EXPECT_EQ(6, pub->publication->table->numDistinct());
    EXPECT_TRUE(pub->publication->metadata.hasAnyBuildRows);
    env.bridge->finishRound(std::move(pub->publication));
  }

  // 4b) Null-aware anti join without filter early-terminates without loading
  // dependent LazyVector.
  {
    auto node = makeJoinNode(
        core::JoinType::kAnti, type, type, {"k"}, /*nullAware=*/true);
    auto env = makeEnv(node);
    int32_t keyLoads = 0;
    int32_t depLoads = 0;
    auto lazyKey = std::make_shared<LazyVector>(
        pool(),
        BIGINT(),
        2,
        std::make_unique<CountingVectorLoader>(
            makeNullableFlatVector<int64_t>({1, std::nullopt}), keyLoads));
    auto lazyDep = std::make_shared<LazyVector>(
        pool(),
        VARCHAR(),
        2,
        std::make_unique<CountingVectorLoader>(
            makeFlatVector<std::string>({"a", "b"}), depLoads));
    env.build->addInput(std::make_shared<RowVector>(
        pool(), type, nullptr, 2, std::vector<VectorPtr>{lazyKey, lazyDep}));
    EXPECT_EQ(1, keyLoads);
    EXPECT_EQ(0, depLoads);
    EXPECT_FALSE(env.build->needsInput());
    auto pub = env.bridge->acquirePublication(nullptr);
    ASSERT_TRUE(pub.has_value() && !pub->publication->hasHashTable());
    EXPECT_TRUE(pub->publication->buildSummary.hasNullKeys);
    env.bridge->finishRound(std::move(pub->publication));
    env.build->noMoreInput();
  }
}

// Regression #5: All-null keys set hasAnyInputRows=true, hasNullKeys=true,
// metadata.hasAnyBuildRows=false, and record exact stats->numNullKeys.
TEST_F(BmHashBuildTest, AllNullKeysReportHasAnyBuildRowsFalseAndExactCount) {
  auto type = ROW({"k"}, {BIGINT()});
  for (const auto joinType :
       {core::JoinType::kInner, core::JoinType::kLeftSemiProject}) {
    auto node = makeJoinNode(joinType, type, type, {"k"});
    auto env = makeEnv(node);
    env.build->addInput(makeRowVector({makeNullableFlatVector<int64_t>(
        {std::nullopt, std::nullopt, std::nullopt})}));
    env.build->noMoreInput();

    auto pub = env.bridge->acquirePublication(nullptr);
    ASSERT_TRUE(pub.has_value() && pub->publication != nullptr);
    EXPECT_FALSE(pub->publication->hasHashTable());
    EXPECT_TRUE(pub->publication->buildSummary.hasAnyInputRows);
    EXPECT_TRUE(pub->publication->buildSummary.hasNullKeys);
    EXPECT_TRUE(pub->publication->buildSummary.inputComplete);
    EXPECT_FALSE(pub->publication->metadata.hasAnyBuildRows);
    EXPECT_EQ(3, env.build->stats().rlock()->numNullKeys);
    env.bridge->finishRound(std::move(pub->publication));
  }
}

// Regression #6: Missing spillDirectory disables spilling; kMaxSpillBytes
// limit throws kSpillLimitExceeded.
TEST_F(BmHashBuildTest, RespectsMissingSpillDirAndMaxSpillBytesLimit) {
  auto type = ROW({"k"}, {BIGINT()});
  auto node = makeJoinNode(core::JoinType::kInner, type, type, {"k"});

  // 6a) Without a spill directory, Task refuses to start BufferManager; when
  // join spill is disabled, canSpill() and canReclaim() are both false.
  {
    BOLT_ASSERT_THROW(
        makeEnv(
            node,
            {{core::QueryConfig::kSpillEnabled, "true"},
             {core::QueryConfig::kJoinSpillEnabled, "true"}},
            /*withSpillDir=*/false),
        "spill directory is not configured");
    auto env = makeEnv(
        node,
        {{core::QueryConfig::kSpillEnabled, "true"},
         {core::QueryConfig::kJoinSpillEnabled, "false"}});
    EXPECT_FALSE(env.build->testingCanSpill());
    EXPECT_FALSE(env.build->canReclaim());
    env.build->close();
    env.bridge->cancel();
  }

  // 6b) Tiny kMaxSpillBytes triggers kSpillLimitExceeded when spilling.
  {
    auto env = makeEnv(
        node,
        {{core::QueryConfig::kSpillEnabled, "true"},
         {core::QueryConfig::kJoinSpillEnabled, "true"},
         {core::QueryConfig::kMaxSpillBytes, "1"}});
    std::vector<int64_t> keys(128);
    std::iota(keys.begin(), keys.end(), 0);
    env.build->addInput(makeRowVector({makeFlatVector<int64_t>(keys)}));
    memory::MemoryReclaimer::Stats reclaimStats;
    try {
      env.build->reclaim(0, reclaimStats);
      FAIL() << "Expected kSpillLimitExceeded";
    } catch (const BoltRuntimeError& error) {
      EXPECT_EQ(error_code::kSpillLimitExceeded, error.errorCode());
    }
    env.build->close();
    env.bridge->cancel();
  }
}

// Regression #7: fixed 4 MiB row / 2 MiB heap block sizing and honest dedup
// stat.
TEST_F(BmHashBuildTest, FixedBlockSizingAndHonestDedupMetric) {
  auto type = ROW({"k", "v"}, {BIGINT(), VARCHAR()});
  auto node = makeJoinNode(core::JoinType::kLeftSemiFilter, type, type, {"k"});

  // Single batch on unbounded pool -> single partition with 4 MiB row / 2 MiB
  // heap / 128 MiB chunkHeapTargetBytes, dedup stat == 1.
  {
    auto env = makeEnv(
        node,
        {{core::QueryConfig::kSpillEnabled, "true"},
         {core::QueryConfig::kJoinSpillEnabled, "true"}});
    env.build->addInput(makeRowVector({
        makeFlatVector<int64_t>({1, 2, 3, 4}),
        makeFlatVector<std::string>({"a", "b", "c", "d"}),
    }));
    env.build->noMoreInput();
    EXPECT_EQ(0, env.build->initialPlan().partitionBits.numBits());
    EXPECT_EQ(
        memory::bm::allocateSizeBytes(memory::bm::AllocateSize::kLarge),
        env.build->initialPlan().rowBlockSize);
    EXPECT_EQ(2U << 20, env.build->initialPlan().heapBlockSize);
    EXPECT_EQ(128ULL << 20, env.build->initialPlan().chunkHeapTargetBytes);
    const auto stats = env.build->stats().rlock();
    const auto it = stats->runtimeStats.find("triggerDeduplicateInHashBuild");
    ASSERT_NE(it, stats->runtimeStats.end());
    EXPECT_EQ(1, it->second.sum);
    env.bridge->cancel();
  }

  // Multi-batch with long non-inline strings on unbounded pool -> 8 partitions
  // with 4 MiB row / 2 MiB heap / 128 MiB chunkHeapTargetBytes.
  {
    auto innerNode = makeJoinNode(core::JoinType::kInner, type, type, {"k"});
    auto env = makeEnv(
        innerNode,
        {{core::QueryConfig::kSpillEnabled, "true"},
         {core::QueryConfig::kJoinSpillEnabled, "true"},
         {core::QueryConfig::kSpillNumPartitionBits, "3"}});
    std::vector<int64_t> keys(2500);
    std::iota(keys.begin(), keys.end(), 0);
    std::vector<std::string> longStrings(2500, std::string(1024, 'x'));
    auto batch = makeRowVector({
        makeFlatVector<int64_t>(keys),
        makeFlatVector<std::string>(longStrings),
    });
    env.build->addInput(batch);
    env.build->addInput(batch);
    const auto plan = env.build->initialPlan();
    const uint64_t numPartitions = uint64_t{1} << plan.partitionBits.numBits();
    EXPECT_EQ(8, numPartitions);
    EXPECT_EQ(
        memory::bm::allocateSizeBytes(memory::bm::AllocateSize::kLarge),
        plan.rowBlockSize);
    EXPECT_EQ(2U << 20, plan.heapBlockSize);
    EXPECT_EQ(128ULL << 20, plan.chunkHeapTargetBytes);
    env.build->close();
    env.bridge->cancel();
  }

  // Single batch under tight queryPoolCap (64 MiB <= 128 MiB) -> keeps fixed
  // 2 MiB heapBlockSize, and when flatBytes + proportional table admission
  // exceeds referenceBudget, chooses multi-partition starting at bit 48 and
  // falls back to spilled route instead of single-partition resident.
  {
    auto innerNode = makeJoinNode(core::JoinType::kInner, type, type, {"k"});
    auto env = makeEnv(
        innerNode,
        {{core::QueryConfig::kSpillEnabled, "true"},
         {core::QueryConfig::kJoinSpillEnabled, "true"},
         {core::QueryConfig::kSpillNumPartitionBits, "2"},
         {core::QueryConfig::kPreferredOutputBatchBytes,
          std::to_string(10ULL << 20)},
         {core::QueryConfig::kOutputBatchMemoryReservationMultiple, "8"}},
        /*withSpillDir=*/true,
        /*queryPoolCap=*/64ULL << 20);
    constexpr int32_t kLargeRows = 4800;
    std::vector<int64_t> keys(kLargeRows);
    std::iota(keys.begin(), keys.end(), 0);
    std::vector<std::string> vals;
    vals.reserve(kLargeRows);
    for (int32_t i = 0; i < kLargeRows; ++i) {
      vals.push_back(std::string(10240, 'a' + (i % 26)));
    }
    env.build->addInput(makeRowVector({
        makeFlatVector<int64_t>(keys),
        makeFlatVector<std::string>(vals),
    }));
    env.build->noMoreInput();
    EXPECT_EQ(48, env.build->initialPlan().partitionBits.begin());
    EXPECT_EQ(2, env.build->initialPlan().partitionBits.numBits());
    EXPECT_EQ(2U << 20, env.build->initialPlan().heapBlockSize);
    EXPECT_EQ(BmHashBuild::Phase::kRestoring, env.build->phase());
    auto pub = env.bridge->acquirePublication(nullptr);
    ASSERT_TRUE(pub.has_value() && pub->publication != nullptr);
    EXPECT_EQ(BmRoundKind::kRouteOnly, pub->publication->roundKind);
    env.bridge->finishRound(std::move(pub->publication));
    env.build->close();
    env.bridge->cancel();
  }
}

TEST_F(BmHashBuildTest, StopsKeyValueIdAnalysisOnceAnyKeyOverflows) {
  auto type = ROW({"k1", "k2", "v"}, {BIGINT(), VARCHAR(), BIGINT()});
  auto node = makeJoinNode(core::JoinType::kInner, type, type, {"k1", "k2"});
  auto env = makeEnv(
      node,
      {{core::QueryConfig::kSpillEnabled, "true"},
       {core::QueryConfig::kJoinSpillEnabled, "false"}});

  // Batch 1 keeps k1 small (distinct 0..9) while k2 overflows string value IDs.
  constexpr vector_size_t kRows = 2000;
  auto makeBatch = [&](int64_t batchId, int64_t k1Base) {
    std::vector<int64_t> k1(kRows);
    std::vector<std::string> k2;
    std::vector<int64_t> v(kRows);
    k2.reserve(kRows);
    for (vector_size_t i = 0; i < kRows; ++i) {
      k1[i] = k1Base + (i % 10);
      k2.push_back(fmt::format(
          "overflow-{}-{:05d}-{}", batchId, i, std::string(600, 'x')));
      v[i] = batchId * kRows + i;
    }
    return makeRowVector({
        makeFlatVector<int64_t>(k1),
        makeFlatVector<std::string>(k2),
        makeFlatVector<int64_t>(v),
    });
  };

  env.build->addInput(makeBatch(0, 0));
  env.build->addInput(makeBatch(1, 10000));
  env.build->noMoreInput();

  auto pub = env.bridge->acquirePublication(nullptr);
  ASSERT_TRUE(pub.has_value() && pub->publication->hasHashTable());
  auto& table = pub->publication->table;
  EXPECT_EQ(BaseHashTable::HashMode::kHash, table->hashMode());
  EXPECT_EQ(static_cast<uint64_t>(kRows * 2), table->numDistinct());
  // Analysis stopped on batch 0 when k2 overflowed, so batch 1's k1 keys
  // (10000..10009) must not have been fed into k1's hasher stats.
  auto k1Filter = table->hashers()[0]->getFilter(false);
  ASSERT_NE(nullptr, k1Filter);
  EXPECT_TRUE(k1Filter->testInt64(0));
  EXPECT_FALSE(k1Filter->testInt64(10000));

  auto probeInput = makeRowVector({
      makeFlatVector<int64_t>({0, 10000, 99999}),
      makeFlatVector<std::string>({
          fmt::format("overflow-0-00000-{}", std::string(600, 'x')),
          fmt::format("overflow-1-00000-{}", std::string(600, 'x')),
          "missing",
      }),
  });
  SelectivityVector probeRows(probeInput->size());
  HashLookup lookup(table->hashers(), false);
  table->prepareForJoinProbe(lookup, probeInput, probeRows, true);
  table->joinProbe(lookup);
  EXPECT_NE(nullptr, lookup.hits[0]);
  EXPECT_NE(nullptr, lookup.hits[1]);
  EXPECT_EQ(nullptr, lookup.hits[2]);

  env.bridge->finishRound(std::move(pub->publication));
  env.build->close();
}

TEST_F(BmHashBuildTest, SamplingBoundedReclaimSpillsAllNewlyCreatedPartitions) {
  auto type = ROW({"k", "v"}, {BIGINT(), VARCHAR()});
  auto node = makeJoinNode(core::JoinType::kInner, type, type, {"k"});
  auto env = makeEnv(
      node,
      {{core::QueryConfig::kSpillEnabled, "true"},
       {core::QueryConfig::kJoinSpillEnabled, "true"},
       {core::QueryConfig::kSpillNumPartitionBits, "2"}},
      /*withSpillDir=*/true,
      /*queryPoolCap=*/64ULL << 20);

  std::vector<int64_t> keys(256);
  std::iota(keys.begin(), keys.end(), 0);
  env.build->addInput(makeRowVector({
      makeFlatVector<int64_t>(keys),
      makeFlatVector<std::string>(
          std::vector<std::string>(256, std::string(64, 's'))),
  }));
  ASSERT_EQ(BmHashBuild::Phase::kSampling, env.build->phase());

  memory::MemoryReclaimer::Stats reclaimStats;
  env.build->reclaim(/*targetBytes=*/1, reclaimStats);
  ASSERT_NE(nullptr, env.build->testingStore());
  EXPECT_EQ(0, env.build->testingStore()->reclaimableBytes());
  EXPECT_EQ(0, env.build->testingStore()->allocationPool()->currentBytes());
  EXPECT_EQ(
      0, env.build->testingStore()->allocationPool()->availableReservation());
  {
    const auto stats = env.build->stats().rlock();
    assertBuildSpillStats(*stats);
  }
  env.build->close();
}

TEST_F(
    BmHashBuildTest,
    NonSpillableBuildNeverInternallySpillsUnderTightMemory) {
  auto type = ROW({"k", "v"}, {BIGINT(), VARCHAR()});
  auto node = makeJoinNode(core::JoinType::kInner, type, type, {"k"});
  auto env = makeEnv(
      node,
      {{core::QueryConfig::kSpillEnabled, "true"},
       {core::QueryConfig::kJoinSpillEnabled, "false"},
       {core::QueryConfig::kPreferredOutputBatchBytes, "65536"},
       {core::QueryConfig::kOutputBatchMemoryReservationMultiple, "1"}},
      /*withSpillDir=*/true,
      /*queryPoolCap=*/14ULL << 20);

  constexpr int32_t kRowsPerBatch = 2500;
  auto makeBatch = [&](int64_t baseKey) {
    std::vector<int64_t> keys(kRowsPerBatch);
    std::iota(keys.begin(), keys.end(), baseKey);
    return makeRowVector({
        makeFlatVector<int64_t>(keys),
        makeFlatVector<std::string>(
            std::vector<std::string>(kRowsPerBatch, std::string(1024, 'v'))),
    });
  };
  env.build->addInput(makeBatch(0));
  env.build->addInput(makeBatch(kRowsPerBatch));
  ASSERT_NE(nullptr, env.build->testingStore());
  EXPECT_TRUE(env.build->testingStore()->canUseAppendedRows());
  env.build->noMoreInput();

  EXPECT_FALSE(env.build->testingCanSpill());
  EXPECT_GT(env.build->testingStore()->appendStats().reserveFailureCount, 0);
  EXPECT_EQ(0, env.build->testingStore()->reclaimStats().callCount);
  EXPECT_EQ(0, env.build->stats().rlock()->spilledBytes);

  auto pub = env.bridge->acquirePublication(nullptr);
  ASSERT_TRUE(pub.has_value() && pub->publication->hasHashTable());
  EXPECT_EQ(kRowsPerBatch * 2, pub->publication->table->numDistinct());
  env.bridge->finishRound(std::move(pub->publication));
  env.build->close();
}

TEST_F(
    BmHashBuildTest,
    MultiBatchNullAwareAntiEarlyTerminationReleasesStoreAndCloseCancelsBridge) {
  auto type = ROW({"k", "dep"}, {BIGINT(), VARCHAR()});

  // Part A: early termination after multi-batch store creation releases store_
  // and sets hasAnyBuildRows == false.
  {
    auto node = makeJoinNode(
        core::JoinType::kAnti, type, type, {"k"}, /*nullAware=*/true);
    auto env = makeEnv(node);
    env.build->addInput(makeRowVector({
        makeNullableFlatVector<int64_t>({1, 2}),
        makeFlatVector<std::string>({"a", "b"}),
    }));
    env.build->addInput(makeRowVector({
        makeNullableFlatVector<int64_t>({3, 4}),
        makeFlatVector<std::string>({"c", "d"}),
    }));
    ASSERT_NE(nullptr, env.build->testingStore());

    env.build->addInput(makeRowVector({
        makeNullableFlatVector<int64_t>({5, std::nullopt}),
        makeFlatVector<std::string>({"e", "f"}),
    }));
    EXPECT_EQ(nullptr, env.build->testingStore());
    EXPECT_FALSE(env.build->needsInput());

    auto pub = env.bridge->acquirePublication(nullptr);
    ASSERT_TRUE(pub.has_value() && pub->publication != nullptr);
    EXPECT_FALSE(pub->publication->hasHashTable());
    EXPECT_TRUE(pub->publication->buildSummary.hasNullKeys);
    EXPECT_FALSE(pub->publication->metadata.hasAnyBuildRows);
    env.bridge->finishRound(std::move(pub->publication));
    env.build->close();
  }

  // Part B: closing an unfinished build cancels the bridge.
  {
    auto node = makeJoinNode(core::JoinType::kInner, type, type, {"k"});
    auto env = makeEnv(node);
    env.build->addInput(makeRowVector({
        makeFlatVector<int64_t>({1, 2}),
        makeFlatVector<std::string>({"a", "b"}),
    }));
    env.build->close();
    EXPECT_EQ(BmHashJoinBridge::State::kCancelled, env.bridge->state());
  }
}

TEST_F(BmHashBuildTest, RejectsSpillPartitionBitOverflowInConstructor) {
  auto type = ROW({"k"}, {BIGINT()});
  auto node = makeJoinNode(core::JoinType::kInner, type, type, {"k"});

  BOLT_ASSERT_USER_THROW(
      makeEnv(
          node,
          {{core::QueryConfig::kSpillEnabled, "true"},
           {core::QueryConfig::kJoinSpillEnabled, "true"},
           {core::QueryConfig::kSpillStartPartitionBit, "62"},
           {core::QueryConfig::kSpillNumPartitionBits, "3"}}),
      "exceed 64 bits");

  auto env = makeEnv(
      node,
      {{core::QueryConfig::kSpillEnabled, "true"},
       {core::QueryConfig::kJoinSpillEnabled, "false"},
       {core::QueryConfig::kSpillStartPartitionBit, "62"},
       {core::QueryConfig::kSpillNumPartitionBits, "3"}});
  EXPECT_FALSE(env.build->testingCanSpill());
  env.build->close();
}

TEST_F(
    BmHashBuildTest,
    ProactiveSpillRespectsLogicalThresholdWithoutSparseBlockFalseTrigger) {
  auto type = ROW({"k", "v"}, {BIGINT(), VARCHAR()});
  auto node = makeJoinNode(core::JoinType::kInner, type, type, {"k"});

  // Part A: sparse 8-partition input allocates 32+ MiB of physical 4 MiB/1 MiB
  // blocks but only ~10 KiB of logical bytes, so a 2 MiB threshold must NOT
  // trigger premature spilling.
  {
    auto env = makeEnv(
        node,
        {{core::QueryConfig::kSpillEnabled, "true"},
         {core::QueryConfig::kJoinSpillEnabled, "true"},
         {core::QueryConfig::kSpillNumPartitionBits, "3"},
         {core::QueryConfig::kJoinSpillMemoryThreshold,
          std::to_string(2ULL << 20)}});
    for (int b = 0; b < 2; ++b) {
      std::vector<int64_t> keys(64);
      std::iota(keys.begin(), keys.end(), b * 64);
      env.build->addInput(makeRowVector({
          makeFlatVector<int64_t>(keys),
          makeFlatVector<std::string>(
              std::vector<std::string>(64, "short-val")),
      }));
    }
    ASSERT_NE(nullptr, env.build->testingStore());
    EXPECT_EQ(0, env.build->testingStore()->reclaimStats().callCount);
    EXPECT_EQ(0, env.build->stats().rlock()->spilledRows);
    env.build->close();
    env.bridge->cancel();
  }

  // Part B: logical bytes exceeding the 4 MiB threshold trigger proactive spill
  // during addInput and drop activeLogicalUsedBytes() back within threshold.
  {
    constexpr uint64_t kThresholdBytes = 4ULL << 20;
    auto env = makeEnv(
        node,
        {{core::QueryConfig::kSpillEnabled, "true"},
         {core::QueryConfig::kJoinSpillEnabled, "true"},
         {core::QueryConfig::kSpillNumPartitionBits, "3"},
         {core::QueryConfig::kJoinSpillMemoryThreshold,
          std::to_string(kThresholdBytes)}});

    constexpr int32_t kRowsPerBatch = 1024;
    constexpr int32_t kNumBatches = 10;
    for (int32_t b = 0; b < kNumBatches; ++b) {
      std::vector<int64_t> keys(kRowsPerBatch);
      std::vector<std::string> vals;
      vals.reserve(kRowsPerBatch);
      for (int32_t i = 0; i < kRowsPerBatch; ++i) {
        keys[i] = static_cast<int64_t>(b) * kRowsPerBatch + i;
        vals.push_back(std::string(2048, 'a' + ((b + i) % 26)));
      }
      env.build->addInput(makeRowVector({
          makeFlatVector<int64_t>(keys),
          makeFlatVector<std::string>(vals),
      }));
    }

    ASSERT_NE(nullptr, env.build->testingStore());
    EXPECT_GT(env.build->testingStore()->reclaimStats().callCount, 0);
    EXPECT_LE(
        env.build->testingStore()->activeLogicalUsedBytes(), kThresholdBytes);
    {
      const auto stats = env.build->stats().rlock();
      assertBuildSpillStats(*stats);
    }
    env.build->close();
    env.bridge->cancel();
  }
}

TEST_F(
    BmHashBuildTest,
    FullJoinMultiKeyRetainNullsMaterializesDictionaryAllNulls) {
  auto type = ROW({"k1", "k2", "v"}, {BIGINT(), VARCHAR(), BIGINT()});
  auto node = makeJoinNode(core::JoinType::kFull, type, type, {"k1", "k2"});
  auto env = makeEnv(
      node,
      {{core::QueryConfig::kSpillEnabled, "true"},
       {core::QueryConfig::kJoinSpillEnabled, "true"},
       {core::QueryConfig::kSpillNumPartitionBits, "3"}});

  // Batch 0: outer dict has no nulls over a nullable base; populates
  // copiedNulls_ bits 0 and 1 with non-null (1).
  auto base0 = makeNullableFlatVector<StringView>(
      {StringView("alpha-long-key-01"),
       StringView("beta-long-key-02"),
       std::nullopt});
  env.build->addInput(makeRowVector({
      makeNullableFlatVector<int64_t>({10, 20}),
      wrapInDictionary(makeIndices({0, 1}), base0),
      makeFlatVector<int64_t>({1, 2}),
  }));

  // Batch 1: k1[0] is NULL, k2 is an outer-non-null dictionary wrapping a
  // nullable base where index 0 maps to NULL. Without pre-materializing
  // allNulls_ over activeRows_, stale bit 0 from batch 0 would leak into
  // allNulls_.
  auto base1 = makeNullableFlatVector<StringView>(
      {std::nullopt, StringView("gamma-long-key-03")});
  env.build->addInput(makeRowVector({
      makeNullableFlatVector<int64_t>({std::nullopt, 30}),
      wrapInDictionary(makeIndices({0, 1}), base1),
      makeFlatVector<int64_t>({100, 3}),
  }));

  // Batch 2: flat (NULL, NULL) reference row.
  env.build->addInput(makeRowVector({
      makeNullableFlatVector<int64_t>({std::nullopt, 40}),
      makeNullableFlatVector<StringView>(
          {std::nullopt, StringView("delta-long-key-04")}),
      makeFlatVector<int64_t>({200, 4}),
  }));

  // Batch 3: all-null base wrapped in an outer-non-null dictionary; reading
  // row 0 as non-null via a stale copiedNulls_ bit would hash an empty string
  // instead of NULL and produce a mismatched cached hash.
  auto allNullFlat =
      makeNullableFlatVector<StringView>({std::nullopt, std::nullopt});
  env.build->addInput(makeRowVector({
      makeNullableFlatVector<int64_t>({std::nullopt, 50}),
      wrapInDictionary(makeIndices({0, 1}), allNullFlat),
      makeFlatVector<int64_t>({300, 5}),
  }));

  auto store = env.build->testingStore();
  ASSERT_NE(nullptr, store);
  const auto& layout = store->sharedContainer()->layout();
  ASSERT_TRUE(layout.hasCachedHash());
  const auto cachedHashOffset = layout.cachedHashOffset();

  env.build->noMoreInput();
  auto pub = env.bridge->acquirePublication(nullptr);
  ASSERT_TRUE(pub.has_value() && pub->publication->hasHashTable());
  auto& table = pub->publication->table;

  BaseHashTable::NullKeyRowsIterator iter;
  char* nullRows[10];
  const int32_t numNullRows = table->listNullKeyRows(&iter, 10, nullRows);
  // 3 rows with (NULL, NULL) across batches 1-3 plus (50, NULL) from batch 3.
  ASSERT_EQ(4, numNullRows);

  std::vector<uint64_t> nullNullHashes;
  for (int32_t i = 0; i < numNullRows; ++i) {
    if (layout.isNull(nullRows[i], 0)) {
      uint64_t h = 0;
      std::memcpy(&h, nullRows[i] + cachedHashOffset, sizeof(uint64_t));
      nullNullHashes.push_back(h);
    }
  }
  ASSERT_EQ(3u, nullNullHashes.size());
  EXPECT_EQ(nullNullHashes[0], nullNullHashes[1]);
  EXPECT_EQ(nullNullHashes[1], nullNullHashes[2]);
  EXPECT_EQ(6u, table->numDistinct());

  env.bridge->finishRound(std::move(pub->publication));
  env.build->close();
}

TEST_F(BmHashBuildTest, RestorePolicyCapsOutputReservationMultiple) {
  auto type = ROW({"k", "v"}, {BIGINT(), VARCHAR()});
  auto node = makeJoinNode(core::JoinType::kInner, type, type, {"k"});

  // Default config (production default 8) caps restore headroom at 1 batch.
  {
    auto env = makeEnv(node);
    EXPECT_EQ(1, env.build->testingRestorePolicy().outputReservationMultiple);
    env.build->close();
    env.bridge->cancel();
  }

  // Values above 1 are capped to 1; values <= 1 are preserved as configured.
  for (const auto& [configured, expected] :
       std::vector<std::pair<uint64_t, uint64_t>>{{4, 1}, {1, 1}, {0, 0}}) {
    auto env = makeEnv(
        node,
        {{core::QueryConfig::kOutputBatchMemoryReservationMultiple,
          std::to_string(configured)}});
    EXPECT_EQ(
        expected, env.build->testingRestorePolicy().outputReservationMultiple);
    env.build->close();
    env.bridge->cancel();
  }
}

TEST_F(BmHashBuildTest, DropDuplicatesHighDuplicationSemiAndAnti) {
  auto type = ROW({"k", "v"}, {BIGINT(), BIGINT()});
  for (auto joinType :
       {core::JoinType::kLeftSemiFilter, core::JoinType::kAnti}) {
    auto node = makeJoinNode(joinType, type, type, {"k"});
    auto env = makeEnv(
        node,
        {{core::QueryConfig::kSpillEnabled, "true"},
         {core::QueryConfig::kJoinSpillEnabled, "true"}});

    constexpr vector_size_t kBatchRows = 4000;
    constexpr int32_t kDistinct = 20;
    constexpr int32_t kBatches = 5;
    for (int32_t b = 0; b < kBatches; ++b) {
      std::vector<int64_t> keys(kBatchRows);
      std::vector<int64_t> vals(kBatchRows);
      for (vector_size_t i = 0; i < kBatchRows; ++i) {
        keys[i] = i % kDistinct;
        vals[i] = b * kBatchRows + i;
      }
      env.build->addInput(makeRowVector(
          {makeFlatVector<int64_t>(keys), makeFlatVector<int64_t>(vals)}));
    }
    env.build->noMoreInput();
    auto pub = env.bridge->acquirePublication(nullptr);
    ASSERT_TRUE(pub.has_value() && pub->publication->hasHashTable());
    EXPECT_EQ(kDistinct, pub->publication->table->numDistinct());
    auto store = env.build->testingStore();
    ASSERT_NE(nullptr, store);
    EXPECT_EQ(0, store->reclaimStats().callCount);
    EXPECT_EQ(0, env.build->stats().rlock()->spilledRows);
    EXPECT_EQ(
        1,
        env.build->stats()
            .rlock()
            ->runtimeStats.at("triggerDeduplicateInHashBuild")
            .sum);
    env.bridge->finishRound(std::move(pub->publication));
    env.build->close();
  }

  // High-duplication VARCHAR keys.
  auto strType = ROW({"k", "v"}, {VARCHAR(), BIGINT()});
  auto node =
      makeJoinNode(core::JoinType::kLeftSemiFilter, strType, strType, {"k"});
  auto env = makeEnv(
      node,
      {{core::QueryConfig::kSpillEnabled, "true"},
       {core::QueryConfig::kJoinSpillEnabled, "true"}});
  constexpr int32_t kDistinct = 16;
  constexpr vector_size_t kBatchRows = 1600;
  for (int32_t b = 0; b < 5; ++b) {
    std::vector<std::string> keys;
    keys.reserve(kBatchRows);
    std::vector<int64_t> vals(kBatchRows, b);
    for (vector_size_t i = 0; i < kBatchRows; ++i) {
      keys.push_back(
          "dup_key_payload_0123456789_" + std::to_string(i % kDistinct));
    }
    env.build->addInput(makeRowVector(
        {makeFlatVector<std::string>(keys), makeFlatVector<int64_t>(vals)}));
  }
  env.build->noMoreInput();
  auto pub = env.bridge->acquirePublication(nullptr);
  ASSERT_TRUE(pub.has_value() && pub->publication->hasHashTable());
  EXPECT_EQ(kDistinct, pub->publication->table->numDistinct());
  EXPECT_EQ(0, env.build->stats().rlock()->spilledRows);
  env.bridge->finishRound(std::move(pub->publication));
  env.build->close();
}

TEST_F(BmHashBuildTest, DropDuplicatesEarlyAbandonByRatio) {
  auto type = ROW({"k", "v"}, {BIGINT(), BIGINT()});
  auto node = makeJoinNode(core::JoinType::kLeftSemiFilter, type, type, {"k"});
  auto env = makeEnv(
      node,
      {{core::QueryConfig::kAbandonBuildNoDupHashMinRows, "100"},
       {core::QueryConfig::kAbandonBuildNoDupHashMinPct, "80"}});

  constexpr vector_size_t kRows = 200;
  std::vector<int64_t> keys(kRows);
  std::iota(keys.begin(), keys.end(), 0);
  env.build->addInput(makeRowVector(
      {makeFlatVector<int64_t>(keys), makeFlatVector<int64_t>(keys)}));
  env.build->noMoreInput();

  auto pub = env.bridge->acquirePublication(nullptr);
  ASSERT_TRUE(pub.has_value() && pub->publication->hasHashTable());
  EXPECT_EQ(kRows, pub->publication->table->numDistinct());
  {
    const auto stats = env.build->stats().rlock();
    EXPECT_EQ(1, stats->runtimeStats.at("triggerDeduplicateInHashBuild").sum);
    EXPECT_EQ(
        1, stats->runtimeStats.at("earlyAbandonDeduplicateInHashBuild").sum);
  }
  env.bridge->finishRound(std::move(pub->publication));
  env.build->close();
}

TEST_F(BmHashBuildTest, DropDuplicatesReclaimFreesDedupTable) {
  auto type = ROW({"k", "v"}, {VARCHAR(), BIGINT()});
  auto node = makeJoinNode(core::JoinType::kLeftSemiFilter, type, type, {"k"});
  auto env = makeEnv(
      node,
      {{core::QueryConfig::kSpillEnabled, "true"},
       {core::QueryConfig::kJoinSpillEnabled, "true"},
       {core::QueryConfig::kAbandonBuildNoDupHashMinRows, "1000000"}});

  // Batch 0 (kSampling) populates dedup table beyond the 1 MiB leaf-pool
  // reservation quantum so dropDedup() frees real reserved bytes.
  constexpr int32_t kRows = 8192;
  std::vector<std::string> keys0;
  std::vector<int64_t> vals0;
  keys0.reserve(kRows);
  vals0.reserve(kRows);
  for (int32_t i = 0; i < kRows; ++i) {
    keys0.push_back(
        "reclaim_key_" + std::to_string(i) + "_" + std::string(256, 'a'));
    vals0.push_back(i);
  }
  env.build->addInput(makeRowVector(
      {makeFlatVector<std::string>(keys0), makeFlatVector<int64_t>(vals0)}));
  ASSERT_EQ(BmHashBuild::Phase::kSampling, env.build->phase());

  uint64_t reclaimable = 0;
  ASSERT_TRUE(env.build->reclaimableBytes(reclaimable));
  EXPECT_GT(reclaimable, 0);

  memory::MemoryReclaimer::Stats reclaimStats;
  env.build->reclaim(/*targetBytes=*/1, reclaimStats);
  EXPECT_EQ(
      1,
      env.build->stats()
          .rlock()
          ->runtimeStats.at("bmDedupDroppedByReclaim")
          .sum);

  // Feed duplicates + new keys after dedup was dropped; final table must still
  // contain the exact distinct set.
  env.build->addInput(makeRowVector(
      {makeFlatVector<std::string>(keys0), makeFlatVector<int64_t>(vals0)}));
  env.build->noMoreInput();
  auto pub = env.bridge->acquirePublication(nullptr);
  ASSERT_TRUE(pub.has_value() && pub->publication->hasHashTable());
  EXPECT_EQ(kRows, pub->publication->table->numDistinct());
  env.bridge->finishRound(std::move(pub->publication));
  env.build->close();
}

DEBUG_ONLY_TEST_F(
    BmHashBuildTest,
    DropDuplicatesReserveFailureAbandonsGracefully) {
  auto type = ROW({"k", "v"}, {BIGINT(), BIGINT()});
  auto node = makeJoinNode(core::JoinType::kLeftSemiFilter, type, type, {"k"});
  auto env = makeEnv(
      node,
      {{core::QueryConfig::kSpillEnabled, "true"},
       {core::QueryConfig::kJoinSpillEnabled, "true"}});

  constexpr vector_size_t kRows = 128;
  std::vector<int64_t> keys(kRows);
  for (vector_size_t i = 0; i < kRows; ++i) {
    keys[i] = i % 32;
  }
  auto batch = makeRowVector(
      {makeFlatVector<int64_t>(keys), makeFlatVector<int64_t>(keys)});

  {
    SCOPED_TESTVALUE_SET(
        "bytedance::bolt::exec::bm::BmKeyDedup::reserveFor",
        std::function<void(bool*)>([](bool* forceFail) { *forceFail = true; }));
    env.build->addInput(batch);
  }
  env.build->noMoreInput();

  auto pub = env.bridge->acquirePublication(nullptr);
  ASSERT_TRUE(pub.has_value() && pub->publication->hasHashTable());
  EXPECT_EQ(32, pub->publication->table->numDistinct());
  EXPECT_EQ(
      1,
      env.build->stats()
          .rlock()
          ->runtimeStats.at("bmDedupAbandonedByMemory")
          .sum);
  env.bridge->finishRound(std::move(pub->publication));
  env.build->close();
}

TEST_F(
    BmHashBuildTest,
    SmallBuildScalesOutputHeadroomProportionallyToBuildBytes) {
  auto type = ROW({"k", "v"}, {BIGINT(), BIGINT()});
  auto node = makeJoinNode(core::JoinType::kLeftSemiFilter, type, type, {"k"});
  const std::unordered_map<std::string, std::string> cfg{
      {core::QueryConfig::kSpillEnabled, "true"},
      {core::QueryConfig::kJoinSpillEnabled, "true"},
      {core::QueryConfig::kPreferredOutputBatchBytes,
       std::to_string(10ULL << 20)},
      {core::QueryConfig::kOutputBatchMemoryReservationMultiple, "8"}};

  // Single-batch small build fits resident under 32 MiB cap (< 80 MiB cap).
  {
    auto env = makeEnv(node, cfg, /*withSpillDir=*/true, 32ULL << 20);
    std::vector<int64_t> keys(128);
    std::iota(keys.begin(), keys.end(), 1);
    env.build->addInput(makeRowVector(
        {makeFlatVector<int64_t>(keys), makeFlatVector<int64_t>(keys)}));
    env.build->noMoreInput();
    EXPECT_EQ(0, env.build->initialPlan().partitionBits.numBits());
    EXPECT_EQ(BmHashBuild::Phase::kWaitForProbe, env.build->phase());
    EXPECT_EQ(0, env.build->stats().rlock()->spilledRows);
    auto pub = env.bridge->acquirePublication(nullptr);
    ASSERT_TRUE(pub.has_value() && pub->publication->hasHashTable());
    EXPECT_EQ(128, pub->publication->table->numDistinct());
    env.bridge->finishRound(std::move(pub->publication));
    env.build->close();
  }

  // Multi-batch small build also stays resident with zero spill under 48 MiB
  // (enough for 8 x 4 MiB row blocks + 8 MiB quantum, still well below the
  // 80 MiB fixed headroom cap).
  {
    auto env = makeEnv(node, cfg, /*withSpillDir=*/true, 48ULL << 20);
    std::vector<int64_t> keys0(128);
    std::vector<int64_t> keys1(128);
    std::iota(keys0.begin(), keys0.end(), 1);
    std::iota(keys1.begin(), keys1.end(), 129);
    env.build->addInput(makeRowVector(
        {makeFlatVector<int64_t>(keys0), makeFlatVector<int64_t>(keys0)}));
    env.build->addInput(makeRowVector(
        {makeFlatVector<int64_t>(keys1), makeFlatVector<int64_t>(keys1)}));
    env.build->noMoreInput();
    EXPECT_EQ(BmHashBuild::Phase::kWaitForProbe, env.build->phase());
    EXPECT_EQ(0, env.build->stats().rlock()->spilledRows);
    auto pub = env.bridge->acquirePublication(nullptr);
    ASSERT_TRUE(pub.has_value() && pub->publication->hasHashTable());
    EXPECT_EQ(256, pub->publication->table->numDistinct());
    env.bridge->finishRound(std::move(pub->publication));
    env.build->close();
  }
}

DEBUG_ONLY_TEST_F(
    BmHashBuildTest,
    SamplingBatch2DedupReserveReclaimResetsDecodedCache) {
  auto type = ROW({"k", "v"}, {VARCHAR(), BIGINT()});
  auto node = makeJoinNode(core::JoinType::kLeftSemiFilter, type, type, {"k"});
  auto env = makeEnv(
      node,
      {{core::QueryConfig::kSpillEnabled, "true"},
       {core::QueryConfig::kJoinSpillEnabled, "true"},
       {core::QueryConfig::kSpillNumPartitionBits, "2"}},
      /*withSpillDir=*/true);

  auto makeStringBatch =
      [&](const std::string& prefix, int32_t count, int64_t valBase) {
        std::vector<std::string> keys;
        std::vector<int64_t> vals;
        keys.reserve(count);
        vals.reserve(count);
        for (int32_t i = 0; i < count; ++i) {
          keys.push_back(prefix + std::to_string(i));
          vals.push_back(valBase + i);
        }
        return makeRowVector(
            {makeFlatVector<std::string>(keys), makeFlatVector<int64_t>(vals)});
      };

  constexpr int32_t kBatch0Rows = 16;
  constexpr int32_t kBatch1Rows = 256;
  auto batch0 =
      makeStringBatch("batch0_long_key_000000000000_", kBatch0Rows, 0);
  auto batch1 =
      makeStringBatch("batch1_long_key_000000000000_", kBatch1Rows, 1000);

  // Batch 0 stays in kSampling and populates dedup_.
  env.build->addInput(batch0);
  ASSERT_EQ(BmHashBuild::Phase::kSampling, env.build->phase());

  // On Batch 1, trigger reclaim() during dedup_->reserveFor(). That drops
  // dedup_, flushes Batch 0 via a stack-local batch (rebinding keyHashers_),
  // and transitions phase_ to kWriting before addInput() continues.
  bool fired = false;
  {
    SCOPED_TESTVALUE_SET(
        "bytedance::bolt::exec::bm::BmKeyDedup::reserveFor",
        std::function<void(bool*)>([&](bool* forceFail) {
          if (fired) {
            return;
          }
          fired = true;
          // Mirror pool_->maybeReserve(): return immediately after reclaim()
          // destroys `dedup_` instead of continuing to access `this`.
          *forceFail = true;
          memory::MemoryReclaimer::Stats reclaimStats;
          env.build->reclaim(/*targetBytes=*/0, reclaimStats);
        }));
    env.build->addInput(batch1);
  }
  ASSERT_TRUE(fired);
  EXPECT_EQ(BmHashBuild::Phase::kWriting, env.build->phase());
  EXPECT_EQ(
      1,
      env.build->stats()
          .rlock()
          ->runtimeStats.at("bmDedupDroppedByReclaim")
          .sum);

  env.build->noMoreInput();

  const std::vector<std::string> probeKeys{
      "batch0_long_key_000000000000_0",
      "batch0_long_key_000000000000_15",
      "batch1_long_key_000000000000_0",
      "batch1_long_key_000000000000_255",
  };
  std::vector<bool> found(probeKeys.size(), false);
  auto probeInput = makeRowVector({makeFlatVector<std::string>(probeKeys)});

  uint64_t restoredDistinct = 0;
  int32_t steps = 0;
  while (!env.build->isFinished()) {
    ASSERT_LT(++steps, 64);
    ContinueFuture pubFuture = ContinueFuture::makeEmpty();
    auto pub = env.bridge->acquirePublication(&pubFuture);
    if (pub.has_value()) {
      if (pub->finished) {
        break;
      }
      if (pub->publication->hasHashTable()) {
        auto& table = pub->publication->table;
        restoredDistinct += table->numDistinct();
        SelectivityVector probeRows(probeInput->size());
        HashLookup lookup(table->hashers(), false);
        table->prepareForJoinProbe(lookup, probeInput, probeRows, true);
        if (!lookup.rows.empty()) {
          table->joinProbe(lookup);
          for (auto row : lookup.rows) {
            if (lookup.hits[row] != nullptr) {
              found[row] = true;
            }
          }
        }
      }
      env.bridge->finishRound(std::move(pub->publication));
      continue;
    }
    ContinueFuture future = ContinueFuture::makeEmpty();
    auto reason = env.build->isBlocked(&future);
    EXPECT_TRUE(
        reason == BlockingReason::kNotBlocked ||
        reason == BlockingReason::kWaitForJoinProbe);
  }

  EXPECT_EQ(static_cast<uint64_t>(kBatch0Rows + kBatch1Rows), restoredDistinct);
  for (size_t i = 0; i < probeKeys.size(); ++i) {
    EXPECT_TRUE(found[i]) << "Missing key: " << probeKeys[i];
  }
  env.build->close();
}

} // namespace
} // namespace bytedance::bolt::exec::bm
