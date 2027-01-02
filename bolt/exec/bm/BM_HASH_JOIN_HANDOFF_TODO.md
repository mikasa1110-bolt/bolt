# BM Hash Join Handoff Checklist

> **Temporary handoff file.** Drop this commit (`git reset --hard HEAD~1`)
> before opening the upstream BM Hash Join pull request.

## 1. PR Stack & Status (2027-01-02)

Base OSS commit for this branch: `086671c902` (`bytedance/bolt` `main`).
All 15 code commits below are strictly OSS-only and pass `clang-format` 14.0.6.

| PR | Branch | State | HEAD | Notes |
|---|---|---|---|---|
| #1271 | `perf/bm-row-container` | Open | `3185180f94` | 3 commits synced (`b690ab88cb`, `bb78e5db7b`, `3185180f94`); waiting for CI & review |
| #1274 | `refactor/hashtable-simd-decouple` | Open | `2ed0c6076b` | 1 commit synced (message + body updated); waiting for CI & review |
| #1273 | `perf/bm-heap-boundary-seal` | Closed | `1f57d050f8` | Superseded by fixed 4 MiB row / 2 MiB heap blocks |
| #1272 | `feat/bm-join-prep-oss` | Open (Draft) | `4e2b8d9d53` | 2 commits (`d6bf9c781d`, `4e2b8d9d53`); preserves upstream #1258 in `HashProbe.cpp` |
| — | `feat/bm-join-v2` (this branch) | Fork backup | tip − 1 | 15 clean code commits (6 prerequisite + 9 BM Hash Join) + this checklist commit |

### Remaining TODO for PR #1272 before marking Ready

- [ ] Add standalone `PlanNode::canSpill()` unit test in `bolt/exec/tests/HashJoinTest.cpp`.
- [ ] Rebase onto `main` after PR #1274 merges (or onto PR #1274).
- [ ] Mark PR #1272 Ready for review.

## 2. Core 9 BM Hash Join Commits

1. `feat(bm): add JoinRowTypes and BmJoinRowAccess` — shared join row metadata, range iterator cursors, `LegacyJoinRowAccess` test helper, and alignment-safe `BmJoinRowAccess`.
2. `feat(bm): add BmHashTable with decoupled hash mode and SIMD probing` — `BmRowSpan`-backed hash table with 16-bit tag SIMD buckets, F14 7/8 tight-memory fallback, `protectedHeadroomBytes`, and batched prefetch.
3. `feat(bm): add BmJoinStore with single-session reader and largest-first reclaimer` — single-session `BmJoinStoreReader`, `loadRowSpans()` / `loadMutableRowSpans()`, deterministic worst-case partition reservation, `commitChildren(parent, droppedRows = 0)`, and largest-first reclaimer.
4. `feat(bm): add lightweight serial BmHashJoinBridge` — single-driver serial bridge state machine.
5. `feat(bm): add BmRestoreBuild with reversed admission and universal range-split fallback` — `detail/BmKeyDedup.{h,cpp}` for repartition dedup, `skewMedianRatioThreshold = 4` against sibling lower median, and unified `computeBisectLeftRowCount()` bisection.
6. `feat(bm): add BmHashBuild with fixed 4M/2M blocks and spill accounting` — fixed 4 MiB row / 2 MiB heap blocks, streaming write-time `BmKeyDedup` (with early abandon, reservation-failure fallback, and reclaim-time drop), and restore-phase `outputReservationMultiple = min(1, ...)` bounded by `logicalBytes / 2`.
7. `feat(bm): add single-driver BmHashProbe over HashProbeBase` — serial probe state machine, descriptor-id spill routing, and dynamic filter guards.
8. `feat(bm): wire bm_hash_join_enabled in LocalPlanner` — query config gating, single-driver pipeline convergence, E2E and differential fuzz tests (including `HighDuplicationSemiAndAntiParity`).
9. `bench(bm): add BM hash join benchmark` — serial BM vs legacy hash join benchmark.

## 3. Pre-PR Verification Checklist (Next Machine)

- [ ] Rebase onto upstream `main` after PR #1271, #1272, and #1274 merge (leaving only the 9 BM Hash Join commits) and drop this checklist commit (`git reset --hard HEAD~1`).
- [ ] Build and test both Presto and Spark compatibility modes (`kSparkCompatible`).
- [ ] Run ASAN build with `ASAN_OPTIONS=detect_odr_violation=2` on `bolt_exec_bm_test`, `bolt_bm_bulkread_admission_test`, and `bolt_exec_hash_join_test`.
- [ ] Confirm each of the 9 atomic commits compiles cleanly on its own.
- [ ] Optionally expand commit bodies for Commit 4 (`BmHashJoinBridge`) and Commit 5 (`BmRestoreBuild`) before opening the PR.
- [ ] Run `pre-commit run --files <changed_paths>` (`clang-format` 14.0.6, `gersemi`, `license-header-check`, `gitleaks`, `codespell`).

## 4. Deferred Follow-Ups (Out of Scope for Initial PR)

- [ ] Filtered SEMI/ANTI single-key skew range-split fallback (`HashProbeBase` cross-range match-flag semantics).
- [ ] Optional alignment of `BmJoinStore` `spilledFiles` metric with physical file count vs spill writes (currently aligned with `BmStreamingWindowBuild`).
