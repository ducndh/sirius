---
name: vecjoin-disk-run
description: "Run Sirius's GPU vector join (sirius_knn_join, approximate top-k L2 self-join or two-table) on a corpus larger than GPU and host memory, with the engine's disk tier: preflight the machine, build for its GPU, check the table, make centroids, size the config, run a ladder from a 5M-row sample to full size under named presets, check answers row by row, and send back a fixed results table. Use when asked to run, reproduce, size, or debug the disk-tier vector join on a new machine."
---

# Disk-tier vector join: run and measure

## 1. What this is and what success looks like

`sirius_knn_join(... probe_source => 'scan', build_source => 'scan', search_mode => 'approx', clustering => 'cs')`
joins every row of a table to its k nearest rows (L2) within the `n_probes` clusters nearest it. The corpus streams
through the engine's tiers (GPU, host pool, NVMe disk tier), so it can be far larger than memory. With no switch
set, the join runs the general mode: it stores the corpus on the tier in half precision with each row's rounding
error and settles the few pairs half precision cannot order by reading their FP32 rows back from the table: same
neighbours, about half the tier. That is the supported configuration; joins it does not cover (threshold, cosine,
inner product, one probe) keep the FP32 tier on their own. The `fp32-tier` preset is the reference for answers
(`default` is its old name); the other presets (`general+routes`, `general+routes+paironce`, `general+prefix`,
`general+reader`) are measurements of optional pieces, kept so their trade-off can be checked on a new machine, not
configurations to run in production.
Everything you need is in this branch: `docs/vector_join_disk_tier.md` (switches, measured numbers, known issues)
and `scripts/` beside this file. Read the doc's Presets and Measured results sections once before you start.

A run succeeds when (a) pairs = rows x k exactly, and (b) on a sample, every probe row whose neighbour ids differ
from the `fp32-tier` preset's is a tie at the k-th distance (0 rows "not tied"), or a centroid tie (section 7). Wall time is what you measure, not
what decides success. Measured on two machines: a GH200 (aarch64, sm_90a, NVMe tier) with 113.5M x 1,024-d rows
(465 GB), and an A100 40 GB (x86, sm_80) with one SATA SSD for both table and tier, 32.2M rows (132 GB). Never on
Blackwell.

### Statement forms that do not work at this size yet

Run the statement `scripts/run_join.sh` writes. Do not write your own launcher with a different form: the forms
below go through the same `sirius_knn_join` but were never run on a corpus larger than memory.

- **K-means fitted inside the join** (`SET vector_join_clusters = N`, or `n_clusters => N` without `clustering =>`).
  The statement fits its centroids on a sample when it starts, then builds the clustered corpus through the
  disk tier when it fits neither GPU nor host memory. Measured at 32.2M x 1024 on the A100 machine with 2,304
  clusters (top-k: 3,049 s including a 103 s fit, recall@10 0.986); never run at 249M x 768 on a GB300. Passing
  centroids fitted first (`prepare_data.sh centroids`, section 3) is still what `run_join.sh` does.
- **Threshold joins** (`EPS=...` in `run_join.sh`): correct on small tables, measured only up to 5.4M rows through
  the disk tier (280 s for 290M pairs on the A100 machine), and once at 32.2M x 1024 (8,697 s for 915M pairs,
  centroids fitted in the statement, every block read almost the whole corpus). Run the 5M-row step of the ladder first and watch the
  first full-size block before leaving it alone. Earlier commits of this work ranked an approximate threshold join
  by a formula that loses precision when rows are far from the origin compared with their distance to each other,
  so pairs could be missed or added; this branch ranks from the differences and returns the exact pairs.
- **`count(*)` over the join** works and no longer logs a column count mismatch.

Use the tip of this branch, not an earlier commit of it.

## 2. Preflight

```bash
cd <repo> && S=$PWD/.agents/skills/vecjoin-disk-run/scripts
DB=/path/to/your.duckdb TIER_DIR=/path/on/tier/drive/vj_tier $S/preflight.sh | tee preflight.txt
```
Why: the GPU decides the build, RAM and the cgroup decide the host pool, and the drives decide whether timings mean
anything. Record from it: GPU model and compute capability, driver (CUDA 13 needs 580+), RAM and memory limit, NUMA
nodes, the source drive and the tier drive (model, free space, filesystem), whether they are the same disk (if so,
say so in every result: reads of both mix), and whether O_DIRECT works on the tier (else cuCascade falls back to buffered I/O). Use XFS
for the tier if you can choose (ext4 serialized DuckDB's parallel writes for us). On a machine with one drive (one
SATA SSD with an ext4 root, say) put both on it and say so in every result. Preflight warns if the driver is older than
580 (the CUDA 13 environment needs it; on Ubuntu with NVIDIA's CUDA repo: `sudo apt-get install cuda-drivers-580`,
remove any leftover packages of the old driver it conflicts with, reboot) and prints pixi's install command if pixi is
missing.

Build for the current GPU only (a `-real` build for one architecture does not run on another):
```bash
git submodule sync && git submodule update --init --depth 1 duckdb cucascade substrait sirius-duckdb/duckdb sirius-duckdb/extension-ci-tools
./third_party_patches/apply.sh          # cuCascade patch (waiter wake-up); git status then shows cucascade modified
pixi install                            # pixi >= 0.78; on aarch64 pixi picks the linux-aarch64 environment itself
ulimit -n $(ulimit -Hn); pixi run sccache --stop-server 2>/dev/null
ARCH=100-real    # compute capability 10.0 (B200/GB200); 10.3 (B300/GB300): 103-real; 100f-real covers both
CMAKE_BUILD_PARALLEL_LEVEL=64 pixi run bash -c "export CUDAARCHS=$ARCH; make release && make sirius-duckdb" > build.log 2>&1
grep -E "CMake Error|error:" build.log | head; grep CMAKE_CUDA_ARCHITECTURES: build/release/CMakeCache.txt
```
Set `CUDAARCHS` inside `pixi run` (its activation sets all architectures otherwise). Trust the log, not the exit
status. If sccache fails with `os error 24`, lower the job count. Blackwell has never been built here: expect to
fix compile errors and report each fix as a patch. Most likely places: `src/cuda/vss/bound_gemm.cu` and
`bound_gemm_cutlass.cu` (CUTLASS 4.2.1 Sm80 tensor-op kernels, `__CUDA_ARCH__` guards), `gemm_topk.cu`,
`brute_force_search.cu`, `pca_rotation.cu` (FP64 cuBLAS), `device_rates.cu`; then the RAPIDS libraries in the
pixi environment (a missing kernel image shows as `cudaErrorNoKernelImageForDevice` at the first query).
Keep fixes minimal; do not change kernels' arithmetic.

Unit gate (needs the GPU to itself):
```bash
ulimit -n $(ulimit -Hn); NVIDIA_TF32_OVERRIDE=0 pixi run build/release/test/cpp/sirius_unittest "[vss],[vector_join]" > gate.log 2>&1; tail -3 gate.log
```
Acceptable: 400 cases: 397 passed, 2 skipped, 1 failed as expected (`[!shouldfail]`), as on our RTX A5000 at this commit (49 minutes there). Four planner-path cases can
fail on a GPU whose measured rates differ from the reference (see the doc's Known issues); rerun those with
`SIRIUS_VSS_DEVICE_RATES=reference`. On an A100 40 GB (387 cases, the commit before the general default): 383 passed, 2 failed (`exact_per_row.cpp:781`, which passes with
the reference rates, and the near-tie case at `kmeans.cpp:3347`, which fails in some runs and passes in others). Any other failure: stop and report it with the case name and assertion.

## 3. Data

Check the table first: `$S/prepare_data.sh check $DB <table>` (CPU only, queries only). Why each item matters:
- `id` (unique) and `vec FLOAT[d]`, d a multiple of 16. `left_id`/`right_id` in the answer are these ids.
- `stored_rows` = `visible_rows`: the GPU scan returns deleted rows (a probe with 2,926 deleted rows answered for
  them too). If they differ, or the table was updated since its last checkpoint, write a NEW table
  (`CREATE TABLE t2 AS SELECT id, vec FROM t; CHECKPOINT;`) and use that. Never alter the user's table.
- Vector compression `Uncompressed` or `ALPRD`: needed for reading FP32 rows back from the table (the default); with another
  compression the FP32 rows are parked on the tier instead (bigger tier peak). Rewrite with
  `SET force_compression='uncompressed'` into a new table if needed (that doubles the table's disk use).
- `rows_beyond_half` (|x| > 65504) should be 0; otherwise those blocks search in FP32 (slower, still right).
- Probe tables must be DuckDB tables (a Parquet probe fails), and no `WHERE` on the join's output (it does not run).

Centroids: `CONFIG=<yaml from section 4> $S/prepare_data.sh centroids $DB <table>` fits k-means on the GPU over a
1% sample (`hash(id) % 100 = 0`) and writes `<table>_cents`. Cluster count defaults to rows / 13,900 rounded to
a multiple of 256 (8,192 at 113.5M rows, 2,304 at 32.2M): we ran ~13.9k rows a cluster (8,192 clusters over 113.5M rows, 2,304 over 32.2M); other ratios have not run at scale. Use the
same centroids at every scale so runs are comparable. The SQL it runs is in the script (the doc's "Loading a
corpus and a clustering" section has the same).

Samples for checks: `MOD=1000 KEEP=<n> $S/prepare_data.sh sample $DB <table>` makes `<table>_s1000_<n>` with
`hash(id) % 1000 < n` (CPU only). Pick n for ~5M rows (smoke and row-by-row checks) and `MOD=4 KEEP=1` for the
quarter. No real data at hand: `pixi run python $S/gen_synthetic.py <dir> 2000000` makes generic FP32 rows.

## 4. Size the config

```bash
TIER_DIR=/tier/vj_tier TIER_GB=<cap> HOST_POOL_GB=<pool> $S/make_config.sh run.yaml
```
Rules from our runs (465 GB FP32 corpus; scale by your FP32 corpus bytes = rows x d x 4):
- Tier peak: no switch (general mode) ~0.53x the FP32 corpus bytes; `fp32-tier` ~1.02x. Set `TIER_GB` 15-20% above the peak of
  the preset you run, below the drive's free space. `make_config.sh` marks the directory; `run_join.sh` empties
  only a marked directory, before and after each run.
- GPU: by default the limit is 0.85 x (free - 2 GiB), free being nvidia-smi's total less what is in use when
  `make_config.sh` runs (`GPU_BYTES` or `GPU_FRACTION` override it). The device holds more than the limit: the pool
  grows to 1.138x it in the build and keeps that (A100 and B300), and the context sits outside it (0.6 GiB on an A100;
  22 GiB on a B300, from the first chunk on). If the smoke's `[vecjoin-mem]` lines show more than ~1 GiB between
  `device used` and pool `held`, add it to `GPU_RESERVE_MIB`. Each block reads the corpus once, so a larger limit means
  fewer passes, until the host pool caps the block (0.6 x `HOST_POOL_GB` of FP32 probe rows a block). A100 40 GB,
  32.2M x 1,024-d: the default (33,075 MiB) peaked at 38,211 MiB on the device. GH200 runs used 0.563 of 96 GB.
- Host: pool 80 GB inside a 166 GB process limit worked at 113.5M rows. Outside the pool: DuckDB's
  `DUCK_MEM` (30 GB); the contender log (17 B a pair, ~3 x k x block rows before it prunes, ~6 GB a block for
  us) once per block running and once more for a kept spare (`SIRIUS_VSS_HALF_LOG_SPARES`, default 1); the crowded
  settle's index vectors (up to about the log's size again, while it runs); pinned settle staging (256 MiB per
  block running at 1,024-d); the table layout cache (~6 B a row, at most 16 GiB); pair-once state if on (228 B a
  row, must stay under 0.25 x the process limit or pair-once is refused). Each join ends with a
  `[vecjoin-host]` line giving each of these as it reached. Run under a cgroup limit (`MEM_MAX=` in run_join.sh) so an overrun is an OOM
  kill of the run, not of the machine. On Grace machines bind host memory to the CPU's node (`NUMA_NODE=0`).
  If RAM is larger than the table, set `DROP_CACHES=1` (run_join drops the page cache before the run): the tier
  reads with O_DIRECT but the table does not, so a cached table hides the source drive.
- The host pool is configured without huge pages (`HOST_HUGE_PAGES=false`, `memory.host.huge_pages`). The pool
  grows while the build runs; with huge pages and a page cache full of the table the kernel compacts memory for
  every piece and the build's GPU-to-host moves fall under 1 GB/s until the pool is full (a 300 GB pool on a
  480 GB GH200: 661-693 s builds against 407-424 s without huge pages). Set it to `true` only on a machine where
  that was measured to be faster.
- `DOWNGRADE_THREADS=1` and `DIRECT_IO=1` are what ran; `SORT_PART_BYTES=4e9`, `CONCAT_BYTES=2.5e8` likewise at a 54 GB
  GPU limit. The build merges each cluster range on the device at about 4x the range's bytes, so `make_config.sh`
  lowers `SORT_PART_BYTES` to (GPU limit - 0.5 GiB) / 4.4 (3.3e9 at 14.2 GiB); a range that does not fit fails every
  engine retry (section 7).

Read the plan before trusting a long run: the `probe blocks: N of up to R rows ...; modeled peak X GiB a block`
line comes a few minutes into the join (after the build). N is the number of corpus passes; X must sit under the
GPU limit. With `SIRIUS_VSS_MEM_AUDIT=1` each block ends with `[vecjoin-mem] block B of R rows: modeled peak A MiB,
observed O MiB (r x)`: r near 1 is healthy; r below ~0.9 on several blocks means the model is short on this GPU,
so expect retries and lower the block size (`SIRIUS_VSS_PROBE_BLOCK_ROWS`). Watch the process RSS against the
cgroup limit in `<tag>.rss.log` and the tier in `<tag>.tier.log`.

## 5. The run ladder

Common settings (one shell): `export SIRIUS_DIR=$PWD DB=... CONFIG=$PWD/run.yaml TIER_DIR=... CENTS=<table>_cents
OUT_DIR=$PWD/vj_runs MEM_MAX=<process limit>`. Each run: `TABLE=<t> PRESET=<p> TAG=<tag> [ANSWER=...] $S/run_join.sh`.
It waits for a lock so only one GPU job runs, records everything in `$OUT_DIR/<tag>.*`, and prints the summary.

| Step | Command (beyond the common settings) | Healthy signs | Record |
|---|---|---|---|
| i. Smoke, ~5M rows | `TABLE=<t>_s1000_<n> TAG=smoke` (no preset) | answer line, pairs = rows x k, `[vecjoin-tier] half precision with rounding errors, FP32 rows read from the table` line, no `Error:` | summary, wall |
| ii. Row by row, same sample | `PRESET=fp32-tier ANSWER=all TAG=s_def`; `PRESET=fp32-tier K=11 ANSWER=all TAG=s_def11`; no preset with `ANSWER=all TAG=s_gen`; then each other preset with `ANSWER=all TAG=s_<p>` | check_neighbours: `differing_not_tied_by_k_plus_1 = 0`, `test_kth_farther_than_ref = 0` | the check output per run |
| iii. Quarter | `TABLE=<t>_s4_1`: `fp32-tier` and no preset, `ANSWER=sample` | same pairs; tier peaks ~1.02x / ~0.53x of the quarter's FP32 bytes | full table row each; check no preset vs fp32-tier |
| iv. Full, no preset | `TABLE=<t> TAG=f_gen` (then again with `ANSWER=sample` if the answer file fits) | `probe blocks` line within the build's expected time; blocks finishing at a steady pace | everything; repeat once |
| v. Full, `fp32-tier` | only if the tier holds ~1.02x the FP32 corpus bytes + 15%; else skip and say so | | as iv |
| vi. Matrix | at quarter, then full where it helps: each of `general+routes`, `general+routes+paironce`, `general+prefix`, `general+reader` against no preset, same build, back to back | | table rows + stage table |

Row-by-row check: `K=10 REF_NEXT=$OUT_DIR/s_def11_all.parquet DB=$DB TABLE=<sample table> $S/check_neighbours.sh
$OUT_DIR/s_def_all.parquet $OUT_DIR/s_<p>_all.parquet`. It prints rows differing, rows not explained by a tie
(k+1 rule: the reference's k-th and (k+1)-th distances are equal), and with `DB`/`TABLE` the FP32 distances
recomputed for the differing rows (`test_kth_farther_than_ref` must be 0). At quarter and full size compare the
1% samples (`<tag>_sample.parquet`) the same way, without `REF_NEXT` (`TIE_REL` rule: approximate, as `general`
reports distances to half rows) and with `DB`/`TABLE` (exact, but it reads the table's vectors once).

What each matrix pair answers (`general` below = no preset; the runs quoted set `PRESET=general`, which is the
same for these joins). "GH200" = 113.5M rows on NVMe (`general` 1,811 s, stage "wait for corpus chunk" 15 s);
"A100/SATA" = 32.2M rows, table and tier on one SATA SSD (~500 MB/s, 40k 8 KiB IOPS), GPU limit 14.2 GiB, 12 blocks
(`general` 2,948-3,016 s over 5 runs, mean 2,971 s, of which 1,265-1,291 s waiting for corpus chunks):
- `general+routes`: does carrying each row's routing (half-row probe blocks, no FP32 probe pass) beat its extra
  build work and settle reads? GH200: +3% at quarter. A100/SATA: +4.8% (3,133 and 3,096 s): against the mean of
  the `general` runs, probe load -144 s, first bound -39 s, re-score+merge -50 s, but chunk wait +233 s (the routing
  rides on the tier: tier read +59 GB, peak 74 vs 70.5 GB) and settle +88 s (25.7k FP32 rows/s instead of ~38k).
- `general+routes+paironce`: does reading the corpus about half as often beat the reverse filter pass? GH200:
  +118 s at full size (1,929 vs 1,811 s; chunk wait was 15 s, nothing to save). A100/SATA: -11.8% (2,622 s): chunk
  wait -502 s, probe load -171 s, first bound -79 s, filter -77 s, re-score+merge -54 s against reverse stages
  +366 s and settle +91 s (18 probe blocks instead of 12: its device model adds pair-once state and a larger step).
  It pays only where corpus reads dominate the join span. Check the log for `SIRIUS_VSS_PAIR_ONCE=1 not taken`
  (host share too small: 228 B a row).
- `general+prefix`: does screening on 384 principal coordinates pay on your GPU? GH200: +6% at quarter. A100/SATA:
  +13.2% (3,363 s): its device memory made 15 probe blocks instead of 12, so 3 more corpus passes (chunk wait +298 s),
  and the filter took +52 s. On any GPU with reduced FP64, any neighbour difference that is not a tie is a surprise
  (the bound relies on FP64).
- `general+reader`: does reading three probe splits at once help on your drives? GH200: self-join +18% at quarter,
  two-table -1%. A100/SATA: +0.6% (3,014 and 2,966 s), within the spread of `general`.
- `general` with `SHAPE=two` (one table as two sides): GH200 2,015 s (+11%); A100/SATA 2,932 s (-1.3%).
A true two-table join (`PROBE_TABLE=<a 10% sample table>`) has never run at scale.

## 6. What to send back

`python3 $S/summarize.py $OUT_DIR/*.out > results.md` gives one block per run and the fixed table: machine (GPU),
rows, preset, shape, whole run s, build s (statement minus join span), join span s, tier written/read/peak GB,
data drive read GB, rows left open, FP32 rows read and rows/s, OOM throws, block cuts, block memory
modeled/observed, RSS peak, pairs, distance sum, blocks; then a per-stage table (probe load, routing, first bound,
FP16 filter, chunk wait, re-score, merge, reverse stages, settle). Add the neighbour-check result per preset by hand.
Attach: `preflight.txt`, `gate.log` tail, `results.md`, every `<tag>.meta` and `<tag>.summary.txt`, the `.out`
files compressed (they hold the `probe blocks`, `half intervals`, `table rows so far`, `[vecjoin-account]` and
`[vecjoin-mem]` lines), the check outputs, and compile fixes as `git diff > blackwell_fixes.patch`. State the
commit (`git rev-parse --short HEAD`) once, and anything that did not run and why.

## 7. Troubleshooting (what went wrong for us)

- **A block runs out of device memory.** `[vecjoin-phase] probe block B of R rows cut ...` means the engine halved
  it and continues (fine, report the count). `... fails the query ... asks for a smaller SIRIUS_VSS_PROBE_BLOCK_ROWS`
  means rerun with `EXTRA_ENV="SIRIUS_VSS_PROBE_BLOCK_ROWS=<about 0.7 x R>"`.
- **`OOM at operator MERGE_SORT` in the engine log during the build**: normal, retried (2-8 per run for us). Only a
  retry count near its limit (`reschedule (retry n/m)`) or a build that stops advancing is a problem.
- **The build never finishes: every MERGE_SORT task fails again and again.** Engine log, repeated for hours:
  `Pipeline 1: OOM at operator MERGE_SORT (id=3, index 0/1), requested 3841273856 bytes (3663.32 MB), global usage
  15265730396 bytes (14558.53 MB), peak allocated 11556475828 bytes (11021.11 MB), bytes to materialize input 3857485132
  bytes (3678.78 MB), reservation 15246832476 bytes (14540.51 MB), rescheduling task 1668` and `GPU Pipeline Executor:
  reschedule (retry 54/100) for task 1671 (original task 282), resuming from operator index 0: OOM at operator
  MERGE_SORT (index 0)`; the `.out` shows nothing after the `[vecjoin-tier]` line. Cause: a build range's merge holds
  about 4x the range's bytes on the device (above: 3 ranges' worth allocated, a 4th asked), and a range of
  `SORT_PART_BYTES` FP32 rows did not fit the GPU limit (`fp32-tier`, 32.2M rows, GPU limit 14.2 GiB, 4e9 ranges of
  3.6 GiB; the engine retries each task up to 100 times and re-reads the tier each time, 5 TB in 7 h).
  `make_config.sh` now lowers `SORT_PART_BYTES` to (GPU limit - 0.5 GiB) / 4.4; `run_join.sh` stops a run whose task is
  rescheduled `RETRY_STOP` (5) times (`watchdog=` in the meta). Rerun with the lowered config.
- **No progress**: `liveness=no progress for 20 min` in the meta (no output line, no task completing, only retries and
  the downgrade monitor in the engine log); after `STALL_STOP_MIN` (40) the run is stopped. Read the engine log's last
  non-`[downgrade]` lines before rerunning.
- **The same block fails again and again**: `run_join.sh` stops the run after 3 consecutive failures of one block
  (`watchdog=` in the meta). Do not rerun unchanged: lower the block rows or the GPU fraction first.
- **Slow settle** (`finish` stage, `half intervals ... FP32 corpus rows read in X s`): expect ~250k rows/s from one
  SSD. Much lower: check `table rows so far: ... (N a row)`; N well above 1.2 or many `clears` means the layout
  cache is too small (`SIRIUS_VSS_TABLE_LAYOUT_CACHE_MB`); a vector column not Uncompressed/ALPRD means FP32 rows
  went to the tier instead.
- **Tier full**: repeated failed conversions naming the disk tier, then the query fails. Raise `TIER_GB` (with
  free space behind it) or drop `PRESET=fp32-tier`.
- **Deleted rows, `WHERE` on the output, Parquet probe**: known engine limits (section 3); not your bug.
- **Distance sums differ in the third decimal between runs**: expected in the general mode (half-row distances, up to
  ~0.1 at 1.1G pairs). For a comparable sum set `EXTRA_ENV=SIRIUS_VSS_HALF_EXACT_DISTANCES=1`. Pairs must match.
- **Build time varies**: our merge step took 203-326 s between identical runs. Repeat a run before concluding a
  difference under ~10% of the build.
- **Source and tier on one drive**: timings mix both drives' reads; report it, compare only runs with the same layout.
- **A differing row that is not a tie** (`test_kth_farther_than_ref > 0`): rank that probe row's centroids
  (`array_distance` to every centroid). If its n_probes-th and next centroids are equally near, the presets
  routed it differently (routes presets rank at labelling); that is approximate search, not a wrong answer.
  Otherwise stop and report the row ids, both answers' pairs and the exact distances.
- **Engine startup errors**: `cudaErrorCallRequiresNewerDriver` = driver too old for CUDA 13; `os error 24` = raise
  `ulimit -n`; run the CLI through `duck.sh`, which picks the built CLI and extension.

## 8. Rules

- One GPU job at a time (builds may overlap; runs, gates and k-means may not). `run_join.sh` takes `LOCK_FILE`;
  use the same lock for anything else on the GPU (`flock /tmp/vecjoin_gpu.lock <command>`).
- Never kill by pattern (`pkill -f`, `killall`): find the PID (`pgrep -x duckdb`, check its command line) and kill
  that PID.
- Do not drop, alter or rewrite the user's tables; create new tables and say which.
- Record the commit and preset of every run (the meta file does); never mix builds in one comparison.
- Report honestly: a run that failed, was stopped, or was skipped goes in the table with the reason. Mark
  inferred numbers as inferred.
