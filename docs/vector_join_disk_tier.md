# Vector join over a corpus larger than memory

`sirius_knn_join` with `build_source => 'scan'` reads its corpus through the engine's own scan, and
the engine keeps each batch on whatever tier has room: device, host pool, or the disk tier on an
NVMe drive. Nothing is pinned whole, so the corpus can be larger than GPU and host memory together.
This page covers the approximate (clustered) top-k join at that size: build, config, data, the
statement, the switches, sizing, and what has and has not been tested.

## What the join does

1. **Build (one pass over the table).** With a clustering and no `cluster_column`, the corpus scan
   feeds a label operator that adds each row's nearest centroid as an INT32 column, and each
   labelled batch is cut into fixed cluster-id ranges. The ranges are parked on the tiers like any
   other batch. No pre-sorted copy of the table is needed.
2. **Probe blocks.** The probe rows are split into blocks sized to the device (the
   `probe blocks: N of up to R rows` line). For each block the corpus is streamed past it once, in
   cluster order, with chunk reads running ahead of the search. The search is a bounded FP16 filter
   plus an FP32 (or half, see below) re-score of the candidates, over the `n_probes` clusters
   nearest each probe row.
3. **Self-join.** When probe and corpus are the same table and column, one scan feeds both sides,
   so the table is materialized and spilled once.
4. **Two tables: the probe is read from its table.** When the probe side is a stored DuckDB table
   (`probe_source => 'scan'` over a table name, with a different table or column than the corpus,
   or `SIRIUS_VSS_SELF_JOIN_SHARE=0`), its scan does not read and park the probe. Each of its
   splits (a run of row groups) is handed to the join, which sizes its blocks from the splits' row
   counts, and each block task reads its splits from the table when it starts, through the scan's
   own decode, into the host pool. A block retried or cut reads its splits again and keeps its
   rows of them. A split the scan cannot hand over is parked as before: a pinned probe, rows the
   scan filters or masks (deleted or transaction-local rows), a probe that is a subquery or a
   relation. `SIRIUS_VSS_PROBE_DIRECT=0` parks every split. A block reads its splits one after
   another on its task, before it searches (about 2.2 GB/s from one NVMe drive on the GH200,
   measured); reading the next splits' bytes ahead into the scan's read cache did not change
   that (quarter scale, 2 and 4 ahead). A split's read holds about twice its decoded bytes on
   the device, in every block's model; a block that keeps its rows on the device holds them
   beside that. A block that runs out of device memory reading a split is retried as it is once
   and then fails the query: a cut block reads the same splits.
5. **General mode (the default).** For any FP32 data, top-k L2: the corpus goes to the tier in
   half precision with each row's rounding error, so the tier holds and reads about half the
   bytes. The search bounds each pair's FP32 distance from the half rows and their errors; the few
   pairs whose order the bound cannot settle stay open, and at block end the join reads those
   rows' FP32 vectors and decides them exactly. The FP32 vectors are read back from the stored
   DuckDB table by row position (no FP32 copy is parked); rows it cannot read that way are parked
   beside the corpus as side batches. The neighbour ids are those of the FP32 tier, up to ties at
   the k-th distance; a reported distance is to the half rows, within the two rows' rounding errors
   of the FP32 one, unless `SIRIUS_VSS_HALF_EXACT_DISTANCES=1` (see [vector_join.md](vector_join.md)). An L2 threshold join takes this mode at any probe count, one included: its pairs are those of the FP32 tier, a pair the half rows accept without reading the FP32 row is reported at its distance to the corpus row's half copy, and `SIRIUS_VSS_HALF_EXACT_DISTANCES=1` reports the FP32 distance of every pair when the query reads the distance. Whether the data is exact in half precision is detected,
   not chosen: when every corpus row equals its half copy, the blocks search the half rows without
   rounding intervals, contender log or settle. Joins the general mode does not cover keep the
   corpus in FP32 by themselves (see Defaults and fallbacks).

## Requirements

- An NVIDIA GPU and a driver for CUDA 13 (580 or newer). With the 560 driver the engine fails with
  `cudaErrorCallRequiresNewerDriver` (`cudaMemcpyBatchAsync`). Some machine images still ship 560; on Ubuntu
  with NVIDIA's CUDA apt repository `sudo apt-get install cuda-drivers-580` (remove leftover packages of the old
  driver if dpkg reports a file conflict) and reboot. The default pixi environment brings
  the CUDA 13.5 toolkit, libcudf 26.10 and libcuvs 26.10.
- x86_64 or aarch64; both have been built (A100 sm_80 and RTX A5000 sm_86 on x86, GH200 sm_90a on
  aarch64). Blackwell (sm_100, sm_103) has never been built or run.
- One or more NVMe drives for the disk tier, formatted XFS (ext4 serialized DuckDB's parallel
  writes when loading the database). We used one drive for the database and another for the tier.
  One SATA SSD with an ext4 root holding both also ran (see Measured results); the join then waits on reads.
- `pixi` (https://pixi.sh).

## Build

```bash
git clone -b vecjoin-disk-general-default https://github.com/ducndh/sirius.git sirius && cd sirius
git submodule sync && git submodule update --init --depth 1 duckdb cucascade substrait sirius-duckdb/duckdb sirius-duckdb/extension-ci-tools
./third_party_patches/apply.sh           # cuCascade patch, see below; safe to run again
pixi install

# The GPU decides the architecture: a -real build for one arch does not run on another.
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader
#   7.5 -> 75-real, 8.0 -> 80-real, 8.6 -> 86-real, 9.0 -> 90a-real
#   10.0 -> 100-real, 10.3 -> 103-real, or 100f-real for both (Blackwell: never built)
ARCH=80-real

# sccache opens many files: raise the descriptor limit and restart its server under it.
ulimit -n $(ulimit -Hn); pixi run sccache --stop-server 2>/dev/null
CMAKE_BUILD_PARALLEL_LEVEL=128 pixi run bash -c "export CUDAARCHS=$ARCH; make release && make sirius-duckdb" > build.log 2>&1
grep -E "CMake Error|error:" build.log | head; grep CMAKE_CUDA_ARCHITECTURES: build/release/CMakeCache.txt
```

- Set `CUDAARCHS` inside `pixi run`: the environment's activation sets it to all seven
  architectures, which builds far longer.
- Check the log rather than the exit status; a CMake error can still end with status 0.
- At 256 jobs sccache ran out of file handles (`os error 24`); the raised limit and 128 jobs worked.
- Outputs: the CLI `sirius-duckdb/build/release/duckdb`, the extension
  `sirius-duckdb/build/release/extension/sirius/sirius.duckdb_extension`, the unit tests
  `build/release/test/cpp/sirius_unittest`.

### cuCascade patch

The branch needs one change to the `cucascade` submodule that is not in upstream cuCascade yet: a
wake-up of reservation waiters when fixed-size host blocks return to the pool outside a
reservation, as when a host batch is spilled to disk. It is carried as
`third_party_patches/cucascade_host_release_wake.patch`; `third_party_patches/apply.sh` checks the
submodule is at the recorded commit and applies the patch once. Afterwards `git status` shows
`cucascade` as modified, which is expected. Run it again after any `git submodule update`, which
resets the submodule.

### Unit gate

```bash
ulimit -n $(ulimit -Hn)
NVIDIA_TF32_OVERRIDE=0 pixi run build/release/test/cpp/sirius_unittest "[vss],[vector_join]"
```

On an RTX A5000 at this branch's tip: 400 test cases: 397 passed, 2 skipped, 1 failed as expected
(a known issue tagged `[!shouldfail]`, see Known issues) (49 minutes). Compare
case counts, not assertion totals: one case's assertion count varies from run to run. On an A100 40 GB, the same cases fail as on the base
branch (see Known issues): 4 planner-path cases always, and a near-tie case in some runs.

## Config

`SIRIUS_CONFIG_FILE` points at a YAML file. The fields that matter for this join (values are the
ones used for the 465 GB runs on a GH200 96 GB / 480 GB host):

```yaml
sirius:
  topology:
    num_gpus: 1
  memory:
    gpu:
      usage_limit_fraction: 0.563     # or usage_limit_bytes: <bytes>
      reservation_limit_fraction: 1.0
    host:
      capacity_bytes: 80000000000     # host pool; must leave room for DuckDB and per-row state
      downgrade_trigger_fraction: 0.85
      downgrade_stop_fraction: 0.7
      initial_number_pools: 10
      pool_size: 512
      block_size: 1048576
    disk:
      disk_id: 0
      capacity_bytes: 700000000000    # below the drive's free space, see Sizing
      downgrade_root_dirs: /mnt/tier/disk_tier
      allow_gds: false                # spill through io_uring rather than cuFile
  executor:
    scan_manager:
      uring_n_reactors: 16
    pipeline:
      num_threads: 8
    task_creator:
      num_threads: 4
    downgrade:
      num_threads: 1
      monitor_period: 10ms
  operator_params:
    scan_task_batch_size: 100000000
    max_sort_partition_bytes: 4000000000  # build's cluster-range size; 0 = 2 GiB, at most 4 GiB; see below
    concat_batch_bytes: 250000000         # 250 MB with a half-precision tier, 500 MB without
    hash_partition_bytes: 100000000
    max_build_hash_table_bytes: 90000000
```

The build merges each cluster range on the device, holding the range's input while it writes the
merged table and then copying that out in `concat_batch_bytes` pieces: about 4x the range's bytes.
Ranges are `max_sort_partition_bytes` of FP32 rows (rows x (4d + 16) bytes), even in cluster ids, so
up to ~10% larger in rows. Keep 4.4 x `max_sort_partition_bytes` + 0.5 GiB under the GPU limit
(4e9 needs ~17.7 GiB; at a 14.2 GiB limit use 3.3e9); a half-precision tier stores half the bytes
a range. A range that cannot fit fails every one of the engine's retries (Known issues).

Run DuckDB with its own memory limit as well (`SET memory_limit='30GB'`); the host pool is separate
from DuckDB's buffer manager. Empty `downgrade_root_dirs` before each run: a killed run leaves its
spill files.

## Running the CLI

The binary needs the pixi environment's libraries:

```bash
ulimit -n $(ulimit -Hn)
pixi run env SIRIUS_CONFIG_FILE=$PWD/run.yaml SIRIUS_LOG_BACKEND=spdlog SIRIUS_LOG_LEVEL=info \
  SIRIUS_LOG_DIR=$PWD/logs SIRIUS_VECTOR_JOIN_PHASE_DEBUG=1 <switches> \
  sirius-duckdb/build/release/duckdb -unsigned \
  -cmd "LOAD 'sirius-duckdb/build/release/extension/sirius/sirius.duckdb_extension'" \
  -cmd "SET memory_limit='30GB'" /path/to/db.duckdb < run.sql
```

`SIRIUS_VECTOR_JOIN_PHASE_DEBUG=1` prints the block plan and per-phase times; it costs nothing
measurable and is the main progress signal. `<switches>` is normally empty: the defaults are the
supported configuration. With phase lines on, each join prints one `[vecjoin-tier]` line saying how
the corpus goes to the tiers (or why it stays FP32) and one `[vecjoin-host]` line at its end with
the host memory it held outside the pools; with a preset, also one `[vecjoin-preset]` line with the
switches the preset set and every `SIRIUS_VSS_` variable in effect. On a GH200 we ran under
`numactl --membind=0` so host memory comes from the CPU's NUMA node.

## Loading a corpus and a clustering

The vectors as `FLOAT[d]` in a DuckDB table, checkpointed (pins and scans read checkpointed rows):

```sql
SET force_compression='uncompressed'; SET preserve_insertion_order=false;
SET temp_directory='/nvme/duckdb_tmp'; SET threads=64;
CREATE TABLE base AS SELECT id::BIGINT AS id, vec::FLOAT[1024] AS vec FROM read_parquet('/data/pq/part-*.parquet');
CHECKPOINT;
SELECT count(*), count(DISTINCT id) FROM base;
```

Do not load while a build runs on the same machine: our first load beside a build was OOM-killed.
113.5M rows x 1,024-d (465 GB) loaded in 563 s with `memory_limit` 120 GB.

What the join expects of the table:

- An id column and a `FLOAT[d]` vector column, d a multiple of 16, ids unique. The answer's
  `left_id` and `right_id` are the ids.
- A stored table in a DuckDB file, checkpointed, with no deletes or updates since: the GPU scan
  returns deleted rows as well (see Known issues). `stored` below must equal `count(*)`; if it does
  not, write the rows into a new table.
- For the FP32 rows to be read back from the table the vector column must be stored `Uncompressed`
  or `ALPRD`; with any other compression the corpus keeps FP32 side batches on the tier (more tier
  bytes).
- Values within half precision's range (|x| <= 65504) for the general mode; a probe block holding
  a row outside it searches in FP32, which is slower, not wrong.

```sql
SELECT count(*) FROM base;
SELECT sum(count) AS stored FROM pragma_storage_info('base') WHERE column_name = 'id' AND segment_type <> 'VALIDITY';
SELECT compression, count(*) FROM pragma_storage_info('base') WHERE column_name = 'vec' AND segment_type = 'FLOAT' GROUP BY ALL;
SELECT max(list_aggregate(vec::FLOAT[], 'max')), min(list_aggregate(vec::FLOAT[], 'min')) FROM base TABLESAMPLE 1% (system);
```

Fit a clustering on a ~1% sample and keep the centroids as a table:

```sql
CREATE TABLE sample AS SELECT id, vec FROM base WHERE hash(id) % 100 = 0; CHECKPOINT;
SELECT * FROM pin_table(name => 'sample', tier => 'gpu', format => 'duckdb');
SELECT * FROM sirius_kmeans_fit('sample', 'vec', name => 'cvec', n_clusters => 8192);
CREATE TABLE cents AS SELECT cluster_id AS id, list(value ORDER BY dim_index)::FLOAT[1024] AS vec
  FROM sirius_kmeans_centroids('cvec') GROUP BY cluster_id ORDER BY cluster_id;
CHECKPOINT;
```

In each later session, recreate the clustering from the table without refitting (both statements
go in the same script as the join):

```sql
SELECT * FROM pin_table(name => 'cents', tier => 'gpu', format => 'duckdb');
SELECT * FROM sirius_kmeans_fit('cents', 'vec', name => 'cs', rows_are_centroids => true);
```

## The join

Self-join, 10 nearest neighbours per row, 32 clusters probed:

```sql
SELECT count(*) AS pairs, sum(CASE WHEN left_id = right_id THEN 1 ELSE 0 END) AS self_hits,
       round(sum(distance), 3) AS dist_sum
FROM sirius_knn_join('base', 'vec', 'base', 'vec', probe_source => 'scan', build_source => 'scan',
                     metric => 'l2', k => 10, search_mode => 'approx', clustering => 'cs', n_probes => 32);
```

Two tables: the first pair of arguments is the probe table and column, the second the corpus:
`sirius_knn_join('queries', 'vec', 'base', 'vec', ...)` with the same options. The same table on both
sides with `SIRIUS_VSS_SELF_JOIN_SHARE=0` runs the two-table shape. Omitting `cluster_column` is what
selects the one-pass build; a table already written in cluster order can pass
`cluster_column => 'cluster'` instead.

A probe row gets no pair for a slot no corpus row fills: fewer than k pairs where its probed clusters hold fewer than k rows with a distance (a row with a NaN component has none), and none for a NaN probe row; DuckDB on the CPU fills those slots with rows at a NaN distance. A pair whose FP32 squared distance overflows, which coordinates near 1.8e19 and above can cause, has no distance either and is not returned, where DuckDB returns it at an infinite distance. Under `LEFT JOIN LATERAL` a probe row with no pair still appears once, with NULL right columns. These rules are those of the joins Sirius runs; a statement that falls back to the CPU (an inner-product `LATERAL`, NULL vectors, a cosine row of zero norm) returns DuckDB's rows.

To keep the pairs, write them out (`COPY (SELECT ...) TO 'pairs.parquet'`) instead of aggregating.
A `WHERE` on the join's output does not run; to look at part of the answer, write it out and
filter the file.

## Presets

No preset is the supported configuration: the code's defaults run the general mode. `fp32-tier` is
the reference for answers. The other presets are measurements of optional pieces, kept so their
trade-off can be checked on a new machine.

`SIRIUS_VSS_PRESET=<name>` sets a named group of the switches below, each only if the environment
does not set it already (a switch set on its own wins). It is read once, when the extension loads;
an unknown name fails the load; an empty value counts as unset, for every switch. Each join
statement prints one `[vecjoin-preset]` line on stderr
(and in the engine log) with what the preset set and every `SIRIUS_VSS_` variable in effect.

| Preset | Switches it sets | What it is |
|---|---|---|
| `fp32-tier` | `TIER_HALF=0` | FP32 corpus on the tier. The reference for answers. `default` is an old name of it (accepted, with a deprecation line). |
| `general` | `TIER_HALF=2 HALF_FROM_TABLE=1 PROBE_ROOM_AHEAD=0` | What no preset runs, with the general mode forced (`TIER_HALF=2`): the same for every join the default takes it for; a join the beside form does not take keeps its FP32 rows inside the half-precision corpus batches instead of staying FP32. The configuration of the measured runs below. |
| `general+routes` | `general` + `SELF_JOIN_SHARE=1 HALF_ROUTES=1 PAIR_ONCE=0` | Self-join only: one shared scan; each row carries its routing (ranked from its FP32 row) and probe blocks hold half rows. |
| `general+routes+paironce` | `general` + `PAIR_ONCE=1` | Self-join only: pair-once (each pair compared once) over the general mode, with carried routing. |
| `general+prefix` | `general` + `HALF_PREFIX=auto` | The FP16 filter screens pairs on 3/8 of the width in principal-component coordinates first (384 at 1,024-d, rounded down to a multiple of 16; none under 16). |
| `general+reader` | `general` with `PROBE_LOAD_READS=3 PROBE_ROOM_AHEAD=1` | A probe block's table splits read three at once, its host room made while reading. |

All names are `SIRIUS_VSS_<name>`. In a two-table join (different tables, or
`SIRIUS_VSS_SELF_JOIN_SHARE=0`) the routes and pair-once presets run as `general`.

### Defaults and fallbacks

With no switch, a scanned (`build_source => 'scan'`) top-k L2 join with a clustering and no
`cluster_column` runs the general mode when the bounded half-precision search takes it and the
FP32 rows can stay beside the corpus. Everything else runs as with `SIRIUS_VSS_TIER_HALF=0`; the
`[vecjoin-tier]` line names the case:

| Join | What runs | `[vecjoin-tier]` |
|---|---|---|
| Top-k L2, self-join or two tables, stored table | general mode, FP32 rows read from the table | `half precision with rounding errors, FP32 rows read from the table` |
| Same, table with deletes, updates or uncheckpointed appends | general mode, FP32 rows beside the corpus (side batches) | `... FP32 rows beside the corpus: the table has deletes, updates or appends since its checkpoint` |
| Same, vector column neither `Uncompressed` nor `ALPRD` | general mode; the rows it cannot read keep side batches | `... FP32 rows read from the table` (the settle line shows `0 from the table`) |
| Inner product, cosine, a best-match threshold join | FP32 tier | `FP32: not an L2 join`, `FP32: a best-match threshold join` |
| One cluster probed in a top-k join, `earlier_by`, a width not a multiple of 16, `SIRIUS_VSS_BOUND_GEMM=0` or another switch that turns the bounded search off | FP32 tier | `FP32: the join does not run the bounded half-precision search` |
| A self-join whose probe must read the corpus scan's batches (`SIRIUS_VSS_SELF_JOIN_SHARE=1`, a probe not readable from its table) | FP32 tier (with `HALF_ROUTES=1` or pair-once: general mode with carried routing) | `FP32: the probe reads the corpus scan's batches` |
| `SIRIUS_VSS_HALF_SIDE=0`, `SIRIUS_VSS_INGEST_SORT=1` | FP32 tier | `FP32: SIRIUS_VSS_...` |
| A `cluster_column`, an exact (unclustered) join, a corpus that is a relation, pinned or host lists | unchanged: these never had a half tier | no line |

`SIRIUS_VSS_TIER_HALF=2` forces the general mode where the beside form is not available (its FP32
rows then travel inside the corpus batches, more bytes than FP32 alone).

Why the optional pieces are off in `general` (measured at quarter scale, 28.4M rows, one run
each, same build, unless noted):

- Carried routing and half-row probe blocks: 444.5 s against 431.4 s alone; with pair-once,
  437.3 s at quarter, and 1,929 s against 1,811 s at full size (build +96 s, join span +13 s:
  the reverse pass cost about what the halved corpus reads saved).
- Prefix filter: 500 s against 472 s. The filter kernels ran 1.6-2.4x faster in isolation; the
  rotation it needs runs FP64 GEMMs in cuBLAS (see Known issues).
- Probe-load reader: self-join 516 s against 436 s; two-table 422 s against 426 s.
- A larger contender log (`SIRIUS_VSS_HALF_LOG_PAIRS=457700000`, 4k pairs a row at full size):
  join span 1,290 s against 1,310 s, one run each, but the distance sum moved by 0.06 against the
  other general runs; not reviewed.

## Switches

Environment variables, read at plan or run time. Defaults are what you get with the variable unset
(or set to the empty string). Host threads of the join (log passes, settle, routing) follow the
CPUs the process may use (its affinity mask and cgroup CPU quota), not the machine's count.

| Variable | Default | What it does, when to use it |
|---|---|---|
| `SIRIUS_VSS_TIER_HALF` | unset (general mode where it applies) | Unset: the general mode for the joins listed in Defaults and fallbacks, FP32 for the rest. `0`: the FP32 tier for every join (the reference). `2`: the general mode wherever the join is top-k L2, its FP32 rows inside the corpus batches where they cannot stay beside it. Whether the data is exact in half precision is detected, not chosen. |
| `SIRIUS_VSS_PRESET` | unset | A named group of the switches below (see Presets); switches set on their own win. |
| `SIRIUS_VSS_HALF_EXACT_DISTANCES` | `0` | In the general mode: report FP32 distances. |
| `SIRIUS_VSS_HALF_FROM_TABLE` | `1` | In the general mode, the FP32 rows the settle needs are read from the stored table by row position instead of parked as FP32 side batches (no FP32 copy on the tier: 245 GB peak at full size). Needs a checkpointed table without deletes and the vector column stored `Uncompressed` or `ALPRD`; other rows keep their copies. `0`: park side batches for every row. |
| `SIRIUS_VSS_HALF_PREFIX` | unset | In the general mode: `<d'>` (a multiple of 16 below d; `auto`: 3/8 of d rounded down to a multiple of 16, none under 16) screens pairs on their first d' coordinates rotated onto the corpus's principal directions before the full width. |
| `SIRIUS_VSS_HALF_LOG_PAIRS` | max(4 Mi, 3 x k x block rows) | Pairs the host contender log holds before it prunes (17 bytes a pair, outside the host pool). Read per block. |
| `SIRIUS_VSS_UNCLUSTERED_SECONDS` | `900` | Seconds, by the planner's brute-force rate for this GPU, past which a statement that asked for clusters (`vector_join_clusters`) and could not build its lists fails instead of searching every row (see [vector_join.md](vector_join.md#clusters-built-by-the-statement)). `SIRIUS_VSS_UNCLUSTERED_FALLBACK=1` searches anyway. An exact join whose single list of codes cannot be built runs by brute force at any size. |
| `SIRIUS_VSS_HALF_ROW_CAP` | `16` | In the general mode: the merged pairs go to the contender log 4 Mi at a time, and a probe row then holding more than this many times k logged pairs is settled at once: the FP32 rows of the 2 k of its new pairs with the lowest interval lower ends are read, then those of every new pair whose lower end is under the k-th FP32 distance read (at most 4 k a row at append); the pairs that can only tie are dropped, and that distance caps the row, so the GPU keeps no later pair past it. The log's crowded-row settles read the same way instead of every pair. Bounds the log and the settle over rows with many exact duplicates (without it a group of g identical rows logs g^2 pairs). Unset, a row whose settle drops fewer pairs than it reads (rows whose rounding errors are large against their neighbours' distances) is settled again only when its log has doubled, and the log's crowded settles read its pairs whole, as with `0`; only rows whose settle paid are settled lowest first there. Set to a value, every row past it is settled whatever it drops, and every crowded settle runs lowest first. `0`: no settle at append. Not with pair-once. |
| `SIRIUS_VSS_HALF_LOG_SPARES` | probe blocks at once (1), at most 4 | Finished blocks' contender logs kept, emptied, for later blocks (each keeps its capacity: up to the largest log). `0` frees each block's log at its end. |
| `SIRIUS_VSS_CHECK_HALF_LOG` | `0` (`1` in debug builds) | `1`: at each prune and settle, check the log holds each (probe row, corpus row) pair at most once, which the settles rely on; a failure fails the query. Costs a sort of the log. |
| `SIRIUS_VSS_HALF_SETTLE_ROUNDS` | `0` | `R > 0`: read open pairs in up to R + 1 rounds, dropping those k read pairs already beat. Changes the exactness argument; not reviewed, keep off. |
| `SIRIUS_VSS_TABLE_READ_THREADS` | `128` | Threads reading FP32 rows from the table at settle. |
| `SIRIUS_VSS_TABLE_READ_GAP_KB` / `_SPAN_KB` | `16` / `1024` | Table row reads: rows whose bytes lie this close are read as one request, up to this long a request (`0` / `4`: about one request a row). For measurement. |
| `SIRIUS_VSS_TABLE_LAYOUT_CACHE_MB` | sized to the table | Cap of the cache of ALPRD segment layouts used by table row reads (min 256 MiB, max 16 GiB; plain heap, logged). A miss costs two more file reads. |
| `SIRIUS_VSS_ROW_READ_THREADS` / `_GAP` / `_SPAN` | `64` / `4` / `64` | Settle reads from parked side batches: threads, rows this close read as one span, longest span. |
| `SIRIUS_VSS_HALF_PIECE_BY_ROWS`, `_HALF_LOG_REUSE`, `_HALF_LOG_PARALLEL`, `_HALF_PINNED_STAGING` | `1` | Settle and contender-log speedups (pieces cut by distinct rows, log storage reused across blocks, log passes over logs of 1 Mi pairs or more on as many threads as the process may use, at most 64, pinned staging); `0` turns each off. Same answer. Read per block. |
| `SIRIUS_VSS_PROBE_LOAD_READS` | threshold: one per 8 usable CPUs, 2 to 8; top-k: `1` | Probe splits a block reads from its table at once (up to 8), each only while the device has room for it. `1` reads them one by one. |
| `SIRIUS_VSS_PROBE_ROOM_AHEAD` | `0` | `1`: make a probe block's host-pool room on a thread while its splits are read. |
| `SIRIUS_VSS_PROBE_PREFETCH` | `0` | `1`: read the next block's probe rows into free host-pool room during a search. Read nothing at quarter scale (no room under its gates); not run at full size. |
| `SIRIUS_VSS_HALF_SIDE` | `1` | With `TIER_HALF=2`: `0` keeps the FP32 rows inside the corpus batches instead of side batches. Unset `TIER_HALF` and `0` here: the FP32 tier. |
| `SIRIUS_VSS_PAIR_ONCE` | `0` | `1`: self-join only. Each pair of rows is compared once instead of twice; the corpus is read about (B+1)/2 times for B blocks. Needs host memory outside the pools for every row's running top-k and bound: rows x (8k + 4) bytes + rows x n_probes x 2 bytes (148 B/row at k 10, 32 probes). In the general mode each row keeps instead its pairs met in reverse that are still open, 2k slots, for its own block's settle: rows x (16k + 4) + rows x n_probes x 2 bytes (228 B/row at k 10, 32 probes); the self-join keeps the shared scan, the FP32 rows stay beside the corpus (side batches, or the table with `SIRIUS_VSS_HALF_FROM_TABLE=1`), each row carries its routing ranked from its FP32 row (132 B/row more on the tier at 32 probes) and the probe blocks hold half rows. Refused (logged, normal schedule) when that passes `SIRIUS_VSS_PAIR_ONCE_HOST_SHARE` of the process's memory limit or the pool plus it passes the limit, for threshold, cosine or inner product, or when the bounded FP16 search is off. |
| `SIRIUS_VSS_PAIR_ONCE_GENERAL` | `1` | `0`: pair-once is refused in the general mode, and the self-join gets its own probe scan as without pair-once. |
| `SIRIUS_VSS_PAIR_ONCE_ROUTES` | `1` | With `PAIR_ONCE=1` in the general mode: `0` keeps the FP32 rows in the corpus batches instead of carried routing, and the first block stages each chunk's FP32 rows to route the later rows (an extra FP32 pass). |
| `SIRIUS_VSS_HALF_ROUTES` | unset | In the general mode and a shared self-join (`SIRIUS_VSS_SELF_JOIN_SHARE=1`): `1` carries each row's routing and reads half rows for the probe blocks without pair-once; `0` never carries it, also under `PAIR_ONCE=1`. |
| `SIRIUS_VSS_PAIR_ONCE_HOST_SHARE` | `0.25` | Share of the process's memory limit (host RAM, or the cgroup limit if lower) pair-once state may use. |
| `SIRIUS_VSS_PAIR_ONCE_GROUP_REVERSE` | `0` | `1`: pair-once's reverse filter sends each group of up to 256 slices (a cluster's block rows against the chunk rows that probe it) as one grouped search instead of a launch a slice; same pairs, same answer. A group that overflows the candidate buffer is made again a slice at a time, as before. |
| `SIRIUS_VSS_PROBE_DIRECT` | `1` | Two-table shape: read each probe block from the probe table when it starts instead of parking the whole probe on the tiers first (see step 4 above). `0`: park it, as before. Read at plan time. |
| `SIRIUS_VSS_SELF_JOIN_SHARE` | `1` | `0`: give each side of a self-join its own scan (the two-table shape; twice the tier bytes). |
| `SIRIUS_VSS_FIRST_MET` | auto | First bound of each probe row from the first cluster run the chunk read meets, so a block reads the corpus once. Auto takes it when the first sweep would read more than half the chunks; `1`/`0` force it. Top-k only (not inner product), probe blocks held on host. |
| `SIRIUS_VSS_READ_AHEAD` | `1` | `0`: read corpus chunks on the task thread. |
| `SIRIUS_VSS_READ_AHEAD_DEPTH` | `3` | Chunk reads queued at once. |
| `SIRIUS_VSS_RESCORE_FROM_HALF` | `1` | With a half tier, re-score from the probe rows' half copies on the device; `0` gathers FP32 probe rows from host, a gather and a copy per chunk. |
| `SIRIUS_VSS_INGEST_SORT` | `0` | `1`: build with the engine's sampled range sort instead of fixed cluster-id ranges (one more pass over the parked corpus). |
| `SIRIUS_VSS_SPILL_DIRECT` | `1` | `0`: the join's own reads of spilled batches go through the page cache. |
| `SIRIUS_VSS_PROBE_BLOCK_ROWS` | planner | Force the probe block size. |
| `SIRIUS_VSS_BLOCK_OOM_CUT` | `1` | A probe block is admitted against its modeled peak: one that would need more than the device less what no reservation covers is cut in two before it reads a row (its first half runs, the rest becomes the next block for pair-once, a new block otherwise). An attempt that runs out of device memory while holding less than all the device it could be given is retried by the engine with a larger reservation, up to its second failure at those rows; its third, or a failure holding all of it, cuts the block at once, after one identical retry only if memory outside any reservation grew while it ran. `0`, pair tasks, blocks over host-tier lists, a block under 2,048 rows, and a pair-once block that has delivered rows or has a later block started: no cut; such a block is retried as it is once, and its next failure fails the query with the block's size and asks for a smaller `SIRIUS_VSS_PROBE_BLOCK_ROWS`. An attempt that runs out of memory holding corpus chunks read ahead past the next is retried once without reading ahead; it counts as one of the failures at those rows. No rows are sent back as they are more than three times, at most one of them that retry. A block the model says cannot fit and that cannot be cut runs as it is, and fails the query only if it runs out of memory as above; a block too small to cut says the device cannot hold it. |
| `SIRIUS_VSS_READ_AHEAD_ACROSS` | `1` | Over a scanned corpus, sweep 0's chunk read-ahead runs on into sweep 1's first chunks (same queue depth, same staging room check) while the task ends sweep 0 and sets up sweep 1; `0` stops it at the pass's end, as before. Not across blocks: a block's first chunks depend on its own routing. |
| `SIRIUS_VSS_STAGE_OWN_RESERVATION` | `0` | `1`: a corpus chunk staged ahead takes a reservation of its own, as before. The copy itself is charged where the staging thread's allocations go (the task's reservation under per-thread tracking), so that reservation counted it a second time; by default staging only checks that the room is there, spilling for it if it must. |
| `SIRIUS_VSS_MEM_AUDIT` | `0` | `1`: one `[vecjoin-mem]` line on stderr at each probe block's start, search end and out-of-memory failure, and after the materialize stage's setup: the device space's charged, reserved and outside-any-reservation bytes, the task's reservation and allocations, the pool's used and held bytes, and the driver's used bytes; at each phase of a block's search, what its task holds and its peak so far; and at its end, its modeled peak against the peak it reached. |
| `SIRIUS_VSS_FULL_MERGE` | `0` | `1`: merge each flush's candidates into the block's top-k by sorting every accumulator entry with them (cost and scratch follow the block's rows x k). Default sorts only the candidates and rewrites the rows they name, 16.8M candidates at a time; same bytes out. For comparison runs. |
| `SIRIUS_VSS_DEVICE_RATES` | measured | The planner's cost model uses the GPU's measured FP32/FP16/PCIe/HBM rates, measured once per GPU and cached in `~/.cache/sirius/device_rates` (`SIRIUS_VSS_DEVICE_RATES_FILE` to move it). `remeasure` measures again, `reference` uses the RTX A5000 constants the model was fitted on (needed for 4 unit tests on an A100). |
| `SIRIUS_VSS_JOIN_ACCOUNT` | `0` | `1`: one `[vecjoin-account]` line per block task and one per join, splitting each task's wall time into stages (probe load, routing, first bound, FP16 filter, corpus chunk wait and staging, re-score, merge, pair-once's reverse stages, results). Stages that issue device work synchronize the stream at their end, and the filter kernels are also timed with CUDA events. |
| `SIRIUS_VSS_BUILD_ACCOUNT` | `0` | `1`: `[build-account]` lines in the engine log, the build's pipeline times. |
| `SIRIUS_VSS_HALF_TIMES` | `0` | `1`: a `half times:` line per block (contender log and settle times). |
| `SIRIUS_VSS_BUILD_IN_QUERY` | unset | `0`: no clustering or code layout is built inside a statement. A join that asks for clusters it has none for (`SET vector_join_clusters`, `vector_join_probes`) then runs exactly, with a warning in the engine log; one that passes `n_clusters =>` fails at bind. A named `clustering =>` is not affected. |

## Measured results (one machine, one dataset)

In these runs `default` is the FP32 tier (now the `fp32-tier` preset) and `general` is the
`general` preset, the same as no preset for these joins.

Machine: GH200 (96 GB HBM, 480 GB host, aarch64, sm_90a); GPU limit 0.563 (54 GB), host pool
80 GB, DuckDB `memory_limit` 30 GB, the process in a 166 GB cgroup; source table on one drive,
disk tier on a separate NVMe (XFS, `direct_io: true`). Config as above with
`max_sort_partition_bytes: 4000000000` and `concat_batch_bytes: 250000000`.

Data: the MS MARCO v2.1 passage embeddings, 113,520,750 x 1,024 FP32 (465 GB as rows), each row
multiplied by one random orthogonal matrix so its values are generic FP32 (the original values
are exact in FP16, which would favour a half tier); vector column stored ALPRD. 8,192 centroids
(k-means on a 1% sample, ~13.9k rows a cluster), k 10, 32 probes, self-join unless noted.

Each row is one run of commit `f4f461c8` (on this branch: before the layout-cache sizing; the
probe-load reader switched off by environment), unless noted. Seconds are the join statement's;
build is the time before the join's first block task, join span the block tasks.

| Configuration | Whole run | Build | Join span | Tier peak | Tier written / read | Pairs |
|---|---|---|---|---|---|---|
| `default` (FP32 tier) | 2,683 s | 1,040 s | ~1,640 s | 476 GB | ~835 GB / ~5.7 TB (inferred) | 1,135,207,500 |
| `general` | 1,811 s (repeat 1,812 s) | 365 s | 1,446 s | 245 GB | 396 GB / 2,345 GB | 1,135,207,500 |
| `general`, with the layout cache sized to the table (`6b090baa`) | 1,781 s | 471 s (inferred) | 1,310 s | | | 1,135,207,500 |
| `general`, two-table (same table, `SELF_JOIN_SHARE=0`) | 2,015 s | 525 s | 1,489 s | 244 GB | 395 GB / 2,353 GB | 1,135,207,500 |
| `general+routes+paironce` | 1,929 s | 461 s | 1,459 s | 260 GB | | 1,135,207,500 |

- Neighbours, 1% probe-id sample (1,137,419 probe rows) against `default`: `general` 1,785 rows
  differ, `general+routes+paironce` 1,780; every one a tie at the k-th distance.
- In the `general` join span (1,446 s): FP16 filter 432 s, probe block load 231 s, first bound
  152 s, settle 388 s (241 s with the layout cache), merge into top-k 106 s. 16.1M rows were left
  open over the 10 blocks and 33.3M FP32 rows read from the table (~110k rows/s before the layout
  cache, ~268k rows/s after it, at about one 8 KiB read a row).
- The build's merge step varied 203-326 s between identical full-size runs; compare builds over
  repeats.
- OOM retries: 2 (`general`) to 8 (two-table) throws at `MERGE_SORT` in the build, all retried;
  no probe block was cut. Each block's modeled device peak was 0.81-1.02x the peak it reached.
- Quarter scale (28.4M rows, same machine): `default` 612.8 s, `general` 431-436 s.

Sizing rules from these runs (scale by your corpus's FP32 bytes; the 465 GB corpus is the only
size measured):

- Tier: peak about 0.53x the FP32 corpus bytes in `general` (self-join or two-table, the probe read
  from its table), about 1.02x in `default`. Give `capacity_bytes` 15-20% above that and keep the
  drive's free space above `capacity_bytes`.
- Device: probe blocks follow the GPU limit (10 blocks of up to 11.44M rows at 54 GB, modeled
  37.3 GiB a block); each block reads the corpus about once, so a larger limit means fewer passes.
  Larger limits than 54 GB have not run.
- Host outside the pool: DuckDB's `memory_limit`; the contender log (17 bytes a pair, up to
  `HALF_LOG_PAIRS`, ~3 x k x block rows before it prunes: ~6 GB a block here, inferred from the
  code), once for each probe block running and once more for each spare kept
  (`SIRIUS_VSS_HALF_LOG_SPARES`, default one per block running); the crowded settle's index
  vectors while it runs (up to about the log's size again, inferred); pinned settle staging,
  2 x 128 MiB per block running; the layout cache (708 MiB at 113.5M rows, at most 16 GiB);
  pair-once state, if on, 228 B a row. Each join ends with a `[vecjoin-host]` line (and an engine
  log line) giving what each of these reached. The pool
  plus these must fit under the process limit.

Second machine: A100 40 GB (x86, sm_80, 251 GiB host), table and tier on one SATA SSD (ext4,
~500 MB/s sequential read, ~40k 8 KiB random reads/s), GPU limit 0.36 (14.2 GiB), host pool 20 GB,
process limit 56 GB, DuckDB 8 GB, page cache dropped before each run, `max_sort_partition_bytes`
3.3e9. Data: the first 32,234,108 rows of the same rotated table (132 GB as rows), 2,304 centroids
(~13.99k rows a cluster), k 10, 32 probes, 12 probe blocks. Statement seconds, one build:

| Configuration | Whole run | Build | Join span | Wait for corpus chunk | Settle | Tier peak |
|---|---|---|---|---|---|---|
| `default` | 5,138 s | 1,309 s | 3,829 s | 3,131 s | - | 135 GB |
| `general` (5 runs) | 2,948-3,016 s | 702-755 s | 2,235-2,260 s | 1,265-1,291 s | 231-241 s | 70.5 GB |
| `general`, two-table shape | 2,932 s | 698 s | 2,235 s | 1,266 s | 242 s | 70.0 GB |
| `general+routes` (2 runs) | 3,096-3,133 s | 770-795 s | 2,326-2,338 s | 1,506-1,515 s | 326 s | 74 GB |
| `general+routes+paironce` | 2,622 s | 794 s | 1,828 s | 775 s | 328 s | 70.2 GB |
| `general+prefix` (15 blocks) | 3,363 s | 753 s | 2,611 s | 1,576 s | 238 s | 67.8 GB |
| `general+reader` (2 runs) | 2,966-3,014 s | 722-762 s | 2,244-2,252 s | 1,276-1,285 s | 229-237 s | 70-72 GB |

- Here the join waits on reads (the drive ~86-92% busy): the corpus chunk wait is 57% of the
  `general` join span (15 s of 1,446 s on the GH200). Pair-once, which reads the corpus about half
  as often, is 12% faster here and 7% slower on the GH200; it stays off. The settle reads ~37-39k
  FP32 rows/s, the drive's random-read rate (268k on the GH200's NVMe).
- Neighbours against `default`, 1% probe sample (322,965 rows): `general` 479 rows differ, each a
  tie. Every preset gives 322,341,080 pairs and a distance sum within 0.06 of `general`'s; on a
  5.38M-row sample every preset differs from `default` in the same 4,753 rows, all ties.

Earlier runs on the original FP16-exact values with an exact-only half tier (`SIRIUS_VSS_TIER_HALF=1`,
lossless there, not for general data; now deprecated) took 1,333-1,757 s at full size; they do not
carry over to FP32 data. On such data the general mode detects that every row equals its half copy
and keeps no intervals, log or settle: 367 s against 366 s for the exact-only tier, one run each in
the same shape.

## Checking the answer

- Pairs = probe rows x k for a top-k join. `self_hits` is below the row count when the table has
  duplicate vectors.
- `round(sum(distance), 3)` is a fingerprint: the same data, clustering and switches give the same
  value with the FP32 tier (`SIRIUS_VSS_PRESET=fp32-tier`), and on FP16-exact data the default
  gives the same sum. The general mode moves it by about 1e-6 relative against the FP32 tier (distances to half rows; 5 in
  6.6M on a 2M-row sample), and between its own runs by up to ~0.1 at 1.1G pairs;
  `SIRIUS_VSS_HALF_EXACT_DISTANCES=1` reports FP32 distances.
- A probe row can also differ when two of its centroids are equally near at the `n_probes`
  boundary: the presets that carry routing rank a row's centroids when it is labelled, the others
  when its block is routed, and a tie can fall either way, so the row searches a different
  cluster. Seen once in 2M rows (`general+routes`, 32nd and 33rd centroid distances equal to 7e-8
  relative). Check a row the k+1 rule does not explain by ranking its centroids.
- Row by row, on a sample (we used 5M rows): run the reference (FP32 tier, switches off) with k and
  k + 1, the candidate with k, write all three to parquet, then count probe rows whose neighbour id
  set differs, leaving out rows whose k-th and (k+1)-th reference distances are equal (ties):

```sql
CREATE TABLE tied AS SELECT left_id FROM (SELECT left_id, distance,
    row_number() OVER (PARTITION BY left_id ORDER BY distance) AS rk FROM 'ref_k11.parquet')
  WHERE rk IN (10, 11) GROUP BY left_id HAVING count(*) = 2 AND min(distance) = max(distance);
CREATE TABLE d AS (SELECT left_id, right_id FROM 'ref.parquet' EXCEPT SELECT left_id, right_id FROM 'test.parquet')
  UNION ALL (SELECT left_id, right_id FROM 'test.parquet' EXCEPT SELECT left_id, right_id FROM 'ref.parquet');
SELECT count(DISTINCT left_id) FROM d WHERE left_id NOT IN (SELECT left_id FROM tied);  -- expect 0
```

- At full size: write each run's whole answer to a file, keep its 1% probe-id sample
  (`WHERE hash(left_id) % 100 = 0`, the same rows for every run), and compare the samples with
  the reference's. `.agents/skills/vecjoin-disk-run/scripts/check_neighbours.sh` does both
  comparisons and, given the table, recomputes the FP32 distances of the differing rows.

## Running it on a new machine

`.agents/skills/vecjoin-disk-run/SKILL.md` is the step-by-step procedure (preflight, data checks,
config sizing, a run ladder from a 5M-row sample to full size, what to record), with scripts
beside it: `make_config.sh` (YAML), `run_join.sh` (one run under a preset, with drive, tier and
memory records and a watchdog), `summarize.py` (the results table), `check_neighbours.sh`.

## What to watch during a run

- **Tier drive temperature.** At full size the GH200's tier drive sat at 84 C or more for most of the
  run and fell to about 1 GB/s when hot. Log `/sys/class/nvme/<ctrl>/hwmon*/temp1_input` every few
  seconds and start a run from a cool drive when comparing times.
- **OOM retries.** `OOM at operator <NAME>` and `reschedule (retry n/m)` in the engine log are normal
  under pressure; a count close to the retry limit, or a phase line that stops advancing, is not.
  Run-to-run, the same quarter run had 6 retries once and none the next time.
- **Progress.** With `SIRIUS_VECTOR_JOIN_PHASE_DEBUG=1`: the `probe blocks:` line when the join
  starts, then one `search+fold` line per block.
- **Disk tier full.** The query fails after repeated failed conversions naming the disk tier. Watch
  `du -sb` of the tier directory against `capacity_bytes` and the drive's free space.
- **File handles.** Raise `ulimit -n` to the hard limit before every run; the build parks many range
  pieces as files.

## Known issues

- **Unit gate on a non-reference GPU.** 4 cases assume a planner path (brute force over host lists)
  that the GPU's measured rates may not pick (`test_gpu_execution_kmeans.cpp` lines 5073, 5178,
  5319; `..._exact_per_row.cpp` line 781). A fifth (`test_gpu_execution_kmeans.cpp` line 3346) has
  one probe row whose two nearest centroids differ by 2.5e-6 relative; it fails in some runs and
  passes in others. On an A100 40 GB at the commit before the general default (387 cases): 383 passed, 2 failed (line 781, which passes
  with the reference rates, and the near-tie case, at line 3347 now), 2 skipped; rerun with:
  `SIRIUS_VSS_DEVICE_RATES=reference NVIDIA_TF32_OVERRIDE=0 pixi run build/release/test/cpp/sirius_unittest "[vss],[vector_join]"`.
- **Scan batch size and the build.** With `scan_task_batch_size` large enough for a scan batch to
  hold 3 DuckDB row groups (122,880 rows each, ~0.5 GB at 1,024-d FP32), the full-size build took
  377 s instead of 462 s on a GH200 (single runs), and 7% less at quarter scale on an A100 (x86).
  4 row groups gave no further gain. Larger batches raise a scan task's device peak (~1.0 GB to
  ~3.6 GB at 3 row groups) and brought MERGE_SORT OOM retries in the first wave; the retries are
  safe and cost only time.
- **Approximate threshold joins.** Membership and reported distances come from an FP32 expanded
  form with no exact re-score, so pairs within ~1e-6 of the threshold, and the reported distances
  (by up to ~1e-3), can differ with batching and from run to run. Top-k joins re-score and are
  exact within the probed clusters.
- **Pair-once** is for self-joins only and needs host memory outside the pools: rows x (8k + 4)
  bytes + rows x n_probes x 2 bytes (148 B/row at k 10 and 32 probes); in the general mode
  rows x (16k + 4) + rows x n_probes x 2 bytes (228 B/row, ~26 GB at 113.5M rows, ~83 GB at 366M).
  In the general mode a pair the settle leaves open reads the FP32 rows of both its rows by position
  (the probe block holds half rows only).
- **Deleted rows.** The GPU scan returns a table's deleted rows (upstream sirius-db issue #1143):
  a probe table with committed deletes answered for its deleted rows too (20,480 rows, 2,926
  deleted: 204,800 pairs at k 10), parked or read from the table alike, and a corpus with deletes
  names its deleted rows as neighbours in both tier forms. Join tables without deletes, or rewrite
  them into a new table first. The unit test "a scanned vector join leaves out the rows deleted
  from its table" is tagged `[!shouldfail]` for it: the gate counts it as failed as expected, and
  reports it the day it passes.
- **A `WHERE` on the join's output** does not run. Write the answer out and filter the file.
- **Parquet probe tables** fail; load the probe into a DuckDB table.
- **Storage format and `HALF_FROM_TABLE`.** Only a vector column stored `Uncompressed` or `ALPRD`
  is read back from the table; otherwise the FP32 rows are parked as side batches (more tier
  bytes and writes). The settle's random row reads ran at ~110k rows/s before the layout cache
  was sized to the table and ~268k rows/s after it (one SAS SSD, 361k 8 KiB IOPS by fio).
- **Prefix filter and FP64.** `SIRIUS_VSS_HALF_PREFIX` fits its rotation with FP64 GEMMs in
  cuBLAS and its bound relies on IEEE FP64 results. GPUs with reduced FP64 (some Blackwell parts)
  may run these slowly or through cuBLAS emulation; check before trusting it there.
- **Build time varies.** The build's `MERGE_SORT` took 203-326 s between identical full-size runs
  on one machine; `OOM at operator MERGE_SORT` retries in the build are normal.
- **A merge range larger than the GPU limit holds never finishes.** The engine retries a task that
  runs out of device memory up to 100 times, with the same input and the same limit; the join's
  block admission does not apply to the build. With `max_sort_partition_bytes` 4e9 and a 14.2 GiB
  limit, FP32 rows (`default`), every MERGE_SORT range (3.9e9 B, needing ~4x on the device) failed
  53-54 times over 7 h, re-reading its inputs from the tier each time, until stopped. Size ranges
  as in Config; the skill's `run_join.sh` stops a run whose task is rescheduled 5 times.

## Tested and not tested

Tested:
- 113.5M x 1,024-d FP32 (465 GB), generic FP32 values: `default` and `general` self-joins,
  `general` two-table (one table read as two sides), `general+routes+paironce`, on one GH200
  96 GB / 480 GB host (aarch64, sm_90a, one NVMe tier drive), all with the same answer up to ties
  on a 1% probe sample.
- Quarter scale (28.4M rows) on the same machine: every preset of this page, one run each (not
  all on one build).
- 1-5M-row samples, row by row against the FP32 tier, on the GH200 and on x86 (A100, RTX A5000).
  At this branch's tip on an RTX A5000 (2M synthetic 1,024-d FP32 rows, 1,024 clusters, 5 blocks,
  tier in memory so no timings): every preset gives 20,000,000 pairs; against `default`, 6 rows
  differ in `general`, `general+prefix`, `general+reader` and `general` two-table, all ties; 7 in
  `general+routes` and `general+routes+paironce`, one of them the centroid tie above. A true
  two-table join (200k probe rows against the 2M) under `general`: 0 rows differ. A threshold
  join under `general` (it runs on the FP32 tier) gives `default`'s pairs and sum.
- 32.2M x 1,024-d FP32 (132 GB) on an A100 40 GB with table and tier on one SATA SSD: every preset
  at full size, `general` five times, same pairs; `general` against `default` row by row on a 1%
  probe sample, every preset on a 5.38M-row sample (Measured results).
- Earlier: the exact-only half tier (`TIER_HALF=1`, deprecated) and pair-once on FP16-exact data at
  full size; quarter scale on an A100.

Never run:
- Blackwell (sm_100, sm_103): never built.
- More than 113.5M rows or 465 GB, or another dimension than 1,024 at scale. Before a larger run
  check: tier capacity (above); cuDF list columns hold 2^31 child values (~2.09M rows a batch at
  1,024-d), so build ranges must stay under that and corpus rows / clusters well under it; only
  ~13.9k rows a cluster have run; per-row host state and the contender log grow with rows.
- Threshold joins, cosine and inner product at disk-tier scale (unit tests only; they use the
  FP32 tier and the usual schedule).
- Two different tables at scale (unit tests and one table read as two sides only), or a probe on
  another drive than the corpus.
- `general+routes`, `general+prefix`, `general+reader` at the 113.5M-row size (quarter there; full
  size only on the A100 with 32.2M rows).
- More than one GPU, more than one tier drive.
