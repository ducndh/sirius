# Reproducing Section 6

This file gives, for each experiment of Section 6, the command that repeats it, what the command prints,
roughly how long it takes on the paper's machine, and which figure or table it feeds. The drivers in
`scripts/` were assembled from the scripts that produced the paper's numbers; they have been checked for
syntax only and have **not** been run as a set (see [Limitations](#limitations)).
Every value in the figures is in `results/paper_numbers.md` or in the tables below.

## Prerequisites

- **Machine.** The paper's machine: NVIDIA RTX A5000 (24 GB, power limit 200 W, driver 580), AMD Ryzen
  Threadripper PRO 3975WX with a quota of 24 CPUs, 240 GB of host memory. The staged files need several
  hundred GB of fast disk; the paper's runs kept them in a memory file system.
- **Sirius**, built at commit `41a7dc4e` of this branch for the GPU in the machine:
  `scripts/build.sh` (pixi, CUDA architecture taken from `nvidia-smi`). It prints the two paths to export
  as `SIRIUS_DUCKDB` and `SIRIUS_EXT`.
- **DuckDB v2.0.0** release CLI (stock, without Sirius) as `DUCKDB_CLI`, with the `vss` extension for the
  HNSW baseline (`DUCKDB_EXT_DIR`).
- **Python 3.12** with numpy, pyarrow and duckdb 2.0.0 (`PYTHON`); faiss-cpu 1.14.3 from conda-forge linked
  against MKL (`libblas=*=*mkl`) as `FAISS_PYTHON`; cuVS 26.08 with RMM and CuPy from the rapidsai channel
  as `CUVS_PYTHON`.
- `curl` and `unzip` for the downloads.

All paths and sizes come from `scripts/config.sh`, which every driver sources; each variable can be
overridden from the environment:

| Variable | Default | What |
|---|---|---|
| `SIRIUS_DUCKDB`, `SIRIUS_EXT` | the build tree next to this folder | Sirius's duckdb shell and extension |
| `SIRIUS_LIB` | unset | optional: the build's `libsirius.so`, preloaded (needed only when several builds exist) |
| `SIRIUS_CONFIG_FILE` | `configs/sirius.yaml` | Sirius configuration (drivers of 6.3 and 6.5 pass their own file from `configs/`) |
| `DUCKDB_CLI`, `DUCKDB_EXT_DIR` | `duckdb`, `$DATA_DIR/duckdb_extensions` | stock DuckDB 2.0 shell and its extension directory |
| `PYTHON`, `FAISS_PYTHON`, `CUVS_PYTHON` | `python3` | interpreters (see above) |
| `DATA_DIR`, `DB_DIR` | `data/`, `data/db/` | downloads and staged DuckDB files |
| `MARCO_NPY`, `STAGE_DIR`, `TRUTH_DIR` | under `DATA_DIR` | MS MARCO downloads; arrays and exact answers of 6.3 |
| `WORK_DIR`, `RESULTS_DIR` | `work/`, `results_local/` | scratch files; one JSON line per measured run |
| `THREADS` | 24 | threads of the CPU baselines |

The Sirius configurations used by the runs are in `configs/`. They differ only in the host memory pool
(`sirius.yaml`: 110 GB for the exact join; the others 140 GB) and, for Figure 9, in the GPU pool
(`usage_limit_bytes` of 8, 4 or 2 GB in place of `usage_limit_fraction: 0.94`).

Run one experiment at a time with nothing else on the GPU; every Sirius measurement starts a fresh process.

## Files

| File | Purpose |
|---|---|
| `scripts/config.sh` | paths, interpreters and thread count shared by all drivers |
| `scripts/build.sh` | builds Sirius for the local GPU |
| `scripts/prepare_datasets.sh` | downloads and stages every dataset (calls the `stage_*` scripts) |
| `scripts/stage_marco.py`, `stage_3large.py`, `stage_c4.py`, `stage_approx.py`, `stage_vech.sh` | per-dataset staging |
| `scripts/sirius_run.py` | runs a statement list in one Sirius process and parses the shell's timer |
| `scripts/run_exact.sh`, `exact_sirius.py`, `exact_faiss_cpu.py`, `exact_duckdb.py` | Section 6.2 |
| `scripts/run_approx.sh`, `approx_sirius.py`, `ground_truth.py`, `ivfsq_grid.py`, `duckdb_hnsw.py` | Section 6.3 |
| `scripts/run_kernel_design.sh`, `kernel_design.py`, `cuvs_bruteforce.py`, `patches/unfused_screen_switch.diff` | Section 6.4 |
| `scripts/run_vech.sh`, `vech.py`, `queries_duckdb/` | Section 6.5 (the statements are in `queries/`) |
| `configs/*.yaml` | Sirius configurations of the runs |

## Datasets (Table 5)

    scripts/prepare_datasets.sh all      # or: marco | 3large | c4 | vech

| Dataset | Script | Files written | Source |
|---|---|---|---|
| MS MARCO-1M / -10M | `stage_marco.py`, `stage_approx.py` | `marco.duckdb` (Sirius, Faiss), `marco{1m,3m,10m}_rg8k.db` (DuckDB), `marco_approx.duckdb` and arrays (6.3) | Hugging Face `CohereLabs/msmarco-v2.1-embed-english-v3`, `passages_npy` files 00..11 |
| 3-large-1024 / -3072 | `stage_3large.py` | `h1024.db`, `h3072.db`, `h1024_order.db` (Sirius, Faiss), `h{1024,3072}_rg8k.db` (DuckDB), `npy/{c,p}{1024,3072}.npy` (cuVS) | Hugging Face `Qdrant/dbpedia-entities-openai3-text-embedding-3-large-3072-1M` |
| OpenAI C4 | `stage_c4.py` | `openai_c4.duckdb` (Sirius, Faiss), `c4_rg8k.db` (DuckDB) | VectorDBBench `openai_large_5m` and its 1,000 queries |
| Vec-H | `stage_vech.sh` | `vech.db` (Sirius), `vech_rg8k.db` (DuckDB) | Vec-H SF1, industrial_and_scientific |

- MS MARCO: ids are row positions over the concatenated files. Build tables are ids `[0, n)`; probe rows are
  ids from 10,000,000 on, so no probe row is in a build table.
- 3-large: 100,000 probe rows chosen by `numpy.random.default_rng(1105).choice(1_000_000, 100_000)`; the other
  900,000 rows are the build side. 3-large-1024 is the leading 1,024 components of the unit-length 3,072-d
  row, renormalized.
- DuckDB reads its own copies of the tables, written with 8,192-row groups and attached with
  `ROW_GROUP_SIZE 8192`, the configuration in which DuckDB 2.0 used all 24 threads.
- Staging time on the paper's machine, from the logs: about 11 minutes for 3-large, 6 to 7 minutes each for
  the MS MARCO-10M and C4 tables, plus the downloads (MS MARCO about 48 GB, 3-large 63 parquet files, C4
  about 45 GB, Vec-H 7.1 GB).

## 6.2 Exact join (Figures 4, 5, 6)

Per-row top-k join with L2 distance, k = 10 unless stated. Sirius against Faiss-CPU (flat index, MKL,
24 threads) and DuckDB 2.0 (24 threads).

**Command**

    scripts/run_exact.sh sirius    # Sirius, all cells, 3 processes each
    scripts/run_exact.sh faiss     # Faiss-CPU
    scripts/run_exact.sh duckdb    # DuckDB 2.0 (stock CLI, DUCKDB_CLI)

**What it prints.** One JSON line per process or timed run, appended to `$RESULTS_DIR/exact_sirius.jsonl`,
`exact_faiss_cpu.jsonl` and `exact_duckdb.jsonl`. Every record carries a row-count check (`rows_ok`:
k x probe rows, one group per probe row).

**How each system is timed.**
- Sirius (`exact_sirius.py`): one duckdb process per cell and repetition. In most cells a warm-up on another
  table first pays the GPU's one-time first use; then the build and probe tables are pinned (GPU, or host memory for the 10M build
  table and the 1M probe table; pinning is loading and is not charged). The join is
  `sirius_knn_join(probe, 'vec', build, 'vec', metric => 'l2', k => k)`. Building the FP16 or INT8 codes the
  join reads is charged. `t_oneshot` = codes + first join; `t_warm` = codes + median of the later joins.
  Each figure value is the median over 3 processes. `run_exact.sh` lists, per cell, which procedure and which
  field the paper used: for several cells the code (FP16 or INT8) was forced to the one the paper reported
  (see `MEASUREMENT_NOTES.md`, 6.2). `exact_sirius.py --codes cost` runs any cell with the engine's own choice.
- Faiss-CPU (`exact_faiss_cpu.py`): `IndexFlatL2`, rows loaded and added before timing (not charged); one
  warm-up search, then 3 timed searches, median. Above 30 minutes projected: one run. For fewer than 125
  probe rows the faster of Faiss's default and forced-BLAS paths.
- DuckDB (`exact_duckdb.py`): the statement
  `SELECT p.id, nn.id FROM (SELECT * FROM probe ORDER BY id LIMIT m) p, LATERAL (SELECT c.id FROM base c ORDER BY array_distance(p.vec, c.vec) LIMIT 10) nn`,
  file attached read-only with `ROW_GROUP_SIZE 8192`, an untimed 1-probe run, then one timed run. Where the
  paper's probe count would take many hours, a sample of the probe rows is timed and scaled linearly
  (`--paper`); the figures draw those values hollow.

**Cells and paper values (seconds).**

| Figure | Cell | Sirius | Faiss-CPU | DuckDB |
|---|---|---|---|---|
| 4 | MS MARCO-1M, probe rows 1 / 10 / 100 / 1k / 10k | 0.019 / 0.021 / 0.038 / 0.070 / 0.297 | 0.074 / 0.0795 / 0.368 / 2.067 / 20.55 | 0.157 / 0.777 / 7.03 / 71.3 / 712.7 |
| 4 | MS MARCO-1M, probe rows 100k / 1M | 2.175 / 22.27 | 211.8 / 2,054 (one run) | 7,127 / 71,270 (projected at 0.0713 s per probe row, not run) |
| 5 | 3-large-1024 (100k probe rows) | 1.976 | 179.9 | 14,541 (scaled from 10k probe rows) |
| 5 | 3-large-3072 (100k) | 6.216 | 470.7 | 37,459 (scaled from 4k) |
| 5 | MS MARCO-1M / -10M (10k) | 0.297 / 5.085 | 20.55 / 170.2 | 712.7 / 6,898 (scaled from 3k) |
| 5 | OpenAI C4 (1,000 queries) | 1.44 | 14.87 | 576.6 |
| 6a | MS MARCO 1M / 3M / 10M build rows, 10k probe rows | 0.297 / 0.846 / 5.085 | 20.55 / 57.8 / 170.2 | 712.7 / 2,069 (scaled from 3k) / 6,898 |
| 6b | MS MARCO-1M, 10k probe rows, k = 1 / 10 / 100 / 1000 | 0.287 / 0.297 / 0.358 / 0.716 | 16.28 / 20.55 / 21.12 / 19.87 | 714.9 / 712.7 / 721.4 / 731.0 |

**Time on the paper's machine** (inferred from the logs of the original runs, not measured as one run):
Sirius about 30 minutes for all cells (per-process wall times of 10 s to 3 minutes);
Faiss-CPU about 2.5 hours (the 1M-probe run alone is 34 minutes, 3-large-3072 about 30 minutes);
DuckDB about 3 hours (the k sweep is 36 minutes, MS MARCO-10M 35 minutes, the two 3-large samples 50 minutes).

## 6.3 Approximate join (Figures 7, 8, 9 and Table 6)

Workload: MS MARCO-10M build table (ids 0..10M-1), per-row top-10, L2. Probe sides: every
100th row of probe1m (10k rows), probe1m (ids 10M..11M-1), and probe10m (ids 10M..20M-1,
recall scored on two 100k samples). Sirius builds k-means partitions with N clusters and INT8
lists in the statement sequence (charged as the build) and probes n_p partitions per row.

Extra prerequisites: a Python with cuVS 26.08 (`cuvs`, `rmm`, `cupy`) for the IVF-SQ baseline and
the ground truth (`CUVS_PYTHON`); the stock DuckDB 2.0.0 CLI with the `vss` extension for the
HNSW baseline (`DUCKDB_CLI`, `DUCKDB_EXT_DIR`); the MS MARCO `passages_npy` files 00..11
(`MARCO_NPY`, downloaded if missing, about 4 GB each). The staged DuckDB file holds about 87 GB.

```
bash scripts/run_approx.sh stage    # marco_approx.duckdb (40,960-row groups) + FP16 rows for the baselines
bash scripts/run_approx.sh truth    # exact answers: float64 re-rank (baselines, 10M samples), Sirius exact join (Sirius at 10k/1M)
bash scripts/run_approx.sh sirius   # Figure 8 cells, Figure 7 / Table 6 at 10k and 10M, exact rows of Table 6
bash scripts/run_approx.sh fig9     # Figure 9: Sirius pool capped at 8 / 4 / 2 GB; exact join and IVF-SQ under the caps
bash scripts/run_approx.sh ivfsq    # INLJ (IVF-SQ): cuVS Bench default grid, selection per recall target, 10M probe rows
bash scripts/run_approx.sh hnsw     # INLJ (DuckDB HNSW): vss defaults, ef_search sweep
```
`CALIBRATE=1` re-searches n_p for each Sirius cell (6 % ladder) instead of using the paper's values.

What it prints: one JSON line per process (`build_s`, `join_runs`, `join_s`, `recall` or
`recall_s100k` / `recall_stride100`, `rows_ok`), then a `summary` line per cell with the median
build and join over 3 processes and whether every process reached the target. The baselines
print one JSON line per build and per search setting; `ivfsq_grid.py select` prints the
winning grid point per recall target.

Mapping:
- Table 6 / Figure 7, partitioned join: 10k = `probe_s10k` N 256, n_p 7; 1M = the Figure 8 0.90 cell (N 2048, n_p 27); 10M = `probe10m` N 4096, n_p 17. Exact join rows: the `--mode exact` runs (10k, 1M from `truth`, 10M).
- Table 6 / Figure 7, INLJ (IVF-SQ): 10k = the cheapest screen point reaching 0.90 (1024:256:25, n_probes 20); 1M = the 0.90 winner of `select` (16384:256:20, n_probes 100); 10M = `probe10m` mode at 16384:256:20.
- Table 6 / Figure 7, INLJ (DuckDB HNSW): ef_search 64, the cheapest swept value reaching 0.90: build + the 10k join; 1M and 10M are projected as 10x and 100x the 100k join.
- Figure 8: the six probe1m cells (recall 0.90 .. 0.995) and `select`'s winners per target.
- Figure 9: `fig9` (Sirius N 2048 with n_p 27 / 29 / 29 at 8 / 4 / 2 GB; exact join under each cap; IVF-SQ build under each cap).

Time on the paper's machine (inferred from per-process wall times in the run logs, not timed
end to end): one Sirius process 10 s (10k) to 2 min (1M, recall 0.995); a 3-process cell 0.5-7
min; `sirius` about 1.5 h including the 10M runs (the exact 10M join alone is about 30 min);
`fig9` about 30 min; `truth` about 1.2 h (1M float64 truth 34 min, 10M sample truth 25 min,
Sirius exact join about 4 min); `ivfsq` about 2-3 h; `hnsw` about 1 h (load 6 min, build 10.5
min, sweep); `stage` not timed as one step.

## 6.4 Join kernel design (Figure 10a)

The exact per-row top-10 join (L2) of 3-large-1024: 100,000 probe rows (`probe`)
against the 900,000 other rows (`corpus`), run with each kernel variant, plus cuVS
brute-force search as the existing top-k kernel.

Prerequisites
- `$DB_DIR/h1024.db` with tables `corpus` and `probe`, and `$DB_DIR/h1024_order.db`
  with `corpus_published` (the same 900k rows stored in id order) and `probe` (id
  order); `$DATA_DIR/npy/{c,p}1024.npy`; all three from `scripts/stage_3large.py` (see
  Datasets).
- A Python with cuVS 26.08 and CuPy (`CUVS_PYTHON`).
- For the two "separate filter" bars with FP16 and INT8 codes: a second Sirius build of
  the same commit with `patches/unfused_screen_switch.diff` applied
  (`git apply patches/unfused_screen_switch.diff` at the repository root, then build as
  usual), exported as `SIRIUS_DUCKDB_UNFUSED` and `SIRIUS_EXT_UNFUSED`. The patch adds
  the environment switch `SIRIUS_VSS_UNFUSED_SCREEN=1`, which keeps the GEMM mainloop but
  writes every score to a scratch block and filters it in a second kernel. It is not part
  of the engine at this commit. If both builds' `libsirius.so` can be found on the
  library path, set `SIRIUS_LIB` / `SIRIUS_LIB_UNFUSED` to the matching library; the
  driver preloads it.

Command

    bash scripts/run_kernel_design.sh              # all six bars
    bash scripts/run_kernel_design.sh --fused-only # without the patched build: 4 bars

What it prints: one JSON line per cuVS configuration and per Sirius process
(appended to `$RESULTS_DIR/kernel_design_cuvs.jsonl` and `kernel_design.jsonl`), then
the cuVS line and a table with one row per Sirius cell: total seconds (median over
three processes), the three per-process totals, and whether every process returned
1,000,000 rows covering 100,000 probe rows.

How a cell is timed: one duckdb process per cell and repetition; corpus and probe are
pinned on the GPU (not charged); for code cells, `sirius_kmeans_fit(..., n_clusters => 1)`
and `sirius_kmeans_build_lists(..., storage => 'float16' | 'int8')` are timed and
charged; then one warm-up join and three timed joins through `sirius_knn_join`. Cell
time = fit + lists + median of the three joins; median over three processes, with the
cell order reversed every other repetition. `SIRIUS_VSS_BUILD_IN_QUERY=0` keeps the
FP32 cell from writing codes inside the statement. cuVS: rows and probes copied to
the GPU first (not charged), `brute_force.build` charged, one warm-up search, three
timed searches of all 100k probe rows; FP32 rows; the fastest of k = 10 (whole batch
or 16,384-row chunks) and k = 65 cut to 10; median over three processes.

| Bar of Figure 10a | Cell | Build | Paper (s) |
|---|---|---|---|
| Existing top-k kernel (FP32) | cuVS brute force, fastest FP32 configuration (k = 65 cut to 10) | cuVS only | 19.13 |
| FP32, separate filter | `fp32_separate` | stock | 19.23 |
| FP16, separate filter | `fp16_separate` | patched | 3.60 |
| INT8, separate filter | `int8_separate` | patched | 3.06 |
| FP16, fused filter | `fp16_fused` | stock | 2.66 |
| INT8, fused filter | `int8_fused` (table `corpus_published`) | stock | 1.97 |

Time on the paper's machine (inferred from the run logs): Sirius cells about 2.5 to
3 minutes per repetition (the FP32 cell is 80 to 100 s of it), about 8 minutes for
three; cuVS about 7 minutes per process (the two k = 10 configurations take about
64 s per search), about 22 minutes for three. Total about 30 minutes, plus building
the patched binary.

## 6.5 Complex SQL queries (Figure 11)

The eight Vec-H statements on Sirius and on DuckDB 2.0. Data: Vec-H SF1 (industrial_and_scientific):
TPC-H SF1 plus `reviews_v` (2,396,244 reviews, FLOAT[1024]) and `images_main` (196,824 main product images,
FLOAT[1152]). All statements use cosine similarity or cosine distance.

**Prepare the data** (download 7.1 GB; then two DuckDB files, one per system):

    scripts/stage_vech.sh          # download, sirius, duckdb (also run by prepare_datasets.sh vech)
    # or one step at a time: scripts/stage_vech.sh download|sirius|duckdb

- `$DB_DIR/vech.db` is written by the Sirius build's duckdb shell (`$SIRIUS_DUCKDB`) with default row groups.
- `$DB_DIR/vech_rg8k.db` is written by the DuckDB v2.0.0 CLI with `ROW_GROUP_SIZE 8192` at ATTACH, so every
  table is stored in 8,192-row groups (reviews_v in 297 row groups, images_main in 27). The DuckDB file took
  about 30 s to write on the paper's machine.

**Sirius:**

    scripts/run_vech.sh sirius            # or: scripts/run_vech.sh sirius QF J1

For each statement, three processes in turn (one `duckdb` process each, config `configs/sirius_vech.yaml`,
`memory_limit='16GB'`, database read-only). Each process pins `reviews_v` and `images_main` on the GPU (not
timed), runs three untimed warm-up statements (the J2 join once, the QJ join twice, the J1 join twice; they
pay the GPU's first use and build the quantized codes of both embedding columns), and then runs the statement
four times. The value of a process is the best of runs 2 to 4; the statement's time is the median over the three
processes. The statements are `queries/*.sql` as written; J4 is `queries_duckdb/j4.sql`, which is
`queries/j4.sql` with J2's WITH clause written out. Prints one JSON line per process (runs, best, exit code,
count of CPU-fallback lines in the Sirius log, which should be 0) and a table; appends to
`$RESULTS_DIR/vech_sirius.jsonl`. About 25 minutes for the 24 processes on the paper's machine.

**DuckDB 2.0:**

    scripts/run_vech.sh duckdb

One DuckDB v2.0.0 CLI process per measurement: `vech_rg8k.db` attached read-only with `ROW_GROUP_SIZE 8192`,
`threads=$THREADS` (24), `memory_limit='64GB'`, an untimed warm-up that reads every column the statements use,
then the timed runs; the value is the fastest run. Which SQL is timed for each bar:

| Statement | DuckDB SQL | Runs | Value |
|---|---|---|---|
| QF | `queries_duckdb/qf_rewrite.sql` | 2 | measured |
| QJ, QE | `queries/qj.sql`, `queries/qe.sql` | 2 | measured |
| J1 | `queries_duckdb/j1_rewrite_s1.sql` (2), `j1_rewrite_s2.sql` (1) | 3 | estimated |
| J2 | `queries_duckdb/j2_rewrite.sql` | 2 | measured |
| J3 | `queries_duckdb/j3_s1.sql` (2), `j3_s2.sql` (1) | 3 | estimated |
| J4 | `queries_duckdb/j4.sql` | 2 | measured |
| QB | `queries/qb.sql` | 1 run in each of 2 processes | measured |

QF, J1 and J2 are timed in a rewritten form that returns the same answer and that DuckDB 2.0 runs 4-6x faster
than the statement as written: for QF and J1 the similarity is the only join condition and the `<>` moves into
the aggregate's FILTER; for J2 the top-1 per probe row is a `max()` grouped by the probe key. J1 and J3 would
take hours, so they are estimated: the probe side is sampled to `key % 100 < 1` and `< 2`, and a straight line
through the two (probe rows, seconds) points is evaluated at the full probe side (J1: 1,958 / 3,933 / 196,824
probe rows; J3: 906 / 1,806 / 94,357). On QB, whose full time was also measured, the same fit was 9.7 % below the
measurement, so the estimates are good to about 10 %. Prints one JSON line per process and a table; appends to
`$RESULTS_DIR/vech_duckdb.jsonl`. Roughly 75 minutes on the paper's machine (sum of the measured runs and
warm-ups; QB alone is about 31 minutes).

**Expected answers** (as measured; ties at the similarity threshold or at rank k can move a few rows between
runs): QF 7 reviews / 11 pairs; QE `Customer#000041550` 17, `#000103518` 17, `#000010486` 14,
`#000010986` 13, `#000085050` 13; J1 809,628 pairs (Sirius); J2 14,346 / 0.7685 / 1,212; J3 375,021 (Sirius); J4 100 rows; QB 76,856.
QJ's brand counts differ by a few between runs on both systems because of duplicate embeddings.

**Paper values (Figure 11, seconds):** Sirius QF 0.070, QJ 0.179, QE 0.133, J1 1.371, J2 0.103, J3 6.656,
J4 0.327, QB 1.852; DuckDB 2.0 QF 153.4, QJ 302.2, QE 185.3, J1 3,615 (est.), J2 15.4, J3 17,161 (est.), J4 15.8,
QB 933.6.

## Limitations

1. **The drivers have not been re-run as a set.** They are the scripts behind the paper's
   numbers, restructured to take their paths from `scripts/config.sh`, and checked for
   syntax. Expect to fix small path or environment issues on first use.
2. **The measurements were taken over several builds of this branch**, the last of which
   is commit `41a7dc4e`. The later builds changed the exact join's choice between FP16
   and INT8 vectors and two steps of the partitioned join; a full re-measurement on
   `41a7dc4e` has not been done, so individual times may differ by more than run-to-run
   variation.
3. **Some DuckDB values are projected.** Where a run exceeded the time limit, DuckDB was
   timed on a sample of the probe rows and scaled; the paper marks these values, and the
   drivers reproduce the sampled runs.
4. **Two bars of Figure 10(a) need a patch.** The FP16 and INT8 "separate filter" bars use
   a switch that is not part of the engine; it is in `patches/` and has not been compiled
   on `41a7dc4e`. `run_kernel_design.sh --fused-only` reproduces the other bars without it.
5. **The exact join is exact up to FP32 rounding.** At 1M probe rows, 2 probe rows receive
   a different 10th neighbour than a float64 ranking gives, at a relative distance gap
   below 2^-24.

`MEASUREMENT_NOTES.md` records, per experiment, which build and which protocol produced
each value.
