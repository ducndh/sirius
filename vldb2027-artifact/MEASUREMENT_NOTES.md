# Measurement notes

Details of how each number in the paper was measured, kept for anyone who compares a
re-run with the paper cell by cell. `REPRODUCE.md` has the short version under
"Limitations"; nothing here is needed to run the drivers.

## All experiments
1. None of these scripts has been run in this form. They are restructured copies of the scripts that
   produced the paper's numbers, checked with `bash -n` and `python3 -m py_compile` only. Statement texts,
   settings and parameters were copied from those scripts and their logs; paths were replaced by the
   variables of `scripts/config.sh`.
2. No number in the paper was measured on a binary built from commit `41a7dc4e` itself. The Sirius values
   come from earlier builds of this branch (named per experiment below); `41a7dc4e` is the last of them plus
   the exact join's choice between FP16 and INT8 codes. Whether `41a7dc4e` reproduces each value within
   run-to-run variation has not been checked.
3. `scripts/build.sh` follows the build of the original runs (pixi 0.78, `cmake --preset release`, mold
   linker, CUDA architecture of the local GPU); it has not been run in this form.
4. The drivers start the Sirius shell with `-no-agent`, as the original runs did; they do not issue
   `SET gpu_execution = true` except in the Vec-H driver (it is on by default at this commit).
5. Software versions that the scripts do not pin: RMM and CuPy versions, the `vss` extension version, the
   GPU driver (580.159.03 in the runs). The GPU ran at a 200 W power limit (the card's default is 230 W).

## 6.2 Exact join
1. Sirius builds behind each value: Figure 4 at 1 to 10k probe rows, Figure 5, Figure 6(a) and k = 10 and
   100 of Figure 6(b) were measured on build `1053166a`; Figure 4 at 100k and 1M probe rows and k = 1 of
   Figure 6(b) on the build that became `41a7dc4e`; k = 1,000 on a build between the two that differs from
   `1053166a` only on the k >= 128 path. On `1053166a` an exact join that built its codes in the statement
   always built FP16 codes; `run_exact.sh` forces FP16 there with `SIRIUS_VSS_EXACT_CODES=float16`, a switch
   that did not exist on that build.
2. `run_exact.sh` reproduces each cell with the procedure of its paper value (forced FP16 or INT8 codes,
   one-shot or warm value, warm-up form), so the procedure differs between cells. Running every cell with
   the engine's own choice (`--codes cost`) is what the 100k / 1M / k = 1 points did; for the other cells
   that run has been done only on MS MARCO, not on 3-large-1024 or C4.
3. The 3-large and C4 Sirius runs used a host memory pool of 100 GB (`configs/sirius.yaml` has 110 GB);
   not expected to matter, not checked. The C4 warm-up self-join passed `probe_source => 'scan'`; the
   driver's warm-up does not.
4. Staging: the Sirius 3-large files were originally written by DuckDB 1.5.4 SQL (`list_transform`) from a
   parquet file of FP32 unit rows; `stage_3large.py` computes the same values in numpy. The two were not
   compared bit for bit. In the original 1,024-d build table the rows were stored in blocks out of id
   order (a side effect of DuckDB's parallel insert); `stage_3large.py` writes id order, which is the
   order of the INT8 values in the paper.
5. Staging of the DuckDB MS MARCO files: the paper's 1M file was written by the DuckDB 1.5.4 CLI from
   parquet, the 10M file by python-duckdb inserts of 200,000 rows, the 3M file by a single-threaded copy of
   the 10M file. `stage_marco.py` writes all three as single-threaded copies of `marco.duckdb`; the
   row-group counts may differ from the paper's files (124, 367 and 1,250 row groups).
6. DuckDB values from samples: MS MARCO-3M and -10M from 3,000 probe rows, 3-large-1024 from 10,000,
   3-large-3072 from 4,000, MS MARCO-1M at 100k and 1M probe rows projected from the 10k run. The time per
   probe row grows with the probe count on 3-large, C4 and MS MARCO-10M (cause not found), so the scaled
   values depend on the sample size (3-large-3072: 6.1 % between the 2,000 and 4,000 samples). The command
   of the 10M 3,000-row run and of the full 10k-row run at k = 1,000 was not found in the recorded scripts;
   `run_exact.sh` runs both as described in the results.
7. Faiss-CPU: the 3-large-1024 value was taken from an earlier run of the same configuration whose script
   was not re-checked; the warm-up was 1,000 probe rows on 3-large and 10 on C4 (`--warmup`). Across
   sessions the MS MARCO-1M 10k value ranged from 17.2 to 20.8 s.

## 6.3 Approximate join
1. Nothing in this section was executed. Every script is a restructured copy of the drivers that produced the numbers; none has run in this form.
2. Builds: the Figure 8 cells and the full-GPU points were measured on the paper build plus the first version of the two probe-block / list-build patches; the Figure 7 10k / 10M points, the Figure 9 caps and the exact joins under caps on the second version; the exact join at 10M probe rows (1,787 s) on the paper build without them. Commit 41a7dc4e is the second version plus the exact join's code picker (formatter whitespace aside). The approximate plans are described as unchanged between versions, but no number in this section was measured on a binary built from 41a7dc4e itself.
3. "The cost model's partition count" (N 256 at 10k, 2048 at 1M, 4096 at 10M probe rows): the runs pass N explicitly to `sirius_kmeans_fit`; whether Sirius's own choice at 41a7dc4e (`vector_join_clusters = 0`) gives the same N was not checked. The plain-SQL form with `SET vector_join_probes` was not used for these numbers; the runs used the table functions `pin_table`, `sirius_kmeans_fit`, `sirius_kmeans_build_lists` (storage int8, tier auto) and `sirius_knn_join(..., search_mode => 'approx', clustering => 'c', n_probes => n)`, with `SIRIUS_VSS_BUILD_IN_QUERY=0`.
4. Sirius's recall at 10k and 1M probe rows is scored against Sirius's own exact join answer (process 1 of an exact run); the baselines are scored against a float64 re-ranked answer. They differ only at rank-10 near-ties per the logs, but the paper's text says "against the exact answer" for both.
5. Staging differs from the original in form: the original built the FP16 arrays from an intermediate FP32 file and appended `probe_s10k`, `probe10m` and `probe_samp` in later steps (and `probe_s10k` was first written through a connection without the 40,960 row-group setting, then the file was re-laid out). `stage_approx.py` writes all tables in one pass with the 40,960-row groups and 200k-row inserts; the row-group layout of `probe_s10k` in the measured file is not known. The k-means training sample depends on the build table's layout, which is reproduced.
6. The 10M sample truth was computed by a C++ program (cuVS brute force FP32, top-32 per 1M-row chunk, float64 re-rank of all candidates); `ground_truth.py samples` is a Python port of it, not the original.
7. The exact join at 10M probe rows: the log says "the join is the COPY export"; `--later 0` times the export statement as the join. Not confirmed that no separate timed join ran.
8. IVF-SQ at 10k probe rows (Table 6: 6.6 + 4.1 s) is the screen pass (one timed pass after a 1,000-row warm-up); at 1M it is the confirmed winner (one pass after a 50k-row warm-up); at 10M the only build point run on the 10M rows is 16384:256:20 (fastest of 2 passes). The three probe sizes use different timing protocols, as in the paper's runs.
9. The original IVF-SQ runner also wrapped the memory resource in an RMM statistics adaptor (peak bytes only); dropped here. Its search chunk ladder on out-of-memory is kept.
10. Times above are inferred from logs, not measured end to end.
11. Software versions not pinned by these scripts: cuVS / cuvs-bench 26.08.01, RMM and CuPy versions, DuckDB 2.0.0 + vss version, python-duckdb 2.0.0 for staging. The paper's machine ran the GPU at a 200 W power limit.

## 6.4 Join kernel design
1. The Sirius bars were measured on an earlier build of this branch (`1053166a`, plus the
   switch patch), not on `41a7dc4e`. The later commits (exact-join code choice, list-build
   and probe-block changes) were not re-measured for Figure 10a; times at `41a7dc4e` may differ.
2. The patch applies cleanly (`git apply --check`) to `41a7dc4e`; it was not compiled or
   run there.
3. The INT8 separate-filter bar (3.06 s) came from a different machine of the same model
   and power limit as the other five bars; on that machine the three shared cells ran
   1.5-2.5% faster.
4. The FP32, FP16-separate and FP16-fused bars ran on table `corpus` as DuckDB stored it
   when created with `CREATE TABLE ... AS SELECT ... WHERE id NOT IN (...)`, which was not
   in id order (blocks of about 28.5k rows permuted). That order is a side effect of
   DuckDB's parallel insert and is not reproducible exactly; FP16 is insensitive to it
   (2.656 s in id order vs 2.661 s), INT8 is not (2.43 s on that table vs 1.97 s in id
   order), which is why both INT8 bars use `corpus_published`.
5. The Sirius config of those runs differed from `configs/sirius.yaml` only in
   `memory.host.capacity_bytes` (140000000000 instead of 110000000000); not expected to
   matter for a 3.7 GB corpus, not checked.
6. The row-count statement after the timed joins is an addition: the original runs
   checked the answer by exporting it in the first repetition.
7. The exact cuVS version was 26.08.01 (conda, rapidsai channel); the CuPy version was
   not recorded.

## 6.5 Complex SQL queries
1. The Sirius times in Figure 11 were measured on an earlier build of the branch (`1053166a`), not on `41a7dc4e`.
   Whether `41a7dc4e` gives the same times, and whether its warm-up still builds and keeps the quantized codes
   that the timed runs reuse, has not been checked.
2. The Sirius runs did not issue `SET gpu_execution = true`; the setting is on by default in this commit, and the
   driver sets it explicitly. Not run with the explicit SET.
3. The DuckDB bars for QF, J1 and J2 (the rewritten forms) were measured on a different database file than the
   other five: one written by DuckDB 2.0 with storage version v1.5.0 and 8,192-row groups. The command that wrote
   that file is not recorded, so the driver uses `vech_rg8k.db` for all eight. QF as written took 628.9 s on the
   v1.5.0-format file and 627.3 s on `vech_rg8k.db`; the rewritten forms were not timed on `vech_rg8k.db`.
4. The rewritten forms' warm-up read only reviews_v, images_main, lineitem, partsupp and supplier and did not set
   `max_temp_directory_size`; the driver uses the longer warm-up of the other five statements for all eight.
5. Per-statement time caps differed in the original runs (QF 3,600 s, QB 4,000 s, others 7,200 s); the driver
   uses 7,200 s for all.
6. The Vec-H archive was downloaded in six parallel byte ranges and checked only by its size
   (7,080,542,903 bytes); the driver downloads it in one request with the same size check. No checksum is recorded.
7. The time to write `vech.db` with the Sirius build's shell, and its size, are not recorded.
8. In 3 of the 24 Sirius processes (process 1 of QF, QJ and QE) the original log check counted one CPU-fallback
   line; the times and answers of those processes match the others. The cause was not investigated.
9. Nothing here was executed: only `bash -n` and `python3 -m py_compile`. The statement texts the drivers send
    were checked (whitespace-normalized) against the statements of the original runs: all eight Sirius statements,
    the three warm-up statements and the seven files in `queries_duckdb/` are identical.
