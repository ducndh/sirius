# Vector Joins in a GPU SQL Engine: supplemental material and artifact

This folder accompanies the PVLDB submission "Vector Joins in a GPU SQL Engine".
The vector join is implemented in this repository (a fork of
[sirius-db/sirius](https://github.com/sirius-db/sirius)). Commit `41a7dc4e` of this
branch is the engine version the paper describes. The measurements in the paper were
taken on builds of this branch up to that commit, not all on one binary;
`REPRODUCE.md` names the build behind each experiment. The commits that add this
folder change no engine source file.

## Contents

| Path | What it is |
|---|---|
| `supplement.pdf` | Supplemental material: the eight Vec-H statements of Section 6.5 and the proof that the join over quantized vectors returns the exact answer (Section 3.4). |
| `queries/` | The eight Vec-H statements as SQL files, as run on Sirius. |
| `queries_duckdb/` | The forms DuckDB ran where they differ: equivalent rewrites of QF, J1 and J2, and the sampled variants behind the projected bars. |
| `results/paper_numbers.md` | The measured values behind the figures and tables of Section 6. |
| `REPRODUCE.md` | One section per experiment of Section 6: the command, what it prints, and how long it takes. Ends with the limitations. |
| `MEASUREMENT_NOTES.md` | Per experiment, which build and which protocol produced each value. |
| `scripts/`, `configs/` | Drivers for every experiment and baseline, dataset staging, and the Sirius configurations of the runs. |
| `patches/` | A switch used only for two bars of Figure 10(a) (the filter as a separate step on quantized vectors); it is not part of the engine. |

The drivers were assembled from the scripts that produced the paper's numbers and have
been checked for syntax only; see the limitations in `REPRODUCE.md`.

## Where the code is

| Part of the paper | Source |
|---|---|
| Join kernel, fused per-row threshold filter (Section 3.3) | `src/cuda/vss/`, `src/vss/` |
| Quantized vectors and the widened threshold (Section 3.4) | `src/vss/`, tests in `test/cpp/vss/` |
| Exact join and bound tightening (Section 4) | `src/op/sirius_physical_vector_topk_join.cpp`, `src/op/sirius_physical_vector_join_stream.cpp` |
| Partitioned join and its cost model (Section 5.2) | `src/vss/kmeans_functions.cpp`, `src/vss/access_path_cost.hpp` |
| SQL integration and plan rewrite (Section 3.2) | `src/vss/vector_join_rewrite.cpp`, `src/planner/sirius_plan_vector_*.cpp`, `src/sirius_extension.cpp` |
| Tests | `test/cpp/integration/test_gpu_execution_vector_*.cpp`, `test/cpp/vss/` |

## Building

Follow `docs/building.md` at the repository root (`pixi run make` builds Sirius and the
DuckDB extension). Build for the GPU you run on. The paper's machine is an NVIDIA RTX
A5000 (24 GB, capped at 200 W) with an AMD Ryzen Threadripper PRO 3975WX and 240 GB of
host memory; the libraries are cuVS 26.08 and DuckDB 2.0.

## Interface: names in the paper and names in this commit

The paper presents the interface in a simplified form. The native SQL interface is
the same in the paper and in the engine. The table function and the settings carry
different names in this commit:

| Paper (Section 3.2, Table 3, Section 5.2) | This commit |
|---|---|
| `sirius_vector_join(left_table, left_column, right_table, right_column, ...)` | `sirius_knn_join(...)` with the same four positional arguments |
| `k`, `eps`, `metric`, `join_mode`, `search_mode` | same names |
| `SET vector_join_search_mode = 'approx'` | `SET vector_join_probes = c` with `c > 0` makes a join written in SQL approximate; `c = 0` (default) is the exact join |
| quality parameter α, with n_p = ceil(α · sqrt(C)) | the value `c` of `vector_join_probes`, when Sirius chooses the number of partitions |
| `n_partitions` | `n_clusters` in the table function, `SET vector_join_clusters` in SQL; the probe setting then counts partitions directly |
| `n_probes` | `n_probes` in the table function, `SET vector_join_probes` in SQL |
| `partition_function => 'kmeans'` | k-means is the only partition function; there is no argument |
| `algorithm => 'index'`, `index =>` | `search_mode => 'index'` in the table function |

The setting descriptions are in `src/sirius_extension.cpp` (search for
`vector_join_probes`).

## Running a vector join

Sirius is a DuckDB extension. With the extension loaded and `SET gpu_execution = true`,
a join written in plain SQL is recognized and run by the vector join operator:

```sql
-- per-row top-k
SELECT p.id, n.id, n.d
FROM probe p, LATERAL (
  SELECT c.id, array_distance(p.vec, c.vec) AS d
  FROM corpus c ORDER BY d LIMIT 10) n;

-- threshold
SELECT p.id, c.id FROM probe p JOIN corpus c
  ON array_distance(p.vec, c.vec) <= 0.5;

-- global top-k
SELECT p.id, c.id, array_distance(p.vec, c.vec) AS d
FROM probe p, corpus c ORDER BY d LIMIT 100;

-- the same per-row top-k join, approximate (partitioned join)
SET vector_join_probes = 1;
```

More forms, including the table function, are exercised in
`test/cpp/integration/test_gpu_execution_vector_join_sql_rewrite.cpp`.

## Datasets (Table 5 of the paper)

| Dataset | Source |
|---|---|
| 3-large-1024, 3-large-3072 | DBpedia entities embedded with OpenAI text-embedding-3-large, as published by Qdrant |
| MS MARCO-1M, MS MARCO-10M | MS MARCO v2.1 passages embedded with Cohere embed-v3, as published by Cohere; the first 1M or 10M rows are the build table and the probe rows come from the rest |
| OpenAI C4 | the 5M x 1,536 dataset of VectorDBBench, with its published queries |
| Vec-H reviews and images | the Vec-H benchmark of the MaxVec authors |

All vectors are FP32. DuckDB tables are written with 8,192-row row groups.

## Experiments (Section 6)

| Experiment | What to run |
|---|---|
| 6.2 Exact join (Figures 4-6) | per-row top-10 join, L2, default settings; baselines: Faiss flat search with MKL and DuckDB 2.0, both on 24 cores |
| 6.3 Approximate join (Figures 7-9, Table 6) | the same join with `vector_join_probes` raised until recall@10 against the exact answer reaches the target; baselines: an IVF-SQ index over the parameter grid of cuVS Bench (1,024 to 32,768 lists; 1 to 1,000 lists probed), reporting the grid point with the lowest build plus search time that reaches the recall, and DuckDB's HNSW index join |
| 6.3 Limited GPU memory (Figure 9) | the same join with Sirius's GPU memory pool limited to 8, 4 and 2 GB |
| 6.4 Join kernel design (Figure 10) | the exact join on 3-large-1024 (100k probe rows, 900k build rows, k = 10) |
| 6.5 Complex SQL queries (Figure 11) | the statements in `queries/` on Vec-H |

Sirius and the exact-search libraries are run three times and the median is reported;
an index join is reported by its fastest run after a warm-up. All runs are hot: every
system starts with the data in host memory.
