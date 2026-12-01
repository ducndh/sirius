# Measured values behind Section 6

Times are in seconds. An asterisk marks a value projected from a smaller probe side
because the run exceeded the time limit.

## Table 6 / Figure 7: build and probe time, MS MARCO-10M, recall >= 0.90

| Method | 10k probe rows (build / probe) | 1M (build / probe) | 10M (build / probe) |
|---|---|---|---|
| Partitioned join | 3.3 / 0.27 | 4.8 / 8.9 | 6.6 / 56.3 |
| Exact join | 3.2 / 1.9 | 3.2 / 190 | 3.2 / 1,787 |
| INLJ (IVF-SQ) | 6.6 / 4.1 | 101 / 141 | 101 / 696 |
| INLJ (DuckDB HNSW) | 627 / 7.9 | 627 / 770* | 627 / 7,700* |

## Figure 8: total time vs recall, MS MARCO-10M, 1M probe rows

| Recall | Partitioned join | INLJ (IVF-SQ) |
|---|---|---|
| 0.90 | 13.68 | 241.8 |
| 0.95 | 16.92 | 594.6 |
| 0.97 | 18.37 | 658.9 |
| 0.98 | 21.07 | 1,208.3 |
| 0.99 | 24.87 | not reached within 30 minutes |
| 0.995 | 34.64 | not reached by the grid |

## Figure 9: limited GPU memory, MS MARCO-10M, 1M probe rows, recall >= 0.90

| GPU memory | Partitioned join | INLJ (IVF-SQ) |
|---|---|---|
| full (24 GB) | 13.68 | 241.8 |
| 8 GB | 13.07 | out of GPU memory |
| 4 GB | 14.95 | out of GPU memory |
| 2 GB | 24.12 | out of GPU memory |

The exact join takes 193-202 s under every limit.

## Figure 10(a): join kernel design, 3-large-1024, 100k probe rows, k = 10

| Kernel | Join time | Speedup |
|---|---|---|
| Existing top-k kernel (FP32) | 19.13 | 1.0x |
| FP32, separate filter | 19.23 | 1.0x |
| FP16, separate filter | 3.60 | 5.3x |
| INT8, separate filter | 3.06 | 6.2x |
| FP16, fused filter | 2.66 | 7.2x |
| INT8, fused filter | 1.97 | 9.7x |

## Figure 11: Vec-H, Sirius and DuckDB

| Query | Sirius | DuckDB 2.0 |
|---|---|---|
| QF | 0.070 | 153.4 |
| QJ | 0.179 | 302.2 |
| QE | 0.133 | 185.3 |
| J1 | 1.371 | 3,615* |
| J2 | 0.103 | 15.4 |
| J3 | 6.656 | 17,161* |
| J4 | 0.327 | 15.8 |
| QB | 1.852 | 933.6 |
