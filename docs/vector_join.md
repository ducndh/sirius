# Vector joins (`sirius_knn_join`)

`sirius_knn_join(probe_table, probe_column, corpus_table, corpus_column, ...)` joins each probe
row to its nearest corpus rows by vector distance and returns `left_id`, `right_id` and `distance`
(`similarity` for `metric => 'ip'`, and for cosine unless `output_type => 'distance'`). Top-k
(`k => n`) and threshold (`join_mode => 'threshold', eps => d`) joins, L2, inner product and
cosine, exact or approximate over a k-means clustering (`search_mode => 'approx', clustering =>
..., n_probes => ...`), with the probe and corpus pinned or read by the engine's scan
(`probe_source`, `build_source => 'scan'`). A corpus larger than memory is covered in
[vector_join_disk_tier.md](vector_join_disk_tier.md).

## Reported distances

By default, an approximate top-k L2 join over a scanned corpus (`build_source => 'scan'`, a
clustering, no `cluster_column`) stores the corpus in half precision with each row's rounding
error, and the neighbours it returns are those of the FP32 rows, up to ties at the k-th distance.
The `distance` it reports is to the corpus row's half-precision copy (and from the probe row's
own copy where the block reads one), so it can differ from the FP32 distance by up to the two
rows' rounding errors |x - half(x)|: at most 3.5e-4 of the distance on generic (rotated) FP32 data
in our measurements. `SIRIUS_VSS_HALF_EXACT_DISTANCES=1` reports FP32 distances instead, at the
cost of reading the FP32 rows of every reported pair at the end of each probe block.
`SIRIUS_VSS_TIER_HALF=0` (or `SIRIUS_VSS_PRESET=fp32-tier`) keeps the corpus in FP32. Every other
join (threshold, inner product, cosine, a pinned corpus) computes its distances from the FP32
rows.
