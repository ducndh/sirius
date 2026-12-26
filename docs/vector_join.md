# Vector joins (`sirius_knn_join`)

`sirius_knn_join(probe_table, probe_column, corpus_table, corpus_column, ...)` joins each probe
row to its nearest corpus rows by vector distance and returns `left_id`, `right_id` and `distance`
(`similarity` for `metric => 'ip'`, and for cosine unless `output_type => 'distance'`). Top-k
(`k => n`) and threshold (`join_mode => 'threshold', eps => d`) joins, L2, inner product and
cosine, exact or approximate over a k-means clustering (`search_mode => 'approx', clustering =>
..., n_probes => ...`), with the probe and corpus pinned or read by the engine's scan
(`probe_source`, `build_source => 'scan'`). A corpus larger than memory is covered in
[vector_join_disk_tier.md](vector_join_disk_tier.md).

## Terms

The words the docs, the log lines and the code's comments use:

- **Probe**, **corpus**: the two sides. Each probe row (`left_id`) gets its nearest corpus rows
  (`right_id`).
- **Batch**: a table of rows the engine holds on one tier (device, host pool or disk) and moves
  between tiers as a whole.
- **Chunk**: the vectors of one batch as the join reads them, brought to the device together. Cluster
  lists are cut into chunks of a fixed number of rows instead.
- **Block**: the probe rows one search takes at once, sized to the device. Each block reads the
  corpus chunks it needs once or twice, however many batches its rows come from.
- **Piece**: the part of something too large to handle at once that is handled at once: a block's
  rows from one probe chunk, or the pairs a settle scores together.
- **Slice**: one cluster's rows within one chunk, searched against the block's rows routed to that
  cluster.
- **Sweep**: one pass of a block over chunks. Sweep 0 searches each row's nearest cluster, which
  gives the row its first bound; sweep 1 searches the row's other clusters under that bound.
- **Bound**: the distance past which a pair cannot be in the answer: eps in a threshold join, the
  k-th nearest so far in a top-k join.
- **General mode**: the corpus stored in half precision with each row's rounding error, so that a
  distance is known to within an interval. **FP32 tier**: the corpus stored as it is.
- **Settle**: the general mode's last step, which reads the FP32 rows of the pairs whose intervals
  leave them undecided and decides those pairs.
- **Cluster-ordered mode**: the general mode of a self-join whose probe blocks are the corpus's own
  half-precision rows, in cluster order, each row carrying the ids of the clusters it is routed to.
  A block then reads only the chunks near its rows. `sirius_knn_join` picks it when the corpus's
  FP32 bytes exceed the GPU memory limit; `SIRIUS_VSS_HALF_ROUTES=1` or `0` decides instead.

## Reported distances

By default, an approximate top-k or threshold L2 join over a scanned corpus (`build_source => 'scan'`, a
clustering, no `cluster_column`) stores the corpus in half precision with each row's rounding
error, and the neighbours it returns are those of the FP32 rows, up to ties at the k-th distance.
Which of several equally distant rows is kept can differ from run to run, and between builds and
library versions.
A pair whose FP32 rows the join reads back reports its FP32 distance. Any other pair reports a
distance computed from half-precision copies: in a top-k join between the two rows' copies, in a
threshold join from the FP32 probe row to the corpus row's copy (between the two copies in a
self-join whose corpus is larger than the GPU memory limit). In a top-k join, which pairs are read
back depends on when
the join prunes its log of undecided pairs, which follows the order the corpus batches arrive in,
so the same pair can report either distance from one run to the next. A reported distance can
differ from the FP32 distance by up to the two rows' rounding errors |x - half(x)|: at most 3.5e-4 of the distance on generic (rotated) FP32 data
in the measurements. That figure holds only while a row's rounding error is small against the
distance to its neighbours. On rows far from the origin and close to each other it is not: a
4-row table at norm about 4e4 reported 0.0 for true distances of 0.10, 0.90 and 2.10, and an
`ORDER BY distance` then orders by the reported values. The neighbours are still those of the
FP32 rows. `SIRIUS_VSS_HALF_EXACT_DISTANCES=1` reports FP32 distances instead, at the cost of
reading the FP32 rows of every reported pair at the end of each probe block (measured on 32.2M
rows on a SATA drive: 4,660 s against 2,983 s).
`SIRIUS_VSS_TIER_HALF=0` keeps the corpus in FP32. Every other
join (inner product, cosine, a best-match threshold join, a pinned corpus) computes its distances
from the FP32 rows.

## Threshold joins near eps

An L2 threshold join keeps a pair when `sqrtf` of its FP32 squared distance, summed the way the
FP32 re-score sums it, is at most eps, whichever search finds the pair. A cosine threshold join
applies the same test to the rows normalized in FP32: a pair is in when that sum over the two unit
rows is at most fl(2 eps), and its distance is half the sum.
This holds for the exact search, for a clustered search that probes every cluster,
and for lists built with `metric => 'cosine'` at any probe count. A clustered search over rows
as stored that probes fewer clusters ranks by 1 - q.x / (|q| |x|) from a GEMM instead, which near
eps can keep or drop a pair the exact join decides the other way: on 1M x 768 rows at eps 0.091
its self-join returned between 1,156 and 1,163 more pairs than the rule's 705,797,865, a
different number on each of four runs.

A zero row has no cosine distance. Every search that normalizes the rows refuses it with an
error naming the zero rows, and so does building lists with `metric => 'cosine'`. The clustered
search over rows as stored that probes fewer clusters leaves the zero row's pairs out instead.
In DuckDB both `array_cosine_distance` and `array_cosine_similarity` are NaN for a zero vector, and
NaN compares above every number: `array_cosine_distance(a, b) <= 0.1` is false for it, but
`array_cosine_similarity(a, b) >= 0.9` is true, and it comes first in a descending order by
similarity. A plain-SQL join the search refuses is answered by DuckDB, by those rules. Only the
clustered search that probes fewer clusters differs from them, in the similarity forms: it returns
no pair of a zero row.

## Clusters built by the statement

Without `clustering =>`, an approximate join over a scanned corpus (`vector_join_clusters = n`,
or `n_clusters => n`) fits n centroids when the statement starts, on rows sampled across the
corpus, and builds its lists inside the statement. Lists that fit on the device or in the engine's
host pool (FP16 lists take about 2 x rows x dimensions bytes) are built there after the scan;
larger ones are built by the engine's label, sort and merge pipeline, which spills to the disk
tier. One `[vecjoin-plan] placement:` line says which, and the fit's time is a
`[vecjoin-phase] statement fit` line. A corpus whose lists cannot be built either way (its width
is not a multiple of 16) is searched without them, every probe row against every corpus row. That search
logs a WARNING and a `[vecjoin-lists]` line on stderr with the reason, the distance evaluations it
will do and the time they take at the planner's brute-force rate for the GPU. Past
`SIRIUS_VSS_UNCLUSTERED_SECONDS` (default 900) the statement fails instead, and the error names
the two ways out: fit centroids first (`sirius_kmeans_fit`) and pass them as
`clustering => '<name>'`, or give the host pool room for the lists
(`sirius.memory.host.capacity_bytes`). `SIRIUS_VSS_UNCLUSTERED_FALLBACK=1` searches without the
lists past the limit. An exact join over a scanned corpus may also build a single list of codes;
when that build fails it runs by brute force, its own plan, at any size.
