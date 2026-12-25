/*
 * Copyright 2026, Sirius Contributors.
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

#pragma once

#include "cuda/vss/cudf_raft_interop.hpp"
#include "vss/fit_defaults.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>

#include <raft/core/device_resources.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <cuvs/distance/distance.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace sirius::vss {

/**
 * @brief Knobs that describe a clustering, i.e. the centroids themselves.
 *
 * Separated from @ref assignment_spec because these are amortizable: one trained set of
 * centroids can serve many joins, while an assignment is per-query. Nothing today reuses a
 * clustering across queries, but keeping the two apart is what makes that possible without
 * moving every field.
 */
struct clustering_spec {
  /// Number of centroids. 0 selects @ref resolve_n_clusters's sqrt(n_rows) default.
  std::int64_t n_clusters{0};
  /// Rows to train on. 0 selects @ref resolve_train_rows's default. Fewer rows means a
  /// faster fit against looser centroids; the whole dataset is the other extreme.
  std::int64_t train_rows{0};
  /// Balanced k-means iterations.
  std::int32_t n_iters{default_fit_iterations};
  /// Offsets the training sample so a re-fit under the same spec is reproducible while
  /// different seeds draw different rows.
  std::uint64_t seed{0};
  /// Must be a metric balanced k-means supports, and must match the metric the join that
  /// consumes these centroids uses. Both values @ref ann_distance_type_from_metric returns
  /// qualify, and both are true-distance rather than squared, which is what lets
  /// @ref assignment_spec::radius_factor be read as a plain distance ratio.
  cuvs::distance::DistanceType metric{cuvs::distance::DistanceType::L2SqrtExpanded};
  /// Take the table's rows themselves as the centroids, row i as cluster i, with no training:
  /// centroids kept in a table come back exactly (n_clusters and train_rows are then ignored).
  bool rows_are_centroids{false};
};

/**
 * @brief Knobs that describe how rows attach to an existing set of centroids.
 *
 * Applies unchanged to either side of a join: on the build side more than one cluster per row
 * is replication (a row is findable from more entry points), on the probe side it is a wider
 * search. The mechanism is identical, which is why there is one spec and not two.
 */
struct assignment_spec {
  /// Clusters per row when @ref radius_factor is 0.
  std::int64_t n_probes{1};
  /// When > 0, a row takes every candidate centroid within (1 + radius_factor) times its
  /// distance to the nearest one, instead of a fixed count. Relative rather than absolute so
  /// one value means the same thing across datasets, dimensionalities and metrics.
  double radius_factor{0.0};
  /// Upper bound on clusters per row under @ref radius_factor, which also fixes how deep the
  /// candidate search runs. 0 falls back to @ref n_probes. Ignored when radius_factor is 0.
  std::int64_t max_probes{0};
};

/**
 * @brief Which clusters each vector belongs to, as a ragged edge list.
 *
 * One row per (vector, cluster) pair, so a vector appears once under a 1:1 assignment and
 * several times when it takes multiple clusters. Deliberately not a per-row cluster id
 * column: the edge-list shape is the same whether the assignment came from a fixed count or
 * a radius, and it is what the join, the partitioner and the SQL surface all consume.
 *
 * All three columns have equal length and are positionally aligned. Ordered by @c row_ids,
 * and within a row by increasing @c distances.
 */
struct cluster_assignment {
  std::unique_ptr<cudf::column> row_ids;      ///< INT64 row id in the source table's row space.
  std::unique_ptr<cudf::column> cluster_ids;  ///< INT32 centroid index, in centroid row order.
  std::unique_ptr<cudf::column> distances;  ///< FLOAT32 distance from the vector to that centroid.
};

/// Requested count, or sqrt(n_rows) when @p requested is 0. Clamped to [1, n_rows].
[[nodiscard]] std::int64_t resolve_n_clusters(std::int64_t requested, std::int64_t n_rows);

/// Requested count, or @ref default_train_rows_per_cluster a cluster when @p requested is 0.
/// Clamped to [n_clusters, n_rows], since balanced k-means cannot place more centroids than it has
/// training rows, and to the vectors of @p dim values one column holds, since the sample is one.
/// Throws when the centroids alone would not fit a column.
[[nodiscard]] std::int64_t resolve_train_rows(std::int64_t requested,
                                              std::int64_t n_rows,
                                              std::int64_t n_clusters,
                                              std::int64_t dim = 1);

/// Rows @c start, @c start + @c stride, ... (@c count of them): the rows @ref sample_vector_rows
/// takes from a @p rows-row column.
struct strided_rows {
  std::int64_t start;
  std::int64_t stride;
  std::int64_t count;
};

[[nodiscard]] strided_rows strided_row_sample(std::int64_t rows,
                                              std::int64_t take,
                                              std::uint64_t seed);

/**
 * @brief A @p take-row sample of a fixed-width FLOAT32 LIST vector column.
 *
 * A strided walk rather than a uniform random draw: @p seed only shifts the starting offset
 * within the first stride. That keeps a fit reproducible and costs no shuffle, but on a column
 * already ordered by something correlated with the vectors the sample is biased, and the
 * remedy is more rows rather than a different seed.
 *
 * Returns a copy of the whole column when @p take covers it. Exposed so a caller streaming a
 * corpus chunk by chunk can shrink each chunk to its share of the training sample and drop the
 * staged chunk before taking the next.
 */
[[nodiscard]] std::unique_ptr<cudf::column> sample_vector_rows(cudf::column_view const& vectors,
                                                               std::int64_t take,
                                                               std::uint64_t seed,
                                                               ::cuda::stream_ref stream,
                                                               rmm::device_async_resource_ref mr);

/**
 * @brief Train balanced k-means centroids over @p chunks.
 *
 * @p chunks are the dataset's vectors held as separate fixed-width FLOAT32 LIST columns (each
 * unsliced, gap-free, width @p dim), in row order -- the same shape the pinned-table and
 * out-of-core paths already hand around, so no caller has to concatenate a whole dataset to
 * cluster it.
 *
 * Only the training sample is resident at once, not the dataset: rows are drawn from every
 * chunk in proportion to its size, so the fit's device footprint is set by
 * @ref clustering_spec::train_rows. The draw is a strided walk, not a uniform random one; on
 * a dataset already ordered by something correlated with the vectors that is a biased sample,
 * and the fix is to raise train_rows rather than to trust the stride.
 *
 * Sampled rows with a NaN or an infinite component, or a norm whose square nears the FP32
 * maximum, are left out: no distance places them.
 *
 * Returns the centroids as a @p dim-wide FLOAT32 LIST column of `n_clusters` rows -- the same
 * representation as a vector column, so the result round-trips through
 * @ref list_column_as_dataset_view and can be handed straight back as a table.
 *
 * The work is enqueued on @p stream and synchronized before returning.
 */
[[nodiscard]] std::unique_ptr<cudf::column> train_centroids(
  std::vector<cudf::column_view> const& chunks,
  std::int64_t dim,
  clustering_spec const& spec,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);

/**
 * @brief The one centroid of a single cluster over the rows of @p chunks (shaped as for
 * @ref train_centroids, every row taken): their mean, which is where k-means' only centroid settles
 * under any metric, in one pass instead of k-means' iterations. A @p dim-wide FLOAT32 LIST column
 * of one row, synchronized on @p stream before returning.
 */
[[nodiscard]] std::unique_ptr<cudf::column> mean_centroid(
  std::vector<cudf::column_view> const& chunks,
  std::int64_t dim,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);

/**
 * @brief Attach every vector in @p vectors to its nearest centroids.
 *
 * This is a brute-force k-NN of the vectors against the centroid matrix, which is cheap
 * because a centroid set is small: the cost is `n_rows * n_clusters * dim`, and n_clusters is
 * the square root of a table, not the table.
 *
 * @p row_id_base is added to every emitted row id, so a caller walking a dataset chunk by
 * chunk passes the rows already consumed and gets dataset-global ids back.
 *
 * @p vectors and @p centroids must share @p dim. @p metric must be the one the centroids were
 * trained under; a mismatch silently assigns rows to the wrong clusters rather than failing.
 *
 * Enqueued on @p res's stream and not synchronized: the returned columns are only readable on
 * the host after the caller syncs. @p res is the caller's because it must outlive that pending
 * work -- a handle destroyed here would free its cuVS workspace while kernels still read it --
 * and because reusing one handle across batches pays its workspace setup once.
 */
[[nodiscard]] cluster_assignment assign_to_centroids(raft::device_resources const& res,
                                                     cudf::column_view const& vectors,
                                                     cudf::column_view const& centroids,
                                                     std::int64_t dim,
                                                     assignment_spec const& spec,
                                                     std::int64_t row_id_base,
                                                     cuvs::distance::DistanceType metric,
                                                     ::cuda::stream_ref stream,
                                                     rmm::device_async_resource_ref mr);

/// The same over a flat row-major matrix, which unlike a list column can hold 2^31 values or more.
[[nodiscard]] cluster_assignment assign_to_centroids(raft::device_resources const& res,
                                                     dataset_matrix_view queries,
                                                     cudf::column_view const& centroids,
                                                     std::int64_t dim,
                                                     assignment_spec const& spec,
                                                     std::int64_t row_id_base,
                                                     cuvs::distance::DistanceType metric,
                                                     ::cuda::stream_ref stream,
                                                     rmm::device_async_resource_ref mr);

/// The @p n_probes nearest centroids of each row, row-major: the nearest first (others by id
/// under L2, cosine and inner product, by distance otherwise). Under L2, cosine
/// and inner product they are ranked as vss::gemm_nearest_ids ranks them (cosine as L2 between
/// unit rows), so a row's centroids depend on the row and the centroids alone, not on the rows
/// routed with it, and the nearest is the one @ref centroid_labeler labels the row with.
/// @p n_probes must be in [1, the number of centroids].
[[nodiscard]] rmm::device_uvector<std::int32_t> nearest_centroid_ids(
  raft::device_resources const& res,
  dataset_matrix_view queries,
  cudf::column_view const& centroids,
  std::int64_t dim,
  std::int64_t n_probes,
  cuvs::distance::DistanceType metric,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);

/// The order of @p centroids as a greedy nearest-neighbour chain under L2: from the centroid
/// farthest from their mean, each next one the nearest not yet taken (the lowest-numbered of
/// equals). Consecutive clusters in this order are near each other, which cluster ids from a fit
/// need not be. Each step takes the nearest not taken among the step's centroid's nearest few,
/// found on the device, and only when all of them are taken scans every centroid not yet taken.
/// Returns the centroids' ids in chain order.
[[nodiscard]] std::vector<std::int32_t> nearness_chain(cudf::column_view const& centroids,
                                                       std::int64_t dim,
                                                       ::cuda::stream_ref stream);

/// The most centroids a plan puts in @ref nearness_chain order: the chain's scans grow about as
/// the square of the centroids (0.3 s at 10,496 and 8 s at 100,000 of 768 components), and past
/// this a plan keeps the fit's order rather than wait for it.
constexpr std::int64_t nearness_chain_max_centroids = 32768;

/// A copy of @p centroids with its rows in @ref nearness_chain order: row i of the copy is
/// centroid order[i].
[[nodiscard]] std::unique_ptr<cudf::column> nearness_ordered_centroids(
  cudf::column_view const& centroids, std::int64_t dim, ::cuda::stream_ref stream);

/// Whether @ref nearest_centroid_ids under @p metric puts first the centroid
/// @ref centroid_labeler labels a row with, so that routing a row also labels it.
[[nodiscard]] bool routes_lead_with_label(cuvs::distance::DistanceType metric);

/// The device memory @ref nearest_centroid_ids takes for @p rows rows against @p centroids
/// centroids of @p dim components, its result included.
[[nodiscard]] std::size_t nearest_centroid_ids_bytes(std::int64_t rows,
                                                     std::int64_t centroids,
                                                     std::int64_t dim,
                                                     std::int64_t n_probes,
                                                     cuvs::distance::DistanceType metric);

/**
 * @brief Each row's nearest centroid, for the many chunks one list build assigns to one clustering.
 *
 * Under L2, for widths the half-precision filter takes and enough centroids to sample, the rows
 * are ranked on the tensor cores instead of by an FP32 GEMM: a row's FP32 distance to the nearest
 * of every 16th centroid bounds its nearest distance, a bounded FP16 filter over all the
 * centroids keeps those that may be within it, and the FP32 distance picks among what passed.
 * The label is the centroid at the smallest FP32 squared distance, the lowest-numbered of equals:
 * the rounding only decides which pairs are scored, as in the bounded search over FLOAT16 lists.
 * Cosine takes the same path on unit rows and unit centroids, where L2 orders centroids alike.
 * Fewer centroids, a batch whose candidates do not fit, and SIRIUS_VSS_BOUND_GEMM=0 rank by the
 * same FP32 distance through vss::gemm_nearest_ids, so a label is a function of the row and the
 * centroids alone. Other metrics, or SIRIUS_VSS_GEMM_TOPK=0, go to cuVS's k-means predict.
 */
/// The device bytes centroid_labeler::route() holds for @p rows rows against @p centroids, the
/// labeler's own copies included, and a batch's FP32 ranking when the filter cannot settle it.
[[nodiscard]] std::size_t centroid_labeler_route_bytes(std::int64_t rows,
                                                       std::int64_t centroids,
                                                       std::int64_t dim,
                                                       std::int64_t k,
                                                       cuvs::distance::DistanceType metric);

class centroid_labeler {
 public:
  centroid_labeler(raft::device_resources const& res,
                   cudf::column_view const& centroids,
                   std::int64_t dim,
                   cuvs::distance::DistanceType metric,
                   rmm::device_async_resource_ref mr);
  ~centroid_labeler();
  centroid_labeler(centroid_labeler const&)            = delete;
  centroid_labeler& operator=(centroid_labeler const&) = delete;

  /// The labels of @p vectors' rows into the device array @p labels. Blocks: whether a batch's
  /// candidates fit is only known once it has run.
  void label(cudf::column_view const& vectors, std::int32_t* labels);

  /// Each row's @p k nearest centroids into the device array @p routes [rows x k], exactly as
  /// nearest_centroid_ids() gives them: the rows' FP16 distances to the centroids, bounded by
  /// their k nearest seeds, leave the candidates, and those that can be among the k are ranked
  /// in FP32. L2 only; any other metric, or a batch the filter cannot settle, is ranked as
  /// nearest_centroid_ids() does. Blocks. SIRIUS_VSS_FILTERED_ROUTES=0 always ranks.
  void route(cudf::column_view const& vectors, std::int64_t k, std::int32_t* routes);

  /// The batches route() has ranked on the filter, not in FP32.
  [[nodiscard]] std::uint64_t filtered_route_batches() const;

 private:
  struct impl;
  std::unique_ptr<impl> _impl;
};

}  // namespace sirius::vss
