/*
 * Copyright 2025, Sirius Contributors.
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

#include <cudf/column/column.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <raft/core/device_resources.hpp>

#include <rmm/resource_ref.hpp>

#include <cuvs/distance/distance.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace sirius::vss {

/**
 * @brief Result of a threshold (radius) join between one query batch and one
 * dataset batch.
 */
struct threshold_join_result {
  std::unique_ptr<cudf::column> query_rows;  ///< INT64 local query-batch row index.
  std::unique_ptr<cudf::column> neighbors;   ///< INT64 local dataset-batch row index.
  std::unique_ptr<cudf::column> distances;   ///< FLOAT32 distance for that pair.
  int64_t n_edges;
};

/**
 * @brief Exact threshold (radius) join via tiled GEMM + stream compaction.
 *
 * For every query vector, emits every dataset vector whose distance under @p
 * metric is within @p eps. This is a fork of cuVS's `tiled_brute_force_knn`
 * loop: it reuses the same tiled `pairwise_distance` (GEMM) + one-time norm
 * correction, then replaces the per-tile `select_k` with a `copy_if` on the
 * threshold. Because "within eps" is independent across column tiles, no
 * cross-tile merge is needed, so the column-tile reconciliation that top-k
 * requires is simply gone.
 *
 * Memory stays tiled: only a [tile_rows x tile_cols] distance block plus the
 * ragged output (proportional to the number of surviving edges, not m*n) is
 * held. The dense [m, n] matrix is never materialized.
 *
 * @p eps is in @p metric's own distance units, matching what the tile produces:
 *   - L2SqrtExpanded / L2SqrtUnexpanded: a Euclidean radius.
 *   - CosineExpanded: a cosine-distance cutoff `1 - min_similarity` (handled
 *     natively via GEMM — no unit-normalization needed, unlike ball_cover eps_nn).
 * The keep direction follows `cuvs::distance::is_min_close(metric)`.
 *
 * Output columns are allocated through @p mr. Enqueued on @p res's stream and
 * not synchronized before returning (same contract as @ref brute_force_knn).
 *
 * @param res        Caller-owned RAFT resources; the join runs on its stream.
 * @param dataset    Row-major dataset (right) batch to search.
 * @param queries    Row-major query (left) batch.
 * @param eps        Threshold in @p metric's distance units.
 * @param metric     Distance metric.
 * @param mr         Device resource for the output columns.
 * @param tile_rows  Row tile size; 0 = pick automatically.
 * @param tile_cols  Column tile size; 0 = pick automatically.
 * @return Ragged edge list of (query_row, dataset_row, distance).
 */
threshold_join_result brute_force_threshold(
  raft::device_resources const& res,
  dataset_matrix_view dataset,
  dataset_matrix_view queries,
  float eps,
  cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2SqrtExpanded,
  rmm::device_async_resource_ref mr   = cudf::get_current_device_resource_ref(),
  std::size_t tile_rows               = 0,
  std::size_t tile_cols               = 0);

/**
 * @brief The same edge list as @ref brute_force_threshold, from one GEMM and one pass.
 *
 * The cuVS-tiled form writes the [queries x corpus] dot products, rewrites every one into a
 * distance, then compacts: three passes over the matrix. Here the GEMM scores are compared to a
 * per-row bound equivalent to distance <= eps (L2: |x|^2 - 2 q.x <= eps^2 - |q|^2; cosine over unit
 * vectors: -q^.x^ <= eps - 1) and matches are appended as they are read, with distances computed
 * for survivors only. Edge order is unspecified. Metrics: those gemm_search_supports accepts.
 * With @p count_only the pairs are counted and not written: the three columns come back null
 * and only n_edges is set.
 */
threshold_join_result gemm_threshold(
  raft::device_resources const& res,
  dataset_matrix_view dataset,
  dataset_matrix_view queries,
  float eps,
  cuvs::distance::DistanceType metric,
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref(),
  bool count_only                   = false);

/**
 * @brief The same edge list as @ref brute_force_threshold for an L2 radius computed from the
 * differences (@p metric L2Unexpanded or L2SqrtUnexpanded), from one GEMM and differences on what
 * it leaves.
 *
 * The GEMM is a screen, widened by its a-priori rounding bound (gemm_topk.cu has the argument), so
 * every pair within @p eps by the differences passes it; each pass is re-computed from the
 * differences, which decide membership and report the distance. A chunk the screen cannot read
 * (a non-finite norm), or a tile where it passes too many pairs to pay, goes to
 * @ref brute_force_threshold, and @p screen_worthwhile, when given, is set to false so the caller
 * can skip the screen for its next chunks. Edge order is unspecified. With @p count_only the
 * columns come back null when the screen answered, and only n_edges is to be read.
 */
threshold_join_result screened_threshold(
  raft::device_resources const& res,
  dataset_matrix_view dataset,
  dataset_matrix_view queries,
  float eps,
  cuvs::distance::DistanceType metric,
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref(),
  bool count_only                   = false,
  bool* screen_worthwhile           = nullptr);

/**
 * @brief The edge list of an L2 radius search decided as the half tier decides it, D the FP32 sum
 * of (q_c - x_c)^2 that exact_distances computes (the copy path). With @p metric L2SqrtUnexpanded
 * a pair is in when sqrtf(D) <= @p eps and its distance is sqrtf(D); with L2Unexpanded (a squared
 * radius, which cosine uses over unit rows) it is in when D <= @p eps and its distance is D.
 *
 * @ref brute_force_threshold searches the radius @ref copy_path_search_radius (or
 * @ref copy_path_search_squared_radius) returns, which keeps every such pair; the copy path
 * re-scores what it keeps, then decides and reports. Edge order is unspecified. With
 * @p count_only the columns come back null and only n_edges is set.
 */
threshold_join_result copy_path_threshold(
  raft::device_resources const& res,
  dataset_matrix_view dataset,
  dataset_matrix_view queries,
  float eps,
  cuvs::distance::DistanceType metric,
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref(),
  bool count_only                   = false);

/**
 * @brief A radius that every FP32 sum of the @p dim squared differences of a pair the copy path
 * puts within @p eps is within, whatever the sum's order, after an FP32 square root.
 *
 * Both sums add the same terms p_c = t_c^2, t_c = fl(q_c - x_c) one subtraction (its sign does not
 * matter), and every term is >= 0. Each rounding is fl(z) = z (1 + e) + f, |e| <= u = 2^-24, |f| <
 * 2^-126 even when results are flushed to zero; a flushed operand changes only a term below 2^-198.
 * A term passes at most h roundings on its way to the result, and there are at most 2 dim
 * roundings, so |D - S| <= g_h S + 4 dim 2^-126 (1 + g_h) for S the exact sum and g_h = h u /
 * (1 - h u). The copy path has h <= ceil(dim / 32) + 5 (one lane's chain,
 * five shuffle additions); any order has h <= dim (dim - 1 additions and the product's rounding).
 * From D_cp <= T, T = squared_radius_limit(eps), follow S and then any other sum's upper bound; its
 * square root, widened by 2^-20 for a square root up to four ulps off and the double arithmetic
 * here, and rounded up, is the radius. Infinite when that sum's bound passes FLT_MAX; eps itself
 * when nothing can be within.
 */
float copy_path_search_radius(float eps, int64_t dim);

/**
 * @brief The squared form of @ref copy_path_search_radius: a bound that every FP32 sum of the
 * @p dim squared differences of a pair with copy-path sum D <= @p limit is within, whatever the
 * sum's order. The same two summation bounds, without the square root; rounded up. Infinite when
 * that bound passes FLT_MAX; @p limit itself when nothing can be within.
 */
float copy_path_search_squared_radius(float limit, int64_t dim);

/// An exact radius search: @ref screened_threshold where the screen applies
/// (@ref exact_screen_applies), else @ref copy_path_threshold for an L2 radius or a squared one,
/// and @ref brute_force_threshold for the rest.
threshold_join_result exact_threshold(
  raft::device_resources const& res,
  dataset_matrix_view dataset,
  dataset_matrix_view queries,
  float eps,
  cuvs::distance::DistanceType metric,
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref(),
  bool count_only                   = false,
  bool* screen_worthwhile           = nullptr);

}  // namespace sirius::vss
