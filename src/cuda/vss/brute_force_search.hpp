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

#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <cuvs/distance/distance.hpp>

#include <cstdint>
#include <memory>

namespace sirius::vss {

/**
 * @brief Result of a brute-force k-NN search.
 *
 * Both columns are flattened row-major with length `n_queries * k`: query `q`'s
 * results occupy the half-open range `[q * k, (q + 1) * k)`, ordered nearest
 * first.
 */
struct knn_result {
  std::unique_ptr<cudf::column> neighbors;  ///< INT64 row indices into the dataset; -1 for none.
  std::unique_ptr<cudf::column> distances;  ///< FLOAT32 distances to those rows; +inf for none.
  int64_t n_queries;
  int64_t k;
};

/**
 * @brief Mark as none (id -1 at +inf) every entry of @p result that names no row of a dataset of
 *        @p n_rows rows. A selection over scores that are NaN pads its rows with an index past the
 *        dataset at a finite distance.
 */
void mark_missing_neighbors(knn_result& result, int64_t n_rows, ::cuda::stream_ref stream);

/**
 * @brief A brute-force index over a borrowed dataset, reusable across searches.
 *
 * cuVS's index build precomputes the dataset norms. Building one inside every search
 * recomputes them per query batch, which the clustered fold pays for repeatedly: it
 * searches one corpus slice with every probe run that wants it. Hoisting the index to
 * the slice pays the build once.
 *
 * Non-owning: the dataset passed to @ref brute_force_build must outlive the index.
 */
class brute_force_index {
 public:
  brute_force_index(brute_force_index&&) noexcept;
  brute_force_index& operator=(brute_force_index&&) noexcept;
  brute_force_index(brute_force_index const&)            = delete;
  brute_force_index& operator=(brute_force_index const&) = delete;
  ~brute_force_index();

  struct impl;

 private:
  explicit brute_force_index(std::unique_ptr<impl> pimpl);

  friend brute_force_index brute_force_build(raft::device_resources const&,
                                             dataset_matrix_view,
                                             cuvs::distance::DistanceType);
  friend knn_result brute_force_knn_untrimmed(raft::device_resources const&,
                                              brute_force_index const&,
                                              dataset_matrix_view,
                                              int64_t,
                                              rmm::device_async_resource_ref);

  std::unique_ptr<impl> _pimpl;
};

/**
 * @brief Build a reusable brute-force index over @p dataset.
 *
 * Enqueued on @p res's stream, like the search that follows it.
 */
brute_force_index brute_force_build(
  raft::device_resources const& res,
  dataset_matrix_view dataset,
  cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2SqrtUnexpanded);

/**
 * @brief Search a prebuilt index -- otherwise identical to the one-shot @ref brute_force_knn.
 *
 * @p queries must match the index's dataset dimensionality, and @p k must satisfy
 * `1 <= k <= n_rows` of that dataset.
 */
knn_result brute_force_knn(
  raft::device_resources const& res,
  brute_force_index const& index,
  dataset_matrix_view queries,
  int64_t k,
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief @ref brute_force_knn on a prebuilt index, leaving any over-search untrimmed.
 *
 * The result may hold more than @p k columns per row -- its own `k` says how many -- and the
 * first @p k of each row are the answer, nearest first. For a caller that reads the rows with
 * its own kernel anyway, the trim would only be a second pass over them.
 */
knn_result brute_force_knn_untrimmed(
  raft::device_resources const& res,
  brute_force_index const& index,
  dataset_matrix_view queries,
  int64_t k,
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Exact (brute-force) k-nearest-neighbor search via cuVS.
 *
 * For every query vector, finds the @p k nearest dataset vectors under @p
 * metric. @p dataset and @p queries must share the same dimensionality and be
 * row-major `[n, dim]` FLOAT32 matrices (see @ref list_column_as_dataset_view).
 *
 * Output columns are allocated through @p mr (defaulting to cudf's current
 * device resource). In Sirius, pass the owning memory space's allocator so the
 * results are reserved against that exact space rather than the ambient default.
 * cuVS's internal scratch is separate: it draws from rmm's current device
 * resource (not @p mr), which Sirius installs as the cucascade allocator, so it
 * is still reserved, just against the ambient current space rather than @p mr.
 *
 * The search is enqueued on @p res's stream and is not synchronized before returning.
 * Results are only valid to read on the host after the caller syncs that stream. The
 * returned columns, the borrowed inputs, and the caller's downstream work therefore all
 * order on @p res's stream. Pass one @p res reused across chunks so the handle's
 * workspace setup is paid once rather than per call.
 *
 * @param res     Caller-owned RAFT resources; the search runs on its stream.
 * @param dataset Row-major dataset to search.
 * @param queries Row-major query vectors.
 * @param k       Number of neighbors per query.
 * @param metric  Distance metric.
 * @param mr      Device resource for the output columns (default: cudf's current).
 * @return Flattened neighbor-index and distance columns, plus `n_queries`/`k`.
 */
knn_result brute_force_knn(
  raft::device_resources const& res,
  dataset_matrix_view dataset,
  dataset_matrix_view queries,
  int64_t k,
  cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2SqrtUnexpanded,
  rmm::device_async_resource_ref mr   = cudf::get_current_device_resource_ref());

/**
 * @brief Expanded-L2 top-k as one GEMM and one selection, with no distance pass in between.
 *
 * cuVS writes the [queries x corpus] dot products, rewrites every one of them into a distance,
 * then selects -- three passes over a matrix of 1e10 entries at SIFT1M x 10k, where the GEMM was
 * 43% of the kernel time. Ranking a query's corpus rows needs only |x|^2 - 2 q.x, since |q|^2 is
 * the same for all of them, and that is itself a single GEMM over [q, 1] and [-2x, |x|^2]. So
 * the selection reads the GEMM output directly and only the k survivors are turned into
 * distances. Same FP32 arithmetic as the expanded metric (no TF32), same output contract as
 * @ref brute_force_knn; @p take_sqrt selects L2SqrtExpanded over L2Expanded.
 */
knn_result gemm_l2_topk(
  raft::device_resources const& res,
  dataset_matrix_view dataset,
  dataset_matrix_view queries,
  int64_t k,
  bool take_sqrt,
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/// Whether @ref gemm_topk (and gemm_threshold) handle @p metric: the expanded L2 variants and
/// CosineExpanded. Cosine ranks by -q^.x^ over unit vectors, one GEMM with no extra column.
bool gemm_search_supports(cuvs::distance::DistanceType metric);

/// Largest [queries x corpus] score tile a GEMM-ranked search holds at once (default 512 MiB,
/// SIRIUS_VSS_GEMM_TILE_MB overrides). Part of what a task has to reserve for one.
std::size_t gemm_search_tile_bytes();

/// @ref gemm_l2_topk for any metric @ref gemm_search_supports accepts.
knn_result gemm_topk(raft::device_resources const& res,
                     dataset_matrix_view dataset,
                     dataset_matrix_view queries,
                     int64_t k,
                     cuvs::distance::DistanceType metric,
                     rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Each query's @p k nearest rows of @p dataset, row-major [queries x k]: the nearest,
 *        then the other k - 1 in ascending id, by a distance that depends on the two rows alone.
 *
 * Under L2 (either expanded variant) the distance is the FP32 sum of squared differences in
 * component order (direct_sq_distance), under InnerProduct -2 times the FP32 dot product summed
 * in component order; equal distances go to the lower row id. The answer is therefore the same
 * for a row whichever rows are ranked with it, whatever GEMM shape or device ranks them. A GEMM
 * over rows centred on the dataset's mean screens the candidates; its rounding bound decides
 * where it cannot order them, and only those are scored directly. A row the bound cannot settle
 * among its first k + max(16, k / 2) scores is ranked directly over its candidates, the rows
 * whose score is within the bound of its k-th; a row with a non-finite score or bound is ranked
 * over every row of @p dataset. @p ranking sends every query down one of the latter two paths,
 * which gives the same answer.
 */
enum class nearest_ranking { settled, candidates, every_row };

rmm::device_uvector<int32_t> gemm_nearest_ids(
  raft::device_resources const& res,
  dataset_matrix_view dataset,
  dataset_matrix_view queries,
  int64_t k,
  cuvs::distance::DistanceType metric,
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref(),
  nearest_ranking ranking           = nearest_ranking::settled);

/// Device bytes gemm_nearest_ids allocates beyond its prepared rows, score tile and answer, for
/// @p m queries against @p n rows of dimension @p d: the settle's buffers, then the larger of a
/// candidate batch and a batch of the ranking over every row.
std::size_t gemm_nearest_ids_scratch_bytes(int64_t m, int64_t n, int64_t d, int64_t k);

/// Every device byte gemm_nearest_ids allocates through its resource at once, at most.
std::size_t gemm_nearest_ids_bytes(int64_t m, int64_t n, int64_t d, int64_t k);

/**
 * @brief Expanded-L2 top-k over byte-valued vectors held as int8 (value - 128), on the int8 tensor
 *        cores.
 *
 * L2 does not change when both sides shift by 128, and the shifted values fit int8, so the dot
 * products come out of an int8 GEMM exact in int32. |x|^2 and |q|^2 of the shifted rows are
 * supplied (@p x_sq, @p q_sq; exact int32). The distances are exact up to the final sqrt.
 * @p x is [n x d] and @p q [m x d], row-major; @p d a multiple of 4. @p x must stay readable for
 * up to 3 rows past @p n (the GEMM runs over n rounded up to 4; those rows are ignored).
 */
knn_result gemm_int8_topk(
  raft::device_resources const& res,
  std::int8_t const* x,
  std::int32_t const* x_sq,
  int64_t n,
  std::int8_t const* q,
  std::int32_t const* q_sq,
  int64_t m,
  int64_t d,
  int64_t k,
  bool take_sqrt,
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Expanded-L2 top-k over FP16 rows, on the half-precision tensor cores with FP32
 *        accumulation.
 *
 * @p x [n x d] and @p q [m x d] are row-major IEEE half bit patterns; @p x_sq and @p q_sq are
 * their squared norms. The products are exact and summed in FP32, so the ranking is that of the
 * rounded vectors: an FP32 re-score is the caller's when the rounding matters.
 */
knn_result gemm_f16_topk(
  raft::device_resources const& res,
  std::uint16_t const* x,
  float const* x_sq,
  int64_t n,
  std::uint16_t const* q,
  float const* q_sq,
  int64_t m,
  int64_t d,
  int64_t k,
  bool take_sqrt,
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief cuVS brute-force expanded-L2 top-k over FP16 rows, on the half-precision tensor cores
 *        with FP32 accumulation.
 *
 * @p x [n x d] and @p q [m x d] are row-major IEEE half bit patterns. @p x and its FP32 squared
 * norms @p x_sq are borrowed for the call; cuVS computes the queries' norms. The products are
 * exact and summed in FP32, so the ranking is that of the rounded vectors: an FP32 re-score is
 * the caller's when the rounding matters. Returns exactly @p k columns per row, nearest first.
 */
knn_result brute_force_f16_topk(
  raft::device_resources const& res,
  std::uint16_t const* x,
  float const* x_sq,
  int64_t n,
  std::uint16_t const* q,
  int64_t m,
  int64_t d,
  int64_t k,
  bool take_sqrt,
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

#ifdef SIRIUS_ENABLE_FAISS_KERNEL
/**
 * @brief The same search, run by FAISS-GPU instead of cuVS.
 *
 * Same contract as @ref brute_force_knn -- same layout, same unsquared L2 distances -- so the
 * two are interchangeable under one query and the difference measured is the kernel's.
 * Selected by SIRIUS_VSS_KERNEL=faiss. L2 only; FAISS has no cosine metric and this refuses
 * rather than quietly normalizing on the caller's behalf.
 */
knn_result brute_force_knn_faiss(
  raft::device_resources const& res,
  dataset_matrix_view dataset,
  dataset_matrix_view queries,
  int64_t k,
  cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2SqrtUnexpanded,
  rmm::device_async_resource_ref mr   = cudf::get_current_device_resource_ref());
#endif

/// Whether an exact search of @p metric over @p probe_rows x @p corpus_rows takes the GEMM screen:
/// L2 from the differences (cosine is that over rows normalized in FP32), and enough pairs to pay
/// for it. SIRIUS_VSS_EXACT_SCREEN=0 keeps the differences throughout.
bool exact_screen_applies(cuvs::distance::DistanceType metric,
                          int64_t probe_rows,
                          int64_t corpus_rows);

/// The running top-k a screened search folds into, [n_rows x k], nearest first.
struct screened_fold_target {
  float* distances;
  int64_t* neighbors;
  int64_t n_rows;
  int64_t k;
  int64_t const* rows{nullptr};    ///< query row i's accumulator row; null for the identity
  int64_t id_base{0};              ///< added to a dataset row to make its id, without @ref id_map
  int64_t const* id_map{nullptr};  ///< a dataset row's id, in place of @ref id_base
};

/**
 * @brief Fold one chunk's exact top-k into a running accumulator, from one GEMM and differences on
 * what it leaves.
 *
 * The GEMM is a screen, widened by its a-priori rounding bound (gemm_topk.cu has the argument):
 * under each row's running k-th, or until it has one under the chunk's own k-th, every pair that
 * could enter the answer passes it. Each pass is re-computed from the differences, which rank it
 * and report its distance. Rows the screen cannot decide go to @ref brute_force_knn, and
 * @p screen_worthwhile, when given, is set to false when most of them could not. @p k is at most
 * the chunk's rows. @p metric as for @ref exact_screen_applies.
 */
void screened_topk_fold(raft::device_resources const& res,
                        dataset_matrix_view dataset,
                        dataset_matrix_view queries,
                        int64_t k,
                        cuvs::distance::DistanceType metric,
                        screened_fold_target const& target,
                        rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref(),
                        bool* screen_worthwhile           = nullptr);

/// An exact top-k over one matrix: @ref screened_topk_fold where the screen applies, else
/// @ref brute_force_knn.
knn_result exact_topk(raft::device_resources const& res,
                      dataset_matrix_view dataset,
                      dataset_matrix_view queries,
                      int64_t k,
                      cuvs::distance::DistanceType metric,
                      rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

}  // namespace sirius::vss
