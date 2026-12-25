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

#include "cuda/vss/brute_force_search.hpp"
#include "cuda/vss/cudf_raft_interop.hpp"
#include "cuda/vss/direct_distance.cuh"
#include "vss/bound_gemm.hpp"
#include "vss/cluster_fold.hpp"
#include "vss/cluster_lists.hpp"
#include "vss/raft_handles.hpp"
#include "vss/scoped_device_resource.hpp"
#include "vss/size_limits.hpp"
#include "vss/vector_clustering.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/resource/cuda_stream.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <cub/device/device_radix_sort.cuh>

#include <cuvs/cluster/kmeans.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace sirius::vss {

namespace {

/// Rows a fixed-width LIST vector column holds.
[[nodiscard]] std::int64_t chunk_row_count(cudf::column_view const& chunk)
{
  return static_cast<std::int64_t>(chunk.size());
}

/// sum[j] += component j summed over @p rows rows of @p d floats, one thread per component.
__global__ void add_column_sums_kernel(float const* x,
                                       std::int64_t rows,
                                       std::int64_t d,
                                       double* sum)
{
  for (std::int64_t j = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; j < d;
       j += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    double s = 0;
    for (std::int64_t r = 0; r < rows; ++r) {
      s += x[r * d + j];
    }
    sum[j] += s;
  }
}

/// usable[r] = whether no squared distance between row r and another usable row can overflow FP32,
/// or be NaN: |a - b|^2 <= 4 max(|a|^2, |b|^2). One thread per row.
__global__ void usable_rows_kernel(float const* x,
                                   std::int64_t rows,
                                   std::int64_t d,
                                   std::uint8_t* usable)
{
  constexpr float kMaxSquaredNorm = std::numeric_limits<float>::max() / 8;
  for (std::int64_t r = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; r < rows;
       r += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    float s = 0;
    for (std::int64_t j = 0; j < d; ++j) {
      s += x[r * d + j] * x[r * d + j];
    }
    usable[r] = s <= kMaxSquaredNorm;
  }
}

/// @p sample with each row k-means cannot place (usable_rows_kernel) replaced by one it can. A
/// NaN row would make its centroid NaN, which then wins every row. Returned as it is when every
/// row is usable, or none.
std::unique_ptr<cudf::column> with_usable_rows(std::unique_ptr<cudf::column> sample,
                                               std::int64_t dim,
                                               ::cuda::stream_ref stream,
                                               rmm::device_async_resource_ref mr)
{
  auto const rows = chunk_row_count(sample->view());
  rmm::device_uvector<std::uint8_t> flags(static_cast<std::size_t>(rows), stream, mr);
  auto const blocks = static_cast<unsigned>(std::clamp<std::int64_t>((rows + 255) / 256, 1, 8192));
  usable_rows_kernel<<<blocks, 256, 0, stream.get()>>>(
    list_column_as_dataset_view(sample->view(), dim).data_handle(), rows, dim, flags.data());
  CUDF_CHECK_CUDA(stream.get());
  std::vector<std::uint8_t> usable(static_cast<std::size_t>(rows));
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    usable.data(), flags.data(), usable.size(), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  std::vector<std::int32_t> kept;
  for (std::int64_t r = 0; r < rows; ++r) {
    if (usable[static_cast<std::size_t>(r)]) { kept.push_back(static_cast<std::int32_t>(r)); }
  }
  if (kept.empty() || kept.size() == usable.size()) { return sample; }
  std::vector<std::int32_t> from(usable.size());
  for (std::size_t r = 0; r < from.size(); ++r) {
    from[r] = usable[r] ? static_cast<std::int32_t>(r) : kept[r % kept.size()];
  }
  auto map = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
                                       static_cast<cudf::size_type>(rows),
                                       cudf::mask_state::UNALLOCATED,
                                       stream,
                                       mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(map->mutable_view().data<std::int32_t>(),
                                from.data(),
                                from.size() * sizeof(std::int32_t),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  auto columns = cudf::gather(cudf::table_view{{sample->view()}},
                              map->view(),
                              cudf::out_of_bounds_policy::DONT_CHECK,
                              cudf::negative_index_policy::NOT_ALLOWED,
                              stream,
                              mr)
                   ->release();
  stream.sync();
  return std::move(columns.front());
}

}  // namespace

strided_rows strided_row_sample(std::int64_t rows, std::int64_t take, std::uint64_t seed)
{
  if (take <= 0) { throw std::invalid_argument("sample_vector_rows: take must be >= 1"); }
  if (take >= rows) { return strided_rows{0, 1, rows}; }
  auto const stride = rows / take;
  return strided_rows{
    static_cast<std::int64_t>(seed % static_cast<std::uint64_t>(stride)), stride, take};
}

std::unique_ptr<cudf::column> sample_vector_rows(cudf::column_view const& vectors,
                                                 std::int64_t take,
                                                 std::uint64_t seed,
                                                 ::cuda::stream_ref stream,
                                                 rmm::device_async_resource_ref mr)
{
  auto const rows   = chunk_row_count(vectors);
  auto const sample = strided_row_sample(rows, take, seed);
  if (sample.count == rows) { return std::make_unique<cudf::column>(vectors, stream, mr); }

  // The stride walk is what keeps this allocation-light: no shuffle, no random index buffer,
  // just an arithmetic sequence used as a gather map.
  cudf::numeric_scalar<std::int32_t> const init(
    static_cast<std::int32_t>(sample.start), true, stream);
  cudf::numeric_scalar<std::int32_t> const step(
    static_cast<std::int32_t>(sample.stride), true, stream);
  auto const map =
    cudf::sequence(static_cast<cudf::size_type>(sample.count), init, step, stream, mr);

  auto gathered = cudf::gather(
    cudf::table_view{{vectors}}, map->view(), cudf::out_of_bounds_policy::DONT_CHECK, stream, mr);
  return std::move(gathered->release()[0]);
}

std::int64_t resolve_n_clusters(std::int64_t requested, std::int64_t n_rows)
{
  if (n_rows <= 0) { return 0; }
  auto const resolved =
    requested > 0 ? requested : static_cast<std::int64_t>(std::sqrt(static_cast<double>(n_rows)));
  return std::clamp<std::int64_t>(resolved, 1, n_rows);
}

std::int64_t resolve_train_rows(std::int64_t requested,
                                std::int64_t n_rows,
                                std::int64_t n_clusters,
                                std::int64_t dim)
{
  if (n_rows <= 0 || n_clusters <= 0) { return 0; }
  auto const held =
    (std::numeric_limits<cudf::size_type>::max() - 1) / std::max<std::int64_t>(dim, 1);
  if (n_clusters > held) {
    throw std::invalid_argument(std::to_string(n_clusters) + " centroids of " +
                                std::to_string(dim) +
                                " values exceed a column's limit of 2^31 - 1 values; ask for fewer "
                                "clusters");
  }
  auto const resolved = requested > 0 ? requested : n_clusters * default_train_rows_per_cluster;
  return std::clamp<std::int64_t>(std::min(resolved, held), n_clusters, n_rows);
}

std::unique_ptr<cudf::column> train_centroids(std::vector<cudf::column_view> const& chunks,
                                              std::int64_t dim,
                                              clustering_spec const& spec,
                                              ::cuda::stream_ref stream,
                                              rmm::device_async_resource_ref mr)
{
  if (dim <= 0) { throw std::invalid_argument("train_centroids: dim must be >= 1"); }

  std::int64_t n_rows = 0;
  for (auto const& chunk : chunks) {
    n_rows += chunk_row_count(chunk);
  }
  if (n_rows == 0) { throw std::invalid_argument("train_centroids: no rows to cluster"); }

  auto const n_clusters = resolve_n_clusters(spec.n_clusters, n_rows);
  auto const train_rows = resolve_train_rows(spec.train_rows, n_rows, n_clusters, dim);

  // Each chunk contributes in proportion to its size, rounded up so a chunk small relative to
  // train_rows still lands at least one row rather than dropping out of the sample entirely.
  std::vector<std::unique_ptr<cudf::column>> samples;
  std::int64_t taken = 0;
  for (auto const& chunk : chunks) {
    auto const rows = chunk_row_count(chunk);
    if (rows == 0) { continue; }
    auto take = std::min<std::int64_t>(rows, ((train_rows * rows) + n_rows - 1) / n_rows);
    take      = std::min<std::int64_t>(take, train_rows - taken);
    if (take <= 0) { break; }
    samples.push_back(sample_vector_rows(chunk, take, spec.seed, stream, mr));
    taken += take;
  }
  if (samples.empty()) { throw std::invalid_argument("train_centroids: sample is empty"); }

  std::unique_ptr<cudf::column> merged;
  if (samples.size() > 1) {
    std::vector<cudf::column_view> views;
    views.reserve(samples.size());
    for (auto const& s : samples) {
      views.push_back(s->view());
    }
    merged = cudf::concatenate(views, stream, mr);
  } else {
    merged = std::move(samples.front());
  }
  samples.clear();
  merged = with_usable_rows(std::move(merged), dim, stream, mr);

  auto const sample_view = list_column_as_dataset_view(merged->view(), dim);
  auto centroid_values   = cudf::make_numeric_column(cudf::data_type{cudf::type_id::FLOAT32},
                                                   static_cast<cudf::size_type>(n_clusters * dim),
                                                   cudf::mask_state::UNALLOCATED,
                                                   stream,
                                                   mr);

  {
    // cuVS takes no allocator: its k-means scratch comes from the current device resource.
    require_current_device_resource(mr, "k-means fit");
    raft::device_resources res{stream};
    use_thread_handles(res, mr, "a k-means fit");
    auto centroids_view = raft::make_device_matrix_view<float, std::int64_t, raft::row_major>(
      centroid_values->mutable_view().data<float>(), n_clusters, dim);

    cuvs::cluster::kmeans::balanced_params params;
    params.metric  = spec.metric;
    params.n_iters = static_cast<std::uint32_t>(std::max(spec.n_iters, 1));
    cuvs::cluster::kmeans::fit(res, params, sample_view, centroids_view);
    // The sample borrows `merged`, which is dropped on return, so the fit must be complete.
    raft::resource::sync_stream(res);
  }

  cudf::numeric_scalar<std::int32_t> const zero(0, true, stream);
  cudf::numeric_scalar<std::int32_t> const width(static_cast<std::int32_t>(dim), true, stream);
  auto offsets =
    cudf::sequence(static_cast<cudf::size_type>(n_clusters + 1), zero, width, stream, mr);

  return cudf::make_lists_column(static_cast<cudf::size_type>(n_clusters),
                                 std::move(offsets),
                                 std::move(centroid_values),
                                 0,
                                 cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
}

std::unique_ptr<cudf::column> mean_centroid(std::vector<cudf::column_view> const& chunks,
                                            std::int64_t dim,
                                            ::cuda::stream_ref stream,
                                            rmm::device_async_resource_ref mr)
{
  if (dim <= 0) { throw std::invalid_argument("mean_centroid: dim must be >= 1"); }
  rmm::device_uvector<double> sum(static_cast<std::size_t>(dim), stream, mr);
  CUDF_CUDA_TRY(cudaMemsetAsync(sum.data(), 0, sum.size() * sizeof(double), stream.get()));
  std::int64_t n_rows = 0;
  for (auto const& chunk : chunks) {
    auto const rows = chunk_row_count(chunk);
    if (rows == 0) { continue; }
    add_column_sums_kernel<<<static_cast<unsigned>((dim + 127) / 128), 128, 0, stream.get()>>>(
      list_column_as_dataset_view(chunk, dim).data_handle(), rows, dim, sum.data());
    CUDF_CHECK_CUDA(stream.get());
    n_rows += rows;
  }
  if (n_rows == 0) { throw std::invalid_argument("mean_centroid: no rows"); }

  std::vector<double> total(static_cast<std::size_t>(dim));
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    total.data(), sum.data(), total.size() * sizeof(double), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  std::vector<float> mean(total.size());
  for (std::size_t j = 0; j < total.size(); ++j) {
    mean[j] = static_cast<float>(total[j] / static_cast<double>(n_rows));
  }
  auto values = cudf::make_numeric_column(cudf::data_type{cudf::type_id::FLOAT32},
                                          static_cast<cudf::size_type>(dim),
                                          cudf::mask_state::UNALLOCATED,
                                          stream,
                                          mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(values->mutable_view().data<float>(),
                                mean.data(),
                                mean.size() * sizeof(float),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  cudf::numeric_scalar<std::int32_t> const zero(0, true, stream);
  cudf::numeric_scalar<std::int32_t> const width(static_cast<std::int32_t>(dim), true, stream);
  auto offsets = cudf::sequence(2, zero, width, stream, mr);
  auto out     = cudf::make_lists_column(1,
                                     std::move(offsets),
                                     std::move(values),
                                     0,
                                     cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  stream.sync();  // `mean` is read by the copy above
  return out;
}

namespace {

// One GEMM and one selection, like the join's own searches: cuVS brute force at so small a
// depth runs a fused SIMT kernel instead, which took ~0.26 s to route 180k rows to 2 of 1024
// centroids (SIRIUS_VSS_GEMM_TOPK=0 keeps cuVS, as for the join).
knn_result nearest_centroids(raft::device_resources const& res,
                             dataset_matrix_view centers,
                             dataset_matrix_view queries,
                             std::int64_t depth,
                             cuvs::distance::DistanceType metric,
                             rmm::device_async_resource_ref mr)
{
  auto const use_gemm = [&] {
    auto const* v = std::getenv("SIRIUS_VSS_GEMM_TOPK");
    return (v == nullptr || std::string_view{v} != "0") && gemm_search_supports(metric);
  }();
  return use_gemm ? gemm_topk(res, centers, queries, depth, metric, mr)
                  : brute_force_knn(res, centers, queries, depth, metric, mr);
}

/// Whether @ref settled_nearest_ids ranks @p metric: L2 and inner product by their direct
/// distance, cosine as L2 between unit rows. SIRIUS_VSS_GEMM_TOPK=0 keeps cuVS's ranking.
bool settles_nearest(cuvs::distance::DistanceType metric)
{
  auto const* v = std::getenv("SIRIUS_VSS_GEMM_TOPK");
  if (v != nullptr && std::string_view{v} == "0") { return false; }
  return metric == cuvs::distance::DistanceType::L2Expanded ||
         metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
         metric == cuvs::distance::DistanceType::InnerProduct ||
         metric == cuvs::distance::DistanceType::CosineExpanded;
}

// A zero row has no direction: under cosine every centroid is as near, and it takes the first
// k, the lowest-numbered.
__global__ void zero_rows_take_first_kernel(
  float const* rows, std::int64_t m, std::int64_t d, std::int64_t k, std::int32_t* ids)
{
  for (std::int64_t r = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; r < m;
       r += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    bool zero = true;
    for (std::int64_t j = 0; zero && j < d; ++j) {
      zero = rows[r * d + j] == 0.f;
    }
    if (zero) {
      for (std::int64_t i = 0; i < k; ++i) {
        ids[r * k + i] = static_cast<std::int32_t>(i);
      }
    }
  }
}

/// The @p k nearest centroids of each row by the distance vss::gemm_nearest_ids ranks with,
/// which is the one the centroid labeler decides a row's own cluster by. Cosine ranks unit rows
/// against unit centroids by L2, which orders them as cosine does.
rmm::device_uvector<std::int32_t> settled_nearest_ids(raft::device_resources const& res,
                                                      dataset_matrix_view centers,
                                                      dataset_matrix_view queries,
                                                      std::int64_t k,
                                                      cuvs::distance::DistanceType metric,
                                                      ::cuda::stream_ref stream,
                                                      rmm::device_async_resource_ref mr)
{
  if (metric != cuvs::distance::DistanceType::CosineExpanded) {
    auto out = gemm_nearest_ids(res, centers, queries, k, metric, mr);
    stream.sync();
    return out;
  }
  auto const m = static_cast<std::int64_t>(queries.extent(0));
  auto const n = static_cast<std::int64_t>(centers.extent(0));
  auto const d = static_cast<std::int64_t>(centers.extent(1));
  rmm::device_uvector<float> unit_centers(static_cast<std::size_t>(n * d), stream, mr);
  rmm::device_uvector<float> unit_rows(static_cast<std::size_t>(m * d), stream, mr);
  normalize_rows(centers.data_handle(), n, d, unit_centers.data(), stream, false);
  normalize_rows(queries.data_handle(), m, d, unit_rows.data(), stream, false);
  auto out = gemm_nearest_ids(
    res,
    raft::make_device_matrix_view<float const, std::int64_t>(unit_centers.data(), n, d),
    raft::make_device_matrix_view<float const, std::int64_t>(unit_rows.data(), m, d),
    k,
    cuvs::distance::DistanceType::L2Expanded,
    mr);
  constexpr std::int64_t block = 256;
  auto const grid = static_cast<int>(std::clamp<std::int64_t>((m + block - 1) / block, 1, 65535));
  zero_rows_take_first_kernel<<<grid, block, 0, stream.get()>>>(
    unit_rows.data(), m, d, k, out.data());
  CUDF_CHECK_CUDA(stream.get());
  stream.sync();
  return out;
}

__global__ void narrow_ids_kernel(std::int64_t const* in, std::int64_t n, std::int32_t* out)
{
  auto const i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
  if (i < n) { out[i] = static_cast<std::int32_t>(in[i]); }
}

// distances[e] = the distance of row e / depth to centroid ids[e], in the form nearest_centroids
// reports it (squared or plain L2, -2 q.c, 1 - cos), computed directly in FP32.
__global__ void edge_distance_kernel(float const* rows,
                                     float const* centers,
                                     std::int32_t const* ids,
                                     std::int64_t depth,
                                     std::int64_t dim,
                                     cuvs::distance::DistanceType metric,
                                     std::int64_t n,
                                     float* distances)
{
  auto const e = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
  if (e >= n) { return; }
  auto const* q = rows + (e / depth) * dim;
  auto const* c = centers + static_cast<std::int64_t>(ids[e]) * dim;
  using M       = cuvs::distance::DistanceType;
  if (metric == M::InnerProduct) {
    distances[e] = direct_neg_dot2(q, c, dim);
  } else if (metric == M::CosineExpanded) {
    float dot = 0.f, qq = 0.f, cc = 0.f;
    for (std::int64_t j = 0; j < dim; ++j) {
      dot = fmaf(q[j], c[j], dot);
      qq  = fmaf(q[j], q[j], qq);
      cc  = fmaf(c[j], c[j], cc);
    }
    distances[e] = qq > 0.f && cc > 0.f ? 1.f - dot / (sqrtf(qq) * sqrtf(cc)) : 1.f;
  } else {
    auto const v = direct_sq_distance(q, c, dim);
    distances[e] = metric == M::L2SqrtExpanded ? sqrtf(v) : v;
  }
}

}  // namespace

bool routes_lead_with_label(cuvs::distance::DistanceType metric) { return settles_nearest(metric); }

std::size_t nearest_centroid_ids_bytes(std::int64_t rows,
                                       std::int64_t centroids,
                                       std::int64_t dim,
                                       std::int64_t n_probes,
                                       cuvs::distance::DistanceType metric)
{
  if (rows <= 0 || centroids <= 0) { return 0; }
  auto const edges = static_cast<std::size_t>(rows * n_probes);
  // cuVS's ranking: its neighbours, their distances and the narrowed ids, without its scratch.
  if (!settles_nearest(metric)) { return edges * (sizeof(std::int64_t) + 2 * sizeof(float)); }
  // Cosine ranks unit copies of the rows and the centroids.
  auto const unit = metric == cuvs::distance::DistanceType::CosineExpanded
                      ? static_cast<std::size_t>((rows + centroids) * dim) * sizeof(float)
                      : 0;
  return unit + gemm_nearest_ids_bytes(rows, centroids, dim, n_probes);
}

rmm::device_uvector<std::int32_t> nearest_centroid_ids(raft::device_resources const& res,
                                                       dataset_matrix_view queries,
                                                       cudf::column_view const& centroids,
                                                       std::int64_t dim,
                                                       std::int64_t n_probes,
                                                       cuvs::distance::DistanceType metric,
                                                       ::cuda::stream_ref stream,
                                                       rmm::device_async_resource_ref mr)
{
  auto const centers = list_column_as_dataset_view(centroids, dim);
  auto const edges   = static_cast<std::int64_t>(queries.extent(0)) * n_probes;
  column_size(edges, "vector join routing");
  if (settles_nearest(metric)) {
    return settled_nearest_ids(res, centers, queries, n_probes, metric, stream, mr);
  }
  auto const knn = nearest_centroids(res, centers, queries, n_probes, metric, mr);
  rmm::device_uvector<std::int32_t> out(static_cast<std::size_t>(edges), stream, mr);
  constexpr std::int64_t block = 256;
  auto const grid = static_cast<int>(std::max<std::int64_t>((edges + block - 1) / block, 1));
  narrow_ids_kernel<<<grid, block, 0, stream.get()>>>(
    knn.neighbors->view().data<std::int64_t>(), edges, out.data());
  CUDF_CHECK_CUDA(stream.get());
  stream.sync();
  return out;
}

std::vector<std::int32_t> nearness_chain(cudf::column_view const& centroids,
                                         std::int64_t dim,
                                         ::cuda::stream_ref stream)
{
  auto const n = static_cast<std::int64_t>(centroids.size());
  if (n <= 2) {
    std::vector<std::int32_t> order(static_cast<std::size_t>(n));
    for (std::int64_t c = 0; c < n; ++c) {
      order[static_cast<std::size_t>(c)] = static_cast<std::int32_t>(c);
    }
    return order;
  }
  auto const width = static_cast<std::size_t>(dim);
  auto const view  = list_column_as_dataset_view(centroids, dim);
  std::vector<float> rows(static_cast<std::size_t>(n) * width);
  CUDF_CUDA_TRY(cudaMemcpyAsync(rows.data(),
                                view.data_handle(),
                                rows.size() * sizeof(float),
                                cudaMemcpyDeviceToHost,
                                stream.get()));
  // Each centroid's nearest few, itself among them.
  auto const few = std::min<std::int64_t>(n, 64);
  std::vector<std::int32_t> near(static_cast<std::size_t>(n * few));
  {
    raft::device_resources res{stream};
    auto const ids = nearest_centroid_ids(res,
                                          view,
                                          centroids,
                                          dim,
                                          few,
                                          cuvs::distance::DistanceType::L2Expanded,
                                          stream,
                                          cudf::get_current_device_resource_ref());
    CUDF_CUDA_TRY(cudaMemcpyAsync(near.data(),
                                  ids.data(),
                                  near.size() * sizeof(std::int32_t),
                                  cudaMemcpyDeviceToHost,
                                  stream.get()));
    stream.sync();
  }
  // Summed in eight lanes, which the compiler can keep in vector registers; one order for every
  // pair, so a distance does not depend on where its centroids are.
  auto const distance = [&](std::int64_t a, std::int64_t b) {
    float const* x = rows.data() + static_cast<std::size_t>(a) * width;
    float const* y = rows.data() + static_cast<std::size_t>(b) * width;
    std::array<float, 8> lane{};
    std::size_t d = 0;
    for (; d + 8 <= width; d += 8) {
      for (std::size_t l = 0; l < 8; ++l) {
        auto const diff = x[d + l] - y[d + l];
        lane[l] += diff * diff;
      }
    }
    for (; d < width; ++d) {
      auto const diff = x[d] - y[d];
      lane[0] += diff * diff;
    }
    return ((lane[0] + lane[1]) + (lane[2] + lane[3])) +
           ((lane[4] + lane[5]) + (lane[6] + lane[7]));
  };
  std::vector<double> mean(width, 0.0);
  for (std::int64_t c = 0; c < n; ++c) {
    for (std::size_t d = 0; d < width; ++d) {
      mean[d] += rows[static_cast<std::size_t>(c) * width + d];
    }
  }
  std::int64_t current = 0;
  double farthest      = -1.0;
  for (std::int64_t c = 0; c < n; ++c) {
    double sum = 0.0;
    for (std::size_t d = 0; d < width; ++d) {
      auto const diff = rows[static_cast<std::size_t>(c) * width + d] - mean[d] / n;
      sum += diff * diff;
    }
    if (sum > farthest) {
      farthest = sum;
      current  = c;
    }
  }
  // Candidates ranked by distance, a distance that is not a number last, then by id; with none
  // yet, any candidate is taken, so the chain goes on whatever the distances are.
  constexpr auto kNone = std::numeric_limits<float>::infinity();
  auto const better    = [](float d, std::int64_t c, float best, std::int64_t next) {
    auto const key = std::isnan(d) ? kNone : d;
    return next < 0 || key < best || (key == best && c < next);
  };
  std::vector<std::uint8_t> taken(static_cast<std::size_t>(n), 0);
  std::vector<std::int32_t> left(static_cast<std::size_t>(n));
  for (std::int64_t c = 0; c < n; ++c) {
    left[static_cast<std::size_t>(c)] = static_cast<std::int32_t>(c);
  }
  std::vector<std::int32_t> order;
  order.reserve(static_cast<std::size_t>(n));
  auto const scan_threads =
    std::max<std::size_t>(1, std::min(64u, std::thread::hardware_concurrency()));
  while (true) {
    order.push_back(static_cast<std::int32_t>(current));
    taken[static_cast<std::size_t>(current)] = 1;
    if (static_cast<std::int64_t>(order.size()) == n) { break; }
    // The nearest few come as a set (after the nearest, by id): the next is the nearest of those
    // not taken, by its distance here.
    std::int64_t next = -1;
    float best        = std::numeric_limits<float>::infinity();
    for (std::int64_t i = 0; i < few; ++i) {
      auto const c = near[static_cast<std::size_t>(current * few + i)];
      if (c < 0 || c >= n || taken[static_cast<std::size_t>(c)] != 0) { continue; }
      auto const d = distance(current, c);
      if (better(d, c, best, next)) {
        best = std::isnan(d) ? kNone : d;
        next = c;
      }
    }
    if (next < 0) {
      // Every one of its nearest few is taken: the nearest of those left, by a scan of them, in
      // parts on threads of their own when they are many.
      std::erase_if(left, [&](std::int32_t c) { return taken[static_cast<std::size_t>(c)] != 0; });
      constexpr std::size_t kScanPart = 16384;
      auto const parts =
        std::min<std::size_t>(scan_threads, (left.size() + kScanPart - 1) / kScanPart);
      std::vector<std::pair<float, std::int64_t>> part_best(
        parts, {std::numeric_limits<float>::infinity(), -1});
      auto const scan = [&](std::size_t part) {
        auto const from        = left.size() * part / parts;
        auto const to          = left.size() * (part + 1) / parts;
        auto& [d_best, c_best] = part_best[part];
        for (auto i = from; i < to; ++i) {
          auto const c = left[i];
          auto const d = distance(current, c);
          if (better(d, c, d_best, c_best)) {
            d_best = std::isnan(d) ? kNone : d;
            c_best = c;
          }
        }
      };
      std::vector<std::thread> threads;
      for (std::size_t part = 1; part < parts; ++part) {
        try {
          threads.emplace_back(scan, part);
        } catch (std::system_error const&) {
          scan(part);
        }
      }
      scan(0);
      for (auto& t : threads) {
        t.join();
      }
      for (auto const& [d, c] : part_best) {
        if (c >= 0 && better(d, c, best, next)) {
          best = d;
          next = c;
        }
      }
    }
    current = next;
  }
  return order;
}

std::unique_ptr<cudf::column> nearness_ordered_centroids(cudf::column_view const& centroids,
                                                         std::int64_t dim,
                                                         ::cuda::stream_ref stream)
{
  auto const order = nearness_chain(centroids, dim, stream);
  // The gather below does not check its map: it must name every centroid once.
  std::vector<std::uint8_t> named(static_cast<std::size_t>(centroids.size()), 0);
  bool permutation = order.size() == named.size();
  for (auto const c : order) {
    permutation = permutation && c >= 0 && static_cast<std::size_t>(c) < named.size() &&
                  named[static_cast<std::size_t>(c)] == 0;
    if (permutation) { named[static_cast<std::size_t>(c)] = 1; }
  }
  if (!permutation) { throw std::logic_error("nearness_chain did not order every centroid once"); }
  auto map = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
                                       static_cast<cudf::size_type>(order.size()),
                                       cudf::mask_state::UNALLOCATED,
                                       stream);
  CUDF_CUDA_TRY(cudaMemcpyAsync(map->mutable_view().data<std::int32_t>(),
                                order.data(),
                                order.size() * sizeof(std::int32_t),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  auto gathered = cudf::gather(
    cudf::table_view{{centroids}}, map->view(), cudf::out_of_bounds_policy::DONT_CHECK, stream);
  stream.sync();
  return std::move(gathered->release().front());
}

cluster_assignment assign_to_centroids(raft::device_resources const& res,
                                       cudf::column_view const& vectors,
                                       cudf::column_view const& centroids,
                                       std::int64_t dim,
                                       assignment_spec const& spec,
                                       std::int64_t row_id_base,
                                       cuvs::distance::DistanceType metric,
                                       ::cuda::stream_ref stream,
                                       rmm::device_async_resource_ref mr)
{
  return assign_to_centroids(res,
                             list_column_as_dataset_view(vectors, dim),
                             centroids,
                             dim,
                             spec,
                             row_id_base,
                             metric,
                             stream,
                             mr);
}

cluster_assignment assign_to_centroids(raft::device_resources const& res,
                                       dataset_matrix_view queries,
                                       cudf::column_view const& centroids,
                                       std::int64_t dim,
                                       assignment_spec const& spec,
                                       std::int64_t row_id_base,
                                       cuvs::distance::DistanceType metric,
                                       ::cuda::stream_ref stream,
                                       rmm::device_async_resource_ref mr)
{
  auto const centers    = list_column_as_dataset_view(centroids, dim);
  auto const n_rows     = static_cast<std::int64_t>(queries.extent(0));
  auto const n_clusters = static_cast<std::int64_t>(centers.extent(0));
  if (n_clusters == 0) { throw std::invalid_argument("assign_to_centroids: no centroids"); }

  auto const radius_mode = spec.radius_factor > 0.0;
  // Under a radius the search still has to be bounded, and max_probes is that bound: it is
  // both the cap on clusters per row and how deep the candidate search runs.
  auto const requested = radius_mode && spec.max_probes > 0 ? spec.max_probes : spec.n_probes;
  auto const depth     = std::clamp<std::int64_t>(requested, 1, n_clusters);

  // A cudf column cannot hold more than 2^31 rows, and the edge list is n_rows * depth long, so
  // a large enough table times a deep enough probe overflows the column rather than the maths.
  // Caught here because the truncation is silent: the cast would produce a short, wrong result.
  auto const edges = n_rows * depth;
  if (edges > static_cast<std::int64_t>(std::numeric_limits<cudf::size_type>::max())) {
    throw std::invalid_argument(
      "assign_to_centroids: " + std::to_string(n_rows) + " rows x " + std::to_string(depth) +
      " clusters is " + std::to_string(edges) +
      " edges, which exceeds what a cudf column can hold; assign in smaller chunks or lower "
      "n_probes/max_probes");
  }

  // The join routes a probe with nearest_centroid_ids, so a row labelled here sits in the
  // cluster its own probe is routed to first, ties and rounding included.
  auto const ids   = nearest_centroid_ids(res, queries, centroids, dim, depth, metric, stream, mr);
  auto const total = static_cast<cudf::size_type>(edges);
  auto cluster_ids = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, total, cudf::mask_state::UNALLOCATED, stream, mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(cluster_ids->mutable_view().data<std::int32_t>(),
                                ids.data(),
                                ids.size() * sizeof(std::int32_t),
                                cudaMemcpyDeviceToDevice,
                                stream.get()));
  auto distances = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::FLOAT32}, total, cudf::mask_state::UNALLOCATED, stream, mr);
  if (edges > 0) {
    constexpr std::int64_t block = 256;
    edge_distance_kernel<<<static_cast<unsigned>((edges + block - 1) / block),
                           block,
                           0,
                           stream.get()>>>(queries.data_handle(),
                                           centers.data_handle(),
                                           ids.data(),
                                           depth,
                                           dim,
                                           metric,
                                           edges,
                                           distances->mutable_view().data<float>());
    CUDF_CHECK_CUDA(stream.get());
  }
  cudf::numeric_scalar<std::int32_t> const zero(0, true, stream);
  cudf::numeric_scalar<std::int32_t> const one(1, true, stream);
  cudf::numeric_scalar<std::int32_t> const depth32(static_cast<std::int32_t>(depth), true, stream);

  // Position within the flattened [n_rows, depth] result; integer-divided by depth it is the
  // row each entry belongs to, and multiplied back it addresses that row's nearest centroid.
  auto const positions = cudf::sequence(total, zero, one, stream, mr);
  auto const local_row = cudf::binary_operation(positions->view(),
                                                depth32,
                                                cudf::binary_operator::DIV,
                                                cudf::data_type{cudf::type_id::INT32},
                                                stream,
                                                mr);

  cudf::numeric_scalar<std::int64_t> const base(row_id_base, true, stream);
  auto const row_ids_local =
    cudf::cast(local_row->view(), cudf::data_type{cudf::type_id::INT64}, stream, mr);
  auto row_ids = cudf::binary_operation(row_ids_local->view(),
                                        base,
                                        cudf::binary_operator::ADD,
                                        cudf::data_type{cudf::type_id::INT64},
                                        stream,
                                        mr);
  if (!radius_mode) {
    return cluster_assignment{std::move(row_ids), std::move(cluster_ids), std::move(distances)};
  }

  auto const nearest_pos = cudf::binary_operation(local_row->view(),
                                                  depth32,
                                                  cudf::binary_operator::MUL,
                                                  cudf::data_type{cudf::type_id::INT32},
                                                  stream,
                                                  mr);
  auto const nearest     = cudf::gather(cudf::table_view{{distances->view()}},
                                    nearest_pos->view(),
                                    cudf::out_of_bounds_policy::DONT_CHECK,
                                    stream,
                                    mr);
  // The nearest centroid is at distance d0 and the limit is d0 + factor * |d0|, so every row
  // keeps at least its own nearest and no row can drop out of the assignment. That is
  // (1 + factor) * d0, or (1 - factor) * d0 for a cosine d0 that rounding took below 0 (a row
  // in the direction of its centroid).
  auto const d0 = nearest->get_column(0).view();
  cudf::numeric_scalar<float> const above(
    static_cast<float>(1.0 + spec.radius_factor), true, stream);
  cudf::numeric_scalar<float> const below(
    static_cast<float>(1.0 - spec.radius_factor), true, stream);
  cudf::numeric_scalar<float> const zero_distance(0.f, true, stream);
  auto const limit_above = cudf::binary_operation(
    d0, above, cudf::binary_operator::MUL, cudf::data_type{cudf::type_id::FLOAT32}, stream, mr);
  auto const limit_below = cudf::binary_operation(
    d0, below, cudf::binary_operator::MUL, cudf::data_type{cudf::type_id::FLOAT32}, stream, mr);
  auto const negative = cudf::binary_operation(d0,
                                               zero_distance,
                                               cudf::binary_operator::LESS,
                                               cudf::data_type{cudf::type_id::BOOL8},
                                               stream,
                                               mr);
  auto const limit =
    cudf::copy_if_else(limit_below->view(), limit_above->view(), negative->view(), stream, mr);
  auto const keep = cudf::binary_operation(distances->view(),
                                           limit->view(),
                                           cudf::binary_operator::LESS_EQUAL,
                                           cudf::data_type{cudf::type_id::BOOL8},
                                           stream,
                                           mr);

  auto filtered = cudf::apply_boolean_mask(
    cudf::table_view{{row_ids->view(), cluster_ids->view(), distances->view()}},
    keep->view(),
    stream,
    mr);
  auto columns = filtered->release();
  return cluster_assignment{std::move(columns[0]), std::move(columns[1]), std::move(columns[2])};
}

namespace {

constexpr int kLabelBlock = 256;
/// Rows ranked per launch: 1,024 probe tiles, and what sizes the candidate buffer.
constexpr std::int64_t kLabelBatch = std::int64_t{1} << 17;
/// One centroid in this many seeds a row's bound, so about this many centroids pass its filter.
constexpr std::int64_t kSeedStride = 16;
/// Candidates the buffer holds per row: four times what the seed leaves on average.
constexpr std::int64_t kCandidatesPerRow = 4 * kSeedStride + 16;
/// Below this the FP32 ranking over every centroid is cheaper: the filtered path ranks the seeds
/// first, then adds the bound, the FP16 rows and the re-score.
constexpr std::int64_t kMinFilteredCentroids = 1000;

int label_grid(std::int64_t n)
{
  return static_cast<int>(std::clamp<std::int64_t>((n + kLabelBlock - 1) / kLabelBlock, 1, 65535));
}

// bound[r] = row r's FP32 distance to its seed centroid, raised by the sum's rounding so it is
// at least the true distance of every centroid whose computed distance is no larger.
__global__ void seed_bound_kernel(float const* x,
                                  int64_t m,
                                  int64_t d,
                                  float const* seeds,
                                  int const* seed,
                                  float inflate,
                                  float* bound)
{
  for (int64_t r = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; r < m;
       r += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    bound[r] = direct_sq_distance(x + r * d, seeds + seed[r] * d, d) * inflate;
  }
}

__global__ void reset_rows_kernel(unsigned* nearest_bits, unsigned long long* best, int64_t m)
{
  for (int64_t r = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; r < m;
       r += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    nearest_bits[r] = 0x7f800000u;  // +inf
    best[r]         = ~0ull;
  }
}

// nearest_bits[r] = the smallest FP16-computed distance among row r's candidates. A distance
// that is not finite (a value past half's range) is counted in *unusable.
__global__ void nearest_filtered_kernel(int32_t const* rows,
                                        float const* dist,
                                        unsigned long long const* count,
                                        unsigned long long capacity,
                                        unsigned* nearest_bits,
                                        unsigned long long* unusable)
{
  auto const n = static_cast<int64_t>(min(*count, capacity));
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float const f = dist[i];
    if (!(f < INFINITY)) {
      atomicAdd(unusable, 1ull);
      continue;
    }
    atomicMin(nearest_bits + rows[i], __float_as_uint(fmaxf(f, 0.f)));
  }
}

// A candidate's FP16-computed distance is within limit - bound of its true one, so only those
// within twice that of the row's smallest can be its nearest centroid; each of those is scored
// in FP32 and the smallest (distance, centroid) kept.
__global__ void rescore_kernel(float const* x,
                               int64_t d,
                               float const* centers,
                               int32_t const* rows,
                               int64_t const* ids,
                               float const* dist,
                               unsigned long long const* count,
                               unsigned long long capacity,
                               unsigned const* nearest_bits,
                               float const* bound,
                               float const* limit,
                               float widen,
                               unsigned long long* best)
{
  auto const n = static_cast<int64_t>(min(*count, capacity));
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    auto const r    = static_cast<int64_t>(rows[i]);
    float const f   = fmaxf(dist[i], 0.f);
    float const cut = (__uint_as_float(nearest_bits[r]) + 2.f * (limit[r] - bound[r])) * widen;
    if (!(f <= cut)) { continue; }
    float const t = direct_sq_distance(x + r * d, centers + ids[i] * d, d);
    atomicMin(best + r,
              (static_cast<unsigned long long>(__float_as_uint(t)) << 32) |
                static_cast<unsigned long long>(static_cast<unsigned>(ids[i])));
  }
}

__global__ void take_labels_kernel(unsigned long long const* best,
                                   int64_t m,
                                   int32_t* labels,
                                   unsigned long long* unusable)
{
  for (int64_t r = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; r < m;
       r += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    if (best[r] == ~0ull) {
      atomicAdd(unusable, 1ull);
      labels[r] = 0;
    } else {
      labels[r] = static_cast<int32_t>(best[r] & 0xffffffffull);
    }
  }
}

// bound[r] = the largest of row r's FP32 distances to its k seeds, raised by the sum's rounding:
// k distinct centroids lie within it, so the k nearest by computed distance do too.
__global__ void seeds_bound_kernel(float const* x,
                                   int64_t m,
                                   int64_t d,
                                   float const* seeds,
                                   int32_t const* seed,
                                   int64_t k,
                                   float inflate,
                                   float* bound)
{
  for (int64_t r = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; r < m;
       r += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float far = 0.f;
    for (int64_t j = 0; j < k; ++j) {
      far = fmaxf(far, direct_sq_distance(x + r * d, seeds + seed[r * k + j] * d, d));
    }
    bound[r] = far * inflate;
  }
}

// order_keys[i] = (row, FP16-computed distance) of candidate i, so that sorting groups a row's
// candidates by that distance; a distance that is not finite is counted in *unusable.
__global__ void route_order_keys_kernel(int32_t const* rows,
                                        float const* dist,
                                        unsigned long long const* count,
                                        unsigned long long capacity,
                                        unsigned long long* order_keys,
                                        int32_t* slots,
                                        unsigned long long* unusable)
{
  auto const n = static_cast<int64_t>(min(*count, capacity));
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float const f = dist[i];
    if (!(f < INFINITY)) { atomicAdd(unusable, 1ull); }
    order_keys[i] = (static_cast<unsigned long long>(static_cast<unsigned>(rows[i])) << 32) |
                    static_cast<unsigned long long>(__float_as_uint(fmaxf(f, 0.f)));
    slots[i] = static_cast<int32_t>(i);
  }
}

// [start[r], end[r]) = row r's run of the sorted candidates.
__global__ void route_runs_kernel(unsigned long long const* sorted,
                                  int64_t n,
                                  int64_t* start,
                                  int64_t* end)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    auto const r = static_cast<int64_t>(sorted[i] >> 32);
    if (i == 0 || (sorted[i - 1] >> 32) != (sorted[i] >> 32)) { start[r] = i; }
    if (i + 1 == n || (sorted[i + 1] >> 32) != (sorted[i] >> 32)) { end[r] = i + 1; }
  }
}

// Within the bound, a candidate's FP16-computed distance is within limit - bound of its FP32 one.
// A centroid c among the row's k nearest that is not among the k smallest FP16 distances has one
// of those k, j, whose FP32 distance is at least c's, so f_c - f_k <= f_c - f_j <= 2 (limit -
// bound): no candidate past f_k + 2 (limit - bound) can be among the k nearest. The cut takes
// twice that margin and widens it by the FP32 sums' rounding; every candidate under it is scored
// in FP32 as (distance, id). A row with fewer than k candidates is counted in *unusable.
__global__ void route_keys_kernel(float const* x,
                                  int64_t d,
                                  float const* centers,
                                  unsigned long long const* sorted,
                                  int32_t const* slots,
                                  int64_t const* ids,
                                  int64_t const* start,
                                  int64_t const* end,
                                  float const* bound,
                                  float const* limit,
                                  int64_t k,
                                  float widen,
                                  int64_t n,
                                  unsigned long long* keys,
                                  unsigned long long* unusable)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    auto const r = static_cast<int64_t>(sorted[i] >> 32);
    keys[i]      = ~0ull;
    if (end[r] - start[r] < k) {
      if (i == start[r]) { atomicAdd(unusable, 1ull); }
      continue;
    }
    float const f_k = __uint_as_float(static_cast<unsigned>(sorted[start[r] + k - 1]));
    float const f   = __uint_as_float(static_cast<unsigned>(sorted[i]));
    float const cut = (f_k + 4.f * (limit[r] - bound[r])) * widen;
    if (!(f <= cut)) { continue; }
    auto const id = ids[slots[i]];
    keys[i] =
      distance_id_key(direct_sq_distance(x + r * d, centers + id * d, d), static_cast<int32_t>(id));
  }
}

// routes row r: its nearest, then the other k - 1 of its k smallest keys by id, as
// gemm_nearest_ids orders them; one warp a row.
__global__ void route_take_kernel(unsigned long long const* keys,
                                  int64_t const* start,
                                  int64_t const* end,
                                  int64_t m,
                                  int64_t k,
                                  int32_t* routes,
                                  unsigned long long* unusable)
{
  constexpr int warp = 32;
  auto const warps   = static_cast<int64_t>(gridDim.x) * (blockDim.x / warp);
  auto const lane    = static_cast<int64_t>(threadIdx.x % warp);
  for (int64_t r = blockIdx.x * (blockDim.x / warp) + threadIdx.x / warp; r < m; r += warps) {
    auto* o                 = routes + r * k;
    unsigned long long prev = 0;
    for (int64_t t = 0; t < k; ++t) {
      auto best = ~0ull;
      for (int64_t p = start[r] + lane; p < end[r]; p += warp) {
        auto const v = keys[p];
        if ((t == 0 || v > prev) && v < best) { best = v; }
      }
      for (int offset = warp / 2; offset > 0; offset /= 2) {
        auto const other = __shfl_xor_sync(0xffffffffu, best, offset);
        best             = other < best ? other : best;
      }
      prev = best;
      if (lane == 0) {
        if (best == ~0ull) { atomicAdd(unusable, 1ull); }
        o[t] = static_cast<int32_t>(best & 0xffffffffull);
      }
    }
    if (lane == 0) {
      for (int64_t a = 2; a < k; ++a) {
        auto const v = o[a];
        auto b       = a;
        for (; b > 1 && o[b - 1] > v; --b) {
          o[b] = o[b - 1];
        }
        o[b] = v;
      }
    }
  }
}

__global__ void zero_rows_to_first_kernel(float const* row_sq, std::int64_t n, std::int32_t* labels)
{
  auto const r = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
  if (r < n && row_sq[r] == 0.f) { labels[r] = 0; }
}

bool is_l2(cuvs::distance::DistanceType metric)
{
  return metric == cuvs::distance::DistanceType::L2Expanded ||
         metric == cuvs::distance::DistanceType::L2SqrtExpanded;
}

}  // namespace

struct centroid_labeler::impl {
  impl(raft::device_resources const& res_,
       cudf::column_view const& centroids_,
       std::int64_t dim_,
       cuvs::distance::DistanceType metric_,
       rmm::device_async_resource_ref mr_)
    : res{res_}, centroids{centroids_}, dim{dim_}, metric{metric_}, mr{mr_}
  {
  }

  raft::device_resources const& res;
  cudf::column_view centroids;
  std::int64_t dim;
  cuvs::distance::DistanceType metric;
  rmm::device_async_resource_ref mr;

  std::int64_t n_centers{0};
  float const* centers{nullptr};
  // Under cosine the filtered path ranks these by L2 from unit rows, which orders them alike.
  std::optional<rmm::device_uvector<float>> unit_centers;
  // The filtered path's view of the centroids; empty when every batch goes to cuVS.
  std::optional<rmm::device_uvector<float>> seeds;
  std::optional<rmm::device_uvector<std::uint16_t>> half;
  std::optional<rmm::device_uvector<float>> half_sq;
  std::optional<rmm::device_uvector<std::int64_t>> identity;
  std::int64_t n_seeds{0};
  float half_error{0}, half_norm{0};
  bool settled{false};
  std::uint64_t filtered_batches{0};

  void predict(float const* x, std::int64_t m, float const* to, std::int64_t n_to, int* labels)
  {
    // cuVS takes no allocator: its scratch comes from the current device resource.
    require_current_device_resource(mr, "k-means predict");
    cuvs::cluster::kmeans::balanced_params params;
    params.metric = metric;
    cuvs::cluster::kmeans::predict(
      res,
      params,
      raft::make_device_matrix_view<float const, std::int64_t>(x, m, dim),
      raft::make_device_matrix_view<float const, std::int64_t>(to, n_to, dim),
      raft::make_device_vector_view<int, std::int64_t>(labels, m));
  }

  /// Each row's nearest centroid by the distance the filtered path re-scores with; @p unit when
  /// @p x and the centroids are unit rows already.
  void nearest(float const* x, std::int64_t m, int* labels, bool unit)
  {
    auto const stream = raft::resource::get_cuda_stream(res);
    if (!settled) {
      predict(x, m, centers, n_centers, labels);
      stream.sync();
      return;
    }
    auto const ids = settled_nearest_ids(
      res,
      raft::make_device_matrix_view<float const, std::int64_t>(centers, n_centers, dim),
      raft::make_device_matrix_view<float const, std::int64_t>(x, m, dim),
      1,
      unit ? cuvs::distance::DistanceType::L2Expanded : metric,
      stream,
      mr);
    CUDF_CUDA_TRY(cudaMemcpyAsync(labels,
                                  ids.data(),
                                  static_cast<std::size_t>(m) * sizeof(std::int32_t),
                                  cudaMemcpyDeviceToDevice,
                                  stream.get()));
    stream.sync();
  }
};

centroid_labeler::centroid_labeler(raft::device_resources const& res,
                                   cudf::column_view const& centroids,
                                   std::int64_t dim,
                                   cuvs::distance::DistanceType metric,
                                   rmm::device_async_resource_ref mr)
  : _impl{std::make_unique<impl>(res, centroids, dim, metric, mr)}
{
  auto& s            = *_impl;
  auto const centers = list_column_as_dataset_view(centroids, dim);
  s.n_centers        = centers.extent(0);
  s.centers          = centers.data_handle();
  if (s.n_centers == 0) { throw std::invalid_argument("centroid_labeler: no centroids"); }
  s.settled         = settles_nearest(metric);
  auto const* off   = std::getenv("SIRIUS_VSS_BOUND_GEMM");
  bool const cosine = metric == cuvs::distance::DistanceType::CosineExpanded;
  if ((off != nullptr && std::strcmp(off, "0") == 0) || !(is_l2(metric) || cosine) ||
      !bound_filter_f16_supports(dim) || s.n_centers < kMinFilteredCentroids) {
    return;
  }
  auto const stream = raft::resource::get_cuda_stream(res);
  auto const n      = s.n_centers;
  if (cosine) {
    s.unit_centers.emplace(static_cast<std::size_t>(n * dim), stream, mr);
    // Labeling is not a cosine distance: a zero row keeps no direction and takes the first list.
    normalize_rows(s.centers, n, dim, s.unit_centers->data(), stream, false);
    s.centers = s.unit_centers->data();
  }
  rmm::device_uvector<std::uint16_t> half(static_cast<std::size_t>(n * dim), stream, mr);
  rmm::device_uvector<float> half_sq(static_cast<std::size_t>(n), stream, mr);
  rmm::device_uvector<unsigned int> extremes(2, stream, mr);
  CUDF_CUDA_TRY(cudaMemsetAsync(extremes.data(), 0, 2 * sizeof(unsigned int), stream.get()));
  narrow_to_float16(s.centers, n * dim, half.data(), stream);
  half_rows_norms(s.centers,
                  half.data(),
                  n,
                  dim,
                  half_sq.data(),
                  nullptr,
                  extremes.data(),
                  extremes.data() + 1,
                  stream);
  s.n_seeds = (n + kSeedStride - 1) / kSeedStride;
  std::vector<std::int64_t> picked(static_cast<std::size_t>(s.n_seeds));
  for (std::int64_t i = 0; i < s.n_seeds; ++i) {
    picked[static_cast<std::size_t>(i)] = i * kSeedStride;
  }
  rmm::device_uvector<std::int64_t> picked_d(picked.size(), stream, mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(picked_d.data(),
                                picked.data(),
                                picked.size() * sizeof(std::int64_t),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  rmm::device_uvector<float> seeds(static_cast<std::size_t>(s.n_seeds * dim), stream, mr);
  gather_rows(s.centers, dim, picked_d.data(), s.n_seeds, seeds.data(), stream);
  unsigned int bits[2] = {0, 0};
  CUDF_CUDA_TRY(
    cudaMemcpyAsync(bits, extremes.data(), sizeof(bits), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  float max_sq = 0.f;
  std::memcpy(&s.half_error, &bits[0], sizeof(float));
  std::memcpy(&max_sq, &bits[1], sizeof(float));
  s.half_norm = std::sqrt(max_sq);
  // A centroid component past half's range rounds to infinity, and nothing can be bounded.
  if (!(s.half_norm < 65504.f)) { return; }
  s.seeds.emplace(std::move(seeds));
  s.half.emplace(std::move(half));
  s.half_sq.emplace(std::move(half_sq));
}

std::uint64_t centroid_labeler::filtered_route_batches() const { return _impl->filtered_batches; }

centroid_labeler::~centroid_labeler() = default;

void centroid_labeler::label(cudf::column_view const& vectors, std::int32_t* labels)
{
  auto& s            = *_impl;
  auto const queries = list_column_as_dataset_view(vectors, s.dim);
  auto const total   = static_cast<std::int64_t>(queries.extent(0));
  if (total == 0) { return; }
  auto const stream = raft::resource::get_cuda_stream(s.res);
  auto const dim    = s.dim;
  if (!s.seeds) {
    for (std::int64_t at = 0; at < total; at += kLabelBatch) {
      s.nearest(
        queries.data_handle() + at * dim, std::min(kLabelBatch, total - at), labels + at, false);
    }
    return;
  }
  auto const mr    = s.mr;
  auto const batch = std::min(total, kLabelBatch);
  if (!s.identity || static_cast<std::int64_t>(s.identity->size()) < batch) {
    std::vector<std::int64_t> rows(static_cast<std::size_t>(batch));
    for (std::int64_t i = 0; i < batch; ++i) {
      rows[static_cast<std::size_t>(i)] = i;
    }
    s.identity.emplace(rows.size(), stream, mr);
    CUDF_CUDA_TRY(cudaMemcpyAsync(s.identity->data(),
                                  rows.data(),
                                  rows.size() * sizeof(std::int64_t),
                                  cudaMemcpyHostToDevice,
                                  stream.get()));
    stream.sync();
  }
  auto const rows_sz = static_cast<std::size_t>(batch);
  rmm::device_uvector<int> seed(rows_sz, stream, mr);
  rmm::device_uvector<float> bound(rows_sz, stream, mr), limit(rows_sz, stream, mr);
  rmm::device_uvector<float> x_sq(rows_sz, stream, mr), x_error(rows_sz, stream, mr);
  rmm::device_uvector<std::uint16_t> x_half(static_cast<std::size_t>(batch * dim), stream, mr);
  rmm::device_uvector<unsigned> nearest_bits(rows_sz, stream, mr);
  rmm::device_uvector<unsigned long long> best(rows_sz, stream, mr);
  rmm::device_uvector<unsigned long long> unusable(1, stream, mr);
  bound_candidates candidates(batch * kCandidatesPerRow, stream, mr);
  auto const capacity = static_cast<unsigned long long>(candidates.capacity());
  // The FP32 sum of d squared differences is within this of the true distance, relatively.
  float const gamma = 2.f * static_cast<float>(dim) * 5.9604645e-8f;
  std::optional<rmm::device_uvector<float>> unit_rows;
  if (s.unit_centers) { unit_rows.emplace(static_cast<std::size_t>(batch * dim), stream, mr); }

  for (std::int64_t at = 0; at < total; at += batch) {
    auto const m  = std::min(batch, total - at);
    auto const* x = queries.data_handle() + at * dim;
    if (unit_rows) {
      normalize_rows(x, m, dim, unit_rows->data(), stream, false);
      x = unit_rows->data();
    }
    s.predict(x, m, s.seeds->data(), s.n_seeds, seed.data());
    seed_bound_kernel<<<label_grid(m), kLabelBlock, 0, stream.get()>>>(
      x, m, dim, s.seeds->data(), seed.data(), 1.f + 2.f * gamma, bound.data());
    CUDF_CHECK_CUDA(stream.get());
    narrow_to_float16(x, m * dim, x_half.data(), stream);
    half_rows_norms(
      x, x_half.data(), m, dim, x_sq.data(), x_error.data(), nullptr, nullptr, stream);
    float16_bound_limit(bound.data(),
                        x_sq.data(),
                        x_error.data(),
                        s.half_error,
                        s.half_norm,
                        dim,
                        m,
                        limit.data(),
                        stream);
    CUDF_CUDA_TRY(
      cudaMemsetAsync(candidates.count.data(), 0, sizeof(unsigned long long), stream.get()));
    CUDF_CUDA_TRY(cudaMemsetAsync(unusable.data(), 0, sizeof(unsigned long long), stream.get()));
    reset_rows_kernel<<<label_grid(m), kLabelBlock, 0, stream.get()>>>(
      nearest_bits.data(), best.data(), m);
    bound_filter_f16(s.half->data(),
                     s.half_sq->data(),
                     s.n_centers,
                     0,
                     x_half.data(),
                     x_sq.data(),
                     s.identity->data(),
                     m,
                     dim,
                     limit.data(),
                     candidates,
                     stream);
    auto const grid = label_grid(static_cast<std::int64_t>(capacity));
    nearest_filtered_kernel<<<grid, kLabelBlock, 0, stream.get()>>>(candidates.rows.data(),
                                                                    candidates.distances.data(),
                                                                    candidates.count.data(),
                                                                    capacity,
                                                                    nearest_bits.data(),
                                                                    unusable.data());
    rescore_kernel<<<grid, kLabelBlock, 0, stream.get()>>>(x,
                                                           dim,
                                                           s.centers,
                                                           candidates.rows.data(),
                                                           candidates.ids.data(),
                                                           candidates.distances.data(),
                                                           candidates.count.data(),
                                                           capacity,
                                                           nearest_bits.data(),
                                                           bound.data(),
                                                           limit.data(),
                                                           1.f + 4.f * gamma + 1e-6f,
                                                           best.data());
    take_labels_kernel<<<label_grid(m), kLabelBlock, 0, stream.get()>>>(
      best.data(), m, labels + at, unusable.data());
    // A zero row has no direction, and every centroid is equally far from it but for rounding. It
    // takes the first list, as cuVS's nearest does, which is the one a zero probe row reaches.
    if (unit_rows) {
      zero_rows_to_first_kernel<<<label_grid(m), kLabelBlock, 0, stream.get()>>>(
        x_sq.data(), m, labels + at);
    }
    CUDF_CHECK_CUDA(stream.get());
    unsigned long long passed = 0, bad = 0;
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      &passed, candidates.count.data(), sizeof(passed), cudaMemcpyDeviceToHost, stream.get()));
    CUDF_CUDA_TRY(
      cudaMemcpyAsync(&bad, unusable.data(), sizeof(bad), cudaMemcpyDeviceToHost, stream.get()));
    stream.sync();
    // More candidates than the buffer holds, a value past half's range, or a device without
    // the tensor-core kernel: this batch is ranked in FP32.
    if (passed > capacity || bad != 0) {
      s.nearest(x, m, labels + at, unit_rows.has_value());
      if (unit_rows) {
        zero_rows_to_first_kernel<<<label_grid(m), kLabelBlock, 0, stream.get()>>>(
          x_sq.data(), m, labels + at);
        CUDF_CHECK_CUDA(stream.get());
        stream.sync();
      }
    }
  }
}

std::size_t centroid_labeler_route_bytes(std::int64_t rows,
                                         std::int64_t centroids,
                                         std::int64_t dim,
                                         std::int64_t k,
                                         cuvs::distance::DistanceType metric)
{
  if (rows <= 0 || centroids <= 0 || k <= 0) { return 0; }
  auto const d       = static_cast<std::size_t>(dim);
  auto const n       = static_cast<std::size_t>(centroids);
  auto const n_seeds = (centroids + kSeedStride - 1) / kSeedStride;
  // The labeler's FP16 centroids, their norms and the seeds.
  auto const own = n * d * 2 + n * 4 + static_cast<std::size_t>(n_seeds) * d * 4 +
                   static_cast<std::size_t>(kLabelBatch) * sizeof(std::int64_t);
  auto const ranked_alone =
    nearest_centroid_ids_bytes(std::min(rows, kLabelBatch), centroids, dim, k, metric);
  if (!is_l2(metric) || k > n_seeds || k >= centroids) { return own + ranked_alone; }
  auto const per_row  = 4 * kSeedStride * k + 16;
  auto const rows_cap = std::min(
    rows, std::clamp<std::int64_t>(kLabelBatch * kCandidatesPerRow / per_row, 1024, kLabelBatch));
  auto const slots = static_cast<std::size_t>(rows_cap * per_row);
  // Per slot: the candidate (row, id, distance), the sort's keys and slots in and out, the
  // (distance, id) key, and the sort's scratch.
  auto const filtered = slots * (16 + 16 + 8 + 8 + 12) +
                        static_cast<std::size_t>(rows_cap) * (6 * sizeof(float) + 2 * d);
  // A batch's seed ranking is held while it falls back to the FP32 ranking.
  auto const seeds = gemm_nearest_ids_bytes(rows_cap, n_seeds, dim, k) +
                     static_cast<std::size_t>(rows_cap * k) * sizeof(std::int32_t);
  auto const ranked = nearest_centroid_ids_bytes(rows_cap, centroids, dim, k, metric);
  return own + std::max(ranked_alone, filtered + seeds + ranked);
}

void centroid_labeler::route(cudf::column_view const& vectors, std::int64_t k, std::int32_t* routes)
{
  auto& s            = *_impl;
  auto const queries = list_column_as_dataset_view(vectors, s.dim);
  auto const total   = static_cast<std::int64_t>(queries.extent(0));
  if (total == 0) { return; }
  auto const stream = raft::resource::get_cuda_stream(s.res);
  auto const dim    = s.dim;
  auto const mr     = s.mr;
  auto const ranked = [&](float const* x, std::int64_t m, std::int32_t* out) {
    auto const ids =
      nearest_centroid_ids(s.res,
                           raft::make_device_matrix_view<float const, std::int64_t>(x, m, dim),
                           s.centroids,
                           dim,
                           k,
                           s.metric,
                           stream,
                           mr);
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      out, ids.data(), ids.size() * sizeof(std::int32_t), cudaMemcpyDeviceToDevice, stream.get()));
    stream.sync();
  };
  static bool const filtered_on = [] {
    auto const* v = std::getenv("SIRIUS_VSS_FILTERED_ROUTES");
    return v == nullptr || std::string_view{v} != "0";
  }();
  bool const filtered = filtered_on && s.seeds && is_l2(s.metric) && !s.unit_centers && k >= 1 &&
                        k <= s.n_seeds && k < s.n_centers;
  // Rows per launch, so the candidate buffer is the labeler's whatever k.
  auto const per_row = 4 * kSeedStride * k + 16;
  auto const batch =
    std::clamp<std::int64_t>(kLabelBatch * kCandidatesPerRow / per_row, 1024, kLabelBatch);
  if (!filtered) {
    for (std::int64_t at = 0; at < total; at += kLabelBatch) {
      ranked(queries.data_handle() + at * dim, std::min(kLabelBatch, total - at), routes + at * k);
    }
    return;
  }
  auto const rows_cap = std::min(total, batch);
  if (!s.identity || static_cast<std::int64_t>(s.identity->size()) < rows_cap) {
    std::vector<std::int64_t> rows(static_cast<std::size_t>(rows_cap));
    for (std::int64_t i = 0; i < rows_cap; ++i) {
      rows[static_cast<std::size_t>(i)] = i;
    }
    s.identity.emplace(rows.size(), stream, mr);
    CUDF_CUDA_TRY(cudaMemcpyAsync(s.identity->data(),
                                  rows.data(),
                                  rows.size() * sizeof(std::int64_t),
                                  cudaMemcpyHostToDevice,
                                  stream.get()));
    stream.sync();
  }
  auto const rows_sz = static_cast<std::size_t>(rows_cap);
  rmm::device_uvector<float> bound(rows_sz, stream, mr), limit(rows_sz, stream, mr);
  rmm::device_uvector<float> x_sq(rows_sz, stream, mr), x_error(rows_sz, stream, mr);
  rmm::device_uvector<std::uint16_t> x_half(static_cast<std::size_t>(rows_cap * dim), stream, mr);
  rmm::device_uvector<std::int64_t> start(rows_sz, stream, mr), end(rows_sz, stream, mr);
  rmm::device_uvector<unsigned long long> unusable(1, stream, mr);
  bound_candidates candidates(rows_cap * per_row, stream, mr);
  auto const capacity = static_cast<unsigned long long>(candidates.capacity());
  rmm::device_uvector<unsigned long long> order_in(capacity, stream, mr),
    order_out(capacity, stream, mr);
  rmm::device_uvector<std::int32_t> slot_in(capacity, stream, mr), slot_out(capacity, stream, mr);
  rmm::device_uvector<unsigned long long> keys(capacity, stream, mr);
  float const gamma = 2.f * static_cast<float>(dim) * 5.9604645e-8f;
  int row_bits      = 1;
  while ((std::int64_t{1} << row_bits) < rows_cap) {
    ++row_bits;
  }
  std::size_t sort_bytes = 0;
  CUDF_CUDA_TRY(cub::DeviceRadixSort::SortPairs(nullptr,
                                                sort_bytes,
                                                order_in.data(),
                                                order_out.data(),
                                                slot_in.data(),
                                                slot_out.data(),
                                                static_cast<std::int64_t>(capacity),
                                                0,
                                                32 + row_bits,
                                                stream.get()));
  rmm::device_buffer sort_scratch(sort_bytes, stream, mr);
  auto const seeds =
    raft::make_device_matrix_view<float const, std::int64_t>(s.seeds->data(), s.n_seeds, dim);

  for (std::int64_t at = 0; at < total; at += rows_cap) {
    auto const m  = std::min(rows_cap, total - at);
    auto const* x = queries.data_handle() + at * dim;
    auto* out     = routes + at * k;
    auto const seed =
      settled_nearest_ids(s.res,
                          seeds,
                          raft::make_device_matrix_view<float const, std::int64_t>(x, m, dim),
                          k,
                          cuvs::distance::DistanceType::L2Expanded,
                          stream,
                          mr);
    seeds_bound_kernel<<<label_grid(m), kLabelBlock, 0, stream.get()>>>(
      x, m, dim, s.seeds->data(), seed.data(), k, 1.f + 2.f * gamma, bound.data());
    CUDF_CHECK_CUDA(stream.get());
    narrow_to_float16(x, m * dim, x_half.data(), stream);
    half_rows_norms(
      x, x_half.data(), m, dim, x_sq.data(), x_error.data(), nullptr, nullptr, stream);
    float16_bound_limit(bound.data(),
                        x_sq.data(),
                        x_error.data(),
                        s.half_error,
                        s.half_norm,
                        dim,
                        m,
                        limit.data(),
                        stream);
    CUDF_CUDA_TRY(
      cudaMemsetAsync(candidates.count.data(), 0, sizeof(unsigned long long), stream.get()));
    CUDF_CUDA_TRY(cudaMemsetAsync(unusable.data(), 0, sizeof(unsigned long long), stream.get()));
    CUDF_CUDA_TRY(cudaMemsetAsync(start.data(), 0, rows_sz * sizeof(std::int64_t), stream.get()));
    CUDF_CUDA_TRY(cudaMemsetAsync(end.data(), 0, rows_sz * sizeof(std::int64_t), stream.get()));
    bound_filter_f16(s.half->data(),
                     s.half_sq->data(),
                     s.n_centers,
                     0,
                     x_half.data(),
                     x_sq.data(),
                     s.identity->data(),
                     m,
                     dim,
                     limit.data(),
                     candidates,
                     stream);
    unsigned long long passed = 0;
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      &passed, candidates.count.data(), sizeof(passed), cudaMemcpyDeviceToHost, stream.get()));
    stream.sync();
    // More candidates than the buffer holds, a value past half's range, or a row the filter
    // could not settle: this batch is ranked in FP32 over every centroid.
    if (passed > capacity) {
      ranked(x, m, out);
      continue;
    }
    auto const n    = static_cast<std::int64_t>(passed);
    auto const grid = label_grid(std::max<std::int64_t>(n, 1));
    route_order_keys_kernel<<<grid, kLabelBlock, 0, stream.get()>>>(candidates.rows.data(),
                                                                    candidates.distances.data(),
                                                                    candidates.count.data(),
                                                                    capacity,
                                                                    order_in.data(),
                                                                    slot_in.data(),
                                                                    unusable.data());
    CUDF_CHECK_CUDA(stream.get());
    CUDF_CUDA_TRY(cub::DeviceRadixSort::SortPairs(sort_scratch.data(),
                                                  sort_bytes,
                                                  order_in.data(),
                                                  order_out.data(),
                                                  slot_in.data(),
                                                  slot_out.data(),
                                                  n,
                                                  0,
                                                  32 + row_bits,
                                                  stream.get()));
    route_runs_kernel<<<grid, kLabelBlock, 0, stream.get()>>>(
      order_out.data(), n, start.data(), end.data());
    route_keys_kernel<<<grid, kLabelBlock, 0, stream.get()>>>(x,
                                                              dim,
                                                              s.centers,
                                                              order_out.data(),
                                                              slot_out.data(),
                                                              candidates.ids.data(),
                                                              start.data(),
                                                              end.data(),
                                                              bound.data(),
                                                              limit.data(),
                                                              k,
                                                              1.f + 4.f * gamma + 1e-6f,
                                                              n,
                                                              keys.data(),
                                                              unusable.data());
    route_take_kernel<<<label_grid(m * 32), kLabelBlock, 0, stream.get()>>>(
      keys.data(), start.data(), end.data(), m, k, out, unusable.data());
    CUDF_CHECK_CUDA(stream.get());
    unsigned long long bad = 0;
    CUDF_CUDA_TRY(
      cudaMemcpyAsync(&bad, unusable.data(), sizeof(bad), cudaMemcpyDeviceToHost, stream.get()));
    stream.sync();
    if (bad != 0) {
      ranked(x, m, out);
      continue;
    }
    ++s.filtered_batches;
  }
}

}  // namespace sirius::vss
