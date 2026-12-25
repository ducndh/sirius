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

// test
#include "utils/test_current_device_resource.hpp"

#include <catch.hpp>

// sirius
#include <cuda/vss/cudf_raft_interop.hpp>

#include <vss/cluster_lists.hpp>
#include <vss/routed_edges.hpp>
#include <vss/vector_clustering.hpp>

// raft
#include <raft/core/device_mdspan.hpp>
#include <raft/core/device_resources.hpp>

// cudf
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

// rmm
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using sirius::vss::assign_to_centroids;
using sirius::vss::assignment_spec;
using sirius::vss::clustering_spec;
using sirius::vss::resolve_n_clusters;
using sirius::vss::resolve_train_rows;
using sirius::vss::train_centroids;
using Metric = cuvs::distance::DistanceType;

// A Sirius ARRAY<FLOAT>[dim] column: cudf LIST over a contiguous, uniform FLOAT32 child.
std::unique_ptr<cudf::column> make_vectors(std::vector<float> const& values, cudf::size_type dim)
{
  auto const n_rows = static_cast<cudf::size_type>(values.size()) / dim;
  auto child        = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::FLOAT32}, n_rows * dim, cudf::mask_state::UNALLOCATED);
  cudaMemcpy(child->mutable_view().data<float>(),
             values.data(),
             sizeof(float) * values.size(),
             cudaMemcpyHostToDevice);

  std::vector<std::int32_t> offsets(n_rows + 1);
  for (cudf::size_type i = 0; i <= n_rows; ++i) {
    offsets[i] = i * dim;
  }
  auto offsets_col = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, n_rows + 1, cudf::mask_state::UNALLOCATED);
  cudaMemcpy(offsets_col->mutable_view().data<std::int32_t>(),
             offsets.data(),
             sizeof(std::int32_t) * offsets.size(),
             cudaMemcpyHostToDevice);

  return cudf::make_lists_column(n_rows,
                                 std::move(offsets_col),
                                 std::move(child),
                                 0,
                                 cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
}

template <typename T>
std::vector<T> to_host(cudf::column_view const& col)
{
  std::vector<T> host(col.size());
  cudaMemcpy(host.data(), col.data<T>(), sizeof(T) * host.size(), cudaMemcpyDeviceToHost);
  return host;
}

// Two tight, well-separated groups in 2-D: rows 0-3 near the origin, rows 4-7 near (10,10).
std::vector<float> two_group_dataset()
{
  return {0.0f,
          0.0f,
          1.0f,
          0.0f,
          0.0f,
          1.0f,
          1.0f,
          1.0f,
          10.0f,
          10.0f,
          11.0f,
          10.0f,
          10.0f,
          11.0f,
          11.0f,
          11.0f};
}

}  // namespace

TEST_CASE("resolve_n_clusters defaults to sqrt(n_rows) and clamps", "[vss]")
{
  CHECK(resolve_n_clusters(0, 10000) == 100);
  CHECK(resolve_n_clusters(7, 10000) == 7);
  CHECK(resolve_n_clusters(0, 0) == 0);
  // A request larger than the table cannot be honoured: k-means needs a row per centroid.
  CHECK(resolve_n_clusters(50, 8) == 8);
  CHECK(resolve_n_clusters(0, 1) == 1);
}

TEST_CASE("resolve_train_rows never trains on fewer rows than centroids", "[vss]")
{
  CHECK(resolve_train_rows(0, 1000000, 100) == 12800);
  CHECK(resolve_train_rows(5000, 1000000, 100) == 5000);
  // Defaults that overshoot the table fall back to the whole table, not to an error.
  CHECK(resolve_train_rows(0, 1000, 100) == 1000);
  // A request below the centroid count would leave centroids untrainable.
  CHECK(resolve_train_rows(10, 1000, 100) == 100);
}

TEST_CASE("resolve_train_rows keeps the sample within one column", "[vss]")
{
  constexpr std::int64_t max_values = std::numeric_limits<cudf::size_type>::max();
  for (std::int64_t const dim : {1024, 1536, 2048, 4096}) {
    for (std::int64_t const n_clusters : {16384, 20000}) {
      for (std::int64_t const asked : {std::int64_t{0}, std::int64_t{100'000'000}}) {
        INFO(dim << " values, " << n_clusters << " clusters, " << asked << " rows asked");
        auto const rows = resolve_train_rows(asked, 100'000'000, n_clusters, dim);
        CHECK(rows >= n_clusters);
        CHECK(rows * dim <= max_values);
      }
    }
  }
  CHECK(resolve_train_rows(0, 1000000, 100, 2048) == 12800);
  CHECK_THROWS_AS(resolve_train_rows(0, 100'000'000, 2'000'000, 2048), std::invalid_argument);
}

TEST_CASE("train_centroids places one centroid per separated group", "[vss]")
{
  constexpr cudf::size_type dim = 2;
  auto const stream             = cudf::get_default_stream();
  auto const mr                 = cudf::get_current_device_resource_ref();
  raft::device_resources res{stream};

  auto const vectors = make_vectors(two_group_dataset(), dim);

  clustering_spec spec;
  spec.n_clusters = 2;
  spec.metric     = Metric::L2SqrtExpanded;
  auto centroids  = train_centroids({vectors->view()}, dim, spec, stream, mr);

  REQUIRE(centroids->size() == 2);
  auto const values = to_host<float>(cudf::lists_column_view(centroids->view()).child());
  REQUIRE(values.size() == 4);

  // Which centroid lands on which group is not fixed, so check the set rather than the order.
  auto const near_origin   = [](float x, float y) { return x < 5.0f && y < 5.0f; };
  auto const near_ten      = [](float x, float y) { return x > 5.0f && y > 5.0f; };
  bool const first_origin  = near_origin(values[0], values[1]) && near_ten(values[2], values[3]);
  bool const second_origin = near_origin(values[2], values[3]) && near_ten(values[0], values[1]);
  CHECK((first_origin || second_origin));
}

TEST_CASE("train_centroids samples across every chunk", "[vss]")
{
  constexpr cudf::size_type dim = 2;
  auto const stream             = cudf::get_default_stream();
  auto const mr                 = cudf::get_current_device_resource_ref();
  raft::device_resources res{stream};

  // One group per chunk, so a fit that read only the first chunk could not place a centroid
  // on the second group.
  auto const chunk_a = make_vectors({0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f}, dim);
  auto const chunk_b = make_vectors({10.0f, 10.0f, 11.0f, 10.0f, 10.0f, 11.0f, 11.0f, 11.0f}, dim);

  clustering_spec spec;
  spec.n_clusters = 2;
  spec.train_rows = 4;
  spec.metric     = Metric::L2SqrtExpanded;
  auto centroids  = train_centroids({chunk_a->view(), chunk_b->view()}, dim, spec, stream, mr);

  REQUIRE(centroids->size() == 2);
  auto const values = to_host<float>(cudf::lists_column_view(centroids->view()).child());
  auto const max_x  = std::max(values[0], values[2]);
  CHECK(max_x > 5.0f);
}

TEST_CASE("train_centroids rejects an empty dataset", "[vss]")
{
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  clustering_spec spec;
  spec.n_clusters = 2;
  CHECK_THROWS_AS(train_centroids({}, 2, spec, stream, mr), std::invalid_argument);
}

TEST_CASE("assign_to_centroids emits one edge per row at n_probes 1", "[vss]")
{
  constexpr cudf::size_type dim = 2;
  auto const stream             = cudf::get_default_stream();
  auto const mr                 = cudf::get_current_device_resource_ref();
  raft::device_resources res{stream};

  auto const vectors   = make_vectors(two_group_dataset(), dim);
  auto const centroids = make_vectors({0.5f, 0.5f, 10.5f, 10.5f}, dim);

  assignment_spec spec;
  spec.n_probes         = 1;
  auto const assignment = assign_to_centroids(
    res, vectors->view(), centroids->view(), dim, spec, 0, Metric::L2SqrtExpanded, stream, mr);
  stream.sync();

  REQUIRE(assignment.row_ids->size() == 8);
  auto const rows     = to_host<std::int64_t>(assignment.row_ids->view());
  auto const clusters = to_host<std::int32_t>(assignment.cluster_ids->view());
  for (std::int64_t i = 0; i < 8; ++i) {
    CHECK(rows[i] == i);
    CHECK(clusters[i] == (i < 4 ? 0 : 1));
  }
}

TEST_CASE("assign_to_centroids offsets row ids by the chunk base", "[vss]")
{
  constexpr cudf::size_type dim = 2;
  auto const stream             = cudf::get_default_stream();
  auto const mr                 = cudf::get_current_device_resource_ref();
  raft::device_resources res{stream};

  auto const vectors   = make_vectors({0.0f, 0.0f, 10.0f, 10.0f}, dim);
  auto const centroids = make_vectors({0.5f, 0.5f, 10.5f, 10.5f}, dim);

  assignment_spec spec;
  spec.n_probes         = 1;
  auto const assignment = assign_to_centroids(
    res, vectors->view(), centroids->view(), dim, spec, 1000, Metric::L2SqrtExpanded, stream, mr);
  stream.sync();

  auto const rows = to_host<std::int64_t>(assignment.row_ids->view());
  REQUIRE(rows.size() == 2);
  CHECK(rows[0] == 1000);
  CHECK(rows[1] == 1001);
}

TEST_CASE("assign_to_centroids repeats a row once per probe and orders by distance", "[vss]")
{
  constexpr cudf::size_type dim = 2;
  auto const stream             = cudf::get_default_stream();
  auto const mr                 = cudf::get_current_device_resource_ref();
  raft::device_resources res{stream};

  auto const vectors   = make_vectors({0.0f, 0.0f}, dim);
  auto const centroids = make_vectors({0.5f, 0.5f, 10.5f, 10.5f, 100.5f, 100.5f}, dim);

  assignment_spec spec;
  spec.n_probes         = 3;
  auto const assignment = assign_to_centroids(
    res, vectors->view(), centroids->view(), dim, spec, 0, Metric::L2SqrtExpanded, stream, mr);
  stream.sync();

  REQUIRE(assignment.row_ids->size() == 3);
  auto const rows      = to_host<std::int64_t>(assignment.row_ids->view());
  auto const clusters  = to_host<std::int32_t>(assignment.cluster_ids->view());
  auto const distances = to_host<float>(assignment.distances->view());
  CHECK(rows == std::vector<std::int64_t>{0, 0, 0});
  CHECK(clusters == std::vector<std::int32_t>{0, 1, 2});
  CHECK(distances[0] < distances[1]);
  CHECK(distances[1] < distances[2]);
}

TEST_CASE("assign_to_centroids caps probes at the centroid count", "[vss]")
{
  constexpr cudf::size_type dim = 2;
  auto const stream             = cudf::get_default_stream();
  auto const mr                 = cudf::get_current_device_resource_ref();
  raft::device_resources res{stream};

  auto const vectors   = make_vectors({0.0f, 0.0f}, dim);
  auto const centroids = make_vectors({0.5f, 0.5f, 10.5f, 10.5f}, dim);

  assignment_spec spec;
  spec.n_probes         = 10;
  auto const assignment = assign_to_centroids(
    res, vectors->view(), centroids->view(), dim, spec, 0, Metric::L2SqrtExpanded, stream, mr);
  stream.sync();

  CHECK(assignment.row_ids->size() == 2);
}

TEST_CASE("assign_to_centroids radius mode keeps only near-tied centroids", "[vss]")
{
  constexpr cudf::size_type dim = 2;
  auto const stream             = cudf::get_default_stream();
  auto const mr                 = cudf::get_current_device_resource_ref();
  raft::device_resources res{stream};

  // The query sits at (0,0): centroid 0 is at distance 1, centroid 1 at 1.1, centroid 2 at 50.
  auto const vectors   = make_vectors({0.0f, 0.0f}, dim);
  auto const centroids = make_vectors({1.0f, 0.0f, 1.1f, 0.0f, 50.0f, 0.0f}, dim);

  assignment_spec spec;
  spec.radius_factor    = 0.2;  // keeps everything within 1.2x of the nearest
  spec.max_probes       = 3;
  auto const assignment = assign_to_centroids(
    res, vectors->view(), centroids->view(), dim, spec, 0, Metric::L2SqrtExpanded, stream, mr);
  stream.sync();

  REQUIRE(assignment.row_ids->size() == 2);
  auto const clusters = to_host<std::int32_t>(assignment.cluster_ids->view());
  CHECK(clusters == std::vector<std::int32_t>{0, 1});
}

TEST_CASE("assign_to_centroids radius mode always keeps the nearest centroid", "[vss]")
{
  constexpr cudf::size_type dim = 2;
  auto const stream             = cudf::get_default_stream();
  auto const mr                 = cudf::get_current_device_resource_ref();
  raft::device_resources res{stream};

  auto const vectors   = make_vectors({0.0f, 0.0f, 100.0f, 100.0f}, dim);
  auto const centroids = make_vectors({1.0f, 0.0f, 50.0f, 0.0f, 90.0f, 90.0f}, dim);

  // A zero radius admits nothing beyond the nearest, which is the tightest setting that must
  // still leave every row present in the assignment.
  assignment_spec spec;
  spec.radius_factor    = 0.000001;
  spec.max_probes       = 3;
  auto const assignment = assign_to_centroids(
    res, vectors->view(), centroids->view(), dim, spec, 0, Metric::L2SqrtExpanded, stream, mr);
  stream.sync();

  REQUIRE(assignment.row_ids->size() == 2);
  auto const rows     = to_host<std::int64_t>(assignment.row_ids->view());
  auto const clusters = to_host<std::int32_t>(assignment.cluster_ids->view());
  CHECK(rows == std::vector<std::int64_t>{0, 1});
  CHECK(clusters == std::vector<std::int32_t>{0, 2});
}

TEST_CASE("assign_to_centroids round-trips centroids trained by train_centroids", "[vss]")
{
  constexpr cudf::size_type dim = 2;
  auto const stream             = cudf::get_default_stream();
  auto const mr                 = cudf::get_current_device_resource_ref();
  raft::device_resources res{stream};

  auto const vectors = make_vectors(two_group_dataset(), dim);

  clustering_spec spec;
  spec.n_clusters      = 2;
  spec.metric          = Metric::L2SqrtExpanded;
  auto const centroids = train_centroids({vectors->view()}, dim, spec, stream, mr);

  assignment_spec assign;
  assign.n_probes       = 1;
  auto const assignment = assign_to_centroids(
    res, vectors->view(), centroids->view(), dim, assign, 0, spec.metric, stream, mr);
  stream.sync();

  REQUIRE(assignment.cluster_ids->size() == 8);
  auto const clusters = to_host<std::int32_t>(assignment.cluster_ids->view());
  // Each separated group must land wholly in one cluster, and the two groups in different ones.
  CHECK(std::all_of(
    clusters.begin(), clusters.begin() + 4, [&](std::int32_t c) { return c == clusters[0]; }));
  CHECK(std::all_of(
    clusters.begin() + 4, clusters.end(), [&](std::int32_t c) { return c == clusters[4]; }));
  CHECK(clusters[0] != clusters[4]);
}

// The list build square-roots whichever maximum these report into max_row_norm, which bounds the
// FP16 filter; both must report the squared norm, or rows of norm above 1 get too tight a bound.
TEST_CASE("half and FP32 row norms report the same largest squared norm", "[vss]")
{
  constexpr std::int64_t dim  = 16;
  constexpr std::int64_t rows = 2;
  auto const stream           = cudf::get_default_stream();
  // Integer components round to half exactly, so both norms are exactly 3^2 and 40^2.
  std::vector<float> host(rows * dim, 0.f);
  host[0]       = 3.f;
  host[dim + 1] = 40.f;

  rmm::device_uvector<float> x(host.size(), stream);
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    x.data(), host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice, stream.get()));
  rmm::device_uvector<std::uint16_t> h(host.size(), stream);
  sirius::vss::narrow_to_float16(x.data(), rows * dim, h.data(), stream);
  rmm::device_uvector<float> sq(rows, stream);
  rmm::device_uvector<unsigned int> bits(2, stream);
  CUDF_CUDA_TRY(cudaMemsetAsync(bits.data(), 0, 2 * sizeof(unsigned int), stream.get()));

  sirius::vss::half_rows_norms(
    x.data(), h.data(), rows, dim, sq.data(), nullptr, nullptr, bits.data(), stream);
  sirius::vss::float_row_sq_norms(x.data(), rows, dim, sq.data(), bits.data() + 1, stream);

  std::vector<unsigned int> out(2);
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    out.data(), bits.data(), 2 * sizeof(unsigned int), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  float half_max = 0.f, fp32_max = 0.f;
  std::memcpy(&half_max, &out[0], sizeof(float));
  std::memcpy(&fp32_max, &out[1], sizeof(float));
  CHECK(half_max == 1600.f);
  CHECK(fp32_max == 1600.f);
}

namespace {

// The label the list build promises: the centroid at the smallest FP32 squared distance, summed
// in component order with fused multiply-adds, the lowest-numbered of equals.
std::vector<std::int32_t> nearest_by_hand(std::vector<float> const& rows,
                                          std::vector<float> const& centers,
                                          std::int64_t dim)
{
  auto const n = static_cast<std::int64_t>(rows.size()) / dim;
  auto const k = static_cast<std::int64_t>(centers.size()) / dim;
  std::vector<std::int32_t> labels(static_cast<std::size_t>(n));
  for (std::int64_t r = 0; r < n; ++r) {
    float best = INFINITY;
    for (std::int64_t c = 0; c < k; ++c) {
      float acc = 0.f;
      for (std::int64_t j = 0; j < dim; ++j) {
        float const e = rows[static_cast<std::size_t>(r * dim + j)] -
                        centers[static_cast<std::size_t>(c * dim + j)];
        acc = std::fmaf(e, e, acc);
      }
      if (acc < best) {
        best                                = acc;
        labels[static_cast<std::size_t>(r)] = static_cast<std::int32_t>(c);
      }
    }
  }
  return labels;
}

std::vector<std::int32_t> labels_of(std::vector<float> const& rows,
                                    std::vector<float> const& centers,
                                    cudf::size_type dim,
                                    Metric metric = Metric::L2Expanded)
{
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  raft::device_resources res{stream};
  auto const vectors   = make_vectors(rows, dim);
  auto const centroids = make_vectors(centers, dim);
  sirius::vss::centroid_labeler labeler{res, centroids->view(), dim, metric, mr};
  rmm::device_uvector<std::int32_t> labels(static_cast<std::size_t>(vectors->size()), stream);
  labeler.label(vectors->view(), labels.data());
  std::vector<std::int32_t> host(labels.size());
  CUDF_CUDA_TRY(cudaMemcpyAsync(host.data(),
                                labels.data(),
                                host.size() * sizeof(std::int32_t),
                                cudaMemcpyDeviceToHost,
                                stream.get()));
  stream.sync();
  return host;
}

}  // namespace

// More rows than one launch ranks, enough centroids for the filtered path, and the cases a
// rounded filter could get wrong: rows that are a centroid, and two centroids that are equal.
TEST_CASE("centroid_labeler returns the centroid at the smallest FP32 distance", "[vss][kmeans]")
{
  sirius::test::test_current_device_resource const current_device;
  constexpr cudf::size_type dim  = 16;
  constexpr std::int64_t n_rows  = 140'000;
  constexpr std::int64_t n_cents = 1024;
  std::mt19937 gen(7);
  std::uniform_real_distribution<float> uniform(-1.f, 1.f);
  std::vector<float> centers(static_cast<std::size_t>(n_cents * dim));
  for (auto& v : centers) {
    v = uniform(gen);
  }
  std::copy_n(centers.begin() + 7 * dim, dim, centers.begin() + 300 * dim);
  std::vector<float> rows(static_cast<std::size_t>(n_rows * dim));
  std::normal_distribution<float> noise(0.f, 0.05f);
  for (std::int64_t r = 0; r < n_rows; ++r) {
    auto const c = static_cast<std::int64_t>(gen() % n_cents);
    for (std::int64_t j = 0; j < dim; ++j) {
      // Every fifth row sits near a centroid, the rest anywhere; every thousandth is a centroid.
      rows[static_cast<std::size_t>(r * dim + j)] =
        r % 1000 == 0 ? centers[static_cast<std::size_t>(c * dim + j)]
        : r % 5 == 0  ? centers[static_cast<std::size_t>(c * dim + j)] + noise(gen)
                      : uniform(gen);
    }
  }
  auto const expected = nearest_by_hand(rows, centers, dim);
  auto const labels   = labels_of(rows, centers, dim);
  REQUIRE(labels.size() == expected.size());
  std::int64_t different = 0;
  for (std::size_t r = 0; r < labels.size(); ++r) {
    different += labels[r] != expected[r];
  }
  CHECK(different == 0);
  CHECK(std::count(labels.begin(), labels.end(), 300) == 0);
}

// The filtered routing must give what the FP32 ranking gives, in its order, ties included: rows
// that are a centroid, centroids that are equal, and rows equally near several.
TEST_CASE("centroid_labeler routes rows to the centroids nearest_centroid_ids ranks",
          "[vss][kmeans]")
{
  sirius::test::test_current_device_resource const current_device;
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  for (cudf::size_type const dim : {16, 128}) {
    constexpr std::int64_t n_rows  = 70'000;
    constexpr std::int64_t n_cents = 2048;
    std::mt19937 gen(11 + dim);
    std::uniform_real_distribution<float> uniform(-1.f, 1.f);
    std::vector<float> centers(static_cast<std::size_t>(n_cents * dim));
    for (auto& v : centers) {
      v = uniform(gen);
    }
    for (std::int64_t c : {300, 301, 302}) {
      std::copy_n(centers.begin() + 7 * dim, dim, centers.begin() + c * dim);
    }
    std::vector<float> rows(static_cast<std::size_t>(n_rows * dim));
    std::normal_distribution<float> noise(0.f, 0.05f);
    for (std::int64_t r = 0; r < n_rows; ++r) {
      auto const c = r % 997 == 0 ? 7 : static_cast<std::int64_t>(gen() % n_cents);
      for (std::int64_t j = 0; j < dim; ++j) {
        rows[static_cast<std::size_t>(r * dim + j)] =
          r % 1000 == 0 ? centers[static_cast<std::size_t>(c * dim + j)]
          : r % 5 == 0  ? centers[static_cast<std::size_t>(c * dim + j)] + noise(gen)
                        : uniform(gen);
      }
    }
    auto const vectors   = make_vectors(rows, dim);
    auto const centroids = make_vectors(centers, dim);
    raft::device_resources res{stream};
    sirius::vss::centroid_labeler labeler{res, centroids->view(), dim, Metric::L2Expanded, mr};
    for (std::int64_t const k : {1, 4, 16}) {
      DYNAMIC_SECTION("dim " << dim << ", k " << k)
      {
        auto const want = sirius::vss::nearest_centroid_ids(
          res,
          sirius::vss::list_column_as_dataset_view(vectors->view(), dim),
          centroids->view(),
          dim,
          k,
          Metric::L2Expanded,
          stream,
          mr);
        rmm::device_uvector<std::int32_t> got(want.size(), stream);
        auto const filtered_before = labeler.filtered_route_batches();
        labeler.route(vectors->view(), k, got.data());
        CHECK(labeler.filtered_route_batches() > filtered_before);
        std::vector<std::int32_t> a(want.size()), b(want.size());
        CUDF_CUDA_TRY(cudaMemcpyAsync(a.data(),
                                      got.data(),
                                      a.size() * sizeof(std::int32_t),
                                      cudaMemcpyDeviceToHost,
                                      stream.get()));
        CUDF_CUDA_TRY(cudaMemcpyAsync(b.data(),
                                      want.data(),
                                      b.size() * sizeof(std::int32_t),
                                      cudaMemcpyDeviceToHost,
                                      stream.get()));
        stream.sync();
        std::int64_t different = 0;
        for (std::int64_t r = 0; r < n_rows; ++r) {
          different += !std::equal(a.begin() + r * k, a.begin() + (r + 1) * k, b.begin() + r * k);
        }
        CHECK(different == 0);
      }
    }
  }
}

// A row past half's range cannot be bounded on the tensor cores; its batch is ranked in FP32.
TEST_CASE("centroid_labeler ranks a batch with a value outside half's range", "[vss][kmeans]")
{
  constexpr cudf::size_type dim  = 16;
  constexpr std::int64_t n_cents = 1024;
  constexpr std::int64_t n_rows  = 1'000;
  std::vector<float> centers(static_cast<std::size_t>(n_cents * dim), 0.f);
  for (std::int64_t c = 0; c < n_cents; ++c) {
    centers[static_cast<std::size_t>(c * dim)] = 50.f * static_cast<float>(c);
  }
  std::vector<float> rows(static_cast<std::size_t>(n_rows * dim), 0.f);
  std::vector<std::int32_t> expected(static_cast<std::size_t>(n_rows));
  for (std::int64_t r = 0; r < n_rows; ++r) {
    auto const c                            = (r * 37) % n_cents;
    rows[static_cast<std::size_t>(r * dim)] = 50.f * static_cast<float>(c) + 10.f;
    expected[static_cast<std::size_t>(r)]   = static_cast<std::int32_t>(c);
  }
  rows[static_cast<std::size_t>(500 * dim)] = 1e6f;
  expected[500]                             = n_cents - 1;
  CHECK(labels_of(rows, centers, dim) == expected);
}

// Enough centroids for the filtered path. The norms of rows and centroids vary over four orders
// of magnitude, which cosine must not see. A zero row has no direction and takes the first list.
TEST_CASE("centroid_labeler under cosine picks the centroid of largest cosine", "[vss][kmeans]")
{
  sirius::test::test_current_device_resource const current_device;
  constexpr cudf::size_type dim  = 16;
  constexpr std::int64_t n_rows  = 20'000;
  constexpr std::int64_t n_cents = 1024;
  std::mt19937 gen(11);
  std::uniform_real_distribution<float> uniform(-1.f, 1.f);
  std::uniform_real_distribution<float> log_norm(-2.f, 2.f);
  std::normal_distribution<float> noise(0.f, 0.02f);
  std::vector<float> centers(static_cast<std::size_t>(n_cents * dim));
  for (std::int64_t c = 0; c < n_cents; ++c) {
    auto const scale = std::pow(10.f, log_norm(gen));
    for (std::int64_t j = 0; j < dim; ++j) {
      centers[static_cast<std::size_t>(c * dim + j)] = uniform(gen) * scale;
    }
  }
  std::vector<float> rows(static_cast<std::size_t>(n_rows * dim));
  for (std::int64_t r = 10; r < n_rows; ++r) {
    auto const c     = static_cast<std::int64_t>(gen() % n_cents);
    auto const scale = std::pow(10.f, log_norm(gen));
    for (std::int64_t j = 0; j < dim; ++j) {
      auto const near_center = centers[static_cast<std::size_t>(c * dim + j)] * (1.f + noise(gen));
      rows[static_cast<std::size_t>(r * dim + j)] =
        r % 3 == 0 ? near_center * scale : uniform(gen) * scale;
    }
  }
  auto const labels = labels_of(rows, centers, dim, Metric::CosineExpanded);
  auto const cosine = [&](std::int64_t r, std::int64_t c) {
    double dot = 0, a = 0, b = 0;
    for (std::int64_t j = 0; j < dim; ++j) {
      double const x = rows[static_cast<std::size_t>(r * dim + j)];
      double const y = centers[static_cast<std::size_t>(c * dim + j)];
      dot += x * y;
      a += x * x;
      b += y * y;
    }
    return a > 0 && b > 0 ? dot / std::sqrt(a * b) : 0.0;
  };
  std::int64_t wrong = 0;
  for (std::int64_t r = 0; r < n_rows; ++r) {
    auto const label = labels[static_cast<std::size_t>(r)];
    REQUIRE((label >= 0 && label < n_cents));
    if (r < 10) { CHECK(label == 0); }
    double best = -2;
    for (std::int64_t c = 0; c < n_cents; ++c) {
      best = std::max(best, cosine(r, c));
    }
    wrong += best - cosine(r, label) > 1e-5;
  }
  CHECK(wrong == 0);
}

TEST_CASE("scatter_rows moves whole rows of any width", "[vss][kmeans]")
{
  auto const stream = cudf::get_default_stream();
  for (std::int64_t const width : {3, 8, 96}) {
    constexpr std::int64_t n = 1'000;
    std::vector<std::uint8_t> src(static_cast<std::size_t>(n * width));
    for (std::size_t i = 0; i < src.size(); ++i) {
      src[i] = static_cast<std::uint8_t>(i * 31 + 7);
    }
    std::vector<std::int64_t> dest(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
      dest[static_cast<std::size_t>(i)] = (i * 387) % n;  // 387 and 1,000 are coprime
    }
    rmm::device_uvector<std::uint8_t> src_d(src.size(), stream), out_d(src.size(), stream);
    rmm::device_uvector<std::int64_t> dest_d(dest.size(), stream);
    CUDF_CUDA_TRY(
      cudaMemcpyAsync(src_d.data(), src.data(), src.size(), cudaMemcpyHostToDevice, stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(dest_d.data(),
                                  dest.data(),
                                  dest.size() * sizeof(std::int64_t),
                                  cudaMemcpyHostToDevice,
                                  stream.get()));
    sirius::vss::scatter_rows(reinterpret_cast<std::byte const*>(src_d.data()),
                              width,
                              dest_d.data(),
                              n,
                              reinterpret_cast<std::byte*>(out_d.data()),
                              stream);
    std::vector<std::uint8_t> out(src.size());
    CUDF_CUDA_TRY(
      cudaMemcpyAsync(out.data(), out_d.data(), out.size(), cudaMemcpyDeviceToHost, stream.get()));
    stream.sync();
    std::int64_t wrong = 0;
    for (std::int64_t i = 0; i < n; ++i) {
      wrong += std::memcmp(out.data() + dest[static_cast<std::size_t>(i)] * width,
                           src.data() + i * width,
                           static_cast<std::size_t>(width)) != 0;
    }
    CAPTURE(width);
    CHECK(wrong == 0);
  }
}

namespace {

rmm::device_uvector<std::int32_t> routing_on_device(std::vector<std::int32_t> const& routing,
                                                    ::cuda::stream_ref stream,
                                                    rmm::device_async_resource_ref mr)
{
  rmm::device_uvector<std::int32_t> out(routing.size(), stream, mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(out.data(),
                                routing.data(),
                                routing.size() * sizeof(std::int32_t),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  return out;
}

}  // namespace

TEST_CASE("sort_routed_edges sorts on (cluster, not nearest, row)", "[vss]")
{
  sirius::test::test_current_device_resource const current_device;
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  struct shape {
    std::int64_t rows, probes;
    std::int32_t clusters;
  };
  // One radix pass and two, a single sort tile and several, one probe, every cluster probed.
  for (auto const [n_rows, n_probes, n_clusters] : {shape{1, 1, 1},
                                                    shape{3, 2, 2},
                                                    shape{1000, 1, 16},
                                                    shape{1000, 4, 16},
                                                    shape{5000, 8, 200},
                                                    shape{300, 40, 40},
                                                    shape{200000, 8, 4096}}) {
    CAPTURE(n_rows, n_probes, n_clusters);
    std::mt19937 rng(static_cast<unsigned>(n_rows * 31 + n_clusters));
    std::vector<std::int32_t> routing(static_cast<std::size_t>(n_rows * n_probes));
    std::vector<std::int32_t> all(static_cast<std::size_t>(n_clusters));
    std::iota(all.begin(), all.end(), 0);
    for (std::int64_t r = 0; r < n_rows; ++r) {
      // A partial shuffle: a row's clusters are distinct.
      for (std::int64_t t = 0; t < n_probes; ++t) {
        auto const pick =
          t + static_cast<std::int64_t>(rng() % static_cast<unsigned>(n_clusters - t));
        std::swap(all[static_cast<std::size_t>(t)], all[static_cast<std::size_t>(pick)]);
        routing[static_cast<std::size_t>(r * n_probes + t)] = all[static_cast<std::size_t>(t)];
      }
    }
    std::vector<std::tuple<std::int32_t, bool, std::int64_t>> oracle;
    oracle.reserve(routing.size());
    std::vector<std::int64_t> want_begin(static_cast<std::size_t>(n_clusters) + 1, 0);
    std::vector<std::int64_t> want_nearest(static_cast<std::size_t>(n_clusters), 0);
    for (std::int64_t r = 0; r < n_rows; ++r) {
      for (std::int64_t t = 0; t < n_probes; ++t) {
        auto const c = routing[static_cast<std::size_t>(r * n_probes + t)];
        oracle.emplace_back(c, t > 0, r);
        ++want_begin[static_cast<std::size_t>(c) + 1];
        if (t == 0) { ++want_nearest[static_cast<std::size_t>(c)]; }
      }
    }
    std::sort(oracle.begin(), oracle.end());
    std::partial_sum(want_begin.begin(), want_begin.end(), want_begin.begin());

    std::vector<std::int64_t> const cluster_rows(static_cast<std::size_t>(n_clusters), 10);
    auto keyed = sirius::vss::key_routed_edges(
      routing_on_device(routing, stream, mr), n_rows, n_probes, cluster_rows, 10, stream, mr);
    REQUIRE(keyed.refused_row == -1);
    for (std::int64_t r = 0; r < n_rows; ++r) {
      REQUIRE(keyed.nearest_cluster[static_cast<std::size_t>(r)] ==
              routing[static_cast<std::size_t>(r * n_probes)]);
    }
    auto const sorted = sirius::vss::sort_routed_edges(std::move(keyed), stream, mr);
    CHECK(sorted.edge_begin == want_begin);
    CHECK(sorted.nearest_edges == want_nearest);
    REQUIRE(sorted.rows.size() == oracle.size());
    std::vector<std::int64_t> rows(oracle.size());
    CUDF_CUDA_TRY(cudaMemcpyAsync(rows.data(),
                                  sorted.rows.data(),
                                  rows.size() * sizeof(std::int64_t),
                                  cudaMemcpyDeviceToHost,
                                  stream.get()));
    stream.sync();
    std::int64_t wrong = 0;
    for (std::size_t e = 0; e < rows.size(); ++e) {
      wrong += rows[e] != std::get<2>(oracle[e]);
    }
    CHECK(wrong == 0);
  }
}

TEST_CASE("key_routed_edges reports the first row it refuses", "[vss]")
{
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  // Two probes over clusters of 5, 0 and 3 rows: { 0, 1 } holds 5, { 1, 2 } holds 3, { 2, 0 } 8.
  std::vector<std::int64_t> const cluster_rows{5, 0, 3};
  auto const refused = [&](std::vector<std::int32_t> const& routing, std::int64_t k) {
    auto keyed = sirius::vss::key_routed_edges(routing_on_device(routing, stream, mr),
                                               static_cast<std::int64_t>(routing.size()) / 2,
                                               2,
                                               cluster_rows,
                                               k,
                                               stream,
                                               mr);
    return std::make_pair(keyed.refused_row, keyed.refused_clusters);
  };
  using row = std::vector<std::int32_t>;
  CHECK(refused({0, 1, 2, 0, 1, 0}, 5).first == -1);
  CHECK(refused({0, 1, 2, 0, 1, 2}, 5) == std::make_pair(std::int64_t{2}, row{1, 2}));
  CHECK(refused({0, 1, 2, 0, 1, 2, 0, 2}, 8) == std::make_pair(std::int64_t{0}, row{0, 1}));
  CHECK(refused({0, 1, 0, 3, 2, 0}, 1) == std::make_pair(std::int64_t{1}, row{0, 3}));
  CHECK(refused({0, 1, 2, 0, -1, 0}, 1) == std::make_pair(std::int64_t{2}, row{-1, 0}));
  // A row of empty clusters holds fewer than the one row every join needs, whatever k is.
  std::vector<std::int64_t> const all_empty{0, 0, 0};
  auto keyed = sirius::vss::key_routed_edges(
    routing_on_device({1, 2}, stream, mr), 1, 2, all_empty, 0, stream, mr);
  CHECK(keyed.refused_row == 0);
}

namespace {

// The ranking nearest_centroid_ids promises: by the FP32 distance summed in component order with
// fused multiply-adds (-2 q.c for inner product), the lower id among equals; the nearest first,
// the other k - 1 by id.
std::vector<std::int32_t> ranked_by_hand(std::vector<float> const& rows,
                                         std::vector<float> const& centers,
                                         std::int64_t dim,
                                         std::int64_t k,
                                         bool inner_product = false)
{
  auto const n = static_cast<std::int64_t>(rows.size()) / dim;
  auto const c = static_cast<std::int64_t>(centers.size()) / dim;
  std::vector<std::int32_t> out(static_cast<std::size_t>(n * k));
  std::vector<std::pair<float, std::int32_t>> keyed(static_cast<std::size_t>(c));
  for (std::int64_t r = 0; r < n; ++r) {
    for (std::int64_t j = 0; j < c; ++j) {
      float acc = 0.f;
      for (std::int64_t t = 0; t < dim; ++t) {
        auto const a = rows[static_cast<std::size_t>(r * dim + t)];
        auto const b = centers[static_cast<std::size_t>(j * dim + t)];
        if (inner_product) {
          acc = std::fmaf(a, b, acc);
        } else {
          float const e = a - b;
          acc           = std::fmaf(e, e, acc);
        }
      }
      keyed[static_cast<std::size_t>(j)] = {inner_product ? -2.f * acc : acc,
                                            static_cast<std::int32_t>(j)};
    }
    std::partial_sort(keyed.begin(), keyed.begin() + k, keyed.end());
    for (std::int64_t i = 0; i < k; ++i) {
      out[static_cast<std::size_t>(r * k + i)] = keyed[static_cast<std::size_t>(i)].second;
    }
    std::sort(out.begin() + r * k + 1, out.begin() + (r + 1) * k);
  }
  return out;
}

// nearest_centroid_ids over rows [at, at + count) of @p rows, already on the device.
std::vector<std::int32_t> routed(raft::device_resources const& res,
                                 rmm::device_uvector<float> const& rows,
                                 cudf::column_view const& centroids,
                                 std::int64_t dim,
                                 std::int64_t at,
                                 std::int64_t count,
                                 std::int64_t k,
                                 Metric metric)
{
  auto const stream = cudf::get_default_stream();
  auto const ids    = sirius::vss::nearest_centroid_ids(
    res,
    raft::make_device_matrix_view<float const, std::int64_t>(rows.data() + at * dim, count, dim),
    centroids,
    dim,
    k,
    metric,
    stream,
    cudf::get_current_device_resource_ref());
  std::vector<std::int32_t> host(ids.size());
  CUDF_CUDA_TRY(cudaMemcpyAsync(host.data(),
                                ids.data(),
                                host.size() * sizeof(std::int32_t),
                                cudaMemcpyDeviceToHost,
                                stream.get()));
  stream.sync();
  return host;
}

// Centroids and rows in a cloud of spread 2 a thousand from the origin, where |q|^2 + |c|^2 - 2 q.c
// in FP32 rounds by more than the gaps between neighbouring centroids. Some rows are a centroid
// or halfway between two, and one centroid is repeated, so equal distances occur.
std::pair<std::vector<float>, std::vector<float>> off_centre_set(std::int64_t dim,
                                                                 std::int64_t n_cents,
                                                                 std::int64_t n_rows)
{
  std::mt19937 gen(11);
  std::normal_distribution<float> spread(0.f, 2.f);
  std::vector<float> centers(static_cast<std::size_t>(n_cents * dim));
  for (auto& v : centers) {
    v = 1000.f + spread(gen);
  }
  std::copy_n(centers.begin() + 3 * dim, dim, centers.begin() + 200 * dim);
  std::vector<float> rows(static_cast<std::size_t>(n_rows * dim));
  for (std::int64_t r = 0; r < n_rows; ++r) {
    for (std::int64_t j = 0; j < dim; ++j) {
      auto const a = centers[static_cast<std::size_t>((r % n_cents) * dim + j)];
      auto const b = centers[static_cast<std::size_t>(((r * 7 + 1) % n_cents) * dim + j)];
      rows[static_cast<std::size_t>(r * dim + j)] = r % 97 == 0   ? a
                                                    : r % 89 == 0 ? 0.5f * (a + b)
                                                                  : 1000.f + spread(gen);
    }
  }
  return {std::move(centers), std::move(rows)};
}

}  // namespace

// Routing in pieces of any size, as probe blocks and GEMM tiles of any shape do, must give every
// row the same clusters: the row's own nearest by the direct FP32 distance, and those of an FP64
// ranking but where two centroids are within that distance's rounding of each other.
TEST_CASE("nearest_centroid_ids ranks a row the same whichever rows are routed with it",
          "[vss][kmeans]")
{
  constexpr std::int64_t dim = 128, n_cents = 512, n_rows = 2000, k = 32;
  auto const [centers, rows] = off_centre_set(dim, n_cents, n_rows);
  auto const stream          = cudf::get_default_stream();
  raft::device_resources res{stream};
  auto const centroids = make_vectors(centers, dim);
  rmm::device_uvector<float> d_rows(rows.size(), stream);
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    d_rows.data(), rows.data(), rows.size() * sizeof(float), cudaMemcpyHostToDevice, stream.get()));
  auto const expected = ranked_by_hand(rows, centers, dim, k);
  auto const whole = routed(res, d_rows, centroids->view(), dim, 0, n_rows, k, Metric::L2Expanded);
  CHECK(whole == expected);
  for (std::int64_t piece : {1, 64, 256, 1000, 1999}) {
    std::vector<std::int32_t> joined;
    for (std::int64_t at = 0; at < n_rows; at += piece) {
      auto const part = routed(res,
                               d_rows,
                               centroids->view(),
                               dim,
                               at,
                               std::min(piece, n_rows - at),
                               k,
                               Metric::L2SqrtExpanded);
      joined.insert(joined.end(), part.begin(), part.end());
    }
    INFO("piece rows " << piece);
    CHECK(joined == whole);
  }
  // The routed set against FP64: a centroid in one set and not the other must be within the FP32
  // distance's rounding, (d + 2) 2^-24 of the distance on either side, of the k-th FP64 distance.
  std::int64_t off = 0;
  std::vector<std::pair<double, std::int32_t>> exact(static_cast<std::size_t>(n_cents));
  for (std::int64_t r = 0; r < n_rows; ++r) {
    for (std::int64_t c = 0; c < n_cents; ++c) {
      double acc = 0;
      for (std::int64_t j = 0; j < dim; ++j) {
        auto const e = static_cast<double>(rows[static_cast<std::size_t>(r * dim + j)]) -
                       static_cast<double>(centers[static_cast<std::size_t>(c * dim + j)]);
        acc += e * e;
      }
      exact[static_cast<std::size_t>(c)] = {acc, static_cast<std::int32_t>(c)};
    }
    std::vector<double> by_id(static_cast<std::size_t>(n_cents));
    for (auto const& [v, c] : exact) {
      by_id[static_cast<std::size_t>(c)] = v;
    }
    std::nth_element(exact.begin(), exact.begin() + (k - 1), exact.end());
    auto const kth   = exact[static_cast<std::size_t>(k - 1)].first;
    auto const slack = 2.0 * static_cast<double>(dim + 2) * std::ldexp(1.0, -24) * kth;
    for (std::int64_t i = 0; i < k; ++i) {
      auto const v = by_id[static_cast<std::size_t>(whole[static_cast<std::size_t>(r * k + i)])];
      off += v > kth + slack;
    }
  }
  CHECK(off == 0);
}

// Many centroids at one distance leave the screen nothing to order them by: those rows are ranked
// over every centroid, with the same answer. Inner product and cosine rank the same way.
TEST_CASE("nearness_chain is the greedy nearest-neighbour chain whatever the centroids' ids",
          "[vss][kmeans]")
{
  constexpr std::int64_t dim = 16, n = 600;
  std::mt19937 gen(5);
  std::normal_distribution<float> value(0.f, 1.f);
  std::vector<float> centers(static_cast<std::size_t>(n * dim));
  for (auto& v : centers) {
    v = value(gen);
  }
  // The greedy chain by hand: from the centroid farthest from the mean, the nearest not taken.
  auto const distance = [&](std::vector<float> const& c, std::int64_t a, std::int64_t b) {
    double sum = 0.0;
    for (std::int64_t t = 0; t < dim; ++t) {
      double const e =
        c[static_cast<std::size_t>(a * dim + t)] - c[static_cast<std::size_t>(b * dim + t)];
      sum += e * e;
    }
    return sum;
  };
  std::vector<double> mean(dim, 0.0);
  for (std::int64_t c = 0; c < n; ++c) {
    for (std::int64_t t = 0; t < dim; ++t) {
      mean[static_cast<std::size_t>(t)] += centers[static_cast<std::size_t>(c * dim + t)] / n;
    }
  }
  std::int64_t current = 0;
  double farthest      = -1.0;
  for (std::int64_t c = 0; c < n; ++c) {
    double sum = 0.0;
    for (std::int64_t t = 0; t < dim; ++t) {
      double const e =
        centers[static_cast<std::size_t>(c * dim + t)] - mean[static_cast<std::size_t>(t)];
      sum += e * e;
    }
    if (sum > farthest) {
      farthest = sum;
      current  = c;
    }
  }
  std::vector<std::int32_t> expected;
  std::vector<bool> taken(static_cast<std::size_t>(n), false);
  for (std::int64_t step = 0; step < n; ++step) {
    expected.push_back(static_cast<std::int32_t>(current));
    taken[static_cast<std::size_t>(current)] = true;
    std::int64_t next                        = -1;
    double best                              = 0.0;
    for (std::int64_t c = 0; c < n; ++c) {
      if (taken[static_cast<std::size_t>(c)]) { continue; }
      auto const d = distance(centers, current, c);
      if (next < 0 || d < best) {
        best = d;
        next = c;
      }
    }
    current = next;
  }

  auto const stream = cudf::get_default_stream();
  auto const chain  = sirius::vss::nearness_chain(make_vectors(centers, dim)->view(), dim, stream);
  CHECK(chain == expected);

  // The same centroids under other ids: row r of the copy is centroid moved[r].
  std::vector<std::int32_t> moved(static_cast<std::size_t>(n));
  std::iota(moved.begin(), moved.end(), 0);
  std::shuffle(moved.begin(), moved.end(), gen);
  std::vector<float> shuffled(centers.size());
  for (std::int64_t r = 0; r < n; ++r) {
    std::copy_n(
      centers.begin() + moved[static_cast<std::size_t>(r)] * dim, dim, shuffled.begin() + r * dim);
  }
  auto const other = sirius::vss::nearness_chain(make_vectors(shuffled, dim)->view(), dim, stream);
  REQUIRE(other.size() == chain.size());
  std::vector<std::int32_t> as_before(other.size());
  for (std::size_t i = 0; i < other.size(); ++i) {
    as_before[i] = moved[static_cast<std::size_t>(other[i])];
  }
  CHECK(as_before == chain);
}

TEST_CASE("nearness_chain orders every centroid once when distances are not numbers or overflow",
          "[vss][kmeans]")
{
  constexpr std::int64_t dim = 8, n = 200;
  std::mt19937 gen(11);
  std::normal_distribution<float> value(0.f, 1.f);
  auto const stream = cudf::get_default_stream();
  auto const check  = [&](std::vector<float> const& centers) {
    auto const view                  = make_vectors(centers, dim);
    auto const chain                 = sirius::vss::nearness_chain(view->view(), dim, stream);
    std::vector<std::int32_t> sorted = chain;
    std::sort(sorted.begin(), sorted.end());
    std::vector<std::int32_t> all(static_cast<std::size_t>(n));
    std::iota(all.begin(), all.end(), 0);
    CHECK(sorted == all);
    auto const ordered = sirius::vss::nearness_ordered_centroids(view->view(), dim, stream);
    CHECK(ordered->size() == n);
  };
  std::vector<float> centers(static_cast<std::size_t>(n * dim));
  for (auto& v : centers) {
    v = value(gen);
  }
  SECTION("one component not a number")
  {
    auto with_nan = centers;
    with_nan[17]  = std::numeric_limits<float>::quiet_NaN();
    check(with_nan);
  }
  SECTION("components whose squared differences overflow")
  {
    auto large = centers;
    for (auto& v : large) {
      v *= 3e19f;
    }
    check(large);
  }
}

TEST_CASE("nearest_centroid_ids ranks rows of many equal distances and every metric alike",
          "[vss][kmeans]")
{
  constexpr std::int64_t dim = 16, n_cents = 600, n_rows = 3000, k = 8;
  std::mt19937 gen(5);
  std::uniform_real_distribution<float> uniform(-1.f, 1.f);
  std::vector<float> centers(static_cast<std::size_t>(n_cents * dim));
  for (auto& v : centers) {
    v = uniform(gen);
  }
  // 100 copies of centroid 0, nearest to the rows that sit on it.
  for (std::int64_t c = 1; c <= 100; ++c) {
    std::copy_n(centers.begin(), dim, centers.begin() + (c * 5) * dim);
  }
  std::vector<float> rows(static_cast<std::size_t>(n_rows * dim));
  for (std::int64_t r = 0; r < n_rows; ++r) {
    for (std::int64_t j = 0; j < dim; ++j) {
      rows[static_cast<std::size_t>(r * dim + j)] =
        r % 3 == 0 ? centers[static_cast<std::size_t>(j)] : uniform(gen);
    }
  }
  auto const stream = cudf::get_default_stream();
  raft::device_resources res{stream};
  auto const centroids = make_vectors(centers, dim);
  rmm::device_uvector<float> d_rows(rows.size(), stream);
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    d_rows.data(), rows.data(), rows.size() * sizeof(float), cudaMemcpyHostToDevice, stream.get()));
  CHECK(routed(res, d_rows, centroids->view(), dim, 0, n_rows, k, Metric::L2Expanded) ==
        ranked_by_hand(rows, centers, dim, k));
  CHECK(routed(res, d_rows, centroids->view(), dim, 0, n_rows, k, Metric::InnerProduct) ==
        ranked_by_hand(rows, centers, dim, k, true));
  auto const unit = [&](std::vector<float> v) {
    for (std::size_t r = 0; r < v.size() / dim; ++r) {
      double s = 0;
      for (std::int64_t j = 0; j < dim; ++j) {
        s += static_cast<double>(v[r * dim + j]) * v[r * dim + j];
      }
      for (std::int64_t j = 0; j < dim; ++j) {
        v[r * dim + j] = static_cast<float>(v[r * dim + j] / std::sqrt(s));
      }
    }
    return v;
  };
  // Cosine ranks unit rows by L2: compare with the order of the FP64 cosine but at near-equals.
  auto const cos_ids =
    routed(res, d_rows, centroids->view(), dim, 0, n_rows, k, Metric::CosineExpanded);
  auto const ur = unit(rows), uc = unit(centers);
  std::int64_t off = 0;
  for (std::int64_t r = 0; r < n_rows; ++r) {
    std::vector<double> cosd(static_cast<std::size_t>(n_cents));
    for (std::int64_t c = 0; c < n_cents; ++c) {
      double s = 0;
      for (std::int64_t j = 0; j < dim; ++j) {
        s += static_cast<double>(ur[static_cast<std::size_t>(r * dim + j)]) *
             uc[static_cast<std::size_t>(c * dim + j)];
      }
      cosd[static_cast<std::size_t>(c)] = 1.0 - s;
    }
    auto sorted = cosd;
    std::nth_element(sorted.begin(), sorted.begin() + (k - 1), sorted.end());
    for (std::int64_t i = 0; i < k; ++i) {
      off += cosd[static_cast<std::size_t>(cos_ids[static_cast<std::size_t>(r * k + i)])] >
             sorted[static_cast<std::size_t>(k - 1)] + 1e-5;
    }
  }
  CHECK(off == 0);
}

// A label operator that carries routes takes each row's label from the first of them, so the two
// must agree to the bit on the labeler's filtered path and on its FP32 one, at every metric and
// probe count. Two sets: a cloud far from the origin, where |q|^2 + |c|^2 - 2 q.c rounds by more
// than the gaps between centroids, with a repeated centroid and rows on or halfway between two;
// and rows whose norms span four orders of magnitude, with zero rows and a value past half's
// range in one batch.
TEST_CASE("nearest_centroid_ids puts first the centroid the labeler labels a row with",
          "[vss][kmeans]")
{
  sirius::test::test_current_device_resource const current_device;
  constexpr std::int64_t dim = 32, n_cents = 1200, n_rows = 140'000;
  auto const stream = cudf::get_default_stream();
  raft::device_resources res{stream};
  auto [far_centers, far_rows] = off_centre_set(dim, n_cents, n_rows);
  std::mt19937 gen(23);
  std::uniform_real_distribution<float> uniform(-1.f, 1.f);
  std::vector<float> wide_centers(static_cast<std::size_t>(n_cents * dim));
  for (auto& v : wide_centers) {
    v = uniform(gen);
  }
  std::copy_n(wide_centers.begin() + 9 * dim, dim, wide_centers.begin() + 900 * dim);
  std::vector<float> wide_rows(static_cast<std::size_t>(n_rows * dim));
  for (std::int64_t r = 0; r < n_rows; ++r) {
    auto const scale = std::pow(10.f, static_cast<float>(r % 5) - 2.f);
    auto const c     = (r * 13) % n_cents;
    for (std::int64_t j = 0; j < dim; ++j) {
      auto& v = wide_rows[static_cast<std::size_t>(r * dim + j)];
      v       = r % 1013 == 0 ? 0.f
                : r % 7 == 0  ? wide_centers[static_cast<std::size_t>(c * dim + j)]
                              : scale * uniform(gen);
    }
  }
  wide_rows[static_cast<std::size_t>(135'001 * dim + 3)] = 1e6f;
  for (auto const& [name, centers, rows] :
       {std::tuple{"far from the origin", &far_centers, &far_rows},
        std::tuple{"of many norms", &wide_centers, &wide_rows}}) {
    auto const centroids = make_vectors(*centers, dim);
    rmm::device_uvector<float> d_rows(rows->size(), stream);
    CUDF_CUDA_TRY(cudaMemcpyAsync(d_rows.data(),
                                  rows->data(),
                                  rows->size() * sizeof(float),
                                  cudaMemcpyHostToDevice,
                                  stream.get()));
    for (auto const metric : {Metric::L2Expanded,
                              Metric::L2SqrtExpanded,
                              Metric::InnerProduct,
                              Metric::CosineExpanded}) {
      REQUIRE(sirius::vss::routes_lead_with_label(metric));
      auto const labels = labels_of(*rows, *centers, dim, metric);
      // An oracle beside the device: every 211th row ranked by hand, the lower id among equals.
      if (metric != Metric::CosineExpanded) {
        std::vector<float> sample;
        std::vector<std::int32_t> sampled_labels;
        for (std::int64_t r = 0; r < n_rows; r += 211) {
          sample.insert(sample.end(), rows->begin() + r * dim, rows->begin() + (r + 1) * dim);
          sampled_labels.push_back(labels[static_cast<std::size_t>(r)]);
        }
        INFO(name << ", metric " << static_cast<int>(metric));
        CHECK(sampled_labels ==
              ranked_by_hand(sample, *centers, dim, 1, metric == Metric::InnerProduct));
      }
      for (std::int64_t const k : {1, 4, 33}) {
        auto const ids         = routed(res, d_rows, centroids->view(), dim, 0, n_rows, k, metric);
        std::int64_t different = 0;
        for (std::int64_t r = 0; r < n_rows; ++r) {
          different += ids[static_cast<std::size_t>(r * k)] != labels[static_cast<std::size_t>(r)];
        }
        INFO(name << ", metric " << static_cast<int>(metric) << ", k " << k);
        CHECK(different == 0);
      }
    }
  }
}

// A cluster column written by sirius_kmeans_assign is read back by the join, which routes a probe
// with nearest_centroid_ids. At n_probes 1 a self-join finds a row only if both pick the same
// centroid, including among centroids at equal distance (the repeated centroids of both sets).
TEST_CASE(
  "assign_to_centroids at n_probes 1 labels a row with the centroid its probe routes to first",
  "[vss][kmeans]")
{
  sirius::test::test_current_device_resource const current_device;
  constexpr std::int64_t dim = 32, n_cents = 1200, n_rows = 140'000;
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  raft::device_resources res{stream};
  auto [far_centers, far_rows] = off_centre_set(dim, n_cents, n_rows);
  std::mt19937 gen(23);
  std::uniform_real_distribution<float> uniform(-1.f, 1.f);
  std::vector<float> near_centers(static_cast<std::size_t>(n_cents * dim));
  for (auto& v : near_centers) {
    v = uniform(gen);
  }
  std::copy_n(near_centers.begin() + 9 * dim, dim, near_centers.begin() + 900 * dim);
  std::vector<float> near_rows(static_cast<std::size_t>(n_rows * dim));
  for (std::int64_t r = 0; r < n_rows; ++r) {
    for (std::int64_t j = 0; j < dim; ++j) {
      near_rows[static_cast<std::size_t>(r * dim + j)] =
        r % 7 == 0 ? near_centers[static_cast<std::size_t>(((r % 2) ? 9 : 900) * dim + j)]
                   : uniform(gen);
    }
  }
  for (auto const& [name, centers, rows] :
       {std::tuple{"far from the origin", &far_centers, &far_rows},
        std::tuple{"near the origin", &near_centers, &near_rows}}) {
    auto const centroids = make_vectors(*centers, dim);
    auto const vectors   = make_vectors(*rows, dim);
    rmm::device_uvector<float> d_rows(rows->size(), stream);
    CUDF_CUDA_TRY(cudaMemcpyAsync(d_rows.data(),
                                  rows->data(),
                                  rows->size() * sizeof(float),
                                  cudaMemcpyHostToDevice,
                                  stream.get()));
    for (auto const metric : {Metric::L2Expanded, Metric::InnerProduct}) {
      assignment_spec spec;
      spec.n_probes         = 1;
      auto const assignment = assign_to_centroids(
        res, vectors->view(), centroids->view(), dim, spec, 0, metric, stream, mr);
      stream.sync();
      REQUIRE(assignment.row_ids->size() == n_rows);
      auto const row_ids     = to_host<std::int64_t>(assignment.row_ids->view());
      auto const clusters    = to_host<std::int32_t>(assignment.cluster_ids->view());
      auto const first       = routed(res, d_rows, centroids->view(), dim, 0, n_rows, 1, metric);
      std::int64_t different = 0, on_repeated = 0;
      for (std::size_t e = 0; e < row_ids.size(); ++e) {
        auto const r = static_cast<std::size_t>(row_ids[e]);
        if (clusters[e] != first[r]) {
          ++different;
          on_repeated += first[r] == 9 || first[r] == 900 || first[r] == 3 || first[r] == 200;
        }
      }
      INFO(name << ", metric " << static_cast<int>(metric) << ", rows labelled elsewhere "
                << different << " (" << on_repeated << " of them on a repeated centroid)");
      CHECK(different == 0);
    }
  }
}

// Under cosine a row in the direction of its centroid is at 1 - cos, which rounding can take just
// below 0. The radius is drawn from the nearest centroid's distance, so that row keeps its nearest
// and stays in the assignment. Each row here is a centroid of its own.
TEST_CASE("assign_to_centroids in radius mode keeps every row that is its own centroid",
          "[vss][kmeans]")
{
  sirius::test::test_current_device_resource const current_device;
  constexpr std::int64_t dim = 16, n_rows = 3000;
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  raft::device_resources res{stream};
  std::mt19937 gen(41);
  std::uniform_real_distribution<float> uniform(0.5f, 4.f);
  std::vector<float> rows(static_cast<std::size_t>(n_rows * dim));
  for (auto& v : rows) {
    v = uniform(gen);
  }
  auto const vectors   = make_vectors(rows, dim);
  auto const centroids = make_vectors(rows, dim);
  for (auto const metric : {Metric::CosineExpanded, Metric::L2SqrtExpanded}) {
    assignment_spec nearest_only;
    nearest_only.n_probes = 1;
    auto const nearest    = assign_to_centroids(
      res, vectors->view(), centroids->view(), dim, nearest_only, 0, metric, stream, mr);
    assignment_spec radius;
    radius.radius_factor  = 0.05;
    radius.max_probes     = 4;
    auto const assignment = assign_to_centroids(
      res, vectors->view(), centroids->view(), dim, radius, 0, metric, stream, mr);
    stream.sync();
    auto const d0         = to_host<float>(nearest.distances->view());
    auto const below_zero = std::count_if(d0.begin(), d0.end(), [](float d) { return d < 0.f; });
    std::vector<char> kept(static_cast<std::size_t>(n_rows), 0);
    for (auto const r : to_host<std::int64_t>(assignment.row_ids->view())) {
      kept[static_cast<std::size_t>(r)] = 1;
    }
    auto const rows_kept = std::count(kept.begin(), kept.end(), char{1});
    INFO("metric " << static_cast<int>(metric) << ": " << below_zero
                   << " rows below 0 from their own centroid, " << rows_kept << " of " << n_rows
                   << " rows kept");
    // The case this test is for: some rows sit below 0 under cosine.
    if (metric == Metric::CosineExpanded) { CHECK(below_zero > 0); }
    CHECK(rows_kept == n_rows);
  }
}
