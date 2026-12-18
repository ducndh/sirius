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

// test
#include "utils/test_current_device_resource.hpp"

#include <catch.hpp>

// sirius
#include <cuda/vss/cudf_raft_interop.hpp>

#include <../../../src/cuda/vss/brute_force_search.hpp>
#include <vss/bound_gemm.hpp>

// cudf
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>

// raft / rmm / cuvs
#include <raft/core/device_mdspan.hpp>
#include <raft/core/device_resources.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <cuda_fp16.h>
#include <cuvs/distance/distance.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using sirius::vss::brute_force_knn;
using sirius::vss::dataset_matrix_view;
using sirius::vss::list_column_as_dataset_view;
using Metric = cuvs::distance::DistanceType;

// Build a Sirius-style ARRAY<FLOAT>[dim] column (cudf LIST with a contiguous,
// uniform FLOAT32 values child) so list_column_as_dataset_view can wrap it.
std::unique_ptr<cudf::column> make_fixed_size_float_list(std::vector<float> const& values,
                                                         cudf::size_type n_rows,
                                                         cudf::size_type dim)
{
  auto child = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::FLOAT32}, n_rows * dim, cudf::mask_state::UNALLOCATED);
  cudaMemcpy(child->mutable_view().data<float>(),
             values.data(),
             sizeof(float) * values.size(),
             cudaMemcpyHostToDevice);

  std::vector<int32_t> offsets(n_rows + 1);
  for (cudf::size_type i = 0; i <= n_rows; ++i) {
    offsets[i] = i * dim;
  }
  auto offsets_col = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, n_rows + 1, cudf::mask_state::UNALLOCATED);
  cudaMemcpy(offsets_col->mutable_view().data<int32_t>(),
             offsets.data(),
             sizeof(int32_t) * offsets.size(),
             cudaMemcpyHostToDevice);

  return cudf::make_lists_column(n_rows,
                                 std::move(offsets_col),
                                 std::move(child),
                                 0,
                                 cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
}

// Copy a device column's raw elements back to the host after the search stream
// has been synchronized.
template <typename T>
std::vector<T> to_host(cudf::column_view const& col)
{
  std::vector<T> out(col.size());
  cudaMemcpy(out.data(), col.data<T>(), sizeof(T) * out.size(), cudaMemcpyDeviceToHost);
  return out;
}

template <typename T>
rmm::device_uvector<T> to_device(std::vector<T> const& host, ::cuda::stream_ref stream)
{
  rmm::device_uvector<T> out(host.size(), stream);
  cudaMemcpyAsync(
    out.data(), host.data(), sizeof(T) * host.size(), cudaMemcpyHostToDevice, stream.get());
  return out;
}

// The IEEE half bit pattern of @p value, rounded to nearest.
std::uint16_t half_bits(float value) { return __half_as_ushort(__float2half(value)); }

}  // namespace

TEST_CASE("brute_force_knn returns the exact nearest rows in order", "[vss]")
{
  ::cuda::stream_ref stream = cudf::get_default_stream();
  raft::device_resources res{stream};

  // Dataset row i is [i, i, i]; query is the origin, so distances grow with i and
  // the nearest rows are the smallest ids, tie-free.
  constexpr cudf::size_type n_rows = 8;
  constexpr cudf::size_type dim    = 3;
  std::vector<float> data(n_rows * dim);
  for (cudf::size_type i = 0; i < n_rows; ++i) {
    data[i * dim + 0] = static_cast<float>(i);
    data[i * dim + 1] = static_cast<float>(i);
    data[i * dim + 2] = static_cast<float>(i);
  }
  auto dataset_col  = make_fixed_size_float_list(data, n_rows, dim);
  auto dataset_view = list_column_as_dataset_view(dataset_col->view(), dim);

  std::vector<float> q_host(dim, 0.0f);
  rmm::device_uvector<float> q_dev(dim, stream);
  cudaMemcpyAsync(
    q_dev.data(), q_host.data(), sizeof(float) * dim, cudaMemcpyHostToDevice, stream.get());
  auto query_view =
    raft::make_device_matrix_view<const float, int64_t, raft::row_major>(q_dev.data(), 1, dim);

  constexpr int64_t k = 3;
  auto knn            = brute_force_knn(res, dataset_view, query_view, k, Metric::L2SqrtUnexpanded);
  stream.sync();

  REQUIRE(knn.n_queries == 1);
  REQUIRE(knn.k == k);
  REQUIRE(knn.neighbors->size() == k);
  REQUIRE(knn.distances->size() == k);

  auto neighbors = to_host<int64_t>(knn.neighbors->view());
  auto distances = to_host<float>(knn.distances->view());

  // Nearest-first: rows 0, 1, 2 with Euclidean distance i * sqrt(3).
  REQUIRE(neighbors == std::vector<int64_t>{0, 1, 2});
  for (int64_t i = 0; i < k; ++i) {
    REQUIRE(distances[i] == Approx(static_cast<float>(i) * std::sqrt(3.0f)).margin(1e-3));
  }
}

TEST_CASE("brute_force_knn cosine orders by angle, not magnitude", "[vss]")
{
  ::cuda::stream_ref stream = cudf::get_default_stream();
  raft::device_resources res{stream};

  constexpr cudf::size_type dim = 2;
  // Row 0 points along +x (aligned with the query), row 1 is off-axis, row 2 is
  // aligned but far in magnitude. Cosine distance ignores magnitude, so the two
  // aligned rows tie at 0 and both beat the off-axis row.
  std::vector<float> data{1.0f,
                          0.0f,  // row 0: aligned
                          1.0f,
                          1.0f,  // row 1: 45 deg
                          9.0f,
                          0.0f};  // row 2: aligned, large magnitude
  constexpr cudf::size_type n_rows = 3;
  auto dataset_col                 = make_fixed_size_float_list(data, n_rows, dim);
  auto dataset_view                = list_column_as_dataset_view(dataset_col->view(), dim);

  std::vector<float> q_host{1.0f, 0.0f};
  rmm::device_uvector<float> q_dev(dim, stream);
  cudaMemcpyAsync(
    q_dev.data(), q_host.data(), sizeof(float) * dim, cudaMemcpyHostToDevice, stream.get());
  auto query_view =
    raft::make_device_matrix_view<const float, int64_t, raft::row_major>(q_dev.data(), 1, dim);

  auto knn = brute_force_knn(res, dataset_view, query_view, /*k=*/3, Metric::CosineExpanded);
  stream.sync();

  auto neighbors = to_host<int64_t>(knn.neighbors->view());
  auto distances = to_host<float>(knn.distances->view());

  // The off-axis row (id 1) is strictly last; the two aligned rows come first.
  REQUIRE(neighbors[2] == 1);
  REQUIRE(distances[0] == Approx(0.0f).margin(1e-4));
  REQUIRE(distances[1] == Approx(0.0f).margin(1e-4));
  REQUIRE(distances[2] > distances[1]);
}

TEST_CASE("brute_force_knn rejects out-of-range k and mismatched dims", "[vss]")
{
  ::cuda::stream_ref stream = cudf::get_default_stream();
  raft::device_resources res{stream};

  constexpr cudf::size_type n_rows = 4;
  constexpr cudf::size_type dim    = 3;
  std::vector<float> data(n_rows * dim, 1.0f);
  auto dataset_col  = make_fixed_size_float_list(data, n_rows, dim);
  auto dataset_view = list_column_as_dataset_view(dataset_col->view(), dim);

  std::vector<float> q_host(dim, 0.0f);
  rmm::device_uvector<float> q_dev(dim, stream);
  cudaMemcpyAsync(
    q_dev.data(), q_host.data(), sizeof(float) * dim, cudaMemcpyHostToDevice, stream.get());
  auto query_view =
    raft::make_device_matrix_view<const float, int64_t, raft::row_major>(q_dev.data(), 1, dim);

  SECTION("k < 1 throws") { REQUIRE_THROWS(brute_force_knn(res, dataset_view, query_view, 0)); }

  SECTION("k > n_rows throws")
  {
    REQUIRE_THROWS(brute_force_knn(res, dataset_view, query_view, n_rows + 1));
  }

  SECTION("query/dataset dimensionality mismatch throws")
  {
    std::vector<float> q2_host(dim + 1, 0.0f);
    rmm::device_uvector<float> q2_dev(dim + 1, stream);
    cudaMemcpyAsync(q2_dev.data(),
                    q2_host.data(),
                    sizeof(float) * (dim + 1),
                    cudaMemcpyHostToDevice,
                    stream.get());
    auto bad_query = raft::make_device_matrix_view<const float, int64_t, raft::row_major>(
      q2_dev.data(), 1, dim + 1);
    REQUIRE_THROWS(brute_force_knn(res, dataset_view, bad_query, 1));
  }
}

TEST_CASE("brute_force_f16_topk returns the exact L2 neighbors of half rows", "[vss][f16]")
{
  // Small integers are exact in half, and so are their norms and distances in FP32. Covers k <= 64
  // (cuVS's fusedL2Knn before NVIDIA/cuvs#3041), k > 64, and k == n.
  auto const shape          = GENERATE(std::array<int64_t, 4>{1, 1, 4, 1},
                              std::array<int64_t, 4>{300, 33, 96, 10},
                              std::array<int64_t, 4>{300, 5, 96, 100},
                              std::array<int64_t, 4>{70, 3, 8, 70});
  auto const [n, m, d, k]   = shape;
  auto const take_sqrt      = GENERATE(false, true);
  ::cuda::stream_ref stream = cudf::get_default_stream();
  raft::device_resources res{stream};

  std::vector<float> x(n * d), q(m * d), x_sq(n, 0.f);
  for (int64_t i = 0; i < n; ++i) {
    for (int64_t j = 0; j < d; ++j) {
      x[i * d + j] = static_cast<float>((i * 13 + j * 19) % 17 - 8);
      x_sq[i] += x[i * d + j] * x[i * d + j];
    }
  }
  for (int64_t i = 0; i < m; ++i) {
    for (int64_t j = 0; j < d; ++j) {
      q[i * d + j] = static_cast<float>((i + j * 7) % 17 - 8);
    }
  }
  std::vector<std::uint16_t> x_bits(x.size()), q_bits(q.size());
  std::transform(x.begin(), x.end(), x_bits.begin(), half_bits);
  std::transform(q.begin(), q.end(), q_bits.begin(), half_bits);
  auto const x_dev    = to_device(x_bits, stream);
  auto const q_dev    = to_device(q_bits, stream);
  auto const x_sq_dev = to_device(x_sq, stream);

  auto result = sirius::vss::brute_force_f16_topk(
    res, x_dev.data(), x_sq_dev.data(), n, q_dev.data(), m, d, k, take_sqrt);
  stream.sync();
  REQUIRE(result.n_queries == m);
  REQUIRE(result.k == k);
  auto const neighbors = to_host<int64_t>(result.neighbors->view());
  auto const distances = to_host<float>(result.distances->view());
  REQUIRE(neighbors.size() == m * k);
  REQUIRE(distances.size() == m * k);
  for (int64_t row = 0; row < m; ++row) {
    std::vector<float> expected(n);
    for (int64_t col = 0; col < n; ++col) {
      double squared = 0;
      for (int64_t j = 0; j < d; ++j) {
        auto const delta = static_cast<double>(q[row * d + j]) - x[col * d + j];
        squared += delta * delta;
      }
      expected[col] = static_cast<float>(take_sqrt ? std::sqrt(squared) : squared);
    }
    auto sorted = expected;
    std::sort(sorted.begin(), sorted.end());
    std::vector<bool> seen(n, false);
    for (int64_t col = 0; col < k; ++col) {
      auto const id = neighbors[row * k + col];
      REQUIRE(id >= 0);
      REQUIRE(id < n);
      REQUIRE_FALSE(seen[id]);
      seen[id] = true;
      REQUIRE(distances[row * k + col] == Approx(expected[id]));
      REQUIRE(distances[row * k + col] == Approx(sorted[col]));
    }
  }
}

TEST_CASE("brute_force_f16_topk seeds the same k-th distance as seed_bound_f16", "[vss][f16]")
{
  // The FP16 seed of a probe batch that shares one cluster sample, as the vector join takes it:
  // cuVS's k-th distance over the sample against seed_bound_f16's, over random half rows.
  auto const d              = GENERATE(16, 96, 768);
  auto const k              = GENERATE(1, 10, 64);
  constexpr int64_t n       = sirius::vss::kSeedSample;
  constexpr int64_t m       = 300;
  ::cuda::stream_ref stream = cudf::get_default_stream();
  raft::device_resources res{stream};

  std::mt19937 gen(7);
  std::uniform_real_distribution<float> unit(-1.f, 1.f);
  // Half bits, with the FP32 norms of the rounded values.
  auto const make = [&](int64_t rows, std::vector<std::uint16_t>& bits, std::vector<float>& sq) {
    bits.resize(rows * d);
    sq.assign(rows, 0.f);
    for (int64_t i = 0; i < rows * d; ++i) {
      bits[i]      = half_bits(unit(gen));
      auto const v = __half2float(__ushort_as_half(bits[i]));
      sq[i / d] += v * v;
    }
  };
  std::vector<std::uint16_t> x, q;
  std::vector<float> x_sq, q_sq;
  make(n, x, x_sq);
  make(m, q, q_sq);
  auto const x_dev    = to_device(x, stream);
  auto const q_dev    = to_device(q, stream);
  auto const x_sq_dev = to_device(x_sq, stream);
  auto const q_sq_dev = to_device(q_sq, stream);
  auto const first    = to_device(std::vector<int64_t>(m, 0), stream);
  auto const count    = to_device(std::vector<int32_t>(m, static_cast<int32_t>(n)), stream);

  rmm::device_uvector<float> expected(m, stream);
  rmm::device_uvector<float> seeded(m, stream);
  sirius::vss::seed_bound_f16(x_dev.data(),
                              x_sq_dev.data(),
                              q_dev.data(),
                              q_sq_dev.data(),
                              first.data(),
                              count.data(),
                              nullptr,
                              m,
                              d,
                              k,
                              n,
                              expected.data(),
                              cudf::get_default_stream(),
                              cudf::get_current_device_resource_ref());
  auto const knn = sirius::vss::brute_force_f16_topk(
    res, x_dev.data(), x_sq_dev.data(), n, q_dev.data(), m, d, k, /*take_sqrt=*/false);
  sirius::vss::kth_distance_bound(
    knn.distances->view().data<float>(), m, k, seeded.data(), cudf::get_default_stream());
  stream.sync();

  std::vector<float> want(m), got(m);
  cudaMemcpy(want.data(), expected.data(), sizeof(float) * m, cudaMemcpyDeviceToHost);
  cudaMemcpy(got.data(), seeded.data(), sizeof(float) * m, cudaMemcpyDeviceToHost);
  for (int64_t r = 0; r < m; ++r) {
    REQUIRE(got[r] == Approx(want[r]).epsilon(1e-5));
  }
}

namespace {

// The key gemm_nearest_ids orders by: the FP32 distance's bits made monotone, NaN last, then id.
std::uint64_t host_key(float v, std::int32_t id)
{
  std::uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  bits = v != v ? 0xffffffffu : ((bits & 0x80000000u) ? ~bits : (bits | 0x80000000u));
  return (static_cast<std::uint64_t>(bits) << 32) | static_cast<std::uint32_t>(id);
}

// The direct distance step for step: e = q - x rounded, acc = fma(e, e, acc) in component order
// (inner product: acc = fma(q, x, acc), then -2 acc). This file is compiled without contraction.
float host_distance(float const* q, float const* x, std::int64_t d, bool ip)
{
  float acc = 0.f;
  for (std::int64_t j = 0; j < d; ++j) {
    if (ip) {
      acc = std::fmaf(q[j], x[j], acc);
    } else {
      float const e = q[j] - x[j];
      acc           = std::fmaf(e, e, acc);
    }
  }
  return ip ? -2.f * acc : acc;
}

// Every query's k nearest by key: the nearest, then the other k - 1 in ascending id.
std::vector<std::int32_t> host_nearest_ids(
  std::vector<float> const& x, std::vector<float> const& q, std::int64_t d, std::int64_t k, bool ip)
{
  auto const n = static_cast<std::int64_t>(x.size()) / d;
  auto const m = static_cast<std::int64_t>(q.size()) / d;
  std::vector<std::int32_t> out(static_cast<std::size_t>(m * k));
  auto const rank = [&](std::int64_t r0, std::int64_t r1) {
    std::vector<std::uint64_t> keys(static_cast<std::size_t>(n));
    for (std::int64_t r = r0; r < r1; ++r) {
      for (std::int64_t c = 0; c < n; ++c) {
        keys[static_cast<std::size_t>(c)] = host_key(
          host_distance(q.data() + r * d, x.data() + c * d, d, ip), static_cast<std::int32_t>(c));
      }
      std::partial_sort(keys.begin(), keys.begin() + k, keys.end());
      auto* o = out.data() + r * k;
      for (std::int64_t t = 0; t < k; ++t) {
        o[t] = static_cast<std::int32_t>(keys[static_cast<std::size_t>(t)] & 0xffffffffu);
      }
      std::sort(o + 1, o + k);
    }
  };
  auto const workers =
    static_cast<std::int64_t>(std::clamp(std::thread::hardware_concurrency(), 1u, 16u));
  std::vector<std::thread> pool;
  for (std::int64_t w = 0; w < workers; ++w) {
    pool.emplace_back(rank, m * w / workers, m * (w + 1) / workers);
  }
  for (auto& t : pool) {
    t.join();
  }
  return out;
}

struct ranking_case {
  std::string name;
  std::int64_t d, k;
  bool ip;
  std::vector<float> x, q;
};

float on_grid(double v, double step) { return static_cast<float>(std::round(v / step) * step); }

// Per group: k - 1 inner centroids, `shell` centroids at one exact distance from the group point
// (permuted, sign-flipped copies of one grid vector), `outer` farther ones; queries are the group
// point and copies one ulp off in a few components. All values sit on a grid exact in FP32, so
// the order at position k is decided by the direct chain's rounding alone.
ranking_case shell_case(std::string name,
                        std::uint32_t seed,
                        std::int64_t d,
                        std::int64_t k,
                        std::int64_t groups,
                        std::int64_t shell,
                        std::int64_t outer,
                        std::int64_t per_group,
                        double offset,
                        double step)
{
  std::mt19937 gen(seed);
  std::normal_distribution<double> g(0.0, 1.0);
  ranking_case c{std::move(name), d, k, false, {}, {}};
  std::vector<std::vector<float>> xs;
  for (std::int64_t gi = 0; gi < groups; ++gi) {
    std::vector<double> centre(static_cast<std::size_t>(d)), w(static_cast<std::size_t>(d));
    for (auto& v : centre) {
      v = on_grid(offset + 3.0 * g(gen), step);
    }
    for (auto& v : w) {
      v = on_grid(g(gen) / std::sqrt(static_cast<double>(d)), step);
    }
    auto const around = [&](double spread) {
      std::vector<float> row(static_cast<std::size_t>(d));
      for (std::int64_t j = 0; j < d; ++j) {
        row[static_cast<std::size_t>(j)] =
          static_cast<float>(centre[static_cast<std::size_t>(j)] +
                             on_grid(spread * g(gen) / std::sqrt(static_cast<double>(d)), step));
      }
      return row;
    };
    for (std::int64_t i = 0; i + 1 < k; ++i) {
      xs.push_back(around(0.5));
    }
    std::vector<std::int64_t> perm(static_cast<std::size_t>(d));
    for (std::int64_t s = 0; s < shell; ++s) {
      std::iota(perm.begin(), perm.end(), 0);
      std::shuffle(perm.begin(), perm.end(), gen);
      std::vector<float> row(static_cast<std::size_t>(d));
      for (std::int64_t j = 0; j < d; ++j) {
        double const sign = (gen() & 1u) ? 1.0 : -1.0;
        row[static_cast<std::size_t>(j)] =
          static_cast<float>(centre[static_cast<std::size_t>(j)] +
                             sign * w[static_cast<std::size_t>(perm[static_cast<std::size_t>(j)])]);
      }
      xs.push_back(row);
    }
    for (std::int64_t i = 0; i < outer; ++i) {
      xs.push_back(around(2.0));
    }
    for (std::int64_t t = 0; t < per_group; ++t) {
      for (std::int64_t j = 0; j < d; ++j) {
        auto v = static_cast<float>(centre[static_cast<std::size_t>(j)]);
        if (t > 0 && j < 1 + t % 3) { v = std::nextafter(v, (gen() & 1u) ? INFINITY : -INFINITY); }
        c.q.push_back(v);
      }
    }
  }
  std::shuffle(xs.begin(), xs.end(), gen);
  for (auto const& row : xs) {
    c.x.insert(c.x.end(), row.begin(), row.end());
  }
  return c;
}

std::vector<ranking_case> ranking_cases()
{
  std::vector<ranking_case> cases;
  std::mt19937 gen(5);
  std::normal_distribution<float> g(0.f, 1.f);
  auto const clustered = [&](std::string name,
                             std::int64_t d,
                             std::int64_t n,
                             std::int64_t m,
                             std::int64_t k,
                             float offset,
                             float noise) {
    ranking_case c{
      std::move(name), d, k, false, std::vector<float>(static_cast<std::size_t>(n * d)), {}};
    for (auto& v : c.x) {
      v = offset + g(gen);
    }
    for (std::int64_t r = 0; r < m; ++r) {
      for (std::int64_t j = 0; j < d; ++j) {
        c.q.push_back(c.x[static_cast<std::size_t>((r % n) * d + j)] + noise * g(gen));
      }
    }
    return c;
  };
  cases.push_back(clustered("centred d768", 768, 2048, 2048, 32, 0.f, 0.5f));
  cases.push_back(clustered("offset 1e5 d128", 128, 2048, 4096, 16, 1.0e5f, 0.5f));
  cases.push_back(shell_case(
    "rank-k shell d128 offset 1e3", 1, 128, 8, 64, 24, 8, 8, 1000.0, std::ldexp(1.0, -10)));
  cases.push_back(shell_case(
    "rank-k shell d768 offset 1e4", 2, 768, 32, 12, 48, 8, 8, 1.0e4, std::ldexp(1.0, -8)));
  cases.push_back(
    shell_case("rank-k shell d128 centred", 4, 128, 8, 40, 24, 8, 8, 0.0, std::ldexp(1.0, -13)));
  {
    std::uniform_int_distribution<int> small(-3, 3);
    ranking_case c{"grid ties offset 1e5 d64", 64, 16, false, {}, {}};
    for (int i = 0; i < 2048 * 64; ++i) {
      c.x.push_back(1.0e5f + static_cast<float>(small(gen)) / 8.f);
    }
    for (int i = 0; i < 4096 * 64; ++i) {
      c.q.push_back(1.0e5f + static_cast<float>(small(gen)) / 8.f);
    }
    cases.push_back(c);
    c.name = "grid ties offset 1e5 d64 k1";
    c.k    = 1;
    cases.push_back(std::move(c));
  }
  {
    std::uniform_int_distribution<int> small(-2, 2);
    ranking_case c{"grid ties inner product", 64, 16, true, {}, {}};
    for (int i = 0; i < 1024 * 64; ++i) {
      c.x.push_back(static_cast<float>(small(gen)) * 4.f + 64.f);
    }
    for (int i = 0; i < 3000 * 64; ++i) {
      c.q.push_back(static_cast<float>(small(gen)) * 4.f + 64.f);
    }
    cases.push_back(std::move(c));
  }
  {
    // Every centroid four times, three copies one ulp off in one component, far from the origin.
    ranking_case c{"ulp copies offset 1e4", 64, 8, false, {}, {}};
    std::vector<float> base(256 * 64);
    for (auto& v : base) {
      v = 1.0e4f + g(gen);
    }
    for (int b = 0; b < 256; ++b) {
      for (int t = 0; t < 4; ++t) {
        for (int j = 0; j < 64; ++j) {
          auto v = base[static_cast<std::size_t>(b * 64 + j)];
          if (t > 0 && j == t) { v = std::nextafter(v, t == 2 ? -INFINITY : INFINITY); }
          c.x.push_back(v);
        }
      }
    }
    for (int r = 0; r < 2048; ++r) {
      for (int j = 0; j < 64; ++j) {
        c.q.push_back(base[static_cast<std::size_t>((r / 8) * 64 + j)] + 0.05f * g(gen));
      }
    }
    cases.push_back(std::move(c));
  }
  {
    // Two far groups: the mean falls between them, so the bound is large against local gaps.
    ranking_case c{"mean cancels at 1e5", 32, 8, false, {}, {}};
    for (int i = 0; i < 2048; ++i) {
      for (int j = 0; j < 32; ++j) {
        c.x.push_back(g(gen) + (j == 0 ? (i < 1024 ? 1.0e5f : -1.0e5f) : 0.f));
      }
    }
    std::uniform_int_distribution<int> pick(0, 2047);
    for (int r = 0; r < 2000; ++r) {
      auto const p = pick(gen);
      for (int j = 0; j < 32; ++j) {
        c.q.push_back(c.x[static_cast<std::size_t>(p * 32 + j)] + 0.3f * g(gen));
      }
    }
    cases.push_back(std::move(c));
  }
  {
    // Near overflow: some rows settle, some norms overflow, some distances overflow.
    ranking_case c{"huge values", 64, 8, false, {}, {}};
    for (int i = 0; i < 1024 * 64; ++i) {
      c.x.push_back(g(gen) * 4.0e17f);
    }
    std::uniform_int_distribution<int> pick(0, 1023);
    for (int r = 0; r < 1000; ++r) {
      auto const p = pick(gen);
      for (int j = 0; j < 64; ++j) {
        c.q.push_back(c.x[static_cast<std::size_t>(p * 64 + j)] + 1.0e17f * g(gen));
      }
    }
    for (int r = 0; r < 500 * 64; ++r) {
      c.q.push_back(g(gen) * 2.0e19f);
    }
    for (int r = 0; r < 500 * 64; ++r) {
      c.q.push_back(g(gen) * 3.0e18f);
    }
    cases.push_back(c);
    c.name = "huge values, one centroid norm past FP32";
    for (int j = 0; j < 64; ++j) {
      c.x[static_cast<std::size_t>(5 * 64 + j)] *= 50.f;
    }
    c.q.resize(1000 * 64);
    cases.push_back(std::move(c));
  }
  {
    ranking_case c{"tiny values", 32, 8, false, {}, {}};
    for (int i = 0; i < 512 * 32; ++i) {
      c.x.push_back(g(gen) * 1.0e-21f);
    }
    std::uniform_int_distribution<int> pick(0, 511);
    for (int r = 0; r < 1000; ++r) {
      auto const p = pick(gen);
      for (int j = 0; j < 32; ++j) {
        c.q.push_back(c.x[static_cast<std::size_t>(p * 32 + j)] + 2.0e-22f * g(gen));
      }
    }
    cases.push_back(c);
    c.name = "subnormal components";
    for (std::size_t i = 0; i < c.x.size(); ++i) {
      c.x[i] = (i % 2 == 0) ? g(gen) * 1.0e-40f : g(gen);
    }
    for (std::size_t i = 0; i < c.q.size(); ++i) {
      c.q[i] = (i % 2 == 0) ? g(gen) * 1.0e-40f : c.x[i % c.x.size()] + 0.1f * g(gen);
    }
    cases.push_back(std::move(c));
  }
  {
    ranking_case c{"non-finite rows and centroids", 48, 8, false, {}, {}};
    for (int i = 0; i < 700 * 48; ++i) {
      c.x.push_back(g(gen));
    }
    for (int r = 0; r < 1200; ++r) {
      for (int j = 0; j < 48; ++j) {
        c.q.push_back(c.x[static_cast<std::size_t>((r % 700) * 48 + j)] + 0.2f * g(gen));
      }
    }
    c.q[3 * 48 + 7]   = NAN;
    c.q[10 * 48]      = INFINITY;
    c.q[11 * 48 + 47] = -INFINITY;
    for (int r = 500; r < 510; ++r) {
      c.q[static_cast<std::size_t>(r * 48 + 5)] = NAN;
    }
    cases.push_back(c);
    c.name            = "an infinite and a NaN centroid";
    c.x[100 * 48 + 3] = INFINITY;
    c.x[200 * 48 + 9] = NAN;
    cases.push_back(std::move(c));
  }
  {
    // 0/1 components: many exactly equal distances, so the id decides.
    std::bernoulli_distribution bit(0.5);
    ranking_case c{"0/1 ties", 128, 32, false, {}, {}};
    for (int i = 0; i < 1024 * 128; ++i) {
      c.x.push_back(bit(gen) ? 1.f : 0.f);
    }
    for (int i = 0; i < 2048 * 128; ++i) {
      c.q.push_back(bit(gen) ? 1.f : 0.f);
    }
    cases.push_back(std::move(c));
  }
  return cases;
}

}  // namespace

TEST_CASE("gemm_nearest_ids ranks every row as the direct distance does, by each of its paths",
          "[vss][nearest_ranking]")
{
  sirius::test::test_current_device_resource const current_device;
  using sirius::vss::gemm_nearest_ids;
  using sirius::vss::nearest_ranking;
  ::cuda::stream_ref stream = cudf::get_default_stream();
  raft::device_resources res{stream};
  for (auto const& c : ranking_cases()) {
    auto const n = static_cast<std::int64_t>(c.x.size()) / c.d;
    auto const m = static_cast<std::int64_t>(c.q.size()) / c.d;
    rmm::device_uvector<float> x_d(c.x.size(), stream), q_d(c.q.size(), stream);
    CUDF_CUDA_TRY(
      cudaMemcpy(x_d.data(), c.x.data(), c.x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDF_CUDA_TRY(
      cudaMemcpy(q_d.data(), c.q.data(), c.q.size() * sizeof(float), cudaMemcpyHostToDevice));
    auto const xv =
      raft::make_device_matrix_view<const float, int64_t, raft::row_major>(x_d.data(), n, c.d);
    auto const qv =
      raft::make_device_matrix_view<const float, int64_t, raft::row_major>(q_d.data(), m, c.d);
    auto const metric = c.ip ? Metric::InnerProduct : Metric::L2Expanded;
    auto const ids_of = [&](nearest_ranking how) {
      auto ids =
        gemm_nearest_ids(res, xv, qv, c.k, metric, cudf::get_current_device_resource_ref(), how);
      std::vector<std::int32_t> h(ids.size());
      CUDF_CUDA_TRY(
        cudaMemcpy(h.data(), ids.data(), h.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost));
      return h;
    };
    INFO(c.name << ": d=" << c.d << " centroids=" << n << " rows=" << m << " k=" << c.k);
    auto const want = host_nearest_ids(c.x, c.q, c.d, c.k, c.ip);
    for (auto const how :
         {nearest_ranking::settled, nearest_ranking::candidates, nearest_ranking::every_row}) {
      INFO("path " << static_cast<int>(how));
      auto const got = ids_of(how);
      REQUIRE(got.size() == want.size());
      std::int64_t wrong = 0;
      for (std::int64_t r = 0; r < m; ++r) {
        wrong +=
          std::equal(got.begin() + r * c.k, got.begin() + (r + 1) * c.k, want.begin() + r * c.k)
            ? 0
            : 1;
      }
      CHECK(wrong == 0);
    }
  }
}

TEST_CASE("gemm_nearest_ids takes a row's candidates under the limit its count took",
          "[vss][nearest_ranking]")
{
  // A row's candidate limit is vals[k - 1] + 2 (coef (|q'| inflate + x_reach)^2 + floor). With
  // |q'| inflate + x_reach fused into one rounding the limit can land an ulp from the one with the
  // product rounded first; a centroid whose score is the larger of the two is a candidate under
  // one and not the other. Integer components under 2^12 keep every score exact whatever the
  // GEMM's order, and each centroid's mirror keeps the centre at 0.
  using sirius::vss::gemm_nearest_ids;
  using sirius::vss::nearest_ranking;
  ::cuda::stream_ref stream = cudf::get_default_stream();
  raft::device_resources res{stream};
  constexpr int d     = 4;
  double const u      = std::ldexp(1.0, -24);
  float const inflate = static_cast<float>(1.0 + static_cast<double>(d + 8) * u);
  float const coef    = static_cast<float>(static_cast<double>(4 * d + 32) * u * (1.0 + 1e-5));
  float const floor_t = static_cast<float>(static_cast<double>(4 * d + 32) * 1.2e-38);
  auto const limit    = [&](float s, float v1) {
    float const reach = s * s;
    return std::fmaf(std::fmaf(reach, coef, floor_t), 2.f, v1);
  };
  struct plant {
    int a, b, far;
    std::int64_t on;  // |x2 - q|^2, with the score of x2 the larger limit
  };
  // Two rows each way: the fused limit the larger, then the other.
  std::vector<plant> plants;
  int fused_high = 0, split_high = 0;
  for (int a = 1100; a < 1440 && plants.size() < 4; ++a) {
    for (int b = 0; b < 300 && plants.size() < 4; ++b) {
      for (int far = 2700; far < 2890 && plants.size() < 4; ++far) {
        auto const qq          = std::int64_t{a} * a + std::int64_t{b} * b;
        float const root       = std::sqrt(static_cast<float>(qq));
        float const x_reach    = static_cast<float>(far) * inflate;
        float const v1         = -static_cast<float>(qq);
        volatile float product = root * inflate;
        float const fused      = limit(std::fmaf(root, inflate, x_reach), v1);
        float const split      = limit(product + x_reach, v1);
        float const high       = std::max(fused, split);
        auto& taken            = fused > split ? fused_high : split_high;
        if (fused != split && high == std::floor(high) && taken < 2) {
          ++taken;
          plants.push_back({a, b, far, static_cast<std::int64_t>(high) + qq});
        }
      }
    }
  }
  REQUIRE(plants.size() == 4);
  for (auto const& p : plants) {
    std::array<int, 4> e{};
    bool squares_found = false;
    for (int i = 0; !squares_found && i * i <= p.on; ++i) {
      for (int j = 0; !squares_found && i * i + j * j <= p.on; ++j) {
        for (int l = 0; !squares_found && i * i + j * j + l * l <= p.on; ++l) {
          auto const rest = p.on - i * i - j * j - l * l;
          auto const m    = static_cast<int>(std::lround(std::sqrt(static_cast<double>(rest))));
          if (std::int64_t{m} * m == rest) {
            e             = {i, j, l, m};
            squares_found = true;
          }
        }
      }
    }
    REQUIRE(squares_found);
    std::vector<float> const x1{float(p.a), float(p.b), 0.f, 0.f};
    std::vector<float> const x2{float(p.a + e[0]), float(p.b + e[1]), float(e[2]), float(e[3])};
    std::vector<float> const far{0.f, 0.f, float(p.far), 0.f};
    std::vector<float> x;
    for (auto const* row : {&x1, &x2, &far}) {
      for (float const sign : {1.f, -1.f}) {
        for (float const v : *row) {
          x.push_back(sign * v);
        }
      }
    }
    rmm::device_uvector<float> x_d(x.size(), stream), q_d(x1.size(), stream);
    CUDF_CUDA_TRY(
      cudaMemcpy(x_d.data(), x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDF_CUDA_TRY(
      cudaMemcpy(q_d.data(), x1.data(), x1.size() * sizeof(float), cudaMemcpyHostToDevice));
    auto const xv =
      raft::make_device_matrix_view<const float, int64_t, raft::row_major>(x_d.data(), 6, d);
    auto const qv =
      raft::make_device_matrix_view<const float, int64_t, raft::row_major>(q_d.data(), 1, d);
    INFO("q (" << p.a << ", " << p.b << ", 0, 0), farthest centroid " << p.far << ", |x2 - q|^2 "
               << p.on);
    for (auto const how :
         {nearest_ranking::settled, nearest_ranking::candidates, nearest_ranking::every_row}) {
      INFO("path " << static_cast<int>(how));
      std::int32_t got = -1;
      REQUIRE_NOTHROW([&] {
        auto ids = gemm_nearest_ids(
          res, xv, qv, 1, Metric::L2Expanded, cudf::get_current_device_resource_ref(), how);
        CUDF_CUDA_TRY(cudaMemcpy(&got, ids.data(), sizeof(got), cudaMemcpyDeviceToHost));
      }());
      CHECK(got == 0);
    }
  }
}

TEST_CASE("gemm_nearest_ids allocates no more than gemm_nearest_ids_bytes",
          "[vss][nearest_ranking]")
{
  using sirius::vss::gemm_nearest_ids;
  using sirius::vss::gemm_nearest_ids_bytes;
  using sirius::vss::nearest_ranking;
  ::cuda::stream_ref stream = cudf::get_default_stream();
  rmm::mr::cuda_memory_resource cuda_mr;
  rmm::mr::statistics_resource_adaptor counted{
    cuda::mr::any_resource<cuda::mr::device_accessible>{cuda_mr}};
  // The current resource too, so the selection's workspace from res is counted.
  struct current_resource {
    cuda::mr::any_resource<cuda::mr::device_accessible> previous;
    ~current_resource() { rmm::mr::set_current_device_resource(std::move(previous)); }
  } restore{rmm::mr::set_current_device_resource(
    cuda::mr::any_resource<cuda::mr::device_accessible>{rmm::device_async_resource_ref{counted}})};
  raft::device_resources res{stream};
  std::mt19937 gen(9);
  std::normal_distribution<float> g(0.f, 1.f);
  // A routed piece at 768-d; few centroids; many centroids; a row past every bound (all ranked).
  struct shape {
    std::int64_t m, n, d, k;
    float offset;
  };
  for (auto const& [m, n, d, k, offset] : {shape{131072, 4096, 768, 32, 0.f},
                                           shape{131072, 1024, 128, 16, 1000.f},
                                           shape{20000, 20000, 32, 64, 0.f}}) {
    std::vector<float> x(static_cast<std::size_t>(n * d)), q(static_cast<std::size_t>(m * d));
    for (auto& v : x) {
      v = offset + g(gen);
    }
    for (std::int64_t r = 0; r < m; ++r) {
      for (std::int64_t j = 0; j < d; ++j) {
        q[static_cast<std::size_t>(r * d + j)] =
          x[static_cast<std::size_t>((r % n) * d + j)] + 0.5f * g(gen);
      }
    }
    rmm::device_uvector<float> x_d(x.size(), stream), q_d(q.size(), stream);
    CUDF_CUDA_TRY(
      cudaMemcpy(x_d.data(), x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDF_CUDA_TRY(
      cudaMemcpy(q_d.data(), q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice));
    auto const xv =
      raft::make_device_matrix_view<const float, int64_t, raft::row_major>(x_d.data(), n, d);
    auto const qv =
      raft::make_device_matrix_view<const float, int64_t, raft::row_major>(q_d.data(), m, d);
    auto const bound = gemm_nearest_ids_bytes(m, n, d, k);
    for (auto const how :
         {nearest_ranking::settled, nearest_ranking::candidates, nearest_ranking::every_row}) {
      counted.push_counters();
      {
        auto ids = gemm_nearest_ids(
          res, xv, qv, k, Metric::L2Expanded, rmm::device_async_resource_ref{counted}, how);
        stream.sync();
      }
      auto const peak = static_cast<std::size_t>(counted.get_bytes_counter().peak);
      counted.pop_counters();
      INFO("m=" << m << " n=" << n << " d=" << d << " k=" << k << " path " << static_cast<int>(how)
                << ": peak " << peak << " bytes, bound " << bound);
      CHECK(peak <= bound);
    }
  }
}
