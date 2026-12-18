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

// Projections onto a fitted basis (vss::pca_rotation) and the two-stage FP16 filter
// (vss::f16_prefix_filter): the projections' errors bound every pair's distance from above, and
// the two-stage filter drops no pair within the bound and keeps the one-stage filter's answer, on
// data the first components summarize and on data they do not.

#include "utils/test_current_device_resource.hpp"

#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <raft/core/device_resources.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda_runtime_api.h>

#include <catch.hpp>
#include <cuda_fp16.h>
#include <vss/bound_gemm.hpp>
#include <vss/cluster_lists.hpp>
#include <vss/pca_rotation.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using sirius::vss::bound_candidates;
using sirius::vss::bound_slice;
using sirius::vss::f16_prefix_filter;
using sirius::vss::pca_rotation;

::cuda::stream_ref stream() { return cudf::get_default_stream(); }

template <class T>
rmm::device_uvector<T> to_device(std::vector<T> const& h)
{
  rmm::device_uvector<T> d(h.size(), stream());
  if (!h.empty()) {
    REQUIRE(cudaMemcpyAsync(
              d.data(), h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice, stream().get()) ==
            cudaSuccess);
  }
  return d;
}

template <class T>
std::vector<T> to_host(T const* d, std::size_t n)
{
  std::vector<T> h(n);
  if (n > 0) {
    REQUIRE(cudaMemcpyAsync(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost, stream().get()) ==
            cudaSuccess);
  }
  stream().sync();
  return h;
}

using pair_key = std::pair<int32_t, int64_t>;

std::map<pair_key, float> read_out(bound_candidates const& out)
{
  auto const count = to_host(out.count.data(), 1)[0];
  REQUIRE(count <= static_cast<unsigned long long>(out.capacity()));
  auto const rows = to_host(out.rows.data(), count);
  auto const ids  = to_host(out.ids.data(), count);
  auto const d    = to_host(out.distances.data(), count);
  std::map<pair_key, float> got;
  for (std::size_t i = 0; i < count; ++i) {
    REQUIRE(got.emplace(pair_key{rows[i], ids[i]}, d[i]).second);
  }
  return got;
}

enum class shape { random, principal, duplicates, offset, flat, near_duplicates };

char const* name_of(shape s)
{
  switch (s) {
    case shape::random: return "uniform";
    case shape::principal: return "decaying spectrum, mixed";
    case shape::duplicates: return "exact duplicates";
    case shape::offset: return "decaying spectrum, offset 1000";
    case shape::flat: return "flat spectrum";
    case shape::near_duplicates: return "near duplicates spread past the prefix";
  }
  return "";
}

/// A random orthogonal d x d matrix, row-major: Gram-Schmidt over Gaussian rows.
std::vector<double> random_orthogonal(int64_t d, std::mt19937& gen)
{
  std::normal_distribution<double> g;
  std::vector<double> q(d * d);
  for (auto& v : q) {
    v = g(gen);
  }
  for (int64_t i = 0; i < d; ++i) {
    for (int pass = 0; pass < 2; ++pass) {
      for (int64_t k = 0; k < i; ++k) {
        double dot = 0;
        for (int64_t j = 0; j < d; ++j) {
          dot += q[i * d + j] * q[k * d + j];
        }
        for (int64_t j = 0; j < d; ++j) {
          q[i * d + j] -= dot * q[k * d + j];
        }
      }
    }
    double norm = 0;
    for (int64_t j = 0; j < d; ++j) {
      norm += q[i * d + j] * q[i * d + j];
    }
    norm = std::sqrt(norm);
    for (int64_t j = 0; j < d; ++j) {
      q[i * d + j] /= norm;
    }
  }
  return q;
}

/// @p rows FP32 rows of the shape; probe and corpus of one shape share its directions.
struct data_gen {
  shape kind;
  int64_t d;
  std::mt19937 gen;
  std::vector<double> mix;
  std::vector<float> pool;

  data_gen(shape k, int64_t dim, uint32_t seed) : kind(k), d(dim), gen(seed)
  {
    if (kind == shape::principal || kind == shape::offset || kind == shape::near_duplicates) {
      mix = random_orthogonal(d, gen);
    }
    if (kind == shape::duplicates) {
      std::uniform_real_distribution<float> u(-1.f, 1.f);
      pool.resize(40 * d);
      for (auto& v : pool) {
        v = u(gen);
      }
    }
  }

  std::vector<float> rows(int64_t n)
  {
    std::vector<float> out(n * d);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::normal_distribution<double> g;
    std::vector<double> z(d);
    for (int64_t r = 0; r < n; ++r) {
      switch (kind) {
        case shape::random:
          for (int64_t j = 0; j < d; ++j) {
            out[r * d + j] = u(gen);
          }
          break;
        case shape::flat:
          for (int64_t j = 0; j < d; ++j) {
            out[r * d + j] = static_cast<float>(g(gen));
          }
          break;
        case shape::duplicates: {
          auto const k = static_cast<int64_t>(gen() % 40);
          std::copy_n(pool.data() + k * d, d, out.data() + r * d);
          break;
        }
        case shape::near_duplicates: {
          // One of 60 centres with a decaying spectrum, plus isotropic noise: a row's nearest are
          // its centre's other rows, apart mostly in the components past the prefix.
          auto const k = static_cast<int64_t>(gen() % 60);
          std::mt19937 centre(static_cast<uint32_t>(k) + 1000u);
          std::normal_distribution<double> gc;
          for (int64_t j = 0; j < d; ++j) {
            z[j] = gc(centre) * std::exp(-static_cast<double>(j) / 24.0);
          }
          for (int64_t i = 0; i < d; ++i) {
            double v = 0;
            for (int64_t j = 0; j < d; ++j) {
              v += mix[j * d + i] * z[j];
            }
            out[r * d + i] = static_cast<float>(v + 0.02 * g(gen));
          }
          break;
        }
        case shape::principal:
        case shape::offset:
          for (int64_t j = 0; j < d; ++j) {
            z[j] = g(gen) * std::exp(-static_cast<double>(j) / 24.0);
          }
          for (int64_t i = 0; i < d; ++i) {
            double v = 0;
            for (int64_t j = 0; j < d; ++j) {
              v += mix[j * d + i] * z[j];
            }
            out[r * d + i] = static_cast<float>(v + (kind == shape::offset ? 1000.0 : 0.0));
          }
          break;
      }
    }
    return out;
  }
};

double half_value(uint16_t bits)
{
  __half h;
  std::memcpy(&h, &bits, sizeof(h));
  return static_cast<double>(__half2float(h));
}

/// One side: the FP32 rows, their half copies with norms and rounding errors (as the label step
/// stores them), and their projections' half copies with norms and errors.
struct coded_side {
  int64_t rows{0};
  std::vector<float> fp32;
  rmm::device_uvector<uint16_t> half{0, stream()};
  rmm::device_uvector<float> error{0, stream()};
  rmm::device_uvector<float> sq{0, stream()};
  rmm::device_uvector<uint16_t> prefix{0, stream()};
  rmm::device_uvector<float> prefix_error{0, stream()};
  rmm::device_uvector<float> prefix_sq{0, stream()};
  std::vector<double> h_half, h_prefix;
  std::vector<float> h_error, h_sq, h_prefix_error, h_prefix_sq;
};

/// @p corpus: the projections are made from the half rows widened, with their rounding errors,
/// as the join makes a chunk's; otherwise from the FP32 rows, as it makes a probe block's.
coded_side code(pca_rotation::device_basis const& basis,
                std::vector<float> const& rows,
                int64_t d,
                bool corpus,
                raft::device_resources const& res)
{
  auto const mr = cudf::get_current_device_resource_ref();
  auto const w  = basis.prefix;
  coded_side s;
  s.rows       = static_cast<int64_t>(rows.size()) / d;
  s.fp32       = rows;
  auto const x = to_device(rows);
  s.half.resize(rows.size(), stream());
  s.error.resize(s.rows, stream());
  s.sq.resize(s.rows, stream());
  sirius::vss::narrow_to_float16(
    x.data(), static_cast<int64_t>(rows.size()), s.half.data(), stream());
  sirius::vss::half_rows_norms(
    x.data(), s.half.data(), s.rows, d, s.sq.data(), s.error.data(), nullptr, nullptr, stream());
  rmm::device_uvector<float> wide(rows.size(), stream());
  sirius::vss::widen_float16(
    s.half.data(), static_cast<int64_t>(rows.size()), wide.data(), stream());
  s.prefix.resize(s.rows * w, stream());
  s.prefix_error.resize(s.rows, stream());
  s.prefix_sq.resize(s.rows, stream());
  sirius::vss::prefix_rows_out out;
  out.error = s.prefix_error.data();
  out.sq    = s.prefix_sq.data();
  sirius::vss::rotate_prefix_rows(basis,
                                  corpus ? wide.data() : x.data(),
                                  s.rows,
                                  corpus ? s.error.data() : nullptr,
                                  s.prefix.data(),
                                  out,
                                  res,
                                  stream(),
                                  mr);
  for (auto const bits : to_host(s.half.data(), s.half.size())) {
    s.h_half.push_back(half_value(bits));
  }
  for (auto const bits : to_host(s.prefix.data(), s.prefix.size())) {
    s.h_prefix.push_back(half_value(bits));
  }
  s.h_error        = to_host(s.error.data(), s.rows);
  s.h_sq           = to_host(s.sq.data(), s.rows);
  s.h_prefix_error = to_host(s.prefix_error.data(), s.rows);
  s.h_prefix_sq    = to_host(s.prefix_sq.data(), s.rows);
  return s;
}

double fp32_distance(coded_side const& a, int64_t i, coded_side const& b, int64_t j, int64_t d)
{
  double s = 0;
  for (int64_t c = 0; c < d; ++c) {
    auto const v = static_cast<double>(a.fp32[i * d + c]) - static_cast<double>(b.fp32[j * d + c]);
    s += v * v;
  }
  return s;
}

double coded_distance(
  std::vector<double> const& a, int64_t i, std::vector<double> const& b, int64_t j, int64_t w)
{
  double s = 0;
  for (int64_t c = 0; c < w; ++c) {
    auto const v = a[i * w + c] - b[j * w + c];
    s += v * v;
  }
  return s;
}

/// The case for one shape: a basis fitted on the corpus, corpus and probe coded, every pair's
/// true FP32-row distance, each probe row's bound (its k-th nearest), the full-width limit and
/// stage 1's.
struct prefix_case {
  int64_t d, width, m, n;
  raft::device_resources res{stream()};
  pca_rotation rotation;
  std::optional<pca_rotation::device_basis> basis;
  coded_side x, p;
  std::vector<double> dist;  // m x n, FP64 from the FP32 rows
  std::vector<float> bound;
  rmm::device_uvector<float> limit{0, stream()};
  rmm::device_uvector<float> limit1{0, stream()};
  rmm::device_uvector<int64_t> rows{0, stream()};

  prefix_case(shape kind,
              int64_t dim,
              int64_t w,
              int64_t probes,
              int64_t corpus,
              uint32_t seed,
              int infinite_every = 0)
    : d(dim), width(w), m(probes), n(corpus), rotation(dim, w)
  {
    auto const mr = cudf::get_current_device_resource_ref();
    data_gen gen(kind, d, seed);
    auto const xs = gen.rows(n);
    auto ps       = gen.rows(m);
    if (kind == shape::duplicates) {
      // Every other probe row is a corpus row itself.
      for (int64_t r = 0; r < m; r += 2) {
        std::copy_n(xs.data() + (r % n) * d, d, ps.data() + r * d);
      }
    }
    {
      auto const dx = to_device(xs);
      REQUIRE(rotation.fit_once(dx.data(), n, res, stream(), mr));
    }
    basis.emplace(rotation.to_device(stream(), mr));
    x = code(*basis, xs, d, true, res);
    p = code(*basis, ps, d, false, res);
    dist.resize(m * n);
    bound.resize(m);
    std::vector<double> row(n);
    for (int64_t r = 0; r < m; ++r) {
      for (int64_t j = 0; j < n; ++j) {
        dist[r * n + j] = fp32_distance(p, r, x, j, d);
        row[j]          = dist[r * n + j];
      }
      std::nth_element(row.begin(), row.begin() + 9, row.end());
      bound[r] = infinite_every > 0 && r % infinite_every == 3
                   ? std::numeric_limits<float>::infinity()
                   : static_cast<float>(row[9]);
    }
    auto const d_bound = to_device(bound);
    limit.resize(m, stream());
    limit1.resize(m, stream());
    auto max_of = [](std::vector<float> const& v) { return *std::max_element(v.begin(), v.end()); };
    sirius::vss::float16_bound_limit(d_bound.data(),
                                     p.sq.data(),
                                     p.error.data(),
                                     max_of(x.h_error),
                                     std::sqrt(max_of(x.h_sq)),
                                     d,
                                     m,
                                     limit.data(),
                                     stream());
    sirius::vss::float16_bound_limit(d_bound.data(),
                                     p.prefix_sq.data(),
                                     p.prefix_error.data(),
                                     max_of(x.h_prefix_error),
                                     std::sqrt(max_of(x.h_prefix_sq)),
                                     width,
                                     m,
                                     limit1.data(),
                                     stream());
    std::vector<int64_t> all(m);
    std::iota(all.begin(), all.end(), 0);
    rows = to_device(all);
  }

  /// A filter over this case's probe and corpus; @p probe_sq replaces the projections' norms.
  std::unique_ptr<f16_prefix_filter> filter(int64_t min_pairs     = 0,
                                            int64_t scratch       = f16_prefix_filter::kScratch,
                                            float const* probe_sq = nullptr)
  {
    auto const mr = cudf::get_current_device_resource_ref();
    auto f        = std::make_unique<f16_prefix_filter>(width, stream(), mr, min_pairs, scratch);
    f->set_probe(
      p.prefix.data(), probe_sq != nullptr ? probe_sq : p.prefix_sq.data(), limit1.data());
    f->set_corpus(x.half.data(), n, d, x.prefix.data(), x.prefix_sq.data());
    return f;
  }

  /// One-stage (null @p prefix) or two-stage search of the whole corpus, ids 0..n-1.
  std::map<pair_key, float> single(f16_prefix_filter* prefix)
  {
    auto const mr = cudf::get_current_device_resource_ref();
    bound_candidates out(m * n + 1024, stream(), mr);
    sirius::vss::bound_filter_f16(x.half.data(),
                                  x.sq.data(),
                                  n,
                                  0,
                                  p.half.data(),
                                  p.sq.data(),
                                  rows.data(),
                                  m,
                                  d,
                                  limit.data(),
                                  sirius::vss::float16_slack{},
                                  out,
                                  stream(),
                                  prefix);
    return read_out(out);
  }

  /// The corpus as five slices of a grouped launch, each probe row searching every slice.
  std::map<pair_key, float> grouped(f16_prefix_filter* prefix)
  {
    auto const mr = cudf::get_current_device_resource_ref();
    bound_candidates out(m * n + 1024, stream(), mr);
    std::vector<bound_slice> slices;
    int64_t const cuts[] = {0, n / 7, n / 3, n / 2, (3 * n) / 4, n};
    for (int s = 0; s < 5; ++s) {
      slices.push_back(bound_slice{x.half.data() + cuts[s] * d,
                                   x.sq.data() + cuts[s],
                                   cuts[s + 1] - cuts[s],
                                   cuts[s],
                                   nullptr,
                                   rows.data(),
                                   m});
    }
    sirius::vss::bound_filter_group(
      slices, true, p.half.data(), p.sq.data(), d, limit.data(), out, stream(), mr, prefix);
    return read_out(out);
  }

  /// The pairs within their row's bound (by their FP32 rows) that @p got lacks.
  std::size_t missing(std::map<pair_key, float> const& got) const
  {
    std::size_t lost = 0;
    for (int64_t r = 0; r < m; ++r) {
      for (int64_t j = 0; j < n; ++j) {
        if (dist[r * n + j] > bound[r]) { continue; }
        lost += got.count(pair_key{static_cast<int32_t>(r), j}) == 0 ? 1 : 0;
      }
    }
    return lost;
  }

  /// @p a and @p b differ only by pairs at their row's full-width limit, within the FP32 sums'
  /// error (stage 2 sums on CUDA cores, the one-stage filter on tensor cores).
  void check_same(std::map<pair_key, float> const& a, std::map<pair_key, float> const& b) const
  {
    auto const lim = to_host(limit.data(), m);
    auto at_limit  = [&](pair_key const& k) {
      auto const r   = k.first;
      auto const h   = coded_distance(p.h_half, r, x.h_half, k.second, d);
      auto const tol = 4.0 * static_cast<double>(d) * 0x1p-24 *
                       std::pow(std::sqrt(p.h_sq[r]) + std::sqrt(x.h_sq[k.second]), 2.0);
      return std::abs(h - static_cast<double>(lim[r])) <= tol;
    };
    std::size_t only = 0;
    for (auto const& [k, v] : a) {
      if (b.count(k) == 0) {
        ++only;
        INFO("pair (" << k.first << ", " << k.second << ") only in the first");
        REQUIRE(at_limit(k));
      }
    }
    for (auto const& [k, v] : b) {
      if (a.count(k) == 0) {
        ++only;
        INFO("pair (" << k.first << ", " << k.second << ") only in the second");
        REQUIRE(at_limit(k));
      }
    }
    // Rows far from the origin have a wide FP32 error at the limit; elsewhere few pairs sit in it.
    WARN(only << " of " << a.size() << " pairs at the limit kept by one order of the sums only");
  }
};

std::initializer_list<shape> const all_shapes = {shape::random,
                                                 shape::principal,
                                                 shape::duplicates,
                                                 shape::offset,
                                                 shape::flat,
                                                 shape::near_duplicates};

}  // namespace

TEST_CASE("a row's projection is within its error of its pairs' distances", "[vss][prefix]")
{
  for (auto const kind : all_shapes) {
    INFO(name_of(kind));
    prefix_case c(kind, 256, 64, 120, 1500, 7u + static_cast<uint32_t>(kind));
    CHECK(c.rotation.principal());
    CHECK(c.rotation.defect() < 1e-10);
    // |h'_q - h'_x| <= |q - x| + e'_q + e'_x, the corpus side's projection made from its half
    // row and counting that row's rounding error.
    double worst = 0;
    for (int64_t r = 0; r < c.m; ++r) {
      for (int64_t j = 0; j < c.n; ++j) {
        auto const truth = std::sqrt(c.dist[r * c.n + j]);
        auto const got   = std::sqrt(coded_distance(c.p.h_prefix, r, c.x.h_prefix, j, c.width));
        auto const e     = static_cast<double>(c.p.h_prefix_error[r]) + c.x.h_prefix_error[j];
        worst            = std::max(worst, (got - truth) / e);
        if (got > truth + e) {
          INFO("row " << r << " id " << j << ": |h'_q - h'_x| " << got << ", |q - x| " << truth
                      << ", errors " << e);
          REQUIRE(got <= truth + e);
        }
      }
    }
    WARN(name_of(kind) << ": largest (|h'_q - h'_x| - |q - x|) / (e'_q + e'_x) = " << worst << "; "
                       << c.rotation.prefix_variance() << " of the variance in the prefix");
  }
}

TEST_CASE("the two-stage filter keeps every pair within the bound", "[vss][prefix]")
{
  sirius::test::test_current_device_resource const current_device;
  for (auto const kind : all_shapes) {
    INFO(name_of(kind));
    prefix_case c(kind, 256, 64, 200, 3000, 11u + static_cast<uint32_t>(kind));
    auto const one_stage = c.single(nullptr);
    REQUIRE(c.missing(one_stage) == 0);
    {
      auto f               = c.filter();
      auto const two_stage = c.single(f.get());
      REQUIRE(c.missing(two_stage) == 0);
      c.check_same(one_stage, two_stage);
      auto const t = f->counts();
      CHECK(t.launches == 1);
      CHECK(t.pairs == c.m * c.n);
      CHECK(t.infinite_rows == 0);
      WARN(name_of(kind) << ": " << t.survivors << " of " << t.pairs << " pairs passed the first "
                         << c.width << " of " << c.d << " components ("
                         << 100.0 * static_cast<double>(t.survivors) / static_cast<double>(t.pairs)
                         << "%), " << t.kept << " the full width"
                         << (t.redone > 0 ? "; redone in one stage" : ""));
    }
    {
      // A scratch overflow redoes the piece in one stage on the fused kernel: where the one-stage
      // filter runs that kernel too, the same pairs and distances.
      auto f            = c.filter(0, 4);
      auto const redone = c.single(f.get());
      CHECK(f->counts().redone == 1);
      if (sirius::vss::bound_filter_f16_uses_cutlass(c.d)) {
        c.check_same(one_stage, redone);
      } else {
        REQUIRE(redone == one_stage);
      }
    }
    {
      auto const one = c.grouped(nullptr);
      REQUIRE(c.missing(one) == 0);
      auto f         = c.filter();
      auto const two = c.grouped(f.get());
      REQUIRE(c.missing(two) == 0);
      c.check_same(one, two);
      CHECK(f->counts().launches == 1);
      CHECK(f->counts().pairs == c.m * c.n);
      auto g            = c.filter(0, 4);
      auto const redone = c.grouped(g.get());
      CHECK(g->counts().redone == 1);
      if (sirius::vss::bound_filter_f16_uses_cutlass(c.d)) {
        c.check_same(one, redone);
      } else {
        REQUIRE(redone == one);
      }
    }
    {
      // Under the threshold, one stage.
      auto f = c.filter(c.m * c.n + 1);
      REQUIRE(c.single(f.get()) == one_stage);
      CHECK(f->counts().launches == 0);
      CHECK(f->counts().below_threshold == 1);
    }
    {
      // Corpus rows outside the chunk the filter was given: one stage.
      auto f = c.filter();
      f->set_corpus(c.x.half.data() + c.d, c.n - 1, c.d, c.x.prefix.data(), c.x.prefix_sq.data());
      REQUIRE(c.single(f.get()) == one_stage);
      CHECK(f->counts().launches == 0);
    }
  }
}

TEST_CASE("rows with an infinite limit are searched in one stage", "[vss][prefix]")
{
  sirius::test::test_current_device_resource const current_device;
  for (auto const kind : {shape::principal, shape::near_duplicates}) {
    INFO(name_of(kind));
    prefix_case c(kind, 256, 64, 200, 3000, 21u + static_cast<uint32_t>(kind), 7);
    auto const one_stage = c.single(nullptr);
    REQUIRE(c.missing(one_stage) == 0);
    auto f               = c.filter();
    auto const two_stage = c.single(f.get());
    REQUIRE(c.missing(two_stage) == 0);
    c.check_same(one_stage, two_stage);
    auto const t           = f->counts();
    int64_t const rows_inf = (c.m + 3) / 7;
    CHECK(t.infinite_rows == rows_inf);
    CHECK(t.pairs == (c.m - rows_inf) * c.n);
    // Every pair of an infinite row passes; none of them went through stage 1.
    CHECK(t.survivors < (c.m - rows_inf) * c.n);
    auto g          = c.filter();
    auto const both = c.grouped(g.get());
    REQUIRE(c.missing(both) == 0);
    CHECK(g->counts().infinite_rows == 5 * rows_inf);
  }
}

TEST_CASE("stage 1 given the full norms in place of the projections' drops pairs", "[vss][prefix]")
{
  sirius::test::test_current_device_resource const current_device;
  // The completeness checks above would catch a mix-up of the norms stage 1 reads: with the
  // full-width norms the screened distance is too large, and pairs within the bound are lost.
  prefix_case c(shape::offset, 256, 64, 200, 3000, 31u);
  auto f = c.filter(0, f16_prefix_filter::kScratch, c.p.sq.data());
  CHECK(c.missing(c.single(f.get())) > 0);
}

TEST_CASE("the prefix filter switches itself off where the first components do not prune",
          "[vss][prefix]")
{
  sirius::test::test_current_device_resource const current_device;
  // An isotropic Gaussian: the first quarter of the components holds a quarter of each distance,
  // so most pairs pass stage 1. Past 1/128 of the pairs passing over two launches the filter
  // runs one-stage.
  prefix_case c(shape::flat, 256, 64, 200, 3000, 5u);
  auto f = c.filter();
  for (int launch = 0; launch < 4; ++launch) {
    REQUIRE(c.missing(c.single(f.get())) == 0);
    stream().sync();
  }
  auto const t = f->counts();
  CHECK(t.launches == 2);
  CHECK(t.off);
  CHECK(t.after_off == 2);
  CHECK(t.survivors * f16_prefix_filter::kOffRatio > t.pairs);
}

TEST_CASE("the prefix filter stays on where the first components carry the spread", "[vss][prefix]")
{
  sirius::test::test_current_device_resource const current_device;
  prefix_case c(shape::principal, 256, 64, 200, 6000, 9u);
  auto f = c.filter();
  for (int launch = 0; launch < 4; ++launch) {
    REQUIRE(c.missing(c.single(f.get())) == 0);
    stream().sync();
  }
  auto const t = f->counts();
  WARN("decaying spectrum: " << c.rotation.prefix_variance() << " of the variance in the first "
                             << c.width << " components; " << t.survivors << " of " << t.pairs
                             << " pairs passed them");
  CHECK(c.rotation.prefix_variance() > 0.99);
  CHECK(t.launches == 4);
  CHECK_FALSE(t.off);
}

TEST_CASE("two-stage against one-stage filter time on a decaying spectrum", "[.][vss_prefix_bench]")
{
  sirius::test::test_current_device_resource const current_device;
  // Rows of 1,024 independent components with standard deviation 1 / (1 + j / 64) (91% of the
  // variance in the first 384), coded as the join codes them, and a bound per probe row near its
  // pairs' 0.1% or 0.01% quantile (normal approximation): one m x n search each way, the
  // two-stage one with a fresh filter and a scratch the survivors fit in. Also the projections'
  // time per million rows.
  auto const* env = std::getenv("SIRIUS_VSS_BENCH_N");
  int64_t const n = env != nullptr ? std::atoll(env) : 262'144;
  int64_t const m = 8192, d = 1024, w = 384;
  auto const mr = cudf::get_current_device_resource_ref();
  raft::device_resources res{stream()};
  std::mt19937 gen(17);
  std::normal_distribution<float> g;
  std::vector<double> sigma(d);
  for (int64_t j = 0; j < d; ++j) {
    sigma[j] = 1.0 / (1.0 + static_cast<double>(j) / 64.0);
  }
  auto rows_of = [&](int64_t count) {
    std::vector<float> v(count * d);
    for (int64_t r = 0; r < count; ++r) {
      for (int64_t j = 0; j < d; ++j) {
        v[r * d + j] = static_cast<float>(g(gen) * sigma[j]);
      }
    }
    return v;
  };
  auto const xs = rows_of(n);
  auto const ps = rows_of(m);
  pca_rotation rotation(d, w);
  {
    auto const dx = to_device(xs);
    REQUIRE(rotation.fit_once(dx.data(), n, res, stream(), mr));
  }
  auto const basis = rotation.to_device(stream(), mr);
  stream().sync();
  auto const t0 = std::chrono::steady_clock::now();
  auto const x  = code(basis, xs, d, true, res);
  stream().sync();
  auto const coded_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  auto const p       = code(basis, ps, d, false, res);
  {
    rmm::device_uvector<float> wide(xs.size(), stream());
    sirius::vss::widen_float16(
      x.half.data(), static_cast<int64_t>(xs.size()), wide.data(), stream());
    rmm::device_uvector<uint16_t> out(n * w, stream());
    sirius::vss::prefix_rows_out o;
    sirius::vss::rotate_prefix_rows(
      basis, wide.data(), n, x.error.data(), out.data(), o, res, stream(), mr);
    stream().sync();
    auto const t1 = std::chrono::steady_clock::now();
    sirius::vss::rotate_prefix_rows(
      basis, wide.data(), n, x.error.data(), out.data(), o, res, stream(), mr);
    stream().sync();
    auto const s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    WARN("projections: " << 1e3 * s * 1e6 / static_cast<double>(n) << " ms per million rows (" << d
                         << " to " << w << ", FP64, pedantic math); the fit "
                         << rotation.fit_seconds() << " s on " << rotation.fit_rows()
                         << " rows; coding the corpus here " << coded_s << " s");
  }
  std::vector<int64_t> all(m);
  std::iota(all.begin(), all.end(), 0);
  auto const rows       = to_device(all);
  float const row_error = *std::max_element(x.h_error.begin(), x.h_error.end());
  float const row_norm  = std::sqrt(*std::max_element(x.h_sq.begin(), x.h_sq.end()));
  float const pre_error = *std::max_element(x.h_prefix_error.begin(), x.h_prefix_error.end());
  float const pre_norm  = std::sqrt(*std::max_element(x.h_prefix_sq.begin(), x.h_prefix_sq.end()));
  bound_candidates out(int64_t{1} << 26, stream(), mr);
  cudaEvent_t e0, e1;
  REQUIRE(cudaEventCreate(&e0) == cudaSuccess);
  REQUIRE(cudaEventCreate(&e1) == cudaSuccess);
  for (double const z : {3.09, 3.72}) {
    std::vector<float> bound(m);
    for (int64_t r = 0; r < m; ++r) {
      double mean = 0, var = 0;
      for (int64_t j = 0; j < d; ++j) {
        double const q = ps[r * d + j], s2 = sigma[j] * sigma[j];
        mean += q * q + s2;
        var += 4 * q * q * s2 + 2 * s2 * s2;
      }
      bound[r] = static_cast<float>(mean - z * std::sqrt(var));
    }
    auto const d_bound = to_device(bound);
    rmm::device_uvector<float> limit(m, stream()), limit1(m, stream());
    sirius::vss::float16_bound_limit(d_bound.data(),
                                     p.sq.data(),
                                     p.error.data(),
                                     row_error,
                                     row_norm,
                                     d,
                                     m,
                                     limit.data(),
                                     stream());
    sirius::vss::float16_bound_limit(d_bound.data(),
                                     p.prefix_sq.data(),
                                     p.prefix_error.data(),
                                     pre_error,
                                     pre_norm,
                                     w,
                                     m,
                                     limit1.data(),
                                     stream());
    f16_prefix_filter::totals t{};
    auto timed = [&](bool two_stage) {
      float best               = std::numeric_limits<float>::infinity();
      unsigned long long count = 0;
      for (int rep = 0; rep < 4; ++rep) {
        std::optional<f16_prefix_filter> prefix;
        if (two_stage) {
          prefix.emplace(w, stream(), mr, 0, int64_t{1} << 24);
          prefix->set_probe(p.prefix.data(), p.prefix_sq.data(), limit1.data());
          prefix->set_corpus(x.half.data(), n, d, x.prefix.data(), x.prefix_sq.data());
          prefix->scratch();
        }
        REQUIRE(cudaMemsetAsync(out.count.data(), 0, sizeof(unsigned long long), stream().get()) ==
                cudaSuccess);
        REQUIRE(cudaEventRecord(e0, stream().get()) == cudaSuccess);
        sirius::vss::bound_filter_f16(x.half.data(),
                                      x.sq.data(),
                                      n,
                                      0,
                                      p.half.data(),
                                      p.sq.data(),
                                      rows.data(),
                                      m,
                                      d,
                                      limit.data(),
                                      sirius::vss::float16_slack{},
                                      out,
                                      stream(),
                                      prefix ? &*prefix : nullptr);
        REQUIRE(cudaEventRecord(e1, stream().get()) == cudaSuccess);
        REQUIRE(cudaEventSynchronize(e1) == cudaSuccess);
        float ms = 0;
        REQUIRE(cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess);
        if (rep > 0) { best = std::min(best, ms); }
        count = to_host(out.count.data(), 1)[0];
        if (prefix) { t = prefix->counts(); }
      }
      return std::pair<float, unsigned long long>{best, count};
    };
    auto const [one_ms, one_count] = timed(false);
    auto const [two_ms, two_count] = timed(true);
    WARN("m " << m << " n " << n << " d " << d << " prefix " << w << " ("
              << rotation.prefix_variance() << " of the variance), bound at z = " << z
              << ": one-stage " << one_ms << " ms (" << one_count << " pairs), two-stage " << two_ms
              << " ms (" << two_count << " pairs; " << t.survivors << " of " << t.pairs
              << " passed the prefix, " << t.launches << " pieces, " << t.redone
              << " redone): " << one_ms / two_ms << "x");
    CHECK(two_count >= one_count * 99 / 100);
  }
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
}
