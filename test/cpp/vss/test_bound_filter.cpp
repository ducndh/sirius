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

#include "utils/test_current_device_resource.hpp"

#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda_runtime_api.h>

#include <catch.hpp>
#include <cuda_fp16.h>
#include <vss/bound_gemm.hpp>
#include <vss/cluster_lists.hpp>
#include <vss/device_rates.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using sirius::vss::bound_candidates;
using sirius::vss::bound_slice;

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
std::vector<T> to_host(rmm::device_uvector<T> const& d, std::size_t n)
{
  std::vector<T> h(n);
  if (n > 0) {
    REQUIRE(
      cudaMemcpyAsync(h.data(), d.data(), n * sizeof(T), cudaMemcpyDeviceToHost, stream().get()) ==
      cudaSuccess);
  }
  stream().sync();
  return h;
}

using pair_key = std::pair<int32_t, int64_t>;

/// The appended triples, keyed by (probe row, id); a pair appended twice fails.
std::map<pair_key, float> read_out(bound_candidates const& out)
{
  auto const count = to_host(out.count, 1)[0];
  REQUIRE(count <= static_cast<unsigned long long>(out.capacity()));
  auto const rows = to_host(out.rows, count);
  auto const ids  = to_host(out.ids, count);
  auto const d    = to_host(out.distances, count);
  std::map<pair_key, float> got;
  for (std::size_t i = 0; i < count; ++i) {
    REQUIRE(got.emplace(pair_key{rows[i], ids[i]}, d[i]).second);
  }
  return got;
}

/// One side of a search: rows of shifted int8 or half, with the norms the kernel takes.
struct side {
  int64_t rows{0};
  std::vector<int8_t> i8;
  std::vector<uint16_t> f16;
  std::vector<double> value;  // the components as the kernel sees them
  std::vector<int32_t> sq_i8;
  std::vector<float> sq_f16;
};

side make_side(int64_t rows, int64_t d, bool f16, std::mt19937& gen)
{
  side s;
  s.rows = rows;
  s.value.resize(rows * d);
  std::uniform_int_distribution<int> byte(-128, 127);
  std::uniform_real_distribution<float> unit(-1.f, 1.f);
  for (int64_t i = 0; i < rows * d; ++i) {
    if (f16) {
      auto const h = __float2half(unit(gen));
      uint16_t bits;
      std::memcpy(&bits, &h, sizeof(bits));
      s.f16.push_back(bits);
      s.value[i] = __half2float(h);
    } else {
      s.i8.push_back(static_cast<int8_t>(byte(gen)));
      s.value[i] = s.i8.back();
    }
  }
  for (int64_t r = 0; r < rows; ++r) {
    double sq = 0;
    for (int64_t c = 0; c < d; ++c) {
      sq += s.value[r * d + c] * s.value[r * d + c];
    }
    if (f16) {
      s.sq_f16.push_back(static_cast<float>(sq));
    } else {
      s.sq_i8.push_back(static_cast<int32_t>(sq));
    }
  }
  return s;
}

/// An int8 distance as the kernel writes it: the exact integer rounded up to a float (the same
/// value below 2^24).
double as_written_int8(double dist)
{
  auto f = static_cast<float>(dist);
  if (static_cast<double>(f) < dist) { f = std::nextafter(f, INFINITY); }
  return static_cast<double>(f);
}

double distance(side const& p, int64_t pr, side const& x, int64_t xr, int64_t d)
{
  double s = 0;
  for (int64_t c = 0; c < d; ++c) {
    auto const diff = p.value[pr * d + c] - x.value[xr * d + c];
    s += diff * diff;
  }
  return s;
}

/// Each probe row's bound: about @p share of its pairs with the corpus fall under it. Odd rows
/// get a fractional bound, which an integer distance must not round past.
std::vector<float> make_bounds(side const& p, side const& x, int64_t d, double share)
{
  std::vector<float> bound(p.rows);
  std::vector<double> ds(x.rows);
  for (int64_t r = 0; r < p.rows; ++r) {
    for (int64_t j = 0; j < x.rows; ++j) {
      ds[j] = distance(p, r, x, j, d);
    }
    auto const at = static_cast<std::size_t>(share * (x.rows - 1));
    std::nth_element(ds.begin(), ds.begin() + at, ds.end());
    bound[r] = static_cast<float>(ds[at]) + (r % 2 == 1 ? 0.5f : 0.f);
  }
  return bound;
}

/// What the search must return: every pair under its row's bound. For int8 the distances are
/// exact integers; for half they are FP32 sums, so pairs within @p tol of the bound may go
/// either way and distances may differ by @p tol.
void check_pairs(std::map<pair_key, float> const& got,
                 side const& p,
                 std::vector<int64_t> const& rows,
                 side const& x,
                 int64_t x_first,
                 int64_t n,
                 int64_t d,
                 std::vector<float> const& bound,
                 bool f16,
                 std::function<int64_t(int64_t)> const& id_of,
                 std::map<pair_key, float>& expected_seen)
{
  for (auto const r : rows) {
    for (int64_t j = 0; j < n; ++j) {
      auto const dist = distance(p, r, x, x_first + j, d);
      auto const tol  = f16 ? 1e-5 * (p.sq_f16[r] + x.sq_f16[x_first + j]) + 1e-3 : 0.0;
      pair_key const key{static_cast<int32_t>(r), id_of(j)};
      auto const it = got.find(key);
      if (dist <= bound[r] - tol) {
        INFO("row " << r << " id " << key.second << " distance " << dist << " bound " << bound[r]);
        REQUIRE(it != got.end());
      } else if (dist > bound[r] + tol) {
        INFO("row " << r << " id " << key.second << " distance " << dist << " bound " << bound[r]);
        REQUIRE(it == got.end());
      }
      if (it != got.end()) {
        if (f16) {
          REQUIRE(std::abs(it->second - dist) <= tol);
        } else {
          INFO("row " << r << " id " << key.second << " distance " << dist << " got "
                      << it->second);
          REQUIRE(static_cast<double>(it->second) == as_written_int8(dist));
        }
        expected_seen.emplace(key, it->second);
      }
    }
  }
}

void check_single(int64_t m, int64_t n, int64_t d, bool f16, bool with_map, uint32_t seed)
{
  INFO("m " << m << " n " << n << " d " << d << (f16 ? " half" : " int8")
            << (with_map ? " id_map" : ""));
  std::mt19937 gen(seed);
  // The probe side has more rows than the search reads, in a shuffled order.
  auto const p = make_side(m + 7, d, f16, gen);
  auto const x = make_side(n, d, f16, gen);
  std::vector<int64_t> all(p.rows);
  std::iota(all.begin(), all.end(), 0);
  std::shuffle(all.begin(), all.end(), gen);
  std::vector<int64_t> rows(all.begin(), all.begin() + m);
  auto const bound      = make_bounds(p, x, d, 0.02);
  int64_t const id_base = 1000;
  std::vector<int64_t> map(n);
  for (int64_t j = 0; j < n; ++j) {
    map[j] = 3 * j + 5;
  }
  auto const id_of = [&](int64_t j) { return with_map ? map[j] : id_base + j; };

  auto const mr = cudf::get_current_device_resource_ref();
  bound_candidates out(m * n / 8 + 1024, stream(), mr);
  REQUIRE(cudaMemsetAsync(out.count.data(), 0, sizeof(unsigned long long), stream().get()) ==
          cudaSuccess);
  auto const d_rows  = to_device(rows);
  auto const d_bound = to_device(bound);
  auto const d_map   = to_device(map);
  if (f16) {
    auto const dx = to_device(x.f16), dp = to_device(p.f16);
    auto const dxs = to_device(x.sq_f16), dps = to_device(p.sq_f16);
    sirius::vss::bound_filter_f16(dx.data(),
                                  dxs.data(),
                                  n,
                                  id_base,
                                  dp.data(),
                                  dps.data(),
                                  d_rows.data(),
                                  m,
                                  d,
                                  d_bound.data(),
                                  sirius::vss::float16_slack{},
                                  out,
                                  stream());
  } else {
    auto const dx = to_device(x.i8), dp = to_device(p.i8);
    auto const dxs = to_device(x.sq_i8), dps = to_device(p.sq_i8);
    sirius::vss::bound_filter_int8(dx.data(),
                                   dxs.data(),
                                   n,
                                   id_base,
                                   with_map ? d_map.data() : nullptr,
                                   dp.data(),
                                   dps.data(),
                                   d_rows.data(),
                                   m,
                                   d,
                                   d_bound.data(),
                                   out,
                                   stream());
  }
  auto const got = read_out(out);
  std::map<pair_key, float> seen;
  check_pairs(got, p, rows, x, 0, n, d, bound, f16, id_of, seen);
  REQUIRE(seen.size() == got.size());
}

}  // namespace

TEST_CASE("the bounded int8 search returns exactly the pairs under each row's bound", "[vss]")
{
  // Probe and corpus counts on and off the 128-row tile, widths through one to four 64-byte
  // staging steps and one ending half way through a 32-byte step.
  for (int64_t const d : {16, 48, 80, 96, 128, 256}) {
    check_single(300, 1500, d, false, false, 11 + static_cast<uint32_t>(d));
  }
  check_single(128, 1024, 96, false, true, 7);
  check_single(17, 129, 128, false, false, 8);
}

TEST_CASE("the bounded int8 search stays exact for wide rows, past 2^24", "[vss]")
{
  // Uniform bytes put |q|^2 near 5,461 d: past 2^24 from about 3,072-d, where a float norm or
  // distance no longer holds every integer. The pairs must still be exactly those under each
  // bound, and each distance the exact integer rounded up to float.
  for (int64_t const d : {272, 512, 1024, 2048, 3072, 4096, 6144}) {
    check_single(130, 640, d, false, false, 23 + static_cast<uint32_t>(d));
  }
  check_single(17, 300, 4096, false, true, 9);
}

TEST_CASE("the bounded int8 search is exact at the widest rows and the extreme codes", "[vss]")
{
  // 15,360-d is the widest INT8 codes allow (bound_filter_int8_supports); rows of all 127, all
  // -128 and alternating ones put every int32 sum of the epilogue and the largest code distance,
  // 255^2 * 15,360 = 998,784,000, next to their limits. Byte rows keep 256.
  int64_t const d = 15'360;
  REQUIRE(sirius::vss::bound_filter_int8_supports(d, true));
  REQUIRE_FALSE(sirius::vss::bound_filter_int8_supports(d + 16, true));
  REQUIRE(sirius::vss::bound_filter_int8_supports(256, false));
  REQUIRE_FALSE(sirius::vss::bound_filter_int8_supports(272, false));
  auto make = [&](std::vector<int> const& kinds) {
    side s;
    s.rows = static_cast<int64_t>(kinds.size());
    for (auto const kind : kinds) {
      double sq = 0;
      for (int64_t c = 0; c < d; ++c) {
        int const v = kind == 0   ? 127
                      : kind == 1 ? -128
                                  : ((c % 2 == 0) == (kind == 2) ? 127 : -128);
        s.i8.push_back(static_cast<int8_t>(v));
        s.value.push_back(v);
        sq += static_cast<double>(v) * v;
      }
      s.sq_i8.push_back(static_cast<int32_t>(sq));
    }
    return s;
  };
  auto const p     = make({0, 1, 2, 3});
  auto const x     = make({1, 0, 3, 2, 0, 1, 2});
  double const far = 255.0 * 255.0 * static_cast<double>(d);
  std::vector<float> const bound{std::numeric_limits<float>::infinity(),
                                 static_cast<float>(far),
                                 0.5f,
                                 static_cast<float>(far) - 64.f};
  std::vector<int64_t> const rows{0, 1, 2, 3};
  int64_t const n = x.rows, m = p.rows, id_base = 10;
  auto const mr = cudf::get_current_device_resource_ref();
  bound_candidates out(1024, stream(), mr);
  REQUIRE(cudaMemsetAsync(out.count.data(), 0, sizeof(unsigned long long), stream().get()) ==
          cudaSuccess);
  auto const dx = to_device(x.i8), dp = to_device(p.i8);
  auto const dxs = to_device(x.sq_i8), dps = to_device(p.sq_i8);
  auto const d_rows  = to_device(rows);
  auto const d_bound = to_device(bound);
  sirius::vss::bound_filter_int8(dx.data(),
                                 dxs.data(),
                                 n,
                                 id_base,
                                 nullptr,
                                 dp.data(),
                                 dps.data(),
                                 d_rows.data(),
                                 m,
                                 d,
                                 d_bound.data(),
                                 out,
                                 stream());
  auto const got = read_out(out);
  std::map<pair_key, float> seen;
  check_pairs(got, p, rows, x, 0, n, d, bound, false, [&](int64_t j) { return id_base + j; }, seen);
  REQUIRE(seen.size() == got.size());
  // Row 0 (no bound) and row 1 (bound = the largest distance) keep everything; row 2 only its
  // equal rows; row 3 all but the two farthest.
  REQUIRE(got.size() == 7 + 7 + 2 + 5);
}

TEST_CASE("the bounded half search returns the pairs under each row's bound", "[vss]")
{
  // Widths on and off the CUTLASS mainloop's 32-component step, one to many stages.
  for (int64_t const d : {16, 32, 48, 64, 96, 128, 256, 512, 1024}) {
    check_single(300, 1500, d, true, false, 21 + static_cast<uint32_t>(d));
  }
  check_single(17, 129, 960, true, false, 9);
  // Both tile kernels' tiles: exact multiples, one row past, one row short, one tile.
  for (int64_t const d : {64, 512}) {
    check_single(128, 256, d, true, false, 41);
    check_single(256, 512, d, true, false, 42);
    check_single(129, 257, d, true, false, 43);
    check_single(127, 255, d, true, false, 44);
    check_single(1000, 300, d, true, false, 45);
    check_single(33, 3000, d, true, false, 46);
  }
}

TEST_CASE("the half tile search runs CUTLASS only at widths its mainloop covers", "[vss]")
{
  using sirius::vss::bound_filter_f16_uses_cutlass;
  // A width ending inside a 32-component step would multiply stale shared memory.
  for (int64_t const d : {16, 48, 80, 112, 144, 1008, 3056}) {
    REQUIRE_FALSE(bound_filter_f16_uses_cutlass(d));
  }
  auto const* impl = std::getenv("SIRIUS_VSS_BOUND_IMPL");
  int device = 0, major = 0;
  REQUIRE(cudaGetDevice(&device) == cudaSuccess);
  REQUIRE(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess);
  std::string_view const forced{impl == nullptr ? "" : impl};
  // By default compute capability 8 only; forced, whatever the kernel can run on.
  bool const served = forced == "cutlass" ? major >= 8 : forced != "fused" && major == 8;
  // Narrow rows stay on the fused kernel by rule; forced, they take CUTLASS, as this suite then
  // tests.
  REQUIRE(bound_filter_f16_uses_cutlass(128) == (forced == "cutlass" && major >= 8));
  REQUIRE(bound_filter_f16_uses_cutlass(1024) == served);
  REQUIRE(bound_filter_f16_uses_cutlass(3072) == served);
  // The route the rule names is the route taken.
  auto const before = sirius::vss::f16_filter_launch_counts();
  check_single(300, 600, 1024, true, false, 77);
  auto const after = sirius::vss::f16_filter_launch_counts();
  REQUIRE(after.cutlass_single - before.cutlass_single == (served ? 1 : 0));
  REQUIRE(after.fused_single - before.fused_single == (served ? 0 : 1));
}

TEST_CASE("a half tile search keeps no pair of a padding row or column", "[vss]")
{
  // Accumulators of rows past the slice are whatever shared memory holds, so the previous launch
  // leaves +inf and NaN there; 128 x 256 tiles at these sizes all have padding on both sides.
  int64_t const d = 1024;
  std::mt19937 gen(51);
  auto const p     = make_side(150, d, true, gen);
  auto const x     = make_side(300, d, true, gen);
  auto const bound = make_bounds(p, x, d, 0.02);
  std::vector<int64_t> rows(130);
  std::iota(rows.begin(), rows.end(), 0);
  auto const mr = cudf::get_current_device_resource_ref();
  auto const dx = to_device(x.f16), dp = to_device(p.f16);
  auto const dxs = to_device(x.sq_f16), dps = to_device(p.sq_f16);
  auto const d_rows  = to_device(rows);
  auto const d_bound = to_device(bound);
  // Half infinity in every component of both sides; all pairs "pass" under an infinite bound.
  auto const inf_rows = to_device(std::vector<uint16_t>(static_cast<std::size_t>(512 * d), 0x7c00));
  auto const zero_sq  = to_device(std::vector<float>(512, 0.f));
  auto const inf_bound = to_device(std::vector<float>(512, std::numeric_limits<float>::infinity()));
  auto const all_rows  = [] {
    std::vector<int64_t> r(512);
    std::iota(r.begin(), r.end(), 0);
    return r;
  }();
  auto const d_all = to_device(all_rows);
  bound_candidates out(150 * 300 + 1024, stream(), mr);
  bound_candidates poison(1024, stream(), mr);
  for (int round = 0; round < 32; ++round) {
    REQUIRE(cudaMemsetAsync(poison.count.data(), 0, sizeof(unsigned long long), stream().get()) ==
            cudaSuccess);
    sirius::vss::bound_filter_f16(inf_rows.data(),
                                  zero_sq.data(),
                                  512,
                                  0,
                                  inf_rows.data(),
                                  zero_sq.data(),
                                  d_all.data(),
                                  512,
                                  d,
                                  inf_bound.data(),
                                  sirius::vss::float16_slack{},
                                  poison,
                                  stream());
    REQUIRE(cudaMemsetAsync(out.count.data(), 0, sizeof(unsigned long long), stream().get()) ==
            cudaSuccess);
    if (round % 2 == 0) {
      sirius::vss::bound_filter_f16(dx.data(),
                                    dxs.data(),
                                    300,
                                    0,
                                    dp.data(),
                                    dps.data(),
                                    d_rows.data(),
                                    130,
                                    d,
                                    d_bound.data(),
                                    sirius::vss::float16_slack{},
                                    out,
                                    stream());
    } else {
      std::vector<bound_slice> slices{
        bound_slice{dx.data(), dxs.data(), 300, 0, nullptr, d_rows.data(), 130}};
      auto const before = sirius::vss::f16_filter_launch_counts();
      sirius::vss::bound_filter_group(
        slices, true, dp.data(), dps.data(), d, d_bound.data(), out, stream(), mr);
      auto const after = sirius::vss::f16_filter_launch_counts();
      REQUIRE(after.cutlass_group - before.cutlass_group ==
              (sirius::vss::bound_filter_f16_uses_cutlass(d) ? 1 : 0));
    }
    auto const got = read_out(out);
    std::map<pair_key, float> seen;
    check_pairs(got, p, rows, x, 0, 300, d, bound, true, [](int64_t j) { return j; }, seen);
    REQUIRE(seen.size() == got.size());
  }
}

TEST_CASE("a half search adds the slack to each row's bound", "[vss]")
{
  for (int64_t const d : {128, 512}) {
    INFO("d " << d);
    std::mt19937 gen(61);
    auto const p      = make_side(300, d, true, gen);
    auto const x      = make_side(1000, d, true, gen);
    auto const target = make_bounds(p, x, d, 0.02);
    sirius::vss::float16_slack const slack{0.01f, 0.02f, 0.03f, 5.f};
    // The bound handed in sits below the target by exactly the row's slack.
    std::vector<float> bound(target.size());
    for (std::size_t r = 0; r < target.size(); ++r) {
      auto const qn = std::sqrt(p.sq_f16[r]);
      bound[r]      = target[r] -
                 (slack.a * qn * slack.x_max + slack.b * (qn + slack.x_max) * (qn + slack.x_max) +
                  slack.c * (qn + slack.x_max));
    }
    std::vector<int64_t> rows(p.rows);
    std::iota(rows.begin(), rows.end(), 0);
    auto const mr = cudf::get_current_device_resource_ref();
    auto const dx = to_device(x.f16), dp = to_device(p.f16);
    auto const dxs = to_device(x.sq_f16), dps = to_device(p.sq_f16);
    auto const d_rows  = to_device(rows);
    auto const d_bound = to_device(bound);
    bound_candidates out(p.rows * x.rows / 4 + 1024, stream(), mr);
    REQUIRE(cudaMemsetAsync(out.count.data(), 0, sizeof(unsigned long long), stream().get()) ==
            cudaSuccess);
    sirius::vss::bound_filter_f16(dx.data(),
                                  dxs.data(),
                                  x.rows,
                                  0,
                                  dp.data(),
                                  dps.data(),
                                  d_rows.data(),
                                  p.rows,
                                  d,
                                  d_bound.data(),
                                  slack,
                                  out,
                                  stream());
    auto const got = read_out(out);
    std::map<pair_key, float> seen;
    check_pairs(got, p, rows, x, 0, x.rows, d, target, true, [](int64_t j) { return j; }, seen);
    REQUIRE(seen.size() == got.size());
  }
}

// Hidden: 10 GB of device memory. Probe and corpus offsets past 2^31 values, single and grouped: an
// iterator offset held in 32 bits would read the wrong rows or fault.
TEST_CASE("a half tile search reads rows past 2^31 values of either side", "[.][vss_big]")
{
  sirius::test::test_current_device_resource const current_device;
  int64_t const d = 4096, total = 600'000, live = 256;
  std::mt19937 gen(71);
  auto const p     = make_side(live, d, true, gen);
  auto const x     = make_side(live, d, true, gen);
  auto const bound = make_bounds(p, x, d, 0.05);
  auto const mr    = cudf::get_current_device_resource_ref();
  // The live rows sit at the end of each side. The other corpus rows hold 2.125 (half 0x4040) in
  // every component, far past every live probe row's bound.
  rmm::device_uvector<uint16_t> dx(static_cast<std::size_t>(total * d), stream());
  rmm::device_uvector<uint16_t> dp(static_cast<std::size_t>(total * d), stream());
  REQUIRE(cudaMemsetAsync(dx.data(), 0x40, dx.size() * 2, stream().get()) == cudaSuccess);
  REQUIRE(cudaMemsetAsync(dp.data(), 0, dp.size() * 2, stream().get()) == cudaSuccess);
  auto const at = (total - live) * d;
  REQUIRE(
    cudaMemcpyAsync(
      dx.data() + at, x.f16.data(), x.f16.size() * 2, cudaMemcpyHostToDevice, stream().get()) ==
    cudaSuccess);
  REQUIRE(
    cudaMemcpyAsync(
      dp.data() + at, p.f16.data(), p.f16.size() * 2, cudaMemcpyHostToDevice, stream().get()) ==
    cudaSuccess);
  std::vector<float> xsq(total, 2.125f * 2.125f * d), psq(total, 0.f), lim(total, -1.f);
  std::vector<int64_t> rows(live);
  std::copy(x.sq_f16.begin(), x.sq_f16.end(), xsq.end() - live);
  std::copy(p.sq_f16.begin(), p.sq_f16.end(), psq.end() - live);
  std::copy(bound.begin(), bound.end(), lim.end() - live);
  std::iota(rows.begin(), rows.end(), total - live);
  auto const d_xsq = to_device(xsq), d_psq = to_device(psq), d_lim = to_device(lim);
  auto const d_rows = to_device(rows);
  for (bool const grouped : {false, true}) {
    INFO((grouped ? "grouped" : "single"));
    bound_candidates out(live * live + 1024, stream(), mr);
    REQUIRE(cudaMemsetAsync(out.count.data(), 0, sizeof(unsigned long long), stream().get()) ==
            cudaSuccess);
    if (grouped) {
      std::vector<bound_slice> slices{
        bound_slice{dx.data(), d_xsq.data(), total, 0, nullptr, d_rows.data(), live}};
      sirius::vss::bound_filter_group(
        slices, true, dp.data(), d_psq.data(), d, d_lim.data(), out, stream(), mr);
    } else {
      sirius::vss::bound_filter_f16(dx.data(),
                                    d_xsq.data(),
                                    total,
                                    0,
                                    dp.data(),
                                    d_psq.data(),
                                    d_rows.data(),
                                    live,
                                    d,
                                    d_lim.data(),
                                    sirius::vss::float16_slack{},
                                    out,
                                    stream());
    }
    auto got = read_out(out);
    // Back to the live rows' own numbering for the oracle, which holds only those.
    std::map<pair_key, float> local;
    for (auto const& [key, dist] : got) {
      REQUIRE(key.first >= total - live);
      REQUIRE(key.second >= total - live);
      local.emplace(
        pair_key{static_cast<int32_t>(key.first - (total - live)), key.second - (total - live)},
        dist);
    }
    std::vector<int64_t> local_rows(live);
    std::iota(local_rows.begin(), local_rows.end(), 0);
    std::map<pair_key, float> seen;
    check_pairs(
      local, p, local_rows, x, 0, live, d, bound, true, [](int64_t j) { return j; }, seen);
    REQUIRE(seen.size() == local.size());
  }
}

TEST_CASE("a grouped bounded search answers each slice as a search of its own", "[vss]")
{
  struct grouped_case {
    bool f16;
    int64_t d;
    bool with_map;
  };
  for (auto const& c : std::vector<grouped_case>{{false, 96, false},
                                                 {true, 96, false},
                                                 {true, 96, true},
                                                 {true, 256, false},
                                                 {true, 512, false},
                                                 {true, 512, true}}) {
    bool const f16 = c.f16, with_map = c.with_map;
    int64_t const d = c.d;
    INFO((f16 ? "half" : "int8") << " d " << d << (with_map ? " id_map" : ""));
    std::mt19937 gen(f16 ? 31 : 32);
    auto const p     = make_side(400, d, f16, gen);
    auto const x     = make_side(2000, d, f16, gen);
    auto const bound = make_bounds(p, x, d, 0.02);
    // Slices of the one corpus: (first row, rows, probe rows); one of each kernel shape.
    struct cut {
      int64_t first, n;
      std::vector<int64_t> rows;
    };
    std::vector<cut> cuts;
    std::vector<int64_t> all(p.rows);
    std::iota(all.begin(), all.end(), 0);
    std::shuffle(all.begin(), all.end(), gen);
    cuts.push_back({0, 700, {all.begin(), all.begin() + 300}});
    cuts.push_back({700, 129, {all.begin() + 50, all.begin() + 53}});
    cuts.push_back({829, 1171, {all.begin() + 100, all.begin() + 230}});
    auto const mr      = cudf::get_current_device_resource_ref();
    auto const dx_i8   = to_device(x.i8);
    auto const dp_i8   = to_device(p.i8);
    auto const dx_f16  = to_device(x.f16);
    auto const dp_f16  = to_device(p.f16);
    auto const dxs_i8  = to_device(x.sq_i8);
    auto const dps_i8  = to_device(p.sq_i8);
    auto const dxs_f   = to_device(x.sq_f16);
    auto const dps_f   = to_device(p.sq_f16);
    auto const d_bound = to_device(bound);
    std::vector<int64_t> map(x.rows);
    for (int64_t j = 0; j < x.rows; ++j) {
      map[j] = 7 * j + 3;
    }
    auto const d_map = to_device(map);
    std::vector<rmm::device_uvector<int64_t>> d_rows;
    std::vector<bound_slice> slices;
    for (auto const& c : cuts) {
      d_rows.push_back(to_device(c.rows));
      void const* xs  = f16 ? static_cast<void const*>(dx_f16.data() + c.first * d)
                            : static_cast<void const*>(dx_i8.data() + c.first * d);
      void const* xsq = f16 ? static_cast<void const*>(dxs_f.data() + c.first)
                            : static_cast<void const*>(dxs_i8.data() + c.first);
      slices.push_back(bound_slice{xs,
                                   xsq,
                                   c.n,
                                   10 * c.first,
                                   with_map ? d_map.data() + c.first : nullptr,
                                   d_rows.back().data(),
                                   static_cast<int64_t>(c.rows.size())});
    }
    bound_candidates out(200000, stream(), mr);
    REQUIRE(cudaMemsetAsync(out.count.data(), 0, sizeof(unsigned long long), stream().get()) ==
            cudaSuccess);
    sirius::vss::bound_filter_group(
      slices,
      f16,
      f16 ? static_cast<void const*>(dp_f16.data()) : static_cast<void const*>(dp_i8.data()),
      f16 ? static_cast<void const*>(dps_f.data()) : static_cast<void const*>(dps_i8.data()),
      d,
      d_bound.data(),
      out,
      stream(),
      mr);
    auto const got = read_out(out);
    std::map<pair_key, float> seen;
    for (auto const& c : cuts) {
      auto const first = c.first;
      check_pairs(
        got,
        p,
        c.rows,
        x,
        first,
        c.n,
        d,
        bound,
        f16,
        [&](int64_t j) { return with_map ? map[first + j] : 10 * first + j; },
        seen);
    }
    REQUIRE(seen.size() == got.size());
  }
}

// Not run by default: the kernel's rate at join shapes (SIRIUS_VSS_BENCH_N corpus rows, default
// 1M, against 10k probe rows), against this device's measured tensor peaks.
namespace {

/// An accumulator, its bounds and a candidate buffer on the device, built on the host.
struct merge_case {
  int64_t n_rows{0}, k{0};
  std::vector<float> acc_d, bound;
  std::vector<int64_t> acc_n;
  std::vector<int32_t> c_rows;
  std::vector<int64_t> c_ids;
  std::vector<float> c_d;
};

/// Distances from a handful of values, so that ties are common: zeros of both signs, negatives
/// (an inner-product join's), +inf (a miss's) and a NaN.
float tied_value(std::mt19937& gen)
{
  static constexpr std::array<float, 12> values{0.f,
                                                -0.f,
                                                1.f,
                                                1.f,
                                                2.f,
                                                2.f,
                                                3.f,
                                                -1.f,
                                                -2.5f,
                                                7.f,
                                                INFINITY,
                                                std::numeric_limits<float>::quiet_NaN()};
  std::uniform_int_distribution<std::size_t> pick(0, values.size() - 1);
  // NaN rarely: once in a few hundred draws.
  auto v = values[pick(gen)];
  if (std::isnan(v) && std::uniform_int_distribution<int>(0, 40)(gen) != 0) { v = 2.f; }
  return v;
}

merge_case make_merge_case(int64_t n_rows, int64_t k, int64_t n_cand, std::mt19937& gen)
{
  merge_case c;
  c.n_rows = n_rows;
  c.k      = k;
  c.acc_d.resize(n_rows * k);
  c.acc_n.resize(n_rows * k);
  c.bound.resize(n_rows);
  std::uniform_int_distribution<int> kind(0, 9);
  std::uniform_int_distribution<int64_t> id(0, 50);
  for (int64_t r = 0; r < n_rows; ++r) {
    auto const shape = kind(gen);
    // 0: all misses; 1: fewer than k entries, then misses; 2: unsorted; else: full and sorted.
    int64_t const filled = shape == 0   ? 0
                           : shape == 1 ? std::uniform_int_distribution<int64_t>(0, k - 1)(gen)
                                        : k;
    std::vector<std::pair<float, int64_t>> row;
    for (int64_t j = 0; j < filled; ++j) {
      row.emplace_back(tied_value(gen), id(gen));
    }
    if (shape != 2) {
      // As the merge ranks them: by the flipped bits, stable.
      auto const rank = [](float d) {
        uint32_t bits;
        std::memcpy(&bits, &d, sizeof(bits));
        return (bits & 0x80000000u) != 0 ? ~bits : (bits | 0x80000000u);
      };
      std::stable_sort(row.begin(), row.end(), [&](auto const& a, auto const& b) {
        return rank(a.first) < rank(b.first);
      });
    }
    for (int64_t j = 0; j < k; ++j) {
      c.acc_d[r * k + j] = j < filled ? row[j].first : INFINITY;
      c.acc_n[r * k + j] = j < filled ? row[j].second : -1;
    }
    auto const b = kind(gen);
    c.bound[r]   = b < 3 ? INFINITY : b < 6 ? 0.5f : 100.f;
  }
  // Rows drawn so that some get none, some fewer than k and some many; a few pairs repeat.
  std::uniform_int_distribution<int64_t> any_row(0, n_rows - 1);
  std::uniform_int_distribution<int64_t> crowded(0, std::max<int64_t>(n_rows / 50, 1) - 1);
  for (int64_t i = 0; i < n_cand; ++i) {
    if (i > 0 && kind(gen) == 0) {
      c.c_rows.push_back(c.c_rows.back());
      c.c_ids.push_back(c.c_ids.back());
      c.c_d.push_back(kind(gen) < 5 ? c.c_d.back() : tied_value(gen));
      continue;
    }
    c.c_rows.push_back(static_cast<int32_t>(kind(gen) < 3 ? crowded(gen) : any_row(gen)));
    c.c_ids.push_back(id(gen));
    c.c_d.push_back(tied_value(gen));
  }
  return c;
}

struct merge_state {
  rmm::device_uvector<float> acc_d, bound;
  rmm::device_uvector<int64_t> acc_n;
};

merge_state upload(merge_case const& c)
{
  return {to_device(c.acc_d), to_device(c.bound), to_device(c.acc_n)};
}

bound_candidates upload_candidates(merge_case const& c, int64_t from, int64_t n)
{
  bound_candidates out(std::max<int64_t>(n, 1), stream(), cudf::get_current_device_resource_ref());
  if (n > 0) {
    REQUIRE(cudaMemcpy(out.rows.data(), c.c_rows.data() + from, n * 4, cudaMemcpyHostToDevice) ==
            cudaSuccess);
    REQUIRE(cudaMemcpy(out.ids.data(), c.c_ids.data() + from, n * 8, cudaMemcpyHostToDevice) ==
            cudaSuccess);
    REQUIRE(cudaMemcpy(out.distances.data(), c.c_d.data() + from, n * 4, cudaMemcpyHostToDevice) ==
            cudaSuccess);
  }
  return out;
}

template <class T>
bool same_bytes(std::vector<T> const& a, rmm::device_uvector<T> const& b)
{
  auto const hb = to_host(b, b.size());
  return a.size() == hb.size() && std::memcmp(a.data(), hb.data(), a.size() * sizeof(T)) == 0;
}

/// fminf() as the device computes it: of two zeros, -0 whichever comes first.
float device_fmin(float a, float b)
{
  if (std::isnan(a)) { return b; }
  if (std::isnan(b)) { return a; }
  if (a == b) { return std::signbit(a) ? a : b; }
  return a < b ? a : b;
}

/// merge_bound_candidates() as one stable sort of each row's accumulator entries followed by its
/// candidates in their order, keeping the first k and lowering the bound to the k-th distance.
void merge_on_host(merge_case& c, int64_t from, int64_t n)
{
  auto const rank = [](float d) {
    uint32_t bits;
    std::memcpy(&bits, &d, sizeof(bits));
    return (bits & 0x80000000u) != 0 ? ~bits : (bits | 0x80000000u);
  };
  std::vector<std::vector<std::pair<float, int64_t>>> rows(c.n_rows);
  for (int64_t r = 0; r < c.n_rows; ++r) {
    for (int64_t j = 0; j < c.k; ++j) {
      rows[r].emplace_back(c.acc_d[r * c.k + j], c.acc_n[r * c.k + j]);
    }
  }
  for (int64_t i = from; i < from + n; ++i) {
    rows[c.c_rows[i]].emplace_back(c.c_d[i], c.c_ids[i]);
  }
  for (int64_t r = 0; r < c.n_rows; ++r) {
    std::stable_sort(rows[r].begin(), rows[r].end(), [&](auto const& a, auto const& b) {
      return rank(a.first) < rank(b.first);
    });
    for (int64_t j = 0; j < c.k; ++j) {
      c.acc_d[r * c.k + j] = rows[r][j].first;
      c.acc_n[r * c.k + j] = rows[r][j].second;
    }
    c.bound[r] = device_fmin(c.bound[r], rows[r][c.k - 1].first);
  }
}

}  // namespace

TEST_CASE("the row merge leaves the accumulator and bounds as one sort of each row does", "[vss]")
{
  auto const mr = cudf::get_current_device_resource_ref();
  std::mt19937 gen(11);
  for (int64_t const k : {1, 3, 10, 33}) {
    for (int64_t const n_rows : {1, 7, 2000}) {
      for (int64_t const n_cand : {1, 5, 300, 20000}) {
        // Several merges in a row, as a join's flushes are; the row merge in pieces of 64
        // candidates too.
        for (int64_t const piece : {int64_t{0}, int64_t{64}}) {
          auto c    = make_merge_case(n_rows, k, 3 * n_cand, gen);
          auto rows = upload(c);
          for (int call = 0; call < 3; ++call) {
            auto const cand = upload_candidates(c, call * n_cand, n_cand);
            merge_on_host(c, call * n_cand, n_cand);
            sirius::vss::merge_bound_candidates(rows.acc_d.data(),
                                                rows.acc_n.data(),
                                                n_rows,
                                                k,
                                                cand,
                                                n_cand,
                                                rows.bound.data(),
                                                stream(),
                                                mr,
                                                piece);
            INFO("k " << k << ", rows " << n_rows << ", candidates " << n_cand << ", piece "
                      << piece << ", call " << call);
            CHECK(same_bytes(c.acc_d, rows.acc_d));
            CHECK(same_bytes(c.acc_n, rows.acc_n));
            CHECK(same_bytes(c.bound, rows.bound));
          }
        }
      }
    }
  }
}

TEST_CASE("the row merge's scratch follows its candidates and not the accumulator", "[vss]")
{
  auto const small = sirius::vss::merge_bound_candidates_scratch(10'000'000, 10, 100'000);
  CHECK(small < std::size_t{64} << 20);
  CHECK(sirius::vss::merge_bound_candidates_scratch(10'000'000, 10, 0) == 0);
  CHECK(sirius::vss::merge_bound_candidates_scratch(1'000, 10, std::int64_t{1} << 30) <
        std::size_t{2} << 30);
}

TEST_CASE("the trim to each row's limit keeps the same triples in the same order in pieces",
          "[vss]")
{
  auto const mr = cudf::get_current_device_resource_ref();
  std::mt19937 gen(5);
  for (int64_t const n_rows : {1, 13, 3000}) {
    for (int64_t const n : {1, 7, 1000, 50000}) {
      std::uniform_int_distribution<int32_t> row(0, static_cast<int32_t>(n_rows - 1));
      std::uniform_real_distribution<float> value(0.f, 1.f);
      std::vector<int32_t> rows(n);
      std::vector<int64_t> ids(n);
      std::vector<float> codes(n), limit(n_rows);
      for (int64_t i = 0; i < n; ++i) {
        rows[i]  = row(gen);
        ids[i]   = i * 7 + 3;
        codes[i] = value(gen);
      }
      for (auto& l : limit) {
        l = value(gen);
      }
      // All kept, none kept, and a mix.
      for (float const scale : {2.f, -1.f, 1.f}) {
        std::vector<float> lim(limit);
        for (auto& l : lim) {
          l = scale > 1.f ? 2.f : scale < 0.f ? -1.f : l;
        }
        std::vector<std::tuple<int32_t, int64_t, float>> want;
        for (int64_t i = 0; i < n; ++i) {
          if (codes[i] <= lim[rows[i]]) { want.emplace_back(rows[i], ids[i], codes[i]); }
        }
        for (int64_t const piece : {int64_t{0}, int64_t{1}, int64_t{64}, int64_t{999}}) {
          auto d_rows     = to_device(rows);
          auto d_ids      = to_device(ids);
          auto d_codes    = to_device(codes);
          auto d_lim      = to_device(lim);
          auto const kept = sirius::vss::keep_within_row_limit(d_rows.data(),
                                                               d_ids.data(),
                                                               d_codes.data(),
                                                               n,
                                                               d_lim.data(),
                                                               n_rows,
                                                               10,
                                                               nullptr,
                                                               stream(),
                                                               mr,
                                                               piece);
          INFO("rows " << n_rows << ", triples " << n << ", piece " << piece);
          REQUIRE(kept == static_cast<int64_t>(want.size()));
          auto const h_rows  = to_host(d_rows, d_rows.size());
          auto const h_ids   = to_host(d_ids, d_ids.size());
          auto const h_codes = to_host(d_codes, d_codes.size());
          std::size_t wrong  = 0;
          for (int64_t i = 0; i < kept; ++i) {
            wrong += want[i] != std::make_tuple(h_rows[i], h_ids[i], h_codes[i]);
          }
          CHECK(wrong == 0);
        }
      }
    }
  }
  // Its scratch stops growing at a piece's triples.
  CHECK(sirius::vss::keep_within_row_limit_scratch(int64_t{1} << 30) ==
        sirius::vss::keep_within_row_limit_scratch(int64_t{1} << 24));
  CHECK(sirius::vss::keep_within_row_limit_scratch(int64_t{1} << 24) < std::size_t{512} << 20);
}

TEST_CASE("the gap trim's scratch holds the sorted path's second buffer of codes", "[vss]")
{
  struct restore {
    ~restore() { ::unsetenv("SIRIUS_VSS_GAP_SORT"); }
  } restore_env;
  int64_t const n = int64_t{1} << 20, rows = 10000;
  ::setenv("SIRIUS_VSS_GAP_SORT", "0", 1);
  auto const selected = sirius::vss::gap_rescore_bound_scratch(n, rows, 10);
  ::setenv("SIRIUS_VSS_GAP_SORT", "1", 1);
  auto const sorted = sirius::vss::gap_rescore_bound_scratch(n, rows, 10);
  CHECK(selected >= static_cast<std::size_t>(n) * 4 + static_cast<std::size_t>(rows) * 12);
  CHECK(sorted >= selected + static_cast<std::size_t>(n) * 4);
  ::unsetenv("SIRIUS_VSS_GAP_SORT");
  CHECK(sirius::vss::gap_rescore_bound_scratch(n, rows, 128) == sorted);
}

TEST_CASE("merge throughput", "[.][vss_bench]")
{
  sirius::test::test_current_device_resource const current_device;
  auto const mr        = cudf::get_current_device_resource_ref();
  auto const* env      = std::getenv("SIRIUS_VSS_BENCH_ROWS");
  int64_t const n_rows = env != nullptr ? std::atoll(env) : 6'306'709;
  int64_t const k      = 10;
  std::mt19937 gen(3);
  // A sorted accumulator of distinct distances in [0, 1).
  std::vector<float> acc_d(n_rows * k);
  std::vector<int64_t> acc_n(n_rows * k);
  std::uniform_real_distribution<float> unit(0.f, 1.f);
  for (int64_t r = 0; r < n_rows; ++r) {
    for (int64_t j = 0; j < k; ++j) {
      acc_d[r * k + j] = unit(gen);
      acc_n[r * k + j] = r * k + j;
    }
    std::sort(acc_d.begin() + r * k, acc_d.begin() + (r + 1) * k);
  }
  std::vector<float> bound(n_rows, 1.f);
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  for (int64_t const n_cand : {int64_t{1'000},
                               int64_t{10'000},
                               int64_t{100'000},
                               int64_t{1'000'000},
                               int64_t{4'000'000},
                               int64_t{16'000'000},
                               int64_t{63'000'000},
                               int64_t{250'000'000}}) {
    if (n_cand > 4 * n_rows * k) { continue; }
    merge_case c;
    c.c_rows.resize(n_cand);
    c.c_ids.resize(n_cand);
    c.c_d.resize(n_cand);
    std::uniform_int_distribution<int64_t> any_row(0, n_rows - 1);
    for (int64_t i = 0; i < n_cand; ++i) {
      c.c_rows[i] = static_cast<int32_t>(any_row(gen));
      c.c_ids[i]  = -2 - i;
      c.c_d[i]    = unit(gen);
    }
    auto const cand = upload_candidates(c, 0, n_cand);
    float ms        = 0;
    for (int rep = 0; rep < 4; ++rep) {
      auto d = to_device(acc_d);
      auto n = to_device(acc_n);
      auto b = to_device(bound);
      stream().sync();
      cudaEventRecord(start, stream().get());
      sirius::vss::merge_bound_candidates(
        d.data(), n.data(), n_rows, k, cand, n_cand, b.data(), stream(), mr);
      cudaEventRecord(stop, stream().get());
      cudaEventSynchronize(stop);
      float t = 0;
      cudaEventElapsedTime(&t, start, stop);
      if (rep > 0) { ms += t / 3; }
    }
    std::printf("merge rows %lld k %lld candidates %lld: %.3f ms\n",
                static_cast<long long>(n_rows),
                static_cast<long long>(k),
                static_cast<long long>(n_cand),
                ms);
  }
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
}

TEST_CASE("bounded search throughput", "[.][vss_bench]")
{
  sirius::test::test_current_device_resource const current_device;
  sirius::vss::device_rates peak;
  REQUIRE(sirius::vss::measure_device_rates(peak));
  auto const* env = std::getenv("SIRIUS_VSS_BENCH_N");
  int64_t const n = env != nullptr ? std::atoll(env) : 1'000'000;
  int64_t const m = 10'000;
  auto const mr   = cudf::get_current_device_resource_ref();
  std::mt19937 gen(5);
  for (bool const f16 : {false, true}) {
    for (int64_t const d : {96, 128, 256, 768, 960}) {
      if (!f16 && d > 256) { continue; }
      // Random rows straight on the device; a bound well under the typical distance lets a few
      // pairs in 10^4 through, about what a join's running bound does.
      std::vector<int64_t> rows(m);
      std::iota(rows.begin(), rows.end(), 0);
      auto const d_rows = to_device(rows);
      double typical;
      rmm::device_uvector<int8_t> x8(f16 ? 0 : n * d, stream()), p8(f16 ? 0 : m * d, stream());
      rmm::device_uvector<uint16_t> xh(f16 ? n * d : 0, stream()), ph(f16 ? m * d : 0, stream());
      std::vector<int32_t> sq8;
      std::vector<float> sqh;
      if (f16) {
        std::vector<uint16_t> h(n * d);
        std::uniform_real_distribution<float> unit(-1.f, 1.f);
        for (auto& e : h) {
          auto const v = __float2half(unit(gen));
          std::memcpy(&e, &v, sizeof(e));
        }
        REQUIRE(cudaMemcpy(xh.data(), h.data(), n * d * 2, cudaMemcpyHostToDevice) == cudaSuccess);
        REQUIRE(cudaMemcpy(ph.data(), h.data(), m * d * 2, cudaMemcpyHostToDevice) == cudaSuccess);
        sqh.assign(n, d / 3.f);
        typical = 2 * d / 3.0;
      } else {
        std::vector<int8_t> h(n * d);
        std::uniform_int_distribution<int> byte(-128, 127);
        for (auto& e : h) {
          e = static_cast<int8_t>(byte(gen));
        }
        REQUIRE(cudaMemcpy(x8.data(), h.data(), n * d, cudaMemcpyHostToDevice) == cudaSuccess);
        REQUIRE(cudaMemcpy(p8.data(), h.data(), m * d, cudaMemcpyHostToDevice) == cudaSuccess);
        sq8.assign(n, static_cast<int32_t>(d * 5461));
        typical = 2.0 * d * 5461;
      }
      auto const d_sq8 = to_device(sq8);
      auto const d_sqh = to_device(sqh);
      auto const bound = std::vector<float>(m, static_cast<float>(0.6 * typical));
      auto const d_bnd = to_device(bound);
      bound_candidates out(64 << 20, stream(), mr);
      auto run = [&] {
        REQUIRE(cudaMemsetAsync(out.count.data(), 0, sizeof(unsigned long long), stream().get()) ==
                cudaSuccess);
        if (f16) {
          sirius::vss::bound_filter_f16(xh.data(),
                                        d_sqh.data(),
                                        n,
                                        0,
                                        ph.data(),
                                        d_sqh.data(),
                                        d_rows.data(),
                                        m,
                                        d,
                                        d_bnd.data(),
                                        sirius::vss::float16_slack{},
                                        out,
                                        stream());
        } else {
          sirius::vss::bound_filter_int8(x8.data(),
                                         d_sq8.data(),
                                         n,
                                         0,
                                         nullptr,
                                         p8.data(),
                                         d_sq8.data(),
                                         d_rows.data(),
                                         m,
                                         d,
                                         d_bnd.data(),
                                         out,
                                         stream());
        }
      };
      run();
      cudaEvent_t a, b;
      cudaEventCreate(&a);
      cudaEventCreate(&b);
      int const reps = 5;
      cudaEventRecord(a, stream().get());
      for (int r = 0; r < reps; ++r) {
        run();
      }
      cudaEventRecord(b, stream().get());
      cudaEventSynchronize(b);
      float ms = 0;
      cudaEventElapsedTime(&ms, a, b);
      cudaEventDestroy(a);
      cudaEventDestroy(b);
      auto const s     = ms / 1e3 / reps;
      auto const rate  = 2.0 * m * n * d / s;
      auto const count = to_host(out.count, 1)[0];
      WARN((f16 ? "half" : "int8")
           << " d " << d << " m " << m << " n " << n << ": " << s * 1e3 << " ms, " << rate / 1e12
           << " Tops/s = " << 100 * rate / (f16 ? peak.f16 : peak.int8) << " % of peak, " << count
           << " pairs kept");
    }
  }
}

// Not run by default: the grouped launch at an approximate join's shape, many lists of a few
// thousand rows, each searched by the few hundred probe rows routed to it.
TEST_CASE("grouped bounded search throughput", "[.][vss_bench]")
{
  sirius::test::test_current_device_resource const current_device;
  sirius::vss::device_rates peak;
  REQUIRE(sirius::vss::measure_device_rates(peak));
  int64_t const lists = 2048, list_rows = 2000, routed = 800, probes = 100'000;
  auto const mr = cudf::get_current_device_resource_ref();
  std::mt19937 gen(6);
  std::vector<int64_t> rows(lists * routed);
  std::uniform_int_distribution<int64_t> pick(0, probes - 1);
  for (auto& r : rows) {
    r = pick(gen);
  }
  auto const d_rows = to_device(rows);
  for (bool const f16 : {false, true}) {
    for (int64_t const d : {96, 128, 768}) {
      if (!f16 && d > 256) { continue; }
      int64_t const n = lists * list_rows;
      rmm::device_uvector<int8_t> x8(f16 ? 0 : n * d, stream()), p8(f16 ? 0 : probes * d, stream());
      rmm::device_uvector<uint16_t> xh(f16 ? n * d : 0, stream()),
        ph(f16 ? probes * d : 0, stream());
      double typical;
      if (f16) {
        std::vector<uint16_t> h(n * d);
        std::uniform_real_distribution<float> unit(-1.f, 1.f);
        for (auto& e : h) {
          auto const v = __float2half(unit(gen));
          std::memcpy(&e, &v, sizeof(e));
        }
        REQUIRE(cudaMemcpy(xh.data(), h.data(), n * d * 2, cudaMemcpyHostToDevice) == cudaSuccess);
        REQUIRE(cudaMemcpy(ph.data(), h.data(), probes * d * 2, cudaMemcpyHostToDevice) ==
                cudaSuccess);
        typical = 2 * d / 3.0;
      } else {
        std::vector<int8_t> h(n * d);
        std::uniform_int_distribution<int> byte(-128, 127);
        for (auto& e : h) {
          e = static_cast<int8_t>(byte(gen));
        }
        REQUIRE(cudaMemcpy(x8.data(), h.data(), n * d, cudaMemcpyHostToDevice) == cudaSuccess);
        REQUIRE(cudaMemcpy(p8.data(), h.data(), probes * d, cudaMemcpyHostToDevice) == cudaSuccess);
        typical = 2.0 * d * 5461;
      }
      auto const d_sq8 =
        to_device(std::vector<int32_t>(f16 ? 0 : n, static_cast<int32_t>(d * 5461)));
      auto const d_sqh = to_device(std::vector<float>(f16 ? n : 0, d / 3.f));
      auto const d_bnd = to_device(std::vector<float>(probes, static_cast<float>(0.6 * typical)));
      std::vector<bound_slice> slices;
      for (int64_t l = 0; l < lists; ++l) {
        void const* xs  = f16 ? static_cast<void const*>(xh.data() + l * list_rows * d)
                              : static_cast<void const*>(x8.data() + l * list_rows * d);
        void const* xsq = f16 ? static_cast<void const*>(d_sqh.data() + l * list_rows)
                              : static_cast<void const*>(d_sq8.data() + l * list_rows);
        slices.push_back(bound_slice{
          xs, xsq, list_rows, l * list_rows, nullptr, d_rows.data() + l * routed, routed});
      }
      bound_candidates out(64 << 20, stream(), mr);
      auto run = [&] {
        REQUIRE(cudaMemsetAsync(out.count.data(), 0, sizeof(unsigned long long), stream().get()) ==
                cudaSuccess);
        sirius::vss::bound_filter_group(
          slices,
          f16,
          f16 ? static_cast<void const*>(ph.data()) : static_cast<void const*>(p8.data()),
          f16 ? static_cast<void const*>(d_sqh.data()) : static_cast<void const*>(d_sq8.data()),
          d,
          d_bnd.data(),
          out,
          stream(),
          mr);
      };
      run();
      cudaEvent_t a, b;
      cudaEventCreate(&a);
      cudaEventCreate(&b);
      int const reps = 5;
      cudaEventRecord(a, stream().get());
      for (int r = 0; r < reps; ++r) {
        run();
      }
      cudaEventRecord(b, stream().get());
      cudaEventSynchronize(b);
      float ms = 0;
      cudaEventElapsedTime(&ms, a, b);
      cudaEventDestroy(a);
      cudaEventDestroy(b);
      auto const s    = ms / 1e3 / reps;
      auto const rate = 2.0 * lists * list_rows * routed * d / s;
      WARN("grouped " << (f16 ? "half" : "int8") << " d " << d << ", " << lists << " lists of "
                      << list_rows << " rows x " << routed << " probe rows: " << s * 1e3 << " ms, "
                      << rate / 1e12 << " Tops/s = " << 100 * rate / (f16 ? peak.f16 : peak.int8)
                      << " % of peak");
    }
  }
}
