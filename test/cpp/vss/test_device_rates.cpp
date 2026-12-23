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

#include <catch.hpp>
#include <unistd.h>
#include <vss/access_path_cost.hpp>
#include <vss/device_rates.hpp>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>

using sirius::vss::access_path_cost;
using sirius::vss::device_rates;
using sirius::vss::device_scale;

TEST_CASE("measure_device_rates measures every resource of the current GPU", "[vss]")
{
  device_rates r;
  REQUIRE(sirius::vss::measure_device_rates(r));
  WARN("fp32 " << r.fp32 << " flop/s, f16 " << r.f16 << ", int8 " << r.int8 << " op/s, pcie "
               << r.pcie << " B/s, device " << r.hbm << " B/s");
  // Sanity bounds that any GPU this builds for clears and none exceeds by far.
  CHECK(r.fp32 > 1e12);
  CHECK(r.fp32 < 2e14);
  CHECK(r.f16 >= r.fp32 * 0.5);
  CHECK(r.int8 >= r.f16 * 0.5);
  CHECK(r.pcie > 1e9);
  CHECK(r.pcie < 1e12);
  CHECK(r.hbm > 5e10);
  CHECK(r.hbm < 2e13);
}

TEST_CASE("the access path cost model scales each rate by its own resource", "[vss]")
{
  access_path_cost const a5000{device_scale{}};
  CHECK(a5000.fp32_gemm == 8.5e12);
  CHECK(a5000.int8_gemm == 77e12);
  CHECK(a5000.pcie == 21e9);

  // Twice the tensor throughput, the same everything else: only the lists' compute side moves.
  access_path_cost const tensor2{device_scale{.f16 = 2, .int8 = 2}};
  CHECK(tensor2.int8_gemm == 2 * 77e12);
  CHECK(tensor2.f16_gemm == 2 * 41e12);
  CHECK(tensor2.fp32_gemm == 8.5e12);
  CHECK(tensor2.sweep0 == 0.125);

  sirius::vss::access_path_shape s;
  s.probe_rows           = 10000;
  s.corpus_rows          = 1e8;
  s.dim                  = 128;
  s.corpus_on_device     = false;
  s.list_bytes_per_value = 1;
  s.lists_on_device      = true;
  CHECK(tensor2.brute(s) == a5000.brute(s));
  CHECK(tensor2.lists(s) < a5000.lists(s));
}

TEST_CASE("the exact join's one list costs a read of the rows, not a clustering", "[vss]")
{
  access_path_cost const cost{device_scale{}};
  sirius::vss::access_path_shape s;
  s.probe_rows           = 1000;
  s.corpus_rows          = 1e7;
  s.dim                  = 96;
  s.corpus_on_device     = true;
  s.list_bytes_per_value = 1;
  s.lists_on_device      = true;
  s.n_clusters           = 1;

  // Deep10M pinned on the device, built as a statement builds it: 0.055 s measured (2026-10-21).
  CHECK(cost.codes(s) > 0.035);
  CHECK(cost.codes(s) < 0.075);
  // So 1,000 probe rows already repay it: build + search 0.05-0.1 s against brute force 0.32 s.
  CHECK(cost.codes(s) + cost.lists(s) < 0.5 * cost.brute(s));
  // A clustering of even 64 partitions costs far more to fit, assign and write.
  s.n_clusters = 64;
  CHECK(cost.build(s) > 10 * cost.codes(s));
  s.n_clusters = 1;

  // Cosine lists copy their unit rows to the host in FP32: 0.185 s measured.
  s.unit_rows            = true;
  s.list_bytes_per_value = 2;
  CHECK(cost.codes(s) > 0.15);
  CHECK(cost.codes(s) < 0.23);
  s.unit_rows            = false;
  s.list_bytes_per_value = 1;

  // SIFT100M pinned in host memory: two PCIe copies of the rows, 3.99 s measured.
  s.corpus_rows      = 1e8;
  s.dim              = 128;
  s.corpus_on_device = false;
  CHECK(cost.codes(s) > 3.4);
  CHECK(cost.codes(s) < 4.6);
  // Twice the PCIe bandwidth halves it; tensor throughput does not move it.
  access_path_cost const pcie2{device_scale{.pcie = 2}};
  access_path_cost const tensor2{device_scale{.f16 = 2, .int8 = 2}};
  CHECK(pcie2.codes(s) < 0.51 * cost.codes(s));
  CHECK(tensor2.codes(s) == cost.codes(s));
}

TEST_CASE("the exact join codes float rows as INT8 where that repays the rotation", "[vss]")
{
  using sirius::vss::choose_exact_codes;
  using sirius::vss::exact_codes_choice;
  access_path_cost const cost{device_scale{}};
  sirius::vss::access_path_shape s;
  s.corpus_rows      = 1e6;
  s.dim              = 1024;
  s.corpus_on_device = true;
  s.k                = 10;

  // MS MARCO 1M x 1,024, measured 2026-11-19 (build + first join, FLOAT16 / INT8): 1k probe rows
  // 0.07 / 0.13 s, 10k 0.324 / 0.296 s, 100k 2.84 / 2.16 s. A thousand probe rows do not repay
  // rotating a million rows; ten thousand do.
  s.probe_rows = 1e3;
  CHECK(choose_exact_codes(cost, s) == exact_codes_choice::float16);
  s.probe_rows = 1e4;
  CHECK(choose_exact_codes(cost, s) == exact_codes_choice::int8);
  s.probe_rows = 1e5;
  CHECK(choose_exact_codes(cost, s) == exact_codes_choice::int8);
  // A larger k passes more candidates, INT8's far more: k = 100 at 100k probe rows 3.26 / 4.02 s,
  // k = 1,000 at 10k 0.64 / 1.75 s.
  s.k = 100;
  CHECK(choose_exact_codes(cost, s) == exact_codes_choice::float16);
  s.k          = 1000;
  s.probe_rows = 1e4;
  CHECK(choose_exact_codes(cost, s) == exact_codes_choice::float16);
  s.k = 1;
  CHECK(choose_exact_codes(cost, s) == exact_codes_choice::int8);

  // DBpedia 900k x 3,072, 100k probe rows, k = 10: 8.86 / 5.94 s.
  s.corpus_rows = 9e5;
  s.dim         = 3072;
  s.probe_rows  = 1e5;
  s.k           = 10;
  CHECK(choose_exact_codes(cost, s) == exact_codes_choice::int8);

  // The break-even k grows with the build side: k = 100 pays against 10M rows.
  s.corpus_rows = 1e7;
  s.dim         = 1024;
  s.k           = 100;
  CHECK(choose_exact_codes(cost, s) == exact_codes_choice::int8);
}

TEST_CASE(
  "lists a statement builds for itself are planned at a byte a value only where they may be",
  "[vss]")
{
  using sirius::vss::kMaxByteRowsDim;
  using sirius::vss::planned_list_bytes_per_value;
  CHECK(planned_list_bytes_per_value(true, kMaxByteRowsDim) == 1);
  CHECK(planned_list_bytes_per_value(true, kMaxByteRowsDim + 16) == 2);
  CHECK(planned_list_bytes_per_value(false, 64) == 2);
}

TEST_CASE("lists a statement builds for itself get more clusters for a larger probe side", "[vss]")
{
  using sirius::vss::choose_cluster_count;
  using sirius::vss::scaled_probes;
  access_path_cost const cost{device_scale{}};
  sirius::vss::access_path_shape s;
  s.corpus_rows          = 1e8;
  s.dim                  = 128;
  s.list_bytes_per_value = 1;
  s.lists_on_device      = true;

  // A few thousand probe rows cannot repay a larger build: the fewest candidates, a quarter of
  // sqrt(rows) capped at 1,024. c = 0.5 visits ceil(0.5 * sqrt(256)) = 8 of them.
  s.probe_rows     = 1e4;
  auto const small = choose_cluster_count(cost, s, 0.5);
  CHECK(small.n_clusters == 256);
  CHECK(small.probes == 8);

  // A self-join can, and its probes follow the square root of the count.
  s.probe_rows    = 1e8;
  auto const self = choose_cluster_count(cost, s, 0.5);
  CHECK(self.n_clusters > 1024);
  CHECK(self.n_clusters <= 16 * 1024);
  CHECK(self.probes == scaled_probes(0.5, self.n_clusters));

  std::int64_t last = 0;
  for (double const m : {1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9}) {
    s.probe_rows = m;
    auto const c = choose_cluster_count(cost, s, 0.5).n_clusters;
    CHECK(c >= last);
    last = c;
  }

  // A c that visits every cluster of every count asks for the exact answer, which more clusters
  // only delay: the fewest candidates.
  s.probe_rows = 1e8;
  CHECK(choose_cluster_count(cost, s, 1e6).n_clusters == 256);
  CHECK(choose_cluster_count(cost, s, std::numeric_limits<double>::infinity()).n_clusters == 256);

  // No count leaves a cluster fewer than 256 rows.
  s.corpus_rows = 1e5;
  CHECK(choose_cluster_count(cost, s, 0.25).n_clusters == 316);

  // n_p = min(ceil(c * sqrt(N)), N), at least 1 for c > 0, on lists Sirius sized itself.
  CHECK(scaled_probes(0.5, 1024) == 16);
  CHECK(scaled_probes(0.5, 4096) == 32);
  CHECK(scaled_probes(0.5, 16384) == 64);
  CHECK(scaled_probes(5.0 / 32, 2048) == 8);
  CHECK(scaled_probes(0.07, 10000) == 7);  // 0.07 * 100 is 7.000000000000001 in doubles
  CHECK(scaled_probes(0.55, 10000) == 55);
  CHECK(scaled_probes(0.555, 10000) == 56);
  CHECK(scaled_probes(1e-9, 4096) == 1);
  CHECK(scaled_probes(32, 4096) == 2048);
  CHECK(scaled_probes(64, 4096) == 4096);
  CHECK(scaled_probes(1e9, 4096) == 4096);
  CHECK(scaled_probes(std::numeric_limits<double>::infinity(), 4096) == 4096);
  CHECK(scaled_probes(0.5, 512) == 12);
  CHECK(scaled_probes(0, 4096) == 0);
  CHECK(scaled_probes(-1, 4096) == 0);
  CHECK(scaled_probes(std::numeric_limits<double>::quiet_NaN(), 4096) == 0);

  // On lists the user sized, c counts clusters, rounded up.
  using sirius::vss::literal_probes;
  CHECK(literal_probes(2, 252) == 2);
  CHECK(literal_probes(2.5, 252) == 3);
  CHECK(literal_probes(0.1, 252) == 1);
  CHECK(literal_probes(1000, 252) == 252);
  CHECK(literal_probes(0, 252) == 0);

  // The two sides of the trade: the build grows with the count, the search falls.
  s.corpus_rows       = 1e8;
  s.probe_rows        = 1e7;
  s.n_clusters        = 1024;
  auto const build_1k = cost.build(s), search_1k = cost.probed(s, 16);
  s.n_clusters = 16384;
  CHECK(cost.build(s) > build_1k);
  CHECK(cost.probed(s, 64) < search_1k);
}

TEST_CASE("a cached device rate no GPU has is passed over", "[vss]")
{
  device_rates const good{
    .fp32 = 2.8e13, .f16 = 1.2e14, .int8 = 2.4e14, .pcie = 2.7e10, .hbm = 6.8e11};
  CHECK(sirius::vss::plausible_device_rates(good));
  auto bad = good;
  bad.fp32 = 0.0;
  CHECK_FALSE(sirius::vss::plausible_device_rates(bad));
  bad.fp32 = std::numeric_limits<double>::infinity();
  CHECK_FALSE(sirius::vss::plausible_device_rates(bad));
  auto fast = good;
  fast.hbm  = 50 * good.hbm;
  CHECK(sirius::vss::plausible_device_rates(fast));

  // A good line, then a zero rate for the same GPU: the good line stands.
  auto const path =
    std::filesystem::temp_directory_path() / ("sirius_device_rates_" + std::to_string(::getpid()));
  {
    std::ofstream out(path);
    out << "GPU-test 2.8e13 1.2e14 2.4e14 2.7e10 6.8e11 test\n";
    out << "GPU-test 0 1.2e14 2.4e14 2.7e10 6.8e11 test\n";
    out << "GPU-other 0 0 0 0 0 other\n";
  }
  ::setenv("SIRIUS_VSS_DEVICE_RATES_FILE", path.c_str(), 1);
  auto const read  = sirius::vss::cached_device_rates("GPU-test");
  auto const other = sirius::vss::cached_device_rates("GPU-other");
  ::unsetenv("SIRIUS_VSS_DEVICE_RATES_FILE");
  std::filesystem::remove(path);
  REQUIRE(read.has_value());
  CHECK(read->fp32 == 2.8e13);
  CHECK_FALSE(other.has_value());
}
