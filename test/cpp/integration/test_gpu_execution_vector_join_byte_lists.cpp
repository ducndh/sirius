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

/**
 * @file test_gpu_execution_vector_join_byte_lists.cpp
 * @brief Joins over a column whose values are all bytes, against exact integer distances computed
 *        on the host, around the vector width up to which byte rows can be ranked exactly.
 */

#include <catch.hpp>
#include <duckdb.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <utils/vector_join_test_utils.hpp>

#include <algorithm>
#include <cstdint>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace sirius::test::vector_join;

using ByteListsFixture = sirius::test::GpuExecutionFixture;

namespace {

/// The exact squared distance of two rows of integers.
std::int64_t squared(float const* a, float const* b, int dim)
{
  std::int64_t sum = 0;
  for (int c = 0; c < dim; ++c) {
    auto const t = static_cast<std::int64_t>(a[c]) - static_cast<std::int64_t>(b[c]);
    sum += t * t;
  }
  return sum;
}

/// @p n rows of width @p dim with values of 0 to 3 or 252 to 255: around each of 20 centres a row
/// differs from the centre by one in 1 to @p dim / 8 components, so that the squared distances
/// within a group are small integers one apart, while each row's squared norm about 128 is near
/// its largest, 2^14 * dim.
row_set close_byte_rows(int n, int dim, std::uint32_t seed, std::uint32_t row_seed, long id_base)
{
  std::mt19937 centre_gen(seed), gen(row_seed);
  std::uniform_int_distribution<int> coin(0, 1), low(1, 2);
  std::uniform_int_distribution<int> component(0, dim - 1), moves(1, dim / 8), pick(0, 19);
  auto const d = static_cast<std::size_t>(dim);
  std::vector<float> centres(20 * d);
  for (auto& v : centres) {
    v = static_cast<float>(low(centre_gen) + 252 * coin(centre_gen));
  }
  row_set out;
  out.dim = dim;
  for (int i = 0; i < n; ++i) {
    out.ids.push_back(id_base + i);
    auto const centre = centres.begin() + static_cast<std::ptrdiff_t>(d) * pick(gen);
    std::vector<float> row(centre, centre + static_cast<std::ptrdiff_t>(d));
    for (int m = moves(gen); m > 0; --m) {
      auto& v = row[static_cast<std::size_t>(component(gen))];
      v += coin(gen) == 0 ? 1.f : -1.f;
      v = v < 128.f ? std::clamp(v, 0.f, 3.f) : std::clamp(v, 252.f, 255.f);
    }
    out.values.insert(out.values.end(), row.begin(), row.end());
  }
  return out;
}

/// Probe rows of @p answer (left_id, right_id) whose neighbours' exact squared distances are not
/// the @p k smallest there are.
std::size_t rows_wrong(std::vector<std::vector<std::string>> const& answer,
                       row_set const& corpus,
                       row_set const& probe,
                       int k)
{
  auto const at_corpus = position_of(corpus);
  std::map<long, std::vector<std::size_t>> found;
  for (auto const& r : answer) {
    found[std::stol(r.at(0))].push_back(at_corpus.at(std::stol(r.at(1))));
  }
  std::size_t wrong = 0;
  for (std::size_t i = 0; i < probe.size(); ++i) {
    std::vector<std::int64_t> all;
    for (std::size_t j = 0; j < corpus.size(); ++j) {
      all.push_back(squared(probe.row(i), corpus.row(j), corpus.dim));
    }
    auto rows = found[probe.ids[i]];
    std::sort(rows.begin(), rows.end());
    bool const distinct = std::adjacent_find(rows.begin(), rows.end()) == rows.end();
    std::vector<std::int64_t> got;
    for (auto const j : rows) {
      got.push_back(all[j]);
    }
    std::sort(got.begin(), got.end());
    std::partial_sort(all.begin(), all.begin() + k, all.end());
    wrong += !distinct || got.size() != static_cast<std::size_t>(k) ||
                 !std::equal(got.begin(), got.end(), all.begin())
               ? 1
               : 0;
  }
  return wrong;
}

std::string pin(std::string const& table)
{
  return "SELECT * FROM pin_table(name => '" + table + "', tier => 'gpu', format => 'duckdb');";
}

}  // namespace

TEST_CASE_METHOD(
  ByteListsFixture,
  "a top-k join over a column of bytes ranks by the exact integer distance",
  "[integration][gpu_execution][array][vss][kmeans][approx][vector_join][byte_lists]")
{
  // Byte lists rank by |x|^2 - 2 q.x in FP32, exact while the terms stay under 2^24: to 256
  // components. Wider byte columns, and widths past it that are no multiple of 16, must rank as
  // exactly by another path. At 1,000, no multiple of 16, a row's |x|^2 is itself past 2^24.
  int const dim = GENERATE(256, 260, 272, 1000, 1536, 3072);
  INFO("width " << dim);
  constexpr int k = 10;
  sirius::test::scratch_dir scratch{"byte_lists"};
  auto const p      = "byl" + std::to_string(dim);
  auto const corpus = close_byte_rows(3000, dim, 11, 12, 0);
  auto const probe  = close_byte_rows(200, dim, 11, 13, 100000);
  write_rows_table(*con, scratch, p + "_corpus", corpus);
  write_rows_table(*con, scratch, p + "_probe", probe);
  run_ok(pin(p + "_corpus"));
  run_ok(pin(p + "_probe"));
  auto const join = [&](std::string const& options) {
    return "SELECT left_id, right_id, distance FROM sirius_knn_join('" + p + "_probe','vec','" + p +
           "_corpus','vec', metric => 'l2', k => " + std::to_string(k) +
           ", left_output_columns => ['id'], right_output_columns => ['id'], " + options + ");";
  };
  SECTION("lists of storage 'auto', every cluster probed")
  {
    fit_clustering(*con, scratch, p, spaced_rows(corpus, 4));
    auto const built = ok_rows(
      *con,
      "SELECT encoding FROM sirius_kmeans_build_lists('" + p + "_corpus','vec','" + p + "_c');");
    CHECK((built.at(0).at(0) == "uint8") == (dim <= 256));
    for (int const probes : {4, 1}) {
      if (probes == 1) { fit_clustering(*con, scratch, p + "_one", spaced_rows(corpus, 1)); }
      auto const name = probes == 1 ? p + "_one" : p;
      if (probes == 1) {
        run_ok("SELECT * FROM sirius_kmeans_build_lists('" + p + "_corpus','vec','" + name +
               "_c');");
      }
      INFO(probes << " clusters");
      auto const answer = ok_rows(*con,
                                  join("search_mode => 'approx', clustering => '" + name +
                                       "_c', n_probes => " + std::to_string(probes)));
      CHECK(rows_wrong(answer, corpus, probe, k) == 0);
    }
  }
  SECTION("lists the exact join builds for itself")
  {
    scoped_env path;
    path.set("SIRIUS_VSS_ACCESS_PATH", "lists");
    CHECK(rows_wrong(ok_rows(*con, join("search_mode => 'exact'")), corpus, probe, k) == 0);
  }
  SECTION("lists asked for as 'uint8'")
  {
    fit_clustering(*con, scratch, p, spaced_rows(corpus, 4));
    auto const build = "SELECT encoding FROM sirius_kmeans_build_lists('" + p + "_corpus','vec','" +
                       p + "_c', storage => 'uint8');";
    if (dim <= 256) {
      CHECK(ok_rows(*con, build).at(0).at(0) == "uint8");
    } else {
      expect_error(
        *con,
        build,
        "storage => 'uint8' needs a vector width of at most 256, not " + std::to_string(dim));
    }
  }
}
