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

/**
 * @file test_gpu_execution_vector_join_interface.cpp
 * @brief sirius_vector_join and the vector_join_search_mode setting: the same joins as
 *        sirius_knn_join and vector_join_probes under the names algorithm, partition_function,
 *        n_partitions, n_probes and index, and the combinations they refuse.
 */

#include <catch.hpp>
#include <duckdb.hpp>
#include <utils/gpu_execution_fixture.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

class VectorJoinInterfaceFixture : public sirius::test::GpuExecutionFixture {
 public:
  /// A 4,000-row corpus and 30 probe rows of byte values in 16 dimensions, both pinned, and an
  /// 8-dimensional corpus the partitioned join cannot partition.
  void make_tables()
  {
    auto const bytes = [](const std::string& seed, int dim) {
      return "list_transform(range(" + std::to_string(dim) + "), lambda d: (hash(i * 100 + d + " +
             seed + ") % 256)::FLOAT)::FLOAT[" + std::to_string(dim) + "]";
    };
    run_ok("CREATE TABLE vi_corpus AS SELECT i::INTEGER AS id, " + bytes("0", 16) +
           " AS vec FROM range(4000) t(i);");
    run_ok("CREATE TABLE vi_probe AS SELECT i::INTEGER AS id, " + bytes("9999", 16) +
           " AS vec FROM range(30) t(i);");
    run_ok("CREATE TABLE vi_narrow AS SELECT i::INTEGER AS id, " + bytes("0", 8) +
           " AS vec FROM range(2000) t(i);");
    run_ok("CREATE TABLE vi_narrow_probe AS SELECT i::INTEGER AS id, " + bytes("9999", 8) +
           " AS vec FROM range(10) t(i);");
    run_ok("CHECKPOINT;");
    for (auto const* t : {"vi_corpus", "vi_probe", "vi_narrow", "vi_narrow_probe"}) {
      run_ok(std::string("SELECT * FROM pin_table(name => '") + t +
             "', tier => 'gpu', format => 'duckdb');");
    }
  }

  std::vector<std::vector<std::string>> rows(const std::string& sql)
  {
    auto r = con->Query(sql);
    REQUIRE(r);
    UNSCOPED_INFO("query: " << sql);
    if (r->HasError()) { UNSCOPED_INFO("query error: " << r->GetError()); }
    REQUIRE_FALSE(r->HasError());
    return collect_rows(*r, /*sort=*/true);
  }

  void require_error(const std::string& sql, const std::string& needle)
  {
    auto r = con->Query(sql);
    REQUIRE(r);
    UNSCOPED_INFO("query: " << sql);
    REQUIRE(r->HasError());
    UNSCOPED_INFO("error: " << r->GetError());
    REQUIRE(r->GetError().find(needle) != std::string::npos);
  }

  /// SELECT over @p function on the fixture's tables with @p options.
  static std::string join(const std::string& function,
                          const std::string& options,
                          const std::string& probe  = "vi_probe",
                          const std::string& corpus = "vi_corpus")
  {
    return "SELECT left_id, right_id, distance FROM " + function + "('" + probe + "', 'vec', '" +
           corpus + "', 'vec', left_output_columns => ['id'], right_output_columns => ['id'], " +
           options + ")";
  }

  /// Twice the largest distance of a global top-20: a threshold that keeps a few dozen pairs.
  static std::string eps_of(const std::vector<std::vector<std::string>>& global)
  {
    double largest = 0.0;
    for (auto const& row : global) {
      largest = std::max(largest, std::stod(row.back()));
    }
    return "eps => " + std::to_string(largest * 2.0);
  }

  std::int64_t auto_partitions()
  {
    auto r = con->Query(
      "SELECT count(DISTINCT cluster_id) FROM "
      "sirius_kmeans_centroids('__sirius_auto_vi_corpus_vec')");
    REQUIRE_FALSE(r->HasError());
    return r->Collection().GetValue(0, 0).GetValue<std::int64_t>();
  }
};

/// Equal rows, numbers within 1e-4 relative: plain SQL and the table function name the same
/// pairs, and may print their distances to different last places.
bool rows_match(const std::vector<std::vector<std::string>>& a,
                const std::vector<std::vector<std::string>>& b)
{
  if (a.size() != b.size()) { return false; }
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (a[i].size() != b[i].size()) { return false; }
    for (std::size_t j = 0; j < a[i].size(); ++j) {
      if (a[i][j] == b[i][j]) { continue; }
      char* ea       = nullptr;
      char* eb       = nullptr;
      double const x = std::strtod(a[i][j].c_str(), &ea);
      double const y = std::strtod(b[i][j].c_str(), &eb);
      if (*ea != '\0' || *eb != '\0') { return false; }
      if (std::fabs(x - y) > 1e-4 * std::max(1.0, std::fabs(y))) { return false; }
    }
  }
  return true;
}

struct reset_settings {
  duckdb::Connection& con;
  ~reset_settings()
  {
    con.Query("RESET vector_join_probes;");
    con.Query("RESET vector_join_clusters;");
    con.Query("RESET vector_join_search_mode;");
  }
};

}  // namespace

TEST_CASE_METHOD(VectorJoinInterfaceFixture,
                 "sirius_vector_join exact joins return what sirius_knn_join returns",
                 "[integration][gpu_execution][array][vss][vector_join]")
{
  make_tables();
  // Per-row top-k, by default and under each spelling of the exact join.
  auto const per_row = rows(join("sirius_knn_join", "k => 5"));
  REQUIRE(per_row.size() == 30 * 5);
  for (auto const* options : {"k => 5",
                              "k => 5, join_mode => 'per-row', search_mode => 'exact'",
                              "k => 5, algorithm => 'nested_loop'",
                              "k => 5, algorithm => 'nested_loop', search_mode => 'exact'"}) {
    REQUIRE(rows(join("sirius_vector_join", options)) == per_row);
  }
  // Global top-k.
  auto const global = rows(join("sirius_knn_join", "k => 20, join_mode => 'global'"));
  REQUIRE(global.size() == 20);
  REQUIRE(rows(join("sirius_vector_join",
                    "k => 20, join_mode => 'global', algorithm => 'nested_loop'")) == global);
  // Threshold.
  auto const eps_option = eps_of(global) + ", join_mode => 'threshold'";
  auto const threshold  = rows(join("sirius_knn_join", eps_option));
  REQUIRE(threshold.size() >= 20);
  REQUIRE(rows(join("sirius_vector_join", eps_option)) == threshold);
  REQUIRE(rows(join("sirius_vector_join", eps_option + ", algorithm => 'nested_loop'")) ==
          threshold);
  // The relational form.
  REQUIRE(rows("SELECT left_id, right_id, distance FROM sirius_vector_join_rel((SELECT id, "
               "vec FROM vi_probe), 'vec', 'vi_corpus', 'vec', left_output_columns => ['id'], "
               "right_output_columns => ['id'], k => 5)") == per_row);
}

TEST_CASE_METHOD(
  VectorJoinInterfaceFixture,
  "sirius_vector_join partitioned join is the approximate join of vector_join_probes",
  "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  make_tables();
  reset_settings reset{*con};
  auto const exact = rows(join("sirius_knn_join", "k => 5"));
  auto const sql =
    "SELECT p.id, n.id, n.d FROM vi_probe p, LATERAL (SELECT c.id, "
    "array_distance(p.vec, c.vec) AS d FROM vi_corpus c ORDER BY d LIMIT 5) n";

  // Plain SQL under vector_join_search_mode = 'approx' partitions the corpus inside the statement
  // and keeps the partitions; alpha = 0.25 searches ceil(0.25 * sqrt(C)) of them.
  run_ok("SET vector_join_search_mode = 'approx';");
  run_ok("SET vector_join_probes = 0.25;");
  auto const native       = rows(sql);
  auto const n_partitions = auto_partitions();
  REQUIRE(n_partitions > 1);
  auto const n_probes = std::min<std::int64_t>(
    static_cast<std::int64_t>(std::ceil(0.25 * std::sqrt(n_partitions))), n_partitions);
  REQUIRE(n_probes < n_partitions);
  // The same partitions searched through a named clustering give the same answer, so the plain
  // SQL join above was the partitioned one.
  auto const named = rows(join("sirius_knn_join",
                               "k => 5, search_mode => 'approx', clustering => "
                               "'__sirius_auto_vi_corpus_vec', n_probes => " +
                                 std::to_string(n_probes)));
  REQUIRE(native.size() == 30 * 5);
  REQUIRE(rows_match(native, named));
  run_ok("RESET vector_join_probes;");
  run_ok("RESET vector_join_search_mode;");

  // Each spelling of the partitioned join, with no session setting.
  for (auto const* options : {"k => 5, search_mode => 'approx', n_probes => 0.25",
                              "k => 5, algorithm => 'partitioned', n_probes => 0.25",
                              "k => 5, algorithm => 'partitioned', partition_function => 'kmeans', "
                              "search_mode => 'approx', n_probes => 0.25",
                              "k => 5, n_probes => 0.25"}) {
    REQUIRE(rows(join("sirius_vector_join", options)) == named);
  }
  // A named clustering through the new name.
  REQUIRE(rows(join("sirius_vector_join",
                    "k => 5, algorithm => 'partitioned', clustering => "
                    "'__sirius_auto_vi_corpus_vec', n_probes => " +
                      std::to_string(n_probes))) == named);
  // Every partition searched is the exact answer.
  REQUIRE(rows(join("sirius_vector_join",
                    "k => 5, algorithm => 'partitioned', clustering => "
                    "'__sirius_auto_vi_corpus_vec', n_probes => " +
                      std::to_string(n_partitions))) == exact);
  // Threshold under the partitioned join: a subset of the exact threshold join's pairs.
  auto const global   = rows(join("sirius_knn_join", "k => 20, join_mode => 'global'"));
  auto const eps      = eps_of(global);
  auto const exact_th = rows(join("sirius_knn_join", eps));
  auto const approx_th =
    rows(join("sirius_vector_join", eps + ", algorithm => 'partitioned', n_probes => 0.25"));
  REQUIRE(approx_th.size() <= exact_th.size());
  // Last: under vector_join_clusters the build may replace the partitions used above.
  // The table function's own n_partitions and n_probes take the place of the session's
  // vector_join_clusters and vector_join_probes: n_probes then counts partitions.
  run_ok("SET vector_join_clusters = 8;");
  run_ok("SET vector_join_probes = 2;");
  auto const native_fixed = rows(sql);
  run_ok("RESET vector_join_clusters;");
  run_ok("RESET vector_join_probes;");
  REQUIRE(rows(join("sirius_vector_join",
                    "k => 5, algorithm => 'partitioned', n_partitions => 8, n_probes => 2")) ==
          rows(join("sirius_knn_join",
                    "k => 5, search_mode => 'approx', clustering => "
                    "'__sirius_auto_vi_corpus_vec', n_probes => 2")));
  REQUIRE(rows_match(native_fixed,
                     rows(join("sirius_knn_join",
                               "k => 5, search_mode => 'approx', clustering => "
                               "'__sirius_auto_vi_corpus_vec', n_probes => 2"))));
}

TEST_CASE_METHOD(VectorJoinInterfaceFixture,
                 "vector_join_search_mode = 'approx' uses vector_join_probes, or 1 without it",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  make_tables();
  reset_settings reset{*con};
  auto const sql =
    "SELECT p.id, n.id, n.d FROM vi_probe p, LATERAL (SELECT c.id, "
    "array_distance(p.vec, c.vec) AS d FROM vi_corpus c ORDER BY d LIMIT 5) n";
  run_ok("SET vector_join_probes = 1;");
  auto const probes_one = rows(sql);
  run_ok("RESET vector_join_probes;");
  run_ok("SET vector_join_search_mode = 'approx';");
  REQUIRE(rows(sql) == probes_one);
  // A table function without search_mode follows the session, as under vector_join_probes.
  auto const followed     = rows(join("sirius_knn_join", "k => 5"));
  auto const n_partitions = auto_partitions();
  auto const n_probes     = std::min<std::int64_t>(
    static_cast<std::int64_t>(std::ceil(std::sqrt(n_partitions))), n_partitions);
  REQUIRE(n_probes < n_partitions);
  REQUIRE(followed == rows(join("sirius_knn_join",
                                "k => 5, search_mode => 'approx', clustering => "
                                "'__sirius_auto_vi_corpus_vec', n_probes => " +
                                  std::to_string(n_probes))));
  // An explicit exact join is exact whatever the session says.
  run_ok("RESET vector_join_search_mode;");
  auto const exact = rows(join("sirius_knn_join", "k => 5"));
  run_ok("SET vector_join_search_mode = 'approx';");
  REQUIRE(rows(join("sirius_vector_join", "k => 5, algorithm => 'nested_loop'")) == exact);
  REQUIRE(rows(join("sirius_knn_join", "k => 5, search_mode => 'exact'")) == exact);

  run_ok("SET vector_join_search_mode = 'EXACT';");
  require_error("SET vector_join_search_mode = 'fast';", "must be 'exact' or 'approx'");
  run_ok("SET vector_join_probes = 2;");
  require_error("SET vector_join_search_mode = 'exact';", "contradicts vector_join_probes");
  run_ok("SET vector_join_search_mode = 'approx';");
}

TEST_CASE_METHOD(VectorJoinInterfaceFixture,
                 "sirius_vector_join refuses contradictory and unsupported options",
                 "[integration][gpu_execution][array][vss][vector_join]")
{
  make_tables();
  auto const vj = [](const std::string& options) {
    return join("sirius_vector_join", "k => 5, " + options);
  };
  require_error(vj("search_mode => 'exact', algorithm => 'partitioned'"), "contradicts");
  require_error(vj("search_mode => 'approx', algorithm => 'nested_loop'"), "contradicts");
  require_error(vj("search_mode => 'exact', algorithm => 'index'"), "contradicts");
  require_error(vj("search_mode => 'index', algorithm => 'partitioned'"), "contradicts");
  require_error(vj("search_mode => 'exact', n_partitions => 8"), "contradicts");
  require_error(vj("search_mode => 'exact', n_probes => 2"), "contradicts");
  require_error(vj("algorithm => 'nested_loop', n_probes => 2"), "n_probes applies to");
  require_error(vj("algorithm => 'nested_loop', n_partitions => 8"), "n_partitions and");
  require_error(vj("algorithm => 'index', partition_function => 'kmeans'"), "n_partitions and");
  require_error(vj("algorithm => 'nested_loop', index => 'cagra'"), "index applies to");
  require_error(vj("algorithm => 'hash'"), "algorithm must be");
  require_error(vj("partition_function => 'hash'"), "partition_function must be 'kmeans'");
  require_error(vj("index => 'hnsw'"), "index must be 'cagra'");
  require_error(vj("algorithm => 'partitioned', n_probes => 0"), "n_probes must be > 0");
  require_error(vj("algorithm => 'partitioned', n_partitions => 0"), "n_partitions must be >= 1");
  require_error(vj("algorithm => 'partitioned', n_partitions => 8, n_probes => 1.5"),
                "whole number");
  // A corpus the partitioned join cannot partition is refused, not searched exhaustively.
  require_error(
    join(
      "sirius_vector_join", "k => 5, algorithm => 'partitioned'", "vi_narrow_probe", "vi_narrow"),
    "could not partition");
}

TEST_CASE_METHOD(VectorJoinInterfaceFixture,
                 "sirius_vector_join algorithm => 'index' is sirius_knn_join's index join",
                 "[integration][gpu_execution][array][vss][vector_join][cagra]")
{
  make_tables();
  auto const index_join = rows(join("sirius_knn_join", "k => 5, search_mode => 'index'"));
  REQUIRE(index_join.size() == 30 * 5);
  for (auto const* options : {"k => 5, algorithm => 'index'",
                              "k => 5, index => 'cagra'",
                              "k => 5, algorithm => 'index', index => 'cagra', "
                              "search_mode => 'approx'"}) {
    REQUIRE(rows(join("sirius_vector_join", options)) == index_join);
  }
}
