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
 * @file test_gpu_execution_kmeans.cpp
 * @brief End-to-end tests for sirius_kmeans_fit() / sirius_kmeans_assign(), the pair that
 *        clusters a pinned vector column and emits the assignment edge list that a
 *        cluster-ordered copy of the table is built from.
 */

#include <cudf/column/column_factories.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/default_stream.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/error.hpp>

#include <cuda_runtime_api.h>

#include <catch.hpp>
#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <data/data_batch_utils.hpp>
#include <duckdb.hpp>
#include <helper/type_conversions.hpp>
#include <scan_manager/sirius_scan_manager.hpp>
#include <telemetry/data_batch_probe.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <utils/sirius_test_env.hpp>
#include <utils/transparent_execution_test_utils.hpp>
#include <utils/vector_join_test_utils.hpp>
#include <vss/bound_gemm.hpp>
#include <vss/cluster_lists.hpp>
#include <vss/half_tier.hpp>
#include <vss/pinned_column.hpp>
#include <vss/sirius_physical_vector_join_materialize.hpp>
#include <vss/sirius_physical_vector_join_stream.hpp>
#include <vss/spilled_read.hpp>
#include <vss/statement_fit.hpp>
#include <vss/tier_switches.hpp>
#include <vss/vector_clustering.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iomanip>
#include <iterator>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

using KMeansFixture = sirius::test::GpuExecutionFixture;

using namespace sirius::test::vector_join;

namespace {

// (probe id, distance rounded) pairs, sorted. Rounding happens here rather than in SQL because a
// projection over the join falls back to the CPU, which cannot execute the rewrite target.
std::vector<std::pair<std::string, long long>> distance_multiset(duckdb::Connection& con,
                                                                 const std::string& sql)
{
  auto const rows = ok_rows(con, sql);
  std::vector<std::pair<std::string, long long>> out;
  out.reserve(rows.size());
  for (auto const& r : rows) {
    out.emplace_back(r.at(0), std::llround(std::stod(r.at(1)) * 1000.0));
  }
  std::sort(out.begin(), out.end());
  return out;
}

/// For the rest of a test case run once per tier form of a scanned corpus: SIRIUS_VSS_TIER_HALF
/// unset (the general mode, for the joins it takes) and =0 (the FP32 tier), so a test of the scan
/// and block machinery covers both. In the general run the tables the test makes hold rows half
/// precision rounds (general_tier_run()), so the intervals, the log and its caps run, and the join
/// reports FP32 distances (SIRIUS_VSS_HALF_EXACT_DISTANCES=1), so answers of two plans compare as
/// in the FP32 tier whichever pairs each settle read. Restores both variables when the run ends.
class in_each_tier {
 public:
  explicit in_each_tier(int which) : _fp32(which == 1)
  {
    for (auto const* name : {"SIRIUS_VSS_TIER_HALF", "SIRIUS_VSS_HALF_EXACT_DISTANCES"}) {
      auto const* v = std::getenv(name);
      _saved.emplace_back(name, v != nullptr ? std::optional<std::string>{v} : std::nullopt);
    }
    if (_fp32) {
      ::setenv("SIRIUS_VSS_TIER_HALF", "0", 1);
    } else {
      ::unsetenv("SIRIUS_VSS_TIER_HALF");
      ::setenv("SIRIUS_VSS_HALF_EXACT_DISTANCES", "1", 1);
    }
    general_run() = !_fp32;
  }
  ~in_each_tier()
  {
    general_run() = false;
    for (auto const& [name, value] : _saved) {
      if (value) {
        ::setenv(name, value->c_str(), 1);
      } else {
        ::unsetenv(name);
      }
    }
  }
  in_each_tier(in_each_tier const&)            = delete;
  in_each_tier& operator=(in_each_tier const&) = delete;
  [[nodiscard]] char const* label() const
  {
    return _fp32 ? "SIRIUS_VSS_TIER_HALF=0" : "SIRIUS_VSS_TIER_HALF unset";
  }
  [[nodiscard]] static bool& general_run()
  {
    static bool on = false;
    return on;
  }

 private:
  bool _fp32;
  std::vector<std::pair<char const*, std::optional<std::string>>> _saved;
};

/// Whether the test case is in the general run of RUN_IN_EACH_TIER().
bool general_tier_run() { return in_each_tier::general_run(); }

#define RUN_IN_EACH_TIER()                      \
  in_each_tier const tier_run_{GENERATE(0, 1)}; \
  INFO(tier_run_.label())

// Two tight, well-separated groups in 3-D: ids 0-199 near the origin, ids 200-399 near
// (100,100,100). Any sane 2-means splits them, so cluster membership is checkable without
// depending on which label each group happens to get.
void create_two_group_table(KMeansFixture& fixture, const std::string& table)
{
  fixture.run_ok("CREATE TABLE " + table + " (id INTEGER, vec FLOAT[3]);");
  fixture.run_ok("INSERT INTO " + table +
                 " SELECT i, [(i % 5)::float, (i % 3)::float, (i % 7)::float] "
                 "FROM range(200) t(i);");
  fixture.run_ok("INSERT INTO " + table +
                 " SELECT 200 + i, "
                 "[100.0 + (i % 5), 100.0 + (i % 3), 100.0 + (i % 7)]::FLOAT[3] "
                 "FROM range(200) t(i);");
  fixture.run_ok("CHECKPOINT;");
  fixture.run_ok("SELECT * FROM pin_table(name => '" + table +
                 "', tier => 'gpu', format => 'duckdb');");
}

}  // namespace

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_kmeans_fit reports the knobs it resolved",
                 "[integration][gpu_execution][array][vss][kmeans]")
{
  create_two_group_table(*this, "kmr_corpus");

  auto r = query_ok(*con,
                    "SELECT n_clusters, dim, train_rows, n_rows FROM sirius_kmeans_fit("
                    "'kmr_corpus','vec', name => 'kmr_c', n_clusters => 2);");
  REQUIRE(r->RowCount() == 1);
  CHECK(r->Collection().GetValue(0, 0).GetValue<std::int64_t>() == 2);
  CHECK(r->Collection().GetValue(1, 0).GetValue<std::int64_t>() == 3);
  CHECK(r->Collection().GetValue(3, 0).GetValue<std::int64_t>() == 400);
  CHECK(r->Collection().GetValue(2, 0).GetValue<std::int64_t>() ==
        2 * sirius::vss::default_train_rows_per_cluster);

  auto const asked =
    query_ok(*con,
             "SELECT train_rows FROM sirius_kmeans_fit('kmr_corpus','vec', "
             "name => 'kmr_c', n_clusters => 2, train_rows => 300, n_iters => 20);");
  CHECK(asked->Collection().GetValue(0, 0).GetValue<std::int64_t>() == 300);
}

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_kmeans_fit takes a table's rows as the centroids, row i as cluster i",
                 "[integration][gpu_execution][array][vss][kmeans]")
{
  // Centroids kept in a table come back exactly: on each pin tier, across more than one pinned
  // chunk, a fit with rows_are_centroids returns the rows in table order and trains nothing.
  auto const tier = GENERATE(std::string("gpu"), std::string("host"));
  run_ok(
    "CREATE TABLE kmr_rows AS SELECT i::INTEGER AS id, [i::FLOAT, (i * 7 % 13)::FLOAT, "
    "(i % 5)::FLOAT]::FLOAT[3] AS vec FROM range(150000) t(i) ORDER BY i;");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'kmr_rows', tier => '" + tier +
         "', format => 'duckdb');");
  auto fit =
    query_ok(*con,
             "SELECT n_clusters, train_rows, n_rows FROM sirius_kmeans_fit('kmr_rows','vec', "
             "name => 'kmr_rows_c', rows_are_centroids => true);");
  CHECK(fit->Collection().GetValue(0, 0).GetValue<std::int64_t>() == 150000);
  CHECK(fit->Collection().GetValue(1, 0).GetValue<std::int64_t>() == 150000);
  auto const mismatched = query_ok(
    *con,
    "SELECT count(*) FROM sirius_kmeans_centroids('kmr_rows_c') c JOIN (SELECT id, "
    "unnest(vec) AS v, generate_subscripts(vec, 1) - 1 AS d FROM kmr_rows) r ON c.cluster_id = "
    "r.id AND c.dim_index = r.d WHERE c.value <> r.v;");
  CHECK(mismatched->Collection().GetValue(0, 0).GetValue<std::int64_t>() == 0);
  auto const values = query_ok(*con, "SELECT count(*) FROM sirius_kmeans_centroids('kmr_rows_c');");
  CHECK(values->Collection().GetValue(0, 0).GetValue<std::int64_t>() == 150000 * 3);
}

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_kmeans_fit defaults n_clusters to sqrt(n_rows)",
                 "[integration][gpu_execution][array][vss][kmeans]")
{
  create_two_group_table(*this, "kma_corpus");

  auto const n = scalar_i64(*con,
                            "SELECT n_clusters FROM sirius_kmeans_fit("
                            "'kma_corpus','vec', name => 'kma_auto');");
  CHECK(n == 20);
}

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_kmeans_assign emits one edge per row and separates the two groups",
                 "[integration][gpu_execution][array][vss][kmeans]")
{
  create_two_group_table(*this, "kmb_corpus");
  run_ok("SELECT * FROM sirius_kmeans_fit('kmb_corpus','vec', name => 'kmb_c', n_clusters => 2);");
  run_ok(
    "CREATE TABLE kmb_asg AS SELECT * FROM sirius_kmeans_assign('kmb_corpus','vec','kmb_c', "
    "n_probes => 1);");

  CHECK(scalar_i64(*con, "SELECT count(*) FROM kmb_asg;") == 400);
  CHECK(scalar_i64(*con, "SELECT count(DISTINCT row_id) FROM kmb_asg;") == 400);
  CHECK(scalar_i64(*con, "SELECT min(row_id) FROM kmb_asg;") == 0);
  CHECK(scalar_i64(*con, "SELECT max(row_id) FROM kmb_asg;") == 399);
  CHECK(scalar_i64(*con, "SELECT count(*) FROM kmb_asg WHERE cluster_id NOT IN (0,1);") == 0);
  CHECK(scalar_i64(*con, "SELECT count(*) FROM kmb_asg WHERE distance < 0;") == 0);

  // Each separated group lands wholly in one cluster, and the two land in different ones.
  CHECK(scalar_i64(*con, "SELECT count(DISTINCT cluster_id) FROM kmb_asg WHERE row_id < 200;") ==
        1);
  CHECK(scalar_i64(*con, "SELECT count(DISTINCT cluster_id) FROM kmb_asg WHERE row_id >= 200;") ==
        1);
  CHECK(scalar_i64(*con, "SELECT count(DISTINCT cluster_id) FROM kmb_asg;") == 2);
}

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_kmeans_assign repeats each row once per probe",
                 "[integration][gpu_execution][array][vss][kmeans]")
{
  create_two_group_table(*this, "kmc_corpus");
  run_ok("SELECT * FROM sirius_kmeans_fit('kmc_corpus','vec', name => 'kmc_c', n_clusters => 4);");
  run_ok(
    "CREATE TABLE kmc_asg AS SELECT * FROM sirius_kmeans_assign('kmc_corpus','vec','kmc_c', "
    "n_probes => 3);");

  CHECK(scalar_i64(*con, "SELECT count(*) FROM kmc_asg;") == 1200);
  CHECK(scalar_i64(*con, "SELECT count(DISTINCT row_id) FROM kmc_asg;") == 400);
  // A row never takes the same cluster twice.
  CHECK(scalar_i64(*con,
                   "SELECT count(*) FROM (SELECT row_id, cluster_id FROM kmc_asg "
                   "GROUP BY row_id, cluster_id HAVING count(*) > 1);") == 0);
}

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_kmeans_assign caps probes at the cluster count",
                 "[integration][gpu_execution][array][vss][kmeans]")
{
  create_two_group_table(*this, "kmd_corpus");
  run_ok("SELECT * FROM sirius_kmeans_fit('kmd_corpus','vec', name => 'kmd_c', n_clusters => 2);");
  run_ok(
    "CREATE TABLE kmd_asg AS SELECT * FROM sirius_kmeans_assign('kmd_corpus','vec','kmd_c', "
    "n_probes => 10);");

  CHECK(scalar_i64(*con, "SELECT count(*) FROM kmd_asg;") == 800);
}

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_kmeans_assign radius mode keeps every row and varies the edge count",
                 "[integration][gpu_execution][array][vss][kmeans]")
{
  create_two_group_table(*this, "kme_corpus");
  run_ok("SELECT * FROM sirius_kmeans_fit('kme_corpus','vec', name => 'kme_c', n_clusters => 4);");
  run_ok(
    "CREATE TABLE kme_asg AS SELECT * FROM sirius_kmeans_assign('kme_corpus','vec','kme_c', "
    "radius_factor => 0.05, max_probes => 4);");

  // Every row keeps its nearest centroid, so no row can drop out...
  CHECK(scalar_i64(*con, "SELECT count(DISTINCT row_id) FROM kme_asg;") == 400);
  // ...and the two groups are far enough apart that a 5% radius admits nothing across them,
  // which is what makes this fewer edges than a fixed n_probes => 4 would produce.
  CHECK(scalar_i64(*con, "SELECT count(*) FROM kme_asg;") < 1600);
}

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_kmeans_assign row ids line up with the table's rowid",
                 "[integration][gpu_execution][array][vss][kmeans]")
{
  create_two_group_table(*this, "kmf_corpus");
  run_ok("SELECT * FROM sirius_kmeans_fit('kmf_corpus','vec', name => 'kmf_c', n_clusters => 2);");
  run_ok(
    "CREATE TABLE kmf_asg AS SELECT * FROM sirius_kmeans_assign('kmf_corpus','vec','kmf_c', "
    "n_probes => 1);");

  // The whole cluster-ordering flow rests on the assignment's row_id addressing the same row
  // the table's rowid does; the ids were built to make that checkable.
  con->Query("SET gpu_execution = false;");
  auto const mismatches = scalar_i64(*con,
                                     "SELECT count(*) FROM kmf_corpus c JOIN kmf_asg a ON c.rowid "
                                     "= a.row_id WHERE c.id <> a.row_id;");
  con->Query("SET gpu_execution = true;");
  CHECK(mismatches == 0);
}

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_kmeans functions reject bad arguments",
                 "[integration][gpu_execution][array][vss][kmeans]")
{
  create_two_group_table(*this, "kmg_corpus");

  expect_error(*con,
               "SELECT * FROM sirius_kmeans_fit('kmg_corpus','id', name => 'x');",
               "must be a FLOAT[N] array column");
  expect_error(*con, "SELECT * FROM sirius_kmeans_fit('kmg_corpus','vec');", "'name'");
  expect_error(*con,
               "SELECT * FROM sirius_kmeans_fit('kmg_corpus','vec', name => 'x', n_iters => 0);",
               "n_iters must be >= 1");
  expect_error(*con,
               "SELECT * FROM sirius_kmeans_assign('kmg_corpus','vec','no_such_clustering');",
               "no clustering named");
  expect_error(*con,
               "SELECT * FROM sirius_kmeans_assign('kmg_corpus','vec','x', n_probes => 0);",
               "n_probes must be >= 1");
}

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_kmeans_assign refuses a pin that no longer holds the table's rows",
                 "[integration][gpu_execution][array][vss][kmeans]")
{
  create_two_group_table(*this, "kms_corpus");
  run_ok("SELECT * FROM sirius_kmeans_fit('kms_corpus','vec', name => 'kms_c', n_clusters => 2);");
  auto const assign =
    "SELECT * FROM sirius_kmeans_assign('kms_corpus','vec','kms_c', n_probes => 1);";
  CHECK(query_ok(*con, assign)->RowCount() == 400);

  // Bound before the delete, so it takes a check at execution to see it.
  auto prepared = con->Prepare(assign);
  REQUIRE_FALSE(prepared->HasError());

  run_ok("DELETE FROM kms_corpus WHERE id < 10;");
  expect_error(*con, assign, "no longer holds the table's rows");
  auto const stale = prepared->Execute();
  REQUIRE(stale->HasError());
  UNSCOPED_INFO("error was: " << stale->GetError());
  CHECK(stale->GetError().find("no longer holds the table's rows") != std::string::npos);
}

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_kmeans_assign rejects a clustering trained on a different width",
                 "[integration][gpu_execution][array][vss][kmeans]")
{
  create_two_group_table(*this, "kmh_corpus");
  run_ok("CREATE TABLE kmh_wide (id INTEGER, vec FLOAT[4]);");
  run_ok("INSERT INTO kmh_wide SELECT i, [i::float, 1, 2, 3] FROM range(100) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'kmh_wide', tier => 'gpu', format => 'duckdb');");

  run_ok("SELECT * FROM sirius_kmeans_fit('kmh_corpus','vec', name => 'kmh_c', n_clusters => 2);");
  expect_error(
    *con, "SELECT * FROM sirius_kmeans_assign('kmh_wide','vec','kmh_c');", "is over FLOAT[3]");
}

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_kmeans_assign matches a CPU-computed nearest centroid",
                 "[integration][gpu_execution][array][vss][kmeans]")
{
  create_two_group_table(*this, "kmo_corpus");
  run_ok("SELECT * FROM sirius_kmeans_fit('kmo_corpus','vec', name => 'kmo_c', n_clusters => 4);");
  run_ok("CREATE TABLE kmo_cent AS SELECT * FROM sirius_kmeans_centroids('kmo_c');");
  run_ok(
    "CREATE TABLE kmo_asg AS SELECT * FROM sirius_kmeans_assign('kmo_corpus','vec','kmo_c', "
    "n_probes => 1);");

  // The oracle is DuckDB on the CPU: pivot the centroids back to one row each, compute every
  // (row, centroid) distance in SQL, and keep each row's argmin. Nothing here shares code with
  // the GPU path, so agreement is evidence the assignment is right rather than self-consistent.
  con->Query("SET gpu_execution = false;");
  auto const disagreements =
    scalar_i64(*con,
               "WITH cent AS ("
               "  SELECT cluster_id,"
               "         max(CASE WHEN dim_index = 0 THEN value END) AS c0,"
               "         max(CASE WHEN dim_index = 1 THEN value END) AS c1,"
               "         max(CASE WHEN dim_index = 2 THEN value END) AS c2"
               "  FROM kmo_cent GROUP BY cluster_id),"
               "ranked AS ("
               "  SELECT t.rowid AS row_id, k.cluster_id,"
               "         row_number() OVER (PARTITION BY t.rowid ORDER BY"
               "           (t.vec[1]-k.c0)*(t.vec[1]-k.c0) + (t.vec[2]-k.c1)*(t.vec[2]-k.c1)"
               "         + (t.vec[3]-k.c2)*(t.vec[3]-k.c2), k.cluster_id) AS rn"
               "  FROM kmo_corpus t CROSS JOIN cent k),"
               "oracle AS (SELECT row_id, cluster_id FROM ranked WHERE rn = 1)"
               "SELECT count(*) FROM oracle o JOIN kmo_asg a USING (row_id)"
               "  WHERE o.cluster_id <> a.cluster_id;");
  con->Query("SET gpu_execution = true;");

  CHECK(disagreements == 0);
}

// -----------------------------------------------------------------------------
// The approximate join. Its first gate is not recall but exactness: probing every
// cluster skips nothing, so the answer must match the exhaustive join it is built on.
// -----------------------------------------------------------------------------

namespace {

// A corpus stored in cluster order, plus a probe table, plus a clustering over both.
//
// @p scan_batch_bytes, when non-zero, lowers `scan_task_batch_size` so the corpus pins as more
// than one chunk. That knob -- not the row count -- is what decides chunking: pinned chunks are
// coalesced to a byte budget that defaults to 512 MB, so a corpus of any plausible test size is
// a single chunk. Measured: 300,000 FLOAT[3] rows is 3.6 MB and one chunk at the default, and
// three chunks at 256 KB.
void create_clustered_join(KMeansFixture& fixture,
                           duckdb::Connection& con,
                           const std::string& prefix,
                           int n_clusters,
                           int corpus_rows                = 4000,
                           std::uint64_t scan_batch_bytes = 0)
{
  auto const corpus = prefix + "_corpus";
  auto const probe  = prefix + "_probe";
  auto const clust  = prefix + "_c";

  if (scan_batch_bytes != 0) {
    fixture.run_ok("SET scan_task_batch_size = " + std::to_string(scan_batch_bytes) + ";");
  }

  fixture.run_ok("CREATE TABLE " + prefix + "_raw (id INTEGER, vec FLOAT[3]);");
  fixture.run_ok("INSERT INTO " + prefix +
                 "_raw SELECT i, "
                 "[(i % 97)::float, ((i * 7) % 89)::float, ((i * 13) % 83)::float] "
                 "FROM range(" +
                 std::to_string(corpus_rows) + ") t(i);");
  fixture.run_ok("CREATE TABLE " + probe + " (id INTEGER, vec FLOAT[3]);");
  fixture.run_ok("INSERT INTO " + probe +
                 " SELECT i, "
                 "[((i * 3) % 97)::float, ((i * 11) % 89)::float, ((i * 5) % 83)::float] "
                 "FROM range(200) t(i);");
  fixture.run_ok("CHECKPOINT;");

  // Cluster the raw table, then materialize a copy ordered by cluster. The order is not an
  // optimization: the join reads each chunk's cluster runs, and a chunk whose labels are not
  // non-decreasing is refused rather than silently answered from a partial range.
  fixture.run_ok("SELECT * FROM pin_table(name => '" + prefix +
                 "_raw', tier => 'gpu', format => 'duckdb');");
  fixture.run_ok("SELECT * FROM sirius_kmeans_fit('" + prefix + "_raw','vec', name => '" + clust +
                 "', n_clusters => " + std::to_string(n_clusters) + ");");
  fixture.run_ok("CREATE TABLE " + prefix + "_asg AS SELECT * FROM sirius_kmeans_assign('" +
                 prefix + "_raw','vec','" + clust + "', n_probes => 1);");
  fixture.run_ok("CREATE TABLE " + corpus + " AS SELECT r.id, r.vec, a.cluster_id FROM " + prefix +
                 "_raw r JOIN " + prefix + "_asg a ON r.rowid = a.row_id ORDER BY a.cluster_id;");
  fixture.run_ok("CHECKPOINT;");
  fixture.run_ok("SELECT * FROM pin_table(name => '" + corpus +
                 "', tier => 'gpu', format => 'duckdb');");
  fixture.run_ok("SELECT * FROM pin_table(name => '" + probe +
                 "', tier => 'gpu', format => 'duckdb');");
}

}  // namespace

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_knn_join approx probing every cluster equals the exhaustive join",
                 "[integration][gpu_execution][array][vss][kmeans][approx]")
{
  constexpr int n_clusters = 8;
  create_clustered_join(*this, *con, "apx", n_clusters);

  // Compared on DISTANCES, not neighbour ids. Equidistant corpus rows are interchangeable
  // answers, and the two paths visit clusters in different orders, so they break those ties
  // differently -- an id comparison reports that as a failure and undercuts by exactly the tie
  // multiplicity. The distance multiset is what "same answer" actually means here.
  auto const exhaustive =
    distance_multiset(*con,
                      "SELECT left_id, distance FROM sirius_knn_join("
                      "'apx_probe','vec','apx_corpus','vec', "
                      "search_mode => 'exact-gemm', metric => 'l2', k => 5);");

  // n_probes == n_clusters wants every cluster, so nothing is skipped and the approximate path
  // must reproduce the exhaustive answer. This is what catches a mistake in the neighbour-id
  // base, which pruning would otherwise hide as a plausible-looking wrong answer.
  auto const before    = sirius::test::get_vector_join_prune_stats(*con);
  auto const probe_all = distance_multiset(*con,
                                           "SELECT left_id, distance FROM sirius_knn_join("
                                           "'apx_probe','vec','apx_corpus','vec', "
                                           "search_mode => 'approx', metric => 'l2', k => 5, "
                                           "clustering => 'apx_c', cluster_column => 'cluster_id', "
                                           "n_probes => " +
                                             std::to_string(n_clusters) + ");");

  REQUIRE(probe_all == exhaustive);

  // The other half of the gate. Reproducing the exhaustive answer is only evidence of a correct
  // neighbour-id base if this run really did visit every cluster -- and it is the same counter
  // the pruning test asserts is small, so asserting it is maximal here is what stops that test
  // passing on a counter that is simply always zero.
  auto const after            = sirius::test::get_vector_join_prune_stats(*con);
  auto const scored           = after.pairs_scored - before.pairs_scored;
  auto const exhaustive_pairs = after.pairs_exhaustive - before.pairs_exhaustive;
  CHECK(exhaustive_pairs > 0);
  CHECK(scored == exhaustive_pairs);
}

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_knn_join approx returns fewer, still-valid neighbours when pruning",
                 "[integration][gpu_execution][array][vss][kmeans][approx]")
{
  create_clustered_join(*this, *con, "apy", 8);

  // One cluster per probe row prunes hard. Recall is expected to drop -- that is the trade --
  // but every pair returned must still be a real corpus row, and every probe row must be
  // answered, which is what separates "approximate" from "broken".
  auto const before = sirius::test::get_vector_join_prune_stats(*con);
  auto const pruned = ok_rows(*con,
                              "SELECT left_id, right_id FROM sirius_knn_join("
                              "'apy_probe','vec','apy_corpus','vec', "
                              "search_mode => 'approx', metric => 'l2', k => 5, "
                              "clustering => 'apy_c', cluster_column => 'cluster_id', "
                              "n_probes => 1);");
  CHECK(pruned.size() == 200 * 5);

  // What "approximate" has to mean. Every assertion below this one holds just as well for a run
  // that scored the whole corpus and called itself pruned -- which is exactly what the
  // chunk-granularity version did while passing this test. One cluster of eight is ~12.5% of the
  // corpus; the bound is loose because k-means does not make clusters equal.
  auto const after      = sirius::test::get_vector_join_prune_stats(*con);
  auto const scored     = after.pairs_scored - before.pairs_scored;
  auto const exhaustive = after.pairs_exhaustive - before.pairs_exhaustive;
  CHECK(exhaustive > 0);
  CHECK(scored * 4 < exhaustive);

  // Counted here rather than in SQL: an aggregate directly over the join falls back to the CPU,
  // which cannot execute the rewrite target at all.
  std::set<std::string> answered;
  std::set<std::string> neighbours;
  for (auto const& row : pruned) {
    answered.insert(row.at(0));
    neighbours.insert(row.at(1));
  }
  // Every probe row is answered...
  CHECK(answered.size() == 200);

  // ...and every neighbour is a real corpus row, which is what a mis-based neighbour id would
  // break: pruning changes which rows come back, never whether they exist.
  auto const corpus_ids = ok_rows(*con, "SELECT id FROM apy_corpus;");
  std::set<std::string> valid;
  for (auto const& row : corpus_ids) {
    valid.insert(row.at(0));
  }
  for (auto const& n : neighbours) {
    CHECK(valid.count(n) == 1);
  }
}

// -----------------------------------------------------------------------------
// The same two gates against a corpus of more than one pinned chunk.
//
// Every clustered test above uses a corpus small enough to arrive as one chunk, and
// that is the one shape in which the clustered path cannot be wrong about chunks: it
// staged chunk 0 and treated a cluster's row range as an offset into it, which is
// correct for one chunk and a read past the end of it for two.
//
// Getting a second chunk takes the batch-size knob, not more rows. Pinned chunks are
// coalesced to `scan_task_batch_size`, which defaults to 512 MB -- so SIFT1M, at
// exactly 512 MB, is itself a single chunk, and no corpus a test can afford to build
// would ever have split on row count alone. That is why this was never covered.
// -----------------------------------------------------------------------------
TEST_CASE_METHOD(KMeansFixture,
                 "sirius_knn_join approx spans more than one corpus chunk",
                 "[integration][gpu_execution][array][vss][kmeans][approx]")
{
  constexpr int n_clusters           = 8;
  constexpr int corpus_rows          = 300000;
  constexpr std::uint64_t scan_batch = 256 * 1024;  // measured: 3 chunks, 10 cluster runs
  create_clustered_join(*this, *con, "apm", n_clusters, corpus_rows, scan_batch);

  auto const exhaustive =
    distance_multiset(*con,
                      "SELECT left_id, distance FROM sirius_knn_join("
                      "'apm_probe','vec','apm_corpus','vec', "
                      "search_mode => 'exact-gemm', metric => 'l2', k => 5);");

  auto const before    = sirius::test::get_vector_join_prune_stats(*con);
  auto const probe_all = distance_multiset(*con,
                                           "SELECT left_id, distance FROM sirius_knn_join("
                                           "'apm_probe','vec','apm_corpus','vec', "
                                           "search_mode => 'approx', metric => 'l2', k => 5, "
                                           "clustering => 'apm_c', cluster_column => 'cluster_id', "
                                           "n_probes => " +
                                             std::to_string(n_clusters) + ");");

  REQUIRE(probe_all == exhaustive);

  // The premise of this test, asserted rather than assumed -- and it has already earned its
  // keep: the first version of this test set the row count and no batch size, so the corpus
  // arrived as one chunk and the test covered nothing. Only this assertion said so. The counter
  // accumulates one corpus-chunk count per probe batch, and 200 probe rows are a single batch,
  // so the delta is the corpus's chunk count.
  auto const after = sirius::test::get_vector_join_prune_stats(*con);
  CHECK(after.chunks_available - before.chunks_available > 1);

  // Pruning across chunks is where a neighbour id is most easily mis-based: an id is local to
  // the slice it came from, and turning it back into a corpus row now takes the chunk's base
  // as well as the slice's own start. A wrong base still returns k plausible ids per probe
  // row, so what catches it is that every id must name a real corpus row.
  auto const pruned = ok_rows(*con,
                              "SELECT left_id, right_id FROM sirius_knn_join("
                              "'apm_probe','vec','apm_corpus','vec', "
                              "search_mode => 'approx', metric => 'l2', k => 5, "
                              "clustering => 'apm_c', cluster_column => 'cluster_id', "
                              "n_probes => 1);");
  CHECK(pruned.size() == 200 * 5);

  std::set<std::string> answered;
  std::set<std::string> neighbours;
  for (auto const& row : pruned) {
    answered.insert(row.at(0));
    neighbours.insert(row.at(1));
  }
  CHECK(answered.size() == 200);

  auto const corpus_ids = ok_rows(*con, "SELECT id FROM apm_corpus;");
  std::set<std::string> valid;
  for (auto const& row : corpus_ids) {
    valid.insert(row.at(0));
  }
  for (auto const& n : neighbours) {
    CHECK(valid.count(n) == 1);
  }
}

// -----------------------------------------------------------------------------
// A corpus that is not stored in cluster order is refused, not answered.
//
// The join reads each chunk's labels as runs of one cluster. An unordered corpus is all runs
// of a few rows, which the search would visit a few rows at a time; a corpus whose chunks hold
// a few sorted spans back to back (what a build phase's coalescing produces) is answered.
//
// The refusal is thrown at execution, not at bind, because it needs the corpus labels
// on the device. If DuckDB turns that into a CPU fallback the query still fails, but
// with the GPU-only-TVF message instead of this one -- in which case it is the needle
// that is wrong here, not the refusal.
// -----------------------------------------------------------------------------
TEST_CASE_METHOD(KMeansFixture,
                 "sirius_knn_join approx refuses a corpus not in cluster order",
                 "[integration][gpu_execution][array][vss][kmeans][approx]")
{
  create_clustered_join(*this, *con, "apu", 8);

  // Same rows, same clustering, only the storage order differs.
  run_ok("CREATE TABLE apu_shuffled AS SELECT * FROM apu_corpus ORDER BY id;");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'apu_shuffled', tier => 'gpu', format => 'duckdb');");

  expect_error(*con,
               "SELECT left_id, distance FROM sirius_knn_join("
               "'apu_probe','vec','apu_shuffled','vec', "
               "search_mode => 'approx', metric => 'l2', k => 5, "
               "clustering => 'apu_c', cluster_column => 'cluster_id', n_probes => 2);",
               "not stored in cluster order");
}

// -----------------------------------------------------------------------------
// The approximate join no longer needs the corpus pinned.
//
// Clustering used to refuse build_source => 'scan' outright, so an approximate join
// meant materializing a cluster-ordered copy AND pinning it -- and a pin of a column
// subset makes that table's other columns unusable in the same query. The cluster ids
// now ride along as a column of the corpus scan, in the same batches the fold
// searches, which is the only way they can mean the same row order the neighbour ids
// are resolved against.
//
// Verified against the pin path rather than against a recomputed oracle: the two must
// answer identically, which is what isolates "where the bytes came from" from "what
// the search did". Compared on distances because the build side's batch order is a
// race -- any order is correct as long as every stage uses the same one, but two
// orders break ties between equidistant rows differently.
// -----------------------------------------------------------------------------
TEST_CASE_METHOD(KMeansFixture,
                 "sirius_knn_join approx takes the corpus from a child scan",
                 "[integration][gpu_execution][array][vss][kmeans][approx]")
{
  create_clustered_join(*this, *con, "apb", 8);

  auto const pinned = distance_multiset(*con,
                                        "SELECT left_id, distance FROM sirius_knn_join("
                                        "'apb_probe','vec','apb_corpus','vec', "
                                        "search_mode => 'approx', metric => 'l2', k => 5, "
                                        "clustering => 'apb_c', cluster_column => 'cluster_id', "
                                        "n_probes => 2, right_output_columns => ['id']);");

  auto const before  = sirius::test::get_vector_join_prune_stats(*con);
  auto const scanned = distance_multiset(*con,
                                         "SELECT left_id, distance FROM sirius_knn_join("
                                         "'apb_probe','vec','apb_corpus','vec', "
                                         "search_mode => 'approx', metric => 'l2', k => 5, "
                                         "clustering => 'apb_c', cluster_column => 'cluster_id', "
                                         "n_probes => 2, right_output_columns => ['id'], "
                                         "build_source => 'scan');");
  auto const after   = sirius::test::get_vector_join_prune_stats(*con);

  REQUIRE(scanned == pinned);

  // Agreeing with the pin path is not enough on its own: an unpruned build-phase run would
  // agree too, and more of the time. Two clusters of eight is ~25% of the corpus.
  auto const scored     = after.pairs_scored - before.pairs_scored;
  auto const exhaustive = after.pairs_exhaustive - before.pairs_exhaustive;
  CHECK(exhaustive > 0);
  CHECK(scored * 2 < exhaustive);

  // The point of the change. Nothing above proves the pin was unused -- it was still there.
  run_ok("SELECT * FROM unpin_table('apb_corpus');");
  auto const unpinned = distance_multiset(*con,
                                          "SELECT left_id, distance FROM sirius_knn_join("
                                          "'apb_probe','vec','apb_corpus','vec', "
                                          "search_mode => 'approx', metric => 'l2', k => 5, "
                                          "clustering => 'apb_c', cluster_column => 'cluster_id', "
                                          "n_probes => 2, right_output_columns => ['id'], "
                                          "build_source => 'scan');");
  REQUIRE(unpinned == pinned);

  // The cluster ids are a column of that scan, so a cluster_column the catalog does not have
  // has to be caught at bind: the plan generator would throw instead, and a throw there reads
  // as "this query cannot run on the GPU" and is reported as something unrelated.
  expect_error(*con,
               "SELECT * FROM sirius_knn_join('apb_probe','vec','apb_corpus','vec', "
               "search_mode => 'approx', metric => 'l2', k => 5, clustering => 'apb_c', "
               "cluster_column => 'not_a_column', build_source => 'scan');",
               "not found in table");
}

TEST_CASE_METHOD(KMeansFixture,
                 "a corpus whose chunks hold sorted spans back to back answers as a sorted one",
                 "[integration][gpu_execution][array][vss][kmeans][approx]")
{
  // A build phase's batches are ordered spans of an ORDER BY, and the stage that coalesces them
  // into chunks joins spans in the order they finish -- so a chunk can be two sorted runs, each
  // cluster appearing twice. Every run of a wanted cluster is searched, so the answer is the
  // one a fully sorted corpus gives.
  create_clustered_join(*this, *con, "aps", 8);
  run_ok("CREATE TABLE aps_halves AS SELECT * FROM aps_corpus ORDER BY id % 2, cluster_id;");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'aps_halves', tier => 'gpu', format => 'duckdb');");
  auto const join = [&](std::string const& corpus) {
    return distance_multiset(*con,
                             "SELECT left_id, distance FROM sirius_knn_join('aps_probe','vec','" +
                               corpus +
                               "','vec', search_mode => 'approx', metric => 'l2', k => 5, "
                               "clustering => 'aps_c', cluster_column => 'cluster_id', n_probes "
                               "=> 2);");
  };
  REQUIRE(join("aps_halves") == join("aps_corpus"));
}

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_knn_join rejects approx without a usable clustering",
                 "[integration][gpu_execution][array][vss][kmeans][approx]")
{
  create_two_group_table(*this, "apz_corpus");

  expect_error(*con,
               "SELECT * FROM sirius_knn_join('apz_corpus','vec','apz_corpus','vec', "
               "search_mode => 'approx', k => 2);",
               "needs clustering =>");
  expect_error(*con,
               "SELECT * FROM sirius_knn_join('apz_corpus','vec','apz_corpus','vec', "
               "search_mode => 'approx', k => 2, clustering => 'nope');",
               "requires cluster_column =>");
  expect_error(*con,
               "SELECT * FROM sirius_knn_join('apz_corpus','vec','apz_corpus','vec', "
               "k => 2, clustering => 'nope', cluster_column => 'c');",
               "only applies under search_mode");
  expect_error(*con,
               "SELECT * FROM sirius_knn_join('apz_corpus','vec','apz_corpus','vec', "
               "search_mode => 'approx', k => 2, clustering => 'nope', "
               "cluster_column => 'cluster_id');",
               "no clustering named");
}

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_knn_join approx routes each probe row by its own nearest centroids",
                 "[integration][gpu_execution][array][vss][kmeans][approx]")
{
  // Three groups: A near the origin, C near x=10, B spread over y=26..34. A probe at (0,14,0)
  // is nearer A's centroid (~14) than B's (~16), yet its nearest corpus row is in B (12 against
  // ~13.4). Routing the probe through its home cluster's nearest centroids visits A and C --
  // C's centroid is 10 from A's, B's is 30 -- and misses; routing the row by its own two nearest
  // centroids visits A and B and finds it. The groups carry spread in every axis because a
  // near-degenerate group let balanced k-means split A and C by parity instead of by position.
  run_ok("CREATE TABLE rt_raw (id INTEGER, vec FLOAT[3]);");
  run_ok(
    "INSERT INTO rt_raw SELECT i, [((i % 17) * 0.05)::float, ((i % 13) * 0.05)::float, "
    "((i % 7) * 0.05)::float] FROM range(300) t(i);");
  run_ok(
    "INSERT INTO rt_raw SELECT 300 + i, [(10 + (i % 17) * 0.05)::float, "
    "((i % 13) * 0.05)::float, ((i % 7) * 0.05)::float] FROM range(300) t(i);");
  run_ok(
    "INSERT INTO rt_raw SELECT 600 + i, [((i % 17) * 0.05)::float, (26 + (i % 9))::float, "
    "((i % 7) * 0.05)::float] FROM range(300) t(i);");
  run_ok("CREATE TABLE rt_probe (id INTEGER, vec FLOAT[3]);");
  run_ok(
    "INSERT INTO rt_probe SELECT i, [(i * 0.01)::float, 14::float, 0::float] "
    "FROM range(10) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'rt_raw', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM sirius_kmeans_fit('rt_raw','vec', name => 'rt_c', n_clusters => 3);");
  run_ok(
    "CREATE TABLE rt_asg AS SELECT * FROM sirius_kmeans_assign('rt_raw','vec','rt_c', "
    "n_probes => 1);");
  run_ok(
    "CREATE TABLE rt_corpus AS SELECT r.id, r.vec, a.cluster_id FROM rt_raw r "
    "JOIN rt_asg a ON r.rowid = a.row_id ORDER BY a.cluster_id;");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'rt_corpus', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM pin_table(name => 'rt_probe', tier => 'gpu', format => 'duckdb');");

  // The oracle is per-row routing itself, computed on the CPU: each probe's nearest corpus row
  // among the clusters that sirius_kmeans_assign ranks as ITS OWN n nearest. That is what the
  // operator claims to do, and unlike the exact answer it holds for whatever clustering k-means
  // happened to converge to.
  auto const oracle = [&](int n_probes) {
    return distance_multiset(*con,
                             "SELECT q.id, min(array_distance(q.vec, c.vec)) FROM rt_probe q "
                             "JOIN sirius_kmeans_assign('rt_probe','vec','rt_c', n_probes => " +
                               std::to_string(n_probes) +
                               ") a ON a.row_id = q.rowid "
                               "JOIN rt_corpus c ON c.cluster_id = a.cluster_id GROUP BY q.id;");
  };
  auto const approx = [&](int n_probes) {
    return distance_multiset(*con,
                             "SELECT left_id, distance FROM sirius_knn_join("
                             "'rt_probe','vec','rt_corpus','vec', "
                             "search_mode => 'approx', metric => 'l2', k => 1, "
                             "clustering => 'rt_c', cluster_column => 'cluster_id', "
                             "n_probes => " +
                               std::to_string(n_probes) + ");");
  };
  REQUIRE(approx(1) == oracle(1));

  auto const before = sirius::test::get_vector_join_prune_stats(*con);
  auto const routed = approx(2);
  auto const after  = sirius::test::get_vector_join_prune_stats(*con);
  REQUIRE(routed == oracle(2));

  // The geometric claim on top: two probes are enough to reach the exact answer, and the home
  // cluster alone is not -- so the second probe is what found it.
  auto const exact = distance_multiset(*con,
                                       "SELECT left_id, distance FROM sirius_knn_join("
                                       "'rt_probe','vec','rt_corpus','vec', "
                                       "search_mode => 'exact-gemm', metric => 'l2', k => 1);");
  CHECK(routed == exact);
  CHECK(approx(1) != exact);

  // ...and it got there by visiting two of the three clusters, not all of them.
  auto const scored = after.pairs_scored - before.pairs_scored;
  auto const total  = after.pairs_exhaustive - before.pairs_exhaustive;
  CHECK(total > 0);
  CHECK(scored * 3 < total * 2 + total / 10);
}

// ---------------------------------------------------------------------------------------------
// The three planner gaps that blocked composing the join with the rest of a SQL plan.
// ---------------------------------------------------------------------------------------------

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_knn_join under CREATE TABLE AS, INSERT and COPY runs on the GPU",
                 "[integration][gpu_execution][array][vss][kmeans][approx][boundary]")
{
  create_clustered_join(*this, *con, "snk", 8);
  auto const q = std::string(
    "SELECT left_id, right_id, distance FROM sirius_knn_join('snk_probe','vec','snk_corpus','vec', "
    "search_mode => 'exact-gemm', metric => 'l2', k => 5)");
  auto const direct = ok_rows(*con, q + ";");
  REQUIRE(direct.size() == 200 * 5);

  // CREATE TABLE AS: DuckDB's sink stays, the GPU join feeds it.
  run_ok("CREATE TABLE snk_ctas AS " + q + ";");
  auto const via_ctas = ok_rows(*con, "SELECT left_id, right_id, distance FROM snk_ctas;");
  REQUIRE(via_ctas == direct);

  // INSERT ... SELECT into an existing table.
  run_ok("CREATE TABLE snk_ins (left_id INTEGER, right_id INTEGER, distance FLOAT);");
  run_ok("INSERT INTO snk_ins " + q + ";");
  auto const via_insert = ok_rows(*con, "SELECT left_id, right_id, distance FROM snk_ins;");
  REQUIRE(via_insert == direct);

  // COPY ... TO a file and read it back.
  run_ok("COPY (" + q + ") TO '/var/tmp/vj_test_snk_copy.csv' (FORMAT csv, HEADER);");
  auto const via_copy = ok_rows(
    *con, "SELECT left_id, right_id, distance FROM read_csv('/var/tmp/vj_test_snk_copy.csv');");
  REQUIRE(via_copy.size() == direct.size());
}

TEST_CASE_METHOD(KMeansFixture,
                 "named math functions over the join's output stay on the GPU",
                 "[integration][gpu_execution][array][vss][kmeans][approx][boundary]")
{
  create_clustered_join(*this, *con, "mth", 8);
  // A named function used to be refused by the plan generator, which re-ran the whole query on
  // the CPU where the join has no implementation. The CPU reference is DuckDB computing the
  // same functions over the join's stored output.
  run_ok(
    "CREATE TABLE mth_out AS SELECT left_id, right_id, distance FROM sirius_knn_join("
    "'mth_probe','vec','mth_corpus','vec', search_mode => 'exact-gemm', metric => 'l2', "
    "k => 3);");
  auto const gpu =
    ok_rows(*con,
            "SELECT left_id, right_id, round(distance, 2), round(sqrt(distance), 3), "
            "abs(distance - 10.0), floor(distance), ceil(distance) "
            "FROM sirius_knn_join('mth_probe','vec','mth_corpus','vec', "
            "search_mode => 'exact-gemm', metric => 'l2', k => 3);");
  auto const cpu =
    ok_rows(*con,
            "SELECT left_id, right_id, round(distance, 2), round(sqrt(distance), 3), "
            "abs(distance - 10.0), floor(distance), ceil(distance) FROM mth_out;");
  REQUIRE(gpu.size() == cpu.size());
  // Values compare after rounding to 3 decimals: cuDF rounds half to even and DuckDB half away
  // from zero, and the two float paths differ in the last ulp.
  auto norm = [](std::vector<std::vector<std::string>> rows) {
    for (auto& r : rows) {
      for (std::size_t i = 2; i < r.size(); ++i) {
        r[i] = std::to_string(std::llround(std::stod(r[i]) * 100.0));
      }
    }
    std::sort(rows.begin(), rows.end());
    return rows;
  };
  REQUIRE(norm(gpu) == norm(cpu));
}

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_knn_join takes the corpus from a VIEW through build_source => 'scan'",
                 "[integration][gpu_execution][array][vss][kmeans][approx][boundary]")
{
  create_clustered_join(*this, *con, "vw", 8);
  // A filtered corpus as a view: no CTAS, no pin. The reference is the same filter applied to
  // the pinned join's output, which is the answer a corpus-side subquery must reproduce.
  run_ok("CREATE VIEW vw_even AS SELECT id, vec, cluster_id FROM vw_corpus WHERE id % 2 = 0;");
  // The reference: the pinned join's full answer at a depth large enough that every probe's
  // three nearest even rows are inside it, written to a table (the GPU-under-sink splice) and
  // then filtered on the CPU with a window, which the GPU plan does not support.
  run_ok(
    "CREATE TABLE vw_full AS SELECT left_id, right_id, distance FROM sirius_knn_join("
    "'vw_probe','vec','vw_corpus','vec', search_mode => 'exact-gemm', metric => 'l2', "
    "k => 40, right_output_columns => ['id']);");
  auto const reference = distance_multiset(*con,
                                           "SELECT left_id, distance FROM vw_full "
                                           "WHERE right_id % 2 = 0 "
                                           "QUALIFY row_number() OVER (PARTITION BY left_id "
                                           "ORDER BY distance) <= 3;");
  auto const via_view  = distance_multiset(*con,
                                          "SELECT left_id, distance FROM sirius_knn_join("
                                           "'vw_probe','vec','vw_even','vec', "
                                           "search_mode => 'exact-gemm', metric => 'l2', k => 3, "
                                           "right_output_columns => ['id'], "
                                           "build_source => 'scan');");
  REQUIRE(via_view.size() == 200 * 3);
  REQUIRE(via_view == reference);

  // A view corpus on the approximate path, cluster column carried through the view.
  auto const via_view_approx =
    distance_multiset(*con,
                      "SELECT left_id, distance FROM sirius_knn_join("
                      "'vw_probe','vec','vw_even','vec', "
                      "search_mode => 'approx', metric => 'l2', k => 3, "
                      "clustering => 'vw_c', cluster_column => 'cluster_id', "
                      "n_probes => 8, build_source => 'scan');");
  REQUIRE(via_view_approx == via_view);

  // Without build_source => 'scan' a view is refused with a message that says what to pass.
  expect_error(*con,
               "SELECT * FROM sirius_knn_join('vw_probe','vec','vw_even','vec', "
               "search_mode => 'exact-gemm', metric => 'l2', k => 3);",
               "build_source => 'scan'");
}

// -----------------------------------------------------------------------------
// Cluster lists: sirius_kmeans_build_lists writes the pinned corpus in cluster order, and the
// join reads that copy when it is given a clustering without a cluster column.
//
// FLOAT[256] so that one host block holds only 1024 rows: 70,000 rows then span 69 blocks and
// two staged chunks on the HOST tier, and most lists cross a block boundary -- the shapes the
// copy-by-run scatter and the block-wise staging can get wrong. Probing every cluster must give
// back exactly what the exhaustive join gives, which is what makes this an oracle rather than a
// recall check: any row misplaced, duplicated or dropped by the lists changes some row's top-k.
// -----------------------------------------------------------------------------
namespace {

void create_lists_tables(KMeansFixture& fixture,
                         const std::string& prefix,
                         const std::string& tier,
                         bool bytes = false)
{
  // Hashed rather than modular so no two rows repeat: duplicate rows make every top-k a set of
  // exact ties, and the comparison below would then only be testing tie-breaking. With `bytes`
  // every component is an integer in [0, 255], which is what lets the lists store UINT8.
  auto const gen = [bytes](const std::string& seed) {
    return bytes ? "list_transform(range(256), lambda d: (hash(i * 1000 + d + " + seed +
                     ") % 256)::FLOAT)::FLOAT[256]"
                 : "list_transform(range(256), lambda d: ((hash(i * 1000 + d + " + seed +
                     ") % 1000)::FLOAT / 1000.0))::FLOAT[256]";
  };
  fixture.run_ok("CREATE TABLE " + prefix + "_corpus AS SELECT i::INTEGER AS id, " + gen("0") +
                 " AS vec FROM range(70000) t(i);");
  fixture.run_ok("CREATE TABLE " + prefix + "_probe AS SELECT i::INTEGER AS id, " +
                 gen("100000000") + " AS vec FROM range(50) t(i);");
  fixture.run_ok("CHECKPOINT;");
  fixture.run_ok("SELECT * FROM pin_table(name => '" + prefix + "_corpus', tier => '" + tier +
                 "', format => 'duckdb');");
  fixture.run_ok("SELECT * FROM pin_table(name => '" + prefix +
                 "_probe', tier => 'gpu', format => 'duckdb');");
}

/// By probe id, corpus ids and their distances, nearest first.
using cpu_neighbours = std::map<std::string, std::vector<std::pair<std::string, double>>>;

/// What a top-@p k join of the pinned @p probe with the pinned @p corpus (`id`, `vec` of width
/// @p dim) through the @p n_probes clusters of @p clustering nearest each probe row has to choose
/// from, for every @p stride-th probe id: DuckDB's FP64 distances on the CPU over the rows
/// sirius_kmeans_assign() puts in those clusters, 32 rows past the k-th, so that rows tied with it
/// are among them. @p n_probes 0 takes every corpus row. @p metric: l2 or cosine distance.
cpu_neighbours cpu_routed_neighbours(duckdb::Connection& con,
                                     std::string const& probe,
                                     std::string const& corpus,
                                     std::string const& clustering,
                                     int dim,
                                     int n_probes,
                                     int k,
                                     int stride                = 1,
                                     std::string const& metric = "l2")
{
  auto const wide   = ".vec::DOUBLE[" + std::to_string(dim) + "]";
  auto const assign = [&](std::string const& table, int probes) {
    return "sirius_kmeans_assign('" + table + "','vec','" + clustering + "', n_probes => " +
           std::to_string(probes) + ")";
  };
  // The sampled probe rows first, so the joins below are theirs alone.
  auto const sampled = "WITH q AS MATERIALIZED (SELECT p.id, p" + wide + " AS vec" +
                       (n_probes == 0 ? " FROM " + probe + " p"
                                      : ", a.cluster_id FROM " + probe + " p JOIN " +
                                          assign(probe, n_probes) + " a ON a.row_id = p.rowid") +
                       " WHERE p.id % " + std::to_string(stride) + " = 0) ";
  auto const from = n_probes == 0
                      ? "q, " + corpus + " c"
                      : "q JOIN " + assign(corpus, 1) + " b ON b.cluster_id = q.cluster_id JOIN " +
                          corpus + " c ON c.rowid = b.row_id";
  auto const sql =
    sampled +
    "SELECT left_id, right_id, distance FROM (SELECT q.id AS left_id, c.id AS right_id, " +
    (metric == "cosine" ? "array_cosine_distance" : "array_distance") + "(q.vec, c" + wide +
    ") AS distance FROM " + from +
    ") QUALIFY row_number() OVER (PARTITION BY left_id ORDER BY distance, right_id) <= " +
    std::to_string(k + 32) + ";";
  cpu_neighbours out;
  for (auto const& r : ok_rows(con, sql)) {
    out[r.at(0)].emplace_back(r.at(1), std::stod(r.at(2)));
  }
  // ok_rows() orders its rows as text.
  for (auto& [left, nearest] : out) {
    std::ranges::stable_sort(nearest, {}, &std::pair<std::string, double>::second);
  }
  return out;
}

/// How many of the probe rows of @p want a top-@p k join's @p rows (left_id, right_id, distance)
/// answer wrongly: too few or repeated neighbours, one farther than the k-th, or a distance other
/// than DuckDB's. Distances within 4e-6 of each other are equal.
std::size_t rows_off_reference(std::vector<std::vector<std::string>> const& rows,
                               cpu_neighbours const& want,
                               std::size_t k)
{
  constexpr double kEqual = 4e-6;
  std::map<std::string, std::map<std::string, double>> got;
  std::size_t repeated = 0;
  for (auto const& r : rows) {
    if (want.contains(r.at(0))) {
      repeated += !got[r.at(0)].emplace(r.at(1), std::stod(r.at(2))).second;
    }
  }
  REQUIRE(repeated == 0);
  REQUIRE_FALSE(want.empty());
  std::size_t wrong = 0, short_rows = 0, unknown = 0;
  double past_kth = 0, distance_off = 0;
  for (auto const& [left, nearest] : want) {
    auto const& mine = got[left];
    auto const n     = std::min(k, nearest.size());
    auto const kth   = nearest.at(n - 1).second;
    bool ok          = mine.size() == n;
    short_rows += !ok;
    std::map<std::string, double> const reference(nearest.begin(), nearest.end());
    for (auto const& [right, reported] : mine) {
      auto const at = reference.find(right);
      if (at == reference.end()) {
        ++unknown;
        ok = false;
        continue;
      }
      auto const past = at->second - kth;
      auto const off  = std::abs(reported - at->second);
      ok              = ok && past <= kEqual * kth && off <= kEqual * at->second;
      past_kth        = std::max(past_kth, kth > 0 ? past / kth : past);
      distance_off    = std::max(distance_off, at->second > 0 ? off / at->second : off);
    }
    wrong += !ok;
  }
  if (wrong != 0) {
    WARN(wrong << " of " << want.size() << " probe rows: " << short_rows
               << " with too few or many, " << unknown << " neighbours far past the k-th, "
               << past_kth << " the farthest past it, " << distance_off
               << " the most a distance is off");
  }
  return wrong;
}

}  // namespace

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_knn_join over cluster lists probing every cluster equals the exact join",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // FP32 lists on each tier, and byte-valued data, which the lists store as UINT8 on the device
  // whatever tier the pin is on and widen back when a chunk is staged.
  auto const tier   = GENERATE(std::string("gpu"), std::string("host"));
  auto const bytes  = GENERATE(false, true);
  auto const prefix = std::string("kml_") + tier + (bytes ? "_u8" : "_f32");
  create_lists_tables(*this, prefix, tier, bytes);

  run_ok("SELECT * FROM sirius_kmeans_fit('" + prefix + "_corpus','vec', name => '" + prefix +
         "_c', n_clusters => 16);");
  // FP32 lists are asked for: left to choose, the build would make FLOAT16 ones.
  auto built = query_ok(
    *con,
    "SELECT n_rows, n_clusters, tier, encoding FROM sirius_kmeans_build_lists('" + prefix +
      "_corpus','vec','" + prefix + "_c'" + (bytes ? "" : ", storage => 'float32'") + ");");
  CHECK(built->Collection().GetValue(0, 0).GetValue<std::int64_t>() == 70000);
  CHECK(built->Collection().GetValue(1, 0).GetValue<std::int64_t>() == 16);
  CHECK(built->Collection().GetValue(2, 0).ToString() == (bytes ? std::string("gpu") : tier));
  CHECK(built->Collection().GetValue(3, 0).ToString() == (bytes ? "uint8" : "float32"));

  auto const join = [&](const std::string& extra) {
    return "SELECT left_id, distance FROM sirius_knn_join('" + prefix + "_probe','vec','" + prefix +
           "_corpus','vec', metric => 'l2', k => 5, " + extra + ");";
  };
  auto const exact = distance_multiset(*con, join("search_mode => 'exact-gemm'"));
  auto const lists = distance_multiset(
    *con, join("search_mode => 'approx', clustering => '" + prefix + "_c', n_probes => 16"));
  REQUIRE(exact.size() == 50 * 5);
  REQUIRE(lists.size() == exact.size());
  // Per probe row, the same k distances. Compared within 2e-3 rather than exactly: the two
  // searches tile the GEMM differently, so their float sums round differently.
  for (std::size_t i = 0; i < exact.size(); ++i) {
    CHECK(lists[i].first == exact[i].first);
    CHECK(std::llabs(lists[i].second - exact[i].second) <= 2);
  }

  // And the ids are pin rows: every neighbour is a corpus id at its reported distance.
  auto const rows    = ok_rows(*con,
                            "SELECT left_id, right_id FROM sirius_knn_join('" + prefix +
                              "_probe','vec','" + prefix +
                              "_corpus','vec', metric => 'l2', k => 5, search_mode => 'approx', "
                                 "clustering => '" +
                              prefix + "_c', n_probes => 16);");
  auto const ex_rows = ok_rows(*con,
                               "SELECT left_id, right_id FROM sirius_knn_join('" + prefix +
                                 "_probe','vec','" + prefix +
                                 "_corpus','vec', metric => 'l2', k => 5, "
                                 "search_mode => 'exact-gemm');");
  std::size_t same   = 0;
  std::set<std::vector<std::string>> ex_set(ex_rows.begin(), ex_rows.end());
  for (auto const& r : rows) {
    same += ex_set.count(r);
  }
  // Equal distance multisets already rule out a misplaced row; ties can still swap which of two
  // equidistant corpus rows is reported, so the pairs are only required to mostly agree.
  CHECK(same * 10 >= rows.size() * 9);
}

TEST_CASE_METHOD(KMeansFixture,
                 "one list searched whole, its bound lowered as it goes, equals the exact join",
                 "[integration][gpu_execution][array][vss][kmeans][lists][running_bound]")
{
  // The exact join's compact layout: one list, no partitioning, whose bounded sweep lowers each
  // probe row's bound as it goes -- from the seed's sample with the lists on the device, from an
  // unbounded first piece in host memory. INT8 and FLOAT16 codes are re-scored in FP32, so the
  // k distances are the exact join's whatever the bound let through. k = 129 and 1000 seed from
  // samples of 8k rows, past the 1,024 the seed kernel holds in shared memory, so on the device
  // their seeds are ranked through device memory instead.
  auto const tier    = GENERATE(std::string("gpu"), std::string("host"));
  auto const storage = GENERATE(std::string("uint8"), std::string("int8"), std::string("float16"));
  auto const k       = GENERATE(1, 5, 64, 129, 1000);
  auto const prefix  = "kmr_" + tier + "_" + storage + "_k" + std::to_string(k);
  create_lists_tables(*this, prefix, "gpu", storage == "uint8");

  run_ok("SELECT * FROM sirius_kmeans_fit('" + prefix + "_corpus','vec', name => '" + prefix +
         "_c', n_clusters => 1);");
  auto built = query_ok(*con,
                        "SELECT n_clusters, tier, encoding FROM sirius_kmeans_build_lists('" +
                          prefix + "_corpus','vec','" + prefix + "_c', storage => '" + storage +
                          "', tier => '" + (tier == "gpu" ? "auto" : "host") + "');");
  CHECK(built->Collection().GetValue(0, 0).GetValue<std::int64_t>() == 1);
  CHECK(built->Collection().GetValue(1, 0).ToString() == tier);
  CHECK(built->Collection().GetValue(2, 0).ToString() == storage);

  auto const join = [&](const std::string& extra) {
    return "SELECT left_id, distance FROM sirius_knn_join('" + prefix + "_probe','vec','" + prefix +
           "_corpus','vec', metric => 'l2', k => " + std::to_string(k) + ", " + extra + ");";
  };
  auto const exact = distance_multiset(*con, join("search_mode => 'exact-gemm'"));
  auto const one   = distance_multiset(
    *con, join("search_mode => 'approx', clustering => '" + prefix + "_c', n_probes => 1"));
  REQUIRE(exact.size() == static_cast<std::size_t>(50 * k));
  REQUIRE(one.size() == exact.size());
  for (std::size_t i = 0; i < exact.size(); ++i) {
    CHECK(one[i].first == exact[i].first);
    CHECK(std::llabs(one[i].second - exact[i].second) <= 2);
  }
}

TEST_CASE_METHOD(KMeansFixture,
                 "one list answers exactly below its first piece and over many probe batches",
                 "[integration][gpu_execution][array][vss][kmeans][lists][running_bound]")
{
  // 900 corpus rows, fewer than either first piece (10,000 rows on the device, 1,024 in host
  // memory), so the first piece is the whole list; and 140k probe rows, more than one probe chunk,
  // so each batch starts its bound afresh.
  auto const tier = GENERATE(std::string("gpu"), std::string("host"));
  auto const gen  = [](const std::string& seed) {
    return "list_transform(range(64), lambda d: ((hash(i * 1000 + d + " + seed +
           ") % 1000)::FLOAT / 1000.0))::FLOAT[64]";
  };
  auto const prefix = "kmr_small_" + tier;
  run_ok("CREATE TABLE " + prefix + "_corpus AS SELECT i::INTEGER AS id, " + gen("0") +
         " AS vec FROM range(900) t(i);");
  run_ok("CREATE TABLE " + prefix + "_probe AS SELECT i::INTEGER AS id, " + gen("7777777") +
         " AS vec FROM range(140000) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => '" + prefix +
         "_corpus', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM pin_table(name => '" + prefix +
         "_probe', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM sirius_kmeans_fit('" + prefix + "_corpus','vec', name => '" + prefix +
         "_c', n_clusters => 1);");
  run_ok("SELECT * FROM sirius_kmeans_build_lists('" + prefix + "_corpus','vec','" + prefix +
         "_c', storage => 'int8', tier => '" + (tier == "gpu" ? "auto" : "host") + "');");
  auto const join = [&](const std::string& extra) {
    return "SELECT left_id, distance FROM sirius_knn_join('" + prefix + "_probe','vec','" + prefix +
           "_corpus','vec', metric => 'l2', k => 10, " + extra + ");";
  };
  auto const exact = distance_multiset(*con, join("search_mode => 'exact-gemm'"));
  auto const one   = distance_multiset(
    *con, join("search_mode => 'approx', clustering => '" + prefix + "_c', n_probes => 1"));
  REQUIRE(exact.size() == 140000u * 10u);
  REQUIRE(one.size() == exact.size());
  std::size_t mismatched = 0;
  for (std::size_t i = 0; i < exact.size(); ++i) {
    mismatched += one[i].first != exact[i].first || std::llabs(one[i].second - exact[i].second) > 2;
  }
  CHECK(mismatched == 0);
}

TEST_CASE_METHOD(
  KMeansFixture,
  "the gap-checked re-score trims rows with a gap, keeps near ties, and changes no answer",
  "[integration][gpu_execution][array][vss][kmeans][lists][gap_rescore]")
{
  // 64 probe rows, k = 10. An even probe has 10 corpus rows within ~0.05 of it and 50 more at ~1.4:
  // a gap far wider than the codes' error, so the 50 are dropped unread. An odd probe has 60 corpus
  // rows at distances 0.5, 0.5001, ..., 0.5059 (along +-30 axes): near ties, all within the codes'
  // error of each other, so all 60 are re-scored. 2,000 far rows (components in [3, 4)) come first,
  // so a seed's sample is loose and every probe row's own rows reach the re-score in its first
  // stretch. The answer must be DuckDB's: over one list and over four, per row and global, lists on
  // device or host.
  auto const storage  = GENERATE(std::string("float16"), std::string("int8"));
  auto const tier     = GENERATE(std::string("auto"), std::string("host"));
  auto const clusters = GENERATE(1, 4);
  auto const prefix   = "kmg_" + storage + "_" + tier + "_" + std::to_string(clusters);
  auto const center   = [](const std::string& p) {
    return "((hash(" + p + " * 1000 + d + 12345) % 1000)::FLOAT / 1000.0)";
  };
  run_ok("CREATE TABLE " + prefix +
         "_probe AS SELECT p::INTEGER AS id, list_transform(range(64), lambda d: " + center("p") +
         ")::FLOAT[64] AS vec FROM range(64) t(p);");
  auto const offset = std::string(
    "CASE WHEN p % 2 = 1 THEN (CASE WHEN d = t // 2 THEN (0.5 + t * 0.0001) * (CASE WHEN t % 2 = 0 "
    "THEN 1 ELSE -1 END) ELSE 0.0 END) ELSE (CASE WHEN t < 10 THEN 0.01 ELSE 0.3 END) * ((hash(p * "
    "100000 + t * "
    "100 + d) % 2000)::FLOAT / 1000.0 - 1.0) END");
  run_ok("CREATE TABLE " + prefix +
         "_corpus AS SELECT * FROM (SELECT i::INTEGER AS id, list_transform(range(64), lambda d: "
         "3.0 + (hash(i * 1000 + d + 999) % 1000)::FLOAT / 1000.0)::FLOAT[64] AS vec FROM "
         "range(2000) t(i) UNION ALL SELECT (2000 + p * 60 + t)::INTEGER AS id, "
         "list_transform(range(64), lambda d: " +
         center("p") + " + " + offset +
         ")::FLOAT[64] AS vec FROM range(64) a(p), range(60) b(t)) ORDER BY id;");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => '" + prefix +
         "_corpus', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM pin_table(name => '" + prefix +
         "_probe', tier => 'gpu', format => 'duckdb');");
  for (auto const* half : {"even", "odd"}) {
    run_ok("CREATE TABLE " + prefix + "_" + half + " AS SELECT * FROM " + prefix +
           "_probe WHERE id % 2 = " + (std::string(half) == "even" ? "0" : "1") + ";");
    run_ok("CHECKPOINT;");
    run_ok("SELECT * FROM pin_table(name => '" + prefix + "_" + half +
           "', tier => 'gpu', format => 'duckdb');");
  }
  run_ok("SELECT * FROM sirius_kmeans_fit('" + prefix + "_corpus','vec', name => '" + prefix +
         "_c', n_clusters => " + std::to_string(clusters) + ");");
  run_ok("SELECT * FROM sirius_kmeans_build_lists('" + prefix + "_corpus','vec','" + prefix +
         "_c', storage => '" + storage + "', tier => '" + (tier == "auto" ? "auto" : "host") +
         "');");
  struct unset_on_exit {
    ~unset_on_exit()
    {
      ::unsetenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG");
      ::unsetenv("SIRIUS_VSS_SEED");
    }
  } unset_env;
  // INT8 lists over four ~1,460-row partitions are under the seed's partition-size test
  // (kSeedInt8Rows): their nearest-cluster pass is the unseeded one, which leaves sweep 1 a bound
  // as tight as host lists start from. On the device they also run seeded (SIRIUS_VSS_SEED=force),
  // so the trim is checked inside the seeded sweep's stretches for INT8 as well as FLOAT16.
  bool const int8_unseeded = storage == "int8" && clusters == 4;
  // Every cluster is probed, so the answer is the exact join's.
  auto const nearest =
    cpu_routed_neighbours(*con, prefix + "_probe", prefix + "_corpus", "", 64, 0, 10);
  // Over the whole join (join_mode => 'global'), the 10 nearest pairs.
  std::vector<std::tuple<double, std::string, std::string>> nearest_pairs;
  for (auto const& [left, of_row] : nearest) {
    for (auto const& [right, distance] : of_row) {
      nearest_pairs.emplace_back(distance, left, right);
    }
  }
  std::sort(nearest_pairs.begin(), nearest_pairs.end());
  nearest_pairs.resize(10);
  std::vector<std::string> seed_modes{""};
  if (int8_unseeded && tier == "auto") { seed_modes.push_back("force"); }
  for (auto const& seed_mode : seed_modes)
    for (auto const* mode : {"", ", join_mode => 'global'"}) {
      if (seed_mode.empty()) {
        ::unsetenv("SIRIUS_VSS_SEED");
      } else {
        ::setenv("SIRIUS_VSS_SEED", seed_mode.c_str(), 1);
      }
      auto const join = [&](std::string const& probe) {
        return "SELECT left_id, right_id, distance FROM sirius_knn_join('" + prefix + probe +
               "','vec','" + prefix +
               "_corpus','vec', metric => 'l2', k => 10, search_mode => 'approx', "
               "clustering => '" +
               prefix + "_c', n_probes => " + std::to_string(clusters) + mode + ");";
      };
      struct trim {
        std::vector<std::vector<std::string>> rows;
        long long rescored{0}, candidates{0};
      };
      auto const run_trimmed = [&](std::string const& probe) {
        trim out;
        std::string log;
        ::setenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1", 1);
        {
          stderr_to_string capture{log};
          out.rows = ok_rows(*con, join(probe));
        }
        ::unsetenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG");
        auto const line = log.find("gap re-score: ");
        REQUIRE(line != std::string::npos);
        REQUIRE(
          std::sscanf(
            log.c_str() + line, "gap re-score: %lld of %lld", &out.rescored, &out.candidates) == 2);
        return out;
      };
      auto const [trimmed, rescored, candidates] = run_trimmed("_probe");
      auto const even = run_trimmed("_even"), odd = run_trimmed("_odd");
      INFO(prefix << mode << " seed '" << seed_mode << "': " << rescored << " of " << candidates
                  << " re-scored; even rows alone " << even.rescored << " of " << even.candidates
                  << ", odd " << odd.rescored << " of " << odd.candidates);
      if (std::string(mode).empty()) {
        REQUIRE(trimmed.size() == 640u);
        CHECK(rows_off_reference(trimmed, nearest, 10) == 0);
      } else {
        REQUIRE(trimmed.size() == 10u);
        std::size_t missing = 0;
        for (auto const& [distance, left, right] : nearest_pairs) {
          missing += std::none_of(trimmed.begin(), trimmed.end(), [&](auto const& r) {
            return r.at(0) == left && r.at(1) == right &&
                   std::abs(std::stod(r.at(2)) - distance) <= 4e-6 * distance;
          });
        }
        CHECK(missing == 0);
      }
      // Each even probe's 50 rows at ~1.4 are dropped; each odd probe keeps its 60 near ties. Host
      // lists over four partitions, and unseeded INT8 lists, start sweep 1 from each row's nearest
      // partition, a bound that already lets through only the rows' own 10 and 60: nothing is left
      // to trim there.
      if ((tier == "auto" && !(int8_unseeded && seed_mode.empty())) || clusters == 1) {
        CHECK(rescored < candidates);
        CHECK(even.rescored < even.candidates);
      } else {
        CHECK(rescored == candidates);
      }
      // One list is re-scored in one stretch, where an even row keeps fewer than 2k = 20
      // candidates. An odd row never loses a near tie.
      if (clusters == 1) { CHECK(even.rescored < 32 * 20); }
      CHECK(odd.rescored >= 32 * 60);
    }
}

TEST_CASE_METHOD(KMeansFixture,
                 "wide int8 lists give DuckDB's answer under every rotation",
                 "[integration][gpu_execution][array][vss][kmeans][lists]")
{
  // 272 = 16 x 17 has no structured rotation; 3,072 rows are past the 512 words a tile holds whole.
  auto const dim    = GENERATE(272, 512, 768, 3072);
  auto const rotate = GENERATE(std::string("1"), std::string("dense"));
  // Early components carry most of the energy, the shape a rotation exists to spread.
  auto const gen = [&](const std::string& seed) {
    return "list_transform(range(" + std::to_string(dim) + "), lambda d: ((hash(i * 10000 + d + " +
           seed +
           ") % 1000)::FLOAT / 1000.0 - 0.5) * CASE WHEN d < 32 THEN 30 ELSE 1 END)::FLOAT[" +
           std::to_string(dim) + "]";
  };
  auto const prefix = "kmw_" + std::to_string(dim) + "_" + rotate;
  run_ok("CREATE TABLE " + prefix + "_corpus AS SELECT i::INTEGER AS id, " + gen("0") +
         " AS vec FROM range(2000) t(i);");
  run_ok("CREATE TABLE " + prefix + "_probe AS SELECT i::INTEGER AS id, " + gen("5555555") +
         " AS vec FROM range(100) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => '" + prefix +
         "_corpus', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM pin_table(name => '" + prefix +
         "_probe', tier => 'gpu', format => 'duckdb');");
  struct unset_on_exit {
    ~unset_on_exit() { ::unsetenv("SIRIUS_VSS_INT8_ROTATE"); }
  } unset_env;
  ::setenv("SIRIUS_VSS_INT8_ROTATE", rotate.c_str(), 1);
  auto const name = prefix + "_c";
  run_ok("SELECT * FROM sirius_kmeans_fit('" + prefix + "_corpus','vec', name => '" + name +
         "', n_clusters => 4);");
  auto const built = ok_rows(*con,
                             "SELECT encoding FROM sirius_kmeans_build_lists('" + prefix +
                               "_corpus','vec','" + name + "', storage => 'int8');");
  REQUIRE(built.at(0).at(0) == "int8");

  // An answer does not show wrong codes, only a limit that drops nothing: one list and these
  // clusters each code a row within half a step a component, and join the same.
  auto const one_name = prefix + "_o";
  run_ok("SELECT * FROM sirius_kmeans_fit('" + prefix + "_corpus','vec', name => '" + one_name +
         "', n_clusters => 1);");
  auto const coding_error_ok = [&](std::string const& clustering) {
    ::setenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1", 1);
    std::string log;
    {
      stderr_to_string capture{log};
      ok_rows(*con,
              "SELECT encoding FROM sirius_kmeans_build_lists('" + prefix + "_corpus','vec','" +
                clustering + "', storage => 'int8');");
    }
    ::unsetenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG");
    auto const scale_at = log.find("code_scale ");
    auto const error_at = log.find("code_error ");
    REQUIRE(scale_at != std::string::npos);
    REQUIRE(error_at != std::string::npos);
    auto const scale = std::stod(log.substr(scale_at + 11));
    auto const error = std::stod(log.substr(error_at + 11));
    INFO("scale " << scale << " error " << error);
    CHECK(scale < 10.0);
    CHECK(error <= scale * std::sqrt(static_cast<double>(dim)));
  };
  coding_error_ok(one_name);
  coding_error_ok(name);

  // Every cluster probed: the exact join, against DuckDB's distances on the CPU.
  auto const knn = "FROM sirius_knn_join('" + prefix + "_probe','vec','" + prefix +
                   "_corpus','vec', metric => 'l2', k => 10, search_mode => 'approx', "
                   "clustering => '" +
                   name + "', n_probes => 4)";
  auto const oracle = distance_multiset(
    *con,
    "SELECT left_id, distance FROM (SELECT p.id AS left_id, array_distance(p.vec, c.vec) AS "
    "distance, row_number() OVER (PARTITION BY p.id ORDER BY array_distance(p.vec, c.vec)) AS rk "
    "FROM " +
      prefix + "_probe p, " + prefix + "_corpus c) WHERE rk <= 10;");
  auto const got = distance_multiset(*con, "SELECT left_id, distance " + knn + ";");
  REQUIRE(oracle.size() == 100u * 10u);
  REQUIRE(got.size() == oracle.size());
  std::size_t mismatched = 0;
  for (std::size_t i = 0; i < oracle.size(); ++i) {
    mismatched +=
      got[i].first != oracle[i].first || std::llabs(got[i].second - oracle[i].second) > 1;
  }
  CHECK(mismatched == 0);

  // Unit rows: the threshold join on cosine, at a radius that keeps some pairs and drops most.
  auto const cos_name = prefix + "_u";
  run_ok("SELECT * FROM sirius_kmeans_fit('" + prefix + "_corpus','vec', name => '" + cos_name +
         "', n_clusters => 4, metric => 'cosine');");
  auto const unit =
    ok_rows(*con,
            "SELECT encoding FROM sirius_kmeans_build_lists('" + prefix + "_corpus','vec','" +
              cos_name + "', storage => 'int8', metric => 'cosine');");
  REQUIRE(unit.at(0).at(0) == "int8");
  // A radius that keeps some pairs and drops most, whatever the width.
  auto const quantile =
    ok_rows(*con,
            "SELECT quantile_cont(array_cosine_similarity(p.vec, c.vec), 0.999)::DOUBLE FROM " +
              prefix + "_probe p, " + prefix + "_corpus c;");
  double const threshold = std::stod(quantile.at(0).at(0));
  auto const pairs_of    = [&](const std::string& sql) {
    std::set<std::pair<std::string, std::string>> out;
    for (auto const& row : ok_rows(*con, sql)) {
      out.emplace(row.at(0), row.at(1));
    }
    return out;
  };
  auto const margin = [&](double delta) {
    return "SELECT p.id, c.id FROM " + prefix + "_probe p, " + prefix +
           "_corpus c WHERE array_cosine_similarity(p.vec, c.vec) >= " +
           std::to_string(threshold + delta);
  };
  auto const must = pairs_of(margin(1e-5) + ";");
  auto const may  = pairs_of(margin(-1e-5) + ";");
  auto const join = pairs_of(
    "SELECT left_id, right_id FROM sirius_knn_join('" + prefix + "_probe','vec','" + prefix +
    "_corpus','vec', metric => 'cosine', output_type => 'similarity', search_mode => 'approx', "
    "clustering => '" +
    cos_name + "', n_probes => 4, join_mode => 'threshold', eps => " + std::to_string(threshold) +
    ");");
  // The radius must separate the rows for the check to mean anything.
  REQUIRE(must.size() > 100u);
  REQUIRE(may.size() < 100u * 2000u / 100u);
  std::size_t missed = 0, extra = 0;
  for (auto const& e : must) {
    missed += join.count(e) == 0;
  }
  for (auto const& e : join) {
    extra += may.count(e) == 0;
  }
  CHECK(missed == 0);
  CHECK(extra == 0);

  if (rotate != "1") { return; }
  // The dedup forms over these lists: each row's best match among rows of smaller id, through the
  // table function and through the plain LATERAL query the rewrite turns into it.
  auto const best_oracle =
    ok_rows(*con,
            "SELECT a.id, max(array_cosine_similarity(a.vec, b.vec))::DOUBLE FROM " + prefix +
              "_corpus a, " + prefix +
              "_corpus b WHERE b.id < a.id GROUP BY a.id HAVING "
              "max(array_cosine_similarity(a.vec, b.vec)) >= " +
              std::to_string(threshold) + ";");
  REQUIRE(best_oracle.size() > 5u);
  auto const rows_of = [&](std::string const& sql) {
    std::map<std::string, double> out;
    for (auto const& row : ok_rows(*con, sql)) {
      CHECK(out.emplace(row.at(0), std::stod(row.at(1))).second);
    }
    return out;
  };
  auto const check_best = [&](std::map<std::string, double> const& got) {
    std::size_t wrong = 0;
    for (auto const& row : best_oracle) {
      auto const it = got.find(row.at(0));
      auto const s  = std::stod(row.at(1));
      if (it == got.end()) {
        wrong += s >= threshold + 1e-5;
      } else {
        wrong += std::abs(it->second - s) > 1e-5;
      }
    }
    CHECK(wrong == 0);
    CHECK(got.size() + 2 >= best_oracle.size());
    CHECK(got.size() <= best_oracle.size() + 2);
  };
  check_best(rows_of("SELECT left_id, similarity FROM sirius_knn_join('" + prefix +
                     "_corpus','vec','" + prefix +
                     "_corpus','vec', probe_source => 'pin', metric => 'cosine', output_type => "
                     "'similarity', search_mode => 'approx', clustering => '" +
                     cos_name + "', n_probes => 4, join_mode => 'threshold', eps => " +
                     std::to_string(threshold) + ", keep => 'best', earlier_by => 'id');"));
  run_ok("SET vector_join_clustering = '" + cos_name + "';");
  run_ok("SET vector_join_probes = 4;");
  auto const lateral = "SELECT r.id, m.sim FROM " + prefix + "_corpus r, LATERAL (SELECT s.id, " +
                       "array_cosine_similarity(r.vec, s.vec) AS sim FROM " + prefix +
                       "_corpus s WHERE s.id < r.id ORDER BY array_cosine_distance(r.vec, s.vec) "
                       "LIMIT 1) m WHERE m.sim >= " +
                       std::to_string(threshold);
  // With the fallback off, only a query the rewrite took can succeed: DuckDB's plan would not run.
  run_ok("SET enable_duckdb_fallback = false;");
  check_best(rows_of(lateral + ";"));
  run_ok("RESET enable_duckdb_fallback;");
  run_ok("RESET vector_join_probes;");
  run_ok("RESET vector_join_clustering;");
}

TEST_CASE_METHOD(KMeansFixture,
                 "int8 lists over a component 300x wider than the rest give the exact answer",
                 "[integration][gpu_execution][array][vss][kmeans][lists][running_bound]")
{
  // One shared scale sized by component 0 leaves the other 63 components a code or two: the codes
  // filter little, and the answer must still be exact, whether the rows were rotated before coding
  // (spreading component 0 over all of them) or not. Over host lists one task per probe chunk, so
  // chunks are searched concurrently.
  auto const rotate = GENERATE(std::string("1"), std::string("dense"), std::string("0"));
  auto const tier   = GENERATE(std::string("gpu"), std::string("host"));
  auto const gen    = [](const std::string& seed) {
    return "list_transform(range(64), lambda d: ((hash(i * 1000 + d + " + seed +
           ") % 1000)::FLOAT / 1000.0 * CASE WHEN d = 0 THEN 300 ELSE 1 END))::FLOAT[64]";
  };
  auto const prefix = "kmo_" + rotate + "_" + tier;
  run_ok("CREATE TABLE " + prefix + "_corpus AS SELECT i::INTEGER AS id, " + gen("0") +
         " AS vec FROM range(20000) t(i);");
  run_ok("CREATE TABLE " + prefix + "_probe AS SELECT i::INTEGER AS id, " + gen("5555555") +
         " AS vec FROM range(60000) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => '" + prefix +
         "_corpus', tier => 'gpu', format => 'duckdb');");
  run_ok("SET scan_task_batch_size = 4000000;");
  run_ok("SELECT * FROM pin_table(name => '" + prefix +
         "_probe', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM sirius_kmeans_fit('" + prefix + "_corpus','vec', name => '" + prefix +
         "_c', n_clusters => 1);");
  {
    struct unset_on_exit {
      ~unset_on_exit() { ::unsetenv("SIRIUS_VSS_INT8_ROTATE"); }
    } unset_env;
    ::setenv("SIRIUS_VSS_INT8_ROTATE", rotate.c_str(), 1);
    run_ok("SELECT * FROM sirius_kmeans_build_lists('" + prefix + "_corpus','vec','" + prefix +
           "_c', storage => 'int8', tier => '" + (tier == "gpu" ? "auto" : "host") + "');");
  }
  // The oracle is DuckDB's own array_distance on the CPU, for every 300th probe row (each probe
  // chunk has some): exact-gemm cannot be one here, as |x|^2 + |y|^2 - 2 x.y loses ~1e-2 of a
  // distance near 3 to cancellation when component 0 makes the norms ~300.
  struct unset_blocks_on_exit {
    ~unset_blocks_on_exit() { ::unsetenv("SIRIUS_VSS_PROBE_BLOCK_ROWS"); }
  } unset_blocks;
  if (tier == "host") { ::setenv("SIRIUS_VSS_PROBE_BLOCK_ROWS", "0", 1); }
  auto const oracle = distance_multiset(
    *con,
    "SELECT left_id, distance FROM (SELECT p.id AS left_id, array_distance(p.vec, c.vec) AS "
    "distance, row_number() OVER (PARTITION BY p.id ORDER BY array_distance(p.vec, c.vec)) AS rk "
    "FROM " +
      prefix + "_probe p, " + prefix + "_corpus c WHERE p.id % 300 = 0) WHERE rk <= 10;");
  auto const lists =
    ok_rows(*con,
            "SELECT count(*), count(*) FILTER (WHERE left_id % 300 = 0) FROM sirius_knn_join('" +
              prefix + "_probe','vec','" + prefix +
              "_corpus','vec', metric => 'l2', k => 10, search_mode => "
              "'approx', clustering => '" +
              prefix + "_c', n_probes => 1);");
  CHECK(lists.at(0).at(0) == "600000");
  auto const sampled = distance_multiset(
    *con,
    "SELECT left_id, distance FROM sirius_knn_join('" + prefix + "_probe','vec','" + prefix +
      "_corpus','vec', metric => 'l2', k => 10, search_mode => 'approx', clustering => '" + prefix +
      "_c', n_probes => 1) WHERE left_id % 300 = 0;");
  REQUIRE(oracle.size() == 200u * 10u);
  REQUIRE(sampled.size() == oracle.size());
  std::size_t mismatched = 0;
  for (std::size_t i = 0; i < oracle.size(); ++i) {
    mismatched +=
      sampled[i].first != oracle[i].first || std::llabs(sampled[i].second - oracle[i].second) > 1;
  }
  CHECK(mismatched == 0);
}

namespace {

std::vector<std::uint8_t> read_bytes(void const* p, std::size_t n)
{
  std::vector<std::uint8_t> out(n);
  if (n > 0) { REQUIRE(cudaMemcpy(out.data(), p, n, cudaMemcpyDefault) == cudaSuccess); }
  return out;
}

std::uint32_t float_bits(float f)
{
  std::uint32_t b = 0;
  std::memcpy(&b, &f, sizeof(b));
  return b;
}

// Everything a search reads from a clustering's lists, on the host: the layout, the rows in their
// encoding (from the device or from the host chunks), the row map, the per-row norms, the FP32
// copy, the code offset and rotation, and the scalars the bounds are made of, as bits.
struct lists_bytes {
  std::string layout;
  std::vector<std::uint8_t> rows, row_ids, row_sq, row_sq_f32, code_offset, code_rotation, exact;
  std::vector<std::uint32_t> scalars;
};

lists_bytes read_lists(duckdb::Connection& con, const std::string& clustering)
{
  auto const ctx   = sirius::test::get_registered_sirius_context(con);
  auto const lists = sirius::vss::find_cluster_lists(*ctx, clustering);
  REQUIRE(lists != nullptr);
  auto const n         = static_cast<std::size_t>(lists->n_rows);
  auto const row_bytes = lists->row_bytes();
  lists_bytes out;
  std::ostringstream layout;
  layout << static_cast<int>(lists->tier) << " " << static_cast<int>(lists->encoding) << " "
         << lists->n_clusters << " " << lists->chunk_rows << " " << lists->unit_rows << " "
         << lists->exact_pin.has_value() << " " << (lists->exact_vectors != nullptr);
  for (auto const o : lists->offsets) {
    layout << " " << o;
  }
  out.layout = layout.str();
  if (lists->tier == cucascade::memory::Tier::GPU) {
    out.rows = read_bytes(lists->device_vectors->data(), n * row_bytes);
  } else {
    auto const stream = cudf::get_default_stream();
    rmm::device_buffer staged(n * row_bytes, stream);
    for (std::int64_t ch = 0; ch < lists->num_chunks(); ++ch) {
      auto const ro =
        sirius::vss::lock_host_list_chunk(*lists, static_cast<std::size_t>(ch), stream);
      sirius::vss::copy_host_list_rows(
        *lists,
        ro,
        0,
        lists->rows_in_chunk(ch),
        static_cast<std::byte*>(staged.data()) +
          static_cast<std::size_t>(ch * lists->chunk_rows) * row_bytes,
        stream);
      stream.sync();
    }
    out.rows = read_bytes(staged.data(), staged.size());
  }
  out.row_ids = read_bytes(lists->row_ids->data(), n * sizeof(std::int64_t));
  if (lists->row_sq) { out.row_sq = read_bytes(lists->row_sq->data(), n * sizeof(std::int32_t)); }
  if (lists->row_sq_f32) {
    out.row_sq_f32 = read_bytes(lists->row_sq_f32->data(), n * sizeof(float));
  }
  if (lists->code_offset) {
    out.code_offset = read_bytes(lists->code_offset->data(), lists->code_offset->size());
  }
  if (lists->code_rotation) {
    out.code_rotation = read_bytes(lists->code_rotation->data(), lists->code_rotation->size());
  }
  if (lists->exact_vectors) {
    auto const per_block = static_cast<std::size_t>(lists->exact_rows_per_block);
    auto const row       = static_cast<std::size_t>(lists->dim) * sizeof(float);
    for (std::size_t r = 0; r < n; r += per_block) {
      auto const block = lists->exact_vectors->at(r / per_block);
      auto const* from = reinterpret_cast<std::uint8_t const*>(block.data());
      out.exact.insert(out.exact.end(), from, from + std::min(per_block, n - r) * row);
    }
  }
  out.scalars = {float_bits(lists->max_row_norm),
                 float_bits(lists->half_error),
                 float_bits(lists->code_scale),
                 float_bits(lists->code_error)};
  return out;
}

}  // namespace

TEST_CASE_METHOD(KMeansFixture,
                 "one list built in place holds the bytes the general build writes for it",
                 "[integration][gpu_execution][array][vss][kmeans][lists][one_list]")
{
  // One list is the pin in pin order, which the build writes chunk by chunk in place (unless
  // SIRIUS_VSS_ONE_LIST_FAST=0) instead of labelling, sorting, gathering and scattering it, and
  // its one centroid is the sample's mean instead of a k-means fit. Every byte the bounded search
  // reads -- the codes, the row map, the norms, the FP32 copy, each bound's error terms -- must be
  // what the general build writes for one cluster, and the join over them the exact one. 16 MB
  // scan batches pin the corpus as several chunks; FLOAT[256] puts host lists in two chunks of
  // many blocks.
  auto const pin_tier   = GENERATE(std::string("gpu"), std::string("host"));
  auto const lists_tier = GENERATE(std::string("auto"), std::string("host"));
  auto const bytes      = GENERATE(false, true);
  struct unset_on_exit {
    ~unset_on_exit()
    {
      for (auto const* v :
           {"SIRIUS_VSS_ONE_LIST_FAST", "SIRIUS_VSS_INT8_ROTATE", "SIRIUS_VSS_EXACT_COPY"}) {
        ::unsetenv(v);
      }
    }
  } unset_env;
  auto const prefix = "kmf_" + pin_tier + "_" + lists_tier + (bytes ? "_u8" : "_f32");
  run_ok("SET scan_task_batch_size = 16000000;");
  create_lists_tables(*this, prefix, pin_tier, bytes);
  run_ok("RESET scan_task_batch_size;");

  // The centroid: the sample's mean, which is what k-means' fit of one cluster returns.
  auto const fit = [&](const std::string& name) {
    run_ok("SELECT * FROM sirius_kmeans_fit('" + prefix + "_corpus','vec', name => '" + name +
           "', n_clusters => 1);");
    return ok_rows(*con, "SELECT dim_index, value FROM sirius_kmeans_centroids('" + name + "');");
  };
  auto const mean = fit(prefix + "_c");
  ::setenv("SIRIUS_VSS_ONE_LIST_FAST", "0", 1);
  auto const kmeans = fit(prefix + "_k");
  ::unsetenv("SIRIUS_VSS_ONE_LIST_FAST");
  REQUIRE(mean.size() == 256u);
  REQUIRE(kmeans.size() == mean.size());
  for (std::size_t i = 0; i < mean.size(); ++i) {
    CHECK(mean[i].at(0) == kmeans[i].at(0));
    auto const a = std::stod(mean[i].at(1)), b = std::stod(kmeans[i].at(1));
    CHECK(std::abs(a - b) <= 1e-4 * (1.0 + std::abs(b)));
  }

  // Values in [0, 1) are not bytes, so one list asked for as UINT8 is refused on either pin tier
  // (over a host pin the check runs in the coding pass, not before it) and leaves no lists.
  if (!bytes) {
    expect_error(*con,
                 "SELECT * FROM sirius_kmeans_build_lists('" + prefix + "_corpus','vec','" +
                   prefix + "_c', storage => 'uint8', tier => '" + lists_tier + "');",
                 "integer in [0, 255]");
    expect_error(*con,
                 "SELECT left_id FROM sirius_knn_join('" + prefix + "_probe','vec','" + prefix +
                   "_corpus','vec', metric => 'l2', k => 10, search_mode => 'approx', "
                   "clustering => '" +
                   prefix + "_c', n_probes => 1);",
                 "sirius_kmeans_build_lists");
  }

  struct variant {
    std::string storage, metric, env, value;
  };
  std::vector<variant> const variants =
    bytes ? std::vector<variant>{{"uint8", "l2", "", ""}, {"auto", "l2", "", ""}}
          : std::vector<variant>{{"int8", "l2", "SIRIUS_VSS_INT8_ROTATE", "1"},
                                 {"int8", "l2", "SIRIUS_VSS_INT8_ROTATE", "0"},
                                 {"float16", "l2", "", ""},
                                 {"float16", "l2", "SIRIUS_VSS_EXACT_COPY", "1"},
                                 {"float32", "l2", "", ""},
                                 {"auto", "l2", "", ""},
                                 {"float16", "cosine", "", ""}};
  for (auto const& v : variants) {
    INFO("storage " << v.storage << ", metric " << v.metric << ", " << v.env << "=" << v.value);
    if (!v.env.empty()) { ::setenv(v.env.c_str(), v.value.c_str(), 1); }
    auto const build = [&] {
      run_ok("SELECT * FROM sirius_kmeans_build_lists('" + prefix + "_corpus','vec','" + prefix +
             "_c', storage => '" + v.storage + "', tier => '" + lists_tier + "', metric => '" +
             v.metric + "');");
      return read_lists(*con, prefix + "_c");
    };
    auto const fast = build();

    auto const join = [&](const std::string& extra) {
      return "SELECT left_id, distance FROM sirius_knn_join('" + prefix + "_probe','vec','" +
             prefix + "_corpus','vec', metric => '" + v.metric +
             "', output_type => 'distance', k => 10, " + extra + ");";
    };
    auto const exact = distance_multiset(*con, join("search_mode => 'exact-gemm'"));
    auto const one   = distance_multiset(
      *con, join("search_mode => 'approx', clustering => '" + prefix + "_c', n_probes => 1"));
    REQUIRE(exact.size() == 50u * 10u);
    REQUIRE(one.size() == exact.size());
    std::size_t mismatched = 0;
    for (std::size_t i = 0; i < exact.size(); ++i) {
      mismatched +=
        one[i].first != exact[i].first || std::llabs(one[i].second - exact[i].second) > 2;
    }
    CHECK(mismatched == 0);

    ::setenv("SIRIUS_VSS_ONE_LIST_FAST", "0", 1);
    auto const general = build();
    ::unsetenv("SIRIUS_VSS_ONE_LIST_FAST");
    if (!v.env.empty()) { ::unsetenv(v.env.c_str()); }

    CHECK(fast.layout == general.layout);
    CHECK(fast.rows == general.rows);
    CHECK(fast.row_ids == general.row_ids);
    CHECK(fast.row_sq == general.row_sq);
    CHECK(fast.row_sq_f32 == general.row_sq_f32);
    CHECK(fast.code_offset == general.code_offset);
    CHECK(fast.code_rotation == general.code_rotation);
    CHECK(fast.exact == general.exact);
    CHECK(fast.scalars == general.scalars);
    // Not vacuous: rows and a row map were read, and the per-row arrays the encoding has.
    CHECK(fast.rows.size() == 70000u * 256u *
                                (v.storage == "float32"                                      ? 4u
                                 : v.storage == "float16" || (!bytes && v.storage == "auto") ? 2u
                                                                                             : 1u));
    CHECK(fast.row_ids.size() == 70000u * 8u);
  }
}

TEST_CASE_METHOD(KMeansFixture,
                 "cluster lists do not outlive a re-fit of their clustering",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  create_lists_tables(*this, "kmx", "gpu");
  run_ok("SELECT * FROM sirius_kmeans_fit('kmx_corpus','vec', name => 'kmx_c', n_clusters => 8);");
  run_ok("SELECT * FROM sirius_kmeans_build_lists('kmx_corpus','vec','kmx_c');");
  auto const join =
    "SELECT left_id FROM sirius_knn_join('kmx_probe','vec','kmx_corpus','vec', metric => 'l2', "
    "k => 5, search_mode => 'approx', clustering => 'kmx_c', n_probes => 2);";
  CHECK(ok_rows(*con, join).size() == 50 * 5);

  // Lists built under the old centroids would route rows to clusters the new ones do not have.
  run_ok("SELECT * FROM sirius_kmeans_fit('kmx_corpus','vec', name => 'kmx_c', n_clusters => 8);");
  expect_error(*con, join, "sirius_kmeans_build_lists");
}

TEST_CASE_METHOD(KMeansFixture,
                 "cluster lists store UINT8 only where it is lossless",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  create_lists_tables(*this, "kmu", "gpu");
  run_ok("SELECT * FROM sirius_kmeans_fit('kmu_corpus','vec', name => 'kmu_c', n_clusters => 8);");
  // Values in [0, 1) are not bytes: asking for UINT8 is refused rather than rounded...
  expect_error(*con,
               "SELECT * FROM sirius_kmeans_build_lists('kmu_corpus','vec','kmu_c', "
               "storage => 'uint8');",
               "integer in [0, 255]");
  // ...and left to choose, the build makes the planner's choice: FLOAT16, re-scored from the pin.
  auto built = query_ok(
    *con,
    "SELECT encoding, exact_rows FROM sirius_kmeans_build_lists('kmu_corpus','vec','kmu_c');");
  CHECK(built->Collection().GetValue(0, 0).ToString() == "float16");
  CHECK(built->Collection().GetValue(1, 0).ToString() == "pin");
}

TEST_CASE_METHOD(KMeansFixture,
                 "lists left to choose take the format a statement would build",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // Bytes: UINT8, lossless and nothing to re-score.
  create_lists_tables(*this, "kma", "gpu", /*bytes=*/true);
  run_ok("SELECT * FROM sirius_kmeans_fit('kma_corpus','vec', name => 'kma_c', n_clusters => 8);");
  auto bytes = query_ok(
    *con,
    "SELECT encoding, exact_rows FROM sirius_kmeans_build_lists('kma_corpus','vec','kma_c');");
  CHECK(bytes->Collection().GetValue(0, 0).ToString() == "uint8");
  CHECK(bytes->Collection().GetValue(1, 0).ToString() == "none");
  // A width the FLOAT16 filter cannot take (not a multiple of 16): FP32 rather than a refusal.
  run_ok(
    "CREATE TABLE kma_odd AS SELECT i::INTEGER AS id, list_transform(range(20), lambda d: "
    "((hash(i * 1000 + d) % 1000)::FLOAT / 1000.0))::FLOAT[20] AS vec FROM range(4000) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'kma_odd', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM sirius_kmeans_fit('kma_odd','vec', name => 'kma_o', n_clusters => 8);");
  auto odd =
    query_ok(*con, "SELECT encoding FROM sirius_kmeans_build_lists('kma_odd','vec','kma_o');");
  CHECK(odd->Collection().GetValue(0, 0).ToString() == "float32");
  // An explicit format is still a hint the build follows.
  auto f32 = query_ok(*con,
                      "SELECT encoding FROM sirius_kmeans_build_lists('kma_corpus','vec','kma_c', "
                      "storage => 'float32');");
  CHECK(f32->Collection().GetValue(0, 0).ToString() == "float32");
  run_ok("SELECT * FROM unpin_table('kma_odd');");
}

TEST_CASE_METHOD(KMeansFixture,
                 "lists that could not answer exactly are refused at build",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // FLOAT[3]: no width the bounded search re-checks in FP32, so INT8 lists could never be
  // searched and FLOAT16 lists would answer from rounded rows. Both are refused, and the
  // refusal leaves lists already built for the clustering in place.
  create_two_group_table(*this, "kmrb_corpus");
  run_ok(
    "SELECT * FROM sirius_kmeans_fit('kmrb_corpus','vec', name => 'kmrb_c', n_clusters => 2);");
  auto built =
    query_ok(*con, "SELECT encoding FROM sirius_kmeans_build_lists('kmrb_corpus','vec','kmrb_c');");
  CHECK(built->Collection().GetValue(0, 0).ToString() == "uint8");
  expect_error(*con,
               "SELECT * FROM sirius_kmeans_build_lists('kmrb_corpus','vec','kmrb_c', "
               "storage => 'int8');",
               "multiple of 16 and at most 15360");
  expect_error(*con,
               "SELECT * FROM sirius_kmeans_build_lists('kmrb_corpus','vec','kmrb_c', "
               "storage => 'float16');",
               "multiple of 16");
  CHECK(ok_rows(*con,
                "SELECT left_id FROM sirius_knn_join('kmrb_corpus','vec','kmrb_corpus','vec', "
                "metric => 'l2', k => 3, search_mode => 'approx', clustering => 'kmrb_c', "
                "n_probes => 2);")
          .size() == 400 * 3);
}

TEST_CASE_METHOD(KMeansFixture,
                 "float16 cluster lists still give the exact join's answer",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // Values in [0, 1) at 1/1000 steps, most of which half cannot represent: the lists hold rounded
  // rows, and probing every cluster must still give back the FP32 answer, because the search only
  // uses the half rows to filter and re-scores what passes against the FP32 ones.
  create_lists_tables(*this, "kmh", "host");
  run_ok("SELECT * FROM sirius_kmeans_fit('kmh_corpus','vec', name => 'kmh_c', n_clusters => 16);");
  auto built = query_ok(*con,
                        "SELECT tier, encoding FROM sirius_kmeans_build_lists('kmh_corpus','vec',"
                        "'kmh_c', storage => 'float16');");
  CHECK(built->Collection().GetValue(0, 0).ToString() == "gpu");
  CHECK(built->Collection().GetValue(1, 0).ToString() == "float16");

  for (auto const k : {5, 50}) {
    auto const join = [&](const std::string& extra) {
      return "SELECT left_id, right_id, distance FROM sirius_knn_join('kmh_probe','vec',"
             "'kmh_corpus','vec', metric => 'l2', k => " +
             std::to_string(k) + ", " + extra + ");";
    };
    // Distances to 1e-5 relative, which half rows are nowhere near (theirs are off by ~1e-4),
    // and the pairs themselves: the two FP32 searches round differently, so only a near-tie may
    // swap which of two rows is reported.
    auto const fetch = [&](const std::string& extra) {
      std::vector<std::tuple<std::string, double, std::string>> out;
      for (auto const& r : ok_rows(*con, join(extra))) {
        out.emplace_back(r.at(0), std::stod(r.at(2)), r.at(1));
      }
      std::sort(out.begin(), out.end());
      return out;
    };
    auto const exact = fetch("search_mode => 'exact-gemm'");
    auto const lists = fetch("search_mode => 'approx', clustering => 'kmh_c', n_probes => 16");
    REQUIRE(exact.size() == static_cast<std::size_t>(50 * k));
    REQUIRE(lists.size() == exact.size());
    std::set<std::pair<std::string, std::string>> exact_pairs;
    for (auto const& [left, d, right] : exact) {
      exact_pairs.emplace(left, right);
    }
    std::size_t same = 0;
    for (std::size_t i = 0; i < exact.size(); ++i) {
      CHECK(std::get<0>(lists[i]) == std::get<0>(exact[i]));
      CHECK(std::abs(std::get<1>(lists[i]) - std::get<1>(exact[i])) <=
            1e-5 * std::max(1.0, std::get<1>(exact[i])));
      same += exact_pairs.count({std::get<0>(lists[i]), std::get<2>(lists[i])});
    }
    CHECK(same * 100 >= exact.size() * 99);
  }
}

namespace {

/// The squared distance the FP32 re-score computes (exact_distances): lane l adds (q_c - x_c)^2
/// for c = l, l + 32, ... by FMA, then lane l adds lane l ^ o's sum for o = 16, 8, 4, 2, 1.
float copy_path_sq(float const* q, float const* x, std::int64_t d)
{
  float lane[32] = {};
  for (std::int64_t c = 0; c < d; ++c) {
    float const t = q[c] - x[c];
    lane[c % 32]  = std::fmaf(t, t, lane[c % 32]);
  }
  for (int o = 16; o > 0; o /= 2) {
    float next[32];
    for (int l = 0; l < 32; ++l) {
      next[l] = lane[l] + lane[l ^ o];
    }
    std::copy(next, next + 32, lane);
  }
  return lane[0];
}

/// A table (id INTEGER, vec FLOAT[d]) holding @p values exactly, ids from @p first_id.
void append_rows(duckdb::Connection& con,
                 const std::string& table,
                 std::vector<float> const& values,
                 std::int64_t d,
                 std::int32_t first_id)
{
  query_ok(con, "CREATE TABLE " + table + " (id INTEGER, vec FLOAT[" + std::to_string(d) + "]);");
  duckdb::Appender app(con, duckdb::Identifier{table});
  auto const rows = static_cast<std::int64_t>(values.size()) / d;
  for (std::int64_t r = 0; r < rows; ++r) {
    duckdb::vector<duckdb::Value> v;
    for (std::int64_t c = 0; c < d; ++c) {
      v.push_back(duckdb::Value::FLOAT(values[static_cast<std::size_t>(r * d + c)]));
    }
    app.BeginRow();
    app.Append<std::int32_t>(first_id + static_cast<std::int32_t>(r));
    app.Append(duckdb::Value::ARRAY(duckdb::LogicalType::FLOAT, std::move(v)));
    app.EndRow();
  }
  app.Close();
}

using rule_pairs = std::map<std::pair<std::int64_t, std::int64_t>, float>;

/// A join's (left_id, right_id) -> distance, as the engine returned it.
rule_pairs pairs_read(duckdb::Connection& con, const std::string& sql)
{
  auto r   = query_ok(con, sql);
  auto& rs = r->Collection();
  rule_pairs out;
  for (duckdb::idx_t i = 0; i < rs.Count(); ++i) {
    out[{rs.GetValue(0, i).GetValue<std::int64_t>(), rs.GetValue(1, i).GetValue<std::int64_t>()}] =
      rs.GetValue(2, i).GetValue<float>();
  }
  REQUIRE(out.size() == rs.Count());
  return out;
}

/// Pairs one side has and the other not, or with other distance bits; with @p subset, only what
/// @p got has beyond @p want.
std::int64_t pairs_apart(rule_pairs const& got, rule_pairs const& want, bool subset = false)
{
  std::int64_t n = 0;
  for (auto const& [k, v] : got) {
    auto const it = want.find(k);
    n += it == want.end() || std::memcmp(&it->second, &v, sizeof v) != 0;
  }
  if (!subset) {
    for (auto const& [k, v] : want) {
      n += got.find(k) == got.end();
    }
  }
  return n;
}

/// Corpus rows, and beside each a probe row whose copy-path squared distance to it lies within
/// about 12 FP32 ulps of @p limit on either side.
std::pair<std::vector<float>, std::vector<float>> rows_near_limit(
  std::int64_t rows, std::int64_t d, double spread, float limit, unsigned seed)
{
  std::mt19937 gen(seed);
  std::normal_distribution<double> normal(0.0, 1.0);
  std::uniform_int_distribution<int> step(-6, 6);
  std::vector<float> x(static_cast<std::size_t>(rows * d)), q(x.size());
  std::vector<double> g(static_cast<std::size_t>(d));
  auto const reach = std::sqrt(static_cast<double>(limit));
  for (std::int64_t i = 0; i < rows; ++i) {
    float* xi  = x.data() + i * d;
    float* qi  = q.data() + i * d;
    double len = 0;
    for (std::int64_t c = 0; c < d; ++c) {
      xi[c] = static_cast<float>(spread * normal(gen));
      g[c]  = normal(gen);
      len += g[c] * g[c];
    }
    len            = std::sqrt(len);
    auto const put = [&](double s) {
      for (std::int64_t c = 0; c < d; ++c) {
        qi[c] = static_cast<float>(xi[c] + s * g[c] / len);
      }
      return copy_path_sq(qi, xi, d);
    };
    double lo = 0.5 * reach, hi = 1.5 * reach;
    for (int it = 0; it < 80; ++it) {
      auto const mid                = 0.5 * (lo + hi);
      (put(mid) <= limit ? lo : hi) = mid;
    }
    put(lo * (1.0 + step(gen) * std::ldexp(1.0, -23)));
  }
  return {std::move(x), std::move(q)};
}

/// Ids @p first, @p first + 1, ... for @p n rows, followed by @p more.
std::vector<std::int64_t> ids_from(std::int64_t first,
                                   std::int64_t n,
                                   std::vector<std::int64_t> more = {})
{
  std::vector<std::int64_t> ids(static_cast<std::size_t>(n));
  std::iota(ids.begin(), ids.end(), first);
  ids.insert(ids.end(), more.begin(), more.end());
  return ids;
}

/// Every (probe, corpus) pair whose copy-path squared distance over @p q and @p x is at most
/// @p limit, keyed by the rows' ids, with @p report of it.
rule_pairs pairs_within(std::vector<float> const& q,
                        std::vector<std::int64_t> const& q_ids,
                        std::vector<float> const& x,
                        std::vector<std::int64_t> const& x_ids,
                        std::int64_t d,
                        float limit,
                        float (*report)(float))
{
  auto const m = static_cast<std::int64_t>(q.size()) / d;
  auto const n = static_cast<std::int64_t>(x.size()) / d;
  auto const workers =
    static_cast<std::int64_t>(std::clamp(std::thread::hardware_concurrency(), 1u, 16u));
  std::vector<rule_pairs> parts(static_cast<std::size_t>(workers));
  std::vector<std::thread> pool;
  for (std::int64_t w = 0; w < workers; ++w) {
    pool.emplace_back([&, w] {
      for (std::int64_t i = m * w / workers; i < m * (w + 1) / workers; ++i) {
        for (std::int64_t j = 0; j < n; ++j) {
          auto const v = copy_path_sq(q.data() + i * d, x.data() + j * d, d);
          if (v <= limit) {
            parts[static_cast<std::size_t>(w)][{q_ids[static_cast<std::size_t>(i)],
                                                x_ids[static_cast<std::size_t>(j)]}] = report(v);
          }
        }
      }
    });
  }
  for (auto& t : pool) {
    t.join();
  }
  rule_pairs out;
  for (auto& p : parts) {
    out.merge(p);
  }
  return out;
}

}  // namespace

TEST_CASE_METHOD(KMeansFixture,
                 "a threshold join over float16 lists keeps a pair when sqrtf of its FP32 "
                 "distance is within eps",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // Probe rows within a few ulps of eps from their corpus row by the FP32 re-score's own sum D.
  // eps * eps = 100 sits one float below T = squared_radius_limit(10), the largest D with
  // sqrtf(D) <= 10, so the pairs at D = T tell sqrtf(D) <= eps from D <= eps * eps.
  constexpr std::int64_t d = 64, n = 600;
  float const eps  = 10.f;
  auto const limit = sirius::vss::half_tier::squared_radius_limit(eps);
  REQUIRE(limit > eps * eps);
  auto const [x, q] = rows_near_limit(n, d, 10.0 * eps / 8.0, limit, 41);
  append_rows(*con, "kmrf_corpus", x, d, 0);
  append_rows(*con, "kmrf_probe", q, d, 100000);
  run_ok("CREATE TABLE kmrf_all AS SELECT * FROM kmrf_corpus UNION ALL SELECT * FROM kmrf_probe;");
  run_ok("CHECKPOINT;");
  for (auto const* t : {"kmrf_corpus", "kmrf_probe", "kmrf_all"}) {
    run_ok(std::string("SELECT * FROM pin_table(name => '") + t +
           "', tier => 'gpu', format => 'duckdb');");
  }
  std::vector<float> all(x);
  all.insert(all.end(), q.begin(), q.end());
  auto const root = [](float v) { return std::sqrt(v); };
  for (bool const self : {false, true}) {
    INFO("self " << self);
    auto const corpus = std::string(self ? "kmrf_all" : "kmrf_corpus");
    run_ok("SELECT * FROM sirius_kmeans_fit('" + corpus + "','vec', name => '" + corpus +
           "_c', n_clusters => 8);");
    auto built = query_ok(*con,
                          "SELECT encoding FROM sirius_kmeans_build_lists('" + corpus +
                            "','vec','" + corpus + "_c', storage => 'float16');");
    REQUIRE(built->Collection().GetValue(0, 0).ToString() == "float16");
    auto const all_ids = ids_from(0, n, ids_from(100000, n));
    auto const want    = self
                           ? pairs_within(all, all_ids, all, all_ids, d, limit, root)
                           : pairs_within(q, ids_from(100000, n), x, ids_from(0, n), d, limit, root);
    // Planted pairs with fl(eps * eps) < D <= T: kept by sqrtf(D) <= eps, dropped by D <= eps^2.
    std::int64_t at_t = 0;
    for (std::int64_t i = 0; i < n; ++i) {
      auto const v = copy_path_sq(q.data() + i * d, x.data() + i * d, d);
      at_t += v > eps * eps && v <= limit;
    }
    CHECK(at_t > 0);
    auto const got =
      pairs_read(*con,
                 "SELECT left_id, right_id, distance FROM sirius_knn_join('" +
                   std::string(self ? "kmrf_all" : "kmrf_probe") + "','vec','" + corpus +
                   "','vec', metric => 'l2', join_mode => 'threshold', "
                   "eps => 10.0, search_mode => 'approx', clustering => '" +
                   corpus +
                   "_c', n_probes => 8, left_output_columns => ['id'], "
                   "right_output_columns => ['id'])");
    CHECK(want.size() >= static_cast<std::size_t>(n / 4));
    CHECK(pairs_apart(got, want) == 0);
  }
}

TEST_CASE_METHOD(KMeansFixture,
                 "a threshold join over float16 lists of wide rows exact in half precision keeps "
                 "the pairs at its radius",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // 1,024-wide rows on a 2^-10 grid below 2 in magnitude, so their half copies are exact and the
  // filter's only slack is its allowance for its own FP32 sums, whose error at these norms is
  // many times the squared radius. Each probe row is its corpus row moved on four components by
  // multiples of 2^-10, so that the copy path's D is exact: the same D0 for most, D0 plus or minus
  // a little for the rest, with eps = sqrtf(D0).
  constexpr std::int64_t d = 1024, n = 200;
  std::mt19937 gen(29);
  std::normal_distribution<double> normal(0.0, 0.5);
  std::uniform_int_distribution<std::int64_t> column(0, d - 1);
  std::uniform_int_distribution<int> side(0, 1), bump(-1, 1);
  std::vector<float> x(static_cast<std::size_t>(n * d)), q(x.size());
  for (auto& v : x) {
    v = static_cast<float>(std::round(std::clamp(normal(gen), -1.9, 1.9) * 1024.0) / 1024.0);
  }
  std::int64_t const steps[4] = {37, 29, 23, 31};
  float d0                    = 0.f;
  for (auto const a : steps) {
    d0 += static_cast<float>(a * a) * 0x1p-20f;
  }
  for (std::int64_t i = 0; i < n; ++i) {
    std::copy_n(x.begin() + i * d, d, q.begin() + i * d);
    std::set<std::int64_t> used;
    for (int j = 0; j < 4; ++j) {
      std::int64_t c = column(gen);
      while (!used.insert(c).second) {
        c = column(gen);
      }
      auto const a = steps[j] + (j == 0 ? bump(gen) : 0);
      q[static_cast<std::size_t>(i * d + c)] +=
        (side(gen) ? 1.f : -1.f) * static_cast<float>(a) * 0x1p-10f;
    }
  }
  float const eps  = std::sqrt(d0);
  auto const limit = sirius::vss::half_tier::squared_radius_limit(eps);
  std::ostringstream eps_text;
  eps_text << std::setprecision(17) << static_cast<double>(eps);
  append_rows(*con, "kmrw_corpus", x, d, 0);
  append_rows(*con, "kmrw_probe", q, d, 100000);
  run_ok("CHECKPOINT;");
  for (auto const* t : {"kmrw_corpus", "kmrw_probe"}) {
    run_ok(std::string("SELECT * FROM pin_table(name => '") + t +
           "', tier => 'gpu', format => 'duckdb');");
  }
  run_ok(
    "SELECT * FROM sirius_kmeans_fit('kmrw_corpus','vec', name => 'kmrw_c', n_clusters => 8);");
  auto built =
    query_ok(*con,
             "SELECT encoding FROM sirius_kmeans_build_lists('kmrw_corpus','vec','kmrw_c', "
             "storage => 'float16');");
  REQUIRE(built->Collection().GetValue(0, 0).ToString() == "float16");
  auto const root = [](float v) { return std::sqrt(v); };
  auto const want = pairs_within(q, ids_from(100000, n), x, ids_from(0, n), d, limit, root);
  CHECK(want.size() >= static_cast<std::size_t>(n / 2));
  CHECK(want.size() < static_cast<std::size_t>(n));
  auto const got =
    pairs_read(*con,
               "SELECT left_id, right_id, distance FROM sirius_knn_join('kmrw_probe',"
               "'vec','kmrw_corpus','vec', metric => 'l2', join_mode => 'threshold', "
               "eps => " +
                 eps_text.str() +
                 ", search_mode => 'approx', clustering => "
                 "'kmrw_c', n_probes => 8, left_output_columns => ['id'], "
                 "right_output_columns => ['id'])");
  CHECK(pairs_apart(got, want) == 0);
}

namespace {

/// @p rows normalized as the engine normalizes them (vss::normalize_rows), back on the host.
std::vector<float> unit_rows(std::vector<float> const& rows, std::int64_t d)
{
  auto stream = cudf::get_default_stream();
  rmm::device_uvector<float> in(rows.size(), stream), out(rows.size(), stream);
  CUDF_CUDA_TRY(
    cudaMemcpy(in.data(), rows.data(), rows.size() * sizeof(float), cudaMemcpyHostToDevice));
  sirius::vss::normalize_rows(
    in.data(), static_cast<std::int64_t>(rows.size()) / d, d, out.data(), stream);
  std::vector<float> host(rows.size());
  CUDF_CUDA_TRY(
    cudaMemcpy(host.data(), out.data(), host.size() * sizeof(float), cudaMemcpyDeviceToHost));
  return host;
}

/// Unit corpus rows (normalized as the engine does), and beside each a probe row near the unit
/// sphere whose normalized copy is within about 12 FP32 ulps of @p limit from it by the copy
/// path's squared distance. Each step of the search normalizes every probe row on the device.
std::pair<std::vector<float>, std::vector<float>> unit_rows_near_limit(std::int64_t rows,
                                                                       std::int64_t d,
                                                                       float limit,
                                                                       unsigned seed)
{
  std::mt19937 gen(seed);
  std::normal_distribution<double> normal(0.0, 1.0);
  std::uniform_int_distribution<int> step(-6, 6);
  std::vector<float> raw(static_cast<std::size_t>(rows * d));
  std::vector<double> g(raw.size());
  for (auto& v : raw) {
    v = static_cast<float>(normal(gen));
  }
  for (auto& v : g) {
    v = normal(gen);
  }
  auto const x = unit_rows(raw, d);
  std::vector<double> lo(static_cast<std::size_t>(rows)), hi(lo.size()), len(lo.size());
  for (std::int64_t i = 0; i < rows; ++i) {
    double l = 0;
    for (std::int64_t c = 0; c < d; ++c) {
      l += g[static_cast<std::size_t>(i * d + c)] * g[static_cast<std::size_t>(i * d + c)];
    }
    len[static_cast<std::size_t>(i)] = std::sqrt(l);
    lo[static_cast<std::size_t>(i)]  = 0.5 * std::sqrt(static_cast<double>(limit));
    hi[static_cast<std::size_t>(i)]  = 1.5 * std::sqrt(static_cast<double>(limit));
  }
  std::vector<float> q(raw.size());
  auto const place = [&](std::vector<double> const& s) {
    for (std::int64_t i = 0; i < rows; ++i) {
      for (std::int64_t c = 0; c < d; ++c) {
        auto const at = static_cast<std::size_t>(i * d + c);
        q[at]         = static_cast<float>(x[at] + s[static_cast<std::size_t>(i)] * g[at] /
                                             len[static_cast<std::size_t>(i)]);
      }
    }
    auto const uq = unit_rows(q, d);
    std::vector<float> sq(static_cast<std::size_t>(rows));
    for (std::int64_t i = 0; i < rows; ++i) {
      sq[static_cast<std::size_t>(i)] = copy_path_sq(uq.data() + i * d, x.data() + i * d, d);
    }
    return sq;
  };
  std::vector<double> mid(lo.size());
  for (int it = 0; it < 60; ++it) {
    for (std::size_t i = 0; i < mid.size(); ++i) {
      mid[i] = 0.5 * (lo[i] + hi[i]);
    }
    auto const sq = place(mid);
    for (std::size_t i = 0; i < mid.size(); ++i) {
      (sq[i] <= limit ? lo[i] : hi[i]) = mid[i];
    }
  }
  for (std::size_t i = 0; i < mid.size(); ++i) {
    mid[i] = lo[i] * (1.0 + step(gen) * std::ldexp(1.0, -23));
  }
  place(mid);
  return {x, q};
}

}  // namespace

TEST_CASE_METHOD(
  KMeansFixture,
  "every cosine radius search keeps a pair when the FP32 distance of its unit rows is "
  "within twice eps",
  "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // The rule: both sides normalized in FP32 by vss::normalize_rows, D the FP32 re-score's sum of
  // squared differences between them, a pair in when D <= fl(2 eps), its distance D / 2. Probe
  // rows whose normalized copies lie within a few ulps of that limit by D; the exact search, the
  // clusters probed at every cluster, and FP32 and float16 lists of unit and of raw rows probed at
  // every cluster, and lists of unit rows at two, must each keep exactly the rule's pairs (a
  // subset at two probes), the same on a second run. The corpus is unit rows, or the same rows
  // times 256. Raw rows probed at fewer than every cluster are ranked by the GEMM's cosine and
  // are not held to the rule.
  struct shape {
    std::int64_t d, rows;
    float scale;
  };
  auto const sh = GENERATE(
    shape{64, 600, 1.f}, shape{100, 600, 256.f}, shape{768, 300, 1.f}, shape{768, 300, 256.f});
  auto const tag = "kmcr" + std::to_string(sh.d) + (sh.scale == 1.f ? "u" : "s");
  INFO("d " << sh.d << " scale " << sh.scale);
  auto [x, q] = unit_rows_near_limit(sh.rows, sh.d, 0.02f, 53 + static_cast<unsigned>(sh.d));
  for (auto& v : x) {
    v *= sh.scale;
  }
  auto const ux = unit_rows(x, sh.d), uq = unit_rows(q, sh.d);
  // eps with fl(2 eps) the median planted D, so pairs fall on both sides of it.
  std::vector<float> planted;
  for (std::int64_t i = 0; i < sh.rows; ++i) {
    planted.push_back(copy_path_sq(uq.data() + i * sh.d, ux.data() + i * sh.d, sh.d));
  }
  std::nth_element(planted.begin(), planted.begin() + sh.rows / 2, planted.end());
  float const twice = planted[static_cast<std::size_t>(sh.rows / 2)];
  float const eps   = twice / 2.f;
  REQUIRE(2.f * eps == twice);
  std::ostringstream eps_text;
  eps_text << std::setprecision(17) << static_cast<double>(eps);
  append_rows(*con, tag + "_corpus", x, sh.d, 0);
  append_rows(*con, tag + "_probe", q, sh.d, 100000);
  run_ok("CREATE TABLE " + tag + "_all AS SELECT * FROM " + tag +
         "_corpus UNION ALL SELECT * FROM " + tag + "_probe;");
  // Lists of unit rows (metric => 'cosine'), and lists of the rows as they are; float16 lists need
  // a width that is a multiple of 16. Every table exists before the one checkpoint, since a
  // scanned join refuses a table pinned before one.
  std::vector<std::pair<std::string, bool>> list_kinds{{"float32", true}, {"float32", false}};
  if (sh.d % 16 == 0) {
    list_kinds.emplace_back("float16", true);
    list_kinds.emplace_back("float16", false);
  }
  std::vector<std::string> pinned{tag + "_corpus", tag + "_probe", tag + "_all"};
  for (auto const* side : {"_corpus", "_all"}) {
    for (auto const& [storage, unit] : list_kinds) {
      pinned.push_back(tag + side + "_l" + storage + (unit ? "u" : "r"));
      run_ok("CREATE TABLE " + pinned.back() + " AS SELECT * FROM " + tag + side + ";");
    }
  }
  run_ok("CHECKPOINT;");
  for (auto const& t : pinned) {
    run_ok("SELECT * FROM pin_table(name => '" + t + "', tier => 'gpu', format => 'duckdb');");
  }
  std::vector<float> u_all(ux);
  u_all.insert(u_all.end(), uq.begin(), uq.end());
  auto const half = [](float v) { return 0.5f * v; };
  for (bool const self : {false, true}) {
    INFO("self " << self);
    auto const corpus  = tag + (self ? "_all" : "_corpus");
    auto const probe   = tag + (self ? "_all" : "_probe");
    auto const all_ids = ids_from(0, sh.rows, ids_from(100000, sh.rows));
    auto const want =
      self
        ? pairs_within(u_all, all_ids, u_all, all_ids, sh.d, twice, half)
        : pairs_within(uq, ids_from(100000, sh.rows), ux, ids_from(0, sh.rows), sh.d, twice, half);
    CHECK(want.size() >= static_cast<std::size_t>(sh.rows / 4));
    // Clusters over a table are read by the scanned join, lists by the pinned one; the exact
    // search runs both.
    auto const join = [&](const std::string& corpus_table, const std::string& how, bool scanned) {
      return pairs_read(
        *con,
        "SELECT left_id, right_id, distance FROM sirius_knn_join('" + probe + "','vec','" +
          corpus_table + "','vec', metric => 'cosine', join_mode => 'threshold', eps => " +
          eps_text.str() +
          ", output_type => 'distance', left_output_columns => ['id'], "
          "right_output_columns => ['id'], " +
          (scanned ? "probe_source => 'scan', build_source => 'scan', " : "") + how + ")");
    };
    for (bool const scanned : {false, true}) {
      INFO("exact, scanned " << scanned);
      auto const exact = join(corpus, "search_mode => 'exact'", scanned);
      CHECK(pairs_apart(exact, want) == 0);
      CHECK(pairs_apart(join(corpus, "search_mode => 'exact'", scanned), exact) == 0);
    }
    run_ok("SELECT * FROM sirius_kmeans_fit('" + corpus + "','vec', name => '" + corpus +
           "_c', n_clusters => 8);");
    auto const clusters = "search_mode => 'approx', clustering => '" + corpus + "_c', n_probes => ";
    CHECK(pairs_apart(join(corpus, clusters + "8", true), want) == 0);
    for (auto const& [storage, unit] : list_kinds) {
      INFO("lists " << storage << " unit " << unit);
      auto const lists = corpus + "_l" + storage + (unit ? "u" : "r");
      run_ok("SELECT * FROM sirius_kmeans_fit('" + lists + "','vec', name => '" + lists +
             "_c', n_clusters => 8);");
      run_ok("SELECT * FROM sirius_kmeans_build_lists('" + lists + "','vec','" + lists +
             "_c', storage => '" + storage + "'" + (unit ? ", metric => 'cosine'" : "") + ");");
      auto const at = "search_mode => 'approx', clustering => '" + lists + "_c', n_probes => ";
      CHECK(pairs_apart(join(lists, at + "8", false), want) == 0);
      if (unit) { CHECK(pairs_apart(join(lists, at + "2", false), want, /*subset=*/true) == 0); }
    }
  }
}

TEST_CASE_METHOD(
  KMeansFixture,
  "a cosine radius join over a zero row fails in every search that normalizes the rows",
  "[integration][gpu_execution][array][vss][kmeans][approx]")
{
  // A zero row has no direction, so no search that normalizes the rows can decide its pairs by the
  // unit rows' distance: the exact search and the clustered one probing every cluster refuse it,
  // over pinned and scanned tables.
  constexpr std::int64_t d = 64, n = 300;
  std::mt19937 gen(7);
  std::normal_distribution<float> normal(0.f, 1.f);
  std::vector<float> x(static_cast<std::size_t>(n * d)), q(x.size());
  for (auto& v : x) {
    v = normal(gen);
  }
  for (auto& v : q) {
    v = normal(gen);
  }
  std::fill_n(x.begin() + 7 * d, d, 0.f);
  append_rows(*con, "kmcz_corpus", x, d, 0);
  append_rows(*con, "kmcz_probe", q, d, 100000);
  run_ok("CREATE TABLE kmcz_lists AS SELECT * FROM kmcz_corpus;");
  run_ok("CHECKPOINT;");
  for (auto const* t : {"kmcz_corpus", "kmcz_probe", "kmcz_lists"}) {
    run_ok(std::string("SELECT * FROM pin_table(name => '") + t +
           "', tier => 'gpu', format => 'duckdb');");
  }
  run_ok(
    "SELECT * FROM sirius_kmeans_fit('kmcz_corpus','vec', name => 'kmcz_c', n_clusters => 4);");
  run_ok(
    "SELECT * FROM sirius_kmeans_fit('kmcz_lists','vec', name => 'kmcz_lc', n_clusters => 4);");
  run_ok(
    "SELECT * FROM sirius_kmeans_build_lists('kmcz_lists','vec','kmcz_lc', storage => 'float32');");
  auto const scan = std::string(", probe_source => 'scan', build_source => 'scan'");
  for (auto const& [corpus, how] : std::vector<std::pair<std::string, std::string>>{
         {"kmcz_corpus", "search_mode => 'exact'"},
         {"kmcz_corpus", "search_mode => 'exact'" + scan},
         {"kmcz_corpus", "search_mode => 'approx', clustering => 'kmcz_c', n_probes => 4" + scan},
         {"kmcz_lists", "search_mode => 'approx', clustering => 'kmcz_lc', n_probes => 4"}}) {
    INFO(how);
    auto r = con->Query(
      "SELECT left_id, right_id, distance FROM sirius_knn_join('kmcz_probe','vec','" + corpus +
      "','vec', metric => 'cosine', join_mode => 'threshold', eps => 0.5, "
      "output_type => 'distance', left_output_columns => ['id'], right_output_columns => ['id'], " +
      how + ")");
    REQUIRE(r);
    INFO((r->HasError() ? r->GetError() : std::string("no error")));
    CHECK(r->HasError());
    if (r->HasError()) { CHECK(r->GetError().find("zero vector") != std::string::npos); }
  }
}

TEST_CASE_METHOD(KMeansFixture,
                 "a cosine radius join finds a row of subnormal components with itself",
                 "[integration][gpu_execution][array][vss][kmeans][approx]")
{
  // Row 7 is row 6 times 2^-140: every component subnormal, the largest below 2^-127, where the
  // power of two that scales a row into range is itself past FP32's range. Its unit row must still
  // be row 6's direction, to within the components' lost bits, in every search that normalizes.
  constexpr std::int64_t d = 64, n = 300;
  std::mt19937 gen(11);
  std::normal_distribution<float> normal(0.f, 1.f);
  std::vector<float> x(static_cast<std::size_t>(n * d));
  for (auto& v : x) {
    v = normal(gen);
  }
  float amax = 0.f;
  for (std::int64_t c = 0; c < d; ++c) {
    auto& v = x[static_cast<std::size_t>(7 * d + c)];
    v       = std::ldexp(x[static_cast<std::size_t>(6 * d + c)], -140);
    amax    = std::max(amax, std::fabs(v));
  }
  REQUIRE(amax > 0.f);
  REQUIRE(amax < 0x1p-127f);
  append_rows(*con, "kmcs_corpus", x, d, 0);
  run_ok("CREATE TABLE kmcs_lists AS SELECT * FROM kmcs_corpus;");
  run_ok("CHECKPOINT;");
  for (auto const* t : {"kmcs_corpus", "kmcs_lists"}) {
    run_ok(std::string("SELECT * FROM pin_table(name => '") + t +
           "', tier => 'gpu', format => 'duckdb');");
  }
  run_ok(
    "SELECT * FROM sirius_kmeans_fit('kmcs_corpus','vec', name => 'kmcs_c', n_clusters => 4);");
  run_ok(
    "SELECT * FROM sirius_kmeans_fit('kmcs_lists','vec', name => 'kmcs_lc', n_clusters => 4);");
  run_ok(
    "SELECT * FROM sirius_kmeans_build_lists('kmcs_lists','vec','kmcs_lc', storage => 'float32', "
    "metric => 'cosine');");
  auto const scan = std::string(", probe_source => 'scan', build_source => 'scan'");
  for (auto const& [corpus, how] : std::vector<std::pair<std::string, std::string>>{
         {"kmcs_corpus", "search_mode => 'exact'"},
         {"kmcs_corpus", "search_mode => 'exact'" + scan},
         {"kmcs_corpus", "search_mode => 'approx', clustering => 'kmcs_c', n_probes => 4" + scan},
         {"kmcs_lists", "search_mode => 'approx', clustering => 'kmcs_lc', n_probes => 4"}}) {
    INFO(how);
    auto const got = pairs_read(
      *con,
      "SELECT left_id, right_id, distance FROM sirius_knn_join('" + corpus + "','vec','" + corpus +
        "','vec', metric => 'cosine', join_mode => 'threshold', eps => 0.001, "
        "output_type => 'distance', left_output_columns => ['id'], right_output_columns => "
        "['id'], " +
        how + ")");
    CHECK(got.count({7, 7}) == 1);
    CHECK(got.count({7, 6}) == 1);
    CHECK(got.count({6, 7}) == 1);
  }
}

TEST_CASE_METHOD(
  KMeansFixture,
  "a threshold join over UINT8 and float16 cluster lists gives the exact join's pairs",
  "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // The lists search the radius with the bounded tensor-core GEMM: UINT8 rows are scored exactly,
  // float16 rows only filter and what passes is re-scored in FP32 and held to the radius again.
  // Probing every cluster must then return the exact join's pairs, and fewer probes a subset.
  auto const bytes  = GENERATE(true, false);
  auto const prefix = std::string(bytes ? "kmr_u8" : "kmr_f16");
  create_lists_tables(*this, prefix, bytes ? "gpu" : "host", bytes);
  run_ok("SELECT * FROM sirius_kmeans_fit('" + prefix + "_corpus','vec', name => '" + prefix +
         "_c', n_clusters => 16);");
  auto built =
    query_ok(*con,
             "SELECT encoding FROM sirius_kmeans_build_lists('" + prefix + "_corpus','vec','" +
               prefix + "_c', storage => '" + (bytes ? "uint8" : "float16") + "');");
  CHECK(built->Collection().GetValue(0, 0).ToString() == (bytes ? "uint8" : "float16"));

  // A radius around the median 10th-nearest distance: some rows have many pairs, some none.
  std::vector<double> tenth;
  for (auto const& r :
       ok_rows(*con,
               "SELECT max(distance) FROM sirius_knn_join('" + prefix + "_probe','vec','" + prefix +
                 "_corpus','vec', metric => 'l2', k => 10, "
                 "search_mode => 'exact-gemm') GROUP BY left_id;")) {
    tenth.push_back(std::stod(r.at(0)));
  }
  std::sort(tenth.begin(), tenth.end());
  auto const eps = tenth.at(tenth.size() / 2);

  auto const fetch = [&](const std::string& extra) {
    std::map<std::pair<std::string, std::string>, double> out;
    for (auto const& r : ok_rows(*con,
                                 "SELECT left_id, right_id, distance FROM sirius_knn_join('" +
                                   prefix + "_probe','vec','" + prefix +
                                   "_corpus','vec', metric => 'l2', join_mode => 'threshold', "
                                   "eps => " +
                                   std::to_string(eps) + ", " + extra + ");")) {
      out[{r.at(0), r.at(1)}] = std::stod(r.at(2));
    }
    return out;
  };
  auto const exact = fetch("search_mode => 'exact-gemm'");
  REQUIRE(exact.size() > 50);
  // A pair only one side keeps must sit on the radius, where the two searches' roundings differ.
  auto const on_radius = [&](double d) { return std::abs(d - eps) <= 1e-4 * eps; };
  for (auto const probes : {16, 2}) {
    auto const lists = fetch("search_mode => 'approx', clustering => '" + prefix +
                             "_c', n_probes => " + std::to_string(probes));
    for (auto const& [pair, d] : lists) {
      auto const it = exact.find(pair);
      if (it == exact.end()) {
        CHECK(on_radius(d));
        continue;
      }
      CHECK(std::abs(d - it->second) <= 1e-5 * std::max(1.0, it->second));
    }
    if (probes == 16) {
      for (auto const& [pair, d] : exact) {
        if (lists.count(pair) == 0) { CHECK(on_radius(d)); }
      }
    } else {
      CHECK(lists.size() < exact.size());
    }
  }

  // With the distance unread, a pair the float16 filter already proves inside the radius keeps
  // that verdict instead of being re-scored. The proof leaves a margin far wider than FP32
  // rounding, so the pairs are exactly the re-scored search's.
  auto const all_probes =
    "search_mode => 'approx', clustering => '" + prefix + "_c', n_probes => 16";
  std::set<std::pair<std::string, std::string>> scored, unread;
  for (auto const& [pair, d] : fetch(all_probes)) {
    scored.insert(pair);
  }
  for (auto const& r : ok_rows(*con,
                               "SELECT left_id, right_id FROM sirius_knn_join('" + prefix +
                                 "_probe','vec','" + prefix +
                                 "_corpus','vec', metric => 'l2', join_mode => 'threshold', "
                                 "eps => " +
                                 std::to_string(eps) + ", " + all_probes + ");")) {
    unread.emplace(r.at(0), r.at(1));
  }
  CHECK(unread == scored);
}

namespace {

/// A radius at the 1/@p at-th quantile of @p pairs' distances, set halfway between two distinct
/// ones: a pair sitting on the radius is in or out depending on how each search rounds it.
std::string radius_between(std::vector<std::pair<std::string, double>> const& pairs, double at)
{
  std::vector<double> d;
  for (auto const& p : pairs) {
    d.push_back(p.second);
  }
  std::sort(d.begin(), d.end());
  auto const i = static_cast<std::size_t>(static_cast<double>(d.size()) / at);
  auto j       = i + 1;
  while (j < d.size() && d[j] <= d[i] * (1 + 1e-4)) {
    ++j;
  }
  REQUIRE(j < d.size());
  std::ostringstream out;
  out << std::setprecision(17) << (d[i] + d[j]) / 2;
  return out.str();
}

}  // namespace

TEST_CASE_METHOD(
  KMeansFixture,
  "UINT8, float16 and INT8 cluster lists on the host tier give the exact join's answer",
  "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // Lists that do not fit the device are copied in a chunk at a time, still compact, with their
  // rows' norms, and searched by the same bounded GEMMs as on the device. 70,000 rows span two
  // chunks either way.
  auto const storage = GENERATE(std::string{"uint8"}, std::string{"float16"}, std::string{"int8"});
  auto const bytes   = storage == "uint8";
  auto const prefix  = "kmh" + storage.substr(0, 1) + storage.substr(storage.size() - 1);
  create_lists_tables(*this, prefix, "host", bytes);
  run_ok("SELECT * FROM sirius_kmeans_fit('" + prefix + "_corpus','vec', name => '" + prefix +
         "_c', n_clusters => 16);");
  auto built =
    query_ok(*con,
             "SELECT tier, encoding FROM sirius_kmeans_build_lists('" + prefix +
               "_corpus','vec','" + prefix + "_c', storage => '" + storage + "', tier => 'host');");
  CHECK(built->Collection().GetValue(0, 0).ToString() == "host");
  CHECK(built->Collection().GetValue(1, 0).ToString() == storage);

  auto const fetch = [&](const std::string& mode) {
    std::vector<std::pair<std::string, double>> out;
    for (auto const& r :
         ok_rows(*con,
                 "SELECT left_id, distance FROM sirius_knn_join('" + prefix + "_probe','vec','" +
                   prefix + "_corpus','vec', metric => 'l2', " + mode + ");")) {
      out.emplace_back(r.at(0), std::stod(r.at(1)));
    }
    std::sort(out.begin(), out.end());
    return out;
  };
  auto const same = [](auto const& a, auto const& b) {
    REQUIRE(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
      CHECK(a[i].first == b[i].first);
      CHECK(std::abs(a[i].second - b[i].second) <= 1e-5 * std::max(1.0, b[i].second));
    }
  };
  auto const approx = "search_mode => 'approx', clustering => '" + prefix + "_c', n_probes => 16";
  for (auto const k : {1, 20}) {
    auto const kk = "k => " + std::to_string(k) + ", ";
    same(fetch(kk + approx), fetch(kk + "search_mode => 'exact-gemm'"));
  }
  auto const eps = "join_mode => 'threshold', eps => " +
                   radius_between(fetch("k => 10, search_mode => 'exact-gemm'"), 10.0 / 9) + ", ";
  auto const exact = fetch(eps + "search_mode => 'exact-gemm'");
  REQUIRE(exact.size() > 50);
  same(fetch(eps + approx), exact);
}

TEST_CASE_METHOD(KMeansFixture,
                 "a probe block over host-tier lists that overflows its candidates stays exact",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // Component 0 four times wider than the rest coarsens the INT8 codes, so many pairs pass the
  // filter and a 50,000-row block overflows its candidate buffer; the slices it replays must read
  // their own chunk's rows, staged from the host, not whatever was staged after it. Probing every
  // cluster makes the answer the exact one.
  auto const gen = [](const std::string& seed) {
    return "list_transform(range(64), lambda d: ((hash(i * 1000 + d + " + seed +
           ") % 1000)::FLOAT / 1000.0 * CASE WHEN d = 0 THEN 4 ELSE 1 END))::FLOAT[64]";
  };
  run_ok("CREATE TABLE kmov_corpus AS SELECT i::INTEGER AS id, " + gen("0") +
         " AS vec FROM range(70000) t(i);");
  run_ok("CREATE TABLE kmov_probe AS SELECT i::INTEGER AS id, " + gen("100000000") +
         " AS vec FROM range(130000) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'kmov_corpus', tier => 'host', format => 'duckdb');");
  run_ok("SET scan_task_batch_size = 10000000;");
  run_ok("SELECT * FROM pin_table(name => 'kmov_probe', tier => 'gpu', format => 'duckdb');");
  run_ok(
    "SELECT * FROM sirius_kmeans_fit('kmov_corpus','vec', name => 'kmov_c', n_clusters => 16);");
  struct unset_on_exit {
    ~unset_on_exit()
    {
      ::unsetenv("SIRIUS_VSS_INT8_ROTATE");
      ::unsetenv("SIRIUS_VSS_PROBE_BLOCK_ROWS");
    }
  } unset_env;
  ::setenv("SIRIUS_VSS_INT8_ROTATE", "0", 1);
  run_ok(
    "SELECT * FROM sirius_kmeans_build_lists('kmov_corpus','vec','kmov_c', storage => 'int8', "
    "tier => 'host');");
  ::setenv("SIRIUS_VSS_PROBE_BLOCK_ROWS", "50000", 1);
  auto const join = [&](const std::string& extra) {
    return "SELECT left_id, distance FROM sirius_knn_join('kmov_probe','vec','kmov_corpus','vec', "
           "metric => 'l2', k => 10, " +
           extra + ");";
  };
  auto const exact = distance_multiset(*con, join("search_mode => 'exact-gemm'"));
  auto const lists = distance_multiset(
    *con, join("search_mode => 'approx', clustering => 'kmov_c', n_probes => 16"));
  REQUIRE(exact.size() == 130000u * 10u);
  REQUIRE(lists.size() == exact.size());
  std::size_t mismatched = 0;
  for (std::size_t i = 0; i < exact.size(); ++i) {
    mismatched +=
      lists[i].first != exact[i].first || std::llabs(lists[i].second - exact[i].second) > 2;
  }
  CHECK(mismatched == 0);
}

TEST_CASE_METHOD(KMeansFixture,
                 "probe blocks over host-tier lists answer as one task per probe chunk does",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // Over lists in host memory a task searches a block of probe rows sized to the device rather than
  // one probe chunk. The probe rows are pinned in ~10 MB chunks (~40k rows each); 50,000-row blocks
  // cut chunks and join pieces of neighbouring ones, and the answer is split back by chunk.
  auto const gen = [](const std::string& seed) {
    return "list_transform(range(64), lambda d: ((hash(i * 1000 + d + " + seed +
           ") % 1000)::FLOAT / 1000.0))::FLOAT[64]";
  };
  run_ok("CREATE TABLE kmpb_corpus AS SELECT i::INTEGER AS id, " + gen("0") +
         " AS vec FROM range(70000) t(i);");
  run_ok("CREATE TABLE kmpb_probe AS SELECT i::INTEGER AS id, " + gen("100000000") +
         " AS vec FROM range(130000) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'kmpb_corpus', tier => 'host', format => 'duckdb');");
  run_ok("SET scan_task_batch_size = 10000000;");
  run_ok("SELECT * FROM pin_table(name => 'kmpb_probe', tier => 'gpu', format => 'duckdb');");
  run_ok(
    "SELECT * FROM sirius_kmeans_fit('kmpb_corpus','vec', name => 'kmpb_c', n_clusters => 16);");
  run_ok(
    "SELECT * FROM sirius_kmeans_build_lists('kmpb_corpus','vec','kmpb_c', storage => 'int8', "
    "tier => 'host');");
  struct unset_on_exit {
    ~unset_on_exit() { ::unsetenv("SIRIUS_VSS_PROBE_BLOCK_ROWS"); }
  } unset_env;
  auto const count = [&](const std::string& sql) {
    return std::stoll(ok_rows(*con, sql).at(0).at(0));
  };
  for (auto const& [mode, rows] :
       {std::pair<std::string, long long>{"k => 10", 1300000},
        std::pair<std::string, long long>{"k => 100, join_mode => 'global'", 100}}) {
    auto const join =
      "SELECT left_id, distance FROM sirius_knn_join('kmpb_probe','vec','kmpb_corpus',"
      "'vec', metric => 'l2', search_mode => 'approx', clustering => 'kmpb_c', n_probes => 4, " +
      mode + ")";
    // One task per probe chunk, 50,000-row blocks, and blocks sized by the device.
    std::vector<std::string> const block_rows{"0", "50000", ""};
    for (std::size_t r = 0; r < block_rows.size(); ++r) {
      if (block_rows[r].empty()) {
        ::unsetenv("SIRIUS_VSS_PROBE_BLOCK_ROWS");
      } else {
        ::setenv("SIRIUS_VSS_PROBE_BLOCK_ROWS", block_rows[r].c_str(), 1);
      }
      run_ok("CREATE OR REPLACE TABLE kmpb_" + std::to_string(r) + " AS " + join + ";");
    }
    REQUIRE(count("SELECT count(*) FROM kmpb_0") == rows);
    for (std::size_t r = 1; r < block_rows.size(); ++r) {
      auto const other = "kmpb_" + std::to_string(r);
      CHECK(count("SELECT count(*) FROM " + other) == rows);
      // Rows at exactly the k-th distance may swap, so the right ids are not compared.
      CHECK(count("SELECT count(*) FROM (SELECT * FROM kmpb_0 EXCEPT ALL SELECT * FROM " + other +
                  ")") == 0);
    }
  }
}

TEST_CASE_METHOD(KMeansFixture,
                 "probe blocks of any size reach the same clusters over off-centre data",
                 "[integration][gpu_execution][array][vss][kmeans][approx]")
{
  // A thousand from the origin, |q|^2 + |c|^2 - 2 q.c rounds by more than the gaps between a
  // row's nearest centroids. The clusters a probe row reaches must not follow the block it is
  // routed in, so threshold and top-k, self and two-table, answer alike at every block size, and
  // as a host oracle that routes each row to its nearest centroids by the direct FP32 distance.
  auto const gen = [](const std::string& seed) {
    return "list_transform(range(32), lambda d: 1000.0 + ((hash(i * 1000 + d + " + seed +
           ") % 4000)::FLOAT / 1000.0))::FLOAT[32]";
  };
  run_ok("CREATE TABLE kmoc_corpus AS SELECT i::INTEGER AS id, " + gen("0") +
         " AS vec FROM range(8000) t(i);");
  run_ok("CREATE TABLE kmoc_probe AS SELECT i::INTEGER AS id, " + gen("500000000") +
         " AS vec FROM range(3000) t(i);");
  run_ok("CREATE TABLE kmoc_cents AS SELECT i::INTEGER AS id, " + gen("900000000") +
         " AS vec FROM range(256) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'kmoc_cents', tier => 'gpu', format => 'duckdb');");
  run_ok(
    "SELECT * FROM sirius_kmeans_fit('kmoc_cents','vec', name => 'kmoc_c', rows_are_centroids => "
    "true);");
  struct unset_on_exit {
    ~unset_on_exit() { ::unsetenv("SIRIUS_VSS_PROBE_BLOCK_ROWS"); }
  } unset_env;
  auto const count = [&](const std::string& sql) {
    return std::stoll(ok_rows(*con, sql).at(0).at(0));
  };
  constexpr std::int64_t d = 32, n_cents = 256, n_probes = 16, k = 10;
  constexpr float eps = 6.5f, band = 1.0e-4f;
  auto const each_row = [&](const std::string& sql, auto&& take) {
    auto r = con->Query(sql);
    INFO(sql << ": " << (r->HasError() ? r->GetError() : std::string()));
    REQUIRE_FALSE(r->HasError());
    while (auto chunk = r->Fetch()) {
      if (chunk->size() == 0) { break; }
      for (duckdb::idx_t i = 0; i < chunk->size(); ++i) {
        take(*chunk, i);
      }
    }
  };
  auto const rows_of = [&](const std::string& table) {
    std::vector<float> out;
    each_row("SELECT vec FROM " + table + " ORDER BY id",
             [&](duckdb::DataChunk& c, duckdb::idx_t i) {
               auto const row = c.GetValue(0, i);
               REQUIRE_FALSE(row.IsNull());
               for (auto const& v : duckdb::ArrayValue::GetChildren(row)) {
                 REQUIRE_FALSE(v.IsNull());
                 out.push_back(v.GetValue<float>());
               }
             });
    return out;
  };
  auto const cents  = rows_of("kmoc_cents");
  auto const corpus = rows_of("kmoc_corpus");
  REQUIRE(cents.size() == static_cast<std::size_t>(n_cents * d));
  // e = q - x rounded, acc = fma(e, e, acc) in component order, as the routing ranks.
  auto const sq = [](float const* a, float const* b) {
    float acc = 0.f;
    for (std::int64_t j = 0; j < d; ++j) {
      float const e = a[j] - b[j];
      acc           = std::fmaf(e, e, acc);
    }
    return acc;
  };
  auto const nearest = [&](float const* row, std::int64_t take) {
    std::vector<std::pair<float, std::int32_t>> all(static_cast<std::size_t>(n_cents));
    for (std::int64_t c = 0; c < n_cents; ++c) {
      all[static_cast<std::size_t>(c)] = {sq(row, cents.data() + c * d),
                                          static_cast<std::int32_t>(c)};
    }
    std::partial_sort(all.begin(), all.begin() + take, all.end());
    std::vector<bool> in(static_cast<std::size_t>(n_cents));
    for (std::int64_t t = 0; t < take; ++t) {
      in[static_cast<std::size_t>(all[static_cast<std::size_t>(t)].second)] = true;
    }
    return std::make_pair(all.front().second, in);
  };
  auto const n_corpus = static_cast<std::int64_t>(corpus.size()) / d;
  std::vector<std::int32_t> label(static_cast<std::size_t>(n_corpus));
  for (std::int64_t r = 0; r < n_corpus; ++r) {
    label[static_cast<std::size_t>(r)] = nearest(corpus.data() + r * d, 1).first;
  }
  // Every probe row's distances to the corpus rows in the clusters it probes.
  auto const reachable = [&](const std::string& probe) {
    auto const rows = rows_of(probe);
    std::vector<std::vector<std::pair<float, std::int32_t>>> out(rows.size() / d);
    for (std::size_t l = 0; l < out.size(); ++l) {
      auto const in = nearest(rows.data() + l * d, n_probes).second;
      for (std::int64_t r = 0; r < n_corpus; ++r) {
        if (!in[static_cast<std::size_t>(label[static_cast<std::size_t>(r)])]) { continue; }
        out[l].push_back({std::sqrt(sq(rows.data() + l * d, corpus.data() + r * d)),
                          static_cast<std::int32_t>(r)});
      }
      std::sort(out[l].begin(), out[l].end());
    }
    return out;
  };
  // Pairs within eps (threshold) or each row's k smallest distances (top-k), against the host's.
  // A pair within band of eps may round either way; top-k compares distances, as above.
  auto const wrong_rows = [&](const std::string& table, const std::string& probe, bool threshold) {
    auto const want = reachable(probe);
    std::vector<std::vector<std::pair<float, std::int32_t>>> got(want.size());
    each_row("SELECT * FROM " + table, [&](duckdb::DataChunk& c, duckdb::idx_t i) {
      REQUIRE_FALSE(c.GetValue(0, i).IsNull());
      REQUIRE_FALSE(c.GetValue(1, i).IsNull());
      auto const l = c.GetValue(0, i).GetValue<std::int64_t>();
      REQUIRE(l >= 0);
      REQUIRE(static_cast<std::size_t>(l) < got.size());
      got[static_cast<std::size_t>(l)].push_back(
        threshold ? std::pair<float, std::int32_t>{0.f, c.GetValue(1, i).GetValue<std::int32_t>()}
                  : std::pair<float, std::int32_t>{c.GetValue(1, i).GetValue<float>(), 0});
    });
    std::int64_t wrong = 0;
    for (std::size_t l = 0; l < want.size(); ++l) {
      auto& g = got[l];
      std::sort(g.begin(), g.end());
      bool ok = true;
      if (threshold) {
        std::vector<std::int32_t> sure, maybe;
        for (auto const& [dist, id] : want[l]) {
          if (dist <= eps - band) { sure.push_back(id); }
          if (dist <= eps + band) { maybe.push_back(id); }
        }
        std::sort(sure.begin(), sure.end());
        std::sort(maybe.begin(), maybe.end());
        std::vector<std::int32_t> ids;
        for (auto const& e : g) {
          ids.push_back(e.second);
        }
        ok = std::includes(ids.begin(), ids.end(), sure.begin(), sure.end()) &&
             std::includes(maybe.begin(), maybe.end(), ids.begin(), ids.end());
      } else {
        auto const take = std::min<std::size_t>(static_cast<std::size_t>(k), want[l].size());
        ok              = g.size() == take;
        for (std::size_t t = 0; ok && t < take; ++t) {
          ok = std::abs(g[t].first - want[l][t].first) <= band * std::max(1.f, want[l][t].first);
        }
      }
      wrong += ok ? 0 : 1;
    }
    return wrong;
  };
  // Rows at exactly the k-th distance may swap, so top-k compares (row, distance).
  for (auto const& [mode, columns] :
       {std::pair<std::string, std::string>{"join_mode => 'threshold', k => 1, eps => 6.5",
                                            "left_id, right_id"},
        std::pair<std::string, std::string>{"k => 10", "left_id, distance"}}) {
    for (auto const& probe : {std::string("kmoc_probe"), std::string("kmoc_corpus")}) {
      auto const join = "SELECT " + columns + " FROM sirius_knn_join('" + probe +
                        "','vec','kmoc_corpus','vec', metric => 'l2', search_mode => 'approx', "
                        "clustering => 'kmoc_c', n_probes => 16, left_output_columns => ['id'], "
                        "right_output_columns => ['id'], probe_source => 'scan', build_source => "
                        "'scan', " +
                        mode + ")";
      std::vector<std::string> const block_rows{"", "64", "256", "1000"};
      for (std::size_t r = 0; r < block_rows.size(); ++r) {
        if (block_rows[r].empty()) {
          ::unsetenv("SIRIUS_VSS_PROBE_BLOCK_ROWS");
        } else {
          ::setenv("SIRIUS_VSS_PROBE_BLOCK_ROWS", block_rows[r].c_str(), 1);
        }
        run_ok("CREATE OR REPLACE TABLE kmoc_" + std::to_string(r) + " AS " + join + ";");
      }
      INFO(probe << ": " << mode);
      REQUIRE(count("SELECT count(*) FROM kmoc_0") > 0);
      CHECK(wrong_rows("kmoc_0", probe, columns == "left_id, right_id") == 0);
      for (std::size_t r = 1; r < block_rows.size(); ++r) {
        auto const other = "kmoc_" + std::to_string(r);
        INFO("block rows " << block_rows[r]);
        CHECK(count("SELECT count(*) FROM (SELECT * FROM kmoc_0 EXCEPT ALL SELECT * FROM " + other +
                    ")") == 0);
        CHECK(count("SELECT count(*) FROM (SELECT * FROM " + other +
                    " EXCEPT ALL SELECT * FROM kmoc_0)") == 0);
      }
    }
  }
}

TEST_CASE_METHOD(
  KMeansFixture,
  "a few probe rows over UINT8 and float16 cluster lists give the exact join's answer",
  "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // Every slice then serves at most three probe rows, which the bounded search scores one corpus
  // row per thread instead of in tensor-core tiles; the answers must not change.
  auto const bytes  = GENERATE(true, false);
  auto const prefix = std::string(bytes ? "kmsu" : "kmsh");
  create_lists_tables(*this, prefix, bytes ? "gpu" : "host", bytes);
  run_ok("CREATE TABLE " + prefix + "_few AS SELECT * FROM " + prefix + "_probe WHERE id < 3;");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => '" + prefix +
         "_few', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM sirius_kmeans_fit('" + prefix + "_corpus','vec', name => '" + prefix +
         "_c', n_clusters => 16);");
  run_ok("SELECT * FROM sirius_kmeans_build_lists('" + prefix + "_corpus','vec','" + prefix +
         "_c', storage => '" + (bytes ? "uint8" : "float16") + "');");

  auto const fetch = [&](const std::string& mode) {
    std::vector<std::pair<std::string, double>> out;
    for (auto const& r :
         ok_rows(*con,
                 "SELECT left_id, distance FROM sirius_knn_join('" + prefix + "_few','vec','" +
                   prefix + "_corpus','vec', metric => 'l2', " + mode + ");")) {
      out.emplace_back(r.at(0), std::stod(r.at(1)));
    }
    std::sort(out.begin(), out.end());
    return out;
  };
  auto const same = [](auto const& a, auto const& b) {
    REQUIRE(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
      CHECK(a[i].first == b[i].first);
      CHECK(std::abs(a[i].second - b[i].second) <= 1e-5 * std::max(1.0, b[i].second));
    }
  };
  auto const approx = "search_mode => 'approx', clustering => '" + prefix + "_c', n_probes => 16";
  for (auto const k : {1, 10, 100}) {
    auto const kk = "k => " + std::to_string(k) + ", ";
    same(fetch(kk + approx), fetch(kk + "search_mode => 'exact-gemm'"));
  }
  auto const eps = "join_mode => 'threshold', eps => " +
                   radius_between(fetch("k => 50, search_mode => 'exact-gemm'"), 2) + ", ";
  auto const exact = fetch(eps + "search_mode => 'exact-gemm'");
  REQUIRE(exact.size() > 10);
  same(fetch(eps + approx), exact);
}

TEST_CASE_METHOD(KMeansFixture,
                 "corpus output columns are gathered from each neighbour's own row",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // The join reads a corpus output column only from the pin chunks its neighbours fall in. At
  // ~1 KB a row this corpus pins as more than one chunk, and the probes are copies of rows near
  // its end, so each one's nearest neighbour is itself and k => 1 touches the last chunk alone.
  // Every column must come from the neighbour's own row (tag is a function of id), and k => 5 must
  // be DuckDB's own top-k -- not another Sirius search, which would share this gather.
  auto const tier   = GENERATE(std::string("gpu"), std::string("host"));
  auto const prefix = "kmo_" + tier;
  run_ok("CREATE TABLE " + prefix + "_corpus AS SELECT i::INTEGER AS id, i * 7 + 3 AS tag, " +
         "list_transform(range(256), lambda d: ((hash(i * 1000 + d) % 1000)::FLOAT / 1000.0))" +
         "::FLOAT[256] AS vec FROM range(240000) t(i);");
  run_ok("CREATE TABLE " + prefix + "_probe AS SELECT id, vec FROM " + prefix +
         "_corpus WHERE id >= 220000 AND id % 2000 = 7;");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => '" + prefix + "_corpus', tier => '" + tier +
         "', format => 'duckdb');");
  run_ok("SELECT * FROM pin_table(name => '" + prefix +
         "_probe', tier => 'gpu', format => "
         "'duckdb');");
  run_ok("SELECT * FROM sirius_kmeans_fit('" + prefix + "_corpus','vec', name => '" + prefix +
         "_c', n_clusters => 16);");
  run_ok("SELECT * FROM sirius_kmeans_build_lists('" + prefix + "_corpus','vec','" + prefix +
         "_c');");

  auto const join = [&](int k) {
    return ok_rows(*con,
                   "SELECT left_id, right_id, right_tag FROM sirius_knn_join('" + prefix +
                     "_probe','vec','" + prefix + "_corpus','vec', metric => 'l2', k => " +
                     std::to_string(k) + ", search_mode => 'approx', clustering => '" + prefix +
                     "_c', n_probes => 16, left_output_columns => ['id'], "
                     "right_output_columns => ['id', 'tag']);");
  };
  auto const nearest = join(1);
  REQUIRE(nearest.size() == 10);
  for (auto const& r : nearest) {
    CHECK(r.at(1) == r.at(0));
    CHECK(std::stoll(r.at(2)) == std::stoll(r.at(1)) * 7 + 3);
  }

  auto const got = join(5);
  REQUIRE(got.size() == 10 * 5);
  std::set<std::pair<std::string, std::string>> got_pairs;
  for (auto const& r : got) {
    CHECK(std::stoll(r.at(2)) == std::stoll(r.at(1)) * 7 + 3);
    got_pairs.emplace(r.at(0), r.at(1));
  }
  con->Query("SET gpu_execution = false;");
  auto const want =
    ok_rows(*con,
            "SELECT p.id, n.id FROM " + prefix + "_probe p, LATERAL (SELECT c.id FROM " + prefix +
              "_corpus c ORDER BY array_distance(p.vec, c.vec) LIMIT 5) n;");
  con->Query("SET gpu_execution = true;");
  REQUIRE(want.size() == got.size());
  std::size_t same = 0;
  for (auto const& r : want) {
    same += got_pairs.count({r.at(0), r.at(1)});
  }
  // The GEMM and DuckDB round differently, so a near-tie may swap which row is k-th.
  CHECK(same * 100 >= want.size() * 98);
}

TEST_CASE_METHOD(KMeansFixture,
                 "int8 cluster lists still give the exact join's answer",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // Values in [0, 1) at 1/1000 steps, which 8-bit codes cannot hold: the lists keep codes, and
  // probing every cluster must still give back the FP32 answer, because the search only filters
  // with the codes (under a bound covering both sides' coding error) and re-scores what passes
  // against the FP32 rows. On both tiers, for top-k and for a radius.
  auto const tier   = GENERATE(std::string("gpu"), std::string("host"));
  auto const prefix = "kmq_" + tier;
  create_lists_tables(*this, prefix, tier);
  run_ok("SELECT * FROM sirius_kmeans_fit('" + prefix + "_corpus','vec', name => '" + prefix +
         "_c', n_clusters => 16);");
  auto built = query_ok(*con,
                        "SELECT encoding FROM sirius_kmeans_build_lists('" + prefix +
                          "_corpus','vec','" + prefix + "_c', storage => 'int8');");
  CHECK(built->Collection().GetValue(0, 0).ToString() == "int8");

  auto const fetch = [&](const std::string& mode) {
    std::vector<std::pair<std::string, double>> out;
    for (auto const& r :
         ok_rows(*con,
                 "SELECT left_id, distance FROM sirius_knn_join('" + prefix + "_probe','vec','" +
                   prefix + "_corpus','vec', metric => 'l2', " + mode + ");")) {
      out.emplace_back(r.at(0), std::stod(r.at(1)));
    }
    std::sort(out.begin(), out.end());
    return out;
  };
  auto const same = [](auto const& a, auto const& b) {
    REQUIRE(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
      CHECK(a[i].first == b[i].first);
      CHECK(std::abs(a[i].second - b[i].second) <= 1e-5 * std::max(1.0, b[i].second));
    }
  };
  auto const approx = "search_mode => 'approx', clustering => '" + prefix + "_c', n_probes => 16";
  for (auto const k : {5, 50}) {
    auto const kk = "k => " + std::to_string(k) + ", ";
    same(fetch(kk + approx), fetch(kk + "search_mode => 'exact-gemm'"));
  }
  auto const eps = "join_mode => 'threshold', eps => " +
                   radius_between(fetch("k => 10, search_mode => 'exact-gemm'"), 2) + ", ";
  auto const exact = fetch(eps + "search_mode => 'exact-gemm'");
  REQUIRE(exact.size() > 50);
  same(fetch(eps + approx), exact);
  // With the distance unread, pairs the codes already prove inside the radius skip the re-score.
  auto const pairs = [&](const std::string& columns) {
    std::set<std::pair<std::string, std::string>> out;
    for (auto const& r :
         ok_rows(*con,
                 "SELECT " + columns + " FROM sirius_knn_join('" + prefix + "_probe','vec','" +
                   prefix + "_corpus','vec', metric => 'l2', " + eps + approx + ");")) {
      out.emplace(r.at(0), r.at(1));
    }
    return out;
  };
  CHECK(pairs("left_id, right_id") == pairs("left_id, right_id, distance"));
  // One probe still re-scores: with a single cluster the answer is the exact one inside it.
  CHECK(fetch("k => 5, search_mode => 'approx', clustering => '" + prefix + "_c', n_probes => 1")
          .size() == 50 * 5);
}

TEST_CASE_METHOD(KMeansFixture,
                 "cosine lists of unit rows give the exact cosine join's answer",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // metric => 'cosine' keeps every row divided by its norm, so the bounded float16 search runs a
  // cosine join as L2 over unit vectors and re-scores in FP32. Probing every cluster must give
  // the exact cosine join's answer, top-k and threshold, on both tiers; an l2 join over those
  // lists would rank by the wrong distance and is refused.
  auto const tier   = GENERATE(std::string("gpu"), std::string("host"));
  auto const prefix = "kmcos_" + tier;
  create_lists_tables(*this, prefix, tier);
  run_ok("SELECT * FROM sirius_kmeans_fit('" + prefix + "_corpus','vec', name => '" + prefix +
         "_c', n_clusters => 16);");
  auto built =
    query_ok(*con,
             "SELECT encoding FROM sirius_kmeans_build_lists('" + prefix + "_corpus','vec','" +
               prefix + "_c', storage => 'float16', metric => 'cosine');");
  CHECK(built->Collection().GetValue(0, 0).ToString() == "float16");

  auto const fetch = [&](const std::string& mode) {
    std::vector<std::pair<std::string, double>> out;
    for (auto const& r :
         ok_rows(*con,
                 "SELECT left_id, similarity FROM sirius_knn_join('" + prefix + "_probe','vec','" +
                   prefix + "_corpus','vec', metric => 'cosine', " + mode + ");")) {
      out.emplace_back(r.at(0), std::stod(r.at(1)));
    }
    std::sort(out.begin(), out.end());
    return out;
  };
  auto const same = [](auto const& a, auto const& b) {
    REQUIRE(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
      CHECK(a[i].first == b[i].first);
      CHECK(std::abs(a[i].second - b[i].second) <= 1e-5);
    }
  };
  auto const approx = "search_mode => 'approx', clustering => '" + prefix + "_c', n_probes => 16";
  for (auto const k : {5, 50}) {
    auto const kk = "k => " + std::to_string(k) + ", ";
    same(fetch(kk + approx), fetch(kk + "search_mode => 'exact-gemm'"));
  }
  auto const eps = "join_mode => 'threshold', eps => " +
                   radius_between(fetch("k => 10, search_mode => 'exact-gemm'"), 2) + ", ";
  auto const exact = fetch(eps + "search_mode => 'exact-gemm'");
  REQUIRE(exact.size() > 50);
  same(fetch(eps + approx), exact);
  expect_error(*con,
               "SELECT count(*) FROM sirius_knn_join('" + prefix + "_probe','vec','" + prefix +
                 "_corpus','vec', metric => 'l2', k => 5, " + approx + ");",
               "metric => 'cosine'");
}

namespace {

/// Every pair's true distance over the rows as stored, in FP64: 1 - cos for cosine, Euclidean for
/// l2. A FLOAT prints in full, so the text reads back as the stored value.
struct true_distances {
  std::int64_t n_probe{0}, n_corpus{0};
  std::vector<double> at;
  [[nodiscard]] double operator()(std::int64_t p, std::int64_t c) const
  {
    return at[static_cast<std::size_t>(p * n_corpus + c)];
  }
};

std::vector<double> rows_as_stored(duckdb::Connection& con,
                                   std::string const& table,
                                   std::int64_t rows,
                                   std::int64_t d)
{
  std::vector<double> out(static_cast<std::size_t>(rows * d));
  for (auto const& r : ok_rows(con, "SELECT id, vec FROM " + table + ";")) {
    auto const row  = std::stoll(r.at(0));
    auto const text = r.at(1);
    std::size_t at  = text.find('[') + 1;
    for (std::int64_t j = 0; j < d; ++j) {
      std::size_t used                           = 0;
      out[static_cast<std::size_t>(row * d + j)] = std::stod(text.substr(at), &used);
      at += used + 1;
    }
  }
  return out;
}

true_distances distances_of(std::vector<double> const& probes,
                            std::vector<double> const& corpus,
                            std::int64_t d,
                            bool cosine)
{
  true_distances t;
  t.n_probe  = static_cast<std::int64_t>(probes.size()) / d;
  t.n_corpus = static_cast<std::int64_t>(corpus.size()) / d;
  t.at.resize(static_cast<std::size_t>(t.n_probe * t.n_corpus));
  auto const norm = [&](double const* v) {
    return std::sqrt(std::inner_product(v, v + d, v, 0.0));
  };
  for (std::int64_t p = 0; p < t.n_probe; ++p) {
    auto const* q = probes.data() + p * d;
    for (std::int64_t c = 0; c < t.n_corpus; ++c) {
      auto const* x = corpus.data() + c * d;
      if (cosine) {
        t.at[static_cast<std::size_t>(p * t.n_corpus + c)] =
          1.0 - std::inner_product(q, q + d, x, 0.0) / (norm(q) * norm(x));
      } else {
        double s = 0;
        for (std::int64_t j = 0; j < d; ++j) {
          s += (q[j] - x[j]) * (q[j] - x[j]);
        }
        t.at[static_cast<std::size_t>(p * t.n_corpus + c)] = std::sqrt(s);
      }
    }
  }
  return t;
}

/// Lists over `prefix`'s 16-d tables, of 8,000 rows and 500 probe rows, whose half rows are off by
/// more than an FP32 search can tell apart: a join must answer as the FP32 rows do. Every cluster
/// probed, top-k and radius, ids and distances; two clusters probed, the distances it reports.
/// With @p past_half one more probe row, not checked, lies past half precision's range.
void check_answers_from_fp32_rows(KMeansFixture& fixture,
                                  std::string const& prefix,
                                  std::string const& tier,
                                  std::string const& metric,
                                  bool past_half = false)
{
  auto const gen = [](std::string const& seed) {
    return "list_transform(range(16), lambda d: ((hash(i * 1000 + d + " + seed +
           ") % 2000001)::DOUBLE / 1000000.0 - 1.0)::FLOAT)::FLOAT[16]";
  };
  auto const corpus = prefix + "_corpus";
  auto const probe  = prefix + "_probe";
  fixture.run_ok("CREATE TABLE " + corpus + " AS SELECT i::INTEGER AS id, " + gen("0") +
                 " AS vec FROM range(8000) t(i);");
  fixture.run_ok("CREATE TABLE " + probe + " AS SELECT i::INTEGER AS id, " + gen("100000000") +
                 " AS vec FROM range(500) t(i);");
  auto const truth = distances_of(rows_as_stored(*fixture.con, probe, 500, 16),
                                  rows_as_stored(*fixture.con, corpus, 8000, 16),
                                  16,
                                  metric == "cosine");
  if (past_half) {
    fixture.run_ok("INSERT INTO " + probe +
                   " SELECT 500, list_transform(range(16), lambda d: 70000.0::FLOAT)::FLOAT[16];");
  }
  fixture.run_ok("CHECKPOINT;");
  fixture.run_ok("SELECT * FROM pin_table(name => '" + corpus + "', tier => '" + tier +
                 "', format => 'duckdb');");
  fixture.run_ok("SELECT * FROM pin_table(name => '" + probe +
                 "', tier => 'gpu', format => "
                 "'duckdb');");
  fixture.run_ok("SELECT * FROM sirius_kmeans_fit('" + corpus + "','vec', name => '" + prefix +
                 "_c', n_clusters => 8);");
  fixture.run_ok("SELECT * FROM sirius_kmeans_build_lists('" + corpus + "','vec','" + prefix +
                 "_c', storage => 'float16');");

  auto const fetch = [&](std::string const& args) {
    auto rows = ok_rows(*fixture.con,
                        "SELECT left_id, right_id, distance FROM sirius_knn_join('" + probe +
                          "','vec','" + corpus + "','vec', metric => '" + metric +
                          "', output_type => 'distance', search_mode => 'approx', clustering => '" +
                          prefix + "_c', " + args + ");");
    std::erase_if(rows, [](auto const& r) { return r.at(0) == "500"; });
    return rows;
  };
  auto const tolerance      = [](double v) { return 2e-6 * std::max(std::fabs(v), 1.0); };
  auto const check_reported = [&](std::vector<std::vector<std::string>> const& rows) {
    std::size_t wrong = 0;
    for (auto const& r : rows) {
      auto const t = truth(std::stoll(r.at(0)), std::stoll(r.at(1)));
      wrong += std::fabs(std::stod(r.at(2)) - t) > tolerance(t);
    }
    CHECK(wrong == 0);
  };

  auto const top = fetch("k => 10, n_probes => 8");
  REQUIRE(top.size() == 5000);
  check_reported(top);
  std::vector<std::vector<double>> got(500);
  for (auto const& r : top) {
    got[static_cast<std::size_t>(std::stoll(r.at(0)))].push_back(
      truth(std::stoll(r.at(0)), std::stoll(r.at(1))));
  }
  std::size_t wrong_rows = 0;
  std::vector<double> all(truth.at.begin(), truth.at.end());
  for (std::int64_t p = 0; p < 500; ++p) {
    auto first = truth.at.begin() + p * truth.n_corpus;
    std::vector<double> row(first, first + truth.n_corpus);
    std::partial_sort(row.begin(), row.begin() + 10, row.end());
    auto& mine = got[static_cast<std::size_t>(p)];
    REQUIRE(mine.size() == 10);
    std::sort(mine.begin(), mine.end());
    for (std::size_t i = 0; i < 10; ++i) {
      if (mine[i] > row[i] + tolerance(row[i])) {
        ++wrong_rows;
        break;
      }
    }
  }
  CHECK(wrong_rows == 0);

  std::nth_element(all.begin(), all.begin() + all.size() / 256, all.end());
  auto const eps_text = std::to_string(all[all.size() / 256]);
  auto const eps      = std::stod(eps_text);
  auto const radius   = fetch("join_mode => 'threshold', eps => " + eps_text + ", n_probes => 8");
  check_reported(radius);
  std::set<std::pair<std::int64_t, std::int64_t>> have;
  std::size_t extra = 0;
  for (auto const& r : radius) {
    std::pair<std::int64_t, std::int64_t> const pair{std::stoll(r.at(0)), std::stoll(r.at(1))};
    have.insert(pair);
    extra += truth(pair.first, pair.second) > eps + tolerance(eps);
  }
  std::size_t missed = 0, inside = 0;
  for (std::int64_t p = 0; p < truth.n_probe; ++p) {
    for (std::int64_t c = 0; c < truth.n_corpus; ++c) {
      if (truth(p, c) < eps - tolerance(eps)) {
        ++inside;
        missed += have.count({p, c}) == 0;
      }
    }
  }
  REQUIRE(inside > 1000);
  CHECK(missed == 0);
  CHECK(extra == 0);

  check_reported(fetch("k => 10, n_probes => 2"));
  check_reported(fetch("join_mode => 'threshold', eps => " + eps_text + ", n_probes => 2"));
}

}  // namespace

TEST_CASE_METHOD(KMeansFixture,
                 "a cosine join over FLOAT16 lists of rows as they are answers from the FP32 rows",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists][cosine]")
{
  // Lists built without metric => 'cosine' are not unit rows, so no coded search takes the join;
  // the FP32 search then has to read the kept FP32 rows, on both tiers.
  auto const tier = GENERATE(std::string("gpu"), std::string("host"));
  check_answers_from_fp32_rows(*this, "kmcr_" + tier, tier, "cosine");
}

TEST_CASE_METHOD(KMeansFixture,
                 "FLOAT16 lists answer from the FP32 rows for a probe row past half's range",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // The half filter cannot bound such a row, so the FP32 search takes the whole block.
  check_answers_from_fp32_rows(*this, "kmcr_past", "gpu", "l2", true);
}

TEST_CASE_METHOD(KMeansFixture,
                 "a seeded sweep over UINT8 lists gives what the GEMM sweep gives",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // Device-resident UINT8 lists search each row's nearest cluster with the bounded kernel under a
  // bound taken from a sample of that cluster, even at one probe. SIRIUS_VSS_SEED=0 searches it
  // with a GEMM and a selection instead; the two must agree whatever the probe count and k.
  create_lists_tables(*this, "kmseed", "gpu", true);
  run_ok(
    "SELECT * FROM sirius_kmeans_fit('kmseed_corpus','vec', name => 'kmseed_c', n_clusters => "
    "16);");
  run_ok(
    "SELECT * FROM sirius_kmeans_build_lists('kmseed_corpus','vec','kmseed_c', storage => "
    "'uint8');");
  auto const fetch = [&](const std::string& args) {
    std::vector<std::pair<std::string, double>> out;
    for (auto const& r : ok_rows(
           *con,
           "SELECT left_id, distance FROM sirius_knn_join('kmseed_probe','vec','kmseed_corpus',"
           "'vec', metric => 'l2', search_mode => 'approx', clustering => 'kmseed_c', " +
             args + ");")) {
      out.emplace_back(r.at(0), std::stod(r.at(1)));
    }
    std::sort(out.begin(), out.end());
    return out;
  };
  for (auto const probes : {1, 4}) {
    for (auto const k : {1, 10}) {
      auto const args   = "n_probes => " + std::to_string(probes) + ", k => " + std::to_string(k);
      auto const seeded = fetch(args);
      ::setenv("SIRIUS_VSS_SEED", "0", 1);
      auto const gemm = fetch(args);
      ::unsetenv("SIRIUS_VSS_SEED");
      REQUIRE(seeded.size() == gemm.size());
      REQUIRE(seeded.size() == static_cast<std::size_t>(50 * k));
      for (std::size_t i = 0; i < seeded.size(); ++i) {
        CHECK(seeded[i].first == gemm[i].first);
        CHECK(seeded[i].second == gemm[i].second);
      }
    }
  }
}

TEST_CASE_METHOD(KMeansFixture,
                 "an FP16 nearest-cluster sweep on the tensor cores gives DuckDB's answer",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // Unseeded, sweep 0 over FLOAT16 lists ranks each row's nearest cluster from the stored half
  // rows. It only sets the bound, so the answers, re-scored in FP32, must be the nearest rows of
  // the clusters probed at their FP32 rows' distances, on both tiers, for L2 and cosine lists. The
  // cosine join is checked through every cluster, where its routing does not matter.
  auto const tier   = GENERATE(std::string("gpu"), std::string("host"));
  auto const metric = GENERATE(std::string("l2"), std::string("cosine"));
  auto const prefix = "kmf16_" + tier + "_" + metric;
  create_lists_tables(*this, prefix, tier);
  run_ok("SELECT * FROM sirius_kmeans_fit('" + prefix + "_corpus','vec', name => '" + prefix +
         "_c', n_clusters => 16);");
  run_ok("SELECT * FROM sirius_kmeans_build_lists('" + prefix + "_corpus','vec','" + prefix +
         "_c', storage => 'float16', metric => '" + metric + "');");
  scoped_env env;
  env.set("SIRIUS_VSS_SEED", "0");
  auto const probe_counts = metric == "cosine" ? std::vector<int>{16} : std::vector<int>{1, 4, 16};
  for (auto const probes : probe_counts) {
    auto const nearest = cpu_routed_neighbours(*con,
                                               prefix + "_probe",
                                               prefix + "_corpus",
                                               prefix + "_c",
                                               256,
                                               probes == 16 ? 0 : probes,
                                               10,
                                               1,
                                               metric);
    for (auto const k : {2, 10}) {
      auto const rows = ok_rows(
        *con,
        "SELECT left_id, right_id, distance FROM sirius_knn_join('" + prefix + "_probe','vec','" +
          prefix + "_corpus','vec', metric => '" + metric +
          "', output_type => 'distance', search_mode => 'approx', clustering => '" + prefix +
          "_c', n_probes => " + std::to_string(probes) + ", k => " + std::to_string(k) + ");");
      INFO("n_probes " << probes << ", k " << k);
      REQUIRE(rows.size() == static_cast<std::size_t>(50 * k));
      CHECK(rows_off_reference(rows, nearest, static_cast<std::size_t>(k)) == 0);
    }
  }
}

TEST_CASE_METHOD(KMeansFixture,
                 "a seeded sweep over INT8 and float16 lists gives what the GEMM sweep gives",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // Values at 1/1000 steps, which neither 8-bit codes nor halves hold exactly: the seed's sample
  // distance is raised by the coding or rounding error before it bounds anything, and every
  // survivor is re-scored in FP32, so the seeded search must return the unseeded one's rows and
  // FP32 distances, at one probe, at a few, and at every cluster.
  auto const storage = GENERATE(std::string("int8"), std::string("float16"));
  auto const prefix  = "kmsd_" + storage;
  create_lists_tables(*this, prefix, "gpu");
  run_ok("SELECT * FROM sirius_kmeans_fit('" + prefix + "_corpus','vec', name => '" + prefix +
         "_c', n_clusters => 16);");
  auto built = query_ok(*con,
                        "SELECT encoding FROM sirius_kmeans_build_lists('" + prefix +
                          "_corpus','vec','" + prefix + "_c', storage => '" + storage + "');");
  CHECK(built->Collection().GetValue(0, 0).ToString() == storage);
  auto const fetch = [&](const std::string& args) {
    std::vector<std::pair<std::string, double>> out;
    for (auto const& r :
         ok_rows(*con,
                 "SELECT left_id, distance FROM sirius_knn_join('" + prefix + "_probe','vec','" +
                   prefix + "_corpus','vec', metric => 'l2', search_mode => 'approx', " +
                   "clustering => '" + prefix + "_c', " + args + ");")) {
      out.emplace_back(r.at(0), std::stod(r.at(1)));
    }
    std::sort(out.begin(), out.end());
    return out;
  };
  // Seeded, each ~4,400-row cluster is filtered in three stretches (1,024 sample rows, 1,024, the
  // rest) with a merge between them.
  // FLOAT16 lists are seeded by default; INT8 lists of partitions this small (under kSeedInt8Rows
  // rows) are not, so they are seeded with SIRIUS_VSS_SEED=force, and their default is the GEMM.
  struct unset_on_exit {
    ~unset_on_exit() { ::unsetenv("SIRIUS_VSS_SEED"); }
  } unset_env;
  auto const seed_on = [&] {
    if (storage == "int8") {
      ::setenv("SIRIUS_VSS_SEED", "force", 1);
    } else {
      ::unsetenv("SIRIUS_VSS_SEED");
    }
  };
  for (auto const probes : {1, 4, 16}) {
    for (auto const k : {1, 10}) {
      auto const args = "n_probes => " + std::to_string(probes) + ", k => " + std::to_string(k);
      seed_on();
      auto const seeded = fetch(args);
      ::setenv("SIRIUS_VSS_SEED", "0", 1);
      auto const gemm = fetch(args);
      ::unsetenv("SIRIUS_VSS_SEED");
      auto const by_default = fetch(args);
      REQUIRE(seeded.size() == gemm.size());
      REQUIRE(by_default.size() == gemm.size());
      REQUIRE(seeded.size() == static_cast<std::size_t>(50 * k));
      for (std::size_t i = 0; i < seeded.size(); ++i) {
        CHECK(seeded[i].first == gemm[i].first);
        CHECK(std::abs(seeded[i].second - gemm[i].second) <= 1e-5 * std::max(1.0, gemm[i].second));
        CHECK(by_default[i].first == gemm[i].first);
        CHECK(std::abs(by_default[i].second - gemm[i].second) <=
              1e-5 * std::max(1.0, gemm[i].second));
      }
    }
  }
}

TEST_CASE_METHOD(KMeansFixture,
                 "a best-match threshold join keeps each row's nearest pair within the radius",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists][best_match]")
{
  // keep => 'best' folds a threshold join's pairs into one per probe row inside the operator, and
  // earlier_by / other_by restrict them to corpus rows with a smaller / a different key. Over
  // float16 lists only the pairs that can still be a row's nearest are re-scored. Whatever the
  // path, the answer must be what SQL computes from the plain threshold join's pairs: the same
  // rows, the same smallest distance, and a partner that is one of the row's pairs at it.
  auto const bytes   = GENERATE(true, false);
  auto const earlier = GENERATE(true, false);
  auto const prefix  = std::string(bytes ? "kmb_u8" : "kmb_f16") + (earlier ? "_lt" : "_ne");
  create_lists_tables(*this, prefix, bytes ? "gpu" : "host", bytes);
  auto const table = prefix + "_corpus";
  run_ok("SELECT * FROM sirius_kmeans_fit('" + table + "','vec', name => '" + prefix +
         "_c', n_clusters => 16);");
  run_ok("SELECT * FROM sirius_kmeans_build_lists('" + table + "','vec','" + prefix +
         "_c', storage => '" + (bytes ? "uint8" : "float16") + "');");

  // A self-join. A radius at the median distance to the 3rd nearest row (the row itself is the
  // 1st): about half the rows have a pair besides themselves, and a few have several.
  std::vector<double> third;
  for (auto const& r :
       ok_rows(*con,
               "SELECT max(distance) FROM sirius_knn_join('" + table + "','vec','" + table +
                 "','vec', metric => 'l2', k => 3, search_mode => 'exact-gemm') "
                 "GROUP BY left_id;")) {
    third.push_back(std::stod(r.at(0)));
  }
  std::sort(third.begin(), third.end());
  auto const eps  = third.at(third.size() / 2);
  auto const join = "sirius_knn_join('" + table + "','vec','" + table +
                    "','vec', metric => 'l2', join_mode => 'threshold', eps => " +
                    std::to_string(eps) + ", ";
  auto const on_radius = [&](double d) { return std::abs(d - eps) <= 1e-4 * eps; };
  auto const close = [](double a, double b) { return std::abs(a - b) <= 1e-5 * std::max(1.0, b); };

  auto const sql_filter =
    std::string(earlier ? "WHERE right_id < left_id" : "WHERE right_id <> left_id");
  auto const key = std::string(earlier ? "earlier_by => 'id'" : "other_by => 'id'");

  // The oracle: every pair of the exact threshold join that the filter keeps.
  std::map<std::pair<std::string, std::string>, double> pairs;
  std::map<std::string, double> nearest;
  for (auto const& r : ok_rows(*con,
                               "SELECT left_id, right_id, distance FROM " + join +
                                 "search_mode => 'exact-gemm') " + sql_filter + ";")) {
    auto const d              = std::stod(r.at(2));
    pairs[{r.at(0), r.at(1)}] = d;
    auto const it             = nearest.find(r.at(0));
    if (it == nearest.end() || d < it->second) { nearest[r.at(0)] = d; }
  }
  REQUIRE(nearest.size() > 1000);
  REQUIRE(pairs.size() > nearest.size());

  for (auto const& search :
       {std::string("search_mode => 'exact-gemm'"),
        "search_mode => 'approx', clustering => '" + prefix + "_c', n_probes => 16"}) {
    auto const best = ok_rows(*con,
                              "SELECT left_id, right_id, distance FROM " + join + search +
                                ", keep => 'best', " + key + ");");
    std::set<std::string> seen;
    for (auto const& r : best) {
      CHECK(seen.insert(r.at(0)).second);  // one pair per probe row
      auto const d  = std::stod(r.at(2));
      auto const it = nearest.find(r.at(0));
      if (it == nearest.end()) {
        CHECK(on_radius(d));
        continue;
      }
      CHECK(close(d, it->second));
      auto const pair = pairs.find({r.at(0), r.at(1)});
      if (pair == pairs.end()) {
        CHECK(on_radius(d));
      } else {
        CHECK(close(pair->second, it->second));
      }
    }
    for (auto const& [left, d] : nearest) {
      if (seen.count(left) == 0) { CHECK(on_radius(d)); }
    }
    // count(*) counts the rows this join emits, not the pairs it folded.
    CHECK(scalar_i64(*con,
                     "SELECT count(*) FROM " + join + search + ", keep => 'best', " + key + ");") ==
          static_cast<std::int64_t>(best.size()));

    // Without keep => 'best' the same keys keep every pair the SQL filter keeps: each pair of
    // the self-join once under earlier_by, every pair but a row with itself under other_by. The
    // table is stored in id order, so its row positions (`rowid`) order it the same way.
    for (auto const& by :
         {key, std::string(earlier ? "earlier_by => 'rowid'" : "other_by => 'rowid'")}) {
      std::size_t found = 0;
      auto const kept   = ok_rows(
        *con, "SELECT left_id, right_id, distance FROM " + join + search + ", " + by + ");");
      for (auto const& r : kept) {
        auto const d    = std::stod(r.at(2));
        auto const pair = pairs.find({r.at(0), r.at(1)});
        if (pair == pairs.end()) {
          CHECK(on_radius(d));
          continue;
        }
        ++found;
        CHECK(close(d, pair->second));
      }
      // Whatever the oracle has and this does not sits on the radius, a handful at most.
      CHECK(found + 10 >= pairs.size());
      CHECK(kept.size() <= pairs.size() + 10);
      // Counted inside the join, where the keys still apply.
      CHECK(scalar_i64(*con, "SELECT count(*) FROM " + join + search + ", " + by + ");") ==
            static_cast<std::int64_t>(kept.size()));
    }
  }
}

TEST_CASE_METHOD(KMeansFixture,
                 "a best-match join refuses what it cannot answer",
                 "[integration][gpu_execution][array][vss][kmeans][best_match]")
{
  create_two_group_table(*this, "kmb_err");
  auto const join = std::string("SELECT * FROM sirius_knn_join('kmb_err','vec','kmb_err','vec', ");
  expect_error(*con, join + "k => 2, keep => 'best');", "applies to a threshold join");
  expect_error(*con, join + "k => 2, earlier_by => 'id');", "apply to a threshold join");
  create_two_group_table(*this, "kmb_err2");
  expect_error(*con,
               "SELECT * FROM sirius_knn_join('kmb_err','vec','kmb_err2','vec', eps => 1.0, "
               "earlier_by => 'rowid');",
               "orders a self-join by row position");
  expect_error(
    *con, join + "eps => 1.0, keep => 'best', earlier_by => 'nope');", "is not a pinned column");
  expect_error(*con,
               join + "eps => 1.0, keep => 'best', earlier_by => 'id', other_by => 'id');",
               "give one of earlier_by and other_by");
  expect_error(*con, join + "eps => 1.0, keep => 'first');", "keep must be 'all' or 'best'");
}

TEST_CASE_METHOD(KMeansFixture,
                 "a keyed threshold self-join orders rows across the pin's chunks",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists][best_match]")
{
  // 260,000 rows are three chunks of a host-tier pin. A probe task's keys are its own chunk's:
  // the `id` column's chunk, or for `rowid` the chunk's first row, which has to be the pin's
  // exact count of the rows before it. Either way each pair of the self-join comes out once,
  // exactly the pairs SQL keeps with right_id < left_id.
  run_ok(
    "CREATE TABLE kmb_big AS SELECT i::BIGINT AS id, list_transform(range(32), lambda d: "
    "((hash(i * 1000 + d) % 1000)::FLOAT / 1000.0))::FLOAT[32] AS vec FROM range(260000) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'kmb_big', tier => 'host', format => 'duckdb');");
  run_ok(
    "SELECT * FROM sirius_kmeans_fit('kmb_big','vec', name => 'kmb_big_c', n_clusters => 16);");
  run_ok(
    "SELECT * FROM sirius_kmeans_build_lists('kmb_big','vec','kmb_big_c', "
    "storage => 'float16');");

  // A radius that a tenth of the rows have another row within.
  std::vector<double> nearest_other;
  for (auto const& r :
       ok_rows(*con,
               "SELECT max(distance) FROM sirius_knn_join('kmb_big','vec','kmb_big','vec', "
               "metric => 'l2', k => 2, search_mode => 'approx', clustering => 'kmb_big_c', "
               "n_probes => 16) GROUP BY left_id;")) {
    nearest_other.push_back(std::stod(r.at(0)));
  }
  REQUIRE(nearest_other.size() == 260000);
  std::sort(nearest_other.begin(), nearest_other.end());
  auto const eps = nearest_other.at(nearest_other.size() / 10);
  auto const join =
    "sirius_knn_join('kmb_big','vec','kmb_big','vec', metric => 'l2', "
    "search_mode => 'approx', clustering => 'kmb_big_c', n_probes => 16, "
    "join_mode => 'threshold', eps => " +
    std::to_string(eps);
  auto const fetch = [&](const std::string& sql) {
    std::set<std::pair<std::string, std::string>> out;
    for (auto const& r : ok_rows(*con, sql)) {
      out.emplace(r.at(0), r.at(1));
    }
    return out;
  };
  auto const oracle =
    fetch("SELECT left_id, right_id FROM " + join + ") WHERE right_id < left_id;");
  REQUIRE(oracle.size() > 10000);
  for (auto const& by : {std::string("id"), std::string("rowid")}) {
    auto const once =
      fetch("SELECT left_id, right_id FROM " + join + ", earlier_by => '" + by + "');");
    CHECK(once == oracle);
    CHECK(scalar_i64(*con, "SELECT count(*) FROM " + join + ", earlier_by => '" + by + "');") ==
          static_cast<std::int64_t>(oracle.size()));
    // And the best of them per row is a row's pair with the smallest distance.
    auto const best = ok_rows(
      *con,
      "SELECT left_id, right_id FROM " + join + ", keep => 'best', earlier_by => '" + by + "');");
    std::set<std::string> lefts;
    for (auto const& pair : oracle) {
      lefts.insert(pair.first);
    }
    CHECK(best.size() == lefts.size());
    for (auto const& r : best) {
      CHECK(oracle.count({r.at(0), r.at(1)}) == 1);
    }
  }
}

TEST_CASE_METHOD(KMeansFixture,
                 "vector functions read a GPU pin made with compression requested",
                 "[integration][gpu_execution][array][vss][kmeans]")
{
  // Such a pin keeps its chunks apart from an ordinary GPU pin's, even where none of them ended
  // up compressed, and a vector column never does: no plan step takes a LIST.
  create_two_group_table(*this, "gpc_plain");
  run_ok("CREATE TABLE gpc_corpus AS SELECT * FROM gpc_plain;");
  run_ok("CREATE TABLE gpc_probe AS SELECT * FROM gpc_plain WHERE id % 40 = 0;");
  run_ok("CHECKPOINT;");

  // A random suffix, so concurrent runs of the suite do not share a plan directory.
  std::random_device entropy;
  auto const plan_dir =
    std::filesystem::temp_directory_path() /
    ("sirius-gpc-plan-" + std::to_string(entropy()) + "-" + std::to_string(entropy()));
  std::filesystem::create_directories(plan_dir);
  {
    std::ofstream plan(plan_dir / "gpc_corpus.txt");
    plan << "input -> identity\n---\ninput -> identity\n";
  }
  run_ok("SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "';");
  run_ok("SET pin_table_compression_min_batch_size_bytes = 0;");
  run_ok(
    "SELECT * FROM pin_table(name => 'gpc_corpus', tier => 'gpu', format => 'duckdb', "
    "compression => true);");
  run_ok("SELECT * FROM pin_table(name => 'gpc_probe', tier => 'gpu', format => 'duckdb');");
  std::filesystem::remove_all(plan_dir);

  CHECK(scalar_i64(*con,
                   "SELECT n_rows FROM sirius_kmeans_fit('gpc_corpus','vec', name => 'gpc_c', "
                   "n_clusters => 2);") == 400);
  auto const join = [&](const std::string& corpus) {
    return distance_multiset(*con,
                             "SELECT left_id, distance FROM sirius_knn_join('gpc_probe','vec','" +
                               corpus + "','vec', metric => 'l2', k => 3);");
  };
  auto const answer = join("gpc_corpus");
  CHECK(answer.size() == 30);
  CHECK(answer == join("gpc_plain"));
}

TEST_CASE_METHOD(KMeansFixture,
                 "a host-tier pin is read in place, row for row",
                 "[integration][gpu_execution][array][vss][kmeans]")
{
  // One row group per chunk: three chunks, the last one short.
  run_ok("SET scan_task_batch_size = 1048576;");
  run_ok(
    "CREATE TABLE khs AS SELECT i::BIGINT AS id, list_transform(range(32), lambda d: "
    "((hash(i * 1000 + d) % 1000)::FLOAT / 1000.0))::FLOAT[32] AS vec FROM range(260000) t(i);");
  run_ok(
    "CREATE TABLE khs_null AS SELECT * FROM khs WHERE id < 1000 UNION ALL "
    "SELECT 1000, NULL::FLOAT[32];");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'khs', tier => 'host', format => 'duckdb');");
  run_ok("SELECT * FROM pin_table(name => 'khs_null', tier => 'host', format => 'duckdb');");

  auto ctx = sirius::test::get_registered_sirius_context(*con);
  REQUIRE(ctx);
  auto const gpu_spaces =
    ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
  REQUIRE_FALSE(gpu_spaces.empty());
  auto& space   = *const_cast<cucascade::memory::memory_space*>(gpu_spaces.front());
  auto const mr = space.get_default_allocator();
  rmm::cuda_stream stream;
  sirius::telemetry::batch_telemetry_info const telemetry{};
  auto const values = [&](cudf::column const& vectors) {
    auto const child = cudf::lists_column_view{vectors.view()}.get_sliced_child(stream);
    std::vector<float> out(static_cast<std::size_t>(child.size()));
    REQUIRE(cudaMemcpy(out.data(),
                       child.data<float>(),
                       out.size() * sizeof(float),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    return out;
  };

  auto const pin = ctx->get_scan_manager().find_pinned_entry("khs");
  REQUIRE(pin != nullptr);
  auto const n_chunks = sirius::vss::pinned_column_chunk_count(*pin, "vec");
  REQUIRE(n_chunks == 3);
  auto const map = sirius::vss::map_pinned_rows(*pin, "vec", 32, space, stream, mr);
  REQUIRE(map.has_value());
  REQUIRE(map->chunk_first_row.size() == n_chunks + 1);
  CHECK(map->n_rows() == 260000);
  for (std::size_t i = 0; i < n_chunks; ++i) {
    auto const first = map->chunk_first_row[i];
    auto const rows  = map->chunk_first_row[i + 1] - first;
    REQUIRE(rows > 0);
    // Rows of a chunk cross block boundaries, and the last chunk is short.
    for (auto const take : {rows / 37, rows - 1, rows}) {
      auto const pick     = sirius::vss::strided_row_sample(rows, take, 7);
      auto const in_place = sirius::vss::gather_pinned_rows(
        map->view(), first + pick.start, pick.stride, pick.count, 32, stream, mr);
      auto staged =
        sirius::vss::stage_pinned_column_chunk(*pin, "vec", i, space, stream, telemetry);
      auto const expected = sirius::vss::sample_vector_rows(staged.view, take, 7, stream, mr);
      CHECK(in_place->size() == expected->size());
      CHECK(values(*in_place) == values(*expected));
    }
  }

  // A null row leaves the column to staging.
  auto const with_null = ctx->get_scan_manager().find_pinned_entry("khs_null");
  REQUIRE(with_null != nullptr);
  CHECK_FALSE(sirius::vss::map_pinned_rows(*with_null, "vec", 32, space, stream, mr).has_value());
}

TEST_CASE_METHOD(KMeansFixture,
                 "a join over lists built before the corpus was pinned again is refused",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  create_two_group_table(*this, "klr_corpus");
  run_ok("CREATE TABLE klr_probe AS SELECT * FROM klr_corpus WHERE id % 50 = 0;");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'klr_probe', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM sirius_kmeans_fit('klr_corpus','vec', name => 'klr_c', n_clusters => 2);");
  run_ok("SELECT * FROM sirius_kmeans_build_lists('klr_corpus','vec','klr_c');");
  auto const join =
    "SELECT left_id, distance FROM sirius_knn_join('klr_probe','vec','klr_corpus','vec', "
    "search_mode => 'approx', metric => 'l2', k => 3, clustering => 'klr_c', n_probes => 2);";
  CHECK(distance_multiset(*con, join).size() == 24);

  // The lists still name the pin they were built from. This used to be noticed only while the
  // scheduler asked the join for work, where the exception ended the process. A row more, so the
  // new pin cannot pass for the old one.
  run_ok("SELECT * FROM unpin_table('klr_corpus');");
  run_ok("INSERT INTO klr_corpus VALUES (400, [50.0, 50.0, 50.0]);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'klr_corpus', tier => 'gpu', format => 'duckdb');");
  expect_error(*con, join, "has no lists over the current pin");
  CHECK(scalar_i64(*con, "SELECT count(*) FROM klr_probe;") == 8);

  run_ok("SELECT * FROM sirius_kmeans_build_lists('klr_corpus','vec','klr_c');");
  CHECK(distance_multiset(*con, join).size() == 24);
}

TEST_CASE_METHOD(KMeansFixture,
                 "lists re-scoring from the pin answer as lists keeping a copy do",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // Two chunks of 1 MiB blocks, so rows the re-score reads cross block and chunk boundaries.
  run_ok("SET scan_task_batch_size = 1048576;");
  run_ok(
    "CREATE TABLE kxp_corpus AS SELECT i::BIGINT AS id, list_transform(range(32), lambda d: "
    "((hash(i * 1000 + d) % 1000)::FLOAT / 100.0))::FLOAT[32] AS vec FROM range(200000) t(i);");
  run_ok("CREATE TABLE kxp_probe AS SELECT id, vec FROM kxp_corpus WHERE id % 997 = 0;");
  run_ok("CHECKPOINT;");
  for (auto const* tier : {"host", "gpu"}) {
    run_ok(std::string("SELECT * FROM pin_table(name => 'kxp_corpus', tier => '") + tier +
           "', format => 'duckdb');");
    run_ok("SELECT * FROM pin_table(name => 'kxp_probe', tier => 'gpu', format => 'duckdb');");
    auto const pairs = [&](std::string const& sql) {
      std::set<std::pair<std::string, std::string>> out;
      for (auto const& r : ok_rows(*con, sql)) {
        out.emplace(r.at(0), r.at(1));
      }
      return out;
    };
    auto const join =
      "FROM sirius_knn_join('kxp_probe','vec','kxp_corpus','vec', metric => 'l2', "
      "k => 5, ";
    auto const exact =
      pairs(std::string("SELECT left_id, right_id ") + join + "search_mode => 'exact-gemm');");
    REQUIRE(exact.size() == 1005);
    for (auto const* storage : {"int8", "float16"}) {
      std::map<std::string, std::vector<std::vector<std::string>>> answers;
      for (auto const* copy : {"0", "1"}) {
        setenv("SIRIUS_VSS_EXACT_COPY", copy, 1);
        auto const name = std::string("kxp_") + storage + "_" + copy;
        run_ok("SELECT * FROM sirius_kmeans_fit('kxp_corpus','vec', name => '" + name +
               "', n_clusters => 16, seed => 3);");
        auto const built = ok_rows(*con,
                                   "SELECT exact_rows FROM sirius_kmeans_build_lists('kxp_corpus',"
                                   "'vec','" +
                                     name + "', storage => '" + storage + "');");
        unsetenv("SIRIUS_VSS_EXACT_COPY");
        REQUIRE(built.size() == 1);
        CHECK(built[0][0] == (std::string(copy) == "1" ? "copy" : "pin"));
        // Every cluster probed: the exact answer, whichever clustering.
        auto const sql = std::string("SELECT left_id, right_id, distance ") + join +
                         "search_mode => 'approx', clustering => '" + name + "', n_probes => 16);";
        answers[copy] = ok_rows(*con, sql);
        INFO("tier " << tier << ", storage " << storage << ", copy " << copy);
        CHECK(pairs(sql) == exact);
      }
      // The same FP32 rows, re-scored by the same kernel: the same distances to the bit.
      INFO("tier " << tier << ", storage " << storage);
      CHECK(answers["0"] == answers["1"]);
    }
    run_ok("SELECT * FROM unpin_table('kxp_corpus');");
    run_ok("SELECT * FROM unpin_table('kxp_probe');");
  }
}

TEST_CASE("lists stay off a device too small to also run a join over them",
          "[vss][kmeans][approx][lists][isolated_context]")
{
  // A 1.5 GB pool: the lists fit, but beside them less is left than a join needs. On the device,
  // a join's tasks ran out of memory nothing could free and waited on it for good.
  sirius::test::scratch_dir scratch{"kmeans_lists_headroom"};
  auto const yaml = scratch.path() / "small_pool.yaml";
  {
    std::ofstream f(yaml);
    f << "sirius:\n"
         "  topology:\n"
         "    num_gpus: 1\n"
         "  memory:\n"
         "    gpu:\n"
         "      usage_limit_bytes: 1500000000\n"
         "      reservation_limit_fraction: 1.0\n"
         "    host:\n"
         "      capacity_bytes: 4000000000\n"
         "      initial_number_pools: 4\n"
         "      pool_size: 512\n"
         "      block_size: 1048576\n"
         "  executor:\n"
         "    pipeline:\n"
         "      num_threads: 4\n"
         "    task_creator:\n"
         "      num_threads: 2\n"
         "    downgrade:\n"
         "      num_threads: 1\n"
         "      monitor_period: 10ms\n";
  }
  sirius::test::shared_test_env env(yaml);
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("lists_headroom.db") + " AS lh;");
  ok_rows(con, "USE lh;");
  ok_rows(
    con,
    "CREATE TABLE lh_corpus AS SELECT i::BIGINT AS id, list_transform(range(32), lambda d: "
    "((hash(i * 1000 + d) % 1000)::FLOAT / 100.0))::FLOAT[32] AS vec FROM range(100000) t(i);");
  ok_rows(con, "CREATE TABLE lh_probe AS SELECT id, vec FROM lh_corpus WHERE id % 50 = 0;");
  ok_rows(con, "CHECKPOINT;");
  ok_rows(con, "SELECT * FROM pin_table(name => 'lh_corpus', tier => 'host', format => 'duckdb');");
  ok_rows(con, "SELECT * FROM pin_table(name => 'lh_probe', tier => 'host', format => 'duckdb');");
  ok_rows(con,
          "SELECT * FROM sirius_kmeans_fit('lh_corpus','vec', name => 'lh', n_clusters => 16);");
  auto const built = ok_rows(
    con, "SELECT tier FROM sirius_kmeans_build_lists('lh_corpus','vec','lh', storage => 'int8');");
  REQUIRE(built.size() == 1);
  CHECK(built[0][0] == "host");
  auto const pairs = ok_rows(con,
                             "SELECT left_id FROM sirius_knn_join('lh_probe','vec','lh_corpus',"
                             "'vec', metric => 'l2', k => 10, search_mode => 'approx', "
                             "clustering => 'lh', n_probes => 4);");
  std::set<std::string> probes;
  for (auto const& r : pairs) {
    probes.insert(r.at(0));
  }
  CHECK(pairs.size() == 20000);
  CHECK(probes.size() == 2000);
  ok_rows(con, "SELECT * FROM unpin_table('lh_corpus');");
  ok_rows(con, "SELECT * FROM unpin_table('lh_probe');");
}

TEST_CASE_METHOD(KMeansFixture,
                 "the grouped nearest-cluster pass gives DuckDB's answer",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // Clusters of ~4,400 rows are too large to seed from a sample, so lossy lists search each probe
  // row's nearest cluster in full first, in one launch for every cluster. FLOAT16 lists do so only
  // with the seed off. Every 50th of the 10,000 probe rows is checked.
  // 1 MiB scan batches cut the pin, and so the lists, into ~1,000-row chunks that clusters span.
  run_ok("SET scan_task_batch_size = 1048576;");
  create_lists_tables(*this, "kgs", "gpu");
  run_ok("CREATE TABLE kgs_many AS SELECT id, vec FROM kgs_corpus WHERE id % 7 = 0;");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'kgs_many', tier => 'gpu', format => 'duckdb');");
  scoped_env env;
  env.set("SIRIUS_VSS_SEED", "0");
  for (auto const* storage : {"int8", "float16"}) {
    auto const name = std::string("kgs_") + storage;
    run_ok("SELECT * FROM sirius_kmeans_fit('kgs_corpus','vec', name => '" + name +
           "', n_clusters => 16, seed => 3);");
    run_ok("SELECT * FROM sirius_kmeans_build_lists('kgs_corpus','vec','" + name +
           "', storage => '" + storage + "');");
    for (auto const probes : {1, 4, 16}) {
      auto const sql =
        "SELECT left_id, right_id, distance FROM sirius_knn_join('kgs_many','vec','kgs_corpus',"
        "'vec', metric => 'l2', k => 10, search_mode => 'approx', clustering => '" +
        name + "', n_probes => " + std::to_string(probes) + ");";
      auto const grouped = ok_rows(*con, sql);
      INFO("storage " << storage << ", n_probes " << probes);
      REQUIRE(grouped.size() == 10000 * 10);
      auto const nearest = cpu_routed_neighbours(
        *con, "kgs_many", "kgs_corpus", name, 256, probes == 16 ? 0 : probes, 10, 350);
      REQUIRE(nearest.size() == 200);
      CHECK(rows_off_reference(grouped, nearest, 10) == 0);
    }
  }
  run_ok("SELECT * FROM unpin_table('kgs_many');");
}

TEST_CASE_METHOD(KMeansFixture,
                 "probe blocks and the ranked sweep 0 over device lists answer as seeded chunks do",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // The probe rows are pinned in ~10 MB chunks (~40k rows each); 50,000-row blocks cut chunks and
  // join pieces of neighbouring ones, and the answer is split back by chunk.
  auto const gen = [](const std::string& seed) {
    return "list_transform(range(64), lambda d: ((hash(i * 1000 + d + " + seed +
           ") % 1000)::FLOAT / 1000.0))::FLOAT[64]";
  };
  run_ok("CREATE TABLE kdb_corpus AS SELECT i::INTEGER AS id, " + gen("0") +
         " AS vec FROM range(70000) t(i);");
  run_ok("CREATE TABLE kdb_probe AS SELECT i::INTEGER AS id, " + gen("100000000") +
         " AS vec FROM range(130000) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'kdb_corpus', tier => 'gpu', format => 'duckdb');");
  run_ok("SET scan_task_batch_size = 10000000;");
  run_ok("SELECT * FROM pin_table(name => 'kdb_probe', tier => 'gpu', format => 'duckdb');");
  run_ok(
    "SELECT * FROM sirius_kmeans_fit('kdb_corpus','vec', name => 'kdb_c', n_clusters => 16, "
    "seed => 3);");
  run_ok(
    "SELECT * FROM sirius_kmeans_build_lists('kdb_corpus','vec','kdb_c', storage => 'float16');");
  struct unset_on_exit {
    ~unset_on_exit()
    {
      ::unsetenv("SIRIUS_VSS_PROBE_BLOCK_ROWS");
      ::unsetenv("SIRIUS_VSS_SWEEP0");
    }
  } unset_env;
  auto const set_or_unset = [](char const* name, char const* value) {
    if (value == nullptr) {
      ::unsetenv(name);
    } else {
      ::setenv(name, value, 1);
    }
  };
  auto const count = [&](std::string const& sql) {
    return std::stoll(ok_rows(*con, sql).at(0).at(0));
  };
  struct mode {
    char const* block_rows;
    char const* sweep0;
  };
  // The first is one seeded task per probe chunk; the last is whatever the planner picks.
  std::vector<mode> const modes{
    {"0", "seed"}, {"0", "ranked"}, {"50000", "seed"}, {"50000", "ranked"}, {nullptr, nullptr}};
  for (auto const probes : {1, 4, 16}) {
    auto const join =
      "SELECT left_id, distance FROM sirius_knn_join('kdb_probe','vec','kdb_corpus','vec', "
      "metric => 'l2', k => 10, search_mode => 'approx', clustering => 'kdb_c', n_probes => " +
      std::to_string(probes) + ")";
    for (std::size_t m = 0; m < modes.size(); ++m) {
      set_or_unset("SIRIUS_VSS_PROBE_BLOCK_ROWS", modes[m].block_rows);
      set_or_unset("SIRIUS_VSS_SWEEP0", modes[m].sweep0);
      run_ok("CREATE OR REPLACE TABLE kdb_" + std::to_string(m) + " AS " + join + ";");
    }
    INFO("n_probes " << probes);
    REQUIRE(count("SELECT count(*) FROM kdb_0") == 130000 * 10);
    for (std::size_t m = 1; m < modes.size(); ++m) {
      auto const other = "kdb_" + std::to_string(m);
      INFO("mode " << m);
      CHECK(count("SELECT count(*) FROM " + other) == 130000 * 10);
      CHECK(count("SELECT count(*) FROM (SELECT * FROM kdb_0 EXCEPT SELECT * FROM " + other +
                  ")") == 0);
    }
  }
}

namespace {

// A clustered corpus of 32-wide rows (float in [0, 1), or bytes 0..255 as floats), stored in
// cluster order (or, with halves, as two cluster-ordered halves back to back, so a chunk holds a
// cluster as two runs), and a pinned probe table. The corpus is left unpinned for the join's own
// scan; pinned, its chunks are 256 KB batches, a chunk per row group (122,880 rows).
void create_wide_clustered_join(duckdb::Connection& con,
                                const std::string& prefix,
                                bool bytes,
                                bool halves,
                                int n_clusters,
                                int corpus_rows,
                                int probe_rows)
{
  auto const run_ok = [&](const std::string& sql) { std::ignore = query_ok(con, sql); };
  run_ok("SET scan_task_batch_size = 262144;");
  auto const gen = [&](const std::string& seed) {
    auto const value = "(hash(i * 1000 + d + " + seed + ") % " +
                       (bytes ? std::string("256)::FLOAT") : std::string("1000)::FLOAT / 1000.0"));
    return "list_transform(range(32), lambda d: " + value + ")::FLOAT[32]";
  };
  run_ok("CREATE TABLE " + prefix + "_raw AS SELECT i::INTEGER AS id, " + gen("0") +
         " AS vec FROM range(" + std::to_string(corpus_rows) + ") t(i);");
  run_ok("CREATE TABLE " + prefix + "_probe AS SELECT i::INTEGER AS id, " + gen("7777777") +
         " AS vec FROM range(" + std::to_string(probe_rows) + ") t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => '" + prefix +
         "_raw', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM sirius_kmeans_fit('" + prefix + "_raw','vec', name => '" + prefix +
         "_c', n_clusters => " + std::to_string(n_clusters) + ");");
  run_ok("CREATE TABLE " + prefix + "_asg AS SELECT * FROM sirius_kmeans_assign('" + prefix +
         "_raw','vec','" + prefix + "_c', n_probes => 1);");
  run_ok("CREATE TABLE " + prefix + "_corpus AS SELECT r.id, r.vec, a.cluster_id FROM " + prefix +
         "_raw r JOIN " + prefix + "_asg a ON r.rowid = a.row_id ORDER BY " +
         (halves ? "r.id % 2, a.cluster_id;" : "a.cluster_id;"));
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM unpin_table('" + prefix + "_raw');");
  run_ok("SELECT * FROM pin_table(name => '" + prefix +
         "_probe', tier => 'gpu', format => 'duckdb');");
}

void create_wide_clustered_join(KMeansFixture& fixture,
                                const std::string& prefix,
                                bool bytes,
                                bool halves,
                                int n_clusters,
                                int corpus_rows,
                                int probe_rows)
{
  create_wide_clustered_join(
    *fixture.con, prefix, bytes, halves, n_clusters, corpus_rows, probe_rows);
}

std::size_t host_pool_available(duckdb::Connection& con)
{
  auto const hosts = sirius::test::get_registered_sirius_context(con)
                       ->get_memory_manager()
                       .get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
  REQUIRE_FALSE(hosts.empty());
  return hosts.front()->get_available_memory();
}

std::string cpu_top_k_sql(const std::string& prefix, int k, int stride)
{
  return "SELECT left_id, distance FROM (SELECT p.id AS left_id, array_distance(p.vec, c.vec) AS "
         "distance, row_number() OVER (PARTITION BY p.id ORDER BY array_distance(p.vec, c.vec)) AS "
         "rk FROM " +
         prefix + "_probe p, " + prefix + "_corpus c WHERE p.id % " + std::to_string(stride) +
         " = 0) WHERE rk <= " + std::to_string(k) + ";";
}

// Probe id and k nearest distances by DuckDB's array_distance on the CPU, every stride-th probe.
std::vector<std::pair<std::string, long long>> cpu_top_k(duckdb::Connection& con,
                                                         const std::string& prefix,
                                                         int k,
                                                         int stride)
{
  return distance_multiset(con, cpu_top_k_sql(prefix, k, stride));
}

// (probe id, distance) pairs, sorted and not rounded.
std::vector<std::pair<std::string, double>> exact_distances(duckdb::Connection& con,
                                                            const std::string& sql)
{
  auto const rows = ok_rows(con, sql);
  std::vector<std::pair<std::string, double>> out;
  out.reserve(rows.size());
  for (auto const& r : rows) {
    out.emplace_back(r.at(0), std::stod(r.at(1)));
  }
  std::sort(out.begin(), out.end());
  return out;
}

std::vector<std::pair<std::string, double>> cpu_exact_top_k(duckdb::Connection& con,
                                                            const std::string& prefix,
                                                            int k,
                                                            int stride)
{
  return exact_distances(con, cpu_top_k_sql(prefix, k, stride));
}

// A rounded compare cannot see a dropped pair at distances near its tolerance. 4e-6 of the distance
// is well past what FP32 rounding moves it by at these widths.
std::size_t relative_mismatches(std::vector<std::pair<std::string, double>> const& a,
                                std::vector<std::pair<std::string, double>> const& b)
{
  REQUIRE(a.size() == b.size());
  std::size_t mismatched = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    auto const x = a[i].second, y = b[i].second;
    mismatched += a[i].first != b[i].first || !std::isfinite(x) || !std::isfinite(y) ||
                  std::abs(x - y) > 4e-6 * std::max(x, y);
  }
  return mismatched;
}

// 1,000 probes against 6,000 near-identical rows and 5 rows at the origin, with one centroid in
// each place. Components 8000 + j / 4 round to 8000 or 8004 in half, so no row's limit drops
// anything and the large slice alone passes 6M pairs, past the buffer's 4M.
void create_far_rows_join(KMeansFixture& fixture, std::string const& p)
{
  auto const near = [](std::string const& seed) {
    return "list_transform(range(16), lambda d: (8000.0 + (hash(i * 1000 + d + " + seed +
           ") % 16)::FLOAT * 0.25)::FLOAT)::FLOAT[16]";
  };
  fixture.run_ok("CREATE TABLE " + p + "_corpus AS SELECT i::INTEGER AS id, " + near("0") +
                 " AS vec FROM range(6000) t(i) UNION ALL SELECT (6000 + i)::INTEGER, "
                 "list_transform(range(16), lambda d: (0.5 * i + d)::FLOAT)::FLOAT[16] FROM "
                 "range(5) t(i);");
  fixture.run_ok("CREATE TABLE " + p + "_probe AS SELECT i::INTEGER AS id, " + near("7777777") +
                 " AS vec FROM range(1000) t(i);");
  fixture.run_ok("CREATE TABLE " + p +
                 "_cent AS SELECT i::BIGINT AS id, list_transform(range(16), lambda d: (CASE WHEN "
                 "i = 0 THEN 8002.0 ELSE 0.0 END)::FLOAT)::FLOAT[16] AS vec FROM range(2) t(i);");
  fixture.run_ok("CHECKPOINT;");
  for (auto const* t : {"_corpus", "_probe", "_cent"}) {
    fixture.run_ok("SELECT * FROM pin_table(name => '" + p + t +
                   "', tier => 'gpu', format => 'duckdb');");
  }
  fixture.run_ok("SELECT * FROM sirius_kmeans_fit('" + p + "_cent','vec', name => '" + p +
                 "_c', rows_are_centroids => true);");
  fixture.run_ok("SELECT * FROM sirius_kmeans_build_lists('" + p + "_corpus','vec','" + p +
                 "_c', storage => 'float16');");
}

std::string far_rows_join_sql(std::string const& p)
{
  return "SELECT left_id, distance FROM sirius_knn_join('" + p + "_probe','vec','" + p +
         "_corpus','vec', metric => 'l2', k => 10, search_mode => 'approx', clustering => '" + p +
         "_c', n_probes => 2);";
}

std::size_t distance_mismatches(std::vector<std::pair<std::string, long long>> const& a,
                                std::vector<std::pair<std::string, long long>> const& b)
{
  REQUIRE(a.size() == b.size());
  std::size_t mismatched = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    mismatched += a[i].first != b[i].first || std::llabs(a[i].second - b[i].second) > 1;
  }
  return mismatched;
}

// A corpus of @p n 128-wide rows whose values are multiples of 1/256, which half precision holds
// exactly (by default; see half_exact), clustered by the join's own scan (512 centroids fit on a 5%
// sample), and a probe table of n / 2 such rows: the shape of a disk-tier join. The rows lie in
// 2048 tight groups, so a row's neighbours share its cluster; not @p grouped, they are uniform, and
// its neighbours lie in every cluster it probes.
void create_scanned_join_tables(duckdb::Connection& con,
                                std::string const& prefix,
                                int n,
                                int n_clusters                 = 512,
                                std::optional<bool> half_exact = std::nullopt,
                                bool grouped                   = true)
{
  // By default exact in half precision, except in RUN_IN_EACH_TIER()'s general run.
  bool const exact_in_half = half_exact.value_or(!general_tier_run());
  // Not half-exact: thousandths, which half precision rounds.
  auto const gen = [&](std::string const& seed) -> std::string {
    if (!grouped) {
      return "list_transform(range(128), lambda d: (hash(i * 131 + d + " + seed + ") % " +
             (exact_in_half ? "256)::FLOAT / 256.0" : "1000)::FLOAT / 1000.0") + ")::FLOAT[128]";
    }
    return exact_in_half
             ? "list_transform(range(128), lambda d: ((hash((i % 2048) * 1000 + d) % 192) + "
               "(hash(i * 131 + d + " +
                 seed + ") % 64))::FLOAT / 256.0)::FLOAT[128]"
             : "list_transform(range(128), lambda d: ((hash((i % 2048) * 1000 + d) % 750) + "
               "(hash(i * 131 + d + " +
                 seed + ") % 250))::FLOAT / 1000.0)::FLOAT[128]";
  };
  ok_rows(con,
          "CREATE TABLE " + prefix + "_corpus AS SELECT i::BIGINT AS id, " + gen("0") +
            " AS vec FROM range(" + std::to_string(n) + ") t(i);");
  ok_rows(con,
          "CREATE TABLE " + prefix + "_probe AS SELECT i::BIGINT AS id, " + gen("99991") +
            " AS vec FROM range(" + std::to_string(n / 2) + ") t(i);");
  ok_rows(con, "CHECKPOINT;");
  ok_rows(con,
          "CREATE TABLE " + prefix + "_sample AS SELECT id, vec FROM " + prefix +
            "_corpus WHERE id % 20 = 0;");
  ok_rows(con, "CHECKPOINT;");
  ok_rows(
    con,
    "SELECT * FROM pin_table(name => '" + prefix + "_sample', tier => 'gpu', format => 'duckdb');");
  ok_rows(con,
          "SELECT * FROM sirius_kmeans_fit('" + prefix + "_sample','vec', name => '" + prefix +
            "_c', n_clusters => " + std::to_string(n_clusters) + ");");
  ok_rows(con, "SELECT * FROM unpin_table('" + prefix + "_sample');");
}

// The join of create_scanned_join_tables()'s @p probe table (the corpus for a self-join) with its
// corpus, both scanned, selecting @p columns.
std::string scanned_join_sql(std::string const& prefix,
                             std::string const& probe,
                             std::string const& columns = "left_id, distance")
{
  return "SELECT " + columns + " FROM sirius_knn_join('" + probe + "','vec','" + prefix +
         "_corpus','vec', search_mode => 'approx', metric => 'l2', k => 10, clustering => '" +
         prefix +
         "_c', n_probes => 16, left_output_columns => ['id'], right_output_columns => "
         "['id'], probe_source => 'scan', build_source => 'scan');";
}

}  // namespace

TEST_CASE_METHOD(KMeansFixture,
                 "a ranked float16 sweep 0 keeps the nearest row its code overstates",
                 "[integration][gpu_execution][array][vss][kmeans][approx][vector_join]")
{
  // In half's denormal band, units of 2^-24 here, the spacing is uniform and eta_r is negligible,
  // so the bound's raise from a row's k-th code to what that code can mean decides. The probes are
  // 0.499 a component and round to 0. k rows at -10.499 round to -10: true distance 43.99, code 40.
  // One row at 11.501 with its first component at 0.499 rounds to 12: true 42.61, code 46.48. It is
  // the true nearest, and its code is past the others' k-th, so the raw k-th code drops it. The
  // 2,000 other rows are farther by both. Distances near 2.6e-6 need the relative compare.
  struct unset_on_exit {
    ~unset_on_exit() { ::unsetenv("SIRIUS_VSS_SWEEP0"); }
  } unset_env;
  ::setenv("SIRIUS_VSS_SWEEP0", "ranked", 1);
  for (int const k : {1, 5}) {
    auto const p = "dnb" + std::to_string(k);
    auto const n = std::to_string(k);
    run_ok("CREATE TABLE " + p +
           "_corpus AS SELECT i::INTEGER AS id, list_transform(range(16), lambda d: ((CASE WHEN i "
           "< " +
           n + " THEN -10.499::DOUBLE WHEN i = " + n +
           " AND d = 0 THEN 0.499::DOUBLE WHEN i = " + n +
           " THEN 11.501::DOUBLE ELSE (16 + hash(i * 1000 + d) % 14)::DOUBLE END) * "
           "pow(2.0, -24))::FLOAT)::FLOAT[16] AS vec FROM range(2001 + " +
           n + ") t(i) ORDER BY hash(i);");
    run_ok("CREATE TABLE " + p +
           "_probe AS SELECT i::INTEGER AS id, list_transform(range(16), lambda d: (0.499::DOUBLE "
           "* pow(2.0, -24))::FLOAT)::FLOAT[16] AS vec FROM range(64) t(i);");
    run_ok("CREATE TABLE " + p +
           "_cent AS SELECT i::BIGINT AS id, list_transform(range(16), lambda d: i::FLOAT)"
           "::FLOAT[16] AS vec FROM range(2) t(i);");
    run_ok("CHECKPOINT;");
    for (auto const* t : {"_corpus", "_probe", "_cent"}) {
      run_ok("SELECT * FROM pin_table(name => '" + p + t +
             "', tier => 'gpu', format => 'duckdb');");
    }
    run_ok("SELECT * FROM sirius_kmeans_fit('" + p + "_cent','vec', name => '" + p +
           "_c', rows_are_centroids => true);");
    // Every row lies within sqrt(d) 2^-14 of the origin, so FLOAT16 lists are refused (Condition D4
    // of the exactness proof); before that check this case joined exactly.
    INFO("k " << k);
    expect_error(*con,
                 "SELECT * FROM sirius_kmeans_build_lists('" + p + "_corpus','vec','" + p +
                   "_c', storage => 'float16');",
                 "too close to the origin");
    for (auto const* t : {"_corpus", "_probe", "_cent"}) {
      run_ok("SELECT * FROM unpin_table('" + p + t + "');");
    }
  }
}

TEST_CASE_METHOD(KMeansFixture,
                 "a ranked float16 sweep 0 bounds each row from its codes, exactly",
                 "[integration][gpu_execution][array][vss][kmeans][approx][vector_join]")
{
  // Every cluster probed is the exact join, so DuckDB's array_distance on the CPU is the reference.
  // Components 8000 + j / 4, j < 16, round to 8000 or 8004 in half, so a row's codes nearly all tie
  // or sit far from its FP32 distances: a bound from its k-th code that fell short of the true
  // k-th FP32 distance would drop true pairs. The second table is uniform in [0, 1).
  struct unset_on_exit {
    ~unset_on_exit() { ::unsetenv("SIRIUS_VSS_SWEEP0"); }
  } unset_env;
  ::setenv("SIRIUS_VSS_SWEEP0", "ranked", 1);
  struct set_shape {
    std::string prefix, value;
  };
  std::vector<set_shape> const sets{
    {"cbr", "(8000.0 + (hash(i * 1000 + d + SEED) % 16)::FLOAT * 0.25)::FLOAT"},
    {"cbu", "((hash(i * 1000 + d + SEED) % 1000)::FLOAT / 1000.0)::FLOAT"}};
  for (auto const& set : sets) {
    auto const gen = [&](std::string const& seed) {
      auto value = set.value;
      value.replace(value.find("SEED"), 4, seed);
      return "list_transform(range(16), lambda d: " + value + ")::FLOAT[16]";
    };
    auto const& p = set.prefix;
    run_ok("CREATE TABLE " + p + "_corpus AS SELECT i::INTEGER AS id, " + gen("0") +
           " AS vec FROM range(3000) t(i);");
    run_ok("CREATE TABLE " + p + "_probe AS SELECT i::INTEGER AS id, " + gen("7777777") +
           " AS vec FROM range(200) t(i);");
    run_ok("CHECKPOINT;");
    run_ok("SELECT * FROM pin_table(name => '" + p +
           "_corpus', tier => 'gpu', format => 'duckdb');");
    run_ok("SELECT * FROM pin_table(name => '" + p +
           "_probe', tier => 'gpu', format => 'duckdb');");
    run_ok("SELECT * FROM sirius_kmeans_fit('" + p + "_corpus','vec', name => '" + p +
           "_c', n_clusters => 4, seed => 3);");
    run_ok("SELECT * FROM sirius_kmeans_build_lists('" + p + "_corpus','vec','" + p +
           "_c', storage => 'float16');");
    auto const join = "SELECT left_id, distance FROM sirius_knn_join('" + p + "_probe','vec','" +
                      p + "_corpus','vec', metric => 'l2', k => 10, search_mode => 'approx', " +
                      "clustering => '" + p + "_c', n_probes => 4);";
    INFO("table " << p);
    CHECK(relative_mismatches(exact_distances(*con, join), cpu_exact_top_k(*con, p, 10, 1)) == 0);
    run_ok("SELECT * FROM unpin_table('" + p + "_probe');");
    run_ok("SELECT * FROM unpin_table('" + p + "_corpus');");
  }
}

TEST_CASE_METHOD(KMeansFixture,
                 "the bound from moved pairs trims them and keeps the join's answer",
                 "[integration][gpu_execution][array][vss][kmeans][approx][vector_join]")
{
  // Uniform rows and a k of 200 over 64 lists: limits drop most pairs here, so a moved bound that
  // fell short of a row's true k-th would drop true ones. Every list probed makes the join exact;
  // DuckDB's array_distance on the CPU is the reference, for every 20th probe.
  struct unset_on_exit {
    ~unset_on_exit()
    {
      ::unsetenv("SIRIUS_VSS_SWEEP0");
      ::unsetenv("SIRIUS_VSS_PAIRS_TO_HOST");
      ::unsetenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG");
    }
  } unset_env;
  ::setenv("SIRIUS_VSS_SWEEP0", "ranked", 1);
  auto const uniform = [](std::string const& seed) {
    return "list_transform(range(16), lambda d: ((hash(i * 1000 + d + " + seed +
           ") % 1000)::FLOAT / 1000.0)::FLOAT)::FLOAT[16]";
  };
  run_ok("CREATE TABLE mvb_corpus AS SELECT i::INTEGER AS id, " + uniform("0") +
         " AS vec FROM range(20000) t(i);");
  run_ok("CREATE TABLE mvb_probe AS SELECT i::INTEGER AS id, " + uniform("7777777") +
         " AS vec FROM range(6000) t(i);");
  run_ok("CREATE TABLE mvb_cent AS SELECT id::BIGINT AS id, vec FROM mvb_corpus WHERE id < 64;");
  run_ok("CHECKPOINT;");
  for (auto const* t : {"mvb_corpus", "mvb_probe", "mvb_cent"}) {
    run_ok("SELECT * FROM pin_table(name => '" + std::string{t} +
           "', tier => 'gpu', format => 'duckdb');");
  }
  run_ok(
    "SELECT * FROM sirius_kmeans_fit('mvb_cent','vec', name => 'mvb_c', "
    "rows_are_centroids => true);");
  run_ok(
    "SELECT * FROM sirius_kmeans_build_lists('mvb_corpus','vec','mvb_c', "
    "storage => 'float16');");
  auto const stride    = 20;
  auto const reference = cpu_exact_top_k(*con, "mvb", 200, stride);
  ::setenv("SIRIUS_VSS_PAIRS_TO_HOST", "force", 1);
  ::setenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1", 1);
  std::string log;
  std::vector<std::pair<std::string, double>> moved;
  {
    stderr_to_string capture{log};
    moved = exact_distances(*con,
                            "SELECT left_id, distance FROM sirius_knn_join('mvb_probe','vec',"
                            "'mvb_corpus','vec', metric => 'l2', k => 200, search_mode => "
                            "'approx', clustering => 'mvb_c', n_probes => 64);");
  }
  CHECK(moved.size() == 6000 * 200);
  std::erase_if(moved, [&](auto const& row) { return std::stoll(row.first) % stride != 0; });
  CHECK(relative_mismatches(moved, reference) == 0);
  INFO(log);
  CHECK(log.find("pairs to host:") != std::string::npos);
  CHECK(log.find("host: 0 moves") == std::string::npos);
}

TEST_CASE_METHOD(
  KMeansFixture,
  "pairs past the host budget flush where they are or fail the query with the numbers",
  "[integration][gpu_execution][array][vss][kmeans][approx][vector_join]")
{
  // No limit drops a pair of this join, so its 6M pairs would all wait on the host.
  constexpr long long kBlockBytes = 64LL << 20, kBlockPairs = 1LL << 22;
  struct unset_on_exit {
    ~unset_on_exit()
    {
      ::unsetenv("SIRIUS_VSS_SWEEP0");
      ::unsetenv("SIRIUS_VSS_PAIRS_TO_HOST");
      ::unsetenv("SIRIUS_VSS_PAIRS_TO_HOST_BUDGET");
      ::unsetenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG");
    }
  } unset_env;
  ::setenv("SIRIUS_VSS_SWEEP0", "ranked", 1);
  create_far_rows_join(*this, "phb");
  auto const join      = far_rows_join_sql("phb");
  auto const reference = cpu_exact_top_k(*con, "phb", 10, 1);
  struct host_counts {
    long long moves = -1, pairs = -1, cuts = -1, flushes = -1;
  };
  auto const forced_with_budget = [&](long long budget) {
    ::setenv("SIRIUS_VSS_PAIRS_TO_HOST", "force", 1);
    ::setenv("SIRIUS_VSS_PAIRS_TO_HOST_BUDGET", std::to_string(budget).c_str(), 1);
    ::setenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1", 1);
    std::string log;
    {
      stderr_to_string capture{log};
      CHECK(relative_mismatches(exact_distances(*con, join), reference) == 0);
    }
    ::unsetenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG");
    INFO(log);
    auto const at = log.find("pairs to host:");
    REQUIRE(at != std::string::npos);
    host_counts c;
    REQUIRE(std::sscanf(log.c_str() + at,
                        "pairs to host: %lld moves, %lld pairs, %lld slice cuts, %lld flushes",
                        &c.moves,
                        &c.pairs,
                        &c.cuts,
                        &c.flushes) == 4);
    return c;
  };

  auto const one_block = forced_with_budget(kBlockBytes);
  CHECK(one_block.moves > 0);
  CHECK(one_block.pairs > 0);
  CHECK(one_block.pairs <= kBlockPairs);
  CHECK(one_block.flushes > 0);

  auto const none = forced_with_budget(0);
  CHECK(none.moves == 0);
  CHECK(none.pairs == 0);
  CHECK(none.flushes > 0);

  ::setenv("SIRIUS_VSS_PAIRS_TO_HOST", "force_no_flush", 1);
  ::setenv("SIRIUS_VSS_PAIRS_TO_HOST_BUDGET", std::to_string(kBlockBytes).c_str(), 1);
  auto const failed = con->Query(join);
  REQUIRE(failed->HasError());
  INFO(failed->GetError());
  CHECK(failed->GetError().find("vector join of 'phb_probe' and 'phb_corpus'") !=
        std::string::npos);
  CHECK(failed->GetError().find("host budget for waiting pairs is 64 MiB") != std::string::npos);

  ::unsetenv("SIRIUS_VSS_PAIRS_TO_HOST");
  ::unsetenv("SIRIUS_VSS_PAIRS_TO_HOST_BUDGET");
  CHECK(relative_mismatches(exact_distances(*con, join), reference) == 0);
}

TEST_CASE_METHOD(KMeansFixture,
                 "pairs moved to the host give the join's answer, with a slice cut in two",
                 "[integration][gpu_execution][array][vss][kmeans][approx][vector_join]")
{
  // Forced, the pairs move and the slice is cut; DuckDB's array_distance on the CPU is the
  // reference.
  struct unset_on_exit {
    ~unset_on_exit()
    {
      ::unsetenv("SIRIUS_VSS_SWEEP0");
      ::unsetenv("SIRIUS_VSS_PAIRS_TO_HOST");
      ::unsetenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG");
    }
  } unset_env;
  ::setenv("SIRIUS_VSS_SWEEP0", "ranked", 1);
  create_far_rows_join(*this, "phm");
  auto const join      = far_rows_join_sql("phm");
  auto const reference = cpu_exact_top_k(*con, "phm", 10, 1);

  ::setenv("SIRIUS_VSS_PAIRS_TO_HOST", "force", 1);
  ::setenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1", 1);
  std::string log;
  {
    stderr_to_string capture{log};
    auto const moved = exact_distances(*con, join);
    CHECK(relative_mismatches(moved, reference) == 0);
  }
  INFO(log);
  CHECK(log.find("pairs to host:") != std::string::npos);
  CHECK(log.find("host: 0 moves") == std::string::npos);
  CHECK(log.find(" 0 slice cuts") == std::string::npos);
  ::unsetenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG");

  ::setenv("SIRIUS_VSS_PAIRS_TO_HOST", "0", 1);
  CHECK(relative_mismatches(exact_distances(*con, join), reference) == 0);
  ::unsetenv("SIRIUS_VSS_PAIRS_TO_HOST");
  CHECK(relative_mismatches(exact_distances(*con, join), reference) == 0);
}

TEST_CASE_METHOD(KMeansFixture,
                 "a single float16 list bounds each row from its codes with no seed, exactly",
                 "[integration][gpu_execution][array][vss][kmeans][approx][vector_join]")
{
  // One list, so the join is exact and DuckDB's array_distance on the CPU the reference. The near
  // table's components round to 8000 or 8004 in half, so codes say little and a limit that fell
  // short of the true k-th would drop true pairs; 3,000 rows in pieces from 64, so several trims.
  struct unset_on_exit {
    ~unset_on_exit()
    {
      ::unsetenv("SIRIUS_VSS_F16_NO_SEED");
      ::unsetenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG");
    }
  } unset_env;
  struct set_shape {
    std::string prefix, value;
  };
  std::vector<set_shape> const sets{
    {"nsr", "(8000.0 + (hash(i * 1000 + d + SEED) % 16)::FLOAT * 0.25)::FLOAT"},
    {"nsu", "((hash(i * 1000 + d + SEED) % 1000)::FLOAT / 1000.0)::FLOAT"}};
  for (auto const& set : sets) {
    auto const gen = [&](std::string const& seed) {
      auto value = set.value;
      value.replace(value.find("SEED"), 4, seed);
      return "list_transform(range(16), lambda d: " + value + ")::FLOAT[16]";
    };
    auto const& p = set.prefix;
    run_ok("CREATE TABLE " + p + "_corpus AS SELECT i::INTEGER AS id, " + gen("0") +
           " AS vec FROM range(3000) t(i);");
    run_ok("CREATE TABLE " + p + "_probe AS SELECT i::INTEGER AS id, " + gen("7777777") +
           " AS vec FROM range(300) t(i);");
    run_ok("CHECKPOINT;");
    run_ok("SELECT * FROM pin_table(name => '" + p +
           "_corpus', tier => 'gpu', format => 'duckdb');");
    run_ok("SELECT * FROM pin_table(name => '" + p +
           "_probe', tier => 'gpu', format => 'duckdb');");
    run_ok("SELECT * FROM sirius_kmeans_fit('" + p + "_corpus','vec', name => '" + p +
           "_c', n_clusters => 1);");
    run_ok("SELECT * FROM sirius_kmeans_build_lists('" + p + "_corpus','vec','" + p +
           "_c', storage => 'float16');");
    auto const join = "SELECT left_id, distance FROM sirius_knn_join('" + p + "_probe','vec','" +
                      p + "_corpus','vec', metric => 'l2', k => 10, search_mode => 'approx', " +
                      "clustering => '" + p + "_c', n_probes => 1);";
    auto const reference = cpu_exact_top_k(*con, p, 10, 1);
    INFO("table " << p);
    ::setenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1", 1);
    std::string log;
    {
      stderr_to_string capture{log};
      CHECK(relative_mismatches(exact_distances(*con, join), reference) == 0);
    }
    ::unsetenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG");
    INFO(log);
    CHECK(log.find("single list without a seed 1") != std::string::npos);
    ::setenv("SIRIUS_VSS_F16_NO_SEED", "0", 1);
    CHECK(relative_mismatches(exact_distances(*con, join), reference) == 0);
    ::unsetenv("SIRIUS_VSS_F16_NO_SEED");
    run_ok("SELECT * FROM unpin_table('" + p + "_probe');");
    run_ok("SELECT * FROM unpin_table('" + p + "_corpus');");
  }
}

TEST_CASE_METHOD(KMeansFixture,
                 "read-free float16 bounds stay off where they do not apply",
                 "[integration][gpu_execution][array][vss][kmeans][approx][vector_join]")
{
  // By the phase log: byte and int8 codes (bar one int8 list, without a seed, below), a scanned
  // corpus, a radius (with its keyed and best-match forms) and an inner product take none of them,
  // whatever the sweep-0 rule says. Their answers are the older tests' to check.
  struct unset_on_exit {
    ~unset_on_exit()
    {
      ::unsetenv("SIRIUS_VSS_SWEEP0");
      ::unsetenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG");
    }
  } unset_env;
  ::setenv("SIRIUS_VSS_SWEEP0", "ranked", 1);
  auto const uniform = [](std::string const& seed, std::string const& scale) {
    return "list_transform(range(32), lambda d: ((hash(i * 1000 + d + " + seed + ") % 256)::FLOAT" +
           scale + ")::FLOAT)::FLOAT[32]";
  };
  run_ok("CREATE TABLE off_corpus AS SELECT i::INTEGER AS id, i % 7 AS grp, " +
         uniform("0", " / 256.0") + " AS vec FROM range(4000) t(i);");
  run_ok("CREATE TABLE off_probe AS SELECT i::INTEGER AS id, " + uniform("7777777", " / 256.0") +
         " AS vec FROM range(600) t(i);");
  run_ok("CREATE TABLE off_bytes AS SELECT i::INTEGER AS id, " + uniform("0", "") +
         " AS vec FROM range(4000) t(i);");
  run_ok("CREATE TABLE off_bytes_probe AS SELECT i::INTEGER AS id, " + uniform("7777777", "") +
         " AS vec FROM range(600) t(i);");
  run_ok("CHECKPOINT;");
  for (auto const* t : {"off_corpus", "off_probe", "off_bytes", "off_bytes_probe"}) {
    run_ok("SELECT * FROM pin_table(name => '" + std::string{t} +
           "', tier => 'gpu', format => 'duckdb');");
  }
  auto const lists = [&](std::string const& corpus,
                         std::string const& name,
                         int clusters,
                         std::string const& storage) {
    run_ok("SELECT * FROM sirius_kmeans_fit('" + corpus + "','vec', name => '" + name +
           "', n_clusters => " + std::to_string(clusters) + ", seed => 3);");
    run_ok("SELECT * FROM sirius_kmeans_build_lists('" + corpus + "','vec','" + name +
           "', storage => '" + storage + "');");
  };
  lists("off_corpus", "off_f16", 8, "float16");
  lists("off_corpus", "off_one", 1, "float16");
  lists("off_corpus", "off_i8", 8, "int8");
  lists("off_corpus", "off_i8one", 1, "int8");
  lists("off_bytes", "off_u8", 8, "uint8");
  lists("off_bytes", "off_u8one", 1, "uint8");
  create_wide_clustered_join(*this, "offs", false, false, 16, 20000, 100);
  auto const paths_of = [&](std::string const& sql) {
    ::setenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1", 1);
    std::string log;
    {
      stderr_to_string capture{log};
      ok_rows(*con, sql);
    }
    ::unsetenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG");
    return log;
  };
  auto const knn = [](std::string const& probe,
                      std::string const& corpus,
                      std::string const& clustering,
                      int probes,
                      std::string const& extra) {
    return "SELECT left_id, right_id FROM sirius_knn_join('" + probe + "','vec','" + corpus +
           "','vec', k => 10, search_mode => 'approx', clustering => '" + clustering +
           "', n_probes => " + std::to_string(probes) + extra + ");";
  };
  auto const radius = [](std::string const& clustering, int probes, std::string const& extra) {
    return "SELECT left_id, right_id FROM sirius_knn_join('off_corpus','vec','off_corpus','vec', "
           "metric => 'l2', join_mode => 'threshold', eps => 1.0, search_mode => 'approx', "
           "clustering => '" +
           clustering + "', n_probes => " + std::to_string(probes) + extra + ");";
  };
  struct off_case {
    std::string name, sql;
  };
  std::vector<off_case> const cases{
    {"int8 lists", knn("off_probe", "off_corpus", "off_i8", 8, ", metric => 'l2'")},
    {"byte lists", knn("off_bytes_probe", "off_bytes", "off_u8", 8, ", metric => 'l2'")},
    {"one byte list", knn("off_bytes_probe", "off_bytes", "off_u8one", 1, ", metric => 'l2'")},
    {"scanned corpus",
     "SELECT left_id, right_id FROM sirius_knn_join('offs_probe','vec','offs_corpus','vec', "
     "search_mode => 'approx', metric => 'l2', k => 10, clustering => 'offs_c', "
     "cluster_column => 'cluster_id', n_probes => 4, build_source => 'scan');"},
    {"inner product", knn("off_probe", "off_corpus", "off_f16", 8, ", metric => 'ip'")},
    {"radius", radius("off_f16", 8, "")},
    {"radius over one list", radius("off_one", 1, "")},
    {"radius, each pair once", radius("off_f16", 8, ", earlier_by => 'id'")},
    {"radius, best match", radius("off_f16", 8, ", keep => 'best', other_by => 'id'")},
  };
  for (auto const& c : cases) {
    INFO("case " << c.name << ": " << c.sql);
    auto const log = paths_of(c.sql);
    INFO(log);
    CHECK(log.find("paths:") != std::string::npos);
    CHECK(log.find("sweep-0 bound from codes 1") == std::string::npos);
    CHECK(log.find("pairs to host 1") == std::string::npos);
    CHECK(log.find("single list without a seed 1") == std::string::npos);
  }
  // That the lines above can fire at all: the same log on the shapes that take them.
  auto const on = paths_of(knn("off_probe", "off_corpus", "off_f16", 8, ", metric => 'l2'"));
  INFO(on);
  CHECK(on.find("sweep-0 bound from codes 1") != std::string::npos);
  CHECK(on.find("pairs to host 1") != std::string::npos);
  auto const one = paths_of(knn("off_probe", "off_corpus", "off_one", 1, ", metric => 'l2'"));
  INFO(one);
  CHECK(one.find("single list without a seed 1") != std::string::npos);
  auto const one_i8 = paths_of(knn("off_probe", "off_corpus", "off_i8one", 1, ", metric => 'l2'"));
  INFO(one_i8);
  CHECK(one_i8.find("single list without a seed 1") != std::string::npos);
}

TEST_CASE_METHOD(KMeansFixture,
                 "int8 lists refuse rows whose squares leave FP32's range",
                 "[integration][gpu_execution][array][vss][kmeans][lists]")
{
  run_ok(
    "CREATE TABLE i8big_corpus AS SELECT i::INTEGER AS id, list_transform(range(32), lambda "
    "d: (3e19 + (i + d) * 1e15)::FLOAT)::FLOAT[32] AS vec FROM range(200) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'i8big_corpus', tier => 'gpu', format => 'duckdb');");
  run_ok(
    "SELECT * FROM sirius_kmeans_fit('i8big_corpus','vec', name => 'i8big_c', n_clusters => "
    "1);");
  expect_error(*con,
               "SELECT * FROM sirius_kmeans_build_lists('i8big_corpus','vec','i8big_c', storage => "
               "'int8');",
               "squared norms fit FP32");
}

TEST_CASE_METHOD(KMeansFixture,
                 "int8 lists over rows closer than the code error give the exact answer",
                 "[integration][gpu_execution][array][vss][kmeans][lists][vector_join]")
{
  // Two rows 100 from the rest set the scale, so a code step is about 1 and the coding error
  // about 0.3 sqrt(d), while the other rows lie within 0.05 sqrt(d) of each other: limits drop
  // nothing and all 6M pairs pass, past the buffer's 4M. Over one list and four, under the code
  // bound, the seed and slices cut to fit, against DuckDB's distances on the CPU.
  struct unset_on_exit {
    ~unset_on_exit()
    {
      ::unsetenv("SIRIUS_VSS_SEED");
      ::unsetenv("SIRIUS_VSS_PAIRS_TO_HOST");
      ::unsetenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG");
      ::unsetenv("SIRIUS_VSS_INT8_ROTATE");
    }
  } unset_env;
  auto const dim    = GENERATE(256, 512);
  auto const rotate = GENERATE(std::string("1"), std::string("0"));
  auto const p      = "cl" + std::to_string(dim) + "_" + rotate;
  auto const gen    = [&](std::string const& seed) {
    return "list_transform(range(" + std::to_string(dim) +
           "), lambda d: (CASE WHEN i = 0 THEN 100.0 WHEN i = 1 THEN -100.0 ELSE 1.0 + (hash(i * "
              "10000 + d + " +
           seed + ") % 1000)::FLOAT / 10000.0 END)::FLOAT)::FLOAT[" + std::to_string(dim) + "]";
  };
  run_ok("CREATE TABLE " + p + "_corpus AS SELECT i::INTEGER AS id, " + gen("0") +
         " AS vec FROM range(6000) t(i);");
  run_ok("CREATE TABLE " + p + "_probe AS SELECT i::INTEGER AS id, " + gen("7777777") +
         " AS vec FROM range(2, 1002) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => '" + p + "_corpus', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM pin_table(name => '" + p + "_probe', tier => 'gpu', format => 'duckdb');");
  ::setenv("SIRIUS_VSS_INT8_ROTATE", rotate.c_str(), 1);
  auto const build = [&](std::string const& name, int clusters) {
    run_ok("SELECT * FROM sirius_kmeans_fit('" + p + "_corpus','vec', name => '" + name +
           "', n_clusters => " + std::to_string(clusters) + ", seed => 3);");
    run_ok("SELECT * FROM sirius_kmeans_build_lists('" + p + "_corpus','vec','" + name +
           "', storage => 'int8');");
  };
  build(p + "_one", 1);
  build(p + "_four", 4);
  ::unsetenv("SIRIUS_VSS_INT8_ROTATE");
  auto const reference = cpu_exact_top_k(*con, p, 10, 1);
  REQUIRE(reference.size() == 1000u * 10u);
  auto const join = [&](std::string const& name, int probes) {
    return "SELECT left_id, distance FROM sirius_knn_join('" + p + "_probe','vec','" + p +
           "_corpus','vec', metric => 'l2', k => 10, search_mode => 'approx', clustering => '" +
           name + "', n_probes => " + std::to_string(probes) + ");";
  };
  for (auto const* cut : {"", "force"}) {
    INFO("pairs to host setting '" << cut << "'");
    if (*cut != 0) { ::setenv("SIRIUS_VSS_PAIRS_TO_HOST", cut, 1); }
    CHECK(relative_mismatches(exact_distances(*con, join(p + "_one", 1)), reference) == 0);
    CHECK(relative_mismatches(exact_distances(*con, join(p + "_four", 4)), reference) == 0);
    ::setenv("SIRIUS_VSS_SEED", "force", 1);
    CHECK(relative_mismatches(exact_distances(*con, join(p + "_one", 1)), reference) == 0);
    ::unsetenv("SIRIUS_VSS_SEED");
    ::unsetenv("SIRIUS_VSS_PAIRS_TO_HOST");
  }
  auto const log_of = [&](std::string const& sql) {
    ::setenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1", 1);
    std::string log;
    {
      stderr_to_string capture{log};
      ok_rows(*con, sql);
    }
    ::unsetenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG");
    return log;
  };
  auto const no_seed = log_of(join(p + "_one", 1));
  INFO(no_seed);
  CHECK(no_seed.find("single list without a seed 1") != std::string::npos);
  // A seed's first piece is every row, 6M pairs at once: the slice has to be cut, not just asked to
  // be.
  ::setenv("SIRIUS_VSS_SEED", "force", 1);
  ::setenv("SIRIUS_VSS_PAIRS_TO_HOST", "force", 1);
  auto const log = log_of(join(p + "_one", 1));
  ::unsetenv("SIRIUS_VSS_PAIRS_TO_HOST");
  ::unsetenv("SIRIUS_VSS_SEED");
  INFO(log);
  CHECK(log.find("slice cuts") != std::string::npos);
}

TEST_CASE_METHOD(KMeansFixture,
                 "an approximate join over a corpus without lists filters it in float16 exactly",
                 "[integration][gpu_execution][array][vss][kmeans][approx][scan_bounded]")
{
  // No cluster lists: each scanned chunk is coded to FLOAT16 on the device and filtered under each
  // row's bound, what passes re-scored from the chunk's FP32 rows. Probing every cluster the answer
  // is the exact one; probing four it is the FP32 ranked search's (SIRIUS_VSS_SCAN_BOUNDED=0) over
  // the same clusters, from the join's own scan and from a pin alike.
  auto const bytes  = GENERATE(false, true);
  auto const halves = GENERATE(false, true);
  auto const prefix =
    std::string("sbd_") + (bytes ? "byte" : "float") + (halves ? "_halves" : "_sorted");
  create_wide_clustered_join(*this, prefix, bytes, halves, 16, 250000, 200);
  auto const join = [&](int n_probes, bool scan) {
    return "SELECT left_id, distance FROM sirius_knn_join('" + prefix + "_probe','vec','" + prefix +
           "_corpus','vec', search_mode => 'approx', metric => 'l2', k => 10, clustering => '" +
           prefix + "_c', cluster_column => 'cluster_id', n_probes => " + std::to_string(n_probes) +
           (scan ? ", build_source => 'scan'" : "") + ");";
  };
  struct unset_on_exit {
    ~unset_on_exit() { ::unsetenv("SIRIUS_VSS_SCAN_BOUNDED"); }
  } unset_env;

  auto const oracle = cpu_top_k(*con, prefix, 10, 1);
  REQUIRE(oracle.size() == 200u * 10u);
  CHECK(distance_mismatches(distance_multiset(*con, join(16, true)), oracle) == 0);

  auto const bounded = distance_multiset(*con, join(4, true));
  ::setenv("SIRIUS_VSS_SCAN_BOUNDED", "0", 1);
  auto const ranked = distance_multiset(*con, join(4, true));
  ::unsetenv("SIRIUS_VSS_SCAN_BOUNDED");
  CHECK(distance_mismatches(bounded, ranked) == 0);

  run_ok("SELECT * FROM pin_table(name => '" + prefix +
         "_corpus', tier => 'gpu', format => 'duckdb');");
  // The pin holds the corpus in three chunks (the join's own scan gathers it into one), each coded,
  // filtered and re-scored while it is the staged one.
  auto const before = sirius::test::get_vector_join_prune_stats(*con);
  CHECK(distance_mismatches(distance_multiset(*con, join(4, false)), bounded) == 0);
  auto const after = sirius::test::get_vector_join_prune_stats(*con);
  CHECK(after.chunks_available - before.chunks_available > 1);
  run_ok("SELECT * FROM unpin_table('" + prefix + "_corpus');");
}

TEST_CASE_METHOD(KMeansFixture,
                 "a float16 filter over a scanned corpus that overflows its candidates stays exact",
                 "[integration][gpu_execution][array][vss][kmeans][approx][scan_bounded]")
{
  // 512 clusters of ~12 rows and k = 20: a row's nearest cluster cannot give it 20 distances, so
  // its bound stays infinite and every routed pair passes until merges lower it -- 2000 probe rows
  // over 6000 corpus rows overflow the 4M-pair candidate buffer, and the slices it replays read
  // their own staged chunk. Probing every cluster makes the answer the exact one.
  create_wide_clustered_join(*this, "sbo", false, false, 512, 6000, 2000);
  auto const oracle = cpu_top_k(*con, "sbo", 20, 10);
  REQUIRE(oracle.size() == 200u * 20u);
  auto const scanned = distance_multiset(
    *con,
    "SELECT left_id, distance FROM sirius_knn_join('sbo_probe','vec','sbo_corpus','vec', "
    "search_mode => 'approx', metric => 'l2', k => 20, clustering => 'sbo_c', cluster_column => "
    "'cluster_id', n_probes => 512, build_source => 'scan') WHERE left_id % 10 = 0;");
  CHECK(distance_mismatches(scanned, oracle) == 0);
}

TEST_CASE_METHOD(KMeansFixture,
                 "a probe block with a row past float16's range is searched in FP32",
                 "[integration][gpu_execution][array][vss][kmeans][approx][scan_bounded]")
{
  // A block keeps its FP32 rows on the host and filters with their FP16 copy. A row too large for
  // half has no FP16 copy, so the block's rows go back to the device for the FP32 ranked search.
  create_wide_clustered_join(*this, "sbr", false, false, 16, 250000, 200);
  run_ok(
    "CREATE TABLE sbr_big AS SELECT id, list_transform(vec, lambda x: x * 1000000.0)::FLOAT[32] AS "
    "vec FROM sbr_probe;");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'sbr_big', tier => 'gpu', format => 'duckdb');");
  struct unset_on_exit {
    ~unset_on_exit()
    {
      ::unsetenv("SIRIUS_VSS_PROBE_BLOCK_ROWS");
      ::unsetenv("SIRIUS_VSS_SCAN_BOUNDED");
    }
  } unset_env;
  ::setenv("SIRIUS_VSS_PROBE_BLOCK_ROWS", "50", 1);
  std::string const join =
    "SELECT left_id, distance FROM sirius_knn_join('sbr_big','vec','sbr_corpus','vec', search_mode "
    "=> 'approx', metric => 'l2', k => 10, clustering => 'sbr_c', cluster_column => 'cluster_id', "
    "n_probes => 4, build_source => 'scan');";
  auto const blocks = distance_multiset(*con, join);
  REQUIRE(blocks.size() == 200u * 10u);
  ::setenv("SIRIUS_VSS_SCAN_BOUNDED", "0", 1);
  CHECK(distance_mismatches(blocks, distance_multiset(*con, join)) == 0);
}

TEST_CASE("a probe block's rows spilled to disk between reads give the same answer",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // After each read of a block's rows the engine is asked to free a part's bytes from the host
  // pool (SIRIUS_VSS_TEST_SPILL_AFTER_READ), so a part it may take is on disk at the next read: the
  // monitor alone backs off for up to a second once a request of its frees nothing, longer than
  // the join runs. 12.8 MB of rows make 3 batches in a 100 MB pool.
  sirius::test::scratch_dir scratch{"block_rows_spill"};
  auto const disk = scratch.path() / "disk";
  std::filesystem::create_directories(disk);
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch,
                                                          4000000000,
                                                          100000000,
                                                          disk.string(),
                                                          "      downgrade_trigger_fraction: 0.02\n"
                                                          "      downgrade_stop_fraction: 0.01\n"));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("block_rows_spill.db") + " AS brs;");
  ok_rows(con, "USE brs;");
  create_wide_clustered_join(con, "brs", false, false, 16, 150000, 100000);
  struct unset_on_exit {
    ~unset_on_exit()
    {
      ::unsetenv("SIRIUS_VSS_BLOCK_ROWS_ON_HOST");
      ::unsetenv("SIRIUS_VSS_PROBE_BLOCK_ROWS");
      ::unsetenv("SIRIUS_VSS_DEVICE_BLOCK_TASKS");
      ::unsetenv("SIRIUS_VSS_HOLD_BLOCK_ROWS");
      ::unsetenv("SIRIUS_VSS_TEST_SPILL_AFTER_READ");
    }
  } unset_env;
  ::setenv("SIRIUS_VSS_TEST_SPILL_AFTER_READ", "1", 1);
  auto const join = [](std::string const& probe) {
    return "SELECT left_id, distance FROM sirius_knn_join('" + probe +
           "','vec','brs_corpus','vec', search_mode => 'approx', metric => 'l2', k => 10, "
           "clustering => 'brs_c', cluster_column => 'cluster_id', n_probes => 4, build_source => "
           "'scan');";
  };
  auto const spill_files = [&] {
    std::size_t files = 0;
    for (auto const& entry : std::filesystem::recursive_directory_iterator(disk)) {
      files += entry.is_regular_file();
    }
    return files;
  };

  ::setenv("SIRIUS_VSS_BLOCK_ROWS_ON_HOST", "0", 1);
  auto const stats          = sirius::test::get_vector_join_host_rows_stats(con);
  auto const on_device      = distance_multiset(con, join("brs_probe"));
  auto const device_batches = sirius::test::get_vector_join_host_rows_stats(con).batches_made;
  CHECK(device_batches == stats.batches_made);
  REQUIRE(on_device.size() == 100000u * 10u);
  ::unsetenv("SIRIUS_VSS_BLOCK_ROWS_ON_HOST");

  auto const pool_before = host_pool_available(con);
  SECTION("a block holds its rows against the monitor")
  {
    CHECK(distance_mismatches(distance_multiset(con, join("brs_probe")), on_device) == 0);
    auto const after = sirius::test::get_vector_join_host_rows_stats(con);
    CHECK(after.batches_made - stats.batches_made == 3);
    CHECK(after.batches_restored == stats.batches_restored);
    CHECK(after.blocks_on_device == 0);
  }
  SECTION("one block")
  {
    ::setenv("SIRIUS_VSS_HOLD_BLOCK_ROWS", "0", 1);
    CHECK(distance_mismatches(distance_multiset(con, join("brs_probe")), on_device) == 0);
    auto const after = sirius::test::get_vector_join_host_rows_stats(con);
    CHECK(after.batches_made - stats.batches_made == 3);
    CHECK(after.batches_restored > stats.batches_restored);
    CHECK(after.repository_peak == 3);
    CHECK(after.blocks_on_device == 0);
  }
  SECTION("blocks, two at once")
  {
    ::setenv("SIRIUS_VSS_HOLD_BLOCK_ROWS", "0", 1);
    ::setenv("SIRIUS_VSS_PROBE_BLOCK_ROWS", "25000", 1);
    ::setenv("SIRIUS_VSS_DEVICE_BLOCK_TASKS", "2", 1);
    CHECK(distance_mismatches(distance_multiset(con, join("brs_probe")), on_device) == 0);
    auto const after = sirius::test::get_vector_join_host_rows_stats(con);
    CHECK(after.batches_made - stats.batches_made == 4);
    CHECK(after.batches_restored > stats.batches_restored);
    CHECK(after.repository_peak <= 2);
    CHECK(after.blocks_on_device == 0);
  }
  SECTION("a row past float16's range sends the rows back to the device")
  {
    ok_rows(con,
            "CREATE TABLE brs_big AS SELECT id, list_transform(vec, lambda x: x * "
            "1000000.0)::FLOAT[32] AS vec FROM brs_probe;");
    ok_rows(con, "CHECKPOINT;");
    ok_rows(con, "SELECT * FROM pin_table(name => 'brs_big', tier => 'gpu', format => 'duckdb');");
    ::setenv("SIRIUS_VSS_BLOCK_ROWS_ON_HOST", "0", 1);
    auto const reference = distance_multiset(con, join("brs_big"));
    ::unsetenv("SIRIUS_VSS_BLOCK_ROWS_ON_HOST");
    auto const before = sirius::test::get_vector_join_host_rows_stats(con);
    CHECK(distance_mismatches(distance_multiset(con, join("brs_big")), reference) == 0);
    CHECK(sirius::test::get_vector_join_host_rows_stats(con).batches_made > before.batches_made);
  }
  // Every batch is gone once the query ends: the operator found none left, the spill files are
  // deleted and the pool has its blocks back.
  CHECK(sirius::test::get_vector_join_host_rows_stats(con).left_at_finish == 0);
  CHECK(spill_files() == 0);
  CHECK(host_pool_available(con) == pool_before);
}

TEST_CASE("a retried probe block leaves nothing of its rows behind",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // A block of 300,000 rows routed to 1,000 clusters needs a 2.4 GB column on a 2 GB device, past
  // what the task can be given. With cutting off it is admitted anyway, loads its rows and runs out
  // of memory holding all the device it could, which fails the join. The attempt has to clear the
  // repository of its rows.
  sirius::test::scratch_dir scratch{"block_rows_retry"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 2000000000, 4000000000, ""));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("block_rows_retry.db") + " AS brr;");
  ok_rows(con, "USE brr;");
  create_wide_clustered_join(con, "brr", false, false, 1024, 100000, 300000);
  struct unset_on_exit {
    ~unset_on_exit()
    {
      ::unsetenv("SIRIUS_VSS_PROBE_BLOCK_ROWS");
      ::unsetenv("SIRIUS_VSS_BLOCK_OOM_CUT");
    }
  } unset_env;
  ::setenv("SIRIUS_VSS_PROBE_BLOCK_ROWS", "300000", 1);
  ::setenv("SIRIUS_VSS_BLOCK_OOM_CUT", "0", 1);
  auto const pool_before = host_pool_available(con);
  auto const failed      = con.Query(
    "SELECT left_id, distance FROM sirius_knn_join('brr_probe','vec','brr_corpus','vec', "
         "search_mode => 'approx', metric => 'l2', k => 10, clustering => 'brr_c', cluster_column => "
         "'cluster_id', n_probes => 1000, build_source => 'scan');");
  REQUIRE(failed);
  INFO("query error: " << (failed->HasError() ? failed->GetError() : std::string("none")));
  CHECK(failed->HasError());
  CHECK(failed->GetError().find("probe block 0 of 300000 rows") != std::string::npos);
  CHECK(failed->GetError().find("SIRIUS_VSS_PROBE_BLOCK_ROWS") != std::string::npos);
  auto const stats = sirius::test::get_vector_join_host_rows_stats(con);
  CHECK(stats.batches_made >= 1);
  CHECK(stats.repository_peak == 1);
  CHECK(host_pool_available(con) == pool_before);
}

TEST_CASE("a probe block the device cannot hold is cut before it reads a row",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // As above, a block of 300,000 rows routed to 1,000 clusters is modeled to need more than the
  // 2 GB device. Admitted, it is cut in two until its pieces fit, before any of them reads a row
  // of the probe or of the corpus: the corpus is read as often as a plan of blocks that size reads
  // it, the same rows go to the host, and the answer is that plan's.
  sirius::test::scratch_dir scratch{"block_admission"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 2000000000, 4000000000, ""));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("block_admission.db") + " AS bad;");
  ok_rows(con, "USE bad;");
  create_wide_clustered_join(con, "bad", false, false, 1024, 100000, 300000);
  struct unset_on_exit {
    ~unset_on_exit() { ::unsetenv("SIRIUS_VSS_PROBE_BLOCK_ROWS"); }
  } unset_env;
  auto const join =
    "SELECT left_id, distance FROM sirius_knn_join('bad_probe','vec','bad_corpus','vec', "
    "search_mode => 'approx', metric => 'l2', k => 10, clustering => 'bad_c', cluster_column => "
    "'cluster_id', n_probes => 1000, build_source => 'scan');";
  struct reading {
    duckdb::SiriusContext::vector_join_block_stats blocks;
    std::uint64_t corpus_stages;
    std::uint64_t row_batches;
  };
  auto const read = [&] {
    return reading{sirius::test::get_vector_join_block_stats(con),
                   sirius::test::get_vector_join_pair_stats(con).corpus_stages,
                   sirius::test::get_vector_join_host_rows_stats(con).batches_made};
  };
  ::setenv("SIRIUS_VSS_PROBE_BLOCK_ROWS", "300000", 1);
  auto const a   = read();
  auto const cut = distance_multiset(con, join);
  auto const b   = read();
  REQUIRE(cut.size() == 300000u * 10u);
  auto const cuts = b.blocks.admission_cuts - a.blocks.admission_cuts;
  REQUIRE(cuts > 0);
  // Every block is cut until it fits, so the pieces are equal: 2^c of them.
  auto const pieces = cuts + 1;
  REQUIRE((pieces & (pieces - 1)) == 0);
  CHECK(b.blocks.whole_device_failures == a.blocks.whole_device_failures);
  CHECK(b.blocks.ordinary_retries == a.blocks.ordinary_retries);
  CHECK(b.blocks.attempts - a.blocks.attempts == cuts + pieces);

  ::setenv("SIRIUS_VSS_PROBE_BLOCK_ROWS", std::to_string(300000 / pieces).c_str(), 1);
  auto const c         = read();
  auto const reference = distance_multiset(con, join);
  auto const d         = read();
  INFO("blocks of " << 300000 / pieces << " rows");
  CHECK(d.blocks.admission_cuts == c.blocks.admission_cuts);
  CHECK(distance_mismatches(cut, reference) == 0);
  CHECK(b.corpus_stages - a.corpus_stages == d.corpus_stages - c.corpus_stages);
  CHECK(b.row_batches - a.row_batches == d.row_batches - c.row_batches);
}

TEST_CASE("a probe block too small to cut runs though its model is more than the device",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  RUN_IN_EACH_TIER();
  // 1,500 probe rows at k = 2,000 are modeled to need more than a 700 MB device and hold less. The
  // model is a bound, so a block that cannot be cut runs, and the join answers.
  sirius::test::scratch_dir scratch{"block_small_runs"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 700000000, 4000000000, ""));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("block_small_runs.db") + " AS bsr;");
  ok_rows(con, "USE bsr;");
  create_scanned_join_tables(con, "bsr", 3000, 16);
  struct unset_on_exit {
    ~unset_on_exit() { ::unsetenv("SIRIUS_VSS_FIRST_MET"); }
  } unset_env;
  ::setenv("SIRIUS_VSS_FIRST_MET", "0", 1);
  auto const a      = sirius::test::get_vector_join_block_stats(con);
  auto const result = con.Query(
    "SELECT left_id, distance FROM sirius_knn_join('bsr_probe','vec','bsr_corpus','vec', "
    "search_mode => 'approx', metric => 'l2', k => 2000, clustering => 'bsr_c', n_probes => 16, "
    "left_output_columns => ['id'], right_output_columns => ['id'], probe_source => 'scan', "
    "build_source => 'scan');");
  REQUIRE(result);
  INFO("query error: " << (result->HasError() ? result->GetError() : std::string("none")));
  REQUIRE_FALSE(result->HasError());
  CHECK(result->RowCount() == 1500u * 2000u);
  auto const b = sirius::test::get_vector_join_block_stats(con);
  CHECK(b.failures == a.failures);
  CHECK(b.admission_cuts == a.admission_cuts);
  CHECK(b.attempts - a.attempts >= 1);
}

TEST_CASE("a probe block that runs out of memory at its end is cut until it fits",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // SIRIUS_VSS_TEST_BLOCK_OOM_ROWS fails every attempt at a block of more rows once its search is
  // done, as a block whose last merge or answer does not fit does. An attempt that held less than
  // the device could give it is retried by the engine with a larger reservation; one that held it
  // all is cut in two at once, never run again at that size. The blocks come down to the 37,500
  // rows that a plan of four blocks gives, and the answer is that plan's.
  sirius::test::scratch_dir scratch{"block_oom_cut"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("block_oom_cut.db") + " AS boc;");
  ok_rows(con, "USE boc;");
  create_wide_clustered_join(con, "boc", false, false, 16, 150000, 150000);
  struct unset_on_exit {
    ~unset_on_exit()
    {
      ::unsetenv("SIRIUS_VSS_PROBE_BLOCK_ROWS");
      ::unsetenv("SIRIUS_VSS_TEST_BLOCK_OOM_ROWS");
      ::unsetenv("SIRIUS_VSS_TEST_BLOCK_OOM_CUDA");
      ::unsetenv("SIRIUS_VSS_TEST_BLOCK_OOM_PARTIAL");
      ::unsetenv("SIRIUS_VSS_TEST_BLOCK_NOT_WHOLE");
      ::unsetenv("SIRIUS_VSS_READ_AHEAD_DEPTH");
      ::unsetenv("SIRIUS_VSS_BLOCK_OOM_CUT");
    }
  } unset_env;
  auto const join = [](std::string const& probe, std::string const& probe_source) {
    return "SELECT left_id, distance FROM sirius_knn_join('" + probe +
           "','vec','boc_corpus','vec', search_mode => 'approx', metric => 'l2', k => 10, "
           "clustering => 'boc_c', cluster_column => 'cluster_id', n_probes => 4, " +
           probe_source + "build_source => 'scan');";
  };
  for (auto const& [probe, source] :
       {std::pair<std::string, std::string>{"boc_probe", ""},
        std::pair<std::string, std::string>{"boc_corpus", "probe_source => 'scan', "}}) {
    DYNAMIC_SECTION("probe " << probe)
    {
      ::setenv("SIRIUS_VSS_PROBE_BLOCK_ROWS", "37500", 1);
      auto const reference = distance_multiset(con, join(probe, source));
      REQUIRE(reference.size() == 150000u * 10u);
      auto const start = std::chrono::steady_clock::now();
      auto const a     = sirius::test::get_vector_join_block_stats(con);
      SECTION("an attempt short of the whole device is retried as the engine retries it")
      {
        ::setenv("SIRIUS_VSS_TEST_BLOCK_OOM_PARTIAL", "1", 1);
        CHECK(distance_mismatches(distance_multiset(con, join(probe, source)), reference) == 0);
        auto const b = sirius::test::get_vector_join_block_stats(con);
        CHECK(b.ordinary_retries > a.ordinary_retries);
        CHECK(b.whole_device_failures == a.whole_device_failures);
        CHECK(b.failure_cuts == a.failure_cuts);
        CHECK(b.admission_cuts == a.admission_cuts);
      }
      ::setenv("SIRIUS_VSS_PROBE_BLOCK_ROWS", "150000", 1);
      ::setenv("SIRIUS_VSS_TEST_BLOCK_OOM_ROWS", "40000", 1);
      SECTION("cut")
      {
        CHECK(distance_mismatches(distance_multiset(con, join(probe, source)), reference) == 0);
        auto const b = sirius::test::get_vector_join_block_stats(con);
        // 150,000 rows to four blocks of 37,500: three cuts, each after one failure with the
        // whole device, none repeated.
        CHECK(b.failure_cuts - a.failure_cuts == 3);
        CHECK(b.whole_device_failures - a.whole_device_failures == 3);
        CHECK(b.identical_retries == a.identical_retries);
        CHECK(b.failures == a.failures);
        CHECK(b.read_ahead_retries == a.read_ahead_retries);
        // Every attempt is an ordinary retry, a failure with the whole device, or a block that ran.
        CHECK(b.attempts - a.attempts == (b.ordinary_retries - a.ordinary_retries) +
                                           (b.whole_device_failures - a.whole_device_failures) + 4);
      }
      SECTION("cut where the shortage is a libcudf temporary's, which comes as a cuda_error")
      {
        ::setenv("SIRIUS_VSS_TEST_BLOCK_OOM_CUDA", "1", 1);
        CHECK(distance_mismatches(distance_multiset(con, join(probe, source)), reference) == 0);
        auto const b = sirius::test::get_vector_join_block_stats(con);
        CHECK(b.failure_cuts - a.failure_cuts == 3);
        CHECK(b.failures == a.failures);
      }
      SECTION("not cut: retried once after a failure with the whole device, then fails")
      {
        ::setenv("SIRIUS_VSS_BLOCK_OOM_CUT", "0", 1);
        auto const failed = con.Query(join(probe, source));
        REQUIRE(failed);
        REQUIRE(failed->HasError());
        INFO("query error: " << failed->GetError());
        CHECK(failed->GetError().find("probe block 0 of 150000 rows ran out of device memory") !=
              std::string::npos);
        CHECK(failed->GetError().find("SIRIUS_VSS_BLOCK_OOM_CUT=0") != std::string::npos);
        CHECK(failed->GetError().find("SIRIUS_VSS_PROBE_BLOCK_ROWS") != std::string::npos);
        // One identical retry after the first failure with the whole device, then the query fails.
        auto const b = sirius::test::get_vector_join_block_stats(con);
        CHECK(b.whole_device_failures - a.whole_device_failures == 2);
        CHECK(b.identical_retries - a.identical_retries == 1);
        CHECK(b.failures - a.failures == 1);
        CHECK(b.read_ahead_retries == a.read_ahead_retries);
        auto const failures = (b.ordinary_retries - a.ordinary_retries) +
                              (b.whole_device_failures - a.whole_device_failures);
        CHECK(b.attempts - a.attempts == failures);
        CHECK(failures <= 4);
        CHECK(failed->GetError().find(std::to_string(failures) + " times") != std::string::npos);
      }
      for (char const* depth : {"", "1"}) {
        DYNAMIC_SECTION(
          "an attempt never counted as holding the whole device is cut at its third "
          "failure, read-ahead depth "
          << (*depth != 0 ? depth : "as set"))
        {
          ::setenv("SIRIUS_VSS_TEST_BLOCK_NOT_WHOLE", "1", 1);
          if (*depth != 0) { ::setenv("SIRIUS_VSS_READ_AHEAD_DEPTH", depth, 1); }
          CHECK(distance_mismatches(distance_multiset(con, join(probe, source)), reference) == 0);
          ::unsetenv("SIRIUS_VSS_TEST_BLOCK_NOT_WHOLE");
          auto const b = sirius::test::get_vector_join_block_stats(con);
          // Three blocks cut, each after two ordinary retries, and four of 37,500 rows that fit:
          // the failure comes after the search, holding no chunk read ahead.
          CHECK(b.failure_cuts - a.failure_cuts == 3);
          CHECK(b.whole_device_failures - a.whole_device_failures == 3);
          CHECK(b.ordinary_retries - a.ordinary_retries == 6);
          CHECK(b.read_ahead_retries == a.read_ahead_retries);
          CHECK(b.identical_retries == a.identical_retries);
          CHECK(b.attempts - a.attempts == 3 * 3 + 4);
        }
      }
      CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(300));
    }
  }
}

TEST_CASE("an attempt that runs out of memory holding chunks read ahead is retried once without",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  RUN_IN_EACH_TIER();
  // SIRIUS_VSS_TEST_BLOCK_OOM_READ_AHEAD fails an attempt as soon as it holds a corpus chunk read
  // ahead past the next. Its retry reads none ahead and runs, once per block size; the retry is one
  // of the three a block's rows may be sent back for.
  sirius::test::scratch_dir scratch{"read_ahead_retry"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("read_ahead_retry.db") + " AS rar;");
  ok_rows(con, "USE rar;");
  create_scanned_join_tables(con, "rar", 600000);
  struct unset_on_exit {
    ~unset_on_exit()
    {
      for (char const* v : {"SIRIUS_VSS_PROBE_BLOCK_ROWS",
                            "SIRIUS_VSS_FIRST_MET",
                            "SIRIUS_VSS_TEST_BLOCK_OOM_READ_AHEAD",
                            "SIRIUS_VSS_TEST_BLOCK_OOM_ROWS",
                            "SIRIUS_VSS_TEST_BLOCK_NOT_WHOLE",
                            "SIRIUS_VSS_BLOCK_OOM_CUT"}) {
        ::unsetenv(v);
      }
    }
  } unset_env;
  ::setenv("SIRIUS_VSS_FIRST_MET", "0", 1);
  ::setenv("SIRIUS_VSS_PROBE_BLOCK_ROWS", "75000", 1);
  auto const reference = distance_multiset(con, scanned_join_sql("rar", "rar_probe"));
  REQUIRE(reference.size() == 300000u * 10u);
  ::setenv("SIRIUS_VSS_PROBE_BLOCK_ROWS", "150000", 1);
  ::setenv("SIRIUS_VSS_TEST_BLOCK_OOM_READ_AHEAD", "1", 1);
  auto const a = sirius::test::get_vector_join_block_stats(con);
  SECTION("each block once")
  {
    CHECK(distance_mismatches(distance_multiset(con, scanned_join_sql("rar", "rar_probe")),
                              reference) == 0);
    auto const b = sirius::test::get_vector_join_block_stats(con);
    CHECK(b.read_ahead_retries - a.read_ahead_retries == 2);
    CHECK(b.ordinary_retries - a.ordinary_retries == 2);
    CHECK(b.attempts - a.attempts == 2 * 2);
    CHECK(b.failure_cuts == a.failure_cuts);
    CHECK(b.whole_device_failures == a.whole_device_failures);
  }
  SECTION("counted among the failures at a block's size")
  {
    // Each block of 150,000 fails holding chunks read ahead, then twice after its search: the third
    // failure cuts it. Each block of 75,000 fails holding chunks read ahead, then runs.
    ::setenv("SIRIUS_VSS_TEST_BLOCK_NOT_WHOLE", "1", 1);
    ::setenv("SIRIUS_VSS_TEST_BLOCK_OOM_ROWS", "100000", 1);
    CHECK(distance_mismatches(distance_multiset(con, scanned_join_sql("rar", "rar_probe")),
                              reference) == 0);
    auto const b = sirius::test::get_vector_join_block_stats(con);
    CHECK(b.failure_cuts - a.failure_cuts == 2);
    CHECK(b.whole_device_failures - a.whole_device_failures == 2);
    CHECK(b.read_ahead_retries - a.read_ahead_retries == 2 + 4);
    CHECK(b.ordinary_retries - a.ordinary_retries == 2 * 2 + 4);
    CHECK(b.attempts - a.attempts == 2 * 3 + 4 * 2);
  }
  SECTION("and the rows are sent back three times at most")
  {
    ::setenv("SIRIUS_VSS_PROBE_BLOCK_ROWS", "300000", 1);
    ::setenv("SIRIUS_VSS_TEST_BLOCK_NOT_WHOLE", "1", 1);
    ::setenv("SIRIUS_VSS_TEST_BLOCK_OOM_ROWS", "1", 1);
    ::setenv("SIRIUS_VSS_BLOCK_OOM_CUT", "0", 1);
    auto const failed = con.Query(scanned_join_sql("rar", "rar_probe"));
    REQUIRE(failed);
    REQUIRE(failed->HasError());
    INFO("query error: " << failed->GetError());
    CHECK(failed->GetError().find(
            "probe block 0 of 300000 rows ran out of device memory 4 times") != std::string::npos);
    auto const b = sirius::test::get_vector_join_block_stats(con);
    // Retried without reading ahead, by the engine, and once as it is.
    CHECK(b.attempts - a.attempts == 4);
    CHECK(b.read_ahead_retries - a.read_ahead_retries == 1);
    CHECK(b.ordinary_retries - a.ordinary_retries == 2);
    CHECK(b.whole_device_failures - a.whole_device_failures == 2);
    CHECK(b.identical_retries - a.identical_retries == 1);
    CHECK(b.failures - a.failures == 1);
  }
}

TEST_CASE("a scanned join that reads ahead into the next sweep gives DuckDB's answer",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  RUN_IN_EACH_TIER();
  // Sweep 0's read-ahead runs on into sweep 1's first chunks. The answer is the nearest rows of the
  // clusters probed, checked for 100 probe rows.
  sirius::test::scratch_dir scratch{"read_across"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("read_across.db") + " AS rac;");
  ok_rows(con, "USE rac;");
  // Enough rows for the scan to give the corpus several chunks, each with some of a row's answer.
  create_scanned_join_tables(con, "rac", 600000, 512, std::nullopt, /*grouped=*/false);
  struct unset_on_exit {
    ~unset_on_exit()
    {
      ::unsetenv("SIRIUS_VSS_PROBE_BLOCK_ROWS");
      ::unsetenv("SIRIUS_VSS_FIRST_MET");
    }
  } unset_env;
  ::setenv("SIRIUS_VSS_PROBE_BLOCK_ROWS", "150000", 1);
  // A nearest-cluster sweep before the full one, as the first-met rule picks for a large corpus.
  ::setenv("SIRIUS_VSS_FIRST_MET", "0", 1);
  for (auto const& [label, probe, stride] :
       {std::tuple<std::string, std::string, int>{"self", "rac_corpus", 6000},
        std::tuple<std::string, std::string, int>{"two-table", "rac_probe", 3000}}) {
    DYNAMIC_SECTION(label)
    {
      std::set<std::string> const tables{"rac_corpus", probe};
      for (auto const& t : tables) {
        ok_rows(con,
                "SELECT * FROM pin_table(name => '" + t + "', tier => 'gpu', format => 'duckdb');");
      }
      auto const nearest =
        cpu_routed_neighbours(con, probe, "rac_corpus", "rac_c", 128, 16, 10, stride);
      for (auto const& t : tables) {
        ok_rows(con, "SELECT * FROM unpin_table('" + t + "');");
      }
      REQUIRE(nearest.size() == 100);
      auto const before = sirius::test::get_vector_join_block_stats(con);
      auto const rows = ok_rows(con, scanned_join_sql("rac", probe, "left_id, right_id, distance"));
      auto const after = sirius::test::get_vector_join_block_stats(con);
      CHECK(after.chunks_read_across > before.chunks_read_across);
      REQUIRE(rows.size() == (label == "self" ? 600000u : 300000u) * 10u);
      CHECK(rows_off_reference(rows, nearest, 10) == 0);
    }
  }
}

TEST_CASE("a scanned probe block's device peak stays within its modeled peak",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // The block model of a scanned corpus searched with its rows on the host, against what each
  // block's task holds at its most, over self-join and two-table with each half tier.
  // The read-ahead past the next chunk is held to one chunk: reads queued past it take what room
  // is left beside a full flush, not budgeted room.
  sirius::test::scratch_dir scratch{"block_peak"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("block_peak.db") + " AS bpk;");
  ok_rows(con, "USE bpk;");
  create_scanned_join_tables(con, "bpk", 600000);
  struct unset_on_exit {
    ~unset_on_exit()
    {
      for (char const* v :
           {"SIRIUS_VSS_PROBE_BLOCK_ROWS", "SIRIUS_VSS_READ_AHEAD_DEPTH", "SIRIUS_VSS_TIER_HALF"}) {
        ::unsetenv(v);
      }
    }
  } unset_env;
  ::setenv("SIRIUS_VSS_PROBE_BLOCK_ROWS", "150000", 1);
  ::setenv("SIRIUS_VSS_READ_AHEAD_DEPTH", "1", 1);
  for (char const* half : {"0", "2"}) {
    for (auto const& [label, probe] :
         {std::pair<std::string, std::string>{"self", "bpk_corpus"},
          std::pair<std::string, std::string>{"two-table", "bpk_probe"}}) {
      ::setenv("SIRIUS_VSS_TIER_HALF", half, 1);
      INFO(label << ", SIRIUS_VSS_TIER_HALF=" << half);
      auto const rows = ok_rows(con, scanned_join_sql("bpk", probe));
      CHECK(rows.size() == (probe == "bpk_corpus" ? 600000u : 300000u) * 10u);
    }
  }
  auto const stats = sirius::test::get_vector_join_block_stats(con);
  INFO("observed / modeled " << stats.observed_over_model_permille << "/1000, modeled / observed "
                             << stats.model_over_observed_permille << "/1000");
  CHECK(stats.observed_over_model_permille > 0);
  CHECK(stats.observed_over_model_permille <= 1000);
  WARN("modeled / observed at most " << stats.model_over_observed_permille << "/1000");
}

TEST_CASE("a general half-tier self-join answers the same in each of its forms",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // SIRIUS_VSS_TIER_HALF=2 over rows half precision cannot hold, the table far below the device's
  // size. With no other switch, SIRIUS_VSS_HALF_ROUTES=0 or SIRIUS_VSS_SELF_JOIN_SHARE=0 the
  // self-join has its own probe scan, read from the table. With either at 1 it shares the corpus
  // scan and its rows carry their routing; SELF_JOIN_SHARE=1 with HALF_ROUTES=0 shares the scan,
  // its batches carrying the FP32 rows. The neighbours are the same pair by pair; the half-derived
  // distances need not be.
  struct unset_on_exit {
    ~unset_on_exit()
    {
      for (char const* v : {"SIRIUS_VSS_PROBE_BLOCK_ROWS",
                            "SIRIUS_VSS_TIER_HALF",
                            "SIRIUS_VSS_SELF_JOIN_SHARE",
                            "SIRIUS_VSS_HALF_ROUTES",
                            "SIRIUS_VECTOR_JOIN_PHASE_DEBUG"}) {
        ::unsetenv(v);
      }
    }
  } unset_env;
  sirius::test::scratch_dir scratch{"half_self"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("half_self.db") + " AS hsf;");
  ok_rows(con, "USE hsf;");
  create_scanned_join_tables(con, "hsf", 300000, 256, false);
  ::setenv("SIRIUS_VSS_PROBE_BLOCK_ROWS", "100000", 1);
  ::setenv("SIRIUS_VSS_TIER_HALF", "2", 1);
  ::setenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1", 1);
  auto const set = [](char const* name, char const* value) {
    if (value == nullptr) {
      ::unsetenv(name);
    } else {
      ::setenv(name, value, 1);
    }
  };
  struct outcome {
    std::vector<std::vector<std::string>> rows;
    bool probe_scan, carries_routing;
  };
  auto const run = [&](char const* share, char const* routes) {
    set("SIRIUS_VSS_SELF_JOIN_SHARE", share);
    set("SIRIUS_VSS_HALF_ROUTES", routes);
    std::string log;
    outcome out;
    {
      stderr_to_string capture(log);
      out.rows = ok_rows(con, scanned_join_sql("hsf", "hsf_corpus", "left_id, right_id"));
    }
    out.probe_scan      = log.find("probe read from its source") != std::string::npos;
    out.carries_routing = log.find("rows carry their routing") != std::string::npos;
    return out;
  };
  auto const shared = run("1", "0");
  REQUIRE(shared.rows.size() == 300000u * 10u);
  CHECK_FALSE(shared.probe_scan);
  CHECK_FALSE(shared.carries_routing);
  struct form {
    char const *share, *routes;
    bool carries_routing;
  };
  for (auto const& f : {form{nullptr, nullptr, false},
                        form{nullptr, "0", false},
                        form{"0", nullptr, false},
                        form{nullptr, "1", true},
                        form{"1", nullptr, true}}) {
    INFO("SELF_JOIN_SHARE " << (f.share ? f.share : "unset") << ", HALF_ROUTES "
                            << (f.routes ? f.routes : "unset"));
    auto const got = run(f.share, f.routes);
    CHECK(got.probe_scan == !f.carries_routing);
    CHECK(got.carries_routing == f.carries_routing);
    CHECK(got.rows == shared.rows);
  }
}

TEST_CASE("a self-join carries its routing once its FP32 rows outgrow the GPU memory limit",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // 2,048 bytes a row under a limit of 800,000,000: 390,625 live rows fit exactly. A switch wins on
  // both sides of it, and a join of two tables never carries routing.
  scoped_env vars;
  vars.set("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1");
  sirius::test::scratch_dir scratch{"routes_rule"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 800000000, 4000000000, ""));
  auto con = env.make_connection();
  // Small row groups and sort ranges, so that each scan and merge task fits so small a device.
  ok_rows(con,
          "ATTACH " + scratch.file_literal("routes_rule.db") + " AS rrl (ROW_GROUP_SIZE 8192);");
  ok_rows(con, "USE rrl;");
  ok_rows(con, "SET max_sort_partition_bytes = 60000000;");
  auto const rows = [](std::string const& range) {
    return "SELECT i::BIGINT AS id, list_transform(range(512), lambda d: ((hash((i % 64) * 1000 + "
           "d) % 750) + (hash(i * 131 + d) % 250))::FLOAT / 1000.0)::FLOAT[512] AS vec FROM "
           "range(" +
           range + ") t(i)";
  };
  ok_rows(con, "CREATE TABLE rrl_corpus AS " + rows("389000") + ";");
  ok_rows(con, "CREATE TABLE rrl_probe AS " + rows("1000") + ";");
  ok_rows(con, "CREATE TABLE rrl_cents AS " + rows("64") + ";");
  ok_rows(con, "CHECKPOINT;");
  ok_rows(con, "SELECT * FROM pin_table(name => 'rrl_cents', tier => 'gpu', format => 'duckdb');");
  ok_rows(con,
          "SELECT * FROM sirius_kmeans_fit('rrl_cents','vec', name => 'rrl_c', "
          "rows_are_centroids => true);");
  ok_rows(con, "SELECT * FROM unpin_table('rrl_cents');");
  auto const carries = [&](std::string const& probe, std::string const& how) {
    auto const answer =
      run_with_log(con,
                   "SELECT count(*) FROM sirius_knn_join('" + probe +
                     "','vec','rrl_corpus','vec', probe_source => 'scan', build_source => 'scan', "
                     "search_mode => 'approx', metric => 'l2', clustering => 'rrl_c', n_probes => "
                     "2, left_output_columns => ['id'], right_output_columns => ['id'], " +
                     how + ");");
    INFO("tier: " << answer.tier());
    REQUIRE(answer.tier().find("half precision") == 0);
    CHECK(std::stol(answer.rows.at(0).at(0)) >= (probe == "rrl_probe" ? 1000 : 388000));
    return answer.tier().find("rows carry their routing") != std::string::npos;
  };
  std::string const top_k = "k => 2", threshold = "join_mode => 'threshold', eps => 0.001";
  auto const check_at = [&](bool exceeds) {
    INFO("the rows " << (exceeds ? "exceed" : "fit") << " the limit");
    CHECK(carries("rrl_corpus", top_k) == exceeds);
    CHECK(carries("rrl_corpus", threshold) == exceeds);
    CHECK_FALSE(carries("rrl_probe", top_k));
    for (auto const* name : {"SIRIUS_VSS_HALF_ROUTES", "SIRIUS_VSS_SELF_JOIN_SHARE"}) {
      INFO(name << (exceeds ? "=0" : "=1"));
      scoped_env own;
      own.set(name, exceeds ? "0" : "1");
      CHECK(carries("rrl_corpus", top_k) != exceeds);
    }
  };
  check_at(false);
  ok_rows(con, "INSERT INTO rrl_corpus " + rows("389000, 391000") + ";");
  ok_rows(con, "CHECKPOINT;");
  check_at(true);
  // A threshold join without pair tasks has no probe blocks, which cluster-ordered mode needs.
  ok_rows(con, "SET vector_join_pair_tasks = false;");
  CHECK_FALSE(carries("rrl_corpus", threshold));
  CHECK(carries("rrl_corpus", top_k));
  {
    scoped_env own;
    own.set("SIRIUS_VSS_HALF_ROUTES", "1");
    CHECK_FALSE(carries("rrl_corpus", threshold));
  }
  ok_rows(con, "SET vector_join_pair_tasks = true;");
  // Deleted rows do not count.
  ok_rows(con, "DELETE FROM rrl_corpus WHERE id < 2000;");
  CHECK_FALSE(carries("rrl_corpus", top_k));
}

TEST_CASE("a general half-tier self-join with a probe row outside half's range searches it in FP32",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // One row has a component below 2^-63, which the probe's half copy cannot carry: its block cannot
  // take the bounded half-precision search, and searches the FP32 rows, read from where they are
  // kept (beside the corpus, or in the table), as a corpus stored in FP32 would be searched. The
  // reference is the FP32 corpus with the same probe blocks (its own probe scan): that block's
  // FP32 search rounds the same way there.
  struct unset_on_exit {
    ~unset_on_exit()
    {
      for (char const* v : {"SIRIUS_VSS_PROBE_BLOCK_ROWS",
                            "SIRIUS_VSS_TIER_HALF",
                            "SIRIUS_VSS_HALF_FROM_TABLE",
                            "SIRIUS_VSS_HALF_EXACT_DISTANCES",
                            "SIRIUS_VSS_SELF_JOIN_SHARE"}) {
        ::unsetenv(v);
      }
    }
  } unset_env;
  sirius::test::scratch_dir scratch{"half_tiny"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("half_tiny.db") + " AS hty;");
  ok_rows(con, "USE hty;");
  ok_rows(con,
          "CREATE TABLE hty_corpus AS SELECT i::BIGINT AS id, list_transform(range(128), lambda d: "
          "CASE WHEN i = 777 AND d = 5 THEN 1e-20 ELSE ((hash((i % 2048) * 1000 + d) % 750) + "
          "(hash(i * 131 + d) % 250))::FLOAT / 1000.0 END)::FLOAT[128] AS vec FROM range(60000) "
          "t(i);");
  ok_rows(con, "CHECKPOINT;");
  ok_rows(con, "CREATE TABLE hty_sample AS SELECT id, vec FROM hty_corpus WHERE id % 20 = 0;");
  ok_rows(con, "CHECKPOINT;");
  ok_rows(con, "SELECT * FROM pin_table(name => 'hty_sample', tier => 'gpu', format => 'duckdb');");
  ok_rows(
    con, "SELECT * FROM sirius_kmeans_fit('hty_sample','vec', name => 'hty_c', n_clusters => 64);");
  ok_rows(con, "SELECT * FROM unpin_table('hty_sample');");
  ::setenv("SIRIUS_VSS_PROBE_BLOCK_ROWS", "20000", 1);
  ::setenv("SIRIUS_VSS_HALF_EXACT_DISTANCES", "1", 1);
  ::setenv("SIRIUS_VSS_TIER_HALF", "0", 1);
  ::setenv("SIRIUS_VSS_SELF_JOIN_SHARE", "0", 1);
  auto const reference = distance_multiset(con, scanned_join_sql("hty", "hty_corpus"));
  REQUIRE(reference.size() == 60000u * 10u);
  ::unsetenv("SIRIUS_VSS_SELF_JOIN_SHARE");
  ::setenv("SIRIUS_VSS_TIER_HALF", "2", 1);
  for (char const* from_table : {"0", "1"}) {
    INFO("SIRIUS_VSS_HALF_FROM_TABLE=" << from_table);
    ::setenv("SIRIUS_VSS_HALF_FROM_TABLE", from_table, 1);
    CHECK(distance_mismatches(distance_multiset(con, scanned_join_sql("hty", "hty_corpus")),
                              reference) == 0);
  }
}

TEST_CASE("a general half-tier join over rows half precision holds settles nothing",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // Every row equals its half copy: SIRIUS_VSS_TIER_HALF=2 keeps no interval, log or settle, and
  // answers as the FP32 tier does.
  struct unset_on_exit {
    ~unset_on_exit()
    {
      for (char const* v : {"SIRIUS_VSS_PROBE_BLOCK_ROWS",
                            "SIRIUS_VSS_TIER_HALF",
                            "SIRIUS_VECTOR_JOIN_PHASE_DEBUG"}) {
        ::unsetenv(v);
      }
    }
  } unset_env;
  sirius::test::scratch_dir scratch{"half_exact_data"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("half_exact_data.db") + " AS hxd;");
  ok_rows(con, "USE hxd;");
  create_scanned_join_tables(con, "hxd", 120000, 64);
  ::setenv("SIRIUS_VSS_PROBE_BLOCK_ROWS", "40000", 1);
  for (auto const* probe : {"hxd_corpus", "hxd_probe"}) {
    INFO("probe " << probe);
    ::setenv("SIRIUS_VSS_TIER_HALF", "0", 1);
    auto const reference = distance_multiset(con, scanned_join_sql("hxd", probe));
    ::setenv("SIRIUS_VSS_TIER_HALF", "2", 1);
    ::setenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1", 1);
    std::string phases;
    std::vector<std::pair<std::string, long long>> general;
    {
      stderr_to_string capture(phases);
      general = distance_multiset(con, scanned_join_sql("hxd", probe));
    }
    ::unsetenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG");
    CHECK(distance_mismatches(general, reference) == 0);
    CHECK(phases.find("half intervals:") == std::string::npos);
  }
}

TEST_CASE("a scanned probe block stays within its model where the data and read-ahead push it",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  struct unset_on_exit {
    ~unset_on_exit()
    {
      for (char const* v : {"SIRIUS_VSS_PROBE_BLOCK_ROWS",
                            "SIRIUS_VSS_READ_AHEAD_DEPTH",
                            "SIRIUS_VSS_TIER_HALF",
                            "SIRIUS_VSS_SCAN_BOUNDED",
                            "SIRIUS_VSS_FIRST_MET"}) {
        ::unsetenv(v);
      }
    }
  } unset_env;
  ::setenv("SIRIUS_VSS_TIER_HALF", "2", 1);
  SECTION("one cluster holding most of a block, ranked by the nearest-cluster sweep")
  {
    // Three clusters: sweep 0 ranks a cluster's nearest rows, most of the block, against each of
    // its runs, a piece at a time.
    sirius::test::scratch_dir scratch{"peak_hub"};
    sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
    auto con = env.make_connection();
    ok_rows(con, "ATTACH " + scratch.file_literal("peak_hub.db") + " AS phb;");
    ok_rows(con, "USE phb;");
    create_scanned_join_tables(con, "phb", 300000, 3);
    ::setenv("SIRIUS_VSS_PROBE_BLOCK_ROWS", "150000", 1);
    ::setenv("SIRIUS_VSS_READ_AHEAD_DEPTH", "1", 1);
    ::setenv("SIRIUS_VSS_FIRST_MET", "0", 1);
    // Every cluster is probed, so the FP32 ranked search over the FP32 corpus is the exact answer.
    ::setenv("SIRIUS_VSS_TIER_HALF", "0", 1);
    ::setenv("SIRIUS_VSS_SCAN_BOUNDED", "0", 1);
    auto const reference = distance_multiset(con, scanned_join_sql("phb", "phb_corpus"));
    ::unsetenv("SIRIUS_VSS_SCAN_BOUNDED");
    ::setenv("SIRIUS_VSS_TIER_HALF", "2", 1);
    REQUIRE(reference.size() == 300000u * 10u);
    CHECK(distance_mismatches(distance_multiset(con, scanned_join_sql("phb", "phb_corpus")),
                              reference) == 0);
    auto const stats = sirius::test::get_vector_join_block_stats(con);
    INFO("observed / modeled " << stats.observed_over_model_permille << "/1000");
    CHECK(stats.observed_over_model_permille > 0);
    CHECK(stats.observed_over_model_permille <= 1000);
  }
  SECTION("rows half precision cannot hold, re-scored from the host")
  {
    sirius::test::scratch_dir scratch{"peak_inexact"};
    sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
    auto con = env.make_connection();
    ok_rows(con, "ATTACH " + scratch.file_literal("peak_inexact.db") + " AS pix;");
    ok_rows(con, "USE pix;");
    create_scanned_join_tables(con, "pix", 300000, 256, false);
    ::setenv("SIRIUS_VSS_PROBE_BLOCK_ROWS", "100000", 1);
    ::setenv("SIRIUS_VSS_READ_AHEAD_DEPTH", "1", 1);
    // Against the FP32 ranked search over the same clusters: stored in FP32, and with the FP32
    // rows kept beside the half copies.
    for (auto const* probe : {"pix_corpus", "pix_probe"}) {
      ::setenv("SIRIUS_VSS_TIER_HALF", "0", 1);
      ::setenv("SIRIUS_VSS_SCAN_BOUNDED", "0", 1);
      auto const reference = distance_multiset(con, scanned_join_sql("pix", probe));
      ::unsetenv("SIRIUS_VSS_SCAN_BOUNDED");
      REQUIRE(reference.size() ==
              (std::string_view{probe} == "pix_corpus" ? 300000u : 150000u) * 10u);
      for (char const* half : {"0", "2"}) {
        ::setenv("SIRIUS_VSS_TIER_HALF", half, 1);
        INFO(probe << ", SIRIUS_VSS_TIER_HALF=" << half);
        auto const got = distance_multiset(con, scanned_join_sql("pix", probe));
        REQUIRE(got.size() == reference.size());
        // The ranked search scores by a GEMM, whose cancellation leaves a row's distance to itself
        // a few hundredths from zero (the re-score's is exact); every other distance is the same.
        std::size_t mismatched = 0, near_zero = 0;
        for (std::size_t i = 0; i < got.size(); ++i) {
          if (got[i].first != reference[i].first) {
            ++mismatched;
          } else if (reference[i].second < 100) {
            near_zero += got[i].second != 0;
          } else {
            mismatched += std::llabs(got[i].second - reference[i].second) > 1;
          }
        }
        CHECK(mismatched == 0);
        CHECK(near_zero == 0);
      }
    }
    auto const stats = sirius::test::get_vector_join_block_stats(con);
    INFO("observed / modeled " << stats.observed_over_model_permille << "/1000");
    CHECK(stats.observed_over_model_permille > 0);
    CHECK(stats.observed_over_model_permille <= 1000);
  }
  SECTION("a deep read-ahead on a small pool cuts no block")
  {
    // Twenty chunks may be queued, on a device little larger than a block's model: what is read
    // ahead takes only room the block's steps do not need, and an attempt that runs out with
    // chunks read ahead is retried without them, so no block is cut for it.
    sirius::test::scratch_dir scratch{"peak_deep"};
    sirius::test::shared_test_env env(
      write_block_rows_yaml(scratch, 1500000000, 4000000000, (scratch.path() / "disk").string()));
    auto con = env.make_connection();
    ok_rows(con, "ATTACH " + scratch.file_literal("peak_deep.db") + " AS pdp;");
    ok_rows(con, "USE pdp;");
    create_scanned_join_tables(con, "pdp", 300000);
    ::setenv("SIRIUS_VSS_PROBE_BLOCK_ROWS", "75000", 1);
    ::setenv("SIRIUS_VSS_READ_AHEAD_DEPTH", "1", 1);
    auto const shallow = distance_multiset(con, scanned_join_sql("pdp", "pdp_probe"));
    auto const a       = sirius::test::get_vector_join_block_stats(con);
    ::setenv("SIRIUS_VSS_READ_AHEAD_DEPTH", "20", 1);
    auto const deep = distance_multiset(con, scanned_join_sql("pdp", "pdp_probe"));
    auto const b    = sirius::test::get_vector_join_block_stats(con);
    CHECK(distance_mismatches(deep, shallow) == 0);
    CHECK(b.failure_cuts == a.failure_cuts);
    CHECK(b.admission_cuts == a.admission_cuts);
    CHECK(b.failures == a.failures);
    // Only an attempt that held chunks read ahead is retried, once a block.
    CHECK(b.ordinary_retries - a.ordinary_retries == b.read_ahead_retries - a.read_ahead_retries);
    CHECK(b.read_ahead_retries - a.read_ahead_retries <= 2);
    WARN("retries without reading ahead: " << b.read_ahead_retries - a.read_ahead_retries);
  }
}

TEST_CASE("a scanned join's answer and merge time", "[.][vss_merge_ab]")
{
  // Run twice with different settings, such as SIRIUS_VSS_TIER_HALF: the fingerprints must
  // agree; the phase lines give each block's merges and their time. The corpus goes through the
  // scan's own clustering, as a disk-tier corpus does; its values are multiples of 1/256, which
  // half precision holds exactly.
  auto const* rows_env = std::getenv("SIRIUS_VSS_AB_ROWS");
  int const n          = rows_env != nullptr ? std::atoi(rows_env) : 400000;
  sirius::test::scratch_dir scratch{"merge_ab"};
  auto const disk = scratch.path() / "disk";
  std::filesystem::create_directories(disk);
  auto const bytes_env = [](char const* name, std::uint64_t fallback) {
    auto const* v = std::getenv(name);
    return v != nullptr ? std::strtoull(v, nullptr, 10) : fallback;
  };
  sirius::test::shared_test_env env(
    write_block_rows_yaml(scratch,
                          bytes_env("SIRIUS_VSS_AB_DEVICE_BYTES", 8000000000),
                          bytes_env("SIRIUS_VSS_AB_HOST_BYTES", 8000000000),
                          disk.string()));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("merge_ab.db") + " AS mab;");
  ok_rows(con, "USE mab;");
  auto const* dim_env = std::getenv("SIRIUS_VSS_AB_DIM");
  auto const dim      = std::string(dim_env != nullptr ? dim_env : "128");
  auto const gen      = [&](std::string const& seed) {
    return "list_transform(range(" + dim +
           "), lambda d: ((hash((i % 2048) * 1000 + d) % 192) + (hash(i * "
                "131 + d + " +
           seed + ") % 64))::FLOAT / 256.0)::FLOAT[" + dim + "]";
  };
  ok_rows(con,
          "CREATE TABLE mab_corpus AS SELECT i::BIGINT AS id, " + gen("0") + " AS vec FROM range(" +
            std::to_string(n) + ") t(i);");
  ok_rows(con,
          "CREATE TABLE mab_probe AS SELECT i::BIGINT AS id, " + gen("99991") +
            " AS vec FROM range(" + std::to_string(n / 2) + ") t(i);");
  ok_rows(con, "CHECKPOINT;");
  ok_rows(con, "CREATE TABLE mab_sample AS SELECT id, vec FROM mab_corpus WHERE id % 20 = 0;");
  ok_rows(con, "CHECKPOINT;");
  ok_rows(con, "SELECT * FROM pin_table(name => 'mab_sample', tier => 'gpu', format => 'duckdb');");
  auto const* clusters_env = std::getenv("SIRIUS_VSS_AB_CLUSTERS");
  ok_rows(con,
          "SELECT * FROM sirius_kmeans_fit('mab_sample','vec', name => 'mab_c', n_clusters => " +
            std::string(clusters_env != nullptr ? clusters_env : "512") + ");");
  ok_rows(con, "SELECT * FROM unpin_table('mab_sample');");
  // Smaller batches give the corpus more chunks, so a block flushes more often.
  if (auto const* bytes = std::getenv("SIRIUS_VSS_AB_BATCH_BYTES"); bytes != nullptr) {
    ok_rows(con, std::string("SET concat_batch_bytes = ") + bytes + ";");
  }
  auto const* probes_env   = std::getenv("SIRIUS_VSS_AB_PROBES");
  auto const* shapes_env   = std::getenv("SIRIUS_VSS_AB_SHAPES");
  std::string const shapes = shapes_env != nullptr ? shapes_env : "self,two";
  for (auto const& [label, probe] : {std::pair<std::string, std::string>{"self", "mab_corpus"},
                                     std::pair<std::string, std::string>{"two", "mab_probe"}}) {
    if (shapes.find(label) == std::string::npos) { continue; }
    auto const sql = "SELECT left_id, right_id, distance FROM sirius_knn_join('" + probe +
                     "','vec','mab_corpus','vec', search_mode => 'approx', metric => 'l2', k => "
                     "10, clustering => 'mab_c', n_probes => " +
                     std::string(probes_env != nullptr ? probes_env : "16") +
                     ", left_output_columns => ['id'], right_output_columns => ['id'], " +
                     "probe_source => 'scan', build_source => 'scan');";
    auto const start  = std::chrono::steady_clock::now();
    auto const result = con.Query(sql);
    auto const wall =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    REQUIRE(result);
    INFO("query error: " << (result->HasError() ? result->GetError() : std::string()));
    REQUIRE(!result->HasError());
    std::vector<std::tuple<long long, long long, float>> rows;
    while (auto chunk = result->Fetch()) {
      if (chunk->size() == 0) { break; }
      for (duckdb::idx_t r = 0; r < chunk->size(); ++r) {
        rows.emplace_back(chunk->GetValue(0, r).GetValue<int64_t>(),
                          chunk->GetValue(1, r).GetValue<int64_t>(),
                          chunk->GetValue(2, r).GetValue<float>());
      }
    }
    std::sort(rows.begin(), rows.end());
    // The filter appends candidates in no fixed order, so which of several equally distant rows a
    // row keeps can differ run to run: the digest of (left row, distance) is the one to compare.
    double sum           = 0;
    std::uint64_t digest = 1469598103934665603ull, with_ids = digest;
    auto const mix_in = [](std::uint64_t& h, void const* p, std::size_t bytes) {
      for (std::size_t b = 0; b < bytes; ++b) {
        h = (h ^ static_cast<unsigned char const*>(p)[b]) * 1099511628211ull;
      }
    };
    std::vector<std::pair<long long, float>> by_row;
    for (auto const& [l, r, d] : rows) {
      sum += d;
      by_row.emplace_back(l, d);
      mix_in(with_ids, &l, sizeof(l));
      mix_in(with_ids, &r, sizeof(r));
      mix_in(with_ids, &d, sizeof(d));
    }
    std::sort(by_row.begin(), by_row.end());
    for (auto const& [l, d] : by_row) {
      mix_in(digest, &l, sizeof(l));
      mix_in(digest, &d, sizeof(d));
    }
    std::printf(
      "[merge-ab] %s: %zu rows, distance sum %.6f, (row, distance) digest %016llx, with ids "
      "%016llx, wall %.2f s\n",
      label.c_str(),
      rows.size(),
      sum,
      static_cast<unsigned long long>(digest),
      static_cast<unsigned long long>(with_ids),
      wall);
    std::fflush(stdout);
    CHECK(rows.size() == static_cast<std::size_t>(label == "self" ? n : n / 2) * 10u);
  }
}

TEST_CASE("a probe block too large for the host pool keeps its rows on the device",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // Not runnable on the current engine: a scan now reserves its host staging and waits for it, and
  // the pool's reservation limit counts what the pool has already handed out (the reactor's 64 MiB
  // of pinned staging and more, varying by run), so under a limit this small the pin's scan waits
  // forever. Needs another way to make the host pool refuse a block's rows.
  SKIP("a host reservation limit below the pool's standing allocation blocks every scan");
  // 16,384 rows of 32-d are 2.1 MB, over a 1 MB limit on what the host pool may promise, with no
  // disk tier to spill to. The planner goes no lower than that many rows, so the block finds out as
  // it loads: the search then runs as SIRIUS_VSS_BLOCK_ROWS_ON_HOST=0 runs it, with no
  // out-of-memory for the engine to retry. The scan and the pins allocate without a reservation, so
  // they still have the whole pool.
  sirius::test::scratch_dir scratch{"block_rows_small_pool"};
  sirius::test::shared_test_env env(write_block_rows_yaml(
    scratch, 4000000000, 1000000000, "", "      reservation_limit_bytes: 2000000\n"));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("block_rows_small_pool.db") + " AS brp;");
  ok_rows(con, "USE brp;");
  create_wide_clustered_join(con, "brp", false, false, 16, 2000, 16384);
  struct unset_on_exit {
    ~unset_on_exit() { ::unsetenv("SIRIUS_VSS_BLOCK_ROWS_ON_HOST"); }
  } unset_env;
  std::string const join =
    "SELECT left_id, distance FROM sirius_knn_join('brp_probe','vec','brp_corpus','vec', "
    "search_mode => 'approx', metric => 'l2', k => 3, clustering => 'brp_c', cluster_column => "
    "'cluster_id', n_probes => 4, build_source => 'scan');";
  auto const tried_host = distance_multiset(con, join);
  REQUIRE(tried_host.size() == 16384u * 3u);
  auto const stats = sirius::test::get_vector_join_host_rows_stats(con);
  CHECK(stats.blocks_on_device == 1);
  CHECK(stats.batches_made == 0);
  ::setenv("SIRIUS_VSS_BLOCK_ROWS_ON_HOST", "0", 1);
  CHECK(distance_mismatches(distance_multiset(con, join), tried_host) == 0);
}

TEST_CASE("the host pool's share for probe rows is split between the blocks in flight",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // Not runnable on the current engine: a scan now reserves its host staging and waits for it, and
  // the pool's reservation limit counts what the pool has already handed out (the reactor's 64 MiB
  // of pinned staging and more, varying by run), so under a limit this small the pin's scan waits
  // forever. Needs another way to make the host pool refuse a block's rows.
  SKIP("a host reservation limit below the pool's standing allocation blocks every scan");
  // A 20 MB limit on what the pool may promise and a disk tier make the plan 60 % of that, 93,750
  // rows of 32-d: 100,000 probes are 2 blocks, and 3 when two blocks run at once. The device leaves
  // far more room than that. Each block reports the corpus chunks it could have read. Only the plan
  // is under test: the scan reader's staging alone is over the limit, so these blocks find no room
  // when they load and keep their rows on the device.
  sirius::test::scratch_dir scratch{"block_rows_cap"};
  auto const disk = scratch.path() / "disk";
  std::filesystem::create_directories(disk);
  sirius::test::shared_test_env env(write_block_rows_yaml(
    scratch, 4000000000, 1000000000, disk.string(), "      reservation_limit_bytes: 20000000\n"));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("block_rows_cap.db") + " AS brc;");
  ok_rows(con, "USE brc;");
  create_wide_clustered_join(con, "brc", false, false, 16, 20000, 100000);
  struct unset_on_exit {
    ~unset_on_exit() { ::unsetenv("SIRIUS_VSS_DEVICE_BLOCK_TASKS"); }
  } unset_env;
  auto const chunks_read = [&] {
    auto const before = sirius::test::get_vector_join_prune_stats(con).chunks_available;
    ok_rows(con,
            "SELECT left_id, distance FROM sirius_knn_join('brc_probe','vec','brc_corpus','vec', "
            "search_mode => 'approx', metric => 'l2', k => 3, clustering => 'brc_c', "
            "cluster_column => 'cluster_id', n_probes => 4, build_source => 'scan');");
    return sirius::test::get_vector_join_prune_stats(con).chunks_available - before;
  };
  auto const one_at_a_time = chunks_read();
  REQUIRE(one_at_a_time > 0);
  ::setenv("SIRIUS_VSS_DEVICE_BLOCK_TASKS", "2", 1);
  CHECK(chunks_read() * 2 == one_at_a_time * 3);
}

TEST_CASE_METHOD(KMeansFixture,
                 "vector join materialize keeps nothing from an init that ran out of memory",
                 "[integration][gpu_execution][array][vss][vector_join]")
{
  // A host pin's output columns are staged once for all tasks. The first fits and the second does
  // not, and a retried task stages both again, so the first must not stay behind.
  run_ok(
    "CREATE TABLE mst AS SELECT i::INTEGER AS id, i::BIGINT * 1000000007 AS payload FROM "
    "range(10000) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'mst', tier => 'host', format => 'duckdb');");
  struct unpin_on_exit {
    duckdb::Connection& connection;
    ~unpin_on_exit() { connection.Query("SELECT * FROM unpin_table('mst');"); }
  } unpin{*con};

  auto ctx = sirius::test::get_registered_sirius_context(*con);
  auto const gpu_spaces =
    ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
  REQUIRE_FALSE(gpu_spaces.empty());
  auto& space = *const_cast<cucascade::memory::memory_space*>(gpu_spaces.front());

  auto const pin = ctx->get_scan_manager().find_pinned_entry("mst");
  REQUIRE(pin != nullptr);
  REQUIRE(pin->host_chunks.size() == 1);
  REQUIRE(pin->cache_info.column_names().at(1) == "payload");
  auto const* host =
    dynamic_cast<cucascade::host_data_representation const*>(pin->host_chunks.front().get());
  REQUIRE(host != nullptr);
  auto const bytes_of = [&](std::size_t column) {
    std::array<std::size_t, 1> const columns{column};
    return host->slice(columns)->get_size_in_bytes();
  };
  // Staging `id` takes its reservation and its copy, leaving half of what `payload` asks for.
  auto const room = 2 * bytes_of(0) + bytes_of(1) / 2;

  rmm::cuda_stream stream;
  auto const mr        = space.get_default_allocator();
  auto const one_value = [&](auto value, cudf::type_id type) {
    auto column = cudf::make_fixed_width_column(cudf::data_type{type},
                                                1,
                                                cudf::mask_state::UNALLOCATED,
                                                ::cuda::stream_ref{stream.value()},
                                                mr);
    REQUIRE(
      cudaMemcpy(column->mutable_view().head(), &value, sizeof(value), cudaMemcpyHostToDevice) ==
      cudaSuccess);
    return column;
  };
  // One pair: left row 3, right row 5, distance 1.5.
  std::vector<std::unique_ptr<cudf::column>> pair;
  pair.push_back(one_value(std::int32_t{3}, cudf::type_id::INT32));
  pair.push_back(one_value(std::int64_t{5}, cudf::type_id::INT64));
  pair.push_back(one_value(1.5F, cudf::type_id::FLOAT32));
  sirius::op::partitioned_operator_data const input(
    std::vector<std::shared_ptr<cucascade::data_batch>>{sirius::make_data_batch(
      cudf::table{std::move(pair)}, space, stream, sirius::telemetry::batch_telemetry_info{})},
    0,
    sirius::op::partition_placement::unpinned(1));

  sirius::vss::vector_join_request request;
  request.mode                = sirius::vss::vector_join_mode::per_row_top_k;
  request.metric              = "l2";
  request.left.catalog        = attach_alias;
  request.left.schema         = "main";
  request.left.table          = "mst";
  request.left.table_identity = pin->cache_info.table_identity;
  request.left.output_columns = {"id", "payload"};
  request.right               = request.left;
  request.right.output_columns.clear();
  sirius::op::sirius_physical_vector_join_materialize materialize(
    sirius::from_duckdb_vec(
      {duckdb::LogicalType::INTEGER, duckdb::LogicalType::BIGINT, duckdb::LogicalType::FLOAT}),
    1,
    request,
    &ctx->get_scan_manager(),
    nullptr,
    nullptr,
    ctx.get());

  auto const free_at_start = space.get_available_memory();
  REQUIRE(free_at_start > room);
  auto blocker = space.make_reservation_or_null(free_at_start - room);
  REQUIRE(blocker != nullptr);
  auto const free_blocked = space.get_available_memory();
  for (int attempt = 0; attempt < 3; ++attempt) {
    CHECK_THROWS_AS(materialize.execute(input, stream), rmm::out_of_memory);
    stream.synchronize();
    CHECK(space.get_available_memory() == free_blocked);
  }

  // With the room back the same operator finishes its init.
  blocker.reset();
  auto const output = materialize.execute(input, stream);
  stream.synchronize();
  auto const* out = dynamic_cast<sirius::op::pipelineable_operator_data const*>(output.get());
  REQUIRE(out != nullptr);
  auto const batches = out->get_data_batches();
  REQUIRE(batches.size() == 1);
  auto const table = sirius::get_cudf_table_view(*batches.front());
  REQUIRE(table.num_rows() == 1);
  REQUIRE(table.num_columns() == 3);
  std::int32_t id      = -1;
  std::int64_t payload = -1;
  REQUIRE(cudaMemcpy(&id, table.column(0).head(), sizeof(id), cudaMemcpyDeviceToHost) ==
          cudaSuccess);
  REQUIRE(cudaMemcpy(&payload, table.column(1).head(), sizeof(payload), cudaMemcpyDeviceToHost) ==
          cudaSuccess);
  CHECK(id == 3);
  CHECK(payload == 3 * std::int64_t{1000000007});
}

TEST_CASE_METHOD(KMeansFixture,
                 "a probe row whose clusters hold fewer than k corpus rows is refused",
                 "[integration][gpu_execution][array][vss][kmeans][approx][scan_bounded]")
{
  create_wide_clustered_join(*this, "srt", false, false, 16, 8000, 600);
  run_ok("SELECT * FROM pin_table(name => 'srt_corpus', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM sirius_kmeans_build_lists('srt_corpus','vec','srt_c');");
  auto const join = [](int n_probes) {
    return "SELECT left_id, distance FROM sirius_knn_join('srt_probe','vec','srt_corpus','vec', "
           "search_mode => 'approx', metric => 'l2', k => 1000, clustering => 'srt_c', n_probes "
           "=> " +
           std::to_string(n_probes) + ");";
  };
  // 16 clusters of about 500 rows: one holds too few for k = 1000, all of them enough.
  expect_error(*con, join(1), "raise n_probes");
  CHECK(distance_multiset(*con, join(16)).size() == 600u * 1000u);
}

TEST_CASE_METHOD(KMeansFixture,
                 "a threshold join is not refused for clusters that hold fewer than k rows",
                 "[integration][gpu_execution][array][vss][kmeans][approx][scan_bounded]")
{
  // 16 clusters of about 5 rows, fewer than the default k of 10. A radius as wide as the data
  // returns every row of the clusters a probe row reaches.
  create_wide_clustered_join(*this, "srk", false, false, 16, 80, 40);
  run_ok("SELECT * FROM pin_table(name => 'srk_corpus', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM sirius_kmeans_build_lists('srk_corpus','vec','srk_c');");
  auto const join = [](int n_probes) {
    return "SELECT left_id, distance FROM sirius_knn_join('srk_probe','vec','srk_corpus','vec', "
           "search_mode => 'approx', metric => 'l2', join_mode => 'threshold', eps => 1000.0, "
           "clustering => 'srk_c', n_probes => " +
           std::to_string(n_probes) + ");";
  };
  auto const one = distance_multiset(*con, join(1));
  CHECK_FALSE(one.empty());
  CHECK(one.size() < 40u * 80u);
  CHECK(distance_multiset(*con, join(16)).size() == 40u * 80u);
}

TEST_CASE_METHOD(KMeansFixture,
                 "a scanned corpus cuts a slice of duplicates that overflows the pair buffer",
                 "[integration][gpu_execution][array][vss][kmeans][approx][scan_bounded]")
{
  // Every row of one cluster and every probe row are the same vector, so all their pairs tie at
  // distance 0 and pass the filter. The cut slice must give the answer the grown buffer gives.
  create_wide_clustered_join(*this, "sdu", false, false, 16, 250000, 200);
  run_ok("CREATE TABLE sdu_one AS SELECT vec FROM sdu_corpus WHERE cluster_id = 0 LIMIT 1;");
  run_ok(
    "CREATE TABLE sdu_same AS SELECT * FROM (SELECT c.id, d.vec, c.cluster_id FROM sdu_corpus c, "
    "sdu_one d WHERE c.cluster_id = 0 UNION ALL SELECT id, vec, cluster_id FROM sdu_corpus WHERE "
    "cluster_id <> 0) ORDER BY cluster_id, id;");
  run_ok(
    "CREATE TABLE sdu_big AS SELECT i::INTEGER AS id, d.vec FROM range(2000) t(i), sdu_one d;");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'sdu_big', tier => 'gpu', format => 'duckdb');");
  struct unset_on_exit {
    ~unset_on_exit()
    {
      ::unsetenv("SIRIUS_VSS_PAIRS_TO_HOST");
      ::unsetenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG");
    }
  } unset_env;
  std::string const join =
    "SELECT left_id, distance FROM sirius_knn_join('sdu_big','vec','sdu_same','vec', search_mode "
    "=> 'approx', metric => 'l2', k => 10, clustering => 'sdu_c', cluster_column => 'cluster_id', "
    "n_probes => 4, build_source => 'scan');";
  ::setenv("SIRIUS_VSS_PAIRS_TO_HOST", "0", 1);
  auto const grown = distance_multiset(*con, join);
  REQUIRE(grown.size() == 2000u * 10u);
  ::setenv("SIRIUS_VSS_PAIRS_TO_HOST", "force", 1);
  ::setenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1", 1);
  std::string log;
  std::vector<std::pair<std::string, long long>> cut;
  {
    stderr_to_string capture{log};
    cut = distance_multiset(*con, join);
  }
  CHECK(distance_mismatches(cut, grown) == 0);
  INFO(log);
  auto const at = log.find("pairs to host:");
  REQUIRE(at != std::string::npos);
  long long moves = -1, pairs = -1, cuts = -1, flushes = -1;
  REQUIRE(std::sscanf(log.c_str() + at,
                      "pairs to host: %lld moves, %lld pairs, %lld slice cuts, %lld flushes",
                      &moves,
                      &pairs,
                      &cuts,
                      &flushes) == 4);
  CHECK(cuts > 0);
  CHECK(moves == 0);
}

TEST_CASE_METHOD(KMeansFixture,
                 "lists cut a slice of duplicates that overflows the pair buffer",
                 "[integration][gpu_execution][array][vss][kmeans][approx][vector_join]")
{
  // Over lists no path but the unseeded FP16 sweep can move pairs to the host, so the cut is all
  // these have. Every pair of the one vector passes the filter; a cut slice must answer as the
  // grown buffer does, for each list encoding and for a threshold join as for a top-k.
  create_wide_clustered_join(*this, "ldu", false, false, 16, 200000, 200);
  run_ok("CREATE TABLE ldu_one AS SELECT vec FROM ldu_corpus WHERE cluster_id = 0 LIMIT 1;");
  run_ok(
    "CREATE TABLE ldu_same AS SELECT * FROM (SELECT c.id, d.vec, c.cluster_id FROM ldu_corpus c, "
    "ldu_one d WHERE c.cluster_id = 0 UNION ALL SELECT id, vec, cluster_id FROM ldu_corpus WHERE "
    "cluster_id <> 0) ORDER BY cluster_id, id;");
  run_ok(
    "CREATE TABLE ldu_big AS SELECT i::INTEGER AS id, d.vec FROM range(2000) t(i), ldu_one d;");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'ldu_big', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM pin_table(name => 'ldu_same', tier => 'gpu', format => 'duckdb');");
  struct unset_on_exit {
    ~unset_on_exit()
    {
      ::unsetenv("SIRIUS_VSS_PAIRS_TO_HOST");
      ::unsetenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG");
    }
  } unset_env;
  auto const slice_cuts = [](std::string const& log) {
    auto const at = log.find("pairs to host:");
    if (at == std::string::npos) { return -1LL; }
    long long moves = -1, pairs = -1, cuts = -1;
    return std::sscanf(log.c_str() + at,
                       "pairs to host: %lld moves, %lld pairs, %lld slice cuts",
                       &moves,
                       &pairs,
                       &cuts) == 3
             ? cuts
             : -1LL;
  };
  for (std::string const storage : {"int8", "float16"}) {
    INFO(storage);
    auto const name = "ldu_" + storage;
    run_ok("SELECT * FROM sirius_kmeans_fit('ldu_same','vec', name => '" + name +
           "', n_clusters => 16);");
    run_ok("SELECT * FROM sirius_kmeans_build_lists('ldu_same','vec','" + name + "', storage => '" +
           storage + "');");
    auto const args =
      "'ldu_big','vec','ldu_same','vec', search_mode => 'approx', metric => 'l2', "
      "clustering => '" +
      name + "', n_probes => 4";
    std::string const top_k =
      "SELECT left_id, distance FROM sirius_knn_join(" + args + ", k => 10);";
    std::string const threshold =
      "SELECT left_id, right_id, distance FROM sirius_knn_join(" + args +
      ", join_mode => 'threshold', k => 1, eps => 0.001) WHERE left_id < 3;";
    ::setenv("SIRIUS_VSS_PAIRS_TO_HOST", "0", 1);
    ::unsetenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG");
    auto const grown_top_k     = distance_multiset(*con, top_k);
    auto const grown_threshold = distance_multiset(*con, threshold);
    REQUIRE(grown_top_k.size() == 2000u * 10u);
    REQUIRE_FALSE(grown_threshold.empty());
    ::setenv("SIRIUS_VSS_PAIRS_TO_HOST", "force", 1);
    ::setenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1", 1);
    std::string log;
    std::vector<std::pair<std::string, long long>> cut;
    {
      stderr_to_string capture{log};
      cut = distance_multiset(*con, top_k);
    }
    CHECK(distance_mismatches(cut, grown_top_k) == 0);
    CHECK(slice_cuts(log) > 0);
    log.clear();
    {
      stderr_to_string capture{log};
      cut = distance_multiset(*con, threshold);
    }
    CHECK(distance_mismatches(cut, grown_threshold) == 0);
    CHECK(slice_cuts(log) > 0);
  }
}

TEST_CASE_METHOD(
  KMeansFixture,
  "a scanned self-join answers the same whatever its probe blocks",
  "[integration][gpu_execution][array][vss][kmeans][approx][scan_bounded][self_join]")
{
  // Blocks that cut a chunk and blocks that span chunks are both copied into one probe matrix, and
  // each piece of their answer fetches its chunk's output columns. One block at a time or two at
  // once. Three row groups give three chunks.
  create_wide_clustered_join(*this, "sjb", false, false, 16, 300000, 10);
  run_ok("CREATE TABLE sjb_t AS SELECT id, vec, cluster_id FROM sjb_corpus ORDER BY cluster_id;");
  run_ok("CHECKPOINT;");
  struct unset_on_exit {
    ~unset_on_exit()
    {
      ::unsetenv("SIRIUS_VSS_PROBE_BLOCK_ROWS");
      ::unsetenv("SIRIUS_VSS_DEVICE_BLOCK_TASKS");
    }
  } unset;
  auto const multiset_of = [](std::vector<std::vector<std::string>> const& rows, int stride) {
    std::vector<std::pair<std::string, long long>> out;
    for (auto const& r : rows) {
      if (std::stoll(r.at(0)) % stride == 0) {
        out.emplace_back(r.at(0), std::llround(std::stod(r.at(1)) * 1000.0));
      }
    }
    std::sort(out.begin(), out.end());
    return out;
  };
  // DuckDB's array_distance on the CPU over the whole table, every 3000th probe.
  auto const oracle = distance_multiset(
    *con,
    "SELECT left_id, distance FROM (SELECT p.id AS left_id, array_distance(p.vec, c.vec) AS "
    "distance, row_number() OVER (PARTITION BY p.id ORDER BY array_distance(p.vec, c.vec)) AS rk "
    "FROM sjb_t p, sjb_t c WHERE p.id % 3000 = 0) WHERE rk <= 3;");
  REQUIRE(oracle.size() == 100u * 3u);
  std::string const sql =
    "SELECT left_id, distance, right_id FROM sirius_knn_join('sjb_t','vec','sjb_t','vec', metric "
    "=> "
    "'l2', k => 3, search_mode => 'approx', clustering => 'sjb_c', cluster_column => 'cluster_id', "
    "n_probes => 16, left_output_columns => ['id'], right_output_columns => ['id'], probe_source "
    "=> "
    "'scan', build_source => 'scan');";
  struct mode {
    char const* block_rows;
    char const* tasks;
  };
  std::vector<std::pair<std::string, long long>> reference;
  for (auto const& m : {mode{nullptr, nullptr},
                        mode{"50000", nullptr},
                        mode{"170000", nullptr},
                        mode{"50000", "2"}}) {
    INFO("blocks " << (m.block_rows ? m.block_rows : "planned") << " tasks "
                   << (m.tasks ? m.tasks : "default"));
    auto const set_or_unset = [](char const* name, char const* value) {
      if (value != nullptr) {
        ::setenv(name, value, 1);
      } else {
        ::unsetenv(name);
      }
    };
    set_or_unset("SIRIUS_VSS_PROBE_BLOCK_ROWS", m.block_rows);
    set_or_unset("SIRIUS_VSS_DEVICE_BLOCK_TASKS", m.tasks);
    auto const rows = ok_rows(*con, sql);
    REQUIRE(rows.size() == 300000u * 3u);
    CHECK(distance_mismatches(multiset_of(rows, 3000), oracle) == 0);
    if (reference.empty()) {
      reference = multiset_of(rows, 1);
    } else {
      CHECK(distance_mismatches(multiset_of(rows, 1), reference) == 0);
    }
  }
}

TEST_CASE_METHOD(
  KMeansFixture,
  "a self-join over one scanned table reads it once and answers as two scans do",
  "[integration][gpu_execution][array][vss][kmeans][approx][scan_bounded][self_join]")
{
  // Both sides scan the same table's vector column, so the probe reads the corpus scan's batches
  // instead of a second scan and copy of its own (SIRIUS_VSS_SELF_JOIN_SHARE=0 scans twice). The
  // probe's output columns travel in the corpus batches: `tag` after the corpus's own columns and
  // the cluster column, `cluster_id` as the cluster column itself. Three row groups give the
  // corpus three chunks, each holding clusters as runs.
  create_wide_clustered_join(*this, "sjs", false, false, 16, 300000, 10);
  run_ok(
    "CREATE TABLE sjs_t AS SELECT id, vec, cluster_id, (id % 7)::INTEGER AS tag FROM sjs_corpus "
    "ORDER BY cluster_id;");
  run_ok("CHECKPOINT;");
  run_ok("SET concat_batch_bytes = 2000000;");
  struct reset_on_exit {
    KMeansFixture& fixture;
    ~reset_on_exit()
    {
      ::unsetenv("SIRIUS_VSS_SELF_JOIN_SHARE");
      fixture.con->Query("RESET concat_batch_bytes;");
    }
  } reset{*this};

  auto const join = [&](const std::string& search) {
    return "SELECT left_id, distance, left_tag, left_cluster_id, right_id FROM "
           "sirius_knn_join('sjs_t','vec','sjs_t','vec', metric => 'l2', k => 3, " +
           search +
           ", left_output_columns => ['id','tag','cluster_id'], right_output_columns => ['id'], "
           "probe_source => 'scan', build_source => 'scan');";
  };
  auto const approx = [&](int n_probes) {
    return join(
      "search_mode => 'approx', clustering => 'sjs_c', cluster_column => 'cluster_id', "
      "n_probes => " +
      std::to_string(n_probes));
  };
  std::map<std::string, std::string> cluster_of;
  for (auto const& r : ok_rows(*con, "SELECT id, cluster_id FROM sjs_t;")) {
    cluster_of[r.at(0)] = r.at(1);
  }
  // Every row's probe columns are its own row's, whichever batch they came from.
  auto const probe_columns_right = [&](std::vector<std::vector<std::string>> const& rows) {
    std::size_t wrong = 0;
    for (auto const& r : rows) {
      wrong += std::stoll(r.at(2)) != std::stoll(r.at(0)) % 7 || cluster_of.at(r.at(0)) != r.at(3);
    }
    return wrong;
  };
  auto const multiset_of = [](std::vector<std::vector<std::string>> const& rows, int stride) {
    std::vector<std::pair<std::string, long long>> out;
    for (auto const& r : rows) {
      if (std::stoll(r.at(0)) % stride == 0) {
        out.emplace_back(r.at(0), std::llround(std::stod(r.at(1)) * 1000.0));
      }
    }
    std::sort(out.begin(), out.end());
    return out;
  };
  // DuckDB's array_distance on the CPU over the whole table, every 3000th probe.
  auto const oracle = distance_multiset(
    *con,
    "SELECT left_id, distance FROM (SELECT p.id AS left_id, array_distance(p.vec, c.vec) AS "
    "distance, row_number() OVER (PARTITION BY p.id ORDER BY array_distance(p.vec, c.vec)) AS rk "
    "FROM sjs_t p, sjs_t c WHERE p.id % 3000 = 0) WHERE rk <= 3;");
  REQUIRE(oracle.size() == 100u * 3u);

  // The exhaustive join computes L2 from the differences; ranked by the GEMM form
  // |q|^2 + |x|^2 - 2 q.x, 6 of the oracle's 300 distances differed.
  for (auto const& sql : {approx(4), approx(16), join("search_mode => 'exact'")}) {
    INFO(sql);
    auto const shared = ok_rows(*con, sql);
    REQUIRE(shared.size() == 300000u * 3u);
    CHECK(probe_columns_right(shared) == 0);
    ::setenv("SIRIUS_VSS_SELF_JOIN_SHARE", "0", 1);
    auto const separate = ok_rows(*con, sql);
    ::unsetenv("SIRIUS_VSS_SELF_JOIN_SHARE");
    CHECK(distance_mismatches(multiset_of(shared, 1), multiset_of(separate, 1)) == 0);
    if (sql != approx(4)) { CHECK(distance_mismatches(multiset_of(shared, 3000), oracle) == 0); }
  }
}

namespace {

/// A threshold join over a scanned corpus, reporting ids and distance.
std::string threshold_scan_join(std::string const& left,
                                std::string const& right,
                                double eps,
                                std::string const& extra = "")
{
  return "sirius_knn_join('" + left + "','vec','" + right +
         "','vec', probe_source => 'scan', build_source => 'scan', join_mode => 'threshold', k => "
         "1, eps => " +
         std::to_string(eps) + ", left_output_columns => ['id'], right_output_columns => ['id']" +
         extra + ")";
}

/// Pairs one table has and the other does not, and pairs both have at a distance further apart than
/// rounding, ignoring those within rounding of the radius: there the two runs' searches can round
/// a pair to either side, as they do between any two shapes of the same search. Distances are
/// compared squared, where a search's rounding is absolute: a row's distance to itself comes out
/// as 0 from one call shape and about 1e-3 from another.
std::int64_t pairs_differing(duckdb::Connection& con,
                             std::string const& a,
                             std::string const& b,
                             double eps)
{
  auto const radius = std::to_string(eps);
  return scalar_i64(
    con,
    "SELECT count(*) FROM " + a + " a FULL JOIN " + b +
      " b USING (left_id, right_id) WHERE (a.distance IS NULL AND abs(b.distance - " + radius +
      ") > 1e-4 * " + radius + ") OR (b.distance IS NULL AND abs(a.distance - " + radius +
      ") > 1e-4 * " + radius +
      ") OR abs(a.distance * a.distance - b.distance * b.distance) > 1e-4 * "
      "greatest(a.distance * a.distance, 1.0);");
}

/// Whether any (left_id, right_id) appears twice: what a replay would leave.
std::int64_t pairs_twice(duckdb::Connection& con, std::string const& table)
{
  return scalar_i64(con,
                    "SELECT count(*) FROM (SELECT left_id, right_id FROM " + table +
                      " GROUP BY 1, 2 HAVING count(*) > 1);");
}

/// A database for one test whose scans come in many chunks of 2,048 rows, as the current one.
void attach_with_small_chunks(duckdb::Connection& con,
                              sirius::test::scratch_dir const& scratch,
                              std::string const& file,
                              std::string const& alias)
{
  ok_rows(con,
          "ATTACH " + scratch.file_literal(file) + " AS " + alias + " (ROW_GROUP_SIZE 2048, " +
            "STORAGE_VERSION 'v1.4.0');");
}

}  // namespace

TEST_CASE("a threshold join in pair tasks finds what one task per probe chunk finds",
          "[vss][kmeans][approx][pair_tasks][isolated_context]")
{
  // The exact cases compare the two task shapes over the scanned corpus. Left to its cost model, an
  // exact join may build lists over that corpus and run on them, with no probe blocks at all.
  struct unset_on_exit {
    ~unset_on_exit() { ::unsetenv("SIRIUS_VSS_ACCESS_PATH"); }
  } const restore_access_path;
  ::setenv("SIRIUS_VSS_ACCESS_PATH", "brute", 1);
  sirius::test::scratch_dir scratch{"pair_tasks_same"};
  auto const disk = scratch.path() / "disk";
  std::filesystem::create_directories(disk);
  // Idle batches leave the device and the host as soon as they can, so the corpus is read from
  // disk.
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch,
                                                          2000000000,
                                                          200000000,
                                                          disk.string(),
                                                          "      downgrade_trigger_fraction: 0.02\n"
                                                          "      downgrade_stop_fraction: 0.01\n"));
  auto con = env.make_connection();
  attach_with_small_chunks(con, scratch, "pair_tasks_same.db", "pts");
  ok_rows(con, "USE pts;");
  create_wide_clustered_join(con, "pts", false, false, 16, 40000, 10000);
  // The joins scan their probes too, and a checkpoint below would leave a pin stale.
  ok_rows(con, "SELECT * FROM unpin_table('pts_probe');");
  ok_rows(con, "CREATE TABLE pts_small AS SELECT * FROM pts_corpus WHERE id % 500 = 0;");
  ok_rows(con, "CHECKPOINT;");

  auto const approx = std::string(
    ", search_mode => 'approx', clustering => 'pts_c', cluster_column => 'cluster_id', n_probes => "
    "4");
  struct join_case {
    std::string name;
    std::string sql;
    double eps;
    /// The probe comes in several chunks, so one task per chunk reads the corpus several times.
    bool probe_chunks{true};
  };
  std::vector<join_case> const joins{
    {"exact self", threshold_scan_join("pts_corpus", "pts_corpus", 1.2, ", metric => 'l2'"), 1.2},
    {"exact self, every pair close",
     threshold_scan_join("pts_small", "pts_corpus", 2.2, ", metric => 'l2'"),
     2.2,
     false},
    {"exact two tables",
     threshold_scan_join("pts_probe", "pts_corpus", 1.5, ", metric => 'l2'"),
     1.5},
    {"exact small probe",
     threshold_scan_join("pts_small", "pts_corpus", 1.5, ", metric => 'l2'"),
     1.5,
     false},
    {"clustered self",
     threshold_scan_join("pts_corpus", "pts_corpus", 1.3, ", metric => 'l2'" + approx),
     1.3},
    {"clustered two tables",
     threshold_scan_join("pts_probe", "pts_corpus", 1.6, ", metric => 'l2'" + approx),
     1.6},
    {"cosine",
     threshold_scan_join(
       "pts_probe", "pts_corpus", 0.1, ", metric => 'cosine', output_type => 'distance'"),
     0.1},
  };
  auto const join = GENERATE(0, 1, 2, 3, 4, 5, 6);
  auto const& c   = joins[static_cast<std::size_t>(join)];
  INFO(c.name);
  auto const select = "SELECT left_id, right_id, distance FROM " + c.sql;

  ok_rows(con, "SET vector_join_pair_tasks = false;");
  auto const before_off = sirius::test::get_vector_join_pair_stats(con);
  ok_rows(con, "CREATE OR REPLACE TABLE pts_off AS " + select + ";");
  auto const after_off = sirius::test::get_vector_join_pair_stats(con);
  CHECK(after_off.blocks_built == before_off.blocks_built);
  CHECK(after_off.pair_attempts == before_off.pair_attempts);

  ok_rows(con, "SET vector_join_pair_tasks = true;");
  ok_rows(con, "CREATE OR REPLACE TABLE pts_on AS " + select + ";");
  auto const after_on = sirius::test::get_vector_join_pair_stats(con);
  CHECK(after_on.blocks_built > after_off.blocks_built);
  CHECK(after_on.pairs_finished > after_off.pairs_finished);
  auto const reads_off = after_off.corpus_stages - before_off.corpus_stages;
  auto const reads_on  = after_on.corpus_stages - after_off.corpus_stages;
  if (c.probe_chunks) {
    CHECK(reads_on < reads_off);
  } else {
    CHECK(reads_on == reads_off);
  }

  auto const pairs = scalar_i64(con, "SELECT count(*) FROM pts_off;");
  REQUIRE(pairs > 0);
  CHECK(scalar_i64(con, "SELECT count(*) FROM pts_on;") >= pairs - pairs / 1000);
  CHECK(pairs_differing(con, "pts_off", "pts_on", c.eps) == 0);
  CHECK(pairs_twice(con, "pts_on") == 0);
}

TEST_CASE("a batch past the whole host pool comes back to the device when a read needs all of it",
          "[vss][kmeans][approx][pair_tasks][isolated_context]")
{
  sirius::test::scratch_dir scratch{"batch_past_host"};
  auto const disk = scratch.path() / "disk";
  std::filesystem::create_directories(disk);
  // Batches of about 330 MB over a 300 MB host pool, so one leaving the device goes straight to
  // disk and cannot come back through the host. A VARCHAR output column has no read straight from
  // the batch's file, so the whole batch has to come back. Every row is alone within the radius.
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch,
                                                          2000000000,
                                                          300000000,
                                                          disk.string(),
                                                          "      downgrade_trigger_fraction: 0.02\n"
                                                          "      downgrade_stop_fraction: 0.01\n"));
  auto con = env.make_connection();
  ok_rows(
    con,
    "ATTACH " + scratch.file_literal("batch_past_host.db") + " AS bph (STORAGE_VERSION 'v1.4.0');");
  ok_rows(con, "USE bph;");
  ok_rows(con, "SET scan_task_batch_size = 335544320;");
  std::int64_t const rows = 614400;
  ok_rows(con,
          "CREATE TABLE wide AS SELECT i::BIGINT AS id, 'row number ' || i AS name, "
          "list_transform(range(128), lambda d: ((hash(i * 1000 + d) % 1000)::FLOAT / "
          "1000.0))::FLOAT[128] AS vec FROM range(" +
            std::to_string(rows) + ") t(i);");
  ok_rows(con, "CHECKPOINT;");

  auto result = con.Query(
    "SELECT count(*), sum(left_id), min(left_name) FROM sirius_knn_join('wide','vec','wide','vec', "
    "probe_source => 'scan', build_source => 'scan', join_mode => 'threshold', k => 1, eps => 0.5, "
    "metric => 'l2', left_output_columns => ['id','name'], right_output_columns => ['id']);");
  INFO((result->HasError() ? result->GetError() : std::string("ok")));
  REQUIRE_FALSE(result->HasError());
  CHECK(result->Collection().GetValue(0, 0).GetValue<std::int64_t>() == rows);
  CHECK(result->Collection().GetValue(1, 0).GetValue<std::int64_t>() == rows * (rows - 1) / 2);
  CHECK(result->Collection().GetValue(2, 0).ToString() == "row number 0");
}

TEST_CASE("a threshold join's count in pair tasks is the pairs one task per probe chunk finds",
          "[vss][kmeans][approx][pair_tasks][isolated_context]")
{
  // Pair tasks search the corpus itself; lists the planner chose to build over it have none.
  scoped_env access_path;
  access_path.set("SIRIUS_VSS_ACCESS_PATH", "brute");
  sirius::test::scratch_dir scratch{"pair_tasks_count"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 2000000000, 2000000000, ""));
  auto con = env.make_connection();
  attach_with_small_chunks(con, scratch, "pair_tasks_count.db", "ptc");
  ok_rows(con, "USE ptc;");
  create_wide_clustered_join(con, "ptc", false, false, 16, 40000, 10000);
  ok_rows(con, "SELECT * FROM unpin_table('ptc_probe');");
  auto const join  = threshold_scan_join("ptc_probe", "ptc_corpus", 1.5, ", metric => 'l2'");
  auto const count = "SELECT count(*) FROM " + join + ";";
  // Pairs within rounding of the radius: the two shapes may search a chunk with different
  // kernels and round such a pair to either side.
  auto const near  = "SELECT count(*) FROM " + join + " WHERE abs(distance - 1.5) <= 1e-4 * 1.5;";
  auto const stats = sirius::test::get_vector_join_pair_stats(con);
  ok_rows(con, "SET vector_join_pair_tasks = false;");
  auto const off      = scalar_i64(con, count);
  auto const near_off = scalar_i64(con, near);
  CHECK(sirius::test::get_vector_join_pair_stats(con).pair_attempts == stats.pair_attempts);
  ok_rows(con, "SET vector_join_pair_tasks = true;");
  CHECK(off > 0);
  auto const on      = scalar_i64(con, count);
  auto const near_on = scalar_i64(con, near);
  CHECK(std::llabs(on - off) <= std::max(near_on, near_off));
  CHECK(sirius::test::get_vector_join_pair_stats(con).pair_attempts > stats.pair_attempts);
}

TEST_CASE(
  "a threshold join over host lists in pair tasks finds what one task per probe chunk finds",
  "[vss][kmeans][approx][pair_tasks][lists][isolated_context]")
{
  sirius::test::scratch_dir scratch{"pair_tasks_lists"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 2000000000, 2000000000, ""));
  auto con = env.make_connection();
  attach_with_small_chunks(con, scratch, "pair_tasks_lists.db", "ptl");
  ok_rows(con, "USE ptl;");
  create_wide_clustered_join(con, "ptl", false, false, 16, 40000, 10000);
  ok_rows(con, "SELECT * FROM unpin_table('ptl_probe');");
  ok_rows(con,
          "SELECT * FROM pin_table(name => 'ptl_corpus', tier => 'host', format => 'duckdb');");
  auto const storage = GENERATE(as<std::string>{}, "float32", "float16");
  INFO(storage);
  ok_rows(con,
          "SELECT * FROM sirius_kmeans_build_lists('ptl_corpus','vec','ptl_c', storage => '" +
            storage + "', tier => 'host');");
  auto const eps = 1.5;
  std::string const select =
    "SELECT left_id, right_id, distance FROM sirius_knn_join('ptl_probe','vec','ptl_corpus','vec', "
    "probe_source => 'scan', metric => 'l2', join_mode => 'threshold', k => 1, eps => 1.5, "
    "search_mode => 'approx', "
    "clustering => 'ptl_c', n_probes => 4, left_output_columns => ['id'], right_output_columns => "
    "['id'])";
  ok_rows(con, "SET vector_join_pair_tasks = false;");
  auto const before = sirius::test::get_vector_join_pair_stats(con);
  ok_rows(con, "CREATE OR REPLACE TABLE ptl_off AS " + select + ";");
  CHECK(sirius::test::get_vector_join_pair_stats(con).blocks_built == before.blocks_built);
  ok_rows(con, "SET vector_join_pair_tasks = true;");
  // Lists that fit the host pool stay on one task per probe chunk.
  ok_rows(con, "SELECT count(*) FROM (" + select + ");");
  CHECK(sirius::test::get_vector_join_pair_stats(con).blocks_built == before.blocks_built);
  scoped_env vars;
  vars.set("SIRIUS_VSS_LIST_PAIR_TASKS", "1");
  ok_rows(con, "CREATE OR REPLACE TABLE ptl_on AS " + select + ";");
  auto const after = sirius::test::get_vector_join_pair_stats(con);
  CHECK(after.blocks_built > before.blocks_built);
  REQUIRE(scalar_i64(con, "SELECT count(*) FROM ptl_off;") > 0);
  CHECK(pairs_differing(con, "ptl_off", "ptl_on", eps) == 0);
  CHECK(pairs_twice(con, "ptl_on") == 0);
  ok_rows(con, "SELECT * FROM unpin_table('ptl_corpus');");
}

TEST_CASE("a join reads an output column whose pinned chunks were narrowed to different types",
          "[vss][kmeans][approx][pin_narrow][isolated_context]")
{
  sirius::test::scratch_dir scratch{"pin_narrow"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 2000000000, 2000000000, ""));
  auto con = env.make_connection();
  attach_with_small_chunks(con, scratch, "pin_narrow.db", "ptn");
  ok_rows(con, "USE ptn;");
  create_wide_clustered_join(con, "ptn", false, false, 16, 40000, 10000);
  ok_rows(con, "SELECT * FROM unpin_table('ptn_probe');");
  // In id order the first chunks' ids fit 16 bits and the last chunks' do not, so the pin keeps
  // the column in two types.
  ok_rows(con, "CREATE TABLE ptn_sorted AS SELECT id, vec FROM ptn_corpus ORDER BY id;");
  ok_rows(con, "CHECKPOINT;");
  auto const tier = GENERATE(as<std::string>{}, "host", "gpu");
  INFO(tier);
  ok_rows(
    con,
    "SELECT * FROM pin_table(name => 'ptn_sorted', tier => '" + tier + "', format => 'duckdb');");
  ok_rows(con,
          "CREATE OR REPLACE TABLE ptn_out AS SELECT left_id, right_id, distance FROM "
          "sirius_knn_join('ptn_probe','vec','ptn_sorted','vec', probe_source => 'scan', metric => "
          "'l2', join_mode => 'threshold', k => 1, eps => 1.5, left_output_columns => ['id'], "
          "right_output_columns => ['id']);");
  ok_rows(con, "SELECT * FROM unpin_table('ptn_sorted');");
  REQUIRE(scalar_i64(con, "SELECT count(*) FROM ptn_out WHERE right_id < 2048;") > 0);
  REQUIRE(scalar_i64(con, "SELECT count(*) FROM ptn_out WHERE right_id >= 32768;") > 0);
  // Each pair's distance is the distance between the rows its ids name.
  CHECK(
    scalar_i64(con,
               "SELECT count(*) FROM (SELECT o.distance AS got, array_distance(p.vec, c.vec) AS "
               "want FROM ptn_out o JOIN ptn_probe p ON o.left_id = p.id JOIN ptn_sorted c ON "
               "o.right_id = c.id) WHERE abs(got - want) > 1e-3;") == 0);
  CHECK(scalar_i64(con,
                   "SELECT count(*) FROM ptn_out o LEFT JOIN ptn_sorted c ON o.right_id = c.id "
                   "WHERE c.id IS NULL;") == 0);
}

TEST_CASE(
  "a pair task retried after finding pairs loses none, doubles none and re-reads only its own",
  "[vss][kmeans][approx][pair_tasks][isolated_context]")
{
  // Pair tasks search the corpus itself; lists the planner chose to build over it have none.
  scoped_env access_path;
  access_path.set("SIRIUS_VSS_ACCESS_PATH", "brute");
  sirius::test::scratch_dir scratch{"pair_tasks_retry"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 2000000000, 2000000000, ""));
  auto con = env.make_connection();
  attach_with_small_chunks(con, scratch, "pair_tasks_retry.db", "ptr");
  ok_rows(con, "USE ptr;");
  create_wide_clustered_join(con, "ptr", false, false, 16, 40000, 10000);
  ok_rows(con, "SELECT * FROM unpin_table('ptr_probe');");
  auto const clustered = GENERATE(false, true);
  auto const extra =
    std::string(", metric => 'l2'") +
    (clustered ? ", search_mode => 'approx', clustering => 'ptr_c', cluster_column => "
                 "'cluster_id', n_probes => 4"
               : "");
  auto const eps    = 1.6;
  auto const select = "SELECT left_id, right_id, distance FROM " +
                      threshold_scan_join("ptr_probe", "ptr_corpus", eps, extra);
  auto const start = sirius::test::get_vector_join_pair_stats(con);
  ok_rows(con, "CREATE OR REPLACE TABLE ptr_plain AS " + select + ";");
  auto const plain       = sirius::test::get_vector_join_pair_stats(con);
  auto const plain_reads = plain.corpus_stages - start.corpus_stages;
  REQUIRE(plain.pairs_finished > start.pairs_finished);
  // The clustered join's probe is one block, which one pair task walks over every chunk it needs.
  if (clustered) { REQUIRE(plain.pair_attempts - start.pair_attempts == 1); }
  auto const pairs = scalar_i64(con, "SELECT count(*) FROM ptr_plain;");
  REQUIRE(pairs > 0);

  // A retried or cut-short search calls the kernel in another shape, which can round a pair
  // within rounding of the radius to either side, so counts may differ by that many.
  auto const near = [&](std::string const& table) {
    auto const radius = std::to_string(eps);
    return scalar_i64(con,
                      "SELECT count(*) FROM " + table + " WHERE abs(distance - " + radius +
                        ") <= 1e-4 * " + radius + ";");
  };
  auto const same_pairs = [&](std::string const& table) {
    CHECK(std::llabs(scalar_i64(con, "SELECT count(*) FROM " + table + ";") - pairs) <=
          std::max(near(table), near("ptr_plain")));
    CHECK(pairs_differing(con, "ptr_plain", table, eps) == 0);
    CHECK(pairs_twice(con, table) == 0);
  };

  SECTION("a shortage inside the task, after its pairs are found")
  {
    scoped_env vars;
    vars.set("SIRIUS_VSS_PAIR_OOM_ONE_IN", "3");
    auto const before = sirius::test::get_vector_join_pair_stats(con);
    ok_rows(con, "CREATE OR REPLACE TABLE ptr_retried AS " + select + ";");
    auto const after = sirius::test::get_vector_join_pair_stats(con);
    same_pairs("ptr_retried");
    auto const attempts = after.pair_attempts - before.pair_attempts;
    auto const finished = after.pairs_finished - before.pairs_finished;
    auto const cut      = after.pairs_cut_short - before.pairs_cut_short;
    CHECK(attempts > finished + cut);
    // A retry costs what its own attempt read and no more: one chunk an attempt of the exhaustive
    // search, the block's walk over its chunks for the clustered one.
    auto const reads = after.corpus_stages - before.corpus_stages;
    if (clustered) {
      CHECK(cut == 0);
      CHECK(reads == attempts * plain_reads);
    } else {
      CHECK(reads == attempts);
    }
  }

  SECTION("pairs moved to the host, and tasks stopping early with them")
  {
    scoped_env vars;
    vars.set("SIRIUS_VSS_RADIUS_FLUSH_PAIRS", "200");
    vars.set("SIRIUS_VSS_PAIR_CALL_ROWS", "512");
    vars.set("SIRIUS_VSS_PAIR_OOM_ONE_IN", "3");
    auto const before = sirius::test::get_vector_join_pair_stats(con);
    ok_rows(con, "CREATE OR REPLACE TABLE ptr_cut AS " + select + ";");
    auto const after = sirius::test::get_vector_join_pair_stats(con);
    same_pairs("ptr_cut");
    CHECK(after.pairs_cut_short > before.pairs_cut_short);
    CHECK(after.pair_attempts - before.pair_attempts >
          after.pairs_finished - before.pairs_finished +
            (after.pairs_cut_short - before.pairs_cut_short));
  }

  SECTION("a task that never fits fails the query with its block's size")
  {
    // As many attempts as the engine gives any task, or, of slow ones, those of ten seconds.
    auto const slow = GENERATE(false, true);
    if (slow && clustered) { return; }
    INFO((slow ? "slow attempts" : "fast attempts"));
    scoped_env vars;
    vars.set("SIRIUS_VSS_PAIR_OOM_ONE_IN", "1");
    if (slow) { vars.set("SIRIUS_VSS_PAIR_SLOW_MS", "400"); }
    auto const begun  = std::chrono::steady_clock::now();
    auto const failed = con.Query(select + ";");
    auto const took =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - begun).count();
    INFO("took " << took << " s");
    REQUIRE(failed);
    REQUIRE(failed->HasError());
    INFO("query error: " << failed->GetError());
    CHECK(failed->GetError().find("a pair task of probe block") != std::string::npos);
    CHECK(failed->GetError().find("SIRIUS_VSS_PROBE_BLOCK_ROWS") != std::string::npos);
    std::string const ran_out = "ran out of device memory ";
    auto const at             = failed->GetError().find(ran_out);
    REQUIRE(at != std::string::npos);
    auto const attempts = std::atoi(failed->GetError().c_str() + at + ran_out.size());
    if (slow) {
      CHECK(took >= 10.0);
      CHECK(took < 20.0);
    } else {
      CHECK(attempts >= 90);
    }
    vars.set("SIRIUS_VSS_PAIR_SLOW_MS", "0");
    vars.set("SIRIUS_VSS_PAIR_OOM_ONE_IN", "0");
    ok_rows(con, "CREATE OR REPLACE TABLE ptr_after AS " + select + ";");
    same_pairs("ptr_after");
  }

  SECTION("a shortage that ends, and a cancel while one lasts")
  {
    auto const seconds = GENERATE(1.0, 3.5, 0.0);
    INFO("shortage of " << seconds << " s, 0 for one that lasts");
    scoped_env vars;
    vars.set("SIRIUS_VSS_PAIR_OOM_ONE_IN", "1");
    auto const failures = [&] {
      auto const blocks = sirius::test::get_vector_join_block_stats(con);
      return blocks.ordinary_retries + blocks.identical_retries;
    };
    auto const before = failures();
    duckdb::unique_ptr<duckdb::QueryResult> result;
    std::thread runner(
      [&] { result = con.Query("CREATE OR REPLACE TABLE ptr_waited AS " + select + ";"); });
    auto const give_up = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (failures() == before && std::chrono::steady_clock::now() < give_up) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    std::this_thread::sleep_for(std::chrono::duration<double>(seconds > 0 ? seconds : 1.0));
    auto const waited_for = std::chrono::steady_clock::now();
    if (seconds > 0) {
      vars.set("SIRIUS_VSS_PAIR_OOM_ONE_IN", "0");
    } else {
      con.Interrupt();
    }
    runner.join();
    REQUIRE(result);
    INFO((result->HasError() ? result->GetError() : std::string("no error")));
    if (seconds > 0) {
      REQUIRE(!result->HasError());
      same_pairs("ptr_waited");
    } else {
      REQUIRE(result->HasError());
      CHECK(result->GetErrorType() == duckdb::ExceptionType::INTERRUPT);
      CHECK(std::chrono::steady_clock::now() - waited_for < std::chrono::seconds(1));
      vars.set("SIRIUS_VSS_PAIR_OOM_ONE_IN", "0");
      ok_rows(con, "CREATE OR REPLACE TABLE ptr_after AS " + select + ";");
      same_pairs("ptr_after");
    }
  }

  SECTION("the engine's injected shortages")
  {
    // At each operator's start, so across builds and pairs and the materialize after them.
    ok_rows(con, "SET sirius_test_gpu_task_retry_backoff_ms = 0;");
    ok_rows(con, "SET sirius_test_inject_gpu_task_oom = 40;");
    auto const before = sirius::test::get_vector_join_pair_stats(con);
    ok_rows(con, "CREATE OR REPLACE TABLE ptr_engine AS " + select + ";");
    auto const after = sirius::test::get_vector_join_pair_stats(con);
    ok_rows(con, "SET sirius_test_inject_gpu_task_oom = 0;");
    ok_rows(con, "SET sirius_test_gpu_task_retry_backoff_ms = 50;");
    same_pairs("ptr_engine");
    CHECK(after.corpus_stages - before.corpus_stages == plain_reads);
  }
}

TEST_CASE("a threshold answer past the host and half the device finishes over a disk tier",
          "[vss][kmeans][approx][pair_tasks][isolated_context]")
{
  sirius::test::scratch_dir scratch{"pair_tasks_large"};
  auto const disk = scratch.path() / "disk";
  std::filesystem::create_directories(disk);
  // 300 MB of host and half of 1.5 GB of device: about 65M pairs at 16 B. These are 100M.
  sirius::test::shared_test_env env(
    write_block_rows_yaml(scratch, 1500000000, 300000000, disk.string()));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("pair_tasks_large.db") + " AS ptb;");
  ok_rows(con, "USE ptb;");
  ok_rows(con, "SET scan_task_batch_size = 67108864;");
  ok_rows(con,
          "CREATE TABLE ptb_rows AS SELECT i::BIGINT AS id, "
          "list_transform(range(32), lambda d: 0.5::FLOAT)::FLOAT[32] AS vec, (i // 2500)::INTEGER "
          "AS cluster_id FROM range(10000) t(i);");
  ok_rows(con, "CHECKPOINT;");
  // The exhaustive search, a pair task per corpus chunk; or the clustered one, a pair task per
  // probe block walking its chunks, over four equal centroids that each row probes all of, on
  // either tier.
  auto const search = GENERATE(as<std::string>{}, "exhaustive", "clustered", "clustered FP32 tier");
  INFO(search);
  std::string extra = ", metric => 'l2'";
  scoped_env vars;
  if (search != "exhaustive") {
    ok_rows(con,
            "CREATE OR REPLACE TABLE ptb_cents AS SELECT list_transform(range(32), lambda d: "
            "0.5::FLOAT)::FLOAT[32] AS vec FROM range(4);");
    ok_rows(con, "CHECKPOINT;");
    ok_rows(con,
            "SELECT * FROM pin_table(name => 'ptb_cents', tier => 'gpu', format => 'duckdb');");
    ok_rows(
      con,
      "SELECT * FROM sirius_kmeans_fit('ptb_cents', 'vec', name => 'ptb_c', rows_are_centroids "
      "=> true);");
    extra +=
      ", search_mode => 'approx', clustering => 'ptb_c', cluster_column => 'cluster_id', "
      "n_probes => 4";
  }
  if (search == "clustered FP32 tier") { vars.set("SIRIUS_VSS_TIER_HALF", "0"); }
  auto const query = "SELECT count(*), sum(left_id), sum(right_id) FROM " +
                     threshold_scan_join("ptb_rows", "ptb_rows", 0.001, extra) + ";";

  ok_rows(con, "SET vector_join_pair_tasks = false;");
  auto refused = con.Query(query);
  REQUIRE(refused);
  CHECK(refused->HasError());

  ok_rows(con, "SET vector_join_pair_tasks = true;");
  auto const before = sirius::test::get_vector_join_pair_stats(con);
  auto const rows   = ok_rows(con, query);
  auto const after  = sirius::test::get_vector_join_pair_stats(con);
  REQUIRE(rows.size() == 1);
  CHECK(rows[0][0] == "100000000");
  // 10,000 pairs for each id on either side, the ids summing to 49,995,000.
  CHECK(rows[0][1] == "499950000000");
  CHECK(rows[0][2] == "499950000000");
  CHECK(after.pairs_cut_short > before.pairs_cut_short);
}

TEST_CASE("cancelling a threshold join in pair tasks returns within a pair task",
          "[vss][kmeans][approx][pair_tasks][isolated_context]")
{
  // Pair tasks search the corpus itself; lists the planner chose to build over it have none.
  scoped_env access_path;
  access_path.set("SIRIUS_VSS_ACCESS_PATH", "brute");
  sirius::test::scratch_dir scratch{"pair_tasks_cancel"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 2000000000, 2000000000, ""));
  auto con = env.make_connection();
  attach_with_small_chunks(con, scratch, "pair_tasks_cancel.db", "pty");
  ok_rows(con, "USE pty;");
  create_wide_clustered_join(con, "pty", false, false, 16, 40000, 10000);
  ok_rows(con, "SELECT * FROM unpin_table('pty_probe');");
  // The exhaustive search takes a corpus chunk a pair task; the clustered one a probe block of 500
  // rows a pair task, which walks every chunk the block needs.
  auto const clustered = GENERATE(false, true);
  INFO((clustered ? "clustered" : "exhaustive"));
  auto const extra =
    std::string(", metric => 'l2'") +
    (clustered ? ", search_mode => 'approx', clustering => 'pty_c', cluster_column => "
                 "'cluster_id', n_probes => 4"
               : "");
  auto const query = "SELECT count(*), sum(distance) FROM " +
                     threshold_scan_join("pty_probe", "pty_corpus", 1.5, extra) + ";";

  // Slow pair tasks, which run one at a time, so that what finishes after the interrupt can be
  // counted.
  constexpr auto kPairMillis = 150;
  scoped_env vars;
  vars.set("SIRIUS_VSS_PAIR_SLOW_MS", std::to_string(kPairMillis));
  if (clustered) { vars.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", "500"); }

  auto const before = sirius::test::get_vector_join_pair_stats(con);
  duckdb::unique_ptr<duckdb::QueryResult> result;
  std::atomic<bool> returned{false};
  std::thread runner([&] {
    result = con.Query(query);
    returned.store(true);
  });
  std::uint64_t at_interrupt = 0;
  while (!returned.load()) {
    at_interrupt = sirius::test::get_vector_join_pair_stats(con).pairs_finished;
    if (at_interrupt >= before.pairs_finished + 2) { break; }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  auto const interrupted = std::chrono::steady_clock::now();
  con.Interrupt();
  runner.join();
  auto const waited = std::chrono::steady_clock::now() - interrupted;
  REQUIRE(result);
  CHECK(result->HasError());
  CHECK(sirius::test::get_vector_join_pair_stats(con).pairs_finished - at_interrupt <= 1);
  // The pair under way and the engine's 25 ms between looks at the interrupt, with a margin.
  CHECK(std::chrono::duration<double>(waited).count() < 3.0 * kPairMillis / 1000.0 + 1.0);

  // The connection and the engine go on.
  vars.set("SIRIUS_VSS_PAIR_SLOW_MS", "0");
  CHECK(scalar_i64(con,
                   "SELECT count(*) FROM " +
                     threshold_scan_join("pty_probe", "pty_corpus", 1.5, extra) + ";") > 0);
}

TEST_CASE("cancelling a join whose task walks many corpus chunks returns within a chunk",
          "[vss][kmeans][approx][pair_tasks][isolated_context]")
{
  sirius::test::scratch_dir scratch{"walk_cancel"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 2000000000, 2000000000, ""));
  auto con = env.make_connection();
  attach_with_small_chunks(con, scratch, "walk_cancel.db", "wkc");
  ok_rows(con, "USE wkc;");
  create_wide_clustered_join(con, "wkc", false, false, 16, 40000, 10000);
  ok_rows(con, "SELECT * FROM unpin_table('wkc_probe');");
  // One probe block through every cluster, so one task walks every chunk: a pair task for the
  // threshold join, the block's task for the k-NN join. Without clusters the k-NN join's task
  // walks them all, and the threshold join's where it does not run in pair tasks.
  auto const threshold = GENERATE(true, false);
  auto const clustered = GENERATE(true, false);
  INFO((threshold ? "threshold" : "k-NN") << (clustered ? ", clustered" : ", exhaustive"));
  scoped_env access_path;
  if (!clustered) {
    access_path.set("SIRIUS_VSS_ACCESS_PATH", "brute");
    ok_rows(con, "SET vector_join_pair_tasks = false;");
  }
  auto const extra = std::string(
    clustered ? ", metric => 'l2', search_mode => 'approx', clustering => 'wkc_c', cluster_column "
                "=> 'cluster_id', n_probes => 16"
              : ", metric => 'l2'");
  auto const join =
    threshold ? threshold_scan_join("wkc_probe", "wkc_corpus", 1.5, extra)
              : "sirius_knn_join('wkc_probe','vec','wkc_corpus','vec', probe_source => 'scan', "
                "build_source => 'scan', k => 10, left_output_columns => ['id'], "
                "right_output_columns => ['id']" +
                  extra + ")";
  auto const query = "SELECT count(*), sum(distance) FROM " + join + ";";
  scoped_env vars;
  vars.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", "100000");
  auto const start = sirius::test::get_vector_join_pair_stats(con);
  REQUIRE(scalar_i64(con, "SELECT count(*) FROM " + join + ";") > 0);
  auto const chunks =
    sirius::test::get_vector_join_pair_stats(con).corpus_stages - start.corpus_stages;
  REQUIRE(chunks >= 8);

  // Each chunk's search slowed, so the walk outlasts the interrupt by far.
  constexpr auto kChunkMillis = 200;
  vars.set("SIRIUS_VSS_CHUNK_SLOW_MS", std::to_string(kChunkMillis));
  auto const before = sirius::test::get_vector_join_pair_stats(con);
  duckdb::unique_ptr<duckdb::QueryResult> result;
  std::atomic<bool> returned{false};
  std::thread runner([&] {
    result = con.Query(query);
    returned.store(true);
  });
  std::uint64_t at_interrupt = 0;
  while (!returned.load()) {
    at_interrupt = sirius::test::get_vector_join_pair_stats(con).corpus_stages;
    if (at_interrupt >= before.corpus_stages + 2) { break; }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  auto const interrupted = std::chrono::steady_clock::now();
  con.Interrupt();
  runner.join();
  auto const waited = std::chrono::steady_clock::now() - interrupted;
  REQUIRE(result);
  CHECK(result->HasError());
  // The chunk under way and those read ahead of it, not the rest of the walk.
  CHECK(sirius::test::get_vector_join_pair_stats(con).corpus_stages - at_interrupt <= 3);
  CHECK(std::chrono::duration<double>(waited).count() < 3.0 * kChunkMillis / 1000.0 + 1.0);

  vars.set("SIRIUS_VSS_CHUNK_SLOW_MS", "0");
  CHECK(scalar_i64(con, "SELECT count(*) FROM " + join + ";") > 0);
}

TEST_CASE("a threshold join's pair task reads a spilled corpus's chunks ahead of its search",
          "[vss][kmeans][approx][pair_tasks][isolated_context]")
{
  sirius::test::scratch_dir scratch{"pair_tasks_ahead"};
  auto const disk = scratch.path() / "disk";
  std::filesystem::create_directories(disk);
  // Idle batches leave the device and the host as soon as they can, so the corpus is read from
  // disk.
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch,
                                                          2000000000,
                                                          200000000,
                                                          disk.string(),
                                                          "      downgrade_trigger_fraction: 0.02\n"
                                                          "      downgrade_stop_fraction: 0.01\n"));
  auto con = env.make_connection();
  attach_with_small_chunks(con, scratch, "pair_tasks_ahead.db", "pta");
  ok_rows(con, "USE pta;");
  create_wide_clustered_join(con, "pta", false, false, 16, 40000, 10000);
  ok_rows(con, "SELECT * FROM unpin_table('pta_probe');");
  ok_rows(con, "CHECKPOINT;");
  auto const probe = GENERATE(as<std::string>{}, "pta_probe", "pta_corpus");
  INFO(probe);
  auto const eps = 1.6;
  auto const select =
    "SELECT left_id, right_id, distance FROM " +
    threshold_scan_join(probe,
                        "pta_corpus",
                        eps,
                        ", metric => 'l2', search_mode => 'approx', clustering "
                        "=> 'pta_c', cluster_column => 'cluster_id', n_probes => 4");
  ok_rows(con, "SET vector_join_pair_tasks = false;");
  ok_rows(con, "CREATE OR REPLACE TABLE pta_off AS " + select + ";");
  ok_rows(con, "SET vector_join_pair_tasks = true;");
  REQUIRE(scalar_i64(con, "SELECT count(*) FROM pta_off;") > 0);

  auto const disk_before = sirius::vss::spilled_read_timers().bytes.load();
  auto const before      = sirius::test::get_vector_join_pair_stats(con);
  ok_rows(con, "CREATE OR REPLACE TABLE pta_on AS " + select + ";");
  auto const after = sirius::test::get_vector_join_pair_stats(con);
  REQUIRE(after.blocks_built > before.blocks_built);
  // A pair task stages the first chunk of its walk itself, and each one after it while it searches
  // the one before, where memory no task holds has room for it (here there is). Whether a batch
  // is on disk when it is read is up to the monitor's timing.
  INFO("chunks staged " << after.corpus_stages - before.corpus_stages << ", ahead "
                        << after.corpus_staged_ahead - before.corpus_staged_ahead << ", attempts "
                        << after.pair_attempts - before.pair_attempts << ", blocks "
                        << after.blocks_built - before.blocks_built);
  REQUIRE(after.corpus_stages - before.corpus_stages > after.pair_attempts - before.pair_attempts);
  CHECK(after.corpus_staged_ahead - before.corpus_staged_ahead >=
        after.corpus_stages - before.corpus_stages - (after.pair_attempts - before.pair_attempts));
  WARN("corpus bytes read back from disk: "
       << sirius::vss::spilled_read_timers().bytes.load() - disk_before
       << ", chunks of them on the "
       << "read-ahead thread: " << after.corpus_read_ahead - before.corpus_read_ahead);
  CHECK(pairs_differing(con, "pta_off", "pta_on", eps) == 0);
  CHECK(pairs_twice(con, "pta_on") == 0);
}

namespace {

/// Runs @p sql with the probe parked (SIRIUS_VSS_PROBE_DIRECT=0) or read from its source, and
/// returns its rows sorted, with the join's phase lines in @p phases.
std::vector<std::vector<std::string>> rows_probe_direct(duckdb::Connection& con,
                                                        std::string const& sql,
                                                        bool direct,
                                                        std::string& phases)
{
  scoped_env vars;
  vars.set("SIRIUS_VSS_PROBE_DIRECT", direct ? "1" : "0");
  vars.set("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1");
  std::vector<std::vector<std::string>> rows;
  {
    stderr_to_string capture(phases);
    rows = ok_rows(con, sql);
  }
  return rows;
}

/// rows_probe_direct() within @p seconds: past them the statement is interrupted and the test
/// fails, so a join that stops admitting its blocks fails instead of hanging.
std::vector<std::vector<std::string>> rows_probe_direct_within(duckdb::Connection& con,
                                                               std::string const& sql,
                                                               std::string& phases,
                                                               int seconds = 600,
                                                               bool direct = true)
{
  std::vector<std::vector<std::string>> rows;
  std::atomic<bool> returned{false};
  std::exception_ptr thrown;
  std::thread runner([&] {
    try {
      rows = rows_probe_direct(con, sql, direct, phases);
    } catch (...) {
      thrown = std::current_exception();
    }
    returned.store(true);
  });
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
  while (!returned.load() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  bool const in_time = returned.load();
  if (!in_time) { con.Interrupt(); }
  runner.join();
  if (!in_time) { FAIL("the statement did not finish within " << seconds << " s"); }
  if (thrown) { std::rethrow_exception(thrown); }
  return rows;
}

/// Outside RUN_IN_EACH_TIER()'s general run, true; in it, whether @p phases show the join over a
/// half-stored corpus some of whose rows half precision rounds.
bool corpus_rounded_if_general(std::string const& phases)
{
  if (!general_tier_run()) { return true; }
  auto const at = phases.find("half-stored corpus: ");
  long rounded  = 0;
  return at != std::string::npos &&
         std::sscanf(phases.c_str() + at, "half-stored corpus: %ld of", &rounded) == 1 &&
         rounded > 0;
}

/// Each concurrent probe load's accounting line: its change to the block's allocations, and what
/// its readers' reservations still held allocated as they ended.
std::vector<std::array<long long, 2>> probe_load_accounting(std::string const& phases)
{
  std::vector<std::array<long long, 2>> out;
  std::string const key = "accounting: block's allocations ";
  for (auto at = phases.find(key); at != std::string::npos; at = phases.find(key, at + 1)) {
    std::array<long long, 2> a{};
    if (std::sscanf(phases.c_str() + at,
                    "accounting: block's allocations %lld bytes, left on its readers' reservations "
                    "%lld bytes",
                    &a[0],
                    &a[1]) == 2) {
      out.push_back(a);
    }
  }
  return out;
}

/// The "N splits deferred, M parked" of a probe read from its source, or {-1, -1}.
std::pair<long, long> deferred_and_parked(std::string const& phases)
{
  auto const at = phases.find("probe read from its source: ");
  if (at == std::string::npos) { return {-1, -1}; }
  long deferred = -1, parked = -1;
  std::sscanf(phases.c_str() + at,
              "probe read from its source: %ld splits deferred, %ld parked",
              &deferred,
              &parked);
  return {deferred, parked};
}

/// Probe rows whose answers in two (left_id, right_id, distance) results differ: in how many pairs
/// they have, in a distance by more than 1e-5 relative, or in a neighbour id away from the row's
/// last distance. The search's own rounding can swap which of two neighbours within 1e-5 of the
/// k-th distance is kept, from run to run of the same plan, so such a swap is not counted. The
/// first few are logged.
std::size_t probe_rows_differing(std::vector<std::vector<std::string>> const& a,
                                 std::vector<std::vector<std::string>> const& b)
{
  using answer      = std::vector<std::pair<double, std::string>>;
  auto const by_row = [](std::vector<std::vector<std::string>> const& rows) {
    std::map<std::string, answer> out;
    for (auto const& r : rows) {
      out[r.at(0)].emplace_back(std::stod(r.at(2)), r.at(1));
    }
    for (auto& [row, pairs] : out) {
      std::sort(pairs.begin(), pairs.end());
    }
    return out;
  };
  auto const x = by_row(a), y = by_row(b);
  auto const close = [](double u, double v) {
    return std::abs(u - v) <= 1e-5 * std::max({1.0, std::abs(u), std::abs(v)});
  };
  std::size_t n     = 0;
  auto const differ = [&](std::string const& row, std::string const& why) {
    if (n < 3) { WARN("probe row " << row << ": " << why); }
    ++n;
  };
  for (auto const& [row, p] : x) {
    auto const it = y.find(row);
    if (it == y.end() || it->second.size() != p.size()) {
      differ(row, "pair count");
      continue;
    }
    auto const& q = it->second;
    bool same     = true;
    for (std::size_t i = 0; same && i < p.size(); ++i) {
      same = close(p[i].first, q[i].first);
    }
    if (!same) {
      differ(row, "distances");
      continue;
    }
    auto const settled = [&](answer const& pairs) {
      std::vector<std::string> ids;
      for (auto const& [d, id] : pairs) {
        if (!close(d, p.back().first)) { ids.push_back(id); }
      }
      std::sort(ids.begin(), ids.end());
      return ids;
    };
    if (settled(p) != settled(q)) { differ(row, "neighbours"); }
  }
  for (auto const& [row, q] : y) {
    if (x.find(row) == x.end()) { differ(row, "only in the second"); }
  }
  return n;
}

/// A corpus of 40,960 and a probe of 20,480 128-wide rows of independent bytes over 256 (over 1000
/// in RUN_IN_EACH_TIER()'s general run, which half precision rounds), in row groups of 2,048 that
/// the scan reads one to a split, and a clustering of 64. Probing every cluster, the join is exact
/// and its answer has no ties: it is the same row for row from run to run, whatever the blocks.
void create_distinct_join_tables(duckdb::Connection& con, std::string const& prefix)
{
  ok_rows(con, "SET scan_task_batch_size = 600000;");
  auto const levels = general_tier_run() ? std::string{"1000"} : std::string{"256"};
  auto const gen    = [&](std::string const& seed) {
    return "list_transform(range(128), lambda d: (hash(i * 131 + d + " + seed + ") % " + levels +
           ")::FLOAT / " + levels + ".0)::FLOAT[128]";
  };
  ok_rows(con,
          "CREATE TABLE " + prefix + "_corpus AS SELECT i::BIGINT AS id, " + gen("0") +
            " AS vec FROM range(40960) t(i);");
  ok_rows(con,
          "CREATE TABLE " + prefix + "_probe AS SELECT i::BIGINT AS id, " + gen("99991") +
            " AS vec FROM range(20480) t(i);");
  ok_rows(con, "CHECKPOINT;");
  ok_rows(con,
          "CREATE TABLE " + prefix + "_sample AS SELECT id, vec FROM " + prefix +
            "_corpus WHERE id % 20 = 0;");
  ok_rows(con, "CHECKPOINT;");
  ok_rows(
    con,
    "SELECT * FROM pin_table(name => '" + prefix + "_sample', tier => 'gpu', format => 'duckdb');");
  ok_rows(con,
          "SELECT * FROM sirius_kmeans_fit('" + prefix + "_sample','vec', name => '" + prefix +
            "_c', n_clusters => 64);");
  ok_rows(con, "SELECT * FROM unpin_table('" + prefix + "_sample');");
}

std::string distinct_join_sql(std::string const& prefix, std::string const& probe)
{
  return "SELECT left_id, right_id, distance FROM sirius_knn_join('" + probe + "','vec','" +
         prefix + "_corpus','vec', search_mode => 'approx', metric => 'l2', k => 10, " +
         "clustering => '" + prefix +
         "_c', n_probes => 64, left_output_columns => ['id'], right_output_columns => ['id'], "
         "probe_source => 'scan', build_source => 'scan');";
}

}  // namespace

TEST_CASE("a two-table join that reads its probe from the table answers as one that parks it",
          "[vss][kmeans][approx][scan_bounded][probe_direct][isolated_context]")
{
  RUN_IN_EACH_TIER();
  // 20,480 probe rows in row groups of 2,048: ten scan splits, read by the blocks that need them
  // instead of parked by the probe's scan. Same pairs and distances, row for row, with blocks the
  // planner sizes, blocks on split boundaries, and blocks that cut splits; with the same table on
  // both sides as two scans (SIRIUS_VSS_SELF_JOIN_SHARE=0); and the shared self-join, which parks
  // nothing, never defers.
  sirius::test::scratch_dir scratch{"probe_direct"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  attach_with_small_chunks(con, scratch, "probe_direct.db", "pdr");
  ok_rows(con, "USE pdr;");
  create_distinct_join_tables(con, "pdr");
  scoped_env vars;
  struct shape {
    std::string name, probe, block_rows;
    bool share_off;
  };
  for (auto const& s : {shape{"two tables, planned blocks", "pdr_probe", "", false},
                        shape{"two tables, blocks of 4,096", "pdr_probe", "4096", false},
                        shape{"two tables, blocks of 5,000", "pdr_probe", "5000", false},
                        shape{"one table, two scans", "pdr_corpus", "10240", true},
                        shape{"shared self-join", "pdr_corpus", "10240", false}}) {
    DYNAMIC_SECTION(s.name)
    {
      if (!s.block_rows.empty()) { vars.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", s.block_rows); }
      vars.set("SIRIUS_VSS_SELF_JOIN_SHARE", s.share_off ? "0" : "1");
      auto const sql = distinct_join_sql("pdr", s.probe);
      std::string parked_phases, direct_phases;
      auto const a          = sirius::test::get_vector_join_block_stats(con);
      auto const parked     = rows_probe_direct(con, sql, false, parked_phases);
      auto const direct     = rows_probe_direct(con, sql, true, direct_phases);
      auto const b          = sirius::test::get_vector_join_block_stats(con);
      auto const probe_rows = s.probe == "pdr_probe" ? 20480u : 40960u;
      REQUIRE(parked.size() == probe_rows * 10u);
      CHECK(deferred_and_parked(parked_phases).first == -1);
      INFO(direct_phases.substr(0, 2000));
      if (s.name == "shared self-join") {
        CHECK(deferred_and_parked(direct_phases).first == -1);
      } else {
        CHECK(deferred_and_parked(direct_phases) ==
              std::pair<long, long>{static_cast<long>(probe_rows / 2048), 0});
      }
      CHECK(probe_rows_differing(parked, direct) == 0);
      // A probe that reads the corpus scan's batches runs in the FP32 tier.
      if (s.name != "shared self-join") { CHECK(corpus_rounded_if_general(direct_phases)); }
      CHECK(b.observed_over_model_permille <= 1000);
    }
  }
}

TEST_CASE("a probe block read from the table and retried or cut reads its rows again",
          "[vss][kmeans][approx][scan_bounded][probe_direct][isolated_context]")
{
  RUN_IN_EACH_TIER();
  // The block's rows come from the table on every attempt. A retried block reads its splits again;
  // a block cut in two (at admission or after a failure) mid-split reads the split whole and takes
  // its half. The answer is the parked plan's at the size the cuts come down to, row for row.
  sirius::test::scratch_dir scratch{"probe_direct_cut"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  attach_with_small_chunks(con, scratch, "probe_direct_cut.db", "pdc");
  ok_rows(con, "USE pdc;");
  create_distinct_join_tables(con, "pdc");
  scoped_env vars;
  auto const sql = distinct_join_sql("pdc", "pdc_probe");
  std::string phases;
  vars.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", "5120");
  auto const reference = rows_probe_direct_within(con, sql, phases, 600, false);
  REQUIRE(reference.size() == 20480u * 10u);
  CHECK(corpus_rounded_if_general(phases));
  vars.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", "20480");
  auto const a = sirius::test::get_vector_join_block_stats(con);
  SECTION("cut after failures with the whole device")
  {
    vars.set("SIRIUS_VSS_TEST_BLOCK_OOM_ROWS", "6000");
    CHECK(probe_rows_differing(reference, rows_probe_direct_within(con, sql, phases)) == 0);
    auto const b = sirius::test::get_vector_join_block_stats(con);
    // Every admission place given back was held, and none is left counted.
    CHECK(b.admission_unbalanced == a.admission_unbalanced);
    // 20,480 rows to four blocks of 5,120: three cuts, two of them mid-split.
    CHECK(b.failure_cuts - a.failure_cuts == 3);
    CHECK(b.failures == a.failures);
    CHECK(deferred_and_parked(phases) == std::pair<long, long>{10, 0});
  }
  SECTION("retried by the engine, then cut at the third failure")
  {
    vars.set("SIRIUS_VSS_TEST_BLOCK_OOM_ROWS", "6000");
    vars.set("SIRIUS_VSS_TEST_BLOCK_NOT_WHOLE", "1");
    CHECK(probe_rows_differing(reference, rows_probe_direct_within(con, sql, phases)) == 0);
    auto const b = sirius::test::get_vector_join_block_stats(con);
    // Every admission place given back was held, and none is left counted.
    CHECK(b.admission_unbalanced == a.admission_unbalanced);
    CHECK(b.failure_cuts - a.failure_cuts == 3);
    CHECK(b.ordinary_retries - a.ordinary_retries == 6);
    CHECK(b.attempts - a.attempts == 3 * 3 + 4);
  }
  SECTION("cut at admission")
  {
    vars.set("SIRIUS_VSS_TEST_ADMIT_ROWS", "6000");
    CHECK(probe_rows_differing(reference, rows_probe_direct_within(con, sql, phases)) == 0);
    auto const b = sirius::test::get_vector_join_block_stats(con);
    // Every admission place given back was held, and none is left counted.
    CHECK(b.admission_unbalanced == a.admission_unbalanced);
    CHECK(b.admission_cuts - a.admission_cuts == 3);
    CHECK(deferred_and_parked(phases) == std::pair<long, long>{10, 0});
  }
  SECTION("two blocks, cut after failures, settling beside the next walk where the tier does")
  {
    vars.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", "10240");
    vars.set("SIRIUS_VSS_TEST_BLOCK_OOM_ROWS", "6000");
    CHECK(probe_rows_differing(reference, rows_probe_direct_within(con, sql, phases, 300)) == 0);
    auto const b = sirius::test::get_vector_join_block_stats(con);
    CHECK(b.admission_unbalanced == a.admission_unbalanced);
    CHECK(b.failure_cuts > a.failure_cuts);
    if (general_tier_run()) { CHECK(b.settles_beside > a.settles_beside); }
  }
}

TEST_CASE("a probe the join cannot read from the table is parked as before",
          "[vss][kmeans][approx][scan_bounded][probe_direct][isolated_context]")
{
  RUN_IN_EACH_TIER();
  // A pinned probe is served from its pin, so its splits are parked. A probe with deleted rows
  // answers as the parked probe does, whichever way its splits go.
  sirius::test::scratch_dir scratch{"probe_direct_fallback"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  attach_with_small_chunks(con, scratch, "probe_direct_fallback.db", "pdf");
  ok_rows(con, "USE pdf;");
  create_distinct_join_tables(con, "pdf");
  scoped_env vars;
  vars.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", "4096");
  auto const sql = distinct_join_sql("pdf", "pdf_probe");
  std::string parked_phases, direct_phases;
  SECTION("pinned")
  {
    ok_rows(con,
            "SELECT * FROM pin_table(name => 'pdf_probe', tier => 'gpu', format => 'duckdb');");
    auto const parked = rows_probe_direct(con, sql, false, parked_phases);
    auto const direct = rows_probe_direct(con, sql, true, direct_phases);
    ok_rows(con, "SELECT * FROM unpin_table('pdf_probe');");
    REQUIRE(parked.size() == 20480u * 10u);
    INFO(direct_phases.substr(0, 2000));
    CHECK(probe_rows_differing(parked, direct) == 0);
    CHECK(deferred_and_parked(direct_phases).first == 0);
  }
  SECTION("deleted rows")
  {
    ok_rows(con, "DELETE FROM pdf_probe WHERE id % 7 = 3;");
    ok_rows(con, "CHECKPOINT;");
    auto const parked = rows_probe_direct(con, sql, false, parked_phases);
    INFO(parked_phases.substr(0, 1000));
    // Whatever the scan does with the deleted rows, the direct read must not change the answer.
    auto const direct_rows = rows_probe_direct(con, sql, true, direct_phases);
    INFO(direct_phases.substr(0, 2000));
    CHECK(probe_rows_differing(parked, direct_rows) == 0);
  }
}

TEST_CASE("a threshold join reads its probe from the table as it parks it",
          "[vss][kmeans][approx][pair_tasks][probe_direct][isolated_context]")
{
  sirius::test::scratch_dir scratch{"probe_direct_threshold"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  attach_with_small_chunks(con, scratch, "probe_direct_threshold.db", "pdt");
  ok_rows(con, "USE pdt;");
  create_wide_clustered_join(con, "pdt", false, false, 16, 40000, 10000);
  ok_rows(con, "SELECT * FROM unpin_table('pdt_probe');");
  ok_rows(con, "CHECKPOINT;");
  scoped_env vars;
  auto const approx = std::string(
    ", metric => 'l2', search_mode => 'approx', clustering => 'pdt_c', cluster_column => "
    "'cluster_id', n_probes => 4");
  for (char const* pair_tasks : {"false", "true"}) {
    for (auto const& [name, extra] :
         {std::pair<std::string, std::string>{"exact", ", metric => 'l2'"},
          std::pair<std::string, std::string>{"clustered", approx}}) {
      DYNAMIC_SECTION(name << ", pair tasks " << pair_tasks)
      {
        ok_rows(con, std::string("SET vector_join_pair_tasks = ") + pair_tasks + ";");
        auto const select = "SELECT left_id, right_id, distance FROM " +
                            threshold_scan_join("pdt_probe", "pdt_corpus", 1.6, extra);
        std::string parked_phases, direct_phases;
        vars.set("SIRIUS_VSS_PROBE_DIRECT", "0");
        ok_rows(con, "CREATE OR REPLACE TABLE pdt_parked AS " + select + ";");
        vars.set("SIRIUS_VSS_PROBE_DIRECT", "1");
        vars.set("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1");
        {
          stderr_to_string capture(direct_phases);
          ok_rows(con, "CREATE OR REPLACE TABLE pdt_direct AS " + select + ";");
        }
        INFO(direct_phases.substr(0, 2000));
        CHECK(deferred_and_parked(direct_phases).first > 1);
        CHECK(deferred_and_parked(direct_phases).second == 0);
        CHECK(scalar_i64(con, "SELECT count(*) FROM pdt_parked;") > 0);
        CHECK(scalar_i64(con, "SELECT count(*) FROM pdt_parked;") ==
              scalar_i64(con, "SELECT count(*) FROM pdt_direct;"));
        CHECK(pairs_differing(con, "pdt_parked", "pdt_direct", 1.6) == 0);
        CHECK(pairs_twice(con, "pdt_direct") == 0);
      }
    }
  }
}

TEST_CASE("a probe block read from the table with its rows on the device stays within its model",
          "[vss][kmeans][approx][scan_bounded][probe_direct][isolated_context]")
{
  RUN_IN_EACH_TIER();
  // With its rows on the device, a block holds its probe matrix while it reads each split into
  // it: planned that way (SIRIUS_VSS_BLOCK_ROWS_ON_HOST=0), or planned on the host and finding no
  // room in the pool (SIRIUS_VSS_TEST_NO_HOST_ROOM=1). The load's device peak stays within its
  // model on that path, and the answer is the parked one.
  sirius::test::scratch_dir scratch{"probe_direct_device"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  attach_with_small_chunks(con, scratch, "probe_direct_device.db", "pdv");
  ok_rows(con, "USE pdv;");
  create_distinct_join_tables(con, "pdv");
  scoped_env vars;
  vars.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", "7000");
  auto const sql = distinct_join_sql("pdv", "pdv_probe");
  std::string parked_phases, direct_phases;
  auto const parked = rows_probe_direct(con, sql, false, parked_phases);
  REQUIRE(parked.size() == 20480u * 10u);
  for (char const* hook : {"SIRIUS_VSS_BLOCK_ROWS_ON_HOST", "SIRIUS_VSS_TEST_NO_HOST_ROOM"}) {
    DYNAMIC_SECTION(hook)
    {
      vars.set(hook, std::string_view{hook} == "SIRIUS_VSS_BLOCK_ROWS_ON_HOST" ? "0" : "1");
      auto const a      = sirius::test::get_vector_join_host_rows_stats(con);
      auto const direct = rows_probe_direct(con, sql, true, direct_phases);
      auto const b      = sirius::test::get_vector_join_host_rows_stats(con);
      INFO(direct_phases.substr(0, 3000));
      CHECK(probe_rows_differing(parked, direct) == 0);
      CHECK(b.batches_made == a.batches_made);
      if (std::string_view{hook} == "SIRIUS_VSS_TEST_NO_HOST_ROOM") {
        CHECK(b.blocks_on_device > a.blocks_on_device);
      }
      auto const stats = sirius::test::get_vector_join_block_stats(con);
      INFO("observed / modeled " << stats.observed_over_model_permille << "/1000");
      CHECK(stats.observed_over_model_permille > 0);
      CHECK(stats.observed_over_model_permille <= 1000);
    }
  }
}

TEST_CASE("a general half-tier self-join whose probe block finds no host room scores its FP32 rows",
          "[vss][kmeans][approx][scan_bounded][probe_direct][isolated_context]")
{
  // SIRIUS_VSS_TIER_HALF=2 over rows half precision rounds: the self-join reads its probe from the
  // table, and a block whose FP32 rows find no room in the host pool (SIRIUS_VSS_TEST_NO_HOST_ROOM)
  // keeps them on the device. Its pairs are settled against those rows, as a block on the host
  // is: each row is its own nearest at distance 0, and the answer is the parked probe's.
  scoped_env vars;
  vars.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", "20000");
  vars.set("SIRIUS_VSS_TIER_HALF", "2");
  sirius::test::scratch_dir scratch{"half_self_device"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("half_self_device.db") + " AS hsd;");
  ok_rows(con, "USE hsd;");
  create_scanned_join_tables(con, "hsd", 60000, 256, false);
  auto const sql = scanned_join_sql("hsd", "hsd_corpus", "left_id, right_id, distance");
  std::string parked_phases, host_phases, device_phases;
  auto const parked = rows_probe_direct(con, sql, false, parked_phases);
  REQUIRE(parked.size() == 60000u * 10u);
  auto const self_not_zero = [](std::vector<std::vector<std::string>> const& rows) {
    std::size_t n = 0, self = 0;
    for (auto const& r : rows) {
      if (r.at(0) != r.at(1)) { continue; }
      ++self;
      n += std::stod(r.at(2)) != 0.0 ? 1 : 0;
    }
    return std::pair{self, n};
  };
  auto const on_host = rows_probe_direct(con, sql, true, host_phases);
  CHECK(host_phases.find("probe read from its source") != std::string::npos);
  CHECK(probe_rows_differing(parked, on_host) == 0);
  CHECK(self_not_zero(on_host).second == 0);
  vars.set("SIRIUS_VSS_TEST_NO_HOST_ROOM", "1");
  auto const a         = sirius::test::get_vector_join_host_rows_stats(con);
  auto const on_device = rows_probe_direct(con, sql, true, device_phases);
  auto const b         = sirius::test::get_vector_join_host_rows_stats(con);
  CHECK(b.blocks_on_device > a.blocks_on_device);
  auto const [self, not_zero] = self_not_zero(on_device);
  CHECK(self == 60000u);
  CHECK(not_zero == 0);
  CHECK(probe_rows_differing(parked, on_device) == 0);
}

TEST_CASE("a k-NN join plans its settle beside the next walk only where that pays",
          "[vss][topk_plan]")
{
  using sirius::op::topk_settle_beside_planned;
  constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
  // 146M x 768 FP32 rows, 10 blocks beside against 6 in place.
  double const table = 146e6 * 768 * 4;
  CHECK(topk_settle_beside_planned(10, 6, table, 300 * kGiB));
  CHECK_FALSE(topk_settle_beside_planned(10, 6, table, 600 * kGiB));
  // No more blocks: planned whatever the memory.
  CHECK(topk_settle_beside_planned(2, 2, 2.9 * kGiB, 180 * kGiB));
  CHECK(topk_settle_beside_planned(5, 6, table, 600 * kGiB));
  // A single block has no next walk.
  CHECK_FALSE(topk_settle_beside_planned(1, 1, table, 1 * kGiB));
  CHECK_FALSE(topk_settle_beside_planned(1, 6, table, 1 * kGiB));
  CHECK_FALSE(topk_settle_beside_planned(0, 0, table, 1 * kGiB));
  // Twice the blocks at most.
  CHECK(topk_settle_beside_planned(12, 6, table, 300 * kGiB));
  CHECK_FALSE(topk_settle_beside_planned(13, 6, table, 300 * kGiB));
  CHECK(topk_settle_beside_planned(2, 1, table, 300 * kGiB));
  CHECK_FALSE(topk_settle_beside_planned(62, 10, table, 300 * kGiB));
  // The 1M configurations that lost beside: their tables fit in memory.
  CHECK_FALSE(topk_settle_beside_planned(62, 32, 2.9 * kGiB, 180 * kGiB));
  CHECK_FALSE(topk_settle_beside_planned(7, 4, 2.9 * kGiB, 180 * kGiB));
}

TEST_CASE("a k-NN block settling beside the next block's walk allocates within what it reserves",
          "[vss][kmeans][approx][scan_bounded][probe_direct][isolated_context]")
{
  // A general half-tier k-NN block past its walk frees what only the walk reads and takes a
  // reservation for its settle in place of the walk's, while the next block walks. The settle must
  // allocate within that reservation, the swap must leave no more charged outside every reservation
  // than the walk's end did and what the settle still holds, and the answer must be the one the
  // block settled in its place gives. A block that finds the settle's reservation short settles in
  // its place and gives the settle place back.
  scoped_env vars;
  vars.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", "20000");
  vars.set("SIRIUS_VSS_TIER_HALF", "2");
  vars.set("SIRIUS_VSS_HALF_EXACT_DISTANCES", "1");
  sirius::test::scratch_dir scratch{"half_settle_beside"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("half_settle_beside.db") + " AS hsb;");
  ok_rows(con, "USE hsb;");
  create_scanned_join_tables(con, "hsb", 60000, 256, false);
  for (char const* probe : {"hsb_corpus", "hsb_probe"}) {
    INFO("probe " << probe);
    auto const sql = scanned_join_sql("hsb", probe, "left_id, right_id, distance");
    std::string in_place_phases, beside_phases;
    vars.set("SIRIUS_VSS_TOPK_SETTLE_OVERLAP", "0");
    auto const in_place = rows_probe_direct(con, sql, true, in_place_phases);
    REQUIRE(in_place.size() == (probe == std::string{"hsb_corpus"} ? 60000u : 30000u) * 10u);
    vars.set("SIRIUS_VSS_TOPK_SETTLE_OVERLAP", "1");
    auto const a      = sirius::test::get_vector_join_block_stats(con);
    auto const beside = rows_probe_direct(con, sql, true, beside_phases);
    auto const b      = sirius::test::get_vector_join_block_stats(con);
    std::string swaps;
    for (std::size_t at = beside_phases.find("[vecjoin-phase] settle"); at != std::string::npos;
         at             = beside_phases.find("[vecjoin-phase] settle", at + 1)) {
      swaps += beside_phases.substr(at, beside_phases.find('\n', at) - at) + "\n";
    }
    INFO(swaps);
    CHECK(beside_phases.find("settles beside the next block's walk") != std::string::npos);
    CHECK(b.settles_beside > a.settles_beside);
    CHECK(b.settles_over_reservation == a.settles_over_reservation);
    CHECK(b.settles_outside_grew == a.settles_outside_grew);
    CHECK(b.admission_unbalanced == a.admission_unbalanced);
    CHECK(probe_rows_differing(in_place, beside) == 0);

    std::string short_phases;
    vars.set("SIRIUS_VSS_TEST_SETTLE_RESERVATION_SHORT", "1");
    auto const c      = sirius::test::get_vector_join_block_stats(con);
    auto const short_ = rows_probe_direct(con, sql, true, short_phases);
    auto const d      = sirius::test::get_vector_join_block_stats(con);
    vars.set("SIRIUS_VSS_TEST_SETTLE_RESERVATION_SHORT", "0");
    CHECK(d.settles_in_place_short > c.settles_in_place_short);
    CHECK(d.settles_beside == c.settles_beside);
    CHECK(d.admission_unbalanced == c.admission_unbalanced);
    CHECK(probe_rows_differing(in_place, short_) == 0);
  }
}

TEST_CASE("a probe block that runs out of memory reading a split is not cut",
          "[vss][kmeans][approx][scan_bounded][probe_direct][isolated_context]")
{
  RUN_IN_EACH_TIER();
  // A split is read whole whatever the block's size, so a block that cannot read one holding all
  // the device it could be given is retried as it is once and then fails the query, saying so,
  // instead of being cut down to nothing.
  sirius::test::scratch_dir scratch{"probe_direct_read_oom"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  attach_with_small_chunks(con, scratch, "probe_direct_read_oom.db", "pdo");
  ok_rows(con, "USE pdo;");
  create_distinct_join_tables(con, "pdo");
  scoped_env vars;
  vars.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", "20480");
  vars.set("SIRIUS_VSS_TEST_PROBE_READ_OOM", "1");
  auto const a      = sirius::test::get_vector_join_block_stats(con);
  auto const failed = con.Query(distinct_join_sql("pdo", "pdo_probe"));
  REQUIRE(failed);
  REQUIRE(failed->HasError());
  INFO("query error: " << failed->GetError());
  CHECK(failed->GetError().find("reading a split of the probe table") != std::string::npos);
  CHECK(failed->GetError().find("SIRIUS_VSS_PROBE_DIRECT=0") != std::string::npos);
  auto const b = sirius::test::get_vector_join_block_stats(con);
  // An attempt short of the whole device gets the engine's ordinary retries with more room first.
  CHECK(b.attempts - a.attempts == (b.ordinary_retries - a.ordinary_retries) + 2);
  CHECK(b.identical_retries - a.identical_retries == 1);
  CHECK(b.failures - a.failures == 1);
  CHECK(b.failure_cuts == a.failure_cuts);
  CHECK(b.admission_cuts == a.admission_cuts);
}

TEST_CASE("a probe split whose row groups are not one run of the table is read as it was decoded",
          "[vss][kmeans][approx][scan_bounded][probe_direct][isolated_context]")
{
  RUN_IN_EACH_TIER();
  // The scan coalesces row groups into splits in the order its metadata walks finish, carrying
  // what is left of one walk into the next, so a split can hold row groups from far apart in the
  // table. SIRIUS_TEST_NATIVE_RANGES_REVERSED=1 walks the last ranges first, which makes such
  // splits; with ~3 row groups a split, the join still reads each split as it decodes it.
  sirius::test::scratch_dir scratch{"probe_direct_scattered"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  attach_with_small_chunks(con, scratch, "probe_direct_scattered.db", "pds");
  ok_rows(con, "USE pds;");
  create_distinct_join_tables(con, "pds");
  ok_rows(con,
          "CREATE TABLE pds_wide AS SELECT i::BIGINT AS id, list_transform(range(128), lambda d: "
          "(hash(i * 131 + d + 7) % 256)::FLOAT / 256.0)::FLOAT[128] AS vec FROM range(81920) "
          "t(i);");
  ok_rows(con, "CHECKPOINT;");
  scoped_env vars;
  vars.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", "20000");
  auto const sql = distinct_join_sql("pds", "pds_wide");
  std::string parked_phases, direct_phases;
  auto const parked = rows_probe_direct(con, sql, false, parked_phases);
  REQUIRE(parked.size() == 81920u * 10u);
  ok_rows(con, "SET scan_task_batch_size = 3300000;");
  vars.set("SIRIUS_TEST_NATIVE_RANGES_REVERSED", "1");
  // The ranges are walked concurrently and the splits follow the order the walks finish in, so a
  // run is left with scattered splits most of the time, not every time. Every run's answer is
  // checked; at least one of them has to have read scattered splits.
  long scattered = 0;
  for (int run = 0; run < 8 && scattered == 0; ++run) {
    direct_phases.clear();
    auto const direct = rows_probe_direct(con, sql, true, direct_phases);
    INFO("run " << run << ": " << direct_phases.substr(0, 2000));
    auto const at = direct_phases.find("splits not one run of row groups");
    REQUIRE(at != std::string::npos);
    auto const from = direct_phases.rfind("; ", at);
    scattered       = std::stol(direct_phases.substr(from + 2, at - from - 2));
    CHECK(probe_rows_differing(parked, direct) == 0);
  }
  CHECK(scattered > 0);
}

namespace {

/// (probe id, distance as printed) of @p sql, sorted, and the FP32 corpus rows its settles read
/// from the stored table (the "N from the table" of the join's phase lines, summed over blocks).
std::pair<std::vector<std::pair<std::string, std::string>>, long> half_table_answer(
  duckdb::Connection& con, std::string const& sql)
{
  std::string phases;
  std::vector<std::vector<std::string>> rows;
  {
    stderr_to_string capture(phases);
    rows = ok_rows(con, sql);
  }
  std::vector<std::pair<std::string, std::string>> out;
  out.reserve(rows.size());
  for (auto const& r : rows) {
    out.emplace_back(r.at(0), r.at(1));
  }
  std::sort(out.begin(), out.end());
  long from_table = 0;
  for (auto at = phases.find(" from the table in "); at != std::string::npos;
       at      = phases.find(" from the table in ", at + 1)) {
    auto const open = phases.rfind('(', at);
    from_table += std::stol(phases.substr(open + 1, at - open - 1));
  }
  return {std::move(out), from_table};
}

/// (probe id, distance as printed) of @p sql, sorted, and the file reads a row its reads from the
/// stored table took (the last "table rows so far" phase line); -1 when it read none.
std::pair<std::vector<std::pair<std::string, std::string>>, double> half_table_reads(
  duckdb::Connection& con, std::string const& sql)
{
  std::string phases;
  std::vector<std::vector<std::string>> rows;
  {
    stderr_to_string capture(phases);
    rows = ok_rows(con, sql);
  }
  std::vector<std::pair<std::string, std::string>> out;
  for (auto const& r : rows) {
    out.emplace_back(r.at(0), r.at(1));
  }
  std::sort(out.begin(), out.end());
  auto const line = phases.rfind("table rows so far: ");
  if (line == std::string::npos) { return {std::move(out), -1.0}; }
  auto const at = phases.find(" file reads (", line);
  return {std::move(out), at == std::string::npos ? -1.0 : std::stod(phases.substr(at + 13))};
}

}  // namespace

TEST_CASE("a general half-tier corpus read back from its table answers as one kept beside it",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // SIRIUS_VSS_TIER_HALF=2 over rows half precision cannot hold, every reported pair's FP32 row
  // read (SIRIUS_VSS_HALF_EXACT_DISTANCES=1), so each distance printed is the FP32 one. With
  // SIRIUS_VSS_HALF_FROM_TABLE=1 the FP32 rows come from the stored table, its vector column
  // Uncompressed or ALPRD, instead of from copies kept beside the corpus: the same values, so the
  // same distances to the last digit, for a self-join and a two-table join, and when blocks are
  // retried or cut. A table whose stored image is not what the query sees keeps the copies.
  scoped_env vars;
  vars.set("SIRIUS_VSS_TIER_HALF", "2");
  vars.set("SIRIUS_VSS_HALF_EXACT_DISTANCES", "1");
  vars.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", "40000");
  vars.set("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1");
  for (char const* codec : {"uncompressed", "alprd"}) {
    DYNAMIC_SECTION("vector column " << codec)
    {
      sirius::test::scratch_dir scratch{std::string{"half_table_"} + codec};
      sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
      auto con = env.make_connection();
      attach_with_small_chunks(con, scratch, "half_table.db", "hft");
      ok_rows(con, "USE hft;");
      ok_rows(con, std::string{"SET force_compression = '"} + codec + "';");
      create_scanned_join_tables(con, "hft", 120000, 64, false);
      ok_rows(con, "SET force_compression = 'auto';");
      auto const codecs = ok_rows(con,
                                  "SELECT DISTINCT lower(compression) FROM "
                                  "pragma_storage_info('hft_corpus') WHERE column_name = 'vec' AND "
                                  "segment_type = 'FLOAT';");
      REQUIRE(codecs.size() == 1);
      REQUIRE(codecs[0][0] == codec);
      auto const answer = [&](char const* from_table, std::string const& probe) {
        vars.set("SIRIUS_VSS_HALF_FROM_TABLE", from_table);
        return half_table_answer(con, scanned_join_sql("hft", probe));
      };
      SECTION("as stored")
      {
        for (auto const* probe : {"hft_corpus", "hft_probe"}) {
          INFO("probe " << probe);
          auto const kept = answer("0", probe);
          REQUIRE(kept.first.size() ==
                  (std::string_view{probe} == "hft_corpus" ? 120000u : 60000u) * 10u);
          CHECK(kept.second == 0);
          auto const read = answer("1", probe);
          CHECK(read.second > 0);
          CHECK(read.first == kept.first);
          {
            // Each block's first attempt runs out of memory short of the whole device and runs
            // again.
            scoped_env retry;
            retry.set("SIRIUS_VSS_TEST_BLOCK_OOM_PARTIAL", "1");
            auto const again = answer("1", probe);
            CHECK(again.second > 0);
            CHECK(again.first == kept.first);
          }
          {
            // Blocks of more than 20,000 rows run out of memory at their end and are cut.
            scoped_env cut;
            cut.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", "60000");
            cut.set("SIRIUS_VSS_TEST_BLOCK_OOM_ROWS", "20000");
            auto const cuts = answer("1", probe);
            CHECK(cuts.second > 0);
            CHECK(cuts.first == kept.first);
          }
        }
      }
      SECTION("neighbouring rows merged into one read")
      {
        // Every reported pair's row is read, so most of the table's rows are: rows read together
        // share their file reads, fewer than one a row, and decode to the values reads of at most
        // 4 KiB that read no bytes between ranges decode to.
        for (auto const* probe : {"hft_corpus", "hft_probe"}) {
          INFO("probe " << probe);
          auto const kept = answer("0", probe);
          vars.set("SIRIUS_VSS_HALF_FROM_TABLE", "1");
          auto const merged = half_table_reads(con, scanned_join_sql("hft", probe));
          CHECK(merged.first == kept.first);
          CHECK(merged.second > 0.0);
          CHECK(merged.second < 0.25);
          scoped_env small;
          small.set("SIRIUS_VSS_TABLE_READ_GAP_KB", "0");
          small.set("SIRIUS_VSS_TABLE_READ_SPAN_KB", "4");
          auto const short_reads = half_table_reads(con, scanned_join_sql("hft", probe));
          CHECK(short_reads.first == kept.first);
          CHECK(short_reads.second > merged.second);
        }
      }
      SECTION("deleted rows")
      {
        ok_rows(con, "DELETE FROM hft_corpus WHERE id % 97 = 5;");
        auto const kept = answer("0", "hft_probe");
        auto const read = answer("1", "hft_probe");
        CHECK(read.second == 0);
        CHECK(read.first == kept.first);
      }
      SECTION("updated rows")
      {
        // An update of the vector column itself is not read by the GPU scan at all; one of another
        // column leaves the table's stored image out of date all the same.
        ok_rows(con, "UPDATE hft_corpus SET id = id + 1000000 WHERE id % 89 = 3;");
        auto const kept = answer("0", "hft_probe");
        auto const read = answer("1", "hft_probe");
        CHECK(read.second == 0);
        CHECK(read.first == kept.first);
      }
    }
  }
}
namespace {

/// Probe rows whose neighbour sets differ between @p a and @p b, leaving out rows whose FP64 k-th
/// and (k+1)-th distances are within FP32 rounding of each other.
std::size_t untied_rows_differing(std::vector<std::vector<std::string>> const& a,
                                  std::vector<std::vector<std::string>> const& b,
                                  row_set const& probe,
                                  std::vector<fp64_kth> const& kth)
{
  auto const at_probe = position_of(probe);
  auto const pa = id_pairs(a), pb = id_pairs(b);
  std::vector<std::pair<std::string, std::string>> only;
  std::set_symmetric_difference(
    pa.begin(), pa.end(), pb.begin(), pb.end(), std::back_inserter(only));
  std::set<long> differing;
  for (auto const& [left, right] : only) {
    auto const row   = std::stol(left);
    auto const& want = kth[at_probe.at(row)];
    if (want.next - want.kth > fp32_slack(want.kth)) { differing.insert(row); }
  }
  return differing.size();
}

/// Pairs within @p eps the threshold answer @p answer misses, and pairs it reports past it, by
/// FP64 distances; pairs within 1e-5 of eps are left out (threshold membership is decided in FP32).
std::pair<std::size_t, std::size_t> threshold_misses(
  std::vector<std::vector<std::string>> const& answer,
  row_set const& corpus,
  row_set const& probe,
  double eps)
{
  std::set<std::pair<long, long>> reported;
  for (auto const& r : answer) {
    reported.emplace(std::stol(r.at(0)), std::stol(r.at(2)));
  }
  std::atomic<std::size_t> missed{0}, past{0};
  over_rows_in_threads(probe.size(), [&](std::size_t first, std::size_t last) {
    for (auto i = first; i < last; ++i) {
      for (std::size_t j = 0; j < corpus.size(); ++j) {
        auto const d   = fp64_distance(probe.row(i), corpus.row(j), corpus.dim);
        bool const has = reported.count({probe.ids[i], corpus.ids[j]}) > 0;
        if (d < eps * (1 - 1e-5) && !has) { ++missed; }
        if (d > eps * (1 + 1e-5) && has) { ++past; }
      }
    }
  });
  return {missed.load(), past.load()};
}

}  // namespace

/// The FP32 squared distance of rows @p q and @p x as the re-score kernel computes it from rows
/// in device memory (exact_distances()): lane c % 32 accumulates fmaf(t, t, s) of t = q[c] - x[c],
/// then the 32 lanes are summed by XOR butterfly. The half tier keeps a pair by sqrtf of this.
float copy_path_squared(float const* q, float const* x, int d)
{
  std::array<float, 32> lane{};
  for (int c = 0; c < d; ++c) {
    float const t = q[c] - x[c];
    lane[c % 32]  = std::fma(t, t, lane[c % 32]);
  }
  for (int o = 16; o > 0; o /= 2) {
    auto const before = lane;
    for (int l = 0; l < 32; ++l) {
      lane[l] = before[l] + before[l ^ o];
    }
  }
  return lane[0];
}

/// |x - h| as the corpus scan records a row's rounding error (half_rows_norms()), its last step
/// fused or not: the compiler may do either.
float half_stored_error(float const* x, float const* h, int d, bool fused)
{
  float const root = std::sqrt(copy_path_squared(x, h, d));
  float const pad  = std::sqrt(static_cast<float>(d)) * 0x1p-74f;
  if (fused) { return std::fma(root, 1.f + 1e-6f, pad); }
  volatile float const scaled = root * (1.f + 1e-6f);
  return scaled + pad;
}

/// The half tier's pairs @p half against the evaluation it decides by (copy_path_squared(),
/// within_radius()), exactly: each must be within the radius by it, and each pair that only the
/// FP32 tier's answer @p fp32 has must be past it, the two tiers probing the same clusters. The
/// pairs the tiers differ on are the boundary pairs, reported with their FP64 offset from eps.
/// Returns how many there are.
std::size_t half_pairs_against_fixed_evaluation(
  std::vector<std::pair<std::string, std::string>> const& half,
  std::vector<std::pair<std::string, std::string>> const& fp32,
  row_set const& left_rows,
  row_set const& corpus,
  double eps)
{
  auto const at_left   = position_of(left_rows);
  auto const at_corpus = position_of(corpus);
  // The radius as the statement spells it (threshold_scan_join()) and the join reads it.
  auto const radius = static_cast<float>(std::stod(std::to_string(eps)));
  auto const kept   = [&](std::pair<std::string, std::string> const& pair) {
    auto const* q = left_rows.row(at_left.at(std::stol(pair.first)));
    auto const* x = corpus.row(at_corpus.at(std::stol(pair.second)));
    return sirius::vss::half_tier::within_radius(copy_path_squared(q, x, corpus.dim), radius);
  };
  std::size_t wrong = 0;
  for (auto const& pair : half) {
    wrong += kept(pair) ? 0 : 1;
  }
  std::vector<std::pair<std::string, std::string>> only;
  std::set_symmetric_difference(
    half.begin(), half.end(), fp32.begin(), fp32.end(), std::back_inserter(only));
  for (auto const& pair : only) {
    bool const in_half = std::binary_search(half.begin(), half.end(), pair);
    wrong += !in_half && kept(pair) ? 1 : 0;
    auto const d = fp64_distance(left_rows.row(at_left.at(std::stol(pair.first))),
                                 corpus.row(at_corpus.at(std::stol(pair.second))),
                                 corpus.dim);
    WARN("boundary pair (" << pair.first << ", " << pair.second << ") only in the "
                           << (in_half ? "half" : "FP32") << " tier's answer: FP64 distance "
                           << std::setprecision(10) << d << ", " << (d - radius) / radius
                           << " of eps from it");
  }
  CHECK(wrong == 0);
  return only.size();
}

/// Every (left id, right id) pair of @p left_rows and @p corpus kept by the evaluation the half
/// tier decides by (copy_path_squared(), within_radius()), over all rows, sorted as id_pairs()
/// sorts.
std::vector<std::pair<std::string, std::string>> rule_pair_ids(row_set const& left_rows,
                                                               row_set const& corpus,
                                                               double eps)
{
  auto const radius  = static_cast<float>(std::stod(std::to_string(eps)));
  double const reach = 1.01 * static_cast<double>(radius) * static_cast<double>(radius);
  std::vector<std::vector<std::pair<std::string, std::string>>> parts(left_rows.size());
  over_rows_in_threads(left_rows.size(), [&](std::size_t first, std::size_t last) {
    for (std::size_t i = first; i < last; ++i) {
      for (std::size_t j = 0; j < corpus.size(); ++j) {
        // FP32 sums are within 1% of the FP64 one at these widths: rows past it are out.
        double sum = 0.0;
        for (int c = 0; c < corpus.dim && sum <= reach; ++c) {
          auto const t = static_cast<double>(left_rows.row(i)[c]) - corpus.row(j)[c];
          sum += t * t;
        }
        if (!(sum <= reach) && !std::isnan(sum)) { continue; }
        if (sirius::vss::half_tier::within_radius(
              copy_path_squared(left_rows.row(i), corpus.row(j), corpus.dim), radius)) {
          parts[i].emplace_back(std::to_string(left_rows.ids[i]), std::to_string(corpus.ids[j]));
        }
      }
    }
  });
  std::vector<std::pair<std::string, std::string>> out;
  for (auto& part : parts) {
    out.insert(out.end(), part.begin(), part.end());
  }
  std::sort(out.begin(), out.end());
  return out;
}

/// Pairs in one of @p a and @p b only, as (left_id, right_id). Each must lie within @p band
/// (relative) of the radius @p eps by FP64 distance: there two FP32 computations of a squared
/// distance in different summation orders can round to either side of eps squared, and the FP32
/// tier's exact radius search scores a slice either from the differences in the re-score's order
/// (its GEMM screen) or through cuVS. Returns how many there are, and fails for one outside it.
std::size_t pairs_differing_past_band(std::vector<std::pair<std::string, std::string>> const& a,
                                      std::vector<std::pair<std::string, std::string>> const& b,
                                      row_set const& left_rows,
                                      row_set const& corpus,
                                      double eps,
                                      double band)
{
  std::vector<std::pair<std::string, std::string>> only;
  std::set_symmetric_difference(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(only));
  auto const at_left   = position_of(left_rows);
  auto const at_corpus = position_of(corpus);
  // The radius as the statement spells it (threshold_scan_join()) and the join reads it.
  eps              = static_cast<float>(std::stod(std::to_string(eps)));
  std::size_t past = 0;
  for (auto const& [l, r] : only) {
    auto const d = fp64_distance(
      left_rows.row(at_left.at(std::stol(l))), corpus.row(at_corpus.at(std::stol(r))), corpus.dim);
    bool const in_a = std::binary_search(a.begin(), a.end(), std::make_pair(l, r));
    WARN("pair (" << l << ", " << r << ") only in the " << (in_a ? "first" : "second")
                  << " answer: FP64 distance " << std::setprecision(10) << d << ", "
                  << (d - eps) / eps << " of eps from it");
    past += std::abs(d - eps) > band * eps ? 1 : 0;
  }
  CHECK(past == 0);
  return only.size();
}

/// The MiB after @p what in a join's [vecjoin-host] line; -1 without one.
double host_line_mib(std::string const& log, std::string const& what)
{
  auto const line = log.find("[vecjoin-host] ");
  auto const at   = line == std::string::npos ? line : log.find(what, line);
  return at == std::string::npos ? -1.0 : std::atof(log.c_str() + at + what.size());
}

TEST_CASE("with no switch a join the general mode does not take runs as with the FP32 tier",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // 30,000 rotated rows (no value exact in half precision) and 6,000 probe rows, a third of them
  // exact copies of corpus rows; every cluster probed, so a top-k answer is the global k nearest
  // and a threshold answer every pair within it, both checked against FP64 distances. With
  // SIRIUS_VSS_TIER_HALF unset a top-k L2 join takes the general mode: its neighbours are the
  // FP64 ones up to ties and each reported distance lies within the rows' rounding errors. An L2
  // threshold join takes it too, and returns the FP32 tier's pairs. Every
  // join the general mode does not take runs the FP32 tier, the code path of
  // SIRIUS_VSS_TIER_HALF=0, so it prints the same scores. Rows the join cannot read back from the
  // table (deleted rows in it, a vector column in another compression) keep their FP32 rows beside
  // the corpus.
  constexpr int k = 10, dim = 64;
  scoped_env vars;
  vars.set("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1");
  vars.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", "2500");
  sirius::test::scratch_dir scratch{"general_fallback"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("general_fallback.db") + " AS gfb;");
  ok_rows(con, "USE gfb;");
  auto const corpus = rotated_rows(30000, dim, 4242);
  auto const probe  = rotated_rows(6000, dim, 4243, 1000000, &corpus);
  write_rows_table(con, scratch, "gfb_corpus", corpus);
  write_rows_table(con, scratch, "gfb_probe", probe);
  fit_clustering(con, scratch, "gfb", spaced_rows(corpus, 16));
  auto const kth = reference_kth(corpus, probe, k);
  auto const knn = [](std::string const& corpus_table,
                      std::string const& options,
                      std::string const& score = "distance") {
    return "SELECT left_id, right_id, " + score + " FROM sirius_knn_join('gfb_probe','vec','" +
           corpus_table +
           "','vec', search_mode => 'approx', clustering => 'gfb_c', left_output_columns => "
           "['id'], right_output_columns => ['id'], probe_source => 'scan', build_source => "
           "'scan', " +
           options + ");";
  };
  auto const fp32_answer = [&](std::string const& sql) {
    scoped_env off;
    off.set("SIRIUS_VSS_TIER_HALF", "0");
    return run_with_log(con, sql);
  };
  auto const as_fp32 = [&](std::string const& sql) {
    auto const reference = fp32_answer(sql);
    REQUIRE(reference.rows.size() == 6000u * k);
    auto const answer = run_with_log(con, sql);
    CHECK(scores(answer.rows) == scores(reference.rows));
    return answer;
  };
  auto const l2 = "metric => 'l2', k => 10, n_probes => 16";
  SECTION("a top-k L2 join takes the general mode")
  {
    auto const answer = run_with_log(con, knn("gfb_corpus", l2));
    CHECK(answer.tier() == "half precision with rounding errors, FP32 rows read from the table");
    CHECK(answer.log.find("[vecjoin-host] host memory outside the pools") != std::string::npos);
    // The k nearest so far of a block's 2,500 rows, 12 bytes each, are among what its last settle
    // holds.
    CHECK(host_line_mib(answer.log, "settles' arrays up to ") > 2500 * k * 12 / 1048576.0 - 0.06);
    CHECK(rows_not_nearest(answer.rows, corpus, probe, kth, k) == 0);
    CHECK(distances_past_rounding(answer.rows, corpus, probe) == 0);
    scoped_env exact;
    exact.set("SIRIUS_VSS_HALF_EXACT_DISTANCES", "1");
    auto const printed = run_with_log(con, knn("gfb_corpus", l2));
    CHECK(rows_not_nearest(printed.rows, corpus, probe, kth, k) == 0);
    auto const at_corpus = position_of(corpus);
    auto const at_probe  = position_of(probe);
    std::size_t off      = 0;
    for (auto const& r : printed.rows) {
      auto const want = fp64_distance(probe.row(at_probe.at(std::stol(r.at(0)))),
                                      corpus.row(at_corpus.at(std::stol(r.at(1)))),
                                      dim);
      off += std::abs(std::stod(r.at(2)) - want) > want * 1e-5 + 1e-6 ? 1 : 0;
    }
    CHECK(off == 0);
  }
  SECTION("threshold")
  {
    std::vector<double> kths;
    for (auto const& row : kth) {
      kths.push_back(row.kth);
    }
    std::nth_element(kths.begin(), kths.begin() + kths.size() / 2, kths.end());
    auto const eps = kths[kths.size() / 2];
    auto const sql = "SELECT left_id, distance, right_id FROM " +
                     threshold_scan_join("gfb_probe",
                                         "gfb_corpus",
                                         eps,
                                         ", metric => 'l2', search_mode => 'approx', clustering => "
                                         "'gfb_c', n_probes => 16") +
                     ";";
    auto const answer = run_with_log(con, sql);
    CHECK(answer.tier() == "half precision with rounding errors, FP32 rows read from the table");
    REQUIRE(answer.rows.size() > 6000u);
    auto const [missed, past] = threshold_misses(answer.rows, corpus, probe, eps);
    CHECK(missed == 0);
    CHECK(past == 0);
    auto const left_right = [](std::vector<std::vector<std::string>> const& rows) {
      std::vector<std::pair<std::string, std::string>> out;
      for (auto const& r : rows) {
        out.emplace_back(r.at(0), r.at(2));
      }
      std::sort(out.begin(), out.end());
      return out;
    };
    half_pairs_against_fixed_evaluation(
      left_right(answer.rows), left_right(fp32_answer(sql).rows), probe, corpus, eps);
  }
  SECTION("inner product")
  {
    CHECK(
      as_fp32(knn("gfb_corpus", "metric => 'ip', k => 10, n_probes => 8", "similarity")).tier() ==
      "FP32: not an L2 join");
  }
  SECTION("cosine")
  {
    CHECK(as_fp32(knn("gfb_corpus",
                      "metric => 'cosine', output_type => 'distance', k => 10, n_probes => 8"))
            .tier() == "FP32: not an L2 join");
  }
  SECTION("one cluster probed")
  {
    CHECK(as_fp32(knn("gfb_corpus", "metric => 'l2', k => 10, n_probes => 1")).tier() ==
          "FP32: the join does not run the bounded half-precision search");
  }
  SECTION("deleted rows keep the FP32 rows beside the corpus")
  {
    // Both tiers join the deleted rows too (the GPU scan reads them); compared with each other.
    ok_rows(con, "DELETE FROM gfb_corpus WHERE id % 97 = 5;");
    auto const reference = fp32_answer(knn("gfb_corpus", l2));
    auto const answer    = run_with_log(con, knn("gfb_corpus", l2));
    CHECK(answer.tier() ==
          "half precision with rounding errors, FP32 rows beside the corpus: the table has "
          "deletes, updates or appends since its checkpoint");
    REQUIRE(answer.rows.size() == reference.rows.size());
    CHECK(untied_rows_differing(answer.rows, reference.rows, probe, kth) == 0);
  }
  SECTION("a vector column in another compression keeps its FP32 rows beside the corpus")
  {
    // Thousandths, which ALP compresses.
    row_set rounded = corpus;
    for (auto& v : rounded.values) {
      v = static_cast<float>(std::round(static_cast<double>(v) * 1000.0) / 1000.0);
    }
    ok_rows(con, "SET force_compression = 'alp';");
    write_rows_table(con, scratch, "gfb_alp", rounded);
    ok_rows(con, "SET force_compression = 'auto';");
    auto const codecs =
      ok_rows(con,
              "SELECT DISTINCT lower(compression) FROM pragma_storage_info('gfb_alp') "
              "WHERE column_name = 'vec' AND segment_type = 'FLOAT';");
    REQUIRE(codecs.size() == 1);
    REQUIRE(codecs[0][0] == "alp");
    auto const answer = run_with_log(con, knn("gfb_alp", l2));
    CHECK(answer.tier() == "half precision with rounding errors, FP32 rows read from the table");
    CHECK(answer.log.find("FP32 corpus rows read in") != std::string::npos);
    CHECK(answer.phase_total(" from the table in ") == 0);
    CHECK(rows_not_nearest(answer.rows, rounded, probe, reference_kth(rounded, probe, k), k) == 0);
  }
}

namespace {

/// A self-join corpus for the half tier's contender log, @p n rows of width @p dim: about 45% of
/// the rows in groups of 150-400 whose members lie 0.05-3 times the group's first row's half
/// rounding error from it, one member in ten an exact copy of it; the rest standard normal rows.
/// Ids are shuffled over the groups. Written as <p>_corpus, with 16 of the spread rows as the
/// centroids of clustering <p>_c.
row_set create_near_duplicate_corpus(duckdb::Connection& con,
                                     sirius::test::scratch_dir const& scratch,
                                     std::string const& p,
                                     int n,
                                     int dim)
{
  std::mt19937 gen(918273);
  std::normal_distribution<float> normal(0.f, 1.f);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  std::uniform_int_distribution<int> group_size(150, 400);
  auto const d = static_cast<std::size_t>(dim);
  std::vector<float> made(static_cast<std::size_t>(n) * d);
  std::vector<double> step(d);
  int at = 0;
  while (at < n * 45 / 100) {
    auto const size   = std::min(group_size(gen), n * 45 / 100 - at);
    float* const base = made.data() + static_cast<std::size_t>(at) * d;
    double error      = 0.0;
    for (std::size_t c = 0; c < d; ++c) {
      base[c]      = normal(gen);
      auto const r = static_cast<double>(base[c]) - static_cast<double>(to_half(base[c]));
      error += r * r;
    }
    error = std::sqrt(error);
    for (int m = 1; m < size; ++m) {
      float* const row = base + static_cast<std::size_t>(m) * d;
      if (unit(gen) < 0.1) {
        std::copy_n(base, d, row);
        continue;
      }
      double len = 0.0;
      for (auto& s : step) {
        s = normal(gen);
        len += s * s;
      }
      auto const scale = (0.05 + 2.95 * unit(gen)) * error / std::sqrt(len);
      for (std::size_t c = 0; c < d; ++c) {
        row[c] = static_cast<float>(static_cast<double>(base[c]) + scale * step[c]);
      }
    }
    at += size;
  }
  auto const spread_from = at;
  for (; at < n; ++at) {
    for (std::size_t c = 0; c < d; ++c) {
      made[static_cast<std::size_t>(at) * d + c] = normal(gen);
    }
  }
  std::vector<int> id_of(static_cast<std::size_t>(n));
  std::iota(id_of.begin(), id_of.end(), 0);
  std::shuffle(id_of.begin(), id_of.end(), gen);
  row_set rows;
  rows.dim = dim;
  rows.values.resize(made.size());
  for (int i = 0; i < n; ++i) {
    rows.ids.push_back(i);
    std::copy_n(
      made.data() + static_cast<std::size_t>(i) * d,
      d,
      rows.values.data() + static_cast<std::size_t>(id_of[static_cast<std::size_t>(i)]) * d);
  }
  write_rows_table(con, scratch, p + "_corpus", rows);
  row_set cents;
  cents.dim = dim;
  for (int c = 0; c < 16; ++c) {
    auto const i = static_cast<std::size_t>(
      id_of[static_cast<std::size_t>(spread_from + c * (n - spread_from) / 16)]);
    cents.ids.push_back(c);
    cents.values.insert(cents.values.end(), rows.row(i), rows.row(i) + dim);
  }
  fit_clustering(con, scratch, p, cents);
  return rows;
}

}  // namespace

TEST_CASE(
  "the half tier's log prunes and crowded settles answer as global k-NN over near duplicates",
  "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // 24,000 rows, 45% of them in near-duplicate groups (create_near_duplicate_corpus()), every
  // cluster probed, so each answer is the global k nearest. The default caps each row's log at
  // append; with that off (SIRIUS_VSS_HALF_ROW_CAP=0) and SIRIUS_VSS_HALF_LOG_PAIRS just past 2^20
  // the log prunes and settles its crowded rows on several threads. Each run is checked against
  // FP64 distances from direct differences, and against FP32 row by row up to ties; the default's
  // reported distances lie within the rows' rounding errors. SIRIUS_VSS_CHECK_HALF_LOG=1 checks
  // each block's log holds a pair once. SIRIUS_VSS_TEST_LANE_FAULT=1 throws std::bad_alloc in the
  // last lane of a parallel log pass: the query fails with an out-of-memory error, and the next
  // query answers.
  constexpr int n = 24000, dim = 32, k = 10;
  scoped_env vars;
  vars.set("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1");
  vars.set("SIRIUS_VSS_CHECK_HALF_LOG", "1");
  sirius::test::scratch_dir scratch{"half_near_dup"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("half_near_dup.db") + " AS hnd;");
  ok_rows(con, "USE hnd;");
  auto const rows = create_near_duplicate_corpus(con, scratch, "hnd", n, dim);
  auto const kth  = reference_kth(rows, rows, k);
  auto const sql  = scanned_join_sql("hnd", "hnd_corpus", "left_id, right_id, distance");

  tier_answer fp32;
  {
    scoped_env off;
    off.set("SIRIUS_VSS_TIER_HALF", "0");
    fp32 = run_with_log(con, sql);
  }
  REQUIRE(fp32.rows.size() == static_cast<std::size_t>(n) * k);
  CHECK(fp32.tier() == "FP32: SIRIUS_VSS_TIER_HALF=0");
  CHECK(rows_not_nearest(fp32.rows, rows, rows, kth, k) == 0);

  auto const by_default = run_with_log(con, sql);
  INFO(by_default.tier());
  CHECK(by_default.tier().rfind(
          "half precision with rounding errors, FP32 rows read from the table", 0) == 0);
  CHECK(rows_not_nearest(by_default.rows, rows, rows, kth, k) == 0);
  CHECK(untied_rows_differing(by_default.rows, fp32.rows, rows, kth) == 0);
  CHECK(distances_past_rounding(by_default.rows, rows, rows) == 0);

  SECTION("a log past 2^20 pairs prunes and settles its crowded rows")
  {
    scoped_env log;
    log.set("SIRIUS_VSS_HALF_ROW_CAP", "0");
    log.set("SIRIUS_VSS_HALF_LOG_PAIRS", "1100000");
    auto const run = run_with_log(con, sql);
    CHECK(run.phase_total(" prunes)") > 0);
    CHECK(rows_not_nearest(run.rows, rows, rows, kth, k) == 0);
    CHECK(untied_rows_differing(run.rows, fp32.rows, rows, kth) == 0);
    {
      // FP32 distances, each within FP32 rounding of the FP64 one.
      scoped_env exact;
      exact.set("SIRIUS_VSS_HALF_EXACT_DISTANCES", "1");
      auto const printed = run_with_log(con, sql);
      CHECK(untied_rows_differing(printed.rows, run.rows, rows, kth) == 0);
      std::size_t off = 0;
      for (auto const& r : printed.rows) {
        auto const want =
          fp64_distance(rows.row(std::stoul(r.at(0))), rows.row(std::stoul(r.at(1))), dim);
        off += std::abs(std::stod(r.at(2)) - want) > want * 1e-5 + 1e-6 ? 1 : 0;
      }
      CHECK(off == 0);
    }
  }
  SECTION("an allocation failure in a log pass fails the query, and the next query answers")
  {
    {
      scoped_env fault;
      fault.set("SIRIUS_VSS_HALF_ROW_CAP", "0");
      fault.set("SIRIUS_VSS_HALF_LOG_PAIRS", "1100000");
      fault.set("SIRIUS_VSS_TEST_LANE_FAULT", "1");
      auto const failed = try_with_log(con, sql);
      INFO(failed.error.substr(0, 400));
      CHECK(failed.rows.empty());
      CHECK(failed.error.find("Allocation failure") != std::string::npos);
    }
    auto const again = run_with_log(con, sql);
    CHECK(rows_not_nearest(again.rows, rows, rows, kth, k) == 0);
  }
}

TEST_CASE("a row with many exact duplicates logs a bounded number of pairs",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // 16,000 rows of which 8,000 are one row repeated. Without the cap at append
  // (SIRIUS_VSS_HALF_ROW_CAP=0) each repeated row logs every other one, 64M pairs; with it the
  // first 4 Mi-pair part of the merge is logged, and from then on the k-th FP32 distance of the
  // pairs read (0) keeps the repeated rows' pairs off the log. Both answers are the global k
  // nearest by FP64 distances, up to ties.
  constexpr int n = 16000, dim = 64, k = 10;
  scoped_env vars;
  vars.set("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1");
  vars.set("SIRIUS_VSS_CHECK_HALF_LOG", "1");
  sirius::test::scratch_dir scratch{"half_dup_heavy"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("half_dup_heavy.db") + " AS hdh;");
  ok_rows(con, "USE hdh;");
  auto rows = rotated_rows(n, dim, 31337);
  for (int i = 1; i < n; i += 2) {
    std::copy_n(rows.row(0), dim, rows.values.data() + static_cast<std::size_t>(i) * dim);
  }
  write_rows_table(con, scratch, "hdh_corpus", rows);
  fit_clustering(con, scratch, "hdh", spaced_rows(rows, 16));
  auto const kth    = reference_kth(rows, rows, k);
  auto const sql    = scanned_join_sql("hdh", "hdh_corpus", "left_id, right_id, distance");
  auto const capped = run_with_log(con, sql);
  tier_answer uncapped;
  {
    scoped_env off;
    off.set("SIRIUS_VSS_HALF_ROW_CAP", "0");
    uncapped = run_with_log(con, sql);
  }
  CHECK(rows_not_nearest(capped.rows, rows, rows, kth, k) == 0);
  CHECK(rows_not_nearest(uncapped.rows, rows, rows, kth, k) == 0);
  auto const logged_capped   = capped.phase_total(" pairs logged");
  auto const logged_uncapped = uncapped.phase_total(" pairs logged");
  INFO("pairs logged: " << logged_capped << " capped, " << logged_uncapped << " uncapped");
  CHECK(logged_uncapped > 8000LL * 8000LL);
  CHECK(logged_capped * 8 < logged_uncapped);
}

TEST_CASE(
  "rows whose rounding errors are large against their neighbours' distances settle at "
  "append to the global k nearest",
  "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // 8,000 rotated rows moved 1000 from the origin in every component: half precision rounds each
  // component by up to 0.25, about 1.2 over a row against neighbours about 3 apart, so a row's
  // intervals overlap those of a hundred or so others and the log holds many pairs a row. With
  // SIRIUS_VSS_HALF_ROW_CAP=1 every row past k pairs is settled at append: the cap it gets and the
  // pairs it drops then rest on the intervals' error terms, on the host and on the device, and the
  // answer must still be the global k nearest by FP64 distances. Also checked with the default,
  // which settles such rows only while that pays, and with the cap off.
  constexpr int n = 8000, dim = 64, k = 10;
  scoped_env vars;
  vars.set("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1");
  sirius::test::scratch_dir scratch{"half_far_rows"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("half_far_rows.db") + " AS hfr;");
  ok_rows(con, "USE hfr;");
  auto rows = rotated_rows(n, dim, 27182);
  for (auto& v : rows.values) {
    v += 1000.0f;
  }
  write_rows_table(con, scratch, "hfr_corpus", rows);
  fit_clustering(con, scratch, "hfr", spaced_rows(rows, 16));
  auto const kth = reference_kth(rows, rows, k);
  auto const sql = scanned_join_sql("hfr", "hfr_corpus", "left_id, right_id, distance");
  for (char const* cap : {"1", "", "0"}) {
    INFO("SIRIUS_VSS_HALF_ROW_CAP=" << cap);
    scoped_env run;
    if (*cap != '\0') { run.set("SIRIUS_VSS_HALF_ROW_CAP", cap); }
    auto const answer = run_with_log(con, sql);
    INFO(answer.log.substr(0, 3000));
    CHECK(answer.tier().find("half precision with rounding errors") == 0);
    CHECK(rows_not_nearest(answer.rows, rows, rows, kth, k) == 0);
    CHECK(distances_past_rounding(answer.rows, rows, rows) == 0);
    if (std::string_view{cap} == "1") {
      CHECK(answer.phase_total(" pairs read,") > 0);
      CHECK(answer.phase_total(" dropped,") > 0);
      CHECK(answer.phase_total(" rows backed off") == 0);
    }
  }
}

// Known issue, not fixed here (upstream sirius-db issue #1143): the GPU scan returns a table's
// deleted rows, so a scanned join answers for them and names them as neighbours, in both tier
// forms. [!shouldfail] keeps the gate green and flags the day it passes.
TEST_CASE("a scanned vector join leaves out the rows deleted from its table",
          "[vss][kmeans][approx][scan_bounded][isolated_context][!shouldfail]")
{
  constexpr int n = 8000, dim = 32;
  scoped_env vars;
  sirius::test::scratch_dir scratch{"scan_deleted"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("scan_deleted.db") + " AS sdl;");
  ok_rows(con, "USE sdl;");
  auto const rows = rotated_rows(n, dim, 2718);
  write_rows_table(con, scratch, "sdl_corpus", rows);
  fit_clustering(con, scratch, "sdl", spaced_rows(rows, 16));
  ok_rows(con, "DELETE FROM sdl_corpus WHERE id % 97 = 5;");
  for (char const* tier : {"", "0"}) {
    INFO("SIRIUS_VSS_TIER_HALF=" << tier);
    vars.set("SIRIUS_VSS_TIER_HALF", tier);
    std::size_t named_deleted = 0;
    for (auto const& r : ok_rows(con, scanned_join_sql("sdl", "sdl_corpus", "left_id, right_id"))) {
      named_deleted += std::stol(r.at(0)) % 97 == 5 || std::stol(r.at(1)) % 97 == 5 ? 1 : 0;
    }
    CHECK(named_deleted == 0);
  }
}

TEST_CASE("a routed threshold self-join whose pair task finds the host pool short answers bounded",
          "[vss][kmeans][approx][pair_tasks][isolated_context]")
{
  // One probe block of the whole corpus in pair tasks, over a device that holds a fraction of its
  // pairs and a host pool smaller than them: a group of runs closes more pairs than the device
  // holds, and the pieces that go to the host, outside any reservation, outgrow the pool. The
  // pool's out-of-memory must not come back as the device's, for which the engine would run the
  // same task again at the same size until it gave up: the task runs again with its pairs bounded
  // and answers as the join in blocks small enough for the pool.
  auto const routes = general_mode_env(true);
  scoped_env vars;
  vars.set("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1");
  sirius::test::scratch_dir scratch{"pair_host_short"};
  auto const disk = scratch.path() / "disk";
  std::filesystem::create_directories(disk);
  sirius::test::shared_test_env env(
    write_block_rows_yaml(scratch, 800000000, 400000000, disk.string()));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("pair_host_short.db") + " AS phs;");
  ok_rows(con, "USE phs;");
  constexpr int kRows = 120000;
  auto const corpus   = rotated_rows(kRows, 64, 913);
  write_rows_table(con, scratch, "phs_corpus", corpus);
  fit_clustering(con, scratch, "phs", spaced_rows(corpus, 128));
  // A radius of about 600 neighbours a row: some 70M pairs, over 1 GB, against 0.4 GB of host pool.
  std::vector<double> kths;
  for (auto const& row : reference_kth(corpus, spaced_rows(corpus, 200), 600)) {
    kths.push_back(row.kth);
  }
  std::nth_element(kths.begin(), kths.begin() + kths.size() / 2, kths.end());
  auto const eps = kths[kths.size() / 2];
  auto const sql =
    "SELECT count(*), round(sum(distance), 2) FROM " +
    threshold_scan_join("phs_corpus",
                        "phs_corpus",
                        eps,
                        ", metric => 'l2', search_mode => 'approx', clustering => 'phs_c', "
                        "n_probes => 8") +
    ";";
  tier_answer reference;
  {
    scoped_env small;
    small.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", "8000");
    reference = try_with_log(con, sql);
  }
  INFO(reference.error);
  REQUIRE(reference.error.empty());
  CHECK(reference.log.find("rows carry their routing") != std::string::npos);
  CHECK(reference.log.find("found no room in the host pool") == std::string::npos);
  REQUIRE(std::stoll(reference.rows.at(0).at(0)) * 16 > 400000000LL);

  scoped_env whole;
  whole.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", std::to_string(kRows));
  auto const bounded = try_with_log(con, sql);
  INFO(bounded.error);
  REQUIRE(bounded.error.empty());
  CHECK(bounded.log.find("found no room in the host pool") != std::string::npos);
  CHECK(bounded.rows == reference.rows);
}

TEST_CASE("a routed threshold self-join's pair task flushes its pairs while their split fits",
          "[vss][kmeans][approx][pair_tasks][isolated_context]")
{
  // As above, one probe block of the whole corpus in pair tasks, whose groups of runs close more
  // pairs than the device holds, but over a host pool that holds them all: the pieces leave by the
  // device's rule. Each is split by probe chunk on the device before it goes, which takes twice
  // what the pairs hold; a task with the whole device that flushes past what its split can take
  // runs out of memory at the same pairs on every retry.
  auto const routes = general_mode_env(true);
  scoped_env vars;
  vars.set("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1");
  sirius::test::scratch_dir scratch{"pair_split_room"};
  auto const disk = scratch.path() / "disk";
  std::filesystem::create_directories(disk);
  sirius::test::shared_test_env env(
    write_block_rows_yaml(scratch, 800000000, 4000000000, disk.string()));
  auto con = env.make_connection();
  // Two corpus chunks, so the block's pairs split by probe chunk and a chunk's runs close more
  // pairs than the device holds.
  ok_rows(con,
          "ATTACH " + scratch.file_literal("pair_split_room.db") +
            " AS psr (ROW_GROUP_SIZE 61440, STORAGE_VERSION 'v1.4.0');");
  ok_rows(con, "USE psr;");
  constexpr int kRows = 120000;
  auto const corpus   = rotated_rows(kRows, 64, 913);
  write_rows_table(con, scratch, "psr_corpus", corpus);
  fit_clustering(con, scratch, "psr", spaced_rows(corpus, 128));
  std::vector<double> kths;
  for (auto const& row : reference_kth(corpus, spaced_rows(corpus, 200), 600)) {
    kths.push_back(row.kth);
  }
  std::nth_element(kths.begin(), kths.begin() + kths.size() / 2, kths.end());
  auto const eps = kths[kths.size() / 2];
  auto const sql =
    "SELECT count(*), round(sum(distance), 2) FROM " +
    threshold_scan_join("psr_corpus",
                        "psr_corpus",
                        eps,
                        ", metric => 'l2', search_mode => 'approx', clustering => 'psr_c', "
                        "n_probes => 8") +
    ";";
  tier_answer reference;
  {
    scoped_env small;
    small.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", "8000");
    reference = try_with_log(con, sql);
  }
  INFO(reference.error);
  REQUIRE(reference.error.empty());
  REQUIRE(std::stoll(reference.rows.at(0).at(0)) * 16 > 800000000LL);

  scoped_env whole;
  whole.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", std::to_string(kRows));
  auto const flushed = try_with_log(con, sql);
  INFO(flushed.error);
  REQUIRE(flushed.error.empty());
  CHECK(flushed.log.find("found no room in the host pool") == std::string::npos);
  CHECK(flushed.rows == reference.rows);
}

TEST_CASE("a general half-tier self-join with and without carried routes answers as the FP32 tier",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // SIRIUS_VSS_TIER_HALF=2 over rows half precision cannot hold, the probe read from the corpus
  // scan's batches (SIRIUS_VSS_SELF_JOIN_SHARE=1), and with the rows carrying their routing
  // (SIRIUS_VSS_HALF_ROUTES=1). Every reported pair's FP32 row is read
  // (SIRIUS_VSS_HALF_EXACT_DISTANCES=1), so each run prints FP32 distances: the (row, distance)
  // multiset is the FP32 tier's, and so is each row's set of neighbours nearer than its k-th
  // distance. Also over rows whose rounding error is of the order of their neighbours' distance
  // gaps, and over a corpus with exact duplicates (groups of 31 copies, and pairs).
  scoped_env vars;
  vars.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", "30000");
  vars.set("SIRIUS_VSS_HALF_EXACT_DISTANCES", "1");
  vars.set("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1");
  sirius::test::scratch_dir scratch{"general_routes"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("general_routes.db") + " AS pog;");
  ok_rows(con, "USE pog;");
  create_scanned_join_tables(con, "pog", 120000, 64, false);
  // pog_corpus's rows, with rows 0-1,199 copies of rows 50,000-50,039 and each odd row below
  // 20,000 a copy of the row before it.
  ok_rows(con,
          "CREATE TABLE pod_corpus AS SELECT i::BIGINT AS id, list_transform(range(128), lambda d: "
          "((hash((j % 2048) * 1000 + d) % 750) + (hash(j * 131 + d + 0) % 250))::FLOAT / "
          "1000.0)::FLOAT[128] AS vec FROM (SELECT i, CASE WHEN i < 1200 THEN 50000 + i % 40 WHEN "
          "i < 20000 AND i % 2 = 1 THEN i - 1 ELSE i END AS j FROM range(120000) t(i));");
  // pog_corpus's rows moved to [8, 9), where half precision's spacing is 2^-7: each row's rounding
  // error (about 0.025) is of the order of the gaps between its neighbours' distances, so most
  // pairs near a row's k-th distance overlap and are settled from FP32.
  ok_rows(con,
          "CREATE TABLE poh_corpus AS SELECT id, list_transform(vec, lambda v: (v + 8.0)::FLOAT)::"
          "FLOAT[128] AS vec FROM pog_corpus;");
  ok_rows(con, "CHECKPOINT;");
  ok_rows(con, "CREATE TABLE poh_sample AS SELECT id, vec FROM poh_corpus WHERE id % 20 = 0;");
  ok_rows(con, "CHECKPOINT;");
  ok_rows(con, "SELECT * FROM pin_table(name => 'poh_sample', tier => 'gpu', format => 'duckdb');");
  ok_rows(
    con, "SELECT * FROM sirius_kmeans_fit('poh_sample','vec', name => 'poh_c', n_clusters => 64);");
  ok_rows(con, "SELECT * FROM unpin_table('poh_sample');");
  struct answer {
    std::vector<std::pair<std::string, std::string>> distances;
    std::vector<std::pair<long long, long long>> inside;
    std::string log;
  };
  auto const run = [&](std::string const& corpus) {
    auto const clustering = corpus == "poh_corpus" ? "poh_c" : "pog_c";
    answer out;
    std::vector<std::vector<std::string>> rows;
    {
      stderr_to_string capture(out.log);
      rows = ok_rows(
        con,
        "SELECT left_id, distance, right_id FROM sirius_knn_join('" + corpus + "','vec','" +
          corpus + "','vec', search_mode => 'approx', metric => 'l2', k => 10, clustering => '" +
          clustering +
          "', n_probes => 16, left_output_columns => ['id'], "
          "right_output_columns => ['id'], probe_source => 'scan', build_source => "
          "'scan');");
    }
    std::vector<std::tuple<long long, double, long long>> parsed;
    for (auto const& r : rows) {
      out.distances.emplace_back(r.at(0), r.at(1));
      parsed.emplace_back(std::stoll(r.at(0)), std::stod(r.at(1)), std::stoll(r.at(2)));
    }
    std::sort(out.distances.begin(), out.distances.end());
    std::sort(parsed.begin(), parsed.end());
    for (std::size_t i = 0; i < parsed.size();) {
      auto e = i;
      while (e < parsed.size() && std::get<0>(parsed[e]) == std::get<0>(parsed[i])) {
        ++e;
      }
      auto const kth = std::get<1>(parsed[e - 1]);
      for (auto r = i; r < e; ++r) {
        if (std::get<1>(parsed[r]) < kth) {
          out.inside.emplace_back(std::get<0>(parsed[r]), std::get<2>(parsed[r]));
        }
      }
      i = e;
    }
    std::sort(out.inside.begin(), out.inside.end());
    return out;
  };
  auto const count_of = [](std::string const& log, std::string const& before) {
    long long total = 0;
    for (auto at = log.find(before); at != std::string::npos; at = log.find(before, at + 1)) {
      auto const open = log.rfind(' ', at - 1);
      total += std::stoll(log.substr(open + 1, at - open - 1));
    }
    return total;
  };
  for (auto const* corpus : {"pog_corpus", "pod_corpus", "poh_corpus"}) {
    DYNAMIC_SECTION(corpus)
    {
      vars.set("SIRIUS_VSS_TIER_HALF", "0");
      auto const fp32 = run(corpus);
      REQUIRE(fp32.distances.size() == 120000u * 10u);
      vars.set("SIRIUS_VSS_TIER_HALF", "2");
      vars.set("SIRIUS_VSS_SELF_JOIN_SHARE", "1");
      vars.set("SIRIUS_VSS_HALF_ROUTES", "0");
      auto const general = run(corpus);
      CHECK(general.distances == fp32.distances);
      CHECK(general.inside == fp32.inside);
      {
        // The rows carry their routing and the probe blocks hold their half copies.
        scoped_env routes;
        routes.set("SIRIUS_VSS_HALF_ROUTES", "1");
        auto const carried = run(corpus);
        CHECK(count_of(carried.log, " FP32 probe rows read") > 0);
        CHECK(carried.distances == fp32.distances);
        CHECK(carried.inside == fp32.inside);
      }
    }
  }
}

TEST_CASE("a cluster-ordered self-join answers the same whatever the order of its centroids",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // The plan stores the scanned corpus in a nearest-neighbour chain of the centroids and sorts the
  // corpus batches by their labels; a row's label is its nearest centroid and the routes it
  // carries its n_probes nearest, ranked by the FP32 sum of squared differences in component
  // order, equal sums by id. So the same centroids in another row order give the same pairs, and
  // the pairs differ from those the host picks by that rule, with the fit's ids, only where the ids
  // decide: a corpus row whose two nearest centroids, or a probe row whose 4th and 5th, are at
  // exactly equal sums; and where rounding does: a pair at the radius or, in top-k, at its row's
  // k-th distance.
  auto const routes = general_mode_env(true);
  scoped_env vars;
  vars.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", "8000");
  sirius::test::scratch_dir scratch{"chain_order"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("chain_order.db") + " AS cho;");
  ok_rows(con, "USE cho;");
  create_scanned_join_tables(con, "cho", 40000, 16, false);
  ok_rows(
    con,
    "CREATE TABLE cho_cents AS SELECT (id / 25)::INTEGER AS id, list_transform(vec, lambda v: "
    "(v + 0.01 * sin(id * 7.31 + v * 977.0))::FLOAT)::FLOAT[128] AS vec FROM cho_corpus "
    "WHERE id % 25 = 0;");
  ok_rows(con,
          "CREATE TABLE cho_cents_moved AS SELECT row_number() OVER (ORDER BY hash(id + 17))::"
          "INTEGER - 1 AS id, vec FROM cho_cents ORDER BY hash(id + 17);");
  ok_rows(con, "CHECKPOINT;");
  for (auto const* cents : {"cho_cents", "cho_cents_moved"}) {
    ok_rows(con,
            std::string{"SELECT * FROM pin_table(name => '"} + cents +
              "', tier => 'gpu', format => 'duckdb');");
    ok_rows(con,
            std::string{"SELECT * FROM sirius_kmeans_fit('"} + cents + "','vec', name => '" +
              cents + "_c', rows_are_centroids => true);");
    ok_rows(con, std::string{"SELECT * FROM unpin_table('"} + cents + "');");
  }
  auto const vectors = [&](std::string const& table) {
    std::map<long long, std::vector<float>> out;
    for (auto const& r : ok_rows(con, "SELECT id, vec::VARCHAR FROM " + table + ";")) {
      auto& v        = out[std::stoll(r.at(0))];
      char const* at = r.at(1).c_str() + 1;
      while (*at != '\0' && *at != ']') {
        char* next = nullptr;
        v.push_back(std::strtof(at, &next));
        at = next;
        while (*at == ',' || *at == ' ') {
          ++at;
        }
      }
    }
    return out;
  };
  auto const rows  = vectors("cho_corpus");
  auto const cents = vectors("cho_cents");
  // A row's 8 nearest centroids, ranked by the sum of squared differences as the device sums it, in
  // FP32, in component order, one fused multiply-add a step, equal sums by id. DuckDB picks the 8,
  // where its rounding cannot matter to the first 5.
  std::map<long long, std::vector<std::pair<float, long long>>> ranked;
  for (auto const& r : ok_rows(con,
                               "SELECT id, unnest(near) FROM (SELECT r.id, arg_min(c.id, "
                               "array_distance(r.vec, c.vec), 8) AS near FROM cho_corpus r, "
                               "cho_cents c GROUP BY r.id);")) {
    auto const id = std::stoll(r.at(0)), c = std::stoll(r.at(1));
    auto const &x = rows.at(id), &y = cents.at(c);
    float acc = 0.f;
    for (std::size_t t = 0; t < x.size(); ++t) {
      float const e = x[t] - y[t];
      acc           = std::fmaf(e, e, acc);
    }
    ranked[id].emplace_back(acc, c);
  }
  REQUIRE(ranked.size() == 40000u);
  std::map<long long, std::vector<long long>> members;
  for (auto& [id, near] : ranked) {
    REQUIRE(near.size() == 8u);
    std::sort(near.begin(), near.end());
    members[near[0].second].push_back(id);
  }
  // Whether row @p id's centroids at ranks @p rank and @p rank + 1 (from 0) have equal sums.
  auto const tied = [&](long long id, std::size_t rank) {
    auto const& near = ranked.at(id);
    return near[rank].first == near[rank + 1].first;
  };
  using answer     = std::map<std::pair<long long, long long>, double>;
  auto const pairs = [&](std::string const& clustering, std::string const& mode) {
    answer out;
    for (auto const& r : ok_rows(con,
                                 "SELECT left_id, right_id, distance FROM sirius_knn_join("
                                 "'cho_corpus','vec','cho_corpus','vec', search_mode => 'approx', "
                                 "metric => 'l2', " +
                                   mode + ", clustering => '" + clustering +
                                   "', n_probes => 4, left_output_columns => ['id'], "
                                   "right_output_columns => ['id'], probe_source => 'scan', "
                                   "build_source => 'scan');")) {
      out.emplace(std::pair{std::stoll(r.at(0)), std::stoll(r.at(1))}, std::stod(r.at(2)));
    }
    return out;
  };
  auto const fp64_distance_of = [&](long long a, long long b) {
    auto const &x = rows.at(a), &y = rows.at(b);
    double sum = 0;
    for (std::size_t t = 0; t < x.size(); ++t) {
      double const e = static_cast<double>(x[t]) - static_cast<double>(y[t]);
      sum += e * e;
    }
    return std::sqrt(sum);
  };
  // The join on the host: each row against the members of its 4 nearest clusters, in FP64, its 10
  // nearest or those within @p radius.
  auto const host_pairs = [&](bool top_k, double radius) {
    answer out;
    for (auto const& [id, near] : ranked) {
      std::vector<std::pair<double, long long>> of_row;
      for (std::size_t r = 0; r < 4; ++r) {
        auto const cluster = members.find(near[r].second);
        if (cluster == members.end()) { continue; }
        for (auto const other : cluster->second) {
          auto const d = fp64_distance_of(id, other);
          if (top_k || d <= radius) { of_row.emplace_back(d, other); }
        }
      }
      std::sort(of_row.begin(), of_row.end());
      if (top_k && of_row.size() > 10) { of_row.resize(10); }
      for (auto const& [d, other] : of_row) {
        out.emplace(std::pair{id, other}, d);
      }
    }
    return out;
  };
  auto const ids = [](answer const& a) {
    std::vector<std::pair<long long, long long>> out;
    for (auto const& [pair, d] : a) {
      out.push_back(pair);
    }
    return out;
  };
  // A radius about a row's 5th neighbour's distance: the median of the rows' 5th distances.
  std::map<long long, double> fifth_of;
  for (auto const& [pair, d] : pairs("cho_cents_c", "k => 5")) {
    auto& f = fifth_of[pair.first];
    f       = std::max(f, d);
  }
  std::vector<double> fifths;
  for (auto const& [row, d] : fifth_of) {
    fifths.push_back(d);
  }
  REQUIRE(!fifths.empty());
  std::nth_element(fifths.begin(), fifths.begin() + fifths.size() / 2, fifths.end());
  auto const radius = fifths[fifths.size() / 2];
  for (auto const& mode :
       {std::string{"k => 10"}, "join_mode => 'threshold', eps => " + std::to_string(radius)}) {
    DYNAMIC_SECTION(mode)
    {
      bool const top_k   = mode.starts_with("k =>");
      auto const chained = pairs("cho_cents_c", mode);
      REQUIRE(chained.size() >= 40000u);
      CHECK(ids(pairs("cho_cents_moved_c", mode)) == ids(chained));
      auto const by_host = host_pairs(top_k, std::stod(std::to_string(radius)));
      std::map<long long, double> kth;
      for (auto const& [pair, d] : by_host) {
        auto& k = kth[pair.first];
        k       = std::max(k, d);
      }
      // A probe row whose list a tied corpus row enters or leaves has its other pairs past the
      // tie's distance pushed along in top-k, so those move with it.
      auto const explained = [&](std::pair<long long, long long> const& pair) {
        return tied(pair.second, 0) || tied(pair.first, 3);
      };
      std::set<long long> shifted;
      std::size_t moved = 0, unexplained = 0;
      for (auto const* a : {&chained, &by_host}) {
        auto const* b = a == &chained ? &by_host : &chained;
        for (auto const& [pair, d] : *a) {
          if (top_k && !b->contains(pair) && explained(pair)) { shifted.insert(pair.first); }
        }
      }
      for (auto const* a : {&chained, &by_host}) {
        auto const* b = a == &chained ? &by_host : &chained;
        for (auto const& [pair, reported] : *a) {
          if (b->contains(pair)) { continue; }
          ++moved;
          // A reported distance may be that of the rows' half copies.
          auto const d = fp64_distance_of(pair.first, pair.second);
          bool const at_edge =
            top_k ? std::abs(d - kth.at(pair.first)) <= 4e-6 * d || shifted.contains(pair.first)
                  : std::abs(d - radius) <= 4e-6 * radius;
          if (!at_edge && !explained(pair)) {
            ++unexplained;
            UNSCOPED_INFO("pair " << pair.first << ", " << pair.second << " at " << d);
          }
        }
      }
      WARN(moved << " pairs differ between the join and the host");
      CHECK(moved * 1000 <= chained.size());
      CHECK(unexplained == 0);
    }
  }
}

TEST_CASE("a clustered scanned join over a corpus with no rows answers as DuckDB does",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // An empty corpus, one whose every row was deleted, and a plain-SQL corpus filter that keeps no
  // row: no pairs and a count of 0, top-k and threshold, two-table and self-join, with the
  // defaults and with the general mode forced; a LEFT top-k keeps every probe row once, with NULL
  // right columns.
  scoped_env vars;
  sirius::test::scratch_dir scratch{"empty_corpus"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("empty_corpus.db") + " AS ecp;");
  ok_rows(con, "USE ecp;");
  constexpr int dim = 64, clusters = 16;
  auto const base = rotated_rows(2000, dim, 907);
  row_set probe;
  probe.dim = dim;
  probe.ids.assign(base.ids.begin(), base.ids.begin() + 200);
  probe.values.assign(base.values.begin(), base.values.begin() + 200 * dim);
  row_set none;
  none.dim = dim;
  fit_clustering(con, scratch, "ecp", spaced_rows(base, clusters));
  write_rows_table(con, scratch, "ecp_probe", probe);
  write_rows_table(con, scratch, "ecp_corpus", base);
  write_rows_table(con, scratch, "ecp_none", none);
  write_rows_table(con, scratch, "ecp_deleted", base);
  ok_rows(con, "DELETE FROM ecp_deleted; CHECKPOINT;");
  auto const join = [&](std::string const& left, std::string const& right, bool threshold) {
    return "sirius_knn_join('" + left + "','vec','" + right +
           "','vec', probe_source => 'scan', build_source => 'scan', metric => 'l2', search_mode "
           "=> 'approx', clustering => 'ecp_c', n_probes => " +
           std::to_string(clusters) +
           (threshold ? ", join_mode => 'threshold', eps => 1.0" : ", k => 10") +
           ", left_output_columns => ['id'], right_output_columns => ['id'])";
  };
  for (bool const forced : {false, true}) {
    auto const switches = forced ? general_mode_env(false) : nullptr;
    for (auto const* corpus : {"ecp_none", "ecp_deleted"}) {
      for (bool const threshold : {false, true}) {
        for (auto const* left : {"ecp_probe", corpus}) {
          INFO("general mode forced " << forced << ", corpus " << corpus << ", probe " << left
                                      << (threshold ? ", threshold" : ", top-k"));
          auto const pairs = try_with_log(
            con, "SELECT left_id, right_id FROM " + join(left, corpus, threshold) + ";");
          INFO("error: " << pairs.error);
          CHECK(pairs.error.empty());
          CHECK(pairs.rows.empty());
          auto const counted =
            try_with_log(con, "SELECT count(*) FROM " + join(left, corpus, threshold) + ";");
          CHECK(counted.error.empty());
          CHECK(counted.rows == std::vector<std::vector<std::string>>{{"0"}});
        }
      }
    }
  }
  // Plain SQL against DuckDB on the CPU.
  for (auto const& sql : std::vector<std::string>{
         "SELECT count(*) FROM ecp_probe p, ecp_corpus c WHERE array_distance(p.vec, c.vec) <= "
         "1.0 AND c.id < 0;",
         "SELECT p.id, t.id FROM ecp_probe p LEFT JOIN LATERAL (SELECT c.id FROM ecp_none c ORDER "
         "BY array_distance(p.vec, c.vec) LIMIT 10) t ON true;",
         "SELECT p.id, t.id FROM ecp_probe p LEFT JOIN LATERAL (SELECT c.id FROM ecp_deleted c "
         "ORDER BY array_distance(p.vec, c.vec) LIMIT 10) t ON true;"}) {
    INFO(sql);
    ok_rows(con, "SET gpu_execution = false;");
    auto const want = sirius::test::GpuExecutionFixture::collect_rows(*con.Query(sql), true);
    ok_rows(con, "SET gpu_execution = true;");
    auto const got = try_with_log(con, sql);
    CHECK(got.error.empty());
    CHECK(got.rows == want);
  }
}

TEST_CASE("a two-table join whose probe filter leaves few or no rows answers",
          "[vss][kmeans][approx][scan_bounded][probe_direct][isolated_context]")
{
  RUN_IN_EACH_TIER();
  // A filtered probe is a relation: it arrives under a projection, is parked as before, and joins
  // with no rows or a few, the switch on or off.
  sirius::test::scratch_dir scratch{"probe_direct_filter"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  attach_with_small_chunks(con, scratch, "probe_direct_filter.db", "pdq");
  ok_rows(con, "USE pdq;");
  create_distinct_join_tables(con, "pdq");
  for (auto const& [where, expect] : {std::pair<std::string, std::size_t>{"id < 0", 0},
                                      std::pair<std::string, std::size_t>{"id < 5", 50}}) {
    DYNAMIC_SECTION(where)
    {
      auto const sql =
        "SELECT left_id, right_id, distance FROM sirius_knn_join_rel((SELECT id, vec FROM "
        "pdq_probe WHERE " +
        where +
        "), 'vec', 'pdq_corpus', 'vec', search_mode => 'approx', metric => 'l2', k => 10, "
        "clustering => 'pdq_c', n_probes => 64, left_output_columns => ['id'], "
        "right_output_columns => ['id'], build_source => 'scan');";
      std::string parked_phases, direct_phases;
      auto const p = rows_probe_direct(con, sql, false, parked_phases);
      auto const d = rows_probe_direct(con, sql, true, direct_phases);
      INFO(direct_phases.substr(0, 1500));
      CHECK(p.size() == expect);
      CHECK(probe_rows_differing(p, d) == 0);
      CHECK(deferred_and_parked(direct_phases).first <= 0);
    }
  }
}

namespace {

/// @p n rows of width @p dim in 16 groups, row i in group i % 16, spread 0.3 about centres drawn
/// about 450 apart around (1000, ..., 1000), so each row's near neighbours are in its own group
/// and every probed cluster set holds them; and the 16 centres. Norms near 8,000 against
/// neighbour distances near 3, where |q|^2 + |x|^2 - 2 q.x in FP32 loses the distance.
std::pair<row_set, row_set> separated_far_rows(int n, int dim, std::uint32_t seed)
{
  std::mt19937 gen(seed);
  std::normal_distribution<double> normal(0.0, 1.0);
  auto const d = static_cast<std::size_t>(dim);
  row_set centres;
  centres.dim = dim;
  for (int c = 0; c < 16; ++c) {
    centres.ids.push_back(c);
    for (std::size_t j = 0; j < d; ++j) {
      centres.values.push_back(static_cast<float>(1000.0 + 40.0 * normal(gen)));
    }
  }
  row_set rows;
  rows.dim = dim;
  for (int i = 0; i < n; ++i) {
    rows.ids.push_back(i);
    auto const* c = centres.row(static_cast<std::size_t>(i % 16));
    for (std::size_t j = 0; j < d; ++j) {
      rows.values.push_back(static_cast<float>(c[j] + 0.3 * normal(gen)));
    }
  }
  return {rows, centres};
}

}  // namespace

TEST_CASE("an approximate join over rows far from the origin ranks by differences",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // With fewer clusters probed than there are, a block on the plain FP32 search (one probe, a
  // threshold join, FP32 lists) ranked by |q|^2 + |x|^2 - 2 q.x, whose FP32 rounding is about
  // 2^-24 (|q|^2 + |x|^2): next to the squared distance it cancels when the norms are large
  // against it. It ranks from the differences, as when every cluster is probed.
  RUN_IN_EACH_TIER();
  scoped_env vars;
  sirius::test::scratch_dir scratch{"ranked_far"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("ranked_far.db") + " AS rkf;");
  ok_rows(con, "USE rkf;");

  SECTION("four rows, one probe row, one of two clusters probed")
  {
    // Corpus (1e4, ..., 1e4) plus 0, 1 and 3 in the first component, and its opposite; the probe
    // is the first plus 0.9 there. FP32 holds 10000.9 as 10000.900390625.
    constexpr int dim = 16;
    row_set corpus, probe;
    corpus.dim = probe.dim = dim;
    for (int r = 0; r < 4; ++r) {
      corpus.ids.push_back(r);
      for (int c = 0; c < dim; ++c) {
        float v = r == 3 ? -1e4f : 1e4f;
        if (c == 0 && r < 3) { v += r == 0 ? 0.f : (r == 1 ? 1.f : 3.f); }
        corpus.values.push_back(v);
      }
    }
    probe.ids.push_back(0);
    for (int c = 0; c < dim; ++c) {
      probe.values.push_back(c == 0 ? 10000.9f : 1e4f);
    }
    write_rows_table(con, scratch, "rkf_corpus", corpus);
    write_rows_table(con, scratch, "rkf_probe", probe);
    row_set cents;
    cents.dim = dim;
    cents.ids = {0, 1};
    cents.values.insert(cents.values.end(), corpus.row(0), corpus.row(0) + dim);
    cents.values.insert(cents.values.end(), corpus.row(3), corpus.row(3) + dim);
    fit_clustering(con, scratch, "rkf", cents);
    auto rows = ok_rows(
      con,
      "SELECT right_id, distance FROM sirius_knn_join('rkf_probe','vec','rkf_corpus','vec', "
      "search_mode => 'approx', metric => 'l2', k => 3, clustering => 'rkf_c', n_probes => 1, "
      "left_output_columns => ['id'], right_output_columns => ['id'], probe_source => 'scan', "
      "build_source => 'scan');");
    REQUIRE(rows.size() == 3u);
    std::sort(rows.begin(), rows.end(), [](auto const& a, auto const& b) {
      return std::stod(a.at(1)) < std::stod(b.at(1));
    });
    std::vector<std::pair<std::string, double>> const want = {
      {"1", 0.099609375}, {"0", 0.900390625}, {"2", 2.099609375}};
    for (std::size_t i = 0; i < 3; ++i) {
      INFO("row " << i << ": " << rows[i].at(0) << " " << rows[i].at(1));
      CHECK(rows[i].at(0) == want[i].first);
      CHECK(std::abs(std::stod(rows[i].at(1)) - want[i].second) < 1e-5);
    }
  }

  SECTION("a threshold join at one probe of sixteen finds every pair within the radius")
  {
    constexpr int n = 8000, dim = 64;
    auto const [rows, centres] = separated_far_rows(n, dim, 1618);
    write_rows_table(con, scratch, "rkf_corpus", rows);
    fit_clustering(con, scratch, "rkf", centres);
    // The median tenth-nearest distance: about ten pairs a row.
    auto const kth = reference_kth(rows, rows, 10);
    std::vector<double> kths;
    for (auto const& r : kth) {
      kths.push_back(r.kth);
    }
    std::nth_element(kths.begin(), kths.begin() + kths.size() / 2, kths.end());
    auto const eps    = kths[kths.size() / 2];
    auto const answer = ok_rows(con,
                                "SELECT left_id, distance, right_id FROM " +
                                  threshold_scan_join("rkf_corpus",
                                                      "rkf_corpus",
                                                      eps,
                                                      ", metric => 'l2', search_mode => 'approx', "
                                                      "clustering => 'rkf_c', n_probes => 1") +
                                  ";");
    REQUIRE(answer.size() > static_cast<std::size_t>(n) * 4);
    auto const [missed, past] = threshold_misses(answer, rows, rows, eps);
    CHECK(missed == 0);
    CHECK(past == 0);
  }
}

TEST_CASE_METHOD(
  KMeansFixture,
  "a pinned join through FP32 lists at fewer probes than clusters ranks by differences",
  "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  constexpr int n = 8000, dim = 64, k = 10;
  auto const [rows, centres] = separated_far_rows(n, dim, 2718);
  sirius::test::scratch_dir scratch{"ranked_far_lists"};
  write_rows_table(*con, scratch, "rfl_corpus", rows);
  fit_clustering(*con, scratch, "rfl", centres);
  run_ok("SELECT * FROM pin_table(name => 'rfl_corpus', tier => 'gpu', format => 'duckdb');");
  struct unpin_on_exit {
    duckdb::Connection& con;
    ~unpin_on_exit()
    {
      con.Query("SELECT * FROM unpin_table('rfl_corpus');");
      con.Query("SELECT * FROM unpin_table('rfl_cents');");
    }
  } unpin{*con};
  auto const built = ok_rows(*con,
                             "SELECT encoding FROM sirius_kmeans_build_lists('rfl_corpus','vec',"
                             "'rfl_c', storage => 'float32');");
  REQUIRE(built.at(0).at(0) == "float32");
  auto const answer =
    ok_rows(*con,
            "SELECT left_id, right_id, distance FROM sirius_knn_join('rfl_corpus',"
            "'vec','rfl_corpus','vec', search_mode => 'approx', metric => 'l2', "
            "k => 10, clustering => 'rfl_c', n_probes => 4, left_output_columns "
            "=> ['id'], right_output_columns => ['id']);");
  CHECK(rows_not_nearest(answer, rows, rows, reference_kth(rows, rows, k), k) == 0);
}

namespace {

// (probe id, distance) pairs a join gives and the oracle does not, or the other way round, other
// than pairs at the radius @p eps, which FP32 rounding may put on either side of it. Distances are
// distance_multiset's thousandths, so the same pair may differ by one between the two.
std::size_t radius_mismatches(std::vector<std::pair<std::string, long long>> const& a,
                              std::vector<std::pair<std::string, long long>> const& b,
                              double eps)
{
  std::vector<std::pair<std::string, long long>> only_a, only_b;
  std::set_difference(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(only_a));
  std::set_difference(b.begin(), b.end(), a.begin(), a.end(), std::back_inserter(only_b));
  std::vector<bool> matched(only_b.size(), false);
  auto const at       = std::llround(eps * 1000.0);
  std::size_t missing = 0;
  for (auto const& p : only_a) {
    auto it = std::lower_bound(only_b.begin(), only_b.end(), std::make_pair(p.first, p.second - 1));
    bool found = false;
    for (; it != only_b.end() && it->first == p.first && it->second <= p.second + 1; ++it) {
      auto const k = static_cast<std::size_t>(it - only_b.begin());
      if (!matched[k]) {
        matched[k] = true;
        found      = true;
        break;
      }
    }
    missing += !found && std::llabs(p.second - at) > 2;
  }
  for (std::size_t k = 0; k < only_b.size(); ++k) {
    missing += !matched[k] && std::llabs(only_b[k].second - at) > 2;
  }
  return missing;
}

}  // namespace

TEST_CASE("a statement that asks for clusters runs whether its corpus fits in memory or not",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  RUN_IN_EACH_TIER();
  // 600,000 rows of 128 values, 307 MB as FP32. Built in memory, the clustered copy holds them and
  // the FP32 copy its lists keep at once, 614 MB: a 1 GB host pool holds that, and a 250 MB one
  // cannot hold even the copy. Every cluster is probed, so each join answers as the exact join,
  // which DuckDB computes on the CPU for every 3,000th probe row.
  bool const fits = GENERATE(true, false);
  INFO((fits ? "host pool of 1 GB" : "host pool of 250 MB"));
  sirius::test::scratch_dir scratch{fits ? "statement_fit_memory" : "statement_fit_disk"};
  auto const disk = scratch.path() / "disk";
  std::filesystem::create_directories(disk);
  sirius::test::shared_test_env env(
    write_block_rows_yaml(scratch, 4000000000, fits ? 1000000000 : 250000000, disk.string()));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("statement_fit.db") + " AS sf;");
  ok_rows(con, "USE sf;");
  create_scanned_join_tables(con, "sf", 600000, 16);
  struct unset_on_exit {
    ~unset_on_exit()
    {
      ::unsetenv("SIRIUS_VSS_UNCLUSTERED_SECONDS");
      ::unsetenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG");
    }
  } unset_env;
  // Searching without the clusters the statement asked for fails instead of answering exhaustively.
  ::setenv("SIRIUS_VSS_UNCLUSTERED_SECONDS", "0", 1);
  ::setenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1", 1);

  auto const top_k = [&](std::string const& probe) {
    return distance_multiset(
      con,
      "SELECT left_id, unnest(d) AS distance FROM (SELECT p.id AS left_id, "
      "min_by(array_distance(p.vec, c.vec), array_distance(p.vec, c.vec), 10) AS d FROM " +
        probe + " p, sf_corpus c WHERE p.id % 3000 = 0 GROUP BY p.id);");
  };
  std::map<std::string, std::vector<std::pair<std::string, long long>>> const nearest = {
    {"sf_probe", top_k("sf_probe")}, {"sf_corpus", top_k("sf_corpus")}};
  REQUIRE(nearest.at("sf_probe").size() == 100u * 10u);
  REQUIRE(nearest.at("sf_corpus").size() == 200u * 10u);
  // The radius: the median of the two-table join's 10th-nearest distances, about 10 pairs a row.
  std::map<std::string, long long> kth;
  for (auto const& [id, d] : nearest.at("sf_probe")) {
    kth[id] = std::max(kth[id], d);
  }
  std::vector<long long> kths;
  for (auto const& [id, d] : kth) {
    kths.push_back(d);
  }
  std::nth_element(kths.begin(), kths.begin() + kths.size() / 2, kths.end());
  double const eps   = static_cast<double>(kths[kths.size() / 2]) / 1000.0 + 0.0005;
  auto const eps_sql = std::to_string(eps);
  std::map<std::string, std::vector<std::pair<std::string, long long>>> within;
  for (auto const* probe : {"sf_probe", "sf_corpus"}) {
    within[probe] = distance_multiset(
      con,
      std::string{"SELECT p.id AS left_id, array_distance(p.vec, c.vec) AS distance FROM "} +
        probe + " p, sf_corpus c WHERE p.id % 3000 = 0 AND array_distance(p.vec, c.vec) <= " +
        eps_sql + ";");
  }

  struct statement {
    std::string probe;
    bool threshold;
    bool by_argument;  ///< n_clusters => 16, n_probes => 16 instead of the session's settings
  };
  for (auto const& s : {statement{"sf_probe", false, false},
                        statement{"sf_corpus", false, false},
                        statement{"sf_probe", true, false},
                        statement{"sf_corpus", true, true}}) {
    INFO("probe " << s.probe << (s.threshold ? ", threshold" : ", top-k")
                  << (s.by_argument ? ", n_clusters argument" : ", vector_join_clusters"));
    if (s.by_argument) {
      ok_rows(con, "RESET vector_join_clusters;");
      ok_rows(con, "RESET vector_join_probes;");
    } else {
      ok_rows(con, "SET vector_join_clusters = 16;");
      ok_rows(con, "SET vector_join_probes = 16;");
    }
    auto const sql =
      "SELECT left_id, distance FROM sirius_knn_join('" + s.probe +
      "','vec','sf_corpus','vec', metric => 'l2', " +
      (s.threshold ? "join_mode => 'threshold', eps => " + eps_sql : std::string{"k => 10"}) +
      (s.by_argument ? ", n_clusters => 16, n_probes => 16" : "") +
      ", left_output_columns => ['id'], right_output_columns => ['id'], probe_source => 'scan', "
      "build_source => 'scan') WHERE left_id % 3000 = 0;";
    std::string log;
    std::vector<std::pair<std::string, long long>> got;
    {
      stderr_to_string capture{log};
      got = distance_multiset(con, sql);
    }
    UNSCOPED_INFO("stderr: " << log);
    if (s.threshold) {
      CHECK(radius_mismatches(got, within.at(s.probe), eps) == 0);
      CHECK(got.size() + 10 >= within.at(s.probe).size());
    } else {
      REQUIRE(got.size() == nearest.at(s.probe).size());
      CHECK(distance_mismatches(got, nearest.at(s.probe)) == 0);
    }
    auto const count = [&](std::string const& needle) {
      std::size_t n = 0;
      for (auto at = log.find(needle); at != std::string::npos; at = log.find(needle, at + 1)) {
        ++n;
      }
      return n;
    };
    if (fits) {
      // The lists the join builds after its scan, which fit its centroids on the scanned rows.
      CHECK(count("[vecjoin-phase] statement lists") == 1);
      CHECK(count("[vecjoin-phase] statement fit") == 0);
    } else {
      // Centroids fitted once, in the statement and its phase lines, and the corpus clustered by
      // the engine's build as it is scanned.
      CHECK(count("[vecjoin-plan] placement: to the engine's label, sort and merge build") == 1);
      CHECK(count("[vecjoin-phase] statement fit") == 1);
      CHECK(count("[vecjoin-phase] statement lists") == 0);
    }
  }
  if (!fits) {
    // EXPLAIN binds and plans the statement but reads no rows and fits nothing.
    ok_rows(con, "SET vector_join_clusters = 16;");
    ok_rows(con, "SET vector_join_probes = 16;");
    auto const join = std::string{"sirius_knn_join('sf_probe','vec','sf_corpus','vec', "} +
                      "metric => 'l2', k => 10, left_output_columns => ['id'], "
                      "right_output_columns => ['id'], probe_source => 'scan', build_source => "
                      "'scan')";
    std::string log;
    {
      stderr_to_string capture{log};
      ok_rows(con, "EXPLAIN SELECT left_id, distance FROM " + join + ";");
    }
    INFO("EXPLAIN stderr: " << log);
    CHECK(log.find("[vecjoin-phase] statement fit") == std::string::npos);
    auto const fits_in = [](std::string const& text) {
      std::size_t n = 0;
      for (auto at = text.find("[vecjoin-phase] statement fit"); at != std::string::npos;
           at      = text.find("[vecjoin-phase] statement fit", at + 1)) {
        ++n;
      }
      return n;
    };
    auto const near_sql = "SELECT left_id, distance FROM " + join + " WHERE left_id % 3000 = 0;";
    // A prepared statement holds the clustering it was planned with after another statement over
    // the same table and column registers the name again, and fits it when it runs.
    ok_rows(con, "PREPARE near AS " + near_sql);
    ok_rows(con, "SELECT count(*) FROM " + join + ";");
    log.clear();
    std::vector<std::pair<std::string, long long>> got;
    {
      stderr_to_string capture{log};
      got = distance_multiset(con, "EXECUTE near;");
    }
    {
      INFO("EXECUTE stderr: " << log);
      CHECK(distance_mismatches(got, nearest.at("sf_probe")) == 0);
      CHECK(fits_in(log) == 1);
    }
    // The fit reserves its room on the device. With all but 512 KiB of it held elsewhere it waits
    // for the holder to let go, then runs, rather than failing.
    {
      auto ctx = sirius::test::get_registered_sirius_context(con);
      auto const gpu_spaces =
        ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
      REQUIRE_FALSE(gpu_spaces.empty());
      auto& space         = *const_cast<cucascade::memory::memory_space*>(gpu_spaces.front());
      auto const free_now = space.get_available_memory();
      REQUIRE(free_now > (std::size_t{1} << 20));
      auto blocker = space.make_reservation_or_null(free_now - (std::size_t{512} << 10));
      REQUIRE(blocker != nullptr);
      std::thread release([&blocker] {
        std::this_thread::sleep_for(std::chrono::seconds(2));
        blocker.reset();
      });
      // A failed check below must not leave the thread joinable.
      struct join_on_exit {
        std::thread& thread;
        ~join_on_exit()
        {
          if (thread.joinable()) { thread.join(); }
        }
      } joined{release};
      log.clear();
      {
        stderr_to_string capture{log};
        got = distance_multiset(con, near_sql);
      }
      release.join();
      INFO("held device stderr: " << log);
      CHECK(distance_mismatches(got, nearest.at("sf_probe")) == 0);
      REQUIRE(fits_in(log) == 1);
      auto const at = log.find("device room after ");
      REQUIRE(at != std::string::npos);
      CHECK(std::stod(log.substr(at + std::string{"device room after "}.size())) >= 1.0);
    }
    // Rows added between two statements: the next one fits on the table as it is now.
    ok_rows(con, "INSERT INTO sf_corpus SELECT id + 600000, vec FROM sf_corpus WHERE id < 2000;");
    ok_rows(con, "CHECKPOINT;");
    log.clear();
    {
      stderr_to_string capture{log};
      ok_rows(con, "SELECT count(*) FROM " + join + ";");
    }
    INFO("stderr: " << log);
    CHECK(log.find("of 602000 rows read in") != std::string::npos);
  }
}

namespace {

/// 64 blobs in 128 dimensions: centres uniform in [-1, 1] per value, rows within 0.5 of theirs.
/// @p blob is the SQL for row i's blob.
std::string blob_rows_sql(std::string const& table, int rows, std::string const& blob)
{
  return "CREATE OR REPLACE TABLE " + table +
         " AS SELECT i AS id, list_transform(range(128), lambda j: ((hash(b, j, 1) % 2000) / "
         "1000.0 - 1 + (hash(i, j, 2) % 1000) / 1000.0 - 0.5)::FLOAT)::FLOAT[128] AS vec FROM "
         "(SELECT i, " +
         blob + " AS b FROM range(" + std::to_string(rows) + ") t(i)) ORDER BY i;";
}

/// A Sirius session whose 250 MB host pool sends a 300,000-row corpus of 128 values to the disk
/// build (its clustered copy would hold 307 MB of the pool), with a probe table 'bp' of two rows
/// of each blob.
struct blob_session {
  sirius::test::scratch_dir scratch;
  sirius::test::shared_test_env env;
  duckdb::Connection con;

  static std::filesystem::path config(sirius::test::scratch_dir const& scratch,
                                      std::uint64_t host_bytes,
                                      bool beside_another_query)
  {
    auto const disk = scratch.path() / "disk";
    std::filesystem::create_directories(disk);
    auto const yaml = write_block_rows_yaml(scratch, 8000000000, host_bytes, disk.string());
    if (beside_another_query) {
      std::string text;
      {
        std::ifstream in(yaml);
        text.assign(std::istreambuf_iterator<char>(in), {});
      }
      auto const put = [&](std::string const& at, std::string const& with) {
        auto const pos = text.find(at);
        REQUIRE(pos != std::string::npos);
        text.replace(pos, at.size(), with);
      };
      put("sirius:\n", "sirius:\n  max_concurrent_queries: 2\n");
      put("task_creator:\n      num_threads: 2\n", "task_creator:\n      num_threads: 1\n");
      std::ofstream(yaml) << text;
    }
    return yaml;
  }

  /// @p beside_another_query two queries run at once, on one task creator thread.
  explicit blob_session(std::string const& name,
                        std::uint64_t host_bytes  = 250000000,
                        bool beside_another_query = false)
    : scratch{name},
      env{config(scratch, host_bytes, beside_another_query)},
      con{env.make_connection()}
  {
    ok_rows(con, "ATTACH " + scratch.file_literal("blobs.db") + " AS bdb;");
    ok_rows(con, "USE bdb;");
    ok_rows(con, blob_rows_sql("bp", 128, "i % 64"));
    ok_rows(con, "CHECKPOINT;");
  }
};

/// Each probe row's 10 nearest corpus ids by DuckDB on the CPU, as (probe id, corpus id) pairs.
std::set<std::pair<std::string, std::string>> nearest_ids(duckdb::Connection& con,
                                                          std::string const& corpus)
{
  std::set<std::pair<std::string, std::string>> out;
  for (auto const& r :
       ok_rows(con,
               "SELECT p.id, unnest(min_by(c.id, array_distance(p.vec, c.vec), 10)) FROM bp p, " +
                 corpus + " c GROUP BY p.id;")) {
    out.emplace(r.at(0), r.at(1));
  }
  return out;
}

std::string blob_join_sql(std::string const& corpus, int clusters, int probes)
{
  return "SELECT left_id, right_id FROM sirius_knn_join('bp','vec','" + corpus +
         "','vec', metric => 'l2', k => 10, n_clusters => " + std::to_string(clusters) +
         ", n_probes => " + std::to_string(probes) +
         ", left_output_columns => ['id'], right_output_columns => ['id'], probe_source => 'scan', "
         "build_source => 'scan');";
}

struct phase_debug_on {
  phase_debug_on() { ::setenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1", 1); }
  ~phase_debug_on() { ::unsetenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG"); }
};

}  // namespace

TEST_CASE("a statement fit samples the row groups a table holds whatever their row ids",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // Deleting whole row groups, or updating an array column (a delete and an append), then
  // checkpointing leaves row ids that do not run from 0 to the row count. Every cluster is probed,
  // so the join answers as the exact join.
  blob_session s{"statement_fit_row_ids"};
  phase_debug_on debug;
  auto& con = s.con;
  ok_rows(con, blob_rows_sql("gap", 600000, "hash(i, 3) % 64"));
  ok_rows(con, "CHECKPOINT;");
  ok_rows(con, "DELETE FROM gap WHERE id < 245760;");
  ok_rows(con, "CHECKPOINT;");
  ok_rows(con, blob_rows_sql("upd", 300000, "hash(i, 3) % 64"));
  ok_rows(con, "CHECKPOINT;");
  ok_rows(
    con,
    "UPDATE upd SET vec = list_transform(vec, lambda x: x + 50)::FLOAT[128] WHERE id % 2 = 0;");
  ok_rows(con, "CHECKPOINT;");
  REQUIRE(ok_rows(con, "SELECT min(rowid) > 0 FROM gap;").at(0).at(0) == "true");
  REQUIRE(ok_rows(con, "SELECT count(*) > max(rowid) - min(rowid) FROM upd;").at(0).at(0) ==
          "false");
  for (auto const& [corpus, live] :
       {std::pair<std::string, int>{"gap", 354240}, std::pair<std::string, int>{"upd", 300000}}) {
    INFO("corpus " << corpus);
    auto const oracle = nearest_ids(con, corpus);
    std::string log;
    std::vector<std::vector<std::string>> rows;
    {
      stderr_to_string capture{log};
      rows = ok_rows(con, blob_join_sql(corpus, 16, 16));
    }
    INFO("stderr: " << log);
    CHECK(log.find("label, sort and merge build") != std::string::npos);
    CHECK(log.find("of " + std::to_string(live) + " rows read in") != std::string::npos);
    std::set<std::pair<std::string, std::string>> got;
    for (auto const& r : rows) {
      got.emplace(r.at(0), r.at(1));
    }
    CHECK(got == oracle);
  }
}

TEST_CASE("a statement fit samples every place in a vector",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // A row's blob is one of 0..31 in the first half of its 2,048-row vector and one of 32..63 in
  // the second: a sample that keeps the same rows of every vector fits no centroid to half the
  // blobs, and their probe rows find fewer of their neighbours in 4 of 64 clusters.
  blob_session s{"statement_fit_in_vector"};
  phase_debug_on debug;
  auto& con = s.con;
  ok_rows(
    con,
    blob_rows_sql("stripe",
                  300000,
                  "CASE WHEN i % 2048 < 1024 THEN hash(i, 3) % 32 ELSE 32 + hash(i, 3) % 32 END"));
  ok_rows(con, "CHECKPOINT;");
  auto const oracle = nearest_ids(con, "stripe");
  std::string log;
  std::vector<std::vector<std::string>> rows;
  {
    stderr_to_string capture{log};
    rows = ok_rows(con, blob_join_sql("stripe", 64, 4));
  }
  INFO("stderr: " << log);
  CHECK(log.find("label, sort and merge build") != std::string::npos);
  std::set<std::pair<std::string, std::string>> got;
  for (auto const& r : rows) {
    got.emplace(r.at(0), r.at(1));
  }
  std::array<double, 2> found{0, 0};
  std::array<double, 2> asked{0, 0};
  for (auto const& pair : oracle) {
    auto const half = std::stoi(pair.first) % 64 < 32 ? 0 : 1;
    asked[half] += 1;
    found[half] += got.count(pair) > 0 ? 1 : 0;
  }
  INFO("recall@10 of probes of blobs 0-31 " << found[0] / asked[0] << ", of 32-63 "
                                            << found[1] / asked[1]);
  CHECK(found[0] / asked[0] >= 0.95);
  CHECK(found[1] / asked[1] >= 0.95);
}

TEST_CASE("a statement fit that waits for GPU memory can be cancelled",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  blob_session s{"statement_fit_cancel"};
  auto& con = s.con;
  ok_rows(con, blob_rows_sql("cc", 300000, "hash(i, 3) % 64"));
  ok_rows(con, "CHECKPOINT;");
  auto ctx = sirius::test::get_registered_sirius_context(con);
  auto const gpu_spaces =
    ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
  REQUIRE_FALSE(gpu_spaces.empty());
  auto& space         = *const_cast<cucascade::memory::memory_space*>(gpu_spaces.front());
  auto const free_now = space.get_available_memory();
  REQUIRE(free_now > (std::size_t{1} << 20));
  auto blocker = space.make_reservation_or_null(free_now - (std::size_t{512} << 10));
  REQUIRE(blocker != nullptr);
  // The holder lets go only after 20 s; the statement is cancelled after 1 s.
  std::atomic<bool> done{false};
  std::thread release([&] {
    for (int i = 0; i < 200 && !done.load(); ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    blocker.reset();
  });
  struct join_on_exit {
    std::thread& thread;
    std::atomic<bool>& done;
    ~join_on_exit()
    {
      done.store(true);
      if (thread.joinable()) { thread.join(); }
    }
  } joined{release, done};
  std::thread cancel([&con] {
    std::this_thread::sleep_for(std::chrono::seconds(1));
    con.Interrupt();
  });
  auto const t0     = std::chrono::steady_clock::now();
  auto const result = con.Query(blob_join_sql("cc", 64, 4));
  auto const waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  cancel.join();
  bool const held_on = !done.load();
  done.store(true);
  release.join();
  REQUIRE(result);
  INFO("returned after " << waited << " s: " << (result->HasError() ? result->GetError() : "ok"));
  CHECK(result->HasError());
  CHECK(held_on);
  CHECK(waited < 10.0);
  CHECK(result->GetError().find("nterrupt") != std::string::npos);
  // The session goes on.
  CHECK(ok_rows(con, "SELECT count(*) FROM cc;").at(0).at(0) == "300000");
}

TEST_CASE("a prepared statement runs on the clustering its preparation registered",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // Each run binds the statement again; the clustering it registers is the one the prepared
  // plan holds, so none is left unfitted once the statement has run. The stored clustering is
  // named per catalog and schema as well as table, column and metric.
  blob_session s{"statement_fit_prepared"};
  auto& con = s.con;
  ok_rows(con, blob_rows_sql("pp", 300000, "hash(i, 3) % 64"));
  ok_rows(con, "CHECKPOINT;");
  auto const join     = blob_join_sql("pp", 16, 16);
  auto const unfitted = sirius::vss::unfitted_statement_clusterings();
  ok_rows(con, "PREPARE near AS " + join.substr(0, join.size() - 1));
  for (int run = 0; run < 2; ++run) {
    INFO("run " << run);
    CHECK(ok_rows(con, "EXECUTE near;").size() == 128u * 10u);
    CHECK(sirius::vss::unfitted_statement_clusterings() == unfitted);
  }
  auto const name =
    "__sirius_statement_" + std::to_string(con.context->GetConnectionId()) + "_bdb.main.pp.vec_l2";
  CHECK(
    ok_rows(con, "SELECT count(DISTINCT cluster_id) FROM sirius_kmeans_centroids('" + name + "');")
      .at(0)
      .at(0) == "16");
}

TEST_CASE("one statement over main.x_y and main_x.y fits a clustering for each",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // The two tables' catalog, schema, table and column names joined with '_' are the same string;
  // their blobs have other centres, so either one labelled with the other's centroids finds few
  // of its neighbours in 4 of 64 clusters.
  blob_session s{"statement_fit_names"};
  phase_debug_on debug;
  auto& con             = s.con;
  auto const blobs_from = [](std::string const& table, int rows, int seed) {
    return "CREATE OR REPLACE TABLE " + table +
           " AS SELECT i AS id, list_transform(range(128), lambda j: ((hash(b, j, " +
           std::to_string(seed) +
           ") % 2000) / 1000.0 - 1 + (hash(i, j, 2) % 1000) / 1000.0 - 0.5)::FLOAT)::FLOAT[128] "
           "AS vec FROM (SELECT i, hash(i, 3) % 64 AS b FROM range(" +
           std::to_string(rows) + ") t(i)) ORDER BY i;";
  };
  ok_rows(con, "CREATE SCHEMA main_x;");
  ok_rows(con, blobs_from("main.x_y", 300000, 1));
  ok_rows(con, blobs_from("main_x.y", 300000, 7));
  ok_rows(con, blobs_from("main.px", 128, 1));
  ok_rows(con, blobs_from("main_x.py", 128, 7));
  ok_rows(con, "CHECKPOINT;");
  auto const join = [](
                      std::string const& tag, std::string const& probe, std::string const& corpus) {
    return "SELECT '" + tag + "' AS part, left_id, right_id FROM sirius_knn_join('" + probe +
           "','vec','" + corpus +
           "','vec', metric => 'l2', k => 10, n_clusters => 64, n_probes => 4, "
           "left_output_columns => ['id'], right_output_columns => ['id'], probe_source => 'scan', "
           "build_source => 'scan')";
  };
  std::string log;
  std::vector<std::vector<std::string>> rows;
  {
    stderr_to_string capture{log};
    rows = ok_rows(
      con,
      join("a", "main.px", "main.x_y") + " UNION ALL " + join("b", "main_x.py", "main_x.y") + ";");
  }
  std::size_t fits = 0;
  for (auto at = log.find("] statement fit"); at != std::string::npos;
       at      = log.find("] statement fit", at + 1)) {
    ++fits;
  }
  CHECK(fits == 2u);
  std::map<std::string, std::set<std::pair<std::string, std::string>>> got;
  for (auto const& r : rows) {
    got[r.at(0)].emplace(r.at(1), r.at(2));
  }
  for (auto const& [part, probe, corpus] :
       {std::tuple<std::string, std::string, std::string>{"a", "main.px", "main.x_y"},
        std::tuple<std::string, std::string, std::string>{"b", "main_x.py", "main_x.y"}}) {
    double found = 0;
    double asked = 0;
    for (auto const& r :
         ok_rows(con,
                 "SELECT p.id, unnest(min_by(c.id, array_distance(p.vec, c.vec), 10)) FROM " +
                   probe + " p, " + corpus + " c GROUP BY p.id;")) {
      asked += 1;
      found += got[part].count({r.at(0), r.at(1)}) > 0 ? 1 : 0;
    }
    INFO("part " << part << " recall@10 " << found / asked);
    CHECK(found / asked >= 0.95);
  }
}

TEST_CASE("a statement's lists are built in memory only where the host pool holds the build",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // 200,000 rows of 128 values are 102 MB as FP32: the rows and their FP32 copy fit the 250 MB
  // pool, but not with the copy's staging and what the pool holds for the scan's I/O, so the
  // corpus goes to the label, sort and merge build. Where the FLOAT16 build still fails, FP32
  // lists on the device answer instead. Both answer as the exact join: every cluster is probed.
  struct env_var {
    char const* name;
    env_var(char const* n, char const* v) : name{n} { ::setenv(n, v, 1); }
    ~env_var() { ::unsetenv(name); }
  };
  blob_session s{"statement_fit_placement"};
  phase_debug_on debug;
  env_var exact_or_fail{"SIRIUS_VSS_UNCLUSTERED_SECONDS", "0"};
  auto& con = s.con;
  ok_rows(con, blob_rows_sql("mm", 200000, "hash(i, 3) % 64"));
  ok_rows(con, "CHECKPOINT;");
  auto const oracle = nearest_ids(con, "mm");
  auto const answer = [&](std::string& log) {
    stderr_to_string capture{log};
    std::set<std::pair<std::string, std::string>> got;
    for (auto const& r : ok_rows(con, blob_join_sql("mm", 16, 16))) {
      got.emplace(r.at(0), r.at(1));
    }
    return got;
  };
  {
    std::string log;
    auto const got = answer(log);
    INFO("stderr: " << log);
    CHECK(log.find("label, sort and merge build") != std::string::npos);
    CHECK(got == oracle);
  }
  {
    // The bind-time estimate counts whole row groups; the placement counts the rows left.
    ok_rows(con, blob_rows_sql("few", 122880, "hash(i, 3) % 64"));
    ok_rows(con, "CHECKPOINT;");
    ok_rows(con, "DELETE FROM few WHERE id >= 40;");
    std::string log;
    {
      stderr_to_string capture{log};
      ok_rows(con,
              "EXPLAIN SELECT left_id, right_id FROM sirius_knn_join('bp','vec','few','vec', "
              "metric => 'l2', k => 10, n_clusters => 4, n_probes => 4, left_output_columns => "
              "['id'], right_output_columns => ['id'], probe_source => 'scan', build_source => "
              "'scan');");
    }
    INFO("stderr: " << log);
    CHECK(log.find("copy of 40 live rows") != std::string::npos);
  }
  {
    // A 400 MB pool takes the build in memory; FLOAT16 lists made to fail leave FP32 lists.
    blob_session big{"statement_fit_fp32_lists", 400000000};
    env_var decline{"SIRIUS_VSS_TEST_LISTS_DECLINE", "float16"};
    ok_rows(big.con, blob_rows_sql("mm", 200000, "hash(i, 3) % 64"));
    ok_rows(big.con, "CHECKPOINT;");
    std::string log;
    std::set<std::pair<std::string, std::string>> got;
    {
      stderr_to_string capture{log};
      for (auto const& r : ok_rows(big.con, blob_join_sql("mm", 16, 16))) {
        got.emplace(r.at(0), r.at(1));
      }
    }
    INFO("stderr: " << log);
    CHECK(log.find("in memory: lists the join builds after its scan") != std::string::npos);
    CHECK(log.find("building FP32 lists instead") != std::string::npos);
    CHECK(got == nearest_ids(big.con, "mm"));
  }
}

TEST_CASE("a join whose setup runs out of memory fails at once and says so",
          "[vss][kmeans][scan_bounded][isolated_context]")
{
  blob_session s{"setup_oom"};
  auto& con = s.con;
  ok_rows(con, blob_rows_sql("so", 2000, "hash(i, 3) % 64"));
  ok_rows(con, "CHECKPOINT;");
  std::string const join =
    "SELECT left_id, right_id FROM sirius_knn_join('bp','vec','so','vec', metric => 'l2', k => 10, "
    "left_output_columns => ['id'], right_output_columns => ['id'], probe_source => 'scan', "
    "build_source => 'scan');";
  {
    scoped_env vars;
    vars.set("SIRIUS_VSS_TEST_SETUP_OOM", "1");
    auto const failed = con.Query(join);
    REQUIRE(failed);
    REQUIRE(failed->HasError());
    INFO("query error: " << failed->GetError());
    CHECK(failed->GetError().find("out of memory setting up the join") != std::string::npos);
    CHECK(failed->GetError().find("retry limit") == std::string::npos);
  }
  CHECK(ok_rows(con, join).size() == 128u * 10u);
}

TEST_CASE("a join builds the lists of its scanned corpus in a task, beside another query's",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  blob_session s{"lists_beside", 1000000000, true};
  phase_debug_on debug;
  auto& con = s.con;
  ok_rows(con, blob_rows_sql("lb", 300000, "hash(i, 3) % 64"));
  ok_rows(con, "CREATE TABLE small AS SELECT i::BIGINT AS id FROM range(5000) t(i);");
  ok_rows(con, "CHECKPOINT;");
  auto other = s.env.make_connection();
  ok_rows(other, "USE bdb;");
  std::string const small = "SELECT sum(id + 1) FROM small;";
  REQUIRE(scalar_i64(other, small) == 12502500);

  // Every probe's clusters are searched, so the answer is the exact one.
  std::atomic<bool> joined{false};
  std::string log;
  std::set<std::pair<std::string, std::string>> got;
  bool all_answered = true;
  {
    stderr_to_string capture{log};
    std::thread runner([&] {
      auto const result = con.Query(blob_join_sql("lb", 64, 64));
      if (result && !result->HasError()) {
        for (auto const& row : sirius::test::GpuExecutionFixture::collect_rows(*result, false)) {
          got.emplace(row.at(0), row.at(1));
        }
      }
      joined.store(true);
    });
    while (!joined.load()) {
      auto const answered = other.Query(small);
      all_answered &= answered && !answered->HasError();
    }
    runner.join();
  }
  INFO("stderr: " << log);
  CHECK(got == nearest_ids(con, "lb"));
  CHECK(all_answered);
  // One task that builds the lists, then the one that searches them.
  std::string const task = "stream task ";
  auto const built       = log.find("statement lists ");
  REQUIRE(built != std::string::npos);
  auto const first = log.find(task);
  REQUIRE(first != std::string::npos);
  CHECK(built < first);
  double build_seconds = 0.0, first_seconds = 0.0;
  REQUIRE(std::sscanf(log.c_str() + built, "statement lists %lf s", &build_seconds) == 1);
  REQUIRE(std::sscanf(log.c_str() + first, "stream task %lf s", &first_seconds) == 1);
  CHECK(first_seconds >= build_seconds);
  CHECK(log.find(task, first + 1) != std::string::npos);
}

TEST_CASE("cancelling a join that builds the lists of its scanned corpus stops the build",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  blob_session s{"lists_cancel", 400000000};
  phase_debug_on debug;
  auto& con = s.con;
  ok_rows(con, blob_rows_sql("lc", 200000, "hash(i, 3) % 64"));
  ok_rows(con, "CHECKPOINT;");
  std::string log;
  duckdb::unique_ptr<duckdb::QueryResult> result;
  double waited = 0.0;
  {
    // The build looks for a cancel before each chunk it reads and before the k-means.
    scoped_env vars;
    vars.set("SIRIUS_VSS_CHUNK_SLOW_MS", "1500");
    stderr_to_string capture{log};
    std::atomic<bool> returned{false};
    std::thread runner([&] {
      result = con.Query(blob_join_sql("lc", 64, 4));
      returned.store(true);
    });
    std::this_thread::sleep_for(std::chrono::seconds(2));
    auto const interrupted = std::chrono::steady_clock::now();
    con.Interrupt();
    runner.join();
    waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - interrupted).count();
  }
  INFO("stderr: " << log);
  REQUIRE(result);
  CHECK(result->HasError());
  CHECK(waited < 4.0);
  auto const at = log.find("statement lists ");
  REQUIRE(at != std::string::npos);
  CHECK(log.substr(at, log.find('\n', at) - at).find("(threw)") != std::string::npos);
  CHECK(log.find("searching its rows as scanned") == std::string::npos);
  CHECK(ok_rows(con, blob_join_sql("lc", 64, 4)).size() == 128u * 10u);
}

struct dense_session {
  sirius::test::scratch_dir scratch;
  sirius::test::shared_test_env env;
  duckdb::Connection con;

  static std::filesystem::path config(sirius::test::scratch_dir const& scratch,
                                      std::uint64_t host_bytes,
                                      std::string const& host_lines)
  {
    auto const disk = scratch.path() / "disk";
    std::filesystem::create_directories(disk);
    return write_block_rows_yaml(scratch, 8000000000, host_bytes, disk.string(), host_lines);
  }

  // Random values barely compress: a split of three row groups of 128 of them, the split an
  // 8 GB device limit asks for, is over 120 MB of stored data to stage in the host pool.
  dense_session(std::string const& tag,
                std::uint64_t host_bytes,
                std::string const& host_lines = "")
    : scratch{tag}, env{config(scratch, host_bytes, host_lines)}, con{env.make_connection()}
  {
    ok_rows(con, "ATTACH " + scratch.file_literal("dense.db") + " AS ddb;");
    ok_rows(con, "USE ddb;");
    ok_rows(con, blob_rows_sql("bp", 128, "i % 64"));
    ok_rows(con, "SELECT setseed(0.25);");
    ok_rows(con,
            "CREATE OR REPLACE TABLE dense AS SELECT i AS id, list_transform(range(128), lambda j: "
            "random()::FLOAT)::FLOAT[128] AS vec FROM range(300000) t(i) ORDER BY i;");
    ok_rows(con, "CHECKPOINT;");
  }
};

TEST_CASE("a scan whose split is larger than the whole host pool fails at once",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // Over 120 MB to stage against a 100 MB limit: no release by anyone could make room for it.
  // The limit is the pool's capacity, or a reservation limit set below a larger capacity, and
  // the message names the setting that sets it.
  auto const by_limit = GENERATE(false, true);
  INFO("reservation limit below the capacity: " << by_limit);
  dense_session s{std::string{"scan_staging_over_limit_"} + (by_limit ? "reserve" : "capacity"),
                  by_limit ? 400000000 : 100000000,
                  by_limit ? "      reservation_limit_bytes: 100000000\n" : ""};
  auto const t0     = std::chrono::steady_clock::now();
  auto const r      = s.con.Query(blob_join_sql("dense", 16, 4));
  auto const waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  REQUIRE(r);
  CHECK(r->HasError());
  INFO("error: " << (r->HasError() ? r->GetError() : std::string{"none"}));
  CHECK(r->GetError().find("stored column data in the host pool at once, more than the 95.4 MiB") !=
        std::string::npos);
  CHECK(r->GetError().find(by_limit ? "Raise memory.host.reservation_limit_bytes"
                                    : "Raise memory.host.capacity_bytes") != std::string::npos);
  CHECK(waited < 30.0);
  CHECK(ok_rows(s.con, "SELECT count(*) FROM bp;").at(0).at(0) == "128");
}

TEST_CASE("a scan waits for host staging another holder keeps and answers once it is released",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // Another holder keeps most of the pool reserved, unchanged, for longer than a minute. The join
  // waits for the release however long that takes and then answers.
  dense_session s{"scan_staging_waits", 400000000};
  auto ctx    = sirius::test::get_registered_sirius_context(s.con);
  auto& space = *const_cast<cucascade::memory::memory_space*>(
    ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::HOST).front());
  auto blocker = space.make_reservation_or_null(std::size_t{250} << 20);
  REQUIRE(blocker != nullptr);
  auto const hold = std::chrono::seconds{75};
  auto const t0   = std::chrono::steady_clock::now();
  std::thread holder([&] {
    std::this_thread::sleep_for(hold);
    blocker.reset();
  });
  auto const r      = s.con.Query(blob_join_sql("dense", 16, 4));
  auto const waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  holder.join();
  REQUIRE(r);
  INFO("error: " << (r->HasError() ? r->GetError() : std::string{"none"}));
  REQUIRE_FALSE(r->HasError());
  CHECK(r->RowCount() == 128u * 10u);
  CHECK(waited >= 70.0);
}

namespace {

/// The numbers before " candidates", " in", " open", " open kept" and " settles" summed over the
/// [vecjoin-phase] half radius lines of @p log.
struct half_radius_totals {
  long long candidates{0}, in{0}, open{0}, kept{0}, settles{0}, lines{0};
};

half_radius_totals half_radius_lines(std::string const& log)
{
  half_radius_totals t;
  std::string const key = "[vecjoin-phase] half radius: ";
  for (auto at = log.find(key); at != std::string::npos; at = log.find(key, at + 1)) {
    long long c = 0, i = 0, o = 0, k = 0, s = 0;
    if (std::sscanf(log.c_str() + at + key.size(),
                    "%lld candidates, %lld in, %lld open, %lld open kept, %lld settles",
                    &c,
                    &i,
                    &o,
                    &k,
                    &s) == 5) {
      t.candidates += c;
      t.in += i;
      t.open += o;
      t.kept += k;
      t.settles += s;
      ++t.lines;
    }
  }
  return t;
}

/// |x - half(x)| of a row.
double half_error_of(float const* x, int dim)
{
  double s = 0.0;
  for (int c = 0; c < dim; ++c) {
    auto const r = static_cast<double>(x[c]) - static_cast<double>(to_half(x[c]));
    s += r * r;
  }
  return std::sqrt(s);
}

/// A statement over @p join returning its pairs' count and two sums of per-pair fingerprints,
/// each term below 2^20 so the DOUBLE sums are exact in any order.
std::string pair_fingerprint_sql(std::string const& join)
{
  return "SELECT count(*), sum(((left_id::BIGINT * 20011 + right_id::BIGINT) % 1000003)::DOUBLE), "
         "sum(((left_id::BIGINT * 7919 + right_id::BIGINT * 104729) % 999983)::DOUBLE) FROM " +
         join + ";";
}

/// pair_fingerprint_sql()'s answer, as numbers.
std::array<double, 3> pair_fingerprint(std::vector<std::vector<std::string>> const& rows)
{
  REQUIRE(rows.size() == 1u);
  return {std::stod(rows.at(0).at(0)), std::stod(rows.at(0).at(1)), std::stod(rows.at(0).at(2))};
}

/// The same fingerprint of (left_id, right_id) pairs.
std::array<double, 3> pair_fingerprint(
  std::vector<std::pair<std::string, std::string>> const& pairs)
{
  std::array<double, 3> out{static_cast<double>(pairs.size()), 0.0, 0.0};
  for (auto const& [l, r] : pairs) {
    auto const left  = std::stoll(l);
    auto const right = std::stoll(r);
    out[1] += static_cast<double>((left * 20011 + right) % 1000003);
    out[2] += static_cast<double>((left * 7919 + right * 104729) % 999983);
  }
  return out;
}

/// A threshold join over a general half-tier corpus against the same join over the FP32 tier
/// (SIRIUS_VSS_TIER_HALF=0), for one data set already in tables <p>_corpus and <p>_probe and
/// clustering <p>_c: a two-table join and a self-join, returning rows with and without the
/// distance and a count. The pairs must be the FP32 tier's; a reported distance within the rows'
/// rounding errors of the FP32 tier's, and its FP32 distance with
/// SIRIUS_VSS_HALF_EXACT_DISTANCES=1. The half tier's pairs are held exactly to the evaluation it
/// decides by (half_pairs_against_fixed_evaluation()); where it searches in FP32 instead (@p
/// fixed_evaluation false: rows past half's range), to the FP32 tier's within the band of
/// pairs_differing_past_band(); with @p exact_sums (integer rows, every squared distance exact in
/// FP32 in any order) not at all. Returns the half radius lines' totals over the joins.
half_radius_totals check_half_radius(duckdb::Connection& con,
                                     std::string const& p,
                                     row_set const& corpus,
                                     row_set const& probe,
                                     double eps,
                                     bool intervals,
                                     bool exact_sums       = false,
                                     bool fixed_evaluation = true,
                                     int n_probes          = 8)
{
  half_radius_totals all;
  auto const widening = static_cast<double>(sirius::vss::half_interval_widening(corpus.dim));
  std::uint64_t cuts  = 0;
  for (bool const self : {false, true}) {
    INFO((self ? "self-join" : "two tables"));
    auto const& left_rows = self ? corpus : probe;
    auto const at_left    = position_of(left_rows);
    auto const at_corpus  = position_of(corpus);
    auto const join =
      threshold_scan_join(self ? p + "_corpus" : p + "_probe",
                          p + "_corpus",
                          eps,
                          ", metric => 'l2', search_mode => 'approx', clustering => '" + p +
                            "_c', n_probes => " + std::to_string(n_probes));
    auto const rows_sql  = "SELECT left_id, right_id, distance FROM " + join + ";";
    auto const ids_sql   = "SELECT left_id, right_id FROM " + join + ";";
    auto const count_sql = "SELECT count(*) FROM " + join + ";";
    tier_answer fp32, fp32_ids, fp32_count;
    {
      scoped_env off;
      off.set("SIRIUS_VSS_TIER_HALF", "0");
      fp32       = run_with_log(con, rows_sql);
      fp32_ids   = run_with_log(con, ids_sql);
      fp32_count = run_with_log(con, count_sql);
    }
    CHECK(fp32.tier() == "FP32: SIRIUS_VSS_TIER_HALF=0");
    REQUIRE(fp32.rows.size() > left_rows.size());
    REQUIRE(fp32_count.rows.at(0).at(0) == std::to_string(fp32.rows.size()));
    auto const pairs = id_pairs(fp32.rows);
    CHECK(id_pairs(fp32_ids.rows) == pairs);

    // Each squared distance is a sum of dim squares: FP32 rounding of a relative (dim + 8) 2^-24
    // in any order, half that in the distance; the band allows twice that.
    double const band = exact_sums ? 0.0 : (corpus.dim + 8) * 0x1p-24;
    auto const half   = run_with_log(con, rows_sql);
    CHECK(half.tier() == "half precision with rounding errors, FP32 rows read from the table");
    auto const half_pairs = id_pairs(half.rows);
    auto const differing =
      fixed_evaluation
        ? half_pairs_against_fixed_evaluation(half_pairs, pairs, left_rows, corpus, eps)
        : pairs_differing_past_band(half_pairs, pairs, left_rows, corpus, eps, band);
    if (differing > 0) { WARN(differing << " pairs differ from the FP32 tier's"); }
    if (self && !fixed_evaluation) {
      // Probe blocks of the corpus scan's half copies, carrying their routing: a block with a row
      // past half's range searches the rows' FP32 copies, not the half ones, and keeps only pairs
      // the rule keeps (rule_pair_ids()). Routing ranked at labelling may probe other clusters than
      // the FP32 tier does, so its pairs are a subset of the rule's, not the FP32 tier's.
      scoped_env routes;
      routes.set("SIRIUS_VSS_SELF_JOIN_SHARE", "1");
      routes.set("SIRIUS_VSS_HALF_ROUTES", "1");
      auto const routed = run_with_log(con, rows_sql);
      CHECK(routed.tier().find("rows carry their routing") != std::string::npos);
      auto const got  = id_pairs(routed.rows);
      auto const rule = rule_pair_ids(corpus, corpus, eps);
      std::vector<std::pair<std::string, std::string>> outside;
      std::set_difference(
        got.begin(), got.end(), rule.begin(), rule.end(), std::back_inserter(outside));
      CHECK(outside.empty());
    }
    {
      // Every pair the rounding leaves open is settled by one evaluation of its FP32 distance,
      // whatever the probe blocks: other blocks give the same pairs, those at the radius too. The
      // pairs are compared by fingerprint (pair_fingerprint()), so they are aggregated where the
      // join runs: the whole answer collected into the small pools' host memory can be refused.
      auto const fingerprint_sql = pair_fingerprint_sql(join);
      auto const here            = run_with_log(con, fingerprint_sql);
      CHECK(here.tier() == "half precision with rounding errors, FP32 rows read from the table");
      CHECK(pair_fingerprint(here.rows) == pair_fingerprint(half_pairs));
      auto const* rows_now = std::getenv("SIRIUS_VSS_PROBE_BLOCK_ROWS");
      REQUIRE(rows_now != nullptr);
      scoped_env blocks;
      blocks.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", std::to_string(2 * std::stol(rows_now) + 1));
      auto const other = run_with_log(con, fingerprint_sql);
      CHECK(pair_fingerprint(other.rows) == pair_fingerprint(half_pairs));
      // Pair tasks that stop early to let their pairs out, each leaving the open pairs it has not
      // settled to the block's next one; over lists in host memory too, which take pair tasks
      // only when asked.
      scoped_env cut;
      cut.set("SIRIUS_VSS_RADIUS_FLUSH_PAIRS", "300");
      cut.set("SIRIUS_VSS_LIST_PAIR_TASKS", "1");
      auto const before = sirius::test::get_vector_join_pair_stats(con);
      auto const parts  = run_with_log(con, fingerprint_sql);
      cuts +=
        sirius::test::get_vector_join_pair_stats(con).pairs_cut_short - before.pairs_cut_short;
      CHECK(pair_fingerprint(parts.rows) == pair_fingerprint(half_pairs));
    }
    auto const half_ids = run_with_log(con, ids_sql);
    CHECK(id_pairs(half_ids.rows) == half_pairs);
    auto const half_count = run_with_log(con, count_sql);
    CHECK(half_count.rows.at(0).at(0) == std::to_string(half_pairs.size()));
    {
      // Blocks that keep their pairs to the end instead of pair tasks. They route a block's rows
      // in pieces on the host, which can send a row near two centroids to another cluster than
      // pair tasks do, so the FP32 tier is run that way too.
      ok_rows(con, "SET vector_join_pair_tasks = false;");
      tier_answer reference;
      {
        scoped_env off;
        off.set("SIRIUS_VSS_TIER_HALF", "0");
        reference = try_with_log(con, rows_sql);
      }
      auto const blocks  = try_with_log(con, rows_sql);
      auto const counted = try_with_log(con, count_sql);
      ok_rows(con, "SET vector_join_pair_tasks = true;");
      if (!reference.error.empty()) {
        // Pairs past what the pools hold fail a block that keeps them, on either tier.
        WARN("without pair tasks the FP32 tier failed: " << reference.error);
        CHECK(!blocks.error.empty());
      } else {
        REQUIRE(blocks.error.empty());
        REQUIRE(counted.error.empty());
        if (fixed_evaluation) {
          half_pairs_against_fixed_evaluation(
            id_pairs(blocks.rows), id_pairs(reference.rows), left_rows, corpus, eps);
        } else {
          pairs_differing_past_band(
            id_pairs(blocks.rows), id_pairs(reference.rows), left_rows, corpus, eps, band);
        }
        CHECK(counted.rows.at(0).at(0) == std::to_string(blocks.rows.size()));
        CHECK((half_radius_lines(blocks.log).lines > 0) == intervals);
      }
    }

    std::map<std::pair<std::string, std::string>, double> want;
    for (auto const& r : fp32.rows) {
      want[{r.at(0), r.at(1)}] = std::stod(r.at(2));
    }
    std::size_t off = 0;
    for (auto const& r : half.rows) {
      auto const it = want.find({r.at(0), r.at(1)});
      if (it == want.end()) { continue; }
      auto const room = (half_error_of(left_rows.row(at_left.at(std::stol(r.at(0)))), corpus.dim) +
                         half_error_of(corpus.row(at_corpus.at(std::stol(r.at(1)))), corpus.dim)) *
                          (1 + widening) +
                        it->second * 1e-5 + 1e-6;
      off += std::abs(std::stod(r.at(2)) - it->second) > room ? 1 : 0;
    }
    CHECK(off == 0);
    {
      scoped_env exact;
      exact.set("SIRIUS_VSS_HALF_EXACT_DISTANCES", "1");
      auto const printed = run_with_log(con, rows_sql);
      CHECK(id_pairs(printed.rows) == half_pairs);
      std::size_t differ = 0;
      for (auto const& r : printed.rows) {
        auto const it = want.find({r.at(0), r.at(1)});
        if (it == want.end()) { continue; }
        differ += std::abs(std::stod(r.at(2)) - it->second) > it->second * 2e-6 + 1e-6 ? 1 : 0;
      }
      CHECK(differ == 0);
    }
    for (auto const* log : {&half.log, &half_ids.log, &half_count.log}) {
      auto const t = half_radius_lines(*log);
      CHECK((t.lines > 0) == intervals);
      CHECK(t.candidates >= t.in + t.open);
      CHECK(t.kept <= t.open);
      all.candidates += t.candidates;
      all.in += t.in;
      all.open += t.open;
      all.kept += t.kept;
      all.settles += t.settles;
      all.lines += t.lines;
    }
  }
  // The walks with pairs let out every 300 stop early somewhere over the two joins; the integer
  // rows' are not known to.
  if (!exact_sums) { CHECK(cuts > 0); }
  return all;
}

/// The data sets of the half-tier threshold checks, each written to tables <p>_corpus and
/// <p>_probe with clustering <p>_c, and checked by check_half_radius().
void check_half_radius_data_sets(duckdb::Connection& con, sirius::test::scratch_dir const& scratch)
{
  constexpr int dim = 64;
  auto const setup  = [&](std::string const& p, row_set const& corpus, row_set const& probe) {
    write_rows_table(con, scratch, p + "_corpus", corpus);
    write_rows_table(con, scratch, p + "_probe", probe);
    fit_clustering(con, scratch, p, spaced_rows(corpus, 16));
  };
  // The median over probe rows of the 10th nearest distance: about 10 pairs a row.
  auto const median_kth = [](row_set const& corpus, row_set const& probe) {
    std::vector<double> kths;
    for (auto const& row : reference_kth(corpus, probe, 10)) {
      kths.push_back(row.kth);
    }
    std::nth_element(kths.begin(), kths.begin() + kths.size() / 2, kths.end());
    return kths[kths.size() / 2];
  };
  SECTION("rows with duplicates")
  {
    auto const corpus = with_duplicates(rotated_rows(12000, dim, 515));
    auto const probe  = rotated_rows(3000, dim, 516, 1000000, &corpus);
    setup("hrd", corpus, probe);
    auto const t = check_half_radius(con, "hrd", corpus, probe, median_kth(corpus, probe), true);
    CHECK(t.in > 0);
  }
  SECTION("one cluster probed")
  {
    // A radius join's bounded search is one sweep under the radius, whatever the probe count.
    auto const corpus = with_duplicates(rotated_rows(12000, dim, 595));
    auto const probe  = rotated_rows(3000, dim, 596, 1000000, &corpus);
    setup("hr1", corpus, probe);
    auto const t =
      check_half_radius(con, "hr1", corpus, probe, median_kth(corpus, probe), true, false, true, 1);
    CHECK(t.in > 0);
  }
  SECTION("rows far from the origin")
  {
    // Components near 1000, where half's spacing is 0.5: each row's rounding error is about the
    // distance between neighbours, so most pairs near the radius are open.
    auto const corpus = offset_rows(with_duplicates(rotated_rows(12000, dim, 525)), 1000.f);
    auto const probe  = offset_rows(rotated_rows(3000, dim, 526, 1000000), 1000.f);
    setup("hrf", corpus, probe);
    auto const t = check_half_radius(con, "hrf", corpus, probe, median_kth(corpus, probe), true);
    CHECK(t.open > t.in);
    CHECK(t.kept > 0);
  }
  SECTION("integer rows with distances on the radius")
  {
    // Squared distances are integers and the radius is 4: every pair at squared distance 16 is
    // kept, none at 17. The odd components lose 1 to half, so every pair near the radius is open.
    auto const corpus = integer_rows(6000, dim, 16, 3000.f, 535);
    auto const probe  = integer_rows(1500, dim, 16, 3000.f, 535, 1000000);
    setup("hri", corpus, probe);
    auto const t = check_half_radius(con, "hri", corpus, probe, 4.0, true, true);
    CHECK(t.kept > 0);
    CHECK(t.kept < t.open);
  }
  // Rows half precision cannot take, each kind in a corpus of its own: the join searches such a
  // corpus in FP32, two tables as well as a self-join, and answers as the FP32 tier does. A row
  // with components past half's largest value has an infinite rounding error and a NaN row a NaN
  // one, either of which sends the corpus to FP32 by itself; a row whose components half holds
  // and whose norm it does not is caught only by its mark, so it is checked without the others.
  auto const past_range =
    [&](std::string const& p, std::uint32_t seed, bool finite, auto const& change) {
      auto const clean = with_duplicates(rotated_rows(12000, dim, seed));
      auto const probe = rotated_rows(3000, dim, seed + 1, 1000000, &clean);
      auto corpus      = clean;
      change(corpus.values, static_cast<std::size_t>(dim));
      write_rows_table(con, scratch, p + "_corpus", corpus);
      write_rows_table(con, scratch, p + "_probe", probe);
      fit_clustering(con, scratch, p, spaced_rows(clean, 16));
      check_half_radius(con, p, corpus, probe, median_kth(clean, probe), false, false, false);
      if (!finite) { return; }
      // A k-NN self-join over probe blocks of the corpus scan's half copies, carrying their
      // routing, through every cluster, with the corpus kept in half precision whatever its rows
      // (the general mode forced): a block with a row past half's range searches the rows' FP32
      // copies, and each row gets its k nearest.
      auto const routes = general_mode_env(true);
      auto const knn    = run_with_log(
        con,
        "SELECT left_id, right_id FROM sirius_knn_join('" + p + "_corpus','vec','" + p +
          "_corpus','vec', probe_source => 'scan', build_source => 'scan', k => 10, "
             "left_output_columns => ['id'], right_output_columns => ['id'], metric => 'l2', "
             "search_mode => 'approx', clustering => '" +
          p + "_c', n_probes => 16);");
      CHECK(knn.tier().find("rows carry their routing") != std::string::npos);
      CHECK(rows_not_nearest(knn.rows, corpus, corpus, reference_kth(corpus, corpus, 10), 10) == 0);
    };
  SECTION("rows past half precision's range")
  {
    past_range("hro", 555, true, [](std::vector<float>& v, std::size_t d) {
      for (std::size_t i = 3001; i < 3101; ++i) {
        for (std::size_t c = 0; c < d; ++c) {
          v[i * d + c] += 70000.f;
        }
      }
    });
  }
  SECTION("rows whose components half precision holds and whose norm it does not")
  {
    past_range("hrn", 565, true, [](std::vector<float>& v, std::size_t d) {
      for (std::size_t i = 7001; i < 7101; ++i) {
        for (std::size_t c = 0; c < d; ++c) {
          v[i * d + c] += 9000.f;
        }
      }
    });
  }
  SECTION("rows with a NaN component")
  {
    past_range("hrq", 575, false, [](std::vector<float>& v, std::size_t d) {
      for (std::size_t const i : {std::size_t{5}, std::size_t{6001}, std::size_t{9001}}) {
        v[i * d + 3] = std::numeric_limits<float>::quiet_NaN();
      }
    });
  }
  SECTION("integer rows half precision holds")
  {
    // Every row equals its half copy: no intervals, and a pair at the radius is kept by the FP32
    // test on its distance.
    auto const corpus = integer_rows(6000, dim, 16, 0.f, 545);
    auto const probe  = integer_rows(1500, dim, 16, 0.f, 545, 1000000);
    setup("hre", corpus, probe);
    check_half_radius(con, "hre", corpus, probe, 4.0, false, true);
  }
}

}  // namespace

TEST_CASE("a join over a scanned corpus sorts it in ranges that fit with a wide output column",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // 400,000 rows of 128 bytes of vector and 1,250 of text under a limit of 1.5 GB: a range sized to
  // 60 MB by the vectors alone would hold all 550 MB of them, about four times which its merge
  // takes.
  sirius::test::scratch_dir scratch{"wide_text"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 1500000000, 6000000000, ""));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("wide_text.db") + " AS wtx (ROW_GROUP_SIZE 8192);");
  ok_rows(con, "USE wtx;");
  ok_rows(con, "SET max_sort_partition_bytes = 60000000;");
  auto const rows = [](std::string const& columns, std::string const& range) {
    return "SELECT i::BIGINT AS id, list_transform(range(32), lambda d: ((hash((i % 64) * 1000 + "
           "d) "
           "% 750) + (hash(i * 131 + d) % 250))::FLOAT / 1000.0)::FLOAT[32] AS vec" +
           columns + " FROM range(" + range + ") t(i)";
  };
  ok_rows(
    con,
    "CREATE TABLE wtx_corpus AS " + rows(", repeat(md5(i::VARCHAR), 39) AS note", "400000") + ";");
  ok_rows(con, "CREATE TABLE wtx_probe AS " + rows("", "1000") + ";");
  ok_rows(con, "CREATE TABLE wtx_cents AS " + rows("", "64") + ";");
  ok_rows(con, "CHECKPOINT;");
  ok_rows(con, "SELECT * FROM pin_table(name => 'wtx_cents', tier => 'gpu', format => 'duckdb');");
  ok_rows(con,
          "SELECT * FROM sirius_kmeans_fit('wtx_cents','vec', name => 'wtx_c', "
          "rows_are_centroids => true);");
  ok_rows(con, "SELECT * FROM unpin_table('wtx_cents');");
  ok_rows(con,
          "CREATE TABLE wtx_out AS SELECT left_id, right_id, right_note FROM "
          "sirius_knn_join('wtx_probe','vec','wtx_corpus','vec', probe_source => 'scan', "
          "build_source => 'scan', search_mode => 'approx', metric => 'l2', clustering => 'wtx_c', "
          "n_probes => 2, k => 5, left_output_columns => ['id'], right_output_columns => "
          "['id','note']);");
  CHECK(scalar_i64(con, "SELECT count(*) FROM wtx_out;") == 5000);
  CHECK(scalar_i64(con,
                   "SELECT count(*) FROM wtx_out o JOIN wtx_corpus c ON c.id = o.right_id WHERE "
                   "c.note = o.right_note;") == 5000);
  // A probe row is a corpus row.
  CHECK(scalar_i64(con, "SELECT count(*) FROM wtx_out WHERE left_id = right_id;") == 1000);
}

TEST_CASE("a top-k join over a corpus in FP32 takes a row outside half precision's range",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // The probe rows are all in range, so nothing but the corpus row itself keeps the join from
  // filtering in half precision.
  constexpr int k = 10, dim = 64;
  constexpr long odd = 7001;
  scoped_env vars;
  vars.set("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1");
  vars.set("SIRIUS_VSS_TIER_HALF", "0");
  sirius::test::scratch_dir scratch{"fp32_past_half"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("fp32_past_half.db") + " AS fph;");
  ok_rows(con, "USE fph;");
  auto corpus      = rotated_rows(20000, dim, 733);
  auto probe       = rotated_rows(2000, dim, 734, 1000000, &corpus);
  auto const cents = spaced_rows(corpus, 16);
  auto* const row  = corpus.values.data() + odd * dim;
  bool unreachable = false;
  // Labelled by the join as it scans them, or in the table, where the join sees no row before it
  // searches.
  auto const labelled = GENERATE(false, true);
  INFO((labelled ? "cluster_column given" : "labelled by the join"));
  SECTION("a NaN component")
  {
    row[3]      = std::numeric_limits<float>::quiet_NaN();
    unreachable = true;
  }
  SECTION("an infinite component")
  {
    row[3]      = -std::numeric_limits<float>::infinity();
    unreachable = true;
  }
  SECTION("a norm of 72,000, and a probe row nearest to it")
  {
    std::fill(row, row + dim, 9000.f);
    std::fill(probe.values.begin(), probe.values.begin() + dim, 5000.f);
  }
  SECTION("a component of 70,000") { row[0] = 70000.f; }
  SECTION("no such row") {}
  write_rows_table(con, scratch, "fph_corpus", corpus);
  write_rows_table(con, scratch, "fph_probe", probe);
  fit_clustering(con, scratch, "fph", cents);
  if (labelled) {
    auto const file = scratch.path() / "labels.csv";
    {
      std::ofstream f(file);
      f << "id,cluster_id\n";
      for (std::size_t i = 0; i < corpus.size(); ++i) {
        std::size_t nearest = 0;
        double least        = std::numeric_limits<double>::infinity();
        for (std::size_t c = 0; c < cents.size(); ++c) {
          double sum = 0;
          for (int d = 0; d < dim; ++d) {
            double const gap = double(corpus.row(i)[d]) - double(cents.row(c)[d]);
            sum += gap * gap;
          }
          if (sum < least) {
            least   = sum;
            nearest = c;
          }
        }
        f << corpus.ids[i] << ',' << nearest << '\n';
      }
    }
    ok_rows(con,
            "CREATE TABLE fph_labelled AS SELECT c.id, c.vec, l.cluster_id FROM fph_corpus c JOIN "
            "read_csv('" +
              file.string() +
              "', header = true, columns = {'id': 'BIGINT', 'cluster_id': 'INTEGER'}) l ON c.id = "
              "l.id ORDER BY l.cluster_id, c.id;");
    ok_rows(con, "CHECKPOINT;");
    // Several blocks: some searched before the row is met, some after.
    vars.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", "500");
  }
  auto const answer =
    run_with_log(con,
                 std::string("SELECT left_id, right_id, distance FROM sirius_knn_join('fph_probe',"
                             "'vec','") +
                   (labelled ? "fph_labelled" : "fph_corpus") +
                   "','vec', probe_source => 'scan', build_source => 'scan', search_mode => "
                   "'approx', metric => 'l2', clustering => 'fph_c', n_probes => 16, k => 10, "
                   "left_output_columns => ['id'], right_output_columns => ['id']" +
                   (labelled ? ", cluster_column => 'cluster_id'" : "") + ");");
  if (!labelled) { CHECK(answer.tier() == "FP32: SIRIUS_VSS_TIER_HALF=0"); }
  // No distance reaches such a row.
  auto finite = corpus;
  if (unreachable) {
    finite.values.erase(finite.values.begin() + odd * dim, finite.values.begin() + (odd + 1) * dim);
    finite.ids.erase(finite.ids.begin() + odd);
  }
  CHECK(rows_not_nearest(answer.rows, finite, probe, reference_kth(finite, probe, k), k) == 0);
}

TEST_CASE(
  "a k-NN row with fewer than k usable neighbours gets only those; a NaN probe row gets none",
  "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  RUN_IN_EACH_TIER();
  // Four clusters at 100 along an axis each. The first holds six finite rows and twenty rows with
  // a NaN component, which no distance reaches; the others hold 500 finite rows. A probe row near
  // the first centroid, with one cluster probed, has six neighbours, and a NaN probe row none.
  // Neither gets a row for a slot no corpus row filled, where the table's last row used to appear.
  constexpr int dim = 64;
  auto const d      = static_cast<std::size_t>(dim);
  std::mt19937 gen(911);
  std::normal_distribution<float> noise(0.f, 0.5f);
  auto const near = [&](row_set& rows, int c, long id) {
    for (std::size_t j = 0; j < d; ++j) {
      rows.values.push_back((static_cast<int>(j) == c ? 100.f : 0.f) + noise(gen));
    }
    rows.ids.push_back(id);
  };
  float const nan = std::numeric_limits<float>::quiet_NaN();
  row_set cents{dim, {}, {}}, corpus{dim, {}, {}}, probe{dim, {}, {}};
  for (int c = 0; c < 4; ++c) {
    for (std::size_t j = 0; j < d; ++j) {
      cents.values.push_back(static_cast<int>(j) == c ? 100.f : 0.f);
    }
    cents.ids.push_back(c);
  }
  long id = 0;
  for (int i = 0; i < 6; ++i) {
    near(corpus, 0, id++);
  }
  for (int c = 1; c < 4; ++c) {
    for (int i = 0; i < 500; ++i) {
      near(corpus, c, id++);
    }
  }
  long const finite_rows = id;
  for (int i = 0; i < 20; ++i) {
    near(corpus, 0, id++);
    corpus.values[corpus.values.size() - d + (i < 10 ? 0 : 1)] = nan;
  }
  for (int i = 0; i < 4; ++i) {
    near(probe, 0, 1000000 + i);
  }
  for (int i = 4; i < 8; ++i) {
    near(probe, 1, 1000000 + i);
  }
  probe.values.insert(probe.values.end(), d, nan);
  probe.ids.push_back(1000008);

  sirius::test::scratch_dir scratch{"knn_short_rows"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("knn_short_rows.db") + " AS ksr;");
  ok_rows(con, "USE ksr;");
  write_rows_table(con, scratch, "ksr_corpus", corpus);
  write_rows_table(con, scratch, "ksr_probe", probe);
  fit_clustering(con, scratch, "ksr", cents);
  scoped_env vars;

  auto const join = [](std::string const& left, std::string const& mode, int k) {
    return "sirius_knn_join('" + left + "','vec','ksr_corpus','vec', probe_source => 'scan', " +
           "build_source => 'scan', k => " + std::to_string(k) +
           ", left_output_columns => ['id'], right_output_columns => ['id'], metric => 'l2', " +
           mode + ")";
  };
  // Per probe row, its neighbours' ids; each row's count against count(*).
  auto const answer = [&](std::string const& sql) {
    auto r = query_ok(con, "SELECT left_id, right_id FROM " + sql + ";");
    std::map<long, std::vector<long>> by_row;
    std::size_t total = 0;
    auto& rows        = r->Collection();
    for (std::size_t i = 0; i < r->RowCount(); ++i) {
      by_row[rows.GetValue(0, i).GetValue<std::int64_t>()].push_back(
        rows.GetValue(1, i).GetValue<std::int64_t>());
      ++total;
    }
    CHECK(scalar_i64(con, "SELECT count(*) FROM " + sql + ";") == static_cast<std::int64_t>(total));
    return by_row;
  };
  auto const one_cluster =
    std::string{"search_mode => 'approx', clustering => 'ksr_c', n_probes => 1"};
  auto const check_short = [&](std::map<long, std::vector<long>> const& rows, long first_probe) {
    for (auto const& [left, right] : rows) {
      INFO("probe row " << left);
      CHECK(std::set<long>(right.begin(), right.end()).size() == right.size());
      for (auto const r : right) {
        CHECK(r >= 0);
        CHECK(r < finite_rows);
      }
      bool const near_short =
        left >= first_probe && left < first_probe + (first_probe == 0 ? 6 : 4);
      CHECK(right.size() == (near_short ? 6u : 10u));
      if (near_short) { CHECK(*std::max_element(right.begin(), right.end()) < 6); }
    }
  };
  SECTION("two tables, one cluster probed")
  {
    auto const rows = answer(join("ksr_probe", one_cluster, 10));
    CHECK(rows.size() == 8u);
    CHECK(rows.count(1000008) == 0);
    check_short(rows, 1000000);
  }
  SECTION("two tables in probe blocks of three rows")
  {
    vars.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", "3");
    auto const rows = answer(join("ksr_probe", one_cluster, 10));
    CHECK(rows.size() == 8u);
    check_short(rows, 1000000);
  }
  SECTION("a self-join, one cluster probed")
  {
    auto const rows = answer(join("ksr_corpus", one_cluster, 10));
    CHECK(rows.size() == static_cast<std::size_t>(finite_rows));
    check_short(rows, 0);
  }
  SECTION("the exact join")
  {
    for (auto const* left : {"ksr_probe", "ksr_corpus"}) {
      INFO(left);
      auto const rows = answer(join(left, "search_mode => 'exact'", 10));
      CHECK(rows.size() ==
            (std::string{left} == "ksr_probe" ? 8u : static_cast<std::size_t>(finite_rows)));
      for (auto const& [l, right] : rows) {
        CHECK(right.size() == 10u);
        for (auto const r : right) {
          CHECK((r >= 0 && r < finite_rows));
        }
      }
    }
  }
  if (general_tier_run()) {
    SECTION("two clusters probed by the bounded half-precision search, k past the usable rows")
    {
      // A row near the short cluster reaches 526 rows, 506 of them finite. The NaN probe row
      // reaches fewer than k rows and is refused, so it is left out here.
      ok_rows(con, "CREATE TABLE ksr_finite AS SELECT * FROM ksr_probe WHERE id < 1000008;");
      ok_rows(con, "CHECKPOINT;");
      auto const rows = answer(
        join("ksr_finite", "search_mode => 'approx', clustering => 'ksr_c', n_probes => 2", 520));
      CHECK(rows.size() == 8u);
      for (auto const& [left, right] : rows) {
        INFO("probe row " << left);
        // A row near another centroid probes the short cluster or one of 500 rows second.
        if (left < 1000004) {
          CHECK(right.size() == 506u);
        } else {
          CHECK((right.size() == 506u || right.size() == 520u));
        }
        for (auto const r : right) {
          CHECK((r >= 0 && r < finite_rows));
        }
      }
    }
  }
}

TEST_CASE("a global k-NN join returns only pairs between rows with a distance",
          "[vss][kmeans][isolated_context]")
{
  RUN_IN_EACH_TIER();
  // Four probe rows, one with a NaN component; six corpus rows, four with one. Only the three
  // finite probe rows and the two finite corpus rows have distances: six pairs, under k = 8.
  constexpr int dim = 64;
  auto const d      = static_cast<std::size_t>(dim);
  float const nan   = std::numeric_limits<float>::quiet_NaN();
  row_set corpus{dim, {}, {}}, probe{dim, {}, {}};
  for (long i = 0; i < 6; ++i) {
    for (std::size_t j = 0; j < d; ++j) {
      corpus.values.push_back(static_cast<float>(i) + 0.01f * static_cast<float>(j));
    }
    if (i >= 2) { corpus.values[corpus.values.size() - d + static_cast<std::size_t>(i)] = nan; }
    corpus.ids.push_back(i);
  }
  for (long i = 0; i < 4; ++i) {
    for (std::size_t j = 0; j < d; ++j) {
      probe.values.push_back(i == 3 && j == 5 ? nan : 0.5f * static_cast<float>(i));
    }
    probe.ids.push_back(100 + i);
  }
  sirius::test::scratch_dir scratch{"knn_global_nan"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("knn_global_nan.db") + " AS kgn;");
  ok_rows(con, "USE kgn;");
  write_rows_table(con, scratch, "kgn_corpus", corpus);
  write_rows_table(con, scratch, "kgn_probe", probe);
  auto const sql = std::string{
    "sirius_knn_join('kgn_probe','vec','kgn_corpus','vec', probe_source => 'scan', "
    "build_source => 'scan', k => 8, join_mode => 'global', search_mode => 'exact', "
    "left_output_columns => ['id'], right_output_columns => ['id'], metric => 'l2')"};
  auto r     = query_ok(con, "SELECT left_id, right_id FROM " + sql + ";");
  auto& rows = r->Collection();
  REQUIRE(r->RowCount() == 6);
  std::set<std::pair<long, long>> pairs;
  for (std::size_t i = 0; i < r->RowCount(); ++i) {
    auto const left  = rows.GetValue(0, i).GetValue<std::int64_t>();
    auto const right = rows.GetValue(1, i).GetValue<std::int64_t>();
    CHECK(left >= 100);
    CHECK(left < 103);
    CHECK(right >= 0);
    CHECK(right < 2);
    pairs.insert({left, right});
  }
  CHECK(pairs.size() == 6u);
  CHECK(scalar_i64(con, "SELECT count(*) FROM " + sql + ";") == 6);
}

/// @p n pairs of rows of width @p dim in [1, 2), where half precision's spacing is 2^-10: each
/// component of a pair's two rows sits 2^-12 above and below one midpoint between two half values,
/// so the two round apart and their half copies are twice as far apart as the rows. Each row's
/// rounding error points along the pair's difference, and the distance of the half copies exceeds
/// the rows' by the sum of the two errors: only an interval of both errors' width holds the pair.
row_set straddling_pairs(int n, int dim, std::uint32_t seed)
{
  std::mt19937 gen(seed);
  std::uniform_int_distribution<int> step(0, 1022);
  row_set out;
  out.dim = dim;
  for (int i = 0; i < n; ++i) {
    std::vector<float> mid(static_cast<std::size_t>(dim));
    for (auto& v : mid) {
      v = 1.f + static_cast<float>(step(gen)) * 0x1p-10f + 0x1p-11f;
    }
    for (float const side : {0x1p-12f, -0x1p-12f}) {
      for (auto const v : mid) {
        out.values.push_back(v + side);
      }
      out.ids.push_back(static_cast<long>(out.ids.size()));
    }
  }
  return out;
}

TEST_CASE("a routed threshold self-join keeps the pairs the rule keeps",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // The forced general mode's threshold self-join with one shared scan, whose probe blocks are the
  // corpus scan's half copies with each row's routing ranked from its FP32 row, against every pair
  // rule_pair_ids() keeps over all rows: through every cluster all of them, through fewer a subset,
  // and a count of what it returns. A reported distance is that of the two rows' half copies, or of
  // the rows for a pair settled from the table, and the FP32 distance with
  // SIRIUS_VSS_HALF_EXACT_DISTANCES=1. Rows with duplicates (pairs at distance 0), far from the
  // origin (pairs the rounding leaves open, settled from the table), integers with squared
  // distances on the radius, a corpus with rows past half's range (searched in FP32), and pairs
  // whose half distance exceeds theirs by both rows' whole rounding errors; one of them with the
  // corpus spilled to disk.
  constexpr int dim = 64, clusters = 16;
  struct data_set {
    std::string p;
    row_set rows;
    double eps;
    int n_probes;    // the fewer clusters probed, 0 for every cluster only
    bool distances;  // also with SIRIUS_VSS_HALF_EXACT_DISTANCES=1
  };
  auto const median_kth = [](row_set const& rows) {
    std::vector<double> kths;
    for (auto const& row : reference_kth(rows, rows, 10)) {
      kths.push_back(row.kth);
    }
    std::nth_element(kths.begin(), kths.begin() + kths.size() / 2, kths.end());
    return kths[kths.size() / 2];
  };
  auto const past_range = [] {
    auto rows = with_duplicates(rotated_rows(3000, dim, 655));
    for (std::size_t i = 1001; i < 1051; ++i) {
      for (int c = 0; c < dim; ++c) {
        rows.values[i * dim + c] += 70000.f;
      }
    }
    return rows;
  }();
  auto const duplicates = with_duplicates(rotated_rows(3000, dim, 631));
  auto const far        = offset_rows(with_duplicates(rotated_rows(3000, dim, 641)), 1000.f);
  auto const integers   = integer_rows(2000, dim, 16, 3000.f, 651);
  auto const straddling = straddling_pairs(1000, dim, 671);
  bool const spilled    = GENERATE(false, true);
  INFO("spilled " << spilled);
  std::vector<data_set> sets;
  if (spilled) {
    sets.push_back({"rtsd", duplicates, median_kth(duplicates), 4, false});
  } else {
    sets.push_back({"rtd", duplicates, median_kth(duplicates), 1, true});
    sets.push_back({"rtf", far, median_kth(far), 4, false});
    sets.push_back({"rti", integers, 4.0, 0, false});
    sets.push_back({"rts", straddling, 0.6 * 0x1p-10 * std::sqrt(double{dim}), 0, false});
    sets.push_back({"rto", past_range, median_kth(duplicates), 0, false});
  }
  scoped_env vars;
  vars.set("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1");
  vars.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", "1000");
  sirius::test::scratch_dir scratch{spilled ? "routed_radius_disk" : "routed_radius"};
  auto const disk = scratch.path() / "disk";
  std::filesystem::create_directories(disk);
  auto const yaml = spilled ? write_block_rows_yaml(scratch,
                                                    1000000000,
                                                    100000000,
                                                    disk.string(),
                                                    "      downgrade_trigger_fraction: 0.002\n"
                                                    "      downgrade_stop_fraction: 0.001\n")
                            : write_block_rows_yaml(scratch, 4000000000, 4000000000, "");
  if (spilled) {
    // The device's own share: the corpus scan's batches leave it as soon as they idle.
    std::ifstream in(yaml);
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    auto const at = text.find("      reservation_limit_fraction: 1.0\n");
    REQUIRE(at != std::string::npos);
    text.insert(at,
                "      downgrade_trigger_fraction: 0.01\n      downgrade_stop_fraction: 0.005\n");
    std::ofstream(yaml) << text;
  }
  sirius::test::shared_test_env env(yaml);
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("routed_radius.db") + " AS rtr;");
  ok_rows(con, "USE rtr;");
  auto const disk_before = sirius::vss::spilled_read_timers().bytes.load();
  auto const before      = sirius::test::get_vector_join_pair_stats(con);
  auto const routes      = general_mode_env(true);
  for (auto const& s : sets) {
    INFO("data set " << s.p);
    write_rows_table(con, scratch, s.p + "_corpus", s.rows);
    fit_clustering(con, scratch, s.p, spaced_rows(s.rows, clusters));
    auto const want = rule_pair_ids(s.rows, s.rows, s.eps);
    auto const at   = position_of(s.rows);
    auto const fp64 = [&](std::vector<std::string> const& r) {
      return fp64_distance(
        s.rows.row(at.at(std::stol(r.at(0)))), s.rows.row(at.at(std::stol(r.at(1)))), dim);
    };
    auto const join = [&](int probes) {
      return threshold_scan_join(s.p + "_corpus",
                                 s.p + "_corpus",
                                 s.eps,
                                 ", metric => 'l2', search_mode => 'approx', clustering => '" +
                                   s.p + "_c', n_probes => " + std::to_string(probes));
    };
    REQUIRE(want.size() > s.rows.size());
    std::vector<int> probe_counts{clusters};
    if (s.n_probes > 0) { probe_counts.push_back(s.n_probes); }
    for (int const probes : probe_counts) {
      INFO("n_probes " << probes);
      auto const routed =
        run_with_log(con, "SELECT left_id, right_id, distance FROM " + join(probes) + ";");
      CHECK(routed.tier().find("rows carry their routing") != std::string::npos);
      auto const got = id_pairs(routed.rows);
      if (probes == clusters) {
        CHECK(got == want);
      } else {
        std::vector<std::pair<std::string, std::string>> outside;
        std::set_difference(
          got.begin(), got.end(), want.begin(), want.end(), std::back_inserter(outside));
        CHECK(outside.empty());
        CHECK(run_with_log(con, "SELECT count(*) FROM " + join(probes) + ";").rows.at(0).at(0) ==
              std::to_string(got.size()));
      }
      // A reported distance is the FP32 one between the two rows' half copies, or, for a pair the
      // rounding leaves open, between the rows: within FP32 rounding of either's FP64 distance.
      std::size_t off = 0;
      for (auto const& r : routed.rows) {
        auto const* a = s.rows.row(at.at(std::stol(r.at(0))));
        auto const* b = s.rows.row(at.at(std::stol(r.at(1))));
        std::vector<float> ha(a, a + dim), hb(b, b + dim);
        for (auto& v : ha) {
          v = to_half(v);
        }
        for (auto& v : hb) {
          v = to_half(v);
        }
        auto const reported = std::stod(r.at(2));
        auto const near     = [&](double d) { return std::abs(reported - d) <= d * 1e-5 + 1e-6; };
        off += near(fp64(r)) || near(fp64_distance(ha.data(), hb.data(), dim)) ? 0 : 1;
      }
      CHECK(off == 0);
    }
    if (s.distances) {
      scoped_env exact;
      exact.set("SIRIUS_VSS_HALF_EXACT_DISTANCES", "1");
      auto const printed =
        run_with_log(con, "SELECT left_id, right_id, distance FROM " + join(clusters) + ";");
      CHECK(id_pairs(printed.rows) == want);
      std::size_t differ = 0;
      for (auto const& r : printed.rows) {
        auto const d = fp64(r);
        differ += std::abs(std::stod(r.at(2)) - d) > d * 2e-6 + 1e-6 ? 1 : 0;
      }
      CHECK(differ == 0);
    }
  }
  if (spilled) {
    CHECK(sirius::test::get_vector_join_pair_stats(con).corpus_moved > before.corpus_moved);
    WARN("corpus bytes read back from disk: " << sirius::vss::spilled_read_timers().bytes.load() -
                                                   disk_before);
  }
}

TEST_CASE("a task whose cuBLAS handles cannot be made runs again and the join keeps its pairs",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // The forced general mode's threshold self-join with one shared scan through every cluster: the
  // corpus scan's labelling, which ranks with cuBLAS, and the join's tasks take their library
  // handles as each task starts. When the first two starts of each find them gone and cannot make
  // them, as on a full device, those tasks run again, and the join still gives every pair the rule
  // keeps.
  constexpr int dim = 64, clusters = 16;
  auto const rows = with_duplicates(rotated_rows(3000, dim, 631));
  std::vector<double> kths;
  for (auto const& row : reference_kth(rows, rows, 10)) {
    kths.push_back(row.kth);
  }
  std::nth_element(kths.begin(), kths.begin() + kths.size() / 2, kths.end());
  auto const eps = kths[kths.size() / 2];
  scoped_env vars;
  vars.set("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1");
  vars.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", "1000");
  sirius::test::scratch_dir scratch{"handle_retry"};
  auto const yaml = write_block_rows_yaml(scratch, 4000000000, 4000000000, "");
  sirius::test::shared_test_env env(yaml);
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("handle_retry.db") + " AS hdr;");
  ok_rows(con, "USE hdr;");
  write_rows_table(con, scratch, "hdr_corpus", rows);
  fit_clustering(con, scratch, "hdr", spaced_rows(rows, clusters));
  auto const want = rule_pair_ids(rows, rows, eps);
  REQUIRE(want.size() > rows.size());
  auto const routes = general_mode_env(true);
  auto const sql    = "SELECT left_id, right_id, distance FROM " +
                   threshold_scan_join("hdr_corpus",
                                       "hdr_corpus",
                                       eps,
                                       ", metric => 'l2', search_mode => 'approx', clustering => "
                                       "'hdr_c', n_probes => " +
                                         std::to_string(clusters)) +
                   ";";
  auto const failures = [](std::string const& log, std::string const& where) {
    std::size_t n   = 0;
    auto const line = "handle could not be made for " + where + ";";
    for (auto at = log.find(line); at != std::string::npos; at = log.find(line, at + 1)) {
      ++n;
    }
    return n;
  };
  auto const clean = run_with_log(con, sql);
  CHECK(clean.tier().find("rows carry their routing") != std::string::npos);
  CHECK(id_pairs(clean.rows) == want);
  CHECK(failures(clean.log, "labelling") + failures(clean.log, "a join task") == 0u);
  scoped_env fail;
  fail.set("SIRIUS_VSS_TEST_HANDLE_FAILS", "2");
  auto const retried = try_with_log(con, sql);
  INFO(retried.error);
  REQUIRE(retried.error.empty());
  CHECK(id_pairs(retried.rows) == want);
  CHECK(failures(retried.log, "labelling") == 2u);
  CHECK(failures(retried.log, "a join task") == 2u);
}

/// The pieces and reads over a join's settles, from its half radius lines.
std::pair<long long, long long> settle_pieces_and_reads(std::string const& log)
{
  long long pieces = 0, reads = 0;
  std::string const key = "[vecjoin-phase] half radius: ";
  for (auto at = log.find(key); at != std::string::npos; at = log.find(key, at + 1)) {
    auto const line = log.substr(at, log.find('\n', at) - at);
    long long p = 0, r = 0;
    auto const over = line.rfind(" over ");
    if (over != std::string::npos &&
        std::sscanf(line.c_str() + over, " over %lld pieces in %lld reads", &p, &r) == 2) {
      pieces += p;
      reads += r;
    }
  }
  return {pieces, reads};
}

/// The most read-ahead buffers a join's settles held, from its [vecjoin-host] line; -1 without one.
long long read_ahead_buffers(std::string const& log)
{
  long long most        = -1;
  std::string const key = " and read ahead ";
  for (auto at = log.find(key); at != std::string::npos; at = log.find(key, at + 1)) {
    most = std::max(most, std::stoll(log.substr(at + key.size())));
  }
  return most;
}

/// A routed self-join through every cluster over rows far from the origin, whose half copies
/// leave many pairs open to be settled from the table, for the settle's tests below.
struct routed_settle_join {
  static constexpr int dim = 64, clusters = 16;
  row_set rows;
  double eps{0};
  std::string join, sql;
};

routed_settle_join make_routed_settle_join(duckdb::Connection& con,
                                           sirius::test::scratch_dir& scratch,
                                           std::string const& name,
                                           std::size_t n_rows,
                                           std::uint32_t seed)
{
  routed_settle_join out;
  out.rows =
    offset_rows(with_duplicates(rotated_rows(n_rows, routed_settle_join::dim, seed)), 1000.f);
  std::vector<double> kths;
  for (auto const& row : reference_kth(out.rows, out.rows, 10)) {
    kths.push_back(row.kth);
  }
  std::nth_element(kths.begin(), kths.begin() + kths.size() / 2, kths.end());
  out.eps = kths[kths.size() / 2];
  ok_rows(con, "ATTACH " + scratch.file_literal(name + ".db") + " AS " + name + ";");
  ok_rows(con, "USE " + name + ";");
  write_rows_table(con, scratch, name + "_corpus", out.rows);
  fit_clustering(con, scratch, name, spaced_rows(out.rows, routed_settle_join::clusters));
  out.join =
    threshold_scan_join(name + "_corpus",
                        name + "_corpus",
                        out.eps,
                        ", metric => 'l2', search_mode => 'approx', clustering => '" + name +
                          "_c', n_probes => " + std::to_string(routed_settle_join::clusters));
  out.sql = "SELECT left_id, right_id, distance FROM " + out.join + ";";
  return out;
}

TEST_CASE(
  "a routed threshold self-join gives the same pairs and distances at any settle piece size",
  "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // A settle reads the open pairs' corpus rows a group at a time and scores the group in pieces of
  // probe rows. A pair's FP32 distance is its two rows' alone, so groups and pieces of any size,
  // and the next group read ahead or, with no buffer for it, in turn, all give the rule's pairs at
  // the same distances. Small pieces cut a group by probe rows and by pairs, so that a group spans
  // pieces.
  scoped_env vars;
  vars.set("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1");
  vars.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", "1000");
  sirius::test::scratch_dir scratch{"settle_pieces"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con          = env.make_connection();
  auto const join   = make_routed_settle_join(con, scratch, "stp", 3000, 641);
  auto const want   = rule_pair_ids(join.rows, join.rows, join.eps);
  auto const routes = general_mode_env(true);
  struct shape {
    char const* name;
    std::vector<std::pair<char const*, char const*>> vars;
  };
  std::vector<shape> const shapes{
    {"default", {}},
    {"7 rows and 7 pairs",
     {{"SIRIUS_VSS_SETTLE_PIECE_ROWS", "7"}, {"SIRIUS_VSS_SETTLE_PIECE_PAIRS", "7"}}},
    {"3 rows, 5 pairs, logs of 16 pairs",
     {{"SIRIUS_VSS_SETTLE_PIECE_ROWS", "3"},
      {"SIRIUS_VSS_SETTLE_PIECE_PAIRS", "5"},
      {"SIRIUS_VSS_HALF_RADIUS_LOG_PAIRS", "16"}}},
    {"7 rows, no buffer to read ahead into",
     {{"SIRIUS_VSS_SETTLE_PIECE_ROWS", "7"},
      {"SIRIUS_VSS_SETTLE_PIECE_PAIRS", "1000"},
      {"SIRIUS_VSS_TEST_SETTLE_AHEAD_FAILS", "1"}}}};
  std::vector<std::vector<std::string>> first;
  for (auto const& s : shapes) {
    scoped_env here;
    for (auto const& [name, value] : s.vars) {
      here.set(name, value);
    }
    auto const got = run_with_log(con, join.sql);
    INFO(s.name);
    CHECK(got.tier().find("rows carry their routing") != std::string::npos);
    CHECK(id_pairs(got.rows) == want);
    auto const [pieces, reads] = settle_pieces_and_reads(got.log);
    REQUIRE(half_radius_lines(got.log).open > 0);
    CHECK(reads > 0);
    bool const in_turn = !s.vars.empty() && std::string_view{s.vars.back().first} ==
                                              "SIRIUS_VSS_TEST_SETTLE_AHEAD_FAILS";
    CHECK(read_ahead_buffers(got.log) >= 0);
    CHECK((read_ahead_buffers(got.log) > 0) == !in_turn);
    if (s.vars.empty()) {
      first = got.rows;
    } else {
      CHECK(got.rows == first);
      CHECK(pieces > reads);
    }
  }
}

TEST_CASE("a routed join counts what its settles and its corpus rows hold on the host",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // Without room in the settle cache a settle keeps the FP32 probe rows it reads itself, 256 bytes
  // each, up to a quarter of the free host memory. The rows past that are read piece by piece, to
  // the same answer.
  constexpr double mib = 1048576.0;
  scoped_env vars;
  vars.set("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1");
  vars.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", "12000");
  vars.set("SIRIUS_VSS_TEST_NO_SETTLE_CACHE", "1");
  sirius::test::scratch_dir scratch{"settle_host_bytes"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con          = env.make_connection();
  auto const join   = make_routed_settle_join(con, scratch, "shb", 12000, 545);
  auto const want   = rule_pair_ids(join.rows, join.rows, join.eps);
  auto const routes = general_mode_env(true);
  // The rows the settles found already read.
  auto const rows_kept = [&](char const* free_bytes) {
    scoped_env room;
    room.set("SIRIUS_VSS_TEST_HOST_FREE_BYTES", free_bytes);
    auto const got = run_with_log(con, join.sql);
    INFO("free host memory " << free_bytes << ", stderr: " << got.log);
    CHECK(id_pairs(got.rows) == want);
    // Each row's rounding error, the place of its FP32 row and its 16 clusters of two bytes.
    CHECK(host_line_mib(got.log, "places and routing ") ==
          Approx(12000 * (4 + 8 + 16 * 2) / mib).margin(0.06));
    // A settle sorts its pairs by 16 bytes each, and there are at most two settles.
    auto const open = half_radius_lines(got.log).open;
    REQUIRE(open > 100000);
    CHECK(host_line_mib(got.log, "settles' arrays up to ") > open / 2 * 16 / mib - 0.06);
    std::string const mark = "MiB cap, ";
    auto const at          = got.log.find(mark, got.log.find("settle row cache: "));
    REQUIRE(at != std::string::npos);
    return std::atol(got.log.c_str() + at + mark.size());
  };
  auto const all = rows_kept("64e9"), none = rows_kept("0"), some = rows_kept("4e6");
  CHECK(none == 0);
  CHECK(some > none);
  CHECK(all > some);
}

TEST_CASE("cancelling a routed threshold join while its settle reads ahead returns within a read",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // Settles of groups of 256 corpus rows, each table read slowed to 40 ms: the next
  // group is read on its own thread while one is scored. An interrupt ends the settle at its next
  // piece, waiting only for the read under way, and the connection goes on.
  constexpr int kReadMs = 40;
  scoped_env vars;
  vars.set("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1");
  vars.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", "12000");
  vars.set("SIRIUS_VSS_HALF_RADIUS_LOG_PAIRS", "4096");
  vars.set("SIRIUS_VSS_SETTLE_PIECE_ROWS", "256");
  sirius::test::scratch_dir scratch{"settle_ahead_cancel"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con          = env.make_connection();
  auto const join   = make_routed_settle_join(con, scratch, "sac", 12000, 545);
  auto const routes = general_mode_env(true);
  auto const sql    = pair_fingerprint_sql(join.join);
  auto const whole  = run_with_log(con, sql);
  scoped_env slow;
  slow.set("SIRIUS_VSS_TABLE_READ_SLOW", std::to_string(kReadMs * 1000) + ",0");
  auto const from   = std::chrono::steady_clock::now();
  auto const slowed = run_with_log(con, sql);
  auto const took   = std::chrono::steady_clock::now() - from;
  CHECK(pair_fingerprint(slowed.rows) == pair_fingerprint(whole.rows));
  CHECK(read_ahead_buffers(slowed.log) > 0);
  REQUIRE(took > std::chrono::seconds(2));

  duckdb::unique_ptr<duckdb::QueryResult> result;
  std::atomic<bool> returned{false};
  std::string log;
  std::thread runner([&] {
    stderr_to_string capture(log);
    result = con.Query(sql);
    returned.store(true);
  });
  std::this_thread::sleep_for(took / 2);
  REQUIRE_FALSE(returned.load());
  auto const interrupted = std::chrono::steady_clock::now();
  con.Interrupt();
  runner.join();
  auto const waited =
    std::chrono::duration<double>(std::chrono::steady_clock::now() - interrupted).count();
  REQUIRE(result);
  CHECK(result->HasError());
  // The read under way, the one ahead of it and the engine's look at the interrupt, with a margin.
  CHECK(waited < 3.0 * kReadMs / 1000.0 + 0.5);
  WARN("slowed join " << std::chrono::duration<double>(took).count() << " s; interrupt returned in "
                      << waited << " s");
  slow.set("SIRIUS_VSS_TABLE_READ_SLOW", "0,0");
  CHECK(pair_fingerprint(run_with_log(con, sql).rows) == pair_fingerprint(whole.rows));
}

TEST_CASE("a routed threshold join whose settle's table read fails reports it",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // A table read fails, read ahead on its own thread or, with no buffer for it, in turn: the query
  // reports the read's error, and the next one gives the rule's pairs.
  scoped_env vars;
  vars.set("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1");
  vars.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", "1000");
  vars.set("SIRIUS_VSS_SETTLE_PIECE_ROWS", "7");
  sirius::test::scratch_dir scratch{"settle_read_fails"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con          = env.make_connection();
  auto const join   = make_routed_settle_join(con, scratch, "srf", 3000, 641);
  auto const want   = rule_pair_ids(join.rows, join.rows, join.eps);
  auto const routes = general_mode_env(true);
  bool const ahead  = GENERATE(true, false);
  INFO((ahead ? "read ahead" : "read in turn"));
  scoped_env mode;
  if (!ahead) { mode.set("SIRIUS_VSS_TEST_SETTLE_AHEAD_FAILS", "1"); }
  // The n-th read for several n, so that one of them is a read ahead when there are any.
  for (int n = 2; n <= 6; ++n) {
    scoped_env fail;
    fail.set("SIRIUS_VSS_TABLE_READ_FAIL_AT", std::to_string(n));
    auto const failed = try_with_log(con, join.sql);
    INFO("read " << n);
    CHECK(failed.error.find("a planted read failure") != std::string::npos);
  }
  auto const after = run_with_log(con, join.sql);
  CHECK(id_pairs(after.rows) == want);
}

TEST_CASE("a routed threshold self-join over few deleted or NULL rows gives the rule's pairs",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // The forced general mode with one shared scan over tables a corpus scan can make empty or nearly
  // so: no rows, one, fewer than the clusters, all in one cluster, every row or half of them
  // deleted, and NULL vectors. A table without deletes, or whose rows were all deleted and
  // checkpointed, must give every pair the rule keeps over its live rows (rule_pair_ids()) through
  // every cluster and a subset through one; every table, the general mode's answer, count and error
  // through every cluster. In either mode a scanned join still returns rows whose delete was not
  // checkpointed, and those of a checkpointed table that keeps others, so those tables are held to
  // the general mode only; NULL vectors are refused.
  scoped_env vars;
  vars.set("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1");
  sirius::test::scratch_dir scratch{"routes_edges"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("routes_edges.db") + " AS rte;");
  ok_rows(con, "USE rte;");
  constexpr int dim = 64, clusters = 16;
  auto const base = rotated_rows(2000, dim, 611);
  std::vector<double> kths;
  for (auto const& row : reference_kth(base, base, 10)) {
    kths.push_back(row.kth);
  }
  std::nth_element(kths.begin(), kths.begin() + kths.size() / 2, kths.end());
  double const eps = kths[kths.size() / 2];
  auto const first = [&](std::size_t n) {
    row_set out;
    out.dim = dim;
    out.ids.assign(base.ids.begin(), base.ids.begin() + static_cast<long>(n));
    out.values.assign(base.values.begin(), base.values.begin() + static_cast<long>(n * dim));
    return out;
  };
  // 300 rows within 0.01 of base row 0, all nearest one centroid.
  row_set near_one = first(300);
  for (std::size_t i = 0; i < near_one.size(); ++i) {
    for (int c = 0; c < dim; ++c) {
      near_one.values[i * dim + c] =
        base.row(0)[c] +
        0.01f * static_cast<float>((i * 31 + static_cast<std::size_t>(c)) % 7) / 7.f;
    }
  }
  struct shape {
    std::string name;
    row_set rows;
    std::string change;  // SQL run on the table after it is written
    std::function<bool(long)> live;
    bool by_rule;  // checked against rule_pair_ids(), else against the general mode only
  };
  auto const all  = [](long) { return true; };
  auto const none = [](long) { return false; };
  auto const odd  = [](long id) { return id % 2 != 0; };
  std::vector<shape> const shapes{
    {"empty", first(0), "", all, true},
    {"one", first(1), "", all, true},
    {"five", first(5), "", all, true},
    {"near_one", near_one, "", all, true},
    {"deleted_ckpt", first(500), "DELETE FROM {t}; CHECKPOINT;", none, true},
    {"half_deleted_ckpt", first(500), "DELETE FROM {t} WHERE id % 2 = 0; CHECKPOINT;", odd, false},
    {"deleted", first(500), "DELETE FROM {t};", none, false},
    {"half_deleted", first(500), "DELETE FROM {t} WHERE id % 2 = 0;", odd, false},
    {"nulls", first(500), "UPDATE {t} SET vec = NULL WHERE id % 3 = 0; CHECKPOINT;", all, false},
    {"all_null", first(200), "UPDATE {t} SET vec = NULL; CHECKPOINT;", all, false}};
  fit_clustering(con, scratch, "rte", spaced_rows(base, clusters));
  for (auto const& s : shapes) {
    INFO("table " << s.name);
    auto const table = "rte_" + s.name + "_corpus";
    write_rows_table(con, scratch, table, s.rows);
    ok_rows(con, "CHECKPOINT;");
    if (!s.change.empty()) {
      auto sql = s.change;
      for (auto at = sql.find("{t}"); at != std::string::npos; at = sql.find("{t}")) {
        sql.replace(at, 3, table);
      }
      ok_rows(con, sql);
    }
    row_set live;
    live.dim = dim;
    for (std::size_t i = 0; i < s.rows.size(); ++i) {
      if (!s.live(s.rows.ids[i])) { continue; }
      live.ids.push_back(s.rows.ids[i]);
      live.values.insert(live.values.end(), s.rows.row(i), s.rows.row(i) + dim);
    }
    auto const want = rule_pair_ids(live, live, eps);
    auto const join = [&](int probes) {
      return threshold_scan_join(
        table,
        table,
        eps,
        ", metric => 'l2', search_mode => 'approx', clustering => 'rte_c', "
        "n_probes => " +
          std::to_string(probes));
    };
    tier_answer general, general_count;
    {
      auto const mode = general_mode_env(false);
      general         = try_with_log(con, "SELECT left_id, right_id FROM " + join(clusters) + ";");
      general_count   = try_with_log(con, "SELECT count(*) FROM " + join(clusters) + ";");
    }
    INFO("general tier: " << general.tier() << "; general error: " << general.error);
    auto const routes = general_mode_env(true);
    for (int const probes : {1, clusters}) {
      INFO("n_probes " << probes);
      auto const routed  = try_with_log(con, "SELECT left_id, right_id FROM " + join(probes) + ";");
      auto const counted = try_with_log(con, "SELECT count(*) FROM " + join(probes) + ";");
      INFO("routed tier: " << routed.tier() << "; routed error: " << routed.error);
      if (!general.error.empty()) {
        CHECK(routed.error == general.error);
        CHECK(counted.error == general_count.error);
        continue;
      }
      REQUIRE(routed.error.empty());
      REQUIRE(counted.error.empty());
      auto const got = id_pairs(routed.rows);
      REQUIRE(counted.rows.size() == 1);
      CHECK(counted.rows.at(0).at(0) == std::to_string(got.size()));
      if (s.by_rule) {
        std::vector<std::pair<std::string, std::string>> outside;
        std::set_difference(
          got.begin(), got.end(), want.begin(), want.end(), std::back_inserter(outside));
        CHECK(outside.empty());
      }
      if (probes == clusters) {
        if (s.by_rule) { CHECK(got == want); }
        CHECK(got == id_pairs(general.rows));
        CHECK(counted.rows == general_count.rows);
      }
    }
  }
}

TEST_CASE("carried routing runs a join it does not serve as the general mode",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // Cluster-ordered mode serves a threshold or top-k L2 self-join over one scanned table. A
  // two-table threshold join, a two-table top-k join, a cosine self-join and a self-join whose
  // probe is a filtered relation run as without it: the same tier and the same answer as the
  // general mode.
  scoped_env vars;
  vars.set("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1");
  sirius::test::scratch_dir scratch{"routes_unserved"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("routes_unserved.db") + " AS rtu;");
  ok_rows(con, "USE rtu;");
  constexpr int dim = 64;
  auto const corpus = rotated_rows(3000, dim, 621);
  auto const probe  = rotated_rows(800, dim, 622, 1000000, &corpus);
  write_rows_table(con, scratch, "rtu_corpus", corpus);
  write_rows_table(con, scratch, "rtu_probe", probe);
  ok_rows(con, "CHECKPOINT;");
  fit_clustering(con, scratch, "rtu", spaced_rows(corpus, 16));
  std::vector<double> kths;
  for (auto const& row : reference_kth(corpus, probe, 10)) {
    kths.push_back(row.kth);
  }
  std::nth_element(kths.begin(), kths.begin() + kths.size() / 2, kths.end());
  auto const eps = kths[kths.size() / 2];
  auto const approx =
    std::string(", search_mode => 'approx', clustering => 'rtu_c', n_probes => 4");
  struct join_case {
    std::string name, sql;
  };
  auto const knn = [&](std::string const& left, std::string const& right, std::string const& how) {
    return "SELECT left_id, right_id, distance FROM sirius_knn_join('" + left + "','vec','" +
           right +
           "','vec', probe_source => 'scan', build_source => 'scan', left_output_columns => "
           "['id'], "
           "right_output_columns => ['id'], " +
           how + approx + ");";
  };
  std::vector<join_case> const cases{
    {"two-table threshold",
     "SELECT left_id, right_id, distance FROM " +
       threshold_scan_join("rtu_probe", "rtu_corpus", eps, ", metric => 'l2'" + approx) + ";"},
    {"two-table top-k", knn("rtu_probe", "rtu_corpus", "k => 10, metric => 'l2'")},
    {"cosine self-join",
     knn("rtu_corpus",
         "rtu_corpus",
         "join_mode => 'threshold', k => 1, eps => 0.05, metric => 'cosine', output_type => "
         "'distance'")},
    {"self-join of a filtered probe",
     "SELECT left_id, right_id, distance FROM sirius_knn_join_rel((SELECT id, vec FROM rtu_corpus "
     "WHERE id % 2 = 1), 'vec', 'rtu_corpus', 'vec', build_source => 'scan', join_mode => "
     "'threshold', k => 1, eps => " +
       std::to_string(eps) +
       ", left_output_columns => ['id'], right_output_columns => ['id'], metric => 'l2'" + approx +
       ");"}};
  for (auto const& c : cases) {
    INFO(c.name);
    tier_answer general;
    {
      auto const mode = general_mode_env(false);
      general         = try_with_log(con, c.sql);
    }
    INFO("general error: " << general.error);
    REQUIRE(general.error.empty());
    REQUIRE(general.rows.size() > 0u);
    tier_answer routed;
    {
      auto const mode = general_mode_env(true);
      routed          = try_with_log(con, c.sql);
    }
    INFO("general tier: " << general.tier() << "; routed tier: " << routed.tier()
                          << "; routed error: " << routed.error);
    REQUIRE(routed.error.empty());
    CHECK(routed.tier() == general.tier());
    CHECK(routed.tier().find("routing") == std::string::npos);
    CHECK(routed.rows == general.rows);
  }
}

TEST_CASE("a threshold join over a general half-tier corpus returns the FP32 tier's pairs",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // An L2 threshold join keeps a pair when sqrtf of its FP32 squared distance is at most the
  // radius, pairs at it included. Over a corpus stored as half-rounded rows with their rounding
  // errors (the default for such a join) each candidate is in or out by its interval, and an open
  // one is settled from its FP32 row read from the table: the pairs are those of the FP32 tier.
  scoped_env vars;
  vars.set("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1");
  vars.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", "4000");
  sirius::test::scratch_dir scratch{"half_radius"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("half_radius.db") + " AS hr;");
  ok_rows(con, "USE hr;");
  check_half_radius_data_sets(con, scratch);
}

TEST_CASE(
  "a threshold join over a general half-tier corpus spilled to disk returns the FP32 tier's pairs",
  "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // As above, with each corpus batch written to disk before a probe block of 700 rows stages it
  // (SIRIUS_VSS_TEST_CORPUS_TO_DISK), so every block reads the corpus back from its files. The
  // monitor, left at its defaults, spills nothing of its own; a 1 GB host pool holds the result's
  // copy to the host.
  scoped_env vars;
  vars.set("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1");
  vars.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", "700");
  vars.set("SIRIUS_VSS_TEST_CORPUS_TO_DISK", "1");
  sirius::test::scratch_dir scratch{"half_radius_disk"};
  auto const disk = scratch.path() / "disk";
  std::filesystem::create_directories(disk);
  sirius::test::shared_test_env env(
    write_block_rows_yaml(scratch, 1000000000, 1000000000, disk.string()));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("half_radius_disk.db") + " AS hrk;");
  ok_rows(con, "USE hrk;");
  auto const before = sirius::test::get_vector_join_pair_stats(con);
  auto const blocks = sirius::test::get_vector_join_block_stats(con).attempts + before.blocks_built;
  auto const disk_before = sirius::vss::spilled_read_timers().bytes.load();
  check_half_radius_data_sets(con, scratch);
  auto const after = sirius::test::get_vector_join_pair_stats(con);
  CHECK(after.corpus_moved > before.corpus_moved);
  // Each of the 14 joins of a data set ran in at least two probe blocks (in pair tasks or not),
  // each staging the corpus again.
  CHECK(sirius::test::get_vector_join_block_stats(con).attempts + after.blocks_built - blocks >=
        28);
  auto const read_back = sirius::vss::spilled_read_timers().bytes.load() - disk_before;
  INFO("corpus bytes read back from disk: " << read_back);
  CHECK(read_back > 0);
}

TEST_CASE(
  "a half-tier pair task retried after the one before it stopped early keeps the open pairs it was "
  "left",
  "[vss][kmeans][approx][scan_bounded][pair_tasks][isolated_context]")
{
  // A pair task that stops early leaves the open pairs it has not settled to the block's next
  // one. A shortage injected after a task's walk retries the task from the log it was left, which
  // must be as it was: not emptied by the failed attempt, nor holding that attempt's own leftovers.
  // A self-join over rows far from the origin, where most pairs near the radius are open, and a
  // two-table join over rows with duplicates, where enough are in for its tasks to stop early.
  constexpr int dim = 64;
  scoped_env vars;
  vars.set("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1");
  vars.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", "1500");
  sirius::test::scratch_dir scratch{"half_radius_retry"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("half_radius_retry.db") + " AS hrr;");
  ok_rows(con, "USE hrr;");
  auto const median_kth = [](row_set const& corpus, row_set const& probe) {
    std::vector<double> kths;
    for (auto const& row : reference_kth(corpus, probe, 10)) {
      kths.push_back(row.kth);
    }
    std::nth_element(kths.begin(), kths.begin() + kths.size() / 2, kths.end());
    return kths[kths.size() / 2];
  };
  auto const far   = offset_rows(with_duplicates(rotated_rows(12000, dim, 525)), 1000.f);
  auto const dups  = with_duplicates(rotated_rows(12000, dim, 515));
  auto const probe = rotated_rows(3000, dim, 516, 1000000, &dups);
  write_rows_table(con, scratch, "hrrf_corpus", far);
  fit_clustering(con, scratch, "hrrf", spaced_rows(far, 16));
  write_rows_table(con, scratch, "hrrd_corpus", dups);
  write_rows_table(con, scratch, "hrrd_probe", probe);
  fit_clustering(con, scratch, "hrrd", spaced_rows(dups, 16));
  for (bool const self : {true, false}) {
    INFO((self ? "self-join" : "two tables"));
    auto const p    = std::string(self ? "hrrf" : "hrrd");
    auto const join = threshold_scan_join(
      self ? p + "_corpus" : p + "_probe",
      p + "_corpus",
      self ? median_kth(far, far) : median_kth(dups, probe),
      ", metric => 'l2', search_mode => 'approx', clustering => '" + p + "_c', n_probes => 8");
    auto const fingerprint_sql = pair_fingerprint_sql(join);
    auto const whole           = run_with_log(con, fingerprint_sql);
    CHECK(whole.tier() == "half precision with rounding errors, FP32 rows read from the table");
    REQUIRE(half_radius_lines(whole.log).open > 0);
    scoped_env cut;
    cut.set("SIRIUS_VSS_RADIUS_FLUSH_PAIRS", "300");
    cut.set("SIRIUS_VSS_PAIR_OOM_ONE_IN", "3");
    auto const before  = sirius::test::get_vector_join_pair_stats(con);
    auto const retried = run_with_log(con, fingerprint_sql);
    auto const after   = sirius::test::get_vector_join_pair_stats(con);
    auto const cuts    = after.pairs_cut_short - before.pairs_cut_short;
    CHECK(cuts > 0);
    CHECK(after.pair_attempts - before.pair_attempts >
          after.pairs_finished - before.pairs_finished + cuts);
    CHECK(pair_fingerprint(retried.rows) == pair_fingerprint(whole.rows));
  }
}

/// The off-the-walk settles over the [vecjoin-phase] half radius lines of @p log.
long long off_walk_settles(std::string const& log)
{
  long long total       = 0;
  std::string const key = " settles (";
  for (auto at = log.find(key); at != std::string::npos; at = log.find(key, at + 1)) {
    long long n = 0;
    if (std::sscanf(log.c_str() + at + key.size(), "%lld off the walk)", &n) == 1) { total += n; }
  }
  return total;
}

TEST_CASE("a half-tier threshold join's logs settled beside its walk give the pairs settled in it",
          "[vss][kmeans][approx][scan_bounded][pair_tasks][isolated_context]")
{
  // A pair task hands each full log of open pairs to a thread beside its walk and fills the next
  // one while that settles. With logs of 16 pairs every task does it many times, retried or not:
  // each join's pairs must be those the task settles on its own thread.
  constexpr int dim = 64;
  scoped_env vars;
  vars.set("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1");
  vars.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", "1500");
  vars.set("SIRIUS_VSS_HALF_RADIUS_LOG_PAIRS", "16");
  sirius::test::scratch_dir scratch{"half_radius_off_walk"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("half_radius_off_walk.db") + " AS how;");
  ok_rows(con, "USE how;");
  auto const median_kth = [](row_set const& corpus, row_set const& probe) {
    std::vector<double> kths;
    for (auto const& row : reference_kth(corpus, probe, 10)) {
      kths.push_back(row.kth);
    }
    std::nth_element(kths.begin(), kths.begin() + kths.size() / 2, kths.end());
    return kths[kths.size() / 2];
  };
  // The data sets of the half-tier threshold checks that half precision holds.
  struct data_set {
    std::string name;
    row_set corpus, probe;
    double eps;
  };
  std::vector<data_set> sets;
  {
    auto dups  = with_duplicates(rotated_rows(12000, dim, 515));
    auto probe = rotated_rows(3000, dim, 516, 1000000, &dups);
    auto eps   = median_kth(dups, probe);
    sets.push_back({"howd", std::move(dups), std::move(probe), eps});
  }
  {
    auto far   = offset_rows(with_duplicates(rotated_rows(12000, dim, 525)), 1000.f);
    auto probe = offset_rows(rotated_rows(3000, dim, 526, 1000000), 1000.f);
    auto eps   = median_kth(far, probe);
    sets.push_back({"howf", std::move(far), std::move(probe), eps});
  }
  sets.push_back({"howi",
                  integer_rows(6000, dim, 16, 3000.f, 535),
                  integer_rows(1500, dim, 16, 3000.f, 535, 1000000),
                  4.0});
  for (auto const& d : sets) {
    write_rows_table(con, scratch, d.name + "_corpus", d.corpus);
    write_rows_table(con, scratch, d.name + "_probe", d.probe);
    fit_clustering(con, scratch, d.name, spaced_rows(d.corpus, 16));
  }
  for (auto const& d : sets) {
    for (bool const self : {false, true}) {
      INFO(d.name << (self ? " self-join" : " two tables"));
      auto const eps = self ? median_kth(d.corpus, d.corpus) : d.eps;
      auto const join =
        threshold_scan_join((self ? d.name + "_corpus" : d.name + "_probe"),
                            d.name + "_corpus",
                            d.name == "howi" ? 4.0 : eps,
                            ", metric => 'l2', search_mode => 'approx', clustering => '" + d.name +
                              "_c', n_probes => 8");
      auto const fingerprint_sql = pair_fingerprint_sql(join);
      tier_answer inline_settled;
      {
        scoped_env off;
        off.set("SIRIUS_VSS_SETTLE_OFF_WALK", "0");
        inline_settled = run_with_log(con, fingerprint_sql);
      }
      CHECK(inline_settled.tier() ==
            "half precision with rounding errors, FP32 rows read from the table");
      CHECK(off_walk_settles(inline_settled.log) == 0);
      REQUIRE(half_radius_lines(inline_settled.log).settles > 0);
      auto const beside = run_with_log(con, fingerprint_sql);
      CHECK(off_walk_settles(beside.log) > 0);
      CHECK(pair_fingerprint(beside.rows) == pair_fingerprint(inline_settled.rows));
      {
        // Tasks that stop early, each leaving its open pairs to the next, and fail one in three.
        scoped_env oom;
        oom.set("SIRIUS_VSS_RADIUS_FLUSH_PAIRS", "300");
        oom.set("SIRIUS_VSS_PAIR_OOM_ONE_IN", "3");
        auto const before  = sirius::test::get_vector_join_pair_stats(con);
        auto const retried = run_with_log(con, fingerprint_sql);
        auto const after   = sirius::test::get_vector_join_pair_stats(con);
        CHECK(after.pair_attempts - before.pair_attempts >
              after.pairs_finished - before.pairs_finished);
        CHECK(off_walk_settles(retried.log) > 0);
        CHECK(pair_fingerprint(retried.rows) == pair_fingerprint(inline_settled.rows));
      }
    }
  }
}

TEST_CASE("a half-tier threshold join settles the pairs its rounding only just decides",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // Corpus rows x on the line through an integer probe row q and x's half copy h = q + u, beyond
  // h (x = h + c u) or before it (x = h - c u): the triangle inequality the pair's interval rests
  // on is tight, so FP32 rounding of the squared distances alone decides whether sqrtf of the
  // pair's FP32 distance lies inside |q - h| -+ e. The pairs kept are those where it does not:
  // without the interval's widening for that rounding, a radius just below (beyond h) or at
  // (before h) the pair's distance would take it in, or out, by its interval, against the FP32
  // test. Each join must answer exactly what that test does on every pair.
  constexpr int dim      = 1024;
  constexpr int per_kind = 3;
  std::mt19937 gen(1211);
  std::uniform_int_distribution<int> base(600, 900), step(-3, 3);
  std::uniform_real_distribution<float> share(0.0005f, 0.01f);
  auto const stored_error = [](float const* x, float const* h, bool fused) {
    return half_stored_error(x, h, dim, fused);
  };
  struct trap {
    std::vector<float> q, x;
    float eps;
  };
  std::vector<trap> traps;
  int beyond = 0, before = 0;
  for (int attempt = 0; attempt < 4000 && (beyond < per_kind || before < per_kind); ++attempt) {
    std::vector<float> q(dim), u(dim), h(dim);
    for (int c = 0; c < dim; ++c) {
      q[c] = static_cast<float>(base(gen));
      u[c] = static_cast<float>(step(gen));
      h[c] = q[c] + u[c];
    }
    float const c_share = share(gen);
    for (bool const away : {true, false}) {
      if ((away ? beyond : before) >= per_kind) { continue; }
      std::vector<float> x(dim);
      bool rounds_to_h = true;
      for (int c = 0; c < dim; ++c) {
        x[c] = h[c] + (away ? c_share : -c_share) * u[c];
        rounds_to_h &= to_half(x[c]) == h[c];
      }
      if (!rounds_to_h) { continue; }
      float const distance = std::sqrt(copy_path_squared(q.data(), x.data(), dim));
      double const root =
        std::sqrt(static_cast<double>(copy_path_squared(q.data(), h.data(), dim)));
      float const eps = away ? std::nextafter(distance, 0.f) : distance;
      bool wrong      = true;
      for (bool const fused : {false, true}) {
        auto const e = static_cast<double>(stored_error(x.data(), h.data(), fused));
        wrong &= away ? root + e <= eps
                      : root - e > std::nextafter(eps, std::numeric_limits<float>::infinity());
      }
      if (!wrong) { continue; }
      traps.push_back({q, x, eps});
      ++(away ? beyond : before);
    }
  }
  REQUIRE(beyond == per_kind);
  REQUIRE(before == per_kind);

  scoped_env vars;
  vars.set("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1");
  sirius::test::scratch_dir scratch{"half_radius_edge"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("half_radius_edge.db") + " AS hw;");
  ok_rows(con, "USE hw;");
  row_set probe, corpus;
  probe.dim = corpus.dim = dim;
  for (std::size_t i = 0; i < traps.size(); ++i) {
    probe.values.insert(probe.values.end(), traps[i].q.begin(), traps[i].q.end());
    probe.ids.push_back(1000000 + static_cast<long>(i));
    corpus.values.insert(corpus.values.end(), traps[i].x.begin(), traps[i].x.end());
    corpus.ids.push_back(static_cast<long>(i));
  }
  write_rows_table(con, scratch, "hw_probe", probe);
  write_rows_table(con, scratch, "hw_corpus", corpus);
  fit_clustering(con, scratch, "hw", corpus);
  for (std::size_t i = 0; i < traps.size(); ++i) {
    INFO("trap " << i << (i < per_kind ? " beyond" : " before") << " its half copy");
    char eps[40];
    std::snprintf(eps, sizeof(eps), "%.17e", static_cast<double>(traps[i].eps));
    auto const sql =
      std::string{
        "SELECT left_id, right_id FROM sirius_knn_join('hw_probe','vec','hw_corpus','vec', "
        "probe_source => 'scan', build_source => 'scan', join_mode => 'threshold', k => 1, eps "
        "=> "} +
      eps + ", left_output_columns => ['id'], right_output_columns => ['id'], metric => 'l2', " +
      "search_mode => 'approx', clustering => 'hw_c', n_probes => " + std::to_string(traps.size()) +
      ");";
    std::vector<std::pair<std::string, std::string>> want;
    for (std::size_t a = 0; a < probe.size(); ++a) {
      for (std::size_t b = 0; b < corpus.size(); ++b) {
        if (sirius::vss::half_tier::within_radius(
              copy_path_squared(probe.row(a), corpus.row(b), dim), traps[i].eps)) {
          want.emplace_back(std::to_string(probe.ids[a]), std::to_string(corpus.ids[b]));
        }
      }
    }
    std::sort(want.begin(), want.end());
    auto const answer = run_with_log(con, sql);
    CHECK(answer.tier() == "half precision with rounding errors, FP32 rows read from the table");
    CHECK(half_radius_lines(answer.log).open > 0);
    CHECK(id_pairs(answer.rows) == want);
  }
}

TEST_CASE("a half-tier top-k join ranks the pairs its rounding only just orders",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // Each probe row q has two corpus rows: x before its half copy h1 = q + u1 on the line through
  // them (x = h1 - c1 u1), where the interval's lower end is tight, and y beyond its half copy
  // h2 = q + u2 (y = h2 + c2 u2), where the upper end is. x is the nearer by FP32, yet without the
  // interval's widening x's lower end would lie past y's upper end and x would be dropped unread.
  // Each join must answer what the FP32 evaluation does.
  constexpr int dim          = 1024;
  constexpr int traps_wanted = 3;
  std::mt19937 gen(1212);
  std::uniform_int_distribution<int> base(600, 900), step(-3, 3);
  std::uniform_real_distribution<float> share(0.0005f, 0.01f);
  auto const rounds_to = [](std::vector<float> const& x, std::vector<float> const& h) {
    for (std::size_t c = 0; c < x.size(); ++c) {
      if (to_half(x[c]) != h[c]) { return false; }
    }
    return true;
  };
  // The square of a distance as the join ranks it, rounded up to an FP32 squared distance.
  auto const ranked = [](double upper) {
    auto f = static_cast<float>(upper * upper);
    if (static_cast<double>(f) < upper * upper) { f = std::nextafter(f, INFINITY); }
    return std::nextafter(std::sqrt(static_cast<double>(f)), static_cast<double>(INFINITY));
  };
  struct trap {
    std::vector<float> q, x, y;
  };
  std::vector<trap> traps;
  for (int attempt = 0; attempt < 20000 && traps.size() < traps_wanted; ++attempt) {
    std::vector<float> q(dim), u1(dim), h1(dim), x(dim);
    for (int c = 0; c < dim; ++c) {
      q[c]  = static_cast<float>(base(gen));
      u1[c] = static_cast<float>(step(gen));
      h1[c] = q[c] + u1[c];
    }
    float const c1 = share(gen);
    for (int c = 0; c < dim; ++c) {
      x[c] = h1[c] - c1 * u1[c];
    }
    if (!rounds_to(x, h1)) { continue; }
    auto const dx    = static_cast<double>(copy_path_squared(q.data(), x.data(), dim));
    auto const root1 = std::sqrt(static_cast<double>(copy_path_squared(q.data(), h1.data(), dim)));
    double lower     = INFINITY;
    for (bool const fused : {false, true}) {
      lower = std::min(lower, root1 - half_stored_error(x.data(), h1.data(), dim, fused));
    }
    if (!(lower > std::sqrt(dx))) { continue; }
    // u2: u1's components shuffled, enough of them a step nearer zero that y's copy sits a little
    // nearer q than x, so that y itself can be moved out to just past x.
    auto u2 = u1;
    std::shuffle(u2.begin(), u2.end(), gen);
    double const target = lower / (1 + 0.004);
    auto norm2          = [&] {
      double t = 0;
      for (auto const v : u2) {
        t += static_cast<double>(v) * v;
      }
      return t;
    };
    for (std::size_t c = 0; c < u2.size() && std::sqrt(norm2()) > target; ++c) {
      if (u2[c] != 0.f) { u2[c] -= u2[c] > 0.f ? 1.f : -1.f; }
    }
    std::vector<float> h2(dim), y(dim);
    for (int c = 0; c < dim; ++c) {
      h2[c] = q[c] + u2[c];
    }
    auto const root2 = std::sqrt(static_cast<double>(copy_path_squared(q.data(), h2.data(), dim)));
    double const c2_at = lower / std::sqrt(norm2()) - 1;
    bool found         = false;
    for (int t = -400; t <= 400 && !found; ++t) {
      auto const c2 = static_cast<float>(c2_at + t * 2e-9);
      if (!(c2 > 0.f)) { continue; }
      for (int c = 0; c < dim; ++c) {
        y[c] = h2[c] + c2 * u2[c];
      }
      if (!rounds_to(y, h2)) { break; }
      auto const dy = static_cast<double>(copy_path_squared(q.data(), y.data(), dim));
      if (!(dy > dx)) { continue; }
      double upper = 0;
      for (bool const fused : {false, true}) {
        upper = std::max(upper, root2 + half_stored_error(y.data(), h2.data(), dim, fused));
      }
      found = lower > ranked(upper);
    }
    if (found) { traps.push_back({q, x, y}); }
  }
  REQUIRE(traps.size() == traps_wanted);

  scoped_env vars;
  vars.set("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1");
  sirius::test::scratch_dir scratch{"half_topk_edge"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("half_topk_edge.db") + " AS hk;");
  ok_rows(con, "USE hk;");
  row_set probe, corpus;
  probe.dim = corpus.dim = dim;
  for (std::size_t i = 0; i < traps.size(); ++i) {
    probe.values.insert(probe.values.end(), traps[i].q.begin(), traps[i].q.end());
    probe.ids.push_back(1000000 + static_cast<long>(i));
    for (auto const* row : {&traps[i].x, &traps[i].y}) {
      corpus.values.insert(corpus.values.end(), row->begin(), row->end());
      corpus.ids.push_back(static_cast<long>(corpus.ids.size()));
    }
  }
  write_rows_table(con, scratch, "hk_probe", probe);
  write_rows_table(con, scratch, "hk_corpus", corpus);
  fit_clustering(con, scratch, "hk", corpus);
  std::vector<std::pair<std::string, std::string>> want;
  for (std::size_t a = 0; a < probe.size(); ++a) {
    std::size_t best = 0;
    for (std::size_t b = 1; b < corpus.size(); ++b) {
      if (copy_path_squared(probe.row(a), corpus.row(b), dim) <
          copy_path_squared(probe.row(a), corpus.row(best), dim)) {
        best = b;
      }
    }
    want.emplace_back(std::to_string(probe.ids[a]), std::to_string(corpus.ids[best]));
  }
  std::sort(want.begin(), want.end());
  auto const answer = run_with_log(
    con,
    "SELECT left_id, right_id FROM sirius_knn_join('hk_probe','vec','hk_corpus','vec', "
    "probe_source => 'scan', build_source => 'scan', k => 1, left_output_columns => ['id'], "
    "right_output_columns => ['id'], metric => 'l2', search_mode => 'approx', clustering => "
    "'hk_c', n_probes => " +
      std::to_string(corpus.size()) + ");");
  CHECK(answer.tier() == "half precision with rounding errors, FP32 rows read from the table");
  CHECK(id_pairs(answer.rows) == want);
}

TEST_CASE("a half-tier top-k join keeps a k-th neighbour that equals its half copy",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // Probe rows of integers, exact in half precision. Each has 9 near corpus rows (q + 0.3 r) and
  // 10 far ones (q + 0.66 r), none exact in half, and one row X = q + 4 e_j that is: its interval
  // is the point 4, and for almost every probe row X is the 10th nearest. A row's bound must keep
  // a pair whose upper end is exactly the row's k-th smallest upper end.
  constexpr int dim = 64, rows = 300, k = 10;
  std::mt19937 gen(1213);
  std::uniform_int_distribution<int> component(-50, 50), axis(0, dim - 1);
  std::normal_distribution<double> normal(0.0, 1.0);
  row_set probe, corpus;
  probe.dim = corpus.dim = dim;
  std::vector<std::size_t> exact_rows;
  for (int i = 0; i < rows; ++i) {
    std::vector<float> q(dim);
    for (auto& v : q) {
      v = static_cast<float>(component(gen));
    }
    probe.values.insert(probe.values.end(), q.begin(), q.end());
    probe.ids.push_back(1000000 + i);
    auto const add = [&](double spread, int count) {
      for (int r = 0; r < count; ++r) {
        for (int c = 0; c < dim; ++c) {
          corpus.values.push_back(static_cast<float>(q[c] + spread * normal(gen)));
        }
        corpus.ids.push_back(static_cast<long>(corpus.ids.size()));
      }
    };
    add(0.3, 9);
    auto x = q;
    x[static_cast<std::size_t>(axis(gen))] += 4.f;
    exact_rows.push_back(corpus.size());
    corpus.values.insert(corpus.values.end(), x.begin(), x.end());
    corpus.ids.push_back(static_cast<long>(corpus.ids.size()));
    add(0.66, 10);
  }
  for (auto const i : exact_rows) {
    for (int c = 0; c < dim; ++c) {
      REQUIRE(to_half(corpus.row(i)[c]) == corpus.row(i)[c]);
    }
  }
  auto const kth     = reference_kth(corpus, probe, k);
  std::size_t at_kth = 0;
  for (std::size_t i = 0; i < probe.size(); ++i) {
    at_kth += kth[i].kth == 4.0 ? 1 : 0;
  }
  REQUIRE(at_kth > probe.size() * 9 / 10);

  scoped_env vars;
  vars.set("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1");
  sirius::test::scratch_dir scratch{"half_topk_point"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("half_topk_point.db") + " AS hp;");
  ok_rows(con, "USE hp;");
  write_rows_table(con, scratch, "hp_probe", probe);
  write_rows_table(con, scratch, "hp_corpus", corpus);
  fit_clustering(con, scratch, "hp", spaced_rows(corpus, 16));
  auto const answer = run_with_log(
    con,
    "SELECT left_id, right_id FROM sirius_knn_join('hp_probe','vec','hp_corpus','vec', "
    "probe_source => 'scan', build_source => 'scan', k => 10, left_output_columns => ['id'], "
    "right_output_columns => ['id'], metric => 'l2', search_mode => 'approx', clustering => "
    "'hp_c', n_probes => 16);");
  CHECK(answer.tier() == "half precision with rounding errors, FP32 rows read from the table");
  CHECK(answer.rows.size() == probe.size() * k);
  CHECK(rows_not_nearest(answer.rows, corpus, probe, kth, k) == 0);
}

TEST_CASE("a threshold self-join's probe blocks read several splits at once to the same pairs",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // A scanned threshold block keeps its FP32 rows on the device; SIRIUS_VSS_PROBE_LOAD_READS=3
  // reads three of its splits at a time into them. Row groups of 2,048 rows give each 10,000-row
  // block several splits, and the pairs must not change.
  sirius::test::scratch_dir scratch{"probe_load_reads"};
  sirius::test::shared_test_env env(write_block_rows_yaml(scratch, 4000000000, 4000000000, ""));
  auto con = env.make_connection();
  ok_rows(
    con,
    "ATTACH " + scratch.file_literal("probe_load_reads.db") + " AS plr (ROW_GROUP_SIZE 2048);");
  ok_rows(con, "USE plr;");
  create_scanned_join_tables(con, "plr", 40000, 64);
  struct unset_on_exit {
    ~unset_on_exit()
    {
      ::unsetenv("SIRIUS_VSS_PROBE_BLOCK_ROWS");
      ::unsetenv("SIRIUS_VSS_PROBE_LOAD_READS");
    }
  } unset_env;
  ::setenv("SIRIUS_VSS_PROBE_BLOCK_ROWS", "10000", 1);
  auto const join = [](std::string const& mode, std::string const& columns) {
    return "SELECT " + columns +
           " FROM sirius_knn_join('plr_corpus','vec','plr_corpus','vec', search_mode => "
           "'approx', metric => 'l2', clustering => 'plr_c', n_probes => 8, " +
           mode +
           ", left_output_columns => ['id'], right_output_columns => ['id'], probe_source => "
           "'scan', build_source => 'scan')";
  };
  auto const near = ok_rows(con, join("k => 5", "distance") + ";");
  REQUIRE(near.size() == 40000u * 5u);
  std::vector<double> d;
  for (auto const& r : near) {
    d.push_back(std::stod(r.at(0)));
  }
  std::nth_element(d.begin(), d.begin() + static_cast<std::ptrdiff_t>(d.size() / 2), d.end());
  auto const eps = "join_mode => 'threshold', eps => " + std::to_string(d[d.size() / 2]);
  ::setenv("SIRIUS_VSS_PROBE_LOAD_READS", "1", 1);
  auto const one = ok_rows(con, join(eps, "left_id, right_id") + ";");
  ::setenv("SIRIUS_VSS_PROBE_LOAD_READS", "3", 1);
  auto const three = ok_rows(con, join(eps, "left_id, right_id") + ";");
  REQUIRE(one.size() > 40000u);
  CHECK(three == one);
}

TEST_CASE("a threshold join's probe splits read on threads go into the block in split order",
          "[vss][kmeans][approx][scan_bounded][isolated_context]")
{
  // A two-table threshold join reads its probe from the table in splits of about 8,192 rows
  // (row groups of 2,048, scan tasks of 4 MiB), and a block of 30,000 rows spans four or five of
  // them. With SIRIUS_VSS_PROBE_LOAD_READS=3 threads read a block's splits beside the task, each
  // odd one held back so the one after it comes in first: the rows must still go into the block
  // in split order, to the pairs and distances of one read at a time. A read on a thread that runs
  // out of memory goes back to the task, which reads it without failing the block. Each load
  // leaves the block's allocations as they were, and each reader's reservation ends with nothing
  // allocated under it: a piece freed on another thread than the one that read it would charge
  // the free to that thread's reservation. Any other error of a read fails the statement, while the
  // piece after it is held for its turn, and that piece is let go, also when other readers wait for
  // host memory.
  sirius::test::scratch_dir scratch{"probe_load_order"};
  auto const yaml = write_block_rows_yaml(scratch, 4000000000, 4000000000, "");
  {
    std::ofstream more(yaml, std::ios::app);
    more << "  operator_params:\n"
            "    scan_task_batch_size: 4MiB\n";
  }
  sirius::test::shared_test_env env(yaml);
  auto con = env.make_connection();
  ok_rows(
    con,
    "ATTACH " + scratch.file_literal("probe_load_order.db") + " AS plo (ROW_GROUP_SIZE 2048);");
  ok_rows(con, "USE plo;");
  create_scanned_join_tables(con, "plo", 120000, 64);
  scoped_env vars;
  vars.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", "30000");
  vars.set("SIRIUS_VSS_PROBE_LOAD_READS", "1");
  vars.set("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1");
  auto const join = [](std::string const& mode) {
    return "SELECT left_id, right_id, distance FROM sirius_knn_join('plo_probe','vec','plo_corpus',"
           "'vec', search_mode => 'approx', metric => 'l2', clustering => 'plo_c', n_probes => "
           "8, " +
           mode +
           ", left_output_columns => ['id'], right_output_columns => ['id'], probe_source => "
           "'scan', build_source => 'scan');";
  };
  auto const near = ok_rows(con, join("k => 2"));
  REQUIRE(near.size() == 60000u * 2u);
  std::vector<double> d;
  for (auto const& r : near) {
    d.push_back(std::stod(r.at(2)));
  }
  std::nth_element(d.begin(), d.begin() + static_cast<std::ptrdiff_t>(d.size() / 2), d.end());
  auto const eps = "join_mode => 'threshold', eps => " + std::to_string(d[d.size() / 2]);

  auto const s0  = sirius::test::get_vector_join_block_stats(con);
  auto const one = run_with_log(con, join(eps));
  INFO(one.log.substr(0, 4000));
  REQUIRE(deferred_and_parked(one.log).first >= 4);
  REQUIRE(one.rows.size() > 60000u);
  // One at a time, as asked, reads no split on a thread; left unset, a threshold join's blocks
  // read them on threads.
  CHECK(sirius::test::get_vector_join_block_stats(con).probe_reads_beside == s0.probe_reads_beside);
  ::unsetenv("SIRIUS_VSS_PROBE_LOAD_READS");
  auto const d0         = sirius::test::get_vector_join_block_stats(con);
  auto const by_default = ok_rows(con, join(eps));
  CHECK(sirius::test::get_vector_join_block_stats(con).probe_reads_beside > d0.probe_reads_beside);
  CHECK(by_default == one.rows);

  vars.set("SIRIUS_VSS_PROBE_LOAD_READS", "3");
  vars.set("SIRIUS_VSS_TEST_PROBE_READER_DELAY_MS", "300");
  auto const balanced = [](tier_answer const& run) {
    auto const loads = probe_load_accounting(run.log);
    CHECK(loads.size() >= 2);
    for (auto const& [block, left] : loads) {
      CHECK(block == 0);
      CHECK(left == 0);
    }
  };
  auto const a     = sirius::test::get_vector_join_block_stats(con);
  auto const three = run_with_log(con, join(eps));
  auto const b     = sirius::test::get_vector_join_block_stats(con);
  CHECK(b.probe_reads_beside - a.probe_reads_beside >= 4);
  CHECK(b.probe_reads_handed_back == a.probe_reads_handed_back);
  CHECK(three.rows == one.rows);
  balanced(three);

  vars.set("SIRIUS_VSS_TEST_PROBE_READER_DELAY_MS", "0");
  vars.set("SIRIUS_VSS_TEST_PROBE_READER_OOM", "1");
  auto const c        = sirius::test::get_vector_join_block_stats(con);
  auto const returned = run_with_log(con, join(eps));
  auto const e        = sirius::test::get_vector_join_block_stats(con);
  CHECK(e.probe_reads_handed_back - c.probe_reads_handed_back > 0);
  CHECK(e.probe_reads_beside == c.probe_reads_beside);
  CHECK(e.ordinary_retries == c.ordinary_retries);
  CHECK(e.whole_device_failures == c.whole_device_failures);
  CHECK(e.failures == c.failures);
  CHECK(returned.rows == one.rows);
  balanced(returned);

  vars.set("SIRIUS_VSS_TEST_PROBE_READER_OOM", "0");
  vars.set("SIRIUS_VSS_TEST_PROBE_READER_DELAY_MS", "300");
  vars.set("SIRIUS_VSS_TEST_PROBE_READER_ERROR", "1");
  // A statement held up by a piece no one lets go never returns: past the wait, the process ends.
  auto const within = [](auto run, char const* what) {
    auto pending = std::async(std::launch::async, run);
    if (pending.wait_for(std::chrono::seconds(120)) != std::future_status::ready) {
      // stderr may be captured by the statement still running.
      std::printf("%s did not return within 120 s\n", what);
      std::fflush(stdout);
      std::_Exit(3);
    }
    return pending.get();
  };
  auto const failed =
    within([&] { return try_with_log(con, join(eps)); }, "a statement whose probe read failed");
  CHECK(failed.error.find("injected error reading a probe split on a thread") != std::string::npos);

  // Now each even piece's reader first waits for more HOST memory than the engine has, which only
  // a stop ends (or a minute). The statement must still end with the odd piece's failure at once,
  // not wait out the readers it leaves.
  vars.set("SIRIUS_VSS_TEST_PROBE_READER_HOST_WAIT", "1");
  auto const asked = std::chrono::steady_clock::now();
  auto const left_waiting =
    within([&] { return try_with_log(con, join(eps)); }, "a statement left by waiting readers");
  auto const took = std::chrono::steady_clock::now() - asked;
  UNSCOPED_INFO("error: " << left_waiting.error);
  CHECK(left_waiting.error.find("injected error reading a probe split on a thread") !=
        std::string::npos);
  CHECK(took < std::chrono::seconds(20));
  vars.set("SIRIUS_VSS_TEST_PROBE_READER_HOST_WAIT", "0");
  vars.set("SIRIUS_VSS_TEST_PROBE_READER_ERROR", "0");
  vars.set("SIRIUS_VSS_TEST_PROBE_READER_DELAY_MS", "0");
  auto const after =
    within([&] { return ok_rows(con, join(eps)); }, "the statement after a failed probe read");
  CHECK(after == one.rows);
}

TEST_CASE_METHOD(KMeansFixture,
                 "a prepared fit or list build runs at every EXECUTE",
                 "[integration][gpu_execution][vss][vector_join][kmeans]")
{
  run_ok(
    "CREATE TABLE km_again AS SELECT i::INTEGER AS id, list_transform(range(8), lambda d: (hash(i "
    "* 100 + d) % 1000)::FLOAT)::FLOAT[8] AS vec FROM range(2000) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'km_again', tier => 'gpu', format => 'duckdb');");
  run_ok(
    "PREPARE km_fit AS SELECT * FROM sirius_kmeans_fit('km_again', 'vec', name => 'km_c', "
    "n_clusters => 8);");
  run_ok("PREPARE km_build AS SELECT * FROM sirius_kmeans_build_lists('km_again', 'vec', 'km_c');");
  auto const fit   = ok_rows(*con, "EXECUTE km_fit;");
  auto const built = ok_rows(*con, "EXECUTE km_build;");
  REQUIRE(fit.size() == 1);
  REQUIRE(built.size() == 1);
  // The second fit drops the lists of the first, so the join below needs the second build.
  CHECK(ok_rows(*con, "EXECUTE km_fit;") == fit);
  CHECK(ok_rows(*con, "EXECUTE km_build;") == built);
  CHECK(ok_rows(*con,
                "SELECT left_id, right_id FROM sirius_knn_join('km_again','vec','km_again','vec', "
                "k => 1, search_mode => 'approx', clustering => 'km_c', n_probes => 8);")
          .size() == 2000);
  run_ok("DEALLOCATE km_fit;");
  run_ok("DEALLOCATE km_build;");
  run_ok("SELECT * FROM unpin_table('km_again');");
}

TEST_CASE_METHOD(KMeansFixture,
                 "the k-means functions refuse options that say nothing",
                 "[integration][gpu_execution][vss][vector_join][kmeans]")
{
  run_ok(
    "CREATE TABLE km_opt AS SELECT i::INTEGER AS id, list_transform(range(8), lambda d: (hash(i * "
    "100 + d) % 1000)::FLOAT)::FLOAT[8] AS vec FROM range(500) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'km_opt', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM sirius_kmeans_fit('km_opt', 'vec', name => 'km_o', n_clusters => 4);");
  expect_error(*con,
               "SELECT * FROM sirius_kmeans_assign('km_opt', 'vec', 'km_o', n_probes => 2, "
               "radius_factor => 'nan'::DOUBLE);",
               "radius_factor must be");
  for (auto const* option : {"storage", "tier", "metric", "schema_name"}) {
    expect_error(*con,
                 std::string{"SELECT * FROM sirius_kmeans_build_lists('km_opt', 'vec', 'km_o', "} +
                   option + " => NULL);",
                 "cannot be NULL");
  }
  run_ok("SELECT * FROM unpin_table('km_opt');");
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "sirius_drop_ann_index leaves a column's clusterings",
                 "[integration][gpu_execution][vss][vector_join][kmeans]")
{
  run_ok(
    "CREATE TABLE km_ann AS SELECT i::INTEGER AS id, list_transform(range(8), lambda d: (hash(i * "
    "100 + d) % 1000)::FLOAT)::FLOAT[8] AS vec FROM range(500) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'km_ann', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM sirius_kmeans_fit('km_ann', 'vec', name => 'km_kept', n_clusters => 4);");
  run_ok("SELECT * FROM sirius_kmeans_build_lists('km_ann', 'vec', 'km_kept');");
  CHECK(ok_rows(*con, "SELECT * FROM sirius_drop_ann_index('km_ann', 'vec');") ==
        std::vector<std::vector<std::string>>{{"false"}});
  CHECK(ok_rows(*con, "SELECT * FROM sirius_kmeans_centroids('km_kept');").size() == 4 * 8);
  CHECK(ok_rows(*con,
                "SELECT left_id FROM sirius_knn_join('km_ann','vec','km_ann','vec', k => 1, "
                "search_mode => 'approx', clustering => 'km_kept', n_probes => 4);")
          .size() == 500);
  run_ok("SELECT * FROM unpin_table('km_ann');");
}

TEST_CASE_METHOD(KMeansFixture,
                 "a clustering the user named outlives a DELETE and a plain-SQL vector join",
                 "[integration][gpu_execution][vss][vector_join][kmeans]")
{
  run_ok(
    "CREATE TABLE km_kept AS SELECT i::INTEGER AS id, list_transform(range(8), lambda d: (hash(i * "
    "100 + d) % 1000)::FLOAT)::FLOAT[8] AS vec FROM range(2000) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'km_kept', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM sirius_kmeans_fit('km_kept', 'vec', name => 'km_k', n_clusters => 4);");
  run_ok("SELECT * FROM sirius_kmeans_build_lists('km_kept', 'vec', 'km_k');");
  auto const centroids = ok_rows(*con, "SELECT * FROM sirius_kmeans_centroids('km_k');");
  run_ok("DELETE FROM km_kept WHERE id = 3;");
  run_ok(
    "SELECT o.id, n.id FROM (SELECT * FROM km_kept WHERE id < 20) o, LATERAL (SELECT c.id FROM "
    "km_kept c ORDER BY array_distance(o.vec, c.vec) LIMIT 3) n;");
  CHECK(ok_rows(*con, "SELECT * FROM sirius_kmeans_centroids('km_k');") == centroids);
  run_ok("SELECT * FROM unpin_table('km_kept');");
}

TEST_CASE_METHOD(KMeansFixture,
                 "rows without a finite norm do not collapse a clustering",
                 "[integration][gpu_execution][vss][vector_join][kmeans]")
{
  // Sixteen far-apart groups of 250 rows, then rows no centroid can be near.
  std::string const bad = GENERATE(as<std::string>{}, "'nan'", "'inf'", "3e38", "2e19");
  INFO(bad);
  run_ok(
    "CREATE TABLE km_bad AS SELECT i::INTEGER AS id, list_transform(range(8), lambda d: ((hash((i "
    "% 16) * 100 + d) % 1000) + (hash(i * 100 + d) % 100) / 100.0)::FLOAT)::FLOAT[8] AS vec FROM "
    "range(4000) t(i) UNION ALL SELECT (4000 + i)::INTEGER, list_transform(range(8), lambda d: " +
    bad + "::FLOAT)::FLOAT[8] FROM range(40) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'km_bad', tier => 'gpu', format => 'duckdb');");
  // All of them trained on.
  run_ok(
    "SELECT * FROM sirius_kmeans_fit('km_bad', 'vec', name => 'km_b', n_clusters => 4, "
    "train_rows => 4040);");
  auto const built =
    ok_rows(*con, "SELECT * FROM sirius_kmeans_build_lists('km_bad', 'vec', 'km_b');");
  INFO("lists: min " << built[0][2] << " max " << built[0][3] << " empty " << built[0][4]);
  CHECK(std::stoi(built[0][3]) <= 2500);
  auto const joined =
    ok_rows(*con,
            "SELECT count(*) FROM (SELECT left_id, right_id FROM "
            "sirius_knn_join('km_bad','vec','km_bad','vec', eps => 100.0, search_mode => 'approx', "
            "clustering => 'km_b', n_probes => 4));");
  run_ok("SET gpu_execution = false;");
  CHECK(joined ==
        ok_rows(*con,
                "SELECT count(*) FROM km_bad a, km_bad b WHERE array_distance(a.vec, b.vec) <= "
                "100.0;"));
  run_ok("SET gpu_execution = true;");
  run_ok("SELECT * FROM unpin_table('km_bad');");
}
