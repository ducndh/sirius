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
 * @file test_gpu_execution_vector_join_sql_rewrite.cpp
 * @brief Plain-SQL vector joins (no sirius_knn_join call) run as the vector-join operator: each
 *        shape must run on the GPU -- without the rewrite DuckDB's plan for it falls back to the
 *        CPU -- and return what DuckDB returns for the same statement.
 */

#include "duckdb/main/client_config.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/settings.hpp"
#include "duckdb/optimizer/optimizer_extension.hpp"
#include "sirius_context.hpp"
#include "transparent/connection_provenance.hpp"
#include "vss/cuvs_index_cache.hpp"
#include "vss/vector_join_rewrite.hpp"

#include <rmm/error.hpp>

#include <catch.hpp>
#include <duckdb.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/isolated_checkpoint_test.hpp>
#include <utils/log_test_utils.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <utils/scoped_sirius_setting.hpp>
#include <utils/transparent_execution_test_utils.hpp>
#include <utils/vector_join_test_utils.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <source_location>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

using SqlRewriteFixture = sirius::test::GpuExecutionFixture;

namespace {

using sirius::test::vector_join::auto_clustering;
using sirius::test::vector_join::auto_codes;

/// Rows of @p sql, sorted.
std::vector<std::vector<std::string>> sorted_rows(duckdb::Connection& con, const std::string& sql)
{
  auto r = con.Query(sql);
  REQUIRE(r);
  if (r->HasError()) { UNSCOPED_INFO("query error: " << r->GetError()); }
  REQUIRE_FALSE(r->HasError());
  auto rows = sirius::test::GpuExecutionFixture::collect_rows((*r), /*sort=*/true);
  return rows;
}

/// Equal rows, numbers within 1e-4 relative: the GPU scores pairs with a GEMM and DuckDB
/// directly, and the two round differently in the last places.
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

/// Run @p sql on the GPU (asserting it ran there, one rebind and one execution) and on DuckDB,
/// and require the same rounded rows.
void require_gpu_matches_duckdb(duckdb::Connection& con, const std::string& sql)
{
  con.Query("SET gpu_execution = false;");
  auto const expected = sorted_rows(con, sql);
  con.Query("SET gpu_execution = true;");
  auto const before = sirius::test::get_transparent_execution_stats(con);
  auto const got    = sorted_rows(con, sql);
  auto const after  = sirius::test::get_transparent_execution_stats(con);
  UNSCOPED_INFO("query: " << sql);
  sirius::test::require_transparent_execution_delta(before, after, 1, 0, 1);
  REQUIRE(got.size() == expected.size());
  // Every query here leads with the row's ids, so both sides sort into the same order.
  REQUIRE(rows_match(got, expected));
}

/// The same with the CPU fallback off, so a plan the GPU does not run is an error.
void require_gpu_alone_matches_duckdb(duckdb::Connection& con, const std::string& sql)
{
  sirius::test::scoped_sirius_setting const no_fallback{con, "enable_duckdb_fallback", false};
  require_gpu_matches_duckdb(con, sql);
}

/// Correlated subqueries over sr_probe with no vector in them. DuckDB flattens the equality into
/// an ordinary join; the other two keep a delim join when delim_join_as_cte is off.
constexpr std::array<char const*, 3> kCorrelatedPredicates{
  "o.id > (SELECT avg(i.id) FROM sr_probe i WHERE i.cat < o.cat)",
  "o.id >= (SELECT avg(i.id) FROM sr_probe i WHERE i.cat = o.cat)",
  "EXISTS (SELECT 1 FROM sr_probe i WHERE i.cat = o.cat AND i.id <> o.id)"};

/// The three nearest corpus rows of each probe row, which DuckDB binds as a dependent join.
constexpr char const* kPerRowTopK =
  "SELECT o.id AS pid, n.id AS cid, n.d FROM sr_probe o, LATERAL (SELECT c.id, "
  "array_distance(o.vec, c.vec) AS d FROM sr_corpus c ORDER BY d LIMIT 3) n";

/// @p sql answers as DuckDB does, wherever it runs, and the connection takes another query after
/// it.
void require_answer_matches_duckdb(duckdb::Connection& con, std::string const& sql)
{
  UNSCOPED_INFO("query: " << sql);
  con.Query("SET gpu_execution = false;");
  auto const expected = sorted_rows(con, sql);
  con.Query("SET gpu_execution = true;");
  auto const got = sorted_rows(con, sql);
  CHECK(rows_match(got, expected));
  CHECK(sorted_rows(con, "SELECT count(*) FROM sr_probe;")[0][0] == "30");
}

/// Whether delim_join_as_cte has a value of its own on the connection.
bool delim_join_setting_is_set(duckdb::Connection& con)
{
  return duckdb::ClientConfig::GetConfig(*con.context)
    .user_settings.IsSet(duckdb::DelimJoinAsCteSetting::SettingIndex);
}

}  // namespace

// Vectors from a hash, so no two corpus rows share a distance to a probe (ties would make a
// top-k answer a matter of tie-breaking), and a small category column to join and filter on.
class SqlRewriteTables {
 public:
  explicit SqlRewriteTables(SqlRewriteFixture& f) : _f(f)
  {
    // The database's optimizer mask is shared, and an earlier test in a full run can leave it
    // cleared; compressed materialization then wraps small-range columns in functions the GPU
    // plan does not translate, and the queries here run on DuckDB instead. Pin the mask Sirius
    // publishes at load while these tables exist.
    auto& disabled  = duckdb::DBConfig::GetConfig(*f.con->context).options.disabled_optimizers;
    _saved_disabled = disabled;
    disabled.insert(duckdb::OptimizerType::COMPRESSED_MATERIALIZATION);
    auto const vec = [](const std::string& seed) {
      return "list_transform(range(8), lambda d: ((hash(i * 100 + d + " + seed +
             ") % 2000)::FLOAT / 1000.0 - 1.0))::FLOAT[8]";
    };
    f.run_ok("CREATE TABLE sr_corpus AS SELECT i::INTEGER AS id, (i % 20)::INTEGER AS cat, " +
             vec("0") + " AS vec FROM range(20000) t(i);");
    f.run_ok("CREATE TABLE sr_probe AS SELECT i::INTEGER AS id, (i % 20)::INTEGER AS cat, " +
             vec("77777777") + " AS vec FROM range(30) t(i);");
    f.run_ok("CREATE TABLE sr_one AS SELECT 0::INTEGER AS id, " + vec("55555555") +
             " AS vec FROM range(1) t(i);");
    f.run_ok(
      "CREATE TABLE sr_cats AS SELECT i::INTEGER AS cat, 'c' || i AS name FROM range(20) t(i);");
    f.run_ok("CHECKPOINT;");
    for (auto const* t : {"sr_corpus", "sr_probe", "sr_one", "sr_cats"}) {
      f.run_ok(std::string("SELECT * FROM pin_table(name => '") + t +
               "', tier => 'gpu', format => 'duckdb');");
    }
  }
  ~SqlRewriteTables()
  {
    for (auto const* t : {"sr_corpus", "sr_probe", "sr_one", "sr_cats"}) {
      _f.con->Query(std::string("SELECT * FROM unpin_table('") + t + "');");
    }
    duckdb::DBConfig::GetConfig(*_f.con->context).options.disabled_optimizers = _saved_disabled;
  }

 private:
  SqlRewriteFixture& _f;
  std::set<duckdb::OptimizerType> _saved_disabled;
};

TEST_CASE_METHOD(SqlRewriteFixture,
                 "plain-SQL threshold join runs as the vector join",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  // l2 distance bound, the distance read back in the select list.
  require_gpu_matches_duckdb(
    *con,
    "SELECT p.id, c.id, array_distance(p.vec, c.vec) AS d FROM sr_probe p, "
    "sr_corpus c WHERE array_distance(p.vec, c.vec) <= 0.9;");
  // cosine similarity bound, with the distance form of the same pair in the select list.
  require_gpu_matches_duckdb(
    *con,
    "SELECT p.id, c.id, array_cosine_distance(p.vec, c.vec) AS d FROM sr_probe p, sr_corpus c "
    "WHERE array_cosine_similarity(p.vec, c.vec) >= 0.8;");
  // strict comparison and the constant on the left.
  require_gpu_matches_duckdb(*con,
                             "SELECT count(*) FROM sr_probe p, sr_corpus c "
                             "WHERE 0.9 > array_distance(p.vec, c.vec);");
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "count(*) over a threshold join is counted inside the join",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  // The aggregate directly over the join: the join counts, the aggregate sums the batches.
  std::string const counted =
    "SELECT count(*) FROM sr_probe p, sr_corpus c WHERE array_distance(p.vec, c.vec) <= 0.9;";
  require_gpu_matches_duckdb(*con, counted);
  REQUIRE(con->ExtractPlan(counted)->ToString().find("sirius_knn_count_sum") != std::string::npos);
  // The explicit call, a cosine threshold, against the same count on DuckDB.
  std::string const called =
    "SELECT count(*) FROM sirius_knn_join('sr_probe','vec','sr_corpus','vec', metric => "
    "'cosine', join_mode => 'threshold', eps => 0.8);";
  REQUIRE(con->ExtractPlan(called)->ToString().find("sirius_knn_count_sum") != std::string::npos);
  run_ok("SET gpu_execution = false;");
  auto const expected = sorted_rows(*con,
                                    "SELECT count(*) FROM sr_probe p, sr_corpus c "
                                    "WHERE array_cosine_similarity(p.vec, c.vec) >= 0.8;");
  run_ok("SET gpu_execution = true;");
  auto const got = sorted_rows(*con, called);
  REQUIRE(got == expected);
  // Over scanned sides, through the streaming operator: its pieces are the one BIGINT column it
  // declares, so the pipeline's output check finds nothing to warn about.
  {
    sirius::test::scoped_recording_log_sink sink{"warn"};
    auto const scanned = sorted_rows(
      *con,
      "SELECT count(*) FROM sirius_knn_join('sr_probe','vec','sr_corpus','vec', metric => 'l2', "
      "join_mode => 'threshold', eps => 0.9, probe_source => 'scan', build_source => 'scan');");
    run_ok("SET gpu_execution = false;");
    auto const want = sorted_rows(
      *con,
      "SELECT count(*) FROM sr_probe p, sr_corpus c WHERE array_distance(p.vec, c.vec) <= 0.9;");
    run_ok("SET gpu_execution = true;");
    CHECK(scanned == want);
    auto const records = sink.records();
    CHECK(std::none_of(records.begin(), records.end(), [](auto const& r) {
      return r.message.find("column count mismatch") != std::string::npos;
    }));
  }
  // Shapes the pushdown must leave alone still answer: a second aggregate, groups, a filter
  // above the join.
  require_gpu_matches_duckdb(*con,
                             "SELECT count(*), min(array_distance(p.vec, c.vec)) FROM sr_probe "
                             "p, sr_corpus c WHERE array_distance(p.vec, c.vec) <= 0.9;");
  require_gpu_matches_duckdb(*con,
                             "SELECT p.cat, count(*) FROM sr_probe p, sr_corpus c WHERE "
                             "array_distance(p.vec, c.vec) <= 0.9 GROUP BY p.cat;");
  std::string const filtered =
    "SELECT count(*) FROM sr_probe p, sr_corpus c WHERE array_distance(p.vec, c.vec) <= 0.9 "
    "AND p.id <> c.id;";
  require_gpu_matches_duckdb(*con, filtered);
  REQUIRE(con->ExtractPlan(filtered)->ToString().find("sirius_knn_count_sum") == std::string::npos);
  // Over the lists: the count equals the number of pairs the same approximate join returns.
  run_ok("SET vector_join_probes = 2;");
  auto const approx_rows = sorted_rows(
    *con,
    "SELECT p.id, c.id FROM sr_probe p, sr_corpus c WHERE array_distance(p.vec, c.vec) <= 0.9;");
  auto const approx_count = sorted_rows(*con, counted);
  run_ok("RESET vector_join_probes;");
  REQUIRE(approx_count.size() == 1);
  REQUIRE(approx_count[0][0] == std::to_string(approx_rows.size()));
  // Enough probe rows for the kernel to score them in several tiles, so the count crosses tile
  // boundaries (a 512 MB score tile holds 6 400 rows against this corpus).
  run_ok(
    "CREATE TABLE sr_probe_big AS SELECT i::INTEGER AS id, list_transform(range(8), lambda "
    "d: ((hash(i * 100 + d + 31337) % 2000)::FLOAT / 1000.0 - 1.0))::FLOAT[8] AS vec FROM "
    "range(15000) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'sr_probe_big', tier => 'gpu', format => 'duckdb');");
  require_gpu_matches_duckdb(*con,
                             "SELECT count(*) FROM sr_probe_big p, sr_corpus c WHERE "
                             "array_distance(p.vec, c.vec) <= 1.2;");
  con->Query("SELECT * FROM unpin_table('sr_probe_big');");
  run_ok("DROP TABLE sr_probe_big;");
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a count over a vector join with an empty side is DuckDB's",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  // Created before the tables' checkpoint: a scan of a pinned table refuses a later one.
  run_ok("CREATE TABLE sr_probe_none (id INTEGER, cat INTEGER, vec FLOAT[8]);");
  run_ok("CREATE TABLE sr_corpus_none (id INTEGER, cat INTEGER, vec FLOAT[8]);");
  SqlRewriteTables tables(*this);
  for (auto const* t : {"sr_probe_none", "sr_corpus_none"}) {
    run_ok(std::string("SELECT * FROM pin_table(name => '") + t +
           "', tier => 'gpu', format => 'duckdb');");
  }
  auto const duckdb_rows = [&](std::string const& sql) {
    run_ok("SET gpu_execution = false;");
    auto rows = sorted_rows(*con, sql);
    run_ok("SET gpu_execution = true;");
    return rows;
  };
  struct sides {
    char const* probe;
    char const* corpus;
  };
  for (auto const [probe, corpus] : {sides{"sr_probe_none", "sr_corpus"},
                                     sides{"sr_probe", "sr_corpus_none"},
                                     sides{"sr_probe_none", "sr_corpus_none"}}) {
    std::string const pairs = std::string{"FROM "} + probe + " p, " + corpus +
                              " c WHERE array_distance(p.vec, c.vec) <= 0.9";
    for (auto const* sources : {"", ", probe_source => 'scan', build_source => 'scan'"}) {
      std::string const join = std::string{"sirius_knn_join('"} + probe + "','vec','" + corpus +
                               "','vec', metric => 'l2'" + sources;
      INFO(join);
      // The pushed-down count, and the aggregates it leaves to the aggregate operator.
      CHECK(sorted_rows(
              *con, "SELECT count(*) FROM " + join + ", join_mode => 'threshold', eps => 0.9);") ==
            duckdb_rows("SELECT count(*) " + pairs + ";"));
      CHECK(
        sorted_rows(*con,
                    "SELECT count(left_id), sum(left_id), min(distance) FROM " + join +
                      ", join_mode => 'threshold', eps => 0.9, left_output_columns => ['id']);") ==
        duckdb_rows("SELECT count(p.id), sum(p.id), min(array_distance(p.vec, c.vec)) " + pairs +
                    ";"));
      CHECK(sorted_rows(*con,
                        "SELECT left_id, count(*) FROM " + join +
                          ", join_mode => 'threshold', eps => 0.9, left_output_columns => ['id']) "
                          "GROUP BY left_id;")
              .empty());
      CHECK(sorted_rows(*con, "SELECT count(*) FROM " + join + ", k => 5);") ==
            std::vector<std::vector<std::string>>{{"0"}});
    }
    // Plain SQL, a probe filter that leaves no row, and a grouped count.
    require_gpu_matches_duckdb(*con, "SELECT count(*) " + pairs + ";");
    CHECK(sorted_rows(*con, "SELECT count(*) " + pairs + " AND p.id < 0;") ==
          duckdb_rows("SELECT count(*) " + pairs + " AND p.id < 0;"));
    CHECK(sorted_rows(*con, "SELECT p.cat, count(*) " + pairs + " GROUP BY p.cat;") ==
          duckdb_rows("SELECT p.cat, count(*) " + pairs + " GROUP BY p.cat;"));
  }
  // Every probe row filtered out before the join, on a probe that is not empty.
  CHECK(sorted_rows(*con,
                    "SELECT count(*) FROM sr_probe p, sr_corpus c WHERE array_distance(p.vec, "
                    "c.vec) <= 0.9 AND p.id < 0;") == std::vector<std::vector<std::string>>{{"0"}});
  for (auto const* t : {"sr_probe_none", "sr_corpus_none"}) {
    con->Query(std::string("SELECT * FROM unpin_table('") + t + "');");
    run_ok(std::string("DROP TABLE ") + t + ";");
  }
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "an explicit vector join over NULL vectors says so; plain SQL falls back",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  run_ok(
    "CREATE TABLE sr_nulls AS SELECT i::INTEGER AS id, (i % 20)::INTEGER AS cat, CASE WHEN i % 7 = "
    "3 THEN NULL ELSE list_transform(range(8), lambda d: ((hash(i * 100 + d) % 2000)::FLOAT / "
    "1000.0 - 1.0))::FLOAT[8] END AS vec FROM range(2000) t(i);");
  SqlRewriteTables tables(*this);
  for (auto const* side :
       {"'sr_probe','vec','sr_nulls','vec'", "'sr_nulls','vec','sr_corpus','vec'"}) {
    for (auto const* mode : {"k => 5", "join_mode => 'threshold', eps => 0.9"}) {
      std::string const sql = std::string{"SELECT count(*) FROM sirius_knn_join("} + side +
                              ", metric => 'l2', " + mode +
                              ", probe_source => 'scan', build_source => 'scan');";
      INFO(sql);
      auto const error = query_error(sql);
      CHECK(error.find("contains NULL rows") != std::string::npos);
      CHECK(error.find("CUDF failure") == std::string::npos);
    }
  }
  // Plain SQL gives DuckDB's answer, from the CPU when the GPU refuses the rows.
  run_ok("SET gpu_execution = false;");
  auto const expected = sorted_rows(
    *con, "SELECT count(*) FROM sr_probe p, sr_nulls c WHERE array_distance(p.vec, c.vec) <= 0.9;");
  run_ok("SET gpu_execution = true;");
  CHECK(sorted_rows(*con,
                    "SELECT count(*) FROM sr_probe p, sr_nulls c WHERE array_distance(p.vec, "
                    "c.vec) <= 0.9;") == expected);
  run_ok("DROP TABLE sr_nulls;");
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a range on the similarity or the distance runs as the vector join",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  // DuckDB folds two bounds on one expression into a BETWEEN. The join takes the bound that
  // makes it a threshold join and the other is applied to the score it returns.
  SqlRewriteTables tables(*this);
  require_gpu_matches_duckdb(*con,
                             "SELECT p.id, c.id FROM sr_probe p, sr_corpus c "
                             "WHERE array_cosine_similarity(p.vec, c.vec) BETWEEN 0.7 AND 0.9;");
  require_gpu_matches_duckdb(
    *con,
    "SELECT p.id, c.id, array_distance(p.vec, c.vec) AS d FROM sr_probe p, "
    "sr_corpus c WHERE array_distance(p.vec, c.vec) BETWEEN 0.5 AND 0.9;");
  // The upper bound sits above the join, on the score the select list reads.
  require_gpu_matches_duckdb(
    *con,
    "SELECT id, cid FROM (SELECT p.id, c.id AS cid, array_cosine_similarity(p.vec, c.vec) AS s "
    "FROM sr_probe p JOIN sr_corpus c ON array_cosine_similarity(p.vec, c.vec) >= 0.7) WHERE s < "
    "0.9;");
  // Strict on both sides.
  require_gpu_matches_duckdb(*con,
                             "SELECT count(*) FROM sr_probe p, sr_corpus c "
                             "WHERE array_distance(p.vec, c.vec) > 0.5 AND array_distance(p.vec, "
                             "c.vec) < 0.9;");
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "plain-SQL threshold join keeps the corpus-side join and filter",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  require_gpu_matches_duckdb(
    *con,
    "SELECT p.id, c.id, k.name FROM sr_probe p, sr_corpus c, sr_cats k WHERE c.cat = k.cat AND "
    "k.cat < 5 AND array_cosine_similarity(p.vec, c.vec) >= 0.7;");
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "plain-SQL threshold join under a <> join condition runs as the vector join",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  // DuckDB makes `p.cat <> c.cat` the join and the similarity a filter above it; the join keeps
  // nearly every pair, so it becomes a filter over the vector join. `c.cat < 10` is pushed into
  // the corpus scan, and from there into the operator.
  require_gpu_matches_duckdb(
    *con,
    "SELECT p.id, c.id FROM sr_probe p JOIN sr_corpus c ON array_cosine_similarity(p.vec, c.vec) "
    ">= 0.7 WHERE p.cat <> c.cat AND c.cat < 10;");
  // A filtered probe streams in as a relation; a bare pinned one is read from its pin.
  require_gpu_matches_duckdb(
    *con,
    "SELECT p.id, c.id FROM (SELECT * FROM sr_probe WHERE id < 20) p JOIN sr_corpus c ON "
    "array_cosine_similarity(p.vec, c.vec) >= 0.7 WHERE p.cat <> c.cat;");
  // One range condition too, as a self-join counts each pair once; it keeps about half the pairs.
  require_gpu_matches_duckdb(
    *con,
    "SELECT a.id, b.id FROM sr_corpus a JOIN sr_corpus b ON array_distance(a.vec, b.vec) <= 0.6 "
    "WHERE a.id < b.id AND a.cat <> b.cat;");
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "LATERAL top-k with a join DuckDB moved into it runs as the per-row vector join",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  // DuckDB's join order puts the join with sr_cats inside the LATERAL's subquery side.
  require_gpu_matches_duckdb(
    *con,
    "SELECT k.name, count(*), round(avg(n.d), 4) FROM sr_probe p, LATERAL (SELECT c.cat, "
    "array_distance(p.vec, c.vec) AS d FROM sr_corpus c ORDER BY d LIMIT 5) n JOIN sr_cats k ON "
    "n.cat = k.cat WHERE k.cat <> 3 GROUP BY k.name;");
  // A join on a probe column pushed in makes the LATERAL correlated on that column too.
  require_gpu_matches_duckdb(
    *con,
    "SELECT p.id, k.name, n.id FROM sr_probe p, LATERAL (SELECT c.id, c.cat, "
    "array_cosine_similarity(p.vec, c.vec) AS s FROM sr_corpus c ORDER BY s DESC LIMIT 4) n JOIN "
    "sr_cats k ON k.cat = p.cat WHERE n.cat <> p.cat;");
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "LATERAL LIMIT 1 runs as the per-row vector join",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  // DuckDB decorrelates LIMIT 1 without the list and unnest: max(similarity) when only the score
  // is selected, arg_max(value, similarity) otherwise.
  require_gpu_matches_duckdb(
    *con,
    "SELECT p.id, round(t.s, 5) FROM sr_probe p, LATERAL (SELECT array_cosine_similarity(p.vec, "
    "c.vec) AS s FROM sr_corpus c ORDER BY s DESC LIMIT 1) t;");
  require_gpu_matches_duckdb(
    *con,
    "SELECT p.id, t.id, round(t.d, 5) FROM sr_probe p, LATERAL (SELECT c.id, array_distance(p.vec, "
    "c.vec) AS d FROM sr_corpus c WHERE c.cat = 3 ORDER BY d LIMIT 1) t;");
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "LATERAL top-k runs as the per-row vector join",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  require_gpu_matches_duckdb(
    *con,
    "SELECT p.id, n.id, n.d FROM sr_probe p, LATERAL (SELECT c.id, "
    "array_distance(p.vec, c.vec) AS d FROM sr_corpus c ORDER BY d LIMIT 7) n;");
  // A filter inside the subquery restricts the corpus before the top-k, as LATERAL's does.
  require_gpu_matches_duckdb(
    *con,
    "SELECT p.id, n.id FROM sr_probe p, LATERAL (SELECT c.id, array_cosine_similarity(p.vec, "
    "c.vec) AS s FROM sr_corpus c WHERE c.cat = 3 ORDER BY s DESC LIMIT 4) n;");
  // Counting the matches reads none of the join's columns, the probe's vector included.
  require_gpu_matches_duckdb(
    *con,
    "SELECT count(*) FROM sr_probe p, LATERAL (SELECT c.id, array_cosine_similarity(p.vec, "
    "c.vec) AS s FROM sr_corpus c ORDER BY s DESC LIMIT 4) n;");
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "ORDER BY distance to a scalar-subquery vector runs as the vector join",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  require_gpu_matches_duckdb(*con,
                             "SELECT id, array_cosine_distance(vec, (SELECT vec FROM sr_one)) AS d "
                             "FROM sr_corpus ORDER BY d LIMIT 25;");
  // Every row's distance, joined and ranked afterwards.
  require_gpu_matches_duckdb(
    *con,
    "SELECT r.id, k.name, r.d FROM sr_cats k JOIN (SELECT id, cat, array_distance(vec, (SELECT vec "
    "FROM sr_one)) AS d FROM sr_corpus) r ON k.cat = r.cat WHERE k.cat = 7 ORDER BY r.d, r.id "
    "LIMIT 30;");
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a scalar subquery with more than one row still fails",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  auto r = con->Query(
    "SELECT id FROM sr_corpus ORDER BY array_distance(vec, (SELECT vec FROM sr_probe)) LIMIT 3;");
  REQUIRE(r);
  REQUIRE(r->HasError());
  REQUIRE(r->GetError().find("More than one row") != std::string::npos);
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a corpus with a NULL vector keeps its rows when one vector is compared with it",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  run_ok(
    "CREATE TABLE sr_gaps AS SELECT id, CASE WHEN id % 7 <> 3 THEN vec END AS vec FROM "
    "sr_corpus;");
  std::string const distance = "array_distance(c.vec, (SELECT vec FROM sr_probe WHERE id = 7))";
  require_answer_matches_duckdb(*con, "SELECT c.id, " + distance + " FROM sr_gaps c;");
  require_answer_matches_duckdb(
    *con, "SELECT c.id FROM sr_gaps c ORDER BY " + distance + " NULLS LAST LIMIT 5;");
  run_ok("DROP TABLE sr_gaps;");
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a vector read above the join leaves the plan to DuckDB",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  // c.vec itself is selected, which the operator does not emit: no rewrite, and the CPU answer.
  con->Query("SET gpu_execution = false;");
  auto const expected = sorted_rows(*con,
                                    "SELECT p.id, c.vec FROM sr_probe p, sr_corpus c "
                                    "WHERE array_distance(p.vec, c.vec) <= 0.6;");
  con->Query("SET gpu_execution = true;");
  auto const got = sorted_rows(*con,
                               "SELECT p.id, c.vec FROM sr_probe p, sr_corpus c "
                               "WHERE array_distance(p.vec, c.vec) <= 0.6;");
  REQUIRE(got == expected);
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a top-k rewritten under a correlated subquery keeps DuckDB's answer",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  // Vec-H q2's shape, scaled down: the top-k joins beside a correlated subquery that repeats the
  // outer join, under a filter that prunes columns by position. The rewritten operator emits the
  // columns the top-k did, in the same positions, so nothing above it is re-laid out.
  require_gpu_alone_matches_duckdb(
    *con,
    "SELECT r.id, k.name, c.cat, r.d FROM sr_cats k, sr_corpus c, (SELECT id, array_distance(vec, "
    "(SELECT vec FROM sr_one)) AS d FROM sr_corpus ORDER BY d LIMIT 40) r WHERE k.cat = c.cat AND "
    "c.id = r.id AND length(k.name) >= 2 AND c.id >= (SELECT min(c2.id) FROM sr_cats k2, sr_corpus "
    "c2 WHERE k2.cat = c2.cat AND length(k2.name) >= 2 AND c2.cat = c.cat) ORDER BY r.d, r.id;");
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a correlated subquery runs on the GPU whatever vector names its text holds",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  for (std::string const predicate : kCorrelatedPredicates) {
    auto const from = " FROM sr_probe o WHERE " + predicate + ";";
    require_gpu_alone_matches_duckdb(*con, "SELECT o.id" + from);
    require_gpu_alone_matches_duckdb(*con, "SELECT o.id, '<->' AS op" + from);
    require_gpu_alone_matches_duckdb(*con, "SELECT o.id /* array_distance */" + from);
    require_gpu_alone_matches_duckdb(*con, "SELECT o.id AS array_distance_id" + from);
  }
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a top-k or threshold join beside a correlated subquery runs on the GPU",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  for (std::string const predicate : kCorrelatedPredicates) {
    require_gpu_alone_matches_duckdb(
      *con,
      "SELECT o.id, r.id, r.d FROM sr_probe o, (SELECT id, array_distance(vec, (SELECT vec FROM "
      "sr_one)) AS d FROM sr_corpus ORDER BY d LIMIT 5) r WHERE " +
        predicate + ";");
    require_gpu_alone_matches_duckdb(*con,
                                     "SELECT o.id, c.id FROM sr_probe o, sr_corpus c WHERE "
                                     "array_distance(o.vec, c.vec) <= 0.9 AND " +
                                       predicate + ";");
  }
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a correlated subquery that keeps the rows within a distance runs on the GPU",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  require_gpu_alone_matches_duckdb(
    *con,
    "SELECT o.id, n.id FROM sr_probe o, LATERAL (SELECT c.id FROM sr_corpus c WHERE "
    "array_distance(o.vec, c.vec) <= 0.9) n;");
  require_gpu_alone_matches_duckdb(
    *con,
    "SELECT o.id FROM sr_probe o WHERE EXISTS (SELECT 1 FROM sr_corpus c WHERE "
    "array_distance(o.vec, c.vec) <= 0.7);");
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a per-row top-k runs on the GPU however its subquery is written",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  // The probe's vector under another name.
  require_gpu_alone_matches_duckdb(
    *con,
    "SELECT o.id, n.id FROM sr_probe o, LATERAL (SELECT s.id FROM (SELECT c.id, c.vec AS cv, "
    "o.vec AS pv FROM sr_corpus c) s ORDER BY array_distance(s.pv, s.cv) LIMIT 3) n;");
  // The distance computed below the ORDER BY.
  require_gpu_alone_matches_duckdb(
    *con,
    "SELECT o.id, n.id FROM sr_probe o, LATERAL (SELECT s.id FROM (SELECT c.id, "
    "array_distance(o.vec, c.vec) AS d FROM sr_corpus c) s ORDER BY s.d LIMIT 3) n;");
  require_gpu_alone_matches_duckdb(
    *con,
    "SELECT o.id, n.id FROM sr_probe o LEFT JOIN LATERAL (SELECT c.id FROM sr_corpus c ORDER BY "
    "array_distance(o.vec, c.vec) LIMIT 3) n ON true;");
  // Below a CTE that is read twice.
  require_gpu_alone_matches_duckdb(
    *con,
    "WITH q AS MATERIALIZED (SELECT o.id AS pid, n.id AS cid FROM sr_probe o, LATERAL (SELECT "
    "c.id FROM sr_corpus c ORDER BY array_distance(o.vec, c.vec) LIMIT 3) n) SELECT a.pid, b.cid "
    "FROM q a, q b WHERE a.pid = b.pid;");
}

// One setting covers a whole statement. The per-row top-k needs its delim join, and the subquery
// beside it is then a delim join too, which Sirius does not run.
TEST_CASE_METHOD(SqlRewriteFixture,
                 "a per-row top-k beside a correlated subquery is left to DuckDB",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  for (std::string const predicate : kCorrelatedPredicates) {
    auto const sql = std::string(kPerRowTopK) + " WHERE " + predicate + ";";
    INFO(sql);
    expect_plan_fallback_matches_cpu(sql);
    sirius::test::scoped_sirius_setting const no_fallback{*con, "enable_duckdb_fallback", false};
    CHECK(query_error(sql).find("delim join") != std::string::npos);
  }
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a per-row top-k keeps its delim join by every way of running its statement",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  std::string const topk = kPerRowTopK;
  auto const want        = [&] {
    sirius::test::scoped_sirius_setting const cpu{*con, "gpu_execution", false};
    return sorted_rows(*con, topk + ";");
  }();
  run_ok("SET gpu_execution = true;");
  sirius::test::scoped_sirius_setting const no_fallback{*con, "enable_duckdb_fallback", false};
  // The GPU ran: a statement DuckDB runs instead leaves `executions` as it was.
  auto const on_gpu = [&](auto const& run) {
    auto const before = sirius::test::get_transparent_execution_stats(*con);
    run();
    auto const after = sirius::test::get_transparent_execution_stats(*con);
    CHECK(after.executions == before.executions + 1);
    CHECK(after.fallbacks == before.fallbacks);
    CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
  };

  SECTION("a view, whose text the statement does not repeat")
  {
    run_ok("CREATE VIEW sr_nearest AS " + topk + ";");
    on_gpu([&] { CHECK(rows_match(sorted_rows(*con, "SELECT * FROM sr_nearest;"), want)); });
    on_gpu([&] {
      CHECK(rows_match(sorted_rows(*con, "SELECT count(*) FROM sr_nearest;"),
                       {{std::to_string(want.size())}}));
    });
  }
  SECTION("a prepared statement")
  {
    run_ok("PREPARE sr_plain AS " + topk + ";");
    run_ok("PREPARE sr_from AS " + topk + " WHERE o.id >= $1;");
    for (int run = 0; run < 2; ++run) {
      on_gpu([&] { CHECK(rows_match(sorted_rows(*con, "EXECUTE sr_plain;"), want)); });
      on_gpu([&] { CHECK(rows_match(sorted_rows(*con, "EXECUTE sr_from(0);"), want)); });
    }
    auto prepared = con->Prepare(topk + " WHERE o.id >= ?;");
    REQUIRE_FALSE(prepared->HasError());
    on_gpu([&] {
      auto result = prepared->Execute(0);
      REQUIRE_FALSE(result->HasError());
      CHECK(rows_match(collect_rows(*result, /*sort=*/true), want));
    });
  }
  // DuckDB runs these whole, so the plan is what shows that the top-k kept its delim join.
  SECTION("CREATE TABLE AS, INSERT, COPY and EXPLAIN")
  {
    auto const file = temp_db_path + ".parquet";
    auto const copy = "COPY (" + topk + ") TO '" + file + "' (FORMAT parquet)";
    run_ok("CREATE TABLE sr_out AS " + topk + ";");
    run_ok("INSERT INTO sr_out " + topk + ";");
    run_ok(copy + ";");
    run_ok("PREPARE sr_plain AS " + topk + ";");
    for (std::string const statement : {topk,
                                        "CREATE TABLE sr_other AS " + topk,
                                        "INSERT INTO sr_out " + topk,
                                        copy,
                                        std::string("EXECUTE sr_plain")}) {
      auto const plan = con->Query("EXPLAIN " + statement + ";");
      REQUIRE_FALSE(plan->HasError());
      INFO(plan->ToString());
      CHECK(plan->ToString().find("Delim Index") != std::string::npos);
    }
    sirius::test::scoped_sirius_setting const cpu{*con, "gpu_execution", false};
    CHECK(rows_match(sorted_rows(*con, "SELECT DISTINCT * FROM sr_out;"), want));
    CHECK(sorted_rows(*con, "SELECT count(*) FROM sr_out;")[0][0] ==
          std::to_string(2 * want.size()));
    CHECK(rows_match(sorted_rows(*con, "SELECT * FROM read_parquet('" + file + "');"), want));
    std::remove(file.c_str());
  }
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "delim_join_as_cte is changed only while a per-row top-k is planned",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  std::string const topk = kPerRowTopK;
  run_ok("SET gpu_execution = true;");

  SECTION("no value is left on the connection")
  {
    run_ok(topk + ";");
    CHECK_FALSE(delim_join_setting_is_set(*con));
    REQUIRE(con->ExtractPlan(topk));
    CHECK_FALSE(delim_join_setting_is_set(*con));
    run_ok("PREPARE sr_from AS " + topk + " WHERE o.id >= $1;");
    CHECK_FALSE(delim_join_setting_is_set(*con));
    // Planned, and still open.
    {
      auto open = con->Submit(topk + ";");
      REQUIRE_FALSE(open->HasError());
      CHECK_FALSE(delim_join_setting_is_set(*con));
    }
    query_error("SELECT pid, error('stop') FROM (" + topk + ");");
    CHECK_FALSE(delim_join_setting_is_set(*con));
    query_error("SELECT no_such_column FROM (" + topk + ");");
    CHECK_FALSE(delim_join_setting_is_set(*con));
  }
  SECTION("a value the user set wins")
  {
    {
      sirius::test::scoped_sirius_setting const on{*con, "delim_join_as_cte", true};
      expect_plan_fallback_matches_cpu(topk + ";");
      CHECK(sorted_rows(*con, "SELECT current_setting('delim_join_as_cte');")[0][0] == "true");
    }
    {
      sirius::test::scoped_sirius_setting const off{*con, "delim_join_as_cte", false};
      require_gpu_alone_matches_duckdb(*con, topk + ";");
      CHECK(sorted_rows(*con, "SELECT current_setting('delim_join_as_cte');")[0][0] == "false");
    }
  }
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a vector join in a plan Sirius declines elsewhere still runs on DuckDB",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  // The correlated scalar subquery plans as a SINGLE join, which the GPU does not run. The
  // rewritten join has no CPU form, so the rewrite must be undone and DuckDB answer as usual.
  auto const sql =
    "SELECT r.id, k.name, r.d FROM sr_cats k, (SELECT id, cat, array_distance(vec, (SELECT vec "
    "FROM "
    "sr_one)) AS d FROM sr_corpus ORDER BY d LIMIT 40) r WHERE k.cat = r.cat AND r.id = (SELECT "
    "min(c2.id) FROM sr_corpus c2 WHERE c2.cat = k.cat AND c2.id >= r.id) ORDER BY r.d, r.id;";
  con->Query("SET gpu_execution = false;");
  auto const expected = sorted_rows(*con, sql);
  con->Query("SET gpu_execution = true;");
  auto const got = sorted_rows(*con, sql);
  REQUIRE(got.size() == expected.size());
  REQUIRE(rows_match(got, expected));
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "plain SQL searches through cluster lists that answer exactly",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  // FLOAT32 lists (these values are not bytes) answer exactly once every cluster is probed, but
  // hold the same bytes as the pin, so by cost the rewrite keeps brute force: the prune
  // statistics, which only the clustered search records, stay put. Forced through the lists they
  // move, and the answers stay DuckDB's. The lists hold rows as they are, not unit rows, so a
  // cosine join keeps the exact GEMM either way.
  run_ok("SELECT * FROM sirius_kmeans_fit('sr_corpus','vec', name => 'sr_c', n_clusters => 8);");
  run_ok("SELECT * FROM sirius_kmeans_build_lists('sr_corpus','vec','sr_c');");
  auto const unforced = sirius::test::get_vector_join_prune_stats(*con);
  require_gpu_matches_duckdb(
    *con,
    "SELECT p.id, n.id, n.d FROM sr_probe p, LATERAL (SELECT c.id, "
    "array_distance(p.vec, c.vec) AS d FROM sr_corpus c ORDER BY d LIMIT 7) n;");
  CHECK(sirius::test::get_vector_join_prune_stats(*con).pairs_exhaustive ==
        unforced.pairs_exhaustive);
  ::setenv("SIRIUS_VSS_ACCESS_PATH", "lists", 1);
  struct unset_on_exit {
    ~unset_on_exit() { ::unsetenv("SIRIUS_VSS_ACCESS_PATH"); }
  } unset_access_path;
  auto const before = sirius::test::get_vector_join_prune_stats(*con);
  require_gpu_matches_duckdb(
    *con,
    "SELECT p.id, n.id, n.d FROM sr_probe p, LATERAL (SELECT c.id, "
    "array_distance(p.vec, c.vec) AS d FROM sr_corpus c ORDER BY d LIMIT 7) n;");
  auto const topk = sirius::test::get_vector_join_prune_stats(*con);
  CHECK(topk.pairs_exhaustive > before.pairs_exhaustive);
  CHECK(topk.pairs_scored - before.pairs_scored == topk.pairs_exhaustive - before.pairs_exhaustive);
  require_gpu_matches_duckdb(*con,
                             "SELECT p.id, c.id FROM sr_probe p, sr_corpus c "
                             "WHERE array_distance(p.vec, c.vec) <= 0.9;");
  auto const radius = sirius::test::get_vector_join_prune_stats(*con);
  CHECK(radius.pairs_exhaustive > topk.pairs_exhaustive);
  require_gpu_matches_duckdb(
    *con,
    "SELECT p.id, n.id FROM sr_probe p, LATERAL (SELECT c.id, array_cosine_similarity(p.vec, "
    "c.vec) AS s FROM sr_corpus c ORDER BY s DESC LIMIT 4) n;");
  CHECK(sirius::test::get_vector_join_prune_stats(*con).pairs_exhaustive ==
        radius.pairs_exhaustive);
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a band join can run as a vector join with the band as a filter",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  // Two range conditions between the sides (a band) next to a distance threshold;
  // SIRIUS_VSS_BAND_VECTOR_FIRST=1 takes the vector join first with the band as a filter whatever
  // the estimate says, on the GPU, with DuckDB's answer.
  SqlRewriteTables tables(*this);
  ::setenv("SIRIUS_VSS_BAND_VECTOR_FIRST", "1", 1);
  struct unset_on_exit {
    ~unset_on_exit() { ::unsetenv("SIRIUS_VSS_BAND_VECTOR_FIRST"); }
  } unset_band;
  require_gpu_matches_duckdb(*con,
                             "SELECT p.id, c.id FROM sr_probe p JOIN sr_corpus c ON "
                             "c.cat BETWEEN p.cat - 2 AND p.cat + 2 "
                             "WHERE array_distance(p.vec, c.vec) <= 0.9;");
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a self-join DuckDB shares as a materialized CTE is still rewritten",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  // The same relation on both sides (probe joined to its category, twice): DuckDB's common-subplan
  // pass turns it into a CTE scanned twice, which carries no vectors to search until the rewrite
  // puts it back in place.
  SqlRewriteTables tables(*this);
  require_gpu_matches_duckdb(*con,
                             "SELECT a.id, b.id FROM sr_probe a JOIN sr_cats ca ON a.cat = ca.cat "
                             "JOIN sr_probe b ON array_distance(a.vec, b.vec) <= 1.5 "
                             "JOIN sr_cats cb ON b.cat = cb.cat WHERE a.id < b.id;");
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a band join's own statistics decide whether the vector join goes first",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  // cat is 0..19, so a +-2 band keeps about 4/19 of the pairs: vector join first, on the GPU. id
  // is 0..19,999, so a band one wide keeps about 1/20,000: left to DuckDB's band join, same answer.
  SqlRewriteTables tables(*this);
  require_gpu_matches_duckdb(*con,
                             "SELECT p.id, c.id FROM sr_probe p JOIN sr_corpus c ON "
                             "c.cat BETWEEN p.cat - 2 AND p.cat + 2 "
                             "WHERE array_distance(p.vec, c.vec) <= 0.9;");

  auto const narrow =
    "SELECT p.id, c.id FROM sr_probe p JOIN sr_corpus c ON "
    "c.id BETWEEN p.id * 600 AND p.id * 600 + 1 WHERE array_distance(p.vec, c.vec) <= 3.0;";
  con->Query("SET gpu_execution = false;");
  auto const expected = sorted_rows(*con, narrow);
  con->Query("SET gpu_execution = true;");
  auto const before = sirius::test::get_transparent_execution_stats(*con);
  auto const got    = sorted_rows(*con, narrow);
  auto const after  = sirius::test::get_transparent_execution_stats(*con);
  sirius::test::require_transparent_execution_delta(before, after, 0, 1, 0);
  REQUIRE(!expected.empty());
  REQUIRE(rows_match(got, expected));
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "SET vector_join_probes makes a plain SQL join approximate through the lists",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  run_ok("SELECT * FROM sirius_kmeans_fit('sr_corpus','vec', name => 'sr_c', n_clusters => 8);");
  run_ok("SELECT * FROM sirius_kmeans_build_lists('sr_corpus','vec','sr_c');");
  struct reset_on_exit {
    duckdb::Connection& con;
    ~reset_on_exit()
    {
      con.Query("RESET vector_join_probes;");
      con.Query("RESET vector_join_clustering;");
    }
  } reset{*con};
  // Ids are row positions, so the table function's answer reads as the plain SQL one does.
  auto const topk_sql =
    "SELECT p.id, n.id, n.d FROM sr_probe p, LATERAL (SELECT c.id, array_distance(p.vec, c.vec) "
    "AS d FROM sr_corpus c ORDER BY d LIMIT 7) n;";
  auto const radius_sql =
    "SELECT p.id, c.id FROM sr_probe p, sr_corpus c WHERE array_distance(p.vec, c.vec) <= 0.9;";
  auto const tvf = [](std::string const& args) {
    return "sirius_knn_join('sr_probe','vec','sr_corpus','vec', search_mode => 'approx', "
           "clustering => 'sr_c', n_probes => 2, " +
           args + ")";
  };
  auto const topk_tvf =
    sorted_rows(*con, "SELECT left_id, right_id, distance FROM " + tvf("k => 7") + ";");
  auto const radius_tvf = sorted_rows(
    *con, "SELECT left_id, right_id FROM " + tvf("join_mode => 'threshold', eps => 0.9") + ";");

  run_ok("SET vector_join_probes = 2;");
  for (auto const& [sql, expected] :
       {std::pair{topk_sql, topk_tvf}, std::pair{radius_sql, radius_tvf}}) {
    auto const before = sirius::test::get_transparent_execution_stats(*con);
    auto const got    = sorted_rows(*con, sql);
    UNSCOPED_INFO("query: " << sql);
    sirius::test::require_transparent_execution_delta(
      before, sirius::test::get_transparent_execution_stats(*con), 1, 0, 1);
    REQUIRE(rows_match(got, expected));
  }
  // Two of eight clusters drop some true neighbours, so the approximate answer is not DuckDB's.
  con->Query("SET gpu_execution = false;");
  auto const exact = sorted_rows(*con, topk_sql);
  con->Query("SET gpu_execution = true;");
  CHECK_FALSE(rows_match(topk_tvf, exact));

  // Naming the clustering selects the same lists; a name that is not this column's is ignored.
  run_ok("SET vector_join_clustering = 'sr_c';");
  CHECK(rows_match(sorted_rows(*con, topk_sql), topk_tvf));
  run_ok("SET vector_join_clustering = 'no_such_clustering';");
  CHECK(rows_match(sorted_rows(*con, topk_sql), topk_tvf));

  // Every cluster probed, or the setting back at 0, is the exact answer again.
  run_ok("SET vector_join_probes = 8;");
  require_gpu_matches_duckdb(*con, topk_sql);
  run_ok("RESET vector_join_probes;");
  require_gpu_matches_duckdb(*con, topk_sql);
  require_gpu_matches_duckdb(*con, radius_sql);
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "SET vector_join_probes with no lists builds them inside the query",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  // No clustering exists for the corpus: the setting has the rewrite fit one and write its lists
  // inside the statement, then search ceil(c * sqrt(N)) of them: for 4,000 rows the cost model
  // weighs a quarter of sqrt(4,000) = 63 up to 63 (more would leave a cluster under 256 rows), and
  // 30 probe rows cannot repay more than the fewest, 15; c = 0.25 is ceil(0.25 * 3.87) = 1 of them.
  // The lists stay, so the table function over the auto-built clustering returns the same answer,
  // and a c that reaches every cluster (c >= sqrt(N)) is DuckDB's.
  SqlRewriteTables tables(*this);
  auto const bytes = [](const std::string& seed) {
    return "list_transform(range(16), lambda d: (hash(i * 100 + d + " + seed +
           ") % 256)::FLOAT)::FLOAT[16]";
  };
  run_ok("CREATE TABLE sr_fresh AS SELECT i::INTEGER AS id, " + bytes("0") +
         " AS vec FROM range(4000) t(i);");
  run_ok("CREATE TABLE sr_fresh_probe AS SELECT i::INTEGER AS id, " + bytes("9999") +
         " AS vec FROM range(30) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'sr_fresh', tier => 'gpu', format => 'duckdb');");
  struct reset_on_exit {
    duckdb::Connection& con;
    ~reset_on_exit() { con.Query("RESET vector_join_probes;"); }
  } reset{*con};
  auto const sql =
    "SELECT p.id, n.id, n.d FROM sr_fresh_probe p, LATERAL (SELECT c.id, "
    "array_distance(p.vec, c.vec) AS d FROM sr_fresh c ORDER BY d LIMIT 5) n;";
  run_ok("SET vector_join_probes = 0.25;");
  auto const before = sirius::test::get_transparent_execution_stats(*con);
  auto const got    = sorted_rows(*con, sql);
  sirius::test::require_transparent_execution_delta(
    before, sirius::test::get_transparent_execution_stats(*con), 1, 0, 1);
  auto centroids = con->Query(
    "SELECT count(DISTINCT cluster_id) FROM "
    "sirius_kmeans_centroids('" +
    auto_clustering(*con, "sr_fresh") + "');");
  REQUIRE_FALSE(centroids->HasError());
  auto const n_clusters = centroids->Collection().GetValue(0, 0).GetValue<std::int64_t>();
  REQUIRE(n_clusters == 15);
  auto const tvf = sorted_rows(
    *con,
    "SELECT left_id, right_id, distance FROM sirius_knn_join('sr_fresh_probe','vec','sr_fresh',"
    "'vec', probe_source => 'scan', search_mode => 'approx', "
    "clustering => '" +
      auto_clustering(*con, "sr_fresh") + "', n_probes => 1, k => 5);");
  REQUIRE(rows_match(got, tvf));
  run_ok("SET vector_join_probes = " + std::to_string(n_clusters) + ";");
  require_gpu_matches_duckdb(*con, sql);
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "vector_join_clusters sets the count of an in-query build, and probes follow it",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  // An explicit vector_join_clusters builds that many lists and searches c of them, a count of
  // clusters rounded up: c = 2 is 2 of 252, c = 2.5 is 3. With the setting back at 0 the kept
  // lists are Sirius's own, and c is a multiple of the square root of their count:
  // c = 0.25 is ceil(0.25 * sqrt(252)) = 4 of 252, and c = 16 (past sqrt(252) = 15.9) all of them.
  SqlRewriteTables tables(*this);
  auto const bytes = [](const std::string& seed) {
    return "list_transform(range(16), lambda d: (hash(i * 100 + d + " + seed +
           ") % 256)::FLOAT)::FLOAT[16]";
  };
  run_ok("CREATE TABLE sr_count AS SELECT i::INTEGER AS id, " + bytes("0") +
         " AS vec FROM range(4000) t(i);");
  run_ok("CREATE TABLE sr_count_probe AS SELECT i::INTEGER AS id, " + bytes("9999") +
         " AS vec FROM range(30) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'sr_count', tier => 'gpu', format => 'duckdb');");
  struct reset_on_exit {
    duckdb::Connection& con;
    ~reset_on_exit()
    {
      con.Query("RESET vector_join_probes;");
      con.Query("RESET vector_join_clusters;");
    }
  } reset{*con};
  auto const sql =
    "SELECT p.id, n.id, n.d FROM sr_count_probe p, LATERAL (SELECT c.id, "
    "array_distance(p.vec, c.vec) AS d FROM sr_count c ORDER BY d LIMIT 5) n;";
  auto const tvf = [&](int probes) {
    return sorted_rows(
      *con,
      "SELECT left_id, right_id, distance FROM sirius_knn_join('sr_count_probe','vec','sr_count',"
      "'vec', probe_source => 'scan', search_mode => 'approx', "
      "clustering => '" +
        auto_clustering(*con, "sr_count") + "', n_probes => " + std::to_string(probes) +
        ", k => 5);");
  };
  run_ok("SET vector_join_clusters = 252;");
  run_ok("SET vector_join_probes = 2;");
  auto const fixed = sorted_rows(*con, sql);
  auto centroids   = con->Query(
    "SELECT count(DISTINCT cluster_id) FROM "
      "sirius_kmeans_centroids('" +
    auto_clustering(*con, "sr_count") + "');");
  REQUIRE_FALSE(centroids->HasError());
  REQUIRE(centroids->Collection().GetValue(0, 0).GetValue<std::int64_t>() == 252);
  auto const two = tvf(2), three = tvf(3), four = tvf(4);
  REQUIRE_FALSE(rows_match(two, four));
  REQUIRE_FALSE(rows_match(two, three));
  CHECK(rows_match(fixed, two));
  run_ok("SET vector_join_probes = 2.5;");
  CHECK(rows_match(sorted_rows(*con, sql), three));

  run_ok("RESET vector_join_clusters;");
  run_ok("SET vector_join_probes = 0.25;");
  CHECK(rows_match(sorted_rows(*con, sql), four));
  run_ok("SET vector_join_probes = 16;");
  require_gpu_matches_duckdb(*con, sql);
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "vector_join_probes = c visits ceil(c * sqrt(N)) of the N clusters Sirius sized",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  // 4,096 clusters of 65,536 rows, built under vector_join_clusters (c = 8 is then 8 clusters)
  // and kept under Sirius's own name. With vector_join_clusters back at 0 the rewrite takes N
  // from the lists: c = 0.5 visits ceil(0.5 * sqrt(4096)) = 32 of them, c = 64 (= sqrt(4096))
  // every one, the exact answer. A negative c is refused and leaves the setting as it was; c = 0 is
  // the exact join, with no lists searched approximately. The rows are not bytes, so the lists are
  // FLOAT16 with their FP32 rows, every candidate re-scored: no ties to break differently from
  // DuckDB.
  SqlRewriteTables tables(*this);
  auto const floats = [](const std::string& seed) {
    return "list_transform(range(16), lambda d: ((hash(i * 100 + d + " + seed +
           ") % 100000) / 977.0)::FLOAT)::FLOAT[16]";
  };
  run_ok("CREATE TABLE sr_c4k AS SELECT i::INTEGER AS id, " + floats("0") +
         " AS vec FROM range(65536) t(i);");
  run_ok("CREATE TABLE sr_c4k_probe AS SELECT i::INTEGER AS id, " + floats("9999") +
         " AS vec FROM range(30) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'sr_c4k', tier => 'gpu', format => 'duckdb');");
  struct reset_on_exit {
    duckdb::Connection& con;
    ~reset_on_exit()
    {
      con.Query("RESET vector_join_probes;");
      con.Query("RESET vector_join_clusters;");
    }
  } reset{*con};
  auto const sql =
    "SELECT p.id, n.id, n.d FROM sr_c4k_probe p, LATERAL (SELECT c.id, "
    "array_distance(p.vec, c.vec) AS d FROM sr_c4k c ORDER BY d LIMIT 5) n;";
  // The rewrite's "searching ... through X of the Y clusters" lines while @p run runs.
  auto const probe_lines = [](auto&& run) {
    sirius::test::scoped_recording_log_sink log{"info"};
    run();
    std::vector<std::string> lines;
    for (auto const& r : log.records()) {
      if (r.message.find("(vector_join_probes") != std::string::npos) {
        lines.push_back(r.message);
      }
    }
    return lines;
  };
  auto const require_through = [](std::vector<std::string> const& lines, std::string const& what) {
    REQUIRE_FALSE(lines.empty());
    for (auto const& line : lines) {
      UNSCOPED_INFO("log: " << line);
      CHECK(line.find("searching 'sr_c4k' through " + what + " clusters") != std::string::npos);
    }
  };

  run_ok("SET vector_join_clusters = 4096;");
  run_ok("SET vector_join_probes = 8;");
  require_through(probe_lines([&] { (void)sorted_rows(*con, sql); }), "8 of the 4096");
  auto centroids = con->Query("SELECT count(DISTINCT cluster_id) FROM sirius_kmeans_centroids('" +
                              auto_clustering(*con, "sr_c4k") + "');");
  REQUIRE_FALSE(centroids->HasError());
  REQUIRE(centroids->Collection().GetValue(0, 0).GetValue<std::int64_t>() == 4096);
  run_ok("RESET vector_join_clusters;");

  run_ok("SET vector_join_probes = 0.5;");
  std::vector<std::vector<std::string>> half;
  require_through(probe_lines([&] { half = sorted_rows(*con, sql); }), "32 of the 4096");
  auto const tvf32 = sorted_rows(
    *con,
    "SELECT left_id, right_id, distance FROM sirius_knn_join('sr_c4k_probe','vec','sr_c4k','vec', "
    "probe_source => 'scan', search_mode => 'approx', clustering => '" +
      auto_clustering(*con, "sr_c4k") +
      "', "
      "n_probes => 32, k => 5);");
  CHECK(rows_match(half, tvf32));

  run_ok("SET vector_join_probes = 64;");
  require_through(probe_lines([&] { require_gpu_matches_duckdb(*con, sql); }), "4096 of the 4096");

  for (auto const* bad : {"-1", "-0.5", "'nan'"}) {
    auto const r = con->Query(std::string("SET vector_join_probes = ") + bad + ";");
    REQUIRE(r->HasError());
    UNSCOPED_INFO("SET vector_join_probes = " << bad << ": " << r->GetError());
    CHECK(r->GetError().find("vector_join_probes must be a number >= 0") != std::string::npos);
  }
  auto const kept = con->Query("SELECT current_setting('vector_join_probes');");
  REQUIRE_FALSE(kept->HasError());
  CHECK(kept->Collection().GetValue(0, 0).GetValue<double>() == 64.0);

  run_ok("SET vector_join_probes = 0;");
  CHECK(probe_lines([&] { require_gpu_matches_duckdb(*con, sql); }).empty());
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a large batch of pairs reads a host-pinned corpus's columns chunk by chunk",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  // 30,000 probe rows x top-10 is 300,000 values per corpus column, past what a task gathers
  // straight from host memory, so each task copies in the corpus chunks its neighbours fall in
  // (three row groups here) on the reservation it was admitted with. Both columns of a pair
  // must come from the same corpus row, and a few probe rows' pairs must be DuckDB's.
  SqlRewriteTables tables(*this);
  run_ok(
    "CREATE TABLE sr_wide AS SELECT i::INTEGER AS id, (i * 7 + 3)::BIGINT AS tag, "
    "[sin(i)::FLOAT, cos(i * 1.3)::FLOAT, sin(i * 0.7)::FLOAT, cos(i * 0.31)::FLOAT]::FLOAT[4] "
    "AS vec FROM range(300000) t(i);");
  run_ok(
    "CREATE TABLE sr_wide_probe AS SELECT i::INTEGER AS id, "
    "[sin(i * 2.1)::FLOAT, cos(i * 0.9)::FLOAT, sin(i * 1.7)::FLOAT, cos(i * 0.53)::FLOAT]"
    "::FLOAT[4] AS vec FROM range(30000) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'sr_wide', tier => 'host', format => 'duckdb');");
  std::string const pairs =
    " FROM sr_wide_probe p, LATERAL (SELECT c.id, c.tag, array_distance(p.vec, c.vec) AS d "
    "FROM sr_wide c ORDER BY d LIMIT 10) n";
  auto const before = sirius::test::get_transparent_execution_stats(*con);
  auto const got    = sorted_rows(
    *con,
    "SELECT count(*), sum((n.tag - n.id * 7 - 3) * (n.tag - n.id * 7 - 3)), min(n.id) >= 0, "
       "max(n.id) < 300000" +
      pairs + ";");
  sirius::test::require_transparent_execution_delta(
    before, sirius::test::get_transparent_execution_stats(*con), 1, 0, 1);
  REQUIRE(got.size() == 1);
  CHECK(got[0][0] == "300000");
  CHECK(got[0][1] == "0");
  CHECK(got[0][2] == "true");
  CHECK(got[0][3] == "true");
  require_gpu_matches_duckdb(*con, "SELECT p.id, n.id, n.tag" + pairs + " WHERE p.id < 20;");
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a join over a pinned corpus with no lists can build them inside the query",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  // With no lists, SIRIUS_VSS_ACCESS_PATH=lists has the rewrite write the exact join's compact
  // layout first -- one list of codes, no clustering to fit -- (as SIRIUS_VSS_BUILD_IN_QUERY=1 does
  // when the cost model says it pays), then search it whole: DuckDB's answer, and the list stays
  // for later queries under its own name, apart from the approximate join's partitions.
  // Byte values and a width of 16, so the codes are UINT8 and searched exactly.
  SqlRewriteTables tables(*this);
  auto const bytes = [](const std::string& seed) {
    return "list_transform(range(16), lambda d: (hash(i * 100 + d + " + seed +
           ") % 256)::FLOAT)::FLOAT[16]";
  };
  run_ok("CREATE TABLE sr_bytes AS SELECT i::INTEGER AS id, " + bytes("0") +
         " AS vec FROM range(4000) t(i);");
  run_ok("CREATE TABLE sr_bytes_probe AS SELECT i::INTEGER AS id, " + bytes("9999") +
         " AS vec FROM range(30) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'sr_bytes', tier => 'gpu', format => 'duckdb');");
  ::setenv("SIRIUS_VSS_ACCESS_PATH", "lists", 1);
  struct unset_on_exit {
    ~unset_on_exit() { ::unsetenv("SIRIUS_VSS_ACCESS_PATH"); }
  } unset_access_path;
  auto const before = sirius::test::get_vector_join_prune_stats(*con);
  require_gpu_matches_duckdb(
    *con,
    "SELECT p.id, n.id, n.d FROM sr_bytes_probe p, LATERAL (SELECT c.id, "
    "array_distance(p.vec, c.vec) AS d FROM sr_bytes c ORDER BY d LIMIT 5) n;");
  CHECK(sirius::test::get_vector_join_prune_stats(*con).pairs_exhaustive > before.pairs_exhaustive);
  auto centroids = con->Query(
    "SELECT count(DISTINCT cluster_id) FROM "
    "sirius_kmeans_centroids('" +
    auto_codes(*con, "sr_bytes") + "');");
  REQUIRE_FALSE(centroids->HasError());
  CHECK(centroids->Collection().GetValue(0, 0).GetValue<std::int64_t>() == 1);

  // An approximate join does not take the single list for its partitions: it builds its own.
  run_ok("SET vector_join_probes = 2;");
  struct reset_on_exit {
    duckdb::Connection& c;
    ~reset_on_exit() { c.Query("RESET vector_join_probes;"); }
  } reset_probes{*con};
  auto const approx = con->Query(
    "SELECT count(*) FROM (SELECT p.id, n.id FROM sr_bytes_probe p, LATERAL (SELECT c.id, "
    "array_distance(p.vec, c.vec) AS d FROM sr_bytes c ORDER BY d LIMIT 5) n);");
  REQUIRE_FALSE(approx->HasError());
  CHECK(approx->Collection().GetValue(0, 0).GetValue<std::int64_t>() == 30 * 5);
  auto partitions = con->Query(
    "SELECT count(DISTINCT cluster_id) FROM "
    "sirius_kmeans_centroids('" +
    auto_clustering(*con, "sr_bytes") + "');");
  REQUIRE_FALSE(partitions->HasError());
  CHECK(partitions->Collection().GetValue(0, 0).GetValue<std::int64_t>() > 1);
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "lists built inside the query over float vectors answer exactly",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  // Values that are not bytes: the lists the query builds are FLOAT16 with their FP32 rows, and
  // every candidate is re-scored in FP32, so the answer is DuckDB's.
  SqlRewriteTables tables(*this);
  auto const floats = [](const std::string& seed) {
    return "list_transform(range(16), lambda d: ((hash(i * 100 + d + " + seed +
           ") % 100000) / 977.0)::FLOAT)::FLOAT[16]";
  };
  run_ok("CREATE TABLE sr_floats AS SELECT i::INTEGER AS id, " + floats("0") +
         " AS vec FROM range(4000) t(i);");
  run_ok("CREATE TABLE sr_floats_probe AS SELECT i::INTEGER AS id, " + floats("9999") +
         " AS vec FROM range(30) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'sr_floats', tier => 'gpu', format => 'duckdb');");
  ::setenv("SIRIUS_VSS_ACCESS_PATH", "lists", 1);
  struct unset_on_exit {
    ~unset_on_exit() { ::unsetenv("SIRIUS_VSS_ACCESS_PATH"); }
  } unset_access_path;
  auto const before = sirius::test::get_vector_join_prune_stats(*con);
  require_gpu_matches_duckdb(
    *con,
    "SELECT p.id, n.id, n.d FROM sr_floats_probe p, LATERAL (SELECT c.id, "
    "array_distance(p.vec, c.vec) AS d FROM sr_floats c ORDER BY d LIMIT 5) n;");
  CHECK(sirius::test::get_vector_join_prune_stats(*con).pairs_exhaustive > before.pairs_exhaustive);
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "INT8 codes built inside the query over float vectors answer exactly",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  // SIRIUS_VSS_EXACT_CODES=int8 stands for the cost model preferring INT8 codes, which it does
  // only for joins far larger than a test's: the per-row top-k join's codes are then rotated INT8,
  // every candidate is re-scored in FP32, and the answer is DuckDB's. The codes stay for the next
  // statement. A join their search does not run (a threshold join here) does not take them: it
  // writes FLOAT16 codes in their place, which the top-k join then searches too.
  SqlRewriteTables tables(*this);
  auto const floats = [](const std::string& seed) {
    return "list_transform(range(32), lambda d: ((hash(i * 100 + d + " + seed +
           ") % 100000) / 977.0)::FLOAT)::FLOAT[32]";
  };
  run_ok("CREATE TABLE sr_f8 AS SELECT i::INTEGER AS id, " + floats("0") +
         " AS vec FROM range(4000) t(i);");
  run_ok("CREATE TABLE sr_f8_probe AS SELECT i::INTEGER AS id, " + floats("9999") +
         " AS vec FROM range(30) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'sr_f8', tier => 'gpu', format => 'duckdb');");
  ::setenv("SIRIUS_VSS_ACCESS_PATH", "lists", 1);
  ::setenv("SIRIUS_VSS_EXACT_CODES", "int8", 1);
  struct unset_on_exit {
    ~unset_on_exit()
    {
      ::unsetenv("SIRIUS_VSS_ACCESS_PATH");
      ::unsetenv("SIRIUS_VSS_EXACT_CODES");
    }
  } unset_env;
  std::string const top_k =
    "SELECT p.id, n.id, n.d FROM sr_f8_probe p, LATERAL (SELECT c.id, "
    "array_distance(p.vec, c.vec) AS d FROM sr_f8 c ORDER BY d LIMIT 5) n;";
  auto const before = sirius::test::get_vector_join_prune_stats(*con);
  require_gpu_matches_duckdb(*con, top_k);
  CHECK(sirius::test::get_vector_join_prune_stats(*con).pairs_exhaustive > before.pairs_exhaustive);
  require_gpu_matches_duckdb(*con, top_k);
  require_gpu_matches_duckdb(
    *con,
    "SELECT p.id, c.id FROM sr_f8_probe p JOIN sr_f8 c ON array_distance(p.vec, c.vec) < 120.0;");
  require_gpu_matches_duckdb(*con, top_k);
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a probe row outside float16's range is searched in FP32 over float16 lists",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  // Probe row 7 has a component of 70,000, which float16 rounds to infinity: the bounded FP16
  // search gave its pairs NaN filter values, which no limit admits, and dropped every one of them
  // without an error. Its batch is searched in FP32 instead, from the kept FP32 rows, so each
  // answer is DuckDB's: through the exact join's single FLOAT16 list, through partitions all
  // probed, and for the inner product (which refused such a probe). The corpus's first component
  // is 15 * id, under 60,000 (inside float16's range, so its lists build), which keeps row 7's
  // neighbours far apart; the rest are not bytes, so the lists are FLOAT16.
  SqlRewriteTables tables(*this);
  run_ok(
    "CREATE TABLE sr_wide16 AS SELECT i::INTEGER AS id, list_transform(range(16), lambda d: "
    "(CASE WHEN d = 0 THEN i * 15.0 ELSE (hash(i * 100 + d) % 100000) / 977.0 END)::FLOAT)"
    "::FLOAT[16] AS vec FROM range(4000) t(i);");
  run_ok(
    "CREATE TABLE sr_wide16_probe AS SELECT i::INTEGER AS id, list_transform(range(16), lambda "
    "d: (CASE WHEN i = 7 AND d = 0 THEN 70000.0 ELSE (hash(i * 100 + d + 9999) % 100000) / 977.0 "
    "END)::FLOAT)::FLOAT[16] AS vec FROM range(30) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'sr_wide16', tier => 'gpu', format => 'duckdb');");
  struct reset_on_exit {
    duckdb::Connection& con;
    ~reset_on_exit()
    {
      ::unsetenv("SIRIUS_VSS_ACCESS_PATH");
      con.Query("RESET vector_join_probes;");
    }
  } reset{*con};
  auto const lateral =
    "SELECT p.id, n.id, n.d FROM sr_wide16_probe p, LATERAL (SELECT c.id, "
    "array_distance(p.vec, c.vec) AS d FROM sr_wide16 c ORDER BY d LIMIT 5) n;";
  // Row 7 is 10,015 or more from every row, the others mostly under 10,600 from a few hundred.
  auto const threshold =
    "SELECT p.id, c.id FROM sr_wide16_probe p, sr_wide16 c WHERE "
    "array_distance(p.vec, c.vec) <= 10600.0;";
  auto const lateral_ip =
    "SELECT p.id, n.id, n.s FROM sr_wide16_probe p, LATERAL (SELECT c.id, "
    "array_inner_product(p.vec, c.vec) AS s FROM sr_wide16 c ORDER BY s DESC LIMIT 5) n;";
  auto const fell_back = [](auto&& run) {
    sirius::test::scoped_recording_log_sink log{"info"};
    run();
    for (auto const& r : log.records()) {
      if (r.message.find("outside float16's range; searching this batch") != std::string::npos) {
        return true;
      }
    }
    return false;
  };
  auto const has_rows_of_7 = [&](std::string const& sql) {
    con->Query("SET gpu_execution = false;");
    auto const rows = sorted_rows(*con, sql);
    con->Query("SET gpu_execution = true;");
    return std::any_of(rows.begin(), rows.end(), [](auto const& r) { return r[0] == "7"; });
  };
  REQUIRE(has_rows_of_7(lateral));
  REQUIRE(has_rows_of_7(threshold));

  ::setenv("SIRIUS_VSS_ACCESS_PATH", "lists", 1);
  CHECK(fell_back([&] { require_gpu_matches_duckdb(*con, lateral); }));
  auto codes = con->Query(
    "SELECT count(DISTINCT cluster_id) FROM "
    "sirius_kmeans_centroids('" +
    auto_codes(*con, "sr_wide16") + "');");
  REQUIRE_FALSE(codes->HasError());
  CHECK(codes->Collection().GetValue(0, 0).GetValue<std::int64_t>() == 1);
  CHECK(fell_back([&] { require_gpu_matches_duckdb(*con, threshold); }));
  CHECK(fell_back([&] { require_gpu_matches_duckdb(*con, lateral_ip); }));
  ::unsetenv("SIRIUS_VSS_ACCESS_PATH");

  // Partitions of the corpus, every one probed: exact too.
  run_ok("SET vector_join_probes = 1000;");
  CHECK(fell_back([&] { require_gpu_matches_duckdb(*con, lateral); }));
  auto partitions = con->Query(
    "SELECT count(DISTINCT cluster_id) FROM "
    "sirius_kmeans_centroids('" +
    auto_clustering(*con, "sr_wide16") + "');");
  REQUIRE_FALSE(partitions->HasError());
  CHECK(partitions->Collection().GetValue(0, 0).GetValue<std::int64_t>() > 1);
  CHECK(fell_back([&] { require_gpu_matches_duckdb(*con, threshold); }));
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a probe that is a pinned table is read from its pin",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  // A self-join over a pinned table reads both sides from the pin; a probe with a filter is still
  // scanned. DuckDB's answers either way.
  SqlRewriteTables tables(*this);
  require_gpu_matches_duckdb(
    *con,
    "SELECT a.id, n.id, n.d FROM sr_probe a, LATERAL (SELECT b.id, array_distance(a.vec, b.vec) "
    "AS d FROM sr_probe b ORDER BY d LIMIT 3) n;");
  require_gpu_matches_duckdb(
    *con,
    "SELECT a.id, n.id FROM sr_corpus a, LATERAL (SELECT b.id, array_cosine_similarity(a.vec, "
    "b.vec) AS s FROM sr_corpus b ORDER BY s DESC LIMIT 2) n WHERE a.id < 50;");
  // The 30 self-pairs at distance 0, then the closest pair in both orders.
  require_gpu_matches_duckdb(*con,
                             "SELECT a.id, b.id, array_distance(a.vec, b.vec) AS d FROM sr_probe "
                             "a, sr_probe b ORDER BY d LIMIT 32;");
  require_gpu_matches_duckdb(
    *con,
    "SELECT p.id, n.id, n.d FROM sr_probe p, LATERAL (SELECT c.id, array_distance(p.vec, c.vec) "
    "AS d FROM sr_corpus c WHERE c.cat = 3 ORDER BY d LIMIT 4) n;");
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a plain-SQL LATERAL over rows far from the origin is DuckDB's",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  // Rows [i, i+1, i+2] of width 3 (no codes), so the rewrite takes the exhaustive search. Ranked
  // by |q|^2 + |x|^2 - 2 q.x (about 7.4e9 a term in FP32, against shells 3 apart) the probe's own
  // row 49,800 was missed and rows from 49,794 to 49,811 came back instead of 49,796 to 49,804.
  run_ok(
    "CREATE TABLE sr_far AS SELECT i::INTEGER AS id, [i::FLOAT, (i + 1)::FLOAT, (i + 2)::FLOAT]"
    "::FLOAT[3] AS vec FROM range(50000) t(i);");
  run_ok(
    "CREATE TABLE sr_far_probe AS SELECT * FROM (VALUES (0, [49800.0, 49801.0, 49802.0]), "
    "(1, [49890.0, 49891.0, 49892.0]), (2, [49810.0, 49811.0, 49812.0]), (3, [49780.0, "
    "49781.0, 49782.0]), (4, [49820.0, 49821.0, 49822.0])) t(id, vec);");
  run_ok(
    "CREATE TABLE sr_far_p AS SELECT id::INTEGER AS id, vec::FLOAT[3] AS vec FROM "
    "sr_far_probe;");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'sr_far', tier => 'gpu', format => 'duckdb');");
  require_gpu_matches_duckdb(*con,
                             "SELECT p.id, n.id, n.d FROM sr_far_p p, LATERAL (SELECT c.id, "
                             "array_distance(p.vec, c.vec) AS d FROM sr_far c ORDER BY d LIMIT "
                             "9) n;");
  require_gpu_matches_duckdb(*con,
                             "SELECT p.id, c.id FROM sr_far_p p, sr_far c WHERE "
                             "array_distance(p.vec, c.vec) <= 6.0;");
  run_ok("SELECT * FROM unpin_table('sr_far');");
}

namespace {

/// The "[vector_join_rewrite] ..." lines logged while @p run runs.
template <typename F>
std::vector<std::string> rewrite_log(F&& run)
{
  sirius::test::scoped_recording_log_sink log{"info"};
  run();
  std::vector<std::string> lines;
  for (auto const& r : log.records()) {
    if (r.message.find("[vector_join_rewrite]") != std::string::npos) {
      lines.push_back(r.message);
    }
  }
  return lines;
}

bool any_line_has(std::vector<std::string> const& lines, std::string const& needle)
{
  return std::any_of(lines.begin(), lines.end(), [&](std::string const& l) {
    return l.find(needle) != std::string::npos;
  });
}

}  // namespace

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a DELETE or INSERT on a pinned corpus has the vector join scan it",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  // The pin holds the rows as they were pinned, a deleted row included and an inserted one
  // missing; ordinary scans reconcile that with DuckDB's visibility, but the vector join reads the
  // pinned rows as they are. It returned the deleted row 5 and missed the inserted 9999. Now the
  // rewrite reads such a table through a scan, the table function refuses to read the pin, and
  // the table function over a scan (which applies the visibility) answers.
  auto const floats = [](const std::string& seed) {
    return "list_transform(range(16), lambda d: ((hash(i * 100 + d + " + seed +
           ") % 100000) / 977.0)::FLOAT)::FLOAT[16]";
  };
  run_ok("CREATE TABLE sr_dml AS SELECT i::INTEGER AS id, " + floats("0") +
         " AS vec FROM range(4000) t(i);");
  run_ok("CREATE TABLE sr_dml_probe AS SELECT id, vec FROM sr_dml WHERE id IN (5, 6, 7);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'sr_dml', tier => 'gpu', format => 'duckdb');");
  struct unpin_on_exit {
    duckdb::Connection& con;
    ~unpin_on_exit() { con.Query("SELECT * FROM unpin_table('sr_dml');"); }
  } unpin{*con};
  auto const lateral =
    "SELECT p.id, n.id, n.d FROM sr_dml_probe p, LATERAL (SELECT c.id, array_distance(p.vec, "
    "c.vec) AS d FROM sr_dml c ORDER BY d LIMIT 2) n;";
  auto const threshold =
    "SELECT p.id, c.id FROM sr_dml_probe p, sr_dml c WHERE array_distance(p.vec, c.vec) <= 40.0;";
  auto const on_duckdb = [&](std::string const& sql) {
    con->Query("SET gpu_execution = false;");
    auto rows = sorted_rows(*con, sql);
    con->Query("SET gpu_execution = true;");
    return rows;
  };
  CHECK(any_line_has(rewrite_log([&] { require_gpu_matches_duckdb(*con, lateral); }),
                     "rewritten to sirius_knn_join_rel"));

  run_ok("DELETE FROM sr_dml WHERE id = 5;");
  run_ok("INSERT INTO sr_dml SELECT 9999, vec FROM sr_dml WHERE id = 7;");
  for (auto const* sql : {lateral, threshold}) {
    UNSCOPED_INFO("query: " << sql);
    auto const expected = on_duckdb(sql);
    std::vector<std::vector<std::string>> got;
    auto const before = sirius::test::get_transparent_execution_stats(*con);
    auto const lines  = rewrite_log([&] { got = sorted_rows(*con, sql); });
    sirius::test::require_transparent_execution_delta(
      before, sirius::test::get_transparent_execution_stats(*con), 1, 0, 1);
    CHECK(rows_match(got, expected));
    CHECK(any_line_has(lines, "the pin of 'sr_dml' no longer holds its rows"));
    CHECK(any_line_has(lines, "reads the table through a scan"));
  }
  auto const after = on_duckdb(lateral);
  REQUIRE(std::any_of(after.begin(), after.end(), [](auto const& r) { return r[1] == "9999"; }));

  auto const pinned_tvf = con->Query(
    "SELECT * FROM sirius_knn_join('sr_dml_probe','vec','sr_dml','vec', probe_source => 'scan', "
    "k => 2);");
  REQUIRE(pinned_tvf->HasError());
  UNSCOPED_INFO("error: " << pinned_tvf->GetError());
  CHECK(pinned_tvf->GetError().find("the pin of right table 'sr_dml' no longer holds the "
                                    "table's rows") != std::string::npos);
  CHECK(pinned_tvf->GetError().find("build_source => 'scan'") != std::string::npos);
  auto const scanned_tvf =
    sorted_rows(*con,
                "SELECT left_id, right_id, distance FROM sirius_knn_join('sr_dml_probe','vec',"
                "'sr_dml','vec', probe_source => 'scan', build_source => 'scan', k => 2);");
  CHECK(rows_match(scanned_tvf, after));

  // A pin taken after a CHECKPOINT answers as DuckDB does too: from its rows, or, while the
  // deleted rows are still in storage (and so in the pin), through a scan.
  run_ok("SELECT * FROM unpin_table('sr_dml');");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'sr_dml', tier => 'gpu', format => 'duckdb');");
  CHECK(rows_match(sorted_rows(*con, lateral), after));
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "lists cached from an earlier pin are not used for a re-pinned table",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  // The rewrite keeps the lists it builds for later statements, and found them by table, column
  // and row count, so a table changed while unpinned and pinned again with as many rows was
  // searched through the lists of its old rows. Lists now serve only the pin (generation) they
  // were built from.
  auto const floats = [](const std::string& seed) {
    return "list_transform(range(16), lambda d: ((hash(i * 100 + d + " + seed +
           ") % 100000) / 977.0)::FLOAT)::FLOAT[16]";
  };
  run_ok("CREATE TABLE sr_rp AS SELECT i::INTEGER AS id, " + floats("0") +
         " AS vec FROM range(4000) t(i);");
  run_ok("CREATE TABLE sr_rp_probe AS SELECT id, vec FROM sr_rp WHERE id IN (5, 6, 7);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'sr_rp', tier => 'gpu', format => 'duckdb');");
  ::setenv("SIRIUS_VSS_ACCESS_PATH", "lists", 1);
  struct reset_on_exit {
    duckdb::Connection& con;
    ~reset_on_exit()
    {
      ::unsetenv("SIRIUS_VSS_ACCESS_PATH");
      con.Query("SELECT * FROM unpin_table('sr_rp');");
    }
  } reset{*con};
  auto const lateral =
    "SELECT p.id, n.id, n.d FROM sr_rp_probe p, LATERAL (SELECT c.id, array_distance(p.vec, "
    "c.vec) AS d FROM sr_rp c ORDER BY d LIMIT 2) n;";
  auto const built = [&](std::vector<std::string> const& lines) {
    return any_line_has(lines, "built lists '" + auto_codes(*con, "sr_rp") + "'");
  };
  CHECK(built(rewrite_log([&] { require_gpu_matches_duckdb(*con, lateral); })));
  CHECK_FALSE(built(rewrite_log([&] { require_gpu_matches_duckdb(*con, lateral); })));

  // The same table, as many rows, other vectors: a fresh table, so no deleted rows in its pin.
  run_ok("SELECT * FROM unpin_table('sr_rp');");
  run_ok("DROP TABLE sr_rp;");
  run_ok("CREATE TABLE sr_rp AS SELECT i::INTEGER AS id, " + floats("777") +
         " AS vec FROM range(4000) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'sr_rp', tier => 'gpu', format => 'duckdb');");
  CHECK(built(rewrite_log([&] { require_gpu_matches_duckdb(*con, lateral); })));

  // An UPDATE while unpinned, then a re-pin: DuckDB updates a vector as a delete and an insert,
  // so the pin holds the old row too, and the join scans the table.
  run_ok("SELECT * FROM unpin_table('sr_rp');");
  run_ok(
    "UPDATE sr_rp SET vec = list_transform(range(16), lambda d: 1000.0::FLOAT)::FLOAT[16] "
    "WHERE id = 6;");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'sr_rp', tier => 'gpu', format => 'duckdb');");
  con->Query("SET gpu_execution = false;");
  auto const expected = sorted_rows(*con, lateral);
  con->Query("SET gpu_execution = true;");
  std::vector<std::vector<std::string>> got;
  auto const lines = rewrite_log([&] { got = sorted_rows(*con, lateral); });
  CHECK(rows_match(got, expected));
  CHECK(
    std::none_of(got.begin(), got.end(), [](auto const& r) { return r[0] == "6" && r[1] == "6"; }));
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "an exact radius over many probe rows answers from the differences",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  // 600 probe rows, so the exhaustive search takes its GEMM screen (from 512). First rows far from
  // the origin, as in the LATERAL case above, where the screen's own bound passes most of the table
  // and the differences answer; then the same shape near the origin, where it screens, and the
  // radius falls between two shells of pairs. DuckDB's array_distance is the reference for both.
  auto const make = [&](
                      std::string const& name, std::string const& first, std::string const& step) {
    run_ok("CREATE TABLE " + name + " AS SELECT i::INTEGER AS id, [(" + first + " + i * " + step +
           ")::FLOAT, (" + first + " + (i + 1) * " + step + ")::FLOAT, (" + first +
           " + (i + 2) * " + step + ")::FLOAT]::FLOAT[3] AS vec FROM range(50000) t(i);");
    run_ok("CREATE TABLE " + name + "_p AS SELECT id, vec FROM " + name +
           " WHERE id >= 49000 AND id < 49600;");
  };
  make("sr_rfar", "0.0", "1.0");
  make("sr_rnear", "0.0", "0.001");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'sr_rfar', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM pin_table(name => 'sr_rnear', tier => 'gpu', format => 'duckdb');");
  require_gpu_matches_duckdb(*con,
                             "SELECT p.id, c.id FROM sr_rfar_p p, sr_rfar c WHERE "
                             "array_distance(p.vec, c.vec) <= 6.0;");
  // Shells 0.001 * sqrt(3) apart: 0.0095 is between the fifth and the sixth.
  require_gpu_matches_duckdb(*con,
                             "SELECT p.id, c.id FROM sr_rnear_p p, sr_rnear c WHERE "
                             "array_distance(p.vec, c.vec) <= 0.0095;");
  run_ok("SELECT * FROM unpin_table('sr_rfar');");
  run_ok("SELECT * FROM unpin_table('sr_rnear');");
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "an exact cosine radius over many probe rows keeps near-duplicates",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite][cosine]")
{
  // 600 probe rows, each with four corpus rows: itself with its first component moved by k * 1e-4,
  // k = 0..3, at cosine distances from 0 to about 1e-9, which 1 - q.x / (|q| |x|) rounds to 0 in
  // FP32. Rows of different probes are far apart, and more such rows bring the search past the size
  // the screen takes. The radius is read from FP64 over the rows as stored.
  auto const row = [](std::string const& i, std::string const& k) {
    return "list_transform(range(16), lambda d: (1.0 + (hash(" + i +
           " * 100 + d) % 1000)::DOUBLE / 1000.0 + CASE WHEN d = 0 THEN " + k +
           " * 0.0001 ELSE 0.0 END)::FLOAT)::FLOAT[16]";
  };
  run_ok("CREATE TABLE sr_rcos_p AS SELECT i::INTEGER AS id, " + row("i", "0") +
         " AS vec FROM range(600) t(i);");
  run_ok("CREATE TABLE sr_rcos AS SELECT (i * 4 + k)::INTEGER AS id, " + row("i", "k") +
         " AS vec FROM range(600) t(i), range(4) u(k) UNION ALL SELECT (2400 + i)::INTEGER, " +
         row("(i + 5000)", "0") + " FROM range(20000) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'sr_rcos', tier => 'gpu', format => 'duckdb');");
  struct rows_of_table {
    std::map<int, std::array<double, 16>> by_id;
  };
  auto const read = [&](std::string const& table) {
    rows_of_table out;
    for (auto const& r : sorted_rows(*con, "SELECT id, vec FROM " + table + ";")) {
      std::array<double, 16> v{};
      auto const text = r.at(1);
      std::size_t at  = text.find('[') + 1;
      for (auto& c : v) {
        std::size_t used = 0;
        c                = std::stod(text.substr(at), &used);
        at += used + 1;
        while (at < text.size() && text[at] == ' ') {
          ++at;
        }
      }
      out.by_id[std::stoi(r.at(0))] = v;
    }
    return out;
  };
  auto const probes = read("sr_rcos_p");
  auto const corpus = read("sr_rcos");
  auto const cosine = [](std::array<double, 16> const& q, std::array<double, 16> const& x) {
    double nq = 0, nx = 0;
    for (std::size_t j = 0; j < 16; ++j) {
      nq += q[j] * q[j];
      nx += x[j] * x[j];
    }
    double s = 0;
    for (std::size_t j = 0; j < 16; ++j) {
      auto const e = q[j] / std::sqrt(nq) - x[j] / std::sqrt(nx);
      s += e * e;
    }
    return s / 2;
  };
  // Between what k = 1 and k = 2 give, near each row's own value: 6e-10 for these rows.
  double const radius = 6e-10;
  std::set<std::pair<int, int>> must, must_not;
  for (auto const& [p, q] : probes.by_id) {
    for (int k = 0; k < 4; ++k) {
      auto const id = p * 4 + k;
      auto const d  = cosine(q, corpus.by_id.at(id));
      if (d < radius * 0.7) { must.insert({p, id}); }
      if (d > radius * 1.3) { must_not.insert({p, id}); }
    }
  }
  REQUIRE(must.size() >= 600);
  REQUIRE(must_not.size() >= 600);
  std::set<std::pair<int, int>> got;
  for (auto const& r :
       sorted_rows(*con,
                   "SELECT left_id, right_id FROM sirius_knn_join('sr_rcos_p','vec',"
                   "'sr_rcos','vec', probe_source => 'scan', metric => 'cosine', "
                   "output_type => 'distance', join_mode => 'threshold', "
                   "eps => 6e-10);")) {
    got.insert({std::stoi(r.at(0)), std::stoi(r.at(1))});
  }
  std::size_t missed = 0, extra = 0;
  for (auto const& pair : must) {
    missed += got.count(pair) == 0;
  }
  for (auto const& pair : must_not) {
    extra += got.count(pair);
  }
  CHECK(missed == 0);
  CHECK(extra == 0);
  run_ok("SELECT * FROM unpin_table('sr_rcos');");
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "an exact top-k over many probe rows answers from the differences",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  // 600 probe rows, so the exhaustive search takes its GEMM screen (from 512). Rows far from the
  // origin, where the screen's own bound passes most of each chunk and the differences answer, and
  // the same shape near the origin, where it screens. DuckDB's array_distance is the reference.
  ::setenv("SIRIUS_VSS_ACCESS_PATH", "brute", 1);
  struct reset_on_exit {
    ~reset_on_exit() { ::unsetenv("SIRIUS_VSS_ACCESS_PATH"); }
  } reset;
  auto const make = [&](std::string const& name, std::string const& step) {
    run_ok("CREATE TABLE " + name + " AS SELECT i::INTEGER AS id, [(i * " + step +
           ")::FLOAT, ((i + 1) * " + step + ")::FLOAT, ((i + 2) * " + step +
           ")::FLOAT]::FLOAT[3] AS vec FROM range(50000) t(i);");
    run_ok("CREATE TABLE " + name + "_p AS SELECT id, vec FROM " + name +
           " WHERE id >= 49000 AND id < 49600;");
  };
  make("sr_tfar", "1.0");
  make("sr_tnear", "0.001");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'sr_tfar', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM pin_table(name => 'sr_tnear', tier => 'gpu', format => 'duckdb');");
  for (std::string const name : {"sr_tfar", "sr_tnear"}) {
    // k 3: the row itself and its two neighbours, tied with each other, so the set is one answer.
    require_gpu_matches_duckdb(*con,
                               "SELECT p.id, n.id FROM " + name +
                                 "_p p, LATERAL (SELECT c.id, "
                                 "array_distance(p.vec, c.vec) AS d FROM " +
                                 name + " c ORDER BY d LIMIT 3) n;");
  }
  run_ok("SELECT * FROM unpin_table('sr_tfar');");
  run_ok("SELECT * FROM unpin_table('sr_tnear');");
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "cosine ranks near-duplicates on rows normalized in FP32",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite][cosine]")
{
  // Row i is the probe with its first component moved by (2000 - i) * 1e-4, so the nearest six
  // are rows 1999 down to 1994, at cosine distances of about 2.5e-10 to 9e-9. The GEMM's
  // 1 - q.x / (|q| |x|) rounds those to 0 and returned rows 1985..1999 in no order (DuckDB's own
  // array_cosine_distance, the same formula, returned 1980..1989). An exact cosine join ranks the
  // rows normalized in FP32 by L2 between them: here every exhaustive and every-cluster search.
  run_ok(
    "CREATE TABLE sr_cos AS SELECT i::INTEGER AS id, list_transform(range(16), lambda d: (CASE "
    "WHEN d = 0 THEN 1.0 + (2000 - i) * 0.0001 ELSE 0.5 + d * 0.07 END)::FLOAT)::FLOAT[16] AS "
    "vec FROM range(2000) t(i);");
  run_ok(
    "CREATE TABLE sr_cos_probe AS SELECT 0::INTEGER AS id, list_transform(range(16), lambda d: "
    "(CASE WHEN d = 0 THEN 1.0 ELSE 0.5 + d * 0.07 END)::FLOAT)::FLOAT[16] AS vec;");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'sr_cos', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM pin_table(name => 'sr_cos_probe', tier => 'gpu', format => 'duckdb');");
  struct reset_on_exit {
    duckdb::Connection& con;
    ~reset_on_exit()
    {
      ::unsetenv("SIRIUS_VSS_ACCESS_PATH");
      ::unsetenv("SIRIUS_VSS_SQL_REWRITE");
      con.Query("SELECT * FROM unpin_table('sr_cos_probe');");
      con.Query("SELECT * FROM unpin_table('sr_cos');");
    }
  } reset{*con};

  // The cosine distance of row i, in double from the rows as stored.
  auto const oracle = [](int i) {
    std::array<double, 16> q{}, x{};
    for (int d = 0; d < 16; ++d) {
      q[d] = static_cast<float>(d == 0 ? 1.0 : 0.5 + d * 0.07);
      x[d] = d == 0 ? static_cast<float>(1.0 + (2000 - i) * 0.0001) : q[d];
    }
    double nq = 0, nx = 0, s = 0;
    for (int d = 0; d < 16; ++d) {
      nq += q[d] * q[d];
      nx += x[d] * x[d];
    }
    for (int d = 0; d < 16; ++d) {
      auto const diff = q[d] / std::sqrt(nq) - x[d] / std::sqrt(nx);
      s += diff * diff;
    }
    return s / 2;
  };
  std::vector<std::string> const nearest{"1994", "1995", "1996", "1997", "1998", "1999"};
  // The ids of a result's rows (column @p id_col), sorted, and each row's distance near the
  // oracle's (column @p d_col, when given): within 10%, the FP32 normalization's rounding.
  auto const ids_of = [&](std::vector<std::vector<std::string>> const& rows,
                          std::size_t id_col,
                          std::optional<std::size_t> d_col) {
    std::vector<std::string> ids;
    for (auto const& r : rows) {
      ids.push_back(r[id_col]);
      if (d_col) {
        auto const want = oracle(std::stoi(r[id_col]));
        auto const got  = std::stod(r[*d_col]);
        UNSCOPED_INFO("row " << r[id_col] << ": " << got << " vs " << want);
        CHECK(std::fabs(got - want) <= 0.1 * want);
      }
    }
    std::sort(ids.begin(), ids.end());
    return ids;
  };
  auto const tvf = [&](std::string const& extra) {
    return sorted_rows(*con,
                       "SELECT right_id, distance FROM sirius_knn_join('sr_cos_probe','vec',"
                       "'sr_cos','vec', metric => 'cosine', output_type => 'distance'" +
                         extra + ");");
  };
  auto const lateral =
    "SELECT n.id, n.d FROM sr_cos_probe p, LATERAL (SELECT c.id, array_cosine_distance(p.vec, "
    "c.vec) AS d FROM sr_cos c ORDER BY d LIMIT 6) n;";

  // The exhaustive search: top-k, and a threshold between the 6th and 7th distances.
  CHECK(ids_of(tvf(", k => 6"), 0, 1) == nearest);
  char eps_text[32];
  std::snprintf(eps_text, sizeof eps_text, "%.17g", (oracle(1994) + oracle(1993)) / 2);
  std::string const eps{eps_text};
  CHECK(ids_of(tvf(", join_mode => 'threshold', eps => " + eps), 0, 1) == nearest);
  ::setenv("SIRIUS_VSS_ACCESS_PATH", "brute", 1);
  CHECK(ids_of(sorted_rows(*con, lateral), 0, 1) == nearest);
  // A FLOAT bound: against a DOUBLE one DuckDB compares the distance cast to DOUBLE, which the
  // rewrite does not match, and the statement stays DuckDB's.
  auto const within =
    "SELECT p.id, c.id, array_cosine_distance(p.vec, c.vec) FROM sr_cos_probe p, sr_cos c WHERE "
    "array_cosine_distance(p.vec, c.vec) <= " +
    eps + "::FLOAT;";
  CHECK(ids_of(sorted_rows(*con, within), 1, 2) == nearest);
  // The coded path (FLOAT16 unit rows, every candidate re-scored in FP32), unchanged.
  ::setenv("SIRIUS_VSS_ACCESS_PATH", "lists", 1);
  CHECK(ids_of(sorted_rows(*con, lateral), 0, 1) == nearest);
  ::unsetenv("SIRIUS_VSS_ACCESS_PATH");

  // Every cluster probed: FP32 lists of the rows as they are, and of unit rows.
  run_ok("SELECT * FROM sirius_kmeans_fit('sr_cos','vec', name => 'sr_cos_c', n_clusters => 4);");
  run_ok(
    "SELECT * FROM sirius_kmeans_build_lists('sr_cos','vec','sr_cos_c', storage => "
    "'float32');");
  CHECK(ids_of(tvf(", k => 6, search_mode => 'approx', clustering => 'sr_cos_c', n_probes => 4"),
               0,
               1) == nearest);
  CHECK(ids_of(tvf(", join_mode => 'threshold', eps => " + eps +
                   ", search_mode => 'approx', clustering => 'sr_cos_c', n_probes => 4"),
               0,
               1) == nearest);
  run_ok("SELECT * FROM sirius_kmeans_fit('sr_cos','vec', name => 'sr_cos_u', n_clusters => 4);");
  run_ok(
    "SELECT * FROM sirius_kmeans_build_lists('sr_cos','vec','sr_cos_u', storage => "
    "'float32', metric => 'cosine');");
  CHECK(ids_of(tvf(", k => 6, search_mode => 'approx', clustering => 'sr_cos_u', n_probes => 4"),
               0,
               1) == nearest);

  // With the rewrite off, the physical planner's own vector top-k join answers.
  ::setenv("SIRIUS_VSS_SQL_REWRITE", "0", 1);
  CHECK(ids_of(sorted_rows(*con, lateral), 0, 1) == nearest);
}

namespace {

/// A pinned table of near-duplicates: 200 groups of four rows at offsets 0, 1, 3 and 7 along the
/// group's own direction (so every row's nearest member is unique, with a clear gap), then 100
/// rows on their own. Groups and singletons are random 16-d directions, far apart in cosine.
void create_dedup_table(SqlRewriteFixture& fx, std::string const& name, std::string const& key_type)
{
  auto const comp = [](std::string const& seed) {
    return "((hash(g * 100 + d + " + seed + ") % 2000)::FLOAT / 1000.0 - 1.0)";
  };
  fx.run_ok("CREATE TABLE " + name + " AS SELECT (g * 4 + j)::" + key_type +
            " AS id, list_transform(range(16), lambda d: (" + comp("0") +
            " + 0.05 * ([0, 1, 3, 7])[j + 1] * " + comp("777") +
            ")::FLOAT)::FLOAT[16] AS vec FROM range(200) a(g), range(4) b(j) UNION ALL "
            "SELECT (800 + g)::" +
            key_type + " AS id, list_transform(range(16), lambda d: " + comp("4242") +
            "::FLOAT)::FLOAT[16] AS vec FROM range(100) a(g);");
  fx.run_ok("CHECKPOINT;");
}

}  // namespace

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a LATERAL best match within a cap runs as the best-match threshold join",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite][best_match]")
{
  // The deduplication query: per row the nearest earlier row (s.id < r.id), kept when its
  // similarity reaches 0.97. DuckDB plans the predicate as a join with the correlated columns and
  // pushes the cap into the subquery; the rewrite reads it as the operator's best-match threshold
  // join, keep => 'best' with earlier_by => 'id' (other_by for s.id <> r.id).
  create_dedup_table(*this, "sr_dd", "INTEGER");
  run_ok("SELECT * FROM pin_table(name => 'sr_dd', tier => 'gpu', format => 'duckdb');");
  struct reset_on_exit {
    duckdb::Connection& con;
    ~reset_on_exit()
    {
      con.Query("RESET vector_join_probes;");
      con.Query("RESET vector_join_clusters;");
      con.Query("SELECT * FROM unpin_table('sr_dd');");
    }
  } reset{*con};
  auto const dedup = [](std::string const& cmp,
                        std::string const& limit = "1",
                        std::string const& cap   = " WHERE m.sim >= 0.97") {
    return "SELECT r.id, m.id, m.sim FROM sr_dd r, LATERAL (SELECT s.id, "
           "array_cosine_similarity(r.vec, s.vec) AS sim FROM sr_dd s WHERE s.id " +
           cmp + " r.id ORDER BY array_cosine_distance(r.vec, s.vec) LIMIT " + limit + ") m" + cap +
           ";";
  };
  auto const tvf = [&](std::string const& key, std::string const& extra = "") {
    return sorted_rows(*con,
                       "SELECT left_id, right_id, similarity FROM sirius_knn_join('sr_dd','vec',"
                       "'sr_dd','vec', metric => 'cosine', join_mode => 'threshold', eps => 0.97, "
                       "keep => 'best', " +
                         key + " => 'id'" + extra + ");");
  };

  for (auto const& [cmp, key] : {std::pair{std::string{"<"}, std::string{"earlier_by"}},
                                 std::pair{std::string{"<>"}, std::string{"other_by"}}}) {
    UNSCOPED_INFO("s.id " << cmp << " r.id");
    auto const sql = dedup(cmp);
    std::vector<std::vector<std::string>> got;
    auto const lines = rewrite_log([&] { require_gpu_matches_duckdb(*con, sql); });
    CHECK(any_line_has(lines, "LATERAL best match"));
    got = sorted_rows(*con, sql);
    // Most group rows have a member within the cap (588 earlier ones, 788 with <>).
    CHECK(got.size() > (cmp == "<" ? 500u : 700u));
    CHECK(rows_match(got, tvf(key)));
  }

  // Approximate: the same lists under both, so the same answer.
  run_ok("SET vector_join_clusters = 16;");
  run_ok("SET vector_join_probes = 4;");
  auto const approx = sorted_rows(*con, dedup("<"));
  CHECK(rows_match(
    approx,
    tvf("earlier_by",
        ", search_mode => 'approx', clustering => '" + auto_clustering(*con, "sr_dd", "cosine") +
          "', "
          "n_probes => 4")));
  run_ok("RESET vector_join_probes;");
  run_ok("RESET vector_join_clusters;");

  // What the operator does not answer stays DuckDB's: k > 1, no cap, a cap that is strict.
  for (auto const& sql : {dedup("<", "3"),
                          dedup("<", "1", ""),
                          dedup("<>", "3", ""),
                          dedup("<", "1", " WHERE m.sim > 0.97")}) {
    UNSCOPED_INFO("query: " << sql);
    con->Query("SET gpu_execution = false;");
    auto const expected = sorted_rows(*con, sql);
    con->Query("SET gpu_execution = true;");
    std::vector<std::vector<std::string>> got;
    auto const lines = rewrite_log([&] { got = sorted_rows(*con, sql); });
    CHECK_FALSE(any_line_has(lines, "LATERAL best match"));
    CHECK(rows_match(got, expected));
  }
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a LATERAL best match the operator cannot key stays DuckDB's",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite][best_match]")
{
  // A key that is not an integer, and a side that is not pinned.
  create_dedup_table(*this, "sr_ddf", "DOUBLE");
  create_dedup_table(*this, "sr_ddu", "INTEGER");
  run_ok("SELECT * FROM pin_table(name => 'sr_ddf', tier => 'gpu', format => 'duckdb');");
  struct unpin_on_exit {
    duckdb::Connection& con;
    ~unpin_on_exit() { con.Query("SELECT * FROM unpin_table('sr_ddf');"); }
  } unpin{*con};
  for (auto const* table : {"sr_ddf", "sr_ddu"}) {
    auto const sql =
      std::string("SELECT r.id, m.id FROM ") + table +
      " r, LATERAL (SELECT s.id, array_cosine_similarity(r.vec, s.vec) AS sim FROM " + table +
      " s WHERE s.id < r.id ORDER BY array_cosine_distance(r.vec, s.vec) LIMIT 1) m "
      "WHERE m.sim >= 0.97;";
    UNSCOPED_INFO("query: " << sql);
    con->Query("SET gpu_execution = false;");
    auto const expected = sorted_rows(*con, sql);
    con->Query("SET gpu_execution = true;");
    std::vector<std::vector<std::string>> got;
    auto const lines = rewrite_log([&] { got = sorted_rows(*con, sql); });
    CHECK_FALSE(any_line_has(lines, "LATERAL best match"));
    CHECK(rows_match(got, expected));
    CHECK(expected.size() > 500u);
  }
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a vector join inside a subquery, a CTE or a UNION answers as DuckDB does",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  auto const [kind, join] = GENERATE(table<char const*, char const*>(
    {{"per-row top-k",
      "SELECT n.id AS v FROM sr_probe o, LATERAL (SELECT c.id FROM sr_corpus c "
      "ORDER BY array_distance(o.vec, c.vec) LIMIT 3) n"},
     {"global top-k",
      "SELECT g.id AS v FROM (SELECT c.id FROM sr_probe o, sr_corpus c "
      "ORDER BY array_distance(o.vec, c.vec) LIMIT 5) g"},
     {"threshold",
      "SELECT c.id AS v FROM sr_probe o JOIN sr_corpus c ON array_distance(o.vec, c.vec) <= "
      "0.9"}}));
  INFO(kind);
  std::string const j = join;
  require_gpu_matches_duckdb(
    *con, "SELECT p.id FROM sr_probe p WHERE p.id < (SELECT avg(v) FROM (" + j + "));");
  for (auto const& sql :
       {"SELECT p.id, (SELECT max(v) FROM (" + j + ")) FROM sr_probe p;",
        "SELECT p.id, (SELECT count(*) FROM (" + j + ") s WHERE s.v % 7 = p.id) FROM sr_probe p;",
        "SELECT p.id FROM sr_probe p WHERE EXISTS (" + j + ");",
        "SELECT p.id FROM sr_probe p WHERE EXISTS (SELECT 1 FROM (" + j +
          ") s WHERE s.v % 7 = p.id);",
        "SELECT p.id FROM sr_corpus p WHERE p.id IN (" + j + ");",
        "SELECT count(*) FROM sr_corpus p WHERE p.id NOT IN (" + j + ");",
        "WITH q AS (" + j + ") SELECT count(*) FROM q a JOIN q b ON a.v = b.v;",
        "WITH q AS MATERIALIZED (" + j + ") SELECT v FROM q WHERE v >= (SELECT avg(v) FROM q);",
        j + " UNION ALL SELECT id FROM sr_probe;",
        j + " UNION " + j + ";"}) {
    require_answer_matches_duckdb(*con, sql);
  }
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "two vector joins in one statement answer as DuckDB does",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  std::string const top_k =
    "sr_probe o, LATERAL (SELECT c.id FROM sr_corpus c ORDER BY array_distance(o.vec, c.vec) "
    "LIMIT 3) n";
  std::string const within = "sr_probe o JOIN sr_corpus c ON array_distance(o.vec, c.vec) <= 0.9";
  auto const top_k_avg     = "(SELECT avg(n.id) FROM " + top_k + ")";
  auto const within_avg    = "(SELECT avg(c.id) FROM " + within + ")";
  for (auto const& sql : {"SELECT o.id, n.id FROM " + top_k + " WHERE n.id < " + top_k_avg + ";",
                          "SELECT o.id, n.id FROM " + top_k + " WHERE n.id < " + within_avg + ";",
                          "SELECT o.id, c.id FROM " + within + " WHERE c.id < " + top_k_avg + ";",
                          "SELECT o.id, c.id FROM " + within + " WHERE c.id < " + within_avg + ";",
                          "SELECT p.id FROM sr_probe p WHERE p.id < " + top_k_avg + " AND p.id < " +
                            within_avg + ";"}) {
    require_gpu_matches_duckdb(*con, sql);
  }
  for (auto const& sql :
       {"SELECT count(*) FROM (SELECT n.id FROM " + top_k + ") x JOIN (SELECT c.id FROM " + within +
          ") y ON x.id = y.id;",
        std::string("SELECT o.id, n.id, m.id FROM sr_probe o, LATERAL (SELECT c.id, c.vec FROM "
                    "sr_corpus c ORDER BY array_distance(o.vec, c.vec) LIMIT 2) n, LATERAL (SELECT "
                    "c.id FROM sr_corpus c ORDER BY array_distance(n.vec, c.vec) LIMIT 2) m;"),
        // The corpus vector is read beside its distance to one vector.
        std::string("SELECT c.id, c.vec[1], array_distance(c.vec, (SELECT vec FROM sr_one)) FROM "
                    "sr_corpus c;")}) {
    require_answer_matches_duckdb(*con, sql);
  }
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a vector join under a limit that is not a constant answers as DuckDB does",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  std::string const within =
    "SELECT c.id FROM sr_probe o JOIN sr_corpus c ON array_distance(o.vec, c.vec) <= 0.9 "
    "ORDER BY c.id ";
  for (auto const* limit : {"LIMIT (SELECT count(*) FROM sr_cats)",
                            "LIMIT 5 OFFSET (SELECT count(*) FROM sr_cats)",
                            "OFFSET 20"}) {
    require_answer_matches_duckdb(*con, within + limit + ";");
  }
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a rewrite Sirius declines leaves DuckDB the files its scan was bound with",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  // The partition filter chose the files when DuckDB planned the scan and is then gone from the
  // plan, so a copy of that plan reads every partition.
  SqlRewriteTables tables(*this);
  sirius::test::scratch_dir const scratch{"rewrite_partitions"};
  auto const format = GENERATE(as<std::string>{}, "json", "csv", "parquet");
  INFO(format);
  auto const files = (scratch.path() / format).string();
  run_ok("COPY (SELECT i AS id, i % 4 AS part FROM range(20000) t(i)) TO '" + files + "' (FORMAT " +
         format + ", PARTITION_BY (part));");
  auto const sql =
    "SELECT o.id, c.id, m.part FROM sr_probe o JOIN sr_corpus c ON array_distance(o.vec, c.vec) <= "
    "0.9 JOIN read_" +
    format + "('" + files + "/*/*." + format +
    "', hive_partitioning = true) m ON m.id = c.id WHERE m.part = 1;";
  require_answer_matches_duckdb(*con, sql);
}

namespace {

/// While one lives, every statement is left to DuckDB once DuckDB has optimized it: after the
/// vector-join rewrite and before Sirius takes the plan over, where an unavailable runtime or a
/// failed distribution would also do it.
class decline_after_optimizing {
 public:
  explicit decline_after_optimizing(duckdb::Connection& con)
  {
    duckdb::OptimizerExtension extension;
    extension.optimize_function = [](duckdb::OptimizerExtensionInput& input,
                                     duckdb::unique_ptr<duckdb::LogicalOperator>&) {
      auto const state = duckdb::get_sirius_connection_state(input.context);
      if (active && state) {
        state->decline_attempt(sirius::transparent::decline_reason::classification_failed);
      }
    };
    duckdb::OptimizerExtension::Register(duckdb::DBConfig::GetConfig(*con.context),
                                         std::move(extension));
    active = true;
  }
  ~decline_after_optimizing() { active = false; }

 private:
  static inline std::atomic<bool> active{false};
};

}  // namespace

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a statement Sirius turns down after the vector-join rewrite runs on DuckDB",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  std::string const within =
    "SELECT o.id, c.id AS cid FROM sr_probe o JOIN sr_corpus c ON array_distance(o.vec, c.vec) <= "
    "0.9";
  con->Query("SET gpu_execution = false;");
  auto const expected = sorted_rows(*con, within);
  con->Query("SET gpu_execution = true;");

  decline_after_optimizing const declined{*con};
  std::vector<std::vector<std::string>> got;
  auto const lines = rewrite_log([&] { got = sorted_rows(*con, within); });
  CHECK(any_line_has(lines, "rewritten "));
  CHECK(any_line_has(lines, "DuckDB runs the statement, not the GPU: "));
  CHECK(rows_match(got, expected));

  run_ok("BEGIN;");
  CHECK(rows_match(sorted_rows(*con, within), expected));
  run_ok("COMMIT;");

  // Sirius never runs a relation, so its rewrite ends on DuckDB without a warning.
  auto const relation_lines = rewrite_log([&] {
    auto relation = con->RelationFromQuery(within)->Execute();
    REQUIRE_FALSE(relation->HasError());
    CHECK(rows_match(collect_rows(*relation, true), expected));
  });
  CHECK(any_line_has(relation_lines, "rewritten "));
  CHECK_FALSE(any_line_has(relation_lines, "DuckDB runs the statement"));
  CHECK_FALSE(duckdb::get_sirius_connection_state(*con->context)->duckdb_plan_replaced());

  run_ok("PREPARE sr_declined AS " + within + ";");
  CHECK(rows_match(sorted_rows(*con, "EXECUTE sr_declined;"), expected));
  run_ok("DEALLOCATE sr_declined;");

  run_ok("CREATE TEMP TABLE sr_declined AS " + within + ";");
  CHECK(rows_match(sorted_rows(*con, "SELECT * FROM sr_declined;"), expected));
  run_ok("DROP TABLE sr_declined;");
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a prepared statement runs as the vector join",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  // $1 stands in a filter beside the join, then as the join's own bound.
  auto const [sql, value] = GENERATE(table<std::string, std::string>(
    {{"SELECT o.id, c.id FROM sr_probe o JOIN sr_corpus c ON array_distance(o.vec, c.vec) <= 0.9 "
      "WHERE c.id >= $1",
      "500"},
     {"SELECT o.id, c.id FROM sr_probe o JOIN sr_corpus c ON array_distance(o.vec, c.vec) <= $1",
      "0.9"},
     {"SELECT o.id, n.id FROM sr_probe o, LATERAL (SELECT c.id FROM sr_corpus c ORDER BY "
      "array_distance(o.vec, c.vec) LIMIT 3) n WHERE o.id >= $1",
      "4"},
     {"SELECT o.id, c.id FROM sr_probe o, sr_corpus c WHERE o.id >= $1 ORDER BY "
      "array_distance(o.vec, c.vec) LIMIT 5",
      "4"}}));
  INFO(sql);
  auto literal = sql;
  literal.replace(literal.find("$1"), 2, value);
  con->Query("SET gpu_execution = false;");
  auto const expected = sorted_rows(*con, literal);
  con->Query("SET gpu_execution = true;");

  auto const as_vector_join = [&](std::string const& prepare, std::string const& execute) {
    INFO(execute);
    // DuckDB plans a statement over tables again at EXECUTE, so PREPARE leaves the rewrite out.
    CHECK_FALSE(any_line_has(
      rewrite_log([&] { run_ok("PREPARE sr_prepared AS " + prepare + ";"); }), "rewritten "));
    for (int run = 0; run < 2; ++run) {
      auto const before = sirius::test::get_transparent_execution_stats(*con);
      std::vector<std::vector<std::string>> got;
      auto const lines = rewrite_log([&] { got = sorted_rows(*con, execute); });
      sirius::test::require_transparent_execution_delta(
        before, sirius::test::get_transparent_execution_stats(*con), 1, 0, 1);
      CHECK(any_line_has(lines, "rewritten "));
      CHECK(rows_match(got, expected));
    }
    run_ok("DEALLOCATE sr_prepared;");
  };
  as_vector_join(literal, "EXECUTE sr_prepared;");
  as_vector_join(sql, "EXECUTE sr_prepared(" + value + ");");
}

TEST_CASE("the vector-join rewrite goes on only from an error that is its own to handle",
          "[vss][vector_join][sql_rewrite]")
{
  auto const handled = [](auto const& error) {
    try {
      throw error;
    } catch (std::exception const& e) {
      return sirius::vss::rethrow_or_warn(e, "nothing");
    }
  };
  CHECK_THROWS_AS(handled(duckdb::InterruptException()), duckdb::InterruptException);
  CHECK_THROWS_AS(handled(duckdb::FatalException("disk gone")), duckdb::FatalException);

  sirius::test::scoped_recording_log_sink log{"warn"};
  CHECK_FALSE(handled(duckdb::NotImplementedException("a shape the GPU does not run")));
  CHECK(log.records().empty());
  CHECK(handled(duckdb::InternalException("a bug")));
  CHECK(handled(duckdb::OutOfMemoryException("host")));
  CHECK(handled(rmm::out_of_memory("device")));
  CHECK(log.records().size() == 3);
}

namespace {

/// Cancels the query on @p con when a message holding @p at is logged, and keeps every message.
class cancelling_log_sink final : public sirius::log::sink {
 public:
  cancelling_log_sink(duckdb::Connection& con, std::string at) : _con(con), _at(std::move(at)) {}
  void set_level(sirius::log::level) override {}
  bool should_log(sirius::log::level level) const override
  {
    return level >= sirius::log::level::info;
  }
  void log(sirius::log::level level, std::source_location const&, std::string_view text) override
  {
    if (!should_log(level)) { return; }
    std::lock_guard lock(_mutex);
    _lines.emplace_back(text);
    if (text.find(_at) != std::string_view::npos) { _con.Interrupt(); }
  }
  bool flush() override { return true; }
  std::vector<std::string> lines() const
  {
    std::lock_guard lock(_mutex);
    return _lines;
  }

 private:
  duckdb::Connection& _con;
  std::string _at;
  mutable std::mutex _mutex;
  std::vector<std::string> _lines;
};

}  // namespace

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a cancel while the vector-join rewrite builds lists ends the query there",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  create_dedup_table(*this, "sr_cancel", "INTEGER");
  run_ok("SELECT * FROM pin_table(name => 'sr_cancel', tier => 'gpu', format => 'duckdb');");
  sirius::test::vector_join::scoped_env access_path;
  access_path.set("SIRIUS_VSS_ACCESS_PATH", "lists");
  run_ok("SET gpu_execution = true;");
  std::string const topk =
    "SELECT o.id, n.id FROM sr_cancel o, LATERAL (SELECT c.id FROM sr_cancel c ORDER BY "
    "array_distance(o.vec, c.vec) LIMIT 3) n;";
  {
    sirius::test::scoped_recording_log_sink const restores_the_sink{"info"};
    auto const sink = std::make_shared<cancelling_log_sink>(*con, "writing its codes");
    sirius::log::set_sink(sink, sirius::log::level::info);
    auto const error = query_error(topk);
    auto const lines = sink->lines();
    CHECK(error.find("Interrupted") != std::string::npos);
    CHECK(any_line_has(lines, "writing its codes"));
    CHECK_FALSE(any_line_has(lines, "built lists"));
    CHECK_FALSE(any_line_has(lines, "rewritten to sirius_knn_join_rel"));
  }
  auto const lines = rewrite_log([&] { run_ok(topk); });
  CHECK(any_line_has(lines, "built lists"));
  CHECK(any_line_has(lines, "rewritten to sirius_knn_join_rel"));
  run_ok("SELECT * FROM unpin_table('sr_cancel');");
}

namespace {

/// Plain SQL that becomes a vector join, one of each kind.
constexpr std::array kVectorJoins{
  "SELECT o.id, n.id FROM sr_probe o, LATERAL (SELECT c.id FROM sr_corpus c ORDER BY "
  "array_distance(o.vec, c.vec) LIMIT 3) n",
  "SELECT o.id, c.id FROM sr_probe o JOIN sr_corpus c ON array_distance(o.vec, c.vec) <= 0.9",
  "SELECT count(*) FROM sr_probe o, sr_corpus c WHERE array_distance(o.vec, c.vec) <= 0.9",
  "SELECT o.id, c.id FROM sr_probe o, sr_corpus c ORDER BY array_distance(o.vec, c.vec) LIMIT 5",
  "SELECT c.id, array_distance(c.vec, (SELECT vec FROM sr_one)) FROM sr_corpus c"};

/// Requires DuckDB's rows for @p sql as text and prepared, each time from a rewritten plan, and
/// with @p replayed from DuckDB after the GPU failed.
void require_duckdb_answers(SqlRewriteFixture& fx, std::string const& sql, bool replayed)
{
  INFO(sql);
  auto& con = *fx.con;
  fx.run_ok("SET gpu_execution = false;");
  auto const expected = sorted_rows(con, sql);
  fx.run_ok("SET gpu_execution = true;");
  auto const run = [&](std::string const& statement) {
    INFO(statement);
    auto const before = sirius::test::get_transparent_execution_stats(con);
    std::vector<std::vector<std::string>> got;
    auto const lines = rewrite_log([&] { got = sorted_rows(con, statement); });
    CHECK(any_line_has(lines, "rewritten "));
    CHECK(rows_match(got, expected));
    auto const after = sirius::test::get_transparent_execution_stats(con);
    CHECK((after.runtime_fallbacks > before.runtime_fallbacks) == replayed);
  };
  run(sql);
  fx.run_ok("PREPARE sr_replayed AS " + sql + ";");
  run("EXECUTE sr_replayed;");
  fx.run_ok("DEALLOCATE sr_replayed;");
}

}  // namespace

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a rewritten vector join out of GPU retries runs on DuckDB",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  sirius::test::scoped_sirius_setting const retries{
    *con, "sirius_test_gpu_task_retry_limit", std::uint64_t{1}};
  sirius::test::scoped_sirius_setting const no_wait{
    *con, "sirius_test_gpu_task_retry_backoff_ms", std::uint64_t{0}};
  sirius::test::scoped_sirius_setting const oom{
    *con, "sirius_test_inject_gpu_task_oom", std::uint64_t{1000}};
  for (std::string const sql : kVectorJoins) {
    require_duckdb_answers(*this, sql, true);
  }
  // With the fallback off the GPU's error is the answer.
  sirius::test::scoped_sirius_setting const no_fallback{*con, "enable_duckdb_fallback", false};
  CHECK(query_error(std::string(kVectorJoins[0]) + ";").find("cannot run on the CPU") ==
        std::string::npos);
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a rewritten vector join over rows not checkpointed runs on DuckDB",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  bool const update = GENERATE(false, true);
  INFO((update ? "updated" : "inserted"));
  run_ok("CREATE TABLE sr_changed AS SELECT id, vec FROM sr_corpus;");
  run_ok("CHECKPOINT;");
  run_ok(update ? "UPDATE sr_changed SET vec = (SELECT vec FROM sr_one) WHERE id % 1000 = 1;"
                : "INSERT INTO sr_changed SELECT id + 20000, vec FROM sr_probe;");
  for (std::string sql : kVectorJoins) {
    sql.replace(sql.find("sr_corpus"), 9, "sr_changed");
    INFO(sql);
    require_answer_matches_duckdb(*con, sql + ";");
    run_ok("PREPARE sr_replayed AS " + sql + ";");
    require_answer_matches_duckdb(*con, "EXECUTE sr_replayed;");
    run_ok("DEALLOCATE sr_replayed;");
  }
  run_ok("DROP TABLE sr_changed;");
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a scalar subquery that gives no vector gives every row a NULL distance",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  run_ok(
    "CREATE TABLE sr_queries AS SELECT id, CASE WHEN id % 7 <> 3 THEN vec END AS vec FROM "
    "sr_corpus;");
  run_ok("CHECKPOINT;");
  // No row, which DuckDB cannot tell from its statistics; a NULL; a vector from the same column.
  auto const no_vector = GENERATE(
    as<std::string>{}, "WHERE id % 7 = 3 AND (id + 4) % 7 = 1", "WHERE id = 17", "WHERE id = 18");
  INFO(no_vector);
  auto const distance = "array_distance(c.vec, (SELECT vec FROM sr_queries " + no_vector + "))";
  for (auto const& sql : {
         "SELECT c.id, " + distance + " AS d FROM sr_corpus c",
         "SELECT count(*), count(d) FROM (SELECT " + distance + " AS d FROM sr_corpus c)",
         "SELECT c.id FROM sr_corpus c WHERE " + distance + " <= 0.9",
         "SELECT c.id, " + distance + " AS d FROM sr_corpus c ORDER BY d, c.id DESC LIMIT 5",
       }) {
    auto const lines = rewrite_log([&] { require_answer_matches_duckdb(*con, sql + ";"); });
    CHECK(any_line_has(lines, "rewritten "));
    run_ok("PREPARE sr_no_vector AS " + sql + ";");
    require_answer_matches_duckdb(*con, "EXECUTE sr_no_vector;");
    run_ok("DEALLOCATE sr_no_vector;");
  }
  run_ok("DROP TABLE sr_queries;");
}

TEST_CASE("a plain-SQL vector join runs on DuckDB once the runtime is unavailable",
          "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  if (sirius::test::run_isolated()) { return; }
  SqlRewriteFixture fx;
  SqlRewriteTables tables(fx);
  fx.run_ok("SET gpu_execution = false;");
  std::vector<std::vector<std::vector<std::string>>> expected;
  for (auto const* sql : kVectorJoins) {
    expected.push_back(sorted_rows(*fx.con, sql));
  }
  fx.run_ok("SET gpu_execution = true;");
  // The first statement loses the runtime while it runs, the others find it gone.
  fx.run_ok("SET sirius_test_mark_runtime_unavailable_before_window = true;");
  for (std::size_t i = 0; i < kVectorJoins.size(); ++i) {
    std::string const sql = kVectorJoins[i];
    INFO(sql);
    CHECK(rows_match(sorted_rows(*fx.con, sql), expected[i]));
    fx.run_ok("PREPARE sr_gone AS " + sql + ";");
    CHECK(rows_match(sorted_rows(*fx.con, "EXECUTE sr_gone;"), expected[i]));
    fx.run_ok("DEALLOCATE sr_gone;");
  }
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "two distance joins in one FROM clause keep every column",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  // Two joins above one another, each reading by position what the other emits or passes up.
  std::string const pairs =
    "sr_probe p, sr_corpus r, sr_probe q, sr_corpus s WHERE array_distance(p.vec, r.vec) <= 0.8 "
    "AND array_distance(q.vec, s.vec) <= 0.8 AND r.cat = q.cat";
  std::string const shared = "sr_probe q JOIN sr_corpus a ON array_distance(q.vec, a.vec) <= 0.8 ";
  for (std::string const& sql :
       {"SELECT p.id, r.id, q.id, s.id FROM " + pairs,
        "SELECT p.id, r.id, q.id, s.id, p.cat, r.cat, q.cat, s.cat FROM " + pairs,
        "SELECT s.id, count(*), sum(p.id), sum(r.id), sum(q.id) FROM " + pairs + " GROUP BY s.id",
        "SELECT q.id, a.id, b.id FROM " + shared +
          "JOIN sr_corpus b ON array_distance(q.vec, b.vec) <= 0.8",
        "SELECT q.id, a.id, b.id FROM " + shared +
          "JOIN sr_corpus b ON array_distance(a.vec, b.vec) <= 0.6"}) {
    auto const lines = rewrite_log([&] { require_gpu_matches_duckdb(*con, sql + ";"); });
    CHECK_FALSE(any_line_has(lines, "kept DuckDB"));
  }
  auto const lines = rewrite_log(
    [&] { require_gpu_matches_duckdb(*con, "SELECT p.id, r.id, q.id, s.id FROM " + pairs + ";"); });
  CHECK(std::count_if(lines.begin(), lines.end(), [](std::string const& line) {
          return line.find("threshold join rewritten") != std::string::npos;
        }) == 2);
  // Forms part of which is DuckDB's.
  for (std::string const& sql :
       {"SELECT p.id, r.id, s.id, array_distance(p.vec, r.vec), array_distance(q.vec, s.vec) "
        "FROM " +
          pairs,
        std::string{
          "SELECT q.id, a.id, b.id FROM sr_probe q, sr_corpus a, sr_corpus b WHERE "
          "array_distance(q.vec, a.vec) <= 0.8 AND array_distance(q.vec, b.vec) <= 0.8 AND a.cat = "
          "b.cat"},
        std::string{
          "SELECT p.id, r.id, s.id FROM sr_probe p, sr_corpus r, sr_corpus s WHERE "
          "array_distance(p.vec, r.vec) <= 0.7 AND array_distance(r.vec, s.vec) <= 0.6 AND r.cat = "
          "s.cat"},
        std::string{
          "SELECT o.id, o.cat, n.id, q.id, s.id FROM sr_probe o, LATERAL (SELECT c.id, c.cat FROM "
          "sr_corpus c ORDER BY array_distance(o.vec, c.vec) LIMIT 3) n, sr_probe q, sr_corpus s "
          "WHERE array_distance(q.vec, s.vec) <= 0.8 AND s.cat = n.cat"}}) {
    require_answer_matches_duckdb(*con, sql + ";");
  }
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a corpus under an outer join or a window is joined with its rows as they are",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  // Half of these ids are in sr_corpus.
  run_ok("CREATE TABLE sr_some AS SELECT (i * 1000)::INTEGER AS id FROM range(40) t(i);");
  SqlRewriteTables tables(*this);
  std::string const corpus = GENERATE(
    as<std::string>{},
    "(SELECT s.id AS sid, r.* FROM sr_some s LEFT JOIN sr_corpus r ON s.id = r.id)",
    "(SELECT s.id AS sid, r.* FROM sr_corpus r RIGHT JOIN sr_some s ON s.id = r.id)",
    "(SELECT s.id AS sid, r.* FROM sr_some s FULL JOIN sr_corpus r ON s.id = r.id)",
    "(SELECT rank() OVER (ORDER BY id) AS sid, r.* FROM sr_corpus r)",
    "(SELECT count(*) OVER (PARTITION BY cat) AS sid, r.* FROM sr_corpus r)",
    "(SELECT s.id AS sid, r.* FROM sr_corpus r LEFT JOIN sr_some s ON s.id = r.id)",
    "(SELECT r.cat AS sid, r.* FROM sr_corpus r WHERE r.id NOT IN (SELECT id FROM sr_some))",
    "(SELECT r.cat AS sid, r.* FROM sr_corpus r WHERE r.id IN (SELECT id FROM sr_some))",
    "(SELECT DISTINCT ON (r.cat) r.cat AS sid, r.* FROM sr_corpus r ORDER BY r.cat, r.id)",
    "(SELECT r.cat AS sid, r.* FROM sr_corpus r ORDER BY r.id LIMIT 500)");
  for (auto const* probe : {"sr_probe", "sr_one"}) {
    require_answer_matches_duckdb(*con,
                                  std::string{"SELECT q.id, x.id, x.sid FROM "} + probe + " q, " +
                                    corpus + " x WHERE array_distance(q.vec, x.vec) <= 1.2;");
  }
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a global top-k keeps the pairs its later sort keys choose",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  // Every row holds one of three vectors, so the k-th distance is shared by many pairs.
  run_ok(
    "CREATE TABLE sr_ties AS SELECT i::INTEGER AS id, (i % 5)::INTEGER AS cat, "
    "list_transform(range(8), lambda d: ((i % 3) * 0.25 + d * 0.125)::FLOAT)::FLOAT[8] AS vec "
    "FROM range(3000) t(i);");
  SqlRewriteTables tables(*this);
  run_ok("SELECT * FROM pin_table(name => 'sr_ties', tier => 'gpu', format => 'duckdb');");
  for (auto const* order : {"array_distance(o.vec, c.vec), c.id DESC, o.id",
                            "array_distance(o.vec, c.vec), o.id DESC, c.id DESC",
                            "array_distance(o.vec, c.vec), c.cat DESC, c.id DESC, o.id"}) {
    for (auto const* from : {"sr_probe o, sr_ties c", "sr_ties o, sr_ties c"}) {
      require_answer_matches_duckdb(
        *con, std::string{"SELECT o.id, c.id FROM "} + from + " ORDER BY " + order + " LIMIT 7;");
    }
  }
  require_answer_matches_duckdb(
    *con,
    "SELECT c.id FROM sr_ties c ORDER BY array_distance(c.vec, (SELECT vec FROM sr_one)), c.id "
    "DESC LIMIT 7;");
  con->Query("SELECT * FROM unpin_table('sr_ties');");
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a distance bound that is not a number is read as DuckDB reads it",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  // NaN compares above every number: every pair is within it, and none is past it.
  for (std::string const bound : {"'nan'::FLOAT",
                                  "'inf'::FLOAT",
                                  "'-inf'::FLOAT",
                                  "(-1)::FLOAT",
                                  "0::FLOAT",
                                  "3.4028235e38::FLOAT",
                                  "'nan'::DOUBLE",
                                  "1e39::DOUBLE"}) {
    for (std::string const& predicate : {"array_distance(p.vec, c.vec) <= " + bound,
                                         "array_distance(p.vec, c.vec) < " + bound,
                                         "array_cosine_distance(p.vec, c.vec) <= " + bound,
                                         "array_cosine_similarity(p.vec, c.vec) >= " + bound,
                                         "array_inner_product(p.vec, c.vec) >= " + bound}) {
      require_answer_matches_duckdb(
        *con,
        "SELECT p.id, count(*), sum(c.id) FROM sr_probe p, sr_corpus c WHERE " + predicate +
          " GROUP BY p.id;");
    }
  }
}

namespace {

/// Runs @p act once, from the thread that logs the first line holding @p at.
class acting_log_sink final : public sirius::log::sink {
 public:
  acting_log_sink(std::string at, std::function<void()> act)
    : _at(std::move(at)), _act(std::move(act))
  {
  }
  void set_level(sirius::log::level) override {}
  bool should_log(sirius::log::level level) const override
  {
    return level >= sirius::log::level::info;
  }
  void log(sirius::log::level level, std::source_location const&, std::string_view text) override
  {
    if (should_log(level) && text.find(_at) != std::string_view::npos && !_acted.exchange(true)) {
      _act();
    }
  }
  bool flush() override { return true; }
  bool acted() const { return _acted; }

 private:
  std::string _at;
  std::function<void()> _act;
  std::atomic<bool> _acted{false};
};

/// The clusterings of @p schema.table's column vec the index cache holds.
std::vector<std::string> cached_clusterings(SqlRewriteFixture& fx,
                                            std::string const& schema,
                                            std::string const& table)
{
  auto ctx = fx.con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(ctx);
  return ctx->get_cuvs_index_cache().names_on_column(
    fx.attach_alias, schema, table, "vec", sirius::vss::index_kind::kmeans_centroids);
}

/// Those of cached_clusterings with lists built under them.
std::vector<std::string> cached_lists(SqlRewriteFixture& fx,
                                      std::string const& schema,
                                      std::string const& table)
{
  auto ctx = fx.con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(ctx);
  auto names = cached_clusterings(fx, schema, table);
  std::erase_if(names, [&](std::string const& name) {
    return !ctx->get_cuvs_index_cache().contains(name + "::lists");
  });
  return names;
}

std::string lateral_topk(std::string const& probe, std::string const& corpus)
{
  return "SELECT o.id, n.id FROM " + probe + " o, LATERAL (SELECT c.id FROM " + corpus +
         " c ORDER BY array_distance(o.vec, c.vec) LIMIT 3) n";
}

}  // namespace

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a vector join keeps the lists it was planned with",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  create_dedup_table(*this, "sr_held", "INTEGER");
  run_ok("SELECT * FROM pin_table(name => 'sr_held', tier => 'gpu', format => 'duckdb');");
  sirius::test::vector_join::scoped_env access_path;
  access_path.set("SIRIUS_VSS_ACCESS_PATH", "lists");
  auto const topk = lateral_topk("sr_held", "sr_held") + ";";
  require_gpu_matches_duckdb(*con, topk);
  REQUIRE(cached_lists(*this, "main", "sr_held").size() == 1);
  // Another connection may replace or drop them at any time after this statement was planned.
  auto ctx = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  sirius::test::scoped_recording_log_sink const restores_the_sink{"info"};
  auto const sink = std::make_shared<acting_log_sink>("physical plan replaced with GPU operator",
                                                      [&] { ctx->get_cuvs_index_cache().clear(); });
  con->Query("SET gpu_execution = false;");
  auto const expected = sorted_rows(*con, topk);
  con->Query("SET gpu_execution = true;");
  sirius::log::set_sink(sink, sirius::log::level::info);
  auto const before = sirius::test::get_transparent_execution_stats(*con);
  auto const got    = sorted_rows(*con, topk);
  sirius::test::require_transparent_execution_delta(
    before, sirius::test::get_transparent_execution_stats(*con), 1, 0, 1);
  CHECK(sink->acted());
  CHECK(rows_match(got, expected));
  run_ok("SELECT * FROM unpin_table('sr_held');");
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "tables of one name in two schemas keep a set of lists each",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  create_dedup_table(*this, "sr_twin", "INTEGER");
  run_ok("CREATE SCHEMA sr_other;");
  run_ok(
    "CREATE TABLE sr_other.sr_twin AS SELECT id, list_transform(vec, lambda x: "
    "-x)::FLOAT[16] AS vec FROM sr_twin;");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'sr_twin', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM pin_table(name => 'sr_other.sr_twin', tier => 'gpu', format => 'duckdb');");
  sirius::test::vector_join::scoped_env access_path;
  access_path.set("SIRIUS_VSS_ACCESS_PATH", "lists");
  require_gpu_matches_duckdb(*con,
                             lateral_topk("sr_twin", "sr_twin") + " UNION ALL " +
                               lateral_topk("sr_twin", "sr_other.sr_twin") + ";");
  for (auto const* schema : {"main", "sr_other"}) {
    CHECK(cached_lists(*this, schema, "sr_twin").size() == 1);
  }
  run_ok("SELECT * FROM unpin_table('sr_twin');");
  run_ok("SELECT * FROM unpin_table('sr_other.sr_twin');");
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "connections that first join a pinned table together build its lists once",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  create_dedup_table(*this, "sr_shared", "INTEGER");
  run_ok("SELECT * FROM pin_table(name => 'sr_shared', tier => 'gpu', format => 'duckdb');");
  sirius::test::vector_join::scoped_env access_path;
  access_path.set("SIRIUS_VSS_ACCESS_PATH", "lists");
  auto const topk = lateral_topk("sr_shared", "sr_shared") + ";";
  con->Query("SET gpu_execution = false;");
  auto const expected = sorted_rows(*con, topk);
  con->Query("SET gpu_execution = true;");

  constexpr int kConnections = 4;
  std::vector<std::unique_ptr<duckdb::Connection>> connections;
  for (int i = 0; i < kConnections; ++i) {
    connections.push_back(std::make_unique<duckdb::Connection>(*con->context->db));
    REQUIRE_FALSE(connections.back()->Query("USE " + attach_alias + ";")->HasError());
    REQUIRE_FALSE(connections.back()->Query("SET gpu_execution = true;")->HasError());
    REQUIRE_FALSE(connections.back()->Query("SET enable_duckdb_fallback = false;")->HasError());
  }
  std::vector<std::vector<std::vector<std::string>>> got(kConnections);
  std::vector<std::string> errors(kConnections);
  auto const lines = rewrite_log([&] {
    std::vector<std::thread> threads;
    for (int i = 0; i < kConnections; ++i) {
      threads.emplace_back([&, i] {
        auto result = connections[i]->Query(topk);
        if (result->HasError()) {
          errors[i] = result->GetError();
        } else {
          got[i] = collect_rows(*result, /*sort=*/true);
        }
      });
    }
    for (auto& thread : threads) {
      thread.join();
    }
  });
  for (int i = 0; i < kConnections; ++i) {
    CHECK(errors[i] == "");
    CHECK(got[i].size() == expected.size());
    CHECK(rows_match(got[i], expected));
  }
  CHECK(std::count_if(lines.begin(), lines.end(), [](std::string const& line) {
          return line.find("built lists") != std::string::npos;
        }) == 1);
  connections.clear();
  run_ok("SELECT * FROM unpin_table('sr_shared');");
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "unpin_table frees the lists built over the pin",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  create_dedup_table(*this, "sr_freed", "INTEGER");
  run_ok("SELECT * FROM pin_table(name => 'sr_freed', tier => 'gpu', format => 'duckdb');");
  sirius::test::vector_join::scoped_env access_path;
  access_path.set("SIRIUS_VSS_ACCESS_PATH", "lists");
  require_gpu_matches_duckdb(*con, lateral_topk("sr_freed", "sr_freed") + ";");
  run_ok("SELECT * FROM sirius_kmeans_fit('sr_freed', 'vec', name => 'sr_mine', n_clusters => 4);");
  run_ok("SELECT * FROM sirius_kmeans_build_lists('sr_freed', 'vec', 'sr_mine');");
  auto ctx = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  std::vector<std::weak_ptr<sirius::vss::pinned_index_entry const>> lists;
  for (auto const& name : cached_lists(*this, "main", "sr_freed")) {
    lists.push_back(ctx->get_cuvs_index_cache().find(name + "::lists"));
  }
  REQUIRE(lists.size() == 2);
  bool const dropped = GENERATE(false, true);
  if (dropped) { run_ok("DROP TABLE sr_freed;"); }
  run_ok("SELECT * FROM unpin_table('sr_freed');");
  for (auto const& held : lists) {
    CHECK(held.expired());
  }
  // A clustering the user named is the user's: its centroids serve the table pinned again.
  CHECK(cached_clusterings(*this, "main", "sr_freed") == std::vector<std::string>{"sr_mine"});
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "pinning a table again frees the lists built over its earlier pin",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  create_dedup_table(*this, "sr_source", "INTEGER");
  run_ok("CREATE TABLE sr_again AS SELECT *, id % 7 AS extra FROM sr_source;");
  run_ok("CHECKPOINT;");
  struct again {
    std::string first;
    std::string change;
    std::string second;
  };
  std::string const gpu              = "tier => 'gpu', format => 'duckdb'";
  auto const [first, change, second] = std::vector<again>{
    {gpu, "", gpu},
    {gpu + ", cols => ['id', 'vec']", "", gpu + ", cols => ['extra']"},
    {gpu,
     "INSERT INTO sr_again SELECT id + 900, list_transform(vec, lambda x: -x), extra FROM "
     "sr_again;",
     gpu},
    {gpu, "", "tier => 'host', format => 'duckdb'"}}[GENERATE(as<std::size_t>{}, 0, 1, 2, 3)];
  INFO(first << " then " << change << " " << second);
  run_ok("SELECT * FROM pin_table(name => 'sr_again', " + first + ");");
  sirius::test::vector_join::scoped_env access_path;
  access_path.set("SIRIUS_VSS_ACCESS_PATH", "lists");
  require_gpu_matches_duckdb(*con, lateral_topk("sr_again", "sr_again") + ";");
  run_ok("SELECT * FROM sirius_kmeans_fit('sr_again', 'vec', name => 'sr_mine', n_clusters => 4);");
  run_ok("SELECT * FROM sirius_kmeans_build_lists('sr_again', 'vec', 'sr_mine');");
  auto ctx = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  std::vector<std::weak_ptr<sirius::vss::pinned_index_entry const>> lists;
  for (auto const& name : cached_lists(*this, "main", "sr_again")) {
    lists.push_back(ctx->get_cuvs_index_cache().find(name + "::lists"));
  }
  REQUIRE(lists.size() == 2);
  if (!change.empty()) {
    run_ok(change);
    run_ok("CHECKPOINT;");
  }
  run_ok("SELECT * FROM pin_table(name => 'sr_again', " + second + ");");
  for (auto const& held : lists) {
    CHECK(held.expired());
  }
  CHECK(cached_clusterings(*this, "main", "sr_again") == std::vector<std::string>{"sr_mine"});
  require_gpu_matches_duckdb(*con, lateral_topk("sr_again", "sr_again") + ";");
  run_ok("SELECT * FROM unpin_table('sr_again');");
  CHECK(cached_lists(*this, "main", "sr_again").empty());
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a prepared vector join holds nothing of a table once it is unpinned",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  create_dedup_table(*this, "sr_kept", "INTEGER");
  auto const ctx = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(ctx);
  auto const gpu_spaces =
    ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
  REQUIRE_FALSE(gpu_spaces.empty());
  auto const& space = *gpu_spaces.front();
  auto const pin    = [&] {
    run_ok("SELECT * FROM pin_table(name => 'sr_kept', tier => 'gpu', format => 'duckdb');");
  };
  run_ok("SET gpu_execution = false;");
  auto const expected = sorted_rows(*con, lateral_topk("sr_kept", "sr_kept") + ";");
  run_ok("SET gpu_execution = true;");
  REQUIRE(expected.size() == 900 * 3);

  // Every cluster is probed, so that each form's answer is the nearest rows.
  struct form {
    char const* label;
    char const* arguments;
    bool named;
    bool lists;
  };
  auto const [label, arguments, named, lists] = GENERATE(
    values<form>({{"brute force", "", false, false},
                  {"lists of a named clustering",
                   ", search_mode => 'approx', clustering => 'sr_kept_c', n_probes => 4",
                   true,
                   true},
                  {"lists the join builds", ", n_clusters => 4, n_probes => 4", false, true}}));
  bool const by_client = GENERATE(false, true);
  INFO(label << (by_client ? ", prepared by the client" : ", PREPARE"));
  std::string const topk =
    std::string{
      "SELECT left_id, right_id FROM sirius_knn_join('sr_kept', 'vec', 'sr_kept', 'vec', k => 3"} +
    arguments + ")";
  pin();
  if (named) {
    run_ok(
      "SELECT * FROM sirius_kmeans_fit('sr_kept', 'vec', name => 'sr_kept_c', n_clusters => 4);");
    run_ok("SELECT * FROM sirius_kmeans_build_lists('sr_kept', 'vec', 'sr_kept_c');");
  }
  std::vector<std::weak_ptr<void const>> held;
  auto const watch = [&] {
    auto const entry = ctx->get_scan_manager().find_pinned_entry("sr_kept");
    REQUIRE(entry);
    held.push_back(entry);
    for (auto const& name : cached_lists(*this, "main", "sr_kept")) {
      held.push_back(ctx->get_cuvs_index_cache().find(name + "::lists"));
    }
  };
  duckdb::unique_ptr<duckdb::PreparedStatement> client;
  if (by_client) {
    client = con->Prepare(topk);
    REQUIRE(client);
    INFO(client->GetError());
    REQUIRE_FALSE(client->HasError());
  } else {
    run_ok("PREPARE sr_kept_join AS " + topk + ";");
  }
  watch();
  // Other connections' statements are counted too, so only the runs on the GPU are looked at.
  auto const answer = [&] {
    auto const before = sirius::test::get_transparent_execution_stats(*con);
    std::vector<std::vector<std::string>> rows;
    if (by_client) {
      duckdb::vector<duckdb::Value> none;
      auto const result = client->Execute(none);
      REQUIRE_FALSE(result->HasError());
      rows = collect_rows(*result, /*sort=*/true);
    } else {
      rows = sorted_rows(*con, "EXECUTE sr_kept_join;");
    }
    auto const after = sirius::test::get_transparent_execution_stats(*con);
    CHECK(after.executions == before.executions + 1);
    CHECK(after.runtime_fallbacks == before.runtime_fallbacks);
    return rows;
  };
  auto const unpin = [&] {
    run_ok("SELECT * FROM unpin_table('sr_kept');");
    for (auto const& one : held) {
      CHECK(one.expired());
    }
    held.clear();
  };
  // Never executed, then executed over a later pin.
  unpin();
  pin();
  if (named) { run_ok("SELECT * FROM sirius_kmeans_build_lists('sr_kept', 'vec', 'sr_kept_c');"); }
  CHECK(answer() == expected);
  watch();
  CHECK((held.size() > 1) == lists);

  // Another connection unpins the table from within the statement's execution window.
  duckdb::Connection other(*con->context->db);
  REQUIRE_FALSE(other.Query("USE " + attach_alias + ";")->HasError());
  std::string failed;
  std::jthread unpinning;
  {
    sirius::test::vector_join::scoped_env slow;
    slow.set("SIRIUS_VSS_CHUNK_SLOW_MS", "200");
    sirius::test::scoped_recording_log_sink const restores_the_sink{"info"};
    auto const sink =
      std::make_shared<acting_log_sink>("reusing finalize-validated Sirius plan", [&] {
        unpinning = std::jthread([&] {
          auto const result = other.Query("SELECT * FROM unpin_table('sr_kept');");
          if (result->HasError()) { failed = result->GetError(); }
        });
      });
    sirius::log::set_sink(sink, sirius::log::level::info);
    auto const rows = answer();
    REQUIRE(sink->acted());
    unpinning.join();
    CHECK(rows == expected);
  }
  CHECK(failed == "");
  for (auto const& one : held) {
    CHECK(one.expired());
  }
  auto const free_before = space.get_available_memory();
  if (by_client) {
    client.reset();
  } else {
    run_ok("DEALLOCATE sr_kept_join;");
  }
  CHECK(space.get_available_memory() == free_before);
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a cancelled build of lists leaves no clustering behind",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  using namespace std::chrono;
  create_dedup_table(*this, "sr_stopped", "INTEGER");
  run_ok("SET gpu_execution = true;");
  std::string const topk =
    "SELECT left_id, right_id FROM sirius_knn_join('sr_stopped', 'vec', 'sr_stopped', 'vec', "
    "k => 3, n_clusters => 64);";
  auto const ctx = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(ctx);
  // Finds by halving a delay at which the cancel arrives during the fit: sooner no centroids are
  // cached, and later their lists are built.
  microseconds sooner{0};
  microseconds later{4000000};
  bool cancelled_in_the_fit = false;
  for (int attempt = 0; attempt < 40 && !cancelled_in_the_fit; ++attempt) {
    run_ok("SELECT * FROM pin_table(name => 'sr_stopped', tier => 'gpu', format => 'duckdb');");
    auto const delay = (sooner + later) / 2;
    std::atomic<bool> done{false};
    std::atomic<bool> fitted{false};
    auto const start = steady_clock::now();
    std::thread watch([&] {
      bool cancelled = false;
      while (!done && !(cancelled && fitted)) {
        if (!cancelled && steady_clock::now() - start >= delay) {
          con->Interrupt();
          cancelled = true;
        }
        if (!ctx->get_cuvs_index_cache()
               .names_on_column(attach_alias,
                                "main",
                                "sr_stopped",
                                "vec",
                                sirius::vss::index_kind::kmeans_centroids)
               .empty()) {
          fitted = true;
        }
      }
    });
    auto const result = con->Query(topk);
    done              = true;
    watch.join();
    auto const lists = cached_lists(*this, "main", "sr_stopped");
    INFO("attempt " << attempt << ", cancelled after " << delay.count()
                    << " us: " << (result->HasError() ? result->GetError() : "answered"));
    CHECK(cached_clusterings(*this, "main", "sr_stopped") == lists);
    if (!lists.empty()) {
      later = delay;
    } else if (!fitted) {
      sooner = delay;
    } else {
      cancelled_in_the_fit = true;
      CHECK(result->HasError());
    }
    run_ok("SELECT * FROM unpin_table('sr_stopped');");
    CHECK(cached_clusterings(*this, "main", "sr_stopped").empty());
  }
  CHECK(cancelled_in_the_fit);
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "EXPLAIN of a vector join builds no lists",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  create_dedup_table(*this, "sr_explained", "INTEGER");
  run_ok("SELECT * FROM pin_table(name => 'sr_explained', tier => 'gpu', format => 'duckdb');");
  sirius::test::vector_join::scoped_env access_path;
  access_path.set("SIRIUS_VSS_ACCESS_PATH", "lists");
  auto const topk      = lateral_topk("sr_explained", "sr_explained") + ";";
  auto const explained = rewrite_log([&] { run_ok("EXPLAIN " + topk); });
  CHECK_FALSE(any_line_has(explained, "built lists"));
  CHECK(any_line_has(explained, "rewritten to sirius_knn_join_rel"));
  CHECK(cached_lists(*this, "main", "sr_explained").empty());
  CHECK(any_line_has(rewrite_log([&] { run_ok("EXPLAIN ANALYZE " + topk); }), "built lists"));
  run_ok("SELECT * FROM unpin_table('sr_explained');");
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a sampled table is joined by its sample",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  // One seed for every statement; a system sample takes whole vectors of rows.
  for (std::string const sample : {"40% (system, 3)", "40% (bernoulli, 3)"}) {
    auto const some = "(SELECT id, vec FROM sr_corpus TABLESAMPLE " + sample + ")";
    con->Query("SET gpu_execution = false;");
    auto const rows = std::stoll(sorted_rows(*con, "SELECT count(*) FROM " + some + ";")[0][0]);
    REQUIRE(rows > 1000);
    REQUIRE(rows < 19000);
    for (std::string const& sql :
         {"SELECT count(id), sum(id) FROM " + some,
          "SELECT p.id, c.id FROM sr_probe p, " + some +
            " c WHERE array_distance(p.vec, c.vec) <= 0.8",
          "SELECT p.id, c.id FROM " + some +
            " p, sr_probe c WHERE array_distance(p.vec, c.vec) <= 0.8",
          lateral_topk("sr_probe", some),
          lateral_topk(some, "sr_probe"),
          "SELECT p.id, c.id FROM sr_probe p, " + some +
            " c ORDER BY array_distance(p.vec, c.vec) LIMIT 9",
          "SELECT c.id FROM " + some +
            " c WHERE array_distance(c.vec, (SELECT vec FROM sr_one)) <= 0.9"}) {
      require_answer_matches_duckdb(*con, sql + ";");
    }
  }
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a probe row whose clusters hold fewer than k rows is answered by DuckDB",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  create_dedup_table(*this, "sr_alone", "INTEGER");
  run_ok("SELECT * FROM pin_table(name => 'sr_alone', tier => 'gpu', format => 'duckdb');");
  // Every row is a centroid, so every cluster holds one row.
  run_ok(
    "SELECT * FROM sirius_kmeans_fit('sr_alone', 'vec', name => 'sr_singles', rows_are_centroids "
    "=> true);");
  run_ok("SELECT * FROM sirius_kmeans_build_lists('sr_alone', 'vec', 'sr_singles');");
  auto const explicit_join = [](int k) {
    return "SELECT left_id, right_id FROM sirius_knn_join('sr_alone', 'vec', 'sr_alone', 'vec', "
           "k => " +
           std::to_string(k) +
           ", search_mode => 'approx', clustering => 'sr_singles', n_probes => 1);";
  };
  run_ok("SET gpu_execution = true;");
  auto const refused = con->Query(explicit_join(3));
  REQUIRE(refused->HasError());
  CHECK(refused->GetError().find("reaches only 1 corpus rows, fewer than k=3") !=
        std::string::npos);
  for (auto const& row : sorted_rows(*con, explicit_join(1))) {
    CHECK(row[0] == row[1]);
  }
  run_ok("SET vector_join_clustering = 'sr_singles';");
  run_ok("SET vector_join_probes = 1;");
  auto const topk = lateral_topk("sr_alone", "sr_alone") + ";";
  con->Query("SET gpu_execution = false;");
  auto const expected = sorted_rows(*con, topk);
  con->Query("SET gpu_execution = true;");
  auto const before = sirius::test::get_transparent_execution_stats(*con);
  auto const lines  = rewrite_log([&] { CHECK(rows_match(sorted_rows(*con, topk), expected)); });
  CHECK(any_line_has(lines, "clusters of 'sr_singles'"));
  sirius::test::require_transparent_execution_delta(
    before, sirius::test::get_transparent_execution_stats(*con), 1, 0, 1, 1);
  run_ok("RESET vector_join_probes;");
  run_ok("RESET vector_join_clustering;");
  run_ok("SELECT * FROM unpin_table('sr_alone');");
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a cosine join answers for zero vectors as DuckDB does",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  SqlRewriteTables tables(*this);
  run_ok(
    "CREATE TABLE sr_zeros AS SELECT id, CASE WHEN id % 5000 = 7 THEN "
    "list_transform(vec, lambda x: 0)::FLOAT[8] ELSE vec END AS vec FROM sr_corpus;");
  run_ok("CHECKPOINT;");
  bool const pinned = GENERATE(true, false);
  if (pinned) {
    run_ok("SELECT * FROM pin_table(name => 'sr_zeros', tier => 'gpu', format => 'duckdb');");
  }
  // DuckDB's similarity to a zero vector is NaN, which it orders above every number.
  for (std::string const predicate : {"array_cosine_similarity(p.vec, c.vec) >= 0.9",
                                      "array_cosine_similarity(p.vec, c.vec) > 0.9",
                                      "array_cosine_distance(p.vec, c.vec) <= 0.1",
                                      "array_cosine_distance(p.vec, c.vec) < 0.1"}) {
    require_answer_matches_duckdb(
      *con, "SELECT p.id, c.id FROM sr_probe p, sr_zeros c WHERE " + predicate + ";");
    require_answer_matches_duckdb(
      *con, "SELECT p.id, c.id FROM sr_zeros p, sr_probe c WHERE " + predicate + ";");
  }
  for (std::string const order :
       {"array_cosine_similarity(p.vec, c.vec) DESC", "array_cosine_distance(p.vec, c.vec)"}) {
    require_answer_matches_duckdb(*con,
                                  "SELECT p.id, n.id FROM sr_probe p, LATERAL (SELECT c.id FROM "
                                  "sr_zeros c ORDER BY " +
                                    order + " LIMIT 4) n;");
  }
  if (pinned) { run_ok("SELECT * FROM unpin_table('sr_zeros');"); }
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a per-row top-k over a joined corpus returns k rows where DuckDB expects fewer",
                 "[integration][gpu_execution][array][vss][vector_join]")
{
  SqlRewriteTables tables(*this);
  auto const vec = [](std::string const& seed) {
    return "list_transform(range(16), lambda d: ((hash(i * 100 + d + " + seed +
           ") % 2000)::FLOAT / 1000.0 - 1.0))::FLOAT[16] AS vec";
  };
  run_ok("CREATE TABLE sr_docs AS SELECT i::INTEGER AS id, (i % 1000)::INTEGER AS author, " +
         vec("0") + " FROM range(20000) t(i);");
  run_ok("CREATE TABLE sr_asks AS SELECT i::INTEGER AS id, " + vec("77777777") +
         " FROM range(30) t(i);");
  run_ok(
    "CREATE TABLE sr_authors AS SELECT i::INTEGER AS id, (i % 20)::INTEGER AS org, "
    "CASE WHEN i % 20 = 3 THEN 'X' ELSE 'c' || (i % 20) END AS country, "
    "CASE WHEN i % 20 = 3 THEN 'Y' ELSE 'k' || (i % 20) END AS kind FROM range(1000) t(i);");
  run_ok("CREATE TABLE sr_orgs AS SELECT i::INTEGER AS id, 'n' || i AS name FROM range(20) t(i);");
  run_ok("CHECKPOINT;");
  // Every condition picks the same 50 authors, so 1,000 documents pass; DuckDB takes the
  // conditions as independent.
  std::string const star =
    "(SELECT r.id, r.vec FROM sr_docs r JOIN sr_authors a ON r.author = a.id JOIN sr_orgs o ON "
    "a.org = o.id JOIN sr_authors b ON r.author = b.id WHERE o.name = 'n3' AND a.country = 'X' AND "
    "b.kind = 'Y')";
  REQUIRE(con->ExtractPlan("SELECT * FROM " + star + " s;")->EstimateCardinality(*con->context) <
          10);
  REQUIRE(sirius::test::vector_join::scalar_i64(*con, "SELECT count(*) FROM " + star + " s;") ==
          1000);

  auto const topk =
    [](std::string const& probe, std::string const& corpus, std::string const& distance, int k) {
      return "SELECT p.id, n.id, n.d FROM " + probe + " p, LATERAL (SELECT c.id, " + distance +
             "(p.vec, c.vec) AS d FROM " + corpus + " c ORDER BY d LIMIT " + std::to_string(k) +
             ") n;";
    };
  for (std::string const path : {"cost", "brute", "lists"}) {
    sirius::test::vector_join::scoped_env forced;
    forced.set("SIRIUS_VSS_ACCESS_PATH", path);
    for (int const k : {10, 100, 2000}) {
      INFO("path " << path << ", k " << k);
      require_gpu_alone_matches_duckdb(*con, topk("sr_asks", star, "array_distance", k));
      require_gpu_alone_matches_duckdb(*con, topk("sr_asks", star, "array_cosine_distance", k));
    }
    INFO("path " << path << ", underestimated probe");
    require_gpu_alone_matches_duckdb(*con, topk(star, "sr_docs", "array_distance", 5));
  }
}

TEST_CASE_METHOD(SqlRewriteFixture,
                 "a join planned after its lists were replaced or dropped answers without them",
                 "[integration][gpu_execution][array][vss][vector_join][sql_rewrite]")
{
  auto const vec = [](std::string const& seed) {
    return "list_transform(range(16), lambda d: ((hash(i * 100 + d + " + seed +
           ") % 2000)::FLOAT / 1000.0 - 1.0))::FLOAT[16] AS vec";
  };
  run_ok("CREATE TABLE sr_docs AS SELECT i::INTEGER AS id, " + vec("0") +
         " FROM range(20000) t(i);");
  run_ok("CREATE TABLE sr_asks AS SELECT i::INTEGER AS id, " + vec("77777777") +
         " FROM range(200) t(i);");
  run_ok("CHECKPOINT;");
  for (auto const* t : {"sr_docs", "sr_asks"}) {
    run_ok(std::string{"SELECT * FROM pin_table(name => '"} + t +
           "', tier => 'gpu', format => 'duckdb');");
  }
  auto const cluster = [](int clusters) {
    return std::vector<std::string>{
      "SELECT * FROM sirius_kmeans_fit('sr_docs', 'vec', name => 'sr_named', n_clusters => " +
        std::to_string(clusters) + ");",
      "SELECT * FROM sirius_kmeans_build_lists('sr_docs', 'vec', 'sr_named');"};
  };
  sirius::test::vector_join::scoped_env access_path;
  access_path.set("SIRIUS_VSS_ACCESS_PATH", "lists");

  std::string const within =
    "SELECT p.id, c.id, array_distance(p.vec, c.vec) FROM sr_asks p, sr_docs c WHERE "
    "array_distance(p.vec, c.vec) <= 2.2;";
  std::string const nearest =
    "SELECT p.id, n.id, n.d FROM sr_asks p, LATERAL (SELECT c.id, array_distance(p.vec, c.vec) AS "
    "d FROM sr_docs c ORDER BY d LIMIT 5) n;";
  std::string const call = "SELECT * FROM sirius_knn_join('sr_asks','vec','sr_docs','vec', ";
  struct join {
    std::string sql;
    std::string in_duckdb;
  };
  auto const j =
    std::vector<join>{{within, within},
                      {nearest, nearest},
                      {call + "eps => 2.2);", within},
                      {call + "k => 5);", nearest}}[GENERATE(as<std::size_t>{}, 0, 1, 2, 3)];
  // Refitted with more clusters, pinned again, or dropped (no statement).
  auto const change = std::vector<std::vector<std::string>>{
    cluster(64),
    {"SELECT * FROM unpin_table('sr_docs');",
     "SELECT * FROM pin_table(name => 'sr_docs', tier => 'gpu', format => 'duckdb');"},
    {}}[GENERATE(as<std::size_t>{}, 0, 1, 2)];
  INFO(j.sql << " then " << (change.empty() ? "lists dropped" : change.front()));

  for (auto const& sql : cluster(4)) {
    run_ok(sql);
  }
  con->Query("SET gpu_execution = false;");
  auto const expected = sorted_rows(*con, j.in_duckdb);
  con->Query("SET gpu_execution = true;");
  duckdb::Connection other(*con->context->db);
  REQUIRE_FALSE(other.Query("USE " + attach_alias + ";")->HasError());

  auto ctx = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  sirius::test::scoped_recording_log_sink const restores_the_sink{"info"};
  std::string failed;
  auto const sink =
    std::make_shared<acting_log_sink>("through the lists of clustering 'sr_named'", [&] {
      std::thread([&] {
        for (auto const& sql : change) {
          auto const result = other.Query(sql);
          if (result->HasError()) { failed += result->GetError(); }
        }
      }).join();
      if (change.empty()) { ctx->get_cuvs_index_cache().clear(); }
    });
  sirius::log::set_sink(sink, sirius::log::level::info);
  auto const got = [&] {
    sirius::test::scoped_sirius_setting const no_fallback{*con, "enable_duckdb_fallback", false};
    return sorted_rows(*con, j.sql);
  }();
  CHECK(sink->acted());
  CHECK(failed == "");
  CHECK(got.size() == expected.size());
  CHECK(rows_match(got, expected));
  for (auto const* t : {"sr_docs", "sr_asks"}) {
    run_ok(std::string{"SELECT * FROM unpin_table('"} + t + "');");
  }
}
