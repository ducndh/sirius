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
 * @file test_gpu_execution_vector_join_call.cpp
 * @brief sirius_knn_join called inside a larger statement: what DuckDB does around the call, and
 *        writes to the pinned tables it reads.
 */

#include "sirius_context.hpp"

#include <catch.hpp>
#include <duckdb.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/transparent_execution_test_utils.hpp>
#include <utils/vector_join_test_utils.hpp>

#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>

namespace {

using sirius::test::vector_join::expect_error;
using sirius::test::vector_join::ok_rows;
using sirius::test::vector_join::query_ok;
using sirius::test::vector_join::scalar_i64;

/// A probe side of 100 rows and a corpus of 200, pinned. Rows i and i + 50 of the corpus are equal,
/// and every probe row is a corpus row.
class VectorJoinCallFixture : public sirius::test::GpuExecutionFixture {
 public:
  VectorJoinCallFixture()
  {
    auto const vec = [](std::string const& row) {
      return "list_transform(range(16), lambda d: ((hash(" + row +
             " * 100 + d) % 2000)::FLOAT / 1000.0 - 1.0))::FLOAT[16]";
    };
    run_ok("CREATE TABLE vc_left AS SELECT i::INTEGER AS id, " + vec("(i % 50)") +
           " AS vec FROM range(100) t(i);");
    run_ok("CREATE TABLE vc_right AS SELECT i::INTEGER AS id, " + vec("(i % 50 + i // 100 * 50)") +
           " AS vec FROM range(200) t(i);");
    run_ok("CREATE TABLE vc_out (l INTEGER, r INTEGER);");
    run_ok("CREATE VIEW vc_view AS SELECT * FROM vc_right WHERE id < 150;");
    run_ok("CHECKPOINT;");
    pin("vc_left");
    pin("vc_right");
  }
  ~VectorJoinCallFixture()
  {
    con->Query("SELECT * FROM unpin_table('vc_left');");
    con->Query("SELECT * FROM unpin_table('vc_right');");
  }
  void pin(std::string const& table)
  {
    run_ok("SELECT * FROM pin_table(name => '" + table + "', tier => 'gpu', format => 'duckdb');");
  }
  std::vector<std::vector<std::string>> duckdb_rows(std::string const& sql)
  {
    run_ok("SET gpu_execution = false;");
    auto rows = ok_rows(*con, sql);
    run_ok("SET gpu_execution = true;");
    return rows;
  }
};

constexpr char const* kCall = "sirius_knn_join('vc_left','vec','vc_right','vec'";

}  // namespace

TEST_CASE_METHOD(VectorJoinCallFixture,
                 "a LIMIT above sirius_knn_join holds whatever the join's row count",
                 "[integration][gpu_execution][array][vss][vector_join]")
{
  std::string const pairs = "SELECT left_id, right_id FROM " + std::string(kCall);
  // Every one of the 20,000 pairs is within the radius: 200 for each probe row.
  CHECK(ok_rows(*con, pairs + ", eps => 100.0);").size() == 20000);
  for (auto const limit : {500, 1001, 5000, 19999, 20001}) {
    INFO(limit);
    CHECK(ok_rows(*con, pairs + ", eps => 100.0) LIMIT " + std::to_string(limit) + ";").size() ==
          static_cast<std::size_t>(std::min(limit, 20000)));
  }
  // A view's row count is not known when the call is bound.
  std::string const over_view =
    "SELECT left_id, right_id FROM sirius_knn_join('vc_left','vec','vc_view','vec', build_source "
    "=> 'scan', k => 3)";
  CHECK(ok_rows(*con, over_view + ";").size() == 300);
  CHECK(ok_rows(*con, over_view + " LIMIT 7;").size() == 7);
  // The relational form, and a join of the join's rows, whose own count DuckDB derives from it.
  CHECK(ok_rows(*con,
                "SELECT left_id, right_id FROM sirius_knn_join_rel((SELECT id, vec FROM vc_left), "
                "'vec', 'vc_right', 'vec', eps => 100.0) LIMIT 5000;")
          .size() == 5000);
  CHECK(ok_rows(*con,
                "SELECT j.left_id, j.right_id FROM (" + pairs +
                  ", eps => 100.0)) j JOIN vc_left l ON l.id = j.left_id LIMIT 5000;")
          .size() == 5000);
}

TEST_CASE_METHOD(VectorJoinCallFixture,
                 "sirius_knn_join takes any eps it is given as a radius",
                 "[integration][gpu_execution][array][vss][vector_join]")
{
  std::string const pairs = "SELECT left_id, right_id FROM " + std::string(kCall);
  auto const equal        = duckdb_rows(
    "SELECT l.id, r.id FROM vc_left l, vc_right r WHERE array_distance(l.vec, r.vec) <= 0;");
  REQUIRE(equal.size() == 200);
  CHECK(ok_rows(*con, pairs + ", eps => 0);") == equal);
  CHECK(ok_rows(*con, pairs + ", eps => 0.0, metric => 'l2');") == equal);
  CHECK(ok_rows(*con, pairs + ", eps => 0, join_mode => 'threshold');") == equal);
  // Equal rows have equal unit rows, so their cosine distance is 0 too.
  CHECK(ok_rows(*con, pairs + ", eps => 0, metric => 'cosine', output_type => 'distance');") ==
        equal);
  // The other two bound the score they return.
  CHECK(ok_rows(*con, pairs + ", eps => 0, metric => 'cosine');") ==
        duckdb_rows("SELECT l.id, r.id FROM vc_left l, vc_right r WHERE "
                    "array_cosine_similarity(l.vec, r.vec) >= 0;"));
  CHECK(ok_rows(*con, pairs + ", eps => 0, metric => 'ip');") ==
        duckdb_rows("SELECT l.id, r.id FROM vc_left l, vc_right r WHERE "
                    "array_inner_product(l.vec, r.vec) >= 0;"));
  // Without one the call is a top-k join.
  CHECK(ok_rows(*con, pairs + ", k => 2);").size() == 200);

  for (auto const* metric : {"l2", "cosine", "ip"}) {
    expect_error(
      *con, pairs + ", eps => 'nan'::DOUBLE, metric => '" + metric + "');", "eps must be a number");
  }
  for (auto const* mode : {"per-row", "global"}) {
    expect_error(*con,
                 pairs + ", eps => 0.5, join_mode => '" + mode + "');",
                 "eps applies to join_mode => 'threshold'");
  }
}

TEST_CASE_METHOD(VectorJoinCallFixture,
                 "a write inside another statement is noted for the pin it writes to",
                 "[integration][gpu_execution][array][vss][vector_join]")
{
  std::string const pairs = "SELECT left_id, right_id FROM " + std::string(kCall) +
                            ", eps => 0.0, join_mode => "
                            "'threshold');";
  run_ok("CREATE TABLE vc_spare AS SELECT id + 1000 AS id, vec FROM vc_right WHERE id < 10;");
  REQUIRE(ok_rows(*con, pairs).size() == 200);
  // As many rows out as in, so the row count says nothing.
  std::string const form = GENERATE(as<std::string>{}, "explain", "cte", "merge");
  INFO(form);
  if (form == "explain") {
    run_ok("EXPLAIN ANALYZE DELETE FROM vc_right WHERE id < 10;");
    run_ok("EXPLAIN ANALYZE INSERT INTO vc_right SELECT * FROM vc_spare;");
  } else if (form == "cte") {
    run_ok("WITH d AS (DELETE FROM vc_right WHERE id < 10 RETURNING id) SELECT count(*) FROM d;");
    run_ok(
      "WITH i AS (INSERT INTO vc_right SELECT * FROM vc_spare RETURNING id) SELECT count(*) FROM "
      "i;");
  } else {
    run_ok(
      "MERGE INTO vc_right t USING (SELECT id AS key, * FROM vc_spare UNION ALL SELECT id - 1000, "
      "id, vec FROM vc_spare) s ON t.id = s.key WHEN MATCHED THEN DELETE WHEN NOT MATCHED THEN "
      "INSERT (id, vec) VALUES (s.id, s.vec);");
  }
  run_ok("FORCE CHECKPOINT;");
  REQUIRE(scalar_i64(*con, "SELECT count(*) FROM vc_right WHERE id >= 1000;") == 10);
  expect_error(*con, pairs, "no longer holds the table's rows");
}

TEST_CASE_METHOD(VectorJoinCallFixture,
                 "a prepared write from sirius_knn_join does not read rows deleted since",
                 "[integration][gpu_execution][array][vss][vector_join]")
{
  std::string const pairs = "SELECT left_id AS l, right_id AS r FROM " + std::string(kCall) +
                            ", eps => 0.0, join_mode => 'threshold')";
  auto const out_csv =
    std::filesystem::temp_directory_path() / ("vc_pairs_" + std::to_string(::getpid()) + ".csv");
  std::string const sink = GENERATE(as<std::string>{}, "insert", "create", "copy", "select");
  INFO(sink);
  std::string const write   = sink == "insert"   ? "INSERT INTO vc_out " + pairs
                              : sink == "create" ? "CREATE OR REPLACE TABLE vc_made AS " + pairs
                              : sink == "copy"
                                ? "COPY (" + pairs + ") TO '" + out_csv.string() + "' (HEADER)"
                                : pairs;
  std::string const written = sink == "insert"   ? "SELECT l, r FROM vc_out;"
                              : sink == "create" ? "SELECT l, r FROM vc_made;"
                                                 : "SELECT l, r FROM '" + out_csv.string() + "';";
  run_ok("SET enable_duckdb_fallback = false;");
  // SQL's PREPARE takes no CREATE; a client's prepare call does.
  auto const prepared = con->Prepare(write);
  REQUIRE_FALSE(prepared->HasError());
  if (sink != "create") { run_ok("PREPARE vc_write AS " + write + ";"); }
  auto const execute = [&](bool by_name) -> duckdb::unique_ptr<duckdb::QueryResult> {
    if (by_name) { return con->Query("EXECUTE vc_write;"); }
    duckdb::vector<duckdb::Value> none;
    return prepared->Execute(none);
  };
  bool const by_name = sink != "create" && GENERATE(false, true);
  INFO("by name: " << by_name);
  auto const run = [&] {
    if (sink == "insert") { run_ok("DELETE FROM vc_out;"); }
    auto const result = execute(by_name);
    if (result->HasError()) { FAIL_CHECK(result->GetError()); }
    return sink == "select" ? collect_rows(*result, true) : duckdb_rows(written);
  };
  auto const exact = [&] {
    return duckdb_rows(
      "SELECT l.id, r.id FROM vc_left l, vc_right r WHERE "
      "array_distance(l.vec, r.vec) <= 0;");
  };
  bool const run_before = GENERATE(false, true);
  INFO(run_before);
  if (run_before) { CHECK(run() == exact()); }

  run_ok("DELETE FROM vc_right WHERE id < 10;");
  REQUIRE(exact().size() == 180);
  auto const refused = execute(by_name);
  REQUIRE(refused->HasError());
  CHECK(refused->GetError().find("no longer holds the table's rows") != std::string::npos);

  run_ok("SET enable_duckdb_fallback = true;");
  // The rows left, in a table and a pin of their own.
  con->Query("SELECT * FROM unpin_table('vc_right');");
  run_ok("CREATE OR REPLACE TABLE vc_right AS SELECT * FROM vc_right;");
  run_ok("CHECKPOINT;");
  con->Query("SELECT * FROM unpin_table('vc_left');");
  pin("vc_left");
  pin("vc_right");
  run_ok("SET enable_duckdb_fallback = false;");
  CHECK(run() == exact());
  std::filesystem::remove(out_csv);
}

TEST_CASE_METHOD(VectorJoinCallFixture,
                 "a join over an empty corpus is empty for any k",
                 "[integration][gpu_execution][array][vss][vector_join]")
{
  run_ok("CREATE TABLE vc_none AS SELECT * FROM vc_right LIMIT 0;");
  run_ok("CHECKPOINT;");
  // A scan refuses a pin made before the checkpoint.
  for (std::string const table : {"vc_left", "vc_right", "vc_none"}) {
    pin(table);
  }
  // 100 probe rows of this many neighbours each pass a column's row limit.
  std::string const many = "k => 100000000";
  for (std::string const source : {"'pin'", "'scan'"}) {
    // Without probe blocks a scanned corpus is searched batch by batch, as a pinned one is.
    for (std::string const block_rows : {"", "0"}) {
      INFO(source << ", block rows " << block_rows);
      sirius::test::vector_join::scoped_env env;
      if (!block_rows.empty()) { env.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", block_rows); }
      std::string const from = "SELECT left_id, right_id FROM sirius_knn_join('vc_left','vec',";
      CHECK(ok_rows(*con, from + "'vc_none','vec', build_source => " + source + ", " + many + ");")
              .empty());
      CHECK(ok_rows(*con, from + "'vc_right','vec', build_source => " + source + ", " + many + ");")
              .size() == 20000);
    }
  }
  con->Query("SELECT * FROM unpin_table('vc_none');");
}

TEST_CASE_METHOD(VectorJoinCallFixture,
                 "a filter on the corpus columns of a threshold join compares as DuckDB does",
                 "[integration][gpu_execution][array][vss][vector_join]")
{
  // The pin stores i, l and u in one byte each.
  run_ok(
    "CREATE TABLE vc_typed AS SELECT id, "
    "CASE WHEN id % 7 = 0 THEN NULL ELSE (id % 10)::INTEGER END AS i, "
    "CASE WHEN id % 7 = 1 THEN NULL ELSE (id % 10 - 5)::BIGINT END AS l, "
    "(id % 10)::UINTEGER AS u, "
    "CASE WHEN id % 7 = 2 THEN NULL WHEN id % 5 = 0 THEN 'nan'::FLOAT WHEN id % 5 = 1 THEN "
    "'inf'::FLOAT ELSE (id % 5)::FLOAT END AS f, "
    "CASE WHEN id % 7 = 3 THEN NULL WHEN id % 5 = 0 THEN 'nan'::DOUBLE ELSE (id % 5)::DOUBLE END "
    "AS d, vec FROM vc_right;");
  run_ok("CHECKPOINT;");
  pin("vc_typed");
  std::vector<std::pair<std::string, std::vector<std::string>>> const constants{
    {"i", {"500", "-500", "127", "128", "-129", "4"}},
    {"l", {"3000000000", "-3000000000", "-2"}},
    {"u", {"4000000000", "300", "4"}},
    {"f", {"'nan'::FLOAT", "'inf'::FLOAT", "'-inf'::FLOAT", "3"}},
    {"d", {"'nan'::DOUBLE", "3"}}};
  for (auto const& [column, values] : constants) {
    for (auto const& value : values) {
      for (std::string const comparison : {"<", "<=", ">", ">=", "=", "<>"}) {
        auto const filter = column + " " + comparison + " " + value;
        INFO(filter);
        CHECK(ok_rows(
                *con,
                "SELECT left_id, right_id FROM sirius_knn_join('vc_left','vec','vc_typed','vec', "
                "eps => 2.6) WHERE right_" +
                  filter + ";") == duckdb_rows("SELECT l.id, r.id FROM vc_left l, vc_typed r WHERE "
                                               "array_distance(l.vec, r.vec) <= 2.6 AND r." +
                                               filter + ";"));
      }
    }
  }
  CHECK(ok_rows(*con,
                "SELECT left_id, right_id FROM sirius_knn_join('vc_left','vec','vc_typed','vec', "
                "eps => 2.6) WHERE right_i < 500 AND right_f > 1 AND right_u <> 300;") ==
        duckdb_rows("SELECT l.id, r.id FROM vc_left l, vc_typed r WHERE array_distance(l.vec, "
                    "r.vec) <= 2.6 AND r.i < 500 AND r.f > 1 AND r.u <> 300;"));
  con->Query("SELECT * FROM unpin_table('vc_typed');");
}

TEST_CASE_METHOD(VectorJoinCallFixture,
                 "a join over a view that samples its rows names the sample",
                 "[integration][gpu_execution][array][vss][vector_join]")
{
  for (std::string const sample : {"TABLESAMPLE 50% (system, 3)",
                                   "TABLESAMPLE 50% (bernoulli, 3)",
                                   "USING SAMPLE reservoir(20 ROWS) REPEATABLE (3)"}) {
    INFO(sample);
    run_ok("CREATE OR REPLACE VIEW vc_some AS SELECT id, vec FROM vc_right " + sample + ";");
    run_ok("CREATE OR REPLACE VIEW vc_nested AS SELECT * FROM vc_some WHERE id >= 0;");
    for (std::string const view : {"vc_some", "vc_nested"}) {
      INFO(view);
      auto const result = con->Query("SELECT count(*) FROM sirius_knn_join('vc_left','vec','" +
                                     view + "','vec', build_source => 'scan', k => 3);");
      REQUIRE(result->HasError());
      CHECK(result->GetError().find("view '" + view + "' reads a sample") != std::string::npos);
    }
  }
  run_ok("DROP VIEW vc_nested;");
  run_ok("DROP VIEW vc_some;");
}
