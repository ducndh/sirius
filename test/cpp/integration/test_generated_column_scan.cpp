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

// Scans of DuckDB tables with a generated column. DuckDB counts such a column in the table's
// column numbers but stores no data for it, so every column behind it has a smaller storage number.

#include <catch.hpp>
#include <utils/gpu_execution_fixture.hpp>

#include <string>
#include <vector>

using GeneratedColumnFixture = sirius::test::GpuExecutionFixture;
using sirius::test::execution_path;

namespace {

// Several DuckDB row groups, so that a filter on the ascending column b prunes some of them.
constexpr int num_rows = 300000;

/// Creates and checkpoints table t; @p columns places the generated column g.
void create_table(sirius::test::GpuExecutionFixture& fx, const std::string& columns)
{
  fx.run_ok("CREATE TABLE t(" + columns + ");");
  fx.run_ok("INSERT INTO t(id, a, s, b, c) SELECT i, i % 7, 's' || (i % 5), i, -1 FROM range(" +
            std::to_string(num_rows) + ") r(i);");
  fx.run_ok("CHECKPOINT;");
}

void check_queries(sirius::test::GpuExecutionFixture& fx)
{
  for (std::string const query : {
         "SELECT id % 2, sum(b), count(*) FROM t GROUP BY 1",
         "SELECT sum(id), sum(a), sum(b), sum(c) FROM t",
         "SELECT s, count(*) FROM t GROUP BY s",
         "SELECT sum(c) FROM t",
         "SELECT sum(g) FROM t",
         "SELECT count(*) FROM t",
         "SELECT count(*), sum(id) FROM t WHERE b >= 200000",
         "SELECT count(*), sum(b) FROM t WHERE c = -1 AND a = 3",
         "SELECT count(*), sum(id) FROM t WHERE s = 's3'",
         "SELECT count(*), sum(b) FROM t WHERE g = 6",
         "SELECT * FROM t WHERE id BETWEEN 150000 AND 150005",
       }) {
    fx.expect_result_matches_cpu(query, execution_path::gpu);
  }
}

struct column_layout {
  std::string position;
  std::string columns;
};

const std::vector<column_layout> layouts = {
  {"first", "g INTEGER AS (a * 2), id INTEGER, a INTEGER, s VARCHAR, b INTEGER, c INTEGER"},
  {"between", "id INTEGER, a INTEGER, g INTEGER AS (a * 2), s VARCHAR, b INTEGER, c INTEGER"},
  {"last", "id INTEGER, a INTEGER, s VARCHAR, b INTEGER, c INTEGER, g INTEGER AS (a * 2)"},
};

}  // namespace

TEST_CASE_METHOD(GeneratedColumnFixture,
                 "generated column: a scan reads the columns around it",
                 "[integration][gpu_execution][generated_column]")
{
  for (auto const& layout : layouts) {
    DYNAMIC_SECTION("generated column " << layout.position)
    {
      create_table(*this, layout.columns);
      check_queries(*this);
    }
  }
}

TEST_CASE_METHOD(GeneratedColumnFixture,
                 "generated column: a pinned table serves the columns around it",
                 "[integration][gpu_execution][generated_column]")
{
  for (std::string const tier : {"gpu", "host"}) {
    for (auto const& layout : layouts) {
      DYNAMIC_SECTION("generated column " << layout.position << ", tier " << tier)
      {
        create_table(*this, layout.columns);
        run_ok("CALL pin_table(format='duckdb', name='t', tier='" + tier + "');");
        check_queries(*this);

        run_ok(
          "INSERT INTO t(id, a, s, b, c) SELECT i, 3, 'new', i, 5 FROM range(300000, 301000) "
          "r(i);");
        run_ok("DELETE FROM t WHERE id % 10 = 0;");
        check_queries(*this);
        run_ok("CALL unpin_table('t');");
      }
    }
  }
}

TEST_CASE_METHOD(GeneratedColumnFixture,
                 "generated column: pin_table checks and pins the requested columns",
                 "[integration][gpu_execution][generated_column]")
{
  create_table(*this, layouts[1].columns);

  SECTION("a column list")
  {
    run_ok("CALL pin_table(format='duckdb', name='t', tier='gpu', cols=['c', 'b']);");
    expect_result_matches_cpu("SELECT sum(b), min(c) FROM t WHERE b >= 200000",
                              execution_path::gpu);
    run_ok("CALL unpin_table('t');");
  }

  SECTION("the generated column itself")
  {
    auto const result =
      con->Query("CALL pin_table(format='duckdb', name='t', tier='gpu', cols=['b', 'g']);");
    REQUIRE(result->HasError());
    CHECK(result->GetError().find("column 'g' of table 't' is generated") != std::string::npos);
  }

  SECTION("a column with updates since the last checkpoint")
  {
    run_ok("UPDATE t SET b = 7 WHERE id = 5;");
    auto const result =
      con->Query("CALL pin_table(format='duckdb', name='t', tier='gpu', cols=['b']);");
    REQUIRE(result->HasError());
    CHECK(result->GetError().find("in-memory update chains") != std::string::npos);
  }
}
