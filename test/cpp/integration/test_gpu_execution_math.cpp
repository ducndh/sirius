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
 * @file test_gpu_execution_math.cpp
 * @brief GPU math functions on FLOAT and DOUBLE match DuckDB.
 *
 * Covers NULL, NaN, infinities, signed zeros, subnormals, negative values, values next to an
 * integer and values too large to have a fraction. sqrt, floor and ceil are compared as DuckDB's
 * shortest round-trip strings, so a one-ulp difference fails. exp, ln and pow come from another
 * math library than DuckDB's and are compared within a few ulp.
 */

#include <catch.hpp>
#include <utils/expression_evaluator_strategies.hpp>
#include <utils/gpu_execution_fixture.hpp>

#include <string>

using MathFixture = sirius::test::GpuExecutionFixture;

namespace {

void create_math_table(MathFixture& fx)
{
  fx.run_ok(
    "CREATE TABLE math_t AS SELECT id, d, TRY_CAST(d AS FLOAT) AS f,"
    " TRY_CAST(d AS DECIMAL(18, 4)) AS dec FROM ("
    " SELECT row_number() OVER () AS id, d FROM (VALUES"
    " (0.0::DOUBLE), ('-0.0'::DOUBLE), (0.5), (-0.5), (0.9999999999999999), (1.0), (-1.0),"
    " (1.0000000000000002), (2.0), (-2.5), (2.5), (4503599627370495.5), (4503599627370497.0),"
    " (1e300), (-1e300), (1.7976931348623157e308), (5e-324), (-5e-324), (700.0), (-700.0),"
    " (710.0), (-750.0), ('inf'::DOUBLE), ('-inf'::DOUBLE), ('nan'::DOUBLE), (NULL)) v(d)"
    " UNION ALL SELECT 100 + i, ((i * 7919) % 100003 - 50000) / ((i % 977) + 3.0)"
    " FROM range(5000) t(i));");
  fx.run_ok("CHECKPOINT;");
}

/// The sign of a NaN depends on the math library, and DuckDB prints it.
std::string drop_nan_sign(std::string cell) { return cell == "-nan" ? "nan" : cell; }

}  // namespace

TEST_CASE_METHOD(MathFixture,
                 "gpu_execution sqrt, floor and ceil match DuckDB",
                 "[integration][gpu_execution][projection][math]")
{
  create_math_table(*this);
  auto const strategy = GENERATE(sirius::test::each_expression_evaluator_strategy());
  CAPTURE(strategy);
  sirius::test::scoped_expression_evaluator_strategy strategy_guard{*con, strategy};
  for (std::string const column : {"d", "f"}) {
    for (std::string const function : {"sqrt", "floor", "ceil", "ceiling"}) {
      auto const call = function + "(" + column + ")";
      CAPTURE(call);
      expect_result_matches_cpu("SELECT id, " + call + " AS r FROM math_t",
                                sirius::test::execution_path::gpu);
      expect_result_matches_cpu("SELECT id FROM math_t WHERE id >= 100 AND " + call + " > 3",
                                sirius::test::execution_path::gpu);
    }
  }
  expect_result_matches_cpu(
    "SELECT id, CASE WHEN d >= 0 THEN sqrt(d + 1.0) * 2 ELSE floor(d) END AS r FROM math_t",
    sirius::test::execution_path::gpu);
  expect_result_matches_cpu("SELECT floor(d / 10) AS k, count(*) FROM math_t GROUP BY k",
                            sirius::test::execution_path::gpu);
}

TEST_CASE_METHOD(MathFixture,
                 "gpu_execution exp, ln and pow match DuckDB within a few ulp",
                 "[integration][gpu_execution][projection][math]")
{
  create_math_table(*this);
  auto const strategy = GENERATE(sirius::test::each_expression_evaluator_strategy());
  CAPTURE(strategy);
  sirius::test::scoped_expression_evaluator_strategy strategy_guard{*con, strategy};
  for (std::string const column : {"d", "f"}) {
    for (std::string const call : {"exp(" + column + ")",
                                   "ln(" + column + ")",
                                   "pow(" + column + ", 2)",
                                   "power(" + column + ", 0.5)",
                                   "pow(" + column + ", 0)",
                                   "pow(" + column + ", 3)",
                                   "pow(" + column + ", -1)",
                                   "pow(1, " + column + ")",
                                   "pow(0, " + column + ")",
                                   "pow(2, " + column + ")",
                                   "pow(d, " + column + ")",
                                   column + " ^ 2",
                                   column + " ** 2"}) {
      compare_gpu_vs_cpu_approx(
        "SELECT id, " + call + " AS r FROM math_t", {1}, 1e-15, drop_nan_sign);
    }
  }
}

TEST_CASE_METHOD(MathFixture,
                 "gpu_execution floor and ceil of DECIMAL fall back at plan time",
                 "[integration][gpu_execution][projection][math]")
{
  create_math_table(*this);
  for (std::string const call : {"floor(dec)", "ceil(dec)"}) {
    expect_plan_fallback_matches_cpu("SELECT id, " + call + " AS r FROM math_t");
  }
}

TEST_CASE_METHOD(MathFixture,
                 "gpu_execution math functions raise DuckDB's errors without IEEE semantics",
                 "[integration][gpu_execution][projection][math]")
{
  create_math_table(*this);
  run_ok("SET ieee_floating_point_ops = false;");
  for (std::string const query : {"SELECT sqrt(d) FROM math_t WHERE id > 100",
                                  "SELECT 1 + sqrt(d) * 2 FROM math_t",
                                  "SELECT id FROM math_t WHERE sqrt(d) > 2",
                                  "SELECT id FROM math_t WHERE sqrt(d) > f",
                                  "SELECT sum(sqrt(d)) FROM math_t",
                                  "SELECT id FROM math_t ORDER BY sqrt(d)",
                                  "SELECT ln(d) FROM math_t",
                                  "SELECT ln(d) FROM math_t WHERE d = 0",
                                  "SELECT pow(d, -1) FROM math_t"}) {
    expect_error_matches_cpu(query, sirius::test::execution_path::plan_time_fallback);
  }
  // Without such a call the setting keeps the query on the GPU.
  expect_result_matches_cpu("SELECT id, floor(d) AS r FROM math_t",
                            sirius::test::execution_path::gpu);
  run_ok("RESET ieee_floating_point_ops;");
}
