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

// Scans whose host staging does not fit. One waits for memory nobody will release: the file
// cache keeps 90 % of a 1 GiB host pool for the whole session, there is no disk tier, and a row
// group of the 128 DOUBLE columns stages up to 126 MiB. It must wait, end when the statement is
// interrupted, and leave the connection usable. In the other, one scan task fails while two more
// wait, or are about to wait, for memory the test holds: the statement must end with the failure,
// not wait for them.

#include <catch.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <utils/sirius_test_env.hpp>
#include <utils/transparent_execution_test_utils.hpp>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <string>

namespace fs = std::filesystem;
using namespace std::chrono_literals;

namespace {

/// A single-GPU config with @p gpu_bytes of GPU memory, a HOST pool of @p host_bytes and no disk
/// tier.
void write_config(fs::path const& yaml_path,
                  std::size_t gpu_bytes,
                  std::size_t host_bytes,
                  char const* cache_fraction,
                  std::size_t scan_task_batch_size)
{
  std::ofstream f(yaml_path);
  f << "sirius:\n"
       "  topology:\n"
       "    num_gpus: 1\n"
       "  memory:\n"
       "    gpu:\n"
       "      usage_limit_bytes: "
    << gpu_bytes
    << "\n"
       "      reservation_limit_fraction: 1.0\n"
       "    host:\n"
       "      capacity_bytes: "
    << host_bytes
    << "\n"
       "      reservation_limit_fraction: 1.0\n"
       "      initial_number_pools: 4\n"
       "      pool_size: 256\n"
       "      block_size: 1048576\n"
       "  executor:\n"
       "    scan_manager:\n"
       "      cache:\n"
       "        min_prefetching_budget_fraction: "
    << cache_fraction
    << "\n"
       "      uring_n_reactors: 1\n"
       "    pipeline:\n"
       "      num_threads: 4\n"
       "    task_creator:\n"
       "      num_threads: 2\n"
       "    downgrade:\n"
       "      num_threads: 1\n"
       "      monitor_period: 10ms\n"
       "  operator_params:\n"
       "    scan_task_batch_size: "
    << scan_task_batch_size << "\n";
}

void pause_shared_envs()
{
  if (sirius::test::g_shared_env && sirius::test::g_shared_env->is_active()) {
    sirius::test::g_shared_env->pause();
  }
  if (sirius::test::g_integration_env && sirius::test::g_integration_env->is_active()) {
    sirius::test::g_integration_env->pause();
  }
  if (sirius::test::g_integration_env_2gpu && sirius::test::g_integration_env_2gpu->is_active()) {
    sirius::test::g_integration_env_2gpu->pause();
  }
}

/// `CREATE TABLE @p name` of an id and @p columns DOUBLE columns over @p rows rows. Rows from
/// @p random_from on hold doubles with full 53-bit mantissas, which compress to near their raw
/// size; the rows before them hold small integers, which compress to a few bits.
std::string wide_table_sql(std::string const& name, int columns, int rows, int random_from)
{
  std::string sql = "CREATE TABLE " + name + " AS SELECT range AS id";
  for (int c = 0; c < columns; ++c) {
    auto const n = std::to_string(c);
    sql += ", CASE WHEN range >= " + std::to_string(random_from) + " THEN (hash(range * " +
           std::to_string(columns) + " + " + n +
           ") >> 11)::DOUBLE / 9007199254740992.0 ELSE (range % 7)::DOUBLE END AS c" + n;
  }
  return sql + " FROM range(" + std::to_string(rows) + ");";
}

std::string sums_sql(std::string const& name, int columns)
{
  std::string sql = "SELECT ";
  for (int c = 0; c < columns; ++c) {
    sql += (c == 0 ? "sum(c" : ", sum(c") + std::to_string(c) + ")";
  }
  return sql + " FROM " + name + ";";
}

struct host_room_session {
  host_room_session(char const* tag,
                    std::size_t gpu_bytes,
                    std::size_t host_bytes,
                    char const* cache_fraction,
                    std::size_t scan_task_batch_size)
    : scratch{tag}
  {
    pause_shared_envs();
    auto const yaml_path = scratch.path() / "host_room.yaml";
    write_config(yaml_path, gpu_bytes, host_bytes, cache_fraction, scan_task_batch_size);
    db  = sirius::test::open_sirius_db((scratch.path() / "wide.db").c_str(), yaml_path);
    con = std::make_unique<duckdb::Connection>(*db);
  }

  auto ok(std::string const& sql)
  {
    auto r = con->Query(sql);
    REQUIRE(r);
    if (r->HasError()) { UNSCOPED_INFO(sql.substr(0, 200) << ": " << r->GetError()); }
    REQUIRE_FALSE(r->HasError());
    return r;
  }

  sirius::test::scratch_dir scratch;
  std::unique_ptr<duckdb::DuckDB> db;
  std::unique_ptr<duckdb::Connection> con;
};

}  // namespace

TEST_CASE("gpu_execution - host staging that can never fit waits until interrupted",
          "[gpu_execution][memory_room]")
{
  host_room_session s{"host_room_wait", 2000000000, std::size_t{1} << 30, "0.9", 8000000};
  s.ok("SET gpu_execution = false;");
  s.ok(wide_table_sql("wide", 128, 200000, 0));
  s.ok("CHECKPOINT;");
  s.ok("SET gpu_execution = true;");
  s.ok("SET enable_duckdb_fallback = false;");

  auto pending =
    std::async(std::launch::async, [&] { return s.con->Query(sums_sql("wide", 128)); });
  bool const settled = pending.wait_for(5s) == std::future_status::ready;
  auto const asked   = std::chrono::steady_clock::now();
  s.con->Interrupt();
  bool const left = pending.wait_for(30s) == std::future_status::ready;
  auto const took = std::chrono::steady_clock::now() - asked;
  CHECK_FALSE(settled);
  REQUIRE(left);
  CHECK(took < 5s);
  auto const interrupted = pending.get();
  REQUIRE(interrupted);
  CHECK(interrupted->HasError());
  UNSCOPED_INFO("error: " << interrupted->GetError());

  auto const before = sirius::test::get_transparent_execution_stats(*s.con);
  auto const next   = s.ok("SELECT count(*), sum(id) FROM wide;");
  sirius::test::require_execution_path(before,
                                       sirius::test::get_transparent_execution_stats(*s.con),
                                       sirius::test::execution_path::gpu);
  CHECK(next->Collection().GetValue(0, 0).GetValue<std::int64_t>() == 200000);
  CHECK(next->Collection().GetValue(1, 0).ToString() == "19999900000");
}

TEST_CASE("gpu_execution - a failing scan ends its statement while other scan tasks wait",
          "[gpu_execution][memory_room]")
{
  // Row groups of 122,880 rows: the first two compress to a few MiB each and wait for the memory
  // the test holds; the third stages about 115 MiB, more than the whole pool, and fails at once.
  // Each scan task reserves about 1 GB of GPU memory, so the GPU limit lets all three run at once.
  constexpr int kColumns = 128;
  host_room_session s{"host_room_fail", 4000000000, std::size_t{96} << 20, "0.05", 1000000};
  s.ok("SET gpu_execution = false;");
  s.ok(wide_table_sql("mixed", kColumns, 3 * 122880, 2 * 122880));
  s.ok("CHECKPOINT;");
  s.ok("SET gpu_execution = true;");
  s.ok("SET enable_duckdb_fallback = false;");

  auto ctx    = sirius::test::get_registered_sirius_context(*s.con);
  auto& space = *const_cast<cucascade::memory::memory_space*>(
    ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::HOST).front());
  auto hold = space.make_reservation_or_null(space.get_available_memory() - (std::size_t{1} << 20));
  REQUIRE(hold != nullptr);

  auto const start = std::chrono::steady_clock::now();
  auto pending =
    std::async(std::launch::async, [&] { return s.con->Query(sums_sql("mixed", kColumns)); });
  bool const ended = pending.wait_for(30s) == std::future_status::ready;
  auto const took  = std::chrono::steady_clock::now() - start;
  hold.reset();
  auto const failed = pending.get();
  CHECK(ended);
  CHECK(took < 30s);
  REQUIRE(failed);
  REQUIRE(failed->HasError());
  UNSCOPED_INFO("error: " << failed->GetError());
  // The error is the failed task's own, not that of a task that stopped waiting.
  CHECK(failed->GetError().find("was cancelled") == std::string::npos);

  auto const next = s.ok("SELECT count(*), sum(id) FROM mixed;");
  CHECK(next->Collection().GetValue(0, 0).GetValue<std::int64_t>() == 3 * 122880);
  CHECK(next->Collection().GetValue(1, 0).ToString() == "67947540480");
}
