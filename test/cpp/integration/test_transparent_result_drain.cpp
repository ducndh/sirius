// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "utils/loadable_extension.hpp"
#include "utils/parquet_fixture_utils.hpp"
#include "utils/result_drain_test_utils.hpp"
#include "utils/sirius_test_env.hpp"
#include "utils/transparent_execution_test_utils.hpp"

#include <catch.hpp>
#include <duckdb/common/arrow/arrow_format.hpp>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#include <utils/child_process_environment.hpp>

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

TEST_CASE("Transparent result scans preserve ownership in the integration fixture",
          "[integration][transparent][result_drain]")
{
  auto const mode   = std::string(GENERATE("drain", "close", "abandon", "interrupt", "retain"));
  bool const replay = GENERATE(false, true);
  REQUIRE(sirius::test::g_integration_env);
  REQUIRE(sirius::test::g_integration_env->is_active());
  auto connection = sirius::test::g_integration_env->make_connection();
  sirius::test::check_result_drain_ownership(connection, mode, replay);
}

TEST_CASE("A SELECT on the GPU fills Arrow batches past one vector",
          "[integration][transparent][result_drain]")
{
  REQUIRE(sirius::test::g_integration_env);
  REQUIRE(sirius::test::g_integration_env->is_active());
  auto con = sirius::test::g_integration_env->make_connection();
  sirius::test::scoped_sirius_setting gpu(con, "gpu_execution", true);
  sirius::test::scoped_sirius_setting fallback(con, "enable_duckdb_fallback", false);
  sirius::test::scoped_sirius_setting threads(con, "threads", std::uint64_t{4});
  sirius::test::scratch_dir files("arrow_batches");
  auto const run = [&](std::string const& sql) {
    auto const done = con.Query(sql);
    INFO(sql << ": " << (done->HasError() ? done->GetError() : "success"));
    REQUIRE_FALSE(done->HasError());
  };
  run("ATTACH " + files.file_literal("rows.db") + " AS arrow_batches;");
  run("CREATE TABLE arrow_batches.rows AS SELECT i::BIGINT AS id FROM range(20000) t(i);");
  run("CHECKPOINT arrow_batches;");

  constexpr duckdb::idx_t kBatchRows = 8192;
  auto const before                  = sirius::test::get_transparent_execution_stats(con);
  auto result                        = con.context->Query(
    "SELECT id + 1 AS id FROM arrow_batches.rows",
    duckdb::QueryParameters(duckdb::make_shared_ptr<duckdb::ArrowFormat>(kBatchRows)));
  INFO((result->HasError() ? result->GetError() : "success"));
  REQUIRE_FALSE(result->HasError());
  std::vector<std::int64_t> lengths;
  for (auto const& array : result->Collection<duckdb::ArrowFormat>()) {
    lengths.push_back(array->arrow_array.length);
  }
  auto const after = sirius::test::get_transparent_execution_stats(con);
  REQUIRE(after.executions == before.executions + 1);
  CHECK(lengths == std::vector<std::int64_t>{8192, 8192, 20000 - 2 * 8192});
  run("DETACH arrow_batches;");
}

TEST_CASE("Transparent result scans preserve public chunk ownership",
          "[result_drain][isolated_context][dynamic_load]")
{
  auto const extension = sirius::test::loadable_extension_path();
  if (extension.empty()) SKIP("Set SIRIUS_EXTENSION_PATH to test the loadable extension.");
  REQUIRE(std::filesystem::is_regular_file(extension));
  auto const config = sirius::test::integration_config_path();
  REQUIRE(std::filesystem::is_regular_file(config));
  auto executable =
    (std::filesystem::read_symlink("/proc/self/exe").parent_path() / "sirius_extension_host")
      .string();
  REQUIRE(std::filesystem::is_regular_file(executable));
  sirius::test::child_process_environment environment{
    {{"SIRIUS_TEST_SHARED_CONFIG_OVERRIDE", config.string()}}};
  std::string filter = "[result_drain]";
  char* arguments[]  = {executable.data(), filter.data(), nullptr};
  pid_t pid{};
  REQUIRE(
    ::posix_spawn(&pid, executable.c_str(), nullptr, nullptr, arguments, environment.data()) == 0);
  int status{};
  pid_t waited{};
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
  while (true) {
    waited = ::waitpid(pid, &status, WNOHANG);
    if (waited == pid || (waited < 0 && errno != EINTR)) break;
    if (std::chrono::steady_clock::now() >= deadline) {
      ::kill(pid, SIGKILL);
      while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
      FAIL("Result-drain child timed out");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  REQUIRE(waited == pid);
  REQUIRE(WIFEXITED(status));
  CHECK(WEXITSTATUS(status) == 0);
}
