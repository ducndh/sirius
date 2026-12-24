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

// Streaming host-tier table pin: a host pin must NOT require the whole table to fit in GPU
// memory. We generate a parquet table whose decoded size (~640 MiB) far exceeds a deliberately
// small GPU budget (256 MiB), with a small scan_task_batch_size so the table spans many
// batches. Pinning it on the host tier must succeed — the pin materializes one batch on GPU,
// copies it to pinned host memory, and frees it before the next, so peak GPU residency stays
// at ~one batch. Before the streaming change, pin_table materialized every batch GPU-resident
// at once and could not fit the budget.
//
// Asserting BOTH (a) the pin succeeds under a budget smaller than the full table and (b) the
// GPU allocation high-water mark stays far below the full-table size makes the test robust
// regardless of whether an over-budget allocation hard-throws or merely balloons memory:
//   - hard cap: pre-streaming code throws while materializing the whole table -> (a) fails.
//   - soft cap: pre-streaming code succeeds but its high-water mark ~= full table -> (b) fails.
// The streaming code satisfies both. Self-contained (no external dataset): the parquet is
// generated with a throwaway DuckDB, mirroring test_table_gpu_cache_warm_mgpu.cpp.

#include "memory/sirius_memory_reservation_manager.hpp"
#include "op/scan/batch_coalescer.hpp"
#include "op/scan/gpu_ingestible.hpp"
#include "pin_table.hpp"
#include "scan/test_utils.hpp"
#include "sirius_context.hpp"

#include <cudf/column/column.hpp>
#include <cudf/filling.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>

#include <rmm/error.hpp>

#include <catch.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>
#include <utils/local_ioctx.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <utils/sirius_test_env.hpp>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

// 40M rows x 2 int64 columns -> ~640 MiB decoded, comfortably above the GPU budget.
constexpr std::int64_t kRows          = 40'000'000;
constexpr std::size_t kFullTableBytes = static_cast<std::size_t>(kRows) * 2 * sizeof(std::int64_t);
constexpr std::size_t kGpuBudgetBytes = 256ull
                                        << 20;   // 256 MiB: < full table, comfortably > 1 batch
constexpr std::size_t kBatchBytes = 8ull << 20;  // 8 MiB scan batches -> ~80 batches

// A throwaway, Sirius-disabled DuckDB writes the parquet so the extension callback does not
// build a SiriusContext on it — the real (tiny-budget) instance is created later from the yaml.
void generate_parquet(fs::path const& path)
{
  sirius::test::scoped_sirius_disable disable_sirius;
  duckdb::DuckDB gen_db(nullptr);
  duckdb::Connection gen(gen_db);
  auto r = gen.Query("COPY (SELECT range AS k, range * 2 AS v FROM range(" + std::to_string(kRows) +
                     ")) TO " + sirius::test::sql_literal(path.string()) + " (FORMAT PARQUET);");
  REQUIRE(r);
  REQUIRE_FALSE(r->HasError());
}

// Mirror integration.yaml, but cap GPU memory well below the table size and shrink the scan
// batch so the pin must stream many small batches through GPU rather than the whole table.
void write_config(fs::path const& yaml_path,
                  std::size_t gpu_bytes   = kGpuBudgetBytes,
                  std::size_t batch_bytes = kBatchBytes)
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
       "      capacity_bytes: 32000000000\n"
       "      initial_number_pools: 10\n"
       "      pool_size: 512\n"
       "      block_size: 1048576\n"
       "  executor:\n"
       "    pipeline:\n"
       "      num_threads: 4\n"
       "    task_creator:\n"
       "      num_threads: 2\n"
       "    downgrade:\n"
       "      num_threads: 1\n"
       "      monitor_period: 10ms\n"
       "  operator_params:\n"
       "    scan_task_batch_size: "
    << batch_bytes
    << "\n"
       "    max_sort_partition_bytes: 0\n"
       "    hash_partition_bytes: 100000000\n"
       "    concat_batch_bytes: 100000000\n"
       "    max_build_hash_table_bytes: 90000000\n";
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

}  // namespace

// NB: no [integration]/[shared_context] tag — those make the Catch2 listener bind a shared
// env, which would fight this test's own tiny-budget local_env. Like the other isolated-context
// integration tests, this TEST_CASE manages (pauses) the shared envs itself.
TEST_CASE("gpu_execution - pin_table host tier streams without fitting the whole table in GPU",
          "[gpu_execution][parquet][pin_table_host_streaming]")
{
  // This TEST_CASE builds its own SiriusContext from a tiny-GPU-budget config, so pause any
  // shared env still holding the extension lock (mirrors test_table_gpu_cache_warm_mgpu.cpp).
  pause_shared_envs();

  sirius::test::scratch_dir scratch{"pin_host_stream"};
  auto const& tmp = scratch.path();

  auto parquet_path = tmp / "wide.parquet";
  generate_parquet(parquet_path);

  auto yaml_path = tmp / "pin_host_stream.yaml";
  write_config(yaml_path);
  REQUIRE(fs::exists(yaml_path));

  {
    // shared_test_env's constructor creates the DuckDB + SiriusContext from SIRIUS_CONFIG_FILE,
    // which it sets to our tiny-budget yaml.
    sirius::test::shared_test_env local_env(yaml_path);
    auto con = local_env.make_connection();

    // Force GPU execution so a failure surfaces instead of silently falling back to CPU.
    auto fb = con.Query("SET enable_duckdb_fallback = false;");
    REQUIRE(fb);
    REQUIRE_FALSE(fb->HasError());

    // The view over the generated parquet is the queryable relation; the pinned cache entry is
    // keyed by the same resolved file path, so a scan of `t` is served from the host cache.
    auto v = con.Query("CREATE VIEW t AS SELECT * FROM read_parquet(" +
                       sirius::test::sql_literal(parquet_path.string()) + ");");
    REQUIRE(v);
    REQUIRE_FALSE(v->HasError());

    // Reach the GPU memory space to read its allocation high-water mark.
    auto sirius_ctx = con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
    REQUIRE(sirius_ctx);
    auto& mem_mgr   = sirius_ctx->get_memory_manager();
    auto gpu_spaces = mem_mgr.get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
    REQUIRE_FALSE(gpu_spaces.empty());
    auto* gpu0 = const_cast<cucascade::memory::memory_space*>(gpu_spaces[0]);
    auto* adaptor =
      gpu0->get_memory_resource_as<cucascade::memory::reservation_aware_resource_adaptor>();
    REQUIRE(adaptor != nullptr);

    // Pin a ~640 MiB table on host under a 256 MiB GPU budget. Streaming one ~8 MiB batch
    // through GPU at a time, this must succeed; materializing the whole table on GPU (the
    // pre-streaming behavior) could not fit the budget.
    auto pin_result =
      con.Query("CALL pin_table(" + sirius::test::sql_literal(parquet_path.string()) +
                ", tier='host', name='t');");
    REQUIRE(pin_result);
    if (pin_result->HasError()) { UNSCOPED_INFO("pin_table error: " << pin_result->GetError()); }
    REQUIRE_FALSE(pin_result->HasError());

    // The GPU high-water mark during the pin must stay far below the full decoded table size —
    // confirming only ~one batch was GPU-resident at a time, not the whole table.
    std::size_t const peak = adaptor->get_peak_total_allocated_bytes();
    UNSCOPED_INFO("GPU peak during host pin = " << peak << " bytes; full table ~= "
                                                << kFullTableBytes << " bytes");
    REQUIRE(peak < kFullTableBytes / 2);

    // The host-pinned data must serve correct results on a scan hit.
    auto count_result = con.Query("SELECT count(*) FROM t;");
    REQUIRE(count_result);
    REQUIRE_FALSE(count_result->HasError());
    REQUIRE(count_result->Collection().GetValue(0, 0).GetValue<std::int64_t>() == kRows);

    // sum(v) = sum(2*i for i in [0, N)) = N*(N-1); stays within int64.
    auto sum_result = con.Query("SELECT sum(v) FROM t;");
    REQUIRE(sum_result);
    REQUIRE_FALSE(sum_result->HasError());
    REQUIRE(sum_result->Collection().GetValue(0, 0).ToString() ==
            std::to_string(kRows * (kRows - 1)));

    auto unpin_result = con.Query("CALL unpin_table('t');");
    REQUIRE(unpin_result);
    REQUIRE_FALSE(unpin_result->HasError());
  }
}

// 200 MB scan batches: one fits on the GPU with what its decode and its copy to the host need, a
// second one beside it does not, or only when the two do not peak together.
TEST_CASE("pin_table host tier pins batches of which only one fits on the GPU",
          "[gpu_execution][pin_table_host_streaming][isolated_context]")
{
  pause_shared_envs();
  sirius::test::scratch_dir scratch{"pin_one_batch"};
  std::string const query = "SELECT count(*), sum(id), sum(a % 1000), sum(d % 1000) FROM p;";
  std::string expected;

  for (std::size_t const gpu_bytes : {700'000'000, 450'000'000}) {
    auto const yaml_path = scratch.path() / (std::to_string(gpu_bytes) + ".yaml");
    write_config(yaml_path, gpu_bytes, 200'000'000);
    // How far the batches overlap depends on timing, so each limit gets several pins, each the
    // first of its context.
    int failed = 0;
    std::string error;
    for (int context = 0; context < 5; ++context) {
      sirius::test::shared_test_env local_env(yaml_path);
      auto con      = local_env.make_connection();
      auto const ok = [&](std::string const& sql) {
        auto r = con.Query(sql);
        INFO(sql << ": " << (r->HasError() ? r->GetError() : std::string()));
        REQUIRE_FALSE(r->HasError());
        return r;
      };
      ok("SET gpu_execution = false;");
      ok("ATTACH " + sirius::test::sql_literal((scratch.path() / "pin.db").string()) + " AS one;");
      ok("USE one;");
      if (expected.empty()) {
        ok(
          "CREATE TABLE p AS SELECT i AS id, hash(i) AS a, hash(i + 1) AS b, hash(i + 2) AS c, "
          "hash(i + 3) AS d FROM range(20000000) t(i);");
        ok("CHECKPOINT;");
        expected = ok(query)->ToString();
      }
      auto const pin =
        con.Query("SELECT * FROM pin_table(name => 'p', tier => 'host', format => 'duckdb');");
      if (pin->HasError()) {
        ++failed;
        error = pin->GetError();
        continue;
      }
      if (context == 0 && gpu_bytes == 700'000'000) {
        ok("SET gpu_execution = true;");
        ok("SET enable_duckdb_fallback = false;");
        CHECK(ok(query)->ToString() == expected);
        ok("SET gpu_execution = false;");
      }
      ok("SELECT * FROM unpin_table('p');");
    }
    INFO("GPU limit " << gpu_bytes << ", last error: " << error);
    CHECK(failed == 0);
  }
}

namespace {

class numbered_split : public sirius::op::scan::scan_info {
 public:
  numbered_split(int number, std::size_t bytes) : number(number), _bytes(bytes) {}
  [[nodiscard]] std::size_t estimated_bytes() const noexcept override { return _bytes; }
  int const number;

 private:
  std::size_t _bytes;
};

/// Emits every split it is given as a batch of its own.
class one_split_batches : public sirius::op::scan::batch_coalescer {
 public:
  std::vector<std::unique_ptr<sirius::op::scan::scan_info>> push(
    std::unique_ptr<sirius::op::scan::scan_info> split) override
  {
    std::vector<std::unique_ptr<sirius::op::scan::scan_info>> out;
    out.push_back(std::move(split));
    return out;
  }
  std::vector<std::unique_ptr<sirius::op::scan::scan_info>> flush() override { return {}; }
};

/// @p n_splits splits, split i holding i + 1 rows and claiming @p split_bytes; records how many
/// decodes run at once, and can let one of them run out of memory.
class numbered_ingestible : public sirius::op::scan::gpu_ingestible {
 public:
  numbered_ingestible(int n_splits, std::size_t split_bytes, int fails_once = -1)
    : _n_splits(n_splits), _split_bytes(split_bytes), _fails_once(fails_once)
  {
  }

  std::unique_ptr<sirius::op::scan::batch_coalescer> create_batch_coalescer() const override
  {
    return std::make_unique<one_split_batches>();
  }
  bool has_processed_all_metadata() const override { return _next == _n_splits; }
  metadata_scan_task_t next_split_provider(sirius::io::ioctx_resolver) override
  {
    return [this, number = _next++](auto&&...) -> std::unique_ptr<sirius::op::scan::scan_info> {
      return std::make_unique<numbered_split>(number, _split_bytes);
    };
  }
  sirius::op::scan::filtered_table materialize_metadata_to_table(
    sirius::op::scan::scan_info const& info,
    cucascade::memory::memory_space const&,
    ::cuda::stream_ref stream,
    bool,
    std::shared_ptr<const sirius::expression_query_caches>,
    sirius::expression_query_policy,
    sirius::op::scan::scan_execution_context) override
  {
    auto const number = dynamic_cast<numbered_split const&>(info).number;
    auto const now    = ++_decoding;
    auto& most        = failed ? most_at_once_after_failure : most_at_once;
    for (int seen = most; seen < now && !most.compare_exchange_weak(seen, now);) {}
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    --_decoding;
    if (number == _fails_once && !failed.exchange(true)) {
      throw rmm::out_of_memory("injected decode failure");
    }
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(
      cudf::sequence(number + 1, cudf::numeric_scalar<std::int32_t>(0, true, stream), stream));
    sirius::op::scan::filtered_table out;
    out.table =
      sirius::op::scan::owning_table_view(std::make_unique<cudf::table>(std::move(columns)));
    return out;
  }
  std::unique_ptr<cudf::table> post_filter_and_project(
    sirius::op::scan::filtered_table&&,
    cucascade::memory::memory_space const&,
    ::cuda::stream_ref,
    bool,
    std::shared_ptr<const sirius::expression_query_caches>,
    std::unique_ptr<cudf::column>*,
    std::span<std::size_t const>,
    sirius::expression_query_policy) override
  {
    return nullptr;
  }
  sirius::op::scan::ingestible_table_info const& table_info() const noexcept override
  {
    return _info;
  }
  std::vector<std::size_t> materialized_column_order() const override { return {0}; }

  std::atomic<int> most_at_once{0};
  std::atomic<int> most_at_once_after_failure{0};
  std::atomic<bool> failed{false};

 private:
  class info : public sirius::op::scan::ingestible_table_info {
   public:
    std::span<std::string const> column_names() const override { return {}; }
    std::span<std::string const> file_paths() const override { return {}; }
    std::string display_name() const override { return "numbered"; }
  };

  int _n_splits;
  std::size_t _split_bytes;
  int _fails_once;
  int _next{0};
  std::atomic<int> _decoding{0};
  info _info;
};

/// Pins @p source and returns the rows of each batch in the order they were stored.
std::vector<std::size_t> pinned_batch_rows(numbered_ingestible& source,
                                           cucascade::memory::memory_space& gpu)
{
  auto const io = sirius::test::make_test_local_ioctx();
  std::vector<cucascade::memory::memory_space*> const spaces{&gpu};
  auto const pinned =
    sirius::materialize_all_batches(source, spaces, *io, {}, {.capture_chunk_stats = false});
  return pinned.base_row_count_per_chunk;
}

}  // namespace

TEST_CASE("a pin reads batches ahead only while they fit beside each other", "[pin_read_ahead]")
{
  auto const memory = initialize_memory_manager(1);
  auto* gpu         = memory->get_memory_space(cucascade::memory::Tier::GPU, 0);
  REQUIRE(gpu != nullptr);
  std::vector<std::size_t> const in_order{1, 2, 3, 4, 5, 6, 7, 8};

  // A batch holds its staging beside its table: about twice its decoded bytes.
  numbered_ingestible small(8, gpu->get_available_memory() / 100);
  CHECK(pinned_batch_rows(small, *gpu) == in_order);
  CHECK(small.most_at_once == 2);

  numbered_ingestible large(8, gpu->get_available_memory() * 3 / 10);
  CHECK(pinned_batch_rows(large, *gpu) == in_order);
  CHECK(large.most_at_once == 1);
}

TEST_CASE("a pin goes on one batch at a time after a decode ran out of memory", "[pin_read_ahead]")
{
  auto const memory = initialize_memory_manager(1);
  auto* gpu         = memory->get_memory_space(cucascade::memory::Tier::GPU, 0);
  REQUIRE(gpu != nullptr);

  numbered_ingestible source(8, 1000, /*fails_once=*/2);
  CHECK(pinned_batch_rows(source, *gpu) == std::vector<std::size_t>{1, 2, 3, 4, 5, 6, 7, 8});
  CHECK(source.failed);
  CHECK(source.most_at_once == 2);
  CHECK(source.most_at_once_after_failure == 1);
}
