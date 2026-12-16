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

#include "catch.hpp"
#include "data/convertible_data_batch.hpp"
#include "data/data_repository_manager_registry.hpp"
#include "downgrade/downgrade_executor.hpp"
#include "downgrade/memory_room.hpp"
#include "exec/query_lifecycle_registry.hpp"
#include "memory/sirius_memory_reservation_manager.hpp"

#include <cudf/utilities/default_stream.hpp>

#include <rmm/cuda_stream.hpp>

#include <cucascade/data/data_batch.hpp>
#include <cucascade/data/data_repository.hpp>
#include <cucascade/data/data_repository_manager.hpp>
#include <cucascade/memory/memory_reservation_manager.hpp>
#include <cucascade/memory/reservation_manager_configurator.hpp>
#include <data/data_batch_utils.hpp>
#include <data/sirius_converter_registry.hpp>
#include <utils/utils.hpp>

#include <chrono>
#include <filesystem>
#include <future>
#include <memory>
#include <optional>
#include <vector>

using namespace std::chrono_literals;

namespace {

namespace ccm = cucascade::memory;

constexpr std::size_t kMiB = 1ull << 20;

const sirius::query_id_t kQueryId = sirius::make_query_id(1);

/// One GPU and a 64 MiB HOST space whose downgrade monitor fires only at 99.9 % full, so data
/// below that stays in HOST unless someone asks for room. A disk tier when @p disk.
std::unique_ptr<sirius::memory::sirius_memory_reservation_manager> make_manager(bool disk)
{
  sirius::converter_registry::reset_for_testing();
  ccm::reservation_manager_configurator builder;
  builder.set_number_of_gpus(1)
    .set_gpu_usage_limit(512 * kMiB)
    .set_reservation_fraction_per_gpu(0.9)
    .set_per_numa_region_capacity(64 * kMiB)
    .use_gpu_id_as_host_id()
    .set_reservation_fraction_per_numa_region(1.0)
    .set_downgrade_fractions_per_numa_region(0.999, 0.99);
  if (disk) {
    auto dir = std::filesystem::temp_directory_path() / "sirius_test_memory_room";
    std::filesystem::create_directories(dir);
    builder.set_disk_mounting_point(0, 1ull << 30, dir.string());
  }
  auto manager =
    std::make_unique<sirius::memory::sirius_memory_reservation_manager>(builder.build());
  sirius::converter_registry::initialize();
  return manager;
}

std::shared_ptr<cucascade::data_batch> make_host_batch(
  ccm::memory_space& gpu,
  std::vector<ccm::memory_space const*> const& host,
  sirius::memory::sirius_memory_reservation_manager& manager,
  rmm::cuda_stream& stream)
{
  std::vector<cudf::data_type> types                     = {cudf::data_type{cudf::type_id::INT32}};
  std::vector<std::optional<std::pair<int, int>>> ranges = {std::make_pair(0, 100000)};
  auto table = sirius::create_cudf_table_with_random_data(
    100000, types, ranges, cudf::get_default_stream(), gpu.get_default_allocator());
  auto batch = sirius::make_data_batch(
    std::move(table), gpu, cudf::get_default_stream(), sirius::telemetry::batch_telemetry_info{});
  sirius::convertible_data_batch conv(batch);
  REQUIRE(conv.convert(host, stream, manager, false).has_value());
  return batch;
}

/// A HOST space with a reservation of @p held bytes the test keeps, then idle data batches in a
/// repository its executor sweeps until less than @p free_below is free, with that executor
/// running.
struct host_fixture {
  host_fixture(bool disk, std::size_t held, std::size_t free_below) : manager(make_manager(disk))
  {
    gpu  = manager->get_memory_space(ccm::Tier::GPU, 0);
    host = manager->get_memory_space(ccm::Tier::HOST, 0);
    REQUIRE(gpu != nullptr);
    REQUIRE(host != nullptr);
    if (held > 0) {
      hold = host->make_reservation_or_null(held);
      REQUIRE(hold != nullptr);
    }
    lifecycle.open_query(kQueryId);
    auto& repositories = *registry.create_for_query(kQueryId);
    auto repository    = std::make_unique<cucascade::shared_data_repository>();
    for (int i = 0; i < 256 && host->get_available_memory() >= free_below; ++i) {
      repository->add_data_batch(make_host_batch(*gpu, {host}, *manager, stream));
    }
    REQUIRE(host->get_available_memory() < free_below);
    repositories.add_new_repository(1, "out", std::move(repository));
    sirius::exec::downgrade_executor_config config{
      .thread_pool    = {.num_threads = 1, .thread_name_prefix = "downgrade-host"},
      .monitor_period = std::chrono::milliseconds{1}};
    executors.push_back(std::make_unique<sirius::parallel::downgrade_executor>(
      lifecycle, config, registry, host->get_id(), host, *manager));
    executors.back()->start();
  }

  ~host_fixture()
  {
    for (auto& executor : executors) {
      executor->stop();
    }
  }

  std::unique_ptr<sirius::memory::sirius_memory_reservation_manager> manager;
  ccm::memory_space* gpu{nullptr};
  ccm::memory_space* host{nullptr};
  rmm::cuda_stream stream;
  sirius::exec::query_lifecycle_registry lifecycle;
  sirius::data::data_repository_manager_registry registry;
  std::unique_ptr<ccm::reservation> hold;
  sirius::parallel::memory_room::executors executors;
};

}  // namespace

// A 16 MiB hold and idle batches leave under 20 MiB of the 64 MiB free: a 24 MiB reservation does
// not fit, and at about 70 % full the monitor never fires. Without the request for room the
// reservation waits until the hold is released after the deadline below.
TEST_CASE("a host reservation the monitor leaves waiting gets room from the executor",
          "[memory_room]")
{
  host_fixture f(/*disk=*/true, 16 * kMiB, 20 * kMiB);
  REQUIRE(f.host->get_available_memory() + 16 * kMiB >= 24 * kMiB);
  REQUIRE_FALSE(f.host->should_downgrade_memory());

  sirius::parallel::memory_room const room{&f.executors};
  ccm::any_memory_space_in_tier_with_preference const request(ccm::Tier::HOST, 0);
  auto pending =
    std::async(std::launch::async, [&] { return room.reserve(*f.manager, request, 24 * kMiB); });
  bool const in_time = pending.wait_for(20s) == std::future_status::ready;
  if (!in_time) { f.hold.reset(); }
  auto reservation = pending.get();
  CHECK(in_time);
  REQUIRE(reservation != nullptr);
  CHECK(reservation->size() >= 24 * kMiB);
}
