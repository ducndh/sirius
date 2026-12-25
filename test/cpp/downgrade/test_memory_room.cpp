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
#include "memory/host_reservation.hpp"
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

#include <atomic>
#include <chrono>
#include <filesystem>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

using namespace std::chrono_literals;

namespace {

namespace ccm = cucascade::memory;

constexpr std::size_t kMiB = 1ull << 20;

const sirius::query_id_t kQueryId = sirius::make_query_id(1);

using clock = std::chrono::steady_clock;

/// One GPU and a HOST space of @p host_bytes whose downgrade monitor fires only at 99.9 % full,
/// so data below that stays in HOST unless someone asks for room. A disk tier when @p disk.
std::unique_ptr<sirius::memory::sirius_memory_reservation_manager> make_manager(
  bool disk, std::size_t host_bytes = 64 * kMiB)
{
  sirius::converter_registry::reset_for_testing();
  ccm::reservation_manager_configurator builder;
  builder.set_number_of_gpus(1)
    .set_gpu_usage_limit(512 * kMiB)
    .set_reservation_fraction_per_gpu(0.9)
    .set_per_numa_region_capacity(host_bytes)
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
/// running. Unless @p registered, the executor sees the batches only after register_batches().
struct host_fixture {
  host_fixture(bool disk,
               std::size_t held,
               std::size_t free_below,
               std::size_t host_bytes = 64 * kMiB,
               bool registered        = true)
    : manager(make_manager(disk, host_bytes))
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
    unregistered = std::make_unique<cucascade::shared_data_repository>();
    for (int i = 0; i < 256 && host->get_available_memory() >= free_below; ++i) {
      unregistered->add_data_batch(make_host_batch(*gpu, {host}, *manager, stream));
    }
    REQUIRE(host->get_available_memory() < free_below);
    if (registered) { register_batches(); }
    sirius::exec::downgrade_executor_config config{
      .thread_pool    = {.num_threads = 1, .thread_name_prefix = "downgrade-host"},
      .monitor_period = std::chrono::milliseconds{1}};
    executors.push_back(std::make_unique<sirius::parallel::downgrade_executor>(
      lifecycle, config, registry, host->get_id(), host, *manager));
    executors.back()->start();
  }

  void register_batches()
  {
    registry.create_for_query(kQueryId)->add_new_repository(1, "out", std::move(unregistered));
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
  std::unique_ptr<cucascade::shared_data_repository> unregistered;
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
  auto pending       = std::async(std::launch::async, [&] {
    return sirius::memory::reserve_host_memory(*f.manager, request, 24 * kMiB, {}, room);
  });
  bool const in_time = pending.wait_for(20s) == std::future_status::ready;
  if (!in_time) { f.hold.reset(); }
  auto reservation = pending.get();
  CHECK(in_time);
  REQUIRE(reservation != nullptr);
  CHECK(reservation->size() >= 24 * kMiB);
}

namespace {

ccm::any_memory_space_in_tier_with_preference const host_request(ccm::Tier::HOST, 0);

/// The error a reservation of @p bytes ends with, or "reserved" when it is granted.
std::string outcome_of(sirius::parallel::memory_room const& room,
                       host_fixture& f,
                       std::size_t bytes,
                       std::function<bool()> const& cancelled = {})
{
  try {
    auto reservation = sirius::memory::reserve_host_memory(
      *f.manager,
      host_request,
      bytes,
      [&] {
        if (cancelled && cancelled()) { throw std::runtime_error("the wait was cancelled"); }
      },
      room);
    return reservation != nullptr ? "reserved" : "null";
  } catch (std::runtime_error const& e) {
    return e.what();
  }
}

}  // namespace

// No disk tier, so the idle batches have nowhere to go and nothing frees 24 MiB. The wait does
// not give up by itself: it reports itself once each period, with what it waits for and what
// would give it room, until it is cancelled. The space then still grants a reservation that fits.
TEST_CASE("a host reservation nothing can make room for waits, warns, and ends when cancelled",
          "[memory_room]")
{
  host_fixture f(/*disk=*/false, 16 * kMiB, 20 * kMiB);
  std::mutex warned_mutex;
  std::vector<std::string> warned;
  sirius::parallel::memory_room const room{&f.executors, 200ms, [&](std::string const& text) {
                                             std::lock_guard<std::mutex> const lock(warned_mutex);
                                             warned.push_back(text);
                                           }};
  std::atomic<bool> cancel{false};
  auto pending       = std::async(std::launch::async, [&] {
    return outcome_of(room, f, 24 * kMiB, [&] { return cancel.load(); });
  });
  bool const settled = pending.wait_for(1100ms) == std::future_status::ready;
  std::vector<std::string> seen;
  {
    std::lock_guard<std::mutex> const lock(warned_mutex);
    seen = warned;
  }
  auto const asked = clock::now();
  cancel           = true;
  bool const left  = pending.wait_for(1s) == std::future_status::ready;
  auto const took  = clock::now() - asked;
  if (!left) { f.hold.reset(); }
  auto const outcome = pending.get();
  CHECK_FALSE(settled);
  CHECK(seen.size() >= 3);
  CHECK(seen.size() <= 6);
  REQUIRE_FALSE(seen.empty());
  CHECK_THAT(seen.front(),
             Catch::Matchers::ContainsSubstring("a wait for 24 MiB of HOST memory space 0"));
  CHECK_THAT(seen.front(), Catch::Matchers::ContainsSubstring("no disk tier"));
  CHECK_THAT(seen.front(), Catch::Matchers::ContainsSubstring("memory.host.capacity_bytes"));
  CHECK(left);
  CHECK(took < 100ms);
  CHECK_THAT(outcome, Catch::Matchers::ContainsSubstring("was cancelled"));
  CHECK(outcome_of(room, f, 4 * kMiB) == "reserved");
}

// Memory another holder keeps unchanged is granted once that holder lets it go, however long
// that takes.
TEST_CASE("a host reservation waits for a holder that releases its memory", "[memory_room]")
{
  host_fixture f(/*disk=*/false, 16 * kMiB, 20 * kMiB);
  sirius::parallel::memory_room const room{&f.executors, 100ms, [](std::string const&) {}};
  auto pending = std::async(std::launch::async, [&] { return outcome_of(room, f, 24 * kMiB); });
  bool const settled = pending.wait_for(1500ms) == std::future_status::ready;
  f.hold.reset();
  CHECK_FALSE(settled);
  CHECK(pending.get() == "reserved");
}

// Cancelling ends the wait within a poll, where nothing else would end it.
TEST_CASE("a cancelled host reservation stops waiting at once", "[memory_room]")
{
  host_fixture f(/*disk=*/false, 16 * kMiB, 20 * kMiB);
  sirius::parallel::memory_room const room{&f.executors};
  std::atomic<bool> cancel{false};
  auto pending       = std::async(std::launch::async, [&] {
    return outcome_of(room, f, 24 * kMiB, [&] { return cancel.load(); });
  });
  bool const settled = pending.wait_for(1s) == std::future_status::ready;
  auto const asked   = clock::now();
  cancel             = true;
  bool const left    = pending.wait_for(1s) == std::future_status::ready;
  auto const took    = clock::now() - asked;
  if (!left) { f.hold.reset(); }
  auto const outcome = pending.get();
  CHECK_FALSE(settled);
  CHECK(left);
  CHECK(took < 100ms);
  CHECK_THAT(outcome, Catch::Matchers::ContainsSubstring("was cancelled"));
}

// A task executor binds the thread running a task to whether the task's query still runs. Two
// waits on such threads end together once the query stops, though nobody cancels them.
TEST_CASE("host reservations on threads bound to a stopped query stop waiting", "[memory_room]")
{
  host_fixture f(/*disk=*/false, 16 * kMiB, 20 * kMiB);
  sirius::parallel::memory_room const room{&f.executors};
  std::atomic<bool> query_stopped{false};
  auto const wait_in_task = [&] {
    sirius::parallel::memory_room::stop_scope const bound{[&] { return query_stopped.load(); }};
    return outcome_of(room, f, 24 * kMiB);
  };
  auto first         = std::async(std::launch::async, wait_in_task);
  auto second        = std::async(std::launch::async, wait_in_task);
  bool const settled = first.wait_for(1s) == std::future_status::ready ||
                       second.wait_for(0s) == std::future_status::ready;
  auto const asked = clock::now();
  query_stopped    = true;
  bool const left  = first.wait_for(1s) == std::future_status::ready &&
                    second.wait_for(1s) == std::future_status::ready;
  auto const took = clock::now() - asked;
  if (!left) { f.hold.reset(); }
  auto const first_outcome  = first.get();
  auto const second_outcome = second.get();
  CHECK_FALSE(settled);
  CHECK(left);
  CHECK(took < 100ms);
  CHECK_THAT(first_outcome, Catch::Matchers::ContainsSubstring("was cancelled"));
  CHECK_THAT(second_outcome, Catch::Matchers::ContainsSubstring("was cancelled"));
}

// A request for room that moved nothing is made again: here the first finds no batch to spill, as
// none is in a repository yet. Asked only once, the wait would last until the hold is released
// after the deadline below.
TEST_CASE("a host reservation asks for room again after a request that moved nothing",
          "[memory_room]")
{
  host_fixture f(/*disk=*/true, 16 * kMiB, 20 * kMiB, 64 * kMiB, /*registered=*/false);
  REQUIRE_FALSE(f.host->should_downgrade_memory());
  sirius::parallel::memory_room const room{&f.executors};
  auto pending = std::async(std::launch::async, [&] { return outcome_of(room, f, 24 * kMiB); });
  bool const settled = pending.wait_for(300ms) == std::future_status::ready;
  f.register_batches();
  bool const in_time = pending.wait_for(5s) == std::future_status::ready;
  if (!in_time) { f.hold.reset(); }
  CHECK_FALSE(settled);
  CHECK(in_time);
  CHECK(pending.get() == "reserved");
}

// A thread a task starts binds itself to what the task's thread is bound to, and its wait ends
// with the query's. A thread bound to nothing has nothing to hand on.
TEST_CASE("a thread bound to the stop its starter is bound to stops waiting with it",
          "[memory_room]")
{
  using stop_scope = sirius::parallel::memory_room::stop_scope;
  CHECK_FALSE(static_cast<bool>(stop_scope::bound()));
  host_fixture f(/*disk=*/false, 16 * kMiB, 20 * kMiB);
  sirius::parallel::memory_room const room{&f.executors};
  std::atomic<bool> query_stopped{false};
  std::future<std::string> started;
  {
    stop_scope const in_task{[&] { return query_stopped.load(); }};
    started = std::async(std::launch::async, [&, stopped = stop_scope::bound()] {
      stop_scope const bound{stopped};
      return outcome_of(room, f, 24 * kMiB);
    });
  }
  CHECK_FALSE(static_cast<bool>(stop_scope::bound()));
  bool const settled = started.wait_for(500ms) == std::future_status::ready;
  query_stopped      = true;
  bool const left    = started.wait_for(1s) == std::future_status::ready;
  if (!left) { f.hold.reset(); }
  auto const outcome = started.get();
  CHECK_FALSE(settled);
  CHECK(left);
  CHECK_THAT(outcome, Catch::Matchers::ContainsSubstring("was cancelled"));
}

// The executor serves one request at a time, so a request for room can still be queued when its
// wait ends. Served after that, it must neither take the memory nor spill data for a reservation
// nobody waits for any more.
TEST_CASE("a request for room left behind by a cancelled wait does nothing", "[memory_room]")
{
  host_fixture f(/*disk=*/true, 16 * kMiB, 20 * kMiB);
  auto const free_before = f.host->get_available_memory();
  std::promise<void> release_executor;
  auto executor_held = release_executor.get_future().share();
  auto holder        = f.executors.front()->request_downgrade([executor_held] {
    executor_held.wait();
    return true;
  });
  sirius::parallel::memory_room const room{&f.executors};
  std::atomic<bool> cancel{false};
  auto pending       = std::async(std::launch::async, [&] {
    return outcome_of(room, f, 24 * kMiB, [&] { return cancel.load(); });
  });
  bool const settled = pending.wait_for(300ms) == std::future_status::ready;
  cancel             = true;
  bool const left    = pending.wait_for(1s) == std::future_status::ready;
  if (!left) { f.hold.reset(); }
  auto const outcome = pending.get();
  release_executor.set_value();
  holder.get();
  f.executors.front()->request_downgrade([] { return true; }).get();
  CHECK_FALSE(settled);
  CHECK(left);
  CHECK_THAT(outcome, Catch::Matchers::ContainsSubstring("was cancelled"));
  CHECK(f.host->get_available_memory() == free_before);
}

// Reservations are held for moments, and what a request for room moves out has to be read back: a
// holder that lets go soon after the wait began costs the idle batches nothing.
TEST_CASE("a host reservation gives a holder a moment before data is spilled for it",
          "[memory_room]")
{
  host_fixture f(/*disk=*/true, 16 * kMiB, 20 * kMiB);
  auto const free_before = f.host->get_available_memory();
  sirius::parallel::memory_room const room{&f.executors};
  auto pending = std::async(std::launch::async, [&] {
    return sirius::memory::reserve_host_memory(*f.manager, host_request, 24 * kMiB, {}, room);
  });
  std::this_thread::sleep_for(20ms);
  f.hold.reset();
  bool const in_time = pending.wait_for(20s) == std::future_status::ready;
  CHECK(in_time);
  if (!in_time) { f.executors.front()->stop(); }
  auto reservation = pending.get();
  REQUIRE(reservation != nullptr);
  CHECK(reservation->size() >= 24 * kMiB);
  // A request still under way ends before this one is served.
  f.executors.front()->request_downgrade([] { return true; }).get();
  CHECK(f.host->get_available_memory() == free_before + 16 * kMiB - reservation->size());
}

// A query that needs room for many reservations gives the holders that moment once, not before each
// of them, and again only once no room was needed for a while.
TEST_CASE("the host reservations of one shortage wait for holders once", "[memory_room]")
{
  host_fixture f(/*disk=*/true, 16 * kMiB, 4 * kMiB, 256 * kMiB);
  sirius::parallel::memory_room const room{&f.executors};
  auto const reserve = [&](std::size_t bytes) {
    auto pending = std::async(std::launch::async, [&, bytes] {
      return sirius::memory::reserve_host_memory(*f.manager, host_request, bytes, {}, room);
    });
    if (pending.wait_for(20s) != std::future_status::ready) { f.executors.front()->stop(); }
    return pending.get();
  };
  constexpr int kReservations = 30;
  std::vector<std::unique_ptr<ccm::reservation>> kept;
  clock::time_point begun;
  for (int i = 0; i <= kReservations; ++i) {
    // From the second on: the first one's room also takes the setup of the first spill.
    if (i == 1) { begun = clock::now(); }
    kept.push_back(reserve(4 * kMiB));
    REQUIRE(kept.back() != nullptr);
    REQUIRE(kept.back()->size() >= 4 * kMiB);
  }
  // A moment each would be 3 s.
  CHECK(clock::now() - begun < 1500ms);

  std::this_thread::sleep_for(1100ms);
  auto const free_before = f.host->get_available_memory();
  auto pending           = std::async(std::launch::async, [&] {
    return sirius::memory::reserve_host_memory(
      *f.manager, host_request, free_before + 8 * kMiB, {}, room);
  });
  std::this_thread::sleep_for(20ms);
  f.hold.reset();
  REQUIRE(pending.wait_for(20s) == std::future_status::ready);
  auto const last = pending.get();
  REQUIRE(last != nullptr);
  f.executors.front()->request_downgrade([] { return true; }).get();
  CHECK(f.host->get_available_memory() == free_before + 16 * kMiB - last->size());
}

// With no reservation outstanding the allocator would settle for what is free. Data the executor
// can move is moved first, so the reservation comes back whole.
TEST_CASE("a host reservation in an idle space spills before it settles for less", "[memory_room]")
{
  host_fixture f(/*disk=*/true, 0, 20 * kMiB);
  REQUIRE(f.host->get_active_reservation_count() == 0);
  REQUIRE_FALSE(f.host->should_downgrade_memory());
  sirius::parallel::memory_room const room{&f.executors};
  auto pending       = std::async(std::launch::async, [&] {
    return sirius::memory::reserve_host_memory(*f.manager, host_request, 24 * kMiB, {}, room);
  });
  bool const in_time = pending.wait_for(20s) == std::future_status::ready;
  CHECK(in_time);
  if (!in_time) { f.executors.front()->stop(); }
  auto reservation = pending.get();
  REQUIRE(reservation != nullptr);
  CHECK(reservation->size() >= 24 * kMiB);
}

// Nothing holds a reservation and nothing can be moved, so no release would ever end the wait: it
// takes what is free, as a wait without an executor does.
TEST_CASE("a host reservation in an idle space with nothing to spill takes what is free",
          "[memory_room]")
{
  host_fixture f(/*disk=*/false, 0, 20 * kMiB);
  REQUIRE(f.host->get_active_reservation_count() == 0);
  sirius::parallel::memory_room const room{&f.executors};
  std::atomic<bool> give_up{false};
  auto pending       = std::async(std::launch::async, [&] {
    return sirius::memory::reserve_host_memory(
      *f.manager,
      host_request,
      24 * kMiB,
      [&] {
        if (give_up.load()) { throw std::runtime_error("the wait did not end by itself"); }
      },
      room);
  });
  bool const in_time = pending.wait_for(20s) == std::future_status::ready;
  give_up            = true;
  CHECK(in_time);
  auto reservation = pending.get();
  REQUIRE(reservation != nullptr);
  CHECK(reservation->size() < 24 * kMiB);
}
