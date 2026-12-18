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

#include "downgrade/memory_room.hpp"

#include "downgrade/downgrade_executor.hpp"
#include "log/logging.hpp"

#include <cucascade/memory/memory_reservation_manager.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <atomic>
#include <future>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace sirius::parallel {

namespace {

thread_local std::function<bool()> const* thread_stop = nullptr;

/// How often a wait looks for a release, a cancel and a stop. A release by the executor it asked
/// ends the wait at once; one by anybody else is seen within this.
constexpr std::chrono::milliseconds kPoll{10};
/// How long a request for room that moved nothing waits before the next.
constexpr std::chrono::seconds kAskAgain{1};

std::string mib(std::size_t bytes) { return std::to_string((bytes + (1 << 20) - 1) >> 20); }

char const* tier_name(cucascade::memory::Tier tier)
{
  switch (tier) {
    case cucascade::memory::Tier::GPU: return "GPU";
    case cucascade::memory::Tier::HOST: return "HOST";
    case cucascade::memory::Tier::DISK: return "DISK";
    default: return "memory";
  }
}

std::string long_wait(cucascade::memory::memory_reservation_manager& manager,
                      cucascade::memory::memory_space const& space,
                      downgrade_executor const* executor,
                      std::size_t bytes,
                      std::chrono::steady_clock::duration waited)
{
  auto const tier = tier_name(space.get_tier());
  std::string text =
    "a wait for " + mib(bytes) + " MiB of " + tier + " memory space " +
    std::to_string(space.get_device_id()) + " has gone on for " +
    std::to_string(std::chrono::duration_cast<std::chrono::seconds>(waited).count()) +
    " s: " + mib(space.get_available_memory()) + " MiB of its " + mib(space.get_max_memory()) +
    " MiB limit is free and " + std::to_string(space.get_active_reservation_count()) +
    " reservation(s) hold " + mib(space.get_total_reserved_memory()) + " MiB; ";
  std::size_t disk_free = 0;
  std::size_t disk_size = 0;
  auto const disks      = manager.get_memory_spaces_for_tier(cucascade::memory::Tier::DISK);
  for (auto const* disk : disks) {
    disk_free += disk->get_available_memory();
    disk_size += disk->get_max_memory();
  }
  if (disks.empty()) {
    text += "no disk tier";
  } else {
    text += "the disk tier has " + mib(disk_free) + " MiB of " + mib(disk_size) + " MiB free";
    if (disk_free < bytes) { text += " (full)"; }
  }
  if (executor != nullptr && executor->spill_paused()) {
    text += ", and spilling is paused after failed writes";
  }
  text += ". It waits until the memory is released or the statement is cancelled.";
  if (space.get_tier() == cucascade::memory::Tier::HOST) {
    text +=
      " For more room raise memory.host.capacity_bytes or its reservation limit, lower "
      "executor.scan_manager.cache.min_prefetching_budget_fraction, or add a disk tier "
      "(memory.disk).";
  }
  return text;
}

}  // namespace

memory_room::stop_scope::stop_scope(std::function<bool()> stopped) noexcept
  : _stopped(std::move(stopped)),
    _previous(std::exchange(thread_stop, _stopped ? &_stopped : nullptr))
{
}

memory_room::stop_scope::~stop_scope() { thread_stop = _previous; }

std::function<bool()> memory_room::stop_scope::bound()
{
  return thread_stop != nullptr ? *thread_stop : std::function<bool()>{};
}

memory_room::memory_room(executors const* all,
                         std::chrono::milliseconds warn_every,
                         warning_sink warn) noexcept
  : _executors(all), _warn_every(warn_every), _warn(std::move(warn))
{
}

downgrade_executor* memory_room::executor_for(cucascade::memory::memory_space_id space) const
{
  if (_executors == nullptr) { return nullptr; }
  for (auto const& executor : *_executors) {
    if (executor->get_space_id() == space) { return executor.get(); }
  }
  return nullptr;
}

bool memory_room::make_room(cucascade::memory::memory_space& space,
                            std::function<bool()> const& done) const
{
  if (done()) { return true; }
  auto* executor = executor_for(space.get_id());
  if (executor == nullptr) { return false; }
  std::atomic<bool> met{false};
  executor
    ->request_downgrade([&]() {
      if (!met.load()) { met.store(done()); }
      return met.load();
    })
    .get();
  return met.load();
}

std::unique_ptr<cucascade::memory::reservation> memory_room::try_reserve(
  cucascade::memory::memory_space& space, std::size_t bytes) const
{
  std::unique_ptr<cucascade::memory::reservation> got;
  std::mutex m;
  make_room(space, [&]() {
    std::lock_guard<std::mutex> const lock(m);
    if (!got) {
      auto r = space.make_reservation_or_null(bytes);
      if (r && r->size() >= bytes) { got = std::move(r); }
    }
    return got != nullptr;
  });
  return got;
}

std::unique_ptr<cucascade::memory::reservation> memory_room::reserve(
  cucascade::memory::memory_reservation_manager& manager,
  cucascade::memory::reservation_request_strategy const& request,
  std::size_t bytes,
  std::function<bool()> const& cancelled) const
{
  using clock            = std::chrono::steady_clock;
  auto const candidates  = request.get_candidates(manager);
  auto const reserve_any = [&]() -> std::unique_ptr<cucascade::memory::reservation> {
    for (auto* space : candidates) {
      if (space == nullptr) { continue; }
      if (auto res = space->make_reservation_or_null(bytes)) { return res; }
    }
    return nullptr;
  };
  if (auto res = reserve_any()) { return res; }
  cucascade::memory::memory_space* target = nullptr;
  for (auto* space : candidates) {
    if (space == nullptr) { continue; }
    if (target == nullptr) { target = space; }
    if (space->get_max_memory() >= bytes) {
      target = space;
      break;
    }
  }
  if (target == nullptr) { return manager.request_reservation(request, bytes); }
  auto& space            = *target;
  auto* const executor   = executor_for(space.get_id());
  auto const* const stop = thread_stop;

  // The request may be served after this call returned, so what it shares lives on its own, and
  // once the call has left the request reserves nothing and ends at its next check.
  struct asked {
    std::mutex mutex;
    bool left = false;
    std::unique_ptr<cucascade::memory::reservation> got;
  };
  std::shared_ptr<asked> ask;
  struct leave_on_exit {
    std::shared_ptr<asked> const& ask;
    ~leave_on_exit()
    {
      if (!ask) { return; }
      std::lock_guard<std::mutex> const lock(ask->mutex);
      ask->left = true;
      ask->got.reset();
    }
  } const leave{ask};
  std::future<std::size_t> answer;

  auto const start  = clock::now();
  auto next_ask     = start;
  auto next_warning = start + _warn_every;
  for (;;) {
    if (auto res = reserve_any()) { return res; }
    if ((cancelled && cancelled()) || (stop != nullptr && (*stop)())) {
      throw std::runtime_error("a wait for " + mib(bytes) + " MiB of " +
                               tier_name(space.get_tier()) + " memory was cancelled");
    }
    auto const now = clock::now();
    if (now >= next_warning) {
      auto const text = long_wait(manager, space, executor, bytes, now - start);
      if (_warn) {
        _warn(text);
      } else {
        SIRIUS_LOG_WARN("{}", text);
      }
      next_warning = now + _warn_every;
    }
    if (executor != nullptr && !answer.valid() && now >= next_ask) {
      ask    = std::make_shared<asked>();
      answer = executor->request_downgrade([ask, target = &space, bytes]() {
        std::lock_guard<std::mutex> const lock(ask->mutex);
        if (!ask->left && !ask->got) {
          auto r = target->make_reservation_or_null(bytes);
          if (r && r->size() >= bytes) { ask->got = std::move(r); }
        }
        return ask->left || ask->got != nullptr;
      });
    }
    if (!answer.valid()) {
      std::this_thread::sleep_for(kPoll);
      continue;
    }
    if (answer.wait_for(kPoll) != std::future_status::ready) { continue; }
    auto const moved = answer.get();
    {
      std::lock_guard<std::mutex> const lock(ask->mutex);
      if (ask->got) { return std::move(ask->got); }
    }
    next_ask = moved > 0 ? clock::now() : clock::now() + kAskAgain;
  }
}

}  // namespace sirius::parallel
