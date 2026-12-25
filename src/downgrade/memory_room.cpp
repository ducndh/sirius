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
#include "sirius/exception.hpp"

#include <cucascade/memory/memory_reservation_manager.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <atomic>
#include <future>
#include <mutex>
#include <string>
#include <utility>

namespace sirius::parallel {

namespace {

thread_local std::function<bool()> const* thread_stop = nullptr;

/// How long a request for room that moved nothing waits before the next.
constexpr std::chrono::seconds kAskAgain{1};

/// How long a wait leaves the space to those holding reservations in it before it asks for room:
/// most give them back within milliseconds, and what a request moves out is read back later.
constexpr std::chrono::milliseconds kBeforeFirstAsk{100};

/// A wait that begins this soon after another that had to ask is in the same shortage and asks at
/// once: no release sufficed then, and a query's reservations one after another would each wait.
constexpr std::chrono::seconds kSameShortage{1};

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

struct memory_room::wait_request::shared_state {
  std::mutex mutex;
  bool left = false;
  std::unique_ptr<cucascade::memory::reservation> got;
};

memory_room::wait_request::wait_request(memory_room const& room,
                                        cucascade::memory::memory_reservation_manager& manager,
                                        cucascade::memory::memory_space& space,
                                        std::size_t bytes)
  : _room(room),
    _manager(manager),
    _space(space),
    _bytes(bytes),
    _executor(room.executor_for(space.get_id())),
    _nothing_to_move(_executor == nullptr),
    _start(std::chrono::steady_clock::now()),
    _next_ask(_start + kBeforeFirstAsk),
    _next_warning(_start + room._warn_every)
{
}

memory_room::wait_request::~wait_request()
{
  if (!_asked) { return; }
  _executor->room_wait_ended_at(std::chrono::steady_clock::now());
  std::lock_guard<std::mutex> const lock(_asked->mutex);
  _asked->left = true;
  _asked->got.reset();
}

std::unique_ptr<cucascade::memory::reservation> memory_room::wait_request::step()
{
  if (thread_stop != nullptr && (*thread_stop)()) {
    throw sirius::wait_stopped("a wait for " + mib(_bytes) + " MiB of " +
                               tier_name(_space.get_tier()) + " memory was cancelled");
  }
  auto const now = std::chrono::steady_clock::now();
  if (now >= _next_warning) {
    auto const text = long_wait(_manager, _space, _executor, _bytes, now - _start);
    if (_room._warn) {
      _room._warn(text);
    } else {
      SIRIUS_LOG_WARN("{}", text);
    }
    _next_warning = now + _room._warn_every;
  }
  if (_executor == nullptr) { return nullptr; }
  if (!_answer.valid()) {
    bool const ask_at_once = !_asked && (_space.get_active_reservation_count() == 0 ||
                                         now - _executor->room_wait_ended_at() < kSameShortage);
    if (now < _next_ask && !ask_at_once) { return nullptr; }
    _asked = std::make_shared<shared_state>();
    // What is free counts from the capacity and a reservation is held to the limit below it, so
    // the bytes can be free without fitting: then up to all of them have to be moved.
    auto const available = _space.get_available_memory();
    auto const missing   = available < _bytes ? _bytes - available : _bytes;
    _answer              = _executor->request_downgrade(
      [asked = _asked, space = &_space, bytes = _bytes]() {
        std::lock_guard<std::mutex> const lock(asked->mutex);
        if (!asked->left && !asked->got) {
          auto r = space->make_reservation_or_null(bytes);
          if (r && r->size() >= bytes) { asked->got = std::move(r); }
        }
        return asked->left || asked->got != nullptr;
      },
      missing);
  }
  if (_answer.wait_for(std::chrono::seconds{0}) != std::future_status::ready) { return nullptr; }
  auto const moved = _answer.get();
  {
    std::lock_guard<std::mutex> const lock(_asked->mutex);
    if (_asked->got) { return std::move(_asked->got); }
  }
  _nothing_to_move = moved == 0;
  _next_ask        = _nothing_to_move ? std::chrono::steady_clock::now() + kAskAgain : now;
  return nullptr;
}

}  // namespace sirius::parallel
