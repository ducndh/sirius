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

#pragma once

#include <cstddef>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace sirius::vss {

/// CPUs this process may run on: its affinity mask, and the CPU quota of its cgroup (v2 cpu.max,
/// v1 cpu.cfs_quota_us) at every level up to the root, rounded up; at least 1.
std::size_t usable_cpus();

/// Runs @p body(lane) for each lane in [0, @p lanes): lane 0 on the calling thread, the others on
/// threads of their own, or on the calling thread if a thread cannot be started. Once every lane
/// has ended, rethrows on the calling thread the first exception a lane threw.
template <typename Body>
void run_lanes(std::size_t lanes, Body const& body)
{
  std::exception_ptr error;
  std::mutex error_mutex;
  auto const guarded = [&](std::size_t lane) {
    try {
      body(lane);
    } catch (...) {
      std::lock_guard<std::mutex> const lock(error_mutex);
      if (!error) { error = std::current_exception(); }
    }
  };
  std::vector<std::thread> pool;
  std::size_t started = 1;
  try {
    pool.reserve(lanes > 1 ? lanes - 1 : 0);
    for (; started < lanes; ++started) {
      pool.emplace_back(guarded, started);
    }
  } catch (...) {
  }
  if (lanes > 0) { guarded(0); }
  for (auto lane = started; lane < lanes; ++lane) {
    guarded(lane);
  }
  for (auto& thread : pool) {
    thread.join();
  }
  if (error) { std::rethrow_exception(error); }
}

}  // namespace sirius::vss
