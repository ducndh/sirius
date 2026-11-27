/*
 * Copyright 2025, Sirius Contributors.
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

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>

/// SIRIUS_VSS_BUILD_ACCOUNT=1: cumulative counters of where a disk-tier build spends its time that
/// the task trace cannot show (inside a scan task: host staging admission, the reads, the H2D;
/// inside a task's input preparation: restores by source tier; cuCascade's disk I/O paths: time
/// waiting for the backend's device lock vs holding it). One "[build-account]" INFO line carries
/// every counter, printed when a pipeline's first task asks for or gets its reservation and then at
/// most every 10 s while tasks keep asking; per-phase figures are differences of two lines.
namespace sirius::vss::build_account {

using clock = std::chrono::steady_clock;

struct counter {
  std::atomic<std::uint64_t> calls{0};
  std::atomic<std::uint64_t> bytes{0};
  std::atomic<std::uint64_t> ns{0};

  void add(std::uint64_t n_bytes, clock::time_point start, clock::time_point end)
  {
    calls.fetch_add(1, std::memory_order_relaxed);
    bytes.fetch_add(n_bytes, std::memory_order_relaxed);
    ns.fetch_add(static_cast<std::uint64_t>(
                   std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count()),
                 std::memory_order_relaxed);
  }
};

struct counters {
  counter scan_host_reserve;  ///< a split's pinned host staging reservation (blocks while the pool
                              ///< is full)
  counter scan_read;          ///< a split's coalesced file reads, issued to awaited
  counter scan_h2d;           ///< a split's staged H2D copies and the stream sync after them
  counter scan_decode;   ///< the whole split decode on the task thread, the three above included
  counter restore_lock;  ///< exclusive batch lock before a HOST/DISK -> GPU input conversion
  counter restore_from_disk;  ///< conversion of a disk-resident input to the GPU
  counter restore_from_host;  ///< conversion of a host-resident input to the GPU
};

/// Whether SIRIUS_VSS_BUILD_ACCOUNT=1 (read once). The first call that finds it on also turns on
/// cuCascade's disk I/O counters.
bool enabled();

counters& get();

/// clock::now() when the account is on, else a default time point (no clock read).
inline clock::time_point now_if_enabled() { return enabled() ? clock::now() : clock::time_point{}; }

/// Prints the counter line when @p pipeline_id was not yet seen for @p event or 10 s have passed
/// since the last line. Called by the GPU pipeline executor around each task's reservation.
void tick(std::size_t pipeline_id, char const* event);

}  // namespace sirius::vss::build_account
