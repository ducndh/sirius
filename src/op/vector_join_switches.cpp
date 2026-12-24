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

// The switches, test hooks and per-thread flags the vector join's files share: each switch reads
// its environment variable, once per process or at every call as written there. They touch no
// state of the join, and the planner, the searches and the settles call them.

#include "op/vector_join_switches.hpp"

#include "cuda/vss/brute_force_search.hpp"
#include "vss/test_hooks.hpp"

#include <rmm/error.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>

namespace sirius::op {

/// Whether the probe block this thread runs was admitted with all the device it could be given
/// (SIRIUS_VSS_TEST_BLOCK_OOM_PARTIAL).
thread_local bool tl_block_whole_device = false;
/// Set when the block this thread runs was cut short of room once it knew its needs, and the
/// out-of-memory it throws is that cut's, not a failure.
thread_local bool tl_block_cut_in_task = false;
/// Set when the block this thread runs ran out of device memory reading a split of a probe read
/// from its table, holding its rows on the host: nothing else of the block was on the device.
thread_local bool tl_probe_split_read_failed = false;

/// Probe blocks at once over a scanned corpus (SIRIUS_VSS_DEVICE_BLOCK_TASKS, default 1).
std::size_t scanned_block_tasks()
{
  auto const* v = std::getenv("SIRIUS_VSS_DEVICE_BLOCK_TASKS");
  return v != nullptr ? static_cast<std::size_t>(std::max(1.0, std::atof(v))) : 1;
}

/// Probe rows one threshold search of a pair task takes: its prepared copy of them stays within
/// what a score tile holds, and its pairs leave between searches. SIRIUS_VSS_PAIR_CALL_ROWS sets
/// it.
std::int64_t pair_call_rows(std::int64_t dim)
{
  if (auto const* v = vss::hooks::pair_call_rows.value(); v != nullptr) {
    return std::max<std::int64_t>(1, std::atoll(v));
  }
  return std::max<std::int64_t>(
    1,
    static_cast<std::int64_t>(vss::gemm_search_tile_bytes() /
                              (static_cast<std::size_t>(dim + 4) * sizeof(float))));
}

/// Whether a clustered top-k join over a scanned corpus (no cluster lists) codes each staged chunk
/// to FLOAT16 and runs the bounded search over it. SIRIUS_VSS_SCAN_BOUNDED=0 keeps the FP32 ranked
/// search for every slice.
bool scan_bounded_enabled()
{
  auto const* v = std::getenv("SIRIUS_VSS_SCAN_BOUNDED");
  return v == nullptr || std::string_view{v} != "0";
}

}  // namespace sirius::op
