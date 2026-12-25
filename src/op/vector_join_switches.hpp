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

// Environment switches and test hooks of the vector join that more than one of its files reads,
// and the flags a task's thread leaves for the operator's execute() when its block runs short of
// memory. The switches hold no state; the flags are per thread.

#include <cstdint>

namespace sirius::op {

extern thread_local bool tl_block_whole_device;
extern thread_local bool tl_block_cut_in_task;
extern thread_local bool tl_probe_split_read_failed;

std::size_t scanned_block_tasks();

/// Host memory the page cache could hold now: /proc/meminfo's MemAvailable, which counts
/// reclaimable cache as free, and within a cgroup v2 limit, the limit less what the cgroup holds
/// other than its file cache (memory.current counts the cache, memory.stat's active_file and
/// inactive_file are it; tmpfs pages are not among them). The largest value when neither can be
/// read; SIRIUS_VSS_TEST_HOST_FREE_BYTES in its place for tests.
std::size_t host_memory_available();

std::int64_t pair_call_rows(std::int64_t dim);

bool gemm_search_enabled();

bool scan_bounded_enabled();

void inject_test_oom(char const* var, char const* where);

bool settle_off_walk_enabled();

}  // namespace sirius::op
