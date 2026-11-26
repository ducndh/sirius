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

#include <cuda/stream_ref>
#include <cuda_runtime_api.h>

#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>

#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace sirius::vss {

/// A device memory space's own account next to what its pool and the driver say is in use.
struct device_accounting {
  std::size_t max{0};
  /// Reservations plus every allocation past or outside one, as the space charges them.
  std::size_t charged{0};
  std::size_t reserved{0};
  /// Charged outside any reservation: allocations on a stream without one, allocations past a
  /// reservation's end, and allocations that outlived the reservation they were made under.
  std::size_t outside{0};
  /// The reservation on the stream asked about, and what was allocated under it.
  std::size_t stream_reservation{0};
  std::size_t stream_allocated{0};
  /// Bytes the pool behind the space has handed out, and holds from the driver.
  std::size_t pool_used{0};
  std::size_t pool_held{0};
  /// The whole device as the driver sees it (every process, the context, library workspaces).
  std::size_t device_used{0};
};

[[nodiscard]] inline device_accounting read_device_accounting(
  cucascade::memory::memory_space const& space, ::cuda::stream_ref stream)
{
  device_accounting a;
  a.max     = space.get_max_memory();
  auto* gpu = space.get_memory_resource_as<cucascade::memory::reservation_aware_resource_adaptor>();
  if (gpu == nullptr) { return a; }
  a.charged          = gpu->get_total_allocated_bytes();
  a.reserved         = gpu->get_total_reserved_bytes();
  a.outside          = a.charged > a.reserved ? a.charged - a.reserved : 0;
  a.stream_allocated = gpu->get_allocated_bytes(stream);
  if (gpu->is_stream_tracked(stream)) {
    auto const with     = gpu->get_available_memory(stream);
    auto const free_now = gpu->get_available_memory();
    // Memory freed between the two reads makes the second the larger.
    auto const room      = with > free_now ? with - free_now : 0;
    a.stream_reservation = room + a.stream_allocated;
  }
  if (auto pool = gpu->pool_handle(); pool != nullptr) {
    cuuint64_t v = 0;
    if (cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &v) == cudaSuccess) {
      a.pool_used = static_cast<std::size_t>(v);
    }
    if (cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &v) == cudaSuccess) {
      a.pool_held = static_cast<std::size_t>(v);
    }
  }
  std::size_t free_bytes = 0, total_bytes = 0;
  if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
    a.device_used = total_bytes - free_bytes;
  }
  return a;
}

/// SIRIUS_VSS_MEM_AUDIT=1: one "[vecjoin-mem]" line on stderr per call.
[[nodiscard]] inline bool device_accounting_audit_enabled()
{
  static bool const on = [] {
    auto const* v = std::getenv("SIRIUS_VSS_MEM_AUDIT");
    return v != nullptr && v[0] == '1';
  }();
  return on;
}

inline void audit_device_accounting(char const* where,
                                    long long block,
                                    cucascade::memory::memory_space const& space,
                                    ::cuda::stream_ref stream)
{
  if (!device_accounting_audit_enabled()) { return; }
  auto const a   = read_device_accounting(space, stream);
  auto const mib = [](std::size_t b) { return static_cast<double>(b) / 1048576.0; };
  std::fprintf(stderr,
               "[vecjoin-mem] %s block %lld: max %.1f charged %.1f reserved %.1f outside %.1f | "
               "stream reservation %.1f allocated %.1f | pool used %.1f held %.1f | device used "
               "%.1f MiB\n",
               where,
               block,
               mib(a.max),
               mib(a.charged),
               mib(a.reserved),
               mib(a.outside),
               mib(a.stream_reservation),
               mib(a.stream_allocated),
               mib(a.pool_used),
               mib(a.pool_held),
               mib(a.device_used));
}

/// SIRIUS_VSS_MEM_AUDIT=1: what the task on @p stream holds now, and the most it has held, at
/// @p where in probe block @p block.
inline void audit_task_peak(char const* where,
                            long long block,
                            cucascade::memory::memory_space const& space,
                            ::cuda::stream_ref stream)
{
  if (!device_accounting_audit_enabled()) { return; }
  auto* gpu = space.get_memory_resource_as<cucascade::memory::reservation_aware_resource_adaptor>();
  if (gpu == nullptr) { return; }
  std::fprintf(stderr,
               "[vecjoin-mem] %s block %lld: task holds %.1f MiB, peak %.1f MiB\n",
               where,
               block,
               static_cast<double>(gpu->get_allocated_bytes(stream)) / 1048576.0,
               static_cast<double>(gpu->get_peak_allocated_bytes(stream)) / 1048576.0);
}

}  // namespace sirius::vss
