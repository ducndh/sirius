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

#include "op/vector_join_block_planner.hpp"

#include "vss/bound_gemm.hpp"
#include "vss/cluster_lists.hpp"

#include <algorithm>

namespace sirius::op {

std::size_t flush_scratch(
  std::int64_t pending, std::int64_t n_left, std::int64_t k, bool half_intervals, bool pin_rescore)
{
  if (pending <= 0) { return 0; }
  auto const n    = static_cast<std::size_t>(pending);
  auto const rows = static_cast<std::size_t>(n_left) + 1;
  auto const gap =
    std::max(vss::gap_rescore_bound_scratch(pending, n_left, k),
             rows * 2 * sizeof(std::int32_t) + vss::keep_within_row_limit_scratch(pending));
  auto const rescore = pin_rescore ? vss::exact_distances_pin_scratch(pending) : std::size_t{0};
  auto const merge   = vss::merge_bound_candidates_scratch(n_left, k, pending);
  auto const log = half_intervals ? 41 * std::min(n, kHalfLogPart) : 0;
  auto const kept_aside = half_intervals ? n * sizeof(float) : 0;
  // The gap trim's limits, kept for the block from its first flush on, and the selections' own
  // temporaries, a few KB each, rounded up.
  auto const gap_limit = rows * sizeof(float);
  return std::max({gap, rescore, kept_aside + std::max(merge, log)}) + gap_limit +
         (std::size_t{1} << 20);
}

bool topk_settle_beside_planned(std::int64_t blocks_beside,
                                std::int64_t blocks_alone,
                                double table_bytes,
                                double host_free_bytes)
{
  if (blocks_beside < 2) { return false; }
  if (blocks_beside <= blocks_alone) { return true; }
  return table_bytes > host_free_bytes && blocks_beside <= 2 * blocks_alone;
}

std::size_t whole_device_slack(std::size_t max)
{ return std::max<std::size_t>(std::size_t{64} << 20, max / 100); }

}  // namespace sirius::op
