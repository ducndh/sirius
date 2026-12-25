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

#include <algorithm>
#include <cstdint>

namespace sirius::vss {

/// Blocks for a kernel whose every thread (or warp) takes one of @p n items and stops: as many as
/// hold them at @p per_block a block, at least one.
inline int blocks_for(int64_t n, int64_t per_block = 256)
{
  return static_cast<int>(std::max<int64_t>((n + per_block - 1) / per_block, 1));
}

/// Blocks for a kernel whose threads (or warps) stride by the grid until @p n items are done.
/// Capped: past the cap a block that goes on to another item is cheaper than one more block.
inline int grid_for(int64_t n, int64_t per_block = 256)
{
  return std::min(blocks_for(n, per_block), 65535);
}

/// grid_for() for a warp an item, in blocks of 256 threads.
inline int grid_for_warps(int64_t n) { return grid_for(n, 256 / 32); }

}  // namespace sirius::vss
