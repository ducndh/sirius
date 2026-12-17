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
#include <cstdint>

// How large a probe block of the vector join is planned, and what the device holds for one.

namespace sirius::op {

/// Share of the device one probe block over a scanned corpus may plan for.
constexpr double kScannedBlockDeviceShare = 0.8;

/// Candidates a radius join's flush over half-rounded rows decides at a time
/// (half_radius_flush()): its verdicts and the pairs it takes out, 41 bytes a candidate, stay
/// within the flush margin.
constexpr std::int64_t kHalfRadiusFlushPiece = std::int64_t{1} << 20;

/// Merged candidates a top-k flush over half-rounded rows decides and logs at a time
/// (keep_half_contenders()), at the same 41 bytes a candidate.
constexpr std::size_t kHalfLogPart = std::size_t{1} << 22;

/// Probe rows of a block routed, or brought back from the host, at once.
constexpr std::int64_t kRoutedPieceRows = std::int64_t{1} << 17;

/// Probe rows a sweep over host probe rows ranks at once (rank_on_host_rows(), bound_first_met()).
constexpr std::int64_t kFirstMetPieceRows = std::int64_t{1} << 16;

/// Device bytes a top-k flush of @p pending bounded candidates allocates beside the candidate
/// buffer, for a block of @p n_left rows. Its steps run one after another, so this is the largest:
/// the gap trim (the codes grouped by row, then keep_within_row_limit()), a re-score over a host
/// pin's rows, which sorts the pairs first, and the merge. With half intervals the FP32 distances
/// are kept aside through the merge and through the trim of the pairs' log
/// (keep_half_contenders()).
std::size_t flush_scratch(
  std::int64_t pending, std::int64_t n_left, std::int64_t k, bool half_intervals, bool pin_rescore);

/// Whether a k-NN join settles each block beside the next block's walk, given the blocks that
/// plan takes and the blocks settling in place takes: where it takes no more blocks, or where the
/// table's FP32 rows (@p table_bytes) do not fit in @p host_free_bytes, so the settle reads them
/// from the drive, and it takes at most twice the blocks. Never for a single block.
[[nodiscard]] bool topk_settle_beside_planned(std::int64_t blocks_beside,
                                              std::int64_t blocks_alone,
                                              double table_bytes,
                                              double host_free_bytes);

/// What the device accounting may be off by and a reservation still count as all the device.
std::size_t whole_device_slack(std::size_t max);

}  // namespace sirius::op
