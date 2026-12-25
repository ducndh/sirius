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

#include "planner/vector_join_ingest_sizes.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace sirius::planner {

namespace {

constexpr std::uint64_t kMaxIngestScanGroups = 3;
constexpr std::uint64_t kListColumnValues    = std::uint64_t{1} << 31;

}  // namespace

std::uint64_t ingest_row::scanned_bytes() const { return dim * sizeof(float) + 16 + output_bytes; }

std::uint64_t ingest_row::routing_bytes() const { return routes * sizeof(float); }

std::uint64_t ingest_row::stored_bytes() const
{
  return dim * stored_value_bytes + 32 + output_bytes + routing_bytes();
}

std::uint64_t ingest_ranges(std::uint64_t rows,
                            ingest_row const& row,
                            std::uint64_t configured_bytes,
                            std::uint64_t n_clusters)
{
  auto const range_bytes = std::min(
    configured_bytes > 0 ? configured_bytes : std::uint64_t{2} << 30, std::uint64_t{4} << 30);
  auto const corpus = rows * (row.scanned_bytes() + row.routing_bytes());
  return std::clamp<std::uint64_t>((corpus + range_bytes - 1) / range_bytes, 1, n_clusters);
}

std::uint64_t ingest_scan_batch_bytes(std::uint64_t slice_bytes,
                                      std::uint64_t n_ranges,
                                      ingest_row const& row,
                                      std::uint64_t group_rows,
                                      std::uint64_t session_bytes,
                                      std::uint64_t device_bytes)
{
  if (slice_bytes == 0 || row.dim == 0 || group_rows == 0) { return 0; }
  // The bytes returned sit half a row group above the count, as the scan packs whole row groups.
  auto const group_bytes = group_rows * row.scanned_bytes();
  auto const batch_of    = [&](std::uint64_t groups) {
    return groups * group_bytes + group_bytes / 2;
  };
  // A task holds the scanned batch and its labelled, sorted copy: half the bytes again in half
  // precision, the same again with the FP32 rows in the corpus batches or in FP32. The routing is
  // held twice, as the sort copies it.
  std::uint64_t const copies  = row.stored_value_bytes == 2 ? 2 : 3;
  auto const group_peak       = group_bytes * copies + group_rows * row.routing_bytes() * 2;
  auto const most_list_groups = kListColumnValues / std::max(row.dim, row.routes) / 2 / group_rows;
  if (n_ranges > 1) {
    auto const rows = static_cast<double>(slice_bytes) / static_cast<double>(row.stored_bytes()) *
                      static_cast<double>(n_ranges);
    auto groups = static_cast<std::uint64_t>(std::llround(
      std::min(rows / static_cast<double>(group_rows), double(kMaxIngestScanGroups + 1))));
    groups      = std::min({groups, kMaxIngestScanGroups, most_list_groups});
    if (device_bytes > 0) { groups = std::min(groups, device_bytes / 6 / group_peak); }
    if (groups > 1 && groups * group_bytes > session_bytes) { return batch_of(groups); }
  }
  if (row.routes == 0) { return 0; }
  auto const session_groups = session_bytes / group_bytes;
  auto const peak           = std::max(device_bytes / 6, session_groups * group_bytes * copies);
  auto const groups = std::max<std::uint64_t>(std::min(peak / group_peak, most_list_groups), 1);
  return groups < session_groups ? batch_of(groups) : 0;
}

}  // namespace sirius::planner
