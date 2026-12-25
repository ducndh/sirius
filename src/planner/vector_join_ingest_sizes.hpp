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

#include <cstdint>

namespace sirius::planner {

/// A row of a corpus that a vector join labels and puts in cluster order as it scans it.
struct ingest_row {
  std::uint64_t dim;
  /// Bytes a vector value takes once labelled: 4 in FP32, 2 in half precision, 6 with both.
  std::uint64_t stored_value_bytes;
  /// Clusters the row carries as its routing, 0 when it carries none.
  std::uint64_t routes{0};
  /// Bytes of the other columns the row carries, past the 8 of a row id.
  std::uint64_t output_bytes{0};

  [[nodiscard]] std::uint64_t scanned_bytes() const;
  [[nodiscard]] std::uint64_t routing_bytes() const;
  [[nodiscard]] std::uint64_t stored_bytes() const;
};

/// The cluster-id ranges the build sorts and merges the corpus in: enough that one holds at most
/// @p configured_bytes (0 = 2 GiB; at most 4 GiB) of FP32 rows, their other columns and their
/// routing, and at most one a cluster. Four bytes a list value under 4 GiB keep the vectors and the
/// routing of a range at half of what one list column holds (2^31 child values) on average, with
/// even clusters: ranges are even in cluster ids and only roughly so in rows, and none cuts a
/// cluster.
[[nodiscard]] std::uint64_t ingest_ranges(std::uint64_t rows,
                                          ingest_row const& row,
                                          std::uint64_t configured_bytes,
                                          std::uint64_t n_clusters);

/// Bytes per scan batch, of decoded rows without their routing, for a corpus cut into @p n_ranges
/// ranges as it is scanned; 0 keeps the session's batch size (@p session_bytes). Each batch leaves
/// one slice per range, parked until its range's merge after the scan, and each slice is spilled
/// and restored on its own, at a cost per slice that dominates when slices are small. So a batch
/// takes the whole number of row groups (@p group_rows rows each) nearest to slices of
/// @p slice_bytes of stored rows, within:
/// - three row groups;
/// - half of what one list column holds in rows; past 8,738 values per row that is under one row
///   group, which the scan still reads whole, as it does without this rule;
/// - a task peak under a sixth of the device (@p device_bytes, 0 if unknown), so that several tasks
///   run at once.
/// Rows that carry routing also take fewer row groups than the session's batch, down to one, when
/// the routing would lift a task's peak past that sixth and past what the session's batch takes
/// without it. A @p slice_bytes of 0 always keeps the session's batch size.
[[nodiscard]] std::uint64_t ingest_scan_batch_bytes(std::uint64_t slice_bytes,
                                                    std::uint64_t n_ranges,
                                                    ingest_row const& row,
                                                    std::uint64_t group_rows,
                                                    std::uint64_t session_bytes,
                                                    std::uint64_t device_bytes);

}  // namespace sirius::planner
