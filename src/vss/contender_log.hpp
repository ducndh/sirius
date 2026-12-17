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

#include "vss/host_lanes.hpp"
#include "vss/settle_spares.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <string_view>
#include <vector>

namespace sirius::vss {

/// A probe block's contender log over a corpus whose staged rows are half-rounded: the pairs that
/// could still be among their row's k nearest (or within the radius) when they were merged, with
/// the distance to the half-rounded row, held on the host until they are settled. Host data only.
class contender_log {
 public:
  std::vector<std::int32_t> rows;
  std::vector<std::int64_t> ids;
  std::vector<float> distances;
  /// Per logged pair: 1 when its distance is already the FP32 one to the corpus row itself,
  /// else 0.
  std::vector<std::uint8_t> exact;
  /// With row caps on: each probe row's logged pairs, and the squared FP32 k-th distance of k
  /// distinct pairs of the row already read (+inf until then).
  std::vector<std::uint32_t> held;
  std::vector<float> cap;
  /// With row caps on: the logged pairs past which a probe row's new pairs are settled at append,
  /// and whether the row's last such settle dropped at least as many pairs as it read (1), not
  /// (2), or none ran yet (0).
  std::vector<std::uint32_t> cap_trigger;
  std::vector<std::uint8_t> cap_paid;
  /// The pairs the log is held to.
  std::size_t limit_pairs{0};

  std::int64_t logged{0};
  std::int64_t prunes{0};
  std::int64_t rows_settled_early{0};
  std::int64_t cap_rows{0};
  std::int64_t cap_read{0};
  std::int64_t cap_dropped{0};
  std::int64_t cap_backoffs{0};
  double cap_seconds{0};

  [[nodiscard]] log_vectors vectors() { return {rows, ids, distances, exact}; }
  /// The bytes the four arrays' capacities hold.
  [[nodiscard]] std::size_t bytes() const;

  /// Makes room for @p need pairs before the log grows: a finished block's log from @p spares
  /// when there is one, and room for at least @p limit (what the log is held to) or twice what it
  /// has, so its pairs are not moved again and again as it grows.
  void grow(std::size_t need, std::size_t limit, settle_spares& spares);
  /// Empties the log, and keeps its storage in @p spares for a later block unless it grew well
  /// past what it is held to or @p most_kept are kept; @p host records its largest size.
  void release(settle_spares& spares, half_host_bytes& host, std::size_t most_kept);
  /// Keeps the logged pairs @p keep marks, in their order.
  void compact(std::vector<std::uint8_t> const& keep);
  /// Each probe row's logged pairs again, after a prune changed the log (row caps on).
  void recount_held();
  /// Throws if the log holds a (probe row, corpus row) pair twice, which the crowded and final
  /// settles' counts rely on it not doing.
  void check_pairs_once() const;

  /// SIRIUS_VSS_HALF_LOG_PARALLEL=0 runs every pass over the log on one thread.
  [[nodiscard]] static bool parallel();
  /// Threads for a pass over @p items log entries: one below a million, else up to 64.
  [[nodiscard]] static std::size_t lanes(std::size_t items);
  /// SIRIUS_VSS_CHECK_HALF_LOG=1, or a debug build: check_pairs_once() runs where the log is
  /// settled.
  [[nodiscard]] static bool checks_on();
  /// Runs @p body(first, last, lane) over [0, @p items) cut into @p lanes ranges, in order.
  template <typename Body>
  static void over_ranges(std::size_t items, std::size_t lanes, Body const& body);
};

template <typename Body>
void contender_log::over_ranges(std::size_t items, std::size_t lanes, Body const& body)
{
  if (lanes <= 1) {
    body(0, items, 0);
    return;
  }
  // SIRIUS_VSS_TEST_LANE_FAULT=1 (tests only): the last lane fails as an allocation would.
  auto const* fault = std::getenv("SIRIUS_VSS_TEST_LANE_FAULT");
  bool const fail   = fault != nullptr && std::string_view{fault} == "1";
  run_lanes(lanes, [&](std::size_t t) {
    if (fail && t == lanes - 1) { throw std::bad_alloc(); }
    body(items * t / lanes, items * (t + 1) / lanes, t);
  });
}

}  // namespace sirius::vss
