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

#include <cuvs/distance/distance.hpp>

#include <cstddef>
#include <cstdint>

namespace sirius::op {

/// The form of one probe block's clustered search: how its rows are scored, which coded search
/// filters them, how its sweeps run and what they may move or cut. Decided once for the block's
/// rows, from the join, the corpus or its lists and the probe, by the block's first task as it
/// prepares the block: route_block() sets the probe count, the metric and radius forms and
/// first_met, and plan_search(), run after it, sets the rest. From there it is not written again:
/// every later step and every later task over the block, a pair task or a retry, reads it as that
/// task left it. The reasons for each choice are given where it is made. Holds no device memory.
struct search_plan {
  std::int64_t n_probes{0};

  // The rows the search reads, as the metric wants them.
  bool unit_cosine{false};
  bool direct_cosine{false};
  cuvs::distance::DistanceType search_metric{};
  cuvs::distance::DistanceType ranked_metric{};
  float search_radius{0.f};
  float radius_bound{0.f};

  /// The lists hold INT8 codes, and the probe is coded to them.
  bool codes_int8{false};
  /// The bounded or ranked search on the int8 tensor cores, over byte rows or INT8 codes.
  bool int8_search{false};

  // The form of the search.
  bool list_no_seed{false};
  std::int64_t running_bound_rows{0};
  bool bounded{false};
  bool scan_f16{false};
  /// The scanned corpus's chunks are half-rounded rows that need not equal the FP32 rows they
  /// stand for: a re-scored distance is one end of an interval, and the accumulator holds
  /// upper ends (see settle_half_intervals()).
  bool half_intervals{false};
  /// With half_intervals, the re-score reads the probe rows' half copies on the device too (the
  /// block's rows are on the host and not all equal to their half copies): a pair's interval
  /// then counts both rows' rounding errors.
  bool half_probe{false};
  /// The corpus is such a one and this block's search does not allow for it: its chunks are
  /// staged from the batches' FP32 column.
  bool fp32_corpus{false};
  /// A scanned corpus read once per block: a row's bound comes from the first cluster of its
  /// probes the read reaches, set as that cluster's chunk is filtered (see first_met_rule()).
  bool first_met{false};
  bool f16_bounded{false};
  bool any_bounded{false};
  bool rescore{false};
  bool skip_certain{false};
  bool sqrt_at_end{false};
  bool ranked_sweep0{false};
  bool seed{false};
  bool f16_sweep0{false};
  bool sweep0_bound_from_codes{false};
  bool gap_rescore{false};
  bool gap_stats_on{false};
  bool group_launch{false};
  std::size_t bounded_group{0};
  std::int64_t group_m_max{0};
  std::int64_t group_work_max{0};
  std::int64_t group_slice_rows{0};
  bool hold_codes_pairs{false};
  bool pairs_to_host{false};
  bool budget_flush_refused{false};
  bool pairs_to_host_forced{false};
  bool cut_large_slices{false};
  bool slice_cuts_forced{false};
  std::size_t pair_budget{0};
  bool lists_on_host{false};
  bool keep_chunks{false};
  bool stretch_sweep0{false};
};

}  // namespace sirius::op
