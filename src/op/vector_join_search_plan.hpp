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

#include "vss/cluster_lists.hpp"

#include <cuvs/distance/distance.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>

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

/// What the plan reads of the cluster lists a search reads; present is false for a scanned corpus.
struct lists_shape {
  bool present{false};
  vss::list_encoding encoding{};
  bool on_device{false};
  /// The lists kept their FP32 rows beside their codes.
  bool exact_rows{false};
  /// The lists hold the INT32 norms of byte or INT8 rows.
  bool row_sq{false};
  /// The lists' offsets: one more than the lists, and the rows after the last.
  std::size_t n_offsets{0};
  std::int64_t n_rows{0};
};

// The plan's decisions that need nothing but plain inputs. Each sets the fields it names, from
// those inputs and the fields of @p plan set before it; an environment setting is passed as
// std::getenv() gives it, null when unset. plan_search() runs them in order between the steps
// that code the probe, whose results the later ones read.

/// codes_int8 and int8_search before the byte check of the probe: whether the search reads INT8
/// codes, and whether the INT8 tensor-core search takes byte or INT8 lists. Throws for INT8 lists
/// it cannot answer. @p gemm_search: SIRIUS_VSS_GEMM_TOPK; @p bound_gemm: SIRIUS_VSS_BOUND_GEMM.
void plan_coded_search(search_plan& plan,
                       lists_shape const& lists,
                       std::int64_t dim,
                       bool l2,
                       bool radius_join,
                       bool gemm_search,
                       bool bound_gemm);

/// What the bounded INT8 search's schedule is chosen from beside the plan and the lists.
struct int8_bound_inputs {
  std::int64_t dim{0};
  std::int64_t probe_rows{0};
  std::int64_t k{0};
  bool radius_join{false};
  bool inner_product{false};
  bool cut_by_earlier{false};
  bool bound_gemm{false};
  char const* seed_setting{nullptr};
  char const* running_bound_setting{nullptr};
  char const* int8_no_seed_setting{nullptr};
  char const* f16_no_seed_setting{nullptr};
  /// The device bytes free now; asked only when the rest allows a single list without a seed.
  std::function<std::size_t()> available_device_bytes;
};
/// list_no_seed, running_bound_rows and bounded, from n_probes, codes_int8 and int8_search.
/// Returns whether the INT8 search's sweep 0 may be seeded.
[[nodiscard]] bool plan_int8_bound(search_plan& plan,
                                   lists_shape const& lists,
                                   int8_bound_inputs const& in);

/// What decides whether the FP16 bounded search takes a block, beside the plan and the lists.
struct f16_bound_inputs {
  std::int64_t dim{0};
  bool l2{false};
  bool inner_product{false};
  bool radius_join{false};
  /// A radius join over a corpus stored in half precision, which allows for the rows' rounding.
  bool half_radius{false};
  bool cut_by_earlier{false};
  bool gemm_search{false};
  bool bound_gemm{false};
  /// SIRIUS_VSS_SCAN_BOUNDED.
  bool scan_bounded{false};
  /// Each scanned chunk's largest rounding error in half precision; infinite for a row past
  /// half's range.
  std::span<float const> chunk_errors;
};
/// The shapes of the FP16 bounded search a block may take, before the probe is rounded.
struct f16_bound_shapes {
  /// Over a scanned corpus, coding each staged chunk.
  bool scan{false};
  /// Over FLOAT16 lists that kept their FP32 rows.
  bool lists{false};
};
/// Which FP16 bounded search the block's form allows, from int8_search and n_probes.
[[nodiscard]] f16_bound_shapes plan_f16_shapes(search_plan const& plan,
                                               lists_shape const& lists,
                                               f16_bound_inputs const& in);
/// scan_f16 and f16_bounded, once the probe's rounding has said whether it is in half's range.
void plan_f16_bound(search_plan& plan, f16_bound_shapes shapes, bool probe_in_f16_range);

/// What the ranked-or-seeded rule for sweep 0 over FLOAT16 lists on the device found.
struct sweep0_rule {
  bool ranked{false};
  /// The nearest-cluster slices, the seed's work a slice and the threshold it was held to.
  std::int64_t slices{0};
  double seed_macs{0};
  double threshold{0};
};
/// Whether sweep 0 ranks each row's nearest cluster rather than seeding it, from the probe rows
/// each list is nearest to (@p nearest_rows) and the lists' @p offsets. @p how is
/// SIRIUS_VSS_SWEEP0 (null for auto), @p threshold_setting SIRIUS_VSS_SWEEP0_SLICE_MACS.
[[nodiscard]] sweep0_rule rank_sweep0(std::span<std::int64_t const> offsets,
                                      std::span<std::int64_t const> nearest_rows,
                                      std::int64_t k,
                                      std::int64_t dim,
                                      char const* how,
                                      char const* threshold_setting,
                                      double default_threshold);

/// What sweep 0's form is chosen from beside the plan and the lists.
struct sweep0_inputs {
  bool radius_join{false};
  bool inner_product{false};
  bool seed_enabled{false};
  /// The INT8 search's sweep 0 may be seeded (plan_int8_bound()).
  bool int8_seedable{false};
  char const* f16_gemm_setting{nullptr};
  char const* code_bound_setting{nullptr};
};
/// seed, f16_sweep0 and sweep0_bound_from_codes, from f16_bounded, scan_f16, bounded,
/// running_bound_rows and ranked_sweep0.
void plan_sweep0(search_plan& plan, lists_shape const& lists, sweep0_inputs const& in);

/// rescore and skip_certain, from codes_int8, f16_bounded and half_intervals.
void plan_rescore(
  search_plan& plan, bool radius_join, bool score_read, bool best_only, bool inner_product);

/// sqrt_at_end, radius_bound, gap_rescore and gap_stats_on, from any_bounded, rescore and the
/// metric and radius. @p debug also turns the gap statistics on.
void plan_bound_checks(search_plan& plan,
                       bool radius_join,
                       char const* gap_rescore_setting,
                       char const* gap_stats_setting,
                       bool debug);

/// What the grouped launches need to know of the lists and the kernel.
struct grouping_inputs {
  bool lists{false};
  bool lists_on_device{false};
  /// The search is FP16-bounded and its filter runs the CUTLASS tile kernel at this width.
  bool cutlass_tiles{false};
  /// The bytes of a slice the CUTLASS kernel's grouped launch keeps in L2 (read when
  /// cutlass_tiles).
  std::int64_t group_slice_bytes{0};
  std::int64_t dim{0};
  char const* m_max_setting{nullptr};
  char const* work_max_setting{nullptr};
};
/// group_launch, bounded_group, group_m_max, group_work_max and group_slice_rows, from scan_f16.
void plan_grouping(search_plan& plan, grouping_inputs const& in);

/// hold_codes_pairs, pairs_to_host and its forced forms, cut_large_slices and slice_cuts_forced,
/// from list_no_seed, gap_rescore, running_bound_rows, sweep0_bound_from_codes and any_bounded.
/// @p cut_by_earlier: the join cuts each row's pairs by an earlier_by column. pair_budget is the
/// caller's, as it reads the host's memory.
void plan_host_pairs(search_plan& plan,
                     bool keyed,
                     bool best_only,
                     bool cut_by_earlier,
                     char const* pairs_to_host_setting);

/// lists_on_host, keep_chunks and stretch_sweep0, from any_bounded, seed and running_bound_rows.
/// @p lists_in_host_memory: the lists' tier is the host's; @p may_keep: the block is the join's
/// only one and small next to the device, or not a planned block.
void plan_chunks(search_plan& plan,
                 bool lists_in_host_memory,
                 bool radius_join,
                 bool may_keep,
                 char const* seed_tighten_setting);

}  // namespace sirius::op
