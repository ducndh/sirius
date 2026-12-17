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

#include "op/vector_join_search_plan.hpp"

#include "vss/half_tier.hpp"

#include <algorithm>
#include <cstdlib>
#include <string_view>

namespace sirius::op {

void plan_rescore(
  search_plan& plan, bool radius_join, bool score_read, bool best_only, bool inner_product)
{
  // FP16 and INT8 lists filter with inexact distances: their bounded search keeps layout rows as
  // ids and re-scores every candidate in FP32 from the kept rows. Unseeded, they search the
  // nearest cluster again in sweep 1 (sweep 0 only sets the bound). INT8 filters in code space,
  // under a per-row limit derived from the FP32 bound and both sides' coding errors.
  plan.rescore = plan.f16_bounded || plan.codes_int8;
  // A radius join whose score is never read keeps the filter's verdict where it already proves
  // the pair is inside the radius, and re-scores only the rest.
  // Inner-product threshold joins re-score every pair.
  plan.skip_certain = radius_join && plan.rescore && !score_read && !best_only && !inner_product &&
                      !plan.half_intervals;
}

void plan_bound_checks(search_plan& plan,
                       bool radius_join,
                       char const* gap_rescore_setting,
                       char const* gap_stats_setting,
                       bool debug)
{
  plan.sqrt_at_end =
    plan.any_bounded && plan.search_metric == cuvs::distance::DistanceType::L2SqrtExpanded;
  // The kernels compare squared distances. An L2 radius is the largest D with sqrtf(D) <= eps,
  // so a re-scored pair is kept exactly when sqrtf of its FP32 distance is within eps.
  plan.radius_bound = plan.search_metric == cuvs::distance::DistanceType::L2SqrtExpanded
                        ? vss::half_tier::squared_radius_limit(plan.search_radius)
                        : plan.search_radius;
  // Gap-checked re-score (top-k joins over inexact rows only): before a stretch's candidates are
  // re-scored, each row's k-th FP32 distance is bounded from its k best codes and its running
  // top-k, and the candidates past the filter limit of that bound -- which cannot be in the row's
  // top-k -- are dropped without reading their FP32 rows. SIRIUS_VSS_GAP_RESCORE=0 re-scores
  // every candidate; SIRIUS_VSS_GAP_RESCORE_STATS=1 counts what it trims (also under the phase
  // debug).
  plan.gap_rescore =
    plan.rescore && !radius_join &&
    (gap_rescore_setting == nullptr || std::string_view{gap_rescore_setting} != "0");
  plan.gap_stats_on =
    plan.gap_rescore &&
    (debug || (gap_stats_setting != nullptr && std::string_view{gap_stats_setting} == "1"));
}

void plan_grouping(search_plan& plan, grouping_inputs const& in)
{
  // With the lists on the device every slice's rows stay put, so a group's slices of one probe
  // tile at most are launched together, a few grouped launches in place of one per slice. A
  // Host-tier lists are staged a chunk at a time and released as the sweep moves on, so there
  // each slice launches at once.
  // A scanned chunk stays staged until its group is checked, so its slices group too.
  // With the CUTLASS tile kernel, lists staged from the host group as well: a chunk's slices are
  // launched together before the next chunk's copy starts, and checked before the chunk goes.
  bool const cutlass_tiles = in.cutlass_tiles;
  plan.group_launch        = plan.scan_f16 || (in.lists && (in.lists_on_device || cutlass_tiles));
  plan.bounded_group       = plan.group_launch ? 256 : 64;
  // Which slices join the grouped launch. Narrow slices (<= 128 probe rows) always do. A wide
  // slice launched alone keeps its corpus tiles in L2 across its probe tiles, which pays when the
  // slice's GEMM is large and costs a launch when it is small: narrow slices (about 150 probes x
  // 1k rows) run about twice as fast grouped, and wide ones a few percent slower. So a wide slice
  // joins the group when probes x rows is at most 4M. SIRIUS_VSS_GROUP_M_MAX and
  // SIRIUS_VSS_GROUP_WORK_MAX override. The CUTLASS kernel's grouped launch keeps a slice's rows
  // in L2 itself while they fit, so such a slice joins at any size; past that it reads them again
  // for every probe tile. 1M rows, 256-1,536 wide: slices up to half the L2 ran 0.98-1.03x their
  // lone launches, from 4 MB (6 MB L2) alone won by 1-15 %.
  auto const setting_or = [](char const* v, std::int64_t dflt) {
    return v == nullptr ? dflt : std::max<std::int64_t>(0, std::atoll(v));
  };
  plan.group_m_max      = setting_or(in.m_max_setting, 128);
  plan.group_work_max   = setting_or(in.work_max_setting, 4'000'000);
  plan.group_slice_rows = cutlass_tiles ? in.group_slice_bytes / (in.dim * 2) : 0;
}

void plan_host_pairs(search_plan& plan,
                     bool keyed,
                     bool best_only,
                     bool cut_by_earlier,
                     char const* pairs_to_host_setting)
{
  plan.hold_codes_pairs = plan.list_no_seed && plan.gap_rescore && plan.running_bound_rows > 0;
  // A top-k join's pairs wait in the buffer for their FP32 re-score, and a flush needs far more
  // than the buffer holds: the re-score's and the merge's working space, about 64 B a pair beside
  // the buffer's 16. Next to device lists that leave little free, a full buffer cannot flush, and
  // on a corpus stored in cluster order, where a slice's pairs can themselves overflow the
  // buffer, the task runs out of memory on every retry. So when a flush would not fit, the
  // buffer's pairs move to pinned host blocks with no FP32 read and the sweep goes on; they come
  // back at the end of the task in pieces small enough to flush. A slice that alone would need a
  // buffer past what the device has is cut in two instead.
  // Exactness, in the notation of the lemma above gap_trim. A moved pair is not in the
  // accumulator and keeps its code. moved_codes holds row r's k smallest codes among all moved
  // pairs, those trimmed since included. They are k distinct pairs, as a row visits a cluster
  // once and a rollback discards what was not committed, each with delta <= U_r(c_(k)), so
  // min(b_r, U_r(c_(k))) >= delta*_r may stand as b_r, whether or not earlier flushes filled the
  // accumulator: those pairs are not in moved_codes, and they only lower b_r. A pair past its
  // limit has delta > b_r >= delta*_r, strictly past the k-th, and is dropped. One float a row
  // would not do: j pairs of one move could not count with k - j of a later one, the buffer being
  // empty between them. Every pair kept goes through flush as any other does, whose merge takes
  // the k smallest, so the answer is what flushing the whole buffer gives, up to which of several
  // pairs tied at exactly the k-th it keeps.
  // What waits on the host can reach probes x rows x 16 B when limits drop nothing, as in a large
  // group of duplicates, so the blocks have a budget, shared by the join's tasks. Past it the
  // pairs flush where they are if that fits, which the argument above allows: they stay among
  // moved_codes' distinct pairs and leave the buffer. If it does not fit the query fails, with
  // the numbers, instead of pinning until the process is killed.
  // The shape is an FP16 sweep 1 over lists, which starts from a bound its codes gave and holds
  // no pair yet. SIRIUS_VSS_PAIRS_TO_HOST=0 turns it off. For tests: =force moves after every
  // group and cuts every slice that overflows the buffer, =force_no_flush also takes any flush
  // past the budget not to fit, and SIRIUS_VSS_PAIRS_TO_HOST_BUDGET sets the budget in bytes.
  std::string_view const setting =
    pairs_to_host_setting == nullptr ? std::string_view{} : std::string_view{pairs_to_host_setting};
  plan.pairs_to_host = plan.sweep0_bound_from_codes && plan.gap_rescore && !keyed && !best_only &&
                       !cut_by_earlier && plan.running_bound_rows == 0 && setting != "0";
  plan.budget_flush_refused = setting == "force_no_flush";
  plan.pairs_to_host_forced =
    plan.pairs_to_host && (setting == "force" || plan.budget_flush_refused);
  // Pairs can wait on the host only on that one path. A scanned chunk, for one, stays staged
  // until its group has been checked, and its candidates are re-scored from those rows. But any
  // slice can be cut, each part flushed before the next: a large group of near duplicates passes
  // hundreds of millions of pairs in one slice, more than the device holds beside a large block.
  // INT8 codes can pass as many: where rows sit closer than the code error, the limit drops
  // nothing, and a piece is about all of its pairs.
  // The parts are pieces like the running bound's, disjoint rows with a flush between them, which
  // every bounded search already takes.
  plan.cut_large_slices = plan.any_bounded && setting != "0";
  plan.slice_cuts_forced =
    plan.cut_large_slices && (setting == "force" || plan.budget_flush_refused);
}

void plan_chunks(search_plan& plan,
                 bool lists_in_host_memory,
                 bool radius_join,
                 bool may_keep,
                 char const* seed_tighten_setting)
{
  // Lists that did not fit the device are read by the same searches: a sweep that reads the
  // lists in place copies each needed chunk's stored rows in as they are, still compact, and
  // points the search at the copy. Four rows of slack, as on the device.
  plan.lists_on_host = lists_in_host_memory;
  // Probe blocks are sized to share the device, so only a lone small one keeps chunks: a ~1M-row
  // task that kept them filled the device and ran out of memory in sweep 1.
  plan.keep_chunks = plan.lists_on_host && plan.any_bounded && !radius_join && may_keep;
  // A seeded sweep 0 over lists on the device is each row's exact join with its nearest cluster,
  // run as the exact join runs: the sample's seed bounds the first stretch of the cluster (the
  // sample itself), and what passes is merged before the next stretch, so each row's bound falls
  // to the k-th of all the cluster rows filtered so far. Each stretch is as long as all those
  // before it, so about k pairs a row pass each one; under the seed alone a cluster's every
  // sample's worth of rows passes about k (Deep10M at 4,096 clusters, 1M probes: 1.7x (FP16) and
  // 2.3x (INT8) the pairs of the unseeded sweep). Stretch i of every cluster is filtered in one
  // round of grouped launches, and the rounds merge in between. SIRIUS_VSS_SEED_TIGHTEN=0 filters
  // each cluster whole under the seed. Lists in host memory, and the running bound, keep their
  // own schedule.
  plan.stretch_sweep0 =
    plan.seed && !plan.lists_on_host && plan.running_bound_rows == 0 &&
    (seed_tighten_setting == nullptr || std::string_view{seed_tighten_setting} != "0");
}

}  // namespace sirius::op
