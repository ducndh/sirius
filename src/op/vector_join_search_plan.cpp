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

#include "vss/bound_gemm.hpp"
#include "vss/half_tier.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

namespace sirius::op {

void plan_coded_search(search_plan& plan,
                       lists_shape const& lists,
                       std::int64_t dim,
                       bool l2,
                       bool radius_join,
                       bool gemm_search,
                       bool bound_gemm)
{
  // Byte-valued lists, searched by a byte-valued probe side, run on the int8 tensor cores
  // straight from the stored bytes: no chunk is widened, the row norms were
  // computed at build time, and every dot product is exact. Only the probe is converted, once.
  // A radius join has only the bounded form of that search.
  // INT8 codes are only ever answered by the bounded search, which filters with them and
  // re-scores what passes in FP32; decoded on their own they would give approximate distances.
  plan.codes_int8 = lists.present && lists.encoding == vss::list_encoding::int8;
  if (plan.codes_int8 && !(gemm_search && bound_gemm && l2 && lists.exact_rows && lists.row_sq &&
                           vss::bound_filter_int8_supports(dim, /*rescored=*/true))) {
    throw std::runtime_error(
      "[sirius_physical_vector_join_stream] int8 cluster lists answer only l2 joins through the "
      "bounded search (vector width a multiple of 16, at most 15360, and the FP32 rows kept); "
      "rebuild the lists with storage => 'float16' or 'float32'");
  }
  plan.int8_search =
    gemm_search && lists.present &&
    (!radius_join || (bound_gemm && vss::bound_filter_int8_supports(dim, plan.codes_int8))) &&
    (lists.encoding == vss::list_encoding::uint8 || plan.codes_int8) && lists.row_sq && l2 &&
    dim % 4 == 0;
}

bool plan_int8_bound(search_plan& plan, lists_shape const& lists, int8_bound_inputs const& in)
{
  // Bounded search: sweep 0 searches each row's nearest cluster and folds as usual, which gives
  // every row a k-th distance; sweep 1 searches the remaining clusters with a GEMM that keeps
  // only pairs under that bound, so the scores of the other n_probes - 1 clusters never reach
  // memory. Distances stay squared until the end, where the bound is compared.
  // A radius join is the same search with the radius as every row's bound, in one sweep: there
  // is no k-th distance to seed, and a pair under the bound is final when found.
  // Lists on the device can seed sweep 0 (below), which makes even one probe a bounded search.
  // SIRIUS_VSS_SEED=0 turns the seed off (sweep 0 then ranks each row's nearest cluster in full);
  // SIRIUS_VSS_SEED=force seeds INT8 lists on the device past the partition-size test below.
  std::string_view const seed_switch =
    in.seed_setting == nullptr ? std::string_view{} : std::string_view{in.seed_setting};
  bool const seed_enabled = seed_switch != "0";
  bool const seed_forced  = seed_switch == "force";
  // A seeded sweep 0 is each row's exact join with its nearest cluster, filtered in stretches
  // that double from the seed's sample and merged in between (stretch_sweep0), so its cost
  // grows with the number of stretches -- the log of the partition -- while the unseeded pass
  // ranks the whole partition on CUDA cores, linear in it. FLOAT16 lists take the seed at every
  // partition size measured (Deep10M, 1M and 10k probes, ~2.4k-19.5k rows a partition: 0.69-0.92x
  // the unseeded pass). INT8 codes pass about 2k pairs a row a stretch (FLOAT16 about 1k), so for
  // INT8 the seed pays only once a partition is large: per 1M probes 1.04x the unseeded pass at
  // ~2.4k rows a partition, 0.99x at ~4.9k, 0.82x at ~9.8k, 0.84x at ~19.5k (10-30
  // nearest-as-join, RTX A5000). INT8 lists averaging under kSeedInt8Rows rows a partition keep
  // the unseeded pass. Lossless UINT8 rows seed exactly at any size.
  constexpr std::int64_t kSeedInt8Rows = 5'000;
  bool const large_partitions =
    lists.present && lists.n_offsets > 1 &&
    lists.n_rows >= static_cast<std::int64_t>(lists.n_offsets - 1) * kSeedInt8Rows;
  // A single list -- the exact join's compact layout, no partitioning -- lowers each row's bound
  // as its bounded sweep goes: every slice is cut into pieces whose merge points double from the
  // first piece, and what passes is merged before the next, so after the first pieces the filter
  // runs under a bound near the final one (Deep10M INT8, 10k probes: 0.33 s, against 0.37 s
  // through its best partitioning). On the device the seed's sample bounds the first piece; host
  // lists, with no device rows to sample, start from an unbounded first piece instead. A seeded
  // first piece is cut to the batch, so that what it lets through, about k per sample's worth,
  // stays near 2^24 pairs. All of an unbounded piece's pairs pass, so it is only as long as a
  // first k-th needs: 4k rows, at least 64. A longer one only holds more: the time does not move
  // from 1k to 1M probes. Later pieces pass about k a row.
  // SIRIUS_VSS_RUNNING_BOUND=<rows> sets the first piece for any lists, 0 turns it off.
  // A single list of FLOAT16 rows or INT8 codes takes no sample on the device either: its codes
  // give each row's bound after the first piece (see hold_codes_pairs). Exact, with no
  // FP32 read for the bound. Lossless byte rows keep the seed: measured slower without it, at
  // every probe count. Under INT8 a seed is not just slower where rows sit closer than the code
  // error: the sample's k-th is a distance between clusters of rows, and the first piece then
  // passes about every row, more pairs at once than the device holds.
  // The first piece's pairs all pass, so a device too full for their buffer keeps the seed too.
  // SIRIUS_VSS_F16_NO_SEED=0 and SIRIUS_VSS_INT8_NO_SEED=0 keep the seed here too, and setting
  // SIRIUS_VSS_SEED or SIRIUS_VSS_RUNNING_BOUND asks for the schedule they name.
  auto const unbounded_piece_rows = [&] { return std::max<std::int64_t>(4 * in.k, 64); };
  auto const switched_on = [](char const* v) { return v == nullptr || std::string_view{v} != "0"; };
  plan.list_no_seed =
    lists.present && lists.n_offsets == 2 && !in.radius_join && !in.inner_product &&
    !in.cut_by_earlier && seed_switch.empty() && in.running_bound_setting == nullptr &&
    static_cast<std::size_t>(in.probe_rows * unbounded_piece_rows()) * 20 +
        (std::size_t{1} << 28) <=
      in.available_device_bytes() &&
    (plan.codes_int8 ? switched_on(in.int8_no_seed_setting)
                     : !plan.int8_search && lists.encoding == vss::list_encoding::float16 &&
                         switched_on(in.f16_no_seed_setting));
  plan.running_bound_rows = [&] {
    if (in.running_bound_setting != nullptr) {
      return std::max<std::int64_t>(0, std::atoll(in.running_bound_setting));
    }
    if (!lists.present || lists.n_offsets != 2) { return std::int64_t{0}; }
    constexpr std::int64_t kFirstPiecePairs = std::int64_t{1} << 24;
    auto const rows                         = std::max<std::int64_t>(in.probe_rows, 1);
    auto const at_least                     = std::max<std::int64_t>(4 * in.k, 64);
    // The seed is the k-th of max(kSeedSample, 8k) sample rows (seed_rows), so about k / that of
    // a piece's rows pass it.
    auto const sample = std::max<std::int64_t>(vss::kSeedSample, 8 * in.k);
    // The upper bounds give way to at_least for a large k (std::clamp needs lo <= hi).
    return lists.on_device && !plan.list_no_seed
             ? std::clamp<std::int64_t>(
                 kFirstPiecePairs / rows * sample / std::max<std::int64_t>(in.k, 1),
                 at_least,
                 std::max<std::int64_t>(at_least, 10'000))
             : unbounded_piece_rows();
  }();
  // Lists in host memory have no device rows to sample; with the bound lowered as it goes, their
  // sweep starts from an unbounded first piece instead, which serves as the sample.
  // The seed's sample grows with k (seed_rows), so any k is seeded; unseeded, the sweep would
  // rank every row first, a full GEMM and selection.
  bool const seedable =
    plan.int8_search && !in.radius_join && (lists.on_device || plan.running_bound_rows > 0) &&
    seed_enabled &&
    (!plan.codes_int8 || large_partitions || plan.running_bound_rows > 0 || seed_forced);
  plan.bounded = plan.int8_search &&
                 (plan.n_probes > 1 || in.radius_join || plan.codes_int8 || seedable) &&
                 vss::bound_filter_int8_supports(in.dim, plan.codes_int8) && in.bound_gemm;
  return seedable;
}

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
