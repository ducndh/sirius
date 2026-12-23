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

#include "vss/sirius_physical_vector_join_stream.hpp"

#include "duckdb/common/exception.hpp"
#include "memory/defragmenter_oom_policy.hpp"
#include "memory/device_transfer.hpp"
#include "op/scan/sirius_gpu_scan_operator.hpp"
#include "op/sirius_physical_partition_consumer_operator.hpp"
#include "op/vector_join_account.hpp"
#include "op/vector_join_admission_ticket.hpp"
#include "op/vector_join_block_task.hpp"
#include "op/vector_join_candidate_buffer.hpp"
#include "op/vector_join_chunk_walk.hpp"
#include "op/vector_join_pair_settler.hpp"
#include "op/vector_join_probe_codes.hpp"
#include "op/vector_join_search_plan.hpp"
#include "op/vector_join_switches.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "sirius_context.hpp"
#include "telemetry/nvtx.hpp"
#include "vss/bound_gemm.hpp"
#include "vss/cluster_lists.hpp"
#include "vss/device_accounting.hpp"
#include "vss/half_tier.hpp"
#include "vss/host_lanes.hpp"
#include "vss/routed_edges.hpp"
#include "vss/run_preset.hpp"

#include <cudf/column/column.hpp>
#include <cudf/null_mask.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <nvtx3/nvtx3.hpp>

#include <cucascade/data/data_batch.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <typeinfo>
#include <utility>
#include <vector>

namespace sirius::op {

namespace {

using vss::raise_to;

/// For tests: SIRIUS_VSS_TEST_SETTLE_RESERVATION_SHORT=1 finds the settle's reservation never free
/// in full, so each block settles in its place on the room its walk had left.
bool settle_reservation_short()
{
  auto const* v = std::getenv("SIRIUS_VSS_TEST_SETTLE_RESERVATION_SHORT");
  return v != nullptr && std::string_view{v} == "1";
}

}  // namespace

sirius_physical_vector_join_stream::clustered_search::clustered_search(block_task const& task)
  : block_task(task),
    s(st.search.emplace(_op._host_pair_blocks)),
    w(s.run),
    plan(s.plan),
    dbg(std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr),
    off_walk_switch(settle_off_walk_enabled()),
    log_pairs(read_half_radius_log_pairs()),
    phase_t0(std::chrono::steady_clock::now()),
    walk(stream),
    building_for_pairs(pair_step != nullptr)
{
  if (acct != nullptr) { walk.report_to(&acct->acc); }
}

/// An attempt that throws holding chunks read ahead past the next may be retried without them
/// (note_block_out_of_memory()).
sirius_physical_vector_join_stream::clustered_search::~clustered_search()
{
  if (block != nullptr && walk.queued() != 0 && std::uncaught_exceptions() > exceptions_at_start) {
    block->read_ahead_held = true;
  }
}

/// A pair task over a block already prepared, its walk its own.
sirius_physical_vector_join_stream::clustered_search::clustered_search(block_task const& task,
                                                                       block_state::search_run& own)
  : block_task(task),
    s(*st.search),
    w(own),
    plan(s.plan),
    dbg(std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr),
    off_walk_switch(settle_off_walk_enabled()),
    log_pairs(bound_pairs && flush_pairs
                ? std::min(read_half_radius_log_pairs(), static_cast<std::size_t>(*flush_pairs))
                : read_half_radius_log_pairs()),
    phase_t0(std::chrono::steady_clock::now()),
    walk(stream)
{
  if (acct != nullptr) { walk.report_to(&acct->acc); }
}

void sirius_physical_vector_join_stream::clustered_search::run()
{
  prepare();
  for (int pass = (radius_join && plan.any_bounded) || plan.first_met ? 1 : 0;
       pass < (plan.any_bounded ? 2 : 1);
       ++pass) {
    {
      account_scope const in_stage{acct, vector_join_account::first_bound, true};
      begin_sweep(pass);
    }
    account_scope const in_stage{acct, in_sweep(vector_join_account::filter)};
    for (std::size_t ci = 0; ci < chunks->size(); ++ci) {
      search_chunk(ci);
    }
    run_stretches();
    phase(pass == 0 ? "sweep 0 read" : "sweep 1 read");
  }
  {
    account_scope const in_stage{acct, vector_join_account::finish, true};
    finish();
  }
  phase("finished");
  test_block_out_of_memory();
  phase("search+fold slices");
  // What the answer does not read goes before it is shaped, which can take a good part of the
  // device.
  st.search.reset();
}

/// The rest of the block's sweep from the step's chunk, run and row on, walked as run() walks a
/// pass: the next chunk is staged behind the one searched and the ones after it are read ahead
/// (read_further()). Ends after the last chunk, or where holds_enough_to_stop() lets the pairs
/// held out. Over half-rounded rows the open pairs are settled at the sweep's end or when their
/// log fills; a task that stops early leaves them to the next (block_state::carried_open). As in
/// the exhaustive search, what it holds is its own until it returns.
/// @return where the next task starts, if this one stopped early.
std::optional<vss::pair_schedule::step>
sirius_physical_vector_join_stream::clustered_search::run_pair()
{
  set_sweep(plan.any_bounded ? 1 : 0);
  keep_from_plan();
  w.running_piece = plan.running_bound_rows;
  if (plan.any_bounded) { w.buffer.candidates.emplace(std::int64_t{1} << 22, stream, mr); }
  if (_op._corpus->is_streaming()) { walk.stage_on_own_stream(); }
  auto const first = pair_step->chunk;
  // Only a search that gathers its probe rows needs room for them: as many as one cluster of the
  // chunks left routes, at most a call's.
  std::int64_t gathered = 0;
  if (!plan.any_bounded) {
    auto const& edge_begin = s.routed->edge_begin;
    for (auto ci = first; ci < chunks->size(); ++ci) {
      for (auto const& slice : _op._chunk_cluster_runs[(*chunks)[ci]]) {
        auto const c = static_cast<std::size_t>(slice.cluster);
        gathered     = std::max(gathered, edge_begin[c + 1] - edge_begin[c]);
      }
    }
    gathered = std::min(gathered, pair_call_rows(dim));
  }
  routed_queries.emplace(static_cast<std::size_t>(gathered * dim), stream, mr);
  bool const settles = plan.half_intervals && radius_join;
  if (settles) { take_open_pairs(); }
  if (first < chunks->size()) {
    account_scope const in_stage{acct, vector_join_account::chunk_stage};
    walk.prefetch(stage_next((*chunks)[first]));
  }
  try {
    account_scope const in_stage{acct, vector_join_account::filter};
    for (auto ci = first; ci < chunks->size() && !stopped_at; ++ci) {
      pair_at.chunk = ci;
      search_chunk(ci);
      pair_at.run       = 0;
      pair_at.row       = 0;
      pair_at.call_rows = 0;
    }
  } catch (...) {
    // The kernels may still be reading the chunks this task staged, which go with it.
    std::ignore = cudaStreamSynchronize(stream.get());
    throw;
  }
  {
    account_scope const in_stage{acct, vector_join_account::finish, true};
    if (plan.any_bounded) {
      check_group();
      flush();
    }
    if (settles && !stopped_at) {
      settle_half_radius(true);
    } else if (settles) {
      finish_settle_off_walk();
      report_half_radius();
    }
    stream.sync();
    // A task that stopped early may still be copying in the next chunk it will not search.
    walk.synchronize_staging();
  }
  phase("pair task");
  if (dbg) {
    std::fprintf(stderr,
                 "[vecjoin-phase] pair task block %lld: chunks %zu to %zu of %zu, %lld radius "
                 "calls%s\n",
                 static_cast<long long>(pair_step->block),
                 first,
                 stopped_at ? stopped_at->chunk : chunks->size(),
                 chunks->size(),
                 static_cast<long long>(radius_calls),
                 stopped_at ? ", stopped early" : "");
  }
  if (_op._sirius_ctx != nullptr) {
    _op._sirius_ctx->record_vector_join_prune(static_cast<std::uint64_t>(w.scanned_pairs), 0, 0, 0);
  }
  return stopped_at;
}

/// The reads of a crowded settle (settle_crowded_rows()) over the pairs @p crowded, of which
/// @p unread are not yet at their FP32 distances: every unread pair is read, except in the rows
/// whose settle at append paid (settle_crowded_tail()), or every row with SIRIUS_VSS_HALF_ROW_CAP
/// set, which settle lowest first (settle_lowest_first()): the pairs it drops go to @p dropped
/// and out of @p crowded. Either way every pair left in @p crowded is at its FP32 distance.
void sirius_physical_vector_join_stream::clustered_search::read_crowded(
  std::vector<std::uint32_t>& crowded,
  std::vector<std::uint32_t>& unread,
  std::vector<std::uint32_t>& dropped)
{
  if (!row_cap_on()) {
    read_exact(unread);
    return;
  }
  if (!row_cap_adapts()) {
    settle_lowest_first(crowded, dropped);
    return;
  }
  ensure_half_caps();
  auto const paid = [&](std::uint32_t i) {
    return w.log.cap_paid[static_cast<std::size_t>(w.log.rows[i])] == 1;
  };
  std::vector<std::uint32_t> lowest, rest;
  for (auto const i : crowded) {
    (paid(i) ? lowest : rest).push_back(i);
  }
  unread.erase(std::remove_if(unread.begin(), unread.end(), paid), unread.end());
  read_exact(unread);
  if (!lowest.empty()) { settle_lowest_first(lowest, dropped); }
  rest.insert(rest.end(), lowest.begin(), lowest.end());
  crowded.swap(rest);
}

/// Bounds the log: every row holding more than @p most pairs (@p held counts them) has the FP32
/// rows of its pairs read and keeps its k nearest by (FP32 distance, corpus row). The pairs
/// dropped each have k pairs before them in that order, so none is among the row's k nearest
/// except as one of several tied at the k-th distance. Without this a group of rows within their
/// rounding error of each other (duplicates, padding) would stay in the log whole, for every
/// probe row near it.
void sirius_physical_vector_join_stream::clustered_search::settle_crowded_rows(
  std::vector<std::uint32_t>& held, std::size_t most)
{
  auto const k     = static_cast<std::size_t>(k_join);
  auto const total = w.log.rows.size();
  auto const lanes = vss::contender_log::lanes(total);
  std::vector<std::vector<std::uint32_t>> crowded_of(lanes), unread_of(lanes);
  vss::contender_log::over_ranges(
    total, lanes, [&](std::size_t first, std::size_t last, std::size_t t) {
      for (auto i = first; i < last; ++i) {
        if (held[static_cast<std::size_t>(w.log.rows[i])] <= most) { continue; }
        crowded_of[t].push_back(static_cast<std::uint32_t>(i));
        auto const v = logged_interval(i);
        if (v.lower != v.upper) { unread_of[t].push_back(static_cast<std::uint32_t>(i)); }
      }
    });
  std::vector<std::uint32_t> crowded, unread;
  std::size_t lane_bytes = 0;
  for (std::size_t t = 0; t < lanes; ++t) {
    lane_bytes += (crowded_of[t].capacity() + unread_of[t].capacity()) * sizeof(std::uint32_t);
    crowded.insert(crowded.end(), crowded_of[t].begin(), crowded_of[t].end());
    unread.insert(unread.end(), unread_of[t].begin(), unread_of[t].end());
    vss::free_storage(crowded_of[t]);
    vss::free_storage(unread_of[t]);
  }
  note_crowded_bytes(lane_bytes + (crowded.capacity() + unread.capacity()) * sizeof(std::uint32_t));
  if (crowded.empty()) { return; }
  std::vector<std::uint32_t> dropped;
  read_crowded(crowded, unread, dropped);
  vss::free_storage(unread);
  // The crowded pairs grouped by row, rows in order; each row's then sorted as below.
  auto const n = static_cast<std::size_t>(n_left);
  std::vector<std::uint32_t> start(n + 1, 0);
  for (auto const i : crowded) {
    ++start[static_cast<std::size_t>(w.log.rows[i]) + 1];
  }
  for (std::size_t r = 0; r < n; ++r) {
    start[r + 1] += start[r];
  }
  std::vector<std::uint32_t> grouped(crowded.size());
  {
    auto at = start;
    for (auto const i : crowded) {
      grouped[at[static_cast<std::size_t>(w.log.rows[i])]++] = i;
    }
  }
  std::vector<std::uint8_t> keep(total, 1);
  for (auto const i : dropped) {
    keep[i] = 0;
  }
  note_crowded_bytes((start.capacity() + grouped.capacity() + crowded.capacity()) *
                       sizeof(std::uint32_t) +
                     keep.capacity());
  vss::free_storage(crowded);
  std::vector<std::size_t> settled_of(lanes, 0);
  vss::contender_log::over_ranges(n,
                                  std::min(lanes, std::max<std::size_t>(1, n / 1024)),
                                  [&](std::size_t first, std::size_t last, std::size_t t) {
                                    for (auto r = first; r < last; ++r) {
                                      if (start[r + 1] == start[r]) { continue; }
                                      auto* const b = grouped.data() + start[r];
                                      auto* const e = grouped.data() + start[r + 1];
                                      std::sort(b, e, [&](std::uint32_t x, std::uint32_t y) {
                                        if (w.log.distances[x] != w.log.distances[y]) {
                                          return w.log.distances[x] < w.log.distances[y];
                                        }
                                        return w.log.ids[x] < w.log.ids[y];
                                      });
                                      for (auto* p = b; p != e; ++p) {
                                        // Each distance is now the FP32 one, whether its row was
                                        // read or equals its half copy.
                                        w.log.exact[*p] = 1;
                                        if (static_cast<std::size_t>(p - b) >= k) { keep[*p] = 0; }
                                      }
                                      held[r] =
                                        static_cast<std::uint32_t>(std::min<std::size_t>(e - b, k));
                                      ++settled_of[t];
                                    }
                                  });
  for (auto const s : settled_of) {
    w.log.rows_settled_early += static_cast<std::int64_t>(s);
  }
  w.log.compact(keep);
}

/// Finished blocks' logs kept for later blocks: SIRIUS_VSS_HALF_LOG_SPARES, by default as many
/// as probe blocks run at once, at most 4.
std::size_t sirius_physical_vector_join_stream::clustered_search::half_log_spares()
{
  if (auto const* v = vss::switch_value("SIRIUS_VSS_HALF_LOG_SPARES"); v != nullptr) {
    return static_cast<std::size_t>(std::strtoull(v, nullptr, 10));
  }
  return std::min<std::size_t>(4, scanned_block_tasks());
}

void sirius_physical_vector_join_stream::clustered_search::note_crowded_bytes(std::size_t bytes)
{
  raise_to(_op._half_host.crowded_peak, bytes);
}

/// Logs the merged candidates that may be among their row's k nearest: those the shared test
/// (vss::half_verdicts()) leaves open against the row's bound, its k-th upper end and its cap.
void sirius_physical_vector_join_stream::clustered_search::keep_half_contenders(
  rmm::device_uvector<float> const& to_half)
{
  auto const k = static_cast<std::size_t>(k_join);
  auto const n = static_cast<std::size_t>(n_left);
  // SIRIUS_VSS_HALF_LOG_PAIRS sets the limit itself (tests: a small one settles rows early).
  auto const forced_limit = [] {
    auto const* v = std::getenv("SIRIUS_VSS_HALF_LOG_PAIRS");
    return v != nullptr ? static_cast<std::size_t>(std::strtoull(v, nullptr, 10)) : std::size_t{0};
  }();
  auto const limit_pairs =
    forced_limit > 0 ? forced_limit : std::max<std::size_t>(std::size_t{1} << 22, 3 * k * n);
  w.log.limit_pairs = limit_pairs;
  // The merged candidates go to the log a part at a time, so the caps a part's crowded rows get
  // (settle_crowded_tail()) already hold the later parts' pairs on the device. Pairs are
  // addressed by 32-bit positions in the log: before a part that would pass that, the log is
  // pruned to at most k pairs a row.
  constexpr std::size_t most = std::numeric_limits<std::uint32_t>::max();
  auto const pending         = static_cast<std::size_t>(w.buffer.pending);
  rmm::device_uvector<std::uint8_t> verdict(std::min(kHalfLogPart, pending), stream, mr);
  for (std::size_t first = 0; first < pending; first += kHalfLogPart) {
    auto const m  = std::min(kHalfLogPart, pending - first);
    auto const h1 = std::chrono::steady_clock::now();
    vss::half_verdicts(to_half.data() + first,
                       w.buffer.candidates->ids.data() + first,
                       chunk_error_base,
                       chunk_error->data(),
                       w.buffer.candidates->rows.data() + first,
                       plan.half_probe ? s.probe.half_error->data() : nullptr,
                       static_cast<double>(vss::half_interval_widening(dim)),
                       vss::half_join_bound::per_row(
                         s.probe.bound->data(), w.half_cap_dev ? w.half_cap_dev->data() : nullptr),
                       false,
                       verdict.data(),
                       static_cast<std::int64_t>(m),
                       stream);
    CUDF_CUDA_TRY(cudaMemcpyAsync(w.buffer.candidates->distances.data() + first,
                                  to_half.data() + first,
                                  m * sizeof(float),
                                  cudaMemcpyDeviceToDevice,
                                  stream.get()));
    auto open       = vss::take_verdict(*w.buffer.candidates,
                                  static_cast<std::int64_t>(first),
                                  static_cast<std::int64_t>(m),
                                  verdict.data(),
                                  static_cast<std::uint8_t>(vss::half_tier::verdict::open),
                                  false,
                                  stream,
                                  mr);
    auto const take = open.rows.size();
    if (half_times()) {
      w.ht_log_select += since(h1);
      w.ht_log_kept += static_cast<std::int64_t>(take);
    }
    if (take == 0) { continue; }
    if (w.log.rows.size() + take > most && !w.log.rows.empty()) {
      prune_half_log(limit_pairs, true);
    }
    auto const held = w.log.rows.size();
    if (held + take > most) {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] the contender log of a block of " +
        std::to_string(n_left) +
        " probe rows holds more than 2^32 pairs at k a row; use "
        "smaller probe blocks or set SIRIUS_VSS_TIER_HALF=0");
    }
    auto const h2 = std::chrono::steady_clock::now();
    w.log.grow(held + take, limit_pairs, _op._settle_spares);
    w.log.rows.resize(held + take);
    w.log.ids.resize(held + take);
    w.log.distances.resize(held + take);
    w.log.exact.resize(held + take, 0);
    w.log.logged += static_cast<std::int64_t>(take);
    CUDF_CUDA_TRY(cudaMemcpyAsync(w.log.rows.data() + held,
                                  open.rows.data(),
                                  take * sizeof(std::int32_t),
                                  cudaMemcpyDeviceToHost,
                                  stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(w.log.ids.data() + held,
                                  open.ids.data(),
                                  take * sizeof(std::int64_t),
                                  cudaMemcpyDeviceToHost,
                                  stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(w.log.distances.data() + held,
                                  open.distances.data(),
                                  take * sizeof(float),
                                  cudaMemcpyDeviceToHost,
                                  stream.get()));
    stream.sync();
    if (half_times()) { w.ht_log_copy += since(h2); }
    settle_crowded_tail(held);
    prune_half_log(limit_pairs, false);
  }
}

/// SIRIUS_VSS_HALF_ROW_CAP=<c>: a row holding more than c k logged pairs after an append is
/// settled then (settle_crowded_tail()); 16 when unset, 0 turns the caps off.
std::size_t sirius_physical_vector_join_stream::clustered_search::row_cap_multiple() const
{
  auto const* v = vss::switch_value("SIRIUS_VSS_HALF_ROW_CAP");
  return v == nullptr ? 16 : static_cast<std::size_t>(std::strtoull(v, nullptr, 10));
}

/// Whether a row's settle at append that removes fewer pairs than it reads raises the row's
/// trigger (settle_crowded_tail()): unless SIRIUS_VSS_HALF_ROW_CAP is set, which settles every
/// row past c k pairs whatever it removes.
bool sirius_physical_vector_join_stream::clustered_search::row_cap_adapts()
{
  return vss::switch_value("SIRIUS_VSS_HALF_ROW_CAP") == nullptr;
}

void sirius_physical_vector_join_stream::clustered_search::ensure_half_caps()
{
  auto const n = static_cast<std::size_t>(n_left);
  if (w.log.held.size() != n) {
    w.log.held.assign(n, 0);
    w.log.cap.assign(n, std::numeric_limits<float>::infinity());
    w.log.cap_trigger.assign(n,
                             static_cast<std::uint32_t>(std::min<std::size_t>(
                               row_cap_multiple() * static_cast<std::size_t>(k_join),
                               std::numeric_limits<std::uint32_t>::max())));
    w.log.cap_paid.assign(n, 0);
    for (auto const r : w.log.rows) {
      ++w.log.held[static_cast<std::size_t>(r)];
    }
  }
}

/// Settles the probe rows of the logged pairs @p pairs as far as their k nearest go, reading as
/// few FP32 rows as it can. Per row, in order of interval lower ends, it reads the FP32 rows of
/// 2 k pairs, then of every pair whose lower end is under sqrt(D), with D the k-th smallest FP32
/// distance read, or the row's cap if that is smaller. D is the k-th distance of k distinct pairs
/// of the row (or the cap, which is), so the row's true k-th distance is at most D. Every pair
/// left unread has an FP32 distance of at least sqrt(D), and every pair read has one past it is
/// farther still: neither is strictly nearer than the row's k-th neighbour, so each can only tie,
/// and they go to @p dropped, except a pair already at its FP32 distance within D, which may be
/// one of the k that make D. The pairs read within D stay in @p pairs with their FP32 distances,
/// at least k a row when the row has k, so the pairs that make D stay in the log. D becomes the
/// row's cap, on the host and the device (keep_half_contenders()). With @p most_reads, a row
/// stops after reading that many pairs: the pairs past it whose lower ends are under sqrt(D) stay
/// in @p pairs unread. With @p yields, adds each settled row with the pairs it read and the pairs
/// it dropped.
void sirius_physical_vector_join_stream::clustered_search::settle_lowest_first(
  std::vector<std::uint32_t>& pairs,
  std::vector<std::uint32_t>& dropped,
  std::size_t most_reads,
  std::vector<row_yield>* yields)
{
  ensure_half_caps();
  auto const k = static_cast<std::size_t>(k_join);
  std::vector<double> lower_of(pairs.size());
  {
    std::vector<std::size_t> order(pairs.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::vector<double> lower(pairs.size());
    for (std::size_t p = 0; p < pairs.size(); ++p) {
      lower[p] = logged_interval(pairs[p]).lower;
    }
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      auto const ra = w.log.rows[pairs[a]], rb = w.log.rows[pairs[b]];
      if (ra != rb) { return ra < rb; }
      if (lower[a] != lower[b]) { return lower[a] < lower[b]; }
      return w.log.ids[pairs[a]] < w.log.ids[pairs[b]];
    });
    std::vector<std::uint32_t> sorted(pairs.size());
    for (std::size_t p = 0; p < order.size(); ++p) {
      sorted[p]   = pairs[order[p]];
      lower_of[p] = lower[order[p]];
    }
    pairs.swap(sorted);
  }
  struct row_run {
    std::size_t begin, next, end, round;
    float reach;
    bool done;
    std::size_t read;
  };
  std::vector<row_run> runs;
  for (std::size_t g = 0; g < pairs.size();) {
    auto e = g;
    while (e < pairs.size() && w.log.rows[pairs[e]] == w.log.rows[pairs[g]]) {
      ++e;
    }
    runs.push_back(
      {g, g, e, 2 * k, w.log.cap[static_cast<std::size_t>(w.log.rows[pairs[g]])], false, 0});
    g = e;
  }
  std::vector<std::uint32_t> to_read;
  std::vector<float> exact;
  for (bool active = !runs.empty(); active;) {
    to_read.clear();
    for (auto& run : runs) {
      if (run.done) { continue; }
      // The first round reads 2 k pairs; the second every pair whose lower end is under sqrt(D).
      auto const room = run.begin + std::min(run.end - run.begin, std::max(most_reads, k));
      auto until      = std::min(room, run.next + run.round);
      if (run.next > run.begin) {
        auto const reach = std::sqrt(static_cast<double>(run.reach));
        until            = run.next;
        while (until < room && lower_of[until] < reach) {
          ++until;
        }
      }
      for (auto p = run.next; p < until; ++p) {
        auto const v = logged_interval(pairs[p]);
        if (v.lower != v.upper) {
          to_read.push_back(pairs[p]);
          ++run.read;
        }
      }
      run.next = until;
    }
    w.log.cap_read += static_cast<std::int64_t>(to_read.size());
    if (!to_read.empty()) { read_exact(to_read); }
    active = false;
    for (auto& run : runs) {
      if (run.done) { continue; }
      if (run.next - run.begin >= k) {
        exact.clear();
        for (auto p = run.begin; p < run.next; ++p) {
          exact.push_back(w.log.distances[pairs[p]]);
        }
        std::nth_element(
          exact.begin(), exact.begin() + static_cast<std::ptrdiff_t>(k - 1), exact.end());
        run.reach = std::min(run.reach, exact[k - 1]);
      }
      run.done = run.next == run.end || run.next - run.begin >= std::max(most_reads, k) ||
                 lower_of[run.next] >= std::sqrt(static_cast<double>(run.reach)) || run.round == 0;
      run.round = 0;
      active    = active || !run.done;
    }
  }
  std::vector<std::uint32_t> kept;
  std::vector<std::int32_t> changed_rows;
  std::vector<float> changed_caps;
  for (auto const& run : runs) {
    auto const dropped_before = dropped.size();
    for (auto p = run.begin; p < run.next; ++p) {
      auto const i = pairs[p];
      // Each distance is now the FP32 one, whether its row was read or equals its half copy.
      w.log.exact[i] = 1;
      if (w.log.distances[i] > run.reach) {
        dropped.push_back(i);
      } else {
        kept.push_back(i);
      }
    }
    // A pair already at its FP32 distance and within D stays: it may be one of the k that make D.
    auto const reach = std::sqrt(static_cast<double>(run.reach));
    for (auto p = run.next; p < run.end; ++p) {
      auto const v = logged_interval(pairs[p]);
      if (lower_of[p] >= reach && !(v.lower == v.upper && w.log.distances[pairs[p]] <= run.reach)) {
        dropped.push_back(pairs[p]);
      } else {
        if (v.lower == v.upper) { w.log.exact[pairs[p]] = 1; }
        kept.push_back(pairs[p]);
      }
    }
    auto const row = static_cast<std::size_t>(w.log.rows[pairs[run.begin]]);
    if (yields != nullptr) { yields->push_back({row, run.read, dropped.size() - dropped_before}); }
    if (run.reach < w.log.cap[row]) {
      w.log.cap[row] = run.reach;
      changed_rows.push_back(static_cast<std::int32_t>(row));
      changed_caps.push_back(run.reach);
    }
  }
  w.log.cap_rows += static_cast<std::int64_t>(runs.size());
  pairs.swap(kept);
  if (changed_rows.empty()) { return; }
  auto const n = static_cast<std::size_t>(n_left);
  if (!w.half_cap_dev) {
    w.half_cap_dev.emplace(n, stream, mr);
    std::vector<float> none(n, std::numeric_limits<float>::infinity());
    CUDF_CUDA_TRY(cudaMemcpyAsync(w.half_cap_dev->data(),
                                  none.data(),
                                  n * sizeof(float),
                                  cudaMemcpyHostToDevice,
                                  stream.get()));
    stream.sync();
  }
  rmm::device_uvector<std::int32_t> at(changed_rows.size(), stream, mr);
  rmm::device_uvector<float> values(changed_caps.size(), stream, mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(at.data(),
                                changed_rows.data(),
                                changed_rows.size() * sizeof(std::int32_t),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  CUDF_CUDA_TRY(cudaMemcpyAsync(values.data(),
                                changed_caps.data(),
                                changed_caps.size() * sizeof(float),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  vss::scatter_floats(
    w.half_cap_dev->data(), at.data(), values.data(), static_cast<std::int64_t>(at.size()), stream);
  stream.sync();
}

/// After an append of the log's pairs from @p from on (row_cap_on()): the new pairs of each
/// probe row then holding more than its trigger (row_cap_multiple() k pairs at first) are
/// settled (settle_lowest_first()), so the row keeps about k of them and the device keeps no
/// later pair that can only tie its cap. A group of g exact duplicates then logs a bounded number
/// of pairs a row instead of g. A row whose pairs lie within their rounding errors of each other
/// without being equal gains little: the settle reads most of what it settles and drops few. So
/// a settle that drops fewer pairs than it reads doubles the row's trigger over what the row then
/// holds (row_cap_adapts()), and such a row is settled again only as its log doubles: its reads
/// at append stay within a few rounds of 4 k, where the final settle reads its open pairs once.
/// The log's crowded settles read such a row's pairs whole as well (read_crowded()).
void sirius_physical_vector_join_stream::clustered_search::settle_crowded_tail(std::size_t from)
{
  auto const multiple = row_cap_multiple();
  if (multiple == 0) { return; }
  auto const t0    = std::chrono::steady_clock::now();
  auto const total = w.log.rows.size();
  auto const k     = static_cast<std::size_t>(k_join);
  ensure_half_caps();
  for (auto i = from; i < total; ++i) {
    ++w.log.held[static_cast<std::size_t>(w.log.rows[i])];
  }
  std::vector<std::uint32_t> tail;
  for (auto i = from; i < total; ++i) {
    auto const row = static_cast<std::size_t>(w.log.rows[i]);
    if (w.log.held[row] > w.log.cap_trigger[row]) { tail.push_back(static_cast<std::uint32_t>(i)); }
  }
  if (tail.empty()) { return; }
  std::vector<std::uint32_t> dropped;
  std::vector<row_yield> yields;
  settle_lowest_first(tail, dropped, 4 * k, &yields);
  if (!dropped.empty()) {
    std::vector<std::uint8_t> keep(total - from, 1);
    for (auto const i : dropped) {
      keep[i - from] = 0;
      --w.log.held[static_cast<std::size_t>(w.log.rows[i])];
    }
    auto to = from;
    for (auto i = from; i < total; ++i) {
      if (keep[i - from] == 0) { continue; }
      w.log.rows[to]      = w.log.rows[i];
      w.log.ids[to]       = w.log.ids[i];
      w.log.distances[to] = w.log.distances[i];
      w.log.exact[to]     = w.log.exact[i];
      ++to;
    }
    w.log.rows.resize(to);
    w.log.ids.resize(to);
    w.log.distances.resize(to);
    w.log.exact.resize(to);
    w.log.cap_dropped += static_cast<std::int64_t>(dropped.size());
  }
  if (row_cap_adapts()) {
    for (auto const& y : yields) {
      w.log.cap_paid[y.row] = y.dropped >= y.read ? 1 : 2;
      if (y.dropped >= y.read) { continue; }
      auto const raised = std::max<std::size_t>(multiple * k, 2 * std::size_t{w.log.held[y.row]});
      w.log.cap_trigger[y.row] = static_cast<std::uint32_t>(
        std::min<std::size_t>(raised, std::numeric_limits<std::uint32_t>::max()));
      ++w.log.cap_backoffs;
    }
  }
  w.log.cap_seconds += since(t0);
}

/// Holds the log to @p limit_pairs pairs; @p force prunes below that too and settles every row
/// holding more than k, which leaves at most k a row.
void sirius_physical_vector_join_stream::clustered_search::prune_half_log(std::size_t limit_pairs,
                                                                          bool force)
{
  auto const k  = static_cast<std::size_t>(k_join);
  auto const n  = static_cast<std::size_t>(n_left);
  auto const h2 = std::chrono::steady_clock::now();
  struct prune_time {
    bool on;
    double& sum;
    std::chrono::steady_clock::time_point t;
    ~prune_time()
    {
      if (on) {
        sum += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
      }
    }
  } prune_timer{half_times(), w.ht_log_prune, h2};
  // The log is held to 3 k pairs a probe row. Past that: the bounds only fall, so pairs logged
  // under an earlier, looser one go; then a row still holding more than 2 k is settled to k
  // (settle_crowded_rows()), and if that leaves more than half the limit, every row holding
  // more than k is, which leaves at most k a row.
  if (!force && w.log.rows.size() < limit_pairs) { return; }
  raise_to(_op._half_host.log_largest, w.log.bytes());
  if (vss::contender_log::checks_on()) { w.log.check_pairs_once(); }
  std::vector<float> bound(n);
  CUDF_CUDA_TRY(cudaMemcpyAsync(bound.data(),
                                s.probe.bound->data(),
                                bound.size() * sizeof(float),
                                cudaMemcpyDeviceToHost,
                                stream.get()));
  stream.sync();
  std::vector<std::uint32_t> per_row(n, 0);
  std::vector<std::uint8_t> keep(w.log.rows.size(), 0);
  auto const lanes = vss::contender_log::lanes(keep.size());
  vss::contender_log::over_ranges(
    keep.size(), lanes, [&](std::size_t first, std::size_t last, std::size_t) {
      for (auto i = first; i < last; ++i) {
        auto const row = static_cast<std::size_t>(w.log.rows[i]);
        // Compared as distances: a root squared need not round back to what it was taken of.
        keep[i] = logged_interval(i).lower <= std::sqrt(static_cast<double>(bound[row])) ? 1 : 0;
      }
    });
  for (std::size_t i = 0; i < keep.size(); ++i) {
    per_row[static_cast<std::size_t>(w.log.rows[i])] += keep[i];
  }
  w.log.compact(keep);
  ++w.log.prunes;
  auto const c0 = std::chrono::steady_clock::now();
  settle_crowded_rows(per_row, 2 * k);
  if (force || w.log.rows.size() > limit_pairs / 2) { settle_crowded_rows(per_row, k); }
  w.log.recount_held();
  if (half_times()) { w.ht_log_crowded += since(c0); }
}

/// SIRIUS_VSS_TEST_BLOCK_OOM_ROWS=<rows> (tests only): every attempt at a probe block of more
/// rows runs out of memory once its search is done, as one whose answer does not fit would.
/// SIRIUS_VSS_TEST_BLOCK_OOM_PARTIAL=1 (tests only): a block's first attempt does, if it holds
/// less than all the device it could be given.
void sirius_physical_vector_join_stream::clustered_search::test_block_out_of_memory() const
{
  auto const* v    = std::getenv("SIRIUS_VSS_TEST_BLOCK_OOM_ROWS");
  auto const limit = v != nullptr ? std::atoll(v) : 0LL;
  if (limit > 0 && block != nullptr && block->rows > limit) {
    throw rmm::out_of_memory("probe block test: out of memory after the block's search");
  }
  auto const* partial = std::getenv("SIRIUS_VSS_TEST_BLOCK_OOM_PARTIAL");
  if (partial != nullptr && std::string_view{partial} == "1" && block != nullptr &&
      !tl_block_whole_device && block->ooms == 0) {
    throw rmm::out_of_memory("probe block test: out of memory short of the whole device");
  }
}

void sirius_physical_vector_join_stream::clustered_search::append_radius_pairs(
  vss::radius_pairs& kept)
{
  if (kept.rows.size() == 0) { return; }
  auto const pairs = static_cast<std::int64_t>(kept.rows.size());
  if (!count_only) {
    found.left.push_back(std::make_unique<cudf::column>(
      std::move(kept.rows), cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED), 0));
    found.neighbors.push_back(std::make_unique<cudf::column>(
      std::move(kept.ids), cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED), 0));
    found.distances.push_back(std::make_unique<cudf::column>(
      std::move(kept.distances), cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED), 0));
  }
  note_radius_part(pairs);
}

/// kHalfRadiusLogPairs, or SIRIUS_VSS_HALF_RADIUS_LOG_PAIRS (tests: a small log settles often).
std::size_t sirius_physical_vector_join_stream::clustered_search::read_half_radius_log_pairs()
{
  auto const* v = std::getenv("SIRIUS_VSS_HALF_RADIUS_LOG_PAIRS");
  return v != nullptr ? std::max<std::size_t>(2, std::strtoull(v, nullptr, 10))
                      : kHalfRadiusLogPairs;
}

/// A radius join's candidates over a corpus of half-rounded rows, re-scored against the half
/// copies: each pair is in, out or open by its interval against the radius
/// (vss::half_verdicts()). The in pairs join the answer, reporting the distance to the
/// corpus row's half copy (from the probe row's half copy with half_probe), and the open ones
/// are logged for settle_half_radius(). With SIRIUS_VSS_HALF_EXACT_DISTANCES=1 and the distance
/// read, every pair the rounding touched is open, so each reported distance is the FP32 one.
void sirius_physical_vector_join_stream::clustered_search::half_radius_flush()
{
  if (!chunk_error) {
    throw std::logic_error(
      "[sirius_physical_vector_join_stream] candidates over half-rounded rows outlived "
      "their chunk");
  }
  auto const n               = w.buffer.pending;
  bool const exact_distances = [] {
    auto const* v = std::getenv("SIRIUS_VSS_HALF_EXACT_DISTANCES");
    return v != nullptr && std::string_view{v} == "1";
  }();
  auto const piece = std::min<std::int64_t>(n, kHalfRadiusFlushPiece);
  rmm::device_uvector<std::uint8_t> verdict(static_cast<std::size_t>(piece), stream, mr);
  for (std::int64_t first = 0; first < n; first += piece) {
    auto const count = std::min(piece, n - first);
    vss::half_verdicts(w.buffer.candidates->distances.data() + first,
                       w.buffer.candidates->ids.data() + first,
                       chunk_error_base,
                       chunk_error->data(),
                       plan.half_probe ? w.buffer.candidates->rows.data() + first : nullptr,
                       plan.half_probe ? s.probe.half_error->data() : nullptr,
                       static_cast<double>(vss::half_interval_widening(dim)),
                       vss::half_join_bound::radius(plan.search_radius),
                       exact_distances && !count_only && _request.score_read,
                       verdict.data(),
                       count,
                       stream);
    auto in = vss::take_verdict(*w.buffer.candidates,
                                first,
                                count,
                                verdict.data(),
                                static_cast<std::uint8_t>(vss::half_tier::verdict::in),
                                plan.sqrt_at_end,
                                stream,
                                mr);
    w.half_radius_in += static_cast<std::int64_t>(in.rows.size());
    append_radius_pairs(in);
    auto open    = vss::take_verdict(*w.buffer.candidates,
                                  first,
                                  count,
                                  verdict.data(),
                                  static_cast<std::uint8_t>(vss::half_tier::verdict::open),
                                  false,
                                  stream,
                                  mr);
    auto const m = open.rows.size();
    if (m == 0) { continue; }
    auto const at = w.log.rows.size();
    w.log.rows.resize(at + m);
    w.log.ids.resize(at + m);
    w.log.distances.resize(at + m);
    w.log.exact.resize(at + m, 0);
    CUDF_CUDA_TRY(cudaMemcpyAsync(w.log.rows.data() + at,
                                  open.rows.data(),
                                  m * sizeof(std::int32_t),
                                  cudaMemcpyDeviceToHost,
                                  stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(w.log.ids.data() + at,
                                  open.ids.data(),
                                  m * sizeof(std::int64_t),
                                  cudaMemcpyDeviceToHost,
                                  stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(w.log.distances.data() + at,
                                  open.distances.data(),
                                  m * sizeof(float),
                                  cudaMemcpyDeviceToHost,
                                  stream.get()));
    stream.sync();
    w.log.logged += static_cast<std::int64_t>(m);
    if (settle_off_walk()) {
      if (w.log.rows.size() >= log_pairs / 2) { start_settle_off_walk(); }
    } else if (w.log.rows.size() >= log_pairs) {
      settle_half_radius(false);
    }
  }
  w.half_radius_candidates += n;
}

/// Settles a radius join's logged open pairs: each one's FP32 corpus row is read (read_exact()),
/// its distance computed against the probe row's FP32 row by the kernel every re-score uses,
/// and the pair kept when the FP32 answer's own test keeps it. Runs whenever the log reaches
/// kHalfRadiusLogPairs pairs and, with @p last, at the end of the block's sweep, while its
/// probe rows are held.
void sirius_physical_vector_join_stream::clustered_search::settle_half_radius(bool last)
{
  nvtx_scoped_range const range{"vj settle"};
  finish_settle_off_walk();
  auto const total = w.log.rows.size();
  if (total > 0) {
    auto const from = std::chrono::steady_clock::now();
    std::vector<std::uint32_t> pairs(total);
    std::iota(pairs.begin(), pairs.end(), 0u);
    read_exact(pairs);
    std::vector<std::int32_t> rows;
    std::vector<std::int64_t> ids;
    std::vector<float> dist;
    select_settled(w.log.vectors(), rows, ids, dist);
    w.log.rows.clear();
    w.log.ids.clear();
    w.log.distances.clear();
    w.log.exact.clear();
    append_settled(rows, ids, dist);
    w.half_radius_seconds += since(from);
  }
  if (!last) { return; }
  report_half_radius();
  vss::free_storage(w.log.rows);
  vss::free_storage(w.log.ids);
  vss::free_storage(w.log.distances);
  vss::free_storage(w.log.exact);
}

/// The settled pairs of @p log within the radius, with the distances the answer reports.
void sirius_physical_vector_join_stream::clustered_search::select_settled(
  vss::log_vectors log,
  std::vector<std::int32_t>& rows,
  std::vector<std::int64_t>& ids,
  std::vector<float>& dist) const
{
  for (std::size_t i = 0; i < log.rows.size(); ++i) {
    auto const d = log.distances[i];
    if (!vss::half_tier::within_radius(d, plan.search_radius)) { continue; }
    rows.push_back(log.rows[i]);
    ids.push_back(log.ids[i]);
    dist.push_back(plan.sqrt_at_end ? std::sqrt(std::max(d, 0.f)) : d);
  }
}

/// Adds one settle's kept pairs to the task's answer, on the task's stream.
void sirius_physical_vector_join_stream::clustered_search::append_settled(
  std::vector<std::int32_t> const& rows,
  std::vector<std::int64_t> const& ids,
  std::vector<float> const& dist)
{
  ++w.half_radius_settles;
  w.half_radius_kept += static_cast<std::int64_t>(rows.size());
  if (!rows.empty()) {
    vss::radius_pairs kept{rmm::device_uvector<std::int32_t>(rows.size(), stream, mr),
                           rmm::device_uvector<std::int64_t>(ids.size(), stream, mr),
                           rmm::device_uvector<float>(dist.size(), stream, mr)};
    CUDF_CUDA_TRY(cudaMemcpyAsync(kept.rows.data(),
                                  rows.data(),
                                  rows.size() * sizeof(std::int32_t),
                                  cudaMemcpyHostToDevice,
                                  stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(kept.ids.data(),
                                  ids.data(),
                                  ids.size() * sizeof(std::int64_t),
                                  cudaMemcpyHostToDevice,
                                  stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(kept.distances.data(),
                                  dist.data(),
                                  dist.size() * sizeof(float),
                                  cudaMemcpyHostToDevice,
                                  stream.get()));
    stream.sync();
    append_radius_pairs(kept);
  }
}

/// A pair task's full logs are settled off its thread while its walk goes on when their FP32
/// rows come from the stored table and its probe rows are on the device: the settle then reads
/// and scores without allocating, and nothing it touches is the walk's.
bool sirius_physical_vector_join_stream::clustered_search::settle_off_walk() const
{
  return off_walk_switch && radius_join && pair_step != nullptr && !st.probe_rows_on_host &&
         _op._half_table != nullptr && _op._half_position_column.has_value();
}

/// Hands the full log to the settling thread and goes on with an empty one, after the settle
/// before it has finished and its pairs have joined the answer. Each log is half the inline
/// settle's, so the two together hold what one held.
void sirius_physical_vector_join_stream::clustered_search::start_settle_off_walk()
{
  finish_settle_off_walk();
  auto const row_floats = static_cast<std::size_t>(dim);
  settle_off.make_buffers(settle_piece_rows() * row_floats,
                          settle_piece_pairs(),
                          _op._route_column ? settle_piece_rows() * row_floats : 0,
                          stream,
                          mr);
  if (_op._route_column && settle_probe_rows.empty()) { settle_probe_rows = block_corpus_rows(); }
  auto& job = settle_off.the_job();
  std::swap(job.rows, w.log.rows);
  std::swap(job.ids, w.log.ids);
  std::swap(job.distances, w.log.distances);
  std::swap(job.exact, w.log.exact);
  job.read_inline = false;
  settle_off.start([this] { run_settle_off_walk(); });
}

/// On the settling thread: the job's log settled into its kept pairs, unless a row of it is not
/// in the stored table (then the pair thread settles it at the join).
void sirius_physical_vector_join_stream::clustered_search::run_settle_off_walk()
{
  nvtx_scoped_range const range{"vj settle off walk"};
  auto& job         = settle_off.the_job();
  auto const from   = std::chrono::steady_clock::now();
  auto const reader = _op.fp32_rows();
  auto const table  = [&](std::int64_t id) {
    return vss::table_rows::is_table_locator(reader.place(id));
  };
  for (std::size_t i = 0; i < job.rows.size(); ++i) {
    if (!table(job.ids[i]) ||
        (_op._route_column && !table(settle_probe_rows[static_cast<std::size_t>(job.rows[i])]))) {
      job.read_inline = true;
      return;
    }
  }
  std::vector<std::uint32_t> pairs(job.rows.size());
  std::iota(pairs.begin(), pairs.end(), 0u);
  vss::log_vectors const log{job.rows, job.ids, job.distances, job.exact};
  read_exact_on(pairs, log, settle_off.stream(), &settle_off.buffers());
  select_settled(log, job.kept_rows, job.kept_ids, job.kept_distances);
  job.seconds = since(from);
}

/// On the pair thread: waits for the settle in flight, rethrowing its error, and adds its pairs
/// to the answer.
void sirius_physical_vector_join_stream::clustered_search::finish_settle_off_walk()
{
  auto const w0     = std::chrono::steady_clock::now();
  bool const waited = settle_off.wait();
  if (half_times()) { w.reads.off_walk_wait_seconds += since(w0); }
  if (!waited) { return; }
  auto& job = settle_off.the_job();
  if (job.read_inline) {
    auto const from = std::chrono::steady_clock::now();
    std::vector<std::uint32_t> pairs(job.rows.size());
    std::iota(pairs.begin(), pairs.end(), 0u);
    vss::log_vectors const log{job.rows, job.ids, job.distances, job.exact};
    read_exact_on(pairs, log, stream, nullptr);
    select_settled(log, job.kept_rows, job.kept_ids, job.kept_distances);
    job.seconds = since(from);
  }
  append_settled(job.kept_rows, job.kept_ids, job.kept_distances);
  w.half_radius_seconds += job.seconds;
  ++w.half_radius_off_walk;
  job.rows.clear();
  job.ids.clear();
  job.distances.clear();
  job.exact.clear();
  job.kept_rows.clear();
  job.kept_ids.clear();
  job.kept_distances.clear();
  job.seconds = 0;
}

/// A pair task starts from the open pairs its block's earlier tasks logged and left unsettled.
/// A copy: the block's log stays as it was for a retry of this task.
void sirius_physical_vector_join_stream::clustered_search::take_open_pairs()
{
  auto const& open = st.carried_open;
  w.log.rows       = open.rows;
  w.log.ids        = open.ids;
  w.log.distances  = open.distances;
  w.log.exact      = open.exact;
}

/// Turns the accumulator of upper ends and the logged pairs into each row's k nearest by FP32
/// distance to the corpus rows themselves, of which the search has only read half-rounded copies.
///
/// For row r let U be its k-th smallest upper end (the accumulator's last entry): k pairs lie
/// within U, so r's k-th FP32 distance does too. Every pair whose FP32 distance is within U has
/// its lower end within U, passed the filter under a bound no smaller than U, and is in the log
/// (or was dropped from it behind k nearer pairs, settle_crowded_rows()).
/// The CONTENDERS are the logged pairs with lower end <= U; any other pair is farther than U
/// and so strictly past the k-th. Then:
///  - exactly k contenders (or fewer, a row with fewer than k candidates): they are the answer;
///  - otherwise a contender is IN when fewer than k other contenders have a lower end within its
///    upper end, since then at most k - 1 pairs can be as near as it. The rest are OPEN: the
///    FP32 row of each is read (one row, from wherever its batch is) and its distance computed
///    by the kernel every re-score uses, against the same probe row. The answer is the IN pairs
///    and the nearest of the OPEN ones by those distances, up to k.
/// A contender whose distance is already that one (its corpus row equals its half copy, and
/// with half_probe its probe row does too) is not read.
///
/// The distance reported is the FP32 one for a pair that was read and, for one that was not,
/// the distance to the half-rounded corpus row (with half_probe, between the two rows' half
/// copies): within the corpus row's rounding error of the FP32 one, in distances (plus the probe
/// row's with half_probe), so a row's distances, and its neighbours' order by them, can differ
/// by that much from a join over the FP32 rows; the set of neighbours does not, up to ties at
/// the k-th distance. SIRIUS_VSS_HALF_EXACT_DISTANCES=1 reads the FP32 row of every reported pair
/// instead, up to k single-row reads a probe row. Runs while the block's probe rows are held.
void sirius_physical_vector_join_stream::clustered_search::settle_half_intervals()
{
  auto const from = std::chrono::steady_clock::now();
  auto const n    = static_cast<std::size_t>(n_left);
  auto const k    = static_cast<std::size_t>(k_join);
  // Read per block, not once per process: a test sets it for some joins only.
  bool const exact_distances = [] {
    auto const* v = std::getenv("SIRIUS_VSS_HALF_EXACT_DISTANCES");
    return v != nullptr && std::string_view{v} == "1";
  }();
  std::vector<float> acc_d(n * k);
  std::vector<std::int64_t> acc_n(n * k);
  CUDF_CUDA_TRY(cudaMemcpyAsync(acc_d.data(),
                                st.acc_distances->view().data<float>(),
                                acc_d.size() * sizeof(float),
                                cudaMemcpyDeviceToHost,
                                stream.get()));
  CUDF_CUDA_TRY(cudaMemcpyAsync(acc_n.data(),
                                st.acc_neighbors->view().data<std::int64_t>(),
                                acc_n.size() * sizeof(std::int64_t),
                                cudaMemcpyDeviceToHost,
                                stream.get()));
  stream.sync();
  if (vss::contender_log::checks_on()) { w.log.check_pairs_once(); }
  auto& rows       = w.log.rows;
  auto& ids        = w.log.ids;
  auto& dist       = w.log.distances;
  auto const total = rows.size();
  // The log in row order.
  std::vector<std::size_t> row_begin(n + 1, 0);
  for (auto const r : rows) {
    ++row_begin[static_cast<std::size_t>(r) + 1];
  }
  for (std::size_t r = 0; r < n; ++r) {
    row_begin[r + 1] += row_begin[r];
  }
  std::vector<std::uint32_t> order(total);
  {
    auto at = row_begin;
    for (std::size_t i = 0; i < total; ++i) {
      order[at[static_cast<std::size_t>(rows[i])]++] = static_cast<std::uint32_t>(i);
    }
  }
  enum : std::uint8_t { kOut, kIn, kOpen, kOpenExact };
  std::vector<std::uint8_t> state(total, kOut);

  // Host work only: no thread here touches the device.
  auto const n_threads = std::clamp<std::size_t>(vss::usable_cpus(), 1, 64);
  auto const over_rows = [&](auto const& body) {
    vss::run_lanes(n_threads,
                   [&](std::size_t t) { body(n * t / n_threads, n * (t + 1) / n_threads, t); });
  };

  std::vector<std::vector<std::uint32_t>> open_of(n_threads);
  std::vector<std::size_t> contenders_of(n_threads, 0), open_rows_of(n_threads, 0);
  over_rows([&](std::size_t first, std::size_t last, std::size_t t) {
    std::vector<std::uint32_t> members;
    std::vector<half_interval> intervals;
    std::vector<double> lowers;
    for (auto r = first; r < last; ++r) {
      // Compared as distances: a root squared need not round back to what it was taken of.
      auto const within = std::sqrt(static_cast<double>(acc_d[r * k + k - 1]));
      members.clear();
      intervals.clear();
      lowers.clear();
      for (auto x = row_begin[r]; x < row_begin[r + 1]; ++x) {
        auto const i = order[x];
        auto const v = logged_interval(i);
        if (v.lower <= within) {
          members.push_back(i);
          intervals.push_back(v);
          lowers.push_back(v.lower);
        }
      }
      contenders_of[t] += members.size();
      bool const settled = members.size() <= k;
      std::sort(lowers.begin(), lowers.end());
      bool open_row = false;
      for (std::size_t m = 0; m < members.size(); ++m) {
        auto const i     = members[m];
        bool const exact = intervals[m].lower == intervals[m].upper;
        // Its own lower end is among those counted.
        bool const in =
          settled || static_cast<std::size_t>(
                       std::upper_bound(lowers.begin(), lowers.end(), intervals[m].upper) -
                       lowers.begin()) <= k;
        if (in && (exact || !exact_distances)) {
          state[i] = kIn;
        } else if (exact) {
          state[i] = kOpenExact;
          open_row = open_row || !in;
        } else {
          state[i] = kOpen;
          open_of[t].push_back(i);
          open_row = open_row || !in;
        }
      }
      open_rows_of[t] += open_row ? 1 : 0;
    }
  });
  std::vector<std::uint32_t> open;
  std::size_t contenders = 0, open_rows = 0;
  for (std::size_t t = 0; t < n_threads; ++t) {
    open.insert(open.end(), open_of[t].begin(), open_of[t].end());
    contenders += contenders_of[t];
    open_rows += open_rows_of[t];
  }
  if (half_times()) { w.ht_classify += since(from); }
  auto const read_before = w.reads.pairs;
  read_exact(open);
  auto const f0 = std::chrono::steady_clock::now();
  for (auto const i : open) {
    state[i] = kOpenExact;
  }

  std::atomic<bool> inconsistent{false};
  over_rows([&](std::size_t first, std::size_t last, std::size_t) {
    using scored = std::pair<float, std::int64_t>;
    std::vector<scored> in, opened;
    for (auto r = first; r < last; ++r) {
      in.clear();
      opened.clear();
      for (auto x = row_begin[r]; x < row_begin[r + 1]; ++x) {
        auto const i = order[x];
        if (state[i] == kIn) {
          in.emplace_back(dist[i], ids[i]);
        } else if (state[i] == kOpenExact) {
          opened.emplace_back(dist[i], ids[i]);
        }
      }
      if (in.size() > k) {
        inconsistent = true;
        continue;
      }
      auto const take = std::min(k - in.size(), opened.size());
      std::partial_sort(
        opened.begin(), opened.begin() + static_cast<std::ptrdiff_t>(take), opened.end());
      in.insert(in.end(), opened.begin(), opened.begin() + static_cast<std::ptrdiff_t>(take));
      std::sort(in.begin(), in.end());
      for (std::size_t c = 0; c < k; ++c) {
        acc_d[r * k + c] = c < in.size() ? in[c].first : std::numeric_limits<float>::infinity();
        acc_n[r * k + c] = c < in.size() ? in[c].second : std::int64_t{-1};
      }
    }
  });
  if (inconsistent) {
    throw std::logic_error(
      "[sirius_physical_vector_join_stream] more than k pairs were certain to be among a row's "
      "k nearest");
  }
  if (half_times()) {
    w.ht_final += since(f0);
    std::fprintf(stderr,
                 "[vecjoin-phase] half times: merge %.3f s over %lld flushes; log select %.3f s, "
                 "copy %.3f s (%lld pairs kept), prune %.3f s (crowded %.3f s); settle classify "
                 "%.3f s, reads %.3f s, probe rows %.3f s (%lld rows in %lld pieces), kernel "
                 "%.3f s, final %.3f s\n",
                 w.ht_merge,
                 static_cast<long long>(w.ht_flushes),
                 w.ht_log_select,
                 w.ht_log_copy,
                 static_cast<long long>(w.ht_log_kept),
                 w.ht_log_prune,
                 w.ht_log_crowded,
                 w.ht_classify,
                 w.reads.seconds,
                 w.reads.probe_seconds,
                 static_cast<long long>(w.reads.probe_rows_moved),
                 static_cast<long long>(w.reads.pieces),
                 w.reads.kernel_seconds,
                 w.ht_final);
    report_settle_steps();
  }
  CUDF_CUDA_TRY(cudaMemcpyAsync(st.acc_distances->mutable_view().data<float>(),
                                acc_d.data(),
                                acc_d.size() * sizeof(float),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  CUDF_CUDA_TRY(cudaMemcpyAsync(st.acc_neighbors->mutable_view().data<std::int64_t>(),
                                acc_n.data(),
                                acc_n.size() * sizeof(std::int64_t),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  stream.sync();
  if (dbg) {
    std::fprintf(
      stderr,
      "[vecjoin-phase] half intervals: %lld pairs logged, %zu held at the end, %.2f contenders "
      "a row, %zu rows left open, %lld pairs read at the end and %lld before (%lld rows settled "
      "early in %lld prunes), %lld FP32 corpus rows read in %.3f s (%lld from the table in "
      "%.3f s), %lld FP32 probe rows read; settled in %.3f s; capped at append: %lld rows, "
      "%lld pairs read, %lld dropped, %.3f s, %lld rows backed off\n",
      static_cast<long long>(w.log.logged),
      total,
      n == 0 ? 0.0 : static_cast<double>(contenders) / static_cast<double>(n),
      open_rows,
      static_cast<long long>(w.reads.pairs - read_before),
      static_cast<long long>(read_before),
      static_cast<long long>(w.log.rows_settled_early),
      static_cast<long long>(w.log.prunes),
      static_cast<long long>(w.reads.rows),
      w.reads.seconds,
      static_cast<long long>(w.reads.table_rows),
      w.reads.table_seconds,
      static_cast<long long>(w.reads.probe_rows),
      std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count(),
      static_cast<long long>(w.log.cap_rows),
      static_cast<long long>(w.log.cap_read),
      static_cast<long long>(w.log.cap_dropped),
      w.log.cap_seconds,
      static_cast<long long>(w.log.cap_backoffs));
    report_row_cache();
    if (_op._half_table != nullptr) {
      std::fprintf(
        stderr, "[vecjoin-phase] table rows so far: %s\n", _op._half_table->stats().c_str());
    }
  }
  release_half_log();
}

/// A k-NN block past its walk: what only the walk reads goes, and the block gives the next
/// block's walk its place while it settles (settle_beside_next_walk() of the operator).
void sirius_physical_vector_join_stream::clustered_search::settle_beside_next_walk()
{
  if (pair_step != nullptr || join_in == nullptr || !join_in->block() ||
      !_op.topk_settle_overlap_planned()) {
    return;
  }
  s.routed.reset();
  w.buffer.candidates.reset();
  w.buffer.gap_limit.reset();
  s.probe.release_walk_only();
  routed_queries.reset();
  routed_i8.reset();
  routed_sq.reset();
  routed_f16.reset();
  routed_sqf.reset();
  chunk_error.reset();
  own_code_limit.reset();
  stream.sync();
  walk.synchronize_staging();
  auto const block_number = static_cast<long long>(*join_in->block());
  vss::audit_device_accounting("walk end", block_number, *mem_space, stream);
  if (_op.settle_beside_next_walk(
        *join_in, *mem_space, stream, n_left, !st.probe_rows_on_host, st.swap)) {
    vss::audit_device_accounting("settle beside the next walk", block_number, *mem_space, stream);
    if (dbg) {
      std::fprintf(
        stderr, "[vecjoin-phase] block %lld settles beside the next block's walk\n", block_number);
    }
  }
  inject_test_oom("SIRIUS_VSS_TEST_SETTLE_OOM_ONE_IN", "in a k-NN block's settle");
}

/// Takes in what is still waiting, and leaves the accumulators as the answer reads them.
void sirius_physical_vector_join_stream::clustered_search::finish()
{
  if (plan.any_bounded && !kept.empty()) { check_group(); }
  for (auto& entry : kept) {
    release_staged(entry.second);
  }
  kept.clear();
  if (plan.any_bounded) {
    check_group();
    if (w.buffer.host_pairs.empty()) {
      flush();
    } else {
      bring_pairs_back();
    }
    if (plan.half_intervals && !radius_join) { settle_beside_next_walk(); }
    if (plan.half_intervals) { radius_join ? settle_half_radius(true) : settle_half_intervals(); }
    // Lists hold layout rows; a scanned corpus's candidates already carry corpus rows.
    if (plan.rescore && !radius_join && _lists != nullptr) {
      vss::map_ids(st.acc_neighbors->mutable_view().data<std::int64_t>(),
                   n_left * k_join,
                   static_cast<std::int64_t const*>(_lists->row_ids->data()),
                   stream);
    }
    if (dbg) {
      std::fprintf(stderr,
                   "[vecjoin-phase] bounded: %lld pairs passed, %lld merges, %lld launches, "
                   "%lld 128x128 tiles; re-score %.3f s, take/merge %.3f s\n",
                   static_cast<long long>(w.bounded_emitted),
                   static_cast<long long>(w.bounded_merges),
                   static_cast<long long>(w.bounded_launches),
                   static_cast<long long>(w.bounded_padded),
                   w.rescore_seconds,
                   w.take_seconds);
      if (plan.first_met) {
        std::fprintf(stderr,
                     "[vecjoin-phase] first-met: %lld (cluster, piece) rankings set the bounds\n",
                     static_cast<long long>(w.first_met_slices));
      }
      std::fprintf(stderr,
                   "[vecjoin-phase] replays: %lld launches, %lld 128x128 tiles made again after "
                   "the buffer overflowed\n",
                   static_cast<long long>(w.replay_launches),
                   static_cast<long long>(w.replay_padded));
      if (auto const* gpu =
            mem_space
              ->get_memory_resource_as<cucascade::memory::reservation_aware_resource_adaptor>();
          gpu != nullptr) {
        std::fprintf(stderr,
                     "[vecjoin-phase] device bytes peak so far: %zu\n",
                     gpu->get_peak_total_allocated_bytes());
      }
      if (w.pair_moves > 0 || w.slice_cuts > 0 || w.budget_flushes > 0) {
        std::fprintf(stderr,
                     "[vecjoin-phase] pairs to host: %lld moves, %lld pairs, %lld slice cuts, "
                     "%lld flushes past the budget, %.3f s\n",
                     static_cast<long long>(w.pair_moves),
                     static_cast<long long>(w.pairs_moved),
                     static_cast<long long>(w.slice_cuts),
                     static_cast<long long>(w.budget_flushes),
                     w.host_seconds);
      }
      if (plan.f16_bounded) {
        auto const l = vss::f16_filter_launch_counts();
        std::fprintf(stderr,
                     "[vecjoin-phase] FP16 filter launches so far in this process: CUTLASS %lld "
                     "single, %lld grouped; fused %lld single\n",
                     static_cast<long long>(l.cutlass_single),
                     static_cast<long long>(l.cutlass_group),
                     static_cast<long long>(l.fused_single));
      }
      if (best_only) {
        std::fprintf(stderr,
                     "[vecjoin-phase] best match: %lld of those pairs re-scored\n",
                     static_cast<long long>(st.best_rescored));
      }
      if (plan.gap_rescore) {
        std::fprintf(
          stderr,
          "[vecjoin-phase] gap re-score: %lld of %lld candidates re-scored (trim %.3f s)\n",
          static_cast<long long>(w.gap_rescored),
          static_cast<long long>(w.bounded_emitted),
          w.trim_seconds);
      }
    }
    if (plan.sqrt_at_end && !radius_join) {
      vss::sqrt_in_place(st.acc_distances->mutable_view().data<float>(), n_left * k_join, stream);
    }
  }
  if (dbg) {
    std::fprintf(stderr,
                 "[vecjoin-phase] plain FP32 search: %lld slices so far\n",
                 static_cast<long long>(w.plain_slices));
  }
  if (best_only) {
    st.best_ids_are_layout = plan.any_bounded && plan.rescore;
    st.best_take_sqrt      = plan.sqrt_at_end;
    emit_best();
  }
  if (plan.unit_cosine || plan.direct_cosine) {
    if (radius_join) {
      for (auto& part : found.distances) {
        vss::scale_in_place(part->mutable_view().data<float>(), part->size(), 0.5f, stream);
      }
    } else {
      vss::scale_in_place(
        st.acc_distances->mutable_view().data<float>(), n_left * k_join, 0.5f, stream);
    }
  }

  // What the pruning did, reported as a value rather than only a print: an approximate join
  // that skipped nothing returns a correct answer, so nothing in the result set distinguishes
  // it from one that pruned hard. This is what a test can assert on.
  auto const exhaustive_pairs = n_left * _op._right_total_rows;
  if (_op._sirius_ctx != nullptr) {
    _op._sirius_ctx->record_vector_join_prune(static_cast<std::uint64_t>(w.scanned_pairs),
                                              static_cast<std::uint64_t>(exhaustive_pairs),
                                              s.needed_chunks.size(),
                                              _op._chunk_cluster_runs.size());
  }
}

std::unique_ptr<operator_data> sirius_physical_vector_join_stream::run_build_step(
  vector_join_stream_input const& input,
  ::cucascade::memory::memory_space& space,
  ::cuda::stream_ref stream,
  task_account& account)
{
  auto const b = input.pair_step()->block;
  auto st      = std::make_shared<block_state>();
  found_pairs none;
  block_task task{*this, *st, none, input, space, stream};
  task.account_with(account.get());
  task.load_rows();
  account.rows = st->n_left;
  task.refuse_what_cannot_run();
  // The exhaustive search takes a corpus chunk a pair task; a clustered block's pair task walks
  // every chunk the block needs, so the schedule hands out one.
  auto chunks = _corpus->num_chunks();
  if (_centroids != nullptr) {
    clustered_search search{task};
    search.prepare_for_pairs();
    chunks = st->search->needed_chunks.empty() ? 0 : 1;
  } else {
    task.prepare_rows_for_pairs();
  }
  // Other tasks read all this on their own streams.
  stream.sync();
  inject_pair_oom();
  auto answer = task.no_answer();
  std::lock_guard<std::mutex> lg(_op_mutex);
  if (!_pair_device) { _pair_device = space.get_device_id(); }
  if (!_pair_schedule->built(b, chunks)) { _pair_states[b] = std::move(st); }
  if (_sirius_ctx != nullptr) { _sirius_ctx->record_vector_join_block_built(); }
  return answer;
}

std::unique_ptr<operator_data> sirius_physical_vector_join_stream::run_pair_step(
  vector_join_stream_input const& input,
  ::cucascade::memory::memory_space& space,
  ::cuda::stream_ref stream,
  task_account& account)
{
  auto const& step = *input.pair_step();
  std::shared_ptr<block_state> state;
  {
    std::lock_guard<std::mutex> lg(_op_mutex);
    state = _pair_states[step.block];
  }
  account.rows = state->n_left;
  if (_sirius_ctx != nullptr) { _sirius_ctx->record_vector_join_pair_attempt(); }
  std::optional<vss::pair_schedule::step> rest;
  std::unique_ptr<operator_data> answer;
  block_state::open_pairs left_open;
  bool bounded = _pairs_bounded.load();
  // As for a block task (note_block_out_of_memory()): an attempt that held chunks read ahead when
  // it ran short, of either memory, runs again without reading ahead.
  auto const read_ahead_off_if_held = [&] {
    std::lock_guard<std::mutex> lg(_op_mutex);
    auto& block = _blocks[step.block];
    if (std::exchange(block.read_ahead_held, false) && !block.read_ahead_off) {
      block.read_ahead_off = true;
      if (_sirius_ctx != nullptr) {
        _sirius_ctx->record_vector_join_block_event(
          duckdb::SiriusContext::vector_join_block_event::read_ahead_retry);
      }
    }
  };
  for (;;) {
    try {
      found_pairs found;
      block_task task{*this, *state, found, input, space, stream};
      task.account_with(account.get());
      task.bound_pairs_from_start(bounded);
      task.prepare_answer();
      if (_centroids != nullptr) {
        block_state::search_run run{_host_pair_blocks};
        {
          clustered_search search{task, run};
          rest = search.run_pair();
        }
        if (rest) {
          left_open = {std::move(run.log.rows),
                       std::move(run.log.ids),
                       std::move(run.log.distances),
                       std::move(run.log.exact)};
        }
      } else {
        rest = task.search_pair();
      }
      inject_pair_oom();
      answer = task.pair_answer();
      stream.sync();
      break;
    } catch (pair_host_shortfall const& e) {
      // What the task held went back as it unwound; its kernels may still read what it staged.
      std::ignore = cudaStreamSynchronize(stream.get());
      read_ahead_off_if_held();
      _pairs_bounded = true;
      if (!bounded) {
        bounded = true;
        SIRIUS_LOG_WARN(
          "[sirius_physical_vector_join_stream] a pair task of probe block {} found no room in the "
          "host pool for its threshold pairs ({}): it runs again with its pairs bounded",
          step.block,
          e.what());
        if (std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
          std::fprintf(stderr,
                       "[vecjoin-phase] a pair task of probe block %lld found no room in the host "
                       "pool for its pairs: it runs again with its pairs bounded\n",
                       static_cast<long long>(step.block));
        }
        continue;
      }
      // Bounded and still short, the pool is held by what other tasks may let go: the engine runs
      // the task again later, its GPU reservation as it was, as many times as it retries any.
      throw memory::host_staging_out_of_memory(std::format(
        "[sirius_physical_vector_join_stream] no room in the host pool for a bounded pair task's "
        "threshold pairs ({}): a larger host pool or a tighter threshold leaves more",
        e.what()));
    } catch (rmm::out_of_memory const&) {
      read_ahead_off_if_held();
      throw;
    }
  }
  // From here on the pairs are this task's output: a retry resumes after this operator, so the
  // schedule moves on exactly once for them. Nothing below can run out of memory.
  std::lock_guard<std::mutex> lg(_op_mutex);
  state->carried_open = std::move(left_open);
  if (rest) {
    _pair_schedule->cut_short(*rest);
    if (_sirius_ctx != nullptr) { _sirius_ctx->record_vector_join_pair_cut_short(); }
  } else {
    if (_pair_schedule->pair_done(step.block)) { _pair_states[step.block].reset(); }
    if (_sirius_ctx != nullptr) { _sirius_ctx->record_vector_join_pair_finished(); }
  }
  return answer;
}

void sirius_physical_vector_join_stream::inject_pair_oom()
{
  if (auto const* slow = std::getenv("SIRIUS_VSS_PAIR_SLOW_MS"); slow != nullptr) {
    std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(slow)));
  }
  auto const* v = std::getenv("SIRIUS_VSS_PAIR_OOM_ONE_IN");
  if (v == nullptr) { return; }
  auto const one_in = std::strtoull(v, nullptr, 10);
  if (one_in == 0) { return; }
  // Splitmix64 of a counter: scattered over tasks, and the same run to run for one schedule.
  auto x = (_pair_oom_draws.fetch_add(1) + 1) * 0x9E3779B97F4A7C15ull;
  x      = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x      = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  x ^= x >> 31;
  if (x % one_in == 0) { throw rmm::out_of_memory("injected vector join pair task shortage"); }
}

void sirius_physical_vector_join_stream::stop_if_query_ended() const
{
  if (auto const* slow = std::getenv("SIRIUS_VSS_CHUNK_SLOW_MS"); slow != nullptr) {
    std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(slow)));
  }
  if (_sirius_ctx == nullptr) { return; }
  auto const pipeline = get_pipeline();
  if (!pipeline) { return; }
  // A query the registry does not hold is not stopped by it.
  auto const state = _sirius_ctx->get_query_lifecycle_registry().state(pipeline->get_query_id());
  if (state && *state != sirius::exec::query_lifecycle_state::open) {
    throw duckdb::InterruptException();
  }
}

bool sirius_physical_vector_join_stream::settle_beside_next_walk(
  vector_join_stream_input const& input,
  ::cucascade::memory::memory_space& space,
  ::cuda::stream_ref stream,
  std::int64_t rows,
  bool rows_on_device,
  settle_swap& swap)
{
  auto* ticket = ticket_of(input.ticket());
  auto* gpu = space.get_memory_resource_as<cucascade::memory::reservation_aware_resource_adaptor>();
  if (ticket == nullptr || gpu == nullptr || !gpu->is_stream_tracked(stream)) { return false; }
  {
    std::lock_guard<std::mutex> lg(_op_mutex);
    if (_blocks.size() < 2) { return false; }
  }
  if (!ticket->claim_settle()) { return false; }
  swap.walk_peak  = gpu->get_peak_allocated_bytes(stream);
  auto const walk = vss::read_device_accounting(space, stream);
  swap.live       = walk.stream_allocated;
  // cuCascade cannot shrink a reservation attached to a stream: this one is let go, which returns
  // what the walk left unused (what is live stays charged, outside any reservation), and one for
  // what the block still allocates takes its place: not what it already holds. When that much is
  // not free, the block settles in its place with as much room as its walk had left.
  auto const held = topk_settle_held(static_cast<std::size_t>(rows), rows_on_device);
  auto const need = topk_settle_bytes(static_cast<std::size_t>(rows), rows_on_device) - held;
  gpu->reset_stream_reservation(stream);
  auto reservation = settle_reservation_short() ? nullptr : space.make_reservation_or_null(need);
  bool const whole = reservation != nullptr;
  if (!whole) {
    auto const walk_room = walk.stream_reservation > walk.stream_allocated
                             ? walk.stream_reservation - walk.stream_allocated
                             : std::size_t{0};
    reservation          = space.make_reservation_upto(std::max(need, walk_room));
  }
  if (reservation) {
    gpu->attach_reservation_to_tracker(stream,
                                       std::move(reservation),
                                       nullptr,
                                       std::make_unique<sirius::memory::defragmenter_oom_policy>());
  }
  ticket->end_claim(whole);
  if (!whole) {
    if (_sirius_ctx != nullptr) {
      _sirius_ctx->record_vector_join_block_event(
        duckdb::SiriusContext::vector_join_block_event::settle_in_place_short);
    }
    return false;
  }
  auto const settle = vss::read_device_accounting(space, stream);
  swap.room         = settle.stream_reservation > settle.stream_allocated
                        ? settle.stream_reservation - settle.stream_allocated
                        : 0;
  swap.beside       = true;
  if (_sirius_ctx != nullptr) {
    using event = duckdb::SiriusContext::vector_join_block_event;
    _sirius_ctx->record_vector_join_block_event(event::settle_beside);
    // What the walk held stays charged, outside any reservation: once the walk's own buffers are
    // gone, no more than the accumulators, the rows on the device, each row's bound, and small
    // buffers.
    if (settle.outside > walk.outside + held + static_cast<std::size_t>(rows) * sizeof(float) +
                           (std::size_t{1} << 20)) {
      _sirius_ctx->record_vector_join_block_event(event::settle_outside_grew);
    }
  }
  if (std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
    auto const mib = [](std::size_t b) { return static_cast<double>(b) / 1048576.0; };
    std::fprintf(stderr,
                 "[vecjoin-phase] settle swap: stream held %.1f MiB (%.1f modeled), walk "
                 "reservation %.1f, settle room %.1f MiB of %.1f asked; outside %.1f -> %.1f MiB\n",
                 mib(swap.live),
                 mib(held),
                 mib(walk.stream_reservation),
                 mib(swap.room),
                 mib(need),
                 mib(walk.outside),
                 mib(settle.outside));
  }
  return true;
}

std::unique_ptr<operator_data> sirius_physical_vector_join_stream::execute(
  const operator_data& input_data, ::cuda::stream_ref stream_ref)
{
  auto const* join_in = dynamic_cast<const vector_join_stream_input*>(&input_data);
  if (join_in == nullptr || !join_in->block() || join_in->pair_step() ||
      join_in->get_gpu_memory_space() == nullptr) {
    return execute_task(input_data, stream_ref);
  }
  auto& space = *join_in->get_gpu_memory_space();
  if (auto* ticket = ticket_of(join_in->ticket())) { ticket->rejoin(); }
  auto const admitted        = admit_block(*join_in, space, stream_ref);
  tl_block_whole_device      = admitted.whole_device;
  tl_block_cut_in_task       = false;
  tl_probe_split_read_failed = false;
  try {
    auto out = execute_task(input_data, stream_ref);
    // The settle place is claimed only within settle_beside_next_walk().
    if (auto* ticket = ticket_of(join_in->ticket()); ticket != nullptr && ticket->claimed()) {
      if (_sirius_ctx != nullptr) {
        _sirius_ctx->record_vector_join_block_event(
          duckdb::SiriusContext::vector_join_block_event::admission_unbalanced);
      }
      ticket->end_claim(false);
    }
    std::lock_guard<std::mutex> lg(_op_mutex);
    if (*join_in->block() < _blocks.size()) { _blocks[*join_in->block()].read_ahead_held = false; }
    return out;
  } catch (rmm::out_of_memory const&) {
    if (tl_block_cut_in_task) { throw; }
    vss::audit_device_accounting(
      "out of memory", static_cast<long long>(*join_in->block()), space, stream_ref);
    note_block_out_of_memory(
      *join_in, admitted, space, stream_ref, std::exchange(tl_probe_split_read_failed, false));
    throw;
  }
}

std::unique_ptr<operator_data> sirius_physical_vector_join_stream::execute_task(
  const operator_data& input_data, ::cuda::stream_ref stream_ref)
{
  // First, so it also covers what this task frees on the way out.
  vector_join_debug_wall_time const task_wall_time{"stream task"};
  ::cuda::stream_ref stream{stream_ref};
  nvtx3::scoped_range nvtx_range{"sirius_physical_vector_join_stream::execute"};
  {
    std::lock_guard<std::mutex> lg(_op_mutex);
    if (_init_error) { std::rethrow_exception(_init_error); }
  }

  auto const* join_in = dynamic_cast<const vector_join_stream_input*>(&input_data);
  if (join_in == nullptr) {
    throw std::runtime_error(
      "[sirius_physical_vector_join_stream::execute] expected vector_join_stream_input; got " +
      std::string(typeid(input_data).name()));
  }
  auto* mem_space = join_in->get_gpu_memory_space();
  if (mem_space == nullptr) {
    throw std::runtime_error(
      "[sirius_physical_vector_join_stream::execute] no memory space set; prepare_for_processing "
      "was not called");
  }

  if (_request.probe_scalar && _scalar_probe_rows != 1) {
    throw std::runtime_error(
      _scalar_probe_rows > 1
        ? "More than one row returned by a subquery used as an expression - scalar subqueries can "
          "only return a single row."
        : "sirius vector join: the scalar subquery giving the query vector returned no rows");
  }

  // Before the task's state, so a block's account includes that state's release.
  task_account account{
    *this, stream, join_in->block() ? static_cast<long long>(*join_in->block()) : -1};
  if (auto const& step = join_in->pair_step()) {
    return step->kind == vss::pair_schedule::step_kind::build
             ? run_build_step(*join_in, *mem_space, stream, account)
             : run_pair_step(*join_in, *mem_space, stream, account);
  }
  auto const audit_block = join_in->block() ? static_cast<long long>(*join_in->block()) : -1;
  block_state st;
  found_pairs found;
  block_task task{*this, st, found, *join_in, *mem_space, stream};
  task.account_with(account.get());
  task.load_rows();
  account.rows = st.n_left;
  // An empty probe batch joins to nothing; the search libraries refuse a zero-row query matrix.
  if (st.n_left == 0) { return task.empty_answer(); }
  task.refuse_what_cannot_run();
  if (_request.search_mode == vss::vector_join_search_mode::index) { return task.index_answer(); }
  task.prepare_answer();
  // The clustered path replaces the whole-corpus fold below. It is a separate branch rather
  // than a predicate inside it because the two iterate different things: the exhaustive fold
  // walks corpus chunks, while this walks (probe run x neighbouring cluster) pairs.
  // A corpus of no rows has no cluster to route a probe row to: nothing is searched, and the
  // answer is empty as DuckDB's is.
  if (_centroids != nullptr) {
    if (_right_total_rows > 0) {
      clustered_search search{task};
      search.run();
    }
  } else {
    task.search_corpus();
  }
  vss::audit_device_accounting("search end", audit_block, *mem_space, stream_ref);
  auto answer = task.shape_answer();
  if (st.swap.beside && _sirius_ctx != nullptr) {
    stream.sync();
    auto* gpu =
      mem_space->get_memory_resource_as<cucascade::memory::reservation_aware_resource_adaptor>();
    auto const now = gpu != nullptr ? gpu->get_allocated_bytes(stream_ref) : 0;
    auto const growth =
      std::max(st.settle_growth, now > st.swap.live ? now - st.swap.live : std::size_t{0});
    // A stream without a reservation counts no bytes of its own: all it allocated was outside one.
    if (growth > st.swap.room || gpu == nullptr || !gpu->is_stream_tracked(stream_ref)) {
      _sirius_ctx->record_vector_join_block_event(
        duckdb::SiriusContext::vector_join_block_event::settle_over_reservation);
    }
    if (std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
      std::fprintf(stderr,
                   "[vecjoin-phase] block %lld settled beside: %.1f MiB allocated past the swap, "
                   "%.1f MiB reserved for it\n",
                   audit_block,
                   static_cast<double>(growth) / 1048576.0,
                   static_cast<double>(st.swap.room) / 1048576.0);
    }
  }
  if (join_in->block() && block_rows_on_host() && _lists == nullptr && _centroids != nullptr) {
    stream.sync();
    auto* gpu =
      mem_space->get_memory_resource_as<cucascade::memory::reservation_aware_resource_adaptor>();
    std::int64_t rows = 0;
    {
      std::lock_guard<std::mutex> lg(_op_mutex);
      rows = _blocks[*join_in->block()].rows;
    }
    // A block that kept its rows on the device after all holds them beside its model.
    auto const modeled =
      estimate_for_rows(static_cast<std::size_t>(rows)) +
      (st.probe_rows_on_host
         ? std::size_t{0}
         : static_cast<std::size_t>(rows) * static_cast<std::size_t>(_request.dim) * sizeof(float));
    auto const observed =
      std::max(st.swap.walk_peak, gpu != nullptr ? gpu->get_peak_allocated_bytes(stream_ref) : 0);
    if (_sirius_ctx != nullptr && !st.candidates_grown && scanned_model_applies()) {
      _sirius_ctx->record_vector_join_block_peak(modeled, observed);
    }
    if (!vss::device_accounting_audit_enabled()) { return answer; }
    std::fprintf(stderr,
                 "[vecjoin-mem] block %lld of %lld rows: modeled peak %.1f MiB, observed %.1f MiB "
                 "(%.2fx)%s\n",
                 audit_block,
                 static_cast<long long>(rows),
                 static_cast<double>(modeled) / 1048576.0,
                 static_cast<double>(observed) / 1048576.0,
                 observed > 0 ? static_cast<double>(modeled) / static_cast<double>(observed) : 0.0,
                 st.candidates_grown ? ", the candidate buffer grew past its first size" : "");
  }
  return answer;
}

//===----------------------------------------------------------------------===//
// Sink
//===----------------------------------------------------------------------===//
void sirius_physical_vector_join_stream::sink(const operator_data& output_data,
                                              ::cuda::stream_ref /*stream*/)
{
  auto const& part         = dynamic_cast<const partitioned_operator_data&>(output_data);
  auto const partition_idx = part.get_partition_idx().value_or(0);
  auto const* block        = dynamic_cast<const vector_join_stream_block_output*>(&output_data);
  auto const& out          = part.get_data_batches();
  for (std::size_t i = 0; i < out.size(); ++i) {
    auto const& batch = out[i];
    for (auto& next_port_info : next_port_after_sink) {
      auto* consumer =
        dynamic_cast<sirius_physical_partition_consumer_operator*>(next_port_info.next_operator);
      if (consumer == nullptr) {
        throw std::runtime_error(
          "[sirius_physical_vector_join_stream::sink] next operator is not a partition consumer");
      }
      consumer->push_data_batch_partitioned(
        next_port_info.next_operator_port_name,
        batch,
        block != nullptr ? block->partitions()[i] : partition_idx);
    }
  }
}

}  // namespace sirius::op
