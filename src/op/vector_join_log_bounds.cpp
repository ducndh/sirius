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

// The contender log of a k-NN block over half-rounded rows, and what bounds its length: pairs that
// may still be among a row's k nearest are appended, and rows that hold too many are settled early
// or capped. It works on search_run::log and the caps on the device, and reads FP32 rows through
// read_exact(). The flush calls keep_half_contenders() after each merge.

#include "op/vector_join_block_planner.hpp"
#include "op/vector_join_block_task.hpp"
#include "op/vector_join_candidate_buffer.hpp"
#include "op/vector_join_probe_codes.hpp"
#include "op/vector_join_search_plan.hpp"
#include "op/vector_join_switches.hpp"
#include "vss/bound_gemm.hpp"
#include "vss/contender_log.hpp"
#include "vss/half_tier.hpp"
#include "vss/run_preset.hpp"
#include "vss/settle_spares.hpp"
#include "vss/sirius_physical_vector_join_stream.hpp"

#include <cudf/utilities/error.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace sirius::op {

namespace {

using vss::raise_to;

}  // namespace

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
  vss::settle_host_bytes holds{_op._half_host};
  holds.hold(vss::capacity_bytes(lowest, rest));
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
  vss::settle_host_bytes holds{_op._half_host};
  holds.hold(lane_bytes + vss::capacity_bytes(crowded, unread));
  if (crowded.empty()) { return; }
  holds.hold(vss::capacity_bytes(crowded, unread));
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
  holds.hold(vss::capacity_bytes(start, grouped, crowded, dropped, keep));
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
  vss::settle_host_bytes holds{_op._half_host};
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
    holds.hold(vss::capacity_bytes(lower_of, order, lower, sorted));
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
    holds.hold(vss::capacity_bytes(lower_of, runs, to_read));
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
  holds.hold(vss::capacity_bytes(lower_of, runs, to_read, kept, dropped));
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
  vss::settle_host_bytes holds{_op._half_host};
  holds.hold(vss::capacity_bytes(tail));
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

}  // namespace sirius::op
