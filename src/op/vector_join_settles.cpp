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

// The settles that turn intervals over half-rounded rows into the FP32 answer: a threshold join's
// open pairs, on the task's thread or on one beside the walk, and a k-NN block's contenders at its
// end, which may run while the next block walks. They read search_run::log, use read_exact(), and
// write found_pairs or the accumulators of block_state. The flush, run_pair() and finish() call
// them.

#include "memory/defragmenter_oom_policy.hpp"
#include "op/vector_join_admission_ticket.hpp"
#include "op/vector_join_block_planner.hpp"
#include "op/vector_join_block_task.hpp"
#include "op/vector_join_candidate_buffer.hpp"
#include "op/vector_join_chunk_walk.hpp"
#include "op/vector_join_pair_settler.hpp"
#include "op/vector_join_probe_codes.hpp"
#include "op/vector_join_search_plan.hpp"
#include "op/vector_join_switches.hpp"
#include "sirius_context.hpp"
#include "telemetry/nvtx.hpp"
#include "vss/bound_gemm.hpp"
#include "vss/contender_log.hpp"
#include "vss/device_accounting.hpp"
#include "vss/half_tier.hpp"
#include "vss/host_lanes.hpp"
#include "vss/settle_spares.hpp"
#include "vss/sirius_physical_vector_join_stream.hpp"
#include "vss/table_rows.hpp"

#include <cudf/column/column.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <cucascade/data/data_batch.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sirius::op {

namespace {

/// For tests: SIRIUS_VSS_TEST_SETTLE_RESERVATION_SHORT=1 finds the settle's reservation never free
/// in full, so each block settles in its place on the room its walk had left.
bool settle_reservation_short()
{
  auto const* v = std::getenv("SIRIUS_VSS_TEST_SETTLE_RESERVATION_SHORT");
  return v != nullptr && std::string_view{v} == "1";
}

}  // namespace

void sirius_physical_vector_join_stream::clustered_search::append_radius_pairs(
  vss::kept_pairs& kept)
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
    auto in = vss::take_verdict(w.buffer.candidates->rows.data() + first,
                                w.buffer.candidates->ids.data() + first,
                                w.buffer.candidates->distances.data() + first,
                                count,
                                verdict.data(),
                                static_cast<std::uint8_t>(vss::half_tier::verdict::in),
                                plan.sqrt_at_end,
                                stream,
                                mr);
    w.half_radius_in += static_cast<std::int64_t>(in.rows.size());
    append_radius_pairs(in);
    auto open    = vss::take_verdict(w.buffer.candidates->rows.data() + first,
                                  w.buffer.candidates->ids.data() + first,
                                  w.buffer.candidates->distances.data() + first,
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
    vss::kept_pairs kept{rmm::device_uvector<std::int32_t>(rows.size(), stream, mr),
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

}  // namespace sirius::op
