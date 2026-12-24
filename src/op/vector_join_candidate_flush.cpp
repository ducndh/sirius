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

// The candidate buffer of a bounded search: launches that fill it, the check for an overflow and
// the replay after one, the re-score and merge that empty it, and the move of waiting pairs to
// host blocks when the device is short. It works on search_run::buffer and the probe rows' bounds,
// and holds the operator's pool of host blocks. The slices and the sweeps call it.

#include "downgrade/memory_room.hpp"
#include "op/vector_join_account.hpp"
#include "op/vector_join_block_planner.hpp"
#include "op/vector_join_block_task.hpp"
#include "op/vector_join_candidate_buffer.hpp"
#include "op/vector_join_probe_codes.hpp"
#include "op/vector_join_search_plan.hpp"
#include "vss/block_host_rows.hpp"
#include "vss/bound_gemm.hpp"
#include "vss/cluster_fold.hpp"
#include "vss/cluster_lists.hpp"
#include "vss/sirius_physical_vector_join_stream.hpp"

#include <cudf/column/column.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda_runtime_api.h>

#include <cucascade/data/data_batch.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <format>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sirius::op {

void* host_pair_block_pool::take(std::size_t budget_bytes)
{
  {
    std::lock_guard<std::mutex> lock(_mutex);
    if (!_free.empty()) {
      auto* block = _free.back();
      _free.pop_back();
      return block;
    }
    if ((_pinned + 1) * kHostBlockBytes > budget_bytes) { return nullptr; }
    ++_pinned;
  }
  void* block       = nullptr;
  auto const status = cudaMallocHost(&block, kHostBlockBytes);
  if (status != cudaSuccess) {
    std::lock_guard<std::mutex> lock(_mutex);
    --_pinned;
  }
  CUDF_CUDA_TRY(status);
  return block;
}

void host_pair_block_pool::give_back(void* block)
{
  std::lock_guard<std::mutex> lock(_mutex);
  _free.push_back(block);
}

void host_pair_block_pool::release()
{
  std::lock_guard<std::mutex> lock(_mutex);
  for (auto* block : _free) {
    cudaFreeHost(block);
  }
  _pinned -= _free.size();
  _free.clear();
}

// Exactness, in the notation of the lemma (sections/3-motiv.tex, "Error-bounded filtering").
// For probe row r and build row s let c(r, s) be the filter value (the code distance) and
// delta(r, s) the re-scored FP32 distance. b_r, the row's bound (the k-th re-scored distance it
// holds, or the seed's), never falls below delta*_r, its true k-th FP32 distance. The lemma's
// widened limit (code_limits: float16_bound_limit, int8_code_limit)
//   L_r(b) = ((sqrt(b) + e_r + e)^2 + eta_r)(1 + 2^-20)
// keeps every pair within b:  delta(r, s) <= b  =>  c(r, s) <= L_r(b).  Its converse, the bound
// the seeds raise a k-th code distance to (float16_seed_upper_bound, int8_seed_upper_bound),
//   U_r(c) = (sqrt(c + eta_r) + e_r + e)^2 (1 + 2^-20),
// gives  c(r, s) <= c  =>  delta(r, s) <= U_r(c),  from the same e_r, e and eta_r (INT8: eta_r
// = 0, codes exact in int32, and c in units of the codes' scale squared). Let a stretch hold
// row r's candidates with codes c_(1) <= c_(2) <= ..., none of them a pair r's accumulator
// holds, and acc_(i) its i-th re-scored distance (acc_(0) = -inf). Each of b_r and
// max(acc_(k-j), U_r(c_(j))) for j = 0..k has k distinct pairs within it, so
//   B_r = min(b_r, min_j max(acc_(k-j), U_r(c_(j))))  >=  delta*_r,
// and a candidate with  c > L_r(B_r)  has delta > B_r >= delta*_r: strictly past the k-th, not
// in r's top-k under any order of ties. It is dropped without reading its FP32 row.
// The gap check: the first m k candidates are all that can be in r's top-k when
// c_(mk) > L_r(B_r), which, as B_r <= U_r(c_(k)), holds whenever
//   c_(mk) > L_r(U_r(c_(k))) ~ (sqrt(c_(k) + eta_r) + 2 (e_r + e))^2 + eta_r,
// i.e. "c_(mk) - e_r > c_(k) + e_r" in distance units with e_r + e the error of a pair.
// Comparing every candidate with L_r(B_r) applies that test at every m at once: it keeps fewer
// than m k exactly where the check passes for m (2, then 4), and where both fail it still drops
// what lies past L_r(B_r) instead of re-scoring all. Nothing within B_r is dropped, so the
// merge keeps the same pairs as without the trim, up to which of several pairs tied at exactly
// the k-th distance it keeps -- which the filter's appends, in no fixed order, already leave
// open from one run to the next. (The kernels use 1 + 1e-6 for 1 + 2^-20, in the limits and
// seeds alike.)
void sirius_physical_vector_join_stream::clustered_search::gap_trim()
{
  if (!plan.gap_rescore || w.buffer.pending == 0) { return; }
  account_scope const in_stage{acct, in_sweep(vector_join_account::rescore_trim), true};
  auto const t0 = debug_mark();
  w.buffer.bound_from_codes(st.acc_distances->view().data<float>(),
                            n_left,
                            k_join,
                            s.probe.bound->data(),
                            code_terms(),
                            stream,
                            mr);
  // In place: each row's limit is computed from its own bound alone.
  code_limits(w.buffer.gap_limit->data(), w.buffer.gap_limit->data(), false);
  w.buffer.keep_within(w.buffer.gap_limit->data(), stream, mr);
  if (dbg) { w.trim_seconds += std::chrono::duration<double>(debug_mark() - t0).count(); }
}

// The candidates' FP32 distances, over host probe rows: their rows are brought over a slice of
// the candidates at a time, each distinct row once, up to kRows of them. The rows and their
// slots are read on the host, where each slice's copy starts from. Rows re-scored from their
// half copies are widened from those on the device, wherever the FP32 rows are.
void sirius_physical_vector_join_stream::clustered_search::rescore_from_host_rows()
{
  constexpr std::size_t kRescoreBytes = std::size_t{256} << 20;
  auto const row_bytes                = static_cast<std::size_t>(dim) * sizeof(float);
  auto const kRows                    = std::max<std::size_t>(1, kRescoreBytes / row_bytes);
  if (w.host_row_slot.empty()) { w.host_row_slot.assign(static_cast<std::size_t>(n_left), -1); }
  std::vector<std::int32_t> rows(static_cast<std::size_t>(w.buffer.pending));
  CUDF_CUDA_TRY(cudaMemcpyAsync(rows.data(),
                                w.buffer.candidates->rows.data(),
                                rows.size() * sizeof(std::int32_t),
                                cudaMemcpyDeviceToHost,
                                stream.get()));
  stream.sync();
  std::vector<std::int32_t> distinct;
  bool const from_half = (s.probe.exact_in_half || plan.half_probe) && s.probe.f16.has_value();
  if (!from_half && w.rescore_rows.data == nullptr) {
    void* pinned = nullptr;
    CUDF_CUDA_TRY(cudaMallocHost(&pinned, kRows * row_bytes));
    w.rescore_rows.data = static_cast<float*>(pinned);
  }
  auto* const staged = w.rescore_rows.data;
  for (std::size_t from = 0; from < rows.size();) {
    distinct.clear();
    auto to = from;
    for (; to < rows.size(); ++to) {
      auto& slot = w.host_row_slot[static_cast<std::size_t>(rows[to])];
      if (slot < 0) {
        if (distinct.size() == kRows) { break; }
        slot = static_cast<std::int32_t>(distinct.size());
        distinct.push_back(rows[to]);
      }
      rows[to] = slot;
    }
    auto const staged_floats = distinct.size() * static_cast<std::size_t>(dim);
    if (!from_half) { st.host_rows->gather(distinct.data(), distinct.size(), staged); }
    for (auto const row : distinct) {
      w.host_row_slot[static_cast<std::size_t>(row)] = -1;
    }
    rmm::device_uvector<float> device_rows(staged_floats, stream, mr);
    rmm::device_uvector<std::int32_t> slots(to - from, stream, mr);
    if (from_half) {
      // The rows' halves, which the device holds, widened here without the gather or the copy:
      // the FP32 rows the host would send when the rows equal their halves, and otherwise
      // (half_probe) rows whose rounding the candidates' intervals allow for.
      std::vector<std::int64_t> wide_rows(distinct.begin(), distinct.end());
      rmm::device_uvector<std::int64_t> device_ids(wide_rows.size(), stream, mr);
      rmm::device_uvector<std::uint16_t> halves(staged_floats, stream, mr);
      // From a pageable vector, so the copy has completed when the call returns.
      CUDF_CUDA_TRY(cudaMemcpyAsync(device_ids.data(),
                                    wide_rows.data(),
                                    wide_rows.size() * sizeof(std::int64_t),
                                    cudaMemcpyHostToDevice,
                                    stream.get()));
      vss::gather_bytes(s.probe.f16->data(),
                        dim * static_cast<std::int64_t>(sizeof(std::uint16_t)),
                        device_ids.data(),
                        static_cast<std::int64_t>(wide_rows.size()),
                        halves.data(),
                        stream);
      vss::widen_float16(
        halves.data(), static_cast<std::int64_t>(staged_floats), device_rows.data(), stream);
      // The ids and halves go with this scope.
      stream.sync();
    } else {
      // The rows' copy is still running when the call returns, and has landed by the sync
      // below, before the next slice gathers over them.
      CUDF_CUDA_TRY(cudaMemcpyAsync(device_rows.data(),
                                    staged,
                                    staged_floats * sizeof(float),
                                    cudaMemcpyHostToDevice,
                                    stream.get()));
    }
    try {
      CUDF_CUDA_TRY(cudaMemcpyAsync(slots.data(),
                                    rows.data() + from,
                                    slots.size() * sizeof(std::int32_t),
                                    cudaMemcpyHostToDevice,
                                    stream.get()));
      vss::exact_distances(device_rows.data(),
                           slots.data(),
                           0,
                           w.buffer.candidates->ids.data() + from,
                           w.buffer.candidates->distances.data() + from,
                           static_cast<std::int64_t>(to - from),
                           exact_source,
                           dim,
                           stream,
                           mr,
                           nullptr,
                           0.f,
                           ip);
    } catch (...) {
      // The rows' copy may still be reading the pinned buffer.
      std::ignore = cudaStreamSynchronize(stream.get());
      throw;
    }
    stream.sync();
    from = to;
  }
}

void sirius_physical_vector_join_stream::clustered_search::flush()
{
  if (w.buffer.pending == 0) { return; }
  account_scope const in_stage{acct, in_sweep(vector_join_account::merge), true};
  ++w.bounded_merges;
  w.bounded_emitted += w.buffer.pending - w.buffer.pairs_back;
  w.buffer.pairs_back = 0;
  auto const t0       = debug_mark();
  auto const* c_rows  = w.buffer.candidates->rows.data();
  auto const* c_ids   = w.buffer.candidates->ids.data();
  auto const* c_dist  = w.buffer.candidates->distances.data();
  auto const done     = [&] {
    w.buffer.clear(stream);
    if (dbg) { w.rescore_seconds += std::chrono::duration<double>(debug_mark() - t0).count(); }
  };
  if (keyed && !best_only) {
    // The pairs the keys drop are dropped before anything is re-scored; the rest are held to
    // the radius as every pair of a threshold join is.
    auto const no_limit = std::numeric_limits<float>::infinity();
    auto const* row_map =
      plan.rescore ? static_cast<std::int64_t const*>(_lists->row_ids->data()) : nullptr;
    auto kept = plan.rescore ? vss::take_pairs(c_rows,
                                               c_ids,
                                               c_dist,
                                               w.buffer.pending,
                                               st.layout_keys,
                                               no_limit,
                                               nullptr,
                                               false,
                                               stream,
                                               mr)
                             : vss::take_pairs(c_rows,
                                               c_ids,
                                               c_dist,
                                               w.buffer.pending,
                                               st.pin_keys,
                                               plan.radius_bound,
                                               nullptr,
                                               plan.sqrt_at_end,
                                               stream,
                                               mr);
    if (plan.rescore && kept.rows.size() > 0) {
      auto const n = static_cast<std::int64_t>(kept.rows.size());
      vss::exact_distances(s.search_queries.data_handle(),
                           kept.rows.data(),
                           0,
                           kept.ids.data(),
                           kept.distances.data(),
                           n,
                           exact_source,
                           dim,
                           stream,
                           mr,
                           s.probe.certain_limit ? s.probe.certain_limit->data() : nullptr,
                           plan.radius_bound,
                           ip);
      kept = vss::take_pairs(kept.rows.data(),
                             kept.ids.data(),
                             kept.distances.data(),
                             n,
                             {},
                             plan.radius_bound,
                             row_map,
                             plan.sqrt_at_end,
                             stream,
                             mr);
    }
    if (kept.rows.size() > 0) {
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
    done();
    return;
  }
  if (best_only) {
    if (plan.rescore) {
      // The filter's distances are inexact, so a row's nearest by them is re-scored first: its
      // exact distance bounds the row's best match, and the filter limit of that bound admits
      // few of the row's other pairs. Those are re-scored too, and the rest never are.
      rmm::device_uvector<std::int64_t> winner(static_cast<std::size_t>(n_left), stream, mr);
      vss::best_match_winners(c_rows,
                              c_ids,
                              c_dist,
                              w.buffer.pending,
                              st.layout_keys,
                              code_limit_data(),
                              st.best_scratch->data(),
                              winner.data(),
                              n_left,
                              stream);
      for (bool const winners : {true, false}) {
        auto taken   = vss::best_match_take(c_rows,
                                          c_ids,
                                          c_dist,
                                          w.buffer.pending,
                                          st.layout_keys,
                                          code_limit_data(),
                                          winner.data(),
                                          winners,
                                          stream,
                                          mr);
        auto const n = static_cast<std::int64_t>(taken.rows.size());
        if (n == 0) { continue; }
        vss::exact_distances(s.search_queries.data_handle(),
                             taken.rows.data(),
                             0,
                             taken.ids.data(),
                             taken.distances.data(),
                             n,
                             exact_source,
                             dim,
                             stream,
                             mr,
                             nullptr,
                             0.f,
                             ip);
        fold_best(taken.rows.data(),
                  taken.ids.data(),
                  taken.distances.data(),
                  n,
                  plan.radius_bound,
                  {},
                  s.probe.bound->data());
        refresh_code_limit(s.probe.bound->data());
        st.best_rescored += n;
      }
    } else {
      fold_best(c_rows,
                c_ids,
                c_dist,
                w.buffer.pending,
                plan.radius_bound,
                st.pin_keys,
                s.probe.bound->data());
    }
    done();
    return;
  }
  if (!radius_join) { gap_trim(); }
  w.gap_rescored += plan.rescore ? w.buffer.pending : 0;
  std::optional<account_scope> rescore_stage;
  rescore_stage.emplace(acct, in_sweep(vector_join_account::rescore_trim), true);
  auto const t_rescore = debug_mark();
  if (plan.rescore && (st.probe_rows_on_host || (plan.half_probe && !_op._route_column))) {
    rescore_from_host_rows();
  } else if (plan.rescore) {
    vss::exact_distances(s.search_queries.data_handle(),
                         w.buffer.candidates->rows.data(),
                         0,
                         w.buffer.candidates->ids.data(),
                         w.buffer.candidates->distances.data(),
                         w.buffer.pending,
                         exact_source,
                         dim,
                         stream,
                         mr,
                         s.probe.certain_limit ? s.probe.certain_limit->data() : nullptr,
                         plan.radius_bound,
                         ip);
  }
  rescore_stage.reset();
  auto const t1 = debug_mark();
  if (dbg) { w.rescore_seconds += std::chrono::duration<double>(t1 - t_rescore).count(); }
  if (radius_join && plan.half_intervals) {
    half_radius_flush();
    w.buffer.clear(stream);
    if (dbg) { w.take_seconds += std::chrono::duration<double>(debug_mark() - t1).count(); }
    return;
  }
  if (radius_join) {
    // FP16 survivors were re-scored above and are held to the radius again in FP32; int8
    // distances are already exact. Lists' ids stay layout rows until here; a scanned corpus
    // (stored in half precision, every row equal to its half copy) has corpus rows.
    auto kept = vss::take_pairs(c_rows,
                                c_ids,
                                c_dist,
                                w.buffer.pending,
                                {},
                                plan.radius_bound,
                                plan.rescore && _lists != nullptr
                                  ? static_cast<std::int64_t const*>(_lists->row_ids->data())
                                  : nullptr,
                                plan.sqrt_at_end,
                                stream,
                                mr);
    if (kept.rows.size() > 0) {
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
    w.buffer.clear(stream);
    if (dbg) { w.take_seconds += std::chrono::duration<double>(debug_mark() - t1).count(); }
    return;
  }
  std::optional<rmm::device_uvector<float>> to_half;
  if (plan.half_intervals) {
    // The re-score read the half-rounded rows. The accumulator ranks each pair by the upper end
    // of its interval, so a row's k-th entry bounds its k-th FP32 distance from above and is a
    // bound the filter may use.
    if (!chunk_error) {
      throw std::logic_error(
        "[sirius_physical_vector_join_stream] candidates over half-rounded rows outlived "
        "their chunk");
    }
    to_half.emplace(static_cast<std::size_t>(w.buffer.pending), stream, mr);
    CUDF_CUDA_TRY(cudaMemcpyAsync(to_half->data(),
                                  w.buffer.candidates->distances.data(),
                                  static_cast<std::size_t>(w.buffer.pending) * sizeof(float),
                                  cudaMemcpyDeviceToDevice,
                                  stream.get()));
    vss::half_interval_upper(w.buffer.candidates->distances.data(),
                             w.buffer.candidates->ids.data(),
                             chunk_error_base,
                             chunk_error->data(),
                             0.f,
                             vss::half_interval_widening(dim),
                             w.buffer.pending,
                             stream,
                             plan.half_probe ? w.buffer.candidates->rows.data() : nullptr,
                             plan.half_probe ? s.probe.half_error->data() : nullptr);
  }
  vss::merge_bound_candidates(st.acc_distances->mutable_view().data<float>(),
                              st.acc_neighbors->mutable_view().data<std::int64_t>(),
                              n_left,
                              k_join,
                              *w.buffer.candidates,
                              w.buffer.pending,
                              s.probe.bound->data(),
                              stream,
                              mr);
  refresh_code_limit(s.probe.bound->data());
  if (to_half && half_times()) {
    stream.sync();
    w.ht_merge += std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    ++w.ht_flushes;
  }
  if (to_half) { keep_half_contenders(*to_half); }
  w.buffer.clear(stream);
  if (dbg) { w.take_seconds += std::chrono::duration<double>(debug_mark() - t1).count(); }
}

bool sirius_physical_vector_join_stream::clustered_search::joins_group(std::int64_t m,
                                                                       std::int64_t n)
{
  return plan.group_launch &&
         (m <= plan.group_m_max || m * n <= plan.group_work_max || n <= plan.group_slice_rows);
}

void sirius_physical_vector_join_stream::clustered_search::launch_bounded(bounded_slice const& sl)
{
  if (acct != nullptr && sweep == 1) {
    acct->timed(
      acct->acc.filter_gpu, acct->acc.filter_launches, [&] { launch_bounded_untimed(sl); });
    return;
  }
  launch_bounded_untimed(sl);
}

void sirius_physical_vector_join_stream::clustered_search::launch_bounded_untimed(
  bounded_slice const& sl)
{
  if (plan.f16_bounded) {
    vss::bound_filter_f16(static_cast<std::uint16_t const*>(sl.x),
                          static_cast<float const*>(sl.x_sq),
                          sl.n,
                          sl.id_base,
                          s.probe.f16->data(),
                          probe_filter_sq(),
                          sl.rows,
                          sl.m,
                          dim,
                          code_limit_data(),
                          *w.buffer.candidates,
                          stream);
    return;
  }
  vss::bound_filter_int8(static_cast<std::int8_t const*>(sl.x),
                         static_cast<std::int32_t const*>(sl.x_sq),
                         sl.n,
                         sl.id_base,
                         sl.id_map,
                         s.probe.i8->data(),
                         s.probe.sq->data(),
                         sl.rows,
                         sl.m,
                         dim,
                         plan.codes_int8 ? code_limit_data() : s.probe.bound->data(),
                         *w.buffer.candidates,
                         stream);
}

std::int64_t sirius_physical_vector_join_stream::clustered_search::read_count()
{
  auto const total = w.buffer.read_count(stream);
  if (acct != nullptr) { acct->harvest(); }
  return total;
}

void sirius_physical_vector_join_stream::clustered_search::launch_deferred()
{
  if (!deferred.empty() && acct != nullptr && sweep == 1) {
    acct->timed(
      acct->acc.filter_gpu, acct->acc.filter_launches, [&] { launch_deferred_untimed(); });
    return;
  }
  launch_deferred_untimed();
}

void sirius_physical_vector_join_stream::clustered_search::launch_deferred_untimed()
{
  if (!deferred.empty()) {
    vss::bound_filter_group(
      deferred,
      plan.f16_bounded,
      plan.f16_bounded ? static_cast<void const*>(s.probe.f16->data())
                       : static_cast<void const*>(s.probe.i8->data()),
      plan.f16_bounded ? static_cast<void const*>(probe_filter_sq())
                       : static_cast<void const*>(s.probe.sq->data()),
      dim,
      plan.f16_bounded || plan.codes_int8 ? code_limit_data() : s.probe.bound->data(),
      *w.buffer.candidates,
      stream,
      mr);
    deferred.clear();
  }
}

// A single FLOAT16 or INT8 list holds its pairs through the pieces instead of re-scoring
// between them. Each row's bound falls to B_r of the lemma above gap_trim, from the k smallest
// codes held and its accumulator: the codes are of k distinct pairs, none in the accumulator,
// as a piece's rows are new and a rollback discards what was not committed. A pair past its
// limit has delta > B_r >= delta*_r, strictly past the k-th, and is dropped unread; the limit
// is applied to the next piece too. Each trim's B_r stands on its own, so seeing a pair in
// several trims changes nothing, and bounds only fall. All that is left reaches the last flush,
// or an earlier one when the buffer stays too full. The first piece's bound is infinite, so all
// its pairs pass, and the buffer has room for them. The same codes and U_r as the seed's bound.
void sirius_physical_vector_join_stream::clustered_search::hold_trim()
{
  if (w.buffer.pending == 0) { return; }
  account_scope const in_stage{acct, in_sweep(vector_join_account::rescore_trim), true};
  auto const t0          = debug_mark();
  auto const held_before = w.buffer.pending;
  w.bounded_emitted += w.buffer.pending - w.buffer.pairs_back;
  w.buffer.bound_from_codes(st.acc_distances->view().data<float>(),
                            n_left,
                            k_join,
                            s.probe.bound->data(),
                            code_terms(),
                            stream,
                            mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(s.probe.bound->data(),
                                w.buffer.gap_limit->data(),
                                static_cast<std::size_t>(n_left) * sizeof(float),
                                cudaMemcpyDeviceToDevice,
                                stream.get()));
  refresh_code_limit(s.probe.bound->data());
  w.buffer.keep_within(code_limit_data(), stream, mr);
  w.buffer.pairs_back = w.buffer.pending;
  w.buffer.rollback(stream);
  if (dbg) {
    auto const dt = std::chrono::duration<double>(debug_mark() - t0).count();
    w.trim_seconds += dt;
    std::fprintf(stderr,
                 "[vecjoin-phase] hold trim: %lld -> %lld held (%.3f s)\n",
                 static_cast<long long>(held_before),
                 static_cast<long long>(w.buffer.pending),
                 dt);
  }
}

/// What a flush of @p pending pairs allocates beside the buffer (flush_scratch()).
std::size_t sirius_physical_vector_join_stream::clustered_search::flush_bytes(
  std::int64_t pending) const
{
  return flush_scratch(pending,
                       n_left,
                       k_join,
                       plan.half_intervals,
                       plan.rescore && exact_source.pin_blocks != nullptr);
}

std::size_t sirius_physical_vector_join_stream::clustered_search::device_room()
{
  auto const free_bytes = mem_space->get_available_memory(stream);
  return free_bytes > kFlushMargin ? free_bytes - kFlushMargin : std::size_t{0};
}

void sirius_physical_vector_join_stream::clustered_search::move_pairs_to_host()
{
  if (w.buffer.pending == 0) { return; }
  account_scope const in_stage{acct, vector_join_account::pairs_to_host, true};
  auto const t0 = debug_mark();
  w.bounded_emitted += w.buffer.pending - w.buffer.pairs_back;
  w.buffer.pairs_back = 0;
  if (!w.buffer.moved_codes) {
    w.buffer.moved_codes.emplace(static_cast<std::size_t>(n_left * k_join), stream, mr);
    vss::fill_bound(w.buffer.moved_codes->data(),
                    n_left * k_join,
                    std::numeric_limits<float>::infinity(),
                    stream);
  }
  w.buffer.merge_moved_codes(n_left, k_join, s.probe.bound->data(), code_terms(), stream, mr);
  refresh_code_limit(s.probe.bound->data());
  w.buffer.keep_within(code_limit_data(), stream, mr);
  if (!w.buffer.host_pairs.reserve(w.buffer.pending, plan.pair_budget)) {
    w.buffer.pairs_back = w.buffer.pending;
    auto const need     = flush_bytes(w.buffer.pending);
    auto const room     = device_room();
    if (plan.budget_flush_refused || need > room) {
      throw std::runtime_error(
        std::format("[sirius_physical_vector_join_stream] vector join of '{}' and '{}' (k {}, "
                    "{} probes): {} pairs of this task wait on the host and {} more in the "
                    "buffer have nowhere to go. The host budget for waiting pairs is {} MiB "
                    "(half the host pool, less what the join already holds beside it), and a "
                    "flush needs about {} MiB with {} MiB free on the device. A larger host "
                    "pool or a smaller k may let it run.",
                    _request.left.table,
                    _request.right.table,
                    k_join,
                    _request.n_probes,
                    w.pairs_moved,
                    w.buffer.pending,
                    plan.pair_budget >> 20,
                    need >> 20,
                    room >> 20));
    }
    ++w.budget_flushes;
    w.buffer.rollback(stream);
    flush();
    return;
  }
  w.pairs_moved += w.buffer.move_pending_to_host(stream);
  ++w.pair_moves;
  if (dbg) { w.host_seconds += std::chrono::duration<double>(debug_mark() - t0).count(); }
}

// The task's end: every row's bound is final once the last pairs have moved, and each piece's
// flush trims against it.
void sirius_physical_vector_join_stream::clustered_search::bring_pairs_back()
{
  account_scope const in_stage{acct, vector_join_account::pairs_to_host, true};
  move_pairs_to_host();
  // The largest piece whose flush fits the room, found on the flush's own scratch, which grows
  // with the piece; never fewer pairs than the floor.
  auto const most    = std::min(kBackPiecePairs, w.buffer.candidates->capacity());
  auto const least   = std::min<std::int64_t>(std::int64_t{1} << 16, most);
  auto const room    = device_room();
  std::int64_t piece = least;
  for (std::int64_t lo = least, hi = most; lo <= hi;) {
    auto const mid = lo + (hi - lo) / 2;
    if (flush_bytes(mid) <= room) {
      piece = mid;
      lo    = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  std::int64_t filled = 0;
  auto flush_piece    = [&] {
    if (filled == 0) { return; }
    w.buffer.hold_back(filled, stream);
    flush();
    filled = 0;
  };
  while (!w.buffer.host_pairs.empty()) {
    auto const& block = w.buffer.host_pairs.front();
    for (std::int64_t at = 0; at < block.n;) {
      auto const take = std::min(block.n - at, piece - filled);
      w.buffer.copy_from_host(block, at, take, filled, stream);
      at += take;
      filled += take;
      if (filled == piece) { flush_piece(); }
    }
    w.buffer.host_pairs.drop_front();
  }
  flush_piece();
}

void sirius_physical_vector_join_stream::clustered_search::make_room()
{
  if (plan.hold_codes_pairs) {
    auto const before = w.buffer.pending;
    hold_trim();
    if (w.buffer.pending == before || w.buffer.pending > w.buffer.candidates->capacity() / 2) {
      flush();
    }
  } else if (plan.pairs_to_host &&
             (plan.pairs_to_host_forced || flush_bytes(w.buffer.pending) > device_room())) {
    move_pairs_to_host();
  } else {
    flush();
  }
}

// The slice is launched again after each change: the buffer's room, and the bound.
void sirius_physical_vector_join_stream::clustered_search::replay_slice(bounded_slice const& sl)
{
  while (true) {
    launch_bounded(sl);
    ++w.replay_launches;
    w.replay_padded += ((sl.n + 127) / 128) * ((sl.m + 127) / 128);
    auto const total = read_count();
    if (total <= w.buffer.candidates->capacity()) {
      w.buffer.pending = total;
      return;
    }
    auto const slice_pairs = total - w.buffer.pending;
    w.buffer.rollback(stream);
    if (w.buffer.pending > 0) {
      make_room();
      continue;
    }
    auto const want = slice_pairs + slice_pairs / 4;
    // A larger buffer takes only room the block's other steps do not need; past that the slice
    // is cut, whatever SIRIUS_VSS_PAIRS_TO_HOST says.
    bool const grows =
      static_cast<std::size_t>(want) * 16 + step_room(want) <=
      device_room() + static_cast<std::size_t>(w.buffer.candidates->capacity()) * 16;
    // A radius join over half-rounded rows cuts instead: its filter can pass most pairs, and
    // a buffer that only amortizes the flush need not grow (radius_join's first size).
    bool const cut_radius = radius_join && plan.half_intervals;
    if (sl.n > 1 && ((plan.cut_large_slices && plan.slice_cuts_forced) || !grows || cut_radius)) {
      ++w.slice_cuts;
      auto lo = sl;
      lo.n    = sl.n / 2;
      auto hi = sl;
      hi.x    = static_cast<std::byte const*>(sl.x) + static_cast<std::size_t>(lo.n) *
                                                     static_cast<std::size_t>(dim) *
                                                     (plan.f16_bounded ? 2 : 1);
      hi.x_sq = static_cast<std::byte const*>(sl.x_sq) + static_cast<std::size_t>(lo.n) * 4;
      hi.n    = sl.n - lo.n;
      hi.id_base += lo.n;
      if (hi.id_map != nullptr) { hi.id_map += lo.n; }
      replay_slice(lo);
      make_room();
      replay_slice(hi);
      return;
    }
    w.buffer.remake(want, stream, mr);
    st.candidates_grown = true;
  }
}

// The buffer's fill is read back once per group of slices, not per slice: a group that
// overflowed is rolled back to the count before it and replayed a slice at a time, first
// after the buffered pairs are merged, which tightens the bound, then into a bigger buffer.
void sirius_physical_vector_join_stream::clustered_search::check_group()
{
  if (group.empty()) { return; }
  account_scope const in_stage{acct, in_sweep(vector_join_account::filter)};
  launch_deferred();
  auto total = read_count();
  if (total > w.buffer.candidates->capacity()) {
    w.buffer.rollback(stream);
    for (auto const& sl : group) {
      replay_slice(sl);
    }
    total = w.buffer.pending;
  }
  w.buffer.pending = total;
  group.clear();
  if (plan.pairs_to_host_forced || w.buffer.pending > w.buffer.candidates->capacity() / 2 ||
      (radius_join && flush_pairs && w.buffer.pending > *flush_pairs)) {
    make_room();
  }
}

bool sirius_physical_vector_join_stream::clustered_search::check_launch(bounded_slice const& sl)
{
  if (!deferred.empty() || sl.n * sl.m < kCheckedLaunchPairs || _op.corpus_reread()) {
    return false;
  }
  check_group();
  return true;
}

}  // namespace sirius::op
