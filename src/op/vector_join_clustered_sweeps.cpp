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

// The passes of a clustered search over the corpus: the first pass that gives each probe row a
// bound, the second that filters under it, and the staging and read-ahead of the chunks each pass
// visits. It owns the state of the pass under way, the chunks kept between passes and the walk's
// queue. run() and run_pair() start the passes, and search_chunk() asks for its next chunk here.

#include "memory/out_of_memory.hpp"
#include "op/vector_join_account.hpp"
#include "op/vector_join_block_task.hpp"
#include "op/vector_join_candidate_buffer.hpp"
#include "op/vector_join_chunk_sources.hpp"
#include "op/vector_join_chunk_walk.hpp"
#include "op/vector_join_probe_codes.hpp"
#include "op/vector_join_search_plan.hpp"
#include "sirius_context.hpp"
#include "vss/bound_gemm.hpp"
#include "vss/cluster_fold.hpp"
#include "vss/cluster_lists.hpp"
#include "vss/device_accounting.hpp"
#include "vss/pinned_column.hpp"
#include "vss/routed_edges.hpp"
#include "vss/sirius_physical_vector_join_stream.hpp"

#include <cudf/column/column.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/error.hpp>

#include <cuda_runtime_api.h>

#include <cucascade/data/data_batch.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sirius::op {

/// A stage of the forward search, or first_bound while the nearest-cluster sweep runs.
int sirius_physical_vector_join_stream::clustered_search::in_sweep(int stage) const
{
  return sweep == 0 ? static_cast<int>(vector_join_account::first_bound) : stage;
}

void sirius_physical_vector_join_stream::clustered_search::release_staged(
  staged_vector_chunk& chunk)
{
  if (chunk.owner) {
    auto mut = chunk.owner->to_mutable();
    mut.rebind_stream(stream);
  }
  if (chunk.buffer) { chunk.buffer->set_stream(stream); }
  if (chunk.half) { chunk.half->set_stream(stream); }
  if (chunk.reader) { walk.hold(std::move(*chunk.reader)); }
  chunk = staged_vector_chunk{};
}

std::size_t sirius_physical_vector_join_stream::clustered_search::staged_rows_bytes(
  std::int64_t rows)
{
  return (static_cast<std::size_t>(rows + 4) * _lists->row_bytes() + 255) / 256 * 256;
}

staged_vector_chunk sirius_physical_vector_join_stream::clustered_search::stage_compact(
  std::size_t j)
{
  auto const rows = _lists->rows_in_chunk(static_cast<std::int64_t>(j));
  auto const bytes =
    staged_rows_bytes(rows) + (s.list_norms != nullptr ? static_cast<std::size_t>(rows) * 4 : 0);
  if (_op._sirius_ctx != nullptr) { _op._sirius_ctx->record_vector_join_corpus_stage(bytes); }
  if (pair_step == nullptr &&
      !vss::make_staging_room(nullptr, *mem_space, walk.stage_on(), bytes)) {
    vss::throw_staging_shortfall(
      *mem_space, bytes, "[sirius_physical_vector_join_stream] lists chunk " + std::to_string(j));
  }
  auto buffer     = std::make_unique<rmm::device_buffer>(bytes, walk.stage_on(), mr);
  auto* out       = static_cast<std::byte*>(buffer->data());
  auto const lock = vss::lock_host_list_chunk(*_lists, j, walk.stage_on());
  vss::copy_host_list_rows(*_lists, lock, 0, rows, out, walk.stage_on());
  if (s.list_norms != nullptr) {
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      out + staged_rows_bytes(rows),
      static_cast<std::byte const*>(s.list_norms) +
        static_cast<std::size_t>(static_cast<std::int64_t>(j) * _lists->chunk_rows) * 4,
      static_cast<std::size_t>(rows) * 4,
      cudaMemcpyDefault,
      walk.stage_on().get()));
  }
  // As the chunk sources do: the host waits on the copy while the device runs what the
  // previous chunk issued, and the copy is complete before anything reads it. The read lock
  // ends with it.
  walk.stage_on().sync();
  staged_vector_chunk staged{cudf::column_view{}, nullptr};
  staged.buffer = std::move(buffer);
  return staged;
}

bool sirius_physical_vector_join_stream::clustered_search::can_keep()
{
  return mem_space->make_reservation_or_null(mem_space->get_max_memory() / 12) != nullptr;
}

void sirius_physical_vector_join_stream::clustered_search::check_chunk_base(std::size_t j,
                                                                            std::int64_t chunk_base)
{
  if (chunk_base != static_cast<std::int64_t>(j) * _lists->chunk_rows) {
    throw std::runtime_error("[sirius_physical_vector_join_stream] lists chunk " +
                             std::to_string(j) + " starts at row " +
                             std::to_string(static_cast<std::int64_t>(j) * _lists->chunk_rows) +
                             " but its cluster runs at " + std::to_string(chunk_base));
  }
}

staged_vector_chunk sirius_physical_vector_join_stream::clustered_search::stage_next(std::size_t j)
{
  if (copy_compact) {
    if (auto it = kept.find(j); it != kept.end()) {
      auto chunk = std::move(it->second);
      kept.erase(it);
      return chunk;
    }
    return stage_compact(j);
  }
  auto& source = s.exact_lists_corpus ? *s.exact_lists_corpus
                 : plan.fp32_corpus   ? *_op._corpus_exact
                                      : *_op._corpus;
  if (direct) { return staged_vector_chunk{}; }
  return stage_for_fold(source, j, *mem_space, walk.stage_on(), stream);
}

/// As stage_next(), with the read of a streamed chunk on disk left to the read-ahead thread.
/// take_prefetched() waits for it.
void sirius_physical_vector_join_stream::clustered_search::prefetch(std::size_t j)
{
  account_scope const in_stage{acct, vector_join_account::chunk_stage};
  if (!walk.reads_ahead() || copy_compact || direct) {
    walk.prefetch(stage_next(j));
    note_staged_ahead(false);
    return;
  }
  vector_chunk_source* source = plan.fp32_corpus ? _op._corpus_exact.get() : _op._corpus.get();
  if (s.exact_lists_corpus) { source = &*s.exact_lists_corpus; }
  deferred_vector_chunk next;
  try {
    next = source->stage_deferred(j, *mem_space, walk.stage_on());
  } catch (std::exception const& e) {
    if (!memory::is_out_of_memory(e)) { throw; }
    if (acct != nullptr) { ++acct->acc.stage_fallbacks; }
    // As stage_for_fold(): from the task's own reservation, on its stream.
    next = deferred_vector_chunk{source->stage_for_task(j, *mem_space, stream), nullptr};
  }
  note_staged_ahead(walk.prefetch(std::move(next)));
}

void sirius_physical_vector_join_stream::clustered_search::note_staged_ahead(bool read_from_disk)
{
  if (_op._sirius_ctx != nullptr) {
    _op._sirius_ctx->record_vector_join_corpus_staged_ahead(read_from_disk);
  }
}

/// What the block's own steps may still need beside what it holds: the largest per-chunk step of
/// its model, the next chunk, and what the block keeps but has still to make (the candidate
/// buffer and the nearest-cluster sweep's per-row bounds). Without the model, a flush of a full
/// buffer. With @p grown_to, the steps beside a candidate buffer grown to that many pairs, the
/// buffer itself not counted.
std::size_t sirius_physical_vector_join_stream::clustered_search::step_room(std::int64_t grown_to)
{
  auto const first = std::max<std::int64_t>(std::int64_t{1} << 22, 4 * n_left * k_join);
  if (!_op.scanned_model_applies()) {
    return flush_bytes(grown_to > 0          ? grown_to
                       : w.buffer.candidates ? w.buffer.candidates->capacity()
                                             : first);
  }
  if (!plan.f16_bounded) { return fp32_step_room(); }
  auto const b =
    _op.scanned_block_estimate(static_cast<std::size_t>(n_left), static_cast<std::size_t>(k_join));
  auto transient = b.transient;
  if (grown_to > 0) {
    transient =
      std::max(transient, flush_bytes(grown_to) + (std::size_t{256} << 20) + b.chunk_half);
  }
  auto to_make = w.buffer.candidates ? 0 : b.candidates;
  // bound, code_limit, certain_limit and the strict radius: four floats a row.
  if (sweep == 0 && plan.any_bounded) { to_make += static_cast<std::size_t>(n_left) * 16; }
  return transient + to_make + _op._max_chunk_bytes;
}

/// step_room() for a scanned block searched in FP32 (a probe row outside half's range): a slice's
/// GEMM over the probe rows routed to it, folded in place, and the next chunk. It has no
/// candidate buffer and no flush.
std::size_t sirius_physical_vector_join_stream::clustered_search::fp32_step_room()
{
  auto const b =
    _op.scanned_block_estimate(static_cast<std::size_t>(n_left), static_cast<std::size_t>(k_join));
  auto const per_row = static_cast<std::size_t>(dim + 4) * sizeof(float) +
                       static_cast<std::size_t>(k_join) * (sizeof(float) + sizeof(std::int64_t));
  return b.chunk_prep + static_cast<std::size_t>(s.max_routed) * per_row + _op._max_chunk_bytes;
}

/// Whether chunk @p j may be queued: the block's model holds the chunk searched and the next, so
/// a read queued past them takes only room left over beside what the block's steps may need.
bool sirius_physical_vector_join_stream::clustered_search::room_to_read_ahead(
  vector_chunk_source const& source, std::size_t j)
{
  if (block != nullptr && block->read_ahead_off) { return false; }
  // A pair task's own room is for the chunk it searches and its steps (pair_task_bytes()); a
  // chunk after it goes only where no task's room is.
  if (pair_step != nullptr) {
    return mem_space->get_available_memory() >= source.chunk_bytes(j) + kFlushMargin;
  }
  return device_room() >= source.chunk_bytes(j) + step_room();
}

/// Queues the reads of the chunks after pass position @p ci, up to read_ahead_depth of them
/// beyond the one prefetch() stages, so the reader always has a chunk to read while the task
/// works. Each takes its device room now, on the task's thread; when there is none the queue
/// simply stays as short as it is.
void sirius_physical_vector_join_stream::clustered_search::read_further(std::size_t ci)
{
  if (!walk.reads_ahead() || walk.read_ahead_depth() < 2 || copy_compact || direct) { return; }
  account_scope const in_stage{acct, vector_join_account::chunk_stage};
  vector_chunk_source* source = plan.fp32_corpus ? _op._corpus_exact.get() : _op._corpus.get();
  if (s.exact_lists_corpus) { source = &*s.exact_lists_corpus; }
  // Position ci + 1 is prefetch()'s, taken at the end of this chunk from the queue's front when
  // it holds one.
  while (walk.queued() < walk.read_ahead_depth() && ci + 1 + walk.queued() < chunks->size()) {
    auto const j = (*chunks)[ci + 1 + walk.queued()];
    if (!room_to_read_ahead(*source, j)) { return; }
    deferred_vector_chunk next;
    try {
      next = source->stage_deferred(j, *mem_space, walk.stage_on());
    } catch (std::exception const& e) {
      if (!memory::is_out_of_memory(e)) { throw; }
      if (acct != nullptr) { ++acct->acc.stage_fallbacks; }
      return;
    }
    note_staged_ahead(walk.queue(std::move(next), j, false));
  }
  // SIRIUS_VSS_TEST_BLOCK_OOM_READ_AHEAD=1 (tests only): a probe block's attempt runs out of
  // memory as soon as it holds a chunk read ahead past the next.
  if (auto const* t = std::getenv("SIRIUS_VSS_TEST_BLOCK_OOM_READ_AHEAD");
      t != nullptr && std::string_view{t} == "1" && block != nullptr && walk.queued() != 0) {
    throw rmm::out_of_memory("injected probe block shortage holding chunks read ahead");
  }
  // Past this pass's last chunk the queue goes on into the next pass's, while the task ends this
  // pass and sets up the next (begin_sweep()).
  auto const* following = walk.following();
  if (following == nullptr || ci + 1 + (walk.queued() - walk.carried()) < chunks->size()) {
    return;
  }
  while (walk.queued() < walk.read_ahead_depth() && walk.carried() < following->size()) {
    auto const j = (*following)[walk.carried()];
    if (!room_to_read_ahead(*source, j)) { return; }
    deferred_vector_chunk next;
    try {
      next = source->stage_deferred(j, *mem_space, walk.stage_on());
    } catch (std::exception const& e) {
      if (!memory::is_out_of_memory(e)) { throw; }
      if (acct != nullptr) { ++acct->acc.stage_fallbacks; }
      return;
    }
    note_staged_ahead(walk.queue(std::move(next), j, true));
  }
}

/// Starts a pass at its first chunk: the one read ahead for it, if the queue went on into it
/// (read_further()), or staged now.
void sirius_physical_vector_join_stream::clustered_search::stage_first_of_pass()
{
  // What is queued is the previous pass's reads into this one.
  if (auto const carried = walk.start_pass_from_queue(*chunks); carried > 0) {
    if (_op._sirius_ctx != nullptr) {
      for (std::size_t i = 0; i < carried; ++i) {
        _op._sirius_ctx->record_vector_join_block_event(
          duckdb::SiriusContext::vector_join_block_event::chunk_read_across);
      }
    }
    return;
  }
  {
    account_scope const in_stage{acct, vector_join_account::chunk_wait};
    // What is still being read is only the previous pass's reads into this one, which go unused:
    // one that failed fails nothing, as this pass reads its chunks again.
    walk.wait_for_queued();
  }
  walk.drop_queued();
  account_scope const in_stage{acct, vector_join_account::chunk_stage};
  walk.prefetch(chunks->empty() ? staged_vector_chunk{} : stage_next((*chunks)[0]));
}

/// The chunk after pass position @p ci becomes the one take_prefetched() returns.
void sirius_physical_vector_join_stream::clustered_search::prefetch_after(std::size_t ci)
{
  account_scope const in_stage{acct, vector_join_account::chunk_stage};
  if (walk.prefetch_queued()) { return; }
  auto const next = (*chunks)[ci + 1];
  if (pair_step != nullptr && !room_to_read_ahead(walk_source(), next)) {
    // Staged in its own turn instead (search_chunk()).
    prefetch_waits = true;
    return;
  }
  prefetch(next);
}

/// Where a walk's chunks come from, as prefetch() and read_further() read them.
vector_chunk_source& sirius_physical_vector_join_stream::clustered_search::walk_source() const
{
  if (s.exact_lists_corpus) { return *s.exact_lists_corpus; }
  return plan.fp32_corpus ? *_op._corpus_exact : *_op._corpus;
}

staged_vector_chunk sirius_physical_vector_join_stream::clustered_search::take_prefetched()
{
  account_scope const in_stage{acct, vector_join_account::chunk_wait};
  if (acct != nullptr) { ++acct->acc.chunks; }
  auto chunk = walk.take_prefetched();
  vss::audit_device_accounting(
    "chunk staged", block != nullptr ? block - _op._blocks.data() : -1, *mem_space, stream);
  return chunk;
}

// A sample is a quarter of its cluster, at least eight times k rows (and 64) and at most the
// larger of that and kSeedSample: a sample near the whole cluster is the sweep again, on CUDA
// cores. Past kSeedSample rows the seed ranks it through device memory, not shared memory.
std::int64_t sirius_physical_vector_join_stream::clustered_search::seed_rows(std::int64_t size)
{
  auto const floor = std::max<std::int64_t>(64, 8 * k_join);
  return std::min(
    size,
    std::clamp<std::int64_t>(size / 4, floor, std::max<std::int64_t>(floor, vss::kSeedSample)));
}

void sirius_physical_vector_join_stream::clustered_search::seed_bound()
{
  std::vector<std::int64_t> first(static_cast<std::size_t>(n_left));
  std::vector<std::int32_t> count(static_cast<std::size_t>(n_left));
  std::int64_t max_count = 0;
  for (std::int64_t r = 0; r < n_left; ++r) {
    auto const c  = static_cast<std::size_t>(s.nearest_cluster[static_cast<std::size_t>(r)]);
    auto const lo = _lists->offsets[c];
    first[static_cast<std::size_t>(r)] = lo;
    count[static_cast<std::size_t>(r)] =
      static_cast<std::int32_t>(seed_rows(_lists->offsets[c + 1] - lo));
    max_count = std::max<std::int64_t>(max_count, count[static_cast<std::size_t>(r)]);
  }
  // Probe rows by nearest cluster, so the kernel reads one cluster's sample at a time.
  std::vector<std::int64_t> order(static_cast<std::size_t>(n_left));
  {
    std::vector<std::int64_t> at(_lists->offsets.size(), 0);
    for (std::int64_t r = 0; r < n_left; ++r) {
      ++at[static_cast<std::size_t>(s.nearest_cluster[static_cast<std::size_t>(r)]) + 1];
    }
    std::partial_sum(at.begin(), at.end(), at.begin());
    for (std::int64_t r = 0; r < n_left; ++r) {
      auto const c = static_cast<std::size_t>(s.nearest_cluster[static_cast<std::size_t>(r)]);
      order[static_cast<std::size_t>(at[c]++)] = r;
    }
  }
  rmm::device_uvector<std::int64_t> order_d(order.size(), stream, mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(order_d.data(),
                                order.data(),
                                order.size() * sizeof(std::int64_t),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  rmm::device_uvector<std::int64_t> first_d(first.size(), stream, mr);
  rmm::device_uvector<std::int32_t> count_d(count.size(), stream, mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(first_d.data(),
                                first.data(),
                                first.size() * sizeof(std::int64_t),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  CUDF_CUDA_TRY(cudaMemcpyAsync(count_d.data(),
                                count.data(),
                                count.size() * sizeof(std::int32_t),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  if (plan.f16_bounded) {
    vss::seed_bound_f16(static_cast<std::uint16_t const*>(_lists->device_vectors->data()),
                        s.probe.ip_row_zero_sq
                          ? s.probe.ip_row_zero_sq->data()
                          : static_cast<float const*>(_lists->row_sq_f32->data()),
                        s.probe.f16->data(),
                        probe_filter_sq(),
                        first_d.data(),
                        count_d.data(),
                        order_d.data(),
                        n_left,
                        dim,
                        static_cast<int>(k_join),
                        max_count,
                        s.probe.bound->data(),
                        stream,
                        mr);
    vss::float16_seed_upper_bound(s.probe.bound->data(),
                                  s.probe.sqf->data(),
                                  s.probe.half_error->data(),
                                  _lists->half_error,
                                  _lists->max_row_norm,
                                  dim,
                                  n_left,
                                  stream,
                                  ip);
  } else {
    vss::seed_bound_int8(static_cast<std::int8_t const*>(_lists->device_vectors->data()),
                         static_cast<std::int32_t const*>(_lists->row_sq->data()),
                         s.probe.i8->data(),
                         s.probe.sq->data(),
                         first_d.data(),
                         count_d.data(),
                         order_d.data(),
                         n_left,
                         dim,
                         static_cast<int>(k_join),
                         max_count,
                         s.probe.bound->data(),
                         stream,
                         mr);
    if (plan.codes_int8) {
      vss::int8_seed_upper_bound(s.probe.bound->data(),
                                 s.probe.code_error->data(),
                                 _lists->code_error,
                                 _lists->code_scale,
                                 n_left,
                                 stream);
    }
  }
  if (plan.rescore) {
    s.probe.code_limit.emplace(static_cast<std::size_t>(n_left), stream, mr);
    refresh_code_limit(s.probe.bound->data());
  }
}

// Where each stretch of a cluster of @p size rows ends, in rows from its start: the sample,
// then doubling; a last stretch under a quarter of the one before it joins that one.
std::vector<std::int64_t> sirius_physical_vector_join_stream::clustered_search::stretch_ends(
  std::int64_t size)
{
  std::vector<std::int64_t> ends;
  for (auto e = seed_rows(size);; e *= 2) {
    if (size - e < e / 4 + 1) {
      ends.push_back(size);
      return ends;
    }
    ends.push_back(e);
  }
}

/// Which chunks a pass reads and how: what a task needs at hand of a sweep the block is set for.
void sirius_physical_vector_join_stream::clustered_search::set_sweep(int which)
{
  sweep = which;
  if (sweep == 1 && !kept.empty()) {
    for (auto const& entry : kept) {
      kept_first.push_back(entry.first);
    }
    for (auto const j : s.needed_chunks) {
      if (kept.count(j) == 0) { kept_first.push_back(j); }
    }
  }
  chunks = plan.any_bounded && sweep == 0 ? &s.nearest_chunks
           : kept_first.empty()           ? &s.needed_chunks
                                          : &kept_first;
  // A sweep that reads the lists in place stages nothing. FP16 lists on the host are copied
  // in compact for sweep 0 as well (and widened on the device when it ranks in FP32), so that
  // copy can be kept.
  direct = _lists != nullptr &&
           (plan.int8_search || (plan.f16_bounded && (sweep == 1 || plan.seed)) || plan.f16_sweep0);
  widen_compact = plan.lists_on_host && plan.f16_bounded && sweep == 0 && !direct;
  copy_compact  = (direct && plan.lists_on_host) || widen_compact;
  // Sweep 0 over lossy rows only sets each probe row's bound, which sweep 1 re-searches past:
  // every cluster in one launch over the device lists (nearest_cluster_topk) instead of one
  // GEMM and top-k call per cluster, whose ~0.18 ms of host setup dwarfs its arithmetic once
  // each cluster has only tens of probe rows. SIRIUS_VSS_GROUPED_SWEEP0=0 keeps the calls.
  grouped_sweep0 = sweep == 0 && plan.rescore && !plan.seed && !plan.ranked_sweep0 &&
                   !radius_join && !ip && st.earlier_cut == nullptr && k_join <= 64 &&
                   !plan.lists_on_host &&
                   ((plan.int8_search && s.probe.i8) || (plan.f16_sweep0 && s.probe.f16)) && [] {
                     auto const* v = std::getenv("SIRIUS_VSS_GROUPED_SWEEP0");
                     return v == nullptr || std::string_view{v} != "0";
                   }();
}

/// Sets up a pass over the corpus: which chunks it reads and how, and the bounds it starts from.
void sirius_physical_vector_join_stream::clustered_search::begin_sweep(int which)
{
  set_sweep(which);
  // Host probe rows are gathered only by sweep 0, or by the first-met ranking in sweep 1.
  if (which == 1 && st.probe_rows_on_host && !plan.first_met && routed_queries) {
    routed_queries.reset();
  }
  stretches.clear();
  if (!building_for_pairs) { stage_first_of_pass(); }
  // Over a scanned corpus both sweeps stage the same chunks the same way, and sweep 1's are known
  // now: sweep 0's read-ahead runs on into them. SIRIUS_VSS_READ_AHEAD_ACROSS=0 stops it at the
  // pass's end.
  auto const* across_env = std::getenv("SIRIUS_VSS_READ_AHEAD_ACROSS");
  bool const across      = across_env == nullptr || std::string_view{across_env} != "0";
  walk.set_following(which == 0 && plan.any_bounded && _lists == nullptr && !building_for_pairs &&
                         across
                       ? &s.needed_chunks
                       : nullptr);
  if (sweep == 0 && plan.seed) { start_seeded_sweep0(); }
  if (sweep == 1) { start_sweep1(); }
  if (grouped_sweep0) { search_nearest_grouped(); }
}

/// Sweep 0's starting bound when it is seeded: infinite for lists on the host and a single list
/// without a seed (their first piece serves as the sample), the seed's otherwise; and the
/// candidate buffer.
void sirius_physical_vector_join_stream::clustered_search::start_seeded_sweep0()
{
  s.probe.bound.emplace(static_cast<std::size_t>(n_left), stream, mr);
  if (plan.lists_on_host || plan.list_no_seed) {
    vss::fill_bound(s.probe.bound->data(), n_left, std::numeric_limits<float>::infinity(), stream);
    if (plan.rescore) {
      s.probe.code_limit.emplace(static_cast<std::size_t>(n_left), stream, mr);
      refresh_code_limit(s.probe.bound->data());
    }
  } else {
    seed_bound();
  }
  w.buffer.candidates.emplace(
    std::max<std::int64_t>({std::int64_t{1} << 22,
                            4 * n_left * k_join,
                            plan.list_no_seed ? n_left * plan.running_bound_rows * 5 / 4 : 0}),
    stream,
    mr);
}

/// Merges what a seeded sweep 0 left, then sets sweep 1's starting bound, from sweep 0's answers
/// or the radius, the limits made from it, and the candidate buffer.
void sirius_physical_vector_join_stream::clustered_search::start_sweep1()
{
  if (plan.seed) {
    check_group();
    flush();
  }
  if (dbg && plan.seed) {
    std::string per_stretch;
    for (auto const p : w.stretch_pairs) {
      per_stretch += " " + std::to_string(p);
    }
    std::fprintf(stderr,
                 "[vecjoin-phase] sweep 0: %lld pairs passed, %lld merges, %zu stretches:%s\n",
                 static_cast<long long>(w.bounded_emitted),
                 static_cast<long long>(w.bounded_merges),
                 w.stretch_pairs.size(),
                 per_stretch.c_str());
  }
  phase("nearest-cluster sweep");
  s.probe.bound.emplace(static_cast<std::size_t>(n_left), stream, mr);
  if (radius_join) {
    auto const filter_bound = plan.scan_f16             ? half_radius_filter_bound()
                              : plan.f16_bounded && !ip ? half_lists_filter_bound()
                                                        : plan.radius_bound;
    vss::fill_bound(s.probe.bound->data(), n_left, filter_bound, stream);
  } else if (plan.first_met) {
    // No sweep came before: each row is bounded as the read reaches its first cluster.
    vss::fill_bound(s.probe.bound->data(), n_left, std::numeric_limits<float>::infinity(), stream);
  } else if (plan.rescore && !plan.seed) {
    // A scanned corpus re-scored sweep 0's answers chunk by chunk, while each was staged.
    if (_lists != nullptr && !plan.sweep0_bound_from_codes) {
      vss::exact_distances(s.search_queries.data_handle(),
                           nullptr,
                           k_join,
                           st.acc_neighbors->view().data<std::int64_t>(),
                           st.acc_distances->mutable_view().data<float>(),
                           n_left * k_join,
                           exact_source,
                           dim,
                           stream,
                           mr,
                           nullptr,
                           0.f,
                           ip);
    }
    vss::row_max_bound(
      st.acc_distances->view().data<float>(), n_left, k_join, s.probe.bound->data(), stream);
    if (plan.sweep0_bound_from_codes) {
      vss::float16_seed_upper_bound(s.probe.bound->data(),
                                    s.probe.sqf->data(),
                                    s.probe.half_error->data(),
                                    _lists->half_error,
                                    _lists->max_row_norm,
                                    dim,
                                    n_left,
                                    stream,
                                    false);
    }
    vss::fill_misses(st.acc_distances->mutable_view().data<float>(),
                     st.acc_neighbors->mutable_view().data<std::int64_t>(),
                     n_left * k_join,
                     stream);
  } else {
    vss::kth_distance_bound(
      st.acc_distances->view().data<float>(), n_left, k_join, s.probe.bound->data(), stream);
  }
  if (plan.rescore) {
    s.probe.code_limit.emplace(static_cast<std::size_t>(n_left), stream, mr);
    refresh_code_limit(s.probe.bound->data());
  }
  if (plan.skip_certain) {
    s.probe.certain_limit.emplace(static_cast<std::size_t>(n_left), stream, mr);
    // A pair skips its re-score only when its code distance proves D <= b (1 - 2 rho), rho
    // the re-score's relative error: its FP32 distance is then below b, so the join returns
    // exactly the pairs whose FP32 distance is within the radius.
    auto const rho = 1.01 * (static_cast<double>((dim + 31) / 32) + 7) * 0x1p-24;
    rmm::device_uvector<float> strict(static_cast<std::size_t>(n_left), stream, mr);
    vss::fill_bound(
      strict.data(), n_left, static_cast<float>(plan.radius_bound * (1 - 2 * rho)), stream);
    code_limits(strict.data(), s.probe.certain_limit->data(), true);
  }
  // A radius join's buffer only has to amortize the flush that appends it to the result.
  if (!building_for_pairs) {
    w.buffer.candidates.emplace(
      radius_join ? std::int64_t{1} << 22
                  : std::max<std::int64_t>(std::int64_t{1} << 22, 4 * n_left * k_join),
      stream,
      mr);
  }
}

/// Sweep 0 over device lists as one grouped ranking of each row's nearest cluster.
void sirius_physical_vector_join_stream::clustered_search::search_nearest_grouped()
{
  auto const& edge_begin    = s.routed->edge_begin;
  auto const& nearest_edges = s.routed->nearest_edges;
  // Each cluster is contiguous in the device lists, so one task group covers it whole.
  std::vector<vss::nearest_task> tasks;
  auto const& offsets = _lists->offsets;
  for (std::size_t c = 0; c + 1 < offsets.size(); ++c) {
    auto const nearest = static_cast<std::int64_t>(nearest_edges[c]);
    auto const n_rows  = offsets[c + 1] - offsets[c];
    if (nearest == 0 || n_rows == 0) { continue; }
    for (std::int64_t e = 0; e < nearest; e += vss::kNearestTaskProbes) {
      tasks.push_back(
        {offsets[c],
         n_rows,
         edge_begin[c] + e,
         static_cast<std::int32_t>(std::min<std::int64_t>(vss::kNearestTaskProbes, nearest - e)),
         offsets[c]});
    }
    w.scanned_pairs += n_rows * nearest;
  }
  rmm::device_uvector<vss::nearest_task> device_tasks(tasks.size(), stream, mr);
  // From a pageable vector, so the copy has completed when the call returns.
  CUDF_CUDA_TRY(cudaMemcpyAsync(device_tasks.data(),
                                tasks.data(),
                                tasks.size() * sizeof(vss::nearest_task),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  bool const f16 = !plan.int8_search;
  vss::nearest_cluster_topk(
    device_tasks.data(),
    static_cast<std::int64_t>(tasks.size()),
    f16,
    _lists->device_vectors->data(),
    static_cast<std::int64_t>(_lists->row_bytes()),
    f16 ? static_cast<void const*>(_lists->row_sq_f32->data()) : _lists->row_sq->data(),
    s.routed_rows,
    f16 ? static_cast<void const*>(s.probe.f16->data()) : s.probe.i8->data(),
    f16 ? static_cast<void const*>(s.probe.sqf->data()) : s.probe.sq->data(),
    k_join,
    st.acc_distances->mutable_view().data<float>(),
    st.acc_neighbors->mutable_view().data<std::int64_t>(),
    stream);
}

void sirius_physical_vector_join_stream::clustered_search::run_stretches()
{
  // The stretched sweep 0: round i filters stretch i of every cluster, under the bounds the
  // merge after round i - 1 left (the seed for round 0). The device lists stay put, so the
  // pieces' rows are where the slices left them. A group grows past bounded_group slices while
  // even all of its pairs would fit the buffer, so it cannot overflow: with few probe rows a
  // round is a few launches, not one per bounded_group clusters (10k probes, 4,096 clusters:
  // 16 checks a round, each reading the buffer's fill back).
  for (auto const& round : stretches) {
    auto const emitted_before = w.bounded_emitted;
    std::int64_t group_pairs  = 0;  // the group's pairs, were every one to pass
    for (auto const& piece : round) {
      if (joins_group(piece.m, piece.n)) {
        deferred.push_back(piece);
      } else {
        launch_bounded(piece);
      }
      ++w.bounded_launches;
      w.bounded_padded += ((piece.n + 127) / 128) * ((piece.m + 127) / 128);
      group.push_back(piece);
      group_pairs += piece.m * piece.n;
      if (group.size() >= plan.bounded_group &&
          group_pairs > w.buffer.candidates->capacity() - w.buffer.pending) {
        check_group();
        group_pairs = 0;
      } else if (check_launch(piece)) {
        group_pairs = 0;
      }
    }
    check_group();
    flush();
    if (dbg) { w.stretch_pairs.push_back(w.bounded_emitted - emitted_before); }
  }
}

/// The bound a radius join's FP16 filter over a scanned corpus runs under. A pair the FP32
/// answer keeps (sqrtf(D) <= eps) has D below the square of the next float past eps, and its
/// squared distance in exact arithmetic within D's rounding, for FP32 sums of the d terms in any
/// order: the filter limit of this bound admits it (vss::float16_bound_limit()).
float sirius_physical_vector_join_stream::clustered_search::half_radius_filter_bound() const
{
  auto const next = static_cast<double>(std::nextafter(plan.search_radius, INFINITY));
  auto const sums = 1.01 * static_cast<double>(dim + 4) * 0x1p-24;
  return std::nextafter(static_cast<float>(next * next * (1 + 2 * sums)), INFINITY);
}

/// The bound a radius join's filter over FLOAT16 lists runs under. A pair the re-score keeps
/// (D <= plan.radius_bound) has its squared distance in exact arithmetic within D's rounding, the
/// allowance half_radius_filter_bound() makes: the filter limit of this bound admits it.
float sirius_physical_vector_join_stream::clustered_search::half_lists_filter_bound() const
{
  auto const sums = 1.01 * static_cast<double>(dim + 4) * 0x1p-24;
  return std::nextafter(static_cast<float>(static_cast<double>(plan.radius_bound) * (1 + 2 * sums)),
                        INFINITY);
}

}  // namespace sirius::op
