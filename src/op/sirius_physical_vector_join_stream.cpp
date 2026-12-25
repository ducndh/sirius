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
#include "memory/device_transfer.hpp"
#include "memory/out_of_memory.hpp"
#include "op/scan/sirius_gpu_scan_operator.hpp"
#include "op/sirius_physical_partition_consumer_operator.hpp"
#include "op/vector_join_account.hpp"
#include "op/vector_join_admission_ticket.hpp"
#include "op/vector_join_block_task.hpp"
#include "op/vector_join_candidate_buffer.hpp"
#include "op/vector_join_chunk_walk.hpp"
#include "op/vector_join_search_plan.hpp"
#include "op/vector_join_switches.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "sirius_context.hpp"
#include "vss/bound_gemm.hpp"
#include "vss/cluster_lists.hpp"
#include "vss/device_accounting.hpp"
#include "vss/routed_edges.hpp"

#include <cudf/column/column.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/device_buffer.hpp>

#include <nvtx3/nvtx3.hpp>

#include <cucascade/data/data_batch.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <typeinfo>
#include <utility>
#include <vector>

namespace sirius::op {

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

/// SIRIUS_VSS_TEST_BLOCK_OOM_ROWS=<rows> (tests only): every attempt at a probe block of more
/// rows runs out of memory once its search is done, as one whose answer does not fit would; with
/// SIRIUS_VSS_TEST_BLOCK_OOM_CUDA=1 as libcudf reports a temporary that does not fit.
/// SIRIUS_VSS_TEST_BLOCK_OOM_PARTIAL=1 (tests only): a block's first attempt does, if it holds
/// less than all the device it could be given.
void sirius_physical_vector_join_stream::clustered_search::test_block_out_of_memory() const
{
  auto const* v    = std::getenv("SIRIUS_VSS_TEST_BLOCK_OOM_ROWS");
  auto const limit = v != nullptr ? std::atoll(v) : 0LL;
  if (limit > 0 && block != nullptr && block->rows > limit) {
    if (std::getenv("SIRIUS_VSS_TEST_BLOCK_OOM_CUDA") != nullptr) {
      throw cudf::cuda_error("probe block test: a temporary does not fit",
                             cudaErrorMemoryAllocation);
    }
    throw rmm::out_of_memory("probe block test: out of memory after the block's search");
  }
  auto const* partial = std::getenv("SIRIUS_VSS_TEST_BLOCK_OOM_PARTIAL");
  if (partial != nullptr && std::string_view{partial} == "1" && block != nullptr &&
      !tl_block_whole_device && block->ooms == 0) {
    throw rmm::out_of_memory("probe block test: out of memory short of the whole device");
  }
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
    } catch (std::exception const& e) {
      if (memory::is_out_of_memory(e)) { read_ahead_off_if_held(); }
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

std::unique_ptr<operator_data> sirius_physical_vector_join_stream::execute(
  const operator_data& input_data, ::cuda::stream_ref stream)
{
  try {
    return execute_once(input_data, stream);
  } catch (row_past_half_range const& e) {
    SIRIUS_LOG_INFO("{}", e.what());
  }
  stream.sync();
  return execute_once(input_data, stream);
}

std::unique_ptr<operator_data> sirius_physical_vector_join_stream::execute_once(
  const operator_data& input_data, ::cuda::stream_ref stream_ref)
{
  auto const* join_in = dynamic_cast<const vector_join_stream_input*>(&input_data);
  if (join_in == nullptr || !join_in->block() || join_in->get_gpu_memory_space() == nullptr) {
    return execute_task(input_data, stream_ref);
  }
  auto& space = *join_in->get_gpu_memory_space();
  if (join_in->pair_step()) { return execute_pair_step(*join_in, space, stream_ref); }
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
  } catch (std::exception const& e) {
    if (tl_block_cut_in_task || !memory::is_out_of_memory(e)) { throw; }
    vss::audit_device_accounting(
      "out of memory", static_cast<long long>(*join_in->block()), space, stream_ref);
    note_block_out_of_memory(
      *join_in, admitted, space, stream_ref, std::exchange(tl_probe_split_read_failed, false));
    throw;
  }
}

std::unique_ptr<operator_data> sirius_physical_vector_join_stream::execute_pair_step(
  vector_join_stream_input const& input,
  ::cucascade::memory::memory_space& space,
  ::cuda::stream_ref stream)
{
  auto const admitted      = read_admission(space, stream);
  auto const reading_ahead = [&] {
    std::lock_guard<std::mutex> lg(_op_mutex);
    return !_blocks[*input.block()].read_ahead_off;
  };
  bool const read_ahead = reading_ahead();
  try {
    return execute_task(input, stream);
  } catch (memory::host_staging_out_of_memory const&) {
    throw;
  } catch (std::exception const& e) {
    // An attempt that ran short reading ahead runs again without.
    if (!memory::is_out_of_memory(e) || read_ahead != reading_ahead()) { throw; }
    auto const what =
      note_pair_out_of_memory(input, admitted, space.get_max_memory()) + " (" + e.what() + ")";
    // The engine sizes the retry's reservation by what was refused.
    if (auto const* refused = dynamic_cast<cucascade::memory::cucascade_out_of_memory const*>(&e)) {
      throw cucascade::memory::cucascade_out_of_memory(what,
                                                       refused->error_kind,
                                                       refused->requested_bytes,
                                                       refused->global_usage,
                                                       refused->pool_handle);
    }
    throw rmm::out_of_memory(what);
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

  if (join_in->builds_lists()) { return run_lists_task(*join_in); }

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
