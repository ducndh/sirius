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

// The load of a probe block's rows, from the engine's batches or from the probe table's splits, to
// the device or to host memory. It fills the row members of block_state and takes nothing else of
// the block; execute_task() and run_build_step() call load_rows() before any search.

#include "cuda/vss/cudf_raft_interop.hpp"
#include "downgrade/memory_room.hpp"
#include "log/logging.hpp"
#include "memory/host_reservation.hpp"
#include "memory/out_of_memory.hpp"
#include "memory/sirius_memory_reservation_manager.hpp"
#include "op/vector_join_account.hpp"
#include "op/vector_join_block_task.hpp"
#include "op/vector_join_chunk_sources.hpp"
#include "op/vector_join_switches.hpp"
#include "sirius_context.hpp"
#include "vss/block_host_rows.hpp"
#include "vss/device_accounting.hpp"
#include "vss/host_lanes.hpp"
#include "vss/sirius_physical_vector_join_stream.hpp"
#include "vss/vector_join.hpp"

#include <cudf/utilities/error.hpp>

#include <raft/core/device_mdspan.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/error.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <cucascade/data/data_batch.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_reservation_manager.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <format>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace sirius::op {

namespace {

/// Splits of a probe read from its table that a block's load reads at once
/// (SIRIUS_VSS_PROBE_LOAD_READS, 1 to 8; 1 reads them one by one). One split's read alternates
/// between the drive and the device, so a single reader leaves each idle half the time. By
/// default a threshold join's block reads one split per 8 CPUs the process may run on
/// (usable_cpus()), from 2 to 8, as many as the device has room for (load_pieces_concurrently());
/// any other block reads them one by one.
std::size_t probe_load_reads(bool threshold)
{
  auto const* v = std::getenv("SIRIUS_VSS_PROBE_LOAD_READS");
  if (v != nullptr) { return std::clamp<std::size_t>(std::strtoull(v, nullptr, 10), 1, 8); }
  return threshold ? std::clamp<std::size_t>(vss::usable_cpus() / 8, 2, 8) : std::size_t{1};
}

}  // namespace

// Held for the whole task: every corpus chunk is searched against this probe chunk. A copy
// staged back from the host is freed on the compute stream (the chunk sources rebind it), so
// dropping it as the task returns, before the task's stream sync, is ordered behind the searches.
// A block's pieces are copied into one probe matrix, each chunk dropped once copied. A flat
// buffer because rows x dim can pass what a list column's child holds (a third of a 186 GB device
// plans ~4M rows, past 2^31 values at 1,024-d).
void sirius_physical_vector_join_stream::block_task::load_rows()
{
  account_scope const in_stage{acct, vector_join_account::probe_load, true};
  // Every pass of a block over a scanned corpus reads the corpus again, so the rows a block holds
  // set the cost, and a block's FP32 rows are its largest part on the device (4 KB of ~10 KB a
  // row at 1,024-d). The filter reads their FP16 copy; only routing, rounding and the re-score
  // read FP32, a piece or a few rows at a time. So they stay on the host, as engine batches in
  // the pool that are idle between those reads and go with this object however the task ends.
  auto const load_start = std::chrono::steady_clock::now();
  if (block != nullptr && _op.block_rows_on_host() && _op._host_rows_repo != nullptr) {
    auto const hosts = _op._sirius_ctx->get_memory_manager().get_memory_spaces_for_tier(
      cucascade::memory::Tier::HOST);
    st.host_rows = std::make_unique<vss::block_host_rows>(
      *_op._host_rows_repo,
      const_cast<cucascade::memory::memory_space&>(*hosts.front()),
      *_op._sirius_ctx,
      block->rows,
      dim,
      stream);
    // SIRIUS_VSS_TEST_NO_HOST_ROOM=1 (tests only): the pool has no room for the block's rows.
    auto const* no_room     = std::getenv("SIRIUS_VSS_TEST_NO_HOST_ROOM");
    bool const test_no_room = no_room != nullptr && std::string_view{no_room} == "1";
    st.probe_rows_on_host   = !test_no_room && st.host_rows->make_room_for_rows();
    auto const room_end     = std::chrono::steady_clock::now();
    std::size_t reading     = 0;
    double read_s = 0.0, append_s = 0.0;
    auto const reads = _op._probe_splits != nullptr
                         ? probe_load_reads(_request.mode == vss::vector_join_mode::threshold)
                         : std::size_t{1};
    try {
      if (reads > 1 && st.probe_rows_on_host && block->pieces.size() > 1) {
        st.probe_rows_on_host = load_pieces_concurrently(
          0, reads, reading, read_s, append_s, [&](float const* rows, std::int64_t n) {
            return st.host_rows->append(rows, n);
          });
      } else {
        for (auto piece = block->pieces.begin();
             st.probe_rows_on_host && piece != block->pieces.end();
             ++piece) {
          reading               = piece->chunk;
          auto const t0         = std::chrono::steady_clock::now();
          auto const chunk      = _op._probe->stage_for_task(piece->chunk, *mem_space, stream);
          auto const rows       = vss::list_column_as_dataset_view(chunk.view, dim);
          auto const t1         = std::chrono::steady_clock::now();
          st.probe_rows_on_host = st.host_rows->append(rows.data_handle() + piece->begin * dim,
                                                       piece->end - piece->begin);
          read_s += std::chrono::duration<double>(t1 - t0).count();
          append_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        }
      }
    } catch (std::exception const& e) {
      if (!memory::is_out_of_memory(e)) { throw; }
      auto const* source         = dynamic_cast<source_chunk_source const*>(_op._probe.get());
      tl_probe_split_read_failed = source != nullptr && source->deferred(reading);
      throw;
    }
    // No room in the pool, even after spilling what the engine may: the search is the same with
    // the rows on the device, where a real shortage is the engine's to retry.
    if (!st.probe_rows_on_host) {
      st.host_rows.reset();
      _op._sirius_ctx->record_vector_join_block_on_device();
      SIRIUS_LOG_WARN(
        "[sirius_physical_vector_join_stream] no room in the host pool for a block of {} probe "
        "rows; keeping them on the device",
        block->rows);
    }
    if (std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
      auto* source = dynamic_cast<source_chunk_source*>(_op._probe.get());
      auto const read =
        source != nullptr ? source->take_read_time() : std::pair<double, std::size_t>{0.0, 0};
      std::fprintf(
        stderr,
        "[vecjoin-phase] block rows to host    %8.3f s (%zu reads from the source, %.3f s)\n",
        std::chrono::duration<double>(std::chrono::steady_clock::now() - load_start).count(),
        read.second,
        read.first);
      auto const now = std::chrono::steady_clock::now();
      std::fprintf(stderr,
                   "[vecjoin-phase] block load %lld: %lld rows, %.2f GB, room %.3f s, reads %.3f "
                   "s, appends %.3f s, after room %.3f s (%zu reads at once, room made first)\n",
                   join_in->block() ? static_cast<long long>(*join_in->block()) : -1LL,
                   static_cast<long long>(block->rows),
                   static_cast<double>(block->rows) * static_cast<double>(dim) * 4.0 / 1e9,
                   std::chrono::duration<double>(room_end - load_start).count(),
                   read_s,
                   append_s,
                   std::chrono::duration<double>(now - room_end).count(),
                   reads);
    }
  }
  if (block == nullptr) {
    st.staged_probe = _op._probe->stage_for_task(left_idx, *mem_space, stream);
  } else if (!st.probe_rows_on_host) {
    if (_op._probe_splits != nullptr && _op.block_rows_on_host()) { room_for_rows_on_device(); }
    st.block_probe.emplace(static_cast<std::size_t>(block->rows * dim), stream, mr);
    std::size_t at = 0;
    auto to_device = [&](float const* rows, std::int64_t n) {
      auto const values = static_cast<std::size_t>(n * dim);
      CUDF_CUDA_TRY(cudaMemcpyAsync(st.block_probe->data() + at,
                                    rows,
                                    values * sizeof(float),
                                    cudaMemcpyDeviceToDevice,
                                    stream.get()));
      stream.sync();
      at += values;
      return true;
    };
    auto const reads    = _op._probe_splits != nullptr
                            ? probe_load_reads(_request.mode == vss::vector_join_mode::threshold)
                            : std::size_t{1};
    std::size_t reading = 0;
    double read_s = 0.0, append_s = 0.0;
    if (reads > 1 && block->pieces.size() > 1) {
      load_pieces_concurrently(0, reads, reading, read_s, append_s, to_device);
    } else {
      for (auto const& piece : block->pieces) {
        auto const chunk = _op._probe->stage_for_task(piece.chunk, *mem_space, stream);
        auto const rows  = vss::list_column_as_dataset_view(chunk.view, dim);
        to_device(rows.data_handle() + piece.begin * dim, piece.end - piece.begin);
      }
    }
  }
  if (block != nullptr && _op._probe_splits != nullptr) { record_load_peak(); }
  st.queries = block != nullptr
                 ? raft::make_device_matrix_view<float const, std::int64_t>(
                     st.probe_rows_on_host ? nullptr : st.block_probe->data(), block->rows, dim)
                 : vss::list_column_as_dataset_view(st.staged_probe.view, dim);
  n_left     = static_cast<std::int64_t>(st.queries.extent(0));
  st.n_left  = n_left;
}

/// The block's pieces read by up to @p reads threads at once, and handed to @p append in order
/// on this thread as each comes in; false from it stops the load, and the call returns false. A
/// thread starts a read only while the device has room for it beside every reservation, and
/// takes a reservation of one read for it; where the engine tracks reservations per thread, the
/// read's allocations are charged to it. The engine charges a free to the freeing thread's
/// reservation, so a thread keeps its piece, and its reservation, until the piece is appended,
/// and frees it itself before this thread goes on. A piece no thread has taken when this thread
/// needs it is read here, under the block's reservation, as without the switch; so is one whose
/// read ran out of memory on a thread, and no thread starts another read for the block after
/// that. Any other error of a read is rethrown here, @p reading naming its chunk.
template <typename Append>
bool sirius_physical_vector_join_stream::block_task::load_pieces_concurrently(
  std::size_t first_piece,
  std::size_t reads,
  std::size_t& reading,
  double& read_s,
  double& append_s,
  Append&& append)
{
  bool appended      = true;
  auto const& pieces = block->pieces;
  int device         = 0;
  CUDF_CUDA_TRY(cudaGetDevice(&device));
  std::mutex m;
  std::condition_variable cv;
  std::size_t next_read = first_piece, next_append = first_piece, in_flight = 0;
  bool stop = false;
  // Set once this thread appends no more: a thread then frees the piece it keeps.
  bool released        = false;
  auto const n_threads = std::min(reads, pieces.size() - first_piece);
  auto const one_read  = std::max<std::size_t>(_op._probe_read_bytes, 1);
  std::map<std::size_t, staged_vector_chunk> done;
  std::exception_ptr error;
  std::size_t error_piece = 0;
  double busy             = 0.0;
  std::set<std::size_t> handed_back;
  bool const report = std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr;
  // What the readers' own reservations still held allocated as each ended.
  std::atomic<std::size_t> left_on_readers{0};
  // Reads in flight whose allocations no reservation of their own holds.
  std::size_t bare = 0;
  using manager    = memory::sirius_memory_reservation_manager;
  auto* const gpu =
    mem_space->get_memory_resource_as<cucascade::memory::reservation_aware_resource_adaptor>();
  auto const block_allocated_before = report && gpu != nullptr
                                        ? gpu->get_allocated_bytes(::cuda::stream_ref{stream.get()})
                                        : std::size_t{0};
  bool const per_thread             = manager::gpu_allocation_tracking_scope(*mem_space) !=
                          manager::allocation_tracking_scope::PER_STREAM;
  auto* const ctx = _op._sirius_ctx;
  // Called under m.
  auto room = [&] {
    auto const dev = vss::read_device_accounting(*mem_space, ::cuda::stream_ref{stream.get()});
    return dev.max >= dev.reserved + dev.outside + (bare + 2) * one_read;
  };
  // A reader's wait for memory ends when the query stops, as one on the task's thread does, and
  // when the load is left, so that the task never joins a reader that waits for memory.
  auto const query_stopped = parallel::memory_room::stop_scope::bound();
  std::atomic<bool> leaving{false};
  auto work = [&] {
    parallel::memory_room::stop_scope const stop_waits{
      [&] { return leaving.load() || (query_stopped && query_stopped()); }};
    cudaSetDevice(device);
    for (;;) {
      std::size_t i = 0;
      bool charged  = false;
      {
        std::unique_lock<std::mutex> lock(m);
        std::unique_ptr<cucascade::memory::reservation> own;
        for (;;) {
          if (stop || next_read >= pieces.size()) { return; }
          if (next_read < next_append + reads && room() &&
              (own = mem_space->make_reservation_or_null(one_read)) != nullptr) {
            break;
          }
          cv.wait_for(lock, std::chrono::milliseconds(20));
        }
        i = next_read++;
        ++in_flight;
        // Per stream, the read's allocations are the stream's: the block's.
        charged =
          per_thread && gpu != nullptr &&
          gpu->attach_reservation_to_tracker(::cuda::stream_ref{stream.get()}, std::move(own));
        if (!charged) { ++bare; }
      }
      struct detach_on_exit {
        cucascade::memory::reservation_aware_resource_adaptor* gpu;
        ::cuda::stream_ref stream;
        bool charged;
        std::atomic<std::size_t>* left;
        ~detach_on_exit()
        {
          if (!charged) { return; }
          *left += gpu->get_allocated_bytes(stream);
          gpu->reset_stream_reservation(stream);
        }
      } const detach{gpu, ::cuda::stream_ref{stream.get()}, charged, &left_on_readers};
      auto const t0 = std::chrono::steady_clock::now();
      try {
        // SIRIUS_VSS_TEST_PROBE_READER_DELAY_MS (tests only): a thread waits this long before it
        // reads an odd piece of the block, so the piece after it comes in first.
        if (auto const* delay = std::getenv("SIRIUS_VSS_TEST_PROBE_READER_DELAY_MS");
            delay != nullptr && (i - first_piece) % 2 == 1) {
          std::this_thread::sleep_for(std::chrono::milliseconds(std::strtoll(delay, nullptr, 10)));
        }
        // SIRIUS_VSS_TEST_PROBE_READER_OOM=1 (tests only): every read on a thread runs out of
        // device memory.
        if (auto const* oom = std::getenv("SIRIUS_VSS_TEST_PROBE_READER_OOM");
            oom != nullptr && std::string_view{oom} == "1") {
          throw rmm::out_of_memory("injected out of memory reading a probe split on a thread");
        }
        // SIRIUS_VSS_TEST_PROBE_READER_ERROR=1 (tests only): a thread's read of an odd piece
        // fails with an error other than out of memory.
        if (auto const* fail = std::getenv("SIRIUS_VSS_TEST_PROBE_READER_ERROR");
            fail != nullptr && std::string_view{fail} == "1" && (i - first_piece) % 2 == 1) {
          throw std::runtime_error("injected error reading a probe split on a thread");
        }
        // SIRIUS_VSS_TEST_PROBE_READER_HOST_WAIT=1 (tests only): a thread's read of an even piece
        // first holds 2 MiB of a HOST space and waits for more than the rest, which only a stop
        // ends, or 60 s.
        if (auto const* wait = std::getenv("SIRIUS_VSS_TEST_PROBE_READER_HOST_WAIT");
            wait != nullptr && std::string_view{wait} == "1" && (i - first_piece) % 2 == 0 &&
            ctx != nullptr) {
          auto& memory = ctx->get_memory_manager();
          auto* host   = const_cast<cucascade::memory::memory_space*>(
            memory.get_memory_spaces_for_tier(cucascade::memory::Tier::HOST).front());
          auto const held  = host->make_reservation_or_null(std::size_t{2} << 20);
          auto const until = std::chrono::steady_clock::now() + std::chrono::seconds(60);
          cucascade::memory::any_memory_space_in_tier_with_preference const request(
            cucascade::memory::Tier::HOST, static_cast<std::size_t>(host->get_device_id()));
          static_cast<void>(sirius::memory::reserve_host_memory(
            memory,
            request,
            host->get_max_memory() - (std::size_t{2} << 20) + 1,
            [until] {
              if (std::chrono::steady_clock::now() > until) {
                throw std::runtime_error("the injected wait for host memory was not stopped");
              }
            },
            ctx->get_memory_room()));
        }
        auto chunk = _op._probe->stage_for_task(pieces[i].chunk, *mem_space, stream);
        stream.sync();
        std::unique_lock<std::mutex> lock(m);
        busy += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        auto const kept = done.emplace(i, std::move(chunk)).first;
        --in_flight;
        if (!charged) { --bare; }
        if (ctx != nullptr) {
          ctx->record_vector_join_block_event(
            duckdb::SiriusContext::vector_join_block_event::probe_read_beside);
        }
        cv.notify_all();
        cv.wait(lock, [&] { return released || next_append > i; });
        done.erase(kept);
      } catch (...) {
        auto const thrown    = std::current_exception();
        bool const no_memory = [&] {
          try {
            std::rethrow_exception(thrown);
          } catch (std::exception const& e) {
            return memory::is_out_of_memory(e);
          } catch (...) {
            return false;
          }
        }();
        std::lock_guard<std::mutex> lock(m);
        --in_flight;
        if (!charged) { --bare; }
        if (no_memory) {
          handed_back.insert(i);
          if (ctx != nullptr) {
            ctx->record_vector_join_block_event(
              duckdb::SiriusContext::vector_join_block_event::probe_read_handed_back);
          }
        } else if (!error && !released) {
          // Past finish(), a read that ends is one the load left: its stop is no error.
          error       = thrown;
          error_piece = i;
        }
        stop = true;
      }
      cv.notify_all();
    }
  };
  std::vector<std::thread> pool;
  auto finish = [&] {
    {
      std::lock_guard<std::mutex> lock(m);
      stop     = true;
      released = true;
    }
    leaving = true;
    cv.notify_all();
    for (auto& t : pool) {
      if (t.joinable()) { t.join(); }
    }
    done.clear();
  };
  try {
    for (std::size_t t = 0; t < n_threads; ++t) {
      pool.emplace_back(work);
    }
    for (std::size_t i = first_piece; i < pieces.size() && appended; ++i) {
      staged_vector_chunk read_here;
      staged_vector_chunk const* chunk = &read_here;
      bool here                        = false;
      {
        std::unique_lock<std::mutex> lock(m);
        cv.wait(lock, [&] {
          return error != nullptr || done.count(i) > 0 || handed_back.count(i) > 0 ||
                 next_read == i;
        });
        if (error) {
          reading = pieces[error_piece].chunk;
          break;
        }
        if (auto const at = done.find(i); at != done.end()) {
          chunk = &at->second;
        } else {
          if (handed_back.erase(i) == 0) { ++next_read; }
          here = true;
        }
      }
      reading = pieces[i].chunk;
      if (here) {
        auto const t0 = std::chrono::steady_clock::now();
        read_here     = _op._probe->stage_for_task(pieces[i].chunk, *mem_space, stream);
        read_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      }
      auto const t1   = std::chrono::steady_clock::now();
      auto const rows = vss::list_column_as_dataset_view(chunk->view, dim);
      appended =
        append(rows.data_handle() + pieces[i].begin * dim, pieces[i].end - pieces[i].begin);
      append_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
      read_here = staged_vector_chunk{};
      {
        std::unique_lock<std::mutex> lock(m);
        ++next_append;
        cv.notify_all();
        cv.wait(lock, [&] { return done.count(i) == 0; });
      }
      cv.notify_all();
    }
  } catch (...) {
    finish();
    throw;
  }
  finish();
  read_s += busy;
  if (report && gpu != nullptr) {
    // Each thread frees its piece under its own reservation: the load leaves the block's
    // allocations as they were, and no reader's reservation ends holding an allocation, which
    // the engine would then count outside every reservation.
    std::fprintf(
      stderr,
      "[vecjoin-phase] block load %lld accounting: block's allocations %+lld bytes, "
      "left on its readers' reservations %zu bytes\n",
      join_in->block() ? static_cast<long long>(*join_in->block()) : -1LL,
      static_cast<long long>(gpu->get_allocated_bytes(::cuda::stream_ref{stream.get()})) -
        static_cast<long long>(block_allocated_before),
      left_on_readers.load());
  }
  if (error) { std::rethrow_exception(error); }
  return appended;
}

/// A block planned with its rows on the host that keeps them on the device after all holds them
/// beside everything its model counts, through its search. If its reservation and what is free
/// on the device cannot hold that, it fails as out of memory before it reads a row, for the
/// engine to give it more room or cut it: unlike a split's read, its rows shrink with a cut.
void sirius_physical_vector_join_stream::block_task::room_for_rows_on_device()
{
  // A block that cannot be cut runs as it is, as admission lets it: the model is a bound, and
  // only the allocation itself can tell that the device cannot hold it.
  {
    std::lock_guard<std::mutex> lg(_op._op_mutex);
    if (_op.block_cut_refusal_locked(*join_in->block()) != nullptr) { return; }
  }
  auto const rows = static_cast<std::size_t>(block->rows);
  auto const need =
    _op.estimate_for_rows(rows) + rows * static_cast<std::size_t>(dim) * sizeof(float);
  auto const acct = vss::read_device_accounting(*mem_space, ::cuda::stream_ref{stream.get()});
  auto const free = acct.max > acct.reserved + acct.outside
                      ? acct.max - acct.reserved - acct.outside
                      : std::size_t{0};
  if (acct.stream_reservation + free >= need) { return; }
  throw rmm::out_of_memory(std::format(
    "probe block of {} rows keeps its rows on the device: it needs {} bytes, its reservation is "
    "{} and {} are free",
    rows,
    need,
    acct.stream_reservation,
    free));
}

/// The device peak of a block's load from the probe's table against the load's model on the
/// path its rows took; one [vecjoin-mem] line with SIRIUS_VSS_MEM_AUDIT=1.
void sirius_physical_vector_join_stream::block_task::record_load_peak()
{
  stream.sync();
  auto* gpu =
    mem_space->get_memory_resource_as<cucascade::memory::reservation_aware_resource_adaptor>();
  if (gpu == nullptr) { return; }
  auto const modeled  = _op.probe_load_bytes(block->rows, !st.probe_rows_on_host);
  auto const observed = gpu->get_peak_allocated_bytes(::cuda::stream_ref{stream.get()});
  if (_op._sirius_ctx != nullptr) {
    _op._sirius_ctx->record_vector_join_block_peak(modeled, observed);
  }
  if (!vss::device_accounting_audit_enabled()) { return; }
  std::fprintf(stderr,
               "[vecjoin-mem] block %lld load from the source, rows on the %s: modeled %.1f MiB, "
               "observed peak %.1f MiB\n",
               static_cast<long long>(*join_in->block()),
               st.probe_rows_on_host ? "host" : "device",
               static_cast<double>(modeled) / 1048576.0,
               static_cast<double>(observed) / 1048576.0);
}

}  // namespace sirius::op
