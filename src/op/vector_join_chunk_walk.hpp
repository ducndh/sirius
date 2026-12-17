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

#include "op/vector_join_chunk_sources.hpp"
#include "vss/sirius_physical_vector_join_stream.hpp"

#include <cudf/utilities/error.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/cuda_stream_view.hpp>

#include <cuda/stream_ref>
#include <cuda_runtime_api.h>

#include <cucascade/data/data_batch.hpp>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <vector>

namespace sirius::op {

/// Read locks on borrowed build-side batches, each held only until the searches that read it
/// have finished on the compute stream. A borrow costs no device memory, but a locked batch
/// cannot be spilled, so holding every borrow to the end of the task pinned the whole corpus on
/// the device: past the pool size the first spilled chunk found no room to be copied back.
/// Keeping the last few in flight is what lets a corpus larger than the pool stream at all.
class borrow_window {
 public:
  explicit borrow_window(::cuda::stream_ref stream) : _stream(stream) {}
  borrow_window(const borrow_window&)            = delete;
  borrow_window& operator=(const borrow_window&) = delete;
  ~borrow_window()
  {
    while (!_held.empty()) {
      release_front();
    }
  }

  void hold(cucascade::read_only_data_batch reader)
  {
    cudaEvent_t done = nullptr;
    CUDF_CUDA_TRY(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    CUDF_CUDA_TRY(cudaEventRecord(done, _stream.get()));
    _held.push_back(held{done, std::move(reader)});
    while (_held.size() > kInFlight) {
      release_front();
    }
  }

 private:
  // The chunk being searched and the one before it: deeper than that only delays the spill.
  static constexpr std::size_t kInFlight = 2;
  struct held {
    cudaEvent_t done;
    cucascade::read_only_data_batch reader;
  };

  void release_front()
  {
    auto& front = _held.front();
    cudaEventSynchronize(front.done);
    cudaEventDestroy(front.done);
    _held.pop_front();
  }

  ::cuda::stream_ref _stream;
  std::deque<held> _held;
};

/// A walk's corpus chunks on their way to the device: the stream they are staged on, the chunk
/// staged for the walk's next step with the ticket of its read when the reader thread fills it,
/// the chunks after it whose reads are queued, in pass order and on into the next pass, the reader
/// thread, and the read locks on borrowed batches that searches still read. Which chunks a pass
/// reads, from which source, whether there is room to read one ahead and how a chunk is staged
/// when it is not are the walk's decisions; this holds what they staged.
///
/// Members go in reverse order of declaration: the reader goes before the chunks it reads into and
/// the staging stream, and its destructor waits for a read still running; the borrowed read locks
/// go after every chunk, each once the searches queued before its release have run.
class chunk_walk {
 public:
  /// Chunks are staged on @p stream, the task's, until stage_on_own_stream(); the searches that
  /// read borrowed batches run on it.
  explicit chunk_walk(rmm::cuda_stream_view stream) : _stage_on(stream), _borrowed{stream} {}

  /// Where the reader thread's busy and idle time and its reads are added as it ends.
  void report_to(vector_join_account* account) { _read_ahead.report_to(account); }

  /// Chunks are staged on a stream of their own from here on, so that their copies overlap the
  /// searches on the task's.
  void stage_on_own_stream();
  [[nodiscard]] rmm::cuda_stream_view stage_on() const { return _stage_on; }
  /// Waits for the copies queued on the staging stream, when there is one.
  void synchronize_staging() const;
  /// Whether reads may be left to the reader thread: read-ahead is on and chunks have a stream of
  /// their own.
  [[nodiscard]] bool reads_ahead() const { return _read_ahead_on && _staging_stream.has_value(); }
  /// Chunks whose reads may be queued at once (SIRIUS_VSS_READ_AHEAD_DEPTH; 1 = only the next).
  [[nodiscard]] std::size_t read_ahead_depth() const { return _read_ahead_depth; }
  /// Keeps @p reader's batch locked until the searches queued on the task's stream so far have run.
  void hold(cucascade::read_only_data_batch reader) { _borrowed.hold(std::move(reader)); }

  /// @p chunk, staged in full, is the walk's next.
  void prefetch(staged_vector_chunk chunk);
  /// @p next is the walk's next, its bytes read by the reader thread when it has a read. True when
  /// it has.
  bool prefetch(deferred_vector_chunk next);
  /// The first queued chunk becomes the walk's next; false when none is queued.
  bool prefetch_queued();
  /// The walk's next chunk, once its read has landed.
  [[nodiscard]] staged_vector_chunk take_prefetched();

  [[nodiscard]] std::size_t queued() const { return _ahead.size(); }
  /// Queues @p next, chunk @p j, behind those queued, its bytes read by the reader thread when it
  /// has a read; @p of_following marks a chunk of the pass after this one. True when it has a read.
  bool queue(deferred_vector_chunk next, std::size_t j, bool of_following);
  /// The pass after this one, which the queue may go on into; null when it may not.
  void set_following(std::vector<std::size_t> const* chunks) { _following = chunks; }
  [[nodiscard]] std::vector<std::size_t> const* following() const { return _following; }
  /// Of the chunks queued, those at the queue's end that are the following pass's.
  [[nodiscard]] std::size_t carried() const { return _carried; }
  /// The first chunk of a pass over @p chunks, when the last pass's queue went on into it and
  /// holds exactly the pass's first chunks, becomes the walk's next. Returns how many it holds of
  /// them, 0 when the queue is not of that pass.
  std::size_t start_pass_from_queue(std::vector<std::size_t> const& chunks);
  /// Waits for the queued reads. Those are the last pass's reads into this one and go unused, so
  /// one that failed fails the walk only when none was carried.
  void wait_for_queued();
  /// Drops what is queued.
  void drop_queued();

 private:
  std::optional<rmm::cuda_stream> _staging_stream;
  rmm::cuda_stream_view _stage_on;
  borrow_window _borrowed;
  staged_vector_chunk _prefetched;
  std::uint64_t _prefetched_ticket{0};
  /// The chunks after the prefetched one whose reads are queued, in pass order.
  struct chunk_ahead {
    staged_vector_chunk chunk;
    std::uint64_t ticket{0};
    std::size_t j{0};
  };
  std::deque<chunk_ahead> _ahead;
  std::vector<std::size_t> const* _following{nullptr};
  std::size_t _carried{0};
  // Declared after the staging stream and the chunks it reads into: it goes first, and its
  // destructor waits for a read still running.
  chunk_read_ahead _read_ahead;
  std::size_t const _read_ahead_depth = chunk_read_ahead_depth();
  bool const _read_ahead_on           = chunk_read_ahead_on();
};

}  // namespace sirius::op
