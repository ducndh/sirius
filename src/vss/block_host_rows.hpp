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

#include <rmm/cuda_stream_view.hpp>

#include <cucascade/data/data_batch.hpp>
#include <cucascade/data/data_repository.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace duckdb {
class SiriusContext;
}  // namespace duckdb

namespace sirius::vss {

/// A reservation of @p bytes in @p space. Nothing but the downgrade executor moves what fills a
/// space: a task's own request does not, and a blocking wait for memory no one is freeing never
/// returns. So this asks it directly, the way the pipeline executor does for a short task
/// reservation, until the bytes fit or there is nothing left it may spill. Null if they never fit.
std::unique_ptr<cucascade::memory::reservation> reserve_or_spill(
  duckdb::SiriusContext* ctx, cucascade::memory::memory_space& space, std::size_t bytes);

/// Room in @p space for a staging copy of @p bytes made on @p stream from this thread. The copy is
/// allocated from the space's own resource, which charges it where that thread's (or stream's)
/// allocations go: the task's reservation under per-thread tracking, the space's free memory on a
/// stream no reservation tracks. A reservation taken for it beside that is never drawn on, and
/// counts it twice. So this only checks that the room is there, as the task's room plus what is
/// free, asking the downgrade executor to spill for it if it is not; false if it never is.
/// SIRIUS_VSS_STAGE_OWN_RESERVATION=1 takes the reservation instead, in @p reservation.
bool make_staging_room(duckdb::SiriusContext* ctx,
                       cucascade::memory::memory_space& space,
                       rmm::cuda_stream_view stream,
                       std::size_t bytes,
                       std::shared_ptr<cucascade::memory::reservation>& reservation);

/// One probe block's FP32 rows in the host pool, as engine batches of a fixed number of rows in a
/// repository the downgrade executor sweeps. Between reads they are idle, so the engine counts them
/// and may take them to disk; a read brings a spilled batch back into the pool first. They leave
/// the repository when this object is destroyed, on every path out of a task, so a retried task
/// starts clean and the pool blocks or spill files go with the last reference.
///
/// Row ranges rather than one batch per probe chunk: a chunk can be much smaller than a pool block,
/// and a read of a few rows should not have to restore a whole large chunk.
class block_host_rows {
 public:
  block_host_rows(cucascade::shared_data_repository& repository,
                  cucascade::memory::memory_space& host_space,
                  duckdb::SiriusContext& ctx,
                  std::int64_t rows,
                  std::int64_t dim,
                  rmm::cuda_stream_view stream);
  ~block_host_rows();

  block_host_rows(block_host_rows const&)            = delete;
  block_host_rows& operator=(block_host_rows const&) = delete;

  /// Whether the pool has room for the whole block, spilling for it if a disk tier allows.
  [[nodiscard]] bool make_room_for_block();
  /// The same for the block's rows past the first @p held, which this object already holds.
  [[nodiscard]] bool make_room_for_rest(std::int64_t held);
  /// The same, made on a thread of its own one part at a time while append() fills the parts made
  /// room for, so that what the engine spills for the block overlaps the block's reads. Each part's
  /// room is held as a reservation until append() opens that part. False, making no room, where
  /// the pool has no disk tier to spill to; append() then fails once a part's room cannot be made.
  [[nodiscard]] bool make_room_ahead(std::int64_t held);

  /// Rows appended so far.
  [[nodiscard]] std::int64_t rows_held() const noexcept
  {
    return _appended;
  }

  /// Copies from here on run on @p stream, after those already issued on the old one end.
  void rebind_stream(rmm::cuda_stream_view stream)
  {
    _stream.synchronize();
    _stream = stream;
  }

  /// Appends @p rows device rows in order, complete when the call returns. False, with no error,
  /// when the pool has no room for them. A host shortage is not reported as rmm::out_of_memory,
  /// which the engine answers by raising a device reservation that cannot help.
  [[nodiscard]] bool append(float const* device_rows, std::int64_t rows);

  /// Copies rows [@p row, @p row + @p rows) to device memory, complete when the call returns.
  void copy_to_device(std::int64_t row, std::int64_t rows, float* device_dst);

  /// Copies @p n rows, in any order and with repeats, to @p out. Each batch is locked once.
  void gather(std::int64_t const* rows, std::size_t n, float* out);
  void gather(std::int32_t const* rows, std::size_t n, float* out);

 private:
  [[nodiscard]] bool make_room(std::size_t bytes);
  /// Waits for the room of the next part made by make_room_ahead() and gives it up for the part's
  /// allocation; false when it could not be made.
  [[nodiscard]] bool spend_room_ahead();
  void stop_room_ahead() noexcept;
  void seal_open_part();
  void hold(std::size_t part);
  void release_holds() noexcept;
  template <typename Read>
  void with_part(std::size_t part, Read&& read);
  template <typename Row>
  void gather_rows(Row const* rows, std::size_t n, float* out);

  cucascade::shared_data_repository& _repository;
  cucascade::memory::memory_space& _host_space;
  duckdb::SiriusContext& _ctx;
  std::int64_t _rows;
  std::int64_t _dim;
  std::size_t _row_bytes;
  std::int64_t _rows_per_part;
  rmm::cuda_stream_view _stream;
  std::vector<std::shared_ptr<cucascade::data_batch>> _parts;
  /// Parts this block has subscribed to, which keeps the spill sweep off them.
  std::vector<bool> _held;
  bool _hold_parts{true};
  std::size_t _gather_threads{8};
  cucascade::memory::fixed_multiple_blocks_allocation _open;
  std::int64_t _open_capacity{0};
  std::int64_t _open_rows{0};
  std::int64_t _appended{0};
  // make_room_ahead(): reservations of parts' room in part order, not yet spent.
  bool _room_ahead{false};
  std::thread _room_thread;
  std::mutex _room_mutex;
  std::condition_variable _room_cv;
  std::deque<std::unique_ptr<cucascade::memory::reservation>> _room;
  bool _room_stop{false};
  bool _room_failed{false};
  bool _room_done{false};
};

}  // namespace sirius::vss
