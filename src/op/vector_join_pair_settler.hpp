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
#include "vss/block_host_rows.hpp"
#include "vss/fp32_row_reader.hpp"

#include <rmm/cuda_stream.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/memory_reservation.hpp>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace sirius::op {

/// Host rows a settle piece stages for the device: in pinned memory when it has room, so the
/// copies run at the link's speed, else in a vector.
class staging_rows {
 public:
  staging_rows(float* pinned, std::size_t capacity)
    : _pinned(pinned), _capacity(pinned != nullptr ? capacity : 0)
  {
  }
  void resize(std::size_t n)
  {
    _size = n;
    if (n > _capacity) { _fallback.resize(n); }
  }
  [[nodiscard]] float* data() { return _size > _capacity ? _fallback.data() : _pinned; }
  [[nodiscard]] std::size_t size() const { return _size; }

 private:
  float* _pinned;
  std::size_t _capacity;
  std::size_t _size{0};
  std::vector<float> _fallback;
};

/**
 * @brief The FP32 rows a probe block's settles have read, by corpus row id, in blocks of the host
 * pool: a row a later settle of the block needs again, as a probe row or as a corpus row, is copied
 * from here instead of being read again.
 *
 * Rows and the index that finds them are kept within a cap, in a reservation of the pool's that
 * grows with them: past the cap, or when the reservation cannot grow or the pool refuses blocks, a
 * row is not kept and is read again when it is needed. The index is on the heap and is counted in
 * the reservation all the same. Kept rows never
 * move, so a pointer find() returns stays valid while the cache lives. Not thread-safe: the caller
 * holds mutex() around its use.
 */
class settle_row_cache {
 public:
  /// Rows of @p dim floats in blocks of @p pool, the rows and their index within @p cap_bytes.
  /// With @p room, they are counted in it, and @p grow is asked to grow it as rows come, up to
  /// the cap; without, they are only capped. None without a pool. The cache's reserved (else
  /// held) bytes are counted in @p live while it lives, when it is not null.
  using grow_room = std::function<bool(cucascade::memory::reservation&, std::size_t bytes)>;
  settle_row_cache(cucascade::memory::fixed_size_host_memory_resource* pool,
                   std::size_t dim,
                   std::size_t cap_bytes,
                   std::unique_ptr<cucascade::memory::reservation> room = nullptr,
                   grow_room grow                                       = {},
                   std::atomic<std::size_t>* live                       = nullptr);
  ~settle_row_cache();
  settle_row_cache(settle_row_cache const&)            = delete;
  settle_row_cache& operator=(settle_row_cache const&) = delete;

  /// Corpus row @p id's FP32 row, or null when it is not kept.
  [[nodiscard]] float const* find(std::int64_t id) const;
  /// Keeps a copy of @p row as corpus row @p id's, unless it is kept already or there is no room;
  /// the row kept for @p id, or null when there is none.
  float const* keep(std::int64_t id, float const* row);
  /// keep() of @p n rows one after another at @p rows, as corpus rows @p ids, in order, the rows
  /// copied on up to 8 threads; each id's kept row, or null, to @p kept.
  void keep_rows(std::int64_t const* ids, float const* rows, std::size_t n, float const** kept);
  /// Rows that can still be kept under the cap (the pool may give fewer).
  [[nodiscard]] std::size_t room_rows() const;
  [[nodiscard]] std::size_t rows_held() const { return _rows; }
  [[nodiscard]] std::size_t bytes_held() const;
  [[nodiscard]] std::size_t cap_bytes() const { return _cap_bytes; }
  [[nodiscard]] std::mutex& mutex() { return _mutex; }

 private:
  [[nodiscard]] float* slot(std::size_t s) const;
  /// Where corpus row @p id's row is or is to be copied, with @p fresh set when the row is to be
  /// copied there (it is in the index already); null when it is not kept and cannot be.
  [[nodiscard]] float* claim(std::int64_t id, bool& fresh);
  void grow_index();
  [[nodiscard]] std::size_t row_bytes() const;
  /// A bound on the index's bytes for @p rows rows, while it grows too.
  [[nodiscard]] static std::size_t index_bytes(std::size_t rows);
  /// Brings @p live to the bytes this cache holds now.
  void count();

  cucascade::memory::fixed_size_host_memory_resource* _pool;
  std::size_t _dim;
  std::size_t _cap_bytes{0};
  std::size_t _rows_per_block{0};
  std::size_t _rows{0};
  std::size_t _max_rows{0};
  bool _full{false};
  grow_room _grow;
  std::atomic<std::size_t>* _live;
  std::size_t _counted{0};
  /// Before the allocations, which go back to it when the cache goes.
  std::unique_ptr<cucascade::memory::reservation> _room;
  std::vector<cucascade::memory::fixed_multiple_blocks_allocation> _allocations;
  std::vector<float*> _blocks;
  /// Open addressing by id: _keys[i] < 0 is an empty place, else _slots[i] is its row's slot.
  std::vector<std::int64_t> _keys;
  std::vector<std::uint32_t> _slots;
  std::mutex _mutex;
};

/// Copies the row each of @p from points to (@p row_floats floats) to its place in @p to, rows one
/// after another, on up to 8 threads; a null pointer's place is left as it is. The rows must not
/// change while it runs.
void copy_rows(std::vector<float const*> const& from, std::size_t row_floats, float* to);
/// Copies the row at each of @p from to the place at the same index of @p to (@p row_floats
/// floats each), on up to 8 threads.
void copy_rows_to(std::vector<float const*> const& from,
                  std::vector<float*> const& to,
                  std::size_t row_floats);

/// The device buffers of one settle piece (read_exact_on()): exact sizes per piece on the
/// settling thread, or a task's buffers sized for its largest piece, allocated once on the pair
/// thread for a settle that runs off it.
struct settle_buffers {
  settle_buffers(std::size_t corpus_floats,
                 std::size_t pairs,
                 std::size_t probe_floats,
                 ::cuda::stream_ref on,
                 rmm::device_async_resource_ref mr)
    : corpus(corpus_floats, on, mr),
      probe(probe_floats, on, mr),
      rows(pairs, on, mr),
      ids(pairs, on, mr),
      exact(pairs, on, mr),
      base(1, on, mr)
  {
  }
  rmm::device_uvector<float> corpus, probe;
  rmm::device_uvector<std::int32_t> rows;
  rmm::device_uvector<std::int64_t> ids;
  rmm::device_uvector<float> exact;
  rmm::device_uvector<float const*> base;
};
/// Where a block's FP32 probe rows are for its settles: on the device as the search's queries, in
/// host memory (the block holds its probe rows there), or, for a block that holds its rows' half
/// copies (cluster-ordered mode), as corpus rows read again by id.
struct probe_row_source {
  /// Probe rows in the block.
  std::size_t n{0};
  /// The search's queries on the device, row after row.
  float const* device{nullptr};
  /// The block's probe rows are in host memory, @c host.
  bool on_host{false};
  vss::block_host_rows* host{nullptr};
  /// In cluster-ordered mode: each probe row's corpus row, and a read of corpus rows' FP32 rows by
  /// id into @p out, returning the seconds it took.
  std::vector<std::int64_t> const* corpus_ids{nullptr};
  std::function<double(std::vector<std::int64_t> const&, float*)> read;

  [[nodiscard]] bool carried() const { return corpus_ids != nullptr; }
  /// Whether a settle stages the probe rows through the host (else it reads @c device).
  [[nodiscard]] bool staged() const { return on_host || carried(); }
};

/// What a block's settles read: the pairs, their distinct corpus rows and the time they took, of
/// those the rows read from the stored table (half_corpus_table()), and the probe rows' FP32 rows
/// read where the block holds only their half copies (carried_routes()). The rest
/// (SIRIUS_VSS_HALF_TIMES=1, measurement only) splits the time by step.
struct settle_reads {
  std::int64_t pairs{0};
  std::int64_t rows{0};
  double seconds{0};
  std::int64_t table_rows{0};
  double table_seconds{0};
  std::int64_t probe_rows{0};
  /// Rows, probe and corpus, copied from the block's settle_row_cache instead of read.
  std::int64_t cached_rows{0};
  double sort_seconds{0}, order_seconds{0}, probe_seconds{0}, kernel_seconds{0}, wait_seconds{0};
  std::int64_t pieces{0}, groups{0}, probe_rows_moved{0};
  /// SIRIUS_VSS_HALF_TIMES=1: the settle's wall time by step. lock: waiting for the cache;
  /// first_*: listing, reading and keeping the probe rows read once per settle; prepare: making
  /// the groups (cached corpus rows copied); finish: a group's rows (read waits included) and
  /// keeping them; corpus_copy: a group's rows to the device; probe_host / probe_read /
  /// probe_copy: a piece's probe rows gathered, read where missing, and copied to the device.
  double lock_seconds{0}, first_list_seconds{0}, first_read_seconds{0}, first_keep_seconds{0};
  double prepare_seconds{0}, finish_seconds{0}, keep_seconds{0}, corpus_copy_seconds{0};
  double probe_host_seconds{0}, probe_read_seconds{0}, probe_copy_seconds{0}, total_seconds{0};
  /// The pair thread's waits for a settle off the walk.
  double off_walk_wait_seconds{0};
};

/**
 * @brief A settle's groups of corpus rows, each read into one of two staging buffers: while the
 * settle scores one group, the next group's table rows are read on a thread of their own into the
 * other buffer, where a second buffer was to be had.
 *
 * Owns what that thread touches: the groups' read plans, the futures of their table reads and the
 * second buffer. A group's plan is changed only once its read has been waited for, and the
 * destructor waits for every read still running before it gives the buffer back, however the
 * settle ends.
 */
class settle_group_reads {
 public:
  /// Pairs [at, at + g) of the settle's pairs: the rows they read, each pair's slot among them,
  /// and the buffer the rows go to (null until the group is made).
  struct group {
    std::size_t at{0}, g{0};
    vss::fp32_row_reader::read_plan plan;
    std::vector<std::int64_t> slot;
    staging_rows* rows{nullptr};
    /// With a settle_row_cache: the corpus ids of the rows the plan reads, in its order, and the
    /// cached rows that follow them in the buffer.
    std::vector<std::int64_t> read_ids;
    std::vector<float const*> cached;
  };
  /// Takes a buffer back for later settles.
  using give_back = std::function<void(std::shared_ptr<void>)>;

  /// Groups read through @p reader into @p first and, when @p ahead is not null, into @p ahead
  /// (@p ahead_floats floats), which goes back through @p back. Both must outlive this.
  settle_group_reads(vss::fp32_row_reader const& reader,
                     staging_rows& first,
                     std::shared_ptr<void> ahead,
                     std::size_t ahead_floats,
                     give_back back);
  ~settle_group_reads();
  settle_group_reads(settle_group_reads const&)            = delete;
  settle_group_reads& operator=(settle_group_reads const&) = delete;

  /// Whether a second buffer was had, so the next group can be read ahead.
  [[nodiscard]] bool reads_ahead() const { return _ahead != nullptr; }
  /// Group @p i (0 or 1).
  [[nodiscard]] group& at(std::size_t i) { return _groups[i]; }
  /// Group @p i emptied to be made again, into buffer @p i (0 the first, 1 the second); a read of
  /// it still running is waited for first.
  group& remake(std::size_t i);
  /// Marks group @p i as not made, once a read of it still running is done.
  void forget(std::size_t i);
  /// Starts reading group @p i's table rows on a thread; with no thread to be had, they are read
  /// by table_rows().
  void read_table_ahead(std::size_t i);
  /// Reads group @p i's table rows, or takes them from its read ahead, waiting for it (the seconds
  /// waited added to @p waited); the seconds the read took. Rethrows the read's error.
  double table_rows(std::size_t i, double& waited);

 private:
  vss::fp32_row_reader const& _reader;
  staging_rows& _first;
  std::shared_ptr<void> _ahead;
  give_back _back;
  staging_rows _ahead_rows;
  std::array<group, 2> _groups;
  std::array<std::future<double>, 2> _table;
};

/**
 * @brief A radius join's settle run off the walk, on a thread of its own: the full log it settles
 * and what it kept, its stream and its device buffers, made once for a task's largest piece.
 *
 * The thread is joined before the buffers and the stream go: wait() returns once the settle in
 * flight has finished, and the destructor waits for one still running before any member goes.
 */
class off_walk_settler {
 public:
  /// The log being settled and the pairs it kept.
  struct job {
    std::vector<std::int32_t> rows;
    std::vector<std::int64_t> ids;
    std::vector<float> distances;
    std::vector<std::uint8_t> exact;
    std::vector<std::int32_t> kept_rows;
    std::vector<std::int64_t> kept_ids;
    std::vector<float> kept_distances;
    /// The settle found a row outside the stored table: the pair thread settles the log itself.
    bool read_inline{false};
    double seconds{0};
  };

  /// Makes the stream and the device buffers on the first call (allocated on @p on, which is
  /// synchronized before the settle's own stream is made); later calls keep them.
  void make_buffers(std::size_t corpus_floats,
                    std::size_t pairs,
                    std::size_t probe_floats,
                    ::cuda::stream_ref on,
                    rmm::device_async_resource_ref mr);
  [[nodiscard]] job& the_job() { return _job; }
  [[nodiscard]] ::cuda::stream_ref stream() const { return ::cuda::stream_ref{_stream->value()}; }
  [[nodiscard]] settle_buffers& buffers() { return *_buffers; }
  /// Runs @p settle on the thread; when that throws, none is running.
  void start(std::function<void()> settle);
  /// Waits for the settle in flight, rethrowing its error; false when none was.
  bool wait();

 private:
  job _job;
  std::uint64_t _ticket{0};
  bool _running{false};
  std::optional<rmm::cuda_stream> _stream;
  std::optional<settle_buffers> _buffers;
  // Declared last: it goes first, and its destructor waits for a settle still running, which
  // reads the members above.
  chunk_read_ahead _thread;
};

}  // namespace sirius::op
