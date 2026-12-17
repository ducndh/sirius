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

// Where the vector join's corpus and probe chunks come from, and how they are staged on the
// device: the chunk sources behind vector_chunk_source that the join operator names directly,
// and the thread that reads corpus chunks ahead of the walk. The sources reached only through
// the make_*_chunk_source() factories are defined in vector_join_chunk_sources.cpp.

#include "data/data_batch_utils.hpp"
#include "data/sirius_converter_registry.hpp"
#include "op/scan/deferred_splits.hpp"
#include "op/scan/sirius_gpu_scan_operator.hpp"
#include "sirius_context.hpp"
#include "telemetry/nvtx.hpp"
#include "vss/block_host_rows.hpp"
#include "vss/bound_gemm.hpp"
#include "vss/cluster_lists.hpp"
#include "vss/sirius_physical_vector_join_stream.hpp"
#include "vss/staging_shortfall.hpp"
#include "vss/vector_join_materialized_side.hpp"

#include <cudf/column/column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

#include <rmm/aligned.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/stream>
#include <nvtx3/nvtx3.hpp>

#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace sirius::op {

/// A host-tier pin chunk as the uncompressed host table the corpus stream slices and sizes. A
/// compressed pin chunk has no per-column size to stage by, so it is refused with what to change.
cucascade::host_data_representation const& uncompressed_host_chunk(
  cucascade::idata_representation const& chunk);

/// Chunks whose reads may be queued at once (SIRIUS_VSS_READ_AHEAD_DEPTH; 1 = only the next), and
/// whether a thread of the task's reads them (SIRIUS_VSS_READ_AHEAD).
std::size_t chunk_read_ahead_depth();
bool chunk_read_ahead_on();

/// HOST-tier pin: each chunk is copied device-side on demand through the same converter
/// the scan path uses, and freed when the caller drops the returned owner. Peak device
/// memory is therefore set by the chunks in flight, not by the corpus size.
/// The FP32 rows of a corpus whose batches hold half-precision rows and keep the FP32 ones elsewhere
/// (beside the corpus or in its stored table), as chunks of the half source's rows: each chunk read
/// row by row through @p read. For a block the bounded half-precision search cannot take (a probe
/// row outside half's range), which then searches in FP32 as over a corpus stored in FP32.
class gathered_exact_chunk_source : public vector_chunk_source {
 public:
  using reader = std::function<void(
    std::size_t chunk, float* out, ::cuda::stream_ref, rmm::device_async_resource_ref)>;
  gathered_exact_chunk_source(vector_chunk_source const& half, std::int64_t dim, reader read)
    : _half(half), _dim(static_cast<std::size_t>(dim)), _read(std::move(read))
  {
  }

  [[nodiscard]] std::size_t num_chunks() const override { return _half.num_chunks(); }
  [[nodiscard]] bool is_streaming() const override { return true; }
  [[nodiscard]] std::size_t chunk_rows(std::size_t i) const override { return _half.chunk_rows(i); }
  [[nodiscard]] std::size_t chunk_bytes(std::size_t i) const override
  {
    return values_bytes(i) + (chunk_rows(i) + 1) * sizeof(std::int32_t);
  }

  staged_vector_chunk stage(std::size_t i,
                            cucascade::memory::memory_space& space,
                            ::cuda::stream_ref stream) override
  {
    return gather(i, space, stream, /*own_reservation=*/true);
  }
  staged_vector_chunk stage_for_task(std::size_t i,
                                     cucascade::memory::memory_space& space,
                                     ::cuda::stream_ref stream) override
  {
    return gather(i, space, stream, /*own_reservation=*/false);
  }

 private:
  [[nodiscard]] std::size_t values_bytes(std::size_t i) const
  {
    return rmm::align_up(chunk_rows(i) * _dim * sizeof(float), std::size_t{256});
  }

  staged_vector_chunk gather(std::size_t i,
                             cucascade::memory::memory_space& space,
                             ::cuda::stream_ref stream,
                             bool own_reservation)
  {
    auto const rows = chunk_rows(i);
    staged_vector_chunk out;
    if (own_reservation &&
        !vss::make_staging_room(nullptr, space, stream, chunk_bytes(i), out.reservation)) {
      vss::throw_staging_shortfall(space,
                                   chunk_bytes(i),
                                   "[sirius_physical_vector_join_stream] FP32 rows of chunk " +
                                     std::to_string(i));
    }
    auto const mr =
      out.reservation ? out.reservation->get_memory_resource() : space.get_default_allocator();
    std::vector<float> values(rows * _dim);
    _read(i, values.data(), stream, mr);
    std::vector<std::int32_t> offsets(rows + 1);
    for (std::size_t r = 0; r <= rows; ++r) {
      offsets[r] = static_cast<std::int32_t>(r * _dim);
    }
    out.buffer       = std::make_unique<rmm::device_buffer>(chunk_bytes(i), stream, mr);
    auto* const base = static_cast<std::byte*>(out.buffer->data());
    // From pageable vectors: each copy has completed when its call returns.
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      base, values.data(), values.size() * sizeof(float), cudaMemcpyHostToDevice, stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(base + values_bytes(i),
                                  offsets.data(),
                                  offsets.size() * sizeof(std::int32_t),
                                  cudaMemcpyHostToDevice,
                                  stream.get()));
    stream.sync();
    cudf::column_view const offsets_view(cudf::data_type{cudf::type_id::INT32},
                                         static_cast<cudf::size_type>(rows + 1),
                                         base + values_bytes(i),
                                         nullptr,
                                         0);
    cudf::column_view const values_view(cudf::data_type{cudf::type_id::FLOAT32},
                                        static_cast<cudf::size_type>(rows * _dim),
                                        base,
                                        nullptr,
                                        0);
    out.view = cudf::column_view(cudf::data_type{cudf::type_id::LIST},
                                 static_cast<cudf::size_type>(rows),
                                 nullptr,
                                 nullptr,
                                 0,
                                 0,
                                 {offsets_view, values_view});
    return out;
  }

  vector_chunk_source const& _half;
  std::size_t _dim;
  reader _read;
};

/// Device bytes one read of a deferred probe split holds at its peak: the bytes read and the
/// columns decoded from them, each what the scan estimates for the decoded columns; the copy of
/// the columns after the vector that the join keeps; and 1 MiB for what the decode allocates
/// beyond its columns.
std::size_t split_read_bytes(op::scan::deferred_splits::split const& split, std::int64_t dim);

/// The row groups of a probe's deferred splits are disjoint row ranges of the table's persisted
/// row groups, all of them when the scan parked none (@p parked_chunks): a row group recorded
/// twice, or one its scan also parked, would join its rows twice. A split's row groups need not
/// be one run of the table (the scan coalesces them in the order its metadata walks finish).
/// Returns how many splits are not one ascending run. Nothing to check when nothing was deferred.
std::size_t check_deferred_splits(std::vector<op::scan::deferred_splits::split> const& splits,
                                  op::scan::sirius_gpu_scan_operator& scan,
                                  std::size_t parked_chunks);

/// A probe side read from its table when a task needs its rows: chunk i < the deferred splits'
/// count is that split of the probe's scan, decoded by the scan each time it is staged; the
/// splits the scan did not defer were parked as usual and follow as the parked source's chunks.
/// A chunk's row count comes from the table's row-group metadata, so blocks are planned before
/// any row is read, and a block retried or cut reads its chunks again and takes its rows of them.
class source_chunk_source : public vector_chunk_source {
 public:
  source_chunk_source(std::vector<op::scan::deferred_splits::split> splits,
                      op::scan::sirius_gpu_scan_operator& scan,
                      std::unique_ptr<vector_chunk_source> parked,
                      std::shared_ptr<vss::probe_source_columns> columns,
                      std::size_t output_columns,
                      std::int64_t dim,
                      const telemetry::batch_telemetry_info& telemetry_info,
                      duckdb::SiriusContext* ctx)
    : _splits(std::move(splits)),
      _scan(scan),
      _parked(std::move(parked)),
      _columns(std::move(columns)),
      _output_columns(output_columns),
      _dim(dim),
      _telemetry_info(telemetry_info),
      _ctx(ctx)
  {
  }

  [[nodiscard]] std::size_t num_chunks() const override
  {
    return _splits.size() + _parked->num_chunks();
  }
  [[nodiscard]] bool is_streaming() const override { return true; }
  [[nodiscard]] std::size_t chunk_rows(std::size_t i) const override
  {
    return i < _splits.size() ? _splits[i].rows : _parked->chunk_rows(i - _splits.size());
  }
  /// Whether chunk @p i is a split read from the table rather than a parked batch.
  [[nodiscard]] bool deferred(std::size_t i) const { return i < _splits.size(); }
  /// A deferred chunk's bytes are what its read holds at once (split_read_bytes()).
  [[nodiscard]] std::size_t chunk_bytes(std::size_t i) const override
  {
    if (i >= _splits.size()) { return _parked->chunk_bytes(i - _splits.size()); }
    return split_read_bytes(_splits[i], _dim);
  }

  staged_vector_chunk stage(std::size_t i,
                            cucascade::memory::memory_space& space,
                            ::cuda::stream_ref stream) override
  {
    if (i >= _splits.size()) { return _parked->stage(i - _splits.size(), space, stream); }
    return read(i, space, stream);
  }
  staged_vector_chunk stage_for_task(std::size_t i,
                                     cucascade::memory::memory_space& space,
                                     ::cuda::stream_ref stream) override
  {
    if (i >= _splits.size()) { return _parked->stage_for_task(i - _splits.size(), space, stream); }
    return read(i, space, stream);
  }

  /// Seconds spent reading deferred splits, and their count, since the last call.
  std::pair<double, std::size_t> take_read_time()
  {
    std::lock_guard<std::mutex> lg(_time_mutex);
    auto const out = std::make_pair(_read_seconds, _reads);
    _read_seconds  = 0.0;
    _reads         = 0;
    return out;
  }

 private:
  staged_vector_chunk read(std::size_t i,
                           cucascade::memory::memory_space& space,
                           ::cuda::stream_ref stream)
  {
    // SIRIUS_VSS_TEST_PROBE_READ_OOM=1 (tests only): every split read runs out of device memory.
    if (auto const* oom = std::getenv("SIRIUS_VSS_TEST_PROBE_READ_OOM");
        oom != nullptr && std::string_view{oom} == "1") {
      throw rmm::out_of_memory("injected out of memory reading a probe split");
    }
    auto const start = std::chrono::steady_clock::now();
    auto const& split = _splits[i];
    auto batch        = _scan.read_deferred(split, space, ::cuda::stream_ref{stream.get()});
    auto const table  = sirius::get_cudf_table_view(*batch);
    if (static_cast<std::size_t>(table.num_rows()) != split.rows ||
        table.num_columns() < static_cast<cudf::size_type>(1 + _output_columns)) {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] probe split from table row " +
        std::to_string(split.first_row) + " decoded to " + std::to_string(table.num_rows()) +
        " rows, not the " + std::to_string(split.rows) +
        " its row groups hold; set SIRIUS_VSS_PROBE_DIRECT=0 to park the probe instead");
    }
    if (_output_columns > 0 && !_columns->has(i)) {
      std::vector<cudf::size_type> keep(_output_columns);
      std::iota(keep.begin(), keep.end(), cudf::size_type{1});
      auto copy = std::make_unique<cudf::table>(
        table.select(keep), stream, space.get_default_allocator());
      auto kept = sirius::make_data_batch(std::move(copy), space, stream, _telemetry_info);
      if (_ctx != nullptr) {
        auto const hosts =
          _ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
        if (!hosts.empty()) {
          kept->to_mutable().convert_to<cucascade::host_data_representation>(
            sirius::converter_registry::get(),
            const_cast<cucascade::memory::memory_space*>(hosts.front()),
            stream);
        }
      }
      stream.sync();
      _columns->put(i, kept);
    }
    staged_vector_chunk out;
    out.view  = table.column(0);
    out.owner = std::move(batch);
    {
      std::lock_guard<std::mutex> lg(_time_mutex);
      _read_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      ++_reads;
    }
    return out;
  }

  std::vector<op::scan::deferred_splits::split> _splits;
  op::scan::sirius_gpu_scan_operator& _scan;
  std::unique_ptr<vector_chunk_source> _parked;
  std::shared_ptr<vss::probe_source_columns> _columns;
  std::size_t _output_columns{0};
  std::int64_t _dim{0};
  telemetry::batch_telemetry_info _telemetry_info;
  duckdb::SiriusContext* _ctx{nullptr};
  std::mutex _time_mutex;
  double _read_seconds{0.0};
  std::size_t _reads{0};
};

/// Cluster lists: a chunk is a fixed span of layout rows. On the GPU tier it is a view into the
/// lists themselves; on the HOST tier its pinned blocks are copied into one device buffer drawn
/// from the task's budget, the same bargain the host pin makes.
class cluster_lists_chunk_source : public vector_chunk_source {
 public:
  /// With @p exact_rows, a FLOAT16 chunk is staged from the FP32 rows the lists kept instead of
  /// widened from its half rows: for a search that must score the rows as they are.
  explicit cluster_lists_chunk_source(const vss::cluster_lists& lists,
                                      bool exact_rows                = false,
                                      duckdb::SiriusContext* context = nullptr)
    : _lists(lists),
      _exact_rows(exact_rows && lists.encoding == vss::list_encoding::float16 &&
                  lists.has_exact_rows()),
      _context(context)
  {
  }

  [[nodiscard]] std::size_t num_chunks() const override
  {
    return static_cast<std::size_t>(_lists.num_chunks());
  }
  /// A HOST-tier chunk is copied in and a UINT8 one is widened into a buffer: either way the
  /// fold must size its budget for a staged FP32 chunk.
  [[nodiscard]] bool is_streaming() const override
  {
    return _lists.tier == cucascade::memory::Tier::HOST ||
           _lists.encoding != vss::list_encoding::float32;
  }
  [[nodiscard]] std::size_t chunk_rows(std::size_t i) const override
  {
    return static_cast<std::size_t>(_lists.rows_in_chunk(static_cast<std::int64_t>(i)));
  }
  [[nodiscard]] std::size_t chunk_bytes(std::size_t i) const override
  {
    if (!is_streaming()) { return 0; }
    auto const staged_u8 =
      _lists.tier == cucascade::memory::Tier::HOST && _lists.encoding != vss::list_encoding::float32
        ? chunk_rows(i) * _lists.row_bytes()
        : 0;
    return chunk_rows(i) * float_row_bytes() + staged_u8;
  }

  staged_vector_chunk stage(std::size_t i,
                            cucascade::memory::memory_space& space,
                            ::cuda::stream_ref stream) override
  { return staged_chunk(i, space, stream, /*own_reservation=*/true); }
  staged_vector_chunk stage_for_task(std::size_t i,
                                     cucascade::memory::memory_space& space,
                                     ::cuda::stream_ref stream) override
  { return staged_chunk(i, space, stream, /*own_reservation=*/false); }
  void count_reads() override { _count_reads = true; }

 private:
  staged_vector_chunk staged_chunk(std::size_t i,
                                   cucascade::memory::memory_space& space,
                                   ::cuda::stream_ref stream,
                                   bool own_reservation)
  {
    auto const rows    = static_cast<std::int64_t>(chunk_rows(i));
    auto const first   = static_cast<std::int64_t>(i) * _lists.chunk_rows;
    bool const narrow  = _lists.encoding != vss::list_encoding::float32;
    bool const on_host = _lists.tier == cucascade::memory::Tier::HOST;
    if (!is_streaming()) {
      auto const* data =
        static_cast<const float*>(_lists.device_vectors->data()) + first * _lists.dim;
      return staged_vector_chunk{list_view(data, rows), nullptr, nullptr};
    }

    auto const bytes = chunk_bytes(i);
    if (_count_reads && _context != nullptr) { _context->record_vector_join_corpus_stage(bytes); }
    std::shared_ptr<cucascade::memory::reservation> reservation;
    if (own_reservation && !vss::make_staging_room(nullptr, space, stream, bytes, reservation)) {
      vss::throw_staging_shortfall(
        space, bytes, "[sirius_physical_vector_join_stream] corpus chunk " + std::to_string(i));
    }
    auto const mr =
      reservation ? reservation->get_memory_resource() : space.get_default_allocator();
    auto buffer   = std::make_unique<rmm::device_buffer>(
      static_cast<std::size_t>(rows) * float_row_bytes(), stream, mr);
    if (_exact_rows) {
      // Layout rows [first, first + rows) of the kept FP32 rows, which the re-score reads too.
      vss::gather_exact_rows(_lists.exact_source(),
                             first,
                             1,
                             rows,
                             _lists.dim,
                             static_cast<float*>(buffer->data()),
                             stream);
      stream.sync();
      staged_vector_chunk staged{list_view(static_cast<const float*>(buffer->data()), rows),
                                 nullptr,
                                 std::move(reservation)};
      staged.buffer = std::move(buffer);
      return staged;
    }

    // The chunk in its stored encoding, device-side: in place for the GPU tier, copied in block by
    // block for the HOST tier -- a chunk starts on a block boundary, so it is whole blocks plus a
    // short last one.
    std::byte const* stored = nullptr;
    std::optional<rmm::device_buffer> copied;
    // The read lock keeps the engine from spilling the chunk while the copy below is in flight;
    // it is released after the synchronize at the end.
    std::optional<cucascade::read_only_data_batch> lock;
    if (on_host) {
      if (narrow) {
        copied.emplace(static_cast<std::size_t>(rows) * _lists.row_bytes(), stream, mr);
      }
      auto* out = static_cast<std::byte*>(narrow ? copied->data() : buffer->data());
      lock.emplace(vss::lock_host_list_chunk(_lists, i, stream));
      vss::copy_host_list_rows(_lists, *lock, 0, rows, out, stream);
      if (narrow) { stored = static_cast<std::byte const*>(copied->data()); }
    } else {
      stored = static_cast<std::byte const*>(_lists.device_vectors->data()) +
               static_cast<std::size_t>(first) * _lists.row_bytes();
    }
    if (narrow) {
      if (_lists.encoding == vss::list_encoding::float16) {
        vss::widen_float16(reinterpret_cast<std::uint16_t const*>(stored),
                           rows * _lists.dim,
                           static_cast<float*>(buffer->data()),
                           stream);
      } else {
        vss::widen_shifted_int8(reinterpret_cast<std::int8_t const*>(stored),
                                rows * _lists.dim,
                                static_cast<float*>(buffer->data()),
                                stream);
      }
    }
    // Synchronous like the pin converter: the caller overlaps "host waits on this copy" with
    // the compute it already issued, and the view must be complete before it is searched. It is
    // also what lets the byte staging buffer go at the end of this call.
    stream.sync();
    auto view = list_view(static_cast<const float*>(buffer->data()), rows);
    staged_vector_chunk staged{view, nullptr, std::move(reservation)};
    staged.buffer = std::move(buffer);
    return staged;
  }

 private:
  [[nodiscard]] std::size_t float_row_bytes() const
  {
    return static_cast<std::size_t>(_lists.dim) * sizeof(float);
  }

  [[nodiscard]] cudf::column_view list_view(const float* data, std::int64_t rows) const
  {
    auto const n = static_cast<cudf::size_type>(rows);
    cudf::column_view const offsets{
      cudf::data_type{cudf::type_id::INT32}, n + 1, _lists.list_offsets->data(), nullptr, 0};
    cudf::column_view const child{cudf::data_type{cudf::type_id::FLOAT32},
                                  static_cast<cudf::size_type>(rows * _lists.dim),
                                  data,
                                  nullptr,
                                  0};
    return cudf::column_view{
      cudf::data_type{cudf::type_id::LIST}, n, nullptr, nullptr, 0, 0, {offsets, child}};
  }

  const vss::cluster_lists& _lists;
  bool _exact_rows{false};
  duckdb::SiriusContext* _context{nullptr};
  bool _count_reads{false};
};

/// A corpus chunk for the fold: staged on @p stage_on under a reservation of its own, so its copy
/// overlaps the compute on @p stream. That reservation is outside the one the task was admitted
/// with, so it fails once another task's admission has taken the device's free memory; the
/// chunk then comes from the task's own reservation, on @p stream, which the task's estimate
/// already counts its staged chunks in. Failing the task there would retry it with a doubled
/// reservation, which leaves even less room to stage, until a retry asks for the whole device and
/// waits for it forever.
staged_vector_chunk stage_for_fold(vector_chunk_source& source,
                                   std::size_t j,
                                   cucascade::memory::memory_space& space,
                                   ::cuda::stream_ref stage_on,
                                   ::cuda::stream_ref stream);

/// Runs corpus chunk reads on a thread of its own, one at a time in the order given. Read on the
/// task's thread, the next chunk overlaps the device's work on this one, but not the task's own
/// merge and re-score of it, which wait for the device and then run on the thread the read would
/// need. Several reads may be queued: with one, the reader idles from the moment a chunk is in
/// until the task asks for the next, and a task that works for less time than a chunk takes to read
/// then waits on every chunk (28M x 1,024-d from one NVMe: the task waited in two samples of
/// three, the drive at half its rate).
class chunk_read_ahead {
 public:
  chunk_read_ahead() { CUDF_CUDA_TRY(cudaGetDevice(&_device)); }
  ~chunk_read_ahead()
  {
    {
      std::lock_guard<std::mutex> const lock(_mutex);
      _stop = true;
      // Reads not begun are dropped with their batches' read locks; the one running finishes.
      _reads.clear();
    }
    _wake.notify_all();
    if (_thread.joinable()) { _thread.join(); }
    if (_report != nullptr) {
      _report->reader_busy += static_cast<double>(_busy_ns) * 1e-9;
      _report->reader_idle += static_cast<double>(_idle_ns) * 1e-9;
      _report->reader_reads += _reads_done;
    }
  }
  chunk_read_ahead(chunk_read_ahead const&)            = delete;
  chunk_read_ahead& operator=(chunk_read_ahead const&) = delete;

  /// The reader thread's busy and idle time and its reads go into @p report as this object ends.
  void report_to(vector_join_account* report) { _report = report; }

  /// Queues @p read and returns the ticket wait() takes for it. When it throws (no thread to be
  /// had, no memory to queue the read), nothing is queued and no ticket is taken, so wait() does
  /// not wait for the read. SIRIUS_VSS_TEST_READER_THREAD_FAILS=1 (tests): the thread cannot be
  /// made.
  std::uint64_t start(std::function<void()> read)
  {
    if (!_thread.joinable()) {
      if (auto const* v = std::getenv("SIRIUS_VSS_TEST_READER_THREAD_FAILS");
          v != nullptr && std::string_view{v} == "1") {
        throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again),
                                "[sirius_physical_vector_join_stream] no reader thread");
      }
      _thread = std::thread([this] { run(); });
    }
    std::uint64_t ticket = 0;
    {
      std::lock_guard<std::mutex> const lock(_mutex);
      _reads.push_back(std::move(read));
      ticket = ++_started;
    }
    _wake.notify_all();
    return ticket;
  }

  /// Returns once read @p ticket has finished (0: at once); rethrows what it threw.
  void wait(std::uint64_t ticket)
  {
    if (ticket == 0) { return; }
    std::unique_lock<std::mutex> lock(_mutex);
    _wake.wait(lock, [&] { return _finished >= ticket; });
    if (auto it = _errors.find(ticket); it != _errors.end()) {
      auto error = it->second;
      _errors.erase(it);
      std::rethrow_exception(error);
    }
  }

  /// Returns once every read queued has finished; rethrows the first error among them.
  void wait()
  {
    std::unique_lock<std::mutex> lock(_mutex);
    _wake.wait(lock, [this] { return _finished == _started; });
    if (!_errors.empty()) {
      auto error = _errors.begin()->second;
      _errors.clear();
      std::rethrow_exception(error);
    }
  }

 private:
  void run()
  {
    cudaSetDevice(_device);
    nvtxNameOsThreadA(static_cast<std::uint32_t>(::syscall(SYS_gettid)), "vj chunk reader");
    std::unique_lock<std::mutex> lock(_mutex);
    for (;;) {
      auto const idle_from = std::chrono::steady_clock::now();
      _wake.wait(lock, [this] { return _stop || !_reads.empty(); });
      if (_reads.empty()) { return; }
      auto const busy_from = std::chrono::steady_clock::now();
      auto read = std::move(_reads.front());
      _reads.pop_front();
      lock.unlock();
      std::exception_ptr error;
      try {
        nvtx_scoped_range const range{"vj chunk read"};
        read();
      } catch (...) {
        error = std::current_exception();
      }
      read = nullptr;  // drops the batch's read lock before the task is told
      auto const busy_to = std::chrono::steady_clock::now();
      _idle_ns += static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(busy_from - idle_from).count());
      _busy_ns += static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(busy_to - busy_from).count());
      ++_reads_done;
      lock.lock();
      ++_finished;
      if (error) { _errors.emplace(_finished, error); }
      _wake.notify_all();
      if (_stop) {
        // Tickets of the reads dropped are never waited for: the owner is going away.
        return;
      }
    }
  }

  int _device{0};
  std::mutex _mutex;
  std::condition_variable _wake;
  std::deque<std::function<void()>> _reads;
  std::map<std::uint64_t, std::exception_ptr> _errors;
  std::uint64_t _started{0};
  std::uint64_t _finished{0};
  bool _stop{false};
  std::thread _thread;
  vector_join_account* _report{nullptr};
  // Written by the reader thread only, read after it is joined.
  std::uint64_t _busy_ns{0};
  std::uint64_t _idle_ns{0};
  std::uint64_t _reads_done{0};
};

}  // namespace sirius::op
