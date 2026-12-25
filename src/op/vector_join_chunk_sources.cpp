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

#include "op/vector_join_chunk_sources.hpp"

#include "creator/task_creator.hpp"
#include "cuda/vss/brute_force_search.hpp"
#include "cuda/vss/brute_force_threshold.hpp"
#include "cuda/vss/cudf_raft_interop.hpp"
#include "cuda/vss/knn_merge.hpp"
#include "data/convertible_data_batch.hpp"
#include "data/data_batch_utils.hpp"
#include "data/sirius_converter_registry.hpp"
#include "downgrade/memory_room.hpp"
#include "duckdb/common/exception.hpp"
#include "memory/defragmenter_oom_policy.hpp"
#include "memory/device_transfer.hpp"
#include "memory/out_of_memory.hpp"
#include "memory/sirius_memory_reservation_manager.hpp"
#include "op/scan/duckdb_native_gpu_ingestible.hpp"
#include "op/scan/sirius_gpu_scan_operator.hpp"
#include "op/sirius_physical_concat.hpp"
#include "op/sirius_physical_partition_consumer_operator.hpp"
#include "op/sirius_physical_passthrough_sink.hpp"
#include "pipeline/batch_lock_utils.hpp"
#include "pipeline/sirius_meta_pipeline.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "scan_manager/sirius_scan_manager.hpp"
#include "sirius_context.hpp"
#include "telemetry/nvtx.hpp"
#include "telemetry/nvtx_injection.hpp"
#include "vss/access_path_cost.hpp"
#include "vss/block_host_rows.hpp"
#include "vss/bound_gemm.hpp"
#include "vss/cluster_fold.hpp"
#include "vss/cluster_lists.hpp"
#include "vss/device_accounting.hpp"
#include "vss/device_rates.hpp"
#include "vss/distance_metric.hpp"
#include "vss/half_tier.hpp"
#include "vss/host_lanes.hpp"
#include "vss/join_result_shaping.hpp"
#include "vss/pinned_column.hpp"
#include "vss/routed_edges.hpp"
#include "vss/run_preset.hpp"
#include "vss/sirius_physical_vector_join_stream.hpp"
#include "vss/size_limits.hpp"
#include "vss/spilled_read.hpp"
#include "vss/staging_shortfall.hpp"
#include "vss/vector_clustering.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/partitioning.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/search.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/traits.hpp>

#include <raft/core/device_resources.hpp>

#include <rmm/aligned.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <nvtx3/nvtx3.hpp>

#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>
#include <cucascade/data/disk_data_representation.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>
#include <fcntl.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <format>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <typeinfo>
#include <utility>
#include <vector>

namespace sirius::op {

namespace {

/// GPU-tier pin: every chunk is already device-resident, so staging hands back a view.
class gpu_pinned_chunk_source : public vector_chunk_source {
 public:
  gpu_pinned_chunk_source(const scan_manager::pinned_entry& pin,
                          const std::string& column,
                          cucascade::memory::memory_space& space)
    : _views(vss::pinned_column_chunk_views(pin, column, space))
  {
  }

  [[nodiscard]] std::size_t num_chunks() const override { return _views.size(); }
  [[nodiscard]] bool is_streaming() const override { return false; }
  [[nodiscard]] std::size_t chunk_rows(std::size_t i) const override
  {
    return static_cast<std::size_t>(_views.at(i).size());
  }
  [[nodiscard]] std::size_t chunk_bytes(std::size_t /*i*/) const override { return 0; }

  staged_vector_chunk stage(std::size_t i,
                            cucascade::memory::memory_space& /*space*/,
                            ::cuda::stream_ref /*stream*/) override
  {
    return staged_vector_chunk{_views.at(i), nullptr};
  }

 private:
  std::vector<cudf::column_view> _views;
};

class host_pinned_chunk_source : public vector_chunk_source {
 public:
  host_pinned_chunk_source(const scan_manager::pinned_entry& pin,
                           const std::string& column,
                           const telemetry::batch_telemetry_info& telemetry_info)
    : _pin(pin), _telemetry_info(telemetry_info)
  {
    auto const& names = _pin.cache_info.column_names();
    auto const it     = std::find(names.begin(), names.end(), column);
    if (it == names.end()) {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] host-tier pin is missing "
        "column '" +
        column + "'");
    }
    _column_index = static_cast<std::size_t>(std::distance(names.begin(), it));
  }

  [[nodiscard]] std::size_t num_chunks() const override { return _pin.host_chunks.size(); }
  [[nodiscard]] bool is_streaming() const override { return true; }

  // Row and byte counts without staging, so the memory estimate can size a task before any
  // copy happens, and a probe block can be cut to exact rows.
  [[nodiscard]] std::size_t chunk_bytes(std::size_t i) const override
  {
    auto const& chunk = _pin.host_chunks.at(i);
    return chunk ? uncompressed_host_chunk(*chunk).column_size(_column_index) : 0;
  }
  [[nodiscard]] std::size_t chunk_rows(std::size_t i) const override
  {
    auto const& chunk = _pin.host_chunks.at(i);
    if (!chunk) { return 0; }
    return static_cast<std::size_t>(
      uncompressed_host_chunk(*chunk).get_host_table()->columns.at(_column_index).num_rows);
  }

  staged_vector_chunk stage(std::size_t i,
                            cucascade::memory::memory_space& space,
                            ::cuda::stream_ref stream) override
  {
    return copy_in(i, space, stream, /*own_reservation=*/true);
  }
  staged_vector_chunk stage_for_task(std::size_t i,
                                     cucascade::memory::memory_space& space,
                                     ::cuda::stream_ref stream) override
  {
    return copy_in(i, space, stream, /*own_reservation=*/false);
  }

 private:
  staged_vector_chunk copy_in(std::size_t i,
                              cucascade::memory::memory_space& space,
                              ::cuda::stream_ref stream,
                              bool own_reservation)
  {
    auto const& chunk = _pin.host_chunks.at(i);
    if (!chunk) {
      throw std::runtime_error("[sirius_physical_vector_join_stream] host chunk " +
                               std::to_string(i) + " is null");
    }
    // Slice to the vector column alone: the rest of the pinned table is dead weight on
    // the wire and this copy is the operator's bandwidth budget.
    std::array<std::size_t, 1> const cols{_column_index};
    auto data_rep    = uncompressed_host_chunk(*chunk).slice(cols);
    auto const bytes = data_rep->get_size_in_bytes();

    // A chunk staged for the corpus fold is copied on the staging stream, which no task
    // reservation covers: the room for it is checked first.
    if (own_reservation && !vss::make_staging_room(nullptr, space, stream, bytes)) {
      vss::throw_staging_shortfall(
        space, bytes, "[sirius_physical_vector_join_stream] host chunk " + std::to_string(i));
    }

    auto const batch_id = sirius::get_next_batch_id();
    auto batch          = cucascade::data_batch::make(
      batch_id,
      std::move(data_rep),
      telemetry::quent_data_batch_probe::create(_telemetry_info, batch_id));

    {
      auto mut = batch->to_mutable();
      mut.convert_to<cucascade::gpu_table_representation>(
        sirius::converter_registry::get(), &space, stream);
      mut.rebind_stream(stream);  // the converter binds the copy to its own stream
    }
    auto const table = sirius::get_cudf_table_view(*batch);
    return staged_vector_chunk{table.column(0), std::move(batch)};
  }

  const scan_manager::pinned_entry& _pin;
  telemetry::batch_telemetry_info _telemetry_info;
  std::size_t _column_index{0};
};

/// A column of a batch the engine took to disk, read straight from the batch's file into one
/// device buffer: a flat fixed-width column (cluster labels), or a LIST of one (the vector
/// column) as its offsets and values. The batch stays on disk. Restoring it instead moves it back
/// into the host pool, where with a corpus larger than that pool every probe task's pass cycles
/// the whole corpus disk -> host -> disk, and the restore fails once the pool is committed.
/// Nullopt for any other shape, or nulls, which the full restore handles.
struct spilled_column_layout {
  cucascade::memory::column_metadata const* offsets{nullptr};  // null for a flat column
  cucascade::memory::column_metadata const* values{nullptr};
  std::size_t values_at{0};  // where the values start in the buffer
  std::size_t bytes{0};
};

std::optional<spilled_column_layout> spilled_layout(cucascade::read_only_data_batch const& ro,
                                                    std::size_t column)
{
  auto const* disk = dynamic_cast<cucascade::disk_data_representation const*>(ro.get_data());
  if (disk == nullptr) { return std::nullopt; }
  auto const& meta = disk->get_disk_table().columns.at(column);
  auto const flat  = [](cucascade::memory::column_metadata const& m) {
    auto const type = cudf::data_type{static_cast<cudf::type_id>(m.type_id)};
    return m.children.empty() && cudf::is_fixed_width(type) && !cudf::is_fixed_point(type) &&
           (!m.has_null_mask || m.null_count == 0) && (m.has_data || m.num_rows == 0);
  };
  if (meta.has_null_mask && meta.null_count != 0) { return std::nullopt; }
  if (flat(meta)) { return spilled_column_layout{nullptr, &meta, 0, meta.data_size}; }
  if (static_cast<cudf::type_id>(meta.type_id) != cudf::type_id::LIST ||
      meta.children.size() != 2 || !flat(meta.children[0]) || !flat(meta.children[1]) ||
      static_cast<cudf::type_id>(meta.children[0].type_id) != cudf::type_id::INT32) {
    return std::nullopt;
  }
  auto const values_at = rmm::align_up(meta.children[0].data_size, std::size_t{256});
  return spilled_column_layout{
    &meta.children[0], &meta.children[1], values_at, values_at + meta.children[1].data_size};
}

/// Reads @p layout's buffers from the file of the spilled batch @p ro (held read-locked, which
/// keeps the file in place) into @p buffer and returns the column's view over it.
void fill_spilled_column(cucascade::read_only_data_batch const& ro,
                         spilled_column_layout const& layout,
                         rmm::device_buffer& buffer,
                         ::cuda::stream_ref stream)
{
  auto const& path = dynamic_cast<cucascade::disk_data_representation const&>(*ro.get_data())
                       .get_disk_table()
                       .file_path;
  int const fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    throw std::runtime_error("[sirius_physical_vector_join_stream] cannot open spilled batch " +
                             path);
  }
  struct close_on_exit {
    int fd;
    ~close_on_exit() { ::close(fd); }
  } closer{fd};
  auto copy = [&](cucascade::memory::column_metadata const& m, std::size_t at) {
    vss::copy_file_to_device(
      fd, m.data_offset, m.data_size, static_cast<std::byte*>(buffer.data()) + at, stream, path);
  };
  if (layout.offsets != nullptr) { copy(*layout.offsets, 0); }
  copy(*layout.values, layout.values_at);
}

/// The view of the column fill_spilled_column() reads into @p buffer.
cudf::column_view spilled_column_view(cucascade::read_only_data_batch const& ro,
                                      std::size_t column,
                                      spilled_column_layout const& layout,
                                      rmm::device_buffer const& buffer)
{
  auto const& values = *layout.values;
  cudf::column_view const values_view{
    cudf::data_type{static_cast<cudf::type_id>(values.type_id)},
    values.num_rows,
    static_cast<std::byte const*>(buffer.data()) + layout.values_at,
    nullptr,
    0};
  if (layout.offsets == nullptr) { return values_view; }
  auto const& meta = dynamic_cast<cucascade::disk_data_representation const&>(*ro.get_data())
                       .get_disk_table()
                       .columns.at(column);
  cudf::column_view const offsets_view{
    cudf::data_type{cudf::type_id::INT32}, layout.offsets->num_rows, buffer.data(), nullptr, 0};
  return cudf::column_view{cudf::data_type{cudf::type_id::LIST},
                           meta.num_rows,
                           nullptr,
                           nullptr,
                           0,
                           0,
                           {offsets_view, values_view}};
}

/// A vector column stored in half precision: a LIST whose child holds each value's IEEE half bits
/// as INT16 (cudf has no half type). The cluster-label operator writes it for a scanned corpus
/// whose values all survive the rounding, so the engine's tiers hold and move half the bytes.
bool stored_half(cudf::column_view const& list)
{
  return list.type().id() == cudf::type_id::LIST && list.num_children() == 2 &&
         list.child(1).type().id() == cudf::type_id::INT16;
}

bool stored_half(cucascade::memory::column_metadata const& list)
{
  return static_cast<cudf::type_id>(list.type_id) == cudf::type_id::LIST &&
         list.children.size() == 2 &&
         static_cast<cudf::type_id>(list.children[1].type_id) == cudf::type_id::INT16;
}

/// Where the FP32 values start in the buffer a half-stored chunk of @p rows rows is widened into
/// (its offsets come first), and the buffer's size.
struct widened_chunk_layout {
  std::size_t values_at{0};
  std::size_t bytes{0};
};

widened_chunk_layout widened_layout(std::size_t rows, std::size_t values)
{
  auto const values_at = rmm::align_up((rows + 1) * sizeof(std::int32_t), std::size_t{256});
  return {values_at, values_at + values * sizeof(float)};
}

/// Widens a half-stored chunk into @p out as an FP32 list column: @p offsets (rows + 1 INT32) are
/// copied, @p half (values IEEE halves) widened. A chunk of no rows may have no offsets: its one
/// offset is written as 0. Issued on @p stream, complete on return.
void widen_half_chunk(std::int32_t const* offsets,
                      std::uint16_t const* half,
                      std::size_t rows,
                      std::size_t values,
                      rmm::device_buffer& out,
                      ::cuda::stream_ref stream)
{
  auto const layout = widened_layout(rows, values);
  if (rows == 0) {
    CUDF_CUDA_TRY(cudaMemsetAsync(out.data(), 0, sizeof(std::int32_t), stream.get()));
    stream.sync();
    return;
  }
  CUDF_CUDA_TRY(cudaMemcpyAsync(out.data(),
                                offsets,
                                (rows + 1) * sizeof(std::int32_t),
                                cudaMemcpyDeviceToDevice,
                                stream.get()));
  vss::widen_float16(
    half,
    static_cast<std::int64_t>(values),
    reinterpret_cast<float*>(static_cast<std::byte*>(out.data()) + layout.values_at),
    stream);
  stream.sync();
}

/// The FP32 list column widen_half_chunk() wrote into @p buffer.
cudf::column_view widened_chunk_view(rmm::device_buffer const& buffer,
                                     std::size_t rows,
                                     std::size_t values)
{
  auto const layout = widened_layout(rows, values);
  cudf::column_view const offsets_view{cudf::data_type{cudf::type_id::INT32},
                                       static_cast<cudf::size_type>(rows + 1),
                                       buffer.data(),
                                       nullptr,
                                       0};
  cudf::column_view const values_view{
    cudf::data_type{cudf::type_id::FLOAT32},
    static_cast<cudf::size_type>(values),
    static_cast<std::byte const*>(buffer.data()) + layout.values_at,
    nullptr,
    0};
  return cudf::column_view{cudf::data_type{cudf::type_id::LIST},
                           static_cast<cudf::size_type>(rows),
                           nullptr,
                           nullptr,
                           0,
                           0,
                           {offsets_view, values_view}};
}

/// How single rows of a spilled batch are read: on @c threads threads, each read covering rows
/// up to @c gap_rows apart and spanning fewer than @c span_rows rows. A drive serves many small
/// reads in flight and a read of a few blocks in about the time of one.
/// SIRIUS_VSS_ROW_READ_THREADS / _GAP / _SPAN override them; THREADS=16 GAP=0 reads one row a
/// read on 16 threads.
struct row_read_shape {
  std::size_t threads{64};
  std::int64_t gap_rows{4};
  std::int64_t span_rows{64};

  static row_read_shape from_env()
  {
    row_read_shape s;
    auto const number = [](char const* name, std::int64_t fallback) {
      auto const* v = std::getenv(name);
      return v != nullptr && *v != '\0' ? std::strtoll(v, nullptr, 10) : fallback;
    };
    s.threads   = static_cast<std::size_t>(std::max<std::int64_t>(
      1, number("SIRIUS_VSS_ROW_READ_THREADS", static_cast<std::int64_t>(s.threads))));
    s.gap_rows  = std::max<std::int64_t>(0, number("SIRIUS_VSS_ROW_READ_GAP", s.gap_rows));
    s.span_rows = std::max<std::int64_t>(1, number("SIRIUS_VSS_ROW_READ_SPAN", s.span_rows));
    return s;
  }
};

/// Build phase: the corpus is whatever the child scan deposited in the build port, walked in
/// the shared snapshot's order. A batch still device-resident is borrowed in place under a
/// read lock; one the downgrade executor has spilled is copied back device-side for the fold
/// step and released after it, exactly as a HOST-tier pin chunk is. So the same source serves
/// a corpus that fits and one that does not, and which case applies is decided per chunk at
/// staging time rather than per query at planning time.
class materialized_chunk_source : public vector_chunk_source {
 public:
  materialized_chunk_source(vss::materialized_side_buffer& buffer,
                            std::size_t column_index,
                            std::int64_t dim,
                            const telemetry::batch_telemetry_info& telemetry_info,
                            duckdb::SiriusContext* ctx)
    : _repo(buffer.repo()),
      _ctx(ctx),
      _batch_ids(buffer.batch_ids()),
      _telemetry_info(telemetry_info),
      _column_index(column_index),
      _dim(dim)
  {
    if (_ctx != nullptr) {
      auto spaces =
        _ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
      if (!spaces.empty()) { _host_space = spaces.front(); }
      auto const* to_disk = std::getenv("SIRIUS_VSS_TEST_CORPUS_TO_DISK");
      _to_disk_first      = to_disk != nullptr && std::string_view{to_disk} == "1";
    }
    if (_repo == nullptr) {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] build side has no snapshot; the build pipeline "
        "has not finished");
    }
    // Sizes up front: the task estimate and the neighbour-id base both need per-chunk rows
    // before anything is staged.
    _rows.reserve(_batch_ids.size());
    _bytes.reserve(_batch_ids.size());
    for (auto const id : _batch_ids) {
      auto batch = fetch(id);
      auto ro    = batch->to_read_only();
      if (ro.get_current_tier() == cucascade::memory::Tier::GPU) {
        auto const table = sirius::get_cudf_table_view(ro);
        auto const col   = table.column(static_cast<cudf::size_type>(_column_index));
        _rows.push_back(static_cast<std::size_t>(col.size()));
        // A half-stored chunk is staged as its halves and their FP32 widening, as below.
        _bytes.push_back(row_bytes() * _rows.back() +
                         (stored_half(col)
                            ? _rows.back() * static_cast<std::size_t>(_dim) * sizeof(std::uint16_t)
                            : 0));
      } else if (ro.get_current_tier() == cucascade::memory::Tier::DISK) {
        // From the file's column metadata, which stays in memory: restoring every spilled batch
        // just to count it would bring a corpus larger than the host pool back at once.
        auto const* data = ro.get_data();
        if (data == nullptr) {
          throw std::runtime_error(
            "[sirius_physical_vector_join_stream] build-side batch has no data representation");
        }
        auto const& col =
          data->cast<cucascade::disk_data_representation>().get_disk_table().columns.at(
            _column_index);
        // A half-stored chunk is staged as its halves, kept for the filter, and the FP32 rows
        // widened from them.
        _bytes.push_back(column_bytes(col) +
                         (stored_half(col) ? 2 * col.children[1].data_size : 0));
        _rows.push_back(static_cast<std::size_t>(col.num_rows));
      } else {
        // Rows from the column's own count: its bytes include the list offsets, and a probe
        // block is cut to exact rows.
        auto const& host = host_repr(ro);
        auto const& col  = host.get_host_table()->columns.at(_column_index);
        _bytes.push_back(host.column_size(_column_index) +
                         (stored_half(col) ? 2 * col.children[1].data_size : 0));
        _rows.push_back(static_cast<std::size_t>(col.num_rows));
      }
    }
  }

  [[nodiscard]] std::size_t num_chunks() const override { return _batch_ids.size(); }
  /// Reported as streaming: any chunk may have been spilled by the time it is staged, so a
  /// task must be sized as though it will have to copy one back.
  [[nodiscard]] bool is_streaming() const override { return true; }
  [[nodiscard]] std::size_t chunk_rows(std::size_t i) const override { return _rows.at(i); }
  [[nodiscard]] std::size_t chunk_bytes(std::size_t i) const override { return _bytes.at(i); }

  staged_vector_chunk stage(std::size_t i,
                            cucascade::memory::memory_space& space,
                            ::cuda::stream_ref stream) override
  {
    return resident(i, space, stream, /*own_reservation=*/true);
  }
  staged_vector_chunk stage_for_task(std::size_t i,
                                     cucascade::memory::memory_space& space,
                                     ::cuda::stream_ref stream) override
  {
    return resident(i, space, stream, /*own_reservation=*/false);
  }
  deferred_vector_chunk stage_deferred(std::size_t i,
                                       cucascade::memory::memory_space& space,
                                       ::cuda::stream_ref stream) override
  {
    deferred_vector_chunk out;
    out.chunk = resident(i, space, stream, /*own_reservation=*/true, &out.fill);
    return out;
  }
  void count_reads() override { _count_reads = true; }

  double read_rows(std::size_t column,
                   std::vector<chunk_row> const& rows,
                   float* out,
                   ::cuda::stream_ref stream,
                   rmm::device_async_resource_ref mr) override
  {
    auto const from     = std::chrono::steady_clock::now();
    auto const row_size = row_bytes();
    // A spilled batch's rows are read after every batch's place is known, on threads that only
    // read. The batches stay where they are while their read locks are held.
    // One read covers rows[first, last) of one file: a span from the first row's offset to the end
    // of the last, the rows landing at to + (j - first) * row_size.
    struct file_read {
      int fd;
      bool direct;
      std::string const* path;
      std::size_t base;
      std::size_t first;
      std::size_t last;
      std::byte* to;
    };
    static row_read_shape const shape = row_read_shape::from_env();
    std::vector<file_read> reads;
    std::vector<cucascade::read_only_data_batch> held;
    struct open_files {
      std::vector<int> fds;
      ~open_files()
      {
        for (auto const fd : fds) {
          ::close(fd);
        }
      }
    } files;
    auto const refuse = [&](std::size_t chunk) {
      throw std::runtime_error("[sirius_physical_vector_join_stream] column " +
                               std::to_string(column) + " of corpus batch " +
                               std::to_string(chunk) + " does not hold the rows asked of it as " +
                               std::to_string(_dim) + " FLOATs each");
    };
    for (std::size_t first = 0; first < rows.size();) {
      auto last            = first;
      std::int64_t largest = 0;
      for (; last < rows.size() && rows[last].chunk == rows[first].chunk; ++last) {
        largest = std::max(largest, rows[last].row);
      }
      auto const chunk          = rows[first].chunk;
      auto const n              = last - first;
      auto* const to            = reinterpret_cast<std::byte*>(out) + first * row_size;
      auto batch                = fetch(_batch_ids.at(chunk));
      auto ro                   = batch->to_read_only();
      auto const list_of_floats = [&](cucascade::memory::column_metadata const& meta) {
        return static_cast<cudf::type_id>(meta.type_id) == cudf::type_id::LIST &&
               meta.children.size() == 2 && meta.children[1].has_data &&
               static_cast<cudf::type_id>(meta.children[1].type_id) == cudf::type_id::FLOAT32 &&
               // Every row's values where its position says, as a whole unsliced batch has them.
               meta.children[1].data_size == static_cast<std::size_t>(meta.num_rows) * row_size &&
               largest < meta.num_rows;
      };
      if (ro.get_current_tier() == cucascade::memory::Tier::GPU) {
        auto const view =
          sirius::get_cudf_table_view(ro).column(static_cast<cudf::size_type>(column));
        if (view.type().id() != cudf::type_id::LIST || view.offset() != 0 ||
            largest >= view.size()) {
          refuse(chunk);
        }
        auto const values = cudf::lists_column_view{view}.child();
        if (values.type().id() != cudf::type_id::FLOAT32 ||
            static_cast<std::size_t>(values.size()) !=
              static_cast<std::size_t>(view.size()) * static_cast<std::size_t>(_dim)) {
          refuse(chunk);
        }
        std::vector<std::int64_t> ids(n);
        for (std::size_t i = 0; i < n; ++i) {
          ids[i] = rows[first + i].row;
        }
        rmm::device_uvector<std::int64_t> device_ids(n, stream, mr);
        rmm::device_uvector<float> gathered(n * static_cast<std::size_t>(_dim), stream, mr);
        // From a pageable vector, so the copy has completed when the call returns.
        CUDF_CUDA_TRY(cudaMemcpyAsync(device_ids.data(),
                                      ids.data(),
                                      n * sizeof(std::int64_t),
                                      cudaMemcpyHostToDevice,
                                      stream.get()));
        vss::gather_rows(values.data<float>(),
                         _dim,
                         device_ids.data(),
                         static_cast<std::int64_t>(n),
                         gathered.data(),
                         stream);
        CUDF_CUDA_TRY(
          cudaMemcpyAsync(to, gathered.data(), n * row_size, cudaMemcpyDeviceToHost, stream.get()));
        stream.sync();
      } else if (ro.get_current_tier() == cucascade::memory::Tier::DISK) {
        auto const& table =
          ro.get_data()->cast<cucascade::disk_data_representation>().get_disk_table();
        auto const& meta = table.columns.at(column);
        if (!list_of_floats(meta)) { refuse(chunk); }
        // Direct where the filesystem allows, as the chunk reads are: the rows' pages are read
        // once and would only crowd the page cache.
        bool direct = true;
        int fd      = ::open(table.file_path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd < 0) {
          direct = false;
          fd     = ::open(table.file_path.c_str(), O_RDONLY | O_CLOEXEC);
        }
        if (fd < 0) {
          throw std::runtime_error(
            "[sirius_physical_vector_join_stream] cannot open spilled batch " + table.file_path);
        }
        files.fds.push_back(fd);
        // Rows a few apart are read as one span: a read of a few more blocks costs about what
        // one of a block does. rows[] holds each chunk's rows in ascending order.
        for (std::size_t i = 0; i < n;) {
          auto j = i + 1;
          for (; j < n && rows[first + j].row > rows[first + j - 1].row &&
                 rows[first + j].row - rows[first + j - 1].row <= shape.gap_rows &&
                 rows[first + j].row - rows[first + i].row < shape.span_rows;
               ++j) {}
          reads.push_back({fd,
                           direct,
                           &table.file_path,
                           meta.children[1].data_offset,
                           first + i,
                           first + j,
                           to + i * row_size});
          i = j;
        }
        note_read(n * row_size);
        held.push_back(std::move(ro));
      } else {
        auto const& table = *host_repr(ro).get_host_table();
        auto const& meta  = table.columns.at(column);
        if (!list_of_floats(meta)) { refuse(chunk); }
        auto const blocks     = table.allocation->get_blocks();
        auto const block_size = table.allocation->block_size();
        for (std::size_t i = 0; i < n; ++i) {
          auto at =
            meta.children[1].data_offset + static_cast<std::size_t>(rows[first + i].row) * row_size;
          for (std::size_t done = 0; done < row_size;) {
            auto const within = at % block_size;
            auto const piece  = std::min(row_size - done, block_size - within);
            std::memcpy(to + i * row_size + done, blocks[at / block_size] + within, piece);
            done += piece;
            at += piece;
          }
        }
      }
      first = last;
    }
    if (!reads.empty()) {
      std::atomic<std::size_t> next{0};
      std::atomic<bool> failed{false};
      auto const offset_of = [&](file_read const& read, std::size_t j) {
        return read.base + static_cast<std::size_t>(rows[j].row) * row_size;
      };
      auto const read_some = [&] {
        // A direct read covers whole 4 KiB blocks of the file, into an aligned buffer: a span at
        // any offset lies within its size rounded up plus one block.
        constexpr std::size_t kAlign = 4096;
        auto const span_bytes        = static_cast<std::size_t>(shape.span_rows) * row_size;
        void* raw                    = nullptr;
        if (::posix_memalign(&raw, kAlign, rmm::align_up(span_bytes, kAlign) + kAlign) != 0) {
          failed = true;
          return;
        }
        auto* const block = static_cast<std::byte*>(raw);
        for (auto i = next.fetch_add(1); i < reads.size() && !failed; i = next.fetch_add(1)) {
          auto const& read = reads[i];
          auto const begin = offset_of(read, read.first);
          // One direct read of the blocks covering the span; a short or refused one is read
          // again row by row through the page cache.
          bool done = false;
          if (read.direct) {
            auto const base = begin / kAlign * kAlign;
            auto const need = offset_of(read, read.last - 1) + row_size - base;
            ssize_t r       = 0;
            do {
              r = ::pread(read.fd, block, rmm::align_up(need, kAlign), static_cast<off_t>(base));
            } while (r < 0 && errno == EINTR);
            if (r >= static_cast<ssize_t>(need)) {
              for (auto j = read.first; j < read.last; ++j) {
                std::memcpy(read.to + (j - read.first) * row_size,
                            block + (offset_of(read, j) - base),
                            row_size);
              }
              done = true;
            }
          }
          if (done) { continue; }
          int const fd = read.direct ? ::open(read.path->c_str(), O_RDONLY | O_CLOEXEC) : read.fd;
          for (auto j = read.first; fd >= 0 && j < read.last; ++j) {
            auto* const to = read.to + (j - read.first) * row_size;
            done           = false;
            for (std::size_t got = 0; !done;) {
              auto const r =
                ::pread(fd, to + got, row_size - got, static_cast<off_t>(offset_of(read, j) + got));
              if (r < 0 && errno == EINTR) { continue; }
              if (r <= 0) { break; }
              got += static_cast<std::size_t>(r);
              done = got == row_size;
            }
            if (!done) { break; }
          }
          if (read.direct && fd >= 0) { ::close(fd); }
          if (!done) { failed = true; }
        }
        std::free(raw);
      };
      std::vector<std::thread> readers;
      for (std::size_t t = 1; t < std::min<std::size_t>(shape.threads, (reads.size() + 63) / 64);
           ++t) {
        readers.emplace_back(read_some);
      }
      read_some();
      for (auto& reader : readers) {
        reader.join();
      }
      if (failed) {
        throw std::runtime_error(
          "[sirius_physical_vector_join_stream] reading single rows of a spilled batch failed");
      }
    }
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count();
  }

 private:
  void note_read(std::size_t bytes_moved) const
  {
    if (_count_reads && _ctx != nullptr) { _ctx->record_vector_join_corpus_stage(bytes_moved); }
  }

  /// Chunks staged and the time it took, by where the chunk was, summed over the process; printed
  /// every 256 chunks under SIRIUS_VECTOR_JOIN_PHASE_DEBUG.
  struct stage_times {
    std::array<std::atomic<std::uint64_t>, 3> chunks{};  ///< device, disk, host
    std::array<std::atomic<std::uint64_t>, 3> ns{};
  };
  static stage_times& staging_times()
  {
    static stage_times times;
    return times;
  }

  /// @p defer, when given, may be handed the read of a chunk on disk in place of running it.
  staged_vector_chunk resident(std::size_t i,
                               cucascade::memory::memory_space& space,
                               ::cuda::stream_ref stream,
                               bool own_reservation,
                               std::function<void()>* defer = nullptr)
  {
    static bool const timed = std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr;
    if (!timed) { return resident_untimed(i, space, stream, own_reservation, defer); }
    auto const from   = std::chrono::steady_clock::now();
    std::size_t where = 0;
    {
      auto batch      = fetch(_batch_ids.at(i));
      auto const tier = batch->to_read_only().get_current_tier();
      where           = tier == cucascade::memory::Tier::GPU    ? 0
                        : tier == cucascade::memory::Tier::DISK ? 1
                                                                : 2;
    }
    auto out    = resident_untimed(i, space, stream, own_reservation, defer);
    auto& times = staging_times();
    times.ns[where] += static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - from)
        .count());
    ++times.chunks[where];
    if ((times.chunks[0] + times.chunks[1] + times.chunks[2]) % 256 == 0) {
      auto const& read = vss::spilled_read_timers();
      std::fprintf(stderr,
                   "[vecjoin-phase] corpus staging so far: on device %llu chunks %.1f s, from disk "
                   "%llu chunks %.1f s (file %.1f s, copy wait %.1f s, %.1f GiB), from host %llu "
                   "chunks %.1f s\n",
                   static_cast<unsigned long long>(times.chunks[0].load()),
                   static_cast<double>(times.ns[0].load()) * 1e-9,
                   static_cast<unsigned long long>(times.chunks[1].load()),
                   static_cast<double>(times.ns[1].load()) * 1e-9,
                   static_cast<double>(read.file_ns.load()) * 1e-9,
                   static_cast<double>(read.copy_ns.load()) * 1e-9,
                   static_cast<double>(read.bytes.load()) / 1073741824.0,
                   static_cast<unsigned long long>(times.chunks[2].load()),
                   static_cast<double>(times.ns[2].load()) * 1e-9);
    }
    return out;
  }

  staged_vector_chunk resident_untimed(std::size_t i,
                                       cucascade::memory::memory_space& space,
                                       ::cuda::stream_ref stream,
                                       bool own_reservation,
                                       std::function<void()>* defer)
  {
    auto batch = fetch(_batch_ids.at(i));
    if (_to_disk_first) { write_to_disk(batch, stream); }
    auto ro = batch->to_read_only();
    if (ro.get_current_tier() == cucascade::memory::Tier::GPU) {
      note_read(0);
      return widened(borrowed(std::move(ro)), space, stream, own_reservation);
    }

    // Spilled: copy just the vector column back, the rest of the batch is dead weight on the
    // wire. As on the HOST-tier pin path, a chunk staged for the corpus fold reserves its own
    // copy (spilling first if it must), while the task's probe chunk draws on the task's budget.
    // The slice references the batch's host allocation, so the borrow is held across the copy.
    // A batch the engine took all the way to disk is read from its file, the column alone, and
    // stays there; a shape that read does not take comes back to host through the engine.
    if (ro.get_current_tier() == cucascade::memory::Tier::DISK) {
      if (auto const layout = spilled_layout(ro, _column_index)) {
        bool const half =
          static_cast<cudf::type_id>(layout->values->type_id) == cudf::type_id::INT16 &&
          layout->offsets != nullptr;
        auto const rows   = half && layout->offsets->num_rows > 0
                              ? static_cast<std::size_t>(layout->offsets->num_rows) - 1
                              : 0;
        auto const values = half ? static_cast<std::size_t>(layout->values->num_rows) : 0;
        auto const wide   = half ? widened_layout(rows, values).bytes : 0;
        if (own_reservation && !vss::make_staging_room(_ctx, space, stream, layout->bytes + wide)) {
          vss::throw_staging_shortfall(
            space,
            layout->bytes + wide,
            "[sirius_physical_vector_join_stream] batch " + std::to_string(i));
        }
        // Counted once it is staged: one without room here is staged again on the task's budget.
        note_read(layout->bytes);
        auto buffer = std::make_unique<rmm::device_buffer>(
          layout->bytes, stream, space.get_default_allocator());
        if (half) {
          // Half the bytes off the drive, widened on the device: the chunk is then the FP32 list
          // every reader expects, and the rows as stored stay beside it for the filter.
          auto fp32 =
            std::make_unique<rmm::device_buffer>(wide, stream, space.get_default_allocator());
          staged_vector_chunk out{widened_chunk_view(*fp32, rows, values), nullptr};
          auto fill = [reader = std::make_shared<cucascade::read_only_data_batch>(std::move(ro)),
                       layout = *layout,
                       raw    = buffer.get(),
                       target = fp32.get(),
                       rows,
                       values,
                       stream] {
            fill_spilled_column(*reader, layout, *raw, stream);
            widen_half_chunk(static_cast<std::int32_t const*>(raw->data()),
                             reinterpret_cast<std::uint16_t const*>(
                               static_cast<std::byte const*>(raw->data()) + layout.values_at),
                             rows,
                             values,
                             *target,
                             stream);
          };
          if (defer != nullptr) {
            *defer = std::move(fill);
          } else {
            fill();
          }
          out.buffer         = std::move(fp32);
          out.half           = std::move(buffer);
          out.half_values_at = layout->values_at;
          return out;
        }
        staged_vector_chunk out{spilled_column_view(ro, _column_index, *layout, *buffer), nullptr};
        if (defer != nullptr) {
          // The read lock goes with the read: it is what keeps the file in place.
          *defer = [reader = std::make_shared<cucascade::read_only_data_batch>(std::move(ro)),
                    layout = *layout,
                    target = buffer.get(),
                    stream] { fill_spilled_column(*reader, layout, *target, stream); };
        } else {
          fill_spilled_column(ro, *layout, *buffer, stream);
        }
        out.buffer = std::move(buffer);
        return out;
      }
      if (_host_space != nullptr && pipeline::larger_than_whole_space(ro, *_host_space)) {
        note_read(ro.get_data()->get_size_in_bytes());
        return widened(borrowed(device_resident(batch, std::move(ro), space, stream)),
                       space,
                       stream,
                       own_reservation);
      }
      ro = host_resident(batch, std::move(ro));
    }
    std::array<std::size_t, 1> const cols{_column_index};
    auto data_rep    = host_repr(ro).slice(cols);
    auto const bytes = data_rep->get_size_in_bytes();

    if (own_reservation && !vss::make_staging_room(_ctx, space, stream, bytes)) {
      vss::throw_staging_shortfall(
        space, bytes, "[sirius_physical_vector_join_stream] batch " + std::to_string(i));
    }
    note_read(bytes);

    auto const batch_id = sirius::get_next_batch_id();
    auto staged         = cucascade::data_batch::make(
      batch_id,
      std::move(data_rep),
      telemetry::quent_data_batch_probe::create(_telemetry_info, batch_id));
    {
      auto mut = staged->to_mutable();
      mut.convert_to<cucascade::gpu_table_representation>(
        sirius::converter_registry::get(), &space, stream);
      mut.rebind_stream(stream);  // the converter binds the copy to its own stream
    }
    auto const table = sirius::get_cudf_table_view(*staged);
    return widened(staged_vector_chunk{table.column(0), std::move(staged), std::move(ro)},
                   space,
                   stream,
                   own_reservation);
  }

 private:
  /// @p chunk itself unless its rows are half-stored: then their FP32 copy, made on the device,
  /// with the staged halves released.
  staged_vector_chunk widened(staged_vector_chunk chunk,
                              cucascade::memory::memory_space& space,
                              ::cuda::stream_ref stream,
                              bool own_reservation) const
  {
    if (!stored_half(chunk.view)) { return chunk; }
    cudf::lists_column_view const lists{chunk.view};
    auto const rows   = static_cast<std::size_t>(chunk.view.size());
    auto const values = static_cast<std::size_t>(lists.child().size());
    if (chunk.view.offset() != 0 || (rows > 0 && lists.offsets().size() != chunk.view.size() + 1)) {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] a half-stored corpus batch is sliced");
    }
    auto const wide = widened_layout(rows, values).bytes;
    if (own_reservation && !vss::make_staging_room(_ctx, space, stream, wide)) {
      vss::throw_staging_shortfall(
        space, wide, "[sirius_physical_vector_join_stream] half-stored batch");
    }
    auto fp32 = std::make_unique<rmm::device_buffer>(wide, stream, space.get_default_allocator());
    widen_half_chunk(lists.offsets().data<std::int32_t>(),
                     reinterpret_cast<std::uint16_t const*>(lists.child().data<std::int16_t>()),
                     rows,
                     values,
                     *fp32,
                     stream);
    staged_vector_chunk out{widened_chunk_view(*fp32, rows, values), nullptr};
    out.buffer = std::move(fp32);
    // The halves it was made from go now.
    if (chunk.owner) { chunk.owner->to_mutable().rebind_stream(stream); }
    chunk = staged_vector_chunk{};
    return out;
  }

  [[nodiscard]] std::size_t row_bytes() const
  {
    return static_cast<std::size_t>(_dim) * sizeof(float);
  }

  [[nodiscard]] std::shared_ptr<cucascade::data_batch> fetch(std::uint64_t id) const
  {
    auto batch = _repo->get_data_batch_by_id(id, /*partition_idx=*/0);
    if (!batch) {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] build-side batch " + std::to_string(id) +
        " is no longer in the repository; the corpus must outlive every probe chunk");
    }
    return batch;
  }

  /// The vector column of a batch on the device. Borrowed, not owned: the reader holds the batch
  /// alive as well as locked, and `owner` stays null so the fold does not try to rebind a stream on
  /// memory it did not allocate.
  staged_vector_chunk borrowed(cucascade::read_only_data_batch ro) const
  {
    auto const table = sirius::get_cudf_table_view(ro);
    auto const view  = table.column(static_cast<cudf::size_type>(_column_index));
    return staged_vector_chunk{view, nullptr, std::move(ro)};
  }

  /// SIRIUS_VSS_TEST_CORPUS_TO_DISK=1 (tests): before a batch is staged it goes to disk, through
  /// the host pool, as the downgrade executor would move it, unless a reader holds it. A staging
  /// that finds it free so reads it back from its file.
  void write_to_disk(const std::shared_ptr<cucascade::data_batch>& batch,
                     ::cuda::stream_ref stream) const
  {
    auto& manager    = _ctx->get_memory_manager();
    auto const disks = manager.get_memory_spaces_for_tier(cucascade::memory::Tier::DISK);
    if (disks.empty() || _host_space == nullptr) { return; }
    cucascade::memory::memory_space const* from = nullptr;
    {
      auto const ro = batch->to_read_only();
      from          = ro.get_memory_space();
    }
    if (from != nullptr && from->get_tier() == cucascade::memory::Tier::GPU) {
      // From this space only, so a batch the engine moved meanwhile stays where it went.
      if (!sirius::convertible_data_batch(batch, from)
             .convert({_host_space}, stream, manager, /*blocking=*/false)) {
        return;
      }
      from = _host_space;
    }
    if (from != nullptr && from->get_tier() == cucascade::memory::Tier::HOST) {
      std::ignore = sirius::convertible_data_batch(batch, from)
                      .convert({disks.front()}, stream, manager, /*blocking=*/false);
    }
  }

  /// Brings a disk-resident build batch back to the device through the engine (in place) and
  /// returns a fresh read lock on it; @p ro is the lock the caller held and is released first.
  cucascade::read_only_data_batch device_resident(
    const std::shared_ptr<cucascade::data_batch>& batch,
    cucascade::read_only_data_batch ro,
    const cucascade::memory::memory_space& space,
    ::cuda::stream_ref stream) const
  {
    std::ignore = cucascade::data_batch::to_idle(std::move(ro));
    auto prepared =
      pipeline::lock_and_prepare_batch(batch, &space, ::cuda::stream_ref{stream.get()});
    if (!prepared) {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] could not restore a disk-resident build batch");
    }
    return std::visit([](auto& r) { return std::move(r.ro_lock); }, *prepared);
  }

  /// Brings a disk-resident build batch back to the host tier through the engine (in place) and
  /// returns a fresh read lock on it; @p ro is the lock the caller held and is released first.
  cucascade::read_only_data_batch host_resident(const std::shared_ptr<cucascade::data_batch>& batch,
                                                cucascade::read_only_data_batch ro) const
  {
    if (_host_space == nullptr) {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] build-side batch is on disk and no HOST memory "
        "space is available to restore it");
    }
    std::ignore = cucascade::data_batch::to_idle(std::move(ro));
    auto prepared =
      pipeline::lock_and_prepare_batch(batch, _host_space, ::cuda::stream_ref{cudaStreamPerThread});
    if (!prepared) {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] could not restore a disk-resident build batch");
    }
    return std::visit([](auto& r) { return std::move(r.ro_lock); }, *prepared);
  }

  /// A spilled column's bytes: its own buffers and its children's (a list's offsets and values).
  static std::size_t column_bytes(cucascade::memory::column_metadata const& col)
  {
    std::size_t bytes = (col.has_data ? col.data_size : 0) + col.null_mask_size;
    for (auto const& child : col.children) {
      bytes += column_bytes(child);
    }
    return bytes;
  }

  static const cucascade::host_data_representation& host_repr(
    const cucascade::read_only_data_batch& ro)
  {
    const auto* data = ro.get_data();
    if (data == nullptr) {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] build-side batch has no data representation");
    }
    return data->cast<cucascade::host_data_representation>();
  }

  cucascade::shared_data_repository* _repo;
  duckdb::SiriusContext* _ctx{nullptr};
  const cucascade::memory::memory_space* _host_space{nullptr};
  bool _to_disk_first{false};
  std::vector<std::uint64_t> _batch_ids;
  std::vector<std::size_t> _rows;
  std::vector<std::size_t> _bytes;
  telemetry::batch_telemetry_info _telemetry_info;
  std::size_t _column_index{0};
  std::int64_t _dim{0};
  bool _count_reads{false};
};

}  // namespace

cucascade::host_data_representation const& uncompressed_host_chunk(
  cucascade::idata_representation const& chunk)
{
  auto const* host = dynamic_cast<cucascade::host_data_representation const*>(&chunk);
  if (host == nullptr) {
    throw std::runtime_error(
      "[sirius_physical_vector_join_stream] the corpus is pinned with host compression, which "
      "the vector join cannot stream; pin it with compression => false");
  }
  return *host;
}

std::size_t chunk_read_ahead_depth()
{
  auto const* v = std::getenv("SIRIUS_VSS_READ_AHEAD_DEPTH");
  return v != nullptr ? std::max<std::size_t>(1, std::strtoull(v, nullptr, 10)) : std::size_t{3};
}

bool chunk_read_ahead_on()
{
  auto const* v = std::getenv("SIRIUS_VSS_READ_AHEAD");
  return v == nullptr || std::string_view{v} != "0";
}

std::size_t split_read_bytes(op::scan::deferred_splits::split const& split, std::int64_t dim)
{
  auto const vectors = split.rows * static_cast<std::size_t>(dim) * sizeof(float);
  auto const others  = split.working_set_bytes > vectors ? split.working_set_bytes - vectors : 0;
  return 2 * split.working_set_bytes + others + (std::size_t{1} << 20);
}

std::size_t check_deferred_splits(std::vector<op::scan::deferred_splits::split> const& splits,
                                  op::scan::sirius_gpu_scan_operator& scan,
                                  std::size_t parked_chunks)
{
  if (splits.empty()) { return 0; }
  auto const* native =
    dynamic_cast<op::scan::duckdb_native_gpu_ingestible const*>(&scan.get_ingestible());
  if (native == nullptr) {
    throw std::logic_error(
      "[sirius_physical_vector_join_stream] deferred probe splits of a scan "
      "that does not read a stored DuckDB table");
  }
  std::size_t not_one_run = 0;
  std::vector<std::pair<std::uint64_t, std::uint64_t>> row_groups;
  for (auto const& split : splits) {
    for (std::size_t g = 1; g < split.row_groups.size(); ++g) {
      if (split.row_groups[g].first !=
          split.row_groups[g - 1].first + split.row_groups[g - 1].second) {
        ++not_one_run;
        break;
      }
    }
    row_groups.insert(row_groups.end(), split.row_groups.begin(), split.row_groups.end());
  }
  std::sort(row_groups.begin(), row_groups.end());
  auto const table_rows = native->persisted_row_count();
  std::uint64_t end = 0, rows = 0;
  for (auto const& [start, count] : row_groups) {
    if (start < end || start + count > table_rows) {
      throw std::logic_error(std::format(
        "[sirius_physical_vector_join_stream] a deferred probe row group of rows [{}, {}) overlaps "
        "another (ending at row {}) or passes the table's {} rows",
        start,
        start + count,
        end,
        table_rows));
    }
    end = start + count;
    rows += count;
  }
  if (parked_chunks == 0 && rows != table_rows) {
    throw std::logic_error(
      std::format("[sirius_physical_vector_join_stream] the probe's deferred splits hold {} rows "
                  "and its scan parked none, but the table holds {}",
                  rows,
                  table_rows));
  }
  return not_one_run;
}

staged_vector_chunk stage_for_fold(vector_chunk_source& source,
                                   std::size_t j,
                                   cucascade::memory::memory_space& space,
                                   ::cuda::stream_ref stage_on,
                                   ::cuda::stream_ref stream)
{
  try {
    return source.stage(j, space, stage_on);
  } catch (std::exception const& e) {
    if (!memory::is_out_of_memory(e)) { throw; }
    return source.stage_for_task(j, space, stream);
  }
}

std::unique_ptr<vector_chunk_source> make_materialized_chunk_source(
  sirius::vss::materialized_side_buffer& buffer,
  std::size_t column_index,
  std::int64_t dim,
  const telemetry::batch_telemetry_info& telemetry_info,
  duckdb::SiriusContext* ctx)
{
  return std::make_unique<materialized_chunk_source>(
    buffer, column_index, dim, telemetry_info, ctx);
}

std::optional<std::vector<std::array<std::int32_t, 2>>> materialized_column_ends(
  sirius::vss::materialized_side_buffer const& buffer, std::size_t column_index)
{
  auto* const repo = buffer.repo();
  if (repo == nullptr) { return std::nullopt; }
  auto const ids = buffer.batch_ids();
  std::vector<std::array<std::int32_t, 2>> out;
  out.reserve(ids.size());
  constexpr auto kEmpty   = std::numeric_limits<std::int32_t>::max();
  auto const int32_column = [](cucascade::memory::column_metadata const& meta) {
    return static_cast<cudf::type_id>(meta.type_id) == cudf::type_id::INT32 && meta.has_data &&
           !(meta.has_null_mask && meta.null_count != 0) &&
           meta.data_size >= static_cast<std::size_t>(meta.num_rows) * sizeof(std::int32_t);
  };
  for (auto const id : ids) {
    auto batch = repo->get_data_batch_by_id(id, 0);
    if (batch == nullptr) { return std::nullopt; }
    auto ro = batch->to_read_only();
    std::array<std::int32_t, 2> ends{kEmpty, kEmpty};
    if (ro.get_current_tier() == cucascade::memory::Tier::GPU) {
      auto const table = sirius::get_cudf_table_view(ro);
      if (column_index >= static_cast<std::size_t>(table.num_columns())) { return std::nullopt; }
      auto const col = table.column(static_cast<cudf::size_type>(column_index));
      if (col.type().id() != cudf::type_id::INT32 || col.null_count() != 0) { return std::nullopt; }
      if (col.size() > 0) {
        CUDF_CUDA_TRY(cudaMemcpy(
          &ends[0], col.data<std::int32_t>(), sizeof(std::int32_t), cudaMemcpyDeviceToHost));
        CUDF_CUDA_TRY(cudaMemcpy(&ends[1],
                                 col.data<std::int32_t>() + (col.size() - 1),
                                 sizeof(std::int32_t),
                                 cudaMemcpyDeviceToHost));
      }
    } else if (ro.get_current_tier() == cucascade::memory::Tier::DISK) {
      auto const* data = ro.get_data();
      if (data == nullptr) { return std::nullopt; }
      auto const& table = data->cast<cucascade::disk_data_representation>().get_disk_table();
      if (column_index >= table.columns.size()) { return std::nullopt; }
      auto const& meta = table.columns[column_index];
      if (!int32_column(meta)) { return std::nullopt; }
      if (meta.num_rows > 0) {
        int const fd = ::open(table.file_path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) { return std::nullopt; }
        bool read_all = true;
        for (int end = 0; end < 2 && read_all; ++end) {
          auto const row = end == 0 ? 0 : meta.num_rows - 1;
          auto const at  = meta.data_offset + static_cast<std::size_t>(row) * sizeof(std::int32_t);
          ssize_t r      = 0;
          do {
            r = ::pread(fd, &ends[end], sizeof(std::int32_t), static_cast<off_t>(at));
          } while (r < 0 && errno == EINTR);
          read_all = r == static_cast<ssize_t>(sizeof(std::int32_t));
        }
        ::close(fd);
        if (!read_all) { return std::nullopt; }
      }
    } else {
      auto const* data = ro.get_data();
      if (data == nullptr) { return std::nullopt; }
      auto const& table = *data->cast<cucascade::host_data_representation>().get_host_table();
      if (column_index >= table.columns.size()) { return std::nullopt; }
      auto const& meta = table.columns[column_index];
      if (!int32_column(meta)) { return std::nullopt; }
      auto const blocks     = table.allocation->get_blocks();
      auto const block_size = table.allocation->block_size();
      for (int end = 0; end < 2 && meta.num_rows > 0; ++end) {
        auto const row = end == 0 ? 0 : meta.num_rows - 1;
        auto at        = meta.data_offset + static_cast<std::size_t>(row) * sizeof(std::int32_t);
        auto* to       = reinterpret_cast<std::byte*>(&ends[end]);
        for (std::size_t done = 0; done < sizeof(std::int32_t);) {
          auto const within = at % block_size;
          auto const piece  = std::min(sizeof(std::int32_t) - done, block_size - within);
          std::memcpy(to + done, blocks[at / block_size] + within, piece);
          done += piece;
          at += piece;
        }
      }
    }
    out.push_back(ends);
  }
  return out;
}

std::unique_ptr<vector_chunk_source> make_gpu_pinned_chunk_source(
  const sirius::scan_manager::pinned_entry& pin,
  const std::string& column,
  cucascade::memory::memory_space& space)
{
  return std::make_unique<gpu_pinned_chunk_source>(pin, column, space);
}

std::unique_ptr<vector_chunk_source> make_cluster_lists_chunk_source(
  const vss::cluster_lists& lists, duckdb::SiriusContext* ctx)
{
  return std::make_unique<cluster_lists_chunk_source>(lists, /*exact_rows=*/false, ctx);
}

std::unique_ptr<vector_chunk_source> make_host_pinned_chunk_source(
  const sirius::scan_manager::pinned_entry& pin,
  const std::string& column,
  const telemetry::batch_telemetry_info& telemetry_info)
{
  return std::make_unique<host_pinned_chunk_source>(pin, column, telemetry_info);
}

}  // namespace sirius::op
