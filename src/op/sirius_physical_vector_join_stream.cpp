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

#include "creator/task_creator.hpp"
#include "cuda/vss/brute_force_search.hpp"
#include "cuda/vss/brute_force_threshold.hpp"
#include "cuda/vss/cudf_raft_interop.hpp"
#include "cuda/vss/knn_merge.hpp"
#include "data/data_batch_utils.hpp"
#include "data/sirius_converter_registry.hpp"
#include "downgrade/memory_room.hpp"
#include "duckdb/common/exception.hpp"
#include "memory/defragmenter_oom_policy.hpp"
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
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <typeinfo>
#include <utility>
#include <vector>

namespace sirius::op {

namespace {

// Mean seed work per (task, nearest cluster) slice, in multiply-adds, from which a task over
// clustered FLOAT16 device lists ranks its nearest clusters on tensor cores instead of seeding
// them. On an RTX A5000 the ranked pass costs 2-5x the seed below ~3e6, 1.03x at 1.0e7, 0.94x at
// 2.7e7 and 0.79-0.84x from 8e7. 2^24 stays within 10 % of the faster method at every point
// measured.
constexpr double kSweep0RankedSliceMacs = 0x1p24;

/// Share of the device one probe block over a scanned corpus may plan for.
constexpr double kScannedBlockDeviceShare = 0.8;

/// Share of the host pool host lists may fill and still be read from memory: where the host's
/// downgrade monitor stops by default.
constexpr double kListsHostShare = 0.8;

/// Share of the host pool the probe rows of the blocks in flight may plan for. Below the 80 % at
/// which the host's downgrade monitor stops by default, so they do not spill themselves.
constexpr double kBlockRowsHostShare = 0.6;

/// Candidates a radius join's flush over half-rounded rows decides at a time
/// (half_radius_flush()): its verdicts and the pairs it takes out, 41 bytes a candidate, stay
/// within the flush margin.
constexpr std::int64_t kHalfRadiusFlushPiece = std::int64_t{1} << 20;

/// Merged candidates a top-k flush over half-rounded rows decides and logs at a time
/// (keep_half_contenders()), at the same 41 bytes a candidate.
constexpr std::size_t kHalfLogPart = std::size_t{1} << 22;

/// Device bytes a top-k flush of @p pending bounded candidates allocates beside the candidate
/// buffer, for a block of @p n_left rows. Its steps run one after another, so this is the largest:
/// the gap trim (the codes grouped by row, then keep_within_row_limit()), a re-score over a host
/// pin's rows, which sorts the pairs first, and the merge. With half intervals the FP32 distances
/// are kept aside through the merge and through the trim of the pairs' log
/// (keep_half_contenders()).
std::size_t flush_scratch(
  std::int64_t pending, std::int64_t n_left, std::int64_t k, bool half_intervals, bool pin_rescore)
{
  if (pending <= 0) { return 0; }
  auto const n    = static_cast<std::size_t>(pending);
  auto const rows = static_cast<std::size_t>(n_left) + 1;
  auto const gap =
    std::max(vss::gap_rescore_bound_scratch(pending, n_left, k),
             rows * 2 * sizeof(std::int32_t) + vss::keep_within_row_limit_scratch(pending));
  auto const rescore = pin_rescore ? vss::exact_distances_pin_scratch(pending) : std::size_t{0};
  auto const merge   = vss::merge_bound_candidates_scratch(n_left, k, pending);
  auto const log = half_intervals ? 41 * std::min(n, kHalfLogPart) : 0;
  auto const kept_aside = half_intervals ? n * sizeof(float) : 0;
  // The gap trim's limits, kept for the block from its first flush on, and the selections' own
  // temporaries, a few KB each, rounded up.
  auto const gap_limit = rows * sizeof(float);
  return std::max({gap, rescore, kept_aside + std::max(merge, log)}) + gap_limit +
         (std::size_t{1} << 20);
}

/// Chunks whose reads may be queued at once (SIRIUS_VSS_READ_AHEAD_DEPTH; 1 = only the next), and
/// whether a thread of the task's reads them (SIRIUS_VSS_READ_AHEAD).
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

/// Whether a block's room in the host pool is made while its rows are read rather than before
/// (SIRIUS_VSS_PROBE_ROOM_AHEAD=1; default off): the spill it takes then overlaps the reads.
bool probe_room_ahead_on()
{
  auto const* v = std::getenv("SIRIUS_VSS_PROBE_ROOM_AHEAD");
  return v != nullptr && std::string_view{v} == "1";
}

/// Probe rows of a block routed, or brought back from the host, at once.
constexpr std::int64_t kRoutedPieceRows = std::int64_t{1} << 17;

/// Probe rows a sweep over host probe rows ranks at once (rank_on_host_rows(), bound_first_met()).
constexpr std::int64_t kFirstMetPieceRows = std::int64_t{1} << 16;

/// Why a probe block cannot be cut, where nothing else can make it fit.
constexpr char const* kTooFewRowsToCut   = "too few rows to cut";
constexpr char const* kCutAsOftenAsItMay = "cut as often as it may be";

/// Whether the probe block this thread runs was admitted with all the device it could be given
/// (SIRIUS_VSS_TEST_BLOCK_OOM_PARTIAL).
thread_local bool tl_block_whole_device = false;
/// Set when the block this thread runs was cut short of room once it knew its needs, and the
/// out-of-memory it throws is that cut's, not a failure.
thread_local bool tl_block_cut_in_task = false;
/// Set when the block this thread runs ran out of device memory reading a split of a probe read
/// from its table, holding its rows on the host: nothing else of the block was on the device.
thread_local bool tl_probe_split_read_failed = false;

/// Probe blocks at once over a scanned corpus (SIRIUS_VSS_DEVICE_BLOCK_TASKS, default 1).
std::size_t scanned_block_tasks()
{
  auto const* v = std::getenv("SIRIUS_VSS_DEVICE_BLOCK_TASKS");
  return v != nullptr ? static_cast<std::size_t>(std::max(1.0, std::atof(v))) : 1;
}

/// Probe rows one threshold search of a pair task takes: its prepared copy of them stays within
/// what a score tile holds, and its pairs leave between searches. SIRIUS_VSS_PAIR_CALL_ROWS sets
/// it.
std::int64_t pair_call_rows(std::int64_t dim)
{
  if (auto const* v = std::getenv("SIRIUS_VSS_PAIR_CALL_ROWS"); v != nullptr) {
    return std::max<std::int64_t>(1, std::atoll(v));
  }
  return std::max<std::int64_t>(
    1,
    static_cast<std::int64_t>(vss::gemm_search_tile_bytes() /
                              (static_cast<std::size_t>(dim + 4) * sizeof(float))));
}

/// Whether a threshold search that threw would fit over fewer probe rows.
bool search_can_shrink(std::exception const& thrown)
{
  return dynamic_cast<rmm::out_of_memory const*>(&thrown) != nullptr ||
         dynamic_cast<vss::threshold_pairs_exceed_device const*>(&thrown) != nullptr ||
         dynamic_cast<std::overflow_error const*>(&thrown) != nullptr;
}

/// Waits for the stream as a scope ends, before the buffers and locks declared ahead of it go.
class sync_stream_on_exit {
 public:
  explicit sync_stream_on_exit(rmm::cuda_stream_view stream) : _stream(stream) {}
  sync_stream_on_exit(sync_stream_on_exit const&)            = delete;
  sync_stream_on_exit& operator=(sync_stream_on_exit const&) = delete;
  ~sync_stream_on_exit() { _stream.synchronize_no_throw(); }

 private:
  rmm::cuda_stream_view _stream;
};

/// Waits for the stream as a scope ends by a throw, before the buffers declared ahead of it go.
class sync_stream_on_throw {
 public:
  explicit sync_stream_on_throw(rmm::cuda_stream_view stream) : _stream(stream) {}
  sync_stream_on_throw(sync_stream_on_throw const&)            = delete;
  sync_stream_on_throw& operator=(sync_stream_on_throw const&) = delete;
  ~sync_stream_on_throw()
  {
    if (std::uncaught_exceptions() > _exceptions_at_start) { _stream.synchronize_no_throw(); }
  }

 private:
  rmm::cuda_stream_view _stream;
  int const _exceptions_at_start{std::uncaught_exceptions()};
};

/// A task's place under vector_join_admission: released, it makes room and asks the task creator
/// for this join's next tasks, as a streaming source does when data arrives (schedule() only
/// enqueues, so any thread may call it).
struct admission_ticket {
  explicit admission_ticket(std::shared_ptr<vector_join_admission> admission)
    : _admission(std::move(admission))
  {
  }
  admission_ticket(admission_ticket const&)            = delete;
  admission_ticket& operator=(admission_ticket const&) = delete;
  ~admission_ticket()
  {
    {
      std::lock_guard<std::mutex> lock(_admission->mutex);
      if (_claimed) { _admission->give_back(_admission->settling); }
      _admission->give_back(_settling ? _admission->settling : _admission->in_flight);
    }
    rearm();
  }

  [[nodiscard]] bool claimed() const
  {
    std::lock_guard<std::mutex> lock(_admission->mutex);
    return _claimed;
  }

  /// Holds the join's settle place, if it is free, while the task still holds its own.
  bool claim_settle()
  {
    std::lock_guard<std::mutex> lock(_admission->mutex);
    if (_settling || _claimed || _admission->settling != 0) { return false; }
    ++_admission->settling;
    _claimed = true;
    return true;
  }

  /// With the settle place claimed: gives the task's place up, and asks for the next task; or
  /// (@p settles false) gives the claim back.
  void end_claim(bool settles)
  {
    {
      std::lock_guard<std::mutex> lock(_admission->mutex);
      if (!_claimed) { return; }
      _claimed = false;
      if (!settles) {
        _admission->give_back(_admission->settling);
        return;
      }
      _admission->give_back(_admission->in_flight);
      _settling = true;
    }
    rearm();
  }

  /// A task retried after it took the settle place is counted as running again. It does not wait
  /// for a place: the engine has granted its reservation, which is what bounds the device.
  void rejoin()
  {
    std::lock_guard<std::mutex> lock(_admission->mutex);
    if (_claimed) {
      _admission->give_back(_admission->settling);
      _claimed = false;
    }
    if (!_settling) { return; }
    _admission->give_back(_admission->settling);
    ++_admission->in_flight;
    _settling = false;
  }

 private:
  void rearm() const
  {
    try {
      if (auto p = _admission->pipeline.lock()) {
        auto* creator = p->get_task_creator();
        auto head     = p->get_source();
        if (creator != nullptr && head) { creator->schedule(head.get()); }
      }
    } catch (std::exception const& e) {
      SIRIUS_LOG_WARN("[sirius_physical_vector_join_stream] re-arming after a task: {}", e.what());
    }
  }

  std::shared_ptr<vector_join_admission> _admission;
  bool _settling{false};
  bool _claimed{false};
};

/// The admission ticket a task input carries (every ticket is one), or null.
admission_ticket* ticket_of(std::shared_ptr<void> const& ticket)
{ return static_cast<admission_ticket*>(ticket.get()); }

/// A host-tier pin chunk as the uncompressed host table the corpus stream slices and sizes. A
/// compressed pin chunk has no per-column size to stage by, so it is refused with what to change.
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

/// A column's bytes as a host or disk batch records them.
std::size_t column_metadata_bytes(cucascade::memory::column_metadata const& m)
{
  auto bytes = (m.has_null_mask ? m.null_mask_size : 0) + (m.has_data ? m.data_size : 0);
  for (auto const& child : m.children) {
    bytes += column_metadata_bytes(child);
  }
  return bytes;
}

/// A device column's bytes; a string column's characters are taken as 16 a row.
std::size_t column_view_bytes(cudf::column_view const& v)
{
  auto const rows = static_cast<std::size_t>(v.size());
  auto bytes      = v.nullable() ? cudf::bitmask_allocation_size_bytes(v.size()) : 0;
  if (cudf::is_fixed_width(v.type())) { return bytes + rows * cudf::size_of(v.type()); }
  if (v.type().id() == cudf::type_id::STRING) { bytes += rows * 16; }
  for (auto c = v.child_begin(); c != v.child_end(); ++c) {
    bytes += column_view_bytes(*c);
  }
  return bytes;
}

/// What the materialize stage keeps on the device for the rest of the query over a scanned corpus:
/// the corpus's @p n_out output columns concatenated (columns 1.. of its batches, see
/// sirius_physical_vector_join_materialize::build_side_output_columns()). Read from the first
/// batch and scaled to @p total_rows.
std::size_t answer_columns_bytes(vss::materialized_side_buffer const& side,
                                 std::size_t n_out,
                                 std::int64_t total_rows)
{
  auto* repo     = side.repo();
  auto const ids = side.batch_ids();
  if (n_out == 0 || repo == nullptr || ids.empty() || total_rows <= 0) { return 0; }
  auto batch = repo->get_data_batch_by_id(ids.front(), /*partition_idx=*/0);
  if (!batch) { return 0; }
  auto ro              = batch->to_read_only();
  std::size_t bytes    = 0;
  std::int64_t rows    = 0;
  auto const* data     = ro.get_data();
  auto const from_meta = [&](std::vector<cucascade::memory::column_metadata> const& columns) {
    if (columns.size() <= n_out) { return; }
    rows = columns.front().num_rows;
    for (std::size_t c = 1; c <= n_out; ++c) {
      bytes += column_metadata_bytes(columns[c]);
    }
  };
  if (ro.get_current_tier() == cucascade::memory::Tier::GPU) {
    auto const table = sirius::get_cudf_table_view(ro);
    if (static_cast<std::size_t>(table.num_columns()) <= n_out) { return 0; }
    rows = table.num_rows();
    for (std::size_t c = 1; c <= n_out; ++c) {
      bytes += column_view_bytes(table.column(static_cast<cudf::size_type>(c)));
    }
  } else if (auto const* host = dynamic_cast<cucascade::host_data_representation const*>(data);
             host != nullptr && host->get_host_table()) {
    from_meta(host->get_host_table()->columns);
  } else if (auto const* disk = dynamic_cast<cucascade::disk_data_representation const*>(data);
             disk != nullptr) {
    from_meta(disk->get_disk_table().columns);
  }
  if (rows <= 0) { return 0; }
  return static_cast<std::size_t>(static_cast<double>(bytes) / static_cast<double>(rows) *
                                  static_cast<double>(total_rows)) +
         n_out * 256;
}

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
    return staged_vector_chunk{_views.at(i), nullptr, nullptr};
  }

 private:
  std::vector<cudf::column_view> _views;
};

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
    std::size_t chunk, float* out, rmm::cuda_stream_view, rmm::device_async_resource_ref)>;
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
                             rmm::cuda_stream_view stream,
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
      base, values.data(), values.size() * sizeof(float), cudaMemcpyHostToDevice, stream.value()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(base + values_bytes(i),
                                  offsets.data(),
                                  offsets.size() * sizeof(std::int32_t),
                                  cudaMemcpyHostToDevice,
                                  stream.value()));
    stream.synchronize();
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

    // A chunk staged for the corpus fold gets a reservation of its own: it is copied on the
    // staging stream, which no task reservation covers. A null one is retried once a downgrade
    // has freed memory, unless the chunk could never fit.
    std::shared_ptr<cucascade::memory::reservation> reservation;
    if (own_reservation && !vss::make_staging_room(nullptr, space, stream, bytes, reservation)) {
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
      if (reservation) {
        mut.convert_to<cucascade::gpu_table_representation>(
          sirius::converter_registry::get(), *reservation, stream);
      } else {
        mut.convert_to<cucascade::gpu_table_representation>(
          sirius::converter_registry::get(), &space, stream);
      }
      mut.rebind_stream(stream);  // the converter binds the copy to its own stream
    }
    auto const table = sirius::get_cudf_table_view(*batch);
    return staged_vector_chunk{table.column(0), std::move(batch), std::move(reservation)};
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
                         rmm::cuda_stream_view stream)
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
/// copied, @p half (values IEEE halves) widened. Issued on @p stream, complete on return.
void widen_half_chunk(std::int32_t const* offsets,
                      std::uint16_t const* half,
                      std::size_t rows,
                      std::size_t values,
                      rmm::device_buffer& out,
                      rmm::cuda_stream_view stream)
{
  auto const layout = widened_layout(rows, values);
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    out.data(), offsets, (rows + 1) * sizeof(std::int32_t), cudaMemcpyDeviceToDevice, stream.get()));
  vss::widen_float16(half,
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
  cudf::column_view const values_view{cudf::data_type{cudf::type_id::FLOAT32},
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
                                       rmm::cuda_stream_view stream) override
  {
    deferred_vector_chunk out;
    out.chunk = resident(i, space, stream, /*own_reservation=*/true, &out.fill);
    return out;
  }
  void count_reads() override { _count_reads = true; }

  double read_rows(std::size_t column,
                   std::vector<chunk_row> const& rows,
                   float* out,
                   rmm::cuda_stream_view stream,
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
      auto last = first;
      std::int64_t largest = 0;
      for (; last < rows.size() && rows[last].chunk == rows[first].chunk; ++last) {
        largest = std::max(largest, rows[last].row);
      }
      auto const chunk = rows[first].chunk;
      auto const n     = last - first;
      auto* const to   = reinterpret_cast<std::byte*>(out) + first * row_size;
      auto batch       = fetch(_batch_ids.at(chunk));
      auto ro          = batch->to_read_only();
      auto const list_of_floats = [&](cucascade::memory::column_metadata const& meta) {
        return static_cast<cudf::type_id>(meta.type_id) == cudf::type_id::LIST &&
               meta.children.size() == 2 && meta.children[1].has_data &&
               static_cast<cudf::type_id>(meta.children[1].type_id) == cudf::type_id::FLOAT32 &&
               // Every row's values where its position says, as a whole unsliced batch has them.
               meta.children[1].data_size == static_cast<std::size_t>(meta.num_rows) * row_size &&
               largest < meta.num_rows;
      };
      if (ro.get_current_tier() == cucascade::memory::Tier::GPU) {
        auto const view = sirius::get_cudf_table_view(ro).column(static_cast<cudf::size_type>(column));
        if (view.type().id() != cudf::type_id::LIST || view.offset() != 0 || largest >= view.size()) {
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
        CUDF_CUDA_TRY(cudaMemcpyAsync(
          to, gathered.data(), n * row_size, cudaMemcpyDeviceToHost, stream.get()));
        stream.sync();
      } else if (ro.get_current_tier() == cucascade::memory::Tier::DISK) {
        auto const& table = ro.get_data()->cast<cucascade::disk_data_representation>().get_disk_table();
        auto const& meta  = table.columns.at(column);
        if (!list_of_floats(meta)) { refuse(chunk); }
        // Direct where the filesystem allows, as the chunk reads are: the rows' pages are read
        // once and would only crowd the page cache.
        bool direct = vss::detail::spill_direct_enabled();
        int fd      = direct ? ::open(table.file_path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC) : -1;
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
          reads.push_back(
            {fd, direct, &table.file_path, meta.children[1].data_offset, first + i, first + j,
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
          auto at = meta.children[1].data_offset +
                    static_cast<std::size_t>(rows[first + i].row) * row_size;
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
                std::memcpy(
                  read.to + (j - read.first) * row_size, block + (offset_of(read, j) - base), row_size);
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
    auto const from  = std::chrono::steady_clock::now();
    std::size_t where = 0;
    {
      auto batch      = fetch(_batch_ids.at(i));
      auto const tier = batch->to_read_only().get_current_tier();
      where = tier == cucascade::memory::Tier::GPU ? 0 : tier == cucascade::memory::Tier::DISK ? 1 : 2;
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
                                       rmm::cuda_stream_view stream,
                                       bool own_reservation,
                                       std::function<void()>* defer)
  {
    auto batch = fetch(_batch_ids.at(i));
    auto ro    = batch->to_read_only();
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
      // SIRIUS_VSS_ENGINE_RESTORE=1: the whole batch comes back through the engine's own disk to
      // device converter, to measure it against the column read below.
      static bool const engine_restore = [] {
        auto const* v = std::getenv("SIRIUS_VSS_ENGINE_RESTORE");
        return v != nullptr && std::string_view{v} == "1";
      }();
      if (engine_restore) {
        note_read(ro.get_data()->get_size_in_bytes());
        auto staged = ro.clone_to<cucascade::gpu_table_representation>(
          sirius::converter_registry::get(), sirius::get_next_batch_id(), &space, stream);
        staged->to_mutable().rebind_stream(stream);
        auto const table = sirius::get_cudf_table_view(*staged);
        return widened(
          staged_vector_chunk{table.column(static_cast<cudf::size_type>(_column_index)),
                              std::move(staged),
                              nullptr,
                              std::move(ro)},
          space,
          stream,
          own_reservation);
      }
      if (auto const layout = spilled_layout(ro, _column_index)) {
        bool const half = static_cast<cudf::type_id>(layout->values->type_id) ==
                            cudf::type_id::INT16 &&
                          layout->offsets != nullptr;
        auto const rows   = half ? static_cast<std::size_t>(layout->offsets->num_rows) - 1 : 0;
        auto const values = half ? static_cast<std::size_t>(layout->values->num_rows) : 0;
        auto const wide   = half ? widened_layout(rows, values).bytes : 0;
        std::shared_ptr<cucascade::memory::reservation> reservation;
        if (own_reservation &&
            !vss::make_staging_room(_ctx, space, stream, layout->bytes + wide, reservation)) {
          vss::throw_staging_shortfall(
            space,
            layout->bytes + wide,
            "[sirius_physical_vector_join_stream] batch " + std::to_string(i));
        }
        // Counted once it is staged: one without room here is staged again on the task's budget.
        note_read(layout->bytes);
        auto buffer = std::make_unique<rmm::device_buffer>(
          layout->bytes,
          stream,
          reservation ? reservation->get_memory_resource() : space.get_default_allocator());
        if (half) {
          // Half the bytes off the drive, widened on the device: the chunk is then the FP32 list
          // every reader expects, and the rows as stored stay beside it for the filter.
          auto fp32 = std::make_unique<rmm::device_buffer>(
            wide,
            stream,
            reservation ? reservation->get_memory_resource() : space.get_default_allocator());
          staged_vector_chunk out{
            widened_chunk_view(*fp32, rows, values), nullptr, std::move(reservation)};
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
        staged_vector_chunk out{
          spilled_column_view(ro, _column_index, *layout, *buffer), nullptr, std::move(reservation)};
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

    std::shared_ptr<cucascade::memory::reservation> reservation;
    if (own_reservation && !vss::make_staging_room(_ctx, space, stream, bytes, reservation)) {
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
      if (reservation) {
        mut.convert_to<cucascade::gpu_table_representation>(
          sirius::converter_registry::get(), *reservation, stream);
      } else {
        mut.convert_to<cucascade::gpu_table_representation>(
          sirius::converter_registry::get(), &space, stream);
      }
      mut.rebind_stream(stream);  // the converter binds the copy to its own stream
    }
    auto const table = sirius::get_cudf_table_view(*staged);
    return widened(
      staged_vector_chunk{table.column(0), std::move(staged), std::move(reservation), std::move(ro)},
      space,
      stream,
      own_reservation);
  }

 private:
  /// @p chunk itself unless its rows are half-stored: then their FP32 copy, made on the device,
  /// with the staged halves released.
  staged_vector_chunk widened(staged_vector_chunk chunk,
                              cucascade::memory::memory_space& space,
                              rmm::cuda_stream_view stream,
                              bool own_reservation) const
  {
    if (!stored_half(chunk.view)) { return chunk; }
    cudf::lists_column_view const lists{chunk.view};
    auto const rows   = static_cast<std::size_t>(chunk.view.size());
    auto const values = static_cast<std::size_t>(lists.child().size());
    if (chunk.view.offset() != 0 || lists.offsets().size() != chunk.view.size() + 1) {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] a half-stored corpus batch is sliced");
    }
    auto const wide = widened_layout(rows, values).bytes;
    std::shared_ptr<cucascade::memory::reservation> reservation;
    if (own_reservation && !vss::make_staging_room(_ctx, space, stream, wide, reservation)) {
      vss::throw_staging_shortfall(
        space, wide, "[sirius_physical_vector_join_stream] half-stored batch");
    }
    auto fp32 = std::make_unique<rmm::device_buffer>(
      wide, stream, reservation ? reservation->get_memory_resource() : space.get_default_allocator());
    widen_half_chunk(lists.offsets().data<std::int32_t>(),
                     reinterpret_cast<std::uint16_t const*>(lists.child().data<std::int16_t>()),
                     rows,
                     values,
                     *fp32,
                     stream);
    staged_vector_chunk out{widened_chunk_view(*fp32, rows, values), nullptr, std::move(reservation)};
    out.buffer = std::move(fp32);
    // The halves it was made from go now, the staged copy's own reservation with them.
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
    return staged_vector_chunk{view, nullptr, nullptr, std::move(ro)};
  }

  /// Brings a disk-resident build batch back to the device through the engine (in place) and
  /// returns a fresh read lock on it; @p ro is the lock the caller held and is released first.
  cucascade::read_only_data_batch device_resident(
    const std::shared_ptr<cucascade::data_batch>& batch,
    cucascade::read_only_data_batch ro,
    const cucascade::memory::memory_space& space,
    rmm::cuda_stream_view stream) const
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
  std::vector<std::uint64_t> _batch_ids;
  std::vector<std::size_t> _rows;
  std::vector<std::size_t> _bytes;
  telemetry::batch_telemetry_info _telemetry_info;
  std::size_t _column_index{0};
  std::int64_t _dim{0};
  bool _count_reads{false};
};

/// Device bytes one read of a deferred probe split holds at its peak: the bytes read and the
/// columns decoded from them, each what the scan estimates for the decoded columns; the copy of
/// the columns after the vector that the join keeps; and 1 MiB for what the decode allocates
/// beyond its columns.
std::size_t split_read_bytes(op::scan::deferred_splits::split const& split, std::int64_t dim)
{
  auto const vectors = split.rows * static_cast<std::size_t>(dim) * sizeof(float);
  auto const others  = split.working_set_bytes > vectors ? split.working_set_bytes - vectors : 0;
  return 2 * split.working_set_bytes + others + (std::size_t{1} << 20);
}

/// The row groups of a probe's deferred splits are disjoint row ranges of the table's persisted
/// row groups, all of them when the scan parked none (@p parked_chunks): a row group recorded
/// twice, or one its scan also parked, would join its rows twice. A split's row groups need not
/// be one run of the table (the scan coalesces them in the order its metadata walks finish).
/// Returns how many splits are not one ascending run. Nothing to check when nothing was deferred.
std::size_t check_deferred_splits(std::vector<op::scan::deferred_splits::split> const& splits,
                                  op::scan::sirius_gpu_scan_operator& scan,
                                  std::size_t parked_chunks)
{
  if (splits.empty()) { return 0; }
  auto const* native =
    dynamic_cast<op::scan::duckdb_native_gpu_ingestible const*>(&scan.get_ingestible());
  if (native == nullptr) {
    throw std::logic_error("[sirius_physical_vector_join_stream] deferred probe splits of a scan "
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
                           rmm::cuda_stream_view stream)
  {
    // SIRIUS_VSS_TEST_PROBE_READ_OOM=1 (tests only): every split read runs out of device memory.
    if (auto const* oom = std::getenv("SIRIUS_VSS_TEST_PROBE_READ_OOM");
        oom != nullptr && std::string_view{oom} == "1") {
      throw rmm::out_of_memory("injected out of memory reading a probe split");
    }
    auto const start = std::chrono::steady_clock::now();
    auto const& split = _splits[i];
    auto batch        = _scan.read_deferred(split, space, ::cuda::stream_ref{stream.value()});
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
      stream.synchronize();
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

/// A pushed-down predicate's constant, as the cuDF scalar its column compares against.
std::unique_ptr<cudf::scalar> predicate_scalar(duckdb::Value const& v,
                                               cudf::data_type type,
                                               ::cuda::stream_ref stream)
{
  switch (type.id()) {
    case cudf::type_id::BOOL8:
      return std::make_unique<cudf::numeric_scalar<bool>>(v.GetValue<bool>(), true, stream);
    case cudf::type_id::INT8:
      return std::make_unique<cudf::numeric_scalar<std::int8_t>>(
        v.GetValue<std::int8_t>(), true, stream);
    case cudf::type_id::INT16:
      return std::make_unique<cudf::numeric_scalar<std::int16_t>>(
        v.GetValue<std::int16_t>(), true, stream);
    case cudf::type_id::INT32:
      return std::make_unique<cudf::numeric_scalar<std::int32_t>>(
        v.GetValue<std::int32_t>(), true, stream);
    case cudf::type_id::INT64:
      return std::make_unique<cudf::numeric_scalar<std::int64_t>>(
        v.GetValue<std::int64_t>(), true, stream);
    case cudf::type_id::UINT8:
      return std::make_unique<cudf::numeric_scalar<std::uint8_t>>(
        v.GetValue<std::uint8_t>(), true, stream);
    case cudf::type_id::UINT16:
      return std::make_unique<cudf::numeric_scalar<std::uint16_t>>(
        v.GetValue<std::uint16_t>(), true, stream);
    case cudf::type_id::UINT32:
      return std::make_unique<cudf::numeric_scalar<std::uint32_t>>(
        v.GetValue<std::uint32_t>(), true, stream);
    case cudf::type_id::UINT64:
      return std::make_unique<cudf::numeric_scalar<std::uint64_t>>(
        v.GetValue<std::uint64_t>(), true, stream);
    case cudf::type_id::FLOAT32:
      return std::make_unique<cudf::numeric_scalar<float>>(v.GetValue<float>(), true, stream);
    case cudf::type_id::FLOAT64:
      return std::make_unique<cudf::numeric_scalar<double>>(v.GetValue<double>(), true, stream);
    case cudf::type_id::STRING:
      return std::make_unique<cudf::string_scalar>(v.ToString(), true, stream);
    default:
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] a pushed-down corpus predicate compares a column "
        "of an unsupported device type");
  }
}

cudf::binary_operator predicate_operator(vss::corpus_predicate::op op)
{
  using cmp = vss::corpus_predicate::op;
  switch (op) {
    case cmp::eq: return cudf::binary_operator::EQUAL;
    case cmp::ne: return cudf::binary_operator::NOT_EQUAL;
    case cmp::lt: return cudf::binary_operator::LESS;
    case cmp::le: return cudf::binary_operator::LESS_EQUAL;
    case cmp::gt: return cudf::binary_operator::GREATER;
    case cmp::ge: return cudf::binary_operator::GREATER_EQUAL;
  }
  return cudf::binary_operator::EQUAL;
}

/// The rows of corpus chunk @p j that every pushed-down predicate keeps, compacted into one
/// row-major matrix, with each kept row's corpus row id alongside. A null compares false, as it
/// does in the WHERE clause the predicate came from.
struct filtered_chunk {
  rmm::device_uvector<float> vectors;
  std::unique_ptr<cudf::column> row_ids;  ///< INT64 corpus row of each kept row
  std::int64_t rows{0};
};

filtered_chunk filter_corpus_chunk(const scan_manager::pinned_entry& pin,
                                   std::vector<vss::corpus_predicate> const& preds,
                                   std::size_t j,
                                   vss::dataset_matrix_view vectors,
                                   std::int64_t row_base,
                                   cucascade::memory::memory_space& space,
                                   ::cuda::stream_ref stream,
                                   rmm::device_async_resource_ref mr,
                                   telemetry::batch_telemetry_info const& telemetry_info)
{
  std::vector<vss::staged_pinned_chunk> columns;
  std::unique_ptr<cudf::column> mask;
  for (auto const& p : preds) {
    columns.push_back(
      vss::stage_pinned_column_chunk(pin, p.column, j, space, stream, telemetry_info));
    auto const& col   = columns.back().view;
    auto const scalar = predicate_scalar(p.value, col.type(), stream);
    auto keep         = cudf::binary_operation(
      col, *scalar, predicate_operator(p.cmp), cudf::data_type{cudf::type_id::BOOL8}, stream, mr);
    mask = mask ? cudf::binary_operation(mask->view(),
                                         keep->view(),
                                         cudf::binary_operator::LOGICAL_AND,
                                         cudf::data_type{cudf::type_id::BOOL8},
                                         stream,
                                         mr)
                : std::move(keep);
  }
  // Compacting a LIST column through cuDF rebuilds its offsets and gathers its child element
  // by element, which cost more than the searched rows it saved. The mask is applied to row
  // indices instead, and the kept rows are copied whole.
  auto const n = static_cast<cudf::size_type>(vectors.extent(0));
  cudf::numeric_scalar<std::int64_t> const zero(0, true, stream);
  cudf::numeric_scalar<std::int64_t> const base(row_base, true, stream);
  cudf::numeric_scalar<std::int64_t> const step(1, true, stream);
  auto const local  = cudf::sequence(n, zero, step, stream, mr);
  auto const global = cudf::sequence(n, base, step, stream, mr);
  auto kept         = cudf::apply_boolean_mask(
    cudf::table_view{{local->view(), global->view()}}, mask->view(), stream, mr);
  auto const rows = static_cast<std::int64_t>(kept->num_rows());
  auto const dim  = vectors.extent(1);
  filtered_chunk out{
    rmm::device_uvector<float>(static_cast<std::size_t>(rows * dim), stream, mr), nullptr, rows};
  vss::gather_rows(vectors.data_handle(),
                   dim,
                   kept->get_column(0).view().data<std::int64_t>(),
                   rows,
                   out.vectors.data(),
                   stream);
  out.row_ids = std::move(kept->release()[1]);
  // The staged predicate columns are released on return; the mask read them.
  stream.sync();
  return out;
}

/// One chunk of an `earlier_by` column as INT64 into @p out. Integer columns without nulls only: a
/// null key compares false against every other, which the best-match fold has no encoding for.
void copy_earlier_keys(cudf::column_view const& keys,
                       std::int64_t* out,
                       std::string const& name,
                       ::cuda::stream_ref stream,
                       rmm::device_async_resource_ref mr)
{
  if (!cudf::is_integral_not_bool(keys.type())) {
    throw std::runtime_error("[sirius_physical_vector_join_stream] earlier_by column '" + name +
                             "' must be an integer column");
  }
  if (keys.has_nulls()) {
    throw std::runtime_error("[sirius_physical_vector_join_stream] earlier_by column '" + name +
                             "' holds NULLs, which a best-match join cannot order");
  }
  if (keys.size() == 0) { return; }
  std::unique_ptr<cudf::column> widened;
  auto view = keys;
  if (keys.type().id() != cudf::type_id::INT64) {
    widened = cudf::cast(keys, cudf::data_type{cudf::type_id::INT64}, stream, mr);
    view    = widened->view();
  }
  CUDF_CUDA_TRY(cudaMemcpyAsync(out,
                                view.data<std::int64_t>(),
                                static_cast<std::size_t>(view.size()) * sizeof(std::int64_t),
                                cudaMemcpyDeviceToDevice,
                                stream.get()));
  // The caller drops the staged chunk, and this drops the widened copy, once it returns.
  stream.sync();
}

constexpr std::int64_t kHostBlockPairs = std::int64_t{1} << 22;
constexpr std::size_t kHostBlockBytes =
  static_cast<std::size_t>(kHostBlockPairs) *
  (sizeof(std::int32_t) + sizeof(std::int64_t) + sizeof(float));

/// One block of pairs on the host: rows, ids and codes side by side, each with room for
/// kHostBlockPairs. Pinned, because a copy to pageable memory runs at a fraction of the link's
/// rate (2.3 GB/s against about 25 GB/s, RTX A5000).
struct host_pair_block {
  std::byte* mem = nullptr;
  std::int64_t n = 0;
  [[nodiscard]] std::int32_t* rows() const { return reinterpret_cast<std::int32_t*>(mem); }
  [[nodiscard]] std::int64_t* ids() const
  {
    return reinterpret_cast<std::int64_t*>(mem + static_cast<std::size_t>(kHostBlockPairs) * 4);
  }
  [[nodiscard]] float* codes() const
  {
    return reinterpret_cast<float*>(mem + static_cast<std::size_t>(kHostBlockPairs) * 12);
  }
};

/// A task's pairs on the host, in arrival order. Its blocks go back to the operator however the
/// task ends.
class host_pair_queue {
 public:
  explicit host_pair_queue(host_pair_block_pool& pool) : _pool(pool) {}
  ~host_pair_queue()
  {
    while (!_held.empty()) {
      drop_front();
    }
    give_back_spare();
  }
  host_pair_queue(host_pair_queue const&)            = delete;
  host_pair_queue& operator=(host_pair_queue const&) = delete;

  [[nodiscard]] bool empty() const { return _held.empty(); }
  [[nodiscard]] host_pair_block const& front() const { return _held.front(); }
  /// Blocks with room for @p pairs more, all of it or none: false when the budget would not cover
  /// them. Taken before any copy is queued, so a failed pin leaves no copy in flight to a block.
  [[nodiscard]] bool reserve(std::int64_t pairs, std::size_t budget_bytes)
  {
    auto room = (_held.empty() ? std::int64_t{0} : kHostBlockPairs - _held.back().n) +
                static_cast<std::int64_t>(_spare.size()) * kHostBlockPairs;
    while (room < pairs) {
      auto* block = static_cast<std::byte*>(_pool.take(budget_bytes));
      if (block == nullptr) {
        give_back_spare();
        return false;
      }
      _spare.push_back(block);
      room += kHostBlockPairs;
    }
    return true;
  }
  /// The block the next pair goes in, from those reserved.
  [[nodiscard]] host_pair_block& tail()
  {
    if (_held.empty() || _held.back().n == kHostBlockPairs) {
      _held.push_back(host_pair_block{_spare.back(), 0});
      _spare.pop_back();
    }
    return _held.back();
  }
  void drop_front()
  {
    _pool.give_back(_held.front().mem);
    _held.pop_front();
  }

 private:
  void give_back_spare()
  {
    for (auto* block : _spare) {
      _pool.give_back(block);
    }
    _spare.clear();
  }

  host_pair_block_pool& _pool;
  std::deque<host_pair_block> _held;
  std::vector<std::byte*> _spare;
};

/// Whether the GEMM-ranked kernels replace cuVS where they can; SIRIUS_VSS_GEMM_TOPK=0 is the
/// A/B switch back to cuVS for both the top-k and the threshold searches.
bool gemm_search_enabled()
{
  static bool const enabled = [] {
    auto const* v = std::getenv("SIRIUS_VSS_GEMM_TOPK");
    return v == nullptr || std::string_view{v} != "0";
  }();
  return enabled;
}

/// Whether a clustered top-k join over a scanned corpus (no cluster lists) codes each staged chunk
/// to FLOAT16 and runs the bounded search over it. SIRIUS_VSS_SCAN_BOUNDED=0 keeps the FP32 ranked
/// search for every slice.
bool scan_bounded_enabled()
{
  auto const* v = std::getenv("SIRIUS_VSS_SCAN_BOUNDED");
  return v == nullptr || std::string_view{v} != "0";
}

/// Probe rows below which the exhaustive fold keeps cuVS (the per-slice searches of the clustered
/// path always use the GEMM form: cuVS there also syncs the device per call). The GEMM search
/// rewrites the corpus chunk into its prepared layout on every call, which a GEMM over hundreds of
/// queries amortizes and a handful does not: on Vec-H (1024-d, 2.4M rows) one-query searches ran
/// 10-30 ms slower through it, and on SIFT1M it wins from ~1k probes.
constexpr std::int64_t kGemmMinProbeRows = 512;

/// Whether an exact search still takes the GEMM screen. Chunks differ, so one it could not decide
/// says little (a dense cluster's slice beside sparse ones), but rows far from the origin defeat it
/// everywhere, and a few in a row stop it costing a GEMM a chunk.
class screen_gate {
 public:
  [[nodiscard]] bool open() const { return _misses_in_a_row < 4; }
  void note(bool worthwhile) { _misses_in_a_row = worthwhile ? 0 : _misses_in_a_row + 1; }

 private:
  int _misses_in_a_row{0};
};

vss::threshold_join_result threshold_search(raft::device_resources const& res,
                                            vss::dataset_matrix_view dataset,
                                            vss::dataset_matrix_view queries,
                                            float eps,
                                            cuvs::distance::DistanceType metric,
                                            rmm::device_async_resource_ref mr,
                                            std::int64_t min_gemm_rows = 0,
                                            bool count_only            = false,
                                            screen_gate* gate          = nullptr)
{
  // An L2 radius, or a squared one (cosine over unit rows), is decided by the copy path whichever
  // search finds its pairs, as the half tier decides it.
  auto const plain = [&] {
    return metric == cuvs::distance::DistanceType::L2SqrtUnexpanded ||
               metric == cuvs::distance::DistanceType::L2Unexpanded
             ? vss::copy_path_threshold(res, dataset, queries, eps, metric, mr, count_only)
             : vss::brute_force_threshold(res, dataset, queries, eps, metric, mr);
  };
  if (!gemm_search_enabled()) { return plain(); }
  if (vss::gemm_search_supports(metric)) {
    return queries.extent(0) >= min_gemm_rows
             ? vss::gemm_threshold(res, dataset, queries, eps, metric, mr, count_only)
             : vss::brute_force_threshold(res, dataset, queries, eps, metric, mr);
  }
  if (gate != nullptr && !gate->open()) { return plain(); }
  bool worthwhile = true;
  auto edges =
    vss::exact_threshold(res, dataset, queries, eps, metric, mr, count_only, &worthwhile);
  if (gate != nullptr) { gate->note(worthwhile); }
  return edges;
}

/// Ask the downgrade executor to spill until @p bytes of the device are free. A streamed corpus
/// fills the pool with build-side batches this fold has already read; if the next chunk's
/// scratch then does not fit, the allocation fails, and the task is restarted from its first
/// chunk -- repeatedly, since the next attempt meets the same full pool. Spilling first costs a
/// copy of batches no one will read again.
void ensure_device_headroom(duckdb::SiriusContext* ctx,
                            cucascade::memory::memory_space& space,
                            std::size_t bytes)
{
  if (ctx == nullptr || space.get_available_memory() >= bytes) { return; }
  ctx->get_downgrade_executor(space.get_id())
    .request_downgrade([&space, bytes]() { return space.get_available_memory() >= bytes; })
    .get();
}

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
                                   rmm::cuda_stream_view stream,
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
/// already counts its staged chunks in. Failing instead retried the task with a doubled
/// reservation, which left even less room for staging, until the retry asked for the whole device
/// and waited for it forever (Deep10M self-join on a 2.5 GB device, two tasks admitted at once).
staged_vector_chunk stage_for_fold(vector_chunk_source& source,
                                   std::size_t j,
                                   cucascade::memory::memory_space& space,
                                   ::cuda::stream_ref stage_on,
                                   ::cuda::stream_ref stream)
{
  try {
    return source.stage(j, space, stage_on);
  } catch (rmm::out_of_memory const&) {
    return source.stage_for_task(j, space, stream);
  }
}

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

  /// Queues @p read and returns the ticket wait() takes for it.
  std::uint64_t start(std::function<void()> read)
  {
    std::uint64_t ticket = 0;
    {
      std::lock_guard<std::mutex> const lock(_mutex);
      ticket = ++_started;
      _reads.push_back(std::move(read));
    }
    if (!_thread.joinable()) {
      _thread = std::thread([this] { run(); });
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

/// A block task's vector_join_account as it runs: the stage the task thread is in, and the
/// filter kernels' events until their stream has been synchronized past them.
class block_account {
 public:
  explicit block_account(rmm::cuda_stream_view stream) : _stream(stream)
  {
    auto const& read = vss::spilled_read_timers();
    _file_ns0        = read.file_ns.load();
    _copy_ns0        = read.copy_ns.load();
    _bytes0          = read.bytes.load();
    _start = _mark = std::chrono::steady_clock::now();
  }
  ~block_account()
  {
    for (auto const& t : _pending) {
      cudaEventDestroy(t.from);
      cudaEventDestroy(t.to);
    }
    for (auto const e : _free) {
      cudaEventDestroy(e);
    }
  }
  block_account(block_account const&)            = delete;
  block_account& operator=(block_account const&) = delete;

  /// Ends the current stage's time and starts @p s's; returns the stage left.
  int enter(int s)
  {
    auto const now = std::chrono::steady_clock::now();
    acc.seconds[static_cast<std::size_t>(_current)] +=
      std::chrono::duration<double>(now - _mark).count();
    _mark = now;
    return std::exchange(_current, s);
  }

  /// Device time of the kernels @p launch issues on the task stream, into @p device_seconds.
  template <typename Launch>
  void timed(double& device_seconds, std::uint64_t& launches, Launch&& launch)
  {
    auto const from = event();
    cudaEventRecord(from, _stream.value());
    launch();
    auto const to = event();
    cudaEventRecord(to, _stream.value());
    _pending.push_back({from, to, &device_seconds});
    ++launches;
  }

  /// Call only once the task stream has been synchronized: every pending event is then complete.
  void harvest()
  {
    for (auto const& t : _pending) {
      float ms = 0;
      if (cudaEventElapsedTime(&ms, t.from, t.to) == cudaSuccess) { *t.into += ms * 1e-3; }
      _free.push_back(t.from);
      _free.push_back(t.to);
    }
    _pending.clear();
  }

  /// Closes the account after the task stream's last synchronize.
  vector_join_account const& close()
  {
    enter(vector_join_account::other);
    harvest();
    acc.wall         = std::chrono::duration<double>(_mark - _start).count();
    auto const& read = vss::spilled_read_timers();
    acc.file_s       = static_cast<double>(read.file_ns.load() - _file_ns0) * 1e-9;
    acc.copy_wait_s  = static_cast<double>(read.copy_ns.load() - _copy_ns0) * 1e-9;
    acc.file_bytes   = read.bytes.load() - _bytes0;
    return acc;
  }

  [[nodiscard]] rmm::cuda_stream_view stream() const { return _stream; }
  [[nodiscard]] std::chrono::steady_clock::time_point start() const { return _start; }

  vector_join_account acc;

 private:
  struct timed_launch {
    cudaEvent_t from;
    cudaEvent_t to;
    double* into;
  };
  cudaEvent_t event()
  {
    if (!_free.empty()) {
      auto const e = _free.back();
      _free.pop_back();
      return e;
    }
    cudaEvent_t e = nullptr;
    CUDF_CUDA_TRY(cudaEventCreate(&e));
    return e;
  }

  rmm::cuda_stream_view _stream;
  int _current{vector_join_account::other};
  std::chrono::steady_clock::time_point _start;
  std::chrono::steady_clock::time_point _mark;
  std::vector<timed_launch> _pending;
  std::vector<cudaEvent_t> _free;
  std::uint64_t _file_ns0{0};
  std::uint64_t _copy_ns0{0};
  std::uint64_t _bytes0{0};
};

/// The range a stage shows as in Quent's timeline (and nsys): "vj <stage>" in the Sirius domain.
char const* stage_range_name(int s)
{
  static auto const names = [] {
    std::array<std::string, vector_join_account::n_stages> out;
    for (int i = 0; i < vector_join_account::n_stages; ++i) {
      out[static_cast<std::size_t>(i)] = std::string{"vj "} + vector_join_account::name(i);
    }
    return out;
  }();
  return s >= 0 && s < vector_join_account::n_stages ? names[static_cast<std::size_t>(s)].c_str()
                                                      : "vj ?";
}

/// The task thread in stage @p s for this scope's life, as an NVTX range and, with an account,
/// in its times. With @p sync_at_end and an account the task stream is synchronized before the
/// stage ends, so the device work the stage issued counts in it; not when the scope ends in an
/// exception.
class account_scope {
 public:
  account_scope(block_account* account, int s, bool sync_at_end = false)
    : _account(account), _sync(sync_at_end), _exceptions(std::uncaught_exceptions())
  {
    _range.emplace(stage_range_name(s));
    if (_account != nullptr) { _previous = _account->enter(s); }
  }
  ~account_scope()
  {
    if (_account == nullptr) { return; }
    if (_sync && std::uncaught_exceptions() == _exceptions &&
        cudaStreamSynchronize(_account->stream().value()) == cudaSuccess) {
      _account->harvest();
    }
    _range.reset();
    _account->enter(_previous);
  }
  account_scope(account_scope const&)            = delete;
  account_scope& operator=(account_scope const&) = delete;

 private:
  block_account* _account;
  bool _sync;
  int _exceptions;
  int _previous{vector_join_account::other};
  std::optional<nvtx_scoped_range> _range;
};

/// SIRIUS_VSS_TEST_NO_RESCORE=1 (measurement only): the bounded FP16 search keeps its filter's
/// distances (FP16 products, FP32 sums, clamped at 0) instead of re-scoring its candidates, so the
/// top-k and the reported distances are the filter's. The answer is no longer exact.
bool no_rescore()
{
  static bool const on = [] {
    auto const* v = std::getenv("SIRIUS_VSS_TEST_NO_RESCORE");
    return v != nullptr && std::string_view{v} == "1";
  }();
  return on;
}

void raise_to(std::atomic<std::size_t>& most, std::size_t value)
{
  auto seen = most.load();
  while (seen < value && !most.compare_exchange_weak(seen, value)) {}
}

/// Host memory the page cache could hold now: /proc/meminfo's MemAvailable, which counts
/// reclaimable cache as free, and within a cgroup v2 limit, the limit less what the cgroup holds
/// other than its file cache (memory.current counts the cache, memory.stat's active_file and
/// inactive_file are it; tmpfs pages are not among them). The largest value when neither can be
/// read; SIRIUS_VSS_TEST_HOST_FREE_BYTES in its place for tests.
std::size_t host_memory_available()
{
  if (auto const* v = std::getenv("SIRIUS_VSS_TEST_HOST_FREE_BYTES"); v != nullptr) {
    // A count of bytes, in any form strtod takes (1e9 as well as 1000000000).
    char* end      = nullptr;
    double const b = std::strtod(v, &end);
    if (end == v || *end != '\0' || !(b >= 0.0) || !(b < 1.8e19)) {
      throw std::invalid_argument(std::string("SIRIUS_VSS_TEST_HOST_FREE_BYTES='") + v +
                                  "' is not a count of bytes");
    }
    return static_cast<std::size_t>(b);
  }
  std::size_t avail = std::numeric_limits<std::size_t>::max();
  auto const field  = [](char const* path, char const* format) -> std::optional<std::size_t> {
    std::FILE* f = std::fopen(path, "r");
    if (f == nullptr) { return std::nullopt; }
    std::optional<std::size_t> value;
    char line[256];
    while (std::fgets(line, sizeof(line), f) != nullptr) {
      unsigned long long v = 0;
      if (std::sscanf(line, format, &v) == 1) {
        value = static_cast<std::size_t>(v);
        break;
      }
    }
    std::fclose(f);
    return value;
  };
  if (auto const kb = field("/proc/meminfo", "MemAvailable: %llu kB")) { avail = *kb * 1024; }
  // memory.max reads "max" where there is no limit, which the format does not take.
  auto const limit   = field("/sys/fs/cgroup/memory.max", "%llu");
  auto const current = field("/sys/fs/cgroup/memory.current", "%llu");
  if (limit && current) {
    auto const cache = field("/sys/fs/cgroup/memory.stat", "active_file %llu").value_or(0) +
                       field("/sys/fs/cgroup/memory.stat", "inactive_file %llu").value_or(0);
    auto const held  = *current > cache ? *current - cache : 0;
    avail            = std::min(avail, *limit > held ? *limit - held : 0);
  }
  return avail;
}

/// For tests: SIRIUS_VSS_TEST_SETTLE_RESERVATION_SHORT=1 finds the settle's reservation never free
/// in full, so each block settles in its place on the room its walk had left.
bool settle_reservation_short()
{
  auto const* v = std::getenv("SIRIUS_VSS_TEST_SETTLE_RESERVATION_SHORT");
  return v != nullptr && std::string_view{v} == "1";
}

bool topk_settle_overlap_enabled()
{
  auto const* v = std::getenv("SIRIUS_VSS_TOPK_SETTLE_OVERLAP");
  return v == nullptr || std::string_view{v} != "0";
}

/// For tests: under @p var=n one call in about n throws as a shortage would, on a counter shared
/// by every such call in the process.
void inject_test_oom(char const* var, char const* where)
{
  auto const* v = std::getenv(var);
  if (v == nullptr) { return; }
  auto const one_in = std::strtoull(v, nullptr, 10);
  if (one_in == 0) { return; }
  static std::atomic<std::uint64_t> draws{0};
  auto x = (draws.fetch_add(1) + 1) * 0x9E3779B97F4A7C15ull;
  x      = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x      = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  x ^= x >> 31;
  if (x % one_in == 0) { throw rmm::out_of_memory(std::string("injected shortage ") + where); }
}

/// SIRIUS_VSS_SETTLE_OFF_WALK=0: a threshold pair task settles each full log of open pairs on its
/// own thread, inside the walk, instead of on a thread beside it.
bool settle_off_walk_enabled()
{
  auto const* v = std::getenv("SIRIUS_VSS_SETTLE_OFF_WALK");
  return v == nullptr || std::string_view{v} != "0";
}

/// SIRIUS_VSS_TEST_NO_SETTLE=1 (measurement only), with the general mode: no FP32 corpus row
/// is read to settle a pair; each row keeps the k pairs nearest by their distance to the
/// half-rounded rows, and reports those distances. The answer is no longer exact.
bool no_settle()
{
  static bool const on = [] {
    auto const* v = std::getenv("SIRIUS_VSS_TEST_NO_SETTLE");
    return v != nullptr && std::string_view{v} == "1";
  }();
  return on;
}

/// SIRIUS_VSS_COUNTS=1 (measurement only, no change to the answer): the bounded FP16 search
/// records each filter launch, its pairs and tiles, the candidates it passes and keeps, which of
/// a row's probed clusters reach its answer, and how much pair work a centroid-radius lower bound
/// would skip. Files go to SIRIUS_VSS_COUNTS_DIR (default "."); per-block totals go to stderr as
/// [vecjoin-counts] lines. SIRIUS_VSS_COUNTS_RADII names a file of float32 (max, p99) radius pairs,
/// one per cluster; without it each corpus row's distance to its centroid is written instead
/// (radius_rows.f32, radius_cluster.i32, in corpus row order), from which that file is made.
struct join_counts_sink {
  static join_counts_sink* get()
  {
    static join_counts_sink* const sink = []() -> join_counts_sink* {
      auto const* v = std::getenv("SIRIUS_VSS_COUNTS");
      if (v == nullptr || std::string_view{v} != "1") { return nullptr; }
      auto* made      = new join_counts_sink();
      auto const* dir = std::getenv("SIRIUS_VSS_COUNTS_DIR");
      made->dir       = dir != nullptr ? dir : ".";
      made->launches  = std::fopen((made->dir + "/launches.tsv").c_str(), "a");
      made->overlap   = std::fopen((made->dir + "/po_overlap.tsv").c_str(), "a");
      if (auto const* r = std::getenv("SIRIUS_VSS_COUNTS_RADII"); r != nullptr) {
        if (auto* f = std::fopen(r, "rb"); f != nullptr) {
          float pair[2];
          while (std::fread(pair, sizeof(float), 2, f) == 2) {
            made->radii.push_back(pair[0]);
            made->radii.push_back(pair[1]);
          }
          std::fclose(f);
        }
      }
      return made;
    }();
    return sink;
  }

  void write_radius_rows()
  {
    std::lock_guard<std::mutex> const lock(mutex);
    auto put = [&](char const* name, void const* data, std::size_t bytes) {
      if (auto* f = std::fopen((dir + "/" + name).c_str(), "wb"); f != nullptr) {
        std::fwrite(data, 1, bytes, f);
        std::fclose(f);
      }
    };
    put("radius_rows.f32", row_distance.data(), row_distance.size() * sizeof(float));
    put("radius_cluster.i32", row_cluster.data(), row_cluster.size() * sizeof(std::int32_t));
  }

  std::mutex mutex;
  std::string dir;
  std::FILE* launches{nullptr};
  std::FILE* overlap{nullptr};
  std::vector<float> radii;
  std::vector<float> row_distance;
  std::vector<std::int32_t> row_cluster;
  std::vector<char> chunk_seen;
  std::atomic<int> tasks{0};
};

/// Device counters of one block task's counts, freed with it.
struct count_slots {
  static constexpr int n = 24;
  unsigned long long* data{nullptr};
  count_slots() = default;
  count_slots(count_slots const&)            = delete;
  count_slots& operator=(count_slots const&) = delete;
  ~count_slots()
  {
    if (data != nullptr) { cudaFree(data); }
  }
};

}  // namespace

char const* vector_join_account::name(int s)
{
  static constexpr std::array<char const*, n_stages> names{
    "probe_load", "routing",     "setup",      "first_bound", "chunk_wait", "chunk_stage",
    "filter",     "rescore_trim", "merge",     "pairs_to_host", "rev_route", "rev_first",
    "rev_filter", "rev_merge",   "finish",     "results",     "other"};
  return s >= 0 && s < n_stages ? names[static_cast<std::size_t>(s)] : "?";
}

bool vector_join_account::enabled()
{
  static bool const on = [] {
    auto const* v = std::getenv("SIRIUS_VSS_JOIN_ACCOUNT");
    return v != nullptr && std::string_view{v} == "1";
  }();
  return on;
}

void vector_join_account::add(vector_join_account const& o)
{
  for (std::size_t i = 0; i < seconds.size(); ++i) {
    seconds[i] += o.seconds[i];
  }
  wall += o.wall;
  filter_gpu += o.filter_gpu;
  rev_filter_gpu += o.rev_filter_gpu;
  filter_launches += o.filter_launches;
  rev_filter_launches += o.rev_filter_launches;
  reader_busy += o.reader_busy;
  reader_idle += o.reader_idle;
  reader_reads += o.reader_reads;
  file_s += o.file_s;
  copy_wait_s += o.copy_wait_s;
  file_bytes += o.file_bytes;
  chunks += o.chunks;
  stage_fallbacks += o.stage_fallbacks;
}

std::string vector_join_account::fields() const
{
  std::string out;
  char buf[96];
  auto put = [&](char const* key, double v) {
    std::snprintf(buf, sizeof(buf), " %s=%.3f", key, v);
    out += buf;
  };
  auto count = [&](char const* key, std::uint64_t v) {
    std::snprintf(buf, sizeof(buf), " %s=%llu", key, static_cast<unsigned long long>(v));
    out += buf;
  };
  put("wall", wall);
  for (int s = 0; s < n_stages; ++s) {
    put(name(s), seconds[static_cast<std::size_t>(s)]);
  }
  put("filter_gpu", filter_gpu);
  count("filter_launches", filter_launches);
  put("rev_filter_gpu", rev_filter_gpu);
  count("rev_filter_launches", rev_filter_launches);
  count("chunks", chunks);
  count("stage_fallbacks", stage_fallbacks);
  put("reader_busy", reader_busy);
  put("reader_idle", reader_idle);
  count("reader_reads", reader_reads);
  put("file_s", file_s);
  put("copy_wait_s", copy_wait_s);
  put("read_gib", static_cast<double>(file_bytes) / 1073741824.0);
  return out;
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

std::unique_ptr<vector_chunk_source> make_gpu_pinned_chunk_source(
  const sirius::scan_manager::pinned_entry& pin,
  const std::string& column,
  cucascade::memory::memory_space& space)
{
  return std::make_unique<gpu_pinned_chunk_source>(pin, column, space);
}

std::unique_ptr<vector_chunk_source> make_cluster_lists_chunk_source(
  const vss::cluster_lists& lists, duckdb::SiriusContext* ctx)
{ return std::make_unique<cluster_lists_chunk_source>(lists, /*exact_rows=*/false, ctx); }

std::unique_ptr<vector_chunk_source> make_host_pinned_chunk_source(
  const sirius::scan_manager::pinned_entry& pin,
  const std::string& column,
  const telemetry::batch_telemetry_info& telemetry_info)
{
  return std::make_unique<host_pinned_chunk_source>(pin, column, telemetry_info);
}

sirius_physical_vector_join_stream::sirius_physical_vector_join_stream(
  duckdb::vector<sirius::logical_type> types,
  duckdb::idx_t estimated_cardinality,
  sirius::vss::vector_join_request request,
  sirius::scan_manager::sirius_scan_manager* scan_manager,
  std::shared_ptr<sirius::vss::materialized_side_buffer> build_side,
  std::shared_ptr<sirius::vss::materialized_side_buffer> probe_side,
  const cudf::column* centroids,
  duckdb::SiriusContext* sirius_ctx)
  : sirius_physical_partition_consumer_operator(
      SiriusPhysicalOperatorType::VECTOR_JOIN_STREAM, std::move(types), estimated_cardinality),
    _build_side(std::move(build_side)),
    _probe_side(std::move(probe_side)),
    _request(std::move(request)),
    _scan_manager(scan_manager),
    _centroids(centroids),
    _sirius_ctx(sirius_ctx)
{
}

void sirius_physical_vector_join_stream::build_pipelines(
  pipeline::sirius_pipeline& current, pipeline::sirius_meta_pipeline& meta_pipeline)
{
  if (children.empty()) {
    sirius_physical_operator::build_pipelines(current, meta_pipeline);
    return;
  }

  // Mirrors sirius_physical_nested_loop_join::build_pipelines, with one child: the corpus.
  // The child is the wrap chain's CONCAT, whose own child is the PARTITION that materializes
  // the scan into this operator's build port.
  pipeline::sirius_meta_pipeline* host_meta;
  pipeline::sirius_pipeline* host_current;
  if (is_sink()) {
    auto& sink_meta = meta_pipeline.create_child_meta_pipeline(current, *this);
    host_meta       = &sink_meta;
    host_current    = sink_meta.get_base_pipeline().get();
  } else {
    meta_pipeline.get_state().add_pipeline_operator(current, *this);
    host_meta    = &meta_pipeline;
    host_current = &current;
  }

  // One child meta pipeline per fed side; each child is the wrap chain's CONCAT, whose own
  // child is the PARTITION that materializes that side's scan into this operator's port.
  for (auto& child_slot : children) {
    auto& child = *child_slot;
    D_ASSERT(child.is_sink());
    D_ASSERT(!child.children.empty());
    auto& child_meta = host_meta->create_child_meta_pipeline(*host_current, child);
    child_meta.build(*child.children[0]);
  }
}

bool sirius_physical_vector_join_stream::build_side_ready_locked()
{
  // A side is not complete -- and so its row order is not yet fixed -- until the pipeline
  // feeding it has finished. Snapshotting before that would silently join against a prefix.
  auto ready = [&](const char* port_id) {
    auto* port = get_port(port_id);
    if (port == nullptr || port->repo == nullptr) { return false; }
    return !port->src_pipeline || port->src_pipeline->is_pipeline_finished();
  };
  if (_build_side && !ready("build")) { return false; }
  if (_probe_side && !_request.probe_shares_build && !ready("default")) { return false; }
  return true;
}

//===----------------------------------------------------------------------===//
// Initialization
//===----------------------------------------------------------------------===//
void sirius_physical_vector_join_stream::ensure_initialized_locked()
{
  if (_initialized || _init_error) { return; }
  // The callers are the scheduler's hooks, which run where an exception ends the process (a
  // task's destructor re-evaluates the pipeline through them). A failure is kept instead, and the
  // one task scheduled for it throws it, which fails the query the way any task's error does.
  try {
    initialize_locked();
  } catch (...) {
    _init_error = std::current_exception();
  }
}

void sirius_physical_vector_join_stream::initialize_locked()
{
  if (!build_side_ready_locked()) { return; }
  if (_scan_manager == nullptr) {
    throw std::runtime_error("[sirius_physical_vector_join_stream] no scan manager set");
  }

  auto const& left  = _request.left;
  auto const& right = _request.right;

  auto left_pin = _probe_side ? nullptr
                              : _scan_manager->find_pinned_entry_for_duckdb_table(
                                  left.catalog, left.schema, left.table, left.table_identity);
  // The corpus comes from the build port on the build path, so only the probe side has to be
  // pinned there.
  auto right_pin = _build_side ? nullptr
                               : _scan_manager->find_pinned_entry_for_duckdb_table(
                                   right.catalog, right.schema, right.table, right.table_identity);
  if ((!_probe_side && left_pin == nullptr) || (!_build_side && right_pin == nullptr)) {
    throw std::runtime_error(
      "[sirius_physical_vector_join_stream] left or right table is no longer pinned");
  }
  _right_pin = right_pin;
  _left_pin  = left_pin;

  // Both sides go behind the same seam. The probe side used to be required GPU-resident on
  // the argument that it is the small one; that is false for any join where both sides are
  // large (rec-sys candidate generation is the motivating case). One task already handles one
  // probe chunk, so streaming the probe is the same change staging the corpus was: stage the
  // chunk this task owns, search the whole corpus against it, release.
  if (_probe_side) {
    // A self-join's probe is the corpus side's own batches, in the snapshot both read.
    auto* port = get_port(_request.probe_shares_build ? "build" : "default");
    _probe_side->ensure_snapshot(*port->repo);
    // Over a corpus stored in half precision beside its FP32 rows, a self-join probes with those.
    _probe = make_materialized_chunk_source(
      *_probe_side,
      /*column_index=*/_request.probe_shares_build && _half_exact_column ? *_half_exact_column : 0,
      _request.dim,
      batch_telemetry(),
      _sirius_ctx);
    if (_request.probe_shares_build && std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
      std::fprintf(stderr,
                   "[vecjoin-phase] self-join: the probe reads the corpus scan's %zu batches\n",
                   _probe->num_chunks());
    }
    if (_probe_splits != nullptr && !_request.probe_shares_build) {
      auto* scan = _probe_splits->scan();
      if (scan == nullptr) {
        throw std::logic_error(
          "[sirius_physical_vector_join_stream] the probe's deferred splits have no scan");
      }
      auto splits = _probe_splits->sorted();
      auto const not_one_run = check_deferred_splits(splits, *scan, _probe->num_chunks());
      _probe_read_bytes = 0;
      for (auto const& split : splits) {
        _probe_read_bytes = std::max(_probe_read_bytes, split_read_bytes(split, _request.dim));
      }
      ::cucascade::shared_data_repository* repo = nullptr;
      if (_sirius_ctx != nullptr && get_pipeline() != nullptr) {
        if (auto manager = _sirius_ctx->get_data_repository_manager(get_pipeline()->get_query_id())) {
          auto owned = std::make_unique<cucascade::shared_data_repository>();
          repo       = owned.get();
          manager->add_new_repository(get_operator_id(), "probe_columns", std::move(owned));
        }
      }
      if (repo == nullptr) {
        _probe_columns_repo = std::make_unique<cucascade::shared_data_repository>();
        repo                = _probe_columns_repo.get();
      }
      _probe_columns = repo;
      auto columns   = std::make_shared<vss::probe_source_columns>(*repo, splits.size());
      _probe_side->set_source_columns(columns);
      auto const deferred = splits.size();
      _probe              = std::make_unique<source_chunk_source>(std::move(splits),
                                                     *scan,
                                                     std::move(_probe),
                                                     std::move(columns),
                                                     _request.left.output_columns.size(),
                                                     _request.dim,
                                                     batch_telemetry(),
                                                     _sirius_ctx);
      if (std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
        std::fprintf(stderr,
                     "[vecjoin-phase] probe read from its source: %zu splits deferred, %zu parked; "
                     "a split's read modeled at %.2f GiB; %zu splits not one run of row groups\n",
                     deferred,
                     _probe->num_chunks() - deferred,
                     static_cast<double>(_probe_read_bytes) / 1073741824.0,
                     not_one_run);
      }
    }
  } else if (left_pin->tier == cucascade::memory::Tier::HOST) {
    _probe = make_host_pinned_chunk_source(*left_pin, left.column, batch_telemetry());
  } else {
    _probe =
      make_gpu_pinned_chunk_source(*left_pin, left.column, vss::pinned_entry_gpu_space(*left_pin));
  }

  if (_build_side) {
    // Column 0 of every build batch is the vector column: the plan generator projects the
    // corpus scan that way precisely so the fold needs no name lookup here.
    auto* port = get_port("build");
    _build_side->ensure_snapshot(*port->repo);
    _corpus = make_materialized_chunk_source(
      *_build_side, /*column_index=*/0, _request.dim, batch_telemetry(), _sirius_ctx);
    if (_half_exact_column) {
      _corpus_exact = make_materialized_chunk_source(
        *_build_side, *_half_exact_column, _request.dim, batch_telemetry(), _sirius_ctx);
    }
    if (_half_side) {
      if (_request.probe_shares_build && !_route_column) {
        throw std::logic_error(
          "[sirius_physical_vector_join_stream] a probe that reads the corpus scan's batches "
          "needs their FP32 rows in them");
      }
      // The build pipeline has finished, so every side batch is in.
      auto const ids = _half_side->batch_ids();
      std::vector<std::uint64_t> present;
      _half_side_chunk.assign(ids.size(), -1);
      for (std::size_t number = 0; number < ids.size(); ++number) {
        if (ids[number] == vss::exact_rows_side::kNoBatch) { continue; }
        _half_side_chunk[number] = static_cast<std::int32_t>(present.size());
        present.push_back(ids[number]);
      }
      if (!present.empty()) {
        _exact_side_buffer.adopt(*_half_side->repo(), std::move(present));
        _exact_rows = make_materialized_chunk_source(
          _exact_side_buffer, /*column_index=*/0, _request.dim, batch_telemetry(), _sirius_ctx);
      }
      if (!_corpus_exact) {
        _corpus_exact = std::make_unique<gathered_exact_chunk_source>(
          *_corpus,
          _request.dim,
          [this](std::size_t chunk,
                 float* out,
                 rmm::cuda_stream_view stream,
                 rmm::device_async_resource_ref mr) { read_exact_chunk(chunk, out, stream, mr); });
      }
    }
    for (std::size_t i = 0; i < _corpus->num_chunks(); ++i) {
      _max_chunk_bytes = std::max(_max_chunk_bytes, _corpus->chunk_bytes(i));
    }
    if (_request.statement_clusters > 0) { build_statement_lists_locked(); }
  } else if (_centroids != nullptr && _request.build_cluster_column.empty()) {
    // Lists mode: the corpus is the cluster-ordered copy, and the pin stays behind only as the
    // row space that copy's neighbour ids are reported in.
    _lists =
      _sirius_ctx != nullptr ? vss::find_cluster_lists(*_sirius_ctx, _request.clustering) : nullptr;
    if (_lists == nullptr || _lists->pin != right_pin.get() ||
        _lists->pin_snapshot.lock() != right_pin->snapshot_identity ||
        _lists->column != right.column ||
        _lists->n_rows != static_cast<std::int64_t>(right_pin->num_rows)) {
      throw std::runtime_error("[sirius_physical_vector_join_stream] clustering '" +
                               _request.clustering + "' has no lists over the current pin of '" +
                               right.table + "." + right.column +
                               "'; run sirius_kmeans_build_lists after pinning");
    }
    _corpus = make_cluster_lists_chunk_source(*_lists, _sirius_ctx);
    for (std::size_t i = 0; i < _corpus->num_chunks(); ++i) {
      _max_chunk_bytes = std::max(_max_chunk_bytes, _corpus->chunk_bytes(i));
    }
    register_host_lists_locked();
  } else if (right_pin->tier == cucascade::memory::Tier::HOST) {
    _corpus = make_host_pinned_chunk_source(*right_pin, right.column, batch_telemetry());
    // Sized from the widest chunk, since any one of them may be the one in flight when
    // the reservation is granted.
    auto const& names = right_pin->cache_info.column_names();
    auto const it     = std::find(names.begin(), names.end(), right.column);
    if (it != names.end()) {
      auto const col = static_cast<std::size_t>(std::distance(names.begin(), it));
      for (auto const& chunk : right_pin->host_chunks) {
        if (chunk) {
          _max_chunk_bytes =
            std::max(_max_chunk_bytes, uncompressed_host_chunk(*chunk).column_size(col));
        }
      }
    }
  } else {
    _corpus = make_gpu_pinned_chunk_source(
      *right_pin, right.column, vss::pinned_entry_gpu_space(*right_pin));
  }

  // Row counts per chunk are not known until a chunk is staged, so the neighbor-id base is
  // accumulated while streaming rather than pre-summed. The total comes from the pin, or on
  // the build path from the materialized batches, which report rows without being staged.
  if (_build_side) {
    _right_total_rows = 0;
    for (std::size_t i = 0; i < _corpus->num_chunks(); ++i) {
      _right_total_rows += static_cast<std::int64_t>(_corpus->chunk_rows(i));
    }
  } else {
    _right_total_rows = static_cast<std::int64_t>(right_pin->num_rows);
  }

  _corpus->count_reads();
  if (_corpus_exact) { _corpus_exact->count_reads(); }
  if (_exact_rows) { _exact_rows->count_reads(); }
  for (std::size_t i = 0; i < _corpus->num_chunks(); ++i) {
    _max_corpus_chunk_rows = std::max(_max_corpus_chunk_rows, _corpus->chunk_rows(i));
  }
  _num_left = _probe->num_chunks();
  // A probe that stood in for a scalar subquery keeps the subquery's contract: one row. Counted
  // here, raised in execute(), where an exception becomes the query's error.
  if (_request.probe_scalar) {
    _scalar_probe_rows = 0;
    for (std::size_t i = 0; i < _num_left; ++i) {
      _scalar_probe_rows += _probe->chunk_rows(i);
    }
  }
  if (_probe->is_streaming()) {
    for (std::size_t i = 0; i < _num_left; ++i) {
      _max_probe_chunk_bytes = std::max(_max_probe_chunk_bytes, _probe->chunk_bytes(i));
    }
  }
  plan_probe_blocks_locked();
  plan_pair_once_locked();
  if (pair_tasks_wanted() && !_blocks.empty()) {
    _pair_schedule.emplace(_blocks.size(), scanned_block_tasks());
    _pair_states.resize(_blocks.size());
    _corpus_chunk_base.assign(_corpus->num_chunks(), 0);
    std::int64_t base = 0;
    for (std::size_t i = 0; i < _corpus->num_chunks(); ++i) {
      _corpus_chunk_base[i] = base;
      base += static_cast<std::int64_t>(_corpus->chunk_rows(i));
    }
  }
  if (!_blocks.empty() && block_rows_on_host() && _host_rows_repo == nullptr &&
      _sirius_ctx != nullptr && get_pipeline() != nullptr) {
    auto manager = _sirius_ctx->get_data_repository_manager(get_pipeline()->get_query_id());
    if (manager) {
      auto repo       = std::make_unique<cucascade::shared_data_repository>();
      _host_rows_repo = repo.get();
      manager->add_new_repository(get_operator_id(), "host_rows", std::move(repo));
    }
  }
  // Lists on the device leave this join's tasks the rest of it, which the engine cannot enlarge by
  // moving anything. As many tasks may hold memory at once as fit there. The materialize stage runs
  // in the same task after the search has freed its scratch, so a task needs the search's estimate;
  // the quarter on top is for what that stage stages once for all tasks, outside any of them.
  _admission->pipeline = get_pipeline();
  if (_sirius_ctx != nullptr) {
    _admission->on_unbalanced = [ctx = _sirius_ctx] {
      ctx->record_vector_join_block_event(
        duckdb::SiriusContext::vector_join_block_event::admission_unbalanced);
    };
  }
  if (_pair_schedule || (_lists == nullptr && _build_side != nullptr && !_blocks.empty())) {
    _admission->limit = scanned_block_tasks();
  }
  if (_lists != nullptr && _lists->tier == cucascade::memory::Tier::GPU && _sirius_ctx != nullptr &&
      _num_left > 1) {
    auto const spaces =
      _sirius_ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
    if (!spaces.empty()) {
      std::size_t need = 0;
      for (std::size_t i = 0; i < _num_left; ++i) {
        need = std::max(need, per_left_batch_estimate(i));
      }
      // Probe blocks are the tasks when there are any.
      if (!_blocks.empty()) {
        need = 0;
        for (auto const& b : _blocks) {
          need = std::max(need, estimate_for_rows(static_cast<std::size_t>(b.rows)));
        }
      }
      need += need / 4;
      auto const room = 0.9 * static_cast<double>(spaces.front()->get_available_memory());
      _admission->limit =
        std::max<std::size_t>(1, static_cast<std::size_t>(room / static_cast<double>(need)));
      if (std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
        std::fprintf(stderr,
                     "[vecjoin-phase] admission: %zu of %zu tasks at once (%.2f GiB free on the "
                     "device beside the lists, %.2f GiB a task)\n",
                     _admission->limit,
                     num_tasks(),
                     room / 0.9 / 1073741824.0,
                     static_cast<double>(need) / 1073741824.0);
      }
    }
  }
  if (_request.search_mode == vss::vector_join_search_mode::index) { prepare_index_join_locked(); }
  _initialized = true;
}

void sirius_physical_vector_join_stream::register_host_lists_locked()
{
  // Host-tier chunks are engine batches; registering them in the query's repository manager
  // is what makes them visible to the downgrade executor, which only sweeps repositories.
  if (_lists->tier != cucascade::memory::Tier::HOST || _lists_repo != nullptr ||
      _sirius_ctx == nullptr || get_pipeline() == nullptr) {
    return;
  }
  auto manager = _sirius_ctx->get_data_repository_manager(get_pipeline()->get_query_id());
  if (!manager) { return; }
  auto repo = std::make_unique<cucascade::shared_data_repository>();
  for (auto const& batch : _lists->chunk_batches) {
    repo->add_data_batch(batch);
  }
  _lists_repo = repo.get();
  manager->add_new_repository(get_operator_id(), "lists", std::move(repo));
}

/// The longest a statement that asked for clusters, whose lists could not be built, searches
/// without them: SIRIUS_VSS_UNCLUSTERED_SECONDS, default 900, by the planner's brute-force rate
/// for this GPU (access_path_cost::fp32_gemm, scaled by the measured device rates). A quarter of
/// an hour on any card: a self-join of 2.2M rows of 768 dimensions on an RTX A5000.
static double unclustered_seconds_limit()
{
  if (auto const* v = std::getenv("SIRIUS_VSS_UNCLUSTERED_SECONDS"); v != nullptr && *v != '\0') {
    char* end      = nullptr;
    double const x = std::strtod(v, &end);
    if (end != v && *end == '\0' && x >= 0.0) { return x; }
    throw std::invalid_argument("SIRIUS_VSS_UNCLUSTERED_SECONDS must be a number of seconds, got '" +
                                std::string(v) + "'");
  }
  return 900.0;
}

void sirius_physical_vector_join_stream::search_unclustered_or_fail(std::string const& why)
{
  double corpus_rows = 0.0;
  for (std::size_t i = 0; i < _corpus->num_chunks(); ++i) {
    corpus_rows += static_cast<double>(_corpus->chunk_rows(i));
  }
  double probe_rows = 0.0;
  if (_probe) {
    for (std::size_t i = 0; i < _probe->num_chunks(); ++i) {
      probe_rows += static_cast<double>(_probe->chunk_rows(i));
    }
  } else if (_left_pin) {
    probe_rows = static_cast<double>(_left_pin->num_rows);
  } else {
    probe_rows = corpus_rows;
  }
  // Pair-once meets each pair of a self-join once; it needs a clustering, so it does not run here
  // as things stand, but the count follows it if it does.
  double const share       = pair_once_shape_refusal() == nullptr ? 0.5 : 1.0;
  double const evaluations = probe_rows * corpus_rows * share;
  double const work        = evaluations * static_cast<double>(_request.dim);
  double const rate        = vss::access_path_cost{vss::current_device_scale()}.fp32_gemm / 2.0;
  double const seconds     = work / rate;
  // A single list is the exact join's codes; without it the join runs its own brute-force plan.
  bool const asked_clusters = _request.statement_clusters > 1;
  char what[640];
  std::snprintf(what,
                sizeof(what),
                "building %lld lists over the %.0f scanned corpus rows failed, so the join compares "
                "each of %.0f probe rows with every corpus row: %.3g distance evaluations of %lld "
                "dimensions, about %.0f s on this GPU (%.3g multiply-adds at %.3g a second)",
                static_cast<long long>(_request.statement_clusters),
                corpus_rows,
                probe_rows,
                evaluations,
                static_cast<long long>(_request.dim),
                seconds,
                work,
                rate);
  auto const* forced = std::getenv("SIRIUS_VSS_UNCLUSTERED_FALLBACK");
  double const limit = unclustered_seconds_limit();
  if (asked_clusters && seconds > limit && !(forced != nullptr && *forced == '1')) {
    char limits[160];
    std::snprintf(limits, sizeof(limits), "%.0f s", limit);
    throw std::runtime_error(
      "[sirius_physical_vector_join_stream] " + std::string(what) + ", more than the " + limits +
      " it runs without the clusters the statement asked for (SIRIUS_VSS_UNCLUSTERED_SECONDS). "
      "Either fit centroids first (sirius_kmeans_fit) and pass them as clustering => '<name>', or "
      "give the host pool room for the lists (sirius.memory.host.capacity_bytes); "
      "SIRIUS_VSS_UNCLUSTERED_FALLBACK=1 searches without them anyway. The build failed with: " +
      why);
  }
  if (!asked_clusters) {
    SIRIUS_LOG_INFO("[sirius_physical_vector_join_stream] {}; searching its rows by brute force. The "
                    "build failed with: {}",
                    what,
                    why);
    return;
  }
  SIRIUS_LOG_WARN("[sirius_physical_vector_join_stream] {}; searching its rows as scanned. The "
                  "build failed with: {}",
                  what,
                  why);
  std::fprintf(stderr,
               "[vecjoin-lists] %s; searching its rows as scanned. The build failed with: %s\n",
               what,
               why.c_str());
}

void sirius_physical_vector_join_stream::build_statement_lists_locked()
{
  if (_sirius_ctx == nullptr || _corpus == nullptr || _corpus->num_chunks() == 0) { return; }
  vector_join_debug_wall_time const wall{"statement lists"};
  vss::statement_lists built;
  try {
    if (auto const* v = std::getenv("SIRIUS_VSS_TEST_LISTS_DECLINE"); v != nullptr && *v == '1') {
      throw std::runtime_error("SIRIUS_VSS_TEST_LISTS_DECLINE=1");
    }
    built = vss::build_statement_lists(
      *_sirius_ctx, *_corpus, _request.dim, _request.metric, _request.statement_clusters);
  } catch (std::exception const& e) {
    search_unclustered_or_fail(e.what());
    return;
  }
  _statement_centroids = std::move(built.centroids);
  _statement_lists     = std::move(built.lists);
  _centroids           = _statement_centroids.get();
  _lists               = _statement_lists.get();
  // The build clamps the cluster count to the rows the scan delivered; the probes follow it.
  _request.search_mode = vss::vector_join_search_mode::approx;
  _request.n_probes    = std::clamp<std::int64_t>(_request.n_probes, 1, _lists->n_clusters);
  _corpus              = make_cluster_lists_chunk_source(*_lists, _sirius_ctx);
  _max_chunk_bytes     = 0;
  for (std::size_t i = 0; i < _corpus->num_chunks(); ++i) {
    _max_chunk_bytes = std::max(_max_chunk_bytes, _corpus->chunk_bytes(i));
  }
  register_host_lists_locked();
  SIRIUS_LOG_INFO(
    "[sirius_physical_vector_join_stream] built {} {} lists over the {} scanned corpus rows "
    "({} on the {}), searching {} of them",
    built.result.n_clusters,
    built.result.encoding,
    built.result.n_rows,
    built.result.exact_rows,
    built.result.tier,
    _request.n_probes);
}

/// A self-join's schedule that meets every pair of rows once (SIRIUS_VSS_PAIR_ONCE=1). Blocks of
/// probe rows are row ranges of the corpus in cluster order, and each block streams the corpus
/// past its rows, so each comparison of row r with row x is made twice: with r's block resident
/// and with x's. Here block i reads only the chunks from its own first row on. While a chunk past
/// the block is staged, it is joined both ways: the block's rows probe it, as in every block, and
/// the chunk's rows past the block probe the block's rows, which the device holds in FP16 and the
/// host in FP32. A row x of an earlier block is therefore met by row r only in that reverse
/// direction, when x's block is resident, and every other pair only forward, so each comparison is
/// made once and the corpus is read about (B + 1) / 2 times for B blocks instead of B.
///
/// Reverse results go to rows whose block has not run yet, so this keeps, for every row of the
/// table, its running top-k and its bound. A block starts from what its rows hold here, and after
/// its pass its rows have met every cluster they probe, so they are emitted with the block as
/// before. Each row past the first block is routed once, while the first block runs, in the pieces
/// its own block's routing cuts (see clustered_search::po_feed_pieces), so both directions read the
/// same clusters for it.
struct sirius_physical_vector_join_stream::pair_once_state {
  std::int64_t rows{0};
  std::int64_t k{0};
  std::int64_t probes{0};
  std::int64_t n_clusters{0};
  /// First row of each block, and the row count after the last.
  std::vector<std::int64_t> block_start;
  /// Each row's top-k, nearest first (-1 at +inf for none), and an upper bound on its k-th
  /// distance within its probed clusters. Squared distances where the search keeps them squared.
  std::vector<std::int32_t> ids;
  std::vector<float> distances;
  std::vector<float> bound;
  /// Over a corpus stored in half precision beside its FP32 rows (general), in place of ids and
  /// distances: each row's pairs met in reverse that may still be among its k nearest, up to
  /// slots_per_k * k of them, as the row's own block logs its contenders. A slot is a corpus row,
  /// with slot_exact set when its distance is the FP32 one, and its squared distance; otherwise
  /// the distance is between the two rows' half copies, or from the row's FP32 row to the other's
  /// half copy, and the FP32 one lies within both rows' rounding errors of it. Holds every pair met
  /// in reverse whose interval's lower end is within the row's bound; the k nearest by upper end
  /// are the top-k the row's block starts from.
  static constexpr std::size_t slots_per_k = 2;
  static constexpr std::uint32_t slot_empty = 0xffffffffU;
  static constexpr std::uint32_t slot_exact = 0x80000000U;
  bool general{false};
  std::int64_t slots{0};
  std::vector<std::uint32_t> slot_ids;
  std::vector<float> slot_distances;
  /// The clusters each row from block_start[1] on probes, nearest first: 16 bits each when the
  /// clustering has at most 65,536 clusters, else 32.
  std::vector<std::uint16_t> route16;
  std::vector<std::int32_t> route32;
  /// Per chunk: whether its rows past the first block are routed, and the clusters they probe.
  std::vector<bool> chunk_routed;
  std::vector<std::vector<std::uint64_t>> chunk_probes;
  /// (block, chunk) pairs whose reverse results are in. A block's task that runs out of memory is
  /// run again from its start; what it delivered to later rows must not be delivered twice.
  std::set<std::pair<std::size_t, std::size_t>> reverse_done;
  /// First rows of the routing pieces the first block has routed and joined in reverse
  /// (clustered_search::po_feed_pieces), for the same reason.
  std::set<std::int64_t> pieces_done;
  /// Blocks whose search has ended. The reverse direction needs them in order: a block delivers
  /// only to rows of the blocks after it.
  std::size_t blocks_finished{0};
  bool allocated{false};

  /// Rows that carry their routing (carried_routes()): the operator's table of it, over every row,
  /// in place of route16 and route32.
  std::uint16_t const* carried16{nullptr};
  std::int32_t const* carried32{nullptr};

  [[nodiscard]] bool routes_carried() const { return carried16 != nullptr || carried32 != nullptr; }
  [[nodiscard]] std::int32_t cluster(std::int64_t row, std::int64_t p) const
  {
    if (routes_carried()) {
      auto const at = static_cast<std::size_t>(row * probes + p);
      return carried16 != nullptr ? static_cast<std::int32_t>(carried16[at]) : carried32[at];
    }
    auto const at = static_cast<std::size_t>((row - block_start[1]) * probes + p);
    return route32.empty() ? static_cast<std::int32_t>(route16[at]) : route32[at];
  }
  void set_cluster(std::int64_t row, std::int64_t p, std::int32_t c)
  {
    auto const at = static_cast<std::size_t>((row - block_start[1]) * probes + p);
    if (route32.empty()) {
      route16[at] = static_cast<std::uint16_t>(c);
    } else {
      route32[at] = c;
    }
  }
  [[nodiscard]] std::size_t block_of(std::int64_t row) const
  {
    return static_cast<std::size_t>(
      std::upper_bound(block_start.begin(), block_start.end(), row) - block_start.begin() - 1);
  }
};

bool sirius_physical_vector_join_stream::pair_once_requested()
{
  auto const* v = std::getenv("SIRIUS_VSS_PAIR_ONCE");
  return v != nullptr && std::string_view{v} == "1";
}

bool sirius_physical_vector_join_stream::pair_once_general_enabled()
{
  auto const* off = std::getenv("SIRIUS_VSS_PAIR_ONCE_GENERAL");
  return pair_once_requested() && !(off != nullptr && std::string_view{off} == "0");
}

namespace {
std::size_t process_memory_limit();
}  // namespace

sirius_physical_vector_join_stream::pair_once_host
sirius_physical_vector_join_stream::pair_once_host_check(std::int64_t routed_rows) const
{
  pair_once_host out{};
  auto const k      = static_cast<std::size_t>(std::min<std::int64_t>(_request.k, _right_total_rows));
  auto const probes = static_cast<std::size_t>(std::max<std::int64_t>(_request.n_probes, 1));
  auto const n_cents = _centroids != nullptr ? static_cast<std::size_t>(_centroids->size()) : 0;
  // Over a corpus stored in half precision beside its FP32 rows a row keeps its open pairs
  // (pair_once_state::slot_ids) in place of its top-k.
  auto const per_row = _half_error_column ? pair_once_state::slots_per_k * k * 8 + 4 : k * 8 + 4;
  // Rows that carry their routing hold it for the whole table, pair-once or not.
  auto const routed = _route_column ? static_cast<std::size_t>(_right_total_rows)
                                    : static_cast<std::size_t>(routed_rows);
  out.bytes = static_cast<std::size_t>(_right_total_rows) * per_row +
              routed * probes * (n_cents <= 65536 ? 2 : 4);
  out.process_limit     = process_memory_limit();
  auto const* share_env = std::getenv("SIRIUS_VSS_PAIR_ONCE_HOST_SHARE");
  double const asked    = share_env != nullptr ? std::atof(share_env) : 0.25;
  double const share    = std::isfinite(asked) ? std::clamp(asked, 0.0, 1.0) : 0.0;
  out.limit             = static_cast<std::size_t>(share * static_cast<double>(out.process_limit));
  if (_sirius_ctx != nullptr) {
    for (auto const* h :
         _sirius_ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::HOST)) {
      out.pool += h->get_max_memory();
    }
  }
  if (out.bytes > out.limit) {
    out.refusal = "its per-row state would pass its share of the process's memory limit";
  } else if (out.pool + out.bytes > out.process_limit) {
    out.refusal = "the host pool and its per-row state together would pass the process's memory limit";
  }
  return out;
}

char const* sirius_physical_vector_join_stream::pair_once_shape_refusal() const
{
  if (!pair_once_requested()) { return "not requested"; }
  auto const metric = vss::join_selection_distance_type_from_metric(
    _request.metric, _request.search_mode == vss::vector_join_search_mode::exact_direct);
  if (!_request.probe_shares_build || _build_side == nullptr || _lists != nullptr) {
    return "not a self-join over a scanned corpus";
  }
  if (_centroids == nullptr || _request.search_mode == vss::vector_join_search_mode::index) {
    return "not a clustered search";
  }
  if (_request.mode != vss::vector_join_mode::per_row_top_k) { return "not a per-row top-k"; }
  if (metric != cuvs::distance::DistanceType::L2Expanded &&
      metric != cuvs::distance::DistanceType::L2SqrtExpanded) {
    return "not an L2 join (only its bounded FP16 search runs both ways)";
  }
  if (!_request.earlier_by.empty() || _request.probe_scalar) { return "keyed or scalar probe"; }
  // Over a corpus stored as half-rounded rows beside its FP32 ones the reverse direction keeps
  // each later row's open pairs for its own block to settle (pair_once_state::slot_ids). Its first
  // block routes the later rows from their FP32 rows, which only the corpus batches hold.
  if (_half_error_column && !pair_once_general_enabled()) {
    return "the corpus is stored in half precision beside its FP32 rows (the general mode) and "
           "SIRIUS_VSS_PAIR_ONCE_GENERAL=0";
  }
  if (_half_error_column && !_half_exact_column && !_route_column) {
    return "the corpus is stored in half precision with its FP32 rows outside its batches and its "
           "rows carry no routing";
  }
  if (scanned_block_tasks() != 1 || pair_tasks_wanted()) { return "blocks run concurrently"; }
  // What the bounded FP16 search over a scanned corpus needs that is known before any row is read
  // (plan_search); a block whose rows turn out outside half's range is handled there.
  if (_request.n_probes < 2 || !scan_bounded_enabled() || !gemm_search_enabled() ||
      !vss::bound_filter_f16_supports(_request.dim) || [] {
        auto const* b = std::getenv("SIRIUS_VSS_BOUND_GEMM");
        return b != nullptr && std::strcmp(b, "0") == 0;
      }()) {
    return "the bounded FP16 search is off for this join";
  }
  return nullptr;
}

namespace {
/// This process's memory limit: the host's memory, or its cgroup's limit (v2 or v1) when lower.
std::size_t process_memory_limit()
{
  auto limit =
    static_cast<std::size_t>(sysconf(_SC_PHYS_PAGES)) * static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
  auto const read_limit = [&](std::string const& path) {
    if (std::FILE* f = std::fopen(path.c_str(), "r")) {
      unsigned long long cap = 0;
      if (std::fscanf(f, "%llu", &cap) == 1 && cap > 0) {
        limit = std::min<std::size_t>(limit, static_cast<std::size_t>(cap));
      }
      std::fclose(f);
    }
  };
  // Every cgroup from this process's up to the root bounds it, so each level's limit is read, and
  // the mount's root too (inside a cgroup namespace the path is relative to it). cgroup v1 also
  // reports the tightest limit above the cgroup as hierarchical_memory_limit.
  auto const walk = [&](std::string const& mount, std::string path, std::string const& file) {
    for (;;) {
      read_limit(mount + path + "/" + file);
      if (path.empty() || path == "/") { break; }
      auto const cut = path.find_last_of('/');
      path           = cut == std::string::npos || cut == 0 ? std::string{"/"} : path.substr(0, cut);
    }
    read_limit(mount + "/" + file);
  };
  if (std::FILE* f = std::fopen("/proc/self/cgroup", "r")) {
    char line[4096];
    while (std::fgets(line, sizeof(line), f) != nullptr) {
      std::string_view entry{line};
      while (!entry.empty() && (entry.back() == '\n' || entry.back() == '\r')) {
        entry.remove_suffix(1);
      }
      auto const first = entry.find(':');
      auto const second = first == std::string_view::npos ? first : entry.find(':', first + 1);
      if (second == std::string_view::npos) { continue; }
      auto const controllers = entry.substr(first + 1, second - first - 1);
      std::string const path{entry.substr(second + 1)};
      if (controllers.empty()) {
        walk("/sys/fs/cgroup", path, "memory.max");
      } else if (controllers.find("memory") != std::string_view::npos) {
        walk("/sys/fs/cgroup/memory", path, "memory.limit_in_bytes");
        if (std::FILE* stat = std::fopen(("/sys/fs/cgroup/memory" + path + "/memory.stat").c_str(), "r")) {
          char key[128];
          unsigned long long value = 0;
          while (std::fscanf(stat, "%127s %llu", key, &value) == 2) {
            if (std::string_view{key} == "hierarchical_memory_limit" && value > 0) {
              limit = std::min<std::size_t>(limit, static_cast<std::size_t>(value));
            }
          }
          std::fclose(stat);
        }
      }
    }
    std::fclose(f);
  }
  return limit;
}
}  // namespace

void sirius_physical_vector_join_stream::plan_pair_once_locked()
{
  _pair_once.reset();
  _pair_once_decided = true;
  if (!pair_once_requested()) { return; }
  bool const dbg      = std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr;
  char const* why_not = [&]() -> char const* {
    if (auto const* shape = pair_once_shape_refusal(); shape != nullptr) { return shape; }
    if (_blocks.size() < 2) { return "one probe block"; }
    if (_probe->num_chunks() != _corpus->num_chunks()) { return "probe chunked unlike the corpus"; }
    for (std::size_t i = 0; i < _corpus->num_chunks(); ++i) {
      if (_probe->chunk_rows(i) != _corpus->chunk_rows(i)) { return "probe chunked unlike the corpus"; }
    }
    if (_right_total_rows >= std::numeric_limits<std::int32_t>::max()) {
      return "more rows than its 32-bit ids hold";
    }
    return nullptr;
  }();
  std::vector<std::int64_t> chunk_start(_corpus->num_chunks() + 1, 0);
  for (std::size_t i = 0; i < _corpus->num_chunks(); ++i) {
    chunk_start[i + 1] = chunk_start[i] + static_cast<std::int64_t>(_corpus->chunk_rows(i));
  }
  auto state = std::make_shared<pair_once_state>();
  state->rows = _right_total_rows;
  if (why_not == nullptr) {
    // Blocks are consecutive pieces of consecutive chunks, so each is one range of corpus rows.
    for (std::size_t b = 0; b < _blocks.size(); ++b) {
      auto const& front = _blocks[b].pieces.front();
      auto const first  = chunk_start[front.chunk] + front.begin;
      if (b > 0 && first != state->block_start.back() + _blocks[b - 1].rows) {
        why_not = "a block is not one range of rows";
        break;
      }
      state->block_start.push_back(first);
    }
    if (why_not == nullptr && state->block_start.front() != 0) { why_not = "blocks start late"; }
    if (why_not == nullptr) {
      state->block_start.push_back(state->block_start.back() + _blocks.back().rows);
      if (state->block_start.back() != _right_total_rows) { why_not = "blocks miss rows"; }
    }
  }
  // The per-row state is a private host allocation outside the engine's pools: refused past a share
  // of this process's memory limit, or when the host pool and it together would pass the limit.
  pair_once_host host{};
  if (why_not == nullptr) {
    host    = pair_once_host_check(_right_total_rows - state->block_start[1]);
    why_not = host.refusal;
  }
  auto const host_bytes = host.bytes, host_limit = host.limit, host_pool = host.pool,
             process_limit = host.process_limit;
  if (why_not != nullptr) {
    SIRIUS_LOG_INFO("[sirius_physical_vector_join_stream] SIRIUS_VSS_PAIR_ONCE=1 not taken: {}{}",
                    why_not,
                    host_bytes > 0
                      ? std::format(" (state {:.1f} GiB, its limit {:.1f} GiB by "
                                    "SIRIUS_VSS_PAIR_ONCE_HOST_SHARE; host pool {:.1f} GiB; process "
                                    "limit {:.1f} GiB)",
                                    host_bytes / 1073741824.0,
                                    host_limit / 1073741824.0,
                                    host_pool / 1073741824.0,
                                    process_limit / 1073741824.0)
                      : std::string{});
    if (host_bytes > 0 || _half_error_column) {
      SIRIUS_LOG_WARN("[sirius_physical_vector_join_stream] SIRIUS_VSS_PAIR_ONCE=1 not taken: {}",
                      why_not);
    }
    if (dbg) { std::fprintf(stderr, "[vecjoin-phase] pair-once: off (%s)\n", why_not); }
    return;
  }
  SIRIUS_LOG_INFO(
    "[sirius_physical_vector_join_stream] pair-once: {} blocks; per-row state {:.2f} GiB of host "
    "memory outside the pools",
    _blocks.size(),
    host_bytes / 1073741824.0);
  if (dbg) {
    std::fprintf(stderr,
                 "[vecjoin-phase] pair-once: %zu blocks over %lld rows, each reading the corpus "
                 "from its own first row on; per-row state %.2f GiB on the host\n",
                 _blocks.size(),
                 static_cast<long long>(_right_total_rows),
                 host_bytes / 1073741824.0);
  }
  _pair_once = std::move(state);
}

void sirius_physical_vector_join_stream::plan_probe_blocks_locked()
{
  _blocks.clear();
  _planned_blocks    = 0;
  _widest_block_rows = 0;
  // Lists in host memory cross PCIe in every task, once per sweep, so the probe rows one task
  // searches set how often they are read. Deep100M, 9.6 GB of INT8 lists, 10M probes at 64 probes
  // each on a 24 GB device: one task per ~245k-row probe chunk 86.2 s, ~0.9M-row blocks (a quarter
  // of the device) 62.7 s, 1.25M-row blocks (a third) 59.6 s; lists on the device 53.6 s. Blocks
  // cut and join probe chunks to that size; only top-k answers are split back. A corpus the join
  // scans itself is read by every task too, from wherever the engine left it, the disk tier for
  // one larger than the host pool: SIFT100M from disk, 1M probes, ~5 passes as probe chunks.
  bool const reread = corpus_reread();
  // Clustered lists on the device are read in place, so a task's size costs no re-read there; it
  // sets how many probe rows each (task, cluster) slice carries. Both sweeps pay a fixed cost per
  // slice (a GEMM and a selection, or a seed and its stretches), so pin-chunk tasks spread a large
  // probe side thin: 1M x 1,024-d over 1,024 clusters, sweep 0 ranked on tensor cores took 0.61 s
  // over 9 pin-chunk tasks and 0.23 s over 2 tasks of 500k rows. A probe side of more
  // than one chunk is cut into blocks there too, sized to the room beside the lists (below).
  // SIRIUS_VSS_DEVICE_BLOCKS=0 keeps one task per probe chunk.
  bool const device_lists = _lists != nullptr && _lists->tier == cucascade::memory::Tier::GPU &&
                            _lists->offsets.size() > 2 && _num_left > 1 && [] {
                              auto const* v = std::getenv("SIRIUS_VSS_DEVICE_BLOCKS");
                              return v == nullptr || std::string_view{v} != "0";
                            }();
  // A threshold join holds no [n x k] answer per block, so blocks go where pair tasks do: its pairs
  // then leave as each pair task ends, split by probe chunk, instead of being kept to the block's
  // end.
  bool const pair_tasks = pair_tasks_wanted();
  bool const wanted     = (reread || device_lists) &&
                          (_request.mode != vss::vector_join_mode::threshold || pair_tasks) &&
                          _request.earlier_by.empty() && !_request.probe_scalar && _num_left > 0;
  if (!wanted) { return; }
  auto const k_join = std::max<std::int64_t>(
    1, _right_total_rows > 0 ? std::min<std::int64_t>(_request.k, _right_total_rows) : _request.k);
  // Rows a block takes, and (overlap_rows) those it takes when it also holds its settle's part
  // beside the next block's walk.
  std::int64_t block_rows   = 0;
  std::int64_t overlap_rows = 0;
  bool const overlap        = topk_settle_overlap_possible();
  _topk_overlap_in_plan     = false;
  if (auto const* env = std::getenv("SIRIUS_VSS_PROBE_BLOCK_ROWS")) {
    block_rows = std::max<std::int64_t>(0, std::atoll(env));
  } else if (pair_tasks) {
    block_rows = pair_block_rows();
  } else if (_sirius_ctx != nullptr) {
    auto const spaces =
      _sirius_ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
    if (spaces.empty()) { return; }
    // The estimate is affine in the row count past a million rows; the joined probe matrix is on
    // top of it.
    constexpr std::size_t kA = std::size_t{1} << 20, kB = std::size_t{1} << 21;
    auto const estimate_a = estimate_for_rows(kA, true, true);
    auto const slope      = static_cast<double>(estimate_for_rows(kB, true, true) - estimate_a) / kA;
    auto const per_row =
      slope + (block_rows_on_host() ? 0.0 : static_cast<double>(_request.dim) * sizeof(float));
    auto const fixed = static_cast<double>(estimate_a) - static_cast<double>(kA) * slope;
    // A third of the device, so a few tasks run at once; never less than a whole probe chunk,
    // unless one does not fit in most of the device, which is what makes a small device work.
    // The materialize stage keeps a scanned corpus's output columns on the device from the first
    // block's answer on, outside any task's reservation.
    if (_lists == nullptr && _build_side != nullptr) {
      _answer_columns_bytes =
        answer_columns_bytes(*_build_side, _request.right.output_columns.size(), _right_total_rows);
    }
    auto const device        = std::max(0.0,
                                        static_cast<double>(spaces.front()->get_max_memory()) -
                                          static_cast<double>(_answer_columns_bytes));
    std::size_t widest_chunk = 0;
    for (std::size_t i = 0; i < _num_left; ++i) {
      widest_chunk = std::max(widest_chunk, _probe->chunk_rows(i));
    }
    auto const chunk_need = fixed + per_row * static_cast<double>(widest_chunk);
    // Lists in host memory are read whole by each block, and blocks in flight each read them, so
    // more blocks add PCIe traffic without sharing any: beside host lists a block takes most of
    // what is free on the device (the engine may still run two at once, as its memory history
    // allows). MS MARCO 10M x 1,024-d, 10.2 GB of INT8 lists, 1M probes at 288 probes each, k 10,
    // under a 4 GB pool: one probe chunk a block (25 blocks) 29.7 s, 10 blocks 23.4 s. Only up to
    // k = 100, as measured: past it the candidate buffer outgrows its estimate (k 1,000 ran out
    // of memory in blocks of 100k rows), so those blocks keep the third. The same for the exact
    // join's single list, whose sweep is not what the estimate models (out of memory under 8 GB).
    bool const host_lists = _lists != nullptr && _lists->tier == cucascade::memory::Tier::HOST &&
                            _lists->offsets.size() > 2 && k_join <= 100;
    auto const share =
      host_lists
        ? std::max(device / 3, 0.8 * static_cast<double>(spaces.front()->get_available_memory()))
        : device / 3;
    auto budget = chunk_need <= 0.8 * device ? std::max(share, chunk_need) : 0.8 * device;
    if (_lists == nullptr && _build_side != nullptr) {
      // A scanned corpus is read whole for every block, from disk once it outgrows host memory, and
      // blocks in flight each read it themselves. The rows one read serves set the cost, so one
      // block takes most of the device (113.5M x 1024-d on one NVMe: GPU busy 13 % with ~3 blocks).
      budget = std::max(
        budget,
        std::max(kScannedBlockDeviceShare * device / static_cast<double>(scanned_block_tasks()),
                 chunk_need));
    }
    if (device_lists && !reread) {
      // Beside device lists the room is what is free now (the lists, the pins and the other
      // operators already hold the rest), shared by SIRIUS_VSS_DEVICE_BLOCK_TASKS tasks at once.
      // Default 2 when the FP32 re-score reads device rows: one task's host-side steps (routing
      // edges, slice setup, read-backs) overlap the other's kernels. Default 1 when it reads host
      // memory (a host pin, or FP32 rows kept in host blocks): each row it fetches over PCIe then
      // serves the most probe rows, as host lists' blocks do (10M x 768-d, host pin, 1 thread, p4:
      // 38.9 s at 1 against 46.7 at 2). Only blocks larger than a chunk are worth cutting.
      bool const exact_on_host =
        _lists->exact_vectors || (_lists->exact_pin && _lists->pin != nullptr &&
                                  _lists->pin->tier == cucascade::memory::Tier::HOST);
      auto const* v    = std::getenv("SIRIUS_VSS_DEVICE_BLOCK_TASKS");
      auto const tasks = v != nullptr ? std::max(1.0, std::atof(v)) : (exact_on_host ? 1.0 : 2.0);
      // As the admission cap below counts it: 90 % of the free room, a quarter on top of each
      // task's estimate for the materialize stage, so that `tasks` blocks are admitted together.
      auto const room = 0.9 * static_cast<double>(spaces.front()->get_available_memory());
      budget          = room / (1.25 * tasks);
      if (budget <= chunk_need) { return; }
    }
    auto const rows_within = [&](double extra_fixed, double extra_by_row) {
      auto const rows =
        budget > fixed + extra_fixed
          ? static_cast<std::int64_t>((budget - fixed - extra_fixed) / (per_row + extra_by_row))
          : std::int64_t{0};
      return std::max<std::int64_t>(rows, std::int64_t{1} << 14);
    };
    block_rows = rows_within(0.0, 0.0);
    // A k-NN block that settles beside the next block's walk holds its settle's part while the
    // next block walks: the share then takes one walk and one settle.
    if (overlap) {
      auto const settle_fixed = static_cast<double>(topk_settle_bytes(0, false));
      overlap_rows            = rows_within(
        settle_fixed,
        static_cast<double>(topk_settle_bytes(1, !block_rows_on_host())) - settle_fixed);
    }
    if (device_lists && !reread && block_rows <= static_cast<std::int64_t>(widest_chunk)) {
      return;
    }
  }
  // A threshold block's limit is its routing edges, one column; a top-k block's its answer as
  // well.
  if (overlap_rows == 0) { overlap_rows = block_rows; }
  auto const column_rows = static_cast<std::int64_t>(std::numeric_limits<cudf::size_type>::max());
  for (auto* rows : {&block_rows, &overlap_rows}) {
    if (!pair_tasks) { *rows = std::min<std::int64_t>(*rows, column_rows / k_join); }
    *rows =
      std::min<std::int64_t>(*rows, column_rows / std::max<std::int64_t>(_request.n_probes, 1));
  }
  if (block_rows_on_host()) {
    // The rows live in the host pool. With a disk tier all else there can move out of their way, so
    // they plan on a share of its size; without one nothing there can leave, so on a share of what
    // is free now, the rest of which still has to take what the device spills. Never less than the
    // floor of the budget above: a block that then finds no room keeps its rows on the device.
    if (_sirius_ctx != nullptr) {
      auto& memory      = _sirius_ctx->get_memory_manager();
      auto const hosts  = memory.get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
      bool const spills = !memory.get_memory_spaces_for_tier(cucascade::memory::Tier::DISK).empty();
      if (!hosts.empty()) {
        auto const room =
          spills ? hosts.front()->get_max_memory()
                 : std::min(hosts.front()->get_max_memory(), hosts.front()->get_available_memory());
        auto const rows_in_share = [&](std::size_t blocks) {
          auto const per_task =
            kBlockRowsHostShare * static_cast<double>(room) / static_cast<double>(blocks);
          return std::max(static_cast<std::int64_t>(
                            per_task / (static_cast<double>(_request.dim) * sizeof(float))),
                          std::int64_t{1} << 14);
        };
        block_rows = std::min(block_rows, rows_in_share(scanned_block_tasks()));
        // A block settling beside the next block's walk keeps its rows: one more block's at once.
        overlap_rows = std::min(overlap_rows, rows_in_share(scanned_block_tasks() + 1));
      }
    }
  }
  if (block_rows <= 0) { return; }
  // Blocks of even size, so the last is not a sliver that pays for a whole read of the lists alone.
  std::int64_t total = 0;
  for (std::size_t i = 0; i < _num_left; ++i) {
    total += static_cast<std::int64_t>(_probe->chunk_rows(i));
  }
  if (total == 0) { return; }
  // Settling beside the next walk hides a block's settle behind that walk, and its smaller blocks
  // cost a walk over the corpus each. It is planned where it takes no more blocks, and where the
  // settle reads its FP32 rows from the drive (the table does not fit in the memory left for the
  // page cache) with at most twice the blocks: a settle in memory is short against a walk, so more
  // walks lose, and one that reads the drive is long. Never for one block, which has no next walk.
  auto const blocks_of = [&](std::int64_t rows) { return (total + rows - 1) / rows; };
  auto const blocks_alone   = blocks_of(block_rows);
  auto const blocks_beside = overlap && overlap_rows > 0 ? blocks_of(overlap_rows) : blocks_alone;
  auto const table_bytes   = static_cast<double>(_right_total_rows) *
                           static_cast<double>(_request.dim) * sizeof(float);
  auto const host_free     = overlap ? static_cast<double>(host_memory_available()) : 0.0;
  if (overlap && overlap_rows > 0 &&
      topk_settle_beside_planned(blocks_beside, blocks_alone, table_bytes, host_free)) {
    block_rows            = std::min(block_rows, overlap_rows);
    _topk_overlap_in_plan = true;
  }
  auto const cap      = block_rows;
  auto const n_blocks = (total + block_rows - 1) / block_rows;
  block_rows          = (total + n_blocks - 1) / n_blocks;
  // Where each block starts, as a row of the probe in chunk order. A probe read from its source
  // reads a chunk whole whatever part of it a block takes, so there a block boundary moves to the
  // nearest chunk boundary when that leaves both blocks it separates within the planned size.
  std::vector<std::int64_t> starts(static_cast<std::size_t>(n_blocks) + 1, total);
  for (std::int64_t j = 0; j < n_blocks; ++j) {
    starts[static_cast<std::size_t>(j)] = std::min(total, j * block_rows);
  }
  if (_probe_splits != nullptr && !_request.probe_shares_build) {
    std::vector<std::int64_t> chunk_starts{0};
    for (std::size_t i = 0; i < _num_left; ++i) {
      chunk_starts.push_back(chunk_starts.back() +
                             static_cast<std::int64_t>(_probe->chunk_rows(i)));
    }
    for (std::size_t j = 1; j + 1 < starts.size(); ++j) {
      auto const at   = starts[j];
      auto const next = std::lower_bound(chunk_starts.begin(), chunk_starts.end(), at);
      std::int64_t snap = next != chunk_starts.end() ? *next : total;
      if (next != chunk_starts.begin() && at - *std::prev(next) < snap - at) {
        snap = *std::prev(next);
      }
      if (snap > starts[j - 1] && snap < starts[j + 1] && snap - starts[j - 1] <= cap &&
          starts[j + 1] - snap <= cap) {
        starts[j] = snap;
      }
    }
  }
  std::int64_t widest = 0;
  probe_block current;
  std::size_t next_block = 1;
  std::int64_t row       = 0;
  for (std::size_t i = 0; i < _num_left; ++i) {
    auto const rows = static_cast<std::int64_t>(_probe->chunk_rows(i));
    for (std::int64_t at = 0; at < rows;) {
      auto const take = std::min(rows - at, starts[next_block] - row);
      current.pieces.push_back(probe_piece{i, at, at + take});
      current.rows += take;
      at += take;
      row += take;
      if (row == starts[next_block]) {
        widest = std::max(widest, current.rows);
        _blocks.push_back(std::move(current));
        current = probe_block{};
        ++next_block;
      }
    }
  }
  if (current.rows > 0) {
    widest = std::max(widest, current.rows);
    _blocks.push_back(std::move(current));
  }
  block_rows = widest;
  // Room for the blocks note_block_out_of_memory() cuts off, so no block moves.
  _blocks.reserve(2 * _blocks.size() + 64);
  _planned_blocks    = _blocks.size();
  _widest_block_rows = block_rows;
  if (std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
    std::fprintf(
      stderr,
      "[vecjoin-phase] probe blocks: %zu of up to %lld rows over %zu probe chunks%s%s (%lld "
      "blocks settling beside the next walk, %lld in place; FP32 rows %.1f GiB, %.1f GiB of host "
      "memory free); modeled peak %.2f GiB a block, %.2f GiB kept for the answer's columns\n",
      _blocks.size(),
      static_cast<long long>(block_rows),
      _num_left,
      pair_tasks ? ", in pair tasks" : "",
      !overlap                ? ""
      : _topk_overlap_in_plan ? ", each settling beside the next walk"
      : blocks_beside < 2     ? ", settling in place (one block, no next walk)"
                              : ", settling in place (beside the next walk would take more)",
      static_cast<long long>(blocks_beside),
      static_cast<long long>(blocks_alone),
      table_bytes / 1073741824.0,
      host_free / 1073741824.0,
      static_cast<double>(estimate_for_rows(static_cast<std::size_t>(block_rows))) / 1073741824.0,
      static_cast<double>(_answer_columns_bytes) / 1073741824.0);
    if (block_rows_on_host() && _lists == nullptr && _centroids != nullptr) {
      auto const k_est = static_cast<std::size_t>(std::max<std::int64_t>(
        1,
        _right_total_rows > 0 ? std::min<std::int64_t>(_request.k, _right_total_rows)
                              : _request.k));
      auto const b     = scanned_block_estimate(static_cast<std::size_t>(block_rows), k_est);
      auto const gib   = [](std::size_t v) { return static_cast<double>(v) / 1073741824.0; };
      std::fprintf(stderr,
                   "[vecjoin-phase] block model, GiB: routing %.2f; search %.2f = rows %.2f + "
                   "candidates %.2f + pair-once %.2f + staged chunks %.2f + gathered rows %.2f + "
                   "largest step %.2f; shaping %.2f\n",
                   gib(b.routing),
                   gib(b.search()),
                   gib(b.rows),
                   gib(b.candidates),
                   gib(b.pair_once),
                   gib(b.staged),
                   gib(b.gather),
                   gib(b.transient),
                   gib(b.shaping));
    }
  }
}

bool sirius_physical_vector_join_stream::corpus_reread() const
{
  return (_lists != nullptr && _lists->tier == cucascade::memory::Tier::HOST) ||
         (_lists == nullptr && _build_side != nullptr);
}

bool sirius_physical_vector_join_stream::pair_tasks_wanted() const
{
  if (!(_request.pair_tasks && _request.mode == vss::vector_join_mode::threshold &&
        _request.earlier_by.empty() && !_request.best_only && !_request.probe_scalar &&
        _right_total_rows > 0 && corpus_reread())) {
    return false;
  }
  if (_lists == nullptr) { return true; }
  // Host lists that stay in host memory are cheap to read again, and a pair task per list chunk
  // then costs more than the reads it saves: Deep10M over host lists with 1M probes took 0.67 s in
  // one task per probe chunk, 0.90 s in pair tasks. Lists the host cannot keep come back from disk,
  // which is what pair tasks are for. SIRIUS_VSS_LIST_PAIR_TASKS=1 or 0 decides either way.
  if (auto const* v = std::getenv("SIRIUS_VSS_LIST_PAIR_TASKS")) {
    return std::string_view{v} != "0";
  }
  if (_sirius_ctx == nullptr) { return true; }
  auto const hosts =
    _sirius_ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
  if (hosts.empty()) { return true; }
  auto const bytes = static_cast<double>(_lists->n_rows) * static_cast<double>(_lists->row_bytes());
  return bytes > kListsHostShare * static_cast<double>(hosts.front()->get_max_memory());
}

double sirius_physical_vector_join_stream::pair_block_row_bytes(bool building) const
{
  auto const row    = static_cast<double>(_request.dim) * sizeof(float);
  bool const cosine = _request.metric == "cosine";
  if (_centroids == nullptr) {
    // A cosine block goes on holding only its unit rows.
    return row * (cosine && building ? 2.0 : 1.0);
  }
  auto const probes = static_cast<double>(std::max<std::int64_t>(_request.n_probes, 1));
  // A row's routing edges, sorted (~45 B an edge), then their rows alone; cosine's unit rows;
  // coded lists' probe copy, norms, rounding error and limits.
  auto const edges = probes * (building ? 45.0 : static_cast<double>(sizeof(std::int64_t)));
  auto const coded =
    _lists != nullptr || _half_error_column ? 0.5 * row + 4.0 * sizeof(float) : 0.0;
  return row * (cosine ? 2.0 : 1.0) + edges + coded;
}

std::size_t sirius_physical_vector_join_stream::pair_task_bytes(std::int64_t gathered_rows) const
{
  auto const n        = _max_corpus_chunk_rows;
  auto const row      = static_cast<std::size_t>(_request.dim) * sizeof(float);
  auto const prepared = static_cast<std::size_t>(_request.dim + 4) * sizeof(float);
  auto const gathered = static_cast<std::size_t>(std::max<std::int64_t>(gathered_rows, 0));
  // Unexpanded distances go through cuVS's tiles, a block of distances and of kept indices; the
  // rest through the GEMM's one score tile, with both sides prepared.
  auto const cells = std::min(std::size_t{512} * n, std::size_t{1} << 27);
  auto const cuvs  = cells * (sizeof(float) + sizeof(std::int64_t));
  auto const gemm  = vss::gemm_search_tile_bytes() + n * prepared + gathered * prepared;
  // The chunk, a chunk's unit rows under cosine, its gathered queries, the first edges, and on
  // coded lists the buffer the filter's pairs wait in. A chunk of half-rounded rows is also
  // widened, with its norms and rounding errors, and its flush holds each pair's verdict and the
  // pairs taken out (half_radius_flush()).
  std::size_t const edges   = (std::size_t{1} << 20) * (2 * sizeof(std::int64_t) + sizeof(float));
  std::size_t const waiting =
    _lists != nullptr    ? (std::size_t{1} << 22) * 16
    : _half_error_column ? (std::size_t{1} << 22) * 16 +
                             static_cast<std::size_t>(kHalfRadiusFlushPiece) * 41 + n * (row + 8)
                         : 0;
  // A threshold pair task over half-rounded rows settles its full logs beside the walk
  // (settle_off_walk_enabled()), in buffers of its own: a piece's corpus rows, under carried
  // routing its probe rows too, and its pairs' arrays.
  std::size_t settle = 0;
  if (_half_error_column && _request.mode == vss::vector_join_mode::threshold && settle_off_walk_enabled()) {
    auto const piece_rows  = std::max<std::size_t>(1, (std::size_t{128} << 20) / row);
    auto const piece_pairs = std::max(piece_rows, std::size_t{1} << 20);
    settle = piece_rows * row * (_route_column ? 2 : 1) +
             piece_pairs * (sizeof(std::int32_t) + sizeof(std::int64_t) + sizeof(float));
  }
  // A clustered block's pair task stages the chunks after the one it searches only into memory no
  // task holds (room_to_read_ahead()), so its own room is for one chunk.
  return _max_chunk_bytes + (_request.metric == "cosine" ? n * row : 0) + gathered * row +
         std::max(cuvs, gemm) + edges + waiting + settle;
}

std::int64_t sirius_physical_vector_join_stream::pair_block_rows()
{
  if (_sirius_ctx == nullptr) { return 0; }
  auto const spaces =
    _sirius_ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
  if (spaces.empty()) { return 0; }
  auto const device        = static_cast<double>(spaces.front()->get_max_memory());
  std::size_t widest_chunk = 0;
  for (std::size_t i = 0; i < _num_left; ++i) {
    widest_chunk = std::max(widest_chunk, _probe->chunk_rows(i));
  }
  auto const widest = static_cast<double>(widest_chunk);
  // A block over a re-read corpus takes most of the device, for the reason a top-k block does. Out
  // of its share come its pair tasks' working memory and room for the pairs they hold: a task goes
  // on past that only until its next search would not fit. What materialize concatenates once,
  // the corpus's output columns, is about 8 B a row a column.
  auto const share = kScannedBlockDeviceShare * device / static_cast<double>(scanned_block_tasks());
  auto const scratch = static_cast<double>(pair_task_bytes(
    std::min(static_cast<std::int64_t>(widest_chunk), pair_call_rows(_request.dim))));
  auto const holding  = pair_block_row_bytes(false);
  auto const building = pair_block_row_bytes(true);
  // One pair task of a block at a time: its read-ahead overlaps its reads with its kernels, and
  // room for a second task would come out of the block's rows, each block reading the whole corpus
  // again.
  auto const fixed = scratch + device / 8 +
                     static_cast<double>(_right_total_rows) * sizeof(std::int64_t) *
                       static_cast<double>(_request.right.output_columns.size());
  auto rows = share > fixed ? std::min((share - fixed) / holding, share / building) : 0.0;
  // Never less than a whole probe chunk, unless one does not fit in the share at all.
  if (rows < widest) {
    rows = widest * building + scratch <= share
             ? widest
             : std::max(rows, static_cast<double>(std::int64_t{1} << 14));
  }
  return static_cast<std::int64_t>(rows);
}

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

void sirius_physical_vector_join_stream::report_half_host_bytes()
{
  std::size_t spares_held = 0;
  {
    std::lock_guard<std::mutex> const lock(_half_log_mutex);
    spares_held = _half_log_spare.size();
    _half_log_spare.clear();
    _settle_pinned_spare.clear();
    _half_host.spares_bytes = 0;
  }
  auto& h = _half_host;
  if (h.log_largest == 0 && h.pinned_peak == 0) { return; }
  constexpr double mib = 1048576.0;
  std::size_t layout_held = 0, layout_cap = 0;
  if (_half_table != nullptr) {
    layout_held = _half_table->layout_bytes();
    layout_cap  = _half_table->layout_cap();
  }
  auto const line = std::format(
    "host memory outside the pools: contender log up to {:.1f} MiB a block; spare logs up to {} "
    "({} at the end), {:.1f} MiB at most (SIRIUS_VSS_HALF_LOG_SPARES={}); crowded settle up to "
    "{:.1f} MiB; pinned settle staging {} x {:.1f} MiB at most; table layout cache {:.1f} MiB of "
    "a {:.1f} MiB cap",
    static_cast<double>(h.log_largest.load()) / mib,
    h.spares_peak_count.load(),
    spares_held,
    static_cast<double>(h.spares_peak.load()) / mib,
    vss::switch_value("SIRIUS_VSS_HALF_LOG_SPARES") != nullptr
      ? vss::switch_value("SIRIUS_VSS_HALF_LOG_SPARES")
      : "unset",
    static_cast<double>(h.crowded_peak.load()) / mib,
    h.pinned_peak.load(),
    static_cast<double>(h.pinned_each.load()) / mib,
    static_cast<double>(layout_held) / mib,
    static_cast<double>(layout_cap) / mib);
  SIRIUS_LOG_INFO("[vector_join] {}", line);
  if (std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
    std::fprintf(stderr, "[vecjoin-host] %s\n", line.c_str());
  }
  h.log_largest       = 0;
  h.spares_peak       = 0;
  h.spares_peak_count = 0;
  h.crowded_peak      = 0;
  h.pinned_peak       = 0;
}

void sirius_physical_vector_join_stream::on_finalize_operator()
{
  {
    std::shared_ptr<probe_prefetch> pf;
    {
      std::lock_guard<std::mutex> lg(_probe_prefetch_mutex);
      pf = std::move(_probe_prefetch);
    }
  }
  std::lock_guard<std::mutex> lg(_op_mutex);
  _index_join.reset();
  _host_pair_blocks.release();
  auto drain = [](cucascade::shared_data_repository* repo) {
    if (repo == nullptr) { return; }
    for (std::size_t p = 0; p < repo->num_partitions(); ++p) {
      for (auto const id : repo->get_batch_ids(p)) {
        std::ignore = repo->pop_data_batch_by_id(id, p);
      }
    }
  };
  // The lists outlive the query in the session's index cache; only this query's references go.
  drain(_lists_repo);
  _lists_repo = nullptr;
  if (_host_rows_repo != nullptr && _sirius_ctx != nullptr) {
    _sirius_ctx->record_vector_join_host_left(_host_rows_repo->total_size());
  }
  drain(_host_rows_repo);
  drain(_probe_columns);
  _probe_columns = nullptr;
  // The FP32 rows kept beside a half-precision corpus are this query's alone.
  _exact_rows.reset();
  if (_half_side) { drain(_half_side->repo()); }
  if (_host_rows_repo != nullptr && _sirius_ctx != nullptr &&
      std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
    auto const stats = _sirius_ctx->get_vector_join_host_rows_stats();
    std::fprintf(stderr,
                 "[vecjoin-phase] block rows this session: %llu batches, %llu restored from disk, "
                 "%llu blocks on the device\n",
                 static_cast<unsigned long long>(stats.batches_made),
                 static_cast<unsigned long long>(stats.batches_restored),
                 static_cast<unsigned long long>(stats.blocks_on_device));
  }
  _host_rows_repo = nullptr;
  _pair_states.clear();
  _pair_once.reset();
  report_half_host_bytes();
  std::lock_guard<std::mutex> const account_lock(_account.mutex);
  if (_account.any) {
    auto const span =
      std::chrono::duration<double>(_account.last_end - _account.first_start).count();
    if (vector_join_account::enabled()) {
      std::fprintf(stderr,
                 "[vecjoin-account] join: tasks %llu, threw %llu (%.3f s), span %.3f s, between "
                 "tasks %.3f s:%s\n",
                 static_cast<unsigned long long>(_account.tasks),
                 static_cast<unsigned long long>(_account.threw),
                 _account.threw_seconds,
                 span,
                   span - _account.sum.wall,
                   _account.sum.fields().c_str());
    }
    _account.sum           = vector_join_account{};
    _account.tasks         = 0;
    _account.threw         = 0;
    _account.threw_seconds = 0;
    _account.any           = false;
  }
  if (_sirius_ctx != nullptr && std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
    auto const stats = _sirius_ctx->get_vector_join_pair_stats();
    std::fprintf(
      stderr,
      "[vecjoin-phase] corpus reads this session: %llu chunks staged, %llu of them "
      "moved to the device, %.3f GiB, %llu staged ahead (%llu read from disk); pair tasks: %llu "
      "blocks built, %llu attempts, %llu finished, %llu cut short\n",
      static_cast<unsigned long long>(stats.corpus_stages),
      static_cast<unsigned long long>(stats.corpus_moved),
      static_cast<double>(stats.corpus_bytes_moved) / 1073741824.0,
      static_cast<unsigned long long>(stats.corpus_staged_ahead),
      static_cast<unsigned long long>(stats.corpus_read_ahead),
      static_cast<unsigned long long>(stats.blocks_built),
      static_cast<unsigned long long>(stats.pair_attempts),
      static_cast<unsigned long long>(stats.pairs_finished),
      static_cast<unsigned long long>(stats.pairs_cut_short));
  }
  _corpus_key.reset();
  _layout_key.reset();
  _layout_key_host    = {};
  _probe_row_base     = {};
  _earlier_keys_built = false;
  // The probe and corpus batches were only ever borrowed by id (every probe task reads the same
  // corpus); the materialize stage holds its own references to the probe batches it still needs.
  for (auto const* name : {"default", "build"}) {
    if (auto* port = try_get_port(name); port != nullptr) { drain(port->repo); }
  }
}

//===----------------------------------------------------------------------===//
// Source / scheduling interface
//===----------------------------------------------------------------------===//
std::optional<task_creation_hint> sirius_physical_vector_join_stream::get_next_task_hint()
{
  std::lock_guard<std::mutex> lg(_op_mutex);
  // Before the corpus is complete the base rule names the build pipeline as the producer to
  // wait on; the per-probe-chunk schedule below only starts once it says READY.
  if (!build_side_ready_locked()) { return sirius_physical_operator::get_next_task_hint(); }
  ensure_initialized_locked();
  if (_init_error) {
    if (_init_error_task_issued) { return std::nullopt; }
    return task_creation_hint{TaskCreationHint::READY, this};
  }
  if (_pair_schedule) {
    // A task's release re-arms this operator, so nothing waits here that a running task will not
    // wake: a build about to publish, a block's last pair, or a free place under the cap.
    std::lock_guard<std::mutex> admission_lock(_admission->mutex);
    if (_admission->in_flight >= _admission->limit || !_pair_schedule->peek()) {
      return std::nullopt;
    }
    return task_creation_hint{TaskCreationHint::READY, this};
  }
  if (num_tasks() == 0 || _next_left >= num_tasks()) { return std::nullopt; }
  if (_admission->capped()) {
    // At the cap, a task's release re-arms this operator.
    std::lock_guard<std::mutex> admission_lock(_admission->mutex);
    if (_admission->in_flight >= _admission->limit) { return std::nullopt; }
    return task_creation_hint{TaskCreationHint::READY, this};
  }
  if (_hint_returned) { return std::nullopt; }
  _hint_returned = true;
  return task_creation_hint{TaskCreationHint::READY, this};
}

bool sirius_physical_vector_join_stream::all_ports_empty()
{
  std::lock_guard<std::mutex> lg(_op_mutex);
  // Work is still to come, it just cannot be scheduled yet.
  if (!build_side_ready_locked()) { return false; }
  ensure_initialized_locked();
  // Not empty until the task carrying the error has failed the query.
  if (_init_error) { return false; }
  if (_pair_schedule) { return _pair_schedule->exhausted(); }
  return _next_left >= num_tasks();
}

std::unique_ptr<operator_data> sirius_physical_vector_join_stream::get_next_task_input_data()
{
  std::lock_guard<std::mutex> lg(_op_mutex);
  if (!build_side_ready_locked()) { return nullptr; }
  ensure_initialized_locked();
  if (_init_error) {
    if (_init_error_task_issued) { return nullptr; }
    _init_error_task_issued = true;
    return std::make_unique<vector_join_stream_input>(0, 0);
  }
  if (_pair_schedule) { return next_pair_step_locked(); }
  if (_next_left >= num_tasks()) { return nullptr; }

  // The probe batch is deliberately NOT carried in the task input as a pipelineable batch: a
  // queued task subscribes to its batches, which removes them from the repository spill tier, and
  // under device pressure (10M self-join through every list) every task then waits for memory
  // that only those batches could free. Left idle in the port, the engine evicts them and the
  // chunk source stages each one back when its task runs.
  std::shared_ptr<void> ticket;
  if (_admission->capped()) {
    {
      std::lock_guard<std::mutex> admission_lock(_admission->mutex);
      if (_admission->in_flight >= _admission->limit) { return nullptr; }
      ++_admission->in_flight;
    }
    ticket = std::make_shared<admission_ticket>(_admission);
  }
  auto const task = _next_left++;
  std::unique_ptr<vector_join_stream_input> input;
  if (_blocks.empty()) {
    input = std::make_unique<vector_join_stream_input>(task, per_left_batch_estimate(task));
  } else {
    auto const& block = _blocks[task];
    input             = std::make_unique<vector_join_stream_input>(
      block.pieces.front().chunk, estimate_for_rows(static_cast<std::size_t>(block.rows)), task);
  }
  input->set_ticket(std::move(ticket));
  return input;
}

//===----------------------------------------------------------------------===//
// Execution
//===----------------------------------------------------------------------===//
void sirius_physical_vector_join_stream::ensure_cluster_index(
  ::cucascade::memory::memory_space& space,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  std::lock_guard<std::mutex> const lock(_op_mutex);
  if (_cluster_index_built) { return; }

  _n_clusters = static_cast<std::int64_t>(
    vss::list_column_as_dataset_view(_centroids->view(), _request.dim).extent(0));

  // Lists carry their order on the host already: list c is one range of layout rows, and a
  // chunk is a fixed range of them, so the runs are the overlaps of the two.
  if (_lists != nullptr) {
    if (_lists->n_clusters != _n_clusters) {
      throw std::runtime_error("[sirius_physical_vector_join_stream] lists hold " +
                               std::to_string(_lists->n_clusters) + " clusters but clustering '" +
                               _request.clustering + "' has " + std::to_string(_n_clusters));
    }
    auto const n_chunks = static_cast<std::size_t>(_lists->num_chunks());
    _cluster_rows.assign(static_cast<std::size_t>(_n_clusters), 0);
    _chunk_cluster_runs.assign(n_chunks, {});
    _chunk_row_base.assign(n_chunks, 0);
    for (std::size_t j = 0; j < n_chunks; ++j) {
      _chunk_row_base[j] = static_cast<std::int64_t>(j) * _lists->chunk_rows;
    }
    for (std::int64_t c = 0; c < _n_clusters; ++c) {
      auto const lo                              = _lists->offsets[static_cast<std::size_t>(c)];
      auto const hi                              = _lists->offsets[static_cast<std::size_t>(c) + 1];
      _cluster_rows[static_cast<std::size_t>(c)] = hi - lo;
      for (auto r = lo; r < hi;) {
        auto const j    = r / _lists->chunk_rows;
        auto const base = _chunk_row_base[static_cast<std::size_t>(j)];
        auto const end  = std::min(hi, base + _lists->chunk_rows);
        _chunk_cluster_runs[static_cast<std::size_t>(j)].push_back(
          chunk_cluster_run{static_cast<std::int32_t>(c), r - base, end - base});
        r = end;
      }
    }
    _cluster_index_built = true;
    return;
  }

  // The labels come from wherever the vectors come from, and chunk for chunk: a label's meaning
  // is its position in the corpus row order, so reading them from a second source -- a pin
  // behind a build-phase scan, say -- would be reading a different row order.
  std::unique_ptr<vector_chunk_source> build_labels;
  std::shared_ptr<const scan_manager::pinned_entry> pin;
  if (_build_side) {
    // The plan generator projects the corpus scan as [vector, emitted columns..., cluster id],
    // so the cluster column's position is arithmetic rather than a name lookup -- the same
    // arrangement that puts the vector column at 0. A `dim` of 1 gives the source a four-byte
    // row width, which is what one INT32 label per row occupies.
    // With the context, like the corpus source: a label batch the engine took to disk comes
    // back through the host space.
    build_labels =
      make_materialized_chunk_source(*_build_side,
                                     /*column_index=*/1 + _request.right.output_columns.size(),
                                     /*dim=*/1,
                                     batch_telemetry(),
                                     _sirius_ctx);
  } else {
    pin = _scan_manager->find_pinned_entry_for_duckdb_table(_request.right.catalog,
                                                            _request.right.schema,
                                                            _request.right.table,
                                                            _request.right.table_identity);
    if (pin == nullptr) {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] clustering needs the corpus table '" +
        _request.right.table + "' pinned");
    }
  }

  // A corpus stored in half precision beside its FP32 rows: each row's rounding error is read
  // here once, four bytes a row, so no pass over the corpus reads the errors again.
  std::unique_ptr<vector_chunk_source> build_errors;
  if (_build_side && _half_error_column) {
    build_errors = make_materialized_chunk_source(
      *_build_side, *_half_error_column, /*dim=*/1, batch_telemetry(), _sirius_ctx);
    _half_row_error.clear();
    _half_chunk_error.assign(_corpus->num_chunks(), 0.f);
  }
  // And where each row's FP32 row is, when those are kept beside the corpus: eight bytes a row.
  std::unique_ptr<vector_chunk_source> build_positions;
  if (_build_side && _half_position_column) {
    build_positions = make_materialized_chunk_source(
      *_build_side, *_half_position_column, /*dim=*/2, batch_telemetry(), _sirius_ctx);
    _half_row_source.clear();
  }

  // And each row's routing, when the rows carry it: probes ids a row, two bytes each up to
  // 65,536 clusters.
  std::unique_ptr<vector_chunk_source> build_routes;
  if (_build_side && _route_column) {
    build_routes = make_materialized_chunk_source(
      *_build_side, *_route_column, _route_probes, batch_telemetry(), _sirius_ctx);
    _carried_route16.clear();
    _carried_route32.clear();
  }

  auto const n_chunks = build_labels
                          ? build_labels->num_chunks()
                          : vss::pinned_column_chunk_count(*pin, _request.build_cluster_column);
  if (n_chunks != _corpus->num_chunks()) {
    throw std::runtime_error(
      "[sirius_physical_vector_join_stream] cluster column '" + _request.build_cluster_column +
      "' has " + std::to_string(n_chunks) + " chunks but the vector column has " +
      std::to_string(_corpus->num_chunks()) + "; both must come from the same corpus");
  }

  _cluster_rows.assign(static_cast<std::size_t>(_n_clusters), 0);
  _chunk_cluster_runs.clear();
  _chunk_cluster_runs.resize(n_chunks);
  _chunk_row_base.assign(n_chunks, 0);

  // The cluster column is read to the host one chunk at a time: it is one INT32 per corpus
  // row, so even a 100M-row corpus is 400 MB, and having it host-side turns slice lookup into
  // arithmetic instead of a device round-trip on every probe run. Read per chunk rather than
  // flattened because a slice is only searchable once its own chunk is staged, so what the
  // fold needs is chunk-local rows -- a corpus row index would have to be undone again.
  std::vector<std::int32_t> labels;
  std::int64_t row_base = 0;
  for (std::size_t j = 0; j < n_chunks; ++j) {
    _chunk_row_base[j] = row_base;

    // Both staged chunks are declared here so whichever one holds the labels outlives the copy.
    staged_vector_chunk staged_build;
    vss::staged_pinned_chunk staged_pin;
    cudf::column_view labels_view;
    if (build_labels) {
      staged_build = stage_for_fold(*build_labels, j, space, stream, stream);
      labels_view  = staged_build.view;
    } else {
      staged_pin = vss::stage_pinned_column_chunk(
        *pin, _request.build_cluster_column, j, space, stream, batch_telemetry());
      labels_view = staged_pin.view;
    }
    // A pin may store the ids narrowed (compressed materialization keeps the narrowest integer
    // type that holds them), so any integer width is widened back rather than refused.
    std::unique_ptr<cudf::column> widened_labels;
    if (labels_view.type().id() != cudf::type_id::INT32) {
      if (!cudf::is_integral(labels_view.type())) {
        throw std::runtime_error("[sirius_physical_vector_join_stream] cluster column '" +
                                 _request.build_cluster_column +
                                 "' must be an integer; sirius_kmeans_assign emits cluster_id "
                                 "as INTEGER");
      }
      widened_labels = cudf::cast(labels_view,
                                  cudf::data_type{cudf::type_id::INT32},
                                  stream,
                                  cudf::get_current_device_resource_ref());
      labels_view    = widened_labels->view();
    }
    auto const rows = static_cast<std::size_t>(labels_view.size());
    if (rows == 0) { continue; }

    labels.resize(rows);
    CUDF_CUDA_TRY(cudaMemcpyAsync(labels.data(),
                                  labels_view.data<std::int32_t>(),
                                  rows * sizeof(std::int32_t),
                                  cudaMemcpyDeviceToHost,
                                  stream.get()));
    stream.sync();
    row_base += static_cast<std::int64_t>(rows);

    if (build_errors) {
      auto const staged_errors = stage_for_fold(*build_errors, j, space, stream, stream);
      if (staged_errors.view.type().id() != cudf::type_id::FLOAT32 ||
          static_cast<std::size_t>(staged_errors.view.size()) != rows) {
        throw std::runtime_error("[sirius_physical_vector_join_stream] corpus batch " +
                                 std::to_string(j) +
                                 " does not carry its rows' half-precision rounding errors");
      }
      auto const before = _half_row_error.size();
      _half_row_error.resize(before + rows);
      CUDF_CUDA_TRY(cudaMemcpyAsync(_half_row_error.data() + before,
                                    staged_errors.view.data<float>(),
                                    rows * sizeof(float),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      stream.sync();
      // An error that is not a number (a value outside half's range) is no bound: infinite.
      float largest = 0.f;
      for (auto i = before; i < _half_row_error.size(); ++i) {
        auto& error = _half_row_error[i];
        if (!(error >= 0.f)) { error = std::numeric_limits<float>::infinity(); }
        largest = std::max(largest, error);
      }
      _half_chunk_error[j] = largest;
    }
    if (build_positions) {
      auto const staged_positions = stage_for_fold(*build_positions, j, space, stream, stream);
      if (staged_positions.view.type().id() != cudf::type_id::INT64 ||
          static_cast<std::size_t>(staged_positions.view.size()) != rows) {
        throw std::runtime_error("[sirius_physical_vector_join_stream] corpus batch " +
                                 std::to_string(j) +
                                 " does not carry where its rows' FP32 copies are");
      }
      auto const before = _half_row_source.size();
      _half_row_source.resize(before + rows);
      CUDF_CUDA_TRY(cudaMemcpyAsync(_half_row_source.data() + before,
                                    staged_positions.view.data<std::int64_t>(),
                                    rows * sizeof(std::int64_t),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      stream.sync();
    }
    if (build_routes) {
      auto const staged_routes = stage_for_fold(*build_routes, j, space, stream, stream);
      auto const view          = vss::list_column_as_dataset_view(staged_routes.view, _route_probes);
      if (static_cast<std::size_t>(view.extent(0)) != rows) {
        throw std::runtime_error("[sirius_physical_vector_join_stream] corpus batch " +
                                 std::to_string(j) + " does not carry its rows' routing");
      }
      std::vector<float> ids(rows * static_cast<std::size_t>(_route_probes));
      CUDF_CUDA_TRY(cudaMemcpyAsync(
        ids.data(), view.data_handle(), ids.size() * sizeof(float), cudaMemcpyDeviceToHost, stream.get()));
      stream.sync();
      bool const narrow = _n_clusters <= 65536;
      for (auto const f : ids) {
        auto const c = static_cast<std::int64_t>(f);
        if (!(f >= 0.f) || static_cast<float>(c) != f || c >= _n_clusters) {
          throw std::runtime_error("[sirius_physical_vector_join_stream] corpus batch " +
                                   std::to_string(j) + " routes a row to cluster " +
                                   std::to_string(f));
        }
        if (narrow) {
          _carried_route16.push_back(static_cast<std::uint16_t>(c));
        } else {
          _carried_route32.push_back(static_cast<std::int32_t>(c));
        }
      }
    }

    // A chunk is read as runs of one cluster each, and a cluster may come as several runs --
    // within a chunk as across chunks, since a slice carries its own chunk and nothing reads
    // across a run. A build phase's batches are ordered spans of an ORDER BY, but the stage that
    // coalesces them into chunks joins spans in the order they finish, so a chunk can be two
    // sorted runs back to back. Only a corpus never put in cluster order is refused: its runs
    // are a few rows long, and the search would visit it a few rows at a time.
    auto const runs_before = _chunk_cluster_runs[j].size();
    std::size_t start      = 0;
    for (std::size_t i = 1; i <= rows; ++i) {
      if (i < rows && labels[i] == labels[start]) { continue; }
      auto const c = labels[start];
      if (c < 0 || c >= _n_clusters) {
        throw std::runtime_error("[sirius_physical_vector_join_stream] cluster column '" +
                                 _request.build_cluster_column + "' holds id " + std::to_string(c) +
                                 ", outside the clustering's " + std::to_string(_n_clusters) +
                                 " clusters");
      }
      auto& runs = _chunk_cluster_runs[j];
      runs.push_back(
        chunk_cluster_run{c, static_cast<std::int64_t>(start), static_cast<std::int64_t>(i)});
      _cluster_rows[static_cast<std::size_t>(c)] += static_cast<std::int64_t>(i - start);
      start = i;
    }
    auto const chunk_runs = _chunk_cluster_runs[j].size() - runs_before;
    if (chunk_runs > 1024 && rows < 8 * chunk_runs) {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] corpus chunk " + std::to_string(j) +
        " is not stored in cluster order: " + std::to_string(chunk_runs) + " runs over " +
        std::to_string(rows) + " rows. Materialize the corpus with ORDER BY " +
        _request.build_cluster_column);
    }
  }
  if (row_base == 0) {
    throw std::runtime_error("[sirius_physical_vector_join_stream] cluster column '" +
                             _request.build_cluster_column + "' is empty");
  }
  // Only on the pinned path: there _right_total_rows is the pin's own count and exact, while on
  // the build path it is summed from per-batch sizes that a spilled batch reports in bytes, so a
  // mismatch there would mean the estimate is loose rather than that the labels are wrong.
  if (pin != nullptr && row_base != _right_total_rows) {
    throw std::runtime_error("[sirius_physical_vector_join_stream] cluster column has " +
                             std::to_string(row_base) + " rows but the corpus has " +
                             std::to_string(_right_total_rows) +
                             "; both must come from the same pin");
  }

  _cluster_index_built = true;

  if (build_errors && std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
    std::size_t inexact = 0;
    float largest       = 0.f;
    for (auto const error : _half_row_error) {
      inexact += error > 0.f ? 1 : 0;
      largest = std::max(largest, error);
    }
    std::fprintf(stderr,
                 "[vecjoin-phase] half-stored corpus: %zu of %zu rows differ from their half "
                 "copy, by at most %.6g\n",
                 inexact,
                 _half_row_error.size(),
                 static_cast<double>(largest));
  }

  if (std::getenv("SIRIUS_VECTOR_JOIN_PRUNE_DEBUG") != nullptr) {
    std::size_t empty = 0;
    std::size_t runs  = 0;
    for (auto const rows : _cluster_rows) {
      if (rows == 0) { ++empty; }
    }
    for (auto const& per_chunk : _chunk_cluster_runs) {
      runs += per_chunk.size();
    }
    // The clustering is session state and cuvs::cluster::kmeans::fit is not bit-stable across
    // processes -- roughly one session in six converges to a different centroid set. The probe
    // side is assigned from those centroids at join time, so two approximate runs are only
    // comparable when this hash agrees; without it a re-fit reads as a result regression.
    std::uint64_t centroid_hash = 1469598103934665603ull;
    {
      auto const nvals =
        static_cast<std::size_t>(_n_clusters) * static_cast<std::size_t>(_request.dim);
      std::vector<float> host_centroids(nvals);
      auto const values = _centroids->view().child(cudf::lists_column_view::child_column_index);
      CUDF_CUDA_TRY(cudaMemcpyAsync(host_centroids.data(),
                                    values.data<float>(),
                                    nvals * sizeof(float),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      stream.sync();
      for (auto const value : host_centroids) {
        std::uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        centroid_hash = (centroid_hash ^ bits) * 1099511628211ull;
      }
    }
    std::fprintf(
      stderr, "[vecjoin] centroids=%016llx\n", static_cast<unsigned long long>(centroid_hash));
    std::fprintf(stderr,
                 "[vecjoin] cluster index: %ld clusters over %ld rows in %zu chunks, %zu runs, "
                 "%zu empty\n",
                 static_cast<long>(_n_clusters),
                 static_cast<long>(row_base),
                 n_chunks,
                 runs,
                 empty);
  }
}

void sirius_physical_vector_join_stream::ensure_earlier_keys(
  ::cucascade::memory::memory_space& space,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  std::lock_guard<std::mutex> const lock(_op_mutex);
  if (_earlier_keys_built) { return; }
  if (_right_pin == nullptr || _left_pin == nullptr) {
    throw std::runtime_error(
      "[sirius_physical_vector_join_stream] earlier_by needs both tables pinned");
  }
  auto const bytes = static_cast<std::size_t>(_right_total_rows) * sizeof(std::int64_t);
  // Every task of the query reads them, so they are allocated the way the lists are: on the
  // default stream, outside any one task's.
  auto const persistent    = cudf::get_default_stream();
  auto const persistent_mr = space.get_default_allocator();
  // Row positions are their own keys: nothing is read, and over lists the row map is the keys.
  // A probe task only has to know where its chunk starts, from the chunks' own row counts (the
  // chunk source's are estimates from byte sizes, good for a reservation and not for an order).
  std::unique_ptr<rmm::device_buffer> keys;
  if (_request.key_is_rowid) {
    std::vector<std::int64_t> base{0};
    if (_left_pin->tier == cucascade::memory::Tier::HOST) {
      for (auto const& chunk : _left_pin->host_chunks) {
        auto const& columns = uncompressed_host_chunk(*chunk).get_host_table()->columns;
        base.push_back(base.back() + (columns.empty() ? 0 : columns.front().num_rows));
      }
    } else {
      for (auto const& view :
           vss::pinned_column_chunk_views(*_left_pin, _request.left.column, space)) {
        base.push_back(base.back() + view.size());
      }
    }
    _probe_row_base = std::move(base);
  } else {
    auto const& name    = _request.earlier_by;
    auto const n_chunks = vss::pinned_column_chunk_count(*_right_pin, name);
    keys                = std::make_unique<rmm::device_buffer>(bytes, persistent, persistent_mr);
    std::int64_t row    = 0;
    for (std::size_t j = 0; j < n_chunks; ++j) {
      auto const staged =
        vss::stage_pinned_column_chunk(*_right_pin, name, j, space, stream, batch_telemetry());
      auto const rows = static_cast<std::int64_t>(staged.view.size());
      if (row + rows > _right_total_rows) { break; }
      copy_earlier_keys(
        staged.view, static_cast<std::int64_t*>(keys->data()) + row, name, stream, mr);
      row += rows;
    }
    if (row != _right_total_rows) {
      throw std::runtime_error("[sirius_physical_vector_join_stream] earlier_by column '" + name +
                               "' does not hold the corpus's " + std::to_string(_right_total_rows) +
                               " rows");
    }
  }
  if (_lists != nullptr) {
    std::unique_ptr<rmm::device_buffer> layout;
    void const* layout_keys = _lists->row_ids->data();
    if (keys) {
      layout = std::make_unique<rmm::device_buffer>(bytes, persistent, persistent_mr);
      vss::gather_bytes(keys->data(),
                        sizeof(std::int64_t),
                        static_cast<std::int64_t const*>(_lists->row_ids->data()),
                        _right_total_rows,
                        layout->data(),
                        stream);
      layout_keys = layout->data();
    }
    // Lists keep the pin's row order, so a corpus stored in key order has ascending keys within
    // each list, and row positions always do. Checked rather than assumed: the cut it allows
    // would drop pairs otherwise.
    std::vector<std::int64_t> host(static_cast<std::size_t>(_right_total_rows));
    CUDF_CUDA_TRY(
      cudaMemcpyAsync(host.data(), layout_keys, bytes, cudaMemcpyDefault, stream.get()));
    stream.sync();
    bool ascending = true;
    for (std::size_t c = 0; ascending && c + 1 < _lists->offsets.size(); ++c) {
      auto const first = host.begin() + _lists->offsets[c];
      auto const last  = host.begin() + _lists->offsets[c + 1];
      ascending        = std::is_sorted(first, last);
    }
    if (ascending) { _layout_key_host = std::move(host); }
    _layout_key = std::move(layout);
  }
  _corpus_key         = std::move(keys);
  _earlier_keys_built = true;
}

//===----------------------------------------------------------------------===//
// A threshold join's pairs
//===----------------------------------------------------------------------===//
/// What one task has found of a threshold join's answer: pairs on the device, and pieces moved to
/// host memory. Nothing here outlives the task that found them unless the task's output carries it.
struct sirius_physical_vector_join_stream::found_pairs {
  std::vector<std::unique_ptr<cudf::column>> left, neighbors, distances;
  std::vector<std::shared_ptr<::cucascade::data_batch>> offloaded;
  /// Under pair tasks, each offloaded piece's probe chunk.
  std::vector<std::size_t> offloaded_chunks;
  std::int64_t held{0};
  std::int64_t total{0};
};

//===----------------------------------------------------------------------===//
// A probe block's state
//===----------------------------------------------------------------------===//
/// What a task keeps of its probe rows from their load to the answer: the rows themselves, what
/// the answer accumulates, and, while the corpus is searched, @ref search_state. Holds data only:
/// nothing here names a stream, so what operates on it says which stream it runs on.
struct sirius_physical_vector_join_stream::block_state {
  /// Whether the candidate buffer grew past its first size, into room the block's model does not
  /// hold (replay_slice()).
  bool candidates_grown{false};
  /// What a walk over corpus chunks changes as it goes: the pairs it holds and what it did.
  struct search_run {
    explicit search_run(host_pair_block_pool& pool) : host_pairs(pool) {}

    // The candidate buffer, and the pairs waiting beyond it.
    std::optional<vss::bound_candidates> candidates;
    std::int64_t pending{0};
    std::optional<rmm::device_uvector<float>> gap_limit;
    /// Moved pairs back in the buffer: already counted as passed.
    std::int64_t pairs_back{0};
    std::vector<std::int32_t> host_row_slot;
    /// Pinned, where the re-score gathers host probe rows: their copy to the device then starts
    /// from here instead of going through the driver's own staging a piece at a time.
    struct pinned_rows {
      float* data{nullptr};
      pinned_rows() = default;
      pinned_rows(pinned_rows const&)            = delete;
      pinned_rows& operator=(pinned_rows const&) = delete;
      ~pinned_rows()
      {
        if (data != nullptr) { cudaFreeHost(data); }
      }
    };
    pinned_rows rescore_rows;
    /// Two pinned buffers a slice's queries are gathered into in turn, so the gather of one slice
    /// runs while the copy of the last one is still queued behind the search before it.
    struct pinned_stage {
      std::array<float*, 2> data{nullptr, nullptr};
      std::array<cudaEvent_t, 2> landed{nullptr, nullptr};
      std::array<bool, 2> in_flight{false, false};
      std::size_t floats{0};
      std::size_t at{0};
      pinned_stage() = default;
      pinned_stage(pinned_stage const&)            = delete;
      pinned_stage& operator=(pinned_stage const&) = delete;
      ~pinned_stage() { release(); }
      /// The buffer to gather the next @p n floats into; its last copy has landed.
      float* next(std::size_t n)
      {
        at ^= 1;
        if (n > floats) {
          release();
          floats = n;
        }
        if (in_flight[at]) {
          CUDF_CUDA_TRY(cudaEventSynchronize(landed[at]));
          in_flight[at] = false;
        }
        if (data[at] == nullptr) {
          void* pinned = nullptr;
          CUDF_CUDA_TRY(cudaMallocHost(&pinned, floats * sizeof(float)));
          data[at] = static_cast<float*>(pinned);
          CUDF_CUDA_TRY(cudaEventCreateWithFlags(&landed[at], cudaEventDisableTiming));
        }
        return data[at];
      }
      /// The copy out of the buffer next() gave was queued on @p stream.
      void sent(rmm::cuda_stream_view stream)
      {
        CUDF_CUDA_TRY(cudaEventRecord(landed[at], stream.get()));
        in_flight[at] = true;
      }
      void release() noexcept
      {
        for (std::size_t i = 0; i < 2; ++i) {
          if (in_flight[i]) { cudaEventSynchronize(landed[i]); }
          if (data[i] != nullptr) { cudaFreeHost(data[i]); }
          if (landed[i] != nullptr) { cudaEventDestroy(landed[i]); }
          data[i]      = nullptr;
          landed[i]    = nullptr;
          in_flight[i] = false;
        }
        floats = 0;
      }
    };
    pinned_stage query_stage;
    /// Each cluster's nearest rows on the host, cluster after cluster, and where each begins.
    std::vector<std::int64_t> nearest_rows;
    std::vector<std::int64_t> nearest_at;
    host_pair_queue host_pairs;
    std::optional<rmm::device_uvector<float>> moved_codes;

    // The running bound's schedule.
    std::int64_t running_piece{0};
    std::int64_t since_merge{0};

    /// Over a corpus whose staged rows are half-rounded (search_state::half_intervals): the pairs
    /// that could still be among their row's k nearest when they were merged, with the distance to
    /// the half-rounded row. Held on the host until the block's end, where each row's are settled.
    std::vector<std::int32_t> half_rows;
    std::vector<std::int64_t> half_ids;
    std::vector<float> half_distances;
    /// Per logged pair: 1 when its distance is already the FP32 one to the corpus row itself, 2
    /// when an earlier pair-once block met it in reverse (logged_interval()), else 0.
    std::vector<std::uint8_t> half_exact;
    std::int64_t half_radius_off_walk{0};
    /// With search_state::half_probe, each probe row's rounding error |q - half(q)|.
    std::vector<float> half_probe_error;
    std::int64_t half_logged{0};
    std::int64_t half_prunes{0};
    /// A radius join's candidates over half-rounded rows, those in by their interval alone, and
    /// of the open ones (half_logged) those the settle kept.
    std::int64_t half_radius_candidates{0};
    std::int64_t half_radius_in{0};
    std::int64_t half_radius_kept{0};
    std::int64_t half_radius_settles{0};
    double half_radius_seconds{0};
    std::int64_t half_rows_settled_early{0};
    /// With row_cap_on(): each probe row's logged pairs, and the squared FP32 k-th distance of k
    /// distinct pairs of the row already read (+inf until then), on the host and the device.
    std::vector<std::uint32_t> half_held;
    std::vector<float> half_cap;
    /// With row_cap_on(): the logged pairs past which a probe row's new pairs are settled at append
    /// (settle_crowded_tail()), and whether the row's last such settle dropped at least as many
    /// pairs as it read (1), not (2), or none ran yet (0).
    std::vector<std::uint32_t> half_cap_trigger;
    std::vector<std::uint8_t> half_cap_paid;
    std::optional<rmm::device_uvector<float>> half_cap_dev;
    std::int64_t half_cap_rows{0};
    std::int64_t half_cap_read{0};
    std::int64_t half_cap_dropped{0};
    std::int64_t half_cap_backoffs{0};
    double half_cap_seconds{0};
    /// The pairs the log is held to (keep_half_contenders()).
    std::size_t half_limit_pairs{0};
    std::int64_t half_pairs_read{0};
    std::int64_t half_rows_read{0};
    double half_read_seconds{0};
    /// Of those, the rows read from the stored table (half_corpus_table()).
    std::int64_t half_table_rows{0};
    /// Probe rows' FP32 rows read for the settle (carried_routes()).
    std::int64_t half_probe_rows_read{0};
    double half_table_seconds{0};
    /// The two-stage filter's projections of probe rows and chunks (time, synchronized), and the
    /// chunks it left to one stage for a projection outside half's range.
    double prefix_seconds{0};
    std::int64_t prefix_chunks_one_stage{0};
    // SIRIUS_VSS_HALF_TIMES=1 (measurement only): where the contender log and the settle spend.
    double ht_merge{0}, ht_log_select{0}, ht_log_copy{0}, ht_log_prune{0}, ht_log_crowded{0};
    double ht_read_probe{0}, ht_read_kernel{0}, ht_classify{0}, ht_final{0}, ht_sort{0};
    std::int64_t ht_flushes{0}, ht_log_kept{0}, ht_read_pieces{0}, ht_probe_rows_moved{0};

    // What the search did.
    std::int64_t scanned_pairs{0};
    std::int64_t bounded_emitted{0};
    std::int64_t bounded_merges{0};
    std::int64_t bounded_launches{0};
    /// Slices ranked by the plain FP32 search (search_state::ranked_metric), apart from a
    /// threshold join's slices searched a part at a time (search_slice_of_pair()).
    std::int64_t plain_slices{0};
    std::int64_t first_met_slices{0};
    std::int64_t bounded_padded{0};
    std::int64_t replay_launches{0};
    std::int64_t replay_padded{0};
    /// Debug only (they synchronize): time spent re-scoring candidates and taking/merging them.
    double rescore_seconds{0};
    double take_seconds{0};
    double trim_seconds{0};
    vss::gap_rescore_stats gap_stats{};
    std::int64_t gap_rescored{0};
    std::int64_t pair_moves{0};
    std::int64_t slice_cuts{0};
    std::int64_t pairs_moved{0};
    std::int64_t budget_flushes{0};
    double host_seconds{0};
    /// Debug only: pairs each stretch passed.
    std::vector<std::int64_t> stretch_pairs;
    /// Whether this search's slices still take the GEMM screen.
    screen_gate slices_screen;
  };

  /// What a clustered search reads and writes from one corpus chunk to the next, gone before the
  /// answer is shaped. The search's form is decided once for its rows and held here with them.
  struct search_state {
    explicit search_state(host_pair_block_pool& pool) : run(pool) {}

    // Routing: each probe row's clusters, and the corpus chunks they need.
    std::int64_t n_probes{0};
    std::vector<std::int32_t> nearest_cluster;
    std::optional<vss::sorted_edges> routed;
    std::int64_t const* routed_rows{nullptr};
    std::int64_t max_routed{0};
    std::int64_t max_nearest{0};
    std::vector<std::size_t> needed_chunks;
    std::vector<std::size_t> nearest_chunks;

    // The rows the search reads, as the metric wants them.
    bool unit_cosine{false};
    bool direct_cosine{false};
    std::optional<rmm::device_uvector<float>> unit_probe;
    vss::dataset_matrix_view search_queries;
    cuvs::distance::DistanceType search_metric{};
    cuvs::distance::DistanceType ranked_metric{};
    float search_radius{0.f};
    float radius_bound{0.f};

    // The probe coded to INT8 for byte and INT8 lists. The rotated probe lives as long as its
    // codes: freed while the quantize reading it is still queued, its memory went to a concurrent
    // task (one task per probe chunk) and corrupted them.
    bool codes_int8{false};
    bool int8_search{false};
    std::optional<rmm::device_uvector<std::int8_t>> probe_i8;
    std::optional<rmm::device_uvector<std::int32_t>> probe_sq;
    std::optional<rmm::device_uvector<float>> probe_code_error, rotated_probe;

    // The probe coded to FP16, its norms and its rounding error.
    std::optional<rmm::device_uvector<std::uint16_t>> probe_f16;
    std::optional<rmm::device_uvector<float>> probe_sqf, probe_half_error;
    std::optional<rmm::device_uvector<float>> ip_probe_zero_sq, ip_row_zero_sq;
    void const* list_norms{nullptr};

    // The form of the search.
    bool list_no_seed{false};
    std::int64_t running_bound_rows{0};
    bool bounded{false};
    bool scan_f16{false};
    /// Every probe row of the block equals its half-precision rounding, so the device's half copy
    /// holds the rows the re-score reads and none is fetched from the host.
    bool probe_exact_in_half{false};
    /// The scanned corpus's chunks are half-rounded rows that need not equal the FP32 rows they
    /// stand for: a re-scored distance is one end of an interval, and the accumulator holds
    /// upper ends (see settle_half_intervals()).
    bool half_intervals{false};
    /// With half_intervals, the re-score reads the probe rows' half copies on the device too (the
    /// block's rows are on the host and not all equal to their half copies): a pair's interval
    /// then counts both rows' rounding errors.
    bool half_probe{false};
    /// The corpus is such a one and this block's search does not allow for it: its chunks are
    /// staged from the batches' FP32 column.
    bool fp32_corpus{false};
    /// A scanned corpus read once per block: a row's bound comes from the first cluster of its
    /// probes the read reaches, set as that cluster's chunk is filtered (see first_met_rule()).
    bool first_met{false};
    /// Per cluster, the (chunk, run) whose rows set that bound for the rows the cluster leads, as
    /// first_met_key() packs them; -1 for a cluster with no run large enough.
    std::vector<std::int64_t> first_met_at;
    bool f16_bounded{false};
    bool any_bounded{false};
    bool rescore{false};
    bool skip_certain{false};
    bool sqrt_at_end{false};
    bool ranked_sweep0{false};
    bool seed{false};
    bool f16_sweep0{false};
    bool sweep0_bound_from_codes{false};
    bool gap_rescore{false};
    bool gap_stats_on{false};
    bool group_launch{false};
    std::size_t bounded_group{0};
    std::int64_t group_m_max{0};
    std::int64_t group_work_max{0};
    std::int64_t group_slice_rows{0};
    bool hold_codes_pairs{false};
    bool pairs_to_host{false};
    bool budget_flush_refused{false};
    bool pairs_to_host_forced{false};
    bool cut_large_slices{false};
    bool slice_cuts_forced{false};
    std::size_t pair_budget{0};
    bool lists_on_host{false};
    bool keep_chunks{false};
    bool stretch_sweep0{false};
    /// FLOAT16 lists the bounded search does not answer: their chunks staged from the FP32 rows.
    std::optional<cluster_lists_chunk_source> exact_lists_corpus;

    // Each probe row's bound, and the limits derived from it for the filter and the trim. Both
    // filter under a per-row limit derived from the FP32 bound and both sides' rounding.
    std::optional<rmm::device_uvector<float>> code_limit;
    std::optional<rmm::device_uvector<float>> certain_limit;
    std::optional<rmm::device_uvector<float>> bound;

    /// Pair-once (pair_once_state): the block's cluster runs from its first row on, by chunk (empty
    /// for the first block, which reads them all), and the largest rounding error and norm of its
    /// rows in half precision, which a reverse filter's limit allows for on the corpus side.
    std::vector<std::vector<chunk_cluster_run>> po_runs;
    float probe_half_error_max{0.f};
    float probe_norm_max{0.f};

    /// The two-stage filter (vss::f16_prefix_filter) over a half-stored corpus with a fitted
    /// prefix basis (_prefix_rotation): the probe rows' projections' half copies, their norms and
    /// errors, each row's stage-1 limit, and the basis on the device for the chunks.
    std::unique_ptr<vss::f16_prefix_filter> prefix_filter;
    std::optional<rmm::device_uvector<std::uint16_t>> probe_prefix;
    std::optional<rmm::device_uvector<float>> probe_prefix_sq, probe_prefix_error, prefix_limit;
    std::optional<vss::pca_rotation::device_basis> prefix_basis;

    search_run run;
  };

  std::int64_t n_left{0};

  // The probe rows.
  staged_vector_chunk staged_probe;
  std::optional<rmm::device_uvector<float>> block_probe;
  /// An exhaustive cosine block's rows as its pair tasks search them.
  std::optional<rmm::device_uvector<float>> unit_rows;
  bool probe_rows_on_host{false};
  std::unique_ptr<vss::block_host_rows> host_rows;
  vss::dataset_matrix_view queries;

  // Running [n_left x k_join] accumulator. Seeded by the first right batch, then
  // every later batch is folded in and released, so peak device memory does not
  // grow with the number of right batches.
  std::unique_ptr<cudf::column> acc_neighbors;
  std::unique_ptr<cudf::column> acc_distances;

  float radius_scale{1.0f};  ///< unit-row cosine search reports twice the cosine distance

  // A keyed or best-match threshold join's keys, and each probe row's best match so far.
  std::optional<rmm::device_uvector<std::uint32_t>> best_order, best_scratch;
  std::optional<rmm::device_uvector<std::int64_t>> best_ids, probe_keys;
  std::unique_ptr<cudf::column> probe_positions;
  vss::earlier_keys pin_keys{}, layout_keys{};
  /// Whether the fold's ids are layout rows of the lists, and its distances squared, at the end.
  bool best_ids_are_layout{false}, best_take_sqrt{false};
  std::int64_t best_rescored{0};
  /// Set when the lists' keys ascend within each list: no row at or past probe_key_max can be
  /// earlier than any probe row of this task, so each list is searched only up to there.
  std::int64_t const* earlier_cut{nullptr};
  std::int64_t probe_key_max{0};

  /// Rows the exhaustive fold searched; a corpus with none has nothing to join against.
  std::int64_t exhaustive_rows_seen{0};

  /// A radius join's open pairs over half-rounded rows (search_run::half_rows and the rest) that a
  /// pair task of the block left unsettled when it stopped early, for the next one. Written only
  /// once the task's output is made, so a retried task finds them as its first attempt did.
  struct open_pairs {
    std::vector<std::int32_t> rows;
    std::vector<std::int64_t> ids;
    std::vector<float> distances;
    std::vector<std::uint8_t> exact;
  } carried_open;

  /// A k-NN block at its settle: the device peak of its walk, read before its reservation was
  /// shrunk for the settle, and what the swap found.
  settle_swap swap;
  /// Settling beside: the most the stream held past what it held at the swap.
  std::size_t settle_growth{0};

  std::optional<search_state> search;
};

/// Whether a block's search reads the next block's rows into the host pool
/// (SIRIUS_VSS_PROBE_PREFETCH=1), and the share of the pool it leaves free
/// (SIRIUS_VSS_PROBE_PREFETCH_KEEP, default 0.2: above the engine's spill trigger).
bool probe_prefetch_on()
{
  auto const* v = std::getenv("SIRIUS_VSS_PROBE_PREFETCH");
  return v != nullptr && std::string_view{v} == "1";
}
double probe_prefetch_keep()
{
  auto const* v = std::getenv("SIRIUS_VSS_PROBE_PREFETCH_KEEP");
  return v != nullptr ? std::clamp(std::atof(v), 0.0, 1.0) : 0.2;
}

/// The next probe block's rows, read from the probe's table into the host pool in its pieces'
/// order while the block before it searches, as far as the pool's free room goes. A piece is read
/// only while the pool keeps its share free after it, so the read-ahead never makes the engine
/// spill; the rows are engine batches like any block's, held from the spill sweep. The block's own
/// task stops the reader and reads the pieces left. Its splits' decodes run on this object's
/// stream, which no reservation tracks, one at a time, and only while the device has room for
/// them outside every reservation.
class sirius_physical_vector_join_stream::probe_prefetch {
 public:
  explicit probe_prefetch(std::size_t b) : block(b) {}
  ~probe_prefetch()
  {
    stop.store(true);
    if (thread.joinable()) { thread.join(); }
  }
  probe_prefetch(probe_prefetch const&)            = delete;
  probe_prefetch& operator=(probe_prefetch const&) = delete;

  std::size_t block;
  /// The block as planned when the read began; a cut since then voids what was read.
  std::vector<probe_piece> pieces;
  std::int64_t block_rows{0};
  rmm::cuda_stream stream;
  std::unique_ptr<vss::block_host_rows> rows;
  std::size_t pieces_done{0};
  std::atomic<bool> stop{false};
  /// What the task that started the reader is bound to.
  std::function<bool()> query_stopped;
  double seconds{0.0};
  std::thread thread;
};

void sirius_physical_vector_join_stream::start_probe_prefetch(
  std::size_t b, ::cucascade::memory::memory_space& space)
{
  if (!probe_prefetch_on() || _probe_splits == nullptr || _host_rows_repo == nullptr ||
      _sirius_ctx == nullptr || !block_rows_on_host() || b >= _blocks.size()) {
    return;
  }
  auto const hosts =
    _sirius_ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
  if (hosts.empty()) { return; }
  auto* host = const_cast<cucascade::memory::memory_space*>(hosts.front());
  auto pf = std::make_shared<probe_prefetch>(b);
  {
    std::lock_guard<std::mutex> lg(_op_mutex);
    if (b >= _blocks.size()) { return; }
    pf->pieces     = _blocks[b].pieces;
    pf->block_rows = _blocks[b].rows;
  }
  int device = 0;
  CUDF_CUDA_TRY(cudaGetDevice(&device));
  auto* raw         = pf.get();
  pf->query_stopped = parallel::memory_room::stop_scope::bound();
  pf->thread        = std::thread([this, raw, host, &space, device] {
    // A wait for memory here ends when the query stops, as one on the task's thread does, and
    // when the reader is told to stop, so that whoever joins it never waits for memory.
    parallel::memory_room::stop_scope const stop_waits{
      [raw] { return raw->stop.load() || (raw->query_stopped && raw->query_stopped()); }};
    cudaSetDevice(device);
    auto const start  = std::chrono::steady_clock::now();
    auto const dim    = _request.dim;
    auto const keep   = static_cast<double>(host->get_max_memory()) * probe_prefetch_keep();
    std::size_t done  = 0;
    try {
      auto rows = std::make_unique<vss::block_host_rows>(
        *_host_rows_repo, *host, *_sirius_ctx, raw->block_rows, dim, raw->stream.view());
      for (auto const& piece : raw->pieces) {
        if (raw->stop.load()) { break; }
        auto const n     = piece.end - piece.begin;
        auto const bytes = static_cast<double>(n) * static_cast<double>(dim) * sizeof(float);
        if (static_cast<double>(host->get_available_memory()) < bytes + keep) { break; }
        // The split's decode is charged to no reservation: read only while the device has room
        // for two such reads beyond what every reservation and other allocation holds.
        auto const dev = vss::read_device_accounting(space, ::cuda::stream_ref{raw->stream.value()});
        if (dev.max < dev.reserved + dev.outside + 2 * _probe_read_bytes) { break; }
        auto const chunk = _probe->stage_for_task(piece.chunk, space, raw->stream.view());
        raw->stream.synchronize();
        auto const view = vss::list_column_as_dataset_view(chunk.view, dim);
        if (!rows->append(view.data_handle() + piece.begin * dim, n)) {
          done = 0;
          rows.reset();
          break;
        }
        ++done;
      }
      if (rows != nullptr && done > 0) {
        raw->rows        = std::move(rows);
        raw->pieces_done = done;
      }
    } catch (...) {
      raw->rows.reset();
      raw->pieces_done = 0;
    }
    raw->seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  });
  std::lock_guard<std::mutex> lg(_probe_prefetch_mutex);
  _probe_prefetch = std::move(pf);
}

std::shared_ptr<sirius_physical_vector_join_stream::probe_prefetch>
sirius_physical_vector_join_stream::take_probe_prefetch(std::size_t b)
{
  std::shared_ptr<probe_prefetch> pf;
  {
    std::lock_guard<std::mutex> lg(_probe_prefetch_mutex);
    if (_probe_prefetch == nullptr || _probe_prefetch->block != b) { return nullptr; }
    pf = std::move(_probe_prefetch);
  }
  pf->stop.store(true);
  if (pf->thread.joinable()) { pf->thread.join(); }
  if (std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
    std::fprintf(stderr,
                 "[vecjoin-phase] block %zu read ahead: %zu of %zu pieces, %lld rows, %.3f s\n",
                 b,
                 pf->pieces_done,
                 pf->pieces.size(),
                 static_cast<long long>(pf->rows ? pf->rows->rows_held() : 0),
                 pf->seconds);
  }
  if (pf->rows == nullptr || pf->pieces_done == 0) { return nullptr; }
  std::lock_guard<std::mutex> lg(_op_mutex);
  auto const& now = _blocks.at(b);
  if (now.rows != pf->block_rows || now.pieces.size() != pf->pieces.size() ||
      !std::equal(now.pieces.begin(), now.pieces.end(), pf->pieces.begin(), [](auto const& x, auto const& y) {
        return x.chunk == y.chunk && x.begin == y.begin && x.end == y.end;
      })) {
    return nullptr;
  }
  return pf;
}

//===----------------------------------------------------------------------===//
// One task's work on a block
//===----------------------------------------------------------------------===//
/// What a task does with @ref block_state. Everything here runs on this task's stream and
/// allocator, and whatever must outlive it is in the state.
class sirius_physical_vector_join_stream::block_task {
 public:
  block_task(sirius_physical_vector_join_stream& op,
             block_state& state,
             found_pairs& pairs,
             vector_join_stream_input const& input,
             ::cucascade::memory::memory_space& space,
             rmm::cuda_stream_view task_stream)
    : _op(op),
      _request(op._request),
      _lists(op._lists),
      st(state),
      found(pairs),
      join_in(&input),
      mem_space(&space),
      stream(task_stream),
      mr(space.get_default_allocator()),
      res{task_stream},
      left_idx(input.left_idx()),
      block(input.block() ? &op._blocks[*input.block()] : nullptr),
      dim(op._request.dim),
      k_join(std::min<std::int64_t>(op._request.k, op._right_total_rows)),
      metric(vss::join_selection_distance_type_from_metric(
        op._request.metric, op._request.search_mode == vss::vector_join_search_mode::exact_direct)),
      ip(metric == cuvs::distance::DistanceType::InnerProduct),
      radius_join(op._request.mode == vss::vector_join_mode::threshold),
      count_only(radius_join && op._request.count_only),
      keyed(radius_join && !op._request.earlier_by.empty()),
      best_only(radius_join && op._request.best_only && !count_only),
      radius_eps(radius_for_kernel()),
      next_search_room(space.get_max_memory() / 8),
      pair_step(input.pair_step() ? &*input.pair_step() : nullptr)
  {
    // A pair task finds its block's rows loaded.
    n_left = state.n_left;
    if (pair_step != nullptr) { pair_at = *pair_step; }
  }

  void account_with(block_account* account) { acct = account; }

  // Held for the whole task: every corpus chunk is searched against this probe chunk. A copy
  // staged back from the host is freed on the compute stream (the chunk sources rebind it), so
  // dropping it as the task returns, before the task's stream sync, is ordered behind the searches.
  // A block's pieces are copied into one probe matrix, each chunk dropped once copied. A flat
  // buffer because rows x dim can pass what a list column's child holds (a third of a 186 GB device
  // plans ~4M rows, past 2^31 values at 1,024-d).
  void load_rows()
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
      std::size_t first_piece      = 0;
      std::int64_t prefetched_rows = 0;
      if (auto pf = _op.take_probe_prefetch(*join_in->block()); pf != nullptr) {
        first_piece  = pf->pieces_done;
        st.host_rows = std::move(pf->rows);
        st.host_rows->rebind_stream(stream);
        prefetched_rows = st.host_rows->rows_held();
      } else {
        st.host_rows = std::make_unique<vss::block_host_rows>(
          *_op._host_rows_repo,
          const_cast<cucascade::memory::memory_space&>(*hosts.front()),
          *_op._sirius_ctx,
          block->rows,
          dim,
          stream);
      }
      // SIRIUS_VSS_TEST_NO_HOST_ROOM=1 (tests only): the pool has no room for the block's rows.
      auto const* no_room   = std::getenv("SIRIUS_VSS_TEST_NO_HOST_ROOM");
      bool const test_no_room = no_room != nullptr && std::string_view{no_room} == "1";
      bool const room_ahead =
        !test_no_room && probe_room_ahead_on() && st.host_rows->make_room_ahead(prefetched_rows);
      st.probe_rows_on_host =
        !test_no_room && (room_ahead || st.host_rows->make_room_for_rest(prefetched_rows));
      auto const room_end = std::chrono::steady_clock::now();
      std::size_t reading = 0;
      double read_s = 0.0, append_s = 0.0;
      auto const reads = _op._probe_splits != nullptr
                           ? probe_load_reads(_request.mode == vss::vector_join_mode::threshold)
                           : std::size_t{1};
      try {
        if (reads > 1 && st.probe_rows_on_host && block->pieces.size() > first_piece + 1) {
          st.probe_rows_on_host = load_pieces_concurrently(
            first_piece, reads, reading, read_s, append_s, [&](float const* rows, std::int64_t n) {
              return st.host_rows->append(rows, n);
            });
        } else {
          for (auto piece = block->pieces.begin() + static_cast<std::ptrdiff_t>(first_piece);
               st.probe_rows_on_host && piece != block->pieces.end();
               ++piece) {
            reading          = piece->chunk;
            auto const t0    = std::chrono::steady_clock::now();
            auto const chunk = _op._probe->stage_for_task(piece->chunk, *mem_space, stream);
            auto const rows  = vss::list_column_as_dataset_view(chunk.view, dim);
            auto const t1    = std::chrono::steady_clock::now();
            st.probe_rows_on_host = st.host_rows->append(rows.data_handle() + piece->begin * dim,
                                                         piece->end - piece->begin);
            read_s += std::chrono::duration<double>(t1 - t0).count();
            append_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
          }
        }
      } catch (rmm::out_of_memory const&) {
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
                     "s, appends %.3f s, after room %.3f s (%zu reads at once, %lld rows read "
                     "ahead, room %s)\n",
                     join_in->block() ? static_cast<long long>(*join_in->block()) : -1LL,
                     static_cast<long long>(block->rows),
                     static_cast<double>(block->rows) * static_cast<double>(dim) * 4.0 / 1e9,
                     std::chrono::duration<double>(room_end - load_start).count(),
                     read_s,
                     append_s,
                     std::chrono::duration<double>(now - room_end).count(),
                     reads,
                     static_cast<long long>(prefetched_rows),
                     room_ahead ? "made while reading" : "made first");
      }
    }
    if (block == nullptr) {
      st.staged_probe = _op._probe->stage_for_task(left_idx, *mem_space, stream);
    } else if (!st.probe_rows_on_host) {
      if (_op._probe_splits != nullptr && _op.block_rows_on_host()) { room_for_rows_on_device(); }
      st.block_probe.emplace(static_cast<std::size_t>(block->rows * dim), stream, mr);
      std::size_t at   = 0;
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
  bool load_pieces_concurrently(std::size_t first_piece,
                                std::size_t reads,
                                std::size_t& reading,
                                double& read_s,
                                double& append_s,
                                Append&& append)
  {
    bool appended = true;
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
    auto const block_allocated_before =
      report && gpu != nullptr ? gpu->get_allocated_bytes(::cuda::stream_ref{stream.value()})
                               : std::size_t{0};
    bool const per_thread = manager::gpu_allocation_tracking_scope(*mem_space) !=
                            manager::allocation_tracking_scope::PER_STREAM;
    auto* const ctx       = _op._sirius_ctx;
    // Called under m.
    auto room = [&] {
      auto const dev = vss::read_device_accounting(*mem_space, ::cuda::stream_ref{stream.value()});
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
            gpu->attach_reservation_to_tracker(::cuda::stream_ref{stream.value()}, std::move(own));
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
        } const detach{gpu, ::cuda::stream_ref{stream.value()}, charged, &left_on_readers};
        auto const t0 = std::chrono::steady_clock::now();
        try {
          // SIRIUS_VSS_TEST_PROBE_READER_DELAY_MS (tests only): a thread waits this long before it
          // reads an odd piece of the block, so the piece after it comes in first.
          if (auto const* delay = std::getenv("SIRIUS_VSS_TEST_PROBE_READER_DELAY_MS");
              delay != nullptr && (i - first_piece) % 2 == 1) {
            std::this_thread::sleep_for(
              std::chrono::milliseconds(std::strtoll(delay, nullptr, 10)));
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
            static_cast<void>(ctx->get_memory_room().reserve(
              memory, request, host->get_max_memory() - (std::size_t{2} << 20) + 1, [until] {
                return std::chrono::steady_clock::now() > until;
              }));
          }
          auto chunk = _op._probe->stage_for_task(pieces[i].chunk, *mem_space, stream);
          stream.synchronize();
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
        } catch (rmm::out_of_memory const&) {
          std::lock_guard<std::mutex> lock(m);
          --in_flight;
          if (!charged) { --bare; }
          handed_back.insert(i);
          stop = true;
          if (ctx != nullptr) {
            ctx->record_vector_join_block_event(
              duckdb::SiriusContext::vector_join_block_event::probe_read_handed_back);
          }
        } catch (...) {
          std::lock_guard<std::mutex> lock(m);
          --in_flight;
          if (!charged) { --bare; }
          // Past finish(), a read that ends is one the load left: its stop is no error.
          if (!error && !released) {
            error       = std::current_exception();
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
      for (std::size_t t = 0; t < n_threads; ++t) { pool.emplace_back(work); }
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
        static_cast<long long>(gpu->get_allocated_bytes(::cuda::stream_ref{stream.value()})) -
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
  void room_for_rows_on_device()
  {
    // A block that cannot be cut runs as it is, as admission lets it: the model is a bound, and
    // only the allocation itself can tell that the device cannot hold it.
    {
      std::lock_guard<std::mutex> lg(_op._op_mutex);
      if (_op.block_cut_refusal_locked(*join_in->block()) != nullptr) { return; }
    }
    auto const rows = static_cast<std::size_t>(block->rows);
    auto const need = _op.estimate_for_rows(rows) + rows * static_cast<std::size_t>(dim) * sizeof(float);
    auto const acct = vss::read_device_accounting(*mem_space, ::cuda::stream_ref{stream.value()});
    auto const free = acct.max > acct.reserved + acct.outside ? acct.max - acct.reserved - acct.outside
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
  void record_load_peak()
  {
    stream.synchronize();
    auto* gpu =
      mem_space->get_memory_resource_as<cucascade::memory::reservation_aware_resource_adaptor>();
    if (gpu == nullptr) { return; }
    auto const modeled  = _op.probe_load_bytes(block->rows, !st.probe_rows_on_host);
    auto const observed = gpu->get_peak_allocated_bytes(::cuda::stream_ref{stream.value()});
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

  /// The answer of a probe batch with no rows.
  [[nodiscard]] std::unique_ptr<operator_data> empty_answer()
  {
    std::vector<std::unique_ptr<cudf::column>> empty_cols;
    empty_cols.push_back(cudf::make_empty_column(cudf::data_type{cudf::type_id::INT32}));
    empty_cols.push_back(cudf::make_empty_column(cudf::data_type{cudf::type_id::INT64}));
    empty_cols.push_back(cudf::make_empty_column(cudf::data_type{cudf::type_id::FLOAT32}));
    std::vector<std::shared_ptr<cucascade::data_batch>> batches;
    batches.push_back(sirius::make_data_batch(std::make_unique<cudf::table>(std::move(empty_cols)),
                                              *mem_space,
                                              stream,
                                              _op.batch_telemetry()));
    return output(std::move(batches));
  }

  /// search_mode => 'index': this task's probe rows through the index, shaped.
  [[nodiscard]] std::unique_ptr<operator_data> index_answer()
  {
    auto shaped = _op.index_join_task(st.queries, left_idx, k_join, *mem_space, stream, mr);
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(std::move(shaped.left_rows));
    cols.push_back(std::move(shaped.neighbors));
    cols.push_back(std::move(shaped.distances));
    std::vector<std::shared_ptr<cucascade::data_batch>> batches;
    batches.push_back(sirius::make_data_batch(
      std::make_unique<cudf::table>(std::move(cols)), *mem_space, stream, _op.batch_telemetry()));
    return output(std::move(batches));
  }

  /// Refuses, once, what no out-of-memory retry could help.
  void refuse_what_cannot_run()
  {
    // Pair tasks hold no [n x k] answer.
    if (pair_step == nullptr) { vss::column_size(n_left * k_join, "vector join output"); }
    // A top-k task whose estimate exceeds the whole device cannot fit however much memory is
    // released, so it is refused here, once, instead of through every out-of-memory retry of the
    // executor (k = 32,768 over 10,000 probes used to retry for ~5 s before failing). The routing
    // term of a clustered search only paces admission; it is not exact enough to refuse on. The
    // rest is within ~10% of the peak, and pinned tables hold part of the device, so the bar is 90%
    // of it.
    // A probe block is admitted against its model and cut there instead (admit_block()).
    if (_request.mode != vss::vector_join_mode::threshold && block == nullptr) {
      auto const need = block != nullptr
                          ? _op.estimate_for_rows(static_cast<std::size_t>(block->rows), false)
                          : _op.per_left_batch_estimate(left_idx, /*with_routing=*/false);
      if (static_cast<double>(need) > 0.9 * static_cast<double>(mem_space->get_max_memory())) {
        throw std::runtime_error(
          "[sirius_physical_vector_join_stream] k = " + std::to_string(k_join) + " over " +
          std::to_string(n_left) + " probe rows needs ~" +
          std::format("{:.1f}", need / 1073741824.0) +
          " GiB on the device, more than 90% of its (" +
          std::format("{:.1f}", mem_space->get_max_memory() / 1073741824.0) +
          " GiB); ask for a smaller k or join fewer probe rows at a time");
      }
    }

    if (ip && !gemm_search_enabled()) {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] an inner-product join runs only through the GEMM "
        "search, which SIRIUS_VSS_GEMM_TOPK=0 turns off");
    }
  }

  /// Sets up what a threshold join's pairs go through, and a keyed join's keys.
  void prepare_answer()
  {
    if (_op._sirius_ctx != nullptr) {
      for (auto const* h : _op._sirius_ctx->get_memory_manager().get_memory_spaces_for_tier(
             cucascade::memory::Tier::HOST)) {
        if (host_space == nullptr ||
            h->get_available_memory() > host_space->get_available_memory()) {
          host_space = h;
        }
      }
    }
    // Pairs stay on the device while closing them (a concatenate, as much again) and the next
    // search still fit in what this task can allocate; past that they move to host. A fixed share
    // of the device moved answers that fit (379M pairs on SIFT1M: 0.44 -> 1.24 s).
    if (auto const* env = std::getenv("SIRIUS_VSS_RADIUS_FLUSH_PAIRS")) {
      flush_pairs = std::max<std::int64_t>(1, std::atoll(env));
    }
    max_pairs =
      static_cast<std::int64_t>(((host_space != nullptr ? host_space->get_max_memory() : 0) +
                                 mem_space->get_max_memory() / 2) /
                                16);
    if (best_only) {
      st.best_order.emplace(static_cast<std::size_t>(n_left), stream, mr);
      st.best_scratch.emplace(static_cast<std::size_t>(n_left), stream, mr);
      st.best_ids.emplace(static_cast<std::size_t>(n_left), stream, mr);
      vss::best_match_reset(st.best_order->data(), st.best_ids->data(), n_left, stream);
    }
    if (keyed) {
      _op.ensure_earlier_keys(*mem_space, stream, mr);
      // This task's probe rows are chunk left_idx of the pinned probe table.
      std::int64_t const* probe_key = nullptr;
      if (_request.key_is_rowid) {
        if (left_idx + 1 >= _op._probe_row_base.size() ||
            _op._probe_row_base[left_idx + 1] - _op._probe_row_base[left_idx] != n_left) {
          throw std::runtime_error("[sirius_physical_vector_join_stream] probe chunk " +
                                   std::to_string(left_idx) + " holds " + std::to_string(n_left) +
                                   " rows, not what the pin records for it");
        }
        auto const first_row = _op._probe_row_base[left_idx];
        cudf::numeric_scalar<std::int64_t> const first(first_row, true, stream),
          step(1, true, stream);
        st.probe_positions =
          cudf::sequence(static_cast<cudf::size_type>(n_left), first, step, stream, mr);
        probe_key        = st.probe_positions->view().data<std::int64_t>();
        st.probe_key_max = first_row + n_left - 1;
      } else {
        st.probe_keys.emplace(static_cast<std::size_t>(n_left), stream, mr);
        auto const staged = vss::stage_pinned_column_chunk(
          *_op._left_pin, _request.earlier_by, left_idx, *mem_space, stream, _op.batch_telemetry());
        if (static_cast<std::int64_t>(staged.view.size()) != n_left) {
          throw std::runtime_error(
            "[sirius_physical_vector_join_stream] earlier_by column '" + _request.earlier_by +
            "' and the probe vectors are chunked differently; both must come from the same pin");
        }
        copy_earlier_keys(staged.view, st.probe_keys->data(), _request.earlier_by, stream, mr);
        probe_key = st.probe_keys->data();
      }
      st.pin_keys = {
        probe_key,
        _op._corpus_key ? static_cast<std::int64_t const*>(_op._corpus_key->data()) : nullptr,
        _request.key_differs};
      if (_lists != nullptr) {
        st.layout_keys = {probe_key,
                          static_cast<std::int64_t const*>(
                            _op._layout_key ? _op._layout_key->data() : _lists->row_ids->data()),
                          _request.key_differs};
      }
      // SIRIUS_VSS_EARLIER_CUT=0 searches the whole lists, the A/B for the cut.
      bool const cut_enabled = [] {
        auto const* v = std::getenv("SIRIUS_VSS_EARLIER_CUT");
        return v == nullptr || std::string_view{v} != "0";
      }();
      if (cut_enabled && !_request.key_differs && !_op._layout_key_host.empty()) {
        if (!_request.key_is_rowid) {
          std::vector<std::int64_t> host(static_cast<std::size_t>(n_left));
          CUDF_CUDA_TRY(cudaMemcpyAsync(host.data(),
                                        st.probe_keys->data(),
                                        host.size() * sizeof(std::int64_t),
                                        cudaMemcpyDeviceToHost,
                                        stream.get()));
          stream.sync();
          st.probe_key_max = *std::max_element(host.begin(), host.end());
        }
        st.earlier_cut = _op._layout_key_host.data();
      }
    }
  }

  /// The whole-corpus fold, chunk by chunk.
  void search_corpus()
  {
    auto const n_chunks = _op._corpus->num_chunks();
    std::int64_t offset = 0;  // running base of the current chunk in right-table row space
    // Every exhaustive join is an exact one, and an exact L2 join ranks by the FP32 sum of
    // (q_j - x_j)^2. The GEMM's |q|^2 + |x|^2 - 2 q.x cancels for rows far from the origin and
    // close together, so L2 is computed from the differences (cuVS's Unexpanded form) here.
    // Cosine likewise, on rows normalized in FP32: |q^ - x^|^2 = 2 (1 - cos), so the squared
    // distance is halved at the end and a radius doubled. The GEMM's 1 - q.x / (|q| |x|) loses
    // near-duplicates (cosine distances below about 1e-7) to the rounding of the dot product.
    bool const exhaustive_cosine = _request.metric == "cosine";
    auto const exhaustive_metric =
      exhaustive_cosine
        ? cuvs::distance::DistanceType::L2Unexpanded
        : vss::join_selection_distance_type_from_metric(_request.metric, /*exact_unexpanded=*/true);
    auto const exhaustive_radius = exhaustive_cosine ? 2.f * radius_eps : radius_eps;
    std::optional<rmm::device_uvector<float>> unit_queries;
    if (exhaustive_cosine) {
      unit_queries.emplace(static_cast<std::size_t>(n_left * dim), stream, mr);
      vss::normalize_rows(st.queries.data_handle(), n_left, dim, unit_queries->data(), stream);
      st.radius_scale = 0.5f;
    }
    auto const fold_queries =
      exhaustive_cosine
        ? raft::make_device_matrix_view<const float, int64_t>(unit_queries->data(), n_left, dim)
        : st.queries;
    // A chunk's rows as the search reads them: normalized for cosine, into a buffer that lives
    // until the next chunk's (its release is ordered behind the searches on the stream).
    std::optional<rmm::device_uvector<float>> unit_chunk;
    auto searched_rows = [&](vss::dataset_matrix_view rows) {
      if (!exhaustive_cosine || rows.extent(0) == 0) { return rows; }
      unit_chunk.emplace(static_cast<std::size_t>(rows.extent(0) * dim), stream, mr);
      vss::normalize_rows(rows.data_handle(), rows.extent(0), dim, unit_chunk->data(), stream);
      return raft::make_device_matrix_view<const float, std::int64_t, raft::row_major>(
        unit_chunk->data(), rows.extent(0), dim);
    };

    // Staging runs on its own stream so chunk j+1's H2D overlaps chunk j's compute. The
    // converter host-synchronizes at the end of its copy, so what is actually overlapped is
    // "host blocked on the copy" against "GPU busy with the previous chunk" -- the compute
    // below is issued asynchronously and does not block the host. Only worth a stream when
    // the corpus actually streams; a GPU-tier pin stages nothing.
    std::optional<rmm::cuda_stream> staging_stream;
    if (_op._corpus->is_streaming()) { staging_stream.emplace(); }
    auto const stage_on = staging_stream ? staging_stream->view() : stream;

    auto prefetched = n_chunks > 0 ? stage_for_fold(*_op._corpus, 0, *mem_space, stage_on, stream)
                                   : staged_vector_chunk{};

    auto advance = [&](std::size_t next) {
      prefetched = next < n_chunks
                     ? stage_for_fold(*_op._corpus, next, *mem_space, stage_on, stream)
                     : staged_vector_chunk{};
    };

    // Borrowed build-side batches whose read locks have to outlive the searches reading them.
    borrow_window borrowed{stream};

    // The staged copy is read by kernels that are still pending on the compute stream, but it
    // was allocated on the staging stream, so dropping it here would hand the buffer back to
    // RMM's free list for that other stream while a kernel is still reading it. Rebinding
    // moves the deallocation onto the compute stream, where it is ordered behind that kernel.
    // Only ever applied to a copy this task made: `owner` is null for a borrow, and upgrading a
    // borrowed batch to mutable while its own read lock is held would deadlock against itself.
    auto release_staged = [&](staged_vector_chunk& chunk) {
      if (chunk.owner) {
        auto mut = chunk.owner->to_mutable();
        mut.rebind_stream(stream);
      }
      if (chunk.buffer) { chunk.buffer->set_stream(stream); }
      if (chunk.reader) { borrowed.hold(std::move(*chunk.reader)); }
      chunk = staged_vector_chunk{};
    };

    // Running [n_left x k_join] accumulator, seeded with misses (id -1 at infinite distance) so the
    // first chunk merges against nothing; a miss can only survive for a row with fewer than k
    // corpus rows in total.
    std::unique_ptr<cudf::column> all_rows;
    if (!radius_join) {
      cudf::numeric_scalar<std::int64_t> const miss_id(-1, true, stream);
      cudf::numeric_scalar<float> const miss_distance(
        std::numeric_limits<float>::infinity(), true, stream);
      auto const total = vss::column_size(n_left * k_join, "vector join output");
      st.acc_neighbors = cudf::make_column_from_scalar(miss_id, total, stream, mr);
      st.acc_distances = cudf::make_column_from_scalar(miss_distance, total, stream, mr);
      cudf::numeric_scalar<std::int64_t> const zero(0, true, stream);
      cudf::numeric_scalar<std::int64_t> const one(1, true, stream);
      all_rows = cudf::sequence(static_cast<cudf::size_type>(n_left), zero, one, stream, mr);
    }
    std::size_t last_edge_bytes = 0;
    screen_gate screen;
    for (std::size_t j = 0; j < n_chunks; ++j) {
      // Held for this iteration only; released at the bottom once its compute is ordered,
      // which is what keeps device memory bounded by the chunks in flight, not the corpus.
      auto staged           = std::move(prefetched);
      auto const dataset    = vss::list_column_as_dataset_view(staged.view, dim);
      auto const batch_rows = static_cast<std::int64_t>(dataset.extent(0));
      if (batch_rows == 0) {
        advance(j + 1);
        continue;
      }

      if (radius_join) {
        // Pushed-down corpus predicates: only the rows they keep are searched, and those rows
        // carry their corpus ids, so the kernel's local ids map back through them instead of
        // through the chunk offset.
        std::optional<filtered_chunk> kept;
        auto searched = dataset;
        if (!_request.right_predicates.empty()) {
          kept.emplace(filter_corpus_chunk(*_op._right_pin,
                                           _request.right_predicates,
                                           j,
                                           dataset,
                                           offset,
                                           *mem_space,
                                           stream,
                                           mr,
                                           _op.batch_telemetry()));
          searched = raft::make_device_matrix_view<const float, std::int64_t, raft::row_major>(
            kept->vectors.data(), kept->rows, dim);
        }
        // The search holds its score tile and the prepared chunk, and its edges grow the result;
        // the last chunk's edge count is the estimate for this one's.
        if (_op._corpus->is_streaming()) {
          ensure_device_headroom(_op._sirius_ctx,
                                 *mem_space,
                                 vss::gemm_search_tile_bytes() +
                                   static_cast<std::size_t>(batch_rows) *
                                     static_cast<std::size_t>(dim + 4) * sizeof(float) +
                                   2 * last_edge_bytes);
        }
        auto edges = searched.extent(0) == 0
                       ? vss::threshold_join_result{nullptr, nullptr, nullptr, 0}
                       : threshold_search(res,
                                          searched_rows(searched),
                                          fold_queries,
                                          exhaustive_radius,
                                          exhaustive_metric,
                                          mr,
                                          kGemmMinProbeRows,
                                          count_only && !keyed,
                                          &screen);
        last_edge_bytes =
          static_cast<std::size_t>(edges.n_edges) * (2 * sizeof(std::int64_t) + sizeof(float));
        advance(j + 1);
        release_staged(staged);
        auto const chunk_base = offset;
        offset += batch_rows;
        if (count_only && !keyed) {
          note_radius_part(edges.n_edges);
        } else if (edges.n_edges > 0) {
          if (kept) {
            auto mapped     = cudf::gather(cudf::table_view{{kept->row_ids->view()}},
                                           edges.neighbors->view(),
                                           cudf::out_of_bounds_policy::DONT_CHECK,
                                           stream,
                                           mr);
            edges.neighbors = std::move(mapped->release().front());
          } else if (chunk_base != 0) {
            // Local dataset-batch rows -> right-table row space, the same shift the top-k path
            // applies to its neighbour ids.
            cudf::numeric_scalar<std::int64_t> const off_scalar(chunk_base, true, stream);
            edges.neighbors = cudf::binary_operation(edges.neighbors->view(),
                                                     off_scalar,
                                                     cudf::binary_operator::ADD,
                                                     cudf::data_type{cudf::type_id::INT64},
                                                     stream,
                                                     mr);
          }
          // shaped_join_result carries left_rows as INT32; the kernel emits INT64.
          auto const pairs = static_cast<std::int64_t>(edges.neighbors->size());
          if (best_only) {
            auto const left = cudf::cast(
              edges.query_rows->view(), cudf::data_type{cudf::type_id::INT32}, stream, mr);
            fold_best(left->view().data<std::int32_t>(),
                      edges.neighbors->view().data<std::int64_t>(),
                      edges.distances->view().data<float>(),
                      pairs,
                      std::numeric_limits<float>::infinity(),
                      st.pin_keys,
                      nullptr);
            continue;
          }
          if (keyed) {
            auto const left = cudf::cast(
              edges.query_rows->view(), cudf::data_type{cudf::type_id::INT32}, stream, mr);
            keep_keyed(left->view().data<std::int32_t>(),
                       edges.neighbors->view().data<std::int64_t>(),
                       edges.distances->view().data<float>(),
                       pairs);
            continue;
          }
          found.left.push_back(cudf::cast(
            edges.query_rows->view(), cudf::data_type{cudf::type_id::INT32}, stream, mr));
          found.neighbors.push_back(std::move(edges.neighbors));
          found.distances.push_back(std::move(edges.distances));
          note_radius_part(pairs);
        }
        continue;
      }

      auto const k_eff = std::min<std::int64_t>(k_join, batch_rows);

      // Cosine goes through the GEMM-ranked search; L2 (unexpanded, above) through cuVS.
      if (_op._corpus->is_streaming()) {
        ensure_device_headroom(
          _op._sirius_ctx,
          *mem_space,
          vss::gemm_search_tile_bytes() + static_cast<std::size_t>(batch_rows) *
                                            static_cast<std::size_t>(dim + 4) * sizeof(float));
      }
      auto const rows = searched_rows(dataset);
      if (gemm_search_enabled() && screen.open() &&
          vss::exact_screen_applies(exhaustive_metric, n_left, batch_rows)) {
        bool worthwhile = true;
        vss::screened_topk_fold(res,
                                rows,
                                fold_queries,
                                k_eff,
                                exhaustive_metric,
                                {st.acc_distances->mutable_view().data<float>(),
                                 st.acc_neighbors->mutable_view().data<std::int64_t>(),
                                 n_left,
                                 k_join,
                                 nullptr,
                                 offset,
                                 nullptr},
                                mr,
                                &worthwhile);
        screen.note(worthwhile);
        advance(j + 1);
        release_staged(staged);
        offset += batch_rows;
        st.exhaustive_rows_seen += batch_rows;
        continue;
      }
      auto knn = gemm_search_enabled() && vss::gemm_search_supports(exhaustive_metric) &&
                     n_left >= kGemmMinProbeRows
                   ? vss::gemm_topk(res, rows, fold_queries, k_eff, exhaustive_metric, mr)
                   : vss::brute_force_knn(res, rows, fold_queries, k_eff, exhaustive_metric, mr);

      // The search above is issued, not finished. Staging the next chunk now runs its H2D
      // while the GPU works on this one; the host blocks inside the converter, the device
      // does not.
      advance(j + 1);
      release_staged(staged);

      // Fold in place, the chunk's ids shifted to corpus rows by the fold itself. Every probe row
      // is in every chunk's answer, so the rows are the identity. Unlike the knn_merge_parts
      // fold this replaced, a chunk shorter than k simply contributes fewer candidates, and k has
      // no 1024 ceiling.
      auto const chunk_base = offset;
      offset += batch_rows;
      st.exhaustive_rows_seen += batch_rows;
      vss::fold_topk_rows(st.acc_distances->mutable_view().data<float>(),
                          st.acc_neighbors->mutable_view().data<std::int64_t>(),
                          k_join,
                          knn.distances->view().data<float>(),
                          knn.neighbors->view().data<std::int64_t>(),
                          knn.k,
                          k_eff,
                          all_rows->view().data<std::int64_t>(),
                          n_left,
                          chunk_base,
                          stream);
    }
    emit_best();
    if (exhaustive_cosine) {
      if (radius_join) {
        for (auto& part : found.distances) {
          vss::scale_in_place(part->mutable_view().data<float>(), part->size(), 0.5f, stream);
        }
      } else {
        vss::scale_in_place(
          st.acc_distances->mutable_view().data<float>(), n_left * k_join, 0.5f, stream);
      }
    }
  }

  /// The task's output, from what the search left in the state.
  [[nodiscard]] std::unique_ptr<operator_data> shape_answer()
  {
    account_scope const in_stage{acct, vector_join_account::results, true};
    // An empty right table joins to nothing: the answer is empty, as DuckDB's is.
    bool const nothing_searched =
      !radius_join &&
      (!st.acc_neighbors || (_op._centroids == nullptr && st.exhaustive_rows_seen == 0));
    if (nothing_searched && _op._right_total_rows > 0) {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] right table produced no rows to join against");
    }

    if (count_only) {
      // One row, the pairs this probe batch found; the aggregate above sums the batches.
      cudf::numeric_scalar<std::int64_t> const count(found.total, true, stream);
      std::vector<std::unique_ptr<cudf::column>> cols;
      cols.push_back(cudf::make_column_from_scalar(count, 1, stream, mr));
      auto batch = sirius::make_data_batch(
        std::make_unique<cudf::table>(std::move(cols)), *mem_space, stream, _op.batch_telemetry());
      std::vector<std::shared_ptr<::cucascade::data_batch>> batches;
      batches.push_back(std::move(batch));
      return output(std::move(batches));
    }

    vss::shaped_join_result shaped;
    if (nothing_searched) {
      shaped.left_rows = cudf::make_empty_column(cudf::data_type{cudf::type_id::INT32});
      shaped.neighbors = cudf::make_empty_column(cudf::data_type{cudf::type_id::INT64});
      shaped.distances = cudf::make_empty_column(cudf::data_type{cudf::type_id::FLOAT32});
    } else if (block != nullptr) {
      // One output per left batch the block touched, shaped from its rows of the accumulator, with
      // left rows counted from the start of that batch.
      std::vector<std::shared_ptr<::cucascade::data_batch>> batches;
      std::vector<std::size_t> partitions;
      std::int64_t first = 0;
      for (auto const& piece : block->pieces) {
        auto const rows = piece.end - piece.begin;
        std::vector<cudf::size_type> const span{
          static_cast<cudf::size_type>(first * k_join),
          static_cast<cudf::size_type>((first + rows) * k_join)};
        auto neighbors = std::make_unique<cudf::column>(
          cudf::slice(st.acc_neighbors->view(), span, stream).front(), stream, mr);
        auto distances = std::make_unique<cudf::column>(
          cudf::slice(st.acc_distances->view(), span, stream).front(), stream, mr);
        auto part =
          _request.mode == vss::vector_join_mode::global_top_k
            ? vss::shape_global_top_k(
                neighbors->view(), distances->view(), rows, k_join, _request.k, stream, mr)
            : vss::shape_per_row_top_k(
                std::move(neighbors), std::move(distances), rows, k_join, stream, mr);
        if (piece.begin > 0) {
          cudf::numeric_scalar<std::int32_t> const shift(
            static_cast<std::int32_t>(piece.begin), true, stream);
          part.left_rows = cudf::binary_operation(part.left_rows->view(),
                                                  shift,
                                                  cudf::binary_operator::ADD,
                                                  cudf::data_type{cudf::type_id::INT32},
                                                  stream,
                                                  mr);
        }
        std::vector<std::unique_ptr<cudf::column>> cols;
        cols.push_back(std::move(part.left_rows));
        cols.push_back(std::move(part.neighbors));
        cols.push_back(std::move(part.distances));
        batches.push_back(sirius::make_data_batch(std::make_unique<cudf::table>(std::move(cols)),
                                                  *mem_space,
                                                  stream,
                                                  _op.batch_telemetry()));
        partitions.push_back(piece.chunk);
        first += rows;
      }
      return std::make_unique<vector_join_stream_block_output>(
        std::move(batches), std::move(partitions), join_in->ticket());
    } else if (radius_join) {
      // Concatenate the per-chunk edge lists. No merge and no truncation test: every edge the
      // kernel emitted is inside eps and nothing later can displace it, so the answer is complete
      // by construction rather than complete-if-k-was-big-enough.
      auto const join_cols = [&](std::vector<std::unique_ptr<cudf::column>>& parts,
                                 cudf::type_id id) -> std::unique_ptr<cudf::column> {
        if (parts.empty()) { return cudf::make_empty_column(cudf::data_type{id}); }
        if (parts.size() == 1) { return std::move(parts.front()); }
        std::vector<cudf::column_view> views;
        views.reserve(parts.size());
        for (auto const& c : parts) {
          views.push_back(c->view());
        }
        return cudf::concatenate(views, stream, mr);
      };
      shaped.left_rows = join_cols(found.left, cudf::type_id::INT32);
      shaped.neighbors = join_cols(found.neighbors, cudf::type_id::INT64);
      shaped.distances = join_cols(found.distances, cudf::type_id::FLOAT32);
    } else {
      // The fold is mode-independent; only which of its candidates survive is not.
      switch (_request.mode) {
        case vss::vector_join_mode::global_top_k: {
          // Each left row is searched to depth k_join (k clamped to the corpus), but the batch
          // keeps the requested k: with k beyond one row's candidates the answer spans several
          // rows.
          shaped = vss::shape_global_top_k(st.acc_neighbors->view(),
                                           st.acc_distances->view(),
                                           n_left,
                                           k_join,
                                           _request.k,
                                           stream,
                                           mr);
          break;
        }
        case vss::vector_join_mode::threshold: {
          // The kernel works in distance space. For cosine with a similarity threshold the
          // user's "score >= eps" is the same set as "distance <= 1 - eps"; for a distance
          // threshold it is eps directly.
          auto const max_distance = radius_eps;
          bool truncated          = false;
          shaped                  = vss::shape_threshold(st.acc_neighbors->view(),
                                                         st.acc_distances->view(),
                                                         n_left,
                                                         k_join,
                                                         max_distance,
                                                         truncated,
                                                         stream,
                                                         mr);
          if (truncated) {
            throw std::runtime_error(
              "[sirius_physical_vector_join_stream] threshold join truncated: at least one left "
              "row "
              "has k=" +
              std::to_string(k_join) +
              " neighbours inside the threshold, so pairs beyond k were never searched for. Raise "
              "k "
              "or tighten eps.");
          }
          break;
        }
        case vss::vector_join_mode::per_row_top_k:
        default: {
          shaped = vss::shape_per_row_top_k(
            std::move(st.acc_neighbors), std::move(st.acc_distances), n_left, k_join, stream, mr);
          break;
        }
      }
    }

    std::vector<std::unique_ptr<cudf::column>> out_cols;
    out_cols.reserve(3);
    out_cols.push_back(std::move(shaped.left_rows));
    out_cols.push_back(std::move(shaped.neighbors));
    out_cols.push_back(std::move(shaped.distances));
    auto out_table = std::make_unique<cudf::table>(std::move(out_cols));

    auto batch =
      sirius::make_data_batch(std::move(out_table), *mem_space, stream, _op.batch_telemetry());
    auto batches = std::move(found.offloaded);
    batches.push_back(std::move(batch));
    return output(std::move(batches));
  }

  /// A block's rows as an exhaustive search's pair tasks read them.
  void prepare_rows_for_pairs()
  {
    if (_request.metric != "cosine") { return; }
    st.unit_rows.emplace(static_cast<std::size_t>(n_left * dim), stream, mr);
    vss::normalize_rows(st.queries.data_handle(), n_left, dim, st.unit_rows->data(), stream);
    stream.sync();
    st.block_probe.reset();
    st.queries =
      raft::make_device_matrix_view<const float, std::int64_t>(st.unit_rows->data(), n_left, dim);
    st.radius_scale = 0.5f;
  }

  /// One corpus chunk against the block's rows, in searches of at most pair_call_rows() rows,
  /// from the step's row on. Pairs are the task's own until it returns, so a retry has nothing to
  /// undo. When a search runs out of memory with pairs held, those go out first; with none held it
  /// is run on fewer rows, down to one, past which the shortage is the engine's to retry.
  /// @return where the next task starts, if this one stopped early.
  [[nodiscard]] std::optional<vss::pair_schedule::step> search_pair()
  {
    auto const j = pair_at.chunk;
    auto staged  = _op._corpus->stage_for_task(j, *mem_space, stream);
    sync_stream_on_exit const quiesce{stream};
    auto const dataset    = vss::list_column_as_dataset_view(staged.view, dim);
    auto const batch_rows = static_cast<std::int64_t>(dataset.extent(0));
    if (static_cast<std::size_t>(batch_rows) != _op._corpus->chunk_rows(j)) {
      throw std::runtime_error("[sirius_physical_vector_join_stream] corpus chunk " +
                               std::to_string(j) + " holds " + std::to_string(batch_rows) +
                               " rows, not the " + std::to_string(_op._corpus->chunk_rows(j)) +
                               " its batch reports");
    }
    if (batch_rows == 0) { return std::nullopt; }
    bool const cosine = _request.metric == "cosine";
    auto const metric_searched =
      cosine ? cuvs::distance::DistanceType::L2Unexpanded
             : vss::join_selection_distance_type_from_metric(_request.metric,
                                                             /*exact_unexpanded=*/true);
    std::optional<rmm::device_uvector<float>> unit_chunk;
    auto corpus = dataset;
    if (cosine) {
      unit_chunk.emplace(static_cast<std::size_t>(batch_rows * dim), stream, mr);
      vss::normalize_rows(dataset.data_handle(), batch_rows, dim, unit_chunk->data(), stream);
      corpus = raft::make_device_matrix_view<const float, std::int64_t, raft::row_major>(
        unit_chunk->data(), batch_rows, dim);
    }
    auto const base = _op._corpus_chunk_base[j];
    auto call_rows  = first_call_rows();
    for (auto row = pair_at.row; row < n_left;) {
      auto const rows = std::min(call_rows, n_left - row);
      auto const queries =
        raft::make_device_matrix_view<const float, std::int64_t, raft::row_major>(
          st.queries.data_handle() + row * dim, rows, dim);
      std::optional<vss::threshold_join_result> edges;
      try {
        edges.emplace(threshold_search(res,
                                       corpus,
                                       queries,
                                       cosine ? 2.f * radius_eps : radius_eps,
                                       metric_searched,
                                       mr,
                                       kGemmMinProbeRows,
                                       count_only));
      } catch (std::exception const& shortage) {
        if (!search_can_shrink(shortage)) { throw; }
        stream.sync();
        if (found.held > 0) { return rest_of_chunk(0, row, call_rows); }
        if (rows == 1) { throw; }
        call_rows = rows / 2;
        continue;
      }
      call_rows = rows_for_next_call(call_rows, rows, edges->n_edges);
      if (count_only) {
        note_radius_part(edges->n_edges);
      } else if (edges->n_edges > 0) {
        if (base != 0) {
          cudf::numeric_scalar<std::int64_t> const shift(base, true, stream);
          edges->neighbors = cudf::binary_operation(edges->neighbors->view(),
                                                    shift,
                                                    cudf::binary_operator::ADD,
                                                    cudf::data_type{cudf::type_id::INT64},
                                                    stream,
                                                    mr);
        }
        auto left =
          cudf::cast(edges->query_rows->view(), cudf::data_type{cudf::type_id::INT32}, stream, mr);
        if (row != 0) {
          cudf::numeric_scalar<std::int32_t> const shift(
            static_cast<std::int32_t>(row), true, stream);
          left = cudf::binary_operation(left->view(),
                                        shift,
                                        cudf::binary_operator::ADD,
                                        cudf::data_type{cudf::type_id::INT32},
                                        stream,
                                        mr);
        }
        auto const pairs = edges->n_edges;
        found.left.push_back(std::move(left));
        found.neighbors.push_back(std::move(edges->neighbors));
        found.distances.push_back(std::move(edges->distances));
        note_radius_part(pairs, /*may_stop=*/true);
      }
      row += rows;
      if (row < n_left && holds_enough_to_stop()) { return rest_of_chunk(0, row, call_rows); }
    }
    return std::nullopt;
  }

  /// What a pair task found, as its output: one batch per probe chunk with pairs in it.
  [[nodiscard]] std::unique_ptr<operator_data> pair_answer()
  {
    account_scope const in_stage{acct, vector_join_account::results, true};
    if (count_only) {
      cudf::numeric_scalar<std::int64_t> const count(found.total, true, stream);
      std::vector<std::unique_ptr<cudf::column>> cols;
      cols.push_back(cudf::make_column_from_scalar(count, 1, stream, mr));
      auto batch = sirius::make_data_batch(
        std::make_unique<cudf::table>(std::move(cols)), *mem_space, stream, _op.batch_telemetry());
      std::vector<std::shared_ptr<::cucascade::data_batch>> batches;
      batches.push_back(std::move(batch));
      return output(std::move(batches));
    }
    auto batches   = std::move(found.offloaded);
    auto chunks    = std::move(found.offloaded_chunks);
    bool on_device = false;
    if (!found.left.empty()) {
      for (auto& [chunk, table] : pairs_by_probe_chunk()) {
        batches.push_back(
          sirius::make_data_batch(std::move(table), *mem_space, stream, _op.batch_telemetry()));
        chunks.push_back(chunk);
        on_device = true;
      }
    }
    if (batches.empty()) { return output({}); }
    // Materialize takes its device from a piece on it.
    if (!on_device) {
      std::vector<std::unique_ptr<cudf::column>> empty_cols;
      empty_cols.push_back(cudf::make_empty_column(cudf::data_type{cudf::type_id::INT32}));
      empty_cols.push_back(cudf::make_empty_column(cudf::data_type{cudf::type_id::INT64}));
      empty_cols.push_back(cudf::make_empty_column(cudf::data_type{cudf::type_id::FLOAT32}));
      batches.push_back(
        sirius::make_data_batch(std::make_unique<cudf::table>(std::move(empty_cols)),
                                *mem_space,
                                stream,
                                _op.batch_telemetry()));
      chunks.push_back(chunks.front());
    }
    return std::make_unique<vector_join_stream_block_output>(
      std::move(batches), std::move(chunks), join_in->ticket());
  }

  /// A build task's output: nothing goes on to materialize.
  [[nodiscard]] std::unique_ptr<operator_data> no_answer() { return output({}); }

 protected:
  [[nodiscard]] vss::pair_schedule::step rest_of_chunk(std::size_t run,
                                                       std::int64_t row,
                                                       std::int64_t call_rows) const
  {
    auto rest      = pair_at;
    rest.run       = run;
    rest.row       = row;
    rest.call_rows = call_rows;
    return rest;
  }

  [[nodiscard]] std::int64_t first_call_rows() const
  { return pair_at.call_rows > 0 ? pair_at.call_rows : pair_call_rows(dim); }

  /// Probe rows for the search after one that found @p pairs over @p rows: a search should leave
  /// about what a task may hold, or the pairs need cutting after the work is done. For this chunk
  /// only: how many pairs a row finds differs from chunk to chunk.
  [[nodiscard]] std::int64_t rows_for_next_call(std::int64_t call_rows,
                                                std::int64_t rows,
                                                std::int64_t pairs) const
  {
    auto const most = static_cast<std::int64_t>(mem_space->get_max_memory() / 8 / 16);
    if (count_only || pairs <= most) { return call_rows; }
    return std::clamp<std::int64_t>(
      static_cast<std::int64_t>(static_cast<double>(rows) * static_cast<double>(most) /
                                static_cast<double>(pairs)),
      1,
      call_rows);
  }

  /// Whether a pair task should end here and let its pairs out: the split by probe chunk and
  /// materialize take as much again as the pairs while the next search needs its room, or a piece
  /// has already gone to the host.
  [[nodiscard]] bool holds_enough_to_stop()
  {
    if (count_only) { return false; }
    if (!found.offloaded.empty()) { return true; }
    if (flush_pairs) { return found.held > *flush_pairs; }
    if (found.held < (std::int64_t{1} << 20)) { return false; }
    auto const held_bytes = static_cast<std::size_t>(found.held) * 16;
    return held_bytes > mem_space->get_max_memory() / 8 ||
           2 * held_bytes + next_search_room > mem_space->get_available_memory(stream);
  }

  /// The pairs held on the device, closed: their parts joined, and scaled to what the join reports.
  [[nodiscard]] std::vector<std::unique_ptr<cudf::column>> closed_pairs()
  {
    auto concat = [&](std::vector<std::unique_ptr<cudf::column>>& parts) {
      std::unique_ptr<cudf::column> out;
      if (parts.size() == 1) {
        out = std::move(parts.front());
      } else {
        std::vector<cudf::column_view> views;
        for (auto const& c : parts) {
          views.push_back(c->view());
        }
        out = cudf::concatenate(views, stream, mr);
      }
      parts.clear();
      return out;
    };
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(concat(found.left));
    cols.push_back(concat(found.neighbors));
    cols.push_back(concat(found.distances));
    if (st.radius_scale != 1.0f) {
      vss::scale_in_place(
        cols[2]->mutable_view().data<float>(), cols[2]->size(), st.radius_scale, stream);
    }
    return cols;
  }

  /// A pair task's left rows are rows of its block; materialize gathers a probe chunk at a time, so
  /// its pairs split by chunk here, left rows counted from the start of each. Skips chunks with
  /// none.
  [[nodiscard]] std::vector<std::pair<std::size_t, std::unique_ptr<cudf::table>>>
  pairs_by_probe_chunk()
  {
    auto table = std::make_unique<cudf::table>(closed_pairs());
    std::vector<std::pair<std::size_t, std::unique_ptr<cudf::table>>> out;
    auto const shifted = [&](std::unique_ptr<cudf::table> part, std::int64_t by) {
      if (by == 0) { return part; }
      cudf::numeric_scalar<std::int32_t> const shift(static_cast<std::int32_t>(by), true, stream);
      auto cols = part->release();
      cols[0]   = cudf::binary_operation(cols[0]->view(),
                                         shift,
                                         cudf::binary_operator::ADD,
                                         cudf::data_type{cudf::type_id::INT32},
                                         stream,
                                         mr);
      return std::make_unique<cudf::table>(std::move(cols));
    };
    auto const& pieces = block->pieces;
    if (pieces.size() == 1) {
      out.emplace_back(pieces.front().chunk, shifted(std::move(table), pieces.front().begin));
      return out;
    }
    std::vector<std::int32_t> first_rows;
    first_rows.reserve(pieces.size());
    std::int64_t first = 0;
    for (auto const& piece : pieces) {
      first_rows.push_back(static_cast<std::int32_t>(first));
      first += piece.end - piece.begin;
    }
    auto firsts = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
                                            static_cast<cudf::size_type>(first_rows.size()),
                                            cudf::mask_state::UNALLOCATED,
                                            stream,
                                            mr);
    CUDF_CUDA_TRY(cudaMemcpyAsync(firsts->mutable_view().data<std::int32_t>(),
                                  first_rows.data(),
                                  first_rows.size() * sizeof(std::int32_t),
                                  cudaMemcpyHostToDevice,
                                  stream.get()));
    stream.sync();
    auto const above = cudf::upper_bound(cudf::table_view{{firsts->view()}},
                                         cudf::table_view{{table->view().column(0)}},
                                         {cudf::order::ASCENDING},
                                         {cudf::null_order::BEFORE},
                                         stream,
                                         mr);
    cudf::numeric_scalar<std::int32_t> const one(1, true, stream);
    auto const chunk_of    = cudf::binary_operation(above->view(),
                                                    one,
                                                    cudf::binary_operator::SUB,
                                                    cudf::data_type{cudf::type_id::INT32},
                                                    stream,
                                                    mr);
    auto [parted, offsets] = cudf::partition(
      table->view(), chunk_of->view(), static_cast<cudf::size_type>(pieces.size()), stream, mr);
    table.reset();
    for (std::size_t i = 0; i < pieces.size(); ++i) {
      if (offsets[i + 1] == offsets[i]) { continue; }
      auto const part = cudf::slice(parted->view(), {offsets[i], offsets[i + 1]}, stream).front();
      out.emplace_back(
        pieces[i].chunk,
        shifted(std::make_unique<cudf::table>(part, stream, mr), pieces[i].begin - first_rows[i]));
    }
    return out;
  }

  // A capped task keeps its admission ticket until the materialize stage is done with the output.
  [[nodiscard]] std::unique_ptr<operator_data> output(
    std::vector<std::shared_ptr<cucascade::data_batch>> batches)
  {
    if (join_in->ticket()) {
      return std::make_unique<vector_join_stream_output>(
        std::move(batches), left_idx, join_in->ticket());
    }
    return std::make_unique<partitioned_operator_data>(
      std::move(batches), left_idx, partition_placement::unpinned(left_idx + 1));
  }

  // The kernel works in distance space. For cosine with a similarity threshold the user's
  // "score >= eps" is the same set as "distance <= 1 - eps"; for a distance threshold it is eps
  // directly. Identical to what the shape_threshold path computes. For an inner product,
  // "q.x >= eps" is D = -2 q.x <= -2 eps, and a negative-inner-product bound "-q.x <= eps" is
  // D <= 2 eps; past FLOAT's range the radius is infinite (every pair) or -infinite (none).
  [[nodiscard]] float radius_for_kernel() const
  {
    if (ip) {
      double const r = _request.output_type == vss::vector_join_output_type::similarity
                         ? -2.0 * _request.eps
                         : 2.0 * _request.eps;
      if (r > static_cast<double>(std::numeric_limits<float>::max())) {
        return std::numeric_limits<float>::infinity();
      }
      if (r < -static_cast<double>(std::numeric_limits<float>::max())) {
        return -std::numeric_limits<float>::infinity();
      }
      return static_cast<float>(r);
    }
    return _request.output_type == vss::vector_join_output_type::similarity
             ? static_cast<float>(1.0 - _request.eps)
             : static_cast<float>(_request.eps);
  }

  [[nodiscard]] bool must_flush()
  {
    if (flush_pairs) { return found.held > *flush_pairs; }
    if (found.held < (std::int64_t{1} << 20)) { return false; }
    auto const held_bytes = static_cast<std::size_t>(found.held) * 16;
    return held_bytes + next_search_room > mem_space->get_available_memory(stream);
  }

  void flush_radius()
  {
    if (found.left.empty()) { return; }
    if (pair_step != nullptr) {
      for (auto& [chunk, table] : pairs_by_probe_chunk()) {
        auto piece =
          sirius::make_data_batch(std::move(table), *mem_space, stream, _op.batch_telemetry());
        piece->to_mutable().convert_to<cucascade::host_data_representation>(
          sirius::converter_registry::get(), host_space, stream);
        found.offloaded.push_back(std::move(piece));
        found.offloaded_chunks.push_back(chunk);
      }
      found.held = 0;
      return;
    }
    auto piece = sirius::make_data_batch(
      std::make_unique<cudf::table>(closed_pairs()), *mem_space, stream, _op.batch_telemetry());
    piece->to_mutable().convert_to<cucascade::host_data_representation>(
      sirius::converter_registry::get(), host_space, stream);
    found.offloaded.push_back(std::move(piece));
    SIRIUS_LOG_DEBUG(
      "[sirius_physical_vector_join_stream] left batch {}: {} threshold pairs moved "
      "to host memory (piece {})",
      left_idx,
      found.held,
      found.offloaded.size());
    found.held = 0;
  }

  /// @param may_stop The caller can end the task right after this: its pairs then leave as its
  /// output instead of going to the host, where nothing can move them. A forced flush still goes.
  void note_radius_part(std::int64_t pairs, bool may_stop = false)
  {
    found.held += pairs;
    found.total += pairs;
    if (!count_only && pair_step == nullptr && found.total > max_pairs) {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] the pairs within the threshold reach " +
        std::to_string(found.total) + " for one probe batch, more than host and device memory " +
        "can hold as output (~" + std::to_string(max_pairs) + "); tighten the threshold or join " +
        "fewer probe rows at a time");
    }
    if (host_space != nullptr && !count_only && (!may_stop || flush_pairs) && must_flush()) {
      flush_radius();
    }
  }

  void fold_best(std::int32_t const* rows,
                 std::int64_t const* ids,
                 float const* distances,
                 std::int64_t n,
                 float max_distance,
                 vss::earlier_keys keys,
                 float* bound_rows)
  {
    vss::best_match_fold(rows,
                         ids,
                         distances,
                         n,
                         max_distance,
                         keys,
                         st.best_order->data(),
                         st.best_ids->data(),
                         st.best_scratch->data(),
                         n_left,
                         bound_rows,
                         stream);
  }

  // A search that returns finished pairs (exact distances, pin-row ids): the ones the keys keep
  // join the answer, or only its count.
  void keep_keyed(std::int32_t const* rows,
                  std::int64_t const* ids,
                  float const* distances,
                  std::int64_t n)
  {
    auto kept        = vss::take_pairs(rows,
                                       ids,
                                       distances,
                                       n,
                                       st.pin_keys,
                                       std::numeric_limits<float>::infinity(),
                                       nullptr,
                                       false,
                                       stream,
                                       mr);
    auto const pairs = static_cast<std::int64_t>(kept.rows.size());
    if (pairs == 0) { return; }
    if (!count_only) {
      found.left.push_back(
        std::make_unique<cudf::column>(std::move(kept.rows), rmm::device_buffer{}, 0));
      found.neighbors.push_back(
        std::make_unique<cudf::column>(std::move(kept.ids), rmm::device_buffer{}, 0));
      found.distances.push_back(
        std::make_unique<cudf::column>(std::move(kept.distances), rmm::device_buffer{}, 0));
    }
    note_radius_part(pairs);
  }

  void emit_best()
  {
    if (!best_only) { return; }
    auto best = vss::best_match_emit(
      st.best_order->data(),
      st.best_ids->data(),
      n_left,
      st.best_ids_are_layout ? static_cast<std::int64_t const*>(_lists->row_ids->data()) : nullptr,
      st.best_take_sqrt,
      stream,
      mr);
    auto const pairs = static_cast<std::int64_t>(best.rows.size());
    if (pairs == 0) { return; }
    found.left.push_back(
      std::make_unique<cudf::column>(std::move(best.rows), rmm::device_buffer{}, 0));
    found.neighbors.push_back(
      std::make_unique<cudf::column>(std::move(best.ids), rmm::device_buffer{}, 0));
    found.distances.push_back(
      std::make_unique<cudf::column>(std::move(best.distances), rmm::device_buffer{}, 0));
    note_radius_part(pairs);
  }

  sirius_physical_vector_join_stream& _op;
  // Read throughout, and fixed for a task's length.
  sirius::vss::vector_join_request const& _request;
  sirius::vss::cluster_lists const* _lists;
  block_state& st;
  found_pairs& found;
  vector_join_stream_input const* join_in;
  ::cucascade::memory::memory_space* mem_space;
  rmm::cuda_stream_view stream;
  rmm::device_async_resource_ref mr;
  raft::device_resources res;
  std::size_t left_idx;
  probe_block const* block;
  std::int64_t dim;
  std::int64_t n_left{0};
  // Every mode is served by searching each left row to some depth and then deciding which
  // of those candidates survive. The depth differs: global top-k needs k_global per left
  // row (a single left row may own the entire global answer), and threshold needs a cap on
  // how many in-range neighbours one left row may have, which is what k supplies there.
  std::int64_t k_join;
  cuvs::distance::DistanceType metric;
  // An inner-product join ranks by D = -2 q.x (smaller is closer, like a distance; the factor is
  // exact in FP32), so every fold, merge and bound works on it unchanged. Its scores are
  // computed from the FP32 rows: by the FP32 GEMM, or by the FP32 re-score of an FP16 filter.
  bool ip;
  // A radius join needs no fold. Top-k folds because chunk j+1 can displace chunk j's winners,
  // so a running [n_left, k] merge is unavoidable; "within eps" is independent per chunk, so a
  // chunk's surviving edges are final when produced and the chunks only have to be concatenated.
  // That is why this path accumulates ragged edge lists instead of a fixed-width block, and why
  // it has no k -- and therefore none of the k <= 1024 ceiling that knn_merge_parts imposes.
  bool radius_join;
  // A count-only statement never sees the pairs: each part is counted and dropped, and the task
  // ends with one BIGINT row, the count, in place of the edge lists and host pieces.
  bool count_only;
  // A threshold join asked for the pairs in one order only (earlier_by / other_by) keeps a pair
  // by its two rows' keys; candidate ids are pin rows, or over inexact lists their layout rows.
  bool keyed;
  // A best-match join folds every pair it finds into one (distance, id) per probe row and emits
  // those at the end, through the pieces a plain threshold join's pairs leave by.
  bool best_only;
  float radius_eps;
  // A threshold's answer can outgrow the device. Once the pairs held on it (16 B each) pass a
  // budget they are closed into an output batch and moved to host memory, the way the downgrade
  // executor spills a batch waiting between operators; materialize takes the batches one at a time,
  // so only the host pool bounds the answer. Past host and device together nothing can hold it,
  // and an out-of-memory retry would only re-fold the corpus to the same point.
  ::cucascade::memory::memory_space const* host_space{nullptr};
  /// SIRIUS_VSS_RADIUS_FLUSH_PAIRS: the pairs held past which they leave, in place of the budget.
  /// The filter's candidates are then also decided once that many wait.
  std::optional<std::int64_t> flush_pairs;
  std::size_t next_search_room;
  std::int64_t max_pairs{0};
  // Under pair tasks, this task's place in the schedule.
  vss::pair_schedule::step const* pair_step;
  /// Where a pair task is: the chunk it searches and, in the chunk it started in, the step's run,
  /// row and call rows. A walk on to a later chunk starts that one from its first run.
  vss::pair_schedule::step pair_at{};
  block_account* acct{nullptr};
};

//===----------------------------------------------------------------------===//
// The clustered search
//===----------------------------------------------------------------------===//
/// The search that walks (probe run x neighbouring cluster) pairs. @ref prepare builds a block's
/// routing and probe copies and settles the search's form, @ref begin_sweep and @ref search_chunk
/// take each pass and each corpus chunk in turn, and @ref finish closes the accumulators. What
/// these share across chunks is in @ref block_state::search_state; here are this task's gather
/// buffers and the chunks it holds staged.
class sirius_physical_vector_join_stream::clustered_search : public block_task {
 public:
  explicit clustered_search(block_task const& task)
    : block_task(task),
      s(st.search.emplace(_op._host_pair_blocks)),
      w(s.run),
      dbg(std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr),
      off_walk_switch(settle_off_walk_enabled()),
      log_pairs(read_half_radius_log_pairs()),
      phase_t0(std::chrono::steady_clock::now()),
      stage_on(stream),
      borrowed{stream},
      building_for_pairs(pair_step != nullptr)
  {
    if (acct != nullptr) { read_ahead.report_to(&acct->acc); }
    cnt_start();
  }

  /// An attempt that throws holding chunks read ahead past the next may be retried without them
  /// (note_block_out_of_memory()).
  ~clustered_search()
  {
    if (block != nullptr && !ahead.empty() && std::uncaught_exceptions() > exceptions_at_start) {
      block->read_ahead_held = true;
    }
  }

  /// A pair task over a block already prepared, its walk its own.
  clustered_search(block_task const& task, block_state::search_run& own)
    : block_task(task),
      s(*st.search),
      w(own),
      dbg(std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr),
      off_walk_switch(settle_off_walk_enabled()),
      log_pairs(read_half_radius_log_pairs()),
      phase_t0(std::chrono::steady_clock::now()),
      stage_on(stream),
      borrowed{stream}
  {
    if (acct != nullptr) { read_ahead.report_to(&acct->acc); }
  }

  void run()
  {
    prepare();
    for (int pass = (radius_join && s.any_bounded) || s.first_met || po_seeded() ? 1 : 0;
         pass < (s.any_bounded ? 2 : 1);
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
    if (po != nullptr) { po_test_out_of_memory_after_block(); }
    test_block_out_of_memory();
    phase("search+fold slices");
    // What the answer does not read goes before it is shaped, which can take a good part of the
    // device.
    st.search.reset();
  }

  /// A build task's part: everything a pair task reads, written here and never after.
  void prepare_for_pairs()
  {
    prepare();
    begin_sweep(s.any_bounded ? 1 : 0);
    phase("block set up");
    if (_op._sirius_ctx != nullptr) {
      _op._sirius_ctx->record_vector_join_prune(
        0,
        static_cast<std::uint64_t>(n_left) * static_cast<std::uint64_t>(_op._right_total_rows),
        s.needed_chunks.size(),
        _op._chunk_cluster_runs.size());
    }
  }

  /// The rest of the block's sweep from the step's chunk, run and row on, walked as run() walks a
  /// pass: the next chunk is staged behind the one searched and the ones after it are read ahead
  /// (read_further()). Ends after the last chunk, or where holds_enough_to_stop() lets the pairs
  /// held out. Over half-rounded rows the open pairs are settled at the sweep's end or when their
  /// log fills; a task that stops early leaves them to the next (block_state::carried_open). As in
  /// the exhaustive search, what it holds is its own until it returns.
  /// @return where the next task starts, if this one stopped early.
  [[nodiscard]] std::optional<vss::pair_schedule::step> run_pair()
  {
    set_sweep(s.any_bounded ? 1 : 0);
    keep_from_plan();
    w.running_piece = s.running_bound_rows;
    if (s.any_bounded) { w.candidates.emplace(std::int64_t{1} << 22, stream, mr); }
    if (_op._corpus->is_streaming()) { staging_stream.emplace(); }
    stage_on         = staging_stream ? staging_stream->view() : stream;
    auto const first = pair_step->chunk;
    // Only a search that gathers its probe rows needs room for them: as many as one cluster of the
    // chunks left routes, at most a call's.
    std::int64_t gathered = 0;
    if (!s.any_bounded) {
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
    bool const settles = s.half_intervals && radius_join;
    if (settles) { take_open_pairs(); }
    if (first < chunks->size()) {
      account_scope const in_stage{acct, vector_join_account::chunk_stage};
      prefetched = stage_next((*chunks)[first]);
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
      stream.synchronize_no_throw();
      throw;
    }
    {
      account_scope const in_stage{acct, vector_join_account::finish, true};
      if (s.any_bounded) {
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
      if (staging_stream) { staging_stream->synchronize(); }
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
      _op._sirius_ctx->record_vector_join_prune(
        static_cast<std::uint64_t>(w.scanned_pairs), 0, 0, 0);
    }
    return stopped_at;
  }

 private:
  using bounded_slice = vss::bound_slice;

  static constexpr std::size_t kFlushMargin       = std::size_t{1} << 28;
  static constexpr std::int64_t kBackPiecePairs   = std::int64_t{1} << 23;

  /// A stage of the forward search, or first_bound while the nearest-cluster sweep runs.
  [[nodiscard]] int in_sweep(int stage) const
  {
    return sweep == 0 ? static_cast<int>(vector_join_account::first_bound) : stage;
  }

  void phase(const char* name)
  {
    if (vss::device_accounting_audit_enabled()) {
      stream.sync();
      vss::audit_task_peak(
        name, block != nullptr ? block - _op._blocks.data() : -1, *mem_space, stream);
    }
    if (!dbg) { return; }
    stream.sync();
    auto const now = std::chrono::steady_clock::now();
    std::fprintf(
      stderr,
      "[vecjoin-phase] %-22s %8.3f s, device in use %.2f GiB\n",
      name,
      std::chrono::duration<double>(now - phase_t0).count(),
      static_cast<double>(mem_space->get_max_memory() - mem_space->get_available_memory(stream)) /
        1073741824.0);
    phase_t0 = now;
  }

  [[nodiscard]] std::chrono::steady_clock::time_point debug_mark()
  {
    if (!dbg) { return std::chrono::steady_clock::time_point{}; }
    stream.sync();
    return std::chrono::steady_clock::now();
  }

  // One piece of a block's host rows at a time on the device.
  template <typename Use>
  void for_each_host_piece(Use&& use)
  {
    for (std::int64_t at = 0; at < n_left; at += kRoutedPieceRows) {
      auto const rows = std::min(kRoutedPieceRows, n_left - at);
      rmm::device_uvector<float> piece(static_cast<std::size_t>(rows * dim), stream, mr);
      st.host_rows->copy_to_device(at, rows, piece.data());
      use(piece.data(), at, rows);
      stream.sync();
    }
  }

  // A search that needs every FP32 row at hand (rare: see plan_search) gets them back.
  void block_rows_to_device()
  {
    if (!st.probe_rows_on_host) { return; }
    st.block_probe.emplace(static_cast<std::size_t>(n_left * dim), stream, mr);
    st.host_rows->copy_to_device(0, n_left, st.block_probe->data());
    s.search_queries =
      raft::make_device_matrix_view<float const, std::int64_t>(st.block_probe->data(), n_left, dim);
    routed_queries->resize(static_cast<std::size_t>(s.max_routed * dim), stream);
    st.host_rows.reset();
    st.probe_rows_on_host = false;
  }

  void prepare()
  {
    {
      account_scope const in_stage{acct, vector_join_account::routing, true};
      route_block();
    }
    account_scope const in_stage{acct, vector_join_account::setup, true};
    if (!building_for_pairs) { seed_accumulator(); }
    // Staging runs on its own stream so the next needed chunk's H2D overlaps this one's
    // compute, exactly as in the exhaustive fold.
    if (_op._corpus->is_streaming() && !building_for_pairs) { staging_stream.emplace(); }
    stage_on = staging_stream ? staging_stream->view() : stream;
    plan_search();
    phase("search planned");
    bool const test_fallback = [] {
      auto const* t = std::getenv("SIRIUS_VSS_PAIR_ONCE_TEST_FALLBACK");
      return t != nullptr && std::string_view{t} == "1";
    }();
    if (po != nullptr && (!s.scan_f16 || test_fallback) && po_block == 0) {
      // Nothing was delivered yet: the whole join runs as it does without the switch. The chunks
      // this block added for the reverse direction are read and joined forward only.
      SIRIUS_LOG_WARN(
        "[sirius_physical_vector_join_stream] SIRIUS_VSS_PAIR_ONCE=1 not taken: the first block "
        "cannot take the bounded FP16 search");
      _op._pair_once.reset();
      po = nullptr;
    }
    if (po != nullptr && !s.scan_f16) {
      // The reverse direction filters with the block's FP16 rows. Earlier blocks may already have
      // skipped this block's pairs, so there is no falling back to the other schedule here.
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] SIRIUS_VSS_PAIR_ONCE=1 needs the bounded FP16 search "
        "over the scanned corpus, which this block cannot take (a row outside float16's range, or "
        "SIRIUS_VSS_SCAN_BOUNDED=0); run without SIRIUS_VSS_PAIR_ONCE");
    }
  }

  /// The corpus row of each of this block's rows: its pieces' rows, in order (a self-join whose
  /// probe reads the corpus scan's batches).
  [[nodiscard]] std::vector<std::int64_t> block_corpus_rows() const
  {
    std::vector<std::int64_t> out;
    out.reserve(static_cast<std::size_t>(n_left));
    if (block == nullptr) {
      throw std::logic_error(
        "[sirius_physical_vector_join_stream] carried routing needs the probe in blocks");
    }
    for (auto const& piece : block->pieces) {
      for (auto r = piece.begin; r < piece.end; ++r) {
        out.push_back(_op._chunk_row_base[piece.chunk] + r);
      }
    }
    if (static_cast<std::int64_t>(out.size()) != n_left) {
      throw std::logic_error("[sirius_physical_vector_join_stream] a block's pieces hold " +
                             std::to_string(out.size()) + " rows, the block " +
                             std::to_string(n_left));
    }
    return out;
  }

  /// This block's rows' routing as the rows carry it (carried_routes()), [n_left x n_probes] on
  /// the device: ranked from their FP32 rows as they were labelled, which the block does not hold.
  [[nodiscard]] rmm::device_uvector<std::int32_t> carried_routing()
  {
    if (_op._route_probes != s.n_probes) {
      throw std::logic_error("[sirius_physical_vector_join_stream] the rows carry routing for " +
                             std::to_string(_op._route_probes) + " probes, the join probes " +
                             std::to_string(s.n_probes));
    }
    auto const rows = block_corpus_rows();
    std::vector<std::int32_t> host(static_cast<std::size_t>(n_left * s.n_probes));
    for (std::size_t r = 0; r < rows.size(); ++r) {
      auto const from = static_cast<std::size_t>(rows[r] * s.n_probes);
      for (std::int64_t p = 0; p < s.n_probes; ++p) {
        host[r * static_cast<std::size_t>(s.n_probes) + static_cast<std::size_t>(p)] =
          _op._carried_route16.empty() ? _op._carried_route32[from + static_cast<std::size_t>(p)]
                                       : static_cast<std::int32_t>(_op._carried_route16[from + static_cast<std::size_t>(p)]);
      }
    }
    rmm::device_uvector<std::int32_t> out(host.size(), stream, mr);
    // From a pageable vector, so the copy has completed when the call returns.
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      out.data(), host.data(), host.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream.get()));
    return out;
  }

  /// Each probe row's clusters, sorted by cluster, and the corpus chunks they need.
  void route_block()
  {
    _op.ensure_cluster_index(*mem_space, stream, mr);
    phase("cluster index");

    // Lists of unit rows answer a cosine join as L2 over unit vectors, |q - x|^2 = 2 (1 - cos):
    // the probe rows are normalized too, the radius doubled, and the distances halved at the end.
    // Routing below keeps the join's metric; it only picks clusters.
    s.unit_cosine = _lists != nullptr && _lists->unit_rows;
    if (s.unit_cosine && _request.metric != "cosine") {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] cluster lists built with metric => 'cosine' hold "
        "unit rows and answer only cosine joins; rebuild them without it for an " +
        _request.metric + " join");
    }
    s.n_probes = std::clamp<std::int64_t>(_request.n_probes, 1, _op._n_clusters);
    po_setup();
    // Every cluster probed is the exact join through lists. A cosine join over rows as they are
    // (not unit rows) then ranks as the exhaustive fold does: the probe and each chunk normalized
    // in FP32, L2 from the differences between them, halved at the end, and a radius join keeps a
    // pair by the exact search's rule, |q^ - x^|^2 by the copy path within 2 eps. Below every
    // cluster such rows rank by the GEMM's 1 - q.x / (|q| |x|), which near eps can keep or drop a
    // pair the rule decides the other way. No coded search takes such rows, so only FP32 slices
    // are affected: FLOAT16 lists stage theirs from the kept FP32 rows (exact_lists_corpus).
    s.direct_cosine =
      !s.unit_cosine && _request.metric == "cosine" && s.n_probes >= _op._n_clusters;
    if (s.unit_cosine || s.direct_cosine) { st.radius_scale = 0.5f; }
    s.search_metric = s.unit_cosine ? cuvs::distance::DistanceType::L2Expanded : metric;
    s.search_radius = s.unit_cosine || s.direct_cosine ? 2.f * radius_eps : radius_eps;
    if (s.unit_cosine || s.direct_cosine) {
      s.unit_probe.emplace(static_cast<std::size_t>(n_left * dim), stream, mr);
      vss::normalize_rows(st.queries.data_handle(), n_left, dim, s.unit_probe->data(), stream);
    }
    s.search_queries =
      s.unit_cosine || s.direct_cosine
        ? raft::make_device_matrix_view<const float, int64_t>(s.unit_probe->data(), n_left, dim)
        : st.queries;

    // Rows that a plain FP32 search ranks (FP32 lists, or rows the coded searches below do not
    // take) rank as the exhaustive fold's do, L2 from the differences, whatever the probe count:
    // |q|^2 + |x|^2 - 2 q.x rounds by about 2^-24 (|q|^2 + |x|^2), which cancels a distance small
    // against the norms. The coded searches keep their own FP32 re-score.
    s.ranked_metric = [&] {
      if (s.direct_cosine) { return cuvs::distance::DistanceType::L2Unexpanded; }
      if (s.search_metric == cuvs::distance::DistanceType::L2Expanded) {
        return cuvs::distance::DistanceType::L2Unexpanded;
      }
      if (s.search_metric == cuvs::distance::DistanceType::L2SqrtExpanded) {
        return cuvs::distance::DistanceType::L2SqrtUnexpanded;
      }
      return s.search_metric;
    }();

    // Each probe row picks its own n_probes nearest centroids, the way an IVF index routes a
    // query. Routing a whole probe cluster through its centroid's nearest centroids kept a
    // run contiguous, but a row at the edge of its cluster has its neighbours next door, and
    // that cost about 3x the probes at equal recall. Contiguity comes back below by sorting
    // the (row, cluster) edges by cluster instead.
    auto const n_edges = n_left * s.n_probes;  // row-major [n_left x n_probes]
    // Routing prepares a copy of the rows it is given, so a block on the device is routed a piece at
    // a time too: in one call a 7.1M-row block at 1,024-d asked for its own 27 GiB again.
    auto edge_clusters = [&] {
      if (_op._route_column) { return carried_routing(); }
      if (po_seeded() && !po_check_routing()) { return po_stored_routing(); }
      if (!st.probe_rows_on_host && n_left <= kRoutedPieceRows) {
        return vss::nearest_centroid_ids(
          res, st.queries, _op._centroids->view(), dim, s.n_probes, metric, stream, mr);
      }
      rmm::device_uvector<std::int32_t> all(
        static_cast<std::size_t>(vss::column_size(n_edges, "vector join routing")), stream, mr);
      auto const route = [&](float const* rows, std::int64_t at, std::int64_t n) {
        auto const part = vss::nearest_centroid_ids(
          res,
          raft::make_device_matrix_view<float const, std::int64_t>(rows, n, dim),
          _op._centroids->view(),
          dim,
          s.n_probes,
          metric,
          stream,
          mr);
        CUDF_CUDA_TRY(cudaMemcpyAsync(all.data() + at * s.n_probes,
                                      part.data(),
                                      part.size() * sizeof(std::int32_t),
                                      cudaMemcpyDeviceToDevice,
                                      stream.get()));
        stream.sync();
      };
      if (st.probe_rows_on_host) {
        for_each_host_piece(route);
      } else {
        for (std::int64_t at = 0; at < n_left; at += kRoutedPieceRows) {
          route(st.queries.data_handle() + at * dim, at, std::min(kRoutedPieceRows, n_left - at));
        }
      }
      return all;
    }();
    phase("assign probe->clusters");
    if (po_seeded() && po_check_routing() && !_op._route_column) { po_use_stored_routing(edge_clusters); }
    // Before first_met_rule, which may put a row's first-met cluster first.
    if (cnt.sink != nullptr) {
      cnt.probes.resize(edge_clusters.size());
      CUDF_CUDA_TRY(cudaMemcpyAsync(cnt.probes.data(),
                                    edge_clusters.data(),
                                    edge_clusters.size() * sizeof(std::int32_t),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      stream.sync();
      cnt_po_block();
    }
    first_met_rule(edge_clusters);

    // A row whose clusters cannot supply k is refused before a single search is issued, rather
    // than after the merge has silently padded its answer out with misses. A threshold join
    // answers with what lies within its radius, however few, so it needs only one row.
    auto const fewest_rows = radius_join ? std::int64_t{1} : k_join;
    auto edge_keys         = vss::key_routed_edges(
      std::move(edge_clusters), n_left, s.n_probes, _op._cluster_rows, fewest_rows, stream, mr);
    if (edge_keys.refused_row >= 0) {
      auto const r            = edge_keys.refused_row;
      std::int64_t candidates = 0;
      for (auto const c : edge_keys.refused_clusters) {
        if (c < 0 || c >= _op._n_clusters) {
          throw std::runtime_error("[sirius_physical_vector_join_stream] probe row " +
                                   std::to_string(r) + " was routed to cluster id " +
                                   std::to_string(c) + ", outside the clustering's " +
                                   std::to_string(_op._n_clusters) + " clusters");
        }
        candidates += _op._cluster_rows[static_cast<std::size_t>(c)];
      }
      if (candidates == 0) {
        throw std::runtime_error("[sirius_physical_vector_join_stream] probe row " +
                                 std::to_string(r) + " reached no non-empty corpus cluster");
      }
      throw std::runtime_error("[sirius_physical_vector_join_stream] probe row " +
                               std::to_string(r) + " reaches only " + std::to_string(candidates) +
                               " corpus rows, fewer than k=" + std::to_string(fewest_rows) +
                               "; raise n_probes or cluster with fewer, larger clusters");
    }
    s.nearest_cluster = std::move(edge_keys.nearest_cluster);
    phase("edges to host");

    // Sorted by cluster, each cluster's rows are one contiguous range of the edge list. That
    // range is what a slice's search gathers its queries from and what its answer folds back
    // through. Within a cluster, the rows for which it is the nearest cluster come first: the
    // bounded search below seeds every row from its nearest cluster before it searches any of the
    // others. Rows then run in probe order, which keeps a tile's probe-row loads close together.
    s.routed.emplace(vss::sort_routed_edges(std::move(edge_keys), stream, mr));
    auto const& edge_begin    = s.routed->edge_begin;
    auto const& nearest_edges = s.routed->nearest_edges;
    std::vector<bool> wanted(static_cast<std::size_t>(_op._n_clusters));
    for (std::size_t c = 0; c < wanted.size(); ++c) {
      wanted[c] = edge_begin[c + 1] > edge_begin[c] && _op._cluster_rows[c] > 0;
    }
    phase("sort edges");

    // The prune, made explicit: a chunk holding no cluster any row wants is never staged, so
    // an out-of-core clustered corpus pays no transfer for the part it skips.
    for (std::size_t j = 0; j < _op._chunk_cluster_runs.size(); ++j) {
      for (auto const& slice : runs_of(j)) {
        if (wanted[static_cast<std::size_t>(slice.cluster)]) {
          s.needed_chunks.push_back(j);
          break;
        }
      }
    }
    if (po != nullptr) { po_add_reverse_chunks(); }

    if (std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
      std::int64_t all = 0, want = 0, span = 0, n_wanted = 0;
      for (auto const& runs : _op._chunk_cluster_runs) {
        std::int64_t lo = -1, hi = -1;
        for (auto const& run : runs) {
          all += run.end - run.begin;
          if (wanted[static_cast<std::size_t>(run.cluster)]) {
            want += run.end - run.begin;
            ++n_wanted;
            if (lo < 0) { lo = run.begin; }
            hi = run.end;
          }
        }
        if (lo >= 0) { span += hi - lo; }
      }
      if (auto const* dump = std::getenv("SIRIUS_VSS_DEMAND_DUMP")) {
        auto const n_edges = static_cast<std::size_t>(edge_begin.back());
        std::vector<std::int64_t> rows(n_edges);
        CUDF_CUDA_TRY(cudaMemcpyAsync(rows.data(),
                                      s.routed->rows.data(),
                                      n_edges * sizeof(std::int64_t),
                                      cudaMemcpyDeviceToHost,
                                      stream.get()));
        stream.sync();
        std::int64_t top = 0;
        for (auto const r : rows) {
          top = std::max(top, r);
        }
        // A row's own cluster is the one it is nearest to: the head of each cluster's edges.
        std::vector<std::int32_t> own(static_cast<std::size_t>(top) + 1, -1);
        for (std::size_t c = 0; c + 1 < edge_begin.size(); ++c) {
          auto const from = static_cast<std::size_t>(edge_begin[c]);
          for (std::size_t e = from; e < from + static_cast<std::size_t>(nearest_edges[c]); ++e) {
            own[static_cast<std::size_t>(rows[e])] = static_cast<std::int32_t>(c);
          }
        }
        if (auto* out = std::fopen(dump, "a")) {
          std::vector<std::int32_t> count(edge_begin.size(), 0);
          std::vector<std::int32_t> touched;
          // By own cluster: gather each one's (cluster, n) pairs. Edges are by probed cluster, so
          // bucket them by own cluster first.
          std::vector<std::vector<std::int32_t>> by_own(edge_begin.size());
          for (std::size_t c = 0; c + 1 < edge_begin.size(); ++c) {
            for (auto e = static_cast<std::size_t>(edge_begin[c]);
                 e < static_cast<std::size_t>(edge_begin[c + 1]);
                 ++e) {
              auto const a = own[static_cast<std::size_t>(rows[e])];
              if (a >= 0) { by_own[static_cast<std::size_t>(a)].push_back(static_cast<std::int32_t>(c)); }
            }
          }
          for (std::size_t a = 0; a < by_own.size(); ++a) {
            touched.clear();
            for (auto const b : by_own[a]) {
              if (count[static_cast<std::size_t>(b)]++ == 0) { touched.push_back(b); }
            }
            for (auto const b : touched) {
              std::fprintf(out, "%zu %d %d\n", a, b, count[static_cast<std::size_t>(b)]);
              count[static_cast<std::size_t>(b)] = 0;
            }
          }
          std::fclose(out);
        }
      }
      {
        // Clusters by the number of this block's rows that probe them, busiest first.
        struct load {
          std::int64_t edges;
          std::int64_t rows;
        };
        std::vector<load> loads;
        std::int64_t edges_all = 0, rows_all = 0;
        for (std::size_t c = 0; c < wanted.size(); ++c) {
          auto const e = static_cast<std::int64_t>(edge_begin[c + 1] - edge_begin[c]);
          auto const r = static_cast<std::int64_t>(_op._cluster_rows[c]);
          if (e == 0 || r == 0) { continue; }
          loads.push_back({e, r});
          edges_all += e;
          rows_all += r;
        }
        std::sort(loads.begin(), loads.end(), [](load const& a, load const& b) {
          return a.edges * b.rows > b.edges * a.rows;  // probes per corpus row read
        });
        std::string line;
        std::int64_t e = 0, r = 0;
        std::size_t at = 0;
        for (double const share : {0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.75}) {
          while (at < loads.size() &&
                 static_cast<double>(r) < share * static_cast<double>(rows_all)) {
            e += loads[at].edges;
            r += loads[at].rows;
            ++at;
          }
          line += std::format(" {:.0f}% of rows read -> {:.1f}% of edges;",
                              100.0 * share,
                              100.0 * static_cast<double>(e) / static_cast<double>(edges_all));
        }
        std::int64_t few_clusters = 0, few_rows = 0, few_edges = 0;
        for (auto const& l : loads) {
          if (l.edges <= 1000) {
            ++few_clusters;
            few_rows += l.rows;
            few_edges += l.edges;
          }
        }
        std::fprintf(stderr,
                     "[vecjoin-phase] concentration: %lld edges over %zu clusters;%s clusters "
                     "probed by <= 1000 of the block's rows: %lld (%.1f%% of rows read, %.2f%% of "
                     "edges)\n",
                     static_cast<long long>(edges_all), loads.size(), line.c_str(),
                     static_cast<long long>(few_clusters),
                     100.0 * static_cast<double>(few_rows) / static_cast<double>(rows_all),
                     100.0 * static_cast<double>(few_edges) / static_cast<double>(edges_all));
      }
      std::fprintf(stderr,
                   "[vecjoin-phase] wanted: %lld cluster runs, %lld of %lld corpus rows (%.3f); one "
                   "range per chunk would read %lld (%.3f)\n",
                   static_cast<long long>(n_wanted), static_cast<long long>(want),
                   static_cast<long long>(all), static_cast<double>(want) / static_cast<double>(all),
                   static_cast<long long>(span), static_cast<double>(span) / static_cast<double>(all));
    }

    // The per-slice query matrix, sized for the busiest cluster and reused by every slice: the
    // slices are issued in stream order, so each one's gather waits for the last one's search.
    for (std::size_t c = 0; c < static_cast<std::size_t>(_op._n_clusters); ++c) {
      s.max_routed = std::max(s.max_routed, edge_begin[c + 1] - edge_begin[c]);
    }
    // Over host rows only sweep 0 gathers FP32 rows, each row's nearest cluster: the filter reads
    // the FP16 copy.
    s.max_nearest = nearest_edges.empty()
                      ? std::int64_t{0}
                      : *std::max_element(nearest_edges.begin(), nearest_edges.end());
    if (!building_for_pairs) {
      routed_queries.emplace(
        // Rows on the device are gathered here for every slice; rows on the host only for the
        // sweep that bounds them, which ranks them a piece at a time (rank_on_host_rows(),
        // bound_first_met()).
        static_cast<std::size_t>(
          (!st.probe_rows_on_host ? s.max_routed : std::min(s.max_nearest, kFirstMetPieceRows)) *
          dim),
        stream,
        mr);
    }
    s.routed_rows = reinterpret_cast<std::int64_t const*>(s.routed->rows.data());
  }

  void seed_accumulator()
  {
    // A miss -- id -1 at infinite distance -- is what the accumulator is seeded with, so a row's
    // first answer merges against nothing. It can only survive the fold when a row had fewer
    // than k real candidates, which was refused above.
    cudf::numeric_scalar<std::int64_t> const miss_id(-1, true, stream);
    cudf::numeric_scalar<float> const miss_distance(
      std::numeric_limits<float>::infinity(), true, stream);

    // Running [n_left x k_join] accumulator in the caller's row order, seeded with misses so
    // a row's first answer merges against nothing. Each slice folds its answer in through the
    // rows it served, so device memory does not grow with n_probes: a row's answers from its
    // n_probes clusters never coexist.
    {
      auto const total = vss::column_size(n_left * k_join, "vector join output");
      st.acc_neighbors = cudf::make_column_from_scalar(miss_id, total, stream, mr);
      st.acc_distances = cudf::make_column_from_scalar(miss_distance, total, stream, mr);
    }
  }

  /// What each task over a block keeps at hand from its plan.
  void keep_from_plan()
  {
    // The FLOAT16 rows' largest rounding error and norm, which the filter limit allows for: the
    // lists' own, or for a scanned corpus the staged chunk's, set as each chunk is coded.
    row_half_error = _lists != nullptr ? _lists->half_error : 0.f;
    row_norm_max   = _lists != nullptr ? _lists->max_row_norm : 0.f;
    // Where the FP32 re-score reads a layout row: the lists' kept rows, or for a scanned corpus the
    // staged chunk, pointed at as each chunk is coded (its candidates are flushed before it goes).
    exact_source = s.rescore && _lists != nullptr ? _lists->exact_source() : vss::exact_rows{};
  }

  /// Settles the search's form, from the join, the lists and the probe's rows, coding the probe on
  /// the way.
  void plan_search()
  {
    auto const& nearest_edges     = s.routed->nearest_edges;
    bool const bound_gemm_enabled = [] {
      auto const* v = std::getenv("SIRIUS_VSS_BOUND_GEMM");
      return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    // Byte-valued lists, searched by a byte-valued probe side, run on the int8 tensor cores
    // straight from the stored bytes: no chunk is widened, the row norms were
    // computed at build time, and every dot product is exact. Only the probe is converted, once.
    // A radius join has only the bounded form of that search.
    bool const l2 = s.search_metric == cuvs::distance::DistanceType::L2Expanded ||
                    s.search_metric == cuvs::distance::DistanceType::L2SqrtExpanded;
    // INT8 codes are only ever answered by the bounded search below, which filters with them and
    // re-scores what passes in FP32; decoded on their own they would give approximate distances.
    s.codes_int8 = _lists != nullptr && _lists->encoding == vss::list_encoding::int8;
    if (s.codes_int8 &&
        !(gemm_search_enabled() && bound_gemm_enabled && l2 && _lists->has_exact_rows() &&
          _lists->row_sq != nullptr && vss::bound_filter_int8_supports(dim, /*rescored=*/true))) {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] int8 cluster lists answer only l2 joins through the "
        "bounded search (vector width a multiple of 16, at most 15360, and the FP32 rows kept); "
        "rebuild the lists with storage => 'float16' or 'float32'");
    }
    s.int8_search =
      gemm_search_enabled() && _lists != nullptr &&
      (!radius_join ||
       (bound_gemm_enabled && vss::bound_filter_int8_supports(dim, s.codes_int8))) &&
      (_lists->encoding == vss::list_encoding::uint8 || s.codes_int8) &&
      _lists->row_sq != nullptr && l2 && dim % 4 == 0;
    code_probe_int8();

    // Bounded search: sweep 0 searches each row's nearest cluster and folds as usual, which gives
    // every row a k-th distance; sweep 1 searches the remaining clusters with a GEMM that keeps
    // only pairs under that bound, so the scores of the other n_probes - 1 clusters never reach
    // memory. Distances stay squared until the end, where the bound is compared.
    // A radius join is the same search with the radius as every row's bound, in one sweep: there
    // is no k-th distance to seed, and a pair under the bound is final when found.
    // Lists on the device can seed sweep 0 (below), which makes even one probe a bounded search.
    // SIRIUS_VSS_SEED=0 turns the seed off (sweep 0 then ranks each row's nearest cluster in full);
    // SIRIUS_VSS_SEED=force seeds INT8 lists on the device past the partition-size test below.
    std::string_view const seed_switch = [] {
      auto const* v = std::getenv("SIRIUS_VSS_SEED");
      return v == nullptr ? std::string_view{} : std::string_view{v};
    }();
    bool const seed_enabled = seed_switch != "0";
    bool const seed_forced  = seed_switch == "force";
    // A seeded sweep 0 is each row's exact join with its nearest cluster, filtered in stretches
    // that double from the seed's sample and merged in between (stretch_sweep0, below), so its cost
    // grows with the number of stretches -- the log of the partition -- while the unseeded pass
    // ranks the whole partition on CUDA cores, linear in it. FLOAT16 lists take the seed at every
    // partition size measured (Deep10M, 1M and 10k probes, ~2.4k-19.5k rows a partition: 0.69-0.92x
    // the unseeded pass). INT8 codes pass about 2k pairs a row a stretch (FLOAT16 about 1k), so for
    // INT8 the seed pays only once a partition is large: per 1M probes 1.04x the unseeded pass at
    // ~2.4k rows a partition, 0.99x at ~4.9k, 0.82x at ~9.8k, 0.84x at ~19.5k (10-30
    // nearest-as-join, RTX A5000). INT8 lists averaging under kSeedInt8Rows rows a partition keep
    // the unseeded pass. Lossless UINT8 rows seed exactly at any size.
    constexpr std::int64_t kSeedInt8Rows = 5'000;
    bool const large_partitions =
      _lists != nullptr && _lists->offsets.size() > 1 &&
      _lists->offsets.back() >=
        static_cast<std::int64_t>(_lists->offsets.size() - 1) * kSeedInt8Rows;
    // A single list -- the exact join's compact layout, no partitioning -- lowers each row's bound
    // as its bounded sweep goes: every slice is cut into pieces whose merge points double from the
    // first piece, and what passes is merged before the next, so after the first pieces the filter
    // runs under a bound near the final one (Deep10M INT8, 10k probes: 0.33 s, against 0.37 s
    // through its best partitioning). On the device the seed's sample bounds the first piece; host
    // lists, with no device rows to sample, start from an unbounded first piece instead. A seeded
    // first piece is cut to the batch, so that what it lets through, about k per sample's worth,
    // stays near 2^24 pairs. All of an unbounded piece's pairs pass, so it is only as long as a
    // first k-th needs: 4k rows, at least 64. A longer one only holds more: the time does not move
    // from 1k to 1M probes. Later pieces pass about k a row.
    // SIRIUS_VSS_RUNNING_BOUND=<rows> sets the first piece for any lists, 0 turns it off.
    // A single list of FLOAT16 rows or INT8 codes takes no sample on the device either: its codes
    // give each row's bound after the first piece (see hold_codes_pairs, below). Exact, with no
    // FP32 read for the bound. Lossless byte rows keep the seed: measured slower without it, at
    // every probe count. Under INT8 a seed is not just slower where rows sit closer than the code
    // error: the sample's k-th is a distance between clusters of rows, and the first piece then
    // passes about every row, more pairs at once than the device holds.
    // The first piece's pairs all pass, so a device too full for their buffer keeps the seed too.
    // SIRIUS_VSS_F16_NO_SEED=0 and SIRIUS_VSS_INT8_NO_SEED=0 keep the seed here too, and setting
    // SIRIUS_VSS_SEED or SIRIUS_VSS_RUNNING_BOUND asks for the schedule they name.
    auto const unbounded_piece_rows = [&] { return std::max<std::int64_t>(4 * k_join, 64); };
    auto const switched_on          = [](char const* name) {
      auto const* v = std::getenv(name);
      return v == nullptr || std::string_view{v} != "0";
    };
    s.list_no_seed =
      _lists != nullptr && _lists->offsets.size() == 2 && !radius_join && !ip &&
      st.earlier_cut == nullptr && seed_switch.empty() &&
      std::getenv("SIRIUS_VSS_RUNNING_BOUND") == nullptr &&
      static_cast<std::size_t>(n_left * unbounded_piece_rows()) * 20 + (std::size_t{1} << 28) <=
        mem_space->get_available_memory(stream) &&
      (s.codes_int8 ? switched_on("SIRIUS_VSS_INT8_NO_SEED")
                    : !s.int8_search && _lists->encoding == vss::list_encoding::float16 &&
                        switched_on("SIRIUS_VSS_F16_NO_SEED"));
    s.running_bound_rows = [&] {
      if (auto const* v = std::getenv("SIRIUS_VSS_RUNNING_BOUND"); v != nullptr) {
        return std::max<std::int64_t>(0, std::atoll(v));
      }
      if (_lists == nullptr || _lists->offsets.size() != 2) { return std::int64_t{0}; }
      constexpr std::int64_t kFirstPiecePairs = std::int64_t{1} << 24;
      auto const rows                         = std::max<std::int64_t>(n_left, 1);
      auto const at_least                     = std::max<std::int64_t>(4 * k_join, 64);
      // The seed is the k-th of max(kSeedSample, 8k) sample rows (seed_rows), so about k / that of
      // a piece's rows pass it.
      auto const sample = std::max<std::int64_t>(vss::kSeedSample, 8 * k_join);
      // The upper bounds give way to at_least for a large k (std::clamp needs lo <= hi).
      return _lists->tier == cucascade::memory::Tier::GPU && !s.list_no_seed
               ? std::clamp<std::int64_t>(
                   kFirstPiecePairs / rows * sample / std::max<std::int64_t>(k_join, 1),
                   at_least,
                   std::max<std::int64_t>(at_least, 10'000))
               : unbounded_piece_rows();
    }();
    // Lists in host memory have no device rows to sample; with the bound lowered as it goes, their
    // sweep starts from an unbounded first piece instead, which serves as the sample.
    // The seed's sample grows with k (seed_rows), so any k is seeded; unseeded, the sweep would
    // rank every row first, a full GEMM and selection.
    bool const seedable =
      s.int8_search && !radius_join &&
      (_lists->tier == cucascade::memory::Tier::GPU || s.running_bound_rows > 0) && seed_enabled &&
      (!s.codes_int8 || large_partitions || s.running_bound_rows > 0 || seed_forced);
    s.bounded = s.int8_search && (s.n_probes > 1 || radius_join || s.codes_int8 || seedable) &&
                vss::bound_filter_int8_supports(dim, s.codes_int8) && bound_gemm_enabled;
    // FLOAT16 lists that kept their FP32 rows get the same two sweeps with the half-precision
    // GEMM, and an exact answer: sweep 0's nearest-cluster answers are re-scored in FP32 only to
    // give each row a bound (their largest distance) and then dropped, and sweep 1 searches every
    // routed cluster, nearest one included, keeping pairs whose FP16 distance is within the bound
    // plus the FP16 rounding slack. What passes is re-scored in FP32 before it is merged, and ids
    // stay layout rows until the end, where the re-scoring needs them.
    // A scanned corpus has no lists, but every chunk it stages can be coded on the device and
    // searched the same way: sweep 0 ranks each row's nearest cluster in FP32 and re-scores that
    // answer exactly, so its largest distance bounds the row; sweep 1 codes each staged chunk to
    // FLOAT16 and filters every routed cluster under the bound, re-scoring what passes from the
    // chunk's FP32 rows before the chunk is released. Deep10M self-join (k 10, 32 probes) spent 82
    // % of its GPU time in the FP32 GEMM and the top-k selection of the ranked search this
    // replaces. With one probe sweep 0 is the whole search already, and sweep 1 would only repeat
    // it.
    // A radius join takes it only over a corpus stored in half precision, whose rows it allows
    // for (half_radius_flush()); over FP32 rows it keeps the exact radius search. Its radius is
    // every row's bound and it runs sweep 1 alone, so one probe takes it too.
    // A corpus row past half's range (an infinite rounding error on record) leaves a search over
    // half-rounded rows nothing to filter or rank it with: the block searches the FP32 rows, as
    // for a probe row past that range below.
    bool const corpus_in_f16_range =
      std::all_of(_op._half_chunk_error.begin(), _op._half_chunk_error.end(), [](float e) {
        return e < std::numeric_limits<float>::infinity();
      });
    bool const half_radius =
      radius_join && _op._half_error_column.has_value() && !keyed && !best_only;
    bool const scan_f16_shape = _lists == nullptr && !s.int8_search && gemm_search_enabled() &&
                                bound_gemm_enabled && l2 && corpus_in_f16_range &&
                                (!radius_join || half_radius) && st.earlier_cut == nullptr &&
                                (s.n_probes > 1 || radius_join) &&
                                vss::bound_filter_f16_supports(dim) && scan_bounded_enabled();
    bool const f16_lists_shape =
      !s.int8_search && gemm_search_enabled() && _lists != nullptr &&
      _lists->encoding == vss::list_encoding::float16 && _lists->has_exact_rows() &&
      (s.search_metric == cuvs::distance::DistanceType::L2Expanded ||
       s.search_metric == cuvs::distance::DistanceType::L2SqrtExpanded || ip) &&
      vss::bound_filter_f16_supports(dim) && bound_gemm_enabled;
    // The probe is rounded like the rows, with its rounded norms and its own rounding error. A
    // probe row past half's range (a component of 65520 or more becomes infinite) would make its
    // pairs' filter values infinite or NaN, which no limit admits: its true pairs would be dropped
    // with no error. So the probe rows are held to the rows' own check (kmeans_functions.cpp: a
    // norm under 65504), and a batch with one outside it is searched in FP32 instead: a scanned
    // corpus from its staged FP32 chunks, FLOAT16 lists from their kept FP32 rows.
    bool probe_in_f16_range = true;
    if (!scan_f16_shape) { block_rows_to_device(); }
    if (scan_f16_shape || f16_lists_shape) { probe_in_f16_range = code_probe_f16(); }
    if (probe_in_f16_range && s.probe_half_error && _op._route_column) { use_recorded_probe_errors(); }
    s.scan_f16    = scan_f16_shape && probe_in_f16_range;
    s.f16_bounded = s.scan_f16 || (f16_lists_shape && probe_in_f16_range);
    if (_op._half_error_column) {
      // The corpus's vector column holds the rows' half copies. Only the bounded search over a
      // scanned corpus allows for what they lost; any other would score the copies as the rows.
      // A block that search does not take (a probe row outside half's range, one probe of a top-k
      // join, the bounded search switched off, an earlier_by cut) reads the batches' FP32 column
      // instead, as it would a corpus stored in full precision.
      if ((pair_step != nullptr || building_for_pairs) && !half_radius) {
        throw std::runtime_error(
          "[sirius_physical_vector_join_stream] the corpus was stored in half precision beside its "
          "FP32 rows (the general mode), which a join run as pair tasks does not read; set "
          "SIRIUS_VSS_TIER_HALF=0 for this join");
      }
      if (!s.scan_f16 && !_op._corpus_exact) {
        throw std::runtime_error(
          "[sirius_physical_vector_join_stream] the corpus was stored in half precision with its "
          "FP32 rows in arrival order beside it (the general mode), which the bounded "
          "half-precision search reads, and this block cannot take that search: a probe or corpus "
          "row lies outside half precision's range. SIRIUS_VSS_HALF_SIDE=0 keeps the FP32 rows in "
          "the corpus batches, which any search can read");
      }
      if (!s.scan_f16 && _op._route_column) { search_fp32_rows(); }
      // Every corpus row equal to its half copy (each chunk's largest rounding error zero): the
      // half rows are the rows, and the block searches them as a corpus stored in half precision
      // without the intervals, their log or a settle.
      bool const corpus_exact =
        std::all_of(_op._half_chunk_error.begin(), _op._half_chunk_error.end(), [](float e) {
          return e == 0.f;
        });
      s.half_intervals = s.scan_f16 && !corpus_exact;
      s.fp32_corpus    = !s.scan_f16;
      if (s.half_intervals && s.f16_bounded && !radius_join) { start_prefix_filter(); }
      // The candidates' re-score would bring FP32 probe rows over from the host, a gather and a
      // copy per chunk. It reads the half copies the device already holds instead, as it does
      // for rows that equal them (probe_exact_in_half), and the intervals allow for what those
      // lost as they do for the corpus rows'. SIRIUS_VSS_RESCORE_FROM_HALF=0 keeps the host rows.
      // A k-NN block whose rows found no host room re-scores the same half copies: a pair the
      // settle does not read then reports the distance it would on the host, zero for a row and
      // itself. A radius join's pair tasks hold their rows on the device and keep the FP32 rows.
      static bool const from_half_on = [] {
        auto const* v = std::getenv("SIRIUS_VSS_RESCORE_FROM_HALF");
        return v == nullptr || std::string_view{v} != "0";
      }();
      // Probe rows that are half copies (carried_routes()) are re-scored as such wherever they are.
      if (s.half_intervals && !s.probe_exact_in_half && s.probe_f16.has_value() &&
          ((from_half_on && (st.probe_rows_on_host || !radius_join)) || _op._route_column)) {
        s.half_probe = true;
        w.half_probe_error.resize(static_cast<std::size_t>(n_left));
        CUDF_CUDA_TRY(cudaMemcpyAsync(w.half_probe_error.data(),
                                      s.probe_half_error->data(),
                                      w.half_probe_error.size() * sizeof(float),
                                      cudaMemcpyDeviceToHost,
                                      stream.get()));
        stream.sync();
      }
    }
    // FLOAT16 lists the bounded search does not answer (a cosine join over rows as they are, a
    // probe row past half's range, the bounded search switched off): their chunks are staged from
    // the kept FP32 rows, in layout order, so the FP32 search scores what the rows hold. Over the
    // half rows it would be exact for the rounded rows, and report their distances.
    if (_lists != nullptr && _lists->encoding == vss::list_encoding::float16 && !s.f16_bounded) {
      if (!_lists->has_exact_rows()) {
        throw std::runtime_error(
          "[sirius_physical_vector_join_stream] these float16 cluster lists kept no FP32 rows, "
          "which a " +
          _request.metric +
          " join outside the bounded search reads; rebuild the lists with storage => 'float32'");
      }
      s.exact_lists_corpus.emplace(*_lists, /*exact_rows=*/true);
    }
    if (s.first_met && !s.scan_f16) {
      // The rows lead with their first-met cluster and the search that reads it that way is off (a
      // probe row outside half's range): any cluster's k-th bounds a row, so the other searches
      // stand, with the room their own first sweep needs.
      s.first_met = false;
      if (routed_queries) {
        routed_queries->resize(
          static_cast<std::size_t>(
            (st.probe_rows_on_host ? std::min(s.max_nearest, kFirstMetPieceRows) : s.max_routed) *
            dim),
          stream);
      }
    }
    s.any_bounded = s.bounded || s.f16_bounded;
    // FP16 and INT8 lists filter with inexact distances: their bounded search keeps layout rows as
    // ids and re-scores every candidate in FP32 from the kept rows. Unseeded, they search the
    // nearest cluster again in sweep 1 (sweep 0 only sets the bound). INT8 filters in code space,
    // under a per-row limit derived from the FP32 bound and both sides' coding errors.
    s.rescore = s.f16_bounded || s.codes_int8;
    // A radius join whose score is never read keeps the filter's verdict where it already proves
    // the pair is inside the radius, and re-scores only the rest.
    // Inner-product threshold joins re-score every pair.
    s.skip_certain =
      radius_join && s.rescore && !_request.score_read && !best_only && !ip && !s.half_intervals;
    keep_from_plan();
    s.sqrt_at_end =
      s.any_bounded && s.search_metric == cuvs::distance::DistanceType::L2SqrtExpanded;
    // Lists on the device run sweep 0 -- each row's nearest cluster, which only sets the bounded
    // sweep's starting bound -- as a bounded search too, a few grouped launches instead of a GEMM
    // and a selection per cluster. Its own bound comes from the first kSeedSample rows of that
    // cluster: their k-th smallest distance, which for INT8 codes and FLOAT16 rows is first raised
    // by both sides' coding or rounding error so it bounds the FP32 distance. What passes is merged
    // (re-scored in FP32 where the rows are inexact), so sweep 1 starts from the nearest cluster's
    // exact k-th and need not search that cluster again. SIRIUS_VSS_SEED=0 keeps the GEMM.
    // The seed is CUDA-core work per probe row (a warp per row against a quarter of its nearest
    // cluster, at most kSeedSample rows); ranking each row's nearest cluster on the tensor cores
    // instead (gemm_f16_topk below, as host lists do) costs a GEMM and a selection per (task,
    // cluster) slice plus a second search of that cluster in sweep 1. So the seed pays while the
    // slices carry little seed work -- few probe rows a cluster, as in a small probe batch -- and
    // the ranked pass once they carry much. A task over clustered FLOAT16 lists on the device ranks
    // when its mean seed work per slice (nearest-cluster probe rows x sample rows x width) reaches
    // SIRIUS_VSS_SWEEP0_SLICE_MACS. SIRIUS_VSS_SWEEP0=seed | ranked forces either;
    // SIRIUS_VSS_SEED=0 still means the grouped CUDA-core ranking (nearest_cluster_topk).
    s.ranked_sweep0 = false;
    if (s.f16_bounded && _lists != nullptr && _lists->tier == cucascade::memory::Tier::GPU &&
        _lists->offsets.size() > 2 && s.running_bound_rows == 0 && !radius_join && !ip &&
        seed_enabled && s.probe_f16) {
      auto const* sw = std::getenv("SIRIUS_VSS_SWEEP0");
      std::string_view const how{sw == nullptr ? "auto" : sw};
      auto const floor    = std::max<std::int64_t>(64, 8 * k_join);
      double seed_macs    = 0;
      std::int64_t slices = 0;
      for (std::size_t c = 0; c + 1 < _lists->offsets.size(); ++c) {
        auto const rows = nearest_edges[c];
        if (rows == 0) { continue; }
        auto const size   = _lists->offsets[c + 1] - _lists->offsets[c];
        auto const sample = std::min<std::int64_t>(
          size,
          std::clamp<std::int64_t>(
            size / 4, floor, std::max<std::int64_t>(floor, vss::kSeedSample)));
        seed_macs += static_cast<double>(rows) * static_cast<double>(sample) * dim;
        ++slices;
      }
      auto const* t          = std::getenv("SIRIUS_VSS_SWEEP0_SLICE_MACS");
      double const threshold = t != nullptr ? std::atof(t) : kSweep0RankedSliceMacs;
      s.ranked_sweep0 = how == "ranked" || (how != "seed" && slices > 0 &&
                                            seed_macs >= threshold * static_cast<double>(slices));
      if (dbg) {
        std::fprintf(stderr,
                     "[vecjoin-phase] sweep-0 rule: %lld probe rows over %lld nearest slices, "
                     "seed work %.3g MACs a slice (ranked from %.3g, SIRIUS_VSS_SWEEP0=%s): %s\n",
                     static_cast<long long>(n_left),
                     static_cast<long long>(slices),
                     slices > 0 ? seed_macs / static_cast<double>(slices) : 0.0,
                     threshold,
                     std::string(how).c_str(),
                     s.ranked_sweep0 ? "ranked" : "seed");
      }
    }
    bool const seed_f16 =
      s.f16_bounded && _lists != nullptr && !radius_join &&
      (_lists->tier == cucascade::memory::Tier::GPU || s.running_bound_rows > 0) && seed_enabled &&
      !s.ranked_sweep0;
    s.seed = (s.bounded && seedable) || seed_f16;
    // Unseeded, sweep 0 ranks each row's nearest cluster on the half-precision tensor cores from
    // the stored rows; only the bound it leaves is used.
    // SIRIUS_VSS_F16_GEMM=0 widens the rows and ranks them with the FP32 GEMM instead.
    // An inner-product join keeps to the searches it was verified on: the seed, the bounded
    // filter, and the FP32 GEMM ranking of an unseeded sweep 0.
    s.f16_sweep0 = s.f16_bounded && !s.scan_f16 && !s.seed && !ip && [] {
      auto const* v = std::getenv("SIRIUS_VSS_F16_GEMM");
      return v == nullptr || std::string_view{v} != "0";
    }();
    // That bound comes from the codes alone, with no FP32 read, across PCIe when the rows are in
    // host memory. Row r's k pairs of sweep 0 are distinct, and the largest of their codes is
    // c_(k), so all k have c(r, s) <= c_(k), hence delta(r, s) <= U_r(c_(k)) (the lemma above
    // gap_trim), which therefore bounds delta*_r and may stand as b_r wherever their re-scored k-th
    // did. It is never below that k-th, so what a re-scored bound keeps it keeps too. U_r holds for
    // sweep 0's codes as for the filter's, in all of its kernels, with N = |q^| + max|x^|:
    //  1. A product of two halves has at most 22 significant bits and is at least 2^-48: exact in
    //     FP32, with no denormal.
    //  2. The tensor cores do not round each addition as IEEE does: a step aligns 8 products and
    //     the running sum to the largest exponent, keeps 24 fractional bits by truncation toward
    //     zero and rounds toward zero, so a dot's error is at most 1.25 d u |q^| |x^|, u = 2^-24
    //     (1.123 d u is the worst measured on sm_86).
    //  3. c doubles that, adds the two FP32 norms' errors and the last additions: at most
    //     (5d/8 + d/32 + 8) u N^2 with 4 |q^| |x^| <= N^2, inside eta_r = 2 d u N^2. Clamping at 0
    //     only raises c. So |q^ - x^|^2 <= c + eta_r, with room left of about 1.34 d u N^2.
    //  4. |q - x| <= |q^ - x^| + e_r + e by the triangle inequality.
    //  5. The re-score is at most |q - x|^2 (1 + (d/32 + 7) u), one lane's FMA chain, 5 shuffle
    //     additions and the subtraction, which 2^-20 and the room in (3) cover for d >= 16.
    // A row with a miss in sweep 0 has an infinite c_(k), which stays infinite.
    // SIRIUS_VSS_SWEEP0_CODE_BOUND=0 re-scores the k pairs instead.
    s.sweep0_bound_from_codes = s.f16_sweep0 && !radius_join && [] {
      auto const* v = std::getenv("SIRIUS_VSS_SWEEP0_CODE_BOUND");
      return v == nullptr || std::string_view{v} != "0";
    }();
    if (s.f16_sweep0 && !building_for_pairs) {
      routed_f16.emplace(static_cast<std::size_t>(s.max_routed * dim), stream, mr);
      routed_sqf.emplace(static_cast<std::size_t>(s.max_routed), stream, mr);
    }
    if (s.f16_bounded) {
      // The probe was rounded above, and is within half's range.
      if (ip) {
        // The filter kernels compute |q|^2 + |x|^2 - 2 q.x from the norms they are handed: with
        // zeros on both sides that is -2 q.x, the inner-product distance, exactly.
        s.ip_probe_zero_sq.emplace(static_cast<std::size_t>(n_left), stream, mr);
        CUDF_CUDA_TRY(cudaMemsetAsync(
          s.ip_probe_zero_sq->data(), 0, s.ip_probe_zero_sq->size() * sizeof(float), stream.get()));
        if (_lists != nullptr && !_lists->offsets.empty()) {
          s.ip_row_zero_sq.emplace(
            static_cast<std::size_t>(std::max<std::int64_t>(_lists->offsets.back(), 1)),
            stream,
            mr);
          CUDF_CUDA_TRY(cudaMemsetAsync(
            s.ip_row_zero_sq->data(), 0, s.ip_row_zero_sq->size() * sizeof(float), stream.get()));
        }
      }
    }
    // The kernels compare squared distances. An L2 radius is the largest D with sqrtf(D) <= eps,
    // so a re-scored pair is kept exactly when sqrtf of its FP32 distance is within eps.
    s.radius_bound = s.search_metric == cuvs::distance::DistanceType::L2SqrtExpanded
                       ? vss::half_tier::squared_radius_limit(s.search_radius)
                       : s.search_radius;
    // Gap-checked re-score (top-k joins over inexact rows only): before a stretch's candidates are
    // re-scored, each row's k-th FP32 distance is bounded from its k best codes and its running
    // top-k, and the candidates past the filter limit of that bound -- which cannot be in the row's
    // top-k -- are dropped without reading their FP32 rows. SIRIUS_VSS_GAP_RESCORE=0 re-scores
    // every candidate; SIRIUS_VSS_GAP_RESCORE_STATS=1 counts what it trims (also under the phase
    // debug).
    s.gap_rescore = s.rescore && !radius_join && [] {
      auto const* v = std::getenv("SIRIUS_VSS_GAP_RESCORE");
      return v == nullptr || std::string_view{v} != "0";
    }();
    s.gap_stats_on = s.gap_rescore && (dbg || [] {
                       auto const* v = std::getenv("SIRIUS_VSS_GAP_RESCORE_STATS");
                       return v != nullptr && std::string_view{v} == "1";
                     }());
    // With the lists on the device every slice's rows stay put, so a group's slices of one probe
    // tile at most are launched together, a few grouped launches in place of one per slice. A
    // Host-tier lists are staged a chunk at a time and released as the sweep moves on, so there
    // each slice launches at once.
    // SIRIUS_VSS_GROUP=0 launches each slice on its own.
    // A scanned chunk stays staged until its group is checked, so its slices group too.
    // With the CUTLASS tile kernel, lists staged from the host group as well: a chunk's slices are
    // launched together before the next chunk's copy starts, and checked before the chunk goes.
    bool const cutlass_tiles = s.f16_bounded && vss::bound_filter_f16_uses_cutlass(dim);
    s.group_launch =
      (s.scan_f16 ||
       (_lists != nullptr && (_lists->tier == cucascade::memory::Tier::GPU || cutlass_tiles))) &&
      [] {
        auto const* v = std::getenv("SIRIUS_VSS_GROUP");
        return v == nullptr || std::string_view{v} != "0";
      }();
    s.bounded_group = s.group_launch ? 256 : 64;
    // Which slices join the grouped launch. Narrow slices (<= 128 probe rows) always do. A wide
    // slice launched alone keeps its corpus tiles in L2 across its probe tiles, which pays when the
    // slice's GEMM is large and costs a launch when it is small; measured 2026-10-05: SIFT1M 10k x
    // 16 lists (156 probes x 977 rows per slice) went 15 -> 8 ms grouped, SIFT100M (98k-row lists)
    // and a 1M-probe self-join over 64 lists (250k probes x 15k rows) lost 3-13 % grouped. So a
    // wide slice joins the group when probes x rows is at most 4M. SIRIUS_VSS_GROUP_M_MAX and
    // SIRIUS_VSS_GROUP_WORK_MAX override. The CUTLASS kernel's grouped launch keeps a slice's rows
    // in L2 itself while they fit, so such a slice joins at any size; past that it reads them again
    // for every probe tile. 1M rows, 256-1,536 wide: slices up to half the L2 ran 0.98-1.03x their
    // lone launches, from 4 MB (6 MB L2) alone won by 1-15 %.
    auto const env_i64 = [](char const* name, std::int64_t dflt) {
      auto const* v = std::getenv(name);
      return v == nullptr ? dflt : std::max<std::int64_t>(0, std::atoll(v));
    };
    s.group_m_max      = env_i64("SIRIUS_VSS_GROUP_M_MAX", 128);
    s.group_work_max   = env_i64("SIRIUS_VSS_GROUP_WORK_MAX", 4'000'000);
    s.group_slice_rows = cutlass_tiles ? vss::bound_filter_f16_group_slice_bytes() / (dim * 2) : 0;
    s.hold_codes_pairs = s.list_no_seed && s.gap_rescore && s.running_bound_rows > 0;
    // A top-k join's pairs wait in the buffer for their FP32 re-score, and a flush needs far more
    // than the buffer holds: the re-score's and the merge's working space, about 64 B a pair beside
    // the buffer's 16. Next to device lists that leave little free, a full buffer cannot flush, and
    // on a corpus stored in cluster order, where a slice's pairs can themselves overflow the
    // buffer, the task runs out of memory on every retry. So when a flush would not fit, the
    // buffer's pairs move to pinned host blocks with no FP32 read and the sweep goes on; they come
    // back at the end of the task in pieces small enough to flush. A slice that alone would need a
    // buffer past what the device has is cut in two instead.
    // Exactness, in the notation of the lemma above gap_trim. A moved pair is not in the
    // accumulator and keeps its code. moved_codes holds row r's k smallest codes among all moved
    // pairs, those trimmed since included. They are k distinct pairs, as a row visits a cluster
    // once and a rollback discards what was not committed, each with delta <= U_r(c_(k)), so
    // min(b_r, U_r(c_(k))) >= delta*_r may stand as b_r, whether or not earlier flushes filled the
    // accumulator: those pairs are not in moved_codes, and they only lower b_r. A pair past its
    // limit has delta > b_r >= delta*_r, strictly past the k-th, and is dropped. One float a row
    // would not do: j pairs of one move could not count with k - j of a later one, the buffer being
    // empty between them. Every pair kept goes through flush as any other does, whose merge takes
    // the k smallest, so the answer is what flushing the whole buffer gives, up to which of several
    // pairs tied at exactly the k-th it keeps.
    // What waits on the host can reach probes x rows x 16 B when limits drop nothing, as in a large
    // group of duplicates, so the blocks have a budget, shared by the join's tasks. Past it the
    // pairs flush where they are if that fits, which the argument above allows: they stay among
    // moved_codes' distinct pairs and leave the buffer. If it does not fit the query fails, with
    // the numbers, instead of pinning until the process is killed.
    // The shape is an FP16 sweep 1 over lists, which starts from a bound its codes gave and holds
    // no pair yet. SIRIUS_VSS_PAIRS_TO_HOST=0 turns it off. For tests: =force moves after every
    // group and cuts every slice that overflows the buffer, =force_no_flush also takes any flush
    // past the budget not to fit, and SIRIUS_VSS_PAIRS_TO_HOST_BUDGET sets the budget in bytes.
    std::string_view const pairs_to_host_setting = [] {
      auto const* v = std::getenv("SIRIUS_VSS_PAIRS_TO_HOST");
      return v == nullptr ? std::string_view{} : std::string_view{v};
    }();
    s.pairs_to_host        = s.sweep0_bound_from_codes && s.gap_rescore && !keyed && !best_only &&
                             st.earlier_cut == nullptr && s.running_bound_rows == 0 &&
                             pairs_to_host_setting != "0";
    s.budget_flush_refused = pairs_to_host_setting == "force_no_flush";
    s.pairs_to_host_forced =
      s.pairs_to_host && (pairs_to_host_setting == "force" || s.budget_flush_refused);
    // Pairs can wait on the host only on that one path. A scanned chunk, for one, stays staged
    // until its group has been checked, and its candidates are re-scored from those rows. But any
    // slice can be cut, each part flushed before the next: a large group of near duplicates passes
    // hundreds of millions of pairs in one slice, more than the device holds beside a large block.
    // INT8 codes can pass as many: where rows sit closer than the code error, the limit drops
    // nothing, and a piece is about all of its pairs.
    // The parts are pieces like the running bound's, disjoint rows with a flush between them, which
    // every bounded search already takes.
    s.cut_large_slices = s.any_bounded && pairs_to_host_setting != "0";
    s.slice_cuts_forced =
      s.cut_large_slices && (pairs_to_host_setting == "force" || s.budget_flush_refused);
    s.pair_budget = s.pairs_to_host ? _op.host_pair_budget() : 0;
    if (dbg) {
      std::fprintf(stderr,
                   "[vecjoin-phase] paths: sweep-0 bound from codes %d, pairs to host %d, single "
                   "list without a seed %d\n",
                   static_cast<int>(s.sweep0_bound_from_codes),
                   static_cast<int>(s.pairs_to_host),
                   static_cast<int>(s.hold_codes_pairs));
    }

    w.running_piece = s.running_bound_rows;

    // Lists that did not fit the device are read by the same searches: a sweep that reads the
    // lists in place copies each needed chunk's stored rows in as they are, still compact, and
    // points the search at the copy. Four rows of slack, as on the device.
    s.lists_on_host = _lists != nullptr && _lists->tier == cucascade::memory::Tier::HOST;
    // The per-row norms the searches read (INT32 for byte rows, FP32 for half rows) are copied in
    // behind the rows, so lists on the host keep none of their size on the device.
    // An inner product's filter reads zeros in their place (see probe_filter_sq).
    s.list_norms = _lists == nullptr  ? nullptr
                   : s.ip_row_zero_sq ? static_cast<void const*>(s.ip_row_zero_sq->data())
                   : _lists->encoding == vss::list_encoding::float16
                     ? (_lists->row_sq_f32 ? _lists->row_sq_f32->data() : nullptr)
                     : (_lists->row_sq ? _lists->row_sq->data() : nullptr);

    // Sweep 0 of a bounded search only reads each row's nearest cluster, so only the chunks
    // holding one; with few probe rows that is a small part of what sweep 1 reads.
    if (s.any_bounded) {
      for (auto const j : s.needed_chunks) {
        for (auto const& slice : runs_of(j)) {
          if (nearest_edges[static_cast<std::size_t>(slice.cluster)] > 0) {
            s.nearest_chunks.push_back(j);
            break;
          }
        }
      }
    }

    // Probe blocks are sized to share the device, so only a lone small one keeps chunks: a ~1M-row
    // task that kept them filled the device and ran out of memory in sweep 1.
    bool const small_lone_block = block != nullptr && _op._planned_blocks == 1 &&
                                  _op.estimate_for_rows(static_cast<std::size_t>(block->rows)) <=
                                    mem_space->get_max_memory() / 8;
    s.keep_chunks               = s.lists_on_host && s.any_bounded && !radius_join &&
                                  (block == nullptr || small_lone_block) && [] {
                      auto const* v = std::getenv("SIRIUS_VSS_KEEP_LIST_CHUNKS");
                      return v == nullptr || std::strcmp(v, "0") != 0;
                    }();

    // A seeded sweep 0 over lists on the device is each row's exact join with its nearest cluster,
    // run as the exact join runs: the sample's seed bounds the first stretch of the cluster (the
    // sample itself), and what passes is merged before the next stretch, so each row's bound falls
    // to the k-th of all the cluster rows filtered so far. Each stretch is as long as all those
    // before it, so about k pairs a row pass each one; under the seed alone a cluster's every
    // sample's worth of rows passes about k (Deep10M at 4,096 clusters, 1M probes: 1.7x (FP16) and
    // 2.3x (INT8) the pairs of the unseeded sweep). Stretch i of every cluster is filtered in one
    // round of grouped launches, and the rounds merge in between. SIRIUS_VSS_SEED_TIGHTEN=0 filters
    // each cluster whole under the seed. Lists in host memory, and the running bound, keep their
    // own schedule.
    s.stretch_sweep0 = s.seed && !s.lists_on_host && s.running_bound_rows == 0 && [] {
      auto const* v = std::getenv("SIRIUS_VSS_SEED_TIGHTEN");
      return v == nullptr || std::string_view{v} != "0";
    }();
  }

  /// The probe in the lists' codes, with its norms; a probe with a non-byte value leaves the search
  /// to the FP32 rows.
  void code_probe_int8()
  {
    if (s.int8_search && !s.codes_int8) {
      rmm::device_uvector<unsigned long long> non_bytes(1, stream, mr);
      CUDF_CUDA_TRY(cudaMemsetAsync(non_bytes.data(), 0, sizeof(unsigned long long), stream.get()));
      vss::count_non_uint8(s.search_queries.data_handle(), n_left * dim, non_bytes.data(), stream);
      unsigned long long non_bytes_host = 0;
      CUDF_CUDA_TRY(cudaMemcpyAsync(&non_bytes_host,
                                    non_bytes.data(),
                                    sizeof(non_bytes_host),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      stream.sync();
      s.int8_search = non_bytes_host == 0;
    }
    if (s.int8_search) {
      s.probe_i8.emplace(static_cast<std::size_t>(n_left * dim), stream, mr);
      s.probe_sq.emplace(static_cast<std::size_t>(n_left), stream, mr);
      if (!building_for_pairs) {
        routed_i8.emplace(static_cast<std::size_t>(s.max_routed * dim), stream, mr);
        routed_sq.emplace(static_cast<std::size_t>(s.max_routed), stream, mr);
      }
      if (s.codes_int8) {
        // The probe gets the lists' codes too, and its own exact coding error per row -- rotated
        // first, like the rows, when the lists were (the FP32 re-score keeps the unrotated probe).
        s.probe_code_error.emplace(static_cast<std::size_t>(n_left), stream, mr);
        if (_lists->code_rotation) {
          s.rotated_probe.emplace(static_cast<std::size_t>(n_left * dim), stream, mr);
          vss::apply_code_rotation(
            vss::code_rotation_ref{_lists->code_rotation->data(), _lists->code_rotation_structured},
            s.search_queries.data_handle(),
            n_left,
            dim,
            s.rotated_probe->data(),
            stream);
        }
        {
          rmm::device_uvector<unsigned long long> tiny(1, stream, mr);
          CUDF_CUDA_TRY(cudaMemsetAsync(tiny.data(), 0, sizeof(unsigned long long), stream.get()));
          vss::count_tiny_nonzero(
            s.rotated_probe ? s.rotated_probe->data() : s.search_queries.data_handle(),
            n_left * dim,
            tiny.data(),
            stream);
          unsigned long long n_tiny = 0;
          CUDF_CUDA_TRY(cudaMemcpyAsync(
            &n_tiny, tiny.data(), sizeof(n_tiny), cudaMemcpyDeviceToHost, stream.get()));
          stream.synchronize();
          if (n_tiny != 0) {
            throw std::invalid_argument(
              "INT8 lists: " + std::to_string(n_tiny) +
              " nonzero probe component(s) are below 2^-63 in magnitude, outside the codes' error "
              "bound; use lists stored as 'float32' or 'float16'");
          }
        }
        vss::quantize_rows_int8(
          s.rotated_probe ? s.rotated_probe->data() : s.search_queries.data_handle(),
          n_left,
          dim,
          static_cast<float const*>(_lists->code_offset->data()),
          _lists->code_scale,
          s.probe_i8->data(),
          s.probe_code_error->data(),
          nullptr,
          stream,
          vss::code_rotation_slack(
            vss::code_rotation_ref{_lists->code_rotation ? _lists->code_rotation->data() : nullptr,
                                   _lists->code_rotation_structured},
            dim));
      } else {
        vss::narrow_to_shifted_int8(
          s.search_queries.data_handle(), n_left * dim, s.probe_i8->data(), stream);
      }
      vss::int8_row_sq_norms(s.probe_i8->data(), n_left, dim, s.probe_sq->data(), stream);
    }
  }

  /// A block of half copies (carried_routes()) that the FP32 search takes reads its FP32 rows in
  /// their place: the copies are not the rows, and are infinite or NaN where a row is past half's
  /// range.
  void search_fp32_rows()
  {
    if (!st.block_probe) {
      throw std::logic_error(
        "[sirius_physical_vector_join_stream] a probe chunk of half copies searched in FP32");
    }
    // A piece at a time, so the host holds a bounded buffer outside its pool, not the block.
    auto const ids        = block_corpus_rows();
    auto const row_floats = static_cast<std::size_t>(dim);
    auto const piece =
      std::max<std::size_t>(1, (std::size_t{64} << 20) / (row_floats * sizeof(float)));
    std::vector<float> rows(std::min(piece, ids.size()) * row_floats);
    std::vector<std::int64_t> part;
    for (std::size_t at = 0; at < ids.size(); at += piece) {
      auto const n = std::min(piece, ids.size() - at);
      part.assign(ids.begin() + static_cast<std::ptrdiff_t>(at),
                  ids.begin() + static_cast<std::ptrdiff_t>(at + n));
      w.half_read_seconds += read_fp32_rows(part, rows.data());
      // From a pageable buffer: the call returns once the piece is copied out of it.
      CUDF_CUDA_TRY(cudaMemcpyAsync(st.block_probe->data() + at * row_floats,
                                    rows.data(),
                                    n * row_floats * sizeof(float),
                                    cudaMemcpyHostToDevice,
                                    stream.get()));
    }
    if (s.unit_probe) {
      vss::normalize_rows(st.queries.data_handle(), n_left, dim, s.unit_probe->data(), stream);
    }
  }

  /// The probe rounded to FP16, with its norms and rounding error. False, with its FP32 rows on the
  /// device, when a row is outside FP16's range.
  /// A probe block read from the corpus scan's half-precision batches (carried_routes()) holds its
  /// rows' half copies, which measure no rounding error: each row's own is on record. The bounds
  /// and limits that count the probe rows' errors read these.
  void use_recorded_probe_errors()
  {
    auto const rows = block_corpus_rows();
    std::vector<float> error(rows.size());
    float largest = 0.f;
    for (std::size_t r = 0; r < rows.size(); ++r) {
      error[r] = _op._half_row_error[static_cast<std::size_t>(rows[r])];
      largest  = std::max(largest, error[r]);
    }
    // From a pageable vector, so the copy has completed when the call returns.
    CUDF_CUDA_TRY(cudaMemcpyAsync(s.probe_half_error->data(),
                                  error.data(),
                                  error.size() * sizeof(float),
                                  cudaMemcpyHostToDevice,
                                  stream.get()));
    s.probe_half_error_max = largest;
    s.probe_exact_in_half  = s.probe_exact_in_half && largest == 0.f;
  }

  /// What a bound from this block's rows to chunk @p j's half rows allows for: the chunk's largest
  /// rounding error, and the block's own when its rows are half copies too.
  [[nodiscard]] float bound_rounding(std::size_t j) const
  {
    return _op._half_chunk_error[j] + (_op._route_column ? s.probe_half_error_max : 0.f);
  }

  [[nodiscard]] bool code_probe_f16()
  {
    s.probe_f16.emplace(static_cast<std::size_t>(n_left * dim), stream, mr);
    s.probe_sqf.emplace(static_cast<std::size_t>(n_left), stream, mr);
    s.probe_half_error.emplace(static_cast<std::size_t>(n_left), stream, mr);
    rmm::device_uvector<unsigned int> max_sq_bits(1, stream, mr);
    CUDF_CUDA_TRY(cudaMemsetAsync(max_sq_bits.data(), 0, sizeof(unsigned int), stream.get()));
    rmm::device_uvector<unsigned long long> probe_tiny(1, stream, mr);
    CUDF_CUDA_TRY(cudaMemsetAsync(probe_tiny.data(), 0, sizeof(unsigned long long), stream.get()));
    rmm::device_uvector<unsigned int> max_error_bits(1, stream, mr);
    CUDF_CUDA_TRY(cudaMemsetAsync(max_error_bits.data(), 0, sizeof(unsigned int), stream.get()));
    if (st.probe_rows_on_host) {
      for_each_host_piece([&](float const* rows, std::int64_t at, std::int64_t n) {
        vss::count_tiny_nonzero(rows, n * dim, probe_tiny.data(), stream);
        vss::narrow_to_float16(rows, n * dim, s.probe_f16->data() + at * dim, stream);
        vss::half_rows_norms(rows,
                             s.probe_f16->data() + at * dim,
                             n,
                             dim,
                             s.probe_sqf->data() + at,
                             s.probe_half_error->data() + at,
                             max_error_bits.data(),
                             max_sq_bits.data(),
                             stream);
      });
    } else {
      vss::count_tiny_nonzero(
        s.search_queries.data_handle(), n_left * dim, probe_tiny.data(), stream);
      vss::narrow_to_float16(
        s.search_queries.data_handle(), n_left * dim, s.probe_f16->data(), stream);
      vss::half_rows_norms(s.search_queries.data_handle(),
                           s.probe_f16->data(),
                           n_left,
                           dim,
                           s.probe_sqf->data(),
                           s.probe_half_error->data(),
                           max_error_bits.data(),
                           max_sq_bits.data(),
                           stream);
    }
    unsigned int bits       = 0;
    unsigned int error_bits = 0;
    unsigned long long tiny = 0;
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      &error_bits, max_error_bits.data(), sizeof(error_bits), cudaMemcpyDeviceToHost, stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      &bits, max_sq_bits.data(), sizeof(bits), cudaMemcpyDeviceToHost, stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      &tiny, probe_tiny.data(), sizeof(tiny), cudaMemcpyDeviceToHost, stream.get()));
    stream.sync();
    float max_sq = 0;
    std::memcpy(&max_sq, &bits, sizeof(max_sq));
    float const probe_norm_max = std::sqrt(max_sq);
    std::memcpy(&s.probe_half_error_max, &error_bits, sizeof(float));
    s.probe_norm_max = probe_norm_max;
    // The same holds for the probe rows: a block with a component below 2^-63 is searched in FP32.
    bool const in_range = probe_norm_max < 65504.f && tiny == 0;
    // The largest rounding error's bits: zero only when every row's error is exactly zero.
    s.probe_exact_in_half = in_range && error_bits == 0 && [] {
      auto const* v = std::getenv("SIRIUS_VSS_RESCORE_FROM_HALF");
      return v == nullptr || std::string_view{v} != "0";
    }();
    if (!in_range) {
      SIRIUS_LOG_INFO(
        "[sirius_physical_vector_join_stream] a probe row norm of {} is outside float16's "
        "range; searching this batch of {} rows in FP32",
        probe_norm_max,
        n_left);
      s.probe_f16.reset();
      s.probe_sqf.reset();
      s.probe_half_error.reset();
      // The FP32 search holds the block's rows on the device and gathers a cluster's worth of them,
      // which the model of a search over host rows does not hold: a block they do not fit beside
      // its steps is cut here, before it reads a chunk.
      if (block != nullptr && _op.scanned_model_applies()) {
        auto const extra = static_cast<std::size_t>(n_left + s.max_routed) *
                           static_cast<std::size_t>(dim) * sizeof(float);
        if (device_room() < extra + fp32_step_room()) {
          _op.cut_block_short_of_room(*join_in, "with its probe rows searched in FP32");
        }
      }
      block_rows_to_device();
    }
    return in_range;
  }

  /// The two-stage filter for this block, when the corpus's prefix basis was fitted: the probe
  /// rows' projections, from their FP32 rows. Without a basis, or with a projection outside
  /// half's range, the block filters in one stage.
  void start_prefix_filter()
  {
    auto const* rotation = _op._prefix_rotation.get();
    if (rotation == nullptr || rotation->prefix() >= dim) { return; }
    if (!rotation->fitted()) {
      SIRIUS_LOG_INFO(
        "[sirius_physical_vector_join_stream] no prefix basis was fitted for this corpus; "
        "filtering in one stage");
      return;
    }
    auto const t0 = std::chrono::steady_clock::now();
    auto const w_ = rotation->prefix();
    s.prefix_basis.emplace(rotation->to_device(stream, mr));
    s.probe_prefix.emplace(static_cast<std::size_t>(n_left * w_), stream, mr);
    s.probe_prefix_sq.emplace(static_cast<std::size_t>(n_left), stream, mr);
    s.probe_prefix_error.emplace(static_cast<std::size_t>(n_left), stream, mr);
    s.prefix_limit.emplace(static_cast<std::size_t>(n_left), stream, mr);
    rmm::device_uvector<unsigned int> maxima(2, stream, mr);
    CUDF_CUDA_TRY(cudaMemsetAsync(maxima.data(), 0, 2 * sizeof(unsigned int), stream.get()));
    vss::prefix_rows_out out;
    out.max_error_bits = maxima.data();
    out.max_sq_bits    = maxima.data() + 1;
    auto code = [&](float const* rows, std::int64_t at, std::int64_t n) {
      auto piece  = out;
      piece.error = s.probe_prefix_error->data() + at;
      piece.sq    = s.probe_prefix_sq->data() + at;
      vss::rotate_prefix_rows(
        *s.prefix_basis, rows, n, nullptr, s.probe_prefix->data() + at * w_, piece, res, stream, mr);
    };
    if (st.probe_rows_on_host) {
      for_each_host_piece(code);
    } else {
      code(s.search_queries.data_handle(), 0, n_left);
    }
    unsigned int bits[2] = {0, 0};
    CUDF_CUDA_TRY(
      cudaMemcpyAsync(bits, maxima.data(), sizeof(bits), cudaMemcpyDeviceToHost, stream.get()));
    stream.sync();
    float max_error = 0, max_sq = 0;
    std::memcpy(&max_error, &bits[0], sizeof(float));
    std::memcpy(&max_sq, &bits[1], sizeof(float));
    w.prefix_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!(max_error < std::numeric_limits<float>::infinity()) || !(std::sqrt(max_sq) < 65504.f)) {
      SIRIUS_LOG_INFO(
        "[sirius_physical_vector_join_stream] a probe row's prefix projection (norm {}, error {}) "
        "is outside float16's range; filtering this block of {} rows in one stage",
        std::sqrt(max_sq),
        max_error,
        n_left);
      s.probe_prefix.reset();
      s.probe_prefix_sq.reset();
      s.probe_prefix_error.reset();
      s.prefix_limit.reset();
      s.prefix_basis.reset();
      return;
    }
    auto const min_pairs = [] {
      auto const* v = std::getenv("SIRIUS_VSS_HALF_PREFIX_MIN_PAIRS");
      return v != nullptr ? std::strtoll(v, nullptr, 10) : vss::f16_prefix_filter::kMinPairs;
    }();
    auto const scratch_pairs = [] {
      auto const* v = std::getenv("SIRIUS_VSS_HALF_PREFIX_SCRATCH");
      return v != nullptr ? std::max<std::int64_t>(1, std::strtoll(v, nullptr, 10))
                          : vss::f16_prefix_filter::kScratch;
    }();
    s.prefix_filter =
      std::make_unique<vss::f16_prefix_filter>(w_, stream, mr, min_pairs, scratch_pairs);
    s.prefix_filter->set_probe(
      s.probe_prefix->data(), s.probe_prefix_sq->data(), s.prefix_limit->data());
  }

  /// The staged chunk's projections for the two-stage filter, from its half rows widened
  /// (@p chunk_data) and their rounding errors (chunk_error): the filter reads them until the next
  /// chunk. A chunk with a projection outside half's range is filtered in one stage.
  void stage_chunk_prefix(float const* chunk_data,
                          std::uint16_t const* half_rows,
                          std::int64_t chunk_n,
                          std::optional<rmm::device_uvector<std::uint16_t>>& rows_out,
                          std::optional<rmm::device_uvector<float>>& sq_out)
  {
    auto const t0 = std::chrono::steady_clock::now();
    auto const w_ = s.prefix_filter->width();
    rows_out.emplace(static_cast<std::size_t>(chunk_n * w_), stream, mr);
    sq_out.emplace(static_cast<std::size_t>(chunk_n), stream, mr);
    rmm::device_uvector<unsigned int> maxima(2, stream, mr);
    CUDF_CUDA_TRY(cudaMemsetAsync(maxima.data(), 0, 2 * sizeof(unsigned int), stream.get()));
    vss::prefix_rows_out out;
    out.sq             = sq_out->data();
    out.max_error_bits = maxima.data();
    out.max_sq_bits    = maxima.data() + 1;
    vss::rotate_prefix_rows(*s.prefix_basis,
                            chunk_data,
                            chunk_n,
                            chunk_error->data(),
                            rows_out->data(),
                            out,
                            res,
                            stream,
                            mr);
    unsigned int bits[2] = {0, 0};
    CUDF_CUDA_TRY(
      cudaMemcpyAsync(bits, maxima.data(), sizeof(bits), cudaMemcpyDeviceToHost, stream.get()));
    stream.sync();
    float max_sq = 0;
    std::memcpy(&row_prefix_error, &bits[0], sizeof(float));
    std::memcpy(&max_sq, &bits[1], sizeof(float));
    row_prefix_norm = std::sqrt(max_sq);
    w.prefix_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!(row_prefix_error < std::numeric_limits<float>::infinity()) ||
        !(row_prefix_norm < 65504.f)) {
      ++w.prefix_chunks_one_stage;
      rows_out.reset();
      sq_out.reset();
      return;
    }
    s.prefix_filter->set_corpus(half_rows, chunk_n, dim, rows_out->data(), sq_out->data());
  }

  void code_limits(float const* bound_rows, float* limit, bool lower)
  {
    if (s.codes_int8) {
      vss::int8_code_limit(bound_rows,
                           s.probe_code_error->data(),
                           _lists->code_error,
                           _lists->code_scale,
                           n_left,
                           limit,
                           stream,
                           lower);
    } else if (s.f16_bounded) {
      vss::float16_bound_limit(bound_rows,
                               s.probe_sqf->data(),
                               s.probe_half_error->data(),
                               row_half_error,
                               row_norm_max,
                               dim,
                               n_left,
                               limit,
                               stream,
                               lower,
                               ip);
    }
  }

  void refresh_code_limit(float const* bound_rows)
  {
    code_limits(bound_rows, code_limit_data(), false);
    // Stage 1's limit: the same bound over the projections (vss::f16_prefix_filter).
    if (s.prefix_filter && s.prefix_filter->corpus_prefix_rows() != nullptr) {
      vss::float16_bound_limit(bound_rows,
                               s.probe_prefix_sq->data(),
                               s.probe_prefix_error->data(),
                               row_prefix_error,
                               row_prefix_norm,
                               s.prefix_filter->width(),
                               n_left,
                               s.prefix_limit->data(),
                               stream);
    }
  }

  /// The filter limit this search reads. A scanned chunk's limit allows for that chunk's rounding,
  /// so a pair task keeps its own: the block's search state is the build's, read as it left it by
  /// every pair task of the block and by a retry.
  [[nodiscard]] float* code_limit_data()
  {
    if (pair_step == nullptr || !s.scan_f16) { return s.code_limit->data(); }
    if (!own_code_limit) { own_code_limit.emplace(static_cast<std::size_t>(n_left), stream, mr); }
    return own_code_limit->data();
  }

  // The probe norms the filter kernels read: zeros for an inner product (see above).
  [[nodiscard]] float const* probe_filter_sq()
  { return s.ip_probe_zero_sq ? s.ip_probe_zero_sq->data() : s.probe_sqf->data(); }

  // The terms the filter limit widens by (code_limits), turned around: a code distance as an
  // FP32 bound, exactly as the seeds raise theirs.
  [[nodiscard]] vss::code_bound_terms code_terms()
  {
    vss::code_bound_terms t{};
    if (s.codes_int8) {
      t.int8        = true;
      t.probe_error = s.probe_code_error->data();
      t.row_error   = _lists->code_error;
      t.scale       = _lists->code_scale;
    } else {
      t.probe_error   = s.probe_half_error->data();
      t.row_error     = row_half_error;
      t.probe_sq      = s.probe_sqf->data();
      t.row_norm      = row_norm_max;
      t.d             = dim;
      t.inner_product = ip;
    }
    return t;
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
  void gap_trim()
  {
    if (!s.gap_rescore || w.pending == 0) { return; }
    account_scope const in_stage{acct, in_sweep(vector_join_account::rescore_trim), true};
    auto const t0 = debug_mark();
    if (!w.gap_limit) { w.gap_limit.emplace(static_cast<std::size_t>(n_left), stream, mr); }
    vss::gap_rescore_bound(w.candidates->rows.data(),
                           w.candidates->distances.data(),
                           w.pending,
                           st.acc_distances->view().data<float>(),
                           n_left,
                           k_join,
                           s.bound->data(),
                           code_terms(),
                           w.gap_limit->data(),
                           stream,
                           mr);
    // In place: each row's limit is computed from its own bound alone.
    code_limits(w.gap_limit->data(), w.gap_limit->data(), false);
    w.pending = vss::keep_within_row_limit(w.candidates->rows.data(),
                                           w.candidates->ids.data(),
                                           w.candidates->distances.data(),
                                           w.pending,
                                           w.gap_limit->data(),
                                           n_left,
                                           k_join,
                                           s.gap_stats_on ? &w.gap_stats : nullptr,
                                           stream,
                                           mr);
    if (dbg) { w.trim_seconds += std::chrono::duration<double>(debug_mark() - t0).count(); }
  }

  // The candidates' FP32 distances, over host probe rows: their rows are brought over a slice of
  // the candidates at a time, each distinct row once, up to kRows of them. The rows and their
  // slots are read on the host, where each slice's copy starts from. Rows re-scored from their
  // half copies are widened from those on the device, wherever the FP32 rows are.
  void rescore_from_host_rows()
  {
    constexpr std::size_t kRescoreBytes = std::size_t{256} << 20;
    auto const row_bytes                = static_cast<std::size_t>(dim) * sizeof(float);
    auto const kRows                    = std::max<std::size_t>(1, kRescoreBytes / row_bytes);
    if (w.host_row_slot.empty()) { w.host_row_slot.assign(static_cast<std::size_t>(n_left), -1); }
    std::vector<std::int32_t> rows(static_cast<std::size_t>(w.pending));
    CUDF_CUDA_TRY(cudaMemcpyAsync(rows.data(),
                                  w.candidates->rows.data(),
                                  rows.size() * sizeof(std::int32_t),
                                  cudaMemcpyDeviceToHost,
                                  stream.get()));
    stream.sync();
    std::vector<std::int32_t> distinct;
    bool const from_half = (s.probe_exact_in_half || s.half_probe) && s.probe_f16.has_value();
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
        vss::gather_bytes(s.probe_f16->data(),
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
                             w.candidates->ids.data() + from,
                             w.candidates->distances.data() + from,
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
        stream.synchronize_no_throw();
        throw;
      }
      stream.sync();
      from = to;
    }
  }

  void flush()
  {
    if (w.pending == 0) { return; }
    account_scope const in_stage{acct, in_sweep(vector_join_account::merge), true};
    ++w.bounded_merges;
    w.bounded_emitted += w.pending - w.pairs_back;
    w.pairs_back       = 0;
    auto const t0      = debug_mark();
    auto const* c_rows = w.candidates->rows.data();
    auto const* c_ids  = w.candidates->ids.data();
    auto const* c_dist = w.candidates->distances.data();
    auto const done    = [&] {
      CUDF_CUDA_TRY(
        cudaMemsetAsync(w.candidates->count.data(), 0, sizeof(unsigned long long), stream.get()));
      w.pending = 0;
      if (dbg) { w.rescore_seconds += std::chrono::duration<double>(debug_mark() - t0).count(); }
    };
    if (keyed && !best_only) {
      // The pairs the keys drop are dropped before anything is re-scored; the rest are held to
      // the radius as every pair of a threshold join is.
      auto const no_limit = std::numeric_limits<float>::infinity();
      auto const* row_map =
        s.rescore ? static_cast<std::int64_t const*>(_lists->row_ids->data()) : nullptr;
      auto kept = s.rescore ? vss::take_pairs(c_rows,
                                              c_ids,
                                              c_dist,
                                              w.pending,
                                              st.layout_keys,
                                              no_limit,
                                              nullptr,
                                              false,
                                              stream,
                                              mr)
                            : vss::take_pairs(c_rows,
                                              c_ids,
                                              c_dist,
                                              w.pending,
                                              st.pin_keys,
                                              s.radius_bound,
                                              nullptr,
                                              s.sqrt_at_end,
                                              stream,
                                              mr);
      if (s.rescore && kept.rows.size() > 0) {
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
                             s.certain_limit ? s.certain_limit->data() : nullptr,
                             s.radius_bound,
                             ip);
        kept = vss::take_pairs(kept.rows.data(),
                               kept.ids.data(),
                               kept.distances.data(),
                               n,
                               {},
                               s.radius_bound,
                               row_map,
                               s.sqrt_at_end,
                               stream,
                               mr);
      }
      if (kept.rows.size() > 0) {
        auto const pairs = static_cast<std::int64_t>(kept.rows.size());
        if (!count_only) {
          found.left.push_back(
            std::make_unique<cudf::column>(std::move(kept.rows), rmm::device_buffer{}, 0));
          found.neighbors.push_back(
            std::make_unique<cudf::column>(std::move(kept.ids), rmm::device_buffer{}, 0));
          found.distances.push_back(
            std::make_unique<cudf::column>(std::move(kept.distances), rmm::device_buffer{}, 0));
        }
        note_radius_part(pairs);
      }
      done();
      return;
    }
    if (best_only) {
      if (s.rescore) {
        // The filter's distances are inexact, so a row's nearest by them is re-scored first: its
        // exact distance bounds the row's best match, and the filter limit of that bound admits
        // few of the row's other pairs. Those are re-scored too, and the rest never are.
        rmm::device_uvector<std::int64_t> winner(static_cast<std::size_t>(n_left), stream, mr);
        vss::best_match_winners(c_rows,
                                c_ids,
                                c_dist,
                                w.pending,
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
                                              w.pending,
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
                    s.radius_bound,
                    {},
                    s.bound->data());
          refresh_code_limit(s.bound->data());
          st.best_rescored += n;
        }
      } else {
        fold_best(c_rows, c_ids, c_dist, w.pending, s.radius_bound, st.pin_keys, s.bound->data());
      }
      done();
      return;
    }
    if (cnt.sink != nullptr && !radius_join) { cnt.passed += w.pending; }
    if (!radius_join) { gap_trim(); }
    if (cnt.sink != nullptr && !radius_join) { cnt.rescored += w.pending; }
    w.gap_rescored += s.rescore ? w.pending : 0;
    std::optional<account_scope> rescore_stage;
    rescore_stage.emplace(acct, in_sweep(vector_join_account::rescore_trim), true);
    auto const t_rescore = debug_mark();
    if (s.rescore && !radius_join && no_rescore()) {
      vss::clamp_nonnegative(w.candidates->distances.data(), w.pending, stream);
    } else if (s.rescore && (st.probe_rows_on_host || (s.half_probe && !_op._route_column))) {
      rescore_from_host_rows();
    } else if (s.rescore) {
      vss::exact_distances(s.search_queries.data_handle(),
                           w.candidates->rows.data(),
                           0,
                           w.candidates->ids.data(),
                           w.candidates->distances.data(),
                           w.pending,
                           exact_source,
                           dim,
                           stream,
                           mr,
                           s.certain_limit ? s.certain_limit->data() : nullptr,
                           s.radius_bound,
                           ip);
    }
    rescore_stage.reset();
    auto const t1 = debug_mark();
    if (dbg) { w.rescore_seconds += std::chrono::duration<double>(t1 - t_rescore).count(); }
    if (radius_join && s.half_intervals) {
      half_radius_flush();
      CUDF_CUDA_TRY(
        cudaMemsetAsync(w.candidates->count.data(), 0, sizeof(unsigned long long), stream.get()));
      w.pending = 0;
      if (dbg) { w.take_seconds += std::chrono::duration<double>(debug_mark() - t1).count(); }
      return;
    }
    if (radius_join) {
      // FP16 survivors were re-scored above and are held to the radius again in FP32; int8
      // distances are already exact. Lists' ids stay layout rows until here; a scanned corpus
      // (stored in half precision, every row equal to its half copy) has corpus rows.
      auto kept = vss::take_within(
        *w.candidates,
        w.pending,
        s.radius_bound,
        s.rescore && _lists != nullptr ? static_cast<std::int64_t const*>(_lists->row_ids->data())
                                       : nullptr,
        s.sqrt_at_end,
        stream,
        mr);
      if (kept.rows.size() > 0) {
        auto const pairs = static_cast<std::int64_t>(kept.rows.size());
        if (!count_only) {
          found.left.push_back(
            std::make_unique<cudf::column>(std::move(kept.rows), rmm::device_buffer{}, 0));
          found.neighbors.push_back(
            std::make_unique<cudf::column>(std::move(kept.ids), rmm::device_buffer{}, 0));
          found.distances.push_back(
            std::make_unique<cudf::column>(std::move(kept.distances), rmm::device_buffer{}, 0));
        }
        note_radius_part(pairs);
      }
      CUDF_CUDA_TRY(
        cudaMemsetAsync(w.candidates->count.data(), 0, sizeof(unsigned long long), stream.get()));
      w.pending = 0;
      if (dbg) { w.take_seconds += std::chrono::duration<double>(debug_mark() - t1).count(); }
      return;
    }
    std::optional<rmm::device_uvector<float>> to_half;
    if (s.half_intervals) {
      // The re-score read the half-rounded rows. The accumulator ranks each pair by the upper end
      // of its interval, so a row's k-th entry bounds its k-th FP32 distance from above and is a
      // bound the filter may use.
      if (!chunk_error) {
        throw std::logic_error(
          "[sirius_physical_vector_join_stream] candidates over half-rounded rows outlived "
          "their chunk");
      }
      to_half.emplace(static_cast<std::size_t>(w.pending), stream, mr);
      CUDF_CUDA_TRY(cudaMemcpyAsync(to_half->data(),
                                    w.candidates->distances.data(),
                                    static_cast<std::size_t>(w.pending) * sizeof(float),
                                    cudaMemcpyDeviceToDevice,
                                    stream.get()));
      vss::half_interval_upper(w.candidates->distances.data(),
                               w.candidates->ids.data(),
                               chunk_error_base,
                               chunk_error->data(),
                               0.f,
                               vss::half_interval_widening(dim),
                               w.pending,
                               stream,
                               s.half_probe ? w.candidates->rows.data() : nullptr,
                               s.half_probe ? s.probe_half_error->data() : nullptr);
    }
    vss::merge_bound_candidates(st.acc_distances->mutable_view().data<float>(),
                                st.acc_neighbors->mutable_view().data<std::int64_t>(),
                                n_left,
                                k_join,
                                *w.candidates,
                                w.pending,
                                s.bound->data(),
                                stream,
                                mr);
    if (cnt.sink != nullptr) {
      vss::count_within_bound(w.candidates->rows.data(),
                              w.candidates->distances.data(),
                              w.pending,
                              s.bound->data(),
                              cnt.dev.data + 15,
                              stream);
    }
    refresh_code_limit(s.bound->data());
    if (to_half && half_times()) {
      stream.sync();
      w.ht_merge += std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
      ++w.ht_flushes;
    }
    if (to_half) { keep_half_contenders(*to_half); }
    CUDF_CUDA_TRY(
      cudaMemsetAsync(w.candidates->count.data(), 0, sizeof(unsigned long long), stream.get()));
    w.pending = 0;
    if (dbg) { w.take_seconds += std::chrono::duration<double>(debug_mark() - t1).count(); }
  }

  /// A pair's interval (vss::half_tier::interval_of()). With half_probe, @p to_half is the
  /// distance between the two rows' half copies and @p error the sum of their rounding errors.
  /// half_interval_upper() squares its upper end, rounded up (half_tier::upper_squared()).
  using half_interval = vss::half_tier::interval;
  [[nodiscard]] half_interval interval_of(float to_half, float error) const
  {
    return vss::half_tier::interval_of(
      to_half, error, static_cast<double>(vss::half_interval_widening(dim)));
  }

  /// The interval of logged pair @p i: a point once its FP32 row has been read.
  [[nodiscard]] half_interval logged_interval(std::size_t i) const
  {
    if (w.half_exact[i] == 1) { return interval_of(w.half_distances[i], 0.f); }
    // Added in FP32, as half_interval_upper() adds them: zero only when both are. A pair an
    // earlier pair-once block met in reverse (2) counts the probe row's own error whatever this
    // block's re-score reads (po_load_block_state()).
    auto const row  = static_cast<std::size_t>(w.half_rows[i]);
    float const own = w.half_exact[i] == 2 ? _op._half_row_error[static_cast<std::size_t>(po_start) + row]
                      : s.half_probe       ? w.half_probe_error[row]
                                           : 0.f;
    float const error = _op._half_row_error[static_cast<std::size_t>(w.half_ids[i])] + own;
    return interval_of(w.half_distances[i], error);
  }

  /// Replaces the logged pairs @p pairs' distances to the half-rounded rows by the FP32 distances
  /// to the rows themselves: each distinct corpus row is read once, from wherever its batch is
  /// (vector_chunk_source::read_rows), and scored against the pair's probe row by the kernel every
  /// re-score uses. Reorders @p pairs.
  /// The device buffers of one settle piece (read_exact_on()): exact sizes per piece on the
  /// settling thread, or a task's buffers sized for its largest piece, allocated once on the pair
  /// thread for a settle that runs off it.
  struct settle_buffers {
    settle_buffers(std::size_t corpus_floats,
                   std::size_t pairs,
                   std::size_t probe_floats,
                   rmm::cuda_stream_view on,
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

  /// A settle piece holds up to this many distinct corpus rows and as many distinct probe rows
  /// (128 MiB of each), and up to settle_piece_pairs() pairs: rows near duplicates of each other
  /// give many pairs over few rows, which would otherwise take a piece each few rows.
  [[nodiscard]] std::size_t settle_piece_rows() const
  {
    return std::max<std::size_t>(1, (std::size_t{128} << 20) / (static_cast<std::size_t>(dim) * sizeof(float)));
  }

  /// The pairs' own device arrays (16 bytes a pair) stay at 16 MiB.
  [[nodiscard]] std::size_t settle_piece_pairs() const
  {
    return std::max(settle_piece_rows(), std::size_t{1} << 20);
  }

  /// A log of open pairs: the task's own (w.half_*) or one being settled off the walk.
  struct half_log_ref {
    std::vector<std::int32_t>& rows;
    std::vector<std::int64_t>& ids;
    std::vector<float>& distances;
    std::vector<std::uint8_t>& exact;
  };

  /// Settling beside the next walk: raises the most the stream has held past what it held at the
  /// swap to what it holds now.
  void note_settle_growth(rmm::cuda_stream_view on)
  {
    if (!st.swap.beside) { return; }
    auto* gpu =
      mem_space->get_memory_resource_as<cucascade::memory::reservation_aware_resource_adaptor>();
    if (gpu == nullptr) { return; }
    auto const now = gpu->get_allocated_bytes(on);
    if (now > st.swap.live) { st.settle_growth = std::max(st.settle_growth, now - st.swap.live); }
  }

  void read_exact(std::vector<std::uint32_t>& pairs)
  {
    read_exact_on(pairs, {w.half_rows, w.half_ids, w.half_distances, w.half_exact}, stream, nullptr);
  }

  /// read_exact() over @p log, on stream @p on; with @p pre, in those buffers instead of buffers
  /// allocated per piece.
  void read_exact_on(std::vector<std::uint32_t>& pairs,
                     half_log_ref log,
                     rmm::cuda_stream_view on,
                     settle_buffers* pre)
  {
    auto& rows = log.rows;
    auto& ids  = log.ids;
    auto& dist = log.distances;
    // By where the corpus row's FP32 copy is (its corpus row, or its place in the side batches):
    // a row several probe rows ask for is read once, and a batch's rows together.
    bool const beside = _op._half_position_column.has_value();
    auto const place  = [&](std::uint32_t i) {
      return beside ? _op._half_row_source[static_cast<std::size_t>(ids[i])] : ids[i];
    };
    // Rows whose position is a table locator are read from the stored table. Their locators are
    // negative, so they sort first and fill the first slots of a piece, the side's rows the rest.
    auto const in_table = [&](std::uint32_t i) {
      return beside && _op._half_table != nullptr &&
             vss::table_rows::is_table_locator(place(i));
    };
    auto const sort_start = std::chrono::steady_clock::now();
    {
      // Sorted by keys laid out together: a comparison through the log's arrays and the row
      // sources is a few cache misses, and logs run to millions of pairs.
      struct keyed {
        std::int64_t place;
        std::int32_t row;
        std::uint32_t pair;
      };
      std::vector<keyed> keys(pairs.size());
      for (std::size_t i = 0; i < pairs.size(); ++i) {
        keys[i] = {place(pairs[i]), rows[pairs[i]], pairs[i]};
      }
      auto const less = [](keyed const& a, keyed const& b) {
        return a.place != b.place ? a.place < b.place : a.row < b.row;
      };
      // In ranges on the log's lanes, then merged in pairs.
      auto const lanes = half_log_parallel() ? log_lanes(keys.size()) : 1;
      std::vector<std::size_t> cut(lanes + 1);
      for (std::size_t t = 0; t <= lanes; ++t) {
        cut[t] = keys.size() * t / lanes;
      }
      auto const at = [&](std::size_t t) { return keys.begin() + static_cast<std::ptrdiff_t>(cut[t]); };
      vss::run_lanes(lanes, [&](std::size_t t) { std::sort(at(t), at(t + 1), less); });
      for (std::size_t width = 1; width < lanes; width *= 2) {
        vss::run_lanes((lanes + 2 * width - 1) / (2 * width), [&](std::size_t m) {
          auto const lo = m * 2 * width;
          auto const mid = std::min(lo + width, lanes);
          auto const hi  = std::min(lo + 2 * width, lanes);
          if (mid < hi) { std::inplace_merge(at(lo), at(mid), at(hi), less); }
        });
      }
      for (std::size_t i = 0; i < pairs.size(); ++i) {
        pairs[i] = keys[i].pair;
      }
    }
    if (half_times()) { w.ht_sort += since(sort_start); }
    auto const row_floats = static_cast<std::size_t>(dim);
    // A piece holds up to piece_rows distinct corpus rows and as many distinct probe rows (128 MiB
    // of each), and up to piece_pairs pairs: rows near duplicates of each other give many pairs
    // over few rows, which would otherwise take a piece each few rows.
    bool const by_rows = [] {
      auto const* v = std::getenv("SIRIUS_VSS_HALF_PIECE_BY_ROWS");
      return v == nullptr || std::string_view{v} != "0";
    }();
    auto const piece_rows  = settle_piece_rows();
    auto const piece_pairs = by_rows ? settle_piece_pairs() : piece_rows;
    std::vector<std::uint32_t> probe_stamp(
      by_rows && (st.probe_rows_on_host || _op._route_column) ? static_cast<std::size_t>(n_left) : 0, 0);
    std::vector<std::int32_t> piece_probe, slot_of(probe_stamp.size());
    std::uint32_t piece_number = 0;
    auto const piece_size      = [&](std::size_t at) {
      auto const most = std::min(piece_pairs, pairs.size() - at);
      if (!by_rows) { return most; }
      ++piece_number;
      piece_probe.clear();
      std::size_t corpus = 0, probe = 0, p = 0;
      for (; p < most; ++p) {
        auto const i = pairs[at + p];
        bool const new_corpus = p == 0 || ids[i] != ids[pairs[at + p - 1]];
        bool const new_probe  = !probe_stamp.empty() &&
                               probe_stamp[static_cast<std::size_t>(rows[i])] != piece_number;
        if ((new_corpus && corpus == piece_rows) || (new_probe && probe == piece_rows)) { break; }
        corpus += new_corpus ? 1 : 0;
        if (new_probe) {
          probe_stamp[static_cast<std::size_t>(rows[i])] = piece_number;
          piece_probe.push_back(rows[i]);
          ++probe;
        }
      }
      return p;
    };
    std::vector<vector_chunk_source::chunk_row> refs;
    std::vector<std::int64_t> table_rowids;
    // Pinned buffers of piece_rows rows each for the corpus and the probe rows, from the
    // operator's spares (SIRIUS_VSS_HALF_PINNED_STAGING=0: pageable vectors).
    bool const pinned_on = [] {
      auto const* v = std::getenv("SIRIUS_VSS_HALF_PINNED_STAGING");
      return v == nullptr || std::string_view{v} != "0";
    }();
    auto const pinned_floats = piece_rows * row_floats;
    std::shared_ptr<void> pinned;
    if (pinned_on) {
      {
        std::lock_guard<std::mutex> const lock(_op._half_log_mutex);
        if (!_op._settle_pinned_spare.empty()) {
          pinned = std::move(_op._settle_pinned_spare.back());
          _op._settle_pinned_spare.pop_back();
        }
      }
      if (!pinned) {
        void* raw = nullptr;
        if (cudaMallocHost(&raw, 2 * pinned_floats * sizeof(float)) == cudaSuccess) {
          auto& host = _op._half_host;
          pinned     = std::shared_ptr<void>(raw, [live = &host.pinned_live](void* p) {
            cudaFreeHost(p);
            --*live;
          });
          host.pinned_each = 2 * pinned_floats * sizeof(float);
          raise_to(host.pinned_peak, ++host.pinned_live);
        } else {
          cudaGetLastError();
        }
      }
    }
    // Every piece ends in a on sync, so no copy reads the buffers once they go back.
    struct pinned_return {
      sirius_physical_vector_join_stream& op;
      std::shared_ptr<void>& buffer;
      ~pinned_return()
      {
        if (!buffer) { return; }
        std::lock_guard<std::mutex> const lock(op._half_log_mutex);
        // As many as probe blocks run at once, at most 4.
        if (op._settle_pinned_spare.size() < std::min<std::size_t>(4, scanned_block_tasks())) {
          op._settle_pinned_spare.push_back(std::move(buffer));
        }
      }
    } returned{_op, pinned};
    auto* const pinned_rows = static_cast<float*>(pinned.get());
    staging_rows corpus_rows(pinned_rows, pinned_floats);
    staging_rows probe_rows(pinned_rows != nullptr ? pinned_rows + pinned_floats : nullptr,
                            pinned_floats);
    std::vector<float> exact;
    std::vector<std::int64_t> corpus_slot;
    std::vector<std::int32_t> probe_slot, distinct_probe;
    auto const& chunk_base = _op._chunk_row_base;
    // A block that holds its rows' half copies (carried_routes()) reads their FP32 rows as corpus
    // rows: each distinct one once for all the pairs here, while that stays within 4 GiB, since
    // the pairs come by corpus row and a probe row recurs across their pieces.
    std::vector<std::int32_t> cached_probe, cached_slot;
    std::unique_ptr<float[]> cached_rows;
    if (_op._route_column) {
      if (settle_probe_rows.empty()) { settle_probe_rows = block_corpus_rows(); }
      cached_probe.reserve(pairs.size());
      for (auto const i : pairs) {
        cached_probe.push_back(rows[i]);
      }
      std::sort(cached_probe.begin(), cached_probe.end());
      cached_probe.erase(std::unique(cached_probe.begin(), cached_probe.end()), cached_probe.end());
      if (cached_probe.size() * row_floats * sizeof(float) <= (std::size_t{4} << 30)) {
        // In the order they are stored, so they are read straight into place.
        auto const stored = [&](std::int32_t r) {
          auto const id = settle_probe_rows[static_cast<std::size_t>(r)];
          return _op._half_position_column ? _op._half_row_source[static_cast<std::size_t>(id)] : id;
        };
        std::sort(cached_probe.begin(), cached_probe.end(), [&](std::int32_t a, std::int32_t b) {
          return stored(a) < stored(b);
        });
        cached_slot.assign(static_cast<std::size_t>(n_left), -1);
        std::vector<std::int64_t> ids(cached_probe.size());
        for (std::size_t p = 0; p < ids.size(); ++p) {
          ids[p] = settle_probe_rows[static_cast<std::size_t>(cached_probe[p])];
          cached_slot[static_cast<std::size_t>(cached_probe[p])] = static_cast<std::int32_t>(p);
        }
        cached_rows.reset(new float[ids.size() * row_floats]);
        nvtx_scoped_range const range{"vj settle read"};
        w.half_read_seconds += read_fp32_rows(ids, cached_rows.get());
        w.half_probe_rows_read += static_cast<std::int64_t>(ids.size());
      } else {
        cached_probe.clear();
      }
    }
    for (std::size_t at = 0; at < pairs.size();) {
      // Off the walk (@p pre), the walk's check for an ended query does not reach this thread.
      if (pre != nullptr) { _op.stop_if_query_ended(); }
      std::optional<nvtx_scoped_range> settle_range{std::in_place, "vj settle read"};
      auto const n = piece_size(at);
      refs.clear();
      table_rowids.clear();
      corpus_slot.resize(n);
      for (std::size_t p = 0; p < n; ++p) {
        auto const id = ids[pairs[at + p]];
        if (p == 0 || id != ids[pairs[at + p - 1]]) {
          if (in_table(pairs[at + p])) {
            if (!refs.empty()) {
              throw std::logic_error(
                "[sirius_physical_vector_join_stream] a row read from the table sorted after one "
                "kept beside the corpus");
            }
            table_rowids.push_back(vss::table_rows::rowid_of(place(pairs[at + p])));
          } else if (beside) {
            if (!_op._exact_rows) {
              throw std::logic_error(
                "[sirius_physical_vector_join_stream] no FP32 rows were kept beside the corpus");
            }
            auto const at_side = place(pairs[at + p]);
            auto const number  = static_cast<std::size_t>(at_side >> 32);
            if (number >= _op._half_side_chunk.size() || _op._half_side_chunk[number] < 0) {
              throw std::runtime_error(
                "[sirius_physical_vector_join_stream] corpus row " + std::to_string(id) +
                " points at a batch of FP32 rows that was never stored");
            }
            refs.push_back({static_cast<std::size_t>(_op._half_side_chunk[number]),
                            at_side & std::int64_t{0xffffffff}});
          } else {
            auto const chunk = static_cast<std::size_t>(
              std::upper_bound(chunk_base.begin(), chunk_base.end(), id) - chunk_base.begin() - 1);
            refs.push_back({chunk, id - chunk_base[chunk]});
          }
        }
        corpus_slot[p] = static_cast<std::int64_t>(table_rowids.size() + refs.size() - 1);
      }
      corpus_rows.resize((table_rowids.size() + refs.size()) * row_floats);
      if (!table_rowids.empty()) {
        auto const seconds = _op._half_table->read(table_rowids, corpus_rows.data());
        w.half_read_seconds += seconds;
        w.half_table_seconds += seconds;
        w.half_table_rows += static_cast<std::int64_t>(table_rowids.size());
      }
      if (!refs.empty()) {
        auto* const to = corpus_rows.data() + table_rowids.size() * row_floats;
        w.half_read_seconds +=
          beside ? _op._exact_rows->read_rows(0, refs, to, on, mr)
                 : _op._corpus->read_rows(*_op._half_exact_column, refs, to, on, mr);
      }
      w.half_rows_read += static_cast<std::int64_t>(table_rowids.size() + refs.size());
      w.half_pairs_read += static_cast<std::int64_t>(n);

      auto const r0 = std::chrono::steady_clock::now();
      probe_slot.resize(n);
      float const* probe = nullptr;
      std::optional<settle_buffers> own;
      if (pre == nullptr) { own.emplace(corpus_rows.size(), n, 0, on, mr); }
      auto& buffers = pre != nullptr ? *pre : *own;
      if (buffers.corpus.size() < corpus_rows.size() || buffers.rows.size() < n) {
        throw std::logic_error(
          "[sirius_physical_vector_join_stream] a settle piece larger than its buffers");
      }
      auto& device_probe = buffers.probe;
      if ((st.probe_rows_on_host || _op._route_column) && !probe_stamp.empty()) {
        distinct_probe = piece_probe;
        std::sort(distinct_probe.begin(), distinct_probe.end());
        for (std::size_t d = 0; d < distinct_probe.size(); ++d) {
          slot_of[static_cast<std::size_t>(distinct_probe[d])] = static_cast<std::int32_t>(d);
        }
        for (std::size_t p = 0; p < n; ++p) {
          probe_slot[p] = slot_of[static_cast<std::size_t>(rows[pairs[at + p]])];
        }
      } else if (st.probe_rows_on_host || _op._route_column) {
        distinct_probe.resize(n);
        for (std::size_t p = 0; p < n; ++p) {
          distinct_probe[p] = rows[pairs[at + p]];
        }
        std::sort(distinct_probe.begin(), distinct_probe.end());
        distinct_probe.erase(std::unique(distinct_probe.begin(), distinct_probe.end()),
                             distinct_probe.end());
        for (std::size_t p = 0; p < n; ++p) {
          probe_slot[p] = static_cast<std::int32_t>(
            std::lower_bound(distinct_probe.begin(), distinct_probe.end(), rows[pairs[at + p]]) -
            distinct_probe.begin());
        }
      }
      if (st.probe_rows_on_host || _op._route_column) {
        probe_rows.resize(distinct_probe.size() * row_floats);
        if (!cached_probe.empty()) {
          for (std::size_t p = 0; p < distinct_probe.size(); ++p) {
            auto const c = static_cast<std::size_t>(cached_slot[static_cast<std::size_t>(distinct_probe[p])]);
            std::copy_n(cached_rows.get() + c * row_floats, row_floats, probe_rows.data() + p * row_floats);
          }
        } else if (_op._route_column) {
          std::vector<std::int64_t> ids(distinct_probe.size());
          for (std::size_t p = 0; p < ids.size(); ++p) {
            ids[p] = settle_probe_rows[static_cast<std::size_t>(distinct_probe[p])];
          }
          auto const seconds = read_fp32_rows(ids, probe_rows.data());
          w.half_read_seconds += seconds;
          w.half_probe_rows_read += static_cast<std::int64_t>(ids.size());
        } else {
          st.host_rows->gather(distinct_probe.data(), distinct_probe.size(), probe_rows.data());
        }
        if (pre == nullptr) {
          device_probe.resize(probe_rows.size(), on);
        } else if (device_probe.size() < probe_rows.size()) {
          throw std::logic_error(
            "[sirius_physical_vector_join_stream] a settle piece's probe rows larger than its "
            "buffer");
        }
        // The rows' buffers are written again only after the piece's on sync below.
        CUDF_CUDA_TRY(cudaMemcpyAsync(device_probe.data(),
                                      probe_rows.data(),
                                      probe_rows.size() * sizeof(float),
                                      cudaMemcpyHostToDevice,
                                      on.get()));
        probe = device_probe.data();
      } else {
        for (std::size_t p = 0; p < n; ++p) {
          probe_slot[p] = rows[pairs[at + p]];
        }
        probe = s.search_queries.data_handle();
      }
      if (half_times()) {
        on.sync();
        w.ht_read_probe += since(r0);
        ++w.ht_read_pieces;
        w.ht_probe_rows_moved += st.probe_rows_on_host ? static_cast<std::int64_t>(distinct_probe.size()) : 0;
      }
      auto const r1 = std::chrono::steady_clock::now();
      if (pre == nullptr) { note_settle_growth(on); }
      settle_range.emplace("vj settle score");
      auto& device_corpus = buffers.corpus;
      auto& device_rows   = buffers.rows;
      auto& device_ids    = buffers.ids;
      auto& device_exact  = buffers.exact;
      auto& device_base   = buffers.base;
      float const* const base = device_corpus.data();
      CUDF_CUDA_TRY(cudaMemcpyAsync(device_corpus.data(),
                                    corpus_rows.data(),
                                    corpus_rows.size() * sizeof(float),
                                    cudaMemcpyHostToDevice,
                                    on.get()));
      CUDF_CUDA_TRY(cudaMemcpyAsync(device_rows.data(),
                                    probe_slot.data(),
                                    n * sizeof(std::int32_t),
                                    cudaMemcpyHostToDevice,
                                    on.get()));
      CUDF_CUDA_TRY(cudaMemcpyAsync(device_ids.data(),
                                    corpus_slot.data(),
                                    n * sizeof(std::int64_t),
                                    cudaMemcpyHostToDevice,
                                    on.get()));
      CUDF_CUDA_TRY(cudaMemcpyAsync(
        device_base.data(), &base, sizeof(base), cudaMemcpyHostToDevice, on.get()));
      vss::exact_rows fetched;
      fetched.copy_blocks    = device_base.data();
      fetched.rows_per_block = std::numeric_limits<std::int64_t>::max();
      vss::exact_distances(probe,
                           device_rows.data(),
                           0,
                           device_ids.data(),
                           device_exact.data(),
                           static_cast<std::int64_t>(n),
                           fetched,
                           dim,
                           on,
                           mr);
      exact.resize(n);
      CUDF_CUDA_TRY(cudaMemcpyAsync(exact.data(),
                                    device_exact.data(),
                                    n * sizeof(float),
                                    cudaMemcpyDeviceToHost,
                                    on.get()));
      on.sync();
      if (half_times()) { w.ht_read_kernel += since(r1); }
      for (std::size_t p = 0; p < n; ++p) {
        dist[pairs[at + p]]         = exact[p];
        log.exact[pairs[at + p]] = 1;
      }
      at += n;
    }
  }

  /// Keeps the logged pairs @p keep marks, in their order.
  void compact_half_log(std::vector<std::uint8_t> const& keep)
  {
    auto const total = keep.size();
    auto const lanes = half_log_parallel() ? log_lanes(total) : 1;
    if (lanes > 1) {
      // Each range compacts in place to its own start, then the ranges move down in order: a
      // range's destination ends at or before its start and after the ranges already moved.
      std::vector<std::size_t> kept_of(lanes, 0);
      over_log_ranges(total, lanes, [&](std::size_t first, std::size_t last, std::size_t t) {
        auto to = first;
        for (auto i = first; i < last; ++i) {
          if (keep[i] == 0) { continue; }
          w.half_rows[to]      = w.half_rows[i];
          w.half_ids[to]       = w.half_ids[i];
          w.half_distances[to] = w.half_distances[i];
          w.half_exact[to]     = w.half_exact[i];
          ++to;
        }
        kept_of[t] = to - first;
      });
      std::size_t to = 0;
      for (std::size_t t = 0; t < lanes; ++t) {
        auto const first = total * t / lanes;
        auto const n     = kept_of[t];
        if (to != first && n > 0) {
          std::memmove(w.half_rows.data() + to, w.half_rows.data() + first, n * sizeof(std::int32_t));
          std::memmove(w.half_ids.data() + to, w.half_ids.data() + first, n * sizeof(std::int64_t));
          std::memmove(w.half_distances.data() + to, w.half_distances.data() + first, n * sizeof(float));
          std::memmove(w.half_exact.data() + to, w.half_exact.data() + first, n * sizeof(std::uint8_t));
        }
        to += n;
      }
      w.half_rows.resize(to);
      w.half_ids.resize(to);
      w.half_distances.resize(to);
      w.half_exact.resize(to);
      return;
    }
    std::size_t to = 0;
    for (std::size_t i = 0; i < keep.size(); ++i) {
      if (keep[i] == 0) { continue; }
      w.half_rows[to]      = w.half_rows[i];
      w.half_ids[to]       = w.half_ids[i];
      w.half_distances[to] = w.half_distances[i];
      w.half_exact[to]     = w.half_exact[i];
      ++to;
    }
    w.half_rows.resize(to);
    w.half_ids.resize(to);
    w.half_distances.resize(to);
    w.half_exact.resize(to);
  }

  /// The reads of a crowded settle (settle_crowded_rows()) over the pairs @p crowded, of which
  /// @p unread are not yet at their FP32 distances: every unread pair is read, except in the rows
  /// whose settle at append paid (settle_crowded_tail()), or every row with SIRIUS_VSS_HALF_ROW_CAP
  /// set, which settle lowest first (settle_lowest_first()): the pairs it drops go to @p dropped
  /// and out of @p crowded. Either way every pair left in @p crowded is at its FP32 distance.
  void read_crowded(std::vector<std::uint32_t>& crowded,
                    std::vector<std::uint32_t>& unread,
                    std::vector<std::uint32_t>& dropped)
  {
    if (!row_cap_on()) {
      if (!no_settle()) { read_exact(unread); }
      return;
    }
    if (!row_cap_adapts()) {
      settle_lowest_first(crowded, dropped);
      return;
    }
    ensure_half_caps();
    auto const paid = [&](std::uint32_t i) {
      return w.half_cap_paid[static_cast<std::size_t>(w.half_rows[i])] == 1;
    };
    std::vector<std::uint32_t> lowest, rest;
    for (auto const i : crowded) { (paid(i) ? lowest : rest).push_back(i); }
    unread.erase(std::remove_if(unread.begin(), unread.end(), paid), unread.end());
    read_exact(unread);
    if (!lowest.empty()) { settle_lowest_first(lowest, dropped); }
    rest.insert(rest.end(), lowest.begin(), lowest.end());
    crowded.swap(rest);
  }

  /// Bounds the log: every row holding more than @p most pairs (@p held counts them) has the FP32
  /// rows of its pairs read and keeps its k nearest by (FP32 distance, corpus row). The pairs
  /// dropped each have k pairs before them in that order, so none is among the row's k nearest
  /// except as one of several tied at the k-th distance. Without this a group of rows within their
  /// rounding error of each other (duplicates, padding) would stay in the log whole, for every
  /// probe row near it.
  void settle_crowded_rows(std::vector<std::uint32_t>& held, std::size_t most)
  {
    if (!half_log_parallel()) {
      settle_crowded_rows_serial(held, most);
      return;
    }
    auto const k     = static_cast<std::size_t>(k_join);
    auto const total = w.half_rows.size();
    auto const lanes = log_lanes(total);
    std::vector<std::vector<std::uint32_t>> crowded_of(lanes), unread_of(lanes);
    over_log_ranges(total, lanes, [&](std::size_t first, std::size_t last, std::size_t t) {
      for (auto i = first; i < last; ++i) {
        if (held[static_cast<std::size_t>(w.half_rows[i])] <= most) { continue; }
        crowded_of[t].push_back(static_cast<std::uint32_t>(i));
        auto const v = logged_interval(i);
        if (v.lower != v.upper) { unread_of[t].push_back(static_cast<std::uint32_t>(i)); }
      }
    });
    std::vector<std::uint32_t> crowded, unread;
    std::size_t lane_bytes = 0;
    for (std::size_t t = 0; t < lanes; ++t) {
      lane_bytes += (crowded_of[t].capacity() + unread_of[t].capacity()) * sizeof(std::uint32_t);
      crowded.insert(crowded.end(), crowded_of[t].begin(), crowded_of[t].end());
      unread.insert(unread.end(), unread_of[t].begin(), unread_of[t].end());
      crowded_of[t] = {};
      unread_of[t]  = {};
    }
    note_crowded_bytes(lane_bytes + (crowded.capacity() + unread.capacity()) * sizeof(std::uint32_t));
    if (crowded.empty()) { return; }
    std::vector<std::uint32_t> dropped;
    read_crowded(crowded, unread, dropped);
    unread = {};
    // The crowded pairs grouped by row, rows in order; each row's then sorted as below.
    auto const n = static_cast<std::size_t>(n_left);
    std::vector<std::uint32_t> start(n + 1, 0);
    for (auto const i : crowded) {
      ++start[static_cast<std::size_t>(w.half_rows[i]) + 1];
    }
    for (std::size_t r = 0; r < n; ++r) {
      start[r + 1] += start[r];
    }
    std::vector<std::uint32_t> grouped(crowded.size());
    {
      auto at = start;
      for (auto const i : crowded) {
        grouped[at[static_cast<std::size_t>(w.half_rows[i])]++] = i;
      }
    }
    std::vector<std::uint8_t> keep(total, 1);
    for (auto const i : dropped) {
      keep[i] = 0;
    }
    note_crowded_bytes((start.capacity() + grouped.capacity() + crowded.capacity()) *
                         sizeof(std::uint32_t) +
                       keep.capacity());
    crowded = {};
    std::vector<std::size_t> settled_of(lanes, 0);
    over_log_ranges(n, std::min(lanes, std::max<std::size_t>(1, n / 1024)),
                    [&](std::size_t first, std::size_t last, std::size_t t) {
      for (auto r = first; r < last; ++r) {
        if (start[r + 1] == start[r]) { continue; }
        auto* const b = grouped.data() + start[r];
        auto* const e = grouped.data() + start[r + 1];
        std::sort(b, e, [&](std::uint32_t x, std::uint32_t y) {
          if (w.half_distances[x] != w.half_distances[y]) {
            return w.half_distances[x] < w.half_distances[y];
          }
          return w.half_ids[x] < w.half_ids[y];
        });
        for (auto* p = b; p != e; ++p) {
          // Each distance is now the FP32 one, whether its row was read or equals its half copy.
          w.half_exact[*p] = 1;
          if (static_cast<std::size_t>(p - b) >= k) { keep[*p] = 0; }
        }
        held[r] = static_cast<std::uint32_t>(std::min<std::size_t>(e - b, k));
        ++settled_of[t];
      }
    });
    for (auto const s : settled_of) {
      w.half_rows_settled_early += static_cast<std::int64_t>(s);
    }
    compact_half_log(keep);
  }

  static bool half_log_parallel()
  {
    auto const* v = std::getenv("SIRIUS_VSS_HALF_LOG_PARALLEL");
    return v == nullptr || std::string_view{v} != "0";
  }

  /// Threads for a pass over @p items log entries: one below a million, else up to 64.
  [[nodiscard]] static std::size_t log_lanes(std::size_t items)
  {
    if (items < (std::size_t{1} << 20)) { return 1; }
    return std::clamp<std::size_t>(vss::usable_cpus(), 1, 64);
  }

  /// Runs @p body(first, last, lane) over [0, @p items) cut into @p lanes ranges, in order.
  template <typename Body>
  static void over_log_ranges(std::size_t items, std::size_t lanes, Body const& body)
  {
    if (lanes <= 1) {
      body(0, items, 0);
      return;
    }
    // SIRIUS_VSS_TEST_LANE_FAULT=1 (tests only): the last lane fails as an allocation would.
    auto const* fault = std::getenv("SIRIUS_VSS_TEST_LANE_FAULT");
    bool const fail   = fault != nullptr && std::string_view{fault} == "1";
    vss::run_lanes(lanes, [&](std::size_t t) {
      if (fail && t == lanes - 1) { throw std::bad_alloc(); }
      body(items * t / lanes, items * (t + 1) / lanes, t);
    });
  }

  /// SIRIUS_VSS_CHECK_HALF_LOG=1, or a debug build: checks that the log holds each (probe row,
  /// corpus row) pair at most once, which the crowded and final settles' counts rely on.
  static bool check_half_log()
  {
#ifndef NDEBUG
    return true;
#else
    auto const* v = std::getenv("SIRIUS_VSS_CHECK_HALF_LOG");
    return v != nullptr && std::string_view{v} == "1";
#endif
  }

  void check_half_log_pairs_once() const
  {
    auto const total = w.half_rows.size();
    std::vector<std::uint32_t> order(total);
    std::iota(order.begin(), order.end(), std::uint32_t{0});
    std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
      return w.half_rows[a] != w.half_rows[b] ? w.half_rows[a] < w.half_rows[b]
                                              : w.half_ids[a] < w.half_ids[b];
    });
    for (std::size_t x = 1; x < total; ++x) {
      auto const a = order[x - 1], b = order[x];
      if (w.half_rows[a] == w.half_rows[b] && w.half_ids[a] == w.half_ids[b]) {
        throw std::logic_error("[sirius_physical_vector_join_stream] the contender log holds probe row " +
                               std::to_string(w.half_rows[a]) + " with corpus row " +
                               std::to_string(w.half_ids[a]) + " twice in one block");
      }
    }
  }

  void settle_crowded_rows_serial(std::vector<std::uint32_t>& held, std::size_t most)
  {
    auto const k = static_cast<std::size_t>(k_join);
    std::vector<std::uint32_t> crowded, unread;
    for (std::size_t i = 0; i < w.half_rows.size(); ++i) {
      if (held[static_cast<std::size_t>(w.half_rows[i])] <= most) { continue; }
      crowded.push_back(static_cast<std::uint32_t>(i));
      if (logged_interval(i).lower != logged_interval(i).upper) {
        unread.push_back(static_cast<std::uint32_t>(i));
      }
    }
    if (crowded.empty()) { return; }
    note_crowded_bytes((crowded.capacity() + unread.capacity()) * sizeof(std::uint32_t) +
                       w.half_rows.size());
    std::vector<std::uint32_t> dropped;
    read_crowded(crowded, unread, dropped);
    std::sort(crowded.begin(), crowded.end(), [&](std::uint32_t a, std::uint32_t b) {
      if (w.half_rows[a] != w.half_rows[b]) { return w.half_rows[a] < w.half_rows[b]; }
      if (w.half_distances[a] != w.half_distances[b]) {
        return w.half_distances[a] < w.half_distances[b];
      }
      return w.half_ids[a] < w.half_ids[b];
    });
    std::vector<std::uint8_t> keep(w.half_rows.size(), 1);
    for (auto const i : dropped) {
      keep[i] = 0;
    }
    for (std::size_t from = 0; from < crowded.size();) {
      auto to = from;
      for (; to < crowded.size() && w.half_rows[crowded[to]] == w.half_rows[crowded[from]]; ++to) {
        // Each distance is now the FP32 one, whether its row was read or equals its half copy.
        w.half_exact[crowded[to]] = 1;
        if (to - from >= k) { keep[crowded[to]] = 0; }
      }
      held[static_cast<std::size_t>(w.half_rows[crowded[from]])] =
        static_cast<std::uint32_t>(std::min(to - from, k));
      ++w.half_rows_settled_early;
      from = to;
    }
    compact_half_log(keep);
  }

  static bool half_log_reuse()
  {
    auto const* v = std::getenv("SIRIUS_VSS_HALF_LOG_REUSE");
    return v == nullptr || std::string_view{v} != "0";
  }

  /// Finished blocks' logs kept for later blocks: SIRIUS_VSS_HALF_LOG_SPARES, by default as many
  /// as probe blocks run at once, at most 4.
  static std::size_t half_log_spares()
  {
    if (auto const* v = vss::switch_value("SIRIUS_VSS_HALF_LOG_SPARES"); v != nullptr) {
      return static_cast<std::size_t>(std::strtoull(v, nullptr, 10));
    }
    return std::min<std::size_t>(4, scanned_block_tasks());
  }

  [[nodiscard]] std::size_t half_log_bytes() const
  {
    return w.half_rows.capacity() * sizeof(std::int32_t) +
           w.half_ids.capacity() * sizeof(std::int64_t) +
           w.half_distances.capacity() * sizeof(float) + w.half_exact.capacity();
  }

  void note_crowded_bytes(std::size_t bytes) { raise_to(_op._half_host.crowded_peak, bytes); }

  /// Makes room in the log for @p need pairs before it grows: a finished block's log when there
  /// is one, and room for at least @p limit_pairs (what the log is held to) or twice what it has,
  /// so its pairs are not moved again and again as it grows. SIRIUS_VSS_HALF_LOG_REUSE=0 lets the
  /// log grow as a vector does and frees it at the block's end.
  void grow_half_log(std::size_t need, std::size_t limit_pairs)
  {
    if (!half_log_reuse()) { return; }
    if (w.half_rows.capacity() == 0) {
      std::lock_guard<std::mutex> const lock(_op._half_log_mutex);
      if (!_op._half_log_spare.empty()) {
        auto& spare = _op._half_log_spare.back();
        w.half_rows.swap(spare.rows);
        w.half_ids.swap(spare.ids);
        w.half_distances.swap(spare.distances);
        w.half_exact.swap(spare.exact);
        _op._half_log_spare.pop_back();
        _op._half_host.spares_bytes -= half_log_bytes();
      }
    }
    if (need <= w.half_rows.capacity()) { return; }
    auto const room = std::max({need, limit_pairs, 2 * w.half_rows.capacity()});
    w.half_rows.reserve(room);
    w.half_ids.reserve(room);
    w.half_distances.reserve(room);
    w.half_exact.reserve(room);
  }

  /// Empties the log, and keeps its storage for a later block (grow_half_log()).
  void release_half_log()
  {
    raise_to(_op._half_host.log_largest, half_log_bytes());
    if (!half_log_reuse() || w.half_rows.capacity() == 0) {
      w.half_rows      = {};
      w.half_ids       = {};
      w.half_distances = {};
      w.half_exact     = {};
      return;
    }
    w.half_rows.clear();
    w.half_ids.clear();
    w.half_distances.clear();
    w.half_exact.clear();
    raise_to(_op._half_host.log_largest, half_log_bytes());
    // A log grown well past what it is held to (a burst between prunes) is not kept.
    bool const oversized = w.half_rows.capacity() > 2 * std::max<std::size_t>(w.half_limit_pairs, 1);
    std::lock_guard<std::mutex> const lock(_op._half_log_mutex);
    if (oversized || _op._half_log_spare.size() >= half_log_spares()) {
      w.half_rows      = {};
      w.half_ids       = {};
      w.half_distances = {};
      w.half_exact     = {};
      return;
    }
    _op._half_host.spares_bytes += half_log_bytes();
    _op._half_log_spare.push_back({std::move(w.half_rows),
                                   std::move(w.half_ids),
                                   std::move(w.half_distances),
                                   std::move(w.half_exact)});
    raise_to(_op._half_host.spares_peak, _op._half_host.spares_bytes.load());
    raise_to(_op._half_host.spares_peak_count, _op._half_log_spare.size());
    w.half_rows      = {};
    w.half_ids       = {};
    w.half_distances = {};
    w.half_exact     = {};
  }

  /// After a merge over half-rounded rows: the merged candidates that may still be among their
  /// row's k nearest -- the lower end of the interval within the row's bound -- go to the host
  /// log with their distances to the half rows (@p to_half, as the re-score left them). The test
  /// here uses the chunk's largest error and a wider margin, so it keeps a superset of them;
  /// settle_half_intervals() applies each row's own.
  static bool half_times()
  {
    static bool const on = [] {
      auto const* v = std::getenv("SIRIUS_VSS_HALF_TIMES");
      return v != nullptr && std::string_view{v} == "1";
    }();
    return on;
  }
  static double since(std::chrono::steady_clock::time_point t)
  {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
  }

  /// Logs the merged candidates that may be among their row's k nearest: those the shared test
  /// (vss::half_verdicts()) leaves open against the row's bound, its k-th upper end and its cap.
  void keep_half_contenders(rmm::device_uvector<float> const& to_half)
  {
    auto const k = static_cast<std::size_t>(k_join);
    auto const n = static_cast<std::size_t>(n_left);
    // SIRIUS_VSS_HALF_LOG_PAIRS sets the limit itself (tests: a small one settles rows early).
    auto const forced_limit = [] {
      auto const* v = std::getenv("SIRIUS_VSS_HALF_LOG_PAIRS");
      return v != nullptr ? static_cast<std::size_t>(std::strtoull(v, nullptr, 10)) : std::size_t{0};
    }();
    auto const limit_pairs =
      forced_limit > 0 ? forced_limit : std::max<std::size_t>(std::size_t{1} << 22, 3 * k * n);
    w.half_limit_pairs = limit_pairs;
    // The merged candidates go to the log a part at a time, so the caps a part's crowded rows get
    // (settle_crowded_tail()) already hold the later parts' pairs on the device. Pairs are
    // addressed by 32-bit positions in the log: before a part that would pass that, the log is
    // pruned to at most k pairs a row.
    constexpr std::size_t most = std::numeric_limits<std::uint32_t>::max();
    auto const pending         = static_cast<std::size_t>(w.pending);
    rmm::device_uvector<std::uint8_t> verdict(std::min(kHalfLogPart, pending), stream, mr);
    for (std::size_t first = 0; first < pending; first += kHalfLogPart) {
      auto const m  = std::min(kHalfLogPart, pending - first);
      auto const h1 = std::chrono::steady_clock::now();
      vss::half_verdicts(to_half.data() + first,
                         w.candidates->ids.data() + first,
                         chunk_error_base,
                         chunk_error->data(),
                         w.candidates->rows.data() + first,
                         s.half_probe ? s.probe_half_error->data() : nullptr,
                         static_cast<double>(vss::half_interval_widening(dim)),
                         vss::half_join_bound::per_row(
                           s.bound->data(), w.half_cap_dev ? w.half_cap_dev->data() : nullptr),
                         false,
                         verdict.data(),
                         static_cast<std::int64_t>(m),
                         stream);
      CUDF_CUDA_TRY(cudaMemcpyAsync(w.candidates->distances.data() + first,
                                    to_half.data() + first,
                                    m * sizeof(float),
                                    cudaMemcpyDeviceToDevice,
                                    stream.get()));
      auto open = vss::take_verdict(*w.candidates,
                                    static_cast<std::int64_t>(first),
                                    static_cast<std::int64_t>(m),
                                    verdict.data(),
                                    static_cast<std::uint8_t>(vss::half_tier::verdict::open),
                                    false,
                                    stream,
                                    mr);
      auto const take = open.rows.size();
      if (half_times()) { w.ht_log_select += since(h1); w.ht_log_kept += static_cast<std::int64_t>(take); }
      if (take == 0) { continue; }
      if (w.half_rows.size() + take > most && !w.half_rows.empty()) { prune_half_log(limit_pairs, true); }
      auto const held = w.half_rows.size();
      if (held + take > most) {
        throw std::runtime_error(
          "[sirius_physical_vector_join_stream] the contender log of a block of " +
          std::to_string(n_left) + " probe rows holds more than 2^32 pairs at k a row; use "
          "smaller probe blocks or set SIRIUS_VSS_TIER_HALF=0");
      }
      auto const h2 = std::chrono::steady_clock::now();
      grow_half_log(held + take, limit_pairs);
      w.half_rows.resize(held + take);
      w.half_ids.resize(held + take);
      w.half_distances.resize(held + take);
      w.half_exact.resize(held + take, 0);
      w.half_logged += static_cast<std::int64_t>(take);
      CUDF_CUDA_TRY(cudaMemcpyAsync(w.half_rows.data() + held,
                                    open.rows.data(),
                                    take * sizeof(std::int32_t),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      CUDF_CUDA_TRY(cudaMemcpyAsync(w.half_ids.data() + held,
                                    open.ids.data(),
                                    take * sizeof(std::int64_t),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      CUDF_CUDA_TRY(cudaMemcpyAsync(w.half_distances.data() + held,
                                    open.distances.data(),
                                    take * sizeof(float),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      stream.sync();
      if (half_times()) { w.ht_log_copy += since(h2); }
      settle_crowded_tail(held);
      prune_half_log(limit_pairs, false);
    }
  }

  /// SIRIUS_VSS_HALF_ROW_CAP=<c>: a row holding more than c k logged pairs after an append is
  /// settled then (settle_crowded_tail()); 16 when unset, 0 turns the caps off. Not with pair-once.
  [[nodiscard]] std::size_t row_cap_multiple() const
  {
    if (po != nullptr || no_settle()) { return 0; }
    auto const* v = vss::switch_value("SIRIUS_VSS_HALF_ROW_CAP");
    return v == nullptr ? 16 : static_cast<std::size_t>(std::strtoull(v, nullptr, 10));
  }
  [[nodiscard]] bool row_cap_on() const { return row_cap_multiple() > 0; }
  /// Whether a row's settle at append that removes fewer pairs than it reads raises the row's
  /// trigger (settle_crowded_tail()): unless SIRIUS_VSS_HALF_ROW_CAP is set, which settles every
  /// row past c k pairs whatever it removes.
  [[nodiscard]] static bool row_cap_adapts()
  {
    return vss::switch_value("SIRIUS_VSS_HALF_ROW_CAP") == nullptr;
  }

  void ensure_half_caps()
  {
    auto const n = static_cast<std::size_t>(n_left);
    if (w.half_held.size() != n) {
      w.half_held.assign(n, 0);
      w.half_cap.assign(n, std::numeric_limits<float>::infinity());
      w.half_cap_trigger.assign(
        n, static_cast<std::uint32_t>(std::min<std::size_t>(row_cap_multiple() * static_cast<std::size_t>(k_join),
                                                            std::numeric_limits<std::uint32_t>::max())));
      w.half_cap_paid.assign(n, 0);
      for (auto const r : w.half_rows) {
        ++w.half_held[static_cast<std::size_t>(r)];
      }
    }
  }

  /// Settles the probe rows of the logged pairs @p pairs as far as their k nearest go, reading as
  /// few FP32 rows as it can. Per row, in order of interval lower ends, it reads the FP32 rows of
  /// 2 k pairs, then of every pair whose lower end is under sqrt(D), with D the k-th smallest FP32
  /// distance read, or the row's cap if that is smaller. D is the k-th distance of k distinct pairs of the row (or the cap, which is), so the
  /// row's true k-th distance is at most D. Every pair left unread has an FP32 distance of at
  /// least sqrt(D), and every pair read has one past it is farther still: neither is strictly
  /// nearer than the row's k-th neighbour, so each can only tie, and they go to @p dropped, except
  /// a pair already at its FP32 distance within D, which may be one of the k that make D. The
  /// pairs read within D stay in @p pairs with their FP32 distances, at least k a row when the row
  /// has k, so the pairs that make D stay in the log. D becomes the row's cap, on the host and the
  /// device (keep_half_contenders()). With @p most_reads, a row stops after reading that many pairs: the
  /// pairs past it whose lower ends are under sqrt(D) stay in @p pairs unread. With @p yields,
  /// adds each settled row with the pairs it read and the pairs it dropped.
  struct row_yield {
    std::size_t row, read, dropped;
  };
  void settle_lowest_first(std::vector<std::uint32_t>& pairs,
                           std::vector<std::uint32_t>& dropped,
                           std::size_t most_reads            = std::numeric_limits<std::size_t>::max(),
                           std::vector<row_yield>* yields = nullptr)
  {
    ensure_half_caps();
    auto const k = static_cast<std::size_t>(k_join);
    std::vector<double> lower_of(pairs.size());
    {
      std::vector<std::size_t> order(pairs.size());
      std::iota(order.begin(), order.end(), std::size_t{0});
      std::vector<double> lower(pairs.size());
      for (std::size_t p = 0; p < pairs.size(); ++p) {
        lower[p] = logged_interval(pairs[p]).lower;
      }
      std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        auto const ra = w.half_rows[pairs[a]], rb = w.half_rows[pairs[b]];
        if (ra != rb) { return ra < rb; }
        if (lower[a] != lower[b]) { return lower[a] < lower[b]; }
        return w.half_ids[pairs[a]] < w.half_ids[pairs[b]];
      });
      std::vector<std::uint32_t> sorted(pairs.size());
      for (std::size_t p = 0; p < order.size(); ++p) {
        sorted[p]   = pairs[order[p]];
        lower_of[p] = lower[order[p]];
      }
      pairs.swap(sorted);
    }
    struct row_run {
      std::size_t begin, next, end, round;
      float reach;
      bool done;
      std::size_t read;
    };
    std::vector<row_run> runs;
    for (std::size_t g = 0; g < pairs.size();) {
      auto e = g;
      while (e < pairs.size() && w.half_rows[pairs[e]] == w.half_rows[pairs[g]]) { ++e; }
      runs.push_back({g, g, e, 2 * k, w.half_cap[static_cast<std::size_t>(w.half_rows[pairs[g]])], false, 0});
      g = e;
    }
    std::vector<std::uint32_t> to_read;
    std::vector<float> exact;
    for (bool active = !runs.empty(); active;) {
      to_read.clear();
      for (auto& run : runs) {
        if (run.done) { continue; }
        // The first round reads 2 k pairs; the second every pair whose lower end is under sqrt(D).
        auto const room = run.begin + std::min(run.end - run.begin, std::max(most_reads, k));
        auto until      = std::min(room, run.next + run.round);
        if (run.next > run.begin) {
          auto const reach = std::sqrt(static_cast<double>(run.reach));
          until            = run.next;
          while (until < room && lower_of[until] < reach) { ++until; }
        }
        for (auto p = run.next; p < until; ++p) {
          auto const v = logged_interval(pairs[p]);
          if (v.lower != v.upper) {
            to_read.push_back(pairs[p]);
            ++run.read;
          }
        }
        run.next = until;
      }
      w.half_cap_read += static_cast<std::int64_t>(to_read.size());
      if (!to_read.empty()) { read_exact(to_read); }
      active = false;
      for (auto& run : runs) {
        if (run.done) { continue; }
        if (run.next - run.begin >= k) {
          exact.clear();
          for (auto p = run.begin; p < run.next; ++p) {
            exact.push_back(w.half_distances[pairs[p]]);
          }
          std::nth_element(exact.begin(), exact.begin() + static_cast<std::ptrdiff_t>(k - 1), exact.end());
          run.reach = std::min(run.reach, exact[k - 1]);
        }
        run.done = run.next == run.end || run.next - run.begin >= std::max(most_reads, k) ||
                   lower_of[run.next] >= std::sqrt(static_cast<double>(run.reach)) ||
                   run.round == 0;
        run.round = 0;
        active = active || !run.done;
      }
    }
    std::vector<std::uint32_t> kept;
    std::vector<std::int32_t> changed_rows;
    std::vector<float> changed_caps;
    for (auto const& run : runs) {
      auto const dropped_before = dropped.size();
      for (auto p = run.begin; p < run.next; ++p) {
        auto const i = pairs[p];
        // Each distance is now the FP32 one, whether its row was read or equals its half copy.
        w.half_exact[i] = 1;
        if (w.half_distances[i] > run.reach) {
          dropped.push_back(i);
        } else {
          kept.push_back(i);
        }
      }
      // A pair already at its FP32 distance and within D stays: it may be one of the k that make D.
      auto const reach = std::sqrt(static_cast<double>(run.reach));
      for (auto p = run.next; p < run.end; ++p) {
        auto const v = logged_interval(pairs[p]);
        if (lower_of[p] >= reach && !(v.lower == v.upper && w.half_distances[pairs[p]] <= run.reach)) {
          dropped.push_back(pairs[p]);
        } else {
          if (v.lower == v.upper) { w.half_exact[pairs[p]] = 1; }
          kept.push_back(pairs[p]);
        }
      }
      auto const row = static_cast<std::size_t>(w.half_rows[pairs[run.begin]]);
      if (yields != nullptr) { yields->push_back({row, run.read, dropped.size() - dropped_before}); }
      if (run.reach < w.half_cap[row]) {
        w.half_cap[row] = run.reach;
        changed_rows.push_back(static_cast<std::int32_t>(row));
        changed_caps.push_back(run.reach);
      }
    }
    w.half_cap_rows += static_cast<std::int64_t>(runs.size());
    pairs.swap(kept);
    if (changed_rows.empty()) { return; }
    auto const n = static_cast<std::size_t>(n_left);
    if (!w.half_cap_dev) {
      w.half_cap_dev.emplace(n, stream, mr);
      std::vector<float> none(n, std::numeric_limits<float>::infinity());
      CUDF_CUDA_TRY(cudaMemcpyAsync(
        w.half_cap_dev->data(), none.data(), n * sizeof(float), cudaMemcpyHostToDevice, stream.get()));
      stream.sync();
    }
    rmm::device_uvector<std::int32_t> at(changed_rows.size(), stream, mr);
    rmm::device_uvector<float> values(changed_caps.size(), stream, mr);
    CUDF_CUDA_TRY(cudaMemcpyAsync(at.data(),
                                  changed_rows.data(),
                                  changed_rows.size() * sizeof(std::int32_t),
                                  cudaMemcpyHostToDevice,
                                  stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(values.data(),
                                  changed_caps.data(),
                                  changed_caps.size() * sizeof(float),
                                  cudaMemcpyHostToDevice,
                                  stream.get()));
    vss::scatter_floats(
      w.half_cap_dev->data(), at.data(), values.data(), static_cast<std::int64_t>(at.size()), stream);
    stream.sync();
  }

  /// After an append of the log's pairs from @p from on (row_cap_on()): the new pairs of each
  /// probe row then holding more than its trigger (row_cap_multiple() k pairs at first) are
  /// settled (settle_lowest_first()), so the row keeps about k of them and the device keeps no
  /// later pair that can only tie its cap. A group of g exact duplicates then logs a bounded number
  /// of pairs a row instead of g. A row whose pairs lie within their rounding errors of each other
  /// without being equal gains little: the settle reads most of what it settles and drops few. So
  /// a settle that drops fewer pairs than it reads doubles the row's trigger over what the row then
  /// holds (row_cap_adapts()), and such a row is settled again only as its log doubles: its reads
  /// at append stay within a few rounds of 4 k, where the final settle reads its open pairs once.
  /// The log's crowded settles read such a row's pairs whole as well (read_crowded()).
  void settle_crowded_tail(std::size_t from)
  {
    auto const multiple = row_cap_multiple();
    if (multiple == 0) { return; }
    auto const t0    = std::chrono::steady_clock::now();
    auto const total = w.half_rows.size();
    auto const k     = static_cast<std::size_t>(k_join);
    ensure_half_caps();
    for (auto i = from; i < total; ++i) {
      ++w.half_held[static_cast<std::size_t>(w.half_rows[i])];
    }
    std::vector<std::uint32_t> tail;
    for (auto i = from; i < total; ++i) {
      auto const row = static_cast<std::size_t>(w.half_rows[i]);
      if (w.half_held[row] > w.half_cap_trigger[row]) { tail.push_back(static_cast<std::uint32_t>(i)); }
    }
    if (tail.empty()) { return; }
    std::vector<std::uint32_t> dropped;
    std::vector<row_yield> yields;
    settle_lowest_first(tail, dropped, 4 * k, &yields);
    if (!dropped.empty()) {
      std::vector<std::uint8_t> keep(total - from, 1);
      for (auto const i : dropped) {
        keep[i - from] = 0;
        --w.half_held[static_cast<std::size_t>(w.half_rows[i])];
      }
      auto to = from;
      for (auto i = from; i < total; ++i) {
        if (keep[i - from] == 0) { continue; }
        w.half_rows[to]      = w.half_rows[i];
        w.half_ids[to]       = w.half_ids[i];
        w.half_distances[to] = w.half_distances[i];
        w.half_exact[to]     = w.half_exact[i];
        ++to;
      }
      w.half_rows.resize(to);
      w.half_ids.resize(to);
      w.half_distances.resize(to);
      w.half_exact.resize(to);
      w.half_cap_dropped += static_cast<std::int64_t>(dropped.size());
    }
    if (row_cap_adapts()) {
      for (auto const& y : yields) {
        w.half_cap_paid[y.row] = y.dropped >= y.read ? 1 : 2;
        if (y.dropped >= y.read) { continue; }
        auto const raised = std::max<std::size_t>(multiple * k, 2 * std::size_t{w.half_held[y.row]});
        w.half_cap_trigger[y.row] =
          static_cast<std::uint32_t>(std::min<std::size_t>(raised, std::numeric_limits<std::uint32_t>::max()));
        ++w.half_cap_backoffs;
      }
    }
    w.half_cap_seconds += since(t0);
  }

  /// Each probe row's logged pairs again, after a prune changed the log (row_cap_on()).
  void recount_half_held()
  {
    if (w.half_held.empty()) { return; }
    std::fill(w.half_held.begin(), w.half_held.end(), 0);
    for (auto const r : w.half_rows) {
      ++w.half_held[static_cast<std::size_t>(r)];
    }
  }

  /// Holds the log to @p limit_pairs pairs; @p force prunes below that too and settles every row
  /// holding more than k, which leaves at most k a row.
  void prune_half_log(std::size_t limit_pairs, bool force)
  {
    auto const k = static_cast<std::size_t>(k_join);
    auto const n = static_cast<std::size_t>(n_left);
    auto const h2 = std::chrono::steady_clock::now();
    struct prune_time {
      bool on; double& sum; std::chrono::steady_clock::time_point t;
      ~prune_time() { if (on) { sum += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); } }
    } prune_timer{half_times(), w.ht_log_prune, h2};
    // The log is held to 3 k pairs a probe row. Past that: the bounds only fall, so pairs logged
    // under an earlier, looser one go; then a row still holding more than 2 k is settled to k
    // (settle_crowded_rows()), and if that leaves more than half the limit, every row holding
    // more than k is, which leaves at most k a row.
    if (!force && w.half_rows.size() < limit_pairs) { return; }
    raise_to(_op._half_host.log_largest, half_log_bytes());
    if (check_half_log()) { check_half_log_pairs_once(); }
    std::vector<float> bound(n);
    CUDF_CUDA_TRY(cudaMemcpyAsync(bound.data(),
                                  s.bound->data(),
                                  bound.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost,
                                  stream.get()));
    stream.sync();
    std::vector<std::uint32_t> per_row(n, 0);
    std::vector<std::uint8_t> keep(w.half_rows.size(), 0);
    auto const lanes = half_log_parallel() ? log_lanes(keep.size()) : 1;
    over_log_ranges(keep.size(), lanes, [&](std::size_t first, std::size_t last, std::size_t) {
      for (auto i = first; i < last; ++i) {
        auto const row = static_cast<std::size_t>(w.half_rows[i]);
        // Compared as distances: a root squared need not round back to what it was taken of.
        keep[i] = logged_interval(i).lower <= std::sqrt(static_cast<double>(bound[row])) ? 1 : 0;
      }
    });
    for (std::size_t i = 0; i < keep.size(); ++i) {
      per_row[static_cast<std::size_t>(w.half_rows[i])] += keep[i];
    }
    compact_half_log(keep);
    ++w.half_prunes;
    auto const c0 = std::chrono::steady_clock::now();
    settle_crowded_rows(per_row, 2 * k);
    if (force || w.half_rows.size() > limit_pairs / 2) { settle_crowded_rows(per_row, k); }
    recount_half_held();
    if (half_times()) { w.ht_log_crowded += since(c0); }
  }

  [[nodiscard]] bool joins_group(std::int64_t m, std::int64_t n)
  {
    return s.group_launch &&
           (m <= s.group_m_max || m * n <= s.group_work_max || n <= s.group_slice_rows);
  }

  void launch_bounded(bounded_slice const& sl)
  {
    if (acct != nullptr && sweep == 1) {
      acct->timed(acct->acc.filter_gpu, acct->acc.filter_launches, [&] { launch_bounded_untimed(sl); });
      return;
    }
    launch_bounded_untimed(sl);
  }

  void launch_bounded_untimed(bounded_slice const& sl)
  {
    if (s.f16_bounded) {
      cnt_launch(sweep == 0 ? 0 : 1,
                 sl.id_base,
                 sl.n,
                 sl.rows,
                 sl.m,
                 s.probe_f16->data(),
                 s.bound ? s.bound->data() : nullptr);
      vss::bound_filter_f16(static_cast<std::uint16_t const*>(sl.x),
                            static_cast<float const*>(sl.x_sq),
                            sl.n,
                            sl.id_base,
                            s.probe_f16->data(),
                            probe_filter_sq(),
                            sl.rows,
                            sl.m,
                            dim,
                            code_limit_data(),
                            vss::float16_slack{},
                            *w.candidates,
                            stream,
                            s.prefix_filter.get());
      return;
    }
    vss::bound_filter_int8(static_cast<std::int8_t const*>(sl.x),
                           static_cast<std::int32_t const*>(sl.x_sq),
                           sl.n,
                           sl.id_base,
                           sl.id_map,
                           s.probe_i8->data(),
                           s.probe_sq->data(),
                           sl.rows,
                           sl.m,
                           dim,
                           s.codes_int8 ? code_limit_data() : s.bound->data(),
                           *w.candidates,
                           stream);
  }

  [[nodiscard]] std::int64_t read_count()
  {
    unsigned long long total = 0;
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      &total, w.candidates->count.data(), sizeof(total), cudaMemcpyDeviceToHost, stream.get()));
    stream.sync();
    if (acct != nullptr) { acct->harvest(); }
    return static_cast<std::int64_t>(total);
  }

  void rollback()
  {
    auto const keep = static_cast<unsigned long long>(w.pending);
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      w.candidates->count.data(), &keep, sizeof(keep), cudaMemcpyHostToDevice, stream.get()));
  }

  void launch_deferred()
  {
    if (!deferred.empty() && acct != nullptr && sweep == 1) {
      acct->timed(acct->acc.filter_gpu, acct->acc.filter_launches, [&] { launch_deferred_untimed(); });
      return;
    }
    launch_deferred_untimed();
  }

  void launch_deferred_untimed()
  {
    if (!deferred.empty()) {
      if (s.f16_bounded) {
        for (auto const& sl : deferred) {
          cnt_launch(sweep == 0 ? 0 : 1,
                     sl.id_base,
                     sl.n,
                     sl.rows,
                     sl.m,
                     s.probe_f16->data(),
                     s.bound ? s.bound->data() : nullptr);
        }
      }
      vss::bound_filter_group(
        deferred,
        s.f16_bounded,
        s.f16_bounded ? static_cast<void const*>(s.probe_f16->data())
                      : static_cast<void const*>(s.probe_i8->data()),
        s.f16_bounded ? static_cast<void const*>(probe_filter_sq())
                      : static_cast<void const*>(s.probe_sq->data()),
        dim,
        s.f16_bounded || s.codes_int8 ? code_limit_data() : s.bound->data(),
        *w.candidates,
        stream,
        mr,
        s.f16_bounded ? s.prefix_filter.get() : nullptr);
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
  void hold_trim()
  {
    if (w.pending == 0) { return; }
    account_scope const in_stage{acct, in_sweep(vector_join_account::rescore_trim), true};
    auto const t0          = debug_mark();
    auto const held_before = w.pending;
    w.bounded_emitted += w.pending - w.pairs_back;
    if (!w.gap_limit) { w.gap_limit.emplace(static_cast<std::size_t>(n_left), stream, mr); }
    vss::gap_rescore_bound(w.candidates->rows.data(),
                           w.candidates->distances.data(),
                           w.pending,
                           st.acc_distances->view().data<float>(),
                           n_left,
                           k_join,
                           s.bound->data(),
                           code_terms(),
                           w.gap_limit->data(),
                           stream,
                           mr);
    CUDF_CUDA_TRY(cudaMemcpyAsync(s.bound->data(),
                                  w.gap_limit->data(),
                                  static_cast<std::size_t>(n_left) * sizeof(float),
                                  cudaMemcpyDeviceToDevice,
                                  stream.get()));
    refresh_code_limit(s.bound->data());
    w.pending    = vss::keep_within_row_limit(w.candidates->rows.data(),
                                              w.candidates->ids.data(),
                                              w.candidates->distances.data(),
                                              w.pending,
                                              code_limit_data(),
                                              n_left,
                                              k_join,
                                              nullptr,
                                              stream,
                                              mr);
    w.pairs_back = w.pending;
    rollback();
    if (dbg) {
      auto const dt = std::chrono::duration<double>(debug_mark() - t0).count();
      w.trim_seconds += dt;
      std::fprintf(stderr,
                   "[vecjoin-phase] hold trim: %lld -> %lld held (%.3f s)\n",
                   static_cast<long long>(held_before),
                   static_cast<long long>(w.pending),
                   dt);
    }
  }

  /// What a flush of @p pending pairs allocates beside the buffer (flush_scratch()).
  [[nodiscard]] std::size_t flush_bytes(std::int64_t pending) const
  {
    return flush_scratch(
      pending, n_left, k_join, s.half_intervals, s.rescore && exact_source.pin_blocks != nullptr);
  }

  [[nodiscard]] std::size_t device_room()
  {
    auto const free_bytes = mem_space->get_available_memory(stream);
    return free_bytes > kFlushMargin ? free_bytes - kFlushMargin : std::size_t{0};
  }

  void move_pairs_to_host()
  {
    if (w.pending == 0) { return; }
    account_scope const in_stage{acct, vector_join_account::pairs_to_host, true};
    auto const t0 = debug_mark();
    w.bounded_emitted += w.pending - w.pairs_back;
    w.pairs_back = 0;
    if (!w.moved_codes) {
      w.moved_codes.emplace(static_cast<std::size_t>(n_left * k_join), stream, mr);
      vss::fill_bound(
        w.moved_codes->data(), n_left * k_join, std::numeric_limits<float>::infinity(), stream);
    }
    vss::code_topk_merge(w.candidates->rows.data(),
                         w.candidates->distances.data(),
                         w.pending,
                         w.moved_codes->data(),
                         n_left,
                         k_join,
                         s.bound->data(),
                         code_terms(),
                         stream,
                         mr);
    refresh_code_limit(s.bound->data());
    w.pending = vss::keep_within_row_limit(w.candidates->rows.data(),
                                           w.candidates->ids.data(),
                                           w.candidates->distances.data(),
                                           w.pending,
                                           code_limit_data(),
                                           n_left,
                                           k_join,
                                           nullptr,
                                           stream,
                                           mr);
    if (!w.host_pairs.reserve(w.pending, s.pair_budget)) {
      w.pairs_back    = w.pending;
      auto const need = flush_bytes(w.pending);
      auto const room = device_room();
      if (s.budget_flush_refused || need > room) {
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
                      w.pending,
                      s.pair_budget >> 20,
                      need >> 20,
                      room >> 20));
      }
      ++w.budget_flushes;
      rollback();
      flush();
      return;
    }
    for (std::int64_t at = 0; at < w.pending;) {
      auto& block      = w.host_pairs.tail();
      auto const take  = std::min(w.pending - at, kHostBlockPairs - block.n);
      auto const count = static_cast<std::size_t>(take);
      CUDF_CUDA_TRY(cudaMemcpyAsync(block.rows() + block.n,
                                    w.candidates->rows.data() + at,
                                    count * sizeof(std::int32_t),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      CUDF_CUDA_TRY(cudaMemcpyAsync(block.ids() + block.n,
                                    w.candidates->ids.data() + at,
                                    count * sizeof(std::int64_t),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      CUDF_CUDA_TRY(cudaMemcpyAsync(block.codes() + block.n,
                                    w.candidates->distances.data() + at,
                                    count * sizeof(float),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      block.n += take;
      at += take;
    }
    stream.sync();
    w.pairs_moved += w.pending;
    ++w.pair_moves;
    w.pending = 0;
    rollback();
    if (dbg) { w.host_seconds += std::chrono::duration<double>(debug_mark() - t0).count(); }
  }

  // The task's end: every row's bound is final once the last pairs have moved, and each piece's
  // flush trims against it.
  void bring_pairs_back()
  {
    account_scope const in_stage{acct, vector_join_account::pairs_to_host, true};
    move_pairs_to_host();
    // The largest piece whose flush fits the room, found on the flush's own scratch, which grows
    // with the piece; never fewer pairs than the floor.
    auto const most    = std::min(kBackPiecePairs, w.candidates->capacity());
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
      w.pending    = filled;
      w.pairs_back = filled;
      rollback();
      flush();
      filled = 0;
    };
    while (!w.host_pairs.empty()) {
      auto const& block = w.host_pairs.front();
      for (std::int64_t at = 0; at < block.n;) {
        auto const take  = std::min(block.n - at, piece - filled);
        auto const count = static_cast<std::size_t>(take);
        CUDF_CUDA_TRY(cudaMemcpyAsync(w.candidates->rows.data() + filled,
                                      block.rows() + at,
                                      count * sizeof(std::int32_t),
                                      cudaMemcpyHostToDevice,
                                      stream.get()));
        CUDF_CUDA_TRY(cudaMemcpyAsync(w.candidates->ids.data() + filled,
                                      block.ids() + at,
                                      count * sizeof(std::int64_t),
                                      cudaMemcpyHostToDevice,
                                      stream.get()));
        CUDF_CUDA_TRY(cudaMemcpyAsync(w.candidates->distances.data() + filled,
                                      block.codes() + at,
                                      count * sizeof(float),
                                      cudaMemcpyHostToDevice,
                                      stream.get()));
        stream.sync();
        at += take;
        filled += take;
        if (filled == piece) { flush_piece(); }
      }
      w.host_pairs.drop_front();
    }
    flush_piece();
  }

  void make_room()
  {
    if (s.hold_codes_pairs) {
      auto const before = w.pending;
      hold_trim();
      if (w.pending == before || w.pending > w.candidates->capacity() / 2) { flush(); }
    } else if (s.pairs_to_host &&
               (s.pairs_to_host_forced || flush_bytes(w.pending) > device_room())) {
      move_pairs_to_host();
    } else {
      flush();
    }
  }

  // The slice is launched again after each change: the buffer's room, and the bound.
  void replay_slice(bounded_slice const& sl)
  {
    while (true) {
      auto const was_replay = cnt.replay;
      cnt.replay            = true;
      launch_bounded(sl);
      cnt.replay = was_replay;
      ++w.replay_launches;
      w.replay_padded += ((sl.n + 127) / 128) * ((sl.m + 127) / 128);
      auto const total = read_count();
      if (total <= w.candidates->capacity()) {
        w.pending = total;
        return;
      }
      auto const slice_pairs = total - w.pending;
      rollback();
      if (w.pending > 0) {
        make_room();
        continue;
      }
      auto const want = slice_pairs + slice_pairs / 4;
      // A larger buffer takes only room the block's other steps do not need; past that the slice
      // is cut, whatever SIRIUS_VSS_PAIRS_TO_HOST says.
      bool const grows = static_cast<std::size_t>(want) * 16 + step_room(want) <=
                         device_room() + static_cast<std::size_t>(w.candidates->capacity()) * 16;
      // A radius join over half-rounded rows cuts instead: its filter can pass most pairs, and
      // a buffer that only amortizes the flush need not grow (radius_join's first size).
      bool const cut_radius = radius_join && s.half_intervals;
      if (sl.n > 1 && ((s.cut_large_slices && s.slice_cuts_forced) || !grows || cut_radius)) {
        ++w.slice_cuts;
        auto lo = sl;
        lo.n    = sl.n / 2;
        auto hi = sl;
        hi.x    = static_cast<std::byte const*>(sl.x) + static_cast<std::size_t>(lo.n) *
                                                          static_cast<std::size_t>(dim) *
                                                          (s.f16_bounded ? 2 : 1);
        hi.x_sq = static_cast<std::byte const*>(sl.x_sq) + static_cast<std::size_t>(lo.n) * 4;
        hi.n    = sl.n - lo.n;
        hi.id_base += lo.n;
        if (hi.id_map != nullptr) { hi.id_map += lo.n; }
        replay_slice(lo);
        make_room();
        replay_slice(hi);
        return;
      }
      w.candidates.reset();
      w.candidates.emplace(want, stream, mr);
      st.candidates_grown = true;
    }
  }

  // The buffer's fill is read back once per group of slices, not per slice: a group that
  // overflowed is rolled back to the count before it and replayed a slice at a time, first
  // after the buffered pairs are merged, which tightens the bound, then into a bigger buffer.
  void check_group()
  {
    if (group.empty()) { return; }
    account_scope const in_stage{acct, in_sweep(vector_join_account::filter)};
    launch_deferred();
    auto total = read_count();
    if (total > w.candidates->capacity()) {
      rollback();
      for (auto const& sl : group) {
        replay_slice(sl);
      }
      total = w.pending;
    }
    w.pending = total;
    group.clear();
    if (s.pairs_to_host_forced || w.pending > w.candidates->capacity() / 2 ||
        (radius_join && flush_pairs && w.pending > *flush_pairs)) {
      make_room();
    }
  }

  // A group's launches are checked together, so an overflow re-runs them all. A launch that
  // screens 2^27 pairs or more takes far longer than reading the count back, so it is checked
  // as soon as it is queued: an overflow then re-runs that launch alone. Not with grouped
  // launches still deferred, which only check_group starts.
  // SIRIUS_VSS_CHECK_EACH_LAUNCH=0 checks only at a group's end. So does a corpus read again from
  // the engine's tiers: the launch runs while the task reads its next chunk, and waiting on the
  // count gave that up (sweep 1 of a 10.3M-row block over 925 chunks, 159 s to 175 s).
  static constexpr std::int64_t kCheckedLaunchPairs = std::int64_t{1} << 27;
  bool check_launch(bounded_slice const& sl)
  {
    if (!check_each_launch || !deferred.empty() || sl.n * sl.m < kCheckedLaunchPairs ||
        _op.corpus_reread()) {
      return false;
    }
    check_group();
    return true;
  }

  void release_staged(staged_vector_chunk& chunk)
  {
    if (chunk.owner) {
      auto mut = chunk.owner->to_mutable();
      mut.rebind_stream(stream);
    }
    if (chunk.buffer) { chunk.buffer->set_stream(stream); }
    if (chunk.half) { chunk.half->set_stream(stream); }
    if (chunk.reader) { borrowed.hold(std::move(*chunk.reader)); }
    chunk = staged_vector_chunk{};
  }

  [[nodiscard]] std::size_t staged_rows_bytes(std::int64_t rows)
  { return (static_cast<std::size_t>(rows + 4) * _lists->row_bytes() + 255) / 256 * 256; }

  [[nodiscard]] staged_vector_chunk stage_compact(std::size_t j)
  {
    auto const rows = _lists->rows_in_chunk(static_cast<std::int64_t>(j));
    auto const bytes =
      staged_rows_bytes(rows) + (s.list_norms != nullptr ? static_cast<std::size_t>(rows) * 4 : 0);
    if (_op._sirius_ctx != nullptr) { _op._sirius_ctx->record_vector_join_corpus_stage(bytes); }
    std::shared_ptr<cucascade::memory::reservation> reservation;
    if (pair_step == nullptr &&
        !vss::make_staging_room(nullptr, *mem_space, stage_on, bytes, reservation)) {
      vss::throw_staging_shortfall(
        *mem_space, bytes, "[sirius_physical_vector_join_stream] lists chunk " + std::to_string(j));
    }
    auto buffer = std::make_unique<rmm::device_buffer>(
      bytes, stage_on, reservation ? reservation->get_memory_resource() : mr);
    auto* out       = static_cast<std::byte*>(buffer->data());
    auto const lock = vss::lock_host_list_chunk(*_lists, j, stage_on);
    vss::copy_host_list_rows(*_lists, lock, 0, rows, out, stage_on);
    if (s.list_norms != nullptr) {
      CUDF_CUDA_TRY(cudaMemcpyAsync(
        out + staged_rows_bytes(rows),
        static_cast<std::byte const*>(s.list_norms) +
          static_cast<std::size_t>(static_cast<std::int64_t>(j) * _lists->chunk_rows) * 4,
        static_cast<std::size_t>(rows) * 4,
        cudaMemcpyDefault,
        stage_on.get()));
    }
    // As the chunk sources do: the host waits on the copy while the device runs what the
    // previous chunk issued, and the copy is complete before anything reads it. The read lock
    // ends with it.
    stage_on.sync();
    staged_vector_chunk staged{cudf::column_view{}, nullptr, std::move(reservation)};
    staged.buffer = std::move(buffer);
    return staged;
  }

  [[nodiscard]] bool can_keep()
  { return mem_space->make_reservation_or_null(mem_space->get_max_memory() / 12) != nullptr; }

  void check_chunk_base(std::size_t j, std::int64_t chunk_base)
  {
    if (chunk_base != static_cast<std::int64_t>(j) * _lists->chunk_rows) {
      throw std::runtime_error("[sirius_physical_vector_join_stream] lists chunk " +
                               std::to_string(j) + " starts at row " +
                               std::to_string(static_cast<std::int64_t>(j) * _lists->chunk_rows) +
                               " but its cluster runs at " + std::to_string(chunk_base));
    }
  }

  [[nodiscard]] staged_vector_chunk stage_next(std::size_t j)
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
                   : s.fp32_corpus      ? *_op._corpus_exact
                                        : *_op._corpus;
    if (direct) { return staged_vector_chunk{}; }
    return stage_for_fold(source, j, *mem_space, stage_on, stream);
  }

  /// As stage_next(), with the read of a streamed chunk on disk left to the read-ahead thread.
  /// take_prefetched() waits for it.
  void prefetch(std::size_t j)
  {
    account_scope const in_stage{acct, vector_join_account::chunk_stage};
    prefetched_ticket = 0;
    if (!read_ahead_on || copy_compact || direct || !staging_stream) {
      prefetched = stage_next(j);
      note_staged_ahead(false);
      return;
    }
    vector_chunk_source* source = s.fp32_corpus ? _op._corpus_exact.get() : _op._corpus.get();
    if (s.exact_lists_corpus) { source = &*s.exact_lists_corpus; }
    deferred_vector_chunk next;
    try {
      next = source->stage_deferred(j, *mem_space, stage_on);
    } catch (rmm::out_of_memory const&) {
      if (acct != nullptr) { ++acct->acc.stage_fallbacks; }
      // As stage_for_fold(): from the task's own reservation, on its stream.
      next = deferred_vector_chunk{source->stage_for_task(j, *mem_space, stream), nullptr};
    }
    prefetched        = std::move(next.chunk);
    prefetched_ticket = next.fill ? read_ahead.start(std::move(next.fill)) : 0;
    note_staged_ahead(prefetched_ticket != 0);
  }

  void note_staged_ahead(bool read_from_disk)
  {
    if (_op._sirius_ctx != nullptr) {
      _op._sirius_ctx->record_vector_join_corpus_staged_ahead(read_from_disk);
    }
  }

  /// What the block's own steps may still need beside what it holds: the largest per-chunk step of
  /// its model, the next chunk, and what the block keeps but has still to make (the candidate
  /// buffer, the nearest-cluster sweep's per-row bounds, pair-once's candidate buffer and routing
  /// piece). Without the model, a flush of a full buffer. With @p grown_to, the steps beside a
  /// candidate buffer grown to that many pairs, the buffer itself not counted.
  [[nodiscard]] std::size_t step_room(std::int64_t grown_to = 0)
  {
    auto const first = std::max<std::int64_t>(std::int64_t{1} << 22, 4 * n_left * k_join);
    if (!_op.scanned_model_applies()) {
      return flush_bytes(grown_to > 0 ? grown_to : w.candidates ? w.candidates->capacity() : first);
    }
    if (!s.f16_bounded) { return fp32_step_room(); }
    auto const b   = _op.scanned_block_estimate(static_cast<std::size_t>(n_left),
                                                static_cast<std::size_t>(k_join));
    auto transient = b.transient;
    if (grown_to > 0) {
      transient =
        std::max(transient, flush_bytes(grown_to) + (std::size_t{256} << 20) + b.chunk_half);
    }
    auto to_make = w.candidates ? 0 : b.candidates;
    // bound, code_limit, certain_limit and the strict radius: four floats a row.
    if (sweep == 0 && s.any_bounded) { to_make += static_cast<std::size_t>(n_left) * 16; }
    return transient + to_make + pair_once_to_make() + _op._max_chunk_bytes;
  }

  /// Pair-once's candidate buffer and the first block's routing piece, while not yet made.
  [[nodiscard]] std::size_t pair_once_to_make() const
  {
    std::size_t bytes = 0;
    if (po != nullptr && !po_cand) { bytes += static_cast<std::size_t>(kPoCandidates) * 16; }
    if (po != nullptr && po_block == 0 && !po_piece && !po->routes_carried()) {
      bytes += static_cast<std::size_t>(kRoutedPieceRows * dim) * sizeof(float);
    }
    // The first block stages a chunk's FP32 rows beside its half rows to route the later rows.
    if (po != nullptr && po_block == 0 && po->general && !po->routes_carried()) {
      bytes += po_fp32_chunk_bytes;
    }
    return bytes;
  }

  /// step_room() for a scanned block searched in FP32 (a probe row outside half's range): a slice's
  /// GEMM over the probe rows routed to it, folded in place, and the next chunk. It has no
  /// candidate buffer and no flush.
  [[nodiscard]] std::size_t fp32_step_room()
  {
    auto const b = _op.scanned_block_estimate(static_cast<std::size_t>(n_left),
                                              static_cast<std::size_t>(k_join));
    auto const per_row = static_cast<std::size_t>(dim + 4) * sizeof(float) +
                         static_cast<std::size_t>(k_join) * (sizeof(float) + sizeof(std::int64_t));
    return b.chunk_prep + static_cast<std::size_t>(s.max_routed) * per_row + pair_once_to_make() +
           _op._max_chunk_bytes;
  }

  /// Whether chunk @p j may be queued: the block's model holds the chunk searched and the next, so
  /// a read queued past them takes only room left over beside what the block's steps may need.
  [[nodiscard]] bool room_to_read_ahead(vector_chunk_source const& source, std::size_t j)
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
  void read_further(std::size_t ci)
  {
    if (!read_ahead_on || read_ahead_depth < 2 || copy_compact || direct || !staging_stream) {
      return;
    }
    account_scope const in_stage{acct, vector_join_account::chunk_stage};
    vector_chunk_source* source = s.fp32_corpus ? _op._corpus_exact.get() : _op._corpus.get();
    if (s.exact_lists_corpus) { source = &*s.exact_lists_corpus; }
    // Position ci + 1 is prefetch()'s, taken at the end of this chunk from the queue's front when
    // it holds one.
    while (ahead.size() < read_ahead_depth && ci + 1 + ahead.size() < chunks->size()) {
      auto const j = (*chunks)[ci + 1 + ahead.size()];
      if (!room_to_read_ahead(*source, j)) { return; }
      deferred_vector_chunk next;
      try {
        next = source->stage_deferred(j, *mem_space, stage_on);
      } catch (rmm::out_of_memory const&) {
        if (acct != nullptr) { ++acct->acc.stage_fallbacks; }
        return;
      }
      auto const ticket = next.fill ? read_ahead.start(std::move(next.fill)) : 0;
      note_staged_ahead(ticket != 0);
      ahead.push_back({std::move(next.chunk), ticket, j});
    }
    // SIRIUS_VSS_TEST_BLOCK_OOM_READ_AHEAD=1 (tests only): a probe block's attempt runs out of
    // memory as soon as it holds a chunk read ahead past the next.
    if (auto const* t = std::getenv("SIRIUS_VSS_TEST_BLOCK_OOM_READ_AHEAD");
        t != nullptr && std::string_view{t} == "1" && block != nullptr && !ahead.empty()) {
      throw rmm::out_of_memory("injected probe block shortage holding chunks read ahead");
    }
    // Past this pass's last chunk the queue goes on into the next pass's, while the task ends this
    // pass and sets up the next (begin_sweep()).
    if (following == nullptr || ci + 1 + (ahead.size() - carried) < chunks->size()) { return; }
    while (ahead.size() < read_ahead_depth && carried < following->size()) {
      auto const j = (*following)[carried];
      if (!room_to_read_ahead(*source, j)) { return; }
      deferred_vector_chunk next;
      try {
        next = source->stage_deferred(j, *mem_space, stage_on);
      } catch (rmm::out_of_memory const&) {
        if (acct != nullptr) { ++acct->acc.stage_fallbacks; }
        return;
      }
      auto const ticket = next.fill ? read_ahead.start(std::move(next.fill)) : 0;
      note_staged_ahead(ticket != 0);
      ahead.push_back({std::move(next.chunk), ticket, j});
      ++carried;
    }
  }

  /// Starts a pass at its first chunk: the one read ahead for it, if the queue went on into it
  /// (read_further()), or staged now.
  void stage_first_of_pass()
  {
    // What is queued is the previous pass's reads into this one.
    bool carried_ok = carried > 0 && carried == ahead.size() && carried <= chunks->size();
    for (std::size_t i = 0; carried_ok && i < carried; ++i) {
      carried_ok = ahead[i].j == (*chunks)[i];
    }
    if (carried_ok) {
      if (_op._sirius_ctx != nullptr) {
        for (std::size_t i = 0; i < carried; ++i) {
          _op._sirius_ctx->record_vector_join_block_event(
            duckdb::SiriusContext::vector_join_block_event::chunk_read_across);
        }
      }
      carried           = 0;
      prefetched        = std::move(ahead.front().chunk);
      prefetched_ticket = ahead.front().ticket;
      ahead.pop_front();
      return;
    }
    {
      account_scope const in_stage{acct, vector_join_account::chunk_wait};
      // What is still being read is only the previous pass's reads into this one, which go unused:
      // one that failed fails nothing, as this pass reads its chunks again.
      try {
        read_ahead.wait();
      } catch (std::exception const& e) {
        if (carried == 0) { throw; }
        SIRIUS_LOG_WARN(
          "[sirius_physical_vector_join_stream] a corpus chunk read ahead for the next sweep and "
          "not used failed: {}",
          e.what());
      }
    }
    ahead.clear();
    carried = 0;
    account_scope const in_stage{acct, vector_join_account::chunk_stage};
    prefetched = chunks->empty() ? staged_vector_chunk{} : stage_next((*chunks)[0]);
  }

  /// The chunk after pass position @p ci becomes the one take_prefetched() returns.
  void prefetch_after(std::size_t ci)
  {
    account_scope const in_stage{acct, vector_join_account::chunk_stage};
    if (!ahead.empty()) {
      prefetched        = std::move(ahead.front().chunk);
      prefetched_ticket = ahead.front().ticket;
      ahead.pop_front();
      return;
    }
    auto const next = (*chunks)[ci + 1];
    if (pair_step != nullptr && !room_to_read_ahead(walk_source(), next)) {
      // Staged in its own turn instead (search_chunk()).
      prefetch_waits = true;
      return;
    }
    prefetch(next);
  }

  /// Where a walk's chunks come from, as prefetch() and read_further() read them.
  [[nodiscard]] vector_chunk_source& walk_source() const
  {
    if (s.exact_lists_corpus) { return *s.exact_lists_corpus; }
    return s.fp32_corpus ? *_op._corpus_exact : *_op._corpus;
  }

  [[nodiscard]] staged_vector_chunk take_prefetched()
  {
    account_scope const in_stage{acct, vector_join_account::chunk_wait};
    if (acct != nullptr) { ++acct->acc.chunks; }
    read_ahead.wait(std::exchange(prefetched_ticket, 0));
    vss::audit_device_accounting(
      "chunk staged", block != nullptr ? block - _op._blocks.data() : -1, *mem_space, stream);
    return std::move(prefetched);
  }

  // A sample is a quarter of its cluster, at least eight times k rows (and 64) and at most the
  // larger of that and kSeedSample: a sample near the whole cluster is the sweep again, on CUDA
  // cores. Past kSeedSample rows the seed ranks it through device memory, not shared memory.
  [[nodiscard]] std::int64_t seed_rows(std::int64_t size)
  {
    auto const floor = std::max<std::int64_t>(64, 8 * k_join);
    return std::min(
      size,
      std::clamp<std::int64_t>(size / 4, floor, std::max<std::int64_t>(floor, vss::kSeedSample)));
  }

  void seed_bound()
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
    if (s.f16_bounded) {
      vss::seed_bound_f16(static_cast<std::uint16_t const*>(_lists->device_vectors->data()),
                          s.ip_row_zero_sq ? s.ip_row_zero_sq->data()
                                           : static_cast<float const*>(_lists->row_sq_f32->data()),
                          s.probe_f16->data(),
                          probe_filter_sq(),
                          first_d.data(),
                          count_d.data(),
                          order_d.data(),
                          n_left,
                          dim,
                          static_cast<int>(k_join),
                          max_count,
                          s.bound->data(),
                          stream,
                          mr);
      vss::float16_seed_upper_bound(s.bound->data(),
                                    s.probe_sqf->data(),
                                    s.probe_half_error->data(),
                                    _lists->half_error,
                                    _lists->max_row_norm,
                                    dim,
                                    n_left,
                                    stream,
                                    ip);
    } else {
      vss::seed_bound_int8(static_cast<std::int8_t const*>(_lists->device_vectors->data()),
                           static_cast<std::int32_t const*>(_lists->row_sq->data()),
                           s.probe_i8->data(),
                           s.probe_sq->data(),
                           first_d.data(),
                           count_d.data(),
                           order_d.data(),
                           n_left,
                           dim,
                           static_cast<int>(k_join),
                           max_count,
                           s.bound->data(),
                           stream,
                           mr);
      if (s.codes_int8) {
        vss::int8_seed_upper_bound(s.bound->data(),
                                   s.probe_code_error->data(),
                                   _lists->code_error,
                                   _lists->code_scale,
                                   n_left,
                                   stream);
      }
    }
    if (s.rescore) {
      s.code_limit.emplace(static_cast<std::size_t>(n_left), stream, mr);
      refresh_code_limit(s.bound->data());
    }
  }

  // Where each stretch of a cluster of @p size rows ends, in rows from its start: the sample,
  // then doubling; a last stretch under a quarter of the one before it joins that one.
  [[nodiscard]] std::vector<std::int64_t> stretch_ends(std::int64_t size)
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
  void set_sweep(int which)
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
    chunks = s.any_bounded && sweep == 0 ? &s.nearest_chunks
             : kept_first.empty()        ? &s.needed_chunks
                                         : &kept_first;
    // A sweep that reads the lists in place stages nothing. FP16 lists on the host are copied
    // in compact for sweep 0 as well (and widened on the device when it ranks in FP32), so that
    // copy can be kept.
    direct        = _lists != nullptr &&
                    (s.int8_search || (s.f16_bounded && (sweep == 1 || s.seed)) || s.f16_sweep0);
    widen_compact = s.lists_on_host && s.f16_bounded && sweep == 0 && !direct;
    copy_compact  = (direct && s.lists_on_host) || widen_compact;
    // Sweep 0 over lossy rows only sets each probe row's bound, which sweep 1 re-searches past:
    // every cluster in one launch over the device lists (nearest_cluster_topk) instead of one
    // GEMM and top-k call per cluster, whose ~0.18 ms of host setup dwarfs its arithmetic once
    // each cluster has only tens of probe rows. SIRIUS_VSS_GROUPED_SWEEP0=0 keeps the calls.
    grouped_sweep0 = sweep == 0 && s.rescore && !s.seed && !s.ranked_sweep0 && !radius_join &&
                     !ip && st.earlier_cut == nullptr && k_join <= 64 && !s.lists_on_host &&
                     ((s.int8_search && s.probe_i8) || (s.f16_sweep0 && s.probe_f16)) && [] {
                       auto const* v = std::getenv("SIRIUS_VSS_GROUPED_SWEEP0");
                       return v == nullptr || std::string_view{v} != "0";
                     }();
  }

  /// Sets up a pass over the corpus: which chunks it reads and how, and the bounds it starts from.
  void begin_sweep(int which)
  {
    set_sweep(which);
    // Host probe rows are gathered only by sweep 0, or by the first-met ranking in sweep 1.
    if (which == 1 && st.probe_rows_on_host && !s.first_met && routed_queries) {
      routed_queries.reset();
    }
    auto const& edge_begin    = s.routed->edge_begin;
    auto const& nearest_edges = s.routed->nearest_edges;
    stretches.clear();
    if (!building_for_pairs) { stage_first_of_pass(); }
    // Over a scanned corpus both sweeps stage the same chunks the same way, and sweep 1's are known
    // now: sweep 0's read-ahead runs on into them. SIRIUS_VSS_READ_AHEAD_ACROSS=0 stops it at the
    // pass's end.
    auto const* across_env = std::getenv("SIRIUS_VSS_READ_AHEAD_ACROSS");
    bool const across      = across_env == nullptr || std::string_view{across_env} != "0";
    following = which == 0 && s.any_bounded && _lists == nullptr && !building_for_pairs && across
                  ? &s.needed_chunks
                  : nullptr;
    if (sweep == 0 && s.seed) {
      s.bound.emplace(static_cast<std::size_t>(n_left), stream, mr);
      if (s.lists_on_host || s.list_no_seed) {
        vss::fill_bound(s.bound->data(), n_left, std::numeric_limits<float>::infinity(), stream);
        if (s.rescore) {
          s.code_limit.emplace(static_cast<std::size_t>(n_left), stream, mr);
          refresh_code_limit(s.bound->data());
        }
      } else {
        seed_bound();
      }
      w.candidates.emplace(
        std::max<std::int64_t>({std::int64_t{1} << 22,
                                4 * n_left * k_join,
                                s.list_no_seed ? n_left * s.running_bound_rows * 5 / 4 : 0}),
        stream,
        mr);
    }
    if (sweep == 1) {
      if (s.seed) {
        check_group();
        flush();
      }
      if (dbg && s.seed) {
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
      s.bound.emplace(static_cast<std::size_t>(n_left), stream, mr);
      if (radius_join) {
        auto const filter_bound = s.scan_f16             ? half_radius_filter_bound()
                                  : s.f16_bounded && !ip ? half_lists_filter_bound()
                                                         : s.radius_bound;
        vss::fill_bound(s.bound->data(), n_left, filter_bound, stream);
      } else if (po_seeded()) {
        // What the earlier blocks delivered to these rows, and their bounds: each from k distinct
        // pairs of probed clusters, so no sweep has to set one.
        po_load_block_state();
      } else if (s.first_met) {
        // No sweep came before: each row is bounded as the read reaches its first cluster.
        vss::fill_bound(s.bound->data(), n_left, std::numeric_limits<float>::infinity(), stream);
      } else if (s.rescore && !s.seed) {
        // A scanned corpus re-scored sweep 0's answers chunk by chunk, while each was staged.
        if (_lists != nullptr && !s.sweep0_bound_from_codes) {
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
          st.acc_distances->view().data<float>(), n_left, k_join, s.bound->data(), stream);
        if (s.sweep0_bound_from_codes) {
          vss::float16_seed_upper_bound(s.bound->data(),
                                        s.probe_sqf->data(),
                                        s.probe_half_error->data(),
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
          st.acc_distances->view().data<float>(), n_left, k_join, s.bound->data(), stream);
      }
      if (s.rescore) {
        s.code_limit.emplace(static_cast<std::size_t>(n_left), stream, mr);
        refresh_code_limit(s.bound->data());
      }
      if (s.skip_certain) {
        s.certain_limit.emplace(static_cast<std::size_t>(n_left), stream, mr);
        // A pair skips its re-score only when its code distance proves D <= b (1 - 2 rho), rho
        // the re-score's relative error: its FP32 distance is then below b, so the join returns
        // exactly the pairs whose FP32 distance is within the radius.
        auto const rho = 1.01 * (static_cast<double>((dim + 31) / 32) + 7) * 0x1p-24;
        rmm::device_uvector<float> strict(static_cast<std::size_t>(n_left), stream, mr);
        vss::fill_bound(
          strict.data(), n_left, static_cast<float>(s.radius_bound * (1 - 2 * rho)), stream);
        code_limits(strict.data(), s.certain_limit->data(), true);
      }
      // A radius join's buffer only has to amortize the flush that appends it to the result.
      if (!building_for_pairs) {
        w.candidates.emplace(radius_join
                               ? std::int64_t{1} << 22
                               : std::max<std::int64_t>(std::int64_t{1} << 22, 4 * n_left * k_join),
                             stream,
                             mr);
      }
    }
    if (grouped_sweep0) {
      // Each cluster is contiguous in the device lists, so one task group covers it whole.
      std::vector<vss::nearest_task> tasks;
      auto const& offsets = _lists->offsets;
      for (std::size_t c = 0; c + 1 < offsets.size(); ++c) {
        auto const nearest = static_cast<std::int64_t>(nearest_edges[c]);
        auto const n_rows  = offsets[c + 1] - offsets[c];
        if (nearest == 0 || n_rows == 0) { continue; }
        for (std::int64_t e = 0; e < nearest; e += vss::kNearestTaskProbes) {
          tasks.push_back({offsets[c],
                           n_rows,
                           edge_begin[c] + e,
                           static_cast<std::int32_t>(
                             std::min<std::int64_t>(vss::kNearestTaskProbes, nearest - e)),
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
      bool const f16 = !s.int8_search;
      vss::nearest_cluster_topk(
        device_tasks.data(),
        static_cast<std::int64_t>(tasks.size()),
        f16,
        _lists->device_vectors->data(),
        static_cast<std::int64_t>(_lists->row_bytes()),
        f16 ? static_cast<void const*>(_lists->row_sq_f32->data()) : _lists->row_sq->data(),
        s.routed_rows,
        f16 ? static_cast<void const*>(s.probe_f16->data()) : s.probe_i8->data(),
        f16 ? static_cast<void const*>(s.probe_sqf->data()) : s.probe_sq->data(),
        k_join,
        st.acc_distances->mutable_view().data<float>(),
        st.acc_neighbors->mutable_view().data<std::int64_t>(),
        stream);
    }
  }

  [[nodiscard]] static std::int64_t first_met_key(std::size_t chunk, std::size_t run)
  {
    return (static_cast<std::int64_t>(chunk) << 24) | static_cast<std::int64_t>(run);
  }

  /// Decides whether this block reads the scanned corpus once, and if so reorders @p clusters so
  /// each row leads with the cluster the read reaches first.
  ///
  /// The bounded search over a scanned corpus bounds each row by the k-th distance within one of
  /// its clusters before it filters the others. With the nearest cluster as that one, the bound is
  /// tight but is set by a sweep of its own, which reads every chunk holding some row's nearest
  /// cluster: a part of the corpus when the probe rows arrive in cluster order (a self-join's
  /// block), all of it when they do not (any other probe table), and then a block reads the corpus
  /// twice. Any cluster's k-th bounds the row, so the first one the filter's own read reaches can
  /// set it as its chunk is staged, and the merges after each chunk lower it from there: one read,
  /// for more candidates re-scored. Taken when the first sweep would read more than half the
  /// chunks. SIRIUS_VSS_FIRST_MET=1 | 0 forces either.
  void first_met_rule(rmm::device_uvector<std::int32_t>& clusters)
  {
    auto const* forced = std::getenv("SIRIUS_VSS_FIRST_MET");
    if (forced != nullptr && std::string_view{forced} == "0") { return; }
    if (!_op.block_rows_on_host() || radius_join || pair_step != nullptr || building_for_pairs ||
        st.earlier_cut != nullptr || ip || _op._chunk_cluster_runs.empty() || po_seeded()) {
      return;
    }
    auto const n_clusters = static_cast<std::size_t>(_op._n_clusters);
    // Where the read meets each cluster: its first run of enough rows to hold k neighbours with
    // room, so a sliver cut off by a chunk's end sets no row's bound.
    auto const enough = std::max<std::int64_t>(k_join, 64);
    std::vector<std::int32_t> order(n_clusters, std::numeric_limits<std::int32_t>::max());
    std::vector<std::int64_t> met_at(n_clusters, -1);
    std::int32_t at = 0;
    for (std::size_t j = 0; j < _op._chunk_cluster_runs.size(); ++j) {
      auto const& runs = _op._chunk_cluster_runs[j];
      for (std::size_t run = 0; run < runs.size(); ++run, ++at) {
        auto const c = static_cast<std::size_t>(runs[run].cluster);
        if (met_at[c] < 0 && runs[run].end - runs[run].begin >= enough) {
          met_at[c] = first_met_key(j, run);
          order[c]  = at;
        }
      }
    }
    std::size_t led_chunks = 0;
    {
      auto const led = vss::clusters_leading_a_row(
        clusters, n_left, s.n_probes, static_cast<std::int32_t>(n_clusters), stream, mr);
      for (auto const& runs : _op._chunk_cluster_runs) {
        for (auto const& run : runs) {
          if (led[static_cast<std::size_t>(run.cluster)] != 0) {
            ++led_chunks;
            break;
          }
        }
      }
    }
    bool const wanted = forced != nullptr ? std::string_view{forced} == "1"
                                          : 2 * led_chunks > _op._chunk_cluster_runs.size();
    if (dbg) {
      std::fprintf(stderr,
                   "[vecjoin-phase] first-met rule: a nearest-cluster sweep would read %zu of %zu "
                   "chunks: %s\n",
                   led_chunks,
                   _op._chunk_cluster_runs.size(),
                   wanted ? "one read, bounds set as clusters are met" : "nearest-cluster sweep");
    }
    if (!wanted) { return; }
    vss::lead_with_first_in_order(clusters, n_left, s.n_probes, order, stream, mr);
    s.first_met    = true;
    s.first_met_at = std::move(met_at);
  }

  /// Bounds the rows chunk @p j's clusters lead (first_met_rule()): each is ranked against its
  /// cluster's run here in FP32, and the largest of its k exact distances becomes its bound, before
  /// the chunk's filter reads it.
  void bound_first_met(std::size_t j, float const* chunk_data, std::int64_t chunk_n)
  {
    account_scope const in_stage{acct, vector_join_account::first_bound, true};
    auto const& runs          = runs_of(j);
    auto const& edge_begin    = s.routed->edge_begin;
    auto const& nearest_edges = s.routed->nearest_edges;
    std::vector<std::size_t> met;
    for (std::size_t run = 0; run < runs.size(); ++run) {
      auto const c = static_cast<std::size_t>(runs[run].cluster);
      if (nearest_edges[c] > 0 && s.first_met_at[c] == first_met_key(j, run)) { met.push_back(run); }
    }
    if (met.empty()) { return; }
    std::vector<float const*> bases;
    bases.reserve(met.size());
    for (auto const run : met) {
      if (runs[run].end > chunk_n) {
        throw std::runtime_error("[sirius_physical_vector_join_stream] cluster column chunk " +
                                 std::to_string(j) + " describes row " +
                                 std::to_string(runs[run].end) + " but the vector column's chunk " +
                                 "holds " + std::to_string(chunk_n));
      }
      bases.push_back(chunk_data + runs[run].begin * dim);
    }
    rmm::device_uvector<float const*> device_bases(bases.size(), stream, mr);
    // From a pageable vector, so the copy has completed when the call returns.
    CUDF_CUDA_TRY(cudaMemcpyAsync(device_bases.data(),
                                  bases.data(),
                                  bases.size() * sizeof(float const*),
                                  cudaMemcpyHostToDevice,
                                  stream.get()));
    std::vector<std::int64_t> host_rows_c;
    for (std::size_t i = 0; i < met.size(); ++i) {
      auto const& slice     = runs[met[i]];
      auto const c          = static_cast<std::size_t>(slice.cluster);
      auto const slice_rows = slice.end - slice.begin;
      auto const slice_view =
        raft::make_device_matrix_view<const float, std::int64_t, raft::row_major>(
          chunk_data + slice.begin * dim, slice_rows, dim);
      vss::exact_rows source;
      source.copy_blocks    = device_bases.data() + i;
      source.rows_per_block = std::numeric_limits<std::int64_t>::max();
      auto const led        = static_cast<std::int64_t>(nearest_edges[c]);
      for (std::int64_t at = 0; at < led; at += kFirstMetPieceRows) {
        auto const m       = std::min(kFirstMetPieceRows, led - at);
        auto const* rows_c = s.routed_rows + edge_begin[c] + at;
        if (st.probe_rows_on_host) {
          host_rows_c.resize(static_cast<std::size_t>(m));
          CUDF_CUDA_TRY(cudaMemcpyAsync(host_rows_c.data(),
                                        rows_c,
                                        host_rows_c.size() * sizeof(std::int64_t),
                                        cudaMemcpyDeviceToHost,
                                        stream.get()));
          stream.sync();
          auto const floats = static_cast<std::size_t>(m * dim);
          auto* const gathered =
            w.query_stage.next(std::max(floats, static_cast<std::size_t>(routed_queries->size())));
          st.host_rows->gather(host_rows_c.data(), static_cast<std::size_t>(m), gathered);
          CUDF_CUDA_TRY(cudaMemcpyAsync(routed_queries->data(),
                                        gathered,
                                        floats * sizeof(float),
                                        cudaMemcpyHostToDevice,
                                        stream.get()));
          w.query_stage.sent(stream);
        } else {
          vss::gather_rows(
            s.search_queries.data_handle(), dim, rows_c, m, routed_queries->data(), stream);
        }
        auto const queries_view =
          raft::make_device_matrix_view<const float, std::int64_t, raft::row_major>(
            routed_queries->data(), m, dim);
        auto const knn =
          gemm_search_enabled() && vss::gemm_search_supports(s.search_metric)
            ? vss::gemm_topk(res, slice_view, queries_view, k_join, s.search_metric, mr)
            : vss::brute_force_knn_untrimmed(
                res, vss::brute_force_build(res, slice_view, s.search_metric), queries_view, k_join, mr);
        vss::exact_distances(routed_queries->data(),
                             nullptr,
                             knn.k,
                             knn.neighbors->view().data<std::int64_t>(),
                             knn.distances->mutable_view().data<float>(),
                             m * knn.k,
                             source,
                             dim,
                             stream,
                             mr,
                             nullptr,
                             0.f,
                             ip);
        if (s.half_intervals) {
          vss::half_interval_upper(knn.distances->mutable_view().data<float>(),
                                   nullptr,
                                   0,
                                   nullptr,
                                   bound_rounding(j),
                                   vss::half_interval_widening(dim),
                                   m * knn.k,
                                   stream);
        }
        if (knn.k == k_join) {
          vss::lower_bound_to_row_max(
            knn.distances->view().data<float>(), rows_c, m, knn.k, s.bound->data(), stream);
        }
        w.scanned_pairs += slice_rows * m;
        ++w.first_met_slices;
        // The answer's columns go with this scope; the bound's kernel reads them.
        stream.sync();
      }
    }
  }

  /// Sweep 0 over a scanned corpus with the block's rows on the host: the @p m rows routed to
  /// @p slice (its cluster's nearest rows when @p nearest) ranked against it in FP32 a piece of
  /// kFirstMetPieceRows at a time, each row's k made exact from the slice's rows and folded into
  /// its answer. Rows are ranked independently, so the pieces give what one search would.
  void rank_on_host_rows(chunk_cluster_run const& slice,
                         std::size_t j,
                         vss::dataset_matrix_view slice_view,
                         std::int64_t const* rows_c,
                         std::int64_t m,
                         bool nearest,
                         std::int64_t k_eff,
                         std::int64_t id_base,
                         vss::exact_rows const* source)
  {
    auto const& edge_begin    = s.routed->edge_begin;
    auto const& nearest_edges = s.routed->nearest_edges;
    auto const cluster        = static_cast<std::size_t>(slice.cluster);
    std::vector<std::int64_t> slice_rows_c;
    std::int64_t const* host_rows_c = nullptr;
    if (nearest) {
      // A cluster's nearest rows are read on the host for every slice, and a copy per slice
      // would wait for the search of the slice before it, so they all come over once.
      if (w.nearest_at.empty()) {
        w.nearest_at.assign(nearest_edges.size() + 1, 0);
        for (std::size_t c = 0; c < nearest_edges.size(); ++c) {
          w.nearest_at[c + 1] = w.nearest_at[c] + static_cast<std::int64_t>(nearest_edges[c]);
        }
        w.nearest_rows.resize(static_cast<std::size_t>(w.nearest_at.back()));
        for (std::size_t c = 0; c < nearest_edges.size(); ++c) {
          if (nearest_edges[c] == 0) { continue; }
          CUDF_CUDA_TRY(
            cudaMemcpyAsync(w.nearest_rows.data() + w.nearest_at[c],
                            s.routed_rows + edge_begin[c],
                            static_cast<std::size_t>(nearest_edges[c]) * sizeof(std::int64_t),
                            cudaMemcpyDeviceToHost,
                            stream.get()));
        }
        stream.sync();
      }
      host_rows_c = w.nearest_rows.data() + w.nearest_at[cluster];
    } else {
      slice_rows_c.resize(static_cast<std::size_t>(m));
      CUDF_CUDA_TRY(cudaMemcpyAsync(slice_rows_c.data(),
                                    rows_c,
                                    slice_rows_c.size() * sizeof(std::int64_t),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      stream.sync();
      host_rows_c = slice_rows_c.data();
    }
    auto const piece_rows = static_cast<std::int64_t>(routed_queries->size()) / dim;
    auto const ranked     = s.search_metric;
    for (std::int64_t at = 0; at < m; at += piece_rows) {
      auto const n      = std::min(piece_rows, m - at);
      auto const floats = static_cast<std::size_t>(n * dim);
      auto* const gathered =
        w.query_stage.next(std::max(floats, static_cast<std::size_t>(routed_queries->size())));
      st.host_rows->gather(host_rows_c + at, static_cast<std::size_t>(n), gathered);
      CUDF_CUDA_TRY(cudaMemcpyAsync(routed_queries->data(),
                                    gathered,
                                    floats * sizeof(float),
                                    cudaMemcpyHostToDevice,
                                    stream.get()));
      w.query_stage.sent(stream);
      auto const queries_view =
        raft::make_device_matrix_view<const float, std::int64_t, raft::row_major>(
          routed_queries->data(), n, dim);
      auto const knn =
        gemm_search_enabled() && vss::gemm_search_supports(ranked)
          ? vss::gemm_topk(res, slice_view, queries_view, k_eff, ranked, mr)
          : vss::brute_force_knn_untrimmed(
              res, vss::brute_force_build(res, slice_view, ranked), queries_view, k_eff, mr);
      if (source != nullptr) {
        vss::exact_distances(routed_queries->data(),
                             nullptr,
                             knn.k,
                             knn.neighbors->view().data<std::int64_t>(),
                             knn.distances->mutable_view().data<float>(),
                             n * knn.k,
                             *source,
                             dim,
                             stream,
                             mr,
                             nullptr,
                             0.f,
                             ip);
      }
      if (s.half_intervals) {
        vss::half_interval_upper(knn.distances->mutable_view().data<float>(),
                                 nullptr,
                                 0,
                                 nullptr,
                                 bound_rounding(j),
                                 vss::half_interval_widening(dim),
                                 n * knn.k,
                                 stream);
      }
      vss::fold_topk_rows(st.acc_distances->mutable_view().data<float>(),
                          st.acc_neighbors->mutable_view().data<std::int64_t>(),
                          k_join,
                          knn.distances->view().data<float>(),
                          knn.neighbors->view().data<std::int64_t>(),
                          knn.k,
                          k_eff,
                          rows_c + at,
                          n,
                          id_base,
                          stream,
                          nullptr);
    }
  }

  /// Filters or ranks one chunk of the pass against every probe row routed to its clusters, then
  /// stages the next chunk while the device works on this one.
  void search_chunk(std::size_t ci)
  {
    auto const& edge_begin    = s.routed->edge_begin;
    auto const& nearest_edges = s.routed->nearest_edges;
    auto const j              = (*chunks)[ci];
    cnt.chunk                 = j;
    _op.stop_if_query_ended();
    if (std::exchange(prefetch_waits, false)) {
      account_scope const in_stage{acct, vector_join_account::chunk_stage};
      prefetched = stage_next(j);
    }
    auto staged = take_prefetched();
    // A throw frees the staged chunk on the stream it was read on: the kernels reading it on this
    // one end first.
    sync_stream_on_throw const staged_in_use{stream};
    read_further(ci);
    if (pair_step == nullptr && block != nullptr) {
      inject_test_oom("SIRIUS_VSS_TEST_WALK_OOM_ONE_IN", "in a block's walk");
    }
    // Only sweep 1's filter over a scanned corpus reads the rows as stored.
    if (staged.half && !(s.scan_f16 && sweep == 1 && !s.direct_cosine)) {
      staged.half->set_stream(stream);
      staged.half.reset();
    }
    auto const chunk_base     = _op._chunk_row_base[j];
    float const* chunk_data   = nullptr;
    std::int64_t chunk_n      = 0;
    // Chunk j's stored rows and their norms, where a direct sweep reads them.
    std::byte const* compact     = nullptr;
    std::byte const* chunk_norms = nullptr;
    std::optional<rmm::device_buffer> widened;
    // A cosine chunk normalized for the every-cluster search (direct_cosine).
    std::optional<rmm::device_uvector<float>> unit_chunk;
    if (direct) {
      chunk_n = _lists->rows_in_chunk(static_cast<std::int64_t>(j));
      check_chunk_base(j, chunk_base);
      compact = copy_compact ? static_cast<std::byte const*>(staged.buffer->data())
                             : static_cast<std::byte const*>(_lists->device_vectors->data()) +
                                 static_cast<std::size_t>(chunk_base) * _lists->row_bytes();
      if (s.list_norms != nullptr) {
        chunk_norms = copy_compact ? compact + staged_rows_bytes(chunk_n)
                                   : static_cast<std::byte const*>(s.list_norms) +
                                       static_cast<std::size_t>(chunk_base) * 4;
      }
    } else if (widen_compact) {
      chunk_n = _lists->rows_in_chunk(static_cast<std::int64_t>(j));
      check_chunk_base(j, chunk_base);
      widened.emplace(static_cast<std::size_t>(chunk_n * dim) * sizeof(float), stream, mr);
      vss::widen_float16(static_cast<std::uint16_t const*>(staged.buffer->data()),
                         chunk_n * dim,
                         static_cast<float*>(widened->data()),
                         stream);
      chunk_data = static_cast<float const*>(widened->data());
    } else {
      auto const chunk_view = vss::list_column_as_dataset_view(staged.view, dim);
      chunk_data            = chunk_view.data_handle();
      chunk_n               = chunk_view.extent(0);
      if (s.direct_cosine && chunk_n > 0) {
        unit_chunk.emplace(static_cast<std::size_t>(chunk_n * dim), stream, mr);
        vss::normalize_rows(chunk_data, chunk_n, dim, unit_chunk->data(), stream);
        chunk_data = unit_chunk->data();
      }
    }
    // A scanned chunk read by the re-score: sweep 1's candidates carry corpus rows, which the
    // one block below maps onto the chunk (rows_per_block past any row, so block 0 always, its
    // base chunk_base rows before the chunk); sweep 0's ranked answers carry rows local to
    // their slice, one block per slice.
    std::optional<rmm::device_uvector<float const*>> scan_blocks;
    std::optional<rmm::device_uvector<std::uint16_t>> scan_f16_rows;
    std::optional<rmm::device_uvector<float>> scan_sqf;
    // The two-stage filter reads this chunk's projections, and none of an earlier chunk's.
    std::optional<rmm::device_uvector<std::uint16_t>> chunk_prefix;
    std::optional<rmm::device_uvector<float>> chunk_prefix_sq;
    if (s.prefix_filter) { s.prefix_filter->clear_corpus(); }
    auto scan_source = [&](std::size_t block) {
      vss::exact_rows src;
      src.copy_blocks    = scan_blocks->data() + block;
      src.rows_per_block = std::numeric_limits<std::int64_t>::max();
      return src;
    };
    if (s.first_met && sweep == 1 && chunk_n > 0) { bound_first_met(j, chunk_data, chunk_n); }
    if (s.scan_f16 && chunk_n > 0) {
      auto const& runs = runs_of(j);
      std::vector<float const*> bases;
      if (sweep == 1) {
        // Unsigned arithmetic: the base may lie before the allocation, and only rows of the
        // chunk are ever added back onto it.
        bases.push_back(
          reinterpret_cast<float const*>(reinterpret_cast<std::uintptr_t>(chunk_data) -
                                         static_cast<std::uintptr_t>(chunk_base) *
                                           static_cast<std::uintptr_t>(dim) * sizeof(float)));
      } else {
        for (auto const& slice : runs) {
          bases.push_back(chunk_data + slice.begin * dim);
        }
      }
      scan_blocks.emplace(bases.size(), stream, mr);
      // From a pageable vector, so the copy has completed when the call returns.
      CUDF_CUDA_TRY(cudaMemcpyAsync(scan_blocks->data(),
                                    bases.data(),
                                    bases.size() * sizeof(float const*),
                                    cudaMemcpyHostToDevice,
                                    stream.get()));
      if (sweep == 1) {
        // The chunk as the FLOAT16 lists would hold it: rounded rows, their norms, and the
        // largest rounding error and norm, which this chunk's filter limit allows for.
        // A chunk stored in half precision came with those rows; rounding its widened copy would
        // only make them again.
        std::uint16_t const* half_rows = nullptr;
        if (staged.half) {
          half_rows = reinterpret_cast<std::uint16_t const*>(
            static_cast<std::byte const*>(staged.half->data()) + staged.half_values_at);
        } else {
          scan_f16_rows.emplace(static_cast<std::size_t>(chunk_n * dim), stream, mr);
          vss::narrow_to_float16(chunk_data, chunk_n * dim, scan_f16_rows->data(), stream);
          half_rows = scan_f16_rows->data();
        }
        scan_sqf.emplace(static_cast<std::size_t>(chunk_n), stream, mr);
        rmm::device_uvector<unsigned int> maxima(2, stream, mr);
        CUDF_CUDA_TRY(cudaMemsetAsync(maxima.data(), 0, 2 * sizeof(unsigned int), stream.get()));
        vss::half_rows_norms(chunk_data,
                             half_rows,
                             chunk_n,
                             dim,
                             scan_sqf->data(),
                             nullptr,
                             maxima.data(),
                             maxima.data() + 1,
                             stream);
        unsigned int bits[2] = {0, 0};
        CUDF_CUDA_TRY(
          cudaMemcpyAsync(bits, maxima.data(), sizeof(bits), cudaMemcpyDeviceToHost, stream.get()));
        stream.sync();
        float max_sq = 0;
        std::memcpy(&row_half_error, &bits[0], sizeof(float));
        std::memcpy(&max_sq, &bits[1], sizeof(float));
        row_norm_max = std::sqrt(max_sq);
        if (s.half_intervals) {
          // The staged rows are the half copies themselves; what the rounding took from each
          // FP32 row is on record, and the filter limit allows for the chunk's largest.
          if (_op._half_row_error.size() < static_cast<std::size_t>(chunk_base + chunk_n)) {
            throw std::runtime_error(
              "[sirius_physical_vector_join_stream] corpus chunk " + std::to_string(j) +
              " has rows without a half-precision rounding error on record");
          }
          row_half_error = _op._half_chunk_error[j];
          chunk_error.emplace(static_cast<std::size_t>(chunk_n), stream, mr);
          chunk_error_base = chunk_base;
          // From a pageable vector, so the copy has completed when the call returns.
          CUDF_CUDA_TRY(cudaMemcpyAsync(chunk_error->data(),
                                        _op._half_row_error.data() + chunk_base,
                                        static_cast<std::size_t>(chunk_n) * sizeof(float),
                                        cudaMemcpyHostToDevice,
                                        stream.get()));
        }
        if (!(row_norm_max < 65504.f)) {
          throw std::runtime_error(
            "[sirius_physical_vector_join_stream] a corpus row norm of " +
            std::to_string(row_norm_max) +
            " is outside float16's range for the bounded search over a scanned corpus; "
            "SIRIUS_VSS_SCAN_BOUNDED=0 searches it in FP32");
        }
        if (s.prefix_filter && s.half_intervals) {
          stage_chunk_prefix(chunk_data, half_rows, chunk_n, chunk_prefix, chunk_prefix_sq);
        }
        refresh_code_limit(s.bound->data());
        compact      = reinterpret_cast<std::byte const*>(half_rows);
        chunk_norms  = reinterpret_cast<std::byte const*>(scan_sqf->data());
        exact_source = scan_source(0);
      }
    }

    cnt_radius_rows(j, chunk_data, chunk_n);
    auto const& runs     = grouped_sweep0 ? no_runs : runs_of(j);
    auto const first_run = pair_step != nullptr ? pair_at.run : std::size_t{0};
    for (auto run = first_run; run < runs.size(); ++run) {
      auto const& slice = runs[run];
      // With a fixed count to let pairs out at, what the filter found so far is decided first.
      if (pair_step != nullptr && flush_pairs && s.any_bounded && run > first_run) { check_group(); }
      if (pair_step != nullptr && holds_enough_to_stop()) {
        stopped_at = rest_of_chunk(run, 0, pair_at.call_rows);
        break;
      }
      auto eb          = edge_begin[static_cast<std::size_t>(slice.cluster)];
      auto ee          = edge_begin[static_cast<std::size_t>(slice.cluster) + 1];
      auto const split = eb + nearest_edges[static_cast<std::size_t>(slice.cluster)];
      if (s.any_bounded && !radius_join && (!s.rescore || s.seed)) {
        (sweep == 0 ? ee : eb) = split;
      }
      if (s.rescore && sweep == 0) { ee = split; }
      if (eb == ee) { continue; }
      // The slice was cut from the cluster column's chunk j; this is the first point at
      // which the vector column's chunk j is resident and its row count exactly known. The
      // two are the same pin's row groups, so a mismatch is a broken invariant rather than
      // a user error -- but it would read past the end of the chunk, so it is checked.
      if (slice.end > chunk_n) {
        throw std::runtime_error("[sirius_physical_vector_join_stream] cluster column chunk " +
                                 std::to_string(j) + " describes row " + std::to_string(slice.end) +
                                 " but the vector column's chunk " + "holds " +
                                 std::to_string(chunk_n) + "; both must come from the same pin");
      }
      auto slice_rows = slice.end - slice.begin;
      if (st.earlier_cut != nullptr) {
        auto const* first = st.earlier_cut + chunk_base + slice.begin;
        slice_rows        = std::lower_bound(first, first + slice_rows, st.probe_key_max) - first;
        if (slice_rows == 0) { continue; }
      }
      auto const slice_view =
        raft::make_device_matrix_view<const float, std::int64_t, raft::row_major>(
          chunk_data == nullptr ? nullptr : chunk_data + slice.begin * dim, slice_rows, dim);
      auto const k_eff = std::min<std::int64_t>(k_join, slice_rows);

      // ONE search per slice: every row routed here searches the same dataset, and the
      // fold's dominant term is per call rather than per pair (X1 measured 278 us/call at
      // 42-96% of runtime). The rows are gathered into one query matrix; a row is gathered
      // once per cluster it visits, so the copies total n_probes probe batches per join --
      // the price of routing rows rather than runs.
      auto const m       = ee - eb;
      auto const* rows_c = s.routed_rows + eb;
      if (st.probe_rows_on_host && sweep == 0 && !s.seed && !radius_join && !s.f16_sweep0 &&
          !s.int8_search && s.rescore) {
        w.scanned_pairs += slice_rows * m;
        std::optional<vss::exact_rows> source;
        if (s.scan_f16) {
          source = scan_source(static_cast<std::size_t>(&slice - runs_of(j).data()));
        }
        rank_on_host_rows(slice,
                          j,
                          slice_view,
                          rows_c,
                          m,
                          eb == edge_begin[static_cast<std::size_t>(slice.cluster)] && ee == split,
                          k_eff,
                          chunk_base + slice.begin,
                          source ? &*source : nullptr);
        continue;
      }
      if (st.probe_rows_on_host) {
        if (sweep == 0) {
          auto const cluster = static_cast<std::size_t>(slice.cluster);
          std::vector<std::int64_t> slice_rows_c;
          std::int64_t const* host_rows_c = nullptr;
          if (eb == edge_begin[cluster] && ee == split) {
            // The usual sweep 0, a cluster's nearest rows. They are read on the host for every
            // slice, and a copy per slice would wait for the search of the slice before it, so
            // they all come over once.
            if (w.nearest_at.empty()) {
              w.nearest_at.assign(nearest_edges.size() + 1, 0);
              for (std::size_t c = 0; c < nearest_edges.size(); ++c) {
                w.nearest_at[c + 1] = w.nearest_at[c] + static_cast<std::int64_t>(nearest_edges[c]);
              }
              w.nearest_rows.resize(static_cast<std::size_t>(w.nearest_at.back()));
              for (std::size_t c = 0; c < nearest_edges.size(); ++c) {
                if (nearest_edges[c] == 0) { continue; }
                CUDF_CUDA_TRY(cudaMemcpyAsync(
                  w.nearest_rows.data() + w.nearest_at[c],
                  s.routed_rows + edge_begin[c],
                  static_cast<std::size_t>(nearest_edges[c]) * sizeof(std::int64_t),
                  cudaMemcpyDeviceToHost,
                  stream.get()));
              }
              stream.sync();
            }
            host_rows_c = w.nearest_rows.data() + w.nearest_at[cluster];
          } else {
            slice_rows_c.resize(static_cast<std::size_t>(m));
            CUDF_CUDA_TRY(cudaMemcpyAsync(slice_rows_c.data(),
                                          rows_c,
                                          slice_rows_c.size() * sizeof(std::int64_t),
                                          cudaMemcpyDeviceToHost,
                                          stream.get()));
            stream.sync();
            host_rows_c = slice_rows_c.data();
          }
          auto const floats = static_cast<std::size_t>(m * dim);
          if (floats > routed_queries->size()) {
            throw std::logic_error(
              "[sirius_physical_vector_join_stream] a sweep over host probe rows gathers a slice "
              "past its piece");
          }
          auto* const gathered =
            w.query_stage.next(std::max(floats, static_cast<std::size_t>(routed_queries->size())));
          st.host_rows->gather(host_rows_c, static_cast<std::size_t>(m), gathered);
          CUDF_CUDA_TRY(cudaMemcpyAsync(routed_queries->data(),
                                        gathered,
                                        floats * sizeof(float),
                                        cudaMemcpyHostToDevice,
                                        stream.get()));
          w.query_stage.sent(stream);
        }
      } else if (!direct && pair_step == nullptr) {
        vss::gather_rows(
          s.search_queries.data_handle(), dim, rows_c, m, routed_queries->data(), stream);
      }
      // Sweep 1 over host probe rows gathers none: it reads no probe row here.
      auto const queries_view =
        raft::make_device_matrix_view<const float, std::int64_t, raft::row_major>(
          routed_queries ? routed_queries->data() : nullptr, m, dim);
      w.scanned_pairs += slice_rows * m;
      // Neighbour ids come back local to the slice; the slice's own start in corpus row
      // space is the base that makes them corpus row ids, exactly as the chunk offset does
      // in the exhaustive fold.
      auto const id_base = chunk_base + slice.begin;
      // Lists are in cluster order, not pin order; their row map turns a layout row back into
      // the pin row every later stage reads the corpus by.
      auto const* id_map = _lists != nullptr
                             ? static_cast<const std::int64_t*>(_lists->row_ids->data()) + id_base
                             : nullptr;

      if (sweep == 1 || s.seed) {
        bounded_slice const sl =
          s.f16_bounded
            ? bounded_slice{reinterpret_cast<std::uint16_t const*>(compact) + slice.begin * dim,
                            reinterpret_cast<float const*>(chunk_norms) + slice.begin,
                            slice_rows,
                            id_base,
                            nullptr,
                            rows_c,
                            m}
            : bounded_slice{reinterpret_cast<std::int8_t const*>(compact) + slice.begin * dim,
                            reinterpret_cast<std::int32_t const*>(chunk_norms) + slice.begin,
                            slice_rows,
                            id_base,
                            s.rescore ? nullptr : id_map,
                            rows_c,
                            m};
        if (s.stretch_sweep0 && sweep == 0) {
          // The slice's rows, from row `at` of its cluster, cut where the cluster's stretches
          // end; each piece waits for its stretch's round (after this loop).
          auto const c    = static_cast<std::size_t>(slice.cluster);
          auto const at   = id_base - _lists->offsets[c];
          auto const ends = stretch_ends(_lists->offsets[c + 1] - _lists->offsets[c]);
          if (stretches.size() < ends.size()) { stretches.resize(ends.size()); }
          for (std::size_t i = 0; i < ends.size(); ++i) {
            auto const from = std::max(i == 0 ? std::int64_t{0} : ends[i - 1], at);
            auto const to   = std::min(ends[i], at + slice_rows);
            if (from >= to) { continue; }
            auto const o = from - at;
            auto piece   = sl;
            piece.x      = static_cast<std::byte const*>(sl.x) + o * dim * (s.f16_bounded ? 2 : 1);
            piece.x_sq   = static_cast<std::byte const*>(sl.x_sq) + o * 4;
            piece.n      = to - from;
            piece.id_base += o;
            if (piece.id_map != nullptr) { piece.id_map += o; }
            stretches[i].push_back(piece);
          }
          continue;
        }
        if (s.running_bound_rows > 0) {
          for (std::int64_t o = 0; o < slice_rows;) {
            auto const n = std::min(slice_rows - o, w.running_piece - w.since_merge);
            auto piece   = sl;
            piece.x      = static_cast<std::byte const*>(sl.x) + o * dim * (s.f16_bounded ? 2 : 1);
            piece.x_sq   = static_cast<std::byte const*>(sl.x_sq) + o * 4;
            piece.n      = n;
            piece.id_base += o;
            if (piece.id_map != nullptr) { piece.id_map += o; }
            launch_bounded(piece);
            ++w.bounded_launches;
            w.bounded_padded += ((n + 127) / 128) * ((m + 127) / 128);
            group.push_back(piece);
            o += n;
            w.since_merge += n;
            if (w.since_merge >= w.running_piece) {
              check_group();
              if (s.hold_codes_pairs) {
                hold_trim();
              } else {
                flush();
              }
              w.since_merge   = 0;
              w.running_piece = std::min<std::int64_t>(2 * w.running_piece, std::int64_t{1} << 22);
            } else if (group.size() >= s.bounded_group) {
              check_group();
            } else {
              check_launch(piece);
            }
          }
          continue;
        }
        if (joins_group(m, slice_rows)) {
          deferred.push_back(sl);
        } else {
          launch_bounded(sl);
        }
        ++w.bounded_launches;
        w.bounded_padded += ((slice_rows + 127) / 128) * ((m + 127) / 128);
        group.push_back(sl);
        if (group.size() >= s.bounded_group) {
          check_group();
        } else {
          check_launch(sl);
        }
        continue;
      }

      if (radius_join && pair_step != nullptr) {
        if (!search_slice_of_pair(
              run, slice_view, rows_c, m, id_base, id_map, run == first_run ? pair_at.row : 0)) {
          break;
        }
        continue;
      }

      if (radius_join) {
        ++w.plain_slices;
        // Same construction as the exhaustive radius path: a slice's in-range pairs are
        // final when produced, so they are appended, never folded, and there is no k. The
        // kernel numbers query rows within the gathered matrix; rows_c maps them back.
        auto edges = threshold_search(res,
                                      slice_view,
                                      queries_view,
                                      s.search_radius,
                                      s.ranked_metric,
                                      mr,
                                      0,
                                      count_only && !keyed,
                                      &w.slices_screen);
        if (count_only && !keyed) {
          note_radius_part(edges.n_edges);
        } else if (edges.n_edges > 0) {
          auto left =
            cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
                                      vss::column_size(edges.n_edges, "vector join threshold"),
                                      cudf::mask_state::UNALLOCATED,
                                      stream,
                                      mr);
          vss::remap_radius_edges(edges.query_rows->view().data<std::int64_t>(),
                                  rows_c,
                                  left->mutable_view().data<std::int32_t>(),
                                  edges.neighbors->mutable_view().data<std::int64_t>(),
                                  edges.n_edges,
                                  id_base,
                                  stream,
                                  id_map);
          if (best_only) {
            fold_best(left->view().data<std::int32_t>(),
                      edges.neighbors->view().data<std::int64_t>(),
                      edges.distances->view().data<float>(),
                      edges.n_edges,
                      std::numeric_limits<float>::infinity(),
                      st.pin_keys,
                      nullptr);
            continue;
          }
          if (keyed) {
            keep_keyed(left->view().data<std::int32_t>(),
                       edges.neighbors->view().data<std::int64_t>(),
                       edges.distances->view().data<float>(),
                       edges.n_edges);
            continue;
          }
          found.left.push_back(std::move(left));
          found.neighbors.push_back(std::move(edges.neighbors));
          found.distances.push_back(std::move(edges.distances));
          note_radius_part(edges.n_edges);
        }
        continue;
      }

      if (!s.rescore && !s.int8_search && !s.f16_sweep0) { ++w.plain_slices; }
      if (!s.rescore && !s.int8_search && gemm_search_enabled() && w.slices_screen.open() &&
          vss::exact_screen_applies(s.ranked_metric, m, slice_rows)) {
        bool worthwhile = true;
        vss::screened_topk_fold(res,
                                slice_view,
                                queries_view,
                                k_eff,
                                s.ranked_metric,
                                {st.acc_distances->mutable_view().data<float>(),
                                 st.acc_neighbors->mutable_view().data<std::int64_t>(),
                                 n_left,
                                 k_join,
                                 rows_c,
                                 id_base,
                                 id_map},
                                mr,
                                &worthwhile);
        w.slices_screen.note(worthwhile);
        continue;
      }

      // The GEMM-ranked search, as in the exhaustive fold: it also carries none of cuVS's
      // per-call device synchronization, which is paid here once per slice.
      auto const knn = [&] {
        if (s.f16_sweep0) {
          vss::gather_bytes(s.probe_f16->data(),
                            dim * static_cast<std::int64_t>(sizeof(std::uint16_t)),
                            rows_c,
                            m,
                            routed_f16->data(),
                            stream);
          vss::gather_rows(s.probe_sqf->data(), 1, rows_c, m, routed_sqf->data(), stream);
          return vss::gemm_f16_topk(
            res,
            reinterpret_cast<std::uint16_t const*>(compact) + slice.begin * dim,
            reinterpret_cast<float const*>(chunk_norms) + slice.begin,
            slice_rows,
            routed_f16->data(),
            routed_sqf->data(),
            m,
            dim,
            k_eff,
            /*take_sqrt=*/false,
            mr);
        }
        if (s.int8_search) {
          vss::gather_bytes(s.probe_i8->data(), dim, rows_c, m, routed_i8->data(), stream);
          vss::gather_int32(s.probe_sq->data(), rows_c, m, routed_sq->data(), stream);
          return vss::gemm_int8_topk(
            res,
            reinterpret_cast<std::int8_t const*>(compact) + slice.begin * dim,
            reinterpret_cast<std::int32_t const*>(chunk_norms) + slice.begin,
            slice_rows,
            routed_i8->data(),
            routed_sq->data(),
            m,
            dim,
            k_eff,
            s.search_metric == cuvs::distance::DistanceType::L2SqrtExpanded && !s.bounded,
            mr);
        }
        // A re-scored sweep 0 only sets each row's bound, so it keeps the GEMM.
        auto const ranked = s.rescore ? s.search_metric : s.ranked_metric;
        return gemm_search_enabled() && vss::gemm_search_supports(ranked)
                 ? vss::gemm_topk(res, slice_view, queries_view, k_eff, ranked, mr)
                 : vss::brute_force_knn_untrimmed(
                     res, vss::brute_force_build(res, slice_view, ranked), queries_view, k_eff, mr);
      }();

      // Over a scanned corpus this sweep only sets each row's bound, the largest of its k
      // distances, so they are made exact first, read from the slice's rows. The accumulator
      // may then be out of order; only that largest distance is read before it is reset.
      if (s.scan_f16) {
        auto const s = static_cast<std::size_t>(&slice - runs_of(j).data());
        vss::exact_distances(routed_queries->data(),
                             nullptr,
                             knn.k,
                             knn.neighbors->view().data<std::int64_t>(),
                             knn.distances->mutable_view().data<float>(),
                             m * knn.k,
                             scan_source(s),
                             dim,
                             stream,
                             mr,
                             nullptr,
                             0.f,
                             ip);
      }
      if (s.half_intervals) {
        // The bound this sweep leaves is the largest of k upper ends.
        vss::half_interval_upper(knn.distances->mutable_view().data<float>(),
                                 nullptr,
                                 0,
                                 nullptr,
                                 bound_rounding(j),
                                 vss::half_interval_widening(dim),
                                 m * knn.k,
                                 stream);
      }
      // Fold in place: a row is routed to a cluster at most once, so the rows of one slice
      // are distinct and no two threads of the fold write the same accumulator row.
      vss::fold_topk_rows(st.acc_distances->mutable_view().data<float>(),
                          st.acc_neighbors->mutable_view().data<std::int64_t>(),
                          k_join,
                          knn.distances->view().data<float>(),
                          knn.neighbors->view().data<std::int64_t>(),
                          knn.k,
                          k_eff,
                          rows_c,
                          m,
                          id_base,
                          stream,
                          s.rescore ? nullptr : id_map);
    }

    // The searches above are issued, not finished. Staging the next needed chunk now runs its
    // H2D while the GPU works on this one.
    if (s.lists_on_host) { launch_deferred(); }
    if (!stopped_at && ci + 1 < chunks->size()) {
      prefetch_after(ci);
    } else {
      prefetched = staged_vector_chunk{};
    }
    if (s.keep_chunks && sweep == 0 && can_keep()) {
      kept.emplace(j, std::move(staged));
    } else {
      // A group that overflowed replays its slices, which read this chunk's staged rows: check
      // it while they are still there. A scanned chunk's candidates are re-scored from its
      // rows, so they are merged before it goes too.
      if (s.scan_f16 && sweep == 1) {
        check_group();
        flush();
        // A buffer grown for one slice goes back to its first size once empty.
        auto const first = std::max<std::int64_t>(std::int64_t{1} << 22, 4 * n_left * k_join);
        if (w.pending == 0 && w.candidates && w.candidates->capacity() > first) {
          w.candidates.reset();
          w.candidates.emplace(first, stream, mr);
        }
        exact_source = vss::exact_rows{};
        chunk_error.reset();
        if (po != nullptr && chunk_n == 0) {
          if (chunk_end_row(j) != _op._chunk_row_base[j]) {
            throw std::logic_error("[sirius_physical_vector_join_stream] pair-once: vector chunk " +
                                   std::to_string(j) + " is empty but its cluster chunk is not");
          }
          po->chunk_routed[j] = true;
        } else if (po != nullptr && po_block == 0 && po->general && !po->routes_carried()) {
          // The staged rows are half copies; the later rows are routed from their FP32 rows, as
          // their own blocks would route them without pair-once.
          if (chunk_base + chunk_n > po->block_start[1]) {
            account_scope const in_stage{acct, vector_join_account::rev_route, true};
            auto fp32 = stage_for_fold(*_op._corpus_exact, j, *mem_space, stream, stream);
            auto const view = vss::list_column_as_dataset_view(fp32.view, dim);
            if (view.extent(0) != chunk_n) {
              throw std::logic_error("[sirius_physical_vector_join_stream] pair-once: chunk " +
                                     std::to_string(j) + " holds " + std::to_string(view.extent(0)) +
                                     " FP32 rows for " + std::to_string(chunk_n) + " half rows");
            }
            ++pos.fp32_chunks;
            po_feed_pieces(chunk_base, view.data_handle(), chunk_n);
            release_staged(fp32);
          }
        } else if (po != nullptr && po_block == 0 && !po->routes_carried()) {
          account_scope const in_stage{acct, vector_join_account::rev_route, true};
          po_feed_pieces(chunk_base, chunk_data, chunk_n);
        } else if (po != nullptr) {
          po_reverse(j, chunk_base, chunk_data, chunk_n, reinterpret_cast<std::uint16_t const*>(compact));
        }
      } else if (s.any_bounded && (staged.buffer || staged.owner || staged.reader)) {
        check_group();
      }
      release_staged(staged);
    }
  }

  /// One cluster's rows of this chunk against the block rows routed to it, a part of them at a
  /// time, from @p first_row on. False when the task should stop here, with @ref stopped_at saying
  /// where.
  [[nodiscard]] bool search_slice_of_pair(std::size_t run,
                                          vss::dataset_matrix_view slice_view,
                                          std::int64_t const* rows_c,
                                          std::int64_t m,
                                          std::int64_t id_base,
                                          std::int64_t const* id_map,
                                          std::int64_t first_row)
  {
    auto call_rows = first_call_rows();
    for (auto at = first_row; at < m;) {
      auto const rows =
        std::min({call_rows, m - at, static_cast<std::int64_t>(routed_queries->size()) / dim});
      vss::gather_rows(
        s.search_queries.data_handle(), dim, rows_c + at, rows, routed_queries->data(), stream);
      auto const queries =
        raft::make_device_matrix_view<const float, std::int64_t, raft::row_major>(
          routed_queries->data(), rows, dim);
      std::optional<vss::threshold_join_result> edges;
      ++radius_calls;
      try {
        edges.emplace(threshold_search(
          res, slice_view, queries, s.search_radius, s.ranked_metric, mr, 0, count_only));
      } catch (std::exception const& shortage) {
        if (!search_can_shrink(shortage)) { throw; }
        stream.sync();
        if (found.held > 0) {
          stopped_at = rest_of_chunk(run, at, call_rows);
          return false;
        }
        if (rows == 1) { throw; }
        call_rows = rows / 2;
        continue;
      }
      call_rows = rows_for_next_call(call_rows, rows, edges->n_edges);
      if (count_only) {
        note_radius_part(edges->n_edges);
      } else if (edges->n_edges > 0) {
        auto left =
          cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
                                    vss::column_size(edges->n_edges, "vector join threshold"),
                                    cudf::mask_state::UNALLOCATED,
                                    stream,
                                    mr);
        vss::remap_radius_edges(edges->query_rows->view().data<std::int64_t>(),
                                rows_c + at,
                                left->mutable_view().data<std::int32_t>(),
                                edges->neighbors->mutable_view().data<std::int64_t>(),
                                edges->n_edges,
                                id_base,
                                stream,
                                id_map);
        auto const pairs = edges->n_edges;
        found.left.push_back(std::move(left));
        found.neighbors.push_back(std::move(edges->neighbors));
        found.distances.push_back(std::move(edges->distances));
        note_radius_part(pairs, /*may_stop=*/true);
      }
      at += rows;
      if (at < m && holds_enough_to_stop()) {
        stopped_at = rest_of_chunk(run, at, call_rows);
        return false;
      }
    }
    return true;
  }

  //===--------------------------------------------------------------------===//
  // Pair-once (pair_once_state)
  //===--------------------------------------------------------------------===//

  /// Whether this block's rows start from what earlier blocks delivered to them.
  [[nodiscard]] bool po_seeded() const { return po != nullptr && po_block > 0; }

  /// Chunk @p j's cluster runs as this block reads them: from its first row on.
  [[nodiscard]] std::vector<chunk_cluster_run> const& runs_of(std::size_t j) const
  {
    return s.po_runs.empty() ? _op._chunk_cluster_runs[j] : s.po_runs[j];
  }

  [[nodiscard]] std::int64_t chunk_end_row(std::size_t j) const
  {
    return j + 1 < _op._chunk_row_base.size() ? _op._chunk_row_base[j + 1] : _op._right_total_rows;
  }

  /// This block's place in the schedule, the table-wide state on first use, and the block's
  /// rows by cluster.
  void po_setup()
  {
    po = block != nullptr && pair_step == nullptr && !building_for_pairs ? _op._pair_once.get()
                                                                          : nullptr;
    if (po == nullptr) { return; }
    if (_op._half_error_column && !_op._corpus_exact && !_op._route_column) {
      throw std::logic_error(
        "[sirius_physical_vector_join_stream] pair-once taken over a corpus stored in half "
        "precision with its FP32 rows outside its batches");
    }
    po_block = static_cast<std::size_t>(block - _op._blocks.data());
    // The block that ended last may run again, when what follows its search in the same task runs
    // out of memory: its deliveries are in the done-sets, so the second run delivers nothing twice.
    if (po_block != po->blocks_finished && po_block + 1 != po->blocks_finished) {
      throw std::logic_error("[sirius_physical_vector_join_stream] pair-once: block " +
                             std::to_string(po_block) + " started after " +
                             std::to_string(po->blocks_finished) + " blocks ended");
    }
    po_start = po->block_start[po_block];
    po_end   = po->block_start[po_block + 1];
    auto const n_chunks   = _op._chunk_cluster_runs.size();
    auto const n_clusters = _op._n_clusters;
    // The plan placed the blocks by the vector column's chunks; the cluster runs are read from
    // the label column's. Both are the scan's batches, so their rows line up.
    std::int64_t at = 0;
    for (std::size_t j = 0; j < n_chunks; ++j) {
      if (_op._chunk_row_base[j] != at) {
        throw std::logic_error("[sirius_physical_vector_join_stream] pair-once: cluster chunk " +
                               std::to_string(j) + " starts at row " +
                               std::to_string(_op._chunk_row_base[j]) + ", the vector chunk at " +
                               std::to_string(at));
      }
      at += static_cast<std::int64_t>(_op._corpus->chunk_rows(j));
    }
    if (!po->allocated) {
      po->k          = k_join;
      po->probes     = s.n_probes;
      po->n_clusters = n_clusters;
      po->general    = _op._half_error_column.has_value();
      if (po->general) {
        po->slots = static_cast<std::int64_t>(pair_once_state::slots_per_k) * k_join;
        // SIRIUS_VSS_PAIR_ONCE_TEST_SLOTS (tests only, at least k) holds fewer, so that rows
        // overflow them and are settled early (po_merge_slots()).
        if (auto const* t = std::getenv("SIRIUS_VSS_PAIR_ONCE_TEST_SLOTS"); t != nullptr) {
          po->slots = std::clamp<std::int64_t>(std::atoll(t), k_join, po->slots);
        }
        po->slot_ids.assign(static_cast<std::size_t>(po->rows * po->slots), pair_once_state::slot_empty);
        po->slot_distances.assign(static_cast<std::size_t>(po->rows * po->slots),
                                  std::numeric_limits<float>::infinity());
      } else {
        po->ids.assign(static_cast<std::size_t>(po->rows * k_join), -1);
        po->distances.assign(static_cast<std::size_t>(po->rows * k_join),
                             std::numeric_limits<float>::infinity());
      }
      po->bound.assign(static_cast<std::size_t>(po->rows), std::numeric_limits<float>::infinity());
      auto const routed = static_cast<std::size_t>((po->rows - po->block_start[1]) * s.n_probes);
      if (_op._route_column) {
        if (_op._route_probes != s.n_probes ||
            _op._carried_route16.size() + _op._carried_route32.size() !=
              static_cast<std::size_t>(po->rows * s.n_probes)) {
          throw std::logic_error(
            "[sirius_physical_vector_join_stream] pair-once: the rows carry routing for " +
            std::to_string(_op._route_probes) + " probes, the join probes " +
            std::to_string(s.n_probes));
        }
        po->carried16 = _op._carried_route16.empty() ? nullptr : _op._carried_route16.data();
        po->carried32 = _op._carried_route32.empty() ? nullptr : _op._carried_route32.data();
      } else if (n_clusters <= 65536) {
        po->route16.assign(routed, 0);
      } else {
        po->route32.assign(routed, 0);
      }
      po->chunk_routed.assign(n_chunks, false);
      po->chunk_probes.assign(
        n_chunks, std::vector<std::uint64_t>(static_cast<std::size_t>((n_clusters + 63) / 64), 0));
      if (po->routes_carried()) {
        // Every row's routing is at hand: each chunk's clusters probed past the first block, a
        // thread over a share of the chunks.
        auto const n_threads = std::clamp<std::size_t>(vss::usable_cpus(), 1, 16);
        vss::run_lanes(n_threads, [&](std::size_t t) {
          for (std::size_t j = t; j < n_chunks; j += n_threads) {
            auto& bits = po->chunk_probes[j];
            for (auto g = std::max(_op._chunk_row_base[j], po->block_start[1]); g < chunk_end_row(j); ++g) {
              for (std::int64_t p = 0; p < po->probes; ++p) {
                auto const c = static_cast<std::size_t>(po->cluster(g, p));
                bits[c / 64] |= std::uint64_t{1} << (c % 64);
              }
            }
          }
        });
        // A vector<bool> packs its elements: set after the threads, not by them.
        po->chunk_routed.assign(n_chunks, true);
      }
      po->allocated = true;
    } else if (po->k != k_join || po->probes != s.n_probes || po->n_clusters != n_clusters) {
      throw std::logic_error("[sirius_physical_vector_join_stream] pair-once: blocks disagree on k, "
                             "probes or clusters");
    }
    po_fp32_chunk_bytes = 0;
    if (po->general && !po->routes_carried()) {
      for (std::size_t j = 0; j < n_chunks; ++j) {
        po_fp32_chunk_bytes = std::max(po_fp32_chunk_bytes, _op._corpus_exact->chunk_bytes(j));
      }
    }
    // The block's rows of each cluster, as block rows.
    std::vector<std::vector<std::pair<std::int64_t, std::int64_t>>> by_cluster(
      static_cast<std::size_t>(n_clusters));
    for (std::size_t j = 0; j < n_chunks; ++j) {
      auto const base = _op._chunk_row_base[j];
      if (base >= po_end || chunk_end_row(j) <= po_start) { continue; }
      for (auto const& run : _op._chunk_cluster_runs[j]) {
        auto const a = std::max(base + run.begin, po_start);
        auto const b = std::min(base + run.end, po_end);
        if (a < b) {
          by_cluster[static_cast<std::size_t>(run.cluster)].emplace_back(a - po_start, b - po_start);
        }
      }
    }
    po_range_at.assign(static_cast<std::size_t>(n_clusters) + 1, 0);
    po_ranges.clear();
    po_block_clusters.assign(static_cast<std::size_t>((n_clusters + 63) / 64), 0);
    for (std::size_t c = 0; c < by_cluster.size(); ++c) {
      for (auto const& r : by_cluster[c]) {
        po_ranges.push_back(r);
      }
      po_range_at[c + 1] = static_cast<std::int64_t>(po_ranges.size());
      if (!by_cluster[c].empty()) { po_block_clusters[c / 64] |= std::uint64_t{1} << (c % 64); }
    }
    // A later block reads the corpus from its own first row on: what lies before was met in
    // reverse while the earlier blocks were resident.
    s.po_runs.clear();
    if (po_block > 0) {
      s.po_runs.resize(n_chunks);
      for (std::size_t j = 0; j < n_chunks; ++j) {
        auto const base = _op._chunk_row_base[j];
        if (chunk_end_row(j) <= po_start) { continue; }
        for (auto const& run : _op._chunk_cluster_runs[j]) {
          auto const from = std::max(base + run.begin, po_start) - base;
          if (from < run.end) { s.po_runs[j].push_back({run.cluster, from, run.end}); }
        }
      }
    }
  }

  /// Adds the chunks whose rows past this block probe one of its clusters. The first block reads
  /// every chunk past it: it routes their rows for the blocks after it.
  void po_add_reverse_chunks()
  {
    auto const n_chunks = _op._chunk_cluster_runs.size();
    std::vector<char> forward(n_chunks, 0);
    for (auto const j : s.needed_chunks) {
      forward[j] = 1;
    }
    s.needed_chunks.clear();
    for (std::size_t j = 0; j < n_chunks; ++j) {
      bool reverse = false;
      if (chunk_end_row(j) > po_end) {
        if ((po_block == 0 && !po->routes_carried()) || !po->chunk_routed[j]) {
          reverse = true;
        } else {
          auto const& probed = po->chunk_probes[j];
          for (std::size_t wd = 0; wd < probed.size() && !reverse; ++wd) {
            reverse = (probed[wd] & po_block_clusters[wd]) != 0;
          }
        }
      }
      if (forward[j] != 0 || reverse) { s.needed_chunks.push_back(j); }
      if (forward[j] != 0 && reverse) {
        ++pos.chunks_both;
      } else if (forward[j] != 0) {
        ++pos.chunks_forward;
      } else if (reverse) {
        ++pos.chunks_reverse;
      } else {
        ++pos.chunks_skipped;
      }
    }
  }

  /// Routes the rows of chunk @p j from the second block on, the first time a block reaches it.
  /// Each row is routed in the piece its own block's routing (route_block) puts it in, padded to
  /// that piece's size: the routing GEMM's arithmetic depends on its shape, so a row routed in a
  /// piece of another size could, at a near tie, probe another cluster in each direction.
  void po_route_chunk(std::size_t j, std::int64_t chunk_base, float const* chunk_data, std::int64_t chunk_n)
  {
    if (po->chunk_routed[j]) { return; }
    auto const g_hi  = chunk_base + chunk_n;
    auto& bits       = po->chunk_probes[j];
    auto const probes = po->probes;
    bits.assign(static_cast<std::size_t>((po->n_clusters + 63) / 64), 0);
    std::vector<std::int32_t> part;
    for (auto g = std::max(chunk_base, po->block_start[1]); g < g_hi;) {
      auto const b  = po->block_of(g);
      auto const bs = po->block_start[b];
      auto const be = po->block_start[b + 1];
      auto const ps = bs + (g - bs) / kRoutedPieceRows * kRoutedPieceRows;
      auto const pe = std::min(ps + kRoutedPieceRows, be);
      auto const e  = std::min(pe, g_hi);
      rmm::device_uvector<float> piece(static_cast<std::size_t>((pe - ps) * dim), stream, mr);
      CUDF_CUDA_TRY(cudaMemsetAsync(piece.data(), 0, piece.size() * sizeof(float), stream.get()));
      CUDF_CUDA_TRY(cudaMemcpyAsync(piece.data() + (g - ps) * dim,
                                    chunk_data + (g - chunk_base) * dim,
                                    static_cast<std::size_t>((e - g) * dim) * sizeof(float),
                                    cudaMemcpyDeviceToDevice,
                                    stream.get()));
      auto const ids = vss::nearest_centroid_ids(
        res,
        raft::make_device_matrix_view<float const, std::int64_t>(piece.data(), pe - ps, dim),
        _op._centroids->view(),
        dim,
        probes,
        metric,
        stream,
        mr);
      part.resize(static_cast<std::size_t>((e - g) * probes));
      CUDF_CUDA_TRY(cudaMemcpyAsync(part.data(),
                                    ids.data() + (g - ps) * probes,
                                    part.size() * sizeof(std::int32_t),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      stream.sync();
      for (std::int64_t r = 0; r < e - g; ++r) {
        for (std::int64_t p = 0; p < probes; ++p) {
          auto const c = part[static_cast<std::size_t>(r * probes + p)];
          if (c < 0 || c >= po->n_clusters) {
            throw std::runtime_error("[sirius_physical_vector_join_stream] row " +
                                     std::to_string(g + r) + " was routed to cluster id " +
                                     std::to_string(c));
          }
          po->set_cluster(g + r, p, c);
          bits[static_cast<std::size_t>(c) / 64] |= std::uint64_t{1} << (c % 64);
        }
      }
      pos.rows_routed += e - g;
      g = e;
    }
    po->chunk_routed[j] = true;
  }

  /// A block after the first was routed for the reverse direction already: its own routing must
  /// agree with that, or the two directions would not make today's comparisons. Counts the rows
  /// where it does not and takes the stored routing, so each pair is still made exactly once.
  void po_use_stored_routing(rmm::device_uvector<std::int32_t>& clusters)
  {
    auto const probes = s.n_probes;
    std::vector<std::int32_t> fresh(clusters.size());
    CUDF_CUDA_TRY(cudaMemcpyAsync(fresh.data(),
                                  clusters.data(),
                                  fresh.size() * sizeof(std::int32_t),
                                  cudaMemcpyDeviceToHost,
                                  stream.get()));
    stream.sync();
    for (std::size_t j = 0; j < po->chunk_routed.size(); ++j) {
      if (_op._chunk_row_base[j] < po_end && chunk_end_row(j) > po_start &&
          chunk_end_row(j) > _op._chunk_row_base[j] && !po->chunk_routed[j]) {
        throw std::logic_error("[sirius_physical_vector_join_stream] pair-once: chunk " +
                               std::to_string(j) + " of block " + std::to_string(po_block) +
                               " was never routed");
      }
    }
    for (std::int64_t r = 0; r < n_left; ++r) {
      bool differs = false;
      for (std::int64_t p = 0; p < probes; ++p) {
        auto& c       = fresh[static_cast<std::size_t>(r * probes + p)];
        auto const kept = po->cluster(po_start + r, p);
        differs |= c != kept;
        c = kept;
      }
      pos.route_mismatches += differs ? 1 : 0;
    }
    pos.route_checked += n_left;
    if (pos.route_mismatches > 0) {
      SIRIUS_LOG_WARN(
        "[sirius_physical_vector_join_stream] pair-once: block {} routes {} of its rows unlike the "
        "routing its reverse direction used; the stored routing stands, so each pair is still met "
        "once, but the answer can differ from the join without SIRIUS_VSS_PAIR_ONCE",
        po_block,
        pos.route_mismatches);
      CUDF_CUDA_TRY(cudaMemcpyAsync(clusters.data(),
                                    fresh.data(),
                                    fresh.size() * sizeof(std::int32_t),
                                    cudaMemcpyHostToDevice,
                                    stream.get()));
      stream.sync();
    }
  }

  /// The block's rows' accumulated answers and bounds as the accumulator and bound to start from.
  void po_load_block_state()
  {
    auto const n = static_cast<std::size_t>(n_left * k_join);
    auto const at = static_cast<std::size_t>(po_start * k_join);
    std::vector<std::int64_t> ids(n);
    std::vector<float> general_distances;
    if (po->general) {
      // The rows' slots join the block's own log of contenders, which its settle reads, and their
      // k nearest by upper end seed the accumulator, as the reverse direction ranked them.
      general_distances.resize(n);
      std::vector<std::pair<float, std::int64_t>> scratch;
      for (std::int64_t r = 0; r < n_left; ++r) {
        auto const g = po_start + r;
        po_slot_top_k(g, ids.data() + r * k_join, general_distances.data() + r * k_join, scratch);
        auto const* slot_id = po->slot_ids.data() + g * po->slots;
        auto const* slot_d  = po->slot_distances.data() + g * po->slots;
        for (std::int64_t c = 0; c < po->slots && slot_id[c] != pair_once_state::slot_empty; ++c) {
          w.half_rows.push_back(static_cast<std::int32_t>(r));
          w.half_ids.push_back(static_cast<std::int64_t>(slot_id[c] & ~pair_once_state::slot_exact));
          w.half_distances.push_back(slot_d[c]);
          w.half_exact.push_back((slot_id[c] & pair_once_state::slot_exact) != 0 ? 1 : 2);
          ++pos.slots_loaded;
        }
      }
    } else {
      for (std::size_t i = 0; i < n; ++i) {
        ids[i] = po->ids[at + i];
      }
    }
    // From pageable vectors, so each copy has completed when the call returns.
    CUDF_CUDA_TRY(cudaMemcpyAsync(st.acc_neighbors->mutable_view().data<std::int64_t>(),
                                  ids.data(),
                                  n * sizeof(std::int64_t),
                                  cudaMemcpyHostToDevice,
                                  stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(st.acc_distances->mutable_view().data<float>(),
                                  po->general ? general_distances.data() : po->distances.data() + at,
                                  n * sizeof(float),
                                  cudaMemcpyHostToDevice,
                                  stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(s.bound->data(),
                                  po->bound.data() + po_start,
                                  static_cast<std::size_t>(n_left) * sizeof(float),
                                  cudaMemcpyHostToDevice,
                                  stream.get()));
    stream.sync();
    for (std::int64_t r = 0; r < n_left; ++r) {
      pos.rows_unbounded += std::isinf(po->bound[static_cast<std::size_t>(po_start + r)]) ? 1 : 0;
    }
  }

  /// The upper end half_interval_upper() gives squared distance @p d between rows whose rounding
  /// errors sum to @p error.
  [[nodiscard]] float po_upper(float d, float error) const
  {
    return vss::half_tier::upper_squared(
      d, error, static_cast<double>(vss::half_interval_widening(dim)));
  }

  /// The rounding errors of row @p g and corpus row @p id together, as half_interval_upper() adds
  /// them.
  [[nodiscard]] float po_pair_error(std::int64_t g, std::uint32_t id) const
  {
    return _op._half_row_error[static_cast<std::size_t>(id)] +
           _op._half_row_error[static_cast<std::size_t>(g)];
  }

  /// Row @p g's slots' k nearest by upper end, then corpus row, into @p ids and @p distances (k
  /// each; -1 at +inf past its slots).
  void po_slot_top_k(std::int64_t g,
                     std::int64_t* ids,
                     float* distances,
                     std::vector<std::pair<float, std::int64_t>>& scratch) const
  {
    scratch.clear();
    auto const* slot_id = po->slot_ids.data() + g * po->slots;
    auto const* slot_d  = po->slot_distances.data() + g * po->slots;
    for (std::int64_t c = 0; c < po->slots && slot_id[c] != pair_once_state::slot_empty; ++c) {
      auto const id = slot_id[c] & ~pair_once_state::slot_exact;
      bool const exact = (slot_id[c] & pair_once_state::slot_exact) != 0;
      scratch.emplace_back(exact ? slot_d[c] : po_upper(slot_d[c], po_pair_error(g, id)),
                           static_cast<std::int64_t>(id));
    }
    auto const take = std::min(scratch.size(), static_cast<std::size_t>(k_join));
    std::partial_sort(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(take), scratch.end());
    for (std::int64_t c = 0; c < k_join; ++c) {
      auto const in = static_cast<std::size_t>(c) < take;
      ids[c]        = in ? scratch[static_cast<std::size_t>(c)].second : std::int64_t{-1};
      distances[c]  = in ? scratch[static_cast<std::size_t>(c)].first
                         : std::numeric_limits<float>::infinity();
    }
  }

  /// The FP32 rows of corpus rows @p ids (distinct) into @p out, dim floats each, in that order,
  /// from wherever the corpus keeps them: the stored table, the side batches, or the corpus
  /// batches' FP32 column. Returns the seconds the reads took.
  double read_fp32_rows(std::vector<std::int64_t> const& ids, float* out)
  {
    auto const row_floats = static_cast<std::size_t>(dim);
    bool const beside     = _op._half_position_column.has_value();
    auto const place      = [&](std::int64_t id) {
      return beside ? _op._half_row_source[static_cast<std::size_t>(id)] : id;
    };
    std::vector<std::size_t> order(ids.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      return place(ids[a]) < place(ids[b]);
    });
    std::vector<std::int64_t> table_rowids;
    std::vector<std::size_t> table_at;
    std::vector<vector_chunk_source::chunk_row> refs;
    std::vector<std::size_t> refs_at;
    auto const& chunk_base = _op._chunk_row_base;
    for (auto const i : order) {
      auto const id = ids[i];
      auto const at = place(id);
      if (beside && _op._half_table != nullptr && vss::table_rows::is_table_locator(at)) {
        table_rowids.push_back(vss::table_rows::rowid_of(at));
        table_at.push_back(i);
      } else if (beside) {
        auto const number = static_cast<std::size_t>(at >> 32);
        if (!_op._exact_rows || number >= _op._half_side_chunk.size() ||
            _op._half_side_chunk[number] < 0) {
          throw std::runtime_error("[sirius_physical_vector_join_stream] corpus row " +
                                   std::to_string(id) +
                                   " points at a batch of FP32 rows that was never stored");
        }
        refs.push_back({static_cast<std::size_t>(_op._half_side_chunk[number]), at & std::int64_t{0xffffffff}});
        refs_at.push_back(i);
      } else {
        auto const chunk = static_cast<std::size_t>(
          std::upper_bound(chunk_base.begin(), chunk_base.end(), id) - chunk_base.begin() - 1);
        refs.push_back({chunk, id - chunk_base[chunk]});
        refs_at.push_back(i);
      }
    }
    double seconds = 0;
    // Rows asked for in the order they are read in (table rows first, then the batches') land in
    // place.
    if (std::is_sorted(order.begin(), order.end())) {
      if (!table_rowids.empty()) { seconds += _op._half_table->read(table_rowids, out); }
      if (!refs.empty()) {
        auto* const to = out + table_rowids.size() * row_floats;
        seconds += beside ? _op._exact_rows->read_rows(0, refs, to, stream, mr)
                          : _op._corpus->read_rows(*_op._half_exact_column, refs, to, stream, mr);
      }
      return seconds;
    }
    std::vector<float> rows;
    if (!table_rowids.empty()) {
      rows.resize(table_rowids.size() * row_floats);
      seconds += _op._half_table->read(table_rowids, rows.data());
      for (std::size_t r = 0; r < table_at.size(); ++r) {
        std::copy_n(rows.data() + r * row_floats, row_floats, out + table_at[r] * row_floats);
      }
    }
    if (!refs.empty()) {
      rows.resize(refs.size() * row_floats);
      seconds += beside ? _op._exact_rows->read_rows(0, refs, rows.data(), stream, mr)
                        : _op._corpus->read_rows(*_op._half_exact_column, refs, rows.data(), stream, mr);
      for (std::size_t r = 0; r < refs_at.size(); ++r) {
        std::copy_n(rows.data() + r * row_floats, row_floats, out + refs_at[r] * row_floats);
      }
    }
    return seconds;
  }

  /// FP32 distances of the pairs of corpus rows @p pairs, each row read once (read_fp32_rows())
  /// and scored by the kernel every re-score uses.
  [[nodiscard]] std::vector<float> po_exact_pairs(
    std::vector<std::pair<std::int64_t, std::int64_t>> const& pairs)
  {
    std::vector<std::int64_t> distinct;
    distinct.reserve(pairs.size() * 2);
    for (auto const& [a, b] : pairs) {
      distinct.push_back(a);
      distinct.push_back(b);
    }
    std::sort(distinct.begin(), distinct.end());
    distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
    std::vector<float> rows(distinct.size() * static_cast<std::size_t>(dim));
    pos.slot_read_s += read_fp32_rows(distinct, rows.data());
    pos.slot_rows_read += static_cast<std::int64_t>(distinct.size());
    auto const slot_of = [&](std::int64_t id) {
      return std::lower_bound(distinct.begin(), distinct.end(), id) - distinct.begin();
    };
    std::vector<std::int32_t> first(pairs.size());
    std::vector<std::int64_t> second(pairs.size());
    for (std::size_t i = 0; i < pairs.size(); ++i) {
      first[i]  = static_cast<std::int32_t>(slot_of(pairs[i].first));
      second[i] = static_cast<std::int64_t>(slot_of(pairs[i].second));
    }
    rmm::device_uvector<float> device_rows(rows.size(), stream, mr);
    rmm::device_uvector<std::int32_t> device_first(first.size(), stream, mr);
    rmm::device_uvector<std::int64_t> device_second(second.size(), stream, mr);
    rmm::device_uvector<float> device_out(pairs.size(), stream, mr);
    rmm::device_uvector<float const*> device_base(1, stream, mr);
    float const* const base = device_rows.data();
    // From pageable vectors, so each copy has completed when its call returns.
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      device_rows.data(), rows.data(), rows.size() * sizeof(float), cudaMemcpyHostToDevice, stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(device_first.data(),
                                  first.data(),
                                  first.size() * sizeof(std::int32_t),
                                  cudaMemcpyHostToDevice,
                                  stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(device_second.data(),
                                  second.data(),
                                  second.size() * sizeof(std::int64_t),
                                  cudaMemcpyHostToDevice,
                                  stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      device_base.data(), &base, sizeof(base), cudaMemcpyHostToDevice, stream.get()));
    vss::exact_rows source;
    source.copy_blocks    = device_base.data();
    source.rows_per_block = std::numeric_limits<std::int64_t>::max();
    vss::exact_distances(device_rows.data(),
                         device_first.data(),
                         0,
                         device_second.data(),
                         device_out.data(),
                         static_cast<std::int64_t>(pairs.size()),
                         source,
                         dim,
                         stream,
                         mr);
    std::vector<float> out(pairs.size());
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      out.data(), device_out.data(), out.size() * sizeof(float), cudaMemcpyDeviceToHost, stream.get()));
    stream.sync();
    return out;
  }

  /// Bounds the rows [@p g0, @p g1) of chunk @p j that nothing has bounded yet, each from the first
  /// of its probed clusters with a run of at least max(k, 64) rows in this chunk: the largest of
  /// its k nearest rows' exact distances there, as first-met bounds a block's rows. Those pairs
  /// only set the bound; the filter meets them where the schedule puts them. With @p half_rows,
  /// @p chunk_data are the chunk's half-rounded rows widened, and each distance becomes the upper
  /// end of its interval for both rows' rounding errors before it bounds.
  void po_first_bounds(std::size_t j,
                       std::int64_t chunk_base,
                       float const* chunk_data,
                       std::int64_t g0,
                       std::int64_t g1,
                       float* bound,
                       bool half_rows,
                       std::vector<char> const* need = nullptr)
  {
    auto const& runs  = _op._chunk_cluster_runs[j];
    auto const enough = std::max<std::int64_t>(k_join, 64);
    std::vector<std::int64_t> run_of(static_cast<std::size_t>(po->n_clusters), -1);
    for (std::size_t run = 0; run < runs.size(); ++run) {
      auto const c = static_cast<std::size_t>(runs[run].cluster);
      auto const n = runs[run].end - runs[run].begin;
      if (n >= enough &&
          (run_of[c] < 0 ||
           n > runs[static_cast<std::size_t>(run_of[c])].end - runs[static_cast<std::size_t>(run_of[c])].begin)) {
        run_of[c] = static_cast<std::int64_t>(run);
      }
    }
    std::vector<std::vector<std::int64_t>> by_run(runs.size());
    for (auto g = g0; g < g1; ++g) {
      bool const unbounded = need != nullptr ? (*need)[static_cast<std::size_t>(g - g0)] != 0
                                             : std::isinf(po->bound[static_cast<std::size_t>(g)]);
      if (!unbounded) { continue; }
      for (std::int64_t p = 0; p < po->probes; ++p) {
        auto const run = run_of[static_cast<std::size_t>(po->cluster(g, p))];
        if (run >= 0) {
          by_run[static_cast<std::size_t>(run)].push_back(g - g0);
          break;
        }
      }
    }
    std::vector<std::int64_t> local;
    for (std::size_t run = 0; run < runs.size(); ++run) {
      auto const& rows = by_run[run];
      if (rows.empty()) { continue; }
      auto const slice_rows = runs[run].end - runs[run].begin;
      float const* base     = chunk_data + runs[run].begin * dim;
      rmm::device_uvector<float const*> device_base(1, stream, mr);
      // From a pageable value, so the copy has completed when the call returns.
      CUDF_CUDA_TRY(cudaMemcpyAsync(
        device_base.data(), &base, sizeof(float const*), cudaMemcpyHostToDevice, stream.get()));
      vss::exact_rows source;
      source.copy_blocks    = device_base.data();
      source.rows_per_block = std::numeric_limits<std::int64_t>::max();
      auto const slice_view = raft::make_device_matrix_view<const float, std::int64_t, raft::row_major>(
        base, slice_rows, dim);
      for (std::size_t at = 0; at < rows.size(); at += static_cast<std::size_t>(kFirstMetPieceRows)) {
        auto const m = static_cast<std::int64_t>(
          std::min(rows.size() - at, static_cast<std::size_t>(kFirstMetPieceRows)));
        local.resize(static_cast<std::size_t>(m));
        for (std::int64_t i = 0; i < m; ++i) {
          local[static_cast<std::size_t>(i)] = rows[at + static_cast<std::size_t>(i)] + (g0 - chunk_base);
        }
        rmm::device_uvector<std::int64_t> chunk_rows(static_cast<std::size_t>(m), stream, mr);
        rmm::device_uvector<std::int64_t> bound_rows(static_cast<std::size_t>(m), stream, mr);
        CUDF_CUDA_TRY(cudaMemcpyAsync(chunk_rows.data(),
                                      local.data(),
                                      local.size() * sizeof(std::int64_t),
                                      cudaMemcpyHostToDevice,
                                      stream.get()));
        CUDF_CUDA_TRY(cudaMemcpyAsync(bound_rows.data(),
                                      rows.data() + at,
                                      local.size() * sizeof(std::int64_t),
                                      cudaMemcpyHostToDevice,
                                      stream.get()));
        rmm::device_uvector<float> queries(static_cast<std::size_t>(m * dim), stream, mr);
        vss::gather_rows(chunk_data, dim, chunk_rows.data(), m, queries.data(), stream);
        auto const queries_view =
          raft::make_device_matrix_view<const float, std::int64_t, raft::row_major>(
            queries.data(), m, dim);
        auto const knn = vss::gemm_topk(res, slice_view, queries_view, k_join, s.search_metric, mr);
        vss::exact_distances(queries.data(),
                             nullptr,
                             knn.k,
                             knn.neighbors->view().data<std::int64_t>(),
                             knn.distances->mutable_view().data<float>(),
                             m * knn.k,
                             source,
                             dim,
                             stream,
                             mr,
                             nullptr,
                             0.f,
                             ip);
        if (half_rows) {
          vss::half_interval_upper(knn.distances->mutable_view().data<float>(),
                                   nullptr,
                                   0,
                                   nullptr,
                                   2.f * _op._half_chunk_error[j],
                                   vss::half_interval_widening(dim),
                                   m * knn.k,
                                   stream);
        }
        if (knn.k == k_join) {
          vss::lower_bound_to_row_max(
            knn.distances->view().data<float>(), bound_rows.data(), m, knn.k, bound, stream);
        }
        pos.rows_first_bounded += m;
        // The pieces above go with this scope; the kernels read them.
        stream.sync();
      }
    }
  }

  /// The FP32 rows of this block at block rows @p local (@p n of them) into @p out on the device,
  /// as the forward re-score reads them: widened from the device's half copy when every row of the
  /// block equals it, else from the host (or the device when the block stayed there). Over a corpus
  /// stored in half precision beside its FP32 rows the half copies are read in every case: the
  /// re-scored pair is an interval for both rows' rounding errors whichever rows it reads.
  void po_gather_block_rows(std::int64_t const* local, std::size_t n, float* out)
  {
    if ((s.probe_exact_in_half || po->general) && s.probe_f16) {
      rmm::device_uvector<std::int64_t> ids(n, stream, mr);
      rmm::device_uvector<std::uint16_t> halves(n * static_cast<std::size_t>(dim), stream, mr);
      CUDF_CUDA_TRY(cudaMemcpyAsync(
        ids.data(), local, n * sizeof(std::int64_t), cudaMemcpyHostToDevice, stream.get()));
      vss::gather_bytes(s.probe_f16->data(),
                        dim * static_cast<std::int64_t>(sizeof(std::uint16_t)),
                        ids.data(),
                        static_cast<std::int64_t>(n),
                        halves.data(),
                        stream);
      vss::widen_float16(
        halves.data(), static_cast<std::int64_t>(n) * dim, out, stream);
      stream.sync();
    } else if (st.probe_rows_on_host) {
      if (po_pinned.data == nullptr) {
        void* pinned = nullptr;
        CUDF_CUDA_TRY(cudaMallocHost(&pinned, po_gather_rows() * dim * sizeof(float)));
        po_pinned.data = static_cast<float*>(pinned);
      }
      st.host_rows->gather(local, n, po_pinned.data);
      CUDF_CUDA_TRY(cudaMemcpyAsync(out,
                                    po_pinned.data,
                                    n * static_cast<std::size_t>(dim) * sizeof(float),
                                    cudaMemcpyHostToDevice,
                                    stream.get()));
      stream.sync();
    } else {
      rmm::device_uvector<std::int64_t> ids(n, stream, mr);
      CUDF_CUDA_TRY(cudaMemcpyAsync(
        ids.data(), local, n * sizeof(std::int64_t), cudaMemcpyHostToDevice, stream.get()));
      vss::gather_rows(st.queries.data_handle(), dim, ids.data(), static_cast<std::int64_t>(n), out, stream);
      stream.sync();
    }
  }

  [[nodiscard]] std::size_t po_gather_rows() const
  {
    return std::max<std::size_t>(1, (std::size_t{256} << 20) / (static_cast<std::size_t>(dim) * sizeof(float)));
  }

  /// The reverse rows' running answers on the device while one chunk is joined in reverse.
  struct po_rows {
    std::int64_t g0{0};
    std::int64_t n{0};
    float const* rows32{nullptr};
    rmm::device_uvector<float> acc_distances;
    rmm::device_uvector<std::int64_t> acc_neighbors;
    rmm::device_uvector<float> bound, limit, sq, error;
  };

  /// Re-scores the reverse candidates in FP32, the chunk's row against the block's, and merges them
  /// into the reverse rows' answers, lowering their bounds and filter limits.
  void po_flush(po_rows& rv, std::int64_t pending)
  {
    if (pending == 0) { return; }
    account_scope const in_stage{acct, vector_join_account::rev_merge, true};
    auto& cand    = *po_cand;
    auto const t0 = debug_mark();
    std::vector<std::int64_t> ids(static_cast<std::size_t>(pending));
    CUDF_CUDA_TRY(cudaMemcpyAsync(ids.data(),
                                  cand.ids.data(),
                                  ids.size() * sizeof(std::int64_t),
                                  cudaMemcpyDeviceToHost,
                                  stream.get()));
    stream.sync();
    if (po_slot.empty()) { po_slot.assign(static_cast<std::size_t>(n_left), -1); }
    auto const max_rows = po_gather_rows();
    std::vector<std::int64_t> distinct;
    std::vector<std::int64_t> slots(ids.size());
    if (no_rescore()) {
      vss::clamp_nonnegative(cand.distances.data(), pending, stream);
      ids.clear();
    }
    for (std::size_t from = 0; from < ids.size();) {
      distinct.clear();
      auto to = from;
      for (; to < ids.size(); ++to) {
        auto& slot = po_slot[static_cast<std::size_t>(ids[to] - po_start)];
        if (slot < 0) {
          if (distinct.size() == max_rows) { break; }
          slot = static_cast<std::int32_t>(distinct.size());
          distinct.push_back(ids[to] - po_start);
        }
        slots[to] = slot;
      }
      for (auto const r : distinct) {
        po_slot[static_cast<std::size_t>(r)] = -1;
      }
      rmm::device_uvector<float> gathered(distinct.size() * static_cast<std::size_t>(dim), stream, mr);
      po_gather_block_rows(distinct.data(), distinct.size(), gathered.data());
      float const* base = gathered.data();
      rmm::device_uvector<float const*> device_base(1, stream, mr);
      rmm::device_uvector<std::int64_t> device_slots(to - from, stream, mr);
      // From pageable memory, so the copies have completed when the calls return.
      CUDF_CUDA_TRY(cudaMemcpyAsync(
        device_base.data(), &base, sizeof(float const*), cudaMemcpyHostToDevice, stream.get()));
      CUDF_CUDA_TRY(cudaMemcpyAsync(device_slots.data(),
                                    slots.data() + from,
                                    (to - from) * sizeof(std::int64_t),
                                    cudaMemcpyHostToDevice,
                                    stream.get()));
      vss::exact_rows source;
      source.copy_blocks    = device_base.data();
      source.rows_per_block = std::numeric_limits<std::int64_t>::max();
      vss::exact_distances(rv.rows32,
                           cand.rows.data() + from,
                           0,
                           device_slots.data(),
                           cand.distances.data() + from,
                           static_cast<std::int64_t>(to - from),
                           source,
                           dim,
                           stream,
                           mr,
                           nullptr,
                           0.f,
                           ip);
      stream.sync();
      from = to;
    }
    auto const t1 = debug_mark();
    std::optional<rmm::device_uvector<float>> to_half;
    if (po->general) {
      // As the forward merge over half-rounded rows: the accumulator ranks each pair by the upper
      // end of its interval, the block row's error and the reverse row's together.
      to_half.emplace(static_cast<std::size_t>(pending), stream, mr);
      CUDF_CUDA_TRY(cudaMemcpyAsync(to_half->data(),
                                    cand.distances.data(),
                                    static_cast<std::size_t>(pending) * sizeof(float),
                                    cudaMemcpyDeviceToDevice,
                                    stream.get()));
      vss::half_interval_upper(cand.distances.data(),
                               cand.ids.data(),
                               po_start,
                               s.probe_half_error->data(),
                               0.f,
                               vss::half_interval_widening(dim),
                               pending,
                               stream,
                               cand.rows.data(),
                               rv.error.data());
    }
    vss::merge_bound_candidates(rv.acc_distances.data(),
                                rv.acc_neighbors.data(),
                                rv.n,
                                k_join,
                                cand,
                                pending,
                                rv.bound.data(),
                                stream,
                                mr);
    if (cnt.sink != nullptr) {
      cnt.rev_passed += pending;
      vss::count_within_bound(
        cand.rows.data(), cand.distances.data(), pending, rv.bound.data(), cnt.dev.data + 16, stream);
    }
    po_limits(rv);
    if (to_half) { po_keep_open(rv, *to_half, pending); }
    CUDF_CUDA_TRY(cudaMemsetAsync(cand.count.data(), 0, sizeof(unsigned long long), stream.get()));
    pos.rev_candidates += pending;
    ++pos.rev_flushes;
    if (dbg) {
      pos.rescore_s += std::chrono::duration<double>(t1 - t0).count();
      pos.merge_s += std::chrono::duration<double>(debug_mark() - t1).count();
    }
  }

  /// After a reverse merge over half-rounded rows: the merged pairs the shared test
  /// (vss::half_verdicts()) leaves open against their reverse row's bound go to the host
  /// (po_kept), with their distances as re-scored (@p to_half), as keep_half_contenders() logs the
  /// forward ones.
  void po_keep_open(po_rows& rv, rmm::device_uvector<float> const& to_half, std::int64_t pending)
  {
    auto& cand = *po_cand;
    CUDF_CUDA_TRY(cudaMemcpyAsync(cand.distances.data(),
                                  to_half.data(),
                                  static_cast<std::size_t>(pending) * sizeof(float),
                                  cudaMemcpyDeviceToDevice,
                                  stream.get()));
    rmm::device_uvector<std::uint8_t> verdict(static_cast<std::size_t>(pending), stream, mr);
    vss::half_verdicts(cand.distances.data(),
                       cand.ids.data(),
                       po_start,
                       s.probe_half_error->data(),
                       cand.rows.data(),
                       rv.error.data(),
                       static_cast<double>(vss::half_interval_widening(dim)),
                       vss::half_join_bound::per_row(rv.bound.data(), nullptr),
                       false,
                       verdict.data(),
                       pending,
                       stream);
    auto open = vss::take_verdict(cand,
                                  0,
                                  pending,
                                  verdict.data(),
                                  static_cast<std::uint8_t>(vss::half_tier::verdict::open),
                                  false,
                                  stream,
                                  mr);
    auto const kept = open.rows.size();
    if (kept == 0) { return; }
    auto const held = po_kept_rows.size();
    po_kept_rows.resize(held + kept);
    po_kept_ids.resize(held + kept);
    po_kept_distances.resize(held + kept);
    CUDF_CUDA_TRY(cudaMemcpyAsync(po_kept_rows.data() + held,
                                  open.rows.data(),
                                  kept * sizeof(std::int32_t),
                                  cudaMemcpyDeviceToHost,
                                  stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(po_kept_ids.data() + held,
                                  open.ids.data(),
                                  kept * sizeof(std::int64_t),
                                  cudaMemcpyDeviceToHost,
                                  stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(po_kept_distances.data() + held,
                                  open.distances.data(),
                                  kept * sizeof(float),
                                  cudaMemcpyDeviceToHost,
                                  stream.get()));
    stream.sync();
    pos.rev_kept += static_cast<std::int64_t>(kept);
  }

  /// The reverse rows' new slots and bounds (pair_once_state::slot_ids), from their slots, the
  /// pairs po_keep_open() kept and their bounds @p bound after the chunk: each row keeps the pairs
  /// whose interval's lower end is within its bound. A row left with more than its slots hold has
  /// the FP32 distance of each of its pairs computed and keeps its k nearest by (FP32 distance,
  /// corpus row), its bound lowered to the k-th: every pair dropped has k pairs before it in that
  /// order, so none is among the row's k nearest except as one of several tied at the k-th distance
  /// (as settle_crowded_rows() does for a block's own log). Nothing is written to the table-wide
  /// state here.
  void po_merge_slots(po_rows const& rv,
                      std::vector<float>& bound,
                      std::vector<std::uint32_t>& slot_ids,
                      std::vector<float>& slot_d)
  {
    auto const t0    = std::chrono::steady_clock::now();
    auto const n     = static_cast<std::size_t>(rv.n);
    auto const slots = static_cast<std::size_t>(po->slots);
    auto const k     = static_cast<std::size_t>(k_join);
    auto const g0    = static_cast<std::size_t>(rv.g0);
    slot_ids.assign(po->slot_ids.begin() + static_cast<std::ptrdiff_t>(g0 * slots),
                    po->slot_ids.begin() + static_cast<std::ptrdiff_t>((g0 + n) * slots));
    slot_d.assign(po->slot_distances.begin() + static_cast<std::ptrdiff_t>(g0 * slots),
                  po->slot_distances.begin() + static_cast<std::ptrdiff_t>((g0 + n) * slots));
    // The kept pairs by row.
    std::vector<std::size_t> begin(n + 1, 0);
    for (auto const r : po_kept_rows) {
      ++begin[static_cast<std::size_t>(r) + 1];
    }
    for (std::size_t r = 0; r < n; ++r) {
      begin[r + 1] += begin[r];
    }
    std::vector<std::uint32_t> order(po_kept_rows.size());
    {
      auto at = begin;
      for (std::size_t i = 0; i < po_kept_rows.size(); ++i) {
        order[at[static_cast<std::size_t>(po_kept_rows[i])]++] = static_cast<std::uint32_t>(i);
      }
    }
    struct entry {
      std::uint32_t id;
      float d;
    };
    std::vector<std::size_t> crowded;
    std::vector<std::vector<entry>> crowded_entries;
    std::vector<entry> e;
    for (std::size_t r = 0; r < n; ++r) {
      if (begin[r] == begin[r + 1]) {
        // No new pairs: the slots only shrink under a lower bound.
        if (slot_ids[r * slots] == pair_once_state::slot_empty) { continue; }
      }
      auto const g = static_cast<std::int64_t>(g0 + r);
      e.clear();
      for (std::size_t c = 0; c < slots && slot_ids[r * slots + c] != pair_once_state::slot_empty; ++c) {
        e.push_back({slot_ids[r * slots + c], slot_d[r * slots + c]});
      }
      for (auto x = begin[r]; x < begin[r + 1]; ++x) {
        auto const i = order[x];
        e.push_back({static_cast<std::uint32_t>(po_kept_ids[i]), po_kept_distances[i]});
      }
      // A pair is met once; a retried chunk's pairs are not in the slots yet. Kept as a check that
      // costs a sort of a few entries.
      std::sort(e.begin(), e.end(), [](entry const& a, entry const& b) {
        auto const ia = a.id & ~pair_once_state::slot_exact, ib = b.id & ~pair_once_state::slot_exact;
        return ia != ib ? ia < ib : (a.id & pair_once_state::slot_exact) > (b.id & pair_once_state::slot_exact);
      });
      e.erase(std::unique(e.begin(),
                          e.end(),
                          [](entry const& a, entry const& b) {
                            return (a.id & ~pair_once_state::slot_exact) ==
                                   (b.id & ~pair_once_state::slot_exact);
                          }),
              e.end());
      // Compared as distances: a root squared need not round back to what it was taken of.
      auto const within = std::sqrt(static_cast<double>(bound[r]));
      std::size_t m     = 0;
      for (auto const& x : e) {
        bool const exact = (x.id & pair_once_state::slot_exact) != 0;
        auto const lower =
          interval_of(x.d, exact ? 0.f : po_pair_error(g, x.id & ~pair_once_state::slot_exact)).lower;
        if (lower <= within) { e[m++] = x; }
      }
      e.resize(m);
      if (m > slots) {
        crowded.push_back(r);
        crowded_entries.push_back(e);
        continue;
      }
      for (std::size_t c = 0; c < slots; ++c) {
        slot_ids[r * slots + c] = c < m ? e[c].id : pair_once_state::slot_empty;
        slot_d[r * slots + c]   = c < m ? e[c].d : std::numeric_limits<float>::infinity();
      }
    }
    if (!crowded.empty()) {
      std::vector<std::pair<std::int64_t, std::int64_t>> pairs;
      for (std::size_t c = 0; c < crowded.size(); ++c) {
        for (auto const& x : crowded_entries[c]) {
          if ((x.id & pair_once_state::slot_exact) == 0) {
            pairs.emplace_back(static_cast<std::int64_t>(g0 + crowded[c]), static_cast<std::int64_t>(x.id));
          }
        }
      }
      auto const exact = po_exact_pairs(pairs);
      pos.slot_pairs_read += static_cast<std::int64_t>(pairs.size());
      std::size_t at = 0;
      for (std::size_t c = 0; c < crowded.size(); ++c) {
        auto& entries = crowded_entries[c];
        for (auto& x : entries) {
          if ((x.id & pair_once_state::slot_exact) == 0) {
            x.d = exact[at++];
            x.id |= pair_once_state::slot_exact;
          }
        }
        std::sort(entries.begin(), entries.end(), [](entry const& a, entry const& b) {
          return a.d != b.d ? a.d < b.d : a.id < b.id;
        });
        auto const r    = crowded[c];
        auto const keep = std::min(entries.size(), k);
        for (std::size_t s2 = 0; s2 < slots; ++s2) {
          slot_ids[r * slots + s2] = s2 < keep ? entries[s2].id : pair_once_state::slot_empty;
          slot_d[r * slots + s2]   = s2 < keep ? entries[s2].d : std::numeric_limits<float>::infinity();
        }
        if (keep == k) { bound[r] = std::min(bound[r], entries[k - 1].d); }
      }
      pos.slot_rows_crowded += static_cast<std::int64_t>(crowded.size());
    }
    pos.slot_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }

  /// The reverse rows' filter limits from their bounds: the chunk's rows are the probe side, the
  /// block's the corpus side, with each side's half-precision rounding error.
  void po_limits(po_rows& rv)
  {
    vss::float16_bound_limit(rv.bound.data(),
                             rv.sq.data(),
                             rv.error.data(),
                             s.probe_half_error_max,
                             s.probe_norm_max,
                             dim,
                             rv.n,
                             rv.limit.data(),
                             stream,
                             false,
                             ip);
  }

  /// Joins the rows of chunk @p j past this block, as probes, against the block's rows of the
  /// clusters they probe, and keeps what they find with them (pair_once_state). The chunk is
  /// staged: its FP32 rows @p chunk_data and its half rows @p chunk_half.
  void po_reverse(std::size_t j,
                  std::int64_t chunk_base,
                  float const* chunk_data,
                  std::int64_t chunk_n,
                  std::uint16_t const* chunk_half)
  {
    auto const g0 = std::max(chunk_base, po_end);
    auto const g1 = chunk_base + chunk_n;
    if (g0 >= g1 || po->reverse_done.count({po_block, j}) != 0) { return; }
    auto const t_start = debug_mark();
    {
      account_scope const in_stage{acct, vector_join_account::rev_route, true};
      po_route_chunk(j, chunk_base, chunk_data, chunk_n);
    }
    cnt.chunk = j;
    cnt_po_chunk(j, g0, g1);
    if (dbg) { pos.route_s += std::chrono::duration<double>(debug_mark() - t_start).count(); }
    auto const r0 = g0 - chunk_base;
    account_scope const in_stage{acct, vector_join_account::rev_filter, true};
    po_reverse_rows(
      g0,
      g1,
      chunk_data + r0 * dim,
      chunk_half + r0 * dim,
      [&](float* bound) {
        account_scope const in_first{acct, vector_join_account::rev_first, true};
        po_first_bounds(j, chunk_base, chunk_data, g0, g1, bound, po->general);
      },
      [&] { po->reverse_done.insert({po_block, j}); });
    po_test_out_of_memory();
  }

  /// SIRIUS_VSS_PAIR_ONCE_TEST_OOM_AFTER=<block> (tests only): that block runs out of memory once
  /// after its search has ended, as the answer's shaping can, so the same block runs again.
  /// SIRIUS_VSS_TEST_BLOCK_OOM_ROWS=<rows> (tests only): every attempt at a probe block of more
  /// rows runs out of memory once its search is done, as one whose answer does not fit would.
  /// SIRIUS_VSS_TEST_BLOCK_OOM_PARTIAL=1 (tests only): a block's first attempt does, if it holds
  /// less than all the device it could be given.
  void test_block_out_of_memory() const
  {
    auto const* v    = std::getenv("SIRIUS_VSS_TEST_BLOCK_OOM_ROWS");
    auto const limit = v != nullptr ? std::atoll(v) : 0LL;
    if (limit > 0 && block != nullptr && block->rows > limit) {
      throw rmm::out_of_memory("probe block test: out of memory after the block's search");
    }
    auto const* partial = std::getenv("SIRIUS_VSS_TEST_BLOCK_OOM_PARTIAL");
    if (partial != nullptr && std::string_view{partial} == "1" && block != nullptr &&
        !tl_block_whole_device && block->ooms == 0) {
      throw rmm::out_of_memory("probe block test: out of memory short of the whole device");
    }
  }

  void po_test_out_of_memory_after_block()
  {
    static std::atomic<bool> fired{false};
    auto const* t = std::getenv("SIRIUS_VSS_PAIR_ONCE_TEST_OOM_AFTER");
    if (t == nullptr || std::atoll(t) != static_cast<long long>(po_block)) { return; }
    if (!fired.exchange(true)) {
      throw rmm::out_of_memory("pair-once test: out of memory after the block's search");
    }
  }

  /// SIRIUS_VSS_PAIR_ONCE_TEST_OOM_MID_PIECE=1 (tests only): the first block runs out of memory
  /// once with a routing piece half gathered, the third time one is.
  void po_test_out_of_memory_mid_piece()
  {
    static std::atomic<bool> fired{false};
    static std::atomic<int> partial{0};
    auto const* t = std::getenv("SIRIUS_VSS_PAIR_ONCE_TEST_OOM_MID_PIECE");
    if (t == nullptr || std::string_view{t} != "1" || fired.load()) { return; }
    if (partial.fetch_add(1) + 1 == 3 && !fired.exchange(true)) {
      throw rmm::out_of_memory("pair-once test: out of memory with a piece half gathered");
    }
  }

  /// SIRIUS_VSS_PAIR_ONCE_TEST_OOM=<block> (tests only): that block runs out of memory once, right
  /// after its second delivery to later rows, so the engine runs it again with some delivered.
  void po_test_out_of_memory()
  {
    static std::atomic<bool> fired{false};
    static std::atomic<int> deliveries{0};
    auto const* t = std::getenv("SIRIUS_VSS_PAIR_ONCE_TEST_OOM");
    if (t == nullptr || fired.load() || std::atoll(t) != static_cast<long long>(po_block)) { return; }
    if (deliveries.fetch_add(1) + 1 == 2 && !fired.exchange(true)) {
      throw rmm::out_of_memory("pair-once test: out of memory after a delivery");
    }
  }

  /// Joins rows [@p g0, @p g1) past this block, as probes, against the block's rows of the
  /// clusters they probe, and keeps what they find with them (pair_once_state). @p rows32 and
  /// @p rows16 are their FP32 and half rows on the device; @p first_bounds bounds those of them
  /// nothing has bounded yet. @p done marks the delivery made, right before it is written to the
  /// table-wide state: a retried task skips a delivery so marked.
  void po_reverse_rows(std::int64_t g0,
                       std::int64_t g1,
                       float const* rows32,
                       std::uint16_t const* rows16,
                       std::function<void(float*)> const& first_bounds,
                       std::function<void()> const& done)
  {
    auto const t_start = debug_mark();
    auto const n       = g1 - g0;
    auto const kk      = static_cast<std::size_t>(k_join);
    po_rows rv{g0,
               n,
               rows32,
               rmm::device_uvector<float>(static_cast<std::size_t>(n) * kk, stream, mr),
               rmm::device_uvector<std::int64_t>(static_cast<std::size_t>(n) * kk, stream, mr),
               rmm::device_uvector<float>(static_cast<std::size_t>(n), stream, mr),
               rmm::device_uvector<float>(static_cast<std::size_t>(n), stream, mr),
               rmm::device_uvector<float>(static_cast<std::size_t>(n), stream, mr),
               rmm::device_uvector<float>(static_cast<std::size_t>(n), stream, mr)};
    po_kept_rows.clear();
    po_kept_ids.clear();
    po_kept_distances.clear();
    {
      auto const at = static_cast<std::size_t>(g0) * kk;
      std::vector<std::int64_t> ids(static_cast<std::size_t>(n) * kk);
      std::vector<float> general_distances;
      if (po->general) {
        general_distances.resize(ids.size());
        std::vector<std::pair<float, std::int64_t>> scratch;
        for (std::int64_t r = 0; r < n; ++r) {
          po_slot_top_k(g0 + r, ids.data() + r * k_join, general_distances.data() + r * k_join, scratch);
        }
      } else {
        for (std::size_t i = 0; i < ids.size(); ++i) {
          ids[i] = po->ids[at + i];
        }
      }
      // From pageable memory, so the copies have completed when the calls return.
      CUDF_CUDA_TRY(cudaMemcpyAsync(rv.acc_neighbors.data(),
                                    ids.data(),
                                    ids.size() * sizeof(std::int64_t),
                                    cudaMemcpyHostToDevice,
                                    stream.get()));
      CUDF_CUDA_TRY(cudaMemcpyAsync(rv.acc_distances.data(),
                                    po->general ? general_distances.data() : po->distances.data() + at,
                                    ids.size() * sizeof(float),
                                    cudaMemcpyHostToDevice,
                                    stream.get()));
      CUDF_CUDA_TRY(cudaMemcpyAsync(rv.bound.data(),
                                    po->bound.data() + g0,
                                    static_cast<std::size_t>(n) * sizeof(float),
                                    cudaMemcpyHostToDevice,
                                    stream.get()));
    }
    vss::half_rows_norms(rv.rows32,
                         rows16,
                         n,
                         dim,
                         rv.sq.data(),
                         rv.error.data(),
                         nullptr,
                         nullptr,
                         stream);
    if (po->general) {
      // Rows staged as their half copies come widened, which measures no rounding error: each
      // row's own is on record. A routing piece holds the FP32 rows and rounds them itself, so the
      // larger of the two bounds what its filter reads.
      std::vector<float> error(static_cast<std::size_t>(n));
      CUDF_CUDA_TRY(cudaMemcpyAsync(
        error.data(), rv.error.data(), error.size() * sizeof(float), cudaMemcpyDeviceToHost, stream.get()));
      stream.sync();
      for (std::int64_t r = 0; r < n; ++r) {
        error[static_cast<std::size_t>(r)] =
          std::max(error[static_cast<std::size_t>(r)], _op._half_row_error[static_cast<std::size_t>(g0 + r)]);
      }
      CUDF_CUDA_TRY(cudaMemcpyAsync(
        rv.error.data(), error.data(), error.size() * sizeof(float), cudaMemcpyHostToDevice, stream.get()));
      stream.sync();
    }
    first_bounds(rv.bound.data());
    auto const t_bounded = debug_mark();

    // The (row, cluster) edges into this block, by cluster.
    std::vector<std::int64_t> count(static_cast<std::size_t>(po->n_clusters) + 1, 0);
    auto const in_block = [&](std::int32_t c) {
      return (po_block_clusters[static_cast<std::size_t>(c) / 64] >> (c % 64)) & 1U;
    };
    for (auto g = g0; g < g1; ++g) {
      for (std::int64_t p = 0; p < po->probes; ++p) {
        auto const c = po->cluster(g, p);
        if (in_block(c)) { ++count[static_cast<std::size_t>(c) + 1]; }
      }
    }
    std::partial_sum(count.begin(), count.end(), count.begin());
    std::vector<std::int64_t> edges(static_cast<std::size_t>(count.back()));
    {
      auto fill = count;
      for (auto g = g0; g < g1; ++g) {
        for (std::int64_t p = 0; p < po->probes; ++p) {
          auto const c = po->cluster(g, p);
          if (in_block(c)) { edges[static_cast<std::size_t>(fill[static_cast<std::size_t>(c)]++)] = g - g0; }
        }
      }
    }
    pos.rev_rows += n;
    pos.rev_edges += static_cast<std::int64_t>(edges.size());
    if (!edges.empty()) {
      rmm::device_uvector<std::int64_t> device_edges(edges.size(), stream, mr);
      CUDF_CUDA_TRY(cudaMemcpyAsync(device_edges.data(),
                                    edges.data(),
                                    edges.size() * sizeof(std::int64_t),
                                    cudaMemcpyHostToDevice,
                                    stream.get()));
      po_limits(rv);
      if (!po_cand) {
        // SIRIUS_VSS_PAIR_ONCE_TEST_CANDIDATES (tests only) shrinks the buffer so that groups
        // overflow it and are made again.
        auto const* t = std::getenv("SIRIUS_VSS_PAIR_ONCE_TEST_CANDIDATES");
        po_cand.emplace(t != nullptr ? std::max<std::int64_t>(1, std::atoll(t)) : kPoCandidates,
                        stream,
                        mr);
      }
      auto& cand    = *po_cand;
      auto const cap = cand.capacity();
      // Launches go in optimistically, a group at a time: the buffer's count, read after a group,
      // says whether every pair that passed was kept. When one overflowed the buffer, the count goes
      // back to where the group started (the pairs it appended are dropped), what was there before
      // is flushed, and the group's launches are made again, each only when all its pairs would fit.
      struct launch {
        std::int64_t xa, xn, edge, m;
      };
      std::vector<launch> group;
      std::int64_t group_from = 0, group_worst = 0;
      auto const read_count = [&] {
        unsigned long long total = 0;
        CUDF_CUDA_TRY(cudaMemcpyAsync(
          &total, cand.count.data(), sizeof(total), cudaMemcpyDeviceToHost, stream.get()));
        stream.sync();
        return static_cast<std::int64_t>(total);
      };
      auto const issue = [&](launch const& l) {
        cnt_launch(2,
                   po_start + l.xa,
                   l.xn,
                   device_edges.data() + l.edge,
                   l.m,
                   rows16,
                   rv.bound.data());
        auto const filter = [&] {
          vss::bound_filter_f16(s.probe_f16->data() + l.xa * dim,
                                s.probe_sqf->data() + l.xa,
                                l.xn,
                                po_start + l.xa,
                                rows16,
                                rv.sq.data(),
                                device_edges.data() + l.edge,
                                l.m,
                                dim,
                                rv.limit.data(),
                                vss::float16_slack{},
                                cand,
                                stream);
        };
        if (acct != nullptr) {
          acct->timed(acct->acc.rev_filter_gpu, acct->acc.rev_filter_launches, filter);
        } else {
          filter();
        }
        ++pos.rev_launches;
      };
      auto const set_count = [&](std::int64_t n_kept) {
        auto const keep = static_cast<unsigned long long>(n_kept);
        // From a pageable value, so the copy has completed when the call returns.
        CUDF_CUDA_TRY(cudaMemcpyAsync(
          cand.count.data(), &keep, sizeof(keep), cudaMemcpyHostToDevice, stream.get()));
        stream.sync();
      };
      // SIRIUS_VSS_PAIR_ONCE_GROUP_REVERSE=1: a group's launches are held and go in as one grouped
      // search (bound_filter_group) when the group is checked, a few launches in place of up to
      // 256, each a cluster's block rows against the chunk rows that probe it.
      auto const* group_env  = std::getenv("SIRIUS_VSS_PAIR_ONCE_GROUP_REVERSE");
      bool const grouped     = group_env != nullptr && std::string_view{group_env} == "1";
      auto const issue_group = [&] {
        if (!grouped || group.empty()) { return; }
        std::vector<vss::bound_slice> slices;
        slices.reserve(group.size());
        for (auto const& l : group) {
          cnt_launch(2,
                     po_start + l.xa,
                     l.xn,
                     device_edges.data() + l.edge,
                     l.m,
                     rows16,
                     rv.bound.data());
          slices.push_back(vss::bound_slice{s.probe_f16->data() + l.xa * dim,
                                            s.probe_sqf->data() + l.xa,
                                            l.xn,
                                            po_start + l.xa,
                                            nullptr,
                                            device_edges.data() + l.edge,
                                            l.m});
        }
        auto const filter = [&] {
          vss::bound_filter_group(
            slices, true, rows16, rv.sq.data(), dim, rv.limit.data(), cand, stream, mr);
        };
        if (acct != nullptr) {
          acct->timed(acct->acc.rev_filter_gpu, acct->acc.rev_filter_launches, filter);
        } else {
          filter();
        }
        ++pos.rev_launches;
      };
      auto const check = [&] {
        issue_group();
        auto const total = read_count();
        if (total <= cap) {
          group_from = total;
          if (total > cap / 2) {
            po_flush(rv, total);
            group_from = 0;
          }
        } else {
          ++pos.rev_replays;
          cnt.replay = true;
          set_count(group_from);
          po_flush(rv, group_from);
          std::int64_t pending = 0;
          for (auto const& l : group) {
            auto const step = std::max<std::int64_t>(1, cap / l.xn);
            for (std::int64_t at = 0; at < l.m; at += step) {
              auto const part = launch{l.xa, l.xn, l.edge + at, std::min(step, l.m - at)};
              if (pending + part.m * part.xn > cap) {
                po_flush(rv, read_count());
                pending = 0;
              }
              issue(part);
              pending += part.m * part.xn;
            }
          }
          group_from = read_count();
          cnt.replay = false;
        }
        group.clear();
        group_worst = 0;
      };
      for (std::int64_t c = 0; c < po->n_clusters; ++c) {
        auto const e0 = count[static_cast<std::size_t>(c)];
        auto const m  = count[static_cast<std::size_t>(c) + 1] - e0;
        if (m == 0) { continue; }
        for (auto r = po_range_at[static_cast<std::size_t>(c)];
             r < po_range_at[static_cast<std::size_t>(c) + 1];
             ++r) {
          auto const [lo, hi] = po_ranges[static_cast<std::size_t>(r)];
          for (auto xa = lo; xa < hi; xa += cap) {
            auto const l = launch{xa, std::min(hi - xa, cap), e0, m};
            if (!grouped) { issue(l); }
            group.push_back(l);
            group_worst += l.m * l.xn;
            w.scanned_pairs += l.m * l.xn;
            if (group.size() >= 256 || group_worst >= 16 * cap) { check(); }
          }
        }
      }
      check();
      po_flush(rv, group_from);
    }
    // The rows' answers and bounds go back to the table-wide state, and this chunk is done for this
    // block: a retried task must not deliver them again.
    if (po->general) {
      std::vector<float> bound(static_cast<std::size_t>(n));
      CUDF_CUDA_TRY(cudaMemcpyAsync(
        bound.data(), rv.bound.data(), bound.size() * sizeof(float), cudaMemcpyDeviceToHost, stream.get()));
      stream.sync();
      std::vector<std::uint32_t> slot_ids;
      std::vector<float> slot_d;
      po_merge_slots(rv, bound, slot_ids, slot_d);
      done();
      auto const at = static_cast<std::size_t>(g0) * static_cast<std::size_t>(po->slots);
      std::copy(slot_ids.begin(), slot_ids.end(), po->slot_ids.begin() + static_cast<std::ptrdiff_t>(at));
      std::copy(slot_d.begin(), slot_d.end(), po->slot_distances.begin() + static_cast<std::ptrdiff_t>(at));
      std::copy(bound.begin(), bound.end(), po->bound.begin() + g0);
      po_kept_rows.clear();
      po_kept_ids.clear();
      po_kept_distances.clear();
    } else {
      done();
      auto const at = static_cast<std::size_t>(g0) * kk;
      std::vector<std::int64_t> ids(static_cast<std::size_t>(n) * kk);
      CUDF_CUDA_TRY(cudaMemcpyAsync(ids.data(),
                                    rv.acc_neighbors.data(),
                                    ids.size() * sizeof(std::int64_t),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      CUDF_CUDA_TRY(cudaMemcpyAsync(po->distances.data() + at,
                                    rv.acc_distances.data(),
                                    ids.size() * sizeof(float),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      CUDF_CUDA_TRY(cudaMemcpyAsync(po->bound.data() + g0,
                                    rv.bound.data(),
                                    static_cast<std::size_t>(n) * sizeof(float),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      stream.sync();
      for (std::size_t i = 0; i < ids.size(); ++i) {
        po->ids[at + i] = static_cast<std::int32_t>(ids[i]);
      }
    }
    if (dbg) {
      pos.first_s += std::chrono::duration<double>(t_bounded - t_start).count();
      pos.reverse_s += std::chrono::duration<double>(debug_mark() - t_start).count();
    }
  }

  /// Whether a block after the first routes its own rows too, to check them against the stored
  /// routing (SIRIUS_VSS_PAIR_ONCE_CHECK_ROUTING=1); otherwise it takes the stored routing.
  [[nodiscard]] static bool po_check_routing()
  {
    auto const* v = std::getenv("SIRIUS_VSS_PAIR_ONCE_CHECK_ROUTING");
    return v != nullptr && std::string_view{v} == "1";
  }

  /// This block's rows' stored routing, [n_left x n_probes] on the device.
  [[nodiscard]] rmm::device_uvector<std::int32_t> po_stored_routing()
  {
    for (std::size_t j = 0; j < po->chunk_routed.size(); ++j) {
      if (_op._chunk_row_base[j] < po_end && chunk_end_row(j) > po_start &&
          chunk_end_row(j) > _op._chunk_row_base[j] && !po->chunk_routed[j]) {
        throw std::logic_error("[sirius_physical_vector_join_stream] pair-once: chunk " +
                               std::to_string(j) + " of block " + std::to_string(po_block) +
                               " was never routed");
      }
    }
    std::vector<std::int32_t> host(static_cast<std::size_t>(n_left * s.n_probes));
    for (std::int64_t r = 0; r < n_left; ++r) {
      for (std::int64_t p = 0; p < s.n_probes; ++p) {
        host[static_cast<std::size_t>(r * s.n_probes + p)] = po->cluster(po_start + r, p);
      }
    }
    rmm::device_uvector<std::int32_t> out(host.size(), stream, mr);
    // From a pageable vector, so the copy has completed when the call returns.
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      out.data(), host.data(), host.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream.get()));
    // The block's first routing piece is routed again and compared: one piece of the block's own
    // routing, the check SIRIUS_VSS_PAIR_ONCE_CHECK_ROUTING=1 makes for all of them.
    {
      auto const m = std::min(kRoutedPieceRows, n_left);
      std::optional<rmm::device_uvector<float>> rows;
      float const* first = st.queries.data_handle();
      if (st.probe_rows_on_host) {
        rows.emplace(static_cast<std::size_t>(m * dim), stream, mr);
        st.host_rows->copy_to_device(0, m, rows->data());
        first = rows->data();
      }
      auto const fresh = vss::nearest_centroid_ids(
        res,
        raft::make_device_matrix_view<float const, std::int64_t>(first, m, dim),
        _op._centroids->view(),
        dim,
        s.n_probes,
        metric,
        stream,
        mr);
      std::vector<std::int32_t> back(static_cast<std::size_t>(m * s.n_probes));
      CUDF_CUDA_TRY(cudaMemcpyAsync(
        back.data(), fresh.data(), back.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream.get()));
      stream.sync();
      for (std::int64_t r = 0; r < m; ++r) {
        bool differs = false;
        for (std::int64_t p = 0; p < s.n_probes; ++p) {
          auto const at = static_cast<std::size_t>(r * s.n_probes + p);
          differs |= back[at] != host[at];
        }
        pos.route_mismatches += differs ? 1 : 0;
      }
      pos.route_checked += m;
      if (pos.route_mismatches > 0) {
        SIRIUS_LOG_WARN(
          "[sirius_physical_vector_join_stream] pair-once: block {} routes {} of the {} rows checked "
          "unlike the routing its reverse direction used; the stored routing stands, so each pair is "
          "still met once, but the answer can differ from the join without SIRIUS_VSS_PAIR_ONCE",
          po_block,
          pos.route_mismatches,
          m);
      }
    }
    return out;
  }

  /// After the first block's pass: every routing piece past it was routed and joined in reverse.
  /// A piece left half-gathered would leave its rows routed to cluster 0 for the later blocks.
  void po_check_pieces()
  {
    if (po_piece_start >= 0) {
      throw std::logic_error("[sirius_physical_vector_join_stream] pair-once: the piece at row " +
                             std::to_string(po_piece_start) + " was left half-gathered");
    }
    for (std::size_t b = 1; b + 1 < po->block_start.size(); ++b) {
      for (auto ps = po->block_start[b]; ps < po->block_start[b + 1]; ps += kRoutedPieceRows) {
        if (po->pieces_done.count(ps) == 0) {
          throw std::logic_error("[sirius_physical_vector_join_stream] pair-once: the piece at row " +
                                 std::to_string(ps) + " was never routed");
        }
      }
    }
    po_piece.reset();
  }


  /// The first block takes the rows past it a routing piece at a time: the pieces route_block cuts a
  /// block into (kRoutedPieceRows from the block's first row), so each row is routed once, in the
  /// shape its own block routes it in, and with the same result. A piece is gathered from the chunks
  /// as they are staged, in order; once whole it is routed, bounded and joined in reverse.
  void po_feed_pieces(std::int64_t chunk_base, float const* chunk_data, std::int64_t chunk_n)
  {
    auto const g_hi = chunk_base + chunk_n;
    for (auto g = std::max(chunk_base, po->block_start[1]); g < g_hi;) {
      auto const b  = po->block_of(g);
      auto const bs = po->block_start[b];
      auto const ps = bs + (g - bs) / kRoutedPieceRows * kRoutedPieceRows;
      auto const pe = std::min(ps + kRoutedPieceRows, po->block_start[b + 1]);
      auto const e  = std::min(pe, g_hi);
      if (po->pieces_done.count(ps) != 0) {
        g = e;
        continue;
      }
      if (!po_piece || po_piece_start != ps) {
        if (g != ps) {
          throw std::logic_error("[sirius_physical_vector_join_stream] pair-once: piece at row " +
                                 std::to_string(ps) + " reached first at row " + std::to_string(g));
        }
        if (!po_piece) {
          po_piece.emplace(static_cast<std::size_t>(kRoutedPieceRows * dim), stream, mr);
        }
        po_piece_start = ps;
        po_piece_filled = ps;
      }
      if (g != po_piece_filled) {
        throw std::logic_error("[sirius_physical_vector_join_stream] pair-once: piece at row " +
                               std::to_string(ps) + " filled to " + std::to_string(po_piece_filled) +
                               ", next rows at " + std::to_string(g));
      }
      CUDF_CUDA_TRY(cudaMemcpyAsync(po_piece->data() + (g - ps) * dim,
                                    chunk_data + (g - chunk_base) * dim,
                                    static_cast<std::size_t>((e - g) * dim) * sizeof(float),
                                    cudaMemcpyDeviceToDevice,
                                    stream.get()));
      po_piece_filled = e;
      if (e != pe) { po_test_out_of_memory_mid_piece(); }
      if (e == pe) {
        po_piece_done(ps, pe, chunk_base, chunk_data, chunk_n);
        po_piece_start = -1;
      }
      g = e;
    }
  }

  /// A whole piece [@p ps, @p pe): routed, its rows bounded, joined in reverse, marked done.
  void po_piece_done(std::int64_t ps,
                     std::int64_t pe,
                     std::int64_t chunk_base,
                     float const* chunk_data,
                     std::int64_t chunk_n)
  {
    auto const t0     = debug_mark();
    auto const m      = pe - ps;
    auto const probes = po->probes;
    auto const* rows32 = po_piece->data();
    {
      auto const ids = vss::nearest_centroid_ids(
        res,
        raft::make_device_matrix_view<float const, std::int64_t>(rows32, m, dim),
        _op._centroids->view(),
        dim,
        probes,
        metric,
        stream,
        mr);
      std::vector<std::int32_t> host(static_cast<std::size_t>(m * probes));
      CUDF_CUDA_TRY(cudaMemcpyAsync(host.data(),
                                    ids.data(),
                                    host.size() * sizeof(std::int32_t),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      stream.sync();
      auto const& base = _op._chunk_row_base;
      auto j = static_cast<std::size_t>(std::upper_bound(base.begin(), base.end(), ps) - base.begin() - 1);
      for (std::int64_t r = 0; r < m; ++r) {
        while (chunk_end_row(j) <= ps + r) { ++j; }
        auto& bits = po->chunk_probes[j];
        for (std::int64_t p = 0; p < probes; ++p) {
          auto const c = host[static_cast<std::size_t>(r * probes + p)];
          if (c < 0 || c >= po->n_clusters) {
            throw std::runtime_error("[sirius_physical_vector_join_stream] row " +
                                     std::to_string(ps + r) + " was routed to cluster id " +
                                     std::to_string(c));
          }
          po->set_cluster(ps + r, p, c);
          bits[static_cast<std::size_t>(c) / 64] |= std::uint64_t{1} << (c % 64);
        }
      }
      for (std::size_t c = 0; c < po->chunk_routed.size(); ++c) {
        if (chunk_end_row(c) <= pe && chunk_end_row(c) > po->block_start[1]) {
          po->chunk_routed[c] = true;
        }
      }
      pos.rows_routed += m;
    }
    rmm::device_uvector<std::uint16_t> rows16(static_cast<std::size_t>(m * dim), stream, mr);
    vss::narrow_to_float16(rows32, m * dim, rows16.data(), stream);
    if (dbg) { pos.route_s += std::chrono::duration<double>(debug_mark() - t0).count(); }
    account_scope const in_stage{acct, vector_join_account::rev_filter, true};
    po_reverse_rows(ps, pe, rows32, rows16.data(), [&](float* bound) {
      account_scope const in_first{acct, vector_join_account::rev_first, true};
      po_piece_first_bounds(ps, pe, rows32, rows16.data(), bound);
      // A piece too short to hold a run of k rows (a block's tail) leaves its rows unbounded: those
      // in the staged chunk are bounded from the chunk's runs instead.
      auto const a = std::max(ps, chunk_base);
      std::vector<float> host(static_cast<std::size_t>(pe - a));
      CUDF_CUDA_TRY(cudaMemcpyAsync(host.data(),
                                    bound + (a - ps),
                                    host.size() * sizeof(float),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      stream.sync();
      std::vector<char> need(host.size());
      bool any = false;
      for (std::size_t i = 0; i < host.size(); ++i) {
        need[i] = std::isinf(host[i]) ? 1 : 0;
        any |= need[i] != 0;
      }
      if (any && a < pe) {
        auto const j = static_cast<std::size_t>(
          std::upper_bound(_op._chunk_row_base.begin(), _op._chunk_row_base.end(), chunk_base) -
          _op._chunk_row_base.begin() - 1);
        po_first_bounds(
          j, chunk_base, chunk_data, a, std::min(pe, chunk_base + chunk_n), bound + (a - ps), false, &need);
      }
    },
      [&] { po->pieces_done.insert(ps); });
    po_test_out_of_memory();
  }

  /// Bounds the rows of piece [@p ps, @p pe) nothing has bounded yet, each from the first of its
  /// probed clusters with a run of at least max(k, 64) rows in the piece: its k nearest rows there
  /// by the half rows on the tensor cores, re-scored exactly in FP32, give the largest of k exact
  /// distances to k distinct rows of a probed cluster. Those pairs only set the bound.
  void po_piece_first_bounds(
    std::int64_t ps, std::int64_t pe, float const* rows32, std::uint16_t const* rows16, float* bound)
  {
    account_scope const in_stage{acct, vector_join_account::rev_first, true};
    auto const m      = pe - ps;
    auto const enough = std::max<std::int64_t>(k_join, 64);
    rmm::device_uvector<float> sq(static_cast<std::size_t>(m), stream, mr);
    vss::half_rows_norms(rows32, rows16, m, dim, sq.data(), nullptr, nullptr, nullptr, stream);
    // The piece's cluster runs, joined across chunk ends.
    struct piece_run {
      std::int32_t cluster;
      std::int64_t begin, end;
    };
    std::vector<piece_run> runs;
    for (std::size_t j = 0; j < _op._chunk_cluster_runs.size(); ++j) {
      auto const base = _op._chunk_row_base[j];
      if (base >= pe || chunk_end_row(j) <= ps) { continue; }
      for (auto const& r : _op._chunk_cluster_runs[j]) {
        auto const a = std::max(base + r.begin, ps) - ps;
        auto const b = std::min(base + r.end, pe) - ps;
        if (a >= b) { continue; }
        if (!runs.empty() && runs.back().cluster == r.cluster && runs.back().end == a) {
          runs.back().end = b;
        } else {
          runs.push_back({r.cluster, a, b});
        }
      }
    }
    std::vector<std::int64_t> run_of(static_cast<std::size_t>(po->n_clusters), -1);
    for (std::size_t i = 0; i < runs.size(); ++i) {
      auto& best = run_of[static_cast<std::size_t>(runs[i].cluster)];
      auto const n = runs[i].end - runs[i].begin;
      if (n >= enough && (best < 0 || n > runs[static_cast<std::size_t>(best)].end -
                                            runs[static_cast<std::size_t>(best)].begin)) {
        best = static_cast<std::int64_t>(i);
      }
    }
    std::vector<std::vector<std::int64_t>> by_run(runs.size());
    for (auto g = ps; g < pe; ++g) {
      if (!std::isinf(po->bound[static_cast<std::size_t>(g)])) { continue; }
      for (std::int64_t p = 0; p < po->probes; ++p) {
        auto const i = run_of[static_cast<std::size_t>(po->cluster(g, p))];
        if (i >= 0) {
          by_run[static_cast<std::size_t>(i)].push_back(g - ps);
          break;
        }
      }
    }
    for (std::size_t i = 0; i < runs.size(); ++i) {
      auto const& rows = by_run[i];
      if (rows.empty()) { continue; }
      auto const n          = runs[i].end - runs[i].begin;
      float const* base32   = rows32 + runs[i].begin * dim;
      rmm::device_uvector<float const*> device_base(1, stream, mr);
      // From a pageable value, so the copy has completed when the call returns.
      CUDF_CUDA_TRY(cudaMemcpyAsync(
        device_base.data(), &base32, sizeof(float const*), cudaMemcpyHostToDevice, stream.get()));
      vss::exact_rows source;
      source.copy_blocks    = device_base.data();
      source.rows_per_block = std::numeric_limits<std::int64_t>::max();
      for (std::size_t at = 0; at < rows.size(); at += static_cast<std::size_t>(kFirstMetPieceRows)) {
        auto const q = static_cast<std::int64_t>(
          std::min(rows.size() - at, static_cast<std::size_t>(kFirstMetPieceRows)));
        rmm::device_uvector<std::int64_t> d_rows(static_cast<std::size_t>(q), stream, mr);
        CUDF_CUDA_TRY(cudaMemcpyAsync(d_rows.data(),
                                      rows.data() + at,
                                      static_cast<std::size_t>(q) * sizeof(std::int64_t),
                                      cudaMemcpyHostToDevice,
                                      stream.get()));
        rmm::device_uvector<std::uint16_t> q16(static_cast<std::size_t>(q * dim), stream, mr);
        rmm::device_uvector<float> q_sq(static_cast<std::size_t>(q), stream, mr);
        rmm::device_uvector<float> q32(static_cast<std::size_t>(q * dim), stream, mr);
        vss::gather_bytes(rows16,
                          dim * static_cast<std::int64_t>(sizeof(std::uint16_t)),
                          d_rows.data(),
                          q,
                          q16.data(),
                          stream);
        vss::gather_rows(sq.data(), 1, d_rows.data(), q, q_sq.data(), stream);
        vss::gather_rows(rows32, dim, d_rows.data(), q, q32.data(), stream);
        auto const knn = vss::gemm_f16_topk(res,
                                            rows16 + runs[i].begin * dim,
                                            sq.data() + runs[i].begin,
                                            n,
                                            q16.data(),
                                            q_sq.data(),
                                            q,
                                            dim,
                                            k_join,
                                            /*take_sqrt=*/false,
                                            mr);
        vss::exact_distances(q32.data(),
                             nullptr,
                             knn.k,
                             knn.neighbors->view().data<std::int64_t>(),
                             knn.distances->mutable_view().data<float>(),
                             q * knn.k,
                             source,
                             dim,
                             stream,
                             mr,
                             nullptr,
                             0.f,
                             ip);
        if (knn.k == k_join) {
          vss::lower_bound_to_row_max(
            knn.distances->view().data<float>(), d_rows.data(), q, knn.k, bound, stream);
        }
        pos.rows_first_bounded += q;
        // The pieces above go with this scope; the kernels read them.
        stream.sync();
      }
    }
  }

  [[nodiscard]] long long block_index() const
  {
    return block != nullptr ? static_cast<long long>(block - _op._blocks.data()) : -1;
  }

  [[nodiscard]] float const* cnt_centroids() const
  {
    return vss::list_column_as_dataset_view(_op._centroids->view(), dim).data_handle();
  }

  /// The cluster of corpus row @p row, from the chunks' cluster runs.
  [[nodiscard]] std::int32_t cnt_cluster_of(std::int64_t row)
  {
    if (cnt.run_begin.empty()) {
      for (std::size_t j = 0; j < _op._chunk_cluster_runs.size(); ++j) {
        for (auto const& run : _op._chunk_cluster_runs[j]) {
          cnt.run_begin.push_back(_op._chunk_row_base[j] + run.begin);
          cnt.run_cluster.push_back(run.cluster);
        }
      }
    }
    auto const it = std::upper_bound(cnt.run_begin.begin(), cnt.run_begin.end(), row);
    if (it == cnt.run_begin.begin()) { return -1; }
    return cnt.run_cluster[static_cast<std::size_t>(it - cnt.run_begin.begin() - 1)];
  }

  void cnt_start()
  {
    cnt.sink = join_counts_sink::get();
    if (cnt.sink == nullptr) { return; }
    cnt.task = ++cnt.sink->tasks;
    CUDF_CUDA_TRY(cudaMalloc(&cnt.dev.data, count_slots::n * sizeof(unsigned long long)));
    CUDF_CUDA_TRY(cudaMemset(cnt.dev.data, 0, count_slots::n * sizeof(unsigned long long)));
  }

  /// One FP16 filter launch: @p n corpus rows from corpus row @p id_base, against the @p m probe
  /// rows @p rows of the half rows @p probe, whose squared bounds are @p bound.
  void cnt_launch(int kind,
                  std::int64_t id_base,
                  std::int64_t n,
                  std::int64_t const* rows,
                  std::int64_t m,
                  std::uint16_t const* probe,
                  float const* bound)
  {
    if (cnt.sink == nullptr || n <= 0 || m <= 0) { return; }
    auto const cluster = cnt_cluster_of(id_base);
    auto const kd      = static_cast<std::size_t>(cnt.replay ? 3 : kind);
    ++cnt.launches[kd];
    cnt.pairs[kd] += n * m;
    cnt.tiles[kd] += ((n + 127) / 128) * ((m + 127) / 128);
    {
      std::lock_guard<std::mutex> const lock(cnt.sink->mutex);
      if (cnt.sink->launches != nullptr) {
        std::fprintf(cnt.sink->launches,
                     "%d\t%lld\t%zu\t%zu\t%d\t%lld\t%lld\n",
                     cnt.task,
                     block_index(),
                     kd,
                     cnt.chunk,
                     cluster,
                     static_cast<long long>(n),
                     static_cast<long long>(m));
      }
    }
    auto const& radii = cnt.sink->radii;
    if (!cnt.replay && bound != nullptr && probe != nullptr && cluster >= 0 &&
        2 * static_cast<std::size_t>(cluster) + 1 < radii.size()) {
      auto const c = static_cast<std::size_t>(cluster);
      vss::count_prune_rows(probe,
                            rows,
                            m,
                            dim,
                            cnt_centroids() + c * static_cast<std::size_t>(dim),
                            radii[2 * c],
                            radii[2 * c + 1],
                            bound,
                            1,
                            n,
                            cnt.dev.data + (kind == 2 ? 5 : 0),
                            stream);
    }
  }

  /// Each row of chunk @p j's distance to its cluster's centroid, the first time any block reads
  /// the chunk in sweep 1 (only while no radii were given).
  void cnt_radius_rows(std::size_t j, float const* chunk_data, std::int64_t chunk_n)
  {
    auto* const sink = cnt.sink;
    if (sink == nullptr || !sink->radii.empty() || po != nullptr || chunk_data == nullptr ||
        chunk_n <= 0 || sweep != 1) {
      return;
    }
    {
      std::lock_guard<std::mutex> const lock(sink->mutex);
      if (sink->chunk_seen.size() < _op._chunk_cluster_runs.size()) {
        sink->chunk_seen.resize(_op._chunk_cluster_runs.size(), 0);
      }
      if (sink->chunk_seen[j] != 0) { return; }
    }
    rmm::device_uvector<float> d(static_cast<std::size_t>(chunk_n), stream, mr);
    auto const* cents = cnt_centroids();
    for (auto const& run : _op._chunk_cluster_runs[j]) {
      vss::centroid_distances(chunk_data + run.begin * dim,
                              run.end - run.begin,
                              dim,
                              cents + static_cast<std::size_t>(run.cluster) * dim,
                              d.data() + run.begin,
                              stream);
    }
    std::vector<float> host(static_cast<std::size_t>(chunk_n));
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      host.data(), d.data(), host.size() * sizeof(float), cudaMemcpyDeviceToHost, stream.get()));
    stream.sync();
    std::lock_guard<std::mutex> const lock(sink->mutex);
    auto const total = static_cast<std::size_t>(_op._right_total_rows);
    if (sink->row_distance.size() < total) {
      sink->row_distance.resize(total, std::numeric_limits<float>::quiet_NaN());
      sink->row_cluster.resize(total, -1);
    }
    auto const base = static_cast<std::size_t>(_op._chunk_row_base[j]);
    for (auto const& run : _op._chunk_cluster_runs[j]) {
      for (auto r = run.begin; r < run.end; ++r) {
        sink->row_distance[base + static_cast<std::size_t>(r)] = host[static_cast<std::size_t>(r)];
        sink->row_cluster[base + static_cast<std::size_t>(r)]  = run.cluster;
      }
    }
    sink->chunk_seen[j] = 1;
  }

  /// Pair-once: the block's rows by own cluster, and per corpus cluster B the own clusters of the
  /// block rows that probe B; then the pairs the forward direction meets inside the block, and of
  /// those the ones whose rows probe each other's cluster (met twice).
  void cnt_po_block()
  {
    if (cnt.sink == nullptr || po == nullptr) { return; }
    auto const nc = static_cast<std::size_t>(_op._n_clusters);
    auto const np = static_cast<std::size_t>(s.n_probes);
    if (cnt.probes.size() != static_cast<std::size_t>(n_left) * np) { return; }
    std::vector<std::int32_t> own(static_cast<std::size_t>(n_left), -1);
    cnt.own_rows.assign(nc, 0);
    for (std::size_t c = 0; c < nc; ++c) {
      for (auto r = po_range_at[c]; r < po_range_at[c + 1]; ++r) {
        auto const [lo, hi] = po_ranges[static_cast<std::size_t>(r)];
        for (auto b = lo; b < hi; ++b) {
          own[static_cast<std::size_t>(b)] = static_cast<std::int32_t>(c);
        }
        cnt.own_rows[c] += hi - lo;
      }
    }
    cnt.f_at.assign(nc + 1, 0);
    for (std::size_t b = 0; b < own.size(); ++b) {
      if (own[b] < 0) { continue; }
      for (std::size_t p = 0; p < np; ++p) {
        ++cnt.f_at[static_cast<std::size_t>(cnt.probes[b * np + p]) + 1];
      }
    }
    std::partial_sum(cnt.f_at.begin(), cnt.f_at.end(), cnt.f_at.begin());
    cnt.f_own.assign(static_cast<std::size_t>(cnt.f_at.back()), 0);
    auto fill = cnt.f_at;
    for (std::size_t b = 0; b < own.size(); ++b) {
      if (own[b] < 0) { continue; }
      for (std::size_t p = 0; p < np; ++p) {
        auto const B = static_cast<std::size_t>(cnt.probes[b * np + p]);
        cnt.f_own[static_cast<std::size_t>(fill[B]++)] = own[b];
      }
    }
    cnt.dense.assign(nc, 0);
    for (std::size_t B = 0; B < nc; ++B) {
      auto const edges = cnt.f_at[B + 1] - cnt.f_at[B];
      cnt.in_fwd += edges * cnt.own_rows[B];
      if (edges == 0 || cnt.own_rows[B] == 0) { continue; }
      for (auto e = cnt.f_at[B]; e < cnt.f_at[B + 1]; ++e) {
        ++cnt.dense[static_cast<std::size_t>(cnt.f_own[static_cast<std::size_t>(e)])];
      }
      for (auto r = po_range_at[B]; r < po_range_at[B + 1]; ++r) {
        auto const [lo, hi] = po_ranges[static_cast<std::size_t>(r)];
        for (auto c = lo; c < hi; ++c) {
          for (std::size_t p = 0; p < np; ++p) {
            cnt.in_both +=
              cnt.dense[static_cast<std::size_t>(cnt.probes[static_cast<std::size_t>(c) * np + p])];
          }
        }
      }
      for (auto e = cnt.f_at[B]; e < cnt.f_at[B + 1]; ++e) {
        cnt.dense[static_cast<std::size_t>(cnt.f_own[static_cast<std::size_t>(e)])] = 0;
      }
    }
  }

  /// Pair-once: chunk @p j's rows [g0, g1), all past the block. Forward pairs (the row's cluster
  /// is among a block row's probes), reverse pairs (a block row's cluster is among the row's
  /// probes), and both.
  void cnt_po_chunk(std::size_t j, std::int64_t g0, std::int64_t g1)
  {
    if (cnt.sink == nullptr || po == nullptr || cnt.f_at.empty()) { return; }
    auto const base = _op._chunk_row_base[j];
    long long fwd = 0, rev = 0, both = 0;
    for (auto const& run : _op._chunk_cluster_runs[j]) {
      auto const a = std::max(base + run.begin, g0);
      auto const b = std::min(base + run.end, g1);
      if (a >= b) { continue; }
      auto const B     = static_cast<std::size_t>(run.cluster);
      auto const edges = cnt.f_at[B + 1] - cnt.f_at[B];
      fwd += (b - a) * edges;
      for (auto e = cnt.f_at[B]; e < cnt.f_at[B + 1]; ++e) {
        ++cnt.dense[static_cast<std::size_t>(cnt.f_own[static_cast<std::size_t>(e)])];
      }
      for (auto g = a; g < b; ++g) {
        for (std::int64_t p = 0; p < po->probes; ++p) {
          auto const A = static_cast<std::size_t>(po->cluster(g, p));
          both += cnt.dense[A];
          rev += cnt.own_rows[A];
        }
      }
      for (auto e = cnt.f_at[B]; e < cnt.f_at[B + 1]; ++e) {
        cnt.dense[static_cast<std::size_t>(cnt.f_own[static_cast<std::size_t>(e)])] = 0;
      }
    }
    cnt.ov_fwd += fwd;
    cnt.ov_rev += rev;
    cnt.ov_both += both;
    ++cnt.ov_chunks;
    std::lock_guard<std::mutex> const lock(cnt.sink->mutex);
    if (cnt.sink->overlap != nullptr) {
      std::fprintf(cnt.sink->overlap,
                   "%d\t%lld\t%zu\t%lld\t%lld\t%lld\n",
                   cnt.task,
                   block_index(),
                   j,
                   fwd,
                   rev,
                   both);
    }
  }

  /// At the block's end, before ids and distances take their final form: which of each row's
  /// probed clusters reached its top-k, the pair work spent on those that did not, and the pair
  /// work the radius bound would skip against the row's final k-th distance. Then the block's
  /// totals.
  void cnt_finish()
  {
    if (cnt.sink == nullptr) { return; }
    auto const np = static_cast<std::size_t>(s.n_probes);
    auto const kk = static_cast<std::size_t>(k_join);
    auto const n  = static_cast<std::size_t>(n_left);
    bool const rows_final = po == nullptr && !radius_join && !best_only && !keyed &&
                            st.acc_neighbors && cnt.probes.size() == n * np;
    std::string probes_line;
    if (rows_final) {
      std::vector<std::int64_t> ids(n * kk);
      CUDF_CUDA_TRY(cudaMemcpyAsync(ids.data(),
                                    st.acc_neighbors->view().data<std::int64_t>(),
                                    ids.size() * sizeof(std::int64_t),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      stream.sync();
      std::vector<long long> contrib(np + 1, 0), farthest(np + 1, 0), at_rank(np + 1, 0);
      long long outside = 0, missing = 0;
      long double work = 0, dead = 0;
      for (std::size_t r = 0; r < n; ++r) {
        std::uint64_t mask = 0;
        auto const* pr     = cnt.probes.data() + r * np;
        for (std::size_t i = 0; i < kk; ++i) {
          auto const id = ids[r * kk + i];
          if (id < 0) {
            ++missing;
            continue;
          }
          auto const c = cnt_cluster_of(id);
          std::size_t p = 0;
          while (p < np && pr[p] != c) {
            ++p;
          }
          if (p == np) {
            ++outside;
          } else {
            mask |= std::uint64_t{1} << p;
          }
        }
        ++contrib[static_cast<std::size_t>(__builtin_popcountll(mask))];
        ++farthest[mask == 0 ? 0 : 64 - static_cast<std::size_t>(__builtin_clzll(mask))];
        for (std::size_t p = 0; p < np; ++p) {
          auto const rows_c = static_cast<long double>(_op._cluster_rows[static_cast<std::size_t>(pr[p])]);
          work += rows_c;
          if (((mask >> p) & 1U) == 0) {
            dead += rows_c;
          } else {
            ++at_rank[p + 1];
          }
        }
      }
      auto list = [](std::vector<long long> const& v) {
        std::string out;
        for (std::size_t i = 0; i < v.size(); ++i) {
          out += (i == 0 ? "" : ",") + std::to_string(v[i]);
        }
        return out;
      };
      probes_line = "contrib=" + list(contrib) + " farthest=" + list(farthest) +
                    " rank_contributes=" + list(at_rank) +
                    std::format(" probe_work={:.0f} dead_work={:.0f} outside={} missing={}",
                                static_cast<double>(work),
                                static_cast<double>(dead),
                                outside,
                                missing);
      auto const& radii = cnt.sink->radii;
      if (!radii.empty() && s.probe_f16) {
        auto const& edge_begin = s.routed->edge_begin;
        auto const* cents      = cnt_centroids();
        auto const* kth        = st.acc_distances->view().data<float>() + (kk - 1);
        for (std::size_t c = 0; c + 1 < edge_begin.size() && 2 * c + 1 < radii.size(); ++c) {
          auto const m = edge_begin[c + 1] - edge_begin[c];
          if (m == 0) { continue; }
          vss::count_prune_rows(s.probe_f16->data(),
                                s.routed_rows + edge_begin[c],
                                m,
                                dim,
                                cents + c * static_cast<std::size_t>(dim),
                                radii[2 * c],
                                radii[2 * c + 1],
                                kth,
                                k_join,
                                _op._cluster_rows[c],
                                cnt.dev.data + 10,
                                stream);
        }
      }
    }
    std::array<unsigned long long, count_slots::n> v{};
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      v.data(), cnt.dev.data, sizeof(v), cudaMemcpyDeviceToHost, stream.get()));
    stream.sync();
    std::string line = std::format("[vecjoin-counts] block {} task {} rows {}:", block_index(), cnt.task, n_left);
    char const* kinds[] = {"f0", "f1", "rev", "replay"};
    for (std::size_t kd = 0; kd < 4; ++kd) {
      line += std::format(" {}_launches={} {}_pairs={} {}_tiles={}",
                          kinds[kd], cnt.launches[kd], kinds[kd], cnt.pairs[kd], kinds[kd], cnt.tiles[kd]);
    }
    line += std::format(
      " passed={} rescored={} survived={} rev_passed={} rev_survived={}"
      " now_work={} now_open={} now_skip_max={} now_skip_p99={} now_edges={}"
      " rev_now_work={} rev_now_open={} rev_now_skip_max={} rev_now_skip_p99={} rev_now_edges={}"
      " fin_work={} fin_open={} fin_skip_max={} fin_skip_p99={} fin_edges={}",
      cnt.passed, cnt.rescored, v[15], cnt.rev_passed, v[16],
      v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9],
      v[10], v[11], v[12], v[13], v[14]);
    if (po != nullptr) {
      line += std::format(" po_after_fwd={} po_after_rev={} po_after_both={} po_chunks={} po_in_fwd={} po_in_both={}",
                          cnt.ov_fwd, cnt.ov_rev, cnt.ov_both, cnt.ov_chunks, cnt.in_fwd, cnt.in_both);
    }
    std::fprintf(stderr, "%s\n", line.c_str());
    if (!probes_line.empty()) {
      std::fprintf(stderr, "[vecjoin-counts] block %lld probes: %s\n", block_index(), probes_line.c_str());
    }
    {
      std::lock_guard<std::mutex> const lock(cnt.sink->mutex);
      if (cnt.sink->launches != nullptr) { std::fflush(cnt.sink->launches); }
      if (cnt.sink->overlap != nullptr) { std::fflush(cnt.sink->overlap); }
    }
    if (cnt.sink->radii.empty() && !cnt.sink->row_distance.empty()) { cnt.sink->write_radius_rows(); }
  }

  void po_report()
  {
    std::fprintf(stderr,
                 "[vecjoin-phase] pair-once block %zu of %zu: chunks read %zu of %zu (%lld forward "
                 "only, %lld reverse only, %lld both), %lld skipped; forward candidates %lld; "
                 "reverse: %lld rows, %lld edges, %lld launches (%lld groups made again), %lld candidates "
                 "in %lld flushes; "
                 "rows routed %lld, bounded first %lld, unbounded at start %lld, routing differs "
                 "from the stored on %lld of %lld rows checked; reverse %.3f s (route %.3f, first bounds %.3f, "
                 "re-score %.3f, merge %.3f, filter and the rest %.3f)\n",
                 po_block,
                 _op._blocks.size(),
                 s.needed_chunks.size(),
                 _op._chunk_cluster_runs.size(),
                 static_cast<long long>(pos.chunks_forward),
                 static_cast<long long>(pos.chunks_reverse),
                 static_cast<long long>(pos.chunks_both),
                 static_cast<long long>(pos.chunks_skipped),
                 static_cast<long long>(w.bounded_emitted),
                 static_cast<long long>(pos.rev_rows),
                 static_cast<long long>(pos.rev_edges),
                 static_cast<long long>(pos.rev_launches),
                 static_cast<long long>(pos.rev_replays),
                 static_cast<long long>(pos.rev_candidates),
                 static_cast<long long>(pos.rev_flushes),
                 static_cast<long long>(pos.rows_routed),
                 static_cast<long long>(pos.rows_first_bounded),
                 static_cast<long long>(pos.rows_unbounded),
                 static_cast<long long>(pos.route_mismatches),
                 static_cast<long long>(pos.route_checked),
                 pos.reverse_s + pos.route_s,
                 pos.route_s,
                 pos.first_s,
                 pos.rescore_s,
                 pos.merge_s,
                 pos.reverse_s - pos.first_s - pos.rescore_s - pos.merge_s);
    if (po->general) {
      std::fprintf(stderr,
                   "[vecjoin-phase] pair-once block %zu half intervals: %lld FP32 chunks staged to "
                   "route, %lld reverse pairs kept, %lld slots loaded into the block's log; slots "
                   "merged in %.3f s, %lld crowded rows settled early (%lld pairs, %lld FP32 rows "
                   "read in %.3f s)\n",
                   po_block,
                   static_cast<long long>(pos.fp32_chunks),
                   static_cast<long long>(pos.rev_kept),
                   static_cast<long long>(pos.slots_loaded),
                   pos.slot_s,
                   static_cast<long long>(pos.slot_rows_crowded),
                   static_cast<long long>(pos.slot_pairs_read),
                   static_cast<long long>(pos.slot_rows_read),
                   pos.slot_read_s);
    }
  }

  void run_stretches()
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
        if (group.size() >= s.bounded_group && group_pairs > w.candidates->capacity() - w.pending) {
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
  [[nodiscard]] float half_radius_filter_bound() const
  {
    auto const next = static_cast<double>(std::nextafter(s.search_radius, INFINITY));
    auto const sums = 1.01 * static_cast<double>(dim + 4) * 0x1p-24;
    return std::nextafter(static_cast<float>(next * next * (1 + 2 * sums)), INFINITY);
  }

  /// The bound a radius join's filter over FLOAT16 lists runs under. A pair the re-score keeps
  /// (D <= s.radius_bound) has its squared distance in exact arithmetic within D's rounding, the
  /// allowance half_radius_filter_bound() makes: the filter limit of this bound admits it.
  [[nodiscard]] float half_lists_filter_bound() const
  {
    auto const sums = 1.01 * static_cast<double>(dim + 4) * 0x1p-24;
    return std::nextafter(static_cast<float>(static_cast<double>(s.radius_bound) * (1 + 2 * sums)),
                          INFINITY);
  }

  void append_radius_pairs(vss::radius_pairs& kept)
  {
    if (kept.rows.size() == 0) { return; }
    auto const pairs = static_cast<std::int64_t>(kept.rows.size());
    if (!count_only) {
      found.left.push_back(
        std::make_unique<cudf::column>(std::move(kept.rows), rmm::device_buffer{}, 0));
      found.neighbors.push_back(
        std::make_unique<cudf::column>(std::move(kept.ids), rmm::device_buffer{}, 0));
      found.distances.push_back(
        std::make_unique<cudf::column>(std::move(kept.distances), rmm::device_buffer{}, 0));
    }
    note_radius_part(pairs);
  }

  /// Open pairs a radius join logs before it settles them (settle_half_radius()): 16 bytes each
  /// on the host, whatever share of the pairs straddles the radius.
  static constexpr std::size_t kHalfRadiusLogPairs = std::size_t{1} << 22;

  /// kHalfRadiusLogPairs, or SIRIUS_VSS_HALF_RADIUS_LOG_PAIRS (tests: a small log settles often).
  [[nodiscard]] static std::size_t read_half_radius_log_pairs()
  {
    auto const* v = std::getenv("SIRIUS_VSS_HALF_RADIUS_LOG_PAIRS");
    return v != nullptr ? std::max<std::size_t>(2, std::strtoull(v, nullptr, 10))
                        : kHalfRadiusLogPairs;
  }

  /// A radius join's candidates over a corpus of half-rounded rows, re-scored against the half
  /// copies: each pair is in, out or open by its interval against the radius
  /// (vss::half_verdicts()). The in pairs join the answer, reporting the distance to the
  /// half copy, and the open ones are logged for settle_half_radius(). With
  /// SIRIUS_VSS_HALF_EXACT_DISTANCES=1 and the distance read, every pair the rounding touched is
  /// open, so each reported distance is the FP32 one.
  void half_radius_flush()
  {
    if (!chunk_error) {
      throw std::logic_error(
        "[sirius_physical_vector_join_stream] candidates over half-rounded rows outlived "
        "their chunk");
    }
    auto const n = w.pending;
    bool const exact_distances = [] {
      auto const* v = std::getenv("SIRIUS_VSS_HALF_EXACT_DISTANCES");
      return v != nullptr && std::string_view{v} == "1";
    }();
    auto const piece = std::min<std::int64_t>(n, kHalfRadiusFlushPiece);
    rmm::device_uvector<std::uint8_t> verdict(static_cast<std::size_t>(piece), stream, mr);
    for (std::int64_t first = 0; first < n; first += piece) {
      auto const count = std::min(piece, n - first);
      vss::half_verdicts(w.candidates->distances.data() + first,
                         w.candidates->ids.data() + first,
                         chunk_error_base,
                         chunk_error->data(),
                         s.half_probe ? w.candidates->rows.data() + first : nullptr,
                         s.half_probe ? s.probe_half_error->data() : nullptr,
                         static_cast<double>(vss::half_interval_widening(dim)),
                         vss::half_join_bound::radius(s.search_radius),
                         exact_distances && !count_only && _request.score_read,
                         verdict.data(),
                         count,
                         stream);
      auto in = vss::take_verdict(*w.candidates,
                                  first,
                                  count,
                                  verdict.data(),
                                  static_cast<std::uint8_t>(vss::half_tier::verdict::in),
                                  s.sqrt_at_end,
                                  stream,
                                  mr);
      w.half_radius_in += static_cast<std::int64_t>(in.rows.size());
      append_radius_pairs(in);
      auto open    = vss::take_verdict(*w.candidates,
                                       first,
                                       count,
                                       verdict.data(),
                                       static_cast<std::uint8_t>(vss::half_tier::verdict::open),
                                       false,
                                       stream,
                                       mr);
      auto const m = open.rows.size();
      if (m == 0) { continue; }
      auto const at = w.half_rows.size();
      w.half_rows.resize(at + m);
      w.half_ids.resize(at + m);
      w.half_distances.resize(at + m);
      w.half_exact.resize(at + m, 0);
      CUDF_CUDA_TRY(cudaMemcpyAsync(w.half_rows.data() + at,
                                    open.rows.data(),
                                    m * sizeof(std::int32_t),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      CUDF_CUDA_TRY(cudaMemcpyAsync(w.half_ids.data() + at,
                                    open.ids.data(),
                                    m * sizeof(std::int64_t),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      CUDF_CUDA_TRY(cudaMemcpyAsync(w.half_distances.data() + at,
                                    open.distances.data(),
                                    m * sizeof(float),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      stream.sync();
      w.half_logged += static_cast<std::int64_t>(m);
      if (settle_off_walk()) {
        if (w.half_rows.size() >= log_pairs / 2) { start_settle_off_walk(); }
      } else if (w.half_rows.size() >= log_pairs) {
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
  void settle_half_radius(bool last)
  {
    nvtx_scoped_range const range{"vj settle"};
    finish_settle_off_walk();
    auto const total = w.half_rows.size();
    if (total > 0) {
      auto const from = std::chrono::steady_clock::now();
      std::vector<std::uint32_t> pairs(total);
      std::iota(pairs.begin(), pairs.end(), 0u);
      read_exact(pairs);
      std::vector<std::int32_t> rows;
      std::vector<std::int64_t> ids;
      std::vector<float> dist;
      select_settled({w.half_rows, w.half_ids, w.half_distances, w.half_exact}, rows, ids, dist);
      w.half_rows.clear();
      w.half_ids.clear();
      w.half_distances.clear();
      w.half_exact.clear();
      append_settled(rows, ids, dist);
      w.half_radius_seconds += since(from);
    }
    if (!last) { return; }
    report_half_radius();
    w.half_rows      = {};
    w.half_ids       = {};
    w.half_distances = {};
    w.half_exact     = {};
  }

  /// The settled pairs of @p log within the radius, with the distances the answer reports.
  void select_settled(half_log_ref log,
                      std::vector<std::int32_t>& rows,
                      std::vector<std::int64_t>& ids,
                      std::vector<float>& dist) const
  {
    for (std::size_t i = 0; i < log.rows.size(); ++i) {
      auto const d = log.distances[i];
      if (!vss::half_tier::within_radius(d, s.search_radius)) { continue; }
      rows.push_back(log.rows[i]);
      ids.push_back(log.ids[i]);
      dist.push_back(s.sqrt_at_end ? std::sqrt(std::max(d, 0.f)) : d);
    }
  }

  /// Adds one settle's kept pairs to the task's answer, on the task's stream.
  void append_settled(std::vector<std::int32_t> const& rows,
                      std::vector<std::int64_t> const& ids,
                      std::vector<float> const& dist)
  {
    ++w.half_radius_settles;
    w.half_radius_kept += static_cast<std::int64_t>(rows.size());
    if (!rows.empty()) {
      vss::radius_pairs kept{rmm::device_uvector<std::int32_t>(rows.size(), stream, mr),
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
  [[nodiscard]] bool settle_off_walk() const
  {
    return off_walk_switch && radius_join && pair_step != nullptr &&
           !st.probe_rows_on_host && _op._half_table != nullptr &&
           _op._half_position_column.has_value();
  }

  /// Hands the full log to the settling thread and goes on with an empty one, after the settle
  /// before it has finished and its pairs have joined the answer. Each log is half the inline
  /// settle's, so the two together hold what one held.
  void start_settle_off_walk()
  {
    finish_settle_off_walk();
    if (!settle_device) {
      auto const row_floats = static_cast<std::size_t>(dim);
      settle_device.emplace(settle_piece_rows() * row_floats,
                            settle_piece_pairs(),
                            _op._route_column ? settle_piece_rows() * row_floats : 0,
                            stream,
                            mr);
      stream.sync();
      settle_stream.emplace();
    }
    if (_op._route_column && settle_probe_rows.empty()) { settle_probe_rows = block_corpus_rows(); }
    auto& job = settle_job;
    std::swap(job.rows, w.half_rows);
    std::swap(job.ids, w.half_ids);
    std::swap(job.distances, w.half_distances);
    std::swap(job.exact, w.half_exact);
    job.read_inline = false;
    settle_running  = true;
    job.ticket      = settler.start([this] { run_settle_off_walk(); });
  }

  /// On the settling thread: the job's log settled into its kept pairs, unless a row of it is not
  /// in the stored table (then the pair thread settles it at the join).
  void run_settle_off_walk()
  {
    nvtx_scoped_range const range{"vj settle off walk"};
    auto& job        = settle_job;
    auto const from  = std::chrono::steady_clock::now();
    auto const table = [&](std::int64_t id) {
      return vss::table_rows::is_table_locator(_op._half_row_source[static_cast<std::size_t>(id)]);
    };
    for (std::size_t i = 0; i < job.rows.size(); ++i) {
      if (!table(job.ids[i]) ||
          (_op._route_column &&
           !table(settle_probe_rows[static_cast<std::size_t>(job.rows[i])]))) {
        job.read_inline = true;
        return;
      }
    }
    std::vector<std::uint32_t> pairs(job.rows.size());
    std::iota(pairs.begin(), pairs.end(), 0u);
    half_log_ref const log{job.rows, job.ids, job.distances, job.exact};
    read_exact_on(pairs, log, settle_stream->view(), &*settle_device);
    select_settled(log, job.kept_rows, job.kept_ids, job.kept_distances);
    job.seconds = since(from);
  }

  /// On the pair thread: waits for the settle in flight, rethrowing its error, and adds its pairs
  /// to the answer.
  void finish_settle_off_walk()
  {
    if (!settle_running) { return; }
    settle_running = false;
    settler.wait(settle_job.ticket);
    auto& job = settle_job;
    if (job.read_inline) {
      auto const from = std::chrono::steady_clock::now();
      std::vector<std::uint32_t> pairs(job.rows.size());
      std::iota(pairs.begin(), pairs.end(), 0u);
      half_log_ref const log{job.rows, job.ids, job.distances, job.exact};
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

  /// What this task's radius join over half-rounded rows logged and settled (debug only).
  void report_half_radius() const
  {
    if (!dbg) { return; }
    std::fprintf(stderr,
                 "[vecjoin-phase] half radius: %lld candidates, %lld in, %lld open, %lld open "
                 "kept, %lld settles (%lld off the walk), %lld rows read (%lld from the table) in %.3f "
                 "s, settle "
                 "%.3f s\n",
                 static_cast<long long>(w.half_radius_candidates),
                 static_cast<long long>(w.half_radius_in),
                 static_cast<long long>(w.half_logged),
                 static_cast<long long>(w.half_radius_kept),
                 static_cast<long long>(w.half_radius_settles),
                 static_cast<long long>(w.half_radius_off_walk),
                 static_cast<long long>(w.half_rows_read),
                 static_cast<long long>(w.half_table_rows),
                 w.half_read_seconds,
                 w.half_radius_seconds);
    if (_op._half_table != nullptr) {
      std::fprintf(stderr, "[vecjoin-phase] table rows so far: %s\n", _op._half_table->stats().c_str());
    }
    if (half_times()) {
      std::fprintf(stderr,
                   "[vecjoin-phase] half radius settle times: sort %.3f s, corpus rows %.3f s, "
                   "probe rows %.3f s, score %.3f s over %lld pieces\n",
                   w.ht_sort,
                   w.half_read_seconds,
                   w.ht_read_probe,
                   w.ht_read_kernel,
                   static_cast<long long>(w.ht_read_pieces));
    }
  }

  /// A pair task starts from the open pairs its block's earlier tasks logged and left unsettled.
  /// A copy: the block's log stays as it was for a retry of this task.
  void take_open_pairs()
  {
    auto const& open = st.carried_open;
    w.half_rows      = open.rows;
    w.half_ids       = open.ids;
    w.half_distances = open.distances;
    w.half_exact     = open.exact;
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
  void settle_half_intervals()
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
    if (check_half_log()) { check_half_log_pairs_once(); }
    auto& rows       = w.half_rows;
    auto& ids        = w.half_ids;
    auto& dist       = w.half_distances;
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
    if (no_settle()) {
      using scored = std::pair<float, std::int64_t>;
      std::vector<scored> row_pairs;
      for (std::size_t r = 0; r < n; ++r) {
        row_pairs.clear();
        for (auto x = row_begin[r]; x < row_begin[r + 1]; ++x) {
          row_pairs.emplace_back(dist[order[x]], ids[order[x]]);
        }
        auto const take = std::min(k, row_pairs.size());
        std::partial_sort(row_pairs.begin(),
                          row_pairs.begin() + static_cast<std::ptrdiff_t>(take),
                          row_pairs.end());
        for (std::size_t c = 0; c < k; ++c) {
          acc_d[r * k + c] =
            c < take ? row_pairs[c].first : std::numeric_limits<float>::infinity();
          acc_n[r * k + c] = c < take ? row_pairs[c].second : std::int64_t{-1};
        }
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
        std::fprintf(stderr,
                     "[vecjoin-phase] half intervals (not settled): %lld pairs logged, %zu held "
                     "at the end, %lld rows trimmed early; ranked by distance to the half rows\n",
                     static_cast<long long>(w.half_logged),
                     total,
                     static_cast<long long>(w.half_rows_settled_early));
      }
      rows = {};
      ids  = {};
      dist = {};
      w.half_exact = {};
      return;
    }
    enum : std::uint8_t { kOut, kIn, kOpen, kOpenExact };
    std::vector<std::uint8_t> state(total, kOut);

    // Host work only: no thread here touches the device.
    auto const n_threads = std::clamp<std::size_t>(vss::usable_cpus(), 1, 64);
    auto const over_rows = [&](auto const& body) {
      vss::run_lanes(n_threads, [&](std::size_t t) {
        body(n * t / n_threads, n * (t + 1) / n_threads, t);
      });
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
          bool const in = settled ||
                          static_cast<std::size_t>(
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
    auto const read_before = w.half_pairs_read;
    // SIRIUS_VSS_HALF_SETTLE_ROUNDS=R > 0: the OPEN pairs are read in up to R + 1 rounds instead
    // of all at once. Each round first drops every unread OPEN pair p of a row whose lower end
    // is past U', the k-th smallest upper end among the row's other pairs still in play (a read
    // pair's upper end is its FP32 distance): k pairs are then strictly nearer than p, so p is
    // not among the k nearest. Then each row reads its unread OPEN pairs of smallest lower end,
    // as many as it has places beyond its IN pairs (at least one); after R rounds one more drop,
    // then all that remain are read. A pair dropped is one the single round would have read and
    // then not taken.
    static int const settle_rounds = [] {
      auto const* v = std::getenv("SIRIUS_VSS_HALF_SETTLE_ROUNDS");
      return v != nullptr ? std::max(0, std::atoi(v)) : 0;
    }();
    std::size_t dropped_unread = 0;
    for (int round = 0; settle_rounds > 0 && round <= settle_rounds && !open.empty(); ++round) {
      // The last round only drops: what is left is read below.
      bool const picks = round < settle_rounds;
      std::vector<std::vector<std::uint32_t>> pick_of(n_threads);
      std::vector<std::size_t> dropped_of(n_threads, 0);
      over_rows([&](std::size_t first, std::size_t last, std::size_t t) {
        std::vector<double> uppers;
        std::vector<std::pair<double, std::uint32_t>> unread;
        for (auto r = first; r < last; ++r) {
          uppers.clear();
          unread.clear();
          std::size_t in_row = 0;
          for (auto x = row_begin[r]; x < row_begin[r + 1]; ++x) {
            auto const i = order[x];
            if (state[i] == kOut) { continue; }
            auto const v = logged_interval(i);
            uppers.push_back(v.upper);
            if (state[i] == kIn) { ++in_row; }
            if (state[i] == kOpen) { unread.emplace_back(v.lower, i); }
          }
          if (unread.empty()) { continue; }
          if (uppers.size() > k) {
            std::nth_element(uppers.begin(), uppers.begin() + static_cast<std::ptrdiff_t>(k - 1), uppers.end());
            auto const kth = uppers[k - 1];
            std::size_t to = 0;
            for (auto const& u : unread) {
              if (u.first > kth) {
                state[u.second] = kOut;
                ++dropped_of[t];
              } else {
                unread[to++] = u;
              }
            }
            unread.resize(to);
          }
          auto const places =
            picks ? std::min(unread.size(), std::max<std::size_t>(1, k > in_row ? k - in_row : 0)) : 0;
          std::partial_sort(unread.begin(), unread.begin() + static_cast<std::ptrdiff_t>(places), unread.end());
          for (std::size_t c = 0; c < places; ++c) {
            pick_of[t].push_back(unread[c].second);
          }
        }
      });
      std::vector<std::uint32_t> pick;
      for (std::size_t t = 0; t < n_threads; ++t) {
        pick.insert(pick.end(), pick_of[t].begin(), pick_of[t].end());
        dropped_unread += dropped_of[t];
      }
      read_exact(pick);
      for (auto const i : pick) {
        state[i] = kOpenExact;
      }
      open.erase(std::remove_if(open.begin(), open.end(), [&](std::uint32_t i) { return state[i] != kOpen; }),
                 open.end());
    }
    read_exact(open);
    auto const f0 = std::chrono::steady_clock::now();
    for (auto const i : open) {
      state[i] = kOpenExact;
    }
    if (dbg && settle_rounds > 0) {
      std::fprintf(stderr, "[vecjoin-phase] half settle rounds: %zu open pairs dropped unread\n", dropped_unread);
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
                   w.ht_merge, static_cast<long long>(w.ht_flushes), w.ht_log_select,
                   w.ht_log_copy, static_cast<long long>(w.ht_log_kept), w.ht_log_prune,
                   w.ht_log_crowded, w.ht_classify, w.half_read_seconds, w.ht_read_probe,
                   static_cast<long long>(w.ht_probe_rows_moved),
                   static_cast<long long>(w.ht_read_pieces), w.ht_read_kernel, w.ht_final);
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
        static_cast<long long>(w.half_logged),
        total,
        n == 0 ? 0.0 : static_cast<double>(contenders) / static_cast<double>(n),
        open_rows,
        static_cast<long long>(w.half_pairs_read - read_before),
        static_cast<long long>(read_before),
        static_cast<long long>(w.half_rows_settled_early),
        static_cast<long long>(w.half_prunes),
        static_cast<long long>(w.half_rows_read),
        w.half_read_seconds,
        static_cast<long long>(w.half_table_rows),
        w.half_table_seconds,
        static_cast<long long>(w.half_probe_rows_read),
        std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count(),
        static_cast<long long>(w.half_cap_rows),
        static_cast<long long>(w.half_cap_read),
        static_cast<long long>(w.half_cap_dropped),
        w.half_cap_seconds,
        static_cast<long long>(w.half_cap_backoffs));
      if (_op._half_table != nullptr) {
        std::fprintf(stderr, "[vecjoin-phase] table rows so far: %s\n", _op._half_table->stats().c_str());
      }
    }
    release_half_log();
  }

  /// A k-NN block past its walk: what only the walk reads goes, and the block gives the next
  /// block's walk its place while it settles (settle_beside_next_walk() of the operator).
  void settle_beside_next_walk()
  {
    if (po != nullptr || pair_step != nullptr || join_in == nullptr || !join_in->block() ||
        !_op.topk_settle_overlap_planned()) {
      return;
    }
    s.routed.reset();
    w.candidates.reset();
    w.gap_limit.reset();
    s.probe_i8.reset();
    s.probe_sq.reset();
    s.probe_code_error.reset();
    s.rotated_probe.reset();
    s.probe_f16.reset();
    s.probe_sqf.reset();
    s.ip_probe_zero_sq.reset();
    s.ip_row_zero_sq.reset();
    s.code_limit.reset();
    s.certain_limit.reset();
    s.bound.reset();
    s.probe_prefix.reset();
    s.probe_prefix_sq.reset();
    s.probe_prefix_error.reset();
    s.prefix_limit.reset();
    routed_queries.reset();
    routed_i8.reset();
    routed_sq.reset();
    routed_f16.reset();
    routed_sqf.reset();
    chunk_error.reset();
    own_code_limit.reset();
    stream.sync();
    if (staging_stream) { staging_stream->synchronize(); }
    auto const block_number = static_cast<long long>(*join_in->block());
    vss::audit_device_accounting("walk end", block_number, *mem_space, stream);
    if (_op.settle_beside_next_walk(
          *join_in, *mem_space, stream, n_left, !st.probe_rows_on_host, st.swap)) {
      vss::audit_device_accounting("settle beside the next walk", block_number, *mem_space, stream);
      if (dbg) {
        std::fprintf(stderr,
                     "[vecjoin-phase] block %lld settles beside the next block's walk\n",
                     block_number);
      }
    }
    inject_test_oom("SIRIUS_VSS_TEST_SETTLE_OOM_ONE_IN", "in a k-NN block's settle");
  }

  /// Takes in what is still waiting, and leaves the accumulators as the answer reads them.
  void finish()
  {
    if (po != nullptr && po_block == 0 && !po->routes_carried()) { po_check_pieces(); }
    if (s.any_bounded && !kept.empty()) { check_group(); }
    for (auto& entry : kept) {
      release_staged(entry.second);
    }
    kept.clear();
    if (s.any_bounded) {
      check_group();
      if (w.host_pairs.empty()) {
        flush();
      } else {
        bring_pairs_back();
      }
      if (s.half_intervals && !radius_join) { settle_beside_next_walk(); }
      if (s.half_intervals) { radius_join ? settle_half_radius(true) : settle_half_intervals(); }
      cnt_finish();
      // Lists hold layout rows; a scanned corpus's candidates already carry corpus rows.
      if (s.rescore && !radius_join && _lists != nullptr) {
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
        if (s.first_met) {
          std::fprintf(stderr,
                       "[vecjoin-phase] first-met: %lld (cluster, piece) rankings set the bounds\n",
                       static_cast<long long>(w.first_met_slices));
        }
        if (po != nullptr) { po_report(); }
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
        if (s.prefix_filter) {
          auto const t = s.prefix_filter->counts();
          std::fprintf(stderr,
                       "[vecjoin-phase] prefix filter (first %lld of %lld components): %lld "
                       "two-stage pieces, %lld redone in one stage; one stage for %lld launches "
                       "under the threshold, %lld after the switch-off%s, %lld with no prefix (%lld "
                       "chunks outside half's range); %lld finite-limit pairs screened, %lld passed "
                       "the prefix (%.4g%%), %lld the full width; %lld (row, slice) pairs with an "
                       "infinite limit searched in one stage; projections %.3f s\n",
                       static_cast<long long>(s.prefix_filter->width()),
                       static_cast<long long>(dim),
                       static_cast<long long>(t.launches),
                       static_cast<long long>(t.redone),
                       static_cast<long long>(t.below_threshold),
                       static_cast<long long>(t.after_off),
                       t.off ? " (switched off)" : "",
                       static_cast<long long>(t.elsewhere),
                       static_cast<long long>(w.prefix_chunks_one_stage),
                       static_cast<long long>(t.pairs),
                       static_cast<long long>(t.survivors),
                       t.pairs > 0 ? 100.0 * static_cast<double>(t.survivors) /
                                       static_cast<double>(t.pairs)
                                   : 0.0,
                       static_cast<long long>(t.kept),
                       static_cast<long long>(t.infinite_rows),
                       w.prefix_seconds);
        }
        if (s.f16_bounded) {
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
        if (s.gap_rescore) {
          std::fprintf(
            stderr,
            "[vecjoin-phase] gap re-score: %lld of %lld candidates re-scored (trim %.3f s); "
            "row-stretches %llu: %llu under 2k, %llu trimmed at m=2, %llu at m=4, %llu "
            "fall back; the m-rule would re-score %llu\n",
            static_cast<long long>(w.gap_rescored),
            static_cast<long long>(w.bounded_emitted),
            w.trim_seconds,
            w.gap_stats.rows,
            w.gap_stats.short_rows,
            w.gap_stats.m2_rows,
            w.gap_stats.m4_rows,
            w.gap_stats.fallback_rows,
            w.gap_stats.literal_rescored);
        }
      }
      if (s.gap_stats_on) { vss::add_gap_rescore_totals(w.gap_stats); }
      if (po != nullptr) { po->blocks_finished = po_block + 1; }
      if (s.sqrt_at_end && !radius_join) {
        vss::sqrt_in_place(st.acc_distances->mutable_view().data<float>(), n_left * k_join, stream);
      }
    }
    if (dbg) {
      std::fprintf(stderr,
                   "[vecjoin-phase] plain FP32 search: %lld slices so far\n",
                   static_cast<long long>(w.plain_slices));
    }
    if (best_only) {
      st.best_ids_are_layout = s.any_bounded && s.rescore;
      st.best_take_sqrt      = s.sqrt_at_end;
      emit_best();
    }
    if (s.unit_cosine || s.direct_cosine) {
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

    if (std::getenv("SIRIUS_VECTOR_JOIN_PRUNE_DEBUG") != nullptr) {
      std::fprintf(stderr,
                   "[vecjoin] batch: %lld probe rows x %ld probes, %zu of %zu corpus chunks "
                   "staged, %lld of %lld probe-row x corpus-row pairs scored (%.2f%%)\n",
                   static_cast<long long>(n_left),
                   static_cast<long>(s.n_probes),
                   s.needed_chunks.size(),
                   _op._chunk_cluster_runs.size(),
                   static_cast<long long>(w.scanned_pairs),
                   static_cast<long long>(exhaustive_pairs),
                   exhaustive_pairs == 0 ? 0.0
                                         : 100.0 * static_cast<double>(w.scanned_pairs) /
                                             static_cast<double>(exhaustive_pairs));
    }
  }

  block_state::search_state& s;
  block_state::search_run& w;
  bool dbg;
  // Read once a task, so a test may set them per statement: the log's checks run at every append.
  bool off_walk_switch;
  std::size_t log_pairs;
  std::chrono::steady_clock::time_point phase_t0;
  // The gather buffers: a slice's probe rows as its search reads them.
  std::optional<rmm::device_uvector<float>> routed_queries;
  std::optional<rmm::cuda_stream> staging_stream;
  rmm::cuda_stream_view stage_on;
  borrow_window borrowed;
  std::optional<rmm::device_uvector<std::int8_t>> routed_i8;
  std::optional<rmm::device_uvector<std::int32_t>> routed_sq;
  float row_half_error{0.f};
  float row_norm_max{0.f};
  /// With the two-stage filter, the staged chunk's largest projection error and norm.
  float row_prefix_error{0.f};
  float row_prefix_norm{0.f};
  /// With half_intervals, the staged chunk's per-row rounding errors and its first corpus row.
  std::optional<rmm::device_uvector<float>> chunk_error;
  /// A pair task's own filter limit (code_limit_data()).
  std::optional<rmm::device_uvector<float>> own_code_limit;
  std::int64_t chunk_error_base{0};
  std::optional<rmm::device_uvector<std::uint16_t>> routed_f16;
  std::optional<rmm::device_uvector<float>> routed_sqf;
  vss::exact_rows exact_source{};
  std::vector<bounded_slice> group, deferred;
  bool const check_each_launch = [] {
    auto const* v = std::getenv("SIRIUS_VSS_CHECK_EACH_LAUNCH");
    return v == nullptr || std::string_view{v} != "0";
  }();
  staged_vector_chunk prefetched;
  std::uint64_t prefetched_ticket{0};
  /// A pair task's next chunk, left to be staged when its search starts: there was no room.
  bool prefetch_waits{false};
  /// Searches of a part of a slice's rows (search_slice_of_pair()), each reading its count back.
  std::int64_t radius_calls{0};
  /// The chunks after the prefetched one whose reads are queued, in pass order.
  struct chunk_ahead {
    staged_vector_chunk chunk;
    std::uint64_t ticket{0};
    std::size_t j{0};
  };
  std::deque<chunk_ahead> ahead;
  int const exceptions_at_start{std::uncaught_exceptions()};
  /// The pass after this one, when the queue may go on into it, and how many of the entries at the
  /// queue's end are its chunks.
  std::vector<std::size_t> const* following{nullptr};
  std::size_t carried{0};
  // Declared after the staging stream and the chunks it reads into: it goes first, and its
  // destructor waits for a read still running.
  chunk_read_ahead read_ahead;
  /// Chunks whose reads may be queued at once (SIRIUS_VSS_READ_AHEAD_DEPTH; 1 = only the next).
  std::size_t const read_ahead_depth = chunk_read_ahead_depth();
  bool const read_ahead_on           = chunk_read_ahead_on();
  // The compact chunks sweep 0 copied in stay on the device for sweep 1 while the budget still
  // has a margin free, and sweep 1 starts with them: lists that nearly fit are read about once.
  std::map<std::size_t, staged_vector_chunk> kept;
  std::vector<std::size_t> kept_first;

  // The pass under way.
  int sweep{0};
  std::vector<std::size_t> const* chunks{nullptr};
  bool direct{false};
  bool widen_compact{false};
  bool copy_compact{false};
  bool grouped_sweep0{false};
  std::vector<chunk_cluster_run> const no_runs;
  // The stretched sweep 0's pieces, by stretch (see stretch_sweep0).
  std::vector<std::vector<bounded_slice>> stretches;
  // A build task leaves out what only a walk over chunks reads.
  bool building_for_pairs{false};
  std::optional<vss::pair_schedule::step> stopped_at;
  // Pair-once (pair_once_state): null when this join does not run so.
  pair_once_state* po{nullptr};
  std::size_t po_block{0};
  std::int64_t po_start{0};
  std::int64_t po_end{0};
  /// The block's rows of each cluster, block rows [begin, end), clusters in order: cluster c's are
  /// po_ranges[po_range_at[c] .. po_range_at[c + 1]). And the clusters with any, as bits.
  std::vector<std::int64_t> po_range_at;
  std::vector<std::pair<std::int64_t, std::int64_t>> po_ranges;
  std::vector<std::uint64_t> po_block_clusters;
  static constexpr std::int64_t kPoCandidates = std::int64_t{1} << 24;
  std::optional<vss::bound_candidates> po_cand;
  std::vector<std::int32_t> po_slot;
  /// The block's rows as corpus rows, for the settle's reads of their FP32 rows (read_exact()).
  std::vector<std::int64_t> settle_probe_rows;
  /// The pairs a reverse chunk's merges kept for its rows' slots (po_keep_open()): reverse rows,
  /// block corpus rows and distances as re-scored.
  std::vector<std::int32_t> po_kept_rows;
  std::vector<std::int64_t> po_kept_ids;
  std::vector<float> po_kept_distances;
  /// The largest of the corpus chunks' FP32 rows on the device (pair_once_to_make()).
  std::size_t po_fp32_chunk_bytes{0};
  /// The first block's routing piece being gathered: its rows from po_piece_start, filled to
  /// po_piece_filled (po_feed_pieces).
  std::optional<rmm::device_uvector<float>> po_piece;
  std::int64_t po_piece_start{-1};
  std::int64_t po_piece_filled{0};
  /// Pinned, where the reverse re-score gathers the block's host rows.
  struct po_pinned_rows {
    float* data{nullptr};
    po_pinned_rows() = default;
    po_pinned_rows(po_pinned_rows const&)            = delete;
    po_pinned_rows& operator=(po_pinned_rows const&) = delete;
    ~po_pinned_rows()
    {
      if (data != nullptr) { cudaFreeHost(data); }
    }
  };
  po_pinned_rows po_pinned;
  struct {
    std::int64_t chunks_forward{0}, chunks_reverse{0}, chunks_both{0}, chunks_skipped{0};
    std::int64_t rev_rows{0}, rev_edges{0}, rev_launches{0}, rev_candidates{0}, rev_flushes{0};
    std::int64_t rev_replays{0};
    std::int64_t rows_routed{0}, rows_first_bounded{0}, rows_unbounded{0}, route_mismatches{0};
    std::int64_t route_checked{0};
    double reverse_s{0}, route_s{0}, first_s{0}, rescore_s{0}, merge_s{0};
    // Over a corpus stored in half precision beside its FP32 rows (pair_once_state::slot_ids).
    std::int64_t fp32_chunks{0}, rev_kept{0}, slots_loaded{0}, slot_rows_crowded{0}, slot_pairs_read{0};
    std::int64_t slot_rows_read{0};
    double slot_s{0}, slot_read_s{0};
  } pos;
  // SIRIUS_VSS_COUNTS=1 (join_counts_sink). Kinds of filter launch: 0 forward in sweep 0, 1 forward
  // in sweep 1, 2 pair-once reverse, 3 a replay after the candidate buffer overflowed.
  struct counts_state {
    join_counts_sink* sink{nullptr};
    int task{0};
    count_slots dev;
    std::vector<std::int32_t> probes;
    std::vector<std::int64_t> run_begin;
    std::vector<std::int32_t> run_cluster;
    std::size_t chunk{0};
    bool replay{false};
    std::array<long long, 4> launches{}, pairs{}, tiles{};
    long long passed{0}, rescored{0}, rev_passed{0};
    // Pair-once: per corpus cluster B, the own clusters of the block rows that probe B.
    std::vector<std::int64_t> f_at;
    std::vector<std::int32_t> f_own;
    std::vector<std::int64_t> own_rows;
    std::vector<std::int64_t> dense;
    long long ov_fwd{0}, ov_rev{0}, ov_both{0}, in_fwd{0}, in_both{0}, ov_chunks{0};
  } cnt;

  /// A full log being settled off the walk (start_settle_off_walk()), and what it kept.
  struct off_walk_settle {
    std::vector<std::int32_t> rows;
    std::vector<std::int64_t> ids;
    std::vector<float> distances;
    std::vector<std::uint8_t> exact;
    std::vector<std::int32_t> kept_rows;
    std::vector<std::int64_t> kept_ids;
    std::vector<float> kept_distances;
    bool read_inline{false};
    double seconds{0};
    std::uint64_t ticket{0};
  } settle_job;
  bool settle_running{false};
  std::optional<rmm::cuda_stream> settle_stream;
  std::optional<settle_buffers> settle_device;
  // Declared last: it goes first, and its destructor waits for a settle still running, which
  // reads the members above.
  chunk_read_ahead settler;
};

/// SIRIUS_VSS_JOIN_ACCOUNT=1 over a clustered join: a task's account (block_account), printed as
/// the task ends, however it ends, and added to the join's.
class sirius_physical_vector_join_stream::task_account {
 public:
  task_account(sirius_physical_vector_join_stream& op, rmm::cuda_stream_view stream, long long block)
    : _op(op), _block(block)
  {
    if ((vector_join_account::enabled() || telemetry::nvtx_capture_requested()) &&
        op._centroids != nullptr) {
      _account.emplace(stream);
    }
  }
  ~task_account()
  {
    if (!_account) { return; }
    bool const threw = std::uncaught_exceptions() > _exceptions;
    cudaStreamSynchronize(_account->stream().value());
    auto const& a  = _account->close();
    auto const end = std::chrono::steady_clock::now();
    try {
      if (vector_join_account::enabled()) {
        std::fprintf(stderr,
                     "[vecjoin-account] block %lld rows %lld%s:%s\n",
                     _block,
                     rows,
                     threw ? " threw" : "",
                     a.fields().c_str());
      }
    } catch (...) {
    }
    std::lock_guard<std::mutex> const lock(_op._account.mutex);
    auto& t = _op._account;
    if (!t.any || _account->start() < t.first_start) { t.first_start = _account->start(); }
    if (!t.any || end > t.last_end) { t.last_end = end; }
    t.any = true;
    t.sum.add(a);
    ++t.tasks;
    if (threw) {
      ++t.threw;
      t.threw_seconds += a.wall;
    }
  }
  task_account(task_account const&)            = delete;
  task_account& operator=(task_account const&) = delete;

  /// Null when the account is off.
  [[nodiscard]] block_account* get() { return _account ? &*_account : nullptr; }

  /// The task's probe rows, once known.
  long long rows{-1};

 private:
  sirius_physical_vector_join_stream& _op;
  std::optional<block_account> _account;
  long long _block;
  int _exceptions{std::uncaught_exceptions()};
};

std::unique_ptr<operator_data> sirius_physical_vector_join_stream::next_pair_step_locked()
{
  if (!_pair_schedule->peek()) { return nullptr; }
  {
    std::lock_guard<std::mutex> admission_lock(_admission->mutex);
    if (_admission->in_flight >= _admission->limit) { return nullptr; }
    ++_admission->in_flight;
  }
  auto ticket       = std::make_shared<admission_ticket>(_admission);
  auto const step   = _pair_schedule->take();
  auto const& block = _blocks[step.block];
  std::size_t bytes = 0;
  if (step.kind == vss::pair_schedule::step_kind::build) {
    bytes = static_cast<std::size_t>(static_cast<double>(block.rows) * pair_block_row_bytes(true)) +
            _max_probe_chunk_bytes + vss::gemm_search_tile_bytes();
  } else {
    auto const& state = *_pair_states[step.block];
    bytes             = pair_task_bytes(
      std::min(state.search ? state.search->max_routed : block.rows, pair_call_rows(_request.dim)));
  }
  auto input =
    std::make_unique<vector_join_stream_input>(block.pieces.front().chunk, bytes, step.block);
  input->set_pair_step(step);
  input->set_ticket(std::move(ticket));
  if (_pair_device) { input->set_preferred_device_id(*_pair_device); }
  return input;
}

std::unique_ptr<operator_data> sirius_physical_vector_join_stream::run_build_step(
  vector_join_stream_input const& input,
  ::cucascade::memory::memory_space& space,
  rmm::cuda_stream_view stream,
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
  rmm::cuda_stream_view stream,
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
  try {
    found_pairs found;
    block_task task{*this, *state, found, input, space, stream};
    task.account_with(account.get());
    task.prepare_answer();
    if (_centroids != nullptr) {
      block_state::search_run run{_host_pair_blocks};
      {
        clustered_search search{task, run};
        rest = search.run_pair();
      }
      if (rest) {
        left_open = {std::move(run.half_rows),
                     std::move(run.half_ids),
                     std::move(run.half_distances),
                     std::move(run.half_exact)};
      }
    } else {
      rest = task.search_pair();
    }
    inject_pair_oom();
    answer = task.pair_answer();
    stream.sync();
  } catch (rmm::out_of_memory const&) {
    // As for a block task (note_block_out_of_memory()): an attempt that held chunks read ahead is
    // retried without reading ahead.
    std::lock_guard<std::mutex> lg(_op_mutex);
    auto& block = _blocks[step.block];
    if (std::exchange(block.read_ahead_held, false) && !block.read_ahead_off) {
      block.read_ahead_off = true;
      if (_sirius_ctx != nullptr) {
        _sirius_ctx->record_vector_join_block_event(
          duckdb::SiriusContext::vector_join_block_event::read_ahead_retry);
      }
    }
    throw;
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

bool sirius_physical_vector_join_stream::topk_settle_overlap_planned() const
{ return _topk_overlap_in_plan && topk_settle_overlap_possible(); }

bool sirius_physical_vector_join_stream::topk_settle_overlap_possible() const
{
  return topk_settle_overlap_enabled() && _request.mode != vss::vector_join_mode::threshold &&
         _lists == nullptr && _centroids != nullptr && _build_side != nullptr &&
         _half_error_column.has_value() && _half_position_column.has_value() &&
         _request.earlier_by.empty() && !_request.probe_scalar;
}

std::size_t sirius_physical_vector_join_stream::topk_settle_bytes(std::size_t rows,
                                                                  bool rows_on_device) const
{
  auto const k   = static_cast<std::size_t>(std::max<std::int64_t>(
    1, _right_total_rows > 0 ? std::min<std::int64_t>(_request.k, _right_total_rows) : _request.k));
  auto const row = static_cast<std::size_t>(_request.dim) * sizeof(float);
  // A settle piece's corpus and probe rows (128 MiB of each) and its pairs' arrays, as
  // read_exact_on() allocates them; the accumulators, and the answer and the materialize stage's
  // gather of them, as estimate_for_rows() counts [n x k] blocks; the block's rows where they are
  // on the device.
  auto const piece_rows  = std::max<std::size_t>(1, (std::size_t{128} << 20) / row);
  auto const piece_pairs = std::max(piece_rows, std::size_t{1} << 20);
  auto const settle = 2 * piece_rows * row +
                      piece_pairs * (sizeof(std::int32_t) + sizeof(std::int64_t) + sizeof(float));
  return settle + (std::size_t{1} << 20) + rows * k * (sizeof(std::int64_t) + sizeof(float)) * 5 +
         (rows_on_device ? rows * row : 0);
}

bool topk_settle_beside_planned(std::int64_t blocks_beside,
                                std::int64_t blocks_alone,
                                double table_bytes,
                                double host_free_bytes)
{
  if (blocks_beside < 2) { return false; }
  if (blocks_beside <= blocks_alone) { return true; }
  return table_bytes > host_free_bytes && blocks_beside <= 2 * blocks_alone;
}

std::size_t sirius_physical_vector_join_stream::topk_settle_held(std::size_t rows,
                                                                 bool rows_on_device) const
{
  auto const k   = static_cast<std::size_t>(std::max<std::int64_t>(
    1, _right_total_rows > 0 ? std::min<std::int64_t>(_request.k, _right_total_rows) : _request.k));
  auto const row = static_cast<std::size_t>(_request.dim) * sizeof(float);
  // The accumulators, one [n x k] block of distances and neighbours, and the rows where on the
  // device.
  return rows * k * (sizeof(std::int64_t) + sizeof(float)) + (rows_on_device ? rows * row : 0);
}

bool sirius_physical_vector_join_stream::settle_beside_next_walk(
  vector_join_stream_input const& input,
  ::cucascade::memory::memory_space& space,
  rmm::cuda_stream_view stream,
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
    reservation = space.make_reservation_upto(std::max(need, walk_room));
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
  swap.room   = settle.stream_reservation > settle.stream_allocated
                  ? settle.stream_reservation - settle.stream_allocated
                  : 0;
  swap.beside = true;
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

std::unique_ptr<operator_data> sirius_physical_vector_join_stream::execute(
  const operator_data& input_data, ::cuda::stream_ref stream_ref)
{
  auto const* join_in = dynamic_cast<const vector_join_stream_input*>(&input_data);
  if (join_in == nullptr || !join_in->block() || join_in->pair_step() ||
      join_in->get_gpu_memory_space() == nullptr) {
    return execute_task(input_data, stream_ref);
  }
  auto& space = *join_in->get_gpu_memory_space();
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
  } catch (rmm::out_of_memory const&) {
    if (tl_block_cut_in_task) { throw; }
    vss::audit_device_accounting(
      "out of memory", static_cast<long long>(*join_in->block()), space, stream_ref);
    note_block_out_of_memory(
      *join_in, admitted, space, stream_ref, std::exchange(tl_probe_split_read_failed, false));
    throw;
  }
}

void sirius_physical_vector_join_stream::cut_block_short_of_room(
  vector_join_stream_input const& input, char const* why)
{
  auto const b = *input.block();
  std::lock_guard<std::mutex> lg(_op_mutex);
  if (b >= _blocks.size() || block_cut_refusal_locked(b) != nullptr) { return; }
  if (_sirius_ctx != nullptr) {
    _sirius_ctx->record_vector_join_block_event(
      duckdb::SiriusContext::vector_join_block_event::admission_cut);
  }
  auto const rows = _blocks[b].rows;
  cut_block_locked(b, input, why);
  tl_block_cut_in_task = true;
  throw rmm::out_of_memory(
    std::format("probe block {} of {} rows does not fit the device {}: cut before it read a chunk",
                b,
                rows,
                why));
}

namespace {

/// What the device accounting may be off by and a reservation still count as all the device.
std::size_t whole_device_slack(std::size_t max)
{ return std::max<std::size_t>(std::size_t{64} << 20, max / 100); }

}  // namespace

sirius_physical_vector_join_stream::block_admission sirius_physical_vector_join_stream::admit_block(
  vector_join_stream_input const& input,
  ::cucascade::memory::memory_space& space,
  ::cuda::stream_ref stream)
{
  auto const b = *input.block();
  vss::audit_device_accounting("task start", static_cast<long long>(b), space, stream);
  block_admission a;
  std::int64_t rows = 0;
  {
    std::lock_guard<std::mutex> lg(_op_mutex);
    if (_init_error || b >= _blocks.size()) { return a; }
    rows                       = _blocks[b].rows;
    _blocks[b].read_ahead_held = false;
  }
  if (_sirius_ctx != nullptr) {
    _sirius_ctx->record_vector_join_block_event(
      duckdb::SiriusContext::vector_join_block_event::attempt);
  }
  a.need           = estimate_for_rows(static_cast<std::size_t>(rows));
  auto const acct  = vss::read_device_accounting(space, stream);
  a.reservation    = acct.stream_reservation;
  a.outside        = acct.outside;
  a.others         = acct.reserved > a.reservation ? acct.reserved - a.reservation : 0;
  auto const slack = whole_device_slack(acct.max);
  // SIRIUS_VSS_TEST_BLOCK_NOT_WHOLE=1 (tests only): no attempt counts as holding the device.
  auto const* not_whole = std::getenv("SIRIUS_VSS_TEST_BLOCK_NOT_WHOLE");
  a.whole_device        = (not_whole == nullptr || std::string_view{not_whole} != "1") &&
                          a.others <= slack && a.reservation + a.outside + slack >= acct.max;
  // The most the block could be given is the device less what no reservation covers; the engine
  // moved what it could before it gave up.
  auto const most = acct.max > a.outside ? acct.max - a.outside : 0;
  // SIRIUS_VSS_TEST_ADMIT_ROWS=<rows> (tests only): a block of more rows is taken not to fit.
  auto const* test_rows = std::getenv("SIRIUS_VSS_TEST_ADMIT_ROWS");
  bool const too_many   = test_rows != nullptr && rows > std::atoll(test_rows);
  if (!too_many && a.need <= std::max(most, a.reservation)) { return a; }
  std::lock_guard<std::mutex> lg(_op_mutex);
  if (auto const* why = block_cut_refusal_locked(b); why != nullptr) {
    // The model is a bound, not the peak: a block that cannot be cut runs, and fails only if the
    // device turns out not to hold it.
    SIRIUS_LOG_WARN(
      "[sirius_physical_vector_join_stream] probe block {} of {} rows is modeled to need {} bytes, "
      "more than the {} the device could give it, and {}: it runs as it is",
      b,
      rows,
      a.need,
      most,
      why);
    return a;
  }
  if (_sirius_ctx != nullptr) {
    _sirius_ctx->record_vector_join_block_event(
      duckdb::SiriusContext::vector_join_block_event::admission_cut);
  }
  cut_block_locked(b, input, "at admission");
  throw rmm::out_of_memory(std::format(
    "probe block {} of {} rows is modeled to need {} bytes, more than the {} the device could give "
    "it: cut before it read a row",
    b,
    rows,
    a.need,
    most));
}

char const* sirius_physical_vector_join_stream::block_cut_refusal_locked(std::size_t b) const
{
  constexpr std::int64_t kFewestRowsCut = std::int64_t{1} << 10;
  auto const* v = std::getenv("SIRIUS_VSS_BLOCK_OOM_CUT");
  // Pair tasks plan per-block state over the blocks as first cut, and only an admission cap makes
  // a finished task ask for the next one.
  char const* const why = v != nullptr && std::string_view{v} == "0" ? "SIRIUS_VSS_BLOCK_OOM_CUT=0"
                          : _pair_schedule        ? "pair tasks' blocks cannot be cut"
                          : !_admission->capped() ? "this join's blocks cannot be cut"
                          : _blocks[b].rows < 2 * kFewestRowsCut ? kTooFewRowsToCut
                          : _blocks.size() == _blocks.capacity() ? kCutAsOftenAsItMay
                                                                 : nullptr;
  if (why != nullptr || _pair_once == nullptr) { return why; }
  // A pair-once block delivers to the rows of the blocks after it as it runs, and the done-sets
  // that keep a retry from delivering twice name blocks. So only a block that has delivered
  // nothing, with no later block started, can become two.
  auto const& po = *_pair_once;
  bool const delivered =
    po.blocks_finished != b || (b == 0 && (po.allocated || !po.pieces_done.empty())) ||
    std::any_of(po.reverse_done.begin(), po.reverse_done.end(), [b](auto const& done) {
      return done.first == b;
    });
  if (delivered) { return "pair-once blocks cannot be cut once they have run"; }
  if (_next_left != b + 1) {
    return "pair-once blocks cannot be cut once a later block has started";
  }
  if (b == 0) {
    // The rows past the first block keep their routes on the host: a smaller first block adds some.
    auto const keep = _blocks[0].rows - _blocks[0].rows / 2;
    if (pair_once_host_check(_right_total_rows - keep).refusal != nullptr) {
      return "pair-once state for a smaller first block passes its host limit";
    }
  }
  return nullptr;
}

void sirius_physical_vector_join_stream::cut_block_locked(std::size_t b,
                                                          vector_join_stream_input const& input,
                                                          char const* why)
{
  auto& block     = _blocks[b];
  auto const rows = block.rows;
  auto const keep = rows - rows / 2;
  probe_block first, rest;
  std::int64_t at = 0;
  for (auto const& piece : block.pieces) {
    auto const n = piece.end - piece.begin;
    if (at >= keep) {
      rest.pieces.push_back(piece);
    } else if (at + n <= keep) {
      first.pieces.push_back(piece);
    } else {
      auto const mid = piece.begin + (keep - at);
      first.pieces.push_back(probe_piece{piece.chunk, piece.begin, mid});
      rest.pieces.push_back(probe_piece{piece.chunk, mid, piece.end});
    }
    at += n;
  }
  first.rows          = keep;
  rest.rows           = rows - keep;
  block               = std::move(first);
  std::size_t rest_at = _blocks.size();
  if (_pair_once != nullptr) {
    // Pair-once blocks run in row order: the rest goes next, and later blocks move up one.
    rest_at = b + 1;
    _blocks.insert(_blocks.begin() + static_cast<std::ptrdiff_t>(rest_at), std::move(rest));
    _pair_once->block_start.insert(
      _pair_once->block_start.begin() + static_cast<std::ptrdiff_t>(rest_at),
      _pair_once->block_start[b] + keep);
  } else {
    _blocks.push_back(std::move(rest));
  }
  input.set_estimated_bytes(estimate_for_rows(static_cast<std::size_t>(keep)));
  SIRIUS_LOG_WARN(
    "[sirius_physical_vector_join_stream] probe block {} of {} rows cut {}: it is retried with its "
    "first {} rows, and the other {} become block {}",
    b,
    rows,
    why,
    keep,
    rows - keep,
    rest_at);
  if (std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
    std::fprintf(stderr,
                 "[vecjoin-phase] probe block %zu of %lld rows cut %s: %lld rows, block %zu takes "
                 "the other %lld\n",
                 b,
                 static_cast<long long>(rows),
                 why,
                 static_cast<long long>(keep),
                 rest_at,
                 static_cast<long long>(rows - keep));
  }
}

void sirius_physical_vector_join_stream::note_block_out_of_memory(
  vector_join_stream_input const& input,
  block_admission const& admitted,
  ::cucascade::memory::memory_space& space,
  ::cuda::stream_ref stream,
  bool split_read)
{
  using event     = duckdb::SiriusContext::vector_join_block_event;
  auto const note = [this](event e) {
    if (_sirius_ctx != nullptr) { _sirius_ctx->record_vector_join_block_event(e); }
  };
  auto const b = *input.block();
  // The attempt's own allocations went back as it unwound; its reservation is still held.
  auto const acct = vss::read_device_accounting(space, stream);
  std::lock_guard<std::mutex> lg(_op_mutex);
  if (b >= _blocks.size()) { return; }
  auto& block     = _blocks[b];
  bool const held = std::exchange(block.read_ahead_held, false);
  ++block.ooms;
  // No rows go back more than this many times as they are: each retry follows a different count
  // of failures at these rows, from one to this.
  constexpr int kMostRetries = 3;
  // Reading ahead only uses room the block's steps do not need, but memory others took since may
  // have left them short: an attempt that held chunks read ahead is retried without them once.
  if (held && !block.read_ahead_off && block.ooms <= kMostRetries) {
    block.read_ahead_off = true;
    note(event::ordinary_retry);
    note(event::read_ahead_retry);
    SIRIUS_LOG_WARN(
      "[sirius_physical_vector_join_stream] probe block {} of {} rows ran out of device memory "
      "holding corpus chunks read ahead: it is retried without reading ahead",
      b,
      block.rows);
    return;
  }
  auto const slack = whole_device_slack(acct.max);
  auto const others =
    acct.reserved > admitted.reservation ? acct.reserved - admitted.reservation : 0;
  // Less than the device could give it, or another task took some while it ran: the engine's
  // retry asks for more, short of the third failure at these rows.
  if ((!admitted.whole_device || others > slack) && block.ooms < kMostRetries) {
    note(event::ordinary_retry);
    return;
  }
  // A split of a probe read from its table is read whole whatever the block's size, and a block
  // with its rows on the host holds nothing else while it reads one: once it has failed holding all
  // the device it could be given, a cut changes nothing. Retried as it is once, for memory that
  // others may let go.
  if (split_read) {
    if (!block.identical_retry && block.ooms <= kMostRetries) {
      block.identical_retry = true;
      note(event::identical_retry);
      SIRIUS_LOG_WARN(
        "[sirius_physical_vector_join_stream] probe block {} ran out of device memory reading a "
        "split of the probe table ({} bytes outside any reservation): it is retried as it is once",
        b,
        acct.outside);
      return;
    }
    note(event::failure);
    throw std::runtime_error(std::format(
      "[sirius_physical_vector_join_stream] probe block {} of {} rows ran out of device memory {} "
      "times reading a split of the probe table, which takes about {} bytes on the device to "
      "decode, holding a reservation of {} bytes of the device's {} ({} outside any reservation). "
      "A smaller block reads the same splits, so it is not cut: free device memory, or set "
      "SIRIUS_VSS_PROBE_DIRECT=0 to park the probe instead.",
      b,
      block.rows,
      block.ooms,
      _probe_read_bytes,
      admitted.reservation,
      acct.max,
      acct.outside));
  }
  note(event::whole_device_failure);
  auto const rows = block.rows;
  auto const* why = block_cut_refusal_locked(b);
  // Memory no reservation covers grew while it ran: what took it may let go. A block that cannot be
  // cut is retried as it is once whatever the cause (a fragmented pool, a library's workspace),
  // since failing it ends the query.
  bool const grew = acct.outside > admitted.outside + slack;
  if ((grew || why != nullptr) && !block.identical_retry && block.ooms <= kMostRetries) {
    block.identical_retry = true;
    note(event::identical_retry);
    SIRIUS_LOG_WARN(
      "[sirius_physical_vector_join_stream] probe block {} of {} rows ran out of device memory "
      "{} times at its size, the last holding {} bytes, with {} bytes outside any reservation "
      "({} when it started): it is retried as it is once",
      b,
      rows,
      block.ooms,
      admitted.reservation,
      acct.outside,
      admitted.outside);
    return;
  }
  if (why == nullptr) {
    note(event::failure_cut);
    cut_block_locked(b, input, "after running out of memory with all the device it could hold");
    return;
  }
  note(event::failure);
  auto const what = std::format(
    "[sirius_physical_vector_join_stream] probe block {} of {} rows ran out of device memory {} "
    "times at that size, the last holding {} bytes of the device's {} ({} outside any "
    "reservation), and {}.",
    b,
    rows,
    block.ooms,
    admitted.reservation,
    acct.max,
    acct.outside,
    why);
  if (why == kTooFewRowsToCut) {
    throw std::runtime_error(what +
                             " The device cannot hold even a block this small: join with a "
                             "smaller k, or on a device with more free memory.");
  }
  throw std::runtime_error(
    std::format("{} Set SIRIUS_VSS_PROBE_BLOCK_ROWS to fewer rows (e.g. {}) so that a block fits.",
                what,
                std::max<std::int64_t>(rows / 2, 1)));
}

std::unique_ptr<operator_data> sirius_physical_vector_join_stream::execute_task(
  const operator_data& input_data, ::cuda::stream_ref stream_ref)
{
  // First, so it also covers what this task frees on the way out.
  vector_join_debug_wall_time const task_wall_time{"stream task"};
  rmm::cuda_stream_view stream{stream_ref};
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
  if (join_in->block()) { start_probe_prefetch(*join_in->block() + 1, *mem_space); }
  account.rows = st.n_left;
  // An empty probe batch joins to nothing; the search libraries refuse a zero-row query matrix.
  if (st.n_left == 0) { return task.empty_answer(); }
  task.refuse_what_cannot_run();
  if (_request.search_mode == vss::vector_join_search_mode::index) { return task.index_answer(); }
  task.prepare_answer();
  // The clustered path replaces the whole-corpus fold below. It is a separate branch rather
  // than a predicate inside it because the two iterate different things: the exhaustive fold
  // walks corpus chunks, while this walks (probe run x neighbouring cluster) pairs.
  if (_centroids != nullptr) {
    clustered_search search{task};
    search.run();
  } else {
    task.search_corpus();
  }
  vss::audit_device_accounting("search end", audit_block, *mem_space, stream_ref);
  auto answer = task.shape_answer();
  if (st.swap.beside && _sirius_ctx != nullptr) {
    stream.synchronize();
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
    stream.synchronize();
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
      (st.probe_rows_on_host ? std::size_t{0}
                             : static_cast<std::size_t>(rows) *
                                 static_cast<std::size_t>(_request.dim) * sizeof(float));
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

//===----------------------------------------------------------------------===//
// Memory estimation
//===----------------------------------------------------------------------===//
std::size_t sirius_physical_vector_join_stream::per_left_batch_estimate(std::size_t left_idx,
                                                                        bool with_routing) const
{
  auto const n_left = _probe->chunk_rows(left_idx);
  // No reservation holds an output past a column's row limit: refuse here, once, instead of
  // through every out-of-memory retry of the task.
  auto const k_join =
    _right_total_rows > 0 ? std::min<std::int64_t>(_request.k, _right_total_rows) : _request.k;
  vss::column_size(static_cast<std::int64_t>(n_left) * k_join, "vector join output");
  return estimate_for_rows(n_left, with_routing);
}

std::size_t sirius_physical_vector_join_stream::host_pair_budget() const
{
  if (auto const* v = std::getenv("SIRIUS_VSS_PAIRS_TO_HOST_BUDGET"); v != nullptr) {
    return static_cast<std::size_t>(std::strtoull(v, nullptr, 10));
  }
  if (_sirius_ctx == nullptr) { return 0; }
  auto const hosts =
    _sirius_ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
  if (hosts.empty()) { return 0; }
  // Half the pool's size is all this join may hold beside the pool, so a block's rows there, as
  // many as may be in flight, come out of it first.
  std::size_t rows_held = 0;
  if (block_rows_on_host()) {
    rows_held = static_cast<std::size_t>(_widest_block_rows) *
                static_cast<std::size_t>(_request.dim) * sizeof(float) * scanned_block_tasks();
  }
  auto const half = hosts.front()->get_max_memory() / 2;
  return half > rows_held ? half - rows_held : 0;
}

bool sirius_physical_vector_join_stream::scanned_search_reads_half(
  const vss::vector_join_request& request, std::int64_t n_clusters)
{
  auto const* bounded = std::getenv("SIRIUS_VSS_BOUND_GEMM");
  return (std::min<std::int64_t>(request.n_probes, n_clusters) > 1 ||
          request.mode == vss::vector_join_mode::threshold) &&
         request.earlier_by.empty() && gemm_search_enabled() && scan_bounded_enabled() &&
         (bounded == nullptr || std::strcmp(bounded, "0") != 0) &&
         vss::bound_filter_f16_supports(request.dim);
}

void sirius_physical_vector_join_stream::read_exact_chunk(std::size_t chunk,
                                                          float* out,
                                                          rmm::cuda_stream_view stream,
                                                          rmm::device_async_resource_ref mr)
{
  auto const dim   = static_cast<std::size_t>(_request.dim);
  auto const first = static_cast<std::size_t>(_chunk_row_base.at(chunk));
  auto const rows  = _corpus->chunk_rows(chunk);
  if (_half_row_source.size() < first + rows) {
    throw std::logic_error(
      "[sirius_physical_vector_join_stream] corpus rows without a place for their FP32 copy");
  }
  // Rows read from the table, then from the side, each in place order, and where each one goes.
  std::vector<std::pair<std::int64_t, std::size_t>> table, side;
  for (std::size_t r = 0; r < rows; ++r) {
    auto const place = _half_row_source[first + r];
    if (_half_table != nullptr && vss::table_rows::is_table_locator(place)) {
      table.emplace_back(vss::table_rows::rowid_of(place), r);
    } else {
      side.emplace_back(place, r);
    }
  }
  std::vector<float> read;
  if (!table.empty()) {
    std::sort(table.begin(), table.end());
    std::vector<std::int64_t> rowids(table.size());
    for (std::size_t t = 0; t < table.size(); ++t) {
      rowids[t] = table[t].first;
    }
    read.resize(table.size() * dim);
    _half_table->read(rowids, read.data());
    for (std::size_t t = 0; t < table.size(); ++t) {
      std::memcpy(out + table[t].second * dim, read.data() + t * dim, dim * sizeof(float));
    }
  }
  if (!side.empty()) {
    if (!_exact_rows) {
      throw std::logic_error(
        "[sirius_physical_vector_join_stream] no FP32 rows were kept beside the corpus");
    }
    std::sort(side.begin(), side.end());
    std::vector<vector_chunk_source::chunk_row> refs(side.size());
    for (std::size_t t = 0; t < side.size(); ++t) {
      auto const number = static_cast<std::size_t>(side[t].first >> 32);
      if (number >= _half_side_chunk.size() || _half_side_chunk[number] < 0) {
        throw std::runtime_error(
          "[sirius_physical_vector_join_stream] a corpus row points at a batch of FP32 rows that "
          "was never stored");
      }
      refs[t] = {static_cast<std::size_t>(_half_side_chunk[number]),
                 side[t].first & std::int64_t{0xffffffff}};
    }
    read.resize(side.size() * dim);
    _exact_rows->read_rows(0, refs, read.data(), stream, mr);
    for (std::size_t t = 0; t < side.size(); ++t) {
      std::memcpy(out + side[t].second * dim, read.data() + t * dim, dim * sizeof(float));
    }
  }
}

bool sirius_physical_vector_join_stream::probe_direct_enabled()
{
  auto const* v = std::getenv("SIRIUS_VSS_PROBE_DIRECT");
  return v == nullptr || std::string_view{v} != "0";
}

bool sirius_physical_vector_join_stream::block_rows_on_host() const
{
  auto const* off = std::getenv("SIRIUS_VSS_BLOCK_ROWS_ON_HOST");
  if (off != nullptr && std::string_view{off} == "0") { return false; }
  auto const* bounded = std::getenv("SIRIUS_VSS_BOUND_GEMM");
  return _lists == nullptr && _centroids != nullptr && _request.metric == "l2" &&
         _request.mode != vss::vector_join_mode::threshold && _request.earlier_by.empty() &&
         _request.n_probes > 1 && gemm_search_enabled() && scan_bounded_enabled() &&
         (bounded == nullptr || std::strcmp(bounded, "0") != 0) &&
         vss::bound_filter_f16_supports(_request.dim);
}

std::size_t sirius_physical_vector_join_stream::estimate_for_rows(std::size_t n_left,
                                                                  bool with_routing,
                                                                  bool planning_a_block) const
{
  if (_request.search_mode == vss::vector_join_search_mode::index) {
    return index_join_estimate(n_left);
  }
  // Live at once: the accumulator, one batch's partial, and the stacked pair the
  // merge reads (2x), plus the merge output. Six [n_left x k] blocks covers it, with
  // the same 1 MiB floor the split design used. Notably independent of the right
  // batch count -- the split design's merge stage scaled with it.
  auto const k     = static_cast<std::size_t>(std::max<std::int64_t>(
    _right_total_rows > 0 ? std::min<std::int64_t>(_request.k, _right_total_rows) : _request.k, 1));
  auto const block = n_left * k * (sizeof(std::int64_t) + sizeof(float));

  // cuVS tiles the pairwise distances against a bounded internal workspace, so its
  // scratch does not scale with the search shape -- the two figures recorded on the
  // split path (~35 MB L2, ~209 MB cosine, both at 50k x 50k) are workspace sizes, not
  // a function of n. Modelled as a metric-dependent constant on that basis. Leaving it
  // out entirely is what let tasks reserve far less than they used; these figures are
  // observations from one shape, so treat them as a floor to refine, not a derivation.
  auto const cuvs_scratch =
    (_request.metric == "cosine") ? (std::size_t{220} << 20) : (std::size_t{40} << 20);

  // A streamed corpus also holds the staged chunk itself; it is drawn from this task's
  // budget, so it has to be reserved here too.
  std::size_t staged_chunk = 0;
  if (_corpus && _corpus->is_streaming()) {
    // The chunk searched and the next, staged behind it, and the reads queued after that, all drawn
    // from the task's reservation.
    auto const depth = chunk_read_ahead_on() ? chunk_read_ahead_depth() : 0;
    staged_chunk     = _max_chunk_bytes * (2 + (depth >= 2 ? depth : 0));
  }
  // A streamed probe side holds its chunk for the whole task, so it is live alongside the
  // corpus chunk rather than instead of it. A probe block holds its rows joined into one matrix,
  // after the chunks they were cut from are dropped.
  // A block with its rows on the host holds none of this while it searches: the chunks it was cut
  // from are gone before the search starts. It holds a slice of rows for the re-score instead.
  bool const rows_on_host = (planning_a_block || _planned_blocks > 0) && block_rows_on_host();
  if (rows_on_host) {
    staged_chunk += std::size_t{256} << 20;
  } else {
    if (_probe && _probe->is_streaming()) { staged_chunk += _max_probe_chunk_bytes; }
    if (_planned_blocks > 0) {
      staged_chunk += n_left * static_cast<std::size_t>(_request.dim) * sizeof(float);
    }
  }

  // The GEMM-ranked search holds its score tile, the prepared corpus chunk ([rows x d+pad]) and
  // the prepared probe chunk at once, and a threshold search its edge buffer (1M edges to start).
  // Left out, a task under a small pool reserved a fraction of what it used, ran out mid-fold
  // and was restarted from its first chunk, over and over.
  std::size_t gemm_scratch = 0;
  if (gemm_search_enabled()) {
    auto const row_bytes       = static_cast<std::size_t>(_request.dim + 4) * sizeof(float);
    std::size_t max_chunk_rows = 0;
    for (std::size_t i = 0; _corpus && i < _corpus->num_chunks(); ++i) {
      max_chunk_rows = std::max(max_chunk_rows, _corpus->chunk_rows(i));
    }
    // A clustered search over a scanned corpus prepares one slice's probes at a time, a small part
    // of a block (1,024-d, k 10, p32: measured peak ~1.7 GB + 10 KB a probe row).
    auto const prepared_probe_rows =
      _centroids != nullptr && _lists == nullptr ? std::min(n_left, max_chunk_rows) : n_left;
    gemm_scratch =
      vss::gemm_search_tile_bytes() + max_chunk_rows * row_bytes + prepared_probe_rows * row_bytes;
    if (_request.mode == vss::vector_join_mode::threshold) {
      gemm_scratch += (std::size_t{1} << 20) * (2 * sizeof(std::int64_t) + sizeof(float));
    }
  }

  // Clustered search: each probe row's routing edges (~45 B an edge across assignment and the
  // sort that orders them), and on the bounded paths the candidate buffer and its flush.
  std::size_t routed        = 0;
  bool const half_intervals = _half_error_column.has_value();
  bool const pin_rescore    = _lists != nullptr && _lists->exact_pin;
  if (with_routing && _centroids != nullptr) {
    auto const probes = static_cast<std::size_t>(std::max<std::int64_t>(_request.n_probes, 1));
    // Sorting them takes more, but on the host rows' path before the FP16 copy is made. There the
    // rows are routed a piece at a time into one list of cluster ids: a piece's neighbours come
    // back as an id and a distance an edge, then narrowed, which outweighs the rest with many
    // probes.
    auto const piece = std::min<std::size_t>(n_left, static_cast<std::size_t>(kRoutedPieceRows));
    routed =
      rows_on_host
        ? std::max(n_left * probes * sizeof(std::int64_t),
                   n_left * probes * sizeof(std::int32_t) +
                     piece * probes * (sizeof(std::int64_t) + sizeof(float) + sizeof(std::int32_t)))
        : n_left * probes * 45;
    // A scanned corpus searched like FLOAT16 lists also holds the probe rounded to half and each
    // staged chunk's half copy and norms.
    // A radius join takes that search only over a corpus stored in half precision.
    bool const scan_bounded =
      _lists == nullptr && _request.metric == "l2" &&
      (_request.mode == vss::vector_join_mode::threshold ? half_intervals : probes > 1) &&
      scan_bounded_enabled();
    if (_lists != nullptr || scan_bounded) {
      auto const capacity = std::max<std::size_t>(std::size_t{1} << 22, 4 * n_left * k);
      // A flush works on up to a full buffer; over half-rounded rows a radius join's flush also
      // holds each pair's verdict and the in and open pairs taken out.
      routed +=
        capacity * 16 +
        (_request.mode == vss::vector_join_mode::threshold
           ? n_left * k * 32 +
               (half_intervals ? std::min<std::size_t>(capacity, kHalfRadiusFlushPiece) * 41 : 0)
           : flush_scratch(static_cast<std::int64_t>(capacity),
                           static_cast<std::int64_t>(n_left),
                           static_cast<std::int64_t>(k),
                           half_intervals,
                           pin_rescore));
    }
    if (scan_bounded) {
      std::size_t max_chunk_rows = 0;
      for (std::size_t i = 0; _corpus && i < _corpus->num_chunks(); ++i) {
        max_chunk_rows = std::max(max_chunk_rows, _corpus->chunk_rows(i));
      }
      auto const half_row = static_cast<std::size_t>(_request.dim) * sizeof(std::uint16_t);
      routed +=
        max_chunk_rows * (half_row + sizeof(float)) + n_left * (half_row + 4 * sizeof(float));
      if (_prefix_rotation && half_intervals) {
        // The two-stage filter, as in scanned_block_estimate().
        auto const d = static_cast<std::size_t>(_request.dim);
        auto const w = static_cast<std::size_t>(_prefix_rotation->prefix());
        routed += (n_left + max_chunk_rows) * (w * sizeof(std::uint16_t) + 3 * sizeof(float)) +
                  (w + 1) * d * 8 + 8192 * (d + w) * 8 +
                  static_cast<std::size_t>(vss::f16_prefix_filter::kScratch) * 16;
      }
    }
  }

  // Pair-once (pair_once_state) adds, per task, the reverse direction's candidate buffer and the
  // merge's sort space over it, the reverse rows' answers, bounds and edges, the block rows a
  // re-score gathers, and a routing piece with the GEMM's prepared copy of it.
  std::size_t pair_once = 0;
  if (_pair_once_decided ? _pair_once != nullptr
                         : pair_once_shape_refusal() == nullptr &&
                             pair_once_host_check(_right_total_rows).refusal == nullptr) {
    std::size_t max_chunk_rows = 0;
    for (std::size_t i = 0; _corpus && i < _corpus->num_chunks(); ++i) {
      max_chunk_rows = std::max(max_chunk_rows, _corpus->chunk_rows(i));
    }
    auto const probes     = static_cast<std::size_t>(std::max<std::int64_t>(_request.n_probes, 1));
    auto const candidates = std::size_t{1} << 24;
    auto const row        = static_cast<std::size_t>(_request.dim) * sizeof(float);
    auto const reverse_rows = std::max<std::size_t>(max_chunk_rows, std::size_t{1} << 17);
    pair_once = candidates * 16 +
                flush_scratch(static_cast<std::int64_t>(candidates),
                              static_cast<std::int64_t>(reverse_rows),
                              static_cast<std::int64_t>(k),
                              half_intervals,
                              pin_rescore) +
                reverse_rows * (k * 12 + 16 + probes * 8) + (std::size_t{256} << 20) +
                (std::size_t{1} << 17) * (2 * row + static_cast<std::size_t>(_request.dim) * 2 +
                                          static_cast<std::size_t>(_request.dim + 4) * 4) +
                (std::size_t{256} << 20) +
                (std::size_t{1} << 16) * (2 * row + static_cast<std::size_t>(_request.dim) * 2) +
                (half_intervals && !_route_column ? max_chunk_rows * row : 0);
  }

  if (rows_on_host && scanned_model_applies()) { return scanned_block_estimate(n_left, k).total(); }
  return (block * 6) + std::max(cuvs_scratch, gemm_scratch) + staged_chunk + routed + pair_once +
         (std::size_t{1} << 20);
}

bool sirius_physical_vector_join_stream::scanned_model_applies() const
{
  return block_rows_on_host() && _centroids != nullptr && _lists == nullptr &&
         _request.mode != vss::vector_join_mode::threshold && _request.metric == "l2" &&
         _request.n_probes > 1 && scan_bounded_enabled();
}

std::size_t sirius_physical_vector_join_stream::probe_load_bytes(std::int64_t rows,
                                                                 bool on_device) const
{
  if (_probe_splits == nullptr) { return 0; }
  // One split's read at a time under the block's reservation (reads beside it run only in room
  // outside every reservation); rows kept on the device are copied out of each into the block's
  // matrix, allocated first.
  return _probe_read_bytes +
         (on_device ? static_cast<std::size_t>(rows) * static_cast<std::size_t>(_request.dim) *
                        sizeof(float)
                    : 0);
}

sirius_physical_vector_join_stream::block_bytes
sirius_physical_vector_join_stream::scanned_block_estimate(std::size_t n_left, std::size_t k) const
{
  auto const dim    = static_cast<std::size_t>(_request.dim);
  auto const probes = static_cast<std::size_t>(std::max<std::int64_t>(_request.n_probes, 1));
  auto const n_clusters =
    _centroids != nullptr ? static_cast<std::size_t>(_centroids->size()) : std::size_t{0};
  std::size_t max_chunk_rows = 0;
  for (std::size_t i = 0; _corpus && i < _corpus->num_chunks(); ++i) {
    max_chunk_rows = std::max(max_chunk_rows, _corpus->chunk_rows(i));
  }
  auto const f32_row  = dim * sizeof(float);
  auto const prep_row = (dim + 4) * sizeof(float);
  auto const tile     = vss::gemm_search_tile_bytes();
  auto const piece    = std::min<std::size_t>(n_left, static_cast<std::size_t>(kRoutedPieceRows));
  bool const half_intervals = _half_error_column.has_value();
  block_bytes b;
  // Routing, before the search state exists: each row's cluster ids, and a piece of rows brought
  // over from the host with the GEMM's prepared copy of it, its score tile and its neighbours (an
  // id, a distance and the narrowed id an edge, and as much again for the selection's scratch:
  // measured 1.5 GiB for 37,500 rows routed to 1,000 of 1,024 clusters); then the ids keyed by
  // cluster and sorted, two buffers of keys beside them.
  auto const per_piece_edge = 2 * (sizeof(std::int64_t) + sizeof(float) + sizeof(std::int32_t));
  // The ranking's own buffers for a piece (vss::gemm_nearest_ids), and under cosine the unit
  // copies of the piece and of the centroids it ranks them against.
  auto const ranking_scratch = [&](std::size_t rows) {
    return vss::gemm_nearest_ids_scratch_bytes(static_cast<std::int64_t>(rows),
                                               static_cast<std::int64_t>(n_clusters),
                                               static_cast<std::int64_t>(dim),
                                               static_cast<std::int64_t>(probes)) +
           (_request.metric == "cosine" ? (rows + n_clusters) * f32_row : 0);
  };
  b.routing = std::max(n_left * probes * sizeof(std::int32_t) + ranking_scratch(piece) +
                         piece * (f32_row + prep_row + probes * per_piece_edge) +
                         std::min(tile, piece * n_clusters * sizeof(float)) + n_clusters * prep_row,
                       n_left * probes * (sizeof(std::int32_t) + 2 * sizeof(std::uint64_t)));
  // Held through the search: the answer (distance and id a neighbour), the probe rounded to half
  // with its norms and rounding errors, the routed edges, and each row's bound and limits.
  b.rows              = n_left * k * (sizeof(float) + sizeof(std::int64_t)) +
                        n_left * (dim * sizeof(std::uint16_t) + 4 * sizeof(float)) +
                        n_left * probes * sizeof(std::int64_t) + n_left * 4 * sizeof(float);
  auto const capacity = std::max<std::size_t>(std::size_t{1} << 22, 4 * n_left * k);
  b.candidates        = capacity * 16;
  // The chunk searched and the next one, staged behind it. The reads queued past those
  // (read_further()) take only room left over beside a flush of a full buffer, so they are not
  // budgeted. A half-stored chunk is staged as its halves and their FP32 widening (chunk_bytes()).
  b.staged = _max_chunk_bytes * 2;
  // The probe rows a ranked slice gathers: the nearest-cluster sweep and the first-met search over
  // host rows rank kFirstMetPieceRows at a time (rank_on_host_rows(), bound_first_met()).
  auto const gathered = std::min(n_left, static_cast<std::size_t>(kFirstMetPieceRows));
  b.gather            = gathered * f32_row;
  // Per chunk, one after another: a ranked piece's GEMM (its score tile, the prepared corpus slice
  // and probe rows, its k neighbours a row), or a flush with the host rows' re-score slice. A
  // chunk not stored in half is rounded to half for the filter, with its norms.
  auto const answer_row = k * (sizeof(float) + sizeof(std::int64_t));
  b.chunk_prep          = tile + max_chunk_rows * prep_row;
  auto const ranked     = b.chunk_prep + gathered * (prep_row + answer_row);
  auto const flush  = flush_scratch(static_cast<std::int64_t>(capacity),
                                    static_cast<std::int64_t>(n_left),
                                    static_cast<std::int64_t>(k),
                                    half_intervals,
                                    false) +
                      (std::size_t{256} << 20);
  auto chunk_half = max_chunk_rows * (dim * sizeof(std::uint16_t) + 4);
  if (_prefix_rotation && half_intervals) {
    // The two-stage filter: the probe's projections, their norms, errors and limits, the basis
    // and the FP64 pieces projecting rows, and the scratch (counted as held); each chunk's
    // projections and their norms.
    auto const w = static_cast<std::size_t>(_prefix_rotation->prefix());
    b.rows += n_left * (w * sizeof(std::uint16_t) + 3 * sizeof(float)) + (w + 1) * dim * 8 +
              8192 * (dim + w) * 8;
    b.candidates += static_cast<std::size_t>(vss::f16_prefix_filter::kScratch) * 16 + 64;
    chunk_half += max_chunk_rows * (w * sizeof(std::uint16_t) + sizeof(float));
  }
  b.chunk_half          = chunk_half;
  b.transient           = std::max(ranked, flush) + chunk_half;
  if (_pair_once_decided ? _pair_once != nullptr
                         : pair_once_shape_refusal() == nullptr &&
                             pair_once_host_check(_right_total_rows).refusal == nullptr) {
    // Pair-once's reverse direction, per chunk: the chunk's rows past the block as probes with
    // their answers, bounds and edges into the block, its own candidate buffer, a routing piece
    // (as above), and their first bounds or the reverse flush.
    constexpr std::size_t kReverseCandidates = std::size_t{1} << 24;
    auto const reverse_rows = std::max<std::size_t>(max_chunk_rows, std::size_t{1} << 17);
    // The first block also holds the routing piece it gathers the later rows into, across chunks.
    b.pair_once = kReverseCandidates * 16 +
                  reverse_rows * (answer_row + 4 * sizeof(float) + probes * sizeof(std::int64_t)) +
                  static_cast<std::size_t>(kRoutedPieceRows) * f32_row;
    // Over a corpus stored in half precision beside its FP32 rows the first block stages a
    // chunk's FP32 rows to route them.
    if (half_intervals && !_route_column) { b.pair_once += max_chunk_rows * f32_row; }
    auto const reverse_piece = static_cast<std::size_t>(kRoutedPieceRows);
    auto const reverse_routing = ranking_scratch(reverse_piece) +
                                 reverse_piece * (f32_row + prep_row + probes * per_piece_edge) +
                                 std::min(tile, reverse_piece * n_clusters * sizeof(float)) +
                                 n_clusters * prep_row;
    auto const reverse_flush = flush_scratch(static_cast<std::int64_t>(kReverseCandidates),
                                             static_cast<std::int64_t>(reverse_rows),
                                             static_cast<std::int64_t>(k),
                                             half_intervals,
                                             false) +
                               (std::size_t{256} << 20);
    // Their first bounds rank a piece of them against a cluster's run of the block, prepared.
    auto const first_bounds =
      (std::size_t{1} << 16) * (2 * f32_row + dim * sizeof(std::uint16_t) + answer_row) + tile +
      max_chunk_rows * prep_row;
    // The first block routes the later blocks' rows a piece at a time while it joins them in
    // reverse, so a routing piece may be held through a reverse flush; the chunk's half copy is
    // read by both.
    b.transient =
      std::max(b.transient, reverse_routing + std::max(reverse_flush, first_bounds) + chunk_half);
  }
  // Shaping the answer, after the search state is gone: the answer and its copies.
  b.shaping = 6 * n_left * k * (sizeof(float) + sizeof(std::int64_t));
  b.load = probe_load_bytes(static_cast<std::int64_t>(n_left), false);
  return b;
}

std::size_t sirius_physical_vector_join_stream::no_history_peak_memory_estimate(
  const input_stats& stats) const
{
  // As in the split design, cuVS's on-demand search scratch is not modelled here.
  return std::max<std::size_t>(stats.bytes, std::size_t{1} << 20);
}

std::string_view sirius_physical_vector_join_stream::input_port_for(
  sirius_physical_operator const& producer) const
{
  if (producer.type == SiriusPhysicalOperatorType::CONCAT) {
    // Children follow the probe-then-corpus order, and a side read from its pin has no child.
    bool const probe_is_first = _request.probe_from_scan && !_request.probe_shares_build;
    return probe_is_first && children[0].get() == &producer ? "default" : "build";
  }
  if (producer.type == SiriusPhysicalOperatorType::PASSTHROUGH_SINK) {
    return producer.Cast<sirius_physical_passthrough_sink>().union_port_label();
  }
  // Only the corpus is ever sorted on its way in (by cluster, when it is labelled as scanned).
  if (producer.type == SiriusPhysicalOperatorType::MERGE_SORT) { return "build"; }
  return sirius_physical_operator::input_port_for(producer);
}

std::string sirius_physical_vector_join_stream::params_to_string() const
{
  return _request.left.table + "(" + _request.left.column + ") x " + _request.right.table + "(" +
         _request.right.column + ") metric=" + _request.metric +
         " k=" + std::to_string(_request.k) +
         " mode=" + std::to_string(static_cast<int>(_request.mode)) +
         (_request.best_only ? " keep=best" : "") +
         (_request.earlier_by.empty()
            ? ""
            : (_request.key_differs ? " other_by=" : " earlier_by=") +
                (_request.key_is_rowid ? std::string("rowid") : _request.earlier_by)) +
         " streaming";
}

}  // namespace sirius::op
