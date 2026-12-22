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
#include "memory/device_transfer.hpp"
#include "memory/sirius_memory_reservation_manager.hpp"
#include "op/scan/duckdb_native_gpu_ingestible.hpp"
#include "op/scan/sirius_gpu_scan_operator.hpp"
#include "op/sirius_physical_concat.hpp"
#include "op/sirius_physical_partition_consumer_operator.hpp"
#include "op/sirius_physical_passthrough_sink.hpp"
#include "op/vector_join_candidate_buffer.hpp"
#include "op/vector_join_chunk_sources.hpp"
#include "op/vector_join_chunk_walk.hpp"
#include "op/vector_join_pair_settler.hpp"
#include "op/vector_join_probe_codes.hpp"
#include "op/vector_join_search_plan.hpp"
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
#include "vss/raft_handles.hpp"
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
#include <future>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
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

/// Share of the host pool host lists may fill and still be read from memory: where the host's
/// downgrade monitor stops by default.
constexpr double kListsHostShare = 0.8;

/// Share of the host pool the probe rows of the blocks in flight may plan for. Below the 80 % at
/// which the host's downgrade monitor stops by default, so they do not spill themselves.
constexpr double kBlockRowsHostShare = 0.6;

/// A block of carried routes reads the FP32 rows its settles need from the table and keeps them
/// (settle_row_cache); top-k needs about as many as the block's own rows. So the blocks in flight
/// plan their rows and those caches on equal shares of the host pool, together at the 80 % the
/// downgrade monitor stops at.
constexpr double kCarriedBlockRowsHostShare = 0.4;
constexpr double kSettleCacheHostShare      = 0.4;

/// A pair task's threshold pairs found no room in the host pool, which takes them outside any
/// reservation. Thrown in place of the pool's out-of-memory, which the engine would take for the
/// device's and retry the same task at the same size.
struct pair_host_shortfall : std::runtime_error {
  using std::runtime_error::runtime_error;
};

/// SIRIUS_VSS_PAIR_HOST_BOUND=0 turns the bound off: the host pool's out-of-memory goes to the
/// engine as it is.
bool pair_host_bound_enabled()
{
  static bool const on = [] {
    auto const* v = std::getenv("SIRIUS_VSS_PAIR_HOST_BOUND");
    return v == nullptr || std::string_view{v} != "0";
  }();
  return on;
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
  explicit sync_stream_on_exit(::cuda::stream_ref stream) : _stream(stream) {}
  sync_stream_on_exit(sync_stream_on_exit const&)            = delete;
  sync_stream_on_exit& operator=(sync_stream_on_exit const&) = delete;
  ~sync_stream_on_exit() { std::ignore = cudaStreamSynchronize(_stream.get()); }

 private:
  ::cuda::stream_ref _stream;
};

/// Waits for the stream as a scope ends by a throw, before the buffers declared ahead of it go.
class sync_stream_on_throw {
 public:
  explicit sync_stream_on_throw(::cuda::stream_ref stream) : _stream(stream) {}
  sync_stream_on_throw(sync_stream_on_throw const&)            = delete;
  sync_stream_on_throw& operator=(sync_stream_on_throw const&) = delete;
  ~sync_stream_on_throw()
  {
    if (std::uncaught_exceptions() > _exceptions_at_start) {
      std::ignore = cudaStreamSynchronize(_stream.get());
    }
  }

 private:
  ::cuda::stream_ref _stream;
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
{
  return static_cast<admission_ticket*>(ticket.get());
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

/// A block task's vector_join_account as it runs: the stage the task thread is in, and the
/// filter kernels' events until their stream has been synchronized past them.
class block_account {
 public:
  explicit block_account(::cuda::stream_ref stream) : _stream(stream)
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
    cudaEventRecord(from, _stream.get());
    launch();
    auto const to = event();
    cudaEventRecord(to, _stream.get());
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

  [[nodiscard]] ::cuda::stream_ref stream() const { return _stream; }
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

  ::cuda::stream_ref _stream;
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
        cudaStreamSynchronize(_account->stream().get()) == cudaSuccess) {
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

using vss::raise_to;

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
    auto const held = *current > cache ? *current - cache : 0;
    avail           = std::min(avail, *limit > held ? *limit - held : 0);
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

}  // namespace

char const* vector_join_account::name(int s)
{
  static constexpr std::array<char const*, n_stages> names{"probe_load",
                                                           "routing",
                                                           "setup",
                                                           "first_bound",
                                                           "chunk_wait",
                                                           "chunk_stage",
                                                           "filter",
                                                           "rescore_trim",
                                                           "merge",
                                                           "pairs_to_host",
                                                           "rev_route",
                                                           "rev_first",
                                                           "rev_filter",
                                                           "rev_merge",
                                                           "finish",
                                                           "results",
                                                           "other"};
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

  // Both sides go behind the same seam. The probe side is not assumed to be the small one: both
  // sides are large in, for example, recommender candidate generation. One task already handles
  // one probe chunk, so the probe streams the way the corpus is staged: stage the chunk this task
  // owns, search the whole corpus against it, release.
  // A self-join over a corpus labelled and sorted as it was scanned: the sort's batches come in the
  // order they finished, not in their labels' order, and a probe block is a run of consecutive
  // chunks. So the snapshot is put in the order of each batch's first and then last label before
  // anything reads positions from it, which makes a block a run of consecutive clusters. Any
  // order is a correct corpus order.
  if (_build_side && _request.probe_shares_build && _request.cluster_on_ingest) {
    auto const ordering = std::chrono::steady_clock::now();
    auto const ids      = _build_side->ensure_snapshot(*get_port("build")->repo);
    auto const ends     = materialized_column_ends(
      *_build_side, /*column_index=*/1 + _request.right.output_columns.size());
    if (ends && ends->size() == ids.size()) {
      std::vector<std::size_t> order(ids.size());
      std::iota(order.begin(), order.end(), std::size_t{0});
      std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return (*ends)[a] < (*ends)[b];
      });
      std::vector<std::uint64_t> sorted;
      sorted.reserve(ids.size());
      for (auto const j : order) {
        sorted.push_back(ids[j]);
      }
      _build_side->reorder_snapshot(std::move(sorted));
    }
    if (std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
      std::fprintf(
        stderr,
        "[vecjoin-phase] corpus batches put in label order: %zu batches in %.3f s\n",
        ids.size(),
        std::chrono::duration<double>(std::chrono::steady_clock::now() - ordering).count());
    }
  }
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
      auto splits            = _probe_splits->sorted();
      auto const not_one_run = check_deferred_splits(splits, *scan, _probe->num_chunks());
      _probe_read_bytes      = 0;
      for (auto const& split : splits) {
        _probe_read_bytes = std::max(_probe_read_bytes, split_read_bytes(split, _request.dim));
      }
      ::cucascade::shared_data_repository* repo = nullptr;
      if (_sirius_ctx != nullptr && get_pipeline() != nullptr) {
        if (auto manager =
              _sirius_ctx->get_data_repository_manager(get_pipeline()->get_query_id())) {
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
                 ::cuda::stream_ref stream,
                 rmm::device_async_resource_ref mr) {
            fp32_rows().read_chunk(chunk, _corpus->chunk_rows(chunk), out, stream, mr);
          });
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
    throw std::invalid_argument(
      "SIRIUS_VSS_UNCLUSTERED_SECONDS must be a number of seconds, got '" + std::string(v) + "'");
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
  double const evaluations = probe_rows * corpus_rows;
  double const work        = evaluations * static_cast<double>(_request.dim);
  double const rate        = vss::access_path_cost{vss::current_device_scale()}.fp32_gemm / 2.0;
  double const seconds     = work / rate;
  // A single list is the exact join's codes; without it the join runs its own brute-force plan.
  bool const asked_clusters = _request.statement_clusters > 1;
  char what[640];
  std::snprintf(
    what,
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
    SIRIUS_LOG_INFO(
      "[sirius_physical_vector_join_stream] {}; searching its rows by brute force. The "
      "build failed with: {}",
      what,
      why);
    return;
  }
  SIRIUS_LOG_WARN(
    "[sirius_physical_vector_join_stream] {}; searching its rows as scanned. The "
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
  // probe side thin, and fewer, larger tasks run faster. A probe side of more than one chunk is
  // cut into blocks there too, sized to the room beside the lists (below).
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
    auto const slope = static_cast<double>(estimate_for_rows(kB, true, true) - estimate_a) / kA;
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
      // serves the most probe rows, as host lists' blocks do. Only blocks larger than a chunk are
      // worth cutting.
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
  // A block's rows on the host, and a carried-routes block's settle row cache, live in the host
  // pool. With a disk tier all else there can move out of their way, so they plan on shares of its
  // size; without one nothing there can leave, so on shares of what is free now, the rest of which
  // still has to take what the device spills.
  _settle_cache_bytes = 0;
  if (_sirius_ctx != nullptr && (block_rows_on_host() || _route_column)) {
    auto& memory      = _sirius_ctx->get_memory_manager();
    auto const hosts  = memory.get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
    bool const spills = !memory.get_memory_spaces_for_tier(cucascade::memory::Tier::DISK).empty();
    if (!hosts.empty()) {
      auto const room = static_cast<double>(
        spills ? hosts.front()->get_max_memory()
               : std::min(hosts.front()->get_max_memory(), hosts.front()->get_available_memory()));
      auto const share_from_env = [](char const* name, double fallback) {
        auto const* v = std::getenv(name);
        return v != nullptr ? std::clamp(std::atof(v), 0.0, 0.85) : fallback;
      };
      auto const rows_share =
        share_from_env("SIRIUS_VSS_BLOCK_ROWS_HOST_SHARE",
                       _route_column ? kCarriedBlockRowsHostShare : kBlockRowsHostShare);
      auto const cache_share =
        _route_column ? share_from_env("SIRIUS_VSS_SETTLE_CACHE_HOST_SHARE", kSettleCacheHostShare)
                      : 0.0;
      // As many blocks hold their parts at once as walk, and one more that settles beside the next
      // walk.
      auto const live     = static_cast<double>(scanned_block_tasks() + 1);
      _settle_cache_bytes = static_cast<std::size_t>(cache_share * room / live);
      // Never less than the floor of the budget above: a block that then finds no room keeps its
      // rows on the device.
      if (block_rows_on_host()) {
        auto const rows_in_share = [&](std::size_t blocks) {
          auto const per_task = rows_share * room / static_cast<double>(blocks);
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
  auto const blocks_of     = [&](std::int64_t rows) { return (total + rows - 1) / rows; };
  auto const blocks_alone  = blocks_of(block_rows);
  auto const blocks_beside = overlap && overlap_rows > 0 ? blocks_of(overlap_rows) : blocks_alone;
  auto const table_bytes =
    static_cast<double>(_right_total_rows) * static_cast<double>(_request.dim) * sizeof(float);
  auto const host_free = overlap ? static_cast<double>(host_memory_available()) : 0.0;
  if (overlap && overlap_rows > 0 &&
      topk_settle_beside_planned(blocks_beside, blocks_alone, table_bytes, host_free)) {
    block_rows            = std::min(block_rows, overlap_rows);
    _topk_overlap_in_plan = true;
  }
  _blocks =
    planner().cut_probe(block_rows, _probe_splits != nullptr && !_request.probe_shares_build);
  std::int64_t widest = 0;
  for (auto const& block : _blocks) {
    widest = std::max(widest, block.rows);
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
                   "candidates %.2f + staged chunks %.2f + gathered rows %.2f + "
                   "largest step %.2f; shaping %.2f\n",
                   gib(b.routing),
                   gib(b.search()),
                   gib(b.rows),
                   gib(b.candidates),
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
  return planner().pair_block_row_bytes(building);
}

std::size_t sirius_physical_vector_join_stream::pair_task_bytes(std::int64_t gathered_rows) const
{
  return planner().pair_task_bytes(gathered_rows);
}

std::int64_t sirius_physical_vector_join_stream::pair_block_rows()
{
  if (_sirius_ctx == nullptr) { return 0; }
  auto const spaces =
    _sirius_ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
  if (spaces.empty()) { return 0; }
  return planner().pair_block_rows(static_cast<double>(spaces.front()->get_max_memory()));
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
  auto const spares_held = _settle_spares.clear();
  auto& h                = _half_host;
  if (h.log_largest == 0 && h.pinned_peak == 0 && h.ahead_peak == 0) { return; }
  constexpr double mib    = 1048576.0;
  std::size_t layout_held = 0, layout_cap = 0;
  if (_half_table != nullptr) {
    layout_held = _half_table->layout_bytes();
    layout_cap  = _half_table->layout_cap();
  }
  auto const line = std::format(
    "host memory outside the pools: contender log up to {:.1f} MiB a block; spare logs up to {} "
    "({} at the end), {:.1f} MiB at most (SIRIUS_VSS_HALF_LOG_SPARES={}); crowded settle up to "
    "{:.1f} MiB; pinned settle staging {} x {:.1f} MiB and read ahead {} x {:.1f} MiB at most; "
    "table layout cache {:.1f} MiB of a {:.1f} MiB cap",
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
    h.ahead_peak.load(),
    static_cast<double>(h.ahead_each.load()) / mib,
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
  h.ahead_peak        = 0;
}

void sirius_physical_vector_join_stream::on_finalize_operator()
{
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
  vss::free_storage(_layout_key_host);
  vss::free_storage(_probe_row_base);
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
  // Chunks that start below the highest label of the chunks before them, and their rows: chunks
  // come in the order the build finished them, which need not be cluster order (debug only).
  std::int64_t highest_label = -1, chunks_behind = 0, rows_behind = 0;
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
      auto const view = vss::list_column_as_dataset_view(staged_routes.view, _route_probes);
      if (static_cast<std::size_t>(view.extent(0)) != rows) {
        throw std::runtime_error("[sirius_physical_vector_join_stream] corpus batch " +
                                 std::to_string(j) + " does not carry its rows' routing");
      }
      std::vector<float> ids(rows * static_cast<std::size_t>(_route_probes));
      CUDF_CUDA_TRY(cudaMemcpyAsync(ids.data(),
                                    view.data_handle(),
                                    ids.size() * sizeof(float),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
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
    if (labels.front() < highest_label) {
      ++chunks_behind;
      rows_behind += static_cast<std::int64_t>(rows);
    }
    highest_label =
      std::max<std::int64_t>(highest_label, *std::max_element(labels.begin(), labels.end()));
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
  // A corpus of no rows (empty, every row deleted or filtered out) has no labels either; one that
  // has rows must have them.
  if (row_base == 0 && _right_total_rows > 0) {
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
  if (std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
    std::fprintf(stderr,
                 "[vecjoin-phase] corpus chunk order: %lld of %zu chunks (%lld rows) start below "
                 "a label of a chunk before them\n",
                 static_cast<long long>(chunks_behind),
                 _chunk_cluster_runs.size(),
                 static_cast<long long>(rows_behind));
  }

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
    explicit search_run(host_pair_block_pool& pool) : buffer(pool) {}

    /// The candidate buffer, and the pairs waiting beyond it.
    candidate_buffer buffer;
    std::vector<std::int32_t> host_row_slot;
    /// Pinned, where the re-score gathers host probe rows: their copy to the device then starts
    /// from here instead of going through the driver's own staging a piece at a time.
    struct pinned_rows {
      float* data{nullptr};
      pinned_rows()                              = default;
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
      pinned_stage()                               = default;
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
      void sent(::cuda::stream_ref stream)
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

    // The running bound's schedule.
    std::int64_t running_piece{0};
    std::int64_t since_merge{0};

    /// The contender log, over a corpus whose staged rows are half-rounded
    /// (search_plan::half_intervals).
    vss::contender_log log;
    std::int64_t half_radius_off_walk{0};
    /// With search_plan::half_probe, each probe row's rounding error |q - half(q)|.
    std::vector<float> half_probe_error;
    /// A radius join's candidates over half-rounded rows, those in by their interval alone, and
    /// of the open ones (half_logged) those the settle kept.
    std::int64_t half_radius_candidates{0};
    std::int64_t half_radius_in{0};
    std::int64_t half_radius_kept{0};
    std::int64_t half_radius_settles{0};
    double half_radius_seconds{0};
    std::optional<rmm::device_uvector<float>> half_cap_dev;
    /// What the settles read (read_exact_on()); its seconds also count the walk's reads of FP32
    /// rows by id (search_fp32_rows()).
    settle_reads reads;
    /// The two-stage filter's projections of probe rows and chunks (time, synchronized), and the
    /// chunks it left to one stage for a projection outside half's range.
    double prefix_seconds{0};
    std::int64_t prefix_chunks_one_stage{0};
    // SIRIUS_VSS_HALF_TIMES=1 (measurement only): where the contender log and the settle spend.
    double ht_merge{0}, ht_log_select{0}, ht_log_copy{0}, ht_log_prune{0}, ht_log_crowded{0};
    double ht_classify{0}, ht_final{0};
    std::int64_t ht_flushes{0}, ht_log_kept{0};

    // What the search did.
    std::int64_t scanned_pairs{0};
    std::int64_t bounded_emitted{0};
    std::int64_t bounded_merges{0};
    std::int64_t bounded_launches{0};
    /// Slices ranked by the plain FP32 search (search_plan::ranked_metric), apart from a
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

    /// The search's form, decided as the block is prepared and read as it was left from then on
    /// (clustered_search::plan).
    search_plan plan;

    // Routing: each probe row's clusters, and the corpus chunks they need.
    std::vector<std::int32_t> nearest_cluster;
    std::optional<vss::sorted_edges> routed;
    std::int64_t const* routed_rows{nullptr};
    std::int64_t max_routed{0};
    std::int64_t max_nearest{0};
    std::vector<std::size_t> needed_chunks;
    std::vector<std::size_t> nearest_chunks;

    // The rows the search reads, as the metric wants them.
    std::optional<rmm::device_uvector<float>> unit_probe;
    vss::dataset_matrix_view search_queries;

    /// The probe in the filters' codes, each row's bound and the limits made from them.
    probe_codes probe;
    /// The row norms the searches read: the lists' own, or probe.ip_row_zero_sq.
    void const* list_norms{nullptr};

    /// With search_plan::first_met, per cluster, the (chunk, run) whose rows set the bound for the
    /// rows the cluster leads, as first_met_key() packs them; -1 for a cluster with no run large
    /// enough.
    std::vector<std::int64_t> first_met_at;
    /// FLOAT16 lists the bounded search does not answer: their chunks staged from the FP32 rows.
    std::optional<cluster_lists_chunk_source> exact_lists_corpus;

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

  /// A radius join's open pairs over half-rounded rows (search_run::log) that a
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
             ::cuda::stream_ref task_stream)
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
    vss::use_thread_handles(res, mr, "a join task");
    // A pair task finds its block's rows loaded.
    n_left = state.n_left;
    if (pair_step != nullptr) { pair_at = *pair_step; }
  }

  void account_with(block_account* account) { acct = account; }
  void bound_pairs_from_start(bool on) { bound_pairs = on; }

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
            append_s +=
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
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
  bool load_pieces_concurrently(std::size_t first_piece,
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
    auto const block_allocated_before =
      report && gpu != nullptr ? gpu->get_allocated_bytes(::cuda::stream_ref{stream.get()})
                               : std::size_t{0};
    bool const per_thread = manager::gpu_allocation_tracking_scope(*mem_space) !=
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
  void room_for_rows_on_device()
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
  void record_load_peak()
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
    // executor, which would spend seconds before failing. The routing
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
    // of the device would move answers that fit, which costs a copy each way.
    if (auto const* env = std::getenv("SIRIUS_VSS_RADIUS_FLUSH_PAIRS")) {
      flush_pairs = std::max<std::int64_t>(1, std::atoll(env));
    } else if (bound_pairs && host_space != nullptr) {
      flush_is_bound = true;
      // Unbounded, a pair task asks whether to stop only between groups of runs, which can close
      // into more pairs than the device holds, each piece past that going to the host until the
      // task returns. Bounded, it asks after every part of a run of at most this many candidates
      // and settles at most this many open pairs at once, so between two checks it holds at most
      // three times as many pairs of 16 bytes: over the block tasks at once, three sixteenths of
      // the smaller of the two spaces, but never under 2^20 pairs a task.
      flush_pairs =
        std::max<std::int64_t>(std::int64_t{1} << 20,
                               static_cast<std::int64_t>(std::min(host_space->get_max_memory(),
                                                                  mem_space->get_max_memory()) /
                                                         16 / 16 / scanned_block_tasks()));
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
      if (!_request.key_differs && !_op._layout_key_host.empty()) {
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
    auto const stage_on = staging_stream ? ::cuda::stream_ref{staging_stream->value()} : stream;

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
  {
    return pair_at.call_rows > 0 ? pair_at.call_rows : pair_call_rows(dim);
  }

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
    // The bound taken once a pair task found the host short only adds to the device's rule.
    if (flush_pairs && (!bound_pairs || found.held > *flush_pairs)) {
      return found.held > *flush_pairs;
    }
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

  /// The bound a pair task takes once one found the host pool short only ends it sooner
  /// (holds_enough_to_stop()): it moves no pairs to the host that the device's rule would not.
  [[nodiscard]] bool must_flush()
  {
    if (flush_pairs && !flush_is_bound) { return found.held > *flush_pairs; }
    if (found.held < (std::int64_t{1} << 20)) { return false; }
    auto const held_bytes = static_cast<std::size_t>(found.held) * 16;
    // A pair task's flush first splits its pairs by probe chunk (pairs_by_probe_chunk()): a copy
    // of them and each pair's chunk beside the pairs, so it needs twice what they hold.
    auto const flush_room = pair_step != nullptr ? 2 * held_bytes : held_bytes;
    return flush_room + next_search_room > mem_space->get_available_memory(stream);
  }

  void flush_radius()
  {
    if (found.left.empty()) { return; }
    if (pair_step != nullptr) {
      for (auto& [chunk, table] : pairs_by_probe_chunk()) {
        auto piece =
          sirius::make_data_batch(std::move(table), *mem_space, stream, _op.batch_telemetry());
        try {
          piece->to_mutable().convert_to<cucascade::host_data_representation>(
            sirius::converter_registry::get(), host_space, stream);
        } catch (std::bad_alloc const& e) {
          if (!pair_host_bound_enabled()) { throw; }
          throw pair_host_shortfall(e.what());
        }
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
    if (host_space != nullptr && !count_only && (!may_stop || (flush_pairs && !flush_is_bound)) &&
        must_flush()) {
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
      found.left.push_back(std::make_unique<cudf::column>(
        std::move(kept.rows), cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED), 0));
      found.neighbors.push_back(std::make_unique<cudf::column>(
        std::move(kept.ids), cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED), 0));
      found.distances.push_back(std::make_unique<cudf::column>(
        std::move(kept.distances), cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED), 0));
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
    found.left.push_back(std::make_unique<cudf::column>(
      std::move(best.rows), cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED), 0));
    found.neighbors.push_back(std::make_unique<cudf::column>(
      std::move(best.ids), cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED), 0));
    found.distances.push_back(std::make_unique<cudf::column>(
      std::move(best.distances), cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED), 0));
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
  ::cuda::stream_ref stream;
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
  /// Set for a pair task once a pair task of the join found the host pool short.
  bool bound_pairs{false};
  /// flush_pairs holds that bound, not SIRIUS_VSS_RADIUS_FLUSH_PAIRS.
  bool flush_is_bound{false};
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
  ~clustered_search()
  {
    if (block != nullptr && walk.queued() != 0 &&
        std::uncaught_exceptions() > exceptions_at_start) {
      block->read_ahead_held = true;
    }
  }

  /// A pair task over a block already prepared, its walk its own.
  clustered_search(block_task const& task, block_state::search_run& own)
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

  void run()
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

  /// A build task's part: everything a pair task reads, written here and never after.
  void prepare_for_pairs()
  {
    prepare();
    begin_sweep(plan.any_bounded ? 1 : 0);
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
      _op._sirius_ctx->record_vector_join_prune(
        static_cast<std::uint64_t>(w.scanned_pairs), 0, 0, 0);
    }
    return stopped_at;
  }

 private:
  using bounded_slice = vss::bound_slice;

  static constexpr std::size_t kFlushMargin     = std::size_t{1} << 28;
  static constexpr std::int64_t kBackPiecePairs = std::int64_t{1} << 23;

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
    if (_op._corpus->is_streaming() && !building_for_pairs) { walk.stage_on_own_stream(); }
    plan_search();
    phase("search planned");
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
    if (_op._route_probes != plan.n_probes) {
      throw std::logic_error("[sirius_physical_vector_join_stream] the rows carry routing for " +
                             std::to_string(_op._route_probes) + " probes, the join probes " +
                             std::to_string(plan.n_probes));
    }
    auto const rows = block_corpus_rows();
    std::vector<std::int32_t> host(static_cast<std::size_t>(n_left * plan.n_probes));
    for (std::size_t r = 0; r < rows.size(); ++r) {
      auto const from = static_cast<std::size_t>(rows[r] * plan.n_probes);
      for (std::int64_t p = 0; p < plan.n_probes; ++p) {
        host[r * static_cast<std::size_t>(plan.n_probes) + static_cast<std::size_t>(p)] =
          _op._carried_route16.empty()
            ? _op._carried_route32[from + static_cast<std::size_t>(p)]
            : static_cast<std::int32_t>(_op._carried_route16[from + static_cast<std::size_t>(p)]);
      }
    }
    rmm::device_uvector<std::int32_t> out(host.size(), stream, mr);
    // From a pageable vector, so the copy has completed when the call returns.
    CUDF_CUDA_TRY(cudaMemcpyAsync(out.data(),
                                  host.data(),
                                  host.size() * sizeof(std::int32_t),
                                  cudaMemcpyHostToDevice,
                                  stream.get()));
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
    s.plan.unit_cosine = _lists != nullptr && _lists->unit_rows;
    if (plan.unit_cosine && _request.metric != "cosine") {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] cluster lists built with metric => 'cosine' hold "
        "unit rows and answer only cosine joins; rebuild them without it for an " +
        _request.metric + " join");
    }
    s.plan.n_probes = std::clamp<std::int64_t>(_request.n_probes, 1, _op._n_clusters);
    // Every cluster probed is the exact join through lists. A cosine join over rows as they are
    // (not unit rows) then ranks as the exhaustive fold does: the probe and each chunk normalized
    // in FP32, L2 from the differences between them, halved at the end, and a radius join keeps a
    // pair by the exact search's rule, |q^ - x^|^2 by the copy path within 2 eps. Below every
    // cluster such rows rank by the GEMM's 1 - q.x / (|q| |x|), which near eps can keep or drop a
    // pair the rule decides the other way. No coded search takes such rows, so only FP32 slices
    // are affected: FLOAT16 lists stage theirs from the kept FP32 rows (exact_lists_corpus).
    s.plan.direct_cosine =
      !plan.unit_cosine && _request.metric == "cosine" && plan.n_probes >= _op._n_clusters;
    if (plan.unit_cosine || plan.direct_cosine) { st.radius_scale = 0.5f; }
    s.plan.search_metric = plan.unit_cosine ? cuvs::distance::DistanceType::L2Expanded : metric;
    s.plan.search_radius = plan.unit_cosine || plan.direct_cosine ? 2.f * radius_eps : radius_eps;
    if (plan.unit_cosine || plan.direct_cosine) {
      s.unit_probe.emplace(static_cast<std::size_t>(n_left * dim), stream, mr);
      vss::normalize_rows(st.queries.data_handle(), n_left, dim, s.unit_probe->data(), stream);
    }
    s.search_queries =
      plan.unit_cosine || plan.direct_cosine
        ? raft::make_device_matrix_view<const float, int64_t>(s.unit_probe->data(), n_left, dim)
        : st.queries;

    // Rows that a plain FP32 search ranks (FP32 lists, or rows the coded searches below do not
    // take) rank as the exhaustive fold's do, L2 from the differences, whatever the probe count:
    // |q|^2 + |x|^2 - 2 q.x rounds by about 2^-24 (|q|^2 + |x|^2), which cancels a distance small
    // against the norms. The coded searches keep their own FP32 re-score.
    s.plan.ranked_metric = [&] {
      if (plan.direct_cosine) { return cuvs::distance::DistanceType::L2Unexpanded; }
      if (plan.search_metric == cuvs::distance::DistanceType::L2Expanded) {
        return cuvs::distance::DistanceType::L2Unexpanded;
      }
      if (plan.search_metric == cuvs::distance::DistanceType::L2SqrtExpanded) {
        return cuvs::distance::DistanceType::L2SqrtUnexpanded;
      }
      return plan.search_metric;
    }();

    // Each probe row picks its own n_probes nearest centroids, the way an IVF index routes a
    // query. Routing a whole probe cluster through its centroid's nearest centroids kept a
    // run contiguous, but a row at the edge of its cluster has its neighbours next door, and
    // that cost about 3x the probes at equal recall. Contiguity comes back below by sorting
    // the (row, cluster) edges by cluster instead.
    auto const n_edges = n_left * plan.n_probes;  // row-major [n_left x n_probes]
    // Routing prepares a copy of the rows it is given, so a block on the device is routed a piece
    // at a time too: in one call a 7.1M-row block at 1,024-d asked for its own 27 GiB again.
    auto edge_clusters = [&] {
      if (_op._route_column) { return carried_routing(); }
      if (!st.probe_rows_on_host && n_left <= kRoutedPieceRows) {
        return vss::nearest_centroid_ids(
          res, st.queries, _op._centroids->view(), dim, plan.n_probes, metric, stream, mr);
      }
      rmm::device_uvector<std::int32_t> all(
        static_cast<std::size_t>(vss::column_size(n_edges, "vector join routing")), stream, mr);
      auto const route = [&](float const* rows, std::int64_t at, std::int64_t n) {
        auto const part = vss::nearest_centroid_ids(
          res,
          raft::make_device_matrix_view<float const, std::int64_t>(rows, n, dim),
          _op._centroids->view(),
          dim,
          plan.n_probes,
          metric,
          stream,
          mr);
        CUDF_CUDA_TRY(cudaMemcpyAsync(all.data() + at * plan.n_probes,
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
    s.plan.first_met = first_met_rule(edge_clusters);

    // A row whose clusters cannot supply k is refused before a single search is issued, rather
    // than after the merge has silently padded its answer out with misses. A threshold join
    // answers with what lies within its radius, however few, so it needs only one row.
    auto const fewest_rows = radius_join ? std::int64_t{1} : k_join;
    auto edge_keys         = vss::key_routed_edges(
      std::move(edge_clusters), n_left, plan.n_probes, _op._cluster_rows, fewest_rows, stream, mr);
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
                     static_cast<long long>(edges_all),
                     loads.size(),
                     line.c_str(),
                     static_cast<long long>(few_clusters),
                     100.0 * static_cast<double>(few_rows) / static_cast<double>(rows_all),
                     100.0 * static_cast<double>(few_edges) / static_cast<double>(edges_all));
      }
      std::fprintf(
        stderr,
        "[vecjoin-phase] wanted: %lld cluster runs, %lld of %lld corpus rows (%.3f); one "
        "range per chunk would read %lld (%.3f)\n",
        static_cast<long long>(n_wanted),
        static_cast<long long>(want),
        static_cast<long long>(all),
        static_cast<double>(want) / static_cast<double>(all),
        static_cast<long long>(span),
        static_cast<double>(span) / static_cast<double>(all));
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
    exact_source = plan.rescore && _lists != nullptr ? _lists->exact_source() : vss::exact_rows{};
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
    bool const l2 = plan.search_metric == cuvs::distance::DistanceType::L2Expanded ||
                    plan.search_metric == cuvs::distance::DistanceType::L2SqrtExpanded;
    lists_shape lists;
    if (_lists != nullptr) {
      lists.present    = true;
      lists.encoding   = _lists->encoding;
      lists.on_device  = _lists->tier == cucascade::memory::Tier::GPU;
      lists.exact_rows = _lists->has_exact_rows();
      lists.row_sq     = _lists->row_sq != nullptr;
      lists.n_offsets  = _lists->offsets.size();
      lists.n_rows     = _lists->offsets.empty() ? 0 : _lists->offsets.back();
    }
    plan_coded_search(
      s.plan, lists, dim, l2, radius_join, gemm_search_enabled(), bound_gemm_enabled);
    if (plan.int8_search && !plan.codes_int8) {
      // A probe with a non-byte value leaves the search of byte lists to the FP32 rows.
      s.plan.int8_search =
        rows_hold_bytes(s.search_queries.data_handle(), n_left * dim, stream, mr);
    }
    code_probe_int8();

    // Bounded search (plan_int8_bound()). SIRIUS_VSS_SEED=0 turns the seed of sweep 0 off,
    // =force seeds INT8 lists on the device past the partition-size test.
    std::string_view const seed_switch = [] {
      auto const* v = std::getenv("SIRIUS_VSS_SEED");
      return v == nullptr ? std::string_view{} : std::string_view{v};
    }();
    bool const seed_enabled = seed_switch != "0";
    int8_bound_inputs int8_bound;
    int8_bound.dim                    = dim;
    int8_bound.probe_rows             = n_left;
    int8_bound.k                      = k_join;
    int8_bound.radius_join            = radius_join;
    int8_bound.inner_product          = ip;
    int8_bound.cut_by_earlier         = st.earlier_cut != nullptr;
    int8_bound.bound_gemm             = bound_gemm_enabled;
    int8_bound.seed_setting           = std::getenv("SIRIUS_VSS_SEED");
    int8_bound.running_bound_setting  = std::getenv("SIRIUS_VSS_RUNNING_BOUND");
    int8_bound.int8_no_seed_setting   = std::getenv("SIRIUS_VSS_INT8_NO_SEED");
    int8_bound.f16_no_seed_setting    = std::getenv("SIRIUS_VSS_F16_NO_SEED");
    int8_bound.available_device_bytes = [&] { return mem_space->get_available_memory(stream); };
    bool const seedable               = plan_int8_bound(s.plan, lists, int8_bound);
    f16_bound_inputs f16_bound;
    f16_bound.dim           = dim;
    f16_bound.l2            = l2;
    f16_bound.inner_product = ip;
    f16_bound.radius_join   = radius_join;
    bool const half_radius =
      radius_join && _op._half_error_column.has_value() && !keyed && !best_only;
    f16_bound.half_radius      = half_radius;
    f16_bound.cut_by_earlier   = st.earlier_cut != nullptr;
    f16_bound.gemm_search      = gemm_search_enabled();
    f16_bound.bound_gemm       = bound_gemm_enabled;
    f16_bound.scan_bounded     = scan_bounded_enabled();
    f16_bound.chunk_errors     = _op._half_chunk_error;
    auto const f16_shapes      = plan_f16_shapes(plan, lists, f16_bound);
    bool const scan_f16_shape  = f16_shapes.scan;
    bool const f16_lists_shape = f16_shapes.lists;
    // The probe is rounded like the rows, with its rounded norms and its own rounding error. A
    // probe row past half's range (a component of 65520 or more becomes infinite) would make its
    // pairs' filter values infinite or NaN, which no limit admits: its true pairs would be dropped
    // with no error. So the probe rows are held to the rows' own check (kmeans_functions.cpp: a
    // norm under 65504), and a batch with one outside it is searched in FP32 instead: a scanned
    // corpus from its staged FP32 chunks, FLOAT16 lists from their kept FP32 rows.
    bool probe_in_f16_range = true;
    if (!scan_f16_shape) { block_rows_to_device(); }
    if (scan_f16_shape || f16_lists_shape) { probe_in_f16_range = code_probe_f16(); }
    if (probe_in_f16_range && s.probe.half_error && _op._route_column) {
      use_recorded_probe_errors();
    }
    plan_f16_bound(s.plan, f16_shapes, probe_in_f16_range);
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
      if (!plan.scan_f16 && !_op._corpus_exact) {
        throw std::runtime_error(
          "[sirius_physical_vector_join_stream] the corpus was stored in half precision with its "
          "FP32 rows in arrival order beside it (the general mode), which the bounded "
          "half-precision search reads, and this block cannot take that search: a probe or corpus "
          "row lies outside half precision's range. SIRIUS_VSS_HALF_SIDE=0 keeps the FP32 rows in "
          "the corpus batches, which any search can read");
      }
      if (!plan.scan_f16 && _op._route_column) { search_fp32_rows(); }
      // Every corpus row equal to its half copy (each chunk's largest rounding error zero): the
      // half rows are the rows, and the block searches them as a corpus stored in half precision
      // without the intervals, their log or a settle.
      bool const corpus_exact = std::all_of(_op._half_chunk_error.begin(),
                                            _op._half_chunk_error.end(),
                                            [](float e) { return e == 0.f; });
      s.plan.half_intervals   = plan.scan_f16 && !corpus_exact;
      s.plan.fp32_corpus      = !plan.scan_f16;
      if (plan.half_intervals && plan.f16_bounded && !radius_join) { start_prefix_filter(); }
      // The candidates' re-score would bring FP32 probe rows over from the host, a gather and a
      // copy per chunk. It reads the half copies the device already holds instead, as it does
      // for rows that equal them (probe.exact_in_half), and the intervals allow for what those
      // lost as they do for the corpus rows'.
      // A k-NN block whose rows found no host room re-scores the same half copies: a pair the
      // settle does not read then reports the distance it would on the host, zero for a row and
      // itself. A radius join's pair tasks hold their rows on the device and keep the FP32 rows.
      // Probe rows that are half copies (carried_routes()) are re-scored as such wherever they are.
      if (plan.half_intervals && !s.probe.exact_in_half && s.probe.f16.has_value() &&
          (st.probe_rows_on_host || !radius_join || _op._route_column)) {
        s.plan.half_probe = true;
        w.half_probe_error.resize(static_cast<std::size_t>(n_left));
        CUDF_CUDA_TRY(cudaMemcpyAsync(w.half_probe_error.data(),
                                      s.probe.half_error->data(),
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
    if (_lists != nullptr && _lists->encoding == vss::list_encoding::float16 && !plan.f16_bounded) {
      if (!_lists->has_exact_rows()) {
        throw std::runtime_error(
          "[sirius_physical_vector_join_stream] these float16 cluster lists kept no FP32 rows, "
          "which a " +
          _request.metric +
          " join outside the bounded search reads; rebuild the lists with storage => 'float32'");
      }
      s.exact_lists_corpus.emplace(*_lists, /*exact_rows=*/true);
    }
    if (plan.first_met && !plan.scan_f16) {
      // The rows lead with their first-met cluster and the search that reads it that way is off (a
      // probe row outside half's range): any cluster's k-th bounds a row, so the other searches
      // stand, with the room their own first sweep needs. It also keeps the first-met bound to rows
      // in half's range, whose expanded FP32 scores are finite, which that bound relies on.
      s.plan.first_met = false;
      if (routed_queries) {
        routed_queries->resize(
          static_cast<std::size_t>(
            (st.probe_rows_on_host ? std::min(s.max_nearest, kFirstMetPieceRows) : s.max_routed) *
            dim),
          stream);
      }
    }
    s.plan.any_bounded = plan.bounded || plan.f16_bounded;
    plan_rescore(s.plan, radius_join, _request.score_read, best_only, ip);
    keep_from_plan();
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
    s.plan.ranked_sweep0 = false;
    if (plan.f16_bounded && _lists != nullptr && _lists->tier == cucascade::memory::Tier::GPU &&
        _lists->offsets.size() > 2 && plan.running_bound_rows == 0 && !radius_join && !ip &&
        seed_enabled && s.probe.f16) {
      auto const* sw       = std::getenv("SIRIUS_VSS_SWEEP0");
      auto const rule      = rank_sweep0(_lists->offsets,
                                    nearest_edges,
                                    k_join,
                                    dim,
                                    sw,
                                    std::getenv("SIRIUS_VSS_SWEEP0_SLICE_MACS"),
                                    kSweep0RankedSliceMacs);
      s.plan.ranked_sweep0 = rule.ranked;
      if (dbg) {
        std::fprintf(stderr,
                     "[vecjoin-phase] sweep-0 rule: %lld probe rows over %lld nearest slices, "
                     "seed work %.3g MACs a slice (ranked from %.3g, SIRIUS_VSS_SWEEP0=%s): %s\n",
                     static_cast<long long>(n_left),
                     static_cast<long long>(rule.slices),
                     rule.slices > 0 ? rule.seed_macs / static_cast<double>(rule.slices) : 0.0,
                     rule.threshold,
                     sw == nullptr ? "auto" : sw,
                     plan.ranked_sweep0 ? "ranked" : "seed");
      }
    }
    sweep0_inputs sweep0;
    sweep0.radius_join        = radius_join;
    sweep0.inner_product      = ip;
    sweep0.seed_enabled       = seed_enabled;
    sweep0.int8_seedable      = seedable;
    sweep0.f16_gemm_setting   = std::getenv("SIRIUS_VSS_F16_GEMM");
    sweep0.code_bound_setting = std::getenv("SIRIUS_VSS_SWEEP0_CODE_BOUND");
    plan_sweep0(s.plan, lists, sweep0);
    if (plan.f16_sweep0 && !building_for_pairs) {
      routed_f16.emplace(static_cast<std::size_t>(s.max_routed * dim), stream, mr);
      routed_sqf.emplace(static_cast<std::size_t>(s.max_routed), stream, mr);
    }
    if (plan.f16_bounded) {
      // The probe was rounded above, and is within half's range.
      if (ip) {
        // The filter kernels compute |q|^2 + |x|^2 - 2 q.x from the norms they are handed: with
        // zeros on both sides that is -2 q.x, the inner-product distance, exactly.
        s.probe.ip_zero_sq.emplace(static_cast<std::size_t>(n_left), stream, mr);
        CUDF_CUDA_TRY(cudaMemsetAsync(
          s.probe.ip_zero_sq->data(), 0, s.probe.ip_zero_sq->size() * sizeof(float), stream.get()));
        if (_lists != nullptr && !_lists->offsets.empty()) {
          s.probe.ip_row_zero_sq.emplace(
            static_cast<std::size_t>(std::max<std::int64_t>(_lists->offsets.back(), 1)),
            stream,
            mr);
          CUDF_CUDA_TRY(cudaMemsetAsync(s.probe.ip_row_zero_sq->data(),
                                        0,
                                        s.probe.ip_row_zero_sq->size() * sizeof(float),
                                        stream.get()));
        }
      }
    }
    plan_bound_checks(s.plan,
                      radius_join,
                      std::getenv("SIRIUS_VSS_GAP_RESCORE"),
                      std::getenv("SIRIUS_VSS_GAP_RESCORE_STATS"),
                      dbg);
    grouping_inputs grouping;
    grouping.lists           = _lists != nullptr;
    grouping.lists_on_device = _lists != nullptr && _lists->tier == cucascade::memory::Tier::GPU;
    grouping.cutlass_tiles   = plan.f16_bounded && vss::bound_filter_f16_uses_cutlass(dim);
    grouping.group_slice_bytes =
      grouping.cutlass_tiles ? vss::bound_filter_f16_group_slice_bytes() : 0;
    grouping.dim              = dim;
    grouping.m_max_setting    = std::getenv("SIRIUS_VSS_GROUP_M_MAX");
    grouping.work_max_setting = std::getenv("SIRIUS_VSS_GROUP_WORK_MAX");
    plan_grouping(s.plan, grouping);
    plan_host_pairs(
      s.plan, keyed, best_only, st.earlier_cut != nullptr, std::getenv("SIRIUS_VSS_PAIRS_TO_HOST"));
    s.plan.pair_budget = plan.pairs_to_host ? _op.host_pair_budget() : 0;
    if (dbg) {
      std::fprintf(stderr,
                   "[vecjoin-phase] paths: sweep-0 bound from codes %d, pairs to host %d, single "
                   "list without a seed %d\n",
                   static_cast<int>(plan.sweep0_bound_from_codes),
                   static_cast<int>(plan.pairs_to_host),
                   static_cast<int>(plan.hold_codes_pairs));
    }

    w.running_piece = plan.running_bound_rows;

    // Probe blocks are sized to share the device, so only a lone small one keeps chunks.
    bool const small_lone_block = block != nullptr && _op._planned_blocks == 1 &&
                                  _op.estimate_for_rows(static_cast<std::size_t>(block->rows)) <=
                                    mem_space->get_max_memory() / 8;
    plan_chunks(s.plan,
                _lists != nullptr && _lists->tier == cucascade::memory::Tier::HOST,
                radius_join,
                block == nullptr || small_lone_block,
                std::getenv("SIRIUS_VSS_SEED_TIGHTEN"));
    // The per-row norms the searches read (INT32 for byte rows, FP32 for half rows) are copied in
    // behind the rows, so lists on the host keep none of their size on the device.
    // An inner product's filter reads zeros in their place (see probe_filter_sq).
    s.list_norms = _lists == nullptr ? nullptr
                   : s.probe.ip_row_zero_sq
                     ? static_cast<void const*>(s.probe.ip_row_zero_sq->data())
                   : _lists->encoding == vss::list_encoding::float16
                     ? (_lists->row_sq_f32 ? _lists->row_sq_f32->data() : nullptr)
                     : (_lists->row_sq ? _lists->row_sq->data() : nullptr);

    // Sweep 0 of a bounded search only reads each row's nearest cluster, so only the chunks
    // holding one; with few probe rows that is a small part of what sweep 1 reads.
    if (plan.any_bounded) {
      for (auto const j : s.needed_chunks) {
        for (auto const& slice : runs_of(j)) {
          if (nearest_edges[static_cast<std::size_t>(slice.cluster)] > 0) {
            s.nearest_chunks.push_back(j);
            break;
          }
        }
      }
    }
  }

  /// The probe in the lists' codes, with its norms.
  void code_probe_int8()
  {
    if (!plan.int8_search) { return; }
    s.probe.allocate_int8(n_left, dim, stream, mr);
    if (!building_for_pairs) {
      routed_i8.emplace(static_cast<std::size_t>(s.max_routed * dim), stream, mr);
      routed_sq.emplace(static_cast<std::size_t>(s.max_routed), stream, mr);
    }
    std::optional<int8_list_codes> lists;
    if (plan.codes_int8) {
      lists = int8_list_codes{
        vss::code_rotation_ref{_lists->code_rotation ? _lists->code_rotation->data() : nullptr,
                               _lists->code_rotation_structured},
        static_cast<float const*>(_lists->code_offset->data()),
        _lists->code_scale};
    }
    s.probe.code_int8(
      s.search_queries.data_handle(), n_left, dim, lists ? &*lists : nullptr, stream, mr);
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
      w.reads.seconds += read_fp32_rows(part, rows.data());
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
    s.probe.use_recorded_errors(block_corpus_rows(), _op._half_row_error, stream);
  }

  /// What a bound from this block's rows to chunk @p j's half rows allows for: the chunk's largest
  /// rounding error, and the block's own when its rows are half copies too.
  [[nodiscard]] float bound_rounding(std::size_t j) const
  {
    return _op._half_chunk_error[j] + (_op._route_column ? s.probe.half_error_max : 0.f);
  }

  [[nodiscard]] bool code_probe_f16()
  {
    if (s.probe.code_f16(probe_rows_view(), stream, mr)) { return true; }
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
    return false;
  }

  /// The two-stage filter for this block, when the corpus's prefix basis was fitted: the probe
  /// rows' projections, from their FP32 rows. Without a basis, or with a projection outside
  /// half's range, the block filters in one stage.
  void start_prefix_filter()
  {
    s.probe.start_prefix_filter(
      _op._prefix_rotation.get(), probe_rows_view(), res, w.prefix_seconds, stream, mr);
  }

  /// The block's FP32 probe rows, on the device or as host pieces (for_each_host_piece()).
  [[nodiscard]] probe_rows probe_rows_view()
  {
    probe_rows rows;
    rows.n   = n_left;
    rows.dim = dim;
    if (st.probe_rows_on_host) {
      rows.host_pieces = [this](probe_rows::piece_use const& use) { for_each_host_piece(use); };
    } else {
      rows.device = s.search_queries.data_handle();
    }
    return rows;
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
    auto const w_ = s.probe.prefix_filter->width();
    rows_out.emplace(static_cast<std::size_t>(chunk_n * w_), stream, mr);
    sq_out.emplace(static_cast<std::size_t>(chunk_n), stream, mr);
    rmm::device_uvector<unsigned int> maxima(2, stream, mr);
    CUDF_CUDA_TRY(cudaMemsetAsync(maxima.data(), 0, 2 * sizeof(unsigned int), stream.get()));
    vss::prefix_rows_out out;
    out.sq             = sq_out->data();
    out.max_error_bits = maxima.data();
    out.max_sq_bits    = maxima.data() + 1;
    vss::rotate_prefix_rows(*s.probe.prefix_basis,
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
    w.prefix_seconds +=
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!(row_prefix_error < std::numeric_limits<float>::infinity()) ||
        !(row_prefix_norm < 65504.f)) {
      ++w.prefix_chunks_one_stage;
      rows_out.reset();
      sq_out.reset();
      return;
    }
    s.probe.prefix_filter->set_corpus(half_rows, chunk_n, dim, rows_out->data(), sq_out->data());
  }

  void code_limits(float const* bound_rows, float* limit, bool lower)
  {
    if (plan.codes_int8 || plan.f16_bounded) {
      op::code_limits(code_terms(), bound_rows, n_left, limit, lower, stream);
    }
  }

  void refresh_code_limit(float const* bound_rows)
  {
    code_limits(bound_rows, code_limit_data(), false);
    // Stage 1's limit: the same bound over the projections (vss::f16_prefix_filter).
    s.probe.prefix_limits(bound_rows, row_prefix_error, row_prefix_norm, n_left, stream);
  }

  /// The filter limit this search reads. A scanned chunk's limit allows for that chunk's rounding,
  /// so a pair task keeps its own: the block's search state is the build's, read as it left it by
  /// every pair task of the block and by a retry.
  [[nodiscard]] float* code_limit_data()
  {
    if (pair_step == nullptr || !plan.scan_f16) { return s.probe.code_limit->data(); }
    if (!own_code_limit) { own_code_limit.emplace(static_cast<std::size_t>(n_left), stream, mr); }
    return own_code_limit->data();
  }

  // The probe norms the filter kernels read: zeros for an inner product (see above).
  [[nodiscard]] float const* probe_filter_sq()
  {
    return s.probe.ip_zero_sq ? s.probe.ip_zero_sq->data() : s.probe.sqf->data();
  }

  // The terms the filter limit widens by (code_limits), turned around: a code distance as an
  // FP32 bound, exactly as the seeds raise theirs.
  [[nodiscard]] vss::code_bound_terms code_terms()
  {
    if (plan.codes_int8) {
      return s.probe.terms(row_codes{true, _lists->code_error, _lists->code_scale});
    }
    return s.probe.terms(row_codes{false, row_half_error, 1.f, row_norm_max, dim, ip});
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
    w.buffer.keep_within(w.buffer.gap_limit->data(),
                         n_left,
                         k_join,
                         plan.gap_stats_on ? &w.gap_stats : nullptr,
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

  void flush()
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
          found.distances.push_back(
            std::make_unique<cudf::column>(std::move(kept.distances),
                                           cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED),
                                           0));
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
      auto kept = vss::take_within(*w.buffer.candidates,
                                   w.buffer.pending,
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
          found.distances.push_back(
            std::make_unique<cudf::column>(std::move(kept.distances),
                                           cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED),
                                           0));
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
    if (w.log.exact[i] == 1) { return interval_of(w.log.distances[i], 0.f); }
    // Added in FP32, as half_interval_upper() adds them: zero only when both are.
    auto const row    = static_cast<std::size_t>(w.log.rows[i]);
    float const own   = plan.half_probe ? w.half_probe_error[row] : 0.f;
    float const error = _op._half_row_error[static_cast<std::size_t>(w.log.ids[i])] + own;
    return interval_of(w.log.distances[i], error);
  }

  /// Replaces the logged pairs @p pairs' distances to the half-rounded rows by the FP32 distances
  /// to the rows themselves: each distinct corpus row is read once, from wherever its batch is
  /// (vector_chunk_source::read_rows), and scored against the pair's probe row by the kernel every
  /// re-score uses. Reorders @p pairs.

  /// A settle group holds up to this many distinct corpus rows and a piece as many distinct probe
  /// rows (128 MiB of each), and up to settle_piece_pairs() pairs: rows near duplicates of each
  /// other give many pairs over few rows, which would otherwise take a piece each few rows.
  /// SIRIUS_VSS_SETTLE_PIECE_ROWS=n (tests): n, for many groups and pieces.
  [[nodiscard]] std::size_t settle_piece_rows() const
  {
    if (auto const* v = std::getenv("SIRIUS_VSS_SETTLE_PIECE_ROWS");
        v != nullptr && std::atoll(v) > 0) {
      return static_cast<std::size_t>(std::atoll(v));
    }
    return std::max<std::size_t>(
      1, (std::size_t{128} << 20) / (static_cast<std::size_t>(dim) * sizeof(float)));
  }

  /// The pairs' own device arrays (16 bytes a pair) stay at 16 MiB.
  /// SIRIUS_VSS_SETTLE_PIECE_PAIRS=n (tests): n.
  [[nodiscard]] std::size_t settle_piece_pairs() const
  {
    if (auto const* v = std::getenv("SIRIUS_VSS_SETTLE_PIECE_PAIRS");
        v != nullptr && std::atoll(v) > 0) {
      return static_cast<std::size_t>(std::atoll(v));
    }
    return std::max(settle_piece_rows(), std::size_t{1} << 20);
  }

  /// Settling beside the next walk: raises the most the stream has held past what it held at the
  /// swap to what it holds now.
  void note_settle_growth(::cuda::stream_ref on)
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
    read_exact_on(pairs, w.log.vectors(), stream, nullptr);
  }

  /// Where this block's FP32 probe rows are for its settles. A block of carried routes reads them
  /// as corpus rows, on the walk's stream.
  [[nodiscard]] probe_row_source settle_probe()
  {
    probe_row_source probe;
    probe.n       = static_cast<std::size_t>(n_left);
    probe.device  = s.search_queries.data_handle();
    probe.on_host = st.probe_rows_on_host;
    probe.host    = st.host_rows.get();
    if (_op._route_column) {
      if (settle_probe_rows.empty()) { settle_probe_rows = block_corpus_rows(); }
      probe.corpus_ids = &settle_probe_rows;
      probe.read       = [reader = _op.fp32_rows(), on = stream, mr = mr](
                     std::vector<std::int64_t> const& ids, float* out) {
        return reader.read(ids, out, on, mr).seconds;
      };
    }
    return probe;
  }

  /// This block's settle_row_cache, made at its first settle, up to the pool bytes planned for it
  /// with the blocks, in a reservation that grows as rows come. A block whose rows are on the host
  /// planned its rows and its cache together, so room for the cache is made by moving out what the
  /// engine may move; any other block takes only what is free, and leaves the corpus batches on the
  /// host to its walks. Where no room is to be had, the cache keeps no more rows.
  settle_row_cache& row_cache()
  {
    std::lock_guard const made{row_cache_made};
    if (!row_cache_rows) {
      cucascade::memory::fixed_size_host_memory_resource* pool = nullptr;
      std::unique_ptr<cucascade::memory::reservation> room;
      settle_row_cache::grow_room grow;
      auto const cap = _op._settle_cache_bytes;
      if (_op._sirius_ctx != nullptr && cap > 0) {
        auto const hosts = _op._sirius_ctx->get_memory_manager().get_memory_spaces_for_tier(
          cucascade::memory::Tier::HOST);
        if (!hosts.empty()) {
          auto* const host = const_cast<cucascade::memory::memory_space*>(hosts.front());
          pool = host->get_memory_resource_as<cucascade::memory::fixed_size_host_memory_resource>();
          bool const spills =
            _op._sirius_ctx->get_downgrade_executor(host->get_id()).has_disk_tier() &&
            st.probe_rows_on_host;
          auto* const ctx              = _op._sirius_ctx;
          constexpr std::size_t kFirst = std::size_t{256} << 20;
          auto const first             = std::min(cap, kFirst);
          // A failure to make room leaves the cache without one: its rows are read as they come.
          try {
            room = spills ? ctx->get_memory_room().try_reserve(*host, first)
                          : host->make_reservation_or_null(first);
          } catch (std::exception const&) {
            room = nullptr;
          }
          grow = [ctx, host, spills](cucascade::memory::reservation& r, std::size_t bytes) {
            if (r.grow_by(bytes)) { return true; }
            if (!spills) { return false; }
            // The downgrade workers test the predicate concurrently: it grows the reservation
            // once.
            std::mutex m;
            bool grown = false;
            try {
              return ctx->get_memory_room().make_room(*host, [&] {
                std::lock_guard<std::mutex> const lock(m);
                if (!grown) { grown = r.grow_by(bytes); }
                return grown;
              });
            } catch (std::exception const&) {
              std::lock_guard<std::mutex> const lock(m);
              return grown;
            }
          };
        }
      }
      row_cache_rows.emplace(pool,
                             static_cast<std::size_t>(dim),
                             room != nullptr ? cap : 0,
                             std::move(room),
                             std::move(grow),
                             &_op._settle_cache_live);
      report_host_pool(pool);
    }
    return *row_cache_rows;
  }

  /// read_exact() over @p log, on stream @p on; with @p pre, in those buffers instead of buffers
  /// allocated per piece.
  void read_exact_on(std::vector<std::uint32_t>& pairs,
                     vss::log_vectors log,
                     ::cuda::stream_ref on,
                     settle_buffers* pre)
  {
    auto& rows          = log.rows;
    auto& ids           = log.ids;
    auto& dist          = log.distances;
    auto const probe_at = settle_probe();
    // A block that holds its rows' half copies (carried_routes()) reads both its probe rows and
    // its corpus rows from the table by corpus row id; each read row is kept in the block's cache,
    // which every settle of the block uses for both, until it is full.
    auto const settle_start = std::chrono::steady_clock::now();
    struct total_time {
      settle_reads& reads;
      std::chrono::steady_clock::time_point from;
      ~total_time()
      {
        if (half_times()) { reads.total_seconds += since(from); }
      }
    } const timed_total{w.reads, settle_start};
    settle_row_cache* const cache = probe_at.carried() ? &row_cache() : nullptr;
    std::unique_lock<std::mutex> cache_lock;
    if (cache != nullptr) {
      auto const l0 = std::chrono::steady_clock::now();
      cache_lock    = std::unique_lock<std::mutex>{cache->mutex()};
      if (half_times()) { w.reads.lock_seconds += since(l0); }
    }
    // By where the corpus row's FP32 copy is (its corpus row, or its place in the side batches):
    // a row several probe rows ask for is read once, and a batch's rows together.
    auto const reader     = _op.fp32_rows();
    auto const place      = [&](std::uint32_t i) { return reader.place(ids[i]); };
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
      auto const lanes =
        vss::contender_log::parallel() ? vss::contender_log::lanes(keys.size()) : 1;
      std::vector<std::size_t> cut(lanes + 1);
      for (std::size_t t = 0; t <= lanes; ++t) {
        cut[t] = keys.size() * t / lanes;
      }
      auto const at = [&](std::size_t t) {
        return keys.begin() + static_cast<std::ptrdiff_t>(cut[t]);
      };
      vss::run_lanes(lanes, [&](std::size_t t) { std::sort(at(t), at(t + 1), less); });
      for (std::size_t width = 1; width < lanes; width *= 2) {
        vss::run_lanes((lanes + 2 * width - 1) / (2 * width), [&](std::size_t m) {
          auto const lo  = m * 2 * width;
          auto const mid = std::min(lo + width, lanes);
          auto const hi  = std::min(lo + 2 * width, lanes);
          if (mid < hi) { std::inplace_merge(at(lo), at(mid), at(hi), less); }
        });
      }
      for (std::size_t i = 0; i < pairs.size(); ++i) {
        pairs[i] = keys[i].pair;
      }
    }
    if (half_times()) { w.reads.sort_seconds += since(sort_start); }
    auto const row_floats = static_cast<std::size_t>(dim);
    // A group holds up to piece_rows distinct corpus rows and a piece up to as many distinct probe
    // rows (128 MiB of each), and up to piece_pairs pairs: rows near duplicates of each other give
    // many pairs over few rows, which would otherwise take a piece each few rows.
    auto const piece_rows  = settle_piece_rows();
    auto const piece_pairs = settle_piece_pairs();
    std::vector<std::uint32_t> probe_stamp(probe_at.staged() ? probe_at.n : 0, 0);
    std::vector<std::int32_t> slot_of(probe_stamp.size());
    std::uint32_t piece_number = 0;
    // The pairs from @p at of up to piece_rows distinct corpus rows.
    auto const group_size = [&](std::size_t at) {
      std::size_t corpus = 0, p = 0;
      for (; at + p < pairs.size(); ++p) {
        bool const new_corpus = p == 0 || ids[pairs[at + p]] != ids[pairs[at + p - 1]];
        if (new_corpus && corpus == piece_rows) { break; }
        corpus += new_corpus ? 1 : 0;
      }
      return p;
    };
    // The pairs in [from, end) of a piece: up to piece_pairs, and up to piece_rows distinct probe
    // rows when they come from the host, where the group's pairs are by probe row.
    auto const piece_size = [&](std::size_t from, std::size_t end) {
      auto const most = std::min(piece_pairs, end - from);
      if (probe_stamp.empty()) { return most; }
      std::size_t probe = 0, p = 0;
      for (; p < most; ++p) {
        bool const new_probe = p == 0 || rows[pairs[from + p]] != rows[pairs[from + p - 1]];
        if (new_probe && probe == piece_rows) { break; }
        probe += new_probe ? 1 : 0;
      }
      return p;
    };
    // Pinned buffers of piece_rows rows each for the corpus and the probe rows, from the
    // operator's spares; pageable vectors where pinned memory cannot be had.
    auto const pinned_floats = piece_rows * row_floats;
    std::shared_ptr<void> pinned =
      _op._settle_spares.take_pinned(2 * pinned_floats * sizeof(float));
    // Every piece ends in a on sync, so no copy reads the buffers once they go back.
    struct pinned_return {
      sirius_physical_vector_join_stream& op;
      std::shared_ptr<void>& buffer;
      ~pinned_return()
      {
        // As many as probe blocks run at once, at most 4.
        op._settle_spares.give_pinned(buffer, std::min<std::size_t>(4, scanned_block_tasks()));
      }
    } returned{_op, pinned};
    auto* const pinned_rows = static_cast<float*>(pinned.get());
    staging_rows corpus_rows(pinned_rows, pinned_floats);
    staging_rows probe_rows(pinned_rows != nullptr ? pinned_rows + pinned_floats : nullptr,
                            pinned_floats);
    std::vector<float> exact;
    std::vector<std::int32_t> probe_slot, distinct_probe;
    // The probe rows the cache lacks, each read once for all the pairs here, in the order they
    // are stored: the pairs come by corpus row, and a probe row recurs across their pieces. They
    // go to the cache while it takes them, and the rest, up to 4 GiB, to this settle alone; only
    // probe rows past both are read again, piece by piece.
    std::vector<float> local_rows;
    // With the cache: where each probe row of these pairs is held, in the cache or in local_rows,
    // found once here for every piece; null where neither holds it.
    std::vector<float const*> probe_row_at;
    std::vector<float const*> piece_from;
    if (cache != nullptr) {
      auto const m0          = std::chrono::steady_clock::now();
      auto const& corpus_ids = *probe_at.corpus_ids;
      auto const id_of = [&](std::int32_t r) { return corpus_ids[static_cast<std::size_t>(r)]; };
      probe_row_at.assign(probe_at.n, nullptr);
      std::vector<std::uint8_t> listed(probe_at.n, 0);
      std::vector<std::pair<std::int64_t, std::int32_t>> missing_at;
      for (auto const i : pairs) {
        auto const r = static_cast<std::size_t>(rows[i]);
        if (listed[r] != 0) { continue; }
        listed[r] = 1;
        if (auto const* kept = cache->find(id_of(rows[i]))) {
          probe_row_at[r] = kept;
        } else {
          missing_at.emplace_back(reader.place(id_of(rows[i])), rows[i]);
        }
      }
      vss::free_storage(listed);
      std::sort(missing_at.begin(), missing_at.end());
      std::vector<std::int32_t> missing(missing_at.size());
      for (std::size_t m = 0; m < missing_at.size(); ++m) {
        missing[m] = missing_at[m].second;
      }
      vss::free_storage(missing_at);
      auto const local_cap = (std::size_t{4} << 30) / (row_floats * sizeof(float));
      missing.resize(std::min(missing.size(), cache->room_rows() + local_cap));
      std::vector<float> read_rows(std::min(missing.size(), piece_rows) * row_floats);
      std::vector<std::int64_t> part;
      std::vector<std::pair<std::int32_t, std::size_t>> local_of;
      std::vector<float const*> kept;
      nvtx_scoped_range const range{"vj exact read"};
      if (half_times()) { w.reads.first_list_seconds += since(m0); }
      for (std::size_t at = 0; at < missing.size(); at += piece_rows) {
        auto const n = std::min(piece_rows, missing.size() - at);
        part.resize(n);
        for (std::size_t p = 0; p < n; ++p) {
          part[p] = id_of(missing[at + p]);
        }
        auto const q0 = std::chrono::steady_clock::now();
        w.reads.seconds += probe_at.read(part, read_rows.data());
        w.reads.probe_rows += static_cast<std::int64_t>(n);
        auto const q1 = std::chrono::steady_clock::now();
        if (half_times()) { w.reads.first_read_seconds += since(q0); }
        struct keep_time {
          settle_reads& reads;
          std::chrono::steady_clock::time_point from;
          ~keep_time()
          {
            if (half_times()) { reads.first_keep_seconds += since(from); }
          }
        } const timed_keep{w.reads, q1};
        kept.resize(n);
        cache->keep_rows(part.data(), read_rows.data(), n, kept.data());
        for (std::size_t p = 0; p < n; ++p) {
          auto const* row = read_rows.data() + p * row_floats;
          auto const r    = static_cast<std::size_t>(missing[at + p]);
          if (kept[p] != nullptr) {
            probe_row_at[r] = kept[p];
            continue;
          }
          if (local_rows.size() / row_floats >= local_cap) { continue; }
          local_of.emplace_back(missing[at + p], local_rows.size());
          local_rows.insert(local_rows.end(), row, row + row_floats);
        }
      }
      // local_rows grows no more.
      for (auto const& [r, at] : local_of) {
        probe_row_at[static_cast<std::size_t>(r)] = local_rows.data() + at;
      }
    }
    // Reads go by group: the pairs of up to piece_rows distinct corpus rows, whatever their probe
    // rows, read in one call. A group's pieces split it by probe rows and pairs and score against
    // its corpus rows. Probe rows on the host are put in order within the group, so each is
    // brought over once for it. A pair's distance depends on its two rows alone
    // (exact_distances() sums each pair's components in one order), not on its piece or its place.
    bool const by_probe = !probe_stamp.empty();
    std::vector<std::int64_t> ordered_slot;
    std::vector<std::uint32_t> ordered_pairs;
    // The next group's table rows are read while this group is scored, into a second pinned
    // buffer of the same size where one can be had; without it, each group is read when its turn
    // comes.
    std::shared_ptr<void> ahead;
    if (pinned != nullptr) { ahead = _op._settle_spares.take_ahead(pinned_floats * sizeof(float)); }
    settle_group_reads reads(
      reader, corpus_rows, std::move(ahead), pinned_floats, [&op = _op](std::shared_ptr<void> b) {
        // As many as probe blocks run at once, at most 4, as for the settle's staging.
        op._settle_spares.give_ahead(b, std::min<std::size_t>(4, scanned_block_tasks()));
      });
    using group_read = settle_group_reads::group;
    // Group @p i from pair @p at: its pairs, which rows it reads, and each pair's corpus slot.
    auto const prepare = [&](std::size_t i, std::size_t at) {
      struct prepare_time {
        settle_reads& reads;
        std::chrono::steady_clock::time_point from;
        ~prepare_time()
        {
          if (half_times()) { reads.prepare_seconds += since(from); }
        }
      } const timed{w.reads, std::chrono::steady_clock::now()};
      auto& gr = reads.remake(i);
      gr.at    = at;
      gr.g     = group_size(at);
      gr.slot.resize(gr.g);
      auto const g = gr.g;
      if (cache == nullptr) {
        for (std::size_t p = 0; p < g; ++p) {
          auto const id = ids[pairs[gr.at + p]];
          if (p == 0 || id != ids[pairs[gr.at + p - 1]]) { reader.add(gr.plan, id); }
          gr.slot[p] = static_cast<std::int64_t>(gr.plan.rows() - 1);
        }
        gr.rows->resize(gr.plan.rows() * row_floats);
        return;
      }
      // Rows the cache holds go after the rows read, numbered from -1 down until the reads are
      // counted.
      std::int64_t row_slot = 0;
      for (std::size_t p = 0; p < g; ++p) {
        auto const id = ids[pairs[gr.at + p]];
        if (p == 0 || id != ids[pairs[gr.at + p - 1]]) {
          if (auto const* kept = cache->find(id)) {
            gr.cached.push_back(kept);
            row_slot = -static_cast<std::int64_t>(gr.cached.size());
          } else {
            reader.add(gr.plan, id);
            gr.read_ids.push_back(id);
            row_slot = static_cast<std::int64_t>(gr.read_ids.size()) - 1;
          }
        }
        gr.slot[p] = row_slot;
      }
      auto const read = static_cast<std::int64_t>(gr.plan.rows());
      for (auto& slot : gr.slot) {
        if (slot < 0) { slot = read - 1 - slot; }
      }
      gr.rows->resize((gr.plan.rows() + gr.cached.size()) * row_floats);
      copy_rows(gr.cached, row_floats, gr.rows->data() + gr.plan.rows() * row_floats);
    };
    // Group @p i's rows in its buffer: the table's from its read ahead, if one ran, the rest here.
    auto const finish = [&](std::size_t i) {
      auto const e0 = std::chrono::steady_clock::now();
      auto& gr      = reads.at(i);
      if (!gr.plan.table_rowids.empty()) {
        auto const seconds = reads.table_rows(i, w.reads.wait_seconds);
        w.reads.seconds += seconds;
        w.reads.table_seconds += seconds;
        w.reads.table_rows += static_cast<std::int64_t>(gr.plan.table_rowids.size());
      }
      if (!gr.plan.refs.empty()) {
        auto* const to = gr.rows->data() + gr.plan.table_rowids.size() * row_floats;
        w.reads.seconds += reader.read_batches(gr.plan, to, on, mr);
      }
      auto const e1 = std::chrono::steady_clock::now();
      if (cache != nullptr) {
        for (std::size_t r = 0; r < gr.read_ids.size(); ++r) {
          cache->keep(gr.read_ids[r], gr.rows->data() + r * row_floats);
        }
        w.reads.cached_rows += static_cast<std::int64_t>(gr.cached.size());
      }
      if (half_times()) {
        w.reads.finish_seconds += std::chrono::duration<double>(e1 - e0).count();
        w.reads.keep_seconds += since(e1);
      }
      w.reads.rows += static_cast<std::int64_t>(gr.plan.rows());
      w.reads.pairs += static_cast<std::int64_t>(gr.g);
      ++w.reads.groups;
    };
    std::size_t current = 0;
    for (std::size_t at = 0; at < pairs.size();) {
      // The walk's check for an ended query does not run while it settles, nor on a thread settling
      // off it.
      _op.stop_if_query_ended();
      std::optional<nvtx_scoped_range> settle_range{std::in_place, "vj exact read"};
      group_read& gr = reads.at(current);
      if (gr.rows == nullptr || gr.at != at) { prepare(current, at); }
      finish(current);
      auto const g = gr.g;
      reads.forget(1 - current);
      if (reads.reads_ahead() && at + g < pairs.size()) {
        prepare(1 - current, at + g);
        if (!reads.at(1 - current).plan.table_rowids.empty()) {
          reads.read_table_ahead(1 - current);
        }
      }
      auto& group_slot = gr.slot;
      auto& group_rows = *gr.rows;

      if (by_probe) {
        // A counting sort on the probe row, the corpus order kept within each.
        auto const o0 = std::chrono::steady_clock::now();
        ++piece_number;
        distinct_probe.clear();
        for (std::size_t p = 0; p < g; ++p) {
          auto const r = static_cast<std::size_t>(rows[pairs[at + p]]);
          if (probe_stamp[r] != piece_number) {
            probe_stamp[r] = piece_number;
            slot_of[r]     = 0;
            distinct_probe.push_back(rows[pairs[at + p]]);
          }
          ++slot_of[r];
        }
        std::sort(distinct_probe.begin(), distinct_probe.end());
        std::int32_t next = 0;
        for (auto const r : distinct_probe) {
          auto const count                     = slot_of[static_cast<std::size_t>(r)];
          slot_of[static_cast<std::size_t>(r)] = next;
          next += count;
        }
        ordered_pairs.resize(g);
        ordered_slot.resize(g);
        for (std::size_t p = 0; p < g; ++p) {
          auto const i  = pairs[at + p];
          auto const to = static_cast<std::size_t>(slot_of[static_cast<std::size_t>(rows[i])]++);
          ordered_pairs[to] = i;
          ordered_slot[to]  = group_slot[p];
        }
        std::copy(ordered_pairs.begin(),
                  ordered_pairs.end(),
                  pairs.begin() + static_cast<std::ptrdiff_t>(at));
        group_slot.swap(ordered_slot);
        if (half_times()) { w.reads.order_seconds += since(o0); }
      }

      auto const most_pairs = std::min(g, piece_pairs);
      std::optional<settle_buffers> own;
      if (pre == nullptr) { own.emplace(group_rows.size(), most_pairs, 0, on, mr); }
      auto& buffers = pre != nullptr ? *pre : *own;
      if (buffers.corpus.size() < group_rows.size() || buffers.rows.size() < most_pairs) {
        throw std::logic_error(
          "[sirius_physical_vector_join_stream] a settle piece larger than its buffers");
      }
      auto& device_probe      = buffers.probe;
      float const* const base = buffers.corpus.data();
      // The group's rows' buffer is written again only after its last piece's on sync below.
      CUDF_CUDA_TRY(cudaMemcpyAsync(buffers.corpus.data(),
                                    group_rows.data(),
                                    group_rows.size() * sizeof(float),
                                    cudaMemcpyHostToDevice,
                                    on.get()));
      CUDF_CUDA_TRY(cudaMemcpyAsync(
        buffers.base.data(), &base, sizeof(base), cudaMemcpyHostToDevice, on.get()));
      if (half_times()) {
        auto const c0 = std::chrono::steady_clock::now();
        on.sync();
        w.reads.corpus_copy_seconds += since(c0);
      }
      for (std::size_t from = at, end = at + g; from < end;) {
        if (from > at) { _op.stop_if_query_ended(); }
        auto const n  = piece_size(from, end);
        auto const r0 = std::chrono::steady_clock::now();
        probe_slot.resize(n);
        float const* probe = nullptr;
        if (by_probe) {
          distinct_probe.clear();
          for (std::size_t p = 0; p < n; ++p) {
            auto const r = rows[pairs[from + p]];
            if (p == 0 || r != distinct_probe.back()) { distinct_probe.push_back(r); }
            probe_slot[p] = static_cast<std::int32_t>(distinct_probe.size() - 1);
          }
        }
        if (probe_at.staged()) {
          probe_rows.resize(distinct_probe.size() * row_floats);
          if (cache != nullptr) {
            // From where the probe rows were found above, else the cache, the rest read for this
            // piece and kept while there is room.
            std::vector<std::int64_t> missing;
            std::vector<std::size_t> missing_at;
            piece_from.resize(distinct_probe.size());
            for (std::size_t p = 0; p < distinct_probe.size(); ++p) {
              auto const r     = static_cast<std::size_t>(distinct_probe[p]);
              auto const* kept = probe_row_at[r];
              if (kept == nullptr) { kept = cache->find((*probe_at.corpus_ids)[r]); }
              piece_from[p] = kept;
              if (kept == nullptr) {
                missing.push_back((*probe_at.corpus_ids)[r]);
                missing_at.push_back(p);
              }
            }
            copy_rows(piece_from, row_floats, probe_rows.data());
            w.reads.cached_rows +=
              static_cast<std::int64_t>(distinct_probe.size() - missing.size());
            if (!missing.empty()) {
              auto const p0 = std::chrono::steady_clock::now();
              std::vector<float> read_rows(missing.size() * row_floats);
              w.reads.seconds += probe_at.read(missing, read_rows.data());
              if (half_times()) { w.reads.probe_read_seconds += since(p0); }
              w.reads.probe_rows += static_cast<std::int64_t>(missing.size());
              for (std::size_t m = 0; m < missing.size(); ++m) {
                auto const* row = read_rows.data() + m * row_floats;
                std::memcpy(
                  probe_rows.data() + missing_at[m] * row_floats, row, row_floats * sizeof(float));
                cache->keep(missing[m], row);
              }
            }
          } else {
            probe_at.host->gather(distinct_probe.data(), distinct_probe.size(), probe_rows.data());
          }
          auto const h1 = std::chrono::steady_clock::now();
          if (half_times()) {
            w.reads.probe_host_seconds += std::chrono::duration<double>(h1 - r0).count();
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
          if (half_times()) {
            on.sync();
            w.reads.probe_copy_seconds += since(h1);
          }
          probe = device_probe.data();
        } else {
          for (std::size_t p = 0; p < n; ++p) {
            probe_slot[p] = rows[pairs[from + p]];
          }
          probe = probe_at.device;
        }
        ++w.reads.pieces;
        if (half_times()) {
          on.sync();
          w.reads.probe_seconds += since(r0);
          w.reads.probe_rows_moved +=
            probe_at.on_host ? static_cast<std::int64_t>(distinct_probe.size()) : 0;
        }
        auto const r1 = std::chrono::steady_clock::now();
        if (pre == nullptr) { note_settle_growth(on); }
        settle_range.emplace("vj exact score");
        auto& device_rows  = buffers.rows;
        auto& device_ids   = buffers.ids;
        auto& device_exact = buffers.exact;
        CUDF_CUDA_TRY(cudaMemcpyAsync(device_rows.data(),
                                      probe_slot.data(),
                                      n * sizeof(std::int32_t),
                                      cudaMemcpyHostToDevice,
                                      on.get()));
        CUDF_CUDA_TRY(cudaMemcpyAsync(device_ids.data(),
                                      group_slot.data() + (from - at),
                                      n * sizeof(std::int64_t),
                                      cudaMemcpyHostToDevice,
                                      on.get()));
        vss::exact_rows fetched;
        fetched.copy_blocks    = buffers.base.data();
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
        CUDF_CUDA_TRY(cudaMemcpyAsync(
          exact.data(), device_exact.data(), n * sizeof(float), cudaMemcpyDeviceToHost, on.get()));
        on.sync();
        if (half_times()) { w.reads.kernel_seconds += since(r1); }
        for (std::size_t p = 0; p < n; ++p) {
          dist[pairs[from + p]]      = exact[p];
          log.exact[pairs[from + p]] = 1;
        }
        settle_range.emplace("vj exact read");
        from += n;
      }
      current = reads.reads_ahead() ? 1 - current : 0;
      at += g;
    }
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
      read_exact(unread);
      return;
    }
    if (!row_cap_adapts()) {
      settle_lowest_first(crowded, dropped);
      return;
    }
    ensure_half_caps();
    auto const paid = [&](std::uint32_t i) {
      return w.log.cap_paid[static_cast<std::size_t>(w.log.rows[i])] == 1;
    };
    std::vector<std::uint32_t> lowest, rest;
    for (auto const i : crowded) {
      (paid(i) ? lowest : rest).push_back(i);
    }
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
    if (!vss::contender_log::parallel()) {
      settle_crowded_rows_serial(held, most);
      return;
    }
    auto const k     = static_cast<std::size_t>(k_join);
    auto const total = w.log.rows.size();
    auto const lanes = vss::contender_log::lanes(total);
    std::vector<std::vector<std::uint32_t>> crowded_of(lanes), unread_of(lanes);
    vss::contender_log::over_ranges(
      total, lanes, [&](std::size_t first, std::size_t last, std::size_t t) {
        for (auto i = first; i < last; ++i) {
          if (held[static_cast<std::size_t>(w.log.rows[i])] <= most) { continue; }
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
      vss::free_storage(crowded_of[t]);
      vss::free_storage(unread_of[t]);
    }
    note_crowded_bytes(lane_bytes +
                       (crowded.capacity() + unread.capacity()) * sizeof(std::uint32_t));
    if (crowded.empty()) { return; }
    std::vector<std::uint32_t> dropped;
    read_crowded(crowded, unread, dropped);
    vss::free_storage(unread);
    // The crowded pairs grouped by row, rows in order; each row's then sorted as below.
    auto const n = static_cast<std::size_t>(n_left);
    std::vector<std::uint32_t> start(n + 1, 0);
    for (auto const i : crowded) {
      ++start[static_cast<std::size_t>(w.log.rows[i]) + 1];
    }
    for (std::size_t r = 0; r < n; ++r) {
      start[r + 1] += start[r];
    }
    std::vector<std::uint32_t> grouped(crowded.size());
    {
      auto at = start;
      for (auto const i : crowded) {
        grouped[at[static_cast<std::size_t>(w.log.rows[i])]++] = i;
      }
    }
    std::vector<std::uint8_t> keep(total, 1);
    for (auto const i : dropped) {
      keep[i] = 0;
    }
    note_crowded_bytes((start.capacity() + grouped.capacity() + crowded.capacity()) *
                         sizeof(std::uint32_t) +
                       keep.capacity());
    vss::free_storage(crowded);
    std::vector<std::size_t> settled_of(lanes, 0);
    vss::contender_log::over_ranges(
      n,
      std::min(lanes, std::max<std::size_t>(1, n / 1024)),
      [&](std::size_t first, std::size_t last, std::size_t t) {
        for (auto r = first; r < last; ++r) {
          if (start[r + 1] == start[r]) { continue; }
          auto* const b = grouped.data() + start[r];
          auto* const e = grouped.data() + start[r + 1];
          std::sort(b, e, [&](std::uint32_t x, std::uint32_t y) {
            if (w.log.distances[x] != w.log.distances[y]) {
              return w.log.distances[x] < w.log.distances[y];
            }
            return w.log.ids[x] < w.log.ids[y];
          });
          for (auto* p = b; p != e; ++p) {
            // Each distance is now the FP32 one, whether its row was read or equals its half copy.
            w.log.exact[*p] = 1;
            if (static_cast<std::size_t>(p - b) >= k) { keep[*p] = 0; }
          }
          held[r] = static_cast<std::uint32_t>(std::min<std::size_t>(e - b, k));
          ++settled_of[t];
        }
      });
    for (auto const s : settled_of) {
      w.log.rows_settled_early += static_cast<std::int64_t>(s);
    }
    w.log.compact(keep);
  }

  void settle_crowded_rows_serial(std::vector<std::uint32_t>& held, std::size_t most)
  {
    auto const k = static_cast<std::size_t>(k_join);
    std::vector<std::uint32_t> crowded, unread;
    for (std::size_t i = 0; i < w.log.rows.size(); ++i) {
      if (held[static_cast<std::size_t>(w.log.rows[i])] <= most) { continue; }
      crowded.push_back(static_cast<std::uint32_t>(i));
      if (logged_interval(i).lower != logged_interval(i).upper) {
        unread.push_back(static_cast<std::uint32_t>(i));
      }
    }
    if (crowded.empty()) { return; }
    note_crowded_bytes((crowded.capacity() + unread.capacity()) * sizeof(std::uint32_t) +
                       w.log.rows.size());
    std::vector<std::uint32_t> dropped;
    read_crowded(crowded, unread, dropped);
    std::sort(crowded.begin(), crowded.end(), [&](std::uint32_t a, std::uint32_t b) {
      if (w.log.rows[a] != w.log.rows[b]) { return w.log.rows[a] < w.log.rows[b]; }
      if (w.log.distances[a] != w.log.distances[b]) {
        return w.log.distances[a] < w.log.distances[b];
      }
      return w.log.ids[a] < w.log.ids[b];
    });
    std::vector<std::uint8_t> keep(w.log.rows.size(), 1);
    for (auto const i : dropped) {
      keep[i] = 0;
    }
    for (std::size_t from = 0; from < crowded.size();) {
      auto to = from;
      for (; to < crowded.size() && w.log.rows[crowded[to]] == w.log.rows[crowded[from]]; ++to) {
        // Each distance is now the FP32 one, whether its row was read or equals its half copy.
        w.log.exact[crowded[to]] = 1;
        if (to - from >= k) { keep[crowded[to]] = 0; }
      }
      held[static_cast<std::size_t>(w.log.rows[crowded[from]])] =
        static_cast<std::uint32_t>(std::min(to - from, k));
      ++w.log.rows_settled_early;
      from = to;
    }
    w.log.compact(keep);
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

  void note_crowded_bytes(std::size_t bytes) { raise_to(_op._half_host.crowded_peak, bytes); }

  /// Empties the log, and keeps its storage for a later block (contender_log::grow()).
  void release_half_log() { w.log.release(_op._settle_spares, _op._half_host, half_log_spares()); }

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
      return v != nullptr ? static_cast<std::size_t>(std::strtoull(v, nullptr, 10))
                          : std::size_t{0};
    }();
    auto const limit_pairs =
      forced_limit > 0 ? forced_limit : std::max<std::size_t>(std::size_t{1} << 22, 3 * k * n);
    w.log.limit_pairs = limit_pairs;
    // The merged candidates go to the log a part at a time, so the caps a part's crowded rows get
    // (settle_crowded_tail()) already hold the later parts' pairs on the device. Pairs are
    // addressed by 32-bit positions in the log: before a part that would pass that, the log is
    // pruned to at most k pairs a row.
    constexpr std::size_t most = std::numeric_limits<std::uint32_t>::max();
    auto const pending         = static_cast<std::size_t>(w.buffer.pending);
    rmm::device_uvector<std::uint8_t> verdict(std::min(kHalfLogPart, pending), stream, mr);
    for (std::size_t first = 0; first < pending; first += kHalfLogPart) {
      auto const m  = std::min(kHalfLogPart, pending - first);
      auto const h1 = std::chrono::steady_clock::now();
      vss::half_verdicts(
        to_half.data() + first,
        w.buffer.candidates->ids.data() + first,
        chunk_error_base,
        chunk_error->data(),
        w.buffer.candidates->rows.data() + first,
        plan.half_probe ? s.probe.half_error->data() : nullptr,
        static_cast<double>(vss::half_interval_widening(dim)),
        vss::half_join_bound::per_row(s.probe.bound->data(),
                                      w.half_cap_dev ? w.half_cap_dev->data() : nullptr),
        false,
        verdict.data(),
        static_cast<std::int64_t>(m),
        stream);
      CUDF_CUDA_TRY(cudaMemcpyAsync(w.buffer.candidates->distances.data() + first,
                                    to_half.data() + first,
                                    m * sizeof(float),
                                    cudaMemcpyDeviceToDevice,
                                    stream.get()));
      auto open       = vss::take_verdict(*w.buffer.candidates,
                                    static_cast<std::int64_t>(first),
                                    static_cast<std::int64_t>(m),
                                    verdict.data(),
                                    static_cast<std::uint8_t>(vss::half_tier::verdict::open),
                                    false,
                                    stream,
                                    mr);
      auto const take = open.rows.size();
      if (half_times()) {
        w.ht_log_select += since(h1);
        w.ht_log_kept += static_cast<std::int64_t>(take);
      }
      if (take == 0) { continue; }
      if (w.log.rows.size() + take > most && !w.log.rows.empty()) {
        prune_half_log(limit_pairs, true);
      }
      auto const held = w.log.rows.size();
      if (held + take > most) {
        throw std::runtime_error(
          "[sirius_physical_vector_join_stream] the contender log of a block of " +
          std::to_string(n_left) +
          " probe rows holds more than 2^32 pairs at k a row; use "
          "smaller probe blocks or set SIRIUS_VSS_TIER_HALF=0");
      }
      auto const h2 = std::chrono::steady_clock::now();
      w.log.grow(held + take, limit_pairs, _op._settle_spares);
      w.log.rows.resize(held + take);
      w.log.ids.resize(held + take);
      w.log.distances.resize(held + take);
      w.log.exact.resize(held + take, 0);
      w.log.logged += static_cast<std::int64_t>(take);
      CUDF_CUDA_TRY(cudaMemcpyAsync(w.log.rows.data() + held,
                                    open.rows.data(),
                                    take * sizeof(std::int32_t),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      CUDF_CUDA_TRY(cudaMemcpyAsync(w.log.ids.data() + held,
                                    open.ids.data(),
                                    take * sizeof(std::int64_t),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      CUDF_CUDA_TRY(cudaMemcpyAsync(w.log.distances.data() + held,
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
  /// settled then (settle_crowded_tail()); 16 when unset, 0 turns the caps off.
  [[nodiscard]] std::size_t row_cap_multiple() const
  {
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
    if (w.log.held.size() != n) {
      w.log.held.assign(n, 0);
      w.log.cap.assign(n, std::numeric_limits<float>::infinity());
      w.log.cap_trigger.assign(n,
                               static_cast<std::uint32_t>(std::min<std::size_t>(
                                 row_cap_multiple() * static_cast<std::size_t>(k_join),
                                 std::numeric_limits<std::uint32_t>::max())));
      w.log.cap_paid.assign(n, 0);
      for (auto const r : w.log.rows) {
        ++w.log.held[static_cast<std::size_t>(r)];
      }
    }
  }

  /// Settles the probe rows of the logged pairs @p pairs as far as their k nearest go, reading as
  /// few FP32 rows as it can. Per row, in order of interval lower ends, it reads the FP32 rows of
  /// 2 k pairs, then of every pair whose lower end is under sqrt(D), with D the k-th smallest FP32
  /// distance read, or the row's cap if that is smaller. D is the k-th distance of k distinct pairs
  /// of the row (or the cap, which is), so the row's true k-th distance is at most D. Every pair
  /// left unread has an FP32 distance of at least sqrt(D), and every pair read has one past it is
  /// farther still: neither is strictly nearer than the row's k-th neighbour, so each can only tie,
  /// and they go to @p dropped, except a pair already at its FP32 distance within D, which may be
  /// one of the k that make D. The pairs read within D stay in @p pairs with their FP32 distances,
  /// at least k a row when the row has k, so the pairs that make D stay in the log. D becomes the
  /// row's cap, on the host and the device (keep_half_contenders()). With @p most_reads, a row
  /// stops after reading that many pairs: the pairs past it whose lower ends are under sqrt(D) stay
  /// in @p pairs unread. With @p yields, adds each settled row with the pairs it read and the pairs
  /// it dropped.
  struct row_yield {
    std::size_t row, read, dropped;
  };
  void settle_lowest_first(std::vector<std::uint32_t>& pairs,
                           std::vector<std::uint32_t>& dropped,
                           std::size_t most_reads         = std::numeric_limits<std::size_t>::max(),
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
        auto const ra = w.log.rows[pairs[a]], rb = w.log.rows[pairs[b]];
        if (ra != rb) { return ra < rb; }
        if (lower[a] != lower[b]) { return lower[a] < lower[b]; }
        return w.log.ids[pairs[a]] < w.log.ids[pairs[b]];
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
      while (e < pairs.size() && w.log.rows[pairs[e]] == w.log.rows[pairs[g]]) {
        ++e;
      }
      runs.push_back(
        {g, g, e, 2 * k, w.log.cap[static_cast<std::size_t>(w.log.rows[pairs[g]])], false, 0});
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
          while (until < room && lower_of[until] < reach) {
            ++until;
          }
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
      w.log.cap_read += static_cast<std::int64_t>(to_read.size());
      if (!to_read.empty()) { read_exact(to_read); }
      active = false;
      for (auto& run : runs) {
        if (run.done) { continue; }
        if (run.next - run.begin >= k) {
          exact.clear();
          for (auto p = run.begin; p < run.next; ++p) {
            exact.push_back(w.log.distances[pairs[p]]);
          }
          std::nth_element(
            exact.begin(), exact.begin() + static_cast<std::ptrdiff_t>(k - 1), exact.end());
          run.reach = std::min(run.reach, exact[k - 1]);
        }
        run.done = run.next == run.end || run.next - run.begin >= std::max(most_reads, k) ||
                   lower_of[run.next] >= std::sqrt(static_cast<double>(run.reach)) ||
                   run.round == 0;
        run.round = 0;
        active    = active || !run.done;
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
        w.log.exact[i] = 1;
        if (w.log.distances[i] > run.reach) {
          dropped.push_back(i);
        } else {
          kept.push_back(i);
        }
      }
      // A pair already at its FP32 distance and within D stays: it may be one of the k that make D.
      auto const reach = std::sqrt(static_cast<double>(run.reach));
      for (auto p = run.next; p < run.end; ++p) {
        auto const v = logged_interval(pairs[p]);
        if (lower_of[p] >= reach &&
            !(v.lower == v.upper && w.log.distances[pairs[p]] <= run.reach)) {
          dropped.push_back(pairs[p]);
        } else {
          if (v.lower == v.upper) { w.log.exact[pairs[p]] = 1; }
          kept.push_back(pairs[p]);
        }
      }
      auto const row = static_cast<std::size_t>(w.log.rows[pairs[run.begin]]);
      if (yields != nullptr) {
        yields->push_back({row, run.read, dropped.size() - dropped_before});
      }
      if (run.reach < w.log.cap[row]) {
        w.log.cap[row] = run.reach;
        changed_rows.push_back(static_cast<std::int32_t>(row));
        changed_caps.push_back(run.reach);
      }
    }
    w.log.cap_rows += static_cast<std::int64_t>(runs.size());
    pairs.swap(kept);
    if (changed_rows.empty()) { return; }
    auto const n = static_cast<std::size_t>(n_left);
    if (!w.half_cap_dev) {
      w.half_cap_dev.emplace(n, stream, mr);
      std::vector<float> none(n, std::numeric_limits<float>::infinity());
      CUDF_CUDA_TRY(cudaMemcpyAsync(w.half_cap_dev->data(),
                                    none.data(),
                                    n * sizeof(float),
                                    cudaMemcpyHostToDevice,
                                    stream.get()));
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
    vss::scatter_floats(w.half_cap_dev->data(),
                        at.data(),
                        values.data(),
                        static_cast<std::int64_t>(at.size()),
                        stream);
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
    auto const total = w.log.rows.size();
    auto const k     = static_cast<std::size_t>(k_join);
    ensure_half_caps();
    for (auto i = from; i < total; ++i) {
      ++w.log.held[static_cast<std::size_t>(w.log.rows[i])];
    }
    std::vector<std::uint32_t> tail;
    for (auto i = from; i < total; ++i) {
      auto const row = static_cast<std::size_t>(w.log.rows[i]);
      if (w.log.held[row] > w.log.cap_trigger[row]) {
        tail.push_back(static_cast<std::uint32_t>(i));
      }
    }
    if (tail.empty()) { return; }
    std::vector<std::uint32_t> dropped;
    std::vector<row_yield> yields;
    settle_lowest_first(tail, dropped, 4 * k, &yields);
    if (!dropped.empty()) {
      std::vector<std::uint8_t> keep(total - from, 1);
      for (auto const i : dropped) {
        keep[i - from] = 0;
        --w.log.held[static_cast<std::size_t>(w.log.rows[i])];
      }
      auto to = from;
      for (auto i = from; i < total; ++i) {
        if (keep[i - from] == 0) { continue; }
        w.log.rows[to]      = w.log.rows[i];
        w.log.ids[to]       = w.log.ids[i];
        w.log.distances[to] = w.log.distances[i];
        w.log.exact[to]     = w.log.exact[i];
        ++to;
      }
      w.log.rows.resize(to);
      w.log.ids.resize(to);
      w.log.distances.resize(to);
      w.log.exact.resize(to);
      w.log.cap_dropped += static_cast<std::int64_t>(dropped.size());
    }
    if (row_cap_adapts()) {
      for (auto const& y : yields) {
        w.log.cap_paid[y.row] = y.dropped >= y.read ? 1 : 2;
        if (y.dropped >= y.read) { continue; }
        auto const raised = std::max<std::size_t>(multiple * k, 2 * std::size_t{w.log.held[y.row]});
        w.log.cap_trigger[y.row] = static_cast<std::uint32_t>(
          std::min<std::size_t>(raised, std::numeric_limits<std::uint32_t>::max()));
        ++w.log.cap_backoffs;
      }
    }
    w.log.cap_seconds += since(t0);
  }

  /// Holds the log to @p limit_pairs pairs; @p force prunes below that too and settles every row
  /// holding more than k, which leaves at most k a row.
  void prune_half_log(std::size_t limit_pairs, bool force)
  {
    auto const k  = static_cast<std::size_t>(k_join);
    auto const n  = static_cast<std::size_t>(n_left);
    auto const h2 = std::chrono::steady_clock::now();
    struct prune_time {
      bool on;
      double& sum;
      std::chrono::steady_clock::time_point t;
      ~prune_time()
      {
        if (on) {
          sum += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
        }
      }
    } prune_timer{half_times(), w.ht_log_prune, h2};
    // The log is held to 3 k pairs a probe row. Past that: the bounds only fall, so pairs logged
    // under an earlier, looser one go; then a row still holding more than 2 k is settled to k
    // (settle_crowded_rows()), and if that leaves more than half the limit, every row holding
    // more than k is, which leaves at most k a row.
    if (!force && w.log.rows.size() < limit_pairs) { return; }
    raise_to(_op._half_host.log_largest, w.log.bytes());
    if (vss::contender_log::checks_on()) { w.log.check_pairs_once(); }
    std::vector<float> bound(n);
    CUDF_CUDA_TRY(cudaMemcpyAsync(bound.data(),
                                  s.probe.bound->data(),
                                  bound.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost,
                                  stream.get()));
    stream.sync();
    std::vector<std::uint32_t> per_row(n, 0);
    std::vector<std::uint8_t> keep(w.log.rows.size(), 0);
    auto const lanes = vss::contender_log::parallel() ? vss::contender_log::lanes(keep.size()) : 1;
    vss::contender_log::over_ranges(
      keep.size(), lanes, [&](std::size_t first, std::size_t last, std::size_t) {
        for (auto i = first; i < last; ++i) {
          auto const row = static_cast<std::size_t>(w.log.rows[i]);
          // Compared as distances: a root squared need not round back to what it was taken of.
          keep[i] = logged_interval(i).lower <= std::sqrt(static_cast<double>(bound[row])) ? 1 : 0;
        }
      });
    for (std::size_t i = 0; i < keep.size(); ++i) {
      per_row[static_cast<std::size_t>(w.log.rows[i])] += keep[i];
    }
    w.log.compact(keep);
    ++w.log.prunes;
    auto const c0 = std::chrono::steady_clock::now();
    settle_crowded_rows(per_row, 2 * k);
    if (force || w.log.rows.size() > limit_pairs / 2) { settle_crowded_rows(per_row, k); }
    w.log.recount_held();
    if (half_times()) { w.ht_log_crowded += since(c0); }
  }

  [[nodiscard]] bool joins_group(std::int64_t m, std::int64_t n)
  {
    return plan.group_launch &&
           (m <= plan.group_m_max || m * n <= plan.group_work_max || n <= plan.group_slice_rows);
  }

  void launch_bounded(bounded_slice const& sl)
  {
    if (acct != nullptr && sweep == 1) {
      acct->timed(
        acct->acc.filter_gpu, acct->acc.filter_launches, [&] { launch_bounded_untimed(sl); });
      return;
    }
    launch_bounded_untimed(sl);
  }

  void launch_bounded_untimed(bounded_slice const& sl)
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
                            vss::float16_slack{},
                            *w.buffer.candidates,
                            stream,
                            s.probe.prefix_filter.get());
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

  [[nodiscard]] std::int64_t read_count()
  {
    auto const total = w.buffer.read_count(stream);
    if (acct != nullptr) { acct->harvest(); }
    return total;
  }

  void launch_deferred()
  {
    if (!deferred.empty() && acct != nullptr && sweep == 1) {
      acct->timed(
        acct->acc.filter_gpu, acct->acc.filter_launches, [&] { launch_deferred_untimed(); });
      return;
    }
    launch_deferred_untimed();
  }

  void launch_deferred_untimed()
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
        mr,
        plan.f16_bounded ? s.probe.prefix_filter.get() : nullptr);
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
    w.buffer.keep_within(code_limit_data(), n_left, k_join, nullptr, stream, mr);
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
  [[nodiscard]] std::size_t flush_bytes(std::int64_t pending) const
  {
    return flush_scratch(pending,
                         n_left,
                         k_join,
                         plan.half_intervals,
                         plan.rescore && exact_source.pin_blocks != nullptr);
  }

  [[nodiscard]] std::size_t device_room()
  {
    auto const free_bytes = mem_space->get_available_memory(stream);
    return free_bytes > kFlushMargin ? free_bytes - kFlushMargin : std::size_t{0};
  }

  void move_pairs_to_host()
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
    w.buffer.keep_within(code_limit_data(), n_left, k_join, nullptr, stream, mr);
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
  void bring_pairs_back()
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

  void make_room()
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
  void replay_slice(bounded_slice const& sl)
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
  void check_group()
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

  // A group's launches are checked together, so an overflow re-runs them all. A launch that
  // screens 2^27 pairs or more takes far longer than reading the count back, so it is checked
  // as soon as it is queued: an overflow then re-runs that launch alone. Not with grouped
  // launches still deferred, which only check_group starts.
  // A corpus read again from the engine's tiers checks only at a group's end: the launch runs
  // while the task reads its next chunk, and waiting on the count would give that overlap up.
  static constexpr std::int64_t kCheckedLaunchPairs = std::int64_t{1} << 27;
  bool check_launch(bounded_slice const& sl)
  {
    if (!deferred.empty() || sl.n * sl.m < kCheckedLaunchPairs || _op.corpus_reread()) {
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
    if (chunk.reader) { walk.hold(std::move(*chunk.reader)); }
    chunk = staged_vector_chunk{};
  }

  [[nodiscard]] std::size_t staged_rows_bytes(std::int64_t rows)
  {
    return (static_cast<std::size_t>(rows + 4) * _lists->row_bytes() + 255) / 256 * 256;
  }

  [[nodiscard]] staged_vector_chunk stage_compact(std::size_t j)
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

  [[nodiscard]] bool can_keep()
  {
    return mem_space->make_reservation_or_null(mem_space->get_max_memory() / 12) != nullptr;
  }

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
                   : plan.fp32_corpus   ? *_op._corpus_exact
                                        : *_op._corpus;
    if (direct) { return staged_vector_chunk{}; }
    return stage_for_fold(source, j, *mem_space, walk.stage_on(), stream);
  }

  /// As stage_next(), with the read of a streamed chunk on disk left to the read-ahead thread.
  /// take_prefetched() waits for it.
  void prefetch(std::size_t j)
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
    } catch (rmm::out_of_memory const&) {
      if (acct != nullptr) { ++acct->acc.stage_fallbacks; }
      // As stage_for_fold(): from the task's own reservation, on its stream.
      next = deferred_vector_chunk{source->stage_for_task(j, *mem_space, stream), nullptr};
    }
    note_staged_ahead(walk.prefetch(std::move(next)));
  }

  void note_staged_ahead(bool read_from_disk)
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
  [[nodiscard]] std::size_t step_room(std::int64_t grown_to = 0)
  {
    auto const first = std::max<std::int64_t>(std::int64_t{1} << 22, 4 * n_left * k_join);
    if (!_op.scanned_model_applies()) {
      return flush_bytes(grown_to > 0          ? grown_to
                         : w.buffer.candidates ? w.buffer.candidates->capacity()
                                               : first);
    }
    if (!plan.f16_bounded) { return fp32_step_room(); }
    auto const b   = _op.scanned_block_estimate(static_cast<std::size_t>(n_left),
                                              static_cast<std::size_t>(k_join));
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
  [[nodiscard]] std::size_t fp32_step_room()
  {
    auto const b       = _op.scanned_block_estimate(static_cast<std::size_t>(n_left),
                                              static_cast<std::size_t>(k_join));
    auto const per_row = static_cast<std::size_t>(dim + 4) * sizeof(float) +
                         static_cast<std::size_t>(k_join) * (sizeof(float) + sizeof(std::int64_t));
    return b.chunk_prep + static_cast<std::size_t>(s.max_routed) * per_row + _op._max_chunk_bytes;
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
      } catch (rmm::out_of_memory const&) {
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
      } catch (rmm::out_of_memory const&) {
        if (acct != nullptr) { ++acct->acc.stage_fallbacks; }
        return;
      }
      note_staged_ahead(walk.queue(std::move(next), j, true));
    }
  }

  /// Starts a pass at its first chunk: the one read ahead for it, if the queue went on into it
  /// (read_further()), or staged now.
  void stage_first_of_pass()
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
  void prefetch_after(std::size_t ci)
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
  [[nodiscard]] vector_chunk_source& walk_source() const
  {
    if (s.exact_lists_corpus) { return *s.exact_lists_corpus; }
    return plan.fp32_corpus ? *_op._corpus_exact : *_op._corpus;
  }

  [[nodiscard]] staged_vector_chunk take_prefetched()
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
    chunks = plan.any_bounded && sweep == 0 ? &s.nearest_chunks
             : kept_first.empty()           ? &s.needed_chunks
                                            : &kept_first;
    // A sweep that reads the lists in place stages nothing. FP16 lists on the host are copied
    // in compact for sweep 0 as well (and widened on the device when it ranks in FP32), so that
    // copy can be kept.
    direct =
      _lists != nullptr &&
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
  void begin_sweep(int which)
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
  void start_seeded_sweep0()
  {
    s.probe.bound.emplace(static_cast<std::size_t>(n_left), stream, mr);
    if (plan.lists_on_host || plan.list_no_seed) {
      vss::fill_bound(
        s.probe.bound->data(), n_left, std::numeric_limits<float>::infinity(), stream);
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
  void start_sweep1()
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
      vss::fill_bound(
        s.probe.bound->data(), n_left, std::numeric_limits<float>::infinity(), stream);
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
  void search_nearest_grouped()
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
  [[nodiscard]] bool first_met_rule(rmm::device_uvector<std::int32_t>& clusters)
  {
    auto const* forced = std::getenv("SIRIUS_VSS_FIRST_MET");
    if (forced != nullptr && std::string_view{forced} == "0") { return false; }
    if (!_op.block_rows_on_host() || radius_join || pair_step != nullptr || building_for_pairs ||
        st.earlier_cut != nullptr || ip || _op._chunk_cluster_runs.empty()) {
      return false;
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
        clusters, n_left, plan.n_probes, static_cast<std::int32_t>(n_clusters), stream, mr);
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
    if (!wanted) { return false; }
    vss::lead_with_first_in_order(clusters, n_left, plan.n_probes, order, stream, mr);
    s.first_met_at = std::move(met_at);
    return true;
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
      if (nearest_edges[c] > 0 && s.first_met_at[c] == first_met_key(j, run)) {
        met.push_back(run);
      }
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
          gemm_search_enabled() && vss::gemm_search_supports(plan.search_metric)
            ? vss::gemm_topk(res, slice_view, queries_view, k_join, plan.search_metric, mr)
            : vss::brute_force_knn_untrimmed(
                res,
                vss::brute_force_build(res, slice_view, plan.search_metric),
                queries_view,
                k_join,
                mr);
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
        if (plan.half_intervals) {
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
            knn.distances->view().data<float>(), rows_c, m, knn.k, s.probe.bound->data(), stream);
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
    auto const ranked     = plan.search_metric;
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
      if (plan.half_intervals) {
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
    auto const j = (*chunks)[ci];
    _op.stop_if_query_ended();
    if (std::exchange(prefetch_waits, false)) {
      account_scope const in_stage{acct, vector_join_account::chunk_stage};
      walk.prefetch(stage_next(j));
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
    if (staged.half && !(plan.scan_f16 && sweep == 1 && !plan.direct_cosine)) {
      staged.half->set_stream(stream);
      staged.half.reset();
    }
    chunk_rows rows;
    rows.j    = j;
    rows.base = _op._chunk_row_base[j];
    read_chunk_rows(staged, rows);
    // The two-stage filter reads this chunk's projections, and none of an earlier chunk's.
    if (s.probe.prefix_filter) { s.probe.prefix_filter->clear_corpus(); }
    if (plan.first_met && sweep == 1 && rows.n > 0) { bound_first_met(j, rows.data, rows.n); }
    if (plan.scan_f16 && rows.n > 0) { code_scanned_chunk(staged, rows); }

    auto const& edge_begin    = s.routed->edge_begin;
    auto const& nearest_edges = s.routed->nearest_edges;
    auto const& runs          = grouped_sweep0 ? no_runs : runs_of(rows.j);
    auto const first_run      = pair_step != nullptr ? pair_at.run : std::size_t{0};
    for (auto run = first_run; run < runs.size(); ++run) {
      auto const& slice = runs[run];
      // With a fixed count to let pairs out at, what the filter found so far is decided first.
      if (pair_step != nullptr && flush_pairs && plan.any_bounded && run > first_run) {
        check_group();
      }
      if (pair_step != nullptr && holds_enough_to_stop()) {
        stopped_at = rest_of_chunk(run, 0, pair_at.call_rows);
        break;
      }
      auto eb          = edge_begin[static_cast<std::size_t>(slice.cluster)];
      auto ee          = edge_begin[static_cast<std::size_t>(slice.cluster) + 1];
      auto const split = eb + nearest_edges[static_cast<std::size_t>(slice.cluster)];
      if (plan.any_bounded && !radius_join && (!plan.rescore || plan.seed)) {
        (sweep == 0 ? ee : eb) = split;
      }
      if (plan.rescore && sweep == 0) { ee = split; }
      if (eb == ee) { continue; }
      // The slice was cut from the cluster column's chunk j; this is the first point at
      // which the vector column's chunk j is resident and its row count exactly known. The
      // two are the same pin's row groups, so a mismatch is a broken invariant rather than
      // a user error -- but it would read past the end of the chunk, so it is checked.
      if (slice.end > rows.n) {
        throw std::runtime_error(
          "[sirius_physical_vector_join_stream] cluster column chunk " + std::to_string(rows.j) +
          " describes row " + std::to_string(slice.end) + " but the vector column's chunk " +
          "holds " + std::to_string(rows.n) + "; both must come from the same pin");
      }
      auto slice_rows = slice.end - slice.begin;
      if (st.earlier_cut != nullptr) {
        auto const* first = st.earlier_cut + rows.base + slice.begin;
        slice_rows        = std::lower_bound(first, first + slice_rows, st.probe_key_max) - first;
        if (slice_rows == 0) { continue; }
      }
      auto const slice_view =
        raft::make_device_matrix_view<const float, std::int64_t, raft::row_major>(
          rows.data == nullptr ? nullptr : rows.data + slice.begin * dim, slice_rows, dim);
      auto const k_eff = std::min<std::int64_t>(k_join, slice_rows);

      // ONE search per slice: every row routed here searches the same dataset, and the
      // fold's dominant term is per call rather than per pair (X1 measured 278 us/call at
      // 42-96% of runtime). The rows are gathered into one query matrix; a row is gathered
      // once per cluster it visits, so the copies total n_probes probe batches per join --
      // the price of routing rows rather than runs.
      auto const m       = ee - eb;
      auto const* rows_c = s.routed_rows + eb;
      if (st.probe_rows_on_host && sweep == 0 && !plan.seed && !radius_join && !plan.f16_sweep0 &&
          !plan.int8_search && plan.rescore) {
        w.scanned_pairs += slice_rows * m;
        std::optional<vss::exact_rows> source;
        if (plan.scan_f16) {
          source = rows.scan_source(static_cast<std::size_t>(&slice - runs_of(rows.j).data()));
        }
        rank_on_host_rows(slice,
                          rows.j,
                          slice_view,
                          rows_c,
                          m,
                          eb == edge_begin[static_cast<std::size_t>(slice.cluster)] && ee == split,
                          k_eff,
                          rows.base + slice.begin,
                          source ? &*source : nullptr);
        continue;
      }
      gather_routed_probe(slice, eb, ee, split, m, rows_c);
      // Sweep 1 over host probe rows gathers none: it reads no probe row here.
      auto const queries_view =
        raft::make_device_matrix_view<const float, std::int64_t, raft::row_major>(
          routed_queries ? routed_queries->data() : nullptr, m, dim);
      w.scanned_pairs += slice_rows * m;
      // Neighbour ids come back local to the slice; the slice's own start in corpus row
      // space is the base that makes them corpus row ids, exactly as the chunk offset does
      // in the exhaustive fold.
      auto const id_base = rows.base + slice.begin;
      // Lists are in cluster order, not pin order; their row map turns a layout row back into
      // the pin row every later stage reads the corpus by.
      auto const* id_map = _lists != nullptr
                             ? static_cast<const std::int64_t*>(_lists->row_ids->data()) + id_base
                             : nullptr;

      routed_slice const rs{&slice,
                            run,
                            first_run,
                            slice_rows,
                            m,
                            rows_c,
                            id_base,
                            id_map,
                            k_eff,
                            slice_view,
                            queries_view};
      if (sweep == 1 || plan.seed) {
        if (!search_bounded_slice(rows, rs)) { break; }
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
        search_radius_slice(rs);
        continue;
      }
      search_ranked_slice(rows, rs);
    }

    // The searches above are issued, not finished. Staging the next needed chunk now runs its
    // H2D while the GPU works on this one.
    if (plan.lists_on_host) { launch_deferred(); }
    if (!stopped_at && ci + 1 < chunks->size()) {
      prefetch_after(ci);
    } else {
      walk.prefetch(staged_vector_chunk{});
    }
    if (plan.keep_chunks && sweep == 0 && can_keep()) {
      kept.emplace(rows.j, std::move(staged));
    } else {
      // A group that overflowed replays its slices, which read this chunk's staged rows: check
      // it while they are still there. A scanned chunk's candidates are re-scored from its
      // rows, so they are merged before it goes too.
      if (plan.scan_f16 && sweep == 1) {
        check_group();
        flush();
        // A buffer grown for one slice goes back to its first size once empty.
        auto const first = std::max<std::int64_t>(std::int64_t{1} << 22, 4 * n_left * k_join);
        if (w.buffer.pending == 0 && w.buffer.candidates &&
            w.buffer.candidates->capacity() > first) {
          w.buffer.remake(first, stream, mr);
        }
        exact_source = vss::exact_rows{};
        chunk_error.reset();
      } else if (plan.any_bounded && (staged.buffer || staged.owner || staged.reader)) {
        check_group();
      }
      release_staged(staged);
    }
  }

  /// A staged chunk's rows as the searches of one step read them, and what was made for them
  /// there: the widened or normalized rows, a scanned chunk's half rows, norms and row blocks for
  /// the re-score, and the two-stage filter's projections. The buffers go as the step ends, in
  /// reverse order of declaration.
  struct chunk_rows {
    std::size_t j{0};
    std::int64_t base{0};
    float const* data{nullptr};
    std::int64_t n{0};
    // The stored rows and their norms, where a direct sweep reads them.
    std::byte const* compact{nullptr};
    std::byte const* norms{nullptr};
    std::optional<rmm::device_buffer> widened;
    // A cosine chunk normalized for the every-cluster search (direct_cosine).
    std::optional<rmm::device_uvector<float>> unit;
    // A scanned chunk read by the re-score: sweep 1's candidates carry corpus rows, which the
    // one block below maps onto the chunk (rows_per_block past any row, so block 0 always, its
    // base the chunk's first row's distance before it); sweep 0's ranked answers carry rows local
    // to their slice, one block per slice.
    std::optional<rmm::device_uvector<float const*>> scan_blocks;
    std::optional<rmm::device_uvector<std::uint16_t>> scan_f16_rows;
    std::optional<rmm::device_uvector<float>> scan_sqf;
    std::optional<rmm::device_uvector<std::uint16_t>> prefix;
    std::optional<rmm::device_uvector<float>> prefix_sq;

    [[nodiscard]] vss::exact_rows scan_source(std::size_t block) const
    {
      vss::exact_rows src;
      src.copy_blocks    = scan_blocks->data() + block;
      src.rows_per_block = std::numeric_limits<std::int64_t>::max();
      return src;
    }
  };

  /// One cluster's rows of a chunk against the probe rows routed to it, as each search form reads
  /// them: the cluster's run of the chunk, its rows and the routed rows' count and numbers, and
  /// the base and map that make its ids corpus rows.
  struct routed_slice {
    chunk_cluster_run const* slice;
    std::size_t run;
    std::size_t first_run;
    std::int64_t rows;
    std::int64_t m;
    std::int64_t const* rows_c;
    std::int64_t id_base;
    std::int64_t const* id_map;
    std::int64_t k_eff;
    vss::dataset_matrix_view slice_view;
    vss::dataset_matrix_view queries_view;
  };

  /// The chunk's rows where the searches read them: the stored rows of a direct sweep, the
  /// widened ones, or the staged FP32 rows, normalized for a direct cosine.
  void read_chunk_rows(staged_vector_chunk const& staged, chunk_rows& rows)
  {
    if (direct) {
      rows.n = _lists->rows_in_chunk(static_cast<std::int64_t>(rows.j));
      check_chunk_base(rows.j, rows.base);
      rows.compact = copy_compact ? static_cast<std::byte const*>(staged.buffer->data())
                                  : static_cast<std::byte const*>(_lists->device_vectors->data()) +
                                      static_cast<std::size_t>(rows.base) * _lists->row_bytes();
      if (s.list_norms != nullptr) {
        rows.norms = copy_compact ? rows.compact + staged_rows_bytes(rows.n)
                                  : static_cast<std::byte const*>(s.list_norms) +
                                      static_cast<std::size_t>(rows.base) * 4;
      }
    } else if (widen_compact) {
      rows.n = _lists->rows_in_chunk(static_cast<std::int64_t>(rows.j));
      check_chunk_base(rows.j, rows.base);
      rows.widened.emplace(static_cast<std::size_t>(rows.n * dim) * sizeof(float), stream, mr);
      vss::widen_float16(static_cast<std::uint16_t const*>(staged.buffer->data()),
                         rows.n * dim,
                         static_cast<float*>(rows.widened->data()),
                         stream);
      rows.data = static_cast<float const*>(rows.widened->data());
    } else {
      auto const chunk_view = vss::list_column_as_dataset_view(staged.view, dim);
      rows.data             = chunk_view.data_handle();
      rows.n                = chunk_view.extent(0);
      if (plan.direct_cosine && rows.n > 0) {
        rows.unit.emplace(static_cast<std::size_t>(rows.n * dim), stream, mr);
        vss::normalize_rows(rows.data, rows.n, dim, rows.unit->data(), stream);
        rows.data = rows.unit->data();
      }
    }
  }

  /// A scanned chunk coded for the bounded FP16 search: the row blocks the re-score reads, and in
  /// sweep 1 its half rows, their norms, largest rounding error and norm, the rows' recorded
  /// errors, the two-stage filter's projections and the filter limit.
  void code_scanned_chunk(staged_vector_chunk& staged, chunk_rows& rows)
  {
    auto const& runs = runs_of(rows.j);
    std::vector<float const*> bases;
    if (sweep == 1) {
      // Unsigned arithmetic: the base may lie before the allocation, and only rows of the
      // chunk are ever added back onto it.
      bases.push_back(reinterpret_cast<float const*>(
        reinterpret_cast<std::uintptr_t>(rows.data) -
        static_cast<std::uintptr_t>(rows.base) * static_cast<std::uintptr_t>(dim) * sizeof(float)));
    } else {
      for (auto const& slice : runs) {
        bases.push_back(rows.data + slice.begin * dim);
      }
    }
    rows.scan_blocks.emplace(bases.size(), stream, mr);
    // From a pageable vector, so the copy has completed when the call returns.
    CUDF_CUDA_TRY(cudaMemcpyAsync(rows.scan_blocks->data(),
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
        rows.scan_f16_rows.emplace(static_cast<std::size_t>(rows.n * dim), stream, mr);
        vss::narrow_to_float16(rows.data, rows.n * dim, rows.scan_f16_rows->data(), stream);
        half_rows = rows.scan_f16_rows->data();
      }
      rows.scan_sqf.emplace(static_cast<std::size_t>(rows.n), stream, mr);
      rmm::device_uvector<unsigned int> maxima(2, stream, mr);
      CUDF_CUDA_TRY(cudaMemsetAsync(maxima.data(), 0, 2 * sizeof(unsigned int), stream.get()));
      vss::half_rows_norms(rows.data,
                           half_rows,
                           rows.n,
                           dim,
                           rows.scan_sqf->data(),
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
      if (plan.half_intervals) {
        // The staged rows are the half copies themselves; what the rounding took from each
        // FP32 row is on record, and the filter limit allows for the chunk's largest.
        if (_op._half_row_error.size() < static_cast<std::size_t>(rows.base + rows.n)) {
          throw std::runtime_error("[sirius_physical_vector_join_stream] corpus chunk " +
                                   std::to_string(rows.j) +
                                   " has rows without a half-precision rounding error on record");
        }
        row_half_error = _op._half_chunk_error[rows.j];
        chunk_error.emplace(static_cast<std::size_t>(rows.n), stream, mr);
        chunk_error_base = rows.base;
        // From a pageable vector, so the copy has completed when the call returns.
        CUDF_CUDA_TRY(cudaMemcpyAsync(chunk_error->data(),
                                      _op._half_row_error.data() + rows.base,
                                      static_cast<std::size_t>(rows.n) * sizeof(float),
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
      if (s.probe.prefix_filter && plan.half_intervals) {
        stage_chunk_prefix(rows.data, half_rows, rows.n, rows.prefix, rows.prefix_sq);
      }
      refresh_code_limit(s.probe.bound->data());
      rows.compact = reinterpret_cast<std::byte const*>(half_rows);
      rows.norms   = reinterpret_cast<std::byte const*>(rows.scan_sqf->data());
      exact_source = rows.scan_source(0);
    }
  }

  /// The probe rows routed to @p slice's cluster gathered where the search reads them: from the
  /// host rows in sweep 0 when they are on the host, from the device's otherwise.
  void gather_routed_probe(chunk_cluster_run const& slice,
                           std::int64_t eb,
                           std::int64_t ee,
                           std::int64_t split,
                           std::int64_t m,
                           std::int64_t const* rows_c)
  {
    auto const& edge_begin    = s.routed->edge_begin;
    auto const& nearest_edges = s.routed->nearest_edges;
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
  }

  /// The bounded search of a slice: cut into the stretches of a seeded sweep 0, into parts for a
  /// pair task that may stop between them, into the running bound's pieces, or launched whole or
  /// in the group. False when the task stops here.
  [[nodiscard]] bool search_bounded_slice(chunk_rows const& rows, routed_slice const& rs)
  {
    auto const& slice     = *rs.slice;
    auto const run        = rs.run;
    auto const first_run  = rs.first_run;
    auto const slice_rows = rs.rows;
    auto const m          = rs.m;
    auto const* rows_c    = rs.rows_c;
    auto const id_base    = rs.id_base;
    auto const* id_map    = rs.id_map;
    bounded_slice const sl =
      plan.f16_bounded
        ? bounded_slice{reinterpret_cast<std::uint16_t const*>(rows.compact) + slice.begin * dim,
                        reinterpret_cast<float const*>(rows.norms) + slice.begin,
                        slice_rows,
                        id_base,
                        nullptr,
                        rows_c,
                        m}
        : bounded_slice{reinterpret_cast<std::int8_t const*>(rows.compact) + slice.begin * dim,
                        reinterpret_cast<std::int32_t const*>(rows.norms) + slice.begin,
                        slice_rows,
                        id_base,
                        plan.rescore ? nullptr : id_map,
                        rows_c,
                        m};
    if (plan.stretch_sweep0 && sweep == 0) {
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
        piece.x      = static_cast<std::byte const*>(sl.x) + o * dim * (plan.f16_bounded ? 2 : 1);
        piece.x_sq   = static_cast<std::byte const*>(sl.x_sq) + o * 4;
        piece.n      = to - from;
        piece.id_base += o;
        if (piece.id_map != nullptr) { piece.id_map += o; }
        stretches[i].push_back(piece);
      }
      return true;
    }
    if (pair_step != nullptr && bound_pairs && flush_pairs) {
      // A bounded pair task reads a run's rows a part at a time: one run can close into more
      // pairs than the host pool holds, so it may stop between parts, as between runs.
      auto const part = std::max<std::int64_t>(1, *flush_pairs / std::max<std::int64_t>(1, m));
      auto const from = run == first_run ? std::min(pair_at.row, slice_rows) : 0;
      for (std::int64_t o = from; o < slice_rows;) {
        if (o > from) {
          check_group();
          if (holds_enough_to_stop()) {
            stopped_at = rest_of_chunk(run, o, pair_at.call_rows);
            break;
          }
        }
        auto const n = std::min(slice_rows - o, part);
        auto piece   = sl;
        piece.x      = static_cast<std::byte const*>(sl.x) + o * dim * (plan.f16_bounded ? 2 : 1);
        piece.x_sq   = static_cast<std::byte const*>(sl.x_sq) + o * 4;
        piece.n      = n;
        piece.id_base += o;
        if (piece.id_map != nullptr) { piece.id_map += o; }
        launch_bounded(piece);
        ++w.bounded_launches;
        w.bounded_padded += ((n + 127) / 128) * ((m + 127) / 128);
        group.push_back(piece);
        o += n;
      }
      return !stopped_at;
    }
    if (plan.running_bound_rows > 0) {
      for (std::int64_t o = 0; o < slice_rows;) {
        auto const n = std::min(slice_rows - o, w.running_piece - w.since_merge);
        auto piece   = sl;
        piece.x      = static_cast<std::byte const*>(sl.x) + o * dim * (plan.f16_bounded ? 2 : 1);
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
          if (plan.hold_codes_pairs) {
            hold_trim();
          } else {
            flush();
          }
          w.since_merge   = 0;
          w.running_piece = std::min<std::int64_t>(2 * w.running_piece, std::int64_t{1} << 22);
        } else if (group.size() >= plan.bounded_group) {
          check_group();
        } else {
          check_launch(piece);
        }
      }
      return true;
    }
    if (joins_group(m, slice_rows)) {
      deferred.push_back(sl);
    } else {
      launch_bounded(sl);
    }
    ++w.bounded_launches;
    w.bounded_padded += ((slice_rows + 127) / 128) * ((m + 127) / 128);
    group.push_back(sl);
    if (group.size() >= plan.bounded_group) {
      check_group();
    } else {
      check_launch(sl);
    }
    return true;
  }

  /// The exact radius search of a slice: its pairs are final when found.
  void search_radius_slice(routed_slice const& rs)
  {
    auto const& slice        = *rs.slice;
    auto const* rows_c       = rs.rows_c;
    auto const id_base       = rs.id_base;
    auto const* id_map       = rs.id_map;
    auto const& slice_view   = rs.slice_view;
    auto const& queries_view = rs.queries_view;
    ++w.plain_slices;
    // Same construction as the exhaustive radius path: a slice's in-range pairs are
    // final when produced, so they are appended, never folded, and there is no k. The
    // kernel numbers query rows within the gathered matrix; rows_c maps them back.
    auto edges = threshold_search(res,
                                  slice_view,
                                  queries_view,
                                  plan.search_radius,
                                  plan.ranked_metric,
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
        return;
      }
      if (keyed) {
        keep_keyed(left->view().data<std::int32_t>(),
                   edges.neighbors->view().data<std::int64_t>(),
                   edges.distances->view().data<float>(),
                   edges.n_edges);
        return;
      }
      found.left.push_back(std::move(left));
      found.neighbors.push_back(std::move(edges.neighbors));
      found.distances.push_back(std::move(edges.distances));
      note_radius_part(edges.n_edges);
    }
  }

  /// The ranked search of a slice, folded into each row's top k: screened, or the GEMM over FP32,
  /// FP16 or INT8 rows, made exact over a scanned corpus.
  void search_ranked_slice(chunk_rows const& rows, routed_slice const& rs)
  {
    auto const& slice        = *rs.slice;
    auto const slice_rows    = rs.rows;
    auto const m             = rs.m;
    auto const* rows_c       = rs.rows_c;
    auto const id_base       = rs.id_base;
    auto const* id_map       = rs.id_map;
    auto const k_eff         = rs.k_eff;
    auto const& slice_view   = rs.slice_view;
    auto const& queries_view = rs.queries_view;
    if (!plan.rescore && !plan.int8_search && !plan.f16_sweep0) { ++w.plain_slices; }
    if (!plan.rescore && !plan.int8_search && gemm_search_enabled() && w.slices_screen.open() &&
        vss::exact_screen_applies(plan.ranked_metric, m, slice_rows)) {
      bool worthwhile = true;
      vss::screened_topk_fold(res,
                              slice_view,
                              queries_view,
                              k_eff,
                              plan.ranked_metric,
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
      return;
    }

    // The GEMM-ranked search, as in the exhaustive fold: it also carries none of cuVS's
    // per-call device synchronization, which is paid here once per slice.
    auto const knn = [&] {
      if (plan.f16_sweep0) {
        vss::gather_bytes(s.probe.f16->data(),
                          dim * static_cast<std::int64_t>(sizeof(std::uint16_t)),
                          rows_c,
                          m,
                          routed_f16->data(),
                          stream);
        vss::gather_rows(s.probe.sqf->data(), 1, rows_c, m, routed_sqf->data(), stream);
        return vss::gemm_f16_topk(
          res,
          reinterpret_cast<std::uint16_t const*>(rows.compact) + slice.begin * dim,
          reinterpret_cast<float const*>(rows.norms) + slice.begin,
          slice_rows,
          routed_f16->data(),
          routed_sqf->data(),
          m,
          dim,
          k_eff,
          /*take_sqrt=*/false,
          mr);
      }
      if (plan.int8_search) {
        vss::gather_bytes(s.probe.i8->data(), dim, rows_c, m, routed_i8->data(), stream);
        vss::gather_int32(s.probe.sq->data(), rows_c, m, routed_sq->data(), stream);
        return vss::gemm_int8_topk(
          res,
          reinterpret_cast<std::int8_t const*>(rows.compact) + slice.begin * dim,
          reinterpret_cast<std::int32_t const*>(rows.norms) + slice.begin,
          slice_rows,
          routed_i8->data(),
          routed_sq->data(),
          m,
          dim,
          k_eff,
          plan.search_metric == cuvs::distance::DistanceType::L2SqrtExpanded && !plan.bounded,
          mr);
      }
      // A re-scored sweep 0 only sets each row's bound, so it keeps the GEMM.
      auto const ranked = plan.rescore ? plan.search_metric : plan.ranked_metric;
      return gemm_search_enabled() && vss::gemm_search_supports(ranked)
               ? vss::gemm_topk(res, slice_view, queries_view, k_eff, ranked, mr)
               : vss::brute_force_knn_untrimmed(
                   res, vss::brute_force_build(res, slice_view, ranked), queries_view, k_eff, mr);
    }();

    // Over a scanned corpus this sweep only sets each row's bound, the largest of its k
    // distances, so they are made exact first, read from the slice's rows. The accumulator
    // may then be out of order; only that largest distance is read before it is reset.
    if (plan.scan_f16) {
      auto const s = static_cast<std::size_t>(&slice - runs_of(rows.j).data());
      vss::exact_distances(routed_queries->data(),
                           nullptr,
                           knn.k,
                           knn.neighbors->view().data<std::int64_t>(),
                           knn.distances->mutable_view().data<float>(),
                           m * knn.k,
                           rows.scan_source(s),
                           dim,
                           stream,
                           mr,
                           nullptr,
                           0.f,
                           ip);
    }
    if (plan.half_intervals) {
      // The bound this sweep leaves is the largest of k upper ends.
      vss::half_interval_upper(knn.distances->mutable_view().data<float>(),
                               nullptr,
                               0,
                               nullptr,
                               bound_rounding(rows.j),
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
                        plan.rescore ? nullptr : id_map);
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
          res, slice_view, queries, plan.search_radius, plan.ranked_metric, mr, 0, count_only));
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

  /// Chunk @p j's cluster runs.
  [[nodiscard]] std::vector<chunk_cluster_run> const& runs_of(std::size_t j) const
  {
    return _op._chunk_cluster_runs[j];
  }

  /// The FP32 rows of corpus rows @p ids (distinct) into @p out, dim floats each, in that order,
  /// from wherever the corpus keeps them: the stored table, the side batches, or the corpus
  /// batches' FP32 column. Returns the seconds the reads took.
  double read_fp32_rows(std::vector<std::int64_t> const& ids, float* out)
  {
    return _op.fp32_rows().read(ids, out, stream, mr).seconds;
  }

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
  [[nodiscard]] float half_radius_filter_bound() const
  {
    auto const next = static_cast<double>(std::nextafter(plan.search_radius, INFINITY));
    auto const sums = 1.01 * static_cast<double>(dim + 4) * 0x1p-24;
    return std::nextafter(static_cast<float>(next * next * (1 + 2 * sums)), INFINITY);
  }

  /// The bound a radius join's filter over FLOAT16 lists runs under. A pair the re-score keeps
  /// (D <= plan.radius_bound) has its squared distance in exact arithmetic within D's rounding, the
  /// allowance half_radius_filter_bound() makes: the filter limit of this bound admits it.
  [[nodiscard]] float half_lists_filter_bound() const
  {
    auto const sums = 1.01 * static_cast<double>(dim + 4) * 0x1p-24;
    return std::nextafter(
      static_cast<float>(static_cast<double>(plan.radius_bound) * (1 + 2 * sums)), INFINITY);
  }

  void append_radius_pairs(vss::radius_pairs& kept)
  {
    if (kept.rows.size() == 0) { return; }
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
  /// corpus row's half copy (from the probe row's half copy with half_probe), and the open ones
  /// are logged for settle_half_radius(). With SIRIUS_VSS_HALF_EXACT_DISTANCES=1 and the distance
  /// read, every pair the rounding touched is open, so each reported distance is the FP32 one.
  void half_radius_flush()
  {
    if (!chunk_error) {
      throw std::logic_error(
        "[sirius_physical_vector_join_stream] candidates over half-rounded rows outlived "
        "their chunk");
    }
    auto const n               = w.buffer.pending;
    bool const exact_distances = [] {
      auto const* v = std::getenv("SIRIUS_VSS_HALF_EXACT_DISTANCES");
      return v != nullptr && std::string_view{v} == "1";
    }();
    auto const piece = std::min<std::int64_t>(n, kHalfRadiusFlushPiece);
    rmm::device_uvector<std::uint8_t> verdict(static_cast<std::size_t>(piece), stream, mr);
    for (std::int64_t first = 0; first < n; first += piece) {
      auto const count = std::min(piece, n - first);
      vss::half_verdicts(w.buffer.candidates->distances.data() + first,
                         w.buffer.candidates->ids.data() + first,
                         chunk_error_base,
                         chunk_error->data(),
                         plan.half_probe ? w.buffer.candidates->rows.data() + first : nullptr,
                         plan.half_probe ? s.probe.half_error->data() : nullptr,
                         static_cast<double>(vss::half_interval_widening(dim)),
                         vss::half_join_bound::radius(plan.search_radius),
                         exact_distances && !count_only && _request.score_read,
                         verdict.data(),
                         count,
                         stream);
      auto in = vss::take_verdict(*w.buffer.candidates,
                                  first,
                                  count,
                                  verdict.data(),
                                  static_cast<std::uint8_t>(vss::half_tier::verdict::in),
                                  plan.sqrt_at_end,
                                  stream,
                                  mr);
      w.half_radius_in += static_cast<std::int64_t>(in.rows.size());
      append_radius_pairs(in);
      auto open    = vss::take_verdict(*w.buffer.candidates,
                                    first,
                                    count,
                                    verdict.data(),
                                    static_cast<std::uint8_t>(vss::half_tier::verdict::open),
                                    false,
                                    stream,
                                    mr);
      auto const m = open.rows.size();
      if (m == 0) { continue; }
      auto const at = w.log.rows.size();
      w.log.rows.resize(at + m);
      w.log.ids.resize(at + m);
      w.log.distances.resize(at + m);
      w.log.exact.resize(at + m, 0);
      CUDF_CUDA_TRY(cudaMemcpyAsync(w.log.rows.data() + at,
                                    open.rows.data(),
                                    m * sizeof(std::int32_t),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      CUDF_CUDA_TRY(cudaMemcpyAsync(w.log.ids.data() + at,
                                    open.ids.data(),
                                    m * sizeof(std::int64_t),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      CUDF_CUDA_TRY(cudaMemcpyAsync(w.log.distances.data() + at,
                                    open.distances.data(),
                                    m * sizeof(float),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      stream.sync();
      w.log.logged += static_cast<std::int64_t>(m);
      if (settle_off_walk()) {
        if (w.log.rows.size() >= log_pairs / 2) { start_settle_off_walk(); }
      } else if (w.log.rows.size() >= log_pairs) {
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
    auto const total = w.log.rows.size();
    if (total > 0) {
      auto const from = std::chrono::steady_clock::now();
      std::vector<std::uint32_t> pairs(total);
      std::iota(pairs.begin(), pairs.end(), 0u);
      read_exact(pairs);
      std::vector<std::int32_t> rows;
      std::vector<std::int64_t> ids;
      std::vector<float> dist;
      select_settled(w.log.vectors(), rows, ids, dist);
      w.log.rows.clear();
      w.log.ids.clear();
      w.log.distances.clear();
      w.log.exact.clear();
      append_settled(rows, ids, dist);
      w.half_radius_seconds += since(from);
    }
    if (!last) { return; }
    report_half_radius();
    vss::free_storage(w.log.rows);
    vss::free_storage(w.log.ids);
    vss::free_storage(w.log.distances);
    vss::free_storage(w.log.exact);
  }

  /// The settled pairs of @p log within the radius, with the distances the answer reports.
  void select_settled(vss::log_vectors log,
                      std::vector<std::int32_t>& rows,
                      std::vector<std::int64_t>& ids,
                      std::vector<float>& dist) const
  {
    for (std::size_t i = 0; i < log.rows.size(); ++i) {
      auto const d = log.distances[i];
      if (!vss::half_tier::within_radius(d, plan.search_radius)) { continue; }
      rows.push_back(log.rows[i]);
      ids.push_back(log.ids[i]);
      dist.push_back(plan.sqrt_at_end ? std::sqrt(std::max(d, 0.f)) : d);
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
    return off_walk_switch && radius_join && pair_step != nullptr && !st.probe_rows_on_host &&
           _op._half_table != nullptr && _op._half_position_column.has_value();
  }

  /// Hands the full log to the settling thread and goes on with an empty one, after the settle
  /// before it has finished and its pairs have joined the answer. Each log is half the inline
  /// settle's, so the two together hold what one held.
  void start_settle_off_walk()
  {
    finish_settle_off_walk();
    auto const row_floats = static_cast<std::size_t>(dim);
    settle_off.make_buffers(settle_piece_rows() * row_floats,
                            settle_piece_pairs(),
                            _op._route_column ? settle_piece_rows() * row_floats : 0,
                            stream,
                            mr);
    if (_op._route_column && settle_probe_rows.empty()) { settle_probe_rows = block_corpus_rows(); }
    auto& job = settle_off.the_job();
    std::swap(job.rows, w.log.rows);
    std::swap(job.ids, w.log.ids);
    std::swap(job.distances, w.log.distances);
    std::swap(job.exact, w.log.exact);
    job.read_inline = false;
    settle_off.start([this] { run_settle_off_walk(); });
  }

  /// On the settling thread: the job's log settled into its kept pairs, unless a row of it is not
  /// in the stored table (then the pair thread settles it at the join).
  void run_settle_off_walk()
  {
    nvtx_scoped_range const range{"vj settle off walk"};
    auto& job         = settle_off.the_job();
    auto const from   = std::chrono::steady_clock::now();
    auto const reader = _op.fp32_rows();
    auto const table  = [&](std::int64_t id) {
      return vss::table_rows::is_table_locator(reader.place(id));
    };
    for (std::size_t i = 0; i < job.rows.size(); ++i) {
      if (!table(job.ids[i]) ||
          (_op._route_column && !table(settle_probe_rows[static_cast<std::size_t>(job.rows[i])]))) {
        job.read_inline = true;
        return;
      }
    }
    std::vector<std::uint32_t> pairs(job.rows.size());
    std::iota(pairs.begin(), pairs.end(), 0u);
    vss::log_vectors const log{job.rows, job.ids, job.distances, job.exact};
    read_exact_on(pairs, log, settle_off.stream(), &settle_off.buffers());
    select_settled(log, job.kept_rows, job.kept_ids, job.kept_distances);
    job.seconds = since(from);
  }

  /// On the pair thread: waits for the settle in flight, rethrowing its error, and adds its pairs
  /// to the answer.
  void finish_settle_off_walk()
  {
    auto const w0     = std::chrono::steady_clock::now();
    bool const waited = settle_off.wait();
    if (half_times()) { w.reads.off_walk_wait_seconds += since(w0); }
    if (!waited) { return; }
    auto& job = settle_off.the_job();
    if (job.read_inline) {
      auto const from = std::chrono::steady_clock::now();
      std::vector<std::uint32_t> pairs(job.rows.size());
      std::iota(pairs.begin(), pairs.end(), 0u);
      vss::log_vectors const log{job.rows, job.ids, job.distances, job.exact};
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

  /// The block's settle_row_cache, where its settles made one (debug only).
  void report_row_cache() const
  {
    if (!dbg || !row_cache_rows) { return; }
    std::fprintf(stderr,
                 "[vecjoin-phase] settle row cache: %zu rows kept in %.1f MiB of a %.1f MiB cap, "
                 "%lld rows taken from it, %lld probe rows read\n",
                 row_cache_rows->rows_held(),
                 static_cast<double>(row_cache_rows->bytes_held()) / 1048576.0,
                 static_cast<double>(row_cache_rows->cap_bytes()) / 1048576.0,
                 static_cast<long long>(w.reads.cached_rows),
                 static_cast<long long>(w.reads.probe_rows));
  }

  /// What fills the host pool when this block's settle row cache is made (debug only): the corpus
  /// batches there, the settle row caches, and the rest (the blocks' rows on the host, staging).
  void report_host_pool(cucascade::memory::fixed_size_host_memory_resource const* pool) const
  {
    if (!dbg || pool == nullptr) { return; }
    std::size_t corpus_host = 0, corpus_chunks = 0;
    if (_op._build_side && _op._build_side->repo() != nullptr && _op._corpus != nullptr) {
      auto const ids = _op._build_side->batch_ids();
      for (std::size_t j = 0; j < ids.size() && j < _op._corpus->num_chunks(); ++j) {
        auto batch = _op._build_side->repo()->get_data_batch_by_id(ids[j], 0);
        if (batch == nullptr) { continue; }
        auto ro = batch->to_read_only();
        if (ro.get_current_tier() != cucascade::memory::Tier::HOST || ro.get_data() == nullptr) {
          continue;
        }
        auto const& table =
          *ro.get_data()->cast<cucascade::host_data_representation>().get_host_table();
        if (table.allocation) {
          corpus_host += table.allocation->get_blocks().size() * table.allocation->block_size();
        }
        ++corpus_chunks;
      }
    }
    auto const used   = pool->get_total_allocated_bytes();
    auto const caches = _op._settle_cache_live.load();
    auto const gib    = [](std::size_t v) { return static_cast<double>(v) / 1073741824.0; };
    std::fprintf(stderr,
                 "[vecjoin-phase] host pool at a settle row cache's start: %.1f GiB allocated, "
                 "%.1f GiB reserved, %.1f GiB free; corpus batches %.1f GiB (%zu chunks), settle "
                 "row caches %.1f GiB, the rest %.1f GiB; this cache planned %.1f GiB\n",
                 gib(used),
                 gib(pool->get_total_reserved_bytes()),
                 gib(pool->get_available_memory()),
                 gib(corpus_host),
                 corpus_chunks,
                 gib(caches),
                 gib(used > corpus_host + caches ? used - corpus_host - caches : 0),
                 gib(_op._settle_cache_bytes));
  }

  /// The settles' wall time by step (SIRIUS_VSS_HALF_TIMES=1).
  void report_settle_steps() const
  {
    if (!half_times()) { return; }
    auto const& r = w.reads;
    std::fprintf(stderr,
                 "[vecjoin-phase] settle steps: total %.3f s = lock %.3f + sort %.3f + first "
                 "probe rows (list %.3f, read %.3f, keep %.3f) + prepare %.3f + finish %.3f (read "
                 "wait %.3f) + keep %.3f + order %.3f + corpus copy %.3f + probe rows (host %.3f, "
                 "of it read %.3f; copy %.3f) + score %.3f; pair thread waited %.3f s for "
                 "settles off the walk\n",
                 r.total_seconds,
                 r.lock_seconds,
                 r.sort_seconds,
                 r.first_list_seconds,
                 r.first_read_seconds,
                 r.first_keep_seconds,
                 r.prepare_seconds,
                 r.finish_seconds,
                 r.wait_seconds,
                 r.keep_seconds,
                 r.order_seconds,
                 r.corpus_copy_seconds,
                 r.probe_host_seconds,
                 r.probe_read_seconds,
                 r.probe_copy_seconds,
                 r.kernel_seconds,
                 r.off_walk_wait_seconds);
  }

  /// What this task's radius join over half-rounded rows logged and settled (debug only).
  void report_half_radius() const
  {
    if (!dbg) { return; }
    report_row_cache();
    std::fprintf(
      stderr,
      "[vecjoin-phase] half radius: %lld candidates, %lld in, %lld open, %lld open "
      "kept, %lld settles (%lld off the walk), %lld rows read (%lld from the table) in %.3f "
      "s, settle "
      "%.3f s over %lld pieces in %lld reads\n",
      static_cast<long long>(w.half_radius_candidates),
      static_cast<long long>(w.half_radius_in),
      static_cast<long long>(w.log.logged),
      static_cast<long long>(w.half_radius_kept),
      static_cast<long long>(w.half_radius_settles),
      static_cast<long long>(w.half_radius_off_walk),
      static_cast<long long>(w.reads.rows),
      static_cast<long long>(w.reads.table_rows),
      w.reads.seconds,
      w.half_radius_seconds,
      static_cast<long long>(w.reads.pieces),
      static_cast<long long>(w.reads.groups));
    if (_op._half_table != nullptr) {
      std::fprintf(
        stderr, "[vecjoin-phase] table rows so far: %s\n", _op._half_table->stats().c_str());
    }
    if (half_times()) {
      std::fprintf(
        stderr,
        "[vecjoin-phase] half radius settle times: sort %.3f s, corpus rows %.3f s "
        "(waited for %.3f s), order by probe row %.3f s, probe rows %.3f s, score %.3f s "
        "over %lld pieces in %lld reads\n",
        w.reads.sort_seconds,
        w.reads.seconds,
        w.reads.wait_seconds,
        w.reads.order_seconds,
        w.reads.probe_seconds,
        w.reads.kernel_seconds,
        static_cast<long long>(w.reads.pieces),
        static_cast<long long>(w.reads.groups));
    }
    report_settle_steps();
  }

  /// A pair task starts from the open pairs its block's earlier tasks logged and left unsettled.
  /// A copy: the block's log stays as it was for a retry of this task.
  void take_open_pairs()
  {
    auto const& open = st.carried_open;
    w.log.rows       = open.rows;
    w.log.ids        = open.ids;
    w.log.distances  = open.distances;
    w.log.exact      = open.exact;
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
    if (vss::contender_log::checks_on()) { w.log.check_pairs_once(); }
    auto& rows       = w.log.rows;
    auto& ids        = w.log.ids;
    auto& dist       = w.log.distances;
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
    enum : std::uint8_t { kOut, kIn, kOpen, kOpenExact };
    std::vector<std::uint8_t> state(total, kOut);

    // Host work only: no thread here touches the device.
    auto const n_threads = std::clamp<std::size_t>(vss::usable_cpus(), 1, 64);
    auto const over_rows = [&](auto const& body) {
      vss::run_lanes(n_threads,
                     [&](std::size_t t) { body(n * t / n_threads, n * (t + 1) / n_threads, t); });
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
          bool const in =
            settled || static_cast<std::size_t>(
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
    auto const read_before = w.reads.pairs;
    read_exact(open);
    auto const f0 = std::chrono::steady_clock::now();
    for (auto const i : open) {
      state[i] = kOpenExact;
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
                   w.ht_merge,
                   static_cast<long long>(w.ht_flushes),
                   w.ht_log_select,
                   w.ht_log_copy,
                   static_cast<long long>(w.ht_log_kept),
                   w.ht_log_prune,
                   w.ht_log_crowded,
                   w.ht_classify,
                   w.reads.seconds,
                   w.reads.probe_seconds,
                   static_cast<long long>(w.reads.probe_rows_moved),
                   static_cast<long long>(w.reads.pieces),
                   w.reads.kernel_seconds,
                   w.ht_final);
      report_settle_steps();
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
        static_cast<long long>(w.log.logged),
        total,
        n == 0 ? 0.0 : static_cast<double>(contenders) / static_cast<double>(n),
        open_rows,
        static_cast<long long>(w.reads.pairs - read_before),
        static_cast<long long>(read_before),
        static_cast<long long>(w.log.rows_settled_early),
        static_cast<long long>(w.log.prunes),
        static_cast<long long>(w.reads.rows),
        w.reads.seconds,
        static_cast<long long>(w.reads.table_rows),
        w.reads.table_seconds,
        static_cast<long long>(w.reads.probe_rows),
        std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count(),
        static_cast<long long>(w.log.cap_rows),
        static_cast<long long>(w.log.cap_read),
        static_cast<long long>(w.log.cap_dropped),
        w.log.cap_seconds,
        static_cast<long long>(w.log.cap_backoffs));
      report_row_cache();
      if (_op._half_table != nullptr) {
        std::fprintf(
          stderr, "[vecjoin-phase] table rows so far: %s\n", _op._half_table->stats().c_str());
      }
    }
    release_half_log();
  }

  /// A k-NN block past its walk: what only the walk reads goes, and the block gives the next
  /// block's walk its place while it settles (settle_beside_next_walk() of the operator).
  void settle_beside_next_walk()
  {
    if (pair_step != nullptr || join_in == nullptr || !join_in->block() ||
        !_op.topk_settle_overlap_planned()) {
      return;
    }
    s.routed.reset();
    w.buffer.candidates.reset();
    w.buffer.gap_limit.reset();
    s.probe.release_walk_only();
    routed_queries.reset();
    routed_i8.reset();
    routed_sq.reset();
    routed_f16.reset();
    routed_sqf.reset();
    chunk_error.reset();
    own_code_limit.reset();
    stream.sync();
    walk.synchronize_staging();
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
        if (s.probe.prefix_filter) {
          auto const t = s.probe.prefix_filter->counts();
          std::fprintf(
            stderr,
            "[vecjoin-phase] prefix filter (first %lld of %lld components): %lld "
            "two-stage pieces, %lld redone in one stage; one stage for %lld launches "
            "under the threshold, %lld after the switch-off%s, %lld with no prefix (%lld "
            "chunks outside half's range); %lld finite-limit pairs screened, %lld passed "
            "the prefix (%.4g%%), %lld the full width; %lld (row, slice) pairs with an "
            "infinite limit searched in one stage; projections %.3f s\n",
            static_cast<long long>(s.probe.prefix_filter->width()),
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
            t.pairs > 0 ? 100.0 * static_cast<double>(t.survivors) / static_cast<double>(t.pairs)
                        : 0.0,
            static_cast<long long>(t.kept),
            static_cast<long long>(t.infinite_rows),
            w.prefix_seconds);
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
      if (plan.gap_stats_on) { vss::add_gap_rescore_totals(w.gap_stats); }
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

    if (std::getenv("SIRIUS_VECTOR_JOIN_PRUNE_DEBUG") != nullptr) {
      std::fprintf(stderr,
                   "[vecjoin] batch: %lld probe rows x %ld probes, %zu of %zu corpus chunks "
                   "staged, %lld of %lld probe-row x corpus-row pairs scored (%.2f%%)\n",
                   static_cast<long long>(n_left),
                   static_cast<long>(plan.n_probes),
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
  /// The block's search plan. Only the routing and the plan of the task that prepares the block
  /// write it, through s.plan.
  search_plan const& plan;
  bool dbg;
  // Read once a task, so a test may set them per statement: the log's checks run at every append.
  bool off_walk_switch;
  std::size_t log_pairs;
  std::chrono::steady_clock::time_point phase_t0;
  // The gather buffers: a slice's probe rows as its search reads them.
  std::optional<rmm::device_uvector<float>> routed_queries;
  /// The walk's chunks: how they are staged, the next one and those read ahead of it.
  chunk_walk walk;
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
  /// A pair task's next chunk, left to be staged when its search starts: there was no room.
  bool prefetch_waits{false};
  /// Searches of a part of a slice's rows (search_slice_of_pair()), each reading its count back.
  std::int64_t radius_calls{0};
  int const exceptions_at_start{std::uncaught_exceptions()};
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
  /// The block's rows as corpus rows, for the settle's reads of their FP32 rows (read_exact()).
  std::vector<std::int64_t> settle_probe_rows;
  /// The FP32 rows this block's settles read by id (carried routes), made by its first settle.
  std::optional<settle_row_cache> row_cache_rows;
  std::mutex row_cache_made;
  /// The settle off the walk (start_settle_off_walk()). Declared last: it goes first, and its
  /// destructor waits for a settle still running, which reads the members above.
  off_walk_settler settle_off;
};

/// SIRIUS_VSS_JOIN_ACCOUNT=1 over a clustered join: a task's account (block_account), printed as
/// the task ends, however it ends, and added to the join's.
class sirius_physical_vector_join_stream::task_account {
 public:
  task_account(sirius_physical_vector_join_stream& op, ::cuda::stream_ref stream, long long block)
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
    cudaStreamSynchronize(_account->stream().get());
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
    } catch (rmm::out_of_memory const&) {
      read_ahead_off_if_held();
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

bool sirius_physical_vector_join_stream::topk_settle_overlap_planned() const
{
  return _topk_overlap_in_plan && topk_settle_overlap_possible();
}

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
  return planner().topk_settle_bytes(rows, rows_on_device);
}

std::size_t sirius_physical_vector_join_stream::topk_settle_held(std::size_t rows,
                                                                 bool rows_on_device) const
{
  return planner().topk_settle_held(rows, rows_on_device);
}

bool sirius_physical_vector_join_stream::settle_beside_next_walk(
  vector_join_stream_input const& input,
  ::cucascade::memory::memory_space& space,
  ::cuda::stream_ref stream,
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
    reservation          = space.make_reservation_upto(std::max(need, walk_room));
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
  swap.room         = settle.stream_reservation > settle.stream_allocated
                        ? settle.stream_reservation - settle.stream_allocated
                        : 0;
  swap.beside       = true;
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
  auto const* v                         = std::getenv("SIRIUS_VSS_BLOCK_OOM_CUT");
  // Pair tasks plan per-block state over the blocks as first cut, and only an admission cap makes
  // a finished task ask for the next one.
  char const* const why = v != nullptr && std::string_view{v} == "0" ? "SIRIUS_VSS_BLOCK_OOM_CUT=0"
                          : _pair_schedule        ? "pair tasks' blocks cannot be cut"
                          : !_admission->capped() ? "this join's blocks cannot be cut"
                          : _blocks[b].rows < 2 * kFewestRowsCut ? kTooFewRowsToCut
                          : _blocks.size() == _blocks.capacity() ? kCutAsOftenAsItMay
                                                                 : nullptr;
  return why;
}

void sirius_physical_vector_join_stream::cut_block_locked(std::size_t b,
                                                          vector_join_stream_input const& input,
                                                          char const* why)
{
  auto& block               = _blocks[b];
  auto const rows           = block.rows;
  auto [first, rest]        = block_planner::halve(block);
  auto const keep           = first.rows;
  block                     = std::move(first);
  std::size_t const rest_at = _blocks.size();
  _blocks.push_back(std::move(rest));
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

block_planner sirius_physical_vector_join_stream::planner() const
{
  block_shape shape;
  shape.corpus                = _corpus.get();
  shape.probe                 = _probe.get();
  shape.num_left              = _num_left;
  shape.right_total_rows      = _right_total_rows;
  shape.max_chunk_bytes       = _max_chunk_bytes;
  shape.max_probe_chunk_bytes = _max_probe_chunk_bytes;
  shape.max_corpus_chunk_rows = _max_corpus_chunk_rows;
  shape.clustered             = _centroids != nullptr;
  shape.n_clusters       = _centroids != nullptr ? static_cast<std::size_t>(_centroids->size()) : 0;
  shape.lists            = _lists != nullptr;
  shape.lists_exact_pin  = _lists != nullptr && _lists->exact_pin;
  shape.half_intervals   = _half_error_column.has_value();
  shape.prefix_filter    = _prefix_rotation != nullptr;
  shape.prefix_width     = _prefix_rotation ? _prefix_rotation->prefix() : 0;
  shape.carried_routes   = _route_column.has_value();
  shape.probe_splits     = _probe_splits != nullptr;
  shape.probe_read_bytes = _probe_read_bytes;
  shape.planned_blocks   = _planned_blocks;
  shape.widest_block_rows = _widest_block_rows;
  shape.gemm_search       = gemm_search_enabled();
  shape.scan_bounded      = scan_bounded_enabled();
  shape.settle_off_walk   = settle_off_walk_enabled();
  shape.read_ahead_depth  = chunk_read_ahead_on() ? chunk_read_ahead_depth() : 0;
  shape.block_tasks       = scanned_block_tasks();
  shape.pair_call_rows    = pair_call_rows(_request.dim);
  return block_planner{_request, shape};
}

vss::fp32_row_reader sirius_physical_vector_join_stream::fp32_rows() const
{
  vss::fp32_row_reader::sources from;
  from.dim = static_cast<std::size_t>(_request.dim);
  if (_half_position_column) { from.row_place = &_half_row_source; }
  if (_half_table != nullptr) {
    from.table = [table = _half_table.get()](std::vector<std::int64_t> const& rowids, float* out) {
      return table->read(rowids, out);
    };
  }
  from.side           = _exact_rows.get();
  from.side_chunk     = &_half_side_chunk;
  from.corpus         = _corpus.get();
  from.corpus_column  = _half_exact_column;
  from.chunk_row_base = &_chunk_row_base;
  return vss::fp32_row_reader{std::move(from)};
}

bool sirius_physical_vector_join_stream::probe_direct_enabled()
{
  auto const* v = std::getenv("SIRIUS_VSS_PROBE_DIRECT");
  return v == nullptr || std::string_view{v} != "0";
}

bool sirius_physical_vector_join_stream::block_rows_on_host() const
{
  return planner().block_rows_on_host();
}

std::size_t sirius_physical_vector_join_stream::estimate_for_rows(std::size_t n_left,
                                                                  bool with_routing,
                                                                  bool planning_a_block) const
{
  if (_request.search_mode == vss::vector_join_search_mode::index) {
    return index_join_estimate(n_left);
  }
  return planner().estimate_for_rows(n_left, with_routing, planning_a_block);
}

bool sirius_physical_vector_join_stream::scanned_model_applies() const
{
  return planner().scanned_model_applies();
}

std::size_t sirius_physical_vector_join_stream::probe_load_bytes(std::int64_t rows,
                                                                 bool on_device) const
{
  return planner().probe_load_bytes(rows, on_device);
}

sirius_physical_vector_join_stream::block_bytes
sirius_physical_vector_join_stream::scanned_block_estimate(std::size_t n_left, std::size_t k) const
{
  return planner().scanned_block_estimate(n_left, k);
}

std::size_t sirius_physical_vector_join_stream::no_history_peak_memory_estimate(
  const input_stats& stats) const
{
  // cuVS's on-demand search scratch is not modelled here.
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
