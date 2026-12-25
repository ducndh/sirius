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

#include "cuda/vss/cudf_raft_interop.hpp"
#include "op/scan/deferred_splits.hpp"
#include "op/sirius_physical_operator.hpp"
#include "op/sirius_physical_partition_consumer_operator.hpp"
#include "op/vector_join_block_planner.hpp"
#include "telemetry/data_batch_probe.hpp"
#include "vss/contender_log.hpp"
#include "vss/fp32_row_reader.hpp"
#include "vss/join_result_shaping.hpp"
#include "vss/pair_schedule.hpp"
#include "vss/table_rows.hpp"
#include "vss/vector_join.hpp"
#include "vss/vector_join_materialized_side.hpp"

#include <cudf/column/column_view.hpp>

#include <raft/core/device_resources.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <cucascade/data/data_batch.hpp>
#include <cucascade/data/data_repository.hpp>
#include <cuvs/distance/distance.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace duckdb {
class SiriusContext;
}  // namespace duckdb

namespace sirius::scan_manager {
class sirius_scan_manager;
struct pinned_entry;
}  // namespace sirius::scan_manager

namespace cucascade {
class data_batch;
namespace memory {
class reservation;
}  // namespace memory
}  // namespace cucascade

namespace sirius::vss {
struct cluster_lists;
}  // namespace sirius::vss

namespace sirius::op {

struct vector_join_index_state;

/// Under SIRIUS_VECTOR_JOIN_PHASE_DEBUG only: a phase line with a scope's wall time as it ends. One
/// that ends in an exception says so, since the engine retries those and their time counts too.
class vector_join_debug_wall_time {
 public:
  explicit vector_join_debug_wall_time(char const* name)
    : _name(std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr ? name : nullptr)
  {
    if (_name != nullptr) {
      _exceptions = std::uncaught_exceptions();
      _start      = std::chrono::steady_clock::now();
    }
  }
  ~vector_join_debug_wall_time()
  {
    if (_name == nullptr) { return; }
    std::fprintf(stderr,
                 "[vecjoin-phase] %-22s %8.3f s%s\n",
                 _name,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - _start).count(),
                 std::uncaught_exceptions() > _exceptions ? " (threw)" : "");
  }
  vector_join_debug_wall_time(vector_join_debug_wall_time const&)            = delete;
  vector_join_debug_wall_time& operator=(vector_join_debug_wall_time const&) = delete;

 private:
  char const* _name;
  int _exceptions{0};
  std::chrono::steady_clock::time_point _start;
};

/// SIRIUS_VSS_JOIN_ACCOUNT=1: where a scanned clustered join's block tasks spend their wall time.
/// The task thread is always in exactly one stage, so a block's stage seconds sum to its wall.
/// Stages that issue device work end with a stream synchronize, so asynchronous kernels count
/// in the stage that issued them; the FP16 filter kernels are also timed with events, which gives
/// their device time apart from the host time around them. Reader figures are the read-ahead
/// thread's own; file and copy figures are the process's spilled-batch reads during the block.
struct vector_join_account {
  enum stage : int {
    probe_load,
    routing,
    setup,
    first_bound,
    chunk_wait,
    chunk_stage,
    filter,
    rescore_trim,
    merge,
    pairs_to_host,
    rev_route,
    rev_first,
    rev_filter,
    rev_merge,
    finish,
    results,
    other,
    n_stages
  };
  static char const* name(int s);
  [[nodiscard]] static bool enabled();

  std::array<double, n_stages> seconds{};
  double wall{0};
  double filter_gpu{0};
  double rev_filter_gpu{0};
  std::uint64_t filter_launches{0};
  std::uint64_t rev_filter_launches{0};
  double reader_busy{0};
  double reader_idle{0};
  std::uint64_t reader_reads{0};
  double file_s{0};
  double copy_wait_s{0};
  std::uint64_t file_bytes{0};
  std::uint64_t chunks{0};
  std::uint64_t stage_fallbacks{0};

  void add(vector_join_account const& o);
  /// key=value fields, the same for a block line and the join line.
  [[nodiscard]] std::string fields() const;
};

/// A join's block accounts summed, and the span from its first task's start to its last's end.
struct vector_join_account_totals {
  std::mutex mutex;
  vector_join_account sum;
  std::uint64_t tasks{0};
  std::uint64_t threw{0};
  double threw_seconds{0};
  bool any{false};
  std::chrono::steady_clock::time_point first_start;
  std::chrono::steady_clock::time_point last_end;
};

/// Pinned host blocks a join's waiting pairs move to when a flush would not fit the device, kept
/// for its later tasks: the first use pays to pin them. They sit outside the host pool, beside it,
/// and are freed with the operator. All of a join's tasks draw on one count of what is pinned.
class host_pair_block_pool {
 public:
  host_pair_block_pool() = default;
  ~host_pair_block_pool() { release(); }
  host_pair_block_pool(host_pair_block_pool const&)            = delete;
  host_pair_block_pool& operator=(host_pair_block_pool const&) = delete;

  /// A block, or nullptr when pinning another would take what is pinned past @p budget_bytes.
  [[nodiscard]] void* take(std::size_t budget_bytes);
  void give_back(void* block);
  void release();

 private:
  std::mutex _mutex;
  std::vector<void*> _free;
  std::size_t _pinned{0};
};

/**
 * @brief One corpus chunk made device-resident for the duration of a single fold step.
 *
 * @c owner is null when the chunk was already device-resident (GPU-tier pin); otherwise it
 * holds the staged copy alive and releases it when the fold step drops it, which is what
 * bounds device memory to the chunks in flight rather than the whole corpus.
 */
struct staged_vector_chunk {
  cudf::column_view view;
  std::shared_ptr<::cucascade::data_batch> owner;
  /// Held only when @c view points into a batch this chunk does not own -- a build-side batch
  /// that was already device-resident. The shared lock is what stops the downgrade executor
  /// spilling that batch out from under the fold; dropping it ends the borrow.
  std::optional<::cucascade::read_only_data_batch> reader;
  /// A staged copy this chunk made itself rather than through a data batch.
  std::unique_ptr<rmm::device_buffer> buffer;
  /// The chunk as its batch stores it when that is half precision (IEEE half bits, read from the
  /// batch's file): the rows @c view was widened from, starting @c half_values_at bytes in. Kept
  /// for the filter, which would otherwise round @c view back to this; null in every other case.
  std::unique_ptr<rmm::device_buffer> half;
  std::size_t half_values_at{0};
};

/// A staged chunk and, when its bytes are still to be read, the read (see
/// vector_chunk_source::stage_deferred).
struct deferred_vector_chunk {
  staged_vector_chunk chunk;
  std::function<void()> fill;
};

/**
 * @brief Where the streamed (corpus) side's chunks come from.
 *
 * The fold loop only needs "hand me chunk i, device-resident, and take it back when I am
 * done". Isolating that behind this interface is what lets the corpus live on the GPU, in
 * host memory, or -- later -- behind an ordinary child scan, without the fold changing.
 */
class vector_chunk_source {
 public:
  vector_chunk_source()                                      = default;
  vector_chunk_source(const vector_chunk_source&)            = delete;
  vector_chunk_source& operator=(const vector_chunk_source&) = delete;
  virtual ~vector_chunk_source()                             = default;

  [[nodiscard]] virtual std::size_t num_chunks() const = 0;

  /// Make chunk @p i device-resident in @p space. Called once per chunk per left batch.
  virtual staged_vector_chunk stage(std::size_t i,
                                    ::cucascade::memory::memory_space& space,
                                    ::cuda::stream_ref stream) = 0;

  /// As stage(), except that the chunk's bytes may not be in yet: @c fill, when set, reads them
  /// into the copy stage_deferred() allocated and may run on another thread. The chunk is not to
  /// be used, nor dropped, before @c fill has returned. Device memory is accounted to the thread
  /// that allocates it, so the allocation stays with the caller and only the read moves.
  virtual deferred_vector_chunk stage_deferred(std::size_t i,
                                               ::cucascade::memory::memory_space& space,
                                               ::cuda::stream_ref stream)
  {
    return deferred_vector_chunk{stage(i, space, stream), nullptr};
  }

  /// As stage(), for the chunk a task holds for its whole run (its probe batch). The copy is
  /// allocated on @p stream, the task's own, so it draws on the reservation the task was admitted
  /// with -- the memory estimate already counts this chunk -- rather than committing a second.
  virtual staged_vector_chunk stage_for_task(std::size_t i,
                                             ::cucascade::memory::memory_space& space,
                                             ::cuda::stream_ref stream)
  {
    return stage(i, space, stream);
  }

  /// This source is the join's corpus, whose reads the session counts.
  virtual void count_reads() {}

  /// True when staging performs a host-to-device copy, i.e. the data is not resident.
  [[nodiscard]] virtual bool is_streaming() const = 0;

  /// Rows in chunk @p i, and its device footprint, both without staging it. The memory
  /// estimate has to size a task before any copy happens.
  [[nodiscard]] virtual std::size_t chunk_rows(std::size_t i) const  = 0;
  [[nodiscard]] virtual std::size_t chunk_bytes(std::size_t i) const = 0;

  /// Row @c row of chunk @c chunk.
  using chunk_row = vss::chunk_row;

  /// Copies single rows of FLOAT list column @p column of the chunks' batches to host memory:
  /// out[i * dim ...] receives @p rows[i], which are ordered by chunk. For a source whose chunks
  /// are batches with further columns (a corpus stored in half precision beside its FP32 rows);
  /// the rows come from wherever each batch is, a spilled one's from its file, a row per read.
  /// Device memory is taken on the calling thread only. Returns the seconds spent reading.
  virtual double read_rows(std::size_t /*column*/,
                           std::vector<chunk_row> const& /*rows*/,
                           float* /*out*/,
                           ::cuda::stream_ref /*stream*/,
                           rmm::device_async_resource_ref /*mr*/)
  {
    throw std::logic_error("this chunk source does not read single rows");
  }
};

/// GPU-tier pin: chunks are already device-resident, so staging is a no-op view.
std::unique_ptr<vector_chunk_source> make_gpu_pinned_chunk_source(
  const sirius::scan_manager::pinned_entry& pin,
  const std::string& column,
  ::cucascade::memory::memory_space& space);

/// HOST-tier pin: each chunk is copied device-side on demand and released after the fold
/// step, which is what makes the corpus side out-of-core.
std::unique_ptr<vector_chunk_source> make_host_pinned_chunk_source(
  const sirius::scan_manager::pinned_entry& pin,
  const std::string& column,
  const telemetry::batch_telemetry_info& telemetry_info);

/// Cluster lists: chunks are fixed-size spans of the cluster-ordered copy, viewed in place on the
/// GPU tier and copied block by block from pinned host memory on the HOST tier.
std::unique_ptr<vector_chunk_source> make_cluster_lists_chunk_source(
  const sirius::vss::cluster_lists& lists, duckdb::SiriusContext* ctx = nullptr);

/// Build phase: chunks are the batches a child scan deposited in the join's build port, taken
/// in the buffer's snapshot order. A batch the downgrade executor has spilled is brought back
/// device-side for the fold step and released after it, exactly as a HOST-tier pin chunk is;
/// one still resident is viewed in place.
std::unique_ptr<vector_chunk_source> make_materialized_chunk_source(
  sirius::vss::materialized_side_buffer& buffer,
  std::size_t column_index,
  std::int64_t dim,
  const telemetry::batch_telemetry_info& telemetry_info,
  duckdb::SiriusContext* ctx = nullptr);

/// The first and last values of INT32 column @p column_index in each batch of @p buffer's
/// snapshot, in its order, read where each batch is (an empty batch gives INT32_MAX for both);
/// none when a batch's column is not a non-null INT32 column or cannot be read.
std::optional<std::vector<std::array<std::int32_t, 2>>> materialized_column_ends(
  sirius::vss::materialized_side_buffer const& buffer, std::size_t column_index);

/// How many of one join's tasks may exist at once. Lists kept on the device are outside what the
/// engine can move to make room. A task that runs out of memory beside them is requeued and the
/// next ones start, each holding what it has made while it waits for memory none of them can free,
/// so the join stops for good even on one pipeline thread. Each task's input carries a ticket,
/// which rides on its output to the materialize stage; released there, it makes room and re-arms
/// the operator.
struct vector_join_admission {
  std::mutex mutex;
  std::size_t limit{std::numeric_limits<std::size_t>::max()};
  std::size_t in_flight{0};
  /// Tasks that gave up their place to settle beside the next task's walk, at most one.
  std::size_t settling{0};
  std::weak_ptr<pipeline::sirius_pipeline> pipeline;
  /// Called, under the mutex, for a place given back that was not held, and as the admission goes
  /// with places still counted.
  std::function<void()> on_unbalanced;

  /// Gives back one of @p count's places; one not held is reported, not taken.
  void give_back(std::size_t& count)
  {
    if (count == 0) {
      if (on_unbalanced) { on_unbalanced(); }
      return;
    }
    --count;
  }
  ~vector_join_admission()
  {
    if ((in_flight != 0 || settling != 0) && on_unbalanced) { on_unbalanced(); }
  }

  [[nodiscard]] bool capped() const noexcept
  {
    return limit != std::numeric_limits<std::size_t>::max();
  }
};

/**
 * @brief The input handed to one sirius_physical_vector_join_stream::execute() call.
 *
 * One task per left (query) batch, not per (left, right) pair: the task streams every
 * right batch through a running top-k fold, so the pair grid is walked inside execute()
 * instead of being handed out as separate tasks. A threshold join over a re-read corpus runs each
 * probe block as a build task and a walk over the chunks it needs, which may stop early to let its
 * pairs out and be resumed where it stopped (see set_pair_step()).
 */
/// Task input: which left (probe) batch this task searches. The probe batch itself stays idle in
/// the "default" port until execute() stages it, so the engine can spill it meanwhile.
class vector_join_stream_input : public operator_data {
 public:
  vector_join_stream_input(std::size_t left_idx,
                           std::size_t estimated_bytes,
                           std::optional<std::size_t> block = std::nullopt)
    : _left_idx(left_idx), _estimated_bytes(estimated_bytes), _block(block)
  {
  }

  [[nodiscard]] operator_data_type get_type() const override { return operator_data_type::BASE; }

  void prepare_for_processing(const ::cucascade::memory::memory_space* requested_memory_space,
                              ::cuda::stream_ref /*stream*/) override
  {
    _gpu_memory_space = const_cast<::cucascade::memory::memory_space*>(requested_memory_space);
  }

  [[nodiscard]] std::size_t get_estimated_size_in_bytes() const override
  {
    return _estimated_bytes;
  }

  /// Pair counts differ by block, so a light task's peak must not size a heavy one below what its
  /// own rows are known to hold.
  [[nodiscard]] std::size_t get_estimated_working_set_size_in_bytes() const override
  {
    return _estimated_bytes;
  }
  [[nodiscard]] bool working_set_floors_reservation() const override { return true; }

  [[nodiscard]] ::cucascade::memory::memory_space* get_gpu_memory_space() const
  {
    return _gpu_memory_space;
  }

  void set_estimated_bytes(std::size_t bytes) const { _estimated_bytes = bytes; }

  /// Index of this task's left batch; also the output partition, so the materialize
  /// stage can gather that batch's left columns.
  [[nodiscard]] std::size_t left_idx() const { return _left_idx; }

  /// Set when the task searches a block of probe rows (sirius_physical_vector_join_stream's
  /// probe blocks) rather than one left batch.
  [[nodiscard]] std::optional<std::size_t> block() const { return _block; }

  /// The task's place under vector_join_admission, if the join is capped.
  void set_ticket(std::shared_ptr<void> ticket) { _ticket = std::move(ticket); }
  [[nodiscard]] std::shared_ptr<void> const& ticket() const { return _ticket; }

  /// Set when the join runs in pair tasks: which step of its schedule this task is. It stays as it
  /// is across retries, so a retry starts where the task did.
  void set_pair_step(vss::pair_schedule::step step) { _pair_step = step; }
  [[nodiscard]] std::optional<vss::pair_schedule::step> const& pair_step() const
  {
    return _pair_step;
  }

  /// Set on the one task that builds the lists of a corpus the join scanned.
  void set_builds_lists() { _builds_lists = true; }
  [[nodiscard]] bool builds_lists() const { return _builds_lists; }
  /// What that build holds says nothing about a search task.
  [[nodiscard]] bool exclude_from_memory_history() const noexcept override { return _builds_lists; }

  /// A pair task's attempts that ran out of device memory: how many, the largest reservation one
  /// held, the queries that had ended by the last one, and since when no attempt had more and
  /// nobody else held any. The task's retries share its input.
  struct memory_shortage {
    int attempts{0};
    std::size_t most_held{0};
    std::uint64_t queries_ended{0};
    std::chrono::steady_clock::time_point stuck_since;
  };
  [[nodiscard]] memory_shortage& shortage() const { return _shortage; }

 private:
  mutable memory_shortage _shortage;
  std::optional<vss::pair_schedule::step> _pair_step;
  bool _builds_lists{false};
  std::size_t _left_idx;
  ::cucascade::memory::memory_space* _gpu_memory_space = nullptr;
  /// Lowered when the block is cut, so the retry asks for its first half's need.
  mutable std::size_t _estimated_bytes;
  std::optional<std::size_t> _block;
  std::shared_ptr<void> _ticket;
};

/// The join's output for the materialize stage, holding the task's admission ticket until that
/// stage is done with it.
class vector_join_stream_output : public partitioned_operator_data {
 public:
  vector_join_stream_output(std::vector<std::shared_ptr<::cucascade::data_batch>> data_batches,
                            std::size_t partition_idx,
                            std::shared_ptr<void> ticket)
    : partitioned_operator_data(
        std::move(data_batches), partition_idx, partition_placement::unpinned(partition_idx + 1)),
      _ticket(std::move(ticket))
  {
  }

 private:
  std::shared_ptr<void> _ticket;
};

/// The output of a task over a probe block: one batch per left batch the block touched, each
/// partitioned by that left batch. Its pairs' left rows are rows of that batch.
class vector_join_stream_block_output : public partitioned_operator_data {
 public:
  vector_join_stream_block_output(
    std::vector<std::shared_ptr<::cucascade::data_batch>> data_batches,
    std::vector<std::size_t> partitions,
    std::shared_ptr<void> ticket)
    : partitioned_operator_data(std::move(data_batches),
                                partitions.front(),
                                partition_placement::unpinned(partitions.front() + 1)),
      _partitions(std::move(partitions)),
      _ticket(std::move(ticket))
  {
  }

  /// The left batch of each of get_data_batches(), in order.
  [[nodiscard]] std::vector<std::size_t> const& partitions() const { return _partitions; }

 private:
  std::vector<std::size_t> _partitions;
  std::shared_ptr<void> _ticket;
};

/**
 * @brief The search of a vector join: for each probe row, its k nearest corpus rows or every corpus
 * row within eps, over every corpus row or over the clusters nearest the probe row.
 *
 * docs/vector_join.md defines the terms used here (block, chunk, slice, sweep, bound, settle,
 * general mode, cluster-ordered mode).
 *
 * Setup, once a join (vector_join_setup.cpp): opens the two sides, each a pinned table, cluster
 * lists or the batches of a scan, builds the lists of a scanned corpus where the plan asks for them
 * (a task of its own), and cuts the probe into blocks sized to the device.
 *
 * A top-k task takes one block, or one probe batch of a join not cut into blocks, keeps the k
 * nearest so far of each of its rows, and folds one corpus chunk after another into them, so its
 * device memory does not grow with the corpus. A threshold join instead runs as pair tasks where
 * the request allows it: one block's rows against a run of chunks, stopping and going on where it
 * stopped once it holds as many pairs as it may. Without clusters a task searches every chunk
 * (vector_join_exhaustive_search.cpp); with them, the slices of the clusters its rows are routed to
 * (clustered_search, vector_join_block_task.hpp).
 *
 * A clustered search filters in half precision or INT8 under each row's bound and scores what
 * passes from the FP32 rows. In the general mode the corpus itself is in half precision: the filter
 * and the scores give intervals, a contender log keeps the pairs they leave open, and a settle
 * reads those pairs' FP32 rows.
 *
 * Every task owns its results; what tasks share (the blocks, the setup, the spare buffers) is under
 * _op_mutex or a lock of its own. An attempt that runs out of device memory leaves no result, and
 * the engine runs its input again: the block whole, cut in two, or refused (admit_block(),
 * note_block_out_of_memory(), note_pair_out_of_memory()).
 *
 * Output is `[left_row INT32, neighbor_id INT64, distance FLOAT32]` (or one BIGINT pair count
 * under a pushed-down count), partitioned by left batch index, which is what the materialize
 * stage reads.
 */
class sirius_physical_vector_join_stream : public sirius_physical_partition_consumer_operator {
 public:
  static constexpr const SiriusPhysicalOperatorType TYPE =
    SiriusPhysicalOperatorType::VECTOR_JOIN_STREAM;

  [[nodiscard]] sirius::OrderPreservationType output_order_preservation() const override
  {
    return sirius::OrderPreservationType::NO_ORDER;
  }

  /// Holds the centroids it searches by, for the life of the plan.
  void hold_centroids(std::shared_ptr<const cudf::column> centroids)
  {
    _held_centroids = std::move(centroids);
  }

  /// The lists over the pinned corpus the plan found, null when there are none, and the centroids
  /// they were built under being the ones the operator was made with.
  void hold_lists(std::shared_ptr<const sirius::vss::cluster_lists> lists)
  {
    _held_lists = std::move(lists);
  }

  /// @param build_side  When non-null the corpus comes from this operator's build port -- a
  ///                    child scan materialized by the build phase -- instead of a pinned
  ///                    catalog table, and the buffer is the row order both this operator and
  ///                    materialize resolve neighbour ids against.
  /// @param sirius_ctx  Where the clustered path reports what it pruned. Only the planner can
  ///                    resolve it, as with @p centroids; null on the exhaustive path, which
  ///                    prunes nothing.
  sirius_physical_vector_join_stream(
    duckdb::vector<sirius::logical_type> types,
    duckdb::idx_t estimated_cardinality,
    sirius::vss::vector_join_request request,
    sirius::scan_manager::sirius_scan_manager* scan_manager,
    std::shared_ptr<sirius::vss::materialized_side_buffer> build_side = nullptr,
    std::shared_ptr<sirius::vss::materialized_side_buffer> probe_side = nullptr,
    const cudf::column* centroids                                     = nullptr,
    duckdb::SiriusContext* sirius_ctx                                 = nullptr);

  [[nodiscard]] const sirius::vss::vector_join_request& request() const { return _request; }

  /// The probe's scan defers its plain splits to @p splits (op::scan::deferred_splits): each task
  /// reads the probe rows it searches from the table when it starts, through the scan, instead of
  /// from batches the scan parked. Splits the scan did not defer arrive parked, as without this.
  void read_probe_from_source(std::shared_ptr<op::scan::deferred_splits> splits)
  {
    _probe_splits = std::move(splits);
  }

  void build_pipelines(pipeline::sirius_pipeline& current,
                       pipeline::sirius_meta_pipeline& meta_pipeline) override;

  // -----------------------------
  // Source interface
  // -----------------------------
  bool is_source() const override { return true; }

  //! The build-side CONCAT feeds the corpus into the "build" port; everything else is the probe.
  [[nodiscard]] std::string_view input_port_for(
    sirius_physical_operator const& producer) const override;

  std::optional<task_creation_hint> get_next_task_hint() override;
  [[nodiscard]] bool all_ports_empty() override;
  std::unique_ptr<operator_data> get_next_task_input_data() override;

  // -----------------------------
  // Execution
  // -----------------------------
  /// Streams every right batch through this left batch's running top-k fold and
  /// returns the finished `[n_left * k]` result.
  std::unique_ptr<operator_data> execute(const operator_data& input_data,
                                         ::cuda::stream_ref stream) override;
  /// Thrown by a search that filters in half precision at a corpus row past half's range, with
  /// _searches_fp32 set: execute() runs the task again.
  struct row_past_half_range : std::runtime_error {
    using std::runtime_error::runtime_error;
  };
  /// One run of execute().
  std::unique_ptr<operator_data> execute_once(const operator_data& input_data,
                                              ::cuda::stream_ref stream);
  /// execute_once()'s work; execute_once() adds a probe block's admission and what its running out
  /// of memory changes.
  std::unique_ptr<operator_data> execute_task(const operator_data& input_data,
                                              ::cuda::stream_ref stream);
  /// execute() for a pair task: execute_task(), then note_pair_out_of_memory() where it ran out.
  std::unique_ptr<operator_data> execute_pair_step(vector_join_stream_input const& input,
                                                   ::cucascade::memory::memory_space& space,
                                                   ::cuda::stream_ref stream);

  /// The device as a probe block's attempt found it once its reservation was made.
  struct block_admission {
    /// The block's modeled peak (estimate_for_rows()).
    std::size_t need{0};
    std::size_t reservation{0};
    /// Charged outside any reservation, and other tasks' reservations.
    std::size_t outside{0};
    std::size_t others{0};
    /// The most a reservation could be: the device less what no reservation covers.
    std::size_t most{0};
    /// The reservation is all the device the block could be given: no other task held one, and
    /// what was free went to it.
    bool whole_device{false};
  };
  /// What the task on @p stream was given of @p space, @c need left at 0.
  [[nodiscard]] static block_admission read_admission(::cucascade::memory::memory_space& space,
                                                      ::cuda::stream_ref stream);
  /// Admits probe block @p block: compares its modeled peak with what its reservation and the
  /// device can give it. One that cannot fit even with the whole device is cut before it reads a
  /// row (rmm::out_of_memory, so the engine runs its first half), unless it cannot be cut. Takes
  /// _op_mutex.
  block_admission admit_block(vector_join_stream_input const& input,
                              ::cucascade::memory::memory_space& space,
                              ::cuda::stream_ref stream);
  /// After probe block @p input's attempt ran out of memory. One that held less than the device
  /// could give it is left to the engine's retry with a larger reservation. One that held all of
  /// it is cut in two (its first half stays, the rest becomes a new block); it is retried as it is
  /// once first if memory nobody reserved grew during the attempt, which may go again. One that
  /// cannot be cut throws a std::runtime_error naming the block size. Takes _op_mutex.
  void note_block_out_of_memory(vector_join_stream_input const& input,
                                block_admission const& admitted,
                                ::cucascade::memory::memory_space& space,
                                ::cuda::stream_ref stream,
                                bool split_read);
  /// The same for a pair task, whose block is never cut: the engine retries it as often as it does
  /// any task. One that for kPairShortagePatience had all the device could give it, while no other
  /// query ran, throws a std::runtime_error instead: nothing is left that could free memory for it.
  /// @return what failed, naming the block size, for the error the last retry ends with. Takes
  /// _op_mutex.
  static constexpr std::chrono::seconds kPairShortagePatience{10};
  std::string note_pair_out_of_memory(vector_join_stream_input const& input,
                                      block_admission const& admitted,
                                      std::size_t max_bytes);
  /// Device bytes a probe block of @p rows read from the probe's table holds while it loads: one
  /// split's read, and the block's rows when it keeps them on the device. 0 for a parked probe.
  [[nodiscard]] std::size_t probe_load_bytes(std::int64_t rows, bool on_device) const;
  /// Cuts probe block @p input, which found once it ran that it needs more than the device can
  /// give it (@p why), before it read a chunk: rmm::out_of_memory, so the engine runs its first
  /// half. Returns, leaving the block to run as it is, where it cannot be cut. Takes _op_mutex.
  void cut_block_short_of_room(vector_join_stream_input const& input, char const* why);
  /// Why block @p b cannot be cut, or null. Caller holds _op_mutex.
  [[nodiscard]] char const* block_cut_refusal_locked(std::size_t b) const;
  /// Cuts block @p b in two: its first half stays at @p b, the rest becomes a new block, and
  /// @p input asks for the first half's need. Caller holds _op_mutex.
  void cut_block_locked(std::size_t b, vector_join_stream_input const& input, char const* why);

  /// Routes the finished result to the materialize stage under its left batch index.
  void sink(const operator_data& output_data, ::cuda::stream_ref stream) override;

  [[nodiscard]] std::size_t no_history_peak_memory_estimate(
    const input_stats& stats) const override;

  std::string params_to_string() const override;

  /// The scanned corpus's vector column holds half-rounded rows that need not equal the FP32 rows
  /// they were made from: each batch carries those in column @p exact_column and each row's
  /// rounding error |x - half(x)| in FLOAT column @p error_column (see
  /// sirius_physical_vector_cluster_label::store_half_with_exact()).
  ///
  /// The join then returns, for each probe row, the same k neighbours as over the FP32 rows (up
  /// to which of several pairs tied at the k-th distance it keeps), having read the half rows on
  /// every pass and single FP32 rows only for the pairs the rounding leaves open. A reported
  /// distance is the FP32 one for a pair whose row was read and otherwise the distance to the
  /// half-rounded row (from the probe row's half copy, except in a radius join without carried
  /// routes, which uses the FP32 probe row), within the rounding errors of the rows it was
  /// computed from. Which pairs of a top-k join are read depends on when the contender log is
  /// pruned, so a pair's reported distance can change between runs. Distances, and the order of a
  /// row's neighbours by them, are not those of a join over the FP32 rows unless
  /// SIRIUS_VSS_HALF_EXACT_DISTANCES=1 has every reported pair's row read.
  void half_corpus_columns(std::size_t exact_column, std::size_t error_column)
  {
    _half_exact_column = exact_column;
    _half_error_column = error_column;
  }

  /// The corpus is scanned in full precision, and @p seen is set, before the join plans its blocks,
  /// when one of its rows has a NaN component or a norm half precision does not hold: the join
  /// then searches it in FP32, as SIRIUS_VSS_SCAN_BOUNDED=0 has it do.
  void rows_past_half_range(std::shared_ptr<std::atomic<bool> const> seen)
  {
    _rows_past_half_range = std::move(seen);
  }

  /// Whether, as far as the plan can tell, the bounded half-precision search answers an L2 join
  /// of @p request over a scanned corpus of @p n_clusters clusters: a threshold join, or a top-k
  /// join probing more than one cluster; a width its filter takes, no earlier_by cut, and none of
  /// the switches that turn it off (SIRIUS_VSS_GEMM_TOPK, SIRIUS_VSS_BOUND_GEMM,
  /// SIRIUS_VSS_SCAN_BOUNDED). Only then may the corpus's FP32 rows be kept outside its batches
  /// (half_corpus_side()): any other search reads them as the corpus. What the plan cannot tell is
  /// a probe row outside half's range.
  [[nodiscard]] static bool scanned_search_reads_half(
    const sirius::vss::vector_join_request& request, std::int64_t n_clusters);

  /// Whether a probe scanned from a stored DuckDB table may be read by the join a block at a time
  /// from the table (read_probe_from_source()); SIRIUS_VSS_PROBE_DIRECT=0 parks it instead.
  [[nodiscard]] static bool probe_direct_enabled();

  /// As half_corpus_columns(), with the FP32 rows outside the corpus batches, in @p side: each
  /// batch carries each row's rounding error in @p error_column and where its FP32 row is there
  /// (vss::exact_rows_side::position(), BIGINT) in @p position_column (see
  /// sirius_physical_vector_cluster_label::store_half_beside()). Not for a probe that reads the
  /// corpus scan's own batches: those hold no FP32 rows.
  void half_corpus_side(std::size_t error_column,
                        std::size_t position_column,
                        std::shared_ptr<sirius::vss::exact_rows_side> side)
  {
    _half_error_column    = error_column;
    _half_position_column = position_column;
    _half_side            = std::move(side);
  }

  /// With half_corpus_side(): rows whose position is a vss::table_rows::locator() are read from
  /// @p rows (the stored table the corpus scan read) instead of from the side.
  void half_corpus_table(std::shared_ptr<sirius::vss::table_rows> rows)
  {
    _half_table = std::move(rows);
  }
  /// Cluster-ordered mode: a self-join whose probe reads the corpus scan's half-precision batches
  /// with the FP32 rows beside them (half_corpus_side()). Each batch carries in @p route_column
  /// each row's
  /// @p probes nearest centroids, ranked from its FP32 row (see
  /// sirius_physical_vector_cluster_label::carry_routes()). Every probe block then takes its rows'
  /// routing from there, its rows are their half copies with their recorded rounding errors, and
  /// only a pair's settle reads the FP32 rows, from the side or the table.
  void carried_routes(std::size_t route_column, std::int64_t probes)
  {
    _route_column = route_column;
    _route_probes = probes;
  }

 private:
  /// The reader of the corpus's FP32 rows, from the places the corpus scan recorded: the stored
  /// table, the side batches, or the corpus batches' FP32 column (half_corpus_side(),
  /// half_corpus_table()).
  [[nodiscard]] vss::fp32_row_reader fp32_rows() const;

 public:
 private:
  /// A threshold task's pairs, a task's probe rows and what its search holds across corpus chunks,
  /// the task's steps over them, and the clustered search among those steps. Defined beside
  /// execute().
  struct found_pairs;
  struct block_state;
  class block_task;
  class clustered_search;
  class task_account;

  /// Resolve both pinned tables and snapshot per-batch views plus right-batch row
  /// offsets. Idempotent; caller holds _op_mutex. On the build path this is a no-op until
  /// @ref build_side_ready_locked, so callers must check that first.
  void ensure_initialized_locked();
  void initialize_locked();
  /// initialize_locked()'s two parts: the sources of the probe's and corpus's chunks, then the
  /// blocks and tasks over them.
  void open_sides_locked();
  void plan_tasks_locked();
  /// The input of the task that builds the lists between the two, and that task: the build, then
  /// the rest of the initialization.
  [[nodiscard]] std::unique_ptr<operator_data> lists_task_input_locked();
  [[nodiscard]] std::unique_ptr<operator_data> run_lists_task(
    vector_join_stream_input const& input);
  /// Lists of a corpus this join scanned, built once the scan is done (@c
  /// vector_join_request::statement_clusters), and searched in place of the scanned chunks. A
  /// build that is refused leaves the scanned chunks to be searched as they are, within a limit
  /// (search_unclustered_or_fail). Caller does not hold _op_mutex, which the scheduler's hooks
  /// take: they are called on threads all queries share.
  void build_statement_lists();
  /// After that build failed with @p why: searches the scanned rows without lists, with a warning
  /// that gives the distance evaluations and the time they take; a statement that asked for
  /// clusters fails instead when that time passes SIRIUS_VSS_UNCLUSTERED_SECONDS
  /// (SIRIUS_VSS_UNCLUSTERED_FALLBACK=1 lifts it).
  void search_unclustered_or_fail(std::string const& why);
  /// HOST-tier lists' chunks into this query's repository manager. Caller holds _op_mutex.
  void register_host_lists_locked();

  /// Build @c _chunk_cluster_runs and @c _cluster_rows on first use. Deferred out of init
  /// because reading the cluster column needs a memory space, which only a running task
  /// supplies.
  void ensure_cluster_index(::cucascade::memory::memory_space& space,
                            ::cuda::stream_ref stream,
                            rmm::device_async_resource_ref mr);

  /// Whether the build port is wired and its producing pipeline has finished. Always true on
  /// the pinned path. Caller holds _op_mutex.
  bool build_side_ready_locked();

  /// Read the corpus's `earlier_by` column onto the device on first use, as INT64 per pin row
  /// and, over lists, per layout row. Deferred out of init for the reason the cluster index is.
  void ensure_earlier_keys(::cucascade::memory::memory_space& space,
                           ::cuda::stream_ref stream,
                           rmm::device_async_resource_ref mr);

  /// Peak bytes for one left batch's task: the accumulator, the partial being folded
  /// in, and the stacked pair the merge reads. Independent of the right batch count,
  /// which is the point of the fold.
  [[nodiscard]] std::size_t per_left_batch_estimate(std::size_t left_idx,
                                                    bool with_routing = true) const;
  /// The same estimate for a task over @p n_left probe rows.
  [[nodiscard]] std::size_t estimate_for_rows(std::size_t n_left,
                                              bool with_routing     = true,
                                              bool planning_a_block = false) const;
  using block_bytes = op::block_bytes;
  [[nodiscard]] block_bytes scanned_block_estimate(std::size_t n_left, std::size_t k) const;
  /// Whether a probe block's estimate is scanned_block_estimate()'s.
  [[nodiscard]] bool scanned_model_applies() const;
  /// Whether each task reads the corpus again from outside the device, so a block's size sets how
  /// often it is read.
  [[nodiscard]] bool corpus_reread() const;
  /// The block planner over this join as it stands: its request, sources and planned blocks.
  [[nodiscard]] block_planner planner() const;
  /// Whether this join runs as a build task per probe block and pair tasks over the block's corpus
  /// chunks. Decided once the corpus is known, from the query's setting and the join's form.
  /// Threshold joins that keep every pair: a pair found in one chunk depends on no other's.
  [[nodiscard]] bool pair_tasks_wanted() const;
  /// Rows of a probe block in pair tasks, from what one holds: 0 when no device is known.
  [[nodiscard]] std::int64_t pair_block_rows();
  /// Device bytes a block holds per row: while its build task runs, or while its pair tasks do.
  [[nodiscard]] double pair_block_row_bytes(bool building) const;
  /// Peak bytes of a pair task, apart from its pairs, gathering @p gathered_rows probe rows at
  /// most.
  [[nodiscard]] std::size_t pair_task_bytes(std::int64_t gathered_rows) const;
  /// The next build or pair task's input, or null if none can start now.
  [[nodiscard]] std::unique_ptr<operator_data> next_pair_step_locked();
  /// A block's build task: its rows, routing and whatever else its pair tasks read.
  [[nodiscard]] std::unique_ptr<operator_data> run_build_step(
    vector_join_stream_input const& input,
    ::cucascade::memory::memory_space& space,
    ::cuda::stream_ref stream,
    task_account& account);
  /// A pair task: a clustered block's chunks from the step's place on, or one corpus chunk of an
  /// exhaustive search. Its pairs are the task's output, published only by its sink.
  [[nodiscard]] std::unique_ptr<operator_data> run_pair_step(
    vector_join_stream_input const& input,
    ::cucascade::memory::memory_space& space,
    ::cuda::stream_ref stream,
    task_account& account);
  /// For tests: under SIRIUS_VSS_PAIR_OOM_ONE_IN=n, one call in about n fails as a shortage would,
  /// after the task's work is done, and SIRIUS_VSS_PAIR_SLOW_MS holds each call back that long.
  void inject_pair_oom();
  /// Throws duckdb::InterruptException once this join's query stopped taking work (interrupted, or
  /// failed elsewhere), so that a task walking many corpus chunks ends within one. Under
  /// SIRIUS_VSS_CHUNK_SLOW_MS (tests) each call is held back that long first.
  void stop_if_query_ended() const;

  /// Whether a k-NN block over this join may settle beside the next block's walk: a clustered
  /// search over a scanned corpus stored in half precision beside its FP32 rows
  /// (SIRIUS_VSS_TOPK_SETTLE_OVERLAP=0 never).
  [[nodiscard]] bool topk_settle_overlap_possible() const;
  /// Whether its blocks were planned to: possible, and planned only where it takes no more blocks.
  [[nodiscard]] bool topk_settle_overlap_planned() const;
  /// Device bytes a k-NN block of @p rows holds or allocates from its settle on: the settle's
  /// pieces, the accumulators, the answer and the materialize stage's gather, and the block's rows
  /// where @p rows_on_device.
  [[nodiscard]] std::size_t topk_settle_bytes(std::size_t rows, bool rows_on_device) const;
  /// Of topk_settle_bytes(), what the block already holds at its settle: the accumulators, and its
  /// rows where @p rows_on_device.
  [[nodiscard]] std::size_t topk_settle_held(std::size_t rows, bool rows_on_device) const;
  /// What settle_beside_next_walk() found and took: the walk's device peak, the bytes the stream
  /// held at the swap and the room its new reservation left, and whether the block settles beside.
  struct settle_swap {
    std::size_t walk_peak{0};
    std::size_t live{0};
    std::size_t room{0};
    bool beside{false};
  };
  /// At a k-NN block's settle, its walk's buffers gone: when no other block is settling, replaces
  /// the task's reservation by one of topk_settle_bytes() and gives the block's admission place to
  /// the next block, keeping the settle place until the task's ticket goes. When that much is not
  /// free the task takes back the room its walk had left and keeps its place. True when the block
  /// settles beside.
  bool settle_beside_next_walk(vector_join_stream_input const& input,
                               ::cucascade::memory::memory_space& space,
                               ::cuda::stream_ref stream,
                               std::int64_t rows,
                               bool rows_on_device,
                               settle_swap& swap);

  /// Whether a probe block over this join keeps its FP32 rows on the host (see the block's load).
  [[nodiscard]] bool block_rows_on_host() const;
  /// What a join's waiting pairs may pin on the host.
  [[nodiscard]] std::size_t host_pair_budget() const;

  /// Group the probe chunks into blocks of probe rows when that pays (lists in host memory, which
  /// a task reads across PCIe once per sweep); leaves @c _blocks empty otherwise. Caller holds
  /// _op_mutex, after the corpus and probe sources are set up.
  void plan_probe_blocks_locked();
  /// Tasks to hand out: one per probe block, or one per probe chunk when there are none.
  [[nodiscard]] std::size_t num_tasks() const
  {
    return _blocks.empty() ? _num_left : _blocks.size();
  }

  /// search_mode => 'index', in sirius_physical_vector_join_index.cpp. Finds or plans the index and
  /// sizes the search batches. Caller holds _op_mutex.
  void prepare_index_join_locked();
  void set_index_join_limits_locked(std::size_t room);
  [[nodiscard]] std::size_t index_join_estimate(std::size_t n_left) const;
  /// One task's probe rows through the index, re-scored: per-row top-k, shaped.
  vss::shaped_join_result index_join_task(vss::dataset_matrix_view queries,
                                          std::size_t left_idx,
                                          std::int64_t k_join,
                                          ::cucascade::memory::memory_space& space,
                                          ::cuda::stream_ref stream,
                                          rmm::device_async_resource_ref mr);
  std::shared_ptr<vector_join_index_state> _index_join;

  /// The corpus row order, shared with materialize. Null on the pinned path, where the
  /// pinned_entry plays the same role.
  std::shared_ptr<sirius::vss::materialized_side_buffer> _build_side;
  /// The probe row order, shared with materialize the same way. A probe chunk is read once, so
  /// this side needs no re-reads -- but its batch order still names the output partitions that
  /// materialize gathers left columns by, so the two must agree on it just the same.
  std::shared_ptr<sirius::vss::materialized_side_buffer> _probe_side;

  sirius::vss::vector_join_request _request;
  sirius::scan_manager::sirius_scan_manager* _scan_manager;
  /// Centroids of @c _request.clustering, kept alive by @c _held_centroids or by the statement's
  /// clustering. Null for an exhaustive join, which is what selects the fold's visit-everything
  /// path.
  const cudf::column* _centroids{nullptr};
  /// The corpus in cluster order, when the clustering was built into lists rather than carried
  /// as a column of the table. Kept alive by @c _held_lists or @c _statement_lists.
  const sirius::vss::cluster_lists* _lists{nullptr};
  /// HOST-tier lists registered in this query's repository manager under port "lists", which
  /// is what lets the downgrade executor spill them when the host fills; emptied when the
  /// operator finishes so the manager does not report them as leaked.
  ::cucascade::shared_data_repository* _lists_repo{nullptr};
  std::shared_ptr<const cudf::column> _held_centroids;
  std::shared_ptr<const sirius::vss::cluster_lists> _held_lists;
  /// What @c _centroids and @c _lists point at when this join built them over its scanned corpus.
  std::shared_ptr<const cudf::column> _statement_centroids;
  std::shared_ptr<const sirius::vss::cluster_lists> _statement_lists;
  /// Probe blocks' FP32 rows while their tasks run, registered the same way under port "host_rows".
  /// Each task's vss::block_host_rows owns its entries. The sweep takes this operator's ports in
  /// name order, so the rows spill after the idle build and probe batches.
  ::cucascade::shared_data_repository* _host_rows_repo{nullptr};
  std::shared_ptr<op::scan::deferred_splits> _probe_splits;
  /// The most device memory one read of a deferred probe split holds (split_read_bytes()).
  std::size_t _probe_read_bytes{0};
  /// Where the deferred probe chunks' output columns are kept when the query has no repository
  /// manager to register them with.
  std::unique_ptr<::cucascade::shared_data_repository> _probe_columns_repo;
  /// The repository of the probe's kept output columns, registered or owned.
  ::cucascade::shared_data_repository* _probe_columns{nullptr};
  void on_finalize_operator() override;
  /// The pinned corpus, when there is one: where pushed-down corpus predicates read their
  /// columns. Null on the build path.
  std::shared_ptr<const sirius::scan_manager::pinned_entry> _right_pin;
  /// The pinned probe table, when there is one: where a task reads its rows' `earlier_by` keys.
  std::shared_ptr<const sirius::scan_manager::pinned_entry> _left_pin;
  /// The corpus's `earlier_by` keys, INT64, by pin row and (lists only) by layout row. Shared by
  /// every task and read-only once built.
  std::unique_ptr<rmm::device_buffer> _corpus_key;
  std::unique_ptr<rmm::device_buffer> _layout_key;
  /// The layout keys on the host, kept only when they ascend within every list (a corpus stored
  /// in key order): a task then searches just the head of each list, the rows whose key is below
  /// its largest probe key, which for a self-join is half the pairs.
  std::vector<std::int64_t> _layout_key_host;
  /// `rowid` keys only: the first pin row of each probe chunk, and the row count after the last.
  std::vector<std::int64_t> _probe_row_base;
  bool _earlier_keys_built{false};
  /// Session state: the clustered path reports its prune statistics to it, and a streamed build
  /// side asks its downgrade executor for room. Outlives the query.
  duckdb::SiriusContext* _sirius_ctx{nullptr};
  /// One contiguous run of a single cluster inside one corpus chunk. Rows are local to the
  /// chunk, so a slice can be searched the moment that chunk is staged and needs nothing from
  /// any other; @c _chunk_row_base turns its neighbour ids back into corpus row ids.
  struct chunk_cluster_run {
    std::int32_t cluster;
    std::int64_t begin;
    std::int64_t end;
  };
  /// Per corpus chunk, the cluster runs it holds, in row order. This is why pruning works at
  /// cluster granularity rather than chunk granularity: a cluster is a slice of a chunk, so
  /// visiting one costs a slice rather than a whole chunk. Keyed by chunk rather than by
  /// cluster because staging is per chunk -- the search walks chunks, and a chunk no probe run
  /// wants is never staged at all.
  std::vector<std::vector<chunk_cluster_run>> _chunk_cluster_runs;
  /// Per corpus chunk, its first row in corpus row space. A slice's neighbour ids come back
  /// local to the slice; this plus the slice's own begin is the base that makes them corpus
  /// row ids, exactly as the chunk offset does in the exhaustive fold.
  std::vector<std::int64_t> _chunk_row_base;
  /// Per cluster id, how many corpus rows it holds across every chunk. Lets a probe row's
  /// candidate count be known before any search is issued.
  std::vector<std::int64_t> _cluster_rows;
  /// Set by half_corpus_columns(); with them, each corpus row's rounding error in corpus row
  /// order and each chunk's largest, read with the cluster index.
  std::optional<std::size_t> _half_exact_column;
  std::optional<std::size_t> _half_error_column;
  std::vector<float> _half_row_error;
  std::vector<float> _half_chunk_error;
  std::shared_ptr<std::atomic<bool> const> _rows_past_half_range;
  /// A row past half's range that a search met, where nothing looked at the rows before the
  /// blocks were planned. The blocks keep the shape of their plan; their searches read FP32 rows.
  std::atomic<bool> _searches_fp32{false};
  /// scan_bounded_enabled(), for a corpus without a row past half's range.
  [[nodiscard]] bool scan_bounded() const;
  /// Set by half_corpus_side(); with them, where each corpus row's FP32 row is in the side
  /// (in corpus row order, read with the cluster index), the side's batches as a chunk source,
  /// and the chunk each of its batch numbers is there (-1 for a number without a batch).
  std::optional<std::size_t> _half_position_column;
  std::shared_ptr<sirius::vss::exact_rows_side> _half_side;
  std::shared_ptr<sirius::vss::table_rows> _half_table;
  std::vector<std::int64_t> _half_row_source;
  sirius::vss::materialized_side_buffer _exact_side_buffer;
  std::unique_ptr<vector_chunk_source> _exact_rows;
  std::vector<std::int32_t> _half_side_chunk;
  /// Host memory outside any pool the half tier's logs and settles held in this join, for the
  /// line report_half_host_bytes() prints at its end.
  using half_host_bytes = vss::half_host_bytes;
  half_host_bytes _half_host;
  /// Emptied contender logs and pinned settle staging buffers of finished blocks, for later ones.
  vss::settle_spares _settle_spares{_half_host};
  /// Prints the join's half_host_bytes, then frees the spare logs and staging buffers.
  void report_half_host_bytes();
  /// Set by carried_routes(); with them, each corpus row's routing, read with the cluster index:
  /// [rows x probes], 16 bits a cluster when there are at most 65,536, else 32.
  std::optional<std::size_t> _route_column;
  std::int64_t _route_probes{0};
  std::vector<std::uint16_t> _carried_route16;
  std::vector<std::int32_t> _carried_route32;
  std::int64_t _n_clusters{0};
  bool _cluster_index_built{false};
  std::mutex _op_mutex;
  std::shared_ptr<vector_join_admission> _admission = std::make_shared<vector_join_admission>();
  /// What initialization does next. @c lists and @c building_lists only for a join that builds the
  /// lists of its scanned corpus: before that build's task is made, and until it is done.
  enum class setup_stage { sides, lists, building_lists, tasks, done };
  setup_stage _setup{setup_stage::sides};
  //! Why initialization failed; thrown by the one task scheduled for it.
  std::exception_ptr _init_error;
  bool _init_error_task_issued{false};
  bool _hint_returned{false};
  std::unique_ptr<vector_chunk_source> _probe;
  //! Streamed side, behind the tier-agnostic seam.
  std::unique_ptr<vector_chunk_source> _corpus;
  //! With half_corpus_columns(): the same batches read by their FP32 column.
  std::unique_ptr<vector_chunk_source> _corpus_exact;
  //! Total right-table rows, used to clamp k the way the plan already does.
  std::int64_t _right_total_rows{0};
  //! Largest corpus chunk in bytes; reserved per task when the corpus is streamed.
  std::size_t _max_chunk_bytes{0};
  std::size_t _max_probe_chunk_bytes{0};
  std::size_t _num_left{0};
  using probe_piece = op::probe_piece;
  using probe_block = op::probe_block;
  /// Its capacity is reserved when planned and never exceeded, so a block's address stays valid
  /// while note_block_out_of_memory() appends. Outside _op_mutex a task reads only its own block.
  std::vector<probe_block> _blocks;
  /// Fixed when the blocks are planned, for readers outside _op_mutex: how many there were, and
  /// the most rows any has (a cut block only gets smaller).
  std::size_t _planned_blocks{0};
  /// Whether the blocks were planned to settle beside the next block's walk; tasks read it after
  /// the plan.
  std::atomic<bool> _topk_overlap_in_plan{false};
  /// Set once a pair task found no room in the host pool for its threshold pairs: every pair task
  /// after it bounds the pairs it holds between stop checks (block_task::prepare_answer()).
  std::atomic<bool> _pairs_bounded{false};
  std::int64_t _widest_block_rows{0};
  /// Planned with the blocks: the host pool bytes each block of cluster-ordered mode may keep its
  /// settles' FP32 rows in (settle_row_cache), and the pool bytes all such caches hold now.
  std::size_t _settle_cache_bytes{0};
  std::atomic<std::size_t> _settle_cache_live{0};
  /// The device bytes the materialize stage keeps for a scanned corpus's output columns, which the
  /// blocks are planned beside.
  std::size_t _answer_columns_bytes{0};
  host_pair_block_pool _host_pair_blocks;
  /// Set when the join runs in pair tasks; _blocks are then what it walks, and the other members
  /// here say how far. All read and written under _op_mutex.
  std::optional<vss::pair_schedule> _pair_schedule;
  /// Each block's state from its build task until its last pair task ends. What a pair task reads
  /// is never written after the build publishes it. Device memory in it stays charged after the
  /// build's task, as a hash table's does, and goes back when the last holder drops it.
  std::vector<std::shared_ptr<block_state>> _pair_states;
  /// The device every task of the join runs on, once the first build has picked it: a block's state
  /// lives on one.
  std::optional<int> _pair_device;
  /// Per corpus chunk, its first row, for an exhaustive search (a clustered one has
  /// _chunk_row_base).
  std::vector<std::int64_t> _corpus_chunk_base;
  std::size_t _max_corpus_chunk_rows{0};
  std::atomic<std::uint64_t> _pair_oom_draws{0};
  vector_join_account_totals _account;
  /// Probe rows in total, counted only when the probe stands in for a scalar subquery.
  std::size_t _scalar_probe_rows{0};
  std::size_t _next_left{0};
};

}  // namespace sirius::op
