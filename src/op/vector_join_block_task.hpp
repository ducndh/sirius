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

// What one task of the streaming vector join works with: a threshold join's pairs (found_pairs),
// what a probe block keeps from its load to its answer (block_state), and the two classes that
// operate on them, block_task and clustered_search. Internal to the files that define their
// members, which sirius_physical_vector_join_stream.cpp calls in order; each group of declarations
// names its file.

#include "cuda/vss/brute_force_search.hpp"
#include "cuda/vss/brute_force_threshold.hpp"
#include "cuda/vss/cudf_raft_interop.hpp"
#include "downgrade/memory_room.hpp"
#include "op/sirius_physical_operator.hpp"
#include "op/vector_join_account.hpp"
#include "op/vector_join_candidate_buffer.hpp"
#include "op/vector_join_chunk_sources.hpp"
#include "op/vector_join_chunk_walk.hpp"
#include "op/vector_join_pair_settler.hpp"
#include "op/vector_join_probe_codes.hpp"
#include "op/vector_join_search_plan.hpp"
#include "vss/block_host_rows.hpp"
#include "vss/bound_gemm.hpp"
#include "vss/cluster_fold.hpp"
#include "vss/cluster_lists.hpp"
#include "vss/contender_log.hpp"
#include "vss/exact_rows.hpp"
#include "vss/half_tier.hpp"
#include "vss/pair_schedule.hpp"
#include "vss/pinned_column.hpp"
#include "vss/routed_edges.hpp"
#include "vss/settle_spares.hpp"
#include "vss/sirius_physical_vector_join_stream.hpp"
#include "vss/vector_join.hpp"

#include <cudf/column/column.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/error.hpp>

#include <raft/core/device_resources.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <cucascade/data/data_batch.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cuvs/distance/distance.hpp>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sirius::op {

/// A pair task's threshold pairs found no room in the host pool, which takes them outside any
/// reservation. Thrown in place of the pool's out-of-memory, which the engine would take for the
/// device's and retry the same task at the same size.
struct pair_host_shortfall : std::runtime_error {
  using std::runtime_error::runtime_error;
};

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

void copy_earlier_keys(cudf::column_view const& keys,
                       std::int64_t* out,
                       std::string const& name,
                       ::cuda::stream_ref stream,
                       rmm::device_async_resource_ref mr);

/// @p rows with @p by added to each.
std::unique_ptr<cudf::column> shift_rows(std::unique_ptr<cudf::column> rows,
                                         std::int64_t by,
                                         ::cuda::stream_ref stream,
                                         rmm::device_async_resource_ref mr);

bool search_can_shrink(std::exception const& thrown);

vss::threshold_join_result threshold_search(raft::device_resources const& res,
                                            vss::dataset_matrix_view dataset,
                                            vss::dataset_matrix_view queries,
                                            float eps,
                                            cuvs::distance::DistanceType metric,
                                            rmm::device_async_resource_ref mr,
                                            std::int64_t min_gemm_rows = 0,
                                            bool count_only            = false,
                                            screen_gate* gate          = nullptr);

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
  // vector_join_block_answer.cpp
  block_task(sirius_physical_vector_join_stream& op,
             block_state& state,
             found_pairs& pairs,
             vector_join_stream_input const& input,
             ::cucascade::memory::memory_space& space,
             ::cuda::stream_ref task_stream);
  void account_with(block_account* account) { acct = account; }
  void bound_pairs_from_start(bool on) { bound_pairs = on; }

  // vector_join_block_load.cpp
  void load_rows();
  template <typename Append>
  bool load_pieces_concurrently(std::size_t first_piece,
                                std::size_t reads,
                                std::size_t& reading,
                                double& read_s,
                                double& append_s,
                                Append&& append);
  void room_for_rows_on_device();
  void record_load_peak();

  // vector_join_block_answer.cpp
  [[nodiscard]] std::unique_ptr<operator_data> empty_answer();
  [[nodiscard]] std::unique_ptr<operator_data> index_answer();
  void refuse_what_cannot_run();
  void prepare_answer();

  // vector_join_exhaustive_search.cpp
  void search_corpus();

  // vector_join_block_answer.cpp
  [[nodiscard]] std::unique_ptr<operator_data> shape_answer();

  // vector_join_exhaustive_search.cpp
  void prepare_rows_for_pairs();
  void keep_corpus_edges(vss::threshold_join_result&& edges,
                         std::int64_t first_row,
                         std::int64_t base,
                         cudf::column const* row_ids = nullptr);
  [[nodiscard]] std::optional<vss::pair_schedule::step> search_pair();

  // vector_join_block_answer.cpp
  [[nodiscard]] std::unique_ptr<operator_data> pair_answer();
  [[nodiscard]] std::unique_ptr<operator_data> count_answer();
  [[nodiscard]] std::shared_ptr<cucascade::data_batch> batch_of(
    std::vector<std::unique_ptr<cudf::column>>&& cols);

  /// A build task's output: nothing goes on to materialize.
  [[nodiscard]] std::unique_ptr<operator_data> no_answer() { return output({}); }

 protected:
  // vector_join_exhaustive_search.cpp
  [[nodiscard]] vss::pair_schedule::step rest_of_chunk(std::size_t run,
                                                       std::int64_t row,
                                                       std::int64_t call_rows) const;
  [[nodiscard]] std::int64_t first_call_rows() const;
  [[nodiscard]] std::int64_t rows_for_next_call(std::int64_t call_rows,
                                                std::int64_t rows,
                                                std::int64_t pairs) const;

  // vector_join_block_answer.cpp
  [[nodiscard]] bool holds_enough_to_stop();
  [[nodiscard]] std::vector<std::unique_ptr<cudf::column>> closed_pairs();
  [[nodiscard]] std::vector<std::pair<std::size_t, std::unique_ptr<cudf::table>>>
  pairs_by_probe_chunk();
  [[nodiscard]] std::unique_ptr<operator_data> output(
    std::vector<std::shared_ptr<cucascade::data_batch>> batches);
  [[nodiscard]] float radius_for_kernel() const;
  [[nodiscard]] bool must_flush();
  void flush_radius();
  void note_radius_part(std::int64_t pairs, bool may_stop = false);
  void keep_pairs(vss::kept_pairs&& pairs);
  void keep_pairs(std::unique_ptr<cudf::column> left,
                  std::unique_ptr<cudf::column> neighbors,
                  std::unique_ptr<cudf::column> distances,
                  bool may_stop = false);
  void keep_edges(std::unique_ptr<cudf::column> left, vss::threshold_join_result&& edges);
  void fold_best(std::int32_t const* rows,
                 std::int64_t const* ids,
                 float const* distances,
                 std::int64_t n,
                 float max_distance,
                 vss::earlier_keys keys,
                 float* bound_rows);
  void keep_keyed(std::int32_t const* rows,
                  std::int64_t const* ids,
                  float const* distances,
                  std::int64_t n);
  void emit_best();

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
  // sirius_physical_vector_join_stream.cpp
  explicit clustered_search(block_task const& task);
  ~clustered_search();
  clustered_search(block_task const& task, block_state::search_run& own);
  void run();

  // vector_join_clustered_plan.cpp
  void prepare_for_pairs();

  // sirius_physical_vector_join_stream.cpp
  [[nodiscard]] std::optional<vss::pair_schedule::step> run_pair();

 private:
  using bounded_slice = vss::bound_slice;

  static constexpr std::size_t kFlushMargin     = std::size_t{1} << 28;
  static constexpr std::int64_t kBackPiecePairs = std::int64_t{1} << 23;

  // vector_join_clustered_sweeps.cpp
  [[nodiscard]] int in_sweep(int stage) const;

  // vector_join_account.cpp
  void phase(const char* name);
  [[nodiscard]] std::chrono::steady_clock::time_point debug_mark();

  // vector_join_clustered_plan.cpp
  template <typename Use>
  void for_each_host_piece(Use&& use);
  void block_rows_to_device();
  void prepare();
  [[nodiscard]] std::vector<std::int64_t> block_corpus_rows() const;
  [[nodiscard]] rmm::device_uvector<std::int32_t> carried_routing();
  void route_block();
  void seed_accumulator();
  void keep_from_plan();
  void plan_search();
  void code_probe_int8();
  void search_fp32_rows();
  void use_recorded_probe_errors();
  [[nodiscard]] float bound_rounding(std::size_t j) const;
  [[nodiscard]] bool code_probe_f16();
  [[nodiscard]] probe_rows probe_rows_view();
  void code_limits(float const* bound_rows, float* limit, bool lower);
  void refresh_code_limit(float const* bound_rows);
  [[nodiscard]] float* code_limit_data();
  [[nodiscard]] float const* probe_filter_sq();
  [[nodiscard]] vss::code_bound_terms code_terms();

  // vector_join_candidate_flush.cpp
  void gap_trim();
  void rescore_from_host_rows();
  void flush();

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

  // vector_join_exact_reads.cpp
  [[nodiscard]] std::size_t settle_piece_rows() const;
  [[nodiscard]] std::size_t settle_piece_pairs() const;
  void note_settle_growth(::cuda::stream_ref on);
  void read_exact(std::vector<std::uint32_t>& pairs);
  [[nodiscard]] probe_row_source settle_probe();
  settle_row_cache& row_cache();
  void read_exact_on(std::vector<std::uint32_t>& pairs,
                     vss::log_vectors log,
                     ::cuda::stream_ref on,
                     settle_buffers* pre);

  // vector_join_log_bounds.cpp
  void read_crowded(std::vector<std::uint32_t>& crowded,
                    std::vector<std::uint32_t>& unread,
                    std::vector<std::uint32_t>& dropped);
  void settle_crowded_rows(std::vector<std::uint32_t>& held, std::size_t most);
  static std::size_t half_log_spares();
  void note_crowded_bytes(std::size_t bytes);

  /// Empties the log, and keeps its storage for a later block (contender_log::grow()).
  void release_half_log() { w.log.release(_op._settle_spares, _op._half_host, half_log_spares()); }

  // vector_join_account.cpp
  static bool half_times();
  static double since(std::chrono::steady_clock::time_point t);

  // vector_join_log_bounds.cpp
  void keep_half_contenders(rmm::device_uvector<float> const& to_half);
  [[nodiscard]] std::size_t row_cap_multiple() const;
  [[nodiscard]] bool row_cap_on() const { return row_cap_multiple() > 0; }
  [[nodiscard]] static bool row_cap_adapts();
  void ensure_half_caps();

  struct row_yield {
    std::size_t row, read, dropped;
  };

  void settle_lowest_first(std::vector<std::uint32_t>& pairs,
                           std::vector<std::uint32_t>& dropped,
                           std::size_t most_reads         = std::numeric_limits<std::size_t>::max(),
                           std::vector<row_yield>* yields = nullptr);
  void settle_crowded_tail(std::size_t from);
  void prune_half_log(std::size_t limit_pairs, bool force);

  // vector_join_candidate_flush.cpp
  [[nodiscard]] bool joins_group(std::int64_t m, std::int64_t n);
  [[nodiscard]] bounded_slice part_of(bounded_slice const& sl,
                                      std::int64_t first,
                                      std::int64_t n) const;
  void add_to_group(bounded_slice const& sl, bool may_defer);
  void launch_bounded(bounded_slice const& sl);
  void launch_bounded_untimed(bounded_slice const& sl);
  [[nodiscard]] std::int64_t read_count();
  void launch_deferred();
  void launch_deferred_untimed();
  void hold_trim();
  [[nodiscard]] std::size_t flush_bytes(std::int64_t pending) const;
  [[nodiscard]] std::size_t device_room();
  void move_pairs_to_host();
  void bring_pairs_back();
  void make_room();
  void replay_slice(bounded_slice const& sl);
  void check_group();

  // A group's launches are checked together, so an overflow re-runs them all. A launch that
  // screens 2^27 pairs or more takes far longer than reading the count back, so it is checked
  // as soon as it is queued: an overflow then re-runs that launch alone. Not with grouped
  // launches still deferred, which only check_group starts.
  // A corpus read again from the engine's tiers checks only at a group's end: the launch runs
  // while the task reads its next chunk, and waiting on the count would give that overlap up.
  static constexpr std::int64_t kCheckedLaunchPairs = std::int64_t{1} << 27;

  bool check_launch(bounded_slice const& sl);

  // vector_join_clustered_sweeps.cpp
  void release_staged(staged_vector_chunk& chunk);
  [[nodiscard]] std::size_t staged_rows_bytes(std::int64_t rows);
  [[nodiscard]] staged_vector_chunk stage_compact(std::size_t j);
  [[nodiscard]] bool can_keep();
  void check_chunk_base(std::size_t j, std::int64_t chunk_base);
  [[nodiscard]] staged_vector_chunk stage_next(std::size_t j);
  void prefetch(std::size_t j);
  void note_staged_ahead(bool read_from_disk);
  [[nodiscard]] std::size_t step_room(std::int64_t grown_to = 0);
  [[nodiscard]] std::size_t fp32_step_room();
  [[nodiscard]] bool room_to_read_ahead(vector_chunk_source const& source, std::size_t j);
  void read_further(std::size_t ci);
  void stage_first_of_pass();
  void prefetch_after(std::size_t ci);
  [[nodiscard]] vector_chunk_source& walk_source() const;
  [[nodiscard]] staged_vector_chunk take_prefetched();
  [[nodiscard]] std::int64_t seed_rows(std::int64_t size);
  void seed_bound();
  [[nodiscard]] std::vector<std::int64_t> stretch_ends(std::int64_t size);
  void set_sweep(int which);
  void begin_sweep(int which);
  void start_seeded_sweep0();
  void start_sweep1();
  void search_nearest_grouped();
  [[nodiscard]] static std::int64_t first_met_key(std::size_t chunk, std::size_t run)
  {
    return (static_cast<std::int64_t>(chunk) << 24) | static_cast<std::int64_t>(run);
  }

  // vector_join_clustered_plan.cpp
  [[nodiscard]] bool first_met_rule(rmm::device_uvector<std::int32_t>& clusters);

  // vector_join_clustered_chunks.cpp
  void send_host_rows(std::int64_t const* host_rows, std::int64_t n);
  [[nodiscard]] vss::knn_result rank_fp32(vss::dataset_matrix_view slice_view,
                                          vss::dataset_matrix_view queries,
                                          std::int64_t k,
                                          cuvs::distance::DistanceType metric);
  void make_exact(vss::knn_result const& knn,
                  std::int64_t m,
                  std::size_t j,
                  vss::exact_rows const& source);
  void bound_first_met(std::size_t j, float const* chunk_data, std::int64_t chunk_n);
  void rank_on_host_rows(chunk_cluster_run const& slice,
                         std::size_t j,
                         vss::dataset_matrix_view slice_view,
                         std::int64_t const* rows_c,
                         std::int64_t m,
                         std::int64_t k_eff,
                         std::int64_t id_base,
                         vss::exact_rows const& source);
  void search_chunk(std::size_t ci);

  /// A staged chunk's rows as the searches of one step read them, and what was made for them
  /// there: the widened or normalized rows, and a scanned chunk's half rows, norms and row blocks
  /// for the re-score. The buffers go as the step ends, in reverse order of declaration.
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

  void read_chunk_rows(staged_vector_chunk const& staged, chunk_rows& rows);
  void code_scanned_chunk(staged_vector_chunk& staged, chunk_rows& rows);
  void gather_routed_probe(std::int64_t m, std::int64_t const* rows_c);
  [[nodiscard]] bool search_bounded_slice(chunk_rows const& rows, routed_slice const& rs);
  void search_radius_slice(routed_slice const& rs);
  void keep_slice_edges(vss::threshold_join_result&& edges,
                        std::int64_t const* rows_c,
                        std::int64_t id_base,
                        std::int64_t const* id_map);
  void search_ranked_slice(chunk_rows const& rows, routed_slice const& rs);
  [[nodiscard]] bool search_slice_of_pair(std::size_t run,
                                          vss::dataset_matrix_view slice_view,
                                          std::int64_t const* rows_c,
                                          std::int64_t m,
                                          std::int64_t id_base,
                                          std::int64_t const* id_map,
                                          std::int64_t first_row);

  // vector_join_clustered_plan.cpp
  [[nodiscard]] std::vector<chunk_cluster_run> const& runs_of(std::size_t j) const;
  double read_fp32_rows(std::vector<std::int64_t> const& ids, float* out);

  // sirius_physical_vector_join_stream.cpp
  void test_block_out_of_memory() const;

  // vector_join_clustered_sweeps.cpp
  void run_stretches();
  [[nodiscard]] float half_radius_filter_bound() const;
  [[nodiscard]] float half_lists_filter_bound() const;

  // vector_join_settles.cpp
  /// Open pairs a radius join logs before it settles them (settle_half_radius()): 16 bytes each
  /// on the host, whatever share of the pairs straddles the radius.
  static constexpr std::size_t kHalfRadiusLogPairs = std::size_t{1} << 22;

  [[nodiscard]] static std::size_t read_half_radius_log_pairs();
  void half_radius_flush();
  void append_to_log(vss::kept_pairs const& open);
  void settle_half_radius(bool last);
  void select_settled(vss::log_vectors log,
                      std::vector<std::int32_t>& rows,
                      std::vector<std::int64_t>& ids,
                      std::vector<float>& dist) const;
  void append_settled(std::vector<std::int32_t> const& rows,
                      std::vector<std::int64_t> const& ids,
                      std::vector<float> const& dist);
  [[nodiscard]] bool settle_off_walk() const;
  void start_settle_off_walk();
  void run_settle_off_walk();
  void finish_settle_off_walk();

  // vector_join_account.cpp
  void report_row_cache() const;
  void report_host_pool(cucascade::memory::fixed_size_host_memory_resource const* pool) const;
  void report_settle_steps() const;
  void report_half_radius() const;

  // vector_join_settles.cpp
  void take_open_pairs();
  void settle_half_intervals();
  void settle_beside_next_walk();

  // sirius_physical_vector_join_stream.cpp
  void finish();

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

}  // namespace sirius::op
