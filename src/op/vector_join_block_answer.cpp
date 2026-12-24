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

// A block task's checks and limits before its search, and its answer after it. It owns the
// bookkeeping of a threshold join's pairs (found_pairs): when they leave the device for host
// memory, the best match per probe row, and the pairs a key keeps. Both searches report their
// pairs here, and the operator's execution steps call the prepare and answer functions.

#include "data/data_batch_utils.hpp"
#include "data/sirius_converter_registry.hpp"
#include "log/logging.hpp"
#include "memory/sirius_memory_reservation_manager.hpp"
#include "op/partition_placement.hpp"
#include "op/sirius_physical_operator.hpp"
#include "op/vector_join_account.hpp"
#include "op/vector_join_block_task.hpp"
#include "op/vector_join_switches.hpp"
#include "sirius_context.hpp"
#include "vss/bound_gemm.hpp"
#include "vss/cluster_fold.hpp"
#include "vss/cluster_lists.hpp"
#include "vss/distance_metric.hpp"
#include "vss/join_result_shaping.hpp"
#include "vss/pinned_column.hpp"
#include "vss/raft_handles.hpp"
#include "vss/sirius_physical_vector_join_stream.hpp"
#include "vss/size_limits.hpp"
#include "vss/vector_join.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/partitioning.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/search.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>

#include <raft/core/device_resources.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cuvs/distance/distance.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sirius::op {

namespace {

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

}  // namespace

sirius_physical_vector_join_stream::block_task::block_task(sirius_physical_vector_join_stream& op,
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

/// The answer of a probe batch with no rows.
std::unique_ptr<operator_data> sirius_physical_vector_join_stream::block_task::empty_answer()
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
std::unique_ptr<operator_data> sirius_physical_vector_join_stream::block_task::index_answer()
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
void sirius_physical_vector_join_stream::block_task::refuse_what_cannot_run()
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
    auto const need = _op.per_left_batch_estimate(left_idx, /*with_routing=*/false);
    if (static_cast<double>(need) > 0.9 * static_cast<double>(mem_space->get_max_memory())) {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] k = " + std::to_string(k_join) + " over " +
        std::to_string(n_left) + " probe rows needs ~" +
        std::format("{:.1f}", need / 1073741824.0) + " GiB on the device, more than 90% of its (" +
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
void sirius_physical_vector_join_stream::block_task::prepare_answer()
{
  if (_op._sirius_ctx != nullptr) {
    for (auto const* h : _op._sirius_ctx->get_memory_manager().get_memory_spaces_for_tier(
           cucascade::memory::Tier::HOST)) {
      if (host_space == nullptr || h->get_available_memory() > host_space->get_available_memory()) {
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
                             static_cast<std::int64_t>(
                               std::min(host_space->get_max_memory(), mem_space->get_max_memory()) /
                               16 / 16 / scanned_block_tasks()));
  }
  max_pairs = static_cast<std::int64_t>(
    ((host_space != nullptr ? host_space->get_max_memory() : 0) + mem_space->get_max_memory() / 2) /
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
                        static_cast<std::int64_t const*>(_op._layout_key ? _op._layout_key->data()
                                                                         : _lists->row_ids->data()),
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

/// The task's output, from what the search left in the state.
std::unique_ptr<operator_data> sirius_physical_vector_join_stream::block_task::shape_answer()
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
      auto part      = _request.mode == vss::vector_join_mode::global_top_k
                         ? vss::shape_global_top_k(
                        neighbors->view(), distances->view(), rows, k_join, _request.k, stream, mr)
                         : vss::shape_per_row_top_k(
                        std::move(neighbors), std::move(distances), rows, k_join, stream, mr);
      part.left_rows = shift_rows(std::move(part.left_rows), piece.begin, stream, mr);
      std::vector<std::unique_ptr<cudf::column>> cols;
      cols.push_back(std::move(part.left_rows));
      cols.push_back(std::move(part.neighbors));
      cols.push_back(std::move(part.distances));
      batches.push_back(sirius::make_data_batch(
        std::make_unique<cudf::table>(std::move(cols)), *mem_space, stream, _op.batch_telemetry()));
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

std::unique_ptr<cudf::column> shift_rows(std::unique_ptr<cudf::column> rows,
                                         std::int64_t by,
                                         ::cuda::stream_ref stream,
                                         rmm::device_async_resource_ref mr)
{
  if (by == 0) { return rows; }
  auto const type  = rows->type();
  auto const shift = type.id() == cudf::type_id::INT32
                       ? cudf::make_fixed_width_scalar(static_cast<std::int32_t>(by), stream)
                       : cudf::make_fixed_width_scalar(by, stream);
  return cudf::binary_operation(rows->view(), *shift, cudf::binary_operator::ADD, type, stream, mr);
}

/// What a pair task found, as its output: one batch per probe chunk with pairs in it.
std::unique_ptr<operator_data> sirius_physical_vector_join_stream::block_task::pair_answer()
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
    batches.push_back(sirius::make_data_batch(std::make_unique<cudf::table>(std::move(empty_cols)),
                                              *mem_space,
                                              stream,
                                              _op.batch_telemetry()));
    chunks.push_back(chunks.front());
  }
  return std::make_unique<vector_join_stream_block_output>(
    std::move(batches), std::move(chunks), join_in->ticket());
}

/// Whether a pair task should end here and let its pairs out: the split by probe chunk and
/// materialize take as much again as the pairs while the next search needs its room, or a piece
/// has already gone to the host.
bool sirius_physical_vector_join_stream::block_task::holds_enough_to_stop()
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
std::vector<std::unique_ptr<cudf::column>>
sirius_physical_vector_join_stream::block_task::closed_pairs()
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
std::vector<std::pair<std::size_t, std::unique_ptr<cudf::table>>>
sirius_physical_vector_join_stream::block_task::pairs_by_probe_chunk()
{
  auto table = std::make_unique<cudf::table>(closed_pairs());
  std::vector<std::pair<std::size_t, std::unique_ptr<cudf::table>>> out;
  auto const shifted = [&](std::unique_ptr<cudf::table> part, std::int64_t by) {
    auto cols = part->release();
    cols[0]   = shift_rows(std::move(cols[0]), by, stream, mr);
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
std::unique_ptr<operator_data> sirius_physical_vector_join_stream::block_task::output(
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
// directly. For an inner product,
// "q.x >= eps" is D = -2 q.x <= -2 eps, and a negative-inner-product bound "-q.x <= eps" is
// D <= 2 eps; past FLOAT's range the radius is infinite (every pair) or -infinite (none).
float sirius_physical_vector_join_stream::block_task::radius_for_kernel() const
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
bool sirius_physical_vector_join_stream::block_task::must_flush()
{
  if (flush_pairs && !flush_is_bound) { return found.held > *flush_pairs; }
  if (found.held < (std::int64_t{1} << 20)) { return false; }
  auto const held_bytes = static_cast<std::size_t>(found.held) * 16;
  // A pair task's flush first splits its pairs by probe chunk (pairs_by_probe_chunk()): a copy
  // of them and each pair's chunk beside the pairs, so it needs twice what they hold.
  auto const flush_room = pair_step != nullptr ? 2 * held_bytes : held_bytes;
  return flush_room + next_search_room > mem_space->get_available_memory(stream);
}

void sirius_physical_vector_join_stream::block_task::flush_radius()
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
void sirius_physical_vector_join_stream::block_task::note_radius_part(std::int64_t pairs,
                                                                      bool may_stop)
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

/// Adds finished pairs (block rows, corpus rows, the join's distances) to the answer, or only to
/// its count.
void sirius_physical_vector_join_stream::block_task::keep_pairs(
  std::unique_ptr<cudf::column> left,
  std::unique_ptr<cudf::column> neighbors,
  std::unique_ptr<cudf::column> distances,
  bool may_stop)
{
  auto const pairs = static_cast<std::int64_t>(neighbors->size());
  if (pairs == 0) { return; }
  if (!count_only) {
    found.left.push_back(std::move(left));
    found.neighbors.push_back(std::move(neighbors));
    found.distances.push_back(std::move(distances));
  }
  note_radius_part(pairs, may_stop);
}

void sirius_physical_vector_join_stream::block_task::keep_pairs(vss::kept_pairs&& pairs)
{
  auto const column = [](auto&& values) {
    return std::make_unique<cudf::column>(
      std::move(values), cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED), 0);
  };
  keep_pairs(column(pairs.rows), column(pairs.ids), column(pairs.distances));
}

/// Keeps what a radius search found, its rows (@p left) and neighbors already those of the block
/// and the corpus: each row's best match, the pairs the key column allows, or every pair.
void sirius_physical_vector_join_stream::block_task::keep_edges(std::unique_ptr<cudf::column> left,
                                                                vss::threshold_join_result&& edges)
{
  auto const* rows      = left->view().data<std::int32_t>();
  auto const* ids       = edges.neighbors->view().data<std::int64_t>();
  auto const* distances = edges.distances->view().data<float>();
  if (best_only) {
    fold_best(rows,
              ids,
              distances,
              edges.n_edges,
              std::numeric_limits<float>::infinity(),
              st.pin_keys,
              nullptr);
  } else if (keyed) {
    keep_keyed(rows, ids, distances, edges.n_edges);
  } else {
    // A pair task can end after any of its searches.
    keep_pairs(std::move(left),
               std::move(edges.neighbors),
               std::move(edges.distances),
               /*may_stop=*/pair_step != nullptr);
  }
}

void sirius_physical_vector_join_stream::block_task::fold_best(std::int32_t const* rows,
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
void sirius_physical_vector_join_stream::block_task::keep_keyed(std::int32_t const* rows,
                                                                std::int64_t const* ids,
                                                                float const* distances,
                                                                std::int64_t n)
{
  keep_pairs(vss::take_pairs(rows,
                             ids,
                             distances,
                             n,
                             st.pin_keys,
                             std::numeric_limits<float>::infinity(),
                             nullptr,
                             false,
                             stream,
                             mr));
}

void sirius_physical_vector_join_stream::block_task::emit_best()
{
  if (!best_only) { return; }
  keep_pairs(vss::best_match_emit(
    st.best_order->data(),
    st.best_ids->data(),
    n_left,
    st.best_ids_are_layout ? static_cast<std::int64_t const*>(_lists->row_ids->data()) : nullptr,
    st.best_take_sqrt,
    stream,
    mr));
}

}  // namespace sirius::op
