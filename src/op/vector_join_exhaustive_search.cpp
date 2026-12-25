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

// The search without clusters: every corpus chunk against every probe row, in one task for a block
// or a chunk at a time in pair tasks. It folds into the accumulators of block_state or adds to
// found_pairs. execute_task() calls search_corpus() and run_pair_step() calls search_pair(); the
// threshold search at its base also serves the clustered search's slices.

#include "cuda/vss/brute_force_search.hpp"
#include "cuda/vss/brute_force_threshold.hpp"
#include "cuda/vss/cudf_raft_interop.hpp"
#include "memory/out_of_memory.hpp"
#include "op/vector_join_block_task.hpp"
#include "op/vector_join_chunk_sources.hpp"
#include "op/vector_join_chunk_walk.hpp"
#include "op/vector_join_switches.hpp"
#include "scan_manager/sirius_scan_manager.hpp"
#include "sirius_context.hpp"
#include "vss/bound_gemm.hpp"
#include "vss/cluster_fold.hpp"
#include "vss/distance_metric.hpp"
#include "vss/pair_schedule.hpp"
#include "vss/pinned_column.hpp"
#include "vss/sirius_physical_vector_join_stream.hpp"
#include "vss/size_limits.hpp"
#include "vss/vector_join.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/unary.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/device_resources.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/error.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <cucascade/data/data_batch.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cuvs/distance/distance.hpp>
#include <duckdb/common/types/value.hpp>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <future>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sirius::op {

/// Whether a threshold search that threw would fit over fewer probe rows.
bool search_can_shrink(std::exception const& thrown)
{
  return memory::is_out_of_memory(thrown) ||
         dynamic_cast<vss::threshold_pairs_exceed_device const*>(&thrown) != nullptr ||
         dynamic_cast<std::overflow_error const*>(&thrown) != nullptr;
}

namespace {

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

/// Probe rows below which the exhaustive fold keeps cuVS (the per-slice searches of the clustered
/// path always use the GEMM form: cuVS there also syncs the device per call). The GEMM search
/// rewrites the corpus chunk into its prepared layout on every call, which a GEMM over hundreds of
/// queries amortizes and a handful does not: on Vec-H (1024-d, 2.4M rows) one-query searches ran
/// 10-30 ms slower through it, and on SIFT1M it wins from ~1k probes.
constexpr std::int64_t kGemmMinProbeRows = 512;

}  // namespace

vss::threshold_join_result threshold_search(raft::device_resources const& res,
                                            vss::dataset_matrix_view dataset,
                                            vss::dataset_matrix_view queries,
                                            float eps,
                                            cuvs::distance::DistanceType metric,
                                            rmm::device_async_resource_ref mr,
                                            std::int64_t min_gemm_rows,
                                            bool count_only,
                                            screen_gate* gate)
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

namespace {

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

}  // namespace

/// The whole-corpus fold, chunk by chunk.
void sirius_physical_vector_join_stream::block_task::search_corpus()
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
  auto const exhaustive_metric = exhaustive_cosine ? cuvs::distance::DistanceType::L2Unexpanded
                                                   : vss::join_selection_distance_type_from_metric(
                                                       _request.metric, /*exact_unexpanded=*/true);
  auto const exhaustive_radius = exhaustive_cosine ? 2.f * radius_eps : radius_eps;
  std::optional<rmm::device_uvector<float>> unit_queries;
  if (exhaustive_cosine) {
    unit_queries.emplace(static_cast<std::size_t>(n_left * dim), stream, mr);
    vss::normalize_rows(st.queries.data_handle(), n_left, dim, unit_queries->data(), stream);
    st.radius_scale = 0.5f;
  }
  auto const fold_queries = exhaustive_cosine ? raft::make_device_matrix_view<const float, int64_t>(
                                                  unit_queries->data(), n_left, dim)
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
    prefetched = next < n_chunks ? stage_for_fold(*_op._corpus, next, *mem_space, stage_on, stream)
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
    _op.stop_if_query_ended();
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
          auto const left =
            cudf::cast(edges.query_rows->view(), cudf::data_type{cudf::type_id::INT32}, stream, mr);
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
          auto const left =
            cudf::cast(edges.query_rows->view(), cudf::data_type{cudf::type_id::INT32}, stream, mr);
          keep_keyed(left->view().data<std::int32_t>(),
                     edges.neighbors->view().data<std::int64_t>(),
                     edges.distances->view().data<float>(),
                     pairs);
          continue;
        }
        found.left.push_back(
          cudf::cast(edges.query_rows->view(), cudf::data_type{cudf::type_id::INT32}, stream, mr));
        found.neighbors.push_back(std::move(edges.neighbors));
        found.distances.push_back(std::move(edges.distances));
        note_radius_part(pairs);
      }
      continue;
    }

    auto const k_eff = std::min<std::int64_t>(k_join, batch_rows);

    // Cosine goes through the GEMM-ranked search; L2 (unexpanded, above) through cuVS.
    if (_op._corpus->is_streaming()) {
      ensure_device_headroom(_op._sirius_ctx,
                             *mem_space,
                             vss::gemm_search_tile_bytes() + static_cast<std::size_t>(batch_rows) *
                                                               static_cast<std::size_t>(dim + 4) *
                                                               sizeof(float));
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

/// A block's rows as an exhaustive search's pair tasks read them.
void sirius_physical_vector_join_stream::block_task::prepare_rows_for_pairs()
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
std::optional<vss::pair_schedule::step>
sirius_physical_vector_join_stream::block_task::search_pair()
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
    auto const rows    = std::min(call_rows, n_left - row);
    auto const queries = raft::make_device_matrix_view<const float, std::int64_t, raft::row_major>(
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

vss::pair_schedule::step sirius_physical_vector_join_stream::block_task::rest_of_chunk(
  std::size_t run, std::int64_t row, std::int64_t call_rows) const
{
  auto rest      = pair_at;
  rest.run       = run;
  rest.row       = row;
  rest.call_rows = call_rows;
  return rest;
}

std::int64_t sirius_physical_vector_join_stream::block_task::first_call_rows() const
{
  return pair_at.call_rows > 0 ? pair_at.call_rows : pair_call_rows(dim);
}

/// Probe rows for the search after one that found @p pairs over @p rows: a search should leave
/// about what a task may hold, or the pairs need cutting after the work is done. For this chunk
/// only: how many pairs a row finds differs from chunk to chunk.
std::int64_t sirius_physical_vector_join_stream::block_task::rows_for_next_call(
  std::int64_t call_rows, std::int64_t rows, std::int64_t pairs) const
{
  auto const most = static_cast<std::int64_t>(mem_space->get_max_memory() / 8 / 16);
  if (count_only || pairs <= most) { return call_rows; }
  return std::clamp<std::int64_t>(
    static_cast<std::int64_t>(static_cast<double>(rows) * static_cast<double>(most) /
                              static_cast<double>(pairs)),
    1,
    call_rows);
}

}  // namespace sirius::op
