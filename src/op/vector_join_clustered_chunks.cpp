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

// One corpus chunk of a clustered search: its rows are widened or coded, and each cluster's run of
// it is searched against the probe rows routed there, by the bounded, the radius or the ranked
// search. It reads the plan and the probe codes, appends to the candidate buffer or folds into the
// accumulators, and writes the task's gather buffers. run() and run_pair() call search_chunk() for
// each chunk of a pass.

#include "cuda/vss/brute_force_search.hpp"
#include "cuda/vss/brute_force_threshold.hpp"
#include "cuda/vss/cudf_raft_interop.hpp"
#include "op/vector_join_account.hpp"
#include "op/vector_join_block_planner.hpp"
#include "op/vector_join_block_task.hpp"
#include "op/vector_join_candidate_buffer.hpp"
#include "op/vector_join_chunk_walk.hpp"
#include "op/vector_join_probe_codes.hpp"
#include "op/vector_join_search_plan.hpp"
#include "op/vector_join_switches.hpp"
#include "vss/block_host_rows.hpp"
#include "vss/bound_gemm.hpp"
#include "vss/cluster_fold.hpp"
#include "vss/cluster_lists.hpp"
#include "vss/exact_rows.hpp"
#include "vss/pinned_column.hpp"
#include "vss/routed_edges.hpp"
#include "vss/sirius_physical_vector_join_stream.hpp"
#include "vss/size_limits.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>

#include <raft/core/device_mdspan.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <cuvs/distance/distance.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sirius::op {

namespace {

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

}  // namespace

/// Bounds the rows chunk @p j's clusters lead (first_met_rule()): each is ranked against its
/// cluster's run here in FP32, and the largest of its k exact distances becomes its bound, before
/// the chunk's filter reads it.
void sirius_physical_vector_join_stream::clustered_search::bound_first_met(std::size_t j,
                                                                           float const* chunk_data,
                                                                           std::int64_t chunk_n)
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

/// Sweep 0 over a scanned corpus with the block's rows on the host: the @p m rows whose nearest
/// cluster is @p slice's ranked against it in FP32 a piece of kFirstMetPieceRows at a time, each
/// row's k made exact from the slice's rows and folded into its answer. Rows are ranked
/// independently, so the pieces give what one search would.
void sirius_physical_vector_join_stream::clustered_search::rank_on_host_rows(
  chunk_cluster_run const& slice,
  std::size_t j,
  vss::dataset_matrix_view slice_view,
  std::int64_t const* rows_c,
  std::int64_t m,
  std::int64_t k_eff,
  std::int64_t id_base,
  vss::exact_rows const& source)
{
  auto const& edge_begin    = s.routed->edge_begin;
  auto const& nearest_edges = s.routed->nearest_edges;
  auto const cluster        = static_cast<std::size_t>(slice.cluster);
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
  auto const* host_rows_c = w.nearest_rows.data() + w.nearest_at[cluster];
  auto const piece_rows   = static_cast<std::int64_t>(routed_queries->size()) / dim;
  auto const ranked       = plan.search_metric;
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
    vss::exact_distances(routed_queries->data(),
                         nullptr,
                         knn.k,
                         knn.neighbors->view().data<std::int64_t>(),
                         knn.distances->mutable_view().data<float>(),
                         n * knn.k,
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
void sirius_physical_vector_join_stream::clustered_search::search_chunk(std::size_t ci)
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
    if (st.probe_rows_on_host && sweep == 0) {
      w.scanned_pairs += slice_rows * m;
      rank_on_host_rows(slice,
                        rows.j,
                        slice_view,
                        rows_c,
                        m,
                        k_eff,
                        rows.base + slice.begin,
                        rows.scan_source(run));
      continue;
    }
    gather_routed_probe(m, rows_c);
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
      if (w.buffer.pending == 0 && w.buffer.candidates && w.buffer.candidates->capacity() > first) {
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

/// The chunk's rows where the searches read them: the stored rows of a direct sweep, the
/// widened ones, or the staged FP32 rows, normalized for a direct cosine.
void sirius_physical_vector_join_stream::clustered_search::read_chunk_rows(
  staged_vector_chunk const& staged, chunk_rows& rows)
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
/// errors and the filter limit.
void sirius_physical_vector_join_stream::clustered_search::code_scanned_chunk(
  staged_vector_chunk& staged, chunk_rows& rows)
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
      _op._searches_fp32.store(true);
      throw row_past_half_range(
        "[sirius_physical_vector_join_stream] a corpus row has a NaN component or a norm of 65504 "
        "or more (the largest is " +
        std::to_string(row_norm_max) +
        "), which the half-precision filter over a scanned corpus does not hold: the join searches "
        "the corpus in FP32");
    }
    refresh_code_limit(s.probe.bound->data());
    rows.compact = reinterpret_cast<std::byte const*>(half_rows);
    rows.norms   = reinterpret_cast<std::byte const*>(rows.scan_sqf->data());
    exact_source = rows.scan_source(0);
  }
}

/// The @p m probe rows @p rows_c routed to a slice's cluster gathered where the search reads
/// them. Rows on the host are read in sweep 0 only, by rank_on_host_rows().
void sirius_physical_vector_join_stream::clustered_search::gather_routed_probe(
  std::int64_t m, std::int64_t const* rows_c)
{
  if (!st.probe_rows_on_host && !direct && pair_step == nullptr) {
    vss::gather_rows(
      s.search_queries.data_handle(), dim, rows_c, m, routed_queries->data(), stream);
  }
}

/// The bounded search of a slice: cut into the stretches of a seeded sweep 0, into parts for a
/// pair task that may stop between them, into the running bound's pieces, or launched whole or
/// in the group. False when the task stops here.
bool sirius_physical_vector_join_stream::clustered_search::search_bounded_slice(
  chunk_rows const& rows, routed_slice const& rs)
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
void sirius_physical_vector_join_stream::clustered_search::search_radius_slice(
  routed_slice const& rs)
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
    auto left = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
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
void sirius_physical_vector_join_stream::clustered_search::search_ranked_slice(
  chunk_rows const& rows, routed_slice const& rs)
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
bool sirius_physical_vector_join_stream::clustered_search::search_slice_of_pair(
  std::size_t run,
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
    auto const queries = raft::make_device_matrix_view<const float, std::int64_t, raft::row_major>(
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

}  // namespace sirius::op
