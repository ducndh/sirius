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

// The preparation of a block's clustered search: its rows are routed to their nearest clusters,
// the form of the search is decided, and the probe rows are coded for it. It writes
// block_state::search_state, whose plan nothing writes afterwards. The search calls prepare()
// before its first pass, for a whole block and for a block that pair tasks will walk; the limits
// and codes made here are read by the sweeps, the slices and the flush.

#include "op/vector_join_account.hpp"
#include "op/vector_join_block_planner.hpp"
#include "op/vector_join_block_task.hpp"
#include "op/vector_join_chunk_walk.hpp"
#include "op/vector_join_pair_settler.hpp"
#include "op/vector_join_probe_codes.hpp"
#include "op/vector_join_search_plan.hpp"
#include "op/vector_join_switches.hpp"
#include "sirius_context.hpp"
#include "vss/block_host_rows.hpp"
#include "vss/bound_gemm.hpp"
#include "vss/cluster_lists.hpp"
#include "vss/exact_rows.hpp"
#include "vss/routed_edges.hpp"
#include "vss/sirius_physical_vector_join_stream.hpp"
#include "vss/size_limits.hpp"
#include "vss/vector_clustering.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/utilities/error.hpp>

#include <raft/core/device_mdspan.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda_runtime_api.h>

#include <cucascade/data/data_batch.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cuvs/distance/distance.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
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

}  // namespace

/// A build task's part: everything a pair task reads, written here and never after.
void sirius_physical_vector_join_stream::clustered_search::prepare_for_pairs()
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

// One piece of a block's host rows at a time on the device.
template <typename Use>
void sirius_physical_vector_join_stream::clustered_search::for_each_host_piece(Use&& use)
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
void sirius_physical_vector_join_stream::clustered_search::block_rows_to_device()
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

void sirius_physical_vector_join_stream::clustered_search::prepare()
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
std::vector<std::int64_t> sirius_physical_vector_join_stream::clustered_search::block_corpus_rows()
  const
{
  std::vector<std::int64_t> out;
  out.reserve(static_cast<std::size_t>(n_left));
  if (block == nullptr) {
    throw std::logic_error(
      "[sirius_physical_vector_join_stream] cluster-ordered mode needs the probe in blocks");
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
rmm::device_uvector<std::int32_t>
sirius_physical_vector_join_stream::clustered_search::carried_routing()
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
void sirius_physical_vector_join_stream::clustered_search::route_block()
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
    throw std::runtime_error("[sirius_physical_vector_join_stream] probe row " + std::to_string(r) +
                             " reaches only " + std::to_string(candidates) +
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
    std::fprintf(stderr,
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

void sirius_physical_vector_join_stream::clustered_search::seed_accumulator()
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
void sirius_physical_vector_join_stream::clustered_search::keep_from_plan()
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
void sirius_physical_vector_join_stream::clustered_search::plan_search()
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
  plan_coded_search(s.plan, lists, dim, l2, radius_join, gemm_search_enabled(), bound_gemm_enabled);
  if (plan.int8_search && !plan.codes_int8) {
    // A probe with a non-byte value leaves the search of byte lists to the FP32 rows.
    s.plan.int8_search = rows_hold_bytes(s.search_queries.data_handle(), n_left * dim, stream, mr);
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
  f16_bound.scan_bounded     = _op.scan_bounded() && !_op._searches_fp32.load();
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
    bool const corpus_exact = std::all_of(
      _op._half_chunk_error.begin(), _op._half_chunk_error.end(), [](float e) { return e == 0.f; });
    s.plan.half_intervals = plan.scan_f16 && !corpus_exact;
    s.plan.fp32_corpus    = !plan.scan_f16;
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
          static_cast<std::size_t>(std::max<std::int64_t>(_lists->offsets.back(), 1)), stream, mr);
        CUDF_CUDA_TRY(cudaMemsetAsync(s.probe.ip_row_zero_sq->data(),
                                      0,
                                      s.probe.ip_row_zero_sq->size() * sizeof(float),
                                      stream.get()));
      }
    }
  }
  plan_bound_checks(s.plan, radius_join, std::getenv("SIRIUS_VSS_GAP_RESCORE"));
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
  bool const small_lone_block =
    block != nullptr && _op._planned_blocks == 1 &&
    _op.estimate_for_rows(static_cast<std::size_t>(block->rows)) <= mem_space->get_max_memory() / 8;
  plan_chunks(s.plan,
              _lists != nullptr && _lists->tier == cucascade::memory::Tier::HOST,
              radius_join,
              block == nullptr || small_lone_block,
              std::getenv("SIRIUS_VSS_SEED_TIGHTEN"));
  // The per-row norms the searches read (INT32 for byte rows, FP32 for half rows) are copied in
  // behind the rows, so lists on the host keep none of their size on the device.
  // An inner product's filter reads zeros in their place (see probe_filter_sq).
  s.list_norms = _lists == nullptr        ? nullptr
                 : s.probe.ip_row_zero_sq ? static_cast<void const*>(s.probe.ip_row_zero_sq->data())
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
void sirius_physical_vector_join_stream::clustered_search::code_probe_int8()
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
void sirius_physical_vector_join_stream::clustered_search::search_fp32_rows()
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
void sirius_physical_vector_join_stream::clustered_search::use_recorded_probe_errors()
{
  s.probe.use_recorded_errors(block_corpus_rows(), _op._half_row_error, stream);
}

/// What a bound from this block's rows to chunk @p j's half rows allows for: the chunk's largest
/// rounding error, and the block's own when its rows are half copies too.
float sirius_physical_vector_join_stream::clustered_search::bound_rounding(std::size_t j) const
{
  return _op._half_chunk_error[j] + (_op._route_column ? s.probe.half_error_max : 0.f);
}

bool sirius_physical_vector_join_stream::clustered_search::code_probe_f16()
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

/// The block's FP32 probe rows, on the device or as host pieces (for_each_host_piece()).
probe_rows sirius_physical_vector_join_stream::clustered_search::probe_rows_view()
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

void sirius_physical_vector_join_stream::clustered_search::code_limits(float const* bound_rows,
                                                                       float* limit,
                                                                       bool lower)
{
  if (plan.codes_int8 || plan.f16_bounded) {
    op::code_limits(code_terms(), bound_rows, n_left, limit, lower, stream);
  }
}

void sirius_physical_vector_join_stream::clustered_search::refresh_code_limit(
  float const* bound_rows)
{
  code_limits(bound_rows, code_limit_data(), false);
}

/// The filter limit this search reads. A scanned chunk's limit allows for that chunk's rounding,
/// so a pair task keeps its own: the block's search state is the build's, read as it left it by
/// every pair task of the block and by a retry.
float* sirius_physical_vector_join_stream::clustered_search::code_limit_data()
{
  if (pair_step == nullptr || !plan.scan_f16) { return s.probe.code_limit->data(); }
  if (!own_code_limit) { own_code_limit.emplace(static_cast<std::size_t>(n_left), stream, mr); }
  return own_code_limit->data();
}

// The probe norms the filter kernels read: zeros for an inner product (see above).
float const* sirius_physical_vector_join_stream::clustered_search::probe_filter_sq()
{
  return s.probe.ip_zero_sq ? s.probe.ip_zero_sq->data() : s.probe.sqf->data();
}

// The terms the filter limit widens by (code_limits), turned around: a code distance as an
// FP32 bound, exactly as the seeds raise theirs.
vss::code_bound_terms sirius_physical_vector_join_stream::clustered_search::code_terms()
{
  if (plan.codes_int8) {
    return s.probe.terms(row_codes{true, _lists->code_error, _lists->code_scale});
  }
  return s.probe.terms(row_codes{false, row_half_error, 1.f, row_norm_max, dim, ip});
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
bool sirius_physical_vector_join_stream::clustered_search::first_met_rule(
  rmm::device_uvector<std::int32_t>& clusters)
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

/// Chunk @p j's cluster runs.
std::vector<sirius_physical_vector_join_stream::chunk_cluster_run> const&
sirius_physical_vector_join_stream::clustered_search::runs_of(std::size_t j) const
{
  return _op._chunk_cluster_runs[j];
}

/// The FP32 rows of corpus rows @p ids (distinct) into @p out, dim floats each, in that order,
/// from wherever the corpus keeps them: the stored table, the side batches, or the corpus
/// batches' FP32 column. Returns the seconds the reads took.
double sirius_physical_vector_join_stream::clustered_search::read_fp32_rows(
  std::vector<std::int64_t> const& ids, float* out)
{
  return _op.fp32_rows().read(ids, out, stream, mr).seconds;
}

}  // namespace sirius::op
