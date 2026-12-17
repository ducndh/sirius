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

#include "op/vector_join_block_planner.hpp"

#include "cuda/vss/brute_force_search.hpp"
#include "vss/bound_gemm.hpp"
#include "vss/cluster_lists.hpp"
#include "vss/sirius_physical_vector_join_stream.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace sirius::op {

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

bool topk_settle_beside_planned(std::int64_t blocks_beside,
                                std::int64_t blocks_alone,
                                double table_bytes,
                                double host_free_bytes)
{
  if (blocks_beside < 2) { return false; }
  if (blocks_beside <= blocks_alone) { return true; }
  return table_bytes > host_free_bytes && blocks_beside <= 2 * blocks_alone;
}

std::size_t whole_device_slack(std::size_t max)
{ return std::max<std::size_t>(std::size_t{64} << 20, max / 100); }

double block_planner::pair_block_row_bytes(bool building) const
{
  auto const row    = static_cast<double>(_request.dim) * sizeof(float);
  bool const cosine = _request.metric == "cosine";
  if (!_shape.clustered) {
    // A cosine block goes on holding only its unit rows.
    return row * (cosine && building ? 2.0 : 1.0);
  }
  auto const probes = static_cast<double>(std::max<std::int64_t>(_request.n_probes, 1));
  // A row's routing edges, sorted (~45 B an edge), then their rows alone; cosine's unit rows;
  // coded lists' probe copy, norms, rounding error and limits.
  auto const edges = probes * (building ? 45.0 : static_cast<double>(sizeof(std::int64_t)));
  auto const coded = _shape.lists || _shape.half_intervals ? 0.5 * row + 4.0 * sizeof(float) : 0.0;
  return row * (cosine ? 2.0 : 1.0) + edges + coded;
}

std::size_t block_planner::pair_task_bytes(std::int64_t gathered_rows) const
{
  auto const n        = _shape.max_corpus_chunk_rows;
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
  std::size_t const edges = (std::size_t{1} << 20) * (2 * sizeof(std::int64_t) + sizeof(float));
  std::size_t const waiting =
    _shape.lists            ? (std::size_t{1} << 22) * 16
    : _shape.half_intervals ? (std::size_t{1} << 22) * 16 +
                                static_cast<std::size_t>(kHalfRadiusFlushPiece) * 41 + n * (row + 8)
                            : 0;
  // A threshold pair task over half-rounded rows settles its full logs beside the walk
  // (_shape.settle_off_walk), in buffers of its own: a piece's corpus rows, under carried
  // routing its probe rows too, and its pairs' arrays.
  std::size_t settle = 0;
  if (_shape.half_intervals && _request.mode == vss::vector_join_mode::threshold &&
      _shape.settle_off_walk) {
    auto const piece_rows  = std::max<std::size_t>(1, (std::size_t{128} << 20) / row);
    auto const piece_pairs = std::max(piece_rows, std::size_t{1} << 20);
    settle                 = piece_rows * row * (_shape.carried_routes ? 2 : 1) +
             piece_pairs * (sizeof(std::int32_t) + sizeof(std::int64_t) + sizeof(float));
  }
  // A clustered block's pair task stages the chunks after the one it searches only into memory no
  // task holds (room_to_read_ahead()), so its own room is for one chunk.
  return _shape.max_chunk_bytes + (_request.metric == "cosine" ? n * row : 0) + gathered * row +
         std::max(cuvs, gemm) + edges + waiting + settle;
}

std::int64_t block_planner::pair_block_rows(double device) const
{
  std::size_t widest_chunk = 0;
  for (std::size_t i = 0; i < _shape.num_left; ++i) {
    widest_chunk = std::max(widest_chunk, _shape.probe->chunk_rows(i));
  }
  auto const widest = static_cast<double>(widest_chunk);
  // A block over a re-read corpus takes most of the device, for the reason a top-k block does. Out
  // of its share come its pair tasks' working memory and room for the pairs they hold: a task goes
  // on past that only until its next search would not fit. What materialize concatenates once,
  // the corpus's output columns, is about 8 B a row a column.
  auto const share   = kScannedBlockDeviceShare * device / static_cast<double>(_shape.block_tasks);
  auto const scratch = static_cast<double>(
    pair_task_bytes(std::min(static_cast<std::int64_t>(widest_chunk), _shape.pair_call_rows)));
  auto const holding  = pair_block_row_bytes(false);
  auto const building = pair_block_row_bytes(true);
  // One pair task of a block at a time: its read-ahead overlaps its reads with its kernels, and
  // room for a second task would come out of the block's rows, each block reading the whole corpus
  // again.
  auto const fixed = scratch + device / 8 +
                     static_cast<double>(_shape.right_total_rows) * sizeof(std::int64_t) *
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

std::size_t block_planner::topk_settle_bytes(std::size_t rows, bool rows_on_device) const
{
  auto const k   = static_cast<std::size_t>(std::max<std::int64_t>(
    1,
    _shape.right_total_rows > 0 ? std::min<std::int64_t>(_request.k, _shape.right_total_rows)
                                  : _request.k));
  auto const row = static_cast<std::size_t>(_request.dim) * sizeof(float);
  // A settle piece's corpus and probe rows (128 MiB of each) and its pairs' arrays, as
  // read_exact_on() allocates them; the accumulators, and the answer and the materialize stage's
  // gather of them, as estimate_for_rows() counts [n x k] blocks; the block's rows where they are
  // on the device.
  auto const piece_rows  = std::max<std::size_t>(1, (std::size_t{128} << 20) / row);
  auto const piece_pairs = std::max(piece_rows, std::size_t{1} << 20);
  auto const settle      = 2 * piece_rows * row +
                      piece_pairs * (sizeof(std::int32_t) + sizeof(std::int64_t) + sizeof(float));
  return settle + (std::size_t{1} << 20) + rows * k * (sizeof(std::int64_t) + sizeof(float)) * 5 +
         (rows_on_device ? rows * row : 0);
}

std::size_t block_planner::topk_settle_held(std::size_t rows, bool rows_on_device) const
{
  auto const k   = static_cast<std::size_t>(std::max<std::int64_t>(
    1,
    _shape.right_total_rows > 0 ? std::min<std::int64_t>(_request.k, _shape.right_total_rows)
                                  : _request.k));
  auto const row = static_cast<std::size_t>(_request.dim) * sizeof(float);
  // The accumulators, one [n x k] block of distances and neighbours, and the rows where on the
  // device.
  return rows * k * (sizeof(std::int64_t) + sizeof(float)) + (rows_on_device ? rows * row : 0);
}

bool block_planner::block_rows_on_host() const
{
  auto const* off = std::getenv("SIRIUS_VSS_BLOCK_ROWS_ON_HOST");
  if (off != nullptr && std::string_view{off} == "0") { return false; }
  auto const* bounded = std::getenv("SIRIUS_VSS_BOUND_GEMM");
  return !_shape.lists && _shape.clustered && _request.metric == "l2" &&
         _request.mode != vss::vector_join_mode::threshold && _request.earlier_by.empty() &&
         _request.n_probes > 1 && _shape.gemm_search && _shape.scan_bounded &&
         (bounded == nullptr || std::strcmp(bounded, "0") != 0) &&
         vss::bound_filter_f16_supports(_request.dim);
}

std::size_t block_planner::estimate_for_rows(std::size_t n_left,
                                             bool with_routing,
                                             bool planning_a_block) const
{
  // Live at once: the accumulator, one batch's partial, and the stacked pair the
  // merge reads (2x), plus the merge output. Six [n_left x k] blocks covers it, with
  // a 1 MiB floor. Independent of the right batch count.
  auto const k     = static_cast<std::size_t>(std::max<std::int64_t>(
    _shape.right_total_rows > 0 ? std::min<std::int64_t>(_request.k, _shape.right_total_rows)
                                : _request.k,
    1));
  auto const block = n_left * k * (sizeof(std::int64_t) + sizeof(float));

  // cuVS tiles the pairwise distances against a bounded internal workspace, so its
  // scratch does not scale with the search shape -- the measured figures (~35 MB L2,
  // ~209 MB cosine, both at 50k x 50k) are workspace sizes, not a function of n. Modelled as a
  // metric-dependent constant on that basis. Leaving it out entirely is what let tasks reserve far
  // less than they used; these figures are observations from one shape, so treat them as a floor to
  // refine, not a derivation.
  auto const cuvs_scratch =
    (_request.metric == "cosine") ? (std::size_t{220} << 20) : (std::size_t{40} << 20);

  // A streamed corpus also holds the staged chunk itself; it is drawn from this task's
  // budget, so it has to be reserved here too.
  std::size_t staged_chunk = 0;
  if (_shape.corpus && _shape.corpus->is_streaming()) {
    // The chunk searched and the next, staged behind it, and the reads queued after that, all drawn
    // from the task's reservation.
    auto const depth = _shape.read_ahead_depth;
    staged_chunk     = _shape.max_chunk_bytes * (2 + (depth >= 2 ? depth : 0));
  }
  // A streamed probe side holds its chunk for the whole task, so it is live alongside the
  // corpus chunk rather than instead of it. A probe block holds its rows joined into one matrix,
  // after the chunks they were cut from are dropped.
  // A block with its rows on the host holds none of this while it searches: the chunks it was cut
  // from are gone before the search starts. It holds a slice of rows for the re-score instead.
  bool const rows_on_host = (planning_a_block || _shape.planned_blocks > 0) && block_rows_on_host();
  if (rows_on_host) {
    staged_chunk += std::size_t{256} << 20;
  } else {
    if (_shape.probe && _shape.probe->is_streaming()) {
      staged_chunk += _shape.max_probe_chunk_bytes;
    }
    if (_shape.planned_blocks > 0) {
      staged_chunk += n_left * static_cast<std::size_t>(_request.dim) * sizeof(float);
    }
  }

  // The GEMM-ranked search holds its score tile, the prepared corpus chunk ([rows x d+pad]) and
  // the prepared probe chunk at once, and a threshold search its edge buffer (1M edges to start).
  // Left out, a task under a small pool reserved a fraction of what it used, ran out mid-fold
  // and was restarted from its first chunk, over and over.
  std::size_t gemm_scratch = 0;
  if (_shape.gemm_search) {
    auto const row_bytes       = static_cast<std::size_t>(_request.dim + 4) * sizeof(float);
    std::size_t max_chunk_rows = 0;
    for (std::size_t i = 0; _shape.corpus && i < _shape.corpus->num_chunks(); ++i) {
      max_chunk_rows = std::max(max_chunk_rows, _shape.corpus->chunk_rows(i));
    }
    // A clustered search over a scanned corpus prepares one slice's probes at a time, a small part
    // of a block (1,024-d, k 10, p32: measured peak ~1.7 GB + 10 KB a probe row).
    auto const prepared_probe_rows =
      _shape.clustered && !_shape.lists ? std::min(n_left, max_chunk_rows) : n_left;
    gemm_scratch =
      vss::gemm_search_tile_bytes() + max_chunk_rows * row_bytes + prepared_probe_rows * row_bytes;
    if (_request.mode == vss::vector_join_mode::threshold) {
      gemm_scratch += (std::size_t{1} << 20) * (2 * sizeof(std::int64_t) + sizeof(float));
    }
  }

  // Clustered search: each probe row's routing edges (~45 B an edge across assignment and the
  // sort that orders them), and on the bounded paths the candidate buffer and its flush.
  std::size_t routed        = 0;
  bool const half_intervals = _shape.half_intervals;
  bool const pin_rescore    = _shape.lists_exact_pin;
  if (with_routing && _shape.clustered) {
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
      !_shape.lists && _request.metric == "l2" &&
      (_request.mode == vss::vector_join_mode::threshold ? half_intervals : probes > 1) &&
      _shape.scan_bounded;
    if (_shape.lists || scan_bounded) {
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
      for (std::size_t i = 0; _shape.corpus && i < _shape.corpus->num_chunks(); ++i) {
        max_chunk_rows = std::max(max_chunk_rows, _shape.corpus->chunk_rows(i));
      }
      auto const half_row = static_cast<std::size_t>(_request.dim) * sizeof(std::uint16_t);
      routed +=
        max_chunk_rows * (half_row + sizeof(float)) + n_left * (half_row + 4 * sizeof(float));
      if (_shape.prefix_filter && half_intervals) {
        // The two-stage filter, as in scanned_block_estimate().
        auto const d = static_cast<std::size_t>(_request.dim);
        auto const w = static_cast<std::size_t>(_shape.prefix_width);
        routed += (n_left + max_chunk_rows) * (w * sizeof(std::uint16_t) + 3 * sizeof(float)) +
                  (w + 1) * d * 8 + 8192 * (d + w) * 8 +
                  static_cast<std::size_t>(vss::f16_prefix_filter::kScratch) * 16;
      }
    }
  }

  if (rows_on_host && scanned_model_applies()) { return scanned_block_estimate(n_left, k).total(); }
  return (block * 6) + std::max(cuvs_scratch, gemm_scratch) + staged_chunk + routed +
         (std::size_t{1} << 20);
}

bool block_planner::scanned_model_applies() const
{
  return block_rows_on_host() && _shape.clustered && !_shape.lists &&
         _request.mode != vss::vector_join_mode::threshold && _request.metric == "l2" &&
         _request.n_probes > 1 && _shape.scan_bounded;
}

std::size_t block_planner::probe_load_bytes(std::int64_t rows, bool on_device) const
{
  if (!_shape.probe_splits) { return 0; }
  // One split's read at a time under the block's reservation (reads beside it run only in room
  // outside every reservation); rows kept on the device are copied out of each into the block's
  // matrix, allocated first.
  return _shape.probe_read_bytes + (on_device
                                      ? static_cast<std::size_t>(rows) *
                                          static_cast<std::size_t>(_request.dim) * sizeof(float)
                                      : 0);
}

block_bytes block_planner::scanned_block_estimate(std::size_t n_left, std::size_t k) const
{
  auto const dim        = static_cast<std::size_t>(_request.dim);
  auto const probes     = static_cast<std::size_t>(std::max<std::int64_t>(_request.n_probes, 1));
  auto const n_clusters = _shape.n_clusters;
  std::size_t max_chunk_rows = 0;
  for (std::size_t i = 0; _shape.corpus && i < _shape.corpus->num_chunks(); ++i) {
    max_chunk_rows = std::max(max_chunk_rows, _shape.corpus->chunk_rows(i));
  }
  auto const f32_row  = dim * sizeof(float);
  auto const prep_row = (dim + 4) * sizeof(float);
  auto const tile     = vss::gemm_search_tile_bytes();
  auto const piece    = std::min<std::size_t>(n_left, static_cast<std::size_t>(kRoutedPieceRows));
  bool const half_intervals = _shape.half_intervals;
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
  b.rows = n_left * k * (sizeof(float) + sizeof(std::int64_t)) +
           n_left * (dim * sizeof(std::uint16_t) + 4 * sizeof(float)) +
           n_left * probes * sizeof(std::int64_t) + n_left * 4 * sizeof(float);
  auto const capacity = std::max<std::size_t>(std::size_t{1} << 22, 4 * n_left * k);
  b.candidates        = capacity * 16;
  // The chunk searched and the next one, staged behind it. The reads queued past those
  // (read_further()) take only room left over beside a flush of a full buffer, so they are not
  // budgeted. A half-stored chunk is staged as its halves and their FP32 widening (chunk_bytes()).
  b.staged = _shape.max_chunk_bytes * 2;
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
  auto const flush      = flush_scratch(static_cast<std::int64_t>(capacity),
                                   static_cast<std::int64_t>(n_left),
                                   static_cast<std::int64_t>(k),
                                   half_intervals,
                                   false) +
                     (std::size_t{256} << 20);
  auto chunk_half = max_chunk_rows * (dim * sizeof(std::uint16_t) + 4);
  if (_shape.prefix_filter && half_intervals) {
    // The two-stage filter: the probe's projections, their norms, errors and limits, the basis
    // and the FP64 pieces projecting rows, and the scratch (counted as held); each chunk's
    // projections and their norms.
    auto const w = static_cast<std::size_t>(_shape.prefix_width);
    b.rows += n_left * (w * sizeof(std::uint16_t) + 3 * sizeof(float)) + (w + 1) * dim * 8 +
              8192 * (dim + w) * 8;
    b.candidates += static_cast<std::size_t>(vss::f16_prefix_filter::kScratch) * 16 + 64;
    chunk_half += max_chunk_rows * (w * sizeof(std::uint16_t) + sizeof(float));
  }
  b.chunk_half = chunk_half;
  b.transient  = std::max(ranked, flush) + chunk_half;
  // Shaping the answer, after the search state is gone: the answer and its copies.
  b.shaping = 6 * n_left * k * (sizeof(float) + sizeof(std::int64_t));
  b.load    = probe_load_bytes(static_cast<std::int64_t>(n_left), false);
  return b;
}

std::vector<probe_block> block_planner::cut_probe(std::int64_t block_rows,
                                                  bool snap_to_chunks) const
{
  std::int64_t total = 0;
  for (std::size_t i = 0; i < _shape.num_left; ++i) {
    total += static_cast<std::int64_t>(_shape.probe->chunk_rows(i));
  }
  std::vector<probe_block> blocks;
  if (total == 0 || block_rows <= 0) { return blocks; }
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
  if (snap_to_chunks) {
    std::vector<std::int64_t> chunk_starts{0};
    for (std::size_t i = 0; i < _shape.num_left; ++i) {
      chunk_starts.push_back(chunk_starts.back() +
                             static_cast<std::int64_t>(_shape.probe->chunk_rows(i)));
    }
    for (std::size_t j = 1; j + 1 < starts.size(); ++j) {
      auto const at     = starts[j];
      auto const next   = std::lower_bound(chunk_starts.begin(), chunk_starts.end(), at);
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
  probe_block current;
  std::size_t next_block = 1;
  std::int64_t row       = 0;
  for (std::size_t i = 0; i < _shape.num_left; ++i) {
    auto const rows = static_cast<std::int64_t>(_shape.probe->chunk_rows(i));
    for (std::int64_t at = 0; at < rows;) {
      auto const take = std::min(rows - at, starts[next_block] - row);
      current.pieces.push_back(probe_piece{i, at, at + take});
      current.rows += take;
      at += take;
      row += take;
      if (row == starts[next_block]) {
        blocks.push_back(std::move(current));
        current = probe_block{};
        ++next_block;
      }
    }
  }
  if (current.rows > 0) { blocks.push_back(std::move(current)); }
  return blocks;
}

std::pair<probe_block, probe_block> block_planner::halve(probe_block const& block)
{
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
  first.rows = keep;
  rest.rows  = rows - keep;
  return {std::move(first), std::move(rest)};
}

}  // namespace sirius::op
