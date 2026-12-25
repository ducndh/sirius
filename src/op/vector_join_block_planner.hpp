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

#include "vss/vector_join.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

// How large a probe block of the vector join is planned, and what the device holds for one.

namespace sirius::op {

/// Share of the device one probe block over a scanned corpus may plan for.
constexpr double kScannedBlockDeviceShare = 0.8;

/// Candidates a radius join's flush over half-rounded rows decides at a time
/// (half_radius_flush()): its verdicts and the pairs it takes out, 41 bytes a candidate, stay
/// within the flush margin.
constexpr std::int64_t kHalfRadiusFlushPiece = std::int64_t{1} << 20;

/// Merged candidates a top-k flush over half-rounded rows decides and logs at a time
/// (keep_half_contenders()), at the same 41 bytes a candidate.
constexpr std::size_t kHalfLogPart = std::size_t{1} << 22;

/// Probe rows of a block routed, or brought back from the host, at once.
constexpr std::int64_t kRoutedPieceRows = std::int64_t{1} << 17;

/// Probe rows a sweep over host probe rows ranks at once (rank_on_host_rows(), bound_first_met()).
constexpr std::int64_t kFirstMetPieceRows = std::int64_t{1} << 16;

/// Device bytes a top-k flush of @p pending bounded candidates allocates beside the candidate
/// buffer, for a block of @p n_left rows. Its steps run one after another, so this is the largest:
/// the gap trim (the codes grouped by row, then keep_within_row_limit()), a re-score over a host
/// pin's rows, which sorts the pairs first, and the merge. With half intervals the FP32 distances
/// are kept aside through the merge and through the trim of the pairs' log
/// (keep_half_contenders()).
std::size_t flush_scratch(
  std::int64_t pending, std::int64_t n_left, std::int64_t k, bool half_intervals, bool pin_rescore);

/// Whether a k-NN join settles each block beside the next block's walk, given the blocks that
/// plan takes and the blocks settling in place takes: where it takes no more blocks, or where the
/// table's FP32 rows (@p table_bytes) do not fit in @p host_free_bytes, so the settle reads them
/// from the drive, and it takes at most twice the blocks. Never for a single block.
[[nodiscard]] bool topk_settle_beside_planned(std::int64_t blocks_beside,
                                              std::int64_t blocks_alone,
                                              double table_bytes,
                                              double host_free_bytes);

/// What the device accounting may be off by and a reservation still count as all the device.
std::size_t whole_device_slack(std::size_t max);

/// Rows [begin, end) of probe chunk @c chunk.
struct probe_piece {
  std::size_t chunk;
  std::int64_t begin;
  std::int64_t end;
};
/// One task's probe rows when the join runs in probe blocks: pieces of consecutive probe chunks,
/// searched as one probe matrix.
struct probe_block {
  std::vector<probe_piece> pieces;
  std::int64_t rows{0};
  /// Attempts at these rows that ran out of memory, and whether one was retried as it was after
  /// failing with all the device it could be given; written under _op_mutex.
  int ooms{0};
  bool identical_retry{false};
  /// Set after an attempt that held chunks read ahead ran out of memory: its retry reads none.
  bool read_ahead_off{false};
  /// Whether the attempt running now held chunks read ahead past the next when it threw; the
  /// running attempt's search sets it, and the attempt's start and end clear it.
  mutable bool read_ahead_held{false};
};

/// A block's device bytes over a scanned corpus searched by the bounded FP16 filter with its rows
/// on the host, by phase: routing, then the search (what the rows hold, the candidate buffer, the
/// staged chunks, the gathered probe rows, and the largest per-chunk step),
/// then shaping the answer. Its peak is the largest phase. Of the per-chunk step, the GEMM's
/// score tile with a prepared chunk (chunk_prep) and a chunk rounded to half (chunk_half), apart.
struct block_bytes {
  std::size_t routing{0}, rows{0}, candidates{0}, staged{0}, gather{0}, transient{0}, shaping{0},
    chunk_prep{0}, chunk_half{0}, load{0};
  [[nodiscard]] std::size_t search() const
  {
    return rows + candidates + staged + gather + transient;
  }
  [[nodiscard]] std::size_t total() const
  {
    return std::max({load, routing, search(), shaping}) + (std::size_t{1} << 20);
  }
};

class vector_chunk_source;

/// Neighbours per probe row that sizes are planned for: @p k, or every row of a corpus that holds
/// fewer. @p corpus_rows is a count, so 0 is an empty corpus.
inline std::int64_t planned_neighbours(std::int64_t k, std::int64_t corpus_rows)
{
  return std::max<std::int64_t>(1, std::min(k, corpus_rows));
}

/// What a probe block's device estimates are read from: the corpus and probe sources, the sizes
/// recorded over their chunks, the search forms the join takes, and the blocks planned so far.
struct block_shape {
  vector_chunk_source const* corpus{nullptr};
  vector_chunk_source const* probe{nullptr};
  std::size_t num_left{0};
  std::int64_t right_total_rows{0};
  std::size_t max_chunk_bytes{0};
  std::size_t max_probe_chunk_bytes{0};
  std::size_t max_corpus_chunk_rows{0};
  /// Routed to centroids, and over how many clusters.
  bool clustered{false};
  std::size_t n_clusters{0};
  /// Searching cluster lists, and re-scoring them from their pin's FP32 rows.
  bool lists{false};
  bool lists_exact_pin{false};
  /// Half-rounded rows with their rounding errors.
  bool half_intervals{false};
  /// Probe rows whose clusters come with them from the corpus scan.
  bool carried_routes{false};
  bool probe_splits{false};
  std::size_t probe_read_bytes{0};
  std::size_t planned_blocks{0};
  std::int64_t widest_block_rows{0};
  bool gemm_search{true};
  bool scan_bounded{true};
  bool settle_off_walk{true};
  /// Corpus chunks read ahead of the walk, 0 when it reads none ahead.
  std::size_t read_ahead_depth{0};
  /// Probe blocks over a scanned corpus that run at once.
  std::size_t block_tasks{1};
  /// Probe rows one threshold search of a pair task takes.
  std::int64_t pair_call_rows{1};
};

/// Sizes probe blocks and models the device bytes a block's task holds, from the request and a
/// block_shape alone; none of it touches the device.
class block_planner {
 public:
  block_planner(vss::vector_join_request const& request, block_shape shape)
    : _request(request), _shape(shape)
  {
  }

  /// A task's modeled peak over @p n_left probe rows (not for an index join).
  [[nodiscard]] std::size_t estimate_for_rows(std::size_t n_left,
                                              bool with_routing     = true,
                                              bool planning_a_block = false) const;
  [[nodiscard]] block_bytes scanned_block_estimate(std::size_t n_left, std::size_t k) const;
  [[nodiscard]] bool scanned_model_applies() const;
  [[nodiscard]] bool block_rows_on_host() const;
  [[nodiscard]] double pair_block_row_bytes(bool building) const;
  [[nodiscard]] std::size_t pair_task_bytes(std::int64_t gathered_rows) const;
  /// Rows of a probe block in pair tasks on a device of @p device bytes.
  [[nodiscard]] std::int64_t pair_block_rows(double device) const;
  [[nodiscard]] std::size_t topk_settle_bytes(std::size_t rows, bool rows_on_device) const;
  [[nodiscard]] std::size_t topk_settle_held(std::size_t rows, bool rows_on_device) const;
  [[nodiscard]] std::size_t probe_load_bytes(std::int64_t rows, bool on_device) const;

  /// The probe's rows, in chunk order, cut into blocks of even size of at most @p block_rows rows.
  /// With @p snap_to_chunks a boundary moves to the nearest chunk boundary where both blocks it
  /// separates stay within @p block_rows.
  [[nodiscard]] std::vector<probe_block> cut_probe(std::int64_t block_rows,
                                                   bool snap_to_chunks) const;
  /// @p block cut in two: its first half, rounded up, and the rest.
  [[nodiscard]] static std::pair<probe_block, probe_block> halve(probe_block const& block);

 private:
  vss::vector_join_request const& _request;
  block_shape _shape;
};

}  // namespace sirius::op
