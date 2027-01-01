/*
 * Copyright 2025, Sirius Contributors.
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

#include "op/sirius_physical_operator.hpp"
#include "op/sort_range_layout.hpp"
#include "vss/table_rows.hpp"
#include "vss/vector_join_materialized_side.hpp"

#include <cudf/column/column.hpp>

#include <cuvs/distance/distance.hpp>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace duckdb {
class SiriusContext;
}  // namespace duckdb

namespace sirius {
namespace vss {
struct statement_clustering;
}  // namespace vss
namespace op {

/**
 * @brief Adds each row's cluster to the batches of a vector join's scanned build side.
 *
 * A clustered join reads its corpus as runs of equal cluster ids, which otherwise needs a table
 * written in cluster order beforehand, with the id as a column. This labels the rows as the scan
 * delivers them instead -- the nearest centroid of the join's clustering, as an INT32 column at
 * @c label_index -- so an ORDER BY on that column above it is all that stands between an
 * unordered table and the layout the join reads. Each batch leaves sorted by label, as a copy:
 * what a partition on cluster-id ranges directly above this operator reads.
 */
class sirius_physical_vector_cluster_label : public sirius_physical_operator {
 public:
  static constexpr const SiriusPhysicalOperatorType TYPE =
    SiriusPhysicalOperatorType::VECTOR_CLUSTER_LABEL;

  /// @p centroids is borrowed from the session's index cache, which keeps a clustering for the
  /// life of the query. @p metric must be the one the clustering was fitted under.
  sirius_physical_vector_cluster_label(duckdb::vector<sirius::logical_type> types,
                                       std::size_t vector_column,
                                       std::size_t label_index,
                                       const cudf::column* centroids,
                                       std::int64_t dim,
                                       cuvs::distance::DistanceType metric,
                                       std::size_t estimated_cardinality);

  [[nodiscard]] sirius::OrderPreservationType output_order_preservation() const override
  {
    return sirius::OrderPreservationType::INSERTION_ORDER;
  }

  /// The centroids it labels by, borrowed.
  [[nodiscard]] const cudf::column* centroids() const { return _centroids; }

  /// The statement clustering whose centroids it labels by, held for the life of the plan: each
  /// execution fits it before any row is labelled (vss::run_statement_fits).
  void fit_in_statement(std::shared_ptr<vss::statement_clustering> clustering)
  {
    _statement = std::move(clustering);
  }
  [[nodiscard]] std::shared_ptr<vss::statement_clustering> const& statement() const
  {
    return _statement;
  }

  /// Holds the centroids it labels by, for the life of the plan.
  void hold_centroids(std::shared_ptr<const cudf::column> centroids)
  {
    _held_centroids = std::move(centroids);
  }

  /// Emit the vector column in half precision: each value's IEEE half bits in an INT16 child, which
  /// the join's chunk source widens as it stages a chunk. The join then reads half the bytes on
  /// every pass. The batch also carries, after its other columns, the
  /// vector column as it came (FP32) and a FLOAT column of each row's rounding error
  /// |x - half(x)|. The join filters and scores against the half rows, turns the error into an
  /// interval around each distance, and reads single FP32 rows for the pairs the intervals leave
  /// open.
  void store_half_with_exact(bool on) { _store_half = on; }

  /// As store_half_with_exact(), with the FP32 rows kept out of the batch: they go to @p side as
  /// batches of their own, in arrival order, held in a repository registered for @p reader (the
  /// join that reads them) with @p context's repository manager, and the batch carries after its
  /// other columns each row's rounding error and its vss::exact_rows_side::position() (BIGINT).
  /// What is sorted and merged downstream is then the half rows and eight bytes a row. The input
  /// becomes the side batch.
  void store_half_beside(std::shared_ptr<vss::exact_rows_side> side,
                         duckdb::SiriusContext* context,
                         const sirius_physical_operator* reader)
  {
    _store_half         = true;
    _exact_side         = std::move(side);
    _exact_side_context = context;
    _exact_side_reader  = reader;
  }

  /// With store_half_beside(): the input's column @p rowid_column holds each row's table position
  /// (it does not pass on). A batch whose rows all lie in row groups @p rows holds (see
  /// vss::table_rows) keeps no FP32 rows beside it: each row carries table_rows::locator() of its
  /// position instead, and the join reads the row from the table.
  void read_exact_from_table(std::shared_ptr<vss::table_rows> rows, std::size_t rowid_column)
  {
    _table_rows   = std::move(rows);
    _rowid_column = rowid_column;
  }
  [[nodiscard]] std::shared_ptr<vss::table_rows> const& table_rows() const { return _table_rows; }
  /// Each batch also carries, last, each row's @p probes nearest centroids from its FP32 row,
  /// nearest first, as a FLOAT list (ids below 2^24 are exact): the clusters a join routes the row
  /// to, as vss::nearest_centroid_ids() ranks them, so the join need not hold the FP32 rows to
  /// route them.
  void carry_routes(std::int64_t probes) { _route_probes = probes; }

  /// Sets @p seen once a row comes with a NaN component or a norm too large for half precision. The
  /// join over the rows as they are reads it before its first search
  /// (sirius_physical_vector_join_stream::rows_past_half_range()).
  void note_rows_past_half_range(std::shared_ptr<std::atomic<bool>> seen)
  {
    _rows_past_half_range = std::move(seen);
  }

  /// Sets @p layout's partitions before the first batch leaves: range i holds the clusters in
  /// [upper[i-1], upper[i]). The ids are known before a row is read, so the sort partition above
  /// needs no sample. @p upper must not be empty.
  void cut_ranges_at(std::shared_ptr<sort_range_layout> layout, std::vector<std::int32_t> upper)
  {
    _range_layout = std::move(layout);
    _range_upper  = std::move(upper);
  }

  /// The labeler holds a half-precision copy of a batch's vectors and the candidates of its rows;
  /// the sorted batch is a second copy of it while the input is still held. A batch that keeps its
  /// FP32 rows beside their half copy is half as large again, and so is its sorted copy.
  [[nodiscard]] std::size_t no_history_peak_memory_estimate(
    const input_stats& stats) const override;

  std::unique_ptr<operator_data> execute(const operator_data& input_data,
                                         ::cuda::stream_ref stream) override;

 private:
  std::size_t _vector_column;
  std::size_t _label_index;
  const cudf::column* _centroids;
  std::shared_ptr<vss::statement_clustering> _statement;
  std::shared_ptr<const cudf::column> _held_centroids;
  std::int64_t _dim;
  cuvs::distance::DistanceType _metric;
  bool _store_half{false};
  std::shared_ptr<vss::exact_rows_side> _exact_side;
  duckdb::SiriusContext* _exact_side_context{nullptr};
  const sirius_physical_operator* _exact_side_reader{nullptr};
  std::shared_ptr<vss::table_rows> _table_rows;
  std::optional<std::size_t> _rowid_column;
  std::int64_t _route_probes{0};
  std::shared_ptr<std::atomic<bool>> _rows_past_half_range;

  void publish_ranges(::cuda::stream_ref stream);
  std::shared_ptr<sort_range_layout> _range_layout;
  std::vector<std::int32_t> _range_upper;
  std::once_flag _ranges_published;
};

}  // namespace op
}  // namespace sirius
