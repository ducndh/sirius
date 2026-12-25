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

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cudf {
class column;
}  // namespace cudf

namespace sirius::op {
class sirius_physical_operator;
}  // namespace sirius::op

namespace duckdb {
class ColumnDefinition;
class ClientContext;
class DuckTableEntry;
class SiriusContext;
}  // namespace duckdb

namespace sirius::vss {

/// Rows a stored table holds that no committed delete removed, counted from its row groups'
/// version information without reading a column.
[[nodiscard]] std::int64_t live_table_rows(duckdb::DuckTableEntry& table);

/// Rows of a stored table's vector column read for a k-means fit: windows of consecutive rows
/// spread evenly over the stored row groups and over the positions inside a vector, so the sample
/// follows the table's rows in any stored order and reads about its own size in bytes rather
/// than the table.
struct table_sample {
  std::vector<float> rows;  ///< n_rows rows of dim values, row-major
  std::int64_t n_rows{0};
  std::int64_t table_rows{0};
  std::int64_t windows{0};
  std::int64_t window_rows{0};
  std::int64_t threads{0};         ///< threads that read the windows
  std::uint64_t storage_bytes{0};  ///< bytes they had read from storage, where Linux counts them
  double seconds{0.0};
};

/// About @p want rows of column @p column (FLOAT[@p dim]) of @p table, in at least @p min_windows
/// windows when the table has that many vectors (2,048 rows each). NULL rows and rows this
/// transaction does not see are skipped; table_rows is live_table_rows.
[[nodiscard]] table_sample sample_table_rows(duckdb::ClientContext& context,
                                             duckdb::DuckTableEntry& table,
                                             std::uint64_t column,
                                             std::int64_t dim,
                                             std::int64_t want,
                                             std::int64_t min_windows);

/// Mean bytes of a string of VARCHAR column @p column of @p table, over some 256 rows read from
/// places spread over the table; 0 when it holds none.
[[nodiscard]] std::uint64_t mean_string_bytes(duckdb::ClientContext& context,
                                              duckdb::DuckTableEntry& table,
                                              duckdb::ColumnDefinition const& column);

/// Where the clustered copy of a scanned corpus of @p rows rows of @p dim values goes when a
/// statement asks for clusters: the lists the join builds after its scan (on the GPU or in pinned
/// host blocks), or the disk-tier build (label, sort, merge) under centroids fitted first.
struct statement_placement {
  bool in_memory{true};
  bool lists_on_device{false};
  bool disk_tier{false};
  double host_need{0.0};      ///< bytes the in-memory build holds in the host pool at its peak
  double host_held{0.0};      ///< bytes the pool held outside reservations when placed
  double host_capacity{0.0};  ///< the configured host pool
  double device_capacity{0.0};
};

/// The in-memory build holds, at once, the scanned rows (FP32), the FP32 copy its FLOAT16 lists
/// keep on the host and its staging, and the lists themselves when the device does not admit them
/// (the admission rule of the build: what is left after them must still be a quarter of the device
/// and 2 GiB), beside what the pool already holds outside reservations. It goes in memory when
/// that fits the host pool's configured capacity.
[[nodiscard]] statement_placement place_statement_lists(duckdb::SiriusContext& ctx,
                                                        std::int64_t rows,
                                                        std::int64_t dim);

/// Whether @p rows FP32 rows of @p dim values take more bytes than the GPU memory limit
/// (statement_placement::device_capacity); false without a GPU.
[[nodiscard]] bool fp32_rows_exceed_device(duckdb::SiriusContext& ctx,
                                           std::int64_t rows,
                                           std::int64_t dim);

/// A clustering a statement fits for itself. The statement's bind data holds it and hands it to
/// the plan's label operator; holding it keeps its centroid column alive, so a plan may borrow the
/// column after another statement registers the same name. Once the statements are gone, the index
/// cache still holds the last column stored under the name, until the database closes.
struct statement_clustering;

/// Registers the clustering a statement over @p table fits for itself, @p n_clusters centroids
/// of @p column (FLOAT[@p dim]) for @p metric, under a name kept per connection, catalog, schema,
/// table, column and metric, or returns the one a plan of the same connection and database still
/// holds for that table, column, metric and shape. Nothing is allocated, no row is read and nothing
/// is trained here: plans ask for its centroid column (statement_centroids), and the statement fits
/// it when it runs (run_statement_fits). A later registration under the same name and another shape
/// replaces the column in the index cache, not in plans that hold it.
[[nodiscard]] std::shared_ptr<statement_clustering> register_statement_clustering(
  duckdb::ClientContext& context,
  duckdb::DuckTableEntry& table,
  const std::string& column,
  std::int64_t dim,
  const std::string& metric,
  std::int64_t n_clusters);

/// An id for @p clustering, unique in the process, which a copy of the statement's plan carries
/// in place of the clustering itself (find_statement_clustering).
[[nodiscard]] std::uint64_t statement_clustering_id(statement_clustering const& clustering);

/// The statement clustering @p id names while a statement still holds it, else null.
[[nodiscard]] std::shared_ptr<statement_clustering> find_statement_clustering(std::uint64_t id);

/// The name @p clustering is stored under in the index cache.
[[nodiscard]] const std::string& statement_clustering_name(statement_clustering const& clustering);

/// Whether @p name is one register_statement_clustering stores under.
[[nodiscard]] bool is_statement_clustering_name(const std::string& name);

/// The centroid column @p clustering holds: zeros of its shape, stored under its name in @p ctx's
/// index cache, made the first time a plan asks, until the statement's fit writes over them. A
/// statement that is only bound or prepared, and bound again when it runs, holds no column.
[[nodiscard]] const cudf::column* statement_centroids(duckdb::SiriusContext& ctx,
                                                      statement_clustering& clustering);

/// Statement clusterings some plan holds that no execution has fitted.
[[nodiscard]] std::size_t unfitted_statement_clusterings();

/// The centroids @p clustering fits.
[[nodiscard]] std::int64_t statement_clustering_clusters(statement_clustering const& clustering);

/// At the start of each execution of @p plan: fits every statement clustering its corpus labels
/// hold, on rows sampled from the table as it is now (sample_table_rows; sirius_kmeans_fit's
/// default of 128 rows a centroid and its iterations), and writes the centroids over the zeros in
/// place. Prints each fit as a phase line under SIRIUS_VECTOR_JOIN_PHASE_DEBUG.
void run_statement_fits(duckdb::ClientContext* context,
                        duckdb::SiriusContext& ctx,
                        sirius::op::sirius_physical_operator& plan);

/// Whether this execution of the statement has fitted @p clustering.
[[nodiscard]] bool statement_clustering_fitted(statement_clustering const& clustering);

}  // namespace sirius::vss
