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

#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/function/aggregate_function.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace duckdb {
class Binder;
class ClientContext;
class LogicalOperator;
class TableCatalogEntry;
}  // namespace duckdb

namespace sirius::vss {

struct vector_join_request;

/// The quality parameter an approximate join uses when it is asked for (`SET
/// vector_join_search_mode = 'approx'`, or the table function's `search_mode => 'approx'`) without
/// one: each probe row searches ceil(1 * sqrt(C)) of the C partitions Sirius sized itself.
inline constexpr double default_vector_join_probes = 1.0;

/// An approximate join's parameters given by the table function itself rather than read from the
/// session's vector_join_probes and vector_join_clusters, which they replace one for one.
struct approximate_join_options {
  std::optional<double> probes;          ///< vector_join_probes
  std::optional<std::int64_t> clusters;  ///< vector_join_clusters
  /// Return false, so the caller can refuse the query, when the join cannot be approximate,
  /// instead of choosing an exact one.
  bool required = false;
};

/// How a join over @p req's corpus (@p rows rows, for about @p probe_rows probe rows) runs, chosen
/// as the plain-SQL rewrite chooses: through the codes or lists of the pinned table @p
/// pinned_corpus (built now and kept when it has none that answer), or, for a corpus the join
/// scans (@p pinned_corpus null), through codes or lists the join builds over its scan; or by brute
/// force, which returns false. @p approximate lets the session's vector_join_probes make it an
/// approximate join, or @p options in its place. Sets the request's search mode, clustering, probes
/// and statement_clusters.
bool choose_corpus_lists(duckdb::ClientContext& context,
                         vector_join_request& req,
                         duckdb::TableCatalogEntry* pinned_corpus,
                         std::uint64_t rows,
                         double probe_rows,
                         bool approximate,
                         approximate_join_options const& options = {});

/**
 * @brief Turn plain-SQL vector joins in an optimized DuckDB plan into the vector-join operator.
 *
 * A threshold join written as SQL -- `FROM q, r WHERE array_cosine_similarity(q.v, r.v) >= s`,
 * or the same with array_distance / array_cosine_distance -- reaches the optimizer as an
 * ANY_JOIN on that predicate, or as a FILTER over a join tree the probe relation is crossed into.
 * Either way DuckDB evaluates the predicate on every pair. The rewrite replaces it with
 * sirius_knn_join_rel over the two sides as child relations: the probe relation, and the corpus
 * as whatever relational subtree DuckDB already built around it, so any join or filter on the
 * corpus runs before the vector join rather than after it. Columns above the join are remapped to
 * the operator's outputs and the distance expression to its score. Plans the rewrite cannot prove
 * equivalent are left unchanged.
 *
 * @param inlined_ctes set when a materialized CTE carrying vectors was put back in place to expose
 *        the join; with nothing rewritten the caller should keep its own copy of the plan
 * @return how many joins were rewritten
 */
std::size_t rewrite_plain_sql_vector_joins(duckdb::ClientContext& context,
                                           duckdb::Binder& binder,
                                           duckdb::unique_ptr<duckdb::LogicalOperator>& plan,
                                           bool* inlined_ctes = nullptr);

/// Whether @p plan computes a vector distance anywhere: the only plans the rewrite can change.
bool plan_has_vector_distance(duckdb::LogicalOperator& plan);

/// `SELECT count(*)` directly over a threshold vector join: the join counts its pairs instead of
/// producing them, and the aggregate sums the one count each probe batch returns. Returns how
/// many joins were changed. For a plan Sirius is about to run, after the plain-SQL rewrite.
std::size_t push_count_into_vector_joins(duckdb::LogicalOperator& plan);

/// The aggregate push_count_into_vector_joins plans, which the extension registers in the catalog.
duckdb::AggregateFunction vector_join_count_sum_function();

}  // namespace sirius::vss
