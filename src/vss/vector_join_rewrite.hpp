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
#include <exception>
#include <string_view>

namespace duckdb {
class Binder;
class ClientContext;
class LogicalOperator;
class TableCatalogEntry;
}  // namespace duckdb

namespace sirius::vss {

struct vector_join_request;

/// How a join over @p req's corpus (@p rows rows, for about @p probe_rows probe rows) runs, chosen
/// as the plain-SQL rewrite chooses: through the codes or lists of the pinned table @p
/// pinned_corpus (built now and kept when it has none that answer), or, for a corpus the join
/// scans (@p pinned_corpus null), through codes or lists the join builds over its scan; or by brute
/// force, which returns false. @p approximate lets the session's vector_join_probes make it an
/// approximate join; @p asked_clusters > 0 does so with that many clusters and @p asked_probes
/// probes, in place of the session's settings. A scanned table whose clustered copy would not fit
/// in memory gets centroids fitted here and the engine's label, sort and merge build
/// (cluster_on_ingest). Sets the request's search mode, clustering, probes and statement_clusters.
bool choose_corpus_lists(duckdb::ClientContext& context,
                         vector_join_request& req,
                         duckdb::TableCatalogEntry* pinned_corpus,
                         std::uint64_t rows,
                         double probe_rows,
                         bool approximate,
                         std::int64_t asked_clusters = 0,
                         std::int64_t asked_probes   = 0);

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
 * equivalent are declined.
 *
 * @param plan DuckDB's plan, which stays as it is: a rewrite takes a copy apart, so whatever stops
 *        it, DuckDB can still run its own plan. A copy is not a plan for DuckDB to run in its
 * place, since it can lose what a scan was bound with, such as the files a filter had left
 * @return the rewritten plan, or null when no join was rewritten
 */
duckdb::unique_ptr<duckdb::LogicalOperator> rewrite_plain_sql_vector_joins(
  duckdb::ClientContext& context, duckdb::Binder& binder, duckdb::LogicalOperator const& plan);

/// For a catch block that goes on without what failed, saying what is done @p instead. An interrupt
/// or a fatal error is thrown on. An internal error or a lack of memory would otherwise show only
/// as a slow query: it is logged as a warning, and the result is true. False for any other
/// exception, which is the caller's to log. Call it only while @p e is being handled.
bool rethrow_or_warn(std::exception const& e, std::string_view instead);

/// Whether @p plan computes a vector distance anywhere: the only plans the rewrite can change.
bool plan_has_vector_distance(duckdb::LogicalOperator& plan);

/// Whether @p bound_plan, as DuckDB's binder leaves it, holds a per-row vector top-k: a dependent
/// join (LATERAL) whose subquery orders and limits its rows and computes a vector distance on a
/// correlated column. Looks in subqueries still held in expressions too.
bool has_bound_perrow_topk(duckdb::LogicalOperator& bound_plan);

/// `SELECT count(*)` directly over a threshold vector join: the join counts its pairs instead of
/// producing them, and the aggregate sums the one count each probe batch returns, 0 when there is
/// none. Returns how many joins were changed. For a plan Sirius is about to run, after the
/// plain-SQL rewrite; @p binder gives the table index of the projection that holds the 0.
std::size_t push_count_into_vector_joins(duckdb::Binder& binder,
                                         duckdb::unique_ptr<duckdb::LogicalOperator>& plan);

/// The aggregate push_count_into_vector_joins plans, which the extension registers in the catalog.
duckdb::AggregateFunction vector_join_count_sum_function();

}  // namespace sirius::vss
