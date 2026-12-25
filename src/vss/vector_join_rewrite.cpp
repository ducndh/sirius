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

#include "vss/vector_join_rewrite.hpp"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/catalog/catalog_entry/table_function_catalog_entry.hpp"
#include "duckdb/common/types.hpp"
#include "duckdb/function/function_binder.hpp"
#include "duckdb/function/scalar/struct_utils.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/optimizer/column_binding_replacer.hpp"
#include "duckdb/optimizer/cte_inlining.hpp"
#include "duckdb/parallel/task_scheduler.hpp"
#include "duckdb/parser/keyword_helper.hpp"
#include "duckdb/planner/binder.hpp"
#include "duckdb/planner/column_binding_map.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_between_expression.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_subquery_expression.hpp"
#include "duckdb/planner/expression/bound_unnest_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/logical_operator_deep_copy.hpp"
#include "duckdb/planner/logical_operator_visitor.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_any_join.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_cross_product.hpp"
#include "duckdb/planner/operator/logical_cte.hpp"
#include "duckdb/planner/operator/logical_cteref.hpp"
#include "duckdb/planner/operator/logical_delim_get.hpp"
#include "duckdb/planner/operator/logical_dependent_join.hpp"
#include "duckdb/planner/operator/logical_explain.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_join.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "duckdb/planner/operator/logical_top_n.hpp"
#include "duckdb/planner/operator/logical_unnest.hpp"
#include "duckdb/planner/table_filter.hpp"
#include "duckdb/storage/statistics/numeric_stats.hpp"
#include "log/logging.hpp"
#include "sirius_context.hpp"
#include "transparent/sirius_optimizer_extension.hpp"
#include "vss/access_path_cost.hpp"
#include "vss/bound_gemm.hpp"
#include "vss/cluster_lists.hpp"
#include "vss/cuvs_index_cache.hpp"
#include "vss/device_rates.hpp"
#include "vss/kmeans_functions.hpp"
#include "vss/statement_fit.hpp"
#include "vss/vector_join.hpp"
#include "vss/vector_join_binding.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sirius::vss {

namespace {

using duckdb::ColumnBinding;
using duckdb::Expression;
using duckdb::ExpressionClass;
using duckdb::ExpressionType;
using duckdb::LogicalOperator;
using duckdb::LogicalOperatorType;
using duckdb::unique_ptr;

enum class distance_kind {
  l2,
  cosine_similarity,
  cosine_distance,
  inner_product,           ///< array_inner_product: higher is closer
  negative_inner_product,  ///< array_negative_inner_product: -q.x, lower is closer
};

/// The join metric a distance function is answered with.
const char* metric_name(distance_kind k)
{
  switch (k) {
    case distance_kind::l2: return "l2";
    case distance_kind::cosine_similarity:
    case distance_kind::cosine_distance: return "cosine";
    default: return "ip";
  }
}

/// Whether a function's value grows as the pair gets closer (ordered DESC, bounded from below).
bool is_similarity(distance_kind k)
{
  return k == distance_kind::cosine_similarity || k == distance_kind::inner_product;
}

/// Whether the join answering a call of kind @p k emits a similarity (the cosine similarity, or
/// the inner product) rather than a distance. A cosine distance is emitted as one: as 1 - the
/// similarity in FLOAT it would round a near-duplicate's distance (below about 6e-8) to 0.
bool score_is_similarity(distance_kind k)
{
  return k != distance_kind::l2 && k != distance_kind::cosine_distance;
}

bool same_metric(distance_kind a, distance_kind b)
{
  return std::string_view{metric_name(a)} == metric_name(b);
}

struct distance_call {
  distance_kind kind;
  ColumnBinding a;
  ColumnBinding b;
  duckdb::idx_t dim;
};

std::optional<duckdb::idx_t> float_array_width(const duckdb::LogicalType& t)
{
  if (t.id() != duckdb::LogicalTypeId::ARRAY) { return std::nullopt; }
  if (duckdb::ArrayType::GetChildType(t).id() != duckdb::LogicalTypeId::FLOAT) {
    return std::nullopt;
  }
  return duckdb::ArrayType::GetSize(t);
}

std::optional<distance_call> as_distance_call(const Expression& e)
{
  if (e.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) { return std::nullopt; }
  auto const& f = e.Cast<duckdb::BoundFunctionExpression>();
  distance_kind kind;
  if (f.Function().GetName().GetIdentifierName() == "array_distance") {
    kind = distance_kind::l2;
  } else if (f.Function().GetName().GetIdentifierName() == "array_cosine_similarity") {
    kind = distance_kind::cosine_similarity;
  } else if (f.Function().GetName().GetIdentifierName() == "array_cosine_distance") {
    kind = distance_kind::cosine_distance;
  } else if (f.Function().GetName().GetIdentifierName() == "array_inner_product" ||
             f.Function().GetName().GetIdentifierName() == "array_dot_product") {
    kind = distance_kind::inner_product;
  } else if (f.Function().GetName().GetIdentifierName() == "array_negative_inner_product" ||
             f.Function().GetName().GetIdentifierName() == "array_negative_dot_product") {
    kind = distance_kind::negative_inner_product;
  } else {
    return std::nullopt;
  }
  if (f.GetChildren().size() != 2) { return std::nullopt; }
  for (auto const& c : f.GetChildren()) {
    if (c->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) { return std::nullopt; }
  }
  auto const wa = float_array_width(f.GetChildren()[0]->GetReturnType());
  auto const wb = float_array_width(f.GetChildren()[1]->GetReturnType());
  if (!wa || !wb || *wa != *wb) { return std::nullopt; }
  return distance_call{kind,
                       f.GetChildren()[0]->Cast<duckdb::BoundColumnRefExpression>().Binding(),
                       f.GetChildren()[1]->Cast<duckdb::BoundColumnRefExpression>().Binding(),
                       *wa};
}

bool same_pair(const distance_call& c, const ColumnBinding& a, const ColumnBinding& b)
{
  return (c.a == a && c.b == b) || (c.a == b && c.b == a);
}

/// `distance(a, b) <= eps` (or `<`), `similarity(a, b) >= s` (or `>`), either operand order.
struct threshold_predicate {
  distance_call call;
  bool strict;
  double bound;
};

std::optional<threshold_predicate> as_threshold(const Expression& e)
{
  if (!duckdb::BoundComparisonExpression::IsComparison(e)) { return std::nullopt; }
  auto const& cmp              = e.Cast<duckdb::BoundFunctionExpression>();
  auto type                    = cmp.GetExpressionType();
  const Expression* fn_side    = &duckdb::BoundComparisonExpression::Left(cmp);
  const Expression* const_side = &duckdb::BoundComparisonExpression::Right(cmp);
  if (const_side->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
    std::swap(fn_side, const_side);
    type = duckdb::FlipComparisonExpression(type);
  }
  if (const_side->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) { return std::nullopt; }
  auto const call = as_distance_call(*fn_side);
  if (!call) { return std::nullopt; }
  auto const& value = const_side->Cast<duckdb::BoundConstantExpression>().GetValue();
  if (value.IsNull() || !value.type().IsNumeric()) { return std::nullopt; }
  auto const bound = value.GetValue<double>();
  // DuckDB sorts NaN above every number, so a NaN bound keeps all pairs or none; the join would
  // compare it as IEEE does.
  if (std::isnan(bound)) { return std::nullopt; }
  bool const similarity = is_similarity(call->kind);
  switch (type) {
    case ExpressionType::COMPARE_LESSTHAN:
    case ExpressionType::COMPARE_LESSTHANOREQUALTO:
      if (similarity) { return std::nullopt; }
      break;
    case ExpressionType::COMPARE_GREATERTHAN:
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
      if (!similarity) { return std::nullopt; }
      break;
    default: return std::nullopt;
  }
  bool const strict =
    type == ExpressionType::COMPARE_LESSTHAN || type == ExpressionType::COMPARE_GREATERTHAN;
  return threshold_predicate{*call, strict, bound};
}

void split_conjunction(unique_ptr<Expression> e, std::vector<unique_ptr<Expression>>& out)
{
  if (e->GetExpressionType() == ExpressionType::CONJUNCTION_AND) {
    auto& conj = e->Cast<duckdb::BoundConjunctionExpression>();
    for (auto& child : conj.GetChildrenMutable()) {
      split_conjunction(std::move(child), out);
    }
    return;
  }
  // DuckDB folds two bounds on one expression into a BETWEEN; on a distance call that hides the
  // threshold, so it goes back to the two comparisons it stands for.
  if (e->GetExpressionType() == ExpressionType::COMPARE_BETWEEN) {
    auto& between = e->Cast<duckdb::BoundFunctionExpression>();
    if (as_distance_call(duckdb::BoundBetweenExpression::Input(between))) {
      out.push_back(duckdb::BoundComparisonExpression::Create(
        duckdb::BoundBetweenExpression::LowerComparisonType(between),
        duckdb::BoundBetweenExpression::Input(between).Copy(),
        std::move(duckdb::BoundBetweenExpression::LowerBoundMutable(between))));
      out.push_back(duckdb::BoundComparisonExpression::Create(
        duckdb::BoundBetweenExpression::UpperComparisonType(between),
        std::move(duckdb::BoundBetweenExpression::InputMutable(between)),
        std::move(duckdb::BoundBetweenExpression::UpperBoundMutable(between))));
      return;
    }
  }
  out.push_back(std::move(e));
}

/// True when DuckDB's statistics say the table column behind @p b can hold a NULL vector. A NULL
/// vector has no distance, so DuckDB orders or filters it in ways the join does not reproduce;
/// declining leaves the query to a plan that can fall back to the CPU at run time. Only a column
/// read straight from a table scan is checked; any other source reports false.
bool vector_may_hold_nulls(duckdb::ClientContext& context,
                           LogicalOperator& subtree,
                           const ColumnBinding& b)
{
  if (subtree.type == LogicalOperatorType::LOGICAL_GET) {
    auto& scan = subtree.Cast<duckdb::LogicalGet>();
    if (scan.table_index != b.table_index) { return false; }
    auto table = scan.GetTable();
    if (!table) { return false; }
    auto const pos  = scan.projection_ids.empty() ? b.column_index
                      : b.column_index < scan.projection_ids.size()
                        ? scan.projection_ids[b.column_index]
                        : scan.GetColumnIds().size();
    auto const& ids = scan.GetColumnIds();
    if (pos >= ids.size() || ids[pos].IsRowIdColumn() || ids[pos].IsEmptyColumn()) { return false; }
    try {
      auto const stats = table->GetStatistics(context, ids[pos].GetPrimaryIndex());
      return stats && stats->CanHaveNull();
    } catch (std::exception const& e) {
      rethrow_or_warn(e, "no statistics for a vector column");
      return false;
    }
  }
  for (auto& child : subtree.children) {
    if (vector_may_hold_nulls(context, *child, b)) { return true; }
  }
  return false;
}

bool has_binding(LogicalOperator& op, const ColumnBinding& b)
{
  auto const bindings = op.GetColumnBindings();
  return std::find(bindings.begin(), bindings.end(), b) != bindings.end();
}

bool has_projection_map(const LogicalOperator& op)
{
  if (op.type == LogicalOperatorType::LOGICAL_FILTER) {
    return !op.Cast<duckdb::LogicalFilter>().projection_map.empty();
  }
  switch (op.type) {
    case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
    case LogicalOperatorType::LOGICAL_ANY_JOIN:
    case LogicalOperatorType::LOGICAL_DELIM_JOIN:
    case LogicalOperatorType::LOGICAL_ASOF_JOIN: {
      auto const& join = op.Cast<duckdb::LogicalJoin>();
      return !join.left_projection_map.empty() || !join.right_projection_map.empty();
    }
    default: return false;
  }
}

/// Every column binding an expression tree reads.
void collect_bindings(const Expression& e, duckdb::column_binding_set_t& out)
{
  if (e.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
    out.insert(e.Cast<duckdb::BoundColumnRefExpression>().Binding());
  }
  duckdb::ExpressionIterator::EnumerateChildren(
    e, [&](const Expression& child) { collect_bindings(child, out); });
}

/// The columns the table function @p get reads from its children, which it finds by position and
/// not through an expression: a vector join over relations reads each one's vector and output
/// columns, any other function all there are.
duckdb::vector<ColumnBinding> columns_read_by_position(duckdb::LogicalGet& get)
{
  duckdb::vector<ColumnBinding> out;
  auto const* join   = dynamic_cast<SiriusVectorJoinBindData const*>(get.bind_data.get());
  auto const read_by = [&](LogicalOperator& child, vector_join_side const* side) {
    auto const bindings = child.GetColumnBindings();
    bool const named    = side != nullptr && side->relation_columns.size() == bindings.size();
    for (std::size_t i = 0; i < bindings.size(); ++i) {
      if (named) {
        auto const& name        = side->relation_columns[i];
        auto const& out_columns = side->output_columns;
        if (name != side->column &&
            std::find(out_columns.begin(), out_columns.end(), name) == out_columns.end()) {
          continue;
        }
      }
      out.push_back(bindings[i]);
    }
  };
  for (std::size_t i = 0; i < get.children.size(); ++i) {
    bool const probe = join != nullptr && i == 0 && join->probe_is_relation;
    read_by(*get.children[i],
            join == nullptr ? nullptr
            : probe         ? &join->req.left
                            : &join->req.right);
  }
  return out;
}

/// Whether an expression reads either vector binding other than through a distance call on the
/// pair. Those reads would need the vectors themselves above the join.
bool reads_vectors_raw(const Expression& e, const ColumnBinding& a, const ColumnBinding& b)
{
  if (auto const call = as_distance_call(e); call && same_pair(*call, a, b)) { return false; }
  if (e.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
    auto const& binding = e.Cast<duckdb::BoundColumnRefExpression>().Binding();
    if (binding == a || binding == b) { return true; }
  }
  bool raw = false;
  duckdb::ExpressionIterator::EnumerateChildren(
    e, [&](const Expression& child) { raw = raw || reads_vectors_raw(child, a, b); });
  return raw;
}

/// A distance expression over the pair, in terms of the join's score column.
unique_ptr<Expression> score_expression(duckdb::ClientContext& context,
                                        distance_kind requested,
                                        distance_kind joined,
                                        const ColumnBinding& score)
{
  auto ref = duckdb::make_uniq<duckdb::BoundColumnRefExpression>(duckdb::LogicalType::FLOAT, score);
  if (!same_metric(requested, joined)) { return nullptr; }
  // The l2 join emits the distance; the cosine join the similarity or the distance, whichever the
  // call it answers asked for (score_is_similarity); the inner-product join the inner product.
  bool const joined_similarity = score_is_similarity(joined);
  if (requested == distance_kind::l2 || requested == distance_kind::inner_product ||
      (requested == distance_kind::cosine_similarity && joined_similarity) ||
      (requested == distance_kind::cosine_distance && !joined_similarity)) {
    return ref;
  }
  duckdb::vector<unique_ptr<Expression>> args;
  if (requested == distance_kind::negative_inner_product) {
    // -q.x, exactly: a multiplication by -1 (an operator the GPU projection runs).
    args.push_back(std::move(ref));
    args.push_back(duckdb::make_uniq<duckdb::BoundConstantExpression>(duckdb::Value::FLOAT(-1.0F)));
    duckdb::ErrorData error;
    duckdb::FunctionBinder binder(context);
    return binder.BindScalarFunction(
      DEFAULT_SCHEMA, "*", std::move(args), error, /*is_operator=*/true);
  }
  args.push_back(duckdb::make_uniq<duckdb::BoundConstantExpression>(duckdb::Value::FLOAT(1.0F)));
  args.push_back(std::move(ref));
  duckdb::ErrorData error;
  duckdb::FunctionBinder binder(context);
  auto result =
    binder.BindScalarFunction(DEFAULT_SCHEMA, "-", std::move(args), error, /*is_operator=*/true);
  return result;
}

/// Replace every distance call over the pair in @p e with its score form. False if one cannot
/// be expressed through the score (a different metric than the join's).
bool replace_distance_calls(duckdb::ClientContext& context,
                            unique_ptr<Expression>& e,
                            const ColumnBinding& a,
                            const ColumnBinding& b,
                            distance_kind joined,
                            const ColumnBinding& score)
{
  if (auto const call = as_distance_call(*e); call && same_pair(*call, a, b)) {
    auto replacement = score_expression(context, call->kind, joined, score);
    if (!replacement) { return false; }
    if (replacement->GetReturnType() != e->GetReturnType()) {
      replacement = duckdb::BoundCastExpression::AddCastToType(
        context, std::move(replacement), e->GetReturnType());
    }
    e = std::move(replacement);
    return true;
  }
  bool ok = true;
  duckdb::ExpressionIterator::EnumerateChildren(*e, [&](unique_ptr<Expression>& child) {
    ok = ok && replace_distance_calls(context, child, a, b, joined, score);
  });
  return ok;
}

/// Where the probe relation sits inside a filtered join tree: the slot holding the cross
/// product it was crossed in through, and which child of that cross product it is.
struct lifted_relation {
  unique_ptr<LogicalOperator>* cross_slot{nullptr};
  std::size_t probe_child{0};
};

/// Share of all pairs a band keeps, from the min/max statistics DuckDB's statistics propagation
/// left on the join (one pair per condition, kept only if every condition got one). One condition
/// bounds an expression from below and the other from above; the band's width is the gap between
/// the bounds' midpoints, and its share is that width over the bounded expression's range -- a
/// uniform spread assumed, so skew moves it, but by a factor, not by DuckDB's ~100x.
std::optional<double> band_selectivity(duckdb::LogicalComparisonJoin const& join)
{
  auto range_of = [](duckdb::BaseStatistics const& st) -> std::optional<std::pair<double, double>> {
    if (st.GetStatsType() != duckdb::StatisticsType::NUMERIC_STATS ||
        !duckdb::NumericStats::HasMinMax(st)) {
      return std::nullopt;
    }
    try {
      return std::pair{
        duckdb::NumericStats::Min(st).DefaultCastAs(duckdb::LogicalType::DOUBLE).GetValue<double>(),
        duckdb::NumericStats::Max(st)
          .DefaultCastAs(duckdb::LogicalType::DOUBLE)
          .GetValue<double>()};
    } catch (std::exception&) {
      return std::nullopt;
    }
  };
  // Per range condition: which side bounds the other from below (left <= right means the left
  // expression is a lower bound of the right one).
  struct bound {
    std::pair<double, double> left, right;
    bool left_is_lower;
  };
  std::vector<bound> bounds;
  for (std::size_t i = 0; i < join.conditions.size(); ++i) {
    if (!join.conditions[i].IsComparison()) { return std::nullopt; }
    auto const cmp = join.conditions[i].GetComparisonType();
    bool const lower =
      cmp == ExpressionType::COMPARE_LESSTHAN || cmp == ExpressionType::COMPARE_LESSTHANOREQUALTO;
    bool const upper = cmp == ExpressionType::COMPARE_GREATERTHAN ||
                       cmp == ExpressionType::COMPARE_GREATERTHANOREQUALTO;
    if (!lower && !upper) { continue; }
    auto const& left_stats  = join.conditions[i].GetLeftStats();
    auto const& right_stats = join.conditions[i].GetRightStats();
    if (!left_stats || !right_stats) { return std::nullopt; }
    auto const l = range_of(*left_stats);
    auto const r = range_of(*right_stats);
    if (!l || !r) { return std::nullopt; }
    bounds.push_back(bound{*l, *r, lower});
  }
  if (bounds.size() != 2 || bounds[0].left_is_lower == bounds[1].left_is_lower) {
    return std::nullopt;
  }
  auto const& lo = bounds[0].left_is_lower ? bounds[0] : bounds[1];
  auto const& hi = bounds[0].left_is_lower ? bounds[1] : bounds[0];
  auto mid       = [](std::pair<double, double> const& r) { return (r.first + r.second) / 2; };
  auto span      = [](std::pair<double, double> const& r) { return r.second - r.first; };
  // Either the left side brackets the right (lo.left <= right <= hi.left) or the right brackets
  // the left (hi.right <= left <= lo.right); the reading with a positive width is the band.
  double const width_on_right = mid(hi.left) - mid(lo.left);
  double const width_on_left  = mid(lo.right) - mid(hi.right);
  double const width          = std::max(width_on_right, width_on_left);
  double const range          = width_on_right >= width_on_left ? span(lo.right) : span(lo.left);
  if (!(width > 0) || !(range > 0)) { return std::nullopt; }
  return std::min(1.0, width / range);
}

/// An inner join on `<>` conditions and range conditions that, under a threshold, is cheaper as
/// the cross product with its conditions as filters (the vector join first). One range condition
/// (`a.k < b.k`, as a self-join uses to count each pair once) keeps about half the pairs, so it
/// always is. A band (two range conditions) is when it keeps enough pairs. Joining by the band
/// first runs on DuckDB's CPU, which pays per band pair mostly to gather both vectors: on Vec-H
/// images (d = 1152, 24 threads) 8.7 us a pair (a 0.01% price band, 2.9M pairs: 25.3 s), against
/// the A5000's 0.73 ns a pair over all 1.15e10 (8.4 s). So there the vector join wins once the band
/// keeps more than about 1/12,000 of the pairs; both sides scale with d, so the ratio does not. The
/// CPU side is scaled by DuckDB's threads and the GPU side by the device's FP32 rate. The share
/// comes from band_selectivity when the join carries min/max statistics for both sides of its
/// conditions; DuckDB's own range-join estimate is the fallback, and it runs far low (that band:
/// 0.017%). SIRIUS_VSS_BAND_VECTOR_FIRST=1 takes every band vector first, =0 none. Equality joins
/// are always left alone.
bool is_inequality_join(duckdb::ClientContext& context, LogicalOperator& op)
{
  if (op.type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN) { return false; }
  auto const& join = op.Cast<duckdb::LogicalComparisonJoin>();
  if (join.join_type != duckdb::JoinType::INNER || join.conditions.empty()) { return false; }
  int ranges = 0;
  for (auto const& c : join.conditions) {
    if (!c.IsComparison()) { return false; }
    switch (c.GetComparisonType()) {
      case ExpressionType::COMPARE_NOTEQUAL:
      case ExpressionType::COMPARE_DISTINCT_FROM: break;
      case ExpressionType::COMPARE_LESSTHAN:
      case ExpressionType::COMPARE_GREATERTHAN:
      case ExpressionType::COMPARE_LESSTHANOREQUALTO:
      case ExpressionType::COMPARE_GREATERTHANOREQUALTO: ++ranges; break;
      default: return false;
    }
  }
  if (ranges <= 1) { return true; }
  if (ranges > 2) { return false; }
  auto const* env = std::getenv("SIRIUS_VSS_BAND_VECTOR_FIRST");
  if (env != nullptr && std::strcmp(env, "0") == 0) { return false; }
  if (env != nullptr && std::strcmp(env, "1") == 0) { return true; }
  double const pairs = static_cast<double>(op.children[0]->EstimateCardinality(context)) *
                       static_cast<double>(op.children[1]->EstimateCardinality(context));
  auto const from_stats = band_selectivity(join);
  double const share    = from_stats  ? *from_stats
                          : pairs > 0 ? static_cast<double>(op.EstimateCardinality(context)) / pairs
                                      : 0.0;
  auto const threads =
    std::max<double>(1.0, duckdb::TaskScheduler::GetScheduler(context).NumberOfThreads());
  double const cpu_per_pair = 8.7e-6 * 24.0 / threads;
  double const gpu_per_pair = 0.73e-9 / current_device_scale().fp32;
  bool const vector_first   = share * cpu_per_pair >= gpu_per_pair;
  SIRIUS_LOG_INFO("[vector_join_rewrite] band join keeps ~{:.2g} of {:.3g} pairs ({}): {}",
                  share,
                  pairs,
                  from_stats ? "column statistics" : "DuckDB's estimate",
                  vector_first ? "vector join first" : "left to the band join");
  return vector_first;
}

/// Find a CROSS_PRODUCT (or an inequality join) under @p slot, through operators without
/// projection maps, with the binding @p probe_vec on exactly one side and @p corpus_vec on the
/// other.
std::optional<lifted_relation> find_crossed_relation(duckdb::ClientContext& context,
                                                     unique_ptr<LogicalOperator>& slot,
                                                     const ColumnBinding& probe_vec,
                                                     const ColumnBinding& corpus_vec)
{
  auto& op = *slot;
  if (op.type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT || is_inequality_join(context, op)) {
    for (std::size_t side = 0; side < 2; ++side) {
      if (has_binding(*op.children[side], probe_vec) &&
          has_binding(*op.children[1 - side], corpus_vec)) {
        return lifted_relation{&slot, side};
      }
    }
  }
  if (has_projection_map(op)) { return std::nullopt; }
  switch (op.type) {
    case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
    case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
    case LogicalOperatorType::LOGICAL_ANY_JOIN:
    case LogicalOperatorType::LOGICAL_FILTER: break;
    default: return std::nullopt;
  }
  for (auto& child : op.children) {
    if (has_binding(*child, probe_vec)) {
      return find_crossed_relation(context, child, probe_vec, corpus_vec);
    }
  }
  return std::nullopt;
}

void resolve_types_bottom_up(LogicalOperator& op)
{
  for (auto& child : op.children) {
    resolve_types_bottom_up(*child);
  }
  op.ResolveOperatorTypes();
}

bool rewrite_enabled(duckdb::ClientContext& context)
{
  auto const* env = std::getenv("SIRIUS_VSS_SQL_REWRITE");
  if (env != nullptr && std::strcmp(env, "0") == 0) { return false; }
  duckdb::Value setting;
  if (!context.TryGetCurrentSetting("gpu_execution", setting) || setting.IsNull() ||
      !setting.GetValue<bool>()) {
    return false;
  }
  return true;
}

bool is_vector_distance(Expression const& e)
{
  if (e.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) { return false; }
  auto const& name =
    e.Cast<duckdb::BoundFunctionExpression>().Function().GetName().GetIdentifierName();
  return name == "array_distance" || name == "array_cosine_similarity" ||
         name == "array_cosine_distance" || name == "array_inner_product" ||
         name == "array_dot_product" || name == "array_negative_inner_product" ||
         name == "array_negative_dot_product";
}

bool expression_has_vector_distance(Expression const& e)
{
  if (is_vector_distance(e)) { return true; }
  bool found = false;
  duckdb::ExpressionIterator::EnumerateChildren(
    e, [&](Expression const& child) { found = found || expression_has_vector_distance(child); });
  return found;
}

/// Whether @p e computes a vector distance that reads one of @p columns.
bool computes_distance_on(Expression const& e, duckdb::column_binding_set_t const& columns)
{
  if (is_vector_distance(e)) {
    duckdb::column_binding_set_t reads;
    collect_bindings(e, reads);
    if (std::any_of(reads.begin(), reads.end(), [&](auto const& b) { return columns.count(b); })) {
      return true;
    }
  }
  bool found = false;
  duckdb::ExpressionIterator::EnumerateChildren(
    e, [&](Expression const& child) { found = found || computes_distance_on(child, columns); });
  return found;
}

/// Whether @p pred holds for an operator below @p op, or for @p op, asked in that order. Operators
/// of the subqueries a bound plan still keeps in its expressions count as below.
bool any_bound_operator(LogicalOperator& op, std::function<bool(LogicalOperator&)> const& pred)
{
  for (auto& child : op.children) {
    if (any_bound_operator(*child, pred)) { return true; }
  }
  bool found                                   = false;
  std::function<void(Expression&)> const visit = [&](Expression& e) {
    if (e.GetExpressionClass() == ExpressionClass::BOUND_SUBQUERY) {
      auto& subquery = e.Cast<duckdb::BoundSubqueryExpression>().SubqueryMutable().plan;
      found          = found || (subquery && any_bound_operator(*subquery, pred));
    }
    duckdb::ExpressionIterator::EnumerateChildren(
      e, [&](unique_ptr<Expression>& child) { visit(*child); });
  };
  duckdb::LogicalOperatorVisitor::EnumerateExpressions(
    op, [&](unique_ptr<Expression>* e) { visit(**e); });
  return found || pred(op);
}

/// Whether the subquery side @p subquery of a dependent join sorts and limits its rows, and
/// computes a vector distance on one of the join's correlated columns @p columns.
bool is_bound_perrow_topk(LogicalOperator& subquery, duckdb::CorrelatedColumns const& columns)
{
  duckdb::column_binding_set_t correlated;
  for (auto const& c : columns) {
    correlated.insert(c.binding);
  }
  bool top_k    = false;
  bool distance = false;
  return any_bound_operator(subquery, [&](LogicalOperator& op) {
    top_k = top_k || (op.type == LogicalOperatorType::LOGICAL_LIMIT &&
                      op.children[0]->type == LogicalOperatorType::LOGICAL_ORDER_BY);
    duckdb::LogicalOperatorVisitor::EnumerateExpressions(op, [&](unique_ptr<Expression>* e) {
      distance = distance || computes_distance_on(**e, correlated);
    });
    // A projection may pass a correlated column up under another name.
    if (op.type == LogicalOperatorType::LOGICAL_PROJECTION) {
      auto const table = op.Cast<duckdb::LogicalProjection>().table_index;
      for (std::size_t i = 0; i < op.expressions.size(); ++i) {
        auto const& e = *op.expressions[i];
        if (e.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
            correlated.count(e.Cast<duckdb::BoundColumnRefExpression>().Binding())) {
          correlated.insert(ColumnBinding(table, duckdb::ProjectionIndex(i)));
        }
      }
    }
    return top_k && distance;
  });
}

/// How a join over a corpus runs: the codes, partitions and lists of a pinned corpus, built here
/// and kept, or those a scanned corpus gets from the join itself; or brute force. The plain-SQL
/// rewrite and the table function choose the same way.
class corpus_lists_chooser {
 public:
  /// With @p may_build false, only lists that are there already are considered.
  explicit corpus_lists_chooser(duckdb::ClientContext& context, bool may_build = true)
    : _context(context), _may_build(may_build)
  {
  }

  /// The statement's own cluster count and probes (sirius_knn_join's n_clusters and n_probes), in
  /// place of the session's vector_join_clusters and vector_join_probes.
  void ask_clusters(std::int64_t n_clusters, std::int64_t n_probes)
  {
    _asked_clusters = n_clusters;
    _asked_probes   = n_probes;
  }

  /// `SET vector_join_probes = c` (c > 0) makes a join that can go through cluster lists
  /// approximate, as `ivfflat.probes` does in pgvector: each probe row searches its n_p nearest
  /// clusters. The lists are those of the clustering `vector_join_clustering` names, when it is
  /// one of this column's, or else lists that would answer exactly. With no such lists they are
  /// built inside the query (build_lists_in_query) and kept for later statements, the way a hash
  /// join builds its table: a join amortizes its index over one statement, so the build is
  /// charged to it. The setting does not apply when the build is refused or disabled
  /// (SIRIUS_VSS_BUILD_IN_QUERY=0). c = 0, the default, is the exact join.
  ///
  /// How many clusters N such a build makes is `vector_join_clusters`, or when that is 0 the
  /// count with the least estimated build plus search time for @p probe_rows
  /// (choose_cluster_count): sqrt(rows) clusters (at most 1,024) for a few thousand probe rows,
  /// more for a probe side in the millions. On lists Sirius sized itself n_p is then
  /// min(ceil(c * sqrt(N)), N) (scaled_probes), so the same c gives about the same recall
  /// whichever N was built. Against lists the user built or named, and under an explicit
  /// vector_join_clusters, c is the number of clusters searched, rounded up (literal_probes).
  bool use_approximate_lists(vector_join_request& req,
                             duckdb::SiriusContext& ctx,
                             const std::string& catalog,
                             const std::string& schema,
                             const std::string& table,
                             const std::string& column,
                             std::uint64_t rows,
                             double probe_rows,
                             bool scanned)
  {
    duckdb::Value setting;
    double c                    = static_cast<double>(_asked_probes);
    std::int64_t fixed_clusters = _asked_clusters;
    if (_asked_clusters == 0) {
      if (!_context.TryGetCurrentSetting("vector_join_probes", setting) || setting.IsNull()) {
        return false;
      }
      // Negative and NaN values are refused by the SET; any that reach here run the exact join.
      c = setting.GetValue<double>();
      if (_context.TryGetCurrentSetting("vector_join_clusters", setting) && !setting.IsNull()) {
        fixed_clusters = std::max<std::int64_t>(setting.GetValue<std::int64_t>(), 0);
      }
    }
    if (!(c > 0.0)) { return false; }
    bool const cosine    = req.metric == "cosine";
    bool const ip        = req.metric == "ip";
    auto const n_rows    = static_cast<std::int64_t>(rows);
    auto const auto_name = auto_lists_name(catalog, schema, table, column, req.metric);
    std::optional<exact_lists_choice> choice;
    if (!scanned && _context.TryGetCurrentSetting("vector_join_clustering", setting) &&
        !setting.IsNull() && !setting.ToString().empty()) {
      choice = find_named_lists(
        _context, ctx, setting.ToString(), catalog, schema, table, column, cosine, n_rows);
      // An inner-product join searches FLOAT16 (re-scored) or FP32 rows only.
      if (choice && ip && !ip_searchable(ctx, *choice)) { choice.reset(); }
    }
    auto const kept = [&] {
      return find_exact_lists(_context, ctx, catalog, schema, table, column, cosine, n_rows, 2, ip);
    };
    if (!choice && !scanned) { choice = kept(); }
    if (!choice) {
      auto const* build_env = std::getenv("SIRIUS_VSS_BUILD_IN_QUERY");
      if (build_env != nullptr && std::strcmp(build_env, "0") == 0) {
        auto const line = std::format(
          "'{}' has no clustering to probe {} clusters of, and SIRIUS_VSS_BUILD_IN_QUERY=0 "
          "forbids fitting one in the statement, so it is joined exactly",
          table,
          c);
        SIRIUS_LOG_WARN("[vector_join_rewrite] {}", line);
        if (std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
          std::fprintf(stderr, "[vecjoin-plan] %s\n", line.c_str());
        }
        return false;
      }
      if (req.dim % 16 != 0) { return false; }
      auto n_clusters = std::min(fixed_clusters, n_rows);
      if (n_clusters == 0) {
        // On the device whatever their encoding.
        access_path_shape shape;
        shape.probe_rows           = std::max(probe_rows, 1.0);
        shape.corpus_rows          = static_cast<double>(rows);
        shape.dim                  = static_cast<double>(req.dim);
        shape.list_bytes_per_value = planned_list_bytes_per_value(!cosine && !ip, req.dim);
        n_clusters =
          choose_cluster_count(access_path_cost{current_device_scale()}, shape, c).n_clusters;
      }
      if (scanned) { choice = fit_for_engine_build(req, ctx, n_clusters, rows); }
      if (scanned && !choice) { choice = lists_in_statement(req, n_clusters); }
      if (!scanned) {
        choice = build_lists_in_query(
          ctx, req, catalog, schema, table, column, rows, n_clusters, auto_name, kept);
      }
    }
    if (!choice) { return false; }
    req.n_probes = fixed_clusters == 0 && (scanned || choice->clustering == auto_name)
                     ? scaled_probes(c, choice->n_clusters)
                     : literal_probes(c, choice->n_clusters);
    if (!scanned) {
      req.search_mode = vector_join_search_mode::approx;
      req.clustering  = choice->clustering;
      req.lists_id    = choice->lists_id;
    }
    SIRIUS_LOG_INFO(
      "[vector_join_rewrite] searching '{}' through {} of the {} clusters of '{}' "
      "(vector_join_probes = {})",
      table,
      req.n_probes,
      choice->n_clusters,
      choice->clustering,
      c);
    return true;
  }

  /// Picks how a join over a pinned corpus runs. Under vector_join_probes, approximately through
  /// cluster lists (use_approximate_lists). Otherwise exactly: brute force over the pinned rows,
  /// or every cluster of its lists searched (the same answer, from fewer bytes and on tensor
  /// cores), by access_path_cost on the estimated probe rows. With no lists it builds them first
  /// (kept for later queries, like an index) when building and searching beats brute force,
  /// unless SIRIUS_VSS_BUILD_IN_QUERY=0. SIRIUS_VSS_ACCESS_PATH=lists|brute forces the choice.
  bool use_lists(vector_join_request& req,
                 duckdb::TableCatalogEntry& table,
                 const std::string& column,
                 std::uint64_t rows,
                 double probe_rows)
  {
    // `SET vector_join_index = cagra`: a top-k join over a pinned corpus walks a graph over it,
    // built in the statement or reused. A threshold join is not one, and stays on the lists.
    duckdb::Value index_setting;
    if (_context.TryGetCurrentSetting("vector_join_index", index_setting) &&
        !index_setting.IsNull() && index_setting.ToString() == "cagra" &&
        req.mode == vector_join_mode::per_row_top_k &&
        (req.metric == "l2" || req.metric == "cosine")) {
      req.search_mode = vector_join_search_mode::index;
      return true;
    }
    return use_lists(req,
                     table.ParentCatalog().GetName().GetIdentifierName(),
                     table.ParentSchema().name.GetIdentifierName(),
                     table.name.GetIdentifierName(),
                     column,
                     rows,
                     probe_rows,
                     &table);
  }

  /// use_lists for a corpus the join scans itself (@p pinned_table null): the same choices over
  /// the same costs, but the lists are the join's own, built once its scan is done
  /// (lists_in_statement), since there is no pin to build them from now or to keep them beside.
  bool use_lists(vector_join_request& req,
                 const std::string& catalog,
                 const std::string& schema,
                 const std::string& table_name,
                 const std::string& column,
                 std::uint64_t rows,
                 double probe_rows,
                 duckdb::TableCatalogEntry* pinned_table,
                 bool approximate = true)
  {
    bool const scanned = pinned_table == nullptr;
    auto const* forced = std::getenv("SIRIUS_VSS_ACCESS_PATH");
    std::string_view const force{forced != nullptr ? forced : "cost"};
    if (force == "brute") { return false; }
    auto sirius_ctx = _context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
    if (!sirius_ctx) { return false; }
    if (approximate &&
        use_approximate_lists(
          req, *sirius_ctx, catalog, schema, table_name, column, rows, probe_rows, scanned)) {
      return true;
    }
    bool const cosine = req.metric == "cosine";
    bool const ip     = req.metric == "ip";
    // INT8 codes answer an l2 join through the bounded search, re-scored in FP32; of the joins
    // that reach here, the per-row top-k is the one measured with them, so only it may get them.
    bool const int8_ok =
      !scanned && !cosine && !ip && req.mode == vector_join_mode::per_row_top_k &&
      bound_filter_f16_supports(req.dim) && bound_filter_int8_supports(req.dim, /*rescored=*/true);
    auto const kept = [&] {
      return find_exact_lists(_context,
                              *sirius_ctx,
                              catalog,
                              schema,
                              table_name,
                              column,
                              cosine,
                              static_cast<std::int64_t>(rows),
                              1,
                              ip,
                              int8_ok);
    };
    auto choice = scanned ? std::nullopt : kept();
    auto pin    = scanned
                    ? nullptr
                    : sirius_ctx->get_scan_manager().find_pinned_entry_for_duckdb_table(
                     catalog, schema, table_name, sirius::vss::table_identity_of(*pinned_table));
    access_path_shape shape;
    shape.probe_rows       = std::max(probe_rows, 1.0);
    shape.corpus_rows      = static_cast<double>(rows);
    shape.dim              = static_cast<double>(req.dim);
    shape.corpus_on_device = pin != nullptr && pin->tier == cucascade::memory::Tier::GPU;
    access_path_cost const cost{current_device_scale()};
    double const brute = cost.brute(shape);
    auto describe      = [&](exact_lists_choice const& c) {
      shape.list_bytes_per_value =
        c.encoding == list_encoding::uint8 || c.encoding == list_encoding::int8 ? 1
             : c.encoding == list_encoding::float16                                  ? 2
                                                                                     : 4;
      shape.lists_on_device  = c.on_device;
      shape.n_clusters       = static_cast<double>(c.n_clusters);
      shape.inexact_unseeded = c.encoding == list_encoding::float16 && !c.seeded;
    };
    if (!choice) {
      auto const* build_env = std::getenv("SIRIUS_VSS_BUILD_IN_QUERY");
      if (force == "cost" && build_env != nullptr && std::strcmp(build_env, "0") == 0) {
        return false;
      }
      // The exact join's compact layout, when it beats brute force: one list of codes, UINT8 or
      // FLOAT16 (FP32 lists hold the same bytes as the pin and never pay). It is searched whole,
      // its bound lowered as it goes, so there is no clustering to fit: partitions would only cut
      // the corpus into smaller GEMMs.
      if (req.dim % 16 != 0) { return false; }
      shape.list_bytes_per_value = planned_list_bytes_per_value(!cosine && !ip, req.dim);
      shape.lists_on_device      = true;
      shape.n_clusters           = 1;
      shape.unit_rows            = cosine;
      double const built         = cost.codes(shape) + cost.lists(shape);
      if (force == "cost" && built >= brute) {
        SIRIUS_LOG_INFO(
          "[vector_join_rewrite] '{}': brute force ({:.3f} s est.) over writing its codes "
          "({:.3f} s)",
          table_name,
          brute,
          built);
        return false;
      }
      SIRIUS_LOG_INFO(
        "[vector_join_rewrite] '{}': writing its codes and searching them ({:.3f} s est.) over "
        "brute force ({:.3f} s)",
        table_name,
        built,
        brute);
      // Float rows are coded as FLOAT16 or as rotated INT8, whichever the cost model estimates
      // faster for this join (choose_exact_codes); where it prefers FLOAT16, the build still
      // writes INT8 codes if only they fit on the device. SIRIUS_VSS_EXACT_CODES=float16|int8
      // forces one.
      auto int8 = int8_codes::never;
      if (int8_ok) {
        auto const* codes_env = std::getenv("SIRIUS_VSS_EXACT_CODES");
        std::string_view const asked{codes_env != nullptr ? codes_env : "cost"};
        shape.k                         = static_cast<double>(std::max<std::int64_t>(req.k, 1));
        access_path_shape float16_shape = shape, int8_shape = shape;
        float16_shape.list_bytes_per_value = 2;
        int8_shape.list_bytes_per_value    = 1;
        bool const prefer_int8 = choose_exact_codes(cost, shape) == exact_codes_choice::int8;
        int8                   = asked == "float16"               ? int8_codes::never
                                 : asked == "int8" || prefer_int8 ? int8_codes::preferred
                                                                  : int8_codes::to_fit;
        SIRIUS_LOG_INFO(
          "[vector_join_rewrite] '{}': codes as {} (est. float16 {:.3f} s, int8 {:.3f} s, "
          "SIRIUS_VSS_EXACT_CODES = {})",
          table_name,
          int8 == int8_codes::preferred ? "int8"
          : int8 == int8_codes::to_fit  ? "float16, or int8 if only they fit on the device"
                                        : "float16",
          cost.exact_codes(float16_shape),
          cost.exact_codes(int8_shape),
          asked);
        if (std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
          std::fprintf(stderr,
                       "[vecjoin-plan] codes: %s (est. float16 %.3f s, int8 %.3f s)\n",
                       int8 == int8_codes::preferred ? "int8"
                       : int8 == int8_codes::to_fit  ? "float16 unless only int8 fits"
                                                     : "float16",
                       cost.exact_codes(float16_shape),
                       cost.exact_codes(int8_shape));
        }
      }
      choice = scanned ? lists_in_statement(req, 1)
                       : build_lists_in_query(
                           *sirius_ctx,
                           req,
                           catalog,
                           schema,
                           table_name,
                           column,
                           rows,
                           1,
                           codes_lists_name(catalog, schema, table_name, column, req.metric),
                           kept,
                           int8);
      if (!choice) { return false; }
    }
    describe(*choice);
    double const listed = cost.lists(shape);
    bool const fp32     = choice->encoding == list_encoding::float32;
    if (force == "cost" && (fp32 || listed >= brute)) {
      SIRIUS_LOG_INFO(
        "[vector_join_rewrite] '{}': brute force ({:.3f} s est.) over the lists of '{}' ({:.3f} s)",
        table_name,
        brute,
        choice->clustering,
        listed);
      req.statement_clusters = 0;
      return false;
    }
    req.n_probes = choice->n_clusters;
    if (!scanned) {
      req.search_mode = vector_join_search_mode::approx;
      req.clustering  = choice->clustering;
      req.lists_id    = choice->lists_id;
    }
    SIRIUS_LOG_INFO(
      "[vector_join_rewrite] searching '{}' through the lists of clustering '{}' ({:.3f} s est. vs "
      "brute force {:.3f} s)",
      table_name,
      choice->clustering,
      listed,
      brute);
    return true;
  }

  /// Neither the fit nor the build looks for a cancel, so it is looked for around them.
  void stop_if_interrupted() const
  {
    if (_context.IsInterrupted()) { throw duckdb::InterruptException(); }
  }

  /// Lists an inner-product join can search: FLOAT16 rows with their FP32 rows kept (the bounded
  /// search, re-scored in FP32), or FP32 rows.
  static bool ip_searchable(duckdb::SiriusContext& ctx, exact_lists_choice const& choice)
  {
    if (choice.encoding == list_encoding::float32) { return true; }
    if (choice.encoding != list_encoding::float16) { return false; }
    auto const lists = find_cluster_lists(ctx, choice.clustering);
    return lists != nullptr && lists->id == choice.lists_id && lists->has_exact_rows() &&
           bound_filter_f16_supports(lists->dim);
  }

  /// The name lists built inside a query are kept under. Cosine lists hold unit rows, and
  /// inner-product lists are FLOAT16 where an l2 join's may be UINT8, so each metric has its own.
  static std::string auto_lists_name(const std::string& catalog,
                                     const std::string& schema,
                                     const std::string& table,
                                     const std::string& column,
                                     const std::string& metric)
  {
    return std::string{kAutoClusteringPrefix} +
           build_ann_index_cache_key(catalog, schema, table, column, metric);
  }

  /// The name the exact join's single list of codes, built inside a query, is kept under: apart
  /// from the approximate join's partitions, which it must not stand in for.
  static std::string codes_lists_name(const std::string& catalog,
                                      const std::string& schema,
                                      const std::string& table,
                                      const std::string& column,
                                      const std::string& metric)
  {
    return std::string{kAutoClusteringPrefix} + "codes_" +
           build_ann_index_cache_key(catalog, schema, table, column, metric);
  }

  /// Held while the lists kept under one name are built, so that connections which want the same
  /// ones at once build them once. Taken with no admission permit, and the build asks for none,
  /// so no holder of the lock waits for a statement that waits for the lock.
  std::unique_lock<std::timed_mutex> lock_lists_build(duckdb::SiriusContext& ctx,
                                                      std::string const& name)
  {
    static std::mutex guard;
    static std::map<std::pair<duckdb::SiriusContext const*, std::string>, std::timed_mutex> builds;
    auto& build = [&]() -> std::timed_mutex& {
      std::lock_guard lock{guard};
      return builds[{&ctx, name}];
    }();
    std::unique_lock lock{build, std::defer_lock};
    while (!lock.try_lock_for(std::chrono::milliseconds{20})) {
      stop_if_interrupted();
    }
    return lock;
  }

  /// The lists build_lists_in_query would write, left to the join to build over the corpus it
  /// scans (vector_join_request::statement_clusters): described as the FLOAT16 lists they are
  /// unless every value turns out to be a byte, for the costs that choose between them and brute
  /// force.
  static std::optional<exact_lists_choice> lists_in_statement(vector_join_request& req,
                                                              std::int64_t n_clusters)
  {
    req.statement_clusters = std::max<std::int64_t>(n_clusters, 1);
    return exact_lists_choice{std::string{"(built by the join over its scan)"},
                              req.statement_clusters,
                              list_encoding::float16,
                              true,
                              n_clusters == 1};
  }

  /// Fits a clustering of the pinned column into @p n_clusters and writes its lists, under @p name,
  /// which later queries find them by: UINT8 when every value is a byte (the build checks), else
  /// FLOAT16, which keeps the FP32 rows to re-score against. Nullopt, and the join runs by brute
  /// force, when the build is refused (no room for the lists or their FP32 copy). @p kept looks for
  /// lists that serve this join, asked again once no other connection is building them.
  template <class Kept>
  std::optional<exact_lists_choice> build_lists_in_query(duckdb::SiriusContext& ctx,
                                                         vector_join_request const& req,
                                                         const std::string& catalog,
                                                         const std::string& schema,
                                                         const std::string& table,
                                                         const std::string& column,
                                                         std::uint64_t rows,
                                                         std::int64_t n_clusters,
                                                         std::string const& name,
                                                         Kept const& kept,
                                                         int8_codes int8 = int8_codes::never)
  {
    if (!_may_build) { return std::nullopt; }
    bool const cosine = req.metric == "cosine";
    auto const lock   = lock_lists_build(ctx, name);
    if (auto choice = kept()) { return choice; }
    try {
      auto const table_identity = pinned_table_identity(_context, catalog, schema, table);
      kmeans_fit_request fit;
      fit.name           = name;
      fit.catalog        = catalog;
      fit.schema         = schema;
      fit.table          = table;
      fit.table_identity = table_identity;
      fit.column         = column;
      fit.dim            = req.dim;
      fit.spec.n_clusters =
        std::clamp<std::int64_t>(n_clusters, 1, static_cast<std::int64_t>(rows));
      stop_if_interrupted();
      run_kmeans_fit(ctx, fit);
      stop_if_interrupted();
      kmeans_assign_request lists;
      lists.clustering     = name;
      lists.catalog        = catalog;
      lists.schema         = schema;
      lists.table          = table;
      lists.table_identity = table_identity;
      lists.column         = column;
      lists.dim            = req.dim;
      // Inner-product lists are FLOAT16 like cosine's, but of the rows as they are.
      run_kmeans_build_lists(
        ctx,
        lists,
        cosine || req.metric == "ip" ? list_storage::float16 : list_storage::exact,
        false,
        cosine,
        int8);
    } catch (std::exception const& e) {
      // An interrupt leaves by rethrow_or_warn, and centroids without lists are freed by no unpin.
      erase_cluster_lists(ctx, name);
      ctx.get_cuvs_index_cache().erase(name);
      if (!rethrow_or_warn(e, "searching '" + table + "' without lists")) {
        SIRIUS_LOG_INFO(
          "[vector_join_rewrite] building lists for '{}' declined: {}", table, e.what());
      }
      return std::nullopt;
    }
    stop_if_interrupted();
    SIRIUS_LOG_INFO(
      "[vector_join_rewrite] built lists '{}' ({} clusters) for '{}' inside the query",
      name,
      n_clusters,
      table);
    return find_named_lists(
      _context, ctx, name, catalog, schema, table, column, cosine, static_cast<std::int64_t>(rows));
  }

  /// A scanned table whose clustered copy the in-memory build cannot hold (place_statement_lists):
  /// centroids fitted now, on rows read from the stored table, and the corpus labelled, sorted
  /// and merged as it is scanned, as under a named clustering (cluster_on_ingest), which spills
  /// to the disk tier. Nullopt leaves the lists to the join, as before: a corpus they fit, or one
  /// that does not come straight from a table.
  std::optional<exact_lists_choice> fit_for_engine_build(vector_join_request& req,
                                                         duckdb::SiriusContext& ctx,
                                                         std::int64_t n_clusters,
                                                         std::uint64_t rows)
  {
    if (!req.build_from_scan || req.right.is_view || req.right.from_relation ||
        req.right.table.empty()) {
      return std::nullopt;
    }
    auto& entry =
      duckdb::Catalog::GetEntry(_context,
                                duckdb::CatalogType::TABLE_ENTRY,
                                duckdb::QualifiedName(duckdb::Identifier(req.right.catalog),
                                                      duckdb::Identifier(req.right.schema),
                                                      duckdb::Identifier(req.right.table)));
    auto* table = dynamic_cast<duckdb::DuckTableEntry*>(&entry);
    if (table == nullptr) { return std::nullopt; }
    // The rows the table holds less its committed deletes, from its row groups' version
    // information: the bind-time estimate counts whole row groups.
    rows                  = static_cast<std::uint64_t>(live_table_rows(*table));
    auto const placement  = place_statement_lists(ctx, static_cast<std::int64_t>(rows), req.dim);
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    char why[512];
    std::snprintf(
      why,
      sizeof(why),
      "built in memory, the clustered copy of %llu live rows of %lld values holds %.2f GiB "
      "of the host pool at once (the scanned rows, their FP32 copy and its staging%s, beside "
      "%.2f GiB the pool holds outside reservations) against its %.2f GiB",
      static_cast<unsigned long long>(rows),
      static_cast<long long>(req.dim),
      placement.host_need / kGiB,
      placement.lists_on_device ? ", the lists on the device" : ", and the lists",
      placement.host_held / kGiB,
      placement.host_capacity / kGiB);
    std::string const where =
      placement.in_memory ? "in memory: lists the join builds after its scan"
      : placement.disk_tier
        ? "to the engine's label, sort and merge build, which spills to the disk tier, under "
          "centroids fitted now"
        : "to the engine's label, sort and merge build under centroids fitted now (no disk tier "
          "is configured, so it must fit the host pool)";
    SIRIUS_LOG_INFO(
      "[vector_join_rewrite] '{}': {} clusters asked; the clustered corpus goes {}. {}",
      req.right.table,
      n_clusters,
      where,
      why);
    if (std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
      std::fprintf(stderr, "[vecjoin-plan] placement: %s; %s\n", where.c_str(), why);
    }
    if (placement.in_memory) { return std::nullopt; }
    req.statement = register_statement_clustering(
      _context, *table, req.right.column, req.dim, req.metric, n_clusters);
    auto const& name       = statement_clustering_name(*req.statement);
    req.statement_clusters = 0;
    req.search_mode        = vector_join_search_mode::approx;
    req.clustering         = name;
    req.cluster_on_ingest  = true;
    return exact_lists_choice{
      name, statement_clustering_clusters(*req.statement), list_encoding::float16, false, false};
  }

 private:
  duckdb::ClientContext& _context;
  bool _may_build;
  std::int64_t _asked_clusters{0};
  std::int64_t _asked_probes{0};
};

class rewriter {
 public:
  rewriter(duckdb::ClientContext& context,
           duckdb::Binder& binder,
           unique_ptr<LogicalOperator>& root)
    : _context(context),
      _binder(binder),
      _root(root),
      _only_explained(root->type == LogicalOperatorType::LOGICAL_EXPLAIN &&
                      root->Cast<duckdb::LogicalExplain>().explain_type ==
                        duckdb::ExplainType::EXPLAIN_STANDARD)
  {
  }

  std::size_t run()
  {
    std::size_t rewrites = 0;
    inline_vector_ctes(_root);
    lift_distance_residuals(_root);
    // A pattern reads the types of the operator it replaces by position, and neither the optimizer
    // nor a rewrite below an operator keeps them in step with its columns.
    resolve_types_bottom_up(*_root);
    // One pattern per pass: a rewrite moves subtrees, so the search restarts from the root.
    auto const pass = [&] {
      _read_by_position.clear();
      note_columns_read_by_position(*_root);
      return try_one(_root);
    };
    while (rewrites < 16 && pass()) {
      ++rewrites;
      resolve_types_bottom_up(*_root);
    }
    return rewrites;
  }

 private:
  /// DuckDB keeps a predicate over both sides of an inner join among the join's own conditions. One
  /// that computes a distance goes back to a filter above the join, where the matchers read it.
  void lift_distance_residuals(unique_ptr<LogicalOperator>& op)
  {
    for (auto& child : op->children) {
      if (child) { lift_distance_residuals(child); }
    }
    if (op->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN) { return; }
    auto& join = op->Cast<duckdb::LogicalComparisonJoin>();
    if (join.join_type != duckdb::JoinType::INNER) { return; }
    auto const lifted = [](duckdb::JoinCondition const& c) {
      return !c.IsComparison() && expression_has_vector_distance(c.GetJoinExpression());
    };
    auto const n_lifted = std::count_if(join.conditions.begin(), join.conditions.end(), lifted);
    if (n_lifted == 0 || static_cast<std::size_t>(n_lifted) == join.conditions.size()) { return; }

    auto filter = duckdb::make_uniq<duckdb::LogicalFilter>();
    duckdb::vector<duckdb::JoinCondition> kept;
    for (auto& c : join.conditions) {
      if (lifted(c)) {
        filter->expressions.push_back(std::move(c.JoinExpressionReference()));
      } else {
        kept.push_back(std::move(c));
      }
    }
    join.conditions = std::move(kept);
    // The filter reads columns the join's maps may have pruned, and passes up the columns the join
    // passed up before the maps were cleared, in the same positions.
    auto const before = op->GetColumnBindings();
    join.left_projection_map.clear();
    join.right_projection_map.clear();
    auto const after = op->GetColumnBindings();
    if (before != after) {
      for (auto const& b : before) {
        auto const at = std::find(after.begin(), after.end(), b);
        filter->projection_map.emplace_back(static_cast<duckdb::idx_t>(at - after.begin()));
      }
    }
    filter->SetEstimatedCardinality(op->estimated_cardinality);
    filter->children.push_back(std::move(op));
    filter->children[0]->ResolveOperatorTypes();
    filter->ResolveOperatorTypes();
    op = std::move(filter);
  }

  /// DuckDB turns a subplan that appears twice into a materialized CTE (COMMON_SUBPLAN), so a
  /// self-join written as `images JOIN part ... JOIN images JOIN part` reaches the matcher with
  /// both sides as CTE scans, and a scan of a materialized CTE has no vectors to search. A CTE that
  /// carries an ARRAY column is put back in place, a copy per scan, as DuckDB's own CTE inlining
  /// does; one it would refuse to inline (volatile functions and the like) is left. The caller
  /// keeps DuckDB's plan when nothing is rewritten after all.
  void inline_vector_ctes(unique_ptr<LogicalOperator>& op)
  {
    for (auto& child : op->children) {
      inline_vector_ctes(child);
    }
    if (op->type != LogicalOperatorType::LOGICAL_MATERIALIZED_CTE) { return; }
    auto& cte        = op->Cast<duckdb::LogicalCTE>();
    auto& definition = cte.children[0];
    definition->ResolveOperatorTypes();
    bool const vector =
      std::any_of(definition->types.begin(), definition->types.end(), [](auto const& t) {
        return t.id() == duckdb::LogicalTypeId::ARRAY;
      });
    if (!vector) { return; }
    duckdb::PreventInlining prevent;
    prevent.VisitOperator(*definition);
    if (prevent.prevent_inlining) { return; }
    bool copied_all = true;
    std::function<void(unique_ptr<LogicalOperator>&)> fill =
      [&](unique_ptr<LogicalOperator>& node) {
        if (node->type == LogicalOperatorType::LOGICAL_CTE_REF) {
          auto& ref = node->Cast<duckdb::LogicalCTERef>();
          if (ref.cte_index != cte.table_index) { return; }
          unique_ptr<LogicalOperator> copy;
          try {
            duckdb::LogicalOperatorDeepCopy deep_copy(_binder, nullptr);
            copy = deep_copy.DeepCopy(definition);
          } catch (std::exception const& e) {
            rethrow_or_warn(e, "a CTE is not put in place");
            copied_all = false;
            return;
          }
          copy->ResolveOperatorTypes();
          duckdb::vector<unique_ptr<Expression>> columns;
          auto const bindings = copy->GetColumnBindings();
          for (std::size_t i = 0; i < bindings.size(); ++i) {
            columns.push_back(
              duckdb::make_uniq<duckdb::BoundColumnRefExpression>(copy->types[i], bindings[i]));
          }
          auto projection =
            duckdb::make_uniq<duckdb::LogicalProjection>(ref.table_index, std::move(columns));
          projection->children.push_back(std::move(copy));
          node = std::move(projection);
          return;
        }
        for (auto& child : node->children) {
          fill(child);
        }
      };
    auto body = std::move(cte.children[1]);
    fill(body);
    if (!copied_all) {
      cte.children[1] = std::move(body);  // the scans left are still served by the CTE
      return;
    }
    op = std::move(body);
  }

  /// What a column of the replaced operator becomes: the score, a corpus column, or -- for a
  /// LATERAL correlated on more than its vector -- a probe column.
  struct join_col {
    bool is_score;
    ColumnBinding corpus_col;
    distance_kind kind;
    ColumnBinding probe_col{};
  };

  /// A predicate on a pair's two rows inside a LATERAL, `corpus.column <op> probe.column`, on a
  /// column both sides carry. The first piece of general pair predicates: today only `<` and
  /// `<>` on an integer column of a pinned self-join, which the operator evaluates by the keys of
  /// earlier_by / other_by.
  struct pair_predicate {
    enum class op : std::uint8_t { lt, ne };
    std::string column;
    op cmp{op::lt};
  };

  /// What a LATERAL top-1 with a pair predicate and a cap on its score answers: per probe row the
  /// nearest pair the predicate keeps, if it is within the cap -- the operator's best-match
  /// threshold join (keep => 'best'), the cap as its bound in the join's score space.
  struct lateral_best_match {
    double eps;
    pair_predicate pair;
  };

  /// A projection a rewrite installed in place of the operator it replaced.
  struct installed_projection {
    duckdb::TableIndex index;
    LogicalOperator* op;
  };

  /// Installs @p replacement in @p slot under a projection that emits the replaced operator's
  /// columns in their original positions, so everything above that reads columns by position --
  /// projection maps, and the scans of a CTE or a delim join the operator fed -- reads what it
  /// read before. @p exprs has one expression per column of the replaced operator, over
  /// @p replacement's outputs; a null one, for a column nothing reads, becomes a typed NULL.
  installed_projection install(unique_ptr<LogicalOperator>& slot,
                               unique_ptr<LogicalOperator> replacement,
                               duckdb::vector<unique_ptr<Expression>> exprs)
  {
    for (std::size_t i = 0; i < exprs.size(); ++i) {
      if (!exprs[i]) {
        // The NULL only holds the position. A nested one (usually the vector column, unread
        // under a count(*)) is a constant the GPU cannot build, and any scalar NULL holds it
        // as well.
        auto const& type = _slot_types[i];
        exprs[i]         = duckdb::make_uniq<duckdb::BoundConstantExpression>(
          duckdb::Value(type.IsNested() ? duckdb::LogicalType::INTEGER : type));
      }
    }
    auto const index = _binder.GenerateTableIndex();
    auto proj        = duckdb::make_uniq<duckdb::LogicalProjection>(index, std::move(exprs));
    proj->children.push_back(std::move(replacement));
    proj->ResolveOperatorTypes();
    auto* op = proj.get();
    slot     = std::move(proj);
    return {index, op};
  }

  /// Points the column references above @p p at it instead of at the replaced operator.
  void remap_above(const installed_projection& p)
  {
    duckdb::ColumnBindingReplacer replacer;
    replacer.stop_operator = p.op;
    for (std::size_t i = 0; i < _slot_bindings.size(); ++i) {
      replacer.replacement_bindings.emplace_back(
        _slot_bindings[i], ColumnBinding{p.index, duckdb::ProjectionIndex(i)}, p.op->types[i]);
    }
    replacer.VisitOperator(*_root);
  }

  /// Where @p b sat in the replaced operator's output, if it was there.
  std::optional<std::size_t> slot_position(const ColumnBinding& b) const
  {
    for (std::size_t i = 0; i < _slot_bindings.size(); ++i) {
      if (_slot_bindings[i] == b) { return i; }
    }
    return std::nullopt;
  }

  /// Notes what the table functions under @p op read by position, for for_each_expression_outside.
  void note_columns_read_by_position(LogicalOperator& op)
  {
    if (op.type == LogicalOperatorType::LOGICAL_GET && !op.children.empty()) {
      _read_by_position[&op] = columns_read_by_position(op.Cast<duckdb::LogicalGet>());
    }
    for (auto& child : op.children) {
      if (child) { note_columns_read_by_position(*child); }
    }
  }

  /// Walk the plan outside @p skip, handing @p fn every expression slot, and for each column a
  /// table function reads by position a reference to it. DuckDB keeps a projection under every
  /// other operator that reads its child by position.
  void for_each_expression_outside(LogicalOperator& op,
                                   const LogicalOperator* skip,
                                   const std::function<void(unique_ptr<Expression>&)>& fn) const
  {
    if (&op == skip) { return; }
    duckdb::LogicalOperatorVisitor::EnumerateExpressions(
      op, [&](unique_ptr<Expression>* e) { fn(*e); });
    if (auto const read = _read_by_position.find(&op); read != _read_by_position.end()) {
      for (auto const& binding : read->second) {
        unique_ptr<Expression> column = duckdb::make_uniq<duckdb::BoundColumnRefExpression>(
          duckdb::LogicalType(duckdb::LogicalTypeId::ANY), binding);
        fn(column);
      }
    }
    for (auto& child : op.children) {
      if (child) { for_each_expression_outside(*child, skip, fn); }
    }
  }

  bool try_one(unique_ptr<LogicalOperator>& slot)
  {
    // What the operator a rewrite may replace emits, taken before the rewrite takes it apart.
    switch (slot->type) {
      case LogicalOperatorType::LOGICAL_ANY_JOIN:
      case LogicalOperatorType::LOGICAL_FILTER:
      case LogicalOperatorType::LOGICAL_DELIM_JOIN:
      case LogicalOperatorType::LOGICAL_TOP_N:
      case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
        _slot_bindings = slot->GetColumnBindings();
        _slot_types    = slot->types;
        break;
      default: break;
    }
    // Top-down: a top-k or threshold shape above a cross product has to claim it before the
    // cross product alone would be read as an unbounded all-pairs join.
    bool const rewritten = [&] {
      switch (slot->type) {
        case LogicalOperatorType::LOGICAL_ANY_JOIN: return try_any_join(slot);
        case LogicalOperatorType::LOGICAL_FILTER: return try_filter(slot);
        case LogicalOperatorType::LOGICAL_DELIM_JOIN: return try_lateral_topk(slot);
        case LogicalOperatorType::LOGICAL_TOP_N: return try_global_topk(slot);
        case LogicalOperatorType::LOGICAL_CROSS_PRODUCT: return try_scalar_distance(slot);
        default: return false;
      }
    }();
    if (rewritten) { return true; }
    for (auto& child : slot->children) {
      if (child && try_one(child)) { return true; }
    }
    return false;
  }

  /// `distance(t.v, (SELECT v FROM q))` computed for every row: a cross product with a one-row
  /// scalar subquery whose vector is read only through distance calls on the pair. That is a join
  /// with no bound, so it becomes a threshold join every pair passes.
  bool try_scalar_distance(unique_ptr<LogicalOperator>& slot)
  {
    auto& cross = *slot;
    for (std::size_t pi = 0; pi < 2; ++pi) {
      auto& probe_slot = cross.children[pi];
      // Find the scalar vector this side exposes, and the distance calls reading it above.
      if (probe_slot->type != LogicalOperatorType::LOGICAL_PROJECTION) { continue; }
      auto const probe_bindings = probe_slot->GetColumnBindings();
      if (probe_bindings.size() != 1) { continue; }
      auto const probe_vec = probe_bindings[0];
      std::optional<distance_call> pair;
      bool ok = true;
      for_each_expression_outside(*_root, slot.get(), [&](unique_ptr<Expression>& e) {
        std::function<void(const Expression&)> walk = [&](const Expression& x) {
          if (auto const c = as_distance_call(x); c && (c->a == probe_vec || c->b == probe_vec)) {
            if (pair && (!same_pair(*pair, c->a, c->b) || !same_metric(pair->kind, c->kind))) {
              ok = false;
            }
            if (!pair) { pair = c; }
            return;
          }
          if (x.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
              x.Cast<duckdb::BoundColumnRefExpression>().Binding() == probe_vec) {
            ok = false;
          }
          duckdb::ExpressionIterator::EnumerateChildren(x, walk);
        };
        walk(*e);
      });
      if (!ok || !pair) { continue; }
      auto const corpus_vec = pair->a == probe_vec ? pair->b : pair->a;
      if (!has_binding(*cross.children[1 - pi], corpus_vec)) { continue; }
      if (vector_may_hold_nulls(_context, *cross.children[1 - pi], corpus_vec)) { continue; }
      if (reads_vectors_raw_anywhere(slot.get(), corpus_vec, probe_vec)) { continue; }
      auto probe        = std::move(probe_slot);
      auto probe_vec_in = probe_vec;
      if (!unwrap_scalar_subquery(probe, probe_vec_in)) {
        probe_slot = std::move(probe);  // not a scalar subquery: an unbounded join, leave it
        continue;
      }
      duckdb::column_binding_set_t used;
      for_each_expression_outside(
        *_root, slot.get(), [&](unique_ptr<Expression>& e) { collect_bindings(*e, used); });
      auto corpus = std::move(cross.children[1 - pi]);
      probe->ResolveOperatorTypes();
      corpus->ResolveOperatorTypes();
      duckdb::vector<ColumnBinding> passthrough;
      std::vector<join_col> cols;
      for (auto const& b : corpus->GetColumnBindings()) {
        if (used.count(b) && b != corpus_vec) {
          passthrough.push_back(b);
          cols.push_back({false, b, pair->kind});
        }
      }
      build_topk(slot,
                 std::move(probe),
                 std::move(corpus),
                 probe_vec_in,
                 corpus_vec,
                 *pair,
                 /*k=*/1,
                 passthrough,
                 cols,
                 used,
                 vector_join_mode::threshold,
                 /*probe_scalar=*/true);
      return true;
    }
    return false;
  }

  /// Whether anything above @p node reads @p v raw (not inside a distance call on (v, other)).
  bool reads_vectors_raw_anywhere(const LogicalOperator* node,
                                  const ColumnBinding& v,
                                  const ColumnBinding& other)
  {
    bool raw = false;
    for_each_expression_outside(*_root, node, [&](unique_ptr<Expression>& e) {
      if (reads_vectors_raw(*e, v, other)) { raw = true; }
    });
    return raw;
  }

  /// Substitute references to the projections in @p projs (by table index) with the expressions
  /// they project, recursively, so an expression reads the operators below them.
  /// @p e with the aggregate's value -- @p value itself when it is one field, or a
  /// struct_extract of it -- replaced by the field it holds (@p fields). Null when @p e still
  /// reads the value some other way.
  static unique_ptr<Expression> substitute_value(const Expression& e,
                                                 const ColumnBinding& value,
                                                 bool single,
                                                 const std::vector<unique_ptr<Expression>>& fields)
  {
    if (e.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
        e.Cast<duckdb::BoundColumnRefExpression>().Binding() == value) {
      return single ? fields[0]->Copy() : nullptr;
    }
    if (e.GetExpressionClass() == ExpressionClass::BOUND_FUNCTION) {
      auto const& fn = e.Cast<duckdb::BoundFunctionExpression>();
      if ((fn.Function().GetName().GetIdentifierName() == "struct_extract" ||
           fn.Function().GetName().GetIdentifierName() == "struct_extract_at") &&
          fn.BindInfo() && !fn.GetChildren().empty() &&
          fn.GetChildren()[0]->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
          fn.GetChildren()[0]->Cast<duckdb::BoundColumnRefExpression>().Binding() == value) {
        auto const idx = fn.BindInfo()->Cast<duckdb::StructExtractBindData>().index;
        return !single && idx < fields.size() ? fields[idx]->Copy() : nullptr;
      }
    }
    auto copy = e.Copy();
    bool ok   = true;
    duckdb::ExpressionIterator::EnumerateChildren(*copy, [&](unique_ptr<Expression>& child) {
      if (!ok) { return; }
      auto replaced = substitute_value(*child, value, single, fields);
      if (!replaced) {
        ok = false;
        return;
      }
      child = std::move(replaced);
    });
    return ok ? std::move(copy) : nullptr;
  }

  static unique_ptr<Expression> inline_projections(
    const Expression& e, const std::vector<duckdb::LogicalProjection*>& projs)
  {
    if (e.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
      auto const& b = e.Cast<duckdb::BoundColumnRefExpression>().Binding();
      for (auto* proj : projs) {
        if (proj->table_index == b.table_index && b.column_index < proj->expressions.size()) {
          return inline_projections(*proj->expressions[b.column_index], projs);
        }
      }
    }
    auto copy = e.Copy();
    duckdb::ExpressionIterator::EnumerateChildren(
      *copy, [&](unique_ptr<Expression>& child) { child = inline_projections(*child, projs); });
    return copy;
  }

  /// use_lists for a corpus relation the join scans: named after the table it reads, when it is
  /// one, for the log.
  bool use_lists_over_scan(vector_join_request& req,
                           LogicalOperator& corpus,
                           std::uint64_t rows,
                           double probe_rows)
  {
    std::string name = "corpus";
    if (corpus.type == LogicalOperatorType::LOGICAL_GET) {
      if (auto table = corpus.Cast<duckdb::LogicalGet>().GetTable()) {
        name = table->name.GetIdentifierName();
      }
    }
    return corpus_lists_chooser{_context, !_only_explained}.use_lists(
      req, "", "", name, req.right.column, rows, probe_rows, nullptr);
  }

  /// DuckDB's join order can push an inner join or a filter from above a LATERAL into its subquery
  /// side: DELIM_JOIN(probe, JOIN(lateral, t)). When none of them reads the probe, the same rows
  /// come from JOIN(DELIM_JOIN(probe, lateral), t), where the LATERAL is again the delim join's
  /// whole subquery side. Moves them there, under a projection that keeps the delim join's column
  /// layout, and leaves the LATERAL itself to the next pass.
  bool hoist_out_of_lateral(unique_ptr<LogicalOperator>& slot, std::size_t sub_child)
  {
    auto& dj = *slot;
    duckdb::column_binding_set_t probe_set;
    for (auto const& b : dj.children[1 - sub_child]->GetColumnBindings()) {
      probe_set.insert(b);
    }
    std::function<bool(LogicalOperator&)> has_delim_get = [&](LogicalOperator& op) {
      if (op.type == LogicalOperatorType::LOGICAL_DELIM_GET) { return true; }
      return std::any_of(
        op.children.begin(), op.children.end(), [&](auto& c) { return c && has_delim_get(*c); });
    };
    unique_ptr<LogicalOperator>* at = &dj.children[sub_child];
    std::vector<LogicalOperator*> path_ops;
    while (true) {
      auto& op         = **at;
      std::size_t next = 0;
      if (op.type == LogicalOperatorType::LOGICAL_FILTER && op.children.size() == 1) {
        next = 0;
      } else if (op.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
                 op.Cast<duckdb::LogicalComparisonJoin>().join_type == duckdb::JoinType::INNER) {
        bool const in0 = has_delim_get(*op.children[0]);
        if (in0 == has_delim_get(*op.children[1])) { return false; }
        next = in0 ? 0 : 1;
      } else {
        break;
      }
      bool reads_probe = false;
      duckdb::LogicalOperatorVisitor::EnumerateExpressions(op, [&](unique_ptr<Expression>* e) {
        duckdb::column_binding_set_t reads;
        collect_bindings(**e, reads);
        for (auto const& b : reads) {
          if (probe_set.count(b)) { reads_probe = true; }
        }
      });
      if (reads_probe) { return false; }
      path_ops.push_back(&op);
      at = &op.children[next];
    }
    if (at == &dj.children[sub_child]) { return false; }
    auto const* top = at->get();
    while (top->type == LogicalOperatorType::LOGICAL_PROJECTION) {
      top = top->children[0].get();
    }
    if (top->type != LogicalOperatorType::LOGICAL_UNNEST &&
        top->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
      return false;
    }

    // Projection maps select child columns by position, and every child on the path changes
    // shape. They only prune, and the projection installed above restores the delim join's
    // columns by binding, so they are dropped on the path. The delim join itself keeps exactly
    // what that projection and the moved operators read: an unread vector left in its output
    // would need a NULL of the vector's type as a placeholder, which the GPU cannot build.
    duckdb::column_binding_set_t needed(_slot_bindings.begin(), _slot_bindings.end());
    for (auto* op : path_ops) {
      duckdb::LogicalOperatorVisitor::EnumerateExpressions(
        *op, [&](unique_ptr<Expression>* e) { collect_bindings(**e, needed); });
    }
    std::array<duckdb::vector<duckdb::ProjectionIndex>, 2> maps;
    for (std::size_t side = 0; side < 2; ++side) {
      auto const binds =
        side == sub_child ? (*at)->GetColumnBindings() : dj.children[side]->GetColumnBindings();
      for (std::size_t i = 0; i < binds.size(); ++i) {
        if (needed.count(binds[i])) { maps[side].emplace_back(i); }
      }
      if (maps[side].empty()) { return false; }
      if (maps[side].size() == binds.size()) { maps[side].clear(); }
    }
    for (auto* op : path_ops) {
      if (op->type == LogicalOperatorType::LOGICAL_FILTER) {
        op->Cast<duckdb::LogicalFilter>().projection_map.clear();
      } else {
        op->Cast<duckdb::LogicalJoin>().left_projection_map.clear();
        op->Cast<duckdb::LogicalJoin>().right_projection_map.clear();
      }
    }
    auto& dj_join = dj.Cast<duckdb::LogicalJoin>();
    dj_join.left_projection_map.assign(maps[0].begin(), maps[0].end());
    dj_join.right_projection_map.assign(maps[1].begin(), maps[1].end());
    auto lateral           = std::move(*at);
    auto path              = std::move(dj.children[sub_child]);
    dj.children[sub_child] = std::move(lateral);
    *at                    = std::move(slot);
    slot                   = std::move(path);
    resolve_types_bottom_up(*slot);
    duckdb::vector<unique_ptr<Expression>> exprs;
    for (std::size_t i = 0; i < _slot_bindings.size(); ++i) {
      exprs.push_back(
        duckdb::make_uniq<duckdb::BoundColumnRefExpression>(_slot_types[i], _slot_bindings[i]));
    }
    auto hoisted = std::move(slot);
    remap_above(install(slot, std::move(hoisted), std::move(exprs)));
    SIRIUS_LOG_DEBUG("[vector_join_rewrite] moved a join/filter out of a LATERAL's subquery side");
    return true;
  }

  /// `probe, LATERAL (SELECT ... FROM corpus ORDER BY distance(probe.v, corpus.v) LIMIT k)`, as
  /// DuckDB decorrelates it: DELIM_JOIN(probe, PROJECTION* <- UNNEST <- AGGREGATE[arg_min(
  /// struct_pack(fields), distance, k) GROUP BY v] <- PROJECTION* <- CROSS(corpus, DELIM_GET)).
  /// That is a per-row top-k join, so it becomes one.
  bool try_lateral_topk(unique_ptr<LogicalOperator>& slot)
  {
    auto decline = [](int where) {
      SIRIUS_LOG_DEBUG("[vector_join_rewrite] LATERAL top-k shape not matched (check {})", where);
      return false;
    };
    auto& dj = slot->Cast<duckdb::LogicalComparisonJoin>();
    // A projection map only selects which child columns the join passes up; the replacement
    // projection emits exactly the columns the plan above reads, so it does not matter here.
    // The LATERAL is correlated on the probe vector and possibly on other probe columns too.
    if (dj.join_type != duckdb::JoinType::INNER || dj.duplicate_eliminated_columns.empty() ||
        dj.conditions.size() != dj.duplicate_eliminated_columns.size() || dj.children.size() != 2) {
      return decline(1);
    }
    std::vector<ColumnBinding> delim_cols;
    for (auto const& e : dj.duplicate_eliminated_columns) {
      if (e->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) { return decline(2); }
      delim_cols.push_back(e->Cast<duckdb::BoundColumnRefExpression>().Binding());
    }
    std::size_t pi = 2;
    for (std::size_t c = 0; c < 2; ++c) {
      if (std::all_of(delim_cols.begin(), delim_cols.end(), [&](auto const& b) {
            return has_binding(*dj.children[c], b);
          })) {
        pi = c;
      }
    }
    if (pi == 2) { return decline(3); }
    auto& sub_slot = dj.children[1 - pi];

    // Subquery side, top-down: projections, then either the unnest of the aggregate's list of k
    // rows or -- LIMIT 1 -- the aggregate's single value directly.
    std::vector<duckdb::LogicalProjection*> above;
    LogicalOperator* cur = sub_slot.get();
    // DuckDB pushes a filter on the LATERAL's output (`WHERE m.sim >= 0.97`) into the subquery,
    // under its projections and above the aggregate. Read as a cap on the score, it is kept for
    // the best-match shape below; with nothing above it, it is hoisted out instead, as before. Its
    // projection map only selects which of its child's bindings pass up, unrenamed, so the
    // projections above still read the bindings below it.
    duckdb::LogicalFilter* cap_filter = nullptr;
    while (true) {
      if (cur->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        above.push_back(&cur->Cast<duckdb::LogicalProjection>());
        cur = cur->children[0].get();
        continue;
      }
      if (cur->type == LogicalOperatorType::LOGICAL_FILTER && !above.empty() && !cap_filter &&
          cur->children.size() == 1) {
        cap_filter = &cur->Cast<duckdb::LogicalFilter>();
        cur        = cur->children[0].get();
        continue;
      }
      break;
    }
    duckdb::LogicalUnnest* unnest = nullptr;
    LogicalOperator* agg_op       = cur;
    if (cur->type == LogicalOperatorType::LOGICAL_UNNEST && cur->expressions.size() == 1) {
      unnest = &cur->Cast<duckdb::LogicalUnnest>();
      agg_op = unnest->children[0].get();
    } else if (cur->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
      return hoist_out_of_lateral(slot, 1 - pi) || decline(4);
    }
    if (agg_op->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) { return decline(5); }
    auto& agg = agg_op->Cast<duckdb::LogicalAggregate>();
    if (agg.groups.size() != delim_cols.size() || agg.expressions.size() != 1 ||
        agg.grouping_sets.size() > 1) {
      return decline(6);
    }
    auto const& aggr  = agg.expressions[0]->Cast<duckdb::BoundAggregateExpression>();
    auto const& aname = aggr.Function().GetName().GetIdentifierName();
    // arg_min/arg_max(value, key[, k]); for LIMIT 1 over the key alone, min/max(key).
    bool const by_key = aname == "min" || aname == "max";
    bool const ascending =
      aname == "arg_min" || aname == "arg_min_nulls_last" || aname == "min_by" || aname == "min";
    bool const descending =
      aname == "arg_max" || aname == "arg_max_nulls_last" || aname == "max_by" || aname == "max";
    auto const arity = unnest ? std::size_t{3} : by_key ? std::size_t{1} : std::size_t{2};
    if ((!ascending && !descending) || (unnest && by_key) || aggr.GetChildren().size() != arity ||
        aggr.GetFilter() || aggr.GetAggregateType() != duckdb::AggregateType::NON_DISTINCT ||
        aggr.GetOrderBys()) {
      return decline(7);
    }
    // The column the subquery's values are read from: the unnested row, or the aggregate itself.
    auto const value_binding = unnest
                                 ? ColumnBinding(unnest->unnest_index, duckdb::ProjectionIndex(0))
                                 : ColumnBinding(agg.aggregate_index, duckdb::ProjectionIndex(0));
    if (unnest) {
      // The unnest must read the aggregate's list.
      auto const& un = unnest->expressions[0]->Cast<duckdb::BoundUnnestExpression>();
      if (un.Child()->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
          un.Child()->Cast<duckdb::BoundColumnRefExpression>().Binding() !=
            ColumnBinding(agg.aggregate_index, duckdb::ProjectionIndex(0))) {
        return decline(8);
      }
    }

    // Below the aggregate: projections, then CROSS(corpus, DELIM_GET).
    std::vector<duckdb::LogicalProjection*> below;
    unique_ptr<LogicalOperator>* below_slot = &agg.children[0];
    while ((*below_slot)->type == LogicalOperatorType::LOGICAL_PROJECTION) {
      below.push_back(&(*below_slot)->Cast<duckdb::LogicalProjection>());
      below_slot = &(*below_slot)->children[0];
    }
    auto& cross = **below_slot;
    // A pair predicate (`WHERE s.id < r.id`) joins the corpus to the correlated columns.
    bool const pair_join =
      cross.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
      cross.Cast<duckdb::LogicalComparisonJoin>().join_type == duckdb::JoinType::INNER &&
      cross.Cast<duckdb::LogicalComparisonJoin>().conditions.size() == 1 &&
      cross.Cast<duckdb::LogicalComparisonJoin>().conditions[0].IsComparison() &&
      cross.Cast<duckdb::LogicalComparisonJoin>().left_projection_map.empty() &&
      cross.Cast<duckdb::LogicalComparisonJoin>().right_projection_map.empty() &&
      cross.children.size() == 2;
    if (cross.type != LogicalOperatorType::LOGICAL_CROSS_PRODUCT && !pair_join) {
      return decline(9);
    }
    // The best-match shape needs both its cap and its pair predicate; either alone is not it.
    if ((cap_filter != nullptr) != pair_join) { return decline(30); }
    std::size_t dgi = 2;
    for (std::size_t c = 0; c < 2; ++c) {
      if (cross.children[c]->type == LogicalOperatorType::LOGICAL_DELIM_GET) { dgi = c; }
    }
    if (dgi == 2) { return decline(10); }
    // The delim get emits the correlated columns in the delim join's order.
    auto const delim_bindings = cross.children[dgi]->GetColumnBindings();
    if (delim_bindings.size() != delim_cols.size()) { return decline(11); }

    auto const ordering = inline_projections(*aggr.GetChildren()[by_key ? 0 : 1], below);
    auto const call     = as_distance_call(*ordering);
    auto const vec_at   = [&](const ColumnBinding& b) {
      return static_cast<std::size_t>(std::find(delim_bindings.begin(), delim_bindings.end(), b) -
                                      delim_bindings.begin());
    };
    if (!call) { return decline(12); }
    auto const vi = std::min(vec_at(call->a), vec_at(call->b));
    if (vi >= delim_bindings.size()) { return decline(12); }
    auto const delim_vec  = delim_bindings[vi];
    auto const probe_vec  = delim_cols[vi];
    auto const corpus_vec = call->a == delim_vec ? call->b : call->a;
    if (is_similarity(call->kind) != descending) { return decline(13); }
    if (vector_may_hold_nulls(_context, *dj.children[pi], probe_vec) ||
        vector_may_hold_nulls(_context, *cross.children[1 - dgi], corpus_vec)) {
      return decline(19);
    }
    // The aggregate groups by exactly the correlated columns; group g is delim column
    // group_delim[g], which the probe has as delim_cols[group_delim[g]].
    std::vector<std::size_t> group_delim;
    for (auto const& g : agg.groups) {
      auto const group = inline_projections(*g, below);
      if (group->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) { return decline(14); }
      auto const at = vec_at(group->Cast<duckdb::BoundColumnRefExpression>().Binding());
      if (at >= delim_bindings.size() ||
          std::find(group_delim.begin(), group_delim.end(), at) != group_delim.end()) {
        return decline(14);
      }
      group_delim.push_back(at);
    }
    std::int64_t k = 1;
    if (unnest) {
      auto const& kexpr = *aggr.GetChildren()[2];
      if (kexpr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) { return decline(15); }
      k = kexpr.Cast<duckdb::BoundConstantExpression>().GetValue().GetValue<std::int64_t>();
      if (k <= 0) { return decline(16); }
    }

    // The aggregate's value: struct_pack(fields) or a single field, each a corpus column or the
    // distance itself.
    auto value = inline_projections(*aggr.GetChildren()[0], below);
    std::vector<unique_ptr<Expression>> fields;
    // One selected column is aggregated as itself; several are packed into a struct.
    bool const single =
      !(value->GetExpressionClass() == ExpressionClass::BOUND_FUNCTION &&
        value->Cast<duckdb::BoundFunctionExpression>().Function().GetName().GetIdentifierName() ==
          "struct_pack");
    if (single) {
      fields.push_back(value->Copy());
    } else {
      for (auto& f : value->Cast<duckdb::BoundFunctionExpression>().GetChildren()) {
        fields.push_back(f->Copy());
      }
    }
    auto& corpus_slot          = cross.children[1 - dgi];
    auto const corpus_bindings = corpus_slot->GetColumnBindings();
    duckdb::column_binding_set_t corpus_set;
    for (auto const& b : corpus_bindings) {
      corpus_set.insert(b);
    }
    // DuckDB may carry a correlated column through the aggregate as a field rather than read it
    // from the group: that field is the probe's own value of the column.
    auto const field_col = [&](const Expression& f) {
      auto const& b = f.Cast<duckdb::BoundColumnRefExpression>().Binding();
      auto const at = vec_at(b);
      return at < delim_bindings.size()
               ? join_col{false, ColumnBinding{}, call->kind, delim_cols[at]}
               : join_col{false, b, call->kind};
    };
    for (auto const& f : fields) {
      if (auto const fc = as_distance_call(*f); fc && same_pair(*fc, delim_vec, corpus_vec)) {
        continue;
      }
      if (f->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
          vec_at(f->Cast<duckdb::BoundColumnRefExpression>().Binding()) < delim_bindings.size()) {
        continue;
      }
      if (f->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
          !corpus_set.count(f->Cast<duckdb::BoundColumnRefExpression>().Binding()) ||
          f->Cast<duckdb::BoundColumnRefExpression>().Binding() == corpus_vec) {
        return decline(18);
      }
    }

    // What each column the subquery emits is, in terms of the unnested struct.
    auto const sub_bindings = sub_slot->GetColumnBindings();
    std::vector<join_col> sub_cols;
    for (auto const& b : sub_bindings) {
      duckdb::BoundColumnRefExpression ref(duckdb::LogicalType::ANY, b);
      auto e = inline_projections(ref, above);
      if (single && e->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
          e->Cast<duckdb::BoundColumnRefExpression>().Binding() == value_binding) {
        auto const& f = *fields[0];
        if (auto const fc = as_distance_call(f)) {
          sub_cols.push_back({true, ColumnBinding{}, fc->kind});
        } else {
          sub_cols.push_back(field_col(f));
        }
        continue;
      }
      if (e->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        // A group column is the probe's own value of that correlated column (the vector
        // included); the whole struct is only fine if nothing reads it.
        auto const& b = e->Cast<duckdb::BoundColumnRefExpression>().Binding();
        if (b.table_index == agg.group_index && b.column_index < group_delim.size()) {
          sub_cols.push_back(
            {false, ColumnBinding{}, call->kind, delim_cols[group_delim[b.column_index]]});
          continue;
        }
      }
      if (e->GetExpressionClass() != ExpressionClass::BOUND_FUNCTION) {
        sub_cols.push_back({false, ColumnBinding{}, call->kind});
        continue;
      }
      auto& fn = e->Cast<duckdb::BoundFunctionExpression>();
      if ((fn.Function().GetName().GetIdentifierName() != "struct_extract" &&
           fn.Function().GetName().GetIdentifierName() != "struct_extract_at") ||
          !fn.BindInfo() || fn.GetChildren().empty() ||
          fn.GetChildren()[0]->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
          fn.GetChildren()[0]->Cast<duckdb::BoundColumnRefExpression>().Binding() !=
            value_binding) {
        return decline(19);
      }
      auto const idx = fn.BindInfo()->Cast<duckdb::StructExtractBindData>().index;
      if (idx >= fields.size()) { return decline(20); }
      auto const& f = *fields[idx];
      if (auto const fc = as_distance_call(f)) {
        sub_cols.push_back({true, ColumnBinding{}, fc->kind});
      } else {
        sub_cols.push_back(field_col(f));
      }
    }

    // Which subquery and probe columns the plan above reads.
    duckdb::column_binding_set_t used;
    for_each_expression_outside(
      *_root, slot.get(), [&](unique_ptr<Expression>& e) { collect_bindings(*e, used); });
    for (std::size_t j = 0; j < sub_bindings.size(); ++j) {
      if (used.count(sub_bindings[j]) && !sub_cols[j].is_score &&
          !sub_cols[j].corpus_col.table_index.IsValid() &&
          !sub_cols[j].probe_col.table_index.IsValid()) {
        return decline(21);  // the probe vector or the raw struct is read above
      }
    }

    // The best-match shape, checked whole before the plan is taken apart: what it cannot answer
    // stays DuckDB's.
    std::optional<lateral_best_match> best_match;
    if (cap_filter) {
      auto const why = match_best_match(dj,
                                        pi,
                                        cross,
                                        dgi,
                                        *cap_filter,
                                        above,
                                        value_binding,
                                        single,
                                        fields,
                                        *call,
                                        delim_cols,
                                        delim_bindings,
                                        delim_vec,
                                        probe_vec,
                                        corpus_vec,
                                        corpus_set,
                                        sub_bindings,
                                        sub_cols,
                                        used,
                                        unnest != nullptr || k != 1,
                                        best_match);
      if (why != 0) { return decline(why); }
    }

    auto probe  = std::move(dj.children[pi]);
    auto corpus = std::move(corpus_slot);
    probe->ResolveOperatorTypes();
    corpus->ResolveOperatorTypes();
    build_topk(slot,
               std::move(probe),
               std::move(corpus),
               probe_vec,
               corpus_vec,
               *call,
               k,
               sub_bindings,
               sub_cols,
               used,
               best_match ? vector_join_mode::threshold : vector_join_mode::per_row_top_k,
               /*probe_scalar=*/false,
               best_match ? &*best_match : nullptr);
    return true;
  }

  /// A LATERAL top-1 whose subquery keeps only pairs `s.key < r.key` (or `<>`) and whose result
  /// is filtered by a cap on its score:
  ///
  ///   SELECT r.id FROM t r, LATERAL (SELECT s.id, array_cosine_similarity(r.vec, s.vec) AS sim
  ///     FROM t s WHERE s.id < r.id ORDER BY array_cosine_distance(r.vec, s.vec) LIMIT 1) m
  ///   WHERE m.sim >= 0.97
  ///
  /// Per probe row that is the nearest pair the predicate keeps, kept if it is within the cap:
  /// the best match within the cap, which the operator's best-match threshold join answers
  /// (keep => 'best', earlier_by / other_by). DuckDB plans the predicate as a join of the corpus
  /// with the correlated columns and pushes the cap into the subquery as a filter above the
  /// aggregate. Accepted only as the operator answers it: k = 1, a non-strict cap on the pair's
  /// score (l2 or cosine), `<` or `<>` on one integer column with no NULLs that both sides carry,
  /// over a pinned table joined with itself and read from its pin on both sides. Zero, with
  /// @p out set, when it is that shape; otherwise the check that failed.
  int match_best_match(duckdb::LogicalComparisonJoin& dj,
                       std::size_t pi,
                       LogicalOperator& cross,
                       std::size_t dgi,
                       duckdb::LogicalFilter& cap_filter,
                       const std::vector<duckdb::LogicalProjection*>& above,
                       const ColumnBinding& value_binding,
                       bool single,
                       const std::vector<unique_ptr<Expression>>& fields,
                       const distance_call& call,
                       const std::vector<ColumnBinding>& delim_cols,
                       const duckdb::vector<ColumnBinding>& delim_bindings,
                       const ColumnBinding& delim_vec,
                       const ColumnBinding& probe_vec,
                       const ColumnBinding& corpus_vec,
                       const duckdb::column_binding_set_t& corpus_set,
                       const duckdb::vector<ColumnBinding>& sub_bindings,
                       const std::vector<join_col>& sub_cols,
                       const duckdb::column_binding_set_t& used,
                       bool not_top1,
                       std::optional<lateral_best_match>& out)
  {
    if (not_top1) { return 31; }
    if (std::string_view{metric_name(call.kind)} == "ip") { return 32; }

    // The cap: one comparison of the pair's score with a constant, its near side kept.
    if (cap_filter.expressions.size() != 1) { return 33; }
    auto const inlined = inline_projections(*cap_filter.expressions[0], above);
    auto const capped  = substitute_value(*inlined, value_binding, single, fields);
    auto const cap     = capped ? as_threshold(*capped) : std::nullopt;
    if (!cap || cap->strict || !same_pair(cap->call, delim_vec, corpus_vec) ||
        !same_metric(cap->call.kind, call.kind)) {
      return 33;
    }
    // In the join's score space: a cosine similarity and its distance are 1 - each other.
    double const eps = score_is_similarity(cap->call.kind) == score_is_similarity(call.kind)
                         ? cap->bound
                         : 1.0 - cap->bound;

    // The pair predicate: corpus column <op> correlated probe column.
    auto const& cond       = cross.Cast<duckdb::LogicalComparisonJoin>().conditions[0];
    bool const corpus_left = dgi == 1;
    auto const& corpus_e   = corpus_left ? cond.GetLHS() : cond.GetRHS();
    auto const& delim_e    = corpus_left ? cond.GetRHS() : cond.GetLHS();
    auto const cmp         = corpus_left ? cond.GetComparisonType()
                                         : duckdb::FlipComparisonExpression(cond.GetComparisonType());
    if (corpus_e.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
        delim_e.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
      return 34;
    }
    auto const corpus_key = corpus_e.Cast<duckdb::BoundColumnRefExpression>().Binding();
    auto const delim_key  = delim_e.Cast<duckdb::BoundColumnRefExpression>().Binding();
    auto const at         = static_cast<std::size_t>(
      std::find(delim_bindings.begin(), delim_bindings.end(), delim_key) - delim_bindings.begin());
    if (!corpus_set.count(corpus_key) || at >= delim_bindings.size()) { return 34; }
    auto const probe_key = delim_cols[at];
    pair_predicate pair;
    if (cmp == ExpressionType::COMPARE_LESSTHAN) {
      pair.cmp = pair_predicate::op::lt;
    } else if (cmp == ExpressionType::COMPARE_NOTEQUAL) {
      pair.cmp = pair_predicate::op::ne;
    } else {
      return 34;
    }

    // A pinned table joined with itself, both sides plain scans of it.
    auto& probe_op  = *dj.children[pi];
    auto& corpus_op = *cross.children[1 - dgi];
    if (probe_op.type != LogicalOperatorType::LOGICAL_GET ||
        corpus_op.type != LogicalOperatorType::LOGICAL_GET) {
      return 35;
    }
    auto& probe_get         = probe_op.Cast<duckdb::LogicalGet>();
    auto& corpus_get        = corpus_op.Cast<duckdb::LogicalGet>();
    auto const probe_table  = probe_get.GetTable();
    auto const corpus_table = corpus_get.GetTable();
    if (!probe_table || !corpus_table || probe_table.get() != corpus_table.get() ||
        probe_get.table_filters.HasFilters() || corpus_get.table_filters.HasFilters() ||
        probe_key.table_index != probe_get.table_index ||
        corpus_key.table_index != corpus_get.table_index) {
      return 35;
    }
    auto const column_of = [](duckdb::LogicalGet& get,
                              const ColumnBinding& b) -> std::optional<duckdb::idx_t> {
      auto const pos  = get.projection_ids.empty() ? b.column_index
                        : b.column_index < get.projection_ids.size()
                          ? get.projection_ids[b.column_index]
                          : get.GetColumnIds().size();
      auto const& ids = get.GetColumnIds();
      if (pos >= ids.size() || !ids[pos].HasPrimaryIndex() || ids[pos].IsRowIdColumn()) {
        return std::nullopt;
      }
      return ids[pos].GetPrimaryIndex();
    };
    auto const pk = column_of(probe_get, probe_key);
    auto const ck = column_of(corpus_get, corpus_key);
    if (!pk || !ck || *pk != *ck) { return 36; }
    pair.column = corpus_get.names[*ck].GetIdentifierName();
    // An integer the operator's keys hold as INT64, with no NULLs (a NULL key compares false,
    // which the best-match fold has no encoding for).
    switch (corpus_table->GetColumn(duckdb::LogicalIndex(*ck)).GetType().id()) {
      case duckdb::LogicalTypeId::TINYINT:
      case duckdb::LogicalTypeId::SMALLINT:
      case duckdb::LogicalTypeId::INTEGER:
      case duckdb::LogicalTypeId::BIGINT:
      case duckdb::LogicalTypeId::UTINYINT:
      case duckdb::LogicalTypeId::USMALLINT:
      case duckdb::LogicalTypeId::UINTEGER: break;
      default: return 36;
    }
    if (vector_may_hold_nulls(_context, probe_op, probe_key) ||
        vector_may_hold_nulls(_context, corpus_op, corpus_key)) {
      return 36;
    }

    // Both sides read from the pin, as the operator's keys are: the probe as pinned_probe_side
    // takes it (no raw read of its vector above), and the key and every corpus column read above
    // pinned.
    bool vector_out = reads_vectors_raw_anywhere(&dj, probe_vec, corpus_vec);
    auto emit       = used;
    for (std::size_t j = 0; j < sub_bindings.size(); ++j) {
      if (!used.count(sub_bindings[j])) { continue; }
      vector_out = vector_out || sub_cols[j].probe_col == probe_vec;
      if (sub_cols[j].probe_col.table_index.IsValid()) { emit.insert(sub_cols[j].probe_col); }
    }
    if (vector_out) { return 37; }
    vector_join_side side;
    duckdb::vector<duckdb::LogicalType> types;
    duckdb::vector<std::string> names;
    std::vector<std::pair<ColumnBinding, std::size_t>> remap;
    std::uint64_t rows = 0;
    if (!pinned_probe_side(dj.children[pi], probe_vec, emit, side, types, names, remap, rows)) {
      return 37;
    }
    auto sirius_ctx = _context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
    auto const pin = sirius_ctx ? sirius_ctx->get_scan_manager().find_pinned_entry_for_duckdb_table(
                                    corpus_table->ParentCatalog().GetName().GetIdentifierName(),
                                    corpus_table->ParentSchema().name.GetIdentifierName(),
                                    corpus_table->name.GetIdentifierName(),
                                    sirius::vss::table_identity_of(*corpus_get.GetTable()))
                                : nullptr;
    if (!pin) { return 37; }
    auto const pinned_names = pin->cache_info.column_names();
    auto const is_pinned    = [&](std::string_view n) {
      return std::find(pinned_names.begin(), pinned_names.end(), n) != pinned_names.end();
    };
    auto const cv = column_of(corpus_get, corpus_vec);
    if (!cv || !is_pinned(corpus_get.names[*cv].GetIdentifierName()) || !is_pinned(pair.column)) {
      return 37;
    }
    for (std::size_t j = 0; j < sub_bindings.size(); ++j) {
      if (!used.count(sub_bindings[j]) || sub_cols[j].is_score ||
          sub_cols[j].probe_col.table_index.IsValid()) {
        continue;
      }
      auto const c = column_of(corpus_get, sub_cols[j].corpus_col);
      if (!c || !is_pinned(corpus_get.names[*c].GetIdentifierName())) { return 37; }
    }
    out = lateral_best_match{eps, std::move(pair)};
    return 0;
  }

  /// A scalar subquery giving the vector plans as PROJECTION(CASE WHEN count > 1 THEN error()
  /// ELSE first(v) END) <- AGGREGATE(first(v), count_star()). The GPU plan cannot run first() over
  /// an array, and the join needs no aggregate: probe with the subquery's input instead and let the
  /// operator enforce the one-row contract. Leaves @p probe untouched when the shape differs.
  static bool unwrap_scalar_subquery(unique_ptr<LogicalOperator>& probe, ColumnBinding& probe_vec)
  {
    if (probe->type != LogicalOperatorType::LOGICAL_PROJECTION) { return false; }
    auto& proj = probe->Cast<duckdb::LogicalProjection>();
    if (probe_vec.table_index != proj.table_index ||
        probe_vec.column_index >= proj.expressions.size()) {
      return false;
    }
    auto const& e = *proj.expressions[probe_vec.column_index];
    if (e.GetExpressionClass() != ExpressionClass::BOUND_CASE) { return false; }
    auto const& cs = e.Cast<duckdb::BoundCaseExpression>();
    if (!cs.ElseExpression() ||
        cs.Else().GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
        proj.children[0]->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
      return false;
    }
    auto& agg = proj.children[0]->Cast<duckdb::LogicalAggregate>();
    if (!agg.groups.empty()) { return false; }
    auto const first_ref = cs.Else().Cast<duckdb::BoundColumnRefExpression>().Binding();
    if (first_ref.table_index != agg.aggregate_index ||
        first_ref.column_index >= agg.expressions.size()) {
      return false;
    }
    auto const& first =
      agg.expressions[first_ref.column_index]->Cast<duckdb::BoundAggregateExpression>();
    if (first.Function().GetName().GetIdentifierName() != "first" ||
        first.GetChildren().size() != 1 ||
        first.GetChildren()[0]->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
      return false;
    }
    probe_vec  = first.GetChildren()[0]->Cast<duckdb::BoundColumnRefExpression>().Binding();
    auto input = std::move(agg.children[0]);
    probe      = std::move(input);
    return true;
  }

  /// `ORDER BY distance(a.v, b.v) LIMIT k` over a cross product of the two sides (a scalar
  /// subquery vector is one): TOP_N <- PROJECTION* <- CROSS_PRODUCT. The cross product becomes a
  /// global top-k join producing the k nearest pairs; the TOP_N stays to order them. Further sort
  /// keys choose among the pairs at the k-th distance, of which the join keeps any.
  bool try_global_topk(unique_ptr<LogicalOperator>& slot)
  {
    auto& topn = slot->Cast<duckdb::LogicalTopN>();
    if (topn.orders.size() != 1 || topn.limit == 0) { return false; }
    std::vector<duckdb::LogicalProjection*> projs;
    unique_ptr<LogicalOperator>* cur = &topn.children[0];
    while ((*cur)->type == LogicalOperatorType::LOGICAL_PROJECTION) {
      projs.push_back(&(*cur)->Cast<duckdb::LogicalProjection>());
      cur = &(*cur)->children[0];
    }
    if ((*cur)->type != LogicalOperatorType::LOGICAL_CROSS_PRODUCT) { return false; }
    auto& cross_slot = *cur;
    auto const key   = inline_projections(*topn.orders[0].expression, projs);
    auto const call  = as_distance_call(*key);
    if (!call) { return false; }
    bool const asc = topn.orders[0].type == duckdb::OrderType::ASCENDING;
    if (is_similarity(call->kind) == asc) { return false; }
    std::size_t ai = 2;
    for (std::size_t c = 0; c < 2; ++c) {
      if (has_binding(*cross_slot->children[c], call->a) &&
          has_binding(*cross_slot->children[1 - c], call->b)) {
        ai = c;
      }
    }
    if (ai == 2) { return false; }
    auto const est_a      = cross_slot->children[ai]->EstimateCardinality(_context);
    auto const est_b      = cross_slot->children[1 - ai]->EstimateCardinality(_context);
    std::size_t const pi  = est_a <= est_b ? ai : 1 - ai;
    auto const probe_vec  = pi == ai ? call->a : call->b;
    auto const corpus_vec = pi == ai ? call->b : call->a;
    if (vector_may_hold_nulls(_context, *cross_slot->children[pi], probe_vec) ||
        vector_may_hold_nulls(_context, *cross_slot->children[1 - pi], corpus_vec)) {
      return false;
    }
    auto const k = static_cast<std::int64_t>(topn.limit + topn.offset);

    // Nothing above may read the vectors raw; distance calls on the pair become the score.
    bool ok = true;
    for_each_expression_outside(*_root, cross_slot.get(), [&](unique_ptr<Expression>& e) {
      if (reads_vectors_raw(*e, call->a, call->b)) { ok = false; }
    });
    if (!ok) { return false; }
    duckdb::column_binding_set_t used;
    for_each_expression_outside(
      *_root, cross_slot.get(), [&](unique_ptr<Expression>& e) { collect_bindings(*e, used); });

    // The cross product is what the join replaces, not the top-N above it.
    _slot_bindings    = cross_slot->GetColumnBindings();
    _slot_types       = cross_slot->types;
    auto probe        = std::move(cross_slot->children[pi]);
    auto corpus       = std::move(cross_slot->children[1 - pi]);
    auto probe_vec_in = probe_vec;
    bool const scalar = unwrap_scalar_subquery(probe, probe_vec_in);
    probe->ResolveOperatorTypes();
    corpus->ResolveOperatorTypes();
    auto const probe_bindings  = probe->GetColumnBindings();
    auto const corpus_bindings = corpus->GetColumnBindings();
    std::vector<ColumnBinding> corpus_cols;
    for (auto const& b : corpus_bindings) {
      if (used.count(b) && b != corpus_vec) { corpus_cols.push_back(b); }
    }
    // Reuse the top-k builder: every used corpus column is "emitted by the subquery" as itself.
    duckdb::vector<ColumnBinding> passthrough;
    std::vector<join_col> cols;
    for (auto const& b : corpus_cols) {
      passthrough.push_back(b);
      cols.push_back({false, b, call->kind});
    }
    build_topk(cross_slot,
               std::move(probe),
               std::move(corpus),
               probe_vec_in,
               corpus_vec,
               *call,
               k,
               passthrough,
               cols,
               used,
               vector_join_mode::global_top_k,
               scalar);
    return true;
  }

  /// For a rewrite that finds out it cannot be built after it took its copy of the plan apart.
  [[noreturn]] static void unbuildable(char const* why)
  {
    throw duckdb::InternalException("sirius vector-join rewrite: %s", why);
  }

  void build_topk(unique_ptr<LogicalOperator>& slot,
                  unique_ptr<LogicalOperator> probe,
                  unique_ptr<LogicalOperator> corpus,
                  const ColumnBinding& probe_vec,
                  const ColumnBinding& corpus_vec,
                  const distance_call& call,
                  std::int64_t k,
                  const duckdb::vector<ColumnBinding>& sub_bindings,
                  const std::vector<join_col>& sub_cols,
                  const duckdb::column_binding_set_t& used,
                  vector_join_mode mode                = vector_join_mode::per_row_top_k,
                  bool probe_scalar                    = false,
                  const lateral_best_match* best_match = nullptr)
  {
    SiriusVectorJoinBindData bind;
    auto& req = bind.req;
    // Every metric but l2 and the cosine distance emits a similarity (for ip, the inner product).
    bool const cos   = score_is_similarity(call.kind);
    req.mode         = mode;
    req.probe_scalar = probe_scalar;
    if (mode == vector_join_mode::threshold) {
      // Unbounded: every pair passes (a cosine similarity is never below -1, an inner product
      // never below FLOAT's lowest).
      req.eps = !cos ? static_cast<double>(std::numeric_limits<float>::max())
                : std::string_view{metric_name(call.kind)} == "ip"
                  ? -std::numeric_limits<double>::infinity()
                  : -2.0;
    }
    req.metric      = metric_name(call.kind);
    req.search_mode = vector_join_search_mode::exact_gemm;
    req.k           = k;
    req.dim         = static_cast<std::int64_t>(call.dim);
    req.output_type = cos ? vector_join_output_type::similarity : vector_join_output_type::distance;
    if (best_match) {
      // The best pair within the cap, of those the pair predicate keeps (match_best_match).
      req.eps         = best_match->eps;
      req.best_only   = true;
      req.earlier_by  = best_match->pair.column;
      req.key_differs = best_match->pair.cmp == pair_predicate::op::ne;
    }

    auto const probe_bindings  = probe->GetColumnBindings();
    auto const corpus_bindings = corpus->GetColumnBindings();
    duckdb::vector<duckdb::LogicalType> returned_types;
    duckdb::vector<std::string> returned_names;
    std::vector<std::pair<ColumnBinding, std::size_t>> probe_pos;  // probe binding -> output pos

    // Probe columns read above, directly or as the subquery's copy of a correlated column.
    auto emit = used;
    for (std::size_t j = 0; j < sub_bindings.size(); ++j) {
      if (used.count(sub_bindings[j]) && sub_cols[j].probe_col.table_index.IsValid()) {
        emit.insert(sub_cols[j].probe_col);
      }
    }
    // The probe vector is emitted only when something above reads it other than through a
    // distance call on the pair, which reads the score instead.
    bool vector_out = reads_vectors_raw_anywhere(slot.get(), probe_vec, corpus_vec);
    for (std::size_t j = 0; j < sub_bindings.size(); ++j) {
      vector_out =
        vector_out || (used.count(sub_bindings[j]) && sub_cols[j].probe_col == probe_vec);
    }
    // A probe that is a pinned table read whole -- a self-join over it, say -- is read from its
    // pin, as the corpus is, rather than scanned onto the device ahead of the join and spilled
    // back while the join catches up.
    std::uint64_t pinned_probe_rows = 0;
    bool const probe_pinned         = !probe_scalar && !vector_out &&
                              pinned_probe_side(probe,
                                                probe_vec,
                                                emit,
                                                req.left,
                                                returned_types,
                                                returned_names,
                                                probe_pos,
                                                pinned_probe_rows);
    req.probe_from_scan = !probe_pinned;
    if (!probe_pinned) {
      req.left.from_relation = true;
      for (std::size_t i = 0; i < probe_bindings.size(); ++i) {
        auto const name = "p" + std::to_string(i);
        req.left.relation_columns.push_back(name);
        if (probe_bindings[i] == probe_vec) { req.left.column = name; }
        if (!emit.count(probe_bindings[i]) || (probe_bindings[i] == probe_vec && !vector_out)) {
          continue;
        }
        req.left.output_columns.push_back(name);
        probe_pos.emplace_back(probe_bindings[i], returned_types.size());
        returned_types.push_back(probe->types[i]);
        returned_names.push_back("left_" + name);
      }
      if (req.left.column.empty()) { unbuildable("the probe vector is not an output of its side"); }
    }

    // Corpus columns the subquery emits and something above reads.
    std::vector<ColumnBinding> corpus_cols;
    for (std::size_t j = 0; j < sub_bindings.size(); ++j) {
      if (!used.count(sub_bindings[j]) || sub_cols[j].is_score ||
          sub_cols[j].probe_col.table_index.IsValid()) {
        continue;
      }
      if (std::find(corpus_cols.begin(), corpus_cols.end(), sub_cols[j].corpus_col) ==
          corpus_cols.end()) {
        corpus_cols.push_back(sub_cols[j].corpus_col);
      }
    }

    // A bare pinned table is searched from its pin; anything else (a filtered or joined corpus)
    // streams in as a relation, so its filter applies before the top-k, as LATERAL's does.
    auto sirius_ctx = _context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
    bool pinned     = false;
    std::uint64_t right_rows = 0;
    std::vector<std::size_t> corpus_out_pos;
    auto const right_base = returned_types.size();
    if (sirius_ctx && corpus->type == LogicalOperatorType::LOGICAL_GET) {
      auto& scan = corpus->Cast<duckdb::LogicalGet>();
      auto table = scan.GetTable();
      if (table && !scan.table_filters.HasFilters()) {
        auto const& column_ids = scan.GetColumnIds();
        auto name_of           = [&](const ColumnBinding& b) -> std::optional<std::string> {
          auto const pos =
            scan.projection_ids.empty() ? b.column_index : scan.projection_ids[b.column_index];
          if (pos >= column_ids.size() || !column_ids[pos].HasPrimaryIndex() ||
              column_ids[pos].IsRowIdColumn()) {
            return std::nullopt;
          }
          return scan.names[column_ids[pos].GetPrimaryIndex()].GetIdentifierName();
        };
        std::vector<std::string> out_names;
        bool names_ok = name_of(corpus_vec).has_value();
        for (auto const& b : corpus_cols) {
          auto const n = name_of(b);
          names_ok     = names_ok && n.has_value();
          if (n) { out_names.push_back(*n); }
        }
        if (names_ok) {
          duckdb::vector<duckdb::LogicalType> rt;
          duckdb::vector<std::string> rn;
          vector_join_side side;
          try {
            auto const qualified =
              duckdb::KeywordHelper::WriteQuoted(
                table->ParentCatalog().GetName().GetIdentifierName(), '"') +
              "." +
              duckdb::KeywordHelper::WriteQuoted(table->ParentSchema().name.GetIdentifierName(),
                                                 '"') +
              "." + duckdb::KeywordHelper::WriteQuoted(table->name.GetIdentifierName(), '"');
            resolve_vector_join_side(_context,
                                     *sirius_ctx,
                                     "right",
                                     qualified,
                                     *name_of(corpus_vec),
                                     table->ParentSchema().name.GetIdentifierName(),
                                     out_names,
                                     /*require_pin=*/true,
                                     side,
                                     rt,
                                     rn,
                                     right_rows);
            if (out_names.empty()) {
              side.output_columns.clear();
              rt.clear();
              rn.clear();
            }
            req.right = side;
            for (std::size_t j = 0; j < rt.size(); ++j) {
              returned_types.push_back(rt[j]);
              returned_names.push_back(rn[j]);
            }
            pinned = true;
            corpus_lists_chooser{_context, !_only_explained}.use_lists(
              req,
              *table,
              *name_of(corpus_vec),
              right_rows,
              static_cast<double>(probe->EstimateCardinality(_context)));
          } catch (std::exception const& e) {
            if (!rethrow_or_warn(e, "top-k over a scan of the corpus")) {
              SIRIUS_LOG_DEBUG("[vector_join_rewrite] top-k pinned corpus declined: {}", e.what());
            }
          }
        }
      }
    }
    if (!pinned) {
      req.build_from_scan     = true;
      req.right.from_relation = true;
      for (std::size_t i = 0; i < corpus_bindings.size(); ++i) {
        auto const name = "c" + std::to_string(i);
        req.right.relation_columns.push_back(name);
        if (corpus_bindings[i] == corpus_vec) { req.right.column = name; }
      }
      if (req.right.column.empty()) {
        unbuildable("the corpus vector is not an output of its side");
      }
      for (auto const& b : corpus_cols) {
        auto const i = static_cast<std::size_t>(
          std::find(corpus_bindings.begin(), corpus_bindings.end(), b) - corpus_bindings.begin());
        if (i >= corpus_bindings.size()) {
          unbuildable("a corpus column is not an output of its side");
        }
        req.right.output_columns.push_back("c" + std::to_string(i));
        returned_types.push_back(corpus->types[i]);
        returned_names.push_back("right_c" + std::to_string(i));
      }
      right_rows = corpus->EstimateCardinality(_context);
    }
    // match_best_match checked both sides read from the pin, which the keys need.
    if (best_match && (!probe_pinned || !pinned)) {
      unbuildable("a best-match side that was checked pinned is not read from its pin");
    }
    auto const score_pos = returned_types.size();
    returned_types.push_back(duckdb::LogicalType::FLOAT);
    returned_names.push_back(cos ? "similarity" : "distance");

    bind.left_rows  = probe_pinned ? pinned_probe_rows : probe->EstimateCardinality(_context);
    bind.right_rows = right_rows;
    bind.probe_is_relation = !probe_pinned;
    auto const probe_rows  = bind.left_rows;
    // A corpus the join scans gets the codes or lists a pinned one would, built by the join.
    if (!pinned && !best_match) {
      use_lists_over_scan(req, *corpus, right_rows, static_cast<double>(probe_rows));
    }

    auto& entry = duckdb::Catalog::GetEntry<duckdb::TableFunctionCatalogEntry>(
      _context, SYSTEM_CATALOG, DEFAULT_SCHEMA, "sirius_knn_join_rel");
    auto function          = duckdb::BoundTableFunction(entry.functions.GetFunctionByOffset(0));
    auto const table_index = _binder.GenerateTableIndex();
    auto get               = duckdb::make_uniq<duckdb::LogicalGet>(
      table_index,
      function,
      duckdb::make_uniq<SiriusVectorJoinBindData>(std::move(bind)),
      returned_types,
      duckdb::StringsToIdentifiers(returned_names));
    for (std::size_t i = 0; i < returned_types.size(); ++i) {
      get->AddColumnId(i);
    }
    if (!probe_pinned) {
      get->input_table_types = probe->types;
      for (auto const& name :
           get->bind_data->Cast<SiriusVectorJoinBindData>().req.left.relation_columns) {
        get->input_table_names.emplace_back(name);
      }
      get->children.push_back(std::move(probe));
    }
    if (!pinned) { get->children.push_back(std::move(corpus)); }
    get->SetEstimatedCardinality(std::max<duckdb::idx_t>(probe_rows, 1) *
                                 static_cast<duckdb::idx_t>(k));
    get->ResolveOperatorTypes();
    auto* get_ptr = get.get();

    // The replaced operator's columns keep their positions: probe columns pass through, subquery
    // columns become corpus columns or the score, and one of the pair's vectors -- which only
    // distance calls above read -- carries the score those calls read from now on.
    ColumnBinding const score{table_index, duckdb::ProjectionIndex(score_pos)};
    duckdb::vector<unique_ptr<Expression>> exprs;
    std::optional<std::size_t> score_at;
    for (auto const& b : _slot_bindings) {
      unique_ptr<Expression> e;
      auto const in_probe = std::find_if(
        probe_pos.begin(), probe_pos.end(), [&](auto const& bp) { return bp.first == b; });
      auto const j = static_cast<std::size_t>(
        std::find(sub_bindings.begin(), sub_bindings.end(), b) - sub_bindings.begin());
      if (b == call.a || b == call.b) {
        e = duckdb::make_uniq<duckdb::BoundColumnRefExpression>(duckdb::LogicalType::FLOAT, score);
        if (!score_at) { score_at = exprs.size(); }
      } else if (in_probe != probe_pos.end()) {
        e = duckdb::make_uniq<duckdb::BoundColumnRefExpression>(
          returned_types[in_probe->second],
          ColumnBinding{table_index, duckdb::ProjectionIndex(in_probe->second)});
      } else if (j < sub_bindings.size() && used.count(b)) {
        auto const as_probe = std::find_if(probe_pos.begin(), probe_pos.end(), [&](auto const& bp) {
          return bp.first == sub_cols[j].probe_col;
        });
        if (sub_cols[j].probe_col.table_index.IsValid()) {
          if (as_probe == probe_pos.end()) {
            unbuildable("a correlated probe column is not an output of the join");
          }
          e = duckdb::make_uniq<duckdb::BoundColumnRefExpression>(
            returned_types[as_probe->second],
            ColumnBinding{table_index, duckdb::ProjectionIndex(as_probe->second)});
        } else if (sub_cols[j].is_score) {
          e = score_expression(_context, sub_cols[j].kind, call.kind, score);
          if (!e) { unbuildable("a distance has no form over the score"); }
        } else {
          auto const c = static_cast<std::size_t>(
            std::find(corpus_cols.begin(), corpus_cols.end(), sub_cols[j].corpus_col) -
            corpus_cols.begin());
          auto const pos = right_base + c;
          e              = duckdb::make_uniq<duckdb::BoundColumnRefExpression>(
            returned_types[pos], ColumnBinding{table_index, duckdb::ProjectionIndex(pos)});
        }
      } else if (used.count(b)) {
        unbuildable("a column read above is not an output of the join");
      }
      exprs.push_back(std::move(e));
    }
    auto const p = install(slot, std::move(get), std::move(exprs));
    if (score_at) {
      bool ok = true;
      for_each_expression_outside(*_root, p.op, [&](unique_ptr<Expression>& e) {
        ok =
          ok && replace_distance_calls(_context,
                                       e,
                                       call.a,
                                       call.b,
                                       call.kind,
                                       ColumnBinding{p.index, duckdb::ProjectionIndex(*score_at)});
      });
      if (!ok) { unbuildable("distance call left unmapped"); }
    }
    remap_above(p);
    SIRIUS_LOG_INFO("[vector_join_rewrite] {} {} rewritten to sirius_knn_join_rel ({}, {})",
                    metric_name(call.kind),
                    best_match ? std::string(best_match->pair.cmp == pair_predicate::op::lt
                                               ? "LATERAL best match (corpus key < probe key)"
                                               : "LATERAL best match (corpus key <> probe key)")
                    : mode == vector_join_mode::per_row_top_k ? "LATERAL top-" + std::to_string(k)
                    : mode == vector_join_mode::global_top_k  ? "global top-" + std::to_string(k)
                                                              : std::string("all-pairs distance"),
                    probe_pinned ? "pinned probe" : "probe relation",
                    pinned ? "pinned corpus" : "corpus relation");
  }

  /// Picks the threshold conjunct, if any, whose pair splits across @p probe_side / corpus.
  static std::optional<std::size_t> pick_threshold(
    const std::vector<unique_ptr<Expression>>& conjuncts,
    const std::function<bool(const distance_call&)>& splits)
  {
    for (std::size_t i = 0; i < conjuncts.size(); ++i) {
      auto const pred = as_threshold(*conjuncts[i]);
      if (pred && splits(pred->call)) { return i; }
    }
    return std::nullopt;
  }

  bool try_any_join(unique_ptr<LogicalOperator>& slot)
  {
    auto& join = slot->Cast<duckdb::LogicalAnyJoin>();
    if (join.join_type != duckdb::JoinType::INNER || has_projection_map(join) || !join.condition) {
      return false;
    }
    std::vector<unique_ptr<Expression>> conjuncts;
    split_conjunction(join.condition->Copy(), conjuncts);
    auto& c0       = *join.children[0];
    auto& c1       = *join.children[1];
    auto const idx = pick_threshold(conjuncts, [&](const distance_call& call) {
      return (has_binding(c0, call.a) && has_binding(c1, call.b)) ||
             (has_binding(c0, call.b) && has_binding(c1, call.a));
    });
    if (!idx) { return false; }
    auto const pred = *as_threshold(*conjuncts[*idx]);
    // The smaller side probes: the search is one GEMM per probe batch against the corpus.
    auto const est0      = c0.EstimateCardinality(_context);
    auto const est1      = c1.EstimateCardinality(_context);
    std::size_t const pi = est0 <= est1 ? 0 : 1;
    auto const probe_vec = has_binding(*join.children[pi], pred.call.a) ? pred.call.a : pred.call.b;
    auto const corpus_vec = probe_vec == pred.call.a ? pred.call.b : pred.call.a;
    if (vector_may_hold_nulls(_context, *join.children[pi], probe_vec) ||
        vector_may_hold_nulls(_context, *join.children[1 - pi], corpus_vec)) {
      return false;
    }
    if (!validate_above(slot.get(), conjuncts, *idx, pred)) { return false; }

    auto probe  = std::move(join.children[pi]);
    auto corpus = std::move(join.children[1 - pi]);
    build(slot,
          std::move(probe),
          std::move(corpus),
          probe_vec,
          corpus_vec,
          pred,
          std::move(conjuncts),
          *idx);
    return true;
  }

  bool try_filter(unique_ptr<LogicalOperator>& slot)
  {
    // A projection map only selects which columns the filter passes up; the replacement emits
    // exactly those, by binding.
    auto& filter = slot->Cast<duckdb::LogicalFilter>();
    if (filter.children.size() != 1) { return false; }
    std::vector<unique_ptr<Expression>> conjuncts;
    for (auto& e : filter.expressions) {
      split_conjunction(e->Copy(), conjuncts);
    }
    auto& tree = filter.children[0];
    std::optional<lifted_relation> lifted;
    ColumnBinding probe_vec, corpus_vec;
    auto const idx = pick_threshold(conjuncts, [&](const distance_call& call) {
      for (auto const& [p, c] : {std::pair{call.a, call.b}, std::pair{call.b, call.a}}) {
        if (auto found = find_crossed_relation(_context, tree, p, c)) {
          lifted     = found;
          probe_vec  = p;
          corpus_vec = c;
          return true;
        }
      }
      return false;
    });
    if (!idx || !lifted) { return false; }
    if (vector_may_hold_nulls(_context, *tree, probe_vec) ||
        vector_may_hold_nulls(_context, *tree, corpus_vec)) {
      return false;
    }
    auto const pred = *as_threshold(*conjuncts[*idx]);

    // The lifted relation must feed nothing inside the tree but the cross product, or removing it
    // from the tree would strand a reference. An inequality join's own conditions do read it;
    // they move above the join with the other conjuncts.
    auto& cross       = **lifted->cross_slot;
    auto& probe_rel   = *cross.children[lifted->probe_child];
    auto const pbinds = probe_rel.GetColumnBindings();
    duckdb::column_binding_set_t probe_bindings;
    for (auto const& b : pbinds) {
      probe_bindings.insert(b);
    }
    bool stranded                               = false;
    std::function<void(LogicalOperator&)> visit = [&](LogicalOperator& op) {
      if (&op == &probe_rel) { return; }
      if (&op != &cross) {
        duckdb::LogicalOperatorVisitor::EnumerateExpressions(op, [&](unique_ptr<Expression>* e) {
          duckdb::column_binding_set_t used;
          collect_bindings(**e, used);
          for (auto const& b : used) {
            if (probe_bindings.count(b)) { stranded = true; }
          }
        });
      }
      for (auto& child : op.children) {
        if (child) { visit(*child); }
      }
    };
    visit(*tree);
    if (stranded) { return false; }
    if (cross.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
      for (auto const& c : cross.Cast<duckdb::LogicalComparisonJoin>().conditions) {
        conjuncts.push_back(duckdb::BoundComparisonExpression::Create(
          c.GetComparisonType(), c.GetLHS().Copy(), c.GetRHS().Copy()));
      }
    }
    if (!validate_above(slot.get(), conjuncts, *idx, pred)) { return false; }

    auto probe          = std::move(cross.children[lifted->probe_child]);
    auto rest           = std::move(cross.children[1 - lifted->probe_child]);
    *lifted->cross_slot = std::move(rest);
    auto corpus         = std::move(filter.children[0]);
    build(slot,
          std::move(probe),
          std::move(corpus),
          probe_vec,
          corpus_vec,
          pred,
          std::move(conjuncts),
          *idx);
    return true;
  }

  /// Nothing above the join, and no residual conjunct, may read the vectors other than through a
  /// distance call on the pair (the join does not emit them), and every such call must be
  /// expressible through the score.
  bool validate_above(const LogicalOperator* node,
                      const std::vector<unique_ptr<Expression>>& conjuncts,
                      std::size_t picked,
                      const threshold_predicate& pred)
  {
    auto const& a = pred.call.a;
    auto const& b = pred.call.b;
    bool ok       = true;
    auto check    = [&](const Expression& e) {
      if (reads_vectors_raw(e, a, b)) { ok = false; }
      std::function<void(const Expression&)> metric_ok = [&](const Expression& x) {
        if (auto const call = as_distance_call(x); call && same_pair(*call, a, b)) {
          if (!same_metric(call->kind, pred.call.kind)) { ok = false; }
          return;
        }
        duckdb::ExpressionIterator::EnumerateChildren(x, metric_ok);
      };
      metric_ok(e);
    };
    for_each_expression_outside(*_root, node, [&](unique_ptr<Expression>& e) { check(*e); });
    for (std::size_t i = 0; i < conjuncts.size(); ++i) {
      if (i != picked) { check(*conjuncts[i]); }
    }
    return ok;
  }

  /// The threshold forms' last step. Inside @p replacement (the residual filter, and the corpus
  /// subtree when the join sits in place of its scan) the old columns and distance calls are read
  /// from the join directly. Above it, each column the replaced operator emitted keeps its
  /// position: an output of the join, a column still produced by the corpus subtree, or -- for one
  /// of the pair's vectors, which only distance calls read -- the score, which those calls then
  /// read.
  void finish_threshold(unique_ptr<LogicalOperator>& slot,
                        unique_ptr<LogicalOperator> replacement,
                        LogicalOperator* get,
                        const std::vector<std::pair<ColumnBinding, std::size_t>>& remap,
                        const ColumnBinding& score,
                        const distance_call& call,
                        const duckdb::column_binding_set_t& used)
  {
    auto const& get_types = get->Cast<duckdb::LogicalGet>().returned_types;
    bool ok               = true;
    for_each_expression_outside(*replacement, get, [&](unique_ptr<Expression>& e) {
      ok = ok && replace_distance_calls(_context, e, call.a, call.b, call.kind, score);
    });
    duckdb::ColumnBindingReplacer inner;
    inner.stop_operator = get;
    for (auto const& [old_binding, pos] : remap) {
      inner.replacement_bindings.emplace_back(
        old_binding, ColumnBinding{score.table_index, duckdb::ProjectionIndex(pos)});
    }
    inner.VisitOperator(*replacement);

    duckdb::vector<unique_ptr<Expression>> exprs;
    std::optional<std::size_t> score_at;
    for (std::size_t i = 0; i < _slot_bindings.size(); ++i) {
      auto const& b = _slot_bindings[i];
      auto const it =
        std::find_if(remap.begin(), remap.end(), [&](auto const& r) { return r.first == b; });
      unique_ptr<Expression> e;
      if (b == call.a || b == call.b) {
        e = duckdb::make_uniq<duckdb::BoundColumnRefExpression>(duckdb::LogicalType::FLOAT, score);
        if (!score_at) { score_at = i; }
      } else if (it != remap.end()) {
        e = duckdb::make_uniq<duckdb::BoundColumnRefExpression>(
          get_types[it->second],
          ColumnBinding{score.table_index, duckdb::ProjectionIndex(it->second)});
      } else if (used.count(b)) {
        e = duckdb::make_uniq<duckdb::BoundColumnRefExpression>(_slot_types[i], b);
      }
      exprs.push_back(std::move(e));
    }
    auto const p = install(slot, std::move(replacement), std::move(exprs));
    if (score_at) {
      for_each_expression_outside(*_root, p.op, [&](unique_ptr<Expression>& e) {
        ok =
          ok && replace_distance_calls(_context,
                                       e,
                                       call.a,
                                       call.b,
                                       call.kind,
                                       ColumnBinding{p.index, duckdb::ProjectionIndex(*score_at)});
      });
    }
    if (!ok) {
      // validate_above ruled this out; a failure here means a shape it did not anticipate.
      unbuildable("distance call left unmapped");
    }
    remap_above(p);
  }

  void build(unique_ptr<LogicalOperator>& slot,
             unique_ptr<LogicalOperator> probe,
             unique_ptr<LogicalOperator> corpus,
             const ColumnBinding& probe_vec,
             const ColumnBinding& corpus_vec,
             const threshold_predicate& pred,
             std::vector<unique_ptr<Expression>> conjuncts,
             std::size_t picked)
  {
    auto* node = slot.get();
    probe->ResolveOperatorTypes();
    corpus->ResolveOperatorTypes();
    if (build_on_pinned_table(
          slot, probe, corpus, probe_vec, corpus_vec, pred, conjuncts, picked)) {
      return;
    }
    auto const probe_bindings  = probe->GetColumnBindings();
    auto const corpus_bindings = corpus->GetColumnBindings();

    // Columns the rest of the plan reads, which are the only ones the join has to emit.
    duckdb::column_binding_set_t used;
    for_each_expression_outside(
      *_root, node, [&](unique_ptr<Expression>& e) { collect_bindings(*e, used); });
    for (std::size_t i = 0; i < conjuncts.size(); ++i) {
      if (i != picked) { collect_bindings(*conjuncts[i], used); }
    }

    SiriusVectorJoinBindData bind;
    auto& req       = bind.req;
    bool const cos  = score_is_similarity(pred.call.kind);
    req.mode        = vector_join_mode::threshold;
    req.metric      = metric_name(pred.call.kind);
    req.search_mode = vector_join_search_mode::exact_gemm;
    req.k           = 10;
    req.dim         = static_cast<std::int64_t>(pred.call.dim);
    req.output_type = cos ? vector_join_output_type::similarity : vector_join_output_type::distance;
    // A cosine-distance bound d is the similarity bound 1 - d; a negative-inner-product bound t
    // is the inner-product bound -t.
    req.eps             = req_eps_in_score_space(pred);
    req.probe_from_scan = true;
    req.build_from_scan = true;

    duckdb::vector<duckdb::LogicalType> returned_types;
    duckdb::vector<std::string> returned_names;
    std::vector<std::pair<ColumnBinding, std::size_t>> remap;  // old binding -> output position

    auto describe_side = [&](const char* prefix,
                             LogicalOperator& rel,
                             const duckdb::vector<ColumnBinding>& bindings,
                             const ColumnBinding& vec,
                             vector_join_side& side,
                             const char* out_prefix) {
      side.from_relation = true;
      for (std::size_t i = 0; i < bindings.size(); ++i) {
        auto const name = std::string(prefix) + std::to_string(i);
        side.relation_columns.push_back(name);
        if (bindings[i] == vec) {
          side.column = name;
          continue;
        }
        if (!used.count(bindings[i])) { continue; }
        side.output_columns.push_back(name);
        remap.emplace_back(bindings[i], returned_types.size());
        returned_types.push_back(rel.types[i]);
        returned_names.push_back(std::string(out_prefix) + name);
      }
    };
    describe_side("p", *probe, probe_bindings, probe_vec, req.left, "left_");
    describe_side("c", *corpus, corpus_bindings, corpus_vec, req.right, "right_");
    if (req.left.column.empty() || req.right.column.empty()) {
      unbuildable("a joined vector is not an output of its side");
    }
    auto const score_pos = returned_types.size();
    returned_types.push_back(duckdb::LogicalType::FLOAT);
    returned_names.push_back(cos ? "similarity" : "distance");

    auto const probe_rows  = probe->EstimateCardinality(_context);
    auto const corpus_rows = corpus->EstimateCardinality(_context);
    bind.left_rows         = probe_rows;
    bind.right_rows        = corpus_rows;
    bind.probe_is_relation = true;
    use_lists_over_scan(req, *corpus, corpus_rows, static_cast<double>(probe_rows));

    auto& entry = duckdb::Catalog::GetEntry<duckdb::TableFunctionCatalogEntry>(
      _context, SYSTEM_CATALOG, DEFAULT_SCHEMA, "sirius_knn_join_rel");
    auto function = duckdb::BoundTableFunction(entry.functions.GetFunctionByOffset(0));

    auto const table_index = _binder.GenerateTableIndex();
    auto get               = duckdb::make_uniq<duckdb::LogicalGet>(
      table_index,
      function,
      duckdb::make_uniq<SiriusVectorJoinBindData>(std::move(bind)),
      returned_types,
      duckdb::StringsToIdentifiers(returned_names));
    for (std::size_t i = 0; i < returned_types.size(); ++i) {
      get->AddColumnId(i);
    }
    get->input_table_types = probe->types;
    for (auto const& name :
         get->bind_data->Cast<SiriusVectorJoinBindData>().req.left.relation_columns) {
      get->input_table_names.emplace_back(name);
    }
    get->children.push_back(std::move(probe));
    get->children.push_back(std::move(corpus));
    get->SetEstimatedCardinality(std::max<duckdb::idx_t>(probe_rows, 1) * 10);
    get->ResolveOperatorTypes();
    auto* get_ptr = get.get();

    ColumnBinding const score{table_index, duckdb::ProjectionIndex(score_pos)};
    // Residual conjuncts: everything but the threshold, plus the strict edge the inclusive
    // search admits (distance == bound), all over the join's outputs. One that reads only corpus
    // columns filters the corpus instead, before the search.
    std::vector<unique_ptr<Expression>> residual;
    std::vector<unique_ptr<Expression>> corpus_only;
    duckdb::column_binding_set_t corpus_set;
    for (auto const& cb : corpus_bindings) {
      corpus_set.insert(cb);
    }
    for (std::size_t i = 0; i < conjuncts.size(); ++i) {
      if (i == picked) { continue; }
      duckdb::column_binding_set_t reads;
      collect_bindings(*conjuncts[i], reads);
      bool const only_corpus =
        !reads.empty() &&
        std::all_of(reads.begin(), reads.end(), [&](auto& r) { return corpus_set.count(r) > 0; });
      (only_corpus ? corpus_only : residual).push_back(std::move(conjuncts[i]));
    }
    if (pred.strict) {
      auto const edge = static_cast<float>(req_eps_in_score_space(pred));
      residual.push_back(duckdb::BoundComparisonExpression::Create(
        cos ? ExpressionType::COMPARE_GREATERTHAN : ExpressionType::COMPARE_LESSTHAN,
        duckdb::make_uniq<duckdb::BoundColumnRefExpression>(duckdb::LogicalType::FLOAT, score),
        duckdb::make_uniq<duckdb::BoundConstantExpression>(duckdb::Value::FLOAT(edge))));
    }

    if (!corpus_only.empty()) {
      auto corpus_filter = duckdb::make_uniq<duckdb::LogicalFilter>();
      for (auto& e : corpus_only) {
        corpus_filter->expressions.push_back(std::move(e));
      }
      corpus_filter->children.push_back(std::move(get->children[1]));
      corpus_filter->ResolveOperatorTypes();
      get->children[1] = std::move(corpus_filter);
    }
    unique_ptr<LogicalOperator> replacement = std::move(get);
    if (!residual.empty()) {
      auto filter = duckdb::make_uniq<duckdb::LogicalFilter>();
      for (auto& e : residual) {
        filter->expressions.push_back(std::move(e));
      }
      filter->children.push_back(std::move(replacement));
      replacement = std::move(filter);
    }
    finish_threshold(slot, std::move(replacement), get_ptr, remap, score, pred.call, used);
    SIRIUS_LOG_INFO(
      "[vector_join_rewrite] {} threshold join rewritten to sirius_knn_join_rel "
      "(probe ~{} rows, corpus ~{} rows)",
      req_metric_name(pred),
      probe_rows,
      corpus_rows);
  }

  /// The slot holding the LogicalGet whose table_index is @p table_index, under @p slot.
  static unique_ptr<LogicalOperator>* find_get(unique_ptr<LogicalOperator>& slot,
                                               duckdb::TableIndex table_index)
  {
    if (slot->type == LogicalOperatorType::LOGICAL_GET &&
        slot->Cast<duckdb::LogicalGet>().table_index == table_index) {
      return &slot;
    }
    for (auto& child : slot->children) {
      if (auto* found = find_get(child, table_index)) { return found; }
    }
    return nullptr;
  }

  /// Vector-first: search the pinned table the corpus vector is scanned from, in place of that
  /// scan, and leave the corpus's relational operators above it. Worth it when the probe side is
  /// small -- a pinned corpus is searched at memory bandwidth, while filtering it first drags every
  /// row's vector through the relational join -- or when the corpus is that table alone. False when
  /// it does not apply; nothing has been changed then.
  /// The probe side read from its pin when @p probe is a scan of a pinned table with no filters:
  /// fills @p side and the probe columns read above (@p used) into the returned columns. False,
  /// leaving everything as it was, when it is anything else or the table is not pinned.
  bool pinned_probe_side(const unique_ptr<LogicalOperator>& probe,
                         const ColumnBinding& probe_vec,
                         const duckdb::column_binding_set_t& used,
                         vector_join_side& side,
                         duckdb::vector<duckdb::LogicalType>& returned_types,
                         duckdb::vector<std::string>& returned_names,
                         std::vector<std::pair<ColumnBinding, std::size_t>>& remap,
                         std::uint64_t& rows)
  {
    auto sirius_ctx = _context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
    if (!sirius_ctx || probe->type != LogicalOperatorType::LOGICAL_GET) { return false; }
    auto& scan = probe->Cast<duckdb::LogicalGet>();
    auto table = scan.GetTable();
    if (!table || scan.table_filters.HasFilters() || probe_vec.table_index != scan.table_index) {
      return false;
    }
    auto const& column_ids = scan.GetColumnIds();
    auto const bindings    = scan.GetColumnBindings();
    auto name_of           = [&](std::size_t binding_col) -> std::optional<std::string> {
      auto const pos = scan.projection_ids.empty() ? binding_col : scan.projection_ids[binding_col];
      if (pos >= column_ids.size() || !column_ids[pos].HasPrimaryIndex() ||
          column_ids[pos].IsRowIdColumn()) {
        return std::nullopt;
      }
      return scan.names[column_ids[pos].GetPrimaryIndex()].GetIdentifierName();
    };
    auto const vec_name = name_of(probe_vec.column_index);
    if (!vec_name) { return false; }
    std::vector<std::string> out;
    std::vector<ColumnBinding> old;
    for (std::size_t i = 0; i < bindings.size(); ++i) {
      if (!used.count(bindings[i]) || bindings[i] == probe_vec) { continue; }
      auto const name = name_of(i);
      if (!name) { return false; }
      if (std::find(out.begin(), out.end(), *name) == out.end()) {
        out.push_back(*name);
        old.push_back(bindings[i]);
      }
    }
    vector_join_side resolved;
    duckdb::vector<duckdb::LogicalType> types;
    duckdb::vector<std::string> names;
    try {
      auto const qualified =
        duckdb::KeywordHelper::WriteQuoted(table->ParentCatalog().GetName().GetIdentifierName(),
                                           '"') +
        "." +
        duckdb::KeywordHelper::WriteQuoted(table->ParentSchema().name.GetIdentifierName(), '"') +
        "." + duckdb::KeywordHelper::WriteQuoted(table->name.GetIdentifierName(), '"');
      resolve_vector_join_side(_context,
                               *sirius_ctx,
                               "left",
                               qualified,
                               *vec_name,
                               table->ParentSchema().name.GetIdentifierName(),
                               out,
                               /*require_pin=*/true,
                               resolved,
                               types,
                               names,
                               rows);
    } catch (std::exception const& e) {
      if (!rethrow_or_warn(e, "a scan of the probe side")) {
        SIRIUS_LOG_DEBUG("[vector_join_rewrite] pinned probe declined: {}", e.what());
      }
      return false;
    }
    // The resolver reads "no output columns" as "all of them".
    if (out.empty()) {
      resolved.output_columns.clear();
      types.clear();
      names.clear();
    }
    side = std::move(resolved);
    for (std::size_t j = 0; j < out.size(); ++j) {
      remap.emplace_back(old[j], returned_types.size());
      returned_types.push_back(types[j]);
      returned_names.push_back(names[j]);
    }
    return true;
  }

  /// Whether @p scan under @p op may give each of its rows once per probe row it matches: every
  /// operator between treats a row by itself, dropping it, passing it up, or joining it to rows of
  /// other tables. A window, a limit or a DISTINCT would see the other rows, and an outer join
  /// would fill in for a row the vector join dropped. @p op itself is looked at too.
  static bool scan_rows_pass_independently(LogicalOperator& op, LogicalOperator const* scan)
  {
    if (&op == scan) { return true; }
    std::size_t at = 0;
    while (at < op.children.size() && !contains(*op.children[at], scan)) {
      ++at;
    }
    if (at == op.children.size()) { return false; }
    switch (op.type) {
      case LogicalOperatorType::LOGICAL_FILTER:
      case LogicalOperatorType::LOGICAL_CROSS_PRODUCT: break;
      case LogicalOperatorType::LOGICAL_ANY_JOIN:
      case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
      case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
        using duckdb::JoinType;
        auto const type = op.Cast<duckdb::LogicalJoin>().join_type;
        bool const left = type == JoinType::LEFT || type == JoinType::SEMI ||
                          type == JoinType::ANTI || type == JoinType::MARK ||
                          type == JoinType::SINGLE;
        bool const right =
          type == JoinType::RIGHT || type == JoinType::RIGHT_SEMI || type == JoinType::RIGHT_ANTI;
        if (type != JoinType::INNER && !(at == 0 && left) && !(at == 1 && right)) { return false; }
        break;
      }
      default: return false;
    }
    return scan_rows_pass_independently(*op.children[at], scan);
  }

  static bool contains(LogicalOperator& op, LogicalOperator const* node)
  {
    return &op == node || std::any_of(op.children.begin(), op.children.end(), [&](auto& child) {
      return contains(*child, node);
    });
  }

  bool build_on_pinned_table(unique_ptr<LogicalOperator>& slot,
                             unique_ptr<LogicalOperator>& probe,
                             unique_ptr<LogicalOperator>& corpus,
                             const ColumnBinding& probe_vec,
                             const ColumnBinding& corpus_vec,
                             const threshold_predicate& pred,
                             std::vector<unique_ptr<Expression>>& conjuncts,
                             std::size_t picked)
  {
    auto sirius_ctx = _context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
    if (!sirius_ctx) { return false; }
    auto* get_slot = find_get(corpus, corpus_vec.table_index);
    if (get_slot == nullptr) { return false; }
    auto& scan = (*get_slot)->Cast<duckdb::LogicalGet>();
    auto table = scan.GetTable();
    if (!table || !scan_rows_pass_independently(*corpus, get_slot->get())) { return false; }
    // Projection maps between the corpus root and the scan select child columns by position,
    // and the join that replaces the scan lays its columns out differently. They only prune, and
    // everything above refers to columns by binding, so they are dropped on that path.
    std::function<bool(LogicalOperator&)> clear_maps_to_scan = [&](LogicalOperator& op) {
      if (&op == get_slot->get()) { return true; }
      for (auto& child : op.children) {
        if (child && clear_maps_to_scan(*child)) {
          if (op.type == LogicalOperatorType::LOGICAL_FILTER) {
            op.Cast<duckdb::LogicalFilter>().projection_map.clear();
          } else if (op.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
                     op.type == LogicalOperatorType::LOGICAL_ANY_JOIN ||
                     op.type == LogicalOperatorType::LOGICAL_DELIM_JOIN ||
                     op.type == LogicalOperatorType::LOGICAL_ASOF_JOIN) {
            op.Cast<duckdb::LogicalJoin>().left_projection_map.clear();
            op.Cast<duckdb::LogicalJoin>().right_projection_map.clear();
          }
          return true;
        }
      }
      return false;
    };
    auto const probe_rows      = probe->EstimateCardinality(_context);
    auto const* env            = std::getenv("SIRIUS_VSS_REWRITE_VECTOR_FIRST_PROBES");
    auto const max_probes      = env != nullptr ? std::strtoull(env, nullptr, 10) : 256ULL;
    bool const corpus_is_table = get_slot == &corpus;
    if (!corpus_is_table && probe_rows > max_probes) { return false; }

    // The scan's output columns, by table column name.
    auto const& column_ids   = scan.GetColumnIds();
    auto const scan_bindings = scan.GetColumnBindings();
    auto name_of             = [&](std::size_t binding_col) -> std::optional<std::string> {
      auto const pos = scan.projection_ids.empty() ? binding_col : scan.projection_ids[binding_col];
      if (pos >= column_ids.size() || !column_ids[pos].HasPrimaryIndex() ||
          column_ids[pos].IsRowIdColumn()) {
        return std::nullopt;
      }
      return scan.names[column_ids[pos].GetPrimaryIndex()].GetIdentifierName();
    };
    auto const vec_name = name_of(corpus_vec.column_index);
    if (!vec_name) { return false; }

    duckdb::column_binding_set_t used;
    for_each_expression_outside(
      *_root, slot.get(), [&](unique_ptr<Expression>& e) { collect_bindings(*e, used); });
    for_each_expression_outside(
      *corpus, get_slot->get(), [&](unique_ptr<Expression>& e) { collect_bindings(*e, used); });
    for (std::size_t i = 0; i < conjuncts.size(); ++i) {
      if (i != picked) { collect_bindings(*conjuncts[i], used); }
    }
    // Filters DuckDB pushed into the scan still have to hold; they become a filter over the join,
    // which therefore also emits the columns they read.
    std::vector<std::pair<std::size_t, const duckdb::TableFilter*>> pushed;
    for (auto const& entry : scan.table_filters) {
      pushed.emplace_back(scan.GetColumnIds()[entry.GetIndex()].GetPrimaryIndex(), &entry.Filter());
    }

    std::vector<std::string> right_out;
    std::vector<ColumnBinding> right_old;
    auto want_right = [&](std::size_t binding_col) {
      auto const name = name_of(binding_col);
      if (!name || *name == *vec_name) { return name.has_value(); }
      if (std::find(right_out.begin(), right_out.end(), *name) == right_out.end()) {
        right_out.push_back(*name);
        right_old.push_back(scan_bindings[binding_col]);
      }
      return true;
    };
    for (std::size_t i = 0; i < scan_bindings.size(); ++i) {
      if (used.count(scan_bindings[i]) && !want_right(i)) { return false; }
    }
    std::vector<std::pair<std::string, const duckdb::TableFilter*>> pushed_by_name;
    for (auto const& [key, filter] : pushed) {
      if (key >= scan.names.size()) { return false; }
      auto const name = scan.names[key].GetIdentifierName();
      pushed_by_name.emplace_back(name, filter);
      if (std::find(right_out.begin(), right_out.end(), name) == right_out.end()) {
        right_out.push_back(name);
        right_old.push_back(ColumnBinding{});  // not referenced above, only filtered on
      }
    }

    SiriusVectorJoinBindData bind;
    auto& req = bind.req;
    duckdb::vector<duckdb::LogicalType> right_types;
    duckdb::vector<std::string> right_names;
    std::uint64_t right_rows = 0;
    try {
      auto const qualified =
        duckdb::KeywordHelper::WriteQuoted(table->ParentCatalog().GetName().GetIdentifierName(),
                                           '"') +
        "." +
        duckdb::KeywordHelper::WriteQuoted(table->ParentSchema().name.GetIdentifierName(), '"') +
        "." + duckdb::KeywordHelper::WriteQuoted(table->name.GetIdentifierName(), '"');
      resolve_vector_join_side(_context,
                               *sirius_ctx,
                               "right",
                               qualified,
                               *vec_name,
                               table->ParentSchema().name.GetIdentifierName(),
                               right_out,
                               /*require_pin=*/true,
                               req.right,
                               right_types,
                               right_names,
                               right_rows);
    } catch (std::exception const& e) {
      if (!rethrow_or_warn(e, "the corpus's own joins and filters first")) {
        SIRIUS_LOG_DEBUG("[vector_join_rewrite] vector-first declined: {}", e.what());
      }
      return false;
    }
    // The resolver reads "no output columns" as "all of them", the table function's default.
    // Nothing above reads the corpus columns here, so the join emits none.
    if (right_out.empty()) {
      req.right.output_columns.clear();
      right_types.clear();
      right_names.clear();
    }

    bool const cos  = score_is_similarity(pred.call.kind);
    req.mode        = vector_join_mode::threshold;
    req.metric      = metric_name(pred.call.kind);
    req.search_mode = vector_join_search_mode::exact_gemm;
    req.k           = 10;
    req.dim         = static_cast<std::int64_t>(pred.call.dim);
    req.output_type = cos ? vector_join_output_type::similarity : vector_join_output_type::distance;
    req.eps         = req_eps_in_score_space(pred);
    duckdb::vector<duckdb::LogicalType> returned_types;
    duckdb::vector<std::string> returned_names;
    std::vector<std::pair<ColumnBinding, std::size_t>> remap;
    // A probe that is a pinned table read whole -- a self-join over it, say -- is searched from its
    // pin like the corpus rather than streamed through the plan, which would put a second copy of
    // the table on the device beside the pin (2.4M reviews x 1024: out of room).
    std::uint64_t left_rows = 0;
    bool const probe_pinned = pinned_probe_side(
      probe, probe_vec, used, req.left, returned_types, returned_names, remap, left_rows);
    req.probe_from_scan = !probe_pinned;
    if (!probe_pinned) {
      // Probe side: the lifted relation, as in the filter-first form.
      auto const probe_bindings = probe->GetColumnBindings();
      req.left.from_relation    = true;
      for (std::size_t i = 0; i < probe_bindings.size(); ++i) {
        auto const name = "p" + std::to_string(i);
        req.left.relation_columns.push_back(name);
        if (probe_bindings[i] == probe_vec) {
          req.left.column = name;
          continue;
        }
        if (!used.count(probe_bindings[i])) { continue; }
        req.left.output_columns.push_back(name);
        remap.emplace_back(probe_bindings[i], returned_types.size());
        returned_types.push_back(probe->types[i]);
        returned_names.push_back("left_" + name);
      }
      if (req.left.column.empty()) { return false; }
    }
    auto const right_base = returned_types.size();
    for (std::size_t j = 0; j < right_out.size(); ++j) {
      if (right_old[j].table_index.IsValid()) { remap.emplace_back(right_old[j], right_base + j); }
      returned_types.push_back(right_types[j]);
      returned_names.push_back(right_names[j]);
    }
    auto const score_pos = returned_types.size();
    returned_types.push_back(duckdb::LogicalType::FLOAT);
    returned_names.push_back(cos ? "similarity" : "distance");
    bind.left_rows         = probe_pinned ? left_rows : probe_rows;
    bind.right_rows        = right_rows;
    bind.probe_is_relation = !probe_pinned;

    auto& entry = duckdb::Catalog::GetEntry<duckdb::TableFunctionCatalogEntry>(
      _context, SYSTEM_CATALOG, DEFAULT_SCHEMA, "sirius_knn_join_rel");
    auto function          = duckdb::BoundTableFunction(entry.functions.GetFunctionByOffset(0));
    auto const table_index = _binder.GenerateTableIndex();
    auto get               = duckdb::make_uniq<duckdb::LogicalGet>(
      table_index,
      function,
      duckdb::make_uniq<SiriusVectorJoinBindData>(std::move(bind)),
      returned_types,
      duckdb::StringsToIdentifiers(returned_names));
    for (std::size_t i = 0; i < returned_types.size(); ++i) {
      get->AddColumnId(i);
    }
    if (!probe_pinned) {
      get->input_table_types = probe->types;
      for (auto const& name :
           get->bind_data->Cast<SiriusVectorJoinBindData>().req.left.relation_columns) {
        get->input_table_names.emplace_back(name);
      }
      get->children.push_back(std::move(probe));
    }
    get->SetEstimatedCardinality(std::max<duckdb::idx_t>(probe_rows, 1) * 10);
    get->ResolveOperatorTypes();
    auto* get_ptr = get.get();

    unique_ptr<LogicalOperator> in_place = std::move(get);
    // A constant comparison the operator evaluates itself, masking the corpus before the search
    // (as for the table function's own pushdown); anything else filters the join's output, and so
    // does everything when the search goes through the lists, which take no corpus predicates.
    bool const via_lists = corpus_lists_chooser{_context, !_only_explained}.use_lists(
      get_ptr->bind_data->Cast<SiriusVectorJoinBindData>().req,
      *table,
      *vec_name,
      right_rows,
      static_cast<double>(get_ptr->bind_data->Cast<SiriusVectorJoinBindData>().left_rows));
    auto device_filter = [&](const duckdb::TableFilter& f, const duckdb::LogicalType& column) {
      if (via_lists) { return false; }
      auto comparable = [](const duckdb::LogicalType& t) {
        return (t.IsIntegral() && t.id() != duckdb::LogicalTypeId::HUGEINT &&
                t.id() != duckdb::LogicalTypeId::UHUGEINT) ||
               t.id() == duckdb::LogicalTypeId::FLOAT || t.id() == duckdb::LogicalTypeId::DOUBLE ||
               t.id() == duckdb::LogicalTypeId::BOOLEAN || t.id() == duckdb::LogicalTypeId::VARCHAR;
      };
      if (!comparable(column)) { return false; }
      auto const comparisons = constant_comparisons_of(f);
      return comparisons &&
             std::all_of(comparisons->begin(), comparisons->end(), [&](auto const& c) {
               return !c.constant.IsNull() && comparable(c.constant.type());
             });
    };
    auto filter = duckdb::make_uniq<duckdb::LogicalFilter>();
    for (auto const& [name, table_filter] : pushed_by_name) {
      auto const j = static_cast<std::size_t>(std::find(right_out.begin(), right_out.end(), name) -
                                              right_out.begin());
      if (device_filter(*table_filter, right_types[j])) {
        get_ptr->table_filters.PushFilter(
          duckdb::ProjectionIndex(right_base + j),
          duckdb::ExpressionFilter::GetExpressionFilter(*table_filter, "vector join").Copy());
        continue;
      }
      duckdb::BoundColumnRefExpression column(
        right_types[j], ColumnBinding{table_index, duckdb::ProjectionIndex(right_base + j)});
      filter->expressions.push_back(table_filter->ToExpression(column));
    }
    if (!filter->expressions.empty()) {
      filter->children.push_back(std::move(in_place));
      filter->ResolveOperatorTypes();
      in_place = std::move(filter);
    }
    clear_maps_to_scan(*corpus);
    *get_slot = std::move(in_place);

    ColumnBinding const score{table_index, duckdb::ProjectionIndex(score_pos)};
    std::vector<unique_ptr<Expression>> residual;
    for (std::size_t i = 0; i < conjuncts.size(); ++i) {
      if (i != picked) { residual.push_back(std::move(conjuncts[i])); }
    }
    if (pred.strict) {
      residual.push_back(duckdb::BoundComparisonExpression::Create(
        cos ? ExpressionType::COMPARE_GREATERTHAN : ExpressionType::COMPARE_LESSTHAN,
        duckdb::make_uniq<duckdb::BoundColumnRefExpression>(duckdb::LogicalType::FLOAT, score),
        duckdb::make_uniq<duckdb::BoundConstantExpression>(
          duckdb::Value::FLOAT(static_cast<float>(req_eps_in_score_space(pred))))));
    }
    unique_ptr<LogicalOperator> replacement = std::move(corpus);
    if (!residual.empty()) {
      auto filter = duckdb::make_uniq<duckdb::LogicalFilter>();
      for (auto& e : residual) {
        filter->expressions.push_back(std::move(e));
      }
      filter->children.push_back(std::move(replacement));
      replacement = std::move(filter);
    }
    finish_threshold(slot, std::move(replacement), get_ptr, remap, score, pred.call, used);
    SIRIUS_LOG_INFO(
      "[vector_join_rewrite] {} threshold join rewritten vector-first over pinned '{}' "
      "(probe ~{} rows{})",
      req_metric_name(pred),
      table->name.GetIdentifierName(),
      probe_rows,
      probe_pinned ? ", read from its pin" : "");
    return true;
  }

  static double req_eps_in_score_space(const threshold_predicate& pred)
  {
    // A cosine distance is compared as one (score_is_similarity), like an l2 distance.
    if (pred.call.kind == distance_kind::negative_inner_product) { return -pred.bound; }
    return pred.bound;
  }

  static const char* req_metric_name(const threshold_predicate& pred)
  {
    return metric_name(pred.call.kind);
  }

  duckdb::ClientContext& _context;
  duckdb::Binder& _binder;
  unique_ptr<LogicalOperator>& _root;
  /// The statement is described and not run, so nothing is built for it.
  bool _only_explained;
  /// The columns and types of the operator try_one last handed to a pattern.
  duckdb::vector<ColumnBinding> _slot_bindings;
  duckdb::vector<duckdb::LogicalType> _slot_types;
  /// The columns each table function in the plan reads from its children by position, taken before
  /// a pattern takes the plan apart.
  std::unordered_map<LogicalOperator const*, duckdb::vector<ColumnBinding>> _read_by_position;
};

}  // namespace

namespace {

/// Drops the lists kept beside the pin of each table @p op reads, and the clusterings plain SQL
/// fitted for them, once the pin no longer holds the table's rows (pinned_rows_mismatch). They
/// describe rows the table may no longer hold. The rewrite then reads such a table through a scan,
/// as an unpinned one, and builds what it needs from that.
void drop_kept_for_stale_pins(duckdb::ClientContext& context,
                              duckdb::SiriusContext& ctx,
                              LogicalOperator& op)
{
  if (op.type == LogicalOperatorType::LOGICAL_GET) {
    auto table = op.Cast<duckdb::LogicalGet>().GetTable();
    if (table && table->IsDuckTable()) {
      auto const& catalog = table->ParentCatalog().GetName().GetIdentifierName();
      auto const& schema  = table->ParentSchema().name.GetIdentifierName();
      auto const& name    = table->name.GetIdentifierName();
      auto const pin      = ctx.get_scan_manager().find_pinned_entry_for_duckdb_table(
        catalog, schema, name, sirius::vss::table_identity_of(*table));
      if (pin != nullptr) {
        if (auto const why =
              pinned_rows_mismatch(context, *pin, table->Cast<duckdb::DuckTableEntry>())) {
          auto const dropped = erase_lists_of_pin(ctx, pin->snapshot_identity);
          SIRIUS_LOG_INFO(
            "[vector_join_rewrite] the pin of '{}' no longer holds its rows ({}): dropped {} "
            "sets of lists kept beside it, and the join reads the table through a scan",
            name,
            *why,
            dropped);
        }
      }
    }
  }
  for (auto& child : op.children) {
    if (child) { drop_kept_for_stale_pins(context, ctx, *child); }
  }
}

/// Whether a scan under @p op reads a sample of its table, which a pin holds whole.
bool scans_a_sample(LogicalOperator const& op)
{
  return (op.type == LogicalOperatorType::LOGICAL_GET &&
          op.Cast<duckdb::LogicalGet>().extra_info.sample_options) ||
         std::any_of(op.children.begin(), op.children.end(), [](auto const& child) {
           return child && scans_a_sample(*child);
         });
}

/// Gives the join conditions of @p to, a copy of @p from, the column statistics DuckDB left on the
/// originals. Serialization leaves them out, and band_selectivity reads them.
void copy_join_statistics(LogicalOperator const& from, LogicalOperator& to)
{
  if (from.type != to.type || from.children.size() != to.children.size()) { return; }
  if (from.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
    auto const& source = from.Cast<duckdb::LogicalComparisonJoin>().conditions;
    auto& target       = to.Cast<duckdb::LogicalComparisonJoin>().conditions;
    for (std::size_t i = 0; i < std::min(source.size(), target.size()); ++i) {
      if (!source[i].IsComparison() || !target[i].IsComparison()) { continue; }
      if (auto const& left = source[i].GetLeftStats()) { target[i].SetLeftStats(left->ToUnique()); }
      if (auto const& right = source[i].GetRightStats()) {
        target[i].SetRightStats(right->ToUnique());
      }
    }
  }
  for (std::size_t i = 0; i < from.children.size(); ++i) {
    copy_join_statistics(*from.children[i], *to.children[i]);
  }
}

}  // namespace

bool choose_corpus_lists(duckdb::ClientContext& context,
                         vector_join_request& req,
                         duckdb::TableCatalogEntry* pinned_corpus,
                         std::uint64_t rows,
                         double probe_rows,
                         bool approximate,
                         std::int64_t asked_clusters,
                         std::int64_t asked_probes)
{
  corpus_lists_chooser chooser{context};
  if (asked_clusters > 0) { chooser.ask_clusters(asked_clusters, asked_probes); }
  if (pinned_corpus != nullptr) {
    return chooser.use_lists(req,
                             pinned_corpus->ParentCatalog().GetName().GetIdentifierName(),
                             pinned_corpus->ParentSchema().name.GetIdentifierName(),
                             pinned_corpus->name.GetIdentifierName(),
                             req.right.column,
                             rows,
                             probe_rows,
                             pinned_corpus,
                             approximate);
  }
  return chooser.use_lists(
    req, "", "", req.right.table, req.right.column, rows, probe_rows, nullptr, approximate);
}

bool rethrow_or_warn(std::exception const& e, std::string_view instead)
{
  auto const type = duckdb::ErrorData(e).Type();
  if (type == duckdb::ExceptionType::INTERRUPT || type == duckdb::ExceptionType::FATAL) { throw; }
  bool const out_of_memory = type == duckdb::ExceptionType::OUT_OF_MEMORY ||
                             dynamic_cast<std::bad_alloc const*>(&e) != nullptr;
  if (!out_of_memory && type != duckdb::ExceptionType::INTERNAL) { return false; }
  SIRIUS_LOG_WARN("[vector_join_rewrite] {} after an error: {}", instead, e.what());
  return true;
}

bool plan_has_vector_distance(LogicalOperator& plan)
{
  bool found = false;
  duckdb::LogicalOperatorVisitor::EnumerateExpressions(
    plan, [&](unique_ptr<Expression>* e) { found = found || expression_has_vector_distance(**e); });
  for (auto& child : plan.children) {
    found = found || (child && plan_has_vector_distance(*child));
  }
  return found;
}

bool has_bound_perrow_topk(LogicalOperator& bound_plan)
{
  return any_bound_operator(bound_plan, [](LogicalOperator& op) {
    return op.type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN &&
           is_bound_perrow_topk(*op.children[1],
                                op.Cast<duckdb::LogicalDependentJoin>().correlated_columns);
  });
}

duckdb::unique_ptr<duckdb::LogicalOperator> rewrite_plain_sql_vector_joins(
  duckdb::ClientContext& context, duckdb::Binder& binder, duckdb::LogicalOperator const& plan)
{
  if (!rewrite_enabled(context) || scans_a_sample(plan)) { return nullptr; }
  auto copy = sirius::transparent::copy_logical_plan(plan, context);
  copy_join_statistics(plan, *copy);
  // A pin a DELETE, INSERT or UPDATE since (or a CHECKPOINT) left behind its table is not read:
  // every pinned side is resolved through resolve_vector_join_side, which declines it, so the
  // join scans the table instead. What the pin kept beside it goes now.
  if (auto sirius_ctx = context.registered_state->Get<duckdb::SiriusContext>("sirius_state")) {
    drop_kept_for_stale_pins(context, *sirius_ctx, *copy);
  }
  auto const rewrites = rewriter(context, binder, copy).run();
  return rewrites > 0 ? std::move(copy) : nullptr;
}

namespace {

/// A bare count(*): no groups, no FILTER, not DISTINCT, nothing else computed beside it.
bool is_bare_count_star(duckdb::LogicalAggregate const& agg)
{
  if (!agg.groups.empty() || !agg.grouping_functions.empty() || agg.expressions.size() != 1) {
    return false;
  }
  for (auto const& set : agg.grouping_sets) {
    if (!set.empty()) { return false; }
  }
  auto const& e = *agg.expressions[0];
  if (e.GetExpressionClass() != duckdb::ExpressionClass::BOUND_AGGREGATE) { return false; }
  auto const& bound = e.Cast<duckdb::BoundAggregateExpression>();
  return bound.Function().GetName().GetIdentifierName() == "count_star" &&
         bound.GetChildren().empty() && !bound.GetFilter() && !bound.GetOrderBys() &&
         bound.GetAggregateType() == duckdb::AggregateType::NON_DISTINCT;
}

// The aggregate that sums the per-batch counts. Sirius plans aggregates by name, and this one sums
// its BIGINT input without widening; DuckDB's sum_no_overflow carries a HUGEINT result, and its
// deserializer rebinds to that signature when the plan is copied. So this is a function of its own
// in the catalog, with the count's BIGINT type. It never runs on the CPU: a plan Sirius cannot
// execute is re-planned from the SQL without this pass, and these callbacks make that explicit.
[[noreturn]] void count_sum_cpu()
{
  throw duckdb::InvalidInputException(
    "sirius_knn_join: the pushed-down count of a vector join runs on the GPU only");
}
duckdb::idx_t count_sum_state_size(duckdb::AggregateStateInput&) { return sizeof(std::int64_t); }
void count_sum_initialize(duckdb::AggregateStateInput&,
                          duckdb::data_ptr_t* states,
                          duckdb::idx_t count)
{
  for (duckdb::idx_t i = 0; i < count; ++i) {
    *reinterpret_cast<std::int64_t*>(states[i]) = 0;
  }
}
void count_sum_update(
  duckdb::Vector[], duckdb::AggregateInputData&, duckdb::idx_t, duckdb::Vector&, duckdb::idx_t)
{
  count_sum_cpu();
}
void count_sum_combine(duckdb::Vector&, duckdb::Vector&, duckdb::AggregateInputData&, duckdb::idx_t)
{
  count_sum_cpu();
}
void count_sum_finalize(duckdb::Vector&,
                        duckdb::AggregateFinalizeInputData&,
                        duckdb::Vector&,
                        duckdb::idx_t,
                        duckdb::idx_t)
{
  count_sum_cpu();
}
}  // namespace

duckdb::AggregateFunction vector_join_count_sum_function()
{
  return duckdb::AggregateFunction("sirius_knn_count_sum",
                                   {duckdb::LogicalType::BIGINT},
                                   duckdb::LogicalType::BIGINT,
                                   count_sum_state_size,
                                   count_sum_initialize,
                                   count_sum_update,
                                   count_sum_combine,
                                   count_sum_finalize,
                                   duckdb::FunctionNullHandling::DEFAULT_NULL_HANDLING);
}

std::size_t push_count_into_vector_joins(duckdb::Binder& binder,
                                         unique_ptr<LogicalOperator>& slot_of)
{
  std::size_t n = 0;
  auto& plan    = *slot_of;
  for (auto& child : plan.children) {
    if (child) { n += push_count_into_vector_joins(binder, child); }
  }
  if (plan.type != duckdb::LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
      plan.children.size() != 1) {
    return n;
  }
  auto& agg = plan.Cast<duckdb::LogicalAggregate>();
  if (!is_bare_count_star(agg)) { return n; }
  // A count(*) reads no column, so projections between it and the join carry nothing it
  // needs: the plain-SQL rewrite leaves one that holds the replaced join's columns in place.
  // They are stepped over here and dropped below.
  auto* slot = &plan.children[0];
  while ((*slot)->type == duckdb::LogicalOperatorType::LOGICAL_PROJECTION &&
         (*slot)->children.size() == 1) {
    slot = &(*slot)->children[0];
  }
  if ((*slot)->type != duckdb::LogicalOperatorType::LOGICAL_GET) { return n; }
  auto& get = (*slot)->Cast<duckdb::LogicalGet>();
  if (get.function.GetName() != "sirius_knn_join" &&
      get.function.GetName() != "sirius_knn_join_rel") {
    return n;
  }
  auto* bind = dynamic_cast<SiriusVectorJoinBindData*>(get.bind_data.get());
  // A filter the planner pushed into the join would be applied to pairs that no longer exist,
  // so any table filter keeps the pairs.
  // A best-match join emits one pair per probe row; counting its pairs would count the others.
  if (bind == nullptr || bind->req.mode != vector_join_mode::threshold || bind->req.count_only ||
      bind->req.best_only || get.table_filters.HasFilters()) {
    return n;
  }
  if (slot != &plan.children[0]) { plan.children[0] = std::move(*slot); }

  // The join now returns one BIGINT per probe batch: the pairs that batch found.
  get.returned_types = {duckdb::LogicalType::BIGINT};
  get.names          = {"pairs"};
  get.ClearColumnIds();
  get.AddColumnId(0);
  get.projection_ids.clear();
  bind->req.count_only = true;

  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> children;
  children.push_back(duckdb::make_uniq<duckdb::BoundColumnRefExpression>(
    duckdb::LogicalType::BIGINT,
    duckdb::ColumnBinding(get.table_index, duckdb::ProjectionIndex(0))));
  auto summed = duckdb::make_uniq<duckdb::BoundAggregateExpression>(
    duckdb::BoundAggregateFunction(vector_join_count_sum_function()),
    std::move(children),
    nullptr,
    nullptr,
    duckdb::AggregateType::NON_DISTINCT);
  auto const alias = agg.expressions[0]->GetAlias();
  summed->SetAlias(alias);
  agg.expressions[0] = std::move(summed);
  plan.ResolveOperatorTypes();

  // With no probe batch the sum has no input and is NULL, where count(*) is 0. A projection above
  // takes the aggregate's table index, so the operators above read it in the aggregate's place.
  auto const counted  = binder.GenerateTableIndex();
  auto const visible  = agg.aggregate_index;
  agg.aggregate_index = counted;
  auto zero_if_none   = duckdb::make_uniq<duckdb::BoundOperatorExpression>(
    duckdb::ExpressionType::OPERATOR_COALESCE, duckdb::LogicalType::BIGINT);
  zero_if_none->GetChildrenMutable().push_back(duckdb::make_uniq<duckdb::BoundColumnRefExpression>(
    duckdb::LogicalType::BIGINT, duckdb::ColumnBinding(counted, duckdb::ProjectionIndex(0))));
  zero_if_none->GetChildrenMutable().push_back(
    duckdb::make_uniq<duckdb::BoundConstantExpression>(duckdb::Value::BIGINT(0)));
  zero_if_none->SetAlias(alias);
  duckdb::vector<unique_ptr<duckdb::Expression>> outputs;
  outputs.push_back(std::move(zero_if_none));
  auto top = duckdb::make_uniq<duckdb::LogicalProjection>(visible, std::move(outputs));
  top->children.push_back(std::move(slot_of));
  slot_of = std::move(top);
  slot_of->ResolveOperatorTypes();
  SIRIUS_LOG_INFO(
    "[vector_join] count(*) pushed into the threshold join: it counts pairs and emits none");
  return n + 1;
}

}  // namespace sirius::vss
