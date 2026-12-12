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

#include "cudf/cudf_utils.hpp"
#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/catalog/entry_lookup_info.hpp"
#include "duckdb/common/multi_file/multi_file_states.hpp"
#include "duckdb/execution/column_binding_resolver.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/function/table/table_scan.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/database.hpp"
#include "duckdb/optimizer/optimizer.hpp"
#include "duckdb/planner/binder.hpp"
#include "duckdb/parser/keyword_helper.hpp"
#include "duckdb/parser/qualified_name.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/filter/conjunction_filter.hpp"
#include "duckdb/planner/filter/constant_filter.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/storage/block_manager.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/segment/uncompressed.hpp"
#include "duckdb/storage/statistics/string_stats.hpp"
#include "duckdb/storage/storage_manager.hpp"
#include "duckdb/transaction/duck_transaction.hpp"
#include "duckdb/transaction/local_storage.hpp"
#include "duckdb/transaction/meta_transaction.hpp"
#include "exec/stream_bind_catalog.hpp"
#include "exec/stream_plan_bindings.hpp"
#include "expression/ast/from_duckdb.hpp"
#include "expression/ast/node.hpp"
#include "helper/numeric_narrowing.hpp"
#include "helper/type_conversions.hpp"
#include "io/path_utils.hpp"
#include "log/logging.hpp"
#include "op/scan/duckdb_block_layout.hpp"
#include "op/scan/duckdb_mvcc_visibility.hpp"
#include "op/scan/iceberg_metadata_reader.hpp"
#include "op/scan/parquet_scan_types.hpp"
#include "op/sirius_physical_filter.hpp"
#include "op/sirius_physical_merge_sort.hpp"
#include "op/sirius_physical_order.hpp"
#include "op/sirius_physical_sort_partition.hpp"
#include "op/sirius_physical_table_scan.hpp"
#include "op/sirius_physical_top_n.hpp"
#include "op/sirius_physical_vector_cluster_label.hpp"
#include "planner/connector_registry.hpp"
#include "planner/scan_returned_types.hpp"
#include "planner/scan_source_names.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "planner/sirius_plan_projection_utils.hpp"
#include "scan_manager/sirius_scan_manager.hpp"
#include "sirius_context.hpp"
#include "transparent/read_view_registry.hpp"
#include "vss/distance_metric.hpp"
#include "vss/kmeans_functions.hpp"
#include "vss/run_preset.hpp"
#include "vss/sirius_physical_vector_join_materialize.hpp"
#include "vss/sirius_physical_vector_join_reduce_local.hpp"
#include "vss/sirius_physical_vector_join_select.hpp"
#include "vss/sirius_physical_vector_join_stream.hpp"
#include "vss/statement_fit.hpp"
#include "vss/table_rows.hpp"
#include "vss/vector_join.hpp"
#include "vss/vector_join_binding.hpp"

#include <cucascade/io/uri_parser.hpp>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <map>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sirius::planner {

namespace {

using scan_reason  = sirius::op::scan::verdict_reason;
using scan_verdict = sirius::op::scan::eligibility_verdict;
using pre_decline  = sirius::op::scan::pre_decline;

pre_decline iceberg_decline(scan_reason reason,
                            std::string text,
                            scan_verdict verdict = scan_verdict::unsupported)
{
  return {verdict, reason, "iceberg_scan declines the GPU scan path: " + std::move(text)};
}

// The scheme of @p path when it names a remote object, else nullopt.
std::optional<std::string> remote_scheme(std::string const& path)
{
  try {
    auto scheme = cucascade::io::parse(path).scheme;
    if (scheme == "file") { return std::nullopt; }
    return scheme;
  } catch (std::invalid_argument const&) {
    // A bare relative path is not a URI; only an explicit scheme marker makes one remote.
    auto const marker = path.find("://");
    if (marker == std::string::npos) { return std::nullopt; }
    return path.substr(0, marker);
  }
}

/// The columns of @p columns that field @p id names: the first one, and whether there is another.
std::pair<duckdb::MultiFileColumnDefinition const*, bool> columns_of_field(
  duckdb::vector<duckdb::MultiFileColumnDefinition> const& columns, int32_t id)
{
  duckdb::MultiFileColumnDefinition const* found = nullptr;
  for (auto const& column : columns) {
    if (column.identifier.IsNull() ||
        column.identifier.type().id() != duckdb::LogicalTypeId::INTEGER ||
        column.identifier.GetValue<int32_t>() != id)
      continue;
    if (found != nullptr) return {found, true};
    found = &column;
  }
  return {found, false};
}

// Plans the live equality deletes of a snapshot into @p inventory, or says why the GPU path
// cannot apply them: resolves each key field ID to a bound column and enforces the GPU limits.
std::optional<pre_decline> plan_equality_deletes(duckdb::LogicalGet& op,
                                                 duckdb::ClientContext& context,
                                                 duckdb::SiriusContext& sirius_ctx,
                                                 op::scan::iceberg_delete_inventory& inventory)
{
  auto const counters = sirius_ctx.physical_counters();
  auto const files_limit =
    counters && counters->track_units && counters->equality_files_per_data_file_limit_for_testing
      ? *counters->equality_files_per_data_file_limit_for_testing
      : op::scan::kMaxEqualityDeleteFilesPerDataFile;
  auto const* bind = dynamic_cast<duckdb::MultiFileBindData const*>(op.bind_data.get());
  // The bound type of a key this path compares, so that its recorded bounds can rule a delete
  // file out for a data file. A key the checks below refuse has no type here.
  auto const key_type = [&](int32_t id) -> std::optional<duckdb::LogicalType> {
    if (bind == nullptr) return std::nullopt;
    auto const [column, twice] = columns_of_field(
      bind->reader_bind.schema.empty() ? bind->columns : bind->reader_bind.schema, id);
    if (column == nullptr || twice || !column->children.empty() ||
        !op::scan::equality_key_cudf_type(column->type))
      return std::nullopt;
    return column->type;
  };
  auto const options = duckdb::query_operator_options(context);
  op::scan::equality_key_bounds_limits const bounds_limits{
    options->iceberg_equality_key_bounds_max_bytes,
    options->iceberg_equality_key_bounds_max_comparisons,
    options->iceberg_equality_key_bound_max_length};
  op::scan::iceberg_equality_plan plan;
  try {
    plan = op::scan::read_equality_plan(context, inventory, files_limit, key_type, bounds_limits);
  } catch (op::scan::equality_plan_error const& e) {
    return iceberg_decline(scan_reason::iceberg_equality_plan_unproven, e.what());
  }
  // The plan keeps the delete files on a data file's list, and only those are opened. A live
  // delete on none is never read, so its format does not matter, like its URI.
  //
  // The spec also allows Avro and ORC delete files. The format is in the inventory, so no
  // delete file is opened to find out.
  std::unordered_set<std::string_view> applicable;
  for (auto const& file : plan.files) {
    applicable.insert(file.file_path);
  }
  for (auto const& entry : inventory.entries) {
    if (entry.content == "EQUALITY_DELETES" && applicable.contains(entry.file_path) &&
        !duckdb::StringUtil::CIEquals(entry.file_format, "parquet")) {
      return iceberg_decline(scan_reason::iceberg_equality_file_format,
                             "equality delete '" + entry.file_path + "' is stored as " +
                               entry.file_format +
                               "; the GPU scan path reads Parquet equality deletes only");
    }
  }
  // A remote delete file is read through the REST backend. Whether one serves it is decided
  // from the URI and the registered backends, without building a context or opening anything.
  for (auto const& file : plan.files) {
    auto const scheme = remote_scheme(file.file_path);
    if (!scheme) { continue; }
    auto const backend = sirius_ctx.get_scan_manager().planning_io_backend(file.file_path);
    if (*scheme != "s3" || backend != cucascade::io::io_context_type::restful) {
      return iceberg_decline(
        scan_reason::iceberg_equality_remote,
        "equality delete '" + file.file_path + "' is remote and no Sirius backend reads its URI");
    }
  }

  if (bind == nullptr) {
    return iceberg_decline(scan_reason::iceberg_equality_key_unsupported,
                           "the binding does not expose the table schema, so equality-delete "
                           "keys cannot be resolved to columns");
  }
  auto const& columns = bind->reader_bind.schema.empty() ? bind->columns : bind->reader_bind.schema;
  auto const names    = scan_source_names(op);
  for (auto const& file : plan.files) {
    for (auto const id : file.equality_ids) {
      if (plan.keys.contains(id)) continue;
      auto const unsupported = [&](std::string const& why) {
        return iceberg_decline(scan_reason::iceberg_equality_key_unsupported,
                               "equality delete '" + file.file_path + "' uses key field id " +
                                 std::to_string(id) + ", " + why);
      };
      // Top level only. A key the table has since dropped is not in the bound schema at all;
      // the spec still requires it, and this path cannot project it.
      auto const [found, twice] = columns_of_field(columns, id);
      if (twice) return unsupported("which the bound schema lists twice");
      if (found == nullptr)
        return unsupported(
          "which is not a top-level column of the bound schema (dropped or "
          "nested keys are not supported)");
      if (!found->children.empty()) return unsupported("which is a nested column");
      if (!op::scan::equality_key_cudf_type(found->type))
        return unsupported("of type " + found->type.ToString() +
                           "; keys must be BOOLEAN, INTEGER, BIGINT, DATE, TIMESTAMP, "
                           "TIMESTAMP_NS or VARCHAR");
      std::optional<std::size_t> primary;
      for (std::size_t p = 0; p < names.size() && p < op.returned_types.size(); ++p) {
        if (names[p] != found->name.GetIdentifierName()) continue;
        if (primary) return unsupported("whose column name is ambiguous in the scan schema");
        primary = p;
      }
      if (!primary || op.returned_types[*primary] != found->type)
        return unsupported("which the scan schema does not expose with its bound type");
      plan.keys.emplace(id, op::scan::iceberg_equality_plan::key{*primary, found->type});
    }
  }

  // One scan above a ceiling is refused here, where the refusal is a clean pre-decline. The
  // statement-wide sum over every scan is charged again at lowering.
  auto const row_limit =
    counters && counters->track_units && counters->statement_equality_limit_for_testing
      ? *counters->statement_equality_limit_for_testing
      : op::scan::kMaxEqualityDeleteRowsPerStatement;
  op::scan::equality_delete_charge charged;
  if (!op::scan::charge_equality_deletes(plan, charged, row_limit)) {
    return iceberg_decline(scan_reason::iceberg_equality_budget,
                           "this iceberg table's applicable equality deletes exceed the " +
                             std::to_string(op::scan::kMaxEqualityDeleteRowsPerFile) +
                             " rows per delete file, " + std::to_string(row_limit) +
                             " rows per statement or " +
                             std::to_string(op::scan::kMaxEqualityDeleteBytesPerStatement) +
                             " bytes per statement the GPU scan path loads while planning");
  }
  for (auto const& [data_file, files] : plan.by_data_file) {
    if (files.size() > files_limit) {
      return iceberg_decline(scan_reason::iceberg_equality_budget,
                             "data file '" + data_file + "' is subject to more than the " +
                               std::to_string(files_limit) +
                               " equality-delete files the GPU scan path probes per batch");
    }
  }
  inventory.equality = std::move(plan);
  return std::nullopt;
}

// Why an `iceberg_scan` table must decline the GPU path, or nullopt when it may run there.
//
// V2 positional deletes, V3 deletion vectors and V2 equality deletes are applied on GPU.
// Equality deletes are admitted only after plan_equality_deletes() has planned them.
//
// Conservative by construction: any failure to PROVE what the table's deletes are declines to
// CPU. A false positive costs performance; a false negative would drop deletes silently.
//
// Each decline returns the reason it actually hit — a probe that never managed to look is not
// the same as a table that really carries equality deletes.
std::optional<pre_decline> iceberg_gpu_scan_decline_reason(
  duckdb::LogicalGet& op,
  duckdb::ClientContext& context,
  uint64_t& delete_time_us,
  std::optional<op::scan::iceberg_delete_inventory>& inventory,
  std::optional<op::scan::bound_row_lineage>& row_lineage,
  std::string_view injection)
{
  // The Iceberg extension scans its empty column when a query needs none, so the row-id column
  // in a scan is `_row_id` of a V3 table. The scan computes row lineage from what the extension
  // says of each data file; a row-id column bound as anything else would read as a count marker.
  bool reads_row_lineage = false;
  for (auto const& id : op.GetColumnIds()) {
    auto const bound   = id.HasPrimaryIndex() ? op.virtual_columns.find(id.GetPrimaryIndex())
                                              : op.virtual_columns.end();
    bool const lineage = bound != op.virtual_columns.end() &&
                         is_iceberg_row_lineage_column(bound->first, bound->second);
    if (id.IsRowIdColumn() && !lineage) {
      return iceberg_decline(scan_reason::iceberg_row_lineage,
                             "the scan reads the row-id column, which is not bound as '_row_id'");
    }
    reads_row_lineage |= lineage;
  }
  if (reads_row_lineage) {
    try {
      row_lineage = bound_file_row_lineage(op.bind_data.get());
    } catch (std::exception const& error) {
      return iceberg_decline(scan_reason::iceberg_row_lineage,
                             std::string("the query reads row lineage and ") + error.what());
    }
  }

  std::string table_path;
  std::optional<duckdb::QualifiedName> catalog_name;
  bool const catalog_table = op.parameters.empty() || op.parameters.front().IsNull();
  if (catalog_table) {
    // A catalog table's scan has no path argument. Address the table by its quoted qualified
    // name, which iceberg_metadata() resolves through the same catalog.
    duckdb::optional_ptr<duckdb::TableCatalogEntry> table;
    try {
      table = op.GetTable();
    } catch (...) {
      // GetTable() runs extension code; a failure leaves no table to address.
    }
    if (!table) {
      return iceberg_decline(
        scan_reason::iceberg_no_table_path,
        "iceberg_scan called without a table path, so its delete files cannot be inspected");
    }
    auto const quoted = [](std::string const& name) {
      return duckdb::KeywordHelper::WriteQuotedAndEscaped(name, '"');
    };
    table_path = quoted(table->ParentCatalog().GetName().GetIdentifierName()) + "." +
                 quoted(table->ParentSchema().name.GetIdentifierName()) + "." +
                 quoted(table->name.GetIdentifierName());
    catalog_name.emplace(table->ParentCatalog().GetName(), table->ParentSchema().name, table->name);
  } else {
    try {
      // GetValue<string>() calls ToString() even for INTEGER at this DuckDB pin.
      if (op.parameters.front().type().id() != duckdb::LogicalTypeId::VARCHAR)
        throw duckdb::InvalidInputException("Iceberg table path must be VARCHAR");
      table_path = op.parameters.front().GetValue<std::string>();
    } catch (...) {
      return iceberg_decline(
        scan_reason::iceberg_table_path_not_string,
        "iceberg_scan table path is not a string, so its delete files cannot be inspected");
    }
  }
  if (table_path.empty()) {
    return iceberg_decline(
      scan_reason::iceberg_table_path_empty,
      "iceberg_scan table path is empty, so its delete files cannot be inspected");
  }

  // Keep the existing refusal for non-ID selectors. For a default scan, reuse the
  // selected snapshot below without changing how Iceberg binds the data schema.
  for (auto const& selector : {"snapshot_from_timestamp", "version"}) {
    auto it = op.named_parameters.find(selector);
    if (it != op.named_parameters.end() && !it->second.IsNull()) {
      return iceberg_decline(
        scan_reason::iceberg_selector_not_snapshot_id,
        std::string("iceberg_scan was given '") + selector +
          "', but the GPU scan path resolves delete files only by snapshot_from_id, so its "
          "deletes would be read from the wrong snapshot");
    }
  }

  // The flag rewrites bound data-file paths to <table_path>/data/<name>, while delete discovery
  // calls iceberg_metadata() without it and keeps the manifests' originals. The two then match
  // nothing and every delete is silently dropped.
  if (auto it = op.named_parameters.find("allow_moved_paths");
      it != op.named_parameters.end() && !it->second.IsNull()) {
    bool moved = false;
    try {
      moved = it->second.GetValue<bool>();
    } catch (...) {
      moved = true;  // Unparsable: assume the rewrite is on rather than assume it is off.
    }
    if (moved) {
      return iceberg_decline(
        scan_reason::iceberg_moved_paths,
        "iceberg_scan was given 'allow_moved_paths', which rewrites its data-file paths; the "
        "GPU path discovers delete files under the paths the manifests record, so the two "
        "would not match and the table's deletes would be dropped");
    }
  }

  std::optional<int64_t> snapshot_id;
  auto const sid_it          = op.named_parameters.find("snapshot_from_id");
  bool const has_explicit_id = sid_it != op.named_parameters.end() && !sid_it->second.IsNull();
  auto const bound = op::scan::capture_iceberg_snapshot(op.function, op.bind_data.get(), context);
  if (!has_explicit_id) {
    if (!bound) {
      // The extension withholds the snapshot of a table that has none and of a scan that also
      // reads the transaction's own uncommitted changes. A catalog query names neither
      // iceberg_scan nor snapshot_from_id, so say it in terms of the table.
      if (catalog_table) {
        return pre_decline{
          scan_verdict::unsupported,
          scan_reason::iceberg_no_snapshot_id,
          "Iceberg table " + table_path +
            " has no committed snapshot the GPU scan path can read: the table is empty, or "
            "this statement also reads changes its transaction has not committed"};
      }
      return iceberg_decline(
        scan_reason::iceberg_no_snapshot_id,
        "iceberg_scan was called without 'snapshot_from_id' and the binding did not publish "
        "a committed snapshot identity for delete discovery");
    }
    snapshot_id = bound->snapshot_id;
  }

  if (!iceberg_table_schema_has_field_ids(op.bind_data.get())) {
    return iceberg_decline(
      scan_reason::iceberg_table_schema_no_field_ids,
      "iceberg_scan table schema has no complete field-id mapping; the GPU path requires "
      "field IDs to prove per-file schema correspondence");
  }

  if (has_explicit_id) {
    try {
      snapshot_id = sid_it->second.GetValue<int64_t>();
    } catch (...) {
      return iceberg_decline(
        scan_reason::iceberg_snapshot_id_not_integer,
        "iceberg_scan snapshot_from_id is not an integer, so the snapshot the scan will read "
        "cannot be inspected for delete files");
    }
  }
  try {
    // Opening a second Connection to the same database re-registers the SAME SiriusContext, so
    // its query-lifecycle callbacks would fire QueryBegin (resetting next_operator_id and
    // task_creator state) and QueryEnd (clearing all data repositories) underneath the query
    // currently being planned. InternalQueryGuard suppresses both; without it this probe hangs
    // the outer query. Same pattern as sirius_extension.cpp's CPU-fallback replay.
    auto sirius_ctx = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
    if (!sirius_ctx) {
      SIRIUS_LOG_DEBUG(
        "[sirius_plan_get] iceberg delete probe: no SiriusContext — CPU fallback for '{}'",
        table_path);
      return iceberg_decline(
        scan_reason::interface_unavailable,
        "the iceberg delete probe could not acquire the Sirius context, so the table's delete "
        "files could not be inspected",
        scan_verdict::incomplete);
    }
    duckdb::SiriusContext::InternalQueryGuard guard(context);

    // Reopen metadata for the selected snapshot, even if the table head has moved.
    struct probe_timer {
      uint64_t& elapsed;
      std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
      bool stopped                                = false;
      void stop()
      {
        if (stopped) return;
        elapsed += std::chrono::duration_cast<std::chrono::microseconds>(
                     std::chrono::steady_clock::now() - start)
                     .count();
        stopped = true;
      }
      ~probe_timer() { stop(); }
    } timer{delete_time_us};
    // The catalog resolves the name again on the connection that reads the inventory, and the
    // first lookup pins the table for that transaction. The table bound there under the same
    // name is therefore the one the inventory is read from: its UUID must be the bound one.
    //
    // This lookup names no snapshot, so it binds the table's current one, and only its UUID is
    // compared. The statement may read a retained snapshot of a table that has no current
    // snapshot: the inner binding then publishes a UUID and no snapshot ID. Which snapshot is
    // read stays the inventory's choice, made from the snapshot ID the statement bound.
    std::function<std::string(duckdb::ClientContext&)> unconfirmed_table;
    if (catalog_name && bound) {
      unconfirmed_table = [&](duckdb::ClientContext& inner) -> std::string {
        duckdb::EntryLookupInfo lookup(duckdb::CatalogType::TABLE_ENTRY, *catalog_name);
        auto entry = duckdb::Catalog::GetEntry(inner, lookup, duckdb::OnEntryNotFound::RETURN_NULL);
        std::optional<std::string> resolved;
        if (entry && entry->type == duckdb::CatalogType::TABLE_ENTRY) {
          duckdb::unique_ptr<duckdb::FunctionData> bind;
          auto const function =
            entry->Cast<duckdb::TableCatalogEntry>().GetScanFunction(inner, bind, lookup);
          if (lookup_connector(function, bind.get(), inner)) {
            resolved = op::scan::capture_iceberg_table_uuid(
              duckdb::BoundTableFunction(function), bind.get(), inner);
          }
        }
        if (resolved && *resolved == bound->table_uuid) { return {}; }
        // Another UUID is another table. No table under the name, or one that publishes no
        // UUID, is not known to be another table: its identity is unknown, and the text says so.
        if (resolved) {
          return "Table UUID mismatch: " + table_path + " was bound as table " + bound->table_uuid +
                 " and now resolves to table " + *resolved +
                 ", so its delete files would be read from another table";
        }
        return table_path + " was bound as table " + bound->table_uuid +
               ", and the delete lookup could not identify the table that name now resolves "
               "to, so its delete files cannot be tied to the bound table";
      };
    }
    auto result = op::scan::read_delete_inventory(
      context,
      table_path,
      snapshot_id,
      injection,
      bound ? std::string_view(bound->table_uuid) : std::string_view{},
      unconfirmed_table);
    auto const n_delete_files = result.equality_count;
    if (n_delete_files > 0) {
      if (!result.inventory) {
        return iceberg_decline(scan_reason::iceberg_equality_deletes,
                               "this iceberg table has " + std::to_string(n_delete_files) +
                                 " equality-delete file(s), but no inventory to plan them against");
      }
      if (auto decline = plan_equality_deletes(op, context, *sirius_ctx, *result.inventory)) {
        return decline;
      }
    }
    timer.stop();

    inventory = std::move(result.inventory);

    return std::nullopt;
  } catch (op::scan::inventory_query_error const& e) {
    if (e.missing_result) {
      return iceberg_decline(
        scan_reason::evidence_missing,
        "the iceberg delete probe returned no rows, so the table's delete files could not be "
        "inspected",
        scan_verdict::incomplete);
    }
    if (e.unconfirmed_table) {
      // The metadata was readable, but not shown to be the bound table's: the lookup reached
      // another table, or one it could not identify. what() says which.
      return iceberg_decline(
        scan_reason::evidence_missing, std::string(e.what()), scan_verdict::incomplete);
    }
    return iceberg_decline(scan_reason::evidence_missing,
                           "the iceberg delete probe could not read this table's metadata (" +
                             std::string(e.what()) +
                             "), so its delete files could not be inspected",
                           scan_verdict::incomplete);
  } catch (std::exception const& e) {
    SIRIUS_LOG_DEBUG("[sirius_plan_get] iceberg plan-time probe threw for '{}': {} — CPU fallback",
                     table_path,
                     e.what());
    return iceberg_decline(scan_reason::evidence_missing,
                           "an iceberg plan-time probe threw (" + std::string(e.what()) +
                             "), so the table's delete files and schema could not be inspected",
                           scan_verdict::incomplete);
  }
}

// Translate a vector of DuckDB expressions into Sirius AST nodes at the planner
// boundary. The source vector is drained; size and order are preserved, with a
// null slot wherever from_duckdb declines an unsupported shape (a fallback
// signal) — matching the prior bulk-translation null-skip semantics.
duckdb::vector<std::unique_ptr<sirius::ast::node>> translate_expressions(
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> exprs)
{
  duckdb::vector<std::unique_ptr<sirius::ast::node>> out;
  out.reserve(exprs.size());
  for (auto& e : exprs) {
    out.push_back(e ? sirius::ast::from_duckdb(*e) : nullptr);
  }
  return out;
}

// The scan's own filter evaluates on the decoded batch, before normalization, so a filtered column
// keeps its native carrier.
bool scan_filters_column(duckdb::LogicalGet const& op, std::size_t ids_position)
{
  if (op.table_filters.HasMultiColumnFilters()) { return true; }
  for (auto const& filter : op.table_filters) {
    if (filter.GetIndex() == ids_position) { return true; }
  }
  return false;
}

// The position in the scan's column ids that feeds output column @p output_idx, if any.
std::optional<std::size_t> scan_ids_position(duckdb::LogicalGet const& op,
                                             std::size_t output_idx,
                                             std::size_t ids_size)
{
  std::size_t ids_position = output_idx;
  if (!op.projection_ids.empty()) {
    if (output_idx >= op.projection_ids.size()) { return std::nullopt; }
    ids_position = op.projection_ids[output_idx];
  }
  if (ids_position >= ids_size) { return std::nullopt; }
  return ids_position;
}

void carry_as_dictionary(cudf::data_type& carrier,
                         std::size_t output_idx,
                         duckdb::ColumnIndex const& id)
{
  carrier = cudf::data_type{cudf::type_id::DICTIONARY32};
  SIRIUS_LOG_DEBUG("[sirius_plan_get] scan output {} (table column {}) carried as DICTIONARY32",
                   output_idx,
                   id.GetPrimaryIndex());
}

// An unpinned DuckDB-native scan carries an unfiltered string column as DICTIONARY32
// when its storage dictionary-encodes it (@p dictionary_encoded, by table column index): the reader
// then returns its codes and keys without gathering strings.
std::vector<cudf::data_type> source_dictionary_schema(
  duckdb::LogicalGet& op,
  const duckdb::vector<duckdb::ColumnIndex>& ids,
  std::unordered_set<std::size_t> const& dictionary_encoded)
{
  std::vector<cudf::data_type> result;
  result.reserve(op.types.size());
  bool changed = false;
  for (std::size_t output_idx = 0; output_idx < op.types.size(); output_idx++) {
    auto const native = sirius::get_cudf_type(sirius::from_duckdb(op.types[output_idx]));
    if (!native) { return {}; }
    result.push_back(*native);
    if (native->id() != cudf::type_id::STRING) { continue; }
    auto const ids_position = scan_ids_position(op, output_idx, ids.size());
    if (!ids_position || !ids[*ids_position].HasPrimaryIndex() ||
        ids[*ids_position].IsVirtualColumn() || scan_filters_column(op, *ids_position) ||
        !dictionary_encoded.contains(ids[*ids_position].GetPrimaryIndex())) {
      continue;
    }
    carry_as_dictionary(result.back(), output_idx, ids[*ids_position]);
    changed = true;
  }
  return changed ? result : std::vector<cudf::data_type>{};
}

// A DuckDB table column whose distinct-count estimate is at most this is a dictionary candidate.
// DuckDB picks dictionary segments for such columns; a split that stores one otherwise decodes to
// strings, the carrier's STRING form.
constexpr duckdb::idx_t native_dictionary_carrier_max_distinct = 1 << 16;

// The table columns among @p ids that a DuckDB-native scan's storage dictionary-encodes.
std::unordered_set<std::size_t> source_dictionary_columns(
  duckdb::ClientContext& context,
  duckdb::LogicalGet& op,
  const duckdb::vector<duckdb::ColumnIndex>& ids)
{
  std::unordered_set<std::size_t> result;
  if (op.function.GetName() != "seq_scan") { return result; }
  auto* bind = dynamic_cast<duckdb::TableScanBindData*>(op.bind_data.get());
  if (bind == nullptr || !bind->table.IsDuckTable()) { return result; }
  auto& table = bind->table.Cast<duckdb::DuckTableEntry>();
  for (auto const& id : ids) {
    if (!id.HasPrimaryIndex() || id.IsVirtualColumn()) { continue; }
    auto const primary = id.GetPrimaryIndex();
    if (primary >= op.returned_types.size() ||
        op.returned_types[primary].id() != duckdb::LogicalTypeId::VARCHAR) {
      continue;
    }
    auto const stats = table.GetStatistics(context, primary);
    if (!stats) { continue; }
    auto const distinct = stats->GetDistinctCount();
    if (distinct == 0 || distinct > native_dictionary_carrier_max_distinct) { continue; }
    // Keys bounded by every distinct value at the longest length; a column that may exceed the
    // carrier cap would have its dictionary built only for the scan to decode it.
    if (duckdb::StringStats::HasMaxStringLength(*stats) &&
        distinct * (duckdb::StringStats::MaxStringLength(*stats) + sizeof(cudf::size_type)) >
          sirius::dictionary_carrier_max_keys_bytes) {
      continue;
    }
    result.insert(primary);
  }
  return result;
}

std::vector<cudf::data_type> scan_physical_schema(duckdb::LogicalGet& op,
                                                  duckdb::SiriusContext* state,
                                                  bool compressed_materialization_on,
                                                  bool dictionary_carrier_on,
                                                  const duckdb::vector<duckdb::ColumnIndex>& ids,
                                                  sirius::scan_manager::pinned_entry const* entry)
{
  if (!state || (!compressed_materialization_on && !dictionary_carrier_on) || entry == nullptr) {
    return {};
  }

  // Install a narrow sidecar only when the pinned cache can serve this scan. Each target comes from
  // recorded stored-column metadata, so compressed and uncompressed chunks use the same path. A
  // chunk already at the target passes through; one stored narrower widens to the target. An
  // unpinned scan follows the native path, and a pinned-native column is not narrowed while
  // serving. A pin that cannot serve every requested column also takes the native disk-read path,
  // avoiding recurring range verification and downcasts.
  auto const projection = entry->cache_info.column_projection_for(ids, scan_source_names(op));
  if (projection.empty()) { return {}; }

  std::vector<cudf::data_type> result;
  result.reserve(op.types.size());
  bool changed = false;
  for (std::size_t output_idx = 0; output_idx < op.types.size(); output_idx++) {
    auto const logical = sirius::from_duckdb(op.types[output_idx]);
    auto const native  = sirius::get_cudf_type(logical);
    if (!native) { return {}; }
    result.push_back(*native);
    bool const dictionary_candidate =
      native->id() == cudf::type_id::STRING && dictionary_carrier_on;
    bool const numeric_candidate =
      compressed_materialization_on && sirius::is_narrowable_numeric_type(logical);
    if (!numeric_candidate && !dictionary_candidate) { continue; }

    auto const ids_position = scan_ids_position(op, output_idx, ids.size());
    if (!ids_position) { continue; }

    if (dictionary_candidate) {
      if (!scan_filters_column(op, *ids_position) &&
          sirius::scan_manager::pinned_column_dictionary_carriable(
            *entry, projection[*ids_position], sirius::dictionary_carrier_max_keys_bytes)) {
        carry_as_dictionary(result.back(), output_idx, ids[*ids_position]);
        changed = true;
      }
      continue;
    }

    auto const target = sirius::scan_manager::pinned_column_narrow_carrier(
      *entry, projection[*ids_position], *native);
    if (!target) { continue; }
    result.back() = *target;
    changed       = true;
  }
  return changed ? result : std::vector<cudf::data_type>{};
}

// Pushed-down filters bypass LogicalFilter, so validate the remaining predicate at plan
// time. The runtime translates again because it resolves references against
// batch-relative positions.
void reject_untranslatable_table_filter(duckdb::TableFilter const& filter,
                                        duckdb::LogicalType const& column_type,
                                        std::string const& column_name)
{
  if (duckdb::ExpressionFilter::IsOptionalFilter(filter)) { return; }
  auto column_ref = duckdb::make_uniq<duckdb::BoundReferenceExpression>(column_type, 0);
  auto expression = filter.ToExpression(*column_ref);
  if (sirius::ast::from_duckdb(*expression) == nullptr) {
    throw duckdb::NotImplementedException("Unsupported filter predicate on column '" + column_name +
                                          "' (falling back to CPU): " + expression->ToString());
  }
}

// True when the MVCC-blind disk-native read of @p table would not reproduce this
// transaction's view of it: rows the last checkpoint did not write (transaction-local
// appends, transient segments), rows it deleted that the image still carries, or
// in-memory update chains. Every physical column is walked, so a projection-free scan is
// covered too. Walks every row group, so call it only where a scan is about to be
// refused anyway (see #1160).
[[nodiscard]] bool diverges_from_checkpointed_image(duckdb::ClientContext& context,
                                                    duckdb::DuckTableEntry& table)
{
  auto& storage = table.GetStorage();
  if (duckdb::LocalStorage::Get(context, storage.GetAttached()).GetStorage(storage)) {
    return true;
  }
  std::vector<duckdb::storage_t> all_columns(storage.ColumnCount());
  std::iota(all_columns.begin(), all_columns.end(), static_cast<duckdb::storage_t>(0));
  if (sirius::op::scan::any_uncheckpointed_appends(storage, all_columns)) { return true; }
  auto& transaction = duckdb::DuckTransaction::Get(context, table.ParentCatalog());
  return sirius::op::scan::check_native_read_mvcc_state(
           storage, all_columns, duckdb::TransactionData(transaction)) !=
         sirius::op::scan::native_read_mvcc_state::exact;
}


//! A scan of one join side's table, built the way DuckDB builds a base-table scan
//! (`GetScanFunction` mints the same bind data its binder would) rather than bound from SQL.
//! The vector join's LogicalGet has no children -- it is a table function, and a table-in-out
//! surface is a separate piece of work -- so a fed side's input is constructed here instead.
//! The vector column is projected first, which is why both the fold and materialize can index
//! it as column 0 without a name lookup.
/// @param extra_column  Appended after the emitted columns when non-empty. Used for the
///                      corpus's cluster ids, which the fold reads but the join never emits --
///                      putting it last is what keeps materialize's column positions unchanged.
/// @param trailing_columns  Appended after that: a self-join's probe output columns the corpus
///                      does not emit, read from the corpus scan's batches.
/// @param with_rowid    Appended last: each row's table position (rowid).
duckdb::unique_ptr<sirius::op::sirius_physical_operator> make_side_scan(
  duckdb::ClientContext& context,
  const sirius::vss::vector_join_side& side,
  const std::string& extra_column                  = {},
  const std::vector<std::string>& trailing_columns = {},
  bool with_rowid                                  = false)
{
  auto& entry_base =
    duckdb::Catalog::GetEntry(context,
                              duckdb::CatalogType::TABLE_ENTRY,
                              duckdb::QualifiedName(duckdb::Identifier(side.catalog),
                                                    duckdb::Identifier(side.schema),
                                                    duckdb::Identifier(side.table)));
  auto& table_entry = entry_base.Cast<duckdb::DuckTableEntry>();

  auto const& columns = table_entry.GetColumns();
  auto const names    = columns.GetColumnNames();
  auto const types    = columns.GetColumnTypes();

  auto const it = std::find(names.begin(), names.end(), side.column);
  if (it == names.end()) {
    throw duckdb::InternalException("sirius_knn_join: vector column '" + side.column +
                                    "' vanished between bind and plan");
  }
  auto const vec_idx = static_cast<duckdb::idx_t>(std::distance(names.begin(), it));

  duckdb::unique_ptr<duckdb::FunctionData> bind_data;
  auto scan_function = table_entry.GetScanFunction(context, bind_data);

  // Vector column first, then the columns the join emits. Materialize reads those in this same
  // batch order, so they have to travel in the batches the fold numbered -- not be re-read from
  // the table afterwards.
  duckdb::vector<duckdb::ColumnIndex> column_ids;
  column_ids.emplace_back(vec_idx);
  duckdb::vector<duckdb::LogicalType> projected_types;
  projected_types.push_back(types[vec_idx]);
  for (auto const& out_col : side.output_columns) {
    auto const out_it = std::find(names.begin(), names.end(), out_col);
    if (out_it == names.end()) {
      throw duckdb::InternalException("sirius_knn_join: output column '" + out_col +
                                      "' vanished between bind and plan");
    }
    auto const idx = static_cast<duckdb::idx_t>(std::distance(names.begin(), out_it));
    column_ids.emplace_back(idx);
    projected_types.push_back(types[idx]);
  }
  if (!extra_column.empty()) {
    auto const extra_it = std::find(names.begin(), names.end(), extra_column);
    if (extra_it == names.end()) {
      throw duckdb::InternalException("sirius_knn_join: cluster column '" + extra_column +
                                      "' vanished between bind and plan");
    }
    auto const extra_idx = static_cast<duckdb::idx_t>(std::distance(names.begin(), extra_it));
    column_ids.emplace_back(extra_idx);
    projected_types.push_back(types[extra_idx]);
  }
  for (auto const& col : trailing_columns) {
    auto const trailing_it = std::find(names.begin(), names.end(), col);
    if (trailing_it == names.end()) {
      throw duckdb::InternalException("sirius_knn_join: output column '" + col +
                                      "' vanished between bind and plan");
    }
    auto const idx = static_cast<duckdb::idx_t>(std::distance(names.begin(), trailing_it));
    column_ids.emplace_back(idx);
    projected_types.push_back(types[idx]);
  }
  if (with_rowid) {
    column_ids.emplace_back(duckdb::COLUMN_IDENTIFIER_ROW_ID);
    projected_types.push_back(duckdb::LogicalType::ROW_TYPE);
  }

  auto const projected_output_count = projected_types.size();
  auto scan                         = duckdb::make_uniq<sirius::op::sirius_physical_table_scan>(
    sirius::from_duckdb_vec(projected_types),
    duckdb::BoundTableFunction(scan_function),
    std::move(bind_data),
    sirius::from_duckdb_vec(types),
    std::move(column_ids),
    duckdb::vector<std::size_t>{},
    names,
    /*table_filters=*/nullptr,
    table_entry.GetStorage().GetTotalRows(),
    duckdb::ExtraOperatorInfo{},
    duckdb::vector<duckdb::Value>{},
    table_entry.GetVirtualColumns(),
    projected_output_count,
    projected_types);
  return scan;
}

// Bytes per scan batch for a corpus cut into `n_ranges` cluster-id ranges as it is scanned, or 0
// to keep the session's batch size. Each batch leaves one slice per range, parked until its range's
// merge after the scan, and each slice is spilled and restored on its own, at a cost per slice that
// dominates when slices are small. So a batch takes the whole number of row groups (`group_rows`
// rows each) nearest to slices of `slice_bytes` of stored rows (`stored_row_bytes` each), within:
// - kMaxIngestScanGroups row groups;
// - half of what one list column holds (2^31 child values) in rows; past 8,738 values per row that
//   is under one row group, which the scan still reads whole, as it does without this rule;
// - a task peak of `peak_ratio` times the batch's decoded bytes (`scanned_row_bytes` a row) under a
//   sixth of the device (`device_bytes`, 0 if unknown), so that several tasks run at once.
// The bytes returned sit half a row group above the count, as the scan packs whole row groups.
constexpr std::uint64_t kMaxIngestScanGroups = 3;

std::uint64_t ingest_scan_batch_bytes(std::uint64_t slice_bytes,
                                      std::uint64_t n_ranges,
                                      std::uint64_t stored_row_bytes,
                                      std::uint64_t scanned_row_bytes,
                                      std::uint64_t dim,
                                      std::uint64_t group_rows,
                                      std::uint64_t peak_ratio,
                                      std::uint64_t session_bytes,
                                      std::uint64_t device_bytes)
{
  if (slice_bytes == 0 || n_ranges <= 1 || stored_row_bytes == 0 || dim == 0 || group_rows == 0 ||
      scanned_row_bytes == 0 || peak_ratio == 0) {
    return 0;
  }
  auto const rows = static_cast<double>(slice_bytes) / static_cast<double>(stored_row_bytes) *
                    static_cast<double>(n_ranges);
  auto groups = static_cast<std::uint64_t>(std::llround(
    std::min(rows / static_cast<double>(group_rows), double(kMaxIngestScanGroups + 1))));
  auto const group_bytes = group_rows * scanned_row_bytes;
  groups = std::min({groups,
                     kMaxIngestScanGroups,
                     (std::uint64_t{1} << 31) / dim / 2 / group_rows});
  if (device_bytes > 0) { groups = std::min(groups, device_bytes / 6 / peak_ratio / group_bytes); }
  if (groups <= 1 || groups * group_bytes <= session_bytes) { return 0; }
  return groups * group_bytes + group_bytes / 2;
}

// SIRIUS_VSS_INGEST_SLICE_BYTES: the slice size ingest_scan_batch_bytes() aims for, in bytes; 0
// keeps the session's scan batch size.
std::uint64_t ingest_slice_bytes()
{
  constexpr std::uint64_t fallback = std::uint64_t{8} << 20;
  auto const* v = std::getenv("SIRIUS_VSS_INGEST_SLICE_BYTES");
  if (v == nullptr || *v == '\0') { return fallback; }
  std::uint64_t parsed = 0;
  auto const* end      = v + std::strlen(v);
  auto const [last, ec] = std::from_chars(v, end, parsed);
  if (ec != std::errc{} || last != end) {
    throw duckdb::InvalidInputException(
      "SIRIUS_VSS_INGEST_SLICE_BYTES must be a whole number of bytes, got '%s'", v);
  }
  return parsed;
}

}  // namespace

duckdb::unique_ptr<duckdb::TableFilterSet> create_table_filter_set(
  duckdb::TableFilterSet& table_filters, const duckdb::vector<duckdb::ColumnIndex>& column_ids)
{
  // V2 filter indexes already address column_ids, including multi-column references.
  auto table_filter_set = table_filters.Copy();
  for (auto const& entry : *table_filter_set) {
    if (entry.GetIndex().GetIndex() >= column_ids.size()) {
      throw duckdb::InternalException("Table filter index is outside scan columns");
    }
  }

  return table_filter_set;
}

op::scan::pre_capture_result registered_iceberg_decline_reason(duckdb::LogicalGet& op,
                                                               duckdb::ClientContext& context,
                                                               scan_contract_provenance& provenance)
{
  op::scan::pre_capture_result result;
  result.decline = iceberg_gpu_scan_decline_reason(op,
                                                   context,
                                                   result.cost.delete_preparation_time_us,
                                                   result.inventory,
                                                   result.row_lineage,
                                                   provenance.injections.iceberg_discovery);
  return result;
}

duckdb::unique_ptr<sirius::op::sirius_physical_operator>
sirius_physical_plan_generator::create_streaming_source_plan(duckdb::LogicalGet& op)
{
  auto const* bind = dynamic_cast<sirius::exec::stream_source_bind_data const*>(op.bind_data.get());
  if (bind == nullptr) {
    throw duckdb::InternalException("sirius_stream_source is missing its stream bind data");
  }

  auto catalog        = sirius::exec::catalog_for(context);
  auto const& binding = catalog->get(bind->stream_id);

  // Projection pushdown is off; a narrowed column list here would disagree with the binder.
  auto column_ids = op.GetColumnIds();
  if (column_ids.size() != binding.types.size()) {
    throw duckdb::NotImplementedException(
      "sirius_stream_source: column projection into a stream read is not supported (stream "
      "declares %llu columns, plan requests %llu)",
      static_cast<unsigned long long>(binding.types.size()),
      static_cast<unsigned long long>(column_ids.size()));
  }

  auto view = std::make_shared<sirius::op::scan::bound_read_view const>(
    sirius::op::scan::capture_bound_read_view(op, context));
  sirius::op::scan::column_requirements columns;
  columns.column_ids = op.GetColumnIds();
  sirius::op::scan::materializer_contract_identity materializer{
    sirius::op::scan::materializer_kind::stream, "sirius.stream.v1"};
  auto const contract_id =
    sirius::op::scan::allocate_scan_contract(*read_views,
                                             contract_provenance.window_id,
                                             contract_provenance.finalize_generation,
                                             next_scan_node_id++,
                                             std::move(view),
                                             std::move(columns),
                                             {},
                                             std::move(materializer),
                                             op.returned_types,
                                             op.table_index.index);
  sirius::op::scan::certification_result stream_result;
  stream_result.verdict = sirius::op::scan::eligibility_verdict::supported;
  read_views->record_verdict(contract_id, stream_result);
  auto source =
    duckdb::make_uniq<sirius::op::sirius_physical_streaming_source>(binding.types,
                                                                    op.EstimateCardinality(context),
                                                                    binding.repository,
                                                                    binding.expected_senders,
                                                                    read_views,
                                                                    contract_id);

  // GPU admission sizes the stream from the declared count; the cardinality above is one row
  // for a stream that declared none.
  source->set_declared_rows(binding.estimated_rows);

  // Plan owns op; catalog.built back-pointer for session registration.
  catalog->set_built(bind->stream_id, source.get());
  return source;
}

duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> extract_unpushed_scan_filters(
  duckdb::LogicalGet const& op, duckdb::TableFilterSet& table_filters)
{
  if (!op.function.supports_pushdown_type) { return {}; }
  auto const& column_ids     = op.GetColumnIds();
  auto const& projection_ids = op.projection_ids;
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> select_list;
  duckdb::unordered_set<std::size_t> to_remove;
  for (auto& entry : table_filters) {
    auto column_id = column_ids[entry.GetIndex()].GetPrimaryIndex();
    auto& type     = op.returned_types[column_id];

    // If the table function doesn't support pushdown for this column type,
    // create a separate filter operator for it
    if (!op.function.supports_pushdown_type(*op.bind_data, column_id)) {
      auto const pos = std::find(projection_ids.begin(), projection_ids.end(), entry.GetIndex());
      if (!projection_ids.empty() && pos == projection_ids.end()) {
        throw duckdb::InternalException("Filter column is missing from the scan projection");
      }
      std::size_t column_id_filter = projection_ids.empty()
                                       ? entry.GetIndex().GetIndex()
                                       : static_cast<std::size_t>(pos - projection_ids.begin());
      auto column = duckdb::make_uniq<duckdb::BoundReferenceExpression>(type, column_id_filter);
      select_list.push_back(entry.Filter().ToExpression(*column));
      to_remove.insert(entry.GetIndex());
    }
  }
  for (auto& col : to_remove) {
    table_filters.RemoveFilterByColumnIndex(duckdb::ProjectionIndex(col));
  }
  return select_list;
}

duckdb::unique_ptr<sirius::op::sirius_physical_operator>
sirius_physical_plan_generator::create_plan(duckdb::LogicalGet& op)
{
  // sirius_knn_join produces its join result from two pinned tables, so it gets its own leaf
  // builder rather than being routed through the scan path.
  if (op.function.GetName() == "sirius_knn_join" ||
      op.function.GetName() == "sirius_knn_join_rel") {
    return create_plan_knn_join(op);
  }

  if (op.has_pushed_projection) {
    throw duckdb::NotImplementedException(
      "Expressions pushed into a scan are not supported in Sirius");
  }
  auto column_ids = op.GetColumnIds();
  for (auto const& column : column_ids) {
    if (column.IsPushdownExtract()) {
      throw duckdb::NotImplementedException(
        "Nested field extraction pushed into a scan is not supported in Sirius");
    }
  }

  auto const lookup  = lookup_connector_classified(op, context);
  auto const* source = lookup.entry;
  if (!source) {
    if (read_views->record_declined_lookup(op, lookup.decline)) {
      auto state = context.registered_state
                     ? context.registered_state->Get<duckdb::SiriusContext>("sirius_state")
                     : nullptr;
      if (state) {
        sirius::op::scan::eligibility_certificate refusal;
        auto const& record = read_views->declined_lookups().at(op.table_index.index);
        refusal.verdict    = record.verdict;
        refusal.reason     = record.reason;
        state->record_scan_certification(refusal);
        state->record_semantic_decline(refusal.reason);
      }
    }
    throw duckdb::NotImplementedException(
      "Table function '%s' is not supported in Sirius (unverified callbacks, overload or bind "
      "data)",
      op.function.GetName().GetIdentifierName());
  }

  // An iceberg table's data files are parquet, and `iceberg_scan` binds them into the same
  // MultiFileBindData `read_parquet` uses, so the parquet ingestible reads them as-is; the
  // iceberg ingestible then applies positional deletes, deletion vectors and planned equality
  // deletes to each decoded batch. Reading a table whose deletes could not be planned as plain
  // parquet would silently return rows the table logically deleted — so refuse here, where
  // NotImplementedException is the established CPU-fallback signal.
  //
  // The pre-capture check retains today's order, before residency and view capture.
  // A marked scan is recorded in L0; S1.4 makes that a two-pass operation.
  auto pre_capture    = source->decline_reason
                          ? source->decline_reason(op, context, contract_provenance)
                          : sirius::op::scan::pre_capture_result{};
  auto marked_decline = std::move(pre_capture.decline);
  if (marked_decline && !contract_provenance.first_pre_decline) {
    contract_provenance.first_pre_decline = std::pair{marked_decline->reason, marked_decline->text};
  }

  auto sirius_state = context.registered_state
                        ? context.registered_state->Get<duckdb::SiriusContext>("sirius_state")
                        : nullptr;

  // Resolved once for this plan against the connection being planned for, so the parquet
  // identity probe and the residency gate below cannot disagree about which carriers are on.
  bool const compressed_materialization_on = duckdb::compressed_materialization_enabled(context);
  bool const dictionary_carrier_on         = duckdb::dictionary_carrier_enabled(context);

  // One pinned-entry probe per scan: the compressed-materialization residency gate and
  // the seq_scan MVCC cache-or-CPU guard below share the result. The parquet identity
  // feeds only the gate, so its file resolution runs only when a carrier setting is on.
  // Both probes are OWNING: the shared_ptr holds the entry alive across the guards below, so a
  // concurrent UNPIN on another connection cannot invalidate it mid-check. `pinned` is the
  // shared raw view over whichever probe matched.
  std::shared_ptr<sirius::scan_manager::pinned_entry const> pinned_owner;
  sirius::scan_manager::pinned_entry const* pinned = nullptr;
  bool serves_insert_deltas                        = false;
  if (!marked_decline && sirius_state && op.function.GetName() == "seq_scan") {
    auto* bind = dynamic_cast<duckdb::TableScanBindData*>(op.bind_data.get());
    if (bind != nullptr && bind->table.IsDuckTable()) {
      auto& table        = bind->table.Cast<duckdb::DuckTableEntry>();
      auto& scan_manager = sirius_state->get_scan_manager();
      auto const catalog = table.ParentCatalog().GetName().GetIdentifierName();
      auto const& schema = table.ParentSchema().name.GetIdentifierName();
      sirius::duckdb_table_identity const identity{table.oid,
                                                   table.GetStorage().GetRowGroupCollection()};
      pinned_owner = scan_manager.find_pinned_entry_for_duckdb_table(
        catalog, schema, table.name.GetIdentifierName(), identity, &column_ids, &op.returned_types);
      pinned = pinned_owner.get();
      // A same-name pin for an older table cannot serve this scan, and the disk-native
      // read behind it is MVCC-blind, so it may still hold the dropped table's image or
      // this table's deleted rows.
      if (pinned == nullptr) {
        auto const superseded = scan_manager.pinned_entry_name_for_superseded_duckdb_table(
          catalog, schema, table.name.GetIdentifierName(), identity);
        if (superseded && diverges_from_checkpointed_image(context, table)) {
          throw duckdb::NotImplementedException(
            "duckdb-native scan: table '%s' was dropped and recreated (or altered) after "
            "pin_table, so pinned entry '%s' holds a different table, and this table has "
            "diverged from its last-checkpointed image, which is all the disk-native read "
            "sees. Run CHECKPOINT, or CALL unpin_table('%s') and pin_table again",
            table.name,
            *superseded,
            *superseded);
        }
      }
      // Rows beyond the pinned prefix serve as insert-delta splits, decoded fresh at native
      // width. A narrow sidecar over them would pay per-batch exact-range verification and, on
      // an out-of-range inserted value, fail the query over to the CPU fallback — so the
      // residency gate below installs no narrow targets for a delta-serving scan. Entry chunks
      // and their storage metadata are untouched by deltas. See issue ticket #1311.
      if (pinned != nullptr && pinned->mvcc != nullptr &&
          static_cast<std::size_t>(table.GetStorage().GetTotalRows()) > pinned->mvcc->n_cache()) {
        serves_insert_deltas = true;
      }
    }
  } else if (!marked_decline && sirius_state &&
             (compressed_materialization_on || dictionary_carrier_on)) {
    auto const files = resolve_parquet_scan_file_paths(
      op.function.GetName().GetIdentifierName(), op.bind_data.get(), op.parameters);
    if (!files.empty()) {
      pinned_owner = sirius_state->get_scan_manager().find_pinned_entry_for_parquet_files(files);
      pinned       = pinned_owner.get();
    }
  }

  auto physical_types            = scan_physical_schema(op,
                                             sirius_state.get(),
                                             compressed_materialization_on,
                                             dictionary_carrier_on,
                                             column_ids,
                                             serves_insert_deltas ? nullptr : pinned);
  bool source_dictionary_sidecar = false;
  if (physical_types.empty() && pinned == nullptr && !marked_decline && sirius_state &&
      dictionary_carrier_on) {
    auto const eligible = source_dictionary_columns(context, op, column_ids);
    if (!eligible.empty()) {
      physical_types            = source_dictionary_schema(op, column_ids, eligible);
      source_dictionary_sidecar = !physical_types.empty();
    }
  }

  if (!op.children.empty()) {
    throw duckdb::NotImplementedException("Table Input Output functions are not supported yet");
  }

  if (!op.projected_input.empty()) {
    throw duckdb::InternalException(
      "LogicalGet::project_input can only be set for table-in-out functions");
  }

  // STREAMING_SOURCE leaf: fragment-declared repo + senders, not a file scan.
  if (op.function.GetName() == sirius::exec::kStreamSourceFunctionName) {
    return create_streaming_source_plan(op);
  }

  // Plan-time probe for the duckdb-native seq_scan path: strings at/over
  // StringUncompressed::GetStringBlockLimit (a per-value limit) live in overflow
  // blocks the GPU string decoder cannot resolve. Refuse HERE, where the throw still
  // becomes a clean CPU fallback — the walker's refusal at pipeline conversion
  // surfaces as a mid-query error with none. Conservative for DICT_FSST, which
  // inlines strings up to 16 KiB (see prepare_duckdb_native_walk).
  if (op.function.GetName() == "seq_scan" && op.bind_data) {
    auto* table_scan_bind = dynamic_cast<duckdb::TableScanBindData*>(op.bind_data.get());
    if (table_scan_bind != nullptr && table_scan_bind->table.IsDuckTable()) {
      auto& table   = table_scan_bind->table.Cast<duckdb::DuckTableEntry>();
      auto& storage = table.GetStorage();
      auto const block_size =
        storage.GetAttached().GetStorageManager().GetBlockManager().GetBlockSize();
      auto const overflow_limit = duckdb::StringUncompressed::GetStringBlockLimit(block_size);
      for (auto const& col_idx : column_ids) {
        if (!col_idx.HasPrimaryIndex() || col_idx.IsRowIdColumn() || col_idx.IsVirtualColumn() ||
            col_idx.IsEmptyColumn()) {
          continue;
        }
        auto const primary = col_idx.GetPrimaryIndex();
        if (primary >= op.returned_types.size() ||
            op.returned_types[primary].id() != duckdb::LogicalTypeId::VARCHAR) {
          continue;
        }
        auto stats = table.GetStatistics(context, primary);
        if (!stats || !duckdb::StringStats::HasMaxStringLength(*stats) ||
            duckdb::StringStats::MaxStringLength(*stats) >= overflow_limit) {
          auto text = duckdb::Exception::ConstructMessage(
            "duckdb-native scan: varchar column %llu may contain strings at/over the "
            "overflow-block limit (%llu bytes); overflow strings are not GPU-decodable",
            static_cast<unsigned long long>(primary),
            static_cast<unsigned long long>(overflow_limit));
          marked_decline = pre_decline{
            scan_verdict::unsupported, scan_reason::native_varchar_overflow, std::move(text)};
          if (!contract_provenance.first_pre_decline) {
            contract_provenance.first_pre_decline =
              std::pair{marked_decline->reason, marked_decline->text};
          }
          break;
        }
      }

      // Sentinel columns (rowid/virtual/empty/field) have no storage backing,
      // which makes a pin unservable for this scan.
      bool has_unservable_column = false;
      for (auto const& col_idx : column_ids) {
        if (!col_idx.HasPrimaryIndex() || col_idx.IsRowIdColumn() || col_idx.IsVirtualColumn() ||
            col_idx.IsEmptyColumn()) {
          has_unservable_column = true;
          break;
        }
      }

      // Plan and serve must judge recorded types against the scan's the same way. Treat a
      // mismatched pin as unpinned so the fresh disk path remains available.
      if (pinned != nullptr && pinned->mvcc != nullptr &&
          sirius::scan_manager::pinned_native_types_match_columns(
            *pinned, column_ids, op.returned_types)) {
        // Cache-or-CPU guards: while this table is MVCC-pinned, a GPU plan
        // either serves exactly from the pinned cache (DELETE keep-masks) or is
        // refused HERE, where the throw still becomes a clean CPU fallback. The
        // disk-native path is MVCC-blind, and the pin's checkpoint suppression
        // makes its snapshot increasingly stale — so scans the pin cannot serve
        // never fall through to it.

        // (a) snapshot-too-old: this transaction opened before the pin, so
        // the cache's base image is from its future.
        auto const start_time =
          duckdb::DuckTransaction::Get(context, table.ParentCatalog()).start_time;
        if (start_time < pinned->mvcc->v_base) {
          throw duckdb::NotImplementedException(
            "duckdb-native scan: transaction snapshot (%llu) predates the pinned cache "
            "snapshot (%llu) for table '%s'",
            static_cast<unsigned long long>(start_time),
            static_cast<unsigned long long>(pinned->mvcc->v_base),
            table.name.GetIdentifierName());
        }
        // (b) transaction-local appends: rows in this transaction's
        // LocalStorage live outside the table's segment trees, so neither the
        // cache nor the insert delta can serve them. Committed rows beyond
        // the pinned prefix are served by the prepare-time insert-delta job,
        // masked to this snapshot's visibility.
        if (duckdb::LocalStorage::Get(context, storage.GetAttached()).GetStorage(storage)) {
          throw duckdb::NotImplementedException(
            "duckdb-native scan: table '%s' has uncommitted appends in this transaction; "
            "transaction-local inserts are not served from the cache",
            table.name.GetIdentifierName());
        }
        bool pin_serves = !has_unservable_column;
        if (pin_serves && !column_ids.empty()) {
          pin_serves = !pinned->cache_info.column_projection_for(column_ids).empty();
        }
        if (!pin_serves) {
          // (d) column-mismatch: the scan would fall through to the MVCC-blind
          // disk-native read, so it always declines. The disabled clean-table
          // relaxation below lets a table that provably matches its
          // last-checkpointed image fall through instead (#1160).
          throw duckdb::NotImplementedException(
            "duckdb-native scan: table '%s' is MVCC-pinned and the pin cannot serve the "
            "requested columns",
            table.name.GetIdentifierName());
        }
        // Every guard passed, so the pinned entry serves this scan.
#if 0
        // Disabled — these guards walk every row group of the table at plan
        // time, per query. With this block off, (d) above has no clean-table
        // relaxation. The update-chain branch is redundant because UPDATE
        // statements on pinned tables are rejected before execution; direct
        // UPDATE serving remains out of scope here (#1162).
        auto const n_cache = pinned->mvcc->n_cache();
        std::vector<duckdb::storage_t> projected;
        for (auto const& col_idx : column_ids) {
          if (col_idx.HasPrimaryIndex() && !col_idx.IsRowIdColumn() &&
              !col_idx.IsVirtualColumn() && !col_idx.IsEmptyColumn()) {
            projected.push_back(col_idx.GetPrimaryIndex());
          }
        }
        if (!pin_serves) {
          // (d) column-mismatch: the scan falls through to the disk-native
          // read, so it must pass the same exactness check as an unpinned
          // scan. Guards (a)/(b) already excluded post-pin inserts and
          // transaction-local appends.
          auto& txn = duckdb::DuckTransaction::Get(context, table.ParentCatalog());
          if (sirius::op::scan::check_native_read_mvcc_state(
                storage, projected, duckdb::TransactionData(txn)) !=
              sirius::op::scan::native_read_mvcc_state::exact) {
            throw duckdb::NotImplementedException(
              "duckdb-native scan: table '%s' is MVCC-pinned, the pin cannot serve the "
              "requested columns, and the table has diverged from its last-checkpointed "
              "image",
              table.name.GetIdentifierName());
          }
        } else if (sirius::op::scan::any_update_chains(storage, projected, n_cache)) {
          // (c) update-present on a column the cache would serve: update
          // chains version values in place, invisibly to the DELETE
          // keep-masks — the cached values would be stale.
          throw duckdb::NotImplementedException(
            "duckdb-native scan: table '%s' has in-memory update chains on a scanned "
            "column; updated values are not served from the cache",
            table.name.GetIdentifierName());
        }
#endif
      }
#if 0
      // Disabled — plan-time MVCC guards for duckdb-native scans of unpinned
      // tables: the exactness walk touches every row group of the table, per
      // query; #1160 tracks running it from the scan manager at execution
      // time instead. With this block off, the disk-native read of an
      // unpinned table is MVCC-blind (#1143): uncheckpointed deletes and
      // update chains are served silently, and committed-but-uncheckpointed
      // inserts fail loudly at execution.
      if (pinned == nullptr || pinned->mvcc == nullptr) {
        // No MVCC-pinned cache for this table: the plan is the disk-native
        // read, which applies no visibility filtering — refuse any state it
        // would misread HERE, where the throw still becomes a clean CPU
        // fallback. Residual race: a row committing between this check and
        // the scan's metadata capture is read unmasked; the prepare-time
        // keep-masks planned in #1143 close it.
        std::vector<duckdb::storage_t> projected;
        for (auto const& col_idx : column_ids) {
          if (col_idx.HasPrimaryIndex() && !col_idx.IsRowIdColumn() &&
              !col_idx.IsVirtualColumn() && !col_idx.IsEmptyColumn()) {
            projected.push_back(col_idx.GetPrimaryIndex());
          }
        }
        if (duckdb::LocalStorage::Get(context, storage.GetAttached()).GetStorage(storage)) {
          throw duckdb::NotImplementedException(
            "duckdb-native scan: table '%s' has uncommitted appends in this transaction; "
            "the disk-native read cannot see transaction-local rows",
            table.name.GetIdentifierName());
        }
        auto& txn = duckdb::DuckTransaction::Get(context, table.ParentCatalog());
        switch (sirius::op::scan::check_native_read_mvcc_state(
          storage, projected, duckdb::TransactionData(txn))) {
          case sirius::op::scan::native_read_mvcc_state::has_update_chains:
            throw duckdb::NotImplementedException(
              "duckdb-native scan: table '%s' has in-memory update chains on a scanned "
              "column; the disk-native read would return stale values",
              table.name.GetIdentifierName());
          case sirius::op::scan::native_read_mvcc_state::has_invisible_rows:
            throw duckdb::NotImplementedException(
              "duckdb-native scan: table '%s' has rows not visible to this transaction "
              "(uncheckpointed deletes or in-flight inserts); the disk-native read is "
              "MVCC-blind",
              table.name.GetIdentifierName());
          case sirius::op::scan::native_read_mvcc_state::exact: break;
        }
      }
#endif
    }
  }

  duckdb::unique_ptr<duckdb::TableFilterSet> table_filters;
  if (op.table_filters.HasFilters() || op.table_filters.HasMultiColumnFilters()) {
    table_filters = create_table_filter_set(op.table_filters, column_ids);
    // Predicates pushed into table_filters bypass the LogicalFilter guard —
    // reject nested columns here too (e.g. `WHERE items IS NULL`).
    for (auto const& entry : *table_filters) {
      auto const column_id      = column_ids[entry.GetIndex()].GetPrimaryIndex();
      auto const virtual_column = op.virtual_columns.find(column_id);
      if (virtual_column != op.virtual_columns.end()) {
        reject_nested_column_type(virtual_column->second.type,
                                  virtual_column->second.name.GetIdentifierName(),
                                  "a filter predicate");
        reject_untranslatable_table_filter(entry.Filter(),
                                           virtual_column->second.type,
                                           virtual_column->second.name.GetIdentifierName());
      } else if (column_id < op.returned_types.size()) {
        auto const column_name = column_id < op.names.size()
                                   ? op.names[column_id].GetIdentifierName()
                                   : std::to_string(column_id);
        reject_nested_column_type(op.returned_types[column_id], column_name, "a filter predicate");
        reject_untranslatable_table_filter(
          entry.Filter(), op.returned_types[column_id], column_name);
      }
    }
  }

  if (table_filters) {
    auto const* multi_file = dynamic_cast<duckdb::MultiFileBindData const*>(op.bind_data.get());
    for (auto const& filter : table_filters->GetMultiColumnFilters()) {
      auto const& expression =
        duckdb::ExpressionFilter::GetExpressionFilter(*filter, "scan planning");
      for (auto index : expression.column_indexes) {
        if (index.GetIndex() >= column_ids.size()) {
          throw duckdb::InternalException("Multi-column filter index is outside scan columns");
        }
        auto const primary = column_ids[index].GetPrimaryIndex();
        if (!duckdb::ExpressionFilter::IsOptionalFilter(expression)) {
          if (multi_file) {
            for (auto const& partition : multi_file->reader_bind.hive_partitioning_indexes) {
              if (partition.index == primary) {
                throw duckdb::NotImplementedException(
                  "Multi-column scan predicates on Hive partition columns are not supported in "
                  "Sirius");
              }
            }
          }
        }
        if (primary < op.returned_types.size()) {
          auto const column_name = primary < op.names.size() ? op.names[primary].GetIdentifierName()
                                                             : std::to_string(primary);
          reject_nested_column_type(op.returned_types[primary], column_name, "a filter predicate");
        }
      }
      if (!duckdb::ExpressionFilter::IsOptionalFilter(expression) &&
          sirius::ast::from_duckdb(*expression.expr) == nullptr) {
        throw duckdb::NotImplementedException(
          "Unsupported multi-column scan predicate (falling back to CPU): %s",
          expression.expr->ToString());
      }
    }
  }

  if (op.function.dependency) { op.function.dependency(dependencies, op.bind_data.get()); }

  duckdb::unique_ptr<sirius::op::sirius_physical_operator> filter;
  auto& projection_ids = op.projection_ids;

  // With FILTER_PUSHDOWN enabled, filters from WHERE clauses are pushed into table_filters.
  // Since we don't pass filters to the DuckDB table function (they're applied by Sirius),
  // we need to ensure all filter columns are included in BOTH column_ids and projection_ids.
  // Empty projection_ids means all column_ids are already read and emitted.
  // Do not turn that into an explicit projection containing only filter columns.

  // Save the original types before we modify projection_ids, because modifying projection_ids
  // might affect the types when we call ResolveOperatorTypes()
  duckdb::vector<duckdb::LogicalType> original_types = op.types;
  auto const projected_output_count                  = original_types.size();

  if (table_filters && !projection_ids.empty()) {
    auto include_column = [&](duckdb::ProjectionIndex index) {
      if (index.GetIndex() >= column_ids.size()) {
        throw duckdb::InternalException("Table filter index is outside scan columns");
      }
      if (std::find(projection_ids.begin(), projection_ids.end(), index) == projection_ids.end()) {
        projection_ids.push_back(index);
      }
    };
    for (auto const& entry : *table_filters) {
      include_column(entry.GetIndex());
    }
    for (auto const& filter : table_filters->GetMultiColumnFilters()) {
      auto const& expr_filter =
        duckdb::ExpressionFilter::GetExpressionFilter(*filter, "scan projection");
      for (auto const index : expr_filter.column_indexes) {
        include_column(index);
      }
    }
  }

  // Handle cases where table function doesn't support pushdown for specific column types
  if (table_filters && op.function.supports_pushdown_type) {
    auto select_list = extract_unpushed_scan_filters(op, *table_filters);

    if (!select_list.empty()) {
      duckdb::vector<duckdb::LogicalType> filter_types;
      for (auto& c : projection_ids) {
        auto column_id = column_ids[c].GetPrimaryIndex();
        filter_types.push_back(op.returned_types[column_id]);
      }
      // sirius_physical_filter owns a single expression; AND-merge predicates when there are many.
      duckdb::unique_ptr<duckdb::Expression> combined;
      if (select_list.size() > 1) {
        auto conjunction = duckdb::make_uniq<duckdb::BoundConjunctionExpression>(
          duckdb::ExpressionType::CONJUNCTION_AND);
        for (auto& expr : select_list) {
          conjunction->GetChildrenMutable().push_back(std::move(expr));
        }
        combined = std::move(conjunction);
      } else {
        combined = std::move(select_list[0]);
      }
      auto unpushed =
        duckdb::make_uniq<sirius::op::sirius_physical_filter>(sirius::from_duckdb_vec(filter_types),
                                                              sirius::ast::from_duckdb(*combined),
                                                              op.estimated_cardinality);
      // These are table filters of the scan, which DuckDB runs in an order of its own.
      unpushed->is_filter_set = true;
      filter                  = std::move(unpushed);
    }
  }
  op.ResolveOperatorTypes();
  auto source_names = scan_source_names(op);
  // create the table scan node
  if (!op.function.projection_pushdown) {
    // function does not support projection pushdown
    auto node = duckdb::make_uniq<sirius::op::sirius_physical_table_scan>(
      sirius::from_duckdb_vec(op.returned_types),
      op.function,
      std::move(op.bind_data),
      sirius::from_duckdb_vec(op.returned_types),
      column_ids,
      duckdb::vector<duckdb::column_t>(),
      std::move(source_names),
      std::move(table_filters),
      op.estimated_cardinality,
      std::move(op.extra_info),
      std::move(op.parameters),
      std::move(op.virtual_columns),
      projected_output_count,
      op.returned_types);
    node->named_parameters = std::move(op.named_parameters);
    planned_scan_sources.insert_or_assign(node.get(), &op);
    node->read_views                   = read_views;
    node->scan_node_id                 = next_scan_node_id++;
    node->table_index                  = op.table_index.index;
    node->contract_window_id           = contract_provenance.window_id;
    node->contract_finalize_generation = contract_provenance.finalize_generation;
    node->host_export_available        = contract_provenance.host_export_available;
    node->delete_preparation_time_us   = pre_capture.cost.delete_preparation_time_us;
    node->pre_declined                 = marked_decline;
    node->delete_inventory             = std::move(pre_capture.inventory);
    node->row_lineage                  = std::move(pre_capture.row_lineage);
    // first check if an additional projection is necessary
    if (column_ids.size() == op.returned_types.size()) {
      bool projection_necessary = false;
      for (std::size_t i = 0; i < column_ids.size(); i++) {
        if (column_ids[i].GetPrimaryIndex() != i) {
          projection_necessary = true;
          break;
        }
      }
      if (!projection_necessary) {
        // a projection is not necessary if all columns have been requested in-order
        // in that case we just return the node
        if (filter) {
          filter->children.push_back(std::move(node));
          return filter;
        }
        return std::move(node);
      }
    }
    // push a projection on top that does the projection
    duckdb::vector<duckdb::LogicalType> types;
    duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> expressions;
    for (std::size_t i = 0; i < column_ids.size(); ++i) {
      auto& column_id = column_ids[i];
      if (column_id.IsVirtualColumn()) {
        throw duckdb::NotImplementedException("Virtual columns require projection pushdown");
      } else {
        auto col_id = column_id.GetPrimaryIndex();
        auto type   = op.returned_types[col_id];
        types.push_back(type);
        // The Sirius scan emits exactly the column_ids columns, in order, at
        // positions 0..M-1 (build_scan_plan with empty projection_ids) — unlike
        // DuckDB's native full-width scan this branch was modeled on.  So
        // reference the column by its position i in the scan output, not by its
        // original parquet index col_id, which can exceed the M-column width.
        expressions.push_back(duckdb::make_uniq<duckdb::BoundReferenceExpression>(type, i));
      }
    }
    duckdb::unique_ptr<sirius::op::sirius_physical_operator> scan_child;
    if (filter) {
      filter->children.push_back(std::move(node));
      scan_child = std::move(filter);
    } else {
      scan_child = std::move(node);
    }
    return push_projection(std::move(scan_child),
                           sirius::from_duckdb_vec(types),
                           translate_expressions(std::move(expressions)),
                           op.estimated_cardinality);
  }

  auto node = duckdb::make_uniq<sirius::op::sirius_physical_table_scan>(
    sirius::from_duckdb_vec(original_types),  // Use original types, not modified
    op.function,
    std::move(op.bind_data),
    scan_returned_types(op.returned_types, column_ids),
    column_ids,
    duckdb::vector<std::size_t>(op.projection_ids.begin(), op.projection_ids.end()),
    std::move(source_names),
    std::move(table_filters),
    op.estimated_cardinality,
    std::move(op.extra_info),
    std::move(op.parameters),
    std::move(op.virtual_columns),
    projected_output_count,
    original_types);
  if (!physical_types.empty() && physical_types.size() == node->types.size()) {
    node->set_physical_types(std::move(physical_types));
    node->sidecar_from_gpu_tier_pin =
      pinned != nullptr && pinned->tier == cucascade::memory::Tier::GPU;
    node->sidecar_from_source_dictionaries = source_dictionary_sidecar;
    if (sirius_state) {
      sirius_state->get_event_publisher().publish_compressed_materialization(
        sirius::event::compressed_materialization_activity::scan_sidecar_installed);
    }
  }
  node->named_parameters = std::move(op.named_parameters);
  planned_scan_sources.insert_or_assign(node.get(), &op);
  node->read_views                   = read_views;
  node->scan_node_id                 = next_scan_node_id++;
  node->table_index                  = op.table_index.index;
  node->contract_window_id           = contract_provenance.window_id;
  node->contract_finalize_generation = contract_provenance.finalize_generation;
  node->host_export_available        = contract_provenance.host_export_available;
  node->delete_preparation_time_us   = pre_capture.cost.delete_preparation_time_us;
  node->pre_declined                 = marked_decline;
  node->delete_inventory             = std::move(pre_capture.inventory);
  node->row_lineage                  = std::move(pre_capture.row_lineage);
  if (filter) {
    filter->children.push_back(std::move(node));
    return filter;
  }
  return std::move(node);
}

// A view corpus: bind its SELECT, optimize it, plan it on the GPU and reorder its columns into
// the layout the fold expects (vector, emitted columns, cluster column) -- the shape
// make_side_scan produces from a base table. The nested bind runs under the internal-query
// guard so the transparent optimizer hook does not recurse into it.
duckdb::unique_ptr<sirius::op::sirius_physical_operator>
sirius_physical_plan_generator::make_view_side(const sirius::vss::vector_join_side& side,
                                               const std::string& extra_column)
{
  duckdb::SiriusContext::InternalQueryGuard guard(context);
  auto bound  = sirius::vss::bind_view_select(context, side);
  auto binder = duckdb::Binder::CreateBinder(context);
  duckdb::Optimizer optimizer(*binder, context);
  auto plan = optimizer.Optimize(std::move(bound.plan));
  duckdb::ColumnBindingResolver resolver;
  resolver.VisitOperator(*plan);
  plan->ResolveOperatorTypes();
  auto const child_types = plan->types;
  auto const card        = plan->estimated_cardinality;
  auto planned           = create_plan(*plan);

  auto index_of = [&](const std::string& col) -> std::size_t {
    for (std::size_t i = 0; i < bound.names.size(); ++i) {
      if (bound.names[i] == col) { return i; }
    }
    throw duckdb::InternalException("sirius_knn_join: view column '" + col +
                                    "' vanished between bind and plan");
  };
  duckdb::vector<duckdb::LogicalType> types;
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> exprs;
  auto add = [&](std::size_t idx) {
    types.push_back(child_types[idx]);
    exprs.push_back(duckdb::make_uniq<duckdb::BoundReferenceExpression>(child_types[idx], idx));
  };
  add(index_of(side.column));
  for (auto const& col : side.output_columns) {
    add(index_of(col));
  }
  if (!extra_column.empty()) { add(index_of(extra_column)); }
  return push_projection(std::move(planned),
                         sirius::from_duckdb_vec(types),
                         translate_expressions(std::move(exprs)),
                         card);
}

duckdb::unique_ptr<sirius::op::sirius_physical_operator>
sirius_physical_plan_generator::create_plan_knn_join(duckdb::LogicalGet& op)
{
  // A statement can be planned more than once; its preset line is printed at the first.
  static std::atomic<duckdb::idx_t> preset_printed_for{duckdb::DConstants::INVALID_INDEX};
  if (auto const preset = sirius::vss::preset_summary();
      !preset.empty() &&
      preset_printed_for.exchange(context.transaction.GetActiveQuery()) !=
        context.transaction.GetActiveQuery()) {
    SIRIUS_LOG_INFO("[sirius_knn_join] {}", preset);
    std::fprintf(stderr, "[vecjoin-preset] %s\n", preset.c_str());
  }
  if (auto const notice = sirius::vss::deprecation_notice(); !notice.empty()) {
    static std::once_flag deprecation_printed;
    std::call_once(deprecation_printed, [&] {
      SIRIUS_LOG_WARN("[sirius_knn_join] {}", notice);
      std::fprintf(stderr, "[vecjoin-deprecated] %s\n", notice.c_str());
    });
  }
  auto const& bind_data_probe = op.bind_data->Cast<sirius::vss::SiriusVectorJoinBindData>();
  if (!op.children.empty() && !bind_data_probe.probe_is_relation) {
    throw duckdb::NotImplementedException("sirius_knn_join does not take table inputs");
  }
  auto const expected_children = static_cast<std::size_t>(bind_data_probe.probe_is_relation) +
                                 static_cast<std::size_t>(bind_data_probe.req.right.from_relation);
  if (op.children.size() != expected_children) {
    throw duckdb::NotImplementedException(
      "sirius_knn_join: expected " + std::to_string(expected_children) + " input relations, got " +
      std::to_string(op.children.size()));
  }
  op.ResolveOperatorTypes();

  auto const& bind_data = op.bind_data->Cast<sirius::vss::SiriusVectorJoinBindData>();

  // The search stage reads both pinned tables directly, so it needs the scan
  // manager to resolve them at execution time.
  auto sirius_state = context.registered_state
                        ? context.registered_state->Get<duckdb::SiriusContext>("sirius_state")
                        : nullptr;
  if (!sirius_state) {
    throw duckdb::InternalException(
      "sirius_knn_join requires the Sirius context to be initialized");
  }
  auto& scan_manager = sirius_state->get_scan_manager();

  // If k is larger than the number of rows in the right table, lower it to that row count.
  // The count comes from the bind, which reads it from the pin or from the table itself
  // depending on where this join's corpus is coming from.
  auto req              = bind_data.req;
  // From here on the label is the corpus's cluster column: the operators only ask whether
  // there is one, and where it sits among the scanned columns.
  if (req.cluster_on_ingest) { req.build_cluster_column = "__sirius_cluster"; }
  req.pair_tasks        = duckdb::session_operator_params(context).vector_join_pair_tasks;
  auto const right_rows = static_cast<std::int64_t>(bind_data.right_rows);

  // A side read from its pin is served only by the table incarnation it is planned against.
  for (auto* side : {&req.left, &req.right}) {
    if (!side->from_relation && !side->is_view) {
      side->table_identity =
        sirius::vss::pinned_table_identity(context, side->catalog, side->schema, side->table);
    }
  }

  // Corpus predicates the table function took off a filter above it (see
  // SiriusVectorJoinPushdownFilter), keyed by position in column_ids. Only right-side columns are
  // ever pushed, and only as constant comparisons or conjunctions of them.
  for (auto const& entry : op.table_filters) {
    auto const out        = op.GetColumnIds()[entry.GetIndex()].GetPrimaryIndex();
    auto const n_left_out = req.left.output_columns.size();
    if (out < n_left_out || out >= n_left_out + req.right.output_columns.size()) {
      throw duckdb::InternalException("sirius_knn_join: a table filter on a non-corpus column");
    }
    auto const& column     = req.right.output_columns[out - n_left_out];
    auto const comparisons = sirius::vss::constant_comparisons_of(entry.Filter());
    if (!comparisons) {
      throw duckdb::InternalException("sirius_knn_join: unsupported pushed corpus filter");
    }
    for (auto const& c : *comparisons) {
      using cmp = sirius::vss::corpus_predicate::op;
      cmp op_kind;
      switch (c.comparison) {
        case duckdb::ExpressionType::COMPARE_EQUAL: op_kind = cmp::eq; break;
        case duckdb::ExpressionType::COMPARE_NOTEQUAL: op_kind = cmp::ne; break;
        case duckdb::ExpressionType::COMPARE_LESSTHAN: op_kind = cmp::lt; break;
        case duckdb::ExpressionType::COMPARE_LESSTHANOREQUALTO: op_kind = cmp::le; break;
        case duckdb::ExpressionType::COMPARE_GREATERTHAN: op_kind = cmp::gt; break;
        case duckdb::ExpressionType::COMPARE_GREATERTHANOREQUALTO: op_kind = cmp::ge; break;
        default: throw duckdb::InternalException("sirius_knn_join: unsupported pushed comparison");
      }
      req.right_predicates.push_back({column, op_kind, c.constant});
    }
  }
  // k is per left row except in the global mode, where it counts pairs across all left rows and
  // can exceed the right table (the stream stage clamps each row's search depth on its own).
  if (right_rows > 0 && req.k > right_rows &&
      req.mode != sirius::vss::vector_join_mode::global_top_k) {
    req.k = right_rows;
  }

  // Three-stage pipeline: select (per-pair top-k) → reduce_local (per-left-batch
  // reduction) → materialize (gather output columns + score into the TVF rows).
  // The select/reduce stages carry a [neighbor_id BIGINT, distance FLOAT] schema;
  // only materialize emits the TVF's declared columns.
  // Per-pair partials, before any left row is resolved: [neighbor_id, distance].
  auto partial_types = []() {
    duckdb::vector<sirius::logical_type> t;
    t.push_back(sirius::logical_type::make(sirius::type_id::BIGINT));
    t.push_back(sirius::logical_type::make(sirius::type_id::FLOAT));
    return t;
  };

  // What the join stage hands to materialize: [left_row, neighbor_id, distance].
  //
  // left_row is carried explicitly rather than implied by position. Under per-row top-k the
  // result is exactly k rows per left row and the left index can be recovered as row/k, which
  // is what materialize used to do. Threshold and global top-k break that: their output is
  // ragged by construction, so position carries no information and the left row has to travel
  // with the pair. Making it explicit for every mode is what keeps one materialize.
  auto joined_types = []() {
    duckdb::vector<sirius::logical_type> t;
    t.push_back(sirius::logical_type::make(sirius::type_id::INTEGER));
    t.push_back(sirius::logical_type::make(sirius::type_id::BIGINT));
    t.push_back(sirius::logical_type::make(sirius::type_id::FLOAT));
    return t;
  };

  // The fused streaming operator folds each right batch into a running top-k instead
  // of emitting a partial per (left, right) pair for a separate reduce stage. Both
  // paths emit the same [neighbor_id, distance] schema partitioned by left batch, so
  // materialize is shared and the two can be compared directly on the same query.
  //
  // Streaming is the default. The split path is kept for A/B comparison only and is
  // known to be wrong whenever the right table pins to more than one chunk: reduce_local
  // merges each partial on its own instead of folding the partition, and materialize's
  // fixed-k slicing then attributes neighbours to the wrong left rows. Select it with
  // SIRIUS_VECTOR_JOIN_STREAMING=0, and only on a single-chunk right table.
  const char* streaming_env = std::getenv("SIRIUS_VECTOR_JOIN_STREAMING");
  bool const use_streaming  = streaming_env == nullptr || std::string_view{streaming_env} != "0";

  // Projection pushdown. The declared output is
  // [left_output_columns..., right_output_columns..., score]; column_ids names the subset the
  // query reads, narrowed by DuckDB because the function sets projection_pushdown. Dropping the
  // rest here is not a cosmetic saving: materialize concatenates the corpus's output columns
  // across the WHOLE corpus to gather by neighbour id, so an unread column costs O(corpus)
  // device memory on the path whose premise is that the corpus need not fit.
  auto const declared_left  = req.left.output_columns.size();
  auto const declared_right = req.right.output_columns.size();
  auto const score_idx_orig = declared_left + declared_right;

  // What materialize emits is grouped by side -- [kept_left..., kept_right..., score] -- while
  // what the query wants is one entry per `projection_ids` (or per `column_ids` when that is
  // empty), in that order. Those two orders coincide only when column_ids happens to be
  // ascending, so the two are tracked separately here and reconciled by a projection at the end.
  auto const& column_ids = op.GetColumnIds();
  std::size_t n_left     = 0;
  std::size_t n_right    = 0;
  bool score_read        = false;
  for (auto const& column_id : column_ids) {
    if (req.count_only) { break; }  // one BIGINT column, the count: handled below
    if (!column_id.HasPrimaryIndex()) {
      throw duckdb::NotImplementedException("sirius_knn_join: virtual/rowid columns unsupported");
    }
    auto const idx = column_id.GetPrimaryIndex();
    if (idx < declared_left) {
      ++n_left;
    } else if (idx < score_idx_orig) {
      ++n_right;
    } else {
      score_read = true;
    }
  }

  std::vector<std::string> kept_left;
  std::vector<std::string> kept_right;
  kept_left.reserve(n_left);
  kept_right.reserve(n_right);
  // The score is always produced -- it is one column of the output rows, not of the corpus --
  // and projected away below when unread.
  duckdb::vector<duckdb::LogicalType> kept_types(n_left + n_right + 1);
  // Physical position, in the emitted layout, of each entry of column_ids.
  std::vector<std::size_t> emitted_pos(column_ids.size());
  if (req.count_only) {
    // The count pushdown left one BIGINT column, the pairs counted per probe batch, and nothing
    // reads the sides or the score.
    if (column_ids.size() != 1 || op.returned_types.size() != 1 ||
        op.returned_types[0] != duckdb::LogicalType::BIGINT) {
      throw duckdb::InternalException(
        "sirius_knn_join: a count-only join emits exactly one BIGINT column");
    }
    if (!use_streaming) {
      throw duckdb::NotImplementedException(
        "sirius_knn_join: a count-only join needs the streaming operator");
    }
    kept_types[0]  = duckdb::LogicalType::BIGINT;
    emitted_pos[0] = 0;
  }
  for (std::size_t ci = 0; !req.count_only && ci < column_ids.size(); ++ci) {
    auto const idx  = column_ids[ci].GetPrimaryIndex();
    std::size_t pos = 0;
    if (idx < declared_left) {
      pos = kept_left.size();
      kept_left.push_back(req.left.output_columns[idx]);
    } else if (idx < score_idx_orig) {
      pos = n_left + kept_right.size();
      kept_right.push_back(req.right.output_columns[idx - declared_left]);
    } else {
      pos = n_left + n_right;
    }
    kept_types[pos] = op.returned_types[idx];
    emitted_pos[ci] = pos;
  }
  if (!req.count_only) { kept_types[n_left + n_right] = op.returned_types[score_idx_orig]; }
  SIRIUS_LOG_DEBUG(
    "[vector_join] output columns: declared left={} right={}, read {} -> keeping left={} "
    "right={} score={}",
    declared_left,
    declared_right,
    op.GetColumnIds().size(),
    kept_left.size(),
    kept_right.size(),
    score_read);
  req.score_read           = score_read;
  req.left.output_columns  = std::move(kept_left);
  req.right.output_columns = std::move(kept_right);

  // A self-join over one table's vector column scans it once: the probe reads the corpus scan's
  // batches, so the table is materialized -- and past memory spilled -- once rather than twice
  // (a Deep10M self-join put ~25x a one-sided join's bytes on the disk tier). The corpus scan
  // carries the probe's output columns as well, after its own and the cluster column.
  // SIRIUS_VSS_SELF_JOIN_SHARE=0 gives each side its own scan, =1 shares it.
  //
  // The general mode (SIRIUS_VSS_TIER_HALF=2, and the default) keeps the corpus's FP32 rows beside
  // its half-rounded batches only when the probe does not read those batches
  // (general_half_beside()). A shared probe does, so the FP32 rows would ride through the corpus's
  // sort, partition and spill with it, three times the half rows' bytes. Unless set, a self-join in
  // that mode gets its own probe scan when the join reads that probe's blocks from the table: then
  // neither side moves the FP32 rows through the build. SIRIUS_VSS_PAIR_ONCE=1 keeps the shared
  // scan: its blocks are row ranges of the corpus batches. With SIRIUS_VSS_TIER_HALF unset, a
  // corpus the beside form does not take stays in FP32.
  auto const tier_half = sirius::vss::tier_half();
  // The joins that allow for a corpus's rounding (the bounded half-precision search's intervals
  // and settle): a top-k L2 join, and an L2 radius join that keeps every pair within it.
  auto const half_join_refusal = [&]() -> std::string {
    if (req.metric != "l2") { return "not an L2 join"; }
    if (req.mode == sirius::vss::vector_join_mode::per_row_top_k) { return {}; }
    if (req.mode != sirius::vss::vector_join_mode::threshold) { return "not a top-k or threshold join"; }
    if (req.best_only) { return "a best-match threshold join"; }
    return {};
  };
  bool const tier_general = tier_half == sirius::vss::tier_half_setting::general ||
                            tier_half == sirius::vss::tier_half_setting::automatic;
  // Why the general mode cannot keep this corpus's FP32 rows beside it; empty when it can.
  auto const general_half_refusal = [&](bool probe_shares_build) -> std::string {
    if (auto const why = half_join_refusal(); !why.empty()) { return why; }
    if (!req.build_from_scan || !req.cluster_on_ingest || req.clustering.empty()) {
      return "the corpus is not clustered as it is scanned";
    }
    auto ctx          = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
    auto const* cents = !ctx ? nullptr
                        : req.statement != nullptr
                          ? sirius::vss::statement_centroids(*ctx, *req.statement)
                          : sirius::vss::find_clustering_centroids(*ctx, req.clustering);
    if (cents == nullptr) { return "no clustering"; }
    if (!sirius::op::sirius_physical_vector_join_stream::scanned_search_reads_half(
          req, static_cast<std::int64_t>(cents->size()))) {
      return "the join does not run the bounded half-precision search";
    }
    if (auto const* beside = std::getenv("SIRIUS_VSS_HALF_SIDE");
        beside != nullptr && std::string_view{beside} == "0") {
      return "SIRIUS_VSS_HALF_SIDE=0";
    }
    if (auto const* sort = std::getenv("SIRIUS_VSS_INGEST_SORT");
        sort != nullptr && std::string_view{sort} == "1") {
      return "SIRIUS_VSS_INGEST_SORT=1";
    }
    if (probe_shares_build) { return "the probe reads the corpus scan's batches"; }
    return {};
  };
  auto const general_half_beside = [&](bool probe_shares_build) {
    return tier_general && general_half_refusal(probe_shares_build).empty();
  };
  std::vector<std::string> probe_only_columns;
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> separate_probe_scan;
  bool const one_table_self_join =
    req.probe_from_scan && req.build_from_scan && !bind_data.probe_is_relation &&
    !req.left.from_relation && !req.right.from_relation && !req.left.is_view &&
    !req.right.is_view && req.left.catalog == req.right.catalog &&
    req.left.schema == req.right.schema && req.left.table == req.right.table &&
    req.left.column == req.right.column;
  bool share_scan = one_table_self_join;
  if (one_table_self_join) {
    if (auto const* v = std::getenv("SIRIUS_VSS_SELF_JOIN_SHARE"); v != nullptr) {
      share_scan = std::string_view{v} != "0";
    } else if (sirius::op::sirius_physical_vector_join_stream::probe_direct_enabled() &&
               !sirius::op::sirius_physical_vector_join_stream::pair_once_general_enabled() &&
               general_half_beside(false)) {
      // The join reads a probe from the table only through the duckdb-native scan; any other scan
      // of it would park the probe's rows, a pass over them that the shared scan saves.
      auto probe_scan  = make_side_scan(context, req.left);
      auto& table_scan = probe_scan->Cast<sirius::op::sirius_physical_table_scan>();
      auto const* conn = lookup_connector(table_scan.function, table_scan.bind_data.get(), context);
      if (conn != nullptr && conn->kind == sirius::op::scan::source_kind::duckdb_native &&
          conn->certify != nullptr &&
          conn->certify(
                sirius::op::scan::bound_table_scan{}, table_scan, context, contract_provenance)
              .verdict == sirius::op::scan::eligibility_verdict::supported) {
        share_scan          = false;
        separate_probe_scan = std::move(probe_scan);
      }
    }
  }
  // A shared self-join over such a corpus may still keep the FP32 rows beside it: each row then
  // carries its routing, ranked from its FP32 row as it is labelled, and the join's probe blocks
  // read the half rows only. Taken for SIRIUS_VSS_PAIR_ONCE=1 (SIRIUS_VSS_PAIR_ONCE_ROUTES=0 keeps
  // the FP32 rows in the batches instead) and for SIRIUS_VSS_HALF_ROUTES=1.
  bool const carry_routes = share_scan && general_half_beside(false) && [] {
    auto const* routes = std::getenv("SIRIUS_VSS_HALF_ROUTES");
    if (routes != nullptr) { return std::string_view{routes} == "1"; }
    auto const* po_routes = std::getenv("SIRIUS_VSS_PAIR_ONCE_ROUTES");
    return sirius::op::sirius_physical_vector_join_stream::pair_once_general_enabled() &&
           !(po_routes != nullptr && std::string_view{po_routes} == "0");
  }();
  if (share_scan) {
    req.probe_shares_build  = true;
    auto const& corpus_cols = req.right.output_columns;
    bool const has_cluster  = !req.build_cluster_column.empty() || req.cluster_on_ingest;
    std::size_t const after = 1 + corpus_cols.size() + (has_cluster ? 1 : 0);
    req.left.output_positions.clear();
    for (auto const& col : req.left.output_columns) {
      auto const it = std::find(corpus_cols.begin(), corpus_cols.end(), col);
      if (it != corpus_cols.end()) {
        req.left.output_positions.push_back(
          1 + static_cast<std::size_t>(std::distance(corpus_cols.begin(), it)));
      } else if (has_cluster && col == req.build_cluster_column) {
        req.left.output_positions.push_back(1 + corpus_cols.size());
      } else {
        auto jt = std::find(probe_only_columns.begin(), probe_only_columns.end(), col);
        if (jt == probe_only_columns.end()) {
          probe_only_columns.push_back(col);
          jt = std::prev(probe_only_columns.end());
        }
        req.left.output_positions.push_back(
          after + static_cast<std::size_t>(std::distance(probe_only_columns.begin(), jt)));
      }
    }
  }

  // Row orders for the fed sides, minted here so the fold and materialize resolve positions
  // against one list per side rather than each deriving one of their own.
  std::shared_ptr<sirius::vss::materialized_side_buffer> build_side =
    req.build_from_scan ? std::make_shared<sirius::vss::materialized_side_buffer>() : nullptr;
  std::shared_ptr<sirius::vss::materialized_side_buffer> probe_side =
    req.probe_shares_build ? build_side
    : req.probe_from_scan  ? std::make_shared<sirius::vss::materialized_side_buffer>()
                           : nullptr;

  if ((build_side || probe_side) && !use_streaming) {
    throw duckdb::NotImplementedException(
      "sirius_knn_join: build_source / probe_source => 'scan' need the streaming operator; the "
      "split path (SIRIUS_VECTOR_JOIN_STREAMING=0) reads both sides from pins only");
  }

  // The relational surface hands us the probe already bound and optimized -- filters pushed
  // into its scan, projections trimmed -- so it is planned as-is and only reordered into the
  // layout the fold expects: vector column first, then the columns the join emits.
  // A side given as a child relation: resolve its bindings (ColumnBindingResolver stops at a
  // LOGICAL_GET and does not descend into its children, which is why DuckDB's own plan_get calls
  // ResolveAndPlan on the child -- and so must this), plan it, and project it to the
  // [vector, outputs...] layout a scanned side has.
  auto plan_relation_side = [&](duckdb::LogicalOperator& child,
                                const sirius::vss::vector_join_side& side,
                                const duckdb::vector<duckdb::string>& fallback_names) {
    duckdb::ColumnBindingResolver child_resolver;
    child_resolver.VisitOperator(child);
    duckdb::vector<duckdb::LogicalType> child_types = child.types;
    auto planned                                    = create_plan(child);

    auto index_of = [&](const std::string& col) -> std::size_t {
      auto const& names = side.relation_columns.empty()
                            ? std::vector<std::string>(fallback_names.begin(), fallback_names.end())
                            : side.relation_columns;
      for (std::size_t i = 0; i < names.size(); ++i) {
        if (names[i] == col) { return i; }
      }
      throw duckdb::InternalException("sirius_knn_join: column '" + col +
                                      "' vanished between bind and plan");
    };

    duckdb::vector<duckdb::LogicalType> types;
    duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> exprs;
    auto add = [&](std::size_t idx) {
      types.push_back(child_types[idx]);
      exprs.push_back(duckdb::make_uniq<duckdb::BoundReferenceExpression>(child_types[idx], idx));
    };
    add(index_of(side.column));
    for (auto const& col : side.output_columns) {
      add(index_of(col));
    }
    return push_projection(std::move(planned),
                           sirius::from_duckdb_vec(types),
                           translate_expressions(std::move(exprs)),
                           child.estimated_cardinality);
  };

  std::optional<duckdb::unique_ptr<sirius::op::sirius_physical_operator>> probe_child;
  std::optional<duckdb::unique_ptr<sirius::op::sirius_physical_operator>> corpus_child;
  if (bind_data.probe_is_relation) {
    probe_child = plan_relation_side(
      *op.children[0], req.left, duckdb::IdentifiersToStrings(op.input_table_names));
  }
  if (req.right.from_relation) {
    corpus_child = plan_relation_side(*op.children.back(), req.right, {});
  }

  // With a relational probe the bind could not know the row count, so the cardinality callback
  // declined and DuckDB fell back to the child's estimate -- the join's input, not its output.
  // The child's estimate is in hand here, so the k is applied where it can be.
  if (probe_child.has_value() && !req.right.from_relation) {
    auto const child_rows = static_cast<std::size_t>(op.children[0]->estimated_cardinality);
    auto const k          = static_cast<std::size_t>(std::max<std::int64_t>(req.k, 0));
    op.estimated_cardinality =
      req.mode == sirius::vss::vector_join_mode::global_top_k ? k : child_rows * k;
  }

  duckdb::unique_ptr<sirius::op::sirius_physical_operator> join_stage;
  duckdb::SiriusContext* join_ctx =
    nullptr;  // the materialize stage restores disk-resident pieces through it
  if (use_streaming) {
    // Resolved here rather than inside the operator: the operator holds only a scan manager and
    // has no route to the session's index cache, while the planner does. The cache owns the
    // centroids, so the operator borrows them for the life of the query.
    const cudf::column* centroids = nullptr;
    // A clustering the statement fits for itself: held by its label operator, which keeps the
    // centroids every operator here borrows alive for the life of the plan.
    std::shared_ptr<sirius::vss::statement_clustering> statement_clustering;
    // Borrowed for the life of the query: the context is the session's, the clustered path
    // reports what it pruned to it, and a streamed corpus asks its downgrade executor for room.
    auto sirius_ctx = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
    duckdb::SiriusContext* prune_stats = sirius_ctx.get();
    join_ctx                           = prune_stats;
    if (!req.clustering.empty()) {
      if (!sirius_ctx) {
        throw duckdb::InvalidInputException(
          "sirius_knn_join: clustering requires the Sirius context to be initialized");
      }
      statement_clustering = req.statement;
      if (statement_clustering == nullptr &&
          sirius::vss::is_statement_clustering_name(req.clustering)) {
        throw duckdb::InvalidInputException(
          "sirius_knn_join: the clustering this statement fits for itself was not kept with it; "
          "run the statement again");
      }
      centroids = statement_clustering != nullptr
                    ? sirius::vss::statement_centroids(*sirius_ctx, *statement_clustering)
                    : sirius::vss::find_clustering_centroids(*sirius_ctx, req.clustering);
      if (centroids == nullptr) {
        throw duckdb::InvalidInputException("sirius_knn_join: no clustering named '" +
                                            req.clustering + "'; run sirius_kmeans_fit first");
      }
    }
    // A pushed-down count(*) emits one BIGINT a piece, the pairs it counted.
    auto stream_types = req.count_only
                          ? duckdb::vector<sirius::logical_type>{sirius::logical_type::make(
                              sirius::type_id::BIGINT)}
                          : joined_types();
    auto stream_op =
      duckdb::make_uniq<sirius::op::sirius_physical_vector_join_stream>(std::move(stream_types),
                                                                        op.estimated_cardinality,
                                                                        req,
                                                                        &scan_manager,
                                                                        build_side,
                                                                        probe_side,
                                                                        centroids,
                                                                        prune_stats);
    // The same contract wiring create_plan(LogicalGet&) gives a scan.
    auto wired_side_scan = [&](duckdb::unique_ptr<sirius::op::sirius_physical_operator> plan) {
      auto& scan                        = plan->Cast<sirius::op::sirius_physical_table_scan>();
      scan.read_views                   = read_views;
      scan.scan_node_id                 = next_scan_node_id++;
      scan.contract_window_id           = contract_provenance.window_id;
      scan.contract_finalize_generation = contract_provenance.finalize_generation;
      scan.host_export_available        = contract_provenance.host_export_available;
      return plan;
    };
    // Probe first, then corpus: wrap_vector_join walks the children in that order to decide
    // which is the build side, matching wrap_join's probe=0 / build=1 convention.
    if (req.probe_from_scan && !req.probe_shares_build) {
      stream_op->children.push_back(probe_child.has_value()
                                      ? std::move(*probe_child)
                                    : separate_probe_scan
                                      ? wired_side_scan(std::move(separate_probe_scan))
                                      : wired_side_scan(make_side_scan(context, req.left)));
    }
    if (req.build_from_scan && req.cluster_on_ingest) {
      // No cluster column to read: the rows are labelled as they are scanned, and an ORDER BY on
      // the label (the engine's sample, partition and merge on the device) leaves the batches the
      // join reads in cluster order, the label where a cluster column would be.
      // SIRIUS_VSS_HALF_FROM_TABLE=1, with the FP32 rows kept beside a half-precision corpus: the
      // corpus rows read as they are stored keep no FP32 copy, and the join reads theirs from the
      // table (vss::table_rows). The scan then also reads each row's table position. Not for a
      // table whose stored image differs from what this transaction sees (deletes, updates,
      // appends not checkpointed): those rows keep their copies.
      std::shared_ptr<sirius::vss::table_rows> half_table;
      std::string fp32_rows_where = "beside the corpus: SIRIUS_VSS_HALF_FROM_TABLE=0";
      if (sirius::vss::half_from_table() && prune_stats != nullptr &&
          (general_half_beside(req.probe_shares_build) || carry_routes)) {
        auto& table =
          duckdb::Catalog::GetEntry(context,
                                    duckdb::CatalogType::TABLE_ENTRY,
                                    duckdb::QualifiedName(duckdb::Identifier(req.right.catalog),
                                                          duckdb::Identifier(req.right.schema),
                                                          duckdb::Identifier(req.right.table)))
            .Cast<duckdb::DuckTableEntry>();
        auto& manager     = table.GetStorage().GetAttached().GetStorageManager();
        auto const* blocks =
          dynamic_cast<duckdb::SingleFileBlockManager const*>(&manager.GetBlockManager());
        auto const names  = table.GetColumns().GetColumnNames();
        auto const vec_it = std::find(names.begin(), names.end(), req.right.column);
        if (blocks == nullptr || manager.IsEncrypted() || vec_it == names.end()) {
          fp32_rows_where = "beside the corpus: the table is not in a plain database file";
        } else if (diverges_from_checkpointed_image(context, table)) {
          fp32_rows_where =
            "beside the corpus: the table has deletes, updates or appends since its checkpoint";
        } else {
          half_table = std::make_shared<sirius::vss::table_rows>(
            static_cast<std::uint64_t>(std::distance(names.begin(), vec_it)),
            static_cast<std::int64_t>(req.dim),
            manager.GetDBPath(),
            static_cast<std::size_t>(blocks->GetBlockSize() + blocks->GetBlockHeaderSize()),
            static_cast<std::size_t>(blocks->GetBlockHeaderSize()),
            sirius::op::scan::DUCKDB_BLOCK_START);
          fp32_rows_where = "read from the table";
        }
      }
      auto scan = wired_side_scan(
        make_side_scan(context, req.right, {}, probe_only_columns, half_table != nullptr));
      auto& corpus_scan = scan->Cast<sirius::op::sirius_physical_table_scan>();
      // Bytes per vector value in the batches the label operator passes on.
      std::uint64_t stored_value_bytes = sizeof(float);
      auto const label_index = 1 + req.right.output_columns.size();
      auto const cardinality = scan->estimated_cardinality;
      auto types             = scan->types;
      types.insert(types.begin() + static_cast<std::ptrdiff_t>(label_index),
                   sirius::from_duckdb(duckdb::LogicalType::INTEGER));
      // The label operator consumes the table positions (the scan's last column).
      if (half_table) { types.pop_back(); }
      auto label = duckdb::make_uniq<sirius::op::sirius_physical_vector_cluster_label>(
        types,
        std::size_t{0},
        label_index,
        centroids,
        static_cast<std::int64_t>(req.dim),
        sirius::vss::join_selection_distance_type_from_metric(req.metric,
                                                              /*exact_unexpanded=*/false),
        cardinality);
      label->fit_in_statement(statement_clustering);
      auto* label_ptr = label.get();
      // SIRIUS_VSS_TIER_HALF=1: the corpus goes to the tiers in half precision (see store_half()),
      // for values that survive it. =2: for any values, each batch also carrying its FP32 rows and
      // their rounding errors after its other columns (store_half_with_exact()), which the join
      // reads a row at a time. The join bounds a distance from the error by the triangle
      // inequality, so that form is for a top-k join by L2 distance; any other keeps the corpus in
      // full precision. It returns the neighbours a full-precision corpus would give; the
      // distances it reports are within each row's rounding error of the FP32 ones (see
      // sirius_physical_vector_join_stream::half_corpus_columns()). Neither form when the join's
      // output reads the vectors back from these batches.
      // SIRIUS_VSS_TIER_HALF unset takes the general mode only where it keeps the FP32 rows beside
      // the corpus; everywhere else the corpus stays in FP32, as with SIRIUS_VSS_TIER_HALF=0.
      std::string tier_line;
      if (tier_half == sirius::vss::tier_half_setting::fp32) {
        tier_line = "FP32: SIRIUS_VSS_TIER_HALF=0";
      } else if (tier_half == sirius::vss::tier_half_setting::automatic &&
                 !(prune_stats != nullptr &&
                   (general_half_beside(req.probe_shares_build) || carry_routes))) {
        tier_line = "FP32: " + (prune_stats == nullptr
                                  ? std::string{"no Sirius context"}
                                  : general_half_refusal(req.probe_shares_build));
      }
      if (tier_line.empty()) {
        if (tier_half == sirius::vss::tier_half_setting::exact_only) {
          tier_line = "half precision only (SIRIUS_VSS_TIER_HALF=1)";
          label_ptr->store_half(true);
          stored_value_bytes = 2;
        } else if (auto const why = half_join_refusal(); !why.empty()) {
          tier_line = "FP32: " + why;
        } else {
          // The FP32 rows are read a row at a time and only for a few pairs, so they need not be
          // sorted with the corpus: they stay in arrival order beside it and each row carries
          // where its own is (store_half_beside()), unless the probe reads the corpus scan's own
          // batches (a shared self-join), the corpus goes through the general sort, which takes
          // the label operator's batches as they are, or the join will not run the search that
          // reads half rows (one probe, a width or a switch that rules it out): that one reads
          // the FP32 rows as the corpus, from its batches. SIRIUS_VSS_HALF_SIDE=0 keeps them in
          // the corpus batches.
          if (prune_stats != nullptr && (general_half_beside(req.probe_shares_build) || carry_routes)) {
            tier_line = "half precision with rounding errors, FP32 rows " + fp32_rows_where +
                        (carry_routes ? "; rows carry their routing" : "");
            auto side = std::make_shared<sirius::vss::exact_rows_side>();
            label_ptr->store_half_beside(side, prune_stats, stream_op.get());
            stored_value_bytes = 2;
            stream_op->half_corpus_side(types.size(), types.size() + 1, std::move(side));
            if (half_table) {
              label_ptr->read_exact_from_table(half_table, scan->types.size() - 1);
              stream_op->half_corpus_table(half_table);
            }
            types.push_back(sirius::from_duckdb(duckdb::LogicalType::FLOAT));
            types.push_back(sirius::from_duckdb(duckdb::LogicalType::BIGINT));
            if (carry_routes) {
              auto const probes = std::clamp<std::int64_t>(
                req.n_probes, 1, static_cast<std::int64_t>(centroids->size()));
              label_ptr->carry_routes(probes);
              stream_op->carried_routes(types.size(), probes);
              types.push_back(
                sirius::from_duckdb(duckdb::LogicalType::LIST(duckdb::LogicalType::FLOAT)));
            }
          } else {
            tier_line = "half precision with rounding errors, FP32 rows in the corpus batches: " +
                        (prune_stats == nullptr ? std::string{"no Sirius context"}
                                                : general_half_refusal(req.probe_shares_build));
            label_ptr->store_half_with_exact(true);
            stored_value_bytes = 2 + sizeof(float);
            stream_op->half_corpus_columns(types.size(), types.size() + 1);
            types.push_back(types[0]);
            types.push_back(sirius::from_duckdb(duckdb::LogicalType::FLOAT));
          }
          // SIRIUS_VSS_HALF_PREFIX=<d'>: the bounded filter screens pairs on their first d'
          // components rotated onto the corpus's principal directions before the full width
          // (vss::pca_rotation, vss::f16_prefix_filter); the label operator fits the basis.
          // "auto" (the general+prefix preset): 3/8 of the width in multiples of 16, which is 384
          // at 1,024-d, and no prefix where that is under 16.
          if (auto const* prefix = sirius::vss::switch_value("SIRIUS_VSS_HALF_PREFIX"); prefix != nullptr) {
            auto const width = std::string_view{prefix} == "auto"
                                 ? static_cast<long long>(req.dim) * 3 / 8 / 16 * 16
                                 : std::strtoll(prefix, nullptr, 10);
            if (width > 0) {
              if (width % 16 != 0 || width >= static_cast<long long>(req.dim)) {
                throw duckdb::InvalidInputException(
                  "SIRIUS_VSS_HALF_PREFIX=%lld: the prefix must be a multiple of 16 below the "
                  "vectors' width (%lld)",
                  static_cast<long long>(width),
                  static_cast<long long>(req.dim));
              }
              auto rotation = std::make_shared<sirius::vss::pca_rotation>(
                static_cast<std::int64_t>(req.dim), static_cast<std::int64_t>(width));
              label_ptr->fit_rotation(rotation);
              stream_op->prefix_rotation(std::move(rotation));
            }
          }
          label_ptr->types = types;
        }
      }
      // Planned more than once a query, printed once. Query numbers restart with each database,
      // so the transaction's start time tells two databases' queries apart.
      static std::mutex tier_printed_lock;
      static std::pair<std::int64_t, duckdb::idx_t> tier_printed_for{0, duckdb::DConstants::INVALID_INDEX};
      std::pair<std::int64_t, duckdb::idx_t> const this_query{
        duckdb::MetaTransaction::Get(context).start_timestamp.value,
        context.transaction.GetActiveQuery()};
      bool first_plan = false;
      {
        std::lock_guard<std::mutex> lock(tier_printed_lock);
        first_plan       = tier_printed_for != this_query;
        tier_printed_for = this_query;
      }
      if (first_plan) {
        SIRIUS_LOG_INFO("[sirius_knn_join] corpus on the tiers: {}", tier_line);
        if (std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr ||
            sirius::vss::switch_value("SIRIUS_VSS_PRESET") != nullptr) {
          std::fprintf(stderr, "[vecjoin-tier] %s\n", tier_line.c_str());
        }
      }
      label->children.push_back(std::move(scan));
      auto by_label = [&] {
        duckdb::vector<duckdb::BoundOrderByNode> orders;
        orders.emplace_back(duckdb::OrderType::ASCENDING,
                            duckdb::OrderByNullType::NULLS_LAST,
                            duckdb::make_uniq<duckdb::BoundReferenceExpression>(
                              duckdb::LogicalType::INTEGER, label_index));
        return orders;
      };
      duckdb::vector<std::size_t> all_columns;
      for (std::size_t i = 0; i < types.size(); ++i) {
        all_columns.push_back(i);
      }
      auto const* general_sort = std::getenv("SIRIUS_VSS_INGEST_SORT");
      if (general_sort != nullptr && std::string_view{general_sort} == "1") {
        // The engine's sampled range sort, as any ORDER BY: one more pass over the parked corpus.
        auto order = duckdb::make_uniq<sirius::op::sirius_physical_order>(
          std::move(types), by_label(), std::move(all_columns), cardinality);
        order->children.push_back(std::move(label));
        stream_op->children.push_back(std::move(order));
      } else {
        // The key's values are known before a row is read: cluster ids, with a k-means' roughly
        // even counts. So the ranges need no sample, and each batch is cut into them as soon as it
        // is labelled and sorted, in the scan's own pipeline. Ranges are sized under what one
        // list column can hold (2^31 child values), with room: they are even in cluster ids and
        // only roughly so in rows.
        label_ptr->sort_by_label(true);
        auto const n_clusters  = static_cast<std::uint64_t>(centroids->size());
        auto const row_bytes   = static_cast<std::uint64_t>(req.dim) * sizeof(float) + 16;
        auto const corpus      = static_cast<std::uint64_t>(cardinality) * row_bytes;
        auto const configured  = duckdb::session_operator_params(context).max_sort_partition_bytes;
        auto const range_bytes = std::min<std::uint64_t>(
          configured > 0 ? configured : std::uint64_t{2} << 30, std::uint64_t{4} << 30);
        auto const n_ranges =
          std::clamp<std::uint64_t>((corpus + range_bytes - 1) / range_bytes, 1, n_clusters);
        auto const dim          = static_cast<std::uint64_t>(req.dim);
        std::uint64_t device    = 0;
        if (sirius_ctx) {
          auto const gpus = sirius_ctx->get_memory_manager().get_memory_spaces_for_tier(
            cucascade::memory::Tier::GPU);
          if (!gpus.empty()) { device = gpus.front()->get_max_memory(); }
        }
        auto& corpus_table =
          duckdb::Catalog::GetEntry(context,
                                    duckdb::CatalogType::TABLE_ENTRY,
                                    duckdb::QualifiedName(duckdb::Identifier(req.right.catalog),
                                                          duckdb::Identifier(req.right.schema),
                                                          duckdb::Identifier(req.right.table)))
            .Cast<duckdb::DuckTableEntry>();
        // A task holds the scanned batch and its labelled, sorted copy: half the bytes again in
        // half precision, the same again with the FP32 rows in the corpus batches or in FP32.
        corpus_scan.batch_bytes = ingest_scan_batch_bytes(
          ingest_slice_bytes(),
          n_ranges,
          dim * stored_value_bytes + 32,
          row_bytes,
          dim,
          static_cast<std::uint64_t>(corpus_table.GetStorage().GetRowGroupSize()),
          stored_value_bytes == 2 ? 2 : 3,
          duckdb::session_operator_params(context).scan_task_batch_size,
          device);
        std::vector<std::int32_t> upper;
        for (std::uint64_t i = 1; i < n_ranges; ++i) {
          upper.push_back(static_cast<std::int32_t>((i * n_clusters + n_ranges - 1) / n_ranges));
        }
        auto partition = duckdb::make_uniq<sirius::op::sirius_physical_sort_partition>(
          types, by_label(), all_columns, cardinality);
        partition->set_fixed_boundaries(std::move(upper));
        partition->children.push_back(std::move(label));
        // A merge per range leaves the corpus in cluster order, a cluster in one place. The
        // merged range goes on in batches of the usual size: the join sizes its probe blocks
        // around the corpus chunks it holds, and a whole range as one chunk made them smaller.
        auto merge = duckdb::make_uniq<sirius::op::sirius_physical_merge_sort>(
          std::move(types), by_label(), std::move(all_columns), cardinality, false);
        merge->child_op = partition.get();
        merge->set_max_output_batch_bytes(
          duckdb::session_operator_params(context).concat_batch_bytes);
        merge->children.push_back(std::move(partition));
        stream_op->children.push_back(std::move(merge));
      }
    } else if (req.build_from_scan) {
      // The cluster ids ride along with the corpus so the fold can read them from the same
      // batches it searches. Anything else -- a second scan, a pin behind the scan -- would be
      // a different row order than the one the build side's snapshot fixed.
      stream_op->children.push_back(
        corpus_child.has_value() ? std::move(*corpus_child)
        : req.right.is_view ? make_view_side(req.right, req.build_cluster_column)
                            : wired_side_scan(make_side_scan(
                                context, req.right, req.build_cluster_column, probe_only_columns)));
    }
    join_stage = std::move(stream_op);
  } else {
    auto selection = duckdb::make_uniq<sirius::op::sirius_physical_vector_join_select>(
      partial_types(), op.estimated_cardinality, req, &scan_manager);

    auto reduce_local = duckdb::make_uniq<sirius::op::sirius_physical_vector_join_reduce_local>(
      joined_types(), op.estimated_cardinality, req.k);

    reduce_local->children.push_back(std::move(selection));
    join_stage = std::move(reduce_local);
  }

  duckdb::unique_ptr<sirius::op::sirius_physical_operator> node =
    duckdb::make_uniq<sirius::op::sirius_physical_vector_join_materialize>(
      sirius::from_duckdb_vec(kept_types),
      op.estimated_cardinality,
      req,
      &scan_manager,
      build_side,
      probe_side,
      join_ctx);
  node->children.push_back(std::move(join_stage));

  // Global top-k finishes above materialize rather than inside the join. The join stage
  // searches every left row to depth k, which bounds the candidates correctly (one left row
  // can own at most k of the global winners) but leaves one top-k per left batch. Ranking the
  // materialized rows by score with an ordinary TOP_N collapses those into a single answer,
  // and the plan generator's post-pass wraps any TOP_N with MERGE_TOP_N, which is exactly the
  // cross-partition merge this needs — so left-side partitioning is not a restriction here.
  if (req.mode == sirius::vss::vector_join_mode::global_top_k) {
    // The score is last in what materialize EMITS, which is narrower than the declared
    // output whenever DuckDB reads a subset -- indexing the declared width put this past
    // the end of the table and surfaced as "TopN order index out of range".
    auto const score_idx = n_left + n_right;
    auto const ascending =
      req.output_type == sirius::vss::vector_join_output_type::similarity ? false : true;

    duckdb::vector<duckdb::BoundOrderByNode> orders;
    orders.emplace_back(
      ascending ? duckdb::OrderType::ASCENDING : duckdb::OrderType::DESCENDING,
      duckdb::OrderByNullType::NULLS_LAST,
      duckdb::make_uniq<duckdb::BoundReferenceExpression>(kept_types[score_idx], score_idx));

    auto top_n =
      duckdb::make_uniq<sirius::op::sirius_physical_top_n>(sirius::from_duckdb_vec(kept_types),
                                                           std::move(orders),
                                                           static_cast<std::size_t>(req.k),
                                                           /*offset=*/std::size_t{0},
                                                           /*dynamic_filter=*/nullptr,
                                                           op.estimated_cardinality);
    top_n->children.push_back(std::move(node));
    node = std::move(top_n);
  }

  // Reconcile the emitted layout with the requested one. `projection_ids`, when set, holds
  // indices INTO column_ids and is what LogicalGet::GetColumnBindings/ResolveTypes use, so it
  // -- not column_ids -- defines both the order and the width of this operator's output.
  duckdb::vector<duckdb::idx_t> requested;
  if (op.projection_ids.empty()) {
    for (duckdb::idx_t i = 0; i < column_ids.size(); ++i) {
      requested.push_back(i);
    }
  } else {
    requested.assign(op.projection_ids.begin(), op.projection_ids.end());
  }

  duckdb::vector<duckdb::LogicalType> types;
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> expressions;
  types.reserve(requested.size());
  for (auto const request_idx : requested) {
    if (request_idx >= emitted_pos.size()) {
      throw duckdb::InternalException(
        "sirius_knn_join: projection_ids entry %llu is out of range "
        "for %llu read columns",
        static_cast<std::uint64_t>(request_idx),
        static_cast<std::uint64_t>(emitted_pos.size()));
    }
    auto const pos = emitted_pos[request_idx];
    types.push_back(kept_types[pos]);
    expressions.push_back(
      duckdb::make_uniq<duckdb::BoundReferenceExpression>(kept_types[pos], pos));
  }

  // The schema this operator hands upwards has to be exactly what the binder resolved, because
  // everything above binds by POSITION: a mismatch does not fail, it silently reads the wrong
  // column. That is how a `WHERE distance <= x` under a `GROUP BY` came to evaluate the
  // predicate against `left_id`. Check it here rather than trusting the layout to line up.
  if (types.size() != op.types.size()) {
    throw duckdb::InternalException(
      "sirius_knn_join: emitting %llu columns but the plan expects %llu",
      static_cast<std::uint64_t>(types.size()),
      static_cast<std::uint64_t>(op.types.size()));
  }
  for (std::size_t i = 0; i < types.size(); ++i) {
    if (types[i] != op.types[i]) {
      throw duckdb::InternalException(
        "sirius_knn_join: output column %llu is %s but the plan expects %s",
        static_cast<std::uint64_t>(i),
        types[i].ToString(),
        op.types[i].ToString());
    }
  }

  // Nothing to do when the emitted layout already is the requested one -- the common case,
  // and the only one the operator used to handle.
  bool is_identity = requested.size() == kept_types.size();
  for (std::size_t i = 0; is_identity && i < requested.size(); ++i) {
    is_identity = emitted_pos[requested[i]] == i;
  }
  if (is_identity) { return node; }

  return push_projection(std::move(node),
                         sirius::from_duckdb_vec(types),
                         translate_expressions(std::move(expressions)),
                         op.estimated_cardinality);
}

}  // namespace sirius::planner
