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

#include "vss/statement_fit.hpp"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/query_context.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/common/vector/array_vector.hpp"
#include "duckdb/parallel/task_scheduler.hpp"
#include "duckdb/parser/keyword_helper.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/table/row_group_collection.hpp"
#include "duckdb/storage/table/row_group_segment_tree.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/transaction/duck_transaction.hpp"
#include "log/logging.hpp"
#include "op/sirius_physical_vector_cluster_label.hpp"
#include "sirius_context.hpp"
#include "vss/cuvs_index_cache.hpp"
#include "vss/device_context_guard.hpp"
#include "vss/fit_defaults.hpp"
#include "vss/host_lanes.hpp"
#include "vss/kmeans_functions.hpp"
#include "vss/vector_clustering.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/filling.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>

#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <format>
#include <iterator>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace sirius::vss {

namespace {

constexpr std::int64_t kVectorRows = STANDARD_VECTOR_SIZE;
/// A storage block: a window of fewer bytes still loads one.
constexpr std::int64_t kBlockBytes = std::int64_t{256} << 10;

constexpr std::uint64_t kMaxSampleThreads   = 16;
constexpr std::string_view kStatementPrefix = "__sirius_statement_";

/// Bytes the calling thread has had read from storage (Linux), or 0 where that is not counted.
std::uint64_t thread_storage_read_bytes()
{
  std::FILE* f = std::fopen("/proc/thread-self/io", "r");
  if (f == nullptr) { return 0; }
  char line[128];
  std::uint64_t bytes = 0;
  while (std::fgets(line, sizeof(line), f) != nullptr) {
    if (std::sscanf(line, "read_bytes: %" SCNu64, &bytes) == 1) { break; }
  }
  std::fclose(f);
  return bytes;
}

double seconds_since(std::chrono::steady_clock::time_point t0)
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

namespace {

/// A stored row group: its first row id and its rows, deleted ones included.
struct stored_group {
  std::int64_t start{0};
  std::int64_t count{0};
  std::int64_t first_vector{0};  ///< vectors of the row groups before it
};

/// The table's row groups as stored, and the rows committed in them that no committed delete
/// removed. Row ids need not run on from one row group to the next: deletes and updates leave
/// gaps once a checkpoint rewrites the groups.
std::vector<stored_group> stored_groups(duckdb::DuckTableEntry& table, std::int64_t* live_rows)
{
  std::vector<stored_group> groups;
  std::int64_t vectors = 0;
  std::int64_t live    = 0;
  auto const tree      = table.GetStorage().GetRowGroupCollection()->GetRowGroups();
  auto const n         = static_cast<std::int64_t>(tree->GetSegmentCount());
  for (std::int64_t i = 0; i < n; ++i) {
    auto const node = tree->GetSegmentByIndex(i);
    if (!node) { continue; }
    auto const count = static_cast<std::int64_t>(node->GetCount());
    if (count == 0) { continue; }
    groups.push_back({static_cast<std::int64_t>(node->GetRowStart()), count, vectors});
    vectors += (count + kVectorRows - 1) / kVectorRows;
    if (live_rows != nullptr) {
      live += static_cast<std::int64_t>(node->GetNode().GetCommittedRowCount());
    }
  }
  if (live_rows != nullptr) { *live_rows = live; }
  return groups;
}

}  // namespace

std::int64_t live_table_rows(duckdb::DuckTableEntry& table)
{
  std::int64_t live = 0;
  (void)stored_groups(table, &live);
  return live;
}

table_sample sample_table_rows(duckdb::ClientContext& context,
                               duckdb::DuckTableEntry& table,
                               std::uint64_t column,
                               std::int64_t dim,
                               std::int64_t want,
                               std::int64_t min_windows)
{
  auto const t0 = std::chrono::steady_clock::now();
  auto& storage = table.GetStorage();
  table_sample out;
  auto const groups = stored_groups(table, &out.table_rows);
  if (out.table_rows == 0 || groups.empty() || want <= 0 || dim <= 0) { return out; }
  want = std::min(want, out.table_rows);
  auto const n_vectors =
    groups.back().first_vector + (groups.back().count + kVectorRows - 1) / kVectorRows;

  // One window in each of `windows` equal stretches of the stored vectors (2,048 rows), so a
  // table stored in some order (by topic, by cluster) is sampled across that order. Within its
  // vector a window sits at an offset that varies from window to window, so a table whose rows
  // follow some order inside every vector is sampled across that order too. Each window is at
  // least a block's worth of rows (fewer still loads the block), and there are at least
  // min_windows of them.
  auto const row_bytes  = dim * static_cast<std::int64_t>(sizeof(float));
  auto const block_rows = std::max<std::int64_t>(1, kBlockBytes / row_bytes);
  auto windows          = std::max<std::int64_t>(min_windows, (want + block_rows - 1) / block_rows);
  windows               = std::clamp<std::int64_t>(windows, 1, n_vectors);
  auto const window_rows = std::min<std::int64_t>(kVectorRows, (want + windows - 1) / windows);
  out.windows            = windows;
  out.window_rows        = window_rows;

  duckdb::vector<duckdb::StorageIndex> column_ids{duckdb::StorageIndex(column)};
  auto const type = table.GetColumns().GetColumn(duckdb::PhysicalIndex(column)).Type();
  if (type.id() != duckdb::LogicalTypeId::ARRAY ||
      duckdb::ArrayType::GetChildType(type).id() != duckdb::LogicalTypeId::FLOAT ||
      static_cast<std::int64_t>(duckdb::ArrayType::GetSize(type)) != dim) {
    throw std::runtime_error("vector join: the sampled column is not FLOAT[" + std::to_string(dim) +
                             "]");
  }
  auto const window_values = static_cast<std::size_t>(window_rows * dim);
  out.rows.assign(static_cast<std::size_t>(windows) * window_values, 0.0F);
  std::vector<std::int64_t> kept(static_cast<std::size_t>(windows), 0);

  // A window costs a few block reads that wait on the drive, so windows are read by several
  // threads at once. Rows are fetched by row id, which reads only the blocks holding them and
  // leaves out the rows this transaction does not see.
  auto& transaction    = duckdb::DuckTransaction::Get(context, table.ParentCatalog());
  auto const n_threads = static_cast<std::int64_t>(std::clamp<std::uint64_t>(
    duckdb::TaskScheduler::GetScheduler(context).NumberOfThreads(), 1, kMaxSampleThreads));
  auto const workers   = std::min<std::int64_t>(n_threads, windows);
  std::vector<std::uint64_t> bytes_read(static_cast<std::size_t>(workers), 0);
  std::vector<std::exception_ptr> errors(static_cast<std::size_t>(workers));
  auto const read_windows = [&](std::int64_t worker) {
    try {
      auto const io_before = thread_storage_read_bytes();
      duckdb::DataChunk chunk;
      chunk.Initialize(duckdb::Allocator::DefaultAllocator(),
                       duckdb::vector<duckdb::LogicalType>{type});
      duckdb::Vector row_ids(duckdb::LogicalType::ROW_TYPE);
      auto* ids = duckdb::FlatVector::GetDataMutable<duckdb::row_t>(row_ids);
      for (std::int64_t w = worker; w < windows; w += workers) {
        auto const vector_index = ((2 * w + 1) * n_vectors) / (2 * windows);
        auto const group        = std::prev(std::upper_bound(
          groups.begin(), groups.end(), vector_index, [](std::int64_t v, stored_group const& g) {
            return v < g.first_vector;
          }));
        auto const first        = group->start + (vector_index - group->first_vector) * kVectorRows;
        auto const span         = std::min(kVectorRows, group->start + group->count - first);
        auto const rows         = std::min(window_rows, span);
        // Offsets from a multiplicative hash of the window index, spread over the vector.
        auto const slack = span - rows;
        auto const skip =
          slack == 0
            ? std::int64_t{0}
            : static_cast<std::int64_t>(
                ((static_cast<std::uint64_t>(w) + 1) * std::uint64_t{0x9E3779B97F4A7C15} >> 11) %
                static_cast<std::uint64_t>(slack + 1));
        for (std::int64_t r = 0; r < rows; ++r) {
          ids[r] = static_cast<duckdb::row_t>(first + skip + r);
        }
        chunk.Reset();
        duckdb::ColumnFetchState fetch_state;
        storage.Fetch(
          transaction, chunk, column_ids, row_ids, static_cast<duckdb::idx_t>(rows), fetch_state);
        auto const n = static_cast<std::int64_t>(chunk.size());
        if (n == 0) { continue; }
        auto& vec = chunk.data[0];
        vec.Flatten(chunk.size());
        auto& child          = duckdb::ArrayVector::GetEntry(vec);
        auto const* values   = duckdb::FlatVector::GetData<float>(child);
        auto const& validity = duckdb::FlatVector::Validity(vec);
        auto* to             = out.rows.data() + static_cast<std::size_t>(w) * window_values;
        std::int64_t valid   = 0;
        for (std::int64_t r = 0; r < n; ++r) {
          if (!validity.RowIsValid(static_cast<duckdb::idx_t>(r))) { continue; }
          std::memcpy(
            to + valid * dim, values + r * dim, static_cast<std::size_t>(dim) * sizeof(float));
          ++valid;
        }
        kept[static_cast<std::size_t>(w)] = valid;
      }
      bytes_read[static_cast<std::size_t>(worker)] = thread_storage_read_bytes() - io_before;
    } catch (...) {
      errors[static_cast<std::size_t>(worker)] = std::current_exception();
    }
  };
  run_lanes(static_cast<std::size_t>(workers),
            [&](std::size_t lane) { read_windows(static_cast<std::int64_t>(lane)); });
  for (auto const& e : errors) {
    if (e) { std::rethrow_exception(e); }
  }
  // Windows with NULL or deleted rows leave gaps; close them up in window order.
  std::size_t at = 0;
  for (std::int64_t w = 0; w < windows; ++w) {
    auto const n    = static_cast<std::size_t>(kept[static_cast<std::size_t>(w)] * dim);
    auto const from = static_cast<std::size_t>(w) * window_values;
    if (at != from) {
      std::memmove(out.rows.data() + at, out.rows.data() + from, n * sizeof(float));
    }
    at += n;
    out.n_rows += kept[static_cast<std::size_t>(w)];
  }
  out.rows.resize(at);
  out.threads = workers;
  for (auto const b : bytes_read) {
    out.storage_bytes += b;
  }
  out.seconds = seconds_since(t0);
  return out;
}

std::uint64_t mean_string_bytes(duckdb::ClientContext& context,
                                duckdb::DuckTableEntry& table,
                                duckdb::ColumnDefinition const& column)
{
  constexpr std::int64_t kWindows = 32, kWindowRows = 8;
  auto const groups = stored_groups(table, nullptr);
  if (groups.empty()) { return 0; }
  auto const n_vectors =
    groups.back().first_vector + (groups.back().count + kVectorRows - 1) / kVectorRows;
  auto const windows = std::min(kWindows, n_vectors);
  auto& transaction  = duckdb::DuckTransaction::Get(context, table.ParentCatalog());
  duckdb::vector<duckdb::StorageIndex> column_ids{duckdb::StorageIndex(column.StorageOid())};
  duckdb::DataChunk chunk;
  chunk.Initialize(duckdb::Allocator::DefaultAllocator(),
                   duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::VARCHAR});
  duckdb::Vector row_ids(duckdb::LogicalType::ROW_TYPE);
  auto* const ids     = duckdb::FlatVector::GetDataMutable<duckdb::row_t>(row_ids);
  std::uint64_t bytes = 0, rows = 0;
  for (std::int64_t w = 0; w < windows; ++w) {
    auto const vector_index = ((2 * w + 1) * n_vectors) / (2 * windows);
    auto const group        = std::prev(std::upper_bound(
      groups.begin(), groups.end(), vector_index, [](std::int64_t v, stored_group const& g) {
        return v < g.first_vector;
      }));
    auto const first        = group->start + (vector_index - group->first_vector) * kVectorRows;
    auto const n            = std::min(kWindowRows, group->start + group->count - first);
    for (std::int64_t r = 0; r < n; ++r) {
      ids[r] = static_cast<duckdb::row_t>(first + r);
    }
    chunk.Reset();
    duckdb::ColumnFetchState fetch_state;
    table.GetStorage().Fetch(
      transaction, chunk, column_ids, row_ids, static_cast<duckdb::idx_t>(n), fetch_state);
    auto& strings = chunk.data[0];
    strings.Flatten(chunk.size());
    auto const* values   = duckdb::FlatVector::GetData<duckdb::string_t>(strings);
    auto const& validity = duckdb::FlatVector::Validity(strings);
    for (duckdb::idx_t r = 0; r < chunk.size(); ++r) {
      if (validity.RowIsValid(r)) { bytes += values[r].GetSize(); }
    }
    rows += chunk.size();
  }
  return rows == 0 ? 0 : (bytes + rows - 1) / rows;
}

statement_placement place_statement_lists(duckdb::SiriusContext& ctx,
                                          std::int64_t rows,
                                          std::int64_t dim)
{
  statement_placement out;
  auto& memory_manager = ctx.get_memory_manager();
  auto const gpu       = memory_manager.get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
  auto const host      = memory_manager.get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
  out.disk_tier = !memory_manager.get_memory_spaces_for_tier(cucascade::memory::Tier::DISK).empty();
  out.device_capacity = gpu.empty() ? 0.0 : static_cast<double>(gpu.front()->get_max_memory());
  out.host_capacity   = host.empty() ? 0.0 : static_cast<double>(host.front()->get_max_memory());

  auto const r          = static_cast<double>(rows);
  auto const fp32_rows  = r * static_cast<double>(dim) * sizeof(float);
  auto const half_lists = r * static_cast<double>(dim) * 2.0 + r * sizeof(std::int64_t);
  auto const headroom =
    std::max(static_cast<double>(std::size_t{2} << 30), out.device_capacity / 4);
  out.lists_on_device = half_lists + r * sizeof(std::int32_t) + static_cast<double>(1 << 24) <=
                        out.device_capacity - headroom;
  // What the pool holds outside reservations (the I/O reactors' pinned staging among it) stays
  // held through the build. On top of the rows and their copy, the build stages the copy through
  // the pool and rounds every allocation up to whole blocks: an eighth of the rows covered every
  // build measured at 200,000 to 600,000 rows of 128 values.
  if (!host.empty()) {
    auto const* fsmr =
      host.front()->get_memory_resource_as<cucascade::memory::fixed_size_host_memory_resource>();
    auto const allocated = fsmr != nullptr ? fsmr->get_total_allocated_bytes() : std::size_t{0};
    auto const reserved  = host.front()->get_total_reserved_memory();
    out.host_held        = static_cast<double>(allocated - std::min(allocated, reserved));
  }
  out.host_need =
    2.0 * fp32_rows + fp32_rows / 8.0 + out.host_held + (out.lists_on_device ? 0.0 : half_lists);
  out.in_memory = out.host_need <= out.host_capacity;
  return out;
}

bool fp32_rows_exceed_device(duckdb::SiriusContext& ctx, std::int64_t rows, std::int64_t dim)
{
  auto const device = place_statement_lists(ctx, rows, dim).device_capacity;
  return device > 0.0 &&
         static_cast<double>(rows) * static_cast<double>(dim) * sizeof(float) > device;
}

/// What run_statement_fits needs to fit a statement clustering, and the cache entry that owns its
/// centroid column.
struct statement_clustering {
  std::string name;
  void const* database{nullptr};
  duckdb::idx_t connection{0};
  std::string catalog;
  std::string schema;
  std::string table;
  std::string column;
  std::int64_t dim{0};
  std::string metric;
  std::int64_t n_clusters{0};
  std::shared_ptr<const pinned_index_entry> entry;
  const cudf::column* centroids{nullptr};
  std::int64_t table_rows{0};
  std::atomic<bool> fitted{false};
  std::uint64_t id{0};
  /// Guards the centroid column, made the first time a plan asks for it.
  std::mutex mutex;
};

namespace {

/// Statement clusterings by id. Only the statements hold them, so an entry here outlives neither
/// its statement nor the Sirius context whose memory its centroids are in.
struct clustering_ids {
  std::mutex mutex;
  std::uint64_t next{1};
  std::unordered_map<std::uint64_t, std::weak_ptr<statement_clustering>> held;
};
clustering_ids& ids()
{
  static clustering_ids registry;
  return registry;
}

void collect_statement_clusterings(sirius::op::sirius_physical_operator const& op,
                                   std::vector<std::shared_ptr<statement_clustering>>& out)
{
  if (op.type == sirius::op::SiriusPhysicalOperatorType::VECTOR_CLUSTER_LABEL) {
    if (auto held = op.Cast<sirius::op::sirius_physical_vector_cluster_label>().statement()) {
      if (std::find(out.begin(), out.end(), held) == out.end()) { out.push_back(std::move(held)); }
    }
  }
  for (auto const& child : op.get_children()) {
    collect_statement_clusterings(child.get(), out);
  }
}

}  // namespace

std::shared_ptr<statement_clustering> register_statement_clustering(duckdb::ClientContext& context,
                                                                    duckdb::DuckTableEntry& table,
                                                                    const std::string& column,
                                                                    std::int64_t dim,
                                                                    const std::string& metric,
                                                                    std::int64_t n_clusters)
{
  auto const table_rows = live_table_rows(table);
  auto handle           = std::make_shared<statement_clustering>();
  auto& spec            = *handle;
  spec.catalog          = table.ParentCatalog().GetName().GetIdentifierName();
  spec.schema           = table.ParentSchema().name.GetIdentifierName();
  spec.table            = table.name.GetIdentifierName();
  spec.column           = column;
  spec.dim              = dim;
  spec.metric           = metric;
  spec.n_clusters       = resolve_n_clusters(n_clusters, std::max<std::int64_t>(table_rows, 1));
  spec.database         = context.db.get();
  spec.connection       = context.GetConnectionId();
  auto const part       = [](std::string const& identifier) {
    return duckdb::KeywordHelper::RequiresQuotes(identifier)
                   ? duckdb::KeywordHelper::WriteQuotedAndEscaped(identifier, '"')
                   : identifier;
  };
  spec.name = std::string{kStatementPrefix} + std::to_string(spec.connection) + "_" +
              part(spec.catalog) + "." + part(spec.schema) + "." + part(spec.table) + "." +
              part(column) + "_" + metric;
  spec.table_rows = table_rows;
  auto& registry  = ids();
  std::lock_guard<std::mutex> lock(registry.mutex);
  std::erase_if(registry.held, [](auto const& kv) { return kv.second.expired(); });
  // A connection runs one statement at a time, and each execution fits the clustering it runs
  // before reading it, so statements of one connection of one database may share one: a prepared
  // statement, bound again for each run, then runs on the clustering its preparation made.
  for (auto const& [id, held] : registry.held) {
    auto same = held.lock();
    if (same && same->database == spec.database && same->connection == spec.connection &&
        same->catalog == spec.catalog && same->schema == spec.schema && same->table == spec.table &&
        same->column == spec.column && same->metric == spec.metric && same->dim == spec.dim &&
        same->n_clusters == spec.n_clusters) {
      return same;
    }
  }
  spec.id = registry.next++;
  registry.held.emplace(spec.id, handle);
  return handle;
}

std::size_t unfitted_statement_clusterings()
{
  auto& registry = ids();
  std::lock_guard<std::mutex> lock(registry.mutex);
  return static_cast<std::size_t>(
    std::count_if(registry.held.begin(), registry.held.end(), [](auto const& kv) {
      auto const held = kv.second.lock();
      return held && !held->fitted.load();
    }));
}

std::uint64_t statement_clustering_id(statement_clustering const& clustering)
{
  return clustering.id;
}

std::shared_ptr<statement_clustering> find_statement_clustering(std::uint64_t id)
{
  auto& registry = ids();
  std::lock_guard<std::mutex> lock(registry.mutex);
  auto const it = registry.held.find(id);
  return it == registry.held.end() ? nullptr : it->second.lock();
}

void run_statement_fits(duckdb::ClientContext* client,
                        duckdb::SiriusContext& ctx,
                        sirius::op::sirius_physical_operator& plan)
{
  std::vector<std::shared_ptr<statement_clustering>> held;
  collect_statement_clusterings(plan, held);
  if (held.empty()) { return; }
  if (client == nullptr) {
    throw std::runtime_error(
      "vector join: a statement that fits its own clusters needs its client session to read "
      "the table it fits them on");
  }
  auto& context = *client;
  for (auto const& handle : held) {
    auto const& spec      = *handle;
    auto const* centroids = statement_centroids(ctx, *handle);
    handle->fitted.store(false);
    auto const t0 = std::chrono::steady_clock::now();
    auto& entry   = duckdb::Catalog::GetEntry(context,
                                            duckdb::CatalogType::TABLE_ENTRY,
                                            duckdb::QualifiedName(duckdb::Identifier(spec.catalog),
                                                                  duckdb::Identifier(spec.schema),
                                                                  duckdb::Identifier(spec.table)));
    auto* table   = dynamic_cast<duckdb::DuckTableEntry*>(&entry);
    if (table == nullptr) {
      throw std::runtime_error("vector join: '" + spec.table + "' is no longer a stored table");
    }
    auto const physical   = table->GetColumn(duckdb::Identifier(spec.column)).Physical().index;
    auto const table_rows = live_table_rows(*table);
    auto const sample     = sample_table_rows(context,
                                          *table,
                                          static_cast<std::uint64_t>(physical),
                                          spec.dim,
                                          resolve_train_rows(0, table_rows, spec.n_clusters),
                                          2 * spec.n_clusters);
    if (sample.n_rows < spec.n_clusters) {
      throw std::runtime_error("vector join: sampled " + std::to_string(sample.n_rows) +
                               " rows of '" + spec.table + "' to fit " +
                               std::to_string(spec.n_clusters) + " clusters");
    }
    kmeans_fit_request req;
    req.name            = spec.name;
    req.column          = spec.column;
    req.dim             = spec.dim;
    req.metric          = spec.metric;
    req.spec.n_clusters = spec.n_clusters;
    auto const t1       = std::chrono::steady_clock::now();
    auto const gpu_spaces =
      ctx.get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
    if (gpu_spaces.empty()) { throw std::runtime_error("vector join: no GPU memory space"); }
    device_context_guard device_guard{gpu_spaces.front()->get_device_id()};
    // Declared first, so the fitted column is freed while its stream lives.
    rmm::cuda_stream fit_stream;
    std::unique_ptr<cudf::column> fitted;
    auto const result = fit_centroids_on_rows(ctx,
                                              req,
                                              sample.rows,
                                              sample.n_rows,
                                              table_rows,
                                              ::cuda::stream_ref{fit_stream.value()},
                                              fitted,
                                              [&context] { return context.IsInterrupted(); });
    if (fitted->size() != centroids->size() ||
        fitted->child(cudf::lists_column_view::child_column_index).size() !=
          centroids->child(cudf::lists_column_view::child_column_index).size()) {
      throw std::runtime_error("vector join: the fit of '" + spec.name +
                               "' has a different shape than its plan");
    }
    // The plan's operators borrow this column; its values are replaced, not the column.
    auto const& to   = centroids->child(cudf::lists_column_view::child_column_index);
    auto const& from = fitted->child(cudf::lists_column_view::child_column_index);
    CUDF_CUDA_TRY(cudaMemcpyAsync(const_cast<float*>(to.view().data<float>()),
                                  from.view().data<float>(),
                                  static_cast<std::size_t>(from.size()) * sizeof(float),
                                  cudaMemcpyDeviceToDevice,
                                  fit_stream.value()));
    fit_stream.synchronize();
    double const train_seconds = seconds_since(t1);
    handle->fitted.store(true);
    auto const gib  = [](double b) { return b / static_cast<double>(std::size_t{1} << 30); };
    auto const room = result.admission_seconds >= 0.001 || result.downgraded_bytes > 0 ||
                          result.train_rows < result.rows_before_shrink
                        ? std::format(
                            "; device room after {:.3f} s, {:.2f} GiB spilled for it, "
                            "{} of {} rows kept",
                            result.admission_seconds,
                            gib(static_cast<double>(result.downgraded_bytes)),
                            result.train_rows,
                            result.rows_before_shrink)
                        : std::string{};
    auto const what = std::format(
      "{} clusters on {} of {} rows read in {} windows of {} by {} threads ({:.3f} s, {:.2f} GiB "
      "from storage), k-means {:.3f} s{}",
      result.n_clusters,
      result.train_rows,
      table_rows,
      sample.windows,
      sample.window_rows,
      sample.threads,
      sample.seconds,
      gib(static_cast<double>(sample.storage_bytes)),
      train_seconds,
      room);
    SIRIUS_LOG_INFO("[vector_join] fitted '{}' in the statement: {}", spec.table, what);
    if (std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
      std::fprintf(stderr,
                   "[vecjoin-phase] %-22s %8.3f s: %s\n",
                   "statement fit",
                   seconds_since(t0),
                   what.c_str());
    }
  }
}

bool is_statement_clustering_name(const std::string& name)
{
  return name.starts_with(kStatementPrefix);
}

const std::string& statement_clustering_name(statement_clustering const& clustering)
{
  return clustering.name;
}

const cudf::column* statement_centroids(duckdb::SiriusContext& ctx,
                                        statement_clustering& clustering)
{
  std::lock_guard<std::mutex> held(clustering.mutex);
  auto& spec = clustering;
  if (spec.centroids != nullptr) { return spec.centroids; }
  auto gpu_spaces =
    ctx.get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
  if (gpu_spaces.empty()) { throw std::runtime_error("vector join: no GPU memory space"); }
  auto* space = const_cast<cucascade::memory::memory_space*>(gpu_spaces.front());
  device_context_guard device_guard{space->get_device_id()};
  auto stream = cudf::get_default_stream();
  auto values = cudf::make_numeric_column(cudf::data_type{cudf::type_id::FLOAT32},
                                          static_cast<cudf::size_type>(spec.n_clusters * spec.dim),
                                          cudf::mask_state::UNALLOCATED,
                                          stream,
                                          space->get_default_allocator());
  CUDF_CUDA_TRY(
    cudaMemsetAsync(values->mutable_view().data<float>(),
                    0,
                    static_cast<std::size_t>(spec.n_clusters * spec.dim) * sizeof(float),
                    stream.get()));
  cudf::numeric_scalar<std::int32_t> const zero(0, true, stream);
  cudf::numeric_scalar<std::int32_t> const width(static_cast<std::int32_t>(spec.dim), true, stream);
  auto offsets = cudf::sequence(static_cast<cudf::size_type>(spec.n_clusters + 1),
                                zero,
                                width,
                                stream,
                                space->get_default_allocator());
  auto zeros   = cudf::make_lists_column(static_cast<cudf::size_type>(spec.n_clusters),
                                       std::move(offsets),
                                       std::move(values),
                                       0,
                                       cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  stream.sync();

  kmeans_fit_request req;
  req.name        = spec.name;
  req.catalog     = spec.catalog;
  req.schema      = spec.schema;
  req.table       = spec.table;
  req.column      = spec.column;
  req.dim         = spec.dim;
  req.metric      = spec.metric;
  auto const* key = zeros.get();
  store_clustering(ctx, req, std::move(zeros), spec.table_rows, spec.n_clusters);
  spec.entry     = ctx.get_cuvs_index_cache().find(spec.name);
  spec.centroids = key;
  return spec.centroids;
}

std::int64_t statement_clustering_clusters(statement_clustering const& clustering)
{
  return clustering.n_clusters;
}

bool statement_clustering_fitted(statement_clustering const& clustering)
{
  return clustering.fitted.load();
}

}  // namespace sirius::vss
