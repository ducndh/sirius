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
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/table/row_group_collection.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/transaction/duck_transaction.hpp"
#include "log/logging.hpp"
#include "op/sirius_physical_vector_cluster_label.hpp"
#include "sirius_context.hpp"
#include "vss/cuvs_index_cache.hpp"
#include "vss/device_context_guard.hpp"
#include "vss/fit_defaults.hpp"
#include "vss/kmeans_functions.hpp"
#include "vss/vector_clustering.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/filling.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>

#include <cucascade/memory/memory_space.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace sirius::vss {

namespace {

constexpr std::int64_t kVectorRows = STANDARD_VECTOR_SIZE;
/// A storage block: a window of fewer bytes still loads one.
constexpr std::int64_t kBlockBytes = std::int64_t{256} << 10;

double seconds_since(std::chrono::steady_clock::time_point t0)
{ return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }

}  // namespace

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
  out.table_rows = static_cast<std::int64_t>(storage.GetTotalRows());
  if (out.table_rows == 0 || want <= 0 || dim <= 0) { return out; }
  want = std::min(want, out.table_rows);

  // Windows start at vector starts, where a scan begins reading. Each is at least a block's worth
  // of rows (fewer still loads the block), and there are at least min_windows of them, so that a
  // table stored in some order (by topic, by cluster) is sampled across that order.
  auto const n_vectors  = (out.table_rows + kVectorRows - 1) / kVectorRows;
  auto const row_bytes  = dim * static_cast<std::int64_t>(sizeof(float));
  auto const block_rows = std::max<std::int64_t>(1, kBlockBytes / row_bytes);
  auto windows          = std::max<std::int64_t>(min_windows, (want + block_rows - 1) / block_rows);
  windows               = std::clamp<std::int64_t>(windows, 1, n_vectors);
  auto const window_rows = std::min<std::int64_t>(kVectorRows, (want + windows - 1) / windows);
  out.windows            = windows;
  out.window_rows        = window_rows;

  auto& transaction = duckdb::DuckTransaction::Get(context, table.ParentCatalog());
  duckdb::vector<duckdb::StorageIndex> column_ids{duckdb::StorageIndex(column)};
  auto const type = table.GetColumns().GetColumn(duckdb::PhysicalIndex(column)).Type();
  if (type.id() != duckdb::LogicalTypeId::ARRAY ||
      duckdb::ArrayType::GetChildType(type).id() != duckdb::LogicalTypeId::FLOAT ||
      static_cast<std::int64_t>(duckdb::ArrayType::GetSize(type)) != dim) {
    throw std::runtime_error("vector join: the sampled column is not FLOAT[" + std::to_string(dim) +
                             "]");
  }
  duckdb::DataChunk chunk;
  chunk.Initialize(duckdb::Allocator::DefaultAllocator(),
                   duckdb::vector<duckdb::LogicalType>{type});
  out.rows.reserve(static_cast<std::size_t>(windows * window_rows * dim));

  for (std::int64_t w = 0; w < windows; ++w) {
    // The middle of each of `windows` equal stretches of the table's vectors.
    auto const vector_index = ((2 * w + 1) * n_vectors) / (2 * windows);
    auto const first        = vector_index * kVectorRows;
    auto const last         = std::min(first + window_rows, out.table_rows);
    if (first >= last) { continue; }
    duckdb::TableScanState state;
    state.Initialize(column_ids);
    storage.GetRowGroupCollection()->InitializeScanWithOffset(duckdb::QueryContext(context),
                                                              state.table_state,
                                                              column_ids,
                                                              static_cast<duckdb::idx_t>(first),
                                                              static_cast<duckdb::idx_t>(last));
    std::int64_t taken = 0;
    while (taken < last - first) {
      chunk.Reset();
      if (!state.table_state.Scan(transaction, chunk) || chunk.size() == 0) { break; }
      auto& vec = chunk.data[0];
      vec.Flatten(chunk.size());
      auto& child          = duckdb::ArrayVector::GetEntry(vec);
      auto const* values   = duckdb::FlatVector::GetData<float>(child);
      auto const& validity = duckdb::FlatVector::Validity(vec);
      auto const n =
        std::min<std::int64_t>(static_cast<std::int64_t>(chunk.size()), last - first - taken);
      for (std::int64_t r = 0; r < n; ++r) {
        if (!validity.RowIsValid(static_cast<duckdb::idx_t>(r))) { continue; }
        auto const* row = values + r * dim;
        out.rows.insert(out.rows.end(), row, row + dim);
        ++out.n_rows;
      }
      taken += static_cast<std::int64_t>(chunk.size());
    }
  }
  out.seconds = seconds_since(t0);
  return out;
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
  out.host_need       = 2.0 * fp32_rows + (out.lists_on_device ? 0.0 : half_lists);
  out.in_memory       = out.host_need <= out.host_capacity;
  return out;
}

namespace {

/// A statement clustering as registered at bind: what run_statement_fits needs to fit it.
struct statement_clustering {
  std::string name;
  std::string catalog;
  std::string schema;
  std::string table;
  std::string column;
  std::int64_t dim{0};
  std::string metric;
  std::int64_t n_clusters{0};
  bool fitted{false};
  /// The index cache's entry: a registration whose entry the cache has dropped (a re-fit, a reset,
  /// a dropped pin) no longer stands for any column, whatever now sits at its address.
  std::weak_ptr<const pinned_index_entry> entry;
};

/// Keyed by the centroid column the index cache holds under the clustering's name, which plans
/// borrow: a pointer the cache has dropped is dropped here too when its name is registered again.
std::mutex& registry_mutex()
{
  static std::mutex m;
  return m;
}
std::unordered_map<const cudf::column*, statement_clustering>& registry()
{
  static std::unordered_map<const cudf::column*, statement_clustering> r;
  return r;
}

/// The registration of @p centroids, under registry_mutex(), or nullptr; drops it when the cache
/// no longer holds that column under its name.
statement_clustering* live_registration(const cudf::column* centroids)
{
  auto it = registry().find(centroids);
  if (it == registry().end()) { return nullptr; }
  auto const entry = it->second.entry.lock();
  auto* held       = entry != nullptr ? entry->index_as<std::unique_ptr<cudf::column>>() : nullptr;
  if (held == nullptr || held->get() != centroids) {
    registry().erase(it);
    return nullptr;
  }
  return &it->second;
}

void collect_label_centroids(sirius::op::sirius_physical_operator const& op,
                             std::vector<const cudf::column*>& out)
{
  if (op.type == sirius::op::SiriusPhysicalOperatorType::VECTOR_CLUSTER_LABEL) {
    out.push_back(op.Cast<sirius::op::sirius_physical_vector_cluster_label>().centroids());
  }
  for (auto const& child : op.get_children()) {
    collect_label_centroids(child.get(), out);
  }
}

}  // namespace

std::string register_statement_clustering(duckdb::ClientContext& context,
                                          duckdb::SiriusContext& ctx,
                                          duckdb::DuckTableEntry& table,
                                          const std::string& column,
                                          std::int64_t dim,
                                          const std::string& metric,
                                          std::int64_t n_clusters)
{
  auto const table_rows = static_cast<std::int64_t>(table.GetStorage().GetTotalRows());
  statement_clustering spec;
  spec.catalog    = table.ParentCatalog().GetName().GetIdentifierName();
  spec.schema     = table.ParentSchema().name.GetIdentifierName();
  spec.table      = table.name.GetIdentifierName();
  spec.column     = column;
  spec.dim        = dim;
  spec.metric     = metric;
  spec.n_clusters = resolve_n_clusters(n_clusters, std::max<std::int64_t>(table_rows, 1));
  spec.name = "__sirius_statement_" + std::to_string(context.GetConnectionId()) + "_" + spec.table +
              "_" + column + "_" + metric;

  auto gpu_spaces =
    ctx.get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
  if (gpu_spaces.empty()) { throw std::runtime_error("vector join: no GPU memory space"); }
  auto* space = const_cast<cucascade::memory::memory_space*>(gpu_spaces.front());
  device_context_guard device_guard{space->get_device_id()};
  auto stream = cudf::get_default_stream();
  auto values = cudf::make_numeric_column(cudf::data_type{cudf::type_id::FLOAT32},
                                          static_cast<cudf::size_type>(spec.n_clusters * dim),
                                          cudf::mask_state::UNALLOCATED,
                                          stream,
                                          space->get_default_allocator());
  CUDF_CUDA_TRY(cudaMemsetAsync(values->mutable_view().data<float>(),
                                0,
                                static_cast<std::size_t>(spec.n_clusters * dim) * sizeof(float),
                                stream.get()));
  cudf::numeric_scalar<std::int32_t> const zero(0, true, stream);
  cudf::numeric_scalar<std::int32_t> const width(static_cast<std::int32_t>(dim), true, stream);
  auto offsets = cudf::sequence(static_cast<cudf::size_type>(spec.n_clusters + 1),
                                zero,
                                width,
                                stream,
                                space->get_default_allocator());
  auto zeros   = cudf::make_lists_column(static_cast<cudf::size_type>(spec.n_clusters),
                                         std::move(offsets),
                                         std::move(values),
                                         0,
                                         rmm::device_buffer{});
  stream.sync();

  kmeans_fit_request req;
  req.name    = spec.name;
  req.catalog = spec.catalog;
  req.schema  = spec.schema;
  req.table   = spec.table;
  req.column  = column;
  req.dim     = dim;
  req.metric  = metric;
  std::lock_guard<std::mutex> lock(registry_mutex());
  for (auto it = registry().begin(); it != registry().end();) {
    it = it->second.name == spec.name || it->second.entry.expired() ? registry().erase(it)
                                                                    : std::next(it);
  }
  auto const* key = zeros.get();
  store_clustering(ctx, req, std::move(zeros), table_rows, spec.n_clusters);
  spec.entry = ctx.get_cuvs_index_cache().find(spec.name);
  registry().emplace(key, std::move(spec));
  return req.name;
}

void run_statement_fits(duckdb::ClientContext& context,
                        duckdb::SiriusContext& ctx,
                        sirius::op::sirius_physical_operator& plan)
{
  std::vector<const cudf::column*> used;
  collect_label_centroids(plan, used);
  for (auto const* centroids : used) {
    statement_clustering spec;
    {
      std::lock_guard<std::mutex> lock(registry_mutex());
      auto const* live = live_registration(centroids);
      if (live == nullptr) { continue; }
      spec = *live;
    }
    auto const t0 = std::chrono::steady_clock::now();
    auto& entry = duckdb::Catalog::GetEntry(context,
                                            duckdb::CatalogType::TABLE_ENTRY,
                                            duckdb::QualifiedName(duckdb::Identifier(spec.catalog),
                                                                  duckdb::Identifier(spec.schema),
                                                                  duckdb::Identifier(spec.table)));
    auto* table = dynamic_cast<duckdb::DuckTableEntry*>(&entry);
    if (table == nullptr) {
      throw std::runtime_error("vector join: '" + spec.table + "' is no longer a stored table");
    }
    auto const physical   = table->GetColumn(duckdb::Identifier(spec.column)).Physical().index;
    auto const table_rows = static_cast<std::int64_t>(table->GetStorage().GetTotalRows());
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
    std::unique_ptr<cudf::column> fitted;
    auto const result =
      fit_centroids_on_rows(ctx, req, sample.rows, sample.n_rows, table_rows, fitted);
    if (fitted->size() != centroids->size() ||
        fitted->child(cudf::lists_column_view::child_column_index).size() !=
          centroids->child(cudf::lists_column_view::child_column_index).size()) {
      throw std::runtime_error("vector join: the fit of '" + spec.name +
                               "' has a different shape than its plan");
    }
    // The plan's operators borrow this column; its values are replaced, not the column.
    auto const& to   = centroids->child(cudf::lists_column_view::child_column_index);
    auto const& from = fitted->child(cudf::lists_column_view::child_column_index);
    CUDF_CUDA_TRY(cudaMemcpy(const_cast<float*>(to.view().data<float>()),
                             from.view().data<float>(),
                             static_cast<std::size_t>(from.size()) * sizeof(float),
                             cudaMemcpyDeviceToDevice));
    double const train_seconds = seconds_since(t1);
    {
      std::lock_guard<std::mutex> lock(registry_mutex());
      if (auto* live = live_registration(centroids)) { live->fitted = true; }
    }
    SIRIUS_LOG_INFO(
      "[vector_join] fitted {} clusters of '{}' in the statement on {} of its {} rows, read in {} "
      "windows of {} ({:.3f} s), k-means {:.3f} s",
      result.n_clusters,
      spec.table,
      result.train_rows,
      table_rows,
      sample.windows,
      sample.window_rows,
      sample.seconds,
      train_seconds);
    if (std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
      std::fprintf(stderr,
                   "[vecjoin-phase] %-22s %8.3f s: %lld clusters on %lld of %lld rows read in "
                   "%lld windows of %lld (%.3f s), k-means %.3f s\n",
                   "statement fit",
                   seconds_since(t0),
                   static_cast<long long>(result.n_clusters),
                   static_cast<long long>(result.train_rows),
                   static_cast<long long>(table_rows),
                   static_cast<long long>(sample.windows),
                   static_cast<long long>(sample.window_rows),
                   sample.seconds,
                   train_seconds);
    }
  }
}

bool statement_centroids_unfitted(const cudf::column* centroids)
{
  std::lock_guard<std::mutex> lock(registry_mutex());
  auto const* live = live_registration(centroids);
  return live != nullptr && !live->fitted;
}

}  // namespace sirius::vss
