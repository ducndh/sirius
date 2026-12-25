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

#include "vss/kmeans_functions.hpp"

#include "cuda/vss/cudf_raft_interop.hpp"
#include "data/data_batch_utils.hpp"
#include "downgrade/downgrade_executor.hpp"
#include "duckdb/common/exception.hpp"
#include "log/logging.hpp"
#include "pipeline/batch_lock_utils.hpp"
#include "scan_manager/sirius_scan_manager.hpp"
#include "sirius_context.hpp"
#include "telemetry/data_batch_probe.hpp"
#include "vss/bound_gemm.hpp"
#include "vss/cluster_fold.hpp"
#include "vss/cluster_lists.hpp"
#include "vss/cuvs_index_cache.hpp"
#include "vss/device_context_guard.hpp"
#include "vss/distance_metric.hpp"
#include "vss/pinned_column.hpp"
#include "vss/sirius_physical_vector_join_stream.hpp"
#include "vss/vector_join_binding.hpp"
#include "vss/vector_search_internal.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/filling.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>

#include <raft/core/device_resources.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/mr/pinned_host_memory_resource.hpp>

#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/cudf/host_table.hpp>
#include <cucascade/memory/column_metadata.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace sirius::vss {

namespace {

/// Handles every kmeans function needs before it can touch the rows it reads: a pinned column, or
/// the chunks a statement scanned itself (`chunks`, with no pin).
struct kmeans_context {
  cucascade::memory::memory_space* space;
  const cucascade::memory::memory_space* host_space;
  std::shared_ptr<const scan_manager::pinned_entry> pin;
  int target_gpu;
  op::vector_chunk_source* chunks{nullptr};

  [[nodiscard]] std::int64_t n_rows() const
  {
    if (pin) { return static_cast<std::int64_t>(pin->num_rows); }
    std::int64_t rows = 0;
    for (std::size_t i = 0; i < chunks->num_chunks(); ++i) {
      rows += static_cast<std::int64_t>(chunks->chunk_rows(i));
    }
    return rows;
  }
  [[nodiscard]] std::size_t n_chunks(const std::string& column) const
  {
    return pin ? pinned_column_chunk_count(*pin, column) : chunks->num_chunks();
  }
  /// Scanned chunks the engine may have moved off the device count as host rows: staging them
  /// can be a copy across PCIe.
  [[nodiscard]] cucascade::memory::Tier tier() const
  {
    if (pin) { return pin->tier; }
    return chunks->is_streaming() ? cucascade::memory::Tier::HOST : cucascade::memory::Tier::GPU;
  }
  [[nodiscard]] std::optional<pinned_rows_map> map_rows(const std::string& column,
                                                        std::int64_t dim,
                                                        ::cuda::stream_ref stream,
                                                        rmm::device_async_resource_ref mr) const
  {
    if (!pin) { return std::nullopt; }
    return map_pinned_rows(*pin, column, dim, *space, stream, mr);
  }
  [[nodiscard]] staged_pinned_chunk stage(const std::string& column,
                                          std::size_t i,
                                          ::cuda::stream_ref stream,
                                          const telemetry::batch_telemetry_info& telemetry) const
  {
    if (pin) { return stage_pinned_column_chunk(*pin, column, i, *space, stream, telemetry); }
    auto staged = std::make_shared<op::staged_vector_chunk>(chunks->stage(i, *space, stream));
    staged_pinned_chunk out;
    out.view = staged->view;
    out.keep = std::move(staged);
    return out;
  }
};

/// A walk over a kmeans_context's chunks: a pinned column's, prefetching the next HOST-tier chunk
/// (pinned_chunk_walk), or a statement's own, staged one at a time.
class context_chunk_walk {
 public:
  context_chunk_walk(const kmeans_context& c,
                     const std::string& column,
                     ::cuda::stream_ref stream,
                     const telemetry::batch_telemetry_info& telemetry)
    : _c(c), _column(column), _stream(stream), _telemetry(telemetry)
  {
    if (c.pin) { _pin_walk.emplace(*c.pin, column, *c.space, stream, telemetry); }
  }
  [[nodiscard]] staged_pinned_chunk take(std::size_t i)
  {
    return _pin_walk ? _pin_walk->take(i) : _c.stage(_column, i, _stream, _telemetry);
  }
  void prefetch_after(std::size_t i)
  {
    if (_pin_walk) { _pin_walk->prefetch_after(i); }
  }
  void prefetch_after_async(std::size_t i)
  {
    if (_pin_walk) { _pin_walk->prefetch_after_async(i); }
  }

 private:
  const kmeans_context& _c;
  std::string _column;
  ::cuda::stream_ref _stream;
  const telemetry::batch_telemetry_info& _telemetry;
  std::optional<pinned_chunk_walk> _pin_walk;
};

kmeans_context resolve_context(duckdb::SiriusContext& ctx,
                               const std::string& fn,
                               const std::string& catalog,
                               const std::string& schema,
                               const std::string& table,
                               sirius::duckdb_table_identity const& table_identity)
{
  auto& memory_manager = ctx.get_memory_manager();
  auto gpu_spaces      = memory_manager.get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
  if (gpu_spaces.empty()) {
    throw duckdb::InvalidInputException(fn + ": no GPU memory space available");
  }
  auto host_spaces = memory_manager.get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
  if (host_spaces.empty()) {
    throw duckdb::InvalidInputException(fn + ": no HOST memory space available");
  }

  auto pin = ctx.get_scan_manager().find_pinned_entry_for_duckdb_table(
    catalog, schema, table, table_identity);
  if (pin == nullptr) {
    throw duckdb::InvalidInputException(fn + ": table '" + table +
                                        "' must be pinned (GPU or HOST tier)");
  }

  auto* space = const_cast<cucascade::memory::memory_space*>(gpu_spaces.front());
  return kmeans_context{space, host_spaces.front(), pin, space->get_device_id()};
}

/// The clustering stored under @p name, or nullptr when the name is free or holds something
/// that is not a clustering.
std::shared_ptr<const pinned_index_entry> find_clustering_entry(duckdb::SiriusContext& ctx,
                                                                const std::string& name)
{
  auto entry = ctx.get_cuvs_index_cache().find(name);
  if (entry == nullptr || entry->meta.kind != index_kind::kmeans_centroids) { return nullptr; }
  return entry;
}

/// The centroids @p entry holds, sharing ownership of it; nullptr when it is null or holds none.
std::shared_ptr<const cudf::column> centroids_of(std::shared_ptr<const pinned_index_entry> entry)
{
  if (entry == nullptr) { return nullptr; }
  auto const* held = entry->index_as<std::unique_ptr<cudf::column>>();
  if (held == nullptr) { return nullptr; }
  return {std::move(entry), held->get()};
}

/// The lists live beside their clustering under a derived name, so re-fitting the clustering
/// can drop them without the cache knowing the two are related.
std::string lists_key(const std::string& clustering) { return clustering + "::lists"; }

/// SIRIUS_VSS_EXACT_COPY=1: FLOAT16 and INT8 lists keep their own FP32 copy instead of reading the
/// pin.
bool exact_copy_asked()
{
  auto const* v = std::getenv("SIRIUS_VSS_EXACT_COPY");
  return v != nullptr && std::string_view{v} == "1";
}

/// SIRIUS_VSS_ONE_LIST_FAST=0: one cluster is fitted by k-means and its list built the way many
/// are (labels, a counting sort, a gather and a scatter per chunk), to compare against.
bool one_list_fast()
{
  auto const* v = std::getenv("SIRIUS_VSS_ONE_LIST_FAST");
  return v == nullptr || std::string_view{v} != "0";
}

/// Pinned host memory a kernel reads and writes in place, through the same pointer.
rmm::device_async_resource_ref mapped_host_resource()
{
  static rmm::mr::pinned_host_memory_resource mr;
  return mr;
}

}  // namespace

std::shared_ptr<const cudf::column> find_clustering_centroids(duckdb::SiriusContext& ctx,
                                                              const std::string& name)
{
  return centroids_of(find_clustering_entry(ctx, name));
}

namespace {

/// The fit of run_kmeans_fit over the rows @p c reads, into @p centroids. @p erase_named drops the
/// clustering of that name, and its lists, before the fit reserves its memory.
kmeans_fit_result fit_centroids(duckdb::SiriusContext& ctx,
                                const std::string& fn,
                                const kmeans_fit_request& req,
                                const kmeans_context& c,
                                bool erase_named,
                                std::unique_ptr<cudf::column>& centroids)
{
  device_context_guard device_guard{c.target_gpu};
  // The centroids outlive this call by design -- they stay in the index cache until the session
  // ends. rmm::device_buffer records the stream it was allocated on and deallocates on that same
  // stream, so an owned stream here would be destroyed long before the cache frees the column,
  // and the free would run on a dead stream. The default stream outlives both.
  auto stream = cudf::get_default_stream();

  auto const n_rows = c.n_rows();
  if (n_rows == 0) {
    throw duckdb::InvalidInputException(fn + ": table '" + req.table + "' is empty");
  }

  auto const metric = ann_distance_type_from_metric(req.metric);
  // Rows as the centroids: every row, in table order, row i becoming cluster i, and no training.
  // What lets centroids kept in a table -- a clustering fitted earlier, the one a corpus was
  // labelled with -- come back in a later session exactly as they were.
  auto const n_clusters =
    req.spec.rows_are_centroids ? n_rows : resolve_n_clusters(req.spec.n_clusters, n_rows);
  auto train_rows = req.spec.rows_are_centroids
                      ? n_rows
                      : resolve_train_rows(req.spec.train_rows, n_rows, n_clusters, req.dim);

  // Over-reserved to cover the sample, the concatenated copy train_centroids makes of it, and
  // k-means' own scratch; shrunk to the centroids alone once the fit is done.
  auto const vec_bytes = static_cast<std::size_t>(req.dim) * sizeof(float);
  auto const fixed_bytes =
    static_cast<std::size_t>(n_clusters) * vec_bytes * 2 + (std::size_t{1} << 20);
  auto const footprint_of = [&](std::int64_t rows) {
    return static_cast<std::size_t>(rows) * vec_bytes * 3 + fixed_bytes;
  };

  auto& index_cache = ctx.get_cuvs_index_cache();
  // Free the old clustering's reservation before asking for the new one, so re-fitting under
  // the same name does not have to fit both at once.
  if (erase_named) {
    index_cache.erase(req.name);
    index_cache.erase(lists_key(req.name));
  }
  auto reservation = index_cache.reserve_index_memory(footprint_of(train_rows), c.target_gpu);
  // The default sample shrinks to what the device can train on, down to 32 a centroid; the rows it
  // took are what the function reports. A sample asked for is not shrunk.
  constexpr std::int64_t kMinRowsPerCentroid = 32;
  if (!reservation && req.spec.train_rows <= 0) {
    auto const room =
      static_cast<std::size_t>(0.9 * static_cast<double>(c.space->get_available_memory()));
    auto const fit_rows =
      room > fixed_bytes ? static_cast<std::int64_t>((room - fixed_bytes) / (vec_bytes * 3)) : 0;
    if (fit_rows >= std::min(n_rows, n_clusters * kMinRowsPerCentroid)) {
      train_rows  = std::min(train_rows, fit_rows);
      reservation = index_cache.reserve_index_memory(footprint_of(train_rows), c.target_gpu);
    }
  }
  if (!reservation) {
    throw duckdb::InvalidInputException(
      fn + ": not enough free GPU memory to train " + std::to_string(n_clusters) +
      " centroids: need ~" +
      std::to_string(footprint_of(req.spec.train_rows > 0
                                    ? train_rows
                                    : std::min(n_rows, n_clusters * kMinRowsPerCentroid)) >>
                     20) +
      " MiB");
  }
  // The reservation is the admission check for the training footprint; the centroids themselves
  // are ordinary GPU memory the cache entry owns, so they are drawn from the space, not from it.
  auto const reserved_bytes = reservation->size();
  reservation.reset();
  auto const mr = c.space->get_default_allocator();

  telemetry::batch_telemetry_info const telemetry_info{};
  auto const n_chunks = c.n_chunks(req.column);

  std::int64_t sampled = 0;
  {
    // Each chunk is staged, reduced to its share of the sample, and released before the next
    // is staged, so a corpus larger than device memory can still be clustered.
    std::vector<std::unique_ptr<cudf::column>> samples;
    auto const share = [&](std::int64_t rows) {
      auto const take = std::min<std::int64_t>(rows, ((train_rows * rows) + n_rows - 1) / n_rows);
      return std::min<std::int64_t>(take, train_rows - sampled);
    };
    // A host-tier pin gives up its sample in place: the device reads the strided rows through the
    // pin's mapping. They are a few percent of the column, which staging moved whole to take them.
    // One cluster's few hundred rows are read so on either tier, without a sync per chunk.
    bool const one_mean = n_clusters == 1 && !req.spec.rows_are_centroids && one_list_fast();
    auto const map      = c.tier() == cucascade::memory::Tier::HOST || one_mean
                            ? c.map_rows(req.column, req.dim, stream, mr)
                            : std::nullopt;
    for (std::size_t i = 0; map && i < n_chunks; ++i) {
      auto const first = map->chunk_first_row[i];
      auto const rows  = map->chunk_first_row[i + 1] - first;
      if (rows == 0) { continue; }
      auto const take = share(rows);
      if (take <= 0) { break; }
      auto const pick = strided_row_sample(rows, take, req.spec.seed);
      samples.push_back(gather_pinned_rows(
        map->view(), first + pick.start, pick.stride, pick.count, req.dim, stream, mr));
      sampled += take;
    }
    for (std::size_t i = 0; !map && i < n_chunks; ++i) {
      auto staged     = c.stage(req.column, i, stream, telemetry_info);
      auto const rows = static_cast<std::int64_t>(staged.view.size());
      if (rows == 0) { continue; }

      auto const take = share(rows);
      if (take <= 0) { break; }
      samples.push_back(sample_vector_rows(staged.view, take, req.spec.seed, stream, mr));
      // The sample borrows the staged chunk, which this iteration is about to release.
      stream.sync();
      sampled += take;
    }
    if (samples.empty()) {
      throw duckdb::InvalidInputException(fn + ": column '" + req.column + "' has no rows");
    }

    std::vector<cudf::column_view> views;
    views.reserve(samples.size());
    for (auto const& s : samples) {
      views.push_back(s->view());
    }

    if (req.spec.rows_are_centroids) {
      // A sample of every row is the chunk itself, so the chunks in pin order are the centroids.
      if (sampled != n_rows) {
        throw std::runtime_error(fn + ": took " + std::to_string(sampled) + " of " +
                                 std::to_string(n_rows) + " rows as centroids");
      }
      centroids =
        views.size() == 1 ? std::move(samples.front()) : cudf::concatenate(views, stream, mr);
    } else if (one_mean) {
      // One centroid settles on the sample's mean; k-means' iterations find nothing else.
      centroids = mean_centroid(views, req.dim, stream, mr);
    } else {
      // Both counts are already resolved against the full table; passing them through stops
      // train_centroids from re-deriving them from the sample it is handed.
      clustering_spec spec = req.spec;
      spec.n_clusters      = n_clusters;
      spec.train_rows      = sampled;
      spec.metric          = metric;
      centroids            = train_centroids(views, req.dim, spec, stream, mr);
    }
  }
  (void)reserved_bytes;
  return kmeans_fit_result{n_clusters, req.dim, sampled, n_rows};
}

}  // namespace

void store_clustering(duckdb::SiriusContext& ctx,
                      const kmeans_fit_request& req,
                      std::unique_ptr<cudf::column> centroids,
                      std::int64_t n_rows,
                      std::int64_t n_clusters)
{
  auto& index_cache = ctx.get_cuvs_index_cache();
  index_metadata meta;
  meta.kind           = index_kind::kmeans_centroids;
  meta.catalog_name   = req.catalog;
  meta.schema_name    = req.schema;
  meta.table_name     = req.table;
  meta.column_name    = req.column;
  meta.dim            = req.dim;
  meta.num_rows       = n_rows;
  meta.n_lists        = n_clusters;
  meta.metric         = ann_distance_type_from_metric(req.metric);
  meta.resident_bytes = static_cast<std::size_t>(centroids->size()) * sizeof(float);
  index_cache.insert(
    req.name, std::move(meta), make_cuvs_index(std::move(centroids)), rmm::cuda_stream{});
}

kmeans_fit_result run_kmeans_fit(duckdb::SiriusContext& ctx, const kmeans_fit_request& req)
{
  static const std::string fn = "sirius_kmeans_fit";
  auto const c = resolve_context(ctx, fn, req.catalog, req.schema, req.table, req.table_identity);
  device_context_guard device_guard{c.target_gpu};
  std::unique_ptr<cudf::column> centroids;
  auto const fitted = fit_centroids(ctx, fn, req, c, /*erase_named=*/true, centroids);
  store_clustering(ctx, req, std::move(centroids), fitted.n_rows, fitted.n_clusters);
  return fitted;
}

namespace {

/// How long a fit waits for other work to release device memory, and how often it checks for a
/// cancel while it waits.
constexpr std::chrono::seconds kMaxDeviceWait{600};
constexpr std::chrono::milliseconds kDeviceWaitSlice{50};

}  // namespace

kmeans_fit_result fit_centroids_on_rows(duckdb::SiriusContext& ctx,
                                        const kmeans_fit_request& req,
                                        std::vector<float> const& rows,
                                        std::int64_t n_rows,
                                        std::int64_t table_rows,
                                        ::cuda::stream_ref stream,
                                        std::unique_ptr<cudf::column>& centroids,
                                        std::function<bool()> const& cancelled)
{
  static const std::string fn = "vector join";
  auto gpu_spaces =
    ctx.get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
  if (gpu_spaces.empty()) {
    throw duckdb::InvalidInputException(fn + ": no GPU memory space available");
  }
  if (n_rows <= 0 || static_cast<std::int64_t>(rows.size()) < n_rows * req.dim) {
    throw duckdb::InvalidInputException(fn + ": no rows to fit a clustering on");
  }
  auto* space = const_cast<cucascade::memory::memory_space*>(gpu_spaces.front());
  device_context_guard device_guard{space->get_device_id()};

  auto const n_clusters = resolve_n_clusters(req.spec.n_clusters, n_rows);
  auto train_rows       = resolve_train_rows(
    req.spec.train_rows > 0 ? req.spec.train_rows : n_rows, n_rows, n_clusters, req.dim);
  kmeans_fit_result result{n_clusters, req.dim, train_rows, table_rows};
  result.rows_before_shrink = train_rows;
  // The admission check of fit_centroids: the sample, train_centroids' copy of it and its scratch.
  auto const vec_bytes = static_cast<std::size_t>(req.dim) * sizeof(float);
  auto const fixed_bytes =
    static_cast<std::size_t>(n_clusters) * vec_bytes * 2 + (std::size_t{1} << 20);
  auto const footprint_of = [&](std::int64_t r) {
    return static_cast<std::size_t>(r) * vec_bytes * 3 + fixed_bytes;
  };
  constexpr std::int64_t kMinRowsPerCentroid = 32;
  auto const min_rows                        = std::min(n_rows, n_clusters * kMinRowsPerCentroid);
  auto const need                            = footprint_of(train_rows);

  auto const t0    = std::chrono::steady_clock::now();
  auto reservation = space->make_reservation_or_null(need);
  if (!reservation) {
    std::unique_ptr<cucascade::memory::reservation> granted;
    std::mutex granted_mutex;
    result.downgraded_bytes = ctx.get_downgrade_executor(space->get_id())
                                .request_downgrade([&]() {
                                  std::lock_guard<std::mutex> lock(granted_mutex);
                                  if (!granted) {
                                    auto res = space->make_reservation_or_null(need);
                                    if (res && res->size() >= need) { granted = std::move(res); }
                                  }
                                  return granted != nullptr;
                                })
                                .get();
    {
      std::lock_guard<std::mutex> lock(granted_mutex);
      reservation = std::move(granted);
    }
    // Nothing left to spill: wait for reservations to be released, in slices so the statement can
    // be cancelled, for at most kMaxDeviceWait; with none outstanding, take what there is.
    while (!reservation) {
      if (cancelled && cancelled()) { throw duckdb::InterruptException(); }
      if (space->get_active_reservation_count() == 0) {
        reservation = space->make_reservation_upto(need);
        break;
      }
      auto const waited = std::chrono::steady_clock::now() - t0;
      if (waited >= kMaxDeviceWait) {
        throw duckdb::InvalidInputException(
          fn + ": waited " +
          std::to_string(std::chrono::duration_cast<std::chrono::seconds>(waited).count()) +
          " s for " + std::to_string(need >> 20) +
          " MiB of GPU memory to fit the centroids while other work held it; run the statement "
          "when the device is less busy");
      }
      std::this_thread::sleep_for(kDeviceWaitSlice);
      reservation = space->make_reservation_or_null(need);
    }
  }
  result.admission_seconds =
    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  auto const granted_bytes = reservation ? reservation->size() : std::size_t{0};
  if (granted_bytes < need) {
    auto const fit_rows =
      granted_bytes > fixed_bytes
        ? static_cast<std::int64_t>((granted_bytes - fixed_bytes) / (vec_bytes * 3))
        : std::int64_t{0};
    if (fit_rows < min_rows) {
      throw duckdb::InvalidInputException(
        fn + ": not enough GPU memory to train " + std::to_string(n_clusters) +
        " centroids after spilling and waiting: need ~" +
        std::to_string(footprint_of(min_rows) >> 20) + " MiB, granted " +
        std::to_string(granted_bytes >> 20) + " MiB");
    }
    train_rows = std::min(train_rows, fit_rows);
  }
  result.train_rows = train_rows;
  auto* allocator   = reservation->get_memory_resource_of<cucascade::memory::Tier::GPU>();
  if (allocator == nullptr ||
      !allocator->attach_reservation_to_tracker(stream, std::move(reservation))) {
    throw duckdb::InvalidInputException(fn + ": failed to bind the fit to its reservation");
  }
  struct release_on_exit {
    cucascade::memory::reservation_aware_resource_adaptor* allocator;
    ::cuda::stream_ref stream;
    ~release_on_exit() { allocator->reset_stream_reservation(stream); }
  } release{allocator, stream};
  auto const mr = space->get_default_allocator();

  // The rows trained on: every one, or an even stride through them when the device took fewer.
  auto values = cudf::make_numeric_column(cudf::data_type{cudf::type_id::FLOAT32},
                                          static_cast<cudf::size_type>(train_rows * req.dim),
                                          cudf::mask_state::UNALLOCATED,
                                          stream,
                                          mr);
  auto* out   = values->mutable_view().data<float>();
  if (train_rows == n_rows) {
    CUDF_CUDA_TRY(cudaMemcpyAsync(out,
                                  rows.data(),
                                  static_cast<std::size_t>(n_rows) * vec_bytes,
                                  cudaMemcpyHostToDevice,
                                  stream.get()));
  } else {
    std::vector<float> picked(static_cast<std::size_t>(train_rows * req.dim));
    for (std::int64_t i = 0; i < train_rows; ++i) {
      auto const from = (i * n_rows) / train_rows;
      std::memcpy(picked.data() + i * req.dim, rows.data() + from * req.dim, vec_bytes);
    }
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      out, picked.data(), picked.size() * sizeof(float), cudaMemcpyHostToDevice, stream.get()));
    stream.sync();
  }
  cudf::numeric_scalar<std::int32_t> const zero(0, true, stream);
  cudf::numeric_scalar<std::int32_t> const width(static_cast<std::int32_t>(req.dim), true, stream);
  auto offsets =
    cudf::sequence(static_cast<cudf::size_type>(train_rows + 1), zero, width, stream, mr);
  auto sample          = cudf::make_lists_column(static_cast<cudf::size_type>(train_rows),
                                        std::move(offsets),
                                        std::move(values),
                                        0,
                                        cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
  clustering_spec spec = req.spec;
  spec.n_clusters      = n_clusters;
  spec.train_rows      = train_rows;
  spec.metric          = ann_distance_type_from_metric(req.metric);
  centroids =
    train_centroids(std::vector<cudf::column_view>{sample->view()}, req.dim, spec, stream, mr);
  stream.sync();
  return result;
}

std::unique_ptr<cucascade::host_data_representation> run_kmeans_assign(
  duckdb::SiriusContext& ctx, const kmeans_assign_request& req)
{
  static const std::string fn = "sirius_kmeans_assign";
  auto const c = resolve_context(ctx, fn, req.catalog, req.schema, req.table, req.table_identity);
  device_context_guard device_guard{c.target_gpu};
  rmm::cuda_stream stream_owner;
  ::cuda::stream_ref stream = stream_owner;
  auto const mr             = c.space->get_default_allocator();

  auto const entry = find_clustering_entry(ctx, req.clustering);
  if (entry == nullptr) {
    throw duckdb::InvalidInputException(fn + ": no clustering named '" + req.clustering +
                                        "'; run sirius_kmeans_fit first");
  }
  if (entry->meta.dim != req.dim) {
    throw duckdb::InvalidInputException(fn + ": clustering '" + req.clustering +
                                        "' is over FLOAT[" + std::to_string(entry->meta.dim) +
                                        "] vectors but column '" + req.column + "' is FLOAT[" +
                                        std::to_string(req.dim) + "]");
  }
  auto const centroids = centroids_of(entry);
  if (centroids == nullptr) {
    throw duckdb::InvalidInputException(fn + ": clustering '" + req.clustering +
                                        "' holds no centroids");
  }

  telemetry::batch_telemetry_info const telemetry_info{};
  auto const n_chunks = pinned_column_chunk_count(*c.pin, req.column);

  raft::device_resources res{stream};
  std::vector<std::unique_ptr<cudf::column>> row_ids;
  std::vector<std::unique_ptr<cudf::column>> cluster_ids;
  std::vector<std::unique_ptr<cudf::column>> distances;
  std::int64_t base = 0;
  for (std::size_t i = 0; i < n_chunks; ++i) {
    auto staged =
      stage_pinned_column_chunk(*c.pin, req.column, i, *c.space, stream, telemetry_info);
    auto const rows = static_cast<std::int64_t>(staged.view.size());
    if (rows == 0) { continue; }

    auto assignment = assign_to_centroids(
      res, staged.view, centroids->view(), req.dim, req.spec, base, entry->meta.metric, stream, mr);
    // The assignment reads the staged chunk, which is released at the end of this iteration.
    stream.sync();
    row_ids.push_back(std::move(assignment.row_ids));
    cluster_ids.push_back(std::move(assignment.cluster_ids));
    distances.push_back(std::move(assignment.distances));
    base += rows;
  }
  if (row_ids.empty()) {
    throw duckdb::InvalidInputException(fn + ": column '" + req.column + "' has no rows");
  }

  auto merge = [&](std::vector<std::unique_ptr<cudf::column>> const& parts) {
    if (parts.size() == 1) {
      return std::make_unique<cudf::column>(parts.front()->view(), stream, mr);
    }
    std::vector<cudf::column_view> views;
    views.reserve(parts.size());
    for (auto const& p : parts) {
      views.push_back(p->view());
    }
    return cudf::concatenate(views, stream, mr);
  };

  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(merge(row_ids));
  columns.push_back(merge(cluster_ids));
  columns.push_back(merge(distances));
  auto table = std::make_unique<cudf::table>(std::move(columns));

  return vss_table_to_host(*c.space, *c.host_space, stream, std::move(table));
}

std::shared_ptr<const cluster_lists> find_cluster_lists(duckdb::SiriusContext& ctx,
                                                        const std::string& clustering)
{
  auto entry = ctx.get_cuvs_index_cache().find(lists_key(clustering));
  if (entry == nullptr || entry->meta.kind != index_kind::cluster_lists) { return nullptr; }
  auto const* lists = entry->index_as<cluster_lists>();
  return {std::move(entry), lists};
}

namespace {

/// Whether @p lists were built from the pin that stands for (@p catalog, @p schema, @p table) now.
/// After an unpin and re-pin, or a pin_table that replaced the entry, they describe rows the table
/// may no longer hold; its snapshot identity tells the new pin apart even at the old one's address.
bool built_from_current_pin(duckdb::ClientContext& context,
                            duckdb::SiriusContext& ctx,
                            cluster_lists const& lists,
                            const std::string& catalog,
                            const std::string& schema,
                            const std::string& table)
{
  auto const pin = ctx.get_scan_manager().find_pinned_entry_for_duckdb_table(
    catalog, schema, table, pinned_table_identity(context, catalog, schema, table));
  return pin != nullptr && lists.pin_snapshot.lock() == pin->snapshot_identity;
}

}  // namespace

std::optional<exact_lists_choice> find_exact_lists(duckdb::ClientContext& context,
                                                   duckdb::SiriusContext& ctx,
                                                   const std::string& catalog,
                                                   const std::string& schema,
                                                   const std::string& table,
                                                   const std::string& column,
                                                   bool cosine,
                                                   std::int64_t n_rows,
                                                   std::int64_t min_clusters,
                                                   bool float_rows_only,
                                                   bool int8_ok)
{
  std::optional<exact_lists_choice> found;
  for (auto const& name : ctx.get_cuvs_index_cache().names_on_column(
         catalog, schema, table, column, index_kind::kmeans_centroids)) {
    auto const lists = find_cluster_lists(ctx, name);
    if (lists == nullptr) { continue; }
    // Lists of an earlier pin can never serve again: drop them, and a statement that wants lists
    // builds its own from the pin as it is.
    if (!built_from_current_pin(context, ctx, *lists, catalog, schema, table)) {
      erase_cluster_lists(ctx, name);
      continue;
    }
    if (lists->n_rows != n_rows || lists->unit_rows != cosine) { continue; }
    bool const exact = lists->encoding == list_encoding::float32 ||
                       (lists->encoding == list_encoding::uint8 && !float_rows_only) ||
                       (lists->encoding == list_encoding::float16 && lists->has_exact_rows() &&
                        bound_filter_f16_supports(lists->dim)) ||
                       (lists->encoding == list_encoding::int8 && int8_ok && !float_rows_only &&
                        lists->has_exact_rows() && lists->row_sq != nullptr &&
                        bound_filter_int8_supports(lists->dim, /*rescored=*/true));
    if (!exact) { continue; }
    auto const entry = find_clustering_entry(ctx, name);
    if (entry == nullptr) { continue; }
    auto const clusters = static_cast<std::int64_t>(lists->offsets.size()) - 1;
    if (clusters < min_clusters) { continue; }
    // A single list lowers its bound as it goes, which seeds it at any size.
    exact_lists_choice choice{
      name,
      entry->meta.n_lists,
      lists->encoding,
      lists->tier == cucascade::memory::Tier::GPU,
      clusters == 1 || (clusters > 0 && lists->offsets.back() <= clusters * 20 * kSeedSample)};
    if (clusters == 1) { return choice; }
    if (!found) { found = std::move(choice); }
  }
  return found;
}

std::optional<exact_lists_choice> find_named_lists(duckdb::ClientContext& context,
                                                   duckdb::SiriusContext& ctx,
                                                   const std::string& clustering,
                                                   const std::string& catalog,
                                                   const std::string& schema,
                                                   const std::string& table,
                                                   const std::string& column,
                                                   bool cosine,
                                                   std::int64_t n_rows)
{
  auto const on_column = ctx.get_cuvs_index_cache().names_on_column(
    catalog, schema, table, column, index_kind::kmeans_centroids);
  if (std::find(on_column.begin(), on_column.end(), clustering) == on_column.end()) {
    return std::nullopt;
  }
  auto const lists = find_cluster_lists(ctx, clustering);
  auto const entry = find_clustering_entry(ctx, clustering);
  if (lists == nullptr || entry == nullptr || lists->n_rows != n_rows ||
      lists->unit_rows != cosine ||
      !built_from_current_pin(context, ctx, *lists, catalog, schema, table)) {
    return std::nullopt;
  }
  auto const clusters = static_cast<std::int64_t>(lists->offsets.size()) - 1;
  return exact_lists_choice{
    clustering,
    entry->meta.n_lists,
    lists->encoding,
    lists->tier == cucascade::memory::Tier::GPU,
    clusters == 1 || (clusters > 0 && lists->offsets.back() <= clusters * 20 * kSeedSample)};
}

void erase_cluster_lists(duckdb::SiriusContext& ctx, const std::string& clustering)
{
  ctx.get_cuvs_index_cache().erase(lists_key(clustering));
}

std::size_t erase_lists_of_pin(duckdb::SiriusContext& ctx, scan_manager::pinned_entry const& pin)
{
  auto& cache       = ctx.get_cuvs_index_cache();
  auto const erased = cache.erase_built_from(pin.snapshot_identity, index_kind::cluster_lists);
  for (auto const& key : erased) {
    if (key.starts_with(kAutoClusteringPrefix)) {
      cache.erase(key.substr(0, key.size() - lists_key({}).size()));
    }
  }
  return erased.size();
}

namespace {

/// The refusals of run_kmeans_build_lists that come before any lists are dropped or built.
void check_lists_storage(const std::string& fn,
                         const kmeans_assign_request& req,
                         list_storage storage,
                         bool unit_rows)
{
  if (unit_rows && storage == list_storage::uint8) {
    throw duckdb::InvalidInputException(
      fn +
      ": metric => 'cosine' stores unit rows, which need storage => 'int8', 'float16' or "
      "'float32'");
  }
  // Byte rows are ranked by FP32 scores that nothing re-scores.
  if (storage == list_storage::uint8 && req.dim > kMaxByteRowsDim) {
    throw duckdb::InvalidInputException(fn +
                                        ": storage => 'uint8' needs a vector width of at most " +
                                        std::to_string(kMaxByteRowsDim) + ", not " +
                                        std::to_string(req.dim) + "; use 'float16' or 'float32'");
  }
  // INT8 and FLOAT16 lists only filter; exact answers come from the bounded search's FP32
  // re-check, which needs these widths. Without it every join would refuse the lists (INT8) or
  // answer from rounded rows (FLOAT16), so refuse here, before the old lists are dropped.
  if (storage == list_storage::int8 && !bound_filter_int8_supports(req.dim, /*rescored=*/true)) {
    throw duckdb::InvalidInputException(fn +
                                        ": storage => 'int8' needs a vector width that is a "
                                        "multiple of 16 and at most 15360, not " +
                                        std::to_string(req.dim) + "; use 'float16' or 'float32'");
  }
  if ((storage == list_storage::float16 || storage == list_storage::exact) &&
      !bound_filter_f16_supports(req.dim)) {
    throw duckdb::InvalidInputException(fn +
                                        ": storage => 'float16' needs a vector width that is "
                                        "a multiple of 16, not " +
                                        std::to_string(req.dim) + "; use 'float32'");
  }
}

/// The device admission check of lists of @p n_rows rows of @p vec_bytes in all: their footprint
/// reserved, and at least a quarter of the device, and 2 GiB, left after it. Lists on the device
/// are memory the engine cannot spill, so they go there only if what is left can still run joins
/// over them (one task over a 200k-row probe chunk at 16 probes needs ~1.4 GiB); squeezed in
/// tighter, a join's tasks run out of memory that nothing will free. Null when they do not fit.
std::unique_ptr<cucascade::memory::reservation> reserve_device_lists(cuvs_index_cache& index_cache,
                                                                     const kmeans_context& c,
                                                                     std::size_t vec_bytes,
                                                                     std::int64_t n_rows)
{
  auto const row_bytes = static_cast<std::size_t>(n_rows) * sizeof(std::int64_t);
  auto reservation     = index_cache.reserve_index_memory(
    vec_bytes + row_bytes + row_bytes / 2 + (std::size_t{1} << 24), c.target_gpu);
  auto const headroom = std::max<std::size_t>(std::size_t{2} << 30, c.space->get_max_memory() / 4);
  auto const reserved = reservation != nullptr;
  auto const left     = c.space->get_available_memory();
  if (reservation != nullptr && left < headroom) { reservation.reset(); }
  if (std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
    std::fprintf(stderr,
                 "[vecjoin-lists] device admission: %zu B of lists, reserved %d, %zu B left of "
                 "%zu B needed: %s\n",
                 vec_bytes,
                 static_cast<int>(reserved),
                 reserved ? left : std::size_t{0},
                 headroom,
                 reservation != nullptr ? "fits" : "does not fit");
  }
  return reservation;
}

/// The build of run_kmeans_build_lists over the rows @p c reads, under @p centroids (@p n_clusters
/// of them, fitted for @p centroid_metric), into @p lists. @p reserved_bytes is what its admission
/// check reserved.
cluster_lists_result build_lists(duckdb::SiriusContext& ctx,
                                 const std::string& fn,
                                 const kmeans_assign_request& req,
                                 list_storage storage,
                                 bool host_tier,
                                 bool unit_rows,
                                 const kmeans_context& c,
                                 const cudf::column* centroids,
                                 std::int64_t const n_clusters,
                                 cuvs::distance::DistanceType const centroid_metric,
                                 cluster_lists& lists,
                                 std::size_t& reserved_bytes,
                                 bool int8_if_float16 = false)
{
  device_context_guard device_guard{c.target_gpu};
  // The lists outlive this call in the index cache, and a device_buffer frees on the stream it
  // was allocated on, so the persistent buffers use the default stream (as the fit's centroids
  // do); per-chunk scratch uses the owned one.
  auto const persistent = cudf::get_default_stream();
  rmm::cuda_stream stream_owner;
  ::cuda::stream_ref stream = stream_owner;
  auto const mr             = c.space->get_default_allocator();
  auto& index_cache         = ctx.get_cuvs_index_cache();

  auto const n_rows = c.n_rows();
  auto const dim    = req.dim;
  if (n_rows == 0) {
    throw duckdb::InvalidInputException(fn + ": table '" + req.table + "' is empty");
  }
  // One list (the exact join's compact layout) holds every row in pin order: layout row r is pin
  // row r. It needs no labels, no sort, no index arrays and no gather or scatter, and pass 2 writes
  // each chunk's rows straight to their place.
  bool const one_list = n_clusters == 1 && one_list_fast();

  telemetry::batch_telemetry_info const telemetry_info{};
  auto const n_chunks = c.n_chunks(req.column);
  raft::device_resources res{stream};
  // Same switch as the join's phase timer; synchronizes, so only for attribution.
  auto const dbg = std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr;
  auto phase_t0  = std::chrono::steady_clock::now();
  auto phase     = [&](const char* name) {
    if (!dbg) { return; }
    stream.sync();
    auto const now = std::chrono::steady_clock::now();
    std::fprintf(stderr,
                 "[vecjoin-lists] %-18s %8.3f s\n",
                 name,
                 std::chrono::duration<double>(now - phase_t0).count());
    phase_t0 = now;
  };
  // An INT8 build's pieces, summed over chunks; each is bracketed by a synchronize under the
  // switch.
  double t_rotation = 0, t_rotate = 0, t_range = 0, t_code = 0;
  auto timed = [&](double& total, auto&& work) {
    if (!dbg) {
      work();
      return;
    }
    stream.sync();
    auto const t0 = std::chrono::steady_clock::now();
    work();
    stream.sync();
    total += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  };

  // Pass 1: every row's nearest centroid, to the host. 4 bytes a row, so even 100M rows is
  // 400 MB, and the host is where the counting sort below is cheapest to run deterministically.
  // Every row's label is written below, except that a single list labels nothing and its labels
  // are zero, so only then is zeroing them useful.
  std::unique_ptr<std::int32_t[]> labels;
  if (n_clusters == 1 && !one_list) {
    labels = std::make_unique<std::int32_t[]>(static_cast<std::size_t>(n_rows));
  } else if (!one_list) {
    labels = std::make_unique_for_overwrite<std::int32_t[]>(static_cast<std::size_t>(n_rows));
  }
  // Whether every component is a byte, counted while the chunks are resident anyway: that is
  // what decides if the lists may be stored as UINT8 without changing a single value. Rows too wide
  // to rank as bytes are treated as any others.
  bool const check_uint8 = !unit_rows && dim <= kMaxByteRowsDim &&
                           (storage == list_storage::automatic || storage == list_storage::uint8 ||
                            storage == list_storage::exact);
  // One list asked for as UINT8 over rows in host memory checks them in pass 2, as it codes them:
  // a pass of its own would copy every row across PCIe once more. A column that is not bytes is
  // then refused after the build rather than before it.
  bool const check_in_pass_2 = check_uint8 && one_list && storage == list_storage::uint8 &&
                               c.tier() != cucascade::memory::Tier::GPU;
  rmm::device_uvector<unsigned long long> non_uint8(1, stream, mr);
  CUDF_CUDA_TRY(cudaMemsetAsync(non_uint8.data(), 0, sizeof(unsigned long long), stream.get()));
  auto const refuse_non_uint8 = [&](unsigned long long count) {
    throw duckdb::InvalidInputException(fn + ": storage => 'uint8' needs every value of '" +
                                        req.column + "' to be an integer in [0, 255]; " +
                                        std::to_string(count) + " are not");
  };
  // INT8 codes need each component's range over every row, taken while the chunks are resident.
  // With @p int8_if_float16 'auto' takes it too, in case it settles on FLOAT16, coded as INT8.
  bool want_int8 = storage == list_storage::int8 || int8_if_float16;
  std::optional<rmm::device_uvector<unsigned int>> col_min, col_max;
  // INT8 rows are rotated before they are coded (cluster_lists::code_rotation): by the structured
  // rotation, or a dense matrix built on the device for a width it does not cover.
  // SIRIUS_VSS_INT8_ROTATE=0 skips it, =dense and =host pick a dense matrix built on the device or
  // the host. The range pass and the coding pass both see the rotated rows.
  std::unique_ptr<rmm::device_buffer> rotation;
  bool rotation_structured = false;
  auto const rotation_ref  = [&] {
    return code_rotation_ref{rotation ? rotation->data() : nullptr, rotation_structured};
  };
  std::optional<rmm::device_uvector<float>> rotated;
  auto const rotated_rows = [&](float const* x, std::int64_t rows) -> float const* {
    if (!rotation) { return x; }
    if (!rotated || rotated->size() < static_cast<std::size_t>(rows * dim)) {
      if (rotated) { stream.sync(); }  // the old buffer may still be read by queued work
      rotated.emplace(static_cast<std::size_t>(rows * dim), stream, mr);
    }
    apply_code_rotation(rotation_ref(), x, rows, dim, rotated->data(), stream);
    return rotated->data();
  };
  if (want_int8) {
    col_min.emplace(static_cast<std::size_t>(dim), stream, mr);
    col_max.emplace(static_cast<std::size_t>(dim), stream, mr);
    CUDF_CUDA_TRY(cudaMemsetAsync(
      col_min->data(), 0xff, static_cast<std::size_t>(dim) * sizeof(unsigned int), stream.get()));
    CUDF_CUDA_TRY(cudaMemsetAsync(
      col_max->data(), 0, static_cast<std::size_t>(dim) * sizeof(unsigned int), stream.get()));
    auto const* env             = std::getenv("SIRIUS_VSS_INT8_ROTATE");
    std::string_view const kind = env != nullptr ? env : "";
    if (kind != "0") {
      auto const seed = 0x5151'7a7e'0000'0000ull + static_cast<std::uint64_t>(dim);
      timed(t_rotation, [&] {
        if (kind == "host") {
          auto const host = random_rotation(dim, seed);
          rotation = std::make_unique<rmm::device_buffer>(host.size() * sizeof(float), stream, mr);
          CUDF_CUDA_TRY(cudaMemcpyAsync(rotation->data(),
                                        host.data(),
                                        host.size() * sizeof(float),
                                        cudaMemcpyHostToDevice,
                                        stream.get()));
          stream.sync();  // `host` goes out of scope
        } else if (kind == "dense" || !structured_rotation_supports(dim)) {
          auto const q = random_rotation_f64_device(dim, seed, stream, mr);
          rotation     = std::make_unique<rmm::device_buffer>(
            static_cast<std::size_t>(dim * dim) * sizeof(float), stream, mr);
          narrow_rotation(q.data(), dim, static_cast<float*>(rotation->data()), stream);
          stream.sync();  // `q` goes out of scope
        } else {
          auto const signs    = structured_rotation_signs(dim, seed);
          rotation_structured = true;
          rotation =
            std::make_unique<rmm::device_buffer>(signs.size() * sizeof(std::uint32_t), stream, mr);
          CUDF_CUDA_TRY(cudaMemcpyAsync(rotation->data(),
                                        signs.data(),
                                        signs.size() * sizeof(std::uint32_t),
                                        cudaMemcpyHostToDevice,
                                        stream.get()));
          stream.sync();  // `signs` goes out of scope
        }
      });
    }
  }
  // One list rotated before coding keeps the rows pass 1 rotates and codes them from there, rather
  // than rotate every row again, when the device holds them besides what the lists will take and
  // the room the lists leave (below), so that where the lists go does not change.
  std::optional<rmm::device_uvector<float>> kept_rotated;
  if (one_list && rotation && !rotation_structured && !host_tier) {
    auto const rows_bytes = static_cast<std::size_t>(n_rows * dim) * sizeof(float);
    auto const lists_bytes =
      static_cast<std::size_t>(n_rows) * (static_cast<std::size_t>(dim) + 12) +
      (std::size_t{1} << 24);
    auto const headroom =
      std::max<std::size_t>(std::size_t{2} << 30, c.space->get_max_memory() / 4);
    if (c.space->get_available_memory() >= rows_bytes + lists_bytes + headroom) {
      try {
        kept_rotated.emplace(static_cast<std::size_t>(n_rows * dim), stream, mr);
      } catch (rmm::bad_alloc const&) {
      }
    }
  }
  // One list that is neither checked for bytes nor coded as INT8 has nothing to do in pass 1.
  if (!one_list || (check_uint8 && !check_in_pass_2) || want_int8) {
    // One list (the exact join's compact layout) labels nothing: every row is in it, and the
    // labels are already zero.
    std::optional<centroid_labeler> labeler;
    if (n_clusters > 1) { labeler.emplace(res, centroids->view(), dim, centroid_metric, mr); }
    bool check_pass_1  = check_uint8 && !check_in_pass_2;
    bool settled_early = false;
    context_chunk_walk walk{c, req.column, stream, telemetry_info};
    std::int64_t base = 0;
    for (std::size_t i = 0; i < n_chunks; ++i) {
      auto staged = walk.take(i);
      // Every chunk is labeled, and labeling blocks, so the next chunk's copy is started first.
      if (labeler) { walk.prefetch_after_async(i); }
      auto const rows = static_cast<std::int64_t>(staged.view.size());
      if (rows == 0) { continue; }
      if (base + rows > n_rows) {
        throw std::runtime_error(fn + ": pinned column holds more rows than the pin reports");
      }
      rmm::device_uvector<std::int32_t> chunk_labels(
        labeler ? static_cast<std::size_t>(rows) : 0, stream, mr);
      if (labeler) { labeler->label(staged.view, chunk_labels.data()); }
      if (check_pass_1) {
        count_non_uint8(list_column_as_dataset_view(staged.view, dim).data_handle(),
                        rows * dim,
                        non_uint8.data(),
                        stream);
      }
      // Outlives the chunk's kernels: released only after the synchronize below.
      std::optional<rmm::device_uvector<float>> unit_chunk;
      if (want_int8) {
        auto const* chunk_rows = list_column_as_dataset_view(staged.view, dim).data_handle();
        // The range is of the rows the codes will stand for.
        if (unit_rows) {
          unit_chunk.emplace(static_cast<std::size_t>(rows * dim), stream, mr);
          normalize_rows(chunk_rows, rows, dim, unit_chunk->data(), stream);
          chunk_rows = unit_chunk->data();
        }
        auto* const keep = kept_rotated ? kept_rotated->data() + base * dim : nullptr;
        // A rotation's range is taken as the rows are rotated, without writing them out unless
        // they are kept.
        bool fused = false;
        timed(t_rotate, [&] {
          fused = rotation && !rotation_structured &&
                  rotate_rows_min_max(chunk_rows,
                                      rows,
                                      dim,
                                      static_cast<float const*>(rotation->data()),
                                      col_min->data(),
                                      col_max->data(),
                                      stream,
                                      keep);
        });
        if (!fused) {
          float const* to_scan = nullptr;
          timed(t_rotate, [&] {
            if (keep != nullptr) {
              rotate_rows(
                chunk_rows, rows, dim, static_cast<float const*>(rotation->data()), keep, stream);
            }
            to_scan = keep != nullptr ? keep : rotated_rows(chunk_rows, rows);
          });
          timed(t_range, [&] {
            column_min_max(to_scan, rows, dim, col_min->data(), col_max->data(), stream);
          });
        }
      }
      // Before the copy below, which waits for the labels: into pageable memory it is synchronous.
      if (!labeler) { walk.prefetch_after(i); }
      if (labeler) {
        CUDF_CUDA_TRY(cudaMemcpyAsync(labels.get() + base,
                                      chunk_labels.data(),
                                      static_cast<std::size_t>(rows) * sizeof(std::int32_t),
                                      cudaMemcpyDeviceToHost,
                                      stream.get()));
      }
      stream.sync();
      // One value that is not a byte settles it, unless 'uint8' has to report how many there are.
      if (check_pass_1 && storage != list_storage::uint8) {
        unsigned long long seen = 0;
        CUDF_CUDA_TRY(cudaMemcpyAsync(
          &seen, non_uint8.data(), sizeof(seen), cudaMemcpyDeviceToHost, stream.get()));
        stream.sync();
        check_pass_1 = seen == 0;
      }
      base += rows;
      // With no labels and no range to take, nothing else in this pass needs the rows, and staging
      // those of a host pin is a copy across PCIe.
      if (!labeler && !want_int8 && !check_pass_1) {
        settled_early = true;
        break;
      }
    }
    if (base != n_rows && !settled_early) {
      throw std::runtime_error(fn + ": pinned column holds " + std::to_string(base) +
                               " rows but the pin reports " + std::to_string(n_rows));
    }
  }

  phase("pass 1 labels");

  unsigned long long non_uint8_host = 0;
  CUDF_CUDA_TRY(cudaMemcpyAsync(&non_uint8_host,
                                non_uint8.data(),
                                sizeof(non_uint8_host),
                                cudaMemcpyDeviceToHost,
                                stream.get()));
  stream.sync();
  if (storage == list_storage::uint8 && non_uint8_host != 0) { refuse_non_uint8(non_uint8_host); }
  // A statement's own lists ('exact') under @p int8_if_float16: INT8 codes where they would be
  // FLOAT16, that is unless every value is a byte.
  if (storage == list_storage::exact && int8_if_float16) {
    if (check_uint8 && non_uint8_host == 0) {
      want_int8 = false;
      rotated.reset();
      kept_rotated.reset();
      rotation.reset();
    } else {
      storage = list_storage::int8;
    }
    if (dbg) {
      std::fprintf(stderr,
                   "[vecjoin-lists] the statement's codes: %s\n",
                   storage == list_storage::int8 ? "int8" : "uint8 (every value is a byte)");
    }
  }
  // 'auto' is the planner's choice, the one a statement that builds its own lists makes ('exact'):
  // bytes as UINT8, anything else as FLOAT16 that the bounded search re-scores in FP32 -- where the
  // width allows it and the FP32 rows can be read, in place from the pin or as a host copy that
  // fits. Where they cannot, FP32 lists, which answer without a re-score.
  std::optional<pinned_rows_map> early_pin;
  if (storage == list_storage::automatic) {
    bool const bytes = check_uint8 && non_uint8_host == 0;
    bool f16         = !bytes && bound_filter_f16_supports(req.dim);
    if (f16 && !unit_rows && !exact_copy_asked()) {
      early_pin = c.map_rows(req.column, dim, persistent, c.space->get_default_allocator());
      if (early_pin && early_pin->n_rows() != n_rows) { early_pin.reset(); }
    }
    if (f16 && !early_pin) {
      auto const copy_bytes =
        static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(dim) * sizeof(float);
      f16 = c.host_space->get_available_memory() >= copy_bytes + (std::size_t{1} << 28);
    }
    storage = bytes ? list_storage::uint8 : f16 ? list_storage::exact : list_storage::float32;
    // FLOAT16 as INT8 only if INT8 lists still pass the admission check with what pass 1 holds
    // for their coding, as they must below. Otherwise, as for bytes (UINT8) or FP32 lists, what
    // pass 1 kept for the codes goes now, before the lists' own admission check.
    if (int8_if_float16 && storage == list_storage::exact) {
      auto const values = static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(dim);
      if (reserve_device_lists(index_cache, c, values, n_rows) != nullptr) {
        storage = list_storage::int8;
      }
      if (dbg) {
        std::fprintf(stderr,
                     "[vecjoin-lists] auto storage: %s\n",
                     storage == list_storage::int8 ? "int8 lists (float16 lists would not fit)"
                                                   : "float16 lists (int8 lists no longer fit)");
      }
    }
    if (int8_if_float16 && storage != list_storage::int8) {
      want_int8 = false;
      rotated.reset();
      kept_rotated.reset();
      rotation.reset();
    }
  }
  auto const encoding = storage == list_storage::float16     ? list_encoding::float16
                        : want_int8                          ? list_encoding::int8
                        : check_uint8 && non_uint8_host == 0 ? list_encoding::uint8
                        : storage == list_storage::exact     ? list_encoding::float16
                                                             : list_encoding::float32;
  // INT8 codes: each component centered on the middle of its range, one scale sized so the
  // widest component's range fills [-127, 127]. A single scale keeps code dot products
  // proportional to FP32 ones, which is what lets the int8 GEMM filter.
  std::vector<float> code_offset_host;
  float code_scale = 0.f;
  if (want_int8) {
    std::vector<unsigned int> lo(static_cast<std::size_t>(dim)), hi(static_cast<std::size_t>(dim));
    CUDF_CUDA_TRY(cudaMemcpyAsync(lo.data(),
                                  col_min->data(),
                                  lo.size() * sizeof(unsigned int),
                                  cudaMemcpyDeviceToHost,
                                  stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(hi.data(),
                                  col_max->data(),
                                  hi.size() * sizeof(unsigned int),
                                  cudaMemcpyDeviceToHost,
                                  stream.get()));
    stream.sync();
    code_offset_host.resize(static_cast<std::size_t>(dim));
    float half_range = 0.f;
    for (std::size_t j = 0; j < lo.size(); ++j) {
      auto const a        = decode_ordered_float(lo[j]);
      auto const b        = decode_ordered_float(hi[j]);
      code_offset_host[j] = 0.5f * (a + b);
      half_range          = std::max(half_range, 0.5f * (b - a));
    }
    code_scale = half_range > 0.f ? half_range / 127.f : 1.f;
  }

  // A stable counting sort, split over threads by row range: per-thread histograms, then each
  // thread's start inside each list is the list's start plus the rows earlier threads put
  // there. Rows keep their pin order within a list, so the result does not depend on the
  // thread count.
  auto const n_threads =
    static_cast<std::int64_t>(std::clamp<unsigned>(std::thread::hardware_concurrency(), 1u, 16u));
  auto const span = (n_rows + n_threads - 1) / n_threads;
  std::vector<std::vector<std::int64_t>> hist(
    static_cast<std::size_t>(n_threads),
    std::vector<std::int64_t>(static_cast<std::size_t>(n_clusters), 0));
  auto parallel = [&](auto&& body) {
    std::vector<std::thread> threads;
    for (std::int64_t t = 0; t < n_threads; ++t) {
      threads.emplace_back(
        [&, t] { body(t, std::min(n_rows, t * span), std::min(n_rows, (t + 1) * span)); });
    }
    for (auto& th : threads) {
      th.join();
    }
  };
  std::atomic<bool> bad_label{false};
  if (n_clusters == 1) {
    hist.front().front() = n_rows;
  } else {
    parallel([&](std::int64_t t, std::int64_t lo, std::int64_t hi) {
      auto& h = hist[static_cast<std::size_t>(t)];
      for (auto r = lo; r < hi; ++r) {
        auto const l = labels[static_cast<std::size_t>(r)];
        if (l < 0 || l >= n_clusters) {
          bad_label = true;
          return;
        }
        ++h[static_cast<std::size_t>(l)];
      }
    });
  }
  if (bad_label) {
    throw std::runtime_error(fn + ": assignment produced a label outside the clustering");
  }

  lists.pin = c.pin.get();
  if (c.pin) { lists.pin_snapshot = c.pin->snapshot_identity; }
  lists.table      = req.table;
  lists.column     = req.column;
  lists.n_rows     = n_rows;
  lists.dim        = dim;
  lists.n_clusters = n_clusters;
  lists.offsets.assign(static_cast<std::size_t>(n_clusters) + 1, 0);
  std::vector<std::vector<std::int64_t>> start = hist;
  {
    std::int64_t run = 0;
    for (std::int64_t k = 0; k < n_clusters; ++k) {
      lists.offsets[static_cast<std::size_t>(k)] = run;
      for (std::int64_t t = 0; t < n_threads; ++t) {
        start[static_cast<std::size_t>(t)][static_cast<std::size_t>(k)] = run;
        run += hist[static_cast<std::size_t>(t)][static_cast<std::size_t>(k)];
      }
    }
    lists.offsets.back() = run;
  }
  std::unique_ptr<std::int64_t[]> dest;
  if (!one_list) {
    dest = std::make_unique_for_overwrite<std::int64_t[]>(static_cast<std::size_t>(n_rows));
  }
  if (one_list) {
    // Layout row r is pin row r.
  } else if (n_clusters == 1) {
    std::iota(dest.get(), dest.get() + n_rows, std::int64_t{0});
  } else {
    parallel([&](std::int64_t t, std::int64_t lo, std::int64_t hi) {
      auto& s = start[static_cast<std::size_t>(t)];
      for (auto r = lo; r < hi; ++r) {
        dest[static_cast<std::size_t>(r)] =
          s[static_cast<std::size_t>(labels[static_cast<std::size_t>(r)])]++;
      }
    });
  }
  phase("counting sort");

  // Storage. The vectors go to the device when the pin is there and they fit, else to pinned host
  // blocks. The per-row arrays (row map, norms) go with them: lists that did not fit the device
  // keep none of their size there, so a corpus far larger than the device costs it nothing per row.
  // The search reads those arrays in place only per candidate; the norms it reads per row travel to
  // the device with each staged chunk.
  auto const elem_bytes = list_encoding_bytes(encoding);
  auto const vec_bytes =
    static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(dim) * elem_bytes;
  auto const row_bytes = static_cast<std::size_t>(n_rows) * sizeof(std::int64_t);
  auto* host_mr =
    c.host_space->get_memory_resource_as<cucascade::memory::fixed_size_host_memory_resource>();
  auto const block_bytes = host_mr != nullptr ? host_mr->get_block_size() : std::size_t{0};
  // A staged chunk is ~64 MiB of FP32 whatever the encoding. An FP32 chunk on the device is a
  // view and needs no bound but cudf's element count; a UINT8 one is widened into a buffer when
  // staged, so it is bounded like a host chunk.
  constexpr std::size_t kStagedChunkBytes = std::size_t{64} << 20;
  auto const staged_rows                  = std::max<std::int64_t>(
    1,
    static_cast<std::int64_t>(kStagedChunkBytes / (static_cast<std::size_t>(dim) * sizeof(float))));
  auto const max_list_elements =
    static_cast<std::int64_t>(std::numeric_limits<cudf::size_type>::max());

  std::unique_ptr<cucascade::memory::reservation> reservation;
  // FP32 lists live where the pin does, and a statement's own, with no pin, on the device where
  // they fit; UINT8 ones are a quarter of the corpus and go to the device whenever they fit, which
  // is what takes the corpus stream off the query path.
  bool on_device = !host_tier && (c.tier() == cucascade::memory::Tier::GPU ||
                                  encoding != list_encoding::float32 || !c.pin);
  if (on_device) {
    reservation = reserve_device_lists(index_cache, c, vec_bytes, n_rows);
    on_device   = reservation != nullptr;
  }
  if (!on_device) {
    if (host_mr == nullptr || block_bytes == 0) {
      throw duckdb::InvalidInputException(fn + ": no pinned host memory pool to hold the lists");
    }
    reservation = index_cache.reserve_index_memory(std::size_t{1} << 24, c.target_gpu);
    if (!reservation) {
      throw duckdb::InvalidInputException(fn + ": not enough free GPU memory to build the lists");
    }
  }
  // The reservation above is only the admission check. A reservation charges the allocations
  // made on a stream it is attached to, and these buffers outlive every stream here, so drawing
  // them through it would count each byte twice -- reserved and allocated -- which at 100M rows is
  // enough to exhaust the pool. They are allocated from the space directly and counted once.
  reserved_bytes = reservation->size();
  reservation.reset();
  auto const persistent_mr = c.space->get_default_allocator();

  lists.encoding  = encoding;
  lists.unit_rows = unit_rows;
  // HOST tier: the chunks' pinned blocks, filled by the scatter below and wrapped as data
  // batches once it is done.
  std::vector<cucascade::memory::fixed_multiple_blocks_allocation> host_chunks;
  if (on_device) {
    lists.tier       = cucascade::memory::Tier::GPU;
    lists.chunk_rows = encoding != list_encoding::float32
                         ? std::min<std::int64_t>(n_rows, staged_rows)
                         : std::min<std::int64_t>(n_rows, max_list_elements / dim);
    // Four rows of slack past the end: the int8 search rounds a slice up to a multiple of 4 rows.
    lists.device_vectors = std::make_unique<rmm::device_buffer>(
      vec_bytes + 4 * static_cast<std::size_t>(dim) * elem_bytes, persistent, persistent_mr);
  } else {
    lists.tier       = cucascade::memory::Tier::HOST;
    lists.host_space = const_cast<cucascade::memory::memory_space*>(c.host_space);
    lists.chunk_rows =
      std::min<std::int64_t>(std::min<std::int64_t>(n_rows, staged_rows), max_list_elements / dim);
    auto const n_chunks_h = static_cast<std::size_t>(lists.num_chunks());
    host_chunks.reserve(n_chunks_h);
    for (std::size_t ch = 0; ch < n_chunks_h; ++ch) {
      host_chunks.push_back(host_mr->allocate_multiple_blocks(
        static_cast<std::size_t>(lists.rows_in_chunk(static_cast<std::int64_t>(ch))) *
        static_cast<std::size_t>(dim) * elem_bytes));
    }
  }
  auto const per_row_mr = on_device ? persistent_mr : mapped_host_resource();
  lists.row_ids         = std::make_unique<rmm::device_buffer>(row_bytes, persistent, per_row_mr);
  if (encoding == list_encoding::uint8 || encoding == list_encoding::int8) {
    lists.row_sq = std::make_unique<rmm::device_buffer>(
      static_cast<std::size_t>(n_rows) * sizeof(std::int32_t), persistent, per_row_mr);
  }
  // A host row map is written here rather than by the device: its writes land in pin order, one
  // scattered PCIe write per row, which cost ~4 s at 100M rows.
  if (!on_device) {
    auto* ids = static_cast<std::int64_t*>(lists.row_ids->data());
    parallel([&](std::int64_t, std::int64_t lo, std::int64_t hi) {
      for (auto r = lo; r < hi; ++r) {
        ids[one_list ? r : dest[static_cast<std::size_t>(r)]] = r;
      }
    });
  }
  // FLOAT16 and INT8 lists need the FP32 rows for the bounded search to re-score against. Without
  // them FLOAT16 lists could only answer from rounded rows and INT8 lists not at all. They read
  // the pin in place, through row_ids, unless its rows are not the ones searched (cosine lists hold
  // unit rows) or it cannot be mapped; then they keep their own copy in layout order on the host,
  // and a build that cannot hold it is refused. SIRIUS_VSS_EXACT_COPY=1 asks for the copy anyway.
  std::vector<std::byte*> exact_ptrs;
  std::optional<rmm::device_uvector<unsigned int>> max_norm_bits;
  auto const exact_rows_per_block =
    host_mr != nullptr
      ? static_cast<std::int64_t>(block_bytes / (static_cast<std::size_t>(dim) * sizeof(float)))
      : std::int64_t{0};
  if (early_pin) {
    lists.exact_pin = std::move(early_pin);
  } else if ((encoding == list_encoding::float16 || encoding == list_encoding::int8) &&
             !unit_rows && !exact_copy_asked()) {
    lists.exact_pin = c.map_rows(req.column, dim, persistent, persistent_mr);
    if (lists.exact_pin && lists.exact_pin->n_rows() != n_rows) { lists.exact_pin.reset(); }
  }
  if ((encoding == list_encoding::float16 || encoding == list_encoding::int8) && !lists.exact_pin) {
    auto const exact_bytes =
      static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(dim) * sizeof(float);
    auto const refuse = [&](std::string const& why) {
      throw duckdb::InvalidInputException(
        fn + ": storage => '" + (encoding == list_encoding::int8 ? "int8" : "float16") +
        "' keeps an FP32 copy of the column on the host for exact answers (" +
        std::to_string(exact_bytes) + " bytes), and " + why +
        "; raise the host memory capacity or use storage => 'float32'");
    };
    if (exact_rows_per_block <= 0) { refuse("the host memory pool cannot hold one row of it"); }
    auto const n_blocks = (n_rows + exact_rows_per_block - 1) / exact_rows_per_block;
    try {
      lists.exact_vectors =
        host_mr->allocate_multiple_blocks(static_cast<std::size_t>(n_blocks) * block_bytes);
    } catch (std::exception const& e) {
      refuse(std::string{"the host memory pool could not allocate it ("} + e.what() + ")");
    }
    if (lists.exact_vectors) {
      lists.exact_rows_per_block = exact_rows_per_block;
      std::vector<float const*> device_ptrs;
      exact_ptrs.reserve(static_cast<std::size_t>(n_blocks));
      device_ptrs.reserve(static_cast<std::size_t>(n_blocks));
      for (std::int64_t b = 0; b < n_blocks; ++b) {
        auto* host = lists.exact_vectors->at(static_cast<std::size_t>(b)).data();
        void* dev  = nullptr;
        CUDF_CUDA_TRY(cudaHostGetDevicePointer(&dev, host, 0));
        exact_ptrs.push_back(host);
        device_ptrs.push_back(static_cast<float const*>(dev));
      }
      lists.exact_blocks = std::make_unique<rmm::device_buffer>(
        device_ptrs.size() * sizeof(float const*), persistent, persistent_mr);
      CUDF_CUDA_TRY(cudaMemcpyAsync(lists.exact_blocks->data(),
                                    device_ptrs.data(),
                                    device_ptrs.size() * sizeof(float const*),
                                    cudaMemcpyHostToDevice,
                                    persistent.get()));
    }
  }
  if (lists.has_exact_rows()) {
    // Only the FP16 search reads the FP32 norms per row; INT8 lists need just their maximum.
    if (encoding == list_encoding::float16) {
      lists.row_sq_f32 = std::make_unique<rmm::device_buffer>(
        static_cast<std::size_t>(n_rows) * sizeof(float), persistent, per_row_mr);
    }
    max_norm_bits.emplace(1, persistent, persistent_mr);
    CUDF_CUDA_TRY(
      cudaMemsetAsync(max_norm_bits->data(), 0, sizeof(unsigned int), persistent.get()));
  }
  lists.list_offsets = std::make_unique<rmm::device_buffer>(
    static_cast<std::size_t>(lists.chunk_rows + 1) * sizeof(std::int32_t),
    persistent,
    persistent_mr);
  fill_list_offsets(
    static_cast<std::int32_t*>(lists.list_offsets->data()), lists.chunk_rows, dim, persistent);
  persistent.sync();

  std::optional<rmm::device_uvector<unsigned int>> code_error_bits, half_error_bits;
  // Components the codes' error bound cannot cover (Condition D3), counted as rows are coded.
  rmm::device_uvector<unsigned long long> tiny_components(1, stream, mr);
  CUDF_CUDA_TRY(
    cudaMemsetAsync(tiny_components.data(), 0, sizeof(unsigned long long), stream.get()));
  if (encoding == list_encoding::float16 && lists.has_exact_rows()) {
    half_error_bits.emplace(1, stream, mr);
    CUDF_CUDA_TRY(cudaMemsetAsync(half_error_bits->data(), 0, sizeof(unsigned int), stream.get()));
  }
  if (encoding == list_encoding::int8) {
    lists.code_scale  = code_scale;
    lists.code_offset = std::make_unique<rmm::device_buffer>(
      code_offset_host.size() * sizeof(float), persistent, persistent_mr);
    CUDF_CUDA_TRY(cudaMemcpyAsync(lists.code_offset->data(),
                                  code_offset_host.data(),
                                  code_offset_host.size() * sizeof(float),
                                  cudaMemcpyHostToDevice,
                                  persistent.get()));
    if (rotation) {
      lists.code_rotation = std::make_unique<rmm::device_buffer>(
        rotation->data(), rotation->size(), persistent, persistent_mr);
      lists.code_rotation_structured = rotation_structured;
    }
    code_error_bits.emplace(1, stream, mr);
    CUDF_CUDA_TRY(cudaMemsetAsync(code_error_bits->data(), 0, sizeof(unsigned int), stream.get()));
    persistent.sync();
  }

  phase("allocate");

  auto const row_bytes_v     = lists.row_bytes();
  auto const exact_row_bytes = static_cast<std::size_t>(dim) * sizeof(float);
  // Where a byte of the host-resident layout lives, and how many bytes follow it in its block.
  using piece         = std::pair<std::byte*, std::size_t>;
  auto const exact_at = [&](std::size_t at) -> piece {
    auto const row = static_cast<std::int64_t>(at / exact_row_bytes);
    auto const in_block =
      static_cast<std::size_t>(row % exact_rows_per_block) * exact_row_bytes + at % exact_row_bytes;
    return {exact_ptrs[static_cast<std::size_t>(row / exact_rows_per_block)] + in_block,
            static_cast<std::size_t>(exact_rows_per_block) * exact_row_bytes - in_block};
  };
  auto const chunk_at = [&](std::size_t at) -> piece {
    auto const chunk_bytes = static_cast<std::size_t>(lists.chunk_rows) * row_bytes_v;
    auto const chunk       = at / chunk_bytes;
    auto const in_chunk    = at % chunk_bytes;
    auto const in_block    = in_chunk % block_bytes;
    auto const this_chunk =
      static_cast<std::size_t>(lists.rows_in_chunk(static_cast<std::int64_t>(chunk))) * row_bytes_v;
    return {host_chunks[chunk]->at(in_chunk / block_bytes).data() + in_block,
            std::min(block_bytes - in_block, this_chunk - in_chunk)};
  };

  // Pass 2 of one list: chunk i's rows are layout rows [base, base + rows), coded straight into
  // their place on the device, or coded on the device and copied into place in the host blocks.
  // The per-row values the search reads (norms, coding errors, the row map) are the ones the
  // general pass below computes for the same rows.
  if (one_list) {
    // @p bytes from the device at @p src to layout byte @p at of the host blocks @p where maps.
    auto const to_host = [&](
                           void const* src, std::size_t at, std::size_t bytes, auto const& where) {
      auto const* from = static_cast<std::byte const*>(src);
      while (bytes > 0) {
        auto const [out, room] = where(at);
        auto const now         = std::min(bytes, room);
        CUDF_CUDA_TRY(cudaMemcpyAsync(out, from, now, cudaMemcpyDeviceToHost, stream.get()));
        from += now;
        at += now;
        bytes -= now;
      }
    };
    context_chunk_walk walk{c, req.column, stream, telemetry_info};
    std::int64_t base = 0;
    for (std::size_t i = 0; i < n_chunks; ++i) {
      auto staged     = walk.take(i);
      auto const rows = static_cast<std::int64_t>(staged.view.size());
      if (rows == 0) { continue; }
      if (base + rows > n_rows) {
        throw std::runtime_error(fn + ": pinned column holds more rows than the pin reports");
      }
      auto const first = static_cast<std::size_t>(base);
      float const* x   = list_column_as_dataset_view(staged.view, dim).data_handle();
      std::optional<rmm::device_uvector<float>> unit;
      if (unit_rows) {
        unit.emplace(static_cast<std::size_t>(rows * dim), stream, mr);
        normalize_rows(x, rows, dim, unit->data(), stream);
        x = unit->data();
      }
      // The rows in the list encoding: in place on the device, else in a buffer copied out below.
      // FP32 rows are the chunk's own.
      std::optional<rmm::device_buffer> coded_buf;
      std::byte* coded = nullptr;
      if (on_device) {
        coded = static_cast<std::byte*>(lists.device_vectors->data()) + first * row_bytes_v;
      } else if (encoding != list_encoding::float32) {
        coded_buf.emplace(static_cast<std::size_t>(rows) * row_bytes_v, stream, mr);
        coded = static_cast<std::byte*>(coded_buf->data());
      }
      if (encoding == list_encoding::float32 && on_device) {
        CUDF_CUDA_TRY(cudaMemcpyAsync(coded,
                                      x,
                                      static_cast<std::size_t>(rows) * row_bytes_v,
                                      cudaMemcpyDeviceToDevice,
                                      stream.get()));
      }
      if (encoding == list_encoding::float16) {
        narrow_to_float16(x, rows * dim, reinterpret_cast<std::uint16_t*>(coded), stream);
      }
      if (lists.has_exact_rows()) {
        std::optional<rmm::device_uvector<float>> sq_buf;
        if (!lists.row_sq_f32) { sq_buf.emplace(static_cast<std::size_t>(rows), stream, mr); }
        auto* const sq =
          sq_buf ? sq_buf->data() : static_cast<float*>(lists.row_sq_f32->data()) + first;
        if (encoding == list_encoding::float16) {
          count_tiny_nonzero(x, rows * dim, tiny_components.data(), stream);
          half_rows_norms(x,
                          reinterpret_cast<std::uint16_t const*>(coded),
                          rows,
                          dim,
                          sq,
                          nullptr,
                          half_error_bits->data(),
                          max_norm_bits->data(),
                          stream);
        } else {
          float_row_sq_norms(x, rows, dim, sq, max_norm_bits->data(), stream);
        }
        if (lists.exact_vectors) {
          to_host(
            x, first * exact_row_bytes, static_cast<std::size_t>(rows) * exact_row_bytes, exact_at);
        }
      }
      if (encoding == list_encoding::int8) {
        float const* to_code = kept_rotated ? kept_rotated->data() + base * dim : nullptr;
        if (to_code == nullptr) {
          timed(t_rotate, [&] { to_code = rotated_rows(x, rows); });
        }
        count_tiny_nonzero(to_code, rows * dim, tiny_components.data(), stream);
        timed(t_code, [&] {
          quantize_rows_int8(to_code,
                             rows,
                             dim,
                             static_cast<float const*>(lists.code_offset->data()),
                             lists.code_scale,
                             reinterpret_cast<std::int8_t*>(coded),
                             nullptr,
                             code_error_bits->data(),
                             stream,
                             code_rotation_slack(rotation_ref(), dim));
        });
      }
      if (encoding == list_encoding::uint8) {
        if (check_in_pass_2) { count_non_uint8(x, rows * dim, non_uint8.data(), stream); }
        narrow_to_shifted_int8(x, rows * dim, reinterpret_cast<std::int8_t*>(coded), stream);
      }
      if (encoding == list_encoding::uint8 || encoding == list_encoding::int8) {
        int8_row_sq_norms(reinterpret_cast<std::int8_t const*>(coded),
                          rows,
                          dim,
                          static_cast<std::int32_t*>(lists.row_sq->data()) + first,
                          stream);
      }
      if (on_device) {
        scatter_row_ids(
          nullptr, rows, base, static_cast<std::int64_t*>(lists.row_ids->data()), stream);
      } else {
        to_host(coded != nullptr ? static_cast<void const*>(coded) : x,
                first * row_bytes_v,
                static_cast<std::size_t>(rows) * row_bytes_v,
                chunk_at);
      }
      walk.prefetch_after(i);
      // The staged chunk and the buffers above are released once this iteration ends.
      stream.sync();
      base += rows;
    }
    if (base != n_rows) {
      throw std::runtime_error(fn + ": pinned column holds " + std::to_string(base) +
                               " rows but the pin reports " + std::to_string(n_rows));
    }
    kept_rotated.reset();
    if (check_in_pass_2) {
      CUDF_CUDA_TRY(cudaMemcpyAsync(&non_uint8_host,
                                    non_uint8.data(),
                                    sizeof(non_uint8_host),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      stream.sync();
      if (non_uint8_host != 0) { refuse_non_uint8(non_uint8_host); }
    }
  }

  // Pass 2: stage each chunk again and move its rows into the lists. What the lists keep on the
  // device takes the chunk's rows as they stand, in one scatter through `dest`. What they keep on
  // the host needs more: a list's rows keep pin order, so the rows one chunk contributes to a list
  // are one contiguous run of that list, and the chunk is grouped by cluster on the device so that
  // they are one run of the chunk too. It then takes one transfer to pinned staging and a host copy
  // per run, made while the device works on the next chunk. A device copy per run costs
  // microseconds whatever its size, which grows with the cluster count and was most of the build
  // at 16,384 clusters; writing rows through mapped host memory from a kernel ran at ~5 GB/s, one
  // scattered PCIe write per row.
  if (!one_list) {
    struct run {
      std::int64_t first;  // position in the grouped chunk
      std::int64_t dest;   // first layout row
      std::int64_t rows;
    };

    // One grouped chunk on its way to the host. `copies` is declared last so that an unwinding
    // build waits for them before the blocks they read are returned.
    struct staging {
      cucascade::memory::fixed_multiple_blocks_allocation blocks;
      std::vector<std::future<void>> copies;
      void wait()
      {
        for (auto& c : copies) {
          c.get();
        }
        copies.clear();
      }
    };
    auto const download = [&](staging& s, std::byte const* src, std::size_t bytes) {
      if (!s.blocks || s.blocks->size_bytes() < bytes) {
        s.blocks.reset();
        s.blocks = host_mr->allocate_multiple_blocks(bytes);
      }
      for (std::size_t at = 0; at < bytes; at += block_bytes) {
        CUDF_CUDA_TRY(cudaMemcpyAsync(s.blocks->at(at / block_bytes).data(),
                                      src + at,
                                      std::min(block_bytes, bytes - at),
                                      cudaMemcpyDeviceToHost,
                                      stream.get()));
      }
    };
    auto const copy_threads =
      static_cast<std::size_t>(std::clamp<unsigned>(std::thread::hardware_concurrency(), 1u, 4u));
    // Each run of the chunk staged in @p s to where @p at puts it.
    auto const copy_out = [&](staging& s,
                              std::shared_ptr<std::vector<run> const> const& runs,
                              std::size_t width,
                              auto const& at) {
      auto const* blocks = s.blocks.get();
      auto const n_tasks = std::min(copy_threads, runs->size());
      for (std::size_t t = 0; t < n_tasks; ++t) {
        auto const lo = runs->size() * t / n_tasks;
        auto const hi = runs->size() * (t + 1) / n_tasks;
        s.copies.push_back(
          std::async(std::launch::async, [runs, lo, hi, width, at, blocks, block_bytes] {
            for (auto i = lo; i < hi; ++i) {
              auto const& g = (*runs)[i];
              auto from     = static_cast<std::size_t>(g.first) * width;
              auto to       = static_cast<std::size_t>(g.dest) * width;
              auto left     = static_cast<std::size_t>(g.rows) * width;
              while (left > 0) {
                auto const in_block    = from % block_bytes;
                auto const [out, room] = at(to);
                auto const now         = std::min({left, block_bytes - in_block, room});
                std::memcpy(out, blocks->at(from / block_bytes).data() + in_block, now);
                from += now;
                to += now;
                left -= now;
              }
            }
          }));
      }
    };
    // Two of each, used in turn: the copies out of one overlap the transfer into the other.
    std::array<staging, 2> exact_stages, row_stages;

    bool const grouped_copies = !on_device || lists.exact_vectors != nullptr;
    std::vector<std::int64_t> order, grouped_dest;
    std::vector<std::int64_t> count(grouped_copies ? static_cast<std::size_t>(n_clusters) : 0);
    context_chunk_walk walk{c, req.column, stream, telemetry_info};
    std::int64_t base = 0;
    for (std::size_t i = 0, turn = 0; i < n_chunks; ++i) {
      auto staged     = walk.take(i);
      auto const rows = static_cast<std::int64_t>(staged.view.size());
      if (rows == 0) { continue; }
      auto const vectors = list_column_as_dataset_view(staged.view, dim);

      auto const runs_owner = std::make_shared<std::vector<run>>();
      if (grouped_copies) {
        auto const* chunk_labels = labels.get() + base;
        auto& runs               = *runs_owner;
        std::fill(count.begin(), count.end(), 0);
        for (std::int64_t r = 0; r < rows; ++r) {
          ++count[static_cast<std::size_t>(chunk_labels[r])];
        }
        std::int64_t pos = 0;
        for (std::int64_t k = 0; k < n_clusters; ++k) {
          auto const n = count[static_cast<std::size_t>(k)];
          if (n == 0) { continue; }
          runs.push_back(run{pos, -1, n});
          count[static_cast<std::size_t>(k)] = pos;  // now the next slot of cluster k
          pos += n;
        }
        order.resize(static_cast<std::size_t>(rows));
        grouped_dest.resize(static_cast<std::size_t>(rows));
        for (std::int64_t r = 0; r < rows; ++r) {
          auto const slot =
            static_cast<std::size_t>(count[static_cast<std::size_t>(chunk_labels[r])]++);
          order[slot]        = r;
          grouped_dest[slot] = dest[static_cast<std::size_t>(base + r)];
        }
        for (auto& g : runs) {
          g.dest = grouped_dest[static_cast<std::size_t>(g.first)];
        }
      }

      auto& exact_stage = exact_stages[turn % 2];
      auto& row_stage   = row_stages[turn % 2];
      ++turn;
      // The chunk before last was staged here; its copies have had a whole chunk to finish.
      exact_stage.wait();
      row_stage.wait();

      rmm::device_uvector<std::int64_t> chunk_dest(static_cast<std::size_t>(rows), stream, mr);
      CUDF_CUDA_TRY(cudaMemcpyAsync(chunk_dest.data(),
                                    dest.get() + base,
                                    static_cast<std::size_t>(rows) * sizeof(std::int64_t),
                                    cudaMemcpyHostToDevice,
                                    stream.get()));
      std::optional<rmm::device_uvector<std::int64_t>> order_d, grouped_dest_d;
      // The rows the steps below read: the chunk's own, unless grouped or made unit.
      std::optional<rmm::device_uvector<float>> rewritten;
      float const* in_rows = vectors.data_handle();
      if (grouped_copies || unit_rows) {
        rewritten.emplace(static_cast<std::size_t>(rows * dim), stream, mr);
      }
      if (grouped_copies) {
        order_d.emplace(static_cast<std::size_t>(rows), stream, mr);
        grouped_dest_d.emplace(static_cast<std::size_t>(rows), stream, mr);
        CUDF_CUDA_TRY(cudaMemcpyAsync(order_d->data(),
                                      order.data(),
                                      static_cast<std::size_t>(rows) * sizeof(std::int64_t),
                                      cudaMemcpyHostToDevice,
                                      stream.get()));
        CUDF_CUDA_TRY(cudaMemcpyAsync(grouped_dest_d->data(),
                                      grouped_dest.data(),
                                      static_cast<std::size_t>(rows) * sizeof(std::int64_t),
                                      cudaMemcpyHostToDevice,
                                      stream.get()));
        gather_rows(in_rows, dim, order_d->data(), rows, rewritten->data(), stream);
        in_rows = rewritten->data();
      }
      if (unit_rows) {
        normalize_rows(in_rows, rows, dim, rewritten->data(), stream);
        in_rows = rewritten->data();
      }
      // Per-row values of these rows into a device-resident part of the layout.
      auto const* const scatter_dest = grouped_copies ? grouped_dest_d->data() : chunk_dest.data();
      auto const scatter             = [&](void const* src, std::size_t width, void* out) {
        scatter_rows(static_cast<std::byte const*>(src),
                     static_cast<std::int64_t>(width),
                     scatter_dest,
                     rows,
                     static_cast<std::byte*>(out),
                     stream);
      };
      // The copies below read the rows in the list encoding.
      std::optional<rmm::device_uvector<std::uint16_t>> coded_f16;
      std::optional<rmm::device_uvector<std::int8_t>> coded_i8;
      std::optional<rmm::device_uvector<std::int32_t>> coded_sq;
      auto const* coded_bytes = reinterpret_cast<std::byte const*>(in_rows);
      if (encoding == list_encoding::float16) {
        coded_f16.emplace(static_cast<std::size_t>(rows * dim), stream, mr);
        narrow_to_float16(in_rows, rows * dim, coded_f16->data(), stream);
        coded_bytes = reinterpret_cast<std::byte const*>(coded_f16->data());
      }
      std::optional<rmm::device_uvector<float>> row_sqf;
      if (lists.has_exact_rows()) {
        row_sqf.emplace(static_cast<std::size_t>(rows), stream, mr);
        if (coded_f16) {
          // The FP16 search compares rounded rows, so it needs their norms and how far each is
          // from the row it stands for.
          count_tiny_nonzero(in_rows, rows * dim, tiny_components.data(), stream);
          half_rows_norms(in_rows,
                          coded_f16->data(),
                          rows,
                          dim,
                          row_sqf->data(),
                          nullptr,
                          half_error_bits->data(),
                          max_norm_bits->data(),
                          stream);
        } else {
          float_row_sq_norms(in_rows, rows, dim, row_sqf->data(), max_norm_bits->data(), stream);
        }
        if (lists.row_sq_f32) { scatter(row_sqf->data(), sizeof(float), lists.row_sq_f32->data()); }
        if (lists.exact_vectors) {
          download(exact_stage,
                   reinterpret_cast<std::byte const*>(in_rows),
                   static_cast<std::size_t>(rows) * exact_row_bytes);
        }
      }
      if (encoding == list_encoding::int8) {
        coded_i8.emplace(static_cast<std::size_t>(rows * dim), stream, mr);
        coded_sq.emplace(static_cast<std::size_t>(rows), stream, mr);
        float const* to_code = nullptr;
        timed(t_rotate, [&] { to_code = rotated_rows(in_rows, rows); });
        count_tiny_nonzero(to_code, rows * dim, tiny_components.data(), stream);
        timed(t_code, [&] {
          quantize_rows_int8(to_code,
                             rows,
                             dim,
                             static_cast<float const*>(lists.code_offset->data()),
                             lists.code_scale,
                             coded_i8->data(),
                             nullptr,
                             code_error_bits->data(),
                             stream,
                             code_rotation_slack(rotation_ref(), dim));
        });
        int8_row_sq_norms(coded_i8->data(), rows, dim, coded_sq->data(), stream);
        coded_bytes = reinterpret_cast<std::byte const*>(coded_i8->data());
        scatter(coded_sq->data(), sizeof(std::int32_t), lists.row_sq->data());
      }
      if (encoding == list_encoding::uint8) {
        coded_i8.emplace(static_cast<std::size_t>(rows * dim), stream, mr);
        coded_sq.emplace(static_cast<std::size_t>(rows), stream, mr);
        narrow_to_shifted_int8(in_rows, rows * dim, coded_i8->data(), stream);
        int8_row_sq_norms(coded_i8->data(), rows, dim, coded_sq->data(), stream);
        coded_bytes = reinterpret_cast<std::byte const*>(coded_i8->data());
        scatter(coded_sq->data(), sizeof(std::int32_t), lists.row_sq->data());
      }
      if (on_device) {
        scatter_row_ids(
          chunk_dest.data(), rows, base, static_cast<std::int64_t*>(lists.row_ids->data()), stream);
        scatter(coded_bytes, row_bytes_v, lists.device_vectors->data());
      } else {
        download(row_stage, coded_bytes, static_cast<std::size_t>(rows) * row_bytes_v);
      }
      walk.prefetch_after(i);
      // The staged chunk, the rows made here and the pageable sources of the copies above are
      // released or reused once this iteration ends.
      stream.sync();
      if (lists.exact_vectors) { copy_out(exact_stage, runs_owner, exact_row_bytes, exact_at); }
      if (!on_device) { copy_out(row_stage, runs_owner, row_bytes_v, chunk_at); }
      base += rows;
    }
    for (auto* stages : {&exact_stages, &row_stages}) {
      for (auto& s : *stages) {
        s.wait();
      }
    }
  }
  labels.reset();
  if (!on_device) {
    // One flat column per chunk: the H2D converter reconstructs it from this metadata when the
    // engine stages the chunk, and the join reads the same bytes directly while a chunk is on
    // the host.
    auto const type_id = encoding == list_encoding::float32   ? cudf::type_id::FLOAT32
                         : encoding == list_encoding::float16 ? cudf::type_id::INT16
                                                              : cudf::type_id::INT8;
    lists.chunk_batches.reserve(host_chunks.size());
    for (std::size_t ch = 0; ch < host_chunks.size(); ++ch) {
      auto const rows_c = lists.rows_in_chunk(static_cast<std::int64_t>(ch));
      auto const bytes  = static_cast<std::size_t>(rows_c) * lists.row_bytes();
      cucascade::memory::column_metadata meta{};
      meta.type_id     = static_cast<std::int32_t>(type_id);
      meta.num_rows    = static_cast<std::int32_t>(rows_c * dim);
      meta.null_count  = 0;
      meta.has_data    = true;
      meta.data_offset = 0;
      meta.data_size   = bytes;
      auto table       = cucascade::memory::host_table_allocation::create(
        std::move(host_chunks[ch]), std::vector<cucascade::memory::column_metadata>{meta}, bytes);
      lists.chunk_batches.push_back(cucascade::data_batch::make(
        get_next_batch_id(),
        std::make_unique<cucascade::host_data_representation>(
          std::move(table), const_cast<cucascade::memory::memory_space*>(c.host_space))));
    }
  }
  if (max_norm_bits) {
    unsigned int bits = 0;
    CUDF_CUDA_TRY(cudaMemcpy(&bits, max_norm_bits->data(), sizeof(bits), cudaMemcpyDeviceToHost));
    float max_sq = 0;
    std::memcpy(&max_sq, &bits, sizeof(max_sq));
    lists.max_row_norm = std::sqrt(max_sq);
    // A component past half's range would have become infinity; a norm this large is the only
    // way to have one.
    if (encoding == list_encoding::float16 && !(lists.max_row_norm < 65504.f)) {
      throw duckdb::InvalidInputException(fn + ": a row norm of " +
                                          std::to_string(lists.max_row_norm) +
                                          " is outside float16's range; use storage => 'float32'");
    }
    // Condition D4 of the exactness proof: the codes' error must be small against the rows'
    // norms, which holds unless every row lies within sqrt(d) 2^-14 of the origin.
    if ((encoding == list_encoding::float16 || encoding == list_encoding::int8) &&
        !(lists.max_row_norm >= std::sqrt(static_cast<float>(dim)) * 0x1p-14f)) {
      throw duckdb::InvalidInputException(
        fn + ": every row norm is at most " + std::to_string(lists.max_row_norm) +
        ", too close to the origin for the codes' error bound; use storage => 'float32'");
    }
  }
  if (encoding == list_encoding::float16 || encoding == list_encoding::int8) {
    unsigned long long tiny = 0;
    CUDF_CUDA_TRY(cudaMemcpy(&tiny, tiny_components.data(), sizeof(tiny), cudaMemcpyDeviceToHost));
    if (tiny != 0) {
      throw duckdb::InvalidInputException(
        fn + ": " + std::to_string(tiny) +
        " nonzero component(s) are below 2^-63 in magnitude, outside the codes' error bound; "
        "use storage => 'float32'");
    }
  }

  if (half_error_bits) {
    unsigned int bits = 0;
    CUDF_CUDA_TRY(cudaMemcpy(&bits, half_error_bits->data(), sizeof(bits), cudaMemcpyDeviceToHost));
    std::memcpy(&lists.half_error, &bits, sizeof(bits));
  }
  if (code_error_bits) {
    unsigned int bits = 0;
    CUDF_CUDA_TRY(cudaMemcpy(&bits, code_error_bits->data(), sizeof(bits), cudaMemcpyDeviceToHost));
    std::memcpy(&lists.code_error, &bits, sizeof(bits));
    // A row whose squares leave FP32's range has a coding error nobody can bound, and the join's
    // routing over its centroids is no better.
    if (!std::isfinite(lists.code_error)) {
      throw duckdb::InvalidInputException(
        fn + ": storage => 'int8' needs rows whose squared norms fit FP32 (under about 1.8e19 a " +
        "row); use 'float32'");
    }
  }

  phase("pass 2 scatter");
  if (auto const* gpu =
        c.space->get_memory_resource_as<cucascade::memory::reservation_aware_resource_adaptor>();
      dbg && gpu != nullptr) {
    std::fprintf(stderr,
                 "[vecjoin-lists] device bytes peak so far: %zu\n",
                 gpu->get_peak_total_allocated_bytes());
  }
  if (dbg && want_int8) {
    std::fprintf(
      stderr,
      "[vecjoin-lists] int8 pieces: rotation %.4f rotate %.4f range %.4f code %.4f chunks %zu "
      "code_scale %.6g code_error %.6g slack %.6g\n",
      t_rotation,
      t_rotate,
      t_range,
      t_code,
      n_chunks,
      lists.code_scale,
      lists.code_error,
      code_rotation_slack(rotation_ref(), dim));
  }

  cluster_lists_result result;
  result.n_rows     = n_rows;
  result.n_clusters = n_clusters;
  result.tier       = on_device ? "gpu" : "host";
  result.encoding   = encoding == list_encoding::uint8     ? "uint8"
                      : encoding == list_encoding::float16 ? "float16"
                      : encoding == list_encoding::int8    ? "int8"
                                                           : "float32";
  result.exact_rows = lists.exact_pin ? "pin" : lists.exact_vectors ? "copy" : "none";
  result.min_list   = std::numeric_limits<std::int64_t>::max();
  for (std::int64_t k = 0; k < n_clusters; ++k) {
    auto const size =
      lists.offsets[static_cast<std::size_t>(k) + 1] - lists.offsets[static_cast<std::size_t>(k)];
    result.min_list = std::min(result.min_list, size);
    result.max_list = std::max(result.max_list, size);
    if (size == 0) { ++result.empty_lists; }
  }

  (void)index_cache;
  return result;
}

}  // namespace

cluster_lists_result run_kmeans_build_lists(duckdb::SiriusContext& ctx,
                                            const kmeans_assign_request& req,
                                            list_storage storage,
                                            bool host_tier,
                                            bool unit_rows,
                                            int8_codes int8)
{
  static const std::string fn = "sirius_kmeans_build_lists";
  // Unit rows refused before the pin is looked for, the width once the clustering is known.
  if (unit_rows && storage == list_storage::uint8) {
    check_lists_storage(fn, req, storage, unit_rows);
  }
  auto const c = resolve_context(ctx, fn, req.catalog, req.schema, req.table, req.table_identity);
  device_context_guard device_guard{c.target_gpu};
  auto& index_cache = ctx.get_cuvs_index_cache();

  auto const entry     = find_clustering_entry(ctx, req.clustering);
  auto const centroids = centroids_of(entry);
  if (entry == nullptr || centroids == nullptr) {
    throw duckdb::InvalidInputException(fn + ": no clustering named '" + req.clustering +
                                        "'; run sirius_kmeans_fit first");
  }
  if (entry->meta.dim != req.dim) {
    throw duckdb::InvalidInputException(fn + ": clustering '" + req.clustering +
                                        "' is over FLOAT[" + std::to_string(entry->meta.dim) +
                                        "] vectors but column '" + req.column + "' is FLOAT[" +
                                        std::to_string(req.dim) + "]");
  }
  check_lists_storage(fn, req, storage, unit_rows);

  // Built afresh every time, so the old copy is freed before the new one is allocated.
  index_cache.erase(lists_key(req.clustering));

  // 'auto' codes rows that are not bytes as FLOAT16 (build_lists). Where FLOAT16 lists would not
  // pass the device admission check but INT8 lists, half their size, would, it codes them as INT8
  // instead, which keeps them on the device: lists in host memory cross PCIe on every statement.
  // The check is the one build_lists applies, made here because INT8 codes need their range taken
  // in its first pass. Not for inner product, which searches FLOAT16 or FP32 lists only.
  // A statement's own lists ('exact') follow the same
  // rule under int8_codes::to_fit, and are INT8 without it under int8_codes::preferred.
  bool int8_if_float16 = false;
  bool const own_lists = storage == list_storage::exact && int8 != int8_codes::never && !unit_rows;
  if ((storage == list_storage::automatic || own_lists) && !host_tier &&
      entry->meta.metric != cuvs::distance::DistanceType::InnerProduct &&
      bound_filter_f16_supports(req.dim) &&
      bound_filter_int8_supports(req.dim, /*rescored=*/true)) {
    if (own_lists && int8 == int8_codes::preferred) {
      int8_if_float16 = true;
    } else {
      auto const values = static_cast<std::size_t>(c.n_rows()) * static_cast<std::size_t>(req.dim);
      bool const f16_fits = reserve_device_lists(index_cache, c, values * 2, c.n_rows()) != nullptr;
      int8_if_float16 =
        !f16_fits && reserve_device_lists(index_cache, c, values, c.n_rows()) != nullptr;
      if (std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
        std::fprintf(stderr,
                     "[vecjoin-lists] auto storage: float16 lists %s the device%s\n",
                     f16_fits ? "fit" : "do not fit",
                     f16_fits          ? ""
                     : int8_if_float16 ? ", int8 lists do: int8 if not bytes"
                                       : ", nor do int8 lists");
      }
    }
  }

  cluster_lists lists;
  std::size_t reserved_bytes = 0;
  auto const metric          = entry->meta.metric;
  auto const n_clusters      = entry->meta.n_lists;
  auto result                = build_lists(ctx,
                            fn,
                            req,
                            storage,
                            host_tier,
                            unit_rows,
                            c,
                            centroids.get(),
                            n_clusters,
                            metric,
                            lists,
                            reserved_bytes,
                            int8_if_float16);
  lists.centroids            = centroids;

  index_metadata meta;
  meta.kind           = index_kind::cluster_lists;
  meta.table_name     = req.table;
  meta.column_name    = req.column;
  meta.dim            = req.dim;
  meta.num_rows       = result.n_rows;
  meta.n_lists        = n_clusters;
  meta.metric         = metric;
  meta.resident_bytes = reserved_bytes;
  meta.pin_snapshot   = c.pin->snapshot_identity;
  index_cache.insert(lists_key(req.clustering),
                     std::move(meta),
                     make_cuvs_index(std::move(lists)),
                     rmm::cuda_stream{});
  // unpin_table drops the lists of the pin it removes, and may have run since the pin was found.
  auto const pin = ctx.get_scan_manager().find_pinned_entry_for_duckdb_table(
    req.catalog, req.schema, req.table, req.table_identity);
  if (pin == nullptr || pin->snapshot_identity != c.pin->snapshot_identity) {
    index_cache.erase(lists_key(req.clustering));
    throw duckdb::InvalidInputException(fn + ": the pin of table '" + req.table +
                                        "' was dropped while its lists were built");
  }
  return result;
}

statement_lists build_statement_lists(duckdb::SiriusContext& ctx,
                                      op::vector_chunk_source& chunks,
                                      std::int64_t dim,
                                      const std::string& metric,
                                      std::int64_t n_clusters)
{
  static const std::string fn = "vector join";
  auto& memory_manager        = ctx.get_memory_manager();
  auto gpu_spaces  = memory_manager.get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
  auto host_spaces = memory_manager.get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
  if (gpu_spaces.empty() || host_spaces.empty()) {
    throw duckdb::InvalidInputException(fn + ": no GPU or HOST memory space available");
  }
  auto* space = const_cast<cucascade::memory::memory_space*>(gpu_spaces.front());
  kmeans_context const c{space, host_spaces.front(), nullptr, space->get_device_id(), &chunks};
  device_context_guard device_guard{c.target_gpu};

  // What build_lists_in_query asks of a pinned column: the fit's defaults, and lists that answer
  // exactly, FLOAT16 for the metrics that score from them.
  bool const cosine  = metric == "cosine";
  auto const storage = cosine || metric == "ip" ? list_storage::float16 : list_storage::exact;
  kmeans_assign_request assign;
  assign.column = "vector";
  assign.dim    = dim;
  check_lists_storage(fn, assign, storage, cosine);

  kmeans_fit_request fit;
  fit.column = assign.column;
  fit.dim    = dim;
  fit.spec.n_clusters =
    std::clamp<std::int64_t>(n_clusters, 1, std::max<std::int64_t>(c.n_rows(), 1));
  statement_lists out;
  auto const fitted = fit_centroids(ctx, fn, fit, c, /*erase_named=*/false, out.centroids);
  auto const build  = [&](list_storage as) {
    if (auto const* v = std::getenv("SIRIUS_VSS_TEST_LISTS_DECLINE");
        v != nullptr && std::string_view{v} == "float16" && as != list_storage::float32) {
      throw std::runtime_error("SIRIUS_VSS_TEST_LISTS_DECLINE=float16");
    }
    out.lists                  = std::make_unique<cluster_lists>();
    std::size_t reserved_bytes = 0;
    out.result                 = build_lists(ctx,
                             fn,
                             assign,
                             as,
                             /*host_tier=*/false,
                             cosine,
                             c,
                             out.centroids.get(),
                             fitted.n_clusters,
                             ann_distance_type_from_metric(fit.metric),
                             *out.lists,
                             reserved_bytes);
  };
  // FLOAT16 lists keep an FP32 copy of the rows on the host, and stage it there as they are
  // built. Where the host pool cannot hold that beside the scanned corpus, FP32 lists on the
  // device answer exactly without it.
  try {
    build(storage);
  } catch (duckdb::InterruptException const&) {
    throw;
  } catch (std::exception const& e) {
    if (std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
      std::fprintf(stderr,
                   "[vecjoin-lists] float16 lists with their FP32 host copy failed (%s); "
                   "building FP32 lists instead\n",
                   e.what());
    }
    SIRIUS_LOG_INFO("[vector join] float16 statement lists failed ({}); building FP32 lists",
                    e.what());
    build(list_storage::float32);
  }
  return out;
}

cucascade::read_only_data_batch lock_host_list_chunk(const cluster_lists& lists,
                                                     std::size_t chunk,
                                                     ::cuda::stream_ref stream)
{
  auto const& batch = lists.chunk_batches.at(chunk);
  {
    auto ro = batch->to_read_only();
    if (ro.get_current_tier() == cucascade::memory::Tier::HOST) { return ro; }
    std::ignore = cucascade::data_batch::to_idle(std::move(ro));
  }
  // The downgrade executor moved it on; the engine brings it back to the lists' host space.
  auto prepared =
    pipeline::lock_and_prepare_batch(batch, lists.host_space, ::cuda::stream_ref{stream.get()});
  if (!prepared) {
    throw std::runtime_error("[vss] cluster list chunk " + std::to_string(chunk) +
                             " could not be brought back to host memory");
  }
  return std::visit([](auto& r) { return std::move(r.ro_lock); }, *prepared);
}

void copy_host_list_rows(const cluster_lists& lists,
                         const cucascade::read_only_data_batch& ro,
                         std::int64_t row0,
                         std::int64_t rows,
                         std::byte* dst,
                         ::cuda::stream_ref stream)
{
  auto const* data = ro.get_data();
  if (data == nullptr) { throw std::runtime_error("[vss] cluster list chunk has no data"); }
  auto const& table      = data->cast<cucascade::host_data_representation>().get_host_table();
  auto const& alloc      = *table->allocation;
  auto const block_bytes = alloc.block_size();
  auto offset            = static_cast<std::size_t>(row0) * lists.row_bytes();
  auto remaining         = static_cast<std::size_t>(rows) * lists.row_bytes();
  while (remaining > 0) {
    auto const block    = offset / block_bytes;
    auto const in_block = offset % block_bytes;
    auto const bytes    = std::min(remaining, block_bytes - in_block);
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      dst, alloc.at(block).data() + in_block, bytes, cudaMemcpyHostToDevice, stream.get()));
    dst += bytes;
    offset += bytes;
    remaining -= bytes;
  }
}

std::unique_ptr<cucascade::host_data_representation> run_kmeans_centroids(
  duckdb::SiriusContext& ctx, const std::string& clustering)
{
  static const std::string fn = "sirius_kmeans_centroids";

  auto& memory_manager = ctx.get_memory_manager();
  auto gpu_spaces      = memory_manager.get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
  auto host_spaces     = memory_manager.get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
  if (gpu_spaces.empty() || host_spaces.empty()) {
    throw duckdb::InvalidInputException(fn + ": no GPU or HOST memory space available");
  }
  auto* space = const_cast<cucascade::memory::memory_space*>(gpu_spaces.front());
  device_context_guard device_guard{space->get_device_id()};
  rmm::cuda_stream stream_owner;
  ::cuda::stream_ref stream = stream_owner;
  auto const mr             = space->get_default_allocator();

  auto const entry = find_clustering_entry(ctx, clustering);
  if (entry == nullptr) {
    throw duckdb::InvalidInputException(fn + ": no clustering named '" + clustering + "'");
  }
  auto const centroids = centroids_of(entry);
  if (centroids == nullptr) {
    throw duckdb::InvalidInputException(fn + ": clustering '" + clustering +
                                        "' holds no centroids");
  }

  auto const dim    = entry->meta.dim;
  auto const values = cudf::lists_column_view(centroids->view()).child();
  auto const total  = values.size();

  cudf::numeric_scalar<std::int32_t> const zero(0, true, stream);
  cudf::numeric_scalar<std::int32_t> const one(1, true, stream);
  cudf::numeric_scalar<std::int32_t> const width(static_cast<std::int32_t>(dim), true, stream);

  // Position in the flattened [n_clusters, dim] buffer splits into its two coordinates by
  // division and remainder, which is what puts the centroids in long form.
  auto const positions = cudf::sequence(total, zero, one, stream, mr);
  auto cluster_ids     = cudf::binary_operation(positions->view(),
                                            width,
                                            cudf::binary_operator::DIV,
                                            cudf::data_type{cudf::type_id::INT32},
                                            stream,
                                            mr);
  auto dim_index       = cudf::binary_operation(positions->view(),
                                          width,
                                          cudf::binary_operator::MOD,
                                          cudf::data_type{cudf::type_id::INT32},
                                          stream,
                                          mr);

  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(std::move(cluster_ids));
  columns.push_back(std::move(dim_index));
  columns.push_back(std::make_unique<cudf::column>(values, stream, mr));
  auto table = std::make_unique<cudf::table>(std::move(columns));

  return vss_table_to_host(*space, *host_spaces.front(), stream, std::move(table));
}

}  // namespace sirius::vss
