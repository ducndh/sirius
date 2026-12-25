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

// The corpus side of a clustered or keyed join as every block reads it: where each cluster's rows
// lie in the corpus chunks, and the keys a join by row order compares. It writes the operator's
// cluster runs, centroid index and key columns once, under the operator's mutex; the routing and
// the preparation of an answer ask for them.

#include "cuda/vss/cudf_raft_interop.hpp"
#include "op/vector_join_block_task.hpp"
#include "op/vector_join_chunk_sources.hpp"
#include "scan_manager/sirius_scan_manager.hpp"
#include "vss/cluster_lists.hpp"
#include "vss/pinned_column.hpp"
#include "vss/sirius_physical_vector_join_stream.hpp"

#include <cudf/column/column.hpp>
#include <cudf/types.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sirius::op {

/// One chunk of an `earlier_by` column as INT64 into @p out. Integer columns without nulls only: a
/// null key compares false against every other, which the best-match fold has no encoding for.
void copy_earlier_keys(cudf::column_view const& keys,
                       std::int64_t* out,
                       std::string const& name,
                       ::cuda::stream_ref stream,
                       rmm::device_async_resource_ref mr)
{
  if (!cudf::is_integral_not_bool(keys.type())) {
    throw std::runtime_error("[sirius_physical_vector_join_stream] earlier_by column '" + name +
                             "' must be an integer column");
  }
  if (keys.has_nulls()) {
    throw std::runtime_error("[sirius_physical_vector_join_stream] earlier_by column '" + name +
                             "' holds NULLs, which a best-match join cannot order");
  }
  if (keys.size() == 0) { return; }
  std::unique_ptr<cudf::column> widened;
  auto view = keys;
  if (keys.type().id() != cudf::type_id::INT64) {
    widened = cudf::cast(keys, cudf::data_type{cudf::type_id::INT64}, stream, mr);
    view    = widened->view();
  }
  CUDF_CUDA_TRY(cudaMemcpyAsync(out,
                                view.data<std::int64_t>(),
                                static_cast<std::size_t>(view.size()) * sizeof(std::int64_t),
                                cudaMemcpyDeviceToDevice,
                                stream.get()));
  // The caller drops the staged chunk, and this drops the widened copy, once it returns.
  stream.sync();
}

bool sirius_physical_vector_join_stream::corpus_reread() const
{
  return (_lists != nullptr && _lists->tier == cucascade::memory::Tier::HOST) ||
         (_lists == nullptr && _build_side != nullptr);
}

//===----------------------------------------------------------------------===//
// Execution
//===----------------------------------------------------------------------===//
void sirius_physical_vector_join_stream::ensure_cluster_index(
  ::cucascade::memory::memory_space& space,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  std::lock_guard<std::mutex> const lock(_op_mutex);
  if (_cluster_index_built) { return; }

  _n_clusters = static_cast<std::int64_t>(
    vss::list_column_as_dataset_view(_centroids->view(), _request.dim).extent(0));

  // Lists carry their order on the host already: list c is one range of layout rows, and a
  // chunk is a fixed range of them, so the runs are the overlaps of the two.
  if (_lists != nullptr) {
    if (_lists->n_clusters != _n_clusters) {
      throw std::runtime_error("[sirius_physical_vector_join_stream] lists hold " +
                               std::to_string(_lists->n_clusters) + " clusters but clustering '" +
                               _request.clustering + "' has " + std::to_string(_n_clusters));
    }
    auto const n_chunks = static_cast<std::size_t>(_lists->num_chunks());
    _cluster_rows.assign(static_cast<std::size_t>(_n_clusters), 0);
    _chunk_cluster_runs.assign(n_chunks, {});
    _chunk_row_base.assign(n_chunks, 0);
    for (std::size_t j = 0; j < n_chunks; ++j) {
      _chunk_row_base[j] = static_cast<std::int64_t>(j) * _lists->chunk_rows;
    }
    for (std::int64_t c = 0; c < _n_clusters; ++c) {
      auto const lo                              = _lists->offsets[static_cast<std::size_t>(c)];
      auto const hi                              = _lists->offsets[static_cast<std::size_t>(c) + 1];
      _cluster_rows[static_cast<std::size_t>(c)] = hi - lo;
      for (auto r = lo; r < hi;) {
        auto const j    = r / _lists->chunk_rows;
        auto const base = _chunk_row_base[static_cast<std::size_t>(j)];
        auto const end  = std::min(hi, base + _lists->chunk_rows);
        _chunk_cluster_runs[static_cast<std::size_t>(j)].push_back(
          chunk_cluster_run{static_cast<std::int32_t>(c), r - base, end - base});
        r = end;
      }
    }
    _cluster_index_built = true;
    return;
  }

  // The labels come from wherever the vectors come from, and chunk for chunk: a label's meaning
  // is its position in the corpus row order, so reading them from a second source -- a pin
  // behind a build-phase scan, say -- would be reading a different row order.
  std::unique_ptr<vector_chunk_source> build_labels;
  std::shared_ptr<const scan_manager::pinned_entry> pin;
  if (_build_side) {
    // The plan generator projects the corpus scan as [vector, emitted columns..., cluster id],
    // so the cluster column's position is arithmetic rather than a name lookup -- the same
    // arrangement that puts the vector column at 0. A `dim` of 1 gives the source a four-byte
    // row width, which is what one INT32 label per row occupies.
    // With the context, like the corpus source: a label batch the engine took to disk comes
    // back through the host space.
    build_labels =
      make_materialized_chunk_source(*_build_side,
                                     /*column_index=*/1 + _request.right.output_columns.size(),
                                     /*dim=*/1,
                                     batch_telemetry(),
                                     _sirius_ctx);
  } else {
    pin = _scan_manager->find_pinned_entry_for_duckdb_table(_request.right.catalog,
                                                            _request.right.schema,
                                                            _request.right.table,
                                                            _request.right.table_identity);
    if (pin == nullptr) {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] clustering needs the corpus table '" +
        _request.right.table + "' pinned");
    }
  }

  // A corpus stored in half precision beside its FP32 rows: each row's rounding error is read
  // here once, four bytes a row, so no pass over the corpus reads the errors again.
  std::unique_ptr<vector_chunk_source> build_errors;
  if (_build_side && _half_error_column) {
    build_errors = make_materialized_chunk_source(
      *_build_side, *_half_error_column, /*dim=*/1, batch_telemetry(), _sirius_ctx);
    _half_row_error.clear();
    _half_row_error.reserve(static_cast<std::size_t>(_right_total_rows));
    _half_chunk_error.assign(_corpus->num_chunks(), 0.f);
  }
  // And where each row's FP32 row is, when those are kept beside the corpus: eight bytes a row.
  std::unique_ptr<vector_chunk_source> build_positions;
  if (_build_side && _half_position_column) {
    build_positions = make_materialized_chunk_source(
      *_build_side, *_half_position_column, /*dim=*/2, batch_telemetry(), _sirius_ctx);
    _half_row_source.clear();
    _half_row_source.reserve(static_cast<std::size_t>(_right_total_rows));
  }

  // And each row's routing, when the rows carry it: probes ids a row, two bytes each up to
  // 65,536 clusters.
  std::unique_ptr<vector_chunk_source> build_routes;
  if (_build_side && _route_column) {
    build_routes = make_materialized_chunk_source(
      *_build_side, *_route_column, _route_probes, batch_telemetry(), _sirius_ctx);
    _carried_route16.clear();
    _carried_route32.clear();
    auto const routes = static_cast<std::size_t>(_right_total_rows * _route_probes);
    if (_n_clusters <= 65536) {
      _carried_route16.reserve(routes);
    } else {
      _carried_route32.reserve(routes);
    }
  }

  auto const n_chunks = build_labels
                          ? build_labels->num_chunks()
                          : vss::pinned_column_chunk_count(*pin, _request.build_cluster_column);
  if (n_chunks != _corpus->num_chunks()) {
    throw std::runtime_error(
      "[sirius_physical_vector_join_stream] cluster column '" + _request.build_cluster_column +
      "' has " + std::to_string(n_chunks) + " chunks but the vector column has " +
      std::to_string(_corpus->num_chunks()) + "; both must come from the same corpus");
  }

  _cluster_rows.assign(static_cast<std::size_t>(_n_clusters), 0);
  _chunk_cluster_runs.clear();
  _chunk_cluster_runs.resize(n_chunks);
  _chunk_row_base.assign(n_chunks, 0);

  // The cluster column is read to the host one chunk at a time: it is one INT32 per corpus
  // row, so even a 100M-row corpus is 400 MB, and having it host-side turns slice lookup into
  // arithmetic instead of a device round-trip on every probe run. Read per chunk rather than
  // flattened because a slice is only searchable once its own chunk is staged, so what the
  // fold needs is chunk-local rows -- a corpus row index would have to be undone again.
  std::vector<std::int32_t> labels;
  std::int64_t row_base = 0;
  // Chunks that start below the highest label of the chunks before them, and their rows: chunks
  // come in the order the build finished them, which need not be cluster order (debug only).
  std::int64_t highest_label = -1, chunks_behind = 0, rows_behind = 0;
  for (std::size_t j = 0; j < n_chunks; ++j) {
    _chunk_row_base[j] = row_base;

    // Both staged chunks are declared here so whichever one holds the labels outlives the copy.
    staged_vector_chunk staged_build;
    vss::staged_pinned_chunk staged_pin;
    cudf::column_view labels_view;
    if (build_labels) {
      staged_build = stage_for_fold(*build_labels, j, space, stream, stream);
      labels_view  = staged_build.view;
    } else {
      staged_pin = vss::stage_pinned_column_chunk(
        *pin, _request.build_cluster_column, j, space, stream, batch_telemetry());
      labels_view = staged_pin.view;
    }
    // A pin may store the ids narrowed (compressed materialization keeps the narrowest integer
    // type that holds them), so any integer width is widened back rather than refused.
    std::unique_ptr<cudf::column> widened_labels;
    if (labels_view.type().id() != cudf::type_id::INT32) {
      if (!cudf::is_integral(labels_view.type())) {
        throw std::runtime_error("[sirius_physical_vector_join_stream] cluster column '" +
                                 _request.build_cluster_column +
                                 "' must be an integer; sirius_kmeans_assign emits cluster_id "
                                 "as INTEGER");
      }
      widened_labels = cudf::cast(labels_view,
                                  cudf::data_type{cudf::type_id::INT32},
                                  stream,
                                  cudf::get_current_device_resource_ref());
      labels_view    = widened_labels->view();
    }
    auto const rows = static_cast<std::size_t>(labels_view.size());
    if (rows == 0) { continue; }

    labels.resize(rows);
    CUDF_CUDA_TRY(cudaMemcpyAsync(labels.data(),
                                  labels_view.data<std::int32_t>(),
                                  rows * sizeof(std::int32_t),
                                  cudaMemcpyDeviceToHost,
                                  stream.get()));
    stream.sync();
    row_base += static_cast<std::int64_t>(rows);

    if (build_errors) {
      auto const staged_errors = stage_for_fold(*build_errors, j, space, stream, stream);
      if (staged_errors.view.type().id() != cudf::type_id::FLOAT32 ||
          static_cast<std::size_t>(staged_errors.view.size()) != rows) {
        throw std::runtime_error("[sirius_physical_vector_join_stream] corpus batch " +
                                 std::to_string(j) +
                                 " does not carry its rows' half-precision rounding errors");
      }
      auto const before = _half_row_error.size();
      _half_row_error.resize(before + rows);
      CUDF_CUDA_TRY(cudaMemcpyAsync(_half_row_error.data() + before,
                                    staged_errors.view.data<float>(),
                                    rows * sizeof(float),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      stream.sync();
      // An error that is not a number (a value outside half's range) is no bound: infinite.
      float largest = 0.f;
      for (auto i = before; i < _half_row_error.size(); ++i) {
        auto& error = _half_row_error[i];
        if (!(error >= 0.f)) { error = std::numeric_limits<float>::infinity(); }
        largest = std::max(largest, error);
      }
      _half_chunk_error[j] = largest;
    }
    if (build_positions) {
      auto const staged_positions = stage_for_fold(*build_positions, j, space, stream, stream);
      if (staged_positions.view.type().id() != cudf::type_id::INT64 ||
          static_cast<std::size_t>(staged_positions.view.size()) != rows) {
        throw std::runtime_error("[sirius_physical_vector_join_stream] corpus batch " +
                                 std::to_string(j) +
                                 " does not carry where its rows' FP32 copies are");
      }
      auto const before = _half_row_source.size();
      _half_row_source.resize(before + rows);
      CUDF_CUDA_TRY(cudaMemcpyAsync(_half_row_source.data() + before,
                                    staged_positions.view.data<std::int64_t>(),
                                    rows * sizeof(std::int64_t),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      stream.sync();
    }
    if (build_routes) {
      auto const staged_routes = stage_for_fold(*build_routes, j, space, stream, stream);
      auto const view = vss::list_column_as_dataset_view(staged_routes.view, _route_probes);
      if (static_cast<std::size_t>(view.extent(0)) != rows) {
        throw std::runtime_error("[sirius_physical_vector_join_stream] corpus batch " +
                                 std::to_string(j) + " does not carry its rows' routing");
      }
      std::vector<float> ids(rows * static_cast<std::size_t>(_route_probes));
      CUDF_CUDA_TRY(cudaMemcpyAsync(ids.data(),
                                    view.data_handle(),
                                    ids.size() * sizeof(float),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      stream.sync();
      bool const narrow = _n_clusters <= 65536;
      for (auto const f : ids) {
        auto const c = static_cast<std::int64_t>(f);
        if (!(f >= 0.f) || static_cast<float>(c) != f || c >= _n_clusters) {
          throw std::runtime_error("[sirius_physical_vector_join_stream] corpus batch " +
                                   std::to_string(j) + " routes a row to cluster " +
                                   std::to_string(f));
        }
        if (narrow) {
          _carried_route16.push_back(static_cast<std::uint16_t>(c));
        } else {
          _carried_route32.push_back(static_cast<std::int32_t>(c));
        }
      }
    }

    // A chunk is read as runs of one cluster each, and a cluster may come as several runs --
    // within a chunk as across chunks, since a slice carries its own chunk and nothing reads
    // across a run. A build phase's batches are ordered spans of an ORDER BY, but the stage that
    // coalesces them into chunks joins spans in the order they finish, so a chunk can be two
    // sorted runs back to back. Only a corpus never put in cluster order is refused: its runs
    // are a few rows long, and the search would visit it a few rows at a time.
    if (labels.front() < highest_label) {
      ++chunks_behind;
      rows_behind += static_cast<std::int64_t>(rows);
    }
    highest_label =
      std::max<std::int64_t>(highest_label, *std::max_element(labels.begin(), labels.end()));
    auto const runs_before = _chunk_cluster_runs[j].size();
    std::size_t start      = 0;
    for (std::size_t i = 1; i <= rows; ++i) {
      if (i < rows && labels[i] == labels[start]) { continue; }
      auto const c = labels[start];
      if (c < 0 || c >= _n_clusters) {
        throw std::runtime_error("[sirius_physical_vector_join_stream] cluster column '" +
                                 _request.build_cluster_column + "' holds id " + std::to_string(c) +
                                 ", outside the clustering's " + std::to_string(_n_clusters) +
                                 " clusters");
      }
      auto& runs = _chunk_cluster_runs[j];
      runs.push_back(
        chunk_cluster_run{c, static_cast<std::int64_t>(start), static_cast<std::int64_t>(i)});
      _cluster_rows[static_cast<std::size_t>(c)] += static_cast<std::int64_t>(i - start);
      start = i;
    }
    auto const chunk_runs = _chunk_cluster_runs[j].size() - runs_before;
    if (chunk_runs > 1024 && rows < 8 * chunk_runs) {
      throw std::runtime_error(
        "[sirius_physical_vector_join_stream] corpus chunk " + std::to_string(j) +
        " is not stored in cluster order: " + std::to_string(chunk_runs) + " runs over " +
        std::to_string(rows) + " rows. Materialize the corpus with ORDER BY " +
        _request.build_cluster_column);
    }
  }
  // A corpus of no rows (empty, every row deleted or filtered out) has no labels either; one that
  // has rows must have them.
  if (row_base == 0 && _right_total_rows > 0) {
    throw std::runtime_error("[sirius_physical_vector_join_stream] cluster column '" +
                             _request.build_cluster_column + "' is empty");
  }
  // Only on the pinned path: there _right_total_rows is the pin's own count and exact, while on
  // the build path it is summed from per-batch sizes that a spilled batch reports in bytes, so a
  // mismatch there would mean the estimate is loose rather than that the labels are wrong.
  if (pin != nullptr && row_base != _right_total_rows) {
    throw std::runtime_error("[sirius_physical_vector_join_stream] cluster column has " +
                             std::to_string(row_base) + " rows but the corpus has " +
                             std::to_string(_right_total_rows) +
                             "; both must come from the same pin");
  }

  _half_host.corpus_rows =
    vss::capacity_bytes(_half_row_error, _half_row_source, _carried_route16, _carried_route32);
  _cluster_index_built = true;
  if (std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
    std::fprintf(stderr,
                 "[vecjoin-phase] corpus chunk order: %lld of %zu chunks (%lld rows) start below "
                 "a label of a chunk before them\n",
                 static_cast<long long>(chunks_behind),
                 _chunk_cluster_runs.size(),
                 static_cast<long long>(rows_behind));
  }

  if (build_errors && std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
    std::size_t inexact = 0;
    float largest       = 0.f;
    for (auto const error : _half_row_error) {
      inexact += error > 0.f ? 1 : 0;
      largest = std::max(largest, error);
    }
    std::fprintf(stderr,
                 "[vecjoin-phase] half-stored corpus: %zu of %zu rows differ from their half "
                 "copy, by at most %.6g\n",
                 inexact,
                 _half_row_error.size(),
                 static_cast<double>(largest));
  }
}

void sirius_physical_vector_join_stream::ensure_earlier_keys(
  ::cucascade::memory::memory_space& space,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  std::lock_guard<std::mutex> const lock(_op_mutex);
  if (_earlier_keys_built) { return; }
  if (_right_pin == nullptr || _left_pin == nullptr) {
    throw std::runtime_error(
      "[sirius_physical_vector_join_stream] earlier_by needs both tables pinned");
  }
  auto const bytes = static_cast<std::size_t>(_right_total_rows) * sizeof(std::int64_t);
  // Every task of the query reads them, so they are allocated the way the lists are: on the
  // default stream, outside any one task's.
  auto const persistent    = cudf::get_default_stream();
  auto const persistent_mr = space.get_default_allocator();
  // Row positions are their own keys: nothing is read, and over lists the row map is the keys.
  // A probe task only has to know where its chunk starts, from the chunks' own row counts (the
  // chunk source's are estimates from byte sizes, good for a reservation and not for an order).
  std::unique_ptr<rmm::device_buffer> keys;
  if (_request.key_is_rowid) {
    std::vector<std::int64_t> base{0};
    if (_left_pin->tier == cucascade::memory::Tier::HOST) {
      for (auto const& chunk : _left_pin->host_chunks) {
        auto const& columns = uncompressed_host_chunk(*chunk).get_host_table()->columns;
        base.push_back(base.back() + (columns.empty() ? 0 : columns.front().num_rows));
      }
    } else {
      for (auto const& view :
           vss::pinned_column_chunk_views(*_left_pin, _request.left.column, space)) {
        base.push_back(base.back() + view.size());
      }
    }
    _probe_row_base = std::move(base);
  } else {
    auto const& name    = _request.earlier_by;
    auto const n_chunks = vss::pinned_column_chunk_count(*_right_pin, name);
    keys                = std::make_unique<rmm::device_buffer>(bytes, persistent, persistent_mr);
    std::int64_t row    = 0;
    for (std::size_t j = 0; j < n_chunks; ++j) {
      auto const staged =
        vss::stage_pinned_column_chunk(*_right_pin, name, j, space, stream, batch_telemetry());
      auto const rows = static_cast<std::int64_t>(staged.view.size());
      if (row + rows > _right_total_rows) { break; }
      copy_earlier_keys(
        staged.view, static_cast<std::int64_t*>(keys->data()) + row, name, stream, mr);
      row += rows;
    }
    if (row != _right_total_rows) {
      throw std::runtime_error("[sirius_physical_vector_join_stream] earlier_by column '" + name +
                               "' does not hold the corpus's " + std::to_string(_right_total_rows) +
                               " rows");
    }
  }
  if (_lists != nullptr) {
    std::unique_ptr<rmm::device_buffer> layout;
    void const* layout_keys = _lists->row_ids->data();
    if (keys) {
      layout = std::make_unique<rmm::device_buffer>(bytes, persistent, persistent_mr);
      vss::gather_bytes(keys->data(),
                        sizeof(std::int64_t),
                        static_cast<std::int64_t const*>(_lists->row_ids->data()),
                        _right_total_rows,
                        layout->data(),
                        stream);
      layout_keys = layout->data();
    }
    // Lists keep the pin's row order, so a corpus stored in key order has ascending keys within
    // each list, and row positions always do. Checked rather than assumed: the cut it allows
    // would drop pairs otherwise.
    std::vector<std::int64_t> host(static_cast<std::size_t>(_right_total_rows));
    CUDF_CUDA_TRY(
      cudaMemcpyAsync(host.data(), layout_keys, bytes, cudaMemcpyDefault, stream.get()));
    stream.sync();
    bool ascending = true;
    for (std::size_t c = 0; ascending && c + 1 < _lists->offsets.size(); ++c) {
      auto const first = host.begin() + _lists->offsets[c];
      auto const last  = host.begin() + _lists->offsets[c + 1];
      ascending        = std::is_sorted(first, last);
    }
    if (ascending) { _layout_key_host = std::move(host); }
    _layout_key = std::move(layout);
  }
  _corpus_key         = std::move(keys);
  _earlier_keys_built = true;
}

}  // namespace sirius::op
