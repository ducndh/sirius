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

#include "op/sirius_physical_vector_cluster_label.hpp"

#include "cuda/vss/cudf_raft_interop.hpp"
#include "data/data_batch_utils.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "sirius/exception.hpp"
#include "sirius_context.hpp"
#include "telemetry/nvtx.hpp"
#include "vss/cluster_lists.hpp"
#include "vss/device_copy.hpp"
#include "vss/raft_handles.hpp"
#include "vss/statement_fit.hpp"
#include "vss/vector_clustering.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/cudf_utils.hpp>
#include <cudf/filling.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/sorting.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/unary.hpp>

#include <raft/core/device_resources.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <cucascade/data/data_batch.hpp>
#include <cucascade/data/data_repository.hpp>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace sirius {
namespace op {

namespace {

/// A row of a smaller norm has one under 65504 in half precision too, whatever its components round
/// to.
constexpr float kHalfRowNormLimit = 65400.f;

}  // namespace

sirius_physical_vector_cluster_label::sirius_physical_vector_cluster_label(
  duckdb::vector<sirius::logical_type> types,
  std::size_t vector_column,
  std::size_t label_index,
  const cudf::column* centroids,
  std::int64_t dim,
  cuvs::distance::DistanceType metric,
  std::size_t estimated_cardinality)
  : sirius_physical_operator(
      SiriusPhysicalOperatorType::VECTOR_CLUSTER_LABEL, std::move(types), estimated_cardinality),
    _vector_column(vector_column),
    _label_index(label_index),
    _centroids(centroids),
    _dim(dim),
    _metric(metric)
{
  if (_centroids == nullptr) {
    throw invalid_input_exception(
      "[sirius_physical_vector_cluster_label] a clustering's centroids are required.");
  }
}

std::size_t sirius_physical_vector_cluster_label::no_history_peak_memory_estimate(
  const input_stats& stats) const
{
  auto const d    = static_cast<std::size_t>(_dim);
  auto const kept = memory::saturating_mul(stats.bytes, _store_half && !_exact_side ? 3 : 2);
  if (_route_probes <= 0 || d == 0) { return kept; }
  // Routing ranks the batch while it is held, at most one row per vector's FP32 values.
  auto const rows = static_cast<std::int64_t>(stats.bytes / (d * sizeof(float)));
  // The routes themselves, and what the labeler holds to rank them.
  auto const routing =
    static_cast<std::size_t>(rows * _route_probes) * sizeof(std::int32_t) +
    vss::centroid_labeler_route_bytes(
      rows, static_cast<std::int64_t>(_centroids->size()), _dim, _route_probes, _metric);
  return std::max(kept, stats.bytes + routing);
}

void sirius_physical_vector_cluster_label::publish_ranges(::cuda::stream_ref stream)
{
  auto key = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
                                       static_cast<cudf::size_type>(_range_upper.size()),
                                       cudf::mask_state::UNALLOCATED,
                                       stream,
                                       cudf::get_current_device_resource_ref());
  CUDF_CUDA_TRY(cudaMemcpyAsync(key->mutable_view().data<std::int32_t>(),
                                _range_upper.data(),
                                _range_upper.size() * sizeof(std::int32_t),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  // Tasks on other streams read the boundaries as soon as the layout is ready.
  CUDF_CUDA_TRY(cudaStreamSynchronize(stream.get()));
  std::vector<std::unique_ptr<cudf::column>> keys;
  keys.push_back(std::move(key));
  sort_range_layout::stats chosen;
  chosen.est_source = "cluster ids";
  chosen.num_ranges = _range_upper.size() + 1;
  _range_layout->set_partitions(
    chosen.num_ranges, std::make_unique<cudf::table>(std::move(keys)), {}, chosen);
}

std::unique_ptr<operator_data> sirius_physical_vector_cluster_label::execute(
  const operator_data& input_data, ::cuda::stream_ref stream)
{
  nvtx_scoped_range nvtx_range{"sirius_physical_vector_cluster_label::execute"};
  if (_statement != nullptr && !vss::statement_clustering_fitted(*_statement)) {
    throw invalid_input_exception(
      "[sirius_physical_vector_cluster_label] the statement's clustering was not fitted before "
      "its rows were labelled");
  }
  auto& input        = dynamic_cast<const pipelineable_operator_data&>(input_data);
  auto input_batches = input.get_read_only_batches();
  ::cuda::stream_ref const task_stream{stream.get()};
  if (_range_layout) {
    std::call_once(_ranges_published, [&] { publish_ranges(task_stream); });
  }

  // Built here, on the task's thread and stream: device memory is accounted to the thread that
  // allocates it, and the handle's workspace is tied to the stream.
  raft::device_resources res{task_stream};
  bool handles = false;
  std::optional<vss::centroid_labeler> labeler;
  // The routes of cluster-ordered mode put each row's own cluster first, so the labeler ranks the
  // routes and its label is their first.
  bool const routes_label = _route_probes > 0 && vss::routes_lead_with_label(_metric);

  std::vector<std::shared_ptr<cucascade::data_batch>> output_batches;
  output_batches.reserve(input_batches.size());
  for (auto& input_ro : input_batches) {
    auto const input_view = sirius::get_cudf_table_view(input_ro);
    auto& mem             = *input_ro.get_memory_space();
    auto const mr         = mem.get_default_allocator();
    if (_vector_column >= static_cast<std::size_t>(input_view.num_columns()) ||
        _label_index > static_cast<std::size_t>(input_view.num_columns())) {
      throw invalid_input_exception(
        "[sirius_physical_vector_cluster_label] the batch does not have the planned columns.");
    }
    auto const rows = static_cast<std::size_t>(input_view.num_rows());
    if (!handles) {
      vss::use_thread_handles(res, mr, "labelling");
      handles = true;
    }
    rmm::device_uvector<std::int32_t> ids(rows, task_stream, mr);
    std::optional<rmm::device_uvector<std::int32_t>> route_ids;
    if (rows > 0 && routes_label) {
      if (!labeler) { labeler.emplace(res, _centroids->view(), _dim, _metric, mr); }
      route_ids.emplace(rows * static_cast<std::size_t>(_route_probes), task_stream, mr);
      labeler->route(input_view.column(static_cast<cudf::size_type>(_vector_column)),
                     _route_probes,
                     route_ids->data());
      auto const pitch = static_cast<std::size_t>(_route_probes) * sizeof(std::int32_t);
      CUDF_CUDA_TRY(cudaMemcpy2DAsync(ids.data(),
                                      sizeof(std::int32_t),
                                      route_ids->data(),
                                      pitch,
                                      sizeof(std::int32_t),
                                      rows,
                                      cudaMemcpyDeviceToDevice,
                                      task_stream.get()));
    } else if (rows > 0) {
      if (!labeler) { labeler.emplace(res, _centroids->view(), _dim, _metric, mr); }
      labeler->label(input_view.column(static_cast<cudf::size_type>(_vector_column)), ids.data());
    }
    if (_rows_past_half_range && rows > 0 && !_rows_past_half_range->load()) {
      auto const vectors = vss::list_column_as_dataset_view(
        input_view.column(static_cast<cudf::size_type>(_vector_column)), _dim);
      rmm::device_uvector<float> norms(rows, task_stream, mr);
      rmm::device_uvector<unsigned int> largest(1, task_stream, mr);
      CUDF_CUDA_TRY(cudaMemsetAsync(largest.data(), 0, sizeof(unsigned int), task_stream.get()));
      vss::float_row_sq_norms(vectors.data_handle(),
                              static_cast<std::int64_t>(rows),
                              _dim,
                              norms.data(),
                              largest.data(),
                              task_stream);
      unsigned int bits = 0;
      CUDF_CUDA_TRY(cudaMemcpyAsync(
        &bits, largest.data(), sizeof(bits), cudaMemcpyDeviceToHost, task_stream.get()));
      task_stream.sync();
      if (!(std::sqrt(std::bit_cast<float>(bits)) < kHalfRowNormLimit)) {
        _rows_past_half_range->store(true);
      }
    }
    std::shared_ptr<cudf::column> labels = std::make_shared<cudf::column>(
      std::move(ids), cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, task_stream, mr), 0);

    // The vectors in half precision, when asked for: the same list offsets over an INT16 child of
    // half bits.
    std::shared_ptr<cudf::column> half_values;
    std::shared_ptr<cudf::column> half_offsets;
    std::shared_ptr<cudf::column> half_errors;
    std::optional<cudf::column_view> half_vectors;
    if (_store_half && rows > 0) {
      auto const vectors = input_view.column(static_cast<cudf::size_type>(_vector_column));
      cudf::lists_column_view const lists{vectors};
      auto const values = lists.child();
      auto const n      = static_cast<std::size_t>(rows) * static_cast<std::size_t>(_dim);
      if (vectors.offset() != 0 || values.type().id() != cudf::type_id::FLOAT32 ||
          static_cast<std::size_t>(values.size()) != n || vectors.has_nulls()) {
        throw invalid_input_exception(
          "[sirius_physical_vector_cluster_label] half-precision storage needs a whole batch of "
          "FLOAT arrays of the clustering's width, without nulls.");
      }
      rmm::device_uvector<std::int16_t> half(n, task_stream, mr);
      rmm::device_uvector<float> norms(rows, task_stream, mr);
      auto* const bits = reinterpret_cast<std::uint16_t*>(half.data());
      vss::narrow_to_float16(values.data<float>(), static_cast<std::int64_t>(n), bits, task_stream);
      rmm::device_uvector<float> errors(rows, task_stream, mr);
      vss::half_rows_norms(values.data<float>(),
                           bits,
                           static_cast<std::int64_t>(rows),
                           _dim,
                           norms.data(),
                           errors.data(),
                           nullptr,
                           nullptr,
                           task_stream);
      // A row the half search cannot take is on record as such: the join then searches its
      // corpus in FP32 (sirius_physical_vector_join_stream's plan_search()).
      vss::mark_rows_past_half_range(
        norms.data(), errors.data(), static_cast<std::int64_t>(rows), task_stream);
      half_errors = std::make_shared<cudf::column>(
        std::move(errors),
        cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, task_stream, mr),
        0);
      half_values = std::make_shared<cudf::column>(
        std::move(half),
        cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, task_stream, mr),
        0);
      half_vectors.emplace(cudf::data_type{cudf::type_id::LIST},
                           vectors.size(),
                           nullptr,
                           nullptr,
                           0,
                           0,
                           std::vector<cudf::column_view>{lists.offsets(), half_values->view()});
    } else if (_store_half) {
      // No rows, and still the type every other batch of the corpus has: one offset, as a list
      // column's rows + 1, which is what the join's readers size by.
      rmm::device_uvector<std::int32_t> first_offset(1, task_stream, mr);
      CUDF_CUDA_TRY(
        cudaMemsetAsync(first_offset.data(), 0, sizeof(std::int32_t), task_stream.get()));
      half_offsets = std::make_shared<cudf::column>(
        std::move(first_offset),
        cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, task_stream, mr),
        0);
      half_values = std::make_shared<cudf::column>(
        rmm::device_uvector<std::int16_t>(0, task_stream, mr),
        cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, task_stream, mr),
        0);
      half_vectors.emplace(
        cudf::data_type{cudf::type_id::LIST},
        0,
        nullptr,
        nullptr,
        0,
        0,
        std::vector<cudf::column_view>{half_offsets->view(), half_values->view()});
    }

    std::optional<std::uint32_t> side_number;
    std::unique_ptr<cudf::column> positions;
    std::vector<cudf::column_view> cols;
    cols.reserve(static_cast<std::size_t>(input_view.num_columns()) + 3);
    for (std::size_t i = 0; i < static_cast<std::size_t>(input_view.num_columns()); ++i) {
      if (i == _label_index) { cols.push_back(labels->view()); }
      if (_rowid_column && i == *_rowid_column) { continue; }
      cols.push_back(half_vectors && i == _vector_column
                       ? *half_vectors
                       : input_view.column(static_cast<cudf::size_type>(i)));
    }
    if (_label_index == static_cast<std::size_t>(input_view.num_columns())) {
      cols.push_back(labels->view());
    }
    // Last, so no other column moves: the rows as they came, and their rounding errors.
    if (_store_half) {
      if (!half_errors) {
        half_errors = std::make_shared<cudf::column>(
          rmm::device_uvector<float>(0, task_stream, mr),
          cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, task_stream, mr),
          0);
      }
      if (_exact_side) {
        bool in_table = false;
        if (_table_rows && rows > 0) {
          auto const rowids = input_view.column(static_cast<cudf::size_type>(*_rowid_column));
          if (rowids.type().id() != cudf::type_id::INT64 || rowids.has_nulls()) {
            throw invalid_input_exception(
              "[sirius_physical_vector_cluster_label] the table positions are not a BIGINT "
              "column without nulls.");
          }
          // A batch's row groups need not be one run of the table: each run of consecutive
          // positions has to lie in recorded row groups.
          std::vector<std::int64_t> host(rows);
          vss::copy_async(
            host.data(), rowids.data<std::int64_t>(), rows, cudaMemcpyDeviceToHost, task_stream);
          task_stream.sync();
          in_table = true;
          for (std::size_t first = 0; in_table && first < rows;) {
            auto last = first;
            while (last + 1 < rows && host[last + 1] == host[last] + 1) {
              ++last;
            }
            in_table =
              host[first] >= 0 && _table_rows->covers(static_cast<std::uint64_t>(host[first]),
                                                      static_cast<std::uint64_t>(host[last]));
            first = last + 1;
          }
          if (in_table) {
            cudf::numeric_scalar<std::int64_t> const flag{
              vss::table_rows::locator(0), true, task_stream, mr};
            positions = cudf::binary_operation(rowids,
                                               flag,
                                               cudf::binary_operator::BITWISE_OR,
                                               cudf::data_type{cudf::type_id::INT64},
                                               task_stream,
                                               mr);
          }
        }
        if (!in_table) {
          // The rows go to the side as this input batch; what stays is where each one is there.
          if (rows > 0) { side_number = _exact_side->next_batch(); }
          cudf::numeric_scalar<std::int64_t> const first{
            vss::exact_rows_side::position(side_number.value_or(0), 0), true, task_stream, mr};
          positions = cudf::sequence(static_cast<cudf::size_type>(rows), first, task_stream, mr);
        }
        cols.push_back(half_errors->view());
        cols.push_back(positions->view());
      } else {
        cols.push_back(input_view.column(static_cast<cudf::size_type>(_vector_column)));
        cols.push_back(half_errors->view());
      }
    }
    std::unique_ptr<cudf::column> routes;
    if (_route_probes > 0) {
      auto const probes = static_cast<cudf::size_type>(_route_probes);
      std::unique_ptr<cudf::column> values;
      if (rows > 0) {
        auto const vectors = input_view.column(static_cast<cudf::size_type>(_vector_column));
        auto ids           = route_ids
                               ? std::move(*route_ids)
                               : vss::nearest_centroid_ids(res,
                                                 vss::list_column_as_dataset_view(vectors, _dim),
                                                 _centroids->view(),
                                                 _dim,
                                                 _route_probes,
                                                 _metric,
                                                 task_stream,
                                                 mr);
        cudf::column const as_ints{
          std::move(ids),
          cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, task_stream, mr),
          0};
        values =
          cudf::cast(as_ints.view(), cudf::data_type{cudf::type_id::FLOAT32}, task_stream, mr);
      } else {
        values = cudf::make_empty_column(cudf::data_type{cudf::type_id::FLOAT32});
      }
      cudf::numeric_scalar<std::int32_t> const zero{0, true, task_stream, mr};
      cudf::numeric_scalar<std::int32_t> const step{probes, true, task_stream, mr};
      auto offsets =
        cudf::sequence(static_cast<cudf::size_type>(rows) + 1, zero, step, task_stream, mr);
      routes = cudf::make_lists_column(
        static_cast<cudf::size_type>(rows),
        std::move(offsets),
        std::move(values),
        0,
        cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, task_stream, mr));
      cols.push_back(routes->view());
    }
    cudf::table_view out_view(cols);

    auto const order =
      cudf::sorted_order(cudf::table_view({labels->view()}), {}, {}, task_stream, mr);
    auto sorted = cudf::gather(
      out_view, order->view(), cudf::out_of_bounds_policy::DONT_CHECK, task_stream, mr);
    output_batches.push_back(
      sirius::make_data_batch(std::move(sorted), mem, stream, batch_telemetry()));
    if (side_number) {
      // The input batch itself, seen as its vector column: no copy, and it goes to the tiers
      // in the order it came. Last, so a task that fails before this leaves no batch behind.
      struct side_owner {
        cucascade::read_only_data_batch input_lock;
      };
      auto const vectors = input_view.column(static_cast<cudf::size_type>(_vector_column));
      auto const side_bytes =
        rows * static_cast<std::size_t>(_dim) * sizeof(float) + (rows + 1) * sizeof(std::int32_t);
      auto side = sirius::make_data_batch_from_view(cudf::table_view({vectors}),
                                                    side_owner{std::move(input_ro)},
                                                    side_bytes,
                                                    mem,
                                                    stream,
                                                    batch_telemetry());
      _exact_side->put(*side_number, side, [&] {
        auto const pipeline = get_pipeline();
        auto manager =
          _exact_side_context != nullptr && pipeline != nullptr
            ? _exact_side_context->get_data_repository_manager(pipeline->get_query_id())
            : nullptr;
        if (!manager || _exact_side_reader == nullptr) {
          throw invalid_input_exception(
            "[sirius_physical_vector_cluster_label] no repository manager to hold the FP32 "
            "rows kept beside a half-precision corpus.");
        }
        auto repo  = std::make_unique<cucascade::shared_data_repository>();
        auto* held = repo.get();
        manager->add_new_repository(
          _exact_side_reader->get_operator_id(), "exact_rows", std::move(repo));
        return held;
      });
    }
  }
  return std::make_unique<pipelineable_operator_data>(output_batches, input.get_position());
}

}  // namespace op
}  // namespace sirius
