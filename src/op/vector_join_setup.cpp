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

// The operator's life around its tasks: its pipelines, the one-time initialization once the corpus
// side is complete, the lists built for the statement, and the release of everything it holds at
// the end. It owns the operator's corpus, probe, centroid and list members, which are written here
// and read by every other file. The plan generator and the task creator call it; the scheduling
// files enter it through ensure_initialized_locked(), under the operator's mutex.

#include "helper/logical_type.hpp"
#include "log/logging.hpp"
#include "memory/out_of_memory.hpp"
#include "memory/sirius_memory_reservation_manager.hpp"
#include "op/sirius_physical_operator_type.hpp"
#include "op/sirius_physical_partition_consumer_operator.hpp"
#include "op/sirius_physical_passthrough_sink.hpp"
#include "op/vector_join_admission_ticket.hpp"
#include "op/vector_join_block_task.hpp"
#include "op/vector_join_chunk_sources.hpp"
#include "op/vector_join_switches.hpp"
#include "pipeline/sirius_meta_pipeline.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "scan_manager/sirius_scan_manager.hpp"
#include "sirius_context.hpp"
#include "vss/access_path_cost.hpp"
#include "vss/cluster_lists.hpp"
#include "vss/device_rates.hpp"
#include "vss/pinned_column.hpp"
#include "vss/settle_spares.hpp"
#include "vss/sirius_physical_vector_join_stream.hpp"
#include "vss/vector_join.hpp"
#include "vss/vector_join_materialized_side.hpp"

#include <cudf/column/column.hpp>

#include <rmm/error.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>
#include <cucascade/data/data_repository.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <duckdb/common/vector.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iterator>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sirius::op {

sirius_physical_vector_join_stream::sirius_physical_vector_join_stream(
  duckdb::vector<sirius::logical_type> types,
  duckdb::idx_t estimated_cardinality,
  sirius::vss::vector_join_request request,
  sirius::scan_manager::sirius_scan_manager* scan_manager,
  std::shared_ptr<sirius::vss::materialized_side_buffer> build_side,
  std::shared_ptr<sirius::vss::materialized_side_buffer> probe_side,
  const cudf::column* centroids,
  duckdb::SiriusContext* sirius_ctx)
  : sirius_physical_partition_consumer_operator(
      SiriusPhysicalOperatorType::VECTOR_JOIN_STREAM, std::move(types), estimated_cardinality),
    _build_side(std::move(build_side)),
    _probe_side(std::move(probe_side)),
    _request(std::move(request)),
    _scan_manager(scan_manager),
    _centroids(centroids),
    _sirius_ctx(sirius_ctx)
{
}

void sirius_physical_vector_join_stream::build_pipelines(
  pipeline::sirius_pipeline& current, pipeline::sirius_meta_pipeline& meta_pipeline)
{
  if (children.empty()) {
    sirius_physical_operator::build_pipelines(current, meta_pipeline);
    return;
  }

  // Mirrors sirius_physical_nested_loop_join::build_pipelines, with one child: the corpus.
  // The child is the wrap chain's CONCAT, whose own child is the PARTITION that materializes
  // the scan into this operator's build port.
  pipeline::sirius_meta_pipeline* host_meta;
  pipeline::sirius_pipeline* host_current;
  if (is_sink()) {
    auto& sink_meta = meta_pipeline.create_child_meta_pipeline(current, *this);
    host_meta       = &sink_meta;
    host_current    = sink_meta.get_base_pipeline().get();
  } else {
    meta_pipeline.get_state().add_pipeline_operator(current, *this);
    host_meta    = &meta_pipeline;
    host_current = &current;
  }

  // One child meta pipeline per fed side; each child is the wrap chain's CONCAT, whose own
  // child is the PARTITION that materializes that side's scan into this operator's port.
  for (auto& child_slot : children) {
    auto& child = *child_slot;
    D_ASSERT(child.is_sink());
    D_ASSERT(!child.children.empty());
    auto& child_meta = host_meta->create_child_meta_pipeline(*host_current, child);
    child_meta.build(*child.children[0]);
  }
}

bool sirius_physical_vector_join_stream::build_side_ready_locked()
{
  // A side is not complete -- and so its row order is not yet fixed -- until the pipeline
  // feeding it has finished. Snapshotting before that would silently join against a prefix.
  auto ready = [&](const char* port_id) {
    auto* port = get_port(port_id);
    if (port == nullptr || port->repo == nullptr) { return false; }
    return !port->src_pipeline || port->src_pipeline->is_pipeline_finished();
  };
  if (_build_side && !ready("build")) { return false; }
  if (_probe_side && !_request.probe_shares_build && !ready("default")) { return false; }
  return true;
}

//===----------------------------------------------------------------------===//
// Initialization
//===----------------------------------------------------------------------===//
void sirius_physical_vector_join_stream::ensure_initialized_locked()
{
  if (_setup == setup_stage::done || _init_error) { return; }
  // The callers are the scheduler's hooks, which run where an exception ends the process (a
  // task's destructor re-evaluates the pipeline through them). A failure is kept instead, and the
  // one task scheduled for it throws it, which fails the query the way any task's error does.
  try {
    // SIRIUS_VSS_TEST_SETUP_OOM=1 (tests only): what the setup allocates does not fit.
    if (auto const* v = std::getenv("SIRIUS_VSS_TEST_SETUP_OOM"); v != nullptr && *v == '1') {
      throw rmm::out_of_memory("injected vector join setup shortage");
    }
    initialize_locked();
  } catch (std::exception const& e) {
    // An out-of-memory would have its task run again, only to throw what is kept here.
    _init_error = memory::is_out_of_memory(e)
                    ? std::make_exception_ptr(std::runtime_error(
                        "[sirius_physical_vector_join_stream] out of memory setting up the join (" +
                        std::string(e.what()) + "): free device memory and run it again"))
                    : std::current_exception();
  } catch (...) {
    _init_error = std::current_exception();
  }
}

void sirius_physical_vector_join_stream::initialize_locked()
{
  if (_setup == setup_stage::sides) {
    if (!build_side_ready_locked()) { return; }
    open_sides_locked();
    bool const own_lists = _request.statement_clusters > 0 && _build_side != nullptr &&
                           _sirius_ctx != nullptr && _corpus->num_chunks() > 0;
    _setup = own_lists ? setup_stage::lists : setup_stage::tasks;
  }
  if (_setup == setup_stage::tasks) {
    plan_tasks_locked();
    _setup = setup_stage::done;
  }
}

void sirius_physical_vector_join_stream::open_sides_locked()
{
  if (_scan_manager == nullptr) {
    throw std::runtime_error("[sirius_physical_vector_join_stream] no scan manager set");
  }

  auto const& left  = _request.left;
  auto const& right = _request.right;

  auto left_pin = _probe_side ? nullptr
                              : _scan_manager->find_pinned_entry_for_duckdb_table(
                                  left.catalog, left.schema, left.table, left.table_identity);
  // The corpus comes from the build port on the build path, so only the probe side has to be
  // pinned there.
  auto right_pin = _build_side ? nullptr
                               : _scan_manager->find_pinned_entry_for_duckdb_table(
                                   right.catalog, right.schema, right.table, right.table_identity);
  if ((!_probe_side && left_pin == nullptr) || (!_build_side && right_pin == nullptr)) {
    throw std::runtime_error(
      "[sirius_physical_vector_join_stream] left or right table is no longer pinned");
  }
  _right_pin = right_pin;
  _left_pin  = left_pin;

  // Both sides go behind the same seam. The probe side is not assumed to be the small one: both
  // sides are large in, for example, recommender candidate generation. One task already handles
  // one probe chunk, so the probe streams the way the corpus is staged: stage the chunk this task
  // owns, search the whole corpus against it, release.
  // A self-join over a corpus labelled and sorted as it was scanned: the sort's batches come in the
  // order they finished, not in their labels' order, and a probe block is a run of consecutive
  // chunks. So the snapshot is put in the order of each batch's first and then last label before
  // anything reads positions from it, which makes a block a run of consecutive clusters. Any
  // order is a correct corpus order.
  if (_build_side && _request.probe_shares_build && _request.cluster_on_ingest) {
    auto const ordering = std::chrono::steady_clock::now();
    auto const ids      = _build_side->ensure_snapshot(*get_port("build")->repo);
    auto const ends     = materialized_column_ends(
      *_build_side, /*column_index=*/1 + _request.right.output_columns.size());
    if (ends && ends->size() == ids.size()) {
      std::vector<std::size_t> order(ids.size());
      std::iota(order.begin(), order.end(), std::size_t{0});
      std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return (*ends)[a] < (*ends)[b];
      });
      std::vector<std::uint64_t> sorted;
      sorted.reserve(ids.size());
      for (auto const j : order) {
        sorted.push_back(ids[j]);
      }
      _build_side->reorder_snapshot(std::move(sorted));
    }
    if (std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
      std::fprintf(
        stderr,
        "[vecjoin-phase] corpus batches put in label order: %zu batches in %.3f s\n",
        ids.size(),
        std::chrono::duration<double>(std::chrono::steady_clock::now() - ordering).count());
    }
  }
  if (_probe_side) {
    // A self-join's probe is the corpus side's own batches, in the snapshot both read.
    auto* port = get_port(_request.probe_shares_build ? "build" : "default");
    _probe_side->ensure_snapshot(*port->repo);
    // Over a corpus stored in half precision beside its FP32 rows, a self-join probes with those.
    _probe = make_materialized_chunk_source(
      *_probe_side,
      /*column_index=*/_request.probe_shares_build && _half_exact_column ? *_half_exact_column : 0,
      _request.dim,
      batch_telemetry(),
      _sirius_ctx);
    if (_request.probe_shares_build && std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
      std::fprintf(stderr,
                   "[vecjoin-phase] self-join: the probe reads the corpus scan's %zu batches\n",
                   _probe->num_chunks());
    }
    if (_probe_splits != nullptr && !_request.probe_shares_build) {
      auto* scan = _probe_splits->scan();
      if (scan == nullptr) {
        throw std::logic_error(
          "[sirius_physical_vector_join_stream] the probe's deferred splits have no scan");
      }
      auto splits            = _probe_splits->sorted();
      auto const not_one_run = check_deferred_splits(splits, *scan, _probe->num_chunks());
      _probe_read_bytes      = 0;
      for (auto const& split : splits) {
        _probe_read_bytes = std::max(_probe_read_bytes, split_read_bytes(split, _request.dim));
      }
      ::cucascade::shared_data_repository* repo = nullptr;
      if (_sirius_ctx != nullptr && get_pipeline() != nullptr) {
        if (auto manager =
              _sirius_ctx->get_data_repository_manager(get_pipeline()->get_query_id())) {
          auto owned = std::make_unique<cucascade::shared_data_repository>();
          repo       = owned.get();
          manager->add_new_repository(get_operator_id(), "probe_columns", std::move(owned));
        }
      }
      if (repo == nullptr) {
        _probe_columns_repo = std::make_unique<cucascade::shared_data_repository>();
        repo                = _probe_columns_repo.get();
      }
      _probe_columns = repo;
      auto columns   = std::make_shared<vss::probe_source_columns>(*repo, splits.size());
      _probe_side->set_source_columns(columns);
      auto const deferred = splits.size();
      _probe              = std::make_unique<source_chunk_source>(std::move(splits),
                                                     *scan,
                                                     std::move(_probe),
                                                     std::move(columns),
                                                     _request.left.output_columns.size(),
                                                     _request.dim,
                                                     batch_telemetry(),
                                                     _sirius_ctx);
      if (std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
        std::fprintf(stderr,
                     "[vecjoin-phase] probe read from its source: %zu splits deferred, %zu parked; "
                     "a split's read modeled at %.2f GiB; %zu splits not one run of row groups\n",
                     deferred,
                     _probe->num_chunks() - deferred,
                     static_cast<double>(_probe_read_bytes) / 1073741824.0,
                     not_one_run);
      }
    }
  } else if (left_pin->tier == cucascade::memory::Tier::HOST) {
    _probe = make_host_pinned_chunk_source(*left_pin, left.column, batch_telemetry());
  } else {
    _probe =
      make_gpu_pinned_chunk_source(*left_pin, left.column, vss::pinned_entry_gpu_space(*left_pin));
  }

  if (_build_side) {
    // Column 0 of every build batch is the vector column: the plan generator projects the
    // corpus scan that way precisely so the fold needs no name lookup here.
    auto* port = get_port("build");
    _build_side->ensure_snapshot(*port->repo);
    _corpus = make_materialized_chunk_source(
      *_build_side, /*column_index=*/0, _request.dim, batch_telemetry(), _sirius_ctx);
    if (_half_exact_column) {
      _corpus_exact = make_materialized_chunk_source(
        *_build_side, *_half_exact_column, _request.dim, batch_telemetry(), _sirius_ctx);
    }
    if (_half_side) {
      if (_request.probe_shares_build && !_route_column) {
        throw std::logic_error(
          "[sirius_physical_vector_join_stream] a probe that reads the corpus scan's batches "
          "needs their FP32 rows in them");
      }
      // The build pipeline has finished, so every side batch is in.
      auto const ids = _half_side->batch_ids();
      std::vector<std::uint64_t> present;
      _half_side_chunk.assign(ids.size(), -1);
      for (std::size_t number = 0; number < ids.size(); ++number) {
        if (ids[number] == vss::exact_rows_side::kNoBatch) { continue; }
        _half_side_chunk[number] = static_cast<std::int32_t>(present.size());
        present.push_back(ids[number]);
      }
      if (!present.empty()) {
        _exact_side_buffer.adopt(*_half_side->repo(), std::move(present));
        _exact_rows = make_materialized_chunk_source(
          _exact_side_buffer, /*column_index=*/0, _request.dim, batch_telemetry(), _sirius_ctx);
      }
      if (!_corpus_exact) {
        _corpus_exact = std::make_unique<gathered_exact_chunk_source>(
          *_corpus,
          _request.dim,
          [this](std::size_t chunk,
                 float* out,
                 ::cuda::stream_ref stream,
                 rmm::device_async_resource_ref mr) {
            fp32_rows().read_chunk(chunk, _corpus->chunk_rows(chunk), out, stream, mr);
          });
      }
    }
    for (std::size_t i = 0; i < _corpus->num_chunks(); ++i) {
      _max_chunk_bytes = std::max(_max_chunk_bytes, _corpus->chunk_bytes(i));
    }
  } else if (_centroids != nullptr && _request.build_cluster_column.empty()) {
    // Lists mode: the corpus is the cluster-ordered copy, and the pin stays behind only as the
    // row space that copy's neighbour ids are reported in.
    _lists =
      _sirius_ctx != nullptr ? vss::find_cluster_lists(*_sirius_ctx, _request.clustering) : nullptr;
    if (_lists == nullptr || _lists->pin != right_pin.get() ||
        _lists->pin_snapshot.lock() != right_pin->snapshot_identity ||
        _lists->column != right.column ||
        _lists->n_rows != static_cast<std::int64_t>(right_pin->num_rows)) {
      throw std::runtime_error("[sirius_physical_vector_join_stream] clustering '" +
                               _request.clustering + "' has no lists over the current pin of '" +
                               right.table + "." + right.column +
                               "'; run sirius_kmeans_build_lists after pinning");
    }
    _corpus = make_cluster_lists_chunk_source(*_lists, _sirius_ctx);
    for (std::size_t i = 0; i < _corpus->num_chunks(); ++i) {
      _max_chunk_bytes = std::max(_max_chunk_bytes, _corpus->chunk_bytes(i));
    }
    register_host_lists_locked();
  } else if (right_pin->tier == cucascade::memory::Tier::HOST) {
    _corpus = make_host_pinned_chunk_source(*right_pin, right.column, batch_telemetry());
    // Sized from the widest chunk, since any one of them may be the one in flight when
    // the reservation is granted.
    auto const& names = right_pin->cache_info.column_names();
    auto const it     = std::find(names.begin(), names.end(), right.column);
    if (it != names.end()) {
      auto const col = static_cast<std::size_t>(std::distance(names.begin(), it));
      for (auto const& chunk : right_pin->host_chunks) {
        if (chunk) {
          _max_chunk_bytes =
            std::max(_max_chunk_bytes, uncompressed_host_chunk(*chunk).column_size(col));
        }
      }
    }
  } else {
    _corpus = make_gpu_pinned_chunk_source(
      *right_pin, right.column, vss::pinned_entry_gpu_space(*right_pin));
  }
}

void sirius_physical_vector_join_stream::plan_tasks_locked()
{
  // Row counts per chunk are not known until a chunk is staged, so the neighbor-id base is
  // accumulated while streaming rather than pre-summed. The total comes from the pin, or on
  // the build path from the materialized batches, which report rows without being staged.
  if (_build_side) {
    _right_total_rows = 0;
    for (std::size_t i = 0; i < _corpus->num_chunks(); ++i) {
      _right_total_rows += static_cast<std::int64_t>(_corpus->chunk_rows(i));
    }
  } else {
    _right_total_rows = static_cast<std::int64_t>(_right_pin->num_rows);
  }

  _corpus->count_reads();
  if (_corpus_exact) { _corpus_exact->count_reads(); }
  if (_exact_rows) { _exact_rows->count_reads(); }
  for (std::size_t i = 0; i < _corpus->num_chunks(); ++i) {
    _max_corpus_chunk_rows = std::max(_max_corpus_chunk_rows, _corpus->chunk_rows(i));
  }
  _num_left = _probe->num_chunks();
  // A probe that stood in for a scalar subquery keeps the subquery's contract: one row. Counted
  // here, raised in execute(), where an exception becomes the query's error.
  if (_request.probe_scalar) {
    _scalar_probe_rows = 0;
    for (std::size_t i = 0; i < _num_left; ++i) {
      _scalar_probe_rows += _probe->chunk_rows(i);
    }
  }
  if (_probe->is_streaming()) {
    for (std::size_t i = 0; i < _num_left; ++i) {
      _max_probe_chunk_bytes = std::max(_max_probe_chunk_bytes, _probe->chunk_bytes(i));
    }
  }
  plan_probe_blocks_locked();
  if (pair_tasks_wanted() && !_blocks.empty()) {
    _pair_schedule.emplace(_blocks.size(), scanned_block_tasks());
    _pair_states.resize(_blocks.size());
    _corpus_chunk_base.assign(_corpus->num_chunks(), 0);
    std::int64_t base = 0;
    for (std::size_t i = 0; i < _corpus->num_chunks(); ++i) {
      _corpus_chunk_base[i] = base;
      base += static_cast<std::int64_t>(_corpus->chunk_rows(i));
    }
  }
  if (!_blocks.empty() && block_rows_on_host() && _host_rows_repo == nullptr &&
      _sirius_ctx != nullptr && get_pipeline() != nullptr) {
    auto manager = _sirius_ctx->get_data_repository_manager(get_pipeline()->get_query_id());
    if (manager) {
      auto repo       = std::make_unique<cucascade::shared_data_repository>();
      _host_rows_repo = repo.get();
      manager->add_new_repository(get_operator_id(), "host_rows", std::move(repo));
    }
  }
  // Lists on the device leave this join's tasks the rest of it, which the engine cannot enlarge by
  // moving anything. As many tasks may hold memory at once as fit there. The materialize stage runs
  // in the same task after the search has freed its scratch, so a task needs the search's estimate;
  // the quarter on top is for what that stage stages once for all tasks, outside any of them.
  _admission->pipeline = get_pipeline();
  if (_sirius_ctx != nullptr) {
    _admission->on_unbalanced = [ctx = _sirius_ctx] {
      ctx->record_vector_join_block_event(
        duckdb::SiriusContext::vector_join_block_event::admission_unbalanced);
    };
  }
  if (_pair_schedule || (_lists == nullptr && _build_side != nullptr && !_blocks.empty())) {
    _admission->limit = scanned_block_tasks();
  }
  if (_lists != nullptr && _lists->tier == cucascade::memory::Tier::GPU && _sirius_ctx != nullptr &&
      _num_left > 1) {
    auto const spaces =
      _sirius_ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
    if (!spaces.empty()) {
      std::size_t need = 0;
      for (std::size_t i = 0; i < _num_left; ++i) {
        need = std::max(need, per_left_batch_estimate(i));
      }
      // Probe blocks are the tasks when there are any.
      if (!_blocks.empty()) {
        need = 0;
        for (auto const& b : _blocks) {
          need = std::max(need, estimate_for_rows(static_cast<std::size_t>(b.rows)));
        }
      }
      need += need / 4;
      auto const room = 0.9 * static_cast<double>(spaces.front()->get_available_memory());
      _admission->limit =
        std::max<std::size_t>(1, static_cast<std::size_t>(room / static_cast<double>(need)));
      if (std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
        std::fprintf(stderr,
                     "[vecjoin-phase] admission: %zu of %zu tasks at once (%.2f GiB free on the "
                     "device beside the lists, %.2f GiB a task)\n",
                     _admission->limit,
                     num_tasks(),
                     room / 0.9 / 1073741824.0,
                     static_cast<double>(need) / 1073741824.0);
      }
    }
  }
  if (_request.search_mode == vss::vector_join_search_mode::index) { prepare_index_join_locked(); }
}

void sirius_physical_vector_join_stream::register_host_lists_locked()
{
  // Host-tier chunks are engine batches; registering them in the query's repository manager
  // is what makes them visible to the downgrade executor, which only sweeps repositories.
  if (_lists->tier != cucascade::memory::Tier::HOST || _lists_repo != nullptr ||
      _sirius_ctx == nullptr || get_pipeline() == nullptr) {
    return;
  }
  auto manager = _sirius_ctx->get_data_repository_manager(get_pipeline()->get_query_id());
  if (!manager) { return; }
  auto repo = std::make_unique<cucascade::shared_data_repository>();
  for (auto const& batch : _lists->chunk_batches) {
    repo->add_data_batch(batch);
  }
  _lists_repo = repo.get();
  manager->add_new_repository(get_operator_id(), "lists", std::move(repo));
}

/// The longest a statement that asked for clusters, whose lists could not be built, searches
/// without them: SIRIUS_VSS_UNCLUSTERED_SECONDS, default 900, by the planner's brute-force rate
/// for this GPU (access_path_cost::fp32_gemm, scaled by the measured device rates). A quarter of
/// an hour on any card: a self-join of 2.2M rows of 768 dimensions on an RTX A5000.
static double unclustered_seconds_limit()
{
  if (auto const* v = std::getenv("SIRIUS_VSS_UNCLUSTERED_SECONDS"); v != nullptr && *v != '\0') {
    char* end      = nullptr;
    double const x = std::strtod(v, &end);
    if (end != v && *end == '\0' && x >= 0.0) { return x; }
    throw std::invalid_argument(
      "SIRIUS_VSS_UNCLUSTERED_SECONDS must be a number of seconds, got '" + std::string(v) + "'");
  }
  return 900.0;
}

void sirius_physical_vector_join_stream::search_unclustered_or_fail(std::string const& why)
{
  double corpus_rows = 0.0;
  for (std::size_t i = 0; i < _corpus->num_chunks(); ++i) {
    corpus_rows += static_cast<double>(_corpus->chunk_rows(i));
  }
  double probe_rows = 0.0;
  if (_probe) {
    for (std::size_t i = 0; i < _probe->num_chunks(); ++i) {
      probe_rows += static_cast<double>(_probe->chunk_rows(i));
    }
  } else if (_left_pin) {
    probe_rows = static_cast<double>(_left_pin->num_rows);
  } else {
    probe_rows = corpus_rows;
  }
  double const evaluations = probe_rows * corpus_rows;
  double const work        = evaluations * static_cast<double>(_request.dim);
  double const rate        = vss::access_path_cost{vss::current_device_scale()}.fp32_gemm / 2.0;
  double const seconds     = work / rate;
  // A single list is the exact join's codes; without it the join runs its own brute-force plan.
  bool const asked_clusters = _request.statement_clusters > 1;
  char what[640];
  std::snprintf(
    what,
    sizeof(what),
    "building %lld lists over the %.0f scanned corpus rows failed, so the join compares "
    "each of %.0f probe rows with every corpus row: %.3g distance evaluations of %lld "
    "dimensions, about %.0f s on this GPU (%.3g multiply-adds at %.3g a second)",
    static_cast<long long>(_request.statement_clusters),
    corpus_rows,
    probe_rows,
    evaluations,
    static_cast<long long>(_request.dim),
    seconds,
    work,
    rate);
  auto const* forced = std::getenv("SIRIUS_VSS_UNCLUSTERED_FALLBACK");
  double const limit = unclustered_seconds_limit();
  if (asked_clusters && seconds > limit && !(forced != nullptr && *forced == '1')) {
    char limits[160];
    std::snprintf(limits, sizeof(limits), "%.0f s", limit);
    throw std::runtime_error(
      "[sirius_physical_vector_join_stream] " + std::string(what) + ", more than the " + limits +
      " it runs without the clusters the statement asked for (SIRIUS_VSS_UNCLUSTERED_SECONDS). "
      "Either fit centroids first (sirius_kmeans_fit) and pass them as clustering => '<name>', or "
      "give the host pool room for the lists (sirius.memory.host.capacity_bytes); "
      "SIRIUS_VSS_UNCLUSTERED_FALLBACK=1 searches without them anyway. The build failed with: " +
      why);
  }
  if (!asked_clusters) {
    SIRIUS_LOG_INFO(
      "[sirius_physical_vector_join_stream] {}; searching its rows by brute force. The "
      "build failed with: {}",
      what,
      why);
    return;
  }
  SIRIUS_LOG_WARN(
    "[sirius_physical_vector_join_stream] {}; searching its rows as scanned. The "
    "build failed with: {}",
    what,
    why);
  std::fprintf(stderr,
               "[vecjoin-lists] %s; searching its rows as scanned. The build failed with: %s\n",
               what,
               why.c_str());
}

std::unique_ptr<operator_data> sirius_physical_vector_join_stream::lists_task_input_locked()
{
  auto input = std::make_unique<vector_join_stream_input>(0, 0);
  input->set_builds_lists();
  if (auto const gpus =
        _sirius_ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
      !gpus.empty()) {
    input->set_preferred_device_id(gpus.front()->get_device_id());
  }
  // Its release asks the task creator for the join's own tasks.
  _admission->pipeline = get_pipeline();
  {
    std::lock_guard<std::mutex> const admission_lock(_admission->mutex);
    ++_admission->in_flight;
  }
  input->set_ticket(std::make_shared<admission_ticket>(_admission));
  return input;
}

std::unique_ptr<operator_data> sirius_physical_vector_join_stream::run_lists_task(
  vector_join_stream_input const& input)
{
  build_statement_lists();
  std::lock_guard<std::mutex> const lg(_op_mutex);
  _setup = setup_stage::tasks;
  ensure_initialized_locked();
  if (_init_error) { std::rethrow_exception(_init_error); }
  return std::make_unique<vector_join_stream_output>(
    std::vector<std::shared_ptr<cucascade::data_batch>>{}, input.left_idx(), input.ticket());
}

void sirius_physical_vector_join_stream::build_statement_lists()
{
  vector_join_debug_wall_time const wall{"statement lists"};
  vss::statement_lists built;
  try {
    if (auto const* v = std::getenv("SIRIUS_VSS_TEST_LISTS_DECLINE"); v != nullptr && *v == '1') {
      throw std::runtime_error("SIRIUS_VSS_TEST_LISTS_DECLINE=1");
    }
    built = vss::build_statement_lists(
      *_sirius_ctx, *_corpus, _request.dim, _request.metric, _request.statement_clusters, [this] {
        stop_if_query_ended();
      });
  } catch (duckdb::InterruptException const&) {
    throw;
  } catch (std::exception const& e) {
    // A wait for memory ends with an error of its own when the query does.
    stop_if_query_ended();
    search_unclustered_or_fail(e.what());
    return;
  }
  std::lock_guard<std::mutex> const lg(_op_mutex);
  _statement_centroids = std::move(built.centroids);
  _statement_lists     = std::move(built.lists);
  _centroids           = _statement_centroids.get();
  _lists               = _statement_lists.get();
  // The build clamps the cluster count to the rows the scan delivered; the probes follow it.
  _request.search_mode = vss::vector_join_search_mode::approx;
  _request.n_probes    = std::clamp<std::int64_t>(_request.n_probes, 1, _lists->n_clusters);
  _corpus              = make_cluster_lists_chunk_source(*_lists, _sirius_ctx);
  _max_chunk_bytes     = 0;
  for (std::size_t i = 0; i < _corpus->num_chunks(); ++i) {
    _max_chunk_bytes = std::max(_max_chunk_bytes, _corpus->chunk_bytes(i));
  }
  register_host_lists_locked();
  SIRIUS_LOG_INFO(
    "[sirius_physical_vector_join_stream] built {} {} lists over the {} scanned corpus rows "
    "({} on the {}), searching {} of them",
    built.result.n_clusters,
    built.result.encoding,
    built.result.n_rows,
    built.result.exact_rows,
    built.result.tier,
    _request.n_probes);
}

void sirius_physical_vector_join_stream::on_finalize_operator()
{
  std::lock_guard<std::mutex> lg(_op_mutex);
  _index_join.reset();
  _host_pair_blocks.release();
  auto drain = [](cucascade::shared_data_repository* repo) {
    if (repo == nullptr) { return; }
    for (std::size_t p = 0; p < repo->num_partitions(); ++p) {
      for (auto const id : repo->get_batch_ids(p)) {
        std::ignore = repo->pop_data_batch_by_id(id, p);
      }
    }
  };
  // The lists outlive the query in the session's index cache; only this query's references go.
  drain(_lists_repo);
  _lists_repo = nullptr;
  if (_host_rows_repo != nullptr && _sirius_ctx != nullptr) {
    _sirius_ctx->record_vector_join_host_left(_host_rows_repo->total_size());
  }
  drain(_host_rows_repo);
  drain(_probe_columns);
  _probe_columns = nullptr;
  // The FP32 rows kept beside a half-precision corpus are this query's alone.
  _exact_rows.reset();
  if (_half_side) { drain(_half_side->repo()); }
  if (_host_rows_repo != nullptr && _sirius_ctx != nullptr &&
      std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
    auto const stats = _sirius_ctx->get_vector_join_host_rows_stats();
    std::fprintf(stderr,
                 "[vecjoin-phase] block rows this session: %llu batches, %llu restored from disk, "
                 "%llu blocks on the device\n",
                 static_cast<unsigned long long>(stats.batches_made),
                 static_cast<unsigned long long>(stats.batches_restored),
                 static_cast<unsigned long long>(stats.blocks_on_device));
  }
  _host_rows_repo = nullptr;
  _pair_states.clear();
  report_half_host_bytes();
  std::lock_guard<std::mutex> const account_lock(_account.mutex);
  if (_account.any) {
    auto const span =
      std::chrono::duration<double>(_account.last_end - _account.first_start).count();
    if (vector_join_account::enabled()) {
      std::fprintf(stderr,
                   "[vecjoin-account] join: tasks %llu, threw %llu (%.3f s), span %.3f s, between "
                   "tasks %.3f s:%s\n",
                   static_cast<unsigned long long>(_account.tasks),
                   static_cast<unsigned long long>(_account.threw),
                   _account.threw_seconds,
                   span,
                   span - _account.sum.wall,
                   _account.sum.fields().c_str());
    }
    _account.sum           = vector_join_account{};
    _account.tasks         = 0;
    _account.threw         = 0;
    _account.threw_seconds = 0;
    _account.any           = false;
  }
  if (_sirius_ctx != nullptr && std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
    auto const stats = _sirius_ctx->get_vector_join_pair_stats();
    std::fprintf(
      stderr,
      "[vecjoin-phase] corpus reads this session: %llu chunks staged, %llu of them "
      "moved to the device, %.3f GiB, %llu staged ahead (%llu read from disk); pair tasks: %llu "
      "blocks built, %llu attempts, %llu finished, %llu cut short\n",
      static_cast<unsigned long long>(stats.corpus_stages),
      static_cast<unsigned long long>(stats.corpus_moved),
      static_cast<double>(stats.corpus_bytes_moved) / 1073741824.0,
      static_cast<unsigned long long>(stats.corpus_staged_ahead),
      static_cast<unsigned long long>(stats.corpus_read_ahead),
      static_cast<unsigned long long>(stats.blocks_built),
      static_cast<unsigned long long>(stats.pair_attempts),
      static_cast<unsigned long long>(stats.pairs_finished),
      static_cast<unsigned long long>(stats.pairs_cut_short));
  }
  _corpus_key.reset();
  _layout_key.reset();
  vss::free_storage(_layout_key_host);
  vss::free_storage(_probe_row_base);
  _earlier_keys_built = false;
  // The probe and corpus batches were only ever borrowed by id (every probe task reads the same
  // corpus); the materialize stage holds its own references to the probe batches it still needs.
  for (auto const* name : {"default", "build"}) {
    if (auto* port = try_get_port(name); port != nullptr) { drain(port->repo); }
  }
}

std::string_view sirius_physical_vector_join_stream::input_port_for(
  sirius_physical_operator const& producer) const
{
  if (producer.type == SiriusPhysicalOperatorType::CONCAT) {
    // Children follow the probe-then-corpus order, and a side read from its pin has no child.
    bool const probe_is_first = _request.probe_from_scan && !_request.probe_shares_build;
    return probe_is_first && children[0].get() == &producer ? "default" : "build";
  }
  if (producer.type == SiriusPhysicalOperatorType::PASSTHROUGH_SINK) {
    return producer.Cast<sirius_physical_passthrough_sink>().union_port_label();
  }
  // Only the corpus is ever sorted on its way in (by cluster, when it is labelled as scanned).
  if (producer.type == SiriusPhysicalOperatorType::MERGE_SORT) { return "build"; }
  return sirius_physical_operator::input_port_for(producer);
}

std::string sirius_physical_vector_join_stream::params_to_string() const
{
  return _request.left.table + "(" + _request.left.column + ") x " + _request.right.table + "(" +
         _request.right.column + ") metric=" + _request.metric +
         " k=" + std::to_string(_request.k) +
         " mode=" + std::to_string(static_cast<int>(_request.mode)) +
         (_request.best_only ? " keep=best" : "") +
         (_request.earlier_by.empty()
            ? ""
            : (_request.key_differs ? " other_by=" : " earlier_by=") +
                (_request.key_is_rowid ? std::string("rowid") : _request.earlier_by)) +
         " streaming";
}

}  // namespace sirius::op
