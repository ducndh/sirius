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

// Which probe blocks and pair tasks the join runs, how large they are, and when the next one may
// start. It writes the operator's block list, budgets and pair schedule under the operator's
// mutex, and holds the memory estimates, most of which pass to block_planner. The initialization
// plans the blocks here, the task creator asks for hints and inputs, and the block's own steps ask
// for estimates.

#include "cuda/vss/brute_force_search.hpp"
#include "data/data_batch_utils.hpp"
#include "memory/sirius_memory_reservation_manager.hpp"
#include "op/scan/sirius_gpu_scan_operator.hpp"
#include "op/sirius_physical_operator.hpp"
#include "op/vector_join_admission_ticket.hpp"
#include "op/vector_join_block_planner.hpp"
#include "op/vector_join_block_task.hpp"
#include "op/vector_join_chunk_sources.hpp"
#include "op/vector_join_switches.hpp"
#include "pipeline/sirius_meta_pipeline.hpp"
#include "sirius_context.hpp"
#include "vss/bound_gemm.hpp"
#include "vss/cluster_lists.hpp"
#include "vss/pair_schedule.hpp"
#include "vss/sirius_physical_vector_join_stream.hpp"
#include "vss/size_limits.hpp"
#include "vss/vector_join.hpp"
#include "vss/vector_join_materialized_side.hpp"

#include <cudf/column/column.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/traits.hpp>

#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>
#include <cucascade/data/disk_data_representation.hpp>
#include <cucascade/memory/column_metadata.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sirius::op {

namespace {

/// Share of the host pool host lists may fill and still be read from memory: where the host's
/// downgrade monitor stops by default.
constexpr double kListsHostShare = 0.8;

/// Share of the host pool the probe rows of the blocks in flight may plan for. Below the 80 % at
/// which the host's downgrade monitor stops by default, so they do not spill themselves.
constexpr double kBlockRowsHostShare = 0.6;

/// A block of carried routes reads the FP32 rows its settles need from the table and keeps them
/// (settle_row_cache); top-k needs about as many as the block's own rows. So the blocks in flight
/// plan their rows and those caches on equal shares of the host pool, together at the 80 % the
/// downgrade monitor stops at.
constexpr double kCarriedBlockRowsHostShare = 0.4;
constexpr double kSettleCacheHostShare      = 0.4;

/// A column's bytes as a host or disk batch records them.
std::size_t column_metadata_bytes(cucascade::memory::column_metadata const& m)
{
  auto bytes = (m.has_null_mask ? m.null_mask_size : 0) + (m.has_data ? m.data_size : 0);
  for (auto const& child : m.children) {
    bytes += column_metadata_bytes(child);
  }
  return bytes;
}

/// A device column's bytes; a string column's characters are taken as 16 a row.
std::size_t column_view_bytes(cudf::column_view const& v)
{
  auto const rows = static_cast<std::size_t>(v.size());
  auto bytes      = v.nullable() ? cudf::bitmask_allocation_size_bytes(v.size()) : 0;
  if (cudf::is_fixed_width(v.type())) { return bytes + rows * cudf::size_of(v.type()); }
  if (v.type().id() == cudf::type_id::STRING) { bytes += rows * 16; }
  for (auto c = v.child_begin(); c != v.child_end(); ++c) {
    bytes += column_view_bytes(*c);
  }
  return bytes;
}

/// What the materialize stage keeps on the device for the rest of the query over a scanned corpus:
/// the corpus's @p n_out output columns concatenated (columns 1.. of its batches, see
/// sirius_physical_vector_join_materialize::build_side_output_columns()). Read from the first
/// batch and scaled to @p total_rows.
std::size_t answer_columns_bytes(vss::materialized_side_buffer const& side,
                                 std::size_t n_out,
                                 std::int64_t total_rows)
{
  auto* repo     = side.repo();
  auto const ids = side.batch_ids();
  if (n_out == 0 || repo == nullptr || ids.empty() || total_rows <= 0) { return 0; }
  auto batch = repo->get_data_batch_by_id(ids.front(), /*partition_idx=*/0);
  if (!batch) { return 0; }
  auto ro              = batch->to_read_only();
  std::size_t bytes    = 0;
  std::int64_t rows    = 0;
  auto const* data     = ro.get_data();
  auto const from_meta = [&](std::vector<cucascade::memory::column_metadata> const& columns) {
    if (columns.size() <= n_out) { return; }
    rows = columns.front().num_rows;
    for (std::size_t c = 1; c <= n_out; ++c) {
      bytes += column_metadata_bytes(columns[c]);
    }
  };
  if (ro.get_current_tier() == cucascade::memory::Tier::GPU) {
    auto const table = sirius::get_cudf_table_view(ro);
    if (static_cast<std::size_t>(table.num_columns()) <= n_out) { return 0; }
    rows = table.num_rows();
    for (std::size_t c = 1; c <= n_out; ++c) {
      bytes += column_view_bytes(table.column(static_cast<cudf::size_type>(c)));
    }
  } else if (auto const* host = dynamic_cast<cucascade::host_data_representation const*>(data);
             host != nullptr && host->get_host_table()) {
    from_meta(host->get_host_table()->columns);
  } else if (auto const* disk = dynamic_cast<cucascade::disk_data_representation const*>(data);
             disk != nullptr) {
    from_meta(disk->get_disk_table().columns);
  }
  if (rows <= 0) { return 0; }
  return static_cast<std::size_t>(static_cast<double>(bytes) / static_cast<double>(rows) *
                                  static_cast<double>(total_rows)) +
         n_out * 256;
}

/// Host memory the page cache could hold now: /proc/meminfo's MemAvailable, which counts
/// reclaimable cache as free, and within a cgroup v2 limit, the limit less what the cgroup holds
/// other than its file cache (memory.current counts the cache, memory.stat's active_file and
/// inactive_file are it; tmpfs pages are not among them). The largest value when neither can be
/// read; SIRIUS_VSS_TEST_HOST_FREE_BYTES in its place for tests.
std::size_t host_memory_available()
{
  if (auto const* v = std::getenv("SIRIUS_VSS_TEST_HOST_FREE_BYTES"); v != nullptr) {
    // A count of bytes, in any form strtod takes (1e9 as well as 1000000000).
    char* end      = nullptr;
    double const b = std::strtod(v, &end);
    if (end == v || *end != '\0' || !(b >= 0.0) || !(b < 1.8e19)) {
      throw std::invalid_argument(std::string("SIRIUS_VSS_TEST_HOST_FREE_BYTES='") + v +
                                  "' is not a count of bytes");
    }
    return static_cast<std::size_t>(b);
  }
  std::size_t avail = std::numeric_limits<std::size_t>::max();
  auto const field  = [](char const* path, char const* format) -> std::optional<std::size_t> {
    std::FILE* f = std::fopen(path, "r");
    if (f == nullptr) { return std::nullopt; }
    std::optional<std::size_t> value;
    char line[256];
    while (std::fgets(line, sizeof(line), f) != nullptr) {
      unsigned long long v = 0;
      if (std::sscanf(line, format, &v) == 1) {
        value = static_cast<std::size_t>(v);
        break;
      }
    }
    std::fclose(f);
    return value;
  };
  if (auto const kb = field("/proc/meminfo", "MemAvailable: %llu kB")) { avail = *kb * 1024; }
  // memory.max reads "max" where there is no limit, which the format does not take.
  auto const limit   = field("/sys/fs/cgroup/memory.max", "%llu");
  auto const current = field("/sys/fs/cgroup/memory.current", "%llu");
  if (limit && current) {
    auto const cache = field("/sys/fs/cgroup/memory.stat", "active_file %llu").value_or(0) +
                       field("/sys/fs/cgroup/memory.stat", "inactive_file %llu").value_or(0);
    auto const held = *current > cache ? *current - cache : 0;
    avail           = std::min(avail, *limit > held ? *limit - held : 0);
  }
  return avail;
}

bool topk_settle_overlap_enabled()
{
  auto const* v = std::getenv("SIRIUS_VSS_TOPK_SETTLE_OVERLAP");
  return v == nullptr || std::string_view{v} != "0";
}

}  // namespace

void sirius_physical_vector_join_stream::plan_probe_blocks_locked()
{
  _blocks.clear();
  _planned_blocks    = 0;
  _widest_block_rows = 0;
  // Lists in host memory cross PCIe in every task, once per sweep, so the probe rows one task
  // searches set how often they are read. Deep100M, 9.6 GB of INT8 lists, 10M probes at 64 probes
  // each on a 24 GB device: one task per ~245k-row probe chunk 86.2 s, ~0.9M-row blocks (a quarter
  // of the device) 62.7 s, 1.25M-row blocks (a third) 59.6 s; lists on the device 53.6 s. Blocks
  // cut and join probe chunks to that size; only top-k answers are split back. A corpus the join
  // scans itself is read by every task too, from wherever the engine left it, the disk tier for
  // one larger than the host pool: SIFT100M from disk, 1M probes, ~5 passes as probe chunks.
  bool const reread = corpus_reread();
  // Clustered lists on the device are read in place, so a task's size costs no re-read there; it
  // sets how many probe rows each (task, cluster) slice carries. Both sweeps pay a fixed cost per
  // slice (a GEMM and a selection, or a seed and its stretches), so pin-chunk tasks spread a large
  // probe side thin, and fewer, larger tasks run faster. A probe side of more than one chunk is
  // cut into blocks there too, sized to the room beside the lists (below).
  // SIRIUS_VSS_DEVICE_BLOCKS=0 keeps one task per probe chunk.
  bool const device_lists = _lists != nullptr && _lists->tier == cucascade::memory::Tier::GPU &&
                            _lists->offsets.size() > 2 && _num_left > 1 && [] {
                              auto const* v = std::getenv("SIRIUS_VSS_DEVICE_BLOCKS");
                              return v == nullptr || std::string_view{v} != "0";
                            }();
  // A threshold join holds no [n x k] answer per block, so blocks go where pair tasks do: its pairs
  // then leave as each pair task ends, split by probe chunk, instead of being kept to the block's
  // end.
  bool const pair_tasks = pair_tasks_wanted();
  bool const wanted     = (reread || device_lists) &&
                      (_request.mode != vss::vector_join_mode::threshold || pair_tasks) &&
                      _request.earlier_by.empty() && !_request.probe_scalar && _num_left > 0;
  if (!wanted) { return; }
  auto const k_join = std::max<std::int64_t>(
    1, _right_total_rows > 0 ? std::min<std::int64_t>(_request.k, _right_total_rows) : _request.k);
  // Rows a block takes, and (overlap_rows) those it takes when it also holds its settle's part
  // beside the next block's walk.
  std::int64_t block_rows   = 0;
  std::int64_t overlap_rows = 0;
  bool const overlap        = topk_settle_overlap_possible();
  _topk_overlap_in_plan     = false;
  if (auto const* env = std::getenv("SIRIUS_VSS_PROBE_BLOCK_ROWS")) {
    block_rows = std::max<std::int64_t>(0, std::atoll(env));
  } else if (pair_tasks) {
    block_rows = pair_block_rows();
  } else if (_sirius_ctx != nullptr) {
    auto const spaces =
      _sirius_ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
    if (spaces.empty()) { return; }
    // The estimate is affine in the row count past a million rows; the joined probe matrix is on
    // top of it.
    constexpr std::size_t kA = std::size_t{1} << 20, kB = std::size_t{1} << 21;
    auto const estimate_a = estimate_for_rows(kA, true, true);
    auto const slope = static_cast<double>(estimate_for_rows(kB, true, true) - estimate_a) / kA;
    auto const per_row =
      slope + (block_rows_on_host() ? 0.0 : static_cast<double>(_request.dim) * sizeof(float));
    auto const fixed = static_cast<double>(estimate_a) - static_cast<double>(kA) * slope;
    // A third of the device, so a few tasks run at once; never less than a whole probe chunk,
    // unless one does not fit in most of the device, which is what makes a small device work.
    // The materialize stage keeps a scanned corpus's output columns on the device from the first
    // block's answer on, outside any task's reservation.
    if (_lists == nullptr && _build_side != nullptr) {
      _answer_columns_bytes =
        answer_columns_bytes(*_build_side, _request.right.output_columns.size(), _right_total_rows);
    }
    auto const device        = std::max(0.0,
                                 static_cast<double>(spaces.front()->get_max_memory()) -
                                   static_cast<double>(_answer_columns_bytes));
    std::size_t widest_chunk = 0;
    for (std::size_t i = 0; i < _num_left; ++i) {
      widest_chunk = std::max(widest_chunk, _probe->chunk_rows(i));
    }
    auto const chunk_need = fixed + per_row * static_cast<double>(widest_chunk);
    // Lists in host memory are read whole by each block, and blocks in flight each read them, so
    // more blocks add PCIe traffic without sharing any: beside host lists a block takes most of
    // what is free on the device (the engine may still run two at once, as its memory history
    // allows). MS MARCO 10M x 1,024-d, 10.2 GB of INT8 lists, 1M probes at 288 probes each, k 10,
    // under a 4 GB pool: one probe chunk a block (25 blocks) 29.7 s, 10 blocks 23.4 s. Only up to
    // k = 100, as measured: past it the candidate buffer outgrows its estimate (k 1,000 ran out
    // of memory in blocks of 100k rows), so those blocks keep the third. The same for the exact
    // join's single list, whose sweep is not what the estimate models (out of memory under 8 GB).
    bool const host_lists = _lists != nullptr && _lists->tier == cucascade::memory::Tier::HOST &&
                            _lists->offsets.size() > 2 && k_join <= 100;
    auto const share =
      host_lists
        ? std::max(device / 3, 0.8 * static_cast<double>(spaces.front()->get_available_memory()))
        : device / 3;
    auto budget = chunk_need <= 0.8 * device ? std::max(share, chunk_need) : 0.8 * device;
    if (_lists == nullptr && _build_side != nullptr) {
      // A scanned corpus is read whole for every block, from disk once it outgrows host memory, and
      // blocks in flight each read it themselves. The rows one read serves set the cost, so one
      // block takes most of the device (113.5M x 1024-d on one NVMe: GPU busy 13 % with ~3 blocks).
      budget = std::max(
        budget,
        std::max(kScannedBlockDeviceShare * device / static_cast<double>(scanned_block_tasks()),
                 chunk_need));
    }
    if (device_lists && !reread) {
      // Beside device lists the room is what is free now (the lists, the pins and the other
      // operators already hold the rest), shared by SIRIUS_VSS_DEVICE_BLOCK_TASKS tasks at once.
      // Default 2 when the FP32 re-score reads device rows: one task's host-side steps (routing
      // edges, slice setup, read-backs) overlap the other's kernels. Default 1 when it reads host
      // memory (a host pin, or FP32 rows kept in host blocks): each row it fetches over PCIe then
      // serves the most probe rows, as host lists' blocks do. Only blocks larger than a chunk are
      // worth cutting.
      bool const exact_on_host =
        _lists->exact_vectors || (_lists->exact_pin && _lists->pin != nullptr &&
                                  _lists->pin->tier == cucascade::memory::Tier::HOST);
      auto const* v    = std::getenv("SIRIUS_VSS_DEVICE_BLOCK_TASKS");
      auto const tasks = v != nullptr ? std::max(1.0, std::atof(v)) : (exact_on_host ? 1.0 : 2.0);
      // As the admission cap below counts it: 90 % of the free room, a quarter on top of each
      // task's estimate for the materialize stage, so that `tasks` blocks are admitted together.
      auto const room = 0.9 * static_cast<double>(spaces.front()->get_available_memory());
      budget          = room / (1.25 * tasks);
      if (budget <= chunk_need) { return; }
    }
    auto const rows_within = [&](double extra_fixed, double extra_by_row) {
      auto const rows =
        budget > fixed + extra_fixed
          ? static_cast<std::int64_t>((budget - fixed - extra_fixed) / (per_row + extra_by_row))
          : std::int64_t{0};
      return std::max<std::int64_t>(rows, std::int64_t{1} << 14);
    };
    block_rows = rows_within(0.0, 0.0);
    // A k-NN block that settles beside the next block's walk holds its settle's part while the
    // next block walks: the share then takes one walk and one settle.
    if (overlap) {
      auto const settle_fixed = static_cast<double>(topk_settle_bytes(0, false));
      overlap_rows            = rows_within(
        settle_fixed,
        static_cast<double>(topk_settle_bytes(1, !block_rows_on_host())) - settle_fixed);
    }
    if (device_lists && !reread && block_rows <= static_cast<std::int64_t>(widest_chunk)) {
      return;
    }
  }
  // A threshold block's limit is its routing edges, one column; a top-k block's its answer as
  // well.
  if (overlap_rows == 0) { overlap_rows = block_rows; }
  auto const column_rows = static_cast<std::int64_t>(std::numeric_limits<cudf::size_type>::max());
  for (auto* rows : {&block_rows, &overlap_rows}) {
    if (!pair_tasks) { *rows = std::min<std::int64_t>(*rows, column_rows / k_join); }
    *rows =
      std::min<std::int64_t>(*rows, column_rows / std::max<std::int64_t>(_request.n_probes, 1));
  }
  // A block's rows on the host, and a carried-routes block's settle row cache, live in the host
  // pool. With a disk tier all else there can move out of their way, so they plan on shares of its
  // size; without one nothing there can leave, so on shares of what is free now, the rest of which
  // still has to take what the device spills.
  _settle_cache_bytes = 0;
  if (_sirius_ctx != nullptr && (block_rows_on_host() || _route_column)) {
    auto& memory      = _sirius_ctx->get_memory_manager();
    auto const hosts  = memory.get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
    bool const spills = !memory.get_memory_spaces_for_tier(cucascade::memory::Tier::DISK).empty();
    if (!hosts.empty()) {
      auto const room = static_cast<double>(
        spills ? hosts.front()->get_max_memory()
               : std::min(hosts.front()->get_max_memory(), hosts.front()->get_available_memory()));
      auto const share_from_env = [](char const* name, double fallback) {
        auto const* v = std::getenv(name);
        return v != nullptr ? std::clamp(std::atof(v), 0.0, 0.85) : fallback;
      };
      auto const rows_share =
        share_from_env("SIRIUS_VSS_BLOCK_ROWS_HOST_SHARE",
                       _route_column ? kCarriedBlockRowsHostShare : kBlockRowsHostShare);
      auto const cache_share =
        _route_column ? share_from_env("SIRIUS_VSS_SETTLE_CACHE_HOST_SHARE", kSettleCacheHostShare)
                      : 0.0;
      // As many blocks hold their parts at once as walk, and one more that settles beside the next
      // walk.
      auto const live     = static_cast<double>(scanned_block_tasks() + 1);
      _settle_cache_bytes = static_cast<std::size_t>(cache_share * room / live);
      // Never less than the floor of the budget above: a block that then finds no room keeps its
      // rows on the device.
      if (block_rows_on_host()) {
        auto const rows_in_share = [&](std::size_t blocks) {
          auto const per_task = rows_share * room / static_cast<double>(blocks);
          return std::max(static_cast<std::int64_t>(
                            per_task / (static_cast<double>(_request.dim) * sizeof(float))),
                          std::int64_t{1} << 14);
        };
        block_rows = std::min(block_rows, rows_in_share(scanned_block_tasks()));
        // A block settling beside the next block's walk keeps its rows: one more block's at once.
        overlap_rows = std::min(overlap_rows, rows_in_share(scanned_block_tasks() + 1));
      }
    }
  }
  if (block_rows <= 0) { return; }
  // Blocks of even size, so the last is not a sliver that pays for a whole read of the lists alone.
  std::int64_t total = 0;
  for (std::size_t i = 0; i < _num_left; ++i) {
    total += static_cast<std::int64_t>(_probe->chunk_rows(i));
  }
  if (total == 0) { return; }
  // Settling beside the next walk hides a block's settle behind that walk, and its smaller blocks
  // cost a walk over the corpus each. It is planned where it takes no more blocks, and where the
  // settle reads its FP32 rows from the drive (the table does not fit in the memory left for the
  // page cache) with at most twice the blocks: a settle in memory is short against a walk, so more
  // walks lose, and one that reads the drive is long. Never for one block, which has no next walk.
  auto const blocks_of     = [&](std::int64_t rows) { return (total + rows - 1) / rows; };
  auto const blocks_alone  = blocks_of(block_rows);
  auto const blocks_beside = overlap && overlap_rows > 0 ? blocks_of(overlap_rows) : blocks_alone;
  auto const table_bytes =
    static_cast<double>(_right_total_rows) * static_cast<double>(_request.dim) * sizeof(float);
  auto const host_free = overlap ? static_cast<double>(host_memory_available()) : 0.0;
  if (overlap && overlap_rows > 0 &&
      topk_settle_beside_planned(blocks_beside, blocks_alone, table_bytes, host_free)) {
    block_rows            = std::min(block_rows, overlap_rows);
    _topk_overlap_in_plan = true;
  }
  _blocks =
    planner().cut_probe(block_rows, _probe_splits != nullptr && !_request.probe_shares_build);
  std::int64_t widest = 0;
  for (auto const& block : _blocks) {
    widest = std::max(widest, block.rows);
  }
  block_rows = widest;
  // Room for the blocks note_block_out_of_memory() cuts off, so no block moves.
  _blocks.reserve(2 * _blocks.size() + 64);
  _planned_blocks    = _blocks.size();
  _widest_block_rows = block_rows;
  if (std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
    std::fprintf(
      stderr,
      "[vecjoin-phase] probe blocks: %zu of up to %lld rows over %zu probe chunks%s%s (%lld "
      "blocks settling beside the next walk, %lld in place; FP32 rows %.1f GiB, %.1f GiB of host "
      "memory free); modeled peak %.2f GiB a block, %.2f GiB kept for the answer's columns\n",
      _blocks.size(),
      static_cast<long long>(block_rows),
      _num_left,
      pair_tasks ? ", in pair tasks" : "",
      !overlap                ? ""
      : _topk_overlap_in_plan ? ", each settling beside the next walk"
      : blocks_beside < 2     ? ", settling in place (one block, no next walk)"
                              : ", settling in place (beside the next walk would take more)",
      static_cast<long long>(blocks_beside),
      static_cast<long long>(blocks_alone),
      table_bytes / 1073741824.0,
      host_free / 1073741824.0,
      static_cast<double>(estimate_for_rows(static_cast<std::size_t>(block_rows))) / 1073741824.0,
      static_cast<double>(_answer_columns_bytes) / 1073741824.0);
    if (block_rows_on_host() && _lists == nullptr && _centroids != nullptr) {
      auto const k_est = static_cast<std::size_t>(std::max<std::int64_t>(
        1,
        _right_total_rows > 0 ? std::min<std::int64_t>(_request.k, _right_total_rows)
                              : _request.k));
      auto const b     = scanned_block_estimate(static_cast<std::size_t>(block_rows), k_est);
      auto const gib   = [](std::size_t v) { return static_cast<double>(v) / 1073741824.0; };
      std::fprintf(stderr,
                   "[vecjoin-phase] block model, GiB: routing %.2f; search %.2f = rows %.2f + "
                   "candidates %.2f + staged chunks %.2f + gathered rows %.2f + "
                   "largest step %.2f; shaping %.2f\n",
                   gib(b.routing),
                   gib(b.search()),
                   gib(b.rows),
                   gib(b.candidates),
                   gib(b.staged),
                   gib(b.gather),
                   gib(b.transient),
                   gib(b.shaping));
    }
  }
}

bool sirius_physical_vector_join_stream::pair_tasks_wanted() const
{
  if (!(_request.pair_tasks && _request.mode == vss::vector_join_mode::threshold &&
        _request.earlier_by.empty() && !_request.best_only && !_request.probe_scalar &&
        _right_total_rows > 0 && corpus_reread())) {
    return false;
  }
  if (_lists == nullptr) { return true; }
  // Host lists that stay in host memory are cheap to read again, and a pair task per list chunk
  // then costs more than the reads it saves: Deep10M over host lists with 1M probes took 0.67 s in
  // one task per probe chunk, 0.90 s in pair tasks. Lists the host cannot keep come back from disk,
  // which is what pair tasks are for. SIRIUS_VSS_LIST_PAIR_TASKS=1 or 0 decides either way.
  if (auto const* v = std::getenv("SIRIUS_VSS_LIST_PAIR_TASKS")) {
    return std::string_view{v} != "0";
  }
  if (_sirius_ctx == nullptr) { return true; }
  auto const hosts =
    _sirius_ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
  if (hosts.empty()) { return true; }
  auto const bytes = static_cast<double>(_lists->n_rows) * static_cast<double>(_lists->row_bytes());
  return bytes > kListsHostShare * static_cast<double>(hosts.front()->get_max_memory());
}

double sirius_physical_vector_join_stream::pair_block_row_bytes(bool building) const
{
  return planner().pair_block_row_bytes(building);
}

std::size_t sirius_physical_vector_join_stream::pair_task_bytes(std::int64_t gathered_rows) const
{
  return planner().pair_task_bytes(gathered_rows);
}

std::int64_t sirius_physical_vector_join_stream::pair_block_rows()
{
  if (_sirius_ctx == nullptr) { return 0; }
  auto const spaces =
    _sirius_ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
  if (spaces.empty()) { return 0; }
  return planner().pair_block_rows(static_cast<double>(spaces.front()->get_max_memory()));
}

//===----------------------------------------------------------------------===//
// Source / scheduling interface
//===----------------------------------------------------------------------===//
std::optional<task_creation_hint> sirius_physical_vector_join_stream::get_next_task_hint()
{
  std::lock_guard<std::mutex> lg(_op_mutex);
  // Before the corpus is complete the base rule names the build pipeline as the producer to
  // wait on; the per-probe-chunk schedule below only starts once it says READY.
  if (!build_side_ready_locked()) { return sirius_physical_operator::get_next_task_hint(); }
  ensure_initialized_locked();
  if (_init_error) {
    if (_init_error_task_issued) { return std::nullopt; }
    return task_creation_hint{TaskCreationHint::READY, this};
  }
  if (_setup == setup_stage::lists) { return task_creation_hint{TaskCreationHint::READY, this}; }
  // The release of the task that builds the lists re-arms this operator.
  if (_setup == setup_stage::building_lists) { return std::nullopt; }
  if (_pair_schedule) {
    // A task's release re-arms this operator, so nothing waits here that a running task will not
    // wake: a build about to publish, a block's last pair, or a free place under the cap.
    std::lock_guard<std::mutex> admission_lock(_admission->mutex);
    if (_admission->in_flight >= _admission->limit || !_pair_schedule->peek()) {
      return std::nullopt;
    }
    return task_creation_hint{TaskCreationHint::READY, this};
  }
  if (num_tasks() == 0 || _next_left >= num_tasks()) { return std::nullopt; }
  if (_admission->capped()) {
    // At the cap, a task's release re-arms this operator.
    std::lock_guard<std::mutex> admission_lock(_admission->mutex);
    if (_admission->in_flight >= _admission->limit) { return std::nullopt; }
    return task_creation_hint{TaskCreationHint::READY, this};
  }
  if (_hint_returned) { return std::nullopt; }
  _hint_returned = true;
  return task_creation_hint{TaskCreationHint::READY, this};
}

bool sirius_physical_vector_join_stream::all_ports_empty()
{
  std::lock_guard<std::mutex> lg(_op_mutex);
  // Work is still to come, it just cannot be scheduled yet.
  if (!build_side_ready_locked()) { return false; }
  ensure_initialized_locked();
  // Not empty until the task carrying the error has failed the query.
  if (_init_error) { return false; }
  // Nor until the task that builds the lists has planned the join's own.
  if (_setup != setup_stage::done) { return false; }
  if (_pair_schedule) { return _pair_schedule->exhausted(); }
  return _next_left >= num_tasks();
}

std::unique_ptr<operator_data> sirius_physical_vector_join_stream::get_next_task_input_data()
{
  std::lock_guard<std::mutex> lg(_op_mutex);
  if (!build_side_ready_locked()) { return nullptr; }
  ensure_initialized_locked();
  if (_init_error) {
    if (_init_error_task_issued) { return nullptr; }
    _init_error_task_issued = true;
    return std::make_unique<vector_join_stream_input>(0, 0);
  }
  if (_setup == setup_stage::lists) {
    _setup = setup_stage::building_lists;
    return lists_task_input_locked();
  }
  if (_setup == setup_stage::building_lists) { return nullptr; }
  if (_pair_schedule) { return next_pair_step_locked(); }
  if (_next_left >= num_tasks()) { return nullptr; }

  // The probe batch is deliberately NOT carried in the task input as a pipelineable batch: a
  // queued task subscribes to its batches, which removes them from the repository spill tier, and
  // under device pressure (10M self-join through every list) every task then waits for memory
  // that only those batches could free. Left idle in the port, the engine evicts them and the
  // chunk source stages each one back when its task runs.
  std::shared_ptr<void> ticket;
  if (_admission->capped()) {
    {
      std::lock_guard<std::mutex> admission_lock(_admission->mutex);
      if (_admission->in_flight >= _admission->limit) { return nullptr; }
      ++_admission->in_flight;
    }
    ticket = std::make_shared<admission_ticket>(_admission);
  }
  auto const task = _next_left++;
  std::unique_ptr<vector_join_stream_input> input;
  if (_blocks.empty()) {
    input = std::make_unique<vector_join_stream_input>(task, per_left_batch_estimate(task));
  } else {
    auto const& block = _blocks[task];
    input             = std::make_unique<vector_join_stream_input>(
      block.pieces.front().chunk, estimate_for_rows(static_cast<std::size_t>(block.rows)), task);
  }
  input->set_ticket(std::move(ticket));
  return input;
}

std::unique_ptr<operator_data> sirius_physical_vector_join_stream::next_pair_step_locked()
{
  if (!_pair_schedule->peek()) { return nullptr; }
  {
    std::lock_guard<std::mutex> admission_lock(_admission->mutex);
    if (_admission->in_flight >= _admission->limit) { return nullptr; }
    ++_admission->in_flight;
  }
  auto ticket       = std::make_shared<admission_ticket>(_admission);
  auto const step   = _pair_schedule->take();
  auto const& block = _blocks[step.block];
  std::size_t bytes = 0;
  if (step.kind == vss::pair_schedule::step_kind::build) {
    bytes = static_cast<std::size_t>(static_cast<double>(block.rows) * pair_block_row_bytes(true)) +
            _max_probe_chunk_bytes + vss::gemm_search_tile_bytes();
  } else {
    auto const& state = *_pair_states[step.block];
    bytes             = pair_task_bytes(
      std::min(state.search ? state.search->max_routed : block.rows, pair_call_rows(_request.dim)));
  }
  auto input =
    std::make_unique<vector_join_stream_input>(block.pieces.front().chunk, bytes, step.block);
  input->set_pair_step(step);
  input->set_ticket(std::move(ticket));
  if (_pair_device) { input->set_preferred_device_id(*_pair_device); }
  return input;
}

bool sirius_physical_vector_join_stream::topk_settle_overlap_planned() const
{
  return _topk_overlap_in_plan && topk_settle_overlap_possible();
}

bool sirius_physical_vector_join_stream::topk_settle_overlap_possible() const
{
  return topk_settle_overlap_enabled() && _request.mode != vss::vector_join_mode::threshold &&
         _lists == nullptr && _centroids != nullptr && _build_side != nullptr &&
         _half_error_column.has_value() && _half_position_column.has_value() &&
         _request.earlier_by.empty() && !_request.probe_scalar;
}

std::size_t sirius_physical_vector_join_stream::topk_settle_bytes(std::size_t rows,
                                                                  bool rows_on_device) const
{
  return planner().topk_settle_bytes(rows, rows_on_device);
}

std::size_t sirius_physical_vector_join_stream::topk_settle_held(std::size_t rows,
                                                                 bool rows_on_device) const
{
  return planner().topk_settle_held(rows, rows_on_device);
}

//===----------------------------------------------------------------------===//
// Memory estimation
//===----------------------------------------------------------------------===//
std::size_t sirius_physical_vector_join_stream::per_left_batch_estimate(std::size_t left_idx,
                                                                        bool with_routing) const
{
  auto const n_left = _probe->chunk_rows(left_idx);
  // No reservation holds an output past a column's row limit: refuse here, once, instead of
  // through every out-of-memory retry of the task.
  auto const k_join =
    _right_total_rows > 0 ? std::min<std::int64_t>(_request.k, _right_total_rows) : _request.k;
  vss::column_size(static_cast<std::int64_t>(n_left) * k_join, "vector join output");
  return estimate_for_rows(n_left, with_routing);
}

std::size_t sirius_physical_vector_join_stream::host_pair_budget() const
{
  if (auto const* v = std::getenv("SIRIUS_VSS_PAIRS_TO_HOST_BUDGET"); v != nullptr) {
    return static_cast<std::size_t>(std::strtoull(v, nullptr, 10));
  }
  if (_sirius_ctx == nullptr) { return 0; }
  auto const hosts =
    _sirius_ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
  if (hosts.empty()) { return 0; }
  // Half the pool's size is all this join may hold beside the pool, so a block's rows there, as
  // many as may be in flight, come out of it first.
  std::size_t rows_held = 0;
  if (block_rows_on_host()) {
    rows_held = static_cast<std::size_t>(_widest_block_rows) *
                static_cast<std::size_t>(_request.dim) * sizeof(float) * scanned_block_tasks();
  }
  auto const half = hosts.front()->get_max_memory() / 2;
  return half > rows_held ? half - rows_held : 0;
}

bool sirius_physical_vector_join_stream::scanned_search_reads_half(
  const vss::vector_join_request& request, std::int64_t n_clusters)
{
  auto const* bounded = std::getenv("SIRIUS_VSS_BOUND_GEMM");
  return (std::min<std::int64_t>(request.n_probes, n_clusters) > 1 ||
          request.mode == vss::vector_join_mode::threshold) &&
         request.earlier_by.empty() && gemm_search_enabled() && scan_bounded_enabled() &&
         (bounded == nullptr || std::strcmp(bounded, "0") != 0) &&
         vss::bound_filter_f16_supports(request.dim);
}

block_planner sirius_physical_vector_join_stream::planner() const
{
  block_shape shape;
  shape.corpus                = _corpus.get();
  shape.probe                 = _probe.get();
  shape.num_left              = _num_left;
  shape.right_total_rows      = _right_total_rows;
  shape.max_chunk_bytes       = _max_chunk_bytes;
  shape.max_probe_chunk_bytes = _max_probe_chunk_bytes;
  shape.max_corpus_chunk_rows = _max_corpus_chunk_rows;
  shape.clustered             = _centroids != nullptr;
  shape.n_clusters       = _centroids != nullptr ? static_cast<std::size_t>(_centroids->size()) : 0;
  shape.lists            = _lists != nullptr;
  shape.lists_exact_pin  = _lists != nullptr && _lists->exact_pin;
  shape.half_intervals   = _half_error_column.has_value();
  shape.carried_routes   = _route_column.has_value();
  shape.probe_splits     = _probe_splits != nullptr;
  shape.probe_read_bytes = _probe_read_bytes;
  shape.planned_blocks   = _planned_blocks;
  shape.widest_block_rows = _widest_block_rows;
  shape.gemm_search       = gemm_search_enabled();
  shape.scan_bounded      = scan_bounded_enabled();
  shape.settle_off_walk   = settle_off_walk_enabled();
  shape.read_ahead_depth  = chunk_read_ahead_on() ? chunk_read_ahead_depth() : 0;
  shape.block_tasks       = scanned_block_tasks();
  shape.pair_call_rows    = pair_call_rows(_request.dim);
  return block_planner{_request, shape};
}

bool sirius_physical_vector_join_stream::probe_direct_enabled()
{
  auto const* v = std::getenv("SIRIUS_VSS_PROBE_DIRECT");
  return v == nullptr || std::string_view{v} != "0";
}

bool sirius_physical_vector_join_stream::block_rows_on_host() const
{
  return planner().block_rows_on_host();
}

std::size_t sirius_physical_vector_join_stream::estimate_for_rows(std::size_t n_left,
                                                                  bool with_routing,
                                                                  bool planning_a_block) const
{
  if (_request.search_mode == vss::vector_join_search_mode::index) {
    return index_join_estimate(n_left);
  }
  return planner().estimate_for_rows(n_left, with_routing, planning_a_block);
}

bool sirius_physical_vector_join_stream::scanned_model_applies() const
{
  return planner().scanned_model_applies();
}

std::size_t sirius_physical_vector_join_stream::probe_load_bytes(std::int64_t rows,
                                                                 bool on_device) const
{
  return planner().probe_load_bytes(rows, on_device);
}

sirius_physical_vector_join_stream::block_bytes
sirius_physical_vector_join_stream::scanned_block_estimate(std::size_t n_left, std::size_t k) const
{
  return planner().scanned_block_estimate(n_left, k);
}

std::size_t sirius_physical_vector_join_stream::no_history_peak_memory_estimate(
  const input_stats& stats) const
{
  // cuVS's on-demand search scratch is not modelled here.
  return std::max<std::size_t>(stats.bytes, std::size_t{1} << 20);
}

}  // namespace sirius::op
