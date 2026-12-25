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

// The vector join's statistics and debug output: the stage names and sums of vector_join_account,
// the host memory report, and the phase, settle and cache lines of a clustered search. They read
// the operator's counters and the counters of the search run and change only the timers and the
// peaks they report; the searches, the settles and the operator's finalize call them.

#include "op/vector_join_account.hpp"

#include "log/logging.hpp"
#include "op/vector_join_block_task.hpp"
#include "op/vector_join_pair_settler.hpp"
#include "vss/device_accounting.hpp"
#include "vss/sirius_physical_vector_join_stream.hpp"
#include "vss/tier_switches.hpp"

#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <string>
#include <string_view>
#include <vector>

namespace sirius::op {

/// The range a stage shows as in Quent's timeline (and nsys): "vj <stage>" in the Sirius domain.
char const* stage_range_name(int s)
{
  static auto const names = [] {
    std::array<std::string, vector_join_account::n_stages> out;
    for (int i = 0; i < vector_join_account::n_stages; ++i) {
      out[static_cast<std::size_t>(i)] = std::string{"vj "} + vector_join_account::name(i);
    }
    return out;
  }();
  return s >= 0 && s < vector_join_account::n_stages ? names[static_cast<std::size_t>(s)].c_str()
                                                     : "vj ?";
}

char const* vector_join_account::name(int s)
{
  static constexpr std::array<char const*, n_stages> names{"probe_load",
                                                           "routing",
                                                           "setup",
                                                           "first_bound",
                                                           "chunk_wait",
                                                           "chunk_stage",
                                                           "filter",
                                                           "rescore_trim",
                                                           "merge",
                                                           "pairs_to_host",
                                                           "rev_route",
                                                           "rev_first",
                                                           "rev_filter",
                                                           "rev_merge",
                                                           "finish",
                                                           "results",
                                                           "other"};
  return s >= 0 && s < n_stages ? names[static_cast<std::size_t>(s)] : "?";
}

bool vector_join_account::enabled()
{
  static bool const on = [] {
    auto const* v = std::getenv("SIRIUS_VSS_JOIN_ACCOUNT");
    return v != nullptr && std::string_view{v} == "1";
  }();
  return on;
}

void vector_join_account::add(vector_join_account const& o)
{
  for (std::size_t i = 0; i < seconds.size(); ++i) {
    seconds[i] += o.seconds[i];
  }
  wall += o.wall;
  filter_gpu += o.filter_gpu;
  rev_filter_gpu += o.rev_filter_gpu;
  filter_launches += o.filter_launches;
  rev_filter_launches += o.rev_filter_launches;
  reader_busy += o.reader_busy;
  reader_idle += o.reader_idle;
  reader_reads += o.reader_reads;
  file_s += o.file_s;
  copy_wait_s += o.copy_wait_s;
  file_bytes += o.file_bytes;
  chunks += o.chunks;
  stage_fallbacks += o.stage_fallbacks;
}

std::string vector_join_account::fields() const
{
  std::string out;
  char buf[96];
  auto put = [&](char const* key, double v) {
    std::snprintf(buf, sizeof(buf), " %s=%.3f", key, v);
    out += buf;
  };
  auto count = [&](char const* key, std::uint64_t v) {
    std::snprintf(buf, sizeof(buf), " %s=%llu", key, static_cast<unsigned long long>(v));
    out += buf;
  };
  put("wall", wall);
  for (int s = 0; s < n_stages; ++s) {
    put(name(s), seconds[static_cast<std::size_t>(s)]);
  }
  put("filter_gpu", filter_gpu);
  count("filter_launches", filter_launches);
  put("rev_filter_gpu", rev_filter_gpu);
  count("rev_filter_launches", rev_filter_launches);
  count("chunks", chunks);
  count("stage_fallbacks", stage_fallbacks);
  put("reader_busy", reader_busy);
  put("reader_idle", reader_idle);
  count("reader_reads", reader_reads);
  put("file_s", file_s);
  put("copy_wait_s", copy_wait_s);
  put("read_gib", static_cast<double>(file_bytes) / 1073741824.0);
  return out;
}

void sirius_physical_vector_join_stream::report_half_host_bytes()
{
  auto const spares_held = _settle_spares.clear();
  auto& h                = _half_host;
  if (h.log_largest == 0 && h.pinned_peak == 0 && h.ahead_peak == 0) { return; }
  constexpr double mib    = 1048576.0;
  std::size_t layout_held = 0, layout_cap = 0;
  if (_half_table != nullptr) {
    layout_held = _half_table->layout_bytes();
    layout_cap  = _half_table->layout_cap();
  }
  auto const line = std::format(
    "host memory outside the pools: contender log up to {:.1f} MiB a block; spare logs up to {} "
    "({} at the end), {:.1f} MiB at most (SIRIUS_VSS_HALF_LOG_SPARES={}); settles' arrays up to "
    "{:.1f} MiB at once; corpus rows' errors, places and routing {:.1f} MiB; pinned settle staging "
    "{} x {:.1f} MiB and read ahead {} x {:.1f} MiB at most; "
    "table layout cache {:.1f} MiB of a {:.1f} MiB cap",
    static_cast<double>(h.log_largest.load()) / mib,
    h.spares_peak_count.load(),
    spares_held,
    static_cast<double>(h.spares_peak.load()) / mib,
    vss::switch_value("SIRIUS_VSS_HALF_LOG_SPARES") != nullptr
      ? vss::switch_value("SIRIUS_VSS_HALF_LOG_SPARES")
      : "unset",
    static_cast<double>(h.settle_peak.load()) / mib,
    static_cast<double>(h.corpus_rows.load()) / mib,
    h.pinned_peak.load(),
    static_cast<double>(h.pinned_each.load()) / mib,
    h.ahead_peak.load(),
    static_cast<double>(h.ahead_each.load()) / mib,
    static_cast<double>(layout_held) / mib,
    static_cast<double>(layout_cap) / mib);
  SIRIUS_LOG_INFO("[vector_join] {}", line);
  if (std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
    std::fprintf(stderr, "[vecjoin-host] %s\n", line.c_str());
  }
  h.log_largest       = 0;
  h.spares_peak       = 0;
  h.spares_peak_count = 0;
  h.settle_peak       = 0;
  h.corpus_rows       = 0;
  h.pinned_peak       = 0;
  h.ahead_peak        = 0;
}

void sirius_physical_vector_join_stream::clustered_search::phase(const char* name)
{
  if (vss::device_accounting_audit_enabled()) {
    stream.sync();
    vss::audit_task_peak(
      name, block != nullptr ? block - _op._blocks.data() : -1, *mem_space, stream);
  }
  if (!dbg) { return; }
  stream.sync();
  auto const now = std::chrono::steady_clock::now();
  std::fprintf(
    stderr,
    "[vecjoin-phase] %-22s %8.3f s, device in use %.2f GiB\n",
    name,
    std::chrono::duration<double>(now - phase_t0).count(),
    static_cast<double>(mem_space->get_max_memory() - mem_space->get_available_memory(stream)) /
      1073741824.0);
  phase_t0 = now;
}

std::chrono::steady_clock::time_point
sirius_physical_vector_join_stream::clustered_search::debug_mark()
{
  if (!dbg) { return std::chrono::steady_clock::time_point{}; }
  stream.sync();
  return std::chrono::steady_clock::now();
}

/// After a merge over half-rounded rows: the merged candidates that may still be among their
/// row's k nearest -- the lower end of the interval within the row's bound -- go to the host
/// log with their distances to the half rows (@p to_half, as the re-score left them). The test
/// here uses the chunk's largest error and a wider margin, so it keeps a superset of them;
/// settle_half_intervals() applies each row's own.
bool sirius_physical_vector_join_stream::clustered_search::half_times()
{
  static bool const on = [] {
    auto const* v = std::getenv("SIRIUS_VSS_HALF_TIMES");
    return v != nullptr && std::string_view{v} == "1";
  }();
  return on;
}

double sirius_physical_vector_join_stream::clustered_search::since(
  std::chrono::steady_clock::time_point t)
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

/// The block's settle_row_cache, where its settles made one (debug only).
void sirius_physical_vector_join_stream::clustered_search::report_row_cache() const
{
  if (!dbg || !row_cache_rows) { return; }
  std::fprintf(stderr,
               "[vecjoin-phase] settle row cache: %zu rows kept in %.1f MiB of a %.1f MiB cap, "
               "%lld rows taken from it, %lld probe rows read\n",
               row_cache_rows->rows_held(),
               static_cast<double>(row_cache_rows->bytes_held()) / 1048576.0,
               static_cast<double>(row_cache_rows->cap_bytes()) / 1048576.0,
               static_cast<long long>(w.reads.cached_rows),
               static_cast<long long>(w.reads.probe_rows));
}

/// What fills the host pool when this block's settle row cache is made (debug only): the corpus
/// batches there, the settle row caches, and the rest (the blocks' rows on the host, staging).
void sirius_physical_vector_join_stream::clustered_search::report_host_pool(
  cucascade::memory::fixed_size_host_memory_resource const* pool) const
{
  if (!dbg || pool == nullptr) { return; }
  std::size_t corpus_host = 0, corpus_chunks = 0;
  if (_op._build_side && _op._build_side->repo() != nullptr && _op._corpus != nullptr) {
    auto const ids = _op._build_side->batch_ids();
    for (std::size_t j = 0; j < ids.size() && j < _op._corpus->num_chunks(); ++j) {
      auto batch = _op._build_side->repo()->get_data_batch_by_id(ids[j], 0);
      if (batch == nullptr) { continue; }
      auto ro = batch->to_read_only();
      if (ro.get_current_tier() != cucascade::memory::Tier::HOST || ro.get_data() == nullptr) {
        continue;
      }
      auto const& table =
        *ro.get_data()->cast<cucascade::host_data_representation>().get_host_table();
      if (table.allocation) {
        corpus_host += table.allocation->get_blocks().size() * table.allocation->block_size();
      }
      ++corpus_chunks;
    }
  }
  auto const used   = pool->get_total_allocated_bytes();
  auto const caches = _op._settle_cache_live.load();
  auto const gib    = [](std::size_t v) { return static_cast<double>(v) / 1073741824.0; };
  std::fprintf(stderr,
               "[vecjoin-phase] host pool at a settle row cache's start: %.1f GiB allocated, "
               "%.1f GiB reserved, %.1f GiB free; corpus batches %.1f GiB (%zu chunks), settle "
               "row caches %.1f GiB, the rest %.1f GiB; this cache planned %.1f GiB\n",
               gib(used),
               gib(pool->get_total_reserved_bytes()),
               gib(pool->get_available_memory()),
               gib(corpus_host),
               corpus_chunks,
               gib(caches),
               gib(used > corpus_host + caches ? used - corpus_host - caches : 0),
               gib(_op._settle_cache_bytes));
}

/// The settles' wall time by step (SIRIUS_VSS_HALF_TIMES=1).
void sirius_physical_vector_join_stream::clustered_search::report_settle_steps() const
{
  if (!half_times()) { return; }
  auto const& r = w.reads;
  std::fprintf(stderr,
               "[vecjoin-phase] settle steps: total %.3f s = lock %.3f + sort %.3f + first "
               "probe rows (list %.3f, read %.3f, keep %.3f) + prepare %.3f + finish %.3f (read "
               "wait %.3f) + keep %.3f + order %.3f + corpus copy %.3f + probe rows (host %.3f, "
               "of it read %.3f; copy %.3f) + score %.3f; pair thread waited %.3f s for "
               "settles off the walk\n",
               r.total_seconds,
               r.lock_seconds,
               r.sort_seconds,
               r.first_list_seconds,
               r.first_read_seconds,
               r.first_keep_seconds,
               r.prepare_seconds,
               r.finish_seconds,
               r.wait_seconds,
               r.keep_seconds,
               r.order_seconds,
               r.corpus_copy_seconds,
               r.probe_host_seconds,
               r.probe_read_seconds,
               r.probe_copy_seconds,
               r.kernel_seconds,
               r.off_walk_wait_seconds);
}

/// What this task's radius join over half-rounded rows logged and settled (debug only).
void sirius_physical_vector_join_stream::clustered_search::report_half_radius() const
{
  if (!dbg) { return; }
  report_row_cache();
  std::fprintf(
    stderr,
    "[vecjoin-phase] half radius: %lld candidates, %lld in, %lld open, %lld open "
    "kept, %lld settles (%lld off the walk), %lld rows read (%lld from the table) in %.3f "
    "s, settle "
    "%.3f s over %lld pieces in %lld reads\n",
    static_cast<long long>(w.half_radius_candidates),
    static_cast<long long>(w.half_radius_in),
    static_cast<long long>(w.log.logged),
    static_cast<long long>(w.half_radius_kept),
    static_cast<long long>(w.half_radius_settles),
    static_cast<long long>(w.half_radius_off_walk),
    static_cast<long long>(w.reads.rows),
    static_cast<long long>(w.reads.table_rows),
    w.reads.seconds,
    w.half_radius_seconds,
    static_cast<long long>(w.reads.pieces),
    static_cast<long long>(w.reads.groups));
  if (_op._half_table != nullptr) {
    std::fprintf(
      stderr, "[vecjoin-phase] table rows so far: %s\n", _op._half_table->stats().c_str());
  }
  if (half_times()) {
    std::fprintf(stderr,
                 "[vecjoin-phase] half radius settle times: sort %.3f s, corpus rows %.3f s "
                 "(waited for %.3f s), order by probe row %.3f s, probe rows %.3f s, score %.3f s "
                 "over %lld pieces in %lld reads\n",
                 w.reads.sort_seconds,
                 w.reads.seconds,
                 w.reads.wait_seconds,
                 w.reads.order_seconds,
                 w.reads.probe_seconds,
                 w.reads.kernel_seconds,
                 static_cast<long long>(w.reads.pieces),
                 static_cast<long long>(w.reads.groups));
  }
  report_settle_steps();
}

}  // namespace sirius::op
