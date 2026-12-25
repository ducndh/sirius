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

// The settles' reads of FP32 rows: logged pairs are grouped by where their corpus rows are stored,
// the rows read from the table, the side batches or the block's row cache, and the pairs scored
// again on the device. It writes the distances of the log it is given, search_run::reads and the
// row cache. The log bounds and the settles call read_exact(), and the settling thread beside a
// walk read_exact_on().

#include "downgrade/memory_room.hpp"
#include "memory/sirius_memory_reservation_manager.hpp"
#include "op/vector_join_block_task.hpp"
#include "op/vector_join_pair_settler.hpp"
#include "op/vector_join_switches.hpp"
#include "sirius_context.hpp"
#include "telemetry/nvtx.hpp"
#include "vss/block_host_rows.hpp"
#include "vss/bound_gemm.hpp"
#include "vss/contender_log.hpp"
#include "vss/exact_rows.hpp"
#include "vss/fp32_row_reader.hpp"
#include "vss/host_lanes.hpp"
#include "vss/settle_spares.hpp"
#include "vss/sirius_physical_vector_join_stream.hpp"

#include <cudf/utilities/error.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <cucascade/data/data_batch.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace sirius::op {

/// Replaces the logged pairs @p pairs' distances to the half-rounded rows by the FP32 distances
/// to the rows themselves: each distinct corpus row is read once, from wherever its batch is
/// (vector_chunk_source::read_rows), and scored against the pair's probe row by the kernel every
/// re-score uses. Reorders @p pairs.

/// A settle group holds up to this many distinct corpus rows and a piece as many distinct probe
/// rows (128 MiB of each), and up to settle_piece_pairs() pairs: rows near duplicates of each
/// other give many pairs over few rows, which would otherwise take a piece each few rows.
/// SIRIUS_VSS_SETTLE_PIECE_ROWS=n (tests): n, for many groups and pieces.
std::size_t sirius_physical_vector_join_stream::clustered_search::settle_piece_rows() const
{
  if (auto const* v = std::getenv("SIRIUS_VSS_SETTLE_PIECE_ROWS");
      v != nullptr && std::atoll(v) > 0) {
    return static_cast<std::size_t>(std::atoll(v));
  }
  return std::max<std::size_t>(
    1, (std::size_t{128} << 20) / (static_cast<std::size_t>(dim) * sizeof(float)));
}

/// The pairs' own device arrays (16 bytes a pair) stay at 16 MiB.
/// SIRIUS_VSS_SETTLE_PIECE_PAIRS=n (tests): n.
std::size_t sirius_physical_vector_join_stream::clustered_search::settle_piece_pairs() const
{
  if (auto const* v = std::getenv("SIRIUS_VSS_SETTLE_PIECE_PAIRS");
      v != nullptr && std::atoll(v) > 0) {
    return static_cast<std::size_t>(std::atoll(v));
  }
  return std::max(settle_piece_rows(), std::size_t{1} << 20);
}

/// Settling beside the next walk: raises the most the stream has held past what it held at the
/// swap to what it holds now.
void sirius_physical_vector_join_stream::clustered_search::note_settle_growth(::cuda::stream_ref on)
{
  if (!st.swap.beside) { return; }
  auto* gpu =
    mem_space->get_memory_resource_as<cucascade::memory::reservation_aware_resource_adaptor>();
  if (gpu == nullptr) { return; }
  auto const now = gpu->get_allocated_bytes(on);
  if (now > st.swap.live) { st.settle_growth = std::max(st.settle_growth, now - st.swap.live); }
}

void sirius_physical_vector_join_stream::clustered_search::read_exact(
  std::vector<std::uint32_t>& pairs)
{
  read_exact_on(pairs, w.log.vectors(), stream, nullptr);
}

/// Where this block's FP32 probe rows are for its settles. A block of cluster-ordered mode reads
/// them as corpus rows, on the walk's stream.
probe_row_source sirius_physical_vector_join_stream::clustered_search::settle_probe()
{
  probe_row_source probe;
  probe.n       = static_cast<std::size_t>(n_left);
  probe.device  = s.search_queries.data_handle();
  probe.on_host = st.probe_rows_on_host;
  probe.host    = st.host_rows.get();
  if (_op._route_column) {
    if (settle_probe_rows.empty()) { settle_probe_rows = block_corpus_rows(); }
    probe.corpus_ids = &settle_probe_rows;
    probe.read       = [reader = _op.fp32_rows(), on = stream, mr = mr](
                   std::vector<std::int64_t> const& ids, float* out) {
      return reader.read(ids, out, on, mr).seconds;
    };
  }
  return probe;
}

/// This block's settle_row_cache, made at its first settle, up to the pool bytes planned for it
/// with the blocks, in a reservation that grows as rows come. A block whose rows are on the host
/// planned its rows and its cache together, so room for the cache is made by moving out what the
/// engine may move; any other block takes only what is free, and leaves the corpus batches on the
/// host to its walks. Where no room is to be had, the cache keeps no more rows.
settle_row_cache& sirius_physical_vector_join_stream::clustered_search::row_cache()
{
  std::lock_guard const made{row_cache_made};
  if (!row_cache_rows) {
    cucascade::memory::fixed_size_host_memory_resource* pool = nullptr;
    std::unique_ptr<cucascade::memory::reservation> room;
    settle_row_cache::grow_room grow;
    auto const cap = _op._settle_cache_bytes;
    if (_op._sirius_ctx != nullptr && cap > 0) {
      auto const hosts = _op._sirius_ctx->get_memory_manager().get_memory_spaces_for_tier(
        cucascade::memory::Tier::HOST);
      if (!hosts.empty()) {
        auto* const host = const_cast<cucascade::memory::memory_space*>(hosts.front());
        pool = host->get_memory_resource_as<cucascade::memory::fixed_size_host_memory_resource>();
        bool const spills =
          _op._sirius_ctx->get_downgrade_executor(host->get_id()).has_disk_tier() &&
          st.probe_rows_on_host;
        auto* const ctx              = _op._sirius_ctx;
        constexpr std::size_t kFirst = std::size_t{256} << 20;
        auto const first             = std::min(cap, kFirst);
        // A failure to make room leaves the cache without one: its rows are read as they come.
        try {
          room = spills ? ctx->get_memory_room().try_reserve(*host, first)
                        : host->make_reservation_or_null(first);
        } catch (std::exception const&) {
          room = nullptr;
        }
        grow = [ctx, host, spills](cucascade::memory::reservation& r, std::size_t bytes) {
          if (r.grow_by(bytes)) { return true; }
          if (!spills) { return false; }
          // The downgrade workers test the predicate concurrently: it grows the reservation
          // once.
          std::mutex m;
          bool grown = false;
          try {
            return ctx->get_memory_room().make_room(*host, [&] {
              std::lock_guard<std::mutex> const lock(m);
              if (!grown) { grown = r.grow_by(bytes); }
              return grown;
            });
          } catch (std::exception const&) {
            std::lock_guard<std::mutex> const lock(m);
            return grown;
          }
        };
      }
    }
    row_cache_rows.emplace(pool,
                           static_cast<std::size_t>(dim),
                           room != nullptr ? cap : 0,
                           std::move(room),
                           std::move(grow),
                           &_op._settle_cache_live);
    report_host_pool(pool);
  }
  return *row_cache_rows;
}

/// read_exact() over @p log, on stream @p on; with @p pre, in those buffers instead of buffers
/// allocated per piece.
void sirius_physical_vector_join_stream::clustered_search::read_exact_on(
  std::vector<std::uint32_t>& pairs,
  vss::log_vectors log,
  ::cuda::stream_ref on,
  settle_buffers* pre)
{
  auto& rows          = log.rows;
  auto& ids           = log.ids;
  auto& dist          = log.distances;
  auto const probe_at = settle_probe();
  // A block that holds its rows' half copies (carried_routes()) reads both its probe rows and
  // its corpus rows from the table by corpus row id; each read row is kept in the block's cache,
  // which every settle of the block uses for both, until it is full.
  auto const settle_start = std::chrono::steady_clock::now();
  struct total_time {
    settle_reads& reads;
    std::chrono::steady_clock::time_point from;
    ~total_time()
    {
      if (half_times()) { reads.total_seconds += since(from); }
    }
  } const timed_total{w.reads, settle_start};
  settle_row_cache* const cache = probe_at.carried() ? &row_cache() : nullptr;
  std::unique_lock<std::mutex> cache_lock;
  if (cache != nullptr) {
    auto const l0 = std::chrono::steady_clock::now();
    cache_lock    = std::unique_lock<std::mutex>{cache->mutex()};
    if (half_times()) { w.reads.lock_seconds += since(l0); }
  }
  // By where the corpus row's FP32 copy is (its corpus row, or its place in the side batches):
  // a row several probe rows ask for is read once, and a batch's rows together.
  auto const reader     = _op.fp32_rows();
  auto const place      = [&](std::uint32_t i) { return reader.place(ids[i]); };
  auto const sort_start = std::chrono::steady_clock::now();
  vss::settle_host_bytes holds{_op._half_host};
  {
    // Sorted by keys laid out together: a comparison through the log's arrays and the row
    // sources is a few cache misses, and logs run to millions of pairs.
    struct keyed {
      std::int64_t place;
      std::int32_t row;
      std::uint32_t pair;
    };
    std::vector<keyed> keys(pairs.size());
    holds.hold(vss::capacity_bytes(keys));
    for (std::size_t i = 0; i < pairs.size(); ++i) {
      keys[i] = {place(pairs[i]), rows[pairs[i]], pairs[i]};
    }
    auto const less = [](keyed const& a, keyed const& b) {
      return a.place != b.place ? a.place < b.place : a.row < b.row;
    };
    // In ranges on the log's lanes, then merged in pairs.
    auto const lanes = vss::contender_log::lanes(keys.size());
    std::vector<std::size_t> cut(lanes + 1);
    for (std::size_t t = 0; t <= lanes; ++t) {
      cut[t] = keys.size() * t / lanes;
    }
    auto const at = [&](std::size_t t) {
      return keys.begin() + static_cast<std::ptrdiff_t>(cut[t]);
    };
    vss::run_lanes(lanes, [&](std::size_t t) { std::sort(at(t), at(t + 1), less); });
    for (std::size_t width = 1; width < lanes; width *= 2) {
      vss::run_lanes((lanes + 2 * width - 1) / (2 * width), [&](std::size_t m) {
        auto const lo  = m * 2 * width;
        auto const mid = std::min(lo + width, lanes);
        auto const hi  = std::min(lo + 2 * width, lanes);
        if (mid < hi) { std::inplace_merge(at(lo), at(mid), at(hi), less); }
      });
    }
    for (std::size_t i = 0; i < pairs.size(); ++i) {
      pairs[i] = keys[i].pair;
    }
  }
  holds.hold(0);
  if (half_times()) { w.reads.sort_seconds += since(sort_start); }
  auto const row_floats = static_cast<std::size_t>(dim);
  // A group holds up to piece_rows distinct corpus rows and a piece up to as many distinct probe
  // rows (128 MiB of each), and up to piece_pairs pairs: rows near duplicates of each other give
  // many pairs over few rows, which would otherwise take a piece each few rows.
  auto const piece_rows  = settle_piece_rows();
  auto const piece_pairs = settle_piece_pairs();
  std::vector<std::uint32_t> probe_stamp(probe_at.staged() ? probe_at.n : 0, 0);
  std::vector<std::int32_t> slot_of(probe_stamp.size());
  std::uint32_t piece_number = 0;
  // The pairs from @p at of up to piece_rows distinct corpus rows.
  auto const group_size = [&](std::size_t at) {
    std::size_t corpus = 0, p = 0;
    for (; at + p < pairs.size(); ++p) {
      bool const new_corpus = p == 0 || ids[pairs[at + p]] != ids[pairs[at + p - 1]];
      if (new_corpus && corpus == piece_rows) { break; }
      corpus += new_corpus ? 1 : 0;
    }
    return p;
  };
  // The pairs in [from, end) of a piece: up to piece_pairs, and up to piece_rows distinct probe
  // rows when they come from the host, where the group's pairs are by probe row.
  auto const piece_size = [&](std::size_t from, std::size_t end) {
    auto const most = std::min(piece_pairs, end - from);
    if (probe_stamp.empty()) { return most; }
    std::size_t probe = 0, p = 0;
    for (; p < most; ++p) {
      bool const new_probe = p == 0 || rows[pairs[from + p]] != rows[pairs[from + p - 1]];
      if (new_probe && probe == piece_rows) { break; }
      probe += new_probe ? 1 : 0;
    }
    return p;
  };
  // Pinned buffers of piece_rows rows each for the corpus and the probe rows, from the
  // operator's spares; pageable vectors where pinned memory cannot be had.
  auto const pinned_floats     = piece_rows * row_floats;
  std::shared_ptr<void> pinned = _op._settle_spares.take_pinned(2 * pinned_floats * sizeof(float));
  // No copy reads the buffers once they go back: every piece ends in an on sync, and so does a
  // settle left early (synced_when_left below).
  struct pinned_return {
    sirius_physical_vector_join_stream& op;
    std::shared_ptr<void>& buffer;
    ~pinned_return()
    {
      // As many as probe blocks run at once, at most 4.
      op._settle_spares.give_pinned(buffer, std::min<std::size_t>(4, scanned_block_tasks()));
    }
  } returned{_op, pinned};
  auto* const pinned_rows = static_cast<float*>(pinned.get());
  staging_rows corpus_rows(pinned_rows, pinned_floats);
  staging_rows probe_rows(pinned_rows != nullptr ? pinned_rows + pinned_floats : nullptr,
                          pinned_floats);
  std::vector<float> exact;
  std::vector<std::int32_t> probe_slot, distinct_probe;
  // The probe rows the cache lacks, each read once for all the pairs here, in the order they
  // are stored: the pairs come by corpus row, and a probe row recurs across their pieces. They
  // go to the cache while it takes them, and the rest to this settle alone, in ordinary host
  // memory: up to 4 GiB and a quarter of what is free. Only probe rows past both are read again,
  // piece by piece.
  std::vector<std::vector<float>> local_rows;
  // With the cache: where each probe row of these pairs is held, in the cache or in local_rows,
  // found once here for every piece; null where neither holds it.
  std::vector<float const*> probe_row_at;
  std::vector<float const*> piece_from;
  if (cache != nullptr) {
    auto const m0          = std::chrono::steady_clock::now();
    auto const& corpus_ids = *probe_at.corpus_ids;
    auto const id_of = [&](std::int32_t r) { return corpus_ids[static_cast<std::size_t>(r)]; };
    probe_row_at.assign(probe_at.n, nullptr);
    std::vector<std::uint8_t> listed(probe_at.n, 0);
    std::vector<std::pair<std::int64_t, std::int32_t>> missing_at;
    for (auto const i : pairs) {
      auto const r = static_cast<std::size_t>(rows[i]);
      if (listed[r] != 0) { continue; }
      listed[r] = 1;
      if (auto const* kept = cache->find(id_of(rows[i]))) {
        probe_row_at[r] = kept;
      } else {
        missing_at.emplace_back(reader.place(id_of(rows[i])), rows[i]);
      }
    }
    vss::free_storage(listed);
    std::sort(missing_at.begin(), missing_at.end());
    std::vector<std::int32_t> missing(missing_at.size());
    for (std::size_t m = 0; m < missing_at.size(); ++m) {
      missing[m] = missing_at[m].second;
    }
    vss::free_storage(missing_at);
    auto const local_cap =
      std::min(std::size_t{4} << 30, host_memory_available() / 4) / (row_floats * sizeof(float));
    missing.resize(std::min(missing.size(), cache->room_rows() + local_cap));
    std::vector<float> read_rows(std::min(missing.size(), piece_rows) * row_floats);
    std::vector<std::int64_t> part;
    std::size_t local_held = 0;
    std::vector<float const*> kept;
    nvtx_scoped_range const range{"vj exact read"};
    if (half_times()) { w.reads.first_list_seconds += since(m0); }
    for (std::size_t at = 0; at < missing.size(); at += piece_rows) {
      auto const n = std::min(piece_rows, missing.size() - at);
      part.resize(n);
      for (std::size_t p = 0; p < n; ++p) {
        part[p] = id_of(missing[at + p]);
      }
      auto const q0 = std::chrono::steady_clock::now();
      w.reads.seconds += probe_at.read(part, read_rows.data());
      w.reads.probe_rows += static_cast<std::int64_t>(n);
      auto const q1 = std::chrono::steady_clock::now();
      if (half_times()) { w.reads.first_read_seconds += since(q0); }
      struct keep_time {
        settle_reads& reads;
        std::chrono::steady_clock::time_point from;
        ~keep_time()
        {
          if (half_times()) { reads.first_keep_seconds += since(from); }
        }
      } const timed_keep{w.reads, q1};
      kept.resize(n);
      cache->keep_rows(part.data(), read_rows.data(), n, kept.data());
      auto const refused = static_cast<std::size_t>(std::count(kept.begin(), kept.end(), nullptr));
      auto const taken   = std::min(refused, local_cap - local_held);
      float* to          = nullptr;
      if (taken > 0) {
        to = local_rows.emplace_back(taken * row_floats).data();
        local_held += taken;
      }
      holds.hold(vss::capacity_bytes(probe_row_at, missing, read_rows) +
                 local_held * row_floats * sizeof(float));
      for (std::size_t p = 0, local = 0; p < n; ++p) {
        auto const* row = read_rows.data() + p * row_floats;
        auto const r    = static_cast<std::size_t>(missing[at + p]);
        if (kept[p] != nullptr) {
          probe_row_at[r] = kept[p];
          continue;
        }
        if (local == taken) { continue; }
        auto* const at_local = to + local++ * row_floats;
        std::copy(row, row + row_floats, at_local);
        probe_row_at[r] = at_local;
      }
    }
  }
  // Reads go by group: the pairs of up to piece_rows distinct corpus rows, whatever their probe
  // rows, read in one call. A group's pieces split it by probe rows and pairs and score against
  // its corpus rows. Probe rows on the host are put in order within the group, so each is
  // brought over once for it. A pair's distance depends on its two rows alone
  // (exact_distances() sums each pair's components in one order), not on its piece or its place.
  bool const by_probe = !probe_stamp.empty();
  std::vector<std::int64_t> ordered_slot;
  std::vector<std::uint32_t> ordered_pairs;
  // The next group's table rows are read while this group is scored, into a second pinned
  // buffer of the same size where one can be had; without it, each group is read when its turn
  // comes.
  std::shared_ptr<void> ahead;
  if (pinned != nullptr) { ahead = _op._settle_spares.take_ahead(pinned_floats * sizeof(float)); }
  settle_group_reads reads(
    reader, corpus_rows, std::move(ahead), pinned_floats, [&op = _op](std::shared_ptr<void> b) {
      // As many as probe blocks run at once, at most 4, as for the settle's staging.
      op._settle_spares.give_ahead(b, std::min<std::size_t>(4, scanned_block_tasks()));
    });
  // Declared after all that a copy or a kernel on `on` reads or writes, so that it goes first.
  struct on_sync {
    ::cuda::stream_ref on;
    ~on_sync() { std::ignore = cudaStreamSynchronize(on.get()); }
  } const synced_when_left{on};
  using group_read = settle_group_reads::group;
  // Group @p i from pair @p at: its pairs, which rows it reads, and each pair's corpus slot.
  auto const prepare = [&](std::size_t i, std::size_t at) {
    struct prepare_time {
      settle_reads& reads;
      std::chrono::steady_clock::time_point from;
      ~prepare_time()
      {
        if (half_times()) { reads.prepare_seconds += since(from); }
      }
    } const timed{w.reads, std::chrono::steady_clock::now()};
    auto& gr = reads.remake(i);
    gr.at    = at;
    gr.g     = group_size(at);
    gr.slot.resize(gr.g);
    auto const g = gr.g;
    if (cache == nullptr) {
      for (std::size_t p = 0; p < g; ++p) {
        auto const id = ids[pairs[gr.at + p]];
        if (p == 0 || id != ids[pairs[gr.at + p - 1]]) { reader.add(gr.plan, id); }
        gr.slot[p] = static_cast<std::int64_t>(gr.plan.rows() - 1);
      }
      gr.rows->resize(gr.plan.rows() * row_floats);
      return;
    }
    // Rows the cache holds go after the rows read, numbered from -1 down until the reads are
    // counted.
    std::int64_t row_slot = 0;
    for (std::size_t p = 0; p < g; ++p) {
      auto const id = ids[pairs[gr.at + p]];
      if (p == 0 || id != ids[pairs[gr.at + p - 1]]) {
        if (auto const* kept = cache->find(id)) {
          gr.cached.push_back(kept);
          row_slot = -static_cast<std::int64_t>(gr.cached.size());
        } else {
          reader.add(gr.plan, id);
          gr.read_ids.push_back(id);
          row_slot = static_cast<std::int64_t>(gr.read_ids.size()) - 1;
        }
      }
      gr.slot[p] = row_slot;
    }
    auto const read = static_cast<std::int64_t>(gr.plan.rows());
    for (auto& slot : gr.slot) {
      if (slot < 0) { slot = read - 1 - slot; }
    }
    gr.rows->resize((gr.plan.rows() + gr.cached.size()) * row_floats);
    copy_rows(gr.cached, row_floats, gr.rows->data() + gr.plan.rows() * row_floats);
  };
  // Group @p i's rows in its buffer: the table's from its read ahead, if one ran, the rest here.
  auto const finish = [&](std::size_t i) {
    auto const e0 = std::chrono::steady_clock::now();
    auto& gr      = reads.at(i);
    if (!gr.plan.table_rowids.empty()) {
      auto const seconds = reads.table_rows(i, w.reads.wait_seconds);
      w.reads.seconds += seconds;
      w.reads.table_seconds += seconds;
      w.reads.table_rows += static_cast<std::int64_t>(gr.plan.table_rowids.size());
    }
    if (!gr.plan.refs.empty()) {
      auto* const to = gr.rows->data() + gr.plan.table_rowids.size() * row_floats;
      w.reads.seconds += reader.read_batches(gr.plan, to, on, mr);
    }
    auto const e1 = std::chrono::steady_clock::now();
    if (cache != nullptr) {
      for (std::size_t r = 0; r < gr.read_ids.size(); ++r) {
        cache->keep(gr.read_ids[r], gr.rows->data() + r * row_floats);
      }
      w.reads.cached_rows += static_cast<std::int64_t>(gr.cached.size());
    }
    if (half_times()) {
      w.reads.finish_seconds += std::chrono::duration<double>(e1 - e0).count();
      w.reads.keep_seconds += since(e1);
    }
    w.reads.rows += static_cast<std::int64_t>(gr.plan.rows());
    w.reads.pairs += static_cast<std::int64_t>(gr.g);
    ++w.reads.groups;
  };
  std::size_t current = 0;
  for (std::size_t at = 0; at < pairs.size();) {
    // The walk's check for an ended query does not run while it settles, nor on a thread settling
    // off it.
    _op.stop_if_query_ended();
    std::optional<nvtx_scoped_range> settle_range{std::in_place, "vj exact read"};
    group_read& gr = reads.at(current);
    if (gr.rows == nullptr || gr.at != at) { prepare(current, at); }
    finish(current);
    auto const g = gr.g;
    reads.forget(1 - current);
    if (reads.reads_ahead() && at + g < pairs.size()) {
      prepare(1 - current, at + g);
      if (!reads.at(1 - current).plan.table_rowids.empty()) { reads.read_table_ahead(1 - current); }
    }
    auto& group_slot = gr.slot;
    auto& group_rows = *gr.rows;

    if (by_probe) {
      // A counting sort on the probe row, the corpus order kept within each.
      auto const o0 = std::chrono::steady_clock::now();
      ++piece_number;
      distinct_probe.clear();
      for (std::size_t p = 0; p < g; ++p) {
        auto const r = static_cast<std::size_t>(rows[pairs[at + p]]);
        if (probe_stamp[r] != piece_number) {
          probe_stamp[r] = piece_number;
          slot_of[r]     = 0;
          distinct_probe.push_back(rows[pairs[at + p]]);
        }
        ++slot_of[r];
      }
      std::sort(distinct_probe.begin(), distinct_probe.end());
      std::int32_t next = 0;
      for (auto const r : distinct_probe) {
        auto const count                     = slot_of[static_cast<std::size_t>(r)];
        slot_of[static_cast<std::size_t>(r)] = next;
        next += count;
      }
      ordered_pairs.resize(g);
      ordered_slot.resize(g);
      for (std::size_t p = 0; p < g; ++p) {
        auto const i      = pairs[at + p];
        auto const to     = static_cast<std::size_t>(slot_of[static_cast<std::size_t>(rows[i])]++);
        ordered_pairs[to] = i;
        ordered_slot[to]  = group_slot[p];
      }
      std::copy(ordered_pairs.begin(),
                ordered_pairs.end(),
                pairs.begin() + static_cast<std::ptrdiff_t>(at));
      group_slot.swap(ordered_slot);
      if (half_times()) { w.reads.order_seconds += since(o0); }
    }

    auto const most_pairs = std::min(g, piece_pairs);
    std::optional<settle_buffers> own;
    if (pre == nullptr) { own.emplace(group_rows.size(), most_pairs, 0, on, mr); }
    auto& buffers = pre != nullptr ? *pre : *own;
    if (buffers.corpus.size() < group_rows.size() || buffers.rows.size() < most_pairs) {
      throw std::logic_error(
        "[sirius_physical_vector_join_stream] a settle piece larger than its buffers");
    }
    auto& device_probe      = buffers.probe;
    float const* const base = buffers.corpus.data();
    // The group's rows' buffer is written again only after its last piece's on sync below.
    CUDF_CUDA_TRY(cudaMemcpyAsync(buffers.corpus.data(),
                                  group_rows.data(),
                                  group_rows.size() * sizeof(float),
                                  cudaMemcpyHostToDevice,
                                  on.get()));
    CUDF_CUDA_TRY(
      cudaMemcpyAsync(buffers.base.data(), &base, sizeof(base), cudaMemcpyHostToDevice, on.get()));
    if (half_times()) {
      auto const c0 = std::chrono::steady_clock::now();
      on.sync();
      w.reads.corpus_copy_seconds += since(c0);
    }
    for (std::size_t from = at, end = at + g; from < end;) {
      if (from > at) { _op.stop_if_query_ended(); }
      auto const n  = piece_size(from, end);
      auto const r0 = std::chrono::steady_clock::now();
      probe_slot.resize(n);
      float const* probe = nullptr;
      if (by_probe) {
        distinct_probe.clear();
        for (std::size_t p = 0; p < n; ++p) {
          auto const r = rows[pairs[from + p]];
          if (p == 0 || r != distinct_probe.back()) { distinct_probe.push_back(r); }
          probe_slot[p] = static_cast<std::int32_t>(distinct_probe.size() - 1);
        }
      }
      if (probe_at.staged()) {
        probe_rows.resize(distinct_probe.size() * row_floats);
        if (cache != nullptr) {
          // From where the probe rows were found above, else the cache, the rest read for this
          // piece and kept while there is room.
          std::vector<std::int64_t> missing;
          std::vector<std::size_t> missing_at;
          piece_from.resize(distinct_probe.size());
          for (std::size_t p = 0; p < distinct_probe.size(); ++p) {
            auto const r     = static_cast<std::size_t>(distinct_probe[p]);
            auto const* kept = probe_row_at[r];
            if (kept == nullptr) { kept = cache->find((*probe_at.corpus_ids)[r]); }
            piece_from[p] = kept;
            if (kept == nullptr) {
              missing.push_back((*probe_at.corpus_ids)[r]);
              missing_at.push_back(p);
            }
          }
          copy_rows(piece_from, row_floats, probe_rows.data());
          w.reads.cached_rows += static_cast<std::int64_t>(distinct_probe.size() - missing.size());
          if (!missing.empty()) {
            auto const p0 = std::chrono::steady_clock::now();
            std::vector<float> read_rows(missing.size() * row_floats);
            w.reads.seconds += probe_at.read(missing, read_rows.data());
            if (half_times()) { w.reads.probe_read_seconds += since(p0); }
            w.reads.probe_rows += static_cast<std::int64_t>(missing.size());
            for (std::size_t m = 0; m < missing.size(); ++m) {
              auto const* row = read_rows.data() + m * row_floats;
              std::memcpy(
                probe_rows.data() + missing_at[m] * row_floats, row, row_floats * sizeof(float));
              cache->keep(missing[m], row);
            }
          }
        } else {
          probe_at.host->gather(distinct_probe.data(), distinct_probe.size(), probe_rows.data());
        }
        auto const h1 = std::chrono::steady_clock::now();
        if (half_times()) {
          w.reads.probe_host_seconds += std::chrono::duration<double>(h1 - r0).count();
        }
        if (pre == nullptr) {
          device_probe.resize(probe_rows.size(), on);
        } else if (device_probe.size() < probe_rows.size()) {
          throw std::logic_error(
            "[sirius_physical_vector_join_stream] a settle piece's probe rows larger than its "
            "buffer");
        }
        // The rows' buffers are written again only after the piece's on sync below.
        CUDF_CUDA_TRY(cudaMemcpyAsync(device_probe.data(),
                                      probe_rows.data(),
                                      probe_rows.size() * sizeof(float),
                                      cudaMemcpyHostToDevice,
                                      on.get()));
        if (half_times()) {
          on.sync();
          w.reads.probe_copy_seconds += since(h1);
        }
        probe = device_probe.data();
      } else {
        for (std::size_t p = 0; p < n; ++p) {
          probe_slot[p] = rows[pairs[from + p]];
        }
        probe = probe_at.device;
      }
      ++w.reads.pieces;
      if (half_times()) {
        on.sync();
        w.reads.probe_seconds += since(r0);
        w.reads.probe_rows_moved +=
          probe_at.on_host ? static_cast<std::int64_t>(distinct_probe.size()) : 0;
      }
      auto const r1 = std::chrono::steady_clock::now();
      if (pre == nullptr) { note_settle_growth(on); }
      settle_range.emplace("vj exact score");
      auto& device_rows  = buffers.rows;
      auto& device_ids   = buffers.ids;
      auto& device_exact = buffers.exact;
      CUDF_CUDA_TRY(cudaMemcpyAsync(device_rows.data(),
                                    probe_slot.data(),
                                    n * sizeof(std::int32_t),
                                    cudaMemcpyHostToDevice,
                                    on.get()));
      CUDF_CUDA_TRY(cudaMemcpyAsync(device_ids.data(),
                                    group_slot.data() + (from - at),
                                    n * sizeof(std::int64_t),
                                    cudaMemcpyHostToDevice,
                                    on.get()));
      vss::exact_rows fetched;
      fetched.copy_blocks    = buffers.base.data();
      fetched.rows_per_block = std::numeric_limits<std::int64_t>::max();
      vss::exact_distances(probe,
                           device_rows.data(),
                           0,
                           device_ids.data(),
                           device_exact.data(),
                           static_cast<std::int64_t>(n),
                           fetched,
                           dim,
                           on,
                           mr);
      exact.resize(n);
      CUDF_CUDA_TRY(cudaMemcpyAsync(
        exact.data(), device_exact.data(), n * sizeof(float), cudaMemcpyDeviceToHost, on.get()));
      on.sync();
      if (half_times()) { w.reads.kernel_seconds += since(r1); }
      for (std::size_t p = 0; p < n; ++p) {
        dist[pairs[from + p]]      = exact[p];
        log.exact[pairs[from + p]] = 1;
      }
      settle_range.emplace("vj exact read");
      from += n;
    }
    current = reads.reads_ahead() ? 1 - current : 0;
    at += g;
  }
}

vss::fp32_row_reader sirius_physical_vector_join_stream::fp32_rows() const
{
  vss::fp32_row_reader::sources from;
  from.dim = static_cast<std::size_t>(_request.dim);
  if (_half_position_column) { from.row_place = &_half_row_source; }
  if (_half_table != nullptr) {
    from.table = [table = _half_table.get()](std::vector<std::int64_t> const& rowids, float* out) {
      return table->read(rowids, out);
    };
  }
  from.side           = _exact_rows.get();
  from.side_chunk     = &_half_side_chunk;
  from.corpus         = _corpus.get();
  from.corpus_column  = _half_exact_column;
  from.chunk_row_base = &_chunk_row_base;
  return vss::fp32_row_reader{std::move(from)};
}

}  // namespace sirius::op
