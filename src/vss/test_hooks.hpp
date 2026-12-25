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

#pragma once

// The vector join's test hooks: environment variables that inject a fault, change a limit or force
// a choice the join makes by itself, so that a test can reach the path behind it. A hook reads as
// unset unless the process runs with test options (SIRIUS_ENABLE_TEST_OPTIONS=1), so a variable
// left in the environment neither changes nor fails a query. The variables meant for users are not
// here: docs/vector_join_disk_tier.md lists them.

#include "util/test_options.hpp"

#include <cstdlib>
#include <string_view>

namespace sirius::vss {

class test_hook {
 public:
  constexpr explicit test_hook(char const* name) : _name{name} {}

  [[nodiscard]] constexpr char const* name() const { return _name; }

  /// The variable's value; null when it is unset or empty, or test options are off.
  [[nodiscard]] char const* value() const
  {
    if (!test_options_enabled()) { return nullptr; }
    auto const* v = std::getenv(_name);
    return v != nullptr && *v != '\0' ? v : nullptr;
  }

  [[nodiscard]] bool is(std::string_view wanted) const
  {
    auto const* v = value();
    return v != nullptr && std::string_view{v} == wanted;
  }

 private:
  char const* _name;
};

namespace hooks {

// Injected faults and waits.

/// =<rows>: every attempt at a probe block of more rows runs out of device memory once its search
/// is done, as one whose answer does not fit would.
inline constexpr test_hook block_oom_rows{"SIRIUS_VSS_TEST_BLOCK_OOM_ROWS"};
/// =1, with block_oom_rows: the shortage is the error libcudf throws for a temporary that does not
/// fit.
inline constexpr test_hook block_oom_cuda{"SIRIUS_VSS_TEST_BLOCK_OOM_CUDA"};
/// =1: a probe block's first attempt runs out of device memory after its search if it holds less
/// than all the device it could be given.
inline constexpr test_hook block_oom_partial{"SIRIUS_VSS_TEST_BLOCK_OOM_PARTIAL"};
/// =1: a probe block's attempt runs out of device memory as soon as it holds a chunk read ahead
/// past the next.
inline constexpr test_hook block_oom_read_ahead{"SIRIUS_VSS_TEST_BLOCK_OOM_READ_AHEAD"};
/// =1: what a join's setup allocates does not fit the device.
inline constexpr test_hook setup_oom{"SIRIUS_VSS_TEST_SETUP_OOM"};
/// =<n>: about one pair task step in n runs out of device memory.
inline constexpr test_hook pair_oom_one_in{"SIRIUS_VSS_PAIR_OOM_ONE_IN"};
/// =1: every read of a probe split on the task thread runs out of device memory.
inline constexpr test_hook probe_read_oom{"SIRIUS_VSS_TEST_PROBE_READ_OOM"};
/// =1: every read of a probe split on a reader thread runs out of device memory.
inline constexpr test_hook probe_reader_oom{"SIRIUS_VSS_TEST_PROBE_READER_OOM"};
/// =1: a reader thread's read of an odd piece of the block fails with an error other than out of
/// memory.
inline constexpr test_hook probe_reader_error{"SIRIUS_VSS_TEST_PROBE_READER_ERROR"};
/// =<ms>: a reader thread waits this long before it reads an odd piece of the block, so the piece
/// after it comes in first.
inline constexpr test_hook probe_reader_delay_ms{"SIRIUS_VSS_TEST_PROBE_READER_DELAY_MS"};
/// =1: a reader thread's read of an even piece first holds 2 MiB of a HOST space and waits for more
/// than the rest, which only a stop ends, or 60 s.
inline constexpr test_hook probe_reader_host_wait{"SIRIUS_VSS_TEST_PROBE_READER_HOST_WAIT"};
/// =1: the host pool has no room for a probe block's rows.
inline constexpr test_hook no_host_room{"SIRIUS_VSS_TEST_NO_HOST_ROOM"};
/// =1: the read-ahead thread cannot be made.
inline constexpr test_hook reader_thread_fails{"SIRIUS_VSS_TEST_READER_THREAD_FAILS"};
/// =1: no host memory is to be had for a settle's reads ahead.
inline constexpr test_hook settle_ahead_fails{"SIRIUS_VSS_TEST_SETTLE_AHEAD_FAILS"};
/// =1: the settle's reservation is never free in full, so each block settles in its place on the
/// room its walk had left.
inline constexpr test_hook settle_reservation_short{"SIRIUS_VSS_TEST_SETTLE_RESERVATION_SHORT"};
/// =1: the last lane of a contender log's pass fails as an allocation would.
inline constexpr test_hook lane_fault{"SIRIUS_VSS_TEST_LANE_FAULT"};
/// =<n>: once it takes a new value, the first n makings of library handles at each place fail.
inline constexpr test_hook handle_fails{"SIRIUS_VSS_TEST_HANDLE_FAILS"};
/// =1: a statement's lists cannot be built; =float16: only as FP32.
inline constexpr test_hook lists_decline{"SIRIUS_VSS_TEST_LISTS_DECLINE"};
/// =<n>: once it takes a new value, the n-th read of table rows from then fails.
inline constexpr test_hook table_read_fail_at{"SIRIUS_VSS_TABLE_READ_FAIL_AT"};
/// ="<us>,<ns>": a read of table rows waits us microseconds and ns nanoseconds a row, as from a
/// disk the rows are not cached from.
inline constexpr test_hook table_read_slow{"SIRIUS_VSS_TABLE_READ_SLOW"};
/// =<ms>: every pair task step waits this long first.
inline constexpr test_hook pair_slow_ms{"SIRIUS_VSS_PAIR_SLOW_MS"};
/// =<ms>: every look at whether the query has ended waits this long first.
inline constexpr test_hook chunk_slow_ms{"SIRIUS_VSS_CHUNK_SLOW_MS"};

// Memory and placement as if they were otherwise.

/// =1: no attempt at a probe block counts as holding the whole device.
inline constexpr test_hook block_not_whole{"SIRIUS_VSS_TEST_BLOCK_NOT_WHOLE"};
/// =<rows>: a probe block of more rows is taken not to fit.
inline constexpr test_hook admit_rows{"SIRIUS_VSS_TEST_ADMIT_ROWS"};
/// =<bytes>, in any form strtod takes: the host memory that counts as free.
inline constexpr test_hook host_free_bytes{"SIRIUS_VSS_TEST_HOST_FREE_BYTES"};
/// =1: the host pool has no room for the FP32 rows a join's settles keep for each other.
inline constexpr test_hook no_settle_cache{"SIRIUS_VSS_TEST_NO_SETTLE_CACHE"};
/// =1: a scanned corpus batch goes to the disk tier before it is read.
inline constexpr test_hook corpus_to_disk{"SIRIUS_VSS_TEST_CORPUS_TO_DISK"};
/// =1: after each read of a probe block's host rows the engine is asked to free a part's bytes from
/// the host pool, so a part it may take is on disk at the next read.
inline constexpr test_hook spill_after_read{"SIRIUS_VSS_TEST_SPILL_AFTER_READ"};
/// =0: a probe block's host rows are not kept from being spilled between two reads.
inline constexpr test_hook hold_block_rows{"SIRIUS_VSS_HOLD_BLOCK_ROWS"};
/// =1: a table scan's ranges are walked last first, so the coalescer's carried-over row groups meet
/// earlier ones in one split.
inline constexpr test_hook native_ranges_reversed{"SIRIUS_TEST_NATIVE_RANGES_REVERSED"};
/// =1: the corpus's batches are taken in the reverse of the order they arrived in.
inline constexpr test_hook reverse_build_order{"SIRIUS_VECTOR_JOIN_REVERSE_BUILD_ORDER"};
/// =1: a scanned corpus goes to the join through the operators any other join's child does.
inline constexpr test_hook corpus_chain{"SIRIUS_VSS_CORPUS_CHAIN"};

// Limits.

/// =<rows>: probe rows a pair task searches in one call.
inline constexpr test_hook pair_call_rows{"SIRIUS_VSS_PAIR_CALL_ROWS"};
/// =<rows>: probe rows an exact threshold join searches in one call, at most.
inline constexpr test_hook query_tile_rows{"SIRIUS_VSS_QUERY_TILE_ROWS"};
/// =<n>: distinct rows of a settle group and piece.
inline constexpr test_hook settle_piece_rows{"SIRIUS_VSS_SETTLE_PIECE_ROWS"};
/// =<n>: pairs of a settle piece.
inline constexpr test_hook settle_piece_pairs{"SIRIUS_VSS_SETTLE_PIECE_PAIRS"};
/// =<n>: open pairs a threshold join's log holds before it settles.
inline constexpr test_hook half_radius_log_pairs{"SIRIUS_VSS_HALF_RADIUS_LOG_PAIRS"};
/// =<c>: a probe row holding more than c k logged pairs after an append is settled then, whatever
/// that drops; 0: never. Unset: past 16 k, and later for a row whose settle drops little.
inline constexpr test_hook half_row_cap{"SIRIUS_VSS_HALF_ROW_CAP"};
/// =<n>: pairs a threshold join holds on the device before they go to the host.
inline constexpr test_hook radius_flush_pairs{"SIRIUS_VSS_RADIUS_FLUSH_PAIRS"};
/// =<bytes>: host memory the pairs a top-k join's search moves off the device may take.
inline constexpr test_hook pairs_to_host_budget{"SIRIUS_VSS_PAIRS_TO_HOST_BUDGET"};
/// =<MiB>: scores the FP32 GEMM search holds at once. Read once.
inline constexpr test_hook gemm_tile_mb{"SIRIUS_VSS_GEMM_TILE_MB"};
/// =<KiB>: table rows whose bytes lie this close are read as one request, also through the page
/// cache; 0: only touching ones.
inline constexpr test_hook table_read_gap_kb{"SIRIUS_VSS_TABLE_READ_GAP_KB"};
/// =<KiB>: the longest such request.
inline constexpr test_hook table_read_span_kb{"SIRIUS_VSS_TABLE_READ_SPAN_KB"};

// Choices the join makes by itself.

/// =0: the nearest-cluster sweep starts without a bound from a sample; =force: INT8 lists on the
/// device take one whatever their partitions' size.
inline constexpr test_hook seed{"SIRIUS_VSS_SEED"};
/// =seed | ranked: the nearest-cluster sweep over FLOAT16 lists on the device filters under a
/// sampled bound, or ranks.
inline constexpr test_hook sweep0{"SIRIUS_VSS_SWEEP0"};
/// =0 | 1: a probe row takes its first bound from a nearest-cluster sweep, or from the first
/// cluster the chunk read meets.
inline constexpr test_hook first_met{"SIRIUS_VSS_FIRST_MET"};
/// =fused: the FP16 filter runs its hand-written kernel where CUTLASS would; =cutlass: CUTLASS on
/// every GPU and width it can run on. Read once.
inline constexpr test_hook bound_impl{"SIRIUS_VSS_BOUND_IMPL"};
/// =0 | 1: the gap check selects each row's k-th code, or sorts the row's codes.
inline constexpr test_hook gap_sort{"SIRIUS_VSS_GAP_SORT"};
/// =0 | force: a top-k search's pairs never, or always, wait in host memory.
inline constexpr test_hook pairs_to_host{"SIRIUS_VSS_PAIRS_TO_HOST"};
/// =0 | 1: a threshold join over lists in host memory runs in one task per probe block, or in pair
/// tasks.
inline constexpr test_hook list_pair_tasks{"SIRIUS_VSS_LIST_PAIR_TASKS"};
/// =0: a probe block's FP32 rows stay on the device.
inline constexpr test_hook block_rows_on_host{"SIRIUS_VSS_BLOCK_ROWS_ON_HOST"};
/// =0: a probe block that does not fit is not cut.
inline constexpr test_hook block_oom_cut{"SIRIUS_VSS_BLOCK_OOM_CUT"};
/// =0: a top-k block settles before the next block's walk, not beside it.
inline constexpr test_hook topk_settle_overlap{"SIRIUS_VSS_TOPK_SETTLE_OVERLAP"};
/// =0: a threshold pair task settles each full log of open pairs on its own thread, inside the
/// walk, not on a thread beside it.
inline constexpr test_hook settle_off_walk{"SIRIUS_VSS_SETTLE_OFF_WALK"};
/// =1: FLOAT16 and INT8 lists keep their own FP32 copy instead of reading the pin.
inline constexpr test_hook exact_copy{"SIRIUS_VSS_EXACT_COPY"};
/// =0: one cluster is fitted by k-means and its list built the way many are.
inline constexpr test_hook one_list_fast{"SIRIUS_VSS_ONE_LIST_FAST"};
/// =0: INT8 rows are coded without a rotation; =dense: under a dense one at every width.
inline constexpr test_hook int8_rotate{"SIRIUS_VSS_INT8_ROTATE"};
/// =float16 | int8: the codes an exact join over a pinned corpus is given.
inline constexpr test_hook exact_codes{"SIRIUS_VSS_EXACT_CODES"};
/// =0 | 1: a join with a range predicate beside its distance runs the predicate first, or the
/// distance.
inline constexpr test_hook band_vector_first{"SIRIUS_VSS_BAND_VECTOR_FIRST"};

inline constexpr test_hook all[]{
  block_oom_rows,
  block_oom_cuda,
  block_oom_partial,
  block_oom_read_ahead,
  setup_oom,
  pair_oom_one_in,
  probe_read_oom,
  probe_reader_oom,
  probe_reader_error,
  probe_reader_delay_ms,
  probe_reader_host_wait,
  no_host_room,
  reader_thread_fails,
  settle_ahead_fails,
  settle_reservation_short,
  lane_fault,
  handle_fails,
  lists_decline,
  table_read_fail_at,
  table_read_slow,
  pair_slow_ms,
  chunk_slow_ms,
  block_not_whole,
  admit_rows,
  host_free_bytes,
  no_settle_cache,
  corpus_to_disk,
  spill_after_read,
  hold_block_rows,
  native_ranges_reversed,
  reverse_build_order,
  corpus_chain,
  pair_call_rows,
  query_tile_rows,
  settle_piece_rows,
  settle_piece_pairs,
  half_radius_log_pairs,
  half_row_cap,
  radius_flush_pairs,
  pairs_to_host_budget,
  gemm_tile_mb,
  table_read_gap_kb,
  table_read_span_kb,
  seed,
  sweep0,
  first_met,
  bound_impl,
  gap_sort,
  pairs_to_host,
  list_pair_tasks,
  block_rows_on_host,
  block_oom_cut,
  topk_settle_overlap,
  settle_off_walk,
  exact_copy,
  one_list_fast,
  int8_rotate,
  exact_codes,
  band_vector_first,
};

}  // namespace hooks

}  // namespace sirius::vss
