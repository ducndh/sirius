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

// What happens when a probe block does not fit: the check before it runs, the cut of a block into
// smaller ones, and the choice after an out-of-memory between a retry, a retry without read-ahead
// and a cut. It changes the operator's block list and the blocks' flags under the operator's
// mutex. The operator's execute() calls it around each attempt, and a search plan that finds too
// little room asks for a cut.

#include "log/logging.hpp"
#include "op/vector_join_block_planner.hpp"
#include "op/vector_join_block_task.hpp"
#include "op/vector_join_switches.hpp"
#include "sirius_context.hpp"
#include "vss/device_accounting.hpp"
#include "vss/sirius_physical_vector_join_stream.hpp"

#include <rmm/error.hpp>

#include <cuda/stream>

#include <cucascade/data/data_batch.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace sirius::op {

namespace {

/// Why a probe block cannot be cut, where nothing else can make it fit.
constexpr char const* kTooFewRowsToCut   = "too few rows to cut";
constexpr char const* kCutAsOftenAsItMay = "cut as often as it may be";

}  // namespace

void sirius_physical_vector_join_stream::cut_block_short_of_room(
  vector_join_stream_input const& input, char const* why)
{
  auto const b = *input.block();
  std::lock_guard<std::mutex> lg(_op_mutex);
  if (b >= _blocks.size() || block_cut_refusal_locked(b) != nullptr) { return; }
  if (_sirius_ctx != nullptr) {
    _sirius_ctx->record_vector_join_block_event(
      duckdb::SiriusContext::vector_join_block_event::admission_cut);
  }
  auto const rows = _blocks[b].rows;
  cut_block_locked(b, input, why);
  tl_block_cut_in_task = true;
  throw rmm::out_of_memory(
    std::format("probe block {} of {} rows does not fit the device {}: cut before it read a chunk",
                b,
                rows,
                why));
}

sirius_physical_vector_join_stream::block_admission
sirius_physical_vector_join_stream::read_admission(::cucascade::memory::memory_space& space,
                                                   ::cuda::stream_ref stream)
{
  block_admission a;
  auto const acct  = vss::read_device_accounting(space, stream);
  a.reservation    = acct.stream_reservation;
  a.outside        = acct.outside;
  a.others         = acct.reserved > a.reservation ? acct.reserved - a.reservation : 0;
  auto const slack = whole_device_slack(acct.max);
  // SIRIUS_VSS_TEST_BLOCK_NOT_WHOLE=1 (tests only): no attempt counts as holding the device.
  auto const* not_whole = std::getenv("SIRIUS_VSS_TEST_BLOCK_NOT_WHOLE");
  a.whole_device        = (not_whole == nullptr || std::string_view{not_whole} != "1") &&
                   a.others <= slack && a.reservation + a.outside + slack >= acct.max;
  // The most the task could be given is the device less what no reservation covers; the engine
  // moved what it could before it gave up.
  a.most = acct.max > a.outside ? acct.max - a.outside : 0;
  return a;
}

sirius_physical_vector_join_stream::block_admission sirius_physical_vector_join_stream::admit_block(
  vector_join_stream_input const& input,
  ::cucascade::memory::memory_space& space,
  ::cuda::stream_ref stream)
{
  auto const b = *input.block();
  vss::audit_device_accounting("task start", static_cast<long long>(b), space, stream);
  block_admission a;
  std::int64_t rows = 0;
  {
    std::lock_guard<std::mutex> lg(_op_mutex);
    if (_init_error || b >= _blocks.size()) { return a; }
    rows                       = _blocks[b].rows;
    _blocks[b].read_ahead_held = false;
  }
  if (_sirius_ctx != nullptr) {
    _sirius_ctx->record_vector_join_block_event(
      duckdb::SiriusContext::vector_join_block_event::attempt);
  }
  a               = read_admission(space, stream);
  a.need          = estimate_for_rows(static_cast<std::size_t>(rows));
  auto const most = a.most;
  // SIRIUS_VSS_TEST_ADMIT_ROWS=<rows> (tests only): a block of more rows is taken not to fit.
  auto const* test_rows = std::getenv("SIRIUS_VSS_TEST_ADMIT_ROWS");
  bool const too_many   = test_rows != nullptr && rows > std::atoll(test_rows);
  if (!too_many && a.need <= std::max(most, a.reservation)) { return a; }
  std::lock_guard<std::mutex> lg(_op_mutex);
  if (auto const* why = block_cut_refusal_locked(b); why != nullptr) {
    // The model is a bound, not the peak: a block that cannot be cut runs, and fails only if the
    // device turns out not to hold it.
    SIRIUS_LOG_WARN(
      "[sirius_physical_vector_join_stream] probe block {} of {} rows is modeled to need {} bytes, "
      "more than the {} the device could give it, and {}: it runs as it is",
      b,
      rows,
      a.need,
      most,
      why);
    return a;
  }
  if (_sirius_ctx != nullptr) {
    _sirius_ctx->record_vector_join_block_event(
      duckdb::SiriusContext::vector_join_block_event::admission_cut);
  }
  cut_block_locked(b, input, "at admission");
  throw rmm::out_of_memory(std::format(
    "probe block {} of {} rows is modeled to need {} bytes, more than the {} the device could give "
    "it: cut before it read a row",
    b,
    rows,
    a.need,
    most));
}

char const* sirius_physical_vector_join_stream::block_cut_refusal_locked(std::size_t b) const
{
  constexpr std::int64_t kFewestRowsCut = std::int64_t{1} << 10;
  auto const* v                         = std::getenv("SIRIUS_VSS_BLOCK_OOM_CUT");
  // Pair tasks plan per-block state over the blocks as first cut, and only an admission cap makes
  // a finished task ask for the next one.
  char const* const why = v != nullptr && std::string_view{v} == "0" ? "SIRIUS_VSS_BLOCK_OOM_CUT=0"
                          : _pair_schedule        ? "pair tasks' blocks cannot be cut"
                          : !_admission->capped() ? "this join's blocks cannot be cut"
                          : _blocks[b].rows < 2 * kFewestRowsCut ? kTooFewRowsToCut
                          : _blocks.size() == _blocks.capacity() ? kCutAsOftenAsItMay
                                                                 : nullptr;
  return why;
}

void sirius_physical_vector_join_stream::cut_block_locked(std::size_t b,
                                                          vector_join_stream_input const& input,
                                                          char const* why)
{
  auto& block               = _blocks[b];
  auto const rows           = block.rows;
  auto [first, rest]        = block_planner::halve(block);
  auto const keep           = first.rows;
  block                     = std::move(first);
  std::size_t const rest_at = _blocks.size();
  _blocks.push_back(std::move(rest));
  input.set_estimated_bytes(estimate_for_rows(static_cast<std::size_t>(keep)));
  SIRIUS_LOG_WARN(
    "[sirius_physical_vector_join_stream] probe block {} of {} rows cut {}: it is retried with its "
    "first {} rows, and the other {} become block {}",
    b,
    rows,
    why,
    keep,
    rows - keep,
    rest_at);
  if (std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
    std::fprintf(stderr,
                 "[vecjoin-phase] probe block %zu of %lld rows cut %s: %lld rows, block %zu takes "
                 "the other %lld\n",
                 b,
                 static_cast<long long>(rows),
                 why,
                 static_cast<long long>(keep),
                 rest_at,
                 static_cast<long long>(rows - keep));
  }
}

std::string sirius_physical_vector_join_stream::note_pair_out_of_memory(
  vector_join_stream_input const& input, block_admission const& admitted, std::size_t max_bytes)
{
  using event     = duckdb::SiriusContext::vector_join_block_event;
  auto const note = [this](event e) {
    if (_sirius_ctx != nullptr) { _sirius_ctx->record_vector_join_block_event(e); }
  };
  auto const b      = *input.block();
  std::int64_t rows = 0;
  {
    std::lock_guard<std::mutex> lg(_op_mutex);
    rows = _blocks[b].rows;
  }
  auto& shortage = input.shortage();
  ++shortage.attempts;
  auto const text = std::format(
    "[sirius_physical_vector_join_stream] a pair task of probe block {} of {} rows ran out of "
    "device memory {} times, the last holding {} bytes of the device's {} ({} in other "
    "reservations, {} outside any), and pair tasks' blocks cannot be cut. Set "
    "SIRIUS_VSS_PROBE_BLOCK_ROWS to fewer rows (e.g. {}) so that a block fits.",
    b,
    rows,
    shortage.attempts,
    admitted.reservation,
    max_bytes,
    admitted.others,
    admitted.outside,
    std::max<std::int64_t>(rows / 2, 1));
  // What other tasks and queries hold comes back when they end.
  bool others_hold = !admitted.whole_device;
  if (_sirius_ctx != nullptr) {
    auto const queries = _sirius_ctx->admission_counts();
    others_hold        = others_hold || queries.active_queries > 1 ||
                  queries.completed_queries != shortage.queries_ended;
    shortage.queries_ended = queries.completed_queries;
  }
  auto const now = std::chrono::steady_clock::now();
  if (others_hold || admitted.reservation > shortage.most_held) { shortage.stuck_since = now; }
  shortage.most_held = std::max(shortage.most_held, admitted.reservation);
  if (now - shortage.stuck_since >= kPairShortagePatience) {
    note(event::failure);
    throw std::runtime_error(text);
  }
  if (admitted.whole_device) { note(event::whole_device_failure); }
  note(admitted.whole_device ? event::identical_retry : event::ordinary_retry);
  return text;
}

void sirius_physical_vector_join_stream::note_block_out_of_memory(
  vector_join_stream_input const& input,
  block_admission const& admitted,
  ::cucascade::memory::memory_space& space,
  ::cuda::stream_ref stream,
  bool split_read)
{
  using event     = duckdb::SiriusContext::vector_join_block_event;
  auto const note = [this](event e) {
    if (_sirius_ctx != nullptr) { _sirius_ctx->record_vector_join_block_event(e); }
  };
  auto const b = *input.block();
  // The attempt's own allocations went back as it unwound; its reservation is still held.
  auto const acct = vss::read_device_accounting(space, stream);
  std::lock_guard<std::mutex> lg(_op_mutex);
  if (b >= _blocks.size()) { return; }
  auto& block     = _blocks[b];
  bool const held = std::exchange(block.read_ahead_held, false);
  ++block.ooms;
  // No rows go back more than this many times as they are: each retry follows a different count
  // of failures at these rows, from one to this.
  constexpr int kMostRetries = 3;
  // Reading ahead only uses room the block's steps do not need, but memory others took since may
  // have left them short: an attempt that held chunks read ahead is retried without them once.
  if (held && !block.read_ahead_off && block.ooms <= kMostRetries) {
    block.read_ahead_off = true;
    note(event::ordinary_retry);
    note(event::read_ahead_retry);
    SIRIUS_LOG_WARN(
      "[sirius_physical_vector_join_stream] probe block {} of {} rows ran out of device memory "
      "holding corpus chunks read ahead: it is retried without reading ahead",
      b,
      block.rows);
    return;
  }
  auto const slack = whole_device_slack(acct.max);
  auto const others =
    acct.reserved > admitted.reservation ? acct.reserved - admitted.reservation : 0;
  // Less than the device could give it, or another task took some while it ran: the engine's
  // retry asks for more, short of the third failure at these rows.
  if ((!admitted.whole_device || others > slack) && block.ooms < kMostRetries) {
    note(event::ordinary_retry);
    return;
  }
  // A split of a probe read from its table is read whole whatever the block's size, and a block
  // with its rows on the host holds nothing else while it reads one: once it has failed holding all
  // the device it could be given, a cut changes nothing. Retried as it is once, for memory that
  // others may let go.
  if (split_read) {
    if (!block.identical_retry && block.ooms <= kMostRetries) {
      block.identical_retry = true;
      note(event::identical_retry);
      SIRIUS_LOG_WARN(
        "[sirius_physical_vector_join_stream] probe block {} ran out of device memory reading a "
        "split of the probe table ({} bytes outside any reservation): it is retried as it is once",
        b,
        acct.outside);
      return;
    }
    note(event::failure);
    throw std::runtime_error(std::format(
      "[sirius_physical_vector_join_stream] probe block {} of {} rows ran out of device memory {} "
      "times reading a split of the probe table, which takes about {} bytes on the device to "
      "decode, holding a reservation of {} bytes of the device's {} ({} outside any reservation). "
      "A smaller block reads the same splits, so it is not cut: free device memory, or set "
      "SIRIUS_VSS_PROBE_DIRECT=0 to park the probe instead.",
      b,
      block.rows,
      block.ooms,
      _probe_read_bytes,
      admitted.reservation,
      acct.max,
      acct.outside));
  }
  note(event::whole_device_failure);
  auto const rows = block.rows;
  auto const* why = block_cut_refusal_locked(b);
  // Memory no reservation covers grew while it ran: what took it may let go. A block that cannot be
  // cut is retried as it is once whatever the cause (a fragmented pool, a library's workspace),
  // since failing it ends the query.
  bool const grew = acct.outside > admitted.outside + slack;
  if ((grew || why != nullptr) && !block.identical_retry && block.ooms <= kMostRetries) {
    block.identical_retry = true;
    note(event::identical_retry);
    SIRIUS_LOG_WARN(
      "[sirius_physical_vector_join_stream] probe block {} of {} rows ran out of device memory "
      "{} times at its size, the last holding {} bytes, with {} bytes outside any reservation "
      "({} when it started): it is retried as it is once",
      b,
      rows,
      block.ooms,
      admitted.reservation,
      acct.outside,
      admitted.outside);
    return;
  }
  if (why == nullptr) {
    note(event::failure_cut);
    cut_block_locked(b, input, "after running out of memory with all the device it could hold");
    return;
  }
  note(event::failure);
  auto const what = std::format(
    "[sirius_physical_vector_join_stream] probe block {} of {} rows ran out of device memory {} "
    "times at that size, the last holding {} bytes of the device's {} ({} outside any "
    "reservation), and {}.",
    b,
    rows,
    block.ooms,
    admitted.reservation,
    acct.max,
    acct.outside,
    why);
  if (why == kTooFewRowsToCut) {
    throw std::runtime_error(what +
                             " The device cannot hold even a block this small: join with a "
                             "smaller k, or on a device with more free memory.");
  }
  throw std::runtime_error(
    std::format("{} Set SIRIUS_VSS_PROBE_BLOCK_ROWS to fewer rows (e.g. {}) so that a block fits.",
                what,
                std::max<std::int64_t>(rows / 2, 1)));
}

}  // namespace sirius::op
