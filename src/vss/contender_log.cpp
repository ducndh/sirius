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

#include "vss/contender_log.hpp"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>

namespace sirius::vss {

std::size_t contender_log::bytes() const
{
  return rows.capacity() * sizeof(std::int32_t) + ids.capacity() * sizeof(std::int64_t) +
         distances.capacity() * sizeof(float) + exact.capacity();
}

void contender_log::compact(std::vector<std::uint8_t> const& keep)
{
  auto const total  = keep.size();
  auto const ranges = parallel() ? lanes(total) : 1;
  if (ranges > 1) {
    // Each range compacts in place to its own start, then the ranges move down in order: a
    // range's destination ends at or before its start and after the ranges already moved.
    std::vector<std::size_t> kept_of(ranges, 0);
    over_ranges(total, ranges, [&](std::size_t first, std::size_t last, std::size_t t) {
      auto to = first;
      for (auto i = first; i < last; ++i) {
        if (keep[i] == 0) { continue; }
        rows[to]      = rows[i];
        ids[to]       = ids[i];
        distances[to] = distances[i];
        exact[to]     = exact[i];
        ++to;
      }
      kept_of[t] = to - first;
    });
    std::size_t to = 0;
    for (std::size_t t = 0; t < ranges; ++t) {
      auto const first = total * t / ranges;
      auto const n     = kept_of[t];
      if (to != first && n > 0) {
        std::memmove(rows.data() + to, rows.data() + first, n * sizeof(std::int32_t));
        std::memmove(ids.data() + to, ids.data() + first, n * sizeof(std::int64_t));
        std::memmove(distances.data() + to, distances.data() + first, n * sizeof(float));
        std::memmove(exact.data() + to, exact.data() + first, n * sizeof(std::uint8_t));
      }
      to += n;
    }
    rows.resize(to);
    ids.resize(to);
    distances.resize(to);
    exact.resize(to);
    return;
  }
  std::size_t to = 0;
  for (std::size_t i = 0; i < keep.size(); ++i) {
    if (keep[i] == 0) { continue; }
    rows[to]      = rows[i];
    ids[to]       = ids[i];
    distances[to] = distances[i];
    exact[to]     = exact[i];
    ++to;
  }
  rows.resize(to);
  ids.resize(to);
  distances.resize(to);
  exact.resize(to);
}

void contender_log::recount_held()
{
  if (held.empty()) { return; }
  std::fill(held.begin(), held.end(), 0);
  for (auto const r : rows) {
    ++held[static_cast<std::size_t>(r)];
  }
}

void contender_log::check_pairs_once() const
{
  auto const total = rows.size();
  std::vector<std::uint32_t> order(total);
  std::iota(order.begin(), order.end(), std::uint32_t{0});
  std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
    return rows[a] != rows[b] ? rows[a] < rows[b] : ids[a] < ids[b];
  });
  for (std::size_t x = 1; x < total; ++x) {
    auto const a = order[x - 1], b = order[x];
    if (rows[a] == rows[b] && ids[a] == ids[b]) {
      throw std::logic_error(
        "[sirius_physical_vector_join_stream] the contender log holds probe row " +
        std::to_string(rows[a]) + " with corpus row " + std::to_string(ids[a]) +
        " twice in one block");
    }
  }
}

bool contender_log::parallel()
{
  auto const* v = std::getenv("SIRIUS_VSS_HALF_LOG_PARALLEL");
  return v == nullptr || std::string_view{v} != "0";
}

std::size_t contender_log::lanes(std::size_t items)
{
  if (items < (std::size_t{1} << 20)) { return 1; }
  return std::clamp<std::size_t>(vss::usable_cpus(), 1, 64);
}

bool contender_log::checks_on()
{
#ifndef NDEBUG
  return true;
#else
  auto const* v = std::getenv("SIRIUS_VSS_CHECK_HALF_LOG");
  return v != nullptr && std::string_view{v} == "1";
#endif
}
void contender_log::grow(std::size_t need, std::size_t limit, settle_spares& spares)
{
  if (rows.capacity() == 0) { spares.take_log(vectors()); }
  if (need <= rows.capacity()) { return; }
  auto const room = std::max({need, limit, 2 * rows.capacity()});
  rows.reserve(room);
  ids.reserve(room);
  distances.reserve(room);
  exact.reserve(room);
}

void contender_log::release(settle_spares& spares, half_host_bytes& host, std::size_t most_kept)
{
  raise_to(host.log_largest, bytes());
  if (rows.capacity() == 0) {
    free_storage(rows);
    free_storage(ids);
    free_storage(distances);
    free_storage(exact);
    return;
  }
  rows.clear();
  ids.clear();
  distances.clear();
  exact.clear();
  raise_to(host.log_largest, bytes());
  // A log grown well past what it is held to (a burst between prunes) is not kept.
  bool const oversized = rows.capacity() > 2 * std::max<std::size_t>(limit_pairs, 1);
  spares.give_log(vectors(), most_kept, oversized);
}

}  // namespace sirius::vss
