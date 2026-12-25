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
#include "vss/settle_spares.hpp"

#include <catch.hpp>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {

using sirius::vss::contender_log;
using sirius::vss::half_host_bytes;
using sirius::vss::settle_spares;

/// A log of @p n pairs: probe row i % 7, corpus row i, distance i, exact when i is odd.
contender_log log_of(std::size_t n)
{
  contender_log log;
  for (std::size_t i = 0; i < n; ++i) {
    log.rows.push_back(static_cast<std::int32_t>(i % 7));
    log.ids.push_back(static_cast<std::int64_t>(i));
    log.distances.push_back(static_cast<float>(i));
    log.exact.push_back(static_cast<std::uint8_t>(i % 2));
  }
  return log;
}

void check_kept_every_third(contender_log const& log, std::size_t n)
{
  REQUIRE(log.rows.size() == (n + 2) / 3);
  REQUIRE(log.ids.size() == log.rows.size());
  REQUIRE(log.distances.size() == log.rows.size());
  REQUIRE(log.exact.size() == log.rows.size());
  bool same = true;
  for (std::size_t j = 0; j < log.rows.size(); ++j) {
    auto const i = 3 * j;
    same         = same && log.rows[j] == static_cast<std::int32_t>(i % 7) &&
           log.ids[j] == static_cast<std::int64_t>(i) &&
           log.distances[j] == static_cast<float>(i) &&
           log.exact[j] == static_cast<std::uint8_t>(i % 2);
  }
  CHECK(same);
}

}  // namespace

TEST_CASE("contender_log keeps the marked pairs in their order",
          "[vss][vector_join][contender_log]")
{
  for (std::size_t const n : {std::size_t{10}, std::size_t{3} << 20}) {
    auto log = log_of(n);
    std::vector<std::uint8_t> keep(n, 0);
    for (std::size_t i = 0; i < n; i += 3) {
      keep[i] = 1;
    }
    log.compact(keep);
    check_kept_every_third(log, n);
  }
}

TEST_CASE("contender_log keeps the marked pairs of a tail and all before it",
          "[vss][vector_join][contender_log]")
{
  auto const whole = log_of(20);
  auto log         = log_of(20);
  log.compact({0, 1, 0, 0, 1}, 15);
  std::vector<std::size_t> const kept{16, 19};
  REQUIRE(log.rows.size() == 17);
  REQUIRE(log.exact.size() == 17);
  for (std::size_t i = 0; i < log.rows.size(); ++i) {
    auto const from = i < 15 ? i : kept[i - 15];
    CHECK(log.rows[i] == whole.rows[from]);
    CHECK(log.ids[i] == whole.ids[from]);
    CHECK(log.distances[i] == whole.distances[from]);
    CHECK(log.exact[i] == whole.exact[from]);
  }
}

TEST_CASE("contender_log keeps the marked pairs of a tail long enough for several threads",
          "[vss][vector_join][contender_log]")
{
  std::size_t const from = 12345;
  std::size_t const tail = (std::size_t{1} << 20) + 77777;
  auto const whole       = log_of(from + tail);
  // How many of 256 pairs each stretch of 50,000 keeps: ranges that keep all, none and some.
  constexpr std::array<std::uint32_t, 6> kKept{256, 0, 3, 128, 0, 250};
  std::vector<std::uint8_t> keep(tail);
  std::vector<std::size_t> kept(from);
  std::iota(kept.begin(), kept.end(), std::size_t{0});
  for (std::size_t i = 0; i < tail; ++i) {
    auto const draw = static_cast<std::uint32_t>(i) * 2654435761u >> 24;
    keep[i]         = draw < kKept[i / 50000 % kKept.size()];
    if (keep[i] != 0) { kept.push_back(from + i); }
  }
  auto log = log_of(from + tail);
  log.compact(keep, from);
  REQUIRE(log.rows.size() == kept.size());
  REQUIRE(log.ids.size() == kept.size());
  REQUIRE(log.distances.size() == kept.size());
  REQUIRE(log.exact.size() == kept.size());
  std::size_t wrong = 0;
  for (std::size_t i = 0; i < kept.size(); ++i) {
    wrong += log.rows[i] != whole.rows[kept[i]] || log.ids[i] != whole.ids[kept[i]] ||
             log.distances[i] != whole.distances[kept[i]] || log.exact[i] != whole.exact[kept[i]];
  }
  CHECK(wrong == 0);
}

TEST_CASE("contender_log counts each probe row's pairs and finds a pair logged twice",
          "[vss][vector_join][contender_log]")
{
  auto log = log_of(20);
  log.recount_held();
  CHECK(log.held.empty());
  log.held.assign(7, 99);
  log.recount_held();
  CHECK(log.held == std::vector<std::uint32_t>{3, 3, 3, 3, 3, 3, 2});
  CHECK_NOTHROW(log.check_pairs_once());
  log.rows.push_back(log.rows[4]);
  log.ids.push_back(log.ids[4]);
  log.distances.push_back(1.f);
  log.exact.push_back(0);
  CHECK_THROWS_AS(log.check_pairs_once(), std::logic_error);
}

TEST_CASE("contender_log grows from a finished block's log and gives its storage back",
          "[vss][vector_join][contender_log]")
{
  half_host_bytes host;
  settle_spares spares(host);

  auto first        = log_of(1000);
  first.limit_pairs = 1000;
  first.release(spares, host, 1);
  CHECK(first.rows.capacity() == 0);
  CHECK(host.spares_peak_count == 1);
  auto const kept_bytes = host.spares_bytes.load();
  CHECK(kept_bytes >= 1000 * (4 + 8 + 4 + 1));
  CHECK(host.log_largest == kept_bytes);

  // A full set of spares does not take the next log, whose storage is freed.
  auto second = log_of(10);
  second.release(spares, host, 1);
  CHECK(second.rows.capacity() == 0);
  CHECK(second.ids.capacity() == 0);
  CHECK(second.distances.capacity() == 0);
  CHECK(second.exact.capacity() == 0);
  CHECK(host.spares_bytes == kept_bytes);
  CHECK(host.spares_peak_count == 1);

  contender_log next;
  next.grow(10, 0, spares);
  CHECK(next.rows.capacity() >= 1000);
  CHECK(next.rows.empty());
  CHECK(host.spares_bytes == 0);
  // Growing past the capacity takes twice what the log has, at least.
  auto const had = next.rows.capacity();
  next.grow(had + 1, 0, spares);
  CHECK(next.rows.capacity() >= 2 * had);
  CHECK(next.ids.capacity() == next.rows.capacity());

  // A log grown well past what it is held to is not kept.
  auto burst        = log_of(1000);
  burst.limit_pairs = 10;
  burst.release(spares, host, 4);
  CHECK(burst.rows.capacity() == 0);
  CHECK(spares.clear() == 0);
}

TEST_CASE("settle_spares keeps pinned staging buffers up to a count",
          "[vss][vector_join][contender_log]")
{
  half_host_bytes host;
  settle_spares spares(host);
  CHECK(spares.take_pinned() == nullptr);
  int freed   = 0;
  auto buffer = [&] {
    return std::shared_ptr<void>(new int(1), [&](void* p) {
      delete static_cast<int*>(p);
      ++freed;
    });
  };
  auto a = buffer(), b = buffer();
  spares.give_pinned(a, 1);
  spares.give_pinned(b, 1);
  CHECK(a == nullptr);
  CHECK(b != nullptr);
  b.reset();
  CHECK(freed == 1);
  auto taken = spares.take_pinned();
  CHECK(taken != nullptr);
  spares.give_pinned(taken, 1);
  CHECK(spares.clear() == 0);
  CHECK(freed == 2);
}
