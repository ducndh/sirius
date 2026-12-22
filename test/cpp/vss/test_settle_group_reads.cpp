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
#include "op/vector_join_pair_settler.hpp"
#include "operator/operator_test_utils.hpp"
#include "vss/fp32_row_reader.hpp"
#include "vss/table_rows.hpp"

#include <catch.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/numa_region_pinned_host_allocator.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <vector>

namespace {

using sirius::op::settle_group_reads;
using sirius::op::settle_row_cache;
using sirius::op::staging_rows;
using sirius::vss::fp32_row_reader;
using sirius::vss::table_rows;

constexpr std::size_t dim = 2;

/// A reader of rows 0..n-1, all read from the table, whose read of a row writes its row id.
struct table_only {
  std::vector<std::int64_t> place;
  std::atomic<int> reads{0};
  std::atomic<bool> slow{false};
  std::atomic<bool> fail{false};
  fp32_row_reader reader;

  explicit table_only(std::int64_t n) : place(static_cast<std::size_t>(n)), reader(sources())
  {
    for (std::int64_t i = 0; i < n; ++i) {
      place[static_cast<std::size_t>(i)] = table_rows::locator(i);
    }
  }
  fp32_row_reader::sources sources()
  {
    fp32_row_reader::sources from;
    from.dim       = dim;
    from.row_place = &place;
    from.table     = [this](std::vector<std::int64_t> const& rowids, float* out) {
      if (slow) { std::this_thread::sleep_for(std::chrono::milliseconds(200)); }
      if (fail) { throw std::runtime_error("table read failed"); }
      for (std::size_t i = 0; i < rowids.size(); ++i) {
        out[i * dim]     = static_cast<float>(rowids[i]);
        out[i * dim + 1] = -static_cast<float>(rowids[i]);
      }
      ++reads;
      return 0.5;
    };
    return from;
  }
};

void make(settle_group_reads& reads,
          fp32_row_reader const& reader,
          std::size_t i,
          std::int64_t first)
{
  auto& gr = reads.remake(i);
  gr.at    = static_cast<std::size_t>(first);
  gr.g     = 3;
  for (std::int64_t id = first; id < first + 3; ++id) {
    reader.add(gr.plan, id);
  }
  gr.rows->resize(gr.plan.rows() * dim);
}

}  // namespace

TEST_CASE("settle_group_reads reads a group ahead into its second buffer and gives it back",
          "[vss][vector_join][pair_settler]")
{
  table_only rows(8);
  std::vector<float> first_pinned(3 * dim), ahead_pinned(3 * dim);
  staging_rows first(first_pinned.data(), first_pinned.size());
  // The second buffer is the caller's memory: its deleter only notes that it was let go.
  std::shared_ptr<void> ahead(ahead_pinned.data(), [](void*) {});
  std::vector<std::shared_ptr<void>> given;

  SECTION("read ahead, then in turn")
  {
    {
      settle_group_reads reads(
        rows.reader, first, ahead, ahead_pinned.size(), [&](std::shared_ptr<void> b) {
          given.push_back(std::move(b));
        });
      REQUIRE(reads.reads_ahead());
      make(reads, rows.reader, 0, 0);
      make(reads, rows.reader, 1, 3);
      CHECK(reads.at(0).rows->data() == first_pinned.data());
      CHECK(reads.at(1).rows->data() == ahead_pinned.data());
      double waited = 0;
      CHECK(reads.table_rows(0, waited) == 0.5);
      CHECK(waited == 0);
      rows.slow = true;
      reads.read_table_ahead(1);
      CHECK(reads.table_rows(1, waited) == 0.5);
      CHECK(waited > 0.05);
      CHECK(ahead_pinned[0] == 3);
      CHECK(ahead_pinned[5] == -5);
      CHECK(first_pinned[2] == 1);
      CHECK(given.empty());
    }
    REQUIRE(given.size() == 1);
    CHECK(given.front().get() == ahead_pinned.data());
  }
  SECTION("a read still running when the settle ends is waited for before the buffer goes back")
  {
    {
      settle_group_reads reads(
        rows.reader, first, ahead, ahead_pinned.size(), [&](std::shared_ptr<void> b) {
          // The read ahead has written its rows by now.
          CHECK(rows.reads == 1);
          given.push_back(std::move(b));
        });
      make(reads, rows.reader, 1, 3);
      rows.slow = true;
      reads.read_table_ahead(1);
    }
    CHECK(rows.reads == 1);
    CHECK(given.size() == 1);
  }
  SECTION("a group made again waits for its read first")
  {
    settle_group_reads reads(
      rows.reader, first, ahead, ahead_pinned.size(), [&](std::shared_ptr<void> b) {
        given.push_back(std::move(b));
      });
    make(reads, rows.reader, 1, 3);
    rows.slow = true;
    reads.read_table_ahead(1);
    reads.forget(1);
    CHECK(rows.reads == 1);
    CHECK(reads.at(1).rows == nullptr);
    make(reads, rows.reader, 1, 5);
    CHECK(reads.at(1).plan.table_rowids == std::vector<std::int64_t>{5, 6, 7});
  }
  SECTION("a failed read ahead reaches the settle")
  {
    settle_group_reads reads(
      rows.reader, first, ahead, ahead_pinned.size(), [&](std::shared_ptr<void> b) {
        given.push_back(std::move(b));
      });
    make(reads, rows.reader, 1, 3);
    rows.fail = true;
    reads.read_table_ahead(1);
    double waited = 0;
    CHECK_THROWS_WITH(reads.table_rows(1, waited), "table read failed");
  }
  SECTION("no second buffer")
  {
    {
      settle_group_reads reads(
        rows.reader, first, nullptr, ahead_pinned.size(), [&](std::shared_ptr<void> b) {
          given.push_back(std::move(b));
        });
      CHECK_FALSE(reads.reads_ahead());
      make(reads, rows.reader, 1, 0);
      // Without pinned memory a group's rows go to a vector of their own.
      CHECK(reads.at(1).rows->data() != nullptr);
      CHECK(reads.at(1).rows->data() != ahead_pinned.data());
      double waited = 0;
      CHECK(reads.table_rows(1, waited) == 0.5);
    }
    CHECK(given.empty());
  }
}

namespace {

/// Sets an environment variable for one scope.
struct env_switch {
  char const* name;
  env_switch(char const* n, char const* value) : name(n) { ::setenv(name, value, 1); }
  ~env_switch() { ::unsetenv(name); }
};

}  // namespace

TEST_CASE("a reader whose thread cannot be made takes no ticket and counts no read",
          "[vss][vector_join][pair_settler]")
{
  sirius::op::vector_join_account account;
  std::atomic<int> ran{0};
  {
    sirius::op::chunk_read_ahead reader;
    reader.report_to(&account);
    {
      env_switch const fails("SIRIUS_VSS_TEST_READER_THREAD_FAILS", "1");
      CHECK_THROWS_AS(reader.start([&] { ++ran; }), std::system_error);
    }
    // Nothing was queued: waiting for every read queued returns at once.
    reader.wait();
    CHECK(ran == 0);
    // The next read takes the first ticket.
    auto const ticket = reader.start([&] { ++ran; });
    CHECK(ticket == 1);
    reader.wait(ticket);
    CHECK(ran == 1);
  }
  CHECK(account.reader_reads == 1);
}

TEST_CASE("a settle off the walk that cannot start leaves none running",
          "[vss][vector_join][pair_settler]")
{
  sirius::op::off_walk_settler settler;
  bool ran = false;
  {
    env_switch const fails("SIRIUS_VSS_TEST_READER_THREAD_FAILS", "1");
    CHECK_THROWS_AS(settler.start([&] { ran = true; }), std::system_error);
  }
  CHECK_FALSE(settler.wait());
  settler.start([&] { ran = true; });
  CHECK(settler.wait());
  CHECK(ran);
}

TEST_CASE("a settle row cache keeps rows up to its cap and finds each as it was kept",
          "[vss][vector_join][pair_settler]")
{
  constexpr std::size_t width = 4;
  constexpr std::size_t block = 1024;
  cucascade::memory::numa_region_pinned_host_memory_resource upstream(0);
  cucascade::memory::fixed_size_host_memory_resource pool(
    0, upstream, block * 64, block * 64, block, 16, 1);
  auto const row_of = [](std::int64_t id) {
    std::vector<float> row(width);
    for (std::size_t d = 0; d < width; ++d) {
      row[d] = static_cast<float>(id) + 0.25f * static_cast<float>(d);
    }
    return row;
  };
  // The cap holds the rows and their index, 72 bytes a row at most and 18 KiB at the least.
  constexpr std::size_t cap = 18432 + 40 * block;

  SECTION("rows past the cap are not kept, and those kept stay as they were")
  {
    settle_row_cache cache(&pool, width, cap);
    auto const room = cache.room_rows();
    REQUIRE(room > 0);
    CHECK(room * (width * sizeof(float) + 72) + 18432 <= cap);
    // Ids far apart and out of order, each kept twice: the second keep changes nothing.
    std::vector<std::int64_t> ids;
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(2 * room); ++i) {
      ids.push_back((i * 7919) % static_cast<std::int64_t>(2 * room) * 1000003);
    }
    for (auto const id : ids) {
      cache.keep(id, row_of(id).data());
      cache.keep(id, row_of(id + 1).data());
    }
    CHECK(cache.rows_held() == room);
    CHECK(cache.room_rows() == 0);
    CHECK(cache.bytes_held() <= cap);
    for (std::size_t i = 0; i < ids.size(); ++i) {
      auto const* kept = cache.find(ids[i]);
      if (i < room) {
        REQUIRE(kept != nullptr);
        CHECK(std::vector<float>(kept, kept + width) == row_of(ids[i]));
      } else {
        CHECK(kept == nullptr);
      }
    }
  }

  SECTION("a negative id is never kept or found")
  {
    settle_row_cache cache(&pool, width, cap);
    cache.keep(-1, row_of(1).data());
    CHECK(cache.rows_held() == 0);
    CHECK(cache.find(-1) == nullptr);
    cache.keep(3, row_of(3).data());
    CHECK(cache.find(-1) == nullptr);
    CHECK(cache.find(3) != nullptr);
  }

  SECTION("when the pool gives no block, rows already kept stay and no more are")
  {
    settle_row_cache cache(&pool, width, 18432 + 1024 * block);
    std::int64_t id = 0;
    for (; cache.room_rows() > 0 && id < 1000000; ++id) {
      cache.keep(id, row_of(id).data());
    }
    CHECK(cache.room_rows() == 0);
    CHECK(cache.bytes_held() <= 64 * block);
    REQUIRE(cache.rows_held() > 0);
    for (std::int64_t k = 0; k < static_cast<std::int64_t>(cache.rows_held()); ++k) {
      auto const* kept = cache.find(k);
      REQUIRE(kept != nullptr);
      CHECK(std::vector<float>(kept, kept + width) == row_of(k));
    }
    CHECK(cache.find(id) == nullptr);
  }

  SECTION("without a pool nothing is kept")
  {
    settle_row_cache cache(nullptr, width, cap);
    cache.keep(5, row_of(5).data());
    CHECK(cache.rows_held() == 0);
    CHECK(cache.find(5) == nullptr);
  }

  SECTION("rows kept together are kept as one at a time, the rows past the cap not")
  {
    settle_row_cache one(&pool, width, cap);
    settle_row_cache many(&pool, width, cap);
    auto const room = one.room_rows();
    REQUIRE(room > 2);
    // A repeat within the batch, a negative id, an id kept before, and more rows than fit.
    std::vector<std::int64_t> ids{11, -4, 11};
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(room + 5); ++i) {
      ids.push_back(1000 + 37 * i);
    }
    ids.push_back(1000);
    std::vector<float> rows;
    for (auto const id : ids) {
      auto const row = row_of(id == 11 && !rows.empty() ? 12 : id);
      rows.insert(rows.end(), row.begin(), row.end());
    }
    one.keep(1000, row_of(1000).data());
    many.keep(1000, row_of(1000).data());
    std::vector<float const*> kept(ids.size());
    many.keep_rows(ids.data(), rows.data(), ids.size(), kept.data());
    for (std::size_t i = 0; i < ids.size(); ++i) {
      auto const* single = one.keep(ids[i], rows.data() + i * width);
      CHECK((kept[i] == nullptr) == (single == nullptr));
      CHECK(kept[i] == many.find(ids[i]));
      if (kept[i] != nullptr) {
        CHECK(std::vector<float>(kept[i], kept[i] + width) ==
              std::vector<float>(single, single + width));
      }
    }
    CHECK(many.rows_held() == one.rows_held());
    CHECK(many.rows_held() == room);
    CHECK(kept[1] == nullptr);
    CHECK(kept[2] == kept[0]);
    CHECK(std::vector<float>(kept[0], kept[0] + width) == row_of(11));
  }
}

TEST_CASE("copy_rows and copy_rows_to put each row in its place, on threads past a few MB",
          "[vss][vector_join][pair_settler]")
{
  constexpr std::size_t width = 768;
  // 4,000 rows of 3 KiB: past the 4 MiB a thread copies, so the copies run on several threads.
  constexpr std::size_t n = 4000;
  std::vector<float> source(n * width);
  for (std::size_t i = 0; i < source.size(); ++i) {
    source[i] = static_cast<float>(i % 9973) + 0.5f * static_cast<float>(i / 9973);
  }
  std::vector<float const*> from(n);
  for (std::size_t r = 0; r < n; ++r) {
    from[r] = r % 5 == 3 ? nullptr : source.data() + ((r * 7) % n) * width;
  }
  std::vector<float> out(n * width, -1.f);
  sirius::op::copy_rows(from, width, out.data());
  for (std::size_t r = 0; r < n; ++r) {
    auto const* got = out.data() + r * width;
    if (from[r] == nullptr) {
      CHECK(std::all_of(got, got + width, [](float v) { return v == -1.f; }));
    } else {
      CHECK(std::equal(got, got + width, from[r]));
    }
  }
  std::vector<float> back(n * width, 0.f);
  std::vector<float const*> rows_from;
  std::vector<float*> rows_to;
  for (std::size_t r = 0; r < n; ++r) {
    rows_from.push_back(source.data() + r * width);
    rows_to.push_back(back.data() + ((r * 11) % n) * width);
  }
  sirius::op::copy_rows_to(rows_from, rows_to, width);
  for (std::size_t r = 0; r < n; ++r) {
    CHECK(std::equal(rows_to[r], rows_to[r] + width, rows_from[r]));
  }
}

TEST_CASE("a settle row cache grows its reservation up to its cap and keeps no more when refused",
          "[vss][vector_join][pair_settler]")
{
  auto manager = sirius::test::operator_utils::initialize_memory_manager();
  auto* host   = const_cast<cucascade::memory::memory_space*>(
    manager->get_memory_space(cucascade::memory::Tier::HOST, 0));
  REQUIRE(host != nullptr);
  auto* pool = host->get_memory_resource_as<cucascade::memory::fixed_size_host_memory_resource>();
  REQUIRE(pool != nullptr);
  constexpr std::size_t width = 256;
  auto const block            = pool->get_block_size();
  auto const cap              = 18432 + 24 * block;
  std::vector<float> row(width, 1.5f);
  std::size_t grows = 0;
  auto const grow   = [&](bool allow) {
    return [&grows, allow](cucascade::memory::reservation& r, std::size_t bytes) {
      ++grows;
      return allow && r.grow_by(bytes);
    };
  };

  SECTION("the reservation grows as rows come and never past the cap")
  {
    auto room = host->make_reservation_or_null(block);
    REQUIRE(room != nullptr);
    auto const* held = room.get();
    std::atomic<std::size_t> live{0};
    settle_row_cache cache(pool, width, cap, std::move(room), grow(true), &live);
    auto const fits = cache.room_rows();
    REQUIRE(fits > block / (width * sizeof(float)));
    for (std::size_t id = 0; id < 2 * fits; ++id) {
      row[0] = static_cast<float>(id);
      cache.keep(static_cast<std::int64_t>(id), row.data());
    }
    CHECK(grows > 0);
    CHECK(cache.rows_held() == fits);
    CHECK(held->size() <= cap);
    CHECK(held->size() >= cache.bytes_held());
    CHECK(live.load() == held->size());
    for (std::size_t id = 0; id < 2 * fits; ++id) {
      auto const* kept = cache.find(static_cast<std::int64_t>(id));
      CHECK((kept != nullptr) == (id < fits));
      if (kept != nullptr) { CHECK(kept[0] == static_cast<float>(id)); }
    }
  }

  SECTION("a refused growth keeps what fits in the first reservation and no more")
  {
    auto room = host->make_reservation_or_null(3 * block);
    REQUIRE(room != nullptr);
    settle_row_cache cache(pool, width, cap, std::move(room), grow(false));
    auto const ids = static_cast<std::int64_t>(3 * cap / (width * sizeof(float)));
    for (std::int64_t id = 0; id < ids; ++id) {
      cache.keep(id, row.data());
    }
    CHECK(grows > 0);
    CHECK(cache.rows_held() > 0);
    CHECK(cache.bytes_held() <= 3 * block);
    CHECK(cache.room_rows() == 0);
    CHECK(cache.find(0) != nullptr);
    CHECK(cache.find(ids - 1) == nullptr);
  }
}
