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

#include "utils/thread_start_fault.hpp"
#include "vss/table_rows.hpp"

#include <catch.hpp>
#include <duckdb.hpp>
#include <duckdb/common/vector/array_vector.hpp>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

using sirius::vss::table_rows;

class env_value {
 public:
  env_value(char const* name, std::string const& value) : _name(name)
  {
    if (auto const* v = std::getenv(name); v != nullptr) { _old = v; }
    ::setenv(name, value.c_str(), 1);
  }
  env_value(env_value const&)            = delete;
  env_value& operator=(env_value const&) = delete;
  ~env_value()
  {
    if (_old) {
      ::setenv(_name, _old->c_str(), 1);
    } else {
      ::unsetenv(_name);
    }
  }

 private:
  char const* _name;
  std::optional<std::string> _old;
};

float value_of(std::int64_t row, std::int64_t j) { return static_cast<float>(row * 1000 + j); }

/// A file laid out as DuckDB stores an uncompressed array column: blocks of kBlock bytes each led
/// by a kHeader-byte header, after kFileHeader bytes. Two row groups of rows of kDim values, cut
/// into segments of kSegment values (rows straddle segments), the segments' blocks in shuffled
/// order so file order differs from row order, each segment kLead bytes into its block.
struct stored_rows {
  static constexpr std::int64_t kDim          = 100;
  static constexpr std::size_t kBlock         = 8192;
  static constexpr std::size_t kHeader        = 8;
  static constexpr std::size_t kFileHeader    = 3 * 4096;
  static constexpr std::uint64_t kSegment     = 1777;
  static constexpr std::uint64_t kLead        = 40;
  static constexpr std::int64_t kGroupRows[2] = {3000, 2000};

  std::filesystem::path path;
  std::unique_ptr<table_rows> rows;
  std::int64_t total{0};

  stored_rows()
  {
    path = std::filesystem::temp_directory_path() /
           ("sirius_table_rows_" + std::to_string(::getpid()) + ".bin");
    struct pending {
      std::int64_t group;
      std::uint64_t start;
      std::uint64_t count;
    };
    std::vector<pending> segs;
    for (int g = 0; g < 2; ++g) {
      auto const values = static_cast<std::uint64_t>(kGroupRows[g] * kDim);
      for (std::uint64_t at = 0; at < values; at += kSegment) {
        segs.push_back({g, at, std::min(kSegment, values - at)});
      }
    }
    std::vector<std::int64_t> block(segs.size());
    std::iota(block.begin(), block.end(), 0);
    std::shuffle(block.begin(), block.end(), std::mt19937{17});
    std::vector<char> file(kFileHeader + segs.size() * kBlock, 0);
    std::vector<std::vector<table_rows::segment>> groups(2);
    for (std::size_t i = 0; i < segs.size(); ++i) {
      auto const& s    = segs[i];
      auto const first = s.group == 0 ? std::int64_t{0} : kGroupRows[0];
      auto* out =
        reinterpret_cast<float*>(file.data() + kFileHeader + block[i] * kBlock + kHeader + kLead);
      for (std::uint64_t v = 0; v < s.count; ++v) {
        auto const at = s.start + v;
        out[v]        = value_of(first + static_cast<std::int64_t>(at) / kDim,
                          static_cast<std::int64_t>(at) % kDim);
      }
      table_rows::segment seg;
      seg.block_id     = block[i];
      seg.block_offset = kLead;
      seg.start        = s.start;
      seg.count        = s.count;
      groups[static_cast<std::size_t>(s.group)].push_back(seg);
    }
    std::ofstream(path, std::ios::binary)
      .write(file.data(), static_cast<std::streamsize>(file.size()));
    rows = std::make_unique<table_rows>(0, kDim, path.string(), kBlock, kHeader, kFileHeader);
    rows->add_row_group(0, kGroupRows[0], groups[0]);
    rows->add_row_group(kGroupRows[0], kGroupRows[1], groups[1]);
    total = kGroupRows[0] + kGroupRows[1];
  }
  stored_rows(stored_rows const&)            = delete;
  stored_rows& operator=(stored_rows const&) = delete;
  ~stored_rows() { std::filesystem::remove(path); }

  /// Rows that differ from what was stored at their positions.
  [[nodiscard]] std::int64_t wrong(std::vector<std::int64_t> const& ids,
                                   std::vector<float> const& got) const
  {
    std::int64_t bad = 0;
    for (std::size_t i = 0; i < ids.size(); ++i) {
      for (std::int64_t j = 0; j < kDim; ++j) {
        if (got[i * kDim + static_cast<std::size_t>(j)] != value_of(ids[i], j)) {
          ++bad;
          break;
        }
      }
    }
    return bad;
  }
};

}  // namespace

TEST_CASE("table rows read in merged spans come back as stored, in the order asked",
          "[vss][table_rows]")
{
  stored_rows t;
  std::mt19937_64 rng{5};
  // Dense and sparse sets of positions, unsorted, with repeats, across both row groups.
  for (auto const want : {std::int64_t{4000}, std::int64_t{60}}) {
    std::vector<std::int64_t> ids(static_cast<std::size_t>(want));
    for (auto& id : ids) {
      id = static_cast<std::int64_t>(rng() % static_cast<std::uint64_t>(t.total));
    }
    ids.push_back(ids.front());
    ids.push_back(t.total - 1);
    ids.push_back(0);
    for (auto const& [gap, span] : std::vector<std::pair<char const*, char const*>>{
           {"16", "1024"}, {"0", "4"}, {"1024", "65536"}, {"1", "8"}}) {
      env_value g{"SIRIUS_VSS_TABLE_READ_GAP_KB", gap};
      env_value s{"SIRIUS_VSS_TABLE_READ_SPAN_KB", span};
      INFO("rows " << ids.size() << ", gap " << gap << " KiB, span " << span << " KiB");
      std::vector<float> got(ids.size() * stored_rows::kDim, -1.f);
      auto const reads_before = t.rows->file_reads();
      t.rows->read(ids, got.data());
      CHECK(t.wrong(ids, got) == 0);
      auto const reads = t.rows->file_reads() - reads_before;
      if (std::string{gap} == "1024") {
        // The whole file is one span of under 64 MiB: one read.
        CHECK(reads == 1);
      }
      if (std::string{gap} == "0" && want > 1000) {
        // Only touching pieces share a read, of at most 4 KiB.
        std::vector<std::int64_t> distinct = ids;
        std::sort(distinct.begin(), distinct.end());
        distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
        CHECK(reads * 4096 >= distinct.size() * stored_rows::kDim * sizeof(float));
      }
      if (std::string{gap} == "16" && want > 1000) {
        // Rows 4 KiB apart on average: neighbours share reads.
        CHECK(reads * 4 < ids.size());
      }
    }
  }
  SECTION("a row outside the recorded row groups fails the read")
  {
    std::vector<std::int64_t> ids{1, t.total};
    std::vector<float> got(ids.size() * stored_rows::kDim);
    CHECK_THROWS(t.rows->read(ids, got.data()));
  }
}

TEST_CASE("table rows read by several threads at once come back as stored", "[vss][table_rows]")
{
  stored_rows t;
  constexpr int kCallers = 6;
  constexpr int kCalls   = 25;
  std::vector<std::int64_t> wrong(kCallers, 0), rows(kCallers, 0), failed(kCallers, 0);
  std::vector<std::thread> callers;
  for (int c = 0; c < kCallers; ++c) {
    callers.emplace_back([&, c] {
      std::mt19937_64 rng{static_cast<std::uint64_t>(100 + c)};
      for (int i = 0; i < kCalls; ++i) {
        // Calls of one row to thousands, and now and then one that fails.
        auto const want = std::size_t{1} << (rng() % 13);
        std::vector<std::int64_t> ids(want);
        for (auto& id : ids) {
          id = static_cast<std::int64_t>(rng() % static_cast<std::uint64_t>(t.total));
        }
        std::vector<float> got(ids.size() * stored_rows::kDim, -1.f);
        if (i % 7 == 3) {
          ids.back() = t.total;
          try {
            t.rows->read(ids, got.data());
          } catch (std::exception const&) {
            ++failed[static_cast<std::size_t>(c)];
          }
          continue;
        }
        t.rows->read(ids, got.data());
        wrong[static_cast<std::size_t>(c)] += t.wrong(ids, got);
        rows[static_cast<std::size_t>(c)] += static_cast<std::int64_t>(ids.size());
      }
    });
  }
  for (auto& c : callers) {
    c.join();
  }
  for (int c = 0; c < kCallers; ++c) {
    INFO("caller " << c);
    CHECK(wrong[static_cast<std::size_t>(c)] == 0);
    CHECK(rows[static_cast<std::size_t>(c)] > 0);
    CHECK(failed[static_cast<std::size_t>(c)] == (kCalls + 3) / 7);
  }
  // The table still reads after the failed calls.
  std::vector<std::int64_t> ids{0, t.total - 1, 7};
  std::vector<float> got(ids.size() * stored_rows::kDim, -1.f);
  t.rows->read(ids, got.data());
  CHECK(t.wrong(ids, got) == 0);
}

TEST_CASE("a table read that cannot open its file throws, and a later one reads",
          "[vss][table_rows]")
{
  stored_rows t;
  auto const away = t.path.string() + ".away";
  std::vector<std::int64_t> ids{0, 4321, t.total - 1, 17};
  std::vector<float> got(ids.size() * stored_rows::kDim, -1.f);
  std::filesystem::rename(t.path, away);
  CHECK_THROWS(t.rows->read(ids, got.data()));
  std::filesystem::rename(away, t.path);
  t.rows->read(ids, got.data());
  CHECK(t.wrong(ids, got) == 0);
}

TEST_CASE("table rows of an ALPRD column come back as DuckDB returns them", "[vss][table_rows]")
{
  constexpr std::int64_t kDim  = 48;
  constexpr std::int64_t kRows = 125000;
  auto const path              = std::filesystem::temp_directory_path() /
                    ("sirius_table_rows_alprd_" + std::to_string(::getpid()) + ".duckdb");
  std::filesystem::remove(path);
  std::vector<float> truth(static_cast<std::size_t>(kRows * kDim));
  std::map<std::int64_t, std::uint64_t> group_rows;
  std::map<std::int64_t, std::vector<table_rows::segment>> group_segments;
  {
    duckdb::DuckDB db(path.string());
    duckdb::Connection con(db);
    auto const run = [&](std::string const& sql) {
      auto r = con.Query(sql);
      INFO(sql << ": " << (r->HasError() ? r->GetError() : "ok"));
      REQUIRE_FALSE(r->HasError());
      return r;
    };
    run("SET force_compression = 'alprd';");
    run("CREATE TABLE t AS SELECT range AS id, list_transform(range(" + std::to_string(kDim) +
        "), lambda j: (sin(range * 0.37 + j * 1.3) * 1000.0)::FLOAT)::FLOAT[" +
        std::to_string(kDim) + "] AS vec FROM range(" + std::to_string(kRows) + ");");
    run("CHECKPOINT;");
    auto rows = run(
      "SELECT row_group_id, sum(count) FROM pragma_storage_info('t') WHERE column_name = 'id' "
      "AND segment_type = 'BIGINT' GROUP BY 1 ORDER BY 1;");
    for (std::size_t i = 0; i < rows->RowCount(); ++i) {
      group_rows[rows->Collection().GetValue(0, i).GetValue<std::int64_t>()] =
        rows->Collection().GetValue(1, i).GetValue<std::uint64_t>();
    }
    auto segs = run(
      "SELECT row_group_id, start, count, lower(compression), block_id, block_offset, "
      "additional_block_ids::VARCHAR FROM pragma_storage_info('t') WHERE column_name = 'vec' AND "
      "segment_type = 'FLOAT' ORDER BY row_group_id, start;");
    for (std::size_t i = 0; i < segs->RowCount(); ++i) {
      REQUIRE(segs->Collection().GetValue(3, i).ToString() == "alprd");
      REQUIRE(segs->Collection().GetValue(6, i).ToString() == "[]");
      table_rows::segment seg;
      seg.start        = segs->Collection().GetValue(1, i).GetValue<std::uint64_t>();
      seg.count        = segs->Collection().GetValue(2, i).GetValue<std::uint64_t>();
      seg.block_id     = segs->Collection().GetValue(4, i).GetValue<std::int64_t>();
      seg.block_offset = segs->Collection().GetValue(5, i).GetValue<std::uint64_t>();
      seg.kind         = table_rows::codec::alprd;
      group_segments[segs->Collection().GetValue(0, i).GetValue<std::int64_t>()].push_back(seg);
    }
    auto result = con.Query("SELECT vec FROM t ORDER BY rowid;");
    REQUIRE_FALSE(result->HasError());
    std::size_t at = 0;
    for (auto chunk = result->Fetch(); chunk && chunk->size() > 0; chunk = result->Fetch()) {
      chunk->data[0].Flatten(chunk->size());
      auto& child = duckdb::ArrayVector::GetEntry(chunk->data[0]);
      std::memcpy(truth.data() + at * kDim,
                  duckdb::FlatVector::GetData<float>(child),
                  chunk->size() * kDim * sizeof(float));
      at += chunk->size();
    }
    REQUIRE(at == static_cast<std::size_t>(kRows));
  }
  REQUIRE(group_rows.size() >= 2);
  table_rows rows(1, kDim, path.string(), 262144, 8, 3 * 4096);
  std::uint64_t first = 0;
  for (auto const& [group, n] : group_rows) {
    rows.add_row_group(first, n, group_segments[group]);
    first += n;
  }
  REQUIRE(first == static_cast<std::uint64_t>(kRows));

  std::mt19937_64 rng{11};
  for (auto const want : {std::int64_t{300}, std::int64_t{40000}}) {
    std::vector<std::int64_t> ids(static_cast<std::size_t>(want));
    for (auto& id : ids) {
      id = static_cast<std::int64_t>(rng() % static_cast<std::uint64_t>(kRows));
    }
    ids.push_back(0);
    ids.push_back(kRows - 1);
    ids.push_back(static_cast<std::int64_t>(group_rows.begin()->second));
    ids.push_back(ids.front());
    for (auto const& [gap, span] : std::vector<std::pair<char const*, char const*>>{
           {"16", "1024"}, {"0", "4"}, {"1024", "65536"}}) {
      env_value g{"SIRIUS_VSS_TABLE_READ_GAP_KB", gap};
      env_value s{"SIRIUS_VSS_TABLE_READ_SPAN_KB", span};
      INFO("rows " << ids.size() << ", gap " << gap << " KiB, span " << span << " KiB");
      std::vector<float> got(ids.size() * kDim, -1.f);
      rows.read(ids, got.data());
      std::int64_t wrong = 0;
      for (std::size_t i = 0; i < ids.size(); ++i) {
        wrong += std::memcmp(got.data() + i * kDim,
                             truth.data() + static_cast<std::size_t>(ids[i]) * kDim,
                             kDim * sizeof(float)) != 0;
      }
      CHECK(wrong == 0);
    }
  }
  // Every layout cached drops the ones before it, which a call's earlier pieces still decode with.
  table_rows capped(1, kDim, path.string(), 262144, 8, 3 * 4096);
  first = 0;
  for (auto const& [group, n] : group_rows) {
    capped.add_row_group(first, n, group_segments[group]);
    first += n;
  }
  capped.set_layout_cap(0);
  for (auto const want : {std::int64_t{300}, std::int64_t{40000}}) {
    std::vector<std::int64_t> ids(static_cast<std::size_t>(want));
    for (auto& id : ids) {
      id = static_cast<std::int64_t>(rng() % static_cast<std::uint64_t>(kRows));
    }
    INFO("layout cache cap 0, rows " << ids.size());
    std::vector<float> got(ids.size() * kDim, -1.f);
    capped.read(ids, got.data());
    std::int64_t wrong = 0;
    for (std::size_t i = 0; i < ids.size(); ++i) {
      wrong += std::memcmp(got.data() + i * kDim,
                           truth.data() + static_cast<std::size_t>(ids[i]) * kDim,
                           kDim * sizeof(float)) != 0;
    }
    CHECK(wrong == 0);
    CHECK(capped.stats().find(" 0 clears") == std::string::npos);
  }
  std::filesystem::remove(path);
}

TEST_CASE("table rows are read with as many threads as can be started", "[vss][table_rows]")
{
  // 5,000 rows ask for a thread per 64 of them.
  for (std::size_t const started : {std::size_t{0}, std::size_t{2}}) {
    INFO(started << " threads can be started");
    stored_rows t;
    std::vector<std::int64_t> ids(static_cast<std::size_t>(t.total));
    std::iota(ids.rbegin(), ids.rend(), 0);
    std::vector<float> got(ids.size() * stored_rows::kDim, -1.f);
    sirius::test::scoped_thread_start_fault const fault(started);
    t.rows->read(ids, got.data());
    CHECK(fault.refused() > 0);
    CHECK(t.wrong(ids, got) == 0);
    // Again, with the threads the first read left.
    std::fill(got.begin(), got.end(), -1.f);
    t.rows->read(ids, got.data());
    CHECK(t.wrong(ids, got) == 0);
  }
}
