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

#include "vss/fp32_row_reader.hpp"
#include "vss/sirius_physical_vector_join_stream.hpp"
#include "vss/table_rows.hpp"

#include <cudf/utilities/memory_resource.hpp>

#include <catch.hpp>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace {

using sirius::op::vector_chunk_source;
using sirius::vss::fp32_row_reader;
using sirius::vss::table_rows;

constexpr std::size_t dim = 3;

/// The value at component @p c of row @p row of chunk @p chunk of source @p tag.
float value_of(int tag, std::size_t chunk, std::int64_t row, std::size_t c)
{
  return static_cast<float>(tag * 1000000 + static_cast<int>(chunk) * 10000 + row * 10 +
                            static_cast<std::int64_t>(c));
}

/// Chunks of known rows whose single rows read as value_of(); records the reads it was asked for.
class stub_source : public vector_chunk_source {
 public:
  stub_source(int tag, std::vector<std::size_t> rows) : _tag(tag), _rows(std::move(rows)) {}
  [[nodiscard]] std::size_t num_chunks() const override { return _rows.size(); }
  sirius::op::staged_vector_chunk stage(std::size_t,
                                        ::cucascade::memory::memory_space&,
                                        ::cuda::stream_ref) override
  {
    throw std::logic_error("not staged in this test");
  }
  [[nodiscard]] bool is_streaming() const override { return false; }
  [[nodiscard]] std::size_t chunk_rows(std::size_t i) const override { return _rows[i]; }
  [[nodiscard]] std::size_t chunk_bytes(std::size_t i) const override
  {
    return _rows[i] * dim * sizeof(float);
  }
  double read_rows(std::size_t column,
                   std::vector<chunk_row> const& rows,
                   float* out,
                   rmm::cuda_stream_view,
                   rmm::device_async_resource_ref) override
  {
    columns.push_back(column);
    calls.push_back(rows);
    for (std::size_t i = 0; i < rows.size(); ++i) {
      REQUIRE(rows[i].chunk < _rows.size());
      REQUIRE(rows[i].row >= 0);
      REQUIRE(static_cast<std::size_t>(rows[i].row) < _rows[rows[i].chunk]);
      for (std::size_t c = 0; c < dim; ++c) {
        out[i * dim + c] = value_of(_tag, rows[i].chunk, rows[i].row, c);
      }
    }
    return 0.5;
  }
  std::vector<std::size_t> columns;
  std::vector<std::vector<chunk_row>> calls;

 private:
  int _tag;
  std::vector<std::size_t> _rows;
};

/// A stored table whose row r reads as value_of(9, 0, r); records the row ids it was asked for.
struct stub_table {
  std::vector<std::vector<std::int64_t>> calls;
  fp32_row_reader::table_read reader()
  {
    return [this](std::vector<std::int64_t> const& rowids, float* out) {
      calls.push_back(rowids);
      for (std::size_t i = 0; i < rowids.size(); ++i) {
        for (std::size_t c = 0; c < dim; ++c) {
          out[i * dim + c] = value_of(9, 0, rowids[i], c);
        }
      }
      return 0.25;
    };
  }
};

std::vector<float> row_values(int tag, std::size_t chunk, std::int64_t row)
{
  std::vector<float> out(dim);
  for (std::size_t c = 0; c < dim; ++c) {
    out[c] = value_of(tag, chunk, row, c);
  }
  return out;
}

std::vector<float> row_of(std::vector<float> const& rows, std::size_t i)
{
  return {rows.begin() + static_cast<std::ptrdiff_t>(i * dim),
          rows.begin() + static_cast<std::ptrdiff_t>((i + 1) * dim)};
}

std::int64_t side_place(std::int64_t number, std::int64_t row) { return (number << 32) | row; }

}  // namespace

TEST_CASE("fp32_row_reader reads corpus rows from the corpus batches' FP32 column",
          "[vss][vector_join][fp32_row_reader]")
{
  stub_source corpus(1, {4, 3, 5});
  std::vector<std::int64_t> const chunk_base{0, 4, 7};
  fp32_row_reader::sources from;
  from.dim            = dim;
  from.corpus         = &corpus;
  from.corpus_column  = 2;
  from.chunk_row_base = &chunk_base;
  fp32_row_reader const reader{from};
  CHECK(reader.place(6) == 6);
  CHECK_FALSE(reader.in_table(6));
  std::vector<std::int64_t> const ids{11, 0, 5, 3, 7};
  std::vector<float> out(ids.size() * dim);
  auto const times = reader.read(ids, out.data(), {}, cudf::get_current_device_resource_ref());
  CHECK(times.seconds == 0.5);
  CHECK(times.table_rows == 0);
  CHECK(row_of(out, 0) == row_values(1, 2, 4));
  CHECK(row_of(out, 1) == row_values(1, 0, 0));
  CHECK(row_of(out, 2) == row_values(1, 1, 1));
  CHECK(row_of(out, 3) == row_values(1, 0, 3));
  CHECK(row_of(out, 4) == row_values(1, 2, 0));
  // One read, in corpus row order, of the FP32 column.
  REQUIRE(corpus.calls.size() == 1);
  CHECK(corpus.columns.front() == 2);
  std::vector<std::int64_t> read_rows;
  for (auto const& r : corpus.calls.front()) {
    read_rows.push_back(chunk_base[r.chunk] + r.row);
  }
  CHECK(std::is_sorted(read_rows.begin(), read_rows.end()));
}

TEST_CASE("fp32_row_reader reads rows kept beside the corpus from the side batches and the table",
          "[vss][vector_join][fp32_row_reader]")
{
  stub_source side(2, {6, 6});
  stub_table table;
  // Side batch numbers 0 and 2 are chunks 1 and 0 of the side source; number 1 was never stored.
  std::vector<std::int32_t> const side_chunk{1, -1, 0};
  std::vector<std::int64_t> const row_place{side_place(2, 5),
                                            table_rows::locator(40),
                                            side_place(0, 1),
                                            table_rows::locator(3),
                                            side_place(2, 0),
                                            side_place(1, 0)};
  std::vector<std::int64_t> const chunk_base{0, 6};
  fp32_row_reader::sources from;
  from.dim            = dim;
  from.row_place      = &row_place;
  from.table          = table.reader();
  from.side           = &side;
  from.side_chunk     = &side_chunk;
  from.chunk_row_base = &chunk_base;
  fp32_row_reader const reader{from};
  CHECK(reader.place(1) == table_rows::locator(40));
  CHECK(reader.in_table(reader.place(1)));
  CHECK_FALSE(reader.in_table(reader.place(0)));
  auto const mr = cudf::get_current_device_resource_ref();

  SECTION("in any order")
  {
    std::vector<std::int64_t> const ids{0, 1, 2, 3, 4};
    std::vector<float> out(ids.size() * dim);
    auto const times = reader.read(ids, out.data(), {}, mr);
    CHECK(times.table_rows == 2);
    CHECK(times.table_seconds == 0.25);
    CHECK(times.seconds == 0.75);
    CHECK(row_of(out, 0) == row_values(2, 0, 5));
    CHECK(row_of(out, 1) == row_values(9, 0, 40));
    CHECK(row_of(out, 2) == row_values(2, 1, 1));
    CHECK(row_of(out, 3) == row_values(9, 0, 3));
    CHECK(row_of(out, 4) == row_values(2, 0, 0));
    // The table's rows in row id order, the side's in place order, each in one read.
    REQUIRE(table.calls.size() == 1);
    CHECK(table.calls.front() == std::vector<std::int64_t>{3, 40});
    REQUIRE(side.calls.size() == 1);
    CHECK(side.columns.front() == 0);
    REQUIRE(side.calls.front().size() == 3);
    CHECK(side.calls.front()[0].chunk == 1);
    CHECK(side.calls.front()[1].chunk == 0);
    CHECK(side.calls.front()[1].row == 0);
    CHECK(side.calls.front()[2].row == 5);
  }
  SECTION("already in place order")
  {
    std::vector<std::int64_t> const ids{3, 1, 2, 4, 0};
    std::vector<float> out(ids.size() * dim);
    auto const times = reader.read(ids, out.data(), {}, mr);
    CHECK(times.table_rows == 2);
    CHECK(row_of(out, 0) == row_values(9, 0, 3));
    CHECK(row_of(out, 1) == row_values(9, 0, 40));
    CHECK(row_of(out, 2) == row_values(2, 1, 1));
    CHECK(row_of(out, 3) == row_values(2, 0, 0));
    CHECK(row_of(out, 4) == row_values(2, 0, 5));
  }
  SECTION("planned, then read by part")
  {
    // In place order: the table's rows, then the side's.
    fp32_row_reader::read_plan plan;
    for (std::int64_t const id : {3, 1, 2, 4, 0}) {
      reader.add(plan, id);
    }
    CHECK(plan.rows() == 5);
    CHECK(plan.table_rowids == std::vector<std::int64_t>{3, 40});
    REQUIRE(plan.refs.size() == 3);
    CHECK(plan.refs[0].chunk == 1);
    CHECK(plan.refs[0].row == 1);
    CHECK(plan.refs[2].row == 5);
    std::vector<float> out(plan.rows() * dim);
    CHECK(reader.read_table(plan, out.data()) == 0.25);
    CHECK(reader.read_batches(plan, out.data() + 2 * dim, {}, mr) == 0.5);
    CHECK(row_of(out, 0) == row_values(9, 0, 3));
    CHECK(row_of(out, 1) == row_values(9, 0, 40));
    CHECK(row_of(out, 2) == row_values(2, 1, 1));
    CHECK(row_of(out, 4) == row_values(2, 0, 5));
    // A table row after a side row is out of place order.
    fp32_row_reader::read_plan out_of_order;
    reader.add(out_of_order, 0);
    CHECK_THROWS_AS(reader.add(out_of_order, 1), std::logic_error);
    plan.clear();
    CHECK(plan.rows() == 0);
  }
  SECTION("a whole corpus chunk")
  {
    std::vector<float> out(4 * dim);
    stub_source corpus(1, {2, 4});
    auto with_corpus   = from;
    with_corpus.corpus = &corpus;
    std::vector<std::int64_t> const base{0, 1};
    with_corpus.chunk_row_base = &base;
    fp32_row_reader{with_corpus}.read_chunk(1, 4, out.data(), {}, mr);
    CHECK(row_of(out, 0) == row_values(9, 0, 40));
    CHECK(row_of(out, 1) == row_values(2, 1, 1));
    CHECK(row_of(out, 2) == row_values(9, 0, 3));
    CHECK(row_of(out, 3) == row_values(2, 0, 0));
    CHECK(corpus.calls.empty());
  }
  SECTION("a side batch never stored")
  {
    std::vector<std::int64_t> const ids{5};
    std::vector<float> out(dim);
    CHECK_THROWS_WITH(reader.read(ids, out.data(), {}, mr),
                      Catch::Matchers::ContainsSubstring("corpus row 5 points at a batch of FP32 "
                                                         "rows that was never stored"));
  }
  SECTION("no side batches")
  {
    auto without = from;
    without.side = nullptr;
    std::vector<std::int64_t> const ids{0};
    std::vector<float> out(dim);
    CHECK_THROWS_AS(fp32_row_reader{without}.read(ids, out.data(), {}, mr), std::logic_error);
  }
  SECTION("no table")
  {
    auto without  = from;
    without.table = nullptr;
    CHECK_FALSE(fp32_row_reader{without}.in_table(table_rows::locator(3)));
  }
}

TEST_CASE("fp32_row_reader reads a whole chunk only where rows have places",
          "[vss][vector_join][fp32_row_reader]")
{
  stub_source corpus(1, {4});
  std::vector<std::int64_t> const chunk_base{0};
  fp32_row_reader::sources from;
  from.dim            = dim;
  from.corpus         = &corpus;
  from.corpus_column  = 1;
  from.chunk_row_base = &chunk_base;
  std::vector<float> out(4 * dim);
  auto const mr = cudf::get_current_device_resource_ref();
  CHECK_THROWS_AS(fp32_row_reader{from}.read_chunk(0, 4, out.data(), {}, mr), std::logic_error);
  std::vector<std::int64_t> const too_few{side_place(0, 0)};
  from.row_place = &too_few;
  CHECK_THROWS_AS(fp32_row_reader{from}.read_chunk(0, 4, out.data(), {}, mr), std::logic_error);
}
