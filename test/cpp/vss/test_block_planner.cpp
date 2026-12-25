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

#include "cuda/vss/brute_force_search.hpp"
#include "op/vector_join_block_planner.hpp"
#include "vss/sirius_physical_vector_join_stream.hpp"

#include <catch.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

using sirius::op::block_planner;
using sirius::op::block_shape;
using sirius::op::probe_block;
using sirius::op::probe_piece;
using sirius::op::vector_chunk_source;
using sirius::vss::vector_join_mode;
using sirius::vss::vector_join_request;

/// Chunks of known rows that are never staged.
class sized_source : public vector_chunk_source {
 public:
  sized_source(std::vector<std::size_t> rows, std::size_t row_bytes, bool streaming = false)
    : _rows(std::move(rows)), _row_bytes(row_bytes), _streaming(streaming)
  {
  }
  [[nodiscard]] std::size_t num_chunks() const override { return _rows.size(); }
  sirius::op::staged_vector_chunk stage(std::size_t,
                                        ::cucascade::memory::memory_space&,
                                        ::cuda::stream_ref) override
  {
    throw std::logic_error("not staged in this test");
  }
  [[nodiscard]] bool is_streaming() const override { return _streaming; }
  [[nodiscard]] std::size_t chunk_rows(std::size_t i) const override { return _rows[i]; }
  [[nodiscard]] std::size_t chunk_bytes(std::size_t i) const override
  {
    return _rows[i] * _row_bytes;
  }

 private:
  std::vector<std::size_t> _rows;
  std::size_t _row_bytes;
  bool _streaming;
};

using piece = std::tuple<std::size_t, std::int64_t, std::int64_t>;

std::vector<piece> pieces_of(probe_block const& block)
{
  std::vector<piece> out;
  for (auto const& p : block.pieces) {
    out.emplace_back(p.chunk, p.begin, p.end);
  }
  return out;
}

std::vector<std::int64_t> rows_of(std::vector<probe_block> const& blocks)
{
  std::vector<std::int64_t> out;
  for (auto const& b : blocks) {
    out.push_back(b.rows);
  }
  return out;
}

block_shape over_probe(sized_source const& probe)
{
  block_shape shape;
  shape.probe    = &probe;
  shape.num_left = probe.num_chunks();
  return shape;
}

vector_join_request request_of(vector_join_mode mode, std::int64_t dim, std::int64_t k)
{
  vector_join_request r;
  r.mode     = mode;
  r.metric   = "l2";
  r.dim      = dim;
  r.k        = k;
  r.n_probes = 4;
  return r;
}

/// Sets an environment variable for its scope and restores it after.
class scoped_env {
 public:
  scoped_env(char const* name, char const* value) : _name(name)
  {
    if (auto const* old = std::getenv(name); old != nullptr) { _old = old; }
    ::setenv(name, value, 1);
  }
  ~scoped_env()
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

}  // namespace

TEST_CASE("block_planner cuts the probe into blocks of even size within the planned rows",
          "[vss][vector_join][block_planner]")
{
  auto const request = request_of(vector_join_mode::per_row_top_k, 16, 10);
  sized_source const probe({300, 300, 300, 100}, 64);
  block_planner const planner(request, over_probe(probe));

  SECTION("cut where the rows fall")
  {
    auto const blocks = planner.cut_probe(400, false);
    CHECK(rows_of(blocks) == std::vector<std::int64_t>{334, 334, 332});
    CHECK(pieces_of(blocks[0]) == std::vector<piece>{{0, 0, 300}, {1, 0, 34}});
    CHECK(pieces_of(blocks[1]) == std::vector<piece>{{1, 34, 300}, {2, 0, 68}});
    CHECK(pieces_of(blocks[2]) == std::vector<piece>{{2, 68, 300}, {3, 0, 100}});
  }
  SECTION("boundaries moved to chunk boundaries within the planned rows")
  {
    auto const blocks = planner.cut_probe(400, true);
    CHECK(rows_of(blocks) == std::vector<std::int64_t>{300, 300, 400});
    CHECK(pieces_of(blocks[0]) == std::vector<piece>{{0, 0, 300}});
    CHECK(pieces_of(blocks[1]) == std::vector<piece>{{1, 0, 300}});
    CHECK(pieces_of(blocks[2]) == std::vector<piece>{{2, 0, 300}, {3, 0, 100}});
  }
  SECTION("one block when it holds the whole probe")
  {
    auto const blocks = planner.cut_probe(5000, true);
    CHECK(rows_of(blocks) == std::vector<std::int64_t>{1000});
    CHECK(blocks[0].pieces.size() == 4);
  }
}

TEST_CASE("block_planner keeps a boundary off a chunk boundary that would overfill a block",
          "[vss][vector_join][block_planner]")
{
  auto const request = request_of(vector_join_mode::per_row_top_k, 16, 10);
  sized_source const probe({700, 300}, 64);
  block_planner const planner(request, over_probe(probe));
  auto const blocks = planner.cut_probe(600, true);
  CHECK(rows_of(blocks) == std::vector<std::int64_t>{500, 500});
  CHECK(pieces_of(blocks[0]) == std::vector<piece>{{0, 0, 500}});
  CHECK(pieces_of(blocks[1]) == std::vector<piece>{{0, 500, 700}, {1, 0, 300}});
}

TEST_CASE("block_planner halves a block, the first half rounded up",
          "[vss][vector_join][block_planner]")
{
  probe_block block;
  block.pieces             = {probe_piece{0, 0, 100}, probe_piece{1, 0, 51}};
  block.rows               = 151;
  block.ooms               = 2;
  auto const [first, rest] = block_planner::halve(block);
  CHECK(first.rows == 76);
  CHECK(rest.rows == 75);
  CHECK(pieces_of(first) == std::vector<piece>{{0, 0, 76}});
  CHECK(pieces_of(rest) == std::vector<piece>{{0, 76, 100}, {1, 0, 51}});
  CHECK(first.ooms == 0);

  probe_block even;
  even.pieces              = {probe_piece{0, 0, 10}, probe_piece{1, 0, 10}};
  even.rows                = 20;
  auto const [left, right] = block_planner::halve(even);
  CHECK(pieces_of(left) == std::vector<piece>{{0, 0, 10}});
  CHECK(pieces_of(right) == std::vector<piece>{{1, 0, 10}});
}

TEST_CASE("block_planner's settle and probe load bytes", "[vss][vector_join][block_planner]")
{
  auto const request = request_of(vector_join_mode::per_row_top_k, 256, 10);
  block_shape shape;
  shape.right_total_rows = 1000;
  block_planner const planner(request, shape);
  constexpr std::size_t row = 256 * sizeof(float);
  // A settle piece: 128 MiB of corpus rows and as many probe rows, and 2^20 pairs of 16 bytes.
  CHECK(planner.topk_settle_bytes(0, false) ==
        2 * (std::size_t{128} << 20) + (std::size_t{1} << 20) * 16 + (std::size_t{1} << 20));
  CHECK(planner.topk_settle_bytes(1000, true) - planner.topk_settle_bytes(1000, false) ==
        1000 * row);
  CHECK(planner.topk_settle_held(1000, false) == 1000 * 10 * 12);
  CHECK(planner.topk_settle_held(1000, true) == 1000 * 10 * 12 + 1000 * row);

  CHECK(planner.probe_load_bytes(10, true) == 0);
  shape.probe_splits     = true;
  shape.probe_read_bytes = 1000;
  block_planner const splits(request, shape);
  CHECK(splits.probe_load_bytes(10, true) == 1000 + 10 * row);
  CHECK(splits.probe_load_bytes(10, false) == 1000);
}

TEST_CASE("block_planner's pair task bytes", "[vss][vector_join][block_planner]")
{
  auto const request = request_of(vector_join_mode::threshold, 128, 0);
  block_shape shape;
  shape.max_corpus_chunk_rows = 100000;
  shape.max_chunk_bytes       = 100000 * 128 * sizeof(float);
  constexpr std::size_t row = 128 * sizeof(float), prepared = 132 * sizeof(float);
  auto const cuvs  = std::size_t{512} * 100000 * 12;
  auto const gemm  = sirius::vss::gemm_search_tile_bytes() + 100000 * prepared;
  auto const edges = (std::size_t{1} << 20) * 20;
  CHECK(block_planner(request, shape).pair_task_bytes(0) ==
        shape.max_chunk_bytes + std::max(cuvs, gemm) + edges);
  CHECK(block_planner(request, shape).pair_task_bytes(1000) ==
        shape.max_chunk_bytes + 1000 * row + std::max(cuvs, gemm + 1000 * prepared) + edges);

  // Over half-rounded rows a task also holds the filter's waiting pairs and, settling beside the
  // walk, a settle piece: 128 MiB of corpus rows (and as many probe rows in cluster-ordered mode)
  // and 2^20 pairs.
  shape.half_intervals = true;
  auto const waiting =
    (std::size_t{1} << 22) * 16 + (std::size_t{1} << 20) * 41 + 100000 * (row + 8);
  auto const settle     = (std::size_t{128} << 20) + (std::size_t{1} << 20) * 16;
  shape.settle_off_walk = false;
  CHECK(block_planner(request, shape).pair_task_bytes(0) ==
        shape.max_chunk_bytes + std::max(cuvs, gemm) + edges + waiting);
  shape.settle_off_walk = true;
  CHECK(block_planner(request, shape).pair_task_bytes(0) ==
        shape.max_chunk_bytes + std::max(cuvs, gemm) + edges + waiting + settle);
  shape.carried_routes = true;
  CHECK(block_planner(request, shape).pair_task_bytes(0) ==
        shape.max_chunk_bytes + std::max(cuvs, gemm) + edges + waiting + settle +
          (std::size_t{128} << 20));
}

TEST_CASE("block_planner's pair block rows take a whole probe chunk when it fits",
          "[vss][vector_join][block_planner]")
{
  auto request = request_of(vector_join_mode::threshold, 128, 0);
  request.right.output_columns.resize(1);
  sized_source const probe({200000, 200000}, 128 * sizeof(float));
  auto shape                  = over_probe(probe);
  shape.clustered             = true;
  shape.right_total_rows      = 1000000;
  shape.max_corpus_chunk_rows = 100000;
  shape.max_chunk_bytes       = 100000 * 128 * sizeof(float);
  shape.pair_call_rows        = 1 << 20;
  block_planner const planner(request, shape);
  auto const rows = planner.pair_block_rows(24.0 * (1 << 30));
  CHECK(rows >= 200000);
  CHECK(static_cast<double>(rows) <= 0.8 * 24.0 * (1 << 30) / planner.pair_block_row_bytes(true));
  // A device whose share does not hold the task's own scratch: the floor of 2^14 rows.
  CHECK(planner.pair_block_rows(1.0 * (1 << 30)) == std::int64_t{1} << 14);
}

TEST_CASE("block_planner's estimate is affine in the rows past a million",
          "[vss][vector_join][block_planner]")
{
  sized_source const corpus(std::vector<std::size_t>(8, 100000), 128 * sizeof(float), true);
  auto const check = [](block_planner const& planner) {
    constexpr std::size_t m = std::size_t{1} << 20;
    auto const e1           = planner.estimate_for_rows(m, true, true);
    auto const e2           = planner.estimate_for_rows(2 * m, true, true);
    auto const e3           = planner.estimate_for_rows(3 * m, true, true);
    CHECK(e2 > e1);
    CHECK(e3 - e2 == e2 - e1);
  };
  block_shape shape;
  shape.corpus           = &corpus;
  shape.right_total_rows = 800000;
  shape.max_chunk_bytes  = 100000 * 128 * sizeof(float);
  shape.read_ahead_depth = 3;
  SECTION("a top-k join over a streamed corpus")
  {
    auto const request = request_of(vector_join_mode::per_row_top_k, 128, 10);
    check(block_planner(request, shape));
  }
  SECTION("a clustered threshold join over half-rounded rows")
  {
    auto const request   = request_of(vector_join_mode::threshold, 128, 0);
    shape.clustered      = true;
    shape.n_clusters     = 1024;
    shape.half_intervals = true;
    check(block_planner(request, shape));
  }
}

TEST_CASE("block_planner keeps a scanned top-k block's rows on the host",
          "[vss][vector_join][block_planner]")
{
  sized_source const corpus(std::vector<std::size_t>(8, 100000), 128 * sizeof(float), true);
  block_shape shape;
  shape.corpus           = &corpus;
  shape.clustered        = true;
  shape.n_clusters       = 1024;
  shape.right_total_rows = 800000;
  shape.max_chunk_bytes  = 100000 * 128 * sizeof(float);
  auto const topk        = request_of(vector_join_mode::per_row_top_k, 128, 10);
  CHECK(block_planner(topk, shape).block_rows_on_host());
  CHECK(block_planner(topk, shape).scanned_model_applies());
  auto const planner = block_planner(topk, shape);
  CHECK(planner.estimate_for_rows(50000, true, true) ==
        planner.scanned_block_estimate(50000, 10).total());

  CHECK_FALSE(
    block_planner(request_of(vector_join_mode::threshold, 128, 0), shape).block_rows_on_host());
  auto lists  = shape;
  lists.lists = true;
  CHECK_FALSE(block_planner(topk, lists).block_rows_on_host());
  auto off_filter         = shape;
  off_filter.scan_bounded = false;
  CHECK_FALSE(block_planner(topk, off_filter).block_rows_on_host());
  scoped_env const off("SIRIUS_VSS_BLOCK_ROWS_ON_HOST", "0");
  CHECK_FALSE(block_planner(topk, shape).block_rows_on_host());
}
