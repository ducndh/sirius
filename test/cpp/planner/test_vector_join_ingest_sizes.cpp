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

#include "planner/vector_join_ingest_sizes.hpp"

#include <catch.hpp>

#include <cstdint>

using sirius::planner::ingest_ranges;
using sirius::planner::ingest_row;
using sirius::planner::ingest_scan_batch_bytes;

namespace {

constexpr std::uint64_t kSliceBytes = std::uint64_t{8} << 20;
constexpr std::uint64_t kGroupRows  = 122880;

/// Row groups a scan packs into a batch of @p batch_bytes, or of @p session_bytes when it is 0.
std::uint64_t groups_of(std::uint64_t batch_bytes, std::uint64_t session_bytes, std::uint64_t dim)
{
  return (batch_bytes > 0 ? batch_bytes : session_bytes) / (kGroupRows * (dim * 4 + 16));
}

}  // namespace

TEST_CASE("a range of a vector join's build counts the routing its rows carry",
          "[planner][vss][ingest_sizes]")
{
  // 128 probes take 512 bytes a row beside 96 of a 32-d half row.
  std::uint64_t const rows = 10400000, configured = 215000000;
  ingest_row const plain{32, 2}, routed{32, 2, 128};
  CHECK(plain.stored_bytes() == 96);
  CHECK(routed.stored_bytes() == 608);
  CHECK(ingest_ranges(rows, plain, configured, 4096) == 7);
  auto const ranges = ingest_ranges(rows, routed, configured, 4096);
  CHECK(ranges == 32);
  CHECK(rows / ranges * routed.stored_bytes() <= configured);
  // Never more ranges than clusters, nor fewer than one.
  CHECK(ingest_ranges(rows, routed, configured, 16) == 16);
  CHECK(ingest_ranges(100, routed, configured, 4096) == 1);
}

TEST_CASE("a range of a vector join's build fits the list columns it is stored in",
          "[planner][vss][ingest_sizes]")
{
  std::uint64_t const rows = 400000000, clusters = 65536;
  for (std::uint64_t const configured : {std::uint64_t{0}, std::uint64_t{64} << 30}) {
    for (std::uint64_t const dim : {2, 32, 768, 4096}) {
      for (std::uint64_t const routes : {0, 4, 128, 1024}) {
        INFO("dim " << dim << ", routes " << routes << ", configured " << configured);
        auto const in_range =
          rows / ingest_ranges(rows, ingest_row{dim, 2, routes}, configured, clusters) + 1;
        CHECK(in_range * dim < (std::uint64_t{1} << 31) / 2);
        CHECK(in_range * routes < (std::uint64_t{1} << 31) / 2);
      }
    }
  }
}

TEST_CASE("a scan batch of a vector join's build leaves room for the routing its rows carry",
          "[planner][vss][ingest_sizes]")
{
  {
    // The session's batch of five row groups would peak at 813 MB of this device with the routing.
    std::uint64_t const session = 100000000, device = 1320000000;
    CHECK(ingest_scan_batch_bytes(kSliceBytes, 7, ingest_row{32, 2}, kGroupRows, session, device) ==
          0);
    auto const routed =
      ingest_scan_batch_bytes(kSliceBytes, 32, ingest_row{32, 2, 128}, kGroupRows, session, device);
    REQUIRE(routed > 0);
    CHECK(groups_of(routed, session, 32) == 1);
    // A slice size of 0 keeps the session's batch size.
    CHECK(ingest_scan_batch_bytes(0, 32, ingest_row{32, 2, 128}, kGroupRows, session, device) == 0);
  }
  {
    // One batch's routing alone would pass a list column's values: 8 groups x 2,048.
    std::uint64_t const session = 8 * kGroupRows * (32 * 4 + 16), device = 80000000000;
    ingest_row const row{32, 2, 2048};
    auto const groups = groups_of(
      ingest_scan_batch_bytes(kSliceBytes, 1, row, kGroupRows, session, device), session, 32);
    CHECK(groups >= 1);
    CHECK(groups * kGroupRows * row.routes <= (std::uint64_t{1} << 31) / 2);
  }
  {
    // Many values and few probes: the batch is that of rows without routing.
    std::uint64_t const session = 100000000, device = 34681860915;
    for (std::uint64_t const ranges : {1, 19, 150}) {
      for (std::uint64_t const routes : {4, 16}) {
        CHECK(
          groups_of(ingest_scan_batch_bytes(
                      kSliceBytes, ranges, ingest_row{768, 2, routes}, kGroupRows, session, device),
                    session,
                    768) ==
          groups_of(ingest_scan_batch_bytes(
                      kSliceBytes, ranges, ingest_row{768, 2}, kGroupRows, session, device),
                    session,
                    768));
      }
    }
  }
}
