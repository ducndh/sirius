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

#include "op/vector_join_search_plan.hpp"
#include "vss/half_tier.hpp"

#include <catch.hpp>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <tuple>

using sirius::op::search_plan;

TEST_CASE(
  "search_plan re-scores coded searches and skips certain pairs only where no score is read",
  "[vss][vector_join][search_plan]")
{
  search_plan plan;
  plan.f16_bounded = true;
  sirius::op::plan_rescore(plan, /*radius_join=*/true, false, false, false);
  CHECK(plan.rescore);
  CHECK(plan.skip_certain);
  sirius::op::plan_rescore(plan, true, /*score_read=*/true, false, false);
  CHECK_FALSE(plan.skip_certain);
  sirius::op::plan_rescore(plan, true, false, /*best_only=*/true, false);
  CHECK_FALSE(plan.skip_certain);
  sirius::op::plan_rescore(plan, true, false, false, /*inner_product=*/true);
  CHECK_FALSE(plan.skip_certain);
  sirius::op::plan_rescore(plan, /*radius_join=*/false, false, false, false);
  CHECK_FALSE(plan.skip_certain);
  plan.half_intervals = true;
  sirius::op::plan_rescore(plan, true, false, false, false);
  CHECK_FALSE(plan.skip_certain);

  search_plan exact;
  sirius::op::plan_rescore(exact, true, false, false, false);
  CHECK_FALSE(exact.rescore);
  CHECK_FALSE(exact.skip_certain);
  exact.codes_int8 = true;
  sirius::op::plan_rescore(exact, false, false, false, false);
  CHECK(exact.rescore);
}

TEST_CASE("search_plan compares squared radii and gap-checks only top-k re-scores",
          "[vss][vector_join][search_plan]")
{
  search_plan plan;
  plan.any_bounded   = true;
  plan.rescore       = true;
  plan.search_metric = cuvs::distance::DistanceType::L2SqrtExpanded;
  plan.search_radius = 0.5f;
  sirius::op::plan_bound_checks(plan, false, nullptr, nullptr, false);
  CHECK(plan.sqrt_at_end);
  CHECK(plan.radius_bound == sirius::vss::half_tier::squared_radius_limit(0.5f));
  CHECK(plan.gap_rescore);
  CHECK_FALSE(plan.gap_stats_on);

  sirius::op::plan_bound_checks(plan, false, nullptr, "1", false);
  CHECK(plan.gap_stats_on);
  sirius::op::plan_bound_checks(plan, false, nullptr, nullptr, /*debug=*/true);
  CHECK(plan.gap_stats_on);
  sirius::op::plan_bound_checks(plan, false, "0", "1", true);
  CHECK_FALSE(plan.gap_rescore);
  CHECK_FALSE(plan.gap_stats_on);
  sirius::op::plan_bound_checks(plan, /*radius_join=*/true, nullptr, nullptr, false);
  CHECK_FALSE(plan.gap_rescore);

  plan.search_metric = cuvs::distance::DistanceType::L2Expanded;
  sirius::op::plan_bound_checks(plan, true, nullptr, nullptr, false);
  CHECK_FALSE(plan.sqrt_at_end);
  CHECK(plan.radius_bound == 0.5f);
}

TEST_CASE("search_plan groups the launches of scanned chunks and device lists",
          "[vss][vector_join][search_plan]")
{
  sirius::op::grouping_inputs in;
  in.dim = 128;
  search_plan plan;
  sirius::op::plan_grouping(plan, in);
  CHECK_FALSE(plan.group_launch);
  CHECK(plan.bounded_group == 64);
  CHECK(plan.group_m_max == 128);
  CHECK(plan.group_work_max == 4'000'000);
  CHECK(plan.group_slice_rows == 0);

  plan.scan_f16 = true;
  sirius::op::plan_grouping(plan, in);
  CHECK(plan.group_launch);
  CHECK(plan.bounded_group == 256);

  search_plan lists;
  in.lists = true;
  sirius::op::plan_grouping(lists, in);
  CHECK_FALSE(lists.group_launch);
  in.lists_on_device = true;
  sirius::op::plan_grouping(lists, in);
  CHECK(lists.group_launch);

  search_plan host_lists;
  in.lists_on_device   = false;
  in.cutlass_tiles     = true;
  in.group_slice_bytes = 3 << 20;
  in.m_max_setting     = "7";
  in.work_max_setting  = "-5";
  sirius::op::plan_grouping(host_lists, in);
  CHECK(host_lists.group_launch);
  CHECK(host_lists.group_slice_rows == (3 << 20) / (128 * 2));
  CHECK(host_lists.group_m_max == 7);
  CHECK(host_lists.group_work_max == 0);
}

TEST_CASE("search_plan moves pairs to the host only on an FP16 sweep 1 from a code bound",
          "[vss][vector_join][search_plan]")
{
  search_plan plan;
  plan.sweep0_bound_from_codes = true;
  plan.gap_rescore             = true;
  plan.any_bounded             = true;
  sirius::op::plan_host_pairs(plan, false, false, false, nullptr);
  CHECK(plan.pairs_to_host);
  CHECK_FALSE(plan.pairs_to_host_forced);
  CHECK_FALSE(plan.budget_flush_refused);
  CHECK(plan.cut_large_slices);
  CHECK_FALSE(plan.slice_cuts_forced);
  CHECK_FALSE(plan.hold_codes_pairs);

  sirius::op::plan_host_pairs(plan, false, false, false, "force");
  CHECK(plan.pairs_to_host_forced);
  CHECK(plan.slice_cuts_forced);
  CHECK_FALSE(plan.budget_flush_refused);
  sirius::op::plan_host_pairs(plan, false, false, false, "force_no_flush");
  CHECK(plan.budget_flush_refused);
  CHECK(plan.pairs_to_host_forced);
  CHECK(plan.slice_cuts_forced);
  sirius::op::plan_host_pairs(plan, false, false, false, "0");
  CHECK_FALSE(plan.pairs_to_host);
  CHECK_FALSE(plan.cut_large_slices);

  for (auto [keyed, best_only, cut] : {std::tuple{true, false, false},
                                       std::tuple{false, true, false},
                                       std::tuple{false, false, true}}) {
    sirius::op::plan_host_pairs(plan, keyed, best_only, cut, nullptr);
    CHECK_FALSE(plan.pairs_to_host);
    CHECK(plan.cut_large_slices);
  }
  plan.running_bound_rows = 64;
  sirius::op::plan_host_pairs(plan, false, false, false, nullptr);
  CHECK_FALSE(plan.pairs_to_host);
  CHECK_FALSE(plan.hold_codes_pairs);
  plan.list_no_seed = true;
  sirius::op::plan_host_pairs(plan, false, false, false, nullptr);
  CHECK(plan.hold_codes_pairs);
}

TEST_CASE("search_plan keeps chunks only for host lists of a lone small block",
          "[vss][vector_join][search_plan]")
{
  search_plan plan;
  plan.any_bounded = true;
  plan.seed        = true;
  sirius::op::plan_chunks(plan, /*lists_in_host_memory=*/true, false, /*may_keep=*/true, nullptr);
  CHECK(plan.lists_on_host);
  CHECK(plan.keep_chunks);
  CHECK_FALSE(plan.stretch_sweep0);
  sirius::op::plan_chunks(plan, true, /*radius_join=*/true, true, nullptr);
  CHECK_FALSE(plan.keep_chunks);
  sirius::op::plan_chunks(plan, true, false, /*may_keep=*/false, nullptr);
  CHECK_FALSE(plan.keep_chunks);

  sirius::op::plan_chunks(plan, false, false, true, nullptr);
  CHECK_FALSE(plan.keep_chunks);
  CHECK(plan.stretch_sweep0);
  sirius::op::plan_chunks(plan, false, false, true, "0");
  CHECK_FALSE(plan.stretch_sweep0);
  plan.running_bound_rows = 64;
  sirius::op::plan_chunks(plan, false, false, true, nullptr);
  CHECK_FALSE(plan.stretch_sweep0);
}

namespace {

sirius::op::lists_shape byte_lists(sirius::vss::list_encoding encoding, std::size_t n_lists)
{
  sirius::op::lists_shape lists;
  lists.present    = true;
  lists.encoding   = encoding;
  lists.on_device  = true;
  lists.exact_rows = true;
  lists.row_sq     = true;
  lists.n_offsets  = n_lists + 1;
  lists.n_rows     = static_cast<std::int64_t>(n_lists) * 1'000;
  return lists;
}

}  // namespace

TEST_CASE("search_plan takes the INT8 search for byte and INT8 lists of an l2 join",
          "[vss][vector_join][search_plan]")
{
  using sirius::vss::list_encoding;
  search_plan plan;
  auto lists = byte_lists(list_encoding::uint8, 16);
  sirius::op::plan_coded_search(plan, lists, 128, /*l2=*/true, false, true, true);
  CHECK_FALSE(plan.codes_int8);
  CHECK(plan.int8_search);
  sirius::op::plan_coded_search(plan, lists, 130, true, false, true, true);
  CHECK_FALSE(plan.int8_search);
  // A radius join over byte rows reads them exactly only up to 256 wide.
  sirius::op::plan_coded_search(plan, lists, 512, true, /*radius_join=*/true, true, true);
  CHECK_FALSE(plan.int8_search);
  sirius::op::plan_coded_search(plan, lists, 256, true, true, true, true);
  CHECK(plan.int8_search);
  sirius::op::plan_coded_search(plan, lists, 128, true, false, /*gemm_search=*/false, true);
  CHECK_FALSE(plan.int8_search);

  auto codes = byte_lists(list_encoding::int8, 16);
  sirius::op::plan_coded_search(plan, codes, 512, true, false, true, true);
  CHECK(plan.codes_int8);
  CHECK(plan.int8_search);
  CHECK_THROWS_AS(sirius::op::plan_coded_search(plan, codes, 512, /*l2=*/false, false, true, true),
                  std::runtime_error);
  codes.exact_rows = false;
  CHECK_THROWS_AS(sirius::op::plan_coded_search(plan, codes, 512, true, false, true, true),
                  std::runtime_error);

  sirius::op::plan_coded_search(plan, sirius::op::lists_shape{}, 128, true, false, true, true);
  CHECK_FALSE(plan.codes_int8);
  CHECK_FALSE(plan.int8_search);
}

TEST_CASE("search_plan bounds the INT8 search and runs a single list without a seed when it fits",
          "[vss][vector_join][search_plan]")
{
  using sirius::vss::list_encoding;
  int asked = 0;
  sirius::op::int8_bound_inputs in;
  in.dim                    = 128;
  in.probe_rows             = 10'000;
  in.k                      = 10;
  in.bound_gemm             = true;
  in.available_device_bytes = [&] {
    ++asked;
    return std::size_t{1} << 34;
  };

  // Partitioned byte lists on the device: seeded and bounded, never asking for free bytes.
  search_plan plan;
  plan.int8_search = true;
  plan.n_probes    = 1;
  CHECK(sirius::op::plan_int8_bound(plan, byte_lists(list_encoding::uint8, 16), in));
  CHECK(plan.bounded);
  CHECK_FALSE(plan.list_no_seed);
  CHECK(plan.running_bound_rows == 0);
  CHECK(asked == 0);
  in.seed_setting = "0";
  CHECK_FALSE(sirius::op::plan_int8_bound(plan, byte_lists(list_encoding::uint8, 16), in));
  CHECK_FALSE(plan.bounded);
  in.seed_setting = nullptr;

  // Small INT8 partitions keep the unseeded pass unless forced.
  search_plan codes;
  codes.int8_search = true;
  codes.codes_int8  = true;
  codes.n_probes    = 4;
  CHECK_FALSE(sirius::op::plan_int8_bound(codes, byte_lists(list_encoding::int8, 16), in));
  CHECK(codes.bounded);
  in.seed_setting = "force";
  CHECK(sirius::op::plan_int8_bound(codes, byte_lists(list_encoding::int8, 16), in));
  in.seed_setting = nullptr;

  // A single list of INT8 codes takes no seed when its first piece's pairs fit.
  CHECK(sirius::op::plan_int8_bound(codes, byte_lists(list_encoding::int8, 1), in));
  CHECK(asked == 1);
  CHECK(codes.list_no_seed);
  CHECK(codes.running_bound_rows == 64);
  in.int8_no_seed_setting = "0";
  CHECK(sirius::op::plan_int8_bound(codes, byte_lists(list_encoding::int8, 1), in));
  CHECK_FALSE(codes.list_no_seed);
  // Seeded on the device: a first piece cut so that about 2^24 pairs pass, within [64, 10,000].
  CHECK(codes.running_bound_rows ==
        std::clamp<std::int64_t>((std::int64_t{1} << 24) / 10'000 * 1'024 / 10, 64, 10'000));
  in.int8_no_seed_setting  = nullptr;
  in.running_bound_setting = "300";
  CHECK(sirius::op::plan_int8_bound(codes, byte_lists(list_encoding::int8, 1), in));
  CHECK_FALSE(codes.list_no_seed);
  CHECK(codes.running_bound_rows == 300);
}
