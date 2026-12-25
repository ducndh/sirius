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

#include "vss/tier_switches.hpp"

#include <catch.hpp>

#include <cstdlib>

using sirius::vss::half_from_table;
using sirius::vss::tier_half;
using sirius::vss::tier_half_setting;

TEST_CASE("the corpus's tier form defaults to the general mode; 0 is the FP32 tier",
          "[vss][vector_join]")
{
  ::unsetenv("SIRIUS_VSS_TIER_HALF");
  ::unsetenv("SIRIUS_VSS_HALF_FROM_TABLE");
  CHECK(tier_half() == tier_half_setting::automatic);
  CHECK(half_from_table());
  ::setenv("SIRIUS_VSS_TIER_HALF", "", 1);
  ::setenv("SIRIUS_VSS_HALF_FROM_TABLE", "", 1);
  CHECK(tier_half() == tier_half_setting::automatic);
  CHECK(half_from_table());
  ::setenv("SIRIUS_VSS_TIER_HALF", "0", 1);
  CHECK(tier_half() == tier_half_setting::fp32);
  ::setenv("SIRIUS_VSS_TIER_HALF", "2", 1);
  CHECK(tier_half() == tier_half_setting::general);
  ::setenv("SIRIUS_VSS_TIER_HALF", "1", 1);
  CHECK(tier_half() == tier_half_setting::fp32);
  ::setenv("SIRIUS_VSS_HALF_FROM_TABLE", "0", 1);
  CHECK_FALSE(half_from_table());
  ::unsetenv("SIRIUS_VSS_TIER_HALF");
  ::unsetenv("SIRIUS_VSS_HALF_FROM_TABLE");
}
