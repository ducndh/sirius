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

#include "vss/run_preset.hpp"

#include <catch.hpp>

#include <cstdlib>
#include <stdexcept>
#include <string>

using sirius::vss::apply_preset_from_env;
using sirius::vss::deprecation_notice;
using sirius::vss::half_from_table;
using sirius::vss::preset_summary;
using sirius::vss::preset_switches;
using sirius::vss::tier_half;
using sirius::vss::tier_half_setting;

namespace {

/// Unsets the variables a preset touches and restores none of them: the tests below own them.
void clear_switches()
{
  for (auto const* name : {"SIRIUS_VSS_PRESET",
                           "SIRIUS_VSS_TIER_HALF",
                           "SIRIUS_VSS_HALF_FROM_TABLE",
                           "SIRIUS_VSS_PROBE_LOAD_READS",
                           "SIRIUS_VSS_PROBE_ROOM_AHEAD",
                           "SIRIUS_VSS_SELF_JOIN_SHARE",
                           "SIRIUS_VSS_HALF_ROUTES",
                           "SIRIUS_VSS_PAIR_ONCE",
                           "SIRIUS_VSS_HALF_PREFIX"}) {
    ::unsetenv(name);
  }
}

std::string env_or_empty(char const* name)
{
  auto const* v = std::getenv(name);
  return v != nullptr ? v : "";
}

}  // namespace

TEST_CASE("run presets name their switches, and an unknown name is refused",
          "[vss][vector_join][preset]")
{
  auto const fp32 = preset_switches("fp32-tier");
  REQUIRE(fp32.has_value());
  REQUIRE(fp32->size() == 1);
  CHECK(fp32->front().first == "SIRIUS_VSS_TIER_HALF");
  CHECK(fp32->front().second == "0");
  REQUIRE(preset_switches("default").has_value());
  CHECK(*preset_switches("default") == *fp32);
  auto const general = preset_switches("general");
  REQUIRE(general.has_value());
  CHECK(general->size() == 4);
  auto const reader = preset_switches("general+reader");
  REQUIRE(reader.has_value());
  bool reads_three = false;
  for (auto const& [k, v] : *reader) {
    if (k == "SIRIUS_VSS_PROBE_LOAD_READS") { reads_three = v == "3"; }
  }
  CHECK(reads_three);
  CHECK_FALSE(preset_switches("generic").has_value());

  clear_switches();
  ::setenv("SIRIUS_VSS_PRESET", "generic", 1);
  CHECK_THROWS_AS(apply_preset_from_env(), std::invalid_argument);
  clear_switches();
}

TEST_CASE("a run preset sets only the switches the environment leaves unset",
          "[vss][vector_join][preset]")
{
  clear_switches();
  ::setenv("SIRIUS_VSS_PRESET", "general+routes", 1);
  ::setenv("SIRIUS_VSS_SELF_JOIN_SHARE", "0", 1);
  apply_preset_from_env();
  CHECK(env_or_empty("SIRIUS_VSS_TIER_HALF") == "2");
  CHECK(env_or_empty("SIRIUS_VSS_HALF_FROM_TABLE") == "1");
  CHECK(env_or_empty("SIRIUS_VSS_HALF_ROUTES") == "1");
  CHECK(env_or_empty("SIRIUS_VSS_PAIR_ONCE") == "0");
  CHECK(env_or_empty("SIRIUS_VSS_SELF_JOIN_SHARE") == "0");
  auto const line = preset_summary();
  CHECK(line.find("preset general+routes: set ") == 0);
  CHECK(line.find("set before it SIRIUS_VSS_SELF_JOIN_SHARE=0") != std::string::npos);
  clear_switches();
  CHECK(preset_summary().empty());
}

TEST_CASE("a switch set to the empty string counts as unset", "[vss][vector_join][preset]")
{
  clear_switches();
  ::setenv("SIRIUS_VSS_PRESET", "general", 1);
  ::setenv("SIRIUS_VSS_TIER_HALF", "", 1);
  ::setenv("SIRIUS_VSS_HALF_FROM_TABLE", "", 1);
  apply_preset_from_env();
  CHECK(env_or_empty("SIRIUS_VSS_TIER_HALF") == "2");
  CHECK(env_or_empty("SIRIUS_VSS_HALF_FROM_TABLE") == "1");
  CHECK(preset_summary().find("set before it none") != std::string::npos);
  clear_switches();
  ::setenv("SIRIUS_VSS_PRESET", "", 1);
  CHECK_NOTHROW(apply_preset_from_env());
  CHECK(preset_summary().empty());
  clear_switches();
}

TEST_CASE("the corpus's tier form defaults to the general mode; 0 is the FP32 tier",
          "[vss][vector_join][preset]")
{
  clear_switches();
  CHECK(tier_half() == tier_half_setting::automatic);
  CHECK(half_from_table());
  CHECK(deprecation_notice().empty());
  ::setenv("SIRIUS_VSS_TIER_HALF", "", 1);
  CHECK(tier_half() == tier_half_setting::automatic);
  ::setenv("SIRIUS_VSS_TIER_HALF", "0", 1);
  CHECK(tier_half() == tier_half_setting::fp32);
  ::setenv("SIRIUS_VSS_TIER_HALF", "2", 1);
  CHECK(tier_half() == tier_half_setting::general);
  ::setenv("SIRIUS_VSS_TIER_HALF", "1", 1);
  CHECK(tier_half() == tier_half_setting::exact_only);
  CHECK(deprecation_notice().find("SIRIUS_VSS_TIER_HALF=1 is deprecated") != std::string::npos);
  ::setenv("SIRIUS_VSS_HALF_FROM_TABLE", "0", 1);
  CHECK_FALSE(half_from_table());

  clear_switches();
  ::setenv("SIRIUS_VSS_PRESET", "default", 1);
  apply_preset_from_env();
  CHECK(tier_half() == tier_half_setting::fp32);
  CHECK(deprecation_notice().find("old name of SIRIUS_VSS_PRESET=fp32-tier") != std::string::npos);
  CHECK(preset_summary().find("preset default (old name of fp32-tier): set SIRIUS_VSS_TIER_HALF=0") ==
        0);
  clear_switches();
  ::setenv("SIRIUS_VSS_PRESET", "fp32-tier", 1);
  ::setenv("SIRIUS_VSS_TIER_HALF", "2", 1);
  apply_preset_from_env();
  CHECK(tier_half() == tier_half_setting::general);
  clear_switches();
}
