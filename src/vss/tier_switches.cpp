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

#include <cstdlib>
#include <string_view>

namespace sirius::vss {

char const* switch_value(char const* name)
{
  auto const* v = std::getenv(name);
  return v != nullptr && *v != '\0' ? v : nullptr;
}

tier_half_setting tier_half()
{
  auto const* v = switch_value("SIRIUS_VSS_TIER_HALF");
  if (v == nullptr) { return tier_half_setting::automatic; }
  std::string_view const value{v};
  if (value == "2") { return tier_half_setting::general; }
  return tier_half_setting::fp32;
}

bool half_from_table()
{
  auto const* v = switch_value("SIRIUS_VSS_HALF_FROM_TABLE");
  return v == nullptr || std::string_view{v} != "0";
}

}  // namespace sirius::vss
