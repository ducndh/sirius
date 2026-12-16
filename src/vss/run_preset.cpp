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

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

extern char** environ;

namespace sirius::vss {
namespace {

struct preset {
  std::string_view name;
  std::vector<switch_setting> switches;
};

constexpr std::string_view kFp32Name = "fp32-tier";

// "general": the corpus on the tier in half precision with its rounding error, the FP32 rows read
// back from the stored table for the pairs half precision leaves open. The others change one thing
// against it. "fp32-tier": the corpus in FP32, the reference for answers.
std::vector<preset> const& presets()
{
  static std::vector<preset> const all = [] {
    std::vector<switch_setting> const general{{"SIRIUS_VSS_TIER_HALF", "2"},
                                              {"SIRIUS_VSS_HALF_FROM_TABLE", "1"}};
    auto with = [&](std::vector<switch_setting> more) {
      auto out = general;
      for (auto const& s : more) {
        auto it = std::find_if(
          out.begin(), out.end(), [&](switch_setting const& o) { return o.first == s.first; });
        if (it != out.end()) {
          it->second = s.second;
        } else {
          out.push_back(s);
        }
      }
      return out;
    };
    return std::vector<preset>{
      {kFp32Name, {{"SIRIUS_VSS_TIER_HALF", "0"}}},
      {"general", general},
      {"general+routes",
       with({{"SIRIUS_VSS_SELF_JOIN_SHARE", "1"}, {"SIRIUS_VSS_HALF_ROUTES", "1"}})},
      {"general+prefix", with({{"SIRIUS_VSS_HALF_PREFIX", "auto"}})}};
  }();
  return all;
}

struct applied_state {
  std::string name;
  std::vector<std::string> set;
  std::vector<std::string> kept;
};

applied_state& applied()
{
  static applied_state state;
  return state;
}

}  // namespace

std::optional<std::vector<switch_setting>> preset_switches(std::string_view name)
{
  for (auto const& p : presets()) {
    if (p.name == name) { return p.switches; }
  }
  return std::nullopt;
}

std::string preset_names()
{
  std::string out;
  for (auto const& p : presets()) {
    if (!out.empty()) { out += ", "; }
    out += p.name;
  }
  return out;
}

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

std::string deprecation_notice()
{
  std::string out;
  auto const* v = switch_value("SIRIUS_VSS_TIER_HALF");
  if (v != nullptr && std::string_view{v} == "1") {
    out =
      "SIRIUS_VSS_TIER_HALF=1 (half precision only) was removed and reads as 0, the FP32 tier; "
      "with the switch unset the general mode detects a corpus half precision holds exactly";
  }
  // Switches that were removed: a setting of one is ignored, so it is named.
  static constexpr std::string_view kRemoved =
    "SIRIUS_VECTOR_JOIN_STREAMING SIRIUS_VSS_AUTO_INT8 SIRIUS_VSS_CHECK_EACH_LAUNCH "
    "SIRIUS_VSS_COUNTS SIRIUS_VSS_COUNTS_DIR SIRIUS_VSS_COUNTS_RADII "
    "SIRIUS_VSS_CUVS_OVERSEARCH SIRIUS_VSS_DEMAND_DUMP SIRIUS_VSS_EARLIER_CUT "
    "SIRIUS_VSS_ENGINE_RESTORE SIRIUS_VSS_GROUP SIRIUS_VSS_HALF_LOG_REUSE "
    "SIRIUS_VSS_HALF_PIECE_BY_ROWS SIRIUS_VSS_HALF_PINNED_STAGING "
    "SIRIUS_VSS_HALF_SETTLE_ROUNDS SIRIUS_VSS_INGEST_SORT SIRIUS_VSS_KEEP_LIST_CHUNKS "
    "SIRIUS_VSS_KERNEL SIRIUS_VSS_PAIR_ONCE SIRIUS_VSS_PAIR_ONCE_CHECK_ROUTING "
    "SIRIUS_VSS_PAIR_ONCE_GENERAL SIRIUS_VSS_PAIR_ONCE_GROUP_REVERSE "
    "SIRIUS_VSS_PAIR_ONCE_HOST_SHARE SIRIUS_VSS_PAIR_ONCE_ROUTES "
    "SIRIUS_VSS_PAIR_ONCE_TEST_CANDIDATES SIRIUS_VSS_PAIR_ONCE_TEST_FALLBACK "
    "SIRIUS_VSS_PAIR_ONCE_TEST_OOM SIRIUS_VSS_PAIR_ONCE_TEST_OOM_AFTER "
    "SIRIUS_VSS_PAIR_ONCE_TEST_OOM_MID_PIECE SIRIUS_VSS_PAIR_ONCE_TEST_SLOTS "
    "SIRIUS_VSS_PROBE_PREFETCH SIRIUS_VSS_PROBE_PREFETCH_KEEP SIRIUS_VSS_PROBE_ROOM_AHEAD "
    "SIRIUS_VSS_REGISTER_EPILOGUE SIRIUS_VSS_RESCORE_FROM_HALF SIRIUS_VSS_RESTORE_VIA_HOST "
    "SIRIUS_VSS_REWRITE_DUMP SIRIUS_VSS_REWRITE_LISTS SIRIUS_VSS_SPILL_DIRECT "
    "SIRIUS_VSS_STAGE_OWN_RESERVATION SIRIUS_VSS_TEST_NO_RESCORE SIRIUS_VSS_TEST_NO_SETTLE "
    "SIRIUS_VSS_TEST_ROOM_AHEAD";
  std::string set;
  for (std::size_t at = 0; at < kRemoved.size();) {
    auto const end = std::min(kRemoved.find(' ', at), kRemoved.size());
    std::string const name{kRemoved.substr(at, end - at)};
    if (auto const* value = std::getenv(name.c_str()); value != nullptr) {
      set += (set.empty() ? "" : " ") + name + "=" + value;
    }
    at = end + 1;
  }
  if (!set.empty()) {
    out += (out.empty() ? "" : "; ") +
           std::string{"these switches no longer exist and are ignored: "} + set;
  }
  return out;
}

void apply_preset_from_env()
{
  auto const* name = switch_value("SIRIUS_VSS_PRESET");
  if (name == nullptr) { return; }
  auto const switches = preset_switches(name);
  if (!switches) {
    throw std::invalid_argument(std::string{"SIRIUS_VSS_PRESET="} + name +
                                " is not a preset; known: " + preset_names());
  }
  auto& state = applied();
  state       = applied_state{name, {}, {}};
  for (auto const& [key, value] : *switches) {
    std::string const k{key};
    if (auto const* own = switch_value(k.c_str()); own != nullptr) {
      state.kept.push_back(k + "=" + own);
    } else {
      ::setenv(k.c_str(), std::string{value}.c_str(), 1);
      state.set.push_back(k + "=" + std::string{value});
    }
  }
}

std::string preset_summary()
{
  auto const* name = switch_value("SIRIUS_VSS_PRESET");
  if (name == nullptr) { return {}; }
  auto const& state = applied();
  auto join         = [](std::vector<std::string> const& v) {
    std::string out;
    for (auto const& s : v) {
      out += out.empty() ? "" : " ";
      out += s;
    }
    return out.empty() ? std::string{"none"} : out;
  };
  std::vector<std::string> in_effect;
  for (char** e = environ; e != nullptr && *e != nullptr; ++e) {
    std::string_view const entry{*e};
    if (entry.rfind("SIRIUS_VSS_", 0) == 0) { in_effect.emplace_back(entry); }
  }
  std::sort(in_effect.begin(), in_effect.end());
  return "preset " + std::string{name} + (state.name == name ? "" : " (not applied)") + ": set " +
         join(state.set) + "; set before it " + join(state.kept) + "; in effect " + join(in_effect);
}

}  // namespace sirius::vss
