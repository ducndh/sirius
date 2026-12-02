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

extern char** environ;

namespace sirius::vss {
namespace {

struct preset {
  std::string_view name;
  std::vector<switch_setting> switches;
};

// "general": the corpus on the tier in half precision with its rounding error, the FP32 rows read
// back from the stored table for the pairs half precision leaves open, probe splits read one by
// one. The others change one thing against it.
std::vector<preset> const& presets()
{
  static std::vector<preset> const all = [] {
    std::vector<switch_setting> const general{{"SIRIUS_VSS_TIER_HALF", "2"},
                                              {"SIRIUS_VSS_HALF_FROM_TABLE", "1"},
                                              {"SIRIUS_VSS_PROBE_LOAD_READS", "1"},
                                              {"SIRIUS_VSS_PROBE_ROOM_AHEAD", "0"}};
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
      {"default", {}},
      {"general", general},
      {"general+routes",
       with({{"SIRIUS_VSS_SELF_JOIN_SHARE", "1"},
             {"SIRIUS_VSS_HALF_ROUTES", "1"},
             {"SIRIUS_VSS_PAIR_ONCE", "0"}})},
      {"general+routes+paironce", with({{"SIRIUS_VSS_PAIR_ONCE", "1"}})},
      {"general+prefix", with({{"SIRIUS_VSS_HALF_PREFIX", "384"}})},
      {"general+reader",
       with({{"SIRIUS_VSS_PROBE_LOAD_READS", "3"}, {"SIRIUS_VSS_PROBE_ROOM_AHEAD", "1"}})}};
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

void apply_preset_from_env()
{
  auto const* name = std::getenv("SIRIUS_VSS_PRESET");
  if (name == nullptr || *name == '\0') { return; }
  auto const switches = preset_switches(name);
  if (!switches) {
    throw std::invalid_argument(std::string{"SIRIUS_VSS_PRESET="} + name +
                                " is not a preset; known: " + preset_names());
  }
  auto& state = applied();
  state       = applied_state{name, {}, {}};
  for (auto const& [key, value] : *switches) {
    std::string const k{key};
    if (auto const* own = std::getenv(k.c_str()); own != nullptr) {
      state.kept.push_back(k + "=" + own);
    } else {
      ::setenv(k.c_str(), std::string{value}.c_str(), 0);
      state.set.push_back(k + "=" + std::string{value});
    }
  }
}

std::string preset_summary()
{
  auto const* name = std::getenv("SIRIUS_VSS_PRESET");
  if (name == nullptr || *name == '\0') { return {}; }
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
  return "preset " + std::string{name} + (state.name == name ? "" : " (not applied)") +
         ": set " + join(state.set) + "; set before it " + join(state.kept) + "; in effect " +
         join(in_effect);
}

}  // namespace sirius::vss
