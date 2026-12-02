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

#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sirius::vss {

using switch_setting = std::pair<std::string_view, std::string_view>;

/// The switches a named run configuration of the vector join sets (SIRIUS_VSS_PRESET=<name>), in
/// order; std::nullopt for a name that is not a preset. "default" sets none.
std::optional<std::vector<switch_setting>> preset_switches(std::string_view name);

/// The names preset_switches() knows, comma-separated.
std::string preset_names();

/// Sets each switch of the preset SIRIUS_VSS_PRESET names that the environment does not set
/// already; a switch set on its own keeps its value. Call once per process, before any query
/// reads a switch: setenv is not safe beside getenv on other threads. Throws
/// std::invalid_argument for an unknown name.
void apply_preset_from_env();

/// One line for the log: the preset, the switches it set, those the environment set first, and
/// every SIRIUS_VSS_ variable in effect. Empty when SIRIUS_VSS_PRESET is unset.
std::string preset_summary();

}  // namespace sirius::vss
