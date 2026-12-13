/*
 * Copyright 2026, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License"); you may not
 * use this file except in compliance with the License. You may obtain a copy of
 * the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations under
 * the License.
 */

#pragma once

#include <string>

namespace sirius::telemetry {

/// Whether the last Quent context made asks for NVTX capture (telemetry.enable_quent and
/// telemetry.enable_nvtx). Code that pays for its ranges, such as a stream sync so that a range
/// covers the device work it issued, does so only then. The flag is process-wide: every telemetry
/// context created overwrites it, so with several contexts alive the last one created decides for
/// all of them.
[[nodiscard]] bool nvtx_capture_requested() noexcept;

}  // namespace sirius::telemetry

namespace sirius::telemetry::detail {

// Select NVTX discovery before the first instrumented call.
__attribute__((visibility("hidden"))) void configure_nvtx_injection(
  bool enabled, const std::string& library) noexcept;

// NVTX passes this private token to dlopen. The statically linked Sirius host
// recognizes it and returns a handle to the running executable instead.
inline constexpr char static_injection_path[] =
  "sirius-nvtx-static-injection-8f3fc31f-8e18-4c48-a63f-f41e538f172c";

}  // namespace sirius::telemetry::detail
