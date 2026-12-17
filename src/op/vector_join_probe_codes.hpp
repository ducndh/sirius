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

#include "vss/bound_gemm.hpp"
#include "vss/pca_rotation.hpp"

#include <rmm/device_uvector.hpp>

#include <cstdint>
#include <memory>
#include <optional>

namespace sirius::op {

/// A probe block's rows in the forms its coded filters read, and what their limits are made of:
/// the INT8 codes with their norms and coding errors, the FP16 rounding with its norms and
/// rounding errors, the two-stage filter's projections, and each row's bound with the limits
/// derived from it. Its buffers are freed on the streams they were allocated on: in reverse order
/// of declaration as it is destroyed, in declaration order by release_walk_only().
struct probe_codes {
  // The probe coded to INT8 for byte and INT8 lists. The rotated probe lives as long as its
  // codes: freed while the quantize reading it is still queued, its memory went to a concurrent
  // task (one task per probe chunk) and corrupted them.
  std::optional<rmm::device_uvector<std::int8_t>> i8;
  std::optional<rmm::device_uvector<std::int32_t>> sq;
  std::optional<rmm::device_uvector<float>> code_error, rotated;

  // The probe coded to FP16, its norms and its rounding error; for an inner product, the zeros
  // the filter reads in place of the probe's and the lists' row norms.
  std::optional<rmm::device_uvector<std::uint16_t>> f16;
  std::optional<rmm::device_uvector<float>> sqf, half_error;
  std::optional<rmm::device_uvector<float>> ip_zero_sq, ip_row_zero_sq;

  /// Every probe row of the block equals its half-precision rounding, so the device's half copy
  /// holds the rows the re-score reads and none is fetched from the host.
  bool exact_in_half{false};

  // Each probe row's bound, and the limits derived from it for the filter and the trim. Both
  // filter under a per-row limit derived from the FP32 bound and both sides' rounding.
  std::optional<rmm::device_uvector<float>> code_limit;
  std::optional<rmm::device_uvector<float>> certain_limit;
  std::optional<rmm::device_uvector<float>> bound;

  /// The largest rounding error and norm of the block's rows in half precision.
  float half_error_max{0.f};
  float norm_max{0.f};

  /// The two-stage filter (vss::f16_prefix_filter) over a half-stored corpus with a fitted
  /// prefix basis: the probe rows' projections' half copies, their norms and errors, each row's
  /// stage-1 limit, and the basis on the device for the chunks. The filter points at the
  /// projections it is given (set_probe()).
  std::unique_ptr<vss::f16_prefix_filter> prefix_filter;
  std::optional<rmm::device_uvector<std::uint16_t>> prefix;
  std::optional<rmm::device_uvector<float>> prefix_sq, prefix_error, prefix_limit;
  std::optional<vss::pca_rotation::device_basis> prefix_basis;

  /// Frees what only the walk over the corpus reads, in declaration order: the codes, their norms,
  /// the bound and its limits, and the projections. Kept: the FP16 rounding errors, which the
  /// settle reads, and the two-stage filter with its basis, whose counts the block's report reads.
  /// The filter points at the freed projections and is not launched after the walk.
  void release_walk_only()
  {
    i8.reset();
    sq.reset();
    code_error.reset();
    rotated.reset();
    f16.reset();
    sqf.reset();
    ip_zero_sq.reset();
    ip_row_zero_sq.reset();
    code_limit.reset();
    certain_limit.reset();
    bound.reset();
    prefix.reset();
    prefix_sq.reset();
    prefix_error.reset();
    prefix_limit.reset();
  }
};

}  // namespace sirius::op
