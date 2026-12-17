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
#include "vss/cluster_lists.hpp"
#include "vss/pca_rotation.hpp"

#include <raft/core/resources.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace sirius::op {

/// A probe block's FP32 rows as a coding reads them: all of them on the device, or, when they are
/// on the host, one piece at a time, each piece's device copy alive for its call and synchronised
/// after it.
struct probe_rows {
  using piece_use = std::function<void(float const* rows, std::int64_t at, std::int64_t n)>;
  /// The rows, when they are on the device.
  float const* device{nullptr};
  /// Calls its argument on each piece in row order, when the rows are on the host.
  std::function<void(piece_use const&)> host_pieces;
  std::int64_t n{0};
  std::int64_t dim{0};

  void for_each(piece_use const& use) const
  {
    if (host_pieces) {
      host_pieces(use);
    } else {
      use(device, 0, n);
    }
  }
};

/// What INT8 lists code their rows with, which the probe is coded with too.
struct int8_list_codes {
  /// The rotation applied before coding; data is null when the lists were not rotated.
  vss::code_rotation_ref rotation;
  float const* offset{nullptr};
  float scale{0.f};
};

/// The corpus side of a coded bound: the lists' INT8 coding error and scale, or the FP16 rows'
/// largest rounding error and norm with their width and whether the join ranks by inner product.
struct row_codes {
  bool int8{false};
  float error{0.f};
  float scale{1.f};
  float norm{0.f};
  std::int64_t d{0};
  bool inner_product{false};
};

/// Each of @p n rows' filter limit from its FP32 bound in @p bound (the lemma's L_r(b), widened by
/// both sides' coding error as @p terms gives them), to @p limit; with @p lower, the limit below
/// which a pair is certain to be within the bound.
void code_limits(vss::code_bound_terms const& terms,
                 float const* bound,
                 std::int64_t n,
                 float* limit,
                 bool lower,
                 rmm::cuda_stream_view stream);

/// Whether every one of @p values FP32 values on the device is a byte value. Waits for the
/// answer on @p stream.
[[nodiscard]] bool rows_hold_bytes(float const* values,
                                   std::int64_t n_values,
                                   rmm::cuda_stream_view stream,
                                   rmm::device_async_resource_ref mr);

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

  /// The buffers of the INT8 codes and their norms for @p n rows of @p dim values.
  void allocate_int8(std::int64_t n,
                     std::int64_t dim,
                     rmm::cuda_stream_view stream,
                     rmm::device_async_resource_ref mr);
  /// Codes @p rows (FP32, device, @p n by @p dim) into the buffers allocate_int8() made: with the
  /// lists' codes and each row's coding error when @p lists is given (INT8 lists), shifted to
  /// signed bytes otherwise (byte lists, whose probe holds bytes). Throws std::invalid_argument
  /// for a nonzero component too small for the codes' error bound.
  void code_int8(float const* rows,
                 std::int64_t n,
                 std::int64_t dim,
                 int8_list_codes const* lists,
                 rmm::cuda_stream_view stream,
                 rmm::device_async_resource_ref mr);
  /// Rounds @p rows to FP16 with their norms and rounding errors, and sets half_error_max,
  /// norm_max and exact_in_half. False, with the FP16 buffers freed, when a row is outside FP16's
  /// range; waits on @p stream.
  [[nodiscard]] bool code_f16(probe_rows const& rows,
                              rmm::cuda_stream_view stream,
                              rmm::device_async_resource_ref mr);
  /// For rows read as their half copies, which measure no rounding error: each row's recorded
  /// error, @p row_error of its corpus row in @p corpus_rows, into half_error.
  void use_recorded_errors(std::vector<std::int64_t> const& corpus_rows,
                           std::vector<float> const& row_error,
                           rmm::cuda_stream_view stream);
  /// The terms of a bound between these codes and @p rows: the probe's coding errors (and, for
  /// FP16, its norms) with the corpus side's.
  [[nodiscard]] vss::code_bound_terms terms(row_codes const& rows) const;
  /// The two-stage filter's stage-1 limits from each row's FP32 bound in @p bound, against the
  /// staged chunk's projections with largest error @p row_error and norm @p row_norm. Nothing
  /// without a filter or with no chunk's projections set.
  void prefix_limits(float const* bound,
                     float row_error,
                     float row_norm,
                     std::int64_t n,
                     rmm::cuda_stream_view stream);
  /// Starts the two-stage filter from @p rotation's prefix basis, when it is fitted and narrower
  /// than the rows: the rows' projections and the filter over them. Without a basis, or with a
  /// projection outside half's range, there is no filter. Adds the time spent to @p seconds.
  void start_prefix_filter(vss::pca_rotation const* rotation,
                           probe_rows const& rows,
                           raft::resources const& res,
                           double& seconds,
                           rmm::cuda_stream_view stream,
                           rmm::device_async_resource_ref mr);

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
