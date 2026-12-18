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

#include <cudf/types.hpp>

#include <cmath>
#include <cstdint>
#include <limits>

/// A corpus stored on the tiers as half-rounded rows, each with its rounding error |x - half(x)|,
/// and its FP32 rows read only for the pairs the rounding leaves undecided. A join over it scores
/// a pair against the half copy, takes the pair's interval (interval_of), and decides it against
/// the bound its join type supplies (decide): in, out, or open. An open pair is settled from the
/// FP32 rows, by the kernel every re-score uses.
///
/// A radius join's bound is the radius (radius_bound). A per-row top-k join's would be each row's
/// k-th smallest upper end: a pair past it is out, and the rest are ranked among themselves.
namespace sirius::vss::half_tier {

/// Where a pair's FP32 distance to the corpus row itself lies, in distances (not squares).
struct interval {
  double lower;
  double upper;
};

/// The interval of a pair whose FP32 squared distance to the half-rounded corpus row is
/// @p to_half and whose rows lost @p error to the rounding (the corpus row's error, plus the probe
/// row's when @p to_half was computed from its half copy too): the triangle inequality, widened by
/// @p widening (vss::half_interval_widening()) for the FP32 sums of the two distances compared.
/// A pair of rows that equal their half copies has the distance itself; an error that is no
/// number bounds nothing.
CUDF_HOST_DEVICE inline interval interval_of(float to_half, float error, double widening)
{
  auto const root = ::sqrt(static_cast<double>(to_half < 0.f ? 0.f : to_half));
  if (error == 0.f) { return {root, root}; }
  if (!(error < INFINITY)) { return {0.0, static_cast<double>(INFINITY)}; }
  auto const lower = root / (1 + widening) - error * (1 + widening);
  return {lower > 0.0 ? lower : 0.0, (root + error) * (1 + widening)};
}

/// The square of interval_of()'s upper end, rounded up to a float: an upper bound of the pair's
/// FP32 squared distance to the row itself. A pair with no rounding error, and a miss, keep
/// @p to_half.
CUDF_HOST_DEVICE inline float upper_squared(float to_half, float error, double widening)
{
  if (!(to_half < INFINITY) || error == 0.f) { return to_half; }
  auto const upper = interval_of(to_half, error, widening).upper;
  if (!(upper < INFINITY)) { return INFINITY; }
  auto const square = upper * upper;
#ifdef __CUDA_ARCH__
  return __double2float_ru(square);
#else
  if (!(square <= static_cast<double>(std::numeric_limits<float>::max()))) { return INFINITY; }
  auto const nearest = static_cast<float>(square);
  return static_cast<double>(nearest) < square ? std::nextafter(nearest, INFINITY) : nearest;
#endif
}

enum class verdict : std::uint8_t { out = 0, in = 1, open = 2 };

/// A pair is in when its interval lies at or below @c accept, out when it lies past @c reject.
struct bound {
  double accept;
  double reject;
};

CUDF_HOST_DEVICE inline verdict decide(interval v, bound b)
{
  if (v.upper <= b.accept) { return verdict::in; }
  if (v.lower > b.reject) { return verdict::out; }
  return verdict::open;
}

/// An L2 radius join keeps a pair when sqrtf(D) <= eps, D its FP32 squared distance. A distance
/// at or below eps rounds to at most eps; one past the next float above eps rounds past eps. In
/// between, sqrtf may round either way, so the pair is open.
inline bound radius_bound(float eps)
{
  return {static_cast<double>(eps),
          static_cast<double>(std::nextafter(eps, std::numeric_limits<float>::infinity()))};
}

/// A top-k join's bound for one probe row before its pairs are ranked: none is in, and a pair is
/// out when its FP32 distance exceeds the root of @p kth, the row's k-th smallest upper end (a
/// squared FP32 distance, so k pairs are within it), or reaches the root of @p cap, the squared
/// FP32 distance of k pairs already read, which it could only tie. Squared FP32 distances are
/// discrete: one below cap has a root below sqrt(cap) by far more than the root's double rounding.
/// A cap at or below zero puts every pair out; an infinite or missing one bounds nothing.
CUDF_HOST_DEVICE inline bound row_bound(float kth, float cap)
{
  double reject = kth < INFINITY ? ::nextafter(::sqrt(static_cast<double>(kth > 0.f ? kth : 0.f)),
                                               static_cast<double>(INFINITY))
                                 : static_cast<double>(INFINITY);
  if (cap < INFINITY) {
    double const ties = cap > 0.f ? ::nextafter(::sqrt(static_cast<double>(cap)), 0.0) : -1.0;
    reject            = ties < reject ? ties : reject;
  }
  return {-static_cast<double>(INFINITY), reject};
}

/// The FP32 answer's own test, applied to a pair whose FP32 squared distance @p squared is known.
CUDF_HOST_DEVICE inline bool within_radius(float squared, float eps)
{
  return ::sqrtf(squared) <= eps;
}

/// The largest float T with within_radius(T, eps): sqrtf is monotone, so a squared distance D is
/// within the radius exactly when D <= T.
inline float squared_radius_limit(float eps)
{
  auto t = eps * eps;
  while (t > 0.f && !within_radius(t, eps)) {
    t = std::nextafter(t, 0.f);
  }
  while (t < std::numeric_limits<float>::max() &&
         within_radius(std::nextafter(t, std::numeric_limits<float>::infinity()), eps)) {
    t = std::nextafter(t, std::numeric_limits<float>::infinity());
  }
  return t;
}

}  // namespace sirius::vss::half_tier
