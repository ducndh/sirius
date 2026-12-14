/*
 * Copyright 2025, Sirius Contributors.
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

#include <cstdint>

namespace sirius::vss {

/// The FP32 squared distance that decides which centroid a row is nearest: the squared
/// differences summed in component order with one rounding per step, so the value is a function
/// of the two rows alone, the same on every device and in every kernel that calls it.
__device__ inline float direct_sq_distance(float const* a, float const* b, std::int64_t d)
{
  float acc = 0.f;
  for (std::int64_t j = 0; j < d; ++j) {
    float const e = a[j] - b[j];
    acc           = fmaf(e, e, acc);
  }
  return acc;
}

/// The inner-product counterpart: -2 a.b, the products summed in component order.
__device__ inline float direct_neg_dot2(float const* a, float const* b, std::int64_t d)
{
  float acc = 0.f;
  for (std::int64_t j = 0; j < d; ++j) {
    acc = fmaf(a[j], b[j], acc);
  }
  return -2.f * acc;
}

/// (distance, id) as one integer whose order is the distance's, then the lower id; a NaN
/// distance orders after every number.
__device__ inline unsigned long long distance_id_key(float v, std::int32_t id)
{
  unsigned bits = __float_as_uint(v);
  bits          = v != v ? 0xffffffffu : ((bits & 0x80000000u) ? ~bits : (bits | 0x80000000u));
  return (static_cast<unsigned long long>(bits) << 32) |
         static_cast<unsigned long long>(static_cast<std::uint32_t>(id));
}

}  // namespace sirius::vss
