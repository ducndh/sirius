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

#include "vss/cluster_fold.hpp"
#include "vss/cluster_lists.hpp"
#include "vss/half_tier.hpp"

#include <cudf/utilities/error.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <cub/device/device_scan.cuh>
#include <cub/device/device_segmented_sort.cuh>
#include <cub/device/device_select.cuh>
#include <thrust/iterator/counting_iterator.h>

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <optional>
#include <random>
#include <vector>

namespace sirius::vss {

namespace {

constexpr int kBlock = 256;

int grid_for(int64_t n)
{
  return static_cast<int>(std::max<int64_t>((n + kBlock - 1) / kBlock, 1));
}

__global__ void gather_rows_kernel(
  float const* src, int64_t dim, int64_t const* rows, int64_t m, float* out)
{
  auto const total = m * dim;
  for (int64_t p = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; p < total;
       p += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    auto const i = p / dim;
    out[p]       = src[rows[i] * dim + (p - i * dim)];
  }
}

// One thread per part row. The merged row is written back into the accumulator row it was
// read from, which is safe back to front: first count how many of the k survivors come from
// the accumulator, then fill positions k-1 .. 0 with the larger remaining head. Every write
// lands at or after the accumulator entry still to be read, so nothing is overwritten unread
// and no scratch row is needed.
__global__ void fold_topk_rows_kernel(float* acc_d,
                                      int64_t* acc_n,
                                      int64_t k,
                                      float const* part_d,
                                      int64_t const* part_n,
                                      int64_t part_width,
                                      int64_t k_eff,
                                      int64_t const* rows,
                                      int64_t m,
                                      int64_t id_base,
                                      int64_t const* id_map)
{
  auto const i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (i >= m) { return; }
  float* ad      = acc_d + rows[i] * k;
  int64_t* an    = acc_n + rows[i] * k;
  auto const* pd = part_d + i * part_width;
  auto const* pn = part_n + i * part_width;

  // Forward pass, reads only: ties go to the accumulator.
  int64_t ia = 0;
  int64_t ib = 0;
  while (ia + ib < k) {
    if (ib < k_eff && (ia >= k || pd[ib] < ad[ia])) {
      ++ib;
    } else {
      ++ia;
    }
  }
  if (ib == 0) { return; }

  // Backward pass: of the two heads, the later one in the forward order is written last. On a
  // tie that is the part's, mirroring the forward rule.
  for (int64_t p = k - 1; p >= 0; --p) {
    if (ia == 0 || (ib > 0 && pd[ib - 1] >= ad[ia - 1])) {
      --ib;
      ad[p] = pd[ib];
      an[p] = id_map != nullptr ? id_map[pn[ib]] : pn[ib] + id_base;
    } else {
      --ia;
      ad[p] = ad[ia];
      an[p] = an[ia];
    }
  }
}

// One warp per probe row, one lane per slice row: each lane takes a whole dot product, reading its
// row from a shared tile (rows padded to an odd word stride, so the lanes' reads fall in distinct
// banks) and the probe row from shared memory (one address, broadcast). Lanes meet only when a
// row beats the probe's current k-th: lane 0 keeps the top k and broadcasts its threshold.
// Wide: rows past what shared memory holds whole come a segment of seg_words at a time, one warp's
// worth of rows a tile, the probe rows segment by segment too, each lane's sum carried between.
template <bool F16, bool Wide = false>
__global__ void nearest_cluster_topk_kernel(nearest_task const* tasks,
                                            std::uint32_t const* compact,
                                            int64_t row_words,
                                            int64_t seg_words,
                                            int64_t tile_rows,
                                            void const* row_sq,
                                            int64_t const* routed_rows,
                                            std::uint32_t const* probes,
                                            void const* probe_sq,
                                            int64_t k,
                                            float* acc_d,
                                            int64_t* acc_n)
{
  constexpr int kMaxK          = 64;
  constexpr unsigned kFullMask = 0xffffffffu;
  extern __shared__ std::uint32_t smem[];
  auto const task     = tasks[blockIdx.x];
  int const warp      = static_cast<int>(threadIdx.x / 32);
  int const lane      = static_cast<int>(threadIdx.x % 32);
  int const n_warps   = static_cast<int>(blockDim.x / 32);
  auto const stride   = seg_words + 1;
  auto* probe_rows    = smem;
  auto* tile          = smem + n_warps * seg_words;
  bool const active   = warp < task.n_probes;
  int64_t const probe = active ? routed_rows[task.edge_begin + warp] : 0;
  auto* my_probe      = probe_rows + warp * seg_words;
  if (active && !Wide) {
    for (int64_t w = lane; w < row_words; w += 32) {
      my_probe[w] = probes[probe * row_words + w];
    }
  }
  float const qs = !active ? 0.f
                   : F16   ? static_cast<float const*>(probe_sq)[probe]
                           : static_cast<float>(static_cast<int32_t const*>(probe_sq)[probe]);

  float best_d[kMaxK];
  int64_t best_i[kMaxK];
  int filled      = 0;
  int worst_at    = 0;
  float thr       = INFINITY;  // admits everything until k are held, then the k-th distance
  auto const* src = compact + task.row_offset * row_words;
  for (int64_t r0 = 0; r0 < task.n_rows; r0 += tile_rows) {
    auto const rn = std::min<int64_t>(tile_rows, task.n_rows - r0);
    int wide_acc  = 0;
    if constexpr (Wide) {
      for (int64_t w0 = 0; w0 < row_words; w0 += seg_words) {
        auto const words = std::min<int64_t>(seg_words, row_words - w0);
        __syncthreads();
        if (active) {
          for (int64_t w = lane; w < words; w += 32) {
            my_probe[w] = probes[probe * row_words + w0 + w];
          }
        }
        for (int64_t i = threadIdx.x; i < rn * words; i += blockDim.x) {
          auto const r                     = i / words;
          tile[r * stride + i - r * words] = src[(r0 + r) * row_words + w0 + i - r * words];
        }
        __syncthreads();
        if (active && lane < rn) {
          auto const* row = tile + lane * stride;
          for (int64_t w = 0; w < words; ++w) {
            wide_acc = __dp4a(static_cast<int>(row[w]), static_cast<int>(my_probe[w]), wide_acc);
          }
        }
      }
    } else {
      __syncthreads();
      for (int64_t i = threadIdx.x; i < rn * row_words; i += blockDim.x) {
        auto const r                         = i / row_words;
        tile[r * stride + i - r * row_words] = src[r0 * row_words + i];
      }
      __syncthreads();
    }
    if (!active) { continue; }
    for (int64_t rb = 0; rb < rn; rb += 32) {
      auto const r  = rb + lane;
      bool const ok = r < rn;
      float s       = INFINITY;
      if (ok) {
        auto const* row = tile + r * stride;
        float dot;
        if constexpr (Wide) {
          dot = static_cast<float>(wide_acc);
        } else if constexpr (F16) {
          float acc = 0.f;
          for (int64_t w = 0; w < row_words; ++w) {
            std::uint32_t const a = row[w];
            std::uint32_t const b = my_probe[w];
            float2 const fa       = __half22float2(*reinterpret_cast<__half2 const*>(&a));
            float2 const fb       = __half22float2(*reinterpret_cast<__half2 const*>(&b));
            acc                   = fmaf(fa.x, fb.x, fmaf(fa.y, fb.y, acc));
          }
          dot = acc;
        } else {
          int acc = 0;
          for (int64_t w = 0; w < row_words; ++w) {
            acc = __dp4a(static_cast<int>(row[w]), static_cast<int>(my_probe[w]), acc);
          }
          dot = static_cast<float>(acc);
        }
        auto const id  = task.id_base + r0 + r;
        float const x2 = F16 ? static_cast<float const*>(row_sq)[id]
                             : static_cast<float>(static_cast<int32_t const*>(row_sq)[id]);
        s              = fmaxf(x2 - 2.f * dot + qs, 0.f);
      }
      unsigned mask = __ballot_sync(kFullMask, s < thr);
      while (mask != 0) {
        int const from = __ffs(mask) - 1;
        mask &= mask - 1;
        float const cs = __shfl_sync(kFullMask, s, from);
        if (lane == 0) {
          auto const cid = task.id_base + r0 + rb + from;
          if (filled < k) {
            best_d[filled] = cs;
            best_i[filled] = cid;
            ++filled;
            if (filled == k) {
              worst_at = 0;
              for (int i = 1; i < filled; ++i) {
                if (best_d[i] > best_d[worst_at]) { worst_at = i; }
              }
              thr = best_d[worst_at];
            }
          } else if (cs < thr) {
            best_d[worst_at] = cs;
            best_i[worst_at] = cid;
            worst_at         = 0;
            for (int i = 1; i < filled; ++i) {
              if (best_d[i] > best_d[worst_at]) { worst_at = i; }
            }
            thr = best_d[worst_at];
          }
        }
        thr = __shfl_sync(kFullMask, thr, 0);
      }
    }
  }
  if (!active || lane != 0) { return; }
  for (int i = 1; i < filled; ++i) {
    auto const d  = best_d[i];
    auto const id = best_i[i];
    int j         = i - 1;
    while (j >= 0 && best_d[j] > d) {
      best_d[j + 1] = best_d[j];
      best_i[j + 1] = best_i[j];
      --j;
    }
    best_d[j + 1] = d;
    best_i[j + 1] = id;
  }
  for (int i = 0; i < filled; ++i) {
    acc_d[probe * k + i] = best_d[i];
    acc_n[probe * k + i] = best_i[i];
  }
}

__global__ void remap_radius_edges_kernel(int64_t const* query_rows,
                                          int64_t const* rows,
                                          int32_t* left,
                                          int64_t* neighbors,
                                          int64_t n_edges,
                                          int64_t id_base,
                                          int64_t const* id_map)
{
  for (int64_t e = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; e < n_edges;
       e += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    left[e]      = static_cast<int32_t>(rows[query_rows[e]]);
    neighbors[e] = id_map != nullptr ? id_map[neighbors[e]] : neighbors[e] + id_base;
  }
}

__global__ void scatter_row_ids_kernel(int64_t const* dest,
                                       int64_t n,
                                       int64_t row_base,
                                       int64_t* row_ids)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    row_ids[dest != nullptr ? dest[i] : row_base + i] = row_base + i;
  }
}

template <typename T>
__global__ void scatter_rows_kernel(
  T const* src, int64_t width, int64_t const* dest, int64_t n, T* out)
{
  auto const total = n * width;
  for (int64_t p = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; p < total;
       p += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    auto const i                           = p / width;
    out[dest[i] * width + (p - i * width)] = src[p];
  }
}

// A nonzero component below 2^-63 in magnitude has a square
// below FP32's normal range, so the coding error the screen's limit is widened by could underflow.
__global__ void count_tiny_nonzero_kernel(float const* v, int64_t n, unsigned long long* out)
{
  unsigned long long bad = 0;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    auto const a = fabsf(v[i]);
    bad += a != 0.f && a < 0x1p-63f;
  }
  if (bad != 0) { atomicAdd(out, bad); }
}

__global__ void count_non_uint8_kernel(float const* v, int64_t n, unsigned long long* out)
{
  unsigned long long bad = 0;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    auto const x = v[i];
    bad += !(x >= 0.f && x <= 255.f && x == rintf(x));
  }
  if (bad != 0) { atomicAdd(out, bad); }
}

// Byte-valued lists are stored shifted to int8 (x - 128): L2 is invariant under the shift, and
// int8 is what the tensor-core GEMM multiplies exactly.
__global__ void narrow_to_shifted_int8_kernel(float const* in, int64_t n, int8_t* out)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    out[i] = static_cast<int8_t>(static_cast<int>(in[i]) - 128);
  }
}

__global__ void widen_shifted_int8_kernel(int8_t const* in, int64_t n, float* out)
{
  // Four bytes in, four floats out per thread: the widening runs at device bandwidth.
  auto const n4   = n / 4;
  auto const* in4 = reinterpret_cast<char4 const*>(in);
  auto* out4      = reinterpret_cast<float4*>(out);
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n4;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    auto const b = in4[i];
    out4[i]      = make_float4(b.x + 128.f, b.y + 128.f, b.z + 128.f, b.w + 128.f);
  }
  for (int64_t i = n4 * 4 + blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    out[i] = in[i] + 128.f;
  }
}

// |x|^2 of shifted int8 rows, exact in int32 (at most dim * 128^2), one warp per row.
__global__ void int8_row_sq_norms_kernel(int8_t const* x, int64_t rows, int64_t d, int32_t* out)
{
  auto const warps = static_cast<int64_t>(gridDim.x) * (blockDim.x / 32);
  auto const lane  = static_cast<int64_t>(threadIdx.x % 32);
  for (int64_t r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; r < rows; r += warps) {
    int32_t acc = 0;
    for (int64_t j = lane; j < d; j += 32) {
      int32_t const v = x[r * d + j];
      acc += v * v;
    }
    for (int offset = 16; offset > 0; offset /= 2) {
      acc += __shfl_xor_sync(0xffffffffu, acc, offset);
    }
    if (lane == 0) { out[r] = acc; }
  }
}

__global__ void float_row_sq_norms_kernel(
  float const* x, int64_t rows, int64_t d, float* out, unsigned int* max_bits)
{
  auto const warps = static_cast<int64_t>(gridDim.x) * (blockDim.x / 32);
  auto const lane  = static_cast<int64_t>(threadIdx.x % 32);
  for (int64_t r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; r < rows; r += warps) {
    float acc = 0.f;
    for (int64_t j = lane; j < d; j += 32) {
      float const v = x[r * d + j];
      acc           = fmaf(v, v, acc);
    }
    for (int offset = 16; offset > 0; offset /= 2) {
      acc += __shfl_xor_sync(0xffffffffu, acc, offset);
    }
    if (lane == 0) {
      out[r] = acc;
      // Non-negative floats order as their bit patterns.
      atomicMax(max_bits, __float_as_uint(acc));
    }
  }
}

__global__ void gather_bytes_kernel(
  uint8_t const* src, int64_t row_bytes, int64_t const* rows, int64_t m, uint8_t* out)
{
  auto const total = m * row_bytes;
  for (int64_t p = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; p < total;
       p += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    auto const i = p / row_bytes;
    out[p]       = src[rows[i] * row_bytes + (p - i * row_bytes)];
  }
}

__global__ void gather_int32_kernel(int32_t const* src,
                                    int64_t const* rows,
                                    int64_t m,
                                    int32_t* out)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < m;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    out[i] = src[rows[i]];
  }
}

__global__ void narrow_to_float16_kernel(float const* in, int64_t n, uint16_t* out)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    out[i] = __half_as_ushort(__float2half_rn(in[i]));
  }
}

__global__ void widen_float16_kernel(uint16_t const* in, int64_t n, float* out)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    out[i] = __half2float(__ushort_as_half(in[i]));
  }
}

// Order-preserving float <-> uint encoding, so atomicMin/atomicMax on the bits order the floats.
__device__ __forceinline__ unsigned int ordered_bits(float f)
{
  auto const b = __float_as_uint(f);
  return (b & 0x80000000u) != 0 ? ~b : (b | 0x80000000u);
}

// One thread per component, a block per span of rows: one atomic per (block, component).
__global__ void column_min_max_kernel(
  float const* x, int64_t rows, int64_t d, int64_t rows_per_block, unsigned* min_b, unsigned* max_b)
{
  auto const r0 = static_cast<int64_t>(blockIdx.x) * rows_per_block;
  auto const r1 = min(rows, r0 + rows_per_block);
  for (int64_t j = threadIdx.x; j < d; j += blockDim.x) {
    float lo = INFINITY, hi = -INFINITY;
    for (int64_t r = r0; r < r1; ++r) {
      float const v = x[r * d + j];
      lo            = fminf(lo, v);
      hi            = fmaxf(hi, v);
    }
    if (r1 > r0) {
      atomicMin(min_b + j, ordered_bits(lo));
      atomicMax(max_b + j, ordered_bits(hi));
    }
  }
}

// One warp per row.
__global__ void quantize_rows_int8_kernel(float const* x,
                                          int64_t rows,
                                          int64_t d,
                                          float const* offset,
                                          float scale,
                                          int8_t* out,
                                          float* row_error,
                                          unsigned* max_error_bits,
                                          float norm_slack)
{
  auto const warps = static_cast<int64_t>(gridDim.x) * (blockDim.x / 32);
  auto const lane  = static_cast<int64_t>(threadIdx.x % 32);
  float const inv  = 1.f / scale;
  // Rounded up so the float sum cannot understate the error it bounds: each lane's chain of d / 32
  // terms and the 5 additions between lanes, at most (d / 32 + 5) 2^-24 of the sum, plus the sqrt
  // and the products here.
  float const round_up = 1.f + fmaxf(1e-6f, static_cast<float>(d / 32 + 8) * 5.9604645e-8f);
  for (int64_t r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; r < rows; r += warps) {
    float err = 0.f, sq = 0.f;
    for (int64_t j = lane; j < d; j += 32) {
      float const v  = x[r * d + j];
      float const q  = fminf(fmaxf(rintf((v - offset[j]) * inv), -127.f), 127.f);
      out[r * d + j] = static_cast<int8_t>(q);
      float const e  = v - fmaf(scale, q, offset[j]);
      err            = fmaf(e, e, err);
      sq             = fmaf(v, v, sq);
    }
    for (int o = 16; o > 0; o /= 2) {
      err += __shfl_xor_sync(0xffffffffu, err, o);
      sq += __shfl_xor_sync(0xffffffffu, sq, o);
    }
    if (lane == 0) {
      float const e = (sqrtf(err) + norm_slack * sqrtf(sq)) * round_up;
      if (row_error != nullptr) { row_error[r] = e; }
      if (max_error_bits != nullptr) { atomicMax(max_error_bits, __float_as_uint(e)); }
    }
  }
}

__global__ void int8_code_limit_kernel(float const* bound,
                                       float const* probe_error,
                                       float code_error,
                                       float scale,
                                       int64_t n,
                                       float* limit,
                                       bool lower)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float const b = bound[i];
    if (!(b < INFINITY)) {
      limit[i] = INFINITY;
      continue;
    }
    if (lower) {
      float const reach = (sqrtf(fmaxf(b, 0.f)) - probe_error[i] - code_error) / scale;
      limit[i] = reach > 0.f && reach < INFINITY ? reach * reach * (1.f - 1e-6f) : -INFINITY;
      continue;
    }
    // A row outside FP32's squares leaves a NaN error: nothing is known, so nothing is dropped.
    float const reach = (sqrtf(fmaxf(b, 0.f)) + probe_error[i] + code_error) / scale;
    limit[i]          = reach >= 0.f ? reach * reach * (1.f + 1e-6f) : INFINITY;
  }
}

// |half(x)|^2 per row, with the row's rounding error |x - half(x)|: to row_error[r] and/or into
// *max_error_bits, and the largest |half(x)|^2 into *max_norm_bits (all non-negative floats' bits).
// The error is exactly zero for a row that equals its half copy and positive for any other.
__global__ void mark_rows_past_half_range_kernel(float const* sq, float* row_error, int64_t rows)
{
  for (int64_t r = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; r < rows;
       r += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    if (!(sqrtf(sq[r]) < 65504.f && row_error[r] < INFINITY)) { row_error[r] = INFINITY; }
  }
}

__global__ void half_rows_norms_kernel(float const* x,
                                       uint16_t const* h,
                                       int64_t rows,
                                       int64_t d,
                                       float* sq,
                                       float* row_error,
                                       unsigned* max_error_bits,
                                       unsigned* max_norm_bits)
{
  auto const warps = static_cast<int64_t>(gridDim.x) * (blockDim.x / 32);
  auto const lane  = static_cast<int64_t>(threadIdx.x % 32);
  for (int64_t r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; r < rows; r += warps) {
    float acc = 0.f, err = 0.f;
    int inexact = 0;
    for (int64_t j = lane; j < d; j += 32) {
      float const v = __half2float(__ushort_as_half(h[r * d + j]));
      float const e = x[r * d + j] - v;
      acc           = fmaf(v, v, acc);
      err           = fmaf(e, e, err);
      // The difference of two floats is exact, so it is zero only for equal values.
      inexact |= e != 0.f ? 1 : 0;
    }
    for (int o = 16; o > 0; o /= 2) {
      acc += __shfl_xor_sync(0xffffffffu, acc, o);
      err += __shfl_xor_sync(0xffffffffu, err, o);
      inexact |= __shfl_xor_sync(0xffffffffu, inexact, o);
    }
    if (lane == 0) {
      sq[r] = acc;
      // A difference below 2^-75 squares to a denormal or to nothing: each term may lose up to
      // 2^-149, the sum's root up to sqrt(d) 2^-74.5. A row with any inexact value gets that
      // much more, so its error is zero only when the row equals its half copy.
      float const e = sqrtf(err) * (1.f + 1e-6f) +
                      (inexact != 0 ? sqrtf(static_cast<float>(d)) * 0x1p-74f : 0.f);
      if (row_error != nullptr) { row_error[r] = e; }
      if (max_error_bits != nullptr) { atomicMax(max_error_bits, __float_as_uint(e)); }
      if (max_norm_bits != nullptr) { atomicMax(max_norm_bits, __float_as_uint(acc)); }
    }
  }
}

// The inner-product join's distance is D(q, x) = -2 q.x. Its FP16 filter computes F = -2 times the
// FP32 sum of half(q)_i half(x)_i (the kernels' |half(q)|^2 + |half(x)|^2 - 2 dot with both norms
// passed as zero), and its re-score R = -2 times the FP32 sum of q_i x_i. With qn = |half(q)|,
// e_q = |q - half(q)|, e_x <= row_error and |half(x)| <= row_norm:
//   |D(half(q), half(x)) - D(q, x)| <= 2 (qn e_x + e_q |x|) <= 2 (qn e_x + e_q (row_norm + e_x))
// by Cauchy-Schwarz (in place of L2's triangle inequality), the filter's FP32 sum is within
// 2 d 2^-24 qn row_norm of the rounded pair's dot (twice the textbook bound, as for L2: the
// tensor cores' order is unspecified) and the re-score's within d 2^-24 |q| |x|. So |F - R| is at
// most the slack below, and a pair with R <= b has F <= b + slack. Widened by 1e-5 for the FP32
// arithmetic computing it.
__device__ __forceinline__ float inner_product_half_slack(
  float qn, float e_q, float row_error, float row_norm, float d)
{
  float const x_reach = row_norm + row_error;
  return 2.f * (qn * row_error + e_q * x_reach + 3.f * d * 5.9604645e-8f * (qn + e_q) * x_reach) *
         (1.f + 1e-5f);
}

// FP16 rows are compared as |half(q)|^2 + |half(x)|^2 - 2 half(q).half(x) in FP32; that is the
// squared distance of the rounded pair up to the FP32 sums' error, at most
// 2 d 2^-24 (|half(q)| + max |half(x)|)^2 (twice the textbook bound: the tensor cores' order is
// unspecified). The rounded pair is within e_q + e_x of the true one by the triangle inequality.
__global__ void float16_bound_limit_kernel(float const* bound,
                                           float const* probe_sq,
                                           float const* probe_error,
                                           float row_error,
                                           float row_norm,
                                           int64_t d,
                                           int64_t n,
                                           float* limit,
                                           bool lower,
                                           bool inner_product)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float const b = bound[i];
    if (!(b < INFINITY)) {
      limit[i] = INFINITY;
      continue;
    }
    if (inner_product) {
      float const s = inner_product_half_slack(
        sqrtf(probe_sq[i]), probe_error[i], row_error, row_norm, static_cast<float>(d));
      limit[i] = lower ? b - s - 1e-6f * (fabsf(b) + s) : b + s + 1e-6f * (fabsf(b) + s);
      continue;
    }
    float const norms = sqrtf(probe_sq[i]) + row_norm;
    float const sums  = 2.f * static_cast<float>(d) * 5.9604645e-8f * norms * norms;
    if (lower) {
      float const reach = sqrtf(fmaxf(b, 0.f)) - probe_error[i] - row_error;
      limit[i]          = reach > 0.f ? (reach * reach - sums) * (1.f - 1e-6f) : -INFINITY;
      continue;
    }
    float const reach = sqrtf(fmaxf(b, 0.f)) + probe_error[i] + row_error;
    limit[i]          = (reach * reach + sums) * (1.f + 1e-6f);
  }
}

// A finite INT8 code distance b as an FP32 bound (see int8_seed_upper_bound): the decoded pair is
// within probe_error + code_error of the true one, and the code distance is scale^-2 times the
// decoded pair's squared distance, exactly (int32 dot products).
__device__ __forceinline__ float int8_upper_bound_of(float b,
                                                     float probe_error,
                                                     float code_error,
                                                     float scale)
{
  float const reach = scale * sqrtf(fmaxf(b, 0.f)) + probe_error + code_error;
  return reach >= 0.f ? reach * reach * (1.f + 1e-6f) : INFINITY;
}

// A finite FP16-computed distance b as an FP32 bound (see float16_seed_upper_bound): the FP32
// sums' error of float16_bound_limit_kernel, then the triangle inequality the other way.
__device__ __forceinline__ float float16_upper_bound_of(float b,
                                                        float probe_sq,
                                                        float probe_error,
                                                        float row_error,
                                                        float row_norm,
                                                        float d,
                                                        bool inner_product)
{
  if (inner_product) {
    float const s = inner_product_half_slack(sqrtf(probe_sq), probe_error, row_error, row_norm, d);
    return b + s + 1e-6f * (fabsf(b) + s);
  }
  float const norms = sqrtf(probe_sq) + row_norm;
  float const sums  = 2.f * d * 5.9604645e-8f * norms * norms;
  float const reach = sqrtf(fmaxf(b + sums, 0.f)) + probe_error + row_error;
  return reach * reach * (1.f + 1e-6f);
}

__global__ void half_interval_upper_kernel(float* d,
                                           int64_t const* ids,
                                           int64_t id_base,
                                           float const* row_error,
                                           float error,
                                           float widening,
                                           int64_t n,
                                           int32_t const* rows,
                                           float const* probe_error)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float const b = d[i];
    if (!(b < INFINITY) || (ids != nullptr && ids[i] < 0)) { continue; }
    float e = row_error != nullptr ? row_error[ids[i] - id_base] : error;
    if (probe_error != nullptr) { e += probe_error[rows != nullptr ? rows[i] : i]; }
    if (e == 0.f) { continue; }
    float const reach = (sqrtf(fmaxf(b, 0.f)) + e) * (1.f + widening);
    // An error that is not a number (a value outside half's range) bounds nothing.
    d[i] = reach >= 0.f ? reach * reach : INFINITY;
  }
}

__global__ void half_radius_verdicts_kernel(float const* d,
                                            int64_t const* ids,
                                            int64_t id_base,
                                            float const* row_error,
                                            int32_t const* rows,
                                            float const* probe_error,
                                            double widening,
                                            float eps,
                                            half_tier::bound bound,
                                            bool open_in,
                                            uint8_t* verdict,
                                            int64_t n)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float e = row_error[ids[i] - id_base];
    if (probe_error != nullptr) { e += probe_error[rows[i]]; }
    half_tier::verdict v;
    if (e == 0.f) {
      v = half_tier::within_radius(d[i], eps) ? half_tier::verdict::in : half_tier::verdict::out;
    } else {
      v = half_tier::decide(half_tier::interval_of(d[i], e, widening), bound);
      if (open_in && v == half_tier::verdict::in) { v = half_tier::verdict::open; }
    }
    verdict[i] = static_cast<uint8_t>(v);
  }
}

__global__ void half_cap_limit_kernel(
  float* limit, float const* cap, float error, float widening, int64_t n, float const* probe_error)
{
  for (int64_t r = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; r < n;
       r += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float const c = cap[r];
    if (!(c < INFINITY)) { continue; }
    if (c <= 0.f) {
      limit[r] = -1.f;
      continue;
    }
    float e = error;
    if (probe_error != nullptr) { e += probe_error[r]; }
    float keep = nextafterf(c, 0.f);
    if (e != 0.f) {
      float const reach = (sqrtf(c) + e) * (1.f + widening);
      keep              = reach * reach;
    }
    limit[r] = fminf(limit[r], keep);
  }
}

__global__ void scatter_floats_kernel(float* dst, int32_t const* at, float const* values, int64_t m)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < m;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    dst[at[i]] = values[i];
  }
}

__global__ void int8_seed_upper_bound_kernel(
  float* bound, float const* probe_error, float code_error, float scale, int64_t n)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float const b = bound[i];
    if (!(b < INFINITY)) { continue; }
    bound[i] = int8_upper_bound_of(b, probe_error[i], code_error, scale);
  }
}

__global__ void float16_seed_upper_bound_kernel(float* bound,
                                                float const* probe_sq,
                                                float const* probe_error,
                                                float row_error,
                                                float row_norm,
                                                int64_t d,
                                                int64_t n,
                                                bool inner_product)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float const b = bound[i];
    if (!(b < INFINITY)) { continue; }
    bound[i] = float16_upper_bound_of(
      b, probe_sq[i], probe_error[i], row_error, row_norm, static_cast<float>(d), inner_product);
  }
}

// One warp per row r, whose candidates' codes are by_row[before[r] .. before[r + 1]) in no order,
// and whose accumulator acc[r k ...] holds k re-scored FP32 distances nearest first (+inf for a
// miss). With c_(1) <= c_(2) <= ... the codes in order and U_r the code-to-FP32 bound the seeds
// use: no candidate repeats a pair the accumulator holds, so the j best candidates and the k - j
// best accumulator entries are k distinct pairs within max(acc_(k-j), U_r(c_(j))) of r, and the
// smallest of that over j, and bound[r] (already a bound), bounds r's k-th distance. The codes are
// taken in order a distinct value at a time (a warp minimum past the last, then how many equal it),
// and only while U_r(c_(j)) can still lower the bound: it and acc_(k-j)'s successors only grow from
// there.
__global__ void gap_rescore_bound_kernel(float const* by_row,
                                         int64_t const* before,
                                         float const* acc,
                                         int64_t n_rows,
                                         int64_t k,
                                         float const* bound,
                                         code_bound_terms const terms,
                                         float* out)
{
  int const lane   = threadIdx.x % 32;
  auto const warps = static_cast<int64_t>(gridDim.x) * (blockDim.x / 32);
  for (int64_t r = blockIdx.x * static_cast<int64_t>(blockDim.x / 32) + threadIdx.x / 32;
       r < n_rows;
       r += warps) {
    float best    = fminf(bound[r], acc[r * k + k - 1]);
    auto const s  = before[r];
    auto const nr = before[r + 1] - s;
    int64_t j     = 0;  // codes taken so far
    float last    = -INFINITY;
    while (j < k && j < nr) {
      // The smallest code above the last one taken, and how many candidates hold it.
      float m = INFINITY;
      for (int64_t i = lane; i < nr; i += 32) {
        float const c = by_row[s + i];
        if (c > last && c < m) { m = c; }
      }
      for (int o = 16; o > 0; o /= 2) {
        m = fminf(m, __shfl_xor_sync(0xffffffffu, m, o));
      }
      if (!(m < INFINITY)) { break; }
      int t = 0;
      for (int64_t i = lane; i < nr; i += 32) {
        t += by_row[s + i] == m;
      }
      for (int o = 16; o > 0; o /= 2) {
        t += __shfl_xor_sync(0xffffffffu, t, o);
      }
      float const u = terms.int8
                        ? int8_upper_bound_of(m, terms.probe_error[r], terms.row_error, terms.scale)
                        : float16_upper_bound_of(m,
                                                 terms.probe_sq[r],
                                                 terms.probe_error[r],
                                                 terms.row_error,
                                                 terms.row_norm,
                                                 static_cast<float>(terms.d),
                                                 terms.inner_product);
      if (!(u < best)) { break; }
      // c_(j + 1) = ... = c_(j + t) = m; of those positions the last one pairs with the nearest
      // accumulator entry, so it gives the smallest max.
      auto const cap = k < nr ? k : nr;
      j              = j + t < cap ? j + t : cap;
      float const a  = j < k ? acc[r * k + k - 1 - j] : -INFINITY;
      best           = fminf(best, fmaxf(a, u));
      last           = m;
    }
    if (lane == 0) { out[r] = best; }
  }
}

// gap_rescore_bound_kernel's bound with each row's codes sorted ascending (a NaN or -inf code as
// +inf, so it is never one of the j best: that kernel never takes one either). Every
// j = 1..min(k, n_r) gives its own term max(acc_(k-j), U_r(c_(j))): the first j sorted codes are
// j distinct pairs with codes <= c_(j). A run of equal codes is covered by its last position, as
// there, and the others only add terms that bound the k-th too. A NaN U_r(c_(j)) gives no term
// (fmaxf would return acc_(k-j), a bound on k - j pairs only), where that kernel stops.
// O(min(k, n_r)) a row instead of O(min(k, n_r) n_r).
__global__ void gap_rescore_bound_sorted_kernel(float const* sorted,
                                                int64_t const* before,
                                                float const* acc,
                                                int64_t n_rows,
                                                int64_t k,
                                                float const* bound,
                                                code_bound_terms const terms,
                                                float* out)
{
  int const lane   = threadIdx.x % 32;
  auto const warps = static_cast<int64_t>(gridDim.x) * (blockDim.x / 32);
  for (int64_t r = blockIdx.x * static_cast<int64_t>(blockDim.x / 32) + threadIdx.x / 32;
       r < n_rows;
       r += warps) {
    float best     = lane == 0 ? fminf(bound[r], acc[r * k + k - 1]) : INFINITY;
    auto const s   = before[r];
    auto const nr  = before[r + 1] - s;
    auto const cap = k < nr ? k : nr;
    for (int64_t j = lane + 1; j <= cap; j += 32) {
      float const c = sorted[s + j - 1];
      if (!(c < INFINITY)) { break; }
      float const u = terms.int8
                        ? int8_upper_bound_of(c, terms.probe_error[r], terms.row_error, terms.scale)
                        : float16_upper_bound_of(c,
                                                 terms.probe_sq[r],
                                                 terms.probe_error[r],
                                                 terms.row_error,
                                                 terms.row_norm,
                                                 static_cast<float>(terms.d),
                                                 terms.inner_product);
      float const a = j < k ? acc[r * k + k - 1 - j] : -INFINITY;
      best          = fminf(best, u < a ? a : u);
    }
    for (int o = 16; o > 0; o /= 2) {
      best = fminf(best, __shfl_xor_sync(0xffffffffu, best, o));
    }
    if (lane == 0) { out[r] = best; }
  }
}

__global__ void non_finite_to_inf_kernel(float* v, int64_t n)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    if (!(v[i] > -INFINITY)) { v[i] = INFINITY; }
  }
}

// One warp per row r: the k smallest of its old codes acc[r k ...], in order, and its new codes
// by_row[before[r] .. before[r + 1]), in no order, a distinct new value at a time as in
// gap_rescore_bound_kernel. Lane 0 writes them to out[r k ...]; bound[r] falls to U_r of the k-th.
__global__ void code_topk_merge_kernel(float const* by_row,
                                       int64_t const* before,
                                       float const* acc,
                                       int64_t n_rows,
                                       int64_t k,
                                       code_bound_terms const terms,
                                       float* out,
                                       float* bound)
{
  int const lane   = threadIdx.x % 32;
  auto const warps = static_cast<int64_t>(gridDim.x) * (blockDim.x / 32);
  for (int64_t r = blockIdx.x * static_cast<int64_t>(blockDim.x / 32) + threadIdx.x / 32;
       r < n_rows;
       r += warps) {
    auto const s  = before[r];
    auto const nr = before[r + 1] - s;
    int64_t a = 0, t = 0;
    float last = -INFINITY;
    float m    = INFINITY;
    int count  = 0;
    bool fresh = false;
    float kth  = INFINITY;
    while (t < k) {
      if (!fresh) {
        m = INFINITY;
        for (int64_t i = lane; i < nr; i += 32) {
          float const c = by_row[s + i];
          if (c > last && c < m) { m = c; }
        }
        for (int o = 16; o > 0; o /= 2) {
          m = fminf(m, __shfl_xor_sync(0xffffffffu, m, o));
        }
        count = 0;
        if (m < INFINITY) {
          for (int64_t i = lane; i < nr; i += 32) {
            count += by_row[s + i] == m;
          }
          for (int o = 16; o > 0; o /= 2) {
            count += __shfl_xor_sync(0xffffffffu, count, o);
          }
        }
        fresh = true;
      }
      float const old = a < k ? acc[r * k + a] : INFINITY;
      if (old <= m) {
        if (lane == 0) { out[r * k + t] = old; }
        kth = old;
        ++t;
        if (a < k) { ++a; }
      } else {
        for (int c = 0; c < count && t < k; ++c, ++t) {
          if (lane == 0) { out[r * k + t] = m; }
        }
        kth   = m;
        last  = m;
        fresh = false;
      }
    }
    if (lane == 0 && kth < INFINITY) {
      float const u =
        terms.int8 ? int8_upper_bound_of(kth, terms.probe_error[r], terms.row_error, terms.scale)
                   : float16_upper_bound_of(kth,
                                            terms.probe_sq[r],
                                            terms.probe_error[r],
                                            terms.row_error,
                                            terms.row_norm,
                                            static_cast<float>(terms.d),
                                            terms.inner_product);
      bound[r] = fminf(bound[r], u);
    }
  }
}

__global__ void gap_count_kernel(int32_t const* rows, int64_t n, int32_t* per_row)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    atomicAdd(per_row + rows[i], 1);
  }
}

// Each code to its row's range, counting the row's count back down to zero.
__global__ void gap_scatter_kernel(int32_t const* rows,
                                   float const* codes,
                                   int64_t n,
                                   int64_t const* before,
                                   int32_t* per_row,
                                   float* by_row)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    auto const r                                      = rows[i];
    by_row[before[r] + atomicSub(per_row + r, 1) - 1] = codes[i];
  }
}

/// Whether gap_rescore_bound() sorts each row's codes. Sorted, a row costs a segmented sort and
/// min(k, n_r) terms; the selection takes up to min(k, n_r) passes over the row, so it is cheaper
/// only for a small k. SIRIUS_VSS_GAP_SORT=0 always selects, =1 always sorts; unset or empty, k
/// decides.
bool gap_sorts_codes(int64_t k)
{
  constexpr int64_t kSortFromK = 128;
  auto const* sort_env         = std::getenv("SIRIUS_VSS_GAP_SORT");
  int const sort_setting =
    sort_env == nullptr || sort_env[0] == '\0' ? -1 : (sort_env[0] == '0' ? 0 : 1);
  return sort_setting == 1 || (sort_setting == -1 && k >= kSortFromK);
}

/// Triples keep_within_row_limit() compacts at once.
constexpr int64_t kKeepPiecePairs = int64_t{1} << 24;

struct within_row_limit {
  int32_t const* rows;
  float const* codes;
  float const* limit;
  __device__ bool operator()(int64_t i) const { return codes[i] <= limit[rows[i]]; }
};

__global__ void gap_take_kernel(int64_t const* picked,
                                int64_t n,
                                int32_t const* rows,
                                int64_t const* ids,
                                float const* codes,
                                int32_t* out_rows,
                                int64_t* out_ids,
                                float* out_codes)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    auto const src = picked[i];
    out_rows[i]    = rows[src];
    out_ids[i]     = ids[src];
    out_codes[i]   = codes[src];
  }
}

__global__ void gap_row_counts_kernel(int32_t const* rows,
                                      float const* codes,
                                      int64_t n,
                                      float const* limit,
                                      int32_t* total,
                                      int32_t* kept)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    atomicAdd(total + rows[i], 1);
    if (codes[i] <= limit[rows[i]]) { atomicAdd(kept + rows[i], 1); }
  }
}

// Per row with candidates, what the literal m k rule (re-score the first m k when c_(m k) is past
// the limit, m = 2 then 4, else all) does, given that the limit keeps j of the row's n: slots
// [rows, n < 2k, m = 2, m = 4, fallback, re-scored by the literal rule].
__global__ void gap_stats_kernel(
  int32_t const* total, int32_t const* kept, int64_t n_rows, int64_t k, unsigned long long* out)
{
  for (int64_t r = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; r < n_rows;
       r += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    auto const n = static_cast<int64_t>(total[r]);
    if (n == 0) { continue; }
    auto const j = static_cast<int64_t>(kept[r]);
    int slot     = 4;
    auto literal = n;
    if (n < 2 * k) {
      slot = 1;
    } else if (j < 2 * k) {
      slot = 2, literal = 2 * k;
    } else if (n >= 4 * k && j < 4 * k) {
      slot = 3, literal = 4 * k;
    }
    atomicAdd(out, 1ull);
    atomicAdd(out + slot, 1ull);
    atomicAdd(out + 5, static_cast<unsigned long long>(literal));
  }
}

__global__ void fill_list_offsets_kernel(int32_t* out, int64_t n, int64_t dim)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i <= n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    out[i] = static_cast<int32_t>(i * dim);
  }
}

}  // namespace

void scatter_row_ids(
  int64_t const* dest, int64_t n, int64_t row_base, int64_t* row_ids, ::cuda::stream_ref stream)
{
  if (n == 0) { return; }
  auto const grid = std::min(grid_for(n), 65535);
  scatter_row_ids_kernel<<<grid, kBlock, 0, stream.get()>>>(dest, n, row_base, row_ids);
  CUDF_CHECK_CUDA(stream.get());
}

void scatter_rows(std::byte const* src,
                  int64_t row_bytes,
                  int64_t const* dest,
                  int64_t n,
                  std::byte* out,
                  ::cuda::stream_ref stream)
{
  if (n == 0 || row_bytes == 0) { return; }
  // Whole words when the rows are made of them, which every encoding but an odd-width UINT8 is.
  auto const words = row_bytes % 4 == 0 && reinterpret_cast<std::uintptr_t>(src) % 4 == 0 &&
                     reinterpret_cast<std::uintptr_t>(out) % 4 == 0;
  if (words) {
    auto const width = row_bytes / 4;
    scatter_rows_kernel<uint32_t>
      <<<std::min(grid_for(n * width), 65535), kBlock, 0, stream.get()>>>(
        reinterpret_cast<uint32_t const*>(src), width, dest, n, reinterpret_cast<uint32_t*>(out));
  } else {
    scatter_rows_kernel<uint8_t>
      <<<std::min(grid_for(n * row_bytes), 65535), kBlock, 0, stream.get()>>>(
        reinterpret_cast<uint8_t const*>(src), row_bytes, dest, n, reinterpret_cast<uint8_t*>(out));
  }
  CUDF_CHECK_CUDA(stream.get());
}

void count_tiny_nonzero(float const* values,
                        int64_t n,
                        unsigned long long* out,
                        rmm::cuda_stream_view stream)
{
  if (n == 0) { return; }
  count_tiny_nonzero_kernel<<<std::min(grid_for(n), 4096), kBlock, 0, stream.get()>>>(
    values, n, out);
  CUDF_CHECK_CUDA(stream.get());
}

void count_non_uint8(float const* values,
                     int64_t n,
                     unsigned long long* out,
                     ::cuda::stream_ref stream)
{
  if (n == 0) { return; }
  count_non_uint8_kernel<<<std::min(grid_for(n), 4096), kBlock, 0, stream.get()>>>(values, n, out);
  CUDF_CHECK_CUDA(stream.get());
}

void narrow_to_shifted_int8(float const* in, int64_t n, int8_t* out, ::cuda::stream_ref stream)
{
  if (n == 0) { return; }
  narrow_to_shifted_int8_kernel<<<std::min(grid_for(n), 65535), kBlock, 0, stream.get()>>>(
    in, n, out);
  CUDF_CHECK_CUDA(stream.get());
}

void widen_shifted_int8(int8_t const* in, int64_t n, float* out, ::cuda::stream_ref stream)
{
  if (n == 0) { return; }
  // char4/float4 access needs 4- and 16-byte alignment; the callers' buffers start at
  // allocation boundaries and chunks start on whole rows of a dim that is a multiple of 4.
  CUDF_EXPECTS(
    reinterpret_cast<uintptr_t>(in) % 4 == 0 && reinterpret_cast<uintptr_t>(out) % 16 == 0,
    "widen_shifted_int8: misaligned buffers");
  widen_shifted_int8_kernel<<<std::min(grid_for(n / 4 + 1), 65535), kBlock, 0, stream.get()>>>(
    in, n, out);
  CUDF_CHECK_CUDA(stream.get());
}

void int8_row_sq_norms(
  int8_t const* x, int64_t rows, int64_t d, int32_t* out, ::cuda::stream_ref stream)
{
  if (rows == 0) { return; }
  auto const grid = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
  int8_row_sq_norms_kernel<<<grid, kBlock, 0, stream.get()>>>(x, rows, d, out);
  CUDF_CHECK_CUDA(stream.get());
}

void float_row_sq_norms(float const* x,
                        int64_t rows,
                        int64_t d,
                        float* out,
                        unsigned int* max_bits,
                        ::cuda::stream_ref stream)
{
  if (rows == 0) { return; }
  auto const grid = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
  float_row_sq_norms_kernel<<<grid, kBlock, 0, stream.get()>>>(x, rows, d, out, max_bits);
  CUDF_CHECK_CUDA(stream.get());
}

void gather_bytes(void const* src,
                  int64_t row_bytes,
                  int64_t const* rows,
                  int64_t m,
                  void* out,
                  ::cuda::stream_ref stream)
{
  if (m == 0) { return; }
  gather_bytes_kernel<<<std::min(grid_for(m * row_bytes), 65535), kBlock, 0, stream.get()>>>(
    static_cast<uint8_t const*>(src), row_bytes, rows, m, static_cast<uint8_t*>(out));
  CUDF_CHECK_CUDA(stream.get());
}

void gather_int32(
  int32_t const* src, int64_t const* rows, int64_t m, int32_t* out, ::cuda::stream_ref stream)
{
  if (m == 0) { return; }
  gather_int32_kernel<<<std::min(grid_for(m), 65535), kBlock, 0, stream.get()>>>(src, rows, m, out);
  CUDF_CHECK_CUDA(stream.get());
}

void narrow_to_float16(float const* in, int64_t n, uint16_t* out, ::cuda::stream_ref stream)
{
  if (n == 0) { return; }
  narrow_to_float16_kernel<<<std::min(grid_for(n), 65535), kBlock, 0, stream.get()>>>(in, n, out);
  CUDF_CHECK_CUDA(stream.get());
}

void widen_float16(uint16_t const* in, int64_t n, float* out, ::cuda::stream_ref stream)
{
  if (n == 0) { return; }
  widen_float16_kernel<<<std::min(grid_for(n), 65535), kBlock, 0, stream.get()>>>(in, n, out);
  CUDF_CHECK_CUDA(stream.get());
}

void column_min_max(float const* x,
                    int64_t rows,
                    int64_t d,
                    unsigned int* min_bits,
                    unsigned int* max_bits,
                    ::cuda::stream_ref stream)
{
  if (rows == 0) { return; }
  constexpr int64_t kRowsPerBlock = 4096;
  auto const blocks               = static_cast<int>((rows + kRowsPerBlock - 1) / kRowsPerBlock);
  column_min_max_kernel<<<blocks, 128, 0, stream.get()>>>(
    x, rows, d, kRowsPerBlock, min_bits, max_bits);
  CUDF_CHECK_CUDA(stream.get());
}

float decode_ordered_float(unsigned int bits)
{
  unsigned int const b = (bits & 0x80000000u) != 0 ? (bits & 0x7fffffffu) : ~bits;
  float f;
  std::memcpy(&f, &b, sizeof(f));
  return f;
}

std::vector<double> random_rotation_f64(int64_t d, std::uint64_t seed)
{
  std::mt19937_64 gen{seed};
  std::normal_distribution<double> normal{0.0, 1.0};
  std::vector<double> m(static_cast<std::size_t>(d * d));
  for (int64_t i = 0; i < d; ++i) {
    double* row = m.data() + i * d;
    // Redrawn in the (never seen) case that the row falls inside the span of the earlier ones.
    for (double norm = 0; norm < 1e-6;) {
      for (int64_t j = 0; j < d; ++j) {
        row[j] = normal(gen);
      }
      // Modified Gram-Schmidt, twice, against the rows already made orthonormal.
      for (int pass = 0; pass < 2; ++pass) {
        for (int64_t p = 0; p < i; ++p) {
          double const* prev = m.data() + p * d;
          double dot         = 0;
          for (int64_t j = 0; j < d; ++j) {
            dot += row[j] * prev[j];
          }
          for (int64_t j = 0; j < d; ++j) {
            row[j] -= dot * prev[j];
          }
        }
      }
      norm = 0;
      for (int64_t j = 0; j < d; ++j) {
        norm += row[j] * row[j];
      }
      norm = std::sqrt(norm);
      if (norm >= 1e-6) {
        for (int64_t j = 0; j < d; ++j) {
          row[j] /= norm;
        }
      }
    }
  }
  return m;
}

std::vector<float> random_rotation(int64_t d, std::uint64_t seed)
{
  auto const m = random_rotation_f64(d, seed);
  return std::vector<float>(m.begin(), m.end());
}

namespace {

__device__ __forceinline__ std::uint64_t splitmix64(std::uint64_t z)
{
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

// Box-Muller over two hashes of the element's index, so a draw does not depend on the launch.
__global__ void gaussian_doubles_kernel(double* out, int64_t n, std::uint64_t seed)
{
  constexpr std::uint64_t kGolden = 0x9e3779b97f4a7c15ull;
  for (int64_t e = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; e < n;
       e += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    auto const i   = static_cast<std::uint64_t>(e);
    auto const h0  = splitmix64(seed + (2 * i + 1) * kGolden);
    auto const h1  = splitmix64(seed + (2 * i + 2) * kGolden);
    double const u = (static_cast<double>(h0 >> 11) + 1.0) * 0x1p-53;  // (0, 1]
    double const v = static_cast<double>(h1 >> 11) * 0x1p-53;
    out[e]         = sqrt(-2.0 * log(u)) * cos(6.283185307179586 * v);
  }
}

__global__ void narrow_doubles_kernel(double const* in, int64_t n, float* out)
{
  for (int64_t e = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; e < n;
       e += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    out[e] = static_cast<float>(in[e]);
  }
}

__global__ void widen_floats_kernel(float const* in, int64_t n, double* out)
{
  for (int64_t e = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; e < n;
       e += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    out[e] = static_cast<double>(in[e]);
  }
}

constexpr int kDgemmTile = 64;
constexpr int kDgemmStep = 16;

// out[i, j] = sum_k a[i, k] b(j, k), or base[i, j] minus that: b(j, k) is b[j, k] with kBRows, else
// b[k, j]. Every output is one fma chain in k order whatever the tile, launch or stream, so the
// result is the same for the same arguments, which cuBLAS does not promise (see
// rotate_rows_kernel).
template <bool kBRows>
__global__ void __launch_bounds__(256) dgemm_tile_kernel(double const* a,
                                                         int64_t a_pitch,
                                                         int64_t rows,
                                                         double const* b,
                                                         int64_t b_pitch,
                                                         int64_t cols,
                                                         int64_t depth,
                                                         double const* base,
                                                         int64_t base_pitch,
                                                         double* out,
                                                         int64_t out_pitch)
{
  __shared__ double as[kDgemmStep][kDgemmTile], bs[kDgemmStep][kDgemmTile];
  auto const row0  = static_cast<int64_t>(blockIdx.x) * kDgemmTile;
  auto const col0  = static_cast<int64_t>(blockIdx.y) * kDgemmTile;
  int const tx     = threadIdx.x % 16;
  int const ty     = threadIdx.x / 16;
  double acc[4][4] = {};
  for (int64_t k0 = 0; k0 < depth; k0 += kDgemmStep) {
    for (int e = threadIdx.x; e < kDgemmTile * kDgemmStep; e += 256) {
      int const i = e / kDgemmStep, kk = e % kDgemmStep;
      auto const k = k0 + kk;
      as[kk][i]    = (row0 + i < rows && k < depth) ? a[(row0 + i) * a_pitch + k] : 0.0;
      if (col0 + i < cols && k < depth) {
        bs[kk][i] = kBRows ? b[(col0 + i) * b_pitch + k] : b[k * b_pitch + col0 + i];
      } else {
        bs[kk][i] = 0.0;
      }
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < kDgemmStep; ++kk) {
      double x[4], y[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        x[q] = as[kk][4 * ty + q];
        y[q] = bs[kk][4 * tx + q];
      }
#pragma unroll
      for (int p = 0; p < 4; ++p) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          acc[p][q] = fma(x[p], y[q], acc[p][q]);
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    auto const i = row0 + 4 * ty + p;
    if (i >= rows) { continue; }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      auto const j = col0 + 4 * tx + q;
      if (j < cols) {
        out[i * out_pitch + j] = base != nullptr ? base[i * base_pitch + j] - acc[p][q] : acc[p][q];
      }
    }
  }
}

template <bool kBRows>
void launch_dgemm(double const* a,
                  int64_t a_pitch,
                  int64_t rows,
                  double const* b,
                  int64_t b_pitch,
                  int64_t cols,
                  int64_t depth,
                  double const* base,
                  int64_t base_pitch,
                  double* out,
                  int64_t out_pitch,
                  rmm::cuda_stream_view stream)
{
  if (rows == 0 || cols == 0) { return; }
  dim3 const grid(static_cast<unsigned>((rows + kDgemmTile - 1) / kDgemmTile),
                  static_cast<unsigned>((cols + kDgemmTile - 1) / kDgemmTile));
  dgemm_tile_kernel<kBRows><<<grid, 256, 0, stream.get()>>>(
    a, a_pitch, rows, b, b_pitch, cols, depth, base, base_pitch, out, out_pitch);
  CUDF_CHECK_CUDA(stream.get());
}

// @p g (n x n, symmetric, row-major) becomes the inverse of its Cholesky factor. False when a pivot
// falls under @p floor, i.e. a row inside the span of the others.
bool invert_cholesky(std::vector<double>& g, int64_t n, double floor)
{
  std::vector<double> l(static_cast<std::size_t>(n * n), 0.0);
  for (int64_t i = 0; i < n; ++i) {
    for (int64_t j = 0; j <= i; ++j) {
      double v = g[i * n + j];
      for (int64_t k = 0; k < j; ++k) {
        v -= l[i * n + k] * l[j * n + k];
      }
      if (i == j) {
        if (!(v >= floor)) { return false; }
        l[i * n + i] = std::sqrt(v);
      } else {
        l[i * n + j] = v / l[j * n + j];
      }
    }
  }
  std::fill(g.begin(), g.end(), 0.0);
  for (int64_t c = 0; c < n; ++c) {
    g[c * n + c] = 1.0 / l[c * n + c];
    for (int64_t i = c + 1; i < n; ++i) {
      double v = 0;
      for (int64_t k = c; k < i; ++k) {
        v -= l[i * n + k] * g[k * n + c];
      }
      g[i * n + c] = v / l[i * n + i];
    }
  }
  return true;
}

orthogonality_defect defect_of_rows(double const* q,
                                    int64_t d,
                                    rmm::cuda_stream_view stream,
                                    rmm::device_async_resource_ref mr)
{
  rmm::device_uvector<double> g(static_cast<std::size_t>(d * d), stream, mr);
  launch_dgemm<true>(q, d, d, q, d, d, d, nullptr, 0, g.data(), d, stream);
  std::vector<double> host(static_cast<std::size_t>(d * d));
  stream.sync();
  CUDF_CUDA_TRY(
    cudaMemcpy(host.data(), g.data(), host.size() * sizeof(double), cudaMemcpyDeviceToHost));
  orthogonality_defect out;
  double sum = 0;
  for (int64_t i = 0; i < d; ++i) {
    for (int64_t j = 0; j < d; ++j) {
      double const e = host[i * d + j] - (i == j ? 1.0 : 0.0);
      out.max_abs    = std::max(out.max_abs, std::abs(e));
      sum += e * e;
    }
  }
  out.frobenius = std::sqrt(sum);
  return out;
}

}  // namespace

rmm::device_uvector<double> random_rotation_f64_device(int64_t d,
                                                       std::uint64_t seed,
                                                       rmm::cuda_stream_view stream,
                                                       rmm::device_async_resource_ref mr)
{
  CUDF_EXPECTS(d > 0, "random_rotation_device: width must be positive");
  constexpr int64_t kPanel = 64;
  rmm::device_uvector<double> q(static_cast<std::size_t>(d * d), stream, mr);
  auto const panel_cap = std::min(kPanel, d);
  rmm::device_uvector<double> scratch(static_cast<std::size_t>(panel_cap * d), stream, mr);
  rmm::device_uvector<double> c(static_cast<std::size_t>(panel_cap * d), stream, mr);
  rmm::device_uvector<double> g(static_cast<std::size_t>(panel_cap * panel_cap), stream, mr);
  std::vector<double> host_g;
  auto const grid = [](int64_t n) { return std::min(grid_for(n), 65535); };
  gaussian_doubles_kernel<<<grid(d * d), kBlock, 0, stream.get()>>>(q.data(), d * d, seed);
  CUDF_CHECK_CUDA(stream.get());
  for (int64_t s = 0; s < d; s += kPanel) {
    auto const b = std::min(kPanel, d - s);
    auto* panel  = q.data() + s * d;
    host_g.resize(static_cast<std::size_t>(b * b));
    // Each pass projects the panel off the rows before it and orthonormalizes it. A panel's rows
    // inside the span of the rest, never seen with Gaussian rows, are drawn again.
    for (int pass = 0, redraws = 0; pass < 2; ++pass) {
      if (s > 0) {
        launch_dgemm<true>(panel, d, b, q.data(), d, s, d, nullptr, 0, c.data(), s, stream);
        launch_dgemm<false>(c.data(), s, b, q.data(), d, d, s, panel, d, panel, d, stream);
      }
      launch_dgemm<true>(panel, d, b, panel, d, b, d, nullptr, 0, g.data(), b, stream);
      stream.sync();
      CUDF_CUDA_TRY(cudaMemcpy(
        host_g.data(), g.data(), host_g.size() * sizeof(double), cudaMemcpyDeviceToHost));
      if (!invert_cholesky(host_g, b, 1e-12)) {
        CUDF_EXPECTS(++redraws <= 8, "random_rotation_device: could not complete the basis");
        auto const redraw_seed = seed + static_cast<std::uint64_t>(redraws) * 0x10001ull;
        gaussian_doubles_kernel<<<grid(b * d), kBlock, 0, stream.get()>>>(
          panel, b * d, redraw_seed + static_cast<std::uint64_t>(s));
        CUDF_CHECK_CUDA(stream.get());
        pass = -1;
        continue;
      }
      CUDF_CUDA_TRY(cudaMemcpy(
        g.data(), host_g.data(), host_g.size() * sizeof(double), cudaMemcpyHostToDevice));
      launch_dgemm<false>(g.data(), b, b, panel, d, d, b, nullptr, 0, scratch.data(), d, stream);
      CUDF_CUDA_TRY(cudaMemcpyAsync(panel,
                                    scratch.data(),
                                    static_cast<std::size_t>(b * d) * sizeof(double),
                                    cudaMemcpyDeviceToDevice,
                                    stream.get()));
    }
  }
  stream.sync();
  return q;
}

void narrow_rotation(double const* q, int64_t d, float* out, rmm::cuda_stream_view stream)
{
  narrow_doubles_kernel<<<std::min(grid_for(d * d), 65535), kBlock, 0, stream.get()>>>(
    q, d * d, out);
  CUDF_CHECK_CUDA(stream.get());
}

orthogonality_defect rotation_defect(double const* q,
                                     int64_t d,
                                     rmm::cuda_stream_view stream,
                                     rmm::device_async_resource_ref mr)
{ return defect_of_rows(q, d, stream, mr); }

orthogonality_defect rotation_defect(float const* q,
                                     int64_t d,
                                     rmm::cuda_stream_view stream,
                                     rmm::device_async_resource_ref mr)
{
  rmm::device_uvector<double> wide(static_cast<std::size_t>(d * d), stream, mr);
  widen_floats_kernel<<<std::min(grid_for(d * d), 65535), kBlock, 0, stream.get()>>>(
    q, d * d, wide.data());
  CUDF_CHECK_CUDA(stream.get());
  return defect_of_rows(wide.data(), d, stream, mr);
}

namespace {

struct small_rotation {
  float c[15][15];
};

// A row's signs, its small factor per group of M consecutive components, then 2^a-point Walsh
// transforms across the groups, in shared memory, then the scale. Every output is the same
// expression whatever the block, so a row's rotation does not depend on what it is batched with.
template <int Rho>
__device__ __forceinline__ void walsh_pass(float* tile, int in_block, int a, int m, int d, int b)
{
  constexpr int R  = 1 << Rho;
  int const groups = a - Rho;
  int const low    = (1 << b) - 1;
  for (int w = threadIdx.x; w < (in_block << groups); w += blockDim.x) {
    int const ig = w & ((1 << groups) - 1);
    int const i0 = ((ig >> b) << (b + Rho)) | (ig & low);
    float* row   = tile + (w >> groups) * d + i0 * m;
    int const st = m << b;
    for (int t = 0; t < m; ++t) {
      float v[R];
#pragma unroll
      for (int k = 0; k < R; ++k) {
        v[k] = row[t + k * st];
      }
#pragma unroll
      for (int h = 1; h < R; h *= 2) {
#pragma unroll
        for (int g = 0; g < R; g += 2 * h) {
#pragma unroll
          for (int j = g; j < g + h; ++j) {
            float const x = v[j], y = v[j + h];
            v[j]     = x + y;
            v[j + h] = x - y;
          }
        }
      }
#pragma unroll
      for (int k = 0; k < R; ++k) {
        row[t + k * st] = v[k];
      }
    }
  }
}

template <int M>
__global__ void structured_rotation_kernel(float const* x,
                                           int64_t rows,
                                           int d,
                                           int a,
                                           int rows_per_block,
                                           std::uint32_t const* signs,
                                           small_rotation const small,
                                           float norm,
                                           float* out)
{
  extern __shared__ float rows_smem[];
  auto const row0    = static_cast<int64_t>(blockIdx.x) * rows_per_block;
  int const in_block = static_cast<int>(std::min<int64_t>(rows_per_block, rows - row0));
  auto* sign_words   = reinterpret_cast<std::uint32_t*>(rows_smem + rows_per_block * d);
  for (int w = threadIdx.x; w < (d + 31) / 32; w += blockDim.x) {
    sign_words[w] = signs[w];
  }
  __syncthreads();
  for (int w = threadIdx.x; w < (in_block << a); w += blockDim.x) {
    int const r     = w >> a;
    int const base  = (w & ((1 << a) - 1)) * M;
    float const* in = x + (row0 + r) * d + base;
    float v[M];
#pragma unroll
    for (int t = 0; t < M; ++t) {
      int const j    = base + t;
      auto const bit = (sign_words[j >> 5] >> (j & 31)) & 1u;
      v[t]           = __uint_as_float(__float_as_uint(in[t]) ^ (bit << 31));
    }
    float* row = rows_smem + r * d + base;
    if constexpr (M == 1) {
      row[0] = v[0];
    } else {
#pragma unroll
      for (int q = 0; q < M; ++q) {
        float acc = 0.f;
#pragma unroll
        for (int t = 0; t < M; ++t) {
          acc = fmaf(v[t], small.c[q][t], acc);
        }
        row[q] = acc;
      }
    }
  }
  __syncthreads();
  int b = 0;
  switch (a % 4) {
    case 1:
      walsh_pass<1>(rows_smem, in_block, a, M, d, 0);
      b = 1;
      break;
    case 2:
      walsh_pass<2>(rows_smem, in_block, a, M, d, 0);
      b = 2;
      break;
    case 3:
      walsh_pass<3>(rows_smem, in_block, a, M, d, 0);
      b = 3;
      break;
    default: break;
  }
  if (b > 0) { __syncthreads(); }
  for (; b < a; b += 4) {
    walsh_pass<4>(rows_smem, in_block, a, M, d, b);
    __syncthreads();
  }
  for (int j = threadIdx.x; j < in_block * d; j += blockDim.x) {
    out[row0 * d + j] = rows_smem[j] * norm;
  }
}

// d = 2^a m with m odd. A Householder reflection for m = 3, whose largest entry is the smallest a
// real orthogonal 3 x 3 can have, else a DCT-II: each spreads a group's energy across its outputs.
small_rotation small_rotation_of(int m)
{
  small_rotation out{};
  for (int q = 0; q < m; ++q) {
    for (int t = 0; t < m; ++t) {
      double v = 0;
      if (m == 3) {
        v = (q == t ? 1.0 : 0.0) - 2.0 / 3.0;
      } else {
        v = (q == 0 ? std::sqrt(1.0 / m) : std::sqrt(2.0 / m)) *
            std::cos(3.14159265358979323846 * (2 * t + 1) * q / (2.0 * m));
      }
      out.c[q][t] = static_cast<float>(v);
    }
  }
  return out;
}

struct width_factors {
  int a{0}, m{1};
};

width_factors factor_width(int64_t d)
{
  width_factors f;
  auto n = static_cast<std::uint64_t>(d);
  while (n % 2 == 0) {
    n /= 2;
    ++f.a;
  }
  f.m = static_cast<int>(n);
  return f;
}

}  // namespace

bool structured_rotation_supports(std::int64_t d)
{
  if (d <= 0 || d % 16 != 0 || d > 15'360) { return false; }
  return factor_width(d).m <= 15;
}

std::vector<std::uint32_t> structured_rotation_signs(std::int64_t d, std::uint64_t seed)
{
  std::mt19937_64 gen{seed};
  std::vector<std::uint32_t> out(static_cast<std::size_t>((d + 31) / 32));
  for (auto& w : out) {
    w = static_cast<std::uint32_t>(gen());
  }
  return out;
}

void structured_rotate_rows(float const* x,
                            int64_t rows,
                            int64_t d,
                            std::uint32_t const* signs,
                            float* out,
                            rmm::cuda_stream_view stream)
{
  if (rows == 0) { return; }
  CUDF_EXPECTS(structured_rotation_supports(d), "structured_rotate_rows: unsupported width");
  auto const factors = factor_width(d);
  int const a = factors.a, m = factors.m;
  auto const sign_bytes       = static_cast<std::size_t>((d + 31) / 32) * 4;
  constexpr std::size_t kRoom = std::size_t{48} << 10;
  auto const row_bytes        = static_cast<std::size_t>(d) * sizeof(float);
  int const per_block =
    static_cast<int>(std::max<std::size_t>(1, (kRoom - std::min(kRoom, sign_bytes)) / row_bytes));
  auto const smem  = per_block * row_bytes + sign_bytes;
  auto const norm  = static_cast<float>(std::pow(2.0, -0.5 * a));
  auto const small = m > 1 ? small_rotation_of(m) : small_rotation{};
  auto const grid  = static_cast<unsigned>((rows + per_block - 1) / per_block);
  auto go          = [&](auto kernel) {
    if (smem > kRoom) {
      CUDF_CUDA_TRY(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
    }
    kernel<<<grid, 256, smem, stream.get()>>>(
      x, rows, static_cast<int>(d), a, per_block, signs, small, norm, out);
  };
  switch (m) {
    case 1: go(structured_rotation_kernel<1>); break;
    case 3: go(structured_rotation_kernel<3>); break;
    case 5: go(structured_rotation_kernel<5>); break;
    case 7: go(structured_rotation_kernel<7>); break;
    case 9: go(structured_rotation_kernel<9>); break;
    case 11: go(structured_rotation_kernel<11>); break;
    case 13: go(structured_rotation_kernel<13>); break;
    default: go(structured_rotation_kernel<15>); break;
  }
  CUDF_CHECK_CUDA(stream.get());
}

float structured_rotation_slack(std::int64_t d)
{
  auto const factors = factor_width(d);
  double const r     = static_cast<double>(factors.m);
  double const small = factors.m > 1 ? r * std::sqrt(r) + std::sqrt(r) : 0.0;
  return static_cast<float>((small + factors.a + 2 + int8_rounding_terms(d)) *
                            5.9604644775390625e-8 * 1.01);
}

namespace {

constexpr int kRotTile = 64;  // rows and output components per block
constexpr int kRotStep = 16;  // k per shared-memory stage

/// out[i, j] = sum_k r[j, k] x[i, k], one 64 x 64 output tile per block, each thread 4 x 4 of it.
/// Every output is one fmaf chain over k = 0..d-1 in order, whatever the tile, launch or stream:
/// a row's rotation -- and its codes -- never depends on which rows it was batched with, which
/// cuBLAS does not promise (its kernel choice follows the shape and the streams active).
__global__ void rotate_rows_kernel(
  float const* __restrict__ x, int64_t rows, int64_t d, float const* __restrict__ r, float* out)
{
  __shared__ float xs[kRotStep][kRotTile + 1];
  __shared__ float rs[kRotStep][kRotTile + 1];
  auto const row0 = static_cast<int64_t>(blockIdx.x) * kRotTile;
  auto const col0 = static_cast<int64_t>(blockIdx.y) * kRotTile;
  int const tx    = threadIdx.x % 16;
  int const ty    = threadIdx.x / 16;
  float acc[4][4] = {};
  for (int64_t k0 = 0; k0 < d; k0 += kRotStep) {
    for (int q = 0; q < 4; ++q) {
      int const i  = ty + 16 * q;
      auto const k = k0 + tx;
      xs[tx][i]    = (row0 + i < rows && k < d) ? x[(row0 + i) * d + k] : 0.f;
      rs[tx][i]    = (col0 + i < d && k < d) ? r[(col0 + i) * d + k] : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < kRotStep; ++kk) {
      float a[4], b[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        a[q] = xs[kk][ty + 16 * q];
        b[q] = rs[kk][tx + 16 * q];
      }
#pragma unroll
      for (int p = 0; p < 4; ++p) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          acc[p][q] = fmaf(a[p], b[q], acc[p][q]);
        }
      }
    }
    __syncthreads();
  }
  for (int p = 0; p < 4; ++p) {
    auto const i = row0 + ty + 16 * p;
    if (i >= rows) { continue; }
    for (int q = 0; q < 4; ++q) {
      auto const j = col0 + tx + 16 * q;
      if (j < d) { out[i * d + j] = acc[p][q]; }
    }
  }
}

/// The same products and order for widths that are a multiple of 16, faster: a block takes 64 rows
/// x 16 Q components, each thread 4 consecutive rows x Q consecutive components, so its operands
/// come from shared memory as vectors and each value loaded feeds 4 or Q multiply-adds (the 64 x
/// 64 tiles above feed 2 per load, and leave a third of a 96-wide rotation's tiles empty). Deep10M
/// int8 lists (10M x 96, rotated twice): 41 ms a pass in rotate_rows_kernel on an RTX A5000.
constexpr int kWideRowsPerThread = 8;  // rows per thread of the wide kernel (block: 16 x that)

// With kMinMax each component's minimum and maximum over the rotated rows go to min_b / max_b
// (order-preserving bits, as column_min_max), and the rows are written only if @p out is given.
template <int Q, int R, bool kMinMax = false>
__global__ void __launch_bounds__(256) rotate_rows_wide_kernel(float const* __restrict__ x,
                                                               int64_t rows,
                                                               int64_t d,
                                                               float const* __restrict__ r,
                                                               float* out,
                                                               unsigned* min_b = nullptr,
                                                               unsigned* max_b = nullptr)
{
  constexpr int kRows  = 16 * R;
  constexpr int kCols  = 16 * Q;
  constexpr int kPitch = kCols + 4;  // keeps every row 16-byte aligned
  __shared__ __align__(16) float xs[kRotStep][kRows + 4];
  __shared__ __align__(16) float rs[kRotStep][kPitch];
  auto const row0 = static_cast<int64_t>(blockIdx.x) * kRows;
  auto const col0 = static_cast<int64_t>(blockIdx.y) * kCols;
  int const tx    = threadIdx.x % 16;
  int const ty    = threadIdx.x / 16;
  float acc[R][Q] = {};
  for (int64_t k0 = 0; k0 < d; k0 += kRotStep) {
    // Four consecutive components of a row per 16-byte load: kRows rows of x, kCols rows of r.
    for (int e = threadIdx.x; e < kRows * 4; e += 256) {
      int const i = e / 4, kq = (e % 4) * 4;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (row0 + i < rows) { v = *reinterpret_cast<float4 const*>(x + (row0 + i) * d + k0 + kq); }
      xs[kq][i]     = v.x;
      xs[kq + 1][i] = v.y;
      xs[kq + 2][i] = v.z;
      xs[kq + 3][i] = v.w;
    }
    for (int e = threadIdx.x; e < kCols * 4; e += 256) {
      int const c = e / 4, kq = (e % 4) * 4;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (col0 + c < d) { v = *reinterpret_cast<float4 const*>(r + (col0 + c) * d + k0 + kq); }
      rs[kq][c]     = v.x;
      rs[kq + 1][c] = v.y;
      rs[kq + 2][c] = v.z;
      rs[kq + 3][c] = v.w;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < kRotStep; ++kk) {
      float a[R];
#pragma unroll
      for (int p = 0; p < R; p += 4) {
        float4 const a4 = *reinterpret_cast<float4 const*>(&xs[kk][R * ty + p]);
        a[p]            = a4.x;
        a[p + 1]        = a4.y;
        a[p + 2]        = a4.z;
        a[p + 3]        = a4.w;
      }
      float b[Q];
#pragma unroll
      for (int q = 0; q < Q; ++q) {
        b[q] = rs[kk][tx * Q + q];
      }
#pragma unroll
      for (int p = 0; p < R; ++p) {
#pragma unroll
        for (int q = 0; q < Q; ++q) {
          acc[p][q] = fmaf(a[p], b[q], acc[p][q]);
        }
      }
    }
    __syncthreads();
  }
  if constexpr (kMinMax) {
    // This thread's rows per component, then the 16 thread rows of each component combined.
    __shared__ float lo_s[16][kCols], hi_s[16][kCols];
#pragma unroll
    for (int q = 0; q < Q; ++q) {
      float lo = INFINITY, hi = -INFINITY;
#pragma unroll
      for (int p = 0; p < R; ++p) {
        if (row0 + R * ty + p < rows) {
          lo = fminf(lo, acc[p][q]);
          hi = fmaxf(hi, acc[p][q]);
        }
      }
      lo_s[ty][tx * Q + q] = lo;
      hi_s[ty][tx * Q + q] = hi;
    }
    __syncthreads();
    for (int c = threadIdx.x; c < kCols; c += 256) {
      if (col0 + c >= d) { continue; }
      float lo = INFINITY, hi = -INFINITY;
#pragma unroll
      for (int t = 0; t < 16; ++t) {
        lo = fminf(lo, lo_s[t][c]);
        hi = fmaxf(hi, hi_s[t][c]);
      }
      atomicMin(min_b + col0 + c, ordered_bits(lo));
      atomicMax(max_b + col0 + c, ordered_bits(hi));
    }
  }
  if (!kMinMax || out != nullptr) {
#pragma unroll
    for (int p = 0; p < R; ++p) {
      auto const i = row0 + R * ty + p;
      if (i >= rows) { continue; }
#pragma unroll
      for (int q = 0; q < Q; ++q) {
        auto const j = col0 + tx * Q + q;
        if (j < d) { out[i * d + j] = acc[p][q]; }
      }
    }
  }
}

/// The wide kernel's tile width for @p d: components cut into as few tiles of at most 128 as
/// possible, each a multiple of 16 (16 Q components). 0 when the wide kernel does not apply.
int wide_rotation_q(int64_t d, float const* x, float const* rotation)
{
  bool const aligned = reinterpret_cast<std::uintptr_t>(x) % 16 == 0 &&
                       reinterpret_cast<std::uintptr_t>(rotation) % 16 == 0;
  if (d % 16 != 0 || !aligned) { return 0; }
  auto const tiles = (d + 127) / 128;
  return static_cast<int>((d / tiles + 15) / 16);
}

template <bool kMinMax>
void launch_wide_rotation(int q,
                          float const* x,
                          int64_t rows,
                          int64_t d,
                          float const* rotation,
                          float* out,
                          unsigned* min_b,
                          unsigned* max_b,
                          ::cuda::stream_ref stream)
{
  constexpr int R = kWideRowsPerThread;
  dim3 const grid(static_cast<unsigned>((rows + 16 * R - 1) / (16 * R)),
                  static_cast<unsigned>((d + 16 * q - 1) / (16 * q)));
  auto go = [&](auto kernel) {
    kernel<<<grid, 256, 0, stream.get()>>>(x, rows, d, rotation, out, min_b, max_b);
  };
  switch (q) {
    case 1: go(rotate_rows_wide_kernel<1, R, kMinMax>); break;
    case 2: go(rotate_rows_wide_kernel<2, R, kMinMax>); break;
    case 3: go(rotate_rows_wide_kernel<3, R, kMinMax>); break;
    case 4: go(rotate_rows_wide_kernel<4, R, kMinMax>); break;
    case 5: go(rotate_rows_wide_kernel<5, R, kMinMax>); break;
    case 6: go(rotate_rows_wide_kernel<6, R, kMinMax>); break;
    case 7: go(rotate_rows_wide_kernel<7, R, kMinMax>); break;
    default: go(rotate_rows_wide_kernel<8, R, kMinMax>); break;
  }
  CUDF_CHECK_CUDA(stream.get());
}

}  // namespace

void rotate_rows(float const* x,
                 int64_t rows,
                 int64_t d,
                 float const* rotation,
                 float* out,
                 ::cuda::stream_ref stream)
{
  if (rows == 0) { return; }
  auto const row_blocks = static_cast<unsigned>((rows + kRotTile - 1) / kRotTile);
  // A width that is a multiple of 16 (every INT8 one) goes to the wide kernel.
  if (auto const q = wide_rotation_q(d, x, rotation); q > 0) {
    launch_wide_rotation<false>(q, x, rows, d, rotation, out, nullptr, nullptr, stream);
    return;
  }
  dim3 const grid(row_blocks, static_cast<unsigned>((d + kRotTile - 1) / kRotTile));
  rotate_rows_kernel<<<grid, 256, 0, stream.get()>>>(x, rows, d, rotation, out);
  CUDF_CHECK_CUDA(stream.get());
}

bool rotate_rows_min_max(float const* x,
                         int64_t rows,
                         int64_t d,
                         float const* rotation,
                         unsigned int* min_bits,
                         unsigned int* max_bits,
                         ::cuda::stream_ref stream,
                         float* out)
{
  auto const q = wide_rotation_q(d, x, rotation);
  if (q == 0) { return false; }
  if (rows > 0) {
    launch_wide_rotation<true>(q, x, rows, d, rotation, out, min_bits, max_bits, stream);
  }
  return true;
}

void apply_code_rotation(code_rotation_ref rotation,
                         float const* x,
                         int64_t rows,
                         int64_t d,
                         float* out,
                         rmm::cuda_stream_view stream)
{
  if (rotation.structured) {
    structured_rotate_rows(
      x, rows, d, static_cast<std::uint32_t const*>(rotation.data), out, stream);
  } else {
    rotate_rows(x, rows, d, static_cast<float const*>(rotation.data), out, stream);
  }
}

void quantize_rows_int8(float const* x,
                        int64_t rows,
                        int64_t d,
                        float const* offset,
                        float scale,
                        int8_t* out,
                        float* row_error,
                        unsigned int* max_error_bits,
                        ::cuda::stream_ref stream,
                        float norm_slack)
{
  if (rows == 0) { return; }
  auto const grid = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
  quantize_rows_int8_kernel<<<grid, 256, 0, stream.get()>>>(
    x, rows, d, offset, scale, out, row_error, max_error_bits, norm_slack);
  CUDF_CHECK_CUDA(stream.get());
}

void int8_code_limit(float const* bound,
                     float const* probe_error,
                     float code_error,
                     float scale,
                     int64_t n,
                     float* limit,
                     ::cuda::stream_ref stream,
                     bool lower)
{
  if (n == 0) { return; }
  auto const grid = std::min(grid_for(n), 65535);
  int8_code_limit_kernel<<<grid, kBlock, 0, stream.get()>>>(
    bound, probe_error, code_error, scale, n, limit, lower);
  CUDF_CHECK_CUDA(stream.get());
}

void int8_seed_upper_bound(float* bound,
                           float const* probe_error,
                           float code_error,
                           float scale,
                           int64_t n,
                           ::cuda::stream_ref stream)
{
  if (n == 0) { return; }
  int8_seed_upper_bound_kernel<<<std::min(grid_for(n), 65535), kBlock, 0, stream.get()>>>(
    bound, probe_error, code_error, scale, n);
  CUDF_CUDA_TRY(cudaGetLastError());
}

void float16_seed_upper_bound(float* bound,
                              float const* probe_sq,
                              float const* probe_error,
                              float row_error,
                              float row_norm,
                              int64_t d,
                              int64_t n,
                              ::cuda::stream_ref stream,
                              bool inner_product)
{
  if (n == 0) { return; }
  float16_seed_upper_bound_kernel<<<std::min(grid_for(n), 65535), kBlock, 0, stream.get()>>>(
    bound, probe_sq, probe_error, row_error, row_norm, d, n, inner_product);
  CUDF_CUDA_TRY(cudaGetLastError());
}

namespace {
std::mutex gap_totals_mutex;
gap_rescore_stats gap_totals;
}  // namespace

gap_rescore_stats gap_rescore_totals()
{
  std::lock_guard<std::mutex> lock(gap_totals_mutex);
  return gap_totals;
}

void add_gap_rescore_totals(gap_rescore_stats const& s)
{
  std::lock_guard<std::mutex> lock(gap_totals_mutex);
  gap_totals.candidates += s.candidates;
  gap_totals.kept += s.kept;
  gap_totals.rows += s.rows;
  gap_totals.short_rows += s.short_rows;
  gap_totals.m2_rows += s.m2_rows;
  gap_totals.m4_rows += s.m4_rows;
  gap_totals.fallback_rows += s.fallback_rows;
  gap_totals.literal_rescored += s.literal_rescored;
}

void reset_gap_rescore_totals()
{
  std::lock_guard<std::mutex> lock(gap_totals_mutex);
  gap_totals = gap_rescore_stats{};
}

std::size_t gap_rescore_bound_scratch(int64_t n, int64_t n_rows, int64_t k)
{
  if (n_rows == 0) { return 0; }
  auto const items       = static_cast<std::size_t>(std::max<int64_t>(n, 1));
  auto const rows        = static_cast<std::size_t>(n_rows + 1);
  std::size_t scan_bytes = 0;
  CUDF_CUDA_TRY(cub::DeviceScan::ExclusiveSum(nullptr,
                                              scan_bytes,
                                              static_cast<int32_t const*>(nullptr),
                                              static_cast<int64_t*>(nullptr),
                                              n_rows + 1,
                                              cudaStream_t{0}));
  // by_row, per_row and before, then the scan's temporary.
  auto bytes = items * sizeof(float) + rows * (sizeof(int32_t) + sizeof(int64_t)) + scan_bytes;
  if (gap_sorts_codes(k) && n > 0) {
    std::size_t sort_bytes = 0;
    cub::DoubleBuffer<float> keys(nullptr, nullptr);
    CUDF_CUDA_TRY(cub::DeviceSegmentedSort::SortKeys(nullptr,
                                                     sort_bytes,
                                                     keys,
                                                     n,
                                                     n_rows,
                                                     static_cast<int64_t const*>(nullptr),
                                                     static_cast<int64_t const*>(nullptr),
                                                     cudaStream_t{0}));
    // The sort's second buffer of the codes and its temporary.
    bytes += items * sizeof(float) + sort_bytes;
  }
  return bytes;
}

void gap_rescore_bound(int32_t const* rows,
                       float const* codes,
                       int64_t n,
                       float const* acc_distances,
                       int64_t n_rows,
                       int64_t k,
                       float const* bound,
                       code_bound_terms const& terms,
                       float* out,
                       rmm::cuda_stream_view stream,
                       rmm::device_async_resource_ref mr)
{
  if (n_rows == 0) { return; }
  // The codes grouped by row: a count, a scan and a scatter.
  auto const items = static_cast<std::size_t>(std::max<int64_t>(n, 1));
  rmm::device_uvector<float> by_row(items, stream, mr);
  rmm::device_uvector<int32_t> per_row(static_cast<std::size_t>(n_rows + 1), stream, mr);
  rmm::device_uvector<int64_t> before(static_cast<std::size_t>(n_rows + 1), stream, mr);
  CUDF_CUDA_TRY(cudaMemsetAsync(per_row.data(), 0, per_row.size() * sizeof(int32_t), stream.get()));
  if (n > 0) {
    gap_count_kernel<<<std::min(grid_for(n), 65535), kBlock, 0, stream.get()>>>(
      rows, n, per_row.data());
    CUDF_CUDA_TRY(cudaGetLastError());
  }
  std::size_t scan_bytes = 0;
  CUDF_CUDA_TRY(cub::DeviceScan::ExclusiveSum(
    nullptr, scan_bytes, per_row.data(), before.data(), n_rows + 1, stream.get()));
  rmm::device_buffer temp(std::max<std::size_t>(scan_bytes, 1), stream, mr);
  CUDF_CUDA_TRY(cub::DeviceScan::ExclusiveSum(
    temp.data(), scan_bytes, per_row.data(), before.data(), n_rows + 1, stream.get()));
  if (n > 0) {
    gap_scatter_kernel<<<std::min(grid_for(n), 65535), kBlock, 0, stream.get()>>>(
      rows, codes, n, before.data(), per_row.data(), by_row.data());
    CUDF_CUDA_TRY(cudaGetLastError());
  }
  auto const warp_grid =
    static_cast<int>(std::clamp<int64_t>((n_rows + kBlock / 32 - 1) / (kBlock / 32), 1, 65535));
  // The sort holds a second buffer of the codes (4 B a candidate) beside by_row.
  if (gap_sorts_codes(k) && n > 0) {
    non_finite_to_inf_kernel<<<std::min(grid_for(n), 65535), kBlock, 0, stream.get()>>>(
      by_row.data(), n);
    CUDF_CUDA_TRY(cudaGetLastError());
    rmm::device_uvector<float> other(items, stream, mr);
    cub::DoubleBuffer<float> keys(by_row.data(), other.data());
    std::size_t sort_bytes = 0;
    CUDF_CUDA_TRY(cub::DeviceSegmentedSort::SortKeys(
      nullptr, sort_bytes, keys, n, n_rows, before.data(), before.data() + 1, stream.get()));
    rmm::device_buffer sort_temp(std::max<std::size_t>(sort_bytes, 1), stream, mr);
    CUDF_CUDA_TRY(cub::DeviceSegmentedSort::SortKeys(sort_temp.data(),
                                                     sort_bytes,
                                                     keys,
                                                     n,
                                                     n_rows,
                                                     before.data(),
                                                     before.data() + 1,
                                                     stream.get()));
    gap_rescore_bound_sorted_kernel<<<warp_grid, kBlock, 0, stream.get()>>>(
      keys.Current(), before.data(), acc_distances, n_rows, k, bound, terms, out);
    CUDF_CUDA_TRY(cudaGetLastError());
    return;
  }
  gap_rescore_bound_kernel<<<warp_grid, kBlock, 0, stream.get()>>>(
    by_row.data(), before.data(), acc_distances, n_rows, k, bound, terms, out);
  CUDF_CUDA_TRY(cudaGetLastError());
}

void code_topk_merge(int32_t const* rows,
                     float const* codes,
                     int64_t n,
                     float* code_acc,
                     int64_t n_rows,
                     int64_t k,
                     float* bound,
                     code_bound_terms const& terms,
                     rmm::cuda_stream_view stream,
                     rmm::device_async_resource_ref mr)
{
  if (n_rows == 0 || n == 0) { return; }
  rmm::device_uvector<float> by_row(static_cast<std::size_t>(n), stream, mr);
  rmm::device_uvector<int32_t> per_row(static_cast<std::size_t>(n_rows + 1), stream, mr);
  rmm::device_uvector<int64_t> before(static_cast<std::size_t>(n_rows + 1), stream, mr);
  rmm::device_uvector<float> out(static_cast<std::size_t>(n_rows * k), stream, mr);
  CUDF_CUDA_TRY(
    cudaMemsetAsync(per_row.data(), 0, per_row.size() * sizeof(int32_t), stream.get()));
  gap_count_kernel<<<std::min(grid_for(n), 65535), kBlock, 0, stream.get()>>>(
    rows, n, per_row.data());
  CUDF_CUDA_TRY(cudaGetLastError());
  std::size_t scan_bytes = 0;
  CUDF_CUDA_TRY(cub::DeviceScan::ExclusiveSum(
    nullptr, scan_bytes, per_row.data(), before.data(), n_rows + 1, stream.get()));
  rmm::device_buffer temp(std::max<std::size_t>(scan_bytes, 1), stream, mr);
  CUDF_CUDA_TRY(cub::DeviceScan::ExclusiveSum(
    temp.data(), scan_bytes, per_row.data(), before.data(), n_rows + 1, stream.get()));
  gap_scatter_kernel<<<std::min(grid_for(n), 65535), kBlock, 0, stream.get()>>>(
    rows, codes, n, before.data(), per_row.data(), by_row.data());
  CUDF_CUDA_TRY(cudaGetLastError());
  auto const warp_grid =
    static_cast<int>(std::clamp<int64_t>((n_rows + kBlock / 32 - 1) / (kBlock / 32), 1, 65535));
  code_topk_merge_kernel<<<warp_grid, kBlock, 0, stream.get()>>>(
    by_row.data(), before.data(), code_acc, n_rows, k, terms, out.data(), bound);
  CUDF_CUDA_TRY(cudaGetLastError());
  CUDF_CUDA_TRY(cudaMemcpyAsync(code_acc,
                                out.data(),
                                static_cast<std::size_t>(n_rows * k) * sizeof(float),
                                cudaMemcpyDeviceToDevice,
                                stream.get()));
  stream.sync();
}

int64_t keep_within_row_limit(int32_t* rows,
                              int64_t* ids,
                              float* codes,
                              int64_t n,
                              float const* limit,
                              int64_t n_rows,
                              int64_t k,
                              gap_rescore_stats* stats,
                              rmm::cuda_stream_view stream,
                              rmm::device_async_resource_ref mr,
                              int64_t piece_pairs)
{
  if (n == 0) { return 0; }
  if (stats != nullptr) {
    rmm::device_uvector<int32_t> counts(static_cast<std::size_t>(2 * n_rows), stream, mr);
    rmm::device_uvector<unsigned long long> slots(6, stream, mr);
    CUDF_CUDA_TRY(cudaMemsetAsync(counts.data(), 0, counts.size() * sizeof(int32_t), stream.get()));
    CUDF_CUDA_TRY(
      cudaMemsetAsync(slots.data(), 0, slots.size() * sizeof(unsigned long long), stream.get()));
    gap_row_counts_kernel<<<std::min(grid_for(n), 65535), kBlock, 0, stream.get()>>>(
      rows, codes, n, limit, counts.data(), counts.data() + n_rows);
    gap_stats_kernel<<<std::min(grid_for(n_rows), 65535), kBlock, 0, stream.get()>>>(
      counts.data(), counts.data() + n_rows, n_rows, k, slots.data());
    CUDF_CUDA_TRY(cudaGetLastError());
    unsigned long long host[6] = {};
    CUDF_CUDA_TRY(
      cudaMemcpyAsync(host, slots.data(), sizeof(host), cudaMemcpyDeviceToHost, stream.get()));
    stream.sync();
    stats->rows += host[0];
    stats->short_rows += host[1];
    stats->m2_rows += host[2];
    stats->m4_rows += host[3];
    stats->fallback_rows += host[4];
    stats->literal_rescored += host[5];
  }
  // A piece of the triples at a time, so the scratch is bounded however full the buffer is. Each
  // piece's kept triples land right after the previous piece's, never past its own first triple,
  // so the result is the order a single pass gives.
  auto const piece = std::min(n, piece_pairs > 0 ? piece_pairs : kKeepPiecePairs);
  rmm::device_uvector<int64_t> picked(static_cast<std::size_t>(piece), stream, mr);
  rmm::device_uvector<int64_t> n_picked(1, stream, mr);
  within_row_limit const keep{rows, codes, limit};
  std::size_t temp_bytes = 0;
  CUDF_CUDA_TRY(cub::DeviceSelect::If(nullptr,
                                      temp_bytes,
                                      thrust::counting_iterator<int64_t>(0),
                                      picked.data(),
                                      n_picked.data(),
                                      piece,
                                      keep,
                                      stream.get()));
  rmm::device_buffer temp(std::max<std::size_t>(temp_bytes, 1), stream, mr);
  std::optional<rmm::device_uvector<int32_t>> out_rows;
  std::optional<rmm::device_uvector<int64_t>> out_ids;
  std::optional<rmm::device_uvector<float>> out_codes;
  int64_t kept = 0;
  for (int64_t first = 0; first < n; first += piece) {
    auto const m = std::min(piece, n - first);
    CUDF_CUDA_TRY(cub::DeviceSelect::If(temp.data(),
                                        temp_bytes,
                                        thrust::counting_iterator<int64_t>(first),
                                        picked.data(),
                                        n_picked.data(),
                                        m,
                                        keep,
                                        stream.get()));
    int64_t kept_here = 0;
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      &kept_here, n_picked.data(), sizeof(kept_here), cudaMemcpyDeviceToHost, stream.get()));
    stream.sync();
    if (kept_here == 0 || (kept_here == m && kept == first)) {
      kept += kept_here;
      continue;
    }
    // Gathered out of place and copied back, the kept triples in buffer order.
    if (!out_rows) {
      out_rows.emplace(static_cast<std::size_t>(piece), stream, mr);
      out_ids.emplace(static_cast<std::size_t>(piece), stream, mr);
      out_codes.emplace(static_cast<std::size_t>(piece), stream, mr);
    }
    gap_take_kernel<<<std::min(grid_for(kept_here), 65535), kBlock, 0, stream.get()>>>(
      picked.data(),
      kept_here,
      rows,
      ids,
      codes,
      out_rows->data(),
      out_ids->data(),
      out_codes->data());
    CUDF_CUDA_TRY(cudaGetLastError());
    auto const count = static_cast<std::size_t>(kept_here);
    CUDF_CUDA_TRY(cudaMemcpyAsync(rows + kept,
                                  out_rows->data(),
                                  count * sizeof(int32_t),
                                  cudaMemcpyDeviceToDevice,
                                  stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(ids + kept,
                                  out_ids->data(),
                                  count * sizeof(int64_t),
                                  cudaMemcpyDeviceToDevice,
                                  stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(codes + kept,
                                  out_codes->data(),
                                  count * sizeof(float),
                                  cudaMemcpyDeviceToDevice,
                                  stream.get()));
    kept += kept_here;
  }
  // The copies read out_*, which go back to the resource on return, where another stream may get
  // them.
  stream.sync();
  if (stats != nullptr) {
    stats->candidates += static_cast<unsigned long long>(n);
    stats->kept += static_cast<unsigned long long>(kept);
  }
  return kept;
}

std::size_t keep_within_row_limit_scratch(int64_t n, int64_t piece_pairs)
{
  if (n <= 0) { return 0; }
  auto const piece       = std::min(n, piece_pairs > 0 ? piece_pairs : kKeepPiecePairs);
  std::size_t temp_bytes = 0;
  CUDF_CUDA_TRY(cub::DeviceSelect::If(nullptr,
                                      temp_bytes,
                                      thrust::counting_iterator<int64_t>(0),
                                      static_cast<int64_t*>(nullptr),
                                      static_cast<int64_t*>(nullptr),
                                      piece,
                                      within_row_limit{nullptr, nullptr, nullptr},
                                      cudaStream_t{0}));
  return static_cast<std::size_t>(piece) *
           (sizeof(int64_t) + sizeof(int32_t) + sizeof(int64_t) + sizeof(float)) +
         temp_bytes + 2 * 256;
}

void half_rows_norms(float const* x,
                     uint16_t const* h,
                     int64_t rows,
                     int64_t d,
                     float* sq,
                     float* row_error,
                     unsigned int* max_error_bits,
                     unsigned int* max_norm_bits,
                     ::cuda::stream_ref stream)
{
  if (rows == 0) { return; }
  auto const grid = static_cast<int>(std::min<int64_t>((rows + 7) / 8, 65535));
  half_rows_norms_kernel<<<grid, 256, 0, stream.get()>>>(
    x, h, rows, d, sq, row_error, max_error_bits, max_norm_bits);
  CUDF_CHECK_CUDA(stream.get());
}

void mark_rows_past_half_range(float const* sq,
                               float* row_error,
                               int64_t rows,
                               ::cuda::stream_ref stream)
{
  if (rows == 0) { return; }
  auto const grid = static_cast<int>(std::min<int64_t>((rows + 255) / 256, 65535));
  mark_rows_past_half_range_kernel<<<grid, 256, 0, stream.get()>>>(sq, row_error, rows);
  CUDF_CHECK_CUDA(stream.get());
}

void float16_bound_limit(float const* bound,
                         float const* probe_sq,
                         float const* probe_error,
                         float row_error,
                         float row_norm,
                         int64_t d,
                         int64_t n,
                         float* limit,
                         ::cuda::stream_ref stream,
                         bool lower,
                         bool inner_product)
{
  if (n == 0) { return; }
  auto const grid = std::min(grid_for(n), 65535);
  float16_bound_limit_kernel<<<grid, kBlock, 0, stream.get()>>>(
    bound, probe_sq, probe_error, row_error, row_norm, d, n, limit, lower, inner_product);
  CUDF_CHECK_CUDA(stream.get());
}

void half_interval_upper(float* d,
                         int64_t const* ids,
                         int64_t id_base,
                         float const* row_error,
                         float error,
                         float widening,
                         int64_t n,
                         rmm::cuda_stream_view stream,
                         int32_t const* rows,
                         float const* probe_error)
{
  if (n == 0) { return; }
  auto const grid = std::min(grid_for(n), 65535);
  half_interval_upper_kernel<<<grid, kBlock, 0, stream.get()>>>(
    d, ids, id_base, row_error, error, widening, n, rows, probe_error);
  CUDF_CHECK_CUDA(stream.get());
}

void half_radius_verdicts(float const* d,
                          int64_t const* ids,
                          int64_t id_base,
                          float const* row_error,
                          int32_t const* rows,
                          float const* probe_error,
                          double widening,
                          float eps,
                          bool open_in,
                          uint8_t* verdict,
                          int64_t n,
                          rmm::cuda_stream_view stream)
{
  if (n == 0) { return; }
  auto const grid = std::min(grid_for(n), 65535);
  half_radius_verdicts_kernel<<<grid, kBlock, 0, stream.get()>>>(d,
                                                                ids,
                                                                id_base,
                                                                row_error,
                                                                rows,
                                                                probe_error,
                                                                widening,
                                                                eps,
                                                                half_tier::radius_bound(eps),
                                                                open_in,
                                                                verdict,
                                                                n);
  CUDF_CHECK_CUDA(stream.get());
}

void half_cap_limit(float* limit,
                    float const* cap,
                    float error,
                    float widening,
                    int64_t n,
                    rmm::cuda_stream_view stream,
                    float const* probe_error)
{
  if (n == 0) { return; }
  auto const grid = std::min(grid_for(n), 65535);
  half_cap_limit_kernel<<<grid, kBlock, 0, stream.get()>>>(
    limit, cap, error, widening, n, probe_error);
  CUDF_CHECK_CUDA(stream.get());
}

void scatter_floats(
  float* dst, int32_t const* at, float const* values, int64_t m, rmm::cuda_stream_view stream)
{
  if (m == 0) { return; }
  auto const grid = std::min(grid_for(m), 65535);
  scatter_floats_kernel<<<grid, kBlock, 0, stream.get()>>>(dst, at, values, m);
  CUDF_CHECK_CUDA(stream.get());
}

void fill_list_offsets(int32_t* out, int64_t n, int64_t dim, ::cuda::stream_ref stream)
{
  auto const grid = std::min(grid_for(n + 1), 65535);
  fill_list_offsets_kernel<<<grid, kBlock, 0, stream.get()>>>(out, n, dim);
  CUDF_CHECK_CUDA(stream.get());
}

void gather_rows(float const* src,
                 int64_t dim,
                 int64_t const* rows,
                 int64_t m,
                 float* out,
                 ::cuda::stream_ref stream)
{
  if (m == 0) { return; }
  auto const grid = std::min(grid_for(m * dim), 65535);
  gather_rows_kernel<<<grid, kBlock, 0, stream.get()>>>(src, dim, rows, m, out);
  CUDF_CHECK_CUDA(stream.get());
}

void fold_topk_rows(float* acc_distances,
                    int64_t* acc_neighbors,
                    int64_t k,
                    float const* part_distances,
                    int64_t const* part_neighbors,
                    int64_t part_width,
                    int64_t k_eff,
                    int64_t const* rows,
                    int64_t m,
                    int64_t id_base,
                    ::cuda::stream_ref stream,
                    int64_t const* id_map)
{
  if (m == 0 || k_eff == 0) { return; }
  CUDF_EXPECTS(k_eff <= part_width && k_eff <= k, "fold_topk_rows: k_eff exceeds its row");
  fold_topk_rows_kernel<<<grid_for(m), kBlock, 0, stream.get()>>>(acc_distances,
                                                                  acc_neighbors,
                                                                  k,
                                                                  part_distances,
                                                                  part_neighbors,
                                                                  part_width,
                                                                  k_eff,
                                                                  rows,
                                                                  m,
                                                                  id_base,
                                                                  id_map);
  CUDF_CHECK_CUDA(stream.get());
}

void nearest_cluster_topk(nearest_task const* tasks,
                          int64_t n_tasks,
                          bool f16,
                          void const* compact,
                          int64_t row_bytes,
                          void const* row_sq,
                          int64_t const* routed_rows,
                          void const* probes,
                          void const* probe_sq,
                          int64_t k,
                          float* acc_distances,
                          int64_t* acc_neighbors,
                          ::cuda::stream_ref stream)
{
  if (n_tasks == 0) { return; }
  CUDF_EXPECTS(row_bytes % 4 == 0 && (!f16 || row_bytes / 4 <= 32 * 16),
               "nearest_cluster_topk: rows must be whole 32-bit words, FP16 at most 512 of them");
  CUDF_EXPECTS(k >= 1 && k <= 64, "nearest_cluster_topk: k must be in [1, 64]");
  auto const row_words = row_bytes / 4;
  auto const threads   = 32 * kNearestTaskProbes;
  // Past 512 words the probe rows and one warp of rows no longer fit in shared memory at all.
  constexpr int64_t kSegmentWords = 240;
  bool const wide                 = row_words > 32 * 16;
  auto const seg_words            = wide ? kSegmentWords : row_words;
  // The block's probe rows, then a tile of slice rows at the padded stride: whole warps of rows,
  // as many as fit beside the probe rows in about 48 KiB (at least one warp's worth), and only one
  // warp's worth a tile when they come in segments.
  auto const probe_bytes = static_cast<std::size_t>(kNearestTaskProbes * seg_words) * 4;
  auto const row_slot    = static_cast<std::size_t>(seg_words + 1) * 4;
  auto const fit         = (std::size_t{48} << 10) > probe_bytes
                             ? ((std::size_t{48} << 10) - probe_bytes) / row_slot
                             : std::size_t{0};
  auto const tile_rows =
    wide
      ? int64_t{32}
      : static_cast<int64_t>(std::max<std::size_t>(32, std::min<std::size_t>(256, fit / 32 * 32)));
  auto const smem        = probe_bytes + static_cast<std::size_t>(tile_rows) * row_slot;
  auto const* rows       = static_cast<std::uint32_t const*>(compact);
  auto const* probe_rows = static_cast<std::uint32_t const*>(probes);
  if (wide) {
    // kSegmentWords keeps these under 48 KiB, so no attribute is needed.
    nearest_cluster_topk_kernel<false, true>
      <<<static_cast<unsigned>(n_tasks), threads, smem, stream.get()>>>(tasks,
                                                                        rows,
                                                                        row_words,
                                                                        seg_words,
                                                                        tile_rows,
                                                                        row_sq,
                                                                        routed_rows,
                                                                        probe_rows,
                                                                        probe_sq,
                                                                        k,
                                                                        acc_distances,
                                                                        acc_neighbors);
    CUDF_CHECK_CUDA(stream.get());
    return;
  }
  if (smem > (std::size_t{48} << 10)) {
    CUDF_CUDA_TRY(cudaFuncSetAttribute(
      f16 ? nearest_cluster_topk_kernel<true> : nearest_cluster_topk_kernel<false>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(smem)));
  }
  if (f16) {
    nearest_cluster_topk_kernel<true>
      <<<static_cast<unsigned>(n_tasks), threads, smem, stream.get()>>>(tasks,
                                                                        rows,
                                                                        row_words,
                                                                        seg_words,
                                                                        tile_rows,
                                                                        row_sq,
                                                                        routed_rows,
                                                                        probe_rows,
                                                                        probe_sq,
                                                                        k,
                                                                        acc_distances,
                                                                        acc_neighbors);
  } else {
    nearest_cluster_topk_kernel<false>
      <<<static_cast<unsigned>(n_tasks), threads, smem, stream.get()>>>(tasks,
                                                                        rows,
                                                                        row_words,
                                                                        seg_words,
                                                                        tile_rows,
                                                                        row_sq,
                                                                        routed_rows,
                                                                        probe_rows,
                                                                        probe_sq,
                                                                        k,
                                                                        acc_distances,
                                                                        acc_neighbors);
  }
  CUDF_CHECK_CUDA(stream.get());
}

void remap_radius_edges(int64_t const* query_rows,
                        int64_t const* rows,
                        int32_t* left,
                        int64_t* neighbors,
                        int64_t n_edges,
                        int64_t id_base,
                        ::cuda::stream_ref stream,
                        int64_t const* id_map)
{
  if (n_edges == 0) { return; }
  auto const grid = std::min(grid_for(n_edges), 65535);
  remap_radius_edges_kernel<<<grid, kBlock, 0, stream.get()>>>(
    query_rows, rows, left, neighbors, n_edges, id_base, id_map);
  CUDF_CHECK_CUDA(stream.get());
}

namespace {

constexpr unsigned int kNoMatchOrder = 0xFFFFFFFFu;  // sorts after every distance a pair can have
constexpr int64_t kNoMatchId         = INT64_MAX;

__device__ __forceinline__ float from_ordered_bits(unsigned int u)
{
  return __uint_as_float((u & 0x80000000u) != 0 ? (u & 0x7FFFFFFFu) : ~u);
}

__device__ __forceinline__ bool best_match_counts(int32_t row,
                                                  int64_t id,
                                                  float distance,
                                                  float max_distance,
                                                  float const* limit,
                                                  earlier_keys const& keys)
{
  if (!(distance <= max_distance)) { return false; }
  if (limit != nullptr && !(distance <= limit[row])) { return false; }
  if (keys.probe == nullptr) { return true; }
  auto const corpus_key = keys.corpus != nullptr ? keys.corpus[id] : id;
  return keys.differ ? corpus_key != keys.probe[row] : corpus_key < keys.probe[row];
}

__global__ void best_match_reset_kernel(unsigned int* order, int64_t* ids, int64_t n)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    order[i] = kNoMatchOrder;
    ids[i]   = kNoMatchId;
  }
}

__global__ void best_match_min_kernel(int32_t const* rows,
                                      int64_t const* ids,
                                      float const* distances,
                                      int64_t n,
                                      float max_distance,
                                      float const* limit,
                                      earlier_keys keys,
                                      unsigned int* order)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    auto const r = rows[i];
    if (best_match_counts(r, ids[i], distances[i], max_distance, limit, keys)) {
      atomicMin(order + r, ordered_bits(distances[i]));
    }
  }
}

// Among a row's pairs at its smallest distance, the smallest id (or buffer index) wins, so the
// answer does not depend on the order the threads run in.
__global__ void best_match_pick_kernel(int32_t const* rows,
                                       int64_t const* ids,
                                       float const* distances,
                                       int64_t n,
                                       float max_distance,
                                       float const* limit,
                                       earlier_keys keys,
                                       unsigned int const* order,
                                       long long* best,
                                       bool by_index)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    auto const r = rows[i];
    if (best_match_counts(r, ids[i], distances[i], max_distance, limit, keys) &&
        ordered_bits(distances[i]) == order[r]) {
      atomicMin(best + r, static_cast<long long>(by_index ? i : ids[i]));
    }
  }
}

// A row whose best distance just dropped forgets the id it held at the old one.
__global__ void best_match_settle_kernel(
  unsigned int const* order, unsigned int const* before, int64_t* ids, float* bound, int64_t n)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    if (order[i] < before[i]) {
      ids[i] = kNoMatchId;
      if (bound != nullptr) { bound[i] = fminf(bound[i], from_ordered_bits(order[i])); }
    }
  }
}

struct is_winner {
  int32_t const* rows;
  int64_t const* winner;
  __device__ bool operator()(int64_t i) const { return winner[rows[i]] == i; }
};

struct is_contender {
  int32_t const* rows;
  int64_t const* ids;
  float const* distances;
  float const* limit;
  earlier_keys keys;
  int64_t const* winner;
  __device__ bool operator()(int64_t i) const
  {
    auto const r = rows[i];
    return winner[r] != i && best_match_counts(r, ids[i], distances[i], INFINITY, limit, keys);
  }
};

struct has_match {
  int64_t const* ids;
  __device__ bool operator()(int64_t r) const { return ids[r] != kNoMatchId; }
};

struct is_kept {
  int32_t const* rows;
  int64_t const* ids;
  float const* distances;
  float max_distance;
  earlier_keys keys;
  __device__ bool operator()(int64_t i) const
  {
    return best_match_counts(rows[i], ids[i], distances[i], max_distance, nullptr, keys);
  }
};

__global__ void take_pairs_kernel(int64_t const* picked,
                                  int64_t n,
                                  int32_t const* rows,
                                  int64_t const* ids,
                                  float const* distances,
                                  int64_t const* id_map,
                                  bool take_sqrt,
                                  int32_t* out_rows,
                                  int64_t* out_ids,
                                  float* out_distances)
{
  for (int64_t p = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; p < n;
       p += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    auto const i     = picked[p];
    out_rows[p]      = rows[i];
    out_ids[p]       = id_map != nullptr ? id_map[ids[i]] : ids[i];
    out_distances[p] = take_sqrt ? sqrtf(fmaxf(distances[i], 0.f)) : distances[i];
  }
}

__global__ void best_match_emit_kernel(int64_t const* picked,
                                       int64_t n,
                                       unsigned int const* order,
                                       int64_t const* ids,
                                       int64_t const* id_map,
                                       bool take_sqrt,
                                       int32_t* out_rows,
                                       int64_t* out_ids,
                                       float* out_distances)
{
  for (int64_t p = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; p < n;
       p += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    auto const r     = picked[p];
    auto const d     = from_ordered_bits(order[r]);
    out_rows[p]      = static_cast<int32_t>(r);
    out_ids[p]       = id_map != nullptr ? id_map[ids[r]] : ids[r];
    out_distances[p] = take_sqrt ? sqrtf(fmaxf(d, 0.f)) : d;
  }
}

// The indices in [0, n) that @p keep selects, in order, and how many (read back, so this blocks).
template <typename Keep>
int64_t select_indices(int64_t n,
                       Keep keep,
                       rmm::device_uvector<int64_t>& picked,
                       ::cuda::stream_ref stream,
                       rmm::device_async_resource_ref mr)
{
  rmm::device_uvector<int64_t> n_picked(1, stream, mr);
  thrust::counting_iterator<int64_t> const all(0);
  std::size_t temp_bytes = 0;
  CUDF_CUDA_TRY(cub::DeviceSelect::If(
    nullptr, temp_bytes, all, picked.data(), n_picked.data(), n, keep, stream.get()));
  rmm::device_buffer temp(temp_bytes, stream, mr);
  CUDF_CUDA_TRY(cub::DeviceSelect::If(
    temp.data(), temp_bytes, all, picked.data(), n_picked.data(), n, keep, stream.get()));
  int64_t count = 0;
  CUDF_CUDA_TRY(
    cudaMemcpyAsync(&count, n_picked.data(), sizeof(count), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  return count;
}

}  // namespace

void best_match_reset(uint32_t* best_order,
                      int64_t* best_ids,
                      int64_t n_rows,
                      ::cuda::stream_ref stream)
{
  if (n_rows == 0) { return; }
  best_match_reset_kernel<<<grid_for(n_rows), kBlock, 0, stream.get()>>>(
    best_order, best_ids, n_rows);
  CUDF_CHECK_CUDA(stream.get());
}

void best_match_fold(int32_t const* rows,
                     int64_t const* ids,
                     float const* distances,
                     int64_t n,
                     float max_distance,
                     earlier_keys keys,
                     uint32_t* best_order,
                     int64_t* best_ids,
                     uint32_t* scratch,
                     int64_t n_rows,
                     float* bound,
                     ::cuda::stream_ref stream)
{
  if (n == 0 || n_rows == 0) { return; }
  auto const grid = std::min(grid_for(n), 65535);
  CUDF_CUDA_TRY(cudaMemcpyAsync(scratch,
                                best_order,
                                static_cast<std::size_t>(n_rows) * sizeof(uint32_t),
                                cudaMemcpyDeviceToDevice,
                                stream.get()));
  best_match_min_kernel<<<grid, kBlock, 0, stream.get()>>>(
    rows, ids, distances, n, max_distance, nullptr, keys, best_order);
  best_match_settle_kernel<<<grid_for(n_rows), kBlock, 0, stream.get()>>>(
    best_order, scratch, best_ids, bound, n_rows);
  best_match_pick_kernel<<<grid, kBlock, 0, stream.get()>>>(rows,
                                                            ids,
                                                            distances,
                                                            n,
                                                            max_distance,
                                                            nullptr,
                                                            keys,
                                                            best_order,
                                                            reinterpret_cast<long long*>(best_ids),
                                                            false);
  CUDF_CHECK_CUDA(stream.get());
}

void best_match_winners(int32_t const* rows,
                        int64_t const* ids,
                        float const* distances,
                        int64_t n,
                        earlier_keys keys,
                        float const* limit,
                        uint32_t* scratch,
                        int64_t* winner,
                        int64_t n_rows,
                        ::cuda::stream_ref stream)
{
  if (n_rows == 0) { return; }
  best_match_reset_kernel<<<grid_for(n_rows), kBlock, 0, stream.get()>>>(scratch, winner, n_rows);
  if (n > 0) {
    auto const grid = std::min(grid_for(n), 65535);
    best_match_min_kernel<<<grid, kBlock, 0, stream.get()>>>(
      rows, ids, distances, n, INFINITY, limit, keys, scratch);
    best_match_pick_kernel<<<grid, kBlock, 0, stream.get()>>>(rows,
                                                              ids,
                                                              distances,
                                                              n,
                                                              INFINITY,
                                                              limit,
                                                              keys,
                                                              scratch,
                                                              reinterpret_cast<long long*>(winner),
                                                              true);
  }
  CUDF_CHECK_CUDA(stream.get());
}

kept_pairs best_match_take(int32_t const* rows,
                           int64_t const* ids,
                           float const* distances,
                           int64_t n,
                           earlier_keys keys,
                           float const* limit,
                           int64_t const* winner,
                           bool winners,
                           ::cuda::stream_ref stream,
                           rmm::device_async_resource_ref mr)
{
  kept_pairs out{rmm::device_uvector<int32_t>(0, stream, mr),
                 rmm::device_uvector<int64_t>(0, stream, mr),
                 rmm::device_uvector<float>(0, stream, mr)};
  if (n == 0) { return out; }
  rmm::device_uvector<int64_t> picked(n, stream, mr);
  auto const count =
    winners ? select_indices(n, is_winner{rows, winner}, picked, stream, mr)
            : select_indices(
                n, is_contender{rows, ids, distances, limit, keys, winner}, picked, stream, mr);
  if (count == 0) { return out; }
  out.rows.resize(count, stream);
  out.ids.resize(count, stream);
  out.distances.resize(count, stream);
  take_pairs_kernel<<<grid_for(count), kBlock, 0, stream.get()>>>(picked.data(),
                                                                  count,
                                                                  rows,
                                                                  ids,
                                                                  distances,
                                                                  nullptr,
                                                                  false,
                                                                  out.rows.data(),
                                                                  out.ids.data(),
                                                                  out.distances.data());
  CUDF_CHECK_CUDA(stream.get());
  // `picked` is freed on return; the gather that reads it is ordered before that on this stream.
  return out;
}

kept_pairs take_pairs(int32_t const* rows,
                      int64_t const* ids,
                      float const* distances,
                      int64_t n,
                      earlier_keys keys,
                      float max_distance,
                      int64_t const* id_map,
                      bool take_sqrt,
                      ::cuda::stream_ref stream,
                      rmm::device_async_resource_ref mr)
{
  kept_pairs out{rmm::device_uvector<int32_t>(0, stream, mr),
                 rmm::device_uvector<int64_t>(0, stream, mr),
                 rmm::device_uvector<float>(0, stream, mr)};
  if (n == 0) { return out; }
  rmm::device_uvector<int64_t> picked(n, stream, mr);
  auto const count =
    select_indices(n, is_kept{rows, ids, distances, max_distance, keys}, picked, stream, mr);
  if (count == 0) { return out; }
  out.rows.resize(count, stream);
  out.ids.resize(count, stream);
  out.distances.resize(count, stream);
  take_pairs_kernel<<<grid_for(count), kBlock, 0, stream.get()>>>(picked.data(),
                                                                  count,
                                                                  rows,
                                                                  ids,
                                                                  distances,
                                                                  id_map,
                                                                  take_sqrt,
                                                                  out.rows.data(),
                                                                  out.ids.data(),
                                                                  out.distances.data());
  CUDF_CHECK_CUDA(stream.get());
  return out;
}

kept_pairs best_match_emit(uint32_t const* best_order,
                           int64_t const* best_ids,
                           int64_t n_rows,
                           int64_t const* id_map,
                           bool take_sqrt,
                           ::cuda::stream_ref stream,
                           rmm::device_async_resource_ref mr)
{
  kept_pairs out{rmm::device_uvector<int32_t>(0, stream, mr),
                 rmm::device_uvector<int64_t>(0, stream, mr),
                 rmm::device_uvector<float>(0, stream, mr)};
  if (n_rows == 0) { return out; }
  rmm::device_uvector<int64_t> picked(n_rows, stream, mr);
  auto const count = select_indices(n_rows, has_match{best_ids}, picked, stream, mr);
  if (count == 0) { return out; }
  out.rows.resize(count, stream);
  out.ids.resize(count, stream);
  out.distances.resize(count, stream);
  best_match_emit_kernel<<<grid_for(count), kBlock, 0, stream.get()>>>(picked.data(),
                                                                       count,
                                                                       best_order,
                                                                       best_ids,
                                                                       id_map,
                                                                       take_sqrt,
                                                                       out.rows.data(),
                                                                       out.ids.data(),
                                                                       out.distances.data());
  CUDF_CHECK_CUDA(stream.get());
  return out;
}

}  // namespace sirius::vss
