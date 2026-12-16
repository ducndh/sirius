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

#include "vss/bound_gemm.hpp"
#include "vss/bound_gemm_cutlass.hpp"

#include <cudf/utilities/error.hpp>

#include <rmm/device_buffer.hpp>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_segmented_radix_sort.cuh>
#include <cub/device/device_select.cuh>
#include <thrust/iterator/counting_iterator.h>

#include <cuda_fp16.h>
#include <mma.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

namespace sirius::vss {

namespace {

// Block tile 128 probe rows x 128 corpus rows, 8 warps in a 2 x 4 grid of 64 x 32 warp tiles.
constexpr int kTileM = 128;
constexpr int kTileN = 128;
constexpr int kWarps = 8;

// Below this width the fused tile kernel stays. Against it end to end on an RTX A5000 (1M rows, top
// 10): the exact join 0.76x / 0.96x / 1.04x / 1.08x / 1.13x / 1.34x at 32 / 128 / 192 / 256 / 384 /
// 3,072 wide; the approximate join 0.97-1.00x at 128, 0.96-1.03x at 192 and 256, 1.04-1.10x at 512,
// 1.08-1.24x from 768.
constexpr int64_t kCutlassMinDim = 192;

std::atomic<int64_t> n_cutlass_single{0}, n_cutlass_group{0}, n_fused_single{0};

template <class T>
struct mma_traits;
template <>
struct mma_traits<int8_t> {
  using element     = signed char;
  using accumulator = int;
  using norm        = int32_t;
};
template <>
struct mma_traits<__half> {
  using element     = __half;
  using accumulator = float;
  using norm        = float;
};

/// Per-row slack added to the bound: 0 for exact int8 dots; for FP16 an upper bound on how far the
/// FP16 distance can sit below the FP32 one, a |q| X + b (|q| + X)^2 + c (|q| + X) with X the
/// largest corpus row norm.
struct slack_terms {
  float a{0}, b{0}, c{0}, x_max{0};
};

// Many slices in one launch: block b belongs to the slice s with prefix[s] <= b < prefix[s + 1],
// and is that slice's (b - prefix[s])-th block. A null table means a single-slice launch.
struct group_view {
  bound_slice const* slices{nullptr};
  int64_t const* prefix{nullptr};
  int n_slices{0};
  int walk{1};  ///< consecutive corpus tiles of its slice a block of a tile launch takes
};

__device__ inline int find_slice(group_view const& g, int64_t b)
{
  int lo = 0, hi = g.n_slices;
  while (hi - lo > 1) {
    int const mid = (lo + hi) / 2;
    if (g.prefix[mid] <= b) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

// sm_80+ operand staging and products. WMMA's 16 x 16 x 16 int8 fragment compiles to the k16
// IMMA, half the rate of the k32 one, so the products are mma.sync with operands read by
// ldmatrix; cp.async copies the next 64 bytes of each row while the current ones are multiplied.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ inline void cp_async16(void* smem, void const* gmem, bool fill)
{
  auto const s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  asm volatile(
    "cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(fill ? 16 : 0));
}

__device__ inline void cp_async4(void* smem, void const* gmem, bool fill)
{
  auto const s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  asm volatile(
    "cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(s), "l"(gmem), "r"(fill ? 4 : 0));
}

__device__ inline void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }

/// Waits until every committed group has landed.
__device__ inline void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }

__device__ inline void ldmatrix_x4(unsigned (&r)[4], void const* smem)
{
  auto const s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(s));
}

// c (m16n8, 4 per lane) += a (m16 x 32 bytes) b (32 bytes x n8): k32 for int8, k16 for half.
__device__ inline void mma_m16n8(int* c, unsigned const (&a)[4], unsigned b0, unsigned b1)
{
  asm volatile(
    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
    "{%8, %9}, {%0, %1, %2, %3};\n"
    : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ inline void mma_m16n8(float* c, unsigned const (&a)[4], unsigned b0, unsigned b1)
{
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
    "{%8, %9}, {%0, %1, %2, %3};\n"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

/// A warp's 16 x 16 block of scores in the register epilogue's layout (two m16n8 tiles).
template <class A>
struct score_frag {
  A x[8];
};
#endif

// Two blocks per SM: under separable compilation ptxas otherwise spends 177 registers on this
// kernel and runs one block per SM, 1.5x slower.
//
// Probe tiles run fastest across the grid: the probe side is small enough to stay in L2, so each
// corpus tile is read from memory about once instead of once per probe tile row.
//
// The register epilogue scores the accumulators where they are: a 16 x 16 accumulator's x[t]
// holds row g + 8 ((t >> 1) & 1), column 8 (t >> 2) + 2 q + (t & 1), g = lane / 4, q = lane % 4
// -- two mma m16n8 tiles side by side. On sm_80+ the products are mma.sync, whose layout that is,
// so it always runs; below, kRegisterEpilogue says whether WMMA uses it there
// (accumulator_layout_is_m16n8 checks on the device), and otherwise each fragment goes through
// shared memory, whatever its layout.
// The launches of the two-stage filter (f16_prefix_filter) take a staged instantiation, so the
// others carry none of this. It runs only when *gate > gate_cap (when gate is given) and
// *hold <= hold_cap (when hold is given). With full_limit (stage 1), a row whose full_limit is
// infinite takes no part; the block whose tile starts its slice adds the rows that do times the
// slice's rows to stats[1], and the others to stats[5] and *infinite. With only_infinite, only rows
// whose bound is infinite take part, and a block with none leaves at once.
struct stage_view {
  unsigned long long const* gate{nullptr};
  unsigned long long gate_cap{0};
  unsigned long long const* hold{nullptr};
  unsigned long long hold_cap{0};
  float const* full_limit{nullptr};
  bool only_infinite{false};
  unsigned long long* stats{nullptr};
  unsigned long long* infinite{nullptr};
};

template <class T, bool kRegisterEpilogue, bool kGrouped = false, bool kStaged = false>
__global__ void __launch_bounds__(kWarps * 32, 2)
  bound_filter_kernel(T const* __restrict__ x,
                      typename mma_traits<T>::norm const* __restrict__ x_sq,
                      int64_t n,
                      int64_t id_base,
                      int64_t const* __restrict__ id_map,
                      T const* __restrict__ probe,
                      typename mma_traits<T>::norm const* __restrict__ probe_sq,
                      int64_t const* __restrict__ rows,
                      int64_t m,
                      int d,
                      float const* __restrict__ bound,
                      slack_terms slack,
                      int32_t* out_rows,
                      int64_t* out_ids,
                      float* out_d,
                      unsigned long long* count,
                      unsigned long long capacity,
                      group_view group,
                      int band,
                      stage_view stage)
{
#if __CUDA_ARCH__ >= 720
  if constexpr (kStaged) {
    if (stage.gate != nullptr && *stage.gate <= stage.gate_cap) { return; }
    if (stage.hold != nullptr && *stage.hold > stage.hold_cap) { return; }
  }
  using namespace nvcuda;
  using E = typename mma_traits<T>::element;
  using A = typename mma_traits<T>::accumulator;
#if __CUDA_ARCH__ >= 800
  constexpr bool kRegisterScores = true;
  // 64 bytes of each row per stage, two stages; the 16-byte row pad keeps ldmatrix's eight rows
  // on distinct banks.
  constexpr int kStageBytes = 64;
  constexpr int kPitchBytes = kStageBytes + 16;
  __shared__ __align__(128) unsigned char stage_a[2][kTileM * kPitchBytes];
  __shared__ __align__(128) unsigned char stage_b[2][kTileN * kPitchBytes];
#else
  constexpr bool kRegisterScores = kRegisterEpilogue;
  // The reduction dimension 64 components at a time; the 16-byte row pad keeps the fragment loads
  // off a single bank.
  constexpr int kChunk = 64;
  constexpr int kVec   = 16 / sizeof(T);  // components per 16-byte load
  constexpr int kPitch = kChunk + kVec;
  __shared__ __align__(32) T tile_a[kTileM * kPitch];
  __shared__ __align__(32) T tile_b[kTileN * kPitch];
#endif
  __shared__ __align__(32) A scores[kRegisterScores ? 1 : kWarps][16 * 16];
  __shared__ int64_t tile_rows[kTileM];
  __shared__ float tile_qsq[kTileM];
  __shared__ float tile_limit[kTileM];
  // The tile's corpus norms, read coalesced up front rather than eight scattered loads a lane at
  // the end, where nothing hides them; on sm_80+ the next tile's are copied during this one.
#if __CUDA_ARCH__ >= 800
  constexpr int kXsqBuffers = 2;
#else
  constexpr int kXsqBuffers = 1;
#endif
  __shared__ typename mma_traits<T>::norm tile_xsq[kXsqBuffers][kTileN];

  int const warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int const wm = warp / 4, wn = warp % 4;
  int64_t q0 = static_cast<int64_t>(blockIdx.x) * kTileM;
  int64_t x0 = static_cast<int64_t>(blockIdx.y) * kTileN;
  if constexpr (!kGrouped) {
    // Bands of `band` probe tiles, each run across the corpus before the next: blocks start in
    // launch order, so the probe rows of the running blocks stay in L2 while the corpus streams.
    auto const m_tiles = static_cast<int64_t>(gridDim.x);
    auto const l = static_cast<int64_t>(blockIdx.x) + static_cast<int64_t>(blockIdx.y) * m_tiles;
    auto const width = static_cast<int64_t>(gridDim.y) * band;
    auto const b = l / width, rem = l % width;
    auto const g = min(static_cast<int64_t>(band), m_tiles - b * band);
    q0           = (b * band + rem % g) * kTileM;
    x0           = (rem / g) * kTileN;
  }
  // On sm_80+ a block walks several corpus tiles for its one probe tile, so it sets the probe side
  // up once and copies the next tile's first stage during this one's epilogue: single-slice, the
  // tiles gridDim.y apart; grouped, group.walk consecutive tiles of its slice. Below sm_80 every
  // block takes one tile (a grid column per tile, walk 1).
  int64_t x_step = static_cast<int64_t>(gridDim.y) * kTileN, x_stop = n;
  // A separate instantiation, so a single-slice launch carries none of this in its registers.
  if constexpr (kGrouped) {
    auto const b       = static_cast<int64_t>(blockIdx.x);
    auto const si      = find_slice(group, b);
    auto const& sl     = group.slices[si];
    x                  = static_cast<T const*>(sl.x);
    x_sq               = static_cast<typename mma_traits<T>::norm const*>(sl.x_sq);
    n                  = sl.n;
    id_base            = sl.id_base;
    id_map             = sl.id_map;
    rows               = sl.rows;
    m                  = sl.m;
    auto const local   = b - group.prefix[si];
    auto const m_tiles = (m + kTileM - 1) / kTileM;
    q0                 = (local % m_tiles) * kTileM;
    x0                 = (local / m_tiles) * group.walk * kTileN;
    x_step             = kTileN;
    x_stop             = min(n, x0 + static_cast<int64_t>(group.walk) * kTileN);
  }
#if __CUDA_ARCH__ >= 800
  // Thread t copies the 16-byte pieces t and t + 256 of a stage: row e / 4, piece e % 4.
  int const row_bytes = d * static_cast<int>(sizeof(T));
  auto const* x_bytes = reinterpret_cast<unsigned char const*>(x);
  auto const* p_bytes = reinterpret_cast<unsigned char const*>(probe);
  auto load_b         = [&](int64_t origin, int s, int buf) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      int const e = threadIdx.x + k * kWarps * 32, r = e / 4, at = s * kStageBytes + (e % 4) * 16;
      bool const ok   = origin + r < n && at < row_bytes;
      auto const* src = ok ? x_bytes + (origin + r) * row_bytes + at : x_bytes;
      cp_async16(&stage_b[buf][r * kPitchBytes + (e % 4) * 16], src, ok);
    }
  };
  auto load_xsq = [&](int64_t origin, int which) {
    for (int r = threadIdx.x; r < kTileN; r += blockDim.x) {
      bool const ok = origin + r < n;
      cp_async4(&tile_xsq[which][r], ok ? x_sq + origin + r : x_sq, ok);
    }
  };
  auto load_a = [&](int s, int buf) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      int const e = threadIdx.x + k * kWarps * 32, r = e / 4, at = s * kStageBytes + (e % 4) * 16;
      int64_t const row = tile_rows[r];
      bool const ok     = row >= 0 && at < row_bytes;
      auto const* src   = ok ? p_bytes + row * row_bytes + at : p_bytes;
      cp_async16(&stage_a[buf][r * kPitchBytes + (e % 4) * 16], src, ok);
    }
  };
  // The corpus side of the first stage needs no probe row, so it is in flight during the setup.
  load_b(x0, 0, 0);
  load_xsq(x0, 0);
#endif
  static_assert(kTileM == kTileN, "the setup loop fills both tiles' per-row values");
  [[maybe_unused]] int staged_in = 0, staged_out = 0;
  for (int r = threadIdx.x; r < kTileM; r += blockDim.x) {
#if __CUDA_ARCH__ < 800
    tile_xsq[0][r] = x0 + r < n ? x_sq[x0 + r] : 0;
#endif
    int64_t const row = q0 + r < m ? rows[q0 + r] : -1;
    tile_rows[r]      = row;
    if (row >= 0) {
      auto const qsq = static_cast<float>(probe_sq[row]);
      auto const qn  = sqrtf(qsq);
      // INT8 keeps |q|^2 as the int32's bits: as a float it is exact only below 2^24 (256-d), and
      // the epilogue's integer compare needs it exact at any width.
      if constexpr (sizeof(T) == 1) {
        tile_qsq[r] = __int_as_float(static_cast<int32_t>(probe_sq[row]));
      } else {
        tile_qsq[r] = qsq;
      }
      tile_limit[r] = bound[row] + slack.a * qn * slack.x_max +
                      slack.b * (qn + slack.x_max) * (qn + slack.x_max) +
                      slack.c * (qn + slack.x_max);
    } else {
      tile_qsq[r]   = 0.f;
      tile_limit[r] = -INFINITY;
    }
    if constexpr (kStaged) {
      if (row >= 0 && stage.full_limit != nullptr && !(stage.full_limit[row] < INFINITY)) {
        tile_limit[r] = -INFINITY;
        staged_out    = 1;
      } else if (row >= 0 && stage.full_limit != nullptr) {
        staged_in = 1;
      }
      if (row >= 0 && stage.only_infinite) {
        if (bound[row] < INFINITY) {
          tile_limit[r] = -INFINITY;
        } else {
          staged_in = 1;
        }
      }
    }
  }
  if constexpr (kStaged) {
    int const in  = __syncthreads_count(staged_in);
    int const out = __syncthreads_count(staged_out);
    if (stage.full_limit != nullptr && x0 == 0 && threadIdx.x == 0) {
      if (in > 0) {
        atomicAdd(stage.stats + 1,
                  static_cast<unsigned long long>(in) * static_cast<unsigned long long>(n));
      }
      if (out > 0) {
        atomicAdd(stage.stats + 5, static_cast<unsigned long long>(out));
        atomicAdd(stage.infinite, static_cast<unsigned long long>(out));
      }
    }
    if (stage.only_infinite && in == 0) {
#if __CUDA_ARCH__ >= 800
      cp_async_wait_all();
#endif
      return;
    }
  }
  __syncthreads();

#if __CUDA_ARCH__ >= 800
  load_a(0, 0);
  cp_async_commit();
  int const stages = (row_bytes + kStageBytes - 1) / kStageBytes;
  int buf          = 0;
  for (int tile = 0; x0 < x_stop; x0 += x_step, ++tile) {
    score_frag<A> acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          acc[i][j].x[t] = A(0);
        }
      }
    }
    for (int s = 0; s < stages; ++s, buf ^= 1) {
      // One barrier a stage: past it this stage is visible to every warp and every warp is done
      // with the previous one, whose buffer the next copies then fill -- this tile's next stage,
      // or after its last the next tile's first stage and norms, which land during the epilogue.
      cp_async_wait_all();
      __syncthreads();
      if (s + 1 < stages) {
        load_a(s + 1, buf ^ 1);
        load_b(x0, s + 1, buf ^ 1);
        cp_async_commit();
      } else if (x0 + x_step < x_stop) {
        load_a(0, buf ^ 1);
        load_b(x0 + x_step, 0, buf ^ 1);
        load_xsq(x0 + x_step, (tile + 1) & 1);
        cp_async_commit();
      }
      // 32 bytes of the rows per product; a stage's zero-filled tail past the row adds nothing.
      int const steps = min(kStageBytes, row_bytes - s * kStageBytes) > 32 ? 2 : 1;
      for (int ks = 0; ks < steps; ++ks) {
        // Lane l addresses row l % 8 of 8 x 16-byte matrix l / 8 of each ldmatrix.x4: for the
        // corpus, n8 tile 2p + l / 16 at byte 16 ((l / 8) % 2); for the probe, row l % 16 at byte
        // 16 (l / 16).
        unsigned b[4][2];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          unsigned r[4];
          ldmatrix_x4(
            r,
            &stage_b[buf][(wn * 32 + (2 * p + (lane >> 4)) * 8 + (lane & 7)) * kPitchBytes +
                          ks * 32 + ((lane >> 3) & 1) * 16]);
          b[2 * p][0]     = r[0];
          b[2 * p][1]     = r[1];
          b[2 * p + 1][0] = r[2];
          b[2 * p + 1][1] = r[3];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          unsigned a[4];
          ldmatrix_x4(a,
                      &stage_a[buf][(wm * 64 + i * 16 + (lane & 15)) * kPitchBytes + ks * 32 +
                                    (lane >> 4) * 16]);
#pragma unroll
          for (int jn = 0; jn < 4; ++jn) {
            mma_m16n8(&acc[i][jn >> 1].x[(jn & 1) * 4], a, b[jn][0], b[jn][1]);
          }
        }
      }
    }
#else
  {
    constexpr int tile = 0;
    wmma::fragment<wmma::accumulator, 16, 16, 16, A> acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        wmma::fill_fragment(acc[i][j], A(0));
      }
    }
    for (int k0 = 0; k0 < d; k0 += kChunk) {
      int const kc = min(kChunk, d - k0);
      for (int e = threadIdx.x; e < kTileM * (kChunk / kVec); e += blockDim.x) {
        int const r = e / (kChunk / kVec), c = (e % (kChunk / kVec)) * kVec;
        int4 a = make_int4(0, 0, 0, 0), b = make_int4(0, 0, 0, 0);
        if (tile_rows[r] >= 0 && c < kc) {
          a = *reinterpret_cast<int4 const*>(probe + tile_rows[r] * d + k0 + c);
        }
        if (x0 + r < n && c < kc) { b = *reinterpret_cast<int4 const*>(x + (x0 + r) * d + k0 + c); }
        *reinterpret_cast<int4*>(tile_a + r * kPitch + c) = a;
        *reinterpret_cast<int4*>(tile_b + r * kPitch + c) = b;
      }
      __syncthreads();
      for (int kk = 0; kk < kc; kk += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, E, wmma::row_major> fa[4];
        wmma::fragment<wmma::matrix_b, 16, 16, 16, E, wmma::col_major> fb[2];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          wmma::load_matrix_sync(
            fa[i], reinterpret_cast<E const*>(tile_a) + (wm * 64 + i * 16) * kPitch + kk, kPitch);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          wmma::load_matrix_sync(
            fb[j], reinterpret_cast<E const*>(tile_b) + (wn * 32 + j * 16) * kPitch + kk, kPitch);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
          }
        }
      }
      __syncthreads();
    }
#endif

    if constexpr (kRegisterScores) {
      // Each lane scores its own elements of each fragment: its 8 columns' |x|^2 are loaded once,
      // and 16 rows of the warp's tile with no survivor cost one vote. A column past the slice gets
      // a norm no pair passes with: NaN for half; for int8 the lane holds -|x|^2, and -2^30 there.
      int const g = lane / 4, q = lane % 4;
      typename mma_traits<T>::norm xs[8];
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        int const col = wn * 32 + (c >> 2) * 16 + 8 * ((c & 3) >> 1) + 2 * q + (c & 1);
        bool const ok = x0 + col < n;
        if constexpr (sizeof(T) == 1) {
          xs[c] = ok ? -tile_xsq[tile & 1][col] : -(1 << 30);
        } else {
          xs[c] = ok ? tile_xsq[tile & 1][col] : __int_as_float(0x7fc00000);
        }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        int const r0         = wm * 64 + i * 16 + g;
        float const qs[2]    = {tile_qsq[r0], tile_qsq[r0 + 8]};
        float const limit[2] = {tile_limit[r0], tile_limit[r0 + 8]};
        // A pair's distance is only formed again for a survivor, where it is written out.
        auto distance = [&](int h, int c, typename mma_traits<T>::accumulator a) {
          if constexpr (sizeof(T) == 1) {
            // Rounded up: past 2^24 a float cannot hold every integer, and a code distance read
            // back as a float (int8_upper_bound_of, the radius join's certain test) must never
            // understate it; against a float limit an integer c <= limit iff ru(c) <= limit.
            return __int2float_ru(__float_as_int(qs[h]) - xs[c] - 2 * a);
          } else {
            return qs[h] + xs[c] - 2.f * a;
          }
        };
        // INT8: qs + xs - 2 acc is an integer, so it is <= limit exactly when it is <=
        // floor(limit), i.e. when 2 acc - xs >= qs - floor(limit) = base: one shift-add and one
        // compare per pair, in int32 at any width bound_filter_int8_supports allows (codes in
        // [-128, 127], D <= 15,360): |2 acc - xs| <= 3 * 2^14 D < 2^31, qs <= 2^14 D, and
        // |floor(limit)| <= 10^9, the clamp, which is above every code distance (<= 255^2 D).
        int32_t base[2] = {0, 0};
        if constexpr (sizeof(T) == 1) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            auto const l = limit[h] >= 1e9f    ? 1000000000
                           : limit[h] <= -1e9f ? -1000000000
                                               : static_cast<int32_t>(floorf(limit[h]));
            base[h]      = __float_as_int(qs[h]) - l;
          }
        }
        auto pass = [&](int j, int t) {
          int const h = (t >> 1) & 1, c = j * 4 + ((t >> 2) << 1) + (t & 1);
          if constexpr (sizeof(T) == 1) {
            return 2 * acc[i][j].x[t] + xs[c] >= base[h];
          } else {
            return distance(h, c, acc[i][j].x[t]) <= limit[h];
          }
        };
        bool any = false;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
          for (int t = 0; t < 8; ++t) {
            any |= pass(j, t);
          }
        }
        if (!__any_sync(0xffffffffu, any)) { continue; }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          unsigned keep = 0;
#pragma unroll
          for (int t = 0; t < 8; ++t) {
            keep |= pass(j, t) ? (1u << t) : 0u;
          }
          if (!__any_sync(0xffffffffu, keep != 0)) { continue; }
          // One atomic for the warp: an inclusive scan of the lanes' survivor counts places each.
          int const own = __popc(keep);
          int before    = own;
#pragma unroll
          for (int o = 1; o < 32; o <<= 1) {
            int const v = __shfl_up_sync(0xffffffffu, before, o);
            if (lane >= o) { before += v; }
          }
          unsigned long long base = 0;
          if (lane == 31) { base = atomicAdd(count, static_cast<unsigned long long>(before)); }
          auto p =
            __shfl_sync(0xffffffffu, base, 31) + static_cast<unsigned long long>(before - own);
#pragma unroll
          for (int t = 0; t < 8; ++t) {
            if (((keep >> t) & 1u) == 0) { continue; }
            if (p < capacity) {
              int const h = (t >> 1) & 1, c = j * 4 + ((t >> 2) << 1) + (t & 1);
              int64_t const xj = x0 + wn * 32 + j * 16 + 8 * (t >> 2) + 2 * q + (t & 1);
              out_rows[p]      = static_cast<int32_t>(tile_rows[r0 + 8 * h]);
              out_ids[p]       = id_map != nullptr ? id_map[xj] : id_base + xj;
              out_d[p]         = distance(h, c, acc[i][j].x[t]);
            }
            ++p;
          }
        }
      }
    } else {
      // Epilogue, one 16 x 16 fragment at a time through the warp's own scratch tile: a lane scores
      // 8 pairs, and each warp-wide batch of survivors takes one atomic.
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          wmma::store_matrix_sync(scores[warp], acc[i][j], 16, wmma::mem_row_major);
          __syncwarp();
          int const rb     = wm * 64 + i * 16;
          int64_t const xb = x0 + wn * 32 + j * 16;
#pragma unroll
          for (int t = 0; t < 8; ++t) {
            int const e = t * 32 + lane, r = rb + e / 16;
            int64_t const xj  = xb + e % 16;
            int64_t const row = tile_rows[r];
            bool keep         = false;
            float dist        = 0.f;
            if (row >= 0 && xj < n) {
              if constexpr (sizeof(T) == 1) {
                dist = __int2float_ru(__float_as_int(tile_qsq[r]) + x_sq[xj] - 2 * scores[warp][e]);
              } else {
                dist = tile_qsq[r] + x_sq[xj] - 2.f * scores[warp][e];
              }
              keep = dist <= tile_limit[r];
            }
            unsigned const mask = __ballot_sync(0xffffffffu, keep);
            if (mask != 0) {
              int const leader        = __ffs(mask) - 1;
              unsigned long long base = 0;
              if (lane == leader) {
                base = atomicAdd(count, static_cast<unsigned long long>(__popc(mask)));
              }
              base = __shfl_sync(0xffffffffu, base, leader);
              if (keep) {
                auto const p = base + __popc(mask & ((1u << lane) - 1));
                if (p < capacity) {
                  out_rows[p] = static_cast<int32_t>(row);
                  out_ids[p]  = id_map != nullptr ? id_map[xj] : id_base + xj;
                  out_d[p]    = dist;
                }
              }
            }
          }
          __syncwarp();
        }
      }
    }
  }
#endif
}

// Writes to *mismatches how many of a 16 x 16 accumulator's elements are not where the register
// epilogue expects them.
template <class A>
__global__ void accumulator_layout_kernel(int* mismatches)
{
#if __CUDA_ARCH__ >= 720
  using namespace nvcuda;
  __shared__ A known[256];
  for (int i = threadIdx.x; i < 256; i += 32) {
    known[i] = A(i);
  }
  __syncwarp();
  wmma::fragment<wmma::accumulator, 16, 16, 16, A> f;
  wmma::load_matrix_sync(f, known, 16, wmma::mem_row_major);
  int const g = threadIdx.x / 4, q = threadIdx.x % 4;
  int bad = f.num_elements == 8 ? 0 : 1;
  for (int t = 0; t < f.num_elements && t < 8; ++t) {
    int const want = (g + 8 * ((t >> 1) & 1)) * 16 + 8 * (t >> 2) + 2 * q + (t & 1);
    bad += static_cast<int>(f.x[t]) != want ? 1 : 0;
  }
  if (bad != 0) { atomicAdd(mismatches, bad); }
#else
  if (threadIdx.x == 0) { *mismatches = 1; }
#endif
}

/// Whether the current device lays out accumulators as the register epilogue reads them; checked
/// once per process (SIRIUS_VSS_REGISTER_EPILOGUE=0 turns the register epilogue off).
template <class A>
bool accumulator_layout_is_m16n8()
{
  static bool const ok = [] {
    auto const* v = std::getenv("SIRIUS_VSS_REGISTER_EPILOGUE");
    if (v != nullptr && std::strcmp(v, "0") == 0) { return false; }
    int* mismatches = nullptr;
    CUDF_CUDA_TRY(cudaMalloc(&mismatches, sizeof(int)));
    CUDF_CUDA_TRY(cudaMemset(mismatches, 0, sizeof(int)));
    accumulator_layout_kernel<A><<<1, 32>>>(mismatches);
    int host = 1;
    CUDF_CUDA_TRY(cudaMemcpy(&host, mismatches, sizeof(int), cudaMemcpyDeviceToHost));
    CUDF_CUDA_TRY(cudaFree(mismatches));
    return host == 0;
  }();
  return ok;
}

// A few probe rows against a slice: with m this small a 128 x 128 tile is almost all padding and
// the search is bound by reading the slice, so each thread takes one corpus row, streams it with
// 16-byte loads and scores it against every probe row held in shared memory. Same bound, same
// append, same error model (exact int8 dots; FP16 products summed in FP32).
constexpr int kSmallThreads = 256;
constexpr int kSmallMaxDim  = 256;

template <class T, int M, bool kGrouped = false>
__global__ void __launch_bounds__(kSmallThreads)
  bound_filter_small_kernel(T const* __restrict__ x,
                            typename mma_traits<T>::norm const* __restrict__ x_sq,
                            int64_t n,
                            int64_t id_base,
                            int64_t const* __restrict__ id_map,
                            T const* __restrict__ probe,
                            typename mma_traits<T>::norm const* __restrict__ probe_sq,
                            int64_t const* __restrict__ rows,
                            int m,
                            int d,
                            float const* __restrict__ bound,
                            slack_terms slack,
                            int32_t* out_rows,
                            int64_t* out_ids,
                            float* out_d,
                            unsigned long long* count,
                            unsigned long long capacity,
                            group_view group)
{
  constexpr bool kInt8 = sizeof(T) == 1;
  // A grouped launch gives each block one kSmallThreads-row stretch of one slice.
  auto j_first = static_cast<int64_t>(blockIdx.x) * blockDim.x;
  auto j_step  = static_cast<int64_t>(gridDim.x) * blockDim.x;
  if constexpr (kGrouped) {
    auto const si  = find_slice(group, blockIdx.x);
    auto const& sl = group.slices[si];
    x              = static_cast<T const*>(sl.x);
    x_sq           = static_cast<typename mma_traits<T>::norm const*>(sl.x_sq);
    n              = sl.n;
    id_base        = sl.id_base;
    id_map         = sl.id_map;
    rows           = sl.rows;
    m              = static_cast<int>(sl.m);
    j_first        = (static_cast<int64_t>(blockIdx.x) - group.prefix[si]) * blockDim.x;
    j_step         = n;
  }
  // Probe components: int8 packed four to a word for __dp4a, FP16 widened to FP32.
  using Q                = std::conditional_t<kInt8, int, float>;
  constexpr int kPerWord = kInt8 ? 4 : 1;
  __shared__ __align__(16) Q s_probe[M][kSmallMaxDim / kPerWord];
  __shared__ int64_t s_rows[M];
  __shared__ float s_qsq[M];
  __shared__ float s_limit[M];

  int const words = d / kPerWord;
  for (int e = threadIdx.x; e < M * words; e += blockDim.x) {
    int const p = e / words, w = e % words;
    Q v = 0;
    if (p < m) {
      auto const row = rows[p];
      if constexpr (kInt8) {
        v = reinterpret_cast<int const*>(probe + row * d)[w];
      } else {
        v = __half2float(probe[row * d + w]);
      }
    }
    s_probe[p][w] = v;
  }
  for (int p = threadIdx.x; p < M; p += blockDim.x) {
    s_rows[p] = p < m ? rows[p] : -1;
    if (p < m) {
      auto const qsq = static_cast<float>(probe_sq[rows[p]]);
      auto const qn  = sqrtf(qsq);
      s_qsq[p]       = qsq;
      s_limit[p]     = bound[rows[p]] + slack.a * qn * slack.x_max +
                   slack.b * (qn + slack.x_max) * (qn + slack.x_max) + slack.c * (qn + slack.x_max);
    }
  }
  __syncthreads();

  int const lane = threadIdx.x % 32;
  for (int64_t j0 = j_first; j0 < n; j0 += j_step) {
    int64_t const j = j0 + threadIdx.x;
    bool const live = j < n;
    typename mma_traits<T>::accumulator acc[M];
#pragma unroll
    for (int p = 0; p < M; ++p) {
      acc[p] = 0;
    }
    if (live) {
      auto const* xr = reinterpret_cast<int4 const*>(x + j * d);
      // The probe side is read from shared memory 16 bytes at a time: one load per probe row
      // per 16 bytes of the corpus row, not one per component.
      for (int c = 0; c < d / (16 / static_cast<int>(sizeof(T))); ++c) {
        int4 const v = __ldg(xr + c);
        if constexpr (kInt8) {
#pragma unroll
          for (int p = 0; p < M; ++p) {
            int4 const q = *reinterpret_cast<int4 const*>(&s_probe[p][c * 4]);
            acc[p]       = __dp4a(v.x, q.x, acc[p]);
            acc[p]       = __dp4a(v.y, q.y, acc[p]);
            acc[p]       = __dp4a(v.z, q.z, acc[p]);
            acc[p]       = __dp4a(v.w, q.w, acc[p]);
          }
        } else {
          __half2 const* h = reinterpret_cast<__half2 const*>(&v);
          float f[8];
#pragma unroll
          for (int t = 0; t < 4; ++t) {
            float2 const g = __half22float2(h[t]);
            f[2 * t]       = g.x;
            f[2 * t + 1]   = g.y;
          }
#pragma unroll
          for (int p = 0; p < M; ++p) {
            float4 const q0 = *reinterpret_cast<float4 const*>(&s_probe[p][c * 8]);
            float4 const q1 = *reinterpret_cast<float4 const*>(&s_probe[p][c * 8 + 4]);
            acc[p]          = fmaf(f[0], q0.x, acc[p]);
            acc[p]          = fmaf(f[1], q0.y, acc[p]);
            acc[p]          = fmaf(f[2], q0.z, acc[p]);
            acc[p]          = fmaf(f[3], q0.w, acc[p]);
            acc[p]          = fmaf(f[4], q1.x, acc[p]);
            acc[p]          = fmaf(f[5], q1.y, acc[p]);
            acc[p]          = fmaf(f[6], q1.z, acc[p]);
            acc[p]          = fmaf(f[7], q1.w, acc[p]);
          }
        }
      }
    }
    auto const xsq = live ? x_sq[j] : 0;
#pragma unroll
    for (int p = 0; p < M; ++p) {
      bool keep  = false;
      float dist = 0.f;
      if (live && p < m) {
        if constexpr (kInt8) {
          dist = static_cast<float>(static_cast<int32_t>(s_qsq[p]) + xsq - 2 * acc[p]);
        } else {
          dist = s_qsq[p] + xsq - 2.f * acc[p];
        }
        keep = dist <= s_limit[p];
      }
      unsigned const mask = __ballot_sync(0xffffffffu, keep);
      if (mask != 0) {
        int const leader        = __ffs(mask) - 1;
        unsigned long long base = 0;
        if (lane == leader) {
          base = atomicAdd(count, static_cast<unsigned long long>(__popc(mask)));
        }
        base = __shfl_sync(0xffffffffu, base, leader);
        if (keep) {
          auto const q = base + __popc(mask & ((1u << lane) - 1));
          if (q < capacity) {
            out_rows[q] = static_cast<int32_t>(s_rows[p]);
            out_ids[q]  = id_map != nullptr ? id_map[j] : id_base + j;
            out_d[q]    = dist;
          }
        }
      }
    }
  }
}

/// How a single-slice tile launch covers @p m_tiles x @p n_tiles tiles of rows @p row_bytes wide.
/// The search reads every probe tile once per corpus tile, so what decides it is whether the probe
/// side stays in L2. Within a quarter of it (sm_80+), each block keeps one probe tile and walks
/// many corpus tiles, setting the probe rows up once; about 16 waves of two blocks per SM keeps
/// the last wave's idle share small. Otherwise a block per tile, in bands of probe tiles that fill
/// half the L2, each band across the whole corpus before the next. Deep10M-shaped, 10k probes x
/// 1M rows on an RTX A5000 (6 MB L2): int8 96 / 128 wide 23.9 -> 21.7 / 25.6 -> 24.5 ms walking;
/// walking with a probe side past that, half 256 wide 84.6 -> 113.7 ms.
struct tile_launch {
  dim3 grid;
  int band;
};

tile_launch plan_tiles(int64_t m_tiles, int64_t n_tiles, int64_t row_bytes)
{
  int device = 0, major = 0, sms = 0, l2 = 0;
  CUDF_CUDA_TRY(cudaGetDevice(&device));
  CUDF_CUDA_TRY(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
  CUDF_CUDA_TRY(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  CUDF_CUDA_TRY(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device));
  auto const tile_bytes = kTileM * row_bytes;
  if (major >= 8 && m_tiles * tile_bytes <= l2 / 4) {
    auto const want = (int64_t{16} * 2 * sms + m_tiles - 1) / m_tiles;
    return {dim3(static_cast<unsigned>(m_tiles),
                 static_cast<unsigned>(std::clamp<int64_t>(want, 1, n_tiles))),
            static_cast<int>(m_tiles)};
  }
  auto const band = std::clamp<int64_t>(l2 / 2 / tile_bytes, 1, m_tiles);
  return {dim3(static_cast<unsigned>(m_tiles), static_cast<unsigned>(n_tiles)),
          static_cast<int>(band)};
}

/// Corpus tiles of its slice each block of a grouped tile launch takes, for rows @p row_bytes
/// wide. Eight puts the setup -- the slice lookup and the probe rows' gathers -- on eight tiles,
/// but only while the running blocks' probe tiles, two blocks per SM, fit in L2 together: each is
/// read again for every corpus tile. On an RTX A5000 (6 MB L2), 2048 lists of 2000 rows x 800
/// probe rows: int8 96 wide 13.6 -> 8.3 ms walking, half 128 wide 20.6 -> 17.7 ms, but half 768
/// wide 104 -> 132 ms. Below sm_80 the kernel takes one tile per block.
int group_walk(int64_t row_bytes, int blocks_per_sm)
{
  int device = 0, major = 0, sms = 0, l2 = 0;
  CUDF_CUDA_TRY(cudaGetDevice(&device));
  CUDF_CUDA_TRY(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
  CUDF_CUDA_TRY(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  CUDF_CUDA_TRY(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device));
  return major >= 8 && int64_t{blocks_per_sm} * sms * kTileM * row_bytes <= l2 ? 8 : 1;
}

/// Probe-row counts up to this go to bound_filter_small_kernel (SIRIUS_VSS_SMALL_M overrides).
int small_m_limit()
{
  static int const limit = [] {
    auto const* v = std::getenv("SIRIUS_VSS_SMALL_M");
    return v == nullptr ? 16 : std::clamp(std::atoi(v), 0, 16);
  }();
  return limit;
}

template <class T>
bool launch_small(T const* x,
                  typename mma_traits<T>::norm const* x_sq,
                  int64_t n,
                  int64_t id_base,
                  int64_t const* id_map,
                  T const* probe,
                  typename mma_traits<T>::norm const* probe_sq,
                  int64_t const* rows,
                  int64_t m,
                  int64_t dim,
                  float const* bound,
                  slack_terms slack,
                  bound_candidates& out,
                  ::cuda::stream_ref stream)
{
  if (m > small_m_limit() || dim > kSmallMaxDim) { return false; }
  auto const grid =
    static_cast<unsigned>(std::clamp<int64_t>((n + kSmallThreads - 1) / kSmallThreads, 1, 65535));
  auto go = [&](auto kernel) {
    kernel<<<grid, kSmallThreads, 0, stream.get()>>>(
      x,
      x_sq,
      n,
      id_base,
      id_map,
      probe,
      probe_sq,
      rows,
      static_cast<int>(m),
      static_cast<int>(dim),
      bound,
      slack,
      out.rows.data(),
      out.ids.data(),
      out.distances.data(),
      out.count.data(),
      static_cast<unsigned long long>(out.capacity()),
      group_view{});
  };
  if (m <= 1) {
    go(bound_filter_small_kernel<T, 1>);
  } else if (m <= 2) {
    go(bound_filter_small_kernel<T, 2>);
  } else if (m <= 4) {
    go(bound_filter_small_kernel<T, 4>);
  } else if (m <= 8) {
    go(bound_filter_small_kernel<T, 8>);
  } else {
    go(bound_filter_small_kernel<T, 16>);
  }
  CUDF_CUDA_TRY(cudaGetLastError());
  return true;
}

// Stage 2 of the two-stage FP16 filter (f16_prefix_filter): each stage-1 survivor, a probe row
// and a packed (slice, row) position, gets its full-width distance |q|^2 + |x|^2 - 2 q.x from the
// half rows, the products exact in FP32 and summed by FMA, and is appended to the output when
// that is within its row's limit -- the one-stage filter's test on the same rows, norms and limit.
// Eight lanes take a pair, each 16 bytes of the rows at a time. With more survivors than the
// scratch held (*c_count > c_cap) nothing is appended: the gated redo searches the piece again.
// Block 0's first thread adds the launch to stats: survivors (stats[0]), launches (stats[2]) and
// redone (stats[3]); each warp adds the pairs it keeps (stats[4]).
constexpr int kPairThreads = 256;

__global__ void __launch_bounds__(kPairThreads)
  prefix_pairs_kernel(int32_t const* __restrict__ c_rows,
                      int64_t const* __restrict__ c_ids,
                      unsigned long long const* c_count,
                      unsigned long long c_cap,
                      bound_slice const* __restrict__ table,
                      bound_slice single,
                      __half const* __restrict__ probe,
                      float const* __restrict__ probe_sq,
                      int d,
                      float const* __restrict__ bound,
                      int32_t* out_rows,
                      int64_t* out_ids,
                      float* out_d,
                      unsigned long long* count,
                      unsigned long long capacity,
                      unsigned long long* stats)
{
  auto const total = *c_count;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    stats[0] += total;
    stats[2] += 1;
    stats[3] += total > c_cap ? 1 : 0;
  }
  if (total > c_cap) { return; }
  auto const n     = static_cast<int64_t>(total);
  int const lane   = threadIdx.x % 32;
  int const sub    = lane % 8;
  auto const warps = static_cast<int64_t>(gridDim.x) * (blockDim.x / 32);
  int const chunks = d / 8;
  for (int64_t p0 = (static_cast<int64_t>(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32) * 4;
       p0 < n;
       p0 += warps * 4) {
    int64_t const p = p0 + lane / 8;
    bool const live = p < n;
    float dot       = 0.f;
    int32_t r       = 0;
    int64_t j       = 0;
    bound_slice const* sl = &single;
    if (live) {
      r            = c_rows[p];
      auto const c = c_ids[p];
      if (table != nullptr) { sl = table + (c >> 32); }
      j             = c & 0xffffffffll;
      auto const* a = reinterpret_cast<int4 const*>(probe + static_cast<int64_t>(r) * d);
      auto const* b =
        reinterpret_cast<int4 const*>(static_cast<__half const*>(sl->x) + j * static_cast<int64_t>(d));
      for (int k = sub; k < chunks; k += 8) {
        int4 const va  = __ldg(a + k);
        int4 const vb  = __ldg(b + k);
        auto const* ha = reinterpret_cast<__half2 const*>(&va);
        auto const* hb = reinterpret_cast<__half2 const*>(&vb);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          float2 const fa = __half22float2(ha[t]);
          float2 const fb = __half22float2(hb[t]);
          dot             = fmaf(fa.x, fb.x, dot);
          dot             = fmaf(fa.y, fb.y, dot);
        }
      }
    }
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      dot += __shfl_down_sync(0xffffffffu, dot, o, 8);
    }
    bool keep  = false;
    float dist = 0.f;
    if (live && sub == 0) {
      dist = probe_sq[r] + static_cast<float const*>(sl->x_sq)[j] - 2.f * dot;
      keep = dist <= bound[r];
    }
    unsigned const mask = __ballot_sync(0xffffffffu, keep);
    if (mask == 0) { continue; }
    int const leader        = __ffs(mask) - 1;
    unsigned long long base = 0;
    if (lane == leader) {
      base = atomicAdd(count, static_cast<unsigned long long>(__popc(mask)));
      atomicAdd(stats + 4, static_cast<unsigned long long>(__popc(mask)));
    }
    base = __shfl_sync(0xffffffffu, base, leader);
    if (keep) {
      auto const q = base + __popc(mask & ((1u << lane) - 1));
      if (q < capacity) {
        out_rows[q] = r;
        out_ids[q]  = sl->id_map != nullptr ? sl->id_map[j] : sl->id_base + j;
        out_d[q]    = dist;
      }
    }
  }
}

int device_sms()
{
  int device = 0, sms = 0;
  CUDF_CUDA_TRY(cudaGetDevice(&device));
  CUDF_CUDA_TRY(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  return sms;
}

// A row of the pinned column as exact_rows describes it: the blocks of its chunk and the byte
// offset of its first float in them.
struct pinned_row {
  std::byte const* const* blocks;
  int64_t offset;
};

__device__ inline pinned_row locate_pinned_row(exact_rows const& src, int64_t row, int d)
{
  auto const p = src.row_map != nullptr ? src.row_map[row] : row;
  // The last chunk starting at or before p: chunk_rows[lo] <= p < chunk_rows[hi].
  int64_t lo = 0, hi = src.n_chunks;
  while (hi - lo > 1) {
    auto const mid = (lo + hi) / 2;
    if (src.chunk_rows[mid] <= p) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return {
    src.pin_blocks + src.chunk_block[lo],
    src.chunk_offset[lo] + (p - src.chunk_rows[lo]) * d * static_cast<int64_t>(sizeof(float))};
}

__device__ inline float pinned_value(pinned_row const& r, int c, int block_shift)
{
  auto const off  = r.offset + static_cast<int64_t>(c) * static_cast<int64_t>(sizeof(float));
  auto const mask = (int64_t{1} << block_shift) - 1;
  return *reinterpret_cast<float const*>(r.blocks[off >> block_shift] + (off & mask));
}

// One warp per pair: the exact FP32 squared distance between probe row rows[i] (or i / k when
// rows is null) and layout row ids[i], read where src says; with IP, -2 times their FP32 inner
// product instead (the inner-product join's distance).
template <bool IP>
__global__ void exact_distances_kernel(float const* __restrict__ probe,
                                       int32_t const* __restrict__ rows,
                                       int64_t k,
                                       int64_t const* __restrict__ ids,
                                       float* __restrict__ distances,
                                       int64_t n_pairs,
                                       exact_rows const src,
                                       int d,
                                       float const* __restrict__ certain_below,
                                       float certain_value,
                                       int64_t const* __restrict__ order)
{
  int const lane = threadIdx.x % 32;
  for (int64_t j = (blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x) / 32; j < n_pairs;
       j += static_cast<int64_t>(gridDim.x) * blockDim.x / 32) {
    auto const i  = order != nullptr ? order[j] : j;
    auto const id = ids[i];
    if (id < 0) { continue; }
    auto const row = rows != nullptr ? static_cast<int64_t>(rows[i]) : i / k;
    if (certain_below != nullptr) {
      // Lane 0 decides for the warp, so no lane can read the value it overwrites.
      int certain = lane == 0 && distances[i] <= certain_below[row];
      certain     = __shfl_sync(0xffffffffu, certain, 0);
      if (certain) {
        if (lane == 0) { distances[i] = certain_value; }
        continue;
      }
    }
    float const* q = probe + row * d;
    float s        = 0.f;
    if (src.copy_blocks != nullptr) {
      float const* x = src.copy_blocks[id / src.rows_per_block] + (id % src.rows_per_block) * d;
      for (int c = lane; c < d; c += 32) {
        if constexpr (IP) {
          s = fmaf(q[c], x[c], s);
        } else {
          float const t = q[c] - x[c];
          s             = fmaf(t, t, s);
        }
      }
    } else {
      // A pinned row need not start on a 128-byte line (a host chunk's floats follow its other
      // columns), and a warp reading 32 floats from an unaligned start makes two read requests
      // where one would do. So the warp reads the aligned lines covering the row and each lane
      // pairs the float it got with the probe's: 10-15 % of the re-score from host memory.
      auto const x     = locate_pinned_row(src, id, d);
      auto const end   = x.offset + static_cast<int64_t>(d) * static_cast<int64_t>(sizeof(float));
      auto const first = x.offset & ~int64_t{127};
      for (auto line = first; line < end; line += 128) {
        auto const at = line + lane * static_cast<int64_t>(sizeof(float));
        auto const c  = (at - x.offset) / static_cast<int64_t>(sizeof(float));
        if (at >= x.offset && c < d) {
          float const v = pinned_value(pinned_row{x.blocks, at}, 0, src.block_shift);
          if constexpr (IP) {
            s = fmaf(q[c], v, s);
          } else {
            float const t = q[c] - v;
            s             = fmaf(t, t, s);
          }
        }
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o /= 2) {
      s += __shfl_xor_sync(0xffffffffu, s, o);
    }
    if (lane == 0) { distances[i] = IP ? -2.f * s : s; }
  }
}

// The pin row of pair i's layout row, the key the pairs are walked in; past every row for a miss.
__global__ void pin_row_keys_kernel(int64_t const* __restrict__ ids,
                                    int64_t const* __restrict__ row_map,
                                    int64_t n_pairs,
                                    int64_t n_rows,
                                    int64_t* __restrict__ keys,
                                    int64_t* __restrict__ order)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n_pairs;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    auto const id = ids[i];
    keys[i]       = id < 0 ? n_rows : (row_map != nullptr ? row_map[id] : id);
    order[i]      = i;
  }
}

// One warp per sampled row.
__global__ void gather_exact_rows_kernel(exact_rows const src,
                                         int64_t start,
                                         int64_t stride,
                                         int64_t count,
                                         int d,
                                         float* __restrict__ out)
{
  int const lane = threadIdx.x % 32;
  for (int64_t j = (blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x) / 32; j < count;
       j += static_cast<int64_t>(gridDim.x) * blockDim.x / 32) {
    auto const row = start + j * stride;
    auto* o        = out + j * d;
    if (src.copy_blocks != nullptr) {
      float const* x = src.copy_blocks[row / src.rows_per_block] + (row % src.rows_per_block) * d;
      for (int c = lane; c < d; c += 32) {
        o[c] = x[c];
      }
    } else {
      auto const x = locate_pinned_row(src, row, d);
      for (int c = lane; c < d; c += 32) {
        o[c] = pinned_value(x, c, src.block_shift);
      }
    }
  }
}

__global__ void row_max_kernel(float const* acc_d, int64_t n_rows, int64_t k, float* bound)
{
  for (int64_t r = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; r < n_rows;
       r += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    // From -inf, not 0: an inner-product join's distances are negative.
    float b = -INFINITY;
    for (int64_t j = 0; j < k; ++j) {
      b = fmaxf(b, acc_d[r * k + j]);
    }
    bound[r] = b;
  }
}

// bound[rows[i]] = min(itself, the largest of d[i * k .. i * k + k)); the rows are distinct.
__global__ void lower_to_row_max_kernel(
  float const* d, int64_t const* rows, int64_t m, int64_t k, float* bound)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < m;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float b = -INFINITY;
    for (int64_t j = 0; j < k; ++j) {
      b = fmaxf(b, d[i * k + j]);
    }
    auto const r = rows[i];
    if (b < bound[r]) { bound[r] = b; }
  }
}

__global__ void fill_misses_kernel(float* d, int64_t* ids, int64_t n)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    d[i]   = __int_as_float(0x7f800000);
    ids[i] = -1;
  }
}

__global__ void map_ids_kernel(int64_t* ids, int64_t n, int64_t const* __restrict__ id_map)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    if (ids[i] >= 0) { ids[i] = id_map[ids[i]]; }
  }
}

__global__ void merge_keys_kernel(float const* acc_d,
                                  int64_t acc_n,
                                  int64_t k,
                                  int32_t const* cand_rows,
                                  float const* cand_d,
                                  int64_t n_cand,
                                  uint64_t* keys,
                                  int64_t* order,
                                  int32_t* per_row)
{
  auto const total = acc_n + n_cand;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < total;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    uint64_t row;
    float d;
    if (i < acc_n) {
      row = static_cast<uint64_t>(i / k);
      d   = acc_d[i];
    } else {
      row = static_cast<uint64_t>(cand_rows[i - acc_n]);
      d   = cand_d[i - acc_n];
      atomicAdd(per_row + row, 1);
    }
    // The bits flipped so that they order as unsigned integers for any sign (an inner-product
    // join's distances are negative); for d >= 0 (+inf included) the order is the bits' own.
    auto const bits = __float_as_uint(d);
    keys[i]         = (row << 32) | ((bits & 0x80000000u) != 0 ? ~bits : (bits | 0x80000000u));
    order[i]        = i;
  }
}

__global__ void merge_take_kernel(int64_t const* sorted_order,
                                  int32_t const* cand_before,
                                  int64_t n_rows,
                                  int64_t k,
                                  float const* old_d,
                                  int64_t const* old_n,
                                  float const* cand_d,
                                  int64_t const* cand_ids,
                                  float* acc_d,
                                  int64_t* acc_n,
                                  float* bound)
{
  auto const total = n_rows * k;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < total;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    auto const r   = i / k;
    auto const src = sorted_order[i + cand_before[r]];
    float d;
    int64_t id;
    if (src < total) {
      d  = old_d[src];
      id = old_n[src];
    } else {
      d  = cand_d[src - total];
      id = cand_ids[src - total];
    }
    acc_d[i] = d;
    acc_n[i] = id;
    // A row still short of k is not unbounded: the bound it searched under still holds.
    if (i - r * k == k - 1) { bound[r] = fminf(bound[r], d); }
  }
}

// The merge's rank of a distance within a row: its bits flipped so that they order as unsigned
// integers for any sign (an inner-product join's distances are negative).
__device__ __forceinline__ uint32_t merge_rank_bits(float d)
{
  auto const bits = __float_as_uint(d);
  return (bits & 0x80000000u) != 0 ? ~bits : (bits | 0x80000000u);
}

// Stable insertion sort of one accumulator row by merge_rank_bits. A sorted row is only read.
__device__ void sort_acc_row(float* d, int64_t* ids, int64_t k)
{
  for (int64_t a = 1; a < k; ++a) {
    auto const key = merge_rank_bits(d[a]);
    if (merge_rank_bits(d[a - 1]) <= key) { continue; }
    float const dv   = d[a];
    int64_t const iv = ids[a];
    int64_t b        = a;
    while (b > 0 && merge_rank_bits(d[b - 1]) > key) {
      d[b]   = d[b - 1];
      ids[b] = ids[b - 1];
      --b;
    }
    d[b]   = dv;
    ids[b] = iv;
  }
}

__global__ void piece_keys_kernel(int32_t const* cand_rows,
                                  float const* cand_d,
                                  int64_t first,
                                  int64_t n,
                                  uint64_t* keys,
                                  int32_t* order)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    auto const row = static_cast<uint64_t>(cand_rows[first + i]);
    keys[i]        = (row << 32) | merge_rank_bits(cand_d[first + i]);
    order[i]       = static_cast<int32_t>(i);
  }
}

// One thread per row the piece's sorted candidates name, at the first of them: the row's k
// entries become the first k of its entries and its candidates in (rank, entry first, then
// candidate order). The count of candidates taken comes first; then the row is written from its
// end, which never overwrites an entry still to be read.
__global__ void merge_rows_kernel(uint64_t const* keys,
                                  int32_t const* order,
                                  int64_t n,
                                  int64_t first,
                                  float const* cand_d,
                                  int64_t const* cand_ids,
                                  int64_t k,
                                  float* acc_d,
                                  int64_t* acc_n)
{
  for (int64_t j = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; j < n;
       j += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    auto const row = keys[j] >> 32;
    if (j > 0 && (keys[j - 1] >> 32) == row) { continue; }
    auto* d   = acc_d + static_cast<int64_t>(row) * k;
    auto* ids = acc_n + static_cast<int64_t>(row) * k;
    sort_acc_row(d, ids, k);
    int64_t ia = 0, ic = 0;
    for (int64_t t = 0; t < k; ++t) {
      bool const cand_left = j + ic < n && (keys[j + ic] >> 32) == row;
      if (cand_left && static_cast<uint32_t>(keys[j + ic]) < merge_rank_bits(d[ia])) {
        ++ic;
      } else {
        ++ia;
      }
    }
    while (ic > 0) {
      auto const p = ia + ic - 1;
      if (ia == 0 || static_cast<uint32_t>(keys[j + ic - 1]) >= merge_rank_bits(d[ia - 1])) {
        auto const c = first + order[j + ic - 1];
        d[p]         = cand_d[c];
        ids[p]       = cand_ids[c];
        --ic;
      } else {
        d[p]   = d[ia - 1];
        ids[p] = ids[ia - 1];
        --ia;
      }
    }
  }
}

// Every row sorted as the merge ranks (a row the pieces did not reach may not have been), and its
// bound lowered to its k-th distance.
__global__ void settle_rows_kernel(
  float* acc_d, int64_t* acc_n, int64_t n_rows, int64_t k, float* bound)
{
  for (int64_t r = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; r < n_rows;
       r += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    sort_acc_row(acc_d + r * k, acc_n + r * k, k);
    bound[r] = fminf(bound[r], acc_d[r * k + k - 1]);
  }
}

__global__ void kth_bound_kernel(float const* acc_d, int64_t n_rows, int64_t k, float* bound)
{
  for (int64_t r = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; r < n_rows;
       r += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    bound[r] = acc_d[r * k + k - 1];
  }
}

__global__ void sqrt_kernel(float* d, int64_t n)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    d[i] = sqrtf(d[i]);
  }
}

__global__ void fill_kernel(float* d, int64_t n, float value)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    d[i] = value;
  }
}

struct within_distance {
  float const* distances;
  float max_distance;
  __device__ bool operator()(int64_t i) const { return distances[i] <= max_distance; }
};

__global__ void take_kernel(int64_t const* picked,
                            int64_t n,
                            int32_t const* rows,
                            int64_t const* ids,
                            float const* distances,
                            int64_t const* id_map,
                            bool take_sqrt,
                            int32_t* out_rows,
                            int64_t* out_ids,
                            float* out_d)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    auto const src = picked[i];
    out_rows[i]    = rows[src];
    out_ids[i]     = id_map != nullptr ? id_map[ids[src]] : ids[src];
    out_d[i]       = take_sqrt ? sqrtf(fmaxf(distances[src], 0.f)) : distances[src];
  }
}

int grid_for(int64_t n) { return static_cast<int>(std::clamp<int64_t>((n + 255) / 256, 1, 65535)); }

}  // namespace

bound_candidates::bound_candidates(int64_t capacity,
                                   ::cuda::stream_ref stream,
                                   rmm::device_async_resource_ref mr)
  : rows(static_cast<std::size_t>(capacity), stream, mr),
    ids(static_cast<std::size_t>(capacity), stream, mr),
    distances(static_cast<std::size_t>(capacity), stream, mr),
    count(1, stream, mr)
{ CUDF_CUDA_TRY(cudaMemsetAsync(count.data(), 0, sizeof(unsigned long long), stream.get())); }

bool bound_filter_int8_supports(int64_t dim, bool rescored)
{
  // 16-byte loads of whole row segments, and an exact integer compare (bound_filter_kernel's
  // epilogue): codes in [-128, 127] keep every int32 sum under 2^31 and every code distance
  // (<= 255^2 dim) under the limit's 10^9 clamp up to dim = 15,360 (998,784,000). Distances leave
  // the filter rounded up to float, which only ever overstates them -- enough where an FP32
  // re-score answers (INT8 codes). Lossless byte rows answer from those floats themselves, exact
  // only below 2^24, so they keep 256 (255^2 * 256 < 2^24).
  if (dim <= 0 || dim % 16 != 0) { return false; }
  return dim <= (rescored ? int64_t{15'360} : int64_t{256});
}

void bound_filter_int8(int8_t const* x,
                       int32_t const* x_sq,
                       int64_t n,
                       int64_t id_base,
                       int64_t const* id_map,
                       int8_t const* probe,
                       int32_t const* probe_sq,
                       int64_t const* rows,
                       int64_t m,
                       int64_t dim,
                       float const* bound,
                       bound_candidates& out,
                       ::cuda::stream_ref stream)
{
  if (n == 0 || m == 0) { return; }
  CUDF_EXPECTS(bound_filter_int8_supports(dim, /*rescored=*/true),
               "bound_filter_int8: unsupported vector width");
  if (launch_small(x,
                   x_sq,
                   n,
                   id_base,
                   id_map,
                   probe,
                   probe_sq,
                   rows,
                   m,
                   dim,
                   bound,
                   slack_terms{},
                   out,
                   stream)) {
    return;
  }
  CUDF_EXPECTS((n + kTileN - 1) / kTileN <= 65535, "bound_filter_int8: too many corpus rows");
  auto const plan   = plan_tiles((m + kTileM - 1) / kTileM, (n + kTileN - 1) / kTileN, dim);
  auto const kernel = accumulator_layout_is_m16n8<typename mma_traits<int8_t>::accumulator>()
                        ? bound_filter_kernel<int8_t, true>
                        : bound_filter_kernel<int8_t, false>;
  kernel<<<plan.grid, kWarps * 32, 0, stream.get()>>>(
    x,
    x_sq,
    n,
    id_base,
    id_map,
    probe,
    probe_sq,
    rows,
    m,
    static_cast<int>(dim),
    bound,
    slack_terms{},
    out.rows.data(),
    out.ids.data(),
    out.distances.data(),
    out.count.data(),
    static_cast<unsigned long long>(out.capacity()),
    group_view{},
    plan.band,
    stage_view{});
  CUDF_CUDA_TRY(cudaGetLastError());
}

f16_prefix_filter::f16_prefix_filter(int64_t width,
                                     rmm::cuda_stream_view stream,
                                     rmm::device_async_resource_ref mr,
                                     int64_t min_pairs,
                                     int64_t scratch_pairs)
  : _width(width),
    _min_pairs(min_pairs),
    _scratch_pairs(scratch_pairs),
    _stream(stream),
    _mr(mr)
{
  CUDF_EXPECTS(width > 0 && width % 16 == 0, "f16_prefix_filter: width must be a multiple of 16");
}

f16_prefix_filter::~f16_prefix_filter()
{
  if (_event != nullptr) {
    // A copy into the host counters may still be queued.
    cudaEventSynchronize(static_cast<cudaEvent_t>(_event));
    cudaEventDestroy(static_cast<cudaEvent_t>(_event));
  }
  if (_host_stats != nullptr) { cudaFreeHost(_host_stats); }
}

void f16_prefix_filter::set_probe(std::uint16_t const* rows, float const* sq, float const* limit)
{
  _probe_rows  = rows;
  _probe_sq    = sq;
  _probe_limit = limit;
}

void f16_prefix_filter::set_corpus(std::uint16_t const* half_rows,
                                   int64_t n,
                                   int64_t dim,
                                   std::uint16_t const* prefix_rows,
                                   float const* prefix_sq)
{
  _half_base   = half_rows;
  _corpus_n    = n;
  _dim         = dim;
  _prefix_rows = prefix_rows;
  _prefix_sq   = prefix_sq;
}

void f16_prefix_filter::clear_corpus()
{
  _half_base   = nullptr;
  _corpus_n    = 0;
  _prefix_rows = nullptr;
  _prefix_sq   = nullptr;
}

bool f16_prefix_filter::locate(void const* x, int64_t n, int64_t& first) const
{
  if (_half_base == nullptr || x == nullptr) { return false; }
  auto const at = static_cast<std::uint16_t const*>(x) - _half_base;
  if (at < 0 || at % _dim != 0 || at / _dim + n > _corpus_n) { return false; }
  first = at / _dim;
  return true;
}

bool f16_prefix_filter::wants(int64_t pairs, int64_t dim)
{
  if (_probe_rows == nullptr || _half_base == nullptr || dim != _dim || dim <= _width) {
    ++_elsewhere;
    return false;
  }
  // The counters of the launches before the last copy, read only once that copy has landed.
  if (_copy_pending && cudaEventQuery(static_cast<cudaEvent_t>(_event)) == cudaSuccess) {
    _copy_pending = false;
    if (_host_stats[2] >= 2 &&
        _host_stats[0] > _host_stats[1] / static_cast<unsigned long long>(kOffRatio)) {
      _off = true;
    }
  }
  if (_off) {
    ++_after_off;
    return false;
  }
  if (pairs < _min_pairs) {
    ++_below_threshold;
    return false;
  }
  return true;
}

bound_candidates& f16_prefix_filter::scratch()
{
  if (!_scratch) {
    _scratch = std::make_unique<bound_candidates>(_scratch_pairs, _stream, _mr);
    _stats   = std::make_unique<rmm::device_uvector<unsigned long long>>(7, _stream, _mr);
    CUDF_CUDA_TRY(
      cudaMemsetAsync(_stats->data(), 0, 7 * sizeof(unsigned long long), _stream.get()));
    void* pinned = nullptr;
    CUDF_CUDA_TRY(cudaMallocHost(&pinned, 6 * sizeof(unsigned long long)));
    _host_stats = static_cast<unsigned long long*>(pinned);
    std::memset(_host_stats, 0, 6 * sizeof(unsigned long long));
    cudaEvent_t event = nullptr;
    CUDF_CUDA_TRY(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    _event = event;
  }
  return *_scratch;
}

unsigned long long* f16_prefix_filter::stats()
{
  scratch();
  return _stats->data();
}

void f16_prefix_filter::launched(rmm::cuda_stream_view stream)
{
  if (_copy_pending) { return; }
  CUDF_CUDA_TRY(cudaMemcpyAsync(_host_stats,
                                _stats->data(),
                                6 * sizeof(unsigned long long),
                                cudaMemcpyDeviceToHost,
                                stream.get()));
  CUDF_CUDA_TRY(cudaEventRecord(static_cast<cudaEvent_t>(_event), stream.get()));
  _copy_pending = true;
}

f16_prefix_filter::totals f16_prefix_filter::counts()
{
  totals t{};
  t.below_threshold = _below_threshold;
  t.after_off       = _after_off;
  t.elsewhere       = _elsewhere;
  t.off             = _off;
  if (!_scratch) { return t; }
  unsigned long long h[6] = {0, 0, 0, 0, 0, 0};
  CUDF_CUDA_TRY(
    cudaMemcpyAsync(h, _stats->data(), sizeof(h), cudaMemcpyDeviceToHost, _stream.get()));
  _stream.synchronize();
  t.survivors      = static_cast<int64_t>(h[0]);
  t.pairs          = static_cast<int64_t>(h[1]);
  t.launches       = static_cast<int64_t>(h[2]);
  t.redone         = static_cast<int64_t>(h[3]);
  t.kept           = static_cast<int64_t>(h[4]);
  t.infinite_rows  = static_cast<int64_t>(h[5]);
  return t;
}

namespace {

/// One piece of a two-stage launch after its stage 1 filled the scratch: stage 2 over the
/// survivors (@p table, device, or @p single says which corpus rows their positions point into),
/// then the rows with an infinite limit in one stage (unless the piece is redone), then the redo
/// of the whole piece in one stage when the scratch overflowed. @p full runs a one-stage launch of
/// the piece with the given stage view.
template <class Full>
void finish_prefix_launch(f16_prefix_filter& prefix,
                          bound_slice const* table,
                          bound_slice const& single,
                          __half const* probe,
                          float const* probe_sq,
                          int64_t dim,
                          float const* bound,
                          bound_candidates& out,
                          rmm::cuda_stream_view stream,
                          Full&& full)
{
  auto& sc          = prefix.scratch();
  auto const cap    = static_cast<unsigned long long>(sc.capacity());
  auto const blocks = static_cast<unsigned>(device_sms() * 8);
  prefix_pairs_kernel<<<blocks, kPairThreads, 0, stream.get()>>>(
    sc.rows.data(),
    sc.ids.data(),
    sc.count.data(),
    cap,
    table,
    single,
    probe,
    probe_sq,
    static_cast<int>(dim),
    bound,
    out.rows.data(),
    out.ids.data(),
    out.distances.data(),
    out.count.data(),
    static_cast<unsigned long long>(out.capacity()),
    prefix.stats());
  CUDF_CUDA_TRY(cudaGetLastError());
  stage_view infinite{};
  infinite.gate          = prefix.launch_infinite();
  infinite.gate_cap      = 0;
  infinite.hold          = sc.count.data();
  infinite.hold_cap      = cap;
  infinite.only_infinite = true;
  full(infinite);
  CUDF_CUDA_TRY(cudaGetLastError());
  stage_view redo{};
  redo.gate     = sc.count.data();
  redo.gate_cap = cap;
  full(redo);
  CUDF_CUDA_TRY(cudaGetLastError());
  prefix.launched(stream);
}

/// Stage 1's view: rows with an infinite limit take no part, and are counted.
stage_view stage_one(f16_prefix_filter& prefix, float const* bound)
{
  stage_view v{};
  v.full_limit = bound;
  v.stats      = prefix.stats();
  v.infinite   = prefix.launch_infinite();
  return v;
}

void reset_launch(f16_prefix_filter& prefix, rmm::cuda_stream_view stream)
{
  CUDF_CUDA_TRY(cudaMemsetAsync(
    prefix.scratch().count.data(), 0, sizeof(unsigned long long), stream.get()));
  CUDF_CUDA_TRY(
    cudaMemsetAsync(prefix.launch_infinite(), 0, sizeof(unsigned long long), stream.get()));
}

/// The tile class of a grouped FP16 launch in two stages (f16_prefix_filter), in batches of at
/// most kPiecePairs pairs, a slice past that cut along its corpus rows. @p first holds each
/// slice's first row in the filter's corpus chunk.
void prefix_group(std::vector<bound_slice> const& v,
                  std::vector<int64_t> const& first,
                  __half const* probe,
                  float const* probe_sq,
                  int64_t dim,
                  float const* bound,
                  bound_candidates& out,
                  f16_prefix_filter& prefix,
                  rmm::cuda_stream_view stream,
                  rmm::device_async_resource_ref mr)
{
  auto const kernel = accumulator_layout_is_m16n8<float>()
                        ? bound_filter_kernel<__half, true, true, true>
                        : bound_filter_kernel<__half, false, true, true>;
  auto const width  = prefix.width();
  auto const* prefix_rows = reinterpret_cast<__half const*>(prefix.corpus_prefix_rows());
  std::vector<bound_slice> pieces;
  std::vector<int64_t> piece_first;
  for (std::size_t i = 0; i < v.size(); ++i) {
    auto const& sl = v[i];
    auto const step =
      std::max<int64_t>(kTileN, f16_prefix_filter::kPiecePairs / std::max<int64_t>(sl.m, 1) /
                                  kTileN * kTileN);
    for (int64_t o = 0; o < sl.n; o += step) {
      auto piece = sl;
      piece.x    = static_cast<__half const*>(sl.x) + o * dim;
      piece.x_sq = static_cast<float const*>(sl.x_sq) + o;
      piece.n    = std::min(step, sl.n - o);
      piece.id_base += o;
      if (piece.id_map != nullptr) { piece.id_map += o; }
      pieces.push_back(piece);
      piece_first.push_back(first[i] + o);
    }
  }
  int const walk_1 = group_walk(width * 2, 2), walk_full = group_walk(dim * 2, 2);
  auto prefix_of = [&](std::vector<bound_slice> const& b, int walk) {
    std::vector<int64_t> p(b.size() + 1, 0);
    for (std::size_t i = 0; i < b.size(); ++i) {
      auto const n_tiles = (b[i].n + kTileN - 1) / kTileN;
      p[i + 1] = p[i] + ((b[i].m + kTileM - 1) / kTileM) * ((n_tiles + walk - 1) / walk);
    }
    CUDF_EXPECTS(p.back() <= std::numeric_limits<int>::max(),
                 "bound_filter_group: too many blocks for one launch");
    return p;
  };
  for (std::size_t from = 0; from < pieces.size();) {
    std::vector<bound_slice> batch, stage1;
    int64_t pairs = 0;
    auto to       = from;
    for (; to < pieces.size(); ++to) {
      auto const p = pieces[to].n * pieces[to].m;
      if (!batch.empty() && pairs + p > f16_prefix_filter::kPiecePairs) { break; }
      pairs += p;
      batch.push_back(pieces[to]);
      // Stage 1 reads the slice's prefix rows and their norms, and leaves (slice, row) positions
      // for stage 2 to resolve against the batch's table.
      auto s1    = pieces[to];
      s1.x       = prefix_rows + piece_first[to] * width;
      s1.x_sq    = prefix.corpus_prefix_sq() + piece_first[to];
      s1.id_base = static_cast<int64_t>(batch.size() - 1) << 32;
      s1.id_map  = nullptr;
      stage1.push_back(s1);
    }
    from = to;
    auto const p1 = prefix_of(stage1, walk_1), pf = prefix_of(batch, walk_full);
    auto const table_bytes  = batch.size() * sizeof(bound_slice);
    auto const prefix_bytes = p1.size() * sizeof(int64_t);
    rmm::device_buffer tables(2 * table_bytes + 2 * prefix_bytes, stream, mr);
    auto* base     = static_cast<std::byte*>(tables.data());
    auto* d_batch  = reinterpret_cast<bound_slice*>(base);
    auto* d_stage1 = reinterpret_cast<bound_slice*>(base + table_bytes);
    auto* d_p1     = reinterpret_cast<int64_t*>(base + 2 * table_bytes);
    auto* d_pf     = reinterpret_cast<int64_t*>(base + 2 * table_bytes + prefix_bytes);
    // From pageable vectors, so each copy has completed when its call returns.
    CUDF_CUDA_TRY(
      cudaMemcpyAsync(d_batch, batch.data(), table_bytes, cudaMemcpyHostToDevice, stream.get()));
    CUDF_CUDA_TRY(
      cudaMemcpyAsync(d_stage1, stage1.data(), table_bytes, cudaMemcpyHostToDevice, stream.get()));
    CUDF_CUDA_TRY(
      cudaMemcpyAsync(d_p1, p1.data(), prefix_bytes, cudaMemcpyHostToDevice, stream.get()));
    CUDF_CUDA_TRY(
      cudaMemcpyAsync(d_pf, pf.data(), prefix_bytes, cudaMemcpyHostToDevice, stream.get()));
    reset_launch(prefix, stream);
    auto& sc            = prefix.scratch();
    auto const n_slices = static_cast<int>(batch.size());
    kernel<<<static_cast<unsigned>(p1.back()), kWarps * 32, 0, stream.get()>>>(
      nullptr,
      nullptr,
      0,
      0,
      nullptr,
      reinterpret_cast<__half const*>(prefix.probe_prefix_rows()),
      prefix.probe_prefix_sq(),
      nullptr,
      0,
      static_cast<int>(width),
      prefix.probe_prefix_limit(),
      slack_terms{},
      sc.rows.data(),
      sc.ids.data(),
      sc.distances.data(),
      sc.count.data(),
      static_cast<unsigned long long>(sc.capacity()),
      group_view{d_stage1, d_p1, n_slices, walk_1},
      1,
      stage_one(prefix, bound));
    CUDF_CUDA_TRY(cudaGetLastError());
    finish_prefix_launch(
      prefix, d_batch, bound_slice{}, probe, probe_sq, dim, bound, out, stream, [&](stage_view v) {
        kernel<<<static_cast<unsigned>(pf.back()), kWarps * 32, 0, stream.get()>>>(
          nullptr,
          nullptr,
          0,
          0,
          nullptr,
          probe,
          probe_sq,
          nullptr,
          0,
          static_cast<int>(dim),
          bound,
          slack_terms{},
          out.rows.data(),
          out.ids.data(),
          out.distances.data(),
          out.count.data(),
          static_cast<unsigned long long>(out.capacity()),
          group_view{d_batch, d_pf, n_slices, walk_full},
          1,
          v);
      });
  }
}

}  // namespace

void bound_filter_group(std::vector<bound_slice> const& slices,
                        bool f16,
                        void const* probe,
                        void const* probe_sq,
                        int64_t dim,
                        float const* bound,
                        bound_candidates& out,
                        ::cuda::stream_ref stream,
                        rmm::device_async_resource_ref mr,
                        f16_prefix_filter* prefix)
{
  // Classes 0..4 go to the few-rows kernel with M = 1, 2, 4, 8, 16 probe rows; class 5 to tiles.
  std::array<std::vector<bound_slice>, 6> classes;
  bool const small_ok = dim <= kSmallMaxDim;
  for (auto const& sl : slices) {
    if (sl.n == 0 || sl.m == 0) { continue; }
    std::size_t c = 5;
    if (small_ok && sl.m <= small_m_limit()) {
      c = sl.m <= 1 ? 0 : sl.m <= 2 ? 1 : sl.m <= 4 ? 2 : sl.m <= 8 ? 3 : 4;
    }
    classes[c].push_back(sl);
  }
  // The slice table and each slice's first block, copied beside each other; freed on the stream
  // once the launch that reads them is done.
  bool const cutlass = f16 && bound_filter_f16_uses_cutlass(dim);
  auto launch        = [&](std::vector<bound_slice> const& v, bool tile, auto&& go) {
    if (v.empty()) { return; }
    int const tile_m = cutlass ? kCutlassTileM : kTileM, tile_n = cutlass ? kCutlassTileN : kTileN;
    int const walk = tile ? group_walk(dim * (f16 ? 2 : 1), cutlass ? 1 : 2) : 1;
    std::vector<int64_t> prefix(v.size() + 1, 0);
    for (std::size_t i = 0; i < v.size(); ++i) {
      auto const n_tiles = (v[i].n + tile_n - 1) / tile_n;
      auto const blocks  = tile ? ((v[i].m + tile_m - 1) / tile_m) * ((n_tiles + walk - 1) / walk)
                                       : (v[i].n + kSmallThreads - 1) / kSmallThreads;
      prefix[i + 1]      = prefix[i] + blocks;
    }
    CUDF_EXPECTS(prefix.back() <= std::numeric_limits<int>::max(),
                 "bound_filter_group: too many blocks for one launch");
    auto const table_bytes = v.size() * sizeof(bound_slice);
    rmm::device_buffer table(table_bytes + prefix.size() * sizeof(int64_t), stream, mr);
    auto* device_prefix =
      reinterpret_cast<int64_t*>(static_cast<std::byte*>(table.data()) + table_bytes);
    CUDF_CUDA_TRY(
      cudaMemcpyAsync(table.data(), v.data(), table_bytes, cudaMemcpyHostToDevice, stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(device_prefix,
                                  prefix.data(),
                                  prefix.size() * sizeof(int64_t),
                                  cudaMemcpyHostToDevice,
                                  stream.get()));
    if (tile && cutlass) { ++n_cutlass_group; }
    go(static_cast<unsigned>(prefix.back()),
       group_view{static_cast<bound_slice const*>(table.data()),
                  device_prefix,
                  static_cast<int>(v.size()),
                  walk});
    CUDF_CUDA_TRY(cudaGetLastError());
  };
  auto run = [&](auto element) {
    using T         = decltype(element);
    using N         = typename mma_traits<T>::norm;
    auto const* p   = static_cast<T const*>(probe);
    auto const* psq = static_cast<N const*>(probe_sq);
    auto small      = [&](std::size_t c, auto kernel) {
      launch(classes[c], false, [&](unsigned blocks, group_view g) {
        kernel<<<blocks, kSmallThreads, 0, stream.get()>>>(
          nullptr,
          nullptr,
          0,
          0,
          nullptr,
          p,
          psq,
          nullptr,
          0,
          static_cast<int>(dim),
          bound,
          slack_terms{},
          out.rows.data(),
          out.ids.data(),
          out.distances.data(),
          out.count.data(),
          static_cast<unsigned long long>(out.capacity()),
          g);
      });
    };
    small(0, bound_filter_small_kernel<T, 1, true>);
    small(1, bound_filter_small_kernel<T, 2, true>);
    small(2, bound_filter_small_kernel<T, 4, true>);
    small(3, bound_filter_small_kernel<T, 8, true>);
    small(4, bound_filter_small_kernel<T, 16, true>);
    if constexpr (std::is_same_v<T, __half>) {
      // Two stages on the fused kernel, on compute capability 8 too.
      if (prefix != nullptr && !classes[5].empty()) {
        int64_t pairs = 0;
        for (auto const& sl : classes[5]) {
          pairs += sl.n * sl.m;
        }
        std::vector<int64_t> first(classes[5].size());
        bool located = true;
        for (std::size_t i = 0; i < classes[5].size() && located; ++i) {
          located = prefix->locate(classes[5][i].x, classes[5][i].n, first[i]);
        }
        if (located && prefix->wants(pairs, dim)) {
          prefix_group(classes[5], first, p, psq, dim, bound, out, *prefix, stream, mr);
          return;
        }
      }
    }
    if (cutlass) {
      launch(classes[5], true, [&](unsigned blocks, group_view g) {
        bound_filter_f16_cutlass_group(
          g.slices,
          g.prefix,
          g.n_slices,
          blocks,
          g.walk,
          cutlass_filter_args{probe,
                              static_cast<float const*>(probe_sq),
                              bound,
                              float16_slack{},
                              static_cast<int>(dim),
                              out.rows.data(),
                              out.ids.data(),
                              out.distances.data(),
                              out.count.data(),
                              static_cast<unsigned long long>(out.capacity())},
          stream);
      });
      return;
    }
    auto const kernel = accumulator_layout_is_m16n8<typename mma_traits<T>::accumulator>()
                          ? bound_filter_kernel<T, true, true>
                          : bound_filter_kernel<T, false, true>;
    launch(classes[5], true, [&](unsigned blocks, group_view g) {
      kernel<<<blocks, kWarps * 32, 0, stream.get()>>>(
        nullptr,
        nullptr,
        0,
        0,
        nullptr,
        p,
        psq,
        nullptr,
        0,
        static_cast<int>(dim),
        bound,
        slack_terms{},
        out.rows.data(),
        out.ids.data(),
        out.distances.data(),
        out.count.data(),
        static_cast<unsigned long long>(out.capacity()),
        g,
        1,
        stage_view{});
    });
  };
  if (f16) {
    run(__half{});
  } else {
    run(int8_t{});
  }
}

bool bound_filter_f16_supports(int64_t dim) { return dim > 0 && dim % 16 == 0; }

int64_t bound_filter_f16_group_slice_bytes()
{
  int device = 0, l2 = 0;
  CUDF_CUDA_TRY(cudaGetDevice(&device));
  CUDF_CUDA_TRY(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device));
  return l2 / 2;
}

f16_filter_launches f16_filter_launch_counts()
{
  return {n_cutlass_single.load(), n_cutlass_group.load(), n_fused_single.load()};
}

bool bound_filter_f16_uses_cutlass(int64_t dim)
{
  static std::string_view const impl = [] {
    auto const* v = std::getenv("SIRIUS_VSS_BOUND_IMPL");
    return v == nullptr ? std::string_view{} : std::string_view{v};
  }();
  // CUTLASS's mainloop steps 32 components and leaves what an access past the row would load
  // stale (its kNone clear option): a tail of 16 would be multiplied in as garbage.
  if (impl == "fused" || dim % 32 != 0) { return false; }
  int device = 0, major = 0;
  CUDF_CUDA_TRY(cudaGetDevice(&device));
  CUDF_CUDA_TRY(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
  // By default only compute capability 8: kCutlassMinDim and the launch policy come from an sm_86
  // part, and no newer generation has run this kernel.
  return impl == "cutlass" ? major >= 8 : major == 8 && dim >= kCutlassMinDim;
}

void bound_filter_f16(std::uint16_t const* x,
                      float const* x_sq,
                      int64_t n,
                      int64_t id_base,
                      std::uint16_t const* probe,
                      float const* probe_sq,
                      int64_t const* rows,
                      int64_t m,
                      int64_t dim,
                      float const* bound,
                      float16_slack const& slack,
                      bound_candidates& out,
                      ::cuda::stream_ref stream,
                      f16_prefix_filter* prefix)
{
  if (n == 0 || m == 0) { return; }
  CUDF_EXPECTS(bound_filter_f16_supports(dim), "bound_filter_f16: unsupported vector width");
  if (launch_small(reinterpret_cast<__half const*>(x),
                   x_sq,
                   n,
                   id_base,
                   nullptr,
                   reinterpret_cast<__half const*>(probe),
                   probe_sq,
                   rows,
                   m,
                   dim,
                   bound,
                   slack_terms{slack.a, slack.b, slack.c, slack.x_max},
                   out,
                   stream)) {
    return;
  }
  bool const no_slack = slack.a == 0.f && slack.b == 0.f && slack.c == 0.f;
  int64_t first        = 0;
  if (prefix != nullptr && no_slack && prefix->locate(x, n, first) && prefix->wants(n * m, dim)) {
    // Two stages on the fused kernel, on compute capability 8 too.
    auto const kernel  = accumulator_layout_is_m16n8<float>()
                           ? bound_filter_kernel<__half, true, false, true>
                           : bound_filter_kernel<__half, false, false, true>;
    auto const width   = prefix->width();
    auto const m_tiles = (m + kTileM - 1) / kTileM;
    auto const step =
      std::max<int64_t>(kTileN, f16_prefix_filter::kPiecePairs / m / kTileN * kTileN);
    auto const* hx = reinterpret_cast<__half const*>(x);
    auto const* hp = reinterpret_cast<__half const*>(probe);
    auto const* px = reinterpret_cast<__half const*>(prefix->corpus_prefix_rows());
    for (int64_t o = 0; o < n; o += step) {
      auto const pn      = std::min(step, n - o);
      auto const n_tiles = (pn + kTileN - 1) / kTileN;
      CUDF_EXPECTS(n_tiles <= 65535, "bound_filter_f16: too many corpus rows");
      reset_launch(*prefix, stream);
      auto& sc      = prefix->scratch();
      auto const p1 = plan_tiles(m_tiles, n_tiles, width * static_cast<int64_t>(sizeof(__half)));
      kernel<<<p1.grid, kWarps * 32, 0, stream.get()>>>(
        px + (first + o) * width,
        prefix->corpus_prefix_sq() + first + o,
        pn,
        0,
        nullptr,
        reinterpret_cast<__half const*>(prefix->probe_prefix_rows()),
        prefix->probe_prefix_sq(),
        rows,
        m,
        static_cast<int>(width),
        prefix->probe_prefix_limit(),
        slack_terms{},
        sc.rows.data(),
        sc.ids.data(),
        sc.distances.data(),
        sc.count.data(),
        static_cast<unsigned long long>(sc.capacity()),
        group_view{},
        p1.band,
        stage_one(*prefix, bound));
      CUDF_CUDA_TRY(cudaGetLastError());
      auto const piece = bound_slice{hx + o * dim, x_sq + o, pn, id_base + o, nullptr, rows, m};
      auto const pf = plan_tiles(m_tiles, n_tiles, dim * static_cast<int64_t>(sizeof(__half)));
      finish_prefix_launch(
        *prefix, nullptr, piece, hp, probe_sq, dim, bound, out, stream, [&](stage_view v) {
          kernel<<<pf.grid, kWarps * 32, 0, stream.get()>>>(hx + o * dim,
                                                             x_sq + o,
                                                             pn,
                                                             id_base + o,
                                                             nullptr,
                                                             hp,
                                                             probe_sq,
                                                             rows,
                                                             m,
                                                             static_cast<int>(dim),
                                                             bound,
                                                             slack_terms{},
                                                             out.rows.data(),
                                                             out.ids.data(),
                                                             out.distances.data(),
                                                             out.count.data(),
                                                             static_cast<unsigned long long>(
                                                               out.capacity()),
                                                             group_view{},
                                                             pf.band,
                                                             v);
        });
    }
    return;
  }
  if (bound_filter_f16_uses_cutlass(dim)) {
    ++n_cutlass_single;
    bound_filter_f16_cutlass(bound_slice{x, x_sq, n, id_base, nullptr, rows, m},
                             cutlass_filter_args{probe,
                                                 probe_sq,
                                                 bound,
                                                 slack,
                                                 static_cast<int>(dim),
                                                 out.rows.data(),
                                                 out.ids.data(),
                                                 out.distances.data(),
                                                 out.count.data(),
                                                 static_cast<unsigned long long>(out.capacity())},
                             stream);
    return;
  }
  ++n_fused_single;
  CUDF_EXPECTS((n + kTileN - 1) / kTileN <= 65535, "bound_filter_f16: too many corpus rows");
  auto const plan   = plan_tiles((m + kTileM - 1) / kTileM,
                               (n + kTileN - 1) / kTileN,
                               dim * static_cast<int64_t>(sizeof(__half)));
  auto const kernel = accumulator_layout_is_m16n8<typename mma_traits<__half>::accumulator>()
                        ? bound_filter_kernel<__half, true>
                        : bound_filter_kernel<__half, false>;
  kernel<<<plan.grid, kWarps * 32, 0, stream.get()>>>(
    reinterpret_cast<__half const*>(x),
    x_sq,
    n,
    id_base,
    nullptr,
    reinterpret_cast<__half const*>(probe),
    probe_sq,
    rows,
    m,
    static_cast<int>(dim),
    bound,
    slack_terms{slack.a, slack.b, slack.c, slack.x_max},
    out.rows.data(),
    out.ids.data(),
    out.distances.data(),
    out.count.data(),
    static_cast<unsigned long long>(out.capacity()),
    group_view{},
    plan.band,
    stage_view{});
  CUDF_CUDA_TRY(cudaGetLastError());
}

std::size_t exact_distances_pin_scratch(int64_t n_pairs)
{
  if (n_pairs <= 1) { return 0; }
  std::size_t temp_bytes = 0;
  CUDF_CUDA_TRY(cub::DeviceRadixSort::SortPairs(nullptr,
                                                temp_bytes,
                                                static_cast<int64_t const*>(nullptr),
                                                static_cast<int64_t*>(nullptr),
                                                static_cast<int64_t const*>(nullptr),
                                                static_cast<int64_t*>(nullptr),
                                                n_pairs,
                                                0,
                                                64));
  // keys, keys_sorted, unsorted and order, as exact_distances() allocates them.
  return static_cast<std::size_t>(n_pairs) * 4 * sizeof(int64_t) + temp_bytes;
}

void exact_distances(float const* probe,
                     int32_t const* rows,
                     int64_t k,
                     int64_t const* ids,
                     float* distances,
                     int64_t n_pairs,
                     exact_rows const& source,
                     int64_t dim,
                     ::cuda::stream_ref stream,
                     rmm::device_async_resource_ref mr,
                     float const* certain_below,
                     float certain_value,
                     bool inner_product)
{
  if (n_pairs == 0) { return; }
  // From the pin, the pairs are taken in pin-row order. A copy in layout order kept each
  // cluster's rows together, so the pairs, which arrive by cluster, read it a region at a time;
  // their pin rows lie anywhere in the column, and read in arrival order they took twice as long
  // (Deep100M in host memory: 37 ms against the copy's 16; sorted, 19).
  std::optional<rmm::device_uvector<int64_t>> order;
  if (source.pin_blocks != nullptr && n_pairs > 1) {
    rmm::device_uvector<int64_t> keys(n_pairs, stream, mr), keys_sorted(n_pairs, stream, mr);
    rmm::device_uvector<int64_t> unsorted(n_pairs, stream, mr);
    order.emplace(n_pairs, stream, mr);
    pin_row_keys_kernel<<<grid_for(n_pairs), 256, 0, stream.get()>>>(
      ids, source.row_map, n_pairs, source.n_rows, keys.data(), unsorted.data());
    CUDF_CUDA_TRY(cudaGetLastError());
    int bits = 1;
    while ((int64_t{1} << bits) <= source.n_rows) {
      ++bits;
    }
    std::size_t temp_bytes = 0;
    CUDF_CUDA_TRY(cub::DeviceRadixSort::SortPairs(nullptr,
                                                  temp_bytes,
                                                  keys.data(),
                                                  keys_sorted.data(),
                                                  unsorted.data(),
                                                  order->data(),
                                                  n_pairs,
                                                  0,
                                                  bits,
                                                  stream.get()));
    rmm::device_buffer temp(temp_bytes, stream, mr);
    CUDF_CUDA_TRY(cub::DeviceRadixSort::SortPairs(temp.data(),
                                                  temp_bytes,
                                                  keys.data(),
                                                  keys_sorted.data(),
                                                  unsorted.data(),
                                                  order->data(),
                                                  n_pairs,
                                                  0,
                                                  bits,
                                                  stream.get()));
  }
  auto const warps_per_block = 8;
  auto const grid            = static_cast<int>(
    std::clamp<int64_t>((n_pairs + warps_per_block - 1) / warps_per_block, 1, 65535));
  (inner_product ? exact_distances_kernel<true>
                 : exact_distances_kernel<false>)<<<grid, warps_per_block * 32, 0, stream.get()>>>(
    probe,
    rows,
    k,
    ids,
    distances,
    n_pairs,
    source,
    static_cast<int>(dim),
    certain_below,
    certain_value,
    order ? order->data() : nullptr);
  CUDF_CUDA_TRY(cudaGetLastError());
}

void gather_exact_rows(exact_rows const& source,
                       int64_t start,
                       int64_t stride,
                       int64_t count,
                       int64_t dim,
                       float* out,
                       ::cuda::stream_ref stream)
{
  if (count <= 0) { return; }
  auto const warps_per_block = 8;
  auto const grid            = static_cast<int>(
    std::clamp<int64_t>((count + warps_per_block - 1) / warps_per_block, 1, 65535));
  gather_exact_rows_kernel<<<grid, warps_per_block * 32, 0, stream.get()>>>(
    source, start, stride, count, static_cast<int>(dim), out);
  CUDF_CUDA_TRY(cudaGetLastError());
}

void row_max_bound(
  float const* acc_distances, int64_t n_rows, int64_t k, float* bound, ::cuda::stream_ref stream)
{
  if (n_rows == 0) { return; }
  row_max_kernel<<<grid_for(n_rows), 256, 0, stream.get()>>>(acc_distances, n_rows, k, bound);
  CUDF_CUDA_TRY(cudaGetLastError());
}

void lower_bound_to_row_max(float const* distances,
                            int64_t const* rows,
                            int64_t m,
                            int64_t k,
                            float* bound,
                            rmm::cuda_stream_view stream)
{
  if (m == 0) { return; }
  lower_to_row_max_kernel<<<grid_for(m), 256, 0, stream.get()>>>(distances, rows, m, k, bound);
  CUDF_CUDA_TRY(cudaGetLastError());
}

void fill_misses(float* distances, int64_t* ids, int64_t n, ::cuda::stream_ref stream)
{
  if (n == 0) { return; }
  fill_misses_kernel<<<grid_for(n), 256, 0, stream.get()>>>(distances, ids, n);
  CUDF_CUDA_TRY(cudaGetLastError());
}

void map_ids(int64_t* ids, int64_t n, int64_t const* id_map, ::cuda::stream_ref stream)
{
  if (n == 0) { return; }
  map_ids_kernel<<<grid_for(n), 256, 0, stream.get()>>>(ids, n, id_map);
  CUDF_CUDA_TRY(cudaGetLastError());
}

namespace {

// Candidates the row merge sorts at a time, which bounds its scratch (24 bytes a candidate).
constexpr int64_t kMergePieceCandidates = int64_t{1} << 24;

bool full_merge_forced()
{
  static bool const on = [] {
    auto const* v = std::getenv("SIRIUS_VSS_FULL_MERGE");
    return v != nullptr && std::string_view{v} == "1";
  }();
  return on;
}

int merge_row_bits(int64_t n_rows)
{
  int row_bits = 1;
  while ((int64_t{1} << row_bits) < n_rows) {
    ++row_bits;
  }
  return row_bits;
}

std::size_t row_merge_sort_bytes(int64_t piece, int row_bits)
{
  std::size_t bytes = 0;
  cub::DoubleBuffer<uint64_t> keys(nullptr, nullptr);
  cub::DoubleBuffer<int32_t> order(nullptr, nullptr);
  CUDF_CUDA_TRY(cub::DeviceRadixSort::SortPairs(
    static_cast<void*>(nullptr), bytes, keys, order, piece, 0, 32 + row_bits));
  return bytes;
}

}  // namespace

void merge_bound_candidates(float* acc_distances,
                            int64_t* acc_neighbors,
                            int64_t n_rows,
                            int64_t k,
                            bound_candidates const& candidates,
                            int64_t n_candidates,
                            float* bound,
                            ::cuda::stream_ref stream,
                            rmm::device_async_resource_ref mr,
                            int64_t piece_candidates)
{
  if (n_candidates == 0) { return; }
  if (full_merge_forced()) {
    merge_bound_candidates_full(
      acc_distances, acc_neighbors, n_rows, k, candidates, n_candidates, bound, stream, mr);
    return;
  }
  // Pieces merged one after another rank as one merge does: each merge's result is in rank order
  // with entries before candidates on ties, and the candidates keep their order.
  auto const piece = std::min(n_candidates,
                              piece_candidates > 0 ? piece_candidates : kMergePieceCandidates);
  auto const row_bits = merge_row_bits(n_rows);
  rmm::device_uvector<uint64_t> keys(piece, stream, mr), keys_alt(piece, stream, mr);
  rmm::device_uvector<int32_t> order(piece, stream, mr), order_alt(piece, stream, mr);
  auto sort_bytes = row_merge_sort_bytes(piece, row_bits);
  rmm::device_buffer temp(std::max<std::size_t>(sort_bytes, 1), stream, mr);
  for (int64_t first = 0; first < n_candidates; first += piece) {
    auto const n = std::min(piece, n_candidates - first);
    piece_keys_kernel<<<grid_for(n), 256, 0, stream.get()>>>(
      candidates.rows.data(), candidates.distances.data(), first, n, keys.data(), order.data());
    CUDF_CUDA_TRY(cudaGetLastError());
    // Stable: equal candidates keep their order.
    cub::DoubleBuffer<uint64_t> sorted_keys(keys.data(), keys_alt.data());
    cub::DoubleBuffer<int32_t> sorted_order(order.data(), order_alt.data());
    CUDF_CUDA_TRY(cub::DeviceRadixSort::SortPairs(
      temp.data(), sort_bytes, sorted_keys, sorted_order, n, 0, 32 + row_bits, stream.get()));
    merge_rows_kernel<<<grid_for(n), 256, 0, stream.get()>>>(sorted_keys.Current(),
                                                             sorted_order.Current(),
                                                             n,
                                                             first,
                                                             candidates.distances.data(),
                                                             candidates.ids.data(),
                                                             k,
                                                             acc_distances,
                                                             acc_neighbors);
    CUDF_CUDA_TRY(cudaGetLastError());
  }
  settle_rows_kernel<<<grid_for(n_rows), 256, 0, stream.get()>>>(
    acc_distances, acc_neighbors, n_rows, k, bound);
  CUDF_CUDA_TRY(cudaGetLastError());
}

void merge_bound_candidates_full(float* acc_distances,
                                 int64_t* acc_neighbors,
                                 int64_t n_rows,
                                 int64_t k,
                                 bound_candidates const& candidates,
                                 int64_t n_candidates,
                                 float* bound,
                                 rmm::cuda_stream_view stream,
                                 rmm::device_async_resource_ref mr)
{
  if (n_candidates == 0) { return; }
  auto const acc_n = n_rows * k;
  auto const total = acc_n + n_candidates;
  rmm::device_uvector<uint64_t> keys(total, stream, mr), keys_sorted(total, stream, mr);
  rmm::device_uvector<int64_t> order(total, stream, mr), order_sorted(total, stream, mr);
  rmm::device_uvector<int32_t> per_row(n_rows + 1, stream, mr);
  CUDF_CUDA_TRY(cudaMemsetAsync(per_row.data(), 0, per_row.size() * sizeof(int32_t), stream.get()));
  merge_keys_kernel<<<grid_for(total), 256, 0, stream.get()>>>(acc_distances,
                                                               acc_n,
                                                               k,
                                                               candidates.rows.data(),
                                                               candidates.distances.data(),
                                                               n_candidates,
                                                               keys.data(),
                                                               order.data(),
                                                               per_row.data());
  CUDF_CUDA_TRY(cudaGetLastError());

  // Radix sort is stable and the accumulator entries come first, so they win ties.
  int row_bits = 1;
  while ((int64_t{1} << row_bits) < n_rows) {
    ++row_bits;
  }
  std::size_t sort_bytes = 0, scan_bytes = 0;
  CUDF_CUDA_TRY(cub::DeviceRadixSort::SortPairs(nullptr,
                                                sort_bytes,
                                                keys.data(),
                                                keys_sorted.data(),
                                                order.data(),
                                                order_sorted.data(),
                                                total,
                                                0,
                                                32 + row_bits,
                                                stream.get()));
  rmm::device_uvector<int32_t> cand_before(n_rows + 1, stream, mr);
  CUDF_CUDA_TRY(cub::DeviceScan::ExclusiveSum(
    nullptr, scan_bytes, per_row.data(), cand_before.data(), n_rows + 1, stream.get()));
  rmm::device_buffer temp(std::max(sort_bytes, scan_bytes), stream, mr);
  CUDF_CUDA_TRY(cub::DeviceRadixSort::SortPairs(temp.data(),
                                                sort_bytes,
                                                keys.data(),
                                                keys_sorted.data(),
                                                order.data(),
                                                order_sorted.data(),
                                                total,
                                                0,
                                                32 + row_bits,
                                                stream.get()));
  CUDF_CUDA_TRY(cub::DeviceScan::ExclusiveSum(
    temp.data(), scan_bytes, per_row.data(), cand_before.data(), n_rows + 1, stream.get()));

  rmm::device_uvector<float> old_d(acc_n, stream, mr);
  rmm::device_uvector<int64_t> old_n(acc_n, stream, mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    old_d.data(), acc_distances, acc_n * sizeof(float), cudaMemcpyDeviceToDevice, stream.get()));
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    old_n.data(), acc_neighbors, acc_n * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream.get()));
  merge_take_kernel<<<grid_for(acc_n), 256, 0, stream.get()>>>(order_sorted.data(),
                                                               cand_before.data(),
                                                               n_rows,
                                                               k,
                                                               old_d.data(),
                                                               old_n.data(),
                                                               candidates.distances.data(),
                                                               candidates.ids.data(),
                                                               acc_distances,
                                                               acc_neighbors,
                                                               bound);
  CUDF_CUDA_TRY(cudaGetLastError());
}

std::size_t merge_bound_candidates_scratch(int64_t n_rows, int64_t k, int64_t n_candidates)
{
  if (n_candidates <= 0 || n_rows <= 0) { return 0; }
  if (!full_merge_forced()) {
    auto const piece = std::min(n_candidates, kMergePieceCandidates);
    return static_cast<std::size_t>(piece) * 2 * (sizeof(uint64_t) + sizeof(int32_t)) +
           row_merge_sort_bytes(piece, merge_row_bits(n_rows));
  }
  auto const acc_n = n_rows * k;
  auto const total = acc_n + n_candidates;
  int row_bits     = 1;
  while ((int64_t{1} << row_bits) < n_rows) {
    ++row_bits;
  }
  std::size_t sort_bytes = 0, scan_bytes = 0;
  CUDF_CUDA_TRY(cub::DeviceRadixSort::SortPairs(static_cast<void*>(nullptr),
                                                sort_bytes,
                                                static_cast<uint64_t const*>(nullptr),
                                                static_cast<uint64_t*>(nullptr),
                                                static_cast<int64_t const*>(nullptr),
                                                static_cast<int64_t*>(nullptr),
                                                total,
                                                0,
                                                32 + row_bits));
  CUDF_CUDA_TRY(cub::DeviceScan::ExclusiveSum(static_cast<void*>(nullptr),
                                              scan_bytes,
                                              static_cast<int32_t const*>(nullptr),
                                              static_cast<int32_t*>(nullptr),
                                              n_rows + 1));
  // Keys and order, each sorted out of place; per-row counts and their scan; the accumulator's
  // copy the take reads.
  return static_cast<std::size_t>(total) * 2 * (sizeof(uint64_t) + sizeof(int64_t)) +
         static_cast<std::size_t>(n_rows + 1) * 2 * sizeof(int32_t) +
         std::max(sort_bytes, scan_bytes) +
         static_cast<std::size_t>(acc_n) * (sizeof(float) + sizeof(int64_t));
}

void kth_distance_bound(
  float const* acc_distances, int64_t n_rows, int64_t k, float* bound, ::cuda::stream_ref stream)
{
  if (n_rows == 0) { return; }
  kth_bound_kernel<<<grid_for(n_rows), 256, 0, stream.get()>>>(acc_distances, n_rows, k, bound);
  CUDF_CUDA_TRY(cudaGetLastError());
}

namespace {

__global__ void scale_kernel(float* d, int64_t n, float factor)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    d[i] *= factor;
  }
}

__global__ void normalize_rows_kernel(
  float const* x, int64_t n, int64_t dim, float* out, unsigned long long* zero_rows)
{
  int const lane   = threadIdx.x % 32;
  auto const warps = static_cast<int64_t>(gridDim.x) * (blockDim.x / 32);
  for (int64_t r = (blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x) / 32; r < n;
       r += warps) {
    float s = 0.f, amax = 0.f;
    for (int64_t c = lane; c < dim; c += 32) {
      float const v = x[r * dim + c];
      s             = fmaf(v, v, s);
      amax          = fmaxf(amax, fabsf(v));
    }
#pragma unroll
    for (int o = 16; o > 0; o /= 2) {
      s += __shfl_xor_sync(0xffffffffu, s, o);
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    }
    // A finite nonzero row whose squared norm leaves FP32's normal range (it overflows, or
    // underflows and loses its direction) is normalized scaled by a power of two, which is
    // exact and puts its squared norm in [1, dim]. Other rows take the unscaled path unchanged.
    // The power is applied to each component: below 2^-127, 2^-ilogb(amax) itself overflows.
    int shift = 0;
    if (!(s >= 0x1p-126f && s <= 3.4028235e38f) && amax > 0.f && amax <= 3.4028235e38f) {
      shift = -ilogbf(amax);
      s     = 0.f;
      for (int64_t c = lane; c < dim; c += 32) {
        float const v = ldexpf(x[r * dim + c], shift);
        s             = fmaf(v, v, s);
      }
#pragma unroll
      for (int o = 16; o > 0; o /= 2) {
        s += __shfl_xor_sync(0xffffffffu, s, o);
      }
    }
    if (amax == 0.f && lane == 0 && zero_rows != nullptr) { atomicAdd(zero_rows, 1ull); }
    float const inv = s > 0.f ? rsqrtf(s) : 0.f;
    for (int64_t c = lane; c < dim; c += 32) {
      out[r * dim + c] = ldexpf(x[r * dim + c], shift) * inv;
    }
  }
}

}  // namespace

namespace {

constexpr int kSeedWarps = 8;

// k rounds of a warp argmin over a probe row's sample distances in shared memory; the last one
// taken is the k-th smallest. Consumes @p my.
__device__ float seed_kth(float* my, int cnt, int k, int lane)
{
  float kth = 0.f;
  for (int t = 0; t < k; ++t) {
    float best = __int_as_float(0x7f800000);
    int at     = -1;
    for (int i = lane; i < cnt; i += 32) {
      if (my[i] < best) {
        best = my[i];
        at   = i;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o /= 2) {
      float const ob = __shfl_xor_sync(0xffffffffu, best, o);
      int const oa   = __shfl_xor_sync(0xffffffffu, at, o);
      if (ob < best || (ob == best && oa > at)) {
        best = ob;
        at   = oa;
      }
    }
    kth = best;
    if (lane == 0 && at >= 0) { my[at] = __int_as_float(0x7f800000); }
    __syncwarp();
  }
  return kth;
}

// One warp per probe row, its sample's distances to shared memory, then seed_kth. W lanes share a
// sample row, each reading a contiguous span of it, so a warp's loads coalesce whatever the width.
template <int W>
__global__ void __launch_bounds__(kSeedWarps * 32)
  seed_bound_int8_kernel(int8_t const* __restrict__ x,
                         int32_t const* __restrict__ x_sq,
                         int8_t const* __restrict__ probe,
                         int32_t const* __restrict__ probe_sq,
                         int64_t const* __restrict__ first,
                         int32_t const* __restrict__ count,
                         int64_t const* __restrict__ order,
                         int64_t n,
                         int d,
                         int k,
                         float* __restrict__ bound)
{
  __shared__ float s_d[kSeedWarps][kSeedSample];
  int const warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int const sub = lane / W, sl = lane % W;
  float* my       = s_d[warp];
  int const words = d / 4;
  for (int64_t at = static_cast<int64_t>(blockIdx.x) * kSeedWarps + warp; at < n;
       at += static_cast<int64_t>(gridDim.x) * kSeedWarps) {
    auto const r  = order != nullptr ? order[at] : at;
    int const cnt = count[r];
    if (cnt < k) {
      if (lane == 0) { bound[r] = __int_as_float(0x7f800000); }
      continue;
    }
    auto const* q = reinterpret_cast<int const*>(probe + r * d);
    for (int i0 = 0; i0 < cnt; i0 += 32 / W) {
      int const i    = i0 + sub;
      auto const row = first[r] + (i < cnt ? i : 0);
      auto const* xr = reinterpret_cast<int const*>(x + row * d);
      int dot        = 0;
      for (int w = sl; w < words; w += W) {
        dot = __dp4a(xr[w], q[w], dot);
      }
#pragma unroll
      for (int o = W / 2; o > 0; o /= 2) {
        dot += __shfl_xor_sync(0xffffffffu, dot, o, W);
      }
      if (sl == 0 && i < cnt) { my[i] = __int2float_ru(probe_sq[r] + x_sq[row] - 2 * dot); }
    }
    __syncwarp();
    float const kth = seed_kth(my, cnt, k, lane);
    if (lane == 0) { bound[r] = kth; }
    __syncwarp();
  }
}

// The same over FLOAT16 rows, the dot accumulated in FP32.
template <int W>
__global__ void __launch_bounds__(kSeedWarps * 32)
  seed_bound_f16_kernel(uint16_t const* __restrict__ x,
                        float const* __restrict__ x_sq,
                        uint16_t const* __restrict__ probe,
                        float const* __restrict__ probe_sq,
                        int64_t const* __restrict__ first,
                        int32_t const* __restrict__ count,
                        int64_t const* __restrict__ order,
                        int64_t n,
                        int d,
                        int k,
                        float* __restrict__ bound)
{
  __shared__ float s_d[kSeedWarps][kSeedSample];
  int const warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int const sub = lane / W, sl = lane % W;
  float* my       = s_d[warp];
  int const pairs = d / 2;
  for (int64_t at = static_cast<int64_t>(blockIdx.x) * kSeedWarps + warp; at < n;
       at += static_cast<int64_t>(gridDim.x) * kSeedWarps) {
    auto const r  = order != nullptr ? order[at] : at;
    int const cnt = count[r];
    if (cnt < k) {
      if (lane == 0) { bound[r] = __int_as_float(0x7f800000); }
      continue;
    }
    auto const* q = reinterpret_cast<__half2 const*>(probe + r * d);
    for (int i0 = 0; i0 < cnt; i0 += 32 / W) {
      int const i    = i0 + sub;
      auto const row = first[r] + (i < cnt ? i : 0);
      auto const* xr = reinterpret_cast<__half2 const*>(x + row * d);
      float dot      = 0.f;
      for (int w = sl; w < pairs; w += W) {
        float2 const a = __half22float2(xr[w]);
        float2 const b = __half22float2(q[w]);
        dot            = fmaf(a.x, b.x, fmaf(a.y, b.y, dot));
      }
#pragma unroll
      for (int o = W / 2; o > 0; o /= 2) {
        dot += __shfl_xor_sync(0xffffffffu, dot, o, W);
      }
      if (sl == 0 && i < cnt) { my[i] = probe_sq[r] + x_sq[row] - 2.f * dot; }
    }
    __syncwarp();
    float const kth = seed_kth(my, cnt, k, lane);
    if (lane == 0) { bound[r] = kth; }
    __syncwarp();
  }
}

// A sample larger than the shared-memory buffer: one warp per probe row of a batch (positions b0..
// b0 + nb of @p order) writes its distances to row j of @p out (@p stride floats a row), +inf past
// its count, for a segmented sort to rank. The distances are those of the kernels above.
template <int W, bool F16>
__global__ void __launch_bounds__(kSeedWarps * 32)
  seed_distances_kernel(void const* __restrict__ x_v,
                        void const* __restrict__ x_sq_v,
                        void const* __restrict__ probe_v,
                        void const* __restrict__ probe_sq_v,
                        int64_t const* __restrict__ first,
                        int32_t const* __restrict__ count,
                        int64_t const* __restrict__ order,
                        int64_t b0,
                        int64_t nb,
                        int d,
                        int stride,
                        float* __restrict__ out)
{
  int const warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int const sub = lane / W, sl = lane % W;
  float const inf = __int_as_float(0x7f800000);
  for (int64_t j = static_cast<int64_t>(blockIdx.x) * kSeedWarps + warp; j < nb;
       j += static_cast<int64_t>(gridDim.x) * kSeedWarps) {
    auto const r  = order != nullptr ? order[b0 + j] : b0 + j;
    int const cnt = count[r];
    float* my     = out + j * stride;
    for (int i0 = 0; i0 < stride; i0 += 32 / W) {
      int const i = i0 + sub;
      if (i0 >= cnt) {  // the whole group is past the sample (i0 is the same for every lane)
        if (sl == 0 && i < stride) { my[i] = inf; }
        continue;
      }
      auto const row = first[r] + (i < cnt ? i : 0);
      float dist;
      if constexpr (F16) {
        auto const* q  = static_cast<__half2 const*>(probe_v) + r * (d / 2);
        auto const* xr = static_cast<__half2 const*>(x_v) + row * (d / 2);
        float dot      = 0.f;
        for (int w = sl; w < d / 2; w += W) {
          float2 const a = __half22float2(xr[w]);
          float2 const b = __half22float2(q[w]);
          dot            = fmaf(a.x, b.x, fmaf(a.y, b.y, dot));
        }
#pragma unroll
        for (int o = W / 2; o > 0; o /= 2) {
          dot += __shfl_xor_sync(0xffffffffu, dot, o, W);
        }
        dist = static_cast<float const*>(probe_sq_v)[r] + static_cast<float const*>(x_sq_v)[row] -
               2.f * dot;
      } else {
        auto const* q  = static_cast<int const*>(probe_v) + r * (d / 4);
        auto const* xr = static_cast<int const*>(x_v) + row * (d / 4);
        int dot        = 0;
        for (int w = sl; w < d / 4; w += W) {
          dot = __dp4a(xr[w], q[w], dot);
        }
#pragma unroll
        for (int o = W / 2; o > 0; o /= 2) {
          dot += __shfl_xor_sync(0xffffffffu, dot, o, W);
        }
        dist = __int2float_ru(static_cast<int32_t const*>(probe_sq_v)[r] +
                              static_cast<int32_t const*>(x_sq_v)[row] - 2 * dot);
      }
      if (sl == 0 && i < stride) { my[i] = i < cnt ? dist : inf; }
    }
  }
}

__global__ void segment_offsets_kernel(int* offsets, int64_t nb, int stride)
{
  for (int64_t j = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; j <= nb;
       j += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    offsets[j] = static_cast<int>(j * stride);
  }
}

// bound[r] = the k-th of row j's sorted sample distances (+inf when the sample has fewer than k).
__global__ void seed_kth_from_sorted_kernel(float const* sorted,
                                            int32_t const* count,
                                            int64_t const* order,
                                            int64_t b0,
                                            int64_t nb,
                                            int stride,
                                            int k,
                                            float* bound)
{
  for (int64_t j = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; j < nb;
       j += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    auto const r = order != nullptr ? order[b0 + j] : b0 + j;
    bound[r]     = count[r] < k ? __int_as_float(0x7f800000) : sorted[j * stride + k - 1];
  }
}

// Lanes per sample row: about eight 4-byte words each, between 4 and 32.
int seed_width(int64_t words)
{
  int w = 4;
  while (w < 32 && words >= 16 * w) {
    w *= 2;
  }
  return w;
}

template <typename Launch>
void launch_seed_width(int width, Launch&& launch)
{
  switch (width) {
    case 4: launch(std::integral_constant<int, 4>{}); break;
    case 8: launch(std::integral_constant<int, 8>{}); break;
    case 16: launch(std::integral_constant<int, 16>{}); break;
    default: launch(std::integral_constant<int, 32>{}); break;
  }
}

}  // namespace

namespace {

// The seed of a sample larger than the shared-memory buffer: each batch of probe rows writes its
// sample distances to device memory (at most kSeedBatchFloats of them), a segmented radix sort
// ranks every row's, and the k-th is read off. Linear in the sample, so k in the thousands costs
// about as much a sample row as k = 10 does.
constexpr int64_t kSeedBatchFloats = int64_t{1} << 24;

template <bool F16>
void seed_bound_sorted(void const* x,
                       void const* x_sq,
                       void const* probe,
                       void const* probe_sq,
                       int64_t const* first,
                       int32_t const* count,
                       int64_t const* order,
                       int64_t n,
                       int64_t dim,
                       int k,
                       int64_t max_count,
                       float* bound,
                       rmm::cuda_stream_view stream,
                       rmm::device_async_resource_ref mr)
{
  auto const stride = static_cast<int>(max_count);
  auto const batch  = std::clamp<int64_t>(kSeedBatchFloats / stride, 1, n);
  rmm::device_uvector<float> dist(static_cast<std::size_t>(batch * stride), stream, mr);
  rmm::device_uvector<float> sorted(static_cast<std::size_t>(batch * stride), stream, mr);
  rmm::device_uvector<int> offsets(static_cast<std::size_t>(batch + 1), stream, mr);
  std::size_t temp_bytes = 0;
  cub::DeviceSegmentedRadixSort::SortKeys(nullptr,
                                          temp_bytes,
                                          dist.data(),
                                          sorted.data(),
                                          static_cast<int>(batch * stride),
                                          static_cast<int>(batch),
                                          offsets.data(),
                                          offsets.data() + 1,
                                          0,
                                          sizeof(float) * 8,
                                          stream.get());
  rmm::device_buffer temp(temp_bytes, stream, mr);
  auto const words = F16 ? dim / 2 : dim / 4;
  for (int64_t b0 = 0; b0 < n; b0 += batch) {
    auto const nb = std::min(batch, n - b0);
    auto const grid =
      static_cast<int>(std::clamp<int64_t>((nb + kSeedWarps - 1) / kSeedWarps, 1, 65535));
    launch_seed_width(seed_width(words), [&](auto w) {
      seed_distances_kernel<decltype(w)::value, F16>
        <<<grid, kSeedWarps * 32, 0, stream.get()>>>(x,
                                                     x_sq,
                                                     probe,
                                                     probe_sq,
                                                     first,
                                                     count,
                                                     order,
                                                     b0,
                                                     nb,
                                                     static_cast<int>(dim),
                                                     stride,
                                                     dist.data());
    });
    segment_offsets_kernel<<<grid_for(nb + 1), 256, 0, stream.get()>>>(offsets.data(), nb, stride);
    cub::DeviceSegmentedRadixSort::SortKeys(temp.data(),
                                            temp_bytes,
                                            dist.data(),
                                            sorted.data(),
                                            static_cast<int>(nb * stride),
                                            static_cast<int>(nb),
                                            offsets.data(),
                                            offsets.data() + 1,
                                            0,
                                            sizeof(float) * 8,
                                            stream.get());
    seed_kth_from_sorted_kernel<<<grid_for(nb), 256, 0, stream.get()>>>(
      sorted.data(), count, order, b0, nb, stride, k, bound);
    CUDF_CUDA_TRY(cudaGetLastError());
  }
}

}  // namespace

void seed_bound_int8(int8_t const* x,
                     int32_t const* x_sq,
                     int8_t const* probe,
                     int32_t const* probe_sq,
                     int64_t const* first,
                     int32_t const* count,
                     int64_t const* order,
                     int64_t n,
                     int64_t dim,
                     int k,
                     int64_t max_count,
                     float* bound,
                     ::cuda::stream_ref stream,
                     rmm::device_async_resource_ref mr)
{
  if (n == 0) { return; }
  if (max_count > kSeedSample) {
    seed_bound_sorted<false>(
      x, x_sq, probe, probe_sq, first, count, order, n, dim, k, max_count, bound, stream, mr);
    return;
  }
  auto const grid =
    static_cast<int>(std::clamp<int64_t>((n + kSeedWarps - 1) / kSeedWarps, 1, 65535));
  launch_seed_width(seed_width(dim / 4), [&](auto w) {
    seed_bound_int8_kernel<decltype(w)::value><<<grid, kSeedWarps * 32, 0, stream.get()>>>(
      x, x_sq, probe, probe_sq, first, count, order, n, static_cast<int>(dim), k, bound);
  });
  CUDF_CUDA_TRY(cudaGetLastError());
}

void seed_bound_f16(uint16_t const* x,
                    float const* x_sq,
                    uint16_t const* probe,
                    float const* probe_sq,
                    int64_t const* first,
                    int32_t const* count,
                    int64_t const* order,
                    int64_t n,
                    int64_t dim,
                    int k,
                    int64_t max_count,
                    float* bound,
                    ::cuda::stream_ref stream,
                    rmm::device_async_resource_ref mr)
{
  if (n == 0) { return; }
  if (max_count > kSeedSample) {
    seed_bound_sorted<true>(
      x, x_sq, probe, probe_sq, first, count, order, n, dim, k, max_count, bound, stream, mr);
    return;
  }
  auto const grid =
    static_cast<int>(std::clamp<int64_t>((n + kSeedWarps - 1) / kSeedWarps, 1, 65535));
  launch_seed_width(seed_width(dim / 2), [&](auto w) {
    seed_bound_f16_kernel<decltype(w)::value><<<grid, kSeedWarps * 32, 0, stream.get()>>>(
      x, x_sq, probe, probe_sq, first, count, order, n, static_cast<int>(dim), k, bound);
  });
  CUDF_CUDA_TRY(cudaGetLastError());
}

void scale_in_place(float* d, int64_t n, float factor, ::cuda::stream_ref stream)
{
  if (n == 0) { return; }
  scale_kernel<<<grid_for(n), 256, 0, stream.get()>>>(d, n, factor);
  CUDF_CUDA_TRY(cudaGetLastError());
}

void normalize_rows(float const* x,
                    int64_t n,
                    int64_t dim,
                    float* out,
                    ::cuda::stream_ref stream,
                    bool zero_rows_are_errors)
{
  if (n == 0) { return; }
  auto const grid = static_cast<int>(std::clamp<int64_t>((n + 7) / 8, 1, 65535));
  if (!zero_rows_are_errors) {
    normalize_rows_kernel<<<grid, 256, 0, stream.get()>>>(x, n, dim, out, nullptr);
    CUDF_CUDA_TRY(cudaGetLastError());
    return;
  }
  rmm::device_buffer zero_rows(sizeof(unsigned long long), stream);
  CUDF_CUDA_TRY(cudaMemsetAsync(zero_rows.data(), 0, sizeof(unsigned long long), stream.get()));
  normalize_rows_kernel<<<grid, 256, 0, stream.get()>>>(
    x, n, dim, out, static_cast<unsigned long long*>(zero_rows.data()));
  CUDF_CUDA_TRY(cudaGetLastError());
  unsigned long long zeros = 0;
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    &zeros, zero_rows.data(), sizeof(zeros), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  if (zeros != 0) {
    throw std::invalid_argument("cosine distance is undefined for a zero vector: " +
                                std::to_string(zeros) + " row(s) of the join's input are zero");
  }
}

void sqrt_in_place(float* d, int64_t n, ::cuda::stream_ref stream)
{
  if (n == 0) { return; }
  sqrt_kernel<<<grid_for(n), 256, 0, stream.get()>>>(d, n);
  CUDF_CUDA_TRY(cudaGetLastError());
}

void fill_bound(float* bound, int64_t n, float value, ::cuda::stream_ref stream)
{
  if (n == 0) { return; }
  fill_kernel<<<grid_for(n), 256, 0, stream.get()>>>(bound, n, value);
  CUDF_CUDA_TRY(cudaGetLastError());
}

namespace {

struct has_verdict {
  uint8_t const* verdict;
  int64_t first;
  uint8_t want;
  __device__ bool operator()(int64_t i) const { return verdict[i - first] == want; }
};

template <typename Keep>
radius_pairs take_if(bound_candidates const& candidates,
                     int64_t first,
                     int64_t n_candidates,
                     Keep const& keep,
                     int64_t const* id_map,
                     bool take_sqrt,
                     ::cuda::stream_ref stream,
                     rmm::device_async_resource_ref mr)
{
  radius_pairs out{rmm::device_uvector<int32_t>(0, stream, mr),
                   rmm::device_uvector<int64_t>(0, stream, mr),
                   rmm::device_uvector<float>(0, stream, mr)};
  if (n_candidates == 0) { return out; }
  rmm::device_uvector<int64_t> picked(n_candidates, stream, mr);
  rmm::device_uvector<int64_t> n_picked(1, stream, mr);
  thrust::counting_iterator<int64_t> const all(first);
  std::size_t temp_bytes = 0;
  CUDF_CUDA_TRY(cub::DeviceSelect::If(
    nullptr, temp_bytes, all, picked.data(), n_picked.data(), n_candidates, keep, stream.get()));
  rmm::device_buffer temp(temp_bytes, stream, mr);
  CUDF_CUDA_TRY(cub::DeviceSelect::If(temp.data(),
                                      temp_bytes,
                                      all,
                                      picked.data(),
                                      n_picked.data(),
                                      n_candidates,
                                      keep,
                                      stream.get()));
  int64_t n = 0;
  CUDF_CUDA_TRY(
    cudaMemcpyAsync(&n, n_picked.data(), sizeof(n), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  if (n == 0) { return out; }
  out.rows.resize(n, stream);
  out.ids.resize(n, stream);
  out.distances.resize(n, stream);
  take_kernel<<<grid_for(n), 256, 0, stream.get()>>>(picked.data(),
                                                     n,
                                                     candidates.rows.data(),
                                                     candidates.ids.data(),
                                                     candidates.distances.data(),
                                                     id_map,
                                                     take_sqrt,
                                                     out.rows.data(),
                                                     out.ids.data(),
                                                     out.distances.data());
  CUDF_CUDA_TRY(cudaGetLastError());
  return out;
}

}  // namespace

radius_pairs take_within(bound_candidates const& candidates,
                         int64_t n_candidates,
                         float max_distance,
                         int64_t const* id_map,
                         bool take_sqrt,
                         ::cuda::stream_ref stream,
                         rmm::device_async_resource_ref mr)
{
  return take_if(candidates,
                 0,
                 n_candidates,
                 within_distance{candidates.distances.data(), max_distance},
                 id_map,
                 take_sqrt,
                 stream,
                 mr);
}

radius_pairs take_verdict(bound_candidates const& candidates,
                          int64_t first,
                          int64_t n_candidates,
                          uint8_t const* verdict,
                          uint8_t want,
                          bool take_sqrt,
                          ::cuda::stream_ref stream,
                          rmm::device_async_resource_ref mr)
{
  return take_if(candidates,
                 first,
                 n_candidates,
                 has_verdict{verdict, first, want},
                 nullptr,
                 take_sqrt,
                 stream,
                 mr);
}

namespace {

__device__ __forceinline__ float warp_total(float v)
{
  for (int o = 16; o > 0; o >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, o);
  }
  return v;
}

__global__ void prune_count_kernel(__half const* __restrict__ probe,
                                   int64_t const* __restrict__ rows,
                                   int64_t m,
                                   int dim,
                                   float const* __restrict__ centroid,
                                   float r_max,
                                   float r_p99,
                                   float const* __restrict__ bound,
                                   int64_t bound_stride,
                                   unsigned long long weight,
                                   unsigned long long* counters)
{
  int const lane     = threadIdx.x & 31;
  int64_t const warp = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  int64_t const step = (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 5;
  unsigned long long seen = 0, open = 0, past_max = 0, past_p99 = 0;
  for (int64_t i = warp; i < m; i += step) {
    auto const r   = rows[i];
    auto const* q  = probe + r * dim;
    float acc      = 0.f;
    for (int d = lane; d < dim; d += 32) {
      float const t = __half2float(q[d]) - centroid[d];
      acc           = fmaf(t, t, acc);
    }
    acc = warp_total(acc);
    if (lane == 0) {
      float const b  = bound[r * bound_stride];
      float const dc = sqrtf(acc);
      float const a  = fmaxf(0.f, dc - r_max);
      float const c  = fmaxf(0.f, dc - r_p99);
      ++seen;
      if (!(b < INFINITY)) {
        ++open;
      } else {
        past_max += a * a > b ? 1 : 0;
        past_p99 += c * c > b ? 1 : 0;
      }
    }
  }
  if (lane == 0 && seen > 0) {
    atomicAdd(counters + 0, seen * weight);
    atomicAdd(counters + 1, open * weight);
    atomicAdd(counters + 2, past_max * weight);
    atomicAdd(counters + 3, past_p99 * weight);
    atomicAdd(counters + 4, seen);
  }
}

__global__ void centroid_distance_kernel(
  float const* __restrict__ x, int64_t n, int dim, float const* __restrict__ centroid, float* out)
{
  int const lane     = threadIdx.x & 31;
  int64_t const warp = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  int64_t const step = (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 5;
  for (int64_t i = warp; i < n; i += step) {
    float acc = 0.f;
    for (int d = lane; d < dim; d += 32) {
      float const t = x[i * dim + d] - centroid[d];
      acc           = fmaf(t, t, acc);
    }
    acc = warp_total(acc);
    if (lane == 0) { out[i] = sqrtf(acc); }
  }
}

__global__ void count_within_kernel(int32_t const* __restrict__ rows,
                                    float const* __restrict__ distances,
                                    int64_t n,
                                    float const* __restrict__ bound,
                                    unsigned long long* counter)
{
  unsigned long long kept = 0;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    kept += distances[i] <= bound[rows[i]] ? 1 : 0;
  }
  for (int o = 16; o > 0; o >>= 1) {
    kept += __shfl_xor_sync(0xffffffffu, kept, o);
  }
  if ((threadIdx.x & 31) == 0 && kept > 0) { atomicAdd(counter, kept); }
}

__global__ void clamp_nonnegative_kernel(float* d, int64_t n)
{
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    d[i] = fmaxf(d[i], 0.f);
  }
}

int warp_grid(int64_t rows) { return static_cast<int>(std::clamp<int64_t>((rows + 7) / 8, 1, 4096)); }

}  // namespace

void count_prune_rows(std::uint16_t const* probe,
                      int64_t const* rows,
                      int64_t m,
                      int64_t dim,
                      float const* centroid,
                      float r_max,
                      float r_p99,
                      float const* bound,
                      int64_t bound_stride,
                      int64_t weight,
                      unsigned long long* counters,
                      rmm::cuda_stream_view stream)
{
  if (m <= 0) { return; }
  prune_count_kernel<<<warp_grid(m), 256, 0, stream.get()>>>(
    reinterpret_cast<__half const*>(probe),
    rows,
    m,
    static_cast<int>(dim),
    centroid,
    r_max,
    r_p99,
    bound,
    bound_stride,
    static_cast<unsigned long long>(weight),
    counters);
  CUDF_CUDA_TRY(cudaGetLastError());
}

void centroid_distances(float const* x,
                        int64_t n,
                        int64_t dim,
                        float const* centroid,
                        float* out,
                        rmm::cuda_stream_view stream)
{
  if (n <= 0) { return; }
  centroid_distance_kernel<<<warp_grid(n), 256, 0, stream.get()>>>(
    x, n, static_cast<int>(dim), centroid, out);
  CUDF_CUDA_TRY(cudaGetLastError());
}

void count_within_bound(int32_t const* rows,
                        float const* distances,
                        int64_t n,
                        float const* bound,
                        unsigned long long* counter,
                        rmm::cuda_stream_view stream)
{
  if (n <= 0) { return; }
  count_within_kernel<<<grid_for(n), 256, 0, stream.get()>>>(rows, distances, n, bound, counter);
  CUDF_CUDA_TRY(cudaGetLastError());
}

void clamp_nonnegative(float* d, int64_t n, rmm::cuda_stream_view stream)
{
  if (n <= 0) { return; }
  clamp_nonnegative_kernel<<<grid_for(n), 256, 0, stream.get()>>>(d, n);
  CUDF_CUDA_TRY(cudaGetLastError());
}

}  // namespace sirius::vss
