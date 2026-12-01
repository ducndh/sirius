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

#include "vss/cluster_lists.hpp"
#include "vss/pca_rotation.hpp"

#include <cudf/utilities/error.hpp>

#include <raft/core/resource/cublas_handle.hpp>
#include <raft/core/resource/cusolver_dn_handle.hpp>

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cusolverDn.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace sirius::vss {

namespace {

/// Rows rotated per GEMM: two FP64 copies of this many rows are live at a time.
constexpr std::int64_t kPieceRows = 8192;

__global__ void column_sums_kernel(float const* x, std::int64_t rows, std::int64_t d, double* sums)
{
  for (std::int64_t j = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; j < d;
       j += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    double s = 0;
    for (std::int64_t r = 0; r < rows; ++r) {
      s += static_cast<double>(x[r * d + j]);
    }
    sums[j] = s;
  }
}

__global__ void center_kernel(
  float const* x, std::int64_t n, std::int64_t d, double const* mu, double* out)
{
  for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    out[i] = static_cast<double>(x[i]) - mu[i % d];
  }
}

// One warp a row: the half copy of the projection p^ (w wide), |h - p^| and |c~^| (d wide) in
// FP64, |h|^2 in FP32 (lane-strided FMA and a butterfly, as half_rows_norms), and the row's error.
__global__ void prefix_epilogue_kernel(double const* y,
                                       double const* c,
                                       std::int64_t rows,
                                       std::int64_t d,
                                       std::int64_t w,
                                       double allowance,
                                       double input_factor,
                                       float const* in_error,
                                       std::uint16_t* half,
                                       prefix_rows_out out)
{
  auto const warps = static_cast<std::int64_t>(gridDim.x) * (blockDim.x / 32);
  auto const lane  = static_cast<std::int64_t>(threadIdx.x % 32);
  for (std::int64_t r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; r < rows; r += warps) {
    double eh = 0, cn = 0;
    float sq  = 0.f;
    for (std::int64_t j = lane; j < w; j += 32) {
      double const v  = y[r * w + j];
      __half const h  = __float2half_rn(static_cast<float>(v));
      float const hf  = __half2float(h);
      half[r * w + j] = __half_as_ushort(h);
      eh += (v - static_cast<double>(hf)) * (v - static_cast<double>(hf));
      sq = fmaf(hf, hf, sq);
    }
    for (std::int64_t j = lane; j < d; j += 32) {
      double const v = c[r * d + j];
      cn += v * v;
    }
    for (int o = 16; o > 0; o /= 2) {
      eh += __shfl_xor_sync(0xffffffffu, eh, o);
      cn += __shfl_xor_sync(0xffffffffu, cn, o);
      sq += __shfl_xor_sync(0xffffffffu, sq, o);
    }
    if (lane != 0) { continue; }
    double const e_in = in_error != nullptr ? static_cast<double>(in_error[r]) : 0.0;
    // A component past half's range, or an input error that is no number, leaves an error that
    // bounds nothing; the caller then does not screen on the prefix.
    float const e = __double2float_ru((sqrt(eh) + allowance * sqrt(cn) + input_factor * e_in) *
                                      (1.0 + 0x1p-30));
    if (out.error != nullptr) { out.error[r] = e; }
    if (out.sq != nullptr) { out.sq[r] = sq; }
    if (out.max_error_bits != nullptr) {
      atomicMax(out.max_error_bits, e == e ? __float_as_uint(e) : 0x7f800000u);
    }
    if (out.max_sq_bits != nullptr) {
      atomicMax(out.max_sq_bits, sq == sq ? __float_as_uint(sq) : 0x7f800000u);
    }
  }
}

int grid_of(std::int64_t n, int threads)
{ return static_cast<int>(std::clamp<std::int64_t>((n + threads - 1) / threads, 1, 65535)); }

void check_cublas(cublasStatus_t status, char const* what)
{
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string("[pca_rotation] ") + what + " failed: cuBLAS status " +
                             std::to_string(static_cast<int>(status)));
  }
}

/// out (rows x w, row-major) = c (rows x d, row-major) P^T, P row-major w x d, in cuBLAS's
/// pedantic math mode (no emulated or reduced-precision FP64), the handle's mode restored after.
void project_piece(cublasHandle_t handle,
                   double const* p,
                   double const* c,
                   std::int64_t rows,
                   std::int64_t d,
                   std::int64_t w,
                   double* out)
{
  double const one = 1.0, zero = 0.0;
  cublasMath_t mode{};
  check_cublas(cublasGetMathMode(handle, &mode), "cublasGetMathMode");
  check_cublas(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH), "cublasSetMathMode");
  // Column-major: out^T (w x rows) = P c^T, with P read as the transpose of its row-major bytes.
  auto const status = cublasDgemm(handle,
                                  CUBLAS_OP_T,
                                  CUBLAS_OP_N,
                                  static_cast<int>(w),
                                  static_cast<int>(rows),
                                  static_cast<int>(d),
                                  &one,
                                  p,
                                  static_cast<int>(d),
                                  c,
                                  static_cast<int>(d),
                                  &zero,
                                  out,
                                  static_cast<int>(w));
  check_cublas(cublasSetMathMode(handle, mode), "cublasSetMathMode");
  check_cublas(status, "projection GEMM");
}

}  // namespace

bool pca_rotation::fit_once(float const* rows,
                            std::int64_t n,
                            raft::resources const& res,
                            rmm::cuda_stream_view stream,
                            rmm::device_async_resource_ref mr)
{
  if (fitted() || _failed.load(std::memory_order_acquire)) { return false; }
  std::lock_guard<std::mutex> const lock(_mutex);
  if (fitted() || _failed.load(std::memory_order_acquire)) { return false; }
  try {
    return fit(rows, n, res, stream, mr);
  } catch (...) {
    _failed.store(true, std::memory_order_release);
    throw;
  }
}

bool pca_rotation::fit(float const* rows,
                       std::int64_t n,
                       raft::resources const& res,
                       rmm::cuda_stream_view stream,
                       rmm::device_async_resource_ref mr)
{
  auto const started = std::chrono::steady_clock::now();
  auto const d = _dim;
  CUDF_EXPECTS(d > 0 && d <= (std::int64_t{1} << 20), "pca_rotation: unsupported width");
  auto const m = std::min(n, kFitRows);
  CUDF_EXPECTS(m > 0, "pca_rotation: a fit needs rows");
  auto handle = raft::resource::get_cublas_handle(res);
  check_cublas(cublasSetStream(handle, stream.get()), "cublasSetStream");

  rmm::device_uvector<double> mu(static_cast<std::size_t>(d), stream, mr);
  column_sums_kernel<<<grid_of(d, 256), 256, 0, stream.get()>>>(rows, m, d, mu.data());
  CUDF_CUDA_TRY(cudaGetLastError());
  std::vector<double> host_mu(static_cast<std::size_t>(d));
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    host_mu.data(), mu.data(), d * sizeof(double), cudaMemcpyDeviceToHost, stream.get()));
  stream.synchronize();
  for (auto& v : host_mu) {
    v /= static_cast<double>(m);
  }
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    mu.data(), host_mu.data(), d * sizeof(double), cudaMemcpyHostToDevice, stream.get()));

  // The covariance, a piece of centred rows at a time: C += c^T c (column-major C = c^T c from
  // row-major c, which is c^T column-major).
  rmm::device_uvector<double> cov(static_cast<std::size_t>(d * d), stream, mr);
  rmm::device_uvector<double> piece(static_cast<std::size_t>(std::min(m, kPieceRows) * d), stream, mr);
  for (std::int64_t at = 0; at < m; at += kPieceRows) {
    auto const k = std::min(kPieceRows, m - at);
    center_kernel<<<grid_of(k * d, 256), 256, 0, stream.get()>>>(
      rows + at * d, k * d, d, mu.data(), piece.data());
    CUDF_CUDA_TRY(cudaGetLastError());
    double const scale = 1.0 / static_cast<double>(m);
    double const beta  = at == 0 ? 0.0 : 1.0;
    check_cublas(cublasDgemm(handle,
                             CUBLAS_OP_N,
                             CUBLAS_OP_T,
                             static_cast<int>(d),
                             static_cast<int>(d),
                             static_cast<int>(k),
                             &scale,
                             piece.data(),
                             static_cast<int>(d),
                             piece.data(),
                             static_cast<int>(d),
                             &beta,
                             cov.data(),
                             static_cast<int>(d)),
                 "covariance GEMM");
  }

  std::vector<double> host_r(static_cast<std::size_t>(d * d));
  bool principal = false;
  double prefix_variance = 0;
  {
    auto solver = raft::resource::get_cusolver_dn_handle(res);
    auto const solver_set = cusolverDnSetStream(solver, stream.get());
    rmm::device_uvector<double> w(static_cast<std::size_t>(d), stream, mr);
    rmm::device_uvector<int> info(1, stream, mr);
    int lwork = 0;
    auto status = solver_set == CUSOLVER_STATUS_SUCCESS
                    ? cusolverDnDsyevd_bufferSize(solver,
                                                  CUSOLVER_EIG_MODE_VECTOR,
                                                  CUBLAS_FILL_MODE_LOWER,
                                                  static_cast<int>(d),
                                                  cov.data(),
                                                  static_cast<int>(d),
                                                  w.data(),
                                                  &lwork)
                    : solver_set;
    if (status == CUSOLVER_STATUS_SUCCESS) {
      rmm::device_uvector<double> work(static_cast<std::size_t>(std::max(lwork, 1)), stream, mr);
      status = cusolverDnDsyevd(solver,
                                CUSOLVER_EIG_MODE_VECTOR,
                                CUBLAS_FILL_MODE_LOWER,
                                static_cast<int>(d),
                                cov.data(),
                                static_cast<int>(d),
                                w.data(),
                                work.data(),
                                lwork,
                                info.data());
      int host_info = -1;
      std::vector<double> host_w(static_cast<std::size_t>(d));
      if (status == CUSOLVER_STATUS_SUCCESS) {
        CUDF_CUDA_TRY(cudaMemcpyAsync(
          &host_info, info.data(), sizeof(int), cudaMemcpyDeviceToHost, stream.get()));
        CUDF_CUDA_TRY(cudaMemcpyAsync(
          host_w.data(), w.data(), d * sizeof(double), cudaMemcpyDeviceToHost, stream.get()));
        // Column k of the column-major result is the eigenvector of the k-th smallest eigenvalue;
        // R's row i is the one of the i-th largest.
        std::vector<double> vectors(static_cast<std::size_t>(d * d));
        CUDF_CUDA_TRY(cudaMemcpyAsync(vectors.data(),
                                      cov.data(),
                                      d * d * sizeof(double),
                                      cudaMemcpyDeviceToHost,
                                      stream.get()));
        stream.synchronize();
        if (host_info == 0) {
          for (std::int64_t i = 0; i < d; ++i) {
            std::copy_n(vectors.data() + (d - 1 - i) * d, d, host_r.data() + i * d);
          }
          double total = 0, lead = 0;
          for (std::int64_t i = 0; i < d; ++i) {
            auto const v = std::max(host_w[static_cast<std::size_t>(d - 1 - i)], 0.0);
            total += v;
            if (i < _prefix) { lead += v; }
          }
          prefix_variance = total > 0 ? lead / total : 0;
          principal       = true;
        }
      }
    }
    if (!principal) {
      auto q = random_rotation_f64_device(d, 0x9e3779b97f4a7c15ull, stream, mr);
      CUDF_CUDA_TRY(cudaMemcpyAsync(
        host_r.data(), q.data(), d * d * sizeof(double), cudaMemcpyDeviceToHost, stream.get()));
      stream.synchronize();
    }
  }

  rmm::device_uvector<double> r(static_cast<std::size_t>(d * d), stream, mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    r.data(), host_r.data(), d * d * sizeof(double), cudaMemcpyHostToDevice, stream.get()));
  auto const defect = rotation_defect(r.data(), d, stream, mr);
  stream.synchronize();
  auto const u       = std::ldexp(1.0, -53);
  auto const dd      = static_cast<double>(d);
  auto const gamma_d = dd * u / (1 - dd * u);
  auto const big_d   = defect.frobenius + 2 * dd * gamma_d;
  _allowance = (big_d + std::sqrt(1 + big_d) * (2 * std::sqrt(dd) * gamma_d + 2 * u)) * (1 + 1e-6);
  CUDF_EXPECTS(big_d < 0.5, "pca_rotation: the fitted basis is not orthogonal");
  _r               = std::move(host_r);
  _mu              = std::move(host_mu);
  _principal       = principal;
  _prefix_variance = prefix_variance;
  _defect          = defect.frobenius;
  _defect_bound    = big_d;
  _fit_rows        = m;
  _fit_seconds =
    std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  _fitted.store(true, std::memory_order_release);
  return true;
}

pca_rotation::device_basis pca_rotation::to_device(rmm::cuda_stream_view stream,
                                                   rmm::device_async_resource_ref mr) const
{
  CUDF_EXPECTS(fitted(), "pca_rotation: used before it was fitted");
  auto const p_size = static_cast<std::size_t>(_prefix * _dim);
  device_basis b{rmm::device_uvector<double>(p_size, stream, mr),
                 rmm::device_uvector<double>(_mu.size(), stream, mr),
                 _allowance,
                 _defect_bound,
                 _dim,
                 _prefix};
  // From pageable vectors, so the copies have completed when the calls return.
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    b.p.data(), _r.data(), p_size * sizeof(double), cudaMemcpyHostToDevice, stream.get()));
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    b.mu.data(), _mu.data(), _mu.size() * sizeof(double), cudaMemcpyHostToDevice, stream.get()));
  return b;
}

void rotate_prefix_rows(pca_rotation::device_basis const& basis,
                        float const* x,
                        std::int64_t rows,
                        float const* in_error,
                        std::uint16_t* half,
                        prefix_rows_out const& out,
                        raft::resources const& res,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr)
{
  if (rows == 0) { return; }
  auto const d = basis.dim, w = basis.prefix;
  auto handle  = raft::resource::get_cublas_handle(res);
  check_cublas(cublasSetStream(handle, stream.get()), "cublasSetStream");
  auto const piece_rows = std::min(rows, kPieceRows);
  rmm::device_uvector<double> c(static_cast<std::size_t>(piece_rows * d), stream, mr);
  rmm::device_uvector<double> y(static_cast<std::size_t>(piece_rows * w), stream, mr);
  auto const input_factor = std::sqrt(1 + basis.defect_bound) + basis.defect_bound;
  for (std::int64_t at = 0; at < rows; at += kPieceRows) {
    auto const k = std::min(kPieceRows, rows - at);
    center_kernel<<<grid_of(k * d, 256), 256, 0, stream.get()>>>(
      x + at * d, k * d, d, basis.mu.data(), c.data());
    CUDF_CUDA_TRY(cudaGetLastError());
    project_piece(handle, basis.p.data(), c.data(), k, d, w, y.data());
    auto piece = out;
    if (piece.error != nullptr) { piece.error += at; }
    if (piece.sq != nullptr) { piece.sq += at; }
    prefix_epilogue_kernel<<<grid_of(k, 8), 256, 0, stream.get()>>>(
      y.data(),
      c.data(),
      k,
      d,
      w,
      basis.allowance,
      input_factor,
      in_error != nullptr ? in_error + at : nullptr,
      half + at * w,
      piece);
    CUDF_CUDA_TRY(cudaGetLastError());
  }
}

}  // namespace sirius::vss
