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

#include <raft/core/resources.hpp>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <vector>

// The bounded FP16 filter over a half-precision corpus (SIRIUS_VSS_TIER_HALF=2) can screen each
// pair first on a few components that carry most of the rows' spread: their projections onto the
// corpus's principal directions (f16_prefix_filter). The rows, their half copies and everything
// the join decides from them stay as they are; the projections are made on the device, for the
// probe rows of a block and for each staged corpus chunk, and only the first stage reads them.
namespace sirius::vss {

/**
 * @brief A basis for one join, fitted once from the first rows offered and then fixed: mu the mean
 * of those rows, R's rows the eigenvectors of their FP64 covariance by decreasing eigenvalue. The
 * filter reads the projection P (x - mu) onto R's first prefix() rows. Nothing depends on R fitting
 * the data well: any R within its measured orthogonality defect gives correct errors, and only how
 * much the first components prune depends on the fit.
 *
 * The error of a projected row. For a row a with exact value x_a, let c = x_a - mu, p = P c
 * exactly, p^ the computed p and h the half copy of p^. With D >= ||R R^T - I||_2, |P w| <=
 * sqrt(1 + D) |w| <= |w| + (D / 2) |w| for every w, so for rows a, b
 *   |h_a - h_b| <= |P (x_a - x_b)| + e_a + e_b <= |x_a - x_b| + e'_a + e'_b,
 *   e' = |h - p^| + |p^ - p| + D |c|:
 * a pair within distance r of each other has projections within r + e'_a + e'_b. The rotation is
 * computed from an input row z that may itself be within e_in of x (a corpus row's half copy, e_in
 * its rounding error; 0 for an FP32 probe row): with c~ = z - mu, |p - P c~| <= sqrt(1 + D) e_in
 * and |c| <= |c~| + e_in. p^ is c~ rounded to FP64 (u |c~|, u = 2^-53) times P by DGEMM (each
 * component a d-term dot, allowed 2 gamma_d |P_i| |c~^|, gamma_d = d u / (1 - d u), for an
 * unspecified order, |P_i| <= sqrt(1 + D)), so over the prefix's components
 * |p^ - P c~| <= sqrt(1 + D) (2 sqrt(d) gamma_d + 2 u) |c~|. D is the measured ||R R^T - I||_F
 * (rotation_defect, which bounds the spectral norm) plus 2 d gamma_d for computing R R^T in FP64.
 * A row's error is stored as
 *   ru32((|h - p^| + allowance() |c~^| + (sqrt(1 + D) + D) e_in) (1 + 2^-30)),
 *   allowance() = (D + sqrt(1 + D) (2 sqrt(d) gamma_d + 2 u)) (1 + 1e-6),
 * its norms computed in FP64 from p^, h and c~^, within (d + 4) u of themselves, which 2^-30
 * covers for d <= 2^20. The GEMM runs with cuBLAS's pedantic math mode, so no emulated or
 * reduced-precision FP64 path computes it.
 */
class pca_rotation {
 public:
  /// The rows a fit reads at most.
  static constexpr std::int64_t kFitRows = 200'000;

  /// For rows @p dim wide; the filter screens the first @p prefix components.
  pca_rotation(std::int64_t dim, std::int64_t prefix) : _dim(dim), _prefix(prefix) {}

  [[nodiscard]] std::int64_t dim() const { return _dim; }
  [[nodiscard]] std::int64_t prefix() const { return _prefix; }
  [[nodiscard]] bool fitted() const { return _fitted.load(std::memory_order_acquire); }
  /// False when the eigensolver failed and the basis is a random rotation (correct, prunes
  /// nothing).
  [[nodiscard]] bool principal() const { return _principal; }
  /// The fraction of the fit rows' variance in the first prefix() components.
  [[nodiscard]] double prefix_variance() const { return _prefix_variance; }
  /// See the class comment.
  [[nodiscard]] double allowance() const { return _allowance; }
  /// The measured ||R R^T - I||_F and the rows the fit read.
  [[nodiscard]] double defect() const { return _defect; }
  [[nodiscard]] std::int64_t fit_rows() const { return _fit_rows; }
  /// The fit's time on the host clock, synchronized.
  [[nodiscard]] double fit_seconds() const { return _fit_seconds; }
  /// D of the class comment: the measured defect widened for its own FP64 computation.
  [[nodiscard]] double defect_bound() const { return _defect_bound; }

  /// Fits from the first min(@p n, kFitRows) of @p rows (FP32, device, row-major) the first time
  /// it is called; a call from another thread while that runs waits for it, and any later call
  /// returns at once. On @p stream, which it synchronizes. True for the call that fitted. A fit
  /// that throws leaves the basis unfitted for good, and later calls return at once.
  bool fit_once(float const* rows,
                std::int64_t n,
                raft::resources const& res,
                rmm::cuda_stream_view stream,
                rmm::device_async_resource_ref mr);

  /// mu and P (R's first prefix() rows, row-major) on the device, for one user's stream.
  struct device_basis {
    rmm::device_uvector<double> p;
    rmm::device_uvector<double> mu;
    double allowance;
    double defect_bound;
    std::int64_t dim;
    std::int64_t prefix;
  };
  [[nodiscard]] device_basis to_device(rmm::cuda_stream_view stream,
                                       rmm::device_async_resource_ref mr) const;

 private:
  bool fit(float const* rows,
           std::int64_t n,
           raft::resources const& res,
           rmm::cuda_stream_view stream,
           rmm::device_async_resource_ref mr);

  std::int64_t _dim;
  std::int64_t _prefix;
  std::mutex _mutex;
  std::atomic<bool> _fitted{false};
  std::atomic<bool> _failed{false};
  bool _principal{false};
  double _prefix_variance{0};
  double _allowance{0};
  double _defect{0};
  double _defect_bound{0};
  double _fit_seconds{0};
  std::int64_t _fit_rows{0};
  std::vector<double> _r, _mu;
};

/// What rotate_prefix_rows writes besides the projections' half copies; every pointer may be null.
struct prefix_rows_out {
  /// Per row e' of pca_rotation's class comment, rounded up.
  float* error{nullptr};
  /// Per row |h|^2 in FP32 (lane-strided FMA and a butterfly, as half_rows_norms computes it).
  float* sq{nullptr};
  /// Largest error and largest |h|^2, as non-negative floats' bits (atomicMax).
  unsigned int* max_error_bits{nullptr};
  unsigned int* max_sq_bits{nullptr};
};

/// The projections' half copies of @p rows rows @p x (FP32, device, row-major, basis.dim wide),
/// basis.prefix wide, to @p half, with what @p out asks for. @p in_error, when given, is each input
/// row's distance from the row it stands for (e_in). A piece of rows at a time; on @p stream.
void rotate_prefix_rows(pca_rotation::device_basis const& basis,
                        float const* x,
                        std::int64_t rows,
                        float const* in_error,
                        std::uint16_t* half,
                        prefix_rows_out const& out,
                        raft::resources const& res,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr);

}  // namespace sirius::vss
