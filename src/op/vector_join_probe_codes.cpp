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

#include "op/vector_join_probe_codes.hpp"

#include "log/logging.hpp"

#include <cudf/utilities/error.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace sirius::op {

void code_limits(vss::code_bound_terms const& terms,
                 float const* bound,
                 std::int64_t n,
                 float* limit,
                 bool lower,
                 rmm::cuda_stream_view stream)
{
  if (terms.int8) {
    vss::int8_code_limit(
      bound, terms.probe_error, terms.row_error, terms.scale, n, limit, stream, lower);
  } else {
    vss::float16_bound_limit(bound,
                             terms.probe_sq,
                             terms.probe_error,
                             terms.row_error,
                             terms.row_norm,
                             terms.d,
                             n,
                             limit,
                             stream,
                             lower,
                             terms.inner_product);
  }
}

bool rows_hold_bytes(float const* values,
                     std::int64_t n_values,
                     rmm::cuda_stream_view stream,
                     rmm::device_async_resource_ref mr)
{
  rmm::device_uvector<unsigned long long> non_bytes(1, stream, mr);
  CUDF_CUDA_TRY(cudaMemsetAsync(non_bytes.data(), 0, sizeof(unsigned long long), stream.get()));
  vss::count_non_uint8(values, n_values, non_bytes.data(), stream);
  unsigned long long non_bytes_host = 0;
  CUDF_CUDA_TRY(cudaMemcpyAsync(&non_bytes_host,
                                non_bytes.data(),
                                sizeof(non_bytes_host),
                                cudaMemcpyDeviceToHost,
                                stream.get()));
  stream.sync();
  return non_bytes_host == 0;
}

void probe_codes::allocate_int8(std::int64_t n,
                                std::int64_t dim,
                                rmm::cuda_stream_view stream,
                                rmm::device_async_resource_ref mr)
{
  i8.emplace(static_cast<std::size_t>(n * dim), stream, mr);
  sq.emplace(static_cast<std::size_t>(n), stream, mr);
}

void probe_codes::code_int8(float const* rows,
                            std::int64_t n,
                            std::int64_t dim,
                            int8_list_codes const* lists,
                            rmm::cuda_stream_view stream,
                            rmm::device_async_resource_ref mr)
{
  if (lists != nullptr) {
    // The probe gets the lists' codes too, and its own exact coding error per row -- rotated
    // first, like the rows, when the lists were (the FP32 re-score keeps the unrotated probe).
    code_error.emplace(static_cast<std::size_t>(n), stream, mr);
    if (lists->rotation.data != nullptr) {
      rotated.emplace(static_cast<std::size_t>(n * dim), stream, mr);
      vss::apply_code_rotation(lists->rotation, rows, n, dim, rotated->data(), stream);
    }
    {
      rmm::device_uvector<unsigned long long> tiny(1, stream, mr);
      CUDF_CUDA_TRY(cudaMemsetAsync(tiny.data(), 0, sizeof(unsigned long long), stream.get()));
      vss::count_tiny_nonzero(rotated ? rotated->data() : rows, n * dim, tiny.data(), stream);
      unsigned long long n_tiny = 0;
      CUDF_CUDA_TRY(cudaMemcpyAsync(
        &n_tiny, tiny.data(), sizeof(n_tiny), cudaMemcpyDeviceToHost, stream.get()));
      stream.synchronize();
      if (n_tiny != 0) {
        throw std::invalid_argument(
          "INT8 lists: " + std::to_string(n_tiny) +
          " nonzero probe component(s) are below 2^-63 in magnitude, outside the codes' error "
          "bound; use lists stored as 'float32' or 'float16'");
      }
    }
    vss::quantize_rows_int8(rotated ? rotated->data() : rows,
                            n,
                            dim,
                            lists->offset,
                            lists->scale,
                            i8->data(),
                            code_error->data(),
                            nullptr,
                            stream,
                            vss::code_rotation_slack(lists->rotation, dim));
  } else {
    vss::narrow_to_shifted_int8(rows, n * dim, i8->data(), stream);
  }
  vss::int8_row_sq_norms(i8->data(), n, dim, sq->data(), stream);
}

bool probe_codes::code_f16(probe_rows const& rows,
                           rmm::cuda_stream_view stream,
                           rmm::device_async_resource_ref mr)
{
  auto const n   = rows.n;
  auto const dim = rows.dim;
  f16.emplace(static_cast<std::size_t>(n * dim), stream, mr);
  sqf.emplace(static_cast<std::size_t>(n), stream, mr);
  half_error.emplace(static_cast<std::size_t>(n), stream, mr);
  rmm::device_uvector<unsigned int> max_sq_bits(1, stream, mr);
  CUDF_CUDA_TRY(cudaMemsetAsync(max_sq_bits.data(), 0, sizeof(unsigned int), stream.get()));
  rmm::device_uvector<unsigned long long> probe_tiny(1, stream, mr);
  CUDF_CUDA_TRY(cudaMemsetAsync(probe_tiny.data(), 0, sizeof(unsigned long long), stream.get()));
  rmm::device_uvector<unsigned int> max_error_bits(1, stream, mr);
  CUDF_CUDA_TRY(cudaMemsetAsync(max_error_bits.data(), 0, sizeof(unsigned int), stream.get()));
  rows.for_each([&](float const* piece, std::int64_t at, std::int64_t piece_n) {
    vss::count_tiny_nonzero(piece, piece_n * dim, probe_tiny.data(), stream);
    vss::narrow_to_float16(piece, piece_n * dim, f16->data() + at * dim, stream);
    vss::half_rows_norms(piece,
                         f16->data() + at * dim,
                         piece_n,
                         dim,
                         sqf->data() + at,
                         half_error->data() + at,
                         max_error_bits.data(),
                         max_sq_bits.data(),
                         stream);
  });
  unsigned int bits       = 0;
  unsigned int error_bits = 0;
  unsigned long long tiny = 0;
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    &error_bits, max_error_bits.data(), sizeof(error_bits), cudaMemcpyDeviceToHost, stream.get()));
  CUDF_CUDA_TRY(
    cudaMemcpyAsync(&bits, max_sq_bits.data(), sizeof(bits), cudaMemcpyDeviceToHost, stream.get()));
  CUDF_CUDA_TRY(
    cudaMemcpyAsync(&tiny, probe_tiny.data(), sizeof(tiny), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  float max_sq = 0;
  std::memcpy(&max_sq, &bits, sizeof(max_sq));
  float const probe_norm_max = std::sqrt(max_sq);
  std::memcpy(&half_error_max, &error_bits, sizeof(float));
  norm_max = probe_norm_max;
  // A block with a nonzero component below 2^-63 is searched in FP32 as well.
  bool const in_range = probe_norm_max < 65504.f && tiny == 0;
  // The largest rounding error's bits: zero only when every row's error is exactly zero.
  exact_in_half = in_range && error_bits == 0;
  if (!in_range) {
    SIRIUS_LOG_INFO(
      "[sirius_physical_vector_join_stream] a probe row norm of {} is outside float16's "
      "range; searching this batch of {} rows in FP32",
      probe_norm_max,
      n);
    f16.reset();
    sqf.reset();
    half_error.reset();
  }
  return in_range;
}

void probe_codes::use_recorded_errors(std::vector<std::int64_t> const& corpus_rows,
                                      std::vector<float> const& row_error,
                                      rmm::cuda_stream_view stream)
{
  std::vector<float> error(corpus_rows.size());
  float largest = 0.f;
  for (std::size_t r = 0; r < corpus_rows.size(); ++r) {
    error[r] = row_error[static_cast<std::size_t>(corpus_rows[r])];
    largest  = std::max(largest, error[r]);
  }
  // From a pageable vector, so the copy has completed when the call returns.
  CUDF_CUDA_TRY(cudaMemcpyAsync(half_error->data(),
                                error.data(),
                                error.size() * sizeof(float),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  half_error_max = largest;
  exact_in_half  = exact_in_half && largest == 0.f;
}

vss::code_bound_terms probe_codes::terms(row_codes const& rows) const
{
  vss::code_bound_terms t{};
  if (rows.int8) {
    t.int8        = true;
    t.probe_error = code_error->data();
    t.row_error   = rows.error;
    t.scale       = rows.scale;
  } else {
    t.probe_error   = half_error->data();
    t.row_error     = rows.error;
    t.probe_sq      = sqf->data();
    t.row_norm      = rows.norm;
    t.d             = rows.d;
    t.inner_product = rows.inner_product;
  }
  return t;
}

void probe_codes::prefix_limits(
  float const* bound, float row_error, float row_norm, std::int64_t n, rmm::cuda_stream_view stream)
{
  if (!prefix_filter || prefix_filter->corpus_prefix_rows() == nullptr) { return; }
  vss::float16_bound_limit(bound,
                           prefix_sq->data(),
                           prefix_error->data(),
                           row_error,
                           row_norm,
                           prefix_filter->width(),
                           n,
                           prefix_limit->data(),
                           stream);
}

void probe_codes::start_prefix_filter(vss::pca_rotation const* rotation,
                                      probe_rows const& rows,
                                      raft::resources const& res,
                                      double& seconds,
                                      rmm::cuda_stream_view stream,
                                      rmm::device_async_resource_ref mr)
{
  auto const n   = rows.n;
  auto const dim = rows.dim;
  if (rotation == nullptr || rotation->prefix() >= dim) { return; }
  if (!rotation->fitted()) {
    SIRIUS_LOG_INFO(
      "[sirius_physical_vector_join_stream] no prefix basis was fitted for this corpus; "
      "filtering in one stage");
    return;
  }
  auto const t0 = std::chrono::steady_clock::now();
  auto const w_ = rotation->prefix();
  prefix_basis.emplace(rotation->to_device(stream, mr));
  prefix.emplace(static_cast<std::size_t>(n * w_), stream, mr);
  prefix_sq.emplace(static_cast<std::size_t>(n), stream, mr);
  prefix_error.emplace(static_cast<std::size_t>(n), stream, mr);
  prefix_limit.emplace(static_cast<std::size_t>(n), stream, mr);
  rmm::device_uvector<unsigned int> maxima(2, stream, mr);
  CUDF_CUDA_TRY(cudaMemsetAsync(maxima.data(), 0, 2 * sizeof(unsigned int), stream.get()));
  vss::prefix_rows_out out;
  out.max_error_bits = maxima.data();
  out.max_sq_bits    = maxima.data() + 1;
  rows.for_each([&](float const* piece_rows, std::int64_t at, std::int64_t piece_n) {
    auto piece  = out;
    piece.error = prefix_error->data() + at;
    piece.sq    = prefix_sq->data() + at;
    vss::rotate_prefix_rows(*prefix_basis,
                            piece_rows,
                            piece_n,
                            nullptr,
                            prefix->data() + at * w_,
                            piece,
                            res,
                            stream,
                            mr);
  });
  unsigned int bits[2] = {0, 0};
  CUDF_CUDA_TRY(
    cudaMemcpyAsync(bits, maxima.data(), sizeof(bits), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  float max_error = 0, max_sq = 0;
  std::memcpy(&max_error, &bits[0], sizeof(float));
  std::memcpy(&max_sq, &bits[1], sizeof(float));
  seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (!(max_error < std::numeric_limits<float>::infinity()) || !(std::sqrt(max_sq) < 65504.f)) {
    SIRIUS_LOG_INFO(
      "[sirius_physical_vector_join_stream] a probe row's prefix projection (norm {}, error {}) "
      "is outside float16's range; filtering this block of {} rows in one stage",
      std::sqrt(max_sq),
      max_error,
      n);
    prefix.reset();
    prefix_sq.reset();
    prefix_error.reset();
    prefix_limit.reset();
    prefix_basis.reset();
    return;
  }
  auto const min_pairs = [] {
    auto const* v = std::getenv("SIRIUS_VSS_HALF_PREFIX_MIN_PAIRS");
    return v != nullptr ? std::strtoll(v, nullptr, 10) : vss::f16_prefix_filter::kMinPairs;
  }();
  auto const scratch_pairs = [] {
    auto const* v = std::getenv("SIRIUS_VSS_HALF_PREFIX_SCRATCH");
    return v != nullptr ? std::max<std::int64_t>(1, std::strtoll(v, nullptr, 10))
                        : vss::f16_prefix_filter::kScratch;
  }();
  prefix_filter =
    std::make_unique<vss::f16_prefix_filter>(w_, stream, mr, min_pairs, scratch_pairs);
  prefix_filter->set_probe(prefix->data(), prefix_sq->data(), prefix_limit->data());
}

}  // namespace sirius::op
