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

#include "op/vector_join_candidate_buffer.hpp"

#include <cudf/utilities/error.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>

namespace sirius::op {

void candidate_buffer::remake(std::int64_t capacity,
                              rmm::cuda_stream_view stream,
                              rmm::device_async_resource_ref mr)
{
  candidates.reset();
  candidates.emplace(capacity, stream, mr);
}

std::int64_t candidate_buffer::read_count(rmm::cuda_stream_view stream) const
{
  unsigned long long total = 0;
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    &total, candidates->count.data(), sizeof(total), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  return static_cast<std::int64_t>(total);
}

void candidate_buffer::rollback(rmm::cuda_stream_view stream)
{
  auto const keep = static_cast<unsigned long long>(pending);
  CUDF_CUDA_TRY(cudaMemcpyAsync(
    candidates->count.data(), &keep, sizeof(keep), cudaMemcpyHostToDevice, stream.get()));
}

void candidate_buffer::clear(rmm::cuda_stream_view stream)
{
  CUDF_CUDA_TRY(
    cudaMemsetAsync(candidates->count.data(), 0, sizeof(unsigned long long), stream.get()));
  pending = 0;
}

std::int64_t candidate_buffer::move_pending_to_host(rmm::cuda_stream_view stream)
{
  for (std::int64_t at = 0; at < pending;) {
    auto& block      = host_pairs.tail();
    auto const take  = std::min(pending - at, kHostBlockPairs - block.n);
    auto const count = static_cast<std::size_t>(take);
    CUDF_CUDA_TRY(cudaMemcpyAsync(block.rows() + block.n,
                                  candidates->rows.data() + at,
                                  count * sizeof(std::int32_t),
                                  cudaMemcpyDeviceToHost,
                                  stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(block.ids() + block.n,
                                  candidates->ids.data() + at,
                                  count * sizeof(std::int64_t),
                                  cudaMemcpyDeviceToHost,
                                  stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(block.codes() + block.n,
                                  candidates->distances.data() + at,
                                  count * sizeof(float),
                                  cudaMemcpyDeviceToHost,
                                  stream.get()));
    block.n += take;
    at += take;
  }
  stream.sync();
  auto const moved = pending;
  pending          = 0;
  rollback(stream);
  return moved;
}

void candidate_buffer::copy_from_host(host_pair_block const& block,
                                      std::int64_t at,
                                      std::int64_t n,
                                      std::int64_t to,
                                      rmm::cuda_stream_view stream)
{
  auto const count = static_cast<std::size_t>(n);
  CUDF_CUDA_TRY(cudaMemcpyAsync(candidates->rows.data() + to,
                                block.rows() + at,
                                count * sizeof(std::int32_t),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  CUDF_CUDA_TRY(cudaMemcpyAsync(candidates->ids.data() + to,
                                block.ids() + at,
                                count * sizeof(std::int64_t),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  CUDF_CUDA_TRY(cudaMemcpyAsync(candidates->distances.data() + to,
                                block.codes() + at,
                                count * sizeof(float),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  stream.sync();
}

void candidate_buffer::hold_back(std::int64_t n, rmm::cuda_stream_view stream)
{
  pending    = n;
  pairs_back = n;
  rollback(stream);
}

}  // namespace sirius::op
