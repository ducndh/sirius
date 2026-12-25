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

#include <cudf/utilities/error.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <type_traits>

namespace sirius::vss {

/// Copies @p n values on @p stream, by cudaMemcpyAsync and its rules: a copy to the host, or from
/// pinned memory, is done only once the stream is synchronized, one from pageable memory has read
/// its source when the call returns.
template <typename T>
void copy_async(T* to,
                std::type_identity_t<T> const* from,
                std::size_t n,
                cudaMemcpyKind kind,
                ::cuda::stream_ref stream)
{
  CUDF_CUDA_TRY(cudaMemcpyAsync(to, from, n * sizeof(T), kind, stream.get()));
}

}  // namespace sirius::vss
