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

#include <raft/util/cuda_rt_essentials.hpp>

#include <rmm/error.hpp>

#include <cuda_runtime_api.h>

#include <exception>
#include <string_view>

namespace sirius::memory {

/// Whether @p thrown says that an allocation did not fit: rmm's own exception, or the cuda_error
/// libcudf or raft throws instead when the allocation was a temporary of an algorithm library,
/// which keeps only the status of the exception it caught. raft's names the status in its text.
[[nodiscard]] inline bool is_out_of_memory(std::exception const& thrown) noexcept
{
  if (dynamic_cast<rmm::out_of_memory const*>(&thrown) != nullptr) { return true; }
  if (auto const* const cuda = dynamic_cast<cudf::cuda_error const*>(&thrown)) {
    return cuda->error_code() == cudaErrorMemoryAllocation;
  }
  return dynamic_cast<raft::cuda_error const*>(&thrown) != nullptr &&
         std::string_view{thrown.what()}.find(cudaGetErrorName(cudaErrorMemoryAllocation)) !=
           std::string_view::npos;
}

/// @p work's result. An allocation it could not make leaves as rmm::out_of_memory, whichever
/// library reported it, for a caller that retries on that type.
template <typename Work>
decltype(auto) reporting_out_of_memory(Work&& work)
{
  try {
    return work();
  } catch (rmm::out_of_memory const&) {
    throw;
  } catch (std::exception const& thrown) {
    if (is_out_of_memory(thrown)) { throw rmm::out_of_memory(thrown.what()); }
    throw;
  }
}

}  // namespace sirius::memory
