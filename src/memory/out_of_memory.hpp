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

#include <rmm/error.hpp>

#include <cuda_runtime_api.h>

#include <exception>

namespace sirius::memory {

/// Whether @p thrown says that an allocation did not fit: rmm's own exception, or the cuda_error
/// libcudf throws instead when the allocation was a temporary of an algorithm library, which keeps
/// only the status of the exception it caught.
[[nodiscard]] inline bool is_out_of_memory(std::exception const& thrown) noexcept
{
  if (dynamic_cast<rmm::out_of_memory const*>(&thrown) != nullptr) { return true; }
  auto const* const cuda = dynamic_cast<cudf::cuda_error const*>(&thrown);
  return cuda != nullptr && cuda->error_code() == cudaErrorMemoryAllocation;
}

}  // namespace sirius::memory
