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

#include <cudf/utilities/memory_resource.hpp>

#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/memory_resource>

#include <utility>

namespace sirius::test {

/**
 * @brief Makes a device resource current for a scope and puts the previous one back after.
 *
 * cuDF, RMM and RAFT calls given no resource allocate from the current one, and a test that runs
 * after another may find that one's resource still current: a memory manager kept in a
 * function-local static leaves its capped adaptor installed for the rest of the process. A test
 * that allocates through the current resource declares one of these first. The default resource
 * is plain cudaMalloc. For single-threaded tests only: the engine never changes the current
 * resource while it runs.
 */
struct test_current_device_resource {
  ::cuda::mr::any_resource<::cuda::mr::device_accessible> prev;
  explicit test_current_device_resource(rmm::device_async_resource_ref mr)
    : prev(cudf::set_current_device_resource(mr))
  {
  }
  test_current_device_resource() : test_current_device_resource(plain_device()) {}
  test_current_device_resource(test_current_device_resource const&)            = delete;
  test_current_device_resource& operator=(test_current_device_resource const&) = delete;
  ~test_current_device_resource() { cudf::set_current_device_resource(std::move(prev)); }

 private:
  static rmm::mr::cuda_memory_resource& plain_device()
  {
    static rmm::mr::cuda_memory_resource device;
    return device;
  }
};

}  // namespace sirius::test
