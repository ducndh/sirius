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

#include <rmm/resource_ref.hpp>

namespace sirius::vss {

/**
 * @brief Gives @p res the cuBLAS, cuBLASLt and cuSOLVER handles the calling thread keeps, made the
 * first time the thread needs them. Call it before the task allocates.
 *
 * raft makes these handles at their first use, which can come when the device is full, and a
 * creation that fails there throws, or leaves a handle every later call fails on (raft does not
 * check cublasCreate's status): a cuBLAS error the engine does not run again. A thread's handles
 * serve one raft::resources at a time, and the next one's stream waits for what the last one
 * queued: a handle's workspace serves every stream it is set to. A creation that fails hands the
 * unused memory of the pool behind @p mr back to the driver and tries once more, then throws
 * rmm::out_of_memory naming @p where, so the engine runs the task again.
 *
 * SIRIUS_VSS_TEST_HANDLE_FAILS=n: once it takes a new value, the first n calls for each @p where
 * find their handles gone and cannot make them, as on a full device.
 */
void use_thread_handles(raft::resources& res, rmm::device_async_resource_ref mr, char const* where);

}  // namespace sirius::vss
