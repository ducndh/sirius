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

#include "vss/raft_handles.hpp"

#include "vss/test_hooks.hpp"

#include <cudf/utilities/error.hpp>

#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/resource_types.hpp>

#include <rmm/error.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime_api.h>

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>
#include <cusolverDn.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sirius::vss {
namespace {

bool planted_failure(char const* where)
{
  static std::mutex mutex;
  static std::string armed;
  static std::map<std::string, long long> left;
  auto const* v = hooks::handle_fails.value();
  std::lock_guard<std::mutex> const lock(mutex);
  if (v == nullptr) {
    armed.clear();
    return false;
  }
  if (armed != v) {
    armed = v;
    left.clear();
  }
  auto const at = left.try_emplace(where, std::strtoll(v, nullptr, 10)).first;
  if (at->second <= 0) { return false; }
  --at->second;
  return true;
}

/// One thread's handles on one device.
struct handle_set {
  int device{-1};
  cublasHandle_t cublas{nullptr};
  cublasLtHandle_t cublas_lt{nullptr};
  cusolverDnHandle_t cusolver{nullptr};
  /// Recorded on the stream of the last raft::resources these served, as it went.
  cudaEvent_t done{nullptr};
  std::atomic<bool> busy{false};

  [[nodiscard]] bool make()
  {
    if (cublas == nullptr && cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) { cublas = nullptr; }
    if (cublas_lt == nullptr && cublasLtCreate(&cublas_lt) != CUBLAS_STATUS_SUCCESS) {
      cublas_lt = nullptr;
    }
    if (cusolver == nullptr && cusolverDnCreate(&cusolver) != CUSOLVER_STATUS_SUCCESS) {
      cusolver = nullptr;
    }
    if (done == nullptr && cudaEventCreateWithFlags(&done, cudaEventDisableTiming) != cudaSuccess) {
      done = nullptr;
      (void)cudaGetLastError();
    }
    return cublas != nullptr && cublas_lt != nullptr && cusolver != nullptr && done != nullptr;
  }
  void drop()
  {
    if (cusolver != nullptr) { cusolverDnDestroy(std::exchange(cusolver, nullptr)); }
    if (cublas_lt != nullptr) { cublasLtDestroy(std::exchange(cublas_lt, nullptr)); }
    if (cublas != nullptr) { cublasDestroy(std::exchange(cublas, nullptr)); }
  }
  ~handle_set()
  {
    drop();
    if (done != nullptr) { cudaEventDestroy(done); }
  }
};

thread_local std::vector<std::unique_ptr<handle_set>> thread_sets;

/// Held by everything a raft::resources was given from @p set; the set is free again once the last
/// of them goes.
struct lease {
  handle_set* set;
  cudaStream_t stream;
  ~lease()
  {
    cudaEventRecord(set->done, stream);
    set->busy.store(false);
  }
};

template <typename Handle>
class borrowed_handle final : public raft::resource::resource {
 public:
  borrowed_handle(Handle handle, std::shared_ptr<lease> held)
    : _handle{handle}, _held{std::move(held)}
  {
  }
  void* get_resource() override { return &_handle; }

 private:
  Handle _handle;
  std::shared_ptr<lease> _held;
};

template <typename Handle, raft::resource::resource_type Type>
class borrowed_factory final : public raft::resource::resource_factory {
 public:
  borrowed_factory(Handle handle, std::shared_ptr<lease> held)
    : _handle{handle}, _held{std::move(held)}
  {
  }
  raft::resource::resource_type get_resource_type() override { return Type; }
  raft::resource::resource* make_resource() override
  {
    return new borrowed_handle<Handle>(_handle, _held);
  }

 private:
  Handle _handle;
  std::shared_ptr<lease> _held;
};

cudaMemPool_t pool_behind(rmm::device_async_resource_ref mr)
{
  auto* gpu = ::cuda::mr::resource_cast<cucascade::memory::reservation_aware_resource_adaptor>(&mr);
  return gpu != nullptr ? gpu->pool_handle() : nullptr;
}

}  // namespace

void use_thread_handles(raft::resources& res, rmm::device_async_resource_ref mr, char const* where)
{
  int device = 0;
  CUDF_CUDA_TRY(cudaGetDevice(&device));
  handle_set* set = nullptr;
  for (auto& s : thread_sets) {
    if (s->device == device && !s->busy.load()) {
      set = s.get();
      break;
    }
  }
  if (set == nullptr) {
    set         = thread_sets.emplace_back(std::make_unique<handle_set>()).get();
    set->device = device;
  }
  bool const planted = planted_failure(where);
  if (planted) { set->drop(); }
  if (planted || !set->make()) {
    if (auto const pool = pool_behind(mr); pool != nullptr) {
      // Frees still in flight on a stream count as in use until the device has run them.
      (void)cudaDeviceSynchronize();
      (void)cudaMemPoolTrimTo(pool, 0);
    }
    if (planted || !set->make()) {
      if (std::getenv("SIRIUS_VECTOR_JOIN_PHASE_DEBUG") != nullptr) {
        std::fprintf(stderr,
                     "[vecjoin-phase] a cuBLAS, cuBLASLt or cuSOLVER handle could not be made for "
                     "%s; the task runs again\n",
                     where);
      }
      throw rmm::out_of_memory(
        std::string("a cuBLAS, cuBLASLt or cuSOLVER handle could not be made for ") + where +
        ", with the pool's unused memory handed back");
    }
  }
  cudaStream_t const stream = raft::resource::get_cuda_stream(res).get();
  if (cublasSetStream(set->cublas, stream) != CUBLAS_STATUS_SUCCESS ||
      cusolverDnSetStream(set->cusolver, stream) != CUSOLVER_STATUS_SUCCESS) {
    throw std::runtime_error("a cuBLAS or cuSOLVER handle could not take the task's stream");
  }
  CUDF_CUDA_TRY(cudaStreamWaitEvent(stream, set->done, 0));
  set->busy.store(true);
  std::shared_ptr<lease> held{new lease{set, stream}};
  res.add_resource_factory(
    std::make_shared<
      borrowed_factory<cublasHandle_t, raft::resource::resource_type::CUBLAS_HANDLE>>(set->cublas,
                                                                                      held));
  res.add_resource_factory(
    std::make_shared<
      borrowed_factory<cublasLtHandle_t, raft::resource::resource_type::CUBLASLT_HANDLE>>(
      set->cublas_lt, held));
  res.add_resource_factory(
    std::make_shared<
      borrowed_factory<cusolverDnHandle_t, raft::resource::resource_type::CUSOLVER_DN_HANDLE>>(
      set->cusolver, std::move(held)));
}

}  // namespace sirius::vss
