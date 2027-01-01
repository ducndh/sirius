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

// test
#include <catch.hpp>

// sirius
#include <memory/registered_host_memory_resource.hpp>

// cuda
#include <cuda/memory_resource>
#include <cuda_runtime_api.h>

// system
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

// standard library
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <tuple>
#include <vector>

using sirius::memory::registered_host_memory_resource;

namespace {

constexpr std::size_t pool_bytes = std::size_t{64} << 20;

/// The pool is page-locked and device-mapped, and the device reads what the host wrote.
void check_pool(void* pool)
{
  cudaPointerAttributes attributes{};
  REQUIRE(cudaPointerGetAttributes(&attributes, pool) == cudaSuccess);
  CHECK(attributes.type == cudaMemoryTypeHost);
  unsigned int flags = 0;
  REQUIRE(cudaHostGetFlags(&flags, pool) == cudaSuccess);
  CHECK(flags == (cudaHostAllocPortable | cudaHostAllocMapped));
  void* device_view = nullptr;
  REQUIRE(cudaHostGetDevicePointer(&device_view, pool, 0) == cudaSuccess);
  CHECK(device_view != nullptr);
  CHECK(reinterpret_cast<std::uintptr_t>(pool) % registered_host_memory_resource::huge_page_bytes ==
        0);

  constexpr std::size_t n = std::size_t{8} << 20;
  auto* host              = static_cast<unsigned char*>(pool);
  for (std::size_t i = 0; i < n; ++i) {
    host[i] = static_cast<unsigned char>(i * 31 + 7);
  }
  void* device = nullptr;
  REQUIRE(cudaMalloc(&device, n) == cudaSuccess);
  REQUIRE(cudaMemcpy(device, device_view, n, cudaMemcpyDefault) == cudaSuccess);
  std::vector<unsigned char> back(n);
  REQUIRE(cudaMemcpy(back.data(), device, n, cudaMemcpyDeviceToHost) == cudaSuccess);
  REQUIRE(cudaFree(device) == cudaSuccess);
  CHECK(std::memcmp(back.data(), host, n) == 0);
}

}  // namespace

TEST_CASE("registered_host_memory_resource hands out pinned, device-mapped pools",
          "[registered_host_memory_resource]")
{
  auto const [numa_node, huge_pages, threads] = GENERATE(std::tuple{-1, true, 8U},
                                                         std::tuple{0, true, 4U},
                                                         std::tuple{-1, false, 2U},
                                                         std::tuple{-1, true, 0U});
  registered_host_memory_resource mr{numa_node, huge_pages, threads};

  std::vector<void*> pools;
  for (int i = 0; i < 4; ++i) {
    pools.push_back(mr.allocate_sync(pool_bytes));
    REQUIRE(pools.back() != nullptr);
  }
  for (void* pool : pools) {
    check_pool(pool);
  }
  for (void* pool : pools) {
    mr.deallocate_sync(pool, pool_bytes);
  }
}

TEST_CASE("registered_host_memory_resource touches every page when threads cannot start",
          "[registered_host_memory_resource]")
{
  constexpr std::size_t bytes    = std::size_t{1} << 30;
  constexpr unsigned threads     = 32;
  constexpr std::size_t headroom = std::size_t{4} << 20;  // less than one thread's stack
  // In a child, whose address space is capped so that no further stack can be mapped once the C
  // library's cached ones are used up.
  auto const child = ::fork();
  REQUIRE(child >= 0);
  if (child == 0) {
    auto* const base = static_cast<std::byte*>(
      ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (base == MAP_FAILED) { ::_exit(2); }
    long pages = 0;
    if (auto* statm = std::fopen("/proc/self/statm", "r")) {
      if (std::fscanf(statm, "%ld", &pages) != 1) { ::_exit(3); }
      std::fclose(statm);
    }
    auto const limit = static_cast<rlim_t>(pages) * static_cast<rlim_t>(::sysconf(_SC_PAGESIZE));
    rlimit const capped{limit + headroom, limit + headroom};
    std::vector<unsigned char> resident(bytes / 4096);
    if (::setrlimit(RLIMIT_AS, &capped) != 0) { ::_exit(4); }
    registered_host_memory_resource::touch(base, bytes, threads);
    if (::mincore(base, bytes, resident.data()) != 0) { ::_exit(5); }
    auto const all = std::all_of(
      resident.begin(), resident.end(), [](unsigned char page) { return (page & 1) != 0; });
    ::_exit(all ? 0 : 1);
  }
  int status = 0;
  REQUIRE(::waitpid(child, &status, 0) == child);
  REQUIRE(WIFEXITED(status));
  CHECK(WEXITSTATUS(status) == 0);
}

TEST_CASE("registered_host_memory_resource touches every page when asked for no threads",
          "[registered_host_memory_resource]")
{
  // Larger than the piece a second thread is worth starting for, and smaller.
  for (std::size_t const bytes : {std::size_t{96} << 20, std::size_t{4096}}) {
    std::vector<std::byte> block(bytes, std::byte{1});
    registered_host_memory_resource::touch(block.data(), bytes, 0);
    std::size_t missed = 0;
    for (std::size_t at = 0; at < bytes; at += 4096) {
      missed += block[at] != std::byte{0};
    }
    CHECK(missed == 0);
  }
}

TEST_CASE("registered_host_memory_resource rounds sizes up and frees them with the caller's size",
          "[registered_host_memory_resource]")
{
  registered_host_memory_resource mr{-1, true, 4};
  CHECK(mr.allocate_sync(0) == nullptr);

  constexpr std::size_t odd = 3 * 1000 * 1000 + 17;
  void* pool                = mr.allocate_sync(odd);
  REQUIRE(pool != nullptr);
  static_cast<unsigned char*>(pool)[odd - 1] = 1;
  mr.deallocate_sync(pool, odd);
  mr.deallocate_sync(nullptr, odd);
}

TEST_CASE("registered_host_memory_resource fits the memory library's resource factory",
          "[registered_host_memory_resource]")
{
  STATIC_REQUIRE(
    ::cuda::mr::resource_with<registered_host_memory_resource, ::cuda::mr::device_accessible>);
  STATIC_REQUIRE(
    ::cuda::mr::resource_with<registered_host_memory_resource, ::cuda::mr::host_accessible>);

  ::cuda::mr::any_resource<::cuda::mr::device_accessible> erased{
    registered_host_memory_resource{-1, true, 4}};
  void* pool = erased.allocate_sync(pool_bytes, alignof(std::max_align_t));
  REQUIRE(pool != nullptr);
  check_pool(pool);
  erased.deallocate_sync(pool, pool_bytes, alignof(std::max_align_t));

  CHECK(registered_host_memory_resource{-1, true, 4} ==
        registered_host_memory_resource{-1, true, 4});
  CHECK_FALSE(registered_host_memory_resource{-1, true, 4} ==
              registered_host_memory_resource{0, true, 4});
}
