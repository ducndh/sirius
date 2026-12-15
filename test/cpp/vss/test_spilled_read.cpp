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

#include <rmm/cuda_stream_view.hpp>

#include <cuda_runtime_api.h>

#include <catch.hpp>
#include <fcntl.h>
#include <unistd.h>
#include <vss/spilled_read.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

// A file of pseudo-random bytes under dir, removed on scope exit.
struct temp_file {
  std::string path;
  std::vector<std::uint8_t> bytes;
  temp_file(std::filesystem::path const& dir, std::size_t n)
  {
    path = (dir / ("sirius_spilled_read_" + std::to_string(::getpid()) + ".bin")).string();
    bytes.resize(n);
    std::mt19937_64 gen(42);
    for (auto& b : bytes) {
      b = static_cast<std::uint8_t>(gen());
    }
    auto const fd = ::open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
    REQUIRE(fd >= 0);
    REQUIRE(::write(fd, bytes.data(), n) == static_cast<ssize_t>(n));
    ::close(fd);
  }
  ~temp_file() { std::filesystem::remove(path); }
};

std::vector<std::uint8_t> read_back(int fd, std::size_t offset, std::size_t size)
{
  void* d = nullptr;
  REQUIRE(cudaMalloc(&d, size == 0 ? 1 : size) == cudaSuccess);
  auto const stream = rmm::cuda_stream_view{};
  sirius::vss::copy_file_to_device(fd, offset, size, d, stream, "test");
  std::vector<std::uint8_t> out(size);
  if (size > 0) { REQUIRE(cudaMemcpy(out.data(), d, size, cudaMemcpyDeviceToHost) == cudaSuccess); }
  cudaFree(d);
  return out;
}

void check_ranges(std::filesystem::path const& dir)
{
  // Five 8 MiB pieces and more, so a range is read in several stripes at once, and not a multiple
  // of 4 KiB, so the last direct read runs short.
  constexpr std::size_t n = (std::size_t{8} << 20) * 5 + 3 * 4096 + 123;
  temp_file const f{dir, n};
  auto const fd = ::open(f.path.c_str(), O_RDONLY);
  REQUIRE(fd >= 0);
  struct range {
    std::size_t offset, size;
  };
  // Aligned and unaligned starts, sizes inside one piece, across a piece edge, to end of file.
  for (auto const r : {range{0, n},
                       range{0, 1},
                       range{1, 4095},
                       range{4095, 2},
                       range{4096, 4096},
                       range{12345, (std::size_t{8} << 20) + 7},
                       range{(std::size_t{8} << 20) - 3, 6},
                       range{n - 1, 1},
                       range{n - 5000, 5000},
                       range{777, n - 777},
                       range{(std::size_t{8} << 20) * 2 + 1, (std::size_t{8} << 20) * 2 + 99}}) {
    INFO("dir " << dir << " offset " << r.offset << " size " << r.size);
    auto const got = read_back(fd, r.offset, r.size);
    REQUIRE(got.size() == r.size);
    CHECK(
      std::equal(got.begin(), got.end(), f.bytes.begin() + static_cast<std::ptrdiff_t>(r.offset)));
  }
  ::close(fd);
}

// A range past the end of the file and a descriptor that cannot be read must throw, whichever
// stripe fails, and leave the reader able to read the next range.
void check_failures(std::filesystem::path const& dir)
{
  constexpr std::size_t n = (std::size_t{8} << 20) * 4 + 777;
  temp_file const f{dir, n};
  void* d = nullptr;
  REQUIRE(cudaMalloc(&d, n + (std::size_t{8} << 20)) == cudaSuccess);
  auto const stream = rmm::cuda_stream_view{};
  auto const fd     = ::open(f.path.c_str(), O_RDONLY);
  REQUIRE(fd >= 0);
  INFO("dir " << dir);
  CHECK_THROWS_AS(
    sirius::vss::copy_file_to_device(fd, 0, n + (std::size_t{8} << 20), d, stream, "test"),
    std::runtime_error);
  CHECK_THROWS_AS(sirius::vss::copy_file_to_device(fd, 4096, n, d, stream, "test"),
                  std::runtime_error);
  auto const unreadable = ::open(dir.c_str(), O_RDONLY);
  REQUIRE(unreadable >= 0);
  CHECK_THROWS_AS(sirius::vss::copy_file_to_device(unreadable, 0, n, d, stream, "test"),
                  std::runtime_error);
  ::close(unreadable);
  cudaFree(d);
  auto const got = read_back(fd, 0, n);
  CHECK(std::equal(got.begin(), got.end(), f.bytes.begin()));
  ::close(fd);
}

// Work queued on the caller's stream before the call: a host function holds the stream 100 ms,
// then a memset fills the destination. Every stripe must land after that memset, and with three
// pieces or more a stripe refills a staging piece while its first copy still waits on the stream.
void check_queued_work(std::filesystem::path const& dir)
{
  auto const stripes  = sirius::vss::detail::spill_reads_in_flight();
  std::size_t const n = (3 * stripes + 1) * (std::size_t{8} << 20) + 777;
  temp_file const f{dir, n};
  auto const fd = ::open(f.path.c_str(), O_RDONLY);
  REQUIRE(fd >= 0);
  cudaStream_t stream = nullptr;
  REQUIRE(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
  void* d = nullptr;
  REQUIRE(cudaMalloc(&d, n) == cudaSuccess);
  INFO("dir " << dir << ", " << stripes << " reads at once");
  REQUIRE(cudaLaunchHostFunc(
            stream,
            [](void*) { std::this_thread::sleep_for(std::chrono::milliseconds(100)); },
            nullptr) == cudaSuccess);
  REQUIRE(cudaMemsetAsync(d, 0xAB, n, stream) == cudaSuccess);
  sirius::vss::copy_file_to_device(fd, 0, n, d, rmm::cuda_stream_view{stream}, "test");
  std::vector<std::uint8_t> got(n);
  REQUIRE(cudaMemcpy(got.data(), d, n, cudaMemcpyDeviceToHost) == cudaSuccess);
  CHECK(std::equal(got.begin(), got.end(), f.bytes.begin()));
  cudaFree(d);
  cudaStreamDestroy(stream);
  ::close(fd);
}

}  // namespace

// The direct path (a regular filesystem) and the buffered fallback (tmpfs refuses O_DIRECT) must
// both return exactly the requested bytes, whatever the alignment of the range.
TEST_CASE("copy_file_to_device returns the requested bytes, direct or buffered",
          "[vss][spilled_read][downgrade_disk]")
{
  auto const* tmp = std::getenv("TMPDIR");
  check_ranges(tmp != nullptr ? std::filesystem::path{tmp}
                              : std::filesystem::temp_directory_path());
  if (std::filesystem::exists("/dev/shm")) { check_ranges("/dev/shm"); }
}

TEST_CASE("copy_file_to_device fails a short or unreadable range and reads the next",
          "[vss][spilled_read][downgrade_disk]")
{
  auto const* tmp = std::getenv("TMPDIR");
  check_failures(tmp != nullptr ? std::filesystem::path{tmp}
                                : std::filesystem::temp_directory_path());
  if (std::filesystem::exists("/dev/shm")) { check_failures("/dev/shm"); }
}

TEST_CASE("copy_file_to_device lands after the work queued on its stream",
          "[vss][spilled_read][downgrade_disk]")
{
  auto const* tmp = std::getenv("TMPDIR");
  check_queued_work(tmp != nullptr ? std::filesystem::path{tmp}
                                   : std::filesystem::temp_directory_path());
  if (std::filesystem::exists("/dev/shm")) { check_queued_work("/dev/shm"); }
}
