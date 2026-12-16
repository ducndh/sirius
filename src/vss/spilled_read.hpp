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

#include "vss/host_lanes.hpp"

#include <cudf/utilities/error.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace sirius::vss {

/// Where reading spilled batches back spent its time, summed over every thread of the process.
struct spilled_read_times {
  std::atomic<std::uint64_t> calls{0};
  std::atomic<std::uint64_t> bytes{0};
  std::atomic<std::uint64_t> file_ns{0};  ///< in pread
  std::atomic<std::uint64_t> copy_ns{0};  ///< waiting for a staging piece's copy to land
};

inline spilled_read_times& spilled_read_timers()
{
  static spilled_read_times times;
  return times;
}

namespace detail {

/// O_DIRECT on by default; SIRIUS_VSS_SPILL_DIRECT=0 reads through the page cache as before.
inline bool spill_direct_enabled()
{
  static bool const on = [] {
    auto const* v = std::getenv("SIRIUS_VSS_SPILL_DIRECT");
    return v == nullptr || std::string_view{v} != "0";
  }();
  return on;
}

/// A second descriptor for the same open file with O_DIRECT, or -1 where the filesystem refuses it
/// (tmpfs, some network filesystems): those keep the buffered path.
struct direct_fd {
  int fd{-1};
  explicit direct_fd(int buffered_fd)
  {
    if (buffered_fd < 0 || !spill_direct_enabled()) { return; }
    auto const path = "/proc/self/fd/" + std::to_string(buffered_fd);
    fd              = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
  }
  ~direct_fd()
  {
    if (fd >= 0) { ::close(fd); }
  }
  direct_fd(direct_fd const&)            = delete;
  direct_fd& operator=(direct_fd const&) = delete;
};

}  // namespace detail

/**
 * @brief Copies @p size bytes at @p offset of the open file @p fd to device memory @p dst.
 *
 * Reads go through two pinned staging pieces per thread, reused across calls, so the read of one
 * piece overlaps the asynchronous copy of the other: a spilled batch's column comes back without a
 * pageable bounce or a host-pool allocation. Returns once the last copy has landed.
 *
 * The file is read with O_DIRECT where the filesystem allows it. A spilled corpus is larger than
 * host memory and is read once per pass, so the page cache only costs: buffered reads went out as
 * readahead-sized (~80 KB) requests one at a time (1.3 GB/s on an NVMe that serves 5.3 GB/s to a
 * single 8 MiB direct reader), and the cached pages count against the process's memory limit. The
 * direct read covers the requested range rounded out to 4 KiB; only the requested bytes are copied.
 */
namespace detail {

inline void copy_file_to_device_impl(int fd,
                                     std::size_t offset,
                                     std::size_t size,
                                     void* dst,
                                     ::cuda::stream_ref stream,
                                     std::string const& what,
                                     bool allow_direct,
                                     spilled_read_times& sink = spilled_read_timers())
{
  constexpr std::size_t kPiece = std::size_t{8} << 20;
  constexpr std::size_t kAlign = 4096;  // covers 512 B and 4 KiB logical blocks
  struct staging {
    std::array<void*, 2> host{nullptr, nullptr};
    std::array<cudaEvent_t, 2> landed{nullptr, nullptr};
    ~staging()
    {
      for (std::size_t i = 0; i < 2; ++i) {
        if (landed[i] != nullptr) { cudaEventDestroy(landed[i]); }
        if (host[i] != nullptr) { cudaFreeHost(host[i]); }
      }
    }
  };
  thread_local staging buffers;
  for (std::size_t i = 0; i < 2; ++i) {
    if (buffers.host[i] == nullptr) {
      // cudaMallocHost is page-aligned, which O_DIRECT needs of the buffer.
      CUDF_CUDA_TRY(cudaMallocHost(&buffers.host[i], kPiece));
      CUDF_CUDA_TRY(cudaEventCreateWithFlags(&buffers.landed[i], cudaEventDisableTiming));
    }
  }
  if (size == 0) { return; }

  direct_fd direct{allow_direct ? fd : -1};
  bool const use_direct = direct.fd >= 0;
  // The file range read: exactly [offset, offset + size) when buffered, rounded out to kAlign when
  // direct (a direct read may run past end of file; it then returns short, which is fine as long
  // as the requested bytes are in).
  auto const end         = offset + size;
  std::size_t const base = use_direct ? offset / kAlign * kAlign : offset;

  // A copy already queued may still be reading a staging piece into @p dst when a read or a CUDA
  // call throws: it must land before the caller frees dst or the next call refills the piece.
  struct sync_on_throw {
    cudaStream_t s;
    int const unwinding = std::uncaught_exceptions();
    ~sync_on_throw()
    {
      if (std::uncaught_exceptions() > unwinding) { cudaStreamSynchronize(s); }
    }
  } const settle{stream.get()};
  std::array<bool, 2> pending{false, false};
  std::size_t piece = 0;
  for (std::size_t at = base; at < end; at += kPiece, ++piece) {
    auto const slot = piece % 2;
    auto const wait_from = std::chrono::steady_clock::now();
    if (pending[slot]) { CUDF_CUDA_TRY(cudaEventSynchronize(buffers.landed[slot])); }
    auto const read_from = std::chrono::steady_clock::now();
    sink.copy_ns += static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(read_from - wait_from).count());
    auto* host = static_cast<std::byte*>(buffers.host[slot]);
    // Bytes of this piece that are needed, and how much to ask the file for.
    auto const need = std::min(kPiece, end - at);
    auto const ask  = use_direct ? std::min(kPiece, (need + kAlign - 1) / kAlign * kAlign) : need;
    std::size_t got = 0;
    while (got < need) {
      auto const r =
        ::pread(use_direct ? direct.fd : fd, host + got, ask - got, static_cast<off_t>(at + got));
      if (r < 0 && errno == EINTR) { continue; }
      if (r < 0 && errno == EINVAL && use_direct && got == 0 && piece == 0) {
        // The filesystem accepted O_DIRECT at open but not this request: read buffered instead.
        copy_file_to_device_impl(fd, offset, size, dst, stream, what, false, sink);
        return;
      }
      if (r <= 0) { throw std::runtime_error("reading spilled batch " + what + " failed"); }
      got += static_cast<std::size_t>(r);
    }
    sink.file_ns += static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() -
                                                           read_from)
        .count());
    // Copy the requested part of this piece: a direct first piece starts before offset.
    auto const from = std::max(at, offset);
    auto const to   = std::min(at + need, end);
    CUDF_CUDA_TRY(cudaMemcpyAsync(static_cast<std::byte*>(dst) + (from - offset),
                                  host + (from - at),
                                  to - from,
                                  cudaMemcpyHostToDevice,
                                  stream.get()));
    CUDF_CUDA_TRY(cudaEventRecord(buffers.landed[slot], stream.get()));
    pending[slot] = true;
  }
  auto const last_from = std::chrono::steady_clock::now();
  stream.sync();
  auto& times = sink;
  times.copy_ns += static_cast<std::uint64_t>(
    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() -
                                                         last_from)
      .count());
  times.bytes += size;
  ++times.calls;
}

/// Reads of one range in flight at once: SIRIUS_VSS_SPILL_READS (1 to 16), by default one per 8
/// CPUs the process may run on (usable_cpus()), from 2 to 4. One 8 MiB pread at a time leaves an
/// NVMe drive below its rate; 4 in flight reach it, and more only add pinned staging and work
/// queued on the GPU.
inline std::size_t spill_reads_in_flight()
{
  static std::size_t const n = [] {
    auto const* v = std::getenv("SIRIUS_VSS_SPILL_READS");
    long const r =
      v != nullptr ? std::strtol(v, nullptr, 10) : static_cast<long>(usable_cpus() / 8);
    return static_cast<std::size_t>(v != nullptr ? std::clamp(r, 1L, 16L) : std::clamp(r, 2L, 4L));
  }();
  return n;
}

/// The threads that read the stripes of a range past the caller's own; each keeps its staging
/// pieces (copy_file_to_device_impl) and a stream of its own. Every caller shares them, so a
/// thread takes only a stripe whose caller's queued work has finished: one that waited on a busy
/// stream would hold the thread while another caller's stripes queue behind it.
class spill_reader_pool {
 public:
  /// Up to @p n threads: as many as start.
  explicit spill_reader_pool(std::size_t n)
  {
    for (std::size_t i = 0; i < n; ++i) {
      try {
        _threads.emplace_back([this] { run(); });
      } catch (...) {
        break;
      }
    }
  }
  ~spill_reader_pool()
  {
    {
      std::lock_guard<std::mutex> const lock(_mutex);
      _stop = true;
    }
    _wake.notify_all();
    for (auto& t : _threads) {
      t.join();
    }
  }
  spill_reader_pool(spill_reader_pool const&)            = delete;
  spill_reader_pool& operator=(spill_reader_pool const&) = delete;

  [[nodiscard]] std::size_t size() const noexcept { return _threads.size(); }

  /// Runs @p work with @p device current once @p ready has completed, with cudaSuccess, or with
  /// the error that setting @p device or querying @p ready returned.
  void submit(int device, cudaEvent_t ready, std::function<void(cudaError_t)> work)
  {
    {
      std::lock_guard<std::mutex> const lock(_mutex);
      _jobs.push_back(job{device, ready, std::move(work)});
    }
    _wake.notify_one();
  }

 private:
  struct job {
    int device{0};
    cudaEvent_t ready{nullptr};
    std::function<void(cudaError_t)> work;
  };
  void run()
  {
    int current = -1;
    for (;;) {
      job taken;
      cudaError_t state = cudaSuccess;
      {
        std::unique_lock<std::mutex> lock(_mutex);
        for (;;) {
          _wake.wait(lock, [&] { return _stop || !_jobs.empty(); });
          if (_jobs.empty()) { return; }
          auto const it = std::find_if(_jobs.begin(), _jobs.end(), [&](job const& j) {
            state = j.device == current ? cudaSuccess : cudaSetDevice(j.device);
            if (state == cudaSuccess) {
              current = j.device;
              state   = cudaEventQuery(j.ready);
            }
            return state != cudaErrorNotReady;
          });
          if (it != _jobs.end()) {
            taken = std::move(*it);
            _jobs.erase(it);
            break;
          }
          _wake.wait_for(lock, std::chrono::milliseconds(1));
        }
      }
      taken.work(state);
    }
  }
  std::mutex _mutex;
  std::condition_variable _wake;
  std::deque<job> _jobs;
  std::vector<std::thread> _threads;
  bool _stop{false};
};

inline spill_reader_pool& spill_readers()
{
  static spill_reader_pool pool(spill_reads_in_flight() - 1);
  return pool;
}

/// copy_file_to_device_impl() over up to spill_reads_in_flight() contiguous stripes of the range
/// at once: the caller reads the first, pool threads the others, each on its own stream once the
/// work already queued on @p stream has finished. Returns once every stripe has landed, or
/// rethrows the first error once every stripe has stopped.
inline void copy_file_to_device_striped(int fd,
                                        std::size_t offset,
                                        std::size_t size,
                                        void* dst,
                                        ::cuda::stream_ref stream,
                                        std::string const& what)
{
  constexpr std::size_t kPiece = std::size_t{8} << 20;
  auto const pieces            = (size + kPiece - 1) / kPiece;
  auto const wanted            = std::min(spill_reads_in_flight(), pieces);
  auto const stripes           = wanted > 1 ? std::min(wanted, spill_readers().size() + 1) : wanted;
  if (stripes <= 1) {
    copy_file_to_device_impl(fd, offset, size, dst, stream, what, true);
    return;
  }
  auto const stride = (pieces + stripes - 1) / stripes * kPiece;
  auto const from   = std::chrono::steady_clock::now();
  int device        = 0;
  CUDF_CUDA_TRY(cudaGetDevice(&device));
  cudaEvent_t ready = nullptr;
  CUDF_CUDA_TRY(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
  struct destroy_on_exit {
    cudaEvent_t e;
    ~destroy_on_exit() { cudaEventDestroy(e); }
  } destroy_ready{ready};
  CUDF_CUDA_TRY(cudaEventRecord(ready, stream.get()));
  struct shared_state {
    std::mutex mutex;
    std::condition_variable done;
    std::size_t left{0};
    std::exception_ptr error;
    spilled_read_times helpers;  // not reported: the range's wall time stands for them
  } state;
  for (std::size_t at = stride; at < size; at += stride) {
    auto const len = std::min(stride, size - at);
    {
      std::lock_guard<std::mutex> const lock(state.mutex);
      ++state.left;
    }
    auto job = [&state, &what, fd, offset, at, len, dst](cudaError_t ready_state) {
      try {
        // The pool runs this on the caller's device once the work queued on the caller's stream
        // before the call has finished, so the copies below land after it.
        CUDF_CUDA_TRY(ready_state);
        thread_local cudaStream_t own = nullptr;
        if (own == nullptr) {
          CUDF_CUDA_TRY(cudaStreamCreateWithFlags(&own, cudaStreamNonBlocking));
        }
        copy_file_to_device_impl(fd,
                                 offset + at,
                                 len,
                                 static_cast<std::byte*>(dst) + at,
                                 ::cuda::stream_ref{own},
                                 what,
                                 true,
                                 state.helpers);
      } catch (...) {
        std::lock_guard<std::mutex> const lock(state.mutex);
        if (!state.error) { state.error = std::current_exception(); }
      }
      std::lock_guard<std::mutex> const lock(state.mutex);
      if (--state.left == 0) { state.done.notify_all(); }
    };
    try {
      spill_readers().submit(device, ready, std::move(job));
    } catch (...) {
      // Stripes not handed out are not read: the call fails once those handed out have stopped.
      std::lock_guard<std::mutex> const lock(state.mutex);
      --state.left;
      if (!state.error) { state.error = std::current_exception(); }
      break;
    }
  }
  std::exception_ptr first;
  spilled_read_times mine;
  try {
    copy_file_to_device_impl(fd, offset, stride, dst, stream, what, true, mine);
  } catch (...) {
    first = std::current_exception();
  }
  {
    std::unique_lock<std::mutex> lock(state.mutex);
    state.done.wait(lock, [&] { return state.left == 0; });
    if (!first) { first = state.error; }
  }
  if (first) { std::rethrow_exception(first); }
  // As for one reader, file and copy wait add up to the caller's time on the range.
  auto const wall = static_cast<std::uint64_t>(
    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - from)
      .count());
  auto& times = spilled_read_timers();
  times.copy_ns += std::min(wall, mine.copy_ns.load());
  times.file_ns += wall - std::min(wall, mine.copy_ns.load());
  times.bytes += size;
  ++times.calls;
}

}  // namespace detail

/**
 * @brief Copies @p size bytes at @p offset of the open file @p fd to device memory @p dst (see
 * detail::copy_file_to_device_impl: pinned double-buffered, O_DIRECT where the filesystem allows),
 * with up to detail::spill_reads_in_flight() stripes of the range read at once.
 */
inline void copy_file_to_device(int fd,
                                std::size_t offset,
                                std::size_t size,
                                void* dst,
                                ::cuda::stream_ref stream,
                                std::string const& what)
{
  detail::copy_file_to_device_striped(fd, offset, size, dst, stream, what);
}

}  // namespace sirius::vss
