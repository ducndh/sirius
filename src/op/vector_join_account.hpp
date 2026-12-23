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

// Where a task of the vector join spends its time: block_account holds the stage times of one
// task, an account_scope marks a stage of it, and task_account opens the account of a task and
// adds it to the operator's when the task ends. execute() makes the task_account; every search and
// settle file opens scopes on it.

#include "telemetry/nvtx.hpp"
#include "telemetry/nvtx_injection.hpp"
#include "vss/sirius_physical_vector_join_stream.hpp"
#include "vss/spilled_read.hpp"

#include <cudf/utilities/error.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

namespace sirius::op {

/// A block task's vector_join_account as it runs: the stage the task thread is in, and the
/// filter kernels' events until their stream has been synchronized past them.
class block_account {
 public:
  explicit block_account(::cuda::stream_ref stream) : _stream(stream)
  {
    auto const& read = vss::spilled_read_timers();
    _file_ns0        = read.file_ns.load();
    _copy_ns0        = read.copy_ns.load();
    _bytes0          = read.bytes.load();
    _start = _mark = std::chrono::steady_clock::now();
  }
  ~block_account()
  {
    for (auto const& t : _pending) {
      cudaEventDestroy(t.from);
      cudaEventDestroy(t.to);
    }
    for (auto const e : _free) {
      cudaEventDestroy(e);
    }
  }
  block_account(block_account const&)            = delete;
  block_account& operator=(block_account const&) = delete;

  /// Ends the current stage's time and starts @p s's; returns the stage left.
  int enter(int s)
  {
    auto const now = std::chrono::steady_clock::now();
    acc.seconds[static_cast<std::size_t>(_current)] +=
      std::chrono::duration<double>(now - _mark).count();
    _mark = now;
    return std::exchange(_current, s);
  }

  /// Device time of the kernels @p launch issues on the task stream, into @p device_seconds.
  template <typename Launch>
  void timed(double& device_seconds, std::uint64_t& launches, Launch&& launch)
  {
    auto const from = event();
    cudaEventRecord(from, _stream.get());
    launch();
    auto const to = event();
    cudaEventRecord(to, _stream.get());
    _pending.push_back({from, to, &device_seconds});
    ++launches;
  }

  /// Call only once the task stream has been synchronized: every pending event is then complete.
  void harvest()
  {
    for (auto const& t : _pending) {
      float ms = 0;
      if (cudaEventElapsedTime(&ms, t.from, t.to) == cudaSuccess) { *t.into += ms * 1e-3; }
      _free.push_back(t.from);
      _free.push_back(t.to);
    }
    _pending.clear();
  }

  /// Closes the account after the task stream's last synchronize.
  vector_join_account const& close()
  {
    enter(vector_join_account::other);
    harvest();
    acc.wall         = std::chrono::duration<double>(_mark - _start).count();
    auto const& read = vss::spilled_read_timers();
    acc.file_s       = static_cast<double>(read.file_ns.load() - _file_ns0) * 1e-9;
    acc.copy_wait_s  = static_cast<double>(read.copy_ns.load() - _copy_ns0) * 1e-9;
    acc.file_bytes   = read.bytes.load() - _bytes0;
    return acc;
  }

  [[nodiscard]] ::cuda::stream_ref stream() const { return _stream; }
  [[nodiscard]] std::chrono::steady_clock::time_point start() const { return _start; }

  vector_join_account acc;

 private:
  struct timed_launch {
    cudaEvent_t from;
    cudaEvent_t to;
    double* into;
  };
  cudaEvent_t event()
  {
    if (!_free.empty()) {
      auto const e = _free.back();
      _free.pop_back();
      return e;
    }
    cudaEvent_t e = nullptr;
    CUDF_CUDA_TRY(cudaEventCreate(&e));
    return e;
  }

  ::cuda::stream_ref _stream;
  int _current{vector_join_account::other};
  std::chrono::steady_clock::time_point _start;
  std::chrono::steady_clock::time_point _mark;
  std::vector<timed_launch> _pending;
  std::vector<cudaEvent_t> _free;
  std::uint64_t _file_ns0{0};
  std::uint64_t _copy_ns0{0};
  std::uint64_t _bytes0{0};
};

char const* stage_range_name(int s);

/// The task thread in stage @p s for this scope's life, as an NVTX range and, with an account,
/// in its times. With @p sync_at_end and an account the task stream is synchronized before the
/// stage ends, so the device work the stage issued counts in it; not when the scope ends in an
/// exception.
class account_scope {
 public:
  account_scope(block_account* account, int s, bool sync_at_end = false)
    : _account(account), _sync(sync_at_end), _exceptions(std::uncaught_exceptions())
  {
    _range.emplace(stage_range_name(s));
    if (_account != nullptr) { _previous = _account->enter(s); }
  }
  ~account_scope()
  {
    if (_account == nullptr) { return; }
    if (_sync && std::uncaught_exceptions() == _exceptions &&
        cudaStreamSynchronize(_account->stream().get()) == cudaSuccess) {
      _account->harvest();
    }
    _range.reset();
    _account->enter(_previous);
  }
  account_scope(account_scope const&)            = delete;
  account_scope& operator=(account_scope const&) = delete;

 private:
  block_account* _account;
  bool _sync;
  int _exceptions;
  int _previous{vector_join_account::other};
  std::optional<nvtx_scoped_range> _range;
};

/// SIRIUS_VSS_JOIN_ACCOUNT=1 over a clustered join: a task's account (block_account), printed as
/// the task ends, however it ends, and added to the join's.
class sirius_physical_vector_join_stream::task_account {
 public:
  task_account(sirius_physical_vector_join_stream& op, ::cuda::stream_ref stream, long long block)
    : _op(op), _block(block)
  {
    if ((vector_join_account::enabled() || telemetry::nvtx_capture_requested()) &&
        op._centroids != nullptr) {
      _account.emplace(stream);
    }
  }
  ~task_account()
  {
    if (!_account) { return; }
    bool const threw = std::uncaught_exceptions() > _exceptions;
    cudaStreamSynchronize(_account->stream().get());
    auto const& a  = _account->close();
    auto const end = std::chrono::steady_clock::now();
    try {
      if (vector_join_account::enabled()) {
        std::fprintf(stderr,
                     "[vecjoin-account] block %lld rows %lld%s:%s\n",
                     _block,
                     rows,
                     threw ? " threw" : "",
                     a.fields().c_str());
      }
    } catch (...) {
    }
    std::lock_guard<std::mutex> const lock(_op._account.mutex);
    auto& t = _op._account;
    if (!t.any || _account->start() < t.first_start) { t.first_start = _account->start(); }
    if (!t.any || end > t.last_end) { t.last_end = end; }
    t.any = true;
    t.sum.add(a);
    ++t.tasks;
    if (threw) {
      ++t.threw;
      t.threw_seconds += a.wall;
    }
  }
  task_account(task_account const&)            = delete;
  task_account& operator=(task_account const&) = delete;

  /// Null when the account is off.
  [[nodiscard]] block_account* get() { return _account ? &*_account : nullptr; }

  /// The task's probe rows, once known.
  long long rows{-1};

 private:
  sirius_physical_vector_join_stream& _op;
  std::optional<block_account> _account;
  long long _block;
  int _exceptions{std::uncaught_exceptions()};
};

}  // namespace sirius::op
