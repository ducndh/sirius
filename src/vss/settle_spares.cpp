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

#include "vss/settle_spares.hpp"

#include <cuda_runtime_api.h>

#include <cstdlib>
#include <string_view>
#include <utility>

namespace sirius::vss {

void raise_to(std::atomic<std::size_t>& most, std::size_t value)
{
  auto seen = most.load();
  while (seen < value && !most.compare_exchange_weak(seen, value)) {}
}

std::size_t log_vectors::bytes() const
{
  return rows.capacity() * sizeof(std::int32_t) + ids.capacity() * sizeof(std::int64_t) +
         distances.capacity() * sizeof(float) + exact.capacity();
}

void settle_spares::take_log(log_vectors into)
{
  std::lock_guard<std::mutex> const lock(_mutex);
  if (_logs.empty()) { return; }
  auto& spare = _logs.back();
  into.rows.swap(spare.rows);
  into.ids.swap(spare.ids);
  into.distances.swap(spare.distances);
  into.exact.swap(spare.exact);
  _logs.pop_back();
  _host.spares_bytes -= into.bytes();
}

void settle_spares::give_log(log_vectors from, std::size_t most_kept, bool oversized)
{
  std::lock_guard<std::mutex> const lock(_mutex);
  if (!oversized && _logs.size() < most_kept) {
    _host.spares_bytes += from.bytes();
    _logs.push_back({std::move(from.rows),
                     std::move(from.ids),
                     std::move(from.distances),
                     std::move(from.exact)});
    raise_to(_host.spares_peak, _host.spares_bytes.load());
    raise_to(_host.spares_peak_count, _logs.size());
  }
  free_storage(from.rows);
  free_storage(from.ids);
  free_storage(from.distances);
  free_storage(from.exact);
}

std::shared_ptr<void> settle_spares::take_pinned()
{
  std::lock_guard<std::mutex> const lock(_mutex);
  if (_pinned.empty()) { return nullptr; }
  auto buffer = std::move(_pinned.back());
  _pinned.pop_back();
  return buffer;
}

void settle_spares::give_pinned(std::shared_ptr<void>& buffer, std::size_t most_kept)
{
  if (!buffer) { return; }
  std::lock_guard<std::mutex> const lock(_mutex);
  if (_pinned.size() < most_kept) { _pinned.push_back(std::move(buffer)); }
}

std::shared_ptr<void> settle_spares::take_pinned(std::size_t bytes)
{
  if (auto buffer = take_pinned()) { return buffer; }
  void* raw = nullptr;
  if (cudaMallocHost(&raw, bytes) != cudaSuccess) {
    cudaGetLastError();
    return nullptr;
  }
  std::shared_ptr<void> buffer(raw, [live = &_host.pinned_live](void* p) {
    cudaFreeHost(p);
    --*live;
  });
  _host.pinned_each = bytes;
  raise_to(_host.pinned_peak, ++_host.pinned_live);
  return buffer;
}

std::shared_ptr<void> settle_spares::take_ahead(std::size_t bytes)
{
  if (auto const* v = std::getenv("SIRIUS_VSS_TEST_SETTLE_AHEAD_FAILS");
      v != nullptr && std::string_view{v} == "1") {
    return nullptr;
  }
  if (auto buffer = take_ahead()) { return buffer; }
  void* raw = nullptr;
  if (cudaMallocHost(&raw, bytes) != cudaSuccess) {
    cudaGetLastError();
    return nullptr;
  }
  _host.ahead_each = bytes;
  raise_to(_host.ahead_peak, ++_host.ahead_live);
  return std::shared_ptr<void>(raw, [live = &_host.ahead_live](void* p) {
    cudaFreeHost(p);
    --*live;
  });
}

std::shared_ptr<void> settle_spares::take_ahead()
{
  std::lock_guard<std::mutex> const lock(_mutex);
  if (_ahead.empty()) { return nullptr; }
  auto buffer = std::move(_ahead.back());
  _ahead.pop_back();
  return buffer;
}

void settle_spares::give_ahead(std::shared_ptr<void>& buffer, std::size_t most_kept)
{
  if (!buffer) { return; }
  std::lock_guard<std::mutex> const lock(_mutex);
  if (_ahead.size() < most_kept) { _ahead.push_back(std::move(buffer)); }
}

std::size_t settle_spares::clear()
{
  std::lock_guard<std::mutex> const lock(_mutex);
  auto const held = _logs.size();
  _logs.clear();
  _pinned.clear();
  _ahead.clear();
  _host.spares_bytes = 0;
  return held;
}

}  // namespace sirius::vss
