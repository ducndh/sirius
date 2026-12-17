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

#include "vss/sirius_physical_vector_join_stream.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <vector>

namespace sirius::op {

constexpr std::int64_t kHostBlockPairs = std::int64_t{1} << 22;
constexpr std::size_t kHostBlockBytes =
  static_cast<std::size_t>(kHostBlockPairs) *
  (sizeof(std::int32_t) + sizeof(std::int64_t) + sizeof(float));

/// One block of pairs on the host: rows, ids and codes side by side, each with room for
/// kHostBlockPairs. Pinned, because a copy to pageable memory runs at a fraction of the link's
/// rate (2.3 GB/s against about 25 GB/s, RTX A5000).
struct host_pair_block {
  std::byte* mem = nullptr;
  std::int64_t n = 0;
  [[nodiscard]] std::int32_t* rows() const { return reinterpret_cast<std::int32_t*>(mem); }
  [[nodiscard]] std::int64_t* ids() const
  {
    return reinterpret_cast<std::int64_t*>(mem + static_cast<std::size_t>(kHostBlockPairs) * 4);
  }
  [[nodiscard]] float* codes() const
  {
    return reinterpret_cast<float*>(mem + static_cast<std::size_t>(kHostBlockPairs) * 12);
  }
};

/// A task's pairs on the host, in arrival order. Its blocks go back to the operator however the
/// task ends.
class host_pair_queue {
 public:
  explicit host_pair_queue(host_pair_block_pool& pool) : _pool(pool) {}
  ~host_pair_queue()
  {
    while (!_held.empty()) {
      drop_front();
    }
    give_back_spare();
  }
  host_pair_queue(host_pair_queue const&)            = delete;
  host_pair_queue& operator=(host_pair_queue const&) = delete;

  [[nodiscard]] bool empty() const { return _held.empty(); }
  [[nodiscard]] host_pair_block const& front() const { return _held.front(); }
  /// Blocks with room for @p pairs more, all of it or none: false when the budget would not cover
  /// them. Taken before any copy is queued, so a failed pin leaves no copy in flight to a block.
  [[nodiscard]] bool reserve(std::int64_t pairs, std::size_t budget_bytes)
  {
    auto room = (_held.empty() ? std::int64_t{0} : kHostBlockPairs - _held.back().n) +
                static_cast<std::int64_t>(_spare.size()) * kHostBlockPairs;
    while (room < pairs) {
      auto* block = static_cast<std::byte*>(_pool.take(budget_bytes));
      if (block == nullptr) {
        give_back_spare();
        return false;
      }
      _spare.push_back(block);
      room += kHostBlockPairs;
    }
    return true;
  }
  /// The block the next pair goes in, from those reserved.
  [[nodiscard]] host_pair_block& tail()
  {
    if (_held.empty() || _held.back().n == kHostBlockPairs) {
      _held.push_back(host_pair_block{_spare.back(), 0});
      _spare.pop_back();
    }
    return _held.back();
  }
  void drop_front()
  {
    _pool.give_back(_held.front().mem);
    _held.pop_front();
  }

 private:
  void give_back_spare()
  {
    for (auto* block : _spare) {
      _pool.give_back(block);
    }
    _spare.clear();
  }

  host_pair_block_pool& _pool;
  std::deque<host_pair_block> _held;
  std::vector<std::byte*> _spare;
};

}  // namespace sirius::op
