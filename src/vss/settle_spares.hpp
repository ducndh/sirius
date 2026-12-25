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

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace sirius::vss {

/// Host memory outside any pool the half tier's logs and settles held in one join, for the line
/// the join prints at its end.
struct half_host_bytes {
  std::atomic<std::size_t> log_largest{0};
  std::atomic<std::size_t> spares_bytes{0};
  std::atomic<std::size_t> spares_peak{0};
  std::atomic<std::size_t> spares_peak_count{0};
  std::atomic<std::size_t> settle_live{0};
  std::atomic<std::size_t> settle_peak{0};
  /// The arrays of a value a corpus row the join keeps from its cluster index on.
  std::atomic<std::size_t> corpus_rows{0};
  std::atomic<std::size_t> pinned_live{0};
  std::atomic<std::size_t> pinned_peak{0};
  std::atomic<std::size_t> pinned_each{0};
  std::atomic<std::size_t> ahead_live{0};
  std::atomic<std::size_t> ahead_peak{0};
  std::atomic<std::size_t> ahead_each{0};
};

/// Empties @p v and frees its storage; assigning {} to a vector keeps its capacity.
template <typename T>
void free_storage(std::vector<T>& v)
{
  std::vector<T>().swap(v);
}

/// Raises @p most to @p value when it is below it.
void raise_to(std::atomic<std::size_t>& most, std::size_t value);

/// What one step of a settle holds in vectors of its own, counted in half_host_bytes until it ends.
class settle_host_bytes {
 public:
  explicit settle_host_bytes(half_host_bytes& host) : _host(host) {}
  settle_host_bytes(settle_host_bytes const&)            = delete;
  settle_host_bytes& operator=(settle_host_bytes const&) = delete;
  ~settle_host_bytes() { _host.settle_live -= _held; }

  /// Holds @p bytes from now on, in place of what it held.
  void hold(std::size_t bytes)
  {
    _host.settle_live -= std::exchange(_held, bytes);
    raise_to(_host.settle_peak, _host.settle_live += bytes);
  }

 private:
  half_host_bytes& _host;
  std::size_t _held{0};
};

/// The bytes the capacities of @p vectors hold.
template <typename... T>
std::size_t capacity_bytes(std::vector<T> const&... vectors)
{
  return (std::size_t{0} + ... + (vectors.capacity() * sizeof(T)));
}

/// The four arrays of a contender log, by reference.
struct log_vectors {
  std::vector<std::int32_t>& rows;
  std::vector<std::int64_t>& ids;
  std::vector<float>& distances;
  std::vector<std::uint8_t>& exact;
  /// The bytes their capacities hold.
  [[nodiscard]] std::size_t bytes() const;
};

/// What one join keeps from finished blocks for later ones, under one lock: emptied contender
/// logs with their capacity (a log reaches gigabytes, and growing a new one costs more than
/// copying its pairs from the device), the pinned buffers a settle stages its rows in, and those it
/// reads its next group of rows into.
class settle_spares {
 public:
  explicit settle_spares(half_host_bytes& host) : _host(host) {}

  /// Swaps a spare log's arrays into @p into, if one is kept.
  void take_log(log_vectors into);
  /// Keeps the emptied arrays of @p from for a later block unless @p oversized or @p most_kept
  /// are kept already; @p from's arrays are empty, without capacity, after either.
  void give_log(log_vectors from, std::size_t most_kept, bool oversized);
  /// A kept pinned staging buffer, or null.
  [[nodiscard]] std::shared_ptr<void> take_pinned();
  /// Keeps @p buffer unless @p most_kept are kept already.
  void give_pinned(std::shared_ptr<void>& buffer, std::size_t most_kept);
  /// A kept pinned staging buffer, else a new one of @p bytes, else null (no pinned memory to be
  /// had). A new one is counted in the host bytes' pinned_* while it lives.
  [[nodiscard]] std::shared_ptr<void> take_pinned(std::size_t bytes);
  /// A kept buffer a settle reads ahead into, or null.
  [[nodiscard]] std::shared_ptr<void> take_ahead();
  /// A kept buffer a settle reads ahead into, else a new pinned one of @p bytes, else null; counted
  /// in the host bytes' ahead_* while it lives. SIRIUS_VSS_TEST_SETTLE_AHEAD_FAILS=1 (tests): null,
  /// as when no pinned memory is to be had.
  [[nodiscard]] std::shared_ptr<void> take_ahead(std::size_t bytes);
  /// Keeps @p buffer unless @p most_kept are kept already.
  void give_ahead(std::shared_ptr<void>& buffer, std::size_t most_kept);
  /// Frees everything kept; returns how many logs were kept.
  std::size_t clear();

 private:
  struct log_storage {
    std::vector<std::int32_t> rows;
    std::vector<std::int64_t> ids;
    std::vector<float> distances;
    std::vector<std::uint8_t> exact;
  };
  half_host_bytes& _host;
  std::mutex _mutex;
  std::vector<log_storage> _logs;
  std::vector<std::shared_ptr<void>> _pinned;
  std::vector<std::shared_ptr<void>> _ahead;
};

}  // namespace sirius::vss
