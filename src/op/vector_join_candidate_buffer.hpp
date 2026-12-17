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

#include "vss/bound_gemm.hpp"
#include "vss/cluster_lists.hpp"
#include "vss/sirius_physical_vector_join_stream.hpp"

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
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

/// A walk's candidate buffer: the pairs the bounded filter kernels append on the device, and the
/// pairs moved from it to pinned host blocks, with the codes that bound what is still kept of
/// them. It keeps the device's count of appended pairs and @ref pending, the pairs the walk has
/// taken in, in step: rollback() sets the count back to pending, clear() empties both. When room
/// is made and how, what a flush keeps and how the trims bound the pairs are the walk's.
struct candidate_buffer {
  explicit candidate_buffer(host_pair_block_pool& pool) : host_pairs(pool) {}

  std::optional<vss::bound_candidates> candidates;
  std::int64_t pending{0};
  /// One float a probe row for the trims' bounds and limits (the walk's gap_trim(), hold_trim()).
  std::optional<rmm::device_uvector<float>> gap_limit;
  /// Moved pairs back in the buffer: already counted as passed.
  std::int64_t pairs_back{0};
  host_pair_queue host_pairs;
  /// Each probe row's k smallest codes among the pairs moved to the host.
  std::optional<rmm::device_uvector<float>> moved_codes;

  /// A buffer of @p capacity pairs in place of the one held, which goes first.
  void remake(std::int64_t capacity,
              rmm::cuda_stream_view stream,
              rmm::device_async_resource_ref mr);
  /// The pairs the kernels appended, those past capacity() included (waits for the kernels).
  [[nodiscard]] std::int64_t read_count(rmm::cuda_stream_view stream) const;
  /// The device's count set back to pending: what was appended past it is dropped.
  void rollback(rmm::cuda_stream_view stream);
  /// No pair pending, on the device either.
  void clear(rmm::cuda_stream_view stream);
  /// Copies the pending pairs into the host blocks reserved for them (host_pair_queue::reserve()),
  /// waits for the copies and empties the buffer. Returns the pairs moved.
  std::int64_t move_pending_to_host(rmm::cuda_stream_view stream);
  /// Copies @p n pairs of @p block from pair @p at into the buffer from pair @p to on, and waits
  /// for the copies.
  void copy_from_host(host_pair_block const& block,
                      std::int64_t at,
                      std::int64_t n,
                      std::int64_t to,
                      rmm::cuda_stream_view stream);
  /// The buffer's first @p n pairs, copied back from the host, are pending and counted as passed.
  void hold_back(std::int64_t n, rmm::cuda_stream_view stream);

  // The trims of the pending pairs by their codes, for the @p n_rows probe rows of a top-k join at
  // @p k. @p terms are the codes' bound terms (probe_codes::terms()).

  /// Each row's B_r into gap_limit: the smallest of @p bound, its @p k-th distance in
  /// @p acc_distances and the bound the pending pairs' codes give with those accumulated.
  void bound_from_codes(float const* acc_distances,
                        std::int64_t n_rows,
                        std::int64_t k,
                        float const* bound,
                        vss::code_bound_terms const& terms,
                        rmm::cuda_stream_view stream,
                        rmm::device_async_resource_ref mr);
  /// Merges the pending pairs' codes into moved_codes, each row's k smallest of all moved, and
  /// lowers @p bound to the bound they give.
  void merge_moved_codes(std::int64_t n_rows,
                         std::int64_t k,
                         float* bound,
                         vss::code_bound_terms const& terms,
                         rmm::cuda_stream_view stream,
                         rmm::device_async_resource_ref mr);
  /// Keeps the pending pairs whose code is within their row's @p limit, compacted to the front,
  /// counting what it trims into @p stats when given.
  void keep_within(float const* limit,
                   std::int64_t n_rows,
                   std::int64_t k,
                   vss::gap_rescore_stats* stats,
                   rmm::cuda_stream_view stream,
                   rmm::device_async_resource_ref mr);
};

}  // namespace sirius::op
