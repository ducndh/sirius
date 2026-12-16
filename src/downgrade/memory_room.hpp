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

#include <cucascade/memory/common.hpp>
#include <cucascade/memory/memory_reservation.hpp>

#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

namespace cucascade::memory {
class memory_reservation_manager;
class memory_space;
struct reservation_request_strategy;
}  // namespace cucascade::memory

namespace sirius::parallel {

class downgrade_executor;

/**
 * @brief Room for a reservation that does not fit.
 *
 * Nothing but a space's downgrade executor moves what fills the space: a reservation request does
 * not, and a wait for memory nobody frees never ends. So a request that does not fit asks that
 * executor to move data out until it fits, the way the pipeline executor does for a task's
 * reservation. A default-constructed room has no executors and asks nobody.
 */
class memory_room {
 public:
  using executors = std::vector<std::unique_ptr<downgrade_executor>>;

  memory_room() = default;
  /// @p all must outlive every use of this room.
  explicit memory_room(executors const* all) noexcept : _executors(all) {}

  /// The executor of @p space; null when it has none.
  [[nodiscard]] downgrade_executor* executor_for(cucascade::memory::memory_space_id space) const;

  /**
   * @brief Ask the executor of @p space to move data out until @p done holds.
   * @return Whether @p done holds; false at once when the space has no executor.
   */
  bool make_room(cucascade::memory::memory_space& space, std::function<bool()> const& done) const;

  /**
   * @brief Reserve @p bytes in @p space, asking its executor for room when they do not fit.
   * @return Null if they still do not fit once it has nothing more it may move.
   */
  [[nodiscard]] std::unique_ptr<cucascade::memory::reservation> try_reserve(
    cucascade::memory::memory_space& space, std::size_t bytes) const;

  /**
   * @brief Reserve @p bytes in a space @p request names. When none has them free, ask the
   *        executor of its first candidate for room, then wait for a release.
   * @return Null only when every candidate shut down.
   */
  [[nodiscard]] std::unique_ptr<cucascade::memory::reservation> reserve(
    cucascade::memory::memory_reservation_manager& manager,
    cucascade::memory::reservation_request_strategy const& request,
    std::size_t bytes) const;

 private:
  executors const* _executors{nullptr};
};

}  // namespace sirius::parallel
