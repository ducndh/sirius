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

#include <chrono>
#include <cstddef>
#include <functional>
#include <future>
#include <memory>
#include <string>
#include <vector>

namespace cucascade::memory {
class memory_reservation_manager;
class memory_space;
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
  /// Where a long wait reports itself.
  using warning_sink = std::function<void(std::string const&)>;

  /**
   * @brief Binds this thread, while alive, to @p stopped: a wait_request on it ends once
   *        @p stopped holds. A task executor binds the thread that runs a task to whether the
   *        task's query still runs, so that a failed statement's other tasks stop waiting too.
   */
  class stop_scope {
   public:
    /// An empty @p stopped leaves this thread bound to nothing while alive.
    explicit stop_scope(std::function<bool()> stopped) noexcept;
    ~stop_scope();
    /// What this thread is bound to, for a thread it starts to bind to as well; empty when unbound.
    [[nodiscard]] static std::function<bool()> bound();
    stop_scope(stop_scope const&)            = delete;
    stop_scope& operator=(stop_scope const&) = delete;

   private:
    std::function<bool()> _stopped;
    std::function<bool()> const* _previous;
  };

  memory_room() = default;
  /**
   * @param all Executors to ask for room; must outlive every use of this room.
   * @param warn_every How long a wait goes on before it reports itself, and how often after.
   * @param warn Where it reports; the engine log when empty.
   */
  explicit memory_room(executors const* all,
                       std::chrono::milliseconds warn_every = std::chrono::minutes{1},
                       warning_sink warn                    = {}) noexcept;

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
   * @brief The part of a reservation's wait that makes room: once those holding reservations in the
   *        space have had a moment to release them, one moment for the waits of a shortage, it asks
   *        the space's executor to move out the bytes missing, asks again when a request ended
   *        without the reservation fitting, and reports a wait that goes on.
   *
   * sirius::memory::reserve_host_memory() owns the wait and calls step() between its attempts. The
   * executor may serve a request after the wait has ended, so what the two share lives on its own;
   * once this object is gone such a request reserves nothing and ends at its next check.
   */
  class wait_request {
   public:
    /// @p space, @p manager and what @p room refers to must outlive this object.
    wait_request(memory_room const& room,
                 cucascade::memory::memory_reservation_manager& manager,
                 cucascade::memory::memory_space& space,
                 std::size_t bytes);
    ~wait_request();
    wait_request(wait_request const&)            = delete;
    wait_request& operator=(wait_request const&) = delete;

    /**
     * @brief Ask for room unless a request is under way, and take its answer if there is one.
     * @return The reservation when the executor made it; null to go on waiting.
     * @throws sirius::wait_stopped when this thread's stop_scope holds.
     */
    [[nodiscard]] std::unique_ptr<cucascade::memory::reservation> step();

    /// Whether the last answer said that nothing was moved, or there is nobody to ask. Until then
    /// a wait with no reservation outstanding may still get its bytes.
    [[nodiscard]] bool nothing_to_move() const noexcept { return _nothing_to_move; }

   private:
    struct shared_state;

    memory_room const& _room;
    cucascade::memory::memory_reservation_manager& _manager;
    cucascade::memory::memory_space& _space;
    std::size_t _bytes;
    downgrade_executor* _executor;
    bool _nothing_to_move;
    std::shared_ptr<shared_state> _asked;
    std::future<std::size_t> _answer;
    std::chrono::steady_clock::time_point _start;
    std::chrono::steady_clock::time_point _next_ask;
    std::chrono::steady_clock::time_point _next_warning;
  };

 private:
  executors const* _executors{nullptr};
  std::chrono::milliseconds _warn_every{std::chrono::minutes{1}};
  warning_sink _warn;
};

}  // namespace sirius::parallel
