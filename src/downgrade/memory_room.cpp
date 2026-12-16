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

#include "downgrade/memory_room.hpp"

#include "downgrade/downgrade_executor.hpp"

#include <cucascade/memory/memory_reservation_manager.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <atomic>
#include <mutex>

namespace sirius::parallel {

downgrade_executor* memory_room::executor_for(cucascade::memory::memory_space_id space) const
{
  if (_executors == nullptr) { return nullptr; }
  for (auto const& executor : *_executors) {
    if (executor->get_space_id() == space) { return executor.get(); }
  }
  return nullptr;
}

bool memory_room::make_room(cucascade::memory::memory_space& space,
                            std::function<bool()> const& done) const
{
  if (done()) { return true; }
  auto* executor = executor_for(space.get_id());
  if (executor == nullptr) { return false; }
  std::atomic<bool> met{false};
  executor
    ->request_downgrade([&]() {
      if (!met.load()) { met.store(done()); }
      return met.load();
    })
    .get();
  return met.load();
}

std::unique_ptr<cucascade::memory::reservation> memory_room::try_reserve(
  cucascade::memory::memory_space& space, std::size_t bytes) const
{
  std::unique_ptr<cucascade::memory::reservation> got;
  std::mutex m;
  make_room(space, [&]() {
    std::lock_guard<std::mutex> const lock(m);
    if (!got) {
      auto r = space.make_reservation_or_null(bytes);
      if (r && r->size() >= bytes) { got = std::move(r); }
    }
    return got != nullptr;
  });
  return got;
}

std::unique_ptr<cucascade::memory::reservation> memory_room::reserve(
  cucascade::memory::memory_reservation_manager& manager,
  cucascade::memory::reservation_request_strategy const& request,
  std::size_t bytes) const
{
  auto const candidates = request.get_candidates(manager);
  for (auto* space : candidates) {
    if (space == nullptr) { continue; }
    if (auto res = space->make_reservation_or_null(bytes)) { return res; }
  }
  if (!candidates.empty() && candidates.front() != nullptr) {
    if (auto res = try_reserve(*candidates.front(), bytes)) { return res; }
  }
  return manager.request_reservation(request, bytes);
}

}  // namespace sirius::parallel
