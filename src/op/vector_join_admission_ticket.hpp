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

// A task's place among the join's running tasks. The ticket counts in the operator's shared
// vector_join_admission and gives its place back when the task goes. The scheduler makes one for
// each task, execute() finds it on the task's input, and a k-NN block's settle trades its place
// through it.

#include "creator/task_creator.hpp"
#include "log/logging.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "vss/sirius_physical_vector_join_stream.hpp"

#include <exception>
#include <memory>
#include <mutex>
#include <utility>

namespace sirius::op {

/// A task's place under vector_join_admission: released, it makes room and asks the task creator
/// for this join's next tasks, as a streaming source does when data arrives (schedule() only
/// enqueues, so any thread may call it).
struct admission_ticket {
  explicit admission_ticket(std::shared_ptr<vector_join_admission> admission)
    : _admission(std::move(admission))
  {
  }
  admission_ticket(admission_ticket const&)            = delete;
  admission_ticket& operator=(admission_ticket const&) = delete;
  ~admission_ticket()
  {
    {
      std::lock_guard<std::mutex> lock(_admission->mutex);
      if (_claimed) { _admission->give_back(_admission->settling); }
      _admission->give_back(_settling ? _admission->settling : _admission->in_flight);
    }
    rearm();
  }

  [[nodiscard]] bool claimed() const
  {
    std::lock_guard<std::mutex> lock(_admission->mutex);
    return _claimed;
  }

  /// Holds the join's settle place, if it is free, while the task still holds its own.
  bool claim_settle()
  {
    std::lock_guard<std::mutex> lock(_admission->mutex);
    if (_settling || _claimed || _admission->settling != 0) { return false; }
    ++_admission->settling;
    _claimed = true;
    return true;
  }

  /// With the settle place claimed: gives the task's place up, and asks for the next task; or
  /// (@p settles false) gives the claim back.
  void end_claim(bool settles)
  {
    {
      std::lock_guard<std::mutex> lock(_admission->mutex);
      if (!_claimed) { return; }
      _claimed = false;
      if (!settles) {
        _admission->give_back(_admission->settling);
        return;
      }
      _admission->give_back(_admission->in_flight);
      _settling = true;
    }
    rearm();
  }

  /// A task retried after it took the settle place is counted as running again. It does not wait
  /// for a place: the engine has granted its reservation, which is what bounds the device.
  void rejoin()
  {
    std::lock_guard<std::mutex> lock(_admission->mutex);
    if (_claimed) {
      _admission->give_back(_admission->settling);
      _claimed = false;
    }
    if (!_settling) { return; }
    _admission->give_back(_admission->settling);
    ++_admission->in_flight;
    _settling = false;
  }

 private:
  void rearm() const
  {
    try {
      if (auto p = _admission->pipeline.lock()) {
        auto* creator = p->get_task_creator();
        auto head     = p->get_source();
        if (creator != nullptr && head) { creator->schedule(head.get()); }
      }
    } catch (std::exception const& e) {
      SIRIUS_LOG_WARN("[sirius_physical_vector_join_stream] re-arming after a task: {}", e.what());
    }
  }

  std::shared_ptr<vector_join_admission> _admission;
  bool _settling{false};
  bool _claimed{false};
};

/// The admission ticket a task input carries (every ticket is one), or null.
inline admission_ticket* ticket_of(std::shared_ptr<void> const& ticket)
{
  return static_cast<admission_ticket*>(ticket.get());
}

}  // namespace sirius::op
