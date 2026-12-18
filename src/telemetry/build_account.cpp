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

#include "telemetry/build_account.hpp"

#include "log/logging.hpp"

#include <cstdlib>
#include <format>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <utility>

namespace sirius::telemetry::build_account {

bool enabled()
{
  static bool const on = [] {
    auto const* v = std::getenv("SIRIUS_VSS_BUILD_ACCOUNT");
    return v != nullptr && std::string_view{v} == "1";
  }();
  return on;
}

counters& get()
{
  static counters c;
  return c;
}

namespace {

std::string field(char const* name, counter const& c)
{
  return std::format(" {}={}/{}/{:.3f}",
                     name,
                     c.calls.load(std::memory_order_relaxed),
                     c.bytes.load(std::memory_order_relaxed),
                     static_cast<double>(c.ns.load(std::memory_order_relaxed)) * 1e-9);
}

}  // namespace

void tick(std::size_t pipeline_id, char const* event)
{
  if (!enabled()) { return; }
  static std::mutex mutex;
  static std::set<std::pair<std::string, std::size_t>> seen;
  static clock::time_point last{};
  auto const now = clock::now();
  {
    std::lock_guard<std::mutex> lock(mutex);
    bool const first = seen.emplace(event, pipeline_id).second;
    if (!first && now - last < std::chrono::seconds(10)) { return; }
    last = now;
  }
  auto const& c = get();
  // Counters are calls/bytes/seconds.
  SIRIUS_LOG_INFO("[build-account] event={} pipeline={}{}{}{}{}{}{}{}",
                  event,
                  pipeline_id,
                  field("scan_host_reserve", c.scan_host_reserve),
                  field("scan_read", c.scan_read),
                  field("scan_h2d", c.scan_h2d),
                  field("scan_decode", c.scan_decode),
                  field("restore_lock", c.restore_lock),
                  field("restore_disk", c.restore_from_disk),
                  field("restore_host", c.restore_from_host));
}

}  // namespace sirius::telemetry::build_account
