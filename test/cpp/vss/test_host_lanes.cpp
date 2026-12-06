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

#include "vss/host_lanes.hpp"

#include <catch.hpp>
#include <sched.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <new>
#include <stdexcept>
#include <thread>
#include <vector>

using sirius::vss::run_lanes;
using sirius::vss::usable_cpus;

TEST_CASE("usable CPUs follow the affinity mask, not the machine's count",
          "[vss][vector_join][host_lanes]")
{
  auto const cpus = usable_cpus();
  CHECK(cpus >= 1);
  CHECK(cpus <= std::max(1u, std::thread::hardware_concurrency()));
  cpu_set_t set;
  CPU_ZERO(&set);
  REQUIRE(sched_getaffinity(0, sizeof(set), &set) == 0);
  CHECK(cpus <= static_cast<std::size_t>(CPU_COUNT(&set)));
}

TEST_CASE("a lane's exception reaches the calling thread after every lane has ended",
          "[vss][vector_join][host_lanes]")
{
  constexpr std::size_t lanes = 8;
  std::vector<std::atomic<int>> ran(lanes);
  run_lanes(lanes, [&](std::size_t lane) { ++ran[lane]; });
  for (auto const& r : ran) {
    CHECK(r == 1);
  }

  for (std::size_t failing : {std::size_t{0}, std::size_t{5}}) {
    INFO("failing lane " << failing);
    std::atomic<int> finished{0};
    auto const body = [&](std::size_t lane) {
      if (lane == failing) { throw std::bad_alloc(); }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      ++finished;
    };
    CHECK_THROWS_AS(run_lanes(lanes, body), std::bad_alloc);
    CHECK(finished == static_cast<int>(lanes) - 1);
  }

  std::atomic<int> calls{0};
  CHECK_THROWS_AS(run_lanes(lanes,
                            [&](std::size_t) {
                              ++calls;
                              throw std::runtime_error("every lane");
                            }),
                  std::runtime_error);
  CHECK(calls == static_cast<int>(lanes));
  CHECK_NOTHROW(run_lanes(0, [](std::size_t) { throw std::runtime_error("no lane runs"); }));
}
