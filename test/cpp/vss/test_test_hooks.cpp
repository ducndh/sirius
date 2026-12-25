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

#include "util/env_guard.hpp"
#include "vss/test_hooks.hpp"

#include <catch.hpp>

#include <optional>
#include <set>
#include <string>

namespace hooks = sirius::vss::hooks;
using sirius::util::env_guard;

TEST_CASE("a test hook reads as unset unless the process runs with test options",
          "[vss][vector_join]")
{
  for (auto const& hook : hooks::all) {
    INFO(hook.name());
    env_guard const set{hook.name(), "1"};
    {
      env_guard const on{"SIRIUS_ENABLE_TEST_OPTIONS", "1"};
      REQUIRE(hook.value() != nullptr);
      CHECK(std::string{hook.value()} == "1");
      CHECK(hook.is("1"));
      CHECK_FALSE(hook.is("0"));
    }
    for (std::optional<std::string> const& off : {std::optional<std::string>{},
                                                  std::optional<std::string>{"0"},
                                                  std::optional<std::string>{"true"}}) {
      env_guard const options{"SIRIUS_ENABLE_TEST_OPTIONS", off};
      CHECK(hook.value() == nullptr);
      CHECK_FALSE(hook.is("1"));
    }
  }
}

TEST_CASE("a test hook set to the empty string counts as unset, and each has its own variable",
          "[vss][vector_join]")
{
  env_guard const on{"SIRIUS_ENABLE_TEST_OPTIONS", "1"};
  std::set<std::string> names;
  for (auto const& hook : hooks::all) {
    INFO(hook.name());
    CHECK(names.insert(hook.name()).second);
    env_guard const empty{hook.name(), ""};
    CHECK(hook.value() == nullptr);
    CHECK_FALSE(hook.is(""));
  }
}
