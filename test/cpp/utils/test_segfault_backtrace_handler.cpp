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

#include "util/segfault_backtrace.hpp"

#include <catch.hpp>
#include <utils/isolated_checkpoint_test.hpp>

#include <cstdint>
#include <cstdlib>
#include <string>

namespace {

void read_address(std::uintptr_t address) { (void)*reinterpret_cast<int const volatile*>(address); }

/// Crashes when this process is the child that run_test_child() started.
void crash_in_child()
{
  auto const* variant = std::getenv("SIRIUS_NATIVE_LEASE_UNAVAILABLE_VARIANT");
  if (variant == nullptr) { return; }
  // Catch2 put its own handler in place for the test case.
  sirius::util::install_segfault_backtrace_handler();
  std::string const crash{variant};
  if (crash == "read") { read_address(0x1238); }
  if (crash == "non-canonical") { read_address(std::uintptr_t{1} << 62); }
  if (crash == "abort") { std::abort(); }
}

}  // namespace

TEST_CASE("the crash report names the address that faulted", "[segfault_backtrace]")
{
  crash_in_child();
  auto const name = Catch::getResultCapture().getCurrentTestName();

  auto const read = sirius::test::run_test_child(name, "read");
  CAPTURE(read.output);
  CHECK(read.output.find("SIGSEGV") != std::string::npos);
  CHECK(read.output.find("Fault address: 0x1238\n") != std::string::npos);

  // The kernel gives no address for these.
  auto const aborted = sirius::test::run_test_child(name, "abort");
  CAPTURE(aborted.output);
  CHECK(aborted.output.find("SIGABRT") != std::string::npos);
  CHECK(aborted.output.find("Fault address") == std::string::npos);
#if defined(__x86_64__)
  auto const non_canonical = sirius::test::run_test_child(name, "non-canonical");
  CAPTURE(non_canonical.output);
  CHECK(non_canonical.output.find("SIGSEGV") != std::string::npos);
  CHECK(non_canonical.output.find("Fault address") == std::string::npos);
#endif
}
