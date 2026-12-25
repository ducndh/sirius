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

#include <cstddef>

namespace sirius::test {

/// While one lives, threads the calling thread starts fail with EAGAIN, as at the process's or the
/// container's thread limit, after the first @p started of them.
class scoped_thread_start_fault {
 public:
  explicit scoped_thread_start_fault(std::size_t started = 0);
  ~scoped_thread_start_fault();
  scoped_thread_start_fault(scoped_thread_start_fault const&)            = delete;
  scoped_thread_start_fault& operator=(scoped_thread_start_fault const&) = delete;

  /// Threads refused so far.
  [[nodiscard]] std::size_t refused() const;
};

}  // namespace sirius::test
