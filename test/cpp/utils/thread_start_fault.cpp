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
#include "utils/thread_start_fault.hpp"

#include <dlfcn.h>
#include <pthread.h>

#include <cerrno>
#include <cstddef>

namespace {

struct thread_fault {
  bool armed          = false;
  std::size_t allowed = 0;
  std::size_t refused = 0;
};
thread_local thread_fault fault;

}  // namespace

/// Takes the place of the C library's for the whole test process, std::thread's starts included.
extern "C" int pthread_create(pthread_t* thread,
                              pthread_attr_t const* attributes,
                              void* (*body)(void*),
                              void* argument)
{
  using create           = int (*)(pthread_t*, pthread_attr_t const*, void* (*)(void*), void*);
  static auto const next = reinterpret_cast<create>(::dlsym(RTLD_NEXT, "pthread_create"));
  if (fault.armed) {
    if (fault.allowed == 0) {
      ++fault.refused;
      return EAGAIN;
    }
    --fault.allowed;
  }
  return next(thread, attributes, body, argument);
}

namespace sirius::test {

scoped_thread_start_fault::scoped_thread_start_fault(std::size_t started)
{
  fault = {true, started, 0};
}

scoped_thread_start_fault::~scoped_thread_start_fault() { fault = {}; }

std::size_t scoped_thread_start_fault::refused() const { return fault.refused; }

}  // namespace sirius::test
