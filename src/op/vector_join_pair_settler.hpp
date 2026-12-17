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
#include <vector>

namespace sirius::op {

/// Host rows a settle piece stages for the device: in pinned memory when it has room, so the
/// copies run at the link's speed, else in a vector.
class staging_rows {
 public:
  staging_rows(float* pinned, std::size_t capacity)
    : _pinned(pinned), _capacity(pinned != nullptr ? capacity : 0)
  {
  }
  void resize(std::size_t n)
  {
    _size = n;
    if (n > _capacity) { _fallback.resize(n); }
  }
  [[nodiscard]] float* data() { return _size > _capacity ? _fallback.data() : _pinned; }
  [[nodiscard]] std::size_t size() const { return _size; }

 private:
  float* _pinned;
  std::size_t _capacity;
  std::size_t _size{0};
  std::vector<float> _fallback;
};

}  // namespace sirius::op
