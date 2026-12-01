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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace sirius::op::scan {

class scan_info;
class sirius_gpu_scan_operator;

/**
 * @brief Fresh splits of a scan whose rows a later operator reads itself, when it needs them and
 * as often as it needs them, instead of the scan's pipeline reading every row up front for that
 * operator to keep until then.
 *
 * The scan still runs as the source of its pipeline, so the scan manager prepares and certifies
 * its splits and holds the table's checkpoint key to the query's end, as for any scan. A task of
 * that pipeline records a split it may defer here instead of reading it (see
 * sirius_gpu_scan_operator::defer_fresh_splits()); a split it may not defer is read and passed on
 * as usual. The reader then decodes a recorded split through the scan's own execute()
 * (sirius_gpu_scan_operator::read_deferred()).
 */
class deferred_splits {
 public:
  struct split {
    std::shared_ptr<scan_info> info;
    /// Rows the split decodes to, from the table's row-group metadata.
    std::size_t rows{0};
    /// The scan's own estimate of the device memory one decode of the split takes.
    std::size_t working_set_bytes{0};
    /// The lowest table row of the split; splits are ordered by it. A split's row groups need not
    /// be one run of the table: it decodes them in the order of @c row_groups.
    std::uint64_t first_row{0};
    /// Each row group's first table row and row count, in the order the split decodes them.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> row_groups;
    /// Reads of one split are serialized; a split's read state belongs to one read at a time.
    std::shared_ptr<std::mutex> read_lock = std::make_shared<std::mutex>();
  };

  /// Records @p s once: a task the engine runs again for the same split records it again.
  void add(split s)
  {
    std::lock_guard<std::mutex> lg(_mutex);
    if (std::any_of(_splits.begin(), _splits.end(), [&](split const& t) {
          return t.info == s.info;
        })) {
      return;
    }
    _splits.push_back(std::move(s));
  }

  /// The recorded splits in table order. Complete once the scan's pipeline has finished.
  [[nodiscard]] std::vector<split> sorted() const
  {
    std::lock_guard<std::mutex> lg(_mutex);
    auto out = _splits;
    std::sort(out.begin(), out.end(), [](split const& a, split const& b) {
      return a.first_row < b.first_row;
    });
    return out;
  }

  void bind(sirius_gpu_scan_operator* scan) noexcept { _scan = scan; }
  [[nodiscard]] sirius_gpu_scan_operator* scan() const noexcept { return _scan; }

 private:
  mutable std::mutex _mutex;
  std::vector<split> _splits;
  sirius_gpu_scan_operator* _scan{nullptr};
};

}  // namespace sirius::op::scan
