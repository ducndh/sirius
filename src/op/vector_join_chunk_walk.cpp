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

#include "op/vector_join_chunk_walk.hpp"

#include "log/logging.hpp"

#include <exception>
#include <utility>

namespace sirius::op {

void chunk_walk::stage_on_own_stream()
{
  _staging_stream.emplace();
  _stage_on = ::cuda::stream_ref{_staging_stream->value()};
}

void chunk_walk::synchronize_staging() const
{
  if (_staging_stream) { _staging_stream->synchronize(); }
}

void chunk_walk::prefetch(staged_vector_chunk chunk)
{
  _prefetched        = std::move(chunk);
  _prefetched_ticket = 0;
}

bool chunk_walk::prefetch(deferred_vector_chunk next)
{
  _prefetched        = std::move(next.chunk);
  _prefetched_ticket = next.fill ? _read_ahead.start(std::move(next.fill)) : 0;
  return _prefetched_ticket != 0;
}

bool chunk_walk::prefetch_queued()
{
  if (_ahead.empty()) { return false; }
  _prefetched        = std::move(_ahead.front().chunk);
  _prefetched_ticket = _ahead.front().ticket;
  _ahead.pop_front();
  return true;
}

staged_vector_chunk chunk_walk::take_prefetched()
{
  _read_ahead.wait(std::exchange(_prefetched_ticket, 0));
  return std::move(_prefetched);
}

bool chunk_walk::queue(deferred_vector_chunk next, std::size_t j, bool of_following)
{
  auto const ticket = next.fill ? _read_ahead.start(std::move(next.fill)) : 0;
  _ahead.push_back({std::move(next.chunk), ticket, j});
  if (of_following) { ++_carried; }
  return ticket != 0;
}

std::size_t chunk_walk::start_pass_from_queue(std::vector<std::size_t> const& chunks)
{
  bool carried_ok = _carried > 0 && _carried == _ahead.size() && _carried <= chunks.size();
  for (std::size_t i = 0; carried_ok && i < _carried; ++i) {
    carried_ok = _ahead[i].j == chunks[i];
  }
  if (!carried_ok) { return 0; }
  auto const carried = std::exchange(_carried, 0);
  prefetch_queued();
  return carried;
}

void chunk_walk::wait_for_queued()
{
  try {
    _read_ahead.wait();
  } catch (std::exception const& e) {
    if (_carried == 0) { throw; }
    SIRIUS_LOG_WARN(
      "[sirius_physical_vector_join_stream] a corpus chunk read ahead for the next sweep and "
      "not used failed: {}",
      e.what());
  }
}

void chunk_walk::drop_queued()
{
  _ahead.clear();
  _carried = 0;
}

}  // namespace sirius::op
