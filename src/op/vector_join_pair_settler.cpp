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

#include "op/vector_join_pair_settler.hpp"

#include <chrono>
#include <system_error>
#include <utility>

namespace sirius::op {

settle_group_reads::settle_group_reads(vss::fp32_row_reader const& reader,
                                       staging_rows& first,
                                       std::shared_ptr<void> ahead,
                                       std::size_t ahead_floats,
                                       give_back back)
  : _reader(reader),
    _first(first),
    _ahead(std::move(ahead)),
    _back(std::move(back)),
    _ahead_rows(static_cast<float*>(_ahead.get()), ahead_floats)
{
}

settle_group_reads::~settle_group_reads()
{
  for (auto& read : _table) {
    if (read.valid()) { read.wait(); }
  }
  if (_ahead) { _back(std::move(_ahead)); }
}

settle_group_reads::group& settle_group_reads::remake(std::size_t i)
{
  if (_table[i].valid()) { _table[i].wait(); }
  _table[i] = {};
  auto& gr  = _groups[i];
  gr.plan.clear();
  gr.rows = i == 0 ? &_first : &_ahead_rows;
  return gr;
}

void settle_group_reads::forget(std::size_t i)
{
  if (_table[i].valid()) { _table[i].wait(); }
  _groups[i].rows = nullptr;
}

void settle_group_reads::read_table_ahead(std::size_t i)
{
  try {
    _table[i] = std::async(std::launch::async, [this, i] {
      auto& gr = _groups[i];
      return _reader.read_table(gr.plan, gr.rows->data());
    });
  } catch (std::system_error const&) {
    // No thread to be had: the group is read when its turn comes.
  }
}

double settle_group_reads::table_rows(std::size_t i, double& waited)
{
  auto& gr = _groups[i];
  if (!_table[i].valid()) { return _reader.read_table(gr.plan, gr.rows->data()); }
  auto const start   = std::chrono::steady_clock::now();
  auto const seconds = _table[i].get();
  waited += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  return seconds;
}

void off_walk_settler::make_buffers(std::size_t corpus_floats,
                                    std::size_t pairs,
                                    std::size_t probe_floats,
                                    rmm::cuda_stream_view on,
                                    rmm::device_async_resource_ref mr)
{
  if (_buffers) { return; }
  _buffers.emplace(corpus_floats, pairs, probe_floats, on, mr);
  on.sync();
  _stream.emplace();
}

void off_walk_settler::start(std::function<void()> settle)
{
  _running = true;
  _ticket  = _thread.start(std::move(settle));
}

bool off_walk_settler::wait()
{
  if (!_running) { return false; }
  _running = false;
  _thread.wait(_ticket);
  return true;
}

}  // namespace sirius::op
