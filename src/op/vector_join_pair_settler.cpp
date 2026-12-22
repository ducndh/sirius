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

#include "vss/host_lanes.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <exception>
#include <system_error>
#include <utility>

namespace sirius::op {

namespace {

/// Places of the cache's index for an id: a multiplicative hash, for ids that come in runs.
std::size_t index_of(std::int64_t id, std::size_t mask)
{
  return static_cast<std::size_t>((static_cast<std::uint64_t>(id) * 0x9E3779B97F4A7C15ull) >> 17) &
         mask;
}

constexpr std::size_t kIndexLeastPlaces = 1024;
// The index's two arrays, 12 bytes a place: at most 4 places a row (a power of two at least twice
// the rows), and 1.5 times that while it grows; kIndexLeastPlaces at the least.
constexpr std::size_t kIndexBytesPerRow = 12 * 4 * 3 / 2;
constexpr std::size_t kIndexLeast       = 12 * kIndexLeastPlaces * 3 / 2;

}  // namespace

settle_row_cache::settle_row_cache(cucascade::memory::fixed_size_host_memory_resource* pool,
                                   std::size_t dim,
                                   std::size_t cap_bytes,
                                   std::unique_ptr<cucascade::memory::reservation> room,
                                   grow_room grow,
                                   std::atomic<std::size_t>* live)
  : _pool(pool), _dim(dim), _grow(std::move(grow)), _live(live), _room(std::move(room))
{
  if (_pool == nullptr || dim == 0) { return; }
  _cap_bytes      = cap_bytes;
  _rows_per_block = _pool->get_block_size() / (dim * sizeof(float));
  if (_rows_per_block == 0) { return; }
  // Whole blocks: the last may be part empty.
  if (_cap_bytes > index_bytes(0) + _pool->get_block_size()) {
    _max_rows =
      (_cap_bytes - index_bytes(0) - _pool->get_block_size()) / (row_bytes() + kIndexBytesPerRow);
  }
  count();
}

settle_row_cache::~settle_row_cache()
{
  if (_live != nullptr) { _live->fetch_sub(_counted); }
}

std::size_t settle_row_cache::row_bytes() const
{
  return _pool->get_block_size() / _rows_per_block;
}

std::size_t settle_row_cache::index_bytes(std::size_t rows)
{
  return kIndexLeast + kIndexBytesPerRow * rows;
}

void settle_row_cache::count()
{
  if (_live == nullptr) { return; }
  auto const now = _room != nullptr ? _room->size() : bytes_held();
  _live->fetch_add(now);
  _live->fetch_sub(_counted);
  _counted = now;
}

float* settle_row_cache::slot(std::size_t s) const
{
  return _blocks[s / _rows_per_block] + (s % _rows_per_block) * _dim;
}

float const* settle_row_cache::find(std::int64_t id) const
{
  if (_rows == 0 || id < 0) { return nullptr; }
  auto const mask = _keys.size() - 1;
  for (auto i = index_of(id, mask);; i = (i + 1) & mask) {
    if (_keys[i] == id) { return slot(_slots[i]); }
    if (_keys[i] < 0) { return nullptr; }
  }
}

void settle_row_cache::grow_index()
{
  auto const size = std::max<std::size_t>(kIndexLeastPlaces, _keys.size() * 2);
  std::vector<std::int64_t> keys(size, -1);
  std::vector<std::uint32_t> slots(size);
  auto const mask = size - 1;
  for (std::size_t j = 0; j < _keys.size(); ++j) {
    if (_keys[j] < 0) { continue; }
    auto i = index_of(_keys[j], mask);
    while (keys[i] >= 0) {
      i = (i + 1) & mask;
    }
    keys[i]  = _keys[j];
    slots[i] = _slots[j];
  }
  _keys.swap(keys);
  _slots.swap(slots);
}

std::size_t settle_row_cache::room_rows() const
{
  if (_full || _rows >= _max_rows) { return 0; }
  return _max_rows - _rows;
}

std::size_t settle_row_cache::bytes_held() const
{
  return _pool != nullptr ? _blocks.size() * _pool->get_block_size() : 0;
}

float const* settle_row_cache::keep(std::int64_t id, float const* row)
{
  bool fresh       = false;
  auto* const kept = claim(id, fresh);
  if (fresh) { std::memcpy(kept, row, _dim * sizeof(float)); }
  return kept;
}

void settle_row_cache::keep_rows(std::int64_t const* ids,
                                 float const* rows,
                                 std::size_t n,
                                 float const** kept)
{
  // Sized first: a claimed row is in the index, so it must be copied once claimed.
  std::vector<float const*> from;
  std::vector<float*> to;
  from.reserve(n);
  to.reserve(n);
  for (std::size_t r = 0; r < n; ++r) {
    bool fresh = false;
    auto* const at = claim(ids[r], fresh);
    kept[r]        = at;
    if (fresh) {
      from.push_back(rows + r * _dim);
      to.push_back(at);
    }
  }
  copy_rows_to(from, to, _dim);
}

float* settle_row_cache::claim(std::int64_t id, bool& fresh)
{
  fresh = false;
  if (id < 0) { return nullptr; }
  if (auto const* kept = find(id)) { return const_cast<float*>(kept); }
  if (room_rows() == 0) { return nullptr; }
  if (_rows == _blocks.size() * _rows_per_block) {
    // Blocks a few at a time, so the reservation grows only as rows come.
    constexpr std::size_t kBlocksAtOnce = 64;
    auto const block_size               = _pool->get_block_size();
    auto const want_blocks              = (_max_rows + _rows_per_block - 1) / _rows_per_block;
    auto take                           = std::min(kBlocksAtOnce, want_blocks - _blocks.size());
    if (_room != nullptr) {
      auto const need_for = [&](std::size_t t) {
        auto const blocks = _blocks.size() + t;
        return blocks * block_size + index_bytes(std::min(blocks * _rows_per_block, _max_rows));
      };
      auto const need = need_for(take);
      if (need > _room->size()) {
        auto const step = std::max(need - _room->size(), _cap_bytes / 16);
        auto const grow =
          std::min(step, _cap_bytes > _room->size() ? _cap_bytes - _room->size() : 0);
        if (grow < need - _room->size() || !_grow || !_grow(*_room, grow)) {
          // Refused: the cache ends with the blocks its reservation already holds.
          while (take > 0 && need_for(take) > _room->size()) {
            --take;
          }
          if (take == 0) {
            _full = true;
            return nullptr;
          }
          _max_rows = std::min(_max_rows, (_blocks.size() + take) * _rows_per_block);
        }
        count();
      }
    }
    try {
      auto allocation = _pool->allocate_multiple_blocks(take * block_size, _room.get());
      for (std::size_t b = 0; b < allocation->size(); ++b) {
        _blocks.push_back(reinterpret_cast<float*>(allocation->at(b).data()));
      }
      _allocations.push_back(std::move(allocation));
      count();
    } catch (std::exception const&) {
      // The pool is short: the rows already kept stay, no more are.
      _full = true;
      return nullptr;
    }
  }
  if ((_rows + 1) * 2 > _keys.size()) { grow_index(); }
  auto const mask = _keys.size() - 1;
  auto i          = index_of(id, mask);
  while (_keys[i] >= 0) {
    i = (i + 1) & mask;
  }
  _keys[i]  = id;
  _slots[i] = static_cast<std::uint32_t>(_rows);
  auto* const kept = slot(_rows);
  ++_rows;
  fresh = true;
  return kept;
}

namespace {

/// Runs @p copy(first, last) over [0, @p n) rows of @p row_bytes bytes each, on up to 8 threads.
template <typename Copy>
void copy_in_lanes(std::size_t n, std::size_t row_bytes, Copy const& copy)
{
  // As block_host_rows::gather(): one thread copies a few GB/s of scattered rows, and below a
  // few MB each the threads cost more than they copy.
  constexpr std::size_t kThreads        = 8;
  constexpr std::size_t kBytesPerThread = std::size_t{4} << 20;
  auto const lanes = std::min(kThreads, std::max<std::size_t>(1, n * row_bytes / kBytesPerThread));
  if (lanes < 2) {
    copy(std::size_t{0}, n);
    return;
  }
  vss::run_lanes(lanes, [&](std::size_t t) { copy(n * t / lanes, n * (t + 1) / lanes); });
}

}  // namespace

void copy_rows(std::vector<float const*> const& from, std::size_t row_floats, float* to)
{
  auto const row_bytes = row_floats * sizeof(float);
  copy_in_lanes(from.size(), row_bytes, [&](std::size_t first, std::size_t last) {
    for (auto r = first; r < last; ++r) {
      if (from[r] != nullptr) { std::memcpy(to + r * row_floats, from[r], row_bytes); }
    }
  });
}

void copy_rows_to(std::vector<float const*> const& from,
                  std::vector<float*> const& to,
                  std::size_t row_floats)
{
  auto const row_bytes = row_floats * sizeof(float);
  copy_in_lanes(from.size(), row_bytes, [&](std::size_t first, std::size_t last) {
    for (auto r = first; r < last; ++r) {
      std::memcpy(to[r], from[r], row_bytes);
    }
  });
}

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
  gr.read_ids.clear();
  gr.cached.clear();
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
                                    ::cuda::stream_ref on,
                                    rmm::device_async_resource_ref mr)
{
  if (_buffers) { return; }
  _buffers.emplace(corpus_floats, pairs, probe_floats, on, mr);
  on.sync();
  _stream.emplace();
}

void off_walk_settler::start(std::function<void()> settle)
{
  _ticket  = _thread.start(std::move(settle));
  _running = true;
}

bool off_walk_settler::wait()
{
  if (!_running) { return false; }
  _running = false;
  _thread.wait(_ticket);
  return true;
}

}  // namespace sirius::op
