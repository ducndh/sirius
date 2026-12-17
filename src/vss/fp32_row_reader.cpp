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

#include "vss/fp32_row_reader.hpp"

#include "vss/sirius_physical_vector_join_stream.hpp"
#include "vss/table_rows.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <string>

namespace sirius::vss {

bool fp32_row_reader::in_table(std::int64_t place) const
{
  return _from.row_place != nullptr && _from.table && table_rows::is_table_locator(place);
}

fp32_row_reader::read_times fp32_row_reader::read(std::vector<std::int64_t> const& ids,
                                                  float* out,
                                                  rmm::cuda_stream_view stream,
                                                  rmm::device_async_resource_ref mr) const
{
  auto const row_floats = _from.dim;
  std::vector<std::size_t> order(ids.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  auto const by_place = [&](std::size_t a, std::size_t b) { return place(ids[a]) < place(ids[b]); };
  if (!std::is_sorted(order.begin(), order.end(), by_place)) {
    std::sort(order.begin(), order.end(), by_place);
  }
  read_plan plan;
  std::vector<std::size_t> table_at, refs_at;
  for (auto const i : order) {
    auto const in_table_before = plan.table_rowids.size();
    add(plan, ids[i]);
    (plan.table_rowids.size() > in_table_before ? table_at : refs_at).push_back(i);
  }
  read_times times;
  times.table_rows = plan.table_rowids.size();
  // Rows asked for in the order they are read in (table rows first, then the batches') land in
  // place.
  if (std::is_sorted(order.begin(), order.end())) {
    if (!plan.table_rowids.empty()) { times.table_seconds = read_table(plan, out); }
    times.seconds = times.table_seconds;
    if (!plan.refs.empty()) {
      times.seconds += read_batches(plan, out + plan.table_rowids.size() * row_floats, stream, mr);
    }
    return times;
  }
  std::vector<float> rows;
  if (!plan.table_rowids.empty()) {
    rows.resize(plan.table_rowids.size() * row_floats);
    times.table_seconds = read_table(plan, rows.data());
    for (std::size_t r = 0; r < table_at.size(); ++r) {
      std::copy_n(rows.data() + r * row_floats, row_floats, out + table_at[r] * row_floats);
    }
  }
  times.seconds = times.table_seconds;
  if (!plan.refs.empty()) {
    rows.resize(plan.refs.size() * row_floats);
    times.seconds += read_batches(plan, rows.data(), stream, mr);
    for (std::size_t r = 0; r < refs_at.size(); ++r) {
      std::copy_n(rows.data() + r * row_floats, row_floats, out + refs_at[r] * row_floats);
    }
  }
  return times;
}

void fp32_row_reader::add(read_plan& plan, std::int64_t id) const
{
  auto const at = place(id);
  if (in_table(at)) {
    if (!plan.refs.empty()) {
      throw std::logic_error(
        "[sirius_physical_vector_join_stream] a row read from the table sorted after one kept "
        "beside the corpus");
    }
    plan.table_rowids.push_back(table_rows::rowid_of(at));
  } else if (_from.row_place != nullptr) {
    if (_from.side == nullptr) {
      throw std::logic_error(
        "[sirius_physical_vector_join_stream] no FP32 rows were kept beside the corpus");
    }
    auto const number = static_cast<std::size_t>(at >> 32);
    if (number >= _from.side_chunk->size() || (*_from.side_chunk)[number] < 0) {
      throw std::runtime_error("[sirius_physical_vector_join_stream] corpus row " +
                               std::to_string(id) +
                               " points at a batch of FP32 rows that was never stored");
    }
    plan.refs.push_back(
      {static_cast<std::size_t>((*_from.side_chunk)[number]), at & std::int64_t{0xffffffff}});
  } else {
    auto const& chunk_base = *_from.chunk_row_base;
    auto const chunk       = static_cast<std::size_t>(
      std::upper_bound(chunk_base.begin(), chunk_base.end(), id) - chunk_base.begin() - 1);
    plan.refs.push_back({chunk, id - chunk_base[chunk]});
  }
}

double fp32_row_reader::read_table(read_plan const& plan, float* out) const
{
  return _from.table(plan.table_rowids, out);
}

double fp32_row_reader::read_batches(read_plan const& plan,
                                     float* out,
                                     rmm::cuda_stream_view stream,
                                     rmm::device_async_resource_ref mr) const
{
  return _from.row_place != nullptr
           ? _from.side->read_rows(0, plan.refs, out, stream, mr)
           : _from.corpus->read_rows(_from.corpus_column.value(), plan.refs, out, stream, mr);
}

void fp32_row_reader::read_chunk(std::size_t chunk,
                                 std::size_t rows,
                                 float* out,
                                 rmm::cuda_stream_view stream,
                                 rmm::device_async_resource_ref mr) const
{
  auto const first = _from.chunk_row_base->at(chunk);
  if (_from.row_place == nullptr ||
      _from.row_place->size() < static_cast<std::size_t>(first) + rows) {
    throw std::logic_error(
      "[sirius_physical_vector_join_stream] corpus rows without a place for their FP32 copy");
  }
  std::vector<std::int64_t> ids(rows);
  std::iota(ids.begin(), ids.end(), first);
  read(ids, out, stream, mr);
}

}  // namespace sirius::vss
