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

#include <rmm/cuda_stream_view.hpp>
#include <rmm/resource_ref.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

namespace sirius::op {
class vector_chunk_source;
}  // namespace sirius::op

namespace sirius::vss {

/// Row @c row of a chunk source's chunk @c chunk (op::vector_chunk_source::chunk_row).
struct chunk_row {
  std::size_t chunk{0};
  std::int64_t row{0};
};

/**
 * @brief Reads the FP32 rows of a corpus stored in half precision, by corpus row id, from wherever
 * each one is kept.
 *
 * A corpus row's FP32 copy has a place. When the FP32 rows are kept beside the corpus, the place is
 * @c row_place[id]: a table locator (table_rows::locator()) for a row read back from the stored
 * table, else a position among the side batches (the batch number in the high 32 bits, the row in
 * the low 32). Otherwise the place is the id itself, a row of the corpus batches' FP32 column. Rows
 * are read in place order, so a batch's rows are read together and table rows before the others.
 */
class fp32_row_reader {
 public:
  /// Reads table rows by row id into @c out (row after row), returning the seconds it took.
  using table_read = std::function<double(std::vector<std::int64_t> const&, float*)>;

  /// Where the rows can come from. Every pointer is borrowed and must outlive the reader.
  struct sources {
    std::size_t dim{0};
    /// Each corpus row's place, when the FP32 rows are kept beside the corpus; null otherwise.
    std::vector<std::int64_t> const* row_place{nullptr};
    /// The stored table; empty when no row is read from it.
    table_read table;
    /// The side batches of FP32 rows, and the source chunk of each side batch number (negative
    /// for a number never stored).
    op::vector_chunk_source* side{nullptr};
    std::vector<std::int32_t> const* side_chunk{nullptr};
    /// The corpus batches, their FP32 column and the corpus row each chunk starts at.
    op::vector_chunk_source* corpus{nullptr};
    std::optional<std::size_t> corpus_column;
    std::vector<std::int64_t> const* chunk_row_base{nullptr};
  };

  /// Seconds a read took, and the part of it, and the rows, read from the stored table.
  struct read_times {
    double seconds{0};
    double table_seconds{0};
    std::size_t table_rows{0};
  };

  explicit fp32_row_reader(sources from) : _from(std::move(from)) {}

  /// Corpus row @p id's place.
  [[nodiscard]] std::int64_t place(std::int64_t id) const
  {
    return _from.row_place != nullptr ? (*_from.row_place)[static_cast<std::size_t>(id)] : id;
  }

  /// Whether a row at @p place is read from the stored table.
  [[nodiscard]] bool in_table(std::int64_t place) const;

  /// The FP32 rows of corpus rows @p ids (distinct) into @p out, dim floats each, in the order of
  /// @p ids. Side and corpus batches are read on @p stream.
  read_times read(std::vector<std::int64_t> const& ids,
                  float* out,
                  rmm::cuda_stream_view stream,
                  rmm::device_async_resource_ref mr) const;

  /// The rows one read takes, by where they are: the stored table's row ids, then the batches'.
  /// Holds its rows by value: nothing it refers to changes while a read of it runs.
  struct read_plan {
    std::vector<std::int64_t> table_rowids;
    std::vector<chunk_row> refs;
    [[nodiscard]] std::size_t rows() const { return table_rowids.size() + refs.size(); }
    void clear()
    {
      table_rowids.clear();
      refs.clear();
    }
  };

  /// Adds corpus row @p id to @p plan, after the rows in it. Rows are added in place order, so the
  /// table's come first.
  void add(read_plan& plan, std::int64_t id) const;

  /// @p plan's table rows into @p out, row after row; the seconds it took. Reads the stored table
  /// alone, so it can run on another thread.
  [[nodiscard]] double read_table(read_plan const& plan, float* out) const;

  /// @p plan's batch rows into @p out, row after row, on @p stream; the seconds it took.
  [[nodiscard]] double read_batches(read_plan const& plan,
                                    float* out,
                                    rmm::cuda_stream_view stream,
                                    rmm::device_async_resource_ref mr) const;

  /// The FP32 rows of corpus chunk @p chunk's @p rows rows into @p out, in row order. Needs the
  /// rows' places (FP32 rows kept beside the corpus).
  void read_chunk(std::size_t chunk,
                  std::size_t rows,
                  float* out,
                  rmm::cuda_stream_view stream,
                  rmm::device_async_resource_ref mr) const;

 private:
  sources _from;
};

}  // namespace sirius::vss
