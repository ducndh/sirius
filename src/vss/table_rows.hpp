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

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace sirius::vss {

/**
 * @brief The FP32 rows of a corpus stored in half precision, read back from the stored DuckDB
 * table the corpus scan read them from, instead of from FP32 copies kept beside the corpus.
 *
 * The corpus scan records each row group it decodes exactly as stored (the test a probe read from
 * its table passes: no visibility mask, insert delta, row filter or host-backed bytes) together
 * with the segments of its vector column's values, when those are Uncompressed or ALPRD. A corpus
 * batch whose rows all lie in recorded row groups carries each row's table position instead of a
 * place among kept FP32 rows (locator()), and keeps none. The join then reads single rows from the
 * database file at the offsets those segments give: the bytes the scan decoded, under the
 * checkpoint key the scan holds to the query's end, decoded on the host as DuckDB decodes them, so
 * each value is the FP32 value the scan produced.
 */
class table_rows {
 public:
  enum class codec : std::uint8_t { uncompressed, alprd };

  /// One segment of the vector column's values (the FLOAT child of the array column).
  struct segment {
    std::int64_t block_id{0};
    std::uint64_t block_offset{0};
    /// First value of the segment, counted in values from the row group's first.
    std::uint64_t start{0};
    std::uint64_t count{0};
    codec kind{codec::uncompressed};
  };

  /// A corpus row's locator when its FP32 row is read from the table: its table position with
  /// the sign bit set. Locators of rows kept beside the corpus (exact_rows_side::position()) are
  /// never negative.
  [[nodiscard]] static std::int64_t locator(std::int64_t rowid)
  {
    return rowid | std::numeric_limits<std::int64_t>::min();
  }
  [[nodiscard]] static bool is_table_locator(std::int64_t locator) { return locator < 0; }
  [[nodiscard]] static std::int64_t rowid_of(std::int64_t locator)
  {
    return locator & std::numeric_limits<std::int64_t>::max();
  }

  /// Rows of @p dim values, of the array column of storage index @p vector_column. @p path is the
  /// database file; blocks of @p block_alloc_size bytes, each led by @p block_header_size bytes,
  /// start after @p file_header_bytes.
  table_rows(std::uint64_t vector_column,
             std::int64_t dim,
             std::string path,
             std::size_t block_alloc_size,
             std::size_t block_header_size,
             std::size_t file_header_bytes);
  ~table_rows();

  [[nodiscard]] std::int64_t dim() const { return _dim; }
  [[nodiscard]] std::uint64_t vector_column() const { return _vector_column; }

  /// Records row group [@p first_row, @p first_row + @p rows) of the table, read as stored, with
  /// its vector column's segments in order of start. Recording one again changes nothing.
  void add_row_group(std::uint64_t first_row, std::uint64_t rows, std::vector<segment> segments);

  /// Whether every table row in [@p lo, @p hi] lies in a recorded row group.
  [[nodiscard]] bool covers(std::uint64_t lo, std::uint64_t hi) const;

  /// Reads the rows at table positions @p rowids into @p out, @p dim() floats each, in order.
  /// The byte ranges the rows need are read in file order, neighbouring ranges merged into one
  /// read when the bytes between them cost less to read than a read of their own. Returns the
  /// seconds it took. Throws on a row outside the recorded row groups or a failed read.
  double read(std::vector<std::int64_t> const& rowids, float* out) const;

  /// Rows read, file reads issued and bytes they read so far, over every call.
  [[nodiscard]] std::uint64_t rows_read() const { return _rows_read; }
  [[nodiscard]] std::uint64_t file_reads() const { return _file_reads; }
  [[nodiscard]] std::uint64_t bytes_read() const { return _bytes_read; }
  /// The read and ALPRD layout cache counters so far, as one log line.
  [[nodiscard]] std::string stats() const;
  /// Bytes the ALPRD layout cache holds now, and its cap.
  [[nodiscard]] std::size_t layout_bytes() const;
  [[nodiscard]] std::size_t layout_cap() const;
  /// Sets the ALPRD layout cache's cap to @p bytes in place of its own; 0 drops every layout as
  /// the next is cached, so a call's own layouts go while it decodes with them (tests).
  void set_layout_cap(std::size_t bytes) { _layout_cap_set = bytes; }

 private:
  struct row_group {
    std::uint64_t rows{0};
    std::vector<segment> segments;
  };
  /// An ALPRD segment's header and its vectors' offsets, read once per segment.
  struct alprd_layout {
    std::uint8_t right_bit_width{0};
    std::uint8_t left_bit_width{0};
    std::uint16_t dictionary[8]{};
    std::uint32_t offsets_start{0};
    std::vector<std::uint32_t> offsets;  ///< as stored: the last vector's first
  };
  struct reader;
  class read_pool;
  /// The bytes of the file one row's values [done, done + take) are decoded from: as they are, or
  /// one ALPRD vector of n values, of which the row takes values [from, from + take).
  struct piece {
    std::uint64_t offset{0};
    std::uint32_t size{0};
    std::uint32_t row{0};
    std::uint32_t done{0};
    std::uint32_t take{0};
    std::uint32_t from{0};
    std::uint32_t n{0};
    alprd_layout const* layout{nullptr};  ///< null for uncompressed values; held by the call
  };

  [[nodiscard]] std::uint64_t file_offset(segment const& s) const;
  [[nodiscard]] std::shared_ptr<alprd_layout const> layout_of(reader& r, segment const& s) const;
  /// What one planning thread of a call works from: the row groups as the call found them, and
  /// the ALPRD layout it took last, kept with every one it took in @c held until the call ends.
  struct planner {
    std::vector<std::pair<std::uint64_t, row_group const*>> const* groups{nullptr};
    std::vector<std::shared_ptr<alprd_layout const>>* held{nullptr};
    std::uint64_t layout_key{std::numeric_limits<std::uint64_t>::max()};
    alprd_layout const* layout{nullptr};
  };
  /// Appends the pieces row @p row (table position @p rowid) is decoded from to @p out.
  void plan_row(
    reader& r, planner& pl, std::int64_t rowid, std::uint32_t row, std::vector<piece>& out) const;
  /// Decodes piece @p p from @p bytes, its first byte, into @p out (the rows' output).
  void decode(piece const& p, std::uint8_t const* bytes, float* out) const;

  std::uint64_t _vector_column;
  std::int64_t _dim;
  std::string _path;
  std::size_t _block_alloc_size;
  std::size_t _block_header_size;
  std::size_t _file_header_bytes;
  mutable std::mutex _mutex;
  std::map<std::uint64_t, row_group> _row_groups;  ///< by first row
  mutable std::mutex _layout_mutex;
  mutable std::unordered_map<std::uint64_t, std::shared_ptr<alprd_layout const>> _layouts;
  mutable std::size_t _layout_bytes{0};
  /// Bytes the layouts of every recorded ALPRD segment take, counted as _layout_bytes is.
  std::atomic<std::size_t> _layout_need{0};
  std::atomic<std::uint64_t> _layout_segments{0};
  mutable std::atomic<std::uint64_t> _layout_hits{0};
  mutable std::atomic<std::uint64_t> _layout_misses{0};
  mutable std::atomic<std::uint64_t> _layout_clears{0};
  static constexpr std::size_t kNoLayoutCap = std::numeric_limits<std::size_t>::max();
  std::atomic<std::size_t> _layout_cap_set{kNoLayoutCap};
  mutable std::atomic<std::uint64_t> _rows_read{0};
  mutable std::atomic<std::uint64_t> _file_reads{0};
  mutable std::atomic<std::uint64_t> _bytes_read{0};
  // Last, so a call still running when the table goes finds every member above.
  mutable std::once_flag _pool_once;
  mutable std::unique_ptr<read_pool> _pool;
};

}  // namespace sirius::vss
