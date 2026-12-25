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

#include "vss/table_rows.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <iterator>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>

namespace sirius::vss {

namespace {

constexpr std::size_t kAlign = 4096;
/// Values an ALPRD vector holds (DuckDB's AlpRDConstants::ALP_VECTOR_SIZE).
constexpr std::uint64_t kAlprdVector = 1024;
/// An ALPRD vector whose exception count is this holds its values as they are.
constexpr std::uint16_t kAlprdUncompressed = 0xffff;
/// Bytes a cached ALPRD layout takes besides its offsets: the struct, its map entry and control
/// block.
constexpr std::size_t kLayoutEntryBytes = 160;
/// The cached ALPRD layouts are all dropped when they would pass the cap. The cap is what every
/// recorded segment's layout takes, at least 256 MiB and at most 16 GiB; a row read whose
/// segment's layout is not cached costs two more file reads. SIRIUS_VSS_TABLE_LAYOUT_CACHE_MB sets
/// it.
std::size_t layout_cache_cap(std::size_t need)
{
  static long long const forced = [] {
    auto const* v = std::getenv("SIRIUS_VSS_TABLE_LAYOUT_CACHE_MB");
    return v != nullptr ? std::strtoll(v, nullptr, 10) : -1LL;
  }();
  if (forced >= 0) { return static_cast<std::size_t>(std::max<long long>(1, forced)) << 20; }
  return std::clamp(need + need / 8, std::size_t{256} << 20, std::size_t{16} << 30);
}
long long env_number(char const* name, long long fallback)
{
  auto const* v = std::getenv(name);
  return v != nullptr && *v != '\0' ? std::strtoll(v, nullptr, 10) : fallback;
}

// Synchronous readers: 8 KiB random reads of an NVMe reached ~320k a second on 64 threads and
// ~370k on 128, none more on 256. SIRIUS_VSS_TABLE_READ_THREADS overrides.
std::size_t read_threads()
{
  static std::size_t const n = static_cast<std::size_t>(
    std::max<long long>(1, env_number("SIRIUS_VSS_TABLE_READ_THREADS", 128)));
  return n;
}

// Bytes between two wanted ranges that are read through rather than skipped: a read costs about
// a request's time plus its bytes at the drive's rate, so a gap is cheaper to read than to skip
// while it is under rate / requests a second: 15-35 KB on NVMe drives (8 KiB random reads at
// 190k-300k a second against 4.4-6.6 GB/s streaming). Reads through the page cache use 0 (see
// read()). SIRIUS_VSS_TABLE_READ_GAP_KB overrides both (0 merges only touching ranges), read at
// each call.
std::size_t read_gap_bytes()
{
  return static_cast<std::size_t>(
           std::max<long long>(0, env_number("SIRIUS_VSS_TABLE_READ_GAP_KB", 16)))
         << 10;
}

// The longest merged read: past about a MiB a read's own time dwarfs the request cost it saves.
// SIRIUS_VSS_TABLE_READ_SPAN_KB overrides.
std::size_t read_span_bytes()
{
  return static_cast<std::size_t>(
           std::max<long long>(4, env_number("SIRIUS_VSS_TABLE_READ_SPAN_KB", 1024)))
         << 10;
}

/// Bits [@p bit, @p bit + @p width) of the little-endian bit stream at @p src (@p width at most
/// 32), which has eight readable bytes from the value's first byte on.
inline std::uint32_t bits_at(std::uint8_t const* src, std::uint64_t bit, unsigned width)
{
  std::uint64_t word = 0;
  std::memcpy(&word, src + (bit >> 3), sizeof(word));
  return static_cast<std::uint32_t>((word >> (bit & 7)) & ((std::uint64_t{1} << width) - 1));
}

/// Bytes DuckDB's bit packing takes for @p count values of @p width bits: whole groups of 32.
inline std::size_t packed_bytes(std::uint64_t count, unsigned width)
{
  return static_cast<std::size_t>((count + 31) / 32 * 32 * width / 8);
}

/// For tests, before a read of @p rows rows. SIRIUS_VSS_TABLE_READ_SLOW="us,ns": the read waits
/// us microseconds and ns nanoseconds a row, as from a disk the rows are not cached from.
/// SIRIUS_VSS_TABLE_READ_FAIL_AT=n: once it takes a new value, the n-th read from then fails.
void planted_read_cost(std::size_t rows)
{
  if (auto const* v = std::getenv("SIRIUS_VSS_TABLE_READ_SLOW"); v != nullptr) {
    char* end           = nullptr;
    auto const call_us  = std::strtod(v, &end);
    auto const row_ns   = end != nullptr && *end == ',' ? std::strtod(end + 1, nullptr) : 0.0;
    auto const total_ns = call_us * 1e3 + row_ns * static_cast<double>(rows);
    if (total_ns > 0) {
      std::this_thread::sleep_for(std::chrono::nanoseconds(static_cast<std::int64_t>(total_ns)));
    }
  }
  static std::mutex mutex;
  static std::string armed;
  static long long left = 0;
  auto const* v         = std::getenv("SIRIUS_VSS_TABLE_READ_FAIL_AT");
  std::lock_guard<std::mutex> const lock(mutex);
  if (v == nullptr) {
    armed.clear();
    return;
  }
  if (armed != v) {
    armed = v;
    left  = std::atoll(v);
  }
  if (left > 0 && --left == 0) { throw std::runtime_error("[table_rows] a planted read failure"); }
}

}  // namespace

/// A thread's open file and its aligned read buffer.
struct table_rows::reader {
  int fd{-1};
  bool direct{false};
  std::byte* buffer{nullptr};
  std::size_t capacity{0};
  std::uint64_t reads{0};
  std::uint64_t bytes{0};

  explicit reader(std::string const& path)
  {
    fd     = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    direct = fd >= 0;
    if (fd < 0) { fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC); }
    if (fd < 0) { throw std::runtime_error("[table_rows] cannot open " + path); }
  }
  ~reader()
  {
    if (fd >= 0) { ::close(fd); }
    std::free(buffer);
  }
  reader(reader const&)            = delete;
  reader& operator=(reader const&) = delete;

  /// Bytes [offset, offset + size) of the file, with eight readable bytes after them.
  std::byte const* at(std::uint64_t offset, std::size_t size)
  {
    auto const base = direct ? offset / kAlign * kAlign : offset;
    auto const end  = offset + size + 8;
    auto const need = direct ? (end + kAlign - 1) / kAlign * kAlign - base : end - base;
    if (need > capacity) {
      std::free(buffer);
      buffer    = nullptr;
      capacity  = 0;
      void* raw = nullptr;
      if (::posix_memalign(&raw, kAlign, need) != 0) {
        throw std::runtime_error("[table_rows] no memory for a read buffer");
      }
      buffer   = static_cast<std::byte*>(raw);
      capacity = need;
    }
    std::size_t got = 0;
    while (got < need) {
      auto const r = ::pread(fd, buffer + got, need - got, static_cast<off_t>(base + got));
      if (r < 0 && errno == EINTR) { continue; }
      if (r <= 0) { break; }
      got += static_cast<std::size_t>(r);
    }
    // The eight bytes past the range may lie past the end of the file.
    if (got < offset + size - base) {
      throw std::runtime_error("[table_rows] a read of the database file came back short");
    }
    std::memset(buffer + got, 0, need - got);
    ++reads;
    bytes += got;
    return buffer + (offset - base);
  }
};

/// Threads that read one table's rows, kept from call to call with their open files and buffers:
/// starting a thread costs more than a call's share of the reads of a small call.
class table_rows::read_pool {
 public:
  explicit read_pool(std::string path) : _path(std::move(path)) {}
  /// Waits for the calls in run() to return: their jobs need the threads it stops.
  ~read_pool()
  {
    {
      std::unique_lock<std::mutex> lk(_mutex);
      _idle.wait(lk, [&] { return _callers == 0; });
      _stop = true;
    }
    _wake.notify_all();
    for (auto& t : _threads) {
      t.join();
    }
  }
  read_pool(read_pool const&)            = delete;
  read_pool& operator=(read_pool const&) = delete;

  /// Runs @p body on up to @p workers of the pool's threads, started as first needed, and returns
  /// when every one that took it has returned; rethrows the first exception one threw. A body
  /// returns only once its call's work is all taken, so no thread takes the call after one returns.
  /// Where threads cannot be started, those the pool has do the work, or without any the caller.
  void run(std::size_t workers, std::function<void(reader&)> const& body)
  {
    job j{&body, std::max<std::size_t>(1, workers)};
    std::unique_lock<std::mutex> lk(_mutex);
    try {
      while (_threads.size() < j.wanted) {
        _threads.emplace_back([this] { work(); });
      }
    } catch (std::exception const&) {
      if (_threads.empty()) {
        lk.unlock();
        reader own{_path};
        body(own);
        return;
      }
      j.wanted = _threads.size();
    }
    ++_callers;
    _jobs.push_back(&j);
    _wake.notify_all();
    _done.wait(lk, [&] { return j.closed && j.active == 0; });
    if (--_callers == 0) { _idle.notify_all(); }
    lk.unlock();
    if (j.error) { std::rethrow_exception(j.error); }
  }

 private:
  struct job {
    std::function<void(reader&)> const* body;
    std::size_t wanted;
    std::size_t joined{0};
    std::size_t active{0};
    bool closed{false};
    std::exception_ptr error;
  };

  void work()
  {
    std::optional<reader> r;
    std::unique_lock<std::mutex> lk(_mutex);
    for (;;) {
      _wake.wait(lk, [&] { return _stop || !_jobs.empty(); });
      if (_stop) { return; }
      auto& j = *_jobs.front();
      ++j.active;
      if (++j.joined == j.wanted) { _jobs.pop_front(); }
      lk.unlock();
      std::exception_ptr error;
      try {
        if (!r) { r.emplace(_path); }
        (*j.body)(*r);
      } catch (...) {
        error = std::current_exception();
      }
      lk.lock();
      if (error && !j.error) { j.error = error; }
      if (!j.closed) {
        j.closed = true;
        if (auto it = std::find(_jobs.begin(), _jobs.end(), &j); it != _jobs.end()) {
          _jobs.erase(it);
        }
      }
      if (--j.active == 0) { _done.notify_all(); }
    }
  }

  std::string _path;
  std::mutex _mutex;
  std::condition_variable _wake;
  std::condition_variable _done;
  std::condition_variable _idle;
  std::size_t _callers{0};
  std::deque<job*> _jobs;
  std::vector<std::thread> _threads;
  bool _stop{false};
};

table_rows::~table_rows() = default;

table_rows::table_rows(std::uint64_t vector_column,
                       std::int64_t dim,
                       std::string path,
                       std::size_t block_alloc_size,
                       std::size_t block_header_size,
                       std::size_t file_header_bytes)
  : _vector_column(vector_column),
    _dim(dim),
    _path(std::move(path)),
    _block_alloc_size(block_alloc_size),
    _block_header_size(block_header_size),
    _file_header_bytes(file_header_bytes)
{
}

void table_rows::add_row_group(std::uint64_t first_row,
                               std::uint64_t rows,
                               std::vector<segment> segments)
{
  std::size_t need    = 0;
  std::uint64_t alprd = 0;
  for (auto const& s : segments) {
    if (s.kind != codec::alprd) { continue; }
    need += kLayoutEntryBytes + 4 * ((s.count + kAlprdVector - 1) / kAlprdVector);
    ++alprd;
  }
  std::lock_guard<std::mutex> lg(_mutex);
  if (_row_groups.try_emplace(first_row, row_group{rows, std::move(segments)}).second) {
    _layout_need += need;
    _layout_segments += alprd;
  }
}

bool table_rows::covers(std::uint64_t lo, std::uint64_t hi) const
{
  std::lock_guard<std::mutex> lg(_mutex);
  auto at = lo;
  while (at <= hi) {
    auto it = _row_groups.upper_bound(at);
    if (it == _row_groups.begin()) { return false; }
    --it;
    auto const end = it->first + it->second.rows;
    if (at >= end) { return false; }
    at = end;
  }
  return true;
}

std::uint64_t table_rows::file_offset(segment const& s) const
{
  return _file_header_bytes +
         static_cast<std::uint64_t>(s.block_id) * static_cast<std::uint64_t>(_block_alloc_size) +
         _block_header_size + s.block_offset;
}

std::shared_ptr<table_rows::alprd_layout const> table_rows::layout_of(reader& r,
                                                                      segment const& s) const
{
  auto const key = file_offset(s);
  {
    std::lock_guard<std::mutex> lg(_layout_mutex);
    if (auto it = _layouts.find(key); it != _layouts.end()) {
      ++_layout_hits;
      return it->second;
    }
  }
  ++_layout_misses;
  // Header: the end of the offsets (4 bytes), right and left bit widths, the dictionary's size
  // and its entries (2 bytes each, at most 8).
  auto const* head          = reinterpret_cast<std::uint8_t const*>(r.at(key, 7 + 16));
  auto layout               = std::make_shared<alprd_layout>();
  std::uint32_t offsets_end = 0;
  std::memcpy(&offsets_end, head, sizeof(offsets_end));
  layout->right_bit_width = head[4];
  layout->left_bit_width  = head[5];
  auto const entries      = head[6];
  if (layout->right_bit_width > 31 || layout->left_bit_width > 3 || entries > 8) {
    throw std::runtime_error("[table_rows] an ALPRD segment's header is out of range");
  }
  std::memcpy(layout->dictionary, head + 7, std::size_t{2} * entries);
  auto const vectors = (s.count + kAlprdVector - 1) / kAlprdVector;
  if (offsets_end < 7 + 2 * entries + 4 * vectors) {
    throw std::runtime_error("[table_rows] an ALPRD segment's offsets do not fit it");
  }
  layout->offsets_start = static_cast<std::uint32_t>(offsets_end - 4 * vectors);
  layout->offsets.resize(vectors);
  std::memcpy(layout->offsets.data(), r.at(key + layout->offsets_start, 4 * vectors), 4 * vectors);
  std::lock_guard<std::mutex> lg(_layout_mutex);
  auto const bytes = kLayoutEntryBytes + 4 * vectors;
  if (_layout_bytes + bytes > layout_cap()) {
    _layouts.clear();
    _layout_bytes = 0;
    ++_layout_clears;
  }
  auto [it, inserted] = _layouts.try_emplace(key, std::move(layout));
  if (inserted) { _layout_bytes += bytes; }
  return it->second;
}

void table_rows::plan_row(
  reader& r, planner& pl, std::int64_t rowid, std::uint32_t row, std::vector<piece>& out) const
{
  row_group const* group = nullptr;
  std::uint64_t first    = 0;
  auto const at_row      = static_cast<std::uint64_t>(rowid);
  auto const& groups     = *pl.groups;
  auto g =
    std::upper_bound(groups.begin(), groups.end(), at_row, [](std::uint64_t v, auto const& e) {
      return v < e.first;
    });
  if (g != groups.begin()) {
    --g;
    if (at_row < g->first + g->second->rows) {
      group = g->second;
      first = g->first;
    }
  }
  if (group == nullptr) {
    throw std::runtime_error("[table_rows] table row " + std::to_string(rowid) +
                             " is in no row group the corpus scan recorded");
  }
  auto const dim   = static_cast<std::uint64_t>(_dim);
  auto const value = (static_cast<std::uint64_t>(rowid) - first) * dim;
  auto const& segs = group->segments;
  for (std::uint64_t done = 0; done < dim;) {
    auto const at = value + done;
    auto it       = std::upper_bound(
      segs.begin(), segs.end(), at, [](std::uint64_t v, segment const& s) { return v < s.start; });
    if (it == segs.begin() || at >= std::prev(it)->start + std::prev(it)->count) {
      throw std::runtime_error("[table_rows] table row " + std::to_string(rowid) +
                               " has values in no recorded segment");
    }
    auto const& s     = *std::prev(it);
    auto const within = at - s.start;
    auto take         = std::min(dim - done, s.count - within);
    piece p;
    p.row  = row;
    p.done = static_cast<std::uint32_t>(done);
    if (s.kind == codec::uncompressed) {
      p.offset = file_offset(s) + within * sizeof(float);
      p.size   = static_cast<std::uint32_t>(take * sizeof(float));
      p.take   = static_cast<std::uint32_t>(take);
      out.push_back(std::move(p));
      done += take;
      continue;
    }
    if (auto const key = file_offset(s); key != pl.layout_key) {
      auto held     = layout_of(r, s);
      pl.layout     = held.get();
      pl.layout_key = key;
      pl.held->push_back(std::move(held));
    }
    auto const& layout = *pl.layout;
    auto const vectors = layout.offsets.size();
    auto const v       = within / kAlprdVector;
    auto const first_v = v * kAlprdVector;
    auto const n       = std::min<std::uint64_t>(kAlprdVector, s.count - first_v);
    take               = std::min(take, first_v + n - within);
    // The offsets are stored last vector first; a vector ends where the next one starts, the last
    // where the offsets do.
    auto const begin = layout.offsets[vectors - 1 - v];
    auto const end   = v + 1 < vectors ? layout.offsets[vectors - 2 - v] : layout.offsets_start;
    if (end <= begin || end - begin < 2) {
      throw std::runtime_error("[table_rows] an ALPRD vector's offsets are out of order");
    }
    p.offset = file_offset(s) + begin;
    p.size   = end - begin;
    p.take   = static_cast<std::uint32_t>(take);
    p.from   = static_cast<std::uint32_t>(within - first_v);
    p.n      = static_cast<std::uint32_t>(n);
    p.layout = pl.layout;
    out.push_back(std::move(p));
    done += take;
  }
}

void table_rows::decode(piece const& pc, std::uint8_t const* bytes, float* out) const
{
  auto* dst = reinterpret_cast<std::uint32_t*>(
    out + static_cast<std::size_t>(pc.row) * static_cast<std::size_t>(_dim) + pc.done);
  if (!pc.layout) {
    std::memcpy(dst, bytes, pc.size);
    return;
  }
  auto const& layout       = *pc.layout;
  auto const n             = std::uint64_t{pc.n};
  auto const from          = std::uint64_t{pc.from};
  auto const take          = std::uint64_t{pc.take};
  auto const* p            = bytes;
  std::uint16_t exceptions = 0;
  std::memcpy(&exceptions, p, sizeof(exceptions));
  p += sizeof(exceptions);
  if (exceptions == kAlprdUncompressed) {
    if (pc.size < 2 + n * sizeof(float)) {
      throw std::runtime_error("[table_rows] an ALPRD vector is shorter than its values");
    }
    std::memcpy(dst, p + from * sizeof(float), take * sizeof(float));
    return;
  }
  unsigned const lw   = layout.left_bit_width;
  unsigned const rw   = layout.right_bit_width;
  auto const left_sz  = packed_bytes(n, lw);
  auto const right_sz = packed_bytes(n, rw);
  if (exceptions > n || pc.size < 2 + left_sz + right_sz + 4 * std::size_t{exceptions}) {
    throw std::runtime_error("[table_rows] an ALPRD vector is shorter than its parts");
  }
  for (std::uint64_t i = 0; i < take; ++i) {
    auto const j     = from + i;
    auto const left  = lw == 0 ? 0u : bits_at(p, j * lw, lw);
    auto const right = rw == 0 ? 0u : bits_at(p + left_sz, j * rw, rw);
    dst[i]           = (static_cast<std::uint32_t>(layout.dictionary[left & 7]) << rw) | right;
  }
  // Exceptions replace the left part of the values they name.
  auto const* values    = p + left_sz + right_sz;
  auto const* positions = values + 2 * std::size_t{exceptions};
  for (std::uint16_t e = 0; e < exceptions; ++e) {
    std::uint16_t left = 0, pos = 0;
    std::memcpy(&left, values + 2 * std::size_t{e}, 2);
    std::memcpy(&pos, positions + 2 * std::size_t{e}, 2);
    if (pos >= n) { throw std::runtime_error("[table_rows] an ALPRD exception is out of range"); }
    if (pos < from || pos >= from + take) { continue; }
    auto const right = rw == 0 ? 0u : bits_at(p + left_sz, std::uint64_t{pos} * rw, rw);
    dst[pos - from]  = (static_cast<std::uint32_t>(left) << rw) | right;
  }
}

double table_rows::read(std::vector<std::int64_t> const& rowids, float* out) const
{
  auto const from = std::chrono::steady_clock::now();
  if (rowids.empty()) { return 0.0; }
  planted_read_cost(rowids.size());
  if (rowids.size() > std::numeric_limits<std::uint32_t>::max()) {
    throw std::runtime_error("[table_rows] too many rows for one read");
  }
  std::atomic<bool> failed{false};
  std::string error;
  std::mutex error_mutex;
  std::call_once(_pool_once, [&] { _pool = std::make_unique<read_pool>(_path); });
  auto const run = [&](std::size_t workers, auto const& body) {
    _pool->run(workers, [&](reader& r) {
      auto const reads = r.reads;
      auto const bytes = r.bytes;
      try {
        body(r);
      } catch (std::exception const& e) {
        std::lock_guard<std::mutex> lg(error_mutex);
        if (!failed.exchange(true)) { error = e.what(); }
      }
      _file_reads += r.reads - reads;
      _bytes_read += r.bytes - bytes;
    });
    if (failed) { throw std::runtime_error(error); }
  };

  // The pieces each row is decoded from, by runs of 64 rows taken in turn. A thread for every run
  // up to read_threads(), so a small call takes few; planning reads only the layouts of ALPRD
  // segments not cached, and without ALPRD segments takes a thread per 4096 rows. Whether the
  // file opened for direct reads decides the gap below.
  constexpr std::size_t kPlanRows = 64;
  auto const runs                 = (rowids.size() + kPlanRows - 1) / kPlanRows;
  auto const workers              = std::min(read_threads(), runs);
  auto const planners =
    _layout_segments > 0 ? workers : std::min(workers, (rowids.size() + 4095) / 4096);
  std::vector<std::vector<piece>> planned(runs);
  std::vector<std::vector<std::shared_ptr<alprd_layout const>>> held(runs);
  std::vector<std::pair<std::uint64_t, row_group const*>> groups;
  {
    std::lock_guard<std::mutex> lg(_mutex);
    groups.reserve(_row_groups.size());
    for (auto const& [first_row, group] : _row_groups) {
      groups.emplace_back(first_row, &group);
    }
  }
  std::atomic<bool> buffered{false};
  {
    std::atomic<std::size_t> next{0};
    run(planners, [&](reader& r) {
      if (!r.direct) { buffered = true; }
      planner pl{&groups};
      for (auto i = next.fetch_add(1); i < runs && !failed; i = next.fetch_add(1)) {
        pl.held         = &held[i];
        auto const last = std::min(rowids.size(), (i + 1) * kPlanRows);
        for (auto j = i * kPlanRows; j < last; ++j) {
          plan_row(r, pl, rowids[j], static_cast<std::uint32_t>(j), planned[i]);
        }
      }
    });
  }
  std::vector<piece> pieces;
  {
    std::size_t total = 0;
    for (auto const& p : planned) {
      total += p.size();
    }
    pieces.reserve(total);
    for (auto& p : planned) {
      std::move(p.begin(), p.end(), std::back_inserter(pieces));
      std::vector<piece>().swap(p);
    }
  }
  auto const by_offset = [](piece const& a, piece const& b) { return a.offset < b.offset; };
  if (!std::is_sorted(pieces.begin(), pieces.end(), by_offset)) {
    std::sort(pieces.begin(), pieces.end(), by_offset);
  }
  // Reads in file order: a piece joins the read before it while the bytes between them are under
  // the gap and the read stays within the span (a piece longer than the span is a read alone).
  // Without direct reads (the page cache) a request costs little next to copying the bytes
  // between, on threads that share the memory's bandwidth: only touching ranges merge.
  auto const gap =
    buffered && std::getenv("SIRIUS_VSS_TABLE_READ_GAP_KB") == nullptr ? 0 : read_gap_bytes();
  auto const span = read_span_bytes();
  std::vector<std::size_t> read_begin{0};
  {
    auto lo = pieces.front().offset;
    auto hi = lo + pieces.front().size;
    for (std::size_t i = 1; i < pieces.size(); ++i) {
      auto const& p  = pieces[i];
      auto const end = std::max(hi, p.offset + p.size);
      if (p.offset > hi + gap || end - lo > span) {
        read_begin.push_back(i);
        lo = p.offset;
        hi = p.offset + p.size;
        continue;
      }
      hi = end;
    }
    read_begin.push_back(pieces.size());
  }
  auto const reads = read_begin.size() - 1;
  {
    std::atomic<std::size_t> next{0};
    run(std::min(workers, reads), [&](reader& r) {
      for (auto i = next.fetch_add(1); i < reads && !failed; i = next.fetch_add(1)) {
        auto const first = read_begin[i];
        auto const last  = read_begin[i + 1];
        auto const lo    = pieces[first].offset;
        std::uint64_t hi = lo;
        for (auto j = first; j < last; ++j) {
          hi = std::max(hi, pieces[j].offset + pieces[j].size);
        }
        auto const* bytes = reinterpret_cast<std::uint8_t const*>(r.at(lo, hi - lo));
        for (auto j = first; j < last; ++j) {
          decode(pieces[j], bytes + (pieces[j].offset - lo), out);
        }
      }
    });
  }
  _rows_read += rowids.size();
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count();
}

std::size_t table_rows::layout_bytes() const
{
  std::lock_guard<std::mutex> lg(_layout_mutex);
  return _layout_bytes;
}

std::size_t table_rows::layout_cap() const
{
  auto const set = _layout_cap_set.load();
  return set != kNoLayoutCap ? set : layout_cache_cap(_layout_need);
}

std::string table_rows::stats() const
{
  std::size_t held = 0;
  {
    std::lock_guard<std::mutex> lg(_layout_mutex);
    held = _layout_bytes;
  }
  char line[768];
  std::uint64_t const rows = _rows_read, reads = _file_reads, bytes = _bytes_read;
  auto const row_bytes = static_cast<double>(rows) * static_cast<double>(_dim) * sizeof(float);
  std::snprintf(
    line,
    sizeof(line),
    "%llu rows in %llu file reads (%.3f a row) of %.1f MiB (%.2fx the rows' bytes; gap %zu "
    "KiB, span %zu KiB); ALPRD layouts: %llu hits, %llu misses, %llu clears, %.1f MiB held "
    "of a %.1f MiB cap, %.1f MiB for all %llu segments; %zu threads",
    static_cast<unsigned long long>(rows),
    static_cast<unsigned long long>(reads),
    rows == 0 ? 0.0 : static_cast<double>(reads) / static_cast<double>(rows),
    static_cast<double>(bytes) / 1048576.0,
    row_bytes == 0 ? 0.0 : static_cast<double>(bytes) / row_bytes,
    read_gap_bytes() >> 10,
    read_span_bytes() >> 10,
    static_cast<unsigned long long>(_layout_hits.load()),
    static_cast<unsigned long long>(_layout_misses.load()),
    static_cast<unsigned long long>(_layout_clears.load()),
    held / 1048576.0,
    layout_cap() / 1048576.0,
    _layout_need / 1048576.0,
    static_cast<unsigned long long>(_layout_segments.load()),
    read_threads());
  return line;
}

}  // namespace sirius::vss
