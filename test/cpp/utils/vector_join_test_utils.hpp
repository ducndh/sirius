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

/**
 * @file vector_join_test_utils.hpp
 * @brief What the vector join's SQL-level tests share: running statements, a join's memory
 *        configuration, rows made on the host, and their FP64 nearest neighbours.
 */

#pragma once

#include <catch.hpp>
#include <duckdb.hpp>
#include <unistd.h>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <vss/cluster_lists.hpp>
#include <vss/cuvs_index_cache.hpp>
#include <vss/tier_switches.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace sirius::test::vector_join {

inline std::unique_ptr<duckdb::QueryResult> query_ok(duckdb::Connection& con,
                                                     const std::string& sql)
{
  auto r = con.Query(sql);
  REQUIRE(r);
  if (r->HasError()) { UNSCOPED_INFO("query error: " << r->GetError() << "\nin: " << sql); }
  REQUIRE_FALSE(r->HasError());
  return std::unique_ptr<duckdb::QueryResult>(r.release());
}

inline std::int64_t scalar_i64(duckdb::Connection& con, const std::string& sql)
{
  auto r = query_ok(con, sql);
  return r->Collection().GetValue(0, 0).GetValue<std::int64_t>();
}

// Sorted rows from a query that must succeed, so two result sets compare independent of the
// order rows happen to arrive in.
inline std::vector<std::vector<std::string>> ok_rows(duckdb::Connection& con,
                                                     const std::string& sql)
{
  auto r = query_ok(con, sql);
  return sirius::test::GpuExecutionFixture::collect_rows(*r, /*sort=*/true);
}

/// While alive, what the process writes to stderr goes to a file, and into @p out at the end.
class stderr_to_string {
 public:
  explicit stderr_to_string(std::string& out) : _out(out)
  {
    std::fflush(stderr);
    _saved = ::dup(STDERR_FILENO);
    _file  = std::tmpfile();
    ::dup2(::fileno(_file), STDERR_FILENO);
  }
  ~stderr_to_string()
  {
    std::fflush(stderr);
    ::dup2(_saved, STDERR_FILENO);
    ::close(_saved);
    std::rewind(_file);
    char buffer[4096];
    for (std::size_t n; (n = std::fread(buffer, 1, sizeof(buffer), _file)) > 0;) {
      _out.append(buffer, n);
    }
    std::fclose(_file);
  }
  stderr_to_string(stderr_to_string const&)            = delete;
  stderr_to_string& operator=(stderr_to_string const&) = delete;

 private:
  std::string& _out;
  int _saved{-1};
  std::FILE* _file{nullptr};
};

/// The name a plain-SQL join keeps the clustering of @p table's vec column under, in the current
/// database and schema.
inline std::string auto_clustering(duckdb::Connection& con,
                                   std::string const& table,
                                   std::string const& metric = "l2",
                                   std::string const& kind   = "")
{
  auto const at = ok_rows(con, "SELECT current_database(), current_schema();").at(0);
  return std::string{sirius::vss::kAutoClusteringPrefix} + kind +
         sirius::vss::build_ann_index_cache_key(at[0], at[1], table, "vec", metric);
}

/// The same for the lists of codes an exact join searches.
inline std::string auto_codes(duckdb::Connection& con,
                              std::string const& table,
                              std::string const& metric = "l2")
{
  return auto_clustering(con, table, metric, "codes_");
}

inline void expect_error(duckdb::Connection& con, const std::string& sql, const std::string& needle)
{
  auto r = con.Query(sql);
  REQUIRE(r);
  REQUIRE(r->HasError());
  UNSCOPED_INFO("error was: " << r->GetError());
  REQUIRE(r->GetError().find(needle) != std::string::npos);
}

// A join's memory configured for one test, on its own SiriusContext: `disk_dir` empty for no disk
// tier, `host_lines` for more of the host's settings.
inline std::filesystem::path write_block_rows_yaml(sirius::test::scratch_dir const& scratch,
                                                   std::uint64_t device_bytes,
                                                   std::uint64_t host_bytes,
                                                   std::string const& disk_dir,
                                                   std::string const& host_lines = "")
{
  auto const yaml = scratch.path() / "block_rows.yaml";
  std::ofstream f(yaml);
  f << "sirius:\n"
       "  topology:\n"
       "    num_gpus: 1\n"
       "  memory:\n"
       "    gpu:\n"
       "      usage_limit_bytes: "
    << device_bytes
    << "\n"
       "      reservation_limit_fraction: 1.0\n"
       "    host:\n"
       "      capacity_bytes: "
    << host_bytes << "\n"
    << host_lines;
  f << "      initial_number_pools: 1\n"
       "      pool_size: 512\n"
       "      block_size: 1048576\n";
  if (!disk_dir.empty()) {
    f << "    disk:\n"
         "      disk_id: 0\n"
         "      capacity_bytes: 20000000000\n"
         "      downgrade_root_dirs: \""
      << disk_dir << "\"\n";
  }
  // One reactor's 64 MiB of pinned staging fits the smallest host pool these tests configure.
  f << "  executor:\n"
       "    scan_manager:\n"
       "      uring_n_reactors: 1\n"
       "    pipeline:\n"
       "      num_threads: 4\n"
       "    task_creator:\n"
       "      num_threads: 2\n"
       "    downgrade:\n"
       "      num_threads: 1\n"
       "      monitor_period: 1ms\n";
  return yaml;
}

/// Sets environment variables for one scope and puts each back as it was.
class scoped_env {
 public:
  void set(char const* name, std::string const& value)
  {
    auto const* old = std::getenv(name);
    _saved.emplace_back(name, old != nullptr ? std::optional<std::string>{old} : std::nullopt);
    ::setenv(name, value.c_str(), 1);
  }
  ~scoped_env()
  {
    for (auto it = _saved.rbegin(); it != _saved.rend(); ++it) {
      if (it->second) {
        ::setenv(it->first, it->second->c_str(), 1);
      } else {
        ::unsetenv(it->first);
      }
    }
  }

 private:
  std::vector<std::pair<char const*, std::optional<std::string>>> _saved;
};

/// The rows of @p sql (left_id, right_id, distance as printed) and the [vecjoin-tier] and
/// [vecjoin-phase] lines it printed.
struct tier_answer {
  std::vector<std::vector<std::string>> rows;
  std::string log;
  std::string error;
  [[nodiscard]] std::string tier() const
  {
    auto const at = log.find("[vecjoin-tier] ");
    if (at == std::string::npos) { return {}; }
    return log.substr(at + 15, log.find('\n', at) - at - 15);
  }
  /// The sum over blocks of the number before @p key in the half intervals lines.
  [[nodiscard]] long long phase_total(std::string const& key) const
  {
    long long total = 0;
    for (auto at = log.find(key); at != std::string::npos; at = log.find(key, at + 1)) {
      auto const from = log.find_last_of(" (", at - 1);
      total += std::stoll(log.substr(from + 1, at - from - 1));
    }
    return total;
  }
};

inline tier_answer run_with_log(duckdb::Connection& con, std::string const& sql)
{
  tier_answer out;
  {
    stderr_to_string capture(out.log);
    out.rows = ok_rows(con, sql);
  }
  return out;
}

/// As run_with_log(), for a query that may fail: its error, or its rows.
inline tier_answer try_with_log(duckdb::Connection& con, std::string const& sql)
{
  tier_answer out;
  {
    stderr_to_string capture(out.log);
    auto r = con.Query(sql);
    if (r->HasError()) {
      out.error = r->GetError();
    } else {
      out.rows = sirius::test::GpuExecutionFixture::collect_rows(*r, /*sort=*/true);
    }
  }
  return out;
}

/// @p rows's (left, right) pairs, sorted.
inline std::vector<std::pair<std::string, std::string>> id_pairs(
  std::vector<std::vector<std::string>> const& rows)
{
  std::vector<std::pair<std::string, std::string>> out;
  out.reserve(rows.size());
  for (auto const& r : rows) {
    out.emplace_back(r.at(0), r.at(1));
  }
  std::sort(out.begin(), out.end());
  return out;
}

/// @p rows's (left, score as printed) pairs, sorted: equal for two answers that differ only in
/// which of several tied rows they name.
inline std::vector<std::pair<std::string, std::string>> scores(
  std::vector<std::vector<std::string>> const& rows)
{
  std::vector<std::pair<std::string, std::string>> out;
  out.reserve(rows.size());
  for (auto const& r : rows) {
    out.emplace_back(r.at(0), r.at(2));
  }
  std::sort(out.begin(), out.end());
  return out;
}

/// Rounds to half precision, nearest even, for values within its range.
inline float to_half(float x)
{
  if (x == 0.f || !std::isfinite(x)) { return x; }
  int e    = 0;
  double m = std::frexp(static_cast<double>(x), &e);
  if (e - 1 < -14) {
    return static_cast<float>(std::nearbyint(static_cast<double>(x) * 0x1p24) * 0x1p-24);
  }
  return static_cast<float>(std::ldexp(std::nearbyint(std::ldexp(m, 11)), e - 11));
}

/// Row-major FP32 rows with their table ids (ids[i] for row i).
struct row_set {
  int dim{0};
  std::vector<float> values;
  std::vector<long> ids;
  [[nodiscard]] std::size_t size() const { return ids.size(); }
  [[nodiscard]] float const* row(std::size_t i) const
  {
    return values.data() + i * static_cast<std::size_t>(dim);
  }
};

/// Writes @p rows as table @p table (id BIGINT, vec FLOAT[dim]) through a CSV in @p scratch.
inline void write_rows_table(duckdb::Connection& con,
                             sirius::test::scratch_dir const& scratch,
                             std::string const& table,
                             row_set const& rows)
{
  auto const file = scratch.path() / (table + ".csv");
  {
    std::ofstream f(file);
    f << "id,vec\n";
    char value[32];
    for (std::size_t i = 0; i < rows.size(); ++i) {
      f << rows.ids[i] << ",\"[";
      for (int c = 0; c < rows.dim; ++c) {
        std::snprintf(value, sizeof(value), "%.9g", rows.row(i)[c]);
        f << (c == 0 ? "" : ",") << value;
      }
      f << "]\"\n";
    }
  }
  ok_rows(con,
          "CREATE TABLE " + table + " AS SELECT id::BIGINT AS id, vec::FLOAT[" +
            std::to_string(rows.dim) + "] AS vec FROM read_csv('" + file.string() +
            "', header = true, columns = {'id': 'BIGINT', 'vec': 'VARCHAR'}) ORDER BY id;");
  ok_rows(con, "CHECKPOINT;");
}

/// A clustering <p>_c whose centroids are @p rows (rows_are_centroids), kept as table <p>_cents.
inline void fit_clustering(duckdb::Connection& con,
                           sirius::test::scratch_dir const& scratch,
                           std::string const& p,
                           row_set const& rows)
{
  write_rows_table(con, scratch, p + "_cents", rows);
  ok_rows(con,
          "SELECT * FROM pin_table(name => '" + p + "_cents', tier => 'gpu', format => 'duckdb');");
  ok_rows(con,
          "SELECT * FROM sirius_kmeans_fit('" + p + "_cents','vec', name => '" + p +
            "_c', rows_are_centroids => true);");
}

/// @p n rows of width @p dim around 64 centres (spread 0.3), times one random orthogonal matrix,
/// so no value is exact in half precision; ids from @p id_base. @p copies_of, when given, makes
/// every third row an exact copy of one of its rows.
inline row_set rotated_rows(
  int n, int dim, std::uint32_t seed, long id_base = 0, row_set const* copies_of = nullptr)
{
  std::mt19937 gen(seed);
  std::normal_distribution<double> normal(0.0, 1.0);
  auto const d = static_cast<std::size_t>(dim);
  std::vector<double> q(d * d);
  for (auto& v : q) {
    v = normal(gen);
  }
  for (std::size_t i = 0; i < d; ++i) {
    for (std::size_t j = 0; j < i; ++j) {
      double dot = 0;
      for (std::size_t c = 0; c < d; ++c) {
        dot += q[i * d + c] * q[j * d + c];
      }
      for (std::size_t c = 0; c < d; ++c) {
        q[i * d + c] -= dot * q[j * d + c];
      }
    }
    double len = 0;
    for (std::size_t c = 0; c < d; ++c) {
      len += q[i * d + c] * q[i * d + c];
    }
    len = std::sqrt(len);
    for (std::size_t c = 0; c < d; ++c) {
      q[i * d + c] /= len;
    }
  }
  std::vector<double> centres(64 * d);
  for (auto& v : centres) {
    v = normal(gen);
  }
  std::uniform_int_distribution<int> pick(0, 63);
  row_set out;
  out.dim = dim;
  out.values.resize(static_cast<std::size_t>(n) * d);
  std::vector<double> x(d);
  for (int i = 0; i < n; ++i) {
    out.ids.push_back(id_base + i);
    if (copies_of != nullptr && i % 3 == 0) {
      std::uniform_int_distribution<std::size_t> from(0, copies_of->size() - 1);
      std::copy_n(
        copies_of->row(from(gen)), d, out.values.data() + static_cast<std::size_t>(i) * d);
      continue;
    }
    auto const c = static_cast<std::size_t>(pick(gen));
    for (std::size_t j = 0; j < d; ++j) {
      x[j] = centres[c * d + j] + 0.3 * normal(gen);
    }
    for (std::size_t j = 0; j < d; ++j) {
      double v = 0;
      for (std::size_t m = 0; m < d; ++m) {
        v += q[j * d + m] * x[m];
      }
      out.values[static_cast<std::size_t>(i) * d + j] = static_cast<float>(v);
    }
  }
  return out;
}

/// @p count rows of @p rows, evenly spaced, as centroids.
inline row_set spaced_rows(row_set const& rows, int count)
{
  row_set out;
  out.dim = rows.dim;
  for (int c = 0; c < count; ++c) {
    auto const i = static_cast<std::size_t>(c) * rows.size() / static_cast<std::size_t>(count);
    out.ids.push_back(c);
    out.values.insert(out.values.end(), rows.row(i), rows.row(i) + rows.dim);
  }
  return out;
}

inline double fp64_distance(float const* a, float const* b, int dim)
{
  double s = 0.0;
  for (int c = 0; c < dim; ++c) {
    auto const x = static_cast<double>(a[c]) - static_cast<double>(b[c]);
    s += x * x;
  }
  return std::sqrt(s);
}

/// Runs @p body(first, last) over [0, @p n) on up to 16 threads.
template <typename Body>
inline void over_rows_in_threads(std::size_t n, Body const& body)
{
  auto const lanes = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
  std::vector<std::thread> pool;
  for (unsigned t = 0; t < lanes; ++t) {
    pool.emplace_back([&, t] { body(n * t / lanes, n * (t + 1) / lanes); });
  }
  for (auto& thread : pool) {
    thread.join();
  }
}

/// A probe row's FP64 k-th and (k+1)-th nearest distances over all corpus rows, and the ids of the
/// corpus rows nearer than the k-th by more than FP32 rounding: every right answer holds them.
struct fp64_kth {
  double kth{0.0};
  double next{0.0};
  std::vector<long> nearer;
};

/// FP32 rounding of a distance near @p d, as the checks below allow it.
inline double fp32_slack(double d) { return d * 2e-6 + 2e-7; }

/// For each probe row, its fp64_kth over all corpus rows, from direct differences.
inline std::vector<fp64_kth> reference_kth(row_set const& corpus, row_set const& probe, int k)
{
  std::vector<fp64_kth> out(probe.size());
  over_rows_in_threads(probe.size(), [&](std::size_t first, std::size_t last) {
    std::vector<std::pair<double, std::size_t>> dist(corpus.size());
    for (auto i = first; i < last; ++i) {
      for (std::size_t j = 0; j < corpus.size(); ++j) {
        dist[j] = {fp64_distance(probe.row(i), corpus.row(j), corpus.dim), j};
      }
      std::nth_element(dist.begin(), dist.begin() + k, dist.end());
      auto const kth = std::max_element(dist.begin(), dist.begin() + k)->first;
      out[i].kth     = kth;
      out[i].next    = dist[static_cast<std::size_t>(k)].first;
      for (auto it = dist.begin(); it != dist.begin() + k; ++it) {
        if (it->first < kth - fp32_slack(kth)) { out[i].nearer.push_back(corpus.ids[it->second]); }
      }
      std::sort(out[i].nearer.begin(), out[i].nearer.end());
    }
  });
  return out;
}

/// Row positions by id.
inline std::map<long, std::size_t> position_of(row_set const& rows)
{
  std::map<long, std::size_t> out;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    out[rows.ids[i]] = i;
  }
  return out;
}

/// Probe rows of @p answer (left_id, right_id, ...) that do not hold k distinct neighbours each
/// within the FP64 k-th distance, up to FP32 rounding, among them every corpus row nearer than the
/// k-th by more than that; also a probe row missing from it.
inline std::size_t rows_not_nearest(std::vector<std::vector<std::string>> const& answer,
                                    row_set const& corpus,
                                    row_set const& probe,
                                    std::vector<fp64_kth> const& kth,
                                    int k)
{
  auto const at_corpus = position_of(corpus);
  auto const at_probe  = position_of(probe);
  std::map<long, std::vector<long>> by_row;
  for (auto const& r : answer) {
    by_row[std::stol(r.at(0))].push_back(std::stol(r.at(1)));
  }
  std::size_t bad = by_row.size() == probe.size() ? 0 : 1;
  for (auto& [left, right] : by_row) {
    std::sort(right.begin(), right.end());
    bool ok = right.size() == static_cast<std::size_t>(k) &&
              std::adjacent_find(right.begin(), right.end()) == right.end() &&
              at_probe.count(left) > 0;
    if (ok) {
      auto const& want = kth[at_probe.at(left)];
      auto const p     = at_probe.at(left);
      for (auto const id : right) {
        ok = ok && at_corpus.count(id) > 0 &&
             fp64_distance(probe.row(p), corpus.row(at_corpus.at(id)), corpus.dim) <=
               want.kth * (1 + 1e-6) + 1e-7;
      }
      ok = ok && std::includes(right.begin(), right.end(), want.nearer.begin(), want.nearer.end());
    }
    bad += ok ? 0 : 1;
  }
  return bad;
}

/// Reported pairs of @p answer (left_id, right_id, distance) whose distance is farther from the
/// FP64 one than both rows' half rounding errors |x - half(x)| allow, with the documented relative
/// widening (half_interval_widening()) and FP32 rounding.
inline std::size_t distances_past_rounding(std::vector<std::vector<std::string>> const& answer,
                                           row_set const& corpus,
                                           row_set const& probe)
{
  auto const error_of = [](float const* x, int dim) {
    double s = 0.0;
    for (int c = 0; c < dim; ++c) {
      auto const r = static_cast<double>(x[c]) - static_cast<double>(to_half(x[c]));
      s += r * r;
    }
    return std::sqrt(s);
  };
  auto const at_corpus = position_of(corpus);
  auto const at_probe  = position_of(probe);
  auto const widening  = static_cast<double>(sirius::vss::half_interval_widening(corpus.dim));
  std::size_t off      = 0;
  for (auto const& r : answer) {
    auto const* q   = probe.row(at_probe.at(std::stol(r.at(0))));
    auto const* x   = corpus.row(at_corpus.at(std::stol(r.at(1))));
    auto const want = fp64_distance(q, x, corpus.dim);
    auto const room = (error_of(q, corpus.dim) + error_of(x, corpus.dim)) * (1 + widening) +
                      want * (widening + 1e-6) + 1e-7;
    off += std::abs(std::stod(r.at(2)) - want) > room ? 1 : 0;
  }
  return off;
}

/// The general mode forced for a scanned corpus, set while the returned object lives: a self-join's
/// probe read by a scan of its own, or with @p routes one scan for both sides, the rows carrying
/// their routing.
inline std::unique_ptr<scoped_env> general_mode_env(bool routes)
{
  auto env = std::make_unique<scoped_env>();
  env->set("SIRIUS_VSS_TIER_HALF", "2");
  env->set("SIRIUS_VSS_HALF_FROM_TABLE", "1");
  env->set("SIRIUS_VSS_HALF_ROUTES", routes ? "1" : "0");
  if (routes) { env->set("SIRIUS_VSS_SELF_JOIN_SHARE", "1"); }
  return env;
}

/// Rows of @p dim integers: @p n_centres centres of base + U{0..8} a component, each row its
/// centre moved by -1, 0 or +1 (1/8, 3/4, 1/8) a component, every 40th row a copy of the row
/// before it. Squared distances are integers, exact in FP32 by any order of the sums, so an
/// integer radius squared sits exactly on many of them. Past 2048 half precision holds only even
/// integers, so the odd components round; below it every component is exact in half.
inline row_set integer_rows(
  int n, int dim, int n_centres, float base, std::uint32_t seed, long id_base = 0)
{
  std::mt19937 gen(seed);
  std::uniform_int_distribution<int> centre_value(0, 8), move(0, 7), pick(0, n_centres - 1);
  auto const d = static_cast<std::size_t>(dim);
  std::vector<float> centres(static_cast<std::size_t>(n_centres) * d);
  for (auto& v : centres) {
    v = base + static_cast<float>(centre_value(gen));
  }
  row_set out;
  out.dim = dim;
  out.values.resize(static_cast<std::size_t>(n) * d);
  for (int i = 0; i < n; ++i) {
    out.ids.push_back(id_base + i);
    auto* row = out.values.data() + static_cast<std::size_t>(i) * d;
    if (i % 40 == 39) {
      std::copy_n(row - d, d, row);
      continue;
    }
    auto const c = static_cast<std::size_t>(pick(gen));
    for (std::size_t j = 0; j < d; ++j) {
      auto const m = move(gen);
      row[j]       = centres[c * d + j] + (m == 0 ? -1.f : m == 7 ? 1.f : 0.f);
    }
  }
  return out;
}

/// @p rows with @p offset added to every component.
inline row_set offset_rows(row_set rows, float offset)
{
  for (auto& v : rows.values) {
    v += offset;
  }
  return rows;
}

/// @p rows with every 50th row a copy of the row before it.
inline row_set with_duplicates(row_set rows)
{
  auto const d = static_cast<std::size_t>(rows.dim);
  for (std::size_t i = 49; i < rows.size(); i += 50) {
    std::copy_n(rows.values.data() + (i - 1) * d, d, rows.values.data() + i * d);
  }
  return rows;
}

}  // namespace sirius::test::vector_join
