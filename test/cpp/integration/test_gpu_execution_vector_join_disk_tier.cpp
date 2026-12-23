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
 * @file test_gpu_execution_vector_join_disk_tier.cpp
 * @brief Top-k vector joins over a scanned corpus, in memory and read back from disk, against
 *        nearest neighbours computed on the host in FP64.
 *
 * An approximate join answers with the k nearest rows of the clusters a probe row goes to. The
 * reference is that answer: rows labelled and routed on the host, then ranked over the rows of
 * those clusters alone. No answer here is compared with another path of the join.
 */

#include <catch.hpp>
#include <duckdb.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <utils/sirius_test_env.hpp>
#include <utils/transparent_execution_test_utils.hpp>
#include <utils/vector_join_test_utils.hpp>
#include <vss/spilled_read.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace sirius::test::vector_join;

namespace {

enum class score_kind { l2, cosine, inner_product };

/// The FP64 score of rows @p a and @p b, smaller is nearer: the L2 distance, the cosine distance,
/// or the negated inner product.
double fp64_score(score_kind kind, float const* a, float const* b, int dim)
{
  if (kind == score_kind::l2) { return fp64_distance(a, b, dim); }
  double ab = 0.0, aa = 0.0, bb = 0.0;
  for (int c = 0; c < dim; ++c) {
    ab += static_cast<double>(a[c]) * b[c];
    aa += static_cast<double>(a[c]) * a[c];
    bb += static_cast<double>(b[c]) * b[c];
  }
  return kind == score_kind::cosine ? 1.0 - ab / std::sqrt(aa * bb) : -ab;
}

/// The @p centroids of @p row, nearest first, with their squared FP64 distances.
std::vector<std::pair<double, int>> ranked_centroids(float const* row, row_set const& centroids)
{
  std::vector<std::pair<double, int>> out;
  for (std::size_t c = 0; c < centroids.size(); ++c) {
    auto const d = fp64_distance(row, centroids.row(c), centroids.dim);
    out.emplace_back(d * d, static_cast<int>(c));
  }
  std::sort(out.begin(), out.end());
  return out;
}

/// @p rows without those whose label or whose @p n_probes clusters hang on a tie, or, unless they
/// are @p integers (exact in FP32), on the rounding of an FP32 distance: the join may route such a
/// row either way. Ids are kept, so they leave gaps.
row_set clear_of_boundaries(row_set const& rows,
                            row_set const& centroids,
                            std::size_t n_probes,
                            bool integers)
{
  auto const squared_norm = [&](float const* x) {
    return std::inner_product(x, x + rows.dim, x, 0.0);
  };
  double widest = 0.0;
  for (std::size_t c = 0; c < centroids.size(); ++c) {
    widest = std::max(widest, squared_norm(centroids.row(c)));
  }
  std::vector<char> clear(rows.size());
  over_rows_in_threads(rows.size(), [&](std::size_t first, std::size_t last) {
    for (auto i = first; i < last; ++i) {
      auto const ranked = ranked_centroids(rows.row(i), centroids);
      auto const slack  = integers ? 0.5 : 1e-5 * (squared_norm(rows.row(i)) + widest);
      clear[i] =
        ranked[1].first - ranked[0].first > slack &&
        (n_probes == ranked.size() || ranked[n_probes].first - ranked[n_probes - 1].first > slack);
    }
  });
  row_set out;
  out.dim = rows.dim;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    if (clear[i] == 0) { continue; }
    out.ids.push_back(rows.ids[i]);
    out.values.insert(out.values.end(), rows.row(i), rows.row(i) + rows.dim);
  }
  return out;
}

/// The right answer of a top-k join, computed on the host: each corpus row's cluster, each probe
/// row's clusters, and its nearest corpus rows within them for each k asked for.
struct host_answer {
  score_kind kind;
  std::vector<int> label;                   // per corpus row
  std::vector<std::vector<char>> probed;    // per probe row and cluster
  std::vector<std::vector<fp64_kth>> at_k;  // per k asked for and probe row
};

/// The answer for @p ks (ascending) through each probe row's @p n_probes nearest @p centroids; the
/// exact join's with no centroids.
host_answer answer_on_host(score_kind kind,
                           row_set const& corpus,
                           row_set const& probe,
                           row_set const& centroids,
                           std::size_t n_probes,
                           std::vector<int> const& ks)
{
  host_answer out;
  out.kind             = kind;
  bool const clustered = centroids.size() > 0;
  out.label.assign(corpus.size(), 0);
  out.probed.assign(probe.size(), std::vector<char>(std::max<std::size_t>(centroids.size(), 1), 0));
  if (clustered) {
    over_rows_in_threads(corpus.size(), [&](std::size_t first, std::size_t last) {
      for (auto i = first; i < last; ++i) {
        out.label[i] = ranked_centroids(corpus.row(i), centroids).front().second;
      }
    });
  }
  out.at_k.assign(ks.size(), std::vector<fp64_kth>(probe.size()));
  auto const depth = static_cast<std::ptrdiff_t>(ks.back());
  std::vector<char> enough(probe.size());
  over_rows_in_threads(probe.size(), [&](std::size_t first, std::size_t last) {
    std::vector<std::pair<double, long>> near;
    for (auto i = first; i < last; ++i) {
      if (clustered) {
        auto const ranked = ranked_centroids(probe.row(i), centroids);
        for (std::size_t p = 0; p < n_probes; ++p) {
          out.probed[i][static_cast<std::size_t>(ranked[p].second)] = 1;
        }
      } else {
        out.probed[i][0] = 1;
      }
      near.clear();
      for (std::size_t j = 0; j < corpus.size(); ++j) {
        if (out.probed[i][static_cast<std::size_t>(out.label[j])] == 0) { continue; }
        near.emplace_back(fp64_score(kind, probe.row(i), corpus.row(j), corpus.dim), corpus.ids[j]);
      }
      enough[i] = static_cast<std::ptrdiff_t>(near.size()) > depth;
      if (enough[i] == 0) { continue; }
      std::partial_sort(near.begin(), near.begin() + depth, near.end());
      for (std::size_t n = 0; n < ks.size(); ++n) {
        auto& at       = out.at_k[n][i];
        auto const kth = near[static_cast<std::size_t>(ks[n]) - 1].first;
        at.kth         = kth;
        for (int r = 0; r < ks[n]; ++r) {
          auto const& [d, id] = near[static_cast<std::size_t>(r)];
          if (d < kth - fp32_slack(std::abs(kth))) { at.nearer.push_back(id); }
        }
        std::sort(at.nearer.begin(), at.nearer.end());
      }
    }
  });
  // Every probe row must find more than the largest k in its clusters, or its answer is shorter.
  REQUIRE(std::find(enough.begin(), enough.end(), 0) == enough.end());
  return out;
}

/// What is wrong with an answer (left_id, right_id, score), in rows and pairs.
struct answer_faults {
  std::size_t rows_wrong{0};     ///< probe rows without k distinct neighbours, or not the nearest
  std::size_t pairs_outside{0};  ///< pairs whose corpus row is in no cluster the probe row goes to
  std::size_t scores_off{0};     ///< pairs whose reported score is not the FP64 one
};

/// @p answer for the @p nth k of @p want. A score may be off by FP32 rounding; an L2 one, unless
/// @p fp32_scores, by both rows' rounding to half precision too.
answer_faults check_answer(std::vector<std::vector<std::string>> const& answer,
                           row_set const& corpus,
                           row_set const& probe,
                           host_answer const& want,
                           std::size_t nth,
                           int k,
                           bool fp32_scores)
{
  auto const at_corpus = position_of(corpus);
  auto const at_probe  = position_of(probe);
  auto const& kth      = want.at_k[nth];
  answer_faults out;
  std::map<long, std::vector<long>> by_row;
  std::vector<double> farthest(probe.size(), -std::numeric_limits<double>::infinity());
  for (auto const& r : answer) {
    auto const left = std::stol(r.at(0)), right = std::stol(r.at(1));
    auto const p = at_probe.at(left), c = at_corpus.at(right);
    by_row[left].push_back(right);
    out.pairs_outside += want.probed[p][static_cast<std::size_t>(want.label[c])] == 0 ? 1 : 0;
    auto const score = fp64_score(want.kind, probe.row(p), corpus.row(c), corpus.dim);
    farthest[p]      = std::max(farthest[p], score);
    if (fp32_scores) {
      auto const reported =
        want.kind == score_kind::inner_product ? -std::stod(r.at(2)) : std::stod(r.at(2));
      out.scores_off += std::abs(reported - score) > std::abs(score) * 1e-5 + 1e-5 ? 1 : 0;
    }
  }
  if (!fp32_scores) { out.scores_off = distances_past_rounding(answer, corpus, probe); }
  out.rows_wrong = probe.size() - by_row.size();
  for (auto& [left, right] : by_row) {
    auto const p = at_probe.at(left);
    std::sort(right.begin(), right.end());
    bool const ok =
      right.size() == static_cast<std::size_t>(k) &&
      std::adjacent_find(right.begin(), right.end()) == right.end() &&
      farthest[p] <= kth[p].kth + fp32_slack(std::abs(kth[p].kth)) &&
      std::includes(right.begin(), right.end(), kth[p].nearer.begin(), kth[p].nearer.end());
    out.rows_wrong += ok ? 0 : 1;
  }
  return out;
}

/// @p n rows of width 64 around 64 centres near (8, ..., 8), where half precision's spacing is
/// 2^-7: a row's rounding error is of the order of the gaps between its neighbours' distances, so
/// near its k-th many pairs are ordered by their FP32 rows alone. Every 50th row is a copy of the
/// row before it, and 300 consecutive rows are copies of one, more than the largest k here.
row_set crowded_rows(int n, std::uint32_t seed)
{
  auto rows    = offset_rows(with_duplicates(rotated_rows(n, 64, seed)), 8.f);
  auto const d = static_cast<std::ptrdiff_t>(rows.dim);
  for (std::ptrdiff_t i = 1001; i < 1300; ++i) {
    std::copy_n(rows.values.begin() + 1000 * d, d, rows.values.begin() + i * d);
  }
  return rows;
}

/// @p n rows of width 128 around 64 centres drawn from @p seed, component c of centre and row
/// scaled by exp(-c / 16): the first few components carry most of each distance, and the last are
/// thousandths of them. The rows themselves are drawn from @p row_seed.
row_set decaying_rows(int n, std::uint32_t seed, std::uint32_t row_seed, long id_base = 0)
{
  constexpr std::size_t d = 128;
  std::mt19937 centre_gen(seed), gen(row_seed);
  std::normal_distribution<double> normal(0.0, 1.0);
  std::uniform_int_distribution<std::size_t> pick(0, 63);
  std::vector<double> centres(64 * d);
  for (auto& v : centres) {
    v = normal(centre_gen);
  }
  row_set out;
  out.dim = static_cast<int>(d);
  for (int i = 0; i < n; ++i) {
    out.ids.push_back(id_base + i);
    auto const centre = pick(gen);
    for (std::size_t c = 0; c < d; ++c) {
      auto const v = centres[centre * d + c] + 0.3 * normal(gen);
      out.values.push_back(static_cast<float>(v * std::exp(-static_cast<double>(c) / 16.0)));
    }
  }
  return out;
}

/// A session whose corpora come to a join in chunks of 256 KB and whose probe blocks hold 3,000
/// rows; with @p disk each corpus chunk is written to disk before every staging of it
/// (SIRIUS_VSS_TEST_CORPUS_TO_DISK), so that a join reads it back from its file.
class small_chunk_session {
 public:
  small_chunk_session(std::string const& name, bool disk) : _scratch(name), _disk(disk)
  {
    _vars.set("SIRIUS_VECTOR_JOIN_PHASE_DEBUG", "1");
    _vars.set("SIRIUS_VSS_PROBE_BLOCK_ROWS", std::to_string(kBlockRows));
    if (disk) { _vars.set("SIRIUS_VSS_TEST_CORPUS_TO_DISK", "1"); }
    auto const dir = _scratch.path() / "disk";
    std::filesystem::create_directories(dir);
    _env = std::make_unique<sirius::test::shared_test_env>(
      disk ? write_block_rows_yaml(_scratch, 2000000000, 1000000000, dir.string())
           : write_block_rows_yaml(_scratch, 4000000000, 4000000000, ""));
    _con = std::make_unique<duckdb::Connection>(_env->make_connection());
    ok_rows(*_con,
            "ATTACH " + _scratch.file_literal(name + ".db") + " AS " + name +
              " (ROW_GROUP_SIZE 2048, STORAGE_VERSION 'v1.4.0');");
    ok_rows(*_con, "USE " + name + ";");
    ok_rows(*_con, "SET scan_task_batch_size = 262144;");
    ok_rows(*_con, "SET concat_batch_bytes = 262144;");
  }

  static constexpr int kBlockRows = 3000;

  [[nodiscard]] duckdb::Connection& con() { return *_con; }
  [[nodiscard]] sirius::test::scratch_dir const& scratch() const { return _scratch; }

  /// The answer of @p sql, having checked that it took @p probe_rows rows in several blocks over a
  /// corpus of several chunks, each block reading several of them, from disk if the session does.
  [[nodiscard]] tier_answer run(std::string const& sql, std::size_t probe_rows)
  {
    auto const before      = sirius::test::get_vector_join_pair_stats(*_con);
    auto const blocks      = sirius::test::get_vector_join_block_stats(*_con).attempts;
    auto const disk_before = sirius::vss::spilled_read_timers().bytes.load();
    auto answer            = run_with_log(*_con, sql);
    auto const after       = sirius::test::get_vector_join_pair_stats(*_con);
    auto const tried       = sirius::test::get_vector_join_block_stats(*_con).attempts - blocks +
                       after.blocks_built - before.blocks_built;
    CHECK(tried >= (probe_rows + kBlockRows - 1) / kBlockRows);
    CHECK(tried >= 2);
    CHECK(after.corpus_stages - before.corpus_stages >= 3 * tried);
    auto const read_back = sirius::vss::spilled_read_timers().bytes.load() - disk_before;
    if (_disk) {
      CHECK(after.corpus_moved - before.corpus_moved >= 3 * tried);
      CHECK(read_back > 0);
    } else {
      CHECK(read_back == 0);
    }
    return answer;
  }

 private:
  scoped_env _vars;
  sirius::test::scratch_dir _scratch;
  bool _disk;
  std::unique_ptr<sirius::test::shared_test_env> _env;
  std::unique_ptr<duckdb::Connection> _con;
};

std::string top_k_sql(std::string const& probe,
                      std::string const& corpus,
                      int k,
                      std::string const& options,
                      std::string const& score = "distance")
{
  return "SELECT left_id, right_id, " + score + " FROM sirius_knn_join('" + probe + "','vec','" +
         corpus + "','vec', k => " + std::to_string(k) +
         ", left_output_columns => ['id'], right_output_columns => ['id'], probe_source => "
         "'scan', build_source => 'scan', " +
         options + ");";
}

std::string through_clusters(std::string const& p, std::size_t n_probes)
{
  return "search_mode => 'approx', clustering => '" + p + "_c', n_probes => " +
         std::to_string(n_probes);
}

/// The last is past 128, from which a row's candidates are sorted rather than selected from.
std::vector<int> const kTopKs{1, 10, 200};

constexpr int kClusters        = 16;
constexpr std::size_t kNProbes = 4;

}  // namespace

TEST_CASE("an approximate top-k join over a scanned corpus finds the nearest rows of its clusters",
          "[vss][kmeans][approx][disk_tier][isolated_context]")
{
  // The general mode over corpora of rows half precision rounds: the corpus batches hold half rows,
  // and the pairs their rounding leaves open are ordered from FP32 rows read from the table. Two
  // tables, a third of the probe rows copies of corpus rows, and a self-join; rows with exact
  // duplicates (crowded_rows()), and integers, whose distances tie between different rows.
  bool const disk = GENERATE(false, true);
  INFO((disk ? "corpus read from disk" : "corpus in memory"));
  small_chunk_session session(disk ? "approx_topk_disk" : "approx_topk", disk);
  auto& con       = session.con();
  auto const sets = {std::pair{std::string{"crowded"}, crowded_rows(12000, 7001)},
                     std::pair{std::string{"integers"}, integer_rows(12000, 64, 48, 3000.f, 7002)}};
  for (auto const& [name, made] : sets) {
    INFO("data set " << name);
    auto const cents  = spaced_rows(made, kClusters);
    auto const corpus = clear_of_boundaries(made, cents, kNProbes, name == "integers");
    REQUIRE(corpus.size() > made.size() * 3 / 4);
    row_set strangers = name == "crowded" ? offset_rows(rotated_rows(9000, 64, 7003, 1000000), 8.f)
                                          : integer_rows(9000, 64, 48, 3000.f, 7004, 1000000);
    for (std::size_t i = 0; i < strangers.size(); i += 3) {
      std::copy_n(
        corpus.row(i), 64, strangers.values.begin() + static_cast<std::ptrdiff_t>(i * 64));
    }
    auto const probe = clear_of_boundaries(strangers, cents, kNProbes, name == "integers");
    write_rows_table(con, session.scratch(), name + "_corpus", corpus);
    write_rows_table(con, session.scratch(), name + "_probe", probe);
    fit_clustering(con, session.scratch(), name, cents);
    for (bool const self : {false, true}) {
      auto const& left = self ? corpus : probe;
      auto const want  = answer_on_host(score_kind::l2, corpus, left, cents, kNProbes, kTopKs);
      for (std::size_t n = 0; n < kTopKs.size(); ++n) {
        INFO((self ? "self-join" : "two tables") << ", k = " << kTopKs[n]);
        auto const answer =
          session.run(top_k_sql(self ? name + "_corpus" : name + "_probe",
                                name + "_corpus",
                                kTopKs[n],
                                "metric => 'l2', " + through_clusters(name, kNProbes)),
                      left.size());
        CHECK(answer.tier() ==
              "half precision with rounding errors, FP32 rows read from the table");
        // DuckDB stores the integers as ALP, whose FP32 rows the join keeps beside the corpus.
        CHECK((answer.phase_total(" from the table in ") > 0) == (name == "crowded"));
        auto const faults = check_answer(answer.rows, corpus, left, want, n, kTopKs[n], false);
        CHECK(faults.rows_wrong == 0);
        CHECK(faults.pairs_outside == 0);
        CHECK(faults.scores_off == 0);
      }
    }
  }
}

TEST_CASE("a top-k join over half rows of a decaying spectrum finds the nearest rows",
          "[vss][kmeans][approx][disk_tier][isolated_context]")
{
  // The general mode with a block's rows on the host, as it plans them, and kept on the device.
  small_chunk_session session("decaying_topk", false);
  auto& con         = session.con();
  auto const made   = decaying_rows(12000, 7041, 7042);
  auto const cents  = spaced_rows(made, kClusters);
  auto const corpus = clear_of_boundaries(made, cents, kNProbes, false);
  auto const probe =
    clear_of_boundaries(decaying_rows(9000, 7041, 7043, 1000000), cents, kNProbes, false);
  REQUIRE(corpus.size() > made.size() * 3 / 4);
  write_rows_table(con, session.scratch(), "decay_corpus", corpus);
  write_rows_table(con, session.scratch(), "decay_probe", probe);
  fit_clustering(con, session.scratch(), "decay", cents);
  for (bool const self : {false, true}) {
    auto const& left = self ? corpus : probe;
    auto const want  = answer_on_host(score_kind::l2, corpus, left, cents, kNProbes, kTopKs);
    for (bool const on_host : {true, false}) {
      scoped_env rows;
      rows.set("SIRIUS_VSS_BLOCK_ROWS_ON_HOST", on_host ? "1" : "0");
      for (std::size_t n = 0; n < kTopKs.size(); ++n) {
        INFO((self ? "self-join" : "two tables")
             << ", block rows on the " << (on_host ? "host" : "device") << ", k = " << kTopKs[n]);
        auto const answer =
          session.run(top_k_sql(self ? "decay_corpus" : "decay_probe",
                                "decay_corpus",
                                kTopKs[n],
                                "metric => 'l2', " + through_clusters("decay", kNProbes)),
                      left.size());
        CHECK(answer.tier() ==
              "half precision with rounding errors, FP32 rows read from the table");
        CHECK((answer.log.find("block rows to host") != std::string::npos) == on_host);
        // A row's nearest in a self-join is itself, at distance 0, which leaves nothing open.
        if (!self || kTopKs[n] > 1) { CHECK(answer.phase_total(" from the table in ") > 0); }
        auto const faults = check_answer(answer.rows, corpus, left, want, n, kTopKs[n], false);
        CHECK(faults.rows_wrong == 0);
        CHECK(faults.pairs_outside == 0);
        CHECK(faults.scores_off == 0);
      }
    }
  }
}

TEST_CASE("a cluster-ordered top-k self-join finds the nearest rows of its clusters",
          "[vss][kmeans][approx][disk_tier][isolated_context]")
{
  // The self-join whose rows carry their routing: the probe blocks are the corpus scan's half rows
  // in cluster order. As above, in memory and with the corpus read back from disk.
  bool const disk = GENERATE(false, true);
  INFO((disk ? "corpus read from disk" : "corpus in memory"));
  small_chunk_session session(disk ? "routed_topk_disk" : "routed_topk", disk);
  scoped_env routes;
  routes.set("SIRIUS_VSS_SELF_JOIN_SHARE", "1");
  routes.set("SIRIUS_VSS_HALF_ROUTES", "1");
  auto& con       = session.con();
  auto const sets = {std::pair{std::string{"crowded"}, crowded_rows(12000, 7011)},
                     std::pair{std::string{"integers"}, integer_rows(12000, 64, 48, 3000.f, 7012)}};
  for (auto const& [name, made] : sets) {
    INFO("data set " << name);
    auto const cents = spaced_rows(made, kClusters);
    auto const rows  = clear_of_boundaries(made, cents, kNProbes, name == "integers");
    REQUIRE(rows.size() > made.size() * 3 / 4);
    write_rows_table(con, session.scratch(), name + "_corpus", rows);
    fit_clustering(con, session.scratch(), name, cents);
    auto const want = answer_on_host(score_kind::l2, rows, rows, cents, kNProbes, kTopKs);
    for (std::size_t n = 0; n < kTopKs.size(); ++n) {
      INFO("k = " << kTopKs[n]);
      auto const answer =
        session.run(top_k_sql(name + "_corpus",
                              name + "_corpus",
                              kTopKs[n],
                              "metric => 'l2', " + through_clusters(name, kNProbes)),
                    rows.size());
      CHECK(answer.tier().find("rows carry their routing") != std::string::npos);
      auto const faults = check_answer(answer.rows, rows, rows, want, n, kTopKs[n], false);
      CHECK(faults.rows_wrong == 0);
      CHECK(faults.pairs_outside == 0);
      CHECK(faults.scores_off == 0);
    }
  }
}

TEST_CASE("an exact top-k join over a scanned corpus on disk finds the nearest rows",
          "[vss][disk_tier][isolated_context]")
{
  // Brute force, so that the join searches the scan's own batches rather than lists built over
  // them.
  small_chunk_session session("exact_topk_disk", true);
  scoped_env path;
  path.set("SIRIUS_VSS_ACCESS_PATH", "brute");
  auto& con         = session.con();
  auto const corpus = crowded_rows(12000, 7021);
  auto probe        = offset_rows(rotated_rows(6000, 64, 7022, 1000000), 8.f);
  for (std::size_t i = 0; i < probe.size(); i += 3) {
    std::copy_n(corpus.row(i), 64, probe.values.begin() + static_cast<std::ptrdiff_t>(i * 64));
  }
  write_rows_table(con, session.scratch(), "exact_corpus", corpus);
  write_rows_table(con, session.scratch(), "exact_probe", probe);
  for (bool const self : {false, true}) {
    auto const& left = self ? corpus : probe;
    auto const want  = answer_on_host(score_kind::l2, corpus, left, {}, 0, kTopKs);
    for (std::size_t n = 0; n < kTopKs.size(); ++n) {
      INFO((self ? "self-join" : "two tables") << ", k = " << kTopKs[n]);
      auto const answer = session.run(
        top_k_sql(
          self ? "exact_corpus" : "exact_probe", "exact_corpus", kTopKs[n], "metric => 'l2'"),
        left.size());
      auto const faults = check_answer(answer.rows, corpus, left, want, n, kTopKs[n], true);
      CHECK(faults.rows_wrong == 0);
      CHECK(faults.scores_off == 0);
    }
  }
}

TEST_CASE(
  "cosine and inner product top-k joins through every cluster of a scanned corpus are exact",
  "[vss][kmeans][approx][disk_tier][isolated_context]")
{
  // The rows are labelled by the join as it scans them. Through every cluster the answer is the
  // exact one whatever a row's label, so the reference needs no routing of its own.
  bool const disk = GENERATE(false, true);
  INFO((disk ? "corpus read from disk" : "corpus in memory"));
  small_chunk_session session(disk ? "angular_topk_disk" : "angular_topk", disk);
  auto& con         = session.con();
  auto const corpus = with_duplicates(rotated_rows(12000, 64, 7031));
  auto const probe  = rotated_rows(6000, 64, 7032, 1000000, &corpus);
  write_rows_table(con, session.scratch(), "ang_corpus", corpus);
  write_rows_table(con, session.scratch(), "ang_probe", probe);
  fit_clustering(con, session.scratch(), "ang", spaced_rows(corpus, kClusters));
  struct metric_case {
    score_kind kind;
    std::string options, score;
  };
  for (auto const& m :
       {metric_case{
          score_kind::cosine, "metric => 'cosine', output_type => 'distance'", "distance"},
        metric_case{score_kind::inner_product, "metric => 'ip'", "similarity"}}) {
    INFO(m.options);
    auto const want = answer_on_host(m.kind, corpus, probe, {}, 0, kTopKs);
    for (std::size_t n = 0; n < kTopKs.size(); ++n) {
      INFO("k = " << kTopKs[n]);
      auto const answer =
        session.run(top_k_sql("ang_probe",
                              "ang_corpus",
                              kTopKs[n],
                              m.options + ", " + through_clusters("ang", kClusters),
                              m.score),
                    probe.size());
      auto const faults = check_answer(answer.rows, corpus, probe, want, n, kTopKs[n], true);
      CHECK(faults.rows_wrong == 0);
      CHECK(faults.scores_off == 0);
    }
  }
}
