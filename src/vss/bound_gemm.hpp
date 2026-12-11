/*
 * Copyright 2025, Sirius Contributors.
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

#include "vss/exact_rows.hpp"

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <atomic>
#include <memory>
#include <cuda/stream>

#include <cstdint>
#include <vector>

// A GEMM whose epilogue keeps only the pairs under a per-row bound. A ranked search that writes
// every score and then selects from them moves m x n x 12 bytes for m x k answers; with a bound
// that already sits near each row's k-th distance, almost every score is rejected inside the SM
// and the search becomes bound by the tensor cores instead of by memory.
namespace sirius::vss {

/// (probe row, corpus id, squared distance) triples appended by the bound-filtered search.
struct bound_candidates {
  bound_candidates(int64_t capacity, ::cuda::stream_ref stream, rmm::device_async_resource_ref mr);

  rmm::device_uvector<int32_t> rows;
  rmm::device_uvector<int64_t> ids;
  rmm::device_uvector<float> distances;
  /// Pairs that passed, including any that did not fit: count > capacity() means the buffer
  /// overflowed and the triples past capacity() were dropped.
  rmm::device_uvector<unsigned long long> count;

  int64_t capacity() const { return static_cast<int64_t>(rows.size()); }
};

/// True when bound_filter_int8 can search vectors of this width: a multiple of 16, at most 15,360
/// when an FP32 re-score answers (@p rescored, INT8 codes), at most 256 when the filter's own
/// distances are the answer (lossless byte rows: they must be exact floats).
bool bound_filter_int8_supports(int64_t dim, bool rescored);

/**
 * @brief Append every pair (rows[i], j) whose squared L2 distance is <= bound[rows[i]].
 *
 * @p x is the slice, @p n rows of shifted int8 (value - 128) with int32 squared norms @p x_sq;
 * @p probe and @p probe_sq are the whole probe side in the same encoding, read through @p rows
 * (m probe rows). Dots are exact int32, so the distances are exact. A passing pair is appended
 * as (rows[i], id, distance) with id = id_map[j] when @p id_map is given, else id_base + j.
 */
void bound_filter_int8(int8_t const* x,
                       int32_t const* x_sq,
                       int64_t n,
                       int64_t id_base,
                       int64_t const* id_map,
                       int8_t const* probe,
                       int32_t const* probe_sq,
                       int64_t const* rows,
                       int64_t m,
                       int64_t dim,
                       float const* bound,
                       bound_candidates& out,
                       ::cuda::stream_ref stream);

/// One slice of a grouped bounded search: probe rows @p rows (@p m of them) against @p n corpus
/// rows starting at @p x, with norms @p x_sq and ids id_base + j (or id_map[j]).
struct bound_slice {
  void const* x;
  void const* x_sq;
  int64_t n;
  int64_t id_base;
  int64_t const* id_map;
  int64_t const* rows;
  int64_t m;
};

/**
 * @brief Two-stage bounded FP16 search: stage 1 screens each pair on a few components that carry
 * most of the rows' spread -- the half copies of their projections onto principal directions
 * (vss::pca_rotation), set with set_probe() and set_corpus() -- under a limit of their own; stage
 * 2 computes the full-width distance of each survivor from the half rows themselves and applies
 * the one-stage filter's test, so the pairs appended are the one-stage filter's up to the FP32
 * summation order of pairs at the limit.
 *
 * Stage 1 drops no pair within the bound. The probe-side limit (set_probe) is
 * float16_bound_limit over the projections: their norms, their errors e' (pca_rotation's class
 * comment) and the corpus chunk's largest e' and projection norm, at the prefix's width w. A pair
 * whose rows are within distance r has projections within r + e'_q + e'_x, so the projections'
 * squared distance is within (r + e'_q + e'_x)^2, and stage 1's FP32 value of it, from the
 * projections' norms and dot over w terms, within 2 w u (|h'_q| + max |h'_x|)^2 more (u = 2^-24;
 * twice the textbook bound, as for the full width, for the tensor cores' unspecified order): the
 * terms float16_bound_limit adds.
 *
 * Rows whose full-width limit is infinite take no part in stage 1 and are searched one-stage. A
 * launch of fewer than min_pairs() pairs, one the few-rows kernel takes, one with a nonzero slack
 * or with corpus rows outside the chunk set_corpus() names runs one-stage. Stage 1 appends to a
 * scratch buffer of kScratch pairs, a launch at most kPiecePairs pairs at a time; a piece with
 * more survivors is searched again one-stage (gated on the device). Once the survivors are more
 * than 1/kOffRatio of the finite-limit pairs screened over at least two launches the filter
 * switches itself off: past that, stage 2 costs more than stage 1 saves. Each filter decides for
 * itself; a join makes one per probe block.
 */
class f16_prefix_filter {
 public:
  static constexpr int64_t kMinPairs   = int64_t{4} << 20;
  static constexpr int64_t kPiecePairs = int64_t{1} << 29;
  static constexpr int64_t kScratch    = int64_t{1} << 22;
  static constexpr int64_t kOffRatio   = 128;

  /// @p width components first, a multiple of 16.
  f16_prefix_filter(int64_t width,
                    rmm::cuda_stream_view stream,
                    rmm::device_async_resource_ref mr,
                    int64_t min_pairs     = kMinPairs,
                    int64_t scratch_pairs = kScratch);
  ~f16_prefix_filter();
  f16_prefix_filter(f16_prefix_filter const&)            = delete;
  f16_prefix_filter& operator=(f16_prefix_filter const&) = delete;

  /// The probe side, indexed as the probe rows are: the projections' half copies (width() wide),
  /// their FP32 norms, and each row's stage-1 limit.
  void set_probe(std::uint16_t const* rows, float const* sq, float const* limit);
  /// The corpus chunk the next launches read: its @p n half rows from @p half_rows, @p dim wide,
  /// and their projections' half copies and norms.
  void set_corpus(std::uint16_t const* half_rows,
                  int64_t n,
                  int64_t dim,
                  std::uint16_t const* prefix_rows,
                  float const* prefix_sq);
  void clear_corpus();

  [[nodiscard]] int64_t width() const { return _width; }
  [[nodiscard]] int64_t min_pairs() const { return _min_pairs; }
  /// Whether a launch of @p pairs pairs over rows @p dim wide runs in two stages (and counts the
  /// launches that do not).
  [[nodiscard]] bool wants(int64_t pairs, int64_t dim);
  /// The row of the corpus chunk at which @p n half rows from @p x start, when they lie in it.
  [[nodiscard]] bool locate(void const* x, int64_t n, int64_t& first) const;

  struct totals {
    /// Device side: stage-1 survivors, finite-limit pairs screened, two-stage launch pieces,
    /// pieces redone in one stage, pairs stage 2 kept, and (row, slice) pairs routed one-stage for
    /// an infinite limit.
    int64_t survivors{0}, pairs{0}, launches{0}, redone{0}, kept{0}, infinite_rows{0};
    /// Host side: launches left one-stage under min_pairs(), after the switch-off, and for want
    /// of a probe, a chunk or rows inside it.
    int64_t below_threshold{0}, after_off{0}, elsewhere{0};
    bool off{false};
  };
  /// The launches so far (waits for them).
  [[nodiscard]] totals counts();

  /// Internal to bound_filter_f16 / bound_filter_group.
  bound_candidates& scratch();
  unsigned long long* stats();
  unsigned long long* launch_infinite() { return stats() + 6; }
  void launched(rmm::cuda_stream_view stream);
  [[nodiscard]] std::uint16_t const* probe_prefix_rows() const { return _probe_rows; }
  [[nodiscard]] float const* probe_prefix_sq() const { return _probe_sq; }
  [[nodiscard]] float const* probe_prefix_limit() const { return _probe_limit; }
  [[nodiscard]] std::uint16_t const* corpus_prefix_rows() const { return _prefix_rows; }
  [[nodiscard]] float const* corpus_prefix_sq() const { return _prefix_sq; }

 private:
  int64_t _width;
  int64_t _min_pairs;
  int64_t _scratch_pairs;
  rmm::cuda_stream_view _stream;
  rmm::device_async_resource_ref _mr;
  std::uint16_t const* _probe_rows{nullptr};
  float const* _probe_sq{nullptr};
  float const* _probe_limit{nullptr};
  std::uint16_t const* _half_base{nullptr};
  int64_t _corpus_n{0};
  int64_t _dim{0};
  std::uint16_t const* _prefix_rows{nullptr};
  float const* _prefix_sq{nullptr};
  bool _off{false};
  int64_t _below_threshold{0}, _after_off{0}, _elsewhere{0};
  std::unique_ptr<bound_candidates> _scratch;
  std::unique_ptr<rmm::device_uvector<unsigned long long>> _stats;
  unsigned long long* _host_stats{nullptr};
  void* _event{nullptr};
  bool _copy_pending{false};
};

/**
 * @brief bound_filter_int8 (or, with @p f16, bound_filter_f16 with no slack) over many slices in
 * a handful of launches -- one per kernel shape -- instead of one per slice: a batch of few probe
 * rows spread over many clusters makes thousands of slices, each too small to amortize a launch.
 * Every slice's buffers must stay valid until the launches complete.
 */
void bound_filter_group(std::vector<bound_slice> const& slices,
                        bool f16,
                        void const* probe,
                        void const* probe_sq,
                        int64_t dim,
                        float const* bound,
                        bound_candidates& out,
                        ::cuda::stream_ref stream,
                        rmm::device_async_resource_ref mr,
                        f16_prefix_filter* prefix = nullptr);

/// True when bound_filter_f16 can search vectors of this width.
bool bound_filter_f16_supports(int64_t dim);

/**
 * @brief Whether bound_filter_f16 and bound_filter_group run their FP16 tiles on the CUTLASS kernel
 * (bound_gemm_cutlass.hpp) at this width, rather than the fused one; same contract either way. By
 * default it does on compute capability 8 from a minimum width. SIRIUS_VSS_BOUND_IMPL=fused forces
 * the fused kernel, =cutlass the CUTLASS one at every width it can serve (a multiple of 32, sm_80
 * or newer).
 */
bool bound_filter_f16_uses_cutlass(int64_t dim);

/// The largest slice (its corpus rows, in bytes) that stays in L2 through a CUTLASS grouped launch,
/// which runs each slice's corpus tiles fastest: half the L2, room for the running blocks' probe
/// tiles.
int64_t bound_filter_f16_group_slice_bytes();

/// FP16 filter launches so far in this process, by kernel. The join's phase debug prints them.
struct f16_filter_launches {
  int64_t cutlass_single, cutlass_group, fused_single;
};
f16_filter_launches f16_filter_launch_counts();

/// The per-row slack a bounded FP16 search adds to its bound; see bound_filter_f16.
struct float16_slack {
  float a{0}, b{0}, c{0}, x_max{0};
};

/**
 * @brief bound_filter_int8 for IEEE half vectors, with FP32 norms @p x_sq / @p probe_sq of the
 * half-rounded rows.
 *
 * A pair passes when its distance, computed from the half rows, is <= bound[row] plus
 * slack.a |q| x_max + slack.b (|q| + x_max)^2 + slack.c (|q| + x_max). Callers pass a bound that
 * already covers the rounding (float16_bound_limit) and a zero slack; what passes are the
 * candidates exact_distances re-scores. Ids are id_base + j (layout rows). With @p prefix, a
 * large enough launch runs in two stages (f16_prefix_filter) and appends the same pairs up to the
 * summation order of pairs at the limit.
 */
void bound_filter_f16(std::uint16_t const* x,
                      float const* x_sq,
                      int64_t n,
                      int64_t id_base,
                      std::uint16_t const* probe,
                      float const* probe_sq,
                      int64_t const* rows,
                      int64_t m,
                      int64_t dim,
                      float const* bound,
                      float16_slack const& slack,
                      bound_candidates& out,
                      ::cuda::stream_ref stream,
                      f16_prefix_filter* prefix = nullptr);

/**
 * @brief distances[i] = |probe[r] - x[ids[i]]|^2 in FP32, r = rows[i] (or i / k when @p rows is
 * null), with x read where @p source says. Pairs with ids[i] < 0 are left alone. With
 * @p inner_product, distances[i] = -2 probe[r].x[ids[i]] (the FP32 dot, scaled exactly) instead:
 * the distance an inner-product join ranks by.
 * With @p certain_below, a pair whose current distance is <= certain_below[its row] -- a filter
 * distance already proven to be within the caller's limit -- is not re-scored but set to
 * @p certain_value.
 */
void exact_distances(float const* probe,
                     int32_t const* rows,
                     int64_t k,
                     int64_t const* ids,
                     float* distances,
                     int64_t n_pairs,
                     exact_rows const& source,
                     int64_t dim,
                     ::cuda::stream_ref stream,
                     rmm::device_async_resource_ref mr,
                     float const* certain_below = nullptr,
                     float certain_value        = 0.f,
                     bool inner_product         = false);

/// The device bytes exact_distances() allocates over @p n_pairs pairs when its source is a pin's
/// host blocks (the pairs are sorted by pin row first); otherwise it allocates none.
std::size_t exact_distances_pin_scratch(int64_t n_pairs);

/// out = rows start, start + stride, ... (count of them) of the column @p source reads, FP32
/// [count x dim] on the device: a strided sample taken without moving the rest of the column.
void gather_exact_rows(exact_rows const& source,
                       int64_t start,
                       int64_t stride,
                       int64_t count,
                       int64_t dim,
                       float* out,
                       ::cuda::stream_ref stream);

/// bound[r] = the largest of row r's k distances (+inf when any is a miss; any sign).
void row_max_bound(float const* acc_distances,
                   int64_t n_rows,
                   int64_t k,
                   float* bound,
                   ::cuda::stream_ref stream);

/// bound[rows[i]] is lowered to the largest of the k distances of row i of @p distances ([m x k])
/// where that is smaller; @p rows are distinct. A miss among the k (+inf) leaves the bound alone.
void lower_bound_to_row_max(float const* distances,
                            int64_t const* rows,
                            int64_t m,
                            int64_t k,
                            float* bound,
                            rmm::cuda_stream_view stream);

/// Every one of the n entries becomes a miss: id -1 at +inf.
void fill_misses(float* distances, int64_t* ids, int64_t n, ::cuda::stream_ref stream);

/// ids[i] = id_map[ids[i]] for every ids[i] >= 0.
void map_ids(int64_t* ids, int64_t n, int64_t const* id_map, ::cuda::stream_ref stream);

/**
 * @brief Merge the first @p n_candidates of @p candidates into a nearest-first [n_rows x k]
 * accumulator and lower bound[r] to row r's new k-th distance where that is smaller.
 *
 * On equal distances an accumulator entry ranks before a candidate, the order fold_topk_rows
 * gives. A candidate must not repeat a pair already in the accumulator.
 *
 * Sorts only the candidates, @p piece_candidates at a time (0: the default), and rewrites only
 * the rows they name; every row ends sorted, as the full merge leaves it, and the result is the
 * full merge's byte for byte. SIRIUS_VSS_FULL_MERGE=1 runs merge_bound_candidates_full().
 */
void merge_bound_candidates(float* acc_distances,
                            int64_t* acc_neighbors,
                            int64_t n_rows,
                            int64_t k,
                            bound_candidates const& candidates,
                            int64_t n_candidates,
                            float* bound,
                            ::cuda::stream_ref stream,
                            rmm::device_async_resource_ref mr,
                            int64_t piece_candidates = 0);

/// merge_bound_candidates() as one sort of every accumulator entry and every candidate.
void merge_bound_candidates_full(float* acc_distances,
                                 int64_t* acc_neighbors,
                                 int64_t n_rows,
                                 int64_t k,
                                 bound_candidates const& candidates,
                                 int64_t n_candidates,
                                 float* bound,
                                 rmm::cuda_stream_view stream,
                                 rmm::device_async_resource_ref mr);

/// The device bytes merge_bound_candidates() allocates while it merges @p n_candidates into an
/// [n_rows x k] accumulator.
std::size_t merge_bound_candidates_scratch(int64_t n_rows, int64_t k, int64_t n_candidates);

/// bound[r] = acc_distances[r * k + k - 1].
void kth_distance_bound(
  float const* acc_distances, int64_t n_rows, int64_t k, float* bound, ::cuda::stream_ref stream);

/// d[i] = sqrt(d[i]) for i in [0, n).
void sqrt_in_place(float* d, int64_t n, ::cuda::stream_ref stream);

/// Most sample rows the seed kernels hold per probe row in shared memory; a larger sample goes
/// through device memory and a segmented sort.
constexpr int kSeedSample = 1024;

/**
 * @brief bound[r] = the k-th smallest code distance from probe row r to the count[r] int8 rows
 * (norms @p x_sq) starting at layout row first[r]. +inf when count[r] < k. @p max_count is the
 * largest count[r]: up to kSeedSample the distances stay in shared memory, above it they are
 * written to device memory (@p mr) for a batch of probe rows at a time and sorted per row.
 * Rows are visited in @p order (a permutation of [0, n), nullptr for 0..n-1): rows that share a
 * sample, run together, find it in cache.
 * For UINT8 rows (stored shifted) the code distance is the exact distance, so this is an upper
 * bound on row r's k-th nearest distance over any corpus holding those rows; for INT8 codes,
 * int8_seed_upper_bound turns it into one.
 */
void seed_bound_int8(int8_t const* x,
                     int32_t const* x_sq,
                     int8_t const* probe,
                     int32_t const* probe_sq,
                     int64_t const* first,
                     int32_t const* count,
                     int64_t const* order,
                     int64_t n,
                     int64_t dim,
                     int k,
                     int64_t max_count,
                     float* bound,
                     ::cuda::stream_ref stream,
                     rmm::device_async_resource_ref mr);

/**
 * @brief seed_bound_int8 over FLOAT16 rows (IEEE half bits, FP32 norms of the rounded rows in
 * @p x_sq): bound[r] = the k-th smallest FP16-computed distance |q̂|² + |x̂|² - 2 q̂·x̂, with the
 * dot accumulated in FP32. float16_seed_upper_bound turns it into an FP32 upper bound.
 */
void seed_bound_f16(uint16_t const* x,
                    float const* x_sq,
                    uint16_t const* probe,
                    float const* probe_sq,
                    int64_t const* first,
                    int32_t const* count,
                    int64_t const* order,
                    int64_t n,
                    int64_t dim,
                    int k,
                    int64_t max_count,
                    float* bound,
                    ::cuda::stream_ref stream,
                    rmm::device_async_resource_ref mr);

/// d[i] *= factor for i in [0, n).
void scale_in_place(float* d, int64_t n, float factor, ::cuda::stream_ref stream);

/// Each of the @p n rows of @p x (@p dim components) divided by its L2 norm, into @p out (which
/// may be @p x). A row whose squared norm leaves FP32's normal range is scaled by a power of two
/// first. A zero row has no direction: it throws std::invalid_argument (and synchronizes), or with
/// @p zero_rows_are_errors false stays a zero row.
void normalize_rows(float const* x,
                    int64_t n,
                    int64_t dim,
                    float* out,
                    ::cuda::stream_ref stream,
                    bool zero_rows_are_errors = true);

/// bound[i] = value for i in [0, n): the fixed radius a threshold join searches with.
void fill_bound(float* bound, int64_t n, float value, ::cuda::stream_ref stream);

/// The pairs a radius join keeps from a candidate buffer, in buffer order.
struct radius_pairs {
  rmm::device_uvector<int32_t> rows;
  rmm::device_uvector<int64_t> ids;
  rmm::device_uvector<float> distances;
};

/**
 * @brief The first @p n_candidates of @p candidates whose distance is <= @p max_distance, with
 * ids mapped through @p id_map when it is given and distances square-rooted when @p take_sqrt.
 * Blocks until the count is known, so the result is sized exactly.
 */
radius_pairs take_within(bound_candidates const& candidates,
                         int64_t n_candidates,
                         float max_distance,
                         int64_t const* id_map,
                         bool take_sqrt,
                         ::cuda::stream_ref stream,
                         rmm::device_async_resource_ref mr);

/// As take_within() over candidates [@p first, @p first + @p n_candidates), keeping those whose
/// verdict[i - first] is @p want (half_radius_verdicts()).
radius_pairs take_verdict(bound_candidates const& candidates,
                          int64_t first,
                          int64_t n_candidates,
                          uint8_t const* verdict,
                          uint8_t want,
                          bool take_sqrt,
                          ::cuda::stream_ref stream,
                          rmm::device_async_resource_ref mr);

// Measurement only (SIRIUS_VSS_COUNTS=1 in the join); none of these change an answer.

/**
 * @brief For each of the @p m probe rows @p rows (indices into the half rows @p probe), the
 * centroid distance dc = |q - @p centroid| (FP32 sums) and the lower bounds max(0, dc - r)^2 on
 * the squared distance to any row within radius r of the centroid, for r = @p r_max and @p r_p99,
 * compared with the row's squared bound @p bound[row * bound_stride]. Adds, each times
 * @p weight: counters[0] rows seen, [1] rows whose bound is not finite, [2] rows with the r_max
 * bound past theirs, [3] the same for r_p99; counters[4] adds the rows seen, unweighted.
 */
void count_prune_rows(std::uint16_t const* probe,
                      int64_t const* rows,
                      int64_t m,
                      int64_t dim,
                      float const* centroid,
                      float r_max,
                      float r_p99,
                      float const* bound,
                      int64_t bound_stride,
                      int64_t weight,
                      unsigned long long* counters,
                      rmm::cuda_stream_view stream);

/// @p out[i] = |x_i - @p centroid| for the @p n FP32 rows @p x.
void centroid_distances(float const* x,
                        int64_t n,
                        int64_t dim,
                        float const* centroid,
                        float* out,
                        rmm::cuda_stream_view stream);

/// Adds to @p counter the candidates whose distance is within their row's @p bound.
void count_within_bound(int32_t const* rows,
                        float const* distances,
                        int64_t n,
                        float const* bound,
                        unsigned long long* counter,
                        rmm::cuda_stream_view stream);

/// d[i] = max(d[i], 0).
void clamp_nonnegative(float* d, int64_t n, rmm::cuda_stream_view stream);

}  // namespace sirius::vss
