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

#include "pin_snapshot_identity.hpp"
#include "vss/exact_rows.hpp"
#include "vss/kmeans_functions.hpp"
#include "vss/pinned_column.hpp"

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <cucascade/data/data_batch.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace duckdb {
class ClientContext;
class SiriusContext;
}  // namespace duckdb

namespace cudf {
class column;
}  // namespace cudf

namespace sirius::op {
class vector_chunk_source;
}  // namespace sirius::op

namespace sirius::scan_manager {
struct pinned_entry;
}  // namespace sirius::scan_manager

namespace sirius::vss {

/**
 * @brief A pinned corpus column rewritten in cluster order: the inverted lists of an IVF index.
 *
 * The clustered join needs every cluster's rows contiguous so that a probe routed to a cluster
 * searches one slice. Getting that order through SQL means handing every row's label back to
 * DuckDB and sorting the corpus there, which at 100M rows is minutes of work around seconds of
 * GPU math. This is the same order built in two streaming passes over the pin instead: label
 * every row, count, then scatter each row straight to its place.
 *
 * Layout row r holds pin row @c row_ids[r], so a neighbour found in the lists is reported in
 * the pin's own row space and every downstream reader of the corpus is unaffected.
 */
/// How the lists hold a vector. The join always searches FP32; an encoding is only ever used
/// where it is lossless, so a staged chunk widens back to exactly the values that were pinned.
enum class list_encoding : std::uint8_t {
  float32,
  /// One byte per component: every value was an integer in [0, 255] (SIFT, BigANN, and other
  /// byte-quantized descriptors stored as FLOAT), held as int8 x - 128. A quarter of the memory
  /// and of the transfer, and exact input for an int8 GEMM. Only up to kMaxByteRowsDim
  /// components: the scores of wider rows round, and nothing re-scores them.
  uint8,
  /// Two bytes per component, IEEE half. LOSSY (11-bit mantissa), so it is only ever used when
  /// asked for: half the memory and the transfer of FP32 for float embeddings.
  float16,
  /// One byte per component, scalar-quantized FP32: code = round((x - offset) / scale), with a
  /// per-component offset and one scale, so an int8 dot product of two codes is the FP32 one up
  /// to that scale. LOSSY, only used when asked for, and only searched by the bounded search,
  /// which filters with the codes under a proven error bound and re-scores what passes in FP32.
  int8,
};

/// Bytes one component takes in @p e.
[[nodiscard]] inline std::size_t list_encoding_bytes(list_encoding e)
{
  switch (e) {
    case list_encoding::uint8:
    case list_encoding::int8: return 1;
    case list_encoding::float16: return 2;
    default: return 4;
  }
}

/// A number no other lists of this process get.
[[nodiscard]] std::uint64_t next_cluster_lists_id();

struct cluster_lists {
  /// Which lists these are: the name they are kept under can come to hold others.
  std::uint64_t id{next_cluster_lists_id()};
  /// Where FLOAT16 and INT8 lists re-score from, if they can.
  [[nodiscard]] bool has_exact_rows() const noexcept { return exact_vectors || exact_pin; }
  [[nodiscard]] exact_rows exact_source() const
  {
    if (exact_pin) { return exact_pin->view(static_cast<std::int64_t const*>(row_ids->data())); }
    exact_rows out;
    if (exact_vectors) {
      out.copy_blocks    = static_cast<float const* const*>(exact_blocks->data());
      out.rows_per_block = exact_rows_per_block;
    }
    return out;
  }

  const scan_manager::pinned_entry* pin{nullptr};  ///< The pin the lists were built from.
  /// That pin's identity: lists serve only the pin they were built from, and an unpin and
  /// re-pin (whose new entry may reuse the old address) is a different pin.
  std::weak_ptr<const pin_snapshot_identity> pin_snapshot;
  std::string table;
  std::string column;
  std::int64_t n_rows{0};
  std::int64_t dim{0};
  std::int64_t n_clusters{0};
  /// The centroids the rows are listed under: a search routes its probe rows by these, whatever
  /// the clustering's name has come to hold since. Null for lists a statement builds for itself.
  std::shared_ptr<const cudf::column> centroids;
  /// Rows per staged chunk; only the last chunk may be shorter.
  std::int64_t chunk_rows{0};
  /// List c is layout rows [offsets[c], offsets[c + 1]).
  std::vector<std::int64_t> offsets;
  ::cucascade::memory::Tier tier{::cucascade::memory::Tier::GPU};
  list_encoding encoding{list_encoding::float32};

  /// GPU tier: the whole [n_rows x dim] matrix.
  std::unique_ptr<rmm::device_buffer> device_vectors;
  /// HOST tier: one engine data batch per chunk, the chunk's rows packed densely as a single
  /// flat column (INT8, INT16 for half, FLOAT32) in pinned host blocks, so the engine owns their
  /// residency: a query registers them in a repository where the downgrade executor may spill
  /// them to disk, and the join read-locks a chunk for as long as it copies it in.
  std::vector<std::shared_ptr<::cucascade::data_batch>> chunk_batches;
  /// The host space the chunks were allocated in, and where a spilled one is brought back.
  ::cucascade::memory::memory_space* host_space{nullptr};

  /// INT64 [n_rows], device-resident on either tier: the pin row of each layout row.
  std::unique_ptr<rmm::device_buffer> row_ids;
  /// UINT8 lists only: INT32 [n_rows] |x - 128|^2 per layout row, device-resident, which is what
  /// the int8 search adds to its dot products in place of a per-query norm pass.
  std::unique_ptr<rmm::device_buffer> row_sq;
  /// FLOAT16 lists only, all three or none: the FP32 rows in layout order, in pinned host blocks
  /// of exact_rows_per_block rows that the device reads through their mapping (exact_blocks holds
  /// the device pointers); FP32 [n_rows] |x|^2 of those rows on the device; and the largest row
  /// norm. A bounded FP16 search filters with the half rows and re-scores what passes against
  /// these, so its answer is the FP32 one.
  ::cucascade::memory::fixed_multiple_blocks_allocation exact_vectors;
  std::int64_t exact_rows_per_block{0};
  std::unique_ptr<rmm::device_buffer> exact_blocks;
  /// In place of exact_vectors: the pinned column the lists were built from, read row by row
  /// through row_ids. The map holds the pin's chunks, so they outlive an unpin as the copy would.
  std::optional<pinned_rows_map> exact_pin;
  std::unique_ptr<rmm::device_buffer> row_sq_f32;
  float max_row_norm{0};
  /// FLOAT16 lists: the largest |x - half(x)| over all rows (row_sq_f32 then holds |half(x)|^2
  /// and max_row_norm the largest |half(x)|).
  float half_error{0};
  /// Built with metric => 'cosine': every row (and its kept FP32 copy) divided by its norm, so a
  /// cosine join searches them as L2 over unit vectors, where |q - x|^2 = 2 (1 - cos).
  bool unit_rows{false};
  /// INT8 lists only: FP32 [dim] offset and the one scale the codes were made with, on the
  /// device, and the largest |x - (offset + scale * code)| over all rows.
  std::unique_ptr<rmm::device_buffer> code_offset;
  float code_scale{0};
  float code_error{0};
  /// INT8 lists only, when set: the orthogonal map every row (and every probe) goes through before
  /// it is coded, an FP32 [dim x dim] matrix or the signs of a structured one. One scale serves all
  /// components, so a component far wider than the rest would leave the others a code or two each;
  /// a rotation spreads the width over all of them. Distances are unchanged, so the bounds and the
  /// FP32 re-score are too.
  std::unique_ptr<rmm::device_buffer> code_rotation;
  /// code_rotation holds structured_rotation_signs, not a d x d matrix.
  bool code_rotation_structured{false};
  /// INT32 [chunk_rows + 1] offsets 0, dim, 2 dim, ... A LIST view of any chunk borrows a
  /// prefix of these, since every list in the column has the same width.
  std::unique_ptr<rmm::device_buffer> list_offsets;

  /// Stored bytes per row, in the list encoding.
  [[nodiscard]] std::size_t row_bytes() const
  {
    return static_cast<std::size_t>(dim) * list_encoding_bytes(encoding);
  }
  [[nodiscard]] std::int64_t num_chunks() const
  {
    return chunk_rows == 0 ? 0 : (n_rows + chunk_rows - 1) / chunk_rows;
  }
  [[nodiscard]] std::int64_t rows_in_chunk(std::int64_t i) const
  {
    return std::min(chunk_rows, n_rows - i * chunk_rows);
  }
};

/// Read-lock chunk @p chunk of HOST-tier lists for staging, bringing it back from the disk
/// tier first if the downgrade executor moved it there.
[[nodiscard]] ::cucascade::read_only_data_batch lock_host_list_chunk(const cluster_lists& lists,
                                                                     std::size_t chunk,
                                                                     ::cuda::stream_ref stream);

/// Copy rows [row0, row0 + rows) of a locked HOST-tier chunk into device memory at @p dst,
/// walking its pinned blocks densely. Issued on @p stream and not waited for: keep @p ro alive
/// until the stream has run the copy.
void copy_host_list_rows(const cluster_lists& lists,
                         const ::cucascade::read_only_data_batch& ro,
                         std::int64_t row0,
                         std::int64_t rows,
                         std::byte* dst,
                         ::cuda::stream_ref stream);

/// What a lists build did, for the table function to report.
struct cluster_lists_result {
  std::int64_t n_rows{0};
  std::int64_t n_clusters{0};
  std::int64_t min_list{0};
  std::int64_t max_list{0};
  std::int64_t empty_lists{0};
  std::string tier;
  std::string encoding;
  /// Where FLOAT16 and INT8 lists re-score from: "pin", "copy", or "none" for the others.
  std::string exact_rows;
};

/// `storage =>` of the build: FLOAT32 always, UINT8 or fail, or the tightest lossless one.
/// `exact` is what a query builds for itself: UINT8 when every value is a byte and the width is at
/// most kMaxByteRowsDim, else FLOAT16 with its FP32 copy, so the lists answer exactly either way.
enum class list_storage : std::uint8_t { automatic, float32, uint8, float16, int8, exact };

/// Whether lists a statement builds for itself (list_storage::exact) may be INT8 codes where they
/// would be FLOAT16: never; only where FLOAT16 lists would not fit on the device and INT8 lists,
/// half their size, do; or wherever the rows are not bytes.
enum class int8_codes : std::uint8_t { never, to_fit, preferred };

/**
 * @brief `sirius_kmeans_build_lists(table, column, clustering)`: build @ref cluster_lists for a
 *        pinned column under a fitted clustering, replacing any lists that clustering had.
 *
 * GPU tier when the pin is GPU-resident and the copy fits the device, HOST tier otherwise, or
 * always HOST with @p host_tier.
 */
cluster_lists_result run_kmeans_build_lists(duckdb::SiriusContext& ctx,
                                            const kmeans_assign_request& req,
                                            list_storage storage = list_storage::automatic,
                                            bool host_tier       = false,
                                            bool unit_rows       = false,
                                            int8_codes int8      = int8_codes::never);

/// Lists a statement builds for itself over the corpus rows it scanned, and the clustering they
/// follow. Neither goes into the index cache: they live as long as the join that built them, and
/// their row ids are positions in @p chunks' order.
struct statement_lists {
  std::unique_ptr<cudf::column> centroids;
  std::unique_ptr<cluster_lists> lists;
  cluster_lists_result result;
};

/// What build_lists_in_query builds over a pinned column -- a fit into @p n_clusters, then lists
/// that answer exactly (UINT8 when every value is a byte, else FLOAT16 with an FP32 copy; FLOAT16
/// of unit rows for cosine) -- built over the chunks of a corpus a statement scanned. FP32 lists
/// on the device where FLOAT16 ones fail, as when the host pool cannot hold their FP32 copy.
/// @p check_running is called before each chunk read and before the k-means, which is one library
/// call, and throws to end the build.
[[nodiscard]] statement_lists build_statement_lists(duckdb::SiriusContext& ctx,
                                                    op::vector_chunk_source& chunks,
                                                    std::int64_t dim,
                                                    const std::string& metric,
                                                    std::int64_t n_clusters,
                                                    std::function<void()> check_running);

/// The lists built for @p clustering, or nullptr when there are none. Another connection can drop
/// or replace them at any time, so the handle keeps them alive for as long as it is held.
[[nodiscard]] std::shared_ptr<const cluster_lists> find_cluster_lists(
  duckdb::SiriusContext& ctx, const std::string& clustering);

/// A clustering whose lists answer a join exactly once every cluster is probed.
struct exact_lists_choice {
  std::string clustering;
  std::int64_t n_clusters{0};
  list_encoding encoding{list_encoding::float32};
  bool on_device{false};
  /// FLOAT16 rows in clusters small enough that the first sweep is seeded (no fixed sweep 0).
  bool seeded{false};
  /// cluster_lists::id of the lists, 0 when the join has yet to build them.
  std::uint64_t lists_id{0};
};

/// A clustering of (@p catalog, @p schema, @p table, @p column) whose lists hold all @p n_rows
/// rows and answer exactly when every cluster is probed: FLOAT32 or UINT8 rows, or FLOAT16 rows
/// searched with the bounded GEMM and re-scored from the kept FP32 rows. Lists of unit rows
/// answer cosine joins and only those; INT8 codes, re-scored the same way, count only with
/// @p int8_ok, which a caller sets for a join their search runs (it refuses the others). A
/// single list (the exact join's compact layout, searched whole
/// with its bound lowered as it goes) is preferred when there is one, and skipped below
/// @p min_clusters, which an approximate join sets to 2: one list prunes nothing. With
/// @p float_rows_only, UINT8 lists are left out too: an inner-product join searches FLOAT16 rows
/// (re-scored from the kept FP32 rows) or FP32 rows only. Nullopt when there is none.
[[nodiscard]] std::optional<exact_lists_choice> find_exact_lists(duckdb::ClientContext& context,
                                                                 duckdb::SiriusContext& ctx,
                                                                 const std::string& catalog,
                                                                 const std::string& schema,
                                                                 const std::string& table,
                                                                 const std::string& column,
                                                                 bool cosine,
                                                                 std::int64_t n_rows,
                                                                 std::int64_t min_clusters = 1,
                                                                 bool float_rows_only      = false,
                                                                 bool int8_ok              = false);

/// The lists of the clustering @p clustering when it is one of (@p catalog, @p schema, @p table,
/// @p column)'s and they hold all @p n_rows rows, unit rows exactly when @p cosine: what a join
/// searches approximately under `vector_join_clustering`, in any encoding. Nullopt otherwise.
[[nodiscard]] std::optional<exact_lists_choice> find_named_lists(duckdb::ClientContext& context,
                                                                 duckdb::SiriusContext& ctx,
                                                                 const std::string& clustering,
                                                                 const std::string& catalog,
                                                                 const std::string& schema,
                                                                 const std::string& table,
                                                                 const std::string& column,
                                                                 bool cosine,
                                                                 std::int64_t n_rows);

/// What the names of the clusterings plain SQL fits for itself begin with.
inline constexpr std::string_view kAutoClusteringPrefix = "__sirius_auto_";

/// Drop the lists built for @p clustering, if any; a re-fit makes them stale.
void erase_cluster_lists(duckdb::SiriusContext& ctx, const std::string& clustering);

/// Drop the lists built from the pin @p snapshot stands for, which can never serve again once it is
/// gone or pinned again, and with them the clusterings plain SQL fitted for itself. One the user
/// named keeps its centroids. Returns how many sets of lists there were.
std::size_t erase_lists_of_pin(duckdb::SiriusContext& ctx,
                               std::shared_ptr<const pin_snapshot_identity> const& snapshot);

/// row_ids[dest[i]] = row_base + i for i in [0, n): the row map of one scattered chunk. A null
/// @p dest is the identity, row_ids[row_base + i] = row_base + i: a chunk of one list.
void scatter_row_ids(std::int64_t const* dest,
                     std::int64_t n,
                     std::int64_t row_base,
                     std::int64_t* row_ids,
                     ::cuda::stream_ref stream);

/// Row dest[i] of @p out = row i of @p src for i in [0, n), rows of @p row_bytes bytes; the
/// destinations are distinct. One launch moves a grouped chunk into the lists, however many
/// lists its rows belong to.
void scatter_rows(std::byte const* src,
                  std::int64_t row_bytes,
                  std::int64_t const* dest,
                  std::int64_t n,
                  std::byte* out,
                  ::cuda::stream_ref stream);

/// Adds to @p out the number of the @p n values that are nonzero and below 2^-63 in magnitude
/// (their squares underflow FP32, so the coding error a screen's limit is widened by could too).
void count_tiny_nonzero(float const* values,
                        std::int64_t n,
                        unsigned long long* out,
                        ::cuda::stream_ref stream);

/// Adds to @p out the number of the @p n values that are not an integer in [0, 255].
void count_non_uint8(float const* values,
                     std::int64_t n,
                     unsigned long long* out,
                     ::cuda::stream_ref stream);

/// out[i] = in[i] - 128 as int8, for values already known to be integers in [0, 255]. Byte-valued
/// lists are stored this way: L2 does not change under the shift, and int8 is what the
/// tensor-core GEMM multiplies exactly.
void narrow_to_shifted_int8(float const* in,
                            std::int64_t n,
                            std::int8_t* out,
                            ::cuda::stream_ref stream);

/// out[i] = in[i] + 128 as FP32: the stored bytes back to the pinned values.
void widen_shifted_int8(std::int8_t const* in,
                        std::int64_t n,
                        float* out,
                        ::cuda::stream_ref stream);

/// out[i] = in[i] rounded to IEEE half (stored as its 16 bits).
void narrow_to_float16(float const* in,
                       std::int64_t n,
                       std::uint16_t* out,
                       ::cuda::stream_ref stream);

/// out[i] = in[i] (IEEE half bits) as FP32.
void widen_float16(std::uint16_t const* in, std::int64_t n, float* out, ::cuda::stream_ref stream);

/// Raises max_bits[j] / lowers min_bits[j] to the largest / smallest component j over @p rows rows
/// of @p d floats; the bits are order-preserving encodings (see decode_ordered_float).
void column_min_max(float const* x,
                    std::int64_t rows,
                    std::int64_t d,
                    unsigned int* min_bits,
                    unsigned int* max_bits,
                    ::cuda::stream_ref stream);

/// The float an order-preserving encoding from column_min_max stands for.
float decode_ordered_float(unsigned int bits);

/// A random orthogonal @p d x @p d matrix, row-major, the same for the same @p d and @p seed:
/// Gram-Schmidt over Gaussian rows, in double precision.
[[nodiscard]] std::vector<float> random_rotation(std::int64_t d, std::uint64_t seed);
[[nodiscard]] std::vector<double> random_rotation_f64(std::int64_t d, std::uint64_t seed);

/// A random orthogonal @p d x @p d matrix on the device, row-major, the same for the same @p d and
/// @p seed: block Gram-Schmidt run twice over Gaussian rows, with Cholesky panels, in double
/// precision. Not the matrix random_rotation gives for that seed.
[[nodiscard]] rmm::device_uvector<double> random_rotation_f64_device(
  std::int64_t d, std::uint64_t seed, ::cuda::stream_ref stream, rmm::device_async_resource_ref mr);

/// out = @p q rounded to FP32, what rotate_rows reads.
void narrow_rotation(double const* q, std::int64_t d, float* out, ::cuda::stream_ref stream);

/// || Q Q^T - I ||: its largest entry and its Frobenius norm, which bounds its spectral norm.
struct orthogonality_defect {
  double max_abs{0};
  double frobenius{0};
};

[[nodiscard]] orthogonality_defect rotation_defect(double const* q,
                                                   std::int64_t d,
                                                   ::cuda::stream_ref stream,
                                                   rmm::device_async_resource_ref mr);
[[nodiscard]] orthogonality_defect rotation_defect(float const* q,
                                                   std::int64_t d,
                                                   ::cuda::stream_ref stream,
                                                   rmm::device_async_resource_ref mr);

/// out[i] = rotation x[i] for @p rows rows of @p d floats (@p rotation row-major, d x d, on the
/// device). @p out must not alias @p x.
void rotate_rows(float const* x,
                 std::int64_t rows,
                 std::int64_t d,
                 float const* rotation,
                 float* out,
                 ::cuda::stream_ref stream);

/// column_min_max over the rows rotate_rows would write, without writing them unless @p out is
/// given, which then receives exactly what rotate_rows writes: false (nothing done) when that path
/// does not apply (a width not a multiple of 16, or unaligned pointers).
[[nodiscard]] bool rotate_rows_min_max(float const* x,
                                       std::int64_t rows,
                                       std::int64_t d,
                                       float const* rotation,
                                       unsigned int* min_bits,
                                       unsigned int* max_bits,
                                       ::cuda::stream_ref stream,
                                       float* out = nullptr);

/// The rotation a list build or a join's probe side applies: a dense matrix or structured signs.
struct code_rotation_ref {
  void const* data{nullptr};
  bool structured{false};
};

/// out[i] = rotation x[i], by rotate_rows or structured_rotate_rows.
void apply_code_rotation(code_rotation_ref rotation,
                         float const* x,
                         std::int64_t rows,
                         std::int64_t d,
                         float* out,
                         ::cuda::stream_ref stream);

/// How far rotate_rows' result for a row x may sit from an isometry of x, as a multiple of |x|:
/// each component is a d-term FP32 dot product with a unit row (error at most about d u |x|, u =
/// 2^-24), over sqrt(d) components. The bounds in code space take |Q q - Q x| for |q - x|, which a
/// matrix with defect ||Q Q^T - I|| = D misstates by up to D/2 (|q| + |x|), so D/2 is charged to
/// each row here too: the (d + 2) allows D <= 4 sqrt(d) u, against about sqrt(d) u for a
/// double-precision basis rounded to FP32 (rotation_defect; test_code_rotation.cpp holds both
/// constructions to it).
[[nodiscard]] inline float rotation_slack(std::int64_t d)
{
  double const u = 1.0 / 16777216.0;
  return static_cast<float>(std::sqrt(static_cast<double>(d)) * (static_cast<double>(d) + 2.0) * u *
                            1.01);
}

/// In multiples of u = 2^-24 of |x|, what any coded row's error carries for rounding outside the
/// rotation, with no rotation too. The bounds in code space compare true distances, but what must
/// not be missed is a pair whose FP32 re-score is within the bound: a re-score (d / 32 + 5
/// additions, 2 u per square) sits within (d / 64 + 4) u of the true |q - x|, charged to |q| + |x|.
/// The rest is the row's measured coding error, whose components carry u |x| of their own.
[[nodiscard]] inline double int8_rounding_terms(std::int64_t d)
{
  return static_cast<double>(d) / 64.0 + 6.0;
}

[[nodiscard]] inline float int8_rounding_slack(std::int64_t d)
{
  return static_cast<float>(int8_rounding_terms(d) * 5.9604644775390625e-8 * 1.01);
}

/// Whether @p d can use the structured rotation: a multiple of 16 of the form 2^a m with m <= 15.
[[nodiscard]] bool structured_rotation_supports(std::int64_t d);

/// The diagonal of the structured rotation, the same for the same @p d and @p seed: one bit a
/// component, in 32-bit words.
[[nodiscard]] std::vector<std::uint32_t> structured_rotation_signs(std::int64_t d,
                                                                   std::uint64_t seed);

/// out[i] = O x[i] with O = (W_(2^a) / 2^(a/2) kron S_m) D for d = 2^a m: D the signs (on the
/// device), S_m a fixed orthogonal m x m, W the natural-order Walsh-Hadamard matrix. O spreads
/// any row's energy across components as a random rotation does (D makes each output a sum of
/// random signs over the row), costs d log d a row, and needs no matrix. @p out must not alias @p
/// x.
void structured_rotate_rows(float const* x,
                            std::int64_t rows,
                            std::int64_t d,
                            std::uint32_t const* signs,
                            float* out,
                            ::cuda::stream_ref stream);

/// As rotation_slack for structured_rotate_rows, whose O is orthogonal by construction: S_m's
/// chains m sqrt(m) u and its FP32 entries sqrt(m) u, u per Walsh stage (each is an isometry and
/// rounds each output by u), 2 u for the final scale, plus int8_rounding_terms.
[[nodiscard]] float structured_rotation_slack(std::int64_t d);

/// The norm_slack for rows coded through @p rotation (no rotation: its data is null).
[[nodiscard]] inline float code_rotation_slack(code_rotation_ref rotation, std::int64_t d)
{
  if (rotation.data == nullptr) { return int8_rounding_slack(d); }
  return rotation.structured ? structured_rotation_slack(d) : rotation_slack(d);
}

/// out = clamp(round((x - offset) / scale), -127, 127) per component. Each row's error
/// |x - (offset + scale * out)| + norm_slack |x| goes to row_error[i] when it is given, and raises
/// *max_error_bits (a non-negative float's bits) when that is given; norm_slack carries an error
/// x itself already has, such as rotation_slack for rows from rotate_rows.
void quantize_rows_int8(float const* x,
                        std::int64_t rows,
                        std::int64_t d,
                        float const* offset,
                        float scale,
                        std::int8_t* out,
                        float* row_error,
                        unsigned int* max_error_bits,
                        ::cuda::stream_ref stream,
                        float norm_slack = 0.f);

/// The code-space bound an int8 search filters with: a pair within squared distance bound[r] in
/// FP32 has its code distance within ((sqrt(bound[r]) + probe_error[r] + code_error) / scale)^2,
/// since each side's decoded vector is within its error of the original. With @p lower, the
/// opposite: the largest code distance that proves a pair is within bound[r] (-inf when none).
void int8_code_limit(float const* bound,
                     float const* probe_error,
                     float code_error,
                     float scale,
                     std::int64_t n,
                     float* limit,
                     ::cuda::stream_ref stream,
                     bool lower = false);

/// An INT8 seed (seed_bound_int8's k-th code distance b) as an FP32 bound, in place: k rows lie
/// within code distance b of probe row r, so each lies within (scale·√b + probe_error[r] +
/// code_error)² of it in FP32, the decoded pair being within both sides' coding error of the true
/// one. That bounds row r's k-th nearest distance.
void int8_seed_upper_bound(float* bound,
                           float const* probe_error,
                           float code_error,
                           float scale,
                           std::int64_t n,
                           ::cuda::stream_ref stream);

/// |half(x)|^2 per row of FP32 rows @p x and their half-rounded copy @p h, with each row's
/// rounding error |x - half(x)| to row_error[i] and/or into *max_error_bits, and the largest
/// |half(x)|^2 into *max_norm_bits, for whichever are given (non-negative floats' bits).
void half_rows_norms(float const* x,
                     std::uint16_t const* h,
                     std::int64_t rows,
                     std::int64_t d,
                     float* sq,
                     float* row_error,
                     unsigned int* max_error_bits,
                     unsigned int* max_norm_bits,
                     ::cuda::stream_ref stream);

/// Sets row_error[i] to infinity for each row the half-precision search cannot take: one whose
/// |half(x)|^2, @p sq[i] (half_rows_norms()), has a root of 65504 or more (a NaN included), or
/// whose error is not a finite number.
void mark_rows_past_half_range(float const* sq,
                               float* row_error,
                               std::int64_t rows,
                               ::cuda::stream_ref stream);

/// The bound an FP16 search filters with: a pair within squared distance bound[r] in FP32 has
/// its FP16-computed distance within (sqrt(bound[r]) + probe_error[r] + row_error)^2 plus the
/// FP32 sums' error for norms up to sqrt(probe_sq[r]) and @p row_norm. With @p lower, the largest
/// FP16-computed distance that proves a pair is within bound[r] (-inf when none).
/// With @p inner_product the distance is -2 q.x (any sign) and the filter's is -2 half(q).half(x),
/// computed with zero norms; the limit is bound[r] plus (or, with @p lower, minus) a Cauchy-Schwarz
/// slack in the same errors and norms (see inner_product_half_slack in cluster_fold.cu).
void float16_bound_limit(float const* bound,
                         float const* probe_sq,
                         float const* probe_error,
                         float row_error,
                         float row_norm,
                         std::int64_t d,
                         std::int64_t n,
                         float* limit,
                         ::cuda::stream_ref stream,
                         bool lower         = false,
                         bool inner_product = false);

/// The relative widening half_tier::interval_of() takes for width-@p d rows: it covers the FP32
/// rounding of the two re-scored distances compared (each a lane-wise sum of m = d / 32 terms and
/// a warp reduction, relative error up to (m + 7) 2^-24), of the row's rounding error, and of the
/// arithmetic applying it. The stored error (half_rows_norms) is itself such a sum's root times
/// 1 + 1e-6 and can fall short of the true one by ((m + 5) / 2 + 2) 2^-24 - 9.54e-7 of itself:
/// 2.7e-7 at d = 1,024, 3.1e-6 at d = 4,096, within what is added here.
[[nodiscard]] inline float half_interval_widening(std::int64_t d)
{
  auto const sums = 1.01 * (static_cast<double>((d + 31) / 32) + 7) * 0x1p-24;
  return static_cast<float>(2 * sums + 2e-6);
}

/// d[i], the FP32 squared L2 distance from a probe row to the half-rounded copy of a corpus row,
/// becomes an upper bound of the FP32 squared distance to the row itself, in place: the square,
/// rounded up, of the upper end of the pair's interval (half_tier::interval_of(), widened by
/// @p widening), with e that row's rounding error |x - half(x)|, read as
/// row_error[ids[i] - id_base] or, with no @p row_error, @p error for every pair (the triangle
/// inequality in distances, not squares). A row that equals its half copy (e == 0) keeps d[i]: its
/// distance is already the exact one. Pairs with ids[i] < 0 and misses (+inf) are left alone.
/// With @p probe_error, d[i] was computed from the probe row's half-rounded copy as well and e
/// also counts that row's rounding error, probe_error[rows[i]] (probe_error[i] without @p rows):
/// the triangle inequality on both sides.
void half_interval_upper(float* d,
                         std::int64_t const* ids,
                         std::int64_t id_base,
                         float const* row_error,
                         float error,
                         float widening,
                         std::int64_t n,
                         ::cuda::stream_ref stream,
                         std::int32_t const* rows = nullptr,
                         float const* probe_error = nullptr);

/// The bound half_verdicts() decides pairs against: a radius join's, the same for every pair, or a
/// top-k join's, per probe row (half_tier::row_bound(kth[r], cap[r]), @p cap optional).
struct half_join_bound {
  float eps{0.f};
  float const* kth{nullptr};
  float const* cap{nullptr};

  static half_join_bound radius(float eps) { return {eps, nullptr, nullptr}; }
  static half_join_bound per_row(float const* kth, float const* cap) { return {0.f, kth, cap}; }
};

/// verdict[i] of a pair over a half-rounded corpus (vss::half_tier): d[i] is the FP32 squared
/// distance from probe row rows[i] to the half copy of corpus row ids[i], whose rounding error is
/// row_error[ids[i] - id_base] (plus probe_error[rows[i]] with @p probe_error, d[i] then computed
/// from the probe row's half copy too). Each pair is decided by its interval against @p bound. In
/// a radius join a pair with no rounding error is decided by the FP32 answer's own test,
/// sqrtf(d[i]) <= eps, and with @p open_in a pair the interval puts in is open instead. A pair
/// with no corpus row (ids[i] < 0) is out. @p rows may be null in a radius join without
/// @p probe_error.
void half_verdicts(float const* d,
                   std::int64_t const* ids,
                   std::int64_t id_base,
                   float const* row_error,
                   std::int32_t const* rows,
                   float const* probe_error,
                   double widening,
                   half_join_bound const& bound,
                   bool open_in,
                   std::uint8_t* verdict,
                   std::int64_t n,
                   ::cuda::stream_ref stream);

/// dst[at[i]] = values[i] for i < @p m.
void scatter_floats(float* dst,
                    std::int32_t const* at,
                    float const* values,
                    std::int64_t m,
                    ::cuda::stream_ref stream);

/// A FLOAT16 seed (seed_bound_f16's k-th FP16-computed distance) as an FP32 bound, in place: the
/// rounded pair's distance is within the FP32 sums' error of the computed one (as in
/// float16_bound_limit), and the true pair within probe_error[r] + row_error of the rounded one.
/// With @p inner_product, the seed is a k-th -2 half(q).half(x) and the bound it gives is that plus
/// the inner-product slack of float16_bound_limit.
void float16_seed_upper_bound(float* bound,
                              float const* probe_sq,
                              float const* probe_error,
                              float row_error,
                              float row_norm,
                              std::int64_t d,
                              std::int64_t n,
                              ::cuda::stream_ref stream,
                              bool inner_product = false);

/// What int8_seed_upper_bound (@p int8) or float16_seed_upper_bound turns a code distance into an
/// FP32 bound with, which int8_code_limit / float16_bound_limit widen a bound by: per probe row
/// @p probe_error (and for FP16 @p probe_sq, |half(q)|^2), and the rows' largest error
/// @p row_error (code_error for INT8 codes, the rounding error for FLOAT16 rows), with the INT8
/// codes' @p scale or the FLOAT16 rows' largest norm @p row_norm.
struct code_bound_terms {
  bool int8{false};
  float const* probe_error{nullptr};
  float row_error{0};
  float scale{1};
  float const* probe_sq{nullptr};
  float row_norm{0};
  std::int64_t d{0};
  bool inner_product{false};
};

/// The device bytes gap_rescore_bound() allocates over @p n codes of @p n_rows rows at k @p k.
std::size_t gap_rescore_bound_scratch(std::int64_t n, std::int64_t n_rows, std::int64_t k);

/**
 * @brief The gap check's bound for a top-k stretch before its FP32 re-score: out[r] = the smallest
 * of bound[r], acc_distances[r k + k - 1] and, for j = 1 .. min(k, n_r),
 * max(acc_(k-j), U_r(c_(j))), where c_(1) <= c_(2) <= ... are the codes of row r's n_r candidates
 * among the @p n triples (rows, codes), acc_(i) is the i-th of row r's k accumulator distances
 * (nearest first, acc_(0) = -inf) and U_r is the code-to-FP32 bound of the seeds (@p terms).
 *
 * Each term bounds row r's k-th FP32 distance: the j best candidates and the k - j best
 * accumulator entries are k distinct pairs (no candidate repeats an accumulator pair), each
 * within it. So no candidate whose code exceeds the filter limit of out[r] can be in the row's
 * top-k, and those are dropped unread (keep_within_row_limit).
 */
void gap_rescore_bound(std::int32_t const* rows,
                       float const* codes,
                       std::int64_t n,
                       float const* acc_distances,
                       std::int64_t n_rows,
                       std::int64_t k,
                       float const* bound,
                       code_bound_terms const& terms,
                       float* out,
                       ::cuda::stream_ref stream,
                       rmm::device_async_resource_ref mr);

/**
 * @brief Row r's k smallest codes so far (@p code_acc, k per row, nearest first, +inf for a miss)
 * take in the codes of its candidates among the @p n pairs (rows, codes), none of them a pair
 * already counted there, and bound[r] falls to U_r of the k-th of them, when the row has k.
 */
void code_topk_merge(std::int32_t const* rows,
                     float const* codes,
                     std::int64_t n,
                     float* code_acc,
                     std::int64_t n_rows,
                     std::int64_t k,
                     float* bound,
                     code_bound_terms const& terms,
                     ::cuda::stream_ref stream,
                     rmm::device_async_resource_ref mr);

/// Keeps the first @p n triples (rows, ids, codes) whose code is at most limit[row], moved to the
/// front in their order, and returns how many. Blocks for the count. Works through
/// @p piece_pairs triples at a time (0: 2^24), which bounds its scratch.
std::int64_t keep_within_row_limit(std::int32_t* rows,
                                   std::int64_t* ids,
                                   float* codes,
                                   std::int64_t n,
                                   float const* limit,
                                   ::cuda::stream_ref stream,
                                   rmm::device_async_resource_ref mr,
                                   std::int64_t piece_pairs = 0);

/// The device bytes keep_within_row_limit() allocates over @p n triples.
std::size_t keep_within_row_limit_scratch(std::int64_t n, std::int64_t piece_pairs = 0);

/// |x|^2 per row of shifted int8 rows, exact in int32.
void int8_row_sq_norms(std::int8_t const* x,
                       std::int64_t rows,
                       std::int64_t d,
                       std::int32_t* out,
                       ::cuda::stream_ref stream);

/// out[i] = |x_i|^2 per FP32 row; *max_bits is raised to the largest one's bit pattern.
void float_row_sq_norms(float const* x,
                        std::int64_t rows,
                        std::int64_t d,
                        float* out,
                        unsigned int* max_bits,
                        ::cuda::stream_ref stream);

/// out[i, :] = src[rows[i], :] for rows of @p row_bytes bytes.
void gather_bytes(void const* src,
                  std::int64_t row_bytes,
                  std::int64_t const* rows,
                  std::int64_t m,
                  void* out,
                  ::cuda::stream_ref stream);

/// out[i] = src[rows[i]].
void gather_int32(std::int32_t const* src,
                  std::int64_t const* rows,
                  std::int64_t m,
                  std::int32_t* out,
                  ::cuda::stream_ref stream);

/// INT32 offsets 0, dim, ..., n * dim into @p out (n + 1 entries).
void fill_list_offsets(std::int32_t* out,
                       std::int64_t n,
                       std::int64_t dim,
                       ::cuda::stream_ref stream);

}  // namespace sirius::vss
