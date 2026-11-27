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

#include "log/logging.hpp"
#include "vss/build_account.hpp"

#include <cuda/stream>

#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>
#include <cucascade/data/disk_data_representation.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <data/data_batch_utils.hpp>
#include <data/sirius_converter_registry.hpp>

#include <rmm/error.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <new>
#include <optional>
#include <string_view>
#include <tuple>

namespace sirius {
namespace pipeline {

/// Host space a disk-resident input passes through on its way to the GPU when
/// SIRIUS_VSS_RESTORE_VIA_HOST=1 (null: straight from disk). cuCascade's disk->host read takes no
/// backend lock and its host->GPU copy runs on the calling thread, whereas its disk->GPU read holds
/// one lock per disk space for the whole read.
inline std::atomic<const cucascade::memory::memory_space*>& restore_via_host_space()
{
  static std::atomic<const cucascade::memory::memory_space*> space{nullptr};
  return space;
}

inline bool restore_via_host_enabled()
{
  static bool const on = [] {
    auto const* v = std::getenv("SIRIUS_VSS_RESTORE_VIA_HOST");
    return v != nullptr && std::string_view{v} == "1";
  }();
  return on;
}

/// Largest spilled batch restored through the host. Merge inputs are sort-partition slices of a
/// few MB; batches in the hundreds of MB and up keep the direct disk->GPU read, so one restore
/// cannot take a large share of the host pool or grow it on the task thread.
inline constexpr std::size_t kRestoreViaHostMaxBytes = std::size_t{256} << 20;

/**
 * @brief When SIRIUS_VSS_RESTORE_VIA_HOST=1, converts @p batch from a plain disk representation to
 * the host, so that the caller's HOST->GPU conversion follows.
 *
 * The host copy is allocated outside any reservation. The batch may outlive this call on the host
 * (the GPU conversion can run out of memory), and blocks allocated under a reservation keep its
 * address for their return, which a later reservation may reuse; unreserved blocks are credited
 * back in full whenever they return. Admission is checked against the host space's reservation
 * limit as a reservation would be, and the pool still refuses past its capacity.
 *
 * Returns whether the batch is now on the host. It stays on disk when: the switch is off, there is
 * no host space, it is not a plain disk representation (a compressed one has no DISK->HOST
 * converter), it is larger than kRestoreViaHostMaxBytes, the host space is past its limit with it,
 * or the host allocation failed (the batch is then untouched).
 * The host space is process-wide, set by the last SiriusContext created (tests may make two).
 */
inline bool restore_input_via_host(cucascade::mutable_data_batch& batch,
                                   const cucascade::representation_converter_registry& registry,
                                   ::cuda::stream_ref stream)
{
  static std::atomic<std::uint64_t> via_host{0};
  static std::atomic<std::uint64_t> not_plain{0};
  static std::atomic<std::uint64_t> too_large{0};
  static std::atomic<std::uint64_t> no_room{0};
  static std::atomic<std::uint64_t> alloc_failed{0};
  if (!restore_via_host_enabled()) { return false; }
  auto const* host = restore_via_host_space().load();
  if (host == nullptr) { return false; }
  auto* pool = host->get_memory_resource_as<cucascade::memory::fixed_size_host_memory_resource>();
  if (pool == nullptr) { return false; }
  std::atomic<std::uint64_t>* outcome = &via_host;
  auto const* disk = dynamic_cast<const cucascade::disk_data_representation*>(batch.get_data());
  if (disk == nullptr) {
    outcome = &not_plain;
  } else if (disk->get_size_in_bytes() > kRestoreViaHostMaxBytes) {
    outcome = &too_large;
  } else {
    // The host copy is laid out with 8-byte alignment in whole blocks: one block more than the
    // file's bytes covers it.
    auto const block = pool->get_block_size();
    auto const need  = (disk->get_size_in_bytes() + block - 1) / block * block + block;
    if (pool->get_total_allocated_bytes() + need > host->get_max_memory()) {
      outcome = &no_room;
    } else {
      try {
        batch.convert_to<cucascade::host_data_representation>(registry, host, stream);
      } catch (const rmm::bad_alloc&) {
        outcome = &alloc_failed;
      } catch (const std::bad_alloc&) {
        outcome = &alloc_failed;
      }
    }
  }
  auto const n = ++*outcome;
  if ((n & (n - 1)) == 0) {
    SIRIUS_LOG_INFO(
      "[restore] via host: {} batches; straight from disk: {} not plain disk, {} over {} MiB, {} "
      "past the host limit, {} host allocation failed",
      via_host.load(),
      not_plain.load(),
      too_large.load(),
      kRestoreViaHostMaxBytes >> 20,
      no_room.load(),
      alloc_failed.load());
  }
  return outcome == &via_host;
}

struct lock_to_existing_batch {
  cucascade::read_only_data_batch ro_lock;
};

// A new batch was created to appropriately prepare the batch.
// The ro_lock is a lock on this new batch which may be stored for
// future reference.
struct lock_to_new_batch {
  std::shared_ptr<cucascade::data_batch> new_batch;
  cucascade::read_only_data_batch ro_lock;
};

using lock_and_prepare_batch_result = std::variant<lock_to_existing_batch, lock_to_new_batch>;

/**
 * @brief Lock or prepare a single data batch for processing in the requested memory space.
 *
 * Acquires a read-only (shared) lock on the batch. On a memory-space mismatch the behavior
 * depends on where the data currently lives:
 *
 * - GPU -> GPU (cross-device): the batch is cloned into the target space via
 *   read_only_data_batch::clone_to while only the shared lock is held. The source is never
 *   exclusively locked or mutated — concurrent readers (e.g. probe tasks on another GPU sharing
 *   a build batch) proceed during the transfer — and it stays resident in its original space for
 *   consumers local to that device. The returned accessor references the NEW (cloned) batch.
 *   Source lifetime is ownership-driven: whoever still needs the original (repositories, other
 *   tasks) holds a reference to it; once the last reference drops it is freed. The source is
 *   back in the idle state as soon as this function returns, so it is downgrade-eligible.
 *
 * - HOST/DISK -> GPU (upgrade/readback): the batch is upgraded to a mutable (exclusive) lock and
 *   converted in-place, freeing the spilled copy — intentional move semantics for the common
 *   single-consumer case. The returned accessor references the same batch. If a concurrent
 *   consumer converted the batch during the (non-atomic) lock upgrade, the state observed under
 *   the exclusive lock is re-dispatched: same space -> no-op; a different GPU -> clone (a
 *   GPU-resident batch is never moved cross-device); still host/disk -> move as planned.
 *
 * @param batch                   The batch to lock/prepare.
 * @param requested_memory_space  Target memory space; may be nullptr to use the batch's current
 *                                space.
 * @param stream                  CUDA stream used for any data-movement kernels.
 * @return A read_only_data_batch holding the shared lock (on the clone for cross-GPU inputs),
 *         or std::nullopt on failure.
 * @throws rmm::out_of_memory  If a GPU memory allocation fails during the conversion or clone.
 */
inline std::optional<lock_and_prepare_batch_result> lock_and_prepare_batch(
  const std::shared_ptr<cucascade::data_batch>& batch,
  const cucascade::memory::memory_space* requested_memory_space,
  ::cuda::stream_ref stream)
{
  if (!batch) { return std::nullopt; }

  // Opportunistic stream rebind (best-effort, non-blocking): if the batch already resides in
  // the target GPU memory space, rebind its deallocation stream to this task's stream so that
  // when the task later frees the data the free lands on the active stream's free list rather
  // than on the stream the data was produced on. We use try_to_mutable() so we never block --
  // if another reader holds the batch (e.g. a probe task on another GPU sharing a build batch)
  // or it is otherwise busy, we simply skip the rebind; correctness is unaffected. Gating on a
  // space match guarantees the stream and the data live on the same device (important for
  // multi-GPU). The mismatch case below converts via `stream`, which already allocates the new
  // table on it, so no rebind is needed there.
  if (std::optional<cucascade::mutable_data_batch> mut = batch->try_to_mutable()) {
    const auto* current_space = mut->get_memory_space();
    const auto* rebind_target =
      requested_memory_space != nullptr ? requested_memory_space : current_space;
    if (current_space != nullptr && rebind_target != nullptr &&
        current_space->get_id() == rebind_target->get_id() &&
        rebind_target->get_tier() == cucascade::memory::Tier::GPU) {
      mut->rebind_stream(stream);
    }
  }

  // Acquire a read-only lock
  cucascade::read_only_data_batch read_accessor = batch->to_read_only();

  // Determine the target memory space
  const auto* target_space =
    requested_memory_space != nullptr ? requested_memory_space : read_accessor.get_memory_space();
  if (target_space == nullptr) { return std::nullopt; }

  // Memory space matches — return the read-only accessor directly
  if (read_accessor.get_memory_space() != nullptr &&
      read_accessor.get_memory_space()->get_id() == target_space->get_id()) {
    return lock_to_existing_batch{.ro_lock = std::move(read_accessor)};
  }

  // Memory space mismatch — clone or move depending on where the data lives.
  auto& registry = sirius::converter_registry::get();

  switch (target_space->get_tier()) {
    case cucascade::memory::Tier::GPU: {
      if (read_accessor.get_current_tier() == cucascade::memory::Tier::GPU) {
        // Cross-GPU: clone into the target space under the shared lock. The source is never
        // exclusively locked or mutated. clone_to routes through convert_gpu_to_gpu, which waits
        // on the source's writer event and synchronizes its copy stream before returning, so
        // holding read_accessor across the call is sufficient ordering and the copy is complete
        // when it returns. No normalize_gpu_list_offsets here: that fixup only reverses the
        // INT64 offsets promotion of host->GPU reconstruction, and a GPU->GPU copy preserves the
        // source's column types (a GPU-resident source is already normalized — the same-space
        // fast path above depends on that invariant).
        // TODO(dhruv9vats): attach a DataBatch probe so compute IDs resolve to a traced clone.
        auto clone = read_accessor.clone_to<cucascade::gpu_table_representation>(
          registry, get_next_batch_id(), target_space, stream);
        return lock_to_new_batch{
          .new_batch = clone,
          .ro_lock   = clone->to_read_only(),
        };
        // read_accessor to the original batch dropped.
      }

      // HOST/DISK -> GPU upgrade/readback: convert in place (move), freeing the spilled copy
      {
        std::ignore =
          cucascade::data_batch::to_idle(std::move(read_accessor));  // release the read lock
        namespace acct                             = sirius::vss::build_account;
        auto const lock_start                      = acct::now_if_enabled();
        cucascade::mutable_data_batch mut_accessor = batch->to_mutable();
        auto const lock_end                        = acct::now_if_enabled();

        // this upgrade to mutable is not atomic (shared released, then exclusive acquire): a
        // concurrent consumer of a shared spilled batch may have converted it in the gap.
        // Re-dispatch on the state observed under the exclusive lock:
        const auto* current_space = mut_accessor.get_memory_space();
        if (current_space != nullptr && current_space->get_id() == target_space->get_id()) {
          // Already in the target space — skip the wasteful same-space deep copy.
          std::ignore = cucascade::data_batch::to_idle(
            std::move(mut_accessor));  // release the exclusive write lock
          return lock_to_existing_batch{
            .ro_lock = batch->to_read_only(),
          };
        }

        if (mut_accessor.get_current_tier() == cucascade::memory::Tier::GPU) {
          // Upgraded to a DIFFERENT GPU in the gap: never move a GPU-resident batch cross-device
          // (that would steal it from the device that just materialized it) — clone instead. The
          // clone happens under the exclusive lock we already hold; pinning the state here avoids
          // yet another non-atomic lock transition.
          // TODO(dhruv9vats): attach a DataBatch probe so compute IDs resolve to a traced clone.
          auto clone = mut_accessor.clone_to<cucascade::gpu_table_representation>(
            registry, sirius::get_next_batch_id(), target_space, stream);
          return lock_to_new_batch{
            .new_batch = clone,
            .ro_lock   = clone->to_read_only(),
          };
          // mut_accessor to the original batch dropped.
        }
        auto const from_tier  = mut_accessor.get_current_tier();
        auto const from_bytes = acct::enabled() && mut_accessor.get_data() != nullptr
                                  ? mut_accessor.get_data()->get_size_in_bytes()
                                  : std::size_t{0};
        bool const via_host   = restore_input_via_host(mut_accessor, registry, stream);
        mut_accessor.convert_to<cucascade::gpu_table_representation>(
          registry, target_space, stream);
        if (acct::enabled()) {
          auto& c = acct::get();
          c.restore_lock.add(0, lock_start, lock_end);
          (from_tier == cucascade::memory::Tier::DISK ? c.restore_from_disk : c.restore_from_host)
            .add(from_bytes, lock_end, acct::clock::now());
        }
        // The host->GPU converter allocates on a stream of the GPU space's pool; consumers expect
        // the task's stream, as after a direct disk->GPU read.
        if (via_host) { mut_accessor.rebind_stream(stream); }

        // exclusive mutable access dropped.
      }

      return lock_to_existing_batch{
        .ro_lock = batch->to_read_only(),
      };
    }
    case cucascade::memory::Tier::HOST: {
      {
        // release the read lock to get mutable access
        std::ignore = cucascade::data_batch::to_idle(std::move(read_accessor));
        cucascade::mutable_data_batch mut_accessor = batch->to_mutable();
        // Same non-atomic-upgrade race as the GPU arm: skip if already in the target space.
        if (mut_accessor.get_memory_space() == nullptr ||
            mut_accessor.get_memory_space()->get_id() != target_space->get_id()) {
          auto host_reservation =
            const_cast<cucascade::memory::memory_space*>(target_space)
              ->make_reservation_or_null(mut_accessor.get_data()->get_size_in_bytes());
          if (host_reservation != nullptr) {
            mut_accessor.convert_to<cucascade::host_data_representation>(
              registry, *host_reservation, stream);
          } else {
            SIRIUS_LOG_WARN(
              "lock_or_prepare_batch: host reservation failed for batch {} ({} bytes) — "
              "proceeding without reservation, converter may OOM",
              mut_accessor.get_batch_id(),
              mut_accessor.get_data()->get_size_in_bytes());
            mut_accessor.convert_to<cucascade::host_data_representation>(
              registry, target_space, stream);
          }
        }
        // exclusive mutable access dropped.
      }
      return lock_to_existing_batch{
        .ro_lock = batch->to_read_only(),
      };
    }
    default:
      SIRIUS_LOG_ERROR("lock_or_prepare_batch: unsupported target tier for batch {}",
                       read_accessor.get_batch_id());
      return std::nullopt;
  }
}

/// Whether a batch cannot come back to @p space however long it waits: a reservation past a space's
/// whole size is an error rather than a wait. The device takes such a batch instead.
inline bool larger_than_whole_space(const cucascade::read_only_data_batch& ro,
                                    const cucascade::memory::memory_space& space)
{
  const auto* data = ro.get_data();
  return data != nullptr && data->get_size_in_bytes() > space.get_max_memory();
}

}  // namespace pipeline
}  // namespace sirius
