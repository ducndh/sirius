#!/usr/bin/env bash
# Writes the engine's YAML config for one disk-tier vector join run and marks the tier directory.
# usage: make_config.sh <out.yaml>
# Environment (defaults in brackets):
#   TIER_DIR          disk tier directory, on the tier drive; created and marked with .vecjoin_tier   [required]
#   TIER_GB           disk tier capacity in GB (10^9); keep it under the drive's free space          [required]
#   GPU_FRACTION      share of device memory the engine may use                                   [0.563]
#   GPU_BYTES         absolute device limit in bytes; wins over GPU_FRACTION                       [unset]
#   HOST_POOL_GB      engine host pool in GB; must leave room for DuckDB and per-row state         [80]
#   DIRECT_IO         1: the tier goes through io_uring (allow_gds: false), which reads and writes    [1]
#                     with O_DIRECT where the filesystem allows it; 0: cuFile where the mount serves GDS
#   DOWNGRADE_THREADS threads moving batches down the tiers                                         [1]
#   SORT_PART_BYTES   build's cluster-range size, at most 4e9; lowered to what the GPU limit holds   [4000000000]
#                     (a range's merge holds about 4x its bytes on the device: see below)
#   SORT_PART_CHECK   0: keep SORT_PART_BYTES even if a merge range cannot fit the GPU limit           [1]
#   CONCAT_BYTES      engine batch concatenation size                                               [250000000]
#   REACTORS          io_uring reactors of the scan                                                 [16]
set -euo pipefail
out=${1:?usage: make_config.sh <out.yaml>}
: "${TIER_DIR:?set TIER_DIR}" "${TIER_GB:?set TIER_GB}"
GPU_FRACTION=${GPU_FRACTION:-0.563}; HOST_POOL_GB=${HOST_POOL_GB:-80}; DIRECT_IO=${DIRECT_IO:-1}
DOWNGRADE_THREADS=${DOWNGRADE_THREADS:-1}; SORT_PART_BYTES=${SORT_PART_BYTES:-4000000000}
CONCAT_BYTES=${CONCAT_BYTES:-250000000}; REACTORS=${REACTORS:-16}
# The build merges each cluster range on the device: its input batches stay held while cudf::merge writes the merged
# table, and the merged table is copied out in CONCAT_BYTES pieces, so a range peaks at about 4x its bytes (seen: 3
# ranges' worth allocated and a 4th asked). Ranges are SORT_PART_BYTES of FP32 rows (rows x (4 d + 16) bytes), even in
# cluster ids and so up to ~10% larger in rows. A range that cannot fit fails with "OOM at operator MERGE_SORT" on
# every one of the engine's 100 retries. Keep 4.4 x SORT_PART_BYTES + 0.5 GiB under the GPU limit (FP32 tier; the
# half tier stores half the bytes per range).
if [ "${SORT_PART_CHECK:-1}" = 1 ]; then
  if [ -n "${GPU_BYTES:-}" ]; then limit=$GPU_BYTES
  else total_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9)
       limit=$(awk -v t="${total_mib:-0}" -v f="$GPU_FRACTION" 'BEGIN {printf "%.0f", t * 1048576 * f}'); fi
  fit=$(awk -v l="$limit" 'BEGIN {v = (l - 0.5 * 1073741824) / 4.4; v = int(v / 1e8) * 1e8; printf "%.0f", (v > 0 ? v : 0)}')
  if [ "$limit" -gt 0 ] && [ "$(awk -v a="$SORT_PART_BYTES" -v b="$fit" 'BEGIN {print (a > b)}')" = 1 ]; then
    [ "$fit" -ge 500000000 ] || { echo "make_config: GPU limit $limit B holds no build merge range of 0.5 GB (needs ~4.4x the range + 0.5 GiB); raise the GPU limit" >&2; exit 2; }
    echo "make_config: SORT_PART_BYTES $SORT_PART_BYTES lowered to $fit: a merge range needs ~4.4x its bytes + 0.5 GiB on the device, the GPU limit is $limit B"
    SORT_PART_BYTES=$fit
  fi
fi
mkdir -p "$TIER_DIR"; touch "$TIER_DIR/.vecjoin_tier"
tier_abs=$(cd "$TIER_DIR" && pwd)
if [ -n "${GPU_BYTES:-}" ]; then gpu_line="usage_limit_bytes: $GPU_BYTES"; else gpu_line="usage_limit_fraction: $GPU_FRACTION"; fi
direct=""; [ "$DIRECT_IO" = 1 ] && direct="      allow_gds: false"
cat > "$out" <<YAML
sirius:
  telemetry:
    enable_quent: false
  topology:
    num_gpus: 1
  memory:
    gpu:
      $gpu_line
      reservation_limit_fraction: 1.0
    disk:
      disk_id: 0
      capacity_bytes: $(( TIER_GB * 1000000000 ))
      downgrade_root_dirs: $tier_abs
$direct
    host:
      capacity_bytes: $(( HOST_POOL_GB * 1000000000 ))
      downgrade_trigger_fraction: 0.85
      downgrade_stop_fraction: 0.7
      initial_number_pools: 10
      pool_size: 512
      block_size: 1048576
  executor:
    scan_manager:
      uring_n_reactors: $REACTORS
    pipeline:
      num_threads: 8
    task_creator:
      num_threads: 4
    downgrade:
      num_threads: $DOWNGRADE_THREADS
      monitor_period: 10ms
  operator_params:
    scan_task_batch_size: 100000000
    max_sort_partition_bytes: $SORT_PART_BYTES
    hash_partition_bytes: 100000000
    concat_batch_bytes: $CONCAT_BYTES
    max_build_hash_table_bytes: 90000000
YAML
sed -i '/^$/d' "$out"
echo "wrote $out (tier $tier_abs, ${TIER_GB} GB; host pool ${HOST_POOL_GB} GB; gpu ${GPU_BYTES:-fraction $GPU_FRACTION})"
