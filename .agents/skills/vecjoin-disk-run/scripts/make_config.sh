#!/usr/bin/env bash
# Writes the engine's YAML config for one disk-tier vector join run and marks the tier directory.
# usage: make_config.sh <out.yaml>
# Environment (defaults in brackets):
#   TIER_DIR          disk tier directory, on the tier drive; created and marked with .vecjoin_tier   [required]
#   TIER_GB           disk tier capacity in GB (10^9); keep it under the drive's free space          [required]
#   GPU_FRACTION      share of device memory the engine may use                                   [0.563]
#   GPU_BYTES         absolute device limit in bytes; wins over GPU_FRACTION                       [unset]
#   HOST_POOL_GB      engine host pool in GB; must leave room for DuckDB and per-row state         [80]
#   DIRECT_IO         1: the tier reads and writes with O_DIRECT                                    [1]
#   DOWNGRADE_THREADS threads moving batches down the tiers                                         [1]
#   SORT_PART_BYTES   build's cluster-range size, at most 4e9                                       [4000000000]
#   CONCAT_BYTES      engine batch concatenation size                                               [250000000]
#   REACTORS          io_uring reactors of the scan                                                 [16]
set -euo pipefail
out=${1:?usage: make_config.sh <out.yaml>}
: "${TIER_DIR:?set TIER_DIR}" "${TIER_GB:?set TIER_GB}"
GPU_FRACTION=${GPU_FRACTION:-0.563}; HOST_POOL_GB=${HOST_POOL_GB:-80}; DIRECT_IO=${DIRECT_IO:-1}
DOWNGRADE_THREADS=${DOWNGRADE_THREADS:-1}; SORT_PART_BYTES=${SORT_PART_BYTES:-4000000000}
CONCAT_BYTES=${CONCAT_BYTES:-250000000}; REACTORS=${REACTORS:-16}
mkdir -p "$TIER_DIR"; touch "$TIER_DIR/.vecjoin_tier"
tier_abs=$(cd "$TIER_DIR" && pwd)
if [ -n "${GPU_BYTES:-}" ]; then gpu_line="usage_limit_bytes: $GPU_BYTES"; else gpu_line="usage_limit_fraction: $GPU_FRACTION"; fi
direct=""; [ "$DIRECT_IO" = 1 ] && direct="      direct_io: true"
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
