#!/usr/bin/env bash
# Runs SQL from stdin through the Sirius DuckDB CLI inside the repo's pixi environment.
# usage: duck.sh <database file> < script.sql
# Environment (defaults in brackets):
#   SIRIUS_DIR  repository root                                   [the repository holding this script]
#   CONFIG      the engine's YAML (make_config.sh)                [required unless SIRIUS_DISABLE=1]
#   DUCK_MEM    DuckDB's own memory_limit, apart from the pool    [30GB]
#   LOG_DIR     engine log directory                              [./sirius_logs]
#   LOG_LEVEL   engine log level                                  [info]
#   NUMA_NODE   bind host memory to this NUMA node with numactl   [unset]
#   SIRIUS_DISABLE=1 runs plain CPU DuckDB (no GPU), for checks on answers.
# Any SIRIUS_* variable already in the environment (SIRIUS_VSS_PRESET, switches) passes through.
# -no-agent keeps DuckDB's box output when an agent runs the CLI (the scripts parse it).
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SIRIUS_DIR=${SIRIUS_DIR:-$(git -C "$here" rev-parse --show-toplevel)}
db=${1:?usage: duck.sh <database file> < script.sql}
cli=$SIRIUS_DIR/sirius-duckdb/build/release/duckdb
ext=$SIRIUS_DIR/sirius-duckdb/build/release/extension/sirius/sirius.duckdb_extension
[ -f "$cli" ] && [ -x "$cli" ] && [ -f "$ext" ] || { echo "duck.sh: no CLI and extension under sirius-duckdb/build/release: run make sirius-duckdb" >&2; exit 2; }
if [ "${SIRIUS_DISABLE:-}" != 1 ]; then : "${CONFIG:?set CONFIG to the engine YAML}"; CONFIG=$(cd "$(dirname "$CONFIG")" && pwd)/$(basename "$CONFIG"); fi
LOG_DIR=${LOG_DIR:-$PWD/sirius_logs}; mkdir -p "$LOG_DIR"; LOG_DIR=$(cd "$LOG_DIR" && pwd)
case $db in /*|:memory:) ;; *) db=$PWD/$db;; esac
numa=(); [ -n "${NUMA_NODE:-}" ] && numa=(numactl --membind="$NUMA_NODE")
ulimit -n "$(ulimit -Hn)"
cd "$SIRIUS_DIR" && exec "${numa[@]}" pixi run -q --manifest-path "$SIRIUS_DIR/pixi.toml" env \
  ${CONFIG:+SIRIUS_CONFIG_FILE=$CONFIG} SIRIUS_LOG_BACKEND=spdlog SIRIUS_LOG_LEVEL="${LOG_LEVEL:-info}" \
  SIRIUS_LOG_DIR="$LOG_DIR" SIRIUS_VSS_BUILD_IN_QUERY=0 \
  stdbuf -oL -eL "$cli" -unsigned -no-agent -cmd "LOAD '$ext'" -cmd "SET memory_limit='${DUCK_MEM:-30GB}'" "$db"
