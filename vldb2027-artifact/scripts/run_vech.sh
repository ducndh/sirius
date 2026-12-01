#!/usr/bin/env bash
# Section 6.5, Figure 11: the eight Vec-H statements on Sirius and on DuckDB 2.0.
# usage: run_vech.sh [sirius|duckdb|all] [STATEMENT ...]
# Run stage_vech.sh first. Run one system at a time on an otherwise idle machine.
set -eu
source "$(dirname "$0")/config.sh"
WHAT=${1:-all}; shift || true
case $WHAT in
  sirius|duckdb) "$PYTHON" "$(dirname "$0")/vech.py" "$WHAT" "$@";;
  all) "$PYTHON" "$(dirname "$0")/vech.py" sirius "$@"; "$PYTHON" "$(dirname "$0")/vech.py" duckdb "$@";;
  *) echo "usage: $0 [sirius|duckdb|all] [STATEMENT ...]"; exit 2;;
esac
