#!/usr/bin/env bash
# Section 6.4, Figure 10a: kernel variants of the exact join on 3-large-1024
# (100k probe rows, 900k build rows, k = 10), and cuVS brute force.
#
# Needs: $DB_DIR/h1024.db (tables corpus, probe), $DB_DIR/h1024_order.db (tables
# corpus_published, probe), $DATA_DIR/npy/{c,p}1024.npy (stage_3large.py), a cuVS 26.08 Python in
# $CUVS_PYTHON. The FP16/INT8 separate-filter bars also need a second Sirius build
# with patches/unfused_screen_switch.diff: set SIRIUS_DUCKDB_UNFUSED and
# SIRIUS_EXT_UNFUSED, or pass --fused-only to skip those two bars.
set -euo pipefail
S=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$S/config.sh"
CUVS_PYTHON=${CUVS_PYTHON:-$PYTHON}
CELLS=all
[ "${1:-}" = "--fused-only" ] && CELLS=fused
ulimit -n "$(ulimit -Hn)"

for rep in 1 2 3; do
  NPY_DIR=${NPY_DIR:-$DATA_DIR/npy} "$CUVS_PYTHON" "$S/cuvs_bruteforce.py" "$rep"
done
"$PYTHON" - "$RESULTS_DIR/kernel_design_cuvs.jsonl" <<'PY'
import json, statistics, sys, collections
by = collections.defaultdict(list)
for line in open(sys.argv[1]):
    r = json.loads(line)
    if "total_s" in r: by[r["variant"]].append(r["total_s"])
best = min(by, key=lambda v: statistics.median(by[v]))
print(f"cuVS brute force FP32 (existing top-k kernel): {statistics.median(by[best]):.2f} s ({best}, median of {len(by[best])} processes)")
PY

"$PYTHON" "$S/kernel_design.py" --reps 3 --cells "$CELLS"
