#!/usr/bin/env bash
# Section 6.3, approximate join on MS MARCO-10M: Figure 7 / Table 6, Figure 8, Figure 9.
#
#   bash scripts/run_approx.sh [stage|truth|sirius|fig9|ivfsq|hnsw|all]
#
# Sirius runs use the (N, n_p) the paper reports for each target. CALIBRATE=1 searches n_p
# again instead (one calibration process on a 6% ladder, then 3 processes at the smallest n_p
# that reaches the target, stepping up when one of them misses).
# Results: $RESULTS_DIR/approx_*.jsonl. Run one GPU job at a time.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/config.sh"
ulimit -n "$(ulimit -Hn)"

DB=$DB_DIR/marco_approx.duckdb
CFG=$ARTIFACT_DIR/configs/sirius_approx.yaml
CALIBRATE=${CALIBRATE:-0}
SIR="$PYTHON $HERE/approx_sirius.py --db $DB"
T1M=$TRUTH_DIR/sirius_truth1m.npy
TS10K=$TRUTH_DIR/sirius_truth_s10k.npy
TS="s100k=$TRUTH_DIR/p10_s100k.npy,stride100=$TRUTH_DIR/p10_stride100.npy"
mkdir -p "$TRUTH_DIR"

stage() {
  $PYTHON "$HERE/stage_approx.py" "$MARCO_NPY" "$DB_DIR" "$STAGE_DIR"
}

truth() {
  # Exact answers for the baselines (float64 re-rank) and for the 10M probe samples.
  $CUVS_PYTHON "$HERE/ground_truth.py" probe1m "$STAGE_DIR" "$TRUTH_DIR"
  $CUVS_PYTHON "$HERE/ground_truth.py" samples "$STAGE_DIR" "$TRUTH_DIR" "$DB"
  # Sirius's exact join over all 1M probe rows: Table 6's exact 1M row and the answer the
  # partitioned join's recall at 10k and 1M probe rows is scored against.
  $SIR --probe probe1m --mode exact --config "$CFG" --procs 1 --later 1 --save-truth "$T1M" \
       --out "$RESULTS_DIR/approx_exact.jsonl"
  $PYTHON "$HERE/ground_truth.py" every100 "$T1M" "$TS10K"
}

# cell PROBE N NP N0 TARGET [extra args]: the paper's n_p, or a ladder from N0 with CALIBRATE=1
cell() {
  local probe=$1 n=$2 np=$3 n0=$4 target=$5; shift 5
  if [ "$CALIBRATE" = 1 ]; then sel="--ladder $n0"; else sel="--nprobes $np"; fi
  $SIR --probe "$probe" --N "$n" $sel --target "$target" "$@"
}

sirius() {
  local out=$RESULTS_DIR/approx_sirius.jsonl
  # Figure 8 (and Table 6 / Figure 7 at 1M probe rows: the 0.90 cell): probe1m, full GPU.
  cell probe1m 2048 27  27  0.90  --config "$CFG" --truth "$T1M" --out "$out"
  cell probe1m 2048 54  54  0.95  --config "$CFG" --truth "$T1M" --out "$out"
  cell probe1m 4096 128 128 0.97  --config "$CFG" --truth "$T1M" --out "$out"
  cell probe1m 4096 171 152 0.98  --config "$CFG" --truth "$T1M" --out "$out"
  cell probe1m 4096 256 256 0.99  --config "$CFG" --truth "$T1M" --out "$out"
  cell probe1m 4096 413 390 0.995 --config "$CFG" --truth "$T1M" --out "$out"

  # Table 6 / Figure 7 at 10k probe rows (every 100th row of probe1m), recall >= 0.90.
  if [ "$CALIBRATE" = 1 ]; then sel="--ladder-values 3,4,5,6,7,8,9,10,12"; else sel="--nprobes 7"; fi
  $SIR --probe probe_s10k --N 256 $sel --target 0.90 --config "$CFG" --truth "$TS10K" --out "$out"
  $SIR --probe probe_s10k --mode exact --procs 1 --later 3 --config "$CFG" --truth "$TS10K" --out "$RESULTS_DIR/approx_exact.jsonl"

  # Table 6 / Figure 7 at 10M probe rows (ids 10M..20M-1), one process; recall on the two
  # 100k samples, passing at s100k >= 0.902 and stride100 >= 0.90.
  local np10m=17
  if [ "$CALIBRATE" = 1 ]; then
    $SIR --probe probe_samp --N 4096 --ladder-values 14,15,16,17,18,19,20,21,22,24,26,28 --procs 0 \
         --truth "$TS" --gate s100k=0.902,stride100=0.90 --config "$CFG" --out "$RESULTS_DIR/approx_10m_calibration.jsonl" \
      | tee "$WORK_DIR/approx_10m_calibration.txt"
    np10m=$($PYTHON -c "import json,sys; r=[json.loads(l) for l in open(sys.argv[1]) if '\"calibration\"' in l][-1]; print(r['passing'][0])" \
            "$WORK_DIR/approx_10m_calibration.txt")
  fi
  $SIR --probe probe10m --N 4096 --nprobes "$np10m" --procs 1 --later 1 --truth "$TS" --gate s100k=0.902,stride100=0.90 \
       --config "$CFG" --out "$out"
  $SIR --probe probe10m --mode exact --procs 1 --later 0 --truth "$TS" --config "$CFG" --out "$RESULTS_DIR/approx_exact.jsonl"
}

fig9() {
  # Figure 9: Sirius's GPU memory pool capped at 8, 4 and 2 GB; recall >= 0.90 at 1M probe rows.
  local out=$RESULTS_DIR/approx_fig9.jsonl
  cell probe1m 2048 27 27 0.90 --config "$ARTIFACT_DIR/configs/sirius_approx_cap8gb.yaml" --truth "$T1M" --out "$out"
  cell probe1m 2048 29 27 0.90 --config "$ARTIFACT_DIR/configs/sirius_approx_cap4gb.yaml" --truth "$T1M" --out "$out"
  cell probe1m 2048 29 27 0.90 --config "$ARTIFACT_DIR/configs/sirius_approx_cap2gb.yaml" --truth "$T1M" --out "$out"
  for g in 8 4 2; do
    $SIR --probe probe1m --mode exact --procs 1 --later 1 --truth "$T1M" \
         --config "$ARTIFACT_DIR/configs/sirius_approx_cap${g}gb.yaml" --out "$out"
  done
  # IVF-SQ at its recall-0.90 point, index built under the same caps (the paper reports that it
  # fails to build: the finished index alone is 10.3 GB).
  for b in 8e9 4e9 2e9; do
    $CUVS_PYTHON "$HERE/ivfsq_grid.py" onem --cfg 16384:256:20 --nprobe 100 --limit "$b" --out "$out" || true
  done
}

ivfsq() {
  # cuVS Bench default grid: screen every build point, then select and confirm per target.
  local scr=$RESULTS_DIR/approx_ivfsq_screen.jsonl
  local bp=1,5,10,20,50,100,200 lp=10,20,50,100,200,500,1000
  for c in 1024:256:25:$bp 2048:256:25:$bp 4096:256:25:$bp 8192:256:20:$lp 16384:256:20:$lp 32768:256:20:$lp; do
    $CUVS_PYTHON "$HERE/ivfsq_grid.py" screen --cfg "${c%:*}" --probes "${c##*:}" --out "$scr"
  done
  $CUVS_PYTHON "$HERE/ivfsq_grid.py" select --screen "$scr" --out "$RESULTS_DIR/approx_ivfsq_select.jsonl"
  # 10M probe rows, at the recall-0.90 build point of the 1M selection.
  $CUVS_PYTHON "$HERE/ivfsq_grid.py" probe10m --cfg 16384:256:20 --probes 50,100,200 --gate 0.902 --target 0.90 \
       --npy-dir "$MARCO_NPY" --out "$RESULTS_DIR/approx_ivfsq_10m.jsonl"
}

hnsw() {
  $PYTHON "$HERE/duckdb_hnsw.py" --out "$RESULTS_DIR/approx_duckdb_hnsw.jsonl"
}

case "${1:-all}" in
  stage) stage ;; truth) truth ;; sirius) sirius ;; fig9) fig9 ;; ivfsq) ivfsq ;; hnsw) hnsw ;;
  all) stage; truth; sirius; fig9; ivfsq; hnsw ;;
  *) echo "usage: $0 [stage|truth|sirius|fig9|ivfsq|hnsw|all]" >&2; exit 2 ;;
esac
