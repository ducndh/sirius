#!/usr/bin/env bash
# Section 6.2, exact join: Figures 4 (probe sweep), 5 (five datasets) and 6 (build-size and k sweeps).
# usage: scripts/run_exact.sh [sirius|faiss|duckdb|all]
# Needs the staged files of prepare_datasets.sh. Run one system at a time; nothing else on the GPU.
# Output: $RESULTS_DIR/exact_{sirius,faiss_cpu,duckdb}.jsonl, one record per timed run.
set -uo pipefail
source "$(dirname "$0")/config.sh"
S=$ARTIFACT_DIR/scripts
WHAT=${1:-all}
M=$DB_DIR/marco.duckdb

sirius() { # db corpus probe k corpus_tier probe_tier [exact_sirius.py options]; 3 processes per cell
  local db=$1 c=$2 p=$3 k=$4 ct=$5 pt=$6; shift 6
  for r in 1 2 3; do
    "$PYTHON" "$S/exact_sirius.py" --db "$db" --corpus "$c" --probe "$p" --k "$k" --corpus-tier "$ct" --probe-tier "$pt" \
      "$@" --rep $r --out "$RESULTS_DIR/exact_sirius.jsonl" | cut -c1-400
  done
}

# Each cell below is run the way the paper's value was measured; the value is the median over the three
# processes of the field named in the comment. Options per procedure:
LISTS="--route lists --warmup full --warm probe10k"           # k-means fit N=1 + codes, then the join (charged)
STMT="--route stmt --warmup full --warm probe10k"             # codes built inside the join statement
PICK="--route stmt --codes cost --warmup simple --warm probe10k"  # the engine's own code choice

if [ "$WHAT" = sirius ] || [ "$WHAT" = all ]; then
  # Figure 4, MS MARCO-1M, k = 10, value t_oneshot. 1-100 probe rows: the default planner (FP32 brute force there).
  for p in probe1 probe10 probe100; do
    sirius "$M" marco_1m $p 10 gpu gpu --route stmt --codes cost --access-path cost --warmup full-brute --warm probe10k
  done
  sirius "$M" marco_1m probe1k   10 gpu gpu  $STMT --codes float16
  sirius "$M" marco_1m probe10k  10 gpu gpu  $LISTS --codes int8      # also Figure 5 (MS MARCO-1M) and Figure 6
  sirius "$M" marco_1m probe100k 10 gpu gpu  $PICK
  sirius "$M" marco_1m probe1m   10 gpu host $PICK
  # Figure 6(a), 10k probe rows, value t_oneshot: 3M build rows on the GPU, 10M in host memory (also Figure 5).
  sirius "$M" marco_3m  probe10k 10 gpu  gpu $LISTS --codes int8
  sirius "$M" marco_10m probe10k 10 host gpu $LISTS --codes int8
  # Figure 6(b), MS MARCO-1M, 10k probe rows, value t_oneshot (k = 10 above).
  sirius "$M" marco_1m probe10k 1    gpu gpu $PICK
  sirius "$M" marco_1m probe10k 100  gpu gpu $STMT --codes float16
  sirius "$M" marco_1m probe10k 1000 gpu gpu $STMT --codes float16
  # Figure 5, value t_warm (fit + codes + median of the joins after the first).
  sirius "$DB_DIR/h1024.db" corpus probe 10 gpu gpu --route lists --codes int8 --warmup none --probe-source scan
  sirius "$DB_DIR/h3072.db" corpus probe 10 gpu gpu --route lists --codes int8 --warmup none --probe-source scan
  sirius "$DB_DIR/openai_c4.duckdb" openai_c4 c4_query 10 host gpu --route lists --codes float16 --warmup simple --probe-source scan
fi

if [ "$WHAT" = faiss ] || [ "$WHAT" = all ]; then
  F="$RESULTS_DIR/exact_faiss_cpu.jsonl"
  "$FAISS_PYTHON" "$S/exact_faiss_cpu.py" --db "$M" --corpus marco_1m --probe probe1m --ms 1,10,100,1000,10000,100000,1000000 --out "$F"
  "$FAISS_PYTHON" "$S/exact_faiss_cpu.py" --db "$M" --corpus marco_1m --probe probe10k --ms 10000 --k 1,100,1000 --out "$F"
  "$FAISS_PYTHON" "$S/exact_faiss_cpu.py" --db "$M" --corpus marco_3m --probe probe10k --ms 10000 --out "$F"
  "$FAISS_PYTHON" "$S/exact_faiss_cpu.py" --db "$M" --corpus marco_10m --probe probe10k --ms 10000 --out "$F"
  "$FAISS_PYTHON" "$S/exact_faiss_cpu.py" --db "$DB_DIR/h1024.db" --corpus corpus --probe probe --ms 100000 --warmup 1000 --out "$F"
  "$FAISS_PYTHON" "$S/exact_faiss_cpu.py" --db "$DB_DIR/h3072.db" --corpus corpus --probe probe --ms 100000 --warmup 1000 --out "$F"
  "$FAISS_PYTHON" "$S/exact_faiss_cpu.py" --db "$DB_DIR/openai_c4.duckdb" --corpus openai_c4 --probe c4_query --ms 1000 --warmup 10 --out "$F"
fi

if [ "$WHAT" = duckdb ] || [ "$WHAT" = all ]; then
  D="$RESULTS_DIR/exact_duckdb.jsonl"
  # Runs on fewer probe rows than the paper's count are scaled to it (--paper) and drawn hollow in the figures.
  "$PYTHON" "$S/exact_duckdb.py" --db "$DB_DIR/marco1m_rg8k.db" --ms 1,10,100,1000,10000 --out "$D"
  for k in 1 100 1000; do "$PYTHON" "$S/exact_duckdb.py" --db "$DB_DIR/marco1m_rg8k.db" --k $k --ms 10000 --out "$D"; done
  "$PYTHON" "$S/exact_duckdb.py" --db "$DB_DIR/marco3m_rg8k.db"  --ms 3000  --paper 10000  --out "$D"
  "$PYTHON" "$S/exact_duckdb.py" --db "$DB_DIR/marco10m_rg8k.db" --ms 3000  --paper 10000  --out "$D"
  "$PYTHON" "$S/exact_duckdb.py" --db "$DB_DIR/h1024_rg8k.db"    --ms 10000 --paper 100000 --out "$D"
  "$PYTHON" "$S/exact_duckdb.py" --db "$DB_DIR/h3072_rg8k.db"    --ms 4000  --paper 100000 --out "$D"
  "$PYTHON" "$S/exact_duckdb.py" --db "$DB_DIR/c4_rg8k.db"       --ms 1000  --out "$D"
fi
