#!/usr/bin/env bash
# Download the datasets of Table 5 and write the DuckDB files every experiment reads.
# usage: scripts/prepare_datasets.sh [marco|3large|c4|vech|all]
# Disk (DB_DIR + DATA_DIR): about 65 GB for marco.duckdb, 57 GB for the three MS MARCO DuckDB-baseline files,
# 45 GB of MS MARCO .npy downloads (files 00..11), the approximate-join file and arrays of stage_approx.py,
# about 45 GB for 3-large (Sirius, DuckDB and .npy copies), 58 GB for C4, and Vec-H (7.1 GB download).
set -euo pipefail
source "$(dirname "$0")/config.sh"
S=$ARTIFACT_DIR/scripts
WHAT=${1:-all}
URL=https://huggingface.co/datasets/CohereLabs/msmarco-v2.1-embed-english-v3/resolve/main/passages_npy

marco() {
  mkdir -p "$MARCO_NPY"
  for i in 00 01 02 03 04 05; do
    f=msmarco_v2.1_doc_segmented_$i.npy
    [ -f "$MARCO_NPY/$f" ] || { curl -sSfL --retry 8 --retry-delay 5 -o "$MARCO_NPY/$f.part" "$URL/$f" && mv "$MARCO_NPY/$f.part" "$MARCO_NPY/$f"; }
  done
  "$PYTHON" "$S/stage_marco.py" "$MARCO_NPY" "$DB_DIR" --keep-npy
  # Section 6.3 reads its own MS MARCO-10M file (other row-group size, 10M probe rows); it fetches files 06..11.
  "$PYTHON" "$S/stage_approx.py" "$MARCO_NPY" "$DB_DIR" "$STAGE_DIR"
}

case $WHAT in
  marco) marco ;;
  3large) "$PYTHON" "$S/stage_3large.py" "$DB_DIR" "$DATA_DIR/npy" ;;
  c4) "$PYTHON" "$S/stage_c4.py" "$DB_DIR" "$DATA_DIR/c4" ;;
  vech) bash "$S/stage_vech.sh" all ;;
  all) marco; "$PYTHON" "$S/stage_3large.py" "$DB_DIR" "$DATA_DIR/npy"; "$PYTHON" "$S/stage_c4.py" "$DB_DIR" "$DATA_DIR/c4"; bash "$S/stage_vech.sh" all ;;
  *) echo "usage: $0 [marco|3large|c4|vech|all]" >&2; exit 2 ;;
esac
