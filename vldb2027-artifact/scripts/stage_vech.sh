#!/usr/bin/env bash
# Vec-H SF1 (industrial_and_scientific) into two DuckDB files:
#   $DB_DIR/vech.db       read by Sirius; written by the Sirius build's duckdb shell, default row groups
#   $DB_DIR/vech_rg8k.db  read by DuckDB 2.0; written by the DuckDB v2.0.0 CLI in 8,192-row groups
# The Vec-H data is published by the Vec-H authors (https://github.com/mageirakos/vec-h).
# usage: stage_vech.sh [download|sirius|duckdb|all]   (default all)
# env: DUCKDB_CLI = DuckDB v2.0.0 release CLI (config.sh)
set -eu
source "$(dirname "$0")/config.sh"
DUCKDB2=$DUCKDB_CLI
VECH_URL=${VECH_URL:-https://polybox.ethz.ch/index.php/s/tcFK2AHaMaBKHyw/download}
VECH_ZIP_BYTES=7080542903
SRC=$DATA_DIR/vech/sf1/vech-industrial_and_scientific-sf_1
SPILL=$WORK_DIR/spill; mkdir -p "$SPILL"
STEP=${1:-all}

download() {
  mkdir -p "$DATA_DIR/vech"; cd "$DATA_DIR/vech"
  [ -d "$SRC" ] && { echo "already unpacked: $SRC"; return; }
  curl -sSL -o vech-sf1.zip "$VECH_URL"
  [ "$(stat -c %s vech-sf1.zip)" = "$VECH_ZIP_BYTES" ] || { echo "size mismatch: vech-sf1.zip"; exit 1; }
  unzip -q vech-sf1.zip -d sf1 && rm -f vech-sf1.zip && rm -rf sf1/__MACOSX
}

tpch_tables() {
  for t in region nation supplier customer part partsupp orders lineitem; do
    echo "CREATE TABLE $t AS SELECT * FROM read_parquet('$SRC/tpch_parquet-sf1/$t.parquet');"
  done
}

stage_sirius() {
  local db=$DB_DIR/vech.db; rm -f "$db" "$db.wal"
  "$SIRIUS_DUCKDB" "$db" <<SQL
SET memory_limit='48GB'; SET threads=16; SET temp_directory='$SPILL'; SET max_temp_directory_size='20GB';
$(tpch_tables)
CREATE TABLE reviews_v AS SELECT rv_reviewkey, rv_partkey, rv_custkey, rv_rating, rv_helpful_vote, rv_embedding::FLOAT[1024] AS rv_embedding FROM read_parquet('$SRC/reviews.parquet');
CREATE TABLE images AS SELECT i_imagekey, i_partkey, i_variant, i_embedding::FLOAT[1152] AS i_embedding FROM read_parquet('$SRC/images.parquet');
CREATE TABLE images_main AS SELECT * FROM images WHERE i_variant = 'MAIN';
CHECKPOINT;
SELECT 'reviews_v' t, count(*) FROM reviews_v UNION ALL SELECT 'images_main', count(*) FROM images_main UNION ALL SELECT 'lineitem', count(*) FROM lineitem;
SQL
}

stage_duckdb() {
  local db=$DB_DIR/vech_rg8k.db; rm -f "$db" "$db.wal"
  "$DUCKDB2" -no-agent -csv <<SQL
SET memory_limit='64GB'; SET threads=$THREADS; SET temp_directory='$SPILL';
ATTACH '$db' AS d (ROW_GROUP_SIZE 8192); USE d;
$(tpch_tables)
CREATE TABLE reviews_v AS SELECT rv_reviewkey, rv_partkey, rv_custkey, rv_rating, rv_helpful_vote, rv_embedding::FLOAT[1024] AS rv_embedding FROM read_parquet('$SRC/reviews.parquet');
CREATE TABLE images_main AS SELECT i_imagekey, i_partkey, i_variant, i_embedding::FLOAT[1152] AS i_embedding FROM read_parquet('$SRC/images.parquet') WHERE i_variant = 'MAIN';
CHECKPOINT d;
SELECT 'reviews_v' t, (SELECT count(*) FROM reviews_v) n, (SELECT count(DISTINCT row_group_id) FROM pragma_storage_info('reviews_v')) row_groups
UNION ALL SELECT 'images_main', (SELECT count(*) FROM images_main), (SELECT count(DISTINCT row_group_id) FROM pragma_storage_info('images_main'))
UNION ALL SELECT 'lineitem', (SELECT count(*) FROM lineitem), (SELECT count(DISTINCT row_group_id) FROM pragma_storage_info('lineitem'));
SQL
}

case $STEP in
  download) download;;
  sirius) stage_sirius;;
  duckdb) stage_duckdb;;
  all) download; stage_sirius; stage_duckdb;;
  *) echo "usage: $0 [download|sirius|duckdb|all]"; exit 2;;
esac
# Expected rows: reviews_v 2,396,244; images_main 196,824; lineitem 6,001,215.
# vech_rg8k.db: reviews_v in 297 row groups, images_main in 27.
