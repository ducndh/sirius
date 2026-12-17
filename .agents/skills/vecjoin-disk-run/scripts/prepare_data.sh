#!/usr/bin/env bash
# Checks a corpus table and makes the tables a run needs. Creates only NEW tables; never alters or drops the input table.
# usage: prepare_data.sh check     <db> <table>   shape, storage, deletes, value range (CPU only, queries only)
#        prepare_data.sh sample    <db> <table>   NEW table <table>_s<MOD>_<KEEP>: rows with hash(id) % MOD < KEEP (CPU only)
#        prepare_data.sh centroids <db> <table>   NEW table <CENTS>: k-means centroids fitted on the GPU over a 1/KMOD sample
# Environment (defaults in brackets):
#   ID_COL, VEC_COL      id and vector columns                                  [id, vec]
#   MOD, KEEP            sample: keep hash(id) % MOD < KEEP                       [1000, 13 (~1.3%)]
#   CLUSTERS             centroids: cluster count [rows / 13,900 rounded to 256, at least 1,024; the measured runs used ~13.9k rows a cluster]
#   KMOD                 centroids: fit on rows with hash(id) % KMOD = 0          [100]
#   CENTS                centroids table name                                    [<table>_cents]
#   CONFIG               engine YAML for the k-means fit (make_config.sh)         [required for centroids]
# The duck.sh variables (SIRIUS_DIR, DUCK_MEM, LOG_DIR) apply.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cmd=${1:?usage: prepare_data.sh check|sample|centroids <db> <table>}; db=${2:?db}; t=${3:?table}
ID=${ID_COL:-id}; V=${VEC_COL:-vec}
cpu() { SIRIUS_DISABLE=1 "$here/duck.sh" "$db"; }
case $cmd in
check)
  cpu <<SQL
.mode line
SELECT '$t' AS tbl, count(*) AS visible_rows FROM $t;
SELECT typeof($V) AS vec_type, array_length($V) AS dim, array_length($V) % 16 = 0 AS dim_multiple_of_16 FROM $t LIMIT 1;
SELECT sum(count) AS stored_rows FROM pragma_storage_info('$t') WHERE column_name = '$ID' AND segment_type <> 'VALIDITY';
.mode box
SELECT compression, count(*) AS segments, sum(count) AS values FROM pragma_storage_info('$t')
  WHERE column_name = '$V' AND segment_type = 'FLOAT' GROUP BY ALL ORDER BY segments DESC;
SELECT count(DISTINCT row_group_id) AS row_groups FROM pragma_storage_info('$t');
SELECT max(list_aggregate($V::FLOAT[], 'max')) AS max_value, min(list_aggregate($V::FLOAT[], 'min')) AS min_value,
       count(*) FILTER (WHERE list_aggregate(list_transform($V::FLOAT[], lambda x: abs(x)), 'max') > 65504) AS rows_beyond_half,
       count(*) AS rows_looked_at
  FROM $t TABLESAMPLE 1% (system);
SELECT count(*) AS sample_rows, count(DISTINCT $ID) AS distinct_ids FROM $t TABLESAMPLE 1% (system);
SQL
  echo "check: stored_rows must equal visible_rows (else the table has deleted rows: rewrite it into a new table);"
  echo "       compression must be Uncompressed or ALPRD for SIRIUS_VSS_HALF_FROM_TABLE; dim a multiple of 16;"
  echo "       rows_beyond_half > 0 is allowed but those probe blocks search in FP32 (slower); ids must be unique.";;
sample)
  MOD=${MOD:-1000}; KEEP=${KEEP:-13}; s=${t}_s${MOD}_${KEEP}
  cpu <<SQL
.timer on
CREATE TABLE $s AS SELECT $ID, $V FROM $t WHERE hash($ID) % $MOD < $KEEP;
CHECKPOINT;
SELECT '$s' AS sample_table, count(*) AS rows FROM $s;
SQL
  echo "sample: table $s";;
centroids)
  : "${CONFIG:?set CONFIG (make_config.sh) for the GPU k-means}"
  KMOD=${KMOD:-100}; c=${CENTS:-${t}_cents}; k=${t}_ksample
  rows=$(printf '.mode list\n.headers off\nSELECT count(*) FROM %s;\n' "$t" | cpu | tail -1 | tr -dc 0-9)
  dim=$(printf '.mode list\n.headers off\nSELECT array_length(%s) FROM %s LIMIT 1;\n' "$V" "$t" | cpu | tail -1 | tr -dc 0-9)
  CLUSTERS=${CLUSTERS:-$(( (rows / 13900 + 128) / 256 * 256 ))}; [ "$CLUSTERS" -ge 1024 ] || CLUSTERS=${CLUSTERS_MIN:-1024}
  echo "centroids: $rows rows x $dim, $CLUSTERS clusters (~$(( rows / CLUSTERS )) rows each), fit on hash($ID) % $KMOD = 0"
  cpu <<SQL
.timer on
CREATE TABLE $k AS SELECT $ID, $V FROM $t WHERE hash($ID) % $KMOD = 0;
CHECKPOINT;
SELECT '$k' AS fit_sample, count(*) AS rows FROM $k;
SQL
  "$here/duck.sh" "$db" <<SQL
.timer on
SELECT * FROM pin_table(name => '$k', tier => 'gpu', format => 'duckdb');
SELECT * FROM sirius_kmeans_fit('$k', '$V', name => 'cvec', n_clusters => $CLUSTERS);
CREATE TABLE $c AS SELECT cluster_id AS id, list(value ORDER BY dim_index)::FLOAT[$dim] AS vec
  FROM sirius_kmeans_centroids('cvec') GROUP BY cluster_id ORDER BY cluster_id;
CHECKPOINT;
SELECT '$c' AS centroids, count(*) AS rows FROM $c;
SQL
  printf 'DROP TABLE %s;\nCHECKPOINT;\n' "$k" | cpu > /dev/null
  echo "centroids: table $c (the fit sample $k was dropped)";;
*) echo "unknown command $cmd" >&2; exit 2;;
esac
