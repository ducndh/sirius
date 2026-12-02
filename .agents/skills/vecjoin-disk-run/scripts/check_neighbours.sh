#!/usr/bin/env bash
# Row-by-row check of a run's answer against a reference answer (parquet files of left_id, right_id, distance).
# usage: check_neighbours.sh <ref.parquet> <test.parquet>
# Environment (defaults in brackets):
#   K          neighbours per row                                                                    [10]
#   REF_NEXT   the reference run again with k+1 (parquet): a differing row whose reference k-th and
#              (k+1)-th distances are equal is a tie                                                [unset]
#   DB, TABLE  database and corpus table (id, vec): recompute FP32 distances of every pair of the
#              differing rows on the CPU; a row is wrong only if the test's k-th is farther than
#              the reference's (reads the table's vectors once: minutes on a large table)             [unset]
#   ID_COL, VEC_COL                                                                                  [id, vec]
#   TIE_REL    without REF_NEXT or DB: a differing row is a tie when every pair in the difference is
#              within this relative distance of the reference's k-th distance (approximate: the
#              general mode reports distances to half rows unless SIRIUS_VSS_HALF_EXACT_DISTANCES=1)  [1e-5]
# Prints: pairs and probe rows of each side, rows differing, rows not explained by ties under each rule given.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ref=$(realpath "${1:?ref.parquet}"); test=$(realpath "${2:?test.parquet}"); K=${K:-10}; TIE_REL=${TIE_REL:-1e-5}
ID=${ID_COL:-id}; V=${VEC_COL:-vec}
db=":memory:"; [ -n "${DB:-}" ] && db=$(realpath "$DB")
{
cat <<SQL
.mode line
CREATE TEMP TABLE r AS SELECT left_id, right_id, distance FROM '$ref';
CREATE TEMP TABLE t AS SELECT left_id, right_id, distance FROM '$test';
SELECT (SELECT count(*) FROM r) AS ref_pairs, (SELECT count(DISTINCT left_id) FROM r) AS ref_probe_rows,
       (SELECT count(*) FROM t) AS test_pairs, (SELECT count(DISTINCT left_id) FROM t) AS test_probe_rows,
       (SELECT count(*) FROM (SELECT left_id FROM t GROUP BY left_id HAVING count(DISTINCT right_id) <> $K)) AS test_rows_without_k;
CREATE TEMP TABLE d AS (SELECT left_id, right_id FROM r EXCEPT SELECT left_id, right_id FROM t)
  UNION ALL (SELECT left_id, right_id FROM t EXCEPT SELECT left_id, right_id FROM r);
SELECT count(DISTINCT left_id) AS rows_differing FROM d;
CREATE TEMP TABLE kth AS SELECT left_id, max(distance) AS dk FROM r GROUP BY left_id;
SELECT count(*) AS differing_not_within_tie_rel_$(echo "$TIE_REL" | tr -c '0-9a-z\n' '_') FROM (
  SELECT dd.left_id, bool_and(abs(dd.distance - kth.dk) <= $TIE_REL * kth.dk) AS tied FROM (
    SELECT d.left_id, coalesce(r.distance, t.distance) AS distance FROM d
      LEFT JOIN r USING (left_id, right_id) LEFT JOIN t USING (left_id, right_id)) dd
  JOIN kth USING (left_id) GROUP BY dd.left_id) WHERE NOT tied;
SQL
if [ -n "${REF_NEXT:-}" ]; then cat <<SQL
CREATE TEMP TABLE tied AS SELECT left_id FROM (SELECT left_id, distance,
    row_number() OVER (PARTITION BY left_id ORDER BY distance) AS rk FROM '$(realpath "$REF_NEXT")')
  WHERE rk IN ($K, $K + 1) GROUP BY left_id HAVING count(*) = 2 AND min(distance) = max(distance);
SELECT count(DISTINCT left_id) AS differing_not_tied_by_k_plus_1 FROM d WHERE left_id NOT IN (SELECT left_id FROM tied);
SQL
fi
if [ -n "${DB:-}" ] && [ -n "${TABLE:-}" ]; then cat <<SQL
CREATE TEMP TABLE rows_d AS SELECT DISTINCT left_id FROM d;
CREATE TEMP TABLE pairs_d AS SELECT 'r' AS side, left_id, right_id FROM r WHERE left_id IN (SELECT left_id FROM rows_d)
  UNION ALL SELECT 't', left_id, right_id FROM t WHERE left_id IN (SELECT left_id FROM rows_d);
CREATE TEMP TABLE vecs AS SELECT $ID AS id, $V AS v FROM $TABLE
  WHERE $ID IN (SELECT left_id FROM rows_d UNION SELECT right_id FROM pairs_d);
CREATE TEMP TABLE exact AS SELECT p.side, p.left_id, array_distance(a.v, b.v) AS dist FROM pairs_d p
  JOIN vecs a ON a.id = p.left_id JOIN vecs b ON b.id = p.right_id;
SELECT count(*) FILTER (WHERE tk > rk * (1 + 1e-6)) AS test_kth_farther_than_ref,
       count(*) FILTER (WHERE tk < rk * (1 - 1e-6)) AS test_kth_nearer_than_ref, count(*) AS rows_rechecked
  FROM (SELECT left_id, max(dist) FILTER (WHERE side = 'r') AS rk, max(dist) FILTER (WHERE side = 't') AS tk
        FROM exact GROUP BY left_id);
SQL
fi
} | SIRIUS_DISABLE=1 "$here/duck.sh" "$db"
