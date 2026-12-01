-- J3 (per-row top-5 join): recommendations for the reviews of one nation's customers, minus their own reviews and the parts they already ordered.
SELECT count(*) AS recs
FROM (SELECT rv_reviewkey, rv_embedding, rv_custkey
      FROM reviews_v WHERE rv_custkey IN (
        SELECT c_custkey FROM customer
        JOIN nation ON c_nationkey = n_nationkey
        WHERE n_name = 'GERMANY')) q,
  LATERAL (SELECT r2.rv_partkey, r2.rv_custkey,
      array_cosine_similarity(
        q.rv_embedding, r2.rv_embedding) AS sim
    FROM reviews_v r2
    ORDER BY sim DESC LIMIT 5) m
WHERE q.rv_custkey <> m.rv_custkey
  AND NOT EXISTS (
    SELECT 1 FROM orders o
    JOIN lineitem l ON o.o_orderkey = l.l_orderkey
    WHERE o.o_custkey = q.rv_custkey
      AND l.l_partkey = m.rv_partkey);
