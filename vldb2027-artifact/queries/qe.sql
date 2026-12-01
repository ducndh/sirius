-- QE (per-row top-10 join): recommendations for low-rated reviews of one customer segment, keeping 5-star matches for parts the customer never ordered.
SELECT c.c_name, count(*) AS recs
FROM (SELECT r.rv_reviewkey, r.rv_embedding,
             r.rv_custkey
      FROM reviews_v r
      JOIN customer c ON r.rv_custkey = c.c_custkey
      JOIN nation n ON c.c_nationkey = n.n_nationkey
      WHERE n.n_name = 'GERMANY'
        AND c.c_mktsegment = 'AUTOMOBILE'
        AND r.rv_rating <= 2
        AND r.rv_helpful_vote >= 1) q,
  LATERAL (SELECT r2.rv_partkey, r2.rv_custkey,
      r2.rv_rating,
      array_cosine_similarity(
        q.rv_embedding, r2.rv_embedding) AS sim
    FROM reviews_v r2
    ORDER BY sim DESC LIMIT 10) m
  JOIN customer c ON c.c_custkey = q.rv_custkey
WHERE m.rv_rating = 5
  AND q.rv_custkey <> m.rv_custkey
  AND NOT EXISTS (
    SELECT 1 FROM orders o
    JOIN lineitem l ON o.o_orderkey = l.l_orderkey
    WHERE o.o_custkey = q.rv_custkey
      AND l.l_partkey = m.rv_partkey)
GROUP BY c.c_name
ORDER BY recs DESC, c.c_name LIMIT 5;
