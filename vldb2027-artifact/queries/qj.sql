-- QJ (per-row top-5 join): the nearest reviews of each review of one brand's parts, counted by the other brands they hit.
SELECT p.p_brand, count(*) AS matches,
       round(avg(m.sim), 4) AS mean_sim
FROM (SELECT r.rv_reviewkey, r.rv_embedding
      FROM reviews_v r
      JOIN part p ON r.rv_partkey = p.p_partkey
      WHERE p.p_brand = 'Brand#13'
        AND p.p_container = 'SM DRUM') q,
  LATERAL (SELECT r2.rv_partkey,
      array_cosine_similarity(
        q.rv_embedding, r2.rv_embedding) AS sim
    FROM reviews_v r2
    ORDER BY sim DESC LIMIT 5) m
  JOIN part p ON m.rv_partkey = p.p_partkey
WHERE p.p_brand <> 'Brand#13'
GROUP BY p.p_brand
ORDER BY matches DESC, p.p_brand LIMIT 5;
