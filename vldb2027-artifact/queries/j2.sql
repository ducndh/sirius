-- J2 (per-row top-1 join): from the reviews of the top-revenue suppliers' parts to the reviews of the top-balance suppliers' parts.
WITH rev AS (
  SELECT l_suppkey AS s,
    sum(l_extendedprice*(1-l_discount)) AS r
  FROM lineitem
  WHERE l_shipdate >= DATE '1996-01-01'
    AND l_shipdate < DATE '1996-04-01'
  GROUP BY 1 ORDER BY r DESC LIMIT 10),
bal AS (SELECT s_suppkey AS s FROM supplier
  ORDER BY s_acctbal DESC LIMIT 10),
lhs AS (SELECT rv_reviewkey, rv_embedding
  FROM reviews_v WHERE rv_partkey IN (
    SELECT ps_partkey FROM partsupp
    WHERE ps_suppkey IN (SELECT s FROM rev))),
rhs AS (SELECT rv_reviewkey, rv_embedding
  FROM reviews_v WHERE rv_partkey IN (
    SELECT ps_partkey FROM partsupp
    WHERE ps_suppkey IN (SELECT s FROM bal)))
SELECT count(*) AS matched_reviews,
  round(avg(sim), 4) AS avg_sim,
  sum(CASE WHEN sim >= 0.9 THEN 1 ELSE 0 END)
    AS near_identical
FROM lhs, LATERAL (
  SELECT array_cosine_similarity(
    lhs.rv_embedding, rhs.rv_embedding) AS sim
  FROM rhs ORDER BY sim DESC LIMIT 1) t;
