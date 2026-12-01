-- J2 for DuckDB: top-1 per probe row as max() grouped by the probe key, inputs materialized.
-- Same answer as queries/j2.sql.
WITH rev AS (SELECT l_suppkey AS s, sum(l_extendedprice*(1-l_discount)) AS r FROM lineitem
    WHERE l_shipdate >= DATE '1996-01-01' AND l_shipdate < DATE '1996-04-01' GROUP BY 1 ORDER BY r DESC LIMIT 10),
  bal AS (SELECT s_suppkey AS s FROM supplier ORDER BY s_acctbal DESC LIMIT 10),
  lhs AS MATERIALIZED (SELECT rv_reviewkey, rv_embedding FROM reviews_v WHERE rv_partkey IN (SELECT ps_partkey FROM partsupp WHERE ps_suppkey IN (SELECT s FROM rev))),
  rhs AS MATERIALIZED (SELECT rv_reviewkey, rv_embedding FROM reviews_v WHERE rv_partkey IN (SELECT ps_partkey FROM partsupp WHERE ps_suppkey IN (SELECT s FROM bal))),
  best AS (SELECT lhs.rv_reviewkey, max(array_cosine_similarity(lhs.rv_embedding, rhs.rv_embedding)) AS sim FROM lhs, rhs GROUP BY lhs.rv_reviewkey)
SELECT count(*) AS matched_reviews, round(avg(sim), 4) AS avg_sim,
  sum(CASE WHEN sim >= 0.9 THEN 1 ELSE 0 END) AS near_identical FROM best;
