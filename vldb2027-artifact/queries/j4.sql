-- J4 (global top-100 join): the nearest pairs over J2's two inputs.
WITH rev AS (SELECT l_suppkey AS s, sum(l_extendedprice*(1-l_discount)) AS r FROM lineitem
    WHERE l_shipdate >= DATE '1996-01-01' AND l_shipdate < DATE '1996-04-01' GROUP BY 1 ORDER BY r DESC LIMIT 10),
  bal AS (SELECT s_suppkey AS s FROM supplier ORDER BY s_acctbal DESC LIMIT 10),
  lhs AS (SELECT rv_reviewkey, rv_embedding FROM reviews_v WHERE rv_partkey IN (SELECT ps_partkey FROM partsupp WHERE ps_suppkey IN (SELECT s FROM rev))),
  rhs AS (SELECT rv_reviewkey, rv_embedding FROM reviews_v WHERE rv_partkey IN (SELECT ps_partkey FROM partsupp WHERE ps_suppkey IN (SELECT s FROM bal))) SELECT lhs.rv_reviewkey AS l, rhs.rv_reviewkey AS r, array_cosine_distance(lhs.rv_embedding, rhs.rv_embedding) AS d FROM lhs, rhs ORDER BY d LIMIT 100;
