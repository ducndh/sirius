-- QF for DuckDB: the cosine is the only join condition and the <> moves into the aggregate's FILTER.
-- Same answer as queries/qf.sql; DuckDB 2.0 runs it as a blockwise nested-loop join.
SELECT count(*) AS reviews, sum(n) AS pairs FROM (SELECT l.rv_reviewkey, count(*) FILTER (WHERE l.rv_custkey <> r.rv_custkey) AS n FROM (SELECT * FROM reviews_v WHERE rv_rating = 1 AND rv_helpful_vote >= 50) l
  JOIN reviews_v r ON array_cosine_similarity(l.rv_embedding, r.rv_embedding) >= 0.9
  WHERE r.rv_rating = 5 GROUP BY l.rv_reviewkey HAVING n > 0);
