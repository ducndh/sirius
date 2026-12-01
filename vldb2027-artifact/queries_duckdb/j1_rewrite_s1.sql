-- J1 for DuckDB, probe side sampled to i_imagekey % 100 < 1: the cosine is the only join condition
-- and the <> moves into the aggregate's FILTER. Same answer as queries/j1.sql on the same sample.
SELECT count(*) FILTER (WHERE a.i_partkey <> b.i_partkey) AS pairs FROM (SELECT * FROM images_main WHERE TRUE AND i_imagekey % 100 < 1) a JOIN images_main b
  ON array_cosine_similarity(a.i_embedding, b.i_embedding) >= 0.95;
