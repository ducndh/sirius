-- J1 (threshold join): an image self-join over different parts.
SELECT count(*) AS pairs
FROM images_main a JOIN images_main b
  ON array_cosine_similarity(
       a.i_embedding, b.i_embedding) >= 0.95
WHERE a.i_partkey <> b.i_partkey;
