-- QB (threshold join): an image join for parts priced within 1% of each other.
SELECT count(*) AS pairs
FROM images_main a
JOIN part pa ON a.i_partkey = pa.p_partkey
JOIN images_main b
  ON array_cosine_similarity(
       a.i_embedding, b.i_embedding) >= 0.9
JOIN part pb ON b.i_partkey = pb.p_partkey
WHERE a.i_partkey <> b.i_partkey
  AND pb.p_retailprice
      BETWEEN pa.p_retailprice * 0.99
          AND pa.p_retailprice * 1.01;
