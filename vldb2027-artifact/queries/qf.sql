-- QF (threshold join): 1-star reviews with at least 50 helpful votes, matched to other customers' 5-star reviews.
SELECT count(*) AS reviews, sum(n) AS pairs
FROM (SELECT l.rv_reviewkey, count(*) AS n
  FROM (SELECT * FROM reviews_v
        WHERE rv_rating = 1
          AND rv_helpful_vote >= 50) l
  JOIN reviews_v r
    ON array_cosine_similarity(
         l.rv_embedding, r.rv_embedding) >= 0.9
  WHERE r.rv_rating = 5
    AND l.rv_custkey <> r.rv_custkey
  GROUP BY l.rv_reviewkey);
