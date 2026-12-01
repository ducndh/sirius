-- J4 (global top-100 join): the nearest pairs over J2's two inputs, with J2's WITH clause.
WITH ... -- rev, bal, lhs, rhs as in J2
SELECT lhs.rv_reviewkey AS l, rhs.rv_reviewkey AS r,
  array_cosine_distance(
    lhs.rv_embedding, rhs.rv_embedding) AS d
FROM lhs, rhs ORDER BY d LIMIT 100;
