"""Exact top-10 (L2) answers that recall is scored against, MS MARCO-10M (Section 6.3).

usage:
  ground_truth.py probe1m  STAGE_DIR OUT_DIR
      all 1M rows of probe1m -> OUT_DIR/truth1m.npy [1M, 10] (+ truth1m_ids.npy)
  ground_truth.py samples  STAGE_DIR OUT_DIR DB
      the two 100k samples of probe10m (rows read from DB's probe_samp table)
      -> OUT_DIR/p10_s100k.npy, p10_stride100.npy (+ *_ids.npy)
  ground_truth.py every100 IN.npy OUT.npy
      rows ::100 of a [1M, 10] truth (the probe_s10k rows), with the ids file

STAGE_DIR is stage_approx.py's OUT_DIR. Candidates come from cuVS brute force in FP32 over
the build rows in 1M-row chunks: for probe1m the top-65 of each chunk merged to a top-65 per
row, for the samples the top-32 of every chunk (320 per row). The final order is the squared
L2 distance recomputed in float64 over those candidates, ties broken by the smaller id.
"""
import os
import sys

import numpy as np

K, D, N0, CH = 10, 1024, 10_000_000, 1_000_000
mode = sys.argv[1]

if mode == "every100":
    T = np.load(sys.argv[2])
    ids = np.load(sys.argv[2].replace(".npy", "_ids.npy"))
    np.save(sys.argv[3], T[::100])
    np.save(sys.argv[3].replace(".npy", "_ids.npy"), ids[::100])
    sys.exit(0)

import cupy as cp  # noqa: E402
from cuvs.neighbors import brute_force  # noqa: E402

stage, out = sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
X = np.load(os.path.join(stage, "marco_10m_f16.npy"), mmap_mode="r")
assert X.shape == (N0, D)


def candidates(Q, kc, qb):
    """Top-kc build ids per probe row, merged over the 1M-row chunks on the GPU."""
    nq = len(Q)
    bd = cp.full((nq, kc), cp.inf, cp.float32)
    bi = cp.full((nq, kc), -1, cp.int64)
    for s in range(0, N0, CH):
        idx = brute_force.build(cp.asarray(X[s:s + CH]).astype(cp.float32), metric="sqeuclidean")
        for a in range(0, nq, qb):
            d, i = brute_force.search(idx, cp.asarray(Q[a:a + qb]).astype(cp.float32), kc)
            d = cp.concatenate([bd[a:a + qb], cp.asarray(d)], 1)
            i = cp.concatenate([bi[a:a + qb], cp.asarray(i).astype(cp.int64) + s], 1)
            o = cp.argsort(d, axis=1)[:, :kc]
            bd[a:a + qb] = cp.take_along_axis(d, o, 1)
            bi[a:a + qb] = cp.take_along_axis(i, o, 1)
        del idx
    return cp.asnumpy(bi)


def candidates_per_chunk(Q, kc, qb):
    """Top-kc build ids per probe row from every 1M-row chunk, all kept (10 * kc per row)."""
    out = np.empty((len(Q), (N0 // CH) * kc), np.int64)
    for c, s in enumerate(range(0, N0, CH)):
        idx = brute_force.build(cp.asarray(X[s:s + CH]).astype(cp.float32), metric="sqeuclidean")
        for a in range(0, len(Q), qb):
            _, i = brute_force.search(idx, cp.asarray(Q[a:a + qb]).astype(cp.float32), kc)
            out[a:a + qb, c * kc:(c + 1) * kc] = cp.asnumpy(cp.asarray(i)).astype(np.int64) + s
        del idx
    return out


def rerank(Q, C, rb=4096):
    T = np.empty((len(Q), K), np.int64)
    for a in range(0, len(Q), rb):
        c = C[a:a + rb]
        m, kc = c.shape
        xg = cp.asarray(X[c.ravel()]).astype(cp.float64).reshape(m, kc, D)
        q = cp.asarray(Q[a:a + m]).astype(cp.float64)
        dd = cp.asnumpy(((xg - q[:, None, :]) ** 2).sum(-1))
        for r in range(m):
            T[a + r] = c[r][np.lexsort((c[r], dd[r]))[:K]]
    return T


if mode == "probe1m":
    Q = np.load(os.path.join(stage, "probe1m_f16.npy"))
    T = rerank(Q, candidates(Q, 65, 65_536))
    np.save(os.path.join(out, "truth1m.npy"), T)
    np.save(os.path.join(out, "truth1m_ids.npy"), np.arange(N0, N0 + len(Q)))
elif mode == "samples":
    import duckdb
    U = np.load(os.path.join(stage, "ids_union.npy"))
    t = duckdb.connect(sys.argv[4], read_only=True).execute("SELECT id, vec FROM probe_samp ORDER BY id").to_arrow_table()
    assert np.array_equal(t.column("id").to_numpy(), U)
    Q = t.column("vec").combine_chunks().values.to_numpy().reshape(-1, D)
    TU = rerank(Q, candidates_per_chunk(Q, 32, 25_000), rb=512)
    for name in ("s100k", "stride100"):
        ids = np.load(os.path.join(stage, f"ids_{name}.npy"))
        pos = np.searchsorted(U, ids)
        assert np.array_equal(U[pos], ids)
        np.save(os.path.join(out, f"p10_{name}.npy"), TU[pos])
        np.save(os.path.join(out, f"p10_{name}_ids.npy"), ids)
else:
    sys.exit(f"unknown mode {mode}")
print("TRUTH_DONE", mode, flush=True)
