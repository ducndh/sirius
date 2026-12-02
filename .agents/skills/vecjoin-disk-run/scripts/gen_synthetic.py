#!/usr/bin/env python3
"""Synthetic FP32 embeddings for a smoke run without real data: unit-norm rows from a mixture of Gaussians of uneven
sizes in a low-dimensional space, mapped to D dimensions, 1% near-duplicates, then a random orthogonal rotation so no
value is exactly representable in half precision. Writes <out dir>/part_NNNN.parquet (id BIGINT, vec FLOAT[D]).

usage: python gen_synthetic.py <out dir> <rows> [dim=1024] [seed=7]
Load:  CREATE TABLE syn AS SELECT id, vec::FLOAT[<dim>] AS vec FROM read_parquet('<out dir>/part_*.parquet'); CHECKPOINT;
Needs numpy and pyarrow (both in the repo's pixi environment: pixi run python ...).
"""
import os
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    out, n = sys.argv[1], int(sys.argv[2])
    dim = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
    rng = np.random.default_rng(int(sys.argv[4]) if len(sys.argv) > 4 else 7)
    os.makedirs(out, exist_ok=True)
    low, n_mix = 48, 512
    lift = (rng.standard_normal((low, dim)) / np.sqrt(low)).astype(np.float32)
    centers = (rng.standard_normal((n_mix, low)) * 2.5).astype(np.float32)
    weights = 1.0 / np.arange(1, n_mix + 1) ** 0.8
    weights /= weights.sum()
    rotation, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    rotation = rotation.astype(np.float32)
    step, errs = 200000, []
    for part, at in enumerate(range(0, n, step)):
        m = min(step, n - at)
        z = centers[rng.choice(n_mix, m, p=weights)] + rng.standard_normal((m, low)).astype(np.float32)
        x = z @ lift + 0.05 * rng.standard_normal((m, dim)).astype(np.float32)
        dup = rng.random(m) < 0.01
        src = rng.integers(0, m, int(dup.sum()))
        x[dup] = x[src] + 1e-3 * rng.standard_normal((int(dup.sum()), dim)).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        x = (x @ rotation).astype(np.float32)
        h = x[:1000].astype(np.float16).astype(np.float32)
        errs += list(np.linalg.norm(x[:1000] - h, axis=1) / np.linalg.norm(x[:1000], axis=1))
        vec = pa.FixedSizeListArray.from_arrays(pa.array(x.reshape(-1), type=pa.float32()), dim)
        ids = pa.array(np.arange(at, at + m, dtype=np.int64) * 7 + 3)
        pq.write_table(pa.table({"id": ids, "vec": vec}), os.path.join(out, f"part_{part:04d}.parquet"),
                       compression="none")
    print(f"{n} rows x {dim} in {out}; half rounding error / norm: median {np.median(errs):.2e}, max {np.max(errs):.2e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
