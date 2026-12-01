#!/usr/bin/env python3
"""Figure 10a, first bar: cuVS brute-force search (the existing top-k kernel, FP32
rows) on 3-large-1024, 100k probe rows against 900k build rows, top-10 L2.

usage: cuvs_bruteforce.py REP      (one process per rep; run it three times)

Input: $NPY_DIR/c1024.npy, p1024.npy (from stage_3large.py). Copying the rows to
the GPU is the table load and is not charged; brute_force.build (row norms) is
charged. For each configuration: one warm-up search of 1,000 probe rows, then three
timed searches of all 100k probe rows with ids back in host memory; median.
Configurations: k searched 10 over the whole batch and in 16,384-row chunks, and
k searched 65 with the first 10 kept. The figure takes the fastest configuration's
total (build + median search), median over three processes.
"""
import json
import os
import sys
import time

import numpy as np
import cupy as cp
import cuvs
from cuvs.neighbors import brute_force

rep = int(sys.argv[1])
NPY = os.environ.get("NPY_DIR", f"{os.environ.get('DATA_DIR', '.')}/npy")
OUT = os.environ.get("OUT", f"{os.environ.get('RESULTS_DIR', '.')}/kernel_design_cuvs.jsonl")
K, NQ = 10, 100_000
X = np.ascontiguousarray(np.load(f"{NPY}/c1024.npy"))
Q = np.ascontiguousarray(np.load(f"{NPY}/p1024.npy"))
assert X.shape == (900_000, 1024) and Q.shape == (NQ, 1024)
sync = cp.cuda.Device().synchronize


def emit(**kw):
    r = dict(system="cuvs_bf", library=f"cuvs {cuvs.__version__}", rep=rep, n_build=len(X), n_probe=NQ, k=K, **kw)
    with open(OUT, "a") as f:
        f.write(json.dumps(r) + "\n")
    print(json.dumps(r), flush=True)


t = time.perf_counter(); Xd = cp.asarray(X); Qd = cp.asarray(Q); sync(); load = time.perf_counter() - t
sync(); t = time.perf_counter(); idx = brute_force.build(Xd, metric="sqeuclidean"); sync(); bt = time.perf_counter() - t
for kk in (10, 65):
    for ch in ((NQ, 16384) if kk == 10 else (NQ,)):
        try:
            def go():
                out = np.empty((NQ, K), np.int64)
                for s in range(0, NQ, ch):
                    out[s:s + ch] = cp.asnumpy(cp.asarray(brute_force.search(idx, Qd[s:min(NQ, s + ch)], kk)[1])[:, :K])
                return out
            brute_force.search(idx, Qd[:1000], kk); sync(); ts = []
            for _ in range(3):
                sync(); t = time.perf_counter(); go(); sync(); ts.append(round(time.perf_counter() - t, 4))
            emit(variant=f"fp32_k{kk}_ch{ch}", k_searched=kk, chunk=ch, load_s=round(load, 3), build_s=round(bt, 4),
                 search_s=float(np.median(ts)), runs=ts, total_s=round(bt + float(np.median(ts)), 4))
        except Exception as e:
            emit(variant=f"fp32_k{kk}_ch{ch}", error=" ".join(str(e).split())[:300])
        cp.get_default_memory_pool().free_all_blocks()
