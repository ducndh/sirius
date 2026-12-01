#!/usr/bin/env python3
"""Faiss-CPU exact top-k baseline: IndexFlatL2 (FP32), MKL BLAS, THREADS threads (24 in the paper).

usage: exact_faiss_cpu.py --db FILE --corpus T --probe T --ms M[,M..] [--k K[,K..]] --out FILE.jsonl

Rows are read from the DuckDB file as FP32 (loading and index.add are not charged; add is reported).
Probe side of size m = the first m rows of the probe table by id. Per (m, k): one untimed warm-up search
of the first min(m, W) probe rows (W = --warmup, default 10,000), then 3 timed searches, median. If the projected time (per-row
time of the previous m) exceeds 30 minutes: one run, no warm-up; above 3 hours: skipped and the projection
recorded. For m < 125 the forced-BLAS path (distance_compute_blas_threshold = 1) is also timed; the paper
takes the faster of the two paths.
"""
import argparse
import datetime
import json
import os
import time

import duckdb
import faiss
import numpy as np

a = argparse.ArgumentParser()
a.add_argument("--db", required=True)
a.add_argument("--corpus", required=True)
a.add_argument("--probe", required=True)
a.add_argument("--ms", required=True)
a.add_argument("--k", default="10")
a.add_argument("--warmup", type=int, default=10_000)
a.add_argument("--out", required=True)
a = a.parse_args()
MS = [int(x) for x in a.ms.split(",")]
KS = [int(x) for x in a.k.split(",")]


def load(table, n=None, chunk=1_000_000):
    con = duckdb.connect(a.db, read_only=True)
    con.execute("SET memory_limit='16GB'; SET threads=8")
    d = con.execute(f"SELECT len(vec) FROM {table} LIMIT 1").fetchone()[0]
    ids = con.execute(f"SELECT id FROM {table} ORDER BY id").fetchnumpy()["id"]
    if n is not None:
        ids = ids[:n]
    x = np.empty((len(ids), d), dtype=np.float32)
    for s in range(0, len(ids), chunk):
        e = min(len(ids), s + chunk)
        col = con.execute(f"SELECT vec FROM {table} WHERE id >= {ids[s]} AND id <= {ids[e - 1]} ORDER BY id"
                          ).to_arrow_table().column(0).combine_chunks()
        v = col.values.to_numpy(zero_copy_only=False).reshape(len(col), d)
        assert len(v) == e - s, (table, s, e, len(v))
        x[s:e] = v
    con.close()
    return x


t = time.time()
X = load(a.corpus)
Q = load(a.probe, max(MS))
t_load = time.time() - t
faiss.omp_set_num_threads(int(os.environ.get("THREADS", "24")))
idx = faiss.IndexFlatL2(X.shape[1])
t = time.time()
idx.add(X)
add = time.time() - t
n_build = len(X)
del X
base = dict(system="faiss_cpu", version=faiss.__version__, db=os.path.basename(a.db), corpus=a.corpus, probe=a.probe,
            n_build=n_build, threads=faiss.omp_get_max_threads(), add_s=round(add, 2), t_load=round(t_load, 1))
TH0 = faiss.cvar.distance_compute_blas_threshold
for K in KS:
    per_probe = None
    for m in MS:
        q = Q[:m]
        for blas in ([None, 1] if m < 125 else [None]):
            faiss.cvar.distance_compute_blas_threshold = TH0 if blas is None else blas
            proj = per_probe * m if per_probe else None
            rec = dict(base, k=K, n_probe=m, blas_threshold=faiss.cvar.distance_compute_blas_threshold, projected_s=proj,
                       utc=datetime.datetime.now(datetime.timezone.utc).strftime("%FT%TZ"))
            if proj and proj > 3 * 3600:
                rec.update(skipped=True)
            else:
                single = bool(proj and proj > 1800)
                if not single:
                    idx.search(q[:min(m, a.warmup)], K)
                ts = []
                for _ in range(1 if single else 3):
                    t = time.time()
                    _, I = idx.search(q, K)
                    ts.append(time.time() - t)
                s = float(np.median(ts))
                if blas is None and m >= 1000:
                    per_probe = s / m
                rec.update(protocol="single run" if single else "warmup+3", search_runs=ts, search_s=s,
                           rows_ok=I.shape == (m, K) and bool((I >= 0).all()))
            with open(a.out, "a") as f:
                f.write(json.dumps(rec, default=float) + "\n")
            print(json.dumps(rec, default=float), flush=True)
faiss.cvar.distance_compute_blas_threshold = TH0
