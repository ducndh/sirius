#!/usr/bin/env python3
"""INLJ (IVF-SQ) baseline: cuVS IVF-SQ over MS MARCO-10M at cuVS Bench's default grid (Section 6.3).

The grid is config/algos/cuvs_ivf_sq.yaml of cuvs-bench 26.08.01, groups base and large:
  base:  n_lists {1024, 2048, 4096},   max_train_points_per_cluster 256, niter 25, n_probes {1, 5, 10, 20, 50, 100, 200}
  large: n_lists {8192, 16384, 32768}, max_train_points_per_cluster 256, niter 20, n_probes {10, 20, 50, 100, 200, 500, 1000}
Each build point is a configuration "n_lists:max_train_points_per_cluster:niter". The index is
built from the host FP16 rows (sqeuclidean, conservative memory allocation, 8-bit codes, no
refine); probe rows are uploaded in 32,768-row chunks and the upload is charged to the search.

usage:
  ivfsq_grid.py screen  --cfg C --probes P,P,...      build once, then per n_probes one timed pass
                                                      over every 100th row of probe1m (10k rows) after
                                                      a 1,000-row warm-up; recall vs the truth's rows ::100
  ivfsq_grid.py select  --screen FILE                 per recall target, the cheapest screen point
                                                      (build s + 100 x the 10k search s) reaching it,
                                                      confirmed with `onem` (next cheapest if under,
                                                      up to 3); targets above 0.95 whose projected 1M
                                                      search exceeds 30 min are recorded, not run
  ivfsq_grid.py onem    --cfg C --nprobe P [--limit B] fresh build (GPU memory capped at B bytes if
                                                      given), 50k-row warm-up, one timed pass over all
                                                      1M probe rows; recall over all 1M rows
  ivfsq_grid.py probe10m --cfg C --probes P,P,... --npy-dir DIR
                                                      10M probe rows (ids 10M..20M-1): per n_probes, one
                                                      pass over the s100k sample rows; at the cheapest
                                                      reaching --gate on s100k, a 100k-row warm-up then
                                                      2 timed passes over all 10M rows (fastest kept),
                                                      kept if stride100 recall >= --target (else the next
                                                      cheapest, up to 3)
Every mode appends JSON rows to --out and prints them.
Environment: STAGE_DIR (stage_approx.py's OUT_DIR), TRUTH_DIR (ground_truth.py's OUT_DIR).
"""
import argparse
import datetime
import gc
import json
import os
import subprocess
import sys
import time

import numpy as np
import rmm
import cupy as cp
from rmm.allocators.cupy import rmm_cupy_allocator

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=("screen", "select", "onem", "probe10m"))
ap.add_argument("--cfg", default="")
ap.add_argument("--probes", default="")
ap.add_argument("--nprobe", type=int, default=0)
ap.add_argument("--limit", type=float, default=0.0)
ap.add_argument("--screen", default="")
ap.add_argument("--max-s", type=float, default=1800.0)
ap.add_argument("--targets", default="0.90,0.95,0.97,0.98,0.99,0.995")
ap.add_argument("--gate", type=float, default=0.902)
ap.add_argument("--target", type=float, default=0.90)
ap.add_argument("--npy-dir", default="")
ap.add_argument("--out", required=True)
a = ap.parse_args()

K, D, N0, CH = 10, 1024, 10_000_000, 32768
LADDER = (32768, 8192, 2048, 512, 128)
STAGE = os.environ.get("STAGE_DIR", ".")
TRUTH = os.environ.get("TRUTH_DIR", ".")
out = open(a.out, "a")


def log(**kv):
    kv = dict(system="cuvs_ivf_sq", mode=a.mode, cfg=a.cfg, cap=int(a.limit) if a.limit else "full", **kv,
              utc=datetime.datetime.now(datetime.timezone.utc).strftime("%FT%TZ"))
    out.write(json.dumps(kv) + "\n")
    out.flush()
    print(json.dumps(kv), flush=True)


if a.mode == "select":
    S = [r for r in map(json.loads, open(a.screen)) if r.get("phase") == "search" and r.get("recall") is not None]
    cost = lambda r: r["build_s"] + 100 * r["search_s"]  # noqa: E731
    done = {}
    for t in [float(x) for x in a.targets.split(",")]:
        c = sorted([r for r in S if r["recall"] >= t], key=cost)
        if not c:
            log(phase="select", target=t, result="not reached by the default grid")
            continue
        if t > 0.95 and 100 * c[0]["search_s"] > a.max_s:
            log(phase="select", target=t, result="projected, not run", point=c[0]["cfg"], nprobe=c[0]["nprobe"], projected_s=cost(c[0]))
            continue
        win = None
        for r in c[:3]:
            key = (r["cfg"], r["nprobe"])
            if key not in done:
                subprocess.run([sys.executable, os.path.abspath(__file__), "onem", "--cfg", r["cfg"], "--nprobe", str(r["nprobe"]),
                                "--out", a.out], check=False)
                m = [x for x in map(json.loads, open(a.out)) if x.get("mode") == "onem" and x.get("phase") == "search"
                     and x["cfg"] == r["cfg"] and x["nprobe"] == r["nprobe"]]
                done[key] = m[-1] if m else None
            m = done[key]
            if m and m["recall"] >= t:
                win = m
                break
        log(phase="select", target=t, result="winner" if win else "not reached on 1M by the 3 cheapest", winner=win)
    sys.exit(0)

base = rmm.mr.CudaMemoryResource()
if a.limit:
    base = rmm.mr.LimitingResourceAdaptor(base, allocation_limit=int(a.limit))
rmm.mr.set_current_device_resource(base)
cp.cuda.set_allocator(rmm_cupy_allocator)
from cuvs.neighbors import ivf_sq  # noqa: E402

sync = cp.cuda.Device().synchronize
X = np.load(os.path.join(STAGE, "marco_10m_f16.npy"))
Q1 = np.load(os.path.join(STAGE, "probe1m_f16.npy"))
T1 = np.load(os.path.join(TRUTH, "truth1m.npy"))
assert X.shape == (N0, D) and Q1.shape == (1_000_000, D) and T1.shape == (1_000_000, K)


def recall(I, T):
    return float((I[:, :, None] == T[:, None, :]).any(2).sum() / (len(I) * K))


def is_oom(e):
    s = str(e).lower()
    return "out_of_memory" in s or "bad_alloc" in s or "out of memory" in s


def search(idx, Q, nprobe, ch, rows=None):
    sp = ivf_sq.SearchParams(n_probes=nprobe)
    n = len(rows) if rows is not None else len(Q)
    outs = []
    for s in range(0, n, ch):
        q = cp.asarray(Q[rows[s:s + ch]] if rows is not None else Q[s:s + ch])
        _, i = ivf_sq.search(sp, idx, q, K)
        outs.append(cp.asnumpy(cp.asarray(i)))
        del q
    sync()
    return np.concatenate(outs)


def timed(idx, Q, nprobe, warm, passes=1, rows=None):
    """(answer, seconds of each timed pass, chunk), retrying with smaller probe chunks on out-of-memory."""
    for ch in LADDER:
        try:
            if rows is not None:
                search(idx, Q, nprobe, ch, rows[:warm])
            else:
                search(idx, Q[:warm], nprobe, ch)
            ts = []
            for _ in range(passes):
                t = time.perf_counter()
                I = search(idx, Q, nprobe, ch, rows)
                ts.append(time.perf_counter() - t)
            return I, ts, ch
        except Exception as e:
            log(phase="search", nprobe=nprobe, qchunk=ch, error=" ".join(str(e).split())[:300])
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
            if not is_oom(e):
                return None
    return None


def build():
    n_lists, mtp, niter = (int(x) for x in a.cfg.split(":"))
    t = time.perf_counter()
    try:
        idx = ivf_sq.build(ivf_sq.IndexParams(metric="sqeuclidean", n_lists=n_lists, kmeans_n_iters=niter,
                                              max_train_points_per_cluster=mtp, conservative_memory_allocation=True), X)
        sync()
    except Exception as e:
        log(phase="build", seconds=time.perf_counter() - t, error=" ".join(str(e).split())[:300])
        sys.exit(1)
    b = time.perf_counter() - t
    log(phase="build", build_s=b)
    return idx, b


idx, build_s = build()
if a.mode == "screen":
    QS, TS = np.ascontiguousarray(Q1[::100]), T1[::100]
    for p in [int(x) for x in a.probes.split(",")]:
        if p > int(a.cfg.split(":")[0]):
            break
        r = timed(idx, QS, p, 1000)
        if r:
            I, ts, ch = r
            log(phase="search", probe_rows="every 100th of probe1m", n_probe=len(QS), nprobe=p, build_s=build_s,
                search_s=ts[0], recall=recall(I, TS), qchunk=ch)
elif a.mode == "onem":
    r = timed(idx, Q1, a.nprobe, 50_000)
    if r:
        I, ts, ch = r
        log(phase="search", probe_rows="probe1m", n_probe=len(Q1), nprobe=a.nprobe, build_s=build_s, search_s=ts[0],
            total_s=build_s + ts[0], recall=recall(I, T1), rows_out=len(I), bad_ids=int(((I < 0) | (I >= N0)).sum()), qchunk=ch)
elif a.mode == "probe10m":
    arrs = [np.load(os.path.join(a.npy_dir, f"msmarco_v2.1_doc_segmented_{i:02d}.npy"), mmap_mode="r") for i in range(12)]
    offs = np.concatenate([[0], np.cumsum([x.shape[0] for x in arrs])])
    Q = np.empty((N0, D), np.float16)
    for i, x in enumerate(arrs):
        lo, hi = max(offs[i], N0), min(offs[i + 1], 2 * N0)
        if hi > lo:
            Q[lo - N0:hi - N0] = x[lo - offs[i]:hi - offs[i]]
    assert np.array_equal(Q[:1_000_000], Q1), "probe10m does not match probe1m on the first 1M rows"
    ids = {k: np.load(os.path.join(STAGE, f"ids_{k}.npy")) for k in ("s100k", "stride100")}
    tru = {k: np.load(os.path.join(TRUTH, f"p10_{k}.npy")) for k in ("s100k", "stride100")}
    lad = []
    for p in [int(x) for x in a.probes.split(",")]:
        r = timed(idx, Q, p, 1000, rows=ids["s100k"] - N0)
        if r:
            rc = recall(r[0], tru["s100k"])
            lad.append((r[1][0], p, rc))
            log(phase="search", probe_rows="s100k rows of probe10m (ladder)", n_probe=100_000, nprobe=p, search_s=r[1][0], recall=rc)
    for _, p, _ in sorted(x for x in lad if x[2] >= a.gate)[:3]:
        r = timed(idx, Q, p, 100_000, passes=2)
        if not r:
            continue
        I, ts, ch = r
        r1, r2 = recall(I[ids["s100k"] - N0], tru["s100k"]), recall(I[ids["stride100"] - N0], tru["stride100"])
        log(phase="search", probe_rows="probe10m", n_probe=N0, nprobe=p, build_s=build_s, search_s=min(ts), search_runs=ts,
            total_s=build_s + min(ts), recall_s100k=r1, recall_stride100=r2, rows_out=len(I), bad_ids=int(((I < 0) | (I >= N0)).sum()))
        if r2 >= a.target:
            break
