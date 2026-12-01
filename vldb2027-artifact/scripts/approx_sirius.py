#!/usr/bin/env python3
"""Sirius partitioned (approximate) join on MS MARCO-10M, per-row top-10, L2 (Section 6.3).

One cell = (probe table, N partitions, n_p partitions probed, GPU memory cap). Each process:
pin the build table and the probe table in host memory (not charged), k-means fit with N
clusters and build INT8 lists (timed: the build), run the join `--later` times (timed: the
join is their median), then export the answer once and score recall@10 against an exact
answer. The cell is reported as the median build plus the median join over `--procs` fresh
processes, and every process must reach the recall target.

--ladder n0 reproduces the selection used for the paper: one calibration process over
n_p = round(n0 * 1.06^j), j = -2..2 (or --ladder-values); the smallest n_p that reaches the target there then runs
as --procs processes; if any of them misses, the next n_p on the ladder (at most 3 steps).
--procs 0 with a ladder runs the calibration process alone. --later 0 times the export
statement as the join. --mode exact runs the exact join through the same path (N = 1, n_p = 1: one INT8 list
probed whole, codes plus the exact re-check); with --save-truth it writes its answer as the
truth file that approximate runs are scored against.

Prints one JSON line per process and a final summary line; appends all rows to --out.
"""
import argparse
import json
import os
import sys

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sirius_run  # noqa: E402

K = 10
N0 = 10_000_000
ROWS = {"probe_s10k": 10_000, "probe1m": 1_000_000, "probe10m": 10_000_000, "probe_samp": 199_100}

ap = argparse.ArgumentParser()
ap.add_argument("--db", default=os.path.join(os.environ.get("DB_DIR", "."), "marco_approx.duckdb"))
ap.add_argument("--corpus", default="marco_10m")
ap.add_argument("--probe", required=True, choices=sorted(ROWS))
ap.add_argument("--mode", default="approx", choices=("approx", "exact"))
ap.add_argument("--N", type=int, default=1)
ap.add_argument("--nprobes", default="1", help="n_p, when --ladder is not given")
ap.add_argument("--ladder", type=int, default=0, help="n0: calibrate n_p on a 6%% ladder first")
ap.add_argument("--ladder-values", default="", help="explicit n_p ladder instead of n0 * 1.06^j")
ap.add_argument("--target", type=float, default=0.0)
ap.add_argument("--config", default=os.environ.get("SIRIUS_APPROX_CONFIG", ""))
ap.add_argument("--procs", type=int, default=3)
ap.add_argument("--later", type=int, default=3)
ap.add_argument("--truth", default="", help="npy [m, 10] (+ *_ids.npy), or name=path,... for sample truths")
ap.add_argument("--gate", default="", help="name=min_recall,... for sample truths (default: --target for every sample)")
ap.add_argument("--save-truth", default="")
ap.add_argument("--out", required=True)
ap.add_argument("--timeout", type=int, default=14400)
a = ap.parse_args()
if a.mode == "exact":
    a.N, a.nprobes, a.ladder = 1, "1", 0
if not a.config:
    sys.exit("--config (or SIRIUS_APPROX_CONFIG) is required: configs/sirius_approx*.yaml")
work = os.environ.get("WORK_DIR", ".")
os.makedirs(work, exist_ok=True)


def join(np_, select="SELECT left_id, right_id"):
    return (f"{select} FROM sirius_knn_join('{a.probe}','vec','{a.corpus}','vec', metric => 'l2', k => {K}, "
            f"search_mode => 'approx', clustering => 'c', n_probes => {np_}, "
            f"left_output_columns => ['id'], right_output_columns => ['id'])")


def truths():
    if "=" in a.truth:
        return {k: v for k, v in (x.split("=", 1) for x in a.truth.split(","))}
    return {"all": a.truth} if a.truth else {}


def score(path):
    t = pq.read_table(path)
    L, R = t["l"].to_numpy(), t["r"].to_numpy()
    out = dict(rows=len(L), rows_ok=len(L) == ROWS[a.probe] * K)
    if not out["rows_ok"]:
        return out
    o = np.lexsort((R, L))
    A, lid = R[o].reshape(-1, K), L[o].reshape(-1, K)
    assert (lid == lid[:, :1]).all() and len(np.unique(lid[:, 0])) == len(lid)
    if a.save_truth:
        np.save(a.save_truth, A)
        np.save(a.save_truth.replace(".npy", "_ids.npy"), lid[:, 0])
    for name, tf in truths().items():
        T, tid = np.load(tf), np.load(tf.replace(".npy", "_ids.npy"))
        ix = np.searchsorted(lid[:, 0], tid)
        assert np.array_equal(lid[ix, 0], tid), "probe ids differ from the truth's"
        hit = (A[ix][:, :, None] == T[:, None, :]).any(2).sum(1)
        out["recall" if name == "all" else f"recall_{name}"] = float(hit.sum() / (len(tid) * K))
    return out


def process(nps, later, export):
    tag = f"{a.probe}_N{a.N}_{os.getpid()}"
    S = [".print @@@ pin_corpus", f"SELECT * FROM pin_table(name => '{a.corpus}', tier => 'host', format => 'duckdb');",
         ".print @@@ pin_probe", f"SELECT * FROM pin_table(name => '{a.probe}', tier => 'host', format => 'duckdb');",
         ".print @@@ fit", f"SELECT * FROM sirius_kmeans_fit('{a.corpus}','vec', name => 'c', n_clusters => {a.N}, metric => 'l2');",
         ".print @@@ lists", f"SELECT * FROM sirius_kmeans_build_lists('{a.corpus}','vec','c', storage => 'int8', metric => 'l2', tier => 'auto');"]
    for np_ in nps:
        S += [f".print @@@ later_{np_}"] + [join(np_) + ";"] * later
        if export:
            S += [f".print @@@ export_{np_}",
                  f"COPY ({join(np_, 'SELECT left_id AS l, right_id AS r')}) TO '{work}/{tag}_{np_}.parquet' (FORMAT parquet);"]
    env = {"SIRIUS_CONFIG_FILE": a.config, "SIRIUS_VSS_BUILD_IN_QUERY": "0"}
    r = sirius_run.run(a.db, S, env_extra=env, timeout=a.timeout)
    t = r["times"]
    build = sum((t.get(x) or [0])[0] for x in ("fit", "lists"))
    rows = []
    for np_ in nps:
        lt = t.get(f"later_{np_}", []) or (t.get(f"export_{np_}", []) if later == 0 else [])
        rec = dict(system="sirius", mode=a.mode, probe=a.probe, n_probe_rows=ROWS[a.probe], N=a.N, n_probes=np_,
                   config=os.path.basename(a.config), build_s=build, join_runs=lt,
                   join_s=float(np.median(lt)) if lt else None, export_s=(t.get(f"export_{np_}") or [None])[0],
                   rc=r["rc"], errors=r["errors"][:3])
        p = f"{work}/{tag}_{np_}.parquet"
        if os.path.exists(p):
            rec.update(score(p))
            os.remove(p)
        rec["total_s"] = build + rec["join_s"] if rec["join_s"] is not None else None
        rows.append(rec)
        print(json.dumps(rec), flush=True)
    with open(a.out, "a") as f:
        for rec in rows:
            f.write(json.dumps(rec) + "\n")
    return rows


def gates():
    if a.gate:
        return {k: float(v) for k, v in (x.split("=") for x in a.gate.split(","))}
    return {k: a.target for k in truths()}


def passes(rec):
    if rec["rc"] != 0 or rec["errors"] or not rec.get("rows_ok") or rec["join_s"] is None:
        return False
    return all(rec.get("recall" if k == "all" else f"recall_{k}", -1) >= v for k, v in gates().items())


def cell(np_):
    rs = [process([np_], a.later, True)[0] for _ in range(a.procs)]
    ok = all(passes(r) for r in rs)
    return ok, rs


final = None
if a.ladder or a.ladder_values:
    lad = ([int(x) for x in a.ladder_values.split(",")] if a.ladder_values
           else sorted({max(1, round(a.ladder * 1.06 ** j)) for j in range(-2, 3)}))
    cal = process(lad, 1, True)
    got = [r["n_probes"] for r in cal if passes(r)]
    print(json.dumps(dict(calibration=True, ladder=lad, passing=got)), flush=True)
    if a.procs == 0:
        sys.exit(0)
    i = lad.index(got[0]) if got else len(lad) - 1
    for _ in range(3):
        if i >= len(lad):
            lad.append(round(lad[-1] * 1.06))
        ok, rs = cell(lad[i])
        final = (lad[i], rs)
        if ok:
            break
        i += 1
else:
    n = int(a.nprobes)
    final = (n, cell(n)[1])
if final:
    np_, rs = final
    b = float(np.median([r["build_s"] for r in rs]))
    j = float(np.median([r["join_s"] for r in rs if r["join_s"] is not None] or [float("nan")]))
    print(json.dumps(dict(summary=True, mode=a.mode, probe=a.probe, N=a.N, n_probes=np_, config=os.path.basename(a.config),
                          build_s=round(b, 3), join_s=round(j, 3), total_s=round(b + j, 3),
                          recalls=[{k: r.get(k) for k in r if k.startswith("recall")} for r in rs],
                          all_pass=all(passes(r) for r in rs) if gates() else None)), flush=True)
