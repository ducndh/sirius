#!/usr/bin/env python3
"""INLJ (DuckDB HNSW) baseline: DuckDB 2.0.0 + vss on MS MARCO-10M, CPU only (Section 6.3).

One DuckDB CLI process, in-memory database, default thread count (24 on the paper's machine),
memory_limit 150GB. Loads build rows [0, 10M) and two probe samples of probe1m (rows ::100,
10k rows, for recall and the 10k join; rows ::10, 100k rows, for timing); the load is not
charged. Builds one HNSW index at the vss defaults (M 16, ef_construction 128, metric l2sq),
timed, and checks that the plan is HNSW_INDEX_JOIN. Then per hnsw_ef_search in
16, 32, 64, 128, 256, 512 (then 1024, 2048 while recall 0.995 is not reached): the 10k join
(one timed run), the same join written to CSV for recall@10 against truth1m rows ::100, and
the 100k join (one timed run). The sweep stops once a 100k join takes 10 minutes or more.
1M and 10M join times are projected as 10x and 100x the 100k join.

usage: duckdb_hnsw.py --out FILE
Environment: DUCKDB_CLI (stock DuckDB 2.0.0 shell), DUCKDB_EXT_DIR (extension directory with
vss), STAGE_DIR, TRUTH_DIR, WORK_DIR.
"""
import argparse
import json
import os
import queue
import re
import subprocess
import threading
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
a = ap.parse_args()

M, EFC, D, K, N = 16, 128, 1024, 10, 10_000_000
EFS, MORE, STOP_S, TOP = [16, 32, 64, 128, 256, 512], [1024, 2048], 600.0, 0.995
DUCK = os.environ["DUCKDB_CLI"]
EXT = os.environ.get("DUCKDB_EXT_DIR", "")
STAGE = os.environ.get("STAGE_DIR", ".")
W = os.path.join(os.environ.get("WORK_DIR", "."), "duckdb_hnsw")
os.makedirs(W + "/spill", exist_ok=True)
out = open(a.out, "a")
truth = np.ascontiguousarray(np.load(os.path.join(os.environ.get("TRUTH_DIR", "."), "truth1m.npy"))[::100])
X = np.load(os.path.join(STAGE, "marco_10m_f16.npy"), mmap_mode="r")
Q = np.load(os.path.join(STAGE, "probe1m_f16.npy"), mmap_mode="r")
assert X.shape == (N, D) and Q.shape == (1_000_000, D) and truth.shape == (10_000, K)


def rec(**kv):
    kv = dict(system="duckdb_hnsw", **kv)
    out.write(json.dumps(kv) + "\n")
    out.flush()
    print(json.dumps(kv), flush=True)


def write_parquet(path, ids, x, name_id, name_vec):
    t = pa.table({name_id: pa.array(ids), name_vec: pa.FixedSizeListArray.from_arrays(
        pa.array(np.ascontiguousarray(x, np.float32).reshape(-1)), D)})
    pq.write_table(t, path, compression="none")


p = subprocess.Popen([DUCK, "-no-agent", ":memory:"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT, text=True, bufsize=1, cwd=W)
lines_q = queue.Queue()
threading.Thread(target=lambda: ([lines_q.put(x) for x in p.stdout], lines_q.put(None)), daemon=True).start()


def run(sql, marker, timeout):
    p.stdin.write(sql + f"\n.print @@@END {marker}\n")
    p.stdin.flush()
    lines, t0 = [], time.time()
    while True:
        try:
            line = lines_q.get(timeout=max(1, timeout - (time.time() - t0)))
        except queue.Empty:
            return lines
        if line is None or line.startswith(f"@@@END {marker}"):
            return lines
        lines.append(line.rstrip("\n"))


TRE = re.compile(r"Run Time \(s\): real ([\d.]+)")


def seconds(lines):
    t = [float(m.group(1)) for m in (TRE.match(x) for x in lines) if m]
    return t[-1] if t else None


def errors(lines):
    return [x for x in lines if "Error" in x][:5]


LAT = "SELECT q.qid, t.iid FROM {Q} q, LATERAL (SELECT i.iid FROM items i ORDER BY array_distance(q.qvec, i.ivec) LIMIT 10) t;"

ext = f"SET extension_directory='{EXT}'; " if EXT else ""
run(f"{ext}LOAD vss; SET memory_limit='150GB'; SET temp_directory='{W}/spill'; SET max_temp_directory_size='2GB';\n"
    f"CREATE TABLE items(iid BIGINT, ivec FLOAT[{D}]);", "init", 300)
for k in range(10):
    f, s = f"{W}/base.{k:02d}.parquet", k * 1_000_000
    write_parquet(f, np.arange(s, s + 1_000_000, dtype=np.int64), X[s:s + 1_000_000], "iid", "ivec")
    rec(phase="load", part=k, errors=errors(run(f"INSERT INTO items SELECT iid, ivec::FLOAT[{D}] FROM read_parquet('{f}');", f"i{k}", 3600)))
    os.remove(f)
for name, step in (("q_s10k", 100), ("q_100k", 10)):
    f = f"{W}/{name}.parquet"
    write_parquet(f, N + np.arange(0, 1_000_000, step, dtype=np.int64), Q[::step], "qid", "qvec")
    run(f"CREATE TABLE {name} AS SELECT qid, qvec::FLOAT[{D}] AS qvec FROM read_parquet('{f}');", name, 600)
    os.remove(f)
cnt = run(".mode csv\nSELECT 'CNT', (SELECT count(*) FROM items), (SELECT count(*) FROM q_s10k), (SELECT count(*) FROM q_100k);\n.mode duckbox", "cnt", 600)
cnt = [x for x in cnt if x.startswith("CNT")]
rec(phase="counts", counts=cnt)
assert cnt and cnt[0] == f"CNT,{N},10000,100000", cnt

lines = run(f".timer on\nCREATE INDEX hnsw_ivec ON items USING HNSW (ivec) WITH (metric='l2sq', M={M}, ef_construction={EFC});\n.timer off", "build", 4 * 3600)
build_s = seconds(lines)
plan = run("EXPLAIN " + LAT.format(Q="q_s10k"), "explain", 600)
plan_ok = any("HNSW_INDEX_JOIN" in x.upper().replace(" ", "_") for x in plan)
rec(phase="build", build_s=build_s, M=M, ef_construction=EFC, metric="l2sq", plan_hnsw_index_join=plan_ok, errors=errors(lines))
if build_s is None or not plan_ok:
    p.kill()
    raise SystemExit(1)


def recall_of(path):
    arr = np.loadtxt(path, delimiter=",", dtype=np.int64, ndmin=2)
    I, cc = np.full((10_000, K), -1, np.int64), np.zeros(10_000, int)
    for l, r in arr:
        j = (l - N) // 100
        if cc[j] < K:
            I[j, cc[j]] = r
            cc[j] += 1
    return sum(len(set(I[j][I[j] >= 0]) & set(truth[j])) for j in range(10_000)) / (10_000 * K)


def timed(ef, table):
    return seconds(run(f"SET hnsw_ef_search={ef};\n.mode trash\n.timer on\n" + LAT.format(Q=table) + "\n.timer off\n.mode duckbox",
                       f"{table}{ef}", 4 * 3600))


best = 0.0
for ef in EFS + MORE:
    if ef in MORE and best >= TOP:
        break
    t10 = timed(ef, "q_s10k")
    csv = f"{W}/ef{ef}.csv"
    run(f"SET hnsw_ef_search={ef};\n.mode csv\n.headers off\n.output {csv}\n" + LAT.format(Q="q_s10k") + "\n.output\n.mode duckbox", f"c{ef}", 4 * 3600)
    rc = recall_of(csv)
    os.remove(csv)
    best = max(best, rc)
    t100 = timed(ef, "q_100k")
    rec(phase="search", ef_search=ef, recall_10k_sample=round(rc, 5), join_10k_s=t10, join_100k_s=t100, build_s=build_s,
        projected_join_1m_s=10 * t100 if t100 else None, projected_join_10m_s=100 * t100 if t100 else None)
    if t100 is None or t100 >= STOP_S:
        break
p.stdin.write(".quit\n")
p.stdin.flush()
p.wait(timeout=60)
