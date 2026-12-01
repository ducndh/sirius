#!/usr/bin/env python3
"""DuckDB 2.0 exact per-row top-k baseline (stock DuckDB CLI, no Sirius), one CLI process per call.

usage: exact_duckdb.py --db FILE_rg8k.db --ms M[,M..] [--k 10] [--paper P] --out FILE.jsonl

The database file holds tables base(id, vec) and probe(id, vec) written with 8,192-row groups
(stage_*.py). The CLI runs SET threads=THREADS, attaches the file READ_ONLY with ROW_GROUP_SIZE 8192,
runs one untimed 1-probe statement (loads the tables), then one timed statement per probe count m
(CLI timer, "real"):

  SELECT p.id, nn.id FROM (SELECT * FROM probe ORDER BY id LIMIT m) p,
    LATERAL (SELECT c.id FROM base c ORDER BY array_distance(p.vec, c.vec) LIMIT k) nn

The result goes to a CSV whose row count is checked (= k x m). With --paper P, a run on m < P probe rows
is also reported scaled to P rows (seconds x P / m); the paper marks such values as estimated.
Environment: DUCKDB_CLI (stock DuckDB v2.0.0 shell), THREADS, WORK_DIR.
"""
import argparse
import datetime
import json
import os
import re
import subprocess

ap = argparse.ArgumentParser()
ap.add_argument("--db", required=True)
ap.add_argument("--ms", required=True)
ap.add_argument("--k", type=int, default=10)
ap.add_argument("--paper", type=int, default=0)
ap.add_argument("--cap", type=int, default=4 * 3600)
ap.add_argument("--out", required=True)
a = ap.parse_args()
cli = os.environ["DUCKDB_CLI"]
threads = int(os.environ.get("THREADS", "24"))
work = os.environ.get("WORK_DIR", ".")
spill = os.path.join(work, "duckdb_spill")
os.makedirs(spill, exist_ok=True)
ms = [int(x) for x in a.ms.split(",")]
tag = f"{os.path.basename(a.db).split('.')[0]}_k{a.k}_{os.getpid()}"


def q(m):
    return (f"SELECT p.id, nn.id FROM (SELECT * FROM probe ORDER BY id LIMIT {m}) p, LATERAL (SELECT c.id FROM base c "
            f"ORDER BY array_distance(p.vec, c.vec) LIMIT {a.k}) nn")


sql = [f"SET threads={threads}; SET memory_limit='100GB'; SET temp_directory='{spill}'; "
       f"ATTACH '{a.db}' AS d (READ_ONLY, ROW_GROUP_SIZE 8192); USE d;", ".mode trash", q(1) + ";", ".mode csv", ".headers off"]
for m in ms:
    sql += [f".output {work}/{tag}_m{m}.csv", ".timer on", q(m) + ";", ".timer off", ".output stdout"]
r = subprocess.run([cli], input="\n".join(sql) + "\n", capture_output=True, text=True, timeout=a.cap)
TRE = re.compile(r"Run Time \(s\): real ([\d.]+) user ([\d.]+) sys ([\d.]+)")
times = [(float(x[0]), float(x[1])) for x in TRE.findall(r.stdout + r.stderr)]
for i, m in enumerate(ms):
    p = f"{work}/{tag}_m{m}.csv"
    real, user = times[i] if i < len(times) else (None, None)
    rows = 0
    if os.path.exists(p):
        rows = sum(1 for line in open(p) if line.strip())
        os.remove(p)
    rec = dict(system="duckdb", db=os.path.basename(a.db), threads=threads, k=a.k, probes_run=m, seconds=real, user_s=user,
               rows=rows, rows_ok=(rows == a.k * m), rc=r.returncode,
               utc=datetime.datetime.now(datetime.timezone.utc).strftime("%FT%TZ"))
    if a.paper and real:
        rec.update(paper_probes=a.paper, scaled_s=round(real * a.paper / m, 1),
                   basis=("measured in full" if m == a.paper else f"scaled from {m} probes"))
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)
