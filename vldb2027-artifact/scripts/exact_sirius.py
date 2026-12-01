#!/usr/bin/env python3
"""Sirius exact per-row top-k join (L2), one duckdb process per call.

usage: exact_sirius.py --db FILE --corpus T --probe T [--k 10] [--warm T]
                       [--corpus-tier gpu|host] [--probe-tier gpu|host]
                       [--route stmt|lists] [--codes cost|float16|int8] [--access-path lists|cost]
                       [--later 3] [--rep R] --out FILE.jsonl

Statement sequence of one process:
  1. warm-up: pin the warm-up table (default: the probe table) on the GPU and run statements over it alone,
     so the one-time GPU first use is paid before anything timed:
       --warmup none        nothing before pinning the tables;
       --warmup simple      one exact self-join through sirius_knn_join;
       --warmup full        a 4-cluster k-means fit, FP16 lists, an approximate and an exact self-join, and
                            a LATERAL top-10 of 10 rows;
       --warmup full-brute  as full, preceded by that LATERAL statement before any lists exist (the planner
                            sends it to FP32 brute force, so those kernels are loaded too);
  2. pin the build table (GPU, or host memory when it does not fit) and the probe table; not charged;
  3. route stmt (default): the join statement builds its codes itself.
       --codes cost      the planner picks FP16 or INT8 codes (the engine's default);
       --codes float16|int8  forces the code (SIRIUS_VSS_EXACT_CODES);
       --access-path lists   keeps the join on the codes path (SIRIUS_VSS_ACCESS_PATH=lists);
       --access-path cost    lets the planner also choose FP32 brute force (small probe sides).
     route lists: k-means fit with one cluster + build_lists with the chosen codes (both timed, charged),
       then the join through that one list (n_probes 1 = every row).
       t_oneshot = fit + lists + first join; t_warm = fit + lists + median of the --later joins.
     route stmt: t_oneshot = first statement (codes built + join); t_warm = median of the --later statements.
  4. --later more timed joins;
  5. row-count check: count(*) = k x probe rows and count(DISTINCT probe id) = probe rows.
Each cell of the paper is the median over 3 processes (--rep 1, 2, 3); REPRODUCE.md says which of
t_oneshot / t_warm each figure uses.
"""
import argparse
import datetime
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sirius_run  # noqa: E402

a = argparse.ArgumentParser()
a.add_argument("--db", required=True)
a.add_argument("--corpus", required=True)
a.add_argument("--probe", required=True)
a.add_argument("--k", type=int, default=10)
a.add_argument("--warm", default=None)
a.add_argument("--corpus-tier", default="gpu", choices=("gpu", "host"))
a.add_argument("--probe-tier", default="gpu", choices=("gpu", "host"))
a.add_argument("--route", default="stmt", choices=("stmt", "lists"))
a.add_argument("--codes", default="cost", choices=("cost", "float16", "int8"))
a.add_argument("--access-path", default="lists", choices=("lists", "cost"))
a.add_argument("--warmup", default="simple", choices=("none", "simple", "full", "full-brute"))
a.add_argument("--probe-source", default=None, choices=(None, "scan"))
a.add_argument("--later", type=int, default=3)
a.add_argument("--rep", type=int, default=1)
a.add_argument("--timeout", type=int, default=7200)
a.add_argument("--out", required=True)
a = a.parse_args()
K = a.k
warm = a.warm or a.probe
if a.route == "lists" and a.codes == "cost":
    a.codes = "int8"


def tf(left, right, opts="", select="SELECT left_id, right_id"):
    return (f"{select} FROM sirius_knn_join('{left}','vec','{right}','vec', metric => 'l2', k => {K}, "
            f"{opts + ', ' if opts else ''}left_output_columns => ['id'], right_output_columns => ['id'])")


def pin(t, tier):
    return f"SELECT * FROM pin_table(name => '{t}', tier => '{tier}', format => 'duckdb');"


lat10 = (f"SELECT p.id, nn.id FROM (SELECT * FROM {warm} ORDER BY id LIMIT 10) p, LATERAL (SELECT c.id, "
         f"array_distance(p.vec, c.vec) AS d FROM {warm} c ORDER BY d LIMIT 10) nn;")
S = ["SET memory_limit='30GB';"]
if a.warmup != "none":
    S += [".print @@@ pin_warm", pin(warm, "gpu"), ".print @@@ warmup"]
if a.warmup == "none":
    pass
elif a.warmup == "simple":
    S += [f"SELECT count(*) FROM ({tf(warm, warm)});"]  # as the warm-up of the code-choice runs
else:
    S += ([lat10] if a.warmup == "full-brute" else []) + [
        f"SELECT * FROM sirius_kmeans_fit('{warm}','vec', name => 'wu', n_clusters => 4, metric => 'l2');",
        f"SELECT * FROM sirius_kmeans_build_lists('{warm}','vec','wu', storage => 'float16', metric => 'l2');",
        tf(warm, warm, "search_mode => 'approx', clustering => 'wu', n_probes => 1", "SELECT count(*)") + ";",
        tf(warm, warm, "", "SELECT count(*)") + ";",
        lat10]
S += [".print @@@ pin_corpus", pin(a.corpus, a.corpus_tier)]
if a.probe != warm or a.warmup == "none":
    S += [".print @@@ pin_probe", pin(a.probe, a.probe_tier)]

env = {}
opts = "probe_source => 'scan'" if a.probe_source else ""
if a.route == "stmt":
    if a.access_path == "lists":
        env["SIRIUS_VSS_ACCESS_PATH"] = "lists"
    if a.codes != "cost":
        env["SIRIUS_VSS_EXACT_CODES"] = a.codes
else:
    env["SIRIUS_VSS_BUILD_IN_QUERY"] = "0"
    opts = ((opts + ", ") if opts else "") + "search_mode => 'approx', clustering => 'x1', n_probes => 1"
    S += [".print @@@ fit", f"SELECT * FROM sirius_kmeans_fit('{a.corpus}','vec', name => 'x1', n_clusters => 1, metric => 'l2');",
          ".print @@@ lists", f"SELECT * FROM sirius_kmeans_build_lists('{a.corpus}','vec','x1', storage => '{a.codes}', metric => 'l2');"]
timed = tf(a.probe, a.corpus, opts)
S += [".print @@@ first", timed + ";"]
if a.later:
    S += [".print @@@ later"] + [timed + ";"] * a.later
S += [".mode csv", ".print @@@ count", tf(a.probe, a.corpus, opts, "SELECT count(*), count(DISTINCT left_id)") + ";",
      ".print @@@ nprobe", f"SELECT count(*) FROM {a.probe};", ".mode trash"]

for k in ("SIRIUS_VSS_ACCESS_PATH", "SIRIUS_VSS_EXACT_CODES", "SIRIUS_VSS_BUILD_IN_QUERY"):
    os.environ.pop(k, None)
r = sirius_run.run(a.db, S, env_extra=env, timeout=a.timeout)
t = r["times"]
first = (t.get("first") or [None])[0]
later = t.get("later", [])
build = (t["fit"][0] + t["lists"][0]) if "fit" in t and "lists" in t else 0.0
t_oneshot = build + first if first is not None else None
t_warm = build + statistics.median(later) if later else None
count = (r["rows"].get("count") or [None])[0]
nprobe = ((r["rows"].get("nprobe") or [[None]])[0])[0]
rows_ok = bool(count) and nprobe is not None and count[0] == K * nprobe and count[1] == nprobe
rec = dict(system="sirius", db=os.path.basename(a.db), corpus=a.corpus, probe=a.probe, k=K, route=a.route, codes=a.codes,
           access_path=a.access_path, corpus_tier=a.corpus_tier, probe_tier=a.probe_tier, rep=a.rep,
           utc=datetime.datetime.now(datetime.timezone.utc).strftime("%FT%TZ"),
           t_fit=(t.get("fit") or [None])[0], t_lists=(t.get("lists") or [None])[0], t_first=first, t_later=later, t_oneshot=t_oneshot, t_warm=t_warm,
           count=count, rows_ok=rows_ok, t_pin_corpus=(t.get("pin_corpus") or [None])[0], rc=r["rc"], errors=r["errors"][:4])
with open(a.out, "a") as f:
    f.write(json.dumps(rec) + "\n")
print(json.dumps(rec), flush=True)
sys.exit(0 if r["rc"] == 0 and not r["errors"] and rows_ok else 1)
