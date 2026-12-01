#!/usr/bin/env python3
"""Section 6.4 (Figure 10a): the exact per-row top-10 join (L2) of 3-large-1024,
100k probe rows against 900k build rows, with each kernel variant.

usage: kernel_design.py [--reps 3] [--cells all|fused|fp32_separate,...]

Cells (bar of Figure 10a, build, table):
  fp32_separate   FP32 rows, scores written then filtered   stock build   corpus
  fp16_separate   FP16 codes, scores written then filtered  patched build corpus
  int8_separate   INT8 codes, scores written then filtered  patched build corpus_published
  fp16_fused      FP16 codes, filter fused in the GEMM      stock build   corpus
  int8_fused      INT8 codes, filter fused in the GEMM      stock build   corpus_published
The "separate" FP16/INT8 cells need SIRIUS_VSS_UNFUSED_SCREEN, which only exists in a
build with patches/unfused_screen_switch.diff applied (SIRIUS_DUCKDB_UNFUSED, SIRIUS_EXT_UNFUSED).

One duckdb process per (cell, rep): pin corpus and probe on the GPU (not charged),
k-means fit with one cluster + code lists (charged), one warm-up join, three timed
joins. Cell time = fit + lists + median of the three joins; the reported value is
the median over reps. Cell order alternates between reps.
"""
import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sirius_run  # noqa: E402

DB = os.environ.get("H1024_DB", f"{os.environ.get('DB_DIR', '.')}/h1024.db")
ORDER_DB = os.environ.get("H1024_ORDER_DB", f"{os.environ.get('DB_DIR', '.')}/h1024_order.db")
N_PROBE, K = 100_000, 10
STOCK = (os.environ["SIRIUS_DUCKDB"], os.environ["SIRIUS_EXT"])

#        cell             storage    unfused  db        corpus table
CELLS = [("fp32_separate", None,      False,  DB,       "corpus"),
         ("fp16_separate", "float16", True,   DB,       "corpus"),
         ("int8_separate", "int8",    True,   ORDER_DB, "corpus_published"),
         ("fp16_fused",    "float16", False,  DB,       "corpus"),
         ("int8_fused",    "int8",    False,  ORDER_DB, "corpus_published")]


def join_sql(corpus, storage, select="SELECT left_id, right_id"):
    lists = ", search_mode => 'approx', clustering => 'c1', n_probes => 1" if storage else ""
    return (f"{select} FROM sirius_knn_join('probe','vec','{corpus}','vec', probe_source => 'scan', "
            f"metric => 'l2', k => {K}{lists}, "
            "left_output_columns => ['id'], right_output_columns => ['id'])")


def statements(corpus, storage):
    s = [".print @@@ pin_corpus", f"SELECT * FROM pin_table(name => '{corpus}', tier => 'gpu', format => 'duckdb');",
         ".print @@@ pin_probe", "SELECT * FROM pin_table(name => 'probe', tier => 'gpu', format => 'duckdb');"]
    if storage:
        s += [".print @@@ fit",
              f"SELECT * FROM sirius_kmeans_fit('{corpus}','vec', name => 'c1', n_clusters => 1, metric => 'l2');",
              ".print @@@ lists",
              f"SELECT * FROM sirius_kmeans_build_lists('{corpus}','vec','c1', storage => '{storage}', metric => 'l2');"]
    q = join_sql(corpus, storage) + ";"
    s += [".print @@@ warmup", q, ".print @@@ join", q, q, q]
    s += [".mode csv", ".print @@@ count",
          join_sql(corpus, storage, "SELECT count(*), count(DISTINCT left_id)") + ";", ".mode trash"]
    return s


def run_cell(cell, storage, unfused, db, corpus, rep, out):
    env = {"SIRIUS_VSS_BUILD_IN_QUERY": "0"}
    if unfused:
        env["SIRIUS_VSS_UNFUSED_SCREEN"] = "1"
        os.environ["SIRIUS_DUCKDB"], os.environ["SIRIUS_EXT"] = os.environ["SIRIUS_DUCKDB_UNFUSED"], os.environ["SIRIUS_EXT_UNFUSED"]
        lib = os.environ.get("SIRIUS_LIB_UNFUSED")
    else:
        os.environ["SIRIUS_DUCKDB"], os.environ["SIRIUS_EXT"] = STOCK
        lib = os.environ.get("SIRIUS_LIB")
    if lib:
        env["LD_PRELOAD"] = lib
    r = sirius_run.run(db, statements(corpus, storage), env_extra=env, timeout=5400)
    t = r["times"]
    joins = t.get("join", [])
    build = sum((t.get(x) or [0.0])[0] for x in ("fit", "lists"))
    count = (r["rows"].get("count") or [None])[0]
    rows_ok = count == [N_PROBE * K, N_PROBE]
    total = round(build + statistics.median(joins), 4) if len(joins) == 3 else None
    rec = dict(cell=cell, rep=rep, storage=storage or "fp32 rows", unfused=unfused, corpus=corpus,
               t_fit=(t.get("fit") or [None])[0], t_lists=(t.get("lists") or [None])[0], t_join=joins,
               total_s=total, count=count, rows_ok=rows_ok, rc=r["rc"], errors=r["errors"][:4])
    with open(out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--cells", default="all", help="all, fused (stock build only), or a comma list")
    ap.add_argument("--out", default=f"{os.environ.get('RESULTS_DIR', '.')}/kernel_design.jsonl")
    a = ap.parse_args()
    if a.cells == "all":
        cells = CELLS
    elif a.cells == "fused":
        cells = [c for c in CELLS if not c[2]]
    else:
        want = a.cells.split(",")
        cells = [c for c in CELLS if c[0] in want]
    if any(c[2] for c in cells) and not (os.environ.get("SIRIUS_DUCKDB_UNFUSED") and os.environ.get("SIRIUS_EXT_UNFUSED")):
        sys.exit("the separate-filter FP16/INT8 cells need SIRIUS_DUCKDB_UNFUSED and SIRIUS_EXT_UNFUSED "
                 "(a build with patches/unfused_screen_switch.diff); run with --cells fused to skip them")
    res = {}
    for rep in range(1, a.reps + 1):
        for c in (cells if rep % 2 else cells[::-1]):
            rec = run_cell(*c, rep, a.out)
            res.setdefault(c[0], []).append(rec)
    print("\ncell            total_s (median over reps)  per rep                 rows_ok")
    for c in cells:
        recs = res[c[0]]
        tots = [r["total_s"] for r in recs if r["total_s"] is not None]
        med = round(statistics.median(tots), 3) if tots else None
        print(f"{c[0]:<15} {str(med):<27} {str(tots):<23} {all(r['rows_ok'] for r in recs)}")


if __name__ == "__main__":
    main()
