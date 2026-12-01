#!/usr/bin/env python3
"""Vec-H statements of Section 6.5 (Figure 11) on Sirius and on DuckDB 2.0.

  vech.py sirius [STATEMENT ...]   3 processes per statement; each pins reviews_v and images_main
                                   on the GPU, runs the warm-up statements, then the statement 4 times.
                                   Value = best of runs 2-4; statement time = median over the processes.
  vech.py duckdb [STATEMENT ...]   DuckDB v2.0.0 CLI, one process per measurement, untimed warm-up,
                                   best of the timed runs. J1 and J3 are estimated from 1 % and 2 %
                                   samples of the probe side by a two-point linear fit in probe rows.

Statements: QF QJ QE J1 J2 J3 J4 QB (default: all). One JSON line per measurement is appended
to $RESULTS_DIR/vech_<system>.jsonl and a summary table is printed.
Environment: see config.sh; DUCKDB_CLI = DuckDB v2.0.0 release CLI.
"""
import json
import os
import re
import statistics
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sirius_run  # noqa: E402

ART = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_DIR = os.environ["DB_DIR"]
WORK = os.environ["WORK_DIR"]
RESULTS = os.environ["RESULTS_DIR"]
THREADS = os.environ.get("THREADS", "24")
ALL = ["QF", "QJ", "QE", "J1", "J2", "J3", "J4", "QB"]


def sql_file(path):
    lines = [l for l in open(path).read().splitlines() if not l.lstrip().startswith("--")]
    text = "\n".join(lines).strip()
    return text if text.endswith(";") else text + ";"


def statement(name):
    # queries/j4.sql abbreviates J2's WITH clause; queries_duckdb/j4.sql writes it out.
    if name == "J4":
        return sql_file(f"{ART}/queries_duckdb/j4.sql")
    return sql_file(f"{ART}/queries/{name.lower()}.sql")


J2_WITH = re.split(r"\s+SELECT count\(\*\) AS matched_reviews", statement("J2"))[0]
WARMUP = [
    ("WARM_J2", J2_WITH + " SELECT count(*), max(sim) FROM lhs, LATERAL (SELECT array_cosine_similarity("
     "lhs.rv_embedding, rhs.rv_embedding) AS sim FROM rhs ORDER BY sim DESC LIMIT 1) t;", 1),
    ("CODES_reviews_v", "SELECT count(*) FROM (SELECT r.rv_reviewkey, r.rv_embedding FROM reviews_v r JOIN part p "
     "ON r.rv_partkey = p.p_partkey WHERE p.p_brand = 'Brand#13' AND p.p_container = 'SM DRUM') q, "
     "LATERAL (SELECT r2.rv_partkey, array_cosine_similarity(q.rv_embedding, r2.rv_embedding) AS sim "
     "FROM reviews_v r2 ORDER BY sim DESC LIMIT 5) m;", 2),
    ("CODES_images_main", "SELECT count(*) FROM images_main a JOIN images_main b "
     "ON array_cosine_similarity(a.i_embedding, b.i_embedding) >= 0.95;", 2),
]


def answer_after(log, label):
    m = re.search(rf"@@@ {label}\n(.*?)Run Time", log, re.S)
    return m.group(1).strip() if m else None


def run_sirius(names, processes=3, reps=4):
    spill = f"{WORK}/spill"
    os.makedirs(spill, exist_ok=True)
    env = {"SIRIUS_CONFIG_FILE": os.environ.get("SIRIUS_VECH_CONFIG", f"{ART}/configs/sirius_vech.yaml"),
           "SIRIUS_LOG_BACKEND": "spdlog", "SIRIUS_LOG_LEVEL": "info"}
    out = open(f"{RESULTS}/vech_sirius.jsonl", "a")
    table = {}
    for p in range(1, processes + 1):
        for name in names:
            st = [f"SET memory_limit='16GB'; SET temp_directory='{spill}'; SET max_temp_directory_size='20GB';",
                  "SET gpu_execution = true;",
                  ".print @@@ PIN_reviews_v", "SELECT * FROM pin_table(name => 'reviews_v', tier => 'gpu', format => 'duckdb');",
                  ".print @@@ PIN_images_main", "SELECT * FROM pin_table(name => 'images_main', tier => 'gpu', format => 'duckdb');",
                  ".mode csv"]
            for label, q, n in WARMUP:
                st += [f".print @@@ {label}", q] * n
            for r in range(1, reps + 1):
                st += [f".print @@@ STMT_{r}", statement(name)]
            logdir = f"{WORK}/sirius_log_{name}_p{p}"
            os.makedirs(logdir, exist_ok=True)
            res = sirius_run.run(f"{DB_DIR}/vech.db", st, env_extra=dict(env, SIRIUS_LOG_DIR=logdir), timeout=1800)
            # A statement that Sirius did not run on the GPU shows up as a fallback line in its log.
            fallbacks = sum(1 for d, _, fs in os.walk(logdir) for f in fs for l in open(os.path.join(d, f), errors="replace")
                            if "Transparent execution fallback" in l and "pin_table" not in l)
            times = [(res["times"].get(f"STMT_{r}") or [None])[0] for r in range(1, reps + 1)]
            ok = res["rc"] == 0 and None not in times and not res["errors"]
            best = min(times[1:]) if ok else None
            rec = dict(system="sirius", statement=name, process=p, runs_s=times, best_of_2_4=best, rc=res["rc"], fallback_log_lines=fallbacks,
                       errors=res["errors"][:3], answer=answer_after(res["log"], f"STMT_{reps}"))
            out.write(json.dumps(rec) + "\n"); out.flush()
            print(json.dumps({k: rec[k] for k in ("statement", "process", "runs_s", "best_of_2_4", "rc", "fallback_log_lines")}), flush=True)
            table.setdefault(name, []).append(best)
    print("\n| statement | Sirius s (median of processes) | per process |\n|---|---|---|")
    for name in names:
        v = [x for x in table[name] if x is not None]
        med = round(statistics.median(v), 3) if len(v) == processes else None
        print(f"| {name} | {med} | {' / '.join(str(x) for x in table[name])} |")


# DuckDB measurements behind each statement's Figure 11 bar:
# (sql file, runs per process, processes); estimated statements give the 1 % and 2 % samples.
DUCKDB_CELLS = {
    "QF": [("queries_duckdb/qf_rewrite.sql", 2, 1)],
    "QJ": [("queries/qj.sql", 2, 1)],
    "QE": [("queries/qe.sql", 2, 1)],
    "J1": [("queries_duckdb/j1_rewrite_s1.sql", 2, 1), ("queries_duckdb/j1_rewrite_s2.sql", 1, 1)],
    "J2": [("queries_duckdb/j2_rewrite.sql", 2, 1)],
    "J3": [("queries_duckdb/j3_s1.sql", 2, 1), ("queries_duckdb/j3_s2.sql", 1, 1)],
    "J4": [("queries_duckdb/j4.sql", 2, 1)],
    "QB": [("queries/qb.sql", 1, 2)],
}
# Probe-side rows of the 1 % sample, the 2 % sample and the full statement.
FIT_ROWS = {"J1": (1958, 3933, 196824), "J3": (906, 1806, 94357)}
DUCKDB_WARMUP = [
    "SELECT count(*) FROM reviews_v WHERE array_cosine_similarity(rv_embedding, rv_embedding) > 2 OR rv_partkey < 0 "
    "OR rv_custkey < 0 OR rv_rating < 0 OR rv_helpful_vote < 0;",
    "SELECT count(*) FROM images_main WHERE array_cosine_similarity(i_embedding, i_embedding) > 2 OR i_partkey < 0;",
    "SELECT * FROM lineitem; SELECT * FROM orders; SELECT * FROM part; SELECT * FROM partsupp; "
    "SELECT * FROM customer; SELECT * FROM supplier; SELECT * FROM nation;",
]


def duckdb_process(sql_path, reps, cap):
    spill = f"{WORK}/spill"
    os.makedirs(spill, exist_ok=True)
    q = sql_file(f"{ART}/{sql_path}")
    lines = [f"SET threads={THREADS}; SET memory_limit='64GB'; SET temp_directory='{spill}'; SET max_temp_directory_size='20GB';",
             f"ATTACH '{DB_DIR}/vech_rg8k.db' AS d (READ_ONLY, ROW_GROUP_SIZE 8192); USE d;",
             ".mode trash"] + DUCKDB_WARMUP + [".mode csv"]
    for r in range(1, reps + 1):
        lines += [f".print @@@ STMT_{r}", ".timer on", q, ".timer off"]
    cmd = f"ulimit -n $(ulimit -Hn); exec {os.environ['DUCKDB_CLI']} -no-agent"
    try:
        p = subprocess.run(["bash", "-c", cmd], input=("\n".join(lines) + "\n").encode(), stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=cap, cwd=WORK)
        log, rc = p.stdout.decode(errors="replace"), p.returncode
    except subprocess.TimeoutExpired as ex:
        log, rc = (ex.stdout or b"").decode(errors="replace"), "timeout"
    times = []
    for r in range(1, reps + 1):
        m = re.search(rf"@@@ STMT_{r}\n.*?Run Time \(s\): real ([\d.]+)", log, re.S)
        times.append(float(m.group(1)) if m else None)
    return times, rc, answer_after(log, f"STMT_{reps}")


def run_duckdb(names, cap=7200):
    out = open(f"{RESULTS}/vech_duckdb.jsonl", "a")
    rows = []
    for name in names:
        bests = []
        for sql_path, reps, procs in DUCKDB_CELLS[name]:
            cell = []
            for p in range(1, procs + 1):
                times, rc, ans = duckdb_process(sql_path, reps, cap)
                rec = dict(system="duckdb", statement=name, sql=sql_path, process=p, runs_s=times, rc=rc, answer=ans)
                out.write(json.dumps(rec) + "\n"); out.flush()
                print(json.dumps({k: rec[k] for k in ("statement", "sql", "runs_s", "rc")}), flush=True)
                cell += [t for t in times if t is not None]
            bests.append(min(cell) if cell else None)
        if name in FIT_ROWS and None not in bests:
            n1, n2, nf = FIT_ROWS[name]
            slope = (bests[1] - bests[0]) / (n2 - n1)
            rows.append((name, round(bests[0] + slope * (nf - n1), 1), "estimated from 1 % / 2 % samples"))
        else:
            rows.append((name, bests[0], "measured"))
    print("\n| statement | DuckDB 2.0 s | |\n|---|---|---|")
    for r in rows:
        print(f"| {r[0]} | {r[1]} | {r[2]} |")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("sirius", "duckdb"):
        sys.exit(__doc__)
    names = [s.upper() for s in sys.argv[2:]] or ALL
    os.makedirs(RESULTS, exist_ok=True)
    (run_sirius if sys.argv[1] == "sirius" else run_duckdb)(names)
