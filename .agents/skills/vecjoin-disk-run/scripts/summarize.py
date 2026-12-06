#!/usr/bin/env python3
"""Results table of disk-tier vector join runs, from run_join.sh's <tag>.out and <tag>.meta files.

usage: summarize.py <tag>.out [<tag>.out ...]        one block per run, then one table row per run
       summarize.py --table <tag>.out [...]          the table rows only (Markdown)
Values come from the run's own lines: the answer row, "Run Time", "[vecjoin-account] join:", "half intervals:",
"[vecjoin-mem] block N of R rows: modeled ..., observed ...", "probe blocks:", "[vecjoin-preset]", "[vecjoin-tier]",
"[vecjoin-host]"; drive bytes, tier peak,
memory and OOM counts from the .meta file. "block mem model/obs" is each block's modeled device peak over the
peak it reached (below 1: the block used more than modeled). "build s" is the statement's time less the join span (inferred).
"""
import re
import sys

STAGES = [("probe_load", "probe block load"), ("routing", "routing"), ("first_bound", "first bound"),
          ("filter", "FP16 filter"), ("chunk_wait", "wait for corpus chunk"), ("rescore_trim", "re-score and trim"),
          ("merge", "merge into top-k"), ("rev_route", "reverse routing"), ("rev_first", "reverse first bounds"),
          ("rev_filter", "reverse filter"), ("rev_merge", "reverse re-score+merge"), ("finish", "finish (settle)"),
          ("other", "unaccounted")]
COLUMNS = ["tag", "commit", "preset", "shape", "gpu", "rows", "whole run s", "build s (inf)", "join span s",
           "tier written GB", "tier read GB", "tier peak GB", "data drive read GB", "rows left open",
           "FP32 rows read", "FP32 rows/s", "OOM throws", "block cuts", "block mem model/obs", "RSS peak GB",
           "pairs", "dist_sum", "blocks"]


def meta_of(out_path):
    meta = {}
    try:
        for line in open(re.sub(r"\.out$", ".meta", out_path), errors="replace"):
            if "=" in line:
                k, v = line.rstrip("\n").split("=", 1)
                meta.setdefault(k, v)
    except OSError:
        pass
    return meta


def fields(text):
    return {k: float(v) for k, v in re.findall(r" ([a-z_0-9]+)=(-?[0-9.]+)", text)}


def parse(path):
    r = {"open": 0, "fp32_rows": 0, "fp32_s": 0.0, "probe_fp32_rows": 0, "cuts": 0, "ratios": [], "times": []}
    answer = None
    for line in open(path, errors="replace"):
        m = re.match(r"^│\s*(\d+)\s*│\s*(\d+)\s*│\s*(-?[\d.]+)\s*│$", line.strip())
        if m:
            answer = (int(m.group(1)), int(m.group(2)), m.group(3))
        m = re.match(r"Run Time \(s\): real ([\d.]+)", line)
        if m:
            r["times"].append(float(m.group(1)))
        if line.startswith("[vecjoin-account] join:"):
            m = re.search(r"tasks (\d+), threw (\d+) \(([\d.]+) s\), span ([\d.]+) s", line)
            r["join"] = dict(tasks=int(m.group(1)), threw=int(m.group(2)), span=float(m.group(4)),
                             **fields(line.split("s:", 1)[-1]))
        elif "] half intervals:" in line:
            m = re.search(r"([\d]+) rows left open", line)
            r["open"] += int(m.group(1)) if m else 0
            m = re.search(r"([\d]+) FP32 corpus rows read in ([\d.]+) s", line)
            if m:
                r["fp32_rows"] += int(m.group(1)); r["fp32_s"] += float(m.group(2))
            m = re.search(r"([\d]+) FP32 probe rows read", line)
            r["probe_fp32_rows"] += int(m.group(1)) if m else 0
        elif line.startswith("[vecjoin-phase] probe blocks:"):
            r["blocks_line"] = line.strip()
            m = re.search(r"probe blocks: (\d+)", line)
            r["blocks"] = int(m.group(1))
        elif re.match(r"\[vecjoin-phase\] probe block \d+ of \d+ rows cut", line):
            r["cuts"] += 1
        elif line.startswith("[vecjoin-preset]"):
            r["preset_line"] = line.strip()
        elif line.startswith("[vecjoin-tier]"):
            r["tier_line"] = line.strip()
        elif line.startswith("[vecjoin-host]"):
            r["host_line"] = line.strip()
        m = re.match(r"\[vecjoin-mem\] block \d+ of \d+ rows: modeled peak ([\d.]+) MiB, observed ([\d.]+) MiB", line)
        if m and float(m.group(2)) > 0:
            r["ratios"].append(float(m.group(1)) / float(m.group(2)))
    r["answer"] = answer
    return r


def row(path):
    r, meta = parse(path), meta_of(path)
    j = r.get("join", {})
    whole = max(r["times"]) if r["times"] else None
    span = j.get("span")
    f = lambda v, fmt="{:.0f}": "-" if v is None else fmt.format(v)
    rows_per_s = r["fp32_rows"] / r["fp32_s"] if r["fp32_s"] > 0 else None
    ratio = f"{min(r['ratios']):.2f}-{max(r['ratios']):.2f}" if r["ratios"] else "-"
    pairs, _, dsum = r["answer"] if r["answer"] else (None, None, "-")
    preset = meta.get("preset") or (re.search(r"preset (\S+):", r.get("preset_line", "")) or [None, "-"])[1]
    vals = [meta.get("tag", path), meta.get("commit", "-"), preset, meta.get("shape", "-"),
            meta.get("gpu", "-").split(",")[0],
            f(pairs // int(meta.get("k", 10)) if pairs is not None and not meta.get("eps") else None, "{:,}"), f(whole, "{:.1f}"),
            f(whole - span if whole is not None and span is not None else None, "{:.1f}"), f(span, "{:.1f}"),
            meta.get("tier_written_gb", "-"), meta.get("tier_read_gb", "-"), meta.get("tier_peak_gb", "-"),
            meta.get("data_read_gb", "-"), f(r["open"] if r["open"] else None, "{:,}"),
            f(r["fp32_rows"] if r["fp32_rows"] else None, "{:,}"), f(rows_per_s, "{:,.0f}"),
            meta.get("oom_throws", "-"), str(r["cuts"]), ratio, meta.get("rss_peak_gb", "-"),
            f(pairs, "{:,}"), dsum, f(r.get("blocks"))]
    return vals, r, meta


def main(argv):
    table_only = argv and argv[0] == "--table"
    paths = argv[1:] if table_only else argv
    if not paths:
        print(__doc__)
        return 2
    rows = []
    for p in paths:
        vals, r, meta = row(p)
        rows.append((vals, r))
        if table_only:
            continue
        print(f"== {vals[0]}  commit {vals[1]}  preset {vals[2]}  shape {vals[3]}  rc {meta.get('rc', '-')}")
        for k in ["watchdog", "liveness", "stopped", "same_device", "oom_by_operator"] + sorted(k for k in meta if k.startswith("drive_")):
            if meta.get(k):
                print(f"   {k}: {meta[k]}")
        print("  ", r.get("preset_line", "[vecjoin-preset] (none: SIRIUS_VSS_PRESET unset)")[:400])
        print("  ", r.get("tier_line", "(no [vecjoin-tier] line)")[:300])
        print("  ", r.get("host_line", "(no [vecjoin-host] line)")[:400])
        print("  ", r.get("blocks_line", "(no probe blocks line)")[:300])
        j = r.get("join")
        if j:
            print(f"   join span {j['span']:.1f} s over {j['tasks']} block tasks, {j['threw']} threw; stages (s):")
            print("   " + "; ".join(f"{label} {j[key]:.1f}" for key, label in STAGES if j.get(key, 0) > 0))
        else:
            print("   no [vecjoin-account] join line (SIRIUS_VSS_JOIN_ACCOUNT unset, or the join did not finish)")
        if r["probe_fp32_rows"]:
            print(f"   FP32 probe rows read at settle: {r['probe_fp32_rows']:,}")
    print()
    print("| " + " | ".join(COLUMNS) + " |")
    print("|" + "---|" * len(COLUMNS))
    for vals, _ in rows:
        print("| " + " | ".join(vals) + " |")
    if not table_only and len(rows) > 1:
        print()
        print("| stage s | " + " | ".join(v[0] for v, _ in rows) + " |")
        print("|---|" + "---|" * len(rows))
        for key, label in STAGES:
            cells = [f"{r['join'][key]:.1f}" if r.get("join") else "-" for _, r in rows]
            if any(c not in ("-", "0.0") for c in cells):
                print(f"| {label} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
