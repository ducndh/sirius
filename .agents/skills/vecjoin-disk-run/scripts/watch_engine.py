#!/usr/bin/env python3
"""Liveness check of one run, called every few seconds by run_join.sh. Reads only what the engine log and the run's
output gained since the last call (offsets kept in <state>), and prints one line:
  ok                         progress seen recently
  report <reason>            no progress for STALL_REPORT_MIN minutes (run_join notes it once in the meta)
  stop <reason>              stop the run: a task rescheduled RETRY_STOP times after running out of device memory,
                             or no progress for STALL_STOP_MIN minutes
Progress: a new line in <out>; the build's scan reading another batch; a task that started and was not rescheduled within CONFIRM_S seconds (it finished or is
running); any engine log line other than the periodic downgrade monitor, reservation, build-account and out-of-memory/
retry lines.
usage: watch_engine.py <state.json> <engine log dir> <out file>
Environment: RETRY_STOP [5], STALL_REPORT_MIN [20], STALL_STOP_MIN [40], CONFIRM_S [180]."""
import glob, json, os, re, sys, time

state_path, log_dir, out_path = sys.argv[1:4]
RETRY_STOP = int(os.environ.get("RETRY_STOP", 5))
REPORT_S = 60 * float(os.environ.get("STALL_REPORT_MIN", 20))
STOP_S = 60 * float(os.environ.get("STALL_STOP_MIN", 40))
CONFIRM_S = float(os.environ.get("CONFIRM_S", 180))
now = float(os.environ.get("WATCH_NOW") or time.time())
try:
    st = json.load(open(state_path))
except (OSError, ValueError):
    st = {"offsets": {}, "out_size": 0, "last_progress": now, "pending": {}, "max_retry": {}, "confirmed": 0}
pending = st["pending"]
noise = re.compile(r"\[downgrade\]|\[build-account\]|\[reserve\]|threw during|OOM at operator|reschedule \(retry|"
                   r"reservation still partial")
resched = re.compile(r"reschedule \(retry (\d+)/(\d+)\) for task (\d+) \(original task (\d+)\).*OOM at operator (\w+)")
start = re.compile(r"\[downgrade\]\[reserve\] pipeline (\d+) task (\d+):")
scan = re.compile(r"\[build-account\] .* scan_read=(\d+)/")
progress = False
for path in sorted(glob.glob(os.path.join(log_dir, "*.log"))):
    off = st["offsets"].get(path, 0)
    size = os.path.getsize(path)
    if size <= off:
        continue
    with open(path, "rb") as f:
        f.seek(off)
        chunk = f.read(size - off)
    end = chunk.rfind(b"\n") + 1
    st["offsets"][path] = off + end
    for line in chunk[:end].decode("utf-8", "replace").splitlines():
        m = resched.search(line)
        if m:
            n, task, orig, op = int(m.group(1)), m.group(3), m.group(4), m.group(5)
            pending.pop(task, None)
            key = f"{op} task {orig}"
            st["max_retry"][key] = max(st["max_retry"].get(key, 0), n)
            continue
        m = scan.search(line)
        if m:
            if int(m.group(1)) > st.get("scan_reads", 0):
                st["scan_reads"] = int(m.group(1))
                progress = True
            continue
        m = start.search(line)
        if m:
            pending[m.group(2)] = now
            continue
        if line.startswith("[20") and not noise.search(line):
            progress = True
try:
    out_size = os.path.getsize(out_path)
except OSError:
    out_size = 0
if out_size > st["out_size"]:
    progress = True
st["out_size"] = out_size
for task, t0 in list(pending.items()):
    if now - t0 >= CONFIRM_S:
        del pending[task]
        st["confirmed"] += 1
        progress = True
if progress:
    st["last_progress"] = now
json.dump(st, open(state_path, "w"))
worst = max(st["max_retry"].items(), key=lambda kv: kv[1], default=None)
idle = now - st["last_progress"]
if worst and worst[1] >= RETRY_STOP:
    print(f"stop {worst[0]} rescheduled {worst[1]} times after running out of device memory (RETRY_STOP={RETRY_STOP})")
elif idle >= STOP_S:
    print(f"stop no progress for {idle / 60:.0f} min (no output line, no new task, no engine line but retries/monitor)")
elif idle >= REPORT_S:
    print(f"report no progress for {idle / 60:.0f} min")
else:
    print("ok")
