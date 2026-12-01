"""Run a list of statements in one Sirius duckdb process and return the timings.

Each statement list is fed to the duckdb shell on stdin with `.timer on`. A line
`.print @@@ <label>` before a statement labels the "Run Time (s): real" lines that
follow it, so run() returns {label: [seconds, ...]}. One process per call: every
measured cell starts a fresh process, as in the paper.

Environment (see config.sh): SIRIUS_DUCKDB, SIRIUS_EXT, SIRIUS_CONFIG_FILE, WORK_DIR, and optionally
SIRIUS_LIB: the build's libsirius.so, preloaded so that the extension cannot pick up the library of
another build tree through its RPATH.
"""
import os
import re
import subprocess
import tempfile

ERR = re.compile(r"Error|error:|terminate|Aborted|Segmentation|Killed")


def run(db, statements, env_extra=None, readonly=True, timeout=14400):
    work = os.environ.get("WORK_DIR", ".")
    os.makedirs(work, exist_ok=True)
    env = dict(os.environ, SIRIUS_LOG_BACKEND="noop")
    if os.environ.get("SIRIUS_LIB"):
        env["LD_PRELOAD"] = os.environ["SIRIUS_LIB"]
    env.update(env_extra or {})
    with tempfile.NamedTemporaryFile("w", suffix=".sql", dir=work, delete=False) as f:
        f.write(f"LOAD '{os.environ['SIRIUS_EXT']}';\n")
        init = f.name
    script = "\n".join([".timer on", ".mode trash"] + list(statements)) + "\n"
    cmd = (f"ulimit -n $(ulimit -Hn); exec {os.environ['SIRIUS_DUCKDB']} -unsigned -no-agent "
           f"{'-readonly ' if readonly else ''}-init {init} {db}")
    try:
        p = subprocess.run(cmd, shell=True, input=script.encode(), stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, cwd=work, env=env, timeout=timeout)
        out, rc = p.stdout, p.returncode
    except subprocess.TimeoutExpired as ex:
        out, rc = ex.stdout or b"", "timeout"
    finally:
        os.remove(init)
    text = re.sub(r"\x1b\[[0-9;]*m", "", out.decode(errors="replace"))
    times, rows, cur, errors = {}, {}, None, []
    for line in text.splitlines():
        m = re.match(r"@@@ (\S+)", line)
        if m:
            cur = m.group(1)
            continue
        m = re.match(r"Run Time \(s\): real ([\d.]+)", line)
        if m and cur:
            times.setdefault(cur, []).append(float(m.group(1)))
            continue
        if cur and re.match(r"^[\d,]+$", line.strip()):
            rows.setdefault(cur, []).append([int(x) for x in line.strip().split(",")])
        if ERR.search(line):
            errors.append(line.strip()[:300])
    return dict(times=times, rows=rows, errors=errors, rc=rc, log=text)
