"""Stage 3-large-1024 and 3-large-3072: DBpedia entities embedded with OpenAI text-embedding-3-large
(Qdrant/dbpedia-entities-openai3-text-embedding-3-large-3072-1M on Hugging Face, 63 parquet shards, row order = id).

usage: stage_3large.py DB_DIR NPY_DIR [DL_DIR]

Held-out split: probe ids = sorted numpy default_rng(1105).choice(1M, 100k, replace=False); the other 900k rows
are the build side. ids are the original row positions.

Sirius / Faiss files (default row groups):
  DB_DIR/h3072.db   corpus, probe, probe10k   FLOAT[3072]: rows normalized to unit length, cast to FP32
  DB_DIR/h1024.db   corpus, probe, probe10k   FLOAT[1024]: leading 1,024 components of those FP32 unit rows,
                                              renormalized in FP64, cast to FP32
  probe10k = the first 10,000 probe rows by id.
  DB_DIR/h1024_order.db   corpus_published, probe   the rows of h1024.db, both tables written in id order
NPY_DIR/{c,p}{1024,3072}.npy   the Sirius-file rows as float32 arrays in id order (c = build, p = probe), for cuVS.
DuckDB files (ROW_GROUP_SIZE 8192):
  DB_DIR/h3072_rg8k.db, DB_DIR/h1024_rg8k.db   base, probe
  Here the 3,072-d row is normalized in FP64 before the cast to FP32, as the DuckDB baseline files were made;
  the 1,024-d prefix is derived from it as above.
Shards are downloaded 3 at a time and deleted after use.
"""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

W, NPY = sys.argv[1], sys.argv[2]
DL = sys.argv[3] if len(sys.argv) > 3 else os.path.join(W, "dl_3large")
os.makedirs(DL, exist_ok=True)
os.makedirs(NPY, exist_ok=True)
U = ("https://huggingface.co/datasets/Qdrant/dbpedia-entities-openai3-text-embedding-3-large-3072-1M"
     "/resolve/main/data/train-%05d-of-00063.parquet")
COL = "text-embedding-3-large-3072-embedding"
N = 1_000_000


def fetch(i):
    f = f"{DL}/s{i:05d}.parquet"
    for _ in range(5):
        if subprocess.run(["curl", "-sSfL", "--retry", "3", "-o", f, U % i]).returncode == 0:
            return f
        time.sleep(5)
    raise RuntimeError(f"download failed {i}")


pid = np.sort(np.random.default_rng(1105).choice(N, 100_000, replace=False)).astype(np.int64)
isp = np.zeros(N, bool)
isp[pid] = True
npy = {(k, d): np.lib.format.open_memmap(f"{NPY}/{k}{d}.npy", "w+", np.float32, (100_000 if k == "p" else N - 100_000, d))
       for k in "cp" for d in (1024, 3072)}
ic = ip = 0

con = duckdb.connect(":memory:")
con.execute("SET memory_limit='60GB'; SET threads=8")
dbs = {}
for d in (1024, 3072):
    for kind, rg, base, probe in (("sirius", 0, "corpus", "probe"), ("rg8k", 8192, "base", "probe")):
        name = f"h{d}" if kind == "sirius" else f"h{d}_rg8k"
        p = f"{W}/{name}.db"
        if os.path.exists(p):
            os.remove(p)
        con.execute(f"ATTACH '{p}' AS {name}" + (f" (ROW_GROUP_SIZE {rg})" if rg else ""))
        con.execute(f"CREATE TABLE {name}.{base}(id BIGINT, vec FLOAT[{d}]); CREATE TABLE {name}.{probe}(id BIGINT, vec FLOAT[{d}])")
        dbs[name] = (d, kind, base, probe)


def tbl(ids, x, d):
    return pa.table({"id": pa.array(ids),
                     "vec": pa.FixedSizeListArray.from_arrays(pa.array(np.ascontiguousarray(x).reshape(-1)), d)})


row = 0
t0 = time.time()
with ThreadPoolExecutor(3) as ex:
    futs = {i: ex.submit(fetch, i) for i in range(3)}
    for i in range(63):
        f = futs.pop(i).result()
        if i + 3 < 63:
            futs[i + 3] = ex.submit(fetch, i + 3)
        col = pq.read_table(f, columns=[COL]).column(0).combine_chunks()
        n = len(col)
        raw = col.values.to_numpy(zero_copy_only=False).reshape(n, 3072)
        # Sirius files: unit rows in the source precision, cast to FP32; 1,024-d prefix renormalized in FP64.
        s3 = (raw / np.maximum(np.sqrt((raw * raw).sum(axis=1, keepdims=True)), 1e-30)).astype(np.float32)
        p = s3[:, :1024].astype(np.float64)
        s1 = (p / np.sqrt((p * p).sum(axis=1, keepdims=True))).astype(np.float32)
        # DuckDB files: unit rows computed in FP64, cast to FP32; 1,024-d prefix renormalized in FP64.
        x = raw.astype(np.float64)
        u = x / np.maximum(np.sqrt((x * x).sum(axis=1, keepdims=True)), 1e-30)
        r3 = u.astype(np.float32)
        p = r3[:, :1024].astype(np.float64)
        r1 = (p / np.sqrt((p * p).sum(axis=1, keepdims=True))).astype(np.float32)
        vecs = {"h1024": s1, "h3072": s3, "h1024_rg8k": r1, "h3072_rg8k": r3}
        ids = np.arange(row, row + n, dtype=np.int64)
        m = isp[row:row + n]
        for name, (d, kind, base, probe) in dbs.items():
            v = vecs[name]
            c = tbl(ids[~m], v[~m], d)
            con.execute(f"INSERT INTO {name}.{base} SELECT * FROM c")
            if m.any():
                pr = tbl(ids[m], v[m], d)
                con.execute(f"INSERT INTO {name}.{probe} SELECT * FROM pr")
        for d, v in ((1024, s1), (3072, s3)):
            npy[("c", d)][ic:ic + int((~m).sum())] = v[~m]
            npy[("p", d)][ip:ip + int(m.sum())] = v[m]
        ic += int((~m).sum())
        ip += int(m.sum())
        row += n
        os.remove(f)
        print(f"shard {i} rows {row} {time.time() - t0:.0f}s", flush=True)
assert row == N
for name, (d, kind, base, probe) in dbs.items():
    if kind == "sirius":
        con.execute(f"CREATE TABLE {name}.probe10k AS SELECT * FROM {name}.probe ORDER BY id LIMIT 10000")
    con.execute(f"CHECKPOINT {name}")
    print(name, con.execute(f"SELECT (SELECT count(*) FROM {name}.{base}), (SELECT count(*) FROM {name}.{probe})").fetchone(), flush=True)
for arr_ in npy.values():
    arr_.flush()
o = f"{W}/h1024_order.db"
if os.path.exists(o):
    os.remove(o)
con.execute("SET preserve_insertion_order=true")
con.execute(f"ATTACH '{o}' AS ho")
con.execute("CREATE TABLE ho.corpus_published AS SELECT * FROM h1024.corpus ORDER BY id; "
            "CREATE TABLE ho.probe AS SELECT * FROM h1024.probe ORDER BY id; CHECKPOINT ho")
print("STAGE_3LARGE_DONE", f"{time.time() - t0:.0f}s")
