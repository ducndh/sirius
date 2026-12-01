"""Stage OpenAI C4: the VectorDBBench dataset openai_large_5m (5M x 1,536, float64 source cast to FP32) and
its 1,000 published queries.

usage: stage_c4.py DB_DIR [DL_DIR]

DB_DIR/openai_c4.duckdb (Sirius / Faiss; uncompressed, default row groups)
  openai_c4(id, vec FLOAT[1536])   the 5M build rows, id = the benchmark's id column, in file order
  c4_query(id, vec FLOAT[1536])    the 1,000 queries of test.parquet, ordered by id
DB_DIR/c4_rg8k.db (DuckDB, ROW_GROUP_SIZE 8192)
  base, probe                      the same rows
DL_DIR keeps test.parquet and neighbors.parquet (the published ground truth); train files are deleted after ingest.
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

W = sys.argv[1]
DL = sys.argv[2] if len(sys.argv) > 2 else os.path.join(W, "dl_c4")
os.makedirs(DL, exist_ok=True)
B = "https://assets.zilliz.com/benchmark/openai_large_5m"
D = 1536
t0 = time.time()

for f in ("test.parquet", "neighbors.parquet"):
    if not os.path.exists(f"{DL}/{f}"):
        subprocess.run(["curl", "-sSfL", "--retry", "8", "-o", f"{DL}/{f}", f"{B}/{f}"], check=True)


def dl(i):
    f = f"{DL}/shuffle_train-{i:02d}-of-10.parquet"
    while subprocess.run(["curl", "-sSfL", "-C", "-", "--speed-limit", "5000000", "--speed-time", "20",
                          "-o", f + ".part", f"{B}/shuffle_train-{i:02d}-of-10.parquet"]).returncode != 0:
        time.sleep(1)
    os.rename(f + ".part", f)
    return f


sdb, rdb = f"{W}/openai_c4.duckdb", f"{W}/c4_rg8k.db"
for p in (sdb, rdb):
    if os.path.exists(p):
        os.remove(p)
cs = duckdb.connect(sdb)
cs.execute("SET force_compression='uncompressed'; SET memory_limit='30GB'; SET threads=16")
cs.execute(f"CREATE TABLE openai_c4(id BIGINT, vec FLOAT[{D}]); CREATE TABLE c4_query(id BIGINT, vec FLOAT[{D}])")
ct = duckdb.connect(":memory:")
ct.execute("SET memory_limit='40GB'; SET threads=8")
ct.execute(f"ATTACH '{rdb}' AS t (ROW_GROUP_SIZE 8192); CREATE TABLE t.base(id BIGINT, vec FLOAT[{D}]); "
           f"CREATE TABLE t.probe(id BIGINT, vec FLOAT[{D}])")


def put(targets, ids, x):
    c = pa.table({"id": pa.array(ids, pa.int64()),
                  "vec": pa.FixedSizeListArray.from_arrays(pa.array(np.asarray(x, dtype=np.float32).reshape(-1)), D)})
    for conn, t in targets:
        conn.execute(f"INSERT INTO {t} SELECT * FROM c")


tq = pq.read_table(f"{DL}/test.parquet")
e = tq.column("emb").combine_chunks()
qid = tq.column("id").to_numpy()
o = np.argsort(qid)
qx = e.flatten().to_numpy(zero_copy_only=False).reshape(len(e), D)
put([(cs, "c4_query"), (ct, "t.probe")], qid[o], qx[o])

with ThreadPoolExecutor(3) as ex:
    futs = {i: ex.submit(dl, i) for i in range(3)}
    for i in range(10):
        f = futs.pop(i).result()
        if i + 3 < 10:
            futs[i + 3] = ex.submit(dl, i + 3)
        n = 0
        for b in pq.ParquetFile(f).iter_batches(batch_size=50_000):
            emb = b.column("emb")
            x = (emb.combine_chunks() if hasattr(emb, "combine_chunks") else emb).flatten().to_numpy(zero_copy_only=False)
            assert x.size == len(b) * D
            put([(cs, "openai_c4"), (ct, "t.base")], b.column("id").to_numpy(), x.reshape(len(b), D))
            n += len(b)
        os.remove(f)
        print(f, n, f"{time.time() - t0:.0f}s", flush=True)
cs.execute("CHECKPOINT")
ct.execute("CHECKPOINT t")
print("sirius", cs.execute("SELECT count(*), count(DISTINCT id), min(id), max(id) FROM openai_c4").fetchone(),
      cs.execute("SELECT count(*) FROM c4_query").fetchone())
print("rg8k", ct.execute("SELECT (SELECT count(*) FROM t.base), (SELECT count(*) FROM t.probe), "
                          "(SELECT count(DISTINCT row_group_id) FROM pragma_storage_info('t.base'))").fetchone())
print("STAGE_C4_DONE", f"{time.time() - t0:.0f}s", flush=True)
