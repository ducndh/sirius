"""Stage MS MARCO v2.1 passages embedded with Cohere embed-english-v3 (1,024-d, FP16 source,
FP16 -> FP32 is exact) into DuckDB files.

usage: stage_marco.py NPY_DIR DB_DIR [--keep-npy]

ids are global row positions over the concatenated files msmarco_v2.1_doc_segmented_00..05.npy.
Build tables are ids [0, n); probe rows are ids [10M, 10M + m), so no probe row is in a build table.

DB_DIR/marco.duckdb (read by Sirius and Faiss), default row groups, uncompressed, rows in id order:
  marco_1m, marco_3m, marco_10m          ids [0, 1M), [0, 3M), [0, 10M)
  probe1m                                ids [10M, 11M)
  probe100k, probe10k, probe1k, probe100, probe10, probe1   the first m rows of probe1m

DB_DIR/marco{1m,3m,10m}_rg8k.db (read by DuckDB), written with ROW_GROUP_SIZE 8192:
  base   the build rows, probe   the first 10,000 probe rows (ids [10M, 10M + 10k))

Checks per table: count, id range, stored order, sampled rows equal to the source.
"""
import os
import sys
import time

import duckdb
import numpy as np
import pyarrow as pa

npy_dir, db_dir = sys.argv[1], sys.argv[2]
keep_npy = "--keep-npy" in sys.argv
D, CH, NF, N0 = 1024, 250_000, 6, 10_000_000
db = os.path.join(db_dir, "marco.duckdb")


def path(i):
    return f"{npy_dir}/msmarco_v2.1_doc_segmented_{i:02d}.npy"


mm = {}


def arr(i):
    if i not in mm:
        a = np.load(path(i), mmap_mode="r")
        assert a.dtype == np.float16 and a.ndim == 2 and a.shape[1] == D, (i, a.dtype, a.shape)
        mm[i] = a
    return mm[i]


rows = [arr(i).shape[0] for i in range(NF)]
offs = np.concatenate([[0], np.cumsum(rows)]).astype(np.int64)
assert offs[-1] >= N0 + 1_000_000


def get(lo, hi):
    parts = []
    for i in range(NF):
        s, e = max(lo, offs[i]), min(hi, offs[i + 1])
        if s < e:
            parts.append(arr(i)[s - offs[i]:e - offs[i]])
    return np.ascontiguousarray(np.concatenate(parts), dtype=np.float32)


def drop_file(i):
    mm.pop(i, None)
    if not keep_npy and os.path.exists(path(i)):
        os.remove(path(i))


con = duckdb.connect(db)
con.execute("SET force_compression='uncompressed'; SET memory_limit='20GB'; SET threads=8; SET preserve_insertion_order=true")
rng = np.random.default_rng(0)
t0 = time.time()
allok = True


def insert(name, lo, hi):
    for s in range(lo, hi, CH):
        e = min(hi, s + CH)
        x = get(s, e)
        tbl = pa.table({"id": pa.array(np.arange(s, e, dtype=np.int64)),
                        "vec": pa.FixedSizeListArray.from_arrays(pa.array(x.reshape(-1)), D)})
        con.execute(f"INSERT INTO {name} SELECT id, vec FROM tbl")
    con.execute("CHECKPOINT")


def sample_eq(name, lo, hi, n):
    ids = np.sort(rng.choice(np.arange(lo, hi), min(n, hi - lo), replace=False))
    t = con.execute(f"SELECT id, vec FROM {name} WHERE id IN ({','.join(map(str, ids))}) ORDER BY id").to_arrow_table()
    got = t.column("vec").combine_chunks().values.to_numpy().reshape(-1, D)
    return got.shape[0] == len(ids) and np.array_equal(got, np.stack([get(int(i), int(i) + 1)[0] for i in ids]))


def check(c, name, lo, hi, eq=True):
    global allok
    n, mn, mx, bad = c.execute(
        f"SELECT count(*), min(id), max(id), count(*) FILTER (WHERE id - {lo} != rowid) FROM {name}").fetchone()
    ok = n == hi - lo and mn == lo and mx == hi - 1 and bad == 0 and eq
    allok &= ok
    print("CHECK", name, n, mn, mx, "out_of_order", bad, "sample_equal", eq, "OK" if ok else "FAIL",
          f"{time.time() - t0:.0f}s", flush=True)


con.execute(f"CREATE TABLE probe1m(id BIGINT, vec FLOAT[{D}])")
insert("probe1m", N0, N0 + 1_000_000)
check(con, "probe1m", N0, N0 + 1_000_000, sample_eq("probe1m", N0, N0 + 1_000_000, 64))
for name, m in [("probe100k", 100_000), ("probe10k", 10_000), ("probe1k", 1_000), ("probe100", 100), ("probe10", 10)]:
    con.execute(f"CREATE TABLE {name}(id BIGINT, vec FLOAT[{D}])")
    insert(name, N0, N0 + m)
    check(con, name, N0, N0 + m, sample_eq(name, N0, N0 + m, 64))
con.execute("CREATE TABLE probe1 AS SELECT * FROM probe10 ORDER BY id LIMIT 1")
check(con, "probe1", N0, N0 + 1)
for name, n in [("marco_1m", 1_000_000), ("marco_3m", 3_000_000)]:
    con.execute(f"CREATE TABLE {name}(id BIGINT, vec FLOAT[{D}])")
    insert(name, 0, n)
    check(con, name, 0, n, sample_eq(name, 0, n, 64))
con.execute(f"CREATE TABLE marco_10m(id BIGINT, vec FLOAT[{D}])")
eqs = []
for i in range(NF):
    s, e = int(max(0, offs[i])), int(min(N0, offs[i + 1]))
    if s < e:
        insert("marco_10m", s, e)
        eqs.append(sample_eq("marco_10m", s, e, 16))
    drop_file(i)
check(con, "marco_10m", 0, N0, all(eqs))
con.close()

# DuckDB baseline files: 8,192-row groups, opened later with ATTACH ... (ROW_GROUP_SIZE 8192).
c = duckdb.connect(":memory:")
c.execute("SET memory_limit='40GB'; SET threads=1")
c.execute(f"ATTACH '{db}' AS s (READ_ONLY)")
for tag, n in [("10m", 10_000_000), ("3m", 3_000_000), ("1m", 1_000_000)]:
    out = os.path.join(db_dir, f"marco{tag}_rg8k.db")
    if os.path.exists(out):
        os.remove(out)
    c.execute(f"ATTACH '{out}' AS t (ROW_GROUP_SIZE 8192)")
    c.execute(f"CREATE TABLE t.base AS SELECT id, vec FROM s.marco_10m WHERE id < {n} ORDER BY id")
    c.execute("CREATE TABLE t.probe AS SELECT id, vec FROM s.probe10k ORDER BY id")
    c.execute("CHECKPOINT t")
    print(f"marco{tag}_rg8k", c.execute(
        "SELECT (SELECT count(*) FROM t.base), (SELECT count(*) FROM t.probe), "
        "(SELECT count(DISTINCT row_group_id) FROM pragma_storage_info('t.base'))").fetchone(), flush=True)
    c.execute("DETACH t")
print("STAGE_DONE" if allok else "STAGE_FAILED", f"{time.time() - t0:.0f}s", flush=True)
