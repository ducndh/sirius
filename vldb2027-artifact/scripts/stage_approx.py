"""Stage MS MARCO-10M for the approximate-join experiments (Section 6.3).

usage: stage_approx.py NPY_DIR DB_DIR OUT_DIR

NPY_DIR holds msmarco_v2.1_doc_segmented_NN.npy (FP16, 1,024-d) of the Hugging Face dataset
CohereLabs/msmarco-v2.1-embed-english-v3 (passages_npy); files 00..11 are needed and missing
ones are downloaded. ids are global row positions over the concatenated files.

DB_DIR/marco_approx.duckdb (read by Sirius), written with ROW_GROUP_SIZE 40960, one INSERT
per 200,000 rows, uncompressed, rows in id order. Sirius's k-means training sample depends on
this row-group layout, so write to the file only through this script.
  marco_10m    ids [0, 10M)              the build table
  probe1m      ids [10M, 11M)
  probe_s10k   ids 10M + 100 i           every 100th row of probe1m (10,000 rows)
  probe10m     ids [10M, 20M)
  probe_samp   the union of the two 100k samples of probe10m below (199,100 rows)

OUT_DIR (read by the baselines and the ground truth):
  marco_10m_f16.npy, probe1m_f16.npy     FP16 rows of marco_10m and probe1m
  ids_s100k.npy      100k ids of probe10m, numpy default_rng(1110).choice, sorted
  ids_stride100.npy  every 100th id of probe10m
  ids_union.npy      both, sorted
"""
import os
import subprocess
import sys
import time

import duckdb
import numpy as np
import pyarrow as pa

npy_dir, db_dir, out_dir = sys.argv[1:4]
D, N0, CH = 1024, 10_000_000, 200_000
URL = "https://huggingface.co/datasets/CohereLabs/msmarco-v2.1-embed-english-v3/resolve/main/passages_npy"
DB = os.path.join(db_dir, "marco_approx.duckdb")
for d in (npy_dir, db_dir, out_dir):
    os.makedirs(d, exist_ok=True)
t0 = time.time()


def say(*a):
    print(f"{time.time() - t0:6.0f}s", *a, flush=True)


def path(i):
    return os.path.join(npy_dir, f"msmarco_v2.1_doc_segmented_{i:02d}.npy")


arrs = []
for i in range(12):
    if not os.path.exists(path(i)):
        rc = subprocess.call(["curl", "-sSfL", "--retry", "8", "--retry-delay", "5", "-o", path(i) + ".part",
                              f"{URL}/msmarco_v2.1_doc_segmented_{i:02d}.npy"])
        assert rc == 0, (i, rc)
        os.rename(path(i) + ".part", path(i))
    x = np.load(path(i), mmap_mode="r")
    assert x.dtype == np.float16 and x.shape[1] == D, (i, x.dtype, x.shape)
    arrs.append(x)
offs = np.concatenate([[0], np.cumsum([x.shape[0] for x in arrs])]).astype(np.int64)
assert offs[-1] >= 2 * N0, offs[-1]


def get(lo, hi):
    parts = [arrs[i][max(lo, offs[i]) - offs[i]:min(hi, offs[i + 1]) - offs[i]]
             for i in range(len(arrs)) if max(lo, offs[i]) < min(hi, offs[i + 1])]
    return np.concatenate(parts)


def get_ids(ids):
    f = np.searchsorted(offs, ids, side="right") - 1
    return np.concatenate([arrs[i][ids[f == i] - offs[i]] for i in np.unique(f)])


for name, lo, n in (("marco_10m_f16.npy", 0, N0), ("probe1m_f16.npy", N0, 1_000_000)):
    H = np.lib.format.open_memmap(os.path.join(out_dir, name), mode="w+", dtype=np.float16, shape=(n, D))
    for s in range(0, n, 250_000):
        H[s:s + 250_000] = get(lo + s, lo + min(n, s + 250_000))
    H.flush()
    del H
    say("wrote", name)

a = np.sort(np.random.default_rng(1110).choice(N0, 100_000, replace=False) + N0).astype(np.int64)
b = (N0 + 100 * np.arange(100_000)).astype(np.int64)
u = np.union1d(a, b).astype(np.int64)
np.save(os.path.join(out_dir, "ids_s100k.npy"), a)
np.save(os.path.join(out_dir, "ids_stride100.npy"), b)
np.save(os.path.join(out_dir, "ids_union.npy"), u)

if os.path.exists(DB):
    os.remove(DB)
con = duckdb.connect()
con.execute("SET force_compression='uncompressed'; SET memory_limit='30GB'; SET threads=16; SET preserve_insertion_order=true")
con.execute(f"ATTACH '{DB}' AS s (ROW_GROUP_SIZE 40960)")


def insert(table, ids):
    con.execute(f"CREATE TABLE s.{table}(id BIGINT, vec FLOAT[{D}])")
    for s in range(0, len(ids), CH):
        i = ids[s:s + CH]
        x = get_ids(i).astype(np.float32)
        t = pa.table({"id": pa.array(i), "vec": pa.FixedSizeListArray.from_arrays(pa.array(x.reshape(-1)), D)})
        con.execute(f"INSERT INTO s.{table} SELECT id, vec FROM t")
    con.execute("CHECKPOINT s")


rng = np.random.default_rng(0)
ok = True
for table, ids in (("marco_10m", np.arange(0, N0, dtype=np.int64)),
                   ("probe1m", np.arange(N0, N0 + 1_000_000, dtype=np.int64)),
                   ("probe_s10k", (N0 + 100 * np.arange(10_000)).astype(np.int64)),
                   ("probe10m", np.arange(N0, 2 * N0, dtype=np.int64)),
                   ("probe_samp", u)):
    insert(table, ids)
    n, mn, mx = con.execute(f"SELECT count(*), min(id), max(id) FROM s.{table}").fetchone()
    stored = con.execute(f"SELECT id FROM s.{table} ORDER BY rowid").fetchnumpy()["id"]
    pick = np.sort(rng.choice(ids, 64, replace=False))
    got = con.execute(f"SELECT vec FROM s.{table} WHERE id IN ({','.join(map(str, pick))}) ORDER BY id").to_arrow_table()
    got = got.column("vec").combine_chunks().values.to_numpy().reshape(-1, D)
    eq = np.array_equal(got, get_ids(pick).astype(np.float32))
    good = n == len(ids) and np.array_equal(stored, ids) and eq
    ok &= good
    say("CHECK", table, n, mn, mx, "id order", np.array_equal(stored, ids), "sample equal", eq, "OK" if good else "FAIL")
con.close()
say("STAGE_DONE" if ok else "STAGE_FAILED", os.path.getsize(DB))
sys.exit(0 if ok else 1)
