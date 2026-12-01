# Paths and sizes shared by every driver. Source it, or export the variables first:
#   source scripts/config.sh
# Every value can be overridden from the environment.

ARTIFACT_DIR=${ARTIFACT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}

# Built Sirius: the duckdb shell of the build tree and the extension next to it.
export SIRIUS_DUCKDB=${SIRIUS_DUCKDB:-$ARTIFACT_DIR/../sirius-duckdb/build/release/duckdb}
export SIRIUS_EXT=${SIRIUS_EXT:-$ARTIFACT_DIR/../sirius-duckdb/build/release/extension/sirius/sirius.duckdb_extension}
export SIRIUS_CONFIG_FILE=${SIRIUS_CONFIG_FILE:-$ARTIFACT_DIR/configs/sirius.yaml}

# Raw downloads, staged DuckDB files, and per-run output. The staged files are
# large (MS MARCO with all its tables: about 65 GB); keep them on a fast local
# disk or in a memory file system.
export DATA_DIR=${DATA_DIR:-$ARTIFACT_DIR/data}
export DB_DIR=${DB_DIR:-$DATA_DIR/db}
export WORK_DIR=${WORK_DIR:-$ARTIFACT_DIR/work}
export RESULTS_DIR=${RESULTS_DIR:-$ARTIFACT_DIR/results_local}
# MS MARCO passages_npy files 00..11; FP16 rows, sample ids and exact answers of Section 6.3.
export MARCO_NPY=${MARCO_NPY:-$DATA_DIR/marco_npy}
export STAGE_DIR=${STAGE_DIR:-$DATA_DIR/approx}
export TRUTH_DIR=${TRUTH_DIR:-$STAGE_DIR/truth}

# Stock DuckDB v2.0.0 release shell (no Sirius) for the DuckDB baselines.
export DUCKDB_CLI=${DUCKDB_CLI:-duckdb}
# Directory holding DuckDB's vss extension for that shell (HNSW baseline).
export DUCKDB_EXT_DIR=${DUCKDB_EXT_DIR:-$DATA_DIR/duckdb_extensions}

# Python with cuVS 26.08 and CuPy (cuVS baselines); Python with faiss-cpu 1.14.3 built against MKL.
export CUVS_PYTHON=${CUVS_PYTHON:-python3}
export FAISS_PYTHON=${FAISS_PYTHON:-python3}

# CPU baselines (Faiss-CPU, DuckDB) use this many threads.
export THREADS=${THREADS:-24}

# Python interpreter with numpy, pyarrow, duckdb (2.0.0) and the baseline libraries.
export PYTHON=${PYTHON:-python3}

mkdir -p "$DATA_DIR" "$DB_DIR" "$WORK_DIR" "$RESULTS_DIR" "$TRUTH_DIR"
