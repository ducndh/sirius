#!/usr/bin/env bash
# Build Sirius and its DuckDB shell for the GPU in this machine, from a checkout of this repository.
# usage: scripts/build.sh [REPO_DIR]     (default: the repository that holds this folder)
# Prints the paths to export as SIRIUS_DUCKDB and SIRIUS_EXT.
# The paper's numbers were measured at commit 41a7dc4e of branch vecjoin-final-1108.
set -euo pipefail
R=${1:-$(cd "$(dirname "$0")/../.." && pwd)}
cd "$R"
git submodule sync -q
for p in duckdb cucascade substrait sirius-duckdb/duckdb sirius-duckdb/extension-ci-tools; do
  git submodule init -q "$p"; git submodule update -q "$p"
done
pixi install --frozen
cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' .')
[ -f build/release/build.ninja ] || pixi run --frozen cmake --preset release \
  -DSIRIUS_DUCKDB_SOURCE_DIR="$R/duckdb" -DCMAKE_CUDA_ARCHITECTURES="${cc}-real" -DCMAKE_LINKER_TYPE=MOLD
CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)} pixi run --frozen make
echo "SIRIUS_DUCKDB=$R/sirius-duckdb/build/release/duckdb"
echo "SIRIUS_EXT=$R/sirius-duckdb/build/release/extension/sirius/sirius.duckdb_extension"
