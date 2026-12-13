#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Build WTiVo native C++ (wtivo_core, wtivo_vdb) and CUDA (wtivo_gpupr)
# extensions for Linux into ./build/.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON:-$(command -v python3 || command -v python)}"
BUILD_DIR="${WTIVO_CMAKE_BUILD_DIR:-${ROOT}/_cmake_build}"
JOBS="${WTIVO_BUILD_JOBS:-$(nproc 2>/dev/null || echo 4)}"

if [[ -z "${PYTHON_BIN}" ]]; then
  echo "[WTiVo] ERROR: python3/python not found on PATH." >&2
  exit 1
fi

echo "[WTiVo Linux build]"
echo "  Repo   : ${ROOT}"
echo "  Python : ${PYTHON_BIN} ($(${PYTHON_BIN} --version 2>&1))"
echo "  Build  : ${BUILD_DIR}"
echo "  Jobs   : ${JOBS}"

CMAKE_ARGS=(
  -S "${ROOT}"
  -B "${BUILD_DIR}"
  -DCMAKE_BUILD_TYPE=Release
  "-DPython3_EXECUTABLE=${PYTHON_BIN}"
)

if command -v ninja >/dev/null 2>&1; then
  CMAKE_ARGS+=(-G Ninja)
fi

if PYBIND11_CMAKE_DIR="$("${PYTHON_BIN}" -m pybind11 --cmakedir 2>/dev/null)"; then
  if [[ -n "${PYBIND11_CMAKE_DIR}" && -d "${PYBIND11_CMAKE_DIR}" ]]; then
    CMAKE_ARGS+=("-Dpybind11_DIR=${PYBIND11_CMAKE_DIR}")
  fi
fi

echo "[WTiVo] Configuring CMake (wtivo_core + wtivo_vdb)..."
cmake "${CMAKE_ARGS[@]}"

echo "[WTiVo] Building wtivo_core and wtivo_vdb..."
cmake --build "${BUILD_DIR}" --target wtivo_core wtivo_vdb -j "${JOBS}"

echo "[WTiVo] Building CUDA extension wtivo_gpupr..."
"${PYTHON_BIN}" "${ROOT}/scripts/build_gpupr.py"

echo "[WTiVo] Verifying Linux native extension imports..."
"${PYTHON_BIN}" - <<PY
import sys
sys.path.insert(0, "${ROOT}/build")
import torch
import wtivo_core
import wtivo_vdb
import wtivo_gpupr

assert hasattr(wtivo_core, "tetrahedralize_neighbors")
assert hasattr(wtivo_core, "largest_component")
assert hasattr(wtivo_core, "is_watertight")
assert hasattr(wtivo_vdb, "SparseUDF")
assert hasattr(wtivo_gpupr, "graph_cut_fast")
assert hasattr(wtivo_gpupr, "surface_extraction_topology_cuda")
print("[SUCCESS] Loaded native extensions:")
print("  wtivo_core :", wtivo_core.__file__)
print("  wtivo_vdb  :", wtivo_vdb.__file__)
print("  wtivo_gpupr:", wtivo_gpupr.__file__)
PY
