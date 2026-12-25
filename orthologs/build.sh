#!/usr/bin/env bash
set -euo pipefail
TOOL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$TOOL_DIR/bin"

CXX_BIN="${CXX:-g++}"
if ! command -v "$CXX_BIN" >/dev/null 2>&1; then
  CXX_BIN="x86_64-conda-linux-gnu-g++"
fi

"$CXX_BIN" -std=c++23 -O3 -march=native -fopenmp \
  -fno-fast-math -Wall -Wextra -Wno-unused-parameter \
  -I"$TOOL_DIR/src" \
  "$TOOL_DIR/src/io.cpp" \
  "$TOOL_DIR/src/align.cpp" \
  "$TOOL_DIR/src/search.cpp" \
  "$TOOL_DIR/src/calibrate.cpp" \
  "$TOOL_DIR/src/graph.cpp" \
  "$TOOL_DIR/src/tree_dp.cpp" \
  "$TOOL_DIR/src/rescue.cpp" \
  "$TOOL_DIR/src/main.cpp" \
  -o "$TOOL_DIR/bin/orthocrest"
