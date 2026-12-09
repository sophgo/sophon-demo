#!/usr/bin/env bash
#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc. All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#

set -euo pipefail
sample=$(cd "$(dirname "$0")/.." && pwd)
sdk=${LIBSOPHON_ROOT:-/opt/sophon/libsophon-current}
includes=$(python3-config --includes)
if [[ -n "${PYBIND11_INCLUDE:-}" ]]; then
  pybind="-I$PYBIND11_INCLUDE"
else
  pybind=$(python3 -m pybind11 --includes)
fi
# python3-config and pybind11 print separate -I flags for the compiler.
g++ -std=c++17 -O2 -shared -fPIC $includes $pybind -I"$sdk/include" "$sample/cpp/bmrt.cpp" \
  -L"$sdk/lib" -Wl,-rpath,"$sdk/lib" -lbmrt -lbmlib \
  -o "$sample/python/wevis_bmrt$(python3-config --extension-suffix)"
