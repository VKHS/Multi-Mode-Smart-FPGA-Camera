#!/usr/bin/env bash
# The engine of ps/ for browsers: web/engine.wasm. The file is part of the repository; this is only needed after a change in ps/.
#   sudo apt-get install clang-18 lld-18 wasi-libc libc++-18-dev-wasm32 libc++abi-18-dev-wasm32 libclang-rt-18-dev-wasm32
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-web/engine.wasm}
"${CLANG:-clang++-18}" --target=wasm32-wasi -std=c++17 -O3 -msimd128 -fno-exceptions -fno-rtti -Wall -Wno-unknown-attributes -Wno-ignored-attributes \
    -mexec-model=reactor -Wl,--strip-all -Wl,--initial-memory=4194304 ps/engine.cpp web/api.cpp -o "$OUT"
ls -l "$OUT" | awk '{print $NF": "$5" bytes"}'
