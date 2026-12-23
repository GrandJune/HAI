#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
# Keep each experiment independent. An in-progress build never truncates a loaded library.
tmp="libhai.$$.so"
"${CXX:-c++}" -std=c++17 -O3 -ffp-contract=off -fPIC -shared Landscape.cpp Individual.cpp -o "$tmp"
mv -f "$tmp" libhai.so
