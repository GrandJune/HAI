#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
hybrid=reference/HAI_Baseline_C
"${CXX:-c++}" -std=c++17 -O3 -fPIC -ffp-contract=off -shared "$hybrid/Landscape.cpp" advice.cpp -o "$hybrid/libhai.so"
