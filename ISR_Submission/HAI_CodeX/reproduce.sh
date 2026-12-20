#!/bin/bash
# Recreate both full grids or regenerate the report from saved data.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
workers="${WORKERS:-9}"
python="${PYTHON:-python}"
mkdir -p figures results
if [[ ${1:-} != --figures-only ]]; then
    bash build.sh
    "$python" -u reference/HAI_Baseline_C/validate.py | tee results/baseline_validation.txt
    "$python" -u validate_advice.py | tee results/advice_grid_validation.txt
    "$python" -u preview.py --seed 1000 --workers "$workers" --grid --retain-control | tee results/first_grid.log
    "$python" -u preview.py --seed 2026 --workers "$workers" --grid | tee results/repeat_grid.log
    "$python" -u check_original.py "$workers" | tee results/python_run.log
    "$python" -u verify.py | tee results/full_validation.txt
fi
"$python" analysis.py 1000 2026
"$python" derive.py
"$python" figures.py
