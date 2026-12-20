#!/bin/bash
# The original grid is an input. Rebuild the diagnostic results and annotated report only.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py="${PYTHON:-python}"
pdfpy="${PDF_PYTHON:-$py}"
if ! "$pdfpy" -c 'import reportlab,pypdf' 2>/dev/null; then
    runtime="$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3"
    if [[ -x "$runtime" ]]; then pdfpy="$runtime"; fi
fi
if ! "$pdfpy" -c 'import reportlab,pypdf' 2>/dev/null; then
    echo 'Set PDF_PYTHON to a Python with reportlab and pypdf.' >&2
    exit 1
fi
export HAI_FONTS="$("$py" -c "from matplotlib import get_data_path; print(get_data_path()+'/fonts/ttf')")"
if [[ ${1:-} != --figures-only ]]; then
    mkdir -p results/diagnostics
    bash build.sh
    "$py" -u mechanism.py --workers "${WORKERS:-8}" | tee results/diagnostics/checks.txt
    "$py" -u verify_replay.py | tee results/diagnostics/python_check.txt
fi
"$py" mechanism_tables.py
"$py" mechanism_figures.py
"$pdfpy" annotate.py
