#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
cd supplement
"$ANALYSIS_PYTHON" make_expanded_notebook.py
latexmk -pdf -outdir=../build/supplement -halt-on-error -interaction=nonstopmode supplement.tex >../build/supplement_build.log 2>&1
cp ../build/supplement/supplement.pdf ../output/pdf/Sensors-117101-2026_supplement.pdf
