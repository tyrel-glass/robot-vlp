#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
mkdir -p build/response
build_dir="$PWD/build/response"
cd response
for document in cover_letter response_to_reviewers; do
    cp response_style.tex "$build_dir/header.tex"
    if [[ "$document" == cover_letter ]]; then
        cat cover_header.tex >> "$build_dir/header.tex"
    fi
    pandoc "$document.md" --from=markdown --standalone \
        --include-in-header="$build_dir/header.tex" --lua-filter=response_layout.lua \
        -V geometry:margin=22mm -V papersize:a4 -V fontsize=11pt \
        --output="$build_dir/$document.tex"
    latexmk -xelatex -interaction=nonstopmode -halt-on-error \
        -outdir="$build_dir" "$build_dir/$document.tex" >"$build_dir/$document.build.log" 2>&1
    cp "$build_dir/$document.pdf" "../output/pdf/Sensors-117101-2026_$document.pdf"
done
