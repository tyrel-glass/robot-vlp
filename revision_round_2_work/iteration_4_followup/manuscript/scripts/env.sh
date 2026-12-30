# Run from the manuscript directory. All build products and caches stay here.
export TMPDIR="$PWD/tmp" PYTHONDONTWRITEBYTECODE=1 TEXMFVAR="$PWD/tmp/texmf-var" TEXMFCONFIG="$PWD/tmp/texmf-config" XDG_CACHE_HOME="$PWD/tmp/cache" MPLCONFIGDIR="$PWD/tmp/mpl"
mkdir -p tmp/pdfs build/clean build/supplement output/pdf
export ANALYSIS_PYTHON="$HOME/miniforge3/envs/robot-vlp/bin/python"
