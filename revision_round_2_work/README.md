# Round 2 computational work

Open `round2_experiments.ipynb` for the experiment sequence, `analysis_assessment.md` for methods and numerical tables, `results/` for traces and summaries, and `figures/` for vector PDFs and PNG previews.

Run from this directory with the existing robot-vlp environment:

```bash
MPLCONFIGDIR="$PWD/.mpl" JUPYTER_RUNTIME_DIR="$PWD/.jupyter/runtime" PYTHONDONTWRITEBYTECODE=1 \
  ~/miniforge3/envs/robot-vlp/bin/python make_notebook.py --execute
~/miniforge3/envs/robot-vlp/bin/python verify_outputs.py
```

For a clean refit, copy this directory within the working folder and clear the copied checkpoint store, or set aside the existing `models/` before running. The notebook assumes the original sibling repository layout. It loads the paper's archived files and Round 1 source read-only. Do not run the notebook simultaneously with the CLI training commands. The results include both archived-coefficient and fit-fold-only encoder LORO runs. `results/input_hashes.csv` identifies the source files.
