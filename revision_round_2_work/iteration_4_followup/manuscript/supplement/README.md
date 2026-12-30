# Sensors-117101-2026 supplementary analysis

Open `round2_supplement.ipynb` to read the saved tables. To recompute them, run all cells in order from the extracted supplement directory. Keep `data/` and `revision_round_1/analysis/outputs/WP4_source_gain_sensitivity/` beside the notebook in their supplied layout.

The cells require Python, NumPy and pandas. The generator also uses nbformat. With those packages installed, run the following from this directory to check the CSVs and regenerate the executed notebook.

```sh
python -B make_expanded_notebook.py
```

The notebook reads saved results only. It does not fit models, reconstruct raw tracker measurements or operate the robot. The supplementary PDF can be built separately with `latexmk -pdf supplement.tex`.

## Reading the tables

- **Navigation fits.** All 44 fits used seed 42. The ten held-out Vive-guided runs give 40 fits across four input variants. The four frozen replay fits used runs 1–8 for training and run 9 for early stopping. The deployed LSTM retains its original weights. The notebook checks fit splits, epoch counts and restored validation losses against the saved records.
- **Paired replay.** Twelve methods share zero-based rows 21–319 on each of nine closed-loop recordings. Each recording has equal weight. The six LSTM–EKF contrasts use 10,000 paired whole-recording bootstrap draws with seed 42. Negative differences favour the LSTM. These intervals describe the recorded trajectories.
- **Drift and reference checks.** Fold-specific fit distributions distinguish endpoint drift from windows with coordinates outside the fit range. The tables show the contribution of run 4, the constant-offset diagnostic, spatial association, and sensitivity to the scoring transformation and reference heading.
- **Capture and handover.** Each scenario pairs 50 relocations with uninterrupted replay at the same destinations. Sample 1 is the first move after relocation. Confirmation requires five consecutive samples below both 50 mm and 10°. Unconfirmed events rank after observed times for the median. The tables distinguish confirmation from accuracy at sample 50. Handover compares two starts on 50 segments at rows 0, 19 and 39, with LSTM predictions from row 19.
- **Fingerprint spacing and carrier gains.** Run 10 grid checks use rows 20–319 for the original frozen LSTM and 21–319 for the incremental comparison. Random gain summaries use 30 sequences per noise level with seed 42. The row-zero replay uses rows 21–319. The aligned analysis uses rows 19–318 and converts the WP4 position errors from metres to millimetres for display.
