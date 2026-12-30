# Seed 42 fingerprint density

Run these commands from `iteration_4_followup_seed42` in the robot-vlp environment.
The script sets the TensorFlow, data pipeline and numerical library worker limits
to one. It uses the Keras 3.6 array adapter to preserve the original batch shuffle.

```sh
PYTHONHASHSEED=42 ~/miniforge3/envs/robot-vlp/bin/python -B grid42.py train
PYTHONHASHSEED=42 ~/miniforge3/envs/robot-vlp/bin/python -B grid42.py verify
```

`train` replaces the three local fingerprint models in `models/`, their scaler
and history CSVs, and the primary and spatial results. It fits only the
fingerprint networks. `verify` reloads the saved models and scalers, checks
the survey partitions and early stopping, then recomputes the scores and
compares them with the saved CSVs. Neither command uses a new navigation fit.

## Reading the outputs

- `grid_fit_checks.csv` gives fit and early-stopping counts, one-based epochs,
  restored validation MSE, and SHA-256 hashes. All three grids share the same
  304 stopping locations. Each scaler uses only its grid's fit rows.
- `grid_cnc.csv` retains the baseline column names. The 528 locations in
  `validation_rows` are separate test locations for the three matched fits.
  The archived 25 mm control originally used those locations for validation.
- `grid_navigation_*.csv` scores VLP and the original frozen navigation LSTM
  on Vive-guided run 10, zero-based rows 20–319, with 20-sample windows.
  The archived control uses the original VLP model. All matched rows use
  the new fingerprint models.
- `grid_spatial_*.csv` scores VLP and the spatial EKF on run 10, rows 21–319.
  The field and covariances use runs 1–8 as in the prior secondary replay.
  Both experiments initialize at row 0 and recompute VLP course and course change.

## Replay after the navigation fit completes

```sh
PYTHONHASHSEED=42 ~/miniforge3/envs/robot-vlp/bin/python -B grid42.py replay incremental
```

Choose `incremental`, `full`, `no_vlp_heading` or `vlp_only`. Replay checks
the completed seed 42 job in `status/`, reads its checkpoint from `fits/`,
and checks both controls against `grid_spatial_trace.csv`. It replaces
`grid_replay_trace.csv` and `grid_replay_by_run.csv` with the chosen LSTM,
spatial EKF and VLP on the same 299 rows. In the spatial and replay files,
`run` denotes grid spacing in millimetres, following the original secondary
trace. The original frozen LSTM outputs remain in `grid_navigation_*.csv`.
