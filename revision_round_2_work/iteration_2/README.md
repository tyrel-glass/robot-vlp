# Round 2 improvement supplement

Run these commands from this directory with the robot-vlp Python environment.

```sh
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$PWD/.mpl"
python fit_iteration.py
python evaluate_iteration.py paired
python evaluate_iteration.py recovery
python evaluate_iteration.py folds
python evaluate_iteration.py ablations
python evaluate_iteration.py calibration_checks
python evaluate_iteration.py causal_checks
python reference_check.py
python make_supplement.py
python write_assessment.py
python validate_release.py
```

The supplement executes Python cells in a shared namespace and saves their outputs and figures. The run scripts read original data, models and results from their existing locations. Checkpoints are scoped to this iteration. If the training protocol changes, use new checkpoint labels. The `folds` command uses the existing fold-local LSTM predictions and evaluates the new calibrated EKF separately within each fit split.
