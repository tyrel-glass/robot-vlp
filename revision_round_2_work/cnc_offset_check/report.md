# Signed CNC residuals for the archived navigation VLP model

The archived VLP model averaged **(+1.83, +11.42) mm** on the separately collected CNC validation survey and **(−3.32, −4.80) mm** on its CNC training survey. The navigation mean was **(−16.17, −25.06) mm** relative to the Vive-derived robot centre.

| Dataset | Rows | Mean signed (x, y), mm | Median signed (x, y), mm | Sample SD (x, y), mm | Mean minus navigation (x, y), mm |
| --- | ---: | ---: | ---: | ---: | ---: |
| CNC validation, `cnc_fingerprint_02.csv` | 528 | (+1.83, +11.42) | (+1.92, +12.10) | (15.06, 14.18) | (+18.00, +36.48) |
| CNC training, `cnc_fingerprint_01.csv` | 1,517 | (−3.32, −4.80) | (−2.80, −4.49) | (15.74, 14.33) | (+12.85, +20.25) |
| Navigation datasets 1–8, pooled by row | 12,150 | (−16.17, −25.06) | | | |

Each CNC residual is the model prediction minus the CNC reference. The validation survey has zero exact location overlaps with training. It supplied the early-stopping criterion, so the result describes a separate measurement survey that also informed checkpoint selection. The navigation reference and sensing conditions differ from the CNC surveys. The CNC validation mean has the opposite sign on both axes, and the in-sample mean has the same signs with much smaller magnitudes. These measurements leave the physical origin of the navigation offset unresolved.

## Spatial variation

A descriptive 3 × 3 split by CNC reference position used equal-width thirds of the 900 × 1,000 mm footprint on each axis. The validation cell means range from −2.58 to +7.16 mm in x and −0.74 to +18.83 mm in y (40–84 rows per cell). In all three y bands, the highest-x third had a more positive mean y residual than the lowest-x third. Training cell means range from −11.70 to +9.11 mm in x and −15.36 to +1.98 mm in y (120–238 rows per cell). Every cell mean in both surveys was more positive than the pooled navigation mean on both axes. The calculation prints the counts and means for all cells.

## Model and units

- The navigation key `high_acc` in `models/vlp/CNC/CNC_vlp_models.pkl` supplies the saved `StandardScaler` and points to `high_acc_model.keras`. The scaler's sample count and moments match the 1,517 training rows for the four FFT-peak inputs in `L1, L2, L3, L4` order. The calculation verifies both model artifacts and both CNC files against the WP3 SHA-256 records.
- The repository’s CNC parser reads the logged fields in `y,x` order. Training supplies `cnc_x,cnc_y` to the network in millimetres. The replay subtracts these references from the corresponding network outputs in millimetres. The navigation processor divides the same outputs by 1,000 to store metres. The navigation comparison converts stored VLP and Vive-centre coordinates to millimetres.
- WP3's validation trace contains radial errors. The replay recovers the signed components with the saved weights and scaler, matches the WP3 radial error for every validation row within 0.001 mm, and reproduces both stored VLP coordinates across all 13,186 archived navigation rows to a maximum absolute difference of 0.000269 mm.

The archived training and navigation entry points are [gen_cnc_vlp_model.py](../../robot_vlp/modeling/gen_cnc_vlp_model.py) and [experment_processing.py](../../robot_vlp/data_collection/experment_processing.py).

## Reproduce

Run from the repository root with the existing `robot-vlp` environment. The script reads the sibling revision-1 WP3 provenance and trace and prints the audit to stdout.

```bash
MPLCONFIGDIR="$PWD/revision_round_2_work/.mpl" \
  ~/miniforge3/envs/robot-vlp/bin/python -B revision_round_2_work/cnc_offset_check/calculate.py
```
