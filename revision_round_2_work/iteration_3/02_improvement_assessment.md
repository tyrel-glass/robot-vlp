# Iteration 3 improvement assessment · Sensors-117101-2026

Proceed with manuscript revision using the closed-loop demonstration and paired estimator evaluation. Submission remains pending application and verification of the proposed manuscript edits, highlighting and page count.

## Ten held-out runs

The ten cyclic folds each reserve one run for testing, its successor for stopping and eight for fitting. We fitted the full and incremental variants with seed 2026, batch 32, cap 222, patience 15 and restored best weights. Encoder calibration, normalization, EKF covariances and VLP offsets use the eight fit runs only. A shared row-zero reference pose initializes odometry and both EKFs, with scoring from row 19. Equal-weight means of held-out run medians were 37.28 mm / 5.10° for the full LSTM, 25.09 mm / 3.14° for the incremental LSTM, 32.45 mm / 1.59° for the original position EKF, and 19.91 mm / 1.59° for the calibrated position EKF. The archived batch-128, 40-epoch sensitivity yielded 37.60 mm / 6.37°. The fixed architecture reflects the prior 605-trial search, and hyperparameter selection was not nested within these folds. This is a single-seed, same-room comparison. The full variant selected epochs 2–132, stopped at epochs 17–147, and reached the cap in 0/10 folds. The incremental variant selected epochs 41–114, stopped at epochs 56–129, and reached the cap in 0/10 folds. The calibrated EKF had lower position medians in 9/10 folds against the full LSTM. The largest run median for the full LSTM was 104.71 mm on fold 4. The calibrated EKF had lower position medians in 9/10 folds against the incremental LSTM. The largest run median for the incremental LSTM was 44.80 mm on fold 7.

| Method | Folds | Position median (mm) | Position P90 (mm) | Heading median (°) | Heading P90 (°) |
| --- | --- | --- | --- | --- | --- |
| LSTM full | 10 | 37.28 | 71.43 | 5.10 | 13.25 |
| LSTM incremental | 10 | 25.09 | 47.23 | 3.14 | 8.32 |
| Position EKF | 10 | 32.45 | 47.51 | 1.59 | 3.75 |
| Calibrated position EKF | 10 | 19.91 | 34.09 | 1.59 | 3.74 |
| LSTM short budget | 10 | 37.60 | 84.83 | 6.37 | 15.81 |

Values are equal-weight means of run summaries. The archived short fit reached the cap in eight folds and selected the cap in three. Its mean position comparison with the original EKF reverses in a diagnostic excluding fold 4 (30.87 vs 32.85 mm), which is why all folds belong in the primary comparison. [Per-run medians and P90s](results/loro_by_run.csv) · [Split manifest](results/fold_manifest.csv).

| Fold | Variant | Best epoch | Stopped epoch | Cap hit |
| --- | --- | --- | --- | --- |
| 1 | full | 127 | 142 | False |
| 1 | incremental | 94 | 109 | False |
| 2 | full | 70 | 85 | False |
| 2 | incremental | 53 | 68 | False |
| 3 | full | 2 | 17 | False |
| 3 | incremental | 88 | 103 | False |
| 4 | full | 64 | 79 | False |
| 4 | incremental | 79 | 94 | False |
| 5 | full | 42 | 57 | False |
| 5 | incremental | 41 | 56 | False |
| 6 | full | 85 | 100 | False |
| 6 | incremental | 62 | 77 | False |
| 7 | full | 57 | 72 | False |
| 7 | incremental | 114 | 129 | False |
| 8 | full | 83 | 98 | False |
| 8 | incremental | 69 | 84 | False |
| 9 | full | 67 | 82 | False |
| 9 | incremental | 60 | 75 | False |
| 10 | full | 132 | 147 | False |
| 10 | incremental | 91 | 106 | False |

## Encoder support and drift

The full model's actual float32 encoder x/y coordinate channels determine the fit extrema. A held window leaves range if any one of its 20 rows leaves either channel's fit range. The incremental model is scored on the same windows. Endpoint drift is the Euclidean encoder-to-Vive distance at the endpoint. All 1,442 range excursions occurred in folds 2 and 4, while just 19 endpoints exceeded their fold's maximum fit drift. In fold 2, the full LSTM position median changed from 26.59 to 57.10 mm and the incremental LSTM position median changed from 19.22 to 19.27 mm. In fold 4, the full LSTM position median changed from 19.58 to 137.06 mm and the incremental LSTM position median changed from 17.85 to 19.33 mm.

| Fold | Held windows | Outside x/y | Above P90 | Above max | Fit P90 (mm) | Fit max (mm) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1666 | 0 | 0 | 0 | 873.88 | 1278.40 |
| 2 | 1708 | 182 | 45 | 1 | 885.28 | 1260.48 |
| 3 | 1503 | 0 | 266 | 0 | 349.81 | 1216.66 |
| 4 | 1723 | 1260 | 1265 | 18 | 375.33 | 1197.08 |
| 5 | 1041 | 0 | 0 | 0 | 869.60 | 1283.72 |
| 6 | 1479 | 0 | 0 | 0 | 872.11 | 1289.97 |
| 7 | 1140 | 0 | 0 | 0 | 887.32 | 1291.03 |
| 8 | 1738 | 0 | 1 | 0 | 873.17 | 1284.41 |
| 9 | 663 | 0 | 0 | 0 | 821.55 | 1284.54 |
| 10 | 335 | 0 | 0 | 0 | 839.86 | 1289.77 |

| Fold | Method | Outside | Windows | Position median (mm) | Position P90 (mm) | Heading median (°) | Heading P90 (°) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | Position EKF | False | 1526 | 36.59 | 51.93 | 1.32 | 3.63 |
| 2 | Position EKF | True | 182 | 33.77 | 53.59 | 1.71 | 4.44 |
| 2 | Calibrated position EKF | False | 1526 | 16.13 | 31.55 | 1.32 | 3.62 |
| 2 | Calibrated position EKF | True | 182 | 15.62 | 36.24 | 1.71 | 4.44 |
| 2 | LSTM full | False | 1526 | 26.59 | 57.36 | 2.69 | 8.93 |
| 2 | LSTM full | True | 182 | 57.10 | 116.08 | 15.38 | 30.00 |
| 2 | LSTM incremental | False | 1526 | 19.22 | 39.49 | 3.10 | 8.58 |
| 2 | LSTM incremental | True | 182 | 19.27 | 42.40 | 2.61 | 8.05 |
| 4 | Position EKF | False | 463 | 26.05 | 36.03 | 1.74 | 4.92 |
| 4 | Position EKF | True | 1260 | 29.97 | 41.68 | 2.53 | 4.99 |
| 4 | Calibrated position EKF | False | 463 | 10.70 | 22.52 | 1.72 | 4.92 |
| 4 | Calibrated position EKF | True | 1260 | 11.75 | 24.38 | 2.53 | 4.99 |
| 4 | LSTM full | False | 463 | 19.58 | 37.29 | 1.91 | 5.60 |
| 4 | LSTM full | True | 1260 | 137.06 | 219.41 | 26.46 | 50.20 |
| 4 | LSTM incremental | False | 463 | 17.85 | 36.37 | 2.32 | 6.55 |
| 4 | LSTM incremental | True | 1260 | 19.33 | 37.72 | 2.53 | 6.70 |
| 2 | LSTM short budget | False | 1526 | 28.16 | 58.32 | 3.51 | 10.98 |
| 2 | LSTM short budget | True | 182 | 63.61 | 136.14 | 10.03 | 30.35 |
| 4 | LSTM short budget | False | 463 | 26.04 | 50.35 | 3.11 | 7.93 |
| 4 | LSTM short budget | True | 1260 | 139.93 | 357.60 | 37.19 | 64.60 |

Fold 4's above-P90 endpoints are exactly rows 477–1741. Drift and elapsed motion are confounded. Live encoder drift stays below the archived training P90 of 811 mm. Window overlap and the concentration of excursions in two folds limit inference. [Drift folds 1–5](figures/held_drift_1_5.pdf) · [Drift folds 6–10](figures/held_drift_6_10.pdf) · [Range strata](figures/held_input_range.pdf).

## Calibration provenance

The means below use finite VLP-minus-Vive position pairs in the fit or held-out recordings. Corrections subtract the fit mean only. Run 7 is the only held-out run with a positive mean x residual (+18.04 mm) and is the only fold where the archived short LSTM beats the calibrated EKF on median position. The sign change describes offset instability and does not establish its cause.

| Fold | Fit x (mm) | Fit y (mm) | Held x (mm) | Held y (mm) |
| --- | --- | --- | --- | --- |
| 1 | -13.08 | -22.10 | -31.50 | -34.36 |
| 2 | -13.94 | -24.39 | -15.07 | -29.95 |
| 3 | -13.39 | -25.80 | -27.88 | -20.74 |
| 4 | -15.31 | -25.70 | -18.19 | -21.89 |
| 5 | -15.84 | -26.07 | -15.39 | -19.53 |
| 6 | -19.52 | -23.24 | -14.90 | -18.60 |
| 7 | -19.70 | -24.26 | 18.04 | -45.85 |
| 8 | -16.41 | -26.79 | -14.54 | -13.32 |
| 9 | -16.17 | -25.06 | -7.42 | -20.98 |
| 10 | -13.32 | -23.40 | -15.34 | -19.59 |

Each offline log has three calibration points, all used for fitting. Archived planar RMS is 1.00–2.71 mm. The candidate exp2_0.csv has planar RMS 4.99 mm with the archived rotation and 4.92 mm with its transpose. The controller notebook comments out this filename and no verified mapping to the nine live recordings was found. Dataset 10 rescoring kept predictions fixed. Its position gap moved from 6.58 to 6.49 mm, with the row-19 anchor included. The straight-motion discrepancy near −2° combines tracker, mounting and motion effects. Robot heading equals wrapped tracker yaw plus π. Subtract 70 mm along that heading to recover the axle midpoint. The archived runs 1–9 distance fit retained 12,732 steps with sample SD 1.404 mm. MOVE 445.2 is a request and 0.1117553 m is the live nominal conversion. Commands turning by ≥1° were 29.3% in runs 1–8 and 55.0% in live scored logs. [Raw-point provenance](results/calibration_provenance.csv) · [Verified literature](literature.md).

## Paired estimation and recovery

The deployed LSTM's paired position difference was −15.95 [−19.30, −12.52] mm versus the original position EKF and +9.81 [6.24, 13.48] mm versus the calibrated position EKF. These 95% intervals resample nine recording pairs. Fixed 20-row LSTM minus calibrated 20-step replay was +8.31 [4.68, 11.99] mm and +1.48 [0.81, 2.51]°. The window prior carries earlier information and the LSTM input contains accumulated pose. Recorded controller outcomes and same-trajectory estimation answer different questions. The paired recordings give no accuracy justification for the added LSTM computation over the calibrated EKF here. [Paired contrasts](results/paired_replay_contrasts.csv).

Simulated rotation and combined LSTM non-recovery were 58% and 62%. All-event horizon medians were 46.27 mm/8.43° and 49.64 mm/11.82°, respectively. The calibrated EKF gave 15.60 mm/1.90° and 17.57 mm/1.64°. The analysis retains three physical examples and 50 simulated captures per class as distinct evidence. The latter reuse nine recordings.

## Limits and disposition

The new fits assess one fixed architecture and one seed with overlapping fit splits. The earlier architecture search and CNC front end are inherited. The testbed and reference calibration limit transfer and precision claims. Independent live calibration, executed counts, repeated controller trials, comparative online latency, cross-room performance and sparse-only stopping remain unverified. The [manuscript plan](paper_modifications.md) and [point-by-point draft](reviewer_response_draft.md) are proposed edits for author review. The archived results and manuscript sources are retained.
