# Round 3 critical review — Sensors-117101-2026

**Hold submission.** Iteration 2 supports a closed-loop LSTM demonstration and a paired replay comparison. The active abstract and conclusion still lead with a single 6.6 mm advantage. The most useful remaining experiment combines longer leave-one-run-out (LORO) training with a direct test of encoder input range.

## 1. Repeat all ten folds fairly (R1.3a, R2.1–3)

`iteration_2/evaluate_iteration.py` imports the earlier LSTM predictions. Eight fits reached 40 epochs and folds 2, 4 and 9 selected epoch 40. Removing fold 4 reverses the mean position ranking against the original EKF (37.60 vs 32.45 mm becomes 30.87 vs 32.85 mm). Keep every fold. Retain this short run as a budget sensitivity check.

Train fresh full and incremental models in every fold using iteration 2’s repaired inputs, seed 2026, batch 32, 222-epoch cap, patience 15 and restored best validation weights. Use new checkpoint names. Preserve the cyclic stopping run and eight fit runs for normalization, encoder calibration, EKF covariances and VLP offset. Compare both EKFs on identical rows from index 19 with the same known start at zero-based row 0. Publish best/stopped epochs, run medians and P90s for both errors, and equal-weight run summaries. The architecture reflects the earlier 605-trial search. This evaluates a fixed configuration with limited seed coverage.

## 2. Measure the input excursion directly (R2.3)

I reconstructed encoder coordinates from `isolated_fold_manifest.csv`, verified them against `fold_drift.csv` and joined `folds_trace.csv` by run and index. Only **19 of 12,996** test endpoints exceeded their fold’s maximum fit drift. Yet **1,442** twenty-row windows contained at least one encoder x or y outside that channel’s fit extrema.

| Fold | Windows outside / total | Short-fit LSTM median position error inside → outside |
|---|---:|---:|
| 2 | 182 / 1,708 | 28.16 → 63.61 mm |
| 4 | 1,260 / 1,723 | 26.04 → 139.93 mm |

Plot held-out position and heading errors against drift with fit distributions, P90, maximum and counts. Compare full and incremental predictions on these same windows. Fold 4’s above-P90 rows are exactly indices 477–1741, confounding drift with elapsed motion. Live drift stays below the training P90. Neither comparison isolates causation.

## 3. Bound calibration claims (R1.3b–4, R2.7)

- Correct `Experimental_setup.tex:221–225`. Robot heading is wrapped tracker yaw plus π. Subtract 70 mm along robot heading. The roughly −2° straight-motion discrepancy also includes motion error.
- Each offline log contains only three calibration points, all used for fitting. Archived planar RMS spans 1.00–2.71 mm. The candidate `notebooks/exploratory/exp2_0.csv` gives 4.99 mm archived and 4.92 mm with the transposed rotation. Its filename is commented out in the controller notebook. No verified linkage supports assigning it to the nine live recordings. Report this gap. Dataset 10’s fixed-prediction rescoring cannot establish live accuracy.
- Test offset stability by reporting fit and held-out VLP-minus-Vive means separately. Run 7 alone has positive mean x residual (+18.04 mm) and is the sole fold where the short LSTM beats the calibrated EKF. Keep corrections fit-only. Correct `training_data.tex:68,106` and `navigation_performance.tex:3–5` for the archived runs 1–9 distance fit (sample SD 1.404 mm, 12,732 retained steps). Distinguish requested motion from execution and report ≥1° turns in training versus live logs (29.3% vs 55.0%).

## 4. Use the evidence already available

Report paired LSTM-minus-EKF position differences with 95% recording-bootstrap intervals for original **−15.95 [−19.30, −12.52] mm** and offset-corrected **+9.81 [6.24, 13.48] mm** baselines. Replay gives no accuracy justification for extra LSTM computation or evidence of relative controller performance. Include the direct 20-row comparison and disclose the window prior. Lead with 58% rotation and 62% combined LSTM non-recovery alongside all-event horizon errors. Replace instructions in the response draft with completed changes and highlighted manuscript locations.
