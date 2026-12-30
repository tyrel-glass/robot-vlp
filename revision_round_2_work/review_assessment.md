# Stage 3 independent review · Sensors-117101-2026

**Decision — hold resubmission.** The nine-recording comparison and nominal controls exist. The main acceptance risk is the proposed answer to Reviewer 2’s question about the value of learned fusion. A two-parameter correction estimated on training data reverses the reported position ranking on **all nine** recordings. A separate normalization problem reverses the direction of the incremental ablation in a sensitivity check. Resolve these before choosing the abstract, contributions or conclusion.

I reviewed the 24 November decision and all substantive comments in the sibling paper repository’s `revision_round_2/reviewer_responses.md`, its 17-page `main.pdf` and active TeX inputs, the executed notebook, code, results and all four assessment/draft files. The latest versions I read include the editor’s addendum to `drafting_assessment.md` and the 08:17 updates to both drafts. Below, **plan** and **response** refer to `paper_modifications.md` and `reviewer_response_draft.md`. **R1 code** means the paper repository’s `revision_round_1/analysis/revised_main_concerns.py`. Dataset numbers are one-based and row indices zero-based.

## P0 · Resolve before submitting comparative claims

### 1. A training-only bias correction changes the conclusion

**Reviewer 1 tuning and uncertainty, Reviewer 2 majors 1–2.** The values in plan lines 11–23 and response lines 11, 50 and 56 reproduce for the specified estimators. The comparison leaves a large mean VLP residual uncorrected. R1 code lines 97–105 and 156–204 estimate covariance around the sample mean. The position EKF still consumes raw fixes. The added bias EKF starts at zero bias and decays toward zero (`replay.py:7–31,89–106`). Neither addresses a persistent training-set offset explicitly.

**Independent diagnostic.** I pooled VLP minus Vive centre coordinates over datasets 1–8, obtaining **(−16.172, −25.056) mm**. I subtracted this fixed vector from each VLP position supplied to the position EKF, leaving its initial state, commands, Q, R and scoring unchanged. I reproduced the original paired results with a separate NumPy filter and checked the correction with the project EKF. No live labels entered the offset fit.

| Nine-recording replay | Mean median position (mm) | Mean P90 position (mm) | Mean median heading (°) | Mean P90 heading (°) |
|---|---:|---:|---:|---:|
| Archived weights, 20-row LSTM | 27.00 | 46.98 | 3.15 | 7.99 |
| Published position EKF formulation | 43.91 | 53.38 | 1.71 | 4.74 |
| Position EKF with fixed offset removed | **18.15** | **28.13** | **1.70** | **4.75** |

The LSTM minus EKF mean paired position-median difference moves from **−16.92 mm** (95% run bootstrap −20.00 to −13.69) to **+8.84 mm** (+5.55 to +12.15). I used sorted run names, 10,000 paired draws of nine runs with replacement, NumPy seed 33 and percentile endpoints for the new contrast. The analogous original heading contrast is +1.44° (+0.78 to +2.41°). On Table VII’s dataset 10 rows 19–318, the offset-corrected EKF median is **12.34 mm**, compared with 24.40 mm originally and 17.83 mm for the LSTM. Refitting the offset inside each eight-run training fold yielded **19.91 mm** mean median in fold-local LORO.

Reproduction from the work directory with the notebook environment, using the same raw units as the code:

```python
from replay import *
fit = [runs[i] for i in range(8)]
q, R = r.estimate_covariances(fit)
b = np.vstack([g[vlp].to_numpy() - g[truth[:2]].to_numpy() for g in fit]).mean(0)
ix = np.arange(20, 320)
for name, raw in live.items():
    f = initialized(raw)
    f[vlp] = f[vlp] - b
    p = kalman(f, r.POSITION_EKF, q, R)
    print(name, record(f, p[ix], ix, name, "EKF").position_mm.median())
```

**Action.** Retain the original baselines. Add this post hoc control and paired intervals to the reproducible pipeline, including fold-local fitting. Check mean correction for the window and bias estimators too. Investigate frame registration as a possible contributor. The offset’s cause is unresolved. Revisit capture conclusions under the same control. On the existing splices I reproduced the original EKF traces and obtained corrected recovery counts of 43, 47 and 49 out of 50, with terminal median position errors of 14.63, 15.89 and 16.49 mm in translation, rotation and combined order. These review diagnostics require integration and verification under the final protocol. They do not establish a universal ranking. The present evidence supports a feasibility and failure-mode study. It does not establish a position benefit that justifies the LSTM’s extra cost.

### 2. The incremental ablation is confounded by a constant feature

**Reviewer 2 major 3.** `setup_analysis.py:33–42,54–61` keeps commanded turn, removes absolute encoder pose, and inserts step distance into channel 6 (zero-based). Every fit-row distance is 0.1117635663 m. Every live increment after startup is 0.1117552879 m. The saved incremental model’s normalization layer has mean ≈0.1117482 m and variance ≈2.36 × 10⁻¹⁰ m² in this channel. Direct layer evaluation maps the constant training value to about **1.000** and the live value to **0.461**. Row 0 is outside every scored live window.

Using the saved weights, I reproduced **46.36 mm / 8.05°**. Setting only that channel to the training constant at inference on the same windows gave **28.43 mm / 4.48°**, versus the matched full model’s 31.62 mm / 4.73°. The tiny physical change is amplified by preprocessing. The claim that incremental odometry hurts both metrics is unsafe.

**Action.** Drop the invariant distance or centre and scale it using a physically meaningful fixed scale. Refit a matched variant, verify normalized ranges and regenerate intervals and the drift figure. State precisely which increments remain. A true window-relative trajectory is another option. Do not promote the diagnostic substitution as a trained result.

### 3. Separate the deployed history from the replay history

**Reviewers 1 and 2, live comparisons and recovery.** `notebooks/exploratory/robot_control.ipynb`, cell 30 (zero-based), starts inference at 20 rows and slices the last **25**. R1 code lines 119–134, the manuscript’s chosen training length and the new replay use **20**. I passed the logged eight features through the archived normalization, recurrent and output layers with unchanged weights. Growing the history from 20 to 25 and then retaining 25 reproduces logged positions within 0.0003 mm across all nine recordings and the three plotted physical capture files. Fixed 20-row inference on live rows 24–319 differs from logged predictions by up to **29.03 mm**. On rows 20–319 the logged LSTM averages 27.97 mm / 3.33° in per-run medians.

All nine first rows are all-zero initializers, as in `init_df()`. Calling this a measured common Vive pose (assessment, plan line 19, response line 50) is inaccurate. The traces also contain populated EKF estimates. The revised comparison EKFs were evaluated offline. Avoid the broader claim that no EKF ever ran live (response line 17). The stored notebook contains exploratory controller code and does not prove exact firmware or controller provenance for every run.

**Action.** Document the known origin, startup, training, logged inference, physical captures and fixed-window replays separately. Keep the 20-step comparison, add the logged-history sensitivity, and identify the actual history used in any compute estimate. Keep Table VI’s closed-loop runs as demonstrations. Remove comparative controller claims and qualify the unmatched sustained crossovers in `navigation_performance.tex:109–136,242–278`.

### 4. The splice labels measure a pose jump before accounting for motion

**Reviewer 1 recovery, Reviewer 2 major 4.** R1 code lines 942–985 classify the difference from pose at `pre` to pose at `source`. Lines 1033–1048 then apply the turn and full forward increment **into** `source` from the pre-splice encoder state. The nominal control instead continues at `pre+1`. The saved fractions answer a reproducible splice question, but the unobserved disturbance need not match the named class.

I verified all 150 stored selection distances and angles. As a diagnostic, propagate the **true** pre-pose by the first supplied turn and distance, then compare that expected pose with the true source pose using wrapped angular error. Only **1/50 translation, 0/50 rotation and 9/50 combined** events still meet the respective selection bounds under this definition. The rotation group’s median translational discrepancy is **112.9 mm** despite the <50 mm selection bound. This is an alternative physical interpretation, not a counting error.

**Action.** Define the instant of capture. For an instantaneous relocation, join the pre-pose to the source pose with zero intervening encoder motion and resume increments at source + 1, or select events on motion-compensated discrepancies. Recompute matched controls, recovery and all-event endpoints, compare with the original protocol and explain the unavoidable change of subsequent trajectory. Otherwise restrict claims to raw recorded-pose jumps and explicitly give the effective disturbances. Avoid causal claims about isolated physical rotations or translations.

## Validated evidence and corrections to use now

### Recovery is available and correctly counted

The current plan line 37 and response line 68 have the right ranges. Response line 19, plan line 62 and `drafting_assessment.md:8` still say the baseline is missing or needs calculation. Replace those notes. I recomputed every five-step window and terminal median from `results/recovery_trace.csv`, checked all 600 event × estimator × condition summaries against `recovery_by_event.csv`, and checked the original Table VIII fractions. Each cell uses 50 events. Pairs below are **LSTM / original position EKF**.

| Selected class | Nominal failures | Splice failures | Splice recovery | Terminal position (mm) | Terminal heading (°) |
|---|---:|---:|---:|---:|---:|
| Translation | 0 / 1 | 20 / 8 | 60% / 84% | 29.56 / 39.32 | 6.84 / 2.95 |
| Rotation | 1 / 3 | 27 / 7 | 46% / 86% | 29.52 / 42.43 | 11.15 / 1.76 |
| Combined | 0 / 1 | 21 / 5 | 58% / 90% | 33.05 / 40.96 | 9.06 / 1.99 |

Nominal non-recovery is **0%, 2%, 0%** and **2%, 6%, 2%** respectively. Success means any five consecutive samples strictly below both 50 mm and 10° within offsets 0–49. The recorded time is the first qualifying sample, confirmed four samples later. Label the curve accordingly (`report.py:60–69`). Terminal errors are medians at offset 49 over **all** events, distinct from within-event medians and recovered-only residuals. Segments overlap and reuse nine runs. Nominal windows share the pre-boundary history, not the post-boundary path. See `sensitivity.py:60–93` and notebook execution 4.

The physical rotation figure uses `rnn_catputre_rotate.csv` (spelling as saved), rows 55–79, per `navigation_plots_lstm_only.ipynb` cell 40. Peak absolute wrapped error is **76.89° at row 63**, supporting “about 80°” in `live_capture.tex:61–63`. The separate 180° capture file is not this figure. Keep n=1 per disturbance and foreground failures in both abstract and conclusion.

### Tracker offset is resolved. Room alignment remains consequential.

**Reviewer 1 second comment numbered 3, Reviewer 2 major 7.** The revised plan line 45 and response line 29 are correct. `Experimental_setup.tex:218–225` incorrectly equates the yaws. In `robot_vlp/data_collection/experment_processing.py:124–128` and `read_vive_gt()`, robot heading θ = wrap(tracker yaw ψ + π). With u(a) = (sin a, cos a) and room coordinates (Vive x, Vive z), centre = tracker + 0.070 u(ψ) = tracker − 0.070 u(θ). I checked all 13,186 processed rows to floating-point precision. **Do not flip the implementation or regenerate labels solely for this notation change.** Remove stale sign warnings in response lines 3 and 13 and drafting assessment line 7.

For 3,387 turns above 320 counts I reproduced the forward-motion-adjusted estimator in `sensitivity.py:29–41`. Per-run median offsets were 69.58–70.06 mm, pooled median **69.73 mm**. The addendum’s 69.66 mm needs a specified alternative aggregation or replacement. Per-run median residuals are 3.39–4.10 mm versus 260.46–268.05 mm with the sign reversed. The 180° convention does not measure residual mounting yaw. Signed medians of straight-motion bearing minus robot heading range from **−1.99° to −1.77°** using the script’s straight-step mask. Report this systematic discrepancy as a motion check, with slip and alignment confounded. Assess sensitivity before interpreting small heading differences.

**Separate reference issue.** `communication.py:244–327` forms H = XᵀY for centred source and target rows, then left-multiplies column poses by U Vᵀ. The least-squares column rotation uses V Uᵀ with reflection correction. I reconstructed the archived map and both in-sample RMS ranges from the three raw CAL points per dataset. The script sums **three coordinates** (lines 43–44), whereas the updated response calls them planar.

| Three-point fit across ten navigation datasets | Archived (mm) | Alternative (mm) |
|---|---:|---:|
| 3D RMS as implemented | 2.74–16.77 | 1.19–2.66 |
| Planar x,z RMS recomputed independently | 1.00–2.71 | 1.19–2.66 |

Plan line 47 has the wrong archived minimum. Response line 86’s alternative range happens to hold in the plane too. Report both frames on like axes, with per-run residuals. Avoid interpreting the largest 3D residual as planar error or either fit as independent positioning accuracy. The alternative changes the dataset 10 fixed-prediction median gap from 6.58 to 6.49 mm as stated. It scores rows 20–319 with anchor 19, whereas Table VII scores 19–318. I checked that shifting the archived interval leaves the reported medians unchanged. Align indices for the final sensitivity. Dataset 7’s median centre shift is 2.82 mm. These ten calibrations cannot certify the nine live recordings. Establish the live calibration linkage or disclose its limits. If adopting a corrected frame, propagate it through affected targets, initialization, calibration, covariances, fitting and scoring. Otherwise justify retaining the archive and bound sensitivity beyond one fixed-prediction run.

### Step SD is settled. Calibration provenance and motion shift still matter.

The corrected **≈1.4 mm SD** in response line 86 and plan line 49 is supported. Replace “runs 8 and 9” in response line 36 and plan line 49 with **pooled datasets 1–8 and 1–9**. After dropping missing distances and excluding values beyond 3 IQR outside the quartiles, sample SDs are 1.394 mm (12,059 steps) and 1.404 mm (12,732). The latter mean of 0.1117635663 m reproduces 39.81619544 counts/cm in `experment_processing.py:20`. The earlier executed `robot_vive_vlp_exploration.ipynb` cells 4–5 pool all ten and give 1.412 mm using NumPy SD. No calculation checked supports reclassifying 0.15 mm as SE. State the filter, sample and units, and remove the old precision inference in `training_data.tex:68`.

The 1–9 directional regressions in that notebook also reproduce the two stored turn equations. Correct `navigation_performance.tex:3–5` on encoder calibration, keeping the 1–8 covariance and LSTM weight fits separate. For Reviewer 1’s live question, `robot_control.ipynb` cell 30 sends MOVE ≈445.2, uses inverse directional fits for turning and integrates a fixed 0.1117552879 m. I recovered that distance from **all 3,880 live encoder differences**. The CSVs substantiate the integrated step, not each transmitted or executed count. Report that distinction. Comparing within-run transitions for training 1–8 (12,142) and live scored rows (2,700), median Vive centre displacement is **111.84 vs 110.99 mm**. Absolute commanded turns ≥1° occur on **29.3% vs 55.0%** of transitions. Similar steps coexist with a substantial change in turning frequency. Add per-path/controller breakdowns.

## P1 · Major acceptance risks and fixes

1. **LORO and drift (Reviewer 2 majors 1 and 3).** The ten isolated folds have eight fit runs, a rotating validation run and a disjoint test run. Across 12,996 scored windows per estimator (row 19 through each run’s end), the response’s fold-local means are correct. LSTM vs original EKF median position is 37.60 vs 32.45 mm, heading 6.37 vs 1.59°, P90 position 84.83 vs 47.51 mm and P90 heading 15.81 vs 3.75°. LSTM wins 5/10 position medians, 1/10 position P90s and 0/10 heading medians. Fold 4 contributes a +69.29 mm median gap. Omitting it changes the average gap from +5.15 to −1.98 mm. Keep it and show all folds. Eight isolated fits and all four ablations reach 40 epochs. Extend matched training toward convergence, check seed sensitivity and disclose prior hyperparameter selection on these data. This is fixed-architecture cross-validation, with no nested search. Notebook execution 6 displays the archived-coefficient table (35.61 vs 32.45 mm), so display the isolated table explicitly.
2. **The drift figure lacks the distribution.** `report.py:116–130` draws a single training P90 line. Live maximum is 449.09 mm, below training P90 of 810.99 mm. No scored live sample tests that tail. Plot training and evaluation histograms or ECDFs, bin counts and archived-model errors alongside the variants. Reintegrating with `isolated_fold_manifest.csv` gives a useful stress case. In fold 4, 1,265 of 1,723 test windows exceed its own fit-set P90 of 375.3 mm. LSTM median error is 140.2 mm above versus 26.0 mm at or below it. Show all folds and avoid causal interpretation. A drift percentile alone does not establish input-range exceedance.
3. **Comparator scope (Reviewer 2 major 2).** `replay.py:33–57` uses 20 states with a carried estimate at j and 19 fresh VLP factors. The boundary already incorporates earlier history. Specify the soft prior, regularization, single linearization and solver convergence checks. The bias model uses travelled distance (length 0.14146 m, assumed 75/25 split with isotropic bias variance), so revisiting a location does not restore its learned bias. Add a fit-only position-dependent residual map or spatial covariance model evaluated at a causal estimated location, or explicitly acknowledge partial coverage. Report the 605-trial asymmetry and lack of calibrated LSTM uncertainty. Host medians of 6.54 ms for the window fit, 2.96 ms batched LSTM and 0.06–0.16 ms for EKFs reproduce. They cannot establish online latency or board performance.
4. **Ablations and feature definitions (Reviewer 2 major 3).** Matched VLP-only sequences improve position by 6.64 mm (variant minus full interval −8.62 to −4.85) but worsen heading by 1.63° (+0.64 to +2.60). Removing both VLP angle features gives intervals crossing zero for both medians. Separate this sequence-only result from single-fix VLP and from the archived LSTM. R1 code lines 50–82,119–134,627–667,1026–1030 and public `03_rnn_training.ipynb` cell 2 establish the inputs. NaNs in all eight channels become raw zeros before normalization, with no mask to distinguish real zeros. In the processed runs VLP heading is missing at row 0 and its change at rows 0–1. The final training crop of 20 from 25 excludes those startup rows. Course uses atan2(Δx,Δy), targets use sine/cosine, and decoding uses atan2(sine,cosine). Reintegrated headings and evaluation differences wrap to [−π,π). Original degree normalization uses (−180°,180°]. Commanded turn inputs are not universally wrapped and reach 180.67°.
5. **Fingerprint density (Reviewer 1 scope, Reviewer 2 major 6).** Plan line 41 conflates two evaluations. I reproduced the matched 25/50/100 mm CNC medians 22.33/23.76/23.94 mm from saved models and scalers on 528 survey-2 points with zero exact coordinate overlaps. The VLP and frozen-LSTM navigation values in the draft match **dataset 10, rows 20–319**, initialized at row 0. The archived 25 mm model used survey 2 for stopping (`Experimental_setup.tex:161–171`). The new fits use 1,213/319/88 survey-1 training points but all 304 dense holdout points for stopping (`sensitivity.py:105–127`), of which only 80/22 are on the 50/100 mm grids. Disclose the extra labels. For a sparse-survey cost claim, restrict stopping to each spacing or fix training duration independently. Retain the single-phase, frozen-fusion and small-room qualifications.

## P2 · Draft and submission checks

- **Novelty, Reviewer 2 major 5.** The PDF and Table I identify [23] as [Amsters et al.](https://www.mdpi.com/1424-8220/19/23/5198) and [19] as [Chew et al.](https://www.mdpi.com/2079-9292/13/2/368). The former fused photodiodes and odometry with an IEKF and used an external reference. The latter used VLP position and CNC orientation. Distinguish the closed-loop differential-drive demonstration, motion-derived course, independent Vive scoring and learned sequence comparison in combination. Revise “among the first” in `intro.tex:17`. Do not group both papers as wheel-odometry fusion. The older local `main.bbl` numbering differs from the PDF.
- **Literature.** Connect [IONet](https://doi.org/10.1609/aaai.v32i1.12102) to learned odometry and [KalmanNet](https://doi.org/10.1109/TSP.2022.3158588) to learned filtering. Discuss learned covariance and differentiable filters as untested alternatives. Use [Vive Tracker validation](https://www.mdpi.com/1424-8220/21/5/1622) and [Vive reference-frame testing](https://journals.sagepub.com/doi/10.1177/2041669517708205) for context without transferring published accuracy to this rig.
- **Consistency.** `main.tex:47` already states 1.0 × 0.9 m and stop-and-measure. Retain it. Delete the broken self-comparison in plan line 21 and count four fusion comparators there. Give the LORO reversal, ablation limitations and capture failures prominence alongside replay. Keep the 6.6 mm Table VII contrast distinct from the nine-recording bootstrap. Whole-run intervals describe this 3-path × 3-controller sample with one run per cell. They cannot supply repeated closed-loop evidence.
- **Editor.** Both recommendations say minor changes, but Reviewer 2 marked technical soundness “No” and the editor requires a full new review. Mention Sensors-117101-2026, retain the point-by-point mapping (label Reviewer 1’s duplicated 3 as 3a/3b), replace promises and brackets with completed changes and final page/table references, and underline or highlight changes. Merge capture sections, move repeated caveats to Limitations and shorten edge estimates. About 14 pages is the reviewer’s target. Verify the rebuilt marked manuscript.

**Audit boundary.** `verify_outputs.py` passed. I checked all 41 recorded input hashes, eight executed code cells, 18,900 paired rows, per-run trace summaries, bootstrap contrasts, recovery windows, calibration geometry and selected saved-model inference. I did not refit the neural networks. The independent sensitivity checks above were run in memory. Preserve their original comparators and add versioned outputs before citing new numbers. No draft or manuscript was edited in this review.
