# Independent review of the proposed second revision

**Recommendation — hold the comparative claims for another analysis pass.** Both reviewers selected minor changes, but Reviewer 2 marked technical soundness “No” and identified three priorities. The paired replay substantially addresses the first. The stronger comparators and the ablation still change the scientific interpretation. The editor requires a full review. The strongest current contribution is the closed-loop demonstration and a comparison of where the estimators succeed or fail.

I read the [decision and reviewer comments](../../../Sensors-103366-2026-revision-1/revision_round_2/reviewer_responses.md), the manuscript TeX, [revision plan](../paper_modifications.md), [response](../reviewer_response_draft.md), [prior review](../review_assessment.md), notebook generation code, analysis modules and saved outputs. The checks below use existing data and weights. They are diagnostics for the next notebook run. I did not retrain networks or generate revised recovery rates.

## 1. Rebuild the paired comparison around calibration

**R1.1, R1.3a, R2.1–2.** I reran the position EKF with the same Q, R, initial state and live indices 20–319. Pooling VLP minus Vive centre over datasets 1–8 gives (−16.172, −25.056) mm. Subtracting this vector from measured fixes gives the following means of nine per-recording median position errors.

| Estimator | Error (mm) |
|---|---:|
| Single VLP fix | 50.04 |
| Single fix with training offset removed | 33.34 |
| Original position EKF | 43.91 |
| Position EKF with training offset removed | 18.15 |
| Archived LSTM, 20 samples, saved replay | 27.00 |
| Logged LSTM outputs | 27.97 |

The calibrated EKF beat the logged LSTM on every recording. Dropping each training run in turn **only from the offset fit** yielded 17.11–20.07 mm for the same EKF. Individual training-run mean x residuals range from −31.5 to +18.0 mm. Treat this as an exploratory global calibration with unresolved physical origin. The small improvement on dataset 10 in the submitted abstract and the larger gain in the proposed abstract both depend on baseline choice.

1. Preserve raw results and add the training-mean control to VLP, position EKF, bias EKF and window fit. Keep the archived LSTM on its native input distribution. Fit offsets anew inside each LORO fit split. Include calibrated EKF in recovery. Save run contrasts and common bootstrap draws for all outcomes, including P90. Declare the additional analysis post hoc. Use all nine per-run rows and describe the 3 × 3 path/controller design with one recording per cell. A run bootstrap cannot quantify repeated controller performance.
2. R2 asks for spatial correlation. The current bias state decays by distance travelled even on revisiting a location. Add a training-only residual field, for example kernel regression of centred residuals against room coordinates with bandwidth selected by held-out training runs. Evaluate at the causal predicted pose and estimate remaining measurement covariance on out-of-run residuals. Compare against the constant correction to isolate spatial benefit. Document any approximation to the measurement Jacobian and behavior outside support.
3. The moving window in [replay.py](../replay.py#L33) carries a posterior at the first state and uses 19 new fixes. For the requested matched history, carry the prior from immediately before the 20 observations and include all 20 measurement factors. State how much earlier information each estimator receives via its initial state or accumulated encoder pose. Convergence is a lower priority. I checked 891 solves on rows 1–99 of each recording. All returned LSQR status 2 within 139 iterations, and raising the limit to 1,000 gave identical endpoint positions. Log status for the full run.
4. Compare online batch-one inference and update costs under the same host and timing protocol if making latency claims. The present batched measurements support throughput only. State explicitly whether the measured gains justify the computational cost. Current evidence gives no general accuracy justification over a calibrated EKF.

## 2. Repair the ablation and strengthen the ten-fold evaluation

**R2.1, R2.3.** I reproduced 46.36 mm / 8.05° for the saved incremental network. Replacing only the step-distance channel with 0.1117635663 m on identical live windows produced 28.43 mm / 4.48°. The full control scored 31.62 mm / 4.73°. This reverses both rankings. The 8.28 micrometre step difference is amplified by the normalization of a nearly invariant feature.

- Refit using local motion increments with fixed distance omitted, or integrate a 20-row trajectory in a local frame starting at zero. Record feature ranges before and after normalization. Keep a matched full control, VLP-only sequence and no-VLP-angle fit. Use fresh checkpoint names keyed to inputs and training configuration. [setup_analysis.py](../setup_analysis.py#L45) silently reuses existing files by label.
- All four ablations and eight isolated folds reached 40 epochs. Extend the shared schedule with validation stopping, report best epochs and repeat at least the matched ablations across seeds if practical. Report all folds, especially fold 4 with LSTM median 98.13 mm and P90 314.87 mm. Distinguish fixed-architecture evaluation from nested model selection. Display the fold-local table in the notebook where the archived-coefficient table now appears. Document training windows starting at row 19 here versus the original crop from 25 rows.
- Show actual training and replay drift distributions with bin counts and archived LSTM error. The training P90 marker at 811 mm lies beyond the live range. Include fold-local drift plots for the held-out navigation runs. Report which observations exceed training support and distinguish this from exceeding a percentile.
- Explain raw zero filling before normalization, lack of a missingness mask, startup angle availability, atan2 argument order and wrap conventions. The retained incremental input at channel 4 is commanded turn. Removing absolute encoder channels also removes accumulated orientation.

## 3. Define capture timing before selecting events

**R1.2, R2.4.** The old splice retains the increment into source row s. For relocation immediately before that command, the recorded starting pose of the command is row s−1. I compared Vive pose at prefix end p with pose at s−1, using the existing distance and wrapped angle bounds. This timing differs from the previous review’s alternative of applying the command at the old pose first.

| Original class, 50 each | Still in class | Median displacement (mm) | Median absolute turn (°) |
|---|---:|---:|---:|
| Translation | 0 | 78.2 | 8.5 |
| Rotation | 0 | 111.4 | 87.0 |
| Combined | 11 | 148.6 | 90.2 |

**Feasible implementation.** Select p and relocation pose j with p ≥ 19, j−p ≥ 21 and j+1 < recording length − 70. Apply the existing thresholds and scores to p and j. Pass source index j+1 into the existing selector and splice builder. The first command is now the measured transition out of j. The relocation itself generates no encoder increment or artificial stationary VLP sample. I ran candidate selection under these bounds and obtained 50 events per class across all nine recordings with the existing spacing and per-run caps. Check actual jump bounds, identical prefix predictions and command continuity for every selected event. Recompute VLP course across the join.

Rerun the matched nominal continuations from p+1, report nominal failures, event failures and all-event errors at offset 49. Plot recovery confirmed at the fifth qualifying step. Include the old protocol as sensitivity and distinguish nominal continuation from the changed post-capture path. The old 150 events contain only 146 unique nominal starts and 147 unique suffix starts. Keep physical captures as single demonstrations. Remove the stale “baseline missing” note in R1.2 and plan checklist item 2. Existing nominal rates in R2.4 belong to the original protocol.

## 4. Reconcile live and offline methods

- **R1.3b, R2.7.** Correct Experimental_setup.tex lines 218–225. Robot yaw is wrapped tracker yaw plus π. Subtract the forward offset using robot yaw. The implementation adds along tracker yaw. Keep the separate rotation-matrix sensitivity explicit. The archived three-point 3D RMS range in calibration.csv is **2.74–16.77 mm**, alternative **1.19–2.66 mm**. The code sums three coordinates. Output planar x,z residuals separately. State which live calibration records can be linked. Score reference sensitivity on the same indices as Table VII, 19–318 with anchor 19, and disclose the zero-error EKF anchor. Show a common post-anchor interval as sensitivity.
- **Yaw check.** For live rows 20–319 with absolute commanded turn below 1°, I found per-run signed median displacement bearing minus robot yaw of −2.10° to −1.84°. This combines mounting, motion and tracking effects. Shifting only the heading reference by −2°, 0°, +2° with predictions fixed gave mean per-run median errors of 3.15°, 3.15°, 4.08° for the archived 20-row LSTM and 2.11°, 1.71°, 2.79° for the original position EKF. Use this as sensitivity only. A physical realignment would also affect the centre calculation.
- **R1.4.** Replace “runs 8 and 9” with pooled datasets 1–8 and 1–9. The latter gives sample SD 1.404 mm over 12,732 retained steps after the three-IQR rule. Correct training_data.tex line 68 and the calibration split in navigation_performance.tex lines 3–5. Controller notebook cell 30 records MOVE 445.2 and integrated distance 0.1117553 m. Differentiate the program from evidence of executed counts. I counted 1,485 turns ≥1° in 2,700 scored live transitions, including 747 of 900 under VLP control and 377 of 900 under LSTM control. Report training and live distributions stratified by controller.
- **History.** The controller starts at 20 and slices up to 25 rows. The first live row is the assigned zero origin. Use “common zero initialization” in place of “common Vive pose” for live replay. Retain 20 for the matched experiment, show logged results separately and restrict statements about offline EKFs to the comparison variants. Update the report generator as well as the drafts.

## 5. Finish the written response

- **R1.5, R2.6.** Survey 2 scores CNC positions. Dataset 10 scores navigation. Document dense stopping labels or restrict them to the subsampled grids. Report 1.73° to 2.52° frozen-LSTM heading degradation alongside 16.77 to 17.46 mm position error. The abstract already states scale and protocol.
- **R2.5 and editor.** Explain [19] and [23] individually, including [23]’s external reference. Verify learned filtering, odometry and Vive citations. Condense repeated path discussion and edge estimates, merge capture sections, and centralize limitations. Check the 14-page target after layout. Map R1’s duplicate 3 to 3a and 3b and retain 4 and 5. Cite Sensors-117101-2026 and provide marked changes against the reviewed version.
- **Release check.** Regenerate the notebook, figures, assessment and two drafts from one versioned result set. Update the hard-coded seven-method and two-estimator checks in verify_outputs.py. Check the three headline contrasts against per-run records and remove pending notes before submission. The next review should verify the calibration fit split, effective capture labels and incremental feature scaling directly from saved outputs.
