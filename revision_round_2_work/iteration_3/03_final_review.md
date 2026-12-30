# Independent final review of iteration 3

**Proceed to manuscript revision. Hold submission until the active paper and response reflect the evidence.** The three main requests from Reviewer 2 now have credible same-room analyses. The most important result is the reversal after a simple training-derived position correction. The learned system demonstrated closed-loop navigation. On identical recordings the corrected position EKF had lower median position and heading errors than the deployed LSTM in all nine cases. These data give no accuracy justification for extra LSTM computation over that comparator. Relative closed-loop performance remains unknown.

I compared the [decision and reports](../../../Sensors-103366-2026-revision-1/revision_round_2/reviewer_responses.md), [active manuscript](../../../Sensors-103366-2026-revision-1/main.tex), [iteration 2 critique](../iteration_2/01_critical_review.md) and [final review](../iteration_2/03_final_review.md) with this iteration’s critique, assessment, methods, supplement, [edit plan](paper_modifications.md) and [reply](reviewer_response_draft.md). I recomputed results from saved data without retraining, rebuilding the paper or independently validating hardware or external literature.

## 1. Correct the paper and the comparison first

**R1.1, R1.3a, R2.1–2.** The plan sends the paired comparison to `live_navigation.tex`. That input is commented out in `main.tex` lines 61–64. Put it in **navigation_performance.tex**, beside the live comparison. Label the original separate-controller table and crossover plots as descriptive. Replace the single-run emphasis in the abstract and Key Findings, update the contribution bullets and remove the blanket “without retraining” statement opening `additional_analysis.tex`. Keep Table VII only as historical context, with the EKF supplied its first scored pose at row 19. The proposed abstract already handles scale, protocol and recovery well. Identify the baseline correction as post hoc and fitted on other recordings.

I recomputed each recording’s medians from [37,800 replay rows](../iteration_2/results/paired_live_trace.csv), differenced within recording and regenerated 10,000 whole-pair bootstrap draws with seed 2026. Positive differences favor the comparator. These percentile intervals describe variation across the nine observed recordings, one per path/controller cell. They cannot quantify repeated-controller performance or uncertainty in Table VII.

| LSTM minus comparator | Mean position difference in mm [95% interval] | Mean heading difference in degrees [95% interval] |
|---|---:|---:|
| Deployed vs original position EKF | −15.95 [−19.30, −12.52] | +1.62 [0.92, 2.54] |
| Deployed vs corrected position EKF | +9.81 [6.24, 13.48] | +1.64 [0.93, 2.56] |
| Fixed 20 rows vs corrected 20-step estimator | +8.31 [4.68, 11.99] | +1.48 [0.81, 2.51] |

I independently estimated the pooled runs 1–8 VLP-minus-Vive offset (−16.172, −25.056 mm), process and measurement covariances, and replayed both position EKFs from the assigned live zero origin. The errors agreed with the saved distributions to well within 0.000001 mm and degree. Mean recording medians were 27.97/43.91/18.15 mm for deployed LSTM/original/corrected EKF. Mean position P90s were 48.45/53.38/28.13 mm. Include the tail contrasts from [paired_intervals.csv](../iteration_2/results/paired_intervals.csv) in the supplement. The original position P90 difference spans zero, the corrected one is +20.33 [14.65, 26.41] mm.

Keep the 20-to-25-row deployment separate from the fixed-20 comparison. The latter uses accumulated encoder pose, while the window solver carries an EKF prediction before its first fix with fixed prior scales of 50 mm per axis and 0.2 rad. All 7,760 solver statuses were 2. Report the spatial mean correction (17.04 mm) as a further 1.11 mm descriptive improvement over the constant correction, lower on 7/9 runs. Explain that its residual noise remains temporally independent. The separate bias state decays with distance traveled (141 mm scale), without memory of revisited places. Preserve the Jacobian approximation and distinguish selected bandwidth from assumed variance split. Avoid a speed claim. Check the scope of the 8,282 MACC figure in `conclusion.tex` before retaining it. The two standard dense LSTM gate products alone imply 6,400 multiply-accumulates per timestep, or 128,000 for 20 steps.

## 2. Keep the new folds and correct the ablation description

**R2.1, R2.3.** The iteration 2 training-budget and range objections are substantially resolved. I checked the cyclic splits, 20 validation histories, saved poses against interim Vive coordinates and wrapped headings, and the [aligned traces](results/loro_trace.csv). Best epochs were 2–132 full and 41–114 incremental. All stopped 15 epochs later, below 222. The archived 40-epoch fits belong in sensitivity analysis. Batch size and patience changed too.

| Equal-weight mean of ten run summaries | Position median / P90 (mm) | Heading median / P90 (°) |
|---|---:|---:|
| Full LSTM | 37.28 / 71.43 | 5.10 / 13.25 |
| Incremental LSTM | 25.09 / 47.23 | 3.14 / 8.32 |
| Original position EKF | 32.45 / 47.51 | 1.59 / 3.75 |
| Corrected position EKF | 19.91 / 34.09 | 1.59 / 3.74 |

**The longer fit still reverses against the original EKF if fold 4 is omitted** (29.79 vs 32.85 mm). Keep all folds. The corrected EKF wins nine against each LSTM, with different exceptions. Full edges it by just 0.04 mm in fold 7, where held x bias is +18.04 mm versus −19.70 mm fitted. Incremental wins fold 3 (24.60 vs 29.90 mm). Describe a fixed architecture chosen after the earlier 605-trial search, overlapping splits, one seed and no nested selection.

Reintegrating commands using the [fold coefficients](results/fold_manifest.csv) reproduced 1,442/12,996 windows outside fit x/y extrema (182 in fold 2, 1,260 in fold 4), versus 19 endpoints above maximum fit drift. Fold 4 full medians rose from 19.58 to 137.06 mm outside range, incremental from 17.85 to 19.33 mm. Above-P90 rows 477–1741 also occur late in that run. Avoid causal attribution.

Correct R2.3 in the reply and template. The eight-channel full model has **no separate forward-distance input**. The repaired incremental version retains four VLP channels and commanded turn, zeroing absolute encoder heading, x and y before normalization. Distance enters full pose integration and was explicitly added only in the superseded ablation. Clarify the distinction in `training_data.tex` and `navigation_models.tex`. Add the four matched live refits to the manuscript plan. Their position medians average 29.04/27.75/30.48/34.51 mm for full/incremental/no-course/VLP-only. Full minus incremental is +1.29 [−1.32, 3.76] mm. This leaves the ordering uncertain. Explain that genuine and imputed zeros are indistinguishable without a mask, and specify the wrap interval and startup crop.

## 3. Retain the calibration and recovery limits

**R1.3b–4, R2.7.** Apply the proposed yaw-plus-π and axle subtraction equations and remove the matching-yaw sentence. The 3,387 large-turn diagnostics support a 69.58–70.06 mm arm. Recomputing [point residuals](results/calibration_points.csv) gives archived offline planar RMS 1.00–2.71 mm and 3D RMS 2.74–16.77 mm. All three points were fitted. The live candidate remains unlinked. Keep the transpose explanation and restrict the 6.58 to 6.49 mm gap sensitivity to fixed dataset 10 predictions. Excluding the anchor gives 6.63 to 6.53 mm. The supplement currently filters yaw sensitivity to zero shift. Show all −2/0/+2° results for fixed-20 LSTM (3.15/3.15/4.08°) and original EKF (2.11/1.71/2.79°). The straight-motion discrepancy cannot independently calibrate mounting yaw.

From runs 1–9 I recovered 12,732/12,823 displacements, mean 0.111763566 m and sample SD 1.404 mm. Remove the unsupported precision inference alongside 0.00015 m. Correct the split figure, caption and navigation opening for run 9’s dual role. Excluding offline initial rows gives 3,561/12,142 turns ≥1° versus 1,485/2,700 live. The logs support 111.7553 mm nominal integration. Keep requested MOVE 445.2 distinct from measured execution. Scope “offline EKF” to the comparison variants, since the controller notebook and logs also contain online EKF outputs.

**R1.2, R2.4.** I recomputed five-consecutive-sample success and sample-50 medians from [45,000 trace rows](../iteration_2/results/motion_recovery_trace.csv). The reply’s entire table agrees. In translation/rotation/combined order, successes per 50 were 49/21/19 LSTM, 49/49/47 original EKF and 50/49/50 corrected EKF. Nominal counts were 50/50/50, 49/47/49 and 50/50/50 respectively. The physical rotation peak was 76.89° on published rows 40–90. Keep one demonstration per class.

Replace the conditional Table VIII. Explain why translation success changed from 60% to 98%. The new protocol measures relocation from p to j, then applies the command into j+1. The old classification used a different boundary and history also changed. Avoid attributing the change to either alone. Report target-based selection, 146 unique nominal starts, 147 unique suffix starts and 35 overlapping nominal/capture continuations. Keep 58% and 62% LSTM failures prominent.

## 4. Finish the response and release

- **R1.5, R2.5–6.** Matched 25/50/100 mm [navigation traces](../results/grid_navigation_trace.csv) confirm VLP medians 35.01/32.48/33.80 mm and 6.91/6.83/7.30°, frozen LSTM 16.77/17.00/17.46 mm and 1.73/1.85/2.52°. Identify the retrained dense control, 304 dense stopping rows and separate 528-point CNC evaluation. Limit claims to one grid phase and room. Preserve Amsters’ external reference and Chew’s CNC orientation distinction. Check citation keys and numbering in the final build.
- **Reproducibility.** All 101 listed release hashes and 114 archive hashes matched. The saved 20-checkpoint reload audit reports maximum pose-component difference below 1.2 × 10⁻⁷. Preserve the inventory before regeneration. The verifier writes a fresh release inventory and reads absolute paths from the parent input CSV. Make paths portable and include the parent grid trace, density code and bias fit if distributing a reproducible package. Keep response edits synchronized with its template.
- **Editor.** Replace proposed locations and future tense with completed changes and verified locations. Merge capture sections, centralize limitations, shorten edge estimates and check the suggested roughly 14 pages. Supply the highlighted or underlined revision against the reviewed version, point-by-point reply and Sensors-117101-2026 identifier. These steps take priority over additional seeds, new hardware or more estimators for the bounded claims above.
