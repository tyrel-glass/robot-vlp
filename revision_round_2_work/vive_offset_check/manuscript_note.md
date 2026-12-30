# Manuscript note on VLP measurement bias

Describe the calibrated position EKF as fitting the mean as well as the covariance of VLP measurement errors. The original EKF used a zero-mean observation model. The post hoc calibration estimated the mean VLP-minus-Vive discrepancy from offline runs 1–8, giving (−16.17, −25.06) mm. With raw VLP input, use the observation model E[z | p] = p + b. The innovation z − (p + b) is algebraically equivalent to subtracting b from each VLP fix before the update. Keep the initial state, covariance and settings identical and retain the archived Vive reference.

Across nine paired offline replays of live recordings, the mean of the per-run median position errors was 43.91 mm for the original EKF, 18.15 mm for the calibrated EKF, and 27.97 mm for the archived LSTM. Raw and corrected VLP alone scored 50.04 and 33.34 mm, respectively. These results describe replay accuracy on recorded trajectories.

The LSTM saw raw VLP paired with Vive targets during training and could learn to compensate for systematic discrepancies. The matched raw and corrected refits scored 29.04 and 29.01 mm. Refitting feature normalization absorbs a constant input translation. This result leaves open how much of the archived LSTM's performance came from learned bias compensation versus odometry and history.

Possible contributors include coordinate-frame misregistration, mounting geometry or tilt, and changes in LED output or orientation. The heading, quadrant, mounting, CNC and RSS perturbation checks motivate these hypotheses. The physical source of the pooled offset remains unresolved. Keep the physical explanation tentative and the main comparison concise.

Evidence: [paired replay assessment](../iteration_2/02_improvement_assessment.md), [matched LSTM refits](lstm_offset_results/summary.csv), [mounting replay](mounting_replay_summary.csv), [CNC offset audit](../cnc_offset_check/report.md), [RSS perturbation](dim_led.csv).

## Pending rerun for undefined startup features

The missing VLP features occur at run boundaries. In each of training runs 1–8, course is undefined on row 0 and course change is undefined on rows 0 and 1 because they require earlier fixes within the same recording. There are no missing entries for these features at the ends of the eight runs.

For the rerun, form windows separately within each recording and start the fixed-20 input windows two samples in. The first window uses original zero-based rows 2–21 and predicts row 21. This excludes the undefined boundary values from the model inputs. Keep targets, validation and scoring indices aligned, and compare estimators on the same eligible evaluation rows.

The original paper model already excluded the startup entries through its 25-to-20 crop. The current fixed-20 refits used zero-filled startup entries, so rerun the affected analysis before claiming that those refits exclude them. This change is recorded but has not been run.

## Option for a shorter main-paper comparison

Feature the spatial EKF as the calibrated variant in the main replay table. Its mean correction, fitted on runs 1–8, includes the pooled VLP–Vive discrepancy and local adjustments by position. It estimates a spatially varying mean error. Spatial residual covariance was not tested by this model.

Report the original and constant-offset EKFs inline or in the supplement to separate the benefit of correcting the overall mean from the additional benefit of the spatial adjustment. The mean of the nine per-run median position errors was 43.91 mm for the original EKF, 18.15 mm for the constant-offset EKF, 17.04 mm for the spatial EKF, and 27.97 mm for the archived LSTM. The spatial adjustment improved the score by 1.11 mm beyond the constant correction.

Follow with the signed offset from runs 1–8 (−16.17 mm in x and −25.06 mm in y), its variation across the workspace, and possible explanations such as frame registration, mounting geometry and differences in received light. The physical cause remains unresolved. State that the LSTM could learn to compensate for systematic discrepancies because its raw VLP inputs were paired with Vive targets. The matched refits with raw versus constant-corrected VLP scored 29.04 versus 29.01 mm after refitting normalization. This comparison covers the constant correction only. Refresh these matched-fit numbers after the pending two-row windowing rerun.

## Preferred paper structure

Briefly introduce the EKF early and outline the paper's flow. State explicitly that the revised EKF comparisons use offline replay of recorded data and that the capture simulations are offline.

Present the physical data collection and experimental results first, including live navigation, physical capture and initialization. Then group the offline results in a dedicated simulation and replay section, including the paired EKF–LSTM comparison, simulated capture and supporting analyses. Label each result by protocol so paired replay of recorded observations is distinguishable from simulated perturbations and live closed-loop control.

## Iteration 4 section openings and full-paper flow check

In VIII-B, Simulated robot capture, introduce the purpose and the matched unperturbed continuations before reporting the results. Define recovery first: position error below 50 mm and heading error below 10° for five consecutive samples within the 50-sample evaluation window. Then explain event construction and report the recovery counts and failure rates. Spell out which nominal comparisons are meant before referring to them. Carry this ordering into the separate offline section when restructuring the paper.

Add short lead-ins elsewhere. Explain why replaying the same nine recordings gives a common basis for comparison before stating the row indices. State what the matched input ablation tests before listing the fits. Explain why accumulated drift and input range matter before defining an out-of-range window.

During the full-paper pass, check for similar abrupt openings, results stated before their criteria, terms or conditions used before definition, and transitions that leave readers unsure whether the evidence is from live control, offline replay or simulated perturbations.

## Iteration 4 decision on Table VII and subsequent simulations

Add the 20-step estimator with the same spatial bias map to Table VII beside the spatial EKF. In the nine-recording replay it scored 17.83 mm median and 28.96 mm P90 position error, and 1.62° median and 5.03° P90 heading error. The spatial EKF scored 17.04 mm, 26.59 mm, 1.54° and 4.63°, respectively. The mean paired difference in median position error was +0.79 mm for the spatial 20-step estimator minus the spatial EKF (95% recording-bootstrap interval +0.18 to +1.49 mm). The window estimator improved median position on two of nine runs. [Per-run results](spatial_window_by_run.csv) and [replay script](spatial_window_check.py).

Use the spatial EKF as the classical comparator in all subsequent simulations because it had the lowest aggregate errors in this paired replay. Keep earlier comparator results labelled by variant. For any simulation used in the revised paper, run and report the spatial EKF explicitly before attributing outcomes to it. This decision does not establish that it will perform best on every simulation. The spatial map models mean bias, and the 20-step check still assumes independent residuals.

## Iteration 4 matched input ablations

Open with the practical risk: accumulated encoder drift can take the absolute odometry coordinates supplied to the LSTM outside the range seen during training. Explain the hypothesis before describing the fits. An incremental representation removes dependence on those accumulated coordinates. In the tested variant, retain the commanded turn and VLP inputs while removing absolute encoder pose and the near-constant distance channel.

Use the incremental LSTM for subsequent simulations alongside the spatial EKF. The rationale is the ten held-out runs across three seeds, where incremental inputs lowered the mean of per-run median position errors by 6.30–15.81 mm compared with full inputs. Keep the distinction that the matched live-replay ablation did not clearly separate the two variants. Preserve the identity of the full-input LSTM in historical live results and rerun simulations before attributing any results to the incremental model. Apply the pending two-row windowing change when rerunning the affected fits and comparisons.
