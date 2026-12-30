# Proposed paper modifications (round 2)

This is a drafting plan and proposed replacement language, not a claim that the manuscript has already been edited. Preserve tracked changes in the submission copy.

## Title and abstract

Retain the title or qualify the scope: **“Fusion of Visible Light Positioning and Odometry for Robot Navigation in a Small Stop-and-Measure Testbed.”** The reviewer explicitly asks that scale and protocol be visible; adding them to the abstract is the least disruptive choice.

Proposed abstract additions/replacements:

> Evaluation used a 1.0 × 0.9 m testbed and stop-and-measure motion. In paired replay of nine recorded live trajectories, the archived LSTM had lower mean per-run median position error than the 20-step estimator (27.0 versus 44.3 mm), position-only EKF (43.9 mm), and VLP (50.0 mm), while its mean per-run median heading error (3.15°) exceeded those of the 20-step estimator (1.65°) and position-only EKF (1.71°). Run-clustered bootstrap intervals for LSTM-minus-comparator differences are reported in the revised results. Simulated capture recovery was less reliable for the LSTM (46–60% across event classes) than the position-only EKF (84–90%). Thus the evidence supports a metric-dependent trade-off, not universal LSTM superiority.

The exact recovery figures above are the fixed-horizon table's recovery percentages, i.e., all-event operational recovery, and should be checked against the table definition before insertion. Do not retain the old single-run 17.8/24.4 mm abstract comparison as the headline evidence after adding paired nine-run replay.

## Results and methods changes

### Common-path replay and uncertainty

Replace the implication that live controlled runs are directly comparable with a replay section. Replay each estimator on the same nine recordings, common Vive pose at sample 0, and samples 20–319; compute per-run median and P90 errors and average the nine run statistics. Bootstrap whole runs, preserving pairing, for LSTM-minus-comparator intervals. State that the intervals describe these nine recordings only and do not represent new trajectories, closed-loop outcomes, or broad population uncertainty. Include both comparator families: position-only EKF and the 20-step causal window estimator, plus heading EKF, bias EKF, odometry, and VLP. Report results and intervals from `analysis_assessment.md` without treating overlap or exclusion of zero as a general significance test.

Suggested discussion: the LSTM's position median (27.0 mm) is better than the 20-step estimator (44.3 mm), bias EKF (44.1 mm), heading EKF (44.6 mm), and position EKF (43.9 mm) on these recordings, but worse than the paired replay's archived LSTM comparator context only as summarized by respective metrics; its heading median (3.15°) is worse than all three fusion baselines (1.65–2.14°). The LSTM is not uniformly best. Distinguish the 20-step estimator (a prototype causal window fit with encoder motion and VLP position factors, soft boundary prior, forward-rollout linearization, and prototype weights) from a mature/tuned factor-graph method. It is not evidence that all smoothers are inferior.

Host replay timing is implementation-specific: the 20-step estimator 6.54 ms/sample; archived LSTM 2.96 ms/sample batched; EKFs 0.06–0.16 ms/sample. Explicitly state that LSTM is batched and timing includes Python/framework overhead, so these are not equivalent online per-sample latency measurements. Claim no demonstrated accuracy gain that universally justifies LSTM cost. Its position-median advantage may matter for an application prioritizing typical position accuracy; heading, tail error, recovery, compute, and deployment requirements may instead favor a classical estimator. Keep hybrid learned covariance/differentiable filtering as future work, not tested results.

### LORO generalization

Report ten-fold leave-one-run-out fits with one separate run for stopping and preprocessing/model fit confined to fit runs. Main interpretation must use fold-local encoder recalibration, because archived coefficients include runs 1–9. The supplied fold-local summary is 37.60 mm position median, 6.37° heading median, 84.83 mm position P90, and 15.81° heading P90 for LSTM; position EKF is 32.45 mm, 1.59°, 47.51 mm, and 3.75°, respectively. Explain that LSTM is retrained per fold under batch 128, 40 epochs maximum, patience 6, versus the manuscript's batch 32 and 222 epochs. Many fits hit the cap; this budget-limited result does not establish converged architecture performance. State archived-coefficient sensitivity separately and do not conflate it with the fold-local main result.

### Input ablations and drift

Describe matched retrained full-input control and three variants, same nine recording replay, one seed. Report per-run mean median summaries: full 31.62 mm/4.73°; incremental 46.36 mm/8.05°; no VLP heading 32.91 mm/4.79°; VLP-only 24.98 mm/6.36°. Paired run bootstrap shows incremental worsens position and heading; removing VLP heading has intervals including zero for medians; VLP-only improves position median but worsens heading median and heading P90. Avoid causal claims beyond this one-seed, budget-limited comparison. Add the supplied drift figure with training P90 marker 810.99 mm, explain bins are descriptive and use the common odometry trace. Spell out angle wrapping and input treatment from the implementation before claiming details: verify `replay.py`/model preprocessing to document which values are zero-filled, whether zeros are transformed by normalization, and how missingness is represented. The analysis assessment alone does not specify these conventions.

### Recovery

Consolidate physical and simulated capture discussion. Keep the physical tests labeled one demonstration per event type (n=1 each), and note peak heading error near 80° only after confirming the trace/value. Replace recovered-subset residuals as the central comparison with fixed-horizon metrics over all 50 events per class, plus operational recovery percentages. The supplied fixed-horizon results are: translation LSTM/EKF recovery 60/84%, horizon position 29.6/39.3 mm, heading 6.84/2.95°; rotation 46/86%, 29.5/42.4 mm, 11.15/1.76°; combined 58/90%, 33.1/41.0 mm, 9.06/1.99°. These are simulated open-loop splices across reused recordings, not independent captures or live EKF trials. Define five consecutive samples under 50 mm and 10° within a 50-step horizon; explain every event contributes to fixed-horizon summaries, including failures. Keep recovered-only residuals secondary and explicitly label survivorship conditioning.

Report the matched nominal recovery alongside the simulated captures. The criterion was met in 98–100% of nominal windows by the LSTM and 94–98% by the position-only EKF.

### Grid density and scope

Add matched 25/50/100 mm VLP model retraining and independent survey-2 navigation results. Matched CNC validation median position errors: 22.33, 23.76, 23.94 mm; P90: 45.67, 42.33, 47.61 mm. Frozen LSTM median position/heading across the selected navigation replay: 16.77 mm/1.73° (25 mm), 17.00/1.85° (50 mm), 17.46/2.52° (100 mm); paired VLP results 35.01/6.91°, 32.48/6.83°, 33.80/7.30°. Clarify archived 25 mm data are not matched in training count (1517 rows vs 1213 matched 25 mm), and the frozen LSTM was trained with archived VLP front end. This is one phase/seed and one testbed, so it suggests modest robustness to this subsampling, not scale-independent generalization. State testbed dimensions and stop-and-measure protocol in abstract/title.

### Vive geometry and calibration

Define robot heading as tracker yaw plus 180°, wrapped to the heading interval. Express the 70 mm offset as subtraction using robot heading, which is algebraically equivalent to the implemented addition using tracker yaw. The turn-based check supports a forward offset near 70 mm. Evaluate the separate room-transform rotation issue as a sensitivity study.

The assessment reports three-point in-sample calibration RMS (old 1.19–16.77 mm; updated 1.19–2.66 mm), but it does not supply the calibration-point residual vectors or a dedicated tracker-to-robot yaw alignment estimate. Report the per-run RMS values with the in-sample qualifier and obtain/verify yaw alignment and its sign independently. Reference-frame sensitivity with predictions held fixed is small in the supplied subset (LSTM median position 17.825 vs 17.873 mm; position EKF 24.403 vs 24.364 mm), but does not test retraining. Calibration and axle assumptions still affect tracker-offset estimates.

Replace the manuscript’s 0.00015 m claim with the verified step-length SD of approximately 0.0014 m and document the calculation. Encoder calibration samples for runs 8/9 show mean 0.1118 m, SD 1.394/1.404 mm, 39.819/39.816 counts/cm. State which calibration live runs actually used from acquisition records; assessment says archived encoder conversion coefficients were retained in one analysis and does not establish each live run's calibration. Add dedicated Vive validation literature only after bibliographic verification.

### Tuning, uncertainty, novelty, and structure

Explain the EKF's empirical tuning: straight/turn process covariances and VLP measurement covariances estimated from datasets 1–8, turn threshold 1°, and bias-EKF distance-decay plus 75/25 bias/white variance split. Contrast with the 605-trial LSTM search; do not call the comparison equal-budget or imply the EKF was exhaustively tuned. Discuss that deterministic LSTM point output supplies no calibrated uncertainty, while EKF covariance is model-dependent and not automatically calibrated. Consider uncertainty-aware learned hybrids as future work.

Revise contributions/related work to separate the established course-over-ground heading principle and prior photodiode/odometry planar pose work ([23], [19] as numbered in the manuscript) from this study's specific contributions: closed-loop robot operation, independent Vive reference, the released synchronized dataset/models/code, and the evaluated learned fusion. Verify the cited papers' exact claims and add relevant learned odometry/filtering studies after literature search; no new citations are supplied here.

Shorten and reorganize toward the reviewer’s ~14-page target: merge capture sections, consolidate caveats in Limitations, shorten edge estimates, remove repeated per-path narration where a common paired table/figure suffices. Do not assert a page target until the formatted PDF is rebuilt. Ensure equations/symbols, angle wrapping, zero/missing-value handling, SD/SE, and test protocol are explicitly defined.

## Required verification before manuscript-ready claims

1. Document the tracker yaw convention and quantify the separate room-transform sensitivity.
2. Calculate unperturbed baseline non-recovery, validate fixed-horizon figures, and verify the 80° physical capture maximum.
3. Confirm per-run LORO aggregate values directly from supplied CSV, and verify all units/labels.
4. Trace live-run encoder calibration and the 0.00015 m SD/SE statement to records/code.
5. Verify zero-filled/missing normalized feature semantics and angle wrapping from model implementation.
6. Verify Vive validation and learned odometry/filtering references; reconcile [23]/[19] against the bibliography.
7. Rebuild clean and marked manuscripts, check page count, figures, and all changed numerical claims.
