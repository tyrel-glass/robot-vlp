# Draft point-by-point response (round 2)

**Status:** Draft for author verification. Bracketed notes identify checks or edits that must be completed before submission. Numerical claims below are from `analysis_assessment.md` and remain subject to the ground-truth sign review described in the paper modification plan.

We thank the editor and reviewers for identifying the need for common-trajectory comparisons, stronger classical baselines, more balanced recovery reporting, and clearer limits on generalization. We have organized the proposed revision around those points. The responses below distinguish completed analyses from required manuscript/source verification; do not represent this draft as a final response until the listed checks and manuscript edits are complete.

## Reviewer 1

### Comment 1: Different live trajectories, no repeats or uncertainty

**Response:** We agree that the original live runs do not support direct estimator comparisons because each controller generated a different trajectory. We therefore replayed the archived estimators on the same nine recorded trajectories and report run-level summaries and paired bootstrap intervals that resample whole runs. For example, the LSTM-minus-position-EKF difference in per-run median position error was −16.92 mm (95% bootstrap interval −20.00 to −13.69 mm); for median heading error it was +1.44° (0.78 to 2.41°). These intervals describe the nine available recordings, not variation over independently collected paths or closed-loop trajectories. We will replace claims based on the unmatched live paths with this paired offline result and retain the live results as demonstrations of the controllers' distinct closed-loop behavior.

**Manuscript change:** Add a paired replay methods/results subsection and replace the abstract/conclusion headline comparison. [Recompute or validate after Vive transform sign check.]

### Comment 2: LSTM capture recovery weakness and single physical demonstrations

**Response:** We agree that recovered-subset residuals can conceal failures. The revised comparison reports operational recovery and fixed-horizon errors for all events. In the saved capture traces, LSTM recovery was 60%, 46%, and 58% for translation, rotation, and combined events; position-EKF recovery was 84%, 86%, and 90%. The fixed-horizon median position/heading errors were 29.6 mm/6.84°, 29.5 mm/11.15°, and 33.1 mm/9.06° for the LSTM, versus 39.3 mm/2.95°, 42.4 mm/1.76°, and 41.0 mm/1.99° for the EKF. These are simulated open-loop splice events from reused recordings, not independent physical repeats. The physical capture section will state n=1 per event type, and the EKF was not run live. We will lead with these limitations and avoid presenting conditional residuals as an overall recovery advantage.

**Manuscript change:** Merge capture analyses and make all-event fixed-horizon outcomes primary. [Verify the table mapping, maximum physical heading error, and compute baseline non-recovery on unperturbed segments; this requested baseline is not in the supplied assessment.]

### Comment 3: Unequal LSTM and EKF tuning; no LSTM uncertainty

**Response:** The LSTM used a 605-trial hyperparameter search. The EKF was specified empirically: motion covariances were estimated separately for straight and turning motion from datasets 1–8 using a 1° turn threshold, and VLP measurement covariance was estimated from those data. The spatial-bias EKF used distance-dependent exponential decay estimated from lagged training residuals and a 75/25 bias/white variance split. We will make clear that this is not an equal-budget tuning comparison. The deterministic LSTM produces point estimates without calibrated uncertainty; EKF covariance is model-based and its calibration is not guaranteed. Learned covariance or hybrid filtering remains a future direction, not a result of this study.

**Manuscript change:** Expand baseline specification and add the tuning/uncertainty asymmetry to limitations.

### Comment 4 (numbering repeated in review): Tracker offset sign in Eqs. (2)–(3)

**Response:** We verified that the code adds 180° to tracker yaw to obtain robot heading. The implementation adds the 70 mm offset along the tracker yaw direction, which is equivalent to subtracting it along the robot heading. The turn-based check supports a forward offset of about 70 mm.

**Proposed manuscript change:** Define both angles and express the equations using subtraction along robot heading.


### Comment 5: Encoder calibration and live/training motion match

**Response:** The new analysis gives encoder step calibration for runs 8 and 9: mean step length 0.1118 m, standard deviations 1.394 and 1.404 mm, and 39.819 and 39.816 counts/cm. It does not establish which coefficients each live run used or whether the live motion distribution matched training. We will trace the acquisition records and state the applicable calibration and compare the recorded motion distributions. The paper will not infer those facts from the current aggregate table.

**Manuscript change:** [Pending run-by-run provenance and motion-distribution check. Clarify the 0.00015 m value as SD or SE only after locating its calculation.]

### Comment 6: Small dense environment and scalability

**Response:** We tested matched 25, 50, and 100 mm fingerprint grids, with independent scoring on survey 2. Matched CNC validation median errors were 22.33, 23.76, and 23.94 mm; P90 errors were 45.67, 42.33, and 47.61 mm. With the frozen fusion model, corresponding median position/heading errors were 16.77 mm/1.73°, 17.00 mm/1.85°, and 17.46 mm/2.52°. VLP-only values were 35.01 mm/6.91°, 32.48 mm/6.83°, and 33.80 mm/7.30°. This single phase and seed in the same 1.0 × 0.9 m testbed suggest only modest sensitivity to the tested grid subsampling; they do not establish room-scale scalability. We will state the testbed size and stop-and-measure protocol in the abstract and explain that broader-scale transfer remains untested.

**Manuscript change:** Add grid-density subsection/figure and scope limitation.

## Reviewer 2

### Major comment 1: Paired nine-run replay, clustered intervals, and ten-fold LORO retraining

**Response:** We replayed all estimators on the same nine recorded trajectories, aligned at a common Vive pose and scored over samples 20–319. Whole-run paired bootstrap intervals are reported for LSTM-minus-comparator differences. For the position-only EKF, the median-position difference was −16.92 mm (−20.00, −13.69 mm), while the median-heading difference was +1.44° (+0.78, +2.41°). We also fit ten leave-one-run-out LSTM folds, reserving another run for stopping. The primary interpretation uses fold-local encoder recalibration; the archived-coefficient analysis is a sensitivity result because those coefficients include runs 1–9. Fold-local mean per-run median position/heading errors were 37.60 mm/6.37° for LSTM and 32.45 mm/1.59° for the position EKF; P90 values were 84.83 mm/15.81° and 47.51 mm/3.75°. These folds used batch size 128, at most 40 epochs, and patience 6, whereas the manuscript model used batch size 32 and 222 epochs. Most fits reached the cap, so these budget-limited results do not establish converged performance.

**Manuscript change:** Add paired replay and LORO methods, results, bootstrap intervals, and clear training-budget caveat. [All require rechecking after Vive transform validation.]

### Major comment 2: Stronger comparators, correlated-bias EKF, hybrid approaches, and compute trade-off

**Response:** We added a causal 20-step window estimator using encoder motion and VLP position factors, as well as a distance-decaying bias EKF, alongside position-only and position-and-heading EKFs. The 20-step estimator is a prototype with soft boundary prior and forward-rollout linearization; its regularization was not exhaustively tuned. In paired replay, mean per-run median position errors were 44.30 mm for the 20-step estimator, 44.06 mm for the bias EKF, 43.91 mm for the position EKF, and 27.00 mm for the archived LSTM. For heading medians, they were 1.65°, 1.87°, 1.71°, and 3.15°, respectively. Host timing was 6.54 ms/sample for the 20-step estimator and 2.96 ms/sample for batched LSTM inference; this is not an equivalent online latency comparison. The results therefore show a position-median advantage for LSTM on these records, with worse heading median and greater timing than the simple EKFs, not a general accuracy benefit that establishes the cost is justified. Learned covariance and differentiable/hybrid filters will be discussed as future work. We will add relevant work only after bibliographic verification.

**Manuscript change:** Add comparator details and bounded interpretation; update contribution and conclusion. [Confirm what “spatially correlated” means for the implemented bias model and avoid calling it a fully spatial field model unless supported by code.]

### Major comment 3: Drift distribution, input ablations, wrapping, and missing-value handling

**Response:** We compared a matched full-input control against incremental/window-relative odometry, removal of VLP heading, and VLP-only sequences, using the same recordings and training protocol. Mean per-run median position/heading errors were 31.62 mm/4.73° (full), 46.36/8.05 (incremental), 32.91/4.79 (no VLP heading), and 24.98/6.36 (VLP-only). Paired bootstrap intervals indicate the incremental variant worsened both median metrics; the no-heading median differences include zero; VLP-only reduced position median and increased heading median. The supplied drift plot uses a common odometry trace and marks training P90 at 810.99 mm; bins are descriptive. We will document wrapping and missing/zero-valued inputs from preprocessing code, including how normalization handles them. [This implementation detail has not yet been verified in the assessment and will not be guessed.]

**Manuscript change:** Add the ablation/drift figure, results, and verified feature-handling description. State one seed and budget-limited fits.

### Major comment 4: Recovery criterion, baseline non-recovery, and all-event outcomes

**Response:** We agree that conditioning residuals on recovery introduces survivorship bias. The revision reports recovery fractions and fixed-horizon errors over all 50 simulated events per class. LSTM recovery was 60%, 46%, and 58% for translation, rotation, and combined events, compared with 84%, 86%, and 90% for the position-only EKF. All-event horizon metrics are given above in our response to Reviewer 1. Events reuse the nine recorded trajectories and are not independent physical repetitions. The five-consecutive-step thresholds (position <0.05 m and heading <10°) will be described as operational thresholds. On the matched unperturbed segments, the criterion was met in 98–100% of windows for the LSTM and 94–98% for the position-only EKF. Recovered-subset residuals will be secondary and explicitly conditional.

**Manuscript change:** Consolidate capture sections and add the baseline threshold check. Use the recorded nominal and all-event tables.

### Major comment 5: Novelty relative to course-over-ground and prior VLP/odometry work; literature

**Response:** We agree that heading from successive positions is an established course-over-ground principle and that prior work [23] already estimates planar pose from photodiodes and wheel odometry. We will revise the novelty statement to focus on the specific combination evaluated here: closed-loop robot operation, independent Vive ground truth, and learned fusion, while clearly separating these contributions from the established heading calculation and prior system [23] and [19]. We will add relevant learned odometry/filtering references after checking their bibliographic details and relationship to this system. No unverified references are included in this draft.

**Manuscript change:** Revise related work/contributions and conclusion. [Verify exact claims and numbering for [23]/[19], and source full citation/DOI for Vive validation and learned filtering work.]

### Major comment 6: Environment/grid density and abstract protocol

**Response:** See Reviewer 1, Comment 6. We added the 50 and 100 mm matched grid conditions and report both VLP and fused estimates. The experiment remains within the same small workspace, uses one phase and seed, and uses a frozen fusion model for navigation evaluation; it does not establish transfer to larger rooms. The revised abstract will state the 1.0 × 0.9 m testbed and stop-and-measure protocol.

**Manuscript change:** Add grid-density results and narrow generalization claims.

### Major comment 7: Vive calibration residuals, yaw alignment, offset sign, and step-length variation

**Response:** The room-transform audit reports three-point fit residuals. For the alternative transform, planar RMS residuals were 1.19–2.66 mm across runs. Holding predictions fixed on dataset 10, the gap between LSTM and position-only EKF median planar errors changed from 6.58 to 6.49 mm. The tracker-to-robot yaw convention and offset are described in our response to Reviewer 1. The archived step-length analysis yields a standard deviation of approximately 1.4 mm, which will replace the manuscript’s 0.15 mm value.

**Proposed manuscript change:** Document the yaw convention, report fit residuals as in-sample, correct the step-length statistic and verify dedicated Vive validation citations.


### Organization and length

**Response:** We will combine physical and simulated capture results, consolidate limitations, and shorten the edge implementation section, while removing repeated narration made redundant by the paired results. We will report the final page count after rebuilding the formatted manuscript; we cannot yet state that the suggested approximately 14 pages has been achieved.

**Manuscript change:** [Pending clean and marked PDF rebuild.]
