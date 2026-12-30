# Response to the editor

**Sensors-117101-2026**  
*Fusion of Visible Light Positioning and Odometry for Robot Navigation*

Thank you for the opportunity to revise the paper for another full review. The reviewers' request for a comparison on identical trajectories changed our interpretation of the results.

We retrained four LSTM configurations and compared them with four classical estimators across ten Vive-guided runs. We also replayed the estimators on the same nine closed-loop recordings. The deployed LSTM had lower median position error than the position-only EKF on every recording. Accounting for spatial VLP bias reversed that ordering on all nine.

The deployed LSTM struggled to recover after unobserved rotations. A model using incremental motion inputs reached the recovery criterion sooner than the spatial EKF, but the EKF was more often within tolerance at the end of the simulation.

The new comparisons use recorded movements. They cannot establish how the controllers would perform in repeated physical trials.

## Changes and locations

The revised manuscript presents the closed-loop trials before the replay comparisons. The capture section brings the simulated displacements and physical demonstrations together. The marked manuscript highlights revised text in yellow and outlines the updated figures in gold. Its pagination matches the clean copy.

We refer to sections, figures and tables in the revised manuscript. The shaded prompts summarize the reports. We distinguish the two comments numbered 3 as 3a and 3b and retain the seven bullets of the second report in order.

The supplement uses section labels S1–S7 and separate page numbers. The supplementary tables report the run-level comparisons, and the manuscript describes the paired intervals and scoring protocol.

# Reviewer 1

## R1.1  Different trajectories, repeats and the 6.6 mm gap

> Each method controlled a different trajectory. What uncertainty can be attached to the single-run comparison?

We agree that one selected trial per path and controller cannot establish repeatability. The 6.6 mm difference came from a separate comparison on Vive-guided run 10. We describe the effect of evaluating all ten runs in R2.1.

We replayed the estimators on the same 299 observations from each of the nine closed-loop recordings. Against the position-only EKF, the deployed LSTM reduced median position error by 15.97 mm on average (95% bootstrap interval 12.57–19.30 mm), but increased median heading error by 1.63° (0.93–2.56°). Against the spatial EKF, the deployed LSTM had larger errors in both position and heading, by 10.92 mm (7.80–14.19 mm) and 1.79° (1.12–2.70°).

Resampling whole recordings preserves dependence between consecutive observations. These intervals describe the recorded trajectories. Repeated closed-loop trials would be needed to compare feedback controllers.

**Locations** — Sections VI-D, VII, VIII-C and VIII-E, Tables VI–VIII and Supplements S2–S3.

## R1.2  Recovery failures and physical evidence

> Recovery failures and the single physical examples deserve more weight than errors among survivors. Was there a live EKF comparison?

We agree that conditioning on successful recovery understated the deployed network’s weakness. It met the five-sample criterion in 143/150 uninterrupted segments but only 90/150 simulated captures. It recovered after 49/50 translations, 21/50 rotations and 20/50 combined events. An unobserved rotation can leave the accumulated encoder heading inconsistent with the actual orientation. The incremental network omits that input and the accumulated position. It recovered in 146/150 captures.

The earlier Table VIII began the splice at the destination row, including the command that led into that pose. We now define the relocation before the first movement from that pose and score the next 50 moves. We kept 149 of the 150 departure and destination pose pairs. We also replayed the deployed LSTM with its live history rule, which grows from 20 to 25 samples, in place of the fixed 20-sample evaluation. The earlier percentages therefore describe a different replay protocol. R2.4 explains the revised timing and endpoints.

Each physical intervention was performed once using the deployed LSTM. Heading error peaked at 76.89° in the rotation example. We have no matched physical trial of the spatial EKF. Supplement S1 identifies exploratory EKF recordings with unverified settings.

**Locations** — Section VIII-F, Table IX, Figs. 8–9 and Supplements S1 and S5.


\clearpage

## R1.3a  Unequal tuning and uncertainty

> How were the EKF parameters obtained, given 605 LSTM search trials and no predictive uncertainty from the network?

We used 200 trials each for architecture, regularization and optimization, then five history lengths. During tuning, we normalized the windows from Vive-guided runs 1–8 before reserving the final 20% for validation. Adjacent windows shared samples at the split within run 7. For final training we used all eight runs and stopped on run 9. The leave-one-run-out refits retained the architecture and optimizer. Staged tuning can miss interactions between hyperparameters. The network produces point estimates without predictive uncertainty.

We estimated separate control covariances for straight steps and steps preceded by a turn, using distance and angular residuals against Vive. VLP position residuals supplied the measurement covariance. We selected the spatial bandwidth by holding out each fit run in turn. The EKF propagates state covariance, although we have not established its statistical calibration. The two model families received different tuning effort.

To isolate the role of systematic bias, we also fitted a single VLP offset using only the eight training runs of each fold. Mean position medians were 32.45 mm for the position EKF, 19.92 mm with this correction and 19.28 mm with the spatial model. The physical cause remains uncertain.

**Locations** — Sections VI-C, VIII-A–D and IX, Table VII and Supplement S3.

## R1.3b  Sign of the tracker displacement

> Should the robot center be behind the tracker in Eqs. (2)–(3)?

Yes. Room-frame tracker yaw $\psi$ differs from robot heading by a half-turn. We replaced the matching-yaw statement and now write, in metres,

$$
\theta=\operatorname{wrap}(\psi+\pi),\qquad
(x,y)=(x_t,y_t)-0.070(\sin\theta,\cos\theta).
$$

This is the implemented addition along tracker yaw. On 3,387 large turns, the median estimated arm per run ranged from 69.58 to 70.06 mm. This checks geometry without independently establishing mounting yaw.

**Locations** — Section III-D, Eqs. (2)–(3) and Supplement S7.


\clearpage

## R1.4  Calibration and distribution of commands

> Which conversion was used live and did live motion match training?

The initial distance calibration yielded a 445-count forward command. In Vive-guided runs 1–9 the measured mean step was 111.764 mm, giving 39.8162 counts/cm. For the closed-loop trials the controller used a nominal step of 111.7553 mm and inverted a separate linear calibration for each turn direction. Supplement S7 gives the controller coefficients and distinguishes them from the fits to runs 1–9.

The two groups differed in how often the robot turned. A nonzero turn preceded 3,561 of 12,142 steps after initialization in Vive-guided runs 1–8 (29.3%) and 1,485 of 2,700 steps in the closed-loop trial recordings (55.0%). Across 900 steps per controller, VLP, LSTM and odometry commanded 747, 377 and 361 turns, respectively. We also clarified that odometry guided moves 1–19 in the LSTM trials and the first LSTM prediction guided move 20.

**Locations** — Sections IV, VII-A and Supplement S7.

## R1.5  Fingerprint density and scale

> Can a dense 25 mm survey in such a small workspace support a claim about scaling?

We tested sensitivity to spacing in the existing room. Refitting the position regressor at 25, 50 and 100 mm with 1,213, 319 and 88 fit locations produced median errors of 25.23, 24.42 and 30.98 mm at 528 separate CNC locations. On Vive-guided run 10, the original LSTM gave median position errors of 20.13, 17.80 and 20.04 mm. The 50 mm grid gave the lowest CNC and fused position medians. Fused heading error rose from 2.04° at 25 mm to 2.87° at 100 mm.

We reserved the same 304 locations from the dense survey for early stopping. The experiment measures sensitivity to grid spacing within this room. It cannot establish survey savings or transfer to a larger installation.

Section X also discusses carrier allocation across cells, boundary crossings and local training data for new layouts.

**Locations** — Sections VIII-H and X-C, Table XI and Supplement S6.

# Reviewer 2

## R2.1  Paired replay and leave-one-run-out evaluation

> Replay all estimators on each of the nine closed-loop recordings with recording-level intervals. Retrain the LSTM for each held-out run.

On Vive-guided run 10, aligning the encoder history and initializing the position-only EKF at row 19 gave median position errors of 17.8 and 24.4 mm for the original LSTM and EKF. Their 90th percentiles were similar (34.9 and 34.6 mm), and the EKF had lower median heading error (1.31° versus 1.66°). Across ten folds the full LSTM averaged 34.01 mm versus 32.45 mm for the position EKF. The full-model refits therefore showed no average position advantage across folds. The folds also use new fits, fold-specific calibration and a common start at row 0, so the change cannot be attributed solely to testing more trajectories.

We trained each of four LSTM variants once per fold. Each Vive-guided run served once as the test run. We used the following run for early stopping (run 1 when testing on run 10) and the remaining eight for fitting and calibration. The table averages each statistic across the ten runs, weighting them equally.

| Method | Position median / P90 (mm) | Heading median / P90 (degrees) |
|---|---:|---:|
| Full LSTM | 34.01 / 65.81 | 4.37 / 13.15 |
| Incremental LSTM | 27.13 / 49.55 | 3.00 / 7.85 |
| No-course LSTM | 33.12 / 64.30 | 6.73 / 14.14 |
| VLP-only LSTM | 29.12 / 54.63 | 5.14 / 15.78 |
| Position EKF | 32.45 / 47.54 | 1.59 / 3.75 |
| 20-step solve | 33.33 / 49.65 | 1.67 / 4.00 |
| Spatial EKF | 19.28 / 33.68 | 1.83 / 4.26 |
| Spatial 20-step solve | 20.77 / 36.37 | 1.90 / 4.50 |

We selected the incremental LSTM and spatial EKF by mean run median position error. For replay we fitted the four networks on runs 1–8 and used run 9 for early stopping. For all 44 fits we used seed 42 and restored the weights with the lowest validation loss after 50 epochs without improvement. None reached the 500-epoch limit.

We replayed all eight configurations on the nine closed-loop recordings along with the deployed LSTM, VLP, odometry and the position-and-course EKF. The same 299 samples per recording were scored throughout. No closed-loop recording contributed fitting data. Mean recording medians were 27.48 mm and 3.18° for the incremental LSTM and 17.05 mm and 1.54° for the spatial EKF. Table VIII reports the main comparisons. Among refitted networks, the incremental LSTM had the lowest mean recording medians for both position and heading. Supplement S3 gives all variants.

For each of 10,000 bootstrap samples, we drew nine whole recordings with replacement, keeping estimates paired. For each statistic we computed the average within-recording difference (incremental LSTM minus spatial EKF). The mean differences (95% percentile intervals) were 10.42 mm (7.38–14.40) for median position, 26.69 mm (18.11–36.42) for position P90, 1.64° (1.15–2.21) for median heading and 4.73° (3.24–6.28) for heading P90. All four errors favored the spatial EKF on every recording. These intervals measure variation across recordings. With one seed, we cannot estimate variation across training runs.

**Locations** — Sections VI-D, VIII-A–C and VIII-E, Tables VI–VIII and Supplements S2–S4.

\clearpage

## R2.2  Matched history, spatial bias and computation

> Compare against a 20-step estimator and a bias-aware EKF. Which gains justify the LSTM cost, and where might learned filtering help?

We compared recursive EKFs and causal 20-step solves, each with and without spatial bias compensation. We scored only the current pose. The solve has the same explicit history length as the LSTM, with earlier information carried by the EKF prior.

The spatial EKF estimates local mean bias from nearby observations on other runs. It assumes independent errors after correction. For VLP errors centered within each run, the average normalized cross-product between runs fell from 0.107 below 50 mm separation to 0.009 at 200–400 mm. The association is weak. A constant offset accounts for most of the position improvement (R1.3a).

The incremental LSTM reached the recovery criterion sooner. Routine accuracy alone gives little justification for its 128,000 gate multiply-accumulates per window. The spatial EKF incurs a map search at every update. Runtime and energy comparisons require measurements on the same hardware. A hybrid filter could learn measurement covariance from signal quality while retaining its motion model.

**Locations** — Sections I, VIII-B–D, IX and X, Table VII and Supplement S3.


## R2.3  Input ablations, missing values and drift

> Separate incremental motion, course features and VLP-only sequences. Show drift relative to training and explain angle processing.

We compared the full eight-input model with three refits. The incremental LSTM omits accumulated encoder pose, the no-course LSTM omits both VLP angular features, and the VLP-only LSTM omits all encoder channels. We held architecture and optimization settings fixed. On Vive-guided run 4, 1,260 of 1,721 windows contained an encoder coordinate outside its training range. Median position error for the full LSTM was 18.19 mm inside the range and 83.42 mm outside it. The incremental model’s corresponding errors were 19.52 and 20.24 mm. It had lower median position error than the full model on six of ten runs. Omitting run 4 reduced its mean advantage from 6.88 to 2.79 mm. Supplement S4 shows each fold’s training drift distribution alongside held-out error.

Each Vive-guided run began with a valid VLP position. The first VLP-derived heading was unavailable because it requires two fixes. Heading change was unavailable at the first two samples because it requires three fixes. Original preprocessing filled these entries with zero before normalization, without a mask to distinguish them from genuine zeros. The refits excluded the first two rows from input windows. We zeroed omitted channels before normalization. We preserved commanded turns, including eight held-out values above 180°. Replay wrapped course changes and heading errors to $[-\pi,\pi)$. The live helper assigned an exact half-turn to $+180^\circ$, a case absent from the nine recordings.

**Locations** — Sections VI-A, VIII-A and VIII-D, Table VII and Supplement S4.


\clearpage

## R2.4  Nominal controls and failures at the horizon

> Apply the same recovery threshold to ordinary segments and retain unrecovered events.

We tested 50 events per class against uninterrupted replay at the same destination poses. Recovery required five consecutive samples below 50 mm and 10°. We now report the fifth qualifying sample, counting from one. Previously we reported the start of the sequence, counting from zero, among successes only. Unconfirmed events now rank beyond the 50-sample horizon.

Of 150 events per condition, the deployed LSTM confirmed recovery in 90 captures versus 143 uninterrupted segments. The position EKF counts were 145 versus 149, the incremental LSTM 146 versus 147 and the spatial EKF 149 versus 150. During uninterrupted motion, both the incremental LSTM and the spatial EKF met the criterion at a median of 5 samples. After displacement, the medians were 13 and 24 samples, respectively.

At sample 50, 129 incremental LSTM and 147 spatial EKF estimates were within tolerance. Only 73 deployed estimates met both limits, compared with 110 during uninterrupted motion. The abstract and conclusion distinguish early confirmation from final accuracy. All events contribute to the endpoint errors.

**Locations** — Abstract, Sections VIII-F and X-A, Table IX, Fig. 8 and Supplement S5.


## R2.5  Prior art and the contribution

> Course over ground and photodiode–odometry pose estimation are established. What does the experiment add?

We credit course over ground as established. Chew et al. (formerly [19], now [23]) guided a CNC platform with known orientation. Amsters et al. (formerly [23], now [24]) estimated pose on a teleoperated robot with independent ultrasound tracking. Here learned pose estimates determine the next differential-drive commands, with Vive scoring the resulting trajectory independently. We added IONet [17] and Backprop KF [18].

**Locations** — Sections I–II and Table I.

## R2.6  Grid subsampling and protocol

> Report standalone and fused sensitivity to 50 and 100 mm spacing. State the testbed size and protocol in the abstract.

The abstract specifies the $1.0\times0.9$ m stop-and-measure setting. We refitted the fingerprint model at each spacing with seed 42, recomputed course and kept the original LSTM weights fixed. All grids used the same 304 validation and 528 test locations. Robot results cover rows 20–319 of Vive-guided run 10 with a row-0 start.

| Grid (mm) | Fit locations | CNC median (mm) | VLP (mm / degrees) | Fused (mm / degrees) |
|---|---:|---:|---:|---:|
| 25 | 1,213 | 25.23 | 30.18 / 6.74 | 20.13 / 2.04 |
| 50 | 319 | 24.42 | 34.07 / 6.92 | 17.80 / 2.03 |
| 100 | 88 | 30.98 | 34.34 / 7.48 | 20.04 / 2.87 |

**Locations** — Abstract, Section VIII-H, Table XI and Supplement S6.


\clearpage

## R2.7  Reference calibration, yaw and step dispersion

> Verify the tracker signs and reference transformation, cite dedicated validation studies and clarify the reported step variation.

We corrected the frame description in Eqs. (2)–(3). The tracker sits 70 mm ahead of the axle. Because robot heading is wrapped tracker yaw plus $\pi$, subtracting the arm along robot heading is equivalent to the addition along tracker yaw in the code. The arm check in R1.3b supports that convention.

All three CNC points per Vive-guided run were fitted. Archived RMS ranges were 1.00–2.71 mm planar and 2.74–16.77 mm in 3D. With the recorded source-times-target-transpose product and column vectors, the least-squares rotation is the transpose of the archived one. Both transposed ranges were 1.19–2.66 mm. We retained archived transforms for comparability. Rescoring fixed Vive-guided run 10 predictions changed the position-only EKF minus LSTM position gap from 6.58 to 6.49 mm, or 6.63 to 6.53 mm excluding the anchor.

We also rescored all eight estimators across all ten folds. The mean position medians changed from 27.13 to 27.27 mm for the incremental LSTM and from 19.28 to 19.41 mm for the spatial EKF. Of the four rankings based on averages across runs, only the position P90 ranking changed. The incremental LSTM and the uncorrected 20-step solve exchanged fourth and fifth places. The largest shift in a fit set’s mean VLP offset was 0.24 mm. We held predictions fixed, so this checks the scoring reference only.

A candidate live calibration file gave 4.99 and 4.92 mm planar RMS. Its name occurs in commented code and we cannot link it to the nine recordings. These residuals do not bound live accuracy. We added Niehorster et al. [29] and Bauer et al. [30] for tracking loss, alignment and geometry without importing their accuracy figures.

The live median straight-motion bearing minus heading ranged from $-2.10^\circ$ to $-1.84^\circ$. Motion and tracking contribute alongside mounting, so we fitted no yaw correction. With the reference shifted by −2, 0 and +2 degrees, mean recording medians for heading error were 3.81°, 3.18° and 3.52° for the incremental LSTM and 2.35°, 1.54° and 2.27° for the spatial EKF. Predictions stayed fixed. These shifts do not estimate mounting yaw.

We withdrew 0.00015 m because we could not determine whether it was an SD or a standard error. Filtering at three interquartile ranges beyond the quartiles retained 12,732/12,823 displacements, giving **sample SD 1.404 mm**. This quantity includes motion and reference variation.

**Locations** — Sections III-D and IV-B, Supplement S7.

## R2 questionnaire  Organization, length and definitions

We brought the physical demonstrations and simulated displacements together in Section VIII-F. We consolidated limitations, condensed the deployment estimates and clarified the definitions of course, motion inputs and calibration.

We compared Vive and two-fix VLP starts across 50 segments at startup, handover and 20 moves later. At handover, the deployed LSTM’s median position error was 22.90 mm with a Vive start and 27.54 mm with a VLP start. The incremental LSTM gave identical predictions from both starts, with median position errors of 24.06 mm at handover and 29.54 mm 20 moves later.

**Locations** — Sections VIII-F–G, IX and X-B, Tables IX–X and Figs. 8–9.
