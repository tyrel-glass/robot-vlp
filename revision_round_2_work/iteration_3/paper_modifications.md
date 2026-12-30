# Proposed manuscript edits for Sensors-117101-2026

These changes are pending application to the TeX sources. Destinations below use reviewed source names and headings. The analysis and supplement are available for author review.

## Abstract and conclusion · main.tex and conclusion.tex

> We demonstrate closed-loop photodiode visible-light positioning and odometry fusion on a differential-drive robot in a 1.0 × 0.9 m stop-and-measure testbed. Across nine paired recording replays, the deployed LSTM averaged 27.97 mm and 3.33° across recording medians. The original position EKF averaged 43.91 mm and 1.71°, and an offset-corrected position EKF averaged 18.15 mm and 1.70°. The LSTM failed to meet the simulated recovery criterion in 58% of rotation and 62% of combined captures. The experiments establish closed-loop feasibility for learned fusion. The paired replay favors the offset-corrected position EKF for this testbed.

Move the single-run 6.6 mm Table VII observation to historical protocol context. Keep the offline row-19 anchor and original scoring interval explicit wherever that number appears. End with comparative accuracy limited to replay and the recorded room, with one recording per path/controller cell and no comparative on-device latency.

## Introduction and model details · intro.tex and navigation_models.tex

Frame the contribution as a closed-loop differential-drive implementation with separate Vive scoring and a practical replay comparison. Explain course over ground from successive fixes. Link the Cartesian CNC work by Chew and the teleoperated photodiode/odometry IEKF work by Amsters to their distinct experimental tasks. Add the verified learned odometry, filtering and Vive sources in [literature.md](literature.md).

State the 605-trial architecture search and empirical EKF tuning. Describe straight and turn process covariances and position-fix covariance. The LSTM produces point predictions without calibrated predictive uncertainty. Describe course as atan2(Δx, Δy), output heading as atan2(sine, cosine), wrapped course differences and wrapped scoring errors. Archived commanded turns can exceed π. Zero-fill missing values before normalization, with no mask. In fit runs 1–8, eight courses and 16 course changes are missing. Assigned startup zeros are inputs. Fold refits include windows ending from row 19, including startup windows omitted by the earlier 25-to-20 crop.

## Reference and motion · Experimental_setup.tex, training_data.tex and navigation_performance.tex

At the tracker equations around Experimental_setup.tex line 221, use

```tex
\theta_{\rm robot} &= \operatorname{wrap}(\psi_{\rm tracker}+\pi),\\
x_{\rm axle} &= x_{\rm tracker}-0.070\sin\theta_{\rm robot},\\
y_{\rm axle} &= y_{\rm tracker}-0.070\cos\theta_{\rm robot}.
```

The room-frame tracker yaw differs by π from the robot heading. The code adds the offset along tracker yaw, which is algebraically equivalent. Large-turn diagnostics support the 70 mm arm length. The live signed straight-motion bearing minus heading discrepancy ranges from −2.10° to −1.84° and includes motion and alignment effects.

Report three known correspondence points per offline calibration, all fitted. Archived planar RMS is 1.00–2.71 mm and archived 3D RMS is 2.74–16.77 mm. With the transposed rotation, planar and 3D RMS both span 1.19–2.66 mm. For the recorded cross-covariance and column-vector convention, the transpose is the least-squares rotation. Keep archived transforms as the reference for comparability across the archived data and predictions. Dataset 10 fixed-prediction rescoring changes the position gap from 6.58 to 6.49 mm on rows 19–318. The recalculation covers one offline interval only. The unlinked live candidate yields 4.99/4.92 mm planar RMS under the archived/transposed transforms. Its filename appears in commented controller lines. There is no verified calibration-to-recording mapping for the nine replays and no independently held-out calibration-point error.

Replace the dispersion around training_data.tex line 68 and update the split caption around line 106. The archived runs 1–9 pooled step calibration retained 12,732 of 12,823 displacements after three-IQR filtering. The mean is 0.111763566 m, the sample SD is 1.404 mm, and the conversion is 39.8162 counts/cm. The source of the earlier 0.00015 m value is unresolved. Run 9 contributed encoder calibration and separately served as LSTM stopping data. Fold analysis refits conversion using only each eight-run fit split.

At navigation_performance.tex lines 3–5, distinguish the requested MOVE 445.2 and integrated nominal 0.1117553 m from executed counts and actual travel. Requested turn angles feed the live replay. The controller converts those requests to integer counts using directional fits. The archive gives no independent executed counts. At the ≥1° analysis cutoff, 3,561/12,142 (29.3%) fit-log commands and 1,485/2,700 (55.0%) live commands were turns. The live counts are 747/900 VLP, 377/900 LSTM and 361/900 odometry. The retained controller code uses a 20° turn threshold.

## Paired and held-out evaluation · live_navigation.tex and additional_analysis.tex

Place the paired table after the three path subsections. Give the LSTM’s paired median-position differences versus the original and calibrated EKFs with both 95% recording-bootstrap intervals. Give heading and tail statistics, nine per-recording rows and the direct fixed-20 comparison to the calibrated window in the supplement. Describe deployed history growing from 20 to 25 rows and use the logged encoder stream for deployment parity. The classical moving window uses a soft prior from before its first fix. The LSTM receives absolute encoder pose. The spatial EKF uses a 50 mm kernel, up to 64 calibration neighbors, shrinkage to the pooled mean, evaluation at the causal prediction, and out-of-run residual covariance. The measurement Jacobian omits the field derivative and the residual noise is treated as temporally independent. The separate distance-decaying bias-state experiment uses a 75/25 bias/white-noise variance allocation. Batch replay measures throughput. The paired results give no accuracy-based case for extra LSTM computation over the calibrated position EKF here.

Place the equal-fold results and fit budget in the offline analysis. The means of ten run medians were 37.28 mm/5.10° for full, 25.09 mm/3.14° for incremental, 32.45 mm/1.59° for the original position EKF and 19.91 mm/1.59° for the calibrated position EKF. The calibrated EKF had lower position medians than each LSTM in nine folds. Include the archived 37.60 mm/6.37° short-budget full fit. Include every fold, split identities and per-fold medians and P90s in the supplement. Both EKFs use the same row-zero known pose as the encoder initialization and are evaluated from row 19. Put the short-budget run next to the longer fits as a budget sensitivity. Specify the fixed architecture, one seed, cyclic stopping run and fit-only normalization, encoder calibration, EKF covariances and offset. Include the fit/test drift figures, range-stratified error results and per-fold offset residuals. In fold 4, above-P90 endpoints are rows 477–1741, so elapsed motion and drift coincide. The drift analysis describes association. Live drift is below the 811 mm training P90.

## Recovery and density · live_capture.tex and additional_analysis.tex

Merge relative recovery evidence into one section with separate physical and simulated denominators. Three physical demonstrations cover one event per class. For simulated captures, define the jump between prefix-end p and relocation row j. Resume scoring with the recorded command into j+1 and integrate from the pre-jump encoder pose. Use confirmation on the fifth consecutive sample below 50 mm and 10°. Give all-event medians at sample 50 for every class and baseline, with matched nominal rates. The 150 selected windows reuse nine recordings and some source samples, and nominal continuations follow their own paths. Prior rates used different events and history. Retain those rates as a protocol sensitivity.

Report all three grid spacings in the offline RSS section. CNC medians on 528 non-overlapping points were 22.33/23.76/23.94 mm. Dataset 10 VLP position medians were 35.01/32.48/33.80 mm, with headings 6.91/6.83/7.30°. Frozen-LSTM values were 16.77/17.00/17.46 mm and 1.73/1.85/2.52°. These use row-zero initialization and score rows 20–319, while Table VII uses row-19 alignment and rows 19–318. The fits use dense stopping labels, a single subsampling phase and the same room. Scope the results to that specific sensitivity experiment.

## Submission package

Consolidate the limitations and edge estimates, and move detailed tables to the supplement. Verify approximately 14 pages after typesetting. Prepare a highlighted or underlined revision against the reviewed manuscript, and replace proposed destinations in the point-by-point response with verified page, section and line references. Retain the original manuscript ID in both the cover letter and response.
