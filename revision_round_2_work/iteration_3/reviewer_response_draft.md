# Proposed point-by-point response · Sensors-117101-2026

**Author review draft.** The analyses cited here are in the iteration 3 supplement and its referenced archive. Manuscript wording, highlighting and final page and line references are pending. Bold locations identify the proposed changes in the reviewed source.

Dear Associate Editor and Reviewers,

Thank you for evaluating “Fusion of Visible Light Positioning and Odometry for Robot Navigation.” Our proposed revision centers on the closed-loop demonstration and separates it from estimation comparisons on paired replays. The new analyses quantify how reference alignment, a fit-only VLP correction and the held-out evaluation affect the conclusions.

## Reviewer 1

### 1. Different trajectories, repeats and uncertainty

We agree that the original single-run 6.6 mm gap cannot support a comparative controller claim. The nine-recording replay gives 27.97 mm/3.33° for the deployed LSTM, 43.91 mm/1.71° for the original position EKF, and 18.15 mm/1.70° for the calibrated position EKF, averaging recording medians. The paired LSTM-minus-EKF median-position differences are −15.95 [−19.30, −12.52] mm against the original EKF and +9.81 [6.24, 13.48] mm against the calibrated EKF. The paired 95% intervals resample whole recordings. With one recording per path/controller cell, they describe this recorded design. The original live trials demonstrate control feasibility. **Proposed locations · Abstract, Live Navigation Performance, Conclusion.**

### 2. Recovery weakness and physical tests

Across 50 captures per class, LSTM non-recovery was 2% for translation, 58% for rotation and 62% for combined disturbances. The three physical examples comprise one per class, with about 77° peak heading error in the rotation example. The EKF comparisons use paired replay. We propose leading with the rotation and combined failures and reporting the all-event horizon outcomes given in our response to Reviewer 2, point 4. **Proposed locations · Abstract, Robot Capture and Initialization, Conclusion.**

### 3a. Tuning and uncertainty

The original architecture followed a 605-trial search. The EKF uses empirical straight and turning process covariances and a position-fix measurement covariance. The new held-out comparisons keep the LSTM architecture fixed and estimate normalization and EKF parameters within the fit split. LSTM predictions are point estimates without calibrated predictive uncertainty. **Proposed locations · Navigation Models, Offline Estimator and Sensitivity Analyses.**

### 3b. Tracker-offset equations

We confirmed the sign in the robot frame. With zero heading along +y, the robot heading is wrapped tracker yaw plus π. The axle center is the room-frame tracker position minus 70 mm times (sin θ, cos θ), with θ the robot heading. This equals the addition along tracker yaw implemented in the code. Per-run large-turn median lever-arm estimates span 69.58–70.06 mm. **Proposed location · Experimental Setup, Ground Truth Tracking with HTC Vive, equations (2)–(3).**

### 4. Encoder calibration and motion distribution

The archived runs 1–9 fit used 12,732 of 12,823 displacements after filtering, with mean 0.111764 m and sample SD 1.404 mm. Dataset 9 also served as the original LSTM stopping run. The controller notebook requests MOVE 445.2 and integrates a nominal 0.1117553 m. The logs preserve requested motion, and executed counts remain unverified. At the ≥1° analysis cutoff, commands were turns in 3,561/12,142 (29.3%) archived fit-run rows and 1,485/2,700 (55.0%) live scored rows. The retained controller code uses a 20° turn threshold. **Proposed locations · Training Data, Step Calibration and split figure, Navigation Performance opening.**

### 5. Area and grid density

We quantify same-room grid sensitivity at 25, 50 and 100 mm in the response to Reviewer 2, point 6. The abstract will identify the 1.0 × 0.9 m workspace and stop-and-measure protocol. **Proposed locations · Abstract, Offline RSS-Feature Sensitivity, Limitations.**

## Reviewer 2

### 1. Paired replay and leave-one-run-out retraining

The nine paired recordings are scored on identical rows 20–319. Deployed inference grows from 20 to 25 rows and reproduces the logged positions to within 0.000287 mm. Against the original and calibrated position EKFs, the LSTM-minus-EKF paired heading differences are +1.62 [0.92, 2.54]° and +1.64 [0.93, 2.56]°. The position intervals are given in our response to Reviewer 1, point 1.

The ten cyclic folds each reserve one run for testing, its successor for stopping and eight for fitting. We fitted the full and incremental variants with seed 2026, batch 32, cap 222, patience 15 and restored best weights. Encoder calibration, normalization, EKF covariances and VLP offsets use the eight fit runs only. A shared row-zero reference pose initializes odometry and both EKFs, with scoring from row 19. Equal-weight means of held-out run medians were 37.28 mm / 5.10° for the full LSTM, 25.09 mm / 3.14° for the incremental LSTM, 32.45 mm / 1.59° for the original position EKF, and 19.91 mm / 1.59° for the calibrated position EKF. The archived batch-128, 40-epoch sensitivity yielded 37.60 mm / 6.37°. The fixed architecture reflects the prior 605-trial search, and hyperparameter selection was not nested within these folds. This is a single-seed, same-room comparison. The full variant selected epochs 2–132, stopped at epochs 17–147, and reached the cap in 0/10 folds. The incremental variant selected epochs 41–114, stopped at epochs 56–129, and reached the cap in 0/10 folds.

**Proposed locations · Live Navigation Performance and Offline Estimator and Sensitivity Analyses, with individual recording and fold results in the supplement.**

### 2. Classical comparators and computation

The fit-only pooled live correction subtracts the runs 1–8 mean VLP-minus-Vive offset of (−16.17, −25.06) mm. Its physical origin remains unresolved. The calibrated dynamic bias EKF, causal 20-step window and spatial EKF achieved 18.65 mm/1.85°, 18.68 mm/1.67°, and 17.04 mm/1.54° across recording medians. The fixed 20-row LSTM minus calibrated window differences were +8.31 [4.68, 11.99] mm and +1.48 [0.81, 2.51]°. The window carries a soft prior from before its first fix, and the LSTM carries accumulated odometry as input. The spatial EKF estimates a position-dependent mean residual with fit-only cross-validation and uses a temporally independent residual covariance. The separate dynamic-bias EKF models residual persistence. The paired replay provides no accuracy-based justification for extra LSTM computation over the calibrated position EKF on these recordings. Comparative online latency and on-device timing remain unmeasured. A future hybrid could learn measurement covariance from local signal quality while retaining a causal filter update. **Proposed locations · Navigation Models, Live Navigation Performance, Edge Implementation Considerations, Conclusion.**

### 3. Input ablations and drift

The matched single-seed full, incremental, no-VLP-heading and VLP-only fits yielded 29.04/27.75/30.48/34.51 mm and 3.53/3.94/3.49/7.04° across replay recording medians. The full versus incremental and no-heading median contrast intervals cross zero. Incremental retains commanded turn and removes absolute encoder pose and near-constant forward distance. The heading ablation removes VLP course and course change. Course uses atan2(Δx, Δy), output heading uses atan2(sine, cosine), and angular errors and course differences are wrapped. Missing VLP courses and course changes are zero-filled before normalization without a mask.

Across the ten held-out runs, 1,442 of 12,996 windows contained an encoder x or y outside its channel’s fit extrema. Only 19 endpoints exceeded the maximum fit drift. The supplement shows matched full and incremental errors for the same windows and plots position and heading errors alongside fit/test drift distributions. In fold 2, the full LSTM position median changed from 26.59 to 57.10 mm and the incremental LSTM position median changed from 19.22 to 19.27 mm. In fold 4, the full LSTM position median changed from 19.58 to 137.06 mm and the incremental LSTM position median changed from 17.85 to 19.33 mm. In fold 4, all rows above the fit P90 fall between indices 477 and 1741. Elapsed motion and drift co-vary, so the stratified results are descriptive. Live drift stays below the 811 mm training P90. **Proposed locations · Navigation Models and Offline Estimator and Sensitivity Analyses.**

### 4. Recovery criterion and all-event errors

Recovery is confirmed on the fifth consecutive sample below 50 mm and 10°. Each class contains 50 captures and 50 matched nominal windows. The relocation is between the prefix endpoint and the selected Vive pose, with the first scored command going into the next row. The nominal continuation follows its own recorded path. Windows reuse source recordings. The revised rates reflect both revised event selection and deployed history.

| Capture class | LSTM recovered | Original EKF recovered | Calibrated EKF recovered | At sample 50, LSTM | At sample 50, original EKF | At sample 50, calibrated EKF |
|---|---:|---:|---:|---:|---:|---:|
| Translation | 49/50 | 49/50 | 50/50 | 26.94 mm/3.98° | 40.58 mm/2.00° | 15.48 mm/2.00° |
| Rotation | 21/50 | 49/50 | 49/50 | 46.27 mm/8.43° | 41.50 mm/1.90° | 15.60 mm/1.90° |
| Combined | 19/50 | 47/50 | 50/50 | 49.64 mm/11.82° | 42.51 mm/1.65° | 17.57 mm/1.64° |

The horizon medians include all captures. The LSTM and calibrated EKF recovered on all matched nominal windows. Nominal recovery counts for the original EKF were 49, 47 and 49. **Proposed location · consolidated Robot Capture and Initialization section.**

### 5. Contribution and prior work

We agree that deriving course from successive positions is established. Chew et al. used photodiode VLP to guide a Cartesian CNC end effector. Amsters et al. combined photodiodes and odometry with an IEKF on a teleoperated robot and used an independent ultrasound reference. Our contribution is a closed-loop learned-fusion implementation on a differential-drive platform and a comparison that quantifies practical estimator trade-offs with separate Vive scoring. Proposed citations place this work alongside recurrent inertial odometry and differentiable filtering. [Chew et al.](https://doi.org/10.3390/electronics13020368) [Amsters et al.](https://doi.org/10.3390/s19235198) [Chen et al.](https://doi.org/10.1609/aaai.v32i1.12102) [Haarnoja et al.](https://proceedings.neurips.cc/paper/2016/hash/697e382cfd25b07a3e62275d3ee132b3-Abstract.html)

**Proposed locations · Introduction, Related Work, Contributions and Conclusion.**

### 6. Scale and fingerprint density

The 25/50/100 mm fits gave CNC median position errors of 22.33/23.76/23.94 mm on 528 non-overlapping survey locations. In dataset 10, VLP errors were 35.01/32.48/33.80 mm and 6.91/6.83/7.30°, while frozen-LSTM errors were 16.77/17.00/17.46 mm and 1.73/1.85/2.52°. These are row-zero-initialized results on rows 20–319. The experiment uses one grid phase, dense stopping labels and one small room. The abstract will state both the testbed size and the stop-and-measure protocol. **Proposed locations · Abstract, Offline RSS-Feature Sensitivity, Limitations.**

### 7. Tracker calibration and reference uncertainty

Each offline calibration fitted all three recorded correspondences. Archived planar RMS spans 1.00–2.71 mm. The unlinked candidate calibration has 4.99 mm archived and 4.92 mm transposed planar RMS, and the log-to-calibration linkage remains unresolved for the nine live recordings. Rescoring fixed dataset 10 predictions with the transposed rotation changed the offline position gap from 6.58 to 6.49 mm. This quantifies sensitivity on one offline interval. The −2.10° to −1.84° live straight-motion discrepancy includes tracking, mounting and motion effects. The verified lever-arm signs and 1.404 mm sample SD are given in our responses to Reviewer 1. The archive does not establish the origin of the earlier 0.00015 m value. Dedicated Vive studies motivate the discussion of alignment, tracking loss and reference geometry. [Niehorster et al.](https://doi.org/10.1177/2041669517708205) [Bauer et al.](https://doi.org/10.3390/s21051622)

**Proposed locations · Ground Truth Tracking with HTC Vive, Step Calibration, Limitations.**

### Organization and length

The proposed structure combines physical and simulated capture results in one section, consolidates limitations and shortens the edge implementation discussion. Detailed replay results belong in the supplement. Final pagination against the approximately 14-page target and highlighted manuscript locations are pending typesetting. **Proposed locations · Robot Capture and Initialization, Limitations, Edge Implementation Considerations.**
