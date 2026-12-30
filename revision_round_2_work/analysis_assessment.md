# Round 2 computational assessment

## Scope and interpretation

- The archived LSTM was replayed on the same nine recorded trajectories as the comparators, using a common Vive pose at sample 0 and samples 20–319 for scoring. Encoder poses use subsequent recorded increments. The intervals resample the nine complete recordings with equal weight. They describe these recordings and do not capture variation across additional paths or closed-loop trajectories for the new estimators.
- The 20-step estimator fits a causal pose window with encoder motion factors and VLP position factors. It fixes the carried boundary with a soft prior and linearizes about a forward rollout. Its regularization and boundary weights were chosen as a simple prototype. The bias EKF uses distance-dependent exponential decay estimated from lagged training residuals and a 75/25 bias/white variance split. These are individual baseline specifications. Replay timing includes Python and framework overhead. Archived LSTM inference is batched, so the timing table does not compare equivalent per-sample online latency.
- The LORO and ablation fits use the paper architecture and Nadam learning rate with a **budget-limited protocol** of batch size 128, 40 epochs maximum and patience 6. The manuscript training used batch size 32 and ran 222 epochs. The normalization and weights are fitted within each fit split. LORO holds out one whole test run and another for stopping. Covariances use the fit runs. Archived encoder conversion coefficients were retained, including calibration information from runs 1–9. The separate fold-local replay refits forward and turn coefficients using only fit runs. Both use the independent CNC front end and archived per-run reference transforms. Use the fold-local replay for the main LORO interpretation.
- All ablations have a matched retrained full-input control and identical training, validation and nine-recording replay. Drift uses a common odometry trace, and these bins are descriptive. Cap hits and learning curves constrain claims about final architecture performance. The comparison uses one seed.
- Nominal recovery uses the original trajectory at the same event insertion step, with identical method-specific initialization and angle derivation. Capture traces are the saved Round 1 traces. The five consecutive qualifying steps can complete through the end of the horizon, and their first step is recorded. Events can share recordings and overlap. Fixed-horizon errors include every event.
- The grid experiment includes an archived 25 mm reference and matched 25, 50 and 100 mm fits with an internal block holdout from survey 1 and independent scoring on survey 2. The frozen LSTM was trained using the archived VLP front end. One grid phase and seed were tested.
- Tracker-offset estimates from the retained navigation rows subtract the calibrated forward step because these rows follow a turn and translation. Calibration RMS values are in-sample over three alignment points. The alternative reference comparison holds predictions fixed and does not include retraining. Both the command calibration and axle-motion assumption affect the offset estimate.


## Paired replay, mean of nine per-run statistics

| method | position_mm_median | heading_deg_median | position_mm_p90 | heading_deg_p90 |
| --- | --- | --- | --- | --- |
| 20-step estimator | 44.2995 | 1.6536 | 55.4191 | 4.9049 |
| Archived LSTM | 26.9951 | 3.1538 | 46.9791 | 7.9931 |
| Bias EKF | 44.0621 | 1.8661 | 53.8212 | 5.4971 |
| Heading EKF | 44.5709 | 2.1392 | 55.7813 | 6.3682 |
| Odometry | 99.0736 | 29.9722 | 184.8562 | 50.6806 |
| Position EKF | 43.9115 | 1.7094 | 53.3763 | 4.7398 |
| VLP | 50.0443 | 9.3832 | 84.5651 | 23.0728 |

## Host replay timing, median across runs

| method | ms_per_sample |
| --- | --- |
| 20-step estimator | 6.5404 |
| Archived LSTM (batched) | 2.9644 |
| Bias EKF | 0.0619 |
| Heading EKF | 0.1623 |
| Odometry | 0.0006 |
| Position EKF | 0.1132 |
| VLP | 0.0004 |

## Archived LSTM minus comparator, run bootstrap

| metric | comparator | runs | mean_paired_difference | low | high |
| --- | --- | --- | --- | --- | --- |
| position_mm_median | 20-step estimator | 9 | -17.3045 | -21.0287 | -13.6365 |
| position_mm_median | Bias EKF | 9 | -17.0671 | -19.6429 | -14.4754 |
| position_mm_median | Heading EKF | 9 | -17.5759 | -20.6611 | -14.5289 |
| position_mm_median | Odometry | 9 | -72.0785 | -105.003 | -41.7291 |
| position_mm_median | Position EKF | 9 | -16.9164 | -20.0027 | -13.6899 |
| position_mm_median | VLP | 9 | -23.0492 | -27.7693 | -17.6677 |
| heading_deg_median | 20-step estimator | 9 | 1.5002 | 0.8095 | 2.5327 |
| heading_deg_median | Bias EKF | 9 | 1.2877 | 0.7706 | 2.0029 |
| heading_deg_median | Heading EKF | 9 | 1.0146 | 0.4843 | 1.7039 |
| heading_deg_median | Odometry | 9 | -26.8184 | -37.1702 | -17.4101 |
| heading_deg_median | Position EKF | 9 | 1.4444 | 0.7773 | 2.4052 |
| heading_deg_median | VLP | 9 | -6.2294 | -7.4347 | -5.0725 |
| position_mm_p90 | 20-step estimator | 9 | -8.44 | -14.2464 | -2.3721 |
| position_mm_p90 | Bias EKF | 9 | -6.8421 | -11.4628 | -1.9205 |
| position_mm_p90 | Heading EKF | 9 | -8.8022 | -13.0849 | -4.2633 |
| position_mm_p90 | Odometry | 9 | -137.8772 | -186.6224 | -88.9345 |
| position_mm_p90 | Position EKF | 9 | -6.3972 | -11.5743 | -0.9103 |
| position_mm_p90 | VLP | 9 | -37.5861 | -43.1437 | -31.917 |
| heading_deg_p90 | 20-step estimator | 9 | 3.0882 | 0.9297 | 5.8482 |
| heading_deg_p90 | Bias EKF | 9 | 2.496 | 0.2149 | 5.0602 |
| heading_deg_p90 | Heading EKF | 9 | 1.6249 | -1.0482 | 4.1961 |
| heading_deg_p90 | Odometry | 9 | -42.6875 | -61.9773 | -25.2693 |
| heading_deg_p90 | Position EKF | 9 | 3.2532 | 1.5545 | 5.7912 |
| heading_deg_p90 | VLP | 9 | -15.0798 | -17.6189 | -12.1288 |

## Reference-frame sensitivity, fixed predictions

| run | method | position_mm_median | heading_deg_median | position_mm_p90 | heading_deg_p90 |
| --- | --- | --- | --- | --- | --- |
| alternative | LSTM | 17.8726 | 1.6561 | 34.9234 | 4.0121 |
| alternative | Position EKF | 24.3643 | 1.2728 | 34.6356 | 3.103 |
| archived | LSTM | 17.825 | 1.656 | 34.8539 | 4.0334 |
| archived | Position EKF | 24.4033 | 1.3104 | 34.592 | 3.0782 |

## Tracker geometry and calibration

| run | turns | offset_mm | current_turn_mm | reverse_turn_mm | forward_error_deg | step_sd_mm | old_calibration_rms_mm | new_calibration_rms_mm | center_change_median_mm | yaw_change_median_deg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 436 | 69.7608 | 4.096 | 263.915 | 1.9468 | 1.811 | 4.7549 | 2.5464 | 0.0582 | 0.0248 |
| 2 | 436 | 69.6856 | 4.0514 | 263.2565 | 1.9871 | 3.9377 | 2.7392 | 2.6617 | 0.0118 | 0.0042 |
| 3 | 401 | 69.8213 | 3.6772 | 263.0969 | 1.7707 | 1.2612 | 14.8639 | 2.6407 | 0.3372 | 0.0906 |
| 4 | 435 | 69.8082 | 3.4555 | 263.5561 | 1.8243 | 3.327 | 14.3775 | 2.4151 | 0.2051 | 0.0941 |
| 5 | 268 | 69.7985 | 3.6112 | 260.462 | 1.8186 | 1.3486 | 5.2811 | 2.6134 | 0.0479 | 0.0255 |
| 6 | 401 | 69.6541 | 3.7042 | 262.417 | 1.816 | 1.2821 | 5.5064 | 2.4921 | 0.0567 | 0.0311 |
| 7 | 310 | 69.5773 | 3.3867 | 262.3391 | 1.7727 | 1.4219 | 16.7686 | 1.2819 | 2.821 | 0.0894 |
| 8 | 442 | 69.6651 | 3.6188 | 263.612 | 1.8518 | 1.2785 | 10.4054 | 1.1902 | 0.5397 | 0.0702 |
| 9 | 168 | 70.0626 | 3.3867 | 268.045 | 1.9747 | 4.5733 | 6.507 | 1.9741 | 0.1774 | 0.0399 |
| 10 | 90 | 69.6947 | 3.4615 | 265.929 | 1.9871 | 1.8951 | 6.1835 | 2.1714 | 0.074 | 0.0328 |

## Encoder step calibration

| runs | samples | mean_m | sd_mm | counts_per_cm |
| --- | --- | --- | --- | --- |
| 8 | 12059 | 0.1118 | 1.3939 | 39.8189 |
| 9 | 12732 | 0.1118 | 1.4036 | 39.8162 |

## Recovery and unconditional event errors

| scenario | method | condition | events | recovery_percent | horizon_position_mm | horizon_heading_deg | event_median_position_mm | event_median_heading_deg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Combined | LSTM | Capture | 50 | 58.0 | 33.0521 | 9.0627 | 35.7381 | 11.4915 |
| Combined | LSTM | Nominal | 50 | 100.0 | 27.4954 | 1.9802 | 26.1103 | 2.6491 |
| Combined | Position-only EKF | Capture | 50 | 90.0 | 40.961 | 1.9875 | 48.2981 | 8.5068 |
| Combined | Position-only EKF | Nominal | 50 | 98.0 | 45.7176 | 1.5263 | 44.4019 | 1.6455 |
| Rotation only | LSTM | Capture | 50 | 46.0 | 29.5185 | 11.1512 | 46.2979 | 13.7387 |
| Rotation only | LSTM | Nominal | 50 | 98.0 | 26.9657 | 3.2247 | 25.2044 | 2.6703 |
| Rotation only | Position-only EKF | Capture | 50 | 86.0 | 42.4348 | 1.7591 | 48.837 | 11.0091 |
| Rotation only | Position-only EKF | Nominal | 50 | 94.0 | 43.6089 | 1.4799 | 43.0499 | 1.594 |
| Translation only | LSTM | Capture | 50 | 60.0 | 29.556 | 6.8403 | 37.84 | 4.7572 |
| Translation only | LSTM | Nominal | 50 | 100.0 | 25.9493 | 3.0177 | 25.4786 | 2.7714 |
| Translation only | Position-only EKF | Capture | 50 | 84.0 | 39.3164 | 2.9476 | 48.0753 | 3.6362 |
| Translation only | Position-only EKF | Nominal | 50 | 98.0 | 42.1689 | 1.8986 | 43.7278 | 1.6004 |

## CNC density

| model | spacing_mm | training_rows | validation_rows | validation_median_mm | validation_p90_mm |
| --- | --- | --- | --- | --- | --- |
| Archived 25 | 25 | 1517 | 528 | 18.8014 | 34.6192 |
| Matched 25 | 25 | 1213 | 528 | 22.3289 | 45.6661 |
| Matched 50 | 50 | 319 | 528 | 23.757 | 42.3334 |
| Matched 100 | 100 | 88 | 528 | 23.9385 | 47.6107 |

## Navigation density, frozen fusion

| run | method | position_mm_median | heading_deg_median | position_mm_p90 | heading_deg_p90 |
| --- | --- | --- | --- | --- | --- |
| Archived 25 | Frozen LSTM | 16.4031 | 1.9338 | 35.6286 | 4.6428 |
| Archived 25 | VLP | 35.4356 | 7.4296 | 55.3023 | 20.5916 |
| Matched 100 | Frozen LSTM | 17.4554 | 2.5202 | 37.026 | 5.6622 |
| Matched 100 | VLP | 33.7969 | 7.3036 | 58.2103 | 20.793 |
| Matched 25 | Frozen LSTM | 16.7667 | 1.7331 | 32.1653 | 4.3228 |
| Matched 25 | VLP | 35.0062 | 6.9123 | 63.3848 | 20.1485 |
| Matched 50 | Frozen LSTM | 16.9995 | 1.8481 | 34.8274 | 4.4262 |
| Matched 50 | VLP | 32.4767 | 6.8312 | 54.9554 | 18.7723 |

## Prefix invariance checks

| method | prefix_max_abs_delta |
| --- | --- |
| Odometry | 0.0 |
| Archived LSTM | 0.0 |
| Position EKF | 0.0 |
| Heading EKF | 0.0 |
| Bias EKF | 0.0 |
| 20-step estimator | 0.0 |

## Fold-local encoder recalibration, 10 folds

| run | method | position_mm_median | heading_deg_median | position_mm_p90 | heading_deg_p90 |
| --- | --- | --- | --- | --- | --- |
| 1 | LSTM | 33.4711 | 3.6185 | 60.3851 | 9.3599 |
| 1 | Position EKF | 47.763 | 1.7527 | 72.0882 | 3.8226 |
| 2 | LSTM | 30.1892 | 3.8614 | 70.9403 | 13.4609 |
| 2 | Position EKF | 36.2384 | 1.3527 | 51.9981 | 3.6803 |
| 3 | LSTM | 40.0436 | 4.7472 | 79.5481 | 14.0002 |
| 3 | Position EKF | 39.9634 | 1.5046 | 67.9613 | 3.8344 |
| 4 | LSTM | 98.132 | 29.7836 | 314.8712 | 60.8814 |
| 4 | Position EKF | 28.843 | 2.3004 | 40.8113 | 4.9856 |
| 5 | LSTM | 26.1015 | 3.0444 | 50.4941 | 8.3847 |
| 5 | Position EKF | 25.7004 | 1.5506 | 35.1207 | 3.7422 |
| 6 | LSTM | 43.5819 | 5.6911 | 75.2079 | 18.2257 |
| 6 | Position EKF | 27.4966 | 1.9266 | 45.1125 | 4.3873 |
| 7 | LSTM | 37.8481 | 3.3373 | 63.121 | 9.2221 |
| 7 | Position EKF | 48.5963 | 1.75 | 60.3184 | 3.8002 |
| 8 | LSTM | 28.9262 | 3.564 | 55.8463 | 9.8189 |
| 8 | Position EKF | 20.6706 | 1.3872 | 32.5004 | 3.5684 |
| 9 | LSTM | 17.9024 | 2.6433 | 34.8564 | 6.803 |
| 9 | Position EKF | 24.0224 | 1.1005 | 33.3317 | 2.7936 |
| 10 | LSTM | 19.7823 | 3.4432 | 43.0034 | 7.9878 |
| 10 | Position EKF | 25.177 | 1.2572 | 35.8911 | 2.8455 |

## Leave-one-run-out, archived encoder coefficients

| run | method | position_mm_median | heading_deg_median | position_mm_p90 | heading_deg_p90 |
| --- | --- | --- | --- | --- | --- |
| 1 | LSTM | 34.8318 | 3.6844 | 60.5852 | 9.756 |
| 1 | Position EKF | 47.7782 | 1.7585 | 72.133 | 3.8501 |
| 2 | LSTM | 29.9815 | 3.9865 | 69.9206 | 14.179 |
| 2 | Position EKF | 36.3028 | 1.3657 | 51.9828 | 3.684 |
| 3 | LSTM | 40.4524 | 4.8264 | 77.7355 | 13.6653 |
| 3 | Position EKF | 39.9231 | 1.5006 | 67.7783 | 3.8409 |
| 4 | LSTM | 80.3034 | 12.31 | 230.7851 | 43.496 |
| 4 | Position EKF | 28.8186 | 2.4083 | 40.6884 | 5.1706 |
| 5 | LSTM | 25.8715 | 3.2665 | 49.6481 | 8.8585 |
| 5 | Position EKF | 25.7784 | 1.5747 | 35.3805 | 3.925 |
| 6 | LSTM | 43.1576 | 5.7567 | 76.3484 | 18.6467 |
| 6 | Position EKF | 27.4817 | 1.9141 | 45.3642 | 4.3543 |
| 7 | LSTM | 33.9853 | 2.8222 | 54.2566 | 7.8789 |
| 7 | Position EKF | 48.6828 | 1.7498 | 60.1479 | 3.8536 |
| 8 | LSTM | 28.2066 | 3.5556 | 54.4036 | 9.6312 |
| 8 | Position EKF | 20.7133 | 1.4277 | 32.6138 | 3.5916 |
| 9 | LSTM | 18.5838 | 2.5293 | 35.4982 | 6.5548 |
| 9 | Position EKF | 24.0624 | 1.1074 | 33.3991 | 2.788 |
| 10 | LSTM | 20.7432 | 3.3927 | 45.5217 | 8.8626 |
| 10 | Position EKF | 24.9782 | 1.2404 | 35.4975 | 2.8738 |

## LORO, mean of per-run statistics

| method | position_mm_median | heading_deg_median | position_mm_p90 | heading_deg_p90 |
| --- | --- | --- | --- | --- |
| LSTM | 37.5978 | 6.3734 | 84.8274 | 15.8145 |
| Position EKF | 32.4471 | 1.5882 | 47.5134 | 3.746 |

## Ablation, mean of nine per-run statistics

| method | position_mm_median | heading_deg_median | position_mm_p90 | heading_deg_p90 |
| --- | --- | --- | --- | --- |
| full | 31.6214 | 4.7313 | 54.5843 | 12.8668 |
| incremental | 46.3595 | 8.0501 | 85.9815 | 24.0754 |
| no_vlp_heading | 32.907 | 4.7906 | 58.541 | 12.522 |
| vlp_only | 24.9779 | 6.3645 | 48.9252 | 17.2307 |

## Ablation minus matched full-input control, run bootstrap

| metric | variant | mean_difference | low | high |
| --- | --- | --- | --- | --- |
| position_mm_median | incremental | 14.738 | 10.2158 | 19.102 |
| position_mm_median | no_vlp_heading | 1.2856 | -2.798 | 5.0107 |
| position_mm_median | vlp_only | -6.6436 | -8.623 | -4.8507 |
| heading_deg_median | incremental | 3.3188 | 1.9076 | 4.9012 |
| heading_deg_median | no_vlp_heading | 0.0593 | -0.5798 | 0.7911 |
| heading_deg_median | vlp_only | 1.6333 | 0.6363 | 2.6033 |
| position_mm_p90 | incremental | 31.3972 | 22.1087 | 42.5291 |
| position_mm_p90 | no_vlp_heading | 3.9567 | -1.9287 | 9.5626 |
| position_mm_p90 | vlp_only | -5.6591 | -9.0166 | -1.9898 |
| heading_deg_p90 | incremental | 11.2086 | 6.3895 | 17.1695 |
| heading_deg_p90 | no_vlp_heading | -0.3448 | -1.6752 | 1.0728 |
| heading_deg_p90 | vlp_only | 4.3638 | 1.7322 | 6.5836 |

## Drift stratification, training P90 = 810.99 mm

| method | drift_band | samples | position_mm | heading_deg |
| --- | --- | --- | --- | --- |
| full | At/below training P90 | 2700 | 30.5081 | 4.492 |
| incremental | At/below training P90 | 2700 | 45.7803 | 7.5965 |
| no_vlp_heading | At/below training P90 | 2700 | 31.6427 | 4.5926 |
| vlp_only | At/below training P90 | 2700 | 24.7609 | 6.2038 |

## Budget and learning curves

| model | epochs | hit_cap | best_epoch | best_validation_loss |
| --- | --- | --- | --- | --- |
| fold_10 | 40 | True | 39 | 0.009 |
| fold_1 | 40 | True | 40 | 0.0133 |
| fold_2 | 40 | True | 40 | 0.0106 |
| fold_3 | 19 | False | 13 | 0.0598 |
| fold_4 | 40 | True | 40 | 0.0043 |
| fold_5 | 36 | False | 30 | 0.0216 |
| fold_6 | 40 | True | 39 | 0.0065 |
| fold_7 | 40 | True | 40 | 0.0087 |
| fold_8 | 40 | True | 40 | 0.0034 |
| fold_9 | 40 | True | 40 | 0.0051 |
| isolated_fold_10 | 40 | True | 39 | 0.0083 |
| isolated_fold_1 | 40 | True | 39 | 0.0112 |
| isolated_fold_2 | 40 | True | 40 | 0.0098 |
| isolated_fold_3 | 19 | False | 13 | 0.0672 |
| isolated_fold_4 | 40 | True | 40 | 0.004 |
| isolated_fold_5 | 40 | True | 38 | 0.0206 |
| isolated_fold_6 | 40 | True | 38 | 0.0067 |
| isolated_fold_7 | 38 | False | 32 | 0.0102 |
| isolated_fold_8 | 40 | True | 36 | 0.0039 |
| isolated_fold_9 | 40 | True | 40 | 0.0047 |
| ablation_full | 40 | True | 40 | 0.0041 |
| ablation_incremental | 40 | True | 40 | 0.0048 |
| ablation_no_vlp_heading | 40 | True | 39 | 0.0036 |
| ablation_vlp_only | 40 | True | 38 | 0.0102 |

