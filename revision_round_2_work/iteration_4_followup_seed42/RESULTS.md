# Seed 42 results



Verified 44 fits. 0 reached the 500-epoch cap. Median duration was 183.5 epochs. Each fit restored its lowest validation loss. In 9 of the 40 cross-validation fits the best epoch was later than 222.

The ten-fold comparison selected Incremental LSTM and Spatial EKF. Changes below are relative to the archived pre-rerun estimates. Both the seed and stopping rule changed, so differences cannot be attributed to either alone.

## Ten Vive-guided runs

| method | Position mm | P90 mm | Heading deg | P90 deg | Position change mm |
|---|---|---|---|---|---|
| Spatial EKF | 19.28 | 33.68 | 1.83 | 4.26 | 0.00 |
| Spatial 20-step solve | 20.77 | 36.37 | 1.90 | 4.50 | 0.00 |
| Incremental LSTM | 27.13 | 49.55 | 3.00 | 7.85 | -0.02 |
| VLP-only LSTM | 29.12 | 54.63 | 5.14 | 15.78 | -0.74 |
| Position EKF | 32.45 | 47.54 | 1.59 | 3.75 | 0.00 |
| No-course LSTM | 33.12 | 64.30 | 6.73 | 14.14 | 2.37 |
| 20-step solve | 33.33 | 49.65 | 1.67 | 4.00 | 0.00 |
| Full LSTM | 34.01 | 65.81 | 4.37 | 13.15 | -0.68 |

At seed 42 the incremental model had lower median position error in 6/10 folds. The mean full minus incremental difference was 6.88 mm and 2.79 mm excluding run 4.

## Nine recorded trials

| method | Position mm | P90 mm | Heading deg | P90 deg | Position change mm |
|---|---|---|---|---|---|
| Spatial EKF | 17.05 | 26.60 | 1.54 | 4.64 | 0.00 |
| Spatial 20-step solve | 17.81 | 28.94 | 1.62 | 5.04 | 0.00 |
| Incremental LSTM | 27.48 | 53.28 | 3.18 | 9.36 | 0.09 |
| Deployed LSTM | 27.97 | 48.47 | 3.33 | 8.32 | 0.00 |
| Full LSTM | 29.17 | 49.83 | 3.39 | 8.31 | -2.61 |
| VLP-only LSTM | 31.25 | 60.35 | 7.07 | 19.10 | 6.70 |
| No-course LSTM | 32.16 | 60.92 | 4.19 | 9.10 | 5.96 |
| Position EKF | 43.94 | 53.39 | 1.71 | 4.75 | 0.00 |
| 20-step solve | 44.18 | 55.30 | 1.67 | 4.94 | 0.00 |
| Heading EKF | 44.59 | 55.81 | 2.14 | 6.37 | 0.00 |
| VLP | 50.12 | 84.58 | 9.39 | 23.10 | 0.00 |
| Odometry | 99.39 | 185.06 | 30.07 | 50.70 | 0.00 |

### Incremental LSTM minus Spatial EKF with paired 95% intervals

| metric | mean | low | high |
|---|---|---|---|
| heading_deg_median | 1.64 | 1.15 | 2.21 |
| heading_deg_p90 | 4.73 | 3.24 | 6.28 |
| position_mm_median | 10.42 | 7.38 | 14.40 |
| position_mm_p90 | 26.69 | 18.11 | 36.42 |

## Capture

| condition | method | confirmed_by_50 | inside_at_50 | median_at_50_mm | median_at_50_deg |
|---|---|---|---|---|---|
| Capture | Deployed LSTM | 90 | 73 | 39.13 | 6.70 |
| Capture | Incremental LSTM | 146 | 129 | 24.53 | 2.56 |
| Capture | Position EKF | 145 | 122 | 41.50 | 1.82 |
| Capture | Spatial EKF | 149 | 147 | 15.47 | 1.73 |
| Nominal | Deployed LSTM | 143 | 110 | 28.40 | 3.90 |
| Nominal | Incremental LSTM | 147 | 129 | 24.53 | 2.56 |
| Nominal | Position EKF | 149 | 120 | 41.81 | 1.85 |
| Nominal | Spatial EKF | 150 | 147 | 15.40 | 1.74 |

## Handover

| row | method | start | position_mm | heading_deg |
|---|---|---|---|---|
| 0 | Odometry | Vive | 0.00 | 0.00 |
| 0 | Odometry | Two-fix VLP | 58.38 | 10.73 |
| 19 | Odometry | Vive | 13.49 | 4.24 |
| 19 | Odometry | Two-fix VLP | 78.46 | 13.15 |
| 39 | Odometry | Vive | 22.99 | 6.82 |
| 39 | Odometry | Two-fix VLP | 73.75 | 11.74 |
| 0 | Spatial EKF | Vive | 0.00 | 0.00 |
| 0 | Spatial EKF | Two-fix VLP | 58.38 | 10.73 |
| 19 | Spatial EKF | Vive | 12.79 | 1.03 |
| 19 | Spatial EKF | Two-fix VLP | 25.64 | 2.03 |
| 39 | Spatial EKF | Vive | 16.70 | 1.75 |
| 39 | Spatial EKF | Two-fix VLP | 17.44 | 1.80 |
| 19 | Deployed LSTM | Vive | 22.90 | 3.06 |
| 19 | Deployed LSTM | Two-fix VLP | 27.54 | 3.30 |
| 39 | Deployed LSTM | Vive | 24.43 | 2.40 |
| 39 | Deployed LSTM | Two-fix VLP | 28.08 | 2.46 |
| 19 | Incremental LSTM | Vive | 24.06 | 4.06 |
| 19 | Incremental LSTM | Two-fix VLP | 24.06 | 4.06 |
| 39 | Incremental LSTM | Vive | 29.54 | 2.32 |
| 39 | Incremental LSTM | Two-fix VLP | 29.54 | 2.32 |

## Survey spacing

| model | training_rows | validation_median_mm | validation_p90_mm |
|---|---|---|---|
| Archived 25 | 1517 | 18.80 | 34.62 |
| Matched 25 | 1213 | 25.23 | 43.33 |
| Matched 50 | 319 | 24.42 | 43.69 |
| Matched 100 | 88 | 30.98 | 55.85 |

## Archived model with new random RSS draws

| sigma_fraction | method | position_median_mm | heading_median_deg |
|---|---|---|---|
| 0.02 | LSTM fusion | 18.10 | 1.72 |
| 0.02 | VLP only | 35.58 | 7.88 |
| 0.05 | LSTM fusion | 18.99 | 1.98 |
| 0.05 | VLP only | 37.03 | 9.88 |
| 0.10 | LSTM fusion | 23.07 | 2.96 |
| 0.10 | VLP only | 45.43 | 14.67 |

The original physical controller and trajectories remain unchanged. See the CSVs and stage logs for further checks.
