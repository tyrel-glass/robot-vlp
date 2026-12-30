# Primary ten-run comparison

Mean of run medians and 90th percentiles. Change is relative to the previous ten-run analysis. Replay and final checks are reported separately.

| Method | Position mm | P90 mm | Heading deg | P90 deg | Position change mm |
|---|---:|---:|---:|---:|---:|
| Spatial EKF | 19.28 | 33.68 | 1.83 | 4.26 | +0.00 |
| Spatial 20-step solve | 20.77 | 36.37 | 1.90 | 4.50 | +0.00 |
| Incremental LSTM | 27.13 | 49.55 | 3.00 | 7.85 | -0.02 |
| VLP-only LSTM | 29.12 | 54.63 | 5.14 | 15.78 | -0.74 |
| Position EKF | 32.45 | 47.54 | 1.59 | 3.75 | +0.00 |
| No-course LSTM | 33.12 | 64.30 | 6.73 | 14.14 | +2.37 |
| 20-step solve | 33.33 | 49.65 | 1.67 | 4.00 | +0.00 |
| Full LSTM | 34.01 | 65.81 | 4.37 | 13.15 | -0.68 |
