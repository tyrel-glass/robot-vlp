# Sensors-117101-2026

**Fusion of Visible Light Positioning and Odometry for Robot Navigation**

Dr. Ponnalagu R N  
Associate Editor, *IEEE Sensors Journal*

Dear Dr. Ponnalagu,

Thank you for the decision of 24 November 2026 and the opportunity to rework this manuscript for a further full review.

The revised manuscript distinguishes the physical demonstration of closed-loop LSTM navigation from the comparison of estimators on common trajectories. We retrained four LSTM variants and evaluated four classical estimators in ten leave-one-run-out folds on the Vive-guided runs. We then replayed the estimators on the same nine closed-loop trial recordings.

The deployed LSTM achieved lower median position error than the position-only EKF on all nine recordings. Modeling spatial bias in VLP fixes reversed that ordering on every recording. The mean recording medians were 17.05 mm and 1.54° for the spatial EKF and 27.48 mm and 3.18° for the incremental LSTM. We report paired bootstrap intervals and explain how systematic VLP error affects this comparison. The results give little evidence that routine navigation in this setting warrants the added recurrent computation.

The deployed LSTM confirmed recovery in 90 of 150 simulated displacements. The incremental LSTM reached the recovery criterion sooner than the spatial EKF (median 13 versus 24 moves), but the spatial EKF was within tolerance more often at move 50 (147 versus 129 events). We compared each event with the same movements during uninterrupted navigation and included all events in the final error summaries. We also examined initialization at the handover from odometry, fingerprint density and reference geometry. Repeated physical trials are needed to compare the controllers directly.

The accompanying clean and highlighted manuscripts share pagination. The point-by-point response identifies the revised sections, figures and tables. The supplement gives recording-level data, diagnostics and the analysis of saved predictions.

Sincerely,

Tyrel Glass, Daniel Konings, Mathew Legg and Fakhrul Alam
