# Iteration 4 follow-up

The [working manuscript](manuscript/README.md) uses the [seed-42 analysis](../iteration_4_followup_seed42/README.md).
See the [results and checks](../iteration_4_followup_seed42/RESULTS.md) for the comparison with the previous fits.
The live controller and recordings, the reviewer-seen manuscript in
`manuscript/reviewed`, and the Iteration 4 snapshot are unchanged.
Iteration 5 is in `../archive/iteration_5`.

## Current analysis

All 44 fits used seed 42 and validation-loss stopping with patience 50 and
a 500-epoch ceiling. The 40 leave-one-run-out fits select the incremental
LSTM and spatial EKF by mean run median position error across ten
Vive-guided runs. The remaining four networks used runs 1–8 for training
and 9 for stopping before replay on the nine closed-loop recordings.
The deployed LSTM is a separate, frozen reference.

The sibling analysis folder holds the checkpoints, training logs, full
results, and a frozen comparison baseline. Its README gives the workflow
for a rerun. Files at the top level of this folder, including
`queue_folds.py`, `finish_comparison.sh` and `refresh_results.py`, belong
to the earlier analysis. Retain them for the baseline checks. Running
the old refresh scripts would overwrite the current supplement.

## Editorial build

From `manuscript/`, run `bash scripts/build_submission_manuscripts.sh`.
This regenerates the saved-results notebook, verifies the two ZIPs and
checks the manuscript and response documents. The working PDF is
[main.pdf](manuscript/build/clean/main.pdf). The five PDFs and both
archives are in [output](manuscript/output/).

The manuscript text, figures and supplementary inputs are staged separately
from model training. After any future analysis rerun, update the staged
data and check the text and tables against the results before rebuilding.
The supplementary notebook checks saved results without requiring the
training environment or original repositories. The build does not submit
the paper.
