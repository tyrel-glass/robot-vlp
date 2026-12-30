# Drafting assessment

The computational assessment is sufficient to draft a materially more balanced round 2 response: paired nine-recording replay, run-level bootstrap intervals, fold-local LORO, comparator and ablation results, grid-density sensitivity, calibration summaries, and all-event simulated-capture outcomes are available. The drafts preserve the scope limits: recordings are reused, paths are not independent replications, LORO fits are budget-limited, recovery is simulated open-loop, the 20-step method is a prototype, and timing is not equivalent online latency.

The reviewer response and paper plan are written, but several requests cannot honestly be marked resolved from the supplied assessment alone:

- The current manuscript tracker-offset equations use plus signs despite the stated forward offset. Coordinate/yaw convention needs verification, then all affected ground-truth-derived values must be recomputed before the new numerical results are final.
- Unperturbed baseline non-recovery, live-run calibration provenance, tracker-to-robot yaw alignment, and the source/meaning of the 0.00015 m variation are not supplied.
- Input wrapping and zero/missing-value handling need confirmation from implementation; no behavior was inferred.
- Vive validation and learned odometry/filtering references need bibliographic verification; the exact claims behind manuscript references [23] and [19] should be checked.
- The reviewer response requests a formatted ~14-page paper; no manuscript edits or PDF rebuild have yet been made.

Accordingly, the response is explicitly labeled a draft and the proposed modifications are a plan, not a claim of completed manuscript revision. No citations or results were invented. The only files created in this stage are the three requested Markdown files in this work folder.

## Editor’s verification

The executed analysis reports nominal recovery of 98–100% for LSTM and 94–98% for the position-only EKF. The manuscript should report these alongside capture recovery of 46–60% and 84–90%, respectively. The tracker yaw used by the code is 180° from robot heading. Adding the offset using tracker yaw equals subtracting it using robot heading. The original checks on 3,387 large turns support a forward offset of 69.66 mm. The sign clarification leaves the implemented positions intact. The room transform is a separate issue. Report the original and corrected planar calibration residuals and the fixed-prediction sensitivity separately. The previously reported 0.15 mm step SD should be corrected to about 1.4 mm, which is the SD in the retained analysis. Runs 1–9 reproduce the stored translation conversion. Individual live run command provenance remains a separate verification task.
