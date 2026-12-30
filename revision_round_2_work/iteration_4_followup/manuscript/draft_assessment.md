# Sensors-117101-2026 | Round-two draft assessment

**Pre-audit draft, 25 December 2026. Hold for author and evidence review.** No submission, upload, message or change to the sibling repository was made.

## Decision and reading order

The revised paper supports a closed-loop demonstration and a narrower comparison of estimators. It gives no accuracy reason to incur the LSTM workload over the corrected position EKF. The change in interpretation rests on the constant offset fitted post hoc on runs 1–8. It was not fitted on live labels. A causal explanation of that offset is still missing.

On the nine common trajectories, the mean recording medians were 27.97 mm for the deployed LSTM, 43.91 mm for the original position EKF and 18.15 mm for the corrected EKF. Corrected EKF medians were lower on both metrics in all nine recordings. The deployed-minus-corrected position contrast was +9.81 mm [6.24, 13.48]. The direct fixed-20 contrast was +8.31 mm [4.68, 11.99]. Only the first uses deployment history. Simulated rotation and combined non-recovery were 58% and 62% for the LSTM. The archived dataset 10 comparison remains a single historical observation.

| Draft | Pages | Status |
|---|---:|---|
| [Clean manuscript](output/pdf/Sensors-117101-2026_clean.pdf) | 14 | Built with latexmk, pdfLaTeX and BibTeX |
| [Highlighted manuscript](output/pdf/Sensors-117101-2026_marked.pdf) | 14 | Built from the same clean rendering, with changes and margin lines |
| [Point-by-point response](output/pdf/Sensors-117101-2026_response_to_reviewers.pdf) | 9 | Built with Pandoc and XeLaTeX. Editor, six R1 points including 3a/3b, seven R2 points and questionnaire |
| [Supplement](output/pdf/Sensors-117101-2026_supplement.pdf) | 9 | Built with S1–S7, including moved trajectory plots and RSS sweeps |
| [Cover letter](output/pdf/Sensors-117101-2026_cover_letter.pdf) | 1 | Built with Pandoc and XeLaTeX. Unsigned draft for author review |

[Manuscript ZIP](output/Sensors-117101-2026_source.zip) · [Supplement ZIP](output/Sensors-117101-2026_supplement_files.zip) · [Executed notebook](supplement/round2_supplement.ipynb) · [Verification record](build/verification.json)

## What changed

The paper uses the active [main file](source/main.tex) and eight section inputs. The older live-navigation and training-performance files remain inactive. The new data split is a native LaTeX figure. It replaces the previous graphic and documents run 9's dual role. The active bibliography retains the cited entries and IEEE control entry. The author block and biographies are inherited. The assistance disclosure explicitly awaits verification.

The point-by-point [Markdown](response/response_to_reviewers.md) is the single editable response source. The build renders this file directly, avoiding a second reply generator or stale template. The [cover letter](response/cover_letter.md) uses the same layout. Earlier iteration files are untouched.

| Reviewed item | Round two |
|---|---|
| Table VI | Descriptive Table VI. Paired replay in VII, ablations in VIII |
| Table VII | Historical Table XI. Ten held-out runs in X |
| Table VIII | Table IX and Fig. 9 with nominal counts, all-event horizon errors and confirmation curves |
| Chew [19] and Amsters [23] | [23] and [24]. New learned odometry/filtering [17]–[18] and Vive validation [29]–[30] |
| Long device estimates | Section X gives a scoped gate-product count. No board latency claim |

## Provenance and checks

- The sibling's round-one [build record](reviewed/build_provenance.txt) identifies an uncommitted source snapshot. The sibling root PDF matched the archived clean PDF byte for byte. The archived clean PDF has SHA-256 6b4bfa8d40b5c63424bc3fe04c52a17852eea278e723dbfcf9601e26c26f7af0. We used this local submission record as the reviewer-seen baseline. No portal proof was accessed. The older Git tag in the original builder predates this review.
- The selected original sources, bibliography, class, build assets and active graphics in [reviewed](reviewed/) match the [archived source inventory](reviewed/source_manifest.sha256). The adapted builder expands old and new trees separately. [Source diff](build/changes.diff) and [latexdiff output](build/changes.tex) preserve deletions for inspection. The latter is a comparison record, not a compilation target.
- To keep response locations stable, the marked PDF highlights rendered changes against the matching archived PDF. Runs of four or more unchanged tokens are exempted, even if moved. Yellow shows added or reworded text and outlines flag replacement graphics. This can flag reflow and miss short changes embedded in repeated phrases. Removed passages are absent from the marked pages. The source comparison is authoritative for deletions and formatting changes. The [line index](build/line_index.txt) and [47 checked ranges](build/location_check.txt) refer to the marked copy. Recheck lines and the two figure outlines after repagination.
- The notebook recalculated per-recording summaries and bootstrap intervals, verified 37,800 replay rows, 10,800 ablation rows, 12,996 matched endpoints per held-out method including the short fit, 45,000 nominal/capture rows and 2,400 density rows. It checked the event starts, fifth-sample confirmations, sample-50 outcomes and all three reference shifts. The 20 checkpoint reloads and 36 prefix tests are stored diagnostics. They were not rerun against the models.
- The [two preserved inventories](evidence/) contain 101 release and 114 archive hashes. A read-only comparison found [no mismatches](build/inventory_check.json). The new [draft inventory](draft_v1.sha256) separately covers inputs and deliverables in this folder. No verifier that replaces the earlier manifests was run.
- The first fresh ZIP test stopped on an I/O error during a repeated PDF pass. A [clean rebuild](build/bundle_check.txt) used two draft passes, BibTeX and a final full rendering in an empty local folder. Its bibliography and page-layout text matched. The [supplement ZIP test](build/supplement_check.txt) reran the notebook checks and reproduced all six generated table inputs in a separate empty folder.
- No unresolved references, missing characters, missing assets or BibTeX warnings remained. The supplied IEEE class retains its class-name and output-box warnings, including the oversized first-page header boxes also present in the reviewed build. A float warning remains on p. 10. Rendered page inspection showed the two capture figures, table and text in bounds. No overfull body paragraph was flagged. The response, cover and supplementary logs contain no overfull boxes.

## Evidence limits and next audit

1. Reconcile reference geometry with the actual live calibration if further records exist. Three in-fit CNC points and fixed-prediction rescoring do not establish an independent live error bound. Confirm the mounting convention, physical rotation example, requested versus executed counts and step dispersion against raw records.
2. Keep the estimation and control questions separate. One trajectory per cell, one physical capture per type and reused open-loop segments cannot establish comparative controller performance. The changed splice boundary, selected events and history prevent attributing the shift in recovery to one cause.
3. Check the sensitivity to fold 4, overlapping fits, non-nested architecture selection and single seed. Results from any separate iteration-four experiments are outside this draft. The spatial mean and distance-decaying bias are partial controls. Full spatial covariance, transfer, sparse-only stopping and measured target timing remain open.
4. The supplement reproduces saved-output checks. It is not the complete raw-data, training-code and model archive. Verify model/history pairs, independent regeneration, public archive contents, citation metadata, author details and assistance disclosure before considering release. The local project citation makes no claim that the round-two package is public.
