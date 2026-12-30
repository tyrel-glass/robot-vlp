# Run 10 RSS sensitivity

Run these commands from `iteration_4_followup_seed42`. They use CPU inference with one compute thread. The original analysis dependencies, archived inputs and read-only `../iteration_4_followup` must remain available.

```sh
~/miniforge3/envs/robot-vlp/bin/python -B rss42.py historical
~/miniforge3/envs/robot-vlp/bin/python -B rss42.py audit
~/miniforge3/envs/robot-vlp/bin/python -B rss42.py replay incremental
```

| Protocol | Seed change for random gains | Encoder initialization | Scored rows, zero-based | Estimators |
|---|---|---|---|---|
| Historical WP4 | 20260930 → 42 | Constant offset aligning the encoder with Vive at row 19 | 19–318 (300) | Archived VLP and archived 20-step LSTM |
| Secondary | 2026 → 42 | Reintegrated from Vive at row 0 | 21–319 (299) | Archived VLP, spatial EKF calibrated on runs 1–8 and a seed 42 refit |

Both protocols perturb extracted amplitudes before standardization. The fixed fingerprint network produces new positions, from which each replay recomputes course and course change. All 354 rows and all four carriers participate in each draw. The generator uses NumPy `default_rng(42)`, in order of increasing noise level (2%, 5%, 10%), 30 independent sequences per level. Each gain is the larger of 0.01 and one plus a zero-mean normal draw. Random summaries take the median of each sequence-level metric across draws. These tests cover extracted features only. They do not quantify physical changes to the receiver or lighting.

## Historical outputs

`historical` runs the sibling round-one WP4 implementation with its original model inputs and plotting code. The two PDFs and the reported table in the read-only baseline matched the original WP4 artifacts byte for byte before regeneration. SHA-256 checks cover the held-out and raw files, scaler metadata, both frozen networks and the matched WP1 odometry reference.

`WP4_source_gain_sensitivity/` contains all 62 systematic and 180 random method rows, the summaries, the reported LaTeX table and the single-carrier and random plots (PDF and PNG). The extra common-gain plot retains the original diagnostic sweep. The reported table omits common gains. Position units are metres in these files.

The seed 42 systematic CSV matches the archive byte for byte. Maximum absolute VLP reconstruction error was 1.65723 × 10⁻⁷ m per coordinate. The 10% noise rows below give medians across 30 draws. Position values in this comparison use millimetres.

| Estimator | Baseline position | 10% position | Baseline heading | 10% heading |
|---|---:|---:|---:|---:|
| VLP | 35.46 | 45.43 | 7.43° | 14.67° |
| Archived LSTM | 17.83 | 23.07 | 1.66° | 2.96° |

## Secondary outputs

`audit` checks the previous incremental model and seed 2026 against all 345 rows of the previous `rss_results.csv` and the 10% table. The largest absolute difference was 7.11 × 10⁻¹⁵ in the CSV units. The LaTeX rows matched exactly. The audit discards its predictions.

For a separate seed 42 check, the secondary gain generator reproduced all 90 historical random VLP draws on rows 19–318. Maximum discrepancies were below 10⁻¹⁶ m and 10⁻¹⁴ degrees. All four archived follow-up checkpoints produced 299 finite poses each on the last 10% draw using the secondary interval. Those checks used only frozen checkpoints. The seed 42 refits supply the final secondary LSTM results.

`replay` accepts `full`, `incremental`, `no_vlp_heading` or `vlp_only`. It requires a completed seed 42 fold-zero job with matching variant, split and model path. It uses the same feature masks as the refit. The 115 conditions per estimator comprise the unperturbed run, 24 single-carrier changes and 90 random draws. The script checks the 50 fixed VLP and EKF rows against the previous results before publishing.

Each successful replay replaces the selected variant's four files directly in `rss42/`. The files are `rss_results.csv` (original schema, mm and degrees), `rss_random_summary.csv` (all noise levels), `followup_rss.tex` (10% noise) and `replay_provenance.json` (variant, input hashes, seeds and result hash). Run one variant at a time.
