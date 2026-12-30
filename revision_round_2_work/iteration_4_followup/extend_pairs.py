"""Extend the nine-record replay, using frozen fits and the live protocol in comparison.py.

Run with ~/miniforge3/envs/robot-vlp/bin/python -B extend_pairs.py.
Only extended_pairs*.csv and extended_pairs.tex in the supplement are written.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SUPPLEMENT = ROOT / "manuscript/supplement"
DATA = SUPPLEMENT / "data"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mpl"))

from comparison import (FILTERS, LSTMS, e, np, pd, predict_filters, r, scores,
                        spatial_fit, tf)

ROWS = np.arange(21, 320)
KEY = ["method", "run", "index"]
ERRORS = ["position_mm", "heading_deg"]
DEPLOYED, INCREMENTAL = "Deployed LSTM", LSTMS["incremental"]
POSITION, SPATIAL, WINDOW, SPATIAL_WINDOW = FILTERS
HEADING = "Heading EKF"
REFERENCES = [DEPLOYED, "VLP", "Odometry"]
METHODS = [*LSTMS.values(), POSITION, WINDOW, SPATIAL, SPATIAL_WINDOW, HEADING, *REFERENCES]
RUNS = sorted(e.live)


def checked(trace, methods):
    """Require exactly the same complete grid of zero-based endpoints for each method."""
    expected = pd.MultiIndex.from_product([sorted(methods), RUNS, ROWS], names=KEY)
    errors = trace.set_index(KEY, verify_integrity=True)[ERRORS].sort_index()
    pd.testing.assert_index_equal(errors.index, expected)
    assert np.isfinite(errors.values).all() and (errors.values >= 0).all()
    assert errors.heading_deg.le(180).all()
    return errors


def compare(label, left, right, atol=0):
    pd.testing.assert_index_equal(left.index, right.index)
    pd.testing.assert_index_equal(left.columns, right.columns)
    diff = (left - right).abs().max().max()
    print(f"{label}: {len(left)} rows, max absolute difference {diff:.9g}", flush=True)
    np.testing.assert_allclose(left, right, rtol=0, atol=atol)


def saved_traces():
    main = checked(pd.read_csv(ROOT / "comparison_live_trace.csv", float_precision="round_trip"),
                   [INCREMENTAL, SPATIAL, *REFERENCES])
    names = {"Deployed-history LSTM": DEPLOYED, "20-step estimator": WINDOW}
    old = pd.read_csv(DATA / "paired_live_trace.csv", float_precision="round_trip")
    old = old.loc[old["index"].isin(ROWS) & old.method.isin(
        [*names, POSITION, HEADING, SPATIAL, "VLP", "Odometry"])].copy()
    old["method"] = old.method.replace(names)
    old = checked(old, [POSITION, HEADING, WINDOW, SPATIAL, *REFERENCES])
    shared = [*REFERENCES, SPATIAL]
    compare("Shared saved traces", main.loc[shared], old.loc[shared])
    return main, old


def replay():
    # Match comparison.replay. The live recordings already supply motion inputs.
    # Count-to-motion recalibration in filter_folds applies to held-out Vive runs.
    assert list(e.FIT) == list(range(8)) and len(RUNS) == 9
    q, cov = r.estimate_covariances([e.runs[i] for i in e.FIT])
    field, spatial_cov = spatial_fit(e.FIT)
    models = {mode: tf.keras.models.load_model(ROOT / f"fits/{mode}.keras", compile=False)
              for mode in LSTMS}
    _, deployed = e.load_archived()
    parts, solver = [], []
    for run in RUNS:
        raw = e.live[run].iloc[:320].copy()
        frame = e.initialized(raw.copy())
        np.testing.assert_array_equal(frame.loc[0, e.truth].to_numpy(float), np.zeros(3))
        for mode, model in models.items():
            x, _, ix = e.arrays(frame, mode)
            keep = ix >= ROWS[0]
            np.testing.assert_array_equal(ix[keep], ROWS)
            p, h = (v.numpy() for v in model(x[keep], training=False))
            pose = np.column_stack([p, np.arctan2(h[:, 0], h[:, 1])])
            parts.append(e.record(frame, pose, ROWS, run, LSTMS[mode]))
        estimates = dict(predict_filters(frame, q, cov, field, spatial_cov, solver, run, FILTERS))
        estimates[HEADING] = e.kalman(frame, r.ONE_STEP_EKF, q, cov)
        estimates[DEPLOYED] = e.deployed(raw, deployed, start=21)
        estimates["Odometry"] = frame[e.enc].to_numpy()
        estimates["VLP"] = frame[e.vlp + ["vlp_heading_hist_rad"]].to_numpy()
        for name, values in estimates.items():
            parts.append(e.record(frame, values[ROWS], ROWS, run, name))
        print(run, flush=True)
    diagnostics = pd.DataFrame(solver)
    diagnostics["method"] = diagnostics.calibration.fillna(SPATIAL_WINDOW)
    assert len(diagnostics) == 2 * len(RUNS) * ROWS[-1]
    assert diagnostics.status.isin([1, 2]).all()
    print(diagnostics.groupby(["method", "status"]).iterations.agg(["size", "max"]))
    solved = diagnostics.loc[diagnostics.row.isin(ROWS)].rename(columns={"row": "index"})
    pd.testing.assert_index_equal(solved.set_index(KEY).sort_index().index,
                                  pd.MultiIndex.from_product([[WINDOW, SPATIAL_WINDOW], RUNS, ROWS],
                                                             names=KEY))
    return checked(pd.concat(parts, ignore_index=True), METHODS)


def verified_trace():
    main, old = saved_traces()
    fresh = replay()
    compare("Replay vs comparison", fresh.loc[main.index], main, atol=1e-8)
    compare("Replay vs saved EKFs and solve", fresh.loc[[POSITION, HEADING, WINDOW]],
            old.loc[[POSITION, HEADING, WINDOW]], atol=1e-8)
    # Retain the source values, including the original one-step heading filter.
    extra = [LSTMS[k] for k in LSTMS if k != "incremental"] + [WINDOW, SPATIAL_WINDOW]
    trace = pd.concat([main, old.loc[[POSITION, HEADING]], fresh.loc[extra]])
    trace = checked(trace.reset_index(), METHODS).reset_index()
    runs = scores(trace)
    original = pd.read_csv(ROOT / "comparison_live_by_run.csv", index_col=[0, 1])
    compare("Original recording summaries", runs.loc[original.index], original, atol=1e-10)
    for mode, name in LSTMS.items():
        saved = pd.read_csv(ROOT / f"fits/{mode}_replay.csv", index_col="run").sort_index()
        assert saved.pop("n").eq(len(ROWS)).all()
        saved = saved.rename(columns={"position_median_mm": "position_mm_median",
                                      "position_p90_mm": "position_mm_p90",
                                      "heading_median_deg": "heading_deg_median",
                                      "heading_p90_deg": "heading_deg_p90"})
        # The saved refit summaries used Keras predict in batches of 32.
        compare(name, runs.loc[name], saved, atol=1e-4)
    return trace, runs


def paired(runs):
    # scores sorts by method and run. Preserve that run order for seed parity.
    draws = np.random.default_rng(2026).integers(0, len(RUNS), (10000, len(RUNS)))
    differences, summaries = [], []
    for lstm in (DEPLOYED, INCREMENTAL):
        for ekf in (POSITION, HEADING, SPATIAL):
            delta = runs.loc[lstm] - runs.loc[ekf]
            assert list(delta.index) == RUNS and delta.notna().all().all()
            limits = np.quantile(delta.to_numpy()[draws].mean(axis=1), [.025, .975], axis=0)
            stats = pd.DataFrame(dict(mean=delta.mean(), low=limits[0], high=limits[1],
                                      lstm_lower=(delta < 0).sum(), ekf_lower=(delta > 0).sum()))
            if (lstm, ekf) == (INCREMENTAL, SPATIAL):
                prior = pd.read_csv(ROOT / "comparison_live_intervals.csv", index_col=0)
                compare("Selected pair bootstrap", stats[prior.columns], prior, atol=1e-10)
            differences.append(delta.assign(lstm=lstm, ekf=ekf).reset_index())
            summaries.append(stats.rename_axis("metric").assign(lstm=lstm, ekf=ekf).reset_index())
    return (pd.concat(differences).set_index(["lstm", "ekf", "run"]),
            pd.concat(summaries).set_index(["lstm", "ekf", "metric"]))


def page(means, intervals):
    lines = [r"""\topline{S3\quad Extended replay of the nine trial recordings}
\sub{Equal-weight means of recording summaries}
We scored rows 21--319 (299 endpoints) of each recording against Vive.
For each method we averaged the nine medians and the nine 90th percentiles
($P_{90}$) separately. Position error is Euclidean distance and heading
error is the absolute wrapped angle.

\begin{center}\small
\begin{tabular*}{.88\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}
\toprule
& \multicolumn{2}{c}{Position (mm)} & \multicolumn{2}{c}{Heading ($^\circ$)}\\
Method & Median & $P_{90}$ & Median & $P_{90}$\\\midrule"""]
    for method, values in means.iterrows():
        if method in (POSITION, HEADING, DEPLOYED):
            lines.append(r"\midrule")
        lines.append(" & ".join([method, *(f"{v:.2f}" for v in values)]) + r" \\")
    lines.append(r"""\bottomrule
\end{tabular*}
\end{center}
The first eight rows cover the variants evaluated on the Vive-guided folds.
For replay we used the stored 20-sample LSTM fits (runs 1--8, stopping on
run~9) and estimated filter covariances and the spatial map on runs 1--8.
We chose the spatial bandwidth by leaving out each fit run in turn.
We retained the recorded controls and the assigned zero start.
The heading EKF also observes course when consecutive VLP fixes are at least 20\,mm apart.
The deployed LSTM retains its original weights and growing history
(up to 25 samples). Replay did not change the fold selection.

\sub{Paired differences in error}
Each entry is the mean of nine within-recording differences (LSTM minus EKF)
with a 95\% percentile interval. Negative values favor the LSTM.
We drew nine whole recordings with replacement 10,000 times (seed 2026),
keeping the estimates paired. The intervals describe these recorded
trajectories and do not measure controller repeatability.

\begin{center}\small
\begin{tabular*}{.96\linewidth}{@{\extracolsep{\fill}}llrrrr@{}}
\toprule
& & \multicolumn{2}{c}{Difference in medians} & \multicolumn{2}{c}{Difference in $P_{90}$ values}\\
LSTM & EKF & Mean & 95\% interval & Mean & 95\% interval\\""")
    for metric, title in (("position_mm", "Position (mm)"), ("heading_deg", r"Heading ($^\circ$)")):
        lines.append(r"\midrule\multicolumn{6}{@{}l}{\textit{" + title + r"}}\\")
        for lstm in (DEPLOYED, INCREMENTAL):
            if lstm == INCREMENTAL:
                lines.append(r"\addlinespace[2pt]")
            for ekf in (POSITION, HEADING, SPATIAL):
                cells = [lstm.removesuffix(" LSTM"), ekf.removesuffix(" EKF")]
                for suffix in ("median", "p90"):
                    row = intervals.loc[lstm, ekf, f"{metric}_{suffix}"]
                    cells.extend([f"${row['mean']:.2f}$", f"$[{row.low:.2f}, {row.high:.2f}]$"])
                lines.append(" & ".join(cells) + r" \\")
    lines.append(r"""\bottomrule
\end{tabular*}
\end{center}""")
    return "\n".join(lines) + "\n"


def main():
    trace, runs = verified_trace()
    means = runs.groupby("method").mean().loc[METHODS]
    differences, intervals = paired(runs)
    tex = page(means, intervals)
    print(means.to_string())
    print(intervals.to_string())
    trace.to_csv(DATA / "extended_pairs_trace.csv", index=False)
    runs.to_csv(DATA / "extended_pairs_by_run.csv")
    means.to_csv(DATA / "extended_pairs_means.csv")
    differences.to_csv(DATA / "extended_pairs_differences.csv")
    intervals.to_csv(DATA / "extended_pairs_intervals.csv")
    (SUPPLEMENT / "extended_pairs.tex").write_text(tex, encoding="utf-8")


if __name__ == "__main__":
    main()
