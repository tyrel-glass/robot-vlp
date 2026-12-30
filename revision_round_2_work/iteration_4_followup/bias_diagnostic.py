"""Verify the fold-local VLP offset diagnostic and turn counts. Run with python -B."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mpl"))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from secondary import e, np, pd, r, spatial_fit

POSITION, CORRECTED, SPATIAL = "Position EKF", "Calibrated position EKF", "Spatial EKF"
KEY = ["run", "method", "index"]
ERRORS = ["position_mm", "heading_deg"]
VIVE = "Vive-guided runs"
CLOSED = "Closed-loop trial recordings"


def turn_check(collection, run, interval, frame):
    """Compare the logged command flag with the EKF branch, excluding pose anchors."""
    angle = frame.encoder_heading_change_rad.to_numpy(float)
    # Vive-guided commands are in counts. Closed-loop logs supply requested angles.
    command = frame.encoder_heading_change_step.to_numpy(float) if collection == VIVE else angle
    if not (np.isfinite(command).all() and np.isfinite(angle).all()):
        raise ValueError(f"Missing control in {run}, {interval}")
    flag = command != 0
    branch = np.abs(angle) >= r.TURN_THRESHOLD_RAD
    return dict(collection=collection, run=run, interval=interval, rows=len(frame),
                nonzero=int(flag.sum()), threshold=int(branch.sum()),
                differences=int((flag != branch).sum()),
                min_nonzero_abs_deg=np.degrees(np.abs(angle[flag])).min())


def turns():
    rows = [turn_check(VIVE, i + 1, "rows 1 onward", f.iloc[1:]) for i, f in e.runs.items()]
    for name, f in e.live.items():
        for label, start, stop in [("rows 1 onward", 1, None), ("rows 20-319", 20, 320),
                                   ("rows 21-319", 21, 320)]:
            rows.append(turn_check(CLOSED, name, label, f.iloc[start:stop]))
    return rows


def replay(turn_rows):
    traces, offsets = [], []
    for test in range(10):
        stop = (test + 1) % 10
        ids = [i for i in range(10) if i not in (test, stop)]
        calibration = e.calibrate([e.runs[i] for i in ids])
        fit = [e.apply(e.runs[i], calibration) for i in ids]
        frame = e.initialized(e.apply(e.runs[test], calibration))
        for usage, data in [("fit", pd.concat([f.iloc[1:] for f in fit])),
                            ("test", frame.iloc[1:])]:
            turn_rows.append(turn_check(VIVE, test + 1, f"fold {usage}, rows 1 onward", data))

        # Pool finite VLP minus Vive pairs, including valid row-zero fixes.
        residuals = np.concatenate([f[e.vlp].to_numpy() - f[e.truth[:2]].to_numpy() for f in fit])
        residuals = residuals[np.isfinite(residuals).all(axis=1)]
        np.testing.assert_array_equal(residuals, np.concatenate([z for _, z in e.residual_data(ids)]))
        bias = residuals.mean(axis=0)
        offsets.append(dict(run=test + 1, stopping_run=stop + 1,
                            fit_runs=" ".join(str(i + 1) for i in ids), finite_pairs=len(residuals),
                            vlp_minus_vive_x_mm=1000 * bias[0], vlp_minus_vive_y_mm=1000 * bias[1]))

        # Only the VLP position changes between these two calls to the same EKF.
        q, cov = r.estimate_covariances(fit)
        corrected = frame.copy()
        corrected[e.vlp] = frame[e.vlp] - bias
        field, spatial_cov = spatial_fit(ids)
        poses = {POSITION: e.kalman(frame, r.POSITION_EKF, q, cov),
                 CORRECTED: e.kalman(corrected, r.POSITION_EKF, q, cov),
                 SPATIAL: e.spatial_ekf(frame, q, spatial_cov, field)}
        ix = np.arange(21, len(frame))
        for method, pose in poses.items():
            traces.append(e.record(frame, pose[ix], ix, test + 1, method))
        print(f"Replayed fold {test+1}", flush=True)
    return pd.concat(traces), pd.DataFrame(offsets)


def check_trace(actual, expected, label):
    def keyed(df):
        return df.set_index(KEY, verify_integrity=True)[ERRORS].sort_index()

    a, b = keyed(actual), keyed(expected)
    pd.testing.assert_index_equal(a.index, b.index)
    if not np.isfinite(a.to_numpy()).all():
        raise ValueError("Nonfinite error")
    np.testing.assert_allclose(a, b, atol=1e-9, rtol=0)
    print(label, len(a), "rows, max absolute error differences", (a - b).abs().max().to_dict())


def main():
    turn_rows = turns()
    fresh, offsets = replay(turn_rows)
    cached = pd.read_csv(HERE / "spatial_fold_trace.csv")
    check_trace(fresh, cached, "spatial_fold_trace")
    reference = pd.read_csv(HERE / "filter_fold_trace.csv")
    check_trace(cached[cached.method != CORRECTED], reference[reference.method.isin([POSITION, SPATIAL])],
                "filter_fold_trace")

    grouped = cached.groupby(["method", "run"])[ERRORS]
    scores = pd.concat([grouped.median().add_suffix("_median"), grouped.mean().add_suffix("_mean"),
                        grouped.quantile(.9).add_suffix("_p90")], axis=1)
    scores = scores[[f"{metric}_{stat}" for metric in ERRORS for stat in ("median", "mean", "p90")]]
    means = scores.groupby(level="method").mean().loc[[POSITION, CORRECTED, SPATIAL]]
    scores.insert(0, "scored_rows", grouped.size())
    turns_df = pd.DataFrame(turn_rows)
    for suffix, table in [("by_run", scores.reset_index()), ("means", means.reset_index()),
                          ("offsets", offsets), ("turns", turns_df)]:
        table.to_csv(HERE / f"bias_diagnostic_{suffix}.csv", index=False)

    print(means.to_string())
    fit_label = " ".join(str(i + 1) for i in e.FIT)
    reference_fit = offsets.loc[offsets.fit_runs == fit_label]
    if len(reference_fit) != 1:
        raise ValueError("Cannot identify the fit using Vive-guided runs 1–8")
    print("Vive-guided runs 1–8", reference_fit.to_string(index=False))
    counts = ["rows", "nonzero", "threshold", "differences"]
    fit_turns = turns_df[(turns_df.collection == VIVE) & (turns_df.interval == "rows 1 onward")
                         & turns_df.run.isin([i + 1 for i in e.FIT])]
    print("Turns in Vive-guided runs 1–8", fit_turns[counts].sum().to_dict())
    trial = turns_df[turns_df.interval == "rows 20-319"]
    print(trial.groupby(trial.run.str.split(" / ").str[-1])[counts].sum().to_string())
    print(turns_df.groupby(["collection", "interval"])[counts].sum().to_string())


if __name__ == "__main__":
    main()
