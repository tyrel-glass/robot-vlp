"""Paired frozen-model replay. Compare unchanged estimates to prior results."""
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


def replay():
    # Match archived replay. The live recordings already supply motion inputs.
    # Count-to-motion recalibration in filter_folds applies to held-out Vive runs.
    assert list(e.FIT) == list(range(8)) and len(RUNS) == 9
    q, cov = r.estimate_covariances([e.runs[i] for i in e.FIT])
    field, spatial_cov = spatial_fit(e.FIT)
    models = {mode: tf.keras.models.load_model(ROOT / f"fits/{mode}.keras", compile=False)
              for mode in LSTMS}
    _, deployed = e.load_archived()
    parts, solver, yaw = [], [], []
    lstm, ekf = pd.read_csv(ROOT / "comparison_selection.csv").iloc[0].tolist()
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
            if LSTMS[mode] == lstm:
                selected = pose
        estimates = dict(predict_filters(frame, q, cov, field, spatial_cov, solver, run, FILTERS))
        estimates[HEADING] = e.kalman(frame, r.ONE_STEP_EKF, q, cov)
        estimates[DEPLOYED] = e.deployed(raw, deployed, start=21)
        estimates["Odometry"] = frame[e.enc].to_numpy()
        estimates["VLP"] = frame[e.vlp + ["vlp_heading_hist_rad"]].to_numpy()
        for name, values in estimates.items():
            parts.append(e.record(frame, values[ROWS], ROWS, run, name))
        for shift in (-2,0,2):
            shifted=frame.copy()
            shifted[e.truth[2]]+=np.deg2rad(shift)
            for method, pose in [(lstm,selected),(ekf,estimates[ekf][ROWS])]:
                yaw.append(e.record(shifted,pose,ROWS,run,method).assign(shift=shift))
        print(run, flush=True)
    pd.concat(yaw).groupby(["shift","method","run"]).heading_deg.median().to_csv(ROOT/"comparison_yaw_by_run.csv")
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
    fresh = replay()
    prior = ROOT / "baseline/data/extended_pairs_trace.csv"
    prev = checked(pd.read_csv(prior, float_precision="round_trip"),METHODS)
    same = [*REFERENCES, HEADING, *FILTERS]
    compare("Unchanged estimators",fresh.loc[same],prev.loc[same],atol=1e-5)
    trace = fresh.reset_index()
    runs = scores(trace)
    for mode, name in LSTMS.items():
        saved = pd.read_csv(ROOT / f"fits/{mode}_replay.csv", index_col="run").sort_index()
        assert saved.pop("n").eq(len(ROWS)).all()
        saved = saved.rename(columns={"position_median_mm": "position_mm_median",
                                      "position_p90_mm": "position_mm_p90",
                                      "heading_median_deg": "heading_deg_median",
                                      "heading_p90_deg": "heading_deg_p90"})
        # The saved refit summaries used Keras predict in batches of 32.
        compare(name, runs.loc[name], saved, atol=0.002)
    return trace, runs


def paired(runs):
    # scores sorts by method and run. Preserve that run order for seed parity.
    draws = np.random.default_rng(42).integers(0, len(RUNS), (10000, len(RUNS)))
    differences, summaries = [], []
    for lstm in (DEPLOYED, *LSTMS.values()):
        for ekf in (*FILTERS, HEADING):
            delta = runs.loc[lstm] - runs.loc[ekf]
            assert list(delta.index) == RUNS and delta.notna().all().all()
            limits = np.quantile(delta.to_numpy()[draws].mean(axis=1), [.025, .975], axis=0)
            stats = pd.DataFrame(dict(mean=delta.mean(), low=limits[0], high=limits[1],
                                      lstm_lower=(delta < 0).sum(), ekf_lower=(delta > 0).sum()))
            differences.append(delta.assign(lstm=lstm, ekf=ekf).reset_index())
            summaries.append(stats.rename_axis("metric").assign(lstm=lstm, ekf=ekf).reset_index())
    return (pd.concat(differences).set_index(["lstm", "ekf", "run"]),
            pd.concat(summaries).set_index(["lstm", "ekf", "metric"]))



if __name__=="__main__":
    trace,runs=verified_trace()
    diff,ci=paired(runs)
    key=tuple(pd.read_csv(ROOT/"comparison_selection.csv").iloc[0])
    trace.to_csv(DATA/"extended_pairs_trace.csv",index=False)
    runs.to_csv(DATA/"extended_pairs_by_run.csv")
    runs.groupby("method").mean().to_csv(DATA/"extended_pairs_means.csv")
    diff.to_csv(DATA/"extended_pairs_differences.csv")
    ci.to_csv(DATA/"extended_pairs_intervals.csv")
    ci.sort_index().loc[key,["mean","low","high"]].to_csv(ROOT/"comparison_live_intervals.csv")
    subset=trace[trace.method.isin([*key,*REFERENCES])]
    subset.to_csv(ROOT/"comparison_live_trace.csv",index=False)
    table=scores(subset)
    table.to_csv(ROOT/"comparison_live_by_run.csv")
    table.groupby("method").mean().to_csv(ROOT/"comparison_live_means.csv")
    print(runs.groupby("method").mean())
