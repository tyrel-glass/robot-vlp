"""Fold-local filter comparison and frozen-model replay."""
import os
from pathlib import Path
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from secondary import e, np, pd, r, tf, here, spatial_fit
import sys
sys.path.insert(0, str(here.parent / "vive_offset_check"))
from spatial_window_check import spatial_window

LSTMS = dict(full="Full LSTM", incremental="Incremental LSTM",
             no_vlp_heading="No-course LSTM", vlp_only="VLP-only LSTM")
FILTERS = ("Position EKF", "Spatial EKF", "20-step solve", "Spatial 20-step solve")

def predict_filters(frame, q, cov, field, spatial_cov, solver, name, methods):
    for method in methods:
        if method == FILTERS[0]:
            pose = e.kalman(frame, r.POSITION_EKF, q, cov)
        elif method == FILTERS[1]:
            pose = e.spatial_ekf(frame, q, spatial_cov, field)
        elif method == FILTERS[2]:
            pose = e.window(frame, q, cov, solver, name, method)
        else:
            pose = spatial_window(frame, q, spatial_cov, field, solver, name)
        yield method, pose

def filter_folds():
    traces, solver = [], []
    for test in range(10):
        ids = [i for i in range(10) if i not in (test, (test + 1) % 10)]
        calibration = e.calibrate([e.runs[i] for i in ids])
        q, cov = r.estimate_covariances([e.apply(e.runs[i], calibration) for i in ids])
        field, spatial_cov = spatial_fit(ids)
        frame = e.initialized(e.apply(e.runs[test], calibration))
        ix = np.arange(21, len(frame))
        for method, pose in predict_filters(frame, q, cov, field, spatial_cov, solver, test + 1, FILTERS):
            traces.append(e.record(frame, pose[ix], ix, test + 1, method))
        print(f"Finished filter fold {test + 1}", flush=True)
    pd.concat(traces).to_csv(here / "filter_fold_trace.csv", index=False)
    pd.DataFrame(solver).to_csv(here / "filter_solver.csv", index=False)

def scores(records):
    grouped = records.groupby(["method", "run"])
    med = grouped[["position_mm", "heading_deg"]].median().add_suffix("_median")
    p90 = grouped[["position_mm", "heading_deg"]].quantile(.9).add_suffix("_p90")
    return med.join(p90)[["position_mm_median", "position_mm_p90", "heading_deg_median", "heading_deg_p90"]]

def selection(provisional=False):
    traces = [pd.read_csv(here / "filter_fold_trace.csv")]
    for variant, name in LSTMS.items():
        paths = sorted((here / "folds/2026/results").glob(f"*_{variant}_trace.csv"))
        if provisional and len(paths) != 10:
            continue
        assert len(paths) == 10, (variant, len(paths))
        traces.extend(pd.read_csv(p).assign(method=name) for p in paths)
    frame = pd.concat(traces, ignore_index=True)
    assert not frame.duplicated(["method", "run", "index"]).any()
    counts = frame.groupby(["run", "index"]).method.nunique()
    assert counts.eq(frame.method.nunique() if provisional else 8).all()
    assert np.isfinite(frame[["position_mm", "heading_deg"]]).all().all()
    runs = scores(frame)
    runs.to_csv(here / "comparison_fold_by_run.csv")
    means = runs.groupby("method").mean()
    means.to_csv(here / "comparison_fold_means.csv")
    return tuple(means.loc[means.index.intersection(group)].sort_values(["position_mm_median", "heading_deg_median"]).index[0]
                 for group in (LSTMS.values(), FILTERS))

def replay(selected=None, output=None):
    output = here if output is None else Path(output)
    output.mkdir(parents=True, exist_ok=True)
    lstm, ekf = selection() if selected is None else selected
    cached = output / "provisional_selection.csv"
    if selected is None and cached.is_file() and tuple(pd.read_csv(cached).iloc[0]) == (lstm, ekf):
        pd.DataFrame([{"lstm": lstm, "ekf": ekf}]).to_csv(output / "comparison_selection.csv", index=False)
        print("Verified precomputed replay for", lstm, "and", ekf, flush=True)
        return
    print(lstm, ekf, flush=True)
    mode = next(key for key, value in LSTMS.items() if value == lstm)
    model = tf.keras.models.load_model(here / f"fits/{mode}.keras", compile=False)
    _, deployed = e.load_archived()
    q, cov = r.estimate_covariances([e.runs[i] for i in e.FIT])
    field, spatial_cov = spatial_fit(e.FIT)

    def predict(frame, archive=False, filter_start=None):
        x, _, ix = e.arrays(frame, mode)
        keep = ix >= 21
        p, h = (v.numpy() for v in model(x[keep], training=False))
        values = np.full((len(frame), 3), np.nan)
        values[ix[keep]] = np.column_stack([p, np.arctan2(h[:, 0], h[:, 1])])
        filter_input = frame.copy() if filter_start is not None else frame
        if filter_start is not None:
            filter_input.loc[0, e.truth] = filter_start
        out = dict(predict_filters(filter_input, q, cov, field, spatial_cov, [], "", [ekf]))
        out[lstm] = values
        if archive:
            out["Deployed LSTM"] = e.deployed(frame, deployed, start=21)
        return out

    def record(frame, estimates, ix, run):
        return pd.concat([e.record(frame, pose[ix], ix, run, method) for method, pose in estimates.items()])

    paired, initial, recovery = [], [], []
    yaw = []
    _, events = r.select_stress_events(
        [c for name, f in e.live.items() for c in e.motion_candidates(f, name) if c["pre_splice_index"] >= 20],
        e.PROTOCOL)
    events.to_csv(output / "comparison_capture_events.csv", index=False)
    segments = pd.read_csv(e.ROUND1 / "outputs/WP5_initialization/segment_definitions.csv")

    for run, raw in e.live.items():
        frame = e.initialized(raw.iloc[:320].copy())
        estimates = predict(frame)
        estimates["Deployed LSTM"] = e.deployed(raw.iloc[:320], deployed, start=21)
        estimates["Odometry"] = frame[e.enc].to_numpy()
        estimates["VLP"] = frame[e.vlp + ["vlp_heading_hist_rad"]].to_numpy()
        idx = np.arange(21, 320)
        paired.append(record(frame, estimates, idx, run))
        for shift in (-2, 0, 2):
            shifted = frame.copy()
            shifted[e.truth[2]] += np.deg2rad(shift)
            yaw.append(record(shifted, {method: estimates[method] for method in (lstm, ekf)}, idx, run).assign(shift=shift))
        frame = r.derive_vlp_angles(raw.copy())
        nominal = predict(frame)
        for event in events[events.run == run].itertuples():
            spliced, start = r.build_spliced_live_frame(frame, event.pre_splice_index, event.source_index, e.PROTOCOL)
            for condition, data, out, first in (
                ("Nominal", frame, nominal, event.source_index),
                ("Capture", spliced, predict(spliced), start),
            ):
                recovery.append(record(data, out, np.arange(first, first + 50), run).assign(
                    event=event.event_id, scenario=event.scenario, condition=condition))
        for row in segments[segments.run == run].itertuples():
            segment = r.derive_vlp_angles(raw.iloc[row.initialization_index:row.evaluation_end_index+1].reset_index(drop=True))
            first = raw.loc[row.raw_start_index, e.vlp].to_numpy(float)
            second = segment.loc[0, e.vlp].to_numpy(float)
            for condition, pose in (("Vive", segment.loc[0, e.truth].to_numpy(float)),
                                    ("Two-fix VLP", np.r_[second, r.heading_from_two_positions(first, second)])):
                data = r.reintegrate_encoder_pose(segment, pose)
                initial.append(record(data, predict(data, archive=True, filter_start=pose),
                                      np.arange(21, len(data)), run).assign(segment=row.segment_id, condition=condition))
        print(run, flush=True)
    paired_trace = pd.concat(paired)
    paired_trace.to_csv(output / "comparison_live_trace.csv", index=False)
    pd.concat(yaw).groupby(["shift", "method", "run"]).heading_deg.median().to_csv(output / "comparison_yaw_by_run.csv")
    table = scores(paired_trace)
    assert table.groupby(level=0).size().eq(9).all()
    assert table.notna().all().all()
    table.to_csv(output / "comparison_live_by_run.csv")
    table.groupby("method").mean().to_csv(output / "comparison_live_means.csv")
    delta = table.loc[lstm] - table.loc[ekf]
    draws = np.random.default_rng(2026).integers(0, len(delta), (10000, len(delta)))
    limits = np.quantile(delta.to_numpy()[draws].mean(axis=1), [.025, .975], axis=0)
    pd.DataFrame(dict(mean=delta.mean(), low=limits[0], high=limits[1])).to_csv(output / "comparison_live_intervals.csv")
    pd.concat(initial).to_csv(output / "comparison_initialization.csv", index=False)
    selection_path = "comparison_selection.csv" if selected is None else "provisional_selection.csv"
    pd.DataFrame([{"lstm": lstm, "ekf": ekf}]).to_csv(output / selection_path, index=False)
    pd.concat(recovery).to_csv(output / "comparison_capture.csv", index=False)

if __name__ == "__main__":
    {"folds": filter_folds, "replay": replay}[sys.argv[1]]()
