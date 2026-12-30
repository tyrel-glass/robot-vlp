"""Check four frozen estimators on the fixed, destination-matched captures.

Run with ~/miniforge3/envs/robot-vlp/bin/python -B check_recovery.py.
Indices are zero-based. Sample 1 is the move into source_index. Blank event
times mean no confirmation by sample 50. An infinite group median means that
the median was not reached within the horizon.
"""
from hashlib import sha256

from capture_matched import CLASSES, CONTROLS, EKF, LSTM, ROOT, SAMPLES
from capture_matched import e, np, pd, r, spatial_fit, tf

DATA = ROOT / "manuscript/supplement/data"
DEPLOYED, POSITION = "Deployed LSTM", "Position EKF"
METHODS = [DEPLOYED, LSTM, POSITION, EKF]
GROUP = ["scenario", "condition", "method"]
KEY = GROUP + ["event", "run", "pre_splice_index", "source_index"]
ERRORS = ["position_mm", "heading_deg"]


def manifest():
    path = ROOT / "comparison_capture_events.csv"
    # Pin the current selection, including the replacement for combined event 143.
    assert sha256(path.read_bytes()).hexdigest() == (
        "c9b2e518b74ca0ede9bc359e958b635347a602ebae95e6fa232d7d9e251b73bb")
    events = pd.read_csv(path)
    np.testing.assert_array_equal(events.event_id, np.arange(1, 151))
    assert events.scenario.value_counts().to_dict() == dict.fromkeys(CLASSES, 50)
    assert set(events.run) == set(e.live) and len(e.live) == 9
    return events


def recurrent(model, frame, indices, incremental):
    """Use the deployed growing history or the masked 20-row incremental input."""
    widths = np.full_like(indices, 20) if incremental else np.minimum(indices + 1, 25)
    poses = np.empty((len(indices), 3))
    for width in np.unique(widths):
        mask = widths == width
        windows = r.make_rnn_windows(frame, width)[indices[mask] - width + 1]
        if incremental:
            windows[:, :, 5:] = 0
        pos, heading = model(windows, training=False)
        poses[mask] = np.column_stack([pos, np.arctan2(heading[:, 0], heading[:, 1])])
    return poses


def replay(events):
    _, deployed = e.load_archived()
    incremental = tf.keras.models.load_model(ROOT / "fits/incremental.keras", compile=False)
    q, cov = r.estimate_covariances([e.runs[i] for i in e.FIT])
    field, spatial_cov = spatial_fit(e.FIT)

    def predict(frame, indices):
        # Both filters run from the recording start, never reset at the jump.
        # Only the spatial filter subtracts a field from the observed VLP fixes.
        poses = {
            POSITION: e.kalman(frame, r.POSITION_EKF, q, cov),
            EKF: e.spatial_ekf(frame, q, spatial_cov, field),
        }
        for method, model in [(DEPLOYED, deployed), (LSTM, incremental)]:
            poses[method] = np.full((len(frame), 3), np.nan)
            poses[method][indices] = recurrent(model, frame, indices, method == LSTM)
        return poses

    rows = []
    for run, raw in e.live.items():
        full = r.derive_vlp_angles(raw.copy())
        nominal = predict(full, np.arange(21, len(full)))
        for event in events[events.run == run].itertuples():
            pre, src = event.pre_splice_index, event.source_index
            delta = full.loc[src - 1, e.truth] - full.loc[pre, e.truth]
            np.testing.assert_allclose(
                [np.linalg.norm(delta.iloc[:2]), np.degrees(abs(r.wrap_angle(delta.iloc[2])))],
                [event.translation_m, event.rotation_deg], rtol=0, atol=1e-10)
            splice, start = r.build_spliced_live_frame(full, pre, src, e.PROTOCOL)
            assert start == pre + 1 and 21 <= start < src
            pd.testing.assert_frame_equal(full.iloc[:start], splice.iloc[:start], check_exact=True)
            dst, cap = src + SAMPLES - 1, start + SAMPLES - 1
            cols = CONTROLS + e.vlp + e.truth
            np.testing.assert_array_equal(full.loc[dst, cols], splice.loc[cap, cols])
            captured = predict(splice, cap)
            for method in [POSITION, EKF]:
                np.testing.assert_allclose(captured[method][:start], nominal[method][:start],
                                           rtol=0, atol=1e-12)
            np.testing.assert_allclose(captured[LSTM][cap[21:]], nominal[LSTM][dst[21:]],
                                       rtol=0, atol=2e-6)
            for condition, frame, idx, poses in [
                ("Capture", splice, cap, captured), ("Nominal", full, dst, nominal)
            ]:
                for method in METHODS:
                    errors = e.record(frame, poses[method][idx], idx, run, method)
                    rows.append(errors.assign(event=event.event_id, scenario=event.scenario,
                                              condition=condition, sample=SAMPLES,
                                              pre_splice_index=pre, source_index=src))
        print("Replayed", run, flush=True)
    trace = pd.concat(rows, ignore_index=True)
    assert len(trace) == 60000 and np.isfinite(trace[ERRORS]).all().all()
    assert not trace.duplicated(["event", "condition", "method", "sample"]).any()
    trace["inside"] = (trace.position_mm < 50) & (trace.heading_deg < 10)
    return trace


def score(trace):
    ordered = trace.sort_values(KEY + ["sample"])
    ends = ordered[ordered["sample"] == 50]
    assert len(ends) == 1200 and ordered.groupby(KEY).size().eq(50).all()
    np.testing.assert_array_equal(ordered["sample"].to_numpy().reshape(-1, 50),
                                  np.tile(SAMPLES, (len(ends), 1)))
    inside = ordered.inside.to_numpy().reshape(-1, 50)
    streak = np.lib.stride_tricks.sliding_window_view(inside, 5, axis=1).all(axis=2)
    events = ends[KEY + ERRORS].rename(columns={
        "position_mm": "at_50_mm", "heading_deg": "at_50_deg"})
    events["inside_at_10"] = inside[:, 9]
    events["inside_at_50"] = inside[:, -1]
    events["confirmed"] = streak.any(axis=1)
    events["first_confirmation"] = pd.array(streak.argmax(axis=1) + 5, dtype="Int64")
    events.loc[~events.confirmed, "first_confirmation"] = pd.NA

    pooled = pd.concat([events, events.assign(scenario="All")], ignore_index=True)
    pooled["time"] = pooled.first_confirmation.astype(float).fillna(np.inf)
    summary = pooled.groupby(GROUP).agg(
        events=("event", "size"),
        confirmed_by_5=("time", lambda x: (x <= 5).sum()),
        confirmed_by_10=("time", lambda x: (x <= 10).sum()),
        confirmed_by_50=("confirmed", "sum"),
        median_confirmation=("time", "median"),
        median_among_confirmed=("first_confirmation", "median"),
        inside_at_10=("inside_at_10", "sum"), inside_at_50=("inside_at_50", "sum"),
        median_at_50_mm=("at_50_mm", "median"), median_at_50_deg=("at_50_deg", "median"))
    assert len(summary) == 32
    np.testing.assert_array_equal(summary.events,
                                  np.where(summary.index.get_level_values("scenario") == "All", 150, 50))
    return events, summary.reset_index()


def compare(actual, expected, keys, fields, atol=0):
    """Require identical row keys and compare the indicated values in key order."""
    a = actual[actual.method.isin(expected.method)].set_index(keys, verify_integrity=True)
    b = expected.set_index(keys, verify_integrity=True)
    a, b = a[fields].sort_index(), b[fields].sort_index()
    pd.testing.assert_index_equal(a.index, b.index)
    # Convert nullable sample numbers and CSV blanks to the same missing value.
    np.testing.assert_allclose(a.to_numpy(dtype=float, na_value=np.nan),
                               b.to_numpy(dtype=float, na_value=np.nan),
                               rtol=0, atol=atol, equal_nan=True)
    return a, b


def verify(trace, events, summary):
    aliases = {"Deployed": DEPLOYED, "Incremental": LSTM}
    for path in [DATA / "matched_capture_trace.csv", ROOT / "deployed_capture_check/trace.csv",
                 ROOT / "capture_position_ekf_60mm/trace.csv"]:
        saved = pd.read_csv(path).replace({"method": aliases})
        # The exploratory trace has raw errors. Ignore its alternative 60 mm scores.
        if "inside" not in saved:
            saved["inside"] = (saved.position_mm < 50) & (saved.heading_deg < 10)
        a, b = compare(trace, saved, GROUP + ["event", "run", "sample", "index"],
                       ERRORS + ["inside"], atol=.002)
        print(path.parent.name, "max absolute differences (mm, deg)",
              (a[ERRORS] - b[ERRORS]).abs().groupby("method").max().to_string(), sep="\n")

    reference = pd.read_csv(DATA / "matched_capture_events.csv")
    compare(events, reference, KEY, [c for c in reference if c not in KEY], atol=.002)
    for name in ["comparison_capture_summary", "deployed_capture_summary"]:
        reference = pd.read_csv(DATA / f"{name}.csv").replace({"method": aliases})
        compare(summary, reference, GROUP, [c for c in reference if c not in GROUP], atol=.002)

    reference = pd.read_csv(ROOT / "capture_position_ekf_60mm/events.csv")
    reference = reference[(reference.position_threshold_mm == 50) & (reference.consecutive_steps == 5)]
    reference["first_confirmation"] = reference.first_confirmation.replace(np.inf, np.nan)
    compare(events, reference, GROUP + ["event"], ["first_confirmation", "inside_at_50"])


def main():
    trace = replay(manifest())
    events, summary = score(trace)
    verify(trace, events, summary)
    events.sort_values(["event", "method", "condition"]).to_csv(
        DATA / "extended_capture_events.csv", index=False)
    summary.to_csv(DATA / "extended_capture_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
