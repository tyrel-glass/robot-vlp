"""Position-only EKF replay and recovery scoring on matched destination poses."""
from pathlib import Path
import sys

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parent))
from secondary import e, r, pd, np

events = pd.read_csv(out.parent / "comparison_capture_events.csv")
archived = pd.read_csv(out.parent / "deployed_capture_check/trace.csv")
incremental = archived.loc[archived.method == "Incremental"].copy()
incremental["method"] = "Incremental LSTM"
traces = [incremental]
q, R = r.estimate_covariances([e.runs[i] for i in e.FIT])
offsets = np.arange(50)
for run, raw in e.live.items():
    f = r.derive_vlp_angles(raw.copy())
    nominal = e.kalman(f, r.POSITION_EKF, q, R)
    for event in events[events.run == run].itertuples():
        spliced, start = r.build_spliced_live_frame(f, event.pre_splice_index, event.source_index, e.PROTOCOL)
        capture = e.kalman(spliced, r.POSITION_EKF, q, R)
        np.testing.assert_allclose(nominal[:start], capture[:start])
        src = event.source_index + offsets
        ix = start + offsets
        np.testing.assert_allclose(f.loc[src, e.truth], spliced.loc[ix, e.truth])
        for condition, data, indices, pose in [
            ("Nominal", f, src, nominal), ("Capture", spliced, ix, capture)
        ]:
            results = e.record(data, pose[indices], indices, run, "Position EKF")
            traces.append(results.assign(event=event.event_id, scenario=event.scenario,
                                         condition=condition, sample=offsets+1))
trace = pd.concat(traces, ignore_index=True)
groups = ["condition", "method", "scenario", "event"]
assert np.isfinite(trace[["position_mm", "heading_deg"]]).all().all()
assert len(trace) == 30000 and not trace.duplicated(groups+["sample"]).any()
trace = trace.sort_values(groups+["sample"])
rows = []
for group, data in trace.groupby(groups):
    np.testing.assert_array_equal(data["sample"], offsets+1)
    for tolerance, streak in [(60, 3), (50, 5)]:
        inside = (data.position_mm.to_numpy() < tolerance) & (data.heading_deg.to_numpy() < 10)
        ends = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(inside, streak).all(axis=1)) + streak
        rows.append(dict(zip(groups, group), position_threshold_mm=tolerance, consecutive_steps=streak,
                         first_confirmation=ends[0] if len(ends) else np.inf, inside_at_50=inside[-1]))
scores = pd.DataFrame(rows)
summary = pd.concat([scores, scores.assign(scenario="All")]).groupby(
    ["position_threshold_mm","consecutive_steps","condition","method","scenario"]).agg(
        events=("event","size"), confirmed_by_50=("first_confirmation",lambda x:(x<=50).sum()),
        median_confirmation_sample=("first_confirmation","median"), inside_at_50=("inside_at_50","sum"))
print(summary.to_string())
trace.to_csv(out / "trace.csv", index=False)
scores.to_csv(out / "events.csv", index=False)
summary.to_csv(out / "summary.csv")
