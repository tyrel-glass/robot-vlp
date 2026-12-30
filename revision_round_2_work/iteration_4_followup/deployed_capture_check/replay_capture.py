"""Compare the deployed and incremental LSTMs on destination-matched captures."""
import sys
from pathlib import Path

output = Path(__file__).resolve().parent
sys.path.insert(0, str(output.parent))
from secondary import e, np, pd, r, tf

_, deployed = e.load_archived()
incremental = tf.keras.models.load_model(output.parent / "fits/incremental.keras", compile=False)
events = pd.read_csv(output.parent / "comparison_capture_events.csv")


def predict(frame, indices, model_name):
    widths = np.minimum(indices + 1, 25) if model_name == "Deployed" else np.full(len(indices), 20)
    assert widths.min() >= 20
    estimates = np.empty((len(indices), 3))
    for width in np.unique(widths):
        mask = widths == width
        windows = r.make_rnn_windows(frame, width)[indices[mask] - width + 1]
        if model_name == "Incremental":
            windows[:, :, 5:] = 0
        model = deployed if model_name == "Deployed" else incremental
        pos, heading = model(windows, training=False)
        estimates[mask] = np.column_stack([pos, np.arctan2(heading[:, 0], heading[:, 1])])
    return estimates


rows = []
parity = []
for run, raw in e.live.items():
    frame = r.derive_vlp_angles(raw.copy())
    indices = np.arange(21, len(frame))
    nominal = {m: predict(frame, indices, m) for m in ["Deployed", "Incremental"]}
    for event in events[events.run == run].itertuples():
        spliced, start = r.build_spliced_live_frame(frame, event.pre_splice_index, event.source_index, e.PROTOCOL)
        steps = np.arange(50)
        src = steps + event.source_index
        ix = steps + start
        np.testing.assert_allclose(frame.loc[src, e.truth], spliced.loc[ix, e.truth])
        for method, full in nominal.items():
            for condition, data, idx, pose in [
                ("Nominal", frame, src, full[src - indices[0]]),
                ("Capture", spliced, ix, predict(spliced, ix, method)),
            ]:
                rows.append(e.record(data, pose, idx, run, method).assign(
                    event=event.event_id, scenario=event.scenario, condition=condition, sample=steps + 1))
    # Compare the historical deployment helper and the batched evaluation.
    reference = e.deployed(frame, deployed, start=21)
    np.testing.assert_allclose(reference[indices], nominal["Deployed"], atol=1e-5)
    print(run, flush=True)

trace = pd.concat(rows, ignore_index=True)
assert trace.shape[0] == 150 * 2 * 2 * 50
assert np.isfinite(trace[["position_mm", "heading_deg"]]).all().all()
saved = pd.read_csv(output.parent / "comparison_capture.csv")
keys = ["event", "index"]
actual = trace[(trace.condition == "Capture") & (trace.method == "Incremental")].sort_values(keys)
expected = saved[(saved.condition == "Capture") & (saved.method == "Incremental LSTM")].sort_values(keys)
np.testing.assert_array_equal(actual[keys], expected[keys])
np.testing.assert_allclose(actual[["position_mm", "heading_deg"]], expected[["position_mm", "heading_deg"]], atol=.002)
events_scored = []
for group, data in trace.groupby(["condition", "method", "scenario", "event"]):
    inside = (data.position_mm.to_numpy() < 50) & (data.heading_deg.to_numpy() < 10)
    success = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(inside, 5).all(axis=1)) + 5
    events_scored.append(dict(zip(["condition", "method", "scenario", "event"], group),
                              confirmation=success[0] if len(success) else np.inf,
                              endpoint_mm=data.position_mm.iloc[-1], endpoint_deg=data.heading_deg.iloc[-1],
                              endpoint_inside=inside[-1]))
scores = pd.DataFrame(events_scored)
summary = pd.concat([scores, scores.assign(scenario="All")]).groupby(["condition", "method", "scenario"]).agg(
    events=("event","size"), confirmed_by_5=("confirmation",lambda s: (s<=5).sum()),
    confirmed_by_50=("confirmation",lambda s: (s<=50).sum()), median_confirmation=("confirmation","median"),
    inside_at_50=("endpoint_inside","sum"), median_at_50_mm=("endpoint_mm","median"),
    median_at_50_deg=("endpoint_deg","median"))
print(summary.round(2).to_string())
trace.to_csv(output / "trace.csv", index=False)
summary.to_csv(output / "summary.csv")
