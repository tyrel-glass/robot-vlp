"""Replay the fixed capture events against uninterrupted destination histories.

Run with the robot-vlp Python environment. Row indices are zero-based. Sample
numbers start at 1 for the first move following the simulated relocation.
"""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "manuscript/source"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mpl"))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.dont_write_bytecode = True

from secondary import e, np, pd, r, spatial_fit, tf

LSTM, EKF = "Incremental LSTM", "Spatial EKF"
CLASSES = ["Translation only", "Rotation only", "Combined"]
CONTROLS = ["encoder_location_change", "encoder_heading_change_rad"]
SAMPLES = np.arange(1, 51)
GROUP = ["scenario", "condition", "method"]


def replay():
    events = pd.read_csv(ROOT / "comparison_capture_events.csv")
    np.testing.assert_array_equal(sorted(events.event_id), np.arange(1, 151))
    assert events.scenario.value_counts().to_dict() == dict.fromkeys(CLASSES, 50)
    assert set(events.run) == set(e.live) and len(e.live) == 9
    model = tf.keras.models.load_model(ROOT / "fits/incremental.keras", compile=False)
    q, _ = r.estimate_covariances([e.runs[i] for i in e.FIT])
    field, covariance = spatial_fit(e.FIT)

    def predict(frame):
        x, _, ix = e.arrays(frame, "incremental")
        valid = ix >= 21
        p, h = model(x[valid], training=False)
        pose = np.full((len(frame), 3), np.nan)
        pose[ix[valid]] = np.column_stack([p, np.arctan2(h[:, 0], h[:, 1])])
        return {LSTM: pose, EKF: e.spatial_ekf(frame, q, covariance, field)}

    rows = []
    for run, raw in e.live.items():
        full = r.derive_vlp_angles(raw.copy())
        nominal = predict(full)
        for event in events[events.run == run].itertuples():
            pre, src = event.pre_splice_index, event.source_index
            # Geometry is evaluated before the first recorded destination move.
            delta = full.loc[src - 1, e.truth] - full.loc[pre, e.truth]
            np.testing.assert_allclose(
                [np.linalg.norm(delta.iloc[:2]), np.degrees(abs(r.wrap_angle(delta.iloc[2])))],
                [event.translation_m, event.rotation_deg], atol=1e-10)
            splice, start = r.build_spliced_live_frame(full, pre, src, e.PROTOCOL)
            assert start == pre + 1 and 21 <= start < src
            pd.testing.assert_frame_equal(splice.iloc[:start], full.iloc[:start], check_exact=True)
            dst = src + SAMPLES - 1
            cap = start + SAMPLES - 1
            cols = CONTROLS + e.vlp + e.truth
            np.testing.assert_array_equal(splice.loc[cap, cols], full.loc[dst, cols])
            np.testing.assert_array_equal(splice.loc[cap[2:], r.RNN_FEATURES[:5]],
                                          full.loc[dst[2:], r.RNN_FEATURES[:5]])
            captured = predict(splice)
            for method in (LSTM, EKF):
                np.testing.assert_allclose(captured[method][:start], nominal[method][:start],
                                           rtol=0, atol=2e-6 if method == LSTM else 1e-12)
                for condition, frame, ix, estimates in [
                    ("Capture", splice, cap, captured), ("Nominal", full, dst, nominal)
                ]:
                    errors = e.record(frame, estimates[method][ix], ix, run, method)
                    rows.append(errors.assign(event=event.event_id, scenario=event.scenario,
                                              condition=condition, sample=SAMPLES,
                                              pre_splice_index=pre, source_index=src,
                                              destination_index=dst))
            # Course and its change can differ at the first two destination rows.
            # By sample 22 both 20-row incremental input histories coincide.
            np.testing.assert_allclose(captured[LSTM][cap[21:]], nominal[LSTM][dst[21:]],
                                       rtol=0, atol=2e-6)
        print(run, flush=True)

    trace = pd.concat(rows, ignore_index=True)
    metrics = ["position_mm", "heading_deg"]
    assert len(trace) == 30000 and np.isfinite(trace[metrics]).all().all()
    assert not trace.duplicated(["event", "method", "condition", "sample"]).any()
    keys = ["run", "scenario", "event", "method", "index"]
    saved = pd.read_csv(ROOT / "comparison_capture.csv")
    def capture_only(data):
        return data.loc[data.condition == "Capture"].set_index(keys)[metrics].sort_index()
    pd.testing.assert_frame_equal(capture_only(trace), capture_only(saved), rtol=0, atol=.002)
    trace["inside"] = (trace.position_mm < 50) & (trace.heading_deg < 10)
    return trace


def score(trace):
    keys = GROUP + ["event"]
    trace = trace.sort_values(keys + ["sample"])
    consecutive = trace.groupby(keys).inside.transform(lambda x: x.rolling(5).sum() == 5)
    first = trace["sample"].where(consecutive).groupby([trace[c] for c in keys]).min()
    events = trace.loc[trace["sample"] == 50].set_index(keys)[
        ["run", "pre_splice_index", "source_index", "position_mm", "heading_deg", "inside"]
    ].rename(columns={"position_mm": "at_50_mm", "heading_deg": "at_50_deg", "inside": "inside_at_50"})
    events["first_confirmation"] = first.astype("Int64")
    events["confirmed"] = first.notna()
    events = events.reset_index()

    def pooled(data):
        return pd.concat([data, data.assign(scenario="All")], ignore_index=True)

    # For the median over all events a non-confirmation ranks after sample 50.
    summary = pooled(events).groupby(GROUP).agg(
        events=("event", "size"), confirmed_by_50=("confirmed", "sum"),
        median_confirmation=("first_confirmation", lambda x: x.fillna(51).median()),
        median_among_confirmed=("first_confirmation", "median"),
        inside_at_50=("inside_at_50", "sum"),
        median_at_50_mm=("at_50_mm", "median"), median_at_50_deg=("at_50_deg", "median"))
    assert (summary.confirmed_by_50 > summary.events / 2).all()
    curve = pooled(trace).groupby(GROUP + ["sample"]).inside.agg(
        events="size", inside="sum", fraction="mean")
    assert curve.events.isin([50, 150]).all() and len(curve) == 800
    trace.to_csv(ROOT / "matched_capture_trace.csv", index=False)
    events.to_csv(ROOT / "matched_capture_events.csv", index=False)
    summary.to_csv(ROOT / "matched_capture_summary.csv")
    curve.to_csv(ROOT / "matched_capture_curve.csv")
    print(summary.round(2).to_string(), flush=True)
    return summary, curve


def plot(curve):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    with mpl.rc_context({"font.size": 8, "pdf.fonttype": 42, "axes.linewidth": .55,
                         "xtick.labelsize": 7, "ytick.labelsize": 7}):
        fig, axes = plt.subplots(3, 2, figsize=(3.5, 3.85), sharex=True, sharey=True)
        fig.subplots_adjust(left=.205, right=.976, bottom=.105, top=.855,
                            wspace=.105, hspace=.125)
        for i, scenario in enumerate(CLASSES):
            for j, condition in enumerate(["Capture", "Nominal"]):
                ax = axes[i, j]
                for method, color, style in [(LSTM, "#00659b", "-"),
                                             (EKF, "#b24705", (0, (3, 1.4)))]:
                    series = curve.loc[(scenario, condition, method), "fraction"]
                    ax.plot(series.index, series.values, color=color, label=method,
                            lw=1.15, linestyle=style, solid_capstyle="round")
                ax.set(xlim=(.5, 50.5), ylim=(-.035, 1.05), xticks=[1, 10, 20, 30, 40, 50],
                       yticks=[0, .25, .5, .75, 1], yticklabels=["0", ".25", ".50", ".75", "1"])
                ax.tick_params(length=2, pad=2, width=.55, left=j == 0)
                ax.grid(axis="y", color="#d1d7dc", lw=.45)
                ax.set_axisbelow(True)
                for spine in ax.spines.values():
                    spine.set_color("#86939c")
                if i == 0:
                    ax.set_title(condition, fontsize=8.5, weight="bold", pad=4)
                if j == 0:
                    ax.set_ylabel(scenario.replace(" only", ""), labelpad=3)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2,
                   frameon=False, columnspacing=1.2, handletextpad=.5, borderaxespad=.15)
        fig.text(.007, .48, "Fraction within tolerance", rotation=90, va="center")
        fig.text(.59, .014, "Matched sample", ha="center")
        fig.savefig(SOURCE / "figures/motion_recovery.pdf", metadata={"CreationDate": None})
        plt.close(fig)


if __name__ == "__main__":
    summary, curve = score(replay())
    plot(curve)
