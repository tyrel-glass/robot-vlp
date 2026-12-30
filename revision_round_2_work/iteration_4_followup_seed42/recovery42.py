"""Replay the fixed 150 matched captures without training or selecting events.

Run ~/miniforge3/envs/robot-vlp/bin/python -B recovery42.py incremental
after the selected fit completes. --old-fits uses only the baseline checkpoint
and writes to recovery42/smoke/<variant>/ instead of recovery42/.

Indices are zero-based. Sample 1 is the move into source_index. Confirmation
is the fifth consecutive sample below both 50 mm and 10 degrees. Blank event
times and infinite pooled medians denote failure to reach them by sample 50.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "iteration_4_followup"
OUTPUT = ROOT / "recovery42"
SEED = 42
LSTMS = dict(full="Full LSTM", incremental="Incremental LSTM",
             no_vlp_heading="No-course LSTM", vlp_only="VLP-only LSTM")
DEPLOYED, POSITION, SPATIAL = "Deployed LSTM", "Position EKF", "Spatial EKF"
CLASSES = ["Translation only", "Rotation only", "Combined"]
CONTROLS = ["encoder_location_change", "encoder_heading_change_rad"]


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=LSTMS)
    parser.add_argument("--old-fits", action="store_true",
                        help="test a baseline fit in recovery42/smoke/<variant>/")
    args = parser.parse_args()
    fit = (BASE if args.old_fits else ROOT) / "fits" / f"{args.variant}.keras"
    status = ROOT / "status" / f"{SEED}_0_{args.variant}.json"
    if not fit.is_file():
        parser.error(f"Missing fit: {fit}")
    if not args.old_fits and status.exists() and not json.loads(status.read_text())["complete"]:
        parser.error(f"Fit still in progress: {fit}")
    output = OUTPUT / "smoke" / args.variant if args.old_fits else OUTPUT
    return args.variant, fit, output


if __name__ == "__main__":
    options = arguments()

# Limit numerical libraries before secondary imports NumPy and TensorFlow.
sys.dont_write_bytecode = True
for name in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
             "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
    os.environ[name] = "1"
os.environ.update(MPLCONFIGDIR=str(OUTPUT / ".mpl"), MPLBACKEND="Agg",
                  CUDA_VISIBLE_DEVICES="-1", TF_DETERMINISTIC_OPS="1")

from secondary import e, np, pd, r, spatial_fit, tf

SAMPLES = np.arange(1, 51)
GROUP = ["scenario", "condition", "method"]
KEY = GROUP + ["event", "run", "pre_splice_index", "source_index"]
ERRORS = ["position_mm", "heading_deg"]


def manifest():
    path = BASE / "comparison_capture_events.csv"
    # Pin the current selection, including the replacement for combined event 143.
    assert sha256(path.read_bytes()).hexdigest() == (
        "c9b2e518b74ca0ede9bc359e958b635347a602ebae95e6fa232d7d9e251b73bb")
    events = pd.read_csv(path)
    np.testing.assert_array_equal(events.event_id, np.arange(1, 151))
    assert events.scenario.value_counts().to_dict() == dict.fromkeys(CLASSES, 50)
    assert set(events.run) == set(e.live) and len(e.live) == 9
    return events


def infer(model, windows):
    pos, heading = model(windows, training=False)
    return np.column_stack([pos, np.arctan2(heading[:, 0], heading[:, 1])])


def deployed_pose(model, frame, indices):
    # Same growing history as e.deployed, with direct calls to avoid tf.data workers.
    widths = np.minimum(indices + 1, 25)
    pose = np.full((len(frame), 3), np.nan)
    for width in np.unique(widths):
        ix = indices[widths == width]
        pose[ix] = infer(model, r.make_rnn_windows(frame, width)[ix - width + 1])
    return pose


def replay(events, variant, fit):
    selected = LSTMS[variant]
    _, deployed = e.load_archived()
    model = tf.keras.models.load_model(fit, compile=False)
    q, cov = r.estimate_covariances([e.runs[i] for i in e.FIT])
    field, spatial_cov = spatial_fit(e.FIT)

    def predict(frame, indices):
        # Use exactly the same 20-row input masks as the selected refit.
        x, _, ix = e.arrays(frame, variant)
        valid = ix >= 21
        np.testing.assert_array_equal(ix[valid], np.arange(21, len(frame)))
        pose = np.full((len(frame), 3), np.nan)
        pose[ix[valid]] = infer(model, x[valid])
        # Both filters start at the original recording origin, even for captures.
        return {
            selected: pose,
            SPATIAL: e.spatial_ekf(frame, q, spatial_cov, field),
            DEPLOYED: deployed_pose(deployed, frame, indices),
            POSITION: e.kalman(frame, r.POSITION_EKF, q, cov),
        }

    rows = []
    for run, raw in e.live.items():
        full = r.derive_vlp_angles(raw.copy())
        nominal = predict(full, np.arange(21, len(full)))
        for event in events[events.run == run].itertuples():
            pre, src = event.pre_splice_index, event.source_index
            # Geometry is evaluated before the first recorded destination move.
            delta = full.loc[src - 1, e.truth] - full.loc[pre, e.truth]
            np.testing.assert_allclose(
                [np.linalg.norm(delta.iloc[:2]), np.degrees(abs(r.wrap_angle(delta.iloc[2])))],
                [event.translation_m, event.rotation_deg], rtol=0, atol=1e-10)
            splice, start = r.build_spliced_live_frame(full, pre, src, e.PROTOCOL)
            assert start == pre + 1 and 21 <= start < src
            pd.testing.assert_frame_equal(splice.iloc[:start], full.iloc[:start], check_exact=True)
            dst = src + SAMPLES - 1
            cap = start + SAMPLES - 1
            cols = CONTROLS + e.vlp + e.truth
            np.testing.assert_array_equal(splice.loc[cap, cols], full.loc[dst, cols])
            np.testing.assert_array_equal(splice.loc[cap[2:], r.RNN_FEATURES[:5]],
                                          full.loc[dst[2:], r.RNN_FEATURES[:5]])
            captured = predict(splice, cap)
            for method in (POSITION, SPATIAL, selected):
                np.testing.assert_allclose(captured[method][:start], nominal[method][:start],
                                           rtol=0, atol=2e-6 if method == selected else 1e-12)
            # Only variants without absolute encoder pose have identical histories
            # once both course-derived rows leave the 20-row window (sample 22).
            if variant in ("incremental", "vlp_only"):
                np.testing.assert_allclose(captured[selected][cap[21:]], nominal[selected][dst[21:]],
                                           rtol=0, atol=2e-6)
            for method in captured:
                for condition, frame, ix, estimates in [
                    ("Capture", splice, cap, captured), ("Nominal", full, dst, nominal)
                ]:
                    errors = e.record(frame, estimates[method][ix], ix, run, method)
                    rows.append(errors.assign(event=event.event_id, scenario=event.scenario,
                                              condition=condition, sample=SAMPLES,
                                              pre_splice_index=pre, source_index=src,
                                              destination_index=dst))
        print(run, flush=True)

    trace = pd.concat(rows, ignore_index=True)
    assert len(trace) == 60000 and np.isfinite(trace[ERRORS]).all().all()
    assert not trace.duplicated(["event", "method", "condition", "sample"]).any()
    trace["inside"] = (trace.position_mm < 50) & (trace.heading_deg < 10)
    return trace


def score(ordered):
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


def plot(curve, selected, output):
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
                for method, color, style in [(selected, "#00659b", "-"),
                                             (SPATIAL, "#b24705", (0, (3, 1.4)))]:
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
        fig.savefig(output / "motion_recovery.pdf", metadata={"CreationDate": None})
        plt.close(fig)


def tables(trace, selected):
    trace = trace.sort_values(KEY + ["sample"])
    events, summary = score(trace)
    pair = [selected, SPATIAL]
    matched = trace[trace.method.isin(pair)]
    pooled = pd.concat([matched, matched.assign(scenario="All")], ignore_index=True)
    curve = pooled.groupby(GROUP + ["sample"]).inside.agg(
        events="size", inside="sum", fraction="mean")
    assert len(curve) == 800 and curve.events.isin([50, 150]).all()
    # Preserve the two baseline CSV layouts and their different row orders.
    return {
        "extended_capture_events": events.sort_values(["event", "method", "condition"]),
        "extended_capture_summary": summary,
        "matched_capture_trace": matched,
        "matched_capture_events": events.loc[events.method.isin(pair), KEY + [
            "at_50_mm", "at_50_deg", "inside_at_50", "first_confirmation", "confirmed"]],
        "matched_capture_summary": summary[summary.method.isin(pair)].drop(
            columns=["confirmed_by_5", "confirmed_by_10", "inside_at_10"]),
        "matched_capture_curve": curve.reset_index(),
    }


def verify(results, old_incremental):
    # The new fit may differ. The three frozen methods should always reproduce.
    methods = [DEPLOYED, POSITION, SPATIAL]
    if old_incremental:
        methods.append(LSTMS["incremental"])
    for name, table in results.items():
        reference = ROOT / "baseline/data" if name.startswith("extended") else BASE
        saved = pd.read_csv(reference / f"{name}.csv")
        actual = table[table.method.isin(methods)].reset_index(drop=True)
        expected = saved[saved.method.isin(methods)].reset_index(drop=True)
        if "first_confirmation" in actual:
            # Match nullable integer event times to the CSV representation of blanks.
            actual["first_confirmation"] = actual.first_confirmation.astype(float)
            expected["first_confirmation"] = expected.first_confirmation.astype(float)
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_exact=False,
                                      rtol=0, atol=.002)


def main(variant, fit, output):
    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    print("Replaying", fit, flush=True)
    trace = replay(manifest(), variant, fit)
    selected = LSTMS[variant]
    results = tables(trace, selected)
    verify(results, fit == BASE / "fits/incremental.keras")
    output.mkdir(parents=True, exist_ok=True)
    plot(results["matched_capture_curve"].set_index(GROUP + ["sample"]), selected, output)
    for name, table in results.items():
        table.to_csv(output / f"{name}.csv", index=False)
    summary = results["extended_capture_summary"]
    print(summary[summary.scenario == "All"].round(3).to_string(index=False))
    print("Wrote", output)


if __name__ == "__main__":
    main(*options)
