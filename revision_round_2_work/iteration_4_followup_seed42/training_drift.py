"""Regenerate only the S4 drift figure and its data with the robot-vlp Python (-B)."""
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUPP = HERE / "manuscript/supplement"
DATA = SUPP / "data"
SEED = HERE / "folds/42"
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mpl"))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from secondary import e, np, pd, r, tf

FIRST = 21  # First 20-sample window starts at row 2.
VARIANTS = {"full": "#BF490C", "incremental": "#00659B"}
BINS = np.arange(0, 1351, 50)


def check_angles(frame):
    """Check stored VLP angles against fixes, allowing for single-precision inputs."""
    course = frame.vlp_heading_hist_rad.to_numpy()[1:]
    change = frame.vlp_heading_change_rad.to_numpy()[2:]
    bearing = np.arctan2(*np.diff(frame[e.vlp].to_numpy(), axis=0).T)
    np.testing.assert_allclose(r.wrap_angle(course - bearing), 0, atol=1e-5)
    np.testing.assert_allclose(change, r.wrap_angle(np.diff(course)), atol=1e-6, rtol=0)
    for angle in (course, change, frame.encoder_heading_hist_rad.to_numpy()):
        if not ((angle >= -np.pi) & (angle < np.pi)).all():
            raise ValueError("Angle outside principal range")
    return (np.abs(np.diff(course)) > np.pi).sum()


def endpoints(frame, fold, run):
    delta = frame[e.enc[:2]].to_numpy() - frame[e.truth[:2]].to_numpy()
    drift = 1000 * np.linalg.norm(delta[FIRST:], axis=1)
    x = r.make_rnn_windows(frame)[2:]
    np.testing.assert_array_equal(x[:, -1, 4], frame.encoder_heading_change_rad.to_numpy(np.float32)[FIRST:])
    return pd.DataFrame(dict(fold=fold, run=run, index=frame.index[FIRST:], drift_mm=drift,
                             window_over180=(np.abs(x[:, :, 4]) > np.pi).any(axis=1))), x


def check_model(fold, variant, train, test, held, frame):
    """Compare fit-window moments and held predictions with the actual seed-42 fit."""
    name = f"loro_b32_e500_fold_{fold:02d}_{variant}"
    trace = pd.read_csv(SEED / "results" / f"{name}_trace.csv")
    pd.testing.assert_frame_equal(trace[["run", "index"]], held[["run", "index"]])
    if not trace.method.eq(f"LSTM {variant}").all():
        raise ValueError(name)
    if variant == "incremental":
        # Preserve the feature strides for the original float32 reduction order.
        train, test = train.copy(order="K"), test.copy(order="K")
        train[:, :, 5:] = 0
        test[:, :, 5:] = 0
    model = tf.keras.models.load_model(SEED / "models" / f"{name}.keras", compile=False)
    mean, variance, _ = model.get_layer("normalization").get_weights()
    np.testing.assert_allclose(train.mean(axis=(0, 1)), mean, atol=1e-7, rtol=1e-6)
    np.testing.assert_allclose(train.var(axis=(0, 1)), variance, atol=1e-7, rtol=1e-6)
    pos, heading = model(test, training=False)
    truth = frame[e.truth].to_numpy()[FIRST:]
    error = 1000 * np.linalg.norm(pos.numpy() - truth[:, :2], axis=1)
    yaw = np.arctan2(heading[:, 0], heading[:, 1])
    angle = np.degrees(np.abs(r.wrap_angle(yaw - truth[:, 2])))
    np.testing.assert_allclose(error, trace.position_mm, atol=.002, rtol=0)
    np.testing.assert_allclose(angle, trace.heading_deg, atol=.002, rtol=0)
    held[f"{variant}_mm"] = trace.position_mm
    return np.max(np.abs(error - trace.position_mm))


def fold_data(row, support):
    fold, stop = row.fold, row.fold % 10 + 1
    ids = [run for run in range(1, 11) if run not in (fold, stop)]
    if row.stopping_run != stop or list(map(int, row.fit_runs.split(","))) != ids:
        raise ValueError(f"Incorrect split in fold {fold}")
    # Use the manifest only for split and calibration checks. Its old scoring
    # boundary predates the row-2 input restriction in fold.py.
    calibration = e.calibrate([e.runs[i-1] for i in ids])
    factor, lines = calibration
    np.testing.assert_allclose(factor, row.meters_per_count, atol=1e-15, rtol=0)
    np.testing.assert_allclose(lines, [json.loads(row.negative_fit), json.loads(row.positive_fit)],
                               atol=1e-12, rtol=0)

    windows, fits, exceptions = [], [], []
    for run in ids + [stop, fold]:
        role = "fit" if run in ids else "stopping" if run == stop else "held"
        calibrated = e.apply(e.runs[run-1], calibration)
        turn = calibrated.encoder_heading_change_rad.to_numpy()
        for k in np.flatnonzero(np.abs(turn[1:]) > np.pi) + 1:
            exceptions.append(dict(fold=fold, role=role, run=run, index=k,
                                   counts=calibrated.encoder_heading_change_step.iloc[k],
                                   command_deg=np.degrees(turn[k]),
                                   wrapped_deg=np.degrees(r.wrap_angle(turn[k]))))
        if run == stop:
            continue
        frame = e.initialized(calibrated)
        yaw = frame.encoder_heading_hist_rad.to_numpy()
        np.testing.assert_allclose(yaw[1:], r.wrap_angle(yaw[:-1] + turn[1:]), atol=1e-12, rtol=0)
        points, x = endpoints(frame, fold, run)
        if role == "fit":
            fits.append(points)
            windows.append(x)
        else:
            held, test, reference = points, x, frame

    fit, train = pd.concat(fits, ignore_index=True), np.concatenate(windows)
    p90, maximum = np.quantile(fit.drift_mm, [.9, 1])
    xy = train[:, :, 6:8]
    outside = (test[:, :, 6:8] < xy.min(axis=(0, 1))) | (test[:, :, 6:8] > xy.max(axis=(0, 1)))
    held["outside_xy"] = outside.any(axis=(1, 2))
    held["above_fit_p90"] = held.drift_mm > p90
    held["above_fit_max"] = held.drift_mm > maximum
    saved = support.loc[support.run == fold].reset_index(drop=True)
    keys = ["run", "index", "outside_xy"]
    pd.testing.assert_frame_equal(held[keys], saved[keys])
    for actual, column in [(held.drift_mm, "drift_mm"), (p90, "fit_p90_mm"), (maximum, "fit_max_mm")]:
        np.testing.assert_allclose(actual, saved[column], atol=1e-9, rtol=0)

    replay_diff = max(check_model(fold, v, train, test, held, reference) for v in VARIANTS)
    summary = dict(fold=fold, stopping_run=stop, fit_runs=row.fit_runs, fit_n=len(fit),
                   fit_p90_mm=p90, fit_max_mm=maximum, held_n=len(held),
                   above_fit_p90=held.above_fit_p90.sum(), above_fit_max=held.above_fit_max.sum(),
                   outside_xy=held.outside_xy.sum(), fit_windows_over180=fit.window_over180.sum(),
                   held_windows_over180=held.window_over180.sum(), course_wraps=check_angles(reference),
                   max_drift_diff_mm=abs(held.drift_mm - saved.drift_mm).max(),
                   max_replay_diff_mm=replay_diff)
    print(f"Verified fold {fold}", flush=True)
    return fit, held, summary, exceptions


def plot(fit, held, summary):
    limit=max(440, float(held[["full_mm","incremental_mm"]].max().max())*1.03)
    rng=np.random.default_rng(42)
    fig = plt.figure(figsize=(10, 4.6))
    grid = fig.add_gridspec(2, 5, left=.082, right=.991, top=.877, bottom=.122,
                            wspace=.16, hspace=.45)
    ink, hist, dash = "#19394E", "#78958E", "#37454F"
    histograms = {}
    for fold, group in fit.groupby("fold"):
        n, _ = np.histogram(group.drift_mm, BINS)
        if n.sum() != len(group):
            raise ValueError("Fit drift outside bins")
        histograms[fold] = 100 * n / len(group)
    ymax = 5 * np.ceil(np.max(list(histograms.values())) / 5)
    for row in summary.itertuples():
        fold = row.fold
        i, j = divmod(fold-1, 5)
        sub = grid[i, j].subgridspec(2, 1, height_ratios=[1, 3.35], hspace=.09)
        top = fig.add_subplot(sub[0])
        ax = fig.add_subplot(sub[1], sharex=top)
        top.set_title(f"Run {fold}", fontsize=12, weight="bold", color=ink, pad=3)
        top.stairs(histograms[fold], BINS, fill=True, color=hist, lw=.6, edgecolor=hist)
        top.set_ylim(0, ymax)
        top.set_yticks([ymax], [f"{ymax:g}%"])
        top.tick_params(axis="x", bottom=False, labelbottom=False)
        data = held[held.fold == fold]
        if data.drift_mm.max() > BINS[-1] or data[["full_mm", "incremental_mm"]].max().max() > limit:
            raise ValueError("Held point outside axes")
        # Shuffle draw order only, so neither model consistently hides the other.
        errors = data[["full_mm", "incremental_mm"]].to_numpy().ravel()
        order = rng.permutation(len(errors))
        colors = np.tile(list(VARIANTS.values()), len(data))
        ax.scatter(np.repeat(data.drift_mm.to_numpy(), 2)[order], errors[order],
                   s=3.7, alpha=.35, c=colors[order], lw=0)
        ax.set_yscale("function", functions=(np.sqrt, np.square))
        ax.set_ylim(0, limit)
        ax.set_yticks([0, 25, 100, 225, 400])
        ax.set_xlim(0, BINS[-1])
        ax.set_xticks([0, 600, 1200])
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DCE3E6", lw=.65)
        for panel in (top, ax):
            panel.axvline(row.fit_p90_mm, ls=(0, (3, 2)), lw=1, color=dash)
            panel.spines[["top", "right"]].set_visible(False)
            panel.spines[["left", "bottom"]].set_color("#87949C")
            panel.tick_params(labelsize=10.5, colors=ink, length=2.3, pad=2)
            panel.tick_params(axis="y", labelleft=j == 0, left=j == 0)
    handles = [Patch(color=hist, label="Fit endpoints per 50 mm"),
               Line2D([], [], color=dash, ls="--", label="Fit P90", lw=1.3)]
    handles.extend(Line2D([], [], marker="o", ls="", color=color, ms=7, label=f"{v.title()} LSTM")
                   for v, color in VARIANTS.items())
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=12,
               handlelength=1.45, handletextpad=.5, borderaxespad=.1, labelcolor=ink)
    fig.supxlabel("Encoder drift at window endpoint (mm)", fontsize=13, color=ink, y=.004)
    fig.supylabel("Position error (mm, square-root scale)", fontsize=12, color=ink, x=.003)
    fig.savefig(SUPP / "figures/followup_drift.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main():
    manifest = pd.read_csv(DATA / "fold_manifest.csv", float_precision="round_trip")
    np.testing.assert_array_equal(manifest.fold, np.arange(1, 11))
    support = pd.read_csv(HERE / "held_support.csv", float_precision="round_trip")
    folds = [fold_data(row, support) for row in manifest.itertuples()]
    fits, tests, summaries, turns = zip(*folds)
    fit, held = pd.concat(fits), pd.concat(tests)
    summary = pd.DataFrame(summaries)
    commands = pd.DataFrame([event for group in turns for event in group])
    if len(held) != len(support) or len(fit) != 8 * len(held):
        raise ValueError("Incomplete fold coverage")
    print(summary.to_string(index=False))
    print(commands.groupby("role").command_deg.agg(["size", "min", "max"]))
    print(commands[commands.role == "held"].to_string(index=False))
    with plt.rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans"}):
        plot(fit, held, summary)
    for suffix, frame in [("fit", fit), ("held", held), ("summary", summary), ("over180", commands)]:
        frame.to_csv(DATA / f"training_drift_{suffix}.csv", index=False)


if __name__ == "__main__":
    main()
