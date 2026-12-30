"""S7 reference-only sensitivity for comparison.py's ten primary-seed folds.

Run with ~/miniforge3/envs/robot-vlp/bin/python -B reference_check_folds.py.
Keep archived inputs, initialization and estimates fixed. Reconstruct classical
poses with comparison.filter_folds() on original data only. Check the resulting
errors against the current traces before changing the scoring reference.

Rows 21 onward enter the median and P90. Rank 1 is the lowest error among
all eight methods, within each run or after equal averaging of run statistics.
Every delta is transposed minus archived. Offset samples follow the separate
bias diagnostic, which includes every finite pair, even before row 21.
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "manuscript/supplement/data"
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".mpl"))

from comparison import e, r, pd, np, LSTMS, FILTERS, spatial_fit, predict_filters
from scipy.spatial.transform import Rotation

RUNS = range(1, 11)
ERROR = ["position_mm", "heading_deg"]
METRICS = [f"{key}_{stat}" for key in ERROR for stat in ("median", "p90")]
TARGET = np.array([[0., 0., .9], [0., 0., 0.], [.9, 0., 0.]])


def axes(points):
    a, b = points[[0, 2]] - points[1]
    normal = np.cross(a, b)
    a /= np.linalg.norm(a)
    normal /= np.linalg.norm(normal)
    return np.column_stack([a, np.cross(normal, a), normal])


def errors(pose, reference):
    d = pose - reference
    return np.column_stack([1000 * np.linalg.norm(d[:, :2], axis=1),
                            np.degrees(np.abs(r.wrap_angle(d[:, 2])))])


def references(run, frame, points, check):
    # S7 stores all three registered calibration points as residuals from
    # TARGET in each convention. The paired triangles determine new @ old.T.
    registered = []
    for name in ("Archived", "Transposed"):
        rows = points.loc[(points.source == f"Offline run {run}") & (points['transform'] == name)]
        rows = rows.sort_values("calibration_point")
        np.testing.assert_array_equal(rows.calibration_point, [1, 2, 3])
        registered.append(TARGET + rows[["dx_mm", "dy_mm", "dz_mm"]].to_numpy() / 1000)
    old, new = registered
    delta = axes(new) @ axes(old).T
    centre = TARGET.mean(axis=0)
    np.testing.assert_allclose((old - centre) @ delta.T + centre, new, atol=1e-12, rtol=0)
    tracker = frame[["vive_x", "vive_y", "vive_z"]].to_numpy()
    revised = (tracker - centre) @ delta.T + centre
    matrices = np.stack([np.fromstring(s.translate(str.maketrans("[]", "  ")), sep=" ").reshape(4, 4)
                         for s in frame.transformed_vive])
    # Same 'zyx' extraction, 70 mm lever arm and heading as reference_check.py.
    yaw = Rotation.from_matrix(delta @ matrices[:, :3, :3]).as_euler("zyx")[:, 0]
    alternative = np.column_stack([revised[:, 0] + .07 * np.sin(yaw),
                                   revised[:, 2] + .07 * np.cos(yaw), r.wrap_angle(yaw + np.pi)])
    archived = frame[e.truth].to_numpy()
    change = errors(alternative, archived)
    np.testing.assert_allclose(np.median(change, axis=0),
                               check[["center_change_median_mm", "yaw_change_median_deg"]],
                               atol=1e-8, rtol=0)
    return archived, alternative


def fixed_estimates(run, frame, ids, filters):
    ix = np.arange(21, len(frame))
    for variant, name in LSTMS.items():
        trace = pd.read_csv(HERE / f"folds/2026/results/loro_b32_e222_fold_{run:02d}_{variant}_trace.csv")
        np.testing.assert_array_equal(trace.run, run)
        np.testing.assert_array_equal(trace.method, f"LSTM {variant}")
        np.testing.assert_array_equal(trace["index"], ix)
        # The CSV uses round-trippable float32 decimal representations.
        pose = trace[["x_m", "y_m", "heading_rad"]].to_numpy(np.float32)
        yield name, pose, trace[ERROR].to_numpy()

    # Reconstruct the comparison estimates ONCE, entirely in archived geometry.
    fit = [e.runs[i] for i in ids]
    calibration = e.calibrate(fit)
    q, cov = r.estimate_covariances([e.apply(f, calibration) for f in fit])
    field, spatial_cov = spatial_fit(ids)
    f = e.initialized(e.apply(frame, calibration))
    for name, pose in predict_filters(f, q, cov, field, spatial_cov, [], run, FILTERS):
        trace = filters.loc[(filters.run == run) & (filters.method == name)].sort_values("index")
        np.testing.assert_array_equal(trace["index"], ix)
        yield name, pose[ix], trace[ERROR].to_numpy()


def statistics(values):
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite scores")
    return np.quantile(values, [.5, .9], axis=0).T.ravel()


def score(run, name, pose, saved, refs):
    old, new = (x[21:] for x in refs)
    reproduced = errors(pose, old)
    discrepancy = np.abs(reproduced - saved).max(axis=0)
    np.testing.assert_allclose(reproduced, saved, rtol=0, atol=1e-9, err_msg=f"{run} {name}")
    row = dict(run=run, method=name, scored_rows=len(old),
               source="saved pose" if name in LSTMS.values() else "fixed replay",
               max_check_mm=discrepancy[0], max_check_deg=discrepancy[1])
    for prefix, values in (("archived", reproduced), ("transposed", errors(pose, new))):
        row.update({f"{prefix}_{key}": x for key, x in zip(METRICS, statistics(values))})
    return row


def fit_ids(run):
    test = run - 1
    return [i for i in range(10) if i not in (test, (test + 1) % 10)]


def load_references():
    points = pd.read_csv(DATA / "calibration_points.csv")
    check = pd.read_csv(DATA / "calibration.csv").set_index("run")
    return {run: references(run, e.runs[run-1], points, check.loc[run]) for run in RUNS}


def replay(refs):
    filters = pd.read_csv(HERE / "filter_fold_trace.csv")
    if len(filters) != len(FILTERS) * sum(len(a) - 21 for a, _ in refs.values()):
        raise ValueError("Unexpected filter trace size")
    rows = []
    for run in RUNS:
        for name, pose, saved in fixed_estimates(run, e.runs[run-1], fit_ids(run), filters):
            rows.append(score(run, name, pose, saved, refs[run]))
            print(f"Verified run {run}, {name}", flush=True)
    return pd.DataFrame(rows)


def offsets(refs):
    """VLP minus robot centre, pooled by finite pair including row zero.

    The held-run value is descriptive only. Neither alternative mean is used
    for correction or for rebuilding the archived spatial estimates.
    """
    baseline = pd.read_csv(DATA / "fold_offsets.csv").set_index("fold")
    residuals = {}
    for run, (archived, transposed) in refs.items():
        vlp = e.runs[run - 1][e.vlp].to_numpy()
        pair = np.stack([vlp - archived[:, :2], vlp - transposed[:, :2]], axis=1)
        residuals[run] = pair[np.isfinite(pair).all(axis=(1, 2))]

    rows = []
    for run in RUNS:
        fit = [i + 1 for i in fit_ids(run)]
        row = dict(run=run, stopping_run=run % 10 + 1, fit_runs=" ".join(map(str, fit)))
        for group, ids in (("fit", fit), ("held", [run])):
            sample = np.concatenate([residuals[i] for i in ids])
            old, new = 1000 * sample.mean(axis=0)
            expected = baseline.loc[run, [group + "_n", group + "_x_mm", group + "_y_mm"]]
            np.testing.assert_allclose(np.r_[len(sample), old], expected, rtol=0, atol=1e-9)
            row[group + "_n"] = len(sample)
            for label, (x, y) in (("archived", old), ("transposed", new), ("delta", new - old)):
                row[f"{group}_{label}_x_mm"] = x
                row[f"{group}_{label}_y_mm"] = y
            row[group + "_delta_norm_mm"] = np.linalg.norm(new - old)
        rows.append(row)
    return pd.DataFrame(rows)


def ranked(frame):
    out = frame.copy()
    for key in METRICS:
        for label in ("archived", "transposed"):
            col = label + "_" + key
            scores = frame.groupby("run")[col] if "run" in frame else frame[col]
            out[col + "_rank"] = scores.rank(method="min").astype(int)
        out["delta_" + key] = out["transposed_" + key] - out["archived_" + key]
    return out


def report(frame, offset_table):
    # Match comparison.scores, then average per-run quantiles with equal weights.
    expected = pd.read_csv(HERE / "comparison_fold_by_run.csv")
    keys = ["method", "run"]
    actual = frame.set_index(keys, verify_integrity=True).sort_index()
    target = expected.set_index(keys, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(actual.index, target.index)
    archived = ["archived_" + key for key in METRICS]
    transposed = ["transposed_" + key for key in METRICS]
    np.testing.assert_allclose(actual[archived], target[METRICS], atol=1e-9, rtol=0)
    grouped = frame.groupby("method")
    means = grouped[archived + transposed].mean()
    baseline = pd.read_csv(HERE / "comparison_fold_means.csv").set_index("method")
    np.testing.assert_allclose(means[archived], baseline.loc[means.index, METRICS], atol=1e-9, rtol=0)
    means.insert(0, "runs", grouped.size())
    means.insert(1, "scored_rows", grouped.scored_rows.sum())
    means = ranked(means.reset_index()).sort_values("archived_position_mm_median")
    by_run = ranked(frame).sort_values(["run", "archived_position_mm_median"])
    for label, table in [("by_run", by_run), ("means", means), ("offsets", offset_table)]:
        table.to_csv(DATA / f"reference_folds_{label}.csv", index=False)

    print("Maximum absolute archived trace differences", frame[["max_check_mm", "max_check_deg"]].max())
    print(means[["method"] + archived + transposed].to_string(index=False))
    for key in METRICS:
        a, b = (prefix + "_" + key + "_rank" for prefix in ("archived", "transposed"))
        changed = by_run.loc[by_run[a] != by_run[b], ["run", "method", a, b]]
        print(key, "mean ranks changed", (means[a] != means[b]).sum())
        if len(changed):
            print(changed.to_string(index=False))
    selected = pd.read_csv(HERE / "comparison_selection.csv").iloc[0]
    for prefix in ("archived", "transposed"):
        col = prefix + "_position_mm_median"
        wide = by_run.pivot(index="run", columns="method", values=col)
        gap = wide[selected.lstm] - wide[selected.ekf]
        print(prefix, selected.lstm, "minus", selected.ekf, gap.mean(), "mm, positive runs", (gap > 0).sum())
    print(offset_table[["run", "fit_delta_norm_mm", "held_delta_norm_mm"]].to_string(index=False))


if __name__ == "__main__":
    references_by_run = load_references()
    report(replay(references_by_run), offsets(references_by_run))
