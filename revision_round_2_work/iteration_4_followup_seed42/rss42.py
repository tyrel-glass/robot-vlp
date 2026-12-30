"""Replay extracted RSS perturbations with seed 42 and frozen estimators."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = HERE.parent / "iteration_4_followup"
OUT = HERE / "rss42"
ROUND1 = ROOT.parent / "Sensors-103366-2026-revision-1/revision_round_1/analysis"
WP4 = "WP4_source_gain_sensitivity"
ARCHIVE = ROUND1 / "outputs" / WP4
SUPP = HERE / "baseline/revision_round_1/analysis/outputs" / WP4
ODOMETRY = ARCHIVE.parent / "WP1_ekf_comparison/held_out_metrics.csv"
NAV = ROOT / "data/interim/exp_vive_navigated_paths"
CNC = ROOT / "models/vlp/CNC"
SEED = 42
LABELS = {"full": "Full LSTM", "incremental": "Incremental LSTM",
          "no_vlp_heading": "No-course LSTM", "vlp_only": "VLP-only LSTM"}


def configure(tmp):
    # Configure before importing any numerical packages. Keep transient files local.
    for cache in (BASE / ".mpl").glob("fontlist-v*.json"):
        (Path(tmp) / cache.name).write_bytes(cache.read_bytes())
    for key in ("TF_NUM_INTEROP_THREADS", "TF_NUM_INTRAOP_THREADS", "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "OMP_THREAD_LIMIT"):
        os.environ[key] = "1"
    os.environ.update(MPLBACKEND="Agg", MPLCONFIGDIR=tmp, KERAS_HOME=tmp,
                      XDG_CACHE_HOME=tmp, TMPDIR=tmp, TEMP=tmp, TMP=tmp,
                      TF_DETERMINISTIC_OPS="1", CUDA_VISIBLE_DEVICES="-1")
    sys.path[:0] = [str(ROUND1), str(ARCHIVE), str(HERE.parent / "iteration_2")]
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.keras.utils.set_random_seed(SEED)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def check_inputs():
    old = read(ARCHIVE / "provenance.json")
    files = {"held_out": NAV / "exp1_9_high_acc.csv",
             "raw_navigation": ROOT / "data/raw/experiments/Robot/exp1_9.csv",
             "vlp_metadata": CNC / "CNC_vlp_models.pkl",
             "vlp_model": CNC / "high_acc_model.keras",
             "rnn_model": ROOT / "models/navigation_neural_nets/rnn.keras"}
    for key, path in files.items():
        if digest(path) != old[key + "_sha256"]:
            raise ValueError(f"Archived input has changed: {path}")
    return files


def historical():
    import numpy as np
    import pandas as pd
    import tensorflow as tf
    import reviewer_revision_work_packages as wp
    import plot_rss_sensitivity as plots

    files = check_inputs()
    old = read(ARCHIVE / "reported_sensitivity_provenance.json")
    for name in ("random_rss_sensitivity.pdf", "single_carrier_rss_sensitivity.pdf",
                 "reported_sensitivity_table.tex"):
        if digest(SUPP / name) != digest(ARCHIVE / name):
            raise ValueError(f"Baseline does not match WP4: {name}")
    for name, expected in old["source_sha256"].items():
        if digest(ARCHIVE / name) != expected:
            raise ValueError(f"Changed WP4 results: {name}")
    if digest(ODOMETRY) != old["odometry_reference"]["source_sha256"]:
        raise ValueError("Changed WP1 odometry reference")

    # Use WP4's original alignment, windows, metrics and RNG order. Direct calls
    # in the original Keras batches avoid predict() creating a tf.data pool.
    model = tf.keras.models.load_model(files["rnn_model"], compile=False)

    class FrozenLSTM:
        @staticmethod
        @tf.function(input_signature=[tf.TensorSpec([None, 20, 8], tf.float32)])
        def infer(x):
            return model(x, training=False)

        def predict(self, x, verbose=0):
            batches = [self.infer(x[i:i+32]) for i in range(0, len(x), 32)]
            return tuple(np.concatenate(parts) for parts in zip(*batches))

    wp.RANDOM_SEED = SEED
    wp.run_wp4_source_gain_sensitivity(ROOT, OUT, rnn_model=FrozenLSTM())
    out = OUT / WP4
    spec = read(out / "perturbation_specification.json")
    original = read(ARCHIVE / "perturbation_specification.json")
    for key, value in original.items():
        if key not in ("random_seed", "reconstruction_max_abs_position_difference_m"):
            if spec[key] != value:
                raise ValueError(f"WP4 protocol mismatch: {key}")
    if spec["random_seed"] != SEED or spec["reconstruction_max_abs_position_difference_m"] > 1e-6:
        raise ValueError("Check WP4 seed or VLP reconstruction")
    provenance = read(out / "provenance.json")
    for key, path in files.items():
        if provenance[key + "_sha256"] != digest(path):
            raise ValueError(f"Unexpected WP4 input: {path}")

    name = "systematic_gain_results.csv"
    before, after = (pd.read_csv(folder / name) for folder in (ARCHIVE, out))
    pd.testing.assert_frame_equal(before, after, rtol=0, atol=1e-6)
    delta = (before.select_dtypes("number") - after.select_dtypes("number")).abs().max()
    baseline, single, random = plots.load_results(out)
    odometry = plots.load_odometry(ODOMETRY, baseline)
    plots.plot_single_carrier(baseline, single, out)
    plots.plot_random_noise(baseline, random, odometry, out)
    plots.write_table(baseline, single, random, out)
    save(out / "reported_sensitivity_provenance.json", {
        "random_seed": SEED, "previous_seed": original["random_seed"],
        "evaluation_rows_inclusive": [19, 318], "model_or_noise_generation_rerun": True,
        "random_aggregation": old["random_aggregation"],
        "odometry_reference": old["odometry_reference"],
        "excluded_from_paper": old["excluded_from_paper"],
        "source_sha256": {name: digest(out / name) for name in old["source_sha256"]},
        "script_sha256": {p.name: digest(p) for p in (Path(wp.__file__), Path(plots.__file__))},
        "systematic_max_abs_difference": delta.to_dict(),
        "tensorflow": tf.__version__, "numpy": np.__version__})
    print(out, "\n", delta, "\n", random.to_string(index=False))


def completed_fit(variant):
    job = f"{SEED}_0_{variant}"
    status = HERE / "status" / (job + ".json")
    fit = HERE / "fits" / (variant + ".keras")
    state = read(status) if status.is_file() else {}
    if not state.get("complete") or not fit.is_file():
        raise SystemExit(f"Waiting for completed refit {job}. No RSS replay written.")
    expected = dict(seed=SEED, fold=0, variant=variant, fit_runs=list(range(1, 9)),
                    stop_run=9, model=str(fit.relative_to(HERE)))
    if any(state.get(key) != value for key, value in expected.items()):
        raise SystemExit(f"Inconsistent refit metadata in {status}")
    return fit


def conditions(shape, seed):
    import numpy as np

    yield "Baseline", "None", 0., 0, np.ones(shape)
    for j, led in enumerate(("L1", "L2", "L3", "L4")):
        for fraction in (-.2, -.1, -.05, .05, .1, .2):
            gains = np.ones(shape)
            gains[:, j] += fraction
            yield "Single carrier", led, fraction, 0, gains
    rng = np.random.default_rng(seed)
    for sigma in (.02, .05, .1):
        for draw in range(30):
            yield "Random", "All", sigma, draw, np.maximum(.01, 1 + rng.normal(0, sigma, shape))


def predict_lstm(frame, variant, model, ix):
    from evaluate_iteration import arrays, np

    x, _, indices = arrays(frame, variant)
    keep = (indices >= ix[0]) & (indices <= ix[-1])
    np.testing.assert_array_equal(indices[keep], ix)
    p, h = model(x[keep], training=False)
    return np.column_stack([p, np.arctan2(h[:, 0], h[:, 1])])


def replay(variant, fit, tmp, audit=False):
    # The legacy imports call mkdir(exist_ok=True). Require existing directories
    # and redirect the one CSV written by spatial_calibration before calling it.
    for parent in (HERE.parent, HERE.parent / "iteration_2"):
        for name in ("models", "results"):
            if not (parent / name).is_dir():
                raise FileNotFoundError(parent / name)
    import evaluate_iteration as e
    from evaluate_iteration import np, pd, r, tf, wp

    files = check_inputs()
    e.OUT = tmp
    np.testing.assert_array_equal(e.FIT, np.arange(8))
    _, field, cov = e.spatial_calibration()
    pd.testing.assert_frame_equal(pd.read_csv(tmp / "spatial_fit.csv"),
                                  pd.read_csv(BASE / "spatial_fit.csv"))
    q, _ = r.estimate_covariances([e.runs[i] for i in e.FIT])
    f = e.initialized(e.runs[9])
    rss = f[wp.RSS_COLUMNS].to_numpy()
    if rss.shape != (354, 4) or not np.isfinite(rss).all():
        raise ValueError("Expected 354 complete four-carrier observations on run 10")
    scaler, vlp, _, _ = wp._load_vlp_model(ROOT)
    lstm = tf.keras.models.load_model(fit, compile=False)
    seed = 2026 if audit else SEED
    rows = []
    ix = np.arange(21, 320)
    for kind, led, level, draw, gains in conditions(rss.shape, seed):
        g = f.copy()
        g[e.vlp] = wp._vlp_predict_m(rss * gains, scaler, vlp)
        if kind == "Baseline":
            np.testing.assert_allclose(g[e.vlp], f[e.vlp], rtol=0, atol=1e-6)
        g = r.derive_vlp_angles(g)
        poses = {
            LABELS[variant]: predict_lstm(g, variant, lstm, ix),
            "Spatial EKF": e.spatial_ekf(g, q, cov, field)[ix],
            "VLP": g.loc[ix, e.vlp + ["vlp_heading_hist_rad"]].to_numpy(),
        }
        for label, pose in poses.items():
            scores = e.record(g, pose, ix, 10, label)
            errors = scores[["position_mm", "heading_deg"]].to_numpy()
            if not np.isfinite(errors).all():
                raise ValueError(f"Non-finite scores for {label}, {kind}, {led}, {level}, {draw}")
            rows.append([kind, led, level, draw, label, *np.quantile(errors, [.5, .9], axis=0).T.ravel()])

    keys = ["condition", "carrier", "fraction", "draw", "method"]
    metrics = ["position_median_mm", "position_p90_mm", "heading_median_deg", "heading_p90_deg"]
    results = pd.DataFrame(rows, columns=keys + metrics)
    if len(results) != 345 or results.duplicated(keys).any():
        raise ValueError("Expected 115 distinct conditions for each of three estimators")
    summary = (results.loc[results.condition == "Random"]
               .groupby(["fraction", "method"])[metrics].median().reset_index())
    table = summary.loc[summary.fraction == .1, ["method", "position_median_mm", "heading_median_deg"]]
    tex = "".join(f"{m} & {p:.2f} & {h:.2f} " + r"\\" + "\n"
                  for m, p, h in table.itertuples(index=False, name=None))
    old = pd.read_csv(BASE / "rss_results.csv", keep_default_na=False)
    if audit:
        pd.testing.assert_frame_equal(results, old, rtol=0, atol=1e-8)
        if tex != (HERE / "baseline/followup_rss.tex").read_text():
            raise ValueError("Archived secondary table mismatch")
        print("Reproduced", len(old), "archived rows, maximum absolute differences")
        print((results[metrics] - old[metrics]).abs().max())
        return

    # Fixed VLP and EKF conditions must match the old run regardless of refit.
    def controls(frame):
        return frame.loc[(frame.condition != "Random") & frame.method.isin(["Spatial EKF", "VLP"])]

    pd.testing.assert_frame_equal(controls(results), controls(old), rtol=0, atol=1e-8)
    results.to_csv(tmp / "rss_results.csv", index=False)
    summary.to_csv(tmp / "rss_random_summary.csv", index=False)
    (tmp / "followup_rss.tex").write_text(tex)
    inputs = [fit, files["vlp_metadata"], files["vlp_model"], files["held_out"]]
    inputs.extend(NAV / f"exp1_{i}_high_acc.csv" for i in e.FIT)
    save(tmp / "replay_provenance.json", {
        "variant": variant, "random_seed": seed, "refit_seed": SEED,
        "run": 10, "initialization_row": 0, "evaluation_rows_inclusive": [21, 319],
        "samples": len(ix), "random_replicates_per_level": 30, "calibration_runs": list(range(1, 9)),
        "input_sha256": {str(p.relative_to(ROOT)): digest(p) for p in inputs},
        "results_sha256": digest(tmp / "rss_results.csv"),
        "tensorflow": tf.__version__, "numpy": np.__version__})
    for name in ("rss_random_summary.csv", "followup_rss.tex", "replay_provenance.json", "rss_results.csv"):
        (tmp / name).replace(OUT / name)
    print(OUT / "rss_results.csv", "\n", table.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("historical", help="Regenerate the aligned WP4 sweep and figures")
    commands.add_parser("audit", help="Check the 2026 secondary baseline without saving predictions")
    commands.add_parser("replay", help="Replay a completed seed-42 refit").add_argument(
        "variant", choices=LABELS)
    args = parser.parse_args()
    if args.command == "replay":
        fit = completed_fit(args.variant)
    OUT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUT) as tmp:
        configure(tmp)
        if args.command == "historical":
            historical()
        elif args.command == "audit":
            replay("incremental", BASE / "fits/incremental.keras", Path(tmp), audit=True)
        else:
            replay(args.variant, fit, Path(tmp))


if __name__ == "__main__":
    main()
