"""Seed-42 fingerprint sensitivity on CNC and Vive-guided run 10.

Run 'train' once, 'verify' to rescore saved fits, or 'replay incremental'
after the corresponding seed-42 navigation checkpoint has completed.
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "iteration_4_followup"
OUT = HERE / "grid42"
MODELS = OUT / "models"
SEED = 42
GRIDS = {25: 1213, 50: 319, 100: 88}
RSS = ["L1", "L2", "L3", "L4"]
XY = ["cnc_x", "cnc_y"]
VARIANTS = {"incremental": "Incremental LSTM", "full": "Full LSTM",
            "no_vlp_heading": "No-course LSTM", "vlp_only": "VLP-only LSTM"}

sys.dont_write_bytecode = True
for key in ("TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS", "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
MODELS.mkdir(parents=True, exist_ok=True)
os.environ.update(MPLCONFIGDIR=str(OUT / ".mpl"), MPLBACKEND="Agg", XDG_CACHE_HOME=str(OUT / ".cache"),
                  TF_DETERMINISTIC_OPS="1", CUDA_VISIBLE_DEVICES="-1")

# Use only the read-only baseline's spatial fit and analysis helpers. Its
# imports call mkdir(exist_ok=True), so require those old directories up front.
for parent in (HERE.parent, HERE.parent / "iteration_2"):
    for folder in ("models", "results"):
        if not (parent / folder).is_dir():
            raise FileNotFoundError(parent / folder)
sys.path.insert(0, str(BASE))
from secondary import e, np, pd, r, spatial_fit, tf
from keras.src.trainers.data_adapters.array_data_adapter import ArrayDataAdapter
from sklearn.preprocessing import StandardScaler

tf.config.set_visible_devices([], "GPU")
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.config.experimental.enable_op_determinism()
tf.keras.utils.set_random_seed(SEED)


def batches(x, y=None, shuffle=False):
    # Keep Keras 3.6's original array shuffling while limiting its tf.data pool.
    adapter = ArrayDataAdapter(x, y, batch_size=32, shuffle=shuffle)
    # The adapter's flat_map obscures the finite batch count from Model.fit.
    ds = adapter.get_tf_dataset().apply(tf.data.experimental.assert_cardinality(adapter.num_batches))
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    options.threading.max_intra_op_parallelism = 1
    options.autotune.enabled = False
    return ds.with_options(options)


def survey():
    train, test = e.wp._load_cnc_frames(e.ROOT)
    locations = pd.MultiIndex.from_frame(train[XY])
    test = test.loc[~pd.MultiIndex.from_frame(test[XY]).isin(locations)].copy()
    assert locations.is_unique and len(train) == 1517
    assert len(test) == 528 and not test.duplicated(XY).any()
    coords = (train[XY] - train[XY].min()).to_numpy()
    blocks = np.floor(coords / 200)
    hold = (blocks[:, 0] + 2 * blocks[:, 1]) % 5 == 0
    assert hold.sum() == 304
    masks = {}
    previous = ~hold
    for spacing, expected in GRIDS.items():
        mask = np.isclose(coords % spacing, 0).all(axis=1) & ~hold
        assert mask.sum() == expected and not (mask & ~previous).any()
        masks[spacing] = previous = mask
    return train, test, hold, masks


def fit_grid(archive, spacing, fit, stop):
    tf.keras.utils.set_random_seed(SEED)
    scaler = StandardScaler().fit(fit[RSS])
    model = tf.keras.models.clone_model(archive)
    model.compile(tf.keras.optimizers.Adam(.01), loss="mse")
    early = tf.keras.callbacks.EarlyStopping(patience=30, restore_best_weights=True)
    history = model.fit(
        batches(scaler.transform(fit[RSS]), fit[XY], shuffle=True),
        validation_data=batches(scaler.transform(stop[RSS]), stop[XY]),
        epochs=600, verbose=0, shuffle=False,
        callbacks=[tf.keras.callbacks.LearningRateScheduler(lambda epoch: .01 * .995**epoch), early])
    assert int(model.optimizer.iterations.numpy()) == len(history.epoch) * ((len(fit) + 31) // 32)
    model.set_weights(early.best_weights)
    model.save(MODELS / f"fingerprint_{spacing}.keras")
    pd.DataFrame(history.history).to_csv(OUT / f"grid_{spacing}_history.csv", index=False)
    pd.DataFrame(dict(feature=RSS, mean=scaler.mean_, scale=scaler.scale_)).to_csv(
        OUT / f"grid_{spacing}_scaler.csv", index=False)
    print(f"{spacing} mm: {len(history.epoch)} epochs, best {early.best_epoch + 1}", flush=True)


def load_grid(spacing):
    model = tf.keras.models.load_model(MODELS / f"fingerprint_{spacing}.keras", compile=False)
    scale = pd.read_csv(OUT / f"grid_{spacing}_scaler.csv", float_precision="round_trip")
    assert scale.feature.tolist() == RSS and (scale.scale > 0).all()
    return model, scale


def standardize(frame, scale):
    return (frame[RSS].to_numpy() - scale["mean"].to_numpy()) / scale.scale.to_numpy()


def check_fit(spacing, model, scale, fit, stop):
    expected = StandardScaler().fit(fit[RSS])
    np.testing.assert_array_equal(scale["mean"], expected.mean_)
    np.testing.assert_array_equal(scale.scale, expected.scale_)
    history = pd.read_csv(OUT / f"grid_{spacing}_history.csv")
    best = int(history.val_loss.idxmin()) + 1
    assert np.isfinite(history).all().all() and 1 <= len(history) <= 600
    assert len(history) == 600 or len(history) - best == 30
    np.testing.assert_allclose(history.learning_rate, .01 * .995**np.arange(len(history)), rtol=1e-6)
    model.compile(loss="mse")
    loss = model.evaluate(batches(standardize(stop, scale), stop[XY]), verbose=0)
    np.testing.assert_allclose(loss, history.val_loss.min(), rtol=2e-5)
    return dict(seed=SEED, spacing_mm=spacing, training_rows=len(fit), stopping_rows=len(stop),
                epochs=len(history), best_epoch=best, best_val_loss=history.val_loss.min(),
                restored_val_loss=loss, model_sha256=r.sha256_file(MODELS / f"fingerprint_{spacing}.keras"),
                scaler_sha256=r.sha256_file(OUT / f"grid_{spacing}_scaler.csv"))


def with_fixes(frame, fixes):
    updated = frame.copy()
    updated[e.vlp] = fixes
    return r.derive_vlp_angles(updated)


def vlp_pose(frame, ix):
    return frame.loc[ix, e.vlp + ["vlp_heading_hist_rad"]].to_numpy()


def primary(train, test, hold, masks, archived_scale, archived):
    """Match sensitivity.grid: 20-row windows, initialized at row 0."""
    path = e.PUBLIC / "models/rnn/rnn.keras"
    frozen = tf.keras.models.load_model(path, compile=False)
    frozen.trainable = False
    frame = e.initialized(e.runs[9])
    ix = np.arange(20, 320)
    checks, cnc, traces = [], [], []
    for spacing in [None, *GRIDS]:
        if spacing is None:
            label = "Archived 25"
            n = len(train)
            def predict(data):
                return e.wp._vlp_predict_m(data[RSS], archived_scale, archived)
        else:
            label = f"Matched {spacing}"
            fit = train.loc[masks[spacing]]
            n = len(fit)
            model, scale = load_grid(spacing)
            checks.append(check_fit(spacing, model, scale, fit, train.loc[hold]))
            def predict(data):
                return model.predict(batches(standardize(data, scale)), verbose=0) / 1000

        errors = 1000 * np.linalg.norm(predict(test) - test[XY].to_numpy() / 1000, axis=1)
        assert np.isfinite(errors).all()
        cnc.append(dict(model=label, spacing_mm=spacing or 25, training_rows=n,
                        validation_rows=len(errors), validation_median_mm=np.median(errors),
                        validation_p90_mm=np.quantile(errors, .9)))
        g = with_fixes(frame, predict(frame))
        x = r.make_rnn_windows(g, 20)
        p, h = frozen.predict(batches(x), verbose=0)
        pose = np.column_stack([p, np.arctan2(h[:, 0], h[:, 1])])
        traces.append(e.record(g, pose[ix - 19], ix, label, "Frozen LSTM"))
        traces.append(e.record(g, vlp_pose(g, ix), ix, label, "VLP"))

    checks = pd.DataFrame(checks).assign(frozen_lstm_sha256=r.sha256_file(path), tf_version=tf.__version__)
    cnc = pd.DataFrame(cnc)
    trace = pd.concat(traces, ignore_index=True)
    # The archived control should reproduce the previous run before comparing seeds.
    baseline = HERE / "baseline/data"
    for data, name, key in [(cnc, "grid_cnc", "model"), (trace, "grid_navigation_trace", "run")]:
        old = pd.read_csv(baseline / f"{name}.csv")
        pd.testing.assert_frame_equal(data[data[key] == "Archived 25"], old[old[key] == "Archived 25"],
                                      rtol=0, atol=.002)
    return checks, cnc, trace


def load_navigation(variant):
    status = HERE / "status" / f"{SEED}_0_{variant}.json"
    job = json.loads(status.read_text()) if status.exists() else {}
    path = HERE / "fits" / f"{variant}.keras"
    if not job.get("complete") or not path.is_file():
        raise SystemExit(f"Seed-{SEED} fit is not yet complete: {path.name}")
    assert (job["seed"], job["fold"], job["variant"]) == (SEED, 0, variant)
    assert HERE / job["model"] == path
    nav = tf.keras.models.load_model(path, compile=False)
    nav.trainable = False
    return nav


def secondary(variant=None):
    """Follow secondary.grid on rows 21–319, holding the runs 1–8 field fixed."""
    nav = load_navigation(variant) if variant else None
    assert list(e.FIT) == list(range(8))
    frame = e.initialized(e.runs[9])
    q, _ = r.estimate_covariances([e.runs[i] for i in e.FIT])
    field, cov = spatial_fit(e.FIT)
    ix = np.arange(21, 320)
    rows = []
    for spacing in GRIDS:
        m, scale = load_grid(spacing)
        fixes = m(standardize(frame, scale), training=False).numpy() / 1000
        g = with_fixes(frame, fixes)
        if variant:
            # Use the exact feature masks used in the new navigation job.
            x, _, indices = e.arrays(g, variant)
            keep = (indices >= 21) & (indices <= 319)
            np.testing.assert_array_equal(indices[keep], ix)
            p, h = nav(x[keep], training=False)
            pose = np.column_stack([p, np.arctan2(h[:, 0], h[:, 1])])
            rows.append(e.record(g, pose, ix, spacing, VARIANTS[variant]))
        rows.append(e.record(g, e.spatial_ekf(g, q, cov, field)[ix], ix, spacing, "Spatial EKF"))
        rows.append(e.record(g, vlp_pose(g, ix), ix, spacing, "VLP"))
    return pd.concat(rows, ignore_index=True)


def summarize(trace, start, groups):
    assert np.isfinite(trace[["position_mm", "heading_deg"]]).all().all()
    assert trace.heading_deg.between(0, 180).all() and (trace.position_mm >= 0).all()
    rows = []
    for (run, method), group in trace.groupby(["run", "method"]):
        np.testing.assert_array_equal(group["index"], np.arange(start, 320))
        row = dict(run=run, method=method)
        for col in ("position_mm", "heading_deg"):
            row[col + "_n"] = len(group)
            row[col + "_median"] = group[col].median()
            row[col + "_p90"] = group[col].quantile(.9)
        rows.append(row)
    assert len(rows) == groups
    return pd.DataFrame(rows)


def result(name, data, verify=False):
    path = OUT / f"{name}.csv"
    if not verify:
        data.to_csv(path, index=False)
    saved = pd.read_csv(path, float_precision="round_trip")
    pd.testing.assert_frame_equal(data, saved, atol=1e-7, rtol=1e-7)
    if not name.endswith("_trace"):
        print(data.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("train")
    commands.add_parser("verify")
    commands.add_parser("replay").add_argument("variant", choices=VARIANTS)
    args = parser.parse_args()
    if args.command == "replay":
        trace = secondary(args.variant)
        controls = trace.loc[trace.method != VARIANTS[args.variant]].reset_index(drop=True)
        result("grid_spatial_trace", controls, verify=True)
        summary = summarize(trace, 21, 9)
        result("grid_replay_trace", trace)
        result("grid_replay_by_run", summary)
        return

    train, test, hold, masks = survey()
    scaler, archived, *_ = e.wp._load_vlp_model(e.ROOT)
    verify = args.command == "verify"
    if not verify:
        for spacing, mask in masks.items():
            fit_grid(archived, spacing, train.loc[mask], train.loc[hold])
    checks, cnc, trace = primary(train, test, hold, masks, scaler, archived)
    spatial = secondary()
    outputs = dict(grid_fit_checks=checks, grid_cnc=cnc, grid_navigation_trace=trace,
                   grid_navigation_by_run=summarize(trace, 20, 8), grid_spatial_trace=spatial,
                   grid_spatial_by_run=summarize(spatial, 21, 6))
    for name, data in outputs.items():
        result(name, data, verify)


if __name__ == "__main__":
    main()
