"""Replay the archived CNC predictor and print the signed-offset audit."""
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from keras.models import load_model

ROOT = Path(__file__).resolve().parents[2]
WP3 = (
    ROOT.parent / "Sensors-103366-2026-revision-1"
    / "revision_round_1/analysis/outputs/WP3_fingerprint_models"
)
sys.path.insert(0, str(ROOT))
from robot_vlp.data_collection.communication import process_cnc, process_vlp

RSS = ["L1", "L2", "L3", "L4"]
CNC_XY = ["cnc_x", "cnc_y"]
NAV_VLP = ["vlp_x_hist", "vlp_y_hist"]
NAV_VIVE = ["x_hist", "y_hist"]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def predict_mm(frame, scaler, model):
    scaled = scaler.transform(frame[RSS])
    return np.asarray(model(scaled, training=False), dtype=float)


def read_cnc(path):
    return process_vlp(process_cnc(pd.read_csv(path, sep="|")))


def vector(values):
    return "(" + ", ".join(f"{value:+.4f}" for value in values) + ")"


def summarize(label, cnc_xy, residual, nav_mean):
    if not (np.isfinite(cnc_xy).all() and np.isfinite(residual).all()):
        raise ValueError(f"Nonfinite coordinates in {label}")
    mean = residual.mean(axis=0)
    radial = np.linalg.norm(residual, axis=1)
    print(f"\n{label}, {len(residual)} rows, all quantities in mm")
    print(f"  Mean {vector(mean)}, norm {np.linalg.norm(mean):.4f}")
    print(f"  Median {vector(np.median(residual, axis=0))}")
    print(f"  Sample SD {vector(residual.std(axis=0, ddof=1))}")
    print(f"  Radial median {np.median(radial):.4f}")
    print(f"  Mean minus navigation {vector(mean - nav_mean)}")
    print("  x and y thirds by CNC reference (low to high), n, mean signed x/y")
    # Shared bins span the 900 x 1000 mm CNC footprint, including its upper edges.
    bins = np.column_stack([
        np.digitize(cnc_xy[:, 0], [300, 600]),
        np.digitize(cnc_xy[:, 1], [1000 / 3, 2000 / 3]),
    ])
    for y in range(3):
        for x in range(3):
            cell = residual[np.all(bins == (x, y), axis=1)]
            print(f"    {x + 1}, {y + 1}: {len(cell):3d}  {vector(cell.mean(axis=0))}")


def main():
    paths = {}
    model_dir = ROOT / "models/vlp/CNC"
    paths["model_metadata_sha256"] = model_dir / "CNC_vlp_models.pkl"
    raw = ROOT / "data/raw/experiments/CNC"
    paths["training_sha256"] = raw / "cnc_fingerprint_01.csv"
    paths["validation_sha256"] = raw / "cnc_fingerprint_02.csv"
    provenance = json.loads((WP3 / "provenance.json").read_text())
    assert sha256(paths["model_metadata_sha256"]) == provenance["model_metadata_sha256"]
    # The local archive is trusted and its scaler metadata matches WP3.
    entry = pickle.loads(paths["model_metadata_sha256"].read_bytes())["high_acc"]
    scaler = entry["scaler"]
    paths["model_sha256"] = model_dir / entry["model_path"]
    for key, path in paths.items():
        digest = sha256(path)
        assert digest == provenance[key], f"WP3 hash mismatch for {path}"
        print(f"{path.relative_to(ROOT)}  {digest}")
    assert list(scaler.feature_names_in_) == RSS
    model = load_model(paths["model_sha256"], compile=False)

    training = read_cnc(paths["training_sha256"])
    validation = read_cnc(paths["validation_sha256"])
    assert (len(training), len(validation)) == (1517, 528)
    assert scaler.n_samples_seen_ == len(training)
    np.testing.assert_allclose(training[RSS].mean(), scaler.mean_, rtol=0, atol=1e-10)
    np.testing.assert_allclose(training[RSS].std(ddof=0), scaler.scale_, rtol=0, atol=1e-10)
    train_xy = training[CNC_XY].to_numpy()
    valid_xy = validation[CNC_XY].to_numpy()
    overlap = len(set(map(tuple, train_xy)) & set(map(tuple, valid_xy)))
    assert overlap == 0
    print(f"Scaler fit moments match training RSS. Exact shared CNC locations: {overlap}")

    valid_residual = predict_mm(validation, scaler, model) - valid_xy
    train_residual = predict_mm(training, scaler, model) - train_xy
    wp3_trace = pd.read_csv(WP3 / "validation_error_traces.csv")
    np.testing.assert_array_equal(wp3_trace["sample_index"], np.arange(len(validation)))
    wp3_radial_mm = wp3_trace["Feedforward network"].to_numpy() * 1000
    wp3_difference = np.linalg.norm(valid_residual, axis=1) - wp3_radial_mm
    np.testing.assert_allclose(wp3_difference, 0, atol=0.001)
    print(f"Max WP3 radial trace difference: {np.max(np.abs(wp3_difference)):.6f} mm")

    nav_dir = ROOT / "data/interim/exp_vive_navigated_paths"
    nav_fit_residuals = []
    max_nav_difference_mm = 0.0
    nav_rows = 0
    for run in range(10):
        frame = pd.read_csv(
            nav_dir / f"exp1_{run}_high_acc.csv", usecols=RSS + NAV_VLP + NAV_VIVE
        )
        stored_mm = frame[NAV_VLP].to_numpy() * 1000
        difference = predict_mm(frame, scaler, model) - stored_mm
        np.testing.assert_allclose(difference, 0, atol=0.001)
        max_nav_difference_mm = max(max_nav_difference_mm, np.max(np.abs(difference)))
        nav_rows += len(frame)
        if run < 8:
            nav_fit_residuals.append(stored_mm - frame[NAV_VIVE].to_numpy() * 1000)
    nav_fit = np.concatenate(nav_fit_residuals)
    nav_mean = nav_fit.mean(axis=0)
    np.testing.assert_allclose(nav_mean, [-16.17, -25.06], atol=0.005, rtol=0)
    print(f"Navigation predictor replay, {nav_rows} rows across 10 runs")
    print(f"  Max absolute coordinate difference: {max_nav_difference_mm:.6f} mm")
    print(f"  VLP minus Vive centre, runs 1–8, {len(nav_fit)} rows: {vector(nav_mean)} mm")
    print(f"  Norm: {np.linalg.norm(nav_mean):.4f} mm")

    summarize("Independent CNC survey (validation)", valid_xy, valid_residual, nav_mean)
    summarize("CNC training survey (in sample)", train_xy, train_residual, nav_mean)


if __name__ == "__main__":
    main()
