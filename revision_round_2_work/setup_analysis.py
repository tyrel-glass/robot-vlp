import os
import sys
from pathlib import Path
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import tensorflow as tf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ROUND1 = ROOT.parent / "Sensors-103366-2026-revision-1/revision_round_1/analysis"
PUBLIC = ROOT.parent / "paper2-vlp-navigation"
sys.path[:0] = [str(ROUND1), str(ROOT)]
import revised_main_concerns as r
import reviewer_revision_work_packages as wp

OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
runs = r.load_navigation_runs(ROOT)
live = {f"{path} / {controller}": r.live_frame(ROOT / "notebooks/exploratory" / file)
        for path, controllers in r.LIVE_FILES.items() for controller, file in controllers.items()}
truth = ["x_hist", "y_hist", "heading_hist_rad"]
enc = ["encoder_x_hist", "encoder_y_hist", "encoder_heading_hist_rad"]
vlp = ["vlp_x_hist", "vlp_y_hist"]
models = HERE / "models"
models.mkdir(exist_ok=True)

def initialized(f):
    return r.reintegrate_encoder_pose(f, f.loc[0, truth].to_numpy(float))

def arrays(f, variant):
    x = r.make_rnn_windows(f)
    if variant == "incremental":
        x[:, :, 5:] = 0
        d = np.nan_to_num(f.encoder_location_change.to_numpy())
        x[:, :, 6] = np.lib.stride_tricks.sliding_window_view(d, 20)
    if variant == "no_vlp_heading":
        x[:, :, 2:4] = 0
    if variant == "vlp_only":
        x[:, :, 4:] = 0
    y = f[truth].to_numpy()[19:]
    good = np.isfinite(y).all(axis=1)
    return x[good], y[good], f.index[19:][good]

def trained(ids, val, variant, label, dataset=None):
    path = models / (label + ".keras")
    if path.exists():
        return tf.keras.models.load_model(path, compile=False)
    assert val not in ids
    dataset = runs if dataset is None else dataset
    tf.keras.utils.set_random_seed(2026)
    x, y = map(np.concatenate, zip(*(arrays(initialized(dataset[i]), variant)[:2] for i in ids)))
    xv, yv, _ = arrays(initialized(dataset[val]), variant)
    def targets(y):
        return y[:, :2], np.column_stack([np.sin(y[:, 2]), np.cos(y[:, 2])])
    inp = tf.keras.Input((20, 8))
    norm = tf.keras.layers.Normalization()
    norm.adapt(x)
    z = tf.keras.layers.LSTM(32, return_sequences=True, recurrent_dropout=.025)(norm(inp))
    z = tf.keras.layers.LayerNormalization()(z)
    z = tf.keras.layers.LSTM(8, dropout=.01, recurrent_dropout=.05)(z)
    model = tf.keras.Model(inp, [tf.keras.layers.Dense(2)(z), tf.keras.layers.Dense(2, activation="tanh")(z)])
    model.compile(tf.keras.optimizers.Nadam(.0033727437257766724), loss=["mse", "mse"])
    h = model.fit(x, targets(y), validation_data=(xv, targets(yv)), epochs=40,
                  batch_size=128, verbose=0, callbacks=[tf.keras.callbacks.EarlyStopping(
                      patience=6, restore_best_weights=True)])
    model.save(path)
    pd.DataFrame(h.history).to_csv(OUT / (label + "_history.csv"), index=False)
    print(label, len(h.epoch), min(h.history["val_loss"]), flush=True)
    return model

def training():
    for test in range(10):
        val = (test + 1) % 10
        trained([i for i in range(10) if i not in (test, val)], val, "full", f"fold_{test+1}")
    for variant in ["full", "incremental", "no_vlp_heading", "vlp_only"]:
        trained(list(range(8)), 8, variant, f"ablation_{variant}")

if __name__ == "__main__":
    training()
