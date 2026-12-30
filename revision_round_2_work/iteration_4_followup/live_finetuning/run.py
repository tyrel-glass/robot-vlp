"""Compare fixed-window LSTM head adaptation across recordings and paths."""
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from comparison import e, np, pd, r, tf, scores

SEED = 2026
ARCHIVE = OUT.parents[2] / "models/navigation_neural_nets/rnn.keras"
BASES = {"Archived full": (ARCHIVE, "full"),
         "Incremental refit": (OUT.parent / "fits/incremental.keras", "incremental")}


def folds(names):
    for i, test in enumerate(names):
        stop = names[(i + 1) % len(names)]
        yield "Recording", test, [test], stop
    for i, path in enumerate(sorted({n.split(" / ")[0] for n in names})):
        test = [n for n in names if n.split(" / ")[0] == path]
        candidates = [n for n in names if n not in test]
        yield "Path", path, test, candidates[i]


def pose(outputs):
    position, heading = (np.asarray(o) for o in outputs)
    return np.column_stack([position, np.arctan2(heading[:, 0], heading[:, 1])])


def run(full_tuning=False):
    output = OUT / "full_finetuning" if full_tuning else OUT
    output.mkdir(exist_ok=True)
    names = sorted(e.live)
    frames = {name: e.initialized(raw.iloc[:320].copy()) for name, raw in e.live.items()}
    traces, manifest = [], []
    spatial = pd.read_csv(OUT.parent / "comparison_live_trace.csv").query("method == 'Spatial EKF'")
    for base_name, (checkpoint, variant) in BASES.items():
        base = tf.keras.models.load_model(checkpoint, compile=False)
        backbone = tf.keras.Model(base.inputs, base.layers[-2].input)
        inputs, targets, indices, frozen = {}, {}, {}, {}
        for name, frame in frames.items():
            x, y, idx = e.arrays(frame, variant)
            keep = idx >= 21
            inputs[name] = x[keep] if full_tuning else backbone(x[keep], training=False).numpy()
            y = y[keep]
            targets[name] = [y[:, :2], np.column_stack([np.sin(y[:, 2]), np.cos(y[:, 2])])]
            indices[name] = idx[keep]
            frozen[name] = pose(base(x[keep], training=False))
        for protocol, fold, test, stop in folds(names):
            fit = [name for name in names if name not in test and name != stop]
            tf.keras.utils.set_random_seed(SEED)
            if full_tuning:
                model = tf.keras.models.load_model(checkpoint, compile=False)
                for layer in model.layers:
                    layer.trainable = True
                assert sum(np.prod(w.shape) for w in model.trainable_weights) == 6660
            else:
                features = tf.keras.Input(shape=inputs[stop].shape[1:])
                heads = [layer.__class__.from_config(layer.get_config()) for layer in base.layers[-2:]]
                model = tf.keras.Model(features, [head(features) for head in heads])
                for original, clone in zip(base.layers[-2:], heads):
                    clone.set_weights(original.get_weights())
            np.testing.assert_allclose(pose(model(inputs[stop], training=False)), frozen[stop], atol=1e-6)
            model.compile(optimizer=tf.keras.optimizers.Adam(3e-3 if full_tuning else 3e-4),
                          loss=["mse", "mse"])
            y_fit = [np.concatenate([targets[n][i] for n in fit]) for i in range(2)]
            history = model.fit(np.concatenate([inputs[n] for n in fit]), tuple(y_fit),
                                validation_data=(inputs[stop], tuple(targets[stop])),
                                epochs=60 if full_tuning else 100, batch_size=64 if full_tuning else 32, verbose=0,
                                callbacks=[tf.keras.callbacks.EarlyStopping(
                                    patience=8 if full_tuning else 12, restore_best_weights=True)])
            manifest.append(dict(base=base_name, protocol=protocol, fold=fold, test="; ".join(test),
                                 stopping=stop, fit="; ".join(fit), epochs=len(history.epoch),
                                 best_epoch=int(np.argmin(history.history["val_loss"])) + 1))
            for name in test:
                predictions = {"Frozen": frozen[name], "Fine-tuned": pose(model(inputs[name], training=False))}
                for method, pred in predictions.items():
                    traces.append(e.record(frames[name], pred, indices[name], name, method).assign(
                        base=base_name, protocol=protocol))
                traces.append(spatial[spatial.run == name].assign(base=base_name, protocol=protocol))
            print(base_name, protocol, fold, manifest[-1]["best_epoch"], flush=True)
    trace = pd.concat(traces, ignore_index=True)
    keys = ["base", "protocol", "run", "index"]
    assert trace.groupby(keys).method.nunique().eq(3).all()
    assert not trace.duplicated(keys + ["method"]).any()
    assert trace.groupby(["base", "protocol", "method", "run"]).size().eq(299).all()
    assert np.isfinite(trace[["position_mm", "heading_deg"]]).all().all()
    trace.to_csv(output / "trace.csv", index=False)
    pd.DataFrame(manifest).to_csv(output / "fold_manifest.csv", index=False)
    tables, differences = [], []
    for (base, protocol), group in trace.groupby(["base", "protocol"]):
        table = scores(group)
        tables.append(table.reset_index().assign(base=base, protocol=protocol))
        for reference in ("Frozen", "Spatial EKF"):
            delta = table.loc["Fine-tuned"] - table.loc[reference]
            if protocol == "Path":
                delta = delta.groupby(delta.index.str.split(" / ").str[0]).mean()
            draws = np.random.default_rng(SEED).integers(0, len(delta), (10000, len(delta)))
            low, high = np.quantile(delta.to_numpy()[draws].mean(axis=1), [.025, .975], axis=0)
            for j, metric in enumerate(delta.columns):
                differences.append(dict(base=base, protocol=protocol, reference=reference, metric=metric,
                                        mean=delta[metric].mean(), low=low[j], high=high[j],
                                        improved=int((delta[metric] < 0).sum()), clusters=len(delta)))
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(output / "by_run.csv", index=False)
    table.groupby(["base", "protocol", "method"]).mean(numeric_only=True).to_csv(output / "means.csv")
    pd.DataFrame(differences).to_csv(output / "paired_differences.csv", index=False)


if __name__ == "__main__":
    run(full_tuning="--all-layers" in sys.argv)
