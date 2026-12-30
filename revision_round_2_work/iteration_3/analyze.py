"""Reconstruct fold inputs and compare methods on aligned held-out rows."""
import os
os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(__file__), ".mpl"))
from run_fold import HERE, OUT, training, prior

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG = HERE / "figures"
OLD = HERE.parent / "iteration_2" / "results"
ERRORS = ["position_mm", "heading_deg"]
XY_CHANNELS = [prior.r.RNN_FEATURES.index(col) for col in prior.enc[:2]]


def statistics(frame, keys):
    return frame.groupby(keys, sort=False)[ERRORS].agg(
        ["size", "median", ("p90", lambda x: x.quantile(.9))]
    ).pipe(lambda t: t.set_axis(["_".join(c) for c in t.columns], axis=1)).reset_index()


def evaluate(require_complete):
    old_drift = pd.read_csv(OLD / "fold_drift.csv")
    short = pd.read_csv(OLD / "folds_trace.csv").query("method == 'LSTM'").copy()
    short["method"] = "LSTM short budget"
    traces, support, windows, offsets, manifests, budgets = [], [], [], [], [], []
    for test in range(10):
        fold = test + 1
        stop = (test + 1) % 10
        fit = [i for i in range(10) if i not in (test, stop)]
        coef = prior.calibrate([prior.runs[i] for i in fit])
        prepared = {i: prior.apply(prior.runs[i], coef) for i in fit + [test]}
        frames = {i: prior.initialized(f) for i, f in prepared.items()}
        manifests.append(dict(fold=fold, stopping_run=stop+1, fit_runs=",".join(str(i+1) for i in fit),
                              meters_per_count=coef[0], negative_fit=coef[1][0].tolist(),
                              positive_fit=coef[1][1].tolist(), start_index=0, first_scored_index=19))
        pooled = np.concatenate([z for _, z in prior.residual_data(fit)])
        held = prior.residual_data([test])[0][1]
        offset = pooled.mean(0)
        offsets.append(dict(fold=fold, fit_n=len(pooled), held_n=len(held),
                            fit_x_mm=1000*offset[0], fit_y_mm=1000*offset[1],
                            held_x_mm=1000*held[:,0].mean(), held_y_mm=1000*held[:,1].mean()))
        bounds = np.concatenate([training.arrays(frames[i], "full")[0][:, :, XY_CHANNELS] for i in fit])
        lo, hi = bounds.min(axis=(0,1)), bounds.max(axis=(0,1))
        distributions = []
        for i, f in frames.items():
            _, _, rows = training.arrays(f, "full")
            xy = f.loc[rows, prior.enc[:2]].to_numpy()
            drift = 1000*np.linalg.norm(xy-f.loc[rows, prior.truth[:2]].to_numpy(), axis=1)
            distributions.append(pd.DataFrame(dict(fold=fold, run=i+1, index=rows,
                partition="test" if i == test else "fit", drift_mm=drift)))
        distribution = pd.concat(distributions, ignore_index=True)
        support.append(distribution)
        fit_drift = distribution.loc[distribution.partition.eq("fit"), "drift_mm"]
        endpoint = distribution[distribution.partition.eq("test")].copy()
        p90, maximum = fit_drift.quantile(.9), fit_drift.max()
        endpoint["fit_p90_mm"], endpoint["fit_max_mm"] = p90, maximum
        endpoint["above_fit_p90"] = endpoint.drift_mm.gt(p90)
        endpoint["above_fit_max"] = endpoint.drift_mm.gt(maximum)
        f = frames[test]
        x, _, rows = training.arrays(f, "full")
        outside = (x[:, :, XY_CHANNELS] < lo) | (x[:, :, XY_CHANNELS] > hi)
        endpoint["outside_xy"] = outside.any(axis=(1,2))
        endpoint["outside_x"], endpoint["outside_y"] = outside.any(axis=1).T
        for axis, low, high in zip("xy", lo, hi):
            endpoint[f"fit_{axis}_min_m"], endpoint[f"fit_{axis}_max_m"] = low, high
        windows.append(endpoint)
        q, R = prior.r.estimate_covariances([prepared[i] for i in fit])
        x0, y0, heading0 = f.loc[0, prior.truth].to_numpy(float)
        manifests[-1].update(start_x_m=x0, start_y_m=y0, start_heading_rad=heading0,
            q_straight=q["straight"].tolist(), q_turn=q["turn"].tolist(),
            r_position=R["position_only"].tolist())
        for method, frame in [("Position EKF", f),
                              ("Calibrated position EKF", prior.fixes(f, offset))]:
            pose = prior.kalman(frame, prior.r.POSITION_EKF, q, R)[rows]
            traces.append(prior.record(f, pose, rows, fold, method))
        for variant in ("full", "incremental"):
            label = f"loro_b32_e222_fold_{fold:02d}_{variant}"
            path = OUT / f"{label}_trace.csv"
            if not path.exists():
                if require_complete:
                    raise FileNotFoundError(path)
                continue
            trace = pd.read_csv(path)
            assert np.array_equal(trace["index"], rows)
            assert trace.run.eq(fold).all()
            assert trace.method.eq(f"LSTM {variant}").all()
            assert np.isfinite(trace[ERRORS]).all().all()
            traces.append(trace)
            history = pd.read_csv(OUT / f"{label}_history.csv")
            assert np.isfinite(history.val_loss).all()
            best = history.val_loss.idxmin()+1
            assert len(history) == min(best+15, 222)
            assert (HERE / "models" / f"{label}.keras").is_file()
            budgets.append(dict(fold=fold, variant=variant, best_epoch=best, stopped_epoch=len(history),
                                cap_hit=len(history)==222, best_val_loss=history.val_loss.min(),
                                seed=2026, batch=32, patience=15, cap=222))
    drift = pd.concat(support, ignore_index=True)
    keys = ["fold", "run", "index", "partition"]
    check = drift.merge(old_drift, on=keys, validate="one_to_one")
    assert len(check)==len(drift)==len(old_drift)
    assert np.allclose(check.drift_mm_x, check.drift_mm_y, atol=1e-8, rtol=0)
    excursion = pd.concat(windows, ignore_index=True)
    assert (len(excursion), excursion.outside_xy.sum(), excursion.above_fit_max.sum()) == (12996,1442,19)
    counts = excursion.groupby("fold").agg(
        held_n=("index","size"), above_fit_p90=("above_fit_p90","sum"),
        above_fit_max=("above_fit_max","sum"), outside_xy=("outside_xy","sum"),
        outside_x=("outside_x","sum"), outside_y=("outside_y","sum"),
        fit_p90_mm=("fit_p90_mm","first"), fit_max_mm=("fit_max_mm","first")).reset_index()
    trace = pd.concat(traces+[short], ignore_index=True)
    joined = trace.merge(excursion, on=["run","index"], validate="many_to_one")
    assert len(joined)==len(trace)
    assert not trace.duplicated(["run","method","index"]).any()
    for _, group in joined.groupby("method"):
        covered = group.run.unique()
        assert len(group)==excursion.run.isin(covered).sum()
    budget = pd.DataFrame(budgets, columns=["fold","variant","best_epoch","stopped_epoch",
                                          "cap_hit","best_val_loss","seed","batch","patience","cap"])
    by_run = statistics(trace, ["run","method"])
    equal = by_run.groupby("method").agg(
        folds=("run","size"), **{c:(c,"mean") for c in by_run if c.endswith(("_median","_p90"))}
    ).reset_index()
    for name, frame in dict(fold_manifest=pd.DataFrame(manifests), fold_offsets=pd.DataFrame(offsets),
        fit_budget=budget, fold_drift=drift, held_windows=excursion, held_counts=counts,
        loro_trace=trace, loro_by_run=by_run, loro_equal_weight=equal,
        range_errors=statistics(joined, ["run","method","outside_xy"]),
        drift_errors=statistics(joined.assign(drift_band=np.select(
            [joined.above_fit_max, joined.above_fit_p90], ["Above fit max","Above fit P90"],
            default="Through fit P90")), ["run","method","drift_band"])).items():
        frame.to_csv(OUT / f"{name}.csv", index=False)
    prior_ekf = pd.read_csv(OLD / "folds_trace.csv").query("method != 'LSTM'")
    paired = trace.merge(prior_ekf, on=["run","index","method"], validate="one_to_one")
    assert len(paired) == 2*len(excursion)
    for metric in ERRORS:
        assert np.allclose(paired[metric+"_x"], paired[metric+"_y"], atol=1e-8, rtol=0)
    late = excursion[excursion.fold.eq(4) & excursion.above_fit_p90]
    assert np.array_equal(late["index"], np.arange(477,1742))
    plot(drift, joined, counts)
    plot_range(joined)



def plot(drift, joined, counts):
    colors = {"LSTM full":"#1269a1", "LSTM incremental":"#bf521b", "Position EKF":"#706d70",
              "Calibrated position EKF":"#21836b", "LSTM short budget":"#8159a9"}
    for folds in (range(1,6), range(6,11)):
        fig, axes = plt.subplots(3, 5, figsize=(17,8), sharex="col", layout="constrained")
        for col, fold in enumerate(folds):
            support = drift[drift.fold.eq(fold)]
            data = joined[joined.fold.eq(fold)]
            row = counts.set_index("fold").loc[fold]
            ax = axes[0,col]
            bins = np.linspace(0, support.drift_mm.max()+1, 31)
            for part, g in support.groupby("partition"):
                ax.hist(g.drift_mm, bins=bins, weights=np.full(len(g), 1/len(g)),
                        histtype="step", label=f"{part} n={len(g):,}")
            ax.legend(fontsize=7)
            ax.set_title(f"Fold {fold} · {row.outside_xy:.0f}/{row.held_n:.0f} outside x/y\n"
                         f"{row.above_fit_p90:.0f} above P90 · {row.above_fit_max:.0f} above max", fontsize=9)
            for a, metric in zip(axes[1:,col], ERRORS):
                for method, g in data.groupby("method"):
                    a.scatter(g.drift_mm, g[metric], s=3, alpha=.22, linewidths=0,
                              color=colors[method], rasterized=True)
                a.set_yscale("symlog", linthresh=1)
                a.grid(alpha=.16)
            for a in axes[:,col]:
                a.axvline(row.fit_p90_mm, color="k", linestyle="--", lw=.8)
                a.axvline(row.fit_max_mm, color="k", linestyle=":", lw=.8)
            axes[-1,col].set_xlabel("Endpoint encoder drift (mm)")
        axes[0,0].set_ylabel("Fraction per bin")
        axes[1,0].set_ylabel("Position error (mm)")
        axes[2,0].set_ylabel("Heading error (°)")
        from matplotlib.lines import Line2D
        present = set(joined[joined.fold.isin(folds)].method)
        handles = [Line2D([], [], marker="o", linestyle="", color=c, label=m)
                   for m,c in colors.items() if m in present]
        handles.extend(Line2D([], [], color="k", linestyle=line, label=label)
                       for line,label in [("--","Fit P90"), (":","Fit maximum")])
        fig.legend(handles=handles, loc="outside lower center", ncol=7, fontsize=8)
        fig.suptitle("Held-out errors and fit/test drift distributions")
        for suffix in ["png","pdf"]:
            fig.savefig(FIG / f"held_drift_{folds.start}_{folds.stop-1}.{suffix}", dpi=180)
        plt.close(fig)


def plot_range(joined):
    methods = ["LSTM short budget", "LSTM full", "LSTM incremental", "Calibrated position EKF"]
    fig, axes = plt.subplots(2, 2, figsize=(11,7), layout="constrained")
    for col, fold in enumerate([2,4]):
        data = joined[joined.fold.eq(fold)]
        for ax, metric in zip(axes[:,col], ERRORS):
            for i, method in enumerate(methods):
                group = data[data.method.eq(method)]
                for outside, color, shift in [(False,"#1269a1",-.14), (True,"#bf521b",.14)]:
                    values = group.loc[group.outside_xy.eq(outside), metric]
                    if values.empty:
                        continue
                    median, p90 = values.quantile([.5,.9])
                    ax.vlines(i+shift, median, p90, color=color, lw=2)
                    ax.scatter(i+shift, median, color=color, s=35, zorder=2)
            ax.set_xticks(range(len(methods)), ["Short LSTM","Full LSTM","Incremental LSTM","Calibrated EKF"])
            ax.grid(axis="y", alpha=.2)
            ax.set_ylabel("Position error (mm)" if metric=="position_mm" else "Heading error (°)")
        counts = data.drop_duplicates("index").outside_xy.value_counts()
        axes[0,col].set_title(f"Fold {fold} · {counts[False]:,} inside / {counts[True]:,} outside")
    from matplotlib.lines import Line2D
    fig.legend(handles=[
        Line2D([], [], marker="o", color=color, label=label)
        for color,label in [("#1269a1","Inside fit extrema"),("#bf521b","Outside fit extrema")]
    ], loc="outside lower center", ncol=2)
    fig.suptitle("Held-out error by 20-row encoder coordinate range · dots mark medians, lines reach P90")
    for suffix in ["png","pdf"]:
        fig.savefig(FIG / f"held_input_range.{suffix}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    FIG.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    evaluate(not args.allow_incomplete)
