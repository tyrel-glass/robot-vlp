from pathlib import Path
import pandas as pd
def read(name):
    return pd.read_csv(Path("data")/(name+".csv"))
def rows(name,items):
    Path(name+".tex").write_text("".join(" & ".join(str(v) for v in vals)+r" \\"+"\n" for vals in items))
def pair(r):
    return f"{r.position_mm_median:.2f} / {r.heading_deg_median:.2f}"
def by_method(data,methods):
    table=read(data).set_index(["run","method"])
    for run in sorted(table.index.levels[0]):
        yield [str(run).replace("-controlled","")]+[pair(table.loc[run,m]) for m in methods]
ekfs=["Position EKF","Calibrated position EKF"]
rows("paired",by_method("paired_live_by_run",["Deployed-history LSTM"]+ekfs+["20-row LSTM","Calibrated 20-step estimator"]))
rows("held",by_method("loro_by_run",["LSTM full","LSTM incremental"]+ekfs+["LSTM short budget"]))
rows("ablated",by_method("ablations_by_run",["full","incremental","no_vlp_heading","vlp_only"]))
fits=read("fit_budget").set_index(["fold","variant"])
counts=read("held_counts").set_index("fold")
rows("splits",([r.fold,r.stopping_run,r.fit_runs,counts.loc[r.fold,"held_n"],counts.loc[r.fold,"outside_xy"]]+[str(fits.loc[(r.fold,v),"best_epoch"])+" / "+str(fits.loc[(r.fold,v),"stopped_epoch"]) for v in ("full","incremental")] for r in read("fold_manifest").itertuples()))
cal=read("calibration_provenance")
rows("rms",([k]+[f"{a:.2f}" for t in ("Archived","Transposed") for a in g.set_index("transform").loc[t,["planar_rms_mm","rms_3d_mm"]]] for k,g in cal.groupby("source",sort=False)))
rates=read("motion_recovery_summary")
rows("events",([r.scenario,r.condition,r.method,int(r.recovered_pct/2),f"{r.horizon_position_mm:.2f}",f"{r.horizon_heading_deg:.2f}"] for r in rates.itertuples()))

seed_means = read("seed_by_seed").set_index(["seed", "metric", "comparison"])
rows("seed_means", (
    [seed] + [f"{seed_means.loc[(seed, metric, variant), 'mean']:.2f}"
              for metric in ("position_mm_median", "heading_deg_median")
              for variant in ("full", "incremental")]
    for seed in (2026, 2027, 2028)
))
seed_contrasts = read("seed_uncertainty").set_index(["metric", "comparison"]).loc["position_mm_median"]
contrast_labels = {
    "incremental_minus_full": "Incremental minus full",
    "full_minus_calibrated_ekf": "Full minus corrected EKF",
    "incremental_minus_calibrated_ekf": "Incremental minus corrected EKF",
}
contrast_rows = []
for comparison, label in contrast_labels.items():
    value = seed_contrasts.loc[comparison]
    contrast_rows.append([
        label, f"${value['mean']:+.2f}$",
        f"$[{value.run_bootstrap_low:+.2f}, {value.run_bootstrap_high:+.2f}]$",
        f"$[{value.seed_mean_min:+.2f}, {value.seed_mean_max:+.2f}]$",
        f"{value.seed_mean_sd:.2f}",
    ])
rows("seed_contrasts", contrast_rows)
