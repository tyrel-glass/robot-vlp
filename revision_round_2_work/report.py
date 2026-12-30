from setup_analysis import HERE,OUT
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

def read(name):
    return pd.read_csv(OUT/f"{name}.csv")

def save(name):
    p=HERE/"figures"
    p.mkdir(exist_ok=True)
    plt.tight_layout()
    plt.savefig(p/f"{name}.pdf",bbox_inches="tight")
    plt.savefig(p/f"{name}.png",dpi=180,bbox_inches="tight")
    plt.close()

def report():
    def markdown(table):
        table=table.reset_index()
        def row(values):
            return "| " + " | ".join(str(v).replace("|", "\\|") for v in values) + " |"
        return "\n".join([row(table.columns),row(["---"]*len(table.columns)),
                          *(row(v) for v in table.itertuples(index=False,name=None))])
    tables=[]
    def section(title,table):
        tables.append("## "+title+"\n\n"+markdown(table.round(4))+"\n")
    live=read("paired_live_by_run")
    cols=["position_mm_median","heading_deg_median","position_mm_p90","heading_deg_p90"]
    section("Paired replay, mean of nine per-run statistics",live.groupby("method")[cols].mean())
    section("Host replay timing, median across runs",read("replay_timing").groupby("method")[["ms_per_sample"]].median())
    pair=read("paired_bootstrap")
    section("Archived LSTM minus comparator, run bootstrap",pair.set_index(["metric","comparator"]))
    for key,name in [("position_mm_median","Position (mm)"),("heading_deg_median","Heading (°)")]:
        g=pair[pair.metric==key]
        plt.errorbar(g.mean_paired_difference,g.comparator,
          xerr=[g.mean_paired_difference-g.low,g.high-g.mean_paired_difference],fmt="o")
        plt.axvline(0,color="black",lw=.8)
        plt.xlabel(f"Mean paired median difference, LSTM − comparator\n{name} with 95% run bootstrap interval")
        save("paired_"+key)
    section("Reference-frame sensitivity, fixed predictions",read("reference_sensitivity_by_run").set_index(["run","method"])[cols])
    cal=read("calibration")
    section("Tracker geometry and calibration",cal.set_index("run"))
    section("Encoder step calibration",pd.concat([read("step_calibration_8"),read("step_calibration_9")]).set_index("runs"))
    fig,ax=plt.subplots(1,2,figsize=(8,3))
    ax[0].plot(cal.run,cal.offset_mm,"o-")
    ax[0].axhline(70,color="gray",ls="--")
    ax[0].set_ylabel("Estimated forward offset (mm)")
    ax[1].plot(cal.run,cal.center_change_median_mm,"o-")
    ax[1].set_ylabel("Median centre shift (mm)")
    for a in ax: a.set_xlabel("Navigation run")
    save("calibration")
    reco=read("recovery_by_event")
    reco["within_50_pct"]=100*reco.recovered.astype(float)
    section("Recovery and unconditional event errors",reco.groupby(["scenario","method","condition"]).agg(
      events=("event","size"),recovery_percent=("within_50_pct","mean"),
      horizon_position_mm=("horizon_position_mm","median"),horizon_heading_deg=("horizon_heading_deg","median"),
      event_median_position_mm=("median_position_mm","median"),
      event_median_heading_deg=("median_heading_deg","median")))
    fig,axes=plt.subplots(1,3,figsize=(11,3.3),sharey=True)
    for ax,(scenario,g) in zip(axes,reco.groupby("scenario")):
        for (model,kind),z in g.groupby(["method","condition"]):
            off=z.first_step.fillna(np.inf).to_numpy()
            k=np.arange(50)
            ax.step(k,(off[:,None]<=k).mean(0),where="post",label=f"{model}, {kind}",ls="-" if kind=="Capture" else "--")
        ax.set(title=scenario,xlabel="Samples after event boundary",ylim=(0,1))
    axes[0].set_ylabel("Fraction meeting recovery criterion")
    axes[-1].legend(fontsize=6)
    save("recovery")
    trace=read("recovery_trace")
    fig,axes=plt.subplots(2,1,figsize=(6.5,5),sharex=True)
    for (method,condition),g in trace.groupby(["method","condition"]):
        for ax,col in zip(axes,["position_mm","heading_deg"]):
            b=g.groupby("step")[col]
            ax.plot(b.median(),label=f"{method}, {condition}",ls="-" if condition=="Capture" else "--")
    axes[0].set_ylabel("Median position error (mm)")
    axes[1].set_ylabel("Median heading error (°)")
    axes[1].set_xlabel("Samples after event boundary")
    axes[0].legend(fontsize=7)
    save("all_event_errors")
    section("CNC density",read("grid_cnc").set_index("model"))
    grid=read("grid_navigation_by_run")
    section("Navigation density, frozen fusion",grid.set_index(["run","method"])[cols])
    for name,g in grid[~grid.run.str.startswith("Archived")].groupby("method"):
        g=g.sort_values("run",key=lambda x:x.str.split().str[-1].astype(int))
        plt.plot(g.run.str.split().str[-1].astype(int),g.position_mm_median,"o-",label=name)
    plt.xlabel("Grid spacing (mm)"); plt.ylabel("Dataset 10 median position error (mm)")
    plt.legend(); save("grid_density")
    section("Prefix invariance checks",read("causality_checks").set_index("method"))
    complete=(OUT/"loro_by_run.csv").exists() and (OUT/"ablations_by_run.csv").exists() and (OUT/"isolated_fold_manifest.csv").exists() and len(read("isolated_fold_manifest"))==10
    if complete:
        folds=read("loro_by_run")
        if (OUT/"loro_isolated_by_run.csv").exists():
            isolate=read("loro_isolated_by_run")
            section(f"Fold-local encoder recalibration, {isolate.run.nunique()} folds",isolate.set_index(["run","method"])[cols])
        section("Leave-one-run-out, archived encoder coefficients",folds.set_index(["run","method"])[cols])
        if (OUT/"loro_isolated_by_run.csv").exists() and isolate.run.nunique()==10:
            folds=isolate
        section("LORO, mean of per-run statistics",folds.groupby("method")[cols].mean())
        for name,g in folds.groupby("method"):
            plt.plot(g.run,g.position_mm_median,"o-",label=name)
        plt.xlabel("Held-out run"); plt.ylabel("Median position error (mm)"); plt.legend(); save("loro")
        ablations=read("ablations_by_run")
        section("Ablation, mean of nine per-run statistics",ablations.groupby("method")[cols].mean())
        rng=np.random.default_rng(2026)
        paired=[]
        for metric in cols:
            wide=ablations.pivot(index="run",columns="method",values=metric)
            for variant in wide.columns.drop("full"):
                d=(wide[variant]-wide["full"]).to_numpy()
                lo,hi=np.quantile(rng.choice(d,(10000,len(d)),replace=True).mean(axis=1),[.025,.975])
                paired.append(dict(metric=metric,variant=variant,mean_difference=d.mean(),low=lo,high=hi))
        comparison=pd.DataFrame(paired)
        comparison.to_csv(OUT/"ablations_paired.csv",index=False)
        section("Ablation minus matched full-input control, run bootstrap",comparison.set_index(["metric","variant"]))
        a=read("ablations_trace")
        p90=float(read("training_drift").encoder_drift_mm.quantile(.90))
        a["drift_band"]=np.where(a.encoder_drift_mm>p90,"Above training P90","At/below training P90")
        section(f"Drift stratification, training P90 = {p90:.2f} mm",a.groupby(["method","drift_band"]).agg(
          samples=("index","size"),position_mm=("position_mm","median"),heading_deg=("heading_deg","median")))
        fig,axes=plt.subplots(1,2,figsize=(8,3.5))
        for name,g in a.groupby("method"):
            g=g.copy()
            g["drift_bin"]=pd.cut(g.encoder_drift_mm,np.r_[np.arange(0,301,50),np.inf])
            b=g.groupby("drift_bin",observed=True)
            for ax,col in zip(axes,["position_mm","heading_deg"]):
                ax.plot(b.encoder_drift_mm.median(),b[col].median(),"o-",label=name)
        for ax,col in zip(axes,["Position (mm)","Heading (°)"]):
            ax.axvline(p90,color="gray",ls="--"); ax.set(xlabel="Encoder position drift (mm)",ylabel=f"Median error, {col}")
        axes[1].legend(fontsize=7); save("ablation_drift")
    histories=[]
    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    for pattern,ax in zip(["*fold_*_history.csv","ablation_*_history.csv"],axes):
        for file in sorted(OUT.glob(pattern)):
            h=pd.read_csv(file); label=file.stem.removesuffix("_history")
            histories.append(dict(model=label,epochs=len(h),hit_cap=len(h)==40,
                                  best_epoch=h.val_loss.idxmin()+1,best_validation_loss=h.val_loss.min()))
            ax.plot(np.arange(1,len(h)+1),h.val_loss,label=label)
        ax.set(xlabel="Epoch",ylabel="Validation loss",yscale="log")
        ax.legend(fontsize=6)
    save("learning_curves")
    pd.DataFrame(histories).to_csv(OUT/"fit_budget.csv",index=False)
    section("Budget and learning curves",pd.DataFrame(histories).set_index("model"))
    (HERE/"analysis_assessment.md").write_text("""# Round 2 computational assessment

## Scope and interpretation

- The archived LSTM was replayed on the same nine recorded trajectories as the comparators, using a common Vive pose at sample 0 and samples 20–319 for scoring. Encoder poses use subsequent recorded increments. The intervals resample the nine complete recordings with equal weight. They describe these recordings and do not capture variation across additional paths or closed-loop trajectories for the new estimators.
- The 20-step estimator fits a causal pose window with encoder motion factors and VLP position factors. It fixes the carried boundary with a soft prior and linearizes about a forward rollout. Its regularization and boundary weights were chosen as a simple prototype. The bias EKF uses distance-dependent exponential decay estimated from lagged training residuals and a 75/25 bias/white variance split. These are individual baseline specifications. Replay timing includes Python and framework overhead. Archived LSTM inference is batched, so the timing table does not compare equivalent per-sample online latency.
- The LORO and ablation fits use the paper architecture and Nadam learning rate with a **budget-limited protocol** of batch size 128, 40 epochs maximum and patience 6. The manuscript training used batch size 32 and ran 222 epochs. The normalization and weights are fitted within each fit split. LORO holds out one whole test run and another for stopping. Covariances use the fit runs. Archived encoder conversion coefficients were retained, including calibration information from runs 1–9. The separate fold-local replay refits forward and turn coefficients using only fit runs. Both use the independent CNC front end and archived per-run reference transforms. Use the fold-local replay for the main LORO interpretation.
- All ablations have a matched retrained full-input control and identical training, validation and nine-recording replay. Drift uses a common odometry trace, and these bins are descriptive. Cap hits and learning curves constrain claims about final architecture performance. The comparison uses one seed.
- Nominal recovery uses the original trajectory at the same event insertion step, with identical method-specific initialization and angle derivation. Capture traces are the saved Round 1 traces. The five consecutive qualifying steps can complete through the end of the horizon, and their first step is recorded. Events can share recordings and overlap. Fixed-horizon errors include every event.
- The grid experiment includes an archived 25 mm reference and matched 25, 50 and 100 mm fits with an internal block holdout from survey 1 and independent scoring on survey 2. The frozen LSTM was trained using the archived VLP front end. One grid phase and seed were tested.
- Tracker-offset estimates from the retained navigation rows subtract the calibrated forward step because these rows follow a turn and translation. Calibration RMS values are in-sample over three alignment points. The alternative reference comparison holds predictions fixed and does not include retraining. Both the command calibration and axle-motion assumption affect the offset estimate.

"""+("\n" if complete else "**The model-fit evaluation is still running.**\n\n")+"\n".join(tables)+"\n")

if __name__=="__main__":
    report()
