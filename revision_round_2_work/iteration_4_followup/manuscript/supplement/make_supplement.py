"""Execute the supplement using saved predictions and archive tables."""
import argparse
import base64
import contextlib
import io
from pathlib import Path

import nbformat as nb

HERE = Path(__file__).resolve().parent


def build(allow_incomplete):
    cells = [
        nb.v4.new_markdown_cell("""# Estimator replay and calibration | Audit-revised draft
Sensors-117101-2026. This notebook executes the analysis checks and tables from saved predictions. Run from the supplement folder. The tables use saved estimates and do not replicate model training or independently validate hardware. The accompanying PDF contains S1 and the RSS sweeps in S6."""),
        nb.v4.new_code_cell(f"""from pathlib import Path
import numpy as np
import pandas as pd
out = Path("data")
previous = out
def read(name, directory=out):
    return pd.read_csv(directory / f"{{name}}.csv")
budget = read("fit_budget")
status = f"{{len(budget)}} of 20 long-budget fits complete"
assert {allow_incomplete!r} or len(budget)==20
print(status)
"""),
        nb.v4.new_markdown_cell("""## S1. Selected live recordings
The reviewed analysis manifest specifies one recording per path and controller. Each supplies rows 20–319 for paired replay. The separate descriptive series uses rows 20–319 for LSTM, 0–299 for VLP and odometry and 19–318 for the aligned offline panel. The square and random LSTM alternatives have distinct complete rows but an undocumented choice between versions and unverified protocol equivalence."""),
        nb.v4.new_code_cell("""recordings = pd.DataFrame(
    [
        ("Square", "final_rnn_square_m3_2.csv", "final_vlp_square_m3_2.csv", "final_encoder_square_m3.csv"),
        ("Hourglass", "final_rnn_hourglass_m3.csv", "final_vlp_hourglass_m3.csv", "final_encoder_hourglass_m3.csv"),
        ("Random", "final_rnn_random_m3_2.csv", "final_vlp_random_m3.csv", "final_encoder_random_m3.csv"),
    ],
    columns=["Path", "LSTM", "VLP", "Odometry"],
)
display(recordings)
"""),
        nb.v4.new_markdown_cell("""## S4. Fold split, training budget and equal-weight summary
The cyclic stopping run and test run are held apart from the eight fit runs. Normalization and model weights, encoder calibration, EKF covariance and the constant offset are fit-only. Both EKFs and encoder integration use the reference pose at row zero. All methods score the same endpoints from row 19. The short LSTM used batch 128, cap 40 and patience 6. Long full and incremental fits use batch 32, cap 222, patience 15 and seed 2026. Model selection restores the best stopping-run weights. The primary results use seed 2026. The following sensitivity analysis holds the selected architecture and the folds fixed across three seeds."""),
        nb.v4.new_code_cell("""manifest = read("fold_manifest")
for fold in manifest.itertuples():
    fit = set(map(int,fold.fit_runs.split(",")))
    assert len(fit)==8 and fit | {fold.fold,fold.stopping_run} == set(range(1,11))
    assert fold.stopping_run == fold.fold % 10 + 1
assert not budget.duplicated(["fold","variant"]).any()
assert (budget.stopped_epoch == np.minimum(222,budget.best_epoch+15)).all()
assert budget.seed.eq(2026).all() and budget.batch.eq(32).all()
display(manifest)
display(budget)
trace = read("loro_trace")
assert not trace.duplicated(["run","index","method"]).any()
assert trace.groupby(["run","method"])["index"].min().eq(19).all()
assert np.isfinite(trace[["position_mm","heading_deg"]]).all().all()
per_run = read("loro_by_run")
result = read("loro_equal_weight")
metrics = ["position_mm_median","position_mm_p90","heading_deg_median","heading_deg_p90"]
np.testing.assert_allclose(per_run.groupby("method")[metrics].mean().sort_index(),
                           result.set_index("method")[metrics].sort_index())
display(result.round(3))
display(per_run.sort_values(["run","method"]).round(3))
"""),
        nb.v4.new_markdown_cell("""## S4. Matched training-seed sensitivity
The experiment validated 40 new checkpoints, 20 each for seeds 2027 and 2028. These cells check their packaged per-fold summaries alongside seed 2026. The same ten recordings receive equal weight for each seed. Identical recording bootstrap draws preserve pairing across methods and seeds. Seed SD and range hold the recordings fixed. Run SD describes the ten seed-averaged recordings. Within-run seed RMS SD summarizes the variation over seeds within recordings, and interaction RMS removes additive recording and seed means. The three seeds and overlapping fit splits limit inference."""),
        nb.v4.new_code_cell("""seed_fits = read("seed_per_fold")
seeds = [2026, 2027, 2028]
folds = list(range(1, 11))
assert len(seed_fits) == 60 and not seed_fits.cap_hit.any()
seed_manifest = seed_fits.merge(manifest, on="fold", suffixes=("", "_archive"), validate="many_to_one")
assert seed_manifest.stopping_run.eq(seed_manifest.stopping_run_archive).all()
assert seed_manifest.fit_runs.eq(seed_manifest.fit_runs_archive).all()
assert seed_fits.stopped_epoch.eq(seed_fits.best_epoch + 15).all()
assert seed_fits.groupby(["seed", "variant"]).scored_rows.sum().eq(12996).all()

seed_scores = seed_fits.pivot(index=["fold", "seed"], columns="variant", values=metrics)
assert seed_scores.index.equals(pd.MultiIndex.from_product([folds, seeds], names=["fold", "seed"]))
seed_means = read("seed_by_seed").set_index(["metric", "comparison", "seed"]).sort_index()
seed_uncertainty = read("seed_uncertainty").set_index(["metric", "comparison"])
corrected = per_run.loc[per_run.method.eq("Calibrated position EKF")].set_index("run")[metrics]
draws = np.random.default_rng(2026).integers(0, 10, (10000, 10))
for metric in metrics:
    full = seed_scores[metric]["full"].unstack("seed")
    incremental = seed_scores[metric]["incremental"].unstack("seed")
    contrasts = {
        "full": full, "incremental": incremental,
        "incremental_minus_full": incremental - full,
        "full_minus_calibrated_ekf": full.sub(corrected[metric], axis="index"),
        "incremental_minus_calibrated_ekf": incremental.sub(corrected[metric], axis="index"),
    }
    for comparison, scores in contrasts.items():
        across_seeds = scores.mean()
        across_runs = scores.mean(axis=1)
        expected = seed_means.loc[(metric, comparison), :].loc[seeds]
        np.testing.assert_allclose(expected["mean"], across_seeds)
        np.testing.assert_array_equal(expected.folds_below_zero, scores.lt(0).sum())
        low, high = np.quantile(across_runs.to_numpy()[draws].mean(axis=1), [.025, .975])
        interaction = scores.sub(across_runs, axis="index") - across_seeds + across_seeds.mean()
        np.testing.assert_allclose(
            seed_uncertainty.loc[(metric, comparison)],
            [across_seeds.mean(), across_runs.std(), low, high, across_seeds.std(),
             across_seeds.min(), across_seeds.max(), np.sqrt(scores.var(axis=1).mean()),
             np.sqrt(np.square(interaction.to_numpy()).mean())],
        )
display(seed_means.round(3))
display(seed_uncertainty.round(3))
display(seed_fits.round(4))
"""),
        nb.v4.new_markdown_cell("""## S4. Held-out input range and accumulated encoder drift
A window is outside the fitted range if any sample in either absolute x or y channel leaves its fold's observed fit extrema. Both model variants use the same window classification. Drift here describes the endpoint encoder position relative to Vive. Beyond-P90 and beyond-maximum drift counts answer different questions. Fold 4's above-P90 region coincides with elapsed motion, so the figures and tables describe associations."""),
        nb.v4.new_code_cell("""held = read("held_windows")
counts = read("held_counts")
assert (len(held),held.outside_xy.sum(),held.above_fit_max.sum()) == (12996,1442,19)
assert held.groupby("fold").size().eq(counts.set_index("fold").held_n).all()
assert np.array_equal(held.query("fold == 4 and above_fit_p90")["index"], np.arange(477,1742))
assert set(held.loc[held.outside_xy,"fold"]) == {2,4}
display(counts.round(2))
display(read("range_errors").query("run in [2,4]").round(2))
display(read("drift_errors").query("drift_band != 'Through fit P90'").round(2))
show_image("plots/held_drift_1_5.png")
show_image("plots/held_drift_6_10.png")
show_image("plots/held_input_range.png")
"""),
        nb.v4.new_markdown_cell("""## S7. Calibration provenance and requested motion
Offline calibration uses all three known points from each log. Residuals diagnose the room fit. The unlinked candidate is listed separately and supplies no estimates of live reference accuracy. Signed straight-motion yaw differences include motion. The fixed-prediction sensitivity is restricted to offline dataset 10. Offsets use only fit-run means, and the held-out means are diagnostic."""),
        nb.v4.new_code_cell("""calibration = read("calibration_provenance")
assert calibration.points.eq(3).all() and calibration.held_out_points.eq(0).all()
assert calibration.live_linkage.eq("unverified").sum()==2
display(calibration.drop(columns=["file","sha256"]).round(3))
display(read("fold_offsets").round(3))
display(read("commanded_turn_rates").round(3))
display(read("step_calibration_audit").round(6))
display(read("reference_sensitivity_by_run",previous).round(3))
display(read("yaw_sensitivity",previous).round(3))
"""),
        nb.v4.new_markdown_cell("""## S2. Paired replay
These tables use the archived iteration 2 and parent analyses. Comparisons reuse whole recordings, with one recording per path/controller cell. Capture outcomes use the last of all 50 samples and confirmation on the fifth qualifying sample. Capture windows reuse source trajectories. Rows 20 through 319 are common to all 14 streams. Calibrated denotes offset subtraction. The deployed LSTM used growing history and the 20-row LSTM used a fixed window. Positive differences favor the comparator."""),
        nb.v4.new_code_cell("""paired=read("paired_live_by_run",previous)
assert paired.groupby("method").run.nunique().eq(9).all()
display(paired.groupby("method")[metrics].mean().round(3))
display(paired.sort_values(["method","run"]).round(4))
display(read("paired_replay_contrasts").round(4))
display(read("paired_intervals").round(4))
display(read("history_parity"))
display(read("spatial_fit"))
display(read("bias_fit"))
checks=read("causality_checks")
assert len(checks)==36 and checks.max_absolute_difference.max() < 1e-6
display(checks)
solves=read("window_solver")
assert len(solves)==7760 and solves.status.eq(2).all()
show_image("plots/paired_live.png")
"""),
        nb.v4.new_markdown_cell("""## S2. Trace checks and matched windows
Recompute unrounded recording summaries, then resample whole pairs in sorted recording order. The direct 20-step contrast uses the fixed-20 archive model. Comparisons in paired_intervals use the growing deployment history, including the comparison there with the 20-step estimator."""),
        nb.v4.new_code_cell("""def check_trace(t, table, n, start=20):
    assert len(t)==n and not t.duplicated(["run","method","index"]).any()
    groups=t.sort_values("index").groupby(["run","method"])
    for (run,method),g in groups:
        length=300 if start==20 else int(counts.set_index("fold").loc[run,"held_n"])
        np.testing.assert_array_equal(g["index"],np.arange(start,start+length))
    ref=table.set_index(["run","method"]).sort_index()
    for col in ("position_mm","heading_deg"):
        assert np.isfinite(t[col]).all()
        for suffix,q in (("median",.5),("p90",.9)):
            got=groups[col].quantile(q)
            assert got.index.equals(ref.index)
            np.testing.assert_allclose(got,ref[col+"_"+suffix])
check_trace(read("paired_live_trace"),paired,37800)
assert paired.method.nunique()==14
assert trace.groupby("method").size().eq(12996).all()
check_trace(trace,per_run[per_run.method.isin(trace.method.unique())],12996*trace.method.nunique(),19)
def verify_intervals(frame, report, default):
    draws=np.random.default_rng(2026).integers(0,9,(10000,9))
    for row in report.itertuples():
        values=frame.pivot(index="run",columns="method",values=row.metric).sort_index()
        d=(values[getattr(row,"model",default)]-values[row.comparator]).to_numpy()
        low,high=np.quantile(d[draws].mean(axis=1),[.025,.975])
        np.testing.assert_allclose([d.mean(),low,high],[row.mean,row.low,row.high],atol=1e-10)
verify_intervals(paired,read("paired_intervals"),"Deployed-history LSTM")
verify_intervals(paired,read("paired_replay_contrasts"),None)
for col in ("position_mm_median","heading_deg_median"):
    wide=paired.pivot(index="run",columns="method",values=col)
    assert (wide["Calibrated position EKF"] < wide["Deployed-history LSTM"]).all()
print("Recording summaries, held windows and paired intervals agree.")
"""),
        nb.v4.new_markdown_cell("""## S3. Matched refits
Four direct 20-row fits use runs 1–8 with stopping on 9. Distance enters integration only. The incremental model keeps four VLP channels and commanded turn. The no-course model masks course and its change. The VLP-only model masks all four encoder channels."""),
        nb.v4.new_code_cell("""abl=read("ablations_by_run")
check_trace(read("ablations_trace"),abl,10800)
verify_intervals(abl,read("ablations_intervals"),"full")
display(abl.round(3))
display(abl.groupby("method")[metrics].mean().round(3))
display(read("ablations_intervals").round(3))
show_image("plots/live_drift.png")
show_image("plots/repaired_ablations.png")
"""),
        nb.v4.new_markdown_cell("""## S5. Recovery and event reuse
The jump is from prefix end p to j. Motion into j+1 follows the jump. Nominal motion continues into p+1. Selection favors 150 mm or 90 degrees as applicable. We count the fifth qualifying sample and retain failures at sample 50. These simulations reuse trajectories and generate no new controller actions."""),
        nb.v4.new_code_cell("""events=read("motion_events")
assert (events.source_index==events.relocation_index+1).all()
events["nominal_start"]=events.pre_splice_index+1
events["overlap"]=(events.source_index-events.nominal_start).abs()<50
reuse=[len(events.drop_duplicates(["run",col])) for col in ["nominal_start","source_index"]]+[events.overlap.sum()]
assert reuse==[146,147,35]
print("Distinct nominal starts, distinct suffix starts, overlapping pairs",reuse)
for column, expected in [("nominal_start", (9, 2655)), ("source_index", (60, 2631))]:
    start = events[column]
    reused_rows = {(run, row) for run, first in zip(events.run, start)
                   for row in range(first, first + 50)}
    assert ((start + 49 > 319).sum(), len(reused_rows)) == expected
display(events)
t=read("motion_recovery_trace")
assert len(t)==45000
key=["event","run","scenario","condition","method"]
t=t.sort_values(key+["step"])
outcomes=read("motion_recovery_by_event").set_index(key).sort_index()
assert len(outcomes)==900 and outcomes.index.is_unique
for k,g in t.groupby(key):
    np.testing.assert_array_equal(g.step,np.arange(50))
    ok=(g.position_mm<50)&(g.heading_deg<10)
    ends=np.flatnonzero(ok.rolling(5).sum().eq(5))
    row=outcomes.loc[k]
    assert row.recovered==bool(len(ends))
    assert (row.confirmation_offset==ends[0]) if len(ends) else pd.isna(row.confirmation_offset)
    np.testing.assert_allclose([g.position_mm.iloc[-1],g.heading_deg.iloc[-1]],
                               [row.horizon_position_mm,row.horizon_heading_deg])
cols=["scenario","condition","method"]
summary=read("motion_recovery_summary").set_index(cols).sort_index()
grp=outcomes.reset_index().groupby(cols)
assert grp.size().eq(50).all()
np.testing.assert_allclose(grp.recovered.mean()*100,summary.recovered_pct)
for col in ["horizon_position_mm","horizon_heading_deg"]:
    np.testing.assert_allclose(grp[col].median(),summary[col])
summary["confirmed"]=grp.recovered.sum()
display(summary.reset_index().round(3))
show_image("plots/motion_recovery.png")
"""),
        nb.v4.new_markdown_cell("""## S6. Grid and S7. Reference checks
The same 304 dense stopping points were used at all three spacings. The archived fit used a different split. The reference sensitivity holds predictions fixed. The lever-arm check uses offline turns over 320 counts. Reload checks were read from saved results."""),
        nb.v4.new_code_cell("""grid=read("grid_navigation_by_run")
check_trace(read("grid_navigation_trace"),grid,2400)
display(read("grid_cnc").round(3))
display(grid.round(3))
display(read("calibration_points").round(3))
display(read("calibration")[["run","turns","offset_mm","current_turn_mm","reverse_turn_mm"]].round(3))
yaw=read("yaw_sensitivity")
assert len(yaw)==54 and set(yaw.reference_shift_deg)=={-2,0,2}
display(yaw.groupby(["method","reference_shift_deg"]).median_error_deg.mean().round(3).reset_index())
reloads=read("checkpoint_verification")
assert len(reloads)==20 and reloads.maximum_pose_difference.max()<1.2e-7
display(reloads)
"""),
        nb.v4.new_markdown_cell("""## Reuse and scope
This notebook validates outputs in place. The full held-out experiment uses archived reference transforms and a fixed independent CNC front end. Independent calibrations for the nine live runs, repeat controller trials, comparative device timing, and cross-room testing remain unverified. The three-seed sensitivity uses the same recordings and model selection protocol. The archived reload and prefix checks below are diagnostics from the original analyses."""),
    ]

    namespace = {}
    code = [cell for cell in cells if cell.cell_type=="code"]
    for number, cell in enumerate(code, 1):
        cell.execution_count = number
        buffer = io.StringIO()

        def display(value):
            data = {"text/plain":value.to_string(), "text/html":value.to_html()}
            cell.outputs.append(nb.v4.new_output("display_data", data=data))

        def show_image(path):
            data = base64.b64encode((HERE/path).read_bytes()).decode("ascii")
            cell.outputs.append(nb.v4.new_output("display_data", data={"image/png":data},
                                                 metadata={"image/png":{"width":1050}}))

        namespace.update(display=display, show_image=show_image)
        with contextlib.redirect_stdout(buffer):
            exec(compile(cell.source, f"cell_{number}", "exec"), namespace)
        if buffer.getvalue():
            cell.outputs.insert(0, nb.v4.new_output("stream",name="stdout",text=buffer.getvalue()))

    code[0].source += """
from IPython.display import Image, display
def show_image(path):
    display(Image(filename=path, width=1050))
"""
    book = nb.v4.new_notebook(cells=cells, metadata={
        "kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}})
    nb.validate(book)
    nb.write(book,HERE/"round2_supplement.ipynb")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-incomplete", action="store_true")
    build(parser.parse_args().allow_incomplete)
