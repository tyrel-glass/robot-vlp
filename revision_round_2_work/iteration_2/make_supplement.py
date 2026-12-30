"""Build figures and execute the analysis supplement from saved run outputs."""
from pathlib import Path
import os
import sys

import nbformat as nb
import base64
import contextlib
import io

here = Path(__file__).resolve().parent
os.environ["MPLCONFIGDIR"] = str(here/".mpl")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

cells = [
nb.v4.new_markdown_cell("""# Round 2 improvement supplement
Run `fit_iteration.py` for the four matched fits and `evaluate_iteration.py` with `paired`, `recovery`, `folds` and `ablations` for the result tables. This supplement validates and visualizes the saved runs. The original experiment, calibration and density files are read-only. Scores are descriptive for the recorded design."""),
nb.v4.new_code_cell("""from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
out = Path('results')
figures = Path('figures')
figures.mkdir(exist_ok=True)
plt.rcParams.update({'figure.dpi': 125, 'axes.spines.top': False, 'axes.spines.right': False})
def read(name):
    return pd.read_csv(out / (name + '.csv'))
def save(fig, name):
    for ext in ['pdf', 'png']:
        fig.savefig(figures / f'{name}.{ext}', bbox_inches='tight')
    if "display_image" in globals():
        display_image(fig)
    else:
        plt.show()
    plt.close(fig)
metrics = ['position_mm_median','heading_deg_median','position_mm_p90','heading_deg_p90']
"""),
nb.v4.new_markdown_cell("""## Paired replay on nine recordings
The deployed replay grows from 20 to 25 rows, then retains 25 rows. The fixed 20-row replay is a separate comparison. Each recording starts at the assigned zero pose. Bias corrections use only runs 1–8. The room-coordinate kernel field is evaluated at the causal EKF prediction with the identity position Jacobian. The moving horizon uses up to 20 VLP factors and a soft prior centred on the EKF prediction before the first fix. A recording bootstrap does not measure repeated controller performance."""),
nb.v4.new_code_cell("""paired = read('paired_live_trace')
parity = read('history_parity')
assert paired.groupby(['method','run']).size().eq(300).all()
assert paired.groupby('method').run.nunique().eq(9).all()
assert parity.max_position_mm.max() < .005
assert parity.max_heading_deg.max() < .005
assert read('window_solver').status.isin([0,1,2,4,5]).all()
display(parity)
checks=read('causality_checks')
assert len(checks)==36 and checks.max_absolute_difference.max()<1e-6
display(checks.groupby('method').max_absolute_difference.max())
display(read('spatial_fit'))
p = read('paired_live_by_run')
display(p.groupby('method')[metrics].mean().round(3))
delta = read('paired_intervals')
display(delta)
d = read('paired_contrasts').query("metric == 'position_mm_median' and comparator == 'Calibrated position EKF'")
assert len(d)==9 and d.difference.gt(0).all()
draws = np.load(out/'paired_draws.npy')
np.testing.assert_allclose(
    np.quantile(d.difference.to_numpy()[draws].mean(axis=1), [.025,.975]),
    delta.query("metric == 'position_mm_median' and comparator == 'Calibrated position EKF'")[['low','high']].iloc[0])

fig, axes = plt.subplots(1,2,figsize=(12,5),layout='constrained')
for ax, metric, label in zip(axes,metrics[:2],['Position (mm)','Heading (degrees)']):
    w = p.pivot(index='method',columns='run',values=metric)
    for run in w:
        ax.scatter(w[run], w.index, alpha=.55, s=14)
    ax.scatter(w.mean(axis=1), w.index, color='black', marker='|', s=95, label='Mean of run medians')
    ax.set_xlabel(label)
axes[0].legend(loc='lower right')
save(fig,'paired_live')
"""),
nb.v4.new_markdown_cell("""## Motion-corrected simulated capture
Relocation goes from row p to the pose at j before applying the recorded command into j+1. Nominal windows continue from p+1. The curves count an event after the fifth consecutive qualifying sample. Each class has 50 events and each outcome includes the full 50-sample horizon."""),
nb.v4.new_code_cell("""events = read('motion_events')
assert events.groupby('scenario').size().eq(50).all()
assert (events.relocation_index == events.source_index-1).all()
assert (events.relocation_index-events.pre_splice_index>=21).all()
assert events.loc[events.scenario=='Rotation only','translation_m'].lt(.05).all()
assert events.loc[events.scenario!='Rotation only','translation_m'].between(.10,.20).all()
assert events.loc[events.scenario=='Translation only','rotation_deg'].lt(15).all()
assert events.loc[events.scenario!='Translation only','rotation_deg'].between(60,120).all()
rr = read('motion_recovery_by_event')
traces = read('motion_recovery_trace')
assert len(rr)==150*3*2 and len(traces)==len(rr)*50
assert rr.groupby(['scenario','condition','method']).size().eq(50).all()
assert rr.loc[rr.recovered,'confirmation_offset'].between(4,49).all()
assert rr.loc[~rr.recovered,'confirmation_offset'].isna().all()
assert traces.groupby(['event','condition','method']).step.nunique().eq(50).all()
groups=['event','condition','method']
ordered=traces.sort_values(groups+['step']).copy()
ordered['passes']=(ordered.position_mm<50)&(ordered.heading_deg<10)
ordered['confirmed']=ordered.groupby(groups).passes.transform(lambda s:s.rolling(5).sum()==5)
first=ordered[ordered.confirmed].groupby(groups).step.min()
expected=rr.set_index(groups).confirmation_offset
np.testing.assert_allclose(first.reindex(expected.index),expected,equal_nan=True)
rec = rr.groupby(['scenario','condition','method']).agg(
    n=('event','size'), recovered_pct=('recovered',lambda s:100*s.mean()),
    horizon_position_mm=('horizon_position_mm','median'), horizon_heading_deg=('horizon_heading_deg','median'))
rec.to_csv(out/'motion_recovery_summary.csv')
display(rec.round(2))
old_rec = pd.read_csv('../results/recovery_by_event.csv')
display(old_rec.groupby(['scenario','condition','method']).recovered.mean().mul(100).rename('original_protocol_recovered_pct'))
last = traces[traces.step==49].merge(rr,on=['event','condition','method'],validate='one_to_one')
np.testing.assert_allclose(last.position_mm,last.horizon_position_mm)
np.testing.assert_allclose(last.heading_deg,last.horizon_heading_deg)

fig, axes = plt.subplots(2,3,figsize=(12,6),sharex=True,sharey=True,layout='constrained')
for row, condition in enumerate(['Capture','Nominal']):
    for ax, scenario in zip(axes[row],sorted(events.scenario.unique())):
        for method,g in rr[(rr.condition==condition)&(rr.scenario==scenario)].groupby('method'):
            t = 1 + g.confirmation_offset.fillna(np.inf).to_numpy()
            x = np.arange(0,51)
            ax.step(x,100*(t[:,None]<=x).mean(axis=0),where='post',label=method)
        ax.set_title(f'{scenario} / {condition}')
        ax.set_xlabel('Samples after splice')
        ax.set_ylabel('Confirmed (%)')
axes[1,0].legend(fontsize=7)
save(fig,'motion_recovery')
"""),
nb.v4.new_code_cell("""folds = read('folds_by_run')
assert folds.groupby('method').run.nunique().eq(10).all()
display(folds.pivot(index='run',columns='method',values=metrics[:2]).round(3))
display(folds.groupby('method')[metrics].mean().round(3))
drift = read('fold_drift')
fit = drift[drift.partition=='fit'].groupby('fold').drift_mm.agg(p90=lambda x:x.quantile(.9), maximum='max')
test = drift[drift.partition=='test'].merge(fit,on='fold')
test['above_fit_p90'] = test.drift_mm > test.p90
test['above_fit_max'] = test.drift_mm > test.maximum
display(test.groupby('fold')[['above_fit_p90','above_fit_max']].mean().round(3))
fig, ax = plt.subplots(figsize=(8,4),layout='constrained')
for partition, group in drift.groupby('partition'):
    for fold, g in group.groupby('fold'):
        x = np.sort(g.drift_mm)
        ax.plot(x,np.arange(1,len(x)+1)/len(x),color={'fit':'C0','test':'C1'}[partition],
                alpha=.4,label=partition if fold==1 else None)
ax.set(xlabel='Encoder position drift (mm)',ylabel='Empirical cumulative fraction')
ax.legend()
save(fig,'fold_drift')
"""),
nb.v4.new_code_cell("""from pathlib import Path
old = Path('../results')
display(pd.read_csv(old/'grid_cnc.csv').round(3))
display(pd.read_csv(old/'grid_navigation_by_run.csv')[['run','method',*metrics]].round(3))
display(read('calibration').round(3))
display(read('reference_sensitivity_by_run').round(3))
display(pd.read_csv(old/'reference_sensitivity_by_run.csv').round(3))
cal = read('calibration_residuals')
display(cal.assign(planar_squared=cal.dx_mm**2+cal.dz_mm**2).groupby(['transform','run']).planar_squared.mean().pow(.5))
display(read('motion_distribution').round(2))
yaw=read('yaw_sensitivity')
display(yaw.groupby(['method','reference_shift_deg']).median_error_deg.mean().round(3))
display(pd.read_csv(old/'step_calibration_9.csv').round(4))
training_drift = pd.read_csv(old/'training_drift.csv').encoder_drift_mm
original = pd.read_csv(old/'ablations_trace.csv')
live_drift = original[original.method=='full'][['run','index','encoder_drift_mm']]
fig, axes = plt.subplots(1,2,figsize=(10,4),layout='constrained')
bins = np.linspace(0,max(training_drift.max(),live_drift.encoder_drift_mm.max()),21)
for values,label in [(training_drift,'Training'),(live_drift.encoder_drift_mm,'Live replay')]:
    axes[0].hist(values,bins=bins,histtype='step',label=label,density=True)
axes[0].axvline(training_drift.quantile(.9),color='black',linestyle=':',label='Training P90')
axes[0].legend()
axes[0].set(xlabel='Encoder position drift (mm)',ylabel='Density')
archived = paired[paired.method=='Deployed-history LSTM'].merge(live_drift,on=['run','index'],validate='one_to_one')
archived['drift_bin'] = pd.cut(archived.encoder_drift_mm,np.arange(0,1+int(archived.encoder_drift_mm.max()/50)+2)*50)
by_drift=archived.groupby('drift_bin',observed=True).agg(n=('position_mm','size'),median_position_mm=('position_mm','median'),median_heading_deg=('heading_deg','median'))
by_drift.to_csv(out/'live_drift_binned.csv')
display(by_drift)
for interval,row in by_drift.iterrows():
    axes[1].scatter(interval.mid,row.median_position_mm,s=20+row.n/15)
axes[1].set(xlabel='Encoder drift bin midpoint (mm)',ylabel='Median LSTM position error (mm)')
save(fig,'live_drift')

"""),
]
if (here/"results/ablations_by_run.csv").exists():
    cells.append(nb.v4.new_code_cell("""a = read('ablations_by_run')
assert a.groupby('method').run.nunique().eq(9).all()
ranges = read('feature_ranges')
assert ranges.query("variant == 'incremental' and channel >= 5").normalized_max_abs.eq(0).all()
display(a.groupby('method')[metrics].mean().round(3))
display(read('ablations_intervals'))
fig, axes = plt.subplots(1,2,figsize=(10,4),layout='constrained')
for variant in ['full','incremental','no_vlp_heading','vlp_only']:
    h=read(f'repaired_{variant}_history')
    ax = axes[0]
    ax.plot(np.arange(1,len(h)+1), h.val_loss, label=variant)
    g = a[a.method==variant]
    axes[1].scatter(g.position_mm_median,g.heading_deg_median,label=variant)
axes[0].set(xlabel='Epoch',ylabel='Validation loss')
axes[1].set(xlabel='Run median position error (mm)',ylabel='Run median heading error (degrees)')
axes[0].legend(fontsize=8)
save(fig,'repaired_ablations')
"""))
book = nb.v4.new_notebook(cells=cells, metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}})
# Execute the ordinary Python cells in one namespace, including in sandboxes
# where a Jupyter kernel cannot open its local communication sockets.
os.chdir(here)
namespace = {}
for index, cell in enumerate(c for c in book.cells if c.cell_type == "code"):
    outputs = []
    def display(value):
        data = {"text/plain": value.to_string() if hasattr(value, "to_string") else repr(value)}
        outputs.append(nb.v4.new_output("display_data", data=data))
    def display_image(figure):
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", bbox_inches="tight")
        data = {"image/png": base64.b64encode(buffer.getvalue()).decode("ascii")}
        outputs.append(nb.v4.new_output("display_data", data=data))
    namespace.update(display=display, display_image=display_image)
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        exec(compile(cell.source, f"<cell {index+1}>", "exec"), namespace)
    if stream.getvalue():
        outputs.append(nb.v4.new_output("stream", name="stdout", text=stream.getvalue()))
    cell.execution_count = index+1
    cell.outputs = outputs
nb.validate(book)
nb.write(book,here/"round2_improvement_supplement.ipynb")
