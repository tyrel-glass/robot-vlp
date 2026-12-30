"""Build the executable supplement from the packaged offline estimates only."""
import ast
import os
from pathlib import Path

import nbformat as nb

HERE = Path(__file__).resolve().parent
notebook = nb.v4.new_notebook(metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
})


def markdown(source):
    notebook.cells.append(nb.v4.new_markdown_cell(source.strip()))


def code(source):
    notebook.cells.append(nb.v4.new_code_cell(source.strip()))


markdown("""
# Offline estimator comparison at seed 42

Run from the supplement directory. The tables use saved estimates. Position errors are in millimetres and absolute wrapped heading errors in degrees. Rows are zero-based. Each recording contributes one median and one 90th percentile (P90) per error measure, with equal weight across recordings.

## Held-out Vive-guided runs

The 44 navigation fits comprise four LSTM variants in ten folds and four separate frozen replay fits. All used seed 42, batches of 32, a 500-epoch ceiling and patience of 50 epochs. Each fit restored the weights with minimum validation loss.

The next run after the held-out run supplied early stopping, wrapping from 10 to 1. Only the eight fit runs supplied fold calibration and input normalization. The first 20-sample input spans rows 2–21. The table reports epochs completed per fit. For each family, select the lowest mean run median position error, breaking ties by mean run median heading error.
""")

code("""
import json
from pathlib import Path
import numpy as np
import pandas as pd

seed = 42
errors = ['position_mm', 'heading_deg']
metrics = [f'{key}_{stat}' for key in errors for stat in ('median', 'p90')]
keys = ['method', 'run']
lstms = ['Full LSTM', 'Incremental LSTM', 'No-course LSTM', 'VLP-only LSTM']
filters = ['Position EKF', '20-step solve', 'Spatial EKF', 'Spatial 20-step solve']

def read(name, **kwargs):
    return pd.read_csv(Path('data') / f'{name}.csv', **kwargs)

def check_table(actual, saved):
    pd.testing.assert_frame_equal(actual.sort_index(), saved.sort_index(),
                                  check_dtype=False, check_exact=False, rtol=1e-8, atol=1e-8)

def scores(trace):
    assert np.isfinite(trace[errors]).all().all() and trace[errors].ge(0).all().all()
    assert trace.heading_deg.le(180).all()
    groups = trace.groupby(keys)[errors]
    return groups.median().add_suffix('_median').join(groups.quantile(.9).add_suffix('_p90'))[metrics]

epochs = read('comparison_training_epochs')
variants = ['full', 'incremental', 'no_vlp_heading', 'vlp_only']
assert epochs.seed.eq(seed).all() and epochs.complete.all()
assert len(epochs) == 44 and set(zip(epochs.fold, epochs.variant)) == {
    (fold, variant) for fold in range(11) for variant in variants}
splits = read('training_drift_summary', index_col='fold').sort_index()
for job in epochs.itertuples():
    stop = job.fold % 10 + 1 if job.fold else 9
    train_ids = sorted(set(range(1, 11)) - {job.fold, stop}) if job.fold else list(range(1, 9))
    assert job.stop_run == stop and json.loads(job.fit_runs) == train_ids
    assert job.train_n == splits.loc[train_ids, 'held_n'].sum()
    assert job.valid_n == splits.loc[stop, 'held_n']
assert epochs.best_epoch.ge(1).all() and epochs.epoch.eq(epochs.best_epoch + 50).all()
assert epochs.epoch.lt(500).all() and not epochs.cap.any()
np.testing.assert_allclose(epochs.restored_loss, epochs.best_val_loss, rtol=2e-5, atol=1e-7)
stage = np.where(epochs.fold == 0, 'Frozen replay', 'Held-out folds')
duration = epochs.groupby(stage).epoch.agg(['count', 'min', 'median', 'max'])
duration.loc['All fits'] = epochs.epoch.agg(['count', 'min', 'median', 'max'])
duration.astype({'count': int, 'min': int, 'max': int})
""")

markdown("""
### Selection from the ten folds

The incremental LSTM ranked first among the refits by mean run median position error. The spatial EKF led the classical methods on that measure. The position EKF had the lowest mean run median heading error.
""")

code("""
folds = read('comparison_fold_by_run', index_col=keys)[metrics].sort_index()
expected = pd.MultiIndex.from_product([sorted(lstms + filters), range(1, 11)], names=keys)
pd.testing.assert_index_equal(folds.index, expected)
assert np.isfinite(folds).all().all()
ranking = [metrics[0], metrics[2]]
fold_means = folds.groupby(level='method').mean().sort_values(ranking)
selected = tuple(fold_means.loc[family].sort_values(ranking).index[0] for family in (lstms, filters))
assert selected == ('Incremental LSTM', 'Spatial EKF')
lstm, ekf = selected
assert fold_means.heading_deg_median.idxmin() == 'Position EKF'
fold_means.assign(selected=fold_means.index.isin(selected)).round(2)
""")

markdown("""
## Paired replay of nine closed-loop trial recordings

The four frozen refits used runs 1–8 for fitting and run 9 for stopping. The deployed LSTM retains its archived weights and growing 20–25 sample history. The nine trial recordings supplied no training data. All 12 methods use the recorded controls and the same 299 endpoints per recording. Replay leaves the physical trials and fold selection unchanged.
""")

code("""
recordings = sorted(f'{path} / {controller}-controlled'
                    for path in ['Hourglass', 'Random', 'Square']
                    for controller in ['LSTM', 'Odometry', 'VLP'])
references = ['Deployed LSTM', 'Odometry', 'VLP']
methods = lstms + filters + ['Heading EKF'] + references
trace = read('extended_pairs_trace')
expected = pd.MultiIndex.from_product([sorted(methods), recordings, range(21, 320)], names=keys+['index'])
pd.testing.assert_index_equal(trace.set_index(keys+['index']).sort_index().index, expected)
runs = scores(trace)
check_table(runs, read('extended_pairs_by_run', index_col=keys)[metrics])
means = runs.groupby(level='method').mean()
check_table(means, read('extended_pairs_means', index_col='method')[metrics])
check_table(runs.loc[list(selected) + references], read('comparison_live_by_run', index_col=keys)[metrics])
means.sort_values(ranking).round(2)
""")

markdown("""
### Incremental LSTM minus spatial EKF

Positive differences favour the spatial EKF. All four error statistics were lower for the spatial EKF on each recording. The controller label identifies the method that drove the robot.
""")

code("""
delta = runs.loc[lstm] - runs.loc[ekf]
assert delta.index.tolist() == recordings and delta.gt(0).all().all()
delta.round(2)
""")

markdown("""
Resample nine whole recordings with replacement 10,000 times using seed 42. Use identical draws for every paired comparison. The 95% percentile intervals describe these recordings. They do not estimate repeatability across new controller trials.
""")

code("""
draws = np.random.default_rng(seed).integers(0, len(recordings), (10000, len(recordings)))

def bootstrap(diff):
    assert diff.index.tolist() == recordings
    low, high = np.quantile(diff.to_numpy()[draws].mean(axis=1), [.025, .975], axis=0)
    return pd.DataFrame(dict(mean=diff.mean(), low=low, high=high,
                             lstm_lower=diff.lt(0).sum(), ekf_lower=diff.gt(0).sum())).rename_axis('metric')

intervals = bootstrap(delta)[['mean', 'low', 'high']]
saved = read('comparison_live_intervals', index_col=0).rename_axis('metric')
check_table(intervals, saved)
intervals.round(2)
""")

markdown("""
### Six LSTM–EKF contrasts in S3

Negative differences favour the LSTM. The last two columns count recordings with lower errors for each estimator. For the incremental LSTM versus the position and heading EKFs, the position median intervals lie below zero while the position P90 intervals span zero.
""")

code("""
pair_keys = ['lstm', 'ekf']
limits = read('extended_pairs_intervals', index_col=pair_keys+['metric']).sort_index()
differences = read('extended_pairs_differences', index_col=pair_keys+['run']).sort_index()
reported = [(a, b) for a in ['Deployed LSTM', lstm] for b in ['Position EKF', 'Heading EKF', ekf]]
pairs = limits.index.droplevel('metric').unique()
assert set(reported) == set(pairs)
assert set(pairs) == set(differences.index.droplevel('run'))
for pair in pairs:
    diff = runs.loc[pair[0]] - runs.loc[pair[1]]
    check_table(diff, differences.loc[pair, metrics])
    check_table(bootstrap(diff), limits.loc[pair, :])
for other in ['Position EKF', 'Heading EKF']:
    assert limits.loc[(lstm, other, 'position_mm_median'), 'high'] < 0
    bounds = limits.loc[(lstm, other, 'position_mm_p90')]
    assert bounds.low < 0 < bounds.high
limits.loc[[(*pair, metric) for pair in reported for metric in metrics]].round(2)
""")

markdown("""
## Constant offset and spatial association

The constant correction subtracts the mean VLP-minus-Vive position residual estimated on the eight fit runs of each fold. This diagnostic is separate from model selection.
""")

code("""
bias = read('bias_diagnostic_by_run', index_col=keys)
assert set(bias.index.get_level_values('method')) == {'Calibrated position EKF', 'Position EKF', ekf}
assert bias.index.is_unique and bias.groupby(level='method').size().eq(10).all()
for method in ['Position EKF', ekf]:
    check_table(bias.loc[method, metrics], folds.loc[method])
bias.groupby(level='method')[metrics].mean().round(2)
""")

markdown("""
For each pair of runs 1–8 and separation band, divide the sum of dot products of within-run centred residuals by the geometric mean of their two summed squared norms. Each of the 28 run pairs contributes equally. The scores are descriptive because pairs share observations.
""")

code("""
bands = read('spatial_separation')
assert not bands.duplicated(['lower_mm', 'run_i', 'run_j']).any()
assert bands.groupby('lower_mm').size().eq(28).all()
np.testing.assert_allclose(bands['dot']/np.sqrt(bands.energy_i*bands.energy_j), bands.alignment)
bands.groupby(['lower_mm', 'upper_mm'], dropna=False).alignment.mean().round(3)
""")

markdown("""
## Drift and coordinate range

Drift measures endpoint odometry error. A window is outside the fit range if any integrated encoder coordinate exceeds the range observed for that coordinate during fitting. A positive full-minus-incremental difference favours the incremental LSTM.
""")

code("""
fit = read('training_drift_fit')
held = read('training_drift_held')
assert len(held) == 12976 and len(fit) == 8 * len(held)
assert held.fold.eq(held.run).all() and splits.index.tolist() == list(range(1, 11))
for fold, row in splits.iterrows():
    stop = fold % 10 + 1
    expected_fit = set(range(1, 11)) - {fold, stop}
    assert row.stopping_run == stop and set(map(int, row.fit_runs.split(','))) == expected_fit
    train = fit.loc[fit.fold == fold]
    test = held.loc[held.fold == fold]
    assert set(train.run) == expected_fit and len(train) == row.fit_n and len(test) == row.held_n
    np.testing.assert_array_equal(test['index'].sort_values(), np.arange(21, 21 + len(test)))
    np.testing.assert_allclose(train.drift_mm.quantile([.9, 1]), [row.fit_p90_mm, row.fit_max_mm])
    assert test.above_fit_p90.eq(test.drift_mm > row.fit_p90_mm).all()
    assert test.above_fit_max.eq(test.drift_mm > row.fit_max_mm).all()

assert held.outside_xy.sum() == 1442 and held.above_fit_max.sum() == 19
turns = read('training_drift_over180')
assert turns.role.eq('held').sum() == 8 and held.window_over180.sum() == 160
assert not held.loc[held.window_over180, ['outside_xy', 'above_fit_p90']].any().any()
medians = held.groupby('fold')[['full_mm', 'incremental_mm']].median()
for col, method in [('full_mm', 'Full LSTM'), ('incremental_mm', lstm)]:
    np.testing.assert_allclose(medians[col], folds.loc[method, 'position_mm_median'])
gap = (medians.full_mm - medians.incremental_mm).rename('full_minus_incremental_mm')
counts = held.groupby('fold')[['outside_xy', 'above_fit_max']].sum()
check_table(counts, splits[counts.columns])
splits[['fit_p90_mm', 'held_n']].join(counts).join(medians).join(gap).round(2)
""")

markdown("""
The incremental model reduced the median position error in six of ten folds. Run 4 accounts for about 64% of the sum of the signed differences. Omitting that run reduces the mean gap but leaves it positive. Only runs 2 and 4 contain out-of-range coordinates. The within-run breakdown is descriptive.
""")

code("""
sensitivity = pd.DataFrame({
    'runs': [len(gap), len(gap.drop(4))],
    'incremental_lower': [gap.gt(0).sum(), gap.drop(4).gt(0).sum()],
    'mean_gap_mm': [gap.mean(), gap.drop(4).mean()]
}, index=['All folds', 'Without run 4'])
assert gap.gt(0).sum() == 6
np.testing.assert_allclose([gap.mean(), gap.drop(4).mean(), 100*gap.loc[4]/gap.sum()],
                           [6.88, 2.79, 63.50], atol=.005)
sensitivity.round(2)
""")

code("""
outside_runs = sorted(held.loc[held.outside_xy, 'run'].unique())
assert outside_runs == [2, 4]
by_range = held[held.run.isin(outside_runs)].groupby(['run', 'outside_xy'])
by_range[['drift_mm', 'full_mm', 'incremental_mm']].median().assign(windows=by_range.size()).round(2)
""")

markdown("""
## Simulated capture and uninterrupted replay

Capture sample 1 is the first move after relocation. Nominal replay uses the same destinations without interruption. Each of three scenarios has 50 events. The plotted fraction inside both limits can rise or fall. Confirmation occurs on the fifth consecutive sample strictly below 50 mm and 10°. Events without confirmation rank after all observed times when taking the median.
""")

code("""
group = ['scenario', 'condition', 'method']
event = group + ['event']
capture = read('matched_capture_trace').sort_values(event + ['sample'])
assert len(capture) == 2*2*150*50 and not capture.duplicated(event + ['sample']).any()
assert capture['sample'].between(1, 50).all() and capture.groupby(event).size().eq(50).all()
assert capture.destination_index.eq(capture.source_index + capture['sample'] - 1).all()
nominal = capture.condition.eq('Nominal')
assert capture['index'].eq(capture.destination_index.where(nominal, capture.pre_splice_index + capture['sample'])).all()
inside = (capture.position_mm < 50) & (capture.heading_deg < 10)
assert inside.eq(capture.inside).all()
late = capture[(capture.method == lstm) & (capture['sample'] >= 22)]
late = late.set_index(['condition', 'event', 'sample'])[errors]
check_table(late.loc['Capture'], late.loc['Nominal'])
streak = capture.groupby(event).inside.transform(lambda x: x.rolling(5).sum() == 5)
first = capture['sample'].where(streak).groupby([capture[k] for k in event]).min()
events = read('matched_capture_events', index_col=event).sort_index()
check_table(first.to_frame('first_confirmation'), events[['first_confirmation']])
endpoints = capture[capture['sample'] == 50].set_index(event)[errors]
endpoints.columns = ['at_50_mm', 'at_50_deg']
check_table(endpoints, events[endpoints.columns])

def with_pooled(frame):
    return pd.concat([frame, frame.assign(scenario='All')], ignore_index=True)

curve_keys = group + ['sample']
curve = with_pooled(capture).groupby(curve_keys).inside.agg(events='size', inside='sum', fraction='mean')
check_table(curve, read('matched_capture_curve', index_col=curve_keys))
curve.fraction.unstack('sample')[[1, 5, 10, 20, 50]].round(3)
""")

markdown("""
### Four estimators at matched destinations

After capture, median confirmation came earlier for the incremental LSTM than for the spatial EKF. The spatial EKF confirmed more events by sample 50 and finished within both limits more often. The sample-50 error medians include all events, even those without confirmation. From sample 22 the incremental windows contain only destination inputs and the errors match uninterrupted replay.
""")

code("""
checks = read('extended_capture_events')
assert len(checks) == 1200 and not checks.duplicated(['condition', 'event', 'method']).any()
assert set(checks.method) == {'Deployed LSTM', 'Position EKF', lstm, ekf}
assert set(checks.condition) == {'Capture', 'Nominal'}
assert checks.groupby('event')[['scenario', 'run', 'pre_splice_index', 'source_index']].nunique().eq(1).all().all()
assert checks.groupby(group).size().eq(50).all()
assert checks.confirmed.eq(checks.first_confirmation.notna()).all()
assert checks.first_confirmation.dropna().between(5, 50).all()
assert ((checks.at_50_mm < 50) & (checks.at_50_deg < 10)).eq(checks.inside_at_50).all()
matched = checks[checks.method.isin(selected)].set_index(event)
check_table(matched[events.columns], events)
at_ten = capture[capture['sample'] == 10].set_index(event).inside
check_table(at_ten.to_frame('inside_at_10'), matched[['inside_at_10']])

all_events = with_pooled(checks)
all_events['time'] = all_events.first_confirmation.fillna(np.inf)
totals = all_events.groupby(group).agg(
    events=('event', 'size'), confirmed_by_5=('time', lambda t: (t <= 5).sum()),
    confirmed_by_10=('time', lambda t: (t <= 10).sum()), confirmed_by_50=('confirmed', 'sum'),
    median_confirmation=('time', 'median'), median_among_confirmed=('first_confirmation', 'median'),
    inside_at_10=('inside_at_10', 'sum'), inside_at_50=('inside_at_50', 'sum'),
    median_at_50_mm=('at_50_mm', 'median'), median_at_50_deg=('at_50_deg', 'median'))
check_table(totals, read('extended_capture_summary', index_col=group))
summary = read('comparison_capture_summary', index_col=group)
check_table(totals.loc[(slice(None), slice(None), list(selected)), summary.columns], summary)
deployed = read('deployed_capture_summary')
deployed['method'] += ' LSTM'
deployed = deployed.set_index(group)
check_table(totals.loc[deployed.index, deployed.columns], deployed)
show = ['confirmed_by_50', 'median_confirmation', 'inside_at_50', 'median_at_50_mm', 'median_at_50_deg']
pooled = totals.loc['All', show]
after_capture = pooled.loc['Capture']
assert after_capture.loc[lstm, 'median_confirmation'] < after_capture.loc[ekf, 'median_confirmation']
assert (after_capture.loc[lstm, ['confirmed_by_50', 'inside_at_50']] <
        after_capture.loc[ekf, ['confirmed_by_50', 'inside_at_50']]).all()
pooled.round(2)
""")

code("""
summary[show].drop(index='All', level='scenario').round(2)
""")

markdown("""
### Initialization and odometry handover

Compare Vive and two-fix VLP starts on 50 paired segments. Row 0 is the anchor. The LSTMs first predict at row 19. At row 39 the incremental model uses rows 20–39 and the deployed model uses rows 15–39. The incremental inputs omit integrated encoder pose, so the two starts give identical predictions at both checkpoints. Zero paired separation still allows nonzero error against Vive.
""")

code("""
handover = read('handover_trace')
groups = ['row', 'method', 'start']
pose = ['x_m', 'y_m', 'heading_rad']
separation = ['paired_distance_mm', 'paired_angle_deg']
assert handover.segment.nunique() == 50 and handover.run.nunique() == 9
assert not handover.duplicated(groups + ['segment']).any()
assert handover.groupby(groups).size().eq(50).all()
assert set(handover.start) == {'Vive', 'Two-fix VLP'}
assert set(handover.method) == {'Odometry', 'Deployed LSTM', lstm, ekf}
assert len(handover) == 50 * 20
paired = handover.set_index(['row', 'method', 'segment', 'start']).sort_index()
difference = paired.xs('Vive', level='start')[pose] - paired.xs('Two-fix VLP', level='start')[pose]
distance = 1000*np.hypot(difference.x_m, difference.y_m)
angle = np.degrees(abs((difference.heading_rad + np.pi) % (2*np.pi) - np.pi))
for start in handover.start.unique():
    np.testing.assert_allclose(paired.xs(start, level='start')[separation],
                               np.column_stack([distance, angle]), atol=1e-8)
assert difference.xs(lstm, level='method').eq(0).all().all()
result = handover.groupby(groups)[errors + separation].median()
check_table(result, read('comparison_initialization_summary', index_col=groups))
result.round(2)
""")

markdown("""
## Fingerprint spacing on Vive-guided run 10

The three seed-42 fingerprint fits shared 304 stopping locations. The 528 CNC locations in the validation columns served as test points for the matched fits and as validation points for the archived model. All navigation runs start at row 0. The first table uses rows 20–319 with the original frozen LSTM.
""")

code("""
def grid_scores(name, labels, estimators, first_row):
    frames = read(name + '_trace')
    index = ['run', 'method', 'index']
    expected = pd.MultiIndex.from_product([sorted(labels), sorted(estimators), range(first_row, 320)], names=index)
    pd.testing.assert_index_equal(frames.set_index(index).sort_index().index, expected)
    result = scores(frames)
    saved = read(name + '_by_run', index_col=keys)
    assert saved[['position_mm_n', 'heading_deg_n']].eq(320 - first_row).all().all()
    check_table(result, saved[metrics])
    return result.swaplevel().sort_index()

cnc = read('grid_cnc', index_col='model')
grid = read('grid_fit_checks', index_col='spacing_mm').sort_index()
assert grid.index.tolist() == [25, 50, 100] and grid.seed.eq(seed).all()
assert grid.stopping_rows.eq(304).all() and cnc.validation_rows.eq(528).all()
np.testing.assert_array_equal(grid.training_rows, cnc.loc[[f'Matched {s}' for s in grid.index], 'training_rows'])
np.testing.assert_allclose(grid.restored_val_loss, grid.best_val_loss)
navigation = grid_scores('grid_navigation', cnc.index, ['Frozen LSTM', 'VLP'], 20)
table = cnc[['training_rows', 'validation_median_mm', 'validation_p90_mm']].rename(
    columns={'validation_median_mm': 'CNC median mm', 'validation_p90_mm': 'CNC P90 mm'})
for method in ['VLP', 'Frozen LSTM']:
    values = navigation.xs(method, level='method')
    table[method + ' mm'] = values.position_mm_median
    table[method + ' deg'] = values.heading_deg_median
table.round(2)
""")

markdown("""
The second table uses rows 21–319 for all three estimators. The navigation refit and spatial map stay fixed as the fingerprint spacing changes.
""")

code("""
grid_scores('grid_replay', grid.index, [lstm, ekf, 'VLP'], 21).rename_axis(['spacing_mm', 'method']).round(2)
""")

markdown("""
## Carrier amplitude perturbations on run 10

Each random noise level uses 30 sequences with independent multiplicative gains generated with seed 42. Take the median across sequences for each error statistic. These perturbations act on extracted amplitudes. The first table uses the row-zero start, archived fingerprint model and rows 21–319.
""")

code("""
def verify_draws(frame, level, draw, estimators):
    index = [level, 'method', draw]
    expected = pd.MultiIndex.from_product([[.02, .05, .10], sorted(estimators), range(30)], names=index)
    pd.testing.assert_index_equal(frame.set_index(index).sort_index().index, expected)

rss = read('comparison_rss_results')
assert len(rss) == 345
random_gain = rss[rss.condition == 'Random']
verify_draws(random_gain, 'fraction', 'draw', [lstm, ekf, 'VLP'])
rss_metrics = ['position_median_mm', 'position_p90_mm', 'heading_median_deg', 'heading_p90_deg']
rss_keys = ['fraction', 'method']
noise = random_gain.groupby(rss_keys)[rss_metrics].median()
check_table(noise, read('comparison_rss_random_summary', index_col=rss_keys))
noise.round(2)
""")

markdown("""
### Aligned 300-sample interval

For the original LSTM and VLP, odometry was aligned at row 19 and scoring used rows 19–318. The source tables record position errors in metres. The table below converts them to millimetres. A persistent 20% increase on L2 reduced the VLP position median and increased the fused position median.
""")

code("""
wp4 = Path('revision_round_1/analysis/outputs/WP4_source_gain_sensitivity')
replicates = pd.read_csv(wp4 / 'random_gain_replicates.csv')
assert replicates.samples.eq(300).all()
verify_draws(replicates, 'sigma_fraction', 'replicate', ['LSTM fusion', 'VLP only'])
aligned_keys = ['sigma_fraction', 'method']
aligned_metrics = ['position_median_m', 'position_p90_m', 'heading_median_deg', 'heading_p90_deg']
aligned = replicates.groupby(aligned_keys)[aligned_metrics].median()
saved = pd.read_csv(wp4 / 'random_gain_summary.csv', index_col=aligned_keys)
check_table(aligned, saved[aligned_metrics])
systematic = pd.read_csv(wp4 / 'systematic_gain_results.csv', index_col=['condition', 'method'])
fixed = systematic.loc[['baseline', 'L2 -20%', 'L2 +20%'], aligned_metrics]
change = fixed.loc['L2 +20%'] - fixed.loc['baseline']
assert change.loc['VLP only', 'position_median_m'] < 0 < change.loc['LSTM fusion', 'position_median_m']
random_rows = aligned.rename(index=lambda s: f'Random {s:.0%}', level=0).rename_axis(['condition', 'method'])
aligned_table = pd.concat([fixed, random_rows])
aligned_table[aligned_metrics[:2]] *= 1000
aligned_table.columns = rss_metrics
aligned_table.round(2)
""")

markdown("""
## Reference sensitivity across the ten folds

Only the scoring transformation changes. Initial poses, inputs, maps and weights remain fixed. Transposing the registration swaps the incremental LSTM and the 20-step solve at ranks four and five for mean position P90. The rankings for mean position median and both heading measures stay fixed. The first two columns give the mean run position medians.
""")

code("""
registration = read('reference_folds_by_run', index_col=keys)
saved = read('reference_folds_means', index_col='method')

def rescore(prefix):
    columns = [prefix + '_' + metric for metric in metrics]
    frame = registration[columns]
    if prefix == 'archived':
        check_table(frame, folds.add_prefix('archived_'))
    result = frame.groupby(level='method').mean()
    check_table(result, saved[columns])
    check_table(result.rank().add_suffix('_rank'), saved[[col + '_rank' for col in columns]])
    return result.set_axis(metrics, axis=1)

archived, transposed = rescore('archived'), rescore('transposed')
changed = archived.rank().ne(transposed.rank())
assert changed.sum().sum() == 2
assert set(changed.index[changed.position_mm_p90]) == {lstm, '20-step solve'}
offsets = read('reference_folds_offsets', index_col='run')
np.testing.assert_allclose(offsets.fit_delta_norm_mm, np.hypot(offsets.fit_delta_x_mm, offsets.fit_delta_y_mm))
position = pd.DataFrame({
    'archived_mm': archived.position_mm_median, 'transposed_mm': transposed.position_mm_median,
    'P90_mm': archived.position_mm_p90, 'transposed_P90_mm': transposed.position_mm_p90,
    'P90_rank': archived.position_mm_p90.rank().astype(int),
    'transposed_rank': transposed.position_mm_p90.rank().astype(int)})
position.sort_values('P90_rank').round(3)
""")

markdown("""
### Reference heading shifts on the nine trial recordings

The zero-shift column reproduces the mean run median heading errors from paired replay. Each shifted column uses the same predictions.
""")

code("""
yaw = read('comparison_yaw_by_run', index_col=keys+['shift']).heading_deg.unstack('shift')
assert yaw.columns.tolist() == [-2, 0, 2] and np.isfinite(yaw).all().all()
check_table(yaw[[0]].rename(columns={0: 'heading_deg_median'}).rename_axis(columns=None),
            runs.loc[list(selected), ['heading_deg_median']])
yaw.groupby(level='method').mean().round(2)
""")


def build():
    """Evaluate the cells in order and save complete, reproducible text tables."""
    namespace = {}
    count = 0
    for number, cell in enumerate(notebook.cells, 1):
        cell.id = f"comparison-{number:02d}"
        if cell.cell_type != "code":
            continue
        count += 1
        label = f"<supplement cell {number}>"
        tree = ast.parse(cell.source, filename=label)
        last = tree.body.pop()
        assert isinstance(last, ast.Expr)
        exec(compile(tree, label, "exec"), namespace)
        table = eval(compile(ast.Expression(last.value), label, "eval"), namespace)
        cell.execution_count = count
        cell.outputs = [nb.v4.new_output("execute_result", execution_count=count,
                                        data={"text/plain": table.to_string()})]
    nb.validate(notebook)
    nb.write(notebook, HERE / "round2_supplement.ipynb")


if __name__ == "__main__":
    os.chdir(HERE)
    build()
