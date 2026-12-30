"""Replay the live handover on the existing 50 paired initialization segments."""
import sys
sys.dont_write_bytecode = True
from comparison import LSTMS
from secondary import e, here, np, pd, r, spatial_fit, tf

TURN = "encoder_heading_change_rad"
STEP = "encoder_location_change"
COURSE, CHANGE = "vlp_heading_hist_rad", "vlp_heading_change_rad"
STARTS = ("Vive", "Two-fix VLP")
CHECKPOINTS = (0, 19, 39)


def inputs(raw, segment):
    """Keep only the two-fix VLP history, subsequent fixes and motion increments."""
    i = segment.initialization_index
    assert i == segment.raw_start_index + 1 and i >= 2
    assert i + 39 <= segment.evaluation_end_index
    assert raw.loc[0, TURN] == 0
    data = raw.loc[i-1:i+39, e.vlp + [TURN, STEP]].copy()
    f = r.derive_vlp_angles(data).iloc[1:].reset_index(drop=True)
    # The incoming move has already ended at the anchor. No earlier course exists.
    assert np.isnan(f.loc[0, CHANGE])
    f.loc[0, [CHANGE, TURN, STEP]] = 0.
    assert len(f) == 40 and np.isfinite(f.to_numpy()).all()
    np.testing.assert_allclose(f[COURSE], raw.loc[i:i+39, COURSE], atol=1e-6)
    np.testing.assert_allclose(f.loc[1:, CHANGE], raw.loc[i+1:i+39, CHANGE], atol=1e-6)
    return f


def spatial(f, start, q, field, cov):
    # Same spatial EKF as the paired replay, with explicit start and no truth columns.
    ekf = r.PoseEKF(start, initial_covariance=np.zeros((3, 3)))
    states = [ekf.state.copy()]
    for step, turn, x, y in f[[STEP, TURN] + e.vlp].to_numpy()[1:]:
        ekf.predict(step, turn, q['turn' if abs(turn) >= r.TURN_THRESHOLD_RAD else 'straight'])
        ekf.update(np.array([x, y]) - field(ekf.state[:2]), cov)
        states.append(ekf.state.copy())
    return np.array(states)


def predict(model, windows):
    p, h = model(windows, training=False)
    return np.column_stack([p, np.arctan2(h[:, 0], h[:, 1])])


def recurrent(features, model, mode=None):
    """Batch independent windows, growing from 20 through 25 for the live model."""
    poses = np.full((*features.shape[:2], 3), np.nan)
    for k in range(19, features.shape[1]):
        width = 20 if mode else min(25, k+1)
        window = features[:, k+1-width:k+1].copy()
        if mode=='vlp_only':
            window[:, :, 4:] = 0
        if mode=='no_vlp_heading':
            window[:, :, 2:4] = 0
        if mode=='incremental':
            window[:, :, 5:] = 0
            np.testing.assert_array_equal(window[::2], window[1::2])
        poses[:, k] = predict(model, window)
    return poses


def errors(a, b):
    return (1000*np.linalg.norm(a[..., :2]-b[..., :2], axis=-1),
            np.degrees(abs(r.wrap_angle(a[..., 2]-b[..., 2]))))


def check_live(model):
    # Independent check against unmodified live logs, never used as replay inputs.
    frames, logged = [], []
    for path, files in r.LIVE_FILES.items():
        name = path + " / LSTM-controlled"
        frames.append(e.live[name].loc[:39, r.RNN_FEATURES].to_numpy(np.float32))
        raw = pd.read_csv(e.ROOT / 'notebooks/exploratory' / files['LSTM-controlled'])
        logged.append(np.column_stack([raw.rnn_x, raw.rnn_y, np.deg2rad(raw.rnn_heading)])[19:40])
    diff = errors(recurrent(np.stack(frames), model)[:, 19:], np.stack(logged))
    print('Live rows 19-39, max discrepancy (mm, deg)', *(v.max() for v in diff))
    assert all(v.max() < .001 for v in diff)


def main():
    segments = pd.read_csv(e.ROUND1 / 'outputs/WP5_initialization/segment_definitions.csv')
    assert len(segments) == segments.segment_id.nunique() == 50 and segments.run.nunique() == 9
    q, _ = r.estimate_covariances([e.runs[i] for i in e.FIT])
    field, cov = spatial_fit(e.FIT)
    _, deployed = e.load_archived()
    check_live(deployed)
    models = {v:tf.keras.models.load_model(here / f'fits/{v}.keras', compile=False) for v in LSTMS}
    features, odometry, ekfs, truth = [], [], [], []
    for seg in segments.itertuples():
        raw = e.live[seg.run]
        f = inputs(raw, seg)
        i = seg.initialization_index
        ref = raw.loc[i:i+39, e.truth].to_numpy(float)
        truth.append(ref)
        vlp = f.loc[0, e.vlp + [COURSE]].to_numpy(float)
        np.testing.assert_allclose(errors(vlp, ref[0]),
                                   [1000*seg.vlp_initial_position_error_m, seg.vlp_initial_heading_error_deg])
        for start in (ref[0], vlp):
            frame = r.reintegrate_encoder_pose(f, start)
            assert not set(frame).intersection(e.truth)
            features.append(frame[r.RNN_FEATURES].to_numpy(np.float32))
            odometry.append(frame[e.enc].to_numpy(float))
            ekfs.append(spatial(f, start, q, field, cov))
    x = np.stack(features)
    np.testing.assert_array_equal(x[::2, :, :5], x[1::2, :, :5])
    estimates = {'Odometry': np.stack(odometry), 'Spatial EKF': np.stack(ekfs),
                 'Deployed LSTM': recurrent(x, deployed),
                 **{LSTMS[v]:recurrent(x,m,mode=v) for v,m in models.items()}}
    inc = estimates['Incremental LSTM'][:, 19:]
    np.testing.assert_array_equal(inc[::2], inc[1::2])
    records = []
    for method, poses in estimates.items():
        for k in CHECKPOINTS:
            if k == 0 and method.endswith('LSTM'):
                continue
            pair = poses[:, k].reshape(50, 2, 3)
            assert np.isfinite(pair).all()
            gap_mm, gap_deg = errors(pair[:, 0], pair[:, 1])
            for j, start in enumerate(STARTS):
                mm, deg = errors(pair[:, j], np.stack(truth)[:, k])
                records.append(pd.DataFrame(dict(
                    segment=segments.segment_id, run=segments.run, source_row=segments.initialization_index+k,
                    row=k, method=method, start=start, x_m=pair[:, j, 0], y_m=pair[:, j, 1],
                    heading_rad=pair[:, j, 2], position_mm=mm, heading_deg=deg,
                    paired_distance_mm=gap_mm, paired_angle_deg=gap_deg)))
    trace = pd.concat(records, ignore_index=True)
    assert not trace.isna().any().any()
    grouped = trace.groupby(['row', 'method', 'start'], sort=False)
    assert grouped.size().eq(50).all()
    table = grouped[['position_mm', 'heading_deg', 'paired_distance_mm', 'paired_angle_deg']].median()
    trace.to_csv(here / 'handover_trace.csv', index=False)
    table.to_csv(here / 'handover_summary.csv')
    print(table.round(4).to_string())


if __name__ == '__main__':
    main()
