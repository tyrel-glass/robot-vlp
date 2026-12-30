from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'iteration_2'))
import evaluate_iteration as e
from evaluate_iteration import np, pd, r, tf
e.OUT = here
model = tf.keras.models.load_model(here / 'fits/incremental.keras', compile=False)
_, field, cov = e.spatial_calibration()
q, _ = r.estimate_covariances([e.runs[i] for i in e.FIT])
_, events = r.select_stress_events([c for name,f in e.live.items() for c in e.motion_candidates(f,name) if c['pre_splice_index'] >= 20], e.PROTOCOL)
events.to_csv(here/'recovery_events.csv',index=False)
rows = []
traces = []

def estimates(f):
    x, _, ix = e.arrays(f,'incremental')
    keep = ix >= 21
    p, h = model(x[keep], training=False)
    a = np.full((len(f),3), np.nan)
    a[ix[keep]] = np.column_stack((p,np.arctan2(h[:,0],h[:,1])))
    return {"Incremental LSTM":a, "Spatial EKF":e.spatial_ekf(f,q,cov,field)}

for name, raw in e.live.items():
    frame = r.derive_vlp_angles(raw.copy())
    nominal = estimates(frame)
    for event in events[events.run == name].itertuples():
        spliced, start = r.build_spliced_live_frame(frame, event.pre_splice_index,event.source_index,e.PROTOCOL)
        assert start >= 21
        for condition, f, out in [('Nominal',frame,nominal),('Capture',spliced,estimates(spliced))]:
            for method,a in out.items():
                first = event.source_index if condition == 'Nominal' else start
                ix = np.arange(first, first + 50)
                trace = e.record(f,a[ix],ix,name,method)
                traces.append(trace.assign(event=event.event_id, scenario=event.scenario, condition=condition))
                ok, first, *_ = r.recovery_result(trace.position_mm.to_numpy()/1000,trace.heading_deg.to_numpy(),e.PROTOCOL)
                rows.append([event.event_id,event.scenario,condition,method,ok,first+4 if ok else np.nan,trace.position_mm.iloc[-1],trace.heading_deg.iloc[-1]])
t = pd.DataFrame(rows,columns=['event','scenario','condition','method','recovered','confirmation_offset','horizon_position_mm','horizon_heading_deg'])
assert len(t)==600 and t.groupby(['scenario','condition','method']).size().eq(50).all()
t.to_csv(here/'recovery_results.csv',index=False)
pd.concat(traces).to_csv(here/'recovery_trace.csv',index=False)
print(t.groupby(['scenario','condition','method']).agg(n=('recovered','sum'),mm=('horizon_position_mm','median'),deg=('horizon_heading_deg','median')).to_string())
