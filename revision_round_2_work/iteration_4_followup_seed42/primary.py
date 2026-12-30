"""Publish a provisional ten-run comparison only after all 40 primary fits pass."""
from pathlib import Path
import os,json,sys,time,fcntl

root=Path(__file__).resolve().parent
os.chdir(root)
def ready():
    jobs=json.loads(Path('jobs.json').read_text())
    group=[j for j in jobs if j[0]==42 and j[1]]
    assert len(group)==40
    for job in group:
        p=Path('status','_'.join(map(str,job))+'.json')
        if not p.is_file() or not json.loads(p.read_text())['complete']:return False
    return True

def publish():
    import pandas as pd
    import numpy as np
    labels={'full':'Full LSTM','incremental':'Incremental LSTM','no_vlp_heading':'No-course LSTM','vlp_only':'VLP-only LSTM'}
    frames=[pd.read_csv('filter_fold_trace.csv')]
    for fold in range(1,11):
        for v,label in labels.items():
            info=json.loads(Path(f'status/42_{fold}_{v}.json').read_text())
            f=pd.read_csv(info['results'])
            assert f.run.eq(fold).all()
            frames.append(f.assign(method=label))
    every=pd.concat(frames,ignore_index=True)
    assert not every.duplicated(['method','run','index']).any()
    assert len(every)==8*12976 and every.groupby(['run','index']).size().eq(8).all()
    metrics=['position_mm','heading_deg']
    assert np.isfinite(every[metrics]).all().all()
    runs=every.groupby(['method','run'])[metrics]
    scores=runs.median().add_suffix('_median').join(runs.quantile(.9).add_suffix('_p90'))
    avg=scores.groupby('method').mean().sort_values(['position_mm_median','heading_deg_median'])
    avg.to_csv('primary_means.csv')
    prev=pd.read_csv('../iteration_4_followup/comparison_fold_means.csv',index_col='method')
    report=['# Primary ten-run comparison','','Mean of run medians and 90th percentiles. Change is relative to the previous ten-run analysis. Replay and final checks are reported separately.','',
    '| Method | Position mm | P90 mm | Heading deg | P90 deg | Position change mm |','|---|---:|---:|---:|---:|---:|']
    for m,s in avg.iterrows():
        d=s.position_mm_median-prev.loc[m,'position_mm_median']
        report.append(f'| {m} | {s.position_mm_median:.2f} | {s.position_mm_p90:.2f} | {s.heading_deg_median:.2f} | {s.heading_deg_p90:.2f} | {d:+.2f} |')
    tmp=Path(f'.primary-{os.getpid()}')
    tmp.write_text('\n'.join(report)+'\n')
    tmp.replace('PRIMARY.md')
if __name__=='__main__':
    while not ready():
        if '--watch' not in sys.argv:sys.exit('Waiting for 40 verified primary fits')
        time.sleep(60)
    publish()
