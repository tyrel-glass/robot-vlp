"""Verify new fits, held runs and matched controls. No manuscript files are edited."""
from pathlib import Path
from hashlib import sha256
import os,json
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent
os.chdir(root)
old=root.parent/'iteration_4_followup'
data=Path('manuscript/supplement/data')
labels={'full':'Full LSTM','incremental':'Incremental LSTM','no_vlp_heading':'No-course LSTM','vlp_only':'VLP-only LSTM'}
metrics=['position_mm_median','position_mm_p90','heading_deg_median','heading_deg_p90']
filters=['Position EKF','Spatial EKF','20-step solve','Spatial 20-step solve']
def read(p):
    return json.loads(Path(p).read_text())
def check_training():
    stats,rows=[],[]
    jobs=read('jobs.json')
    assert len(jobs)==44 and set(map(tuple,jobs))=={(42,f,v) for f in range(11) for v in labels}
    expected=pd.read_csv('held_support.csv').groupby('run').size()
    assert expected.sum()==12976
    for seed,fold,v in jobs:
        s=read(f'status/{seed}_{fold}_{v}.json')
        assert s['complete'] and (s['seed'],s['fold'],s['variant'])==(seed,fold,v)
        val=fold%10+1 if fold else 9
        fit=[k for k in range(1,11) if k not in (fold,val)] if fold else list(range(1,9))
        assert s['fit_runs']==fit and s['stop_run']==val
        assert s['train_n']==expected.loc[fit].sum() and s['valid_n']==expected[val]
        hist=pd.read_csv(s['history'])
        np.testing.assert_array_equal(hist.epoch,np.arange(s['epoch']))
        assert hist.val_loss.idxmin()+1==s['best_epoch']
        assert s['epoch']==min(s['best_epoch']+50,500)
        np.testing.assert_allclose(hist.val_loss.min(),s['restored_loss'],rtol=2e-5,atol=1e-7)
        stats.append(dict(**s,cap=s['epoch']==500,sha256=sha256(Path(s['model']).read_bytes()).hexdigest()))
        if not fold:continue
        t=pd.read_csv(s['results'])
        assert len(t)==expected[fold] and t.run.eq(fold).all() and t.method.eq('LSTM '+v).all()
        np.testing.assert_array_equal(t['index'],np.arange(21,21+len(t)))
        err=t[['position_mm','heading_deg']]
        assert np.isfinite(err).all().all()
        rows.append([seed,labels[v],fold,*np.quantile(err,[.5,.9],axis=0).T.ravel()])
    stats=pd.DataFrame(stats)
    stats.to_csv('training_epochs.csv',index=False)
    runs=pd.DataFrame(rows,columns=['seed','method','run']+metrics)
    means=runs.groupby('method')[metrics].mean()
    primary=pd.read_csv('comparison_fold_means.csv',index_col=0)
    np.testing.assert_allclose(means,primary.loc[means.index],atol=1e-9)
    wide=runs.pivot(index='run',columns='method',values='position_mm_median')
    gaps=(wide['Full LSTM']-wide['Incremental LSTM']).rename('full_minus_incremental_mm')
    assert len(gaps)==10 and gaps.notna().all()
    gaps.to_csv('full_minus_incremental_mm.csv')
    drift=pd.read_csv(data/'training_drift_held.csv')
    drift.groupby(['run','outside_xy'])[['full_mm','incremental_mm']].median().to_csv('drift_by_range.csv')
    return stats,gaps,primary

def compare(oldfile,newfile,name):
    prev=pd.read_csv(oldfile,index_col='method')[metrics]
    curr=pd.read_csv(newfile,index_col='method')[metrics]
    assert set(curr.index)==set(prev.index)
    stable=curr.index.difference(labels.values())
    np.testing.assert_allclose(curr.loc[stable],prev.loc[stable],atol=1e-5,rtol=0)
    diff=curr-prev
    out=pd.concat({'previous':prev,'current':curr,'change':diff},axis=1)
    out.to_csv(name+'_comparison.csv')
    return curr,diff

def table(frame):
    rows=['| '+' | '.join(map(str,frame.columns))+' |','|'+'---|'*len(frame.columns)]
    for vals in frame.itertuples(index=False,name=None):
        rows.append('| '+' | '.join(f'{v:.2f}' if isinstance(v,float) else str(v) for v in vals)+' |')
    return '\n'.join(rows)

def main():
    from primary import publish
    publish()
    epochs,gaps,primary=check_training()
    interim=pd.read_csv('primary_means.csv',index_col='method')
    np.testing.assert_allclose(primary,interim.loc[primary.index,primary.columns],atol=1e-9)
    current,delta=compare(old/'comparison_fold_means.csv','comparison_fold_means.csv','fold')
    live,change=compare(root/'baseline/data/extended_pairs_means.csv',data/'extended_pairs_means.csv','live')
    lstm,ekf=pd.read_csv('comparison_selection.csv').iloc[0]
    assert lstm==primary.loc[list(labels.values())].sort_values([metrics[0],metrics[2]]).index[0]
    assert ekf==primary.loc[filters].sort_values([metrics[0],metrics[2]]).index[0]
    pairs=pd.read_csv(data/'extended_pairs_by_run.csv',index_col=[0,1])
    assert len(pairs)==108
    draws=np.random.default_rng(42).integers(0,9,(10000,9))
    diff=(pairs.loc[lstm]-pairs.loc[ekf]).to_numpy()
    intervals=pd.read_csv('comparison_live_intervals.csv',index_col=0)
    np.testing.assert_allclose(intervals.loc[metrics],np.column_stack([diff.mean(0),np.quantile(diff[draws].mean(1),[.025,.975],axis=0).T]),atol=1e-9)
    hand=pd.read_csv('handover_summary.csv',index_col=['row','method','start'])
    ref=pd.read_csv(old/'handover_summary.csv',index_col=['row','method','start'])
    keep=ref[ref.index.get_level_values('method')!='Incremental LSTM']
    np.testing.assert_allclose(hand.loc[keep.index],keep,atol=1e-5,rtol=0)
    cap=pd.read_csv('recovery42/extended_capture_summary.csv')
    pooled=cap[cap.scenario=='All']
    assert len(pooled)==8 and pooled.events.eq(150).all() and lstm in set(pooled.method)
    grid=pd.read_csv('grid42/grid_cnc.csv')
    assert len(grid)==4 and grid.validation_rows.eq(528).all()
    assert lstm in set(pd.read_csv('grid42/grid_replay_by_run.csv').method)
    wp=Path('rss42/WP4_source_gain_sensitivity')
    assert read(wp/'reported_sensitivity_provenance.json')['random_seed']==42
    assert read('rss42/replay_provenance.json')['random_seed']==42
    rss=pd.read_csv(wp/'random_gain_summary.csv')
    assert len(rss)==6 and len(pd.read_csv('rss42/rss_results.csv'))==345
    def positions(a,b):
        z=a[metrics].copy()
        z.columns=['Position mm','P90 mm','Heading deg','P90 deg']
        z['Position change mm']=b[metrics[0]]
        return table(z.sort_values('Position mm').reset_index())
    report=['# Seed 42 results','',
        f"Verified {len(epochs)} fits. {epochs.cap.sum()} reached the 500-epoch cap. Median duration was {epochs.epoch.median():.1f} epochs. Each fit restored its lowest validation loss. In {((epochs.fold>0) & (epochs.best_epoch>222)).sum()} of the 40 cross-validation fits the best epoch was later than 222.",
        f"The ten-fold comparison selected {lstm} and {ekf}. Changes below are relative to the archived pre-rerun estimates. Both the seed and stopping rule changed, so differences cannot be attributed to either alone.",
        '## Ten Vive-guided runs',positions(current,delta),
        f"At seed 42 the incremental model had lower median position error in {(gaps>0).sum()}/10 folds. The mean full minus incremental difference was {gaps.mean():.2f} mm and {gaps.drop(4).mean():.2f} mm excluding run 4.",
        '## Nine recorded trials',positions(live,change),
        f'### {lstm} minus {ekf} with paired 95% intervals',table(intervals.reset_index()),
        '## Capture',table(pooled[['condition','method','confirmed_by_50','inside_at_50','median_at_50_mm','median_at_50_deg']]),
        '## Handover',table(hand.reset_index().query("method in @methods",local_dict={'methods':[lstm,ekf,'Deployed LSTM','Odometry']})[['row','method','start','position_mm','heading_deg']]),
        '## Survey spacing',table(grid[['model','training_rows','validation_median_mm','validation_p90_mm']]),
        '## Archived model with new random RSS draws',table(rss.assign(position_median_mm=rss.position_median_m*1000)[['sigma_fraction','method','position_median_mm','heading_median_deg']]),
        'The original physical controller and trajectories remain unchanged. See the CSVs and stage logs for further checks.']
    Path('RESULTS.tmp').write_text('\n\n'.join(report)+'\n')
    Path('RESULTS.tmp').replace('RESULTS.md')
    print('All checks passed.')
if __name__=='__main__':main()
