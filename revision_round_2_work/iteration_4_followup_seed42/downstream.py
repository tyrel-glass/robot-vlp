"""Run dependent analyses only once the entire training queue is verified."""
from pathlib import Path
import csv, os, time, json, subprocess, sys
root=Path(__file__).resolve().parent
os.chdir(root)
env=dict(os.environ,PYTHONHASHSEED='42',TF_NUM_INTRAOP_THREADS='1',TF_NUM_INTEROP_THREADS='1',
         OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',OMP_NUM_THREADS='1',
         MPLCONFIGDIR=str(root/'.mpl'),MPLBACKEND='Agg',XDG_CACHE_HOME=str(root/'.cache'))
log=[]
def update(phase,error=''):
    tmp=Path('pipeline.tmp')
    tmp.write_text(json.dumps(dict(phase=phase,updated=time.time(),completed=log,error=error),indent=2))
    tmp.replace('pipeline.json')
def run(label,*args):
    update(label)
    print(time.ctime(),label,flush=True)
    path=Path('logs')/('post_'+'_'.join(args).replace('.py','')+'.log')
    start=time.time()
    with path.open('w') as out:
        subprocess.run([sys.executable,'-Bu',*args],stdout=out,stderr=subprocess.STDOUT,env=env,check=True)
    log.append(dict(stage=label,elapsed=time.time()-start,log=str(path)))
def main():
    jobs=json.loads(Path('jobs.json').read_text())
    expected={(42,fold,v) for fold in range(11) for v in ('full','incremental','no_vlp_heading','vlp_only')}
    assert len(jobs)==len(expected) and set(map(tuple,jobs))==expected
    for job in jobs:
        info=json.loads(Path('status','_'.join(map(str,job))+'.json').read_text())
        assert info['complete'] and all(Path(info[k]).is_file() for k in ['results','model','history'])
    run('Model selection from ten held-out runs','comparison.py')
    with open('comparison_selection.csv') as src:
        chosen=next(csv.DictReader(src))
    assert chosen['ekf']=='Spatial EKF'
    mode={'Full LSTM':'full','Incremental LSTM':'incremental','No-course LSTM':'no_vlp_heading',
          'VLP-only LSTM':'vlp_only'}[chosen['lstm']]
    run('Replay and paired bootstrap','extend_pairs.py')
    run('Initialization and handover','handover.py')
    run('Drift and model checks','training_drift.py')
    run('Reference sensitivity','reference_check_folds.py')
    run('Matched captures','recovery42.py',mode)
    run('Survey grid verification','grid42.py','verify')
    run('Grid sensitivity','grid42.py','replay',mode)
    run('Signal sensitivity','rss42.py','replay',mode)
    run('Cross-checks and summary','summarize.py')
    update('Verified')
    print(time.ctime(),'Results in RESULTS.md',flush=True)
if __name__=='__main__':
    try:main()
    except BaseException as exc:
        update('Failed',repr(exc))
        raise
