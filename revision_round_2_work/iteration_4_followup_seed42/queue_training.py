from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,sys,subprocess,fcntl,time,json
from itertools import product
root=Path(__file__).resolve().parent
os.chdir(root)
for name in ['status','logs','fits','folds','.mpl','manuscript/supplement/figures']:
    Path(name).mkdir(parents=True,exist_ok=True)
lock=open('training.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
Path('queue.pid').write_text(str(os.getpid()))
variants=['full','incremental','no_vlp_heading','vlp_only']
jobs=list(product([42],range(1,11),variants))+list(product([42],[0],variants))
Path('jobs.json').write_text(json.dumps(jobs))
def run(job):
    key='_'.join(map(str,job))
    status=Path('status',key+'.json')
    if status.exists():
        s=json.loads(status.read_text())
        if s['complete'] and all(Path(s[k]).is_file() for k in ['model','history','results']):return True
    print(f'{time.ctime()} start {key}',flush=True)
    env=dict(os.environ,PYTHONHASHSEED=str(job[0]),TF_DETERMINISTIC_OPS='1',TF_NUM_INTRAOP_THREADS='1',TF_NUM_INTEROP_THREADS='1',
             OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MPLCONFIGDIR=str(root/'.mpl'),MPLBACKEND='Agg')
    with open(f'logs/{key}.log','w') as log:
        result=subprocess.run([sys.executable,'-Bu','train.py',*map(str,job)],env=env,stdout=log,stderr=subprocess.STDOUT)
    print(f'{time.ctime()} exit {key} {result.returncode}',flush=True)
    return result.returncode==0
with ThreadPoolExecutor(max_workers=3) as pool:
    ok=list(pool.map(run,jobs))
if not all(ok):sys.exit(1)
print(time.ctime(),'Training complete',flush=True)
subprocess.run([sys.executable,'-Bu','downstream.py'],check=True)
