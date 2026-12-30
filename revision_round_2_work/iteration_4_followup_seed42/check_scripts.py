"""Exercise the scoring scripts on previous fits in a disposable, separate directory."""
from pathlib import Path
import os, shutil,sys,subprocess,tempfile
root=Path(__file__).resolve().parent
old=root.parent/"iteration_4_followup"
with tempfile.TemporaryDirectory(dir=root.parent,prefix=".check42-") as folder:
    stage=Path(folder)
    for f in ['comparison.py','secondary.py','handover.py','training_drift.py','extend_pairs.py','reference_check_folds.py','held_support.csv','filter_fold_trace.csv']:
        shutil.copyfile(root/f,stage/f)
    for p in (old/'folds/2026').glob('*/*'):
        dest=stage/'folds/42'/p.parent.name/p.name.replace('e222','e500')
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.symlink_to(p)
    (stage/'fits').symlink_to(old/'fits')
    (stage/'baseline').symlink_to(root/'baseline')
    shutil.copytree(root/'manuscript',stage/'manuscript')
    env=dict(os.environ,TF_NUM_INTRAOP_THREADS='1',TF_NUM_INTEROP_THREADS='1',OMP_NUM_THREADS='1',
             OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',MPLCONFIGDIR=str(root/'.mpl'),MPLBACKEND='Agg')
    failures=[]
    for script in ['comparison','training_drift','handover','extend_pairs','reference_check_folds']:
        if script!='comparison' and sys.argv[1:] and script not in sys.argv[1:]:continue
        with (root/'logs'/f'check_{script}.log').open('w') as log:
            ret=subprocess.run([sys.executable,'-Bu',script+'.py'],cwd=stage,env=env,stdout=log,stderr=subprocess.STDOUT)
        print(script,ret.returncode,flush=True)
        if ret.returncode:failures.append(script)
        if script=='comparison':ret.check_returncode()
    if failures:raise SystemExit(f'Failed checks {failures}')
