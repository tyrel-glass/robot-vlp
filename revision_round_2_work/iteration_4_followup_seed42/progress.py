"""Report queue health and forecast wall time from completed fits and live epoch rates."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from statistics import mean,median
import sys,os,time,json,fcntl
root=Path(__file__).resolve().parent
os.chdir(root)
def stamp(t):
    return datetime.fromtimestamp(t,ZoneInfo('Pacific/Auckland')).strftime('%d %b %H:%M %Z')
def read(p):
    return json.loads(p.read_text()) if p.exists() else {}
def running():
    with open('training.lock','a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
        return False
def report():
    now=time.time()
    jobs=read(Path('jobs.json'))
    states=[read(Path('status','_'.join(map(str,j))+'.json')) for j in jobs]
    done=[s for s in states if s.get('complete')]
    active=[s for s in states if s and not s['complete']]
    pipe=read(Path('pipeline.json'))
    live=running()
    phase=pipe.get('phase','Training')
    if not live and phase!='Verified':phase='Queue stopped, check logs'
    lines=['# Seed 42 rerun', '',stamp(now)+'  ',f'{phase} · {len(done)}/{len(jobs)} fits verified.','']
    for key,desc in [('primary','Primary cross-validation'),('refit','Frozen replay refits')]:
        group=[s for (seed,fold,v),s in zip(jobs,states) if key==('refit' if fold==0 else 'primary')]
        lines.append(f"- {desc} {sum(bool(s.get('complete')) for s in group)}/{len(group)}")
    for s in active:
        age=int(now-s['updated'])
        lines.append(f"- {s['job']} at epoch {s['epoch']}, best {s.get('best_epoch',0)}, updated {age}s ago"+(' (check for stall)' if age>180 else ''))
    if done:
        lines+=['',f"Mean epochs per completed fit {mean(s['epoch'] for s in done):.0f}. Reached cap {sum(s['epoch']==500 for s in done)}."]
    rates=[(s['updated']-s['started'])/s['epoch'] for s in active+done if s['epoch']>=10]
    if rates and len(done)<len(jobs) and live:
        rate=median(rates)
        def estimate(prior):
            left=0
            for (_,_,v),s in zip(jobs,states):
                if s.get('complete'):continue
                sample=[d['epoch'] for d in done if d['variant']==v]
                avg=(sum(sample)+3*prior)/(len(sample)+3)
                epochs=min(500,max(avg,s.get('best_epoch',0)+50))
                left+=max(0,epochs-s.get('epoch',0))*rate+7
            return left/3
        lo,hi=estimate(185)*.90+300,estimate(325)*1.14+1200
        lines+=['',f"Median {rate:.2f} seconds/epoch. Approximate finish {stamp(now+lo)} to {stamp(now+hi)}.",
                'Projection uses three workers and observed stopping epochs by variant, with a 185–325 epoch starting estimate. Early stopping and machine load can shift this range.']
    if len([s for s in done if s['seed']==42 and s['fold']])==40:
        if not Path('PRIMARY.md').exists():
            from primary import publish
            publish()
        lines+=['','[Primary comparison](PRIMARY.md)']
    if pipe:lines+=['',f"Postprocessing updated {stamp(pipe['updated'])}.",pipe.get('error','')]
    return '\n'.join(lines)+'\n'
if __name__=='__main__':
    while True:
        body=report()
        tmp=Path(f'.progress-{os.getpid()}')
        tmp.write_text(body)
        tmp.replace('PROGRESS.md')
        if '--watch' not in sys.argv or not running():
            print(body)
            break
        time.sleep(60)
