raise SystemExit("Superseded by comparison.py and update_manuscript.py for the expanded evaluation.")
from pathlib import Path
import pandas as pd
import numpy as np
import re
here=Path(__file__).resolve().parent
src=here/'manuscript/source'
variants={'Full input':'full','Incremental':'incremental','No VLP course':'no_vlp_heading','VLP only':'vlp_only'}
fits={name:pd.read_csv(here/f'fits/{key}_replay.csv').set_index('run') for name,key in variants.items()}
raw=fits['Full input']
offset=pd.read_csv(here/'fits/offset_replay.csv').set_index('run')
recovery=pd.read_csv(here/'recovery_results.csv')
folds=[]
for seed in (2026,2027,2028):
    files=sorted((here/f'folds/{seed}/results').glob('*_trace.csv'))
    assert len(files)==20
    t=pd.concat([pd.read_csv(f) for f in files])
    t['seed']=seed
    folds.append(t)
fold=pd.concat(folds)
ekf=pd.read_csv(here/'spatial_fold_trace.csv')
g=pd.concat([fold[fold.seed==2026],ekf])
def average(frame):
    return frame.groupby(['method','run'])[['position_mm','heading_deg']].agg(['median',lambda x:x.quantile(.9)]).groupby(level=0).mean()
fold_scores=average(g)
seed_scores=fold.groupby(['seed','method','run']).position_mm.median().groupby(level=[0,1]).mean().unstack()
seed_scores.to_csv(here/'seed_position.csv')
assert all(len(v) == 9 and v['n'].eq(299).all() for v in [*fits.values(),offset])
assert fold.groupby(['seed','method']).run.nunique().eq(10).all()
assert fold['index'].min()==21
assert not fold.duplicated(['seed','method','run','index']).any()
assert len(recovery)==600 and recovery.groupby(['condition','scenario','method']).size().eq(50).all()

n = recovery.groupby(['scenario','method','condition']).recovered.sum()
h = recovery[recovery.condition=='Capture'].groupby(['scenario','method'])[['horizon_position_mm','horizon_heading_deg']].median()
def line(values):
    return '&'.join(map(str,values))+chr(92)*2+'\n'
def table_body(s,label,rows):
    a=s.index(r'\midrule',s.index(r'\label{tab:'+label+'}'))+len(r'\midrule')
    b=s.index(r'\bottomrule',a)
    return s[:a]+'\n'+rows+s[b:]
p=src/'additional_analysis.tex'
s=p.read_text()
a=s.index(r'\subsection{Matched input ablations}')
b=s.index(r'\subsection{Simulated robot capture}',a)
old=s[a:b]
table=old[old.index(r'\begin{table}'):old.index(r'\end{table}')+len(r'\end{table}')]
table=re.sub(r'\\caption\{.*?\\label',lambda _:r'\caption{Matched input variants. Mean of per-recording error summaries over rows 21--319.\label',table,flags=re.S)
metrics=['position_median_mm','position_p90_mm','heading_median_deg','heading_p90_deg']
table=table.replace('lrrr@{}','lrrrr@{}')
start = table.index('Inputs &')
end = table.index(r'\midrule', start)
table = table[:start] + r'Inputs & Pos. med. & Pos. P90 & Head. med. & Head. P90\\' + table[end:]
table=table_body(table,'ablate',''.join(line([name,*[f'{v:.2f}' for v in f[metrics].mean()]]) for name,f in fits.items()))
s=s[:a]+r'''\subsection{Matched input ablations}
Accumulated encoder drift can move absolute pose inputs outside the training range. We tested whether retaining the commanded turn while removing the accumulated encoder pose improved performance. We also tested the effects of omitting VLP course and using only VLP. All fixed-20 refits omit the first two rows of each recording, where successive-fix features are undefined. The first window spans rows 2--21.

'''+table+'\n\n'+f'Raw and constant-corrected matched LSTM refits scored {raw.position_median_mm.mean():.2f} and {offset.position_median_mm.mean():.2f} mm after fitting separate normalization layers. The constant translation is absorbed by centering.\n\n'+s[b:]
a=s.index(r'\subsection{Simulated robot capture}')
b=s.index(r'\subsection{Ten held-out runs}',a)
fragment=s[a:b]
table=fragment[fragment.index(r'\begin{table}'):fragment.index(r'\end{table}')+len(r'\end{table}')]
table=table.replace(' EKFs use position only.','')
table=table_body(table,'stress_test',''.join(line([kind.replace(' only','') if j==0 else '',m,n[kind,m,'Capture'],n[kind,m,'Nominal'],f'{h.loc[(kind,m)].iloc[0]:.2f}',f'{h.loc[(kind,m)].iloc[1]:.2f}']) for kind in ('Translation only','Rotation only','Combined') for j,m in enumerate(('Incremental LSTM','Spatial EKF'))))
s=s[:a]+r'''\subsection{Simulated robot capture}
\label{subsec:simulated_robot_capture}
We used the incremental LSTM and spatial EKF to compare recovery from 50 simulated events per class. Each capture has an unperturbed continuation. We counted recovery on the fifth consecutive sample with position error below 50\,mm and heading error below $10^\circ$ within 50 samples. The first scored sample follows the relocation and the next recorded encoder command. We exclude candidates before a complete incremental LSTM input window is available. The matched nominal continuations share a prefix and can differ in later controls and observations. Reported endpoint errors include every event.

'''+table+'\n\n'+s[b:]
a=s.index(r'\subsection{Ten held-out runs}')
b=s.index(r'\subsection{Historical single-run comparison}',a)
old=s[a:b]
table=old[old.index(r'\begin{table}'):old.index(r'\end{table}')+len(r'\end{table}')]
table=table_body(table,'folds',''.join(line([name,*[f'{v:.2f}' for v in row]]) for name,row in fold_scores.iterrows()))
seed_delta=seed_scores['LSTM full']-seed_scores['LSTM incremental']
support = pd.read_csv(here/'held_support.csv')
joined = g.merge(support,on=['run','index'],validate='many_to_one')
assert len(joined) == len(g)
joined.to_csv(here/'held_errors_and_drift.csv',index=False)
drift = r'\subsection{Accumulated drift and input range}'+'\n'+(
    'We checked whether encoder drift took LSTM inputs outside the position ranges seen during fitting. '
    f'{support.outside_xy.sum():,} of {len(support):,} windows had at least one encoder coordinate outside the fit range. '
    f'{(support.drift_mm > support.fit_max_mm).sum():,} endpoints exceeded the largest fit endpoint drift. '
    'These are different diagnostics. The supplement reports error by drift band and fold.\n\n')
s=s[:a]+r'''\subsection{Ten held-out runs}
Each run was held out once. The next run was reserved for stopping, wrapping after run 10. Encoder calibration, normalization, and filter parameters used the eight remaining runs. Both LSTMs were refitted with each of three seeds under matched stopping rules and scored starting at row 21. The spatial bias map and its bandwidth were fitted within each fold.

'''+table+'\n\n'+f'Across the three seeds, the paired difference in mean run median position error (full minus incremental) ranged from {seed_delta.min():.2f} to {seed_delta.max():.2f} mm.\n\n'+drift+s[b:]
p.write_text(s)
recap = []
for kind in ('Translation only','Rotation only','Combined'):
    recap.append(f"{kind}: incremental LSTM {n[kind,'Incremental LSTM','Capture']}/50 and spatial EKF {n[kind,'Spatial EKF','Capture']}/50")
for file in ('main.tex','conclusion.tex'):
    p=src/file
    text=p.read_text()
    if file=='main.tex':
        a=text.index('In open-loop simulations')
        b=text.index('The LSTM demonstrated',a)
        text=text[:a]+'Offline capture replays compared recovery for an incremental LSTM and the spatial EKF. '+text[b:]
    else:
        a=text.index('criterion within 50 samples')
        a=text.rfind('The ',0,a)
        b=text.index('Physical',a)
        text=text[:a]+'The offline capture analysis compares recovery for the incremental LSTM and spatial EKF. '+text[b:]
    p.write_text(text)

# Use labels from the compiled source rather than carrying forward obsolete
# page/line numbers after the physical and offline sections are reordered.
rp=here/'manuscript/response/response_to_reviewers.md'
reply=rp.read_text()
locs={
'R1.1':'Navigation Performance, Paired replay of nine recordings, and Ten held-out runs.',
'R1.2':'Physical Robot Capture and Simulated robot capture.',
'R1.3a':'Learned and Classical Fusion and Computation and Deployment.',
'R1.3b':'Ground Truth Tracking with HTC Vive.',
'R1.4':'Encoder Calibration and Navigation Performance.',
'R1.5':'Fingerprint density and RSS sensitivity.',
'R2.1':'Paired replay of nine recordings and Ten held-out runs.',
'R2.2':'Bias models and a causal 20-step comparison and the paired replay table.',
'R2.3':'Feature engineering and sequential windows, Matched input ablations, and Accumulated drift and input range.',
'R2.4':'Simulated robot capture and the recovery table.',
'R2.5':'Introduction and Related Work.',
'R2.6':'Abstract and Fingerprint density and RSS sensitivity.',
'R2.7':'Ground Truth Tracking with HTC Vive and Encoder Calibration.',
}
parts=re.split(r'(?m)(^## R[12]\.\d[ab]? .*$)',reply)
for i in range(1,len(parts),2):
    key=parts[i].split()[1]
    if key in locs:
        parts[i+1]=re.sub(r'^\*\*Locations\*\*.*$',lambda _: '**Locations** — '+locs[key],parts[i+1],flags=re.M)
for i in range(1,len(parts),2):
    key=parts[i].split()[1]
    if key in ('R2.1','R2.3','R2.6'):
        text=parts[i+1]
        end=text.index('**Locations**')
        quotes='\n'.join(line for line in text.splitlines() if line.startswith('>'))
        if key=='R2.1':
            body=('The paired replay shows lower errors for the spatial EKF than the deployed LSTM against the archived reference. '
                  'The revised ten-fold analysis used a separate stopping run and calibrated within each fit split. '
                  'All three seeds use fixed windows starting at row 2 and score from row 21. '
                  'The held-out table and supplement give the results for each estimator and seed.')
        elif key=='R2.3':
            body=('Absolute encoder pose can leave the training range as drift accumulates. Incremental input retains the commanded turn and removes absolute encoder pose. '
                  'The two other variants omit VLP course and course change or remove encoder inputs. '
                  'Course uses atan2(delta x, delta y) and angular errors and course changes are wrapped. '
                  'In runs 1–8 only row 0 course and rows 0–1 course change are undefined. '
                  'New direct 20-row windows start at row 2, so these entries do not enter the refits. '
                  'The paper reports matched replay medians and tails, and the supplement reports error by fold and drift band.')
        else:
            body=('The abstract states the 1.0 by 0.9 m workspace and stop-and-measure protocol. '
                  'The density experiment compares the 25, 50 and 100 mm training grids on the separate CNC survey. '
                  'The supplement repeats the navigation replay with the incremental LSTM and spatial EKF on the same dataset 10 rows.')
        parts[i+1]='\n\n'+quotes+'\n\n'+body+'\n\n'+text[end:]
    if key in ('R1.2','R2.4'):
        text=parts[i+1]
        end=text.index('**Locations**')
        quotes='\n'.join(line for line in text.splitlines() if line.startswith('>'))
        parts[i+1]='\n\n'+quotes+'\n\nWe replayed the incremental LSTM and spatial EKF under the same simulated jumps and unperturbed continuations. Recovery requires five successive samples below 50 mm and 10 degrees within 50 samples. Confirmed capture counts were '+', '.join(recap)+'. The manuscript table reports nominal counts and endpoint errors across all events. Physical captures were single demonstrations.\n\n'+text[end:]
reply=''.join(parts)
reply=reply.replace('Table IX, p. 10, and Fig. 9, p. 11.', 'The simulated recovery table and supplementary replays.')
reply=reply.replace('Table VI, p. 9. Paired replay is Table VII.', 'The live navigation table and paired replay table.')
reply=reply.replace('Table XI, p. 12. Held-out runs are Table X, p. 11.', 'The historical single-run comparison and ten held-out runs.')
reply=reply.replace('Its 17.04 mm result was 1.11 mm below constant correction on average and lower on seven recordings.', 'Its 17.04 mm result was 1.11 mm below constant correction on average and lower on seven recordings. The same map in the 20-step estimator gave 17.83 mm, an increase of 0.79 mm [0.18, 1.49] across the nine paired recordings.')
rp.write_text(reply)


supp=here/'manuscript/supplement'
data=supp/'data'
metrics = ['position_mm','heading_deg']
def summary(trace, keys):
    return trace.groupby(keys)[metrics].agg(['median',lambda x:x.quantile(.9)])
def tiny_table(title, values):
    columns=[str(c).replace('_',' ') for c in values.columns]
    rows=[line(columns),r'\midrule'+'\n']
    for row in values.itertuples(index=False,name=None):
        rows.append(line([f'{v:.2f}' if isinstance(v,float) else str(v) for v in row]))
    return (r'\paragraph{'+title+'}'+ '\n'+r'\begin{tabular}{'+'l'*len(columns)+'}\n'+''.join(rows)+r'\end{tabular}'+'\n\n')

grid=pd.read_csv(here/'grid_replay_trace.csv')
init=pd.read_csv(here/'initialization_trace.csv')
rss=pd.read_csv(here/'rss_results.csv')
rows=[]
for keys, f in grid.groupby(['run','method']):
    rows.append([*keys,f.position_mm.median(),f.heading_deg.median()])
gg=pd.DataFrame(rows,columns=['Grid (mm)','Estimator','Position (mm)','Heading (degrees)'])
side=init.groupby(['method','condition','segment'])[['position_mm','heading_deg']].median().groupby(level=[0,1]).median().reset_index()
side.columns=['Estimator','Start','Position (mm)','Heading (degrees)']
rr=rss[(rss.condition=='Random') & (rss.fraction==.1)].groupby('method')[['position_median_mm','heading_median_deg']].median().reset_index()
rr.columns=['Estimator','Position (mm)','Heading (degrees)']
drift_table = joined.assign(band=np.where(joined.drift_mm > joined.fit_p90_mm,'Above fit P90','At or below fit P90')).groupby(['method','band']).position_mm.agg(['size','median']).reset_index()
appendix=('\\section*{Updated simulations and refits}\nAll results below use the two-row startup exclusion for the incremental LSTM and the spatial EKF as the classical comparator. Earlier tables retain their original protocols.\n'
          +tiny_table('Held-out error by encoder drift',drift_table)
          +tiny_table('Grid replay on dataset 10',gg)
          +tiny_table('Initialization. Medians across segment medians',side)
          +tiny_table('RSS. Median over 30 runs with 10 percent random scaling',rr))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
for method in ['LSTM full','LSTM incremental','Spatial EKF']:
    part=joined[joined.method==method]
    plt.scatter(part.drift_mm / part.fit_p90_mm,part.position_mm,s=3,alpha=.15,label=method)
plt.axvline(1,color='black',lw=1)
plt.xlabel('Encoder drift / fit-run P90')
plt.ylabel('Position error (mm)')
plt.legend(markerscale=3)
plt.tight_layout()
plt.savefig(supp/'figures/followup_drift.pdf')
plt.close()
appendix += r'\includegraphics[width=.8\linewidth]{figures/followup_drift.pdf}'+'\n'
(supp/'followup.tex').write_text(appendix)
sp=supp/'supplement.tex'
st=sp.read_text()
st=st.replace(r'\end{document}',r'\input{followup.tex}'+'\n'+r'\end{document}')
sp.write_text(st)
for name in ('grid_replay_trace','initialization_trace','rss_results','recovery_results','recovery_events','seed_position','held_errors_and_drift'):
    (data/('followup_'+name+'.csv')).write_bytes((here/(name+'.csv')).read_bytes())
