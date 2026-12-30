"""Descriptive spatial association between VLP residuals on different runs."""
import os
os.environ.setdefault('MPLCONFIGDIR', '.mpl')
from pathlib import Path
from itertools import combinations
from scipy.spatial.distance import cdist
from secondary import e, np, pd

root = Path(__file__).resolve().parent
data = root / 'manuscript/supplement/data'
samples = e.residual_data(e.FIT)
assert len(samples) == 8
edges = np.array([0,50,100,200,400,np.inf])
rows = []
for (i,(x,r)), (j,(y,s)) in combinations(enumerate(samples,1),2):
    u, v = r-r.mean(axis=0), s-s.mean(axis=0)
    # Use only between-run comparisons. Accumulate dot products and squared
    # norms separately in each band, then give each pair of runs equal weight.
    sums = np.zeros((4,len(edges)-1))
    for block in np.array_split(np.arange(len(x)), 8):
        k = np.searchsorted(edges[1:], (1000*cdist(x[block],y)).ravel(), side='right')
        shape = len(block), len(y)
        for n,w in enumerate((1, u[block] @ v.T, (u[block]**2).sum(1)[:,None],(v**2).sum(1))):
            sums[n] += np.bincount(k, weights=np.broadcast_to(w,shape).ravel(),minlength=len(edges)-1)
    for band,(count,dot,xx,yy) in enumerate(sums.T):
        assert count>0 and xx*yy>0
        rows.append([i,j,edges[band],edges[band+1],int(count),dot,xx,yy,dot/np.sqrt(xx*yy)])
df = pd.DataFrame(rows, columns=['run_i','run_j','lower_mm','upper_mm','pairs','dot','energy_i','energy_j','alignment'])
assert df.pairs.sum() == sum(len(a)*len(b) for (a,_),(b,_) in combinations(samples,2))
df.to_csv(data/'spatial_separation.csv',index=False)
print(df.groupby('lower_mm').alignment.agg(['min','mean','median','max']))
