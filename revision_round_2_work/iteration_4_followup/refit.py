from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'iteration_2'))
import fit_iteration as t
from fit_iteration import np, pd, r

def windows(frame, variant):
    x, y, idx = original(frame, variant)
    keep = idx >= frame.index[2] + 19
    return x[keep], y[keep], idx[keep]

original = t.arrays
t.arrays = windows
t.OUT = t.models = here / 'fits'
t.OUT.mkdir(exist_ok=True)
offset = np.load(here.parent / 'iteration_2/results/training_offset.npy')
variant = sys.argv[1]
correct = variant == 'offset'
frames = {i: t.runs[i].copy() for i in range(9)}
if correct:
    for frame in frames.values():
        frame[t.vlp] -= offset
mode = 'full' if correct else variant
model = t.trained(list(range(8)), 8, mode, variant, frames)
rows = []
for name, f in t.live.items():
    f = t.initialized(f)
    if correct:
        f[t.vlp] -= offset
    x, y, i = windows(f, mode)
    keep = (i >= 21) & (i <= 319)
    p, h = model.predict(x[keep], verbose=0)
    err = np.linalg.norm(p-y[keep,:2],axis=1)*1000
    ang = np.degrees(abs(r.wrap_angle(np.arctan2(h[:,0],h[:,1])-y[keep,2])))
    rows.append([name, len(err), np.median(err),np.quantile(err,.9),np.median(ang),np.quantile(ang,.9)])
pd.DataFrame(rows, columns=['run','n','position_median_mm','position_p90_mm','heading_median_deg','heading_p90_deg']).to_csv(t.OUT / f'{variant}_replay.csv',index=False)
