from itertools import product, combinations
from pathlib import Path
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
root = here.parents[2] / "paper2-vlp-navigation/data"
runs = []
def add(group, run, frame, columns):
    d = frame[columns].copy()
    d.columns = ["vlp_x", "vlp_y", "x", "y", "heading"]
    d = d.replace([np.inf, -np.inf], np.nan).dropna()
    d["group"], d["run"] = group, run
    runs.append(d)

for i in range(10):
    add("Offline", str(i+1), pd.read_csv(root / f"processed/navigation_training/exp1_{i}_high_acc.csv"),
        ["vlp_x_hist","vlp_y_hist","x_hist","y_hist","heading_hist"])
for group, folder in [("LSTM","rnn"),("VLP","vlp"),("Encoder","odometry")]:
    for f in sorted((root / "raw/live_navigation" / folder).glob("final*.csv")):
        d = pd.read_csv(f).iloc[1:]
        add(group, f.stem, d.iloc[:75] if group == "Encoder" else d,
            ["vlp_x","vlp_y","real_x","real_y","real_heading"])
d = pd.concat(runs, ignore_index=True)

d["x_mm"] = 1000*(d.vlp_x-d.x)
d["y_mm"] = 1000*(d.vlp_y-d.y)
a = np.deg2rad(d.heading)
d["sin"], d["cos"] = np.sin(a), np.cos(a)
d["cell"] = list(zip(np.floor(d.x/.15), np.floor(d.y/.15)))
d["dataset"] = np.where(d.group=="Offline","Offline","Live")
rows = []
for (dataset, run), f in d.groupby(["dataset","run"]):
    cols = ["sin","cos","x_mm","y_mm"]
    z = f[cols] - f.groupby("cell")[cols].transform("mean")
    X = z[["sin","cos"]].to_numpy()
    # Joint fit of body-forward and body-right offsets.
    forward = np.r_[X[:,0], X[:,1]]
    right = np.r_[X[:,1], -X[:,0]]
    design = np.column_stack((forward,right))
    y = np.r_[z.x_mm,z.y_mm]
    beta = np.linalg.lstsq(design,y,rcond=None)[0]
    r2 = 1-np.sum((y-design@beta)**2)/np.sum(y**2)
    rows.append((dataset,run,len(f),*beta,r2))
out = pd.DataFrame(rows,columns=["dataset","run","n","forward_mm","right_mm","within_cell_r2"])
out.to_csv(here/"heading_by_run.csv",index=False)
print(out.round(3).to_string(index=False))
for dataset,g in out.groupby("dataset"):
    z=g[["forward_mm","right_mm"]].to_numpy()
    m=z.mean(0)
    signs=np.array(list(product([-1,1],repeat=len(z))))
    p=np.mean(np.linalg.norm(signs@z/len(z),axis=1)>=np.linalg.norm(m)-1e-10)
    print(dataset,m,p,g.within_cell_r2.mean())
