from itertools import product, combinations
from pathlib import Path
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
root = here.parents[2] / "paper2-vlp-navigation/data"
runs = []
def add(group, run, frame, columns):
    d = frame[columns].copy()
    d.columns = ["vlp_x", "vlp_y", "x", "y"]
    d = d.replace([np.inf, -np.inf], np.nan).dropna()
    d["group"], d["run"] = group, run
    runs.append(d)

for i in range(10):
    add("Offline", str(i+1), pd.read_csv(root / f"processed/navigation_training/exp1_{i}_high_acc.csv"),
        ["vlp_x_hist","vlp_y_hist","x_hist","y_hist"])
for group, folder in [("LSTM","rnn"),("VLP","vlp"),("Encoder","odometry")]:
    for f in sorted((root / "raw/live_navigation" / folder).glob("final*.csv")):
        d = pd.read_csv(f).iloc[1:]
        add(group, f.stem, d.iloc[:75] if group == "Encoder" else d,
            ["vlp_x","vlp_y","real_x","real_y"])
d = pd.concat(runs, ignore_index=True)
print(d[["x","y"]].agg(["min","max"]))
d["quadrant"] = np.where(d.y >= .5, "N", "S") + pd.Series(np.where(d.x >= .45, "E", "W"))
d["x_mm"] = (d.vlp_x-d.x)*1000
d["y_mm"] = (d.vlp_y-d.y)*1000
q = d.groupby(["group","run","quadrant"]).agg(n=("x_mm","size"), x_mm=("x_mm","mean"), y_mm=("y_mm","mean")).reset_index()
q.to_csv(here / "quadrant_by_run.csv", index=False)
q["dataset"] = np.where(q.group=="Offline","Offline","Live")
summary = q.groupby(["dataset","quadrant"]).agg(runs=("run","size"), readings=("n","sum"), x_mm=("x_mm","mean"), y_mm=("y_mm","mean"))
summary.to_csv(here / "quadrant_summary.csv")
print(summary.round(2))
rows=[]
for name, f in q.groupby("dataset"):
    # Pair quadrant means within each run and flip whole 2D differences.
    for a,b in combinations(["NE","NW","SE","SW"],2):
        w=f.pivot(index="run",columns="quadrant",values=["x_mm","y_mm"])
        z=(w.xs(a,axis=1,level=1)-w.xs(b,axis=1,level=1)).dropna().to_numpy()
        signs=np.array(list(product([-1,1],repeat=len(z))))
        mean=z.mean(0)
        p=np.mean(np.linalg.norm(signs @ z / len(z),axis=1)>=np.linalg.norm(mean)-1e-10)
        rows.append((name,a,b,len(z),*mean,p))
tests=pd.DataFrame(rows,columns=["dataset","a","b","pairs","dx_mm","dy_mm","p"]).sort_values("p")
tests["holm_all"]=np.minimum(1,np.maximum.accumulate(tests.p.to_numpy()*np.arange(len(tests),0,-1)))
tests.to_csv(here / "quadrant_tests.csv",index=False)
print(tests.round(4).to_string(index=False))
