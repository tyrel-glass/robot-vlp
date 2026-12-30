from pathlib import Path
import json
import pandas as pd
import numpy as np

root=Path(__file__).resolve().parent
def read(name):
    return pd.read_csv(root/"results"/(name+".csv"))

live=read("paired_live_trace")
assert live.groupby(["run","method"]).size().eq(300).all()
assert live.run.nunique()==9 and live.method.nunique()==7
assert not live.duplicated(["run","method","index"]).any()
assert all(np.array_equal(g["index"],np.arange(20,320)) for _,g in live.groupby(["run","method"]))
assert np.isfinite(live[["position_mm","heading_deg"]]).all().all()
for name in ["fold_manifest","isolated_fold_manifest"]:
    table=read(name)
    assert set(table.test)==set(range(1,11))
    for row in table.itertuples():
        assert set(map(int,row.fit.split(",")))==set(range(1,11))-{row.test,row.validation}
for name in ["loro_trace","loro_isolated_trace"]:
    f=read(name)
    assert f.run.nunique()==10
    assert f.groupby(["run","index"]).method.nunique().eq(2).all()
a=read("ablations_trace")
assert a.method.nunique()==4 and a.run.nunique()==9
assert a.groupby(["run","index"]).method.nunique().eq(4).all()
assert a.groupby(["run","index"]).encoder_drift_mm.nunique().eq(1).all()
rr=read("recovery_trace")
assert rr.groupby(["event_id","method","condition"]).size().eq(50).all()
assert rr.event_id.nunique()==150 and len(rr)==30000
assert len(read("grid_cnc"))==4 and read("grid_navigation_trace").groupby(["run","method"]).size().eq(300).all()
assert read("causality_checks").prefix_max_abs_delta.max()<1e-6
notebook=json.loads((root/"round2_experiments.ipynb").read_text())
for cell in notebook["cells"]:
    if cell["cell_type"]=="code":
        assert cell["execution_count"] is not None
        assert not any(o["output_type"]=="error" for o in cell["outputs"])
print("Verified paired rows, fold membership, ablation matching, recovery horizons, grid rows, prefix invariance and executed notebook.")
