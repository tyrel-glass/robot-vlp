"""Audit calibration point counts and transform residuals from raw captures."""
import hashlib
import json

import numpy as np
import pandas as pd
from run_fold import HERE, OUT, prior
from robot_vlp.data_collection.communication import parse_vive

ROOT = HERE.parent.parent
TARGET = np.array([[0,0,.9],[0,0,0],[.9,0,0]])


def audit():
    files = [(f"Offline run {i+1}", ROOT/f"data/raw/experiments/Robot/exp1_{i}.csv")
             for i in range(10)]
    files.append(("Unlinked live calibration candidate", ROOT/"notebooks/exploratory/exp2_0.csv"))
    rows, points = [], []
    for label, path in files:
        raw = parse_vive(pd.read_csv(path, sep="|"))
        cal = raw.loc[raw.last_cmd.str.startswith("CAL", na=False)]
        assert len(cal)==3
        x = np.stack(cal.vive_data)[:,:3,3]
        center = x-x.mean(0)
        u, _, vt = np.linalg.svd(center.T @ (TARGET-TARGET.mean(0)))
        if np.linalg.det(u @ vt)<0:
            u[:,-1] *= -1
        rotation = u @ vt
        for name, matrix in [("Archived", rotation), ("Transposed", rotation.T)]:
            residual = 1000*(center @ matrix.T + TARGET.mean(0)-TARGET)
            rows.append(dict(source=label, file=str(path.relative_to(ROOT)), transform=name,
                points=len(cal), held_out_points=0, planar_rms_mm=np.sqrt(np.mean(np.sum(residual[:,[0,2]]**2,axis=1))),
                rms_3d_mm=np.sqrt(np.mean(np.sum(residual**2,axis=1))),
                live_linkage="unverified" if path.name=="exp2_0.csv" else "offline source log",
                sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            for row, (index, err) in enumerate(zip(cal.index, residual), 1):
                points.append(dict(source=label, transform=name, calibration_point=row, raw_index=index,
                                   dx_mm=err[0], dy_mm=err[1], dz_mm=err[2]))
    report = pd.DataFrame(rows)
    candidate = report[report.source.str.startswith("Unlinked")]
    assert np.allclose(candidate.planar_rms_mm, [4.99,4.92], atol=.005)
    report.to_csv(OUT/"calibration_provenance.csv", index=False)
    pd.DataFrame(points).to_csv(OUT/"calibration_points.csv", index=False)
    controller = ROOT/"notebooks/exploratory/robot_control.ipynb"
    cells = ["".join(cell["source"]) for cell in json.loads(controller.read_text())["cells"]]
    assert any("# log_file = 'exp2_0.csv'" in cell for cell in cells)
    assert not any(line.strip().startswith("log_file") and "exp2_0.csv" in line
                   for cell in cells for line in cell.splitlines())
    assert any("MOVE:445.2000000000001" in cell for cell in cells)
    assert any("abs(encoder_heading_change) < 20" in cell for cell in cells)
    raw_steps = pd.concat([prior.runs[i].vive_location_change for i in range(9)]).dropna()
    q1,q3 = raw_steps.quantile([.25,.75])
    retained = raw_steps[raw_steps.between(q1-3*(q3-q1),q3+3*(q3-q1))]
    assert (len(raw_steps),len(retained))==(12823,12732)
    steps = pd.DataFrame([dict(runs="1–9",candidate_steps=len(raw_steps),
                              retained_steps=len(retained), rejected_steps=len(raw_steps)-len(retained),
                              mean_m=retained.mean(),sample_sd_mm=1000*retained.std(ddof=1),
                              counts_per_cm=445/(100*retained.mean()),
                              live_requested_counts=445.2,live_nominal_distance_m=.11175528785474013)])
    archived = pd.read_csv(HERE.parent/"results"/"step_calibration_9.csv").iloc[0]
    np.testing.assert_allclose(steps[["mean_m","sample_sd_mm","counts_per_cm"]].iloc[0].to_numpy(float),
                               archived[["mean_m","sd_mm","counts_per_cm"]].to_numpy(float))
    steps.to_csv(OUT/"step_calibration_audit.csv",index=False)
    print(report[["source","transform","planar_rms_mm","rms_3d_mm"]].to_string(index=False))
    print(steps.to_string(index=False))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    audit()
