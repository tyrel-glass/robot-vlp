"""Fold-local filter comparison and frozen-model replay."""
import os
from pathlib import Path
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from secondary import e, np, pd, r, tf, here, spatial_fit
import sys
sys.path.insert(0, str(here.parent / "vive_offset_check"))
from spatial_window_check import spatial_window

LSTMS = dict(full="Full LSTM", incremental="Incremental LSTM",
             no_vlp_heading="No-course LSTM", vlp_only="VLP-only LSTM")
FILTERS = ("Position EKF", "Spatial EKF", "20-step solve", "Spatial 20-step solve")

def predict_filters(frame, q, cov, field, spatial_cov, solver, name, methods):
    for method in methods:
        if method == FILTERS[0]:
            pose = e.kalman(frame, r.POSITION_EKF, q, cov)
        elif method == FILTERS[1]:
            pose = e.spatial_ekf(frame, q, spatial_cov, field)
        elif method == FILTERS[2]:
            pose = e.window(frame, q, cov, solver, name, method)
        else:
            pose = spatial_window(frame, q, spatial_cov, field, solver, name)
        yield method, pose

def filter_folds():
    traces, solver = [], []
    for test in range(10):
        ids = [i for i in range(10) if i not in (test, (test + 1) % 10)]
        calibration = e.calibrate([e.runs[i] for i in ids])
        q, cov = r.estimate_covariances([e.apply(e.runs[i], calibration) for i in ids])
        field, spatial_cov = spatial_fit(ids)
        frame = e.initialized(e.apply(e.runs[test], calibration))
        ix = np.arange(21, len(frame))
        for method, pose in predict_filters(frame, q, cov, field, spatial_cov, solver, test + 1, FILTERS):
            traces.append(e.record(frame, pose[ix], ix, test + 1, method))
        print(f"Finished filter fold {test + 1}", flush=True)
    pd.concat(traces).to_csv(here / "filter_fold_trace.csv", index=False)
    pd.DataFrame(solver).to_csv(here / "filter_solver.csv", index=False)

def scores(records):
    grouped = records.groupby(["method", "run"])
    med = grouped[["position_mm", "heading_deg"]].median().add_suffix("_median")
    p90 = grouped[["position_mm", "heading_deg"]].quantile(.9).add_suffix("_p90")
    return med.join(p90)[["position_mm_median", "position_mm_p90", "heading_deg_median", "heading_deg_p90"]]

def selection(provisional=False):
    traces = [pd.read_csv(here / "filter_fold_trace.csv")]
    for variant, name in LSTMS.items():
        paths = sorted((here / "folds/42/results").glob(f"*_{variant}_trace.csv"))
        if provisional and len(paths) != 10:
            continue
        assert len(paths) == 10, (variant, len(paths))
        traces.extend(pd.read_csv(p).assign(method=name) for p in paths)
    frame = pd.concat(traces, ignore_index=True)
    assert not frame.duplicated(["method", "run", "index"]).any()
    counts = frame.groupby(["run", "index"]).method.nunique()
    assert counts.eq(frame.method.nunique() if provisional else 8).all()
    assert np.isfinite(frame[["position_mm", "heading_deg"]]).all().all()
    runs = scores(frame)
    runs.to_csv(here / "comparison_fold_by_run.csv")
    means = runs.groupby("method").mean()
    means.to_csv(here / "comparison_fold_means.csv")
    return tuple(means.loc[means.index.intersection(group)].sort_values(["position_mm_median", "heading_deg_median"]).index[0]
                 for group in (LSTMS.values(), FILTERS))


if __name__ == "__main__":
    lstm,ekf=selection()
    assert ekf=="Spatial EKF"
    pd.DataFrame([dict(lstm=lstm,ekf=ekf)]).to_csv(here/'comparison_selection.csv',index=False)
    print(lstm,ekf)
