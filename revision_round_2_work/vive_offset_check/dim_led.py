from pathlib import Path
import pickle
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "cnc_offset_check"))
from calculate import ROOT, RSS, CNC_XY, NAV_VLP, NAV_VIVE, load_model, np, pd, predict_mm, read_cnc

model_dir = ROOT / "models/vlp/CNC"
entry = pickle.loads((model_dir / "CNC_vlp_models.pkl").read_bytes())["high_acc"]
model = load_model(model_dir / entry["model_path"], compile=False)
scaler = entry["scaler"]
cnc = read_cnc(ROOT / "data/raw/experiments/CNC/cnc_fingerprint_02.csv")
nav = [pd.read_csv(ROOT / f"data/interim/exp_vive_navigated_paths/exp1_{i}_high_acc.csv") for i in range(10)]
rows = []
for name, frame, reference in [("CNC validation", cnc, cnc[CNC_XY].to_numpy()),
                              ("Navigation 1–8", pd.concat(nav[:8]), pd.concat(nav[:8])[NAV_VIVE].to_numpy()*1000),
                              ("Navigation 10", nav[9], nav[9][NAV_VIVE].to_numpy()*1000)]:
    baseline = predict_mm(frame, scaler, model)
    if name.startswith("Navigation"):
        np.testing.assert_allclose(baseline, frame[NAV_VLP].to_numpy()*1000, atol=.001)
    for led in ["None", *RSS]:
        changed = frame.copy()
        if led != "None":
            changed[led] *= .9
        pred = predict_mm(changed, scaler, model)
        residual = pred - reference
        rows.append((name, led, len(frame), *(pred-baseline).mean(axis=0),
                     *residual.mean(axis=0), np.median(np.linalg.norm(residual,axis=1))))
out = pd.DataFrame(rows,columns=["dataset","dimmed_feature","n","shift_x_mm","shift_y_mm",
                                 "residual_x_mm","residual_y_mm","median_error_mm"])
out.to_csv(here/"dim_led.csv", index=False)
print(out.round(2).to_string(index=False))
