from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ITERATION = HERE.parent / "iteration_2"
sys.path.insert(0, str(ITERATION))
from fit_iteration import ROOT, enc, initialized, live, np, pd, r, runs, truth, vlp

offset = np.load(ITERATION / "results/training_offset.npy")
q, cov = r.estimate_covariances(runs[:8] if isinstance(runs, list) else [runs[i] for i in range(8)])
rows = []
for name, raw in live.items():
    path, controller = name.split(" / ")
    logged = pd.read_csv(ROOT / "notebooks/exploratory" / r.LIVE_FILES[path][controller], index_col=0)
    frame = initialized(raw)
    i = np.arange(20, 320)
    reference = frame.loc[i, truth[:2]].to_numpy()
    corrected = frame.copy()
    corrected[vlp] = corrected[vlp] - offset
    def predict(data):
        return r.run_known_pose_ekf(data, r.POSITION_EKF, q, cov, 0,
                                    frame.loc[0, truth].to_numpy()).to_numpy()[i, :2]
    methods = {
        "Raw VLP": frame.loc[i, vlp].to_numpy(),
        "Odometry": frame.loc[i, enc[:2]].to_numpy(),
        "Logged LSTM": logged.iloc[i][["rnn_x", "rnn_y"]].to_numpy(),
        "Original position EKF": predict(frame),
        "Calibrated position EKF": predict(corrected),
    }
    for method, positions in methods.items():
        for label, target in [("Archived Vive", reference), ("Shifted Vive", reference + offset)]:
            errors = 1000 * np.linalg.norm(positions - target, axis=1)
            rows.append([name, method, label, np.median(errors), np.quantile(errors, 0.9)])
table = pd.DataFrame(rows, columns=["run", "method", "reference", "median_mm", "p90_mm"])
table.to_csv(HERE / "by_run.csv", index=False)
summary = table.groupby(["method", "reference"])[["median_mm", "p90_mm"]].mean()
summary.to_csv(HERE / "summary.csv")
print(offset, summary.round(2))
