from mounting_fit import here, out, np, pd
import sys

iteration = here.parent / "iteration_2"
sys.path.insert(0, str(iteration))
from fit_iteration import initialized, live, r, runs, truth, vlp

fit = out[(out.dataset == "Offline") & out.run.isin([str(i) for i in range(1,9)])]
forward, right = fit[["forward_mm","right_mm"]].mean().to_numpy() / 1000
offset = np.load(iteration / "results/training_offset.npy")
q, cov = r.estimate_covariances([runs[i] for i in range(8)])
rows = []
def evaluate(name, f, i, initial):
    updated = f.copy()
    angle = f.heading_hist_rad.to_numpy()
    updated[truth[0]] += forward*np.sin(angle) + right*np.cos(angle)
    updated[truth[1]] += forward*np.cos(angle) - right*np.sin(angle)
    xy = f.loc[i, truth[:2]].to_numpy()
    xy_new = updated.loc[i, truth[:2]].to_numpy()
    def ekf(data, anchor):
        return r.run_known_pose_ekf(data, r.POSITION_EKF, q, cov, initial, anchor).to_numpy()[i,:2]
    anchor = f.loc[initial,truth].to_numpy()
    corrected = f.copy()
    corrected[vlp] = corrected[vlp] - offset
    raw_fixes = f.loc[i,vlp].to_numpy()
    raw_ekf = ekf(f, anchor)
    comparisons = [
        ("Archived Vive", "Raw VLP", xy, raw_fixes),
        ("Archived Vive", "Original EKF", xy, raw_ekf),
        ("Archived Vive", "Fixed-offset VLP", xy, raw_fixes-offset),
        ("Archived Vive", "Fixed-offset EKF", xy, ekf(corrected, anchor)),
        ("Mounting-adjusted Vive", "Raw VLP", xy_new, raw_fixes),
        ("Mounting-adjusted Vive", "Original EKF", xy_new, raw_ekf),
    ]
    if initial != 0:
        comparisons.append(("Mounting-adjusted Vive", "EKF with adjusted measured start",
                            xy_new, ekf(f,updated.loc[initial,truth].to_numpy())))
    for reference, method, target, positions in comparisons:
        err = 1000*np.linalg.norm(positions-target,axis=1)
        rows.append((name,reference,method,np.median(err),np.quantile(err,.9),
                     *np.mean((positions-target)*1000,axis=0)))

for name, raw in live.items():
    evaluate(name, initialized(raw), np.arange(20,320), 0)
evaluate("Dataset 10", runs[9], np.arange(19,319), 19)
table = pd.DataFrame(rows, columns=["run","reference","method","median_mm","p90_mm","mean_x_mm","mean_y_mm"])
table.to_csv(here/"mounting_replay_by_run.csv",index=False)
summary = table.assign(dataset=np.where(table.run=="Dataset 10","Dataset 10","Live")).groupby(
    ["dataset","reference","method"])[["median_mm","p90_mm","mean_x_mm","mean_y_mm"]].mean()
summary.to_csv(here/"mounting_replay_summary.csv")
print("Forward/right adjustment (mm):", forward*1000,right*1000)
print(summary.round(2).to_string())
