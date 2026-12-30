from pathlib import Path
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
public = here.parents[2] / "paper2-vlp-navigation/data"
rows = []

def summarize(group, run, samples, columns):
    values = samples[columns].to_numpy(float)
    residual = values[:, :2] - values[:, 2:]
    residual = residual[np.isfinite(residual).all(axis=1)]
    x, y = residual.mean(axis=0) * 1000
    rows.append((group, run, len(residual), x, y, np.hypot(x, y)))

for run in range(10):
    samples = pd.read_csv(public / f"processed/navigation_training/exp1_{run}_high_acc.csv")
    summarize("Offline", run + 1, samples, ["vlp_x_hist", "vlp_y_hist", "x_hist", "y_hist"])

for group, name in [("LSTM", "rnn"), ("VLP", "vlp"), ("Encoder", "odometry")]:
    for file in sorted((public / "raw/live_navigation" / name).glob("final*.csv")):
        samples = pd.read_csv(file).iloc[1:]
        if group == "Encoder":
            samples = samples.iloc[:75]
        summarize(group, file.name, samples, ["vlp_x", "vlp_y", "real_x", "real_y"])

table = pd.DataFrame(rows, columns=["group", "run", "readings", "x_mm", "y_mm", "offset_magnitude_mm"])
assert len(table) == 19 and (table.loc[table.group == "Encoder", "readings"] == 75).all()
fit = table.iloc[:8]
assert np.allclose(np.average(fit[["x_mm", "y_mm"]], axis=0, weights=fit.readings),
                   [-16.17227, -25.05569], atol=0.001)
table.to_csv(here / "per_recording.csv", index=False)
print(table.round(2).to_string(index=False))
