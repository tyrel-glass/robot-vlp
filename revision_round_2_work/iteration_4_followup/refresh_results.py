"""Publish the current numerical checks to the working supplement."""
from pathlib import Path
from shutil import copyfile

import pandas as pd

root = Path(__file__).resolve().parent
supplement = root / "manuscript/supplement"
data = supplement / "data"
for name in ("fold_by_run", "live_by_run", "live_intervals", "yaw_by_run"):
    filename = f"comparison_{name}.csv"
    copyfile(root / filename, data / filename)

for name in ("bias_diagnostic_offsets", "bias_diagnostic_by_run", "matched_capture_trace",
             "matched_capture_events", "matched_capture_curve", "handover_trace"):
    copyfile(root / f"{name}.csv", data / f"{name}.csv")
copyfile(root / "matched_capture_summary.csv", data / "comparison_capture_summary.csv")
copyfile(root / "handover_summary.csv", data / "comparison_initialization_summary.csv")
copyfile(root / "deployed_capture_check/summary.csv", data / "deployed_capture_summary.csv")
copyfile(root / "manuscript/source/figures/motion_recovery.pdf", supplement / "figures/motion_recovery.pdf")


def table(name, rows):
    (supplement / f"{name}.tex").write_text("".join(" & ".join(row) + r" \\" + "\n" for row in rows))


live = pd.read_csv(data / "comparison_live_by_run.csv").set_index(["method", "run"])
delta = live.loc["Incremental LSTM"] - live.loc["Spatial EKF"]
assert delta.shape == (9, 4) and (delta > 0).all().all()
table("paired_differences", [
    [*run.removesuffix("-controlled").split(" / "), *(f"{v:.2f}" for v in metrics)]
    for run, metrics in delta.iterrows()
])
offsets = pd.read_csv(data / "bias_diagnostic_offsets.csv").set_index("run")
bias = pd.read_csv(data / "bias_diagnostic_by_run.csv").pivot(
    index="run", columns="method", values="position_mm_median")
values = offsets[["vlp_minus_vive_x_mm", "vlp_minus_vive_y_mm"]].join(
    bias[["Position EKF", "Calibrated position EKF", "Spatial EKF"]])
assert len(values) == 10 and values.notna().all().all()
table("bias_by_run", [[str(i), *(f"{v:.2f}" for v in row)] for i, row in values.iterrows()])
