"""Synchronize comparison sections in the supplementary material and response."""
from pathlib import Path
import re
import shutil
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
root = here / "manuscript"
live = pd.read_csv(here / "comparison_live_means.csv", index_col="method")
fold = pd.read_csv(here / "comparison_fold_means.csv", index_col="method")
intervals = pd.read_csv(here / "comparison_live_intervals.csv", index_col=0)
lstm = next(m for m in live.index if m.endswith("LSTM") and m != "Deployed LSTM")
ekf = next(m for m in live.index if m not in (lstm, "Deployed LSTM", "VLP", "Odometry"))
recovery = pd.read_csv(here / "comparison_capture_summary.csv")
yaw = pd.read_csv(here / "comparison_yaw_by_run.csv")
yaw_values = yaw.groupby(["method", "shift"]).heading_deg.mean()

def pair(row):
    return f"{row.iloc[0]:.2f} mm / {row.iloc[2]:.2f} degrees"

def interval(row):
    return f"{row['mean']:+.2f} [{row.low:+.2f}, {row.high:+.2f}]"

replay = (f"We selected the {lstm} and {ekf} by their mean position medians on ten held-out runs, "
          "then replayed both on rows 21–319 in each of nine live recordings. The mean recording medians "
          f"were {pair(live.loc[lstm])} for the LSTM and {pair(live.loc[ekf])} for the filter. "
          "The 95% percentile intervals resample whole recording pairs 10,000 times. "
          f"LSTM minus EKF was {interval(intervals.iloc[0])} mm for median position, "
          f"{interval(intervals.iloc[1])} mm for position P90, "
          f"{interval(intervals.iloc[2])} degrees for median heading, and "
          f"{interval(intervals.iloc[3])} degrees for heading P90.")
capture = ("We confirm recovery on the fifth consecutive sample below 50 mm and 10 degrees within 50 samples. "
           "For each class we use 50 simulated events and their nominal continuations. ")
for scenario, g in recovery[recovery.condition == "Capture"].groupby("scenario"):
    counts = g.groupby("method").confirmed.apply(lambda s: (s < float("inf")).sum())
    capture += f"{scenario.capitalize()}: {counts[lstm]}/50 for the LSTM and {counts[ekf]}/50 for the filter. "
capture += "The manuscript also reports nominal counts and errors at sample 50 for all captures."

p = root / "response/response_to_reviewers.md"
s = p.read_text()
s = re.sub(r"\*\*Main finding\.\*\*[^\n]+", lambda _: "**Main finding.** " + replay, s)
s = s.replace("**Interim analysis.** The expanded LSTM folds are still running.\n\n", "")
if len(fold) < 8:
    s = s.replace("**Main finding.**", "**Interim analysis.** The expanded LSTM folds are still running.\n\n**Main finding.**", 1)
s = re.sub(r"The revised manuscript is \d+ pages, down from \d+\.", "The revised manuscript groups physical results before offline comparisons.", s)
s = re.sub(r"\| Reviewed item \|.*?\n\n", "", s, flags=re.S)
s = re.sub(r"The notebook gives all 14 replay streams,.*?edge timing estimates and moved detailed trajectory and carrier plots to S1 and S6\.",
           "The supplementary tables report the run-level comparisons, and the manuscript describes the paired intervals and scoring protocol.", s, flags=re.S)
fold_response = replay + (" Each run served once as held-out data, its cyclic successor supplied early stopping, "
                          "and the other eight supplied motion calibration, fitted weights and filter parameters. "
                          "Refits were scored on common endpoints starting at row 21.\n\n"
                          "| Method | Position median / P90 (mm) | Heading median / P90 (degrees) |\n|---|---:|---:|\n")
for name, row in fold.iterrows():
    fold_response += f"| {name} | {row.iloc[0]:.2f} / {row.iloc[1]:.2f} | {row.iloc[2]:.2f} / {row.iloc[3]:.2f} |\n"
yaw_text = "With the reference shifted by −2, 0 and +2 degrees, mean run heading medians were "
yaw_text += ", ".join(f"{m}: " + "/".join(f"{v:.2f}" for v in yaw_values.loc[m]) + " degrees" for m in (lstm, ekf)) + "."
bodies = {
    "R1.1": replay + " The single-run comparison is descriptive. Each actual controller generated its own trajectory, and the replay does not measure closed-loop repeatability.",
    "R1.2": capture + " The physical captures remain individual demonstrations.",
    "R2.1": fold_response.strip(),
    "R2.2": ("We compare the same causal 20-step solver with and without the spatial measurement model, alongside the corresponding recursive EKFs. "
             "The spatial model fits a local residual mean from other recordings. It models spatial variation in mean error and assumes independent residuals. "
             "Only the current endpoint is scored. The solver uses the EKF prediction before the first in-window update as a prior. "
             "The LSTM gate products require approximately 128,000 multiply-accumulates per 20-step window. "
             "Runtime and energy require timing on the deployment hardware. A hybrid filter could learn measurement covariance from signal quality while retaining its motion model."),
    "R2.3": ("We use the original eight features for full LSTM, remove integrated pose for the incremental variant, remove both VLP angular features for the no-course variant, "
             "and remove all encoder features for the VLP-only variant. Distance enters through the integrated pose. "
             "The eight missing course and sixteen missing course-change values in runs 1–8 occur at recording starts. "
             "Refit windows omit the first two rows and begin scoring at row 21. Where a feature is ablated it is set to zero before normalization. "
             "The manuscript compares errors over run-wise folds and distinguishes drift magnitude from coordinate extrapolation."),
    "R2.4": capture,
}
s = re.sub(r"\n## R2\.3 continued.*?(?=\n## R2\.4)", "", s, flags=re.S)
pattern = r"(## (R[12]\.[1234])[^\n]*\n\n(?:>[^\n]*\n)+)(.*?)(?=\n## |\Z)"
def revise(m):
    key = m[2]
    if key not in bodies:
        return m[0]
    return m[1] + "\n" + bodies[key] + "\n\n**Location** — See the corresponding subsection in Offline Replay and Simulation.\n\n"
s = re.sub(pattern, revise, s, flags=re.S)
s = re.sub(r"For reference shifts of .*?These hypothetical shifts give no mounting correction or independent live validation\.",
           lambda _: yaw_text + " Predictions stayed fixed. These shifts do not estimate mounting yaw.", s, flags=re.S)
s = re.sub(r"We shortened the manuscript from 17 to 14 pages", "We reorganized the manuscript", s)
p.write_text(s)

p = root / "source/Experimental_setup.tex"
s = p.read_text()
start = re.search(r"(?m)^(?:Shifting the scoring reference|For scoring reference shifts)", s).start()
stop = s.index("Dedicated studies", start)
s = s[:start] + (r"For scoring reference shifts of $-2^\circ$, $0^\circ$ and $+2^\circ$, "
                 + "the mean run heading medians were "
                 + " for the ".join([", ".join(f"${v:.2f}^\\circ$" for v in yaw_values.loc[lstm]), lstm])
                 + " and " + ", ".join(f"${v:.2f}^\\circ$" for v in yaw_values.loc[ekf]) + f" for the {ekf}. "
                 + "These shifts leave predictions fixed and do not estimate mounting yaw.\n") + s[stop:]
p.write_text(s)

supp = root / "supplement"
p = supp / "supplement.tex"
s = p.read_text().replace("S2 uses common rows 20--319.", "S2 uses common rows 21--319.")
a = s.find(r"\sub{Reading the comparisons}")
if a < 0:
    a = s.index(r"\topline{S2")
b = s.index(r"\topline{S6", a)
body = r"""\topline{S2\quad Nine paired recordings}
Rows 21--319 are common to both selected estimators and all reference
streams. Values below give median position (mm) and heading (degrees).
\rows{llrr}{Method & Recording & Position & Heading}{followup_live}

\topline{S3\quad LSTM inputs}
Incremental retains VLP position, course, course change and commanded
turn. No-course drops both VLP angular channels. VLP-only drops all
encoder channels. All refits omit the first two rows of each run.

\topline{S4\quad Held-out run summaries}
The held-out run's successor supplies early stopping. Eight runs
supply calibration and fitting. Rows start at index 21.
The scatter plots use the same encoder drift for each model at
each endpoint, scaled by the 90th percentile of drift in its fit runs.
\plot[.9]{figures/followup_drift.pdf}
\rows{llrrrr}{Method & Run & Pos. med. & Pos. $P_{90}$ & Head. med. & Head. $P_{90}$}{followup_fold}

\topline{S5\quad Simulated capture}
Each panel shows cumulative confirmation across 50 events.
\plot{figures/motion_recovery.pdf}
"""
body = body.replace(r"\rows{llrrrr}{Method & Run & Pos. med. & Pos. $P_{90}$ & Head. med. & Head. $P_{90}$}{followup_fold}",
                    r"\input{followup_fold_tables.tex}")
s = s[:a] + body + s[b:]
old = r"\sub{Separate historical RSS experiment}"
new = r"""\sub{Row-zero navigation replay}
We also scored the incremental LSTM and spatial EKF from row 21
with row-zero initialization. These sensitivity checks use dataset 10.
\rows{rlrr}{Grid (mm) & Estimator & Position (mm) & Heading (degrees)}{followup_grid}
The random-gain table gives medians over 30 sequences at 10 percent noise.
\rows{lrr}{Estimator & Position (mm) & Heading (degrees)}{followup_rss}
"""
if r"\sub{Row-zero navigation replay}" not in s:
    s = s.replace(old, new + old)

a = s.index(r"\sub{Lever arm and yaw}")
a = s.index("\n", a) + 1
b = s.index(r"\sub{Counts and movement}", a)
s = s[:a] + "The live straight-motion bearing discrepancy combines tracking, motion and mounting effects. " + yaw_text.replace("−", "$-$") + "\n\n" + s[b:]
p.write_text(s)
shutil.copyfile(root / "source/figures/motion_recovery.pdf", supp / "figures/motion_recovery.pdf")

def tex_row(values):
    return " & ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in values) + " " + chr(92)*2 + "\n"

table = pd.read_csv(here / "comparison_live_by_run.csv")
(supp / "followup_live.tex").write_text("".join(tex_row(row) for row in table.iloc[:, [0, 1, 2, 4]].itertuples(index=False, name=None)))
support = pd.read_csv(here / "held_support.csv")
fig, axes = plt.subplots(2, 5, sharex=True, sharey=True, figsize=(10, 4.6), layout="constrained")
for (run, drift), ax in zip(support.groupby("run"), axes.flat):
    for variant, label in [("full", "Full LSTM"), ("incremental", "Incremental LSTM")]:
        path = next((here / "folds/2026/results").glob(f"*_fold_{run:02d}_{variant}_trace.csv"))
        data = pd.read_csv(path).merge(drift, on=["run", "index"], validate="one_to_one")
        ax.scatter(data.drift_mm / data.fit_p90_mm, data.position_mm, s=3, alpha=.25, label=label)
    ax.axvline(1, lw=.7, color="0.35")
    ax.set_title(f"Run {run}")
axes[0, -1].legend(loc="upper right", fontsize=6)
fig.supxlabel("Encoder drift / fit-run P90")
fig.supylabel("Position error (mm)")
fig.savefig(supp / "figures/followup_drift.pdf")
plt.close(fig)
table = pd.read_csv(here / "comparison_fold_by_run.csv")
tables = []
for name, part in table.groupby("method"):
    tables.append(r"\sub{" + name + "}\n" + r"\begin{tabular}{rrrrr}\toprule"
                  + "\n" + tex_row(["Run", "Pos. med.", "Pos. P90", "Head. med.", "Head. P90"])
                  + r"\midrule" + "\n"
                  + "".join(tex_row(row) for row in part.iloc[:, 1:].itertuples(index=False, name=None))
                  + r"\bottomrule\end{tabular}" + "\n")
(supp / "followup_fold_tables.tex").write_text("\n".join(tables))
for name in ("fold_by_run", "live_by_run", "live_intervals", "capture_summary", "initialization_summary", "yaw_by_run"):
    copy = here / f"comparison_{name}.csv"
    shutil.copyfile(copy, supp / "data" / copy.name)

# Keep the historical sensitivity benchmarks distinct from the selected-pair
# comparisons. These traces use row-zero initialization and rows 21--319.
grid = pd.read_csv(here / "grid_replay_trace.csv")
rss = pd.read_csv(here / "rss_results.csv")
grid = grid.groupby(["run", "method"])[["position_mm", "heading_deg"]].median().reset_index()
rss = rss[(rss.condition == "Random") & (rss.fraction == .1)].groupby("method")[
    ["position_median_mm", "heading_median_deg"]].median().reset_index()
(supp / "followup_grid.tex").write_text("".join(tex_row(row) for row in grid.itertuples(index=False, name=None)))
(supp / "followup_rss.tex").write_text("".join(tex_row(row) for row in rss.itertuples(index=False, name=None)))

p = root / "response/cover_letter.md"
s = p.read_text()
s = re.sub(r"(?:The new comparison changes our conclusion\.|We selected the )[^\n]+", lambda _: replay, s, count=1)
s = s.replace("Interim analysis. The expanded LSTM folds are still running.\n\n", "")
if len(fold) < 8:
    s = s.replace(replay, "Interim analysis. The expanded LSTM folds are still running.\n\n" + replay, 1)
s = re.sub(r"(?:The abstract and conclusion report that .*?including failures\.|We confirm recovery on .*?all captures\.)",
           lambda _: capture, s)
s = re.sub(r"The revision adds ten held-out[^\n]+",
           "The revision compares four LSTM input configurations and four classical estimators, including causal 20-step solves with and without a spatial measurement model. It also adds grid subsampling and sensitivity to starting pose and reference geometry. The physical trials are reported before the offline comparisons.", s)
p.write_text(s)
