"""Insert verified outputs from the expanded comparison into the working manuscript."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SRC = Path(os.environ.get("VLP_MANUSCRIPT_SOURCE", HERE / "manuscript/source"))
provisional = len(pd.read_csv(HERE / "comparison_fold_means.csv")) < 8
fold = pd.read_csv(HERE / "comparison_fold_means.csv", index_col="method")
live = pd.read_csv(HERE / "comparison_live_means.csv", index_col="method")
intervals = pd.read_csv(HERE / "comparison_live_intervals.csv", index_col=0)
lstm = next(m for m in live.index if m.endswith("LSTM") and m != "Deployed LSTM")
ekf = next(m for m in live.index if m not in (lstm, "Deployed LSTM", "VLP", "Odometry"))
init = pd.read_csv(HERE / "comparison_initialization.csv")
capture = pd.read_csv(HERE / "comparison_capture.csv")
assert len(capture) == 150 * 2 * 2 * 50
assert not capture[["position_mm", "heading_deg"]].isna().any().any()
assert init.segment.nunique() == 50
assert init.groupby(["method", "condition", "segment"]).size().nunique() == 1

def rows(values):
    return "".join(" & ".join([name, *(f"{v:.2f}" for v in row)]) + r" \\" + "\n"
                   for name, row in values.iterrows())

def table(label, caption, vals):
    return r"""\begin{table}[!t]
\centering\footnotesize
\caption{""" + caption + r"""\label{tab:""" + label + r"""}}
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrr@{}}
\toprule
&\multicolumn{2}{c}{Position (mm)}&\multicolumn{2}{c}{Heading ($^\circ$)}\\
Method & Median & $P_{90}$ & Median & $P_{90}$\\\midrule
""" + rows(vals) + r"""\bottomrule
\end{tabular*}
\end{table}
"""

methods = ["Full LSTM", "Incremental LSTM", "No-course LSTM", "VLP-only LSTM",
           "Position EKF", "20-step solve", "Spatial EKF", "Spatial 20-step solve"]
a = fold.loc[lstm, "position_mm_median"]
b = fold.loc[ekf, "position_mm_median"]
f = fold.loc["Full LSTM", "position_mm_median"]
text = r"""\subsection{Leave-one-run-out comparison}
\label{sec:folds}
Each recording served once as the held-out test run. The next
recording supplied early stopping, wrapping after run~10.
The remaining eight supplied encoder calibration, normalization,
filter covariances and spatial maps. For each split we fitted a
distance conversion after three-IQR filtering and separate linear
turn regressions by turn direction, excluding nonfinite changes
and wrapped Vive changes of magnitude $175^\circ$ or greater.
We initialized the estimators at the first recorded Vive pose.
All methods were scored on common endpoints beginning at row~21.

We compute Euclidean position error and absolute wrapped heading
error against Vive. For each run we compute the median and 90th
percentile ($P_{90}$), then average the run summaries with equal
weight. We selected one model per family using the lowest mean
run position median, with the heading median as the tie breaker.
The same selected pair was used in the nine-recording replay,
capture simulation and initialization analysis.
"""
text += table("folds", "Equal-weight means of ten held-out run summaries. LSTM training uses seed 2026.", fold.loc[[method for method in methods if method in fold.index]])
text += f"\nThe selected models were the {lstm} ({a:.2f}\\,mm) and the {ekf} ({b:.2f}\\,mm). The full LSTM gave {f:.2f}\\,mm. Table~\\ref{{tab:folds}} separates the effect of the spatial measurement model from the effect of solving over 20 steps. These data were also used to select variants, so the table describes the candidate comparisons.\n\n"

if provisional:
    text = text.replace("We selected one model per family", "For the interim replay we provisionally chose one model per family")
    text += (r"\emph{Interim analysis. No-course and VLP-only folds are in progress. "
             "The provisional replay uses the incremental LSTM and spatial EKF. Final model selection will use all eight variants.}" + "\n\n")
support = pd.read_csv(HERE / "held_support.csv")
text += r"""\subsection{Accumulated drift and input range}
We flagged a window when any of its 20 encoder coordinates fell
outside the range of the corresponding fit runs. We also compared
the endpoint encoder error with the fit-run distribution.
"""
text += f'{support.outside_xy.sum():,} of {len(support):,} windows exceeded the coordinate range, and {(support.drift_mm > support.fit_max_mm).sum():,} endpoints exceeded the largest fit-run encoder error. The two checks capture different aspects of extrapolation.\n\n'

for run, group in support.groupby("run"):
    if not group.outside_xy.any() or group.outside_xy.all():
        continue
    summaries = []
    for variant in ("full", "incremental"):
        path = next((HERE / "folds/2026/results").glob(f"*_fold_{run:02d}_{variant}_trace.csv"))
        trace = pd.read_csv(path).merge(group[["index", "outside_xy"]], on="index", validate="one_to_one")
        summaries.append(trace.groupby("outside_xy").position_mm.median())
    text += (f"On run {run}, the full LSTM median was {summaries[0].loc[False]:.2f} mm inside the fit range and "
             f"{summaries[0].loc[True]:.2f} mm outside it. The corresponding incremental medians were "
             f"{summaries[1].loc[False]:.2f} and {summaries[1].loc[True]:.2f} mm.\n")
text += "These comparisons describe the observed runs. Encoder drift can covary with elapsed motion and location.\n\n"

def contrast(metric, unit):
    d = intervals.loc[metric]
    return f"${d['mean']:+.2f}$ {unit} [${d.low:+.2f},{d.high:+.2f}$]"

text += r"""\subsection{Paired replay of nine recordings}
\label{sec:paired}
The physical controllers drove different trajectories. To compare
estimators on the same inputs, we replayed the selected pair on
each recording and scored common rows 21--319. For this replay,
runs 1--8 supplied the fitted parameters and run~9 supplied
LSTM early stopping. The replay starts at the assigned live zero
pose. Archived LSTM weights replayed with the logged encoder
history reproduced the live outputs to within 0.0003\,mm in
position. We include this deployed model and the single-modality
estimates as references.
"""
text += table("paired", "Equal-weight means of nine paired recording summaries.", live.loc[[lstm, ekf, "Deployed LSTM", "VLP", "Odometry"]])
text += r"""
For each metric we subtract the EKF statistic from the LSTM
statistic within recording. We resampled the nine paired
recordings 10,000 times with replacement (seed 2026) and used
the 2.5th and 97.5th percentiles of the mean differences.
"""
text += ("The mean differences and 95\\% intervals were "
         + contrast("position_mm_median", "mm") + " for median position, "
         + contrast("position_mm_p90", "mm") + " for position $P_{90}$, "
         + contrast("heading_deg_median", "degrees") + " for median heading, and "
         + contrast("heading_deg_p90", "degrees") + " for heading $P_{90}$. "
         "These intervals describe variation across the nine recorded trajectories. The replay evaluates pose estimation with recorded controls.\n\n")
text += r"""The mean VLP-minus-Vive residual across the fit recordings was
$(-16.17,-25.06)^\top$\,mm, with variation across the workspace.
Frame registration, mounting geometry and received-light
differences could contribute. The spatial model estimates a local
mean from reference-labelled fit runs. The LSTM also saw paired
raw VLP features and Vive labels during fitting and could learn
systematic discrepancies.

\subsection{Simulated robot capture}
\label{subsec:simulated_robot_capture}
We selected 50 events per class from the live recordings using
Vive geometry. Translation required 100--200\,mm and less
than $15^\circ$ of turn, rotation required under 50\,mm and
$60$--$120^\circ$, and combined events required both large
ranges. The encoder state was retained across the relocation.
We recomputed course and course change across the splice and
began scoring after the next recorded encoder command.
Each unperturbed continuation followed the same prefix and
then used its own recorded controls and observations.

We confirmed recovery on the fifth consecutive sample with
position error below 50\,mm and heading error below $10^\circ$
within 50 samples. We applied the same criterion to nominal
continuations. The events reuse trajectories, and confirmation does
not imply errors remained below threshold through sample 50.

\begin{figure*}[!t]
\centering
\includegraphics[width=.94\textwidth]{figures/motion_recovery.pdf}
\caption{Cumulative confirmation for the selected LSTM and EKF.
Each panel contains 50 simulated captures or nominal continuations.}
\label{fig:confirmation}
\end{figure*}

\begin{table}[!t]
\centering\footnotesize
\caption{Recovery counts out of 50, and median position and heading errors at sample 50 over all capture events.\label{tab:stress_test}}
\setlength{\tabcolsep}{2pt}
\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}llrrrr@{}}
\toprule
Event & Model & Capture & Nominal & mm & Degrees\\\midrule
"""
capture = capture.sort_values("index").copy()
capture["inside"] = (capture.position_mm < 50) & (capture.heading_deg < 10)
output = []
for (scenario, condition, method, event), g in capture.groupby(["scenario", "condition", "method", "event"]):
    success = np.flatnonzero(g.inside.rolling(5).sum().to_numpy() == 5)
    output.append([scenario, condition, method, event, success[0] + 1 if len(success) else np.inf,
                   g.position_mm.iloc[-1], g.heading_deg.iloc[-1]])
recovery = pd.DataFrame(output, columns=["scenario", "condition", "method", "event", "confirmed", "mm", "degrees"])
recovery.to_csv(HERE / "comparison_capture_summary.csv", index=False)
fig, axes = plt.subplots(2, 3, sharex=True, sharey=True, figsize=(9.2, 4.2), layout="constrained")
for j, scenario in enumerate(["Translation only", "Rotation only", "Combined"]):
    for i, condition in enumerate(["Capture", "Nominal"]):
        ax = axes[i, j]
        for method, style in [(lstm, "-"), (ekf, "--")]:
            g = recovery[(recovery.scenario == scenario) & (recovery.condition == condition) & (recovery.method == method)]
            assert len(g) == 50
            x = np.arange(1, 51)
            ax.step(x, (g.confirmed.to_numpy()[:, None] <= x).mean(axis=0), where="post", linestyle=style, label=method)
        ax.set_title(f"{scenario.removesuffix(' only')} · {condition.lower()}")
        ax.grid(alpha=.22)
        ax.set_ylim(-.02, 1.04)
    axes[1, j].set_xlabel("Sample after splice")
    for k, method in enumerate([lstm, ekf]):
        g = recovery[(recovery.scenario == scenario) & (recovery.method == method)]
        hits = g.groupby("condition").confirmed.apply(lambda s: np.isfinite(s).sum())
        endpoint = g[g.condition == "Capture"][["mm", "degrees"]].median()
        name = scenario.removesuffix(" only") if k == 0 else ""
        text += f'{name} & {"LSTM" if k == 0 else "EKF"} & {hits.Capture} & {hits.Nominal} & {endpoint.mm:.2f} & {endpoint.degrees:.2f}' + r" \\" + "\n"
axes[0, 0].set_ylabel("Confirmed fraction")
axes[1, 0].set_ylabel("Confirmed fraction")
axes[1, 2].legend(loc="lower right", fontsize=8)
fig.savefig(SRC / "figures/motion_recovery.pdf")
plt.close(fig)
text += r"""\bottomrule
\end{tabular*}
\end{table}

\subsection{Initialization errors}
\label{subsec:initialization_errors}
We replayed 50 segments from the live recordings, some extending
beyond the 300-sample evaluation interval. Each replay began at
the second of two VLP fixes separated by at least 20\,mm.
We initialized the encoder and EKF with either the Vive pose
or the second VLP position and the course between the two fixes.
We scored common endpoints from row~21. The deployed LSTM,
with its original history rule applied from the segment start, provides a reference for the
controller used in the physical trials.
"""
init_means = init.groupby(["method", "condition", "segment"])[["position_mm", "heading_deg"]].median().groupby(level=[0, 1]).median()
init_means.to_csv(HERE / "comparison_initialization_summary.csv")
for method in [lstm, ekf, "Deployed LSTM"]:
    v = init_means.loc[method, "Vive"]
    z = init_means.loc[method, "Two-fix VLP"]
    text += (f' For the {method}, the median segment position error was {v.position_mm:.2f} and {z.position_mm:.2f}\\,mm '
             f'with Vive and two-fix VLP starts, respectively. The corresponding heading errors were '
             f'${v.heading_deg:.2f}^\\circ$ and ${z.heading_deg:.2f}^\\circ$.\n')
if lstm in ("Incremental LSTM", "VLP-only LSTM"):
    text += ("The selected LSTM has no absolute encoder pose input. Changing the initial pose leaves its retained inputs unchanged. "
             "The identical LSTM scores therefore follow from the input design.\n")
text += "\n"
p = SRC / "additional_analysis.tex"
s = p.read_text()
start = s.index(r"\subsection{Leave-one-run-out comparison}") if r"\subsection{Leave-one-run-out comparison}" in s else s.index(r"\subsection{Ten held-out runs}")
end = s.index(r"\subsection{Historical single-run comparison}")
heading_start = s.index(r"\label{sec:additional_analysis}") + len(r"\label{sec:additional_analysis}")
heading_end = s.index(r"\subsection{LSTM input variants}")
overview = ("\nWe compare learned and classical pose estimators on held-out runs and "
            "observations from the physical navigation trials. We then assess simulated "
            "displacements, initialization and fingerprint sensitivity. The historical "
            "single-run comparison retains its original alignment protocol.\n\n")
p.write_text(s[:heading_start] + overview + s[heading_end:start] + text + s[end:])
p = SRC / "navigation_performance.tex"
p.write_text(p.read_text().replace("common live rows 20--319", "common live rows 21--319"))
p = SRC / "main.tex"
s = p.read_text()
start = s.index(r"\begin{abstract}") + len(r"\begin{abstract}") + 1
end = s.index(r"\end{abstract}", start)
protocol = ("We ran a provisional replay on nine recorded trajectories while the remaining folds were in progress. "
            if provisional else "We compared four LSTM input configurations and four classical estimators in ten held-out folds, then replayed the selected pair on nine recorded trajectories. ")
abstract = ("Working draft. Expanded fold results are pending. " if provisional else "")
abstract += r"We tested learned fusion of photodiode visible light positioning (VLP) and wheel odometry on a differential-drive robot in a $1.0\times0.9$\,m stop-and-measure testbed. A long short-term memory (LSTM) network provided closed-loop feedback, and a separate HTC Vive system recorded reference poses. "
abstract += protocol + f"The {lstm} and {ekf} gave mean recording median position errors of {live.loc[lstm].iloc[0]:.2f} and {live.loc[ekf].iloc[0]:.2f}\\,mm and heading errors of ${live.loc[lstm].iloc[2]:.2f}^\\circ$ and ${live.loc[ekf].iloc[2]:.2f}^\\circ$, respectively. We also compared estimator recovery after simulated displacements and sensitivity to initial pose. The physical trials demonstrate learned feedback, while the replay quantifies estimation differences on common observations.\n"
p.write_text(s[:start] + abstract + s[end:])
p = SRC / "intro.tex"
s = p.read_text()
a = s.index(r"\item We compare")
b = s.index(r"\item We examine", a)
s = s[:a] + (r"\item We compare four LSTM input configurations and four classical estimators in ten held-out folds, then replay the selected models offline on nine common trajectories. The classical estimators include two extended Kalman filters (EKFs) and their causal 20-step counterparts." + "\n") + s[b:]
s = s.replace("Mean of nine replay position medians, 27.97 mm LSTM and 18.15 mm corrected EKF",
              "Physical feedback and common-trajectory replay results reported separately")
p.write_text(s)
p = SRC / "conclusion.tex"
s = p.read_text()
a = s.find("The replay results supply")
if a < 0:
    a = s.find("The selected classical estimator had")
if a >= 0:
    b = s.index(r"\section{Conclusion", a)
    s = s[:a] + s[b:]
a = s.index(r"\subsection{Key findings}")
b = s.index(r"\subsection{Limitations}", a)
winner = lstm if live.loc[lstm].iloc[0] < live.loc[ekf].iloc[0] else ekf
s = s[:a] + (r"""\subsection{Key findings}
Learned VLP--odometry fusion supported differential-drive
navigation in a $1.0\times0.9$\,m stop-and-measure testbed.
""" + f"The {winner} gave the lower mean position median in the matched replay. The replay and simulated captures characterize estimation on recorded trajectories. The physical demonstrations establish the feasibility of closed-loop LSTM navigation. Relative closed-loop performance requires repeated controller trials.\n\n") + s[b:]
s = s.replace("Three seeds give a small sample of training variability.\n", "")
s = s.replace("the corrected EKF", "the selected classical estimator")
p.write_text(s)

# The fold scores are descriptive after selecting a winner across the ten runs.
p = SRC / "conclusion.tex"
s = p.read_text()
if live.loc[ekf, "position_mm_median"] < live.loc[lstm, "position_mm_median"] and live.loc[ekf, "heading_deg_median"] < live.loc[lstm, "heading_deg_median"]:
    s = s.replace(r"\section{Conclusion and Future Work}",
                  "The selected classical estimator had lower position and heading medians in replay. "
                  "These measurements provide no accuracy advantage to offset the LSTM's recurrent computation.\n\n"
                  + r"\section{Conclusion and Future Work}", 1)
p.write_text(s)
