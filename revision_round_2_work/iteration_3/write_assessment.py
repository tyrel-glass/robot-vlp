"""Generate the assessment and insert verified fold outcomes into the response."""
import argparse
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"


def table(data, digits=2):
    cols = list(data)
    header = ["| "+" | ".join(cols)+" |", "| "+" | ".join("---" for _ in cols)+" |"]
    for row in data.itertuples(index=False, name=None):
        header.append("| "+" | ".join(f"{x:.{digits}f}" if isinstance(x,float) else str(x) for x in row)+" |")
    return "\n".join(header)


def write(allow_incomplete):
    read = lambda name: pd.read_csv(OUT/f"{name}.csv")
    scores = read("loro_equal_weight")
    budget = read("fit_budget")
    by_run = read("loro_by_run")
    counts = read("held_counts")
    offsets = read("fold_offsets")
    strata = read("range_errors")
    newer = scores.set_index("method").reindex(["LSTM full","LSTM incremental"])
    complete = len(budget)==20 and newer.folds.eq(10).all()
    if not complete and not allow_incomplete:
        raise RuntimeError("Require both fits in every fold for the final assessment")
    names = {"position_mm_median":"Position median (mm)", "position_mm_p90":"Position P90 (mm)",
             "heading_deg_median":"Heading median (°)", "heading_deg_p90":"Heading P90 (°)"}
    methods = ["LSTM full","LSTM incremental","Position EKF","Calibrated position EKF","LSTM short budget"]
    scores = scores.set_index("method").reindex(methods).dropna().reset_index()
    scores["folds"] = scores.folds.astype(int)
    numbers = scores.set_index("method")
    def pair(method):
        row = numbers.loc[method]
        return f"{row.position_mm_median:.2f} mm / {row.heading_deg_median:.2f}°"
    short_without4 = by_run.query("run != 4 and method in ['LSTM short budget','Position EKF']").groupby("method").position_mm_median.mean()
    fold_text = (
        "The ten cyclic folds each reserve one run for testing, its successor for stopping and eight for fitting. "
        "We fitted the full and incremental variants with seed 2026, batch 32, cap 222, patience 15 and restored best weights. "
        "Encoder calibration, normalization, EKF covariances and VLP offsets use the eight fit runs only. "
        "A shared row-zero reference pose initializes odometry and both EKFs, with scoring from row 19. "
    )
    if complete:
        fold_text += ("Equal-weight means of held-out run medians were "
                      f"{pair('LSTM full')} for the full LSTM, "
                      f"{pair('LSTM incremental')} for the incremental LSTM, "
                      f"{pair('Position EKF')} for the original position EKF, and "
                      f"{pair('Calibrated position EKF')} for the calibrated position EKF. "
                      f"The archived batch-128, 40-epoch sensitivity yielded {pair('LSTM short budget')}. "
                      "The fixed architecture reflects the prior 605-trial search, and hyperparameter selection was not nested within these folds. This is a single-seed, same-room comparison.")
        for label in ["full","incremental"]:
            b = budget[budget.variant.eq(label)]
            fold_text += (f" The {label} variant selected epochs {b.best_epoch.min()}–{b.best_epoch.max()}, "
                          f"stopped at epochs {b.stopped_epoch.min()}–{b.stopped_epoch.max()}, "
                          f"and reached the cap in {b.cap_hit.sum()}/10 folds.")
    else:
        fold_text = (f"Interim status. {len(budget)} of 20 long-budget fits are complete. "
                     "The supplement identifies coverage. Comparative claims for the longer run await all ten folds.")
    range_text = ""
    if complete:
        selected = strata.set_index(["run","method","outside_xy"])
        for fold in [2,4]:
            parts = []
            for method in ["LSTM full","LSTM incremental"]:
                inside = selected.loc[(fold,method,False)]
                outside = selected.loc[(fold,method,True)]
                parts.append(f"the {method.split()[1]} LSTM position median changed from "
                             f"{inside.position_mm_median:.2f} to {outside.position_mm_median:.2f} mm")
            range_text += f" In fold {fold}, " + " and ".join(parts) + "."
    response = (HERE/"reviewer_response_template.md").read_text()
    (HERE/"reviewer_response_draft.md").write_text(response.replace("<!-- LORO_INSERT -->",fold_text).replace("<!-- RANGE_INSERT -->",range_text.strip()))
    stats = by_run.pivot(index="run",columns="method",values="position_mm_median")
    calibrated_wins = ""
    if complete:
        for label in ["full","incremental"]:
            delta = stats[f"LSTM {label}"]-stats["Calibrated position EKF"]
            worst = stats[f"LSTM {label}"].idxmax()
            calibrated_wins += (
                f" The calibrated EKF had lower position medians in {(delta>0).sum()}/10 "
                f"folds against the {label} LSTM. The largest run median for the {label} LSTM "
                f"was {stats.loc[worst,f'LSTM {label}']:.2f} mm on fold {worst}."
            )
    budget_table = budget[["fold","variant","best_epoch","stopped_epoch","cap_hit"]].rename(columns={
        "fold":"Fold","variant":"Variant","best_epoch":"Best epoch","stopped_epoch":"Stopped epoch","cap_hit":"Cap hit"})
    range_table = strata[strata.run.isin([2,4])].rename(columns={
        "run":"Fold","method":"Method","outside_xy":"Outside","position_mm_size":"Windows",**names})
    range_table = range_table[["Fold","Method","Outside","Windows",*names.values()]]
    critical = counts[["fold","held_n","outside_xy","above_fit_p90","above_fit_max","fit_p90_mm","fit_max_mm"]]
    offset_table = offsets[["fold","fit_x_mm","fit_y_mm","held_x_mm","held_y_mm"]]
    text = f"""# Iteration 3 improvement assessment · Sensors-117101-2026

Proceed with manuscript revision using the closed-loop demonstration and paired estimator evaluation. Submission remains pending application and verification of the proposed manuscript edits, highlighting and page count.

## Ten held-out runs

{fold_text}{calibrated_wins}

{table(scores.rename(columns={"method":"Method","folds":"Folds",**names}))}

Values are equal-weight means of run summaries. The archived short fit reached the cap in eight folds and selected the cap in three. Its mean position comparison with the original EKF reverses in a diagnostic excluding fold 4 ({short_without4['LSTM short budget']:.2f} vs {short_without4['Position EKF']:.2f} mm), which is why all folds belong in the primary comparison. [Per-run medians and P90s](results/loro_by_run.csv) · [Split manifest](results/fold_manifest.csv).

{table(budget_table)}

## Encoder support and drift

The full model's actual float32 encoder x/y coordinate channels determine the fit extrema. A held window leaves range if any one of its 20 rows leaves either channel's fit range. The incremental model is scored on the same windows. Endpoint drift is the Euclidean encoder-to-Vive distance at the endpoint. All 1,442 range excursions occurred in folds 2 and 4, while just 19 endpoints exceeded their fold's maximum fit drift.{range_text}

{table(critical.rename(columns={"fold":"Fold","held_n":"Held windows","outside_xy":"Outside x/y", "above_fit_p90":"Above P90","above_fit_max":"Above max","fit_p90_mm":"Fit P90 (mm)","fit_max_mm":"Fit max (mm)"}))}

{table(range_table)}

Fold 4's above-P90 endpoints are exactly rows 477–1741. Drift and elapsed motion are confounded. Live encoder drift stays below the archived training P90 of 811 mm. Window overlap and the concentration of excursions in two folds limit inference. [Drift folds 1–5](figures/held_drift_1_5.pdf) · [Drift folds 6–10](figures/held_drift_6_10.pdf) · [Range strata](figures/held_input_range.pdf).

## Calibration provenance

The means below use finite VLP-minus-Vive position pairs in the fit or held-out recordings. Corrections subtract the fit mean only. Run 7 is the only held-out run with a positive mean x residual (+18.04 mm) and is the only fold where the archived short LSTM beats the calibrated EKF on median position. The sign change describes offset instability and does not establish its cause.

{table(offset_table.rename(columns={"fold":"Fold","fit_x_mm":"Fit x (mm)","fit_y_mm":"Fit y (mm)","held_x_mm":"Held x (mm)","held_y_mm":"Held y (mm)"}))}

Each offline log has three calibration points, all used for fitting. Archived planar RMS is 1.00–2.71 mm. The candidate exp2_0.csv has planar RMS 4.99 mm with the archived rotation and 4.92 mm with its transpose. The controller notebook comments out this filename and no verified mapping to the nine live recordings was found. Dataset 10 rescoring kept predictions fixed. Its position gap moved from 6.58 to 6.49 mm, with the row-19 anchor included. The straight-motion discrepancy near −2° combines tracker, mounting and motion effects. Robot heading equals wrapped tracker yaw plus π. Subtract 70 mm along that heading to recover the axle midpoint. The archived runs 1–9 distance fit retained 12,732 steps with sample SD 1.404 mm. MOVE 445.2 is a request and 0.1117553 m is the live nominal conversion. Commands turning by ≥1° were 29.3% in runs 1–8 and 55.0% in live scored logs. [Raw-point provenance](results/calibration_provenance.csv) · [Verified literature](literature.md).

## Paired estimation and recovery

The deployed LSTM's paired position difference was −15.95 [−19.30, −12.52] mm versus the original position EKF and +9.81 [6.24, 13.48] mm versus the calibrated position EKF. These 95% intervals resample nine recording pairs. Fixed 20-row LSTM minus calibrated 20-step replay was +8.31 [4.68, 11.99] mm and +1.48 [0.81, 2.51]°. The window prior carries earlier information and the LSTM input contains accumulated pose. Recorded controller outcomes and same-trajectory estimation answer different questions. The paired recordings give no accuracy justification for the added LSTM computation over the calibrated EKF here. [Paired contrasts](results/paired_replay_contrasts.csv).

Simulated rotation and combined LSTM non-recovery were 58% and 62%. All-event horizon medians were 46.27 mm/8.43° and 49.64 mm/11.82°, respectively. The calibrated EKF gave 15.60 mm/1.90° and 17.57 mm/1.64°. The analysis retains three physical examples and 50 simulated captures per class as distinct evidence. The latter reuse nine recordings.

## Limits and disposition

The new fits assess one fixed architecture and one seed with overlapping fit splits. The earlier architecture search and CNC front end are inherited. The testbed and reference calibration limit transfer and precision claims. Independent live calibration, executed counts, repeated controller trials, comparative online latency, cross-room performance and sparse-only stopping remain unverified. The [manuscript plan](paper_modifications.md) and [point-by-point draft](reviewer_response_draft.md) are proposed edits for author review. The archived results and manuscript sources are retained.
"""
    (HERE/"02_improvement_assessment.md").write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-incomplete", action="store_true")
    write(parser.parse_args().allow_incomplete)
