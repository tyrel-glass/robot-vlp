"""Execute the supplement using saved predictions and archive tables."""
import argparse
import base64
import contextlib
import io
from pathlib import Path

import nbformat as nb

HERE = Path(__file__).resolve().parent


def build(allow_incomplete):
    cells = [
        nb.v4.new_markdown_cell("""# Iteration 3 · Held-out estimator and calibration supplement
Sensors-117101-2026. This notebook executes the analysis checks and tables from saved predictions. See README.md for training, provenance and verification commands."""),
        nb.v4.new_code_cell(f"""from pathlib import Path
import numpy as np
import pandas as pd
out = Path("results")
previous = Path("../iteration_2/results")
def read(name, directory=out):
    return pd.read_csv(directory / f"{{name}}.csv")
budget = read("fit_budget")
status = f"{{len(budget)}} of 20 long-budget fits complete"
assert {allow_incomplete!r} or len(budget)==20
print(status)
"""),
        nb.v4.new_markdown_cell("""## Fold split, training budget and equal-weight summary
The cyclic stopping run and test run are held apart from the eight fit runs. Normalization and model weights, encoder calibration, EKF covariance and the constant offset are fit-only. Both EKFs and encoder integration use the reference pose at row zero. All methods score the same endpoints from row 19. The short LSTM used batch 128, cap 40 and patience 6. Long full and incremental fits use batch 32, cap 222, patience 15 and seed 2026. Model selection restores the best stopping-run weights. The architecture reflects earlier tuning and this is a single-seed experiment."""),
        nb.v4.new_code_cell("""manifest = read("fold_manifest")
for fold in manifest.itertuples():
    fit = set(map(int,fold.fit_runs.split(",")))
    assert len(fit)==8 and fit | {fold.fold,fold.stopping_run} == set(range(1,11))
    assert fold.stopping_run == fold.fold % 10 + 1
assert not budget.duplicated(["fold","variant"]).any()
assert (budget.stopped_epoch == np.minimum(222,budget.best_epoch+15)).all()
assert budget.seed.eq(2026).all() and budget.batch.eq(32).all()
display(manifest)
display(budget)
trace = read("loro_trace")
assert not trace.duplicated(["run","index","method"]).any()
assert trace.groupby(["run","method"])["index"].min().eq(19).all()
assert np.isfinite(trace[["position_mm","heading_deg"]]).all().all()
per_run = read("loro_by_run")
result = read("loro_equal_weight")
metrics = ["position_mm_median","position_mm_p90","heading_deg_median","heading_deg_p90"]
np.testing.assert_allclose(per_run.groupby("method")[metrics].mean().sort_index(),
                           result.set_index("method")[metrics].sort_index())
display(result.round(3))
display(per_run.sort_values(["run","method"]).round(3))
"""),
        nb.v4.new_markdown_cell("""## Held-out input range and accumulated encoder drift
A window is outside the fitted range if any sample in either absolute x or y channel leaves its fold's observed fit extrema. Both model variants use the same window classification. Drift here describes the endpoint encoder position relative to Vive. Beyond-P90 and beyond-maximum drift counts answer different questions. Fold 4's above-P90 region coincides with elapsed motion, so the figures and tables describe associations."""),
        nb.v4.new_code_cell("""held = read("held_windows")
counts = read("held_counts")
assert (len(held),held.outside_xy.sum(),held.above_fit_max.sum()) == (12996,1442,19)
assert held.groupby("fold").size().eq(counts.set_index("fold").held_n).all()
assert np.array_equal(held.query("fold == 4 and above_fit_p90")["index"], np.arange(477,1742))
assert set(held.loc[held.outside_xy,"fold"]) == {2,4}
display(counts.round(2))
display(read("range_errors").query("run in [2,4]").round(2))
display(read("drift_errors").query("drift_band != 'Through fit P90'").round(2))
show_image("figures/held_drift_1_5.png")
show_image("figures/held_drift_6_10.png")
show_image("figures/held_input_range.png")
"""),
        nb.v4.new_markdown_cell("""## Calibration provenance and requested motion
Offline calibration uses all three known points from each log. Residuals diagnose the room fit. The unlinked candidate is listed separately and supplies no estimates of live reference accuracy. Signed straight-motion yaw differences include motion. The fixed-prediction sensitivity is restricted to offline dataset 10. Offsets use only fit-run means, and the held-out means are diagnostic."""),
        nb.v4.new_code_cell("""calibration = read("calibration_provenance")
assert calibration.points.eq(3).all() and calibration.held_out_points.eq(0).all()
assert calibration.live_linkage.eq("unverified").sum()==2
display(calibration.drop(columns=["file","sha256"]).round(3))
display(read("fold_offsets").round(3))
display(read("commanded_turn_rates").round(3))
display(read("step_calibration_audit").round(6))
display(read("reference_sensitivity_by_run",previous).round(3))
display(read("yaw_sensitivity",previous).query("reference_shift_deg == 0").round(3))
"""),
        nb.v4.new_markdown_cell("""## Paired replay, capture recovery and grid sensitivity
These tables use the archived iteration 2 and parent analyses. Comparisons reuse whole recordings, with one recording per path/controller cell. Capture outcomes use the last of all 50 samples and confirmation on the fifth qualifying sample. Capture windows reuse source trajectories. See the manuscript plan for the separate physical examples and the density protocol."""),
        nb.v4.new_code_cell("""paired=read("paired_live_by_run",previous)
assert paired.groupby("method").run.nunique().eq(9).all()
display(paired.groupby("method")[metrics].mean().round(3))
display(paired[paired.method.isin(["Deployed-history LSTM","20-row LSTM","Position EKF",
         "Calibrated position EKF","Calibrated 20-step estimator"])].round(3))
display(read("paired_replay_contrasts").round(3))
recovery=read("motion_recovery_summary",previous)
assert recovery.n.eq(50).all()
display(recovery.round(3))
display(read("ablations_by_run",previous).groupby("method")[metrics].mean().round(3))
display(read("ablations_intervals",previous).round(3))
display(read("grid_cnc",Path("../results")).round(3))
display(read("grid_navigation_by_run",Path("../results")).round(3))
"""),
        nb.v4.new_markdown_cell("""## Reuse and scope
This notebook validates outputs in place. The full held-out experiment uses archived reference transforms and a fixed independent CNC front end. Independent calibrations for the nine live runs, repeat controller trials, comparative device timing, cross-room testing and multiple-seed retraining remain unverified. See literature.md for checked references and their intended placement."""),
    ]

    namespace = {}
    code = [cell for cell in cells if cell.cell_type=="code"]
    for number, cell in enumerate(code, 1):
        cell.execution_count = number
        buffer = io.StringIO()

        def display(value):
            data = {"text/plain":value.to_string(), "text/html":value.to_html()}
            cell.outputs.append(nb.v4.new_output("display_data", data=data))

        def show_image(path):
            data = base64.b64encode((HERE/path).read_bytes()).decode("ascii")
            cell.outputs.append(nb.v4.new_output("display_data", data={"image/png":data},
                                                 metadata={"image/png":{"width":1050}}))

        namespace.update(display=display, show_image=show_image)
        with contextlib.redirect_stdout(buffer):
            exec(compile(cell.source, f"cell_{number}", "exec"), namespace)
        if buffer.getvalue():
            cell.outputs.insert(0, nb.v4.new_output("stream",name="stdout",text=buffer.getvalue()))

    code[0].source += """
from IPython.display import Image, display
def show_image(path):
    display(Image(filename=path, width=1050))
"""
    book = nb.v4.new_notebook(cells=cells, metadata={
        "kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}})
    nb.validate(book)
    nb.write(book,HERE/"round2_iteration3_supplement.ipynb")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-incomplete", action="store_true")
    build(parser.parse_args().allow_incomplete)
