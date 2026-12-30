"""Verify saved checkpoints, reports, archive inputs and release hashes."""
import argparse
import hashlib
import json
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
from run_fold import HERE, OUT, MODELS, prior, training


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def archive_inventory():
    root = HERE.parent.parent
    round1 = training.ROUND1
    upstream = pd.read_csv(HERE.parent/"results/input_hashes.csv")
    for row in upstream.itertuples():
        path = Path(row.path)
        assert digest(path)==row.sha256, path
    old = HERE.parent/"iteration_2"
    previous = json.loads((old/"release_validation.json").read_text())["sha256"]
    for name, value in previous.items():
        assert digest(old/name)==value, name
    paths = [Path(p) for p in upstream.path] + [old/p for p in previous]
    paths.extend([HERE.parent/"results/input_hashes.csv", old/"release_validation.json",
                  HERE.parent/"setup_analysis.py", HERE.parent/"isolated.py", HERE.parent/"replay.py",
                  round1/"revised_main_concerns.py", round1/"reviewer_revision_work_packages.py",
                  root/"notebooks/exploratory/exp2_0.csv",
                  root/"notebooks/exploratory/robot_control.ipynb"])
    paths.extend((root/"data/raw/experiments/Robot").glob("exp1_[0-9].csv"))
    paths.extend(HERE.parent/"results"/name for name in
                 ["grid_cnc.csv","grid_navigation_by_run.csv","step_calibration_9.csv"])
    paths.extend([old/"02_improvement_assessment.md", old/"03_final_review.md",
                  round1.parent.parent/"VLP_copy_wont_update.bib",
                  round1.parent.parent/"revision_round_2"/"reviewer_responses.md"])
    import os
    return {os.path.relpath(p,HERE):digest(p) for p in sorted(set(paths))}


def verify_checkpoints(require_complete=True):
    budget = pd.read_csv(OUT/"fit_budget.csv")
    if require_complete:
        assert len(budget)==20 and budget.groupby("variant").fold.nunique().eq(10).all()
    rows = []
    for fold, group in budget.groupby("fold"):
        test = fold-1
        stop = fold%10
        fit = [i for i in range(10) if i not in (test,stop)]
        calibration = prior.calibrate([prior.runs[i] for i in fit])
        frames = {i:prior.initialized(prior.apply(prior.runs[i],calibration)) for i in [test,stop]}
        for entry in group.itertuples():
            label = f"loro_b32_e222_fold_{fold:02d}_{entry.variant}"
            model = training.tf.keras.models.load_model(MODELS/f"{label}.keras")
            try:
                x, y, _ = training.arrays(frames[stop], entry.variant)
                targets = (y[:,:2],np.column_stack([np.sin(y[:,2]),np.cos(y[:,2])]))
                loss = model.evaluate(x, targets, batch_size=32, verbose=0)[0]
                assert np.isclose(loss, entry.best_val_loss, atol=1e-7, rtol=2e-5), (label,loss,entry.best_val_loss)
                x, _, ix = training.arrays(frames[test], entry.variant)
                p,h = model.predict(x,batch_size=32,verbose=0)
                pose = np.column_stack([p,np.arctan2(h[:,0],h[:,1])])
                saved = pd.read_csv(OUT/f"{label}_trace.csv")
                regenerated = prior.record(frames[test], pose, ix, fold, f"LSTM {entry.variant}")
                assert np.array_equal(saved["index"],ix)
                diff = np.abs(saved[["x_m","y_m","heading_rad"]].to_numpy()-pose).max()
                assert diff < 1e-5
                for metric in ["position_mm","heading_deg"]:
                    assert np.allclose(saved[metric], regenerated[metric], atol=.002, rtol=0)
                rows.append(dict(fold=fold,variant=entry.variant,scored_rows=len(ix),
                                 val_loss_reloaded=loss,val_loss_saved=entry.best_val_loss,
                                 maximum_pose_difference=diff))
            finally:
                training.tf.keras.backend.clear_session()
    if require_complete:
        pd.DataFrame(rows).to_csv(OUT/"checkpoint_verification.csv",index=False)
    return len(rows)


def verify():
    archive = archive_inventory()
    snapshot = HERE/"archive_inputs.sha256.json"
    assert archive==json.loads(snapshot.read_text())
    verify_checkpoints()
    book = nbformat.read(HERE/"round2_iteration3_supplement.ipynb",as_version=4)
    nbformat.validate(book)
    code = [cell for cell in book.cells if cell.cell_type=="code"]
    assert [c.execution_count for c in code]==list(range(1,len(code)+1))
    assert all(o.output_type!="error" for c in code for o in c.outputs)
    assert sum("image/png" in o.get("data",{}) for c in code for o in c.outputs)==3
    assert "20 of 20" in code[0].outputs[0].text
    for doc in ["02_improvement_assessment.md","reviewer_response_draft.md"]:
        text = (HERE/doc).read_text()
        assert "Interim status" not in text and "<!-- LORO_INSERT -->" not in text and "<!-- RANGE_INSERT -->" not in text
        assert "−15.95" in text and "+9.81" in text
    figures = HERE/"figures"
    for name in ["held_drift_1_5","held_drift_6_10","held_input_range"]:
        assert (figures/f"{name}.pdf").read_bytes().startswith(b"%PDF")
        assert (figures/f"{name}.png").read_bytes().startswith(b"\x89PNG")
    files = [p for folder in [HERE,OUT,MODELS,figures] for p in folder.iterdir()
             if p.is_file() and p.name!="release_validation.json"]
    release = {str(p.relative_to(HERE)):digest(p) for p in sorted(files)}
    (HERE/"release_validation.json").write_text(json.dumps(
        dict(status="passed",archive_inputs=len(archive),fit_checkpoints=20,sha256=release),indent=2)+"\n")
    print(f"Verified {len(archive)} archive inputs, 20 fit checkpoints and {len(release)} release artifacts.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-archive", action="store_true")
    args=parser.parse_args()
    if args.snapshot_archive:
        path=HERE/"archive_inputs.sha256.json"
        with path.open("x") as handle:
            json.dump(archive_inventory(), handle, indent=2)
            handle.write("\n")
    else:
        verify()
