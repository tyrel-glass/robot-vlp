"""Pack a portable saved-output supplement, then rerun its checks in a clean directory."""
import os, tempfile, subprocess, zipfile
from pathlib import Path
from build_submission_worktree import root, stem, digest
folder=root/'supplement'
package=root/'output'/(stem+'_supplement_files.zip')
with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(folder.rglob('*')):
        # Keep the editor package specific to the analyses reported in this revision.
        relative = f.relative_to(folder).as_posix()
        if relative.startswith("data/") and not f.name.startswith((
                "comparison_", "bias_diagnostic_", "matched_capture_", "handover_", "deployed_capture_",
                "extended_pairs", "extended_capture", "reference_folds", "training_drift", "spatial_separation",
                "grid_", "calibration", "commanded_turn_rates", "step_calibration", "reference_sensitivity")):
            continue
        if relative.startswith("figures/") and f.name not in {"followup_drift.pdf","motion_recovery.pdf"}:
            continue
        if relative.startswith("plots/") or relative in {"make_supplement.py","tables.py",
                "ablated.tex","events.tex","held.tex","paired.tex","splits.tex","seed_means.tex","seed_contrasts.tex"}:
            continue
        if f.is_file() and f.suffix in {'.md','.py','.ipynb','.tex','.pdf','.png','.csv'}:
            z.write(f,f.relative_to(folder))
with tempfile.TemporaryDirectory(dir=root/'tmp') as temp:
    with zipfile.ZipFile(package) as z:
        assert z.testzip() is None
        z.extractall(temp)
    for name in ('make_expanded_notebook.py',):
        subprocess.run([os.environ['ANALYSIS_PYTHON'],name],cwd=temp,check=True)
(root/'build/supplement_check.txt').write_text('Notebook checks reran from the extracted package.\nZIP SHA-256 '+digest(package)+'\n')
