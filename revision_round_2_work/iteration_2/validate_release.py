"""Verify that the delivered notebook and drafts use the complete result set."""
from pathlib import Path
import hashlib
import json
import nbformat
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
results = here/"results"
book = nbformat.read(here/"round2_improvement_supplement.ipynb", as_version=4)
nbformat.validate(book)
cells = [c for c in book.cells if c.cell_type=="code"]
assert any("repaired_ablations" in c.source for c in cells)
assert all(c.execution_count == i for i,c in enumerate(cells,1))
assert not any(o.output_type=="error" for c in cells for o in c.outputs)
assert len(list((here/"figures").glob("*.pdf")))==5
assert len(list((here/"figures").glob("*.png")))==5
assert sum(o.get("data",{}).get("image/png") is not None for c in cells for o in c.outputs)==5
for fold in pd.read_csv(here.parent/"results/isolated_fold_manifest.csv").itertuples():
    fit = {int(i) for i in fold.fit.split(",")}
    assert len(fit)==8 and not ({fold.test,fold.validation}&fit)
    assert fit | {fold.test,fold.validation} == set(range(1,11))
a = pd.read_csv(results/"ablations_by_run.csv")
assert len(a)==36 and (a.position_mm_n==300).all() and (a.heading_deg_n==300).all()
for variant in a.method.unique():
    h=pd.read_csv(results/f"repaired_{variant}_history.csv")
    assert np.isfinite(h[["loss","val_loss"]]).all().all()
    assert (here/f"models/repaired_{variant}.keras").exists()
groups=a.groupby("method")[["position_mm_median","heading_deg_median"]].mean()
for name in ("02_improvement_assessment.md","paper_modifications.md","reviewer_response_draft.md"):
    document=(here/name).read_text()
    for xy,yaw in groups.itertuples(index=False,name=None):
        assert f"{xy:.2f} mm / {yaw:.2f}°" in document
    assert "9.81" in document and "98%/42%/38%" in document
manifest={}
for directory in (here/"results",here/"figures",here/"models",here):
    for p in sorted(directory.iterdir()):
        if p.is_file() and p.suffix in {".csv",".npy",".pdf",".png",".keras",".py",".ipynb",".md"}:
            manifest[str(p.relative_to(here))]=hashlib.sha256(p.read_bytes()).hexdigest()
(here/"release_validation.json").write_text(json.dumps({"status":"passed","sha256":manifest}, indent=2)+"\n")
print("Release checks passed. Verified",len(manifest),"artifacts.")
