# Iteration 3 · Sensors-117101-2026

[Assessment](02_improvement_assessment.md) · [Executed notebook](round2_iteration3_supplement.ipynb) · [Proposed manuscript edits](paper_modifications.md) · [Proposed reviewer response](reviewer_response_draft.md) · [Verified references](literature.md).

Run in this directory with the `robot-vlp` environment. The analysis imports the earlier, read-only helpers and uses the existing sibling repository layout. It reads the ten interim navigation recordings, raw calibration logs, archived live recordings, and previously executed replay, recovery and density outputs. The fit configuration reuses iteration 2's repaired channels and architecture. The fold manifest gives every fit, stopping and test split.

```sh
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$PWD/.mpl"
python run_all.py --workers 2
python analyze.py
python provenance.py
python reused_evidence.py
python write_assessment.py
python make_supplement.py
python verify_release.py
```

The notebook builder executes all analysis cells in one Python namespace and embeds their tables and figure outputs. This avoids the socket binding required by a local Jupyter kernel. The notebook can also be rerun interactively.

Successful fit subprocesses write new checkpoint/history pairs and prediction CSVs. Re-running a completed job loads its checkpoint, and incomplete checkpoint pairs are flagged. Keep the saved history with its corresponding checkpoint. The original run launched fold 1 full separately and then queued the others on two CPU workers. Early fits showed similar epoch throughput with two and three active jobs, so fold 10 was pulled forward on a third worker. Per-fit locks prevent overlapping writes if the original queue catches up. TensorFlow reported no supported GPU. The host reported eight logical CPUs, and each fit used two TensorFlow intra-op and two inter-op threads. The launch configuration was chosen to overlap independent fits while bounding CPU demand. Timings are training diagnostics, with no serial scaling benchmark or inference speed claim.

The recorded environment was macOS arm64, Python 3.10.14, TensorFlow 2.16.2, Keras 3.6.0, NumPy 1.26.4, pandas 2.2.2, SciPy 1.14.1, Matplotlib 3.9.2 and nbformat 5.10.4. These were the repository HEADs at execution. Read-only local files may include workspace changes and are identified by the input hashes.

| Repository | HEAD |
|---|---|
| robot-vlp | `1fe32df430da429b705d1e7cbd4b45b9e4ab3175` |
| Sensors-103366-2026-revision-1 | `0738171e6994a26a32c821d09bea47222bf897d0` |
| paper2-vlp-navigation | `3044384486f01b2745e8123e06e39173a330bc3e` |

[Archive input snapshot](archive_inputs.sha256.json) is a fixed inventory of dependencies and earlier artifacts. The final verifier compares against it and verifies all model reloads against their saved best validation losses and held-out traces. [Release inventory](release_validation.json) records the hashes of this iteration's deliverables. Existing inputs and manuscript files in the other directories were preserved.
