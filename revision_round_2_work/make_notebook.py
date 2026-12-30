from pathlib import Path
import sys
import nbformat as nb
from nbclient import NotebookClient
from jupyter_client.kernelspec import KernelSpecManager

root = Path(__file__).resolve().parent
cells = [nb.v4.new_markdown_cell("""# Round 2 offline experiments

All writes go to this working folder. Inputs are the archived paper models, raw and processed experiment files, and Round 1 replay code and capture traces. The notebook reuses completed fits in the local models folder. To repeat fitting, start with an empty models folder in a fresh copy of this analysis.""")]
def stage(title, code):
    cells.extend([nb.v4.new_markdown_cell("## "+title),nb.v4.new_code_cell(code)])
stage("Environment and input inventory", """import os, sys
from pathlib import Path
os.environ["MPLCONFIGDIR"] = str(Path.cwd()/".mpl")
sys.dont_write_bytecode = True
import pandas as pd
from setup_analysis import OUT, runs, live, training
from validation import validate
from replay import live_replay, fitted_evaluation
from sensitivity import calibration, recovery, grid
from report import report
from run_isolated import folds
validate()
print(f"{len(runs)} navigation datasets, {len(live)} live recordings")
display(pd.read_csv(OUT/"causality_checks.csv"))""")
for title,call,output in [
    ("Tracker geometry and alternative reference","calibration()","reference_sensitivity_by_run"),
    ("Paired live replay and classical comparators","live_replay()","paired_bootstrap"),
    ("Paired nominal and capture evaluation","recovery()","recovery_by_event"),
    ("Fingerprint spacing and frozen fusion","grid()","grid_cnc"),
    ("Budget-limited LORO and matched ablations","training()\nfitted_evaluation()\nfolds()","loro_by_run"),
    ("Results, figures and assessment","report()","fit_budget")]:
    stage(title,f'{call}\ndisplay(pd.read_csv(OUT/"{output}.csv").head(30))')
stage("Figures",'''from IPython.display import Image
for path in sorted(Path("figures").glob("*.png")):
    display(Image(filename=str(path)))''')
n = nb.v4.new_notebook(cells=cells)
n.metadata["kernelspec"]={"display_name":"Python 3 (robot-vlp)","language":"python","name":"round2-python"}
target=root/"round2_experiments.ipynb"
if "--execute" in sys.argv:
    # Keep kernel registration and configuration confined to this folder.
    import json
    kernel=root/".jupyter/kernels/round2-python"
    kernel.mkdir(parents=True,exist_ok=True)
    (kernel/"kernel.json").write_text(json.dumps(dict(argv=[sys.executable,"-m","ipykernel_launcher","-f","{connection_file}"],display_name="Python 3 (robot-vlp)",language="python")))
    ksm=KernelSpecManager(kernel_dirs=[str(kernel.parent)])
    client=NotebookClient(n,kernel_name="round2-python",timeout=2400,
                          resources={"metadata":{"path":str(root)}},
                          kernel_manager_class=__import__("jupyter_client").AsyncKernelManager)
    client.km=client.kernel_manager_class(kernel_name="round2-python",kernel_spec_manager=ksm)
    import time
    # When the CLI training jobs are active, let them finish before using
    # the cached checkpoints so the two entry points cannot fit simultaneously.
    while len(list((root/"models").glob("*.keras"))) < 24:
        if "--wait-for-cli" not in sys.argv:
            break
        time.sleep(5)
    try:
        client.execute()
    finally:
        nb.write(n,target)
else:
    nb.write(n,target)
