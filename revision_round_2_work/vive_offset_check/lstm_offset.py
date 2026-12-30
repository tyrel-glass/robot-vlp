from pathlib import Path
import sys
here = Path(__file__).resolve().parent
previous = here.parent / "iteration_2"
sys.path.insert(0, str(previous))
import fit_iteration as fit
from fit_iteration import np, pd, tf, r, runs, live, vlp, truth, ROOT

output = here / "lstm_offset_results"
output.mkdir(exist_ok=True)
offset = np.load(previous / "results/training_offset.npy")

def corrected(frame):
    result = frame.copy()
    result[vlp] -= offset
    return result

raw = tf.keras.models.load_model(previous / "models/repaired_full.keras", compile=False)
fit.OUT = output
fit.models = output
changed_runs = [corrected(runs[i]) for i in range(10)]
raw_norm = next(layer for layer in raw.layers if isinstance(layer, tf.keras.layers.Normalization))
norm = tf.keras.layers.Normalization()
norm.adapt(np.concatenate([fit.arrays(fit.initialized(changed_runs[i]),"full")[0] for i in range(8)]))
rows = []
for name, frame in [(str(i+1), fit.initialized(runs[i])) for i in range(9)] + list(live.items()):
    a = raw_norm(r.make_rnn_windows(frame)).numpy()
    b = norm(r.make_rnn_windows(corrected(frame))).numpy()
    rows.append([name, int(frame[vlp].isna().sum().sum()), np.abs(a-b).max()])
pd.DataFrame(rows, columns=["run","missing_vlp_coordinates","max_normalized_difference"]).to_csv(output/"normalization.csv",index=False)
print("Normalization maximum",max(row[-1] for row in rows),flush=True)
trained = fit.trained(list(range(8)),8,"full","corrected_full",dataset=changed_runs)
rows = []
for name, frame in live.items():
    idx = np.arange(20,320)
    xy = frame.loc[idx,truth[:2]].to_numpy()
    theta = frame.loc[idx,truth[2]].to_numpy()
    predictions = {}
    for label, model, data in [("Raw matched fit",raw,frame),("Corrected matched fit",trained,corrected(frame)),
                                ("Raw fit with corrected input",raw,corrected(frame))]:
        p,h = model.predict(r.make_rnn_windows(data)[idx-19], verbose=0)
        predictions[label] = (p,np.arctan2(h[:,0],h[:,1]))
    path, controller = name.split(" / ")
    logged = pd.read_csv(ROOT/"notebooks/exploratory"/r.LIVE_FILES[path][controller],index_col=0).iloc[idx]
    predictions["Logged LSTM"] = (logged[["rnn_x","rnn_y"]].to_numpy(),np.deg2rad(logged.rnn_heading.to_numpy()))
    for label,(p,h) in predictions.items():
        pos = 1000*np.linalg.norm(p-xy,axis=1)
        heading = np.degrees(np.abs(r.wrap_angle(h-theta)))
        rows.append([name,label,np.median(pos),np.quantile(pos,.9),np.median(heading),np.quantile(heading,.9)])
table=pd.DataFrame(rows,columns=["run","method","position_median_mm","position_p90_mm","heading_median_deg","heading_p90_deg"])
assert table.shape[0]==36 and np.isfinite(table.iloc[:,2:].to_numpy()).all()
table.to_csv(output/"by_run.csv",index=False)
means=table.groupby("method").mean(numeric_only=True)
means.to_csv(output/"summary.csv")
print(means.to_string())
