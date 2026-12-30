from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'iteration_2'))
import evaluate_iteration as e
from evaluate_iteration import np, pd, r, tf

def spatial_fit(ids):
    samples = e.residual_data(ids)
    widths = [.05, .10, .20, .40, .80]
    residuals = {}
    for width in widths:
        residuals[width] = []
        for i,(xy,z) in enumerate(samples):
            _, field = e.fit_field(samples[:i]+samples[i+1:])
            residuals[width].append(z-field(xy,width))
    width = min(widths,key=lambda w:np.mean([np.mean(np.sum(v**2,axis=1)) for v in residuals[w]]))
    _, field = e.fit_field(samples)
    return lambda xy: field(xy,width)[0], r.positive_definite_covariance(np.concatenate(residuals[width]))

def folds():
    traces, support = [], []
    for i in range(10):
        ids = [j for j in range(10) if j not in (i,(i+1)%10)]
        c = e.calibrate([e.runs[j] for j in ids])
        fit = [e.apply(e.runs[j],c) for j in ids]
        q,R = r.estimate_covariances(fit)
        f = e.initialized(e.apply(e.runs[i],c))
        ix = np.arange(21,len(f))
        channels = [r.RNN_FEATURES.index(c) for c in e.enc[:2]]
        fit_windows = np.concatenate([r.make_rnn_windows(e.initialized(v))[2:,:,channels] for v in fit])
        lower, upper = fit_windows.min(axis=(0,1)), fit_windows.max(axis=(0,1))
        x = r.make_rnn_windows(f)[2:,:,channels]
        drift = lambda frame: 1000*np.linalg.norm(frame[e.enc[:2]].to_numpy()-frame[e.truth[:2]].to_numpy(),axis=1)
        fit_drift = np.concatenate([drift(e.initialized(v))[21:] for v in fit])
        dz = drift(f)[ix]
        support.append(pd.DataFrame({'run':i+1,'index':ix,'drift_mm':dz,
                                     'fit_p90_mm':np.quantile(fit_drift,.9),'fit_max_mm':fit_drift.max(),
                                     'outside_xy':((x < lower)|(x > upper)).any(axis=(1,2))}))

    pd.concat(support).to_csv(here/'held_support.csv',index=False)


folds()
