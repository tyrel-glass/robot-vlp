from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'iteration_2'))
import evaluate_iteration as e
from evaluate_iteration import np, pd, r, tf

def spatial_fit(ids):
    samples = e.residual_data(ids)
    widths = [.05, .10, .20, .40, .80]
    residuals = {width: [] for width in widths}
    for i, (xy, z) in enumerate(samples):
        fit_xy, fit_z = map(np.concatenate, zip(*(samples[:i] + samples[i+1:])))
        mean = fit_z.mean(axis=0)
        distance, indices = e.cKDTree(fit_xy).query(xy, k=64)
        differences = fit_z[indices] - mean
        for width in widths:
            weights = np.exp(-0.5 * (distance / width)**2)
            weighted = np.einsum("ij,ijk->ik", weights, differences)
            predicted = mean + weighted / (1.0 + weights.sum(axis=1, keepdims=True))
            residuals[width].append(z - predicted)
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
        field,cov = spatial_fit(ids)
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

        for name,p in [('Spatial EKF', e.spatial_ekf(f,q,cov,field)),
                       ('Position EKF',e.kalman(f,r.POSITION_EKF,q,R)),
                       ('Calibrated position EKF',e.kalman(e.fixes(f,np.concatenate([z for _,z in e.residual_data(ids)]).mean(0)),r.POSITION_EKF,q,R))]:
            traces.append(e.record(f,p[ix],ix,i+1,name))
    pd.concat(support).to_csv(here/'held_support.csv',index=False)
    pd.concat(traces).to_csv(here/'spatial_fold_trace.csv',index=False)

def grid():
    model = tf.keras.models.load_model(here/'fits/incremental.keras',compile=False)
    f = e.initialized(e.runs[9])
    fit = [e.runs[j] for j in e.FIT]
    q,_ = r.estimate_covariances(fit)
    field,cov = spatial_fit(e.FIT)
    rows = []
    for spacing in [25,50,100]:
        m = tf.keras.models.load_model(here.parent/f'models/fingerprint_{spacing}.keras',compile=False)
        scale = pd.read_csv(here.parent/f'results/grid_{spacing}_scaler.csv')
        g = f.copy()
        g[e.vlp] = m((g[scale.feature].to_numpy()-scale['mean'].to_numpy())/scale['scale'].to_numpy(),training=False).numpy()/1000
        g = r.derive_vlp_angles(g)
        x,_,ix = e.arrays(g,'incremental')
        keep = (ix>=21)&(ix<=319)
        p,h = model(x[keep],training=False)
        preds = [('Incremental LSTM',np.column_stack([p,np.arctan2(h[:,0],h[:,1])])),
                 ('Spatial EKF',e.spatial_ekf(g,q,cov,field)[ix[keep]]),
                 ('VLP',g.loc[ix[keep],e.vlp+['vlp_heading_hist_rad']].to_numpy())]
        for name,pose in preds:
            rows.append(e.record(g,pose,ix[keep],spacing,name))
    pd.concat(rows).to_csv(here/'grid_replay_trace.csv',index=False)

if __name__=='__main__':
    {'folds':folds,'grid':grid}[sys.argv[1]]()
