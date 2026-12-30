"""Repeat the comparison with fit-only calibration and motion-corrected captures."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent))
from replay import advanced, record, summary, kalman
from isolated import calibrate, apply
from fit_iteration import *
import replay
from scipy.spatial import cKDTree

replay.OUT = OUT
import time

FIT = list(range(8))
PROTOCOL = r.StressProtocol()


def fixes(frame, offset):
    updated = frame.copy()
    updated[vlp] = updated[vlp] - offset
    return updated


def residual_data(ids):
    samples = []
    for i in ids:
        f = runs[i]
        xy = f[truth[:2]].to_numpy()
        residual = f[vlp].to_numpy() - xy
        good = np.isfinite(np.column_stack([xy, residual])).all(axis=1)
        samples.append((xy[good], residual[good]))
    return samples


def fit_field(samples):
    xy, z = map(np.concatenate, zip(*samples))
    mean = z.mean(axis=0)
    tree = cKDTree(xy)

    def field(query, width):
        distances, indices = tree.query(np.atleast_2d(query), k=64)
        weights = np.exp(-0.5 * (distances / width)**2)
        local = np.einsum("ij,ijk->ik", weights, z[indices] - mean)
        # Shrink to the global mean when spatial support is weak.
        return mean + local / (weights.sum(axis=1, keepdims=True) + 1.)

    return mean, field


def spatial_calibration():
    samples = residual_data(FIT)
    widths = [.05, .10, .20, .40, .80]
    errors = {width: [] for width in widths}
    for i, (xy, z) in enumerate(samples):
        _, field = fit_field(samples[:i] + samples[i+1:])
        for width in widths:
            errors[width].append(z - field(xy, width))
    scores = {w: np.mean([np.mean(np.sum(e**2, axis=1)) for e in es]) for w, es in errors.items()}
    width = min(scores, key=scores.get)
    mean, field = fit_field(samples)
    pd.DataFrame(dict(bandwidth_m=widths, mean_run_mse_m2=[scores[w] for w in widths],
                      selected=[w == width for w in widths])).to_csv(OUT/"spatial_fit.csv", index=False)
    return mean, lambda xy: field(xy, width)[0], r.positive_definite_covariance(np.concatenate(errors[width]))


def spatial_ekf(f, q, covariance, field):
    model = r.PoseEKF(f.loc[0, truth].to_numpy(float))
    states = [model.state.copy()]
    controls = np.nan_to_num(f[["encoder_location_change", "encoder_heading_change_rad"]].to_numpy())
    for (distance, turn), position in zip(controls[1:], f[vlp].to_numpy()[1:]):
        model.predict(distance, turn, q["turn" if abs(turn) >= r.TURN_THRESHOLD_RAD else "straight"])
        if np.isfinite(position).all():
            model.update(position - field(model.state[:2]), covariance)
        states.append(model.state.copy())
    return np.asarray(states)


def load_archived():
    model = tf.keras.models.load_model(PUBLIC/"models/rnn/rnn.keras", compile=False)
    inputs = tf.keras.Input((None, 8))
    value = inputs
    for layer in model.layers[1:-2]:
        value = layer(value)
    return model, tf.keras.Model(inputs, [layer(value) for layer in model.layers[-2:]])


def deployed(f, model, start=19):
    values = np.full((len(f), 3), np.nan)
    for width, indices in [(i, np.array([i-1])) for i in range(20,25)] + [(25,np.arange(24,len(f)))]:
        indices = indices[(indices >= start) & (indices < len(f))]
        if len(indices):
            p, h = model.predict(r.make_rnn_windows(f, width)[indices-width+1], verbose=0)
            values[indices] = np.column_stack([p, np.arctan2(h[:,0],h[:,1])])
    return values


def paired():
    archived, dynamic = load_archived()
    q, R = r.estimate_covariances([runs[i] for i in FIT])
    offset, field, covariance = spatial_calibration()
    np.save(OUT/"training_offset.npy", offset)
    bias = pd.read_csv(HERE.parent/"results/bias_fit.csv").iloc[0]
    parity = []
    traces = []
    solver = []
    for name, raw in live.items():
        path, control = name.split(" / ")
        logged = pd.read_csv(ROOT/"notebooks/exploratory"/r.LIVE_FILES[path][control], index_col=0)
        f = initialized(raw)
        idx = np.arange(20,320)
        fcal = fixes(f, offset)
        p = deployed(raw, dynamic)[idx]
        logged_pose = logged[["rnn_x","rnn_y","rnn_heading"]].to_numpy()[idx].copy()
        logged_pose[:,2] = np.deg2rad(logged_pose[:,2])
        fixed = r.predict_rnn(f, archived).loc[idx].to_numpy()
        parity.append(dict(run=name, max_position_mm=1000*np.linalg.norm(p[:,:2]-logged_pose[:,:2],axis=1).max(),
                           max_heading_deg=np.degrees(abs(r.wrap_angle(p[:,2]-logged_pose[:,2]))).max(),
                           max_fixed_difference_mm=1000*np.linalg.norm(fixed[:,:2]-p[:,:2],axis=1).max()))
        methods = {
            "Logged LSTM": logged_pose, "Deployed-history LSTM": p, "20-row LSTM": fixed,
            "Odometry":f.loc[idx,enc].to_numpy(),
            "VLP":f.loc[idx,vlp+["vlp_heading_hist_rad"]].to_numpy(),
            "Calibrated VLP": fixes(f,offset).loc[idx,vlp+["vlp_heading_hist_rad"]].to_numpy(),
            "Position EKF":kalman(f,r.POSITION_EKF,q,R)[idx],
            "Calibrated position EKF":kalman(fcal,r.POSITION_EKF,q,R)[idx],
            "Heading EKF":kalman(f,r.ONE_STEP_EKF,q,R)[idx],
            "Spatial EKF":spatial_ekf(f,q,covariance,field)[idx],
        }
        for suffix, frame in [("", f), ("Calibrated ", fcal)]:
            methods[suffix+"Bias EKF"] = advanced(frame,q,R["position_only"]*.25,"Bias EKF",bias.bias_variance_m2,bias.decay_length_m)[idx]
            methods[suffix+"20-step estimator"] = window(frame,q,R,solver,name,suffix)[idx]
        for method, pred in methods.items():
            traces.append(record(f,pred,idx,name,method))
        print(name, flush=True)
    pd.DataFrame(parity).to_csv(OUT/"history_parity.csv",index=False)
    pd.DataFrame(solver).to_csv(OUT/"window_solver.csv",index=False)
    table=summary(pd.concat(traces),"paired_live")
    contrasts(table,"paired","Deployed-history LSTM")


def contrasts(table, label, reference):
    runs_order = sorted(table.run.unique())
    draws = np.random.default_rng(2026).integers(0,len(runs_order),(10000,len(runs_order)))
    np.save(OUT/f"{label}_draws.npy",draws)
    rows=[]; pairs=[]
    for metric in [f"{quantity}_{stat}" for quantity in ("position_mm","heading_deg") for stat in ("median","p90")]:
        wide = table.pivot(index="run",columns="method",values=metric).loc[runs_order]
        for method in wide.columns.drop(reference):
            delta = (wide[reference]-wide[method]).to_numpy()
            if np.isfinite(delta).all():
                low,high=np.quantile(delta[draws].mean(axis=1),[.025,.975])
                rows.append(dict(metric=metric,comparator=method,mean=delta.mean(),low=low,high=high))
                pairs.extend(dict(run=run,metric=metric,comparator=method,difference=d) for run,d in zip(runs_order,delta))
    pd.DataFrame(rows).to_csv(OUT/f"{label}_intervals.csv",index=False)
    pd.DataFrame(pairs).to_csv(OUT/f"{label}_contrasts.csv",index=False)

from scipy.sparse import lil_matrix
from scipy.sparse.linalg import lsqr


def window(frame,q,covs,solver,name,suffix):
    R = covs["position_only"]
    u = np.nan_to_num(frame[["encoder_location_change","encoder_heading_change_rad"]].to_numpy())
    z = frame[vlp].to_numpy()
    ekf = r.PoseEKF(frame.loc[0,truth].to_numpy(float))
    priors = [ekf.state.copy()]
    result = [ekf.state.copy()]
    for i,(distance,angle) in enumerate(u[1:],1):
        ekf.predict(distance,angle,q["turn" if abs(angle)>=r.TURN_THRESHOLD_RAD else "straight"])
        priors.append(ekf.state.copy())
        j = max(0, i-19)
        n = i-j+1
        nominal = np.empty((n,3))
        nominal[0] = priors[j]
        A = lil_matrix((5*n,3*n))
        b = np.zeros(5*n)
        A[:3,:3] = np.diag([1000]*3 if j==0 else [20,20,5])
        for k in range(1,n):
            d, a = u[j+k]
            theta = nominal[k-1,2]+a
            s,c = np.sin(theta),np.cos(theta)
            nominal[k] = nominal[k-1]+[d*s,d*c,a]
            F = np.eye(3); F[:2,2] = [d*c,-d*s]
            B = np.array([[s,d*c],[c,-d*s],[0,1]])
            Q = B@q["turn" if abs(a)>=r.TURN_THRESHOLD_RAD else "straight"]@B.T
            W = np.linalg.inv(np.linalg.cholesky(Q+np.diag([1e-5,1e-5,1e-5])))
            A[3*k:3*k+3,3*k-3:3*k] = -W@F
            A[3*k:3*k+3,3*k:3*k+3] = W
        for k in range(n):
            if np.isfinite(z[j+k]).all():
                V = np.linalg.inv(np.linalg.cholesky(R))
                A[3*n+2*k:3*n+2*k+2,3*k:3*k+2] = V
                b[3*n+2*k:3*n+2*k+2] = V@(z[j+k]-nominal[k,:2])
        fit = lsqr(A.tocsr(),b,atol=1e-7,btol=1e-7,iter_lim=1000)
        solver.append(dict(run=name, calibration=suffix, row=i, status=fit[1], iterations=fit[2]))
        state = nominal[-1] + fit[0][-3:]
        state[2] = r.wrap_angle(state[2])
        result.append(state)
        if np.isfinite(z[i]).all():
            ekf.update(z[i], R)
    return np.asarray(result)


def motion_candidates(frame, name):
    path, controller = name.split(" / ")
    xy = frame[truth[:2]].to_numpy()
    yaw = frame[truth[2]].to_numpy()
    for p in range(19,len(frame)-1):
        j = np.arange(p+21,len(frame)-70-1)
        distance = np.linalg.norm(xy[j]-xy[p],axis=1)
        turn = np.degrees(abs(r.wrap_angle(yaw[j]-yaw[p])))
        for scenario, condition, scores in (
            ("Translation only",(distance>=.1)&(distance<=.2)&(turn<15),abs(distance-.15)/.05+turn/15),
            ("Rotation only",(distance<.05)&(turn>=60)&(turn<=120),distance/.05+abs(turn-90)/30),
            ("Combined",(distance>=.1)&(distance<=.2)&(turn>=60)&(turn<=120),abs(distance-.15)/.05+abs(turn-90)/30),
        ):
            for k in np.flatnonzero(condition):
                yield dict(run=name,path=path,controller=controller,scenario=scenario,
                           pre_splice_index=p,source_index=j[k]+1,translation_m=distance[k],
                           rotation_deg=turn[k],selection_score=scores[k])


def recovery():
    _, model = load_archived()
    offset = np.concatenate([z for _,z in residual_data(FIT)]).mean(axis=0)
    q,R = r.estimate_covariances([runs[i] for i in FIT])
    controls = ["encoder_location_change","encoder_heading_change_rad"]
    _,events = r.select_stress_events([c for name,f in live.items() for c in motion_candidates(f,name)],PROTOCOL)
    events["relocation_index"] = events.source_index-1
    tables=[]; per=[]
    for name,raw in live.items():
        f=r.derive_vlp_angles(raw.copy())
        def estimators(g):
            return {"Deployed-history LSTM":deployed(g,model),
                    "Position EKF":kalman(g,r.POSITION_EKF,q,R),
                    "Calibrated position EKF":kalman(fixes(g,offset),r.POSITION_EKF,q,R)}
        nominal=estimators(f)
        for event in events[events.run==name].itertuples():
            g,first=r.build_spliced_live_frame(f,event.pre_splice_index,event.source_index,PROTOCOL)
            assert first==event.pre_splice_index+1
            np.testing.assert_allclose(g[controls].iloc[first:].to_numpy(),f[controls].iloc[event.source_index:event.source_index+70].to_numpy())
            np.testing.assert_allclose(g[r.RNN_FEATURES].iloc[:first],f[r.RNN_FEATURES].iloc[:first])
            capture=estimators(g)
            for method,a in capture.items():
                np.testing.assert_allclose(a[:first],nominal[method][:first],atol=1e-6,equal_nan=True)
            for condition,frame,estimates in [("Nominal",f,nominal),("Capture",g,capture)]:
                idx=np.arange(first,first+50)
                for method,pose in estimates.items():
                    b=record(frame,pose[idx],idx,name,method)
                    assert np.isfinite(b[["position_mm","heading_deg"]]).all().all()
                    tables.append(b.assign(event=event.event_id,scenario=event.scenario,condition=condition,step=np.arange(50)))
                    ok,first_ok,*_=r.recovery_result(b.position_mm.to_numpy()/1000,b.heading_deg.to_numpy(),PROTOCOL)
                    per.append(dict(event=event.event_id,run=name,scenario=event.scenario,condition=condition,method=method,
                                     recovered=ok,confirmation_offset=first_ok+4 if ok else np.nan,
                                     horizon_position_mm=b.position_mm.iloc[-1],horizon_heading_deg=b.heading_deg.iloc[-1]))
        print(name,flush=True)
    events.to_csv(OUT/"motion_events.csv",index=False)
    pd.concat(tables).to_csv(OUT/"motion_recovery_trace.csv",index=False)
    pd.DataFrame(per).to_csv(OUT/"motion_recovery_by_event.csv",index=False)


def folds():
    prior=pd.read_csv(HERE.parent/"results/loro_isolated_trace.csv")
    tables=[prior]
    drift=[]
    for test in range(10):
        fit=[i for i in range(10) if i not in (test,(test+1)%10)]
        coefficients=calibrate([runs[i] for i in fit])
        q,R=r.estimate_covariances([apply(runs[i],coefficients) for i in fit])
        f=initialized(apply(runs[test],coefficients))
        mean=np.concatenate([z for _,z in residual_data(fit)]).mean(axis=0)
        ix=prior.loc[(prior.run==test+1)&(prior.method=="LSTM"),"index"].to_numpy()
        tables.append(record(f,kalman(fixes(f,mean),r.POSITION_EKF,q,R)[ix],ix,test+1,"Calibrated position EKF"))
        for run in fit+[test]:
            frame=initialized(apply(runs[run],coefficients))
            d=1000*np.linalg.norm(frame[enc[:2]].to_numpy()-frame[truth[:2]].to_numpy(),axis=1)
            drift.append(pd.DataFrame(dict(fold=test+1,run=run+1,partition="test" if run==test else "fit",
                                           index=np.arange(19,len(frame)),drift_mm=d[19:])))
    summary(pd.concat(tables),"folds")
    pd.concat(drift).to_csv(OUT/"fold_drift.csv",index=False)


def ablations():
    tables=[]; normalization=[]
    for variant in ("full","incremental","no_vlp_heading","vlp_only"):
        path=models/f"repaired_{variant}.keras"
        model=tf.keras.models.load_model(path,compile=False)
        training=np.concatenate([arrays(initialized(runs[i]),variant)[0] for i in FIT])
        norm=next(layer for layer in model.layers if isinstance(layer,tf.keras.layers.Normalization))
        for name,raw in live.items():
            f=initialized(raw)
            x,_,ix=arrays(f,variant)
            good=(ix>=20)&(ix<320)
            x=x[good]; ix=ix[good]
            p,h=model.predict(x,verbose=0)
            a=record(f,np.column_stack([p,np.arctan2(h[:,0],h[:,1])]),ix,name,variant)
            a["encoder_drift_mm"]=1000*np.linalg.norm(f.loc[ix,enc[:2]].to_numpy()-f.loc[ix,truth[:2]].to_numpy(),axis=1)
            tables.append(a)
            post=norm(x).numpy()
            for k in range(x.shape[-1]):
                normalization.append(dict(variant=variant,run=name,channel=k,fit_min=training[:,:,k].min(),
                    fit_max=training[:,:,k].max(),live_min=x[:,:,k].min(),live_max=x[:,:,k].max(),
                    normalized_max_abs=abs(post[:,:,k]).max()))
    table=summary(pd.concat(tables),"ablations")
    contrasts(table,"ablations","full")
    pd.DataFrame(normalization).to_csv(OUT/"feature_ranges.csv",index=False)


def causal_checks():
    _,model=load_archived()
    q,R=r.estimate_covariances([runs[i] for i in FIT])
    mean,field,cov=spatial_calibration()
    checks=[]
    for name,raw in live.items():
        f=initialized(raw.iloc[:80].copy())
        methods={
            "Deployed-history LSTM":lambda g: deployed(g,model),
            "Calibrated position EKF":lambda g: kalman(fixes(g,mean),r.POSITION_EKF,q,R),
            "Spatial EKF":lambda g: spatial_ekf(g,q,cov,field),
            "20-step estimator":lambda g: window(g,q,R,[],name,""),
        }
        for method, predict in methods.items():
            long=predict(f)[:50]
            short=predict(f.iloc[:50])
            np.testing.assert_allclose(long,short,atol=1e-6,equal_nan=True)
            checks.append(dict(run=name,method=method,max_absolute_difference=np.nanmax(abs(long-short))))
    pd.DataFrame(checks).to_csv(OUT/"causality_checks.csv",index=False)


def calibration_checks():
    from robot_vlp.data_collection.communication import parse_vive
    planar=[]
    for i in runs:
        raw=parse_vive(pd.read_csv(ROOT/f"data/raw/experiments/Robot/exp1_{i}.csv",sep="|"))
        x=np.stack(raw.loc[raw.last_cmd.str.startswith("CAL"),"vive_data"].iloc[:3])[:,:3,3]
        y=np.array([[0,0,.9],[0,0,0],[.9,0,0]])
        u,_,v=np.linalg.svd((x-x.mean(0)).T@(y-y.mean(0)))
        if np.linalg.det(u@v)<0:
            u[:,-1]*=-1
        old=u@v
        for name,matrix in [("Archived",old),("Alternative",old.T)]:
            e=(x-x.mean(0))@matrix.T+y.mean(0)-y
            for point,residual in enumerate(e,1):
                planar.append(dict(run=i+1,transform=name,point=point,
                                   dx_mm=1000*residual[0],dy_mm=1000*residual[1],dz_mm=1000*residual[2]))
    pd.DataFrame(planar).to_csv(OUT/"calibration_residuals.csv",index=False)
    motion=[]
    for condition, items in [("Offline",[(str(i+1),f.iloc[1:]) for i,f in runs.items()]),
                             ("Live",[(name,f.iloc[20:320]) for name,f in live.items()])]:
        for label,f in items:
            deg=np.degrees(abs(f.encoder_heading_change_rad))
            d=f.encoder_location_change
            motion.append(dict(condition=condition,run=label,n=len(f),turns=int((deg>=1).sum()),
                               turn_median_deg=deg.median(),turn_p90_deg=deg.quantile(.9),
                               move_median_mm=1000*d.median(),move_p90_mm=1000*d.quantile(.9)))
    pd.DataFrame(motion).to_csv(OUT/"motion_distribution.csv",index=False)
    yaw=[]
    archived,_=load_archived()
    q,R=r.estimate_covariances([runs[i] for i in FIT])
    ix=np.arange(20,320)
    for name,raw in live.items():
        frame=initialized(raw)
        y=frame[truth].to_numpy()
        xy=np.diff(y[:,:2],axis=0)
        angle=np.arctan2(xy[:,0],xy[:,1])
        straight=(abs(np.degrees(frame.encoder_heading_change_rad.to_numpy()[ix]))<1)&(np.linalg.norm(xy[ix-1],axis=1)>.05)
        signed=np.degrees(r.wrap_angle(angle[ix[straight]-1]-y[ix[straight],2]))
        estimates={"Fixed 20-row LSTM":r.predict_rnn(frame,archived).loc[ix].to_numpy(),
                   "Position EKF":kalman(frame,r.POSITION_EKF,q,R)[ix]}
        for method,p in estimates.items():
            for shift in (-2,0,2):
                h=np.degrees(abs(r.wrap_angle(p[:,2]-y[ix,2]-np.deg2rad(shift))))
                yaw.append(dict(run=name,method=method,reference_shift_deg=shift,
                                median_error_deg=np.median(h),straight_steps=len(signed),
                                median_bearing_minus_robot_deg=np.median(signed)))
    pd.DataFrame(yaw).to_csv(OUT/"yaw_sensitivity.csv",index=False)


if __name__=="__main__":
    globals()[sys.argv[1]]()
