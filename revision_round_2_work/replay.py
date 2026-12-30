from setup_analysis import *
from scipy.linalg import solve
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import lsqr
import time

def advanced(f, q, R, kind, bias_variance=None, length=None):
    state = np.r_[f.loc[0, truth].to_numpy(float), 0., 0.]
    P = np.diag([1e-8]*3 + [float(bias_variance or .001)]*2)
    result = [state[:3].copy()]
    u = np.nan_to_num(f[["encoder_location_change","encoder_heading_change_rad"]].to_numpy())
    z = f[vlp].to_numpy()
    H = np.array([[1,0,0,1,0],[0,1,0,0,1]])
    for i, (d, a) in enumerate(u[1:], 1):
        if kind == "Bias EKF":
            theta = state[2] + a
            s, c = np.sin(theta), np.cos(theta)
            rho = np.exp(-abs(d)/length)
            F = np.diag([1.,1.,1.,rho,rho])
            F[:2,2] = [d*c,-d*s]
            G = np.array([[s,d*c],[c,-d*s],[0,1],[0,0],[0,0]])
            W = G @ q["turn" if abs(a)>=r.TURN_THRESHOLD_RAD else "straight"] @ G.T
            W[3:,3:] += np.eye(2)*bias_variance*(1-rho*rho)
            state += [d*s,d*c,a,0,0]
            state[3:] *= rho
            P = F @ P @ F.T + W
            if np.isfinite(z[i]).all():
                K = solve(H @ P @ H.T + R, H @ P, assume_a="pos").T
                state += K @ (z[i]-H@state)
                A = np.eye(5)-K@H
                P = A@P@A.T+K@R@K.T
        else:
            # Causal moving horizon, linearized about an odometry rollout.
            # The boundary estimate predates all measurements in the window.
            j = max(0, i-19)
            n = i-j+1
            nominal = np.empty((n,3))
            nominal[0] = result[j]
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
                if np.isfinite(z[j+k]).all():
                    V = np.linalg.inv(np.linalg.cholesky(R))
                    A[3*n+2*k:3*n+2*k+2,3*k:3*k+2] = V
                    b[3*n+2*k:3*n+2*k+2] = V@(z[j+k]-nominal[k,:2])
            state[:3] = nominal[-1]+lsqr(A.tocsr(),b,atol=1e-7,btol=1e-7,iter_lim=150)[0][-3:]
        state[2] = r.wrap_angle(state[2])
        result.append(state[:3].copy())
    return np.array(result)

def record(f, pred, idx, run, method):
    y = f.loc[idx,truth].to_numpy()
    return pd.DataFrame(dict(run=run,method=method,index=idx,
        position_mm=1000*np.linalg.norm(pred[:,:2]-y[:,:2],axis=1),
        heading_deg=np.degrees(abs(r.wrap_angle(pred[:,2]-y[:,2])))))

def infer(f, model, variant):
    x, _, ix = arrays(f,variant)
    p,h=model.predict(x,verbose=0)
    return np.column_stack([p,np.arctan2(h[:,0],h[:,1])]), ix

def summary(f, name):
    f.to_csv(OUT / f"{name}_trace.csv", index=False)
    metrics=[]
    for (run,method),g in f.groupby(["run","method"]):
        row=dict(run=run,method=method)
        for col in ["position_mm","heading_deg"]:
            v=g[col].dropna()
            row.update({col+"_n":len(v),col+"_median":v.median(),col+"_p90":v.quantile(.9)})
        metrics.append(row)
    table=pd.DataFrame(metrics)
    table.to_csv(OUT / f"{name}_by_run.csv",index=False)
    return table

def kalman(f, variant, q, R):
    return r.run_known_pose_ekf(f,variant,q,R,0,f.loc[0,truth].to_numpy(float)).to_numpy()

def live_replay():
    q,R=r.estimate_covariances([runs[i] for i in range(8)])
    residuals=[r.measurement_residuals(runs[i]) for i in range(8)]
    var=float(np.mean(np.diag(R["position_only"]))*.75)
    # Estimate a distance scale using within-run lagged residuals.
    decay=[]
    for i in range(8):
        f=runs[i]
        z=f[vlp].to_numpy()-f[truth[:2]].to_numpy()
        z-=np.nanmean(z,axis=0)
        for lag in (1,3,5,10,20):
            a,b=z[:-lag],z[lag:]
            g=np.isfinite(a).all(1)&np.isfinite(b).all(1)
            corr=np.sum(a[g]*b[g])/np.sqrt(np.sum(a[g]**2)*np.sum(b[g]**2))
            dist=np.cumsum(f.encoder_location_change.fillna(0).abs().to_numpy())
            if .05<corr<.98:
                decay.append(-np.median((dist[lag:]-dist[:-lag])[g])/np.log(corr))
    length=float(np.clip(np.median(decay) if decay else .3,.05,5))
    pd.DataFrame([dict(bias_variance_m2=var,decay_length_m=length,training_runs="1–8")]).to_csv(OUT/"bias_fit.csv",index=False)
    archived=tf.keras.models.load_model(PUBLIC/"models/rnn/rnn.keras",compile=False)
    rows=[]; times=[]
    for name,raw in live.items():
        f=initialized(raw)
        idx=np.arange(20,min(320,len(f)))
        assert len(idx)==300 and np.isfinite(f.loc[idx,truth]).all().all()
        start=time.perf_counter()
        p=r.predict_rnn(f,archived)
        times.append(dict(run=name,method="Archived LSTM (batched)",ms_per_sample=1000*(time.perf_counter()-start)/len(p)))
        rows.append(record(f,p.loc[idx].to_numpy(),idx,name,"Archived LSTM"))
        methods = {
            "Odometry":lambda:f[enc].to_numpy(),
            "VLP":lambda:f[vlp+["vlp_heading_hist_rad"]].to_numpy(),
            "Position EKF":lambda:kalman(f,r.POSITION_EKF,q,R),
            "Heading EKF":lambda:kalman(f,r.ONE_STEP_EKF,q,R),
            "Bias EKF":lambda:advanced(f,q,R["position_only"]*.25,"Bias EKF",var,length),
            "20-step estimator":lambda:advanced(f,q,R["position_only"],"20-step estimator"),
        }
        for method,compute in methods.items():
            start=time.perf_counter()
            a=compute()
            times.append(dict(run=name,method=method,ms_per_sample=1000*(time.perf_counter()-start)/len(f)))
            rows.append(record(f,a[idx],idx,name,method))
        print(name, flush=True)
    pd.DataFrame(times).to_csv(OUT/"replay_timing.csv",index=False)
    table=summary(pd.concat(rows),"paired_live")
    rng=np.random.default_rng(33)
    pairs=[]
    for col in ["position_mm_median","heading_deg_median","position_mm_p90","heading_deg_p90"]:
        wide=table.pivot(index="run",columns="method",values=col)
        for method in wide.columns.drop("Archived LSTM"):
            d=(wide["Archived LSTM"]-wide[method]).dropna().to_numpy()
            if len(d):
                low,high=np.quantile(rng.choice(d,(10000,len(d)),replace=True).mean(axis=1),[.025,.975])
                pairs.append(dict(metric=col,comparator=method,runs=len(d),mean_paired_difference=d.mean(),low=low,high=high))
    pd.DataFrame(pairs).to_csv(OUT/"paired_bootstrap.csv",index=False)

def fitted_evaluation():
    folds=[]; ablation=[]; manifest=[]
    for test in range(10):
        val=(test+1)%10
        fit=[i for i in range(10) if i not in (test,val)]
        assert len(set(fit+[test,val]))==10
        manifest.append(dict(test=test+1,validation=val+1,fit=",".join(str(i+1) for i in fit)))
        f=initialized(runs[test])
        pred,idx=infer(f,trained(fit,val,"full",f"fold_{test+1}"),"full")
        q,R=r.estimate_covariances([runs[i] for i in fit])
        folds.extend([record(f,pred,idx,test+1,"LSTM"),record(f,kalman(f,r.POSITION_EKF,q,R)[idx],idx,test+1,"Position EKF")])
    pd.DataFrame(manifest).to_csv(OUT/"fold_manifest.csv",index=False)
    summary(pd.concat(folds),"loro")
    for variant in ["full","incremental","no_vlp_heading","vlp_only"]:
        model=trained(list(range(8)),8,variant,f"ablation_{variant}")
        for name,raw in live.items():
            f=initialized(raw)
            p,idx=infer(f,model,variant)
            keep=(idx>=20)&(idx<320)
            a=record(f,p[keep],idx[keep],name,variant)
            a["encoder_drift_mm"]=1000*np.linalg.norm(f.loc[idx[keep],enc[:2]].to_numpy()-f.loc[idx[keep],truth[:2]].to_numpy(),axis=1)
            ablation.append(a)
    summary(pd.concat(ablation),"ablations")
    drift=[]
    for i in range(8):
        f=initialized(runs[i])
        drift.extend(1000*np.linalg.norm(f[enc[:2]].to_numpy()[19:]-f[truth[:2]].to_numpy()[19:],axis=1))
    pd.Series(drift,name="encoder_drift_mm").to_csv(OUT/"training_drift.csv",index=False)

if __name__ == "__main__":
    {"live":live_replay,"fitted":fitted_evaluation}[sys.argv[1]]()
