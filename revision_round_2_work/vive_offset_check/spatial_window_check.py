from pathlib import Path
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "iteration_2"))
import evaluate_iteration as e
from evaluate_iteration import np, pd, r, lil_matrix, lsqr, vlp, truth

def spatial_window(frame, q, R, field, solver, name):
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
                b[3*n+2*k:3*n+2*k+2] = V@(z[j+k]-field(nominal[k,:2])-nominal[k,:2])
        fit = lsqr(A.tocsr(),b,atol=1e-7,btol=1e-7,iter_lim=1000)
        solver.append(dict(run=name, row=i, status=fit[1], iterations=fit[2]))
        state = nominal[-1] + fit[0][-3:]
        state[2] = r.wrap_angle(state[2])
        result.append(state)
        if np.isfinite(z[i]).all():
            ekf.update(z[i] - field(ekf.state[:2]), R)
    return np.asarray(result)

if __name__ == "__main__":
    e.OUT = here
    _, field, R = e.spatial_calibration()
    q, _ = r.estimate_covariances([e.runs[i] for i in e.FIT])
    rows, solver = [], []
    idx = np.arange(20,320)
    for name, raw in e.live.items():
        f = e.initialized(raw.iloc[:320])
        for label, p in [("Spatial EKF",e.spatial_ekf(f,q,R,field)),
                         ("Spatial 20-step",spatial_window(f,q,R,field,solver,name))]:
            scores = e.record(f,p[idx],idx,name,label)
            x, h = scores.position_mm, scores.heading_deg
            rows.append([name,label,x.median(),x.quantile(.9),h.median(),h.quantile(.9)])
        print(name, flush=True)
    t = pd.DataFrame(rows,columns=["run","method","position_median_mm","position_p90_mm","heading_median_deg","heading_p90_deg"])
    pd.DataFrame(solver).to_csv(here/"spatial_window_solver.csv",index=False)
    assert len(t)==18 and np.isfinite(t.iloc[:,2:].to_numpy()).all()
    t.to_csv(here/"spatial_window_by_run.csv",index=False)
    print(t.groupby("method").mean(numeric_only=True))
    w = t.pivot(index="run",columns="method",values="position_median_mm")
    d = (w["Spatial 20-step"]-w["Spatial EKF"]).to_numpy()
    draws = np.random.default_rng(2026).integers(0,len(d),(10000,len(d)))
    print("paired difference, wins, interval",d.mean(),sum(d<0),np.quantile(d[draws].mean(1),[.025,.975]))
    print("Solver status",pd.Series([x["status"] for x in solver]).value_counts().to_dict())
