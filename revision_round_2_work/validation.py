from replay import *

def validate():
    q,R=r.estimate_covariances([runs[i] for i in range(8)])
    model=tf.keras.models.load_model(PUBLIC/"models/rnn/rnn.keras",compile=False)
    f=initialized(next(iter(live.values())).iloc[:85].copy())
    checks=[]
    methods={
        "Odometry":lambda f:f[enc].to_numpy(),
        "Archived LSTM":lambda f:r.predict_rnn(f,model).to_numpy(),
        "Position EKF":lambda f:kalman(f,r.POSITION_EKF,q,R),
        "Heading EKF":lambda f:kalman(f,r.ONE_STEP_EKF,q,R),
        "Bias EKF":lambda f:advanced(f,q,R["position_only"]*.25,"Bias EKF",.0004,.3),
        "20-step estimator":lambda f:advanced(f,q,R["position_only"],"20-step estimator"),
    }
    for name,compute in methods.items():
        short=compute(f.iloc[:50])
        long=compute(f)
        maxdiff=np.nanmax(abs(short-long[:len(short)]))
        assert maxdiff<1e-6,(name,maxdiff)
        checks.append(dict(method=name,prefix_max_abs_delta=maxdiff))
    pd.DataFrame(checks).to_csv(OUT/"causality_checks.csv",index=False)
    for n in (8,9):
        d=pd.concat([runs[i].vive_location_change for i in range(n)]).dropna()
        q1,q3=d.quantile([.25,.75])
        d=d[d.between(q1-3*(q3-q1),q3+3*(q3-q1))]
        result=dict(runs=n,samples=len(d),mean_m=d.mean(),sd_mm=1000*d.std(),counts_per_cm=445/(100*d.mean()))
        pd.DataFrame([result]).to_csv(OUT/f"step_calibration_{n}.csv",index=False)
    paths=[PUBLIC/"models/rnn/rnn.keras",ROOT/"models/vlp/CNC/CNC_vlp_models.pkl",
           ROOT/"models/vlp/CNC/high_acc_model.keras",ROUND1/"revised_main_concerns.py",
           ROUND1/"reviewer_revision_work_packages.py",*sorted((ROOT/"data/interim/exp_vive_navigated_paths").glob("*.csv")),
           *sorted((ROOT/"data/raw/experiments/Robot").glob("exp1_[0-9].csv")),
           *sorted((ROOT/"data/raw/experiments/CNC").glob("cnc_fingerprint_0[12].csv")),
           *[ROOT/"notebooks/exploratory"/fn for cs in r.LIVE_FILES.values() for fn in cs.values()],
           *sorted((ROUND1/"outputs/WP2_stress_test").glob("*.csv"))]
    hashes=pd.DataFrame([dict(path=str(p),sha256=r.sha256_file(p)) for p in paths])
    public=pd.read_csv(PUBLIC/"data/manifest.csv")
    if "sha256" in public:
        hashes["matches_public_manifest"]=hashes.sha256.isin(public.sha256)
    hashes.to_csv(OUT/"input_hashes.csv",index=False)
if __name__=="__main__":
    validate()
