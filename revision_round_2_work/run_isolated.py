from replay import *
from isolated import calibrate, apply

def folds():
    results=[]; manifest=[]
    for test in range(10):
        val=(test+1)%10
        fit=[i for i in range(10) if i not in (test,val)]
        assert len(set(fit+[test,val]))==10
        calibration=calibrate([runs[i] for i in fit])
        # Model fitting receives fit and validation runs only.
        prepared={i:apply(runs[i],calibration) for i in fit+[val]}
        model=trained(fit,val,"full",f"isolated_fold_{test+1}",prepared)
        q,R=r.estimate_covariances([prepared[i] for i in fit])
        f=initialized(apply(runs[test],calibration))
        p,ix=infer(f,model,"full")
        results.extend([record(f,p,ix,test+1,"LSTM"),record(f,kalman(f,r.POSITION_EKF,q,R)[ix],ix,test+1,"Position EKF")])
        manifest.append(dict(test=test+1,validation=val+1,fit=",".join(str(i+1) for i in fit),meters_per_count=calibration[0],negative_angle_fit=calibration[1][0].tolist(),positive_angle_fit=calibration[1][1].tolist()))
        summary(pd.concat(results),"loro_isolated")
        pd.DataFrame(manifest).to_csv(OUT/"isolated_fold_manifest.csv",index=False)
if __name__=="__main__":
    folds()
