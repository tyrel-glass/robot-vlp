"""Fold-local encoder calibration from fit-run pose differences and commands."""
from setup_analysis import *

def calibrate(frames):
    distance=[]; counts=[]; turns=[]; angles=[]
    for f in frames:
        distance.extend(np.linalg.norm(np.diff(f[truth[:2]].to_numpy(),axis=0),axis=1))
        counts.extend(f.encoder_location_change_step.to_numpy()[1:])
        turns.extend(f.encoder_heading_change_step.to_numpy()[1:])
        angles.extend(np.degrees(r.wrap_angle(np.diff(f.heading_hist_rad.to_numpy()))))
    distance,counts,turns,angles=map(np.asarray,(distance,counts,turns,angles))
    good=np.isfinite(distance)&np.isfinite(counts)&(counts>0)
    step=distance[good]/counts[good]
    q1,q3=np.quantile(step,[.25,.75])
    factor=np.mean(step[(step>=q1-3*(q3-q1))&(step<=q3+3*(q3-q1))])
    slopes=[]
    for sign in (-1,1):
        g=(sign*turns>0)&np.isfinite(angles)&(np.abs(angles)<175)
        slopes.append(np.polyfit(turns[g],angles[g],1))
    return factor,slopes

def apply(f, fit):
    f=f.copy()
    factor, (negative,positive)=fit
    f["encoder_location_change"]=f.encoder_location_change_step*factor
    turn=f.encoder_heading_change_step.to_numpy()
    a=np.where(turn<0,np.polyval(negative,turn),np.where(turn>0,np.polyval(positive,turn),0))
    f["encoder_heading_change_rad"]=np.deg2rad(a)
    f["encoder_location_change_err"]=f.encoder_location_change-np.r_[np.nan,np.linalg.norm(np.diff(f[truth[:2]].to_numpy(),axis=0),axis=1)]
    f["encoder_heading_change_err_rad"]=r.wrap_angle(f.encoder_heading_change_rad-np.r_[np.nan,np.diff(f.heading_hist_rad.to_numpy())])
    return f
