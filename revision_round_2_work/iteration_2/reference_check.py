from evaluate_iteration import *
from sklearn.preprocessing import StandardScaler
from scipy.spatial.transform import Rotation
from robot_vlp.data_collection.communication import parse_vive, extract_pose_y_up

def calibration():
    rows=[]
    archived=tf.keras.models.load_model(PUBLIC/"models/rnn/rnn.keras",compile=False)
    q,R=r.estimate_covariances([runs[i] for i in range(8)])
    for i,f in runs.items():
        raw=parse_vive(pd.read_csv(ROOT/f"data/raw/experiments/Robot/exp1_{i}.csv",sep="|"))
        X=np.stack(raw.loc[raw.last_cmd.str.startswith("CAL"),"vive_data"].iloc[:3])[:,:3,3]
        Y=np.array([[0,0,.9],[0,0,0],[.9,0,0]])
        u,_,v=np.linalg.svd((X-X.mean(0)).T@(Y-Y.mean(0)))
        if np.linalg.det(u@v)<0:
            u[:,-1]*=-1
        old=u@v
        new=old.T
        delta=new@old.T
        xy=f[["vive_x","vive_y","vive_z"]].to_numpy()
        revised=(xy-Y.mean(0))@delta.T+Y.mean(0)
        # Recover the original rotation matrix directly from the archived pose.
        poses=np.stack([np.fromstring(v.replace("["," ").replace("]"," ").replace("\n"," "), sep=" ").reshape(4,4) for v in f.transformed_vive])
        poses[:,:3,:3]=delta@poses[:,:3,:3]
        poses[:,:3,3]=revised
        yaw=np.deg2rad(np.array([extract_pose_y_up(p)[3] for p in poses]))
        ynew=np.column_stack([revised[:,0]+.07*np.sin(yaw),revised[:,2]+.07*np.cos(yaw),r.wrap_angle(yaw+np.pi)])
        y=f[truth].to_numpy()
        t=f[["vive_x","vive_z"]].to_numpy()
        forward=np.column_stack([np.sin(y[:,2]),np.cos(y[:,2])])
        dt=np.diff(t,axis=0); df=np.diff(forward,axis=0)
        # Retained rows follow a turn and a forward move. Remove that move.
        dt -= f.encoder_location_change.to_numpy()[1:,None] * forward[1:]
        turn=np.abs(f.encoder_heading_change_step.to_numpy()[1:])>320
        ratio=np.einsum("ij,ij->i",dt,df)/np.maximum(np.sum(df**2,axis=1),1e-12)
        straight=(np.abs(f.encoder_heading_change_rad.to_numpy()[1:])<np.deg2rad(1))&(np.linalg.norm(np.diff(y[:,:2],axis=0),axis=1)>.05)
        step=f.loc[f.encoder_location_change_step>0,"vive_location_change"].to_numpy()
        row=dict(run=i+1,turns=int(turn.sum()),offset_mm=1000*np.median(ratio[turn]),
                 current_turn_mm=1000*np.median(np.linalg.norm((dt-.07*df)[turn],axis=1)),
                 reverse_turn_mm=1000*np.median(np.linalg.norm((dt+.07*df)[turn],axis=1)),
                 forward_error_deg=np.median(np.degrees(abs(r.wrap_angle(np.arctan2(np.diff(y[:,0]),np.diff(y[:,1]))[straight]-y[1:,2][straight])))),
                 step_sd_mm=1000*np.nanstd(step,ddof=1),
                 old_calibration_rms_mm=1000*np.sqrt(np.mean(np.sum(((X-X.mean(0))@old.T+Y.mean(0)-Y)**2,axis=1))),
                 new_calibration_rms_mm=1000*np.sqrt(np.mean(np.sum(((X-X.mean(0))@new.T+Y.mean(0)-Y)**2,axis=1))),
                 center_change_median_mm=1000*np.median(np.linalg.norm(ynew[:,:2]-y[:,:2],axis=1)),
                 yaw_change_median_deg=np.median(np.degrees(abs(r.wrap_angle(ynew[:,2]-y[:,2])))))
        rows.append(row)
        if i==9:
            prepared,_=r.original_vive_alignment(f)
            anchor=19; idx=np.arange(19,319)
            p=r.predict_rnn(prepared,archived).loc[idx].to_numpy()
            k=r.run_known_pose_ekf(prepared,r.POSITION_EKF,q,R,anchor,y[anchor]).loc[idx].to_numpy()
            revised_frame=f.copy()
            revised_frame[truth]=ynew
            summary(pd.concat([record(g,a,idx,condition,method)
                for g,condition in [(f,"archived"),(revised_frame,"alternative")]
                for a,method in [(p,"LSTM"),(k,"Position EKF")]]),"reference_sensitivity")
    pd.DataFrame(rows).to_csv(OUT/"calibration.csv",index=False)


if __name__ == "__main__":
    calibration()
