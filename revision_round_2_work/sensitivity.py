from replay import *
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
            anchor=19; idx=np.arange(20,320)
            p=r.predict_rnn(prepared,archived).loc[idx].to_numpy()
            k=r.run_known_pose_ekf(prepared,r.POSITION_EKF,q,R,anchor,y[anchor]).loc[idx].to_numpy()
            revised_frame=f.copy()
            revised_frame[truth]=ynew
            summary(pd.concat([record(g,a,idx,condition,method)
                for g,condition in [(f,"archived"),(revised_frame,"alternative")]
                for a,method in [(p,"LSTM"),(k,"Position EKF")]]),"reference_sensitivity")
    pd.DataFrame(rows).to_csv(OUT/"calibration.csv",index=False)

def recovery():
    source=ROUND1/"outputs/WP2_stress_test"
    events=pd.read_csv(source/"selected_splices.csv")
    original=pd.read_csv(source/"event_error_traces.csv").rename(columns={
        "position_error_m":"position_mm","absolute_heading_error_deg":"heading_deg","steps_after_splice":"step"})
    original["position_mm"]*=1000
    original["condition"]="Capture"
    protocol=r.StressProtocol()
    model=tf.keras.models.load_model(PUBLIC/"models/rnn/rnn.keras",compile=False)
    q,R=r.estimate_covariances([runs[i] for i in range(8)])
    segments={}
    for name,f in live.items():
        f=r.derive_vlp_angles(f.copy())
        segments[name]=(f,r.predict_rnn(f,model),
                       r.run_known_pose_ekf(f,r.POSITION_EKF,q,R,0,np.zeros(3)))
    nominal=[]
    for e in events.itertuples():
        f,p,k=segments[e.run]
        ix=np.arange(e.pre_splice_index+1,e.pre_splice_index+51)
        for method,a in [("LSTM",p),("Position-only EKF",k)]:
            b=record(f,a.loc[ix].to_numpy(),ix,e.run,method)
            b=b.assign(event_id=e.event_id,scenario=e.scenario,step=np.arange(50),condition="Nominal")
            nominal.append(b.drop(columns="index"))
    traces=pd.concat([original,*nominal],ignore_index=True)
    assert len(traces)==150*2*2*50 and not traces[["heading_deg","position_mm"]].isna().any().any()
    traces.to_csv(OUT/"recovery_trace.csv",index=False)
    per=[]
    for key,g in traces.groupby(["event_id","scenario","run","method","condition"]):
        g=g.sort_values("step")
        ok,first,*_=r.recovery_result(g.position_mm.to_numpy()/1000,g.heading_deg.to_numpy(),protocol)
        per.append(dict(zip(["event","scenario","run","method","condition"],key),recovered=ok,first_step=first,
                        horizon_position_mm=g.position_mm.iloc[-1],horizon_heading_deg=g.heading_deg.iloc[-1],
                        median_position_mm=g.position_mm.median(),median_heading_deg=g.heading_deg.median()))
    pd.DataFrame(per).to_csv(OUT/"recovery_by_event.csv",index=False)

def grid():
    train,test=wp._load_cnc_frames(ROOT)
    cols=["L1","L2","L3","L4"]
    xy=["cnc_x","cnc_y"]
    overlap = set(map(tuple,train[xy].to_numpy())) & set(map(tuple,test[xy].to_numpy()))
    test = test.loc[[tuple(point) not in overlap for point in test[xy].to_numpy()]].copy()
    assert len(test) > 0
    scaler,archived,*_=wp._load_vlp_model(ROOT)
    model=tf.keras.models.load_model(PUBLIC/"models/rnn/rnn.keras",compile=False)
    f=initialized(runs[9])
    # Reserve interleaved 200 mm blocks from the training survey for early stopping.
    origin=train[xy].min().to_numpy()
    coords=train[xy].to_numpy()-origin
    hold=(np.floor(coords[:,0]/200)+2*np.floor(coords[:,1]/200))%5==0
    rows=[]; traces=[]
    for label, spacing in (("Archived 25",25),("Matched 25",25),("Matched 50",50),("Matched 100",100)):
        if label=="Archived 25":
            predictor=lambda x:wp._vlp_predict_m(x,scaler,archived)
            count=len(train)
        else:
            tf.keras.utils.set_random_seed(2026)
            on_grid=np.isclose(coords%spacing,0).all(axis=1)
            select=on_grid & ~hold
            assert select.any() and hold.any() and not (select & hold).any()
            count=int(select.sum())
            scale=StandardScaler().fit(train.loc[select,cols])
            m=tf.keras.models.clone_model(archived)
            m.compile(tf.keras.optimizers.Adam(.01),loss="mse")
            h=m.fit(scale.transform(train.loc[select,cols]),train.loc[select,xy],
                    validation_data=(scale.transform(train.loc[hold,cols]),train.loc[hold,xy]),
                    epochs=600,batch_size=32,verbose=0,
                    callbacks=[tf.keras.callbacks.LearningRateScheduler(lambda epoch:.01*.995**epoch),
                               tf.keras.callbacks.EarlyStopping(patience=30,restore_best_weights=True)])
            pd.DataFrame(h.history).to_csv(OUT/f"grid_{spacing}_history.csv",index=False)
            m.save(models/f"fingerprint_{spacing}.keras")
            pd.DataFrame({"feature":cols,"mean":scale.mean_,"scale":scale.scale_}).to_csv(
                OUT/f"grid_{spacing}_scaler.csv",index=False)
            predictor=lambda x:m.predict(scale.transform(x[cols]),verbose=0)/1000
        error=1000*np.linalg.norm(predictor(test[cols])-test[xy].to_numpy()/1000,axis=1)
        rows.append(dict(model=label,spacing_mm=spacing,training_rows=count,validation_rows=len(error),
                         validation_median_mm=np.median(error),validation_p90_mm=np.quantile(error,.9)))
        g=f.copy()
        g[vlp]=predictor(f[cols])
        g=r.derive_vlp_angles(g)
        ix=np.arange(20,320)
        p=r.predict_rnn(g,model).loc[ix].to_numpy()
        traces.extend([record(g,p,ix,label,"Frozen LSTM"),
                       record(g,g.loc[ix,vlp+["vlp_heading_hist_rad"]].to_numpy(),ix,label,"VLP")])
        print(spacing,rows[-1],flush=True)
    pd.DataFrame(rows).to_csv(OUT/"grid_cnc.csv",index=False)
    summary(pd.concat(traces),"grid_navigation")

if __name__=="__main__":
    globals()[sys.argv[1]]()
