from pathlib import Path
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'iteration_2'))
import evaluate_iteration as e
from evaluate_iteration import np,pd,r,tf
m=tf.keras.models.load_model(here/'fits/incremental.keras',compile=False)
e.OUT=here
_,field,R=e.spatial_calibration()
q,_=r.estimate_covariances([e.runs[i] for i in e.FIT])
segments=pd.read_csv(e.ROUND1/'outputs/WP5_initialization/segment_definitions.csv')
rows=[]
for row in segments.itertuples():
    raw=e.live[row.run].iloc[row.initialization_index:row.evaluation_end_index+1].reset_index(drop=True)
    raw=r.derive_vlp_angles(raw)
    before=e.live[row.run].loc[row.raw_start_index,e.vlp].to_numpy(float)
    second=raw.loc[0,e.vlp].to_numpy(float)
    course=r.heading_from_two_positions(before,second)
    start=raw.loc[0,e.truth].to_numpy(float)
    for condition,initial in [('Vive',start),('Two-fix VLP',np.r_[second,course])]:
        f=r.reintegrate_encoder_pose(raw,initial)
        x,_,idx=e.arrays(f,'incremental')
        keep=idx>=21
        p,h=m(x[keep],training=False)
        for label,pose in [('Incremental LSTM',np.column_stack((p,np.arctan2(h[:,0],h[:,1])))),
                           ('Spatial EKF',e.spatial_ekf(f,q,R,field)[idx[keep]])]:
            t=e.record(f,pose,idx[keep],row.run,label)
            rows.append(t.assign(segment=row.segment_id,condition=condition))
pd.concat(rows).to_csv(here/'initialization_trace.csv',index=False)
