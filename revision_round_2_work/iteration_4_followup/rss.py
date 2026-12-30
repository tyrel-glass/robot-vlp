from pathlib import Path
import sys
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent/'cnc_offset_check'),str(here.parent/'iteration_2')]
import calculate as c
import evaluate_iteration as e
from evaluate_iteration import np,pd,r,tf
import pickle
f=e.initialized(e.runs[9])
model_dir=c.ROOT/'models/vlp/CNC'
m=pickle.loads((model_dir/'CNC_vlp_models.pkl').read_bytes())['high_acc']
vlp_model=c.load_model(model_dir/m['model_path'],compile=False)
lstm=tf.keras.models.load_model(here/'fits/incremental.keras',compile=False)
e.OUT=here
_,field,R=e.spatial_calibration()
q,_=r.estimate_covariances([e.runs[i] for i in e.FIT])
rng=np.random.default_rng(2026)
rows=[]
protocol=[('Baseline','None',0,0,np.ones((len(f),4)))]
for j,led in enumerate(c.RSS):
    for level in [-.2,-.1,-.05,.05,.1,.2]:
        gains=np.ones((len(f),4))
        gains[:,j]+=level
        protocol.append(('Single carrier',led,level,0,gains))
for level in [.02,.05,.1]:
    for draw in range(30):
        protocol.append(('Random','All',level,draw,np.maximum(.01,1+rng.normal(0,level,(len(f),4)))))
for kind, led, level, draw, gains in protocol:
    g=f.copy()
    g[c.RSS]=g[c.RSS].to_numpy()*gains
    g[e.vlp]=c.predict_mm(g,m['scaler'],vlp_model)/1000
    g=r.derive_vlp_angles(g)
    x,_,ix=e.arrays(g,'incremental')
    keep=(ix>=21)&(ix<=319)
    ix=ix[keep]
    p,h=lstm(x[keep],training=False)
    for label,pose in [('Incremental LSTM',np.column_stack((p,np.arctan2(h[:,0],h[:,1])))),
                       ('Spatial EKF',e.spatial_ekf(g,q,R,field)[ix]),
                       ('VLP',g.loc[ix,e.vlp+['vlp_heading_hist_rad']].to_numpy())]:
        t=e.record(g,pose,ix,10,label)
        rows.append([kind,led,level,draw,label,t.position_mm.median(),t.position_mm.quantile(.9),t.heading_deg.median(),t.heading_deg.quantile(.9)])
pd.DataFrame(rows,columns=['condition','carrier','fraction','draw','method','position_median_mm','position_p90_mm','heading_median_deg','heading_p90_deg']).to_csv(here/'rss_results.csv',index=False)
