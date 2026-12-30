"""Fit one model with the recorded final-model stopping rule. Row indices are zero-based."""
import os, sys, time, json, math
from pathlib import Path
root=Path(__file__).resolve().parent
# The in-flight queue may still dispatch jobs from its original in-memory list.
# Check the current manifest before importing the training stack.
seed, fold = map(int,sys.argv[1:3])
variant=sys.argv[3]
if [seed,fold,variant] not in json.loads((root/'jobs.json').read_text()):
    print(f"Skipped unlisted fit {seed}_{fold}_{variant}")
    sys.exit(0)
sys.path.insert(0,str(root.parent/'iteration_2'))
import evaluate_iteration as e
from fit_iteration import tf, np, pd, r
job=f"{seed}_{fold}_{variant}"
tf.keras.utils.set_random_seed(seed)
tf.config.experimental.enable_op_determinism()
started=time.time()
if fold:
    test=fold-1
    stop=(test+1)%10
    ids=[i for i in range(10) if i not in (test,stop)]
    cal=e.calibrate([e.runs[i] for i in ids])
    data={i:e.apply(e.runs[i],cal) for i in range(10)}
    out=root/'folds'/str(seed)/'results'
    models=out.parent/'models'
    label=f"loro_b32_e500_fold_{fold:02d}_{variant}"
else:
    ids=list(range(8))
    stop=8
    data=e.runs
    out=models=root/'fits'
    label=variant
for p in (out,models):p.mkdir(parents=True,exist_ok=True)
def arrays(frame):
    x,y,ix=e.arrays(e.initialized(frame),variant)
    keep=ix>=21
    assert np.array_equal(ix[keep],np.arange(21,len(frame)))
    return x[keep],y[keep],ix[keep]
def targets(y):
    return y[:,:2],np.column_stack([np.sin(y[:,2]),np.cos(y[:,2])])
x,y=map(np.concatenate,zip(*(arrays(data[i])[:2] for i in ids)))
xv,yv,_=arrays(data[stop])
assert np.isfinite(x).all() and np.isfinite(xv).all()
state=dict(job=job,seed=seed,fold=fold,variant=variant,fit_runs=[i+1 for i in ids],stop_run=stop+1,
           train_n=len(x),valid_n=len(xv),started=started,epoch=0,tf_version=tf.__version__,complete=False)
def publish(**kw):
    state.update(kw,updated=time.time())
    dest=root/'status'/f'{job}.json'
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(state,indent=2,allow_nan=False)+'\n')
    tmp.replace(dest)
publish()
class Progress(tf.keras.callbacks.Callback):
    def on_epoch_end(self,epoch,logs=None):
        val=float(logs['val_loss'])
        if not math.isfinite(val):raise ValueError('non-finite validation loss')
        if val<state.get('best_val_loss',float('inf')):
            state.update(best_epoch=epoch+1,best_val_loss=val)
        publish(epoch=epoch+1,val_loss=val)
inp=tf.keras.Input((20,8))
norm=tf.keras.layers.Normalization()
norm.adapt(x)
z=tf.keras.layers.LSTM(32,return_sequences=True,recurrent_dropout=.025)(norm(inp))
z=tf.keras.layers.LayerNormalization()(z)
z=tf.keras.layers.LSTM(8,dropout=.01,recurrent_dropout=.05)(z)
model=tf.keras.Model(inp,[tf.keras.layers.Dense(2)(z),tf.keras.layers.Dense(2,activation="tanh")(z)])
model.compile(tf.keras.optimizers.Nadam(.0033727437257766724),loss=['mse','mse'])
callback=tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=50,restore_best_weights=True)
hist=out/f'{label}_history.csv'
h=model.fit(x,targets(y),validation_data=(xv,targets(yv)),batch_size=32,epochs=500,verbose=0,
            callbacks=[callback,tf.keras.callbacks.CSVLogger(str(hist)),Progress()])
assert state['best_epoch']==int(np.argmin(h.history['val_loss']))+1
assert state['epoch']==500 or state['epoch']-state['best_epoch']==50
# Restore explicitly also on older Keras versions that only restore when stopped early.
model.set_weights(callback.best_weights)
loss=float(model.evaluate(xv,targets(yv),batch_size=32,verbose=0)[0])
np.testing.assert_allclose(loss,state['best_val_loss'],rtol=2e-5,atol=1e-7)
path=models/(label+'.keras')
model.save(path)
if fold:
    frame=e.initialized(data[test])
    xt,_,ix=arrays(data[test])
    p,a=model.predict(xt,batch_size=32,verbose=0)
    pose=np.column_stack([p,np.arctan2(a[:,0],a[:,1])])
    trace=e.record(frame,pose,ix,fold,f'LSTM {variant}')
    trace[['x_m','y_m','heading_rad']]=pose
    dest=out/f'{label}_trace.csv'
else:
    rows=[]
    for name,f in e.live.items():
        xt,yt,ix=arrays(f)
        valid=ix<=319
        assert valid.sum()==299
        p,a=model.predict(xt[valid],batch_size=32,verbose=0)
        err=np.linalg.norm(p-yt[valid,:2],axis=1)*1000
        ang=np.degrees(abs(r.wrap_angle(np.arctan2(a[:,0],a[:,1])-yt[valid,2])))
        rows.append([name,len(err),np.median(err),np.quantile(err,.9),np.median(ang),np.quantile(ang,.9)])
    trace=pd.DataFrame(rows,columns=['run','n','position_median_mm','position_p90_mm','heading_median_deg','heading_p90_deg'])
    dest=out/f'{label}_replay.csv'
assert np.isfinite(trace.select_dtypes('number')).all().all()
tmp=dest.with_suffix('.tmp')
trace.to_csv(tmp,index=False)
tmp.replace(dest)
publish(complete=True,restored_loss=loss,elapsed=time.time()-started,model=str(path.relative_to(root)),
        history=str(hist.relative_to(root)),results=str(dest.relative_to(root)))
print(state,flush=True)
