import run_tabpfn_increment_20261020 as r
import numpy as np,pickle,torch
torch.set_num_threads(4)
p=r.OUT/'fits/2017/42/R'
ev=r.bank(r.OUT/'inputs/2017/evaluation_NO_LABELS.npz')
with (p/'fitted_model.pkl').open('rb') as f:m=pickle.load(f)
saved=r.frame(p/'predictions_NO_LABELS.csv').model_output.to_numpy()
a=m.predict(ev['X']).astype(float);b=m.predict(ev['X']).astype(float)
i=np.argmax(abs(a-saved));print('saved',float(abs(a-saved).max()),'repeat',float(abs(a-b).max()),'i',i,'date',ev['dates'][i],flush=True)
print('isolate',m.predict(ev['X'][i:i+1]),a[i],flush=True)
r.dump(r.OUT/'replay_diagnostic.json',dict(saved_maxdiff=float(abs(a-saved).max()),repeat_maxdiff=float(abs(a-b).max()),index=int(i),date=str(ev['dates'][i])))
