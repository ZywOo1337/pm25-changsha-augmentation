"""Reconstruct inputs, direct per-row forward evaluation, independent convex certificate."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent;O=ROOT/'outputs/guarded_increment_20261020';S=ROOT/'outputs/copollutant_information_20261020'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def csv(p):return pd.read_csv(p,float_precision='round_trip')
def bank(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def check():
    for name in ['source_hashes.json','input_hashes.json']:
        for p,h in read(O/name).items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
def main():
    check();source=csv(S/'all_daily_predictions.csv');raw=csv(S/'daily_copollutants.csv');av=raw.groupby('date').valid_hours.min().ge(20);ex=bank(S/'extra_covariates.npz');records=[]
    for fold,start,end in [('2018','2018-03-01','2019-02-28'),('2019','2019-03-01','2020-02-29'),('2020','2020-03-01','2021-02-21')]:
        cutoff=str(np.datetime64(start)-np.timedelta64(8,'D'))
        for seed in [42,2026,3407]:
            c=source[(source.seed==seed)&(source.arm=='C_oof_simplex')].sort_values('date').reset_index(drop=True)
            e=source[(source.seed==seed)&(source.arm=='E83_copollutants')].sort_values('date').reset_index(drop=True)
            np.testing.assert_array_equal(c.date,e.date)
            ti=c.date<=cutoff;vi=(c.date>=start)&(c.date<=end)
            tr=bank(O/f'inputs/{fold}/{seed}/train.npz');ev=bank(O/f'inputs/{fold}/{seed}/evaluation_NO_LABELS.npz')
            assert 'y' not in ev
            for z,mask in [(tr,ti),(ev,vi)]:
                np.testing.assert_array_equal(z['date'],c.date[mask]);np.testing.assert_array_equal(z['C'],c.predicted_pm25[mask]);np.testing.assert_array_equal(z['E'],e.predicted_pm25[mask]);np.testing.assert_array_equal(z['available'],c.date[mask].map(av))
                np.testing.assert_allclose(z['chem'],ex['chem'][np.searchsorted(ex['dates'],c.date[mask])],equal_nan=True)
            np.testing.assert_array_equal(tr['y'],c.observed_pm25[ti])
            if len(tr['date']):assert (np.datetime64(ev['date'][0])-np.datetime64(tr['date'][-1]))==np.timedelta64(8,'D')
            for arm in ['S_symmetric','A_signed','P_signed_physics']:
                p=O/f'fits/{fold}/{seed}/{arm}';rec=read(p/'receipt.json');theta=np.array(rec['theta']);saved=csv(p/'predictions_NO_LABELS.csv');pred=[]
                for old,new,good in zip(ev['C'],ev['E'],ev['available']):
                    diff=(new-old) if good else 0
                    strength=theta[0] if len(theta)==1 or diff>=0 else theta[1]
                    pred.append(old+strength*diff)
                pred=np.array(pred);np.testing.assert_allclose(pred,saved.predicted_pm25,atol=1e-12,rtol=1e-13)
                assert ((pred>=np.minimum(ev['C'],ev['E'])-1e-10)&(pred<=np.maximum(ev['C'],ev['E'])+1e-10)).all()
                np.testing.assert_array_equal(pred[~ev['available']],ev['C'][~ev['available']])
                if rec['warmup']:
                    np.testing.assert_array_equal(pred,ev['C']);records.append(dict(fold=fold,seed=seed,arm=arm,warmup=True,forward_error=float(abs(pred-saved.predicted_pm25).max())));continue
                s=max(np.std(tr['y']-tr['C']),1.);delta=np.where(tr['available'],tr['E']-tr['C'],0)
                h=(delta[:,None] if len(theta)==1 else np.column_stack([np.maximum(delta,0),np.minimum(delta,0)]))/s
                q=(tr['y']-tr['C'])/s;good=tr['available'];chem=tr['chem'][good];z=(chem-chem.mean(0))/chem.std(0)
                vm=np.stack([np.mean(z[:,i,None]*h[good],axis=0) for i in range(3)])*np.array([1,-1,1])[:,None]
                eta=.2 if arm=='P_signed_physics' else 0
                def evaluate(th):
                    inc=h@th;error=inc-q;bad=np.maximum(-vm@th,0);loss=np.mean(error**2)+eta*np.sum(bad**2)
                    gradient=np.array([2*np.mean(h[:,j]*error)-2*eta*np.dot(vm[:,j],bad) for j in range(len(th))])
                    cons=[];jac=[]
                    for mask in [np.ones(len(q),bool),tr['y']<=75,tr['y']>75]:
                        cons.append(np.mean(error[mask]**2-q[mask]**2));jac.append([2*np.mean(h[mask,j]*error[mask]) for j in range(len(th))])
                    clean=tr['y']<=75;cross=np.maximum((tr['C'][clean]-75)/s+inc[clean],0);prior=np.maximum((tr['C'][clean]-75)/s,0)
                    cons.append(np.mean(cross**2-prior**2));jac.append([2*np.mean(cross*h[clean,j]) for j in range(len(th))])
                    return loss,gradient,np.array(cons),np.array(jac)
                loss,grad,cons,jac=evaluate(theta);sol=read(p/'solver.json');dual=np.array(sol['dual']);g=np.r_[cons,-theta,theta-1];j=np.vstack([jac,-np.eye(len(theta)),np.eye(len(theta))])
                assert (dual>=0).all() and g.max()<=1e-8
                stationarity=abs(grad+j.T@dual).max();complementarity=abs(g*dual).max();assert stationarity<=1e-6 and complementarity<=1e-7
                np.testing.assert_allclose(loss,sol['objective'],atol=1e-12)
                model=bank(p/'model.npz');np.testing.assert_allclose(vm,model['V'],atol=1e-12);np.testing.assert_allclose(model['theta'],theta,atol=1e-12)
                eps=1e-5;fd=[]
                for j0 in range(len(theta)):
                    step=np.eye(len(theta))[j0]*eps;fd.append((evaluate(theta+step)[0]-evaluate(theta-step)[0])/(2*eps))
                np.testing.assert_allclose(fd,grad,atol=1e-7,rtol=1e-6)
                records.append(dict(fold=fold,seed=seed,arm=arm,warmup=False,forward_error=float(abs(pred-saved.predicted_pm25).max()),stationarity=float(stationarity),complementarity=float(complementarity),constraint_max=float(g.max()),gradient_fd_error=float(abs(np.array(fd)-grad).max())))
    check();pd.DataFrame(records).to_csv(O/'independent_audit_details.csv',index=False)
    out=dict(verified=True,learned_models=18,warmup_replays=9,input_reconstruction=True,train_only_constraints=True,current_target_not_in_inference=True,chronology=True,convex_KKT_certificate=True,maximum_forward_error=max(x['forward_error'] for x in records),target_changes=0,fits=0)
    (O/'audit_receipt.json').write_text(json.dumps(out,indent=2),encoding='utf-8');print(out)
if __name__=='__main__':main()
