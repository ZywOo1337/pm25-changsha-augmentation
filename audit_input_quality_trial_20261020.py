"""Zero-fit verification of the quality trial; no training runner imported."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from audit_pipeline_bugs_20261020 import forward

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'outputs/input_quality_trial_20261020';OLD=ROOT/'outputs/oof_spatial_correction_20261019'
def js(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def csv(p):return pd.read_csv(p,float_precision='round_trip')
def bank(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-9,rtol=1e-12)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def projection(a):
    q=np.maximum(a,0)
    if q.sum()<=1:return q
    first=np.clip((a[0]-a[1]+1)/2,0,1);return np.array([first,1-first])

def main():
    protocol=js(OUT/'protocol_before_training.json');assert protocol['numeric_cap']=='2021-02-21'
    assert js(OUT/'training_complete.json')['completed'] and js(OUT/'meta_complete.json')['completed']
    hashes=js(OUT/'source_hashes.json');assert all(sha(p)==h for p,h in hashes.items())
    a=bank(OUT/'training_features.npz');assert max(a['dates'])=='2021-02-21'
    original=bank(OLD/'training_features.npz');eq(a['y'],original['y']);eq(a['old_base'],np.maximum(original['base'],0))
    # All pollutant concentrations/history inputs in repaired branch are nonnegative.
    for indexes in [[0,1],list(range(20,26)),[46,47,48,50,51,52,54,55]]:assert (a['X'][:,:,indexes]>=0).all()
    registry=csv(ROOT/'outputs/pipeline_bug_audit_20261020/reference_provenance_registry.csv')
    for c,city in enumerate(['长沙','湘潭','株洲']):
        hours=registry[registry.city.eq(city)].set_index('date').loc[a['dates'],'archive_valid_hours'].to_numpy()
        assert np.array_equal(hours,a['coverage'][:,c]);eq(a['quality'][:,c],np.where(hours<20,.25,1))
    replays=[];maxerror=0.;heads=[];daily=csv(OUT/'all_daily_predictions.csv');daily['fold']=daily.fold.astype(str)
    for job in js(OUT/'jobs.json'):
        seed,fold,branch=job['seed'],job['fold'],job['branch'];folder=OUT/f'experts/seed_{seed}/fold_{fold}/{branch}'
        sp=bank(OUT/f'split_{fold}.npz');rows=sp['train_rows'];ev=sp['evaluation_days'];fit=bank(folder/'fit_arrays.npz')
        assert max(a['dates'][rows//3])<=str(np.datetime64(a['dates'][ev[0]])-np.timedelta64(8,'D'))
        eq(fit['X'],a['X'].reshape(-1,65)[rows,:59]);eq(fit['y'],a['y'].ravel()[rows]-a['base'].ravel()[rows])
        assert (a['y'].ravel()[rows]>=0).all()
        w=a['quality'].ravel()[rows] if branch=='Q' else np.ones(len(rows));w=w/w.mean();eq(fit['weight'],w)
        model=js(folder/'model.json');assert len(model['oblivious_trees'])==1200
        pred=np.maximum(forward(model,a['X'][ev,0,:59])+a['base'][ev,0],0)
        saved=csv(folder/'predictions_NO_LABELS.csv');assert saved.date.tolist()==a['dates'][ev].tolist();eq(pred,saved.predicted_pm25)
        error=float(np.max(abs(pred-saved.predicted_pm25)));maxerror=max(error,maxerror)
        receipt=js(folder/'fit_receipt.json');assert not receipt['evaluation_supplied_to_fit'] and not receipt['early_stopping']
        replays.append(dict(**job,maximum_error=error))
    for modelpath in (OUT/'heads').glob('seed_*/fold_*/*/model.npz'):
        folder=modelpath.parent;seed=int(folder.parent.parent.name.split('_')[1]);fold=folder.parent.name.split('_')[1];arm=folder.name
        branch,kind=arm.split('_');m=bank(modelpath);f=bank(folder/'fit_arrays.npz');e=bank(folder/'evaluation_NO_LABELS.npz');r=csv(folder/'training_OOF_rows.csv')
        assert max(f['dates'])<min(e['dates']);assert len(r)=={'2018':358,'2019':723,'2020':1089}[fold]
        assert ((f['dates'].astype('datetime64[D]')-f['expert_train_end'].astype('datetime64[D]'))>=np.timedelta64(8,'D')).all()
        ids=pd.Index(a['dates']).get_indexer(r.date);assert (ids>=0).all();eq(r.y,a['y'][ids,0]);eq(r.base,a['old_base'][ids,0])
        eq(r[['chem0','chem1','chem2']],a['X'][ids,0,62:65]);eq(r.quality,a['quality'][ids,0])
        # Recheck OOF expert origin and predictions rather than trusting meta rows.
        for origin,part in r.groupby('origin'):
            origin=str(origin);dpath=OLD/(f'inner_seed_{seed}/L56_local' if origin=='2017' else f'final_experts/seed_{seed}/fold_{origin}/L56_local')
            d=csv(dpath/'predictions.csv').set_index('date');p=csv(OUT/f'experts/seed_{seed}/fold_{origin}/{branch}/predictions_NO_LABELS.csv').set_index('date')
            eq(part.pD,d.loc[part.date,'predicted_pm25']);eq(part.pR,p.loc[part.date,'predicted_pm25'])
        eq(m['mean'],r[['chem0','chem1','chem2']].mean().to_numpy());eq(m['scale'],r[['chem0','chem1','chem2']].std(ddof=0).to_numpy());eq(m['s'],np.std(r.y-r.base))
        w=r.quality.to_numpy() if branch=='Q' else np.ones(len(r));w=w/w.mean();eq(f['weights'],w)
        H=np.column_stack([(r.pD-r.base)/float(m['s']),(r.pR-r.base)/float(m['s'])])
        if kind!='C':H=np.column_stack([H,np.ones(len(r)),(r[['chem0','chem1','chem2']].to_numpy()-m['mean'])/m['scale']])
        q=(r.y-r.base).to_numpy()/float(m['s']);eq(H,f['H']);eq(q,f['q'])
        theta=m['theta'];assert theta[:2].min()>=-1e-9 and theta[:2].sum()<=1+1e-9
        g=2*H.T@(w*(H@theta-q))/len(r);obj=np.mean(w*(H@theta-q)**2)
        if kind!='C':
            active=np.array([theta[3]<0,theta[4]>0,theta[5]<0]);eta=.2 if kind=='P' else 0
            g[3:]+=.02*theta[3:]+2*eta*theta[3:]*active;obj+=.01*np.sum(theta[3:]**2)+eta*np.sum(theta[3:][active]**2)
        kkt=max(abs(theta[:2]-projection(theta[:2]-g[:2])).max(),abs(g[2:]).max() if len(g)>2 else 0)
        receipt=js(folder/'fit_receipt.json');assert kkt<=receipt['KKT_limit'];eq(obj,receipt['objective'])
        ev_ids=pd.Index(a['dates']).get_indexer(e['dates']);assert (ev_ids>=0).all();eq(e['base'],a['old_base'][ev_ids,0]);eq(e['chemistry'],a['X'][ev_ids,0,62:65])
        pD=csv(OLD/f'final_experts/seed_{seed}/fold_{fold}/L56_local/predictions.csv');pR=csv(OUT/f'experts/seed_{seed}/fold_{fold}/{branch}/predictions_NO_LABELS.csv')
        eq(e['pD'],pD.predicted_pm25);eq(e['pR'],pR.predicted_pm25)
        he=np.column_stack([(e['pD']-e['base'])/float(m['s']),(e['pR']-e['base'])/float(m['s'])])
        if kind!='C':he=np.column_stack([he,np.ones(len(he)),(e['chemistry']-m['mean'])/m['scale']])
        pred=np.maximum(e['base']+float(m['s'])*(he@theta),0)
        part=daily[daily.seed.eq(seed)&daily.fold.eq(fold)&daily.arm.eq(arm)];assert part.date.tolist()==e['dates'].tolist();eq(part.predicted_pm25,pred);eq(part.observed_pm25,a['y'][ev_ids,0])
        heads.append(dict(seed=seed,fold=fold,arm=arm,KKT=kkt,maximum_forward_error=float(abs(pred-part.predicted_pm25).max())))
    # Independent arithmetic for pooled RMSE and integer missed/false counts.
    metrics=csv(OUT/'fold_metrics.csv');events=csv(OUT/'event_metrics.csv');pool=csv(OUT/'pooled_metrics.csv')
    for (seed,arm),part in daily.groupby(['seed','arm']):
        actual=pool[pool.seed.eq(seed)&pool.arm.eq(arm)].iloc[0];y=part.observed_pm25.to_numpy();err=part.predicted_pm25.to_numpy()-y
        for label,mask in [('all',np.ones(len(y),bool)),('high',y>75),('clean',y<=75)]:eq(actual['rmse_'+label],np.sqrt(np.mean(err[mask]**2)))
        mm=metrics[metrics.seed.eq(seed)&metrics.arm.eq(arm)];ee=events[events.seed.eq(seed)&events.arm.eq(arm)]
        eq(actual.n_missed_events,(~ee.matched).sum());eq(actual.n_false_predicted_events,mm.n_predicted_events.sum()-ee.matched.sum())
        eq(actual.matched_peak_time_absolute_error_sum,ee.peak_offset_days.abs().sum())
    decision=js(OUT/'screening_decision.json')
    for gate in decision['gates']:
        seed,arm=gate['seed'],gate['arm'];c=pool[pool.seed.eq(seed)&pool.arm.eq('old_C')].iloc[0];p=pool[pool.seed.eq(seed)&pool.arm.eq(arm)].iloc[0]
        checks={k:bool(p[k]<=c[k]+1e-10) for k in ['rmse_all','rmse_clean','n_missed_events','n_false_predicted_events','matched_peak_time_absolute_error_sum']};checks['rmse_high']=bool(p.rmse_high<c.rmse_high-1e-10)
        assert checks==gate['checks'] and all(checks.values())==gate['passed']
    assert len(replays)==24 and len(heads)==54 and len(metrics)==81 and len(events)==1458
    pd.DataFrame(replays).to_csv(OUT/'independent_tree_replays.csv',index=False);pd.DataFrame(heads).to_csv(OUT/'independent_head_checks.csv',index=False)
    assert all(sha(p)==h for p,h in hashes.items())
    result=dict(verified=True,new_audit_fits=0,tree_models_replayed=len(replays),head_models_replayed=len(heads),
        largest_tree_forward_error=maxerror,largest_head_KKT=max(r['KKT'] for r in heads),fold_groups=81,event_rows=1458,
        all_original_targets_retained=True,all_incomplete_archive_concentrations_unused=True,numeric_cap='2021-02-21',
        historical_sources_unchanged=len(hashes),primary_passed_all_three=decision['primary_passed_all_three'],auditor_sha256=sha(__file__))
    (OUT/'audit_receipt.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
