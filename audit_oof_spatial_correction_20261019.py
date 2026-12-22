"""Separate zero-fit replay and chronology/convex-KKT/metric audit.

No experiment runner or new solver is imported. JSON tree arithmetic and event
matching use the pre-existing independently implemented audit oracles.
"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import argparse, hashlib, json
import numpy as np
import pandas as pd
import audit_chemistry_spatial_20261019 as chem
import audit_local_residual_factorial_20261019 as previous

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/oof_spatial_correction_20261019'
REVIEW=ROOT/'diagnostics/oof_spatial_review_20261019'
FOLDS=chem.FOLDS; SEEDS=[42,2026,3407]
EXPERTS=['L56_local','R59_shared_residual']
KINDS={'C_oof_simplex':'C','A_oof_additive':'A','P_oof_softphysics':'P'}
PRIMARY='P_oof_softphysics'; ARMS=EXPERTS+list(KINDS)
NAMES=['contrast_NO2','contrast_DI','contrast_RI_proxy']
SOURCES={}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def track(p):
    p=Path(p).resolve(); h=sha(p)
    assert str(p) not in SOURCES or SOURCES[str(p)]==h,p
    SOURCES[str(p)]=h; return p
def read(p): return json.loads(track(p).read_text(encoding='utf-8-sig'))
def csv(p): return pd.read_csv(track(p),float_precision='round_trip')
def bank(p):
    with np.load(track(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def dump(p,x):
    assert not p.exists(),p
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def hashes():
    for name in ['source_hashes.json','legacy_protection_hashes.json','meta_input_source_hashes.json']:
        for p,h in read(OUT/name).items(): assert sha(track(p))==h,p
def equal(a,b): np.testing.assert_allclose(a,b,atol=1e-10,rtol=1e-12)
def norm(f):
    if 'fold' in f:f['fold']=f.fold.astype(str)
    return f
def project(v):
    w=np.maximum(v,0.)
    if w.sum()<=1:return w
    first=float(np.clip((1.+v[0]-v[1])/2.,0.,1.))
    return np.array([first,1-first])

def features():
    chem.OUT=OUT
    a,names,splits=chem.feature_setup()
    for p,h in chem.SOURCES.items():assert sha(track(p))==h,p
    assert a['dates'][-1]=='2021-02-21'
    return a,names,splits

def tree(folder,a,names,rows,vi,direct,params,seed):
    columns=56 if direct else 59
    X=a['X'].reshape(-1,65);Y=a['y'].reshape(-1);B=a['base'].reshape(-1)
    target=Y[rows] if direct else Y[rows]-B[rows]
    fit=bank(folder/'fit_arrays.npz')
    np.testing.assert_array_equal(fit['X'],X[rows,:columns]);np.testing.assert_array_equal(fit['y'],target)
    np.testing.assert_array_equal(fit['weight'],np.ones(len(rows)))
    if 'row_ids' in fit:np.testing.assert_array_equal(fit['row_ids'],rows)
    model=read(folder/'model.json');assert len(model['oblivious_trees'])==1200
    saved_names=fit['feature_names'].astype(str).tolist()
    assert [f['feature_id'] for f in model['features_info']['float_features']]==saved_names
    if saved_names!=names[:columns]:
        assert direct and seed==42 and 'final_experts' in folder.parts
        assert saved_names[:46]==names[:46]  # historical peer-label aliases; X alignment above is exact.
        original=read(ROOT/'outputs/spatial_information_pilot_20261018/feature_names.json')['S56_neighbour_same_day']
        assert saved_names==original
    effective=read(folder/'effective_parameters.json');assert effective['random_seed']==seed
    for k,v in params.items():
        if k in effective:
            if isinstance(v,float):np.testing.assert_allclose(effective[k],v,atol=1e-9,rtol=1e-6)
            else:assert effective[k]==v,(k,v,effective[k])
    learn=read(folder/'learn_metrics.json');assert set(learn)=={'learn'} and len(learn['learn']['RMSE'])==1200
    tree_out=chem.json_predict(model,X[vi*3,:columns]);raw=tree_out+(0 if direct else B[vi*3])
    saved=csv(folder/'predictions.csv');assert saved.date.tolist()==a['dates'][vi].tolist()
    equal(saved.observed_pm25,Y[vi*3])
    if 'tree_output' in saved:equal(saved.tree_output,tree_out)
    else:assert direct and seed==42 and 'final_experts' in folder.parts
    equal(saved.unclipped_prediction,raw);equal(saved.predicted_pm25,np.maximum(raw,0))
    return saved,float(np.max(abs(saved.predicted_pm25-np.maximum(raw,0))))

def meta_inputs(a,splits):
    inner=bank(OUT/'inner2017_split.npz');params=read(OUT/'protocol_before_training.json')['protocol']['parameters']
    names=read(OUT/'feature_names.json'); max_error=0.; cached={}
    for seed in SEEDS:
        blocks=[]
        for origin in ['2017','2018','2019']:
            if origin=='2017':
                si=inner;vi=si['prediction_days'];train_end='2017-02-21'
            else:
                si=splits[origin];vi=si['evaluation_days'];train_end=str(a['dates'][si['train_days'][-1]])
            frames={}
            for arm in EXPERTS:
                folder=(OUT/f'inner_seed_{seed}/{arm}') if origin=='2017' else (OUT/f'final_experts/seed_{seed}/fold_{origin}/{arm}')
                direct=arm=='L56_local';rows=si['local_train_rows'] if direct else si['shared_train_rows']
                f,error=tree(folder,a,names,rows,vi,direct,params,seed);max_error=max(max_error,error);frames[arm]=f
                cached[(seed,origin,arm)]=f
            item=pd.DataFrame(dict(date=a['dates'][vi],origin=origin,expert_train_end=train_end,
                reference_pm25=a['y'][vi,0],observed_lag1=a['X'][vi,0,20],b0=np.maximum(a['base'][vi,0],0),
                pD=frames[EXPERTS[0]].predicted_pm25,pR=frames[EXPERTS[1]].predicted_pm25))
            for j,name in enumerate(NAMES):item[name]=a['X'][vi,0,62+j]
            blocks.append(item)
        annual=pd.concat(blocks,ignore_index=True);assert len(annual)==1096 and annual.date.nunique()==1096
        for fold,_,_ in FOLDS:
            vi=splits[fold]['evaluation_days'];cut=str(a['dates'][splits[fold]['train_days'][-1]])
            expected=annual[annual.date.le(cut)].reset_index(drop=True)
            folder=OUT/f'meta_inputs/seed_{seed}/fold_{fold}';saved=csv(folder/'legal_meta_OOF_rows.csv')
            assert saved.date.tolist()==expected.date.tolist()
            assert len(saved)=={'2018':358,'2019':723,'2020':1089}[fold]
            for key in expected:
                if key in ['date','origin','expert_train_end']:assert saved[key].astype(str).tolist()==expected[key].astype(str).tolist()
                else:equal(saved[key],expected[key])
            assert ((pd.to_datetime(saved.date)-pd.to_datetime(saved.expert_train_end)).dt.days>=8).all()
            f=bank(folder/'fit_arrays.npz');x=expected[NAMES].to_numpy();base=expected.b0.to_numpy();y=expected.reference_pm25.to_numpy()
            mean=x.mean(0);scale=x.std(0);s=np.std(y-base)
            np.testing.assert_array_equal(f['mean'],mean);np.testing.assert_array_equal(f['scale'],scale);equal(f['s'],s)
            H=np.column_stack([(expected.pD-base)/s,(expected.pR-base)/s,np.ones(len(y)),(x-mean)/scale])
            equal(f['H'],H);equal(f['q'],(y-base)/s)
            evals=bank(folder/'evaluation_inputs_NO_LABELS.npz');assert set(evals)=={'dates','base','pD','pR','chemistry','observed_lag1'}
            np.testing.assert_array_equal(evals['dates'],a['dates'][vi]);equal(evals['base'],np.maximum(a['base'][vi,0],0))
            equal(evals['chemistry'],a['X'][vi,0,62:65])
            for arm,key in zip(EXPERTS,['pD','pR']):
                ff=csv(OUT/f'final_experts/seed_{seed}/fold_{fold}/{arm}/predictions.csv')
                equal(evals[key],ff.predicted_pm25)
    return max_error,cached

def freeze_audit():
    assert read(REVIEW/'precheck_receipt.json')['verified']
    a,names,splits=features();hashes();error,_=meta_inputs(a,splits)
    r=dict(verified=True,audit_fits=0,audit_optimizer_steps=0,new_JSON_models_replayed=6,cached_OOF_JSON_models_replayed=12,
           all_meta_rows_legal_and_frozen=True,rows=[358,723,1089],all_statistics_own_CS_past_OOF_only=True,
           no_evaluation_labels_in_meta_inputs=True,maximum_JSON_forward_error=error,numeric_cap='2021-02-21')
    dump(REVIEW/'meta_input_audit_receipt.json',r);dump(REVIEW/'meta_input_audit_hashes.json',SOURCES);print(json.dumps(r))

def final_audit():
    assert read(REVIEW/'meta_input_audit_receipt.json')['verified'];hashes()
    a,names,splits=features();protocol=read(OUT/'protocol_before_training.json')['protocol'];done=read(OUT/'run_complete.json')
    assert done['completed'] and done['actual_new_expert_tree_fits']==6 and done['actual_meta_problems']==27
    metrics=norm(csv(OUT/'fold_metrics.csv'));events=norm(csv(OUT/'event_metrics.csv'));daily=norm(csv(OUT/'all_daily_predictions.csv'))
    pools=csv(OUT/'pooled_metrics.csv');checks=[]; all_metrics=[];all_events=[];poolmap={};kkt_max=0.;forward_max=0.
    for seed in SEEDS:
        for fold,_,_ in FOLDS:
            si=splits[fold];vi=si['evaluation_days'];base=np.maximum(a['base'][vi,0],0)
            inputs=OUT/f'meta_inputs/seed_{seed}/fold_{fold}';fit=bank(inputs/'fit_arrays.npz');ev=bank(inputs/'evaluation_inputs_NO_LABELS.npz')
            for arm in ARMS:
                part=daily[daily.seed.eq(seed)&daily.fold.eq(fold)&daily.arm.eq(arm)]
                assert part.date.tolist()==a['dates'][vi].tolist()
                if arm in EXPERTS:
                    folder=OUT/f'final_experts/seed_{seed}/fold_{fold}/{arm}';direct=arm==EXPERTS[0]
                    rows=si['local_train_rows'] if direct else si['shared_train_rows']
                    expected,error=tree(folder,a,names,rows,vi,direct,protocol['parameters'],seed);pred=expected.predicted_pm25.to_numpy();forward_max=max(forward_max,error)
                else:
                    kind=KINDS[arm];folder=OUT/f'meta_models/seed_{seed}/fold_{fold}/{arm}';model=bank(folder/'model.npz');receipt=read(folder/'fit_receipt.json')
                    theta=model['theta'];H=fit['H'][:,:len(theta)];err=H@theta-fit['q'];gradient=2*H.T@err/len(err)
                    ridge=0.;sign=0.
                    if kind!='C':
                        active=np.array([theta[3]<0,theta[4]>0,theta[5]<0]);ridge=.01*sum(theta[3:]**2)
                        eta=.2 if kind=='P' else 0.;sign=eta*sum(theta[3:][active]**2)
                        gradient[3:]+=.02*theta[3:]+2*eta*theta[3:]*active
                    kkt=max(float(abs(theta[:2]-project(theta[:2]-gradient[:2])).max()),float(abs(gradient[2:]).max()) if len(theta)>2 else 0.)
                    assert theta[:2].min()>=-1e-9 and theta[:2].sum()<=1+1e-9 and kkt<receipt['KKT_limit']
                    equal(receipt['mse'],np.mean(err**2));equal(receipt['objective'],np.mean(err**2)+ridge+sign);kkt_max=max(kkt_max,kkt)
                    for name in ['mean','scale','s']:np.testing.assert_array_equal(model[name],fit[name])
                    mat=np.column_stack([(ev['pD']-base)/float(model['s']),(ev['pR']-base)/float(model['s'])])
                    if kind!='C':mat=np.column_stack([mat,np.ones(len(base)),(ev['chemistry']-model['mean'])/model['scale']])
                    raw=base+float(model['s'])*(mat@theta);pred=np.maximum(raw,0);equal(part.unclipped_prediction,raw)
                    if kind=='C':assert (pred>=np.minimum.reduce([base,ev['pD'],ev['pR']])-1e-8).all() and (pred<=np.maximum.reduce([base,ev['pD'],ev['pR']])+1e-8).all()
                    assert not receipt['evaluation_labels_read'] and not receipt['final_experts_refit']
                equal(part.predicted_pm25,pred)
                mm,ee=chem.metrics_oracle.scores(a['dates'][vi],a['y'][vi,0],a['X'][vi,0,20],pred)
                actual=metrics[metrics.seed.eq(seed)&metrics.fold.eq(fold)&metrics.arm.eq(arm)];assert len(actual)==1
                for key,val in mm.items():
                    if key in actual:chem.field_error(actual.iloc[0][key],val)
                observed=events[events.seed.eq(seed)&events.fold.eq(fold)&events.arm.eq(arm)].sort_values('event_id');assert len(observed)==len(ee)
                for (_,rr),item in zip(observed.iterrows(),ee):
                    for key,val in item.items():chem.field_error(rr[key],val)
                    all_events.append(dict(seed=seed,fold=fold,arm=arm,**item))
                all_metrics.append(dict(seed=seed,fold=fold,arm=arm,**mm));checks.append(dict(seed=seed,fold=fold,arm=arm,passed=True))
    assert len(checks)==45 and len(all_events)==810
    for seed in SEEDS:
        for arm in ARMS:
            ff=daily[daily.seed.eq(seed)&daily.arm.eq(arm)];ee=[r for r in all_events if r['seed']==seed and r['arm']==arm];mm=[r for r in all_metrics if r['seed']==seed and r['arm']==arm]
            result=previous.pool(ff,ee,mm);actual=pools[pools.seed.eq(seed)&pools.arm.eq(arm)].iloc[0]
            for key,val in result.items():
                if key in actual.index:chem.field_error(actual[key],val)
            poolmap[(seed,arm)]=result
    bm=norm(csv(OUT/'B0_fold_metrics.csv'));be=norm(csv(OUT/'B0_all54events.csv'));bd=norm(csv(OUT/'B0_all1089days.csv'));bmm=[];bee=[]
    for fold,_,_ in FOLDS:
        vi=splits[fold]['evaluation_days'];pred=np.maximum(a['base'][vi,0],0);part=bd[bd.fold.eq(fold)];equal(part.predicted_pm25,pred)
        mm,ee=chem.metrics_oracle.scores(a['dates'][vi],a['y'][vi,0],a['X'][vi,0,20],pred)
        for key,val in mm.items():
            if key in bm:chem.field_error(bm[bm.fold.eq(fold)].iloc[0][key],val)
        actual=be[be.fold.eq(fold)].sort_values('event_id');assert len(actual)==len(ee)
        for (_,rr),item in zip(actual.iterrows(),ee):
            for key,val in item.items():chem.field_error(rr[key],val)
        bmm.append(mm);bee.extend(ee)
    b0=previous.pool(bd,bee,bmm);stored=csv(OUT/'B0_pooled_one_predictor.csv').iloc[0]
    for key,val in b0.items():
        if key in stored.index:chem.field_error(stored[key],val)
    gate=read(OUT/'screening_decision.json');rows=[]
    for seed in SEEDS:
        p=poolmap[(seed,PRIMARY)];b=poolmap[(seed,EXPERTS[0])]
        req={k+'_not_more':bool(p[k]<=b[k]) for k in ['rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events','matched_peak_time_absolute_error_sum','event_peak_amplitude_rmse']}
        pf={m['fold']:m for m in all_metrics if m['seed']==seed and m['arm']==PRIMARY};cf={m['fold']:m for m in all_metrics if m['seed']==seed and m['arm']==EXPERTS[0]}
        req.update(weighted_timing_lower=p['weighted_timing_cost']<b['weighted_timing_cost'],timing_lower_in_two_folds=sum(pf[f]['weighted_timing_cost']<cf[f]['weighted_timing_cost'] for f,_,_ in FOLDS)>=2)
        br={k+'_not_more':bool(p[k]<=b0[k]) for k in ['rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events']}
        aligned=all(m['highest_event_matched'] and m['highest_event_offset_days']==0 and m['maximum_prediction_date']==m['peak_date'] for m in pf.values())
        rows.append(dict(seed=seed,requirements=req,primary_passed=all(req.values()),B0_requirements=br,stable_beyond_B0=all(br.values()),all_three_highest_processes_aligned=bool(aligned)))
    assert gate['results']==rows
    for p,h in SOURCES.items():assert sha(p)==h,p
    dump(REVIEW/'source_hashes.json',SOURCES)
    receipt=dict(verified=True,time=datetime.now(timezone(timedelta(hours=8))).isoformat(),audit_fits=0,audit_optimizer_steps=0,
        audit_implementation='Root-authored separate replay after auxiliary account limit; no runner/new-solver imports',
        cached_final_JSON_models_replayed=18,new_JSON_models_replayed_pre_meta=6,meta_KKT_models_verified=27,
        max_KKT_Linf=kkt_max,maximum_cached_JSON_forward_error=forward_max,fold_metric_rows=45,event_rows=810,daily_rows=16335,
        deterministic_B0_days=1089,deterministic_B0_events=54,all_gates_independently_rebuilt=True,
        numerical_cap='2021-02-21',old_internal_validation_read=False,outer_evaluation=False,
        primary_passed_all_three=gate['primary_passed_all_three'],stable_beyond_spatial_base_all_three=gate['stable_beyond_spatial_base_all_three'],
        all_nine_peak_cases_aligned=gate['all_nine_peak_cases_aligned'],auditor_sha256=sha(__file__))
    dump(REVIEW/'audit_receipt.json',receipt);print(json.dumps(receipt,ensure_ascii=False,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['freeze','final']);args=parser.parse_args()
    {'freeze':freeze_audit,'final':final_audit}[args.action]()
