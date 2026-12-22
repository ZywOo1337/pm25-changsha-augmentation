"""First forecast-only patent-framework round; no previous model or bank reused."""
from pathlib import Path
from datetime import datetime
import json,sys,hashlib,shutil,platform
import sklearn
import numpy as np
import pandas as pd
import run_experiment as ex
import joblib,torch
from threadpoolctl import threadpool_limits
import forecast_daily_pipeline_20261022 as data
import patent_regional_gan_20261020 as gan
from audit_patent_core_20261020 import AP_CONFIG
from class_consistency_losses import APClassConsistency
from physics import exact_quotas
from run_patent_lipschitz_repair_20261020 import row_gate,bank_quality
from run_patent_anchor_mass_20261020 import anchor_weights
from repair_quota_allocation_20261021 import allocate

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/forecast_daily_pilot_20261022'
BASE_ARMS=['P_last','N_history']+list(data.FEATURE_SETS)
ARMS=BASE_ARMS+['G_no_cov','G_phys','D_no_cov','D_phys']
ROUTES=['no_cov','phys']
def dump(p,x):ex.dump_json(p,x)
def js(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def log(x):print(x,flush=True)

def prepare():
    OUT.mkdir(exist_ok=False)
    dump(OUT/'protocol_before_training.json',dict(
        task='At target-day00, predict next24h daily PM with only buffered historical observations; no target-day measured inputs',
        runtime=dict(python=sys.executable,python_version=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__,torch=torch.__version__,joblib=joblib.__version__),
        issue_time='target label date00:00',publication_buffer_hours=data.PUBLICATION_BUFFER_HOURS,
        lags=data.LAGS,history='Seven complete calendar days target−8 through target−2; missing dates never compressed',
        publication_limit='24h buffer assumed, actual publication latency unknown; not certified operational availability',
        numeric_cap=data.CAP,folds=data.FOLDS,seeds=data.SEEDS,arms=ARMS,
        new_GAN_fits=18,old_model_or_synthetic_bank_reuse=False,
        feature_sets=data.FEATURE_SETS,HGB='Fixed200/lr.05/leaves15/L2=1/no early stop; direct future target, no regional same-day decoder',
        shared_controls='Five deterministic HGB controls fitted once per historical fold; their shared baseline displayed once',
        evaluation='All arms share target-PM finite plus full historical-input availability, never require target-day NO2/O3/neighbor/met completeness',
        GAN_outputs='Future joint18 primitives plus recomputed WS/DI/RI; future fields are training labels only, never forecaster inference inputs',
        GAN_conditions='Seven buffered historical local states and latest available historical XT/ZZ PM; training AP target class used for augmentation only',
        GAN_class_population='Training forecast rows with complete future local joint state; no future evaluation row used to fit AP/scalers',
        GAN_config=gan.DEFAULT_CONFIG,AP_config=AP_CONFIG,
        quota='floor(.3*GAN-training endpoints), inverse AP frequency;64 fixed draws per quota slot, deterministic same-class pooled fill',
        constraints='Same DI/RI/peak soft constraints and hard domains/training support/AP/history/whole-bank qualification for both loss arms',
        history_gate='Generated target relative to latest observable target−2 state; envelope fitted on training same-horizon changes',
        downstream_synthesis='Copy parent historical features unchanged; append generated future PM as label only. Future synthetic environment is NOT a predictor input',
        weights='Parent plus k children each1/(1+k); exact matched real-duplicate controls',
        failure_policy='Reject whole failed bank, admit0 rows, fall back to identical-input H_full model',
        adoption='All9 physics banks qualify; each seed improves all/high RMSE vs H_full/no_cov/matched duplicate; high>=5% vs H_full, ordinary<=1% worse; missed/false and timing not worse than H_full; no fold high deterioration>5%; must beat persistence all/high',
        stages='Freeze protocol before AP/model fitting. Complete generation and qualifications before scoring. All failed runs retained',
        reference='Unimputed archive daily research reference, not official certified city daily',
        meteorology='Historical original supplied weather; upstream CTGAN fitting scope and daily window unknown. Weather/DI GAN results remain exploratory even if structural leakage tests pass',
        RI='NO2 daily+MDA8 mixed-operator proxy, not chemical conservation',
        research_scope='Previously reused development years; no independent test or algorithm novelty claim',
        old_estimation_scores='Do not compare percentage improvements to retrospective same-day estimation',
        no_curve_shift=True,no_outer_test=True,status='frozen_before_fitting'))
    sources=[ROOT/n for n in ['forecast_daily_pipeline_20261022.py',Path(__file__).name,'aligned_reference_pipeline_20261021.py',
        'patent_regional_gan_20261020.py','run_experiment.py','physics.py','class_consistency_losses.py',
        'run_patent_lipschitz_repair_20261020.py','run_patent_core_repair_20261020.py','run_patent_anchor_mass_20261020.py',
        'repair_quota_allocation_20261021.py','pm25_evaluation.py']]
    sources += [data.prior.REF/f'{c}.csv' for c in data.prior.CITIES]+[data.prior.OLD/'长沙.csv']
    dump(OUT/'protected_sources.json',{str(p):sha(p) for p in sources})
    snap=OUT/'code_snapshot';snap.mkdir()
    for p in sources:
        if p.suffix=='.py':shutil.copy2(p,snap/p.name)
    f,stamps=data.load();x=data.make_inputs(f);cal=data.availability(f,stamps,x)
    dump(OUT/'input_causality_checks.json',data.self_checks(f,stamps))
    cal.to_csv(OUT/'calendar_manifest.csv',index=False)
    availability=[]
    for fold in data.FOLDS:
        name=fold[0];trids,gids,ev=data.fold_ids(cal,fold);fd=OUT/f'fold_{name}';fd.mkdir()
        apframe=f.iloc[gids][['Date']+data.FULL].reset_index(drop=True)
        with threadpool_limits(limits=2):
            selected,selection=ex.fit_feature_selection(apframe,AP_CONFIG)
            labels,counts,centers,info=ex.cluster_training(apframe,selected,AP_CONFIG)
        raw=f[data.FULL].to_numpy(float);lo=raw[gids].min(0);span=np.maximum(np.ptp(raw[gids],axis=0),1e-8)
        context_ids=gids[:,None]-np.asarray(data.LAGS[::-1])[None,:]
        # Ascending context order is target−8,−7,...,−2.
        assert (np.diff(context_ids,axis=1)==1).all()
        context=((raw[context_ids,:18]-lo[:18])/span[:18]).astype(np.float32)
        real=((raw[gids]-lo)/span).astype(np.float32)
        regional=f[data.NEIGH].to_numpy()[gids-min(data.LAGS)]
        rlo=regional.min(0);rs=np.maximum(np.ptp(regional,axis=0),1e-8)
        means=np.stack([real[labels==c,:18].mean(0) for c in range(len(counts))])
        q=exact_quotas(counts,int(np.floor(.3*len(gids))))
        parent_positions=np.searchsorted(trids,gids);assert np.array_equal(trids[parent_positions],gids)
        f.iloc[trids][['Date']+data.FULL+data.NEIGH].to_csv(fd/'real_train.csv',index=False)
        x.iloc[trids].to_csv(fd/'historical_train_features.csv',index=False)
        centers.to_csv(fd/'centers.csv',index=False);dump(fd/'selection.json',selection)
        pd.DataFrame({'date':f.Date.iloc[gids].to_numpy(),'calendar_id':gids,'label':labels,'parent_index':parent_positions}).to_csv(fd/'AP_labels.csv',index=False)
        metadata=dict(fold=name,train_cutoff=fold[1],latest_label=f.Date.iloc[trids[-1]],
            last_training_label_source=str(stamps.iloc[trids[-1]]),n_train=len(trids),n_GAN_endpoints=len(gids),
            selected=selected,AP=info,quotas=q.tolist(),maximum=float(raw[gids,0].max()),
            conditioning='only history target−8..−2 and neighbors target−2',future_joint_state_is_output_only=True)
        dump(fd/'training_metadata.json',metadata)
        np.savez_compressed(fd/'training_bundle.npz',context=context,real=real,labels=labels,
            regional=((regional-rlo)/rs).astype(np.float32),minimum=lo,span=span,class_means=means,
            raw=raw[gids],previous=raw[gids-min(data.LAGS)],quotas=q,calendar_ids=gids,
            context_calendar_ids=context_ids,train_calendar_ids=trids,parent_positions=parent_positions,
            regions=regional,region_minimum=rlo,region_span=rs)
        availability.append(dict(fold=name,n_train=len(trids),GAN_endpoints=len(gids),calendar_n=len(ev),
            evaluable=int(cal.evaluable.iloc[ev].sum()),B=info['B'],clusters=len(counts),strict_trigger=info['expansion_triggered']))
    pd.DataFrame(availability).to_csv(OUT/'availability.csv',index=False)
    dump(OUT/'preparation_complete.json',dict(complete=True,AP_fits=3,HGB_fits=0,GAN_fits=0))
    log(pd.DataFrame(availability).to_string(index=False))

def state(fd):
    meta=js(fd/'training_metadata.json')
    with np.load(fd/'training_bundle.npz',allow_pickle=False) as n:z={k:n[k] for k in n.files}
    b={k:z[k] for k in ['context','real','labels','regional','minimum','span','class_means']}
    b.update(maximum=meta['maximum'],primitive_names=data.PRIMITIVES,full_names=data.FULL,metadata=meta)
    ap=APClassConsistency(meta['selected'],pd.read_csv(fd/'centers.csv'),meta['AP'])
    return b,z,ap,meta

def generate(fd,seed,route,b,z,ap,plan):
    dest=fd/f'seed_{seed}'/route
    if not (dest/'fit_audit.json').exists():gan.train_generator(b,True,route=='phys',seed,dest)
    assert js(dest/'fit_audit.json')['completed']
    if (dest/'qualification.json').exists():return js(dest/'qualification.json')
    g,mp=gan.restore_generator(dest/'model.pt');ids=plan['context_ids'].ravel();labels=np.repeat(plan['requested'],64);noise=plan['noise'].reshape(-1,8)
    pieces=[]
    for s in range(0,len(ids),512):
        ix=ids[s:s+512]
        with torch.no_grad():
            _,raw=mp(g(torch.tensor(b['context'][ix]),torch.tensor(noise[s:s+512]),torch.tensor(labels[s:s+512]),torch.tensor(b['regional'][ix])))
        pieces.append(raw.numpy())
    raw=np.concatenate(pieces).astype(float)
    good,parts=row_gate(raw,labels,ids,z['raw'],z['previous'],ap)
    baseline=z['regions'].mean(1);res=z['raw'][:,0]-baseline;fr=raw[:,0]-baseline[ids];tol=max(np.ptp(res),1e-8)*1e-6
    parts['history_regional_residual_support']=(fr>=res.min()-tol)&(fr<=res.max()+tol);good &= parts['history_regional_residual_support']
    grid=good.reshape(len(plan['requested']),64);has=grid.any(1);first=np.flatnonzero(has)*64+grid.argmax(1)[has]
    pick,allocation=allocate(good,plan['requested'],first);idx=ids[pick];accepted=raw[pick];lab=labels[pick]
    qa=bank_quality(accepted,lab,z['raw'],z['labels'],ap,z['quotas'],b['minimum'],b['span'])
    if len(idx):
        nr=np.bincount(z['labels'],minlength=len(z['quotas']));nf=np.bincount(lab,minlength=len(z['quotas']));w=nr[lab]/nf[lab];w/=w.sum()
        y=z['raw'][:,0];denom=max(y.std()*baseline.std(),1e-8)
        cr=np.mean((y-y.mean())*(baseline-baseline.mean()))/denom
        cf=np.sum(w*(accepted[:,0]-w@accepted[:,0])*(baseline[idx]-w@baseline[idx]))/denom
        qa['historical_region_covariance_error']=float(abs(cr-cf));qa['qualified']=bool(qa['qualified'] and abs(cr-cf)<=.20)
    else:qa['qualified']=False
    qa.update(fold=fd.name[5:],seed=seed,route=route,requested=len(plan['requested']),candidate_n=len(raw),
        accepted=len(idx),admitted_rows=len(idx) if qa['qualified'] else 0,model_sha256=sha(dest/'model.pt'))
    t=pd.DataFrame(accepted,columns=data.FULL);t['parent_index']=z['parent_positions'][idx];t['calendar_id']=z['calendar_ids'][idx];t['requested_class']=lab
    t.to_csv(dest/'accepted_joint_targets.csv',index=False)
    pd.DataFrame(allocation).to_csv(dest/'class_allocation.csv',index=False)
    np.savez_compressed(dest/'all_candidates.npz',raw=raw,eligible=good,selected_flat=pick,**{f'pass_{k}':v for k,v in parts.items()})
    dump(dest/'qualification.json',qa)
    log(f'BANK {fd.name} {seed} {route}: {len(idx)}/{len(plan["requested"])}, qualified={qa["qualified"]}')
    return qa

def train():
    if (OUT/'completion.json').exists():raise FileExistsError('Completed: do not train again')
    assert js(OUT/'preparation_complete.json')['complete']
    hashes=js(OUT/'protected_sources.json');assert all(sha(p)==h for p,h in hashes.items())
    banks=[]
    for fold in data.FOLDS:
        fd=OUT/f'fold_{fold[0]}';b,z,ap,meta=state(fd)
        for seed in data.SEEDS:
            sd=fd/f'seed_{seed}';sd.mkdir(exist_ok=True);pp=sd/'fixed_generation_plan.npz'
            if not pp.exists():
                rng=np.random.default_rng(seed+411022);req=np.repeat(np.arange(len(z['quotas'])),z['quotas'])
                ci=np.stack([rng.choice(np.flatnonzero(z['labels']==c),64,replace=True) for c in req]);noise=rng.normal(size=(len(req),64,8)).astype(np.float32)
                np.savez_compressed(pp,requested=req,context_ids=ci,noise=noise)
            with np.load(pp) as n:plan={k:n[k] for k in n.files}
            for route in ROUTES:
                log(f'TRAIN forecast GAN {fold[0]} seed {seed} {route}')
                banks.append(generate(fd,seed,route,b,z,ap,plan))
            a=torch.load(sd/'no_cov/initial_state.pt',weights_only=False);q=torch.load(sd/'phys/initial_state.pt',weights_only=False)
            assert all(torch.equal(a[k][n],q[k][n]) for k in ['generator','critic'] for n in a[k])
            with np.load(sd/'no_cov/shared_plan.npz') as a,np.load(sd/'phys/shared_plan.npz') as q:
                assert all(np.array_equal(a[k],q[k]) for k in a.files)
    dump(OUT/'all_qualifications.json',banks);dump(OUT/'generation_frozen_before_scoring.json',dict(complete=True,GAN_fits=18))
    f,stamps=data.load();x=data.make_inputs(f);cal=data.availability(f,stamps,x)
    records=[];ledger=[];foldmetrics=[];events=[];fit_count=0
    for fold in data.FOLDS:
        name=fold[0];fd=OUT/f'fold_{name}';trids,_,ev=data.fold_ids(cal,fold);ok=cal.evaluable.iloc[ev].to_numpy();vids=ev[ok]
        y=f.PM25.to_numpy();basemodels={}
        for arm,cols in data.FEATURE_SETS.items():
            model=ex.model_factory('hgb',42,{})
            with threadpool_limits(limits=2):model.fit(x.iloc[trids][cols],y[trids])
            path=fd/f'{arm}.joblib';joblib.dump(model,path);basemodels[arm]=(model,path);fit_count+=1
        for seed in data.SEEDS:
            sd=fd/f'seed_{seed}'
            for arm in ARMS:
                cols=[];weights=None;added=0;path=None;fitted=False;reason='shared deterministic real-only control'
                if arm=='P_last':p=x.iloc[vids].PM25_lag2.to_numpy();reason='latest available local persistence'
                elif arm=='N_history':p=x.iloc[vids][['XT_PM_lag2','ZZ_PM_lag2']].mean(axis=1).to_numpy();reason='latest available neighbor mean, no target-day data'
                else:
                    cols=data.FEATURE_SETS[arm] if arm in data.FEATURE_SETS else data.FEATURE_SETS['H_full']
                    if arm in data.FEATURE_SETS:model,path=basemodels[arm]
                    else:
                        route=arm[2:];qa=js(sd/route/'qualification.json')
                        if not qa['qualified']:model,path=basemodels['H_full'];reason='whole bank rejected; H_full fallback'
                        else:
                            targets=pd.read_csv(sd/route/'accepted_joint_targets.csv',float_precision='round_trip');parents=targets.parent_index.to_numpy(int);ids=trids[parents]
                            assert np.array_equal(ids,targets.calendar_id)
                            xx=pd.concat([x.iloc[trids][cols],x.iloc[ids][cols]],ignore_index=True)
                            yy=np.r_[y[trids],targets.PM25.to_numpy() if arm.startswith('G_') else y[ids]]
                            weights,_=anchor_weights(len(trids),parents)
                            model=ex.model_factory('hgb',seed,{})
                            with threadpool_limits(limits=2):model.fit(xx,yy,sample_weight=weights)
                            path=sd/f'{arm}.joblib';joblib.dump(model,path);fit_count+=1;fitted=True;added=len(parents)
                            np.savez_compressed(sd/f'{arm}_training_weights.npz',parents=parents,weights=weights)
                            reason='historical inputs unchanged; synthetic target labels' if arm.startswith('G_') else 'matched real duplicates'
                    with threadpool_limits(limits=2):p=np.maximum(model.predict(x.iloc[vids][cols]),0)
                whole=np.full(len(ev),np.nan);whole[ok]=p
                m,ee=data.evaluate_calendar(cal.date.iloc[ev].to_numpy(),y[ev],whole,ok)
                key=dict(fold=name,seed=seed,arm=arm);foldmetrics.append(dict(**key,**m));events.extend(dict(**key,**e) for e in ee)
                records.extend(dict(**key,date=d,issue_time=str(it),latest_input_date=str(ld.date()),reference_pm25=float(yy),predicted_pm25=float(pp),evaluable=bool(o))
                    for d,it,ld,yy,pp,o in zip(cal.date.iloc[ev],cal.issue_time.iloc[ev],cal.latest_input_day.iloc[ev],y[ev],whole,ok))
                ledger.append(dict(**key,path=str(path) if path else None,model_sha256=sha(path) if path else None,
                    columns=cols,added_rows=added,new_augmentation_fit=fitted,reason=reason))
        log(f'FORECAST scoring complete fold {name}')
    pred=pd.DataFrame(records);pred.to_csv(OUT/'predictions_full_calendar.csv',index=False)
    pd.DataFrame(foldmetrics).to_csv(OUT/'fold_metrics.csv',index=False);pd.DataFrame(events).to_csv(OUT/'event_metrics.csv',index=False);dump(OUT/'fit_ledger.json',ledger)
    pooled=[];pevents=[]
    for (arm,seed),g in pred.groupby(['arm','seed']):
        g=g.sort_values('date');m,ee=data.evaluate_calendar(g.date,g.reference_pm25,g.predicted_pm25,g.evaluable)
        pooled.append(dict(arm=arm,seed=int(seed),**m));pevents.extend(dict(arm=arm,seed=int(seed),**e) for e in ee)
    pm=pd.DataFrame(pooled);pm.to_csv(OUT/'pooled_metrics.csv',index=False);pm.groupby('arm').mean(numeric_only=True).to_csv(OUT/'mean_seed_metrics.csv')
    pd.DataFrame(pevents).to_csv(OUT/'pooled_events.csv',index=False)
    assert all(sha(p)==h for p,h in hashes.items())
    dump(OUT/'completion.json',dict(completed=True,new_GAN_fits=18,new_HGB_fits=fit_count,
        original_sources_unchanged=True,old_models_or_banks_reused=False,numeric_cap=data.CAP,no_outer_test=True,
        historical_development_not_independent_test=True,weather_preprocessing_independence_unverified=True,
        declaration='Forecast-only historical inputs; operational publication latency still assumed'))
    log(pm.groupby('arm')[['rmse_all','rmse_high','rmse_clean','n_missed_events','matched_peak_time_mae']].mean().round(4).to_string())

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');torch.set_num_threads(1)
    {'prepare':prepare,'train':train}[sys.argv[1]]()
