"""Fixed chemistry-information, learned-baseline and proxy-prior ablations.

Actions are deliberately separate: prepare performs zero model fits;
fit_baselines fits six deterministic seven-parameter models once; worker fits
only its seed's fixed trees; collect evaluates the unchanged primary gates.
"""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import argparse,hashlib,json,shutil,time
import run_experiment as ex
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor,Pool
import catboost
import run_peak_timing_priority_20261018 as scoring
import chemistry_spatial_baseline_20261019 as lowdim

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/chemistry_spatial_pilot_20261019'
OLD=ROOT/'outputs/shared_spatial_pilot_20261019'
PREFIX=ROOT/'data/multicity_training_prefix_20261018'
SEEDS=[42,2026,3407]
CITIES=['长沙','湘潭','株洲']
NEIGHBOURS=[[1,2],[0,2],[0,1]]
FOLDS=[('2018','2018-03-01','2019-02-28'),('2019','2019-03-01','2020-02-29'),('2020','2020-03-01','2021-02-21')]
NEW=['B65_new_chem','U65_learned_base','P65_softphysics']
CACHED=['L56_local','R59_shared_residual']
ARMS=CACHED+NEW
PRIMARY='P65_softphysics'
PARAMS=dict(iterations=1200,depth=6,learning_rate=.03,l2_leaf_reg=5.,loss_function='RMSE',
    boosting_type='Ordered',grow_policy='SymmetricTree',bootstrap_type='Bayesian',bagging_temperature=1.,
    random_strength=1.,leaf_estimation_iterations=1,border_count=254,rsm=1.,has_time=False,
    task_type='CPU',thread_count=4,allow_writing_files=False,use_best_model=False,verbose=False)
EXTRA_NAMES=['other_NO2_mean','other_DI_mean','other_RI_proxy_mean','contrast_NO2','contrast_DI','contrast_RI_proxy']
BASELINE_NAMES=lowdim.NUMERIC_NAMES+['target_CS','target_XT','target_ZZ']
SOURCES={}


def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def dump(path,value):Path(path).write_text(json.dumps(lowdim.jsonable(value),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def track(path):
    path=Path(path).resolve();h=sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)]==h,path
    SOURCES[str(path)]=h;return path
def bank(path):
    with np.load(track(path),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def check_hashes(path):
    for p,h in read(path).items():assert sha(p)==h,p
def log(seed,kind,**kw):
    value=dict(time=now(),event=kind,seed=seed,**kw)
    wd=OUT/f'worker_seed_{seed}';wd.mkdir(exist_ok=True)
    with (wd/'progress.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(value,ensure_ascii=False)+'\n')
    print(json.dumps(value,ensure_ascii=False),flush=True)


def protocol():
    return dict(version='chemistry_information_baseline_prior_v1',primary=PRIMARY,seeds=SEEDS,arms=ARMS,
      task='Human-confirmed same-day concentration estimation; not day-ahead forecasting.',
      numeric_cap='2021-02-21',no_old_internal_validation=True,no_outer_evaluation=True,folds=FOLDS,gap_days=7,
      inherited='Exact shared59, date-major city roles, targets, basePM, masks, seed and fixed1200tree parameters from shared_spatial_pilot_20261019.',
      features='Append other2city current NO2/DI/RI_proxy means and targetcity minus these3means. Exactly65 columns; six added representations contain only3additional independent regional summaries given own local inputs.',
      hidden_target='Targetcity current PM only a training/evaluation label; othercurrentPM excludes target. Chemistry contrasts use current available NO2/DI/RI, never targetPM.',
      B='B65_new_chem: same old other2currentPM mean b, tree target=y-b, inference=b+tree.',
      U='U65_learned_base: g=b+s_res*(h theta_U), tree target=y-g, inference=g+tree.',
      P='P65_softphysics: same asU, only change in sevenparameter fit is eta=.2 proxy sign preference. Fixed primary even if another arm looks better.',
      lowdim='h=[standardized b,standardized deltaNO2,standardized deltaDI,standardized deltaRI,3unstandardized targetcityonehots]. No additional global intercept; seven coefficients.',
      lowdim_target='q=(absolute_y-b)/s_res, without mean subtraction; s_res=populationstd(y-b). h numeric mean/std and s_res use legal shared training rows of thisfold only.',
      lowdim_loss='mean((h theta-q)^2)+.001*sum(theta[:4]^2)+eta*(relu(-theta[1])^2+relu(theta[2])^2+relu(-theta[3])^2). City3 coefficients unpenalized.',
      lowdim_solution='U one SPD linear system; P all8 sign-active regimes; select consistent minimum of original convex objective, verify actualhinge gradient and record theta/scalers/allcandidates/eigenvalues/condition.',
      lowdim_fit_count='6deterministic model problems total, two per fold; not refitted perseed. 27candidate linear systems total (3*(1+8)).',
      in_sample='Baseline estimated on own trainingrows then same trainingrows used for tree residuals. Explicit in-sample additive decomposition, not OOF stacking.',
      aliases='Before any treefit, P may alias U withinfold only if all7theta,mean4,scale4,s_res and static h columnorder are bitwise identical. No effect/validation-based alias. Worker verifies g and tree targets equal without using it to decide alias.',
      planned_fits='max27new trees plus6lowdim models; P aliases can reduce actualtrees. Cached18 L56/R59 fold-seed controls are reused, not retrained.',
      phases='prepare zerofits and freeze source; separate fit_baselines once;3seed workers;collect. No automatic next phase.',
      label_validity='Reuse original shared-row masks:2negative XT absolute labels excluded where within trainprefix; negative residuals retained; no CS labels dropped. Original negative neighbour inputs retained.',
      parameters=PARAMS,learning='Real-only,weight1,noevalset,noearlystop,nobesttree,noposthocparameterchange,no upperclip; finalconcentration floor0 only.',
      comparisons='B versus cachedR59 tests added chemistry representation; U versusB tests learnedbase; P versusU tests soft sign preference; P versuscachedR59 is an additional direct overall contrast, not another gate. Same X65/rows/order/budget across newarms.',
      physics='NO2/DI/RI signs are statistical proxy preferences on g only, not conservation, not daily monotonicity, not original patent generator loss. RI uses MDA8. Downstream residualtree can counteract g; no guaranteed finaloutput sign.',
      no_case_fit='No NO2 ratio, fixed proportional coefficient1, specific date/peak rule, or OOFtarget-derived coefficient. Previously inspected2019peak motivates an exploratory hypothesis only.',
      GAN='Zero new GAN, no fullprefix synthetic data in early folds; old GAN/physics assets immutable.',
      gate='For eachseed, P pooled all/high/ordinary RMSE,missed,false,matchedabs-lagsum,eventamplitudeRMSE<=same-seedL56; weightedtiming strictlylower and lower in>=2folds. All3seeds required.',
      repair='Gateall3 plus each9fold-seed highest trueevent matchedoffset0 and foldpredictionglobalmaxdate equals truemaxdate. Finalproblem solved remainsfalse; no automatic adoption.',
      boundaries='Allfolds repeatedly viewed historically; no blind externalconfirmation. FinalCTGANfit scope/cellmasks and actual observation arrival time unverified. No global innovation claim.',
      protection='Freeze every currentSHARED output file and its legacyprotection manifest; preserve original manifest itself without opening late-period observation/result files.')


def prepare():
    assert not OUT.exists(),'New unique study folder required.'
    assert read(OLD/'run_complete.json')['completed']
    assert read(ROOT/'diagnostics/shared_spatial_review_20261019/audit_receipt.json')['verified']
    OUT.mkdir(parents=True);dump(OUT/'protocol_before_training.json',dict(time=now(),protocol=protocol()))
    a=bank(OLD/'training_features.npz');names=read(track(OLD/'feature_names.json'))
    assert a['X'].shape==(2178,3,59) and a['dates'][0]=='2015-03-08' and a['dates'][-1]=='2021-02-21'
    original=a['X'];chem=[]
    for city in range(3):
        other_mean=original[:,NEIGHBOURS[city]][:,:,[1,18,19]].mean(axis=1)
        own=original[:,city][:,[1,18,19]]
        chem.append(np.column_stack([other_mean,own-other_mean]))
    X=np.concatenate([original,np.stack(chem,axis=1)],axis=2)
    assert X.shape==(2178,3,65) and np.isfinite(X).all()
    np.testing.assert_array_equal(X[:,:,:59],original)
    b={**a,'X':X};fn=names+EXTRA_NAMES
    np.savez_compressed(OUT/'training_features.npz',**b);dump(OUT/'feature_names.json',fn)
    copy_names=['model.json','model.cbm','fit_arrays.npz','predictions.csv','effective_parameters.json','learn_metrics.json','fit_receipt.json']
    for fold,_,_ in FOLDS:
        source=OLD/f'splits/fold_{fold}/split.npz';dest=OUT/f'splits/fold_{fold}/split.npz';dest.parent.mkdir(parents=True)
        shutil.copyfile(track(source),dest)
        split=bank(dest);shared=split['shared_train_rows'];flat_y=a['y'].reshape(-1)
        assert (flat_y[shared]>=0).all() and len(np.unique(shared))==len(shared)
        assert (np.bincount(shared%3,minlength=3)>0).all()
        for seed in SEEDS:
            for arm in CACHED:
                src=OLD/f'fits/seed_{seed}/fold_{fold}/{arm}';dst=OUT/f'fits/seed_{seed}/fold_{fold}/{arm}';dst.mkdir(parents=True)
                for name in copy_names:shutil.copyfile(track(src/name),dst/name)
                dump(dst/'reuse_receipt.json',dict(actual_new_tree_fits=0,source=str(src.resolve()),seed=seed,fold=fold,arm=arm))
    protected={str(p.resolve()):sha(p) for p in OLD.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    dump(OUT/'legacy_protection_hashes.json',protected)
    track(OLD/'legacy_protection_hashes.json');track(PREFIX/'source_manifest.json')
    for name in ['run_chemistry_spatial_pilot_20261019.py','chemistry_spatial_baseline_20261019.py',
                 'run_experiment.py','run_peak_timing_priority_20261018.py','run_seasonal_hybrid_pilot_20261017.py']:track(ROOT/name)
    for p in [OUT/'protocol_before_training.json',OUT/'training_features.npz',OUT/'feature_names.json',OUT/'legacy_protection_hashes.json']:track(p)
    for p in (OUT/'splits').rglob('*'):
        if p.is_file():track(p)
    for p in (OUT/'fits').rglob('*'):
        if p.is_file():track(p)
    snap=OUT/'code_snapshot';snap.mkdir()
    for p in SOURCES:
        if Path(p).suffix=='.py':shutil.copyfile(p,snap/Path(p).name)
    dump(OUT/'source_hashes.json',SOURCES)
    dump(OUT/'prepared.json',dict(completed=True,time=now(),actual_new_fits=0,maximum_numeric_date='2021-02-21',
        planned_lowdim_models=6,maximum_new_tree_fits=27,cached_control_models=18,catboost_version=catboost.__version__,
        protocol_sha256=sha(OUT/'protocol_before_training.json')))
    print(json.dumps(dict(prepared=True,actual_new_fits=0,planned_lowdim=6,maximum_newtrees=27),ensure_ascii=False))


def assert_prepared():
    assert read(OUT/'prepared.json')['completed']
    assert read(OUT/'protocol_before_training.json')['protocol']==json.loads(json.dumps(protocol()))
    check_hashes(OUT/'source_hashes.json');check_hashes(OUT/'legacy_protection_hashes.json')


def numeric_z(X,B):return np.column_stack([B,X[:,62:65]])


def bitwise_same_model(u,p):
    fields=['theta','mean','scale','s_res','baseline_feature_names']
    checks={}
    for key in fields:
        left,right=np.asarray(u[key]),np.asarray(p[key])
        checks[key]=left.dtype.str==right.dtype.str and left.shape==right.shape and left.tobytes(order='C')==right.tobytes(order='C')
    return all(checks.values()),checks


def fit_baselines():
    assert_prepared();assert not (OUT/'baseline_started.json').exists(),'No repeated lowdim fitting.'
    dump(OUT/'baseline_started.json',dict(time=now(),planned_lowdim_models=6,planned_linear_systems=27))
    a=bank(OUT/'training_features.npz');X=a['X'].reshape(-1,65);Y=a['y'].reshape(-1);B=a['base'].reshape(-1)
    records=[];aliases=[]
    for fold,_,_ in FOLDS:
        split=bank(OUT/f'splits/fold_{fold}/split.npz');rows=split['shared_train_rows']
        assert (Y[rows]>=0).all() and (np.bincount(rows%3,minlength=3)>0).all()
        z=numeric_z(X[rows],B[rows]);city=X[rows,56:59]
        stats=lowdim.statistics(z,Y[rows],B[rows]);h=lowdim.design(z,city,stats['mean'],stats['scale'])
        target=(Y[rows]-B[rows])/stats['s_res'];models={}
        folder=OUT/f'baselines/fold_{fold}';folder.mkdir(parents=True)
        np.savez_compressed(folder/'fit_arrays.npz',z=z,city_onehot=city,h=h,target=target,absolute_y=Y[rows],base=B[rows],row_ids=rows)
        for kind,eta in [('U',0.),('P',lowdim.ETA)]:
            result=lowdim.solve(h,target,eta=eta,ridge=lowdim.RIDGE)
            model=dict(theta=result['theta'],mean=stats['mean'],scale=stats['scale'],s_res=np.asarray(stats['s_res']),
                baseline_feature_names=np.asarray(BASELINE_NAMES,dtype=str),eta=np.asarray(eta),ridge=np.asarray(lowdim.RIDGE))
            np.savez_compressed(folder/f'{kind}_model.npz',**model);models[kind]=model
            record=dict(fold=fold,kind=kind,actual_lowdim_model_fits=1,linear_systems=result['linear_systems_solved'],
                train_rows=len(rows),city_counts=np.bincount(rows%3,minlength=3).tolist(),
                latest_training_date=str(a['dates'][split['train_days'][-1]]),
                mean=stats['mean'],scale=stats['scale'],s_res=stats['s_res'],feature_names=BASELINE_NAMES,
                in_sample_decomposition_not_OOF_stacking=True,**result)
            dump(folder/f'{kind}_fit_receipt.json',record);records.append(record)
        same,checks=bitwise_same_model(models['U'],models['P'])
        # Training predictions verify the model-state equality; evaluation data are not touched here.
        if same:np.testing.assert_array_equal(lowdim.predict(z,city,models['U']),lowdim.predict(z,city,models['P']))
        alias=dict(fold=fold,P_aliases_U=same,checks=checks,decision_uses='Frozen training-fitted forward state only, no evaluation outcomes')
        dump(folder/'alias_decision.json',alias);aliases.append(alias)
    frozen={str(p.resolve()):sha(p) for p in (OUT/'baselines').rglob('*') if p.is_file()}
    dump(OUT/'baseline_source_hashes.json',frozen)
    dump(OUT/'baseline_fit_inventory.json',records)
    dump(OUT/'baselines_complete.json',dict(completed=True,time=now(),actual_lowdim_model_fits=6,
        actual_candidate_linear_systems=sum(r['linear_systems'] for r in records),seed_replications=0,
        alias_decisions=aliases,expected_new_tree_fits=27-3*sum(r['P_aliases_U'] for r in aliases)))
    assert_prepared()
    print(json.dumps(read(OUT/'baselines_complete.json'),ensure_ascii=False))


def load_baseline(fold,kind):return bank(OUT/f'baselines/fold_{fold}/{kind}_model.npz')


def worker(seed):
    assert seed in SEEDS;assert_prepared()
    assert read(OUT/'baselines_complete.json')['completed'];check_hashes(OUT/'baseline_source_hashes.json')
    wd=OUT/f'worker_seed_{seed}';wd.mkdir(exist_ok=True)
    assert not (wd/'started.json').exists(),'No repeated seed tree fits.'
    dump(wd/'started.json',dict(time=now(),seed=seed,protocol_sha256=sha(OUT/'protocol_before_training.json')))
    a=bank(OUT/'training_features.npz');fn=read(OUT/'feature_names.json')
    X=a['X'].reshape(-1,65);Y=a['y'].reshape(-1);B=a['base'].reshape(-1)
    metrics=[];events=[];daily=[];inventory=[]
    for fold,_,_ in FOLDS:
        split=bank(OUT/f'splits/fold_{fold}/split.npz');rows=split['shared_train_rows'];vr=split['evaluation_rows'];vi=split['evaluation_days']
        um,pm=load_baseline(fold,'U'),load_baseline(fold,'P')
        g={'B65_new_chem':B,'U65_learned_base':lowdim.predict(numeric_z(X,B),X[:,56:59],um),
            'P65_softphysics':lowdim.predict(numeric_z(X,B),X[:,56:59],pm)}
        alias=read(OUT/f'baselines/fold_{fold}/alias_decision.json')['P_aliases_U']
        if alias:
            same,_=bitwise_same_model(um,pm);assert same
            np.testing.assert_array_equal(g['U65_learned_base'],g['P65_softphysics'])
            np.testing.assert_array_equal(Y[rows]-g['U65_learned_base'][rows],Y[rows]-g['P65_softphysics'][rows])
        for arm in ARMS:
            folder=OUT/f'fits/seed_{seed}/fold_{fold}/{arm}'
            cached=arm in CACHED;aliased=arm=='P65_softphysics' and alias
            actual_fits=0
            if cached:
                frame=pd.read_csv(folder/'predictions.csv',float_precision='round_trip')
                frame['spatial_base']=B[vr]
                frame['learned_baseline']=B[vr] if arm=='R59_shared_residual' else 0.
                if 'tree_output' not in frame:frame['tree_output']=frame.unclipped_prediction-frame.learned_baseline
            elif aliased:
                assert not folder.exists();folder.mkdir(parents=True)
                source=OUT/f'fits/seed_{seed}/fold_{fold}/U65_learned_base'
                copied={}
                for name in ['model.json','model.cbm','fit_arrays.npz','predictions.csv','effective_parameters.json','learn_metrics.json']:
                    shutil.copyfile(source/name,folder/name);copied[name]=sha(source/name)
                    assert sha(folder/name)==copied[name]
                dump(folder/'fit_receipt.json',dict(seed=seed,fold=fold,arm=arm,actual_new_tree_fits=0,
                    aliased_from='U65_learned_base',training_state_bitwise_equal=True,source_file_sha256=copied,
                    no_evaluation_based_selection=True,trees=1200))
                frame=pd.read_csv(folder/'predictions.csv',float_precision='round_trip')
            else:
                assert not folder.exists();folder.mkdir(parents=True)
                target=Y[rows]-g[arm][rows];weight=np.ones(len(rows))
                np.savez_compressed(folder/'fit_arrays.npz',X=X[rows],y=target,absolute_y=Y[rows],baseline=g[arm][rows],
                    spatial_base=B[rows],weight=weight,row_ids=rows,feature_names=np.asarray(fn))
                log(seed,'tree_fit_started',fold=fold,arm=arm,rows=len(rows),features=65)
                start=time.perf_counter();model=CatBoostRegressor(**PARAMS,random_seed=seed)
                model.fit(Pool(X[rows],target,weight=weight,feature_names=fn),use_best_model=False,verbose=False)
                assert model.tree_count_==1200 and set(model.get_evals_result())=={'learn'}
                model.save_model(str(folder/'model.cbm'));model.save_model(str(folder/'model.json'),format='json')
                dump(folder/'effective_parameters.json',model.get_all_params());dump(folder/'learn_metrics.json',model.get_evals_result())
                tree=model.predict(X[vr]);raw=g[arm][vr]+tree
                frame=pd.DataFrame(dict(date=a['dates'][vi],observed_pm25=Y[vr],observed_lag1=X[vr,20],spatial_base=B[vr],
                    learned_baseline=g[arm][vr],tree_output=tree,unclipped_prediction=raw,predicted_pm25=np.maximum(raw,0)))
                frame.to_csv(folder/'predictions.csv',index=False);actual_fits=1
                dump(folder/'fit_receipt.json',dict(seed=seed,fold=fold,arm=arm,actual_new_tree_fits=1,trees=1200,
                    ntrain=len(rows),features=65,maximum_training_date=str(a['dates'][split['train_days'][-1]]),
                    in_sample_baseline_decomposition=True,validation_passed_to_fit=False,early_stopping=False,
                    best_tree_selection=False,seconds=time.perf_counter()-start,catboost_version=catboost.__version__))
                log(seed,'tree_fit_completed',fold=fold,arm=arm)
            inventory.append(dict(seed=seed,fold=fold,arm=arm,actual_new_tree_fits=actual_fits,cached_control=cached,aliased=aliased))
            pd.DataFrame(inventory).to_csv(wd/'fit_inventory.csv',index=False)
            assert frame.date.tolist()==a['dates'][vi].tolist()
            np.testing.assert_array_equal(frame.observed_pm25,Y[vr]);np.testing.assert_array_equal(frame.observed_lag1,X[vr,20])
            m,ee=scoring.scores(a['dates'][vi],Y[vr],X[vr,20],frame.predicted_pm25.to_numpy(),seed,arm,'fixed1200')
            metrics.append(dict(seed=seed,fold=fold,arm=arm,**m))
            for e in ee:e.update(fold=fold)
            events.extend(ee);frame['seed']=seed;frame['fold']=fold;frame['arm']=arm;daily.append(frame)
            pd.DataFrame(metrics).to_csv(wd/'fold_metrics.csv',index=False)
    pd.DataFrame(events).to_csv(wd/'event_metrics.csv',index=False);pd.concat(daily,ignore_index=True).to_csv(wd/'daily_predictions.csv',index=False)
    assert len(inventory)==15
    dump(wd/'complete.json',dict(completed=True,time=now(),seed=seed,actual_new_tree_fits=sum(r['actual_new_tree_fits'] for r in inventory),
        reused_control_models=6,P_tree_aliases=sum(r['aliased'] for r in inventory),new_lowdim_models=0))
    check_hashes(OUT/'source_hashes.json');check_hashes(OUT/'baseline_source_hashes.json')


def pool(frame,events,folds):
    y=frame.observed_pm25.to_numpy(float);p=frame.predicted_pm25.to_numpy(float)
    m=dict(n=len(y),n_high=int((y>75).sum()),n_clean=int((y<=75).sum()))
    for name,mask in [('all',np.ones(len(y),bool)),('high',y>75),('clean',y<=75)]:m['rmse_'+name]=float(np.sqrt(np.mean((p[mask]-y[mask])**2)))
    w=np.maximum(events.observed_peak.to_numpy(float)-75,1.);cost=np.where(events.matched.to_numpy(bool),abs(events.peak_offset_days.to_numpy(float)),3.)
    m.update(weighted_timing_cost=float(w@cost/w.sum()),n_observed_events=len(events),
        event_peak_amplitude_rmse=float(np.sqrt(np.mean(events.amplitude_error_at_observed_peak.to_numpy(float)**2))))
    for key in ['n_missed_events','n_false_predicted_events','matched_peak_time_absolute_error_sum','n_matched_events','on_time_events']:m[key]=int(folds[key].sum())
    m['matched_peak_time_mae']=m['matched_peak_time_absolute_error_sum']/m['n_matched_events'] if m['n_matched_events'] else None
    return m


def decision(fold,pooled):
    rows=[]
    for seed in SEEDS:
        t=pooled[pooled.seed.eq(seed)].set_index('arm');b=t.loc['L56_local'];r=t.loc[PRIMARY]
        f=fold[fold.seed.eq(seed)&fold.arm.eq(PRIMARY)].set_index('fold');c=fold[fold.seed.eq(seed)&fold.arm.eq('L56_local')].set_index('fold')
        req={k+'_not_more':bool(r[k]<=b[k]) for k in ['rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events',
             'matched_peak_time_absolute_error_sum','event_peak_amplitude_rmse']}
        req.update(weighted_timing_lower=bool(r.weighted_timing_cost<b.weighted_timing_cost),timing_lower_in_two_folds=bool((f.weighted_timing_cost<c.weighted_timing_cost).sum()>=2))
        aligned=bool((f.highest_event_matched&f.highest_event_offset_days.eq(0)&f.maximum_prediction_date.eq(f.peak_date)).all())
        rows.append(dict(seed=seed,requirements=req,primary_passed=all(req.values()),all_three_highest_processes_aligned=aligned))
    return dict(primary=PRIMARY,results=rows,primary_passed_all_three=all(r['primary_passed'] for r in rows),
        training_screen_repaired=all(r['primary_passed'] and r['all_three_highest_processes_aligned'] for r in rows),
        final_problem_solved=False,adopted=False,scope='Repeated historical training folds; same-day estimation, not forecast repair or independent blind evidence.')


def collect():
    assert_prepared();check_hashes(OUT/'baseline_source_hashes.json');assert not (OUT/'run_complete.json').exists()
    metrics=[];events=[];daily=[];inventory=[]
    for seed in SEEDS:
        wd=OUT/f'worker_seed_{seed}';assert read(wd/'complete.json')['completed']
        metrics.append(pd.read_csv(wd/'fold_metrics.csv',float_precision='round_trip'));events.append(pd.read_csv(wd/'event_metrics.csv',float_precision='round_trip'))
        daily.append(pd.read_csv(wd/'daily_predictions.csv',float_precision='round_trip'));inventory.append(pd.read_csv(wd/'fit_inventory.csv',float_precision='round_trip'))
    m=pd.concat(metrics,ignore_index=True);e=pd.concat(events,ignore_index=True);d=pd.concat(daily,ignore_index=True);inv=pd.concat(inventory,ignore_index=True)
    assert len(m)==45 and len(e)==810 and len(d)==16335 and len(inv)==45
    m.to_csv(OUT/'fold_metrics.csv',index=False);e.to_csv(OUT/'event_metrics.csv',index=False);d.to_csv(OUT/'all_daily_predictions.csv',index=False);inv.to_csv(OUT/'fit_inventory.csv',index=False)
    pooled=[]
    for seed in SEEDS:
        for arm in ARMS:
            mask=lambda x:x.seed.eq(seed)&x.arm.eq(arm)
            pooled.append(dict(seed=seed,arm=arm,**pool(d[mask(d)],e[mask(e)],m[mask(m)])))
    p=pd.DataFrame(pooled);p.to_csv(OUT/'pooled_metrics.csv',index=False)
    p.groupby('arm',sort=False).mean(numeric_only=True).drop(columns='seed').to_csv(OUT/'three_seed_means.csv')
    comparisons=[]
    for seed in SEEDS:
        t=p[p.seed.eq(seed)].set_index('arm')
        for left,right,label in [('R59_shared_residual','B65_new_chem','new_chemistry'),('B65_new_chem','U65_learned_base','learned_baseline'),('U65_learned_base','P65_softphysics','soft_proxy_prior'),('R59_shared_residual','P65_softphysics','full_primary_vs_old_residual')]:
            comparisons.append(dict(seed=seed,left=left,right=right,contrast=label,
                **{key:float(t.loc[right,key]-t.loc[left,key]) for key in ['rmse_all','rmse_high','rmse_clean','weighted_timing_cost','n_missed_events','n_false_predicted_events']}))
    pd.DataFrame(comparisons).to_csv(OUT/'secondary_comparisons.csv',index=False)
    gate=decision(m,p);dump(OUT/'screening_decision.json',gate)
    actual=int(inv.actual_new_tree_fits.sum());expected=read(OUT/'baselines_complete.json')['expected_new_tree_fits'];assert actual==expected
    check_hashes(OUT/'legacy_protection_hashes.json');check_hashes(OUT/'source_hashes.json');check_hashes(OUT/'baseline_source_hashes.json')
    dump(OUT/'run_complete.json',dict(completed=True,time=now(),actual_new_tree_fits=actual,logical_new_tree_arms=27,
        P_tree_aliases=int(inv.aliased.sum()),reused_control_models=18,actual_lowdim_model_fits=6,
        candidate_linear_systems=read(OUT/'baselines_complete.json')['actual_candidate_linear_systems'],new_GAN_fits=0,
        maximum_numeric_date='2021-02-21',old_internal_validation_read=False,outer_evaluation=False,
        primary_passed_all_three=gate['primary_passed_all_three'],training_screen_repaired=gate['training_screen_repaired'],
        final_problem_solved=False,adopted=False,actual_refits=0))
    print(p[['seed','arm','rmse_all','rmse_high','rmse_clean','weighted_timing_cost','n_missed_events','n_false_predicted_events']].to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','fit_baselines','worker','collect']);parser.add_argument('--seed',type=int)
    args=parser.parse_args()
    if args.action=='worker':worker(args.seed)
    else:{'prepare':prepare,'fit_baselines':fit_baselines,'collect':collect}[args.action]()
