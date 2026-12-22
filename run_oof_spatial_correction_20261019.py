"""Past-only OOF expert correction with explicit low-dimensional chemistry.

Six new 2017-origin experts, eighteen cached final experts, twenty-seven meta
problems. Preparation/statistic freezing are separate zero-fit actions.
"""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import argparse,hashlib,json,shutil,time
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor,Pool
import catboost
import run_peak_timing_priority_20261018 as scoring
import oof_spatial_meta_models_20261019 as meta

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/oof_spatial_correction_20261019'
SHARED=ROOT/'outputs/shared_spatial_pilot_20261019'
CHEM=ROOT/'outputs/chemistry_spatial_pilot_20261019'
LOCAL=ROOT/'outputs/local_residual_factorial_20261019'
SEEDS=[42,2026,3407]
FOLDS=[('2018','2018-03-01','2019-02-28'),('2019','2019-03-01','2020-02-29'),('2020','2020-03-01','2021-02-21')]
EXPERTS=['L56_local','R59_shared_residual']
KINDS={'C_oof_simplex':'C','A_oof_additive':'A','P_oof_softphysics':'P'}
PRIMARY='P_oof_softphysics'
ARMS=EXPERTS+list(KINDS)
PARAMS=dict(iterations=1200,depth=6,learning_rate=.03,l2_leaf_reg=5.,loss_function='RMSE',
    boosting_type='Ordered',grow_policy='SymmetricTree',bootstrap_type='Bayesian',bagging_temperature=1.,
    random_strength=1.,leaf_estimation_iterations=1,border_count=254,rsm=1.,has_time=False,
    task_type='CPU',thread_count=4,allow_writing_files=False,use_best_model=False,verbose=False)
SOURCES={}


def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,v):Path(p).write_text(json.dumps(meta.jsonable(v),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def track(p):
    p=Path(p).resolve();h=sha(p);assert str(p) not in SOURCES or SOURCES[str(p)]==h,p
    SOURCES[str(p)]=h;return p
def bank(p):
    with np.load(track(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def check_hashes(p):
    for name,h in read(p).items():assert sha(name)==h,name
def final_folder(seed,fold,expert):return OUT/f'final_experts/seed_{seed}/fold_{fold}/{expert}'
def log(seed,event,**kw):
    value=dict(time=now(),seed=seed,event=event,**kw)
    wd=OUT/f'inner_seed_{seed}';wd.mkdir(exist_ok=True)
    with (wd/'progress.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(value,ensure_ascii=False)+'\n')
    print(json.dumps(value,ensure_ascii=False),flush=True)


def protocol():
    return dict(version='past_only_OOF_explicit_chemistry_CAP_v1',primary=PRIMARY,seeds=SEEDS,arms=ARMS,
      task='Human-confirmed same-day concentration estimation, not advance forecasting.',numeric_cap='2021-02-21',
      no_old_internal_validation=True,no_outer_test=True,folds=FOLDS,gap_days=7,
      inner_origin=dict(train_end='2017-02-21',prediction_start='2017-03-01',prediction_end='2018-02-28'),
      experts='D=SHARED/L56_local DIRECT, R=SHARED/R59_shared_residual. New2017-origin fits identical56local/59shared roles and original1200tree parameters. No localR expert.',
      parameters=PARAMS,new_expert_fits=6,cached_final_experts=18,meta_problems=27,maximum_candidate_LS_systems=630,planned_actual_lstsq_calls=603,
      stages='prepare0fits;inner_worker(seed)2trees+365OOF;freeze_meta_inputs0fits;meta_worker(seed)9problems;collect.',
      OOF='2017new365dayblock plus cached2018/2019annual predictions. Each row model fit ends blockstart-8days, globally allcities. Never finalexpert in-sample prefix predictions.',
      meta_masks=dict(fold2018=358,fold2019=723,fold2020=1089),
      meta_cut='Each outer meta includes onlyOOF dates<=its original train_end. Later-outer training may legally reuse earlier-outer heldout labels. Complete annual cache retained before masking.',
      new_information='CS chemistry contrasts=X65[:,CS,62:65]:own NO2/DI/RI_proxy minus other2city means. No targetcity current PM input.',
      own_statistics='mean/std3chem and s=std(y-b0) from onlyown legalCSmetaOOFrows;no residualmean subtraction;no validation scaler;positive scales required.',
      features='D=[(flooredpD-b0)/s,(flooredpR-b0)/s], G=[1,zNO2,zDI,zRI]. b0=floor0(other2currentPMmean).',
      C='b0+s*Dalpha,alpha>=0,sum<=1;2Dsimplexcontrol,knowncannotexceedexpertpointwiseenvelope.',
      A='b0+s*(Dalpha+Ggamma),samealpha simplex,gamma4unconstrained;explicit additive calibration includinginterceptandnewchemistry.',
      P='SameA,plus eta.2*[relu(-gammaNO2)^2+relu(gammaDI)^2+relu(-gammaRI)^2];fixedprimary.',
      objective='mean((q-Dalpha-Ggamma)^2)+.01*sum(gamma3physical^2)+softsignpenalty;q=(y-b0)/s;gamma0unpenalized;noalpha ridge.',
      output='Fitrawaffineheadforsquaredlossconvexity;finalinferencefloor0only.Nofutureinput,time shift,oracle routing,peak-specificrulesornewthreshold.',
      solver='7alphatrianglefaces;P8signregions;augmentedLS/SVD;originalhingeobjectiveandGamma/alpha-projectedKKTchecks;PSDallowed;fixedcandidatetie.',
      interpretation='C->A combinesinterceptandchemistry,calledterminaladditivecalibration;A->Pisolatessoftprior.NotfinalNO2monotonicity,notchemicalconservation,notpatentGANmarginalcovarianceloss.',
      primary_gate='PerseedPvsL56direct:all/high/ordinaryRMSE<=,missed/false<=,matchedlagabssum<=,eventamplitudeRMSE<=,weightedtimingstrictlylower,andtiminglowerin>=2folds.Original9requirements.',
      B0_gate='ReportonedeterministicB0,not3seedmodels. StablebeyondspatialbaselineonlyifPall/high/ordinaryRMSEandmissed/false<=B0ineveryseed.',
      peak_gate='Independentall9foldseedhighesttrueprocessesmatchedoffset0andpredictedannualmaxdate=truepeakdate.Completerepairrequiresprimary9requirements+B0stability+peakgate;noautomaticadoption.',
      row_validity='CSlabelsunchanged;sharedinnerauxabsolutePM>=0maskonly,negative residualskept;originalnegative neighbourinputsretained.Nocontrasts/anomalyscorefilter.',
      counts=dict(fold_rows=45,event_rows=810,daily_rows=16335,pooled_rows=15,means=5,B0folds=3,B0events=54,B0days=1089),
      no_new_GAN=True,upstream_limit='FinalCTGANcellprovenance/fitscopeuncertified;RI=NO2+MDA8dailyproxy.',
      exploratory='Allhistoricalouterfoldswerealreadyviewed.Repeatedexplorationisnotblindexternalconfirmation.',
      protection='HashallcurrentSHARED,CHEM,LOCALoutputfiles;freezeinput/source/cacheandthencompleteOOF/metaarrays/scalersbeforemetafit.')


def prepare():
    assert not OUT.exists(),'Unique output directory required.'
    for folder,audit in [(SHARED,'shared_spatial_review_20261019'),(CHEM,'chemistry_spatial_review_20261019'),(LOCAL,'local_residual_factorial_review_20261019')]:
        assert read(folder/'run_complete.json')['completed'] and read(ROOT/f'diagnostics/{audit}/audit_receipt.json')['verified']
    OUT.mkdir(parents=True);dump(OUT/'protocol_before_training.json',dict(time=now(),protocol=protocol()))
    protected={str(p.resolve()):sha(p) for folder in [SHARED,CHEM,LOCAL] for p in folder.rglob('*') if p.is_file()}
    dump(OUT/'legacy_protection_hashes.json',protected)
    for name in ['training_features.npz','feature_names.json']:shutil.copyfile(track(CHEM/name),OUT/name)
    a=bank(OUT/'training_features.npz');fn=read(track(OUT/'feature_names.json'))
    assert a['X'].shape==(2178,3,65) and len(fn)==65 and a['dates'][0]=='2015-03-08' and a['dates'][-1]=='2021-02-21'
    assert (a['y'][:,0]>=0).all() and np.isfinite(a['X']).all()
    assert fn[62:65]==meta.PHYSICAL_NAMES
    shared=bank(SHARED/'training_features.npz');np.testing.assert_array_equal(a['X'][:,:,:59],shared['X'])
    np.testing.assert_array_equal(a['y'],shared['y']);np.testing.assert_array_equal(a['base'],shared['base'])
    assert read(track(SHARED/'protocol_before_training.json'))['protocol']['parameters']==PARAMS
    copied=['model.json','model.cbm','fit_arrays.npz','predictions.csv','effective_parameters.json','learn_metrics.json','fit_receipt.json']
    origins=[]
    for fold,start,end in FOLDS:
        path=OUT/f'splits/fold_{fold}/split.npz';path.parent.mkdir(parents=True)
        shutil.copyfile(track(SHARED/f'splits/fold_{fold}/split.npz'),path)
        split=bank(path);ti=split['train_days'];vi=split['evaluation_days']
        assert str(a['dates'][ti[-1]])==str(np.datetime64(start)-np.timedelta64(8,'D'))
        assert a['dates'][vi[0]]==start and a['dates'][vi[-1]]==end
        for seed in SEEDS:
            for expert in EXPERTS:
                src=SHARED/f'fits/seed_{seed}/fold_{fold}/{expert}';dst=final_folder(seed,fold,expert);dst.mkdir(parents=True)
                for name in copied:shutil.copyfile(track(src/name),dst/name);assert sha(src/name)==sha(dst/name)
                dump(dst/'reuse_receipt.json',dict(actual_new_fits=0,source=str(src.resolve()),source_expert=expert,seed=seed,fold=fold))
            local=bank(final_folder(seed,fold,'L56_local')/'fit_arrays.npz')
            np.testing.assert_array_equal(local['X'],a['X'][ti,0,:56]);np.testing.assert_array_equal(local['y'],a['y'][ti,0])
        origins.append(dict(fold=fold,expert_train_end=str(a['dates'][ti[-1]]),first=str(a['dates'][vi[0]]),last=str(a['dates'][vi[-1]])))
    dates=a['dates'].astype('datetime64[D]');ti=np.flatnonzero(dates<=np.datetime64('2017-02-21'))
    vi=np.flatnonzero((dates>=np.datetime64('2017-03-01'))&(dates<=np.datetime64('2018-02-28')))
    full=np.repeat(ti,3)*3+np.tile(np.arange(3),len(ti));valid=a['y'].reshape(-1)[full]>=0
    inner=OUT/'inner2017_split.npz';np.savez_compressed(inner,train_days=ti,local_train_rows=ti*3,shared_train_rows=full[valid],
        shared_invalid_rows=full[~valid],prediction_days=vi,prediction_rows=vi*3)
    assert len(ti)==717 and len(vi)==365 and str(a['dates'][ti[-1]])=='2017-02-21'
    dump(OUT/'final_CAP_design_sources.json',dict(experts=EXPERTS,actual_source='SHARED direct L56 and shared residual R59; no localR expert',
        source_origins=origins,new_origin='2017',new_origin_train_end='2017-02-21',meta_rows=[358,723,1089],
        superseded_draft='diagnostics/oof_spatial_design_20261019/设计窗口与来源.json is historical date arithmetic only, not current expert source evidence.'))
    for name in ['run_oof_spatial_correction_20261019.py','oof_spatial_meta_models_20261019.py','run_peak_timing_priority_20261018.py',
                 'run_seasonal_hybrid_pilot_20261017.py','run_experiment.py']:track(ROOT/name)
    for p in [OUT/'protocol_before_training.json',OUT/'legacy_protection_hashes.json',OUT/'training_features.npz',OUT/'feature_names.json',
              OUT/'inner2017_split.npz',OUT/'final_CAP_design_sources.json']:track(p)
    for folder in [OUT/'splits',OUT/'final_experts']:
        for p in folder.rglob('*'):
            if p.is_file():track(p)
    snap=OUT/'code_snapshot';snap.mkdir()
    for p in list(SOURCES):
        if Path(p).suffix=='.py':shutil.copyfile(p,snap/Path(p).name)
    for p in snap.iterdir():track(p)
    dump(OUT/'source_hashes.json',SOURCES)
    dump(OUT/'prepared.json',dict(completed=True,time=now(),actual_new_fits=0,new_expert_fits_planned=6,cached_final_experts=18,
        meta_problems_planned=27,maximum_candidate_LS_systems=630,catboost_version=catboost.__version__,maximum_numeric_date='2021-02-21'))
    check_hashes(OUT/'legacy_protection_hashes.json')


def assert_prepared():
    assert read(OUT/'prepared.json')['completed']
    assert read(OUT/'protocol_before_training.json')['protocol']==json.loads(json.dumps(protocol()))
    check_hashes(OUT/'source_hashes.json');check_hashes(OUT/'legacy_protection_hashes.json')


def inner_worker(seed):
    assert seed in SEEDS;assert_prepared()
    wd=OUT/f'inner_seed_{seed}';wd.mkdir(exist_ok=True);assert not (wd/'started.json').exists(),'No repeated expert fits.'
    dump(wd/'started.json',dict(time=now(),seed=seed,actual_fits_planned=2))
    a=bank(OUT/'training_features.npz');fn=read(OUT/'feature_names.json');s=bank(OUT/'inner2017_split.npz')
    X=a['X'].reshape(-1,65);Y=a['y'].reshape(-1);B=a['base'].reshape(-1);vi=s['prediction_days'];vr=s['prediction_rows'];frames={}
    for expert in EXPERTS:
        direct=expert=='L56_local';rows=s['local_train_rows'] if direct else s['shared_train_rows'];columns=56 if direct else 59
        target=Y[rows] if direct else Y[rows]-B[rows];weight=np.ones(len(rows))
        folder=wd/expert;assert not folder.exists();folder.mkdir()
        np.savez_compressed(folder/'fit_arrays.npz',X=X[rows,:columns],y=target,absolute_y=Y[rows],base=B[rows],weight=weight,
            row_ids=rows,feature_names=np.asarray(fn[:columns]))
        log(seed,'inner_fit_started',expert=expert,rows=len(rows),columns=columns);start=time.perf_counter()
        model=CatBoostRegressor(**PARAMS,random_seed=seed)
        model.fit(Pool(X[rows,:columns],target,weight=weight,feature_names=fn[:columns]),use_best_model=False,verbose=False)
        assert model.tree_count_==1200 and set(model.get_evals_result())=={'learn'}
        model.save_model(str(folder/'model.cbm'));model.save_model(str(folder/'model.json'),format='json')
        dump(folder/'effective_parameters.json',model.get_all_params());dump(folder/'learn_metrics.json',model.get_evals_result())
        tree=model.predict(X[vr,:columns]);raw=tree if direct else B[vr]+tree
        frame=pd.DataFrame(dict(date=a['dates'][vi],observed_pm25=Y[vr],observed_lag1=X[vr,20],spatial_base=B[vr],
            tree_output=tree,unclipped_prediction=raw,predicted_pm25=np.maximum(raw,0)))
        frame.to_csv(folder/'predictions.csv',index=False);frames[expert]=frame
        dump(folder/'fit_receipt.json',dict(seed=seed,expert=expert,actual_new_fits=1,trees=1200,train_rows=len(rows),features=columns,
            maximum_train_date=str(a['dates'][s['train_days'][-1]]),OOF_prediction_start=str(a['dates'][vi[0]]),OOF_prediction_end=str(a['dates'][vi[-1]]),
            negative_residual_targets_retained=int((target<0).sum()) if not direct else 0,
            excluded_absolute_aux_labels=0 if direct else len(s['shared_invalid_rows']),evaluation_passed_to_fit=False,
            early_stopping=False,best_tree_selection=False,seconds=time.perf_counter()-start))
        log(seed,'inner_fit_completed',expert=expert,seconds=time.perf_counter()-start)
    joint=combine_expert_frames(frames,a,origin='2017',train_end='2017-02-21');assert len(joint)==365
    joint.to_csv(wd/'OOF2017_all365days.csv',index=False)
    frozen={str(p.resolve()):sha(p) for p in wd.rglob('*') if p.is_file()}
    dump(wd/'frozen_hashes.json',frozen);dump(wd/'complete.json',dict(completed=True,time=now(),seed=seed,actual_new_tree_fits=2,OOF_rows=365))
    assert_prepared()


def combine_expert_frames(frames,a,origin,train_end):
    d=frames['L56_local'];r=frames['R59_shared_residual'];assert d.date.tolist()==r.date.tolist()
    ids=np.searchsorted(a['dates'],d.date.to_numpy(str));assert a['dates'][ids].tolist()==d.date.tolist()
    np.testing.assert_array_equal(d.observed_pm25,a['y'][ids,0]);np.testing.assert_array_equal(r.observed_pm25,a['y'][ids,0])
    base=np.maximum(a['base'][ids,0],0);chem=a['X'][ids,0,62:65]
    joint=pd.DataFrame(dict(date=d.date.to_numpy(str),origin=str(origin),expert_train_end=train_end,reference_pm25=a['y'][ids,0],
        observed_lag1=a['X'][ids,0,20],b0=base,pD=d.predicted_pm25.to_numpy(float),pR=r.predicted_pm25.to_numpy(float)))
    for k,name in enumerate(meta.PHYSICAL_NAMES):joint[name]=chem[:,k]
    assert (pd.to_datetime(joint.date)-pd.Timestamp(train_end)).dt.days.min()>=8
    return joint


def freeze_meta_inputs():
    assert_prepared();assert not (OUT/'meta_inputs_prepared.json').exists(),'No replacement meta inputs.'
    a=bank(OUT/'training_features.npz');all_frozen={}
    for seed in SEEDS:
        wd=OUT/f'inner_seed_{seed}';receipt=read(wd/'complete.json');assert receipt['completed'] and receipt['actual_new_tree_fits']==2
        check_hashes(wd/'frozen_hashes.json');blocks=[pd.read_csv(wd/'OOF2017_all365days.csv',float_precision='round_trip')]
        for fold in ['2018','2019']:
            frames={expert:pd.read_csv(final_folder(seed,fold,expert)/'predictions.csv',float_precision='round_trip') for expert in EXPERTS}
            cut=str(np.datetime64(f'{fold}-03-01')-np.timedelta64(8,'D'))
            blocks.append(combine_expert_frames(frames,a,fold,cut))
        joint=pd.concat(blocks,ignore_index=True);assert len(joint)==1096 and joint.date.nunique()==1096
        assert joint.date.tolist()==pd.date_range('2017-03-01','2020-02-29').strftime('%Y-%m-%d').tolist()
        common=OUT/f'meta_inputs/seed_{seed}';common.mkdir(parents=True)
        joint.to_csv(common/'all_annual_OOF1096rows.csv',index=False)
        for (fold,start,end),expected in zip(FOLDS,[358,723,1089]):
            split=bank(OUT/f'splits/fold_{fold}/split.npz');cut=str(a['dates'][split['train_days'][-1]])
            fit=joint[joint.date.le(cut)].copy();assert len(fit)==expected and fit.date.iloc[-1]==cut
            assert (fit.reference_pm25>=0).all() and (pd.to_datetime(fit.date)-pd.to_datetime(fit.expert_train_end)).dt.days.min()>=8
            chemistry=fit[meta.PHYSICAL_NAMES].to_numpy(float);y=fit.reference_pm25.to_numpy(float);base=fit.b0.to_numpy(float)
            pD=fit.pD.to_numpy(float);pR=fit.pR.to_numpy(float);stats=meta.statistics(chemistry,y,base)
            H=meta.design(pD,pR,base,chemistry,stats,'A');q=(y-base)/float(stats['s'])
            folder=common/f'fold_{fold}';folder.mkdir()
            fit.to_csv(folder/'legal_meta_OOF_rows.csv',index=False)
            np.savez_compressed(folder/'fit_arrays.npz',H=H,q=q,absolute_y=y,base=base,pD=pD,pR=pR,chemistry=chemistry,
                dates=fit.date.to_numpy(str),origins=fit.origin.to_numpy(str),expert_train_end=fit.expert_train_end.to_numpy(str),**stats)
            dump(folder/'own_meta_statistics.json',dict(n=len(fit),first=fit.date.iloc[0],last=cut,physical_names=meta.PHYSICAL_NAMES,
                own_CS_rows_only=True,s_no_residual_mean_subtraction=True,**stats))
            vi=split['evaluation_days'];frames={expert:pd.read_csv(final_folder(seed,fold,expert)/'predictions.csv',float_precision='round_trip') for expert in EXPERTS}
            for frame in frames.values():assert frame.date.tolist()==a['dates'][vi].tolist()
            np.savez_compressed(folder/'evaluation_inputs_NO_LABELS.npz',dates=a['dates'][vi],base=np.maximum(a['base'][vi,0],0),
                pD=frames['L56_local'].predicted_pm25.to_numpy(float),pR=frames['R59_shared_residual'].predicted_pm25.to_numpy(float),
                chemistry=a['X'][vi,0,62:65],observed_lag1=a['X'][vi,0,20])
        for p in common.rglob('*'):
            if p.is_file():all_frozen[str(p.resolve())]=sha(p)
        for p in wd.rglob('*'):
            if p.is_file():all_frozen[str(p.resolve())]=sha(p)
    # Statistics depend only on common dates/labels/chemistry, not expert seeds.
    for fold,_,_ in FOLDS:
        values=[bank(OUT/f'meta_inputs/seed_{seed}/fold_{fold}/fit_arrays.npz') for seed in SEEDS]
        for key in ['mean','scale','s','absolute_y','base','chemistry','dates']:
            for v in values[1:]:np.testing.assert_array_equal(values[0][key],v[key])
    dump(OUT/'meta_input_source_hashes.json',all_frozen)
    dump(OUT/'meta_inputs_prepared.json',dict(completed=True,time=now(),actual_model_fits=0,expert_models_already_fit=6,
        meta_rows=[358,723,1089],meta_problems_planned=27,maximum_candidate_LS_systems=630,
        all_meta_fit_inputs_frozen_before_fit=True,no_outer_evaluation_labels_in_meta_evaluation_input_files=True))
    assert_prepared()


def meta_worker(seed):
    assert seed in SEEDS;assert_prepared();assert read(OUT/'meta_inputs_prepared.json')['completed']
    check_hashes(OUT/'meta_input_source_hashes.json')
    wd=OUT/f'meta_seed_{seed}';wd.mkdir(exist_ok=True);assert not (wd/'started.json').exists(),'No repeated meta fits.'
    dump(wd/'started.json',dict(time=now(),seed=seed,meta_problems_planned=9));inventory=[]
    for fold,_,_ in FOLDS:
        inputs=OUT/f'meta_inputs/seed_{seed}/fold_{fold}'
        a=bank(inputs/'fit_arrays.npz');evaluation=bank(inputs/'evaluation_inputs_NO_LABELS.npz')
        assert 'y' not in evaluation and 'absolute_y' not in evaluation
        for arm,kind in KINDS.items():
            folder=OUT/f'meta_models/seed_{seed}/fold_{fold}/{arm}';folder.mkdir(parents=True)
            H=a['H'][:,:2] if kind=='C' else a['H'];result=meta.solve(H,a['q'],kind)
            model=dict(kind=np.asarray(kind),theta=result['theta'],mean=a['mean'],scale=a['scale'],s=a['s'])
            np.savez_compressed(folder/'model.npz',**model)
            calls=sum(candidate['free_dimensions']>0 for candidate in result['candidates'])
            dump(folder/'fit_receipt.json',dict(seed=seed,fold=fold,arm=arm,actual_meta_problems=1,actual_lstsq_calls=calls,
                n=len(a['q']),first_meta_date=str(a['dates'][0]),last_meta_date=str(a['dates'][-1]),
                evaluation_labels_read=False,final_experts_refit=False,**result))
            raw=meta.predict_raw(evaluation['pD'],evaluation['pR'],evaluation['base'],evaluation['chemistry'],model)
            alpha=result['theta'][:2];expert=alpha[0]*(evaluation['pD']-evaluation['base'])+alpha[1]*(evaluation['pR']-evaluation['base'])
            if kind=='C':terms=np.zeros((len(raw),4))
            else:
                G=np.column_stack([np.ones(len(raw)),(evaluation['chemistry']-a['mean'])/a['scale']])
                terms=float(a['s'])*G*result['theta'][2:]
            np.testing.assert_allclose(raw,evaluation['base']+expert+terms.sum(axis=1),atol=1e-9,rtol=0)
            frame=pd.DataFrame(dict(date=evaluation['dates'],observed_lag1=evaluation['observed_lag1'],b0=evaluation['base'],
                pD=evaluation['pD'],pR=evaluation['pR'],expert_correction=expert,additive_intercept=terms[:,0],
                additive_NO2=terms[:,1],additive_DI=terms[:,2],additive_RI=terms[:,3],additive_total=terms.sum(axis=1),
                unclipped_prediction=raw,predicted_pm25=np.maximum(raw,0)))
            frame.to_csv(folder/'predictions_NO_LABELS.csv',index=False)
            inventory.append(dict(seed=seed,fold=fold,arm=arm,actual_meta_problems=1,candidate_LS_systems=result['candidate_systems'],actual_lstsq_calls=calls))
            pd.DataFrame(inventory).to_csv(wd/'fit_inventory.csv',index=False)
    assert len(inventory)==9 and sum(r['candidate_LS_systems'] for r in inventory)==210 and sum(r['actual_lstsq_calls'] for r in inventory)==201
    dump(wd/'complete.json',dict(completed=True,time=now(),seed=seed,actual_meta_problems=9,candidate_LS_systems=210,actual_lstsq_calls=201,new_expert_fits=0))
    assert_prepared();check_hashes(OUT/'meta_input_source_hashes.json')


def pooled(frame,events,folds):
    y=frame.observed_pm25.to_numpy(float);pred=frame.predicted_pm25.to_numpy(float);result=dict(n=len(y),n_high=int((y>75).sum()),n_clean=int((y<=75).sum()))
    for name,mask in [('all',np.ones(len(y),bool)),('high',y>75),('clean',y<=75)]:
        err=pred[mask]-y[mask];result.update({f'rmse_{name}':float(np.sqrt(np.mean(err**2))),f'bias_{name}':float(err.mean()),f'mae_{name}':float(abs(err).mean())})
    w=np.maximum(events.observed_peak.to_numpy(float)-75,1.);cost=np.where(events.matched.to_numpy(bool),abs(events.peak_offset_days.to_numpy(float)),3.)
    result.update(weighted_timing_cost=float(w@cost/w.sum()),n_observed_events=len(events),
        event_peak_amplitude_rmse=float(np.sqrt(np.mean(events.amplitude_error_at_observed_peak.to_numpy(float)**2))))
    for key in ['n_missed_events','n_false_predicted_events','matched_peak_time_absolute_error_sum','n_matched_events','on_time_events']:result[key]=int(folds[key].sum())
    return result


def decision(fold,pool,b0):
    rows=[]
    for seed in SEEDS:
        t=pool[pool.seed.eq(seed)].set_index('arm');b=t.loc['L56_local'];p=t.loc[PRIMARY]
        f=fold[fold.seed.eq(seed)&fold.arm.eq(PRIMARY)].set_index('fold');c=fold[fold.seed.eq(seed)&fold.arm.eq('L56_local')].set_index('fold')
        req={key+'_not_more':bool(p[key]<=b[key]) for key in ['rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events',
            'matched_peak_time_absolute_error_sum','event_peak_amplitude_rmse']}
        req.update(weighted_timing_lower=bool(p.weighted_timing_cost<b.weighted_timing_cost),timing_lower_in_two_folds=bool((f.weighted_timing_cost<c.weighted_timing_cost).sum()>=2))
        base_req={key+'_not_more':bool(p[key]<=b0[key]) for key in ['rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events']}
        peaks=bool((f.highest_event_matched&f.highest_event_offset_days.eq(0)&f.maximum_prediction_date.eq(f.peak_date)).all())
        rows.append(dict(seed=seed,requirements=req,primary_passed=all(req.values()),B0_requirements=base_req,stable_beyond_B0=all(base_req.values()),all_three_highest_processes_aligned=peaks))
    return dict(primary=PRIMARY,results=rows,primary_passed_all_three=all(r['primary_passed'] for r in rows),
        stable_beyond_spatial_base_all_three=all(r['stable_beyond_B0'] for r in rows),all_nine_peak_cases_aligned=all(r['all_three_highest_processes_aligned'] for r in rows),
        training_screen_repaired=all(r['primary_passed'] and r['stable_beyond_B0'] and r['all_three_highest_processes_aligned'] for r in rows),
        final_problem_solved=False,adopted=False,historical_fold_exploration=True)


def meta_report_tables(daily):
    coefficients=[]
    for seed in SEEDS:
        for fold,_,_ in FOLDS:
            for arm,kind in KINDS.items():
                folder=OUT/f'meta_models/seed_{seed}/fold_{fold}/{arm}';model=bank(folder/'model.npz');receipt=read(folder/'fit_receipt.json')
                theta=np.r_[model['theta'],np.zeros(4)] if kind=='C' else model['theta']
                item=dict(seed=seed,fold=fold,arm=arm,kind=kind,alphaD=float(theta[0]),alphaR=float(theta[1]),
                    gamma0=float(theta[2]),gammaNO2=float(theta[3]),gammaDI=float(theta[4]),gammaRI=float(theta[5]),
                    s=float(model['s']),meta_rows=receipt['n'],first_meta_date=receipt['first_meta_date'],last_meta_date=receipt['last_meta_date'],
                    objective=receipt['objective'],mse=receipt['mse'],ridge_term=receipt['ridge_term'],sign_penalty=receipt['sign_penalty'],
                    KKT_Linf=receipt['KKT_Linf'],selected_face=receipt['selected_face'],actual_active_regime=json.dumps(receipt['actual_active_regime']),
                    candidate_systems=receipt['candidate_systems'],actual_lstsq_calls=receipt['actual_lstsq_calls'])
                for j,name in enumerate(['NO2','DI','RI']):item[f'mean_{name}']=float(model['mean'][j]);item[f'scale_{name}']=float(model['scale'][j])
                coefficients.append(item)
    coef=pd.DataFrame(coefficients);assert len(coef)==27
    coef.to_csv(OUT/'meta_coefficients.csv',index=False)
    cols=['seed','fold','arm','date','observed_pm25','observed_lag1','b0','pD','pR','expert_correction','additive_intercept',
          'additive_NO2','additive_DI','additive_RI','additive_total','unclipped_prediction','predicted_pm25']
    daily[daily.arm.isin(KINDS)][cols].to_csv(OUT/'meta_output_contributions.csv',index=False)
    a=daily[daily.arm.eq('A_oof_additive')].set_index(['seed','fold','date']).sort_index()
    p=daily[daily.arm.eq(PRIMARY)].set_index(['seed','fold','date']).sort_index();assert a.index.equals(p.index)
    diff=pd.DataFrame(index=a.index);diff['observed_pm25']=a.observed_pm25
    for col in ['expert_correction','additive_intercept','additive_NO2','additive_DI','additive_RI','additive_total','unclipped_prediction','predicted_pm25']:
        diff[f'P_minus_A_{col}']=p[col]-a[col]
    np.testing.assert_allclose(diff.P_minus_A_unclipped_prediction,diff.P_minus_A_expert_correction+diff.P_minus_A_additive_total,atol=1e-8,rtol=0)
    diff.reset_index().to_csv(OUT/'A_P_daily_difference.csv',index=False)
    ca=coef[coef.arm.eq('A_oof_additive')].set_index(['seed','fold']).sort_index();cp=coef[coef.arm.eq(PRIMARY)].set_index(['seed','fold']).sort_index()
    cd=pd.DataFrame(index=ca.index)
    for col in ['alphaD','alphaR','gamma0','gammaNO2','gammaDI','gammaRI','objective','mse','ridge_term','sign_penalty']:
        cd[f'A_{col}']=ca[col];cd[f'P_{col}']=cp[col];cd[f'P_minus_A_{col}']=cp[col]-ca[col]
    cd.reset_index().to_csv(OUT/'A_P_coefficient_difference.csv',index=False)


def collect():
    assert_prepared();check_hashes(OUT/'meta_input_source_hashes.json');assert not (OUT/'run_complete.json').exists()
    for seed in SEEDS:assert read(OUT/f'meta_seed_{seed}/complete.json')['actual_meta_problems']==9
    a=bank(OUT/'training_features.npz');metrics=[];events=[];daily=[];inventory=[];base_metrics=[];base_events=[];base_daily=[]
    for seed in SEEDS:
        for fold,_,_ in FOLDS:
            split=bank(OUT/f'splits/fold_{fold}/split.npz');vi=split['evaluation_days'];dates=a['dates'][vi];y=a['y'][vi,0];lag=a['X'][vi,0,20];b0=np.maximum(a['base'][vi,0],0)
            for arm in ARMS:
                if arm in EXPERTS:
                    frame=pd.read_csv(final_folder(seed,fold,arm)/'predictions.csv',float_precision='round_trip');actual_meta=0
                else:
                    frame=pd.read_csv(OUT/f'meta_models/seed_{seed}/fold_{fold}/{arm}/predictions_NO_LABELS.csv',float_precision='round_trip');actual_meta=1
                assert frame.date.tolist()==dates.tolist()
                if 'observed_pm25' in frame:np.testing.assert_array_equal(frame.observed_pm25,y)
                frame['observed_pm25']=y;frame['observed_lag1']=lag;frame['spatial_base']=a['base'][vi,0];frame['b0']=b0
                m,ee=scoring.scores(dates,y,lag,frame.predicted_pm25.to_numpy(),seed,arm,'fixed_OOF_CAP')
                metrics.append(dict(seed=seed,fold=fold,arm=arm,**m))
                for event in ee:event.update(fold=fold)
                events.extend(ee);frame['seed']=seed;frame['fold']=fold;frame['arm']=arm;daily.append(frame)
                inventory.append(dict(seed=seed,fold=fold,arm=arm,cached_final_expert=arm in EXPERTS,actual_meta_problems=actual_meta))
            if seed==SEEDS[0]:
                m,ee=scoring.scores(dates,y,lag,b0,-1,'B0_spatial_mean','deterministic_no_fit');base_metrics.append(dict(fold=fold,baseline='B0_spatial_mean',**m))
                for event in ee:event.pop('seed');event.update(fold=fold,deterministic=True)
                base_events.extend(ee);base_daily.append(pd.DataFrame(dict(date=dates,fold=fold,observed_pm25=y,observed_lag1=lag,predicted_pm25=b0)))
    m=pd.DataFrame(metrics);e=pd.DataFrame(events);d=pd.concat(daily,ignore_index=True);inv=pd.DataFrame(inventory)
    assert len(m)==45 and len(e)==810 and len(d)==16335 and len(inv)==45 and inv.actual_meta_problems.sum()==27
    m.to_csv(OUT/'fold_metrics.csv',index=False);e.to_csv(OUT/'event_metrics.csv',index=False);d.to_csv(OUT/'all_daily_predictions.csv',index=False);inv.to_csv(OUT/'fit_inventory.csv',index=False)
    pools=[]
    for seed in SEEDS:
        for arm in ARMS:
            ss=lambda f:f.seed.eq(seed)&f.arm.eq(arm)
            pools.append(dict(seed=seed,arm=arm,**pooled(d[ss(d)],e[ss(e)],m[ss(m)])))
    p=pd.DataFrame(pools);p.to_csv(OUT/'pooled_metrics.csv',index=False)
    p.groupby('arm',sort=False).mean(numeric_only=True).drop(columns='seed').to_csv(OUT/'three_seed_means.csv')
    bm=pd.DataFrame(base_metrics);be=pd.DataFrame(base_events);bd=pd.concat(base_daily,ignore_index=True)
    assert len(bm)==3 and len(be)==54 and len(bd)==1089
    bp=pooled(bd,be,bm);bm.to_csv(OUT/'B0_fold_metrics.csv',index=False);be.to_csv(OUT/'B0_all54events.csv',index=False);bd.to_csv(OUT/'B0_all1089days.csv',index=False)
    pd.DataFrame([dict(baseline='B0_spatial_mean',deterministic=True,new_fits=0,**bp)]).to_csv(OUT/'B0_pooled_one_predictor.csv',index=False)
    comparisons=[]
    for row in p.itertuples():
        item=dict(seed=row.seed,arm=row.arm,baseline='B0_spatial_mean',baseline_computed_once_not_three_models=True)
        for name in ['rmse_all','rmse_high','rmse_clean','bias_all','bias_high','bias_clean','n_missed_events','n_false_predicted_events','weighted_timing_cost']:
            item[f'model_{name}']=float(getattr(row,name));item[f'B0_{name}']=bp[name];item[f'model_minus_B0_{name}']=float(getattr(row,name)-bp[name])
        comparisons.append(item)
    pd.DataFrame(comparisons).to_csv(OUT/'all_models_vs_B0_per_seed.csv',index=False)
    meta_report_tables(d)
    gate=decision(m,p,bp);dump(OUT/'screening_decision.json',gate)
    assert_prepared();check_hashes(OUT/'meta_input_source_hashes.json')
    dump(OUT/'run_complete.json',dict(completed=True,time=now(),primary=PRIMARY,actual_new_expert_tree_fits=6,cached_final_experts=18,
        actual_meta_problems=27,candidate_LS_systems=630,actual_lstsq_calls=603,new_GAN_fits=0,actual_final_expert_refits=0,maximum_numeric_date='2021-02-21',
        old_internal_validation_read=False,outer_evaluation=False,primary_passed_all_three=gate['primary_passed_all_three'],
        stable_beyond_spatial_base_all_three=gate['stable_beyond_spatial_base_all_three'],all_nine_peak_cases_aligned=gate['all_nine_peak_cases_aligned'],
        training_screen_repaired=gate['training_screen_repaired'],final_problem_solved=False,adopted=False))
    print(p[['seed','arm','rmse_all','rmse_high','rmse_clean','weighted_timing_cost','n_missed_events','n_false_predicted_events']].to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','inner_worker','freeze_meta_inputs','meta_worker','collect']);parser.add_argument('--seed',type=int)
    args=parser.parse_args()
    if args.action in ['inner_worker','meta_worker']:{'inner_worker':inner_worker,'meta_worker':meta_worker}[args.action](args.seed)
    else:{'prepare':prepare,'freeze_meta_inputs':freeze_meta_inputs,'collect':collect}[args.action]()
