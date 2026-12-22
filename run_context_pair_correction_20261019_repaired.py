"""Fixed scale/context/pair representations over byte-identical prior OOF data.

No new trees/GANs/OOF expert fits. Prepare freezes all inputs; workers perform
one fixed SLSQP call for each of twelve problems and stop on numerical failure.
"""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import argparse,hashlib,json,shutil,time
import numpy as np
import pandas as pd
import scipy
import context_pair_meta_models_20261019 as models
import oof_spatial_meta_models_20261019 as old_models
import run_peak_timing_priority_20261018 as scoring
from run_oof_spatial_correction_20261019 import pooled as pooled_metrics

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/context_pair_correction_20261019_repaired'
OLD=ROOT/'outputs/oof_spatial_correction_20261019'
SEEDS=[42,2026,3407]
FOLDS=[('2018','2018-03-01','2019-02-28'),('2019','2019-03-01','2020-02-29'),('2020','2020-03-01','2021-02-21')]
CACHED=['L56_local','R59_shared_residual','C_oof_simplex','A_oof_additive','P_oof_softphysics']
NEW=models.ARMS.copy()
PRIMARY=models.PRIMARY
ARMS=CACHED+NEW
SOURCES={}


def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,v):Path(p).write_text(json.dumps(models.jsonable(v),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def track(p):
    p=Path(p).resolve();h=sha(p);assert str(p) not in SOURCES or SOURCES[str(p)]==h,p
    SOURCES[str(p)]=h;return p
def bank(p):
    with np.load(track(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def check_hashes(p):
    for path,h in read(p).items():assert sha(path)==h,path


def protocol():
    return dict(version='fixed_scale_context_pair_representation_v1',primary=PRIMARY,seeds=SEEDS,arms=ARMS,
      task='Same-day concentration estimation; not advance forecast.',numeric_cap='2021-02-21',folds=FOLDS,gap_days=7,
      new_tree_fits=0,new_GAN_fits=0,expert_refits=0,new_optimization_problems=36,cached_seed_arms=CACHED,
      execution_repair='Receipt duplicate keyword removed; original3interruptedcalls retained,scientificprotocolunchanged.',prior_interrupted_optimizer_calls=3,total_optimizer_calls_including_interrupted=39,
      expected_counts=dict(fold=81,daily=29403,event=1458,pooled=27,highest_cases=81,B0_days=1089,B0_events=54),
      reuse='Exact old legalCSOOF rows358/723/1089,oldH dD/dR/z3/q/s/chemmeanstd and oldNO_LABELS eval inputs. Five oldseedarms preserved, B0one deterministic predictor.',
      common_H='[dD,dR,1,b_z,zNO2,zDI,zRI]7dim. S_scale uses commonH;I_context adds b_z*z3 (10dim);K/KP add standardizedkappa3 (13dim).',
      kappa='(PMpeer1-PMpeer2)*(chempeer1_j-chempeer2_j)/4 forNO2/DI/RI. PM onlyCSrowcolumns54/55,chem onlypeerowncolumns1/18/19. Hidden targetcurrentPM never used.',
      new_statistics='bmean/std andkappamean/std fromonlysame legalCSOOFrows;constantfeaturefails,no fallback. OlddD/dR,z3,s notrefit.',
      objective='mean((q-Htheta)^2)+.01*sum(theta[3:]^2);alpha2simplex,gamma0index2unpenalized. KP additionally .2*mean_i sum_j relu(-sign_j*(gamma_j+delta_j*b_z_i))^2,sign=[+,-,+].',
      output='b+sHtheta rawfit forconvexity, finalfloor0only,notime shift/ratio/peakrule/trueclassrouting/downstreamtree.',
      solver=dict(method='SLSQP',initial='allzeros',maxiter=models.MAXITER,ftol=models.FTOL,exact_objective_gradient=True,exact_constraint_jacobian=True,
        restarts=0,feasibility_tolerance=models.FEASIBILITY_TOL,KKT_limit='1e-7*(1+maxabs(H.T@q/n)+maxabs(theta))',
        acceptance='optimizer.success AND feasible AND finite AND originalprojectedKKT<=limit;failedcandidate/receipt saved,worker stops,no silentrefit'),
      contrasts='A_oof_additive->S_scale tests freeb main effect;S->I testsbackgroundinteraction;I->K adds pairedinformation;K->KP isolatesconditionalsoftprior.',
      prior_boundary='Onlyexplicitconditionalincrement signpreference,notoverallNO2monotonicity/conservation;notoriginalpatentGANmarginalcovarianceloss.',
      primary_gate='Original9requirementsperseed KPvsL56direct:all/high/ordinaryRMSE,miss/false,matchedlagabssum,eventamplitudeRMSE notmore;timingstrictlylowerandin>=2folds.',
      B0_gate='PerseedKPall/high/ordinaryRMSE,miss/false<=onedeterministicB0.',
      C_gate='PerseedKPall/high/ordinaryRMSE,miss/false<=same-seedfrozenC_oof_simplex;stable_beyond_C_all_three.',
      repair_gate='OriginalD9+B0five+CfiveineveryseedANDall9highesteventoffset0andpredannualmaxdate=truepeakdate.Noautomaticadoption.',
      historical_limit='Samehistoricalfoldsrepeatedlyviewed,exploratorynotblindconfirmation;3seedsdifferentfrozenexpertinputs,nottreblingindependentdays.',
      data_limit='Final-table reference labels;CTGANcellprovenanceuncertified;negativeoriginalneighbourinputsretained.RI=NO2+MDA8proxy.',
      protection='ProtectallcurrentoldOOFoutputsplusinheritedlegacyfilehashes;freezeallnewbanks/splits/stats/fit/evalNO_LABELS/sourcebeforefit.')


def construct_pair_bank(X):
    """Only neighbour current PM and neighbours' own chemistry, never target PM."""
    X=np.asarray(X,float);assert X.ndim==3 and X.shape[1:]==(3,65)
    peer_PM=X[:,0,54:56].copy();peer_chemistry=X[:,[1,2]][:,:,[1,18,19]].copy()
    kappa=(peer_PM[:,0]-peer_PM[:,1])[:,None]*(peer_chemistry[:,0]-peer_chemistry[:,1])/4
    return dict(peer_PM=peer_PM,peer_chemistry=peer_chemistry,kappa=kappa,b0=np.maximum(peer_PM.mean(axis=1),0))


def prepare():
    assert not OUT.exists(),'Unique new output directory required.'
    assert read(OLD/'run_complete.json')['completed']
    assert read(ROOT/'diagnostics/oof_spatial_review_20261019/audit_receipt.json')['verified']
    check_hashes(OLD/'source_hashes.json');check_hashes(OLD/'meta_input_source_hashes.json');check_hashes(OLD/'legacy_protection_hashes.json')
    OUT.mkdir(parents=True);dump(OUT/'protocol_before_training.json',dict(time=now(),protocol=protocol()))
    protected=dict(read(OLD/'legacy_protection_hashes.json'))
    for p in OLD.rglob('*'):
        if p.is_file():protected[str(p.resolve())]=sha(p)
    dump(OUT/'legacy_protection_hashes.json',protected)
    a=bank(OLD/'training_features.npz');assert a['X'].shape==(2178,3,65) and a['dates'][-1]=='2021-02-21'
    feature=construct_pair_bank(a['X']);np.testing.assert_array_equal(feature['b0'],np.maximum(a['base'][:,0],0))
    np.savez_compressed(OUT/'pair_feature_bank.npz',dates=a['dates'],**feature)
    controls=OUT/'controls';controls.mkdir()
    names=['fold_metrics.csv','event_metrics.csv','all_daily_predictions.csv','pooled_metrics.csv','three_seed_means.csv',
        'B0_fold_metrics.csv','B0_all54events.csv','B0_all1089days.csv','B0_pooled_one_predictor.csv','meta_coefficients.csv',
        'meta_output_contributions.csv','screening_decision.json']
    for name in names:shutil.copyfile(track(OLD/name),controls/name);assert sha(OLD/name)==sha(controls/name)
    dump(controls/'reuse_receipt.json',dict(cached_seed_arms=CACHED,fold_cases=45,daily_rows=16335,event_rows=810,
        source=str(OLD.resolve()),actual_new_tree_fits=0,actual_old_meta_refits=0,B0_is_one_predictor=True))
    for seed in SEEDS:
        for (fold,start,end),expected in zip(FOLDS,[358,723,1089]):
            src=OLD/f'meta_inputs/seed_{seed}/fold_{fold}';old=bank(src/'fit_arrays.npz');ev=bank(src/'evaluation_inputs_NO_LABELS.npz')
            assert len(old['q'])==expected and str(old['dates'][-1])==str(np.datetime64(start)-np.timedelta64(8,'D'))
            ids=np.searchsorted(a['dates'],old['dates']);assert a['dates'][ids].tolist()==old['dates'].tolist()
            np.testing.assert_array_equal(feature['b0'][ids],old['base'])
            stats=models.context_statistics(old['base'],feature['kappa'][ids]);folder=OUT/f'inputs/seed_{seed}/fold_{fold}';folder.mkdir(parents=True)
            arrays=dict(old_H=old['H'],q=old['q'],absolute_y=old['absolute_y'],base=old['base'],pD=old['pD'],pR=old['pR'],
                chemistry=old['chemistry'],dates=old['dates'],origins=old['origins'],expert_train_end=old['expert_train_end'],
                old_mean=old['mean'],old_scale=old['scale'],s=old['s'],kappa=feature['kappa'][ids],**stats)
            for arm in NEW:
                arrays['H_'+arm]=models.design(old['H'],old['base'],feature['kappa'][ids],stats,arm)
                np.testing.assert_array_equal(arrays['H_'+arm][:,:3],old['H'][:,:3]);np.testing.assert_array_equal(arrays['H_'+arm][:,4:7],old['H'][:,3:6])
            np.savez_compressed(folder/'fit_arrays.npz',**arrays)
            eid=np.searchsorted(a['dates'],ev['dates']);assert a['dates'][eid].tolist()==ev['dates'].tolist()
            assert str(ev['dates'][0])==start and str(ev['dates'][-1])==end
            np.testing.assert_array_equal(feature['b0'][eid],ev['base'])
            oldH=old_models.design(ev['pD'],ev['pR'],ev['base'],ev['chemistry'],dict(mean=old['mean'],scale=old['scale'],s=old['s']),'A')
            evaluation=dict(**ev,old_H=oldH,kappa=feature['kappa'][eid])
            for arm in NEW:evaluation['H_'+arm]=models.design(oldH,ev['base'],feature['kappa'][eid],stats,arm)
            assert 'absolute_y' not in evaluation and 'q' not in evaluation and 'y' not in evaluation
            np.savez_compressed(folder/'evaluation_inputs_NO_LABELS.npz',**evaluation)
            dump(folder/'own_meta_statistics.json',dict(n=expected,first=str(old['dates'][0]),last=str(old['dates'][-1]),
                old_chemistry_statistics_and_s_reused_exactly=True,old_mean=old['mean'],old_scale=old['scale'],s=old['s'],**stats))
    for fold,_,_ in FOLDS:
        xs=[bank(OUT/f'inputs/seed_{seed}/fold_{fold}/fit_arrays.npz') for seed in SEEDS]
        for key in ['old_mean','old_scale','s','b_mean','b_scale','kappa_mean','kappa_scale','dates','q','absolute_y','base','kappa']:
            for item in xs[1:]:np.testing.assert_array_equal(xs[0][key],item[key])
    for name in ['run_context_pair_correction_20261019_repaired.py','context_pair_meta_models_20261019.py',
        'diagnostics/context_pair_repaired_review_20261019/packaging_repair_history.json',
        'oof_spatial_meta_models_20261019.py','run_oof_spatial_correction_20261019.py','run_peak_timing_priority_20261018.py',
        'run_seasonal_hybrid_pilot_20261017.py','run_experiment.py']:track(ROOT/name)
    for path in OUT.rglob('*'):
        if path.is_file():track(path)
    snap=OUT/'code_snapshot';snap.mkdir()
    for path in list(SOURCES):
        if Path(path).suffix=='.py':shutil.copyfile(path,snap/Path(path).name)
    for path in snap.iterdir():track(path)
    dump(OUT/'source_hashes.json',SOURCES)
    dump(OUT/'prepared.json',dict(completed=True,time=now(),actual_new_fits=0,actual_new_tree_fits=0,new_optimization_problems_planned=36,
        scipy_version=scipy.__version__,maximum_numeric_date='2021-02-21',all_fit_stats_and_NO_LABELS_evaluation_inputs_frozen=True))
    check_hashes(OUT/'legacy_protection_hashes.json')


def assert_prepared():
    assert read(OUT/'prepared.json')['completed']
    assert read(OUT/'protocol_before_training.json')['protocol']==json.loads(json.dumps(protocol()))
    check_hashes(OUT/'source_hashes.json');check_hashes(OUT/'legacy_protection_hashes.json')


def fit_worker(seed):
    assert seed in SEEDS;assert_prepared()
    wd=OUT/f'worker_seed_{seed}';wd.mkdir(exist_ok=True);assert not (wd/'started.json').exists(),'No silent repeat fits.'
    dump(wd/'started.json',dict(time=now(),seed=seed,problems_planned=12));inventory=[]
    for fold,_,_ in FOLDS:
        inp=OUT/f'inputs/seed_{seed}/fold_{fold}';a=bank(inp/'fit_arrays.npz');ev=bank(inp/'evaluation_inputs_NO_LABELS.npz')
        assert 'y' not in ev and 'absolute_y' not in ev and 'q' not in ev
        for arm in NEW:
            folder=OUT/f'fits/seed_{seed}/fold_{fold}/{arm}';folder.mkdir(parents=True);H=a['H_'+arm]
            start=time.perf_counter();result=models.solve(H,a['q'],arm)
            receipt=dict(seed=seed,fold=fold,n=len(a['q']),first_meta_date=str(a['dates'][0]),
                last_meta_date=str(a['dates'][-1]),evaluation_labels_read=False,seconds=time.perf_counter()-start,**result)
            dump(folder/'fit_receipt.json',receipt)
            inventory.append(dict(seed=seed,fold=fold,arm=arm,actual_optimization_problems=1,accepted=result['accepted'],
                optimizer_success=result['optimizer_success'],iterations=result['iterations'],KKT_Linf=result['KKT_Linf'],KKT_limit=result['KKT_limit']))
            pd.DataFrame(inventory).to_csv(wd/'fit_inventory.csv',index=False)
            if not result['accepted']:
                np.savez_compressed(folder/'failed_candidate.npz',theta=result['theta'],gradient=result['gradient'])
                dump(wd/'numerical_failure.json',dict(seed=seed,fold=fold,arm=arm,failed_receipt=str((folder/'fit_receipt.json').resolve()),
                    actual_problems_attempted=len(inventory),no_restart_or_replacement=True))
                raise RuntimeError(f'Fixed one-run numerical acceptance failed: seed{seed} fold{fold} {arm}')
            model=dict(arm=np.asarray(arm),theta=result['theta'],s=a['s'],old_mean=a['old_mean'],old_scale=a['old_scale'],
                b_mean=a['b_mean'],b_scale=a['b_scale'],kappa_mean=a['kappa_mean'],kappa_scale=a['kappa_scale'])
            np.savez_compressed(folder/'model.npz',**model)
            he=ev['H_'+arm];theta=np.r_[result['theta'],np.zeros(13-len(result['theta']))];s=float(a['s']);raw=models.predict_raw(he,ev['base'],s,result['theta'])
            terms=dict(expert_correction=s*(he[:,0]*theta[0]+he[:,1]*theta[1]),additive_intercept=np.full(len(he),s*theta[2]),
                background_main=s*he[:,3]*theta[3])
            bz=he[:,3];z=he[:,4:7];kz=(ev['kappa']-a['kappa_mean'])/a['kappa_scale']
            for j,name in enumerate(['NO2','DI','RI']):
                terms['chemical_main_'+name]=s*z[:,j]*theta[4+j]
                terms['context_'+name]=s*bz*z[:,j]*theta[7+j]
                terms['pair_'+name]=s*kz[:,j]*theta[10+j]
            total=sum(terms.values());np.testing.assert_allclose(raw,ev['base']+total,atol=1e-8,rtol=0)
            slopes=models.conditional_slopes(result['theta'],he,arm)
            data=dict(date=ev['dates'],observed_lag1=ev['observed_lag1'],b0=ev['base'],pD=ev['pD'],pR=ev['pR'],b_z=bz,
                **terms,unclipped_prediction=raw,predicted_pm25=np.maximum(raw,0))
            for j,name in enumerate(['NO2','DI','RI']):
                data['kappa_'+name]=ev['kappa'][:,j];data['kappa_z_'+name]=kz[:,j];data['z_'+name]=z[:,j]
                data['conditional_slope_'+name]=slopes[:,j];data['explicit_raw_derivative_'+name]=s/a['old_scale'][j]*slopes[:,j]
            pd.DataFrame(data).to_csv(folder/'predictions_NO_LABELS.csv',index=False)
    assert len(inventory)==12 and all(r['accepted'] for r in inventory)
    dump(wd/'complete.json',dict(completed=True,time=now(),seed=seed,actual_optimization_problems=12,restarts=0,new_tree_fits=0))
    assert_prepared()


def decision(fold,pool,base):
    rows=[]
    for seed in SEEDS:
        tab=pool[pool.seed.eq(seed)].set_index('arm');p=tab.loc[PRIMARY];d=tab.loc['L56_local'];c=tab.loc['C_oof_simplex']
        pf=fold[fold.seed.eq(seed)&fold.arm.eq(PRIMARY)].set_index('fold');df=fold[fold.seed.eq(seed)&fold.arm.eq('L56_local')].set_index('fold')
        req={key+'_not_more':bool(p[key]<=d[key]) for key in ['rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events',
            'matched_peak_time_absolute_error_sum','event_peak_amplitude_rmse']}
        req.update(weighted_timing_lower=bool(p.weighted_timing_cost<d.weighted_timing_cost),timing_lower_in_two_folds=bool((pf.weighted_timing_cost<df.weighted_timing_cost).sum()>=2))
        five=['rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events']
        b_req={key+'_not_more':bool(p[key]<=base[key]) for key in five};c_req={key+'_not_more':bool(p[key]<=c[key]) for key in five}
        peaks=bool((pf.highest_event_matched&pf.highest_event_offset_days.eq(0)&pf.maximum_prediction_date.eq(pf.peak_date)).all())
        rows.append(dict(seed=seed,requirements=req,primary_passed=all(req.values()),B0_requirements=b_req,stable_beyond_B0=all(b_req.values()),
            C_requirements=c_req,stable_beyond_C=all(c_req.values()),all_three_highest_processes_aligned=peaks))
    return dict(primary=PRIMARY,results=rows,primary_passed_all_three=all(r['primary_passed'] for r in rows),
        stable_beyond_spatial_base_all_three=all(r['stable_beyond_B0'] for r in rows),stable_beyond_C_all_three=all(r['stable_beyond_C'] for r in rows),
        all_nine_peak_cases_aligned=all(r['all_three_highest_processes_aligned'] for r in rows),
        training_screen_repaired=all(r['primary_passed'] and r['stable_beyond_B0'] and r['stable_beyond_C'] and r['all_three_highest_processes_aligned'] for r in rows),
        adopted=False,final_problem_solved=False,historical_fold_exploration=True)


def report_tables(new_daily):
    coefficients=[]
    for seed in SEEDS:
        for fold,_,_ in FOLDS:
            for arm in NEW:
                folder=OUT/f'fits/seed_{seed}/fold_{fold}/{arm}';m=bank(folder/'model.npz');r=read(folder/'fit_receipt.json')
                theta=np.r_[m['theta'],np.zeros(13-len(m['theta']))]
                item=dict(seed=seed,fold=fold,arm=arm,**dict(zip(models.NAMES,theta)),s=float(m['s']),b_mean=float(m['b_mean']),b_scale=float(m['b_scale']),
                    meta_rows=r['n'],first_meta_date=r['first_meta_date'],last_meta_date=r['last_meta_date'],objective=r['objective'],mse=r['mse'],
                    ridge_term=r['ridge_term'],sign_penalty=r['sign_penalty'],accepted=r['accepted'],optimizer_success=r['optimizer_success'],
                    iterations=r['iterations'],KKT_Linf=r['KKT_Linf'],KKT_limit=r['KKT_limit'])
                for j,name in enumerate(['NO2','DI','RI']):
                    item['old_mean_'+name]=float(m['old_mean'][j]);item['old_scale_'+name]=float(m['old_scale'][j])
                    item['kappa_mean_'+name]=float(m['kappa_mean'][j]);item['kappa_scale_'+name]=float(m['kappa_scale'][j])
                    item['training_violation_count_'+name]=int(r['conditional_violation_counts'][j]);item['training_violation_fraction_'+name]=float(r['conditional_violation_fraction'][j])
                coefficients.append(item)
    coef=pd.DataFrame(coefficients);assert len(coef)==36;coef.to_csv(OUT/'context_pair_meta_coefficients.csv',index=False)
    new_daily.to_csv(OUT/'context_pair_output_contributions.csv',index=False)
    k=new_daily[new_daily.arm.eq('K_pair_context')].set_index(['seed','fold','date']).sort_index()
    kp=new_daily[new_daily.arm.eq(PRIMARY)].set_index(['seed','fold','date']).sort_index();assert k.index.equals(kp.index)
    diff=pd.DataFrame(index=k.index);diff['observed_pm25']=k.observed_pm25
    terms=['expert_correction','additive_intercept','background_main']+[stem+name for stem in ['chemical_main_','context_','pair_'] for name in ['NO2','DI','RI']]
    for col in terms+['unclipped_prediction','predicted_pm25']:diff['KP_minus_K_'+col]=kp[col]-k[col]
    np.testing.assert_allclose(diff.KP_minus_K_unclipped_prediction,diff[['KP_minus_K_'+term for term in terms]].sum(axis=1),atol=1e-8,rtol=0)
    diff.reset_index().to_csv(OUT/'KP_K_daily_difference.csv',index=False)
    ka=coef[coef.arm.eq('K_pair_context')].set_index(['seed','fold']).sort_index();pa=coef[coef.arm.eq(PRIMARY)].set_index(['seed','fold']).sort_index()
    cd=pd.DataFrame(index=ka.index)
    for col in models.NAMES+['objective','mse','ridge_term','sign_penalty']:
        cd['K_'+col]=ka[col];cd['KP_'+col]=pa[col];cd['KP_minus_K_'+col]=pa[col]-ka[col]
    cd.reset_index().to_csv(OUT/'KP_K_coefficient_difference.csv',index=False)


def collect():
    assert_prepared();assert not (OUT/'run_complete.json').exists()
    for seed in SEEDS:assert read(OUT/f'worker_seed_{seed}/complete.json')['actual_optimization_problems']==12
    ctrl=OUT/'controls';cm=pd.read_csv(ctrl/'fold_metrics.csv',float_precision='round_trip');ce=pd.read_csv(ctrl/'event_metrics.csv',float_precision='round_trip')
    cd=pd.read_csv(ctrl/'all_daily_predictions.csv',float_precision='round_trip');cp=pd.read_csv(ctrl/'pooled_metrics.csv',float_precision='round_trip')
    assert len(cm)==45 and len(ce)==810 and len(cd)==16335 and set(cd.arm)==set(CACHED)
    metrics=[];events=[];daily=[];inventory=[]
    for row in cm.itertuples():inventory.append(dict(seed=row.seed,fold=row.fold,arm=row.arm,cached_control=True,actual_optimization_problems=0))
    for seed in SEEDS:
        for fold,_,_ in FOLDS:
            reference=cd[cd.seed.eq(seed)&cd.fold.eq(int(fold))&cd.arm.eq('L56_local')].sort_values('date')
            dates=reference.date.to_numpy(str);y=reference.observed_pm25.to_numpy(float);lag=reference.observed_lag1.to_numpy(float)
            for arm in NEW:
                frame=pd.read_csv(OUT/f'fits/seed_{seed}/fold_{fold}/{arm}/predictions_NO_LABELS.csv',float_precision='round_trip');assert frame.date.tolist()==dates.tolist()
                frame['observed_pm25']=y;frame['observed_lag1']=lag;frame['spatial_base']=frame.b0
                m,ee=scoring.scores(dates,y,lag,frame.predicted_pm25.to_numpy(),seed,arm,'fixed_context_pair')
                metrics.append(dict(seed=seed,fold=int(fold),arm=arm,**m))
                for item in ee:item.update(fold=int(fold))
                events.extend(ee);frame['seed']=seed;frame['fold']=int(fold);frame['arm']=arm;daily.append(frame)
                inventory.append(dict(seed=seed,fold=int(fold),arm=arm,cached_control=False,actual_optimization_problems=1))
    nm=pd.DataFrame(metrics);ne=pd.DataFrame(events);nd=pd.concat(daily,ignore_index=True)
    pools=[]
    for seed in SEEDS:
        for arm in NEW:
            ss=lambda f:f.seed.eq(seed)&f.arm.eq(arm)
            pools.append(dict(seed=seed,arm=arm,**pooled_metrics(nd[ss(nd)],ne[ss(ne)],nm[ss(nm)])))
    m=pd.concat([cm,nm],ignore_index=True);e=pd.concat([ce,ne],ignore_index=True);d=pd.concat([cd,nd],ignore_index=True);p=pd.concat([cp,pd.DataFrame(pools)],ignore_index=True)
    inv=pd.DataFrame(inventory)
    assert len(m)==81 and len(e)==1458 and len(d)==29403 and len(p)==27 and len(inv)==81 and inv.actual_optimization_problems.sum()==36
    assert d.date.max()=='2021-02-21'
    for name,frame in [('fold_metrics.csv',m),('event_metrics.csv',e),('all_daily_predictions.csv',d),('pooled_metrics.csv',p),('fit_inventory.csv',inv)]:frame.to_csv(OUT/name,index=False)
    p.groupby('arm',sort=False).mean(numeric_only=True).drop(columns='seed').to_csv(OUT/'three_seed_means.csv')
    for name in ['B0_fold_metrics.csv','B0_all54events.csv','B0_all1089days.csv','B0_pooled_one_predictor.csv']:
        shutil.copyfile(ctrl/name,OUT/name);assert sha(ctrl/name)==sha(OUT/name)
    base=pd.read_csv(ctrl/'B0_pooled_one_predictor.csv',float_precision='round_trip').iloc[0]
    report_tables(nd)
    comparisons=[]
    for row in p.itertuples():
        c=p[p.seed.eq(row.seed)&p.arm.eq('C_oof_simplex')].iloc[0]
        item=dict(seed=row.seed,arm=row.arm,B0_one_predictor_not_three_seeds=True)
        for key in ['rmse_all','rmse_high','rmse_clean','bias_all','bias_high','bias_clean','n_missed_events','n_false_predicted_events','weighted_timing_cost']:
            item['model_'+key]=float(getattr(row,key));item['B0_'+key]=float(base[key]);item['model_minus_B0_'+key]=float(getattr(row,key)-base[key])
            item['C_'+key]=float(c[key]);item['model_minus_C_'+key]=float(getattr(row,key)-c[key])
        comparisons.append(item)
    pd.DataFrame(comparisons).to_csv(OUT/'all_models_vs_B0_and_C.csv',index=False)
    gate=decision(m,p,base);dump(OUT/'screening_decision.json',gate)
    assert_prepared()
    dump(OUT/'run_complete.json',dict(completed=True,time=now(),primary=PRIMARY,actual_optimization_problems=36,new_tree_fits=0,new_GAN_fits=0,expert_refits=0,
        cached_seed_arms=5,prior_interrupted_optimizer_calls=3,total_optimizer_calls_including_interrupted=39,maximum_numeric_date='2021-02-21',old_internal_validation_read=False,outer_evaluation=False,
        primary_passed_all_three=gate['primary_passed_all_three'],stable_beyond_spatial_base_all_three=gate['stable_beyond_spatial_base_all_three'],
        stable_beyond_C_all_three=gate['stable_beyond_C_all_three'],all_nine_peak_cases_aligned=gate['all_nine_peak_cases_aligned'],
        training_screen_repaired=gate['training_screen_repaired'],adopted=False,final_problem_solved=False))
    print(p[['seed','arm','rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events']].to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','fit_worker','collect']);parser.add_argument('--seed',type=int)
    args=parser.parse_args()
    if args.action=='fit_worker':fit_worker(args.seed)
    else:{'prepare':prepare,'collect':collect}[args.action]()
