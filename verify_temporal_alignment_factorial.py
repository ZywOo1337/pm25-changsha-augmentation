"""Independent no-fit verification of the crossed temporal GAN experiment.

Requires completion markers before inference. The first round is immutable;
different own losses are reported separately from the common raw-transition
benchmark. Only the new directory receives a success audit after all checks.
"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import argparse
import itertools
import json
import hashlib

import run_experiment  # sklearn must initialize before torch on this host.
import verify_temporal_consistency_gan as previous
import temporal_alignment_training as trainer
from conditional_temporal_losses import ConditionalTemporalTargets
import numpy as np
import pandas as pd
import torch
import joblib
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/temporal_alignment_factorial_20261014'
FIRST=previous.OUT
FOLDS=previous.FOLDS
SEEDS=previous.SEEDS
VARIANTS=['log_prev','raw_prev','log_transition','raw_transition']
NEW=VARIANTS[1:]
GENERATOR_ARMS=['parent_epoch100','continuation_control']+VARIANTS
ARMS=GENERATOR_ARMS+['training_selected','bootstrap']
REUSED={'parent_epoch100':'parent_epoch100','continuation_control':'continuation_control',
        'log_prev':'temporal_1','bootstrap':'bootstrap'}
KEYS=['fold','seed','arm','predictor','synthetic_weight']
WEIGHTS=np.array([.4,.2,.2,.2])

sha=previous.sha
read=previous.read
close=previous.close


def first_phase_guard(out):
    path=FIRST/'integrity_audit.json';audit=read(path)
    assert audit['verified'] and audit['stage']=='all'
    assert sha(path)=='a65f454df9516a6dd4f7976b657747cf659947e8e0a8edb18038ed59b82d7af1'
    hashes={str(path):sha(path)}
    for section in ['training','prediction']:
        hashes.update(audit[section]['source_sha256'])
    for filename,digest in audit['training']['train_code_sha256'].items():
        assert sha(ROOT/filename)==digest==sha(FIRST/'code_snapshot'/filename)
        hashes[str(ROOT/filename)]=digest
        hashes[str(FIRST/'code_snapshot'/filename)]=digest
    assert all(sha(p)==h for p,h in hashes.items())
    baseline=out/'diagnostics/immutable_first_phase_source_manifest.json'
    if baseline.exists():
        frozen=read(baseline)['sha256'];assert all(sha(p)==h for p,h in frozen.items())
        hashes.update(frozen)
    return hashes


def code_guard(out):
    repair=read(out/'implementation_repair_before_training.json')
    assert not repair['parameters_changed'] and repair['new_fits_before_repair']==0 and repair['old_files_unchanged']
    assert repair['protocol_sha256']==sha(out/'protocol_before_training.json')
    stages={}
    for stage in ['train','predict']:
        path=out/f'runtime_code_sha256_{stage}.json'
        if not path.exists():continue
        mapping=read(path);stages[stage]=mapping
        for filename,digest in mapping.items():
            assert sha(ROOT/filename)==digest
            initial=out/'code_snapshot'/filename
            if sha(initial)!=digest:
                assert filename=='run_temporal_alignment_factorial.py'
                original=initial.read_text(encoding='utf-8')
                repaired=original.replace("common['groups']","common['group_results']")
                assert repaired==(ROOT/filename).read_text(encoding='utf-8')
    return stages


def target_numpy(fold,quotas,variant):
    ids=fold.ids;fields=fold.train[['PM25','DI','NO2','RI_proxy']].to_numpy(float)
    endpoint=fields[ids];prior=fields[ids-1]
    counts=np.bincount(fold.labels,minlength=len(quotas))
    probability=quotas[fold.labels]/counts[fold.labels];probability=probability/probability.sum()
    delta=endpoint-prior
    if variant.startswith('log_'):delta[:,1]=np.log1p(endpoint[:,1])-np.log1p(prior[:,1])
    history=np.column_stack([prior[:,0],prior[:,0]-fields[ids-2,0],
                            np.log1p(prior[:,1]) if variant.startswith('log_') else prior[:,1],prior[:,2]])
    dm=probability@delta;hm=probability@history
    ds=np.maximum(np.sqrt(probability@np.square(delta-dm)),1e-5)
    hs=np.maximum(np.sqrt(probability@np.square(history-hm)),1e-5)
    d=(delta-dm)/ds;h=(history-hm)/hs
    transition=variant.endswith('transition');ng=4 if transition else 3
    groups=2*(prior[:,0]>75).astype(int)+(endpoint[:,0]>75).astype(int) if transition else \
        np.where(prior[:,0]<=35,0,np.where(prior[:,0]<=75,1,2))
    group_counts=np.bincount(groups,minlength=ng);mass=np.bincount(groups,weights=probability,minlength=ng)
    means=np.zeros((ng,4));hmeans=np.zeros((ng,4));dd=np.zeros((ng,4,4));dh=dd.copy()
    for group in range(ng):
        use=groups==group
        if not mass[group]:continue
        w=probability[use]/mass[group]
        means[group]=w@d[use];hmeans[group]=w@h[use]
        dc=d[use]-means[group];hc=h[use]-hmeans[group]
        dd[group]=(dc*w[:,None]).T@dc;dh[group]=(dc*w[:,None]).T@hc
    return dict(variant=variant,prior=prior,p=probability,dm=dm,ds=ds,hm=hm,hs=hs,h=h,
                groups=groups,counts=group_counts,mass=mass,means=means,hmeans=hmeans,dd=dd,dh=dh,
                eligible=(group_counts>=20)&(mass>0),n_groups=ng)


def target_check(target,oracle):
    pairs={'row_quota_probabilities':'p','global_delta_mean':'dm','global_delta_std':'ds',
           'global_history_mean':'hm','global_history_std':'hs','history_standardized':'h',
           'group_masses':'mass','group_delta_means':'means','group_history_means':'hmeans',
           'group_delta_covariances':'dd','group_delta_history_covariances':'dh'}
    maximum=0.
    for buffer,key in pairs.items():
        diff=float(np.max(abs(getattr(target,buffer).cpu().numpy()-oracle[key])))
        assert diff<1e-9;maximum=max(maximum,diff)
    np.testing.assert_array_equal(target.history_groups.cpu().numpy(),oracle['groups'])
    np.testing.assert_array_equal(target.eligible_groups.cpu().numpy(),oracle['eligible'])
    return maximum


def census_numpy(raw,oracle):
    raw=np.asarray(raw,dtype=np.float64);prior=oracle['prior']
    delta=raw[:,[0,19,2,20]]-prior
    # Field positions are independently asserted in verify_generators.
    if oracle['variant'].startswith('log_'):delta[:,1]=np.log1p(raw[:,19])-np.log1p(prior[:,1])
    d=(delta-oracle['dm'])/oracle['ds'];h=oracle['h'];groups=oracle['groups'];p=oracle['p']
    errors=np.zeros((oracle['n_groups'],3));records=[]
    for group in range(oracle['n_groups']):
        use=(groups==group)&(p>0);count=int(use.sum());mass=float(p[use].sum())
        represented=bool(oracle['eligible'][group] and count>=6 and mass>0)
        if mass:
            w=p[use]/mass;dm=w@d[use];hm=w@h[use];dc=d[use]-dm;hc=h[use]-hm
            dd=(dc*w[:,None]).T@dc;dh=(dc*w[:,None]).T@hc
            residual=dm-oracle['means'][group]
            errors[group]=[np.square(residual)@WEIGHTS,
                           np.square(dd-oracle['dd'][group]).mean(1)@WEIGHTS,
                           np.square(dh-oracle['dh'][group]).mean(1)@WEIGHTS]
        else:residual=None
        records.append(dict(group=group,represented=represented,n_rows=count,
                            residual=residual,mass=float(oracle['mass'][group])))
    aggregation=oracle['mass']*np.array([r['represented'] for r in records])
    if aggregation.sum():aggregation/=aggregation.sum()
    totals=aggregation@errors
    return dict(loss=float(totals@[1.,.5,.5]),mean=float(totals[0]),delta_cov=float(totals[1]),
                history_cov=float(totals[2]),weights=aggregation,records=records)


def census_compare(expected,saved):
    maximum=0.
    for key in ['loss','mean','delta_cov','history_cov']:maximum=max(maximum,close(expected[key],saved[key],1e-8))
    np.testing.assert_allclose(expected['weights'],saved['group_weights'],atol=1e-12,rtol=0)
    for record in expected['records']:
        s=saved['group_results'][record['group']]
        assert s['represented']==record['represented'] and s['n_rows']==record['n_rows']
        close(record['mass'],s['frozen_quota_mass'])
        if record['residual'] is not None:
            np.testing.assert_allclose(record['residual'],s['mean_delta_residual_standardized'],atol=1e-8,rtol=0)
    return maximum


def checkpoint_path(fold,seed,profile):
    if profile=='parent_epoch100':return previous.OLD/f'fold_{fold}'/f'seed_{seed}'/'class_and_moments/checkpoints/epoch_100.pt'
    if profile in REUSED:return FIRST/f'fold_{fold}'/f'seed_{seed}'/REUSED[profile]/'checkpoint.pt'
    return OUT/f'fold_{fold}'/f'seed_{seed}'/profile/'checkpoint.pt'


def verify_generators(out,device):
    completed=read(out/'generator_training_complete.json')
    assert completed['completed'] and completed['new_GAN_fits']==27 and completed['reused_generators']==27
    protocol=read(out/'protocol_before_training.json')['protocol'];assert protocol['fixed_temporal_coefficient']==1. and protocol['epochs_each']==20
    assert protocol['B_never_selects'] and protocol['no_outer_used_for_selection'] and protocol['old_incumbents_replaced'] is False
    first_hashes=first_phase_guard(out);code=code_guard(out)
    assert previous.joint.FULL_NAMES.index('PM25')==0 and previous.joint.FULL_NAMES.index('DI')==19
    assert previous.joint.FULL_NAMES.index('NO2')==2 and previous.joint.FULL_NAMES.index('RI_proxy')==20
    records=[];quality={};max_target=max_common=max_own=max_noise=max_old=max_total=max_tail=0.
    for name in FOLDS:
        fold,quotas=previous.fold_prefix(name,device)
        targets={v:ConditionalTemporalTargets.from_fold(fold,quotas,variant=v) for v in VARIANTS}
        oracles={v:target_numpy(fold,quotas,v) for v in VARIANTS}
        for variant in VARIANTS:max_target=max(max_target,target_check(targets[variant],oracles[variant]))
        for seed in SEEDS:
            for arm in GENERATOR_ARMS:
                folder=out/f'fold_{name}'/f'seed_{seed}'/arm;saved_audit=read(folder/'generative_audit.json')
                path=checkpoint_path(name,seed,arm);saved=torch.load(path,map_location=device,weights_only=True)
                assert saved_audit['checkpoint_sha256']==sha(path)
                assert saved['epoch']==(100 if arm=='parent_epoch100' else 120)
                if arm in NEW:
                    assert saved['variant']==arm and saved['weight']==1.
                    assert trainer._state_hash(saved['temporal_objective_targets'])==trainer._state_hash(targets[arm].state_dict())
                    logs=pd.read_csv(folder/'training_losses.csv',float_precision='round_trip')
                    np.testing.assert_array_equal(logs.epoch,np.arange(101,121));assert logs.variant.eq(arm).all() and logs.temporal_weight.eq(1).all()
                    expected=logs.adversarial+2*logs.reconstruction+5*logs.moments+fold.cfg['peak_weight']*logs.peak+ \
                        .2*(logs.diffusion+logs.chemistry)+100*logs.class_consistency+.1*logs.within_class_moments+logs.temporal_consistency
                    difference=float(np.max(abs(expected-logs.generator_total)));assert difference<1e-3;max_total=max(max_total,difference)
                    assert np.max(abs(logs.temporal_consistency-logs.temporal_mean-.5*logs.temporal_delta_cov-.5*logs.temporal_history_cov))<1e-8
                    steps=20*int(np.ceil(len(fold.ids)/fold.cfg['batch_size']))
                    for optimizer,multiplier in [('optimizer_generator',1),('optimizer_critic',fold.cfg['critic_steps'])]:
                        assert all(float(state['step'])==steps*multiplier for state in saved[optimizer]['state'].values())
                g=previous.joint.BoundedGenerator(len(previous.joint.PRIMITIVES),saved['config'],saved['generator']['class_means'].cpu().numpy()).to(device)
                g.load_state_dict(saved['generator'],strict=True);g.eval()
                for key,value in saved['mapping'].items():torch.testing.assert_close(value,fold.mapping.state_dict()[key],atol=0,rtol=0)
                positions=np.arange(len(fold.ids));probability=oracles['raw_transition']['p']
                for bank,offset in [('A',40001),('B',50001)]:
                    raw=previous.raw_from_generator(g,fold,positions,previous.private_noise(len(positions),fold.cfg['noise_dim'],seed+offset,device))
                    common=census_numpy(raw,oracles['raw_transition'])
                    max_common=max(max_common,census_compare(common,saved_audit['common_'+bank]))
                    if arm in VARIANTS:max_own=max(max_own,census_compare(census_numpy(raw,oracles[arm]),saved_audit['own_'+bank]))
                    else:assert saved_audit['own_'+bank] is None
                    tail=[r for r in common['records'] if r['group'] in [1,3]];mass=sum(r['mass'] for r in tail)
                    bias=sum(r['mass']*abs(r['residual'][1])*oracles['raw_transition']['ds'][1] for r in tail)/mass
                    max_tail=max(max_tail,close(float(bias),saved_audit['tail_DI_group_mean_abs_bias_'+bank],1e-7))
                    if arm in NEW:
                        result=previous.old_probes.TrainingProbe(fold,quotas,seed,bank).evaluate(g,120)
                        old=saved_audit['original_'+bank];assert result['qualified']==old['qualified']
                        for key in ['score','reconstruction','moments','corr_pm_di','corr_pm_ri_proxy']:
                            if key in result:max_old=max(max_old,close(result[key],old[key],1e-7))
                    else:
                        original=read(FIRST/f'fold_{name}'/f'seed_{seed}'/REUSED[arm]/'generative_audit.json')
                        assert saved_audit['original_'+bank]==original['original_'+bank]
                rng=np.random.default_rng(seed+99001);sampled=rng.choice(positions,128,replace=True,p=probability);repeat=np.repeat(sampled,16)
                raw=previous.raw_from_generator(g,fold,repeat,previous.private_noise(len(repeat),fold.cfg['noise_dim'],seed+99002,device)).reshape(128,16,21)
                sd=raw.std(1,ddof=0).mean(0);noise=float((sd/fold.span)@np.r_[.5,np.full(20,.5/20)])
                max_noise=max(max_noise,close(noise,saved_audit['noise_sensitivity'],1e-9))
                frame=pd.read_csv(folder/'synthetic.csv',float_precision='round_trip');frame[previous.joint.FULL_NAMES]=frame[previous.joint.FULL_NAMES].astype(np.float32)
                q=previous.physical_check(frame,fold,quotas) if len(frame) else dict(passed=False,n_generated=0)
                assert q['passed']==saved_audit['quality']['passed']==read(folder/'quality.json')['passed'];quality[(name,seed,arm)]=q
                if arm in REUSED:
                    original=pd.read_csv(FIRST/f'fold_{name}'/f'seed_{seed}'/REUSED[arm]/'synthetic.csv',float_precision='round_trip')
                    original[previous.joint.FULL_NAMES]=original[previous.joint.FULL_NAMES].astype(np.float32)
                    np.testing.assert_array_equal(original.to_numpy(),frame.to_numpy())
                records.append(dict(fold=name,seed=seed,arm=arm,original_gate_passed=q['passed'],checkpoint_sha256=sha(path)))
                del g,saved
        print(f'verified generators {name}: 18 checkpoint/audit pairs',flush=True)
    assert len(records)==54 and all(sha(p)==h for p,h in first_hashes.items())
    return dict(verified=True,generators_reloaded=54,new_GAN_warm_starts=27,reused_GANs=27,epochs_per_new_fit=20,
                maximum_target_difference=max_target,maximum_common_census_difference=max_common,maximum_own_census_difference=max_own,
                maximum_tail_DI_group_mean_bias_difference=max_tail,maximum_noise_difference=max_noise,maximum_original_probe_difference=max_old,
                maximum_logged_objective_rounding_difference=max_total,common_and_own_scopes_separate=True,
                stage_code_sha256=code,immutable_first_phase_source_sha256=first_hashes,records=records),quality


def verify_predictors(out,quality):
    complete=read(out/'experiment_complete.json');assert complete['completed'] and complete['prediction_rows']==288
    assert complete['new_GAN_fits']==27 and complete['new_gate_fits']==0 and not complete['old_incumbents_replaced']
    rows=pd.read_csv(out/'validation_metrics.csv',float_precision='round_trip');bins=pd.read_csv(out/'concentration_bin_metrics.csv',float_precision='round_trip')
    assert len(rows)==288 and not rows.duplicated(KEYS).any()
    assert set(rows[KEYS].itertuples(index=False,name=None))==set(itertools.product(FOLDS,SEEDS,ARMS,previous.PREDICTORS,[.25,1.]))
    available=rows[rows.prediction_available.eq(True)];assert len(bins)==5*len(available)
    frozen=read(out/'generator_selection_frozen.json');assert frozen['A_only'] and frozen['B_never_selects'] and frozen['no_downstream_selection']
    assert frozen['protocol_sha256']==sha(out/'protocol_before_training.json')
    choices={(r['fold'],r['seed']):r['selected'] for r in frozen['decisions']};assert len(choices)==9
    events=[json.loads(line) for line in (out/'progress.jsonl').read_text(encoding='utf-8').splitlines() if line]
    times=[pd.Timestamp(e['time']) for e in events if e['event']=='prediction_complete']
    assert times and pd.Timestamp(frozen['timestamp'])<min(times)
    first_sources=first_phase_guard(out)
    data,_=previous.independent_old.check_data_and_history()
    direct=previous.independent_process.direct_process(data.iloc[7:],data,np.arange(7,len(data)))
    canonical=previous.process_runner.load_data()
    difference=float(np.max(abs(direct[previous.independent_process.NAMES].to_numpy(float)-canonical.iloc[7:][previous.independent_process.NAMES].to_numpy(float))))
    assert difference<1e-10;data=canonical
    prior=read(previous.old_predict.OUT/'inner_selection_frozen.json');cache={};pred_cache={};source_hashes={}
    maxpred=maxmetric=maxbin=maxmean=maxreused=0.;records=[];reused_records=[]
    for row in rows.itertuples(index=False):
        chosen=choices[(row.fold,row.seed)] if row.arm=='training_selected' else row.arm
        assert row.source_profile==chosen
        passed=None if chosen=='bootstrap' else quality[(row.fold,row.seed,chosen)]['passed']
        assert previous.independent_old.flag(row.original_gate_passed)==passed
        if not row.prediction_available:
            assert passed is False
            fields=previous.independent_old.independent_metrics(np.array([20.,100.]),np.array([21.,101.]))
            assert all(pd.isna(getattr(row,k)) for k in fields)
            continue
        assert passed is not False
        end,valend,_=FOLDS[row.fold];ids=pd.read_csv(previous.OLD/f'fold_{row.fold}'/'eligible_training_clusters.csv').endpoint_id.to_numpy(int)
        real=data.iloc[ids];val=data[data.date.gt(end)&data.date.le(valend)];y=val.PM25.to_numpy(float)
        key=(row.fold,row.seed,chosen)
        if key not in cache:
            if chosen=='bootstrap':frame,_,_=previous.independent_old.generation_for_audit(data,row.fold,row.seed,'bootstrap',source_hashes)
            else:
                path=out/f'fold_{row.fold}'/f'seed_{row.seed}'/chosen/'synthetic.csv';source_hashes[str(path)]=sha(path)
                frame=pd.read_csv(path,float_precision='round_trip');frame[previous.joint.FULL_NAMES]=frame[previous.joint.FULL_NAMES].astype(np.float32)
                context=frame.context_id.to_numpy(int);assert data.date.iloc[context].le(end).all()
                for name in previous.independent_old.HISTORY:frame[name]=data[name].iloc[context].to_numpy(float)
            cache[key]=previous.independent_process.direct_process(frame,data,frame.context_id.to_numpy(int))
        frame=cache[key]
        names=previous.independent_old.FEATURES['environment_history_26'] if row.predictor=='history26_guarded' else previous.independent_process.NAMES
        folder=out/f'fold_{row.fold}'/f'seed_{row.seed}'/'predictors'/row.arm/f'weight_{row.synthetic_weight:g}'/row.predictor
        modelpath=folder/'predictor.joblib';predpath=folder/'predictions.csv'
        source_hashes[str(modelpath)]=sha(modelpath);source_hashes[str(predpath)]=sha(predpath)
        blob=joblib.load(modelpath);model=blob['model'];saved=pd.read_csv(predpath,float_precision='round_trip')
        assert blob['feature_names']==names and blob['synthetic_weight']==row.synthetic_weight
        assert blob['source_generator']==REUSED.get(chosen,chosen)
        assert blob['real_only_gate_reused'] and blob['history_cutoff']=='t-1' and blob['same_day']
        assert row.n_train==len(real)
        np.testing.assert_array_equal(pd.to_datetime(saved.date).to_numpy(),val.date.to_numpy());np.testing.assert_array_equal(saved.observed_pm25,y)
        x=val[names].to_numpy(float);p=model.predict(x);err=float(np.max(abs(p-saved.predicted_pm25)))
        assert err<1e-9;maxpred=max(maxpred,err)
        predkey=key+(row.predictor,row.synthetic_weight)
        if predkey in pred_cache:np.testing.assert_array_equal(pred_cache[predkey],p)
        else:pred_cache[predkey]=p.copy()
        if chosen in REUSED:
            source=FIRST/f'fold_{row.fold}'/f'seed_{row.seed}'/'predictors'/REUSED[chosen]/f'weight_{row.synthetic_weight:g}'/row.predictor
            oldblob=joblib.load(source/'predictor.joblib');oldpred=pd.read_csv(source/'predictions.csv',float_precision='round_trip')
            assert joblib.hash(model)==joblib.hash(oldblob['model'])
            olddiff=max(float(np.max(abs(p-oldpred.predicted_pm25))),float(np.max(abs(p-oldblob['model'].predict(x)))))
            assert olddiff<1e-9;maxreused=max(maxreused,olddiff)
            reused_records.append(dict(fold=row.fold,seed=row.seed,arm=row.arm,predictor=row.predictor,weight=row.synthetic_weight))
        estimators=[('unit',model)] if row.predictor=='process38_level_unit' else [('unit',model.base)]+([] if model.tail is None else [(model.spec['scheme'],model.tail)])
        if row.predictor=='history26_guarded':
            assert model.spec==prior['decisions'][row.fold]['environment_history_26']['guarded']['spec']
            gate=joblib.load(previous.old_predict.OUT/f'fold_{row.fold}'/f'seed_{row.seed}'/'environment_history_26/original_direction/guarded/predictor.joblib')['model'].gate
            assert joblib.hash(model.gate)==joblib.hash(gate)
        for scheme,estimator in estimators:
            weights=np.r_[previous.independent_old.independent_tail_weights(real.PM25.to_numpy(float),scheme),np.full(len(frame),row.synthetic_weight)]
            targets=np.r_[real.PM25.to_numpy(float),frame.PM25.to_numpy(float)]
            maxmean=max(maxmean,close(float(np.average(targets,weights=weights)),float(np.asarray(estimator._baseline_prediction).ravel()[0])))
        for name,value in previous.independent_old.independent_metrics(y,p).items():maxmetric=max(maxmetric,close(value,getattr(row,name)))
        group=bins
        for name in KEYS:group=group[group[name].eq(getattr(row,name))]
        assert len(group)==5
        for i,(lo,hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
            mask=(y>lo)&(y<=hi);error=p[mask]-y[mask];b=group[group.bin_index.eq(i)].iloc[0]
            for name,value in dict(n=int(mask.sum()),rmse=float(np.sqrt(np.mean(error*error))) if mask.any() else None,bias=float(error.mean()) if mask.any() else None).items():maxbin=max(maxbin,close(value,b[name]))
        records.append(dict(zip(KEYS,[getattr(row,k) for k in KEYS]),maximum_prediction_difference=err))
    fits=pd.read_csv(out/'predictor_fit_counts.csv');assert not fits.duplicated(['fold','seed','source_profile','synthetic_weight']).any()
    assert {(r.fold,r.seed,r.source_profile,r.synthetic_weight) for r in fits.itertuples()}=={(r.fold,r.seed,r.source_profile,r.synthetic_weight) for r in available.itertuples()}
    for r in fits.itertuples():assert r.new_regressor_fits==(0 if r.source_profile in REUSED else 3) and r.existing_fits_reused==(r.source_profile in REUSED)
    actual=int(fits.new_regressor_fits.sum());assert actual==complete['new_regressor_fits']
    assert len(available)==complete['available_predictions']
    assert all(sha(p)==h for p,h in {**first_sources,**source_hashes}.items())
    return dict(verified=True,planned_prediction_slots=288,available_models_reloaded=len(records),failed_GAN_slots_preserved=288-len(records),
                concentration_bin_rows=len(bins),new_regressor_fits=actual,new_gate_fits=0,maximum_prediction_difference=maxpred,
                maximum_metric_difference=maxmetric,maximum_bin_difference=maxbin,maximum_fitted_target_mean_difference=maxmean,
                reused_first_predictions_checked=len(reused_records),maximum_reused_first_difference=maxreused,
                maximum_independent_process_feature_difference=difference,original_rolling_arithmetic_used_for_exact_predictions=True,
                source_generator_alias_log_prev_temporal_1_checked=True,frozen_selected_models_reused_exactly=True,
                gate_state_same_as_previous_real_only_fit=True,real_tail_weights_mean_one=True,each_generated_row_weight_constant=True,
                current_or_future_PM_not_in_predictor_inputs=True,source_sha256=source_hashes,records=records)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['train','all'],default='all');args=parser.parse_args()
    assert (OUT/'generator_training_complete.json').exists(),'Generator stage is incomplete.'
    if args.stage=='all':assert (OUT/'experiment_complete.json').exists(),'Predictor stage is incomplete.'
    torch.set_num_threads(4);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    with threadpool_limits(limits=4):
        generator,quality=verify_generators(OUT,device)
        result=dict(verified=True,verified_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),stage=args.stage,
                    generator=generator,no_fit_called=True,no_old_test_scoring=True,exploratory_reused_validation=True,
                    random_seed_spread_not_a_confidence_interval=True,verifier_sha256=sha(Path(__file__)))
        if args.stage=='all':result['prediction']=verify_predictors(OUT,quality)
    file=OUT/('integrity_audit.json' if args.stage=='all' else 'training_integrity_audit.json')
    file.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(dict(verified=True,stage=args.stage,generators=54,prediction_models=None if args.stage=='train' else result['prediction']['available_models_reloaded']),ensure_ascii=False))


if __name__=='__main__':main()
