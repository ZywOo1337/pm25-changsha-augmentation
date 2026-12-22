"""Independent frozen-target, paired-state, generator and predictor verification.

No training or parameter selection changes. --stage train verifies the completed
training-only stage; --stage all also reloads every available saved predictor.
"""
from pathlib import Path
from types import SimpleNamespace
import sys
import argparse
import json
import hashlib
import itertools
from datetime import datetime,timezone,timedelta

import run_experiment as ex  # sklearn before torch.
import full_environment_gan as joint
import gan_checkpoint_control as old_probes
import run_high_concentration_optimization as old_predict
import run_peak_process_optimization as process_runner
import temporal_consistency_training as training
from temporal_consistency_losses import TemporalMomentTargets
import verify_high_concentration_optimization as independent_old
import verify_peak_process_optimization as independent_process
import numpy as np
import pandas as pd
import torch
import joblib
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'tests'))
from test_temporal_consistency_independent import target_oracle,sample_oracle
OUT=ROOT/'outputs/temporal_consistency_gan_20261014'
OLD=ROOT/'outputs/class_consistency_20261013'
PROFILES={'continuation_control':0.,'temporal_0p1':.1,'temporal_1':1.}
FOLDS=independent_old.FOLDS
SEEDS=[42,2026,3407]
GENERATOR_ARMS=['parent_epoch100']+list(PROFILES)
ARMS=GENERATOR_ARMS+['training_selected','bootstrap']
PREDICTORS=['history26_guarded','process38_level_unit']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def close(a,b,tolerance=1e-8):return independent_old.close(a,b,tolerance)


def fold_prefix(name,device):
    dates=pd.to_datetime(pd.read_csv(old_predict.SOURCE,usecols=['Date']).Date.astype(str),format='%Y%m%d')
    end=FOLDS[name][0];n=int(dates.le(end).sum())
    data=pd.read_csv(old_predict.SOURCE,nrows=n,float_precision='round_trip')
    data['date']=pd.to_datetime(data.Date.astype(str),format='%Y%m%d');data=ex.engineer(data)
    assert data.date.max()==pd.Timestamp(end) and data.date.diff().iloc[1:].eq(pd.Timedelta(days=1)).all()
    prefix=OLD/f'fold_{name}';prep=read(prefix/'fold_preprocessing.json')
    inventory=pd.read_csv(prefix/'eligible_training_clusters.csv',float_precision='round_trip')
    ids=inventory.endpoint_id.to_numpy(int);labels=inventory.cluster.to_numpy(int)
    np.testing.assert_array_equal(ids,np.arange(7,n))
    np.testing.assert_array_equal(data.date.iloc[ids].to_numpy(),pd.to_datetime(inventory.date).to_numpy())
    minimum=np.asarray(prep['full_minimum']);span=np.asarray(prep['full_span'])
    np.testing.assert_allclose(data[joint.FULL_NAMES].min().to_numpy(),minimum,atol=1e-12,rtol=0)
    np.testing.assert_allclose(np.maximum(data[joint.FULL_NAMES].max().to_numpy()-minimum,1e-8),span,atol=1e-12,rtol=0)
    normalized=((data[joint.FULL_NAMES].to_numpy()-minimum)/span).astype(np.float32)
    context=np.stack([normalized[i-7:i,:len(joint.PRIMITIVES)] for i in ids])
    config=torch.load(prefix/'seed_42/class_and_moments/checkpoints/epoch_100.pt',map_location='cpu',weights_only=True)['config']
    quotas=np.asarray(read(prefix/'quota_capped_inverse.json')['quotas'],int)
    fold=SimpleNamespace(name=name,folder=OUT/f'fold_{name}',device=device,train=data,train_end=end,ids=ids,labels=labels,
        context=context,real=normalized[ids],minimum=minimum,span=span,cfg=config,
        selected=prep['selection']['selected'],cluster=prep['clustering'],
        centers=pd.read_csv(prefix/'cluster_centers.csv',float_precision='round_trip'),
        mapping=joint.FullEnvironmentalMap(minimum,span,float(data.PM25.max())).to(device))
    return fold,quotas


def calibration_check(fold,quotas):
    targets=TemporalMomentTargets.from_fold(fold,quotas)
    fields=fold.train[['PM25','DI','NO2','RI_proxy']].to_numpy(float)
    values=(fields[fold.ids],fields[fold.ids-1],fields[fold.ids-2,0],fold.labels,quotas,fold.ids)
    oracle=target_oracle(*values[:5])
    mapping={'row_quota_probabilities':'p','global_delta_mean':'dm','global_delta_std':'ds',
             'global_history_mean':'hm','global_history_std':'hs','group_delta_means':'means',
             'group_history_means':'hmeans','group_delta_covariances':'dd',
             'group_delta_history_covariances':'dh','group_masses':'masses','history_standardized':'history'}
    error=0.
    for name,key in mapping.items():
        difference=float(np.max(abs(getattr(targets,name).cpu().numpy()-oracle[key])))
        assert difference<1e-9;error=max(error,difference)
    np.testing.assert_array_equal(targets.history_groups.cpu().numpy(),oracle['groups'])
    return targets,values,error


def private_noise(count,dim,seed,device):
    generator=torch.Generator(device=device);generator.manual_seed(seed)
    return torch.randn(count,dim,generator=generator,device=device)


def raw_from_generator(g,fold,positions,noise):
    assert not g.training
    values=[]
    with torch.no_grad():
        for indices in np.array_split(np.arange(len(positions)),max(1,int(np.ceil(len(positions)/512)))):
            p=positions[indices]
            _,raw=fold.mapping(g(torch.tensor(fold.context[p],device=fold.device),noise[indices],
                                torch.tensor(fold.labels[p],device=fold.device,dtype=torch.long)))
            values.append(raw.cpu().numpy())
    return np.concatenate(values)


def physical_check(frame,fold,quotas):
    raw=frame[joint.FULL_NAMES].to_numpy(float);pm=frame.PM25.to_numpy(float)
    di=frame.DI.to_numpy(float);ri=frame.RI_proxy.to_numpy(float)
    ws=np.hypot(frame.U10.to_numpy(float),frame.V10.to_numpy(float))
    assigned=independent_old.classify_from_archive(frame,fold.name)
    np.testing.assert_array_equal(assigned,frame.assigned_cluster.to_numpy(int))
    counts=np.bincount(frame.requested_cluster.to_numpy(int),minlength=len(quotas))
    quota_complete=bool(np.array_equal(counts,quotas))
    q=dict(n_generated=len(frame),quota_complete=quota_complete,finite=bool(np.isfinite(raw).all()),
           corr_pm_di=float(np.corrcoef(pm,di)[0,1]),corr_pm_ri_proxy=float(np.corrcoef(pm,ri)[0,1]),
           peak_exceedance_rate=float((pm>fold.train.PM25.max()).mean()),generated_peak=float(pm.max()),
           generated_pm_mean=float(pm.mean()),generated_pm_std=float(pm.std()),
           identity_WS_max_abs_error=float(np.max(abs(frame.WS.to_numpy(float)-ws))),
           identity_DI_max_abs_error=float(np.max(abs(di-frame.BLH.to_numpy(float)*ws))),
           identity_RI_max_abs_error=float(np.max(abs(ri-(frame.NO2.to_numpy(float)+frame.MDA8.to_numpy(float))))),
           class_mismatch_rate=float((assigned!=frame.requested_cluster.to_numpy(int)).mean()),
           upper_saturation_rate=float((pm>=fold.train.PM25.max()*.999).mean()),
           domain_passed=bool((frame[['PM25','MDA8','NO2','BLH','SLP','SSR','T2m','TP']].to_numpy(float)>=0).all()
                             and frame.RH.between(0,100).all() and frame.TCC.between(0,1).all()))
    q['passed']=bool(q['quota_complete'] and q['finite'] and q['domain_passed'] and q['corr_pm_di']<=0
        and q['corr_pm_ri_proxy']>=0 and q['peak_exceedance_rate']==0 and q['class_mismatch_rate']==0
        and q['identity_WS_max_abs_error']<=1e-4 and q['identity_DI_max_abs_error']<=.02
        and q['identity_RI_max_abs_error']<=.001 and q['generated_pm_std']>1e-6)
    return q


def independent_selection(audits):
    parent,zero=audits['parent_epoch100'],audits['continuation_control']
    def safe(value):return float(value) if value is not None and np.isfinite(value) else float('inf')
    ps,zs=safe(parent['original_A']['score']),safe(zero['original_A']['score'])
    eligible=[]
    for name in ['temporal_0p1','temporal_1']:
        a=audits[name]
        if a['quality']['passed'] and a['original_A']['qualified'] and a['original_A']['score']<=1.1*min(ps,zs) and \
           a['temporal_A']['loss']<=.95*min(parent['temporal_A']['loss'],zero['temporal_A']['loss']) and \
           a['noise_sensitivity']>=.5*max(parent['noise_sensitivity'],zero['noise_sensitivity']):
            score=.8*a['temporal_A']['loss']/max(parent['temporal_A']['loss'],1e-12)+.2*a['original_A']['score']/max(ps,1e-12)
            eligible.append((score,PROFILES[name],name))
    if eligible:return min(eligible)[2]
    if zero['quality']['passed'] and zero['original_A']['qualified'] and zero['original_A']['score']<=1.1*ps and \
       zero['temporal_A']['loss']<=.95*parent['temporal_A']['loss'] and zero['noise_sensitivity']>=.5*parent['noise_sensitivity']:
        return 'continuation_control'
    return 'parent_epoch100'


def verify_train(out,device):
    complete=read(out/'generator_training_complete.json');assert complete['completed'] and complete['new_weight_warm_starts']==27
    protocol=read(out/'protocol_before_training.json')['protocol'];frozen=read(out/'generator_selection_frozen.json')
    assert protocol['profiles']==PROFILES and protocol['additional_adversarial_epochs']==20
    assert frozen['A_selects'] and frozen['B_audit_only'] and frozen['no_downstream_metrics_loaded']
    assert frozen['protocol_sha256']==sha(out/'protocol_before_training.json')
    decisions={(r['fold'],r['seed']):r for r in frozen['decisions']};assert len(decisions)==9
    source=dict(read(out/'training_source_integrity.json')['sha256'])
    assert all(sha(p)==h for p,h in source.items())
    code=read(out/'runtime_code_sha256_train.json')
    for name,digest in code.items():assert sha(ROOT/name)==digest==sha(out/'code_snapshot'/name)
    smoke=read(out/'diagnostics/independent_temporal_loss_smoke.json');assert smoke['passed'] and smoke['tests_run']==9
    assert smoke['loss_module_sha256']==sha(ROOT/'temporal_consistency_losses.py')
    reference_path=out/'diagnostics/independent_generator_selection_audit.json'
    reference=read(reference_path);assert reference['verified']
    reference_sha=sha(reference_path)
    assert reference_sha=='5af628977318e9bfbbf210d898a37284ab0e55c78c1a684f6ad4a93e7a4ec91a'
    records=[];quality={};inventory_groups={};maximum_target=maximum_time=maximum_probe=maximum_noise=maximum_log=0.
    for name in FOLDS:
        fold,quotas=fold_prefix(name,device);target,values,target_difference=calibration_check(fold,quotas)
        maximum_target=max(maximum_target,target_difference)
        for seed in SEEDS:
            base=out/f'fold_{name}'/f'seed_{seed}';audits={}
            parent_path=OLD/f'fold_{name}'/f'seed_{seed}'/'class_and_moments/checkpoints/epoch_100.pt'
            parent=torch.load(parent_path,map_location=device,weights_only=True);inventory_groups[(name,seed)]=[]
            for arm in GENERATOR_ARMS:
                folder=base/arm;saved_audit=read(folder/'generative_audit.json');audits[arm]=saved_audit
                checkpoint=parent_path if arm=='parent_epoch100' else folder/'checkpoint.pt'
                saved=torch.load(checkpoint,map_location=device,weights_only=True)
                assert saved['epoch']==(100 if arm=='parent_epoch100' else 120) and saved['config']==parent['config']
                assert saved_audit['checkpoint_sha256']==sha(checkpoint)
                if arm!='parent_epoch100':
                    inv=read(folder/'warm_start_inventory.json');done=read(folder/'training_complete.json')
                    assert done['completed'] and done['additional_epochs']==20 and done['no_extra_warmup'] and not done['exact_continuation']
                    assert not done['probes_used_for_selection'] and done['frozen_buffers_unchanged']
                    assert inv['parent_sha256']==sha(parent_path) and inv['temporal_weight']==PROFILES[arm]
                    assert inv['reset_seed']==seed+26011 and inv['config']==parent['config']
                    for key,parent_key in [('generator','generator'),('critic','critic'),('mapping','mapping'),
                                           ('class_targets','class_objective_targets'),('within_targets','within_objective_targets')]:
                        assert inv['initial_state_sha256'][key]==training._state_hash(parent[parent_key])
                    assert inv['initial_state_sha256']['temporal_targets']==training._state_hash(target.state_dict())
                    for key,array in [('context_sha256',fold.context),('real_sha256',fold.real),('endpoint_ids_sha256',fold.ids),('labels_sha256',fold.labels)]:
                        assert inv[key]==training._array_hash(array)
                    for key,parent_key in [('mapping','mapping'),('class_targets','class_objective_targets'),('within_targets','within_objective_targets')]:
                        assert training._state_hash(saved[parent_key])==training._state_hash(parent[parent_key])
                    assert training._state_hash(saved['temporal_objective_targets'])==training._state_hash(target.state_dict())
                    steps=20*int(np.ceil(len(fold.ids)/parent['config']['batch_size']))
                    for key,multiplier in [('optimizer_generator',1),('optimizer_critic',parent['config']['critic_steps'])]:
                        assert saved[key]['state']
                        assert all(float(s['step'])==steps*multiplier for s in saved[key]['state'].values())
                    logs=pd.read_csv(folder/'training_losses.csv',float_precision='round_trip')
                    np.testing.assert_array_equal(logs.epoch,np.arange(101,121));assert len(logs)==20 and np.isfinite(logs.select_dtypes('number')).all().all()
                    expected=logs.adversarial+2*logs.reconstruction+5*logs.moments+parent['config']['peak_weight']*logs.peak+ \
                        .2*(logs.diffusion+logs.chemistry)+100*logs.class_consistency+.1*logs.within_class_moments+PROFILES[arm]*logs.temporal_consistency
                    log_difference=float(np.max(abs(expected-logs.generator_total)));assert log_difference<1e-3
                    assert np.max(abs(logs.temporal_consistency-(logs.temporal_mean+.5*logs.temporal_delta_cov+.5*logs.temporal_history_cov)))<1e-8
                    maximum_log=max(maximum_log,log_difference);inventory_groups[(name,seed)].append(inv)
                g=joint.BoundedGenerator(len(joint.PRIMITIVES),saved['config'],saved['generator']['class_means'].cpu().numpy()).to(device)
                g.load_state_dict(saved['generator'],strict=True);g.eval()
                for k,v in saved['mapping'].items():torch.testing.assert_close(v,fold.mapping.state_dict()[k],atol=0,rtol=0)
                positions=np.arange(len(fold.ids));probability=target.row_quota_probabilities.cpu().numpy()
                for bank,offset in [('A',40001),('B',50001)]:
                    raw=raw_from_generator(g,fold,positions,private_noise(len(positions),fold.cfg['noise_dim'],seed+offset,device))
                    expected=sample_oracle(raw,positions,values,row_weights=probability)
                    for key in ['loss','mean','delta_cov','history_cov']:
                        maximum_time=max(maximum_time,close(float(expected[key]),saved_audit[f'temporal_{bank}'][key],1e-7))
                    np.testing.assert_allclose(expected['weights'],saved_audit[f'temporal_{bank}']['group_weights'],atol=1e-12,rtol=0)
                rng=np.random.default_rng(seed+99001);sampled=rng.choice(positions,size=128,replace=True,p=probability)
                repeat=np.repeat(sampled,16);noise=private_noise(len(repeat),fold.cfg['noise_dim'],seed+99002,device)
                raw=raw_from_generator(g,fold,repeat,noise).reshape(128,16,len(joint.FULL_NAMES))
                sd=raw.std(axis=1,ddof=0).mean(axis=0);weights=np.r_[.5,np.full(len(joint.FULL_NAMES)-1,.5/(len(joint.FULL_NAMES)-1))]
                sensitivity=float((sd/fold.span)@weights)
                maximum_noise=max(maximum_noise,close(sensitivity,saved_audit['noise_sensitivity'],1e-9))
                for bank in ['A','B']:
                    result=old_probes.TrainingProbe(fold,quotas,seed,bank).evaluate(g,saved['epoch'])
                    saved_probe=saved_audit['original_'+bank]
                    assert result['qualified']==saved_probe['qualified']
                    for key in ['score','reconstruction','moments','corr_pm_di','corr_pm_ri_proxy']:
                        if key in result:maximum_probe=max(maximum_probe,close(result[key],saved_probe[key],1e-7))
                frame=pd.read_csv(folder/'synthetic.csv',float_precision='round_trip');frame[joint.FULL_NAMES]=frame[joint.FULL_NAMES].astype(np.float32)
                if len(frame):
                    q=physical_check(frame,fold,quotas)
                    for key,value in q.items():
                        if isinstance(value,bool):assert value==saved_audit['quality'][key]
                        else:close(value,saved_audit['quality'][key])
                else:q=dict(passed=False,n_generated=0)
                assert q['passed']==read(folder/'quality.json')['passed'];quality[(name,seed,arm)]=q
                ids=frame.context_id.to_numpy(int)
                assert not len(ids) or (ids.min()>=7 and fold.train.date.iloc[ids].le(FOLDS[name][0]).all())
                if arm=='parent_epoch100':
                    source_path=OLD/f'fold_{name}'/f'seed_{seed}'/'class_and_moments/final/synthetic.csv';source[str(source_path)]=sha(source_path)
                    original=pd.read_csv(source_path,float_precision='round_trip');original[joint.FULL_NAMES]=original[joint.FULL_NAMES].astype(np.float32)
                    np.testing.assert_array_equal(frame.to_numpy(),original.to_numpy())
                records.append(dict(fold=name,seed=seed,arm=arm,original_gate_passed=bool(q['passed']),n_generated=len(frame),
                    time_A_loss=saved_audit['temporal_A']['loss'],time_B_loss=saved_audit['temporal_B']['loss'],
                    noise_sensitivity=sensitivity,checkpoint_sha256=sha(checkpoint)))
                del g,saved
            initial=inventory_groups[(name,seed)]
            assert len(initial)==3
            for key in ['initial_state_sha256','initial_cpu_rng_sha256','initial_cuda_rng_sha256','sampling_sha256','context_sha256','real_sha256']:
                assert all(v[key]==initial[0][key] for v in initial)
            selected=independent_selection(audits);decision=decisions[(name,seed)]
            assert decision['selected']==selected and decision['selected_audit_sha256']==sha(base/selected/'generative_audit.json')
            assert decision['selected_synthetic_sha256']==sha(base/selected/'synthetic.csv') and quality[(name,seed,selected)]['passed']
        print(f'verified generators {name}: 12 checkpoints/audits',flush=True)
    assert len(records)==36 and all(sha(p)==h for p,h in source.items())
    return dict(verified=True,generator_checkpoints_checked=36,actual_new_GAN_warm_starts=27,
        continuation_control_fits=9,temporal_term_fits=18,epochs_per_fit=20,independent_choices_checked=9,
        maximum_target_difference=maximum_target,maximum_census_difference=maximum_time,maximum_old_probe_difference=maximum_probe,
        maximum_noise_difference=maximum_noise,maximum_logged_objective_rounding_difference=maximum_log,
        paired_initial_states_and_CPU_CUDA_RNG_equal=True,frozen_buffers_unchanged=True,
        source_sha256=source,source_files_unchanged=True,train_code_sha256=code,records=records,
        separate_generator_selection_audit=dict(path=str(reference_path),sha256=reference_sha,verified=True),
        no_fit_called=True,no_validation_targets_loaded_in_generator_audit=True,no_old_test_scoring=True),quality


def verify_predictors(out,quality,train_audit):
    complete=read(out/'experiment_complete.json');assert complete['completed'] and complete['prediction_rows']==216
    rows=pd.read_csv(out/'validation_metrics.csv',float_precision='round_trip');bins=pd.read_csv(out/'concentration_bin_metrics.csv',float_precision='round_trip')
    keys=['fold','seed','arm','predictor','synthetic_weight'];assert len(rows)==216 and not rows.duplicated(keys).any()
    expected=set(itertools.product(FOLDS,SEEDS,ARMS,PREDICTORS,[.25,1.]));assert set(rows[keys].itertuples(index=False,name=None))==expected
    available=rows[rows.prediction_available.eq(True)];assert len(bins)==5*len(available)
    frozen=read(out/'generator_selection_frozen.json');choices={(r['fold'],r['seed']):r['selected'] for r in frozen['decisions']}
    events=[json.loads(s) for s in (out/'progress.jsonl').read_text(encoding='utf-8').splitlines() if s]
    starts=[pd.Timestamp(e['time']) for e in events if e['event']=='predictor_arm_complete']
    assert starts and pd.Timestamp(frozen['timestamp'])<min(starts)
    data,_=independent_old.check_data_and_history();process=independent_process.direct_process(data.iloc[7:],data,np.arange(7,len(data)))
    for name in independent_process.PROCESS:data.loc[7:,name]=process[name].to_numpy(float)
    # Check independent slice mathematics, then reproduce the exact floating
    # arithmetic that built the saved trees' inputs. Rolling and slice sums can
    # differ by 1e-14 at a learned threshold despite mathematical equivalence.
    canonical=process_runner.load_data()
    assert len(canonical)==len(data) and canonical.date.max()==pd.Timestamp('2023-08-31')
    np.testing.assert_array_equal(canonical.date.to_numpy(),data.date.to_numpy())
    np.testing.assert_array_equal(canonical.PM25.to_numpy(),data.PM25.to_numpy())
    process_oracle_difference=float(np.max(abs(canonical.iloc[7:][independent_process.NAMES].to_numpy(float)-
                                               data.iloc[7:][independent_process.NAMES].to_numpy(float))))
    assert process_oracle_difference<1e-10
    data=canonical
    prior=read(old_predict.OUT/'inner_selection_frozen.json');sources={};cache={};records=[];prediction_cache={};gate_hashes={}
    maxpred=maxmetric=maxbin=maxmean=maxprior=0.;prior_records=[]
    for stage in ['train','predict']:
        snapshot=read(out/f'runtime_code_sha256_{stage}.json')
        for filename,digest in snapshot.items():assert sha(ROOT/filename)==digest==sha(out/'code_snapshot'/filename)
    for row in rows.itertuples(index=False):
        chosen=choices[(row.fold,row.seed)] if row.arm=='training_selected' else row.arm
        assert row.source_profile==chosen
        passed=None if chosen=='bootstrap' else quality[(row.fold,row.seed,chosen)]['passed']
        assert independent_old.flag(row.original_gate_passed)==passed
        if not row.prediction_available:
            assert passed is False
            metric_names=list(independent_old.independent_metrics(np.array([20.,100.]),np.array([21.,101.])))
            assert all(pd.isna(getattr(row,k)) for k in metric_names)
            assert not ((bins.fold.eq(row.fold))&(bins.seed.eq(row.seed))&(bins.arm.eq(row.arm))&
                        (bins.predictor.eq(row.predictor))&(bins.synthetic_weight.eq(row.synthetic_weight))).any()
            continue
        assert passed is not False
        end,val_end,_=FOLDS[row.fold];ids=pd.read_csv(OLD/f'fold_{row.fold}'/'eligible_training_clusters.csv').endpoint_id.to_numpy(int)
        real=data.iloc[ids];val=data[data.date.gt(end)&data.date.le(val_end)];y=val.PM25.to_numpy(float)
        key=(row.fold,row.seed,chosen)
        if key not in cache:
            if chosen=='bootstrap':frame,_,_=independent_old.generation_for_audit(data,row.fold,row.seed,'bootstrap',sources)
            else:
                path=out/f'fold_{row.fold}'/f'seed_{row.seed}'/chosen/'synthetic.csv';sources[str(path)]=sha(path)
                frame=pd.read_csv(path,float_precision='round_trip');frame[joint.FULL_NAMES]=frame[joint.FULL_NAMES].astype(np.float32)
                contexts=frame.context_id.to_numpy(int)
                assert data.date.iloc[contexts].le(end).all()
                for name in independent_old.HISTORY:frame[name]=data[name].iloc[contexts].to_numpy(float)
            frame=independent_process.direct_process(frame,data,frame.context_id.to_numpy(int));cache[key]=frame
        frame=cache[key]
        names=independent_old.FEATURES['environment_history_26'] if row.predictor=='history26_guarded' else independent_process.NAMES
        folder=out/f'fold_{row.fold}'/f'seed_{row.seed}'/'predictors'/row.arm/f'weight_{row.synthetic_weight:g}'/row.predictor
        sources[str(folder/'predictor.joblib')]=sha(folder/'predictor.joblib')
        sources[str(folder/'predictions.csv')]=sha(folder/'predictions.csv')
        blob=joblib.load(folder/'predictor.joblib');model=blob['model'];saved=pd.read_csv(folder/'predictions.csv',float_precision='round_trip')
        assert blob['feature_names']==names and blob['source_generator']==chosen and blob['synthetic_weight']==row.synthetic_weight
        assert blob['real_only_gate_reused'] and blob['history_cutoff']=='t-1' and blob['same_day']
        assert row.n_train==len(real) and row.n_generated==len(frame)
        np.testing.assert_array_equal(pd.to_datetime(saved.date).to_numpy(),val.date.to_numpy());np.testing.assert_array_equal(saved.observed_pm25,y)
        x=val[names].to_numpy(float);p=model.predict(x);difference=float(np.max(abs(p-saved.predicted_pm25.to_numpy())))
        assert difference<1e-8,(row.fold,row.seed,row.arm,row.predictor,row.synthetic_weight,difference)
        maxpred=max(maxpred,difference)
        duplicate_key=(row.fold,row.seed,chosen,row.predictor,row.synthetic_weight)
        if duplicate_key in prediction_cache:np.testing.assert_array_equal(p,prediction_cache[duplicate_key])
        else:prediction_cache[duplicate_key]=p.copy()
        estimators=[('unit',model)] if row.predictor=='process38_level_unit' else [('unit',model.base)]+([] if model.tail is None else [(model.spec['scheme'],model.tail)])
        if row.predictor=='history26_guarded':
            spec=prior['decisions'][row.fold]['environment_history_26']['guarded']['spec'];assert model.spec==spec
            oldpath=old_predict.OUT/f'fold_{row.fold}'/f'seed_{row.seed}'/'environment_history_26/original_direction/guarded/predictor.joblib'
            sources[str(oldpath)]=sha(oldpath);old=joblib.load(oldpath)['model']
            if model.gate is not None:
                np.testing.assert_array_equal(model.gate.predict_proba(x),old.gate.predict_proba(x))
                assert joblib.hash(model.gate)==joblib.hash(old.gate)
                gate_key=(row.fold,row.seed)
                if gate_key in gate_hashes:assert gate_hashes[gate_key]==joblib.hash(model.gate)
                else:gate_hashes[gate_key]=joblib.hash(model.gate)
            else:assert old.gate is None
        if row.arm=='parent_epoch100' and row.synthetic_weight==.25:
            previous_path=(old_predict.OUT/f'fold_{row.fold}'/f'seed_{row.seed}'/'environment_history_26/original_direction/guarded') if row.predictor=='history26_guarded' else \
                (independent_process.OUT/f'fold_{row.fold}'/f'seed_{row.seed}'/'original_direction/process38_level_ablation')
            sources[str(previous_path/'predictor.joblib')]=sha(previous_path/'predictor.joblib')
            sources[str(previous_path/'predictions.csv')]=sha(previous_path/'predictions.csv')
            previous_model=joblib.load(previous_path/'predictor.joblib')['model']
            prior_predictions=previous_model.predict(x)
            prior_saved=pd.read_csv(previous_path/'predictions.csv',float_precision='round_trip')
            np.testing.assert_array_equal(pd.to_datetime(prior_saved.date).to_numpy(),val.date.to_numpy())
            prior_difference=max(float(np.max(abs(p-prior_predictions))),float(np.max(abs(p-prior_saved.predicted_pm25))))
            assert prior_difference<1e-9;maxprior=max(maxprior,prior_difference)
            prior_records.append(dict(fold=row.fold,seed=row.seed,predictor=row.predictor,maximum_difference=prior_difference))
        for scheme,estimator in estimators:
            weights=np.r_[independent_old.independent_tail_weights(real.PM25.to_numpy(float),scheme),np.full(len(frame),row.synthetic_weight)]
            targets=np.r_[real.PM25.to_numpy(float),frame.PM25.to_numpy(float)]
            mean=close(float(np.average(targets,weights=weights)),float(np.asarray(estimator._baseline_prediction).ravel()[0]));maxmean=max(maxmean,mean)
        metrics=independent_old.independent_metrics(y,p)
        for name,value in metrics.items():maxmetric=max(maxmetric,close(value,getattr(row,name)))
        group=bins
        for name in keys:group=group[group[name].eq(getattr(row,name))]
        assert len(group)==5
        for bi,(lo,hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
            mask=(y>lo)&(y<=hi);e=p[mask]-y[mask];b=group[group.bin_index.eq(bi)].iloc[0]
            for name,value in dict(n=int(mask.sum()),rmse=float(np.sqrt(np.mean(e*e))) if mask.any() else None,bias=float(e.mean()) if mask.any() else None).items():maxbin=max(maxbin,close(value,b[name]))
        records.append(dict(zip(keys,[getattr(row,k) for k in keys]),maximum_prediction_difference=difference))
    fits=pd.read_csv(out/'predictor_fit_counts.csv');assert fits.gate_fits.eq(0).all() and fits.gate_real_only_reused.all()
    assert not fits.duplicated(['fold','seed','source_profile','synthetic_weight']).any()
    fitted_keys={(r.fold,r.seed,r.source_profile,r.synthetic_weight) for r in fits.itertuples(index=False)}
    assert fitted_keys=={(r.fold,r.seed,r.source_profile,r.synthetic_weight) for r in available.itertuples(index=False)}
    for r in fits.itertuples(index=False):
        spec=prior['decisions'][r.fold]['environment_history_26']['guarded']['spec']
        assert r.actual_new_regressor_fits==(2 if spec['scheme']=='unit' else 3)
    assert int(fits.actual_new_regressor_fits.sum())==complete['actual_new_regressor_fits']
    assert len(available)==complete['prediction_available'] and all(sha(p)==h for p,h in sources.items())
    return dict(verified=True,prediction_rows=216,available_models_reloaded=len(records),failed_GAN_prediction_slots_preserved=216-len(records),
        concentration_bin_rows=len(bins),actual_new_regressor_fits=int(fits.actual_new_regressor_fits.sum()),new_gate_fits=0,
        maximum_prediction_difference=maxpred,maximum_metric_difference=maxmetric,maximum_bin_difference=maxbin,
        maximum_fitted_target_mean_difference=maxmean,saved_model_records=records,source_sha256=sources,
        parent_weight_0p25_previous_predictions_reproduced=len(prior_records),maximum_previous_result_difference=maxprior,
        previous_result_records=prior_records,training_selected_arms_exactly_reuse_frozen_source_models=True,
        same_real_only_gate_state_for_each_fold_seed=True,real_tail_weights_normalized_to_mean_one=True,
        generated_each_row_weight_is_requested_constant=True,
        maximum_independent_process_feature_difference=process_oracle_difference,
        saved_prediction_reproduction_uses_original_rolling_arithmetic=True,
        history_input_ends_at_t_minus_1=True,current_or_future_PM_not_in_input=True,no_old_test_scoring=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=OUT);parser.add_argument('--stage',choices=['train','all'],default='all');args=parser.parse_args()
    torch.set_num_threads(4);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    with threadpool_limits(limits=4):
        train_audit,quality=verify_train(args.output,device)
        audit=dict(verified=True,verified_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
            stage=args.stage,training=train_audit,no_fit_called=True,no_old_test_scoring=True,
            exploratory_reused_validation=True,noise_banks_not_unseen_data_splits=True,
            random_seed_spread_is_not_confidence_interval=True,verifier_sha256=sha(Path(__file__)))
        if args.stage=='all':audit['prediction']=verify_predictors(args.output,quality,train_audit)
    encoded=json.dumps(audit,ensure_ascii=False,indent=2,allow_nan=False)
    path=args.output/('integrity_audit.json' if args.stage=='all' else 'training_integrity_audit.json');path.write_text(encoded,encoding='utf-8')
    print(json.dumps(dict(verified=True,stage=args.stage,generators=36,models=None if args.stage=='train' else audit['prediction']['available_models_reloaded']),ensure_ascii=False))


if __name__=='__main__':main()
