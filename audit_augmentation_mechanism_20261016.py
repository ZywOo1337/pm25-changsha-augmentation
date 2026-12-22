"""Independent zero-fit audit for a fixed HGB R/B/G/G+S mechanism comparison.

The runner and generator construction helpers will not supply the sole audit
evidence. A complete audit is enabled only after the frozen output schema and
experiment completion are available. This module never trains an estimator.
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
import audit_peak_rise_process_20261016 as A
import torch

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/augmentation_mechanism_20261016'
GEN_SOURCE=ROOT/'outputs/capped_recon2_physics_20261013'
REFERENCE=ROOT/'outputs/full_environment_gan_20261013'
FOLDS={'main':('2022-02-28','2023-08-31'),
       'historical_2020':('2020-02-29','2021-02-28'),
       'historical_2021':('2021-02-28','2022-02-28')}
SEEDS=(42,2026,3407);ARMS=('R','B','G','G_S')
NAMES=list(A.core.FULL[1:]);FULL=list(A.core.FULL)
assert len(NAMES)==20 and 'PM25' not in NAMES
SOURCES={};A.SOURCES=SOURCES;A.core.SOURCES=SOURCES;A.process.SOURCES=SOURCES
track=A.track;js=A.js;csv=A.csv;load=A.load;npz=A.npz;same=A.same
BANK_CHECKS=[];FIT_CHECKS=[];PRED_CHECKS=[];PAIR_CHECKS=[]


def forbidden_fit(*args,**kwargs):
    raise AssertionError('Independent audit must never fit an estimator')


def independently_select_banks(records):
    """Audit the algorithmic first-pass rule, never rank by predictions."""
    frame=pd.DataFrame(records).sort_values('bank',kind='stable')
    assert 1<=len(frame)<=20 and frame.bank.tolist()==list(range(len(frame))) and frame.bank.is_unique
    complete=frame['basic_passed'].to_numpy(bool)
    process=frame['process_passed'].to_numpy(bool)
    assert not (process&~complete).any()
    first=lambda mask:int(frame.bank.iloc[np.flatnonzero(mask)[0]]) if np.any(mask) else None
    g,s=first(complete),first(process)
    assert s is None or (g is not None and s>=g)
    assert len(frame)==20 if s is None else len(frame)==s+1
    return dict(G=g,G_plus_S=s)


def independently_mse_model(model,x,y,weight,seed):
    """Direct state equations; no fitting runner or new loss implementation."""
    assert type(model) is HistGradientBoostingRegressor
    params=dict(loss='squared_error',quantile=None,max_iter=200,learning_rate=.05,
        max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=1.,
        early_stopping=False,random_state=seed)
    for key,value in params.items():assert model.get_params()[key]==value,(key,value,model.get_params()[key])
    assert x.ndim==2 and x.shape[1]==20 and len(x)==len(y)==len(weight)
    assert np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(weight).all() and (weight>0).all()
    assert model.n_features_in_==20 and model.n_iter_==len(model._predictors)==200
    assert not model.warm_start and not model.do_early_stopping_
    initial=same(model._baseline_prediction.ravel()[0],np.average(y,weights=weight),1e-10)
    bins=A.check_bins(model,x)
    leaves,count=A.core.check_first_five_newton_steps(model,x,y,weight,'regressor')
    minimum=[];maximum=[]
    for stage in model._predictors:
        assert len(stage)==1
        nodes=stage[0].nodes;sizes=nodes['count'][nodes['is_leaf'].astype(bool)]
        assert len(sizes)<=15 and (sizes>=20).all() and sizes.sum()==len(x)
        minimum.append(int(sizes.min()));maximum.append(len(sizes))
    return dict(weighted_baseline_abs_error=initial,all20_bin_threshold_max_abs_error=bins,
        first5_Newton_leaf_max_abs_error=leaves,first5_verified_leaves=count,
        actual_minimum_leaf_rows=min(minimum),actual_maximum_leaves_per_tree=max(maximum))


def smoke():
    # Includes a failed bank0, a complete sign-failed bank and a later passed
    # bank. Selection must keep G available while S independently can fail.
    records=[dict(bank=i,basic_passed=i in (1,2,5),process_passed=i==5) for i in range(20)]
    assert independently_select_banks(records[:6])==dict(G=1,G_plus_S=5)
    for row in records:row['process_passed']=False
    assert independently_select_banks(records)==dict(G=1,G_plus_S=None)
    for row in records:row['basic_passed']=False
    assert independently_select_banks(records)==dict(G=None,G_plus_S=None)
    return dict(verified=True,new_fits=0,GAN_forward_calls=0,new_outer_values_read=False,
        environment20_names=NAMES,first_complete_and_first_process_bank_rules_verified=True,
        independent_G_and_S_failure_states_preserved=True)


def bytes_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def optional_int(value):
    return None if value is None or pd.isna(value) else int(value)


def checkpoint_path(fold,seed):
    return GEN_SOURCE/f'fold_{fold}/seed_{seed}/capped_inverse/recon_2/physics_0/checkpoints/epoch_100.pt'


def independently_basic(quality,quota_exact):
    return bool(quota_exact and quality['quota_complete'] and quality['finite'] and quality['domain_passed']
        and quality['peak_exceedance_rate']==0 and quality['class_mismatch_rate']==0
        and quality['identity_WS_max_abs_error']<=1e-4 and quality['identity_DI_max_abs_error']<=.02
        and quality['identity_RI_max_abs_error']<=.001 and quality['generated_pm_std']>1e-6)


def frame_from_npz(values):
    assert values['full_names'].tolist()==FULL and values['full_values'].dtype==np.float32
    frame=pd.DataFrame(values['full_values'],columns=FULL)
    for key in ('context_id','requested_cluster','assigned_cluster'):
        assert values[key].dtype==np.int64 and len(values[key])==len(frame)
        frame[key]=values[key]
    return frame


def check_raw_bank(folder,fold_name,seed,bank,train,ids,labels,quotas,prep,centers,cfg):
    raw=npz(folder/'raw_candidates_float32.npz')
    expected_keys={'full_names','full_values','candidate_id','context_id','requested_cluster','assigned_cluster',
        'round_index','finite','common_acceptance_mask','selected_for_bank'}
    assert set(raw)==expected_keys and raw['full_names'].tolist()==FULL
    values=raw['full_values'];assert values.dtype==np.float32 and values.ndim==2 and values.shape[1]==21
    n=len(values);same(raw['candidate_id'],np.arange(n,dtype=np.int64))
    assert all(len(raw[k])==n for k in expected_keys-{'full_names'})
    requested=raw['requested_cluster'];assert (requested[:-1]<=requested[1:]).all()
    assert set(np.unique(requested))==set(np.flatnonzero(quotas))
    finite=np.isfinite(values).all(axis=1);same(raw['finite'],finite)
    inferred=np.full(n,-1,dtype=np.int64)
    if finite.any():
        inferred[finite]=A.core.classify(pd.DataFrame(values[finite],columns=FULL),
            prep['selection']['selected'],centers,prep['clustering'])
    same(raw['assigned_cluster'],inferred)
    acceptance=(inferred==requested)&finite&(values[:,0].astype(float)<=float(train.PM25.max()))
    same(raw['common_acceptance_mask'],acceptance)
    selected=np.zeros(n,bool);rows=[];offset=0
    rng=np.random.default_rng(seed+1000003*bank+811)
    for cluster,quota in enumerate(quotas):
        if quota==0:continue
        eligible=np.flatnonzero(labels==cluster);assert len(eligible)>0
        positions=np.flatnonzero(requested==cluster)
        assert positions[0]==offset and positions[-1]+1==offset+len(positions)
        accepted=attempted=nonfinite=0;rounds=[]
        for round_index in range(int(cfg['generation_max_rounds'])):
            if accepted>=quota:break
            size=min(1024,max(128,(int(quota)-accepted)*3))
            block=np.arange(offset,offset+size)
            assert block[-1]<=positions[-1]
            same(raw['round_index'][block],np.full(size,round_index))
            chosen=rng.choice(eligible,size=size,replace=True)
            same(raw['context_id'][block],ids[chosen])
            good=block[acceptance[block]][:int(quota)-accepted]
            selected[good]=True;accepted+=len(good);attempted+=size
            nonfinite+=int((~finite[block]).sum());offset+=size;rounds.append(round_index)
        assert offset==positions[-1]+1
        assert accepted==quota or len(rounds)==int(cfg['generation_max_rounds'])
        rows.append(dict(cluster=cluster,requested=int(quota),accepted=accepted,attempted=attempted,
            nonfinite_candidates=nonfinite))
    assert offset==n;same(raw['selected_for_bank'],selected)
    completion=csv(folder/'quota_completion.csv')
    assert set(completion)=={'cluster','requested','accepted','attempted','nonfinite_candidates'}
    expected=pd.DataFrame(rows);assert len(completion)==len(expected)
    for key in expected:same(completion[key],expected[key])
    chosen=np.flatnonzero(selected)
    bank_values=npz(folder/'synthetic_float32.npz');frame=frame_from_npz(bank_values)
    np.testing.assert_array_equal(frame[FULL].to_numpy(np.float32),values[chosen])
    for key in ('context_id','requested_cluster','assigned_cluster'):same(frame[key],raw[key][chosen])
    stored=csv(folder/'synthetic.csv')
    for key in FULL:same(stored[key].to_numpy(np.float32),frame[key].to_numpy(np.float32))
    for key in ('context_id','requested_cluster','assigned_cluster'):same(stored[key],frame[key])
    assert train.date.iloc[frame.context_id.to_numpy(int)].le(FOLDS[fold_name][0]).all()
    quality=A.core.physical_quality(frame,train,int(quotas.sum()))
    saved=js(folder/'quality.json');A.core.check_numbers(quality,saved)
    counts=np.bincount(frame.requested_cluster.to_numpy(int),minlength=len(quotas))
    quota_exact=np.array_equal(counts,quotas);basic=independently_basic(quality,quota_exact)
    assert saved['bank']==bank and saved['generation_seed']==seed+1000003*bank
    assert saved['actual_torch_numpy_seed']==seed+1000003*bank+811
    assert saved['basic_qualified']==basic and saved['quota_distribution_exact']==quota_exact
    assert saved['attempted_candidates']==n==int(completion.attempted.sum())
    assert quality['passed']==bool(basic and quality['corr_pm_di']<=0 and quality['corr_pm_ri_proxy']>=0)
    BANK_CHECKS.append(dict(fold=fold_name,seed=seed,bank=bank,raw_candidates=n,n_selected=len(frame),
        all_raw_AP_reclassified=True,all_context_RNG_round_sizes_masks_and_first_quota_choices_exact=True,
        independent_basic_and_two_global_signs_exact=True,basic_passed=basic,process_passed=quality['passed']))
    return frame,quality,completion


def check_pair(folder,fold_name,seed,train,ids,labels,quotas,prep,centers):
    checkpoint=checkpoint_path(fold_name,seed);saved=torch.load(track(checkpoint),map_location='cpu',weights_only=True)
    cfg=saved['config']
    assert saved['epoch']==100 and saved['primitive_names']==A.core.PRIMITIVES
    assert cfg['physics_weight']==0 and cfg['reconstruction_weight']==2 and cfg['moment_weight']==5
    assert cfg['pretrain_epochs']==20 and cfg['epochs']==80 and cfg['window']==7 and cfg['noise_dim']==8
    assert cfg.get('class_consistency_weight',0)==cfg.get('within_class_weight',0)==0
    same(cfg['gan_class_probabilities'],quotas/quotas.sum())
    minimum=train[FULL].min().to_numpy(float);span=np.maximum(train[FULL].max().to_numpy(float)-minimum,1e-8)
    same(prep['full_minimum'],minimum);same(prep['full_span'],span)
    same(saved['mapping']['full_minimum'].numpy(),minimum.astype(np.float32))
    same(saved['mapping']['full_span'].numpy(),span.astype(np.float32))
    receipt=js(folder/'generation_pair_complete.json')
    assert receipt['completed'] and receipt['fold']==fold_name and receipt['seed']==seed
    assert receipt['new_generator_fits']==receipt['validation_rows_read_by_module']==0 and receipt['max_banks']==20
    assert Path(receipt['source_checkpoint']).resolve()==checkpoint.resolve()
    assert receipt['source_checkpoint_sha256']==A.core.sha(checkpoint)
    for path,digest in receipt['source_hashes'].items():assert A.core.sha(track(path))==digest
    n=int(receipt['banks_attempted']);assert 1<=n<=20
    folders=sorted(folder.glob('bank_[0-9][0-9]'));assert [p.name for p in folders]==[f'bank_{i:02d}' for i in range(n)]
    frames={};records=[];quality_table=csv(folder/'bank_quality.csv');completion_table=csv(folder/'bank_completion.csv')
    for bank in range(n):
        frame,quality,completion=check_raw_bank(folder/f'bank_{bank:02d}',fold_name,seed,bank,
            train,ids,labels,quotas,prep,centers,cfg)
        frames[bank]=frame
        basic=BANK_CHECKS[-1]['basic_passed'];records.append(dict(bank=bank,basic_passed=basic,process_passed=quality['passed']))
        qrow=quality_table[quality_table.bank.eq(bank)];assert len(qrow)==1
        A.core.check_numbers(quality,qrow.iloc[0])
        crow=completion_table[completion_table.bank.eq(bank)];assert len(crow)==len(completion)
        for key in completion:same(crow[key],completion[key])
        assert crow.generation_seed.eq(seed+1000003*bank).all()
    choices=independently_select_banks(records)
    g,s=choices['G'],choices['G_plus_S']
    assert receipt['G_bank']==g and receipt['G_S_bank']==s
    assert receipt['G_available']==(g is not None) and receipt['G_S_available']==(s is not None)
    assert receipt['arms_identical']==(g is not None and g==s)
    old=checkpoint.parent.parent/'final/synthetic.csv';source=csv(old)
    for key in FULL:same(source[key].to_numpy(np.float32),frames[0][key].to_numpy(np.float32))
    for key in ('context_id','requested_cluster','assigned_cluster'):same(source[key],frames[0][key])
    old_completion=csv(old.parent/'quota_completion.csv');new_completion=csv(folder/'bank_00/quota_completion.csv')
    for key in old_completion:same(old_completion[key],new_completion[key])
    reproduction=js(folder/'bank0_reproduction.json')
    assert reproduction['recovered_float32_exact'] and reproduction['metadata_exact'] and reproduction['quota_attempts_exact']
    assert reproduction['source_sha256']==A.core.sha(old)
    PAIR_CHECKS.append(dict(fold=fold_name,seed=seed,G_bank=g,G_S_bank=s,banks_attempted=n,
        exact_old_bank0_and_attempts=True,no_process_training_loss_checkpoint=True,
        first_qualified_rules_and_failure_budget_verified=True,source_checkpoint_sha256=A.core.sha(checkpoint)))
    return {arm:(None if chosen is None else frames[chosen]) for arm,chosen in [('G',g),('G_S',s)]},receipt


def bootstrap_expected(train,ids,labels,quotas,seed):
    rng=np.random.default_rng(seed+811)
    chosen=np.concatenate([rng.choice(np.flatnonzero(labels==c),int(q),replace=True) for c,q in enumerate(quotas) if q])
    frame=train.iloc[ids[chosen]][FULL].copy().reset_index(drop=True)
    frame['context_id']=ids[chosen];frame['requested_cluster']=labels[chosen];frame['assigned_cluster']=labels[chosen]
    return frame


def independent_metrics(frame,p,fast):
    y=frame.PM25.to_numpy(float);error=p-y;delta=y-frame.PM25_lag1.to_numpy(float)
    high=y>75;clean=~high;tp=int(((p>75)&high).sum())
    fp=int(((p>75)&clean).sum());fn=int(((p<=75)&high).sum())
    result=dict(n=len(y),n_high=int(high.sum()),n_clean=int(clean.sum()),
        rmse_all=float(np.sqrt(np.mean(error**2))),mae=float(np.mean(abs(error))),
        r2=float(1.-np.sum(error**2)/np.sum((y-y.mean())**2)),false_alarm_count=fp,missed_high_count=fn)
    for name,mask in [('high',high),('clean',clean),('gt115',y>115),('gt150',y>150),
                      ('high_rise',high&(delta>0)),('high_fall',high&(delta<0)),('high_fast',high&(delta>=fast))]:
        e=error[mask];result['n_'+name]=int(mask.sum())
        result['rmse_'+name]=float(np.sqrt(np.mean(e**2))) if len(e) else None
        result['bias_'+name]=float(e.mean()) if len(e) else None
        result['mae_'+name]=float(np.mean(abs(e))) if len(e) else None
    peak,maximum=int(y.argmax()),int(p.argmax())
    result.update(below_fraction_high=float((p[high]<y[high]).mean()),pollution_precision=tp/max(tp+fp,1),
        pollution_recall=tp/max(int(high.sum()),1),peak_date=str(frame.date.iloc[peak].date()),
        peak_observed=float(y[peak]),peak_prediction=float(p[peak]),maximum_prediction=float(p[maximum]),
        maximum_prediction_date=str(frame.date.iloc[maximum].date()),
        global_peak_date_offset_days=int((frame.date.iloc[maximum]-frame.date.iloc[peak]).days))
    return result


def check_fit(folder,fold,seed,arm,train,val,ids,extra,bank,protocol_sha,fast):
    real=train.iloc[ids];x=real[NAMES].to_numpy(float);y=real.PM25.to_numpy(float);nr=len(y)
    if extra is not None:
        x=np.vstack([x,extra[NAMES].to_numpy(float)]);y=np.r_[y,extra.PM25.to_numpy(float)]
        generated=csv(folder/'generated_training.csv')
        for name in FULL:
            if arm=='B':same(generated[name],extra[name])
            else:same(generated[name].to_numpy(np.float32),extra[name].to_numpy(np.float32))
        for name in ('context_id','requested_cluster','assigned_cluster'):same(generated[name],extra[name])
    else:assert not (folder/'generated_training.csv').exists()
    weights=np.r_[np.ones(nr),np.full(len(y)-nr,.25)]
    xv=val[NAMES].to_numpy(float);yv=val.PM25.to_numpy(float)
    arrays=npz(folder/'fit_arrays.npz')
    expected=dict(X=x,y=y,weights=weights,X_validation=xv,y_validation=yv,real_endpoint_ids=ids)
    assert set(arrays)==set(expected)
    for key,value in expected.items():same(arrays[key],value)
    audit=js(folder/'fit_audit.json')
    assert audit['fold']==fold and audit['seed']==seed and audit['arm']==arm and audit['bank']==bank
    assert audit['feature_names']==NAMES and audit['n_real']==nr and audit['n_generated']==len(y)-nr
    assert audit['n_fit']==len(y) and audit['train_end']==FOLDS[fold][0]
    assert audit['actual_new_HGB_fits']==1 and audit['actual_new_GAN_fits']==0
    for key,value in [('input',x),('target',y),('weight',weights),('real_X',x[:nr]),('real_y',y[:nr]),
                      ('validation_X',xv),('validation_y',yv)]:assert audit[key+'_sha256']==bytes_sha(value)
    same(audit['real_weight_sum'],nr);same(audit['generated_weight_sum'],.25*(len(y)-nr))
    blob=load(folder/'predictor.joblib');model=blob['model']
    assert blob['feature_names']==NAMES and blob['task']=='same_day' and not blob['adopted']
    assert blob['protocol_sha256']==protocol_sha
    for key,value in audit['parameters'].items():assert model.get_params()[key]==value
    state=independently_mse_model(model,x,y,weights,seed)
    pred=model.predict(xv);saved=csv(folder/'predictions.csv')
    same(saved.date,val.date.dt.strftime('%Y-%m-%d'));same(saved.observed_pm25,yv)
    same(saved.observed_lag1,val.PM25_lag1);same(saved.predicted_pm25,pred)
    FIT_CHECKS.append(dict(fold=fold,seed=seed,arm=arm,n_real=nr,n_generated=len(y)-nr,
        exact_independent_all_row_input_target_weight_reconstruction=True,**state))
    PRED_CHECKS.append(dict(fold=fold,seed=seed,arm=arm,n=len(val),exact_saved_model_prediction=True))
    return pred,independent_metrics(val,pred,fast)


def main():
    assert not (OUT/'integrity_audit.json').exists(),'Never overwrite a completed independent audit'
    complete=js(OUT/'run_complete.json')
    assert complete['completed'] and complete['new_GAN_fits']==0
    assert complete['qualification_bundles']==9 and complete['max_local_numeric_date']=='2023-08-31'
    assert complete['local_numeric_nrows']==3106 and complete['no_method_adoption'] and complete['exploratory']
    script=track(__file__)
    for module in (A,A.core,A.process):track(module.__file__)
    protocol_path=track(OUT/'protocol_before_training.json');protocol=js(protocol_path)
    parameters=dict(loss='squared_error',max_iter=200,learning_rate=.05,max_leaf_nodes=15,
        min_samples_leaf=20,l2_regularization=1.,early_stopping=False)
    assert protocol['parameters']==parameters and protocol['input_names']==NAMES
    assert protocol['folds']=={k:list(v) for k,v in FOLDS.items()}
    assert protocol['seeds']==list(SEEDS) and protocol['arms']==list(ARMS)
    assert protocol['synthetic_weight']==.25 and protocol['ratio']==.05 and protocol['bank_count_cap']==20
    assert protocol['G_physics_training_weight']==0 and protocol['new_GAN_fits']==0
    assert not protocol['checkpoint_or_hyperparameter_selection'] and not protocol['inner_generator_validation']
    assert protocol['no_method_adoption_or_outer_reselection'] and protocol['no_numeric_parse_after_20230831']
    assert protocol['selected_bank_metadata_not_predictors'] and protocol['no_calendar_or_PM_history_in_predictor']
    assert protocol['no_classifiers_rise_heads_mixing_or_posthoc_calibration']
    source_hashes=js(OUT/'source_hashes.json');snapshots=js(OUT/'code_snapshot_hashes.json')
    assert len(source_hashes)==complete['source_files_checked'] and complete['source_files_unchanged']
    for path,digest in source_hashes.items():assert A.core.sha(track(path))==digest,path
    for path,digest in snapshots.items():
        assert A.core.sha(track(path))==digest,path
        assert A.core.sha(track(OUT/'code_snapshot'/Path(path).name))==digest,path
    for required in ('run_augmentation_mechanism_20261016.py','augmentation_mechanism_generation_20261016.py'):
        assert str((ROOT/required).resolve()) in snapshots
    frozen=js(OUT/'all_generation_selections_frozen.json')
    pairs=csv(OUT/'generation_pairs.csv');fits=csv(OUT/'model_fit_counts.csv')
    metrics=csv(OUT/'validation_metrics.csv');controls=csv(OUT/'old_control_reproduction.csv')
    assert len(pairs)==9 and not pairs.duplicated(['fold','seed']).any()
    assert frozen['new_HGB_fits_so_far']==frozen['new_GAN_fits']==0
    assert frozen['before_any_validation_prediction'] and len(frozen['pairs'])==9
    assert frozen['generation_pairs_sha256']==A.core.sha(OUT/'generation_pairs.csv')
    logpath=track(OUT/'progress.jsonl')
    events=[json.loads(line) for line in logpath.read_text(encoding='utf-8').splitlines()]
    names=[e['event'] for e in events]
    assert names.count('pair_generation_started')==names.count('pair_generation_complete')==9
    assert names.count('all_generation_selections_frozen')==1 and names.count('pair_fit_complete')==9
    assert names.count('experiment_complete')==1 and names[-1]=='experiment_complete'
    freeze_index=names.index('all_generation_selections_frozen')
    assert max(i for i,n in enumerate(names) if n=='pair_generation_complete')<freeze_index
    assert freeze_index<min(i for i,n in enumerate(names) if n=='HGB_fit_complete')
    assert pd.to_datetime(pd.Series([e['time'] for e in events])).is_monotonic_increasing
    data=A.core.load_data('2023-08-31')
    assert len(data)==3106 and data.date.iloc[-1]==pd.Timestamp('2023-08-31')
    assert A.core.sha(A.core.SOURCE)=='02996876b44b84ee42cb8a2d99e9ceeb30602fb1c278cd7d369ffcb4fd760426'
    old_checks=[];matched_pairs=[];r_seed_checks=[];expected_keys=[];expected_skips=[];metric_difference=0.
    paired=0;candidate_count=0;expected_controls=[]
    for fold,(train_end,val_end) in FOLDS.items():
        train=data.loc[data.date.le(train_end)].copy().reset_index(drop=True)
        val=data.loc[data.date.gt(train_end)&data.date.le(val_end)].copy().reset_index(drop=True)
        source=GEN_SOURCE/f'fold_{fold}'
        prep=js(source/'fold_preprocessing.json');quota_record=js(source/'quota_capped_inverse.json')
        assignments=csv(source/'eligible_training_clusters.csv');centers=csv(source/'cluster_centers.csv')
        ids=assignments.endpoint_id.to_numpy(np.int64);labels=assignments.cluster.to_numpy(np.int64)
        quotas=np.asarray(quota_record['quotas'],np.int64)
        assert len(train)==prep['n_train'] and len(val)==prep['n_validation'] and len(ids)==prep['n_eligible']
        same(ids,np.arange(7,len(train),dtype=np.int64))
        same(assignments.date,train.date.iloc[ids].dt.strftime('%Y-%m-%d'))
        assert len(quotas)==len(centers) and int(quotas.sum())==quota_record['total']
        same(np.bincount(labels,minlength=len(quotas)),quota_record['eligible_counts'])
        same(centers[FULL],train.iloc[prep['clustering']['center_indices']][FULL])
        assert prep['train_end']==train_end and prep['validation_end']==val_end
        assert prep['primitives']==A.core.PRIMITIVES and prep['predictors']==NAMES
        threshold=js(OUT/f'{fold}_training_thresholds.json')
        delta=train.PM25.diff().iloc[ids].to_numpy(float)
        fast=float(np.quantile(delta[delta>0],.75))
        A.core.check_numbers(dict(fast_positive_delta_q75=fast,train_end=train_end,
            n_real=len(ids),n_generated=int(quotas.sum())),threshold)
        restoration=js(ROOT/f'diagnostics/augmentation_mechanism_20261016/fold_{fold}/generation_fold_restoration.json')
        assert restoration['restored_frozen_AP'] and restoration['frozen_mapping_exact']
        assert restoration['new_AP_fits']==restoration['new_generator_fits']==restoration['validation_rows_read_by_module']==0
        assert restoration['device']=='cuda' and restoration['train_end']==train_end
        for path,digest in restoration['source_hashes'].items():assert A.core.sha(track(path))==digest
        fold_r=[]
        for seed in SEEDS:
            pairfolder=OUT/f'fold_{fold}/seed_{seed}'
            extras,receipt=check_pair(pairfolder/'generation',fold,seed,train,ids,labels,quotas,prep,centers)
            candidate_count+=sum(x['raw_candidates'] for x in BANK_CHECKS if x['fold']==fold and x['seed']==seed)
            g,s=receipt['G_bank'],receipt['G_S_bank'];ispaired=g is not None and s is not None;paired+=ispaired
            pairrow=dict(fold=fold,seed=seed,status='paired' if ispaired else 'missing_G_S' if g is not None else 'missing_G_and_G_S',
                G_bank=g,G_S_bank=s,n_requested=int(quotas.sum()),n_G=0 if g is None else len(extras['G']),
                n_G_S=0 if s is None else len(extras['G_S']),bank_count=receipt['banks_attempted'],
                S_same_as_G=bool(ispaired and g==s),bank0_exact=True)
            row=pairs[pairs.fold.eq(fold)&pairs.seed.eq(seed)];assert len(row)==1
            A.core.check_numbers(pairrow,row.iloc[0])
            frozenrow=[r for r in frozen['pairs'] if r['fold']==fold and r['seed']==seed]
            assert len(frozenrow)==1;A.core.check_numbers(pairrow,frozenrow[0])
            starts=[i for i,e in enumerate(events) if e['event']=='pair_generation_started' and e['fold']==fold and e['seed']==seed]
            ends=[i for i,e in enumerate(events) if e['event']=='pair_generation_complete' and e['fold']==fold and e['seed']==seed]
            assert len(starts)==len(ends)==1 and starts[0]<ends[0]<freeze_index
            A.core.check_numbers(pairrow,events[ends[0]])
            extras.update(R=None,B=bootstrap_expected(train,ids,labels,quotas,seed))
            predictions={}
            for arm in ARMS:
                folder=pairfolder/f'arm_{arm}'
                if arm in ('G','G_S') and extras[arm] is None:
                    assert not folder.exists();expected_skips.append((fold,seed,arm));continue
                bank=g if arm=='G' else s if arm=='G_S' else None
                pred,recomputed=check_fit(folder,fold,seed,arm,train,val,ids,extras[arm],bank,
                    A.core.sha(protocol_path),fast)
                predictions[arm]=pred;expected_keys.append((fold,seed,arm))
                fitaudit=js(folder/'fit_audit.json')
                assert fitaudit['parameters']==dict(parameters,random_state=seed)
                assert fitaudit['no_current_PM25_in_predictors'] and fitaudit['no_generated_metadata_in_predictors']
                m=metrics[metrics.fold.eq(fold)&metrics.seed.eq(seed)&metrics.arm.eq(arm)];assert len(m)==1
                metric_difference=max(metric_difference,A.core.check_numbers(dict(fold=fold,seed=seed,arm=arm,
                    selected_bank=bank,n_train=len(ids),n_generated=0 if extras[arm] is None else len(extras[arm]),**recomputed),m.iloc[0]))
                fitrow=fits[fits.fold.eq(fold)&fits.seed.eq(seed)&fits.arm.eq(arm)];assert len(fitrow)==1
                assert fitrow.actual_new_fits.iloc[0]==1 and Path(fitrow.folder.iloc[0]).resolve()==folder.resolve()
                old=None
                if arm=='R':old=REFERENCE/f'fold_{fold}/seed_{seed}/none/no_augmentation/weight_0/predictions_hgb.csv'
                elif arm=='B':old=REFERENCE/f'fold_{fold}/seed_{seed}/capped_inverse/bootstrap/weight_0.25/predictions_hgb.csv'
                elif arm=='G' and bank==0:old=GEN_SOURCE/f'fold_{fold}/seed_{seed}/capped_inverse/recon_2/physics_0/final/predictions_hgb.csv'
                if old is not None:
                    previous=csv(old);same(previous.date,val.date.dt.strftime('%Y-%m-%d'))
                    same(previous.observed_pm25,val.PM25);diff=same(previous.predicted_pm25,pred,1e-10)
                    control=controls[controls.fold.eq(fold)&controls.seed.eq(seed)&controls.arm.eq(arm)];assert len(control)==1
                    assert bool(control.checked.iloc[0]) and Path(control.source.iloc[0]).resolve()==old.resolve()
                    same(control.maximum_prediction_difference.iloc[0],diff)
                    old_checks.append(dict(fold=fold,seed=seed,arm=arm,source=str(old),prediction_max_abs_error=diff,dates_and_targets_exact=True))
                    expected_controls.append((fold,seed,arm))
            if ispaired and g==s:
                for key in ('X','y','weights'):
                    same(npz(pairfolder/'arm_G/fit_arrays.npz')[key],npz(pairfolder/'arm_G_S/fit_arrays.npz')[key])
                diff=same(predictions['G'],predictions['G_S'])
                matched_pairs.append(dict(fold=fold,seed=seed,bank=g,same_bank_inputs_weights_predictions_exact=True,
                    prediction_max_abs_error=diff))
            fold_r.append(predictions['R'])
        r_seed_checks.append(dict(fold=fold,three_actual_real_only_fits=True,
            maximum_prediction_difference_across_seeds=max(float(np.max(abs(p-fold_r[0]))) for p in fold_r),
            caution='Seeds share the same cohort and are not independent datasets'))
    expected=set(expected_keys);assert len(expected)==len(expected_keys)==complete['new_HGB_fits']<=36
    assert len(fits)==len(metrics)==complete['prediction_rows']==len(expected)
    assert not fits.duplicated(['fold','seed','arm']).any() and not metrics.duplicated(['fold','seed','arm']).any()
    for table in (fits,metrics):assert set(zip(table.fold,table.seed,table.arm))==expected
    actualfolders=list(OUT.glob('fold_*/seed_*/arm_*/predictor.joblib'))
    assert len(actualfolders)==len(expected) and names.count('HGB_fit_complete')==len(expected)
    assert set((e['fold'],e['seed'],e['arm']) for e in events if e['event']=='HGB_fit_complete')==expected
    skips=[(e['fold'],e['seed'],e['arm']) for e in events if e['event']=='arm_not_fitted_qualification_failure']
    assert sorted(skips)==sorted(expected_skips)
    assert len(controls)==len(expected_controls) and set(zip(controls.fold,controls.seed,controls.arm))==set(expected_controls)
    assert paired==complete['paired_bundles'] and len(PAIR_CHECKS)==9
    assert events[-1]['new_HGB_fits']==len(expected) and events[-1]['paired_bundles']==paired
    for path,digest in SOURCES.items():assert A.core.sha(path)==digest,path
    result=dict(verified=True,status='passed',audit_new_fits=0,audit_GAN_forward_calls=0,
        actual_new_HGB_fits=len(expected),actual_new_GAN_fits=0,qualification_bundles=9,complete_pairs=paired,
        attempted_banks=len(BANK_CHECKS),raw_candidates_reclassified=candidate_count,
        all_nine_selections_frozen_before_any_fit_or_validation_prediction=True,
        all_source_and_code_snapshot_hashes_unchanged=True,
        prefix_numeric_rows=3106,maximum_numeric_date='2023-08-31',
        first_basic_and_first_S_bank_independently_reconstructed=True,
        fixed_twenty_bank_failure_budget_and_missing_arms_verified=True,
        common_source_generator_has_zero_covariance_training_loss=True,
        all20_current_environment_features_all_rows_and_exact_weights_verified=True,
        all_saved_models_parameters_bins_baselines_first5_Newton_leaves_verified=True,
        saved_predictions_and_metrics_verified=True,metric_max_abs_error=metric_difference,
        old_control_collections_verified=len(old_checks),same_selected_bank_pairs_verified=len(matched_pairs),
        scientific_limits=['same-day estimation; no forecasting claim',
          'global DI/RI sign screening is a statistical proxy, not chemical or transport conservation',
          'G shares hard physical domains and identities with G_S; the contrast isolates extra set screening',
          'qualification failures are retained; six complete pairs do not represent all nine bundles',
          'three seeds share each fold cohort; repeatedly used validation remains exploratory',
          'final imputation provenance is fixed and not independently certified'],
        pair_checks=PAIR_CHECKS,bank_checks=BANK_CHECKS,fit_checks=FIT_CHECKS,prediction_checks=PRED_CHECKS,
        old_controls=old_checks,same_bank_pairs=matched_pairs,real_only_seed_checks=r_seed_checks,
        independent_audit_script_sha256=A.core.sha(script),checked_files=len(SOURCES),source_sha256=SOURCES)
    (OUT/'integrity_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    folder=OUT/'independent_auditor_snapshot';folder.mkdir(exist_ok=False)
    shutil.copy2(script,folder/script.name)
    receipt=dict(verified=True,status='passed',script_sha256=A.core.sha(script),
        integrity_audit_sha256=A.core.sha(OUT/'integrity_audit.json'),new_audit_fits=0,new_audit_GAN_forwards=0)
    (OUT/'independent_audit_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('verified','status','actual_new_HGB_fits','qualification_bundles',
        'complete_pairs','attempted_banks','raw_candidates_reclassified','old_control_collections_verified',
        'same_selected_bank_pairs_verified','metric_max_abs_error','checked_files')},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    HistGradientBoostingRegressor.fit=forbidden_fit;HistGradientBoostingClassifier.fit=forbidden_fit
    with threadpool_limits(1):
        print(json.dumps(smoke(),ensure_ascii=False,indent=2)) if args.smoke else main()
