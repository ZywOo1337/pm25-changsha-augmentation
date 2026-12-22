"""Frozen scale x transition-group GAN ablation after an unsuccessful log test."""
from pathlib import Path
import argparse
import shutil
import json
import run_temporal_consistency_gan as first
import numpy as np
import pandas as pd
import torch
import joblib
from threadpoolctl import threadpool_limits

ROOT=first.ROOT;OUT=ROOT/'outputs/temporal_alignment_factorial_20261014'
NEW=['raw_prev','log_transition','raw_transition']
VARIANTS=['log_prev']+NEW
REUSED={'parent_epoch100':'parent_epoch100','continuation_control':'continuation_control','log_prev':'temporal_1','bootstrap':'bootstrap'}


def event(name,**kw):
    row=dict(time=first.stamp(),event=name,**kw);print(json.dumps(row,ensure_ascii=False),flush=True)
    with (OUT/'progress.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')


def prepare_fold(name,device):
    # Reuse the pure preparation implementation with a separate output global.
    # Its function globals are a private dictionary, so first.OUT never changes.
    import types
    context=dict(first.prepare_fold.__globals__);context['OUT']=OUT
    function=types.FunctionType(first.prepare_fold.__code__,context)
    return function(name,device)


def checkpoint_path(fold,seed,profile):
    if profile=='parent_epoch100':return first.OLD/f'fold_{fold}'/f'seed_{seed}'/'class_and_moments/checkpoints/epoch_100.pt'
    if profile in REUSED:return first.OUT/f'fold_{fold}'/f'seed_{seed}'/REUSED[profile]/'checkpoint.pt'
    return OUT/f'fold_{fold}'/f'seed_{seed}'/profile/'checkpoint.pt'


def audit_generator(fold,quotas,seed,profile):
    from conditional_temporal_losses import ConditionalTemporalTargets
    folder=OUT/f'fold_{fold.name}'/f'seed_{seed}'/profile;folder.mkdir(parents=True,exist_ok=True)
    path=checkpoint_path(fold.name,seed,profile);g,saved=first.load_g(path,fold)
    target=ConditionalTemporalTargets.from_fold(fold,quotas,variant='raw_transition')
    own=ConditionalTemporalTargets.from_fold(fold,quotas,variant=profile) if profile in VARIANTS else None
    positions=np.arange(len(fold.ids));weights=first.ex.generator_sampling_weights(fold.labels,quotas);weights=weights/weights.sum()
    np.testing.assert_allclose(weights,target.row_quota_probabilities.cpu().numpy(),rtol=1e-14,atol=1e-16)
    audit={}
    for bank,offset in [('A',40001),('B',50001)]:
        raw=first.raw_outputs(g,fold,positions,first.private_noise(len(positions),fold.cfg['noise_dim'],seed+offset,fold.device))
        common=target.audit(raw,positions,weights)
        audit['common_'+bank]=common
        audit['own_'+bank]=None if own is None else own.audit(raw,positions,weights)
        # This is absolute bias of conditional group means, not individual MAE.
        groups=[r for r in common['group_results'] if r['group'] in [1,3]]
        mass=sum(r['frozen_quota_mass'] for r in groups)
        scale=float(target.global_delta_std[1].cpu())
        audit['tail_DI_group_mean_abs_bias_'+bank]=sum(r['frozen_quota_mass']*abs(r['mean_delta_residual_standardized'][1])*scale for r in groups)/mass
    # The private noise probe has exactly the first round's contexts/noise.
    rng=np.random.default_rng(seed+99001);sampled=rng.choice(positions,128,replace=True,p=weights)
    repeated=np.repeat(sampled,16)
    raw=first.raw_outputs(g,fold,repeated,first.private_noise(len(repeated),fold.cfg['noise_dim'],seed+99002,fold.device)).reshape(128,16,len(first.joint.FULL_NAMES))
    sd=raw.std(1,ddof=0).mean(0);fw=np.r_[.5,np.full(20,.5/20)]
    audit['noise_sensitivity']=float((sd/fold.span)@fw)
    audit['noise_std_by_field']=dict(zip(first.joint.FULL_NAMES,sd.tolist()))
    if profile in REUSED:
        src=first.OUT/f'fold_{fold.name}'/f'seed_{seed}'/REUSED[profile]
        old=first.prev.read_json(src/'generative_audit.json')
        audit['original_A']=old['original_A'];audit['original_B']=old['original_B']
        assert abs(audit['noise_sensitivity']-old['noise_sensitivity'])<1e-10
        frame=pd.read_csv(src/'synthetic.csv',float_precision='round_trip')
        frame[first.joint.FULL_NAMES]=frame[first.joint.FULL_NAMES].astype(np.float32)
        completion=pd.read_csv(src/'quota_completion.csv')
    else:
        for bank in ['A','B']:
            probe=first.control.TrainingProbe(fold,quotas,seed,bank)
            audit['original_'+bank]=probe.evaluate(g,120)
        frame,completion=first.joint.generate_fixed_set(g,fold.mapping,fold.context,fold.ids,fold.labels,fold.counts,
            quotas,fold.selected,fold.centers,fold.cluster,saved['config'],seed,fold.device)
    q=first.joint.accepted_physics(frame,fold.train,int(quotas.sum()))
    frame.to_csv(folder/'synthetic.csv',index=False);completion.to_csv(folder/'quota_completion.csv',index=False)
    audit.update(quality=q,checkpoint=str(path),checkpoint_sha256=first.prev.sha(path),
        objective_variant=profile if profile in VARIANTS else None,benchmark='same raw_DI and real-training transition4 census for ALL arms',
        current_target_groups_scope='real training endpoints only; never inference/validation routing')
    first.prev.dump(folder/'quality.json',q);first.prev.dump(folder/'generative_audit.json',audit)
    return audit


def select():
    path=OUT/'generator_selection_frozen.json'
    if path.exists():return first.prev.read_json(path)
    decisions=[]
    for fold in first.prev.FOLDS:
        for seed in first.prev.SEEDS:
            base=OUT/f'fold_{fold}'/f'seed_{seed}'
            audits={p:first.prev.read_json(base/p/'generative_audit.json') for p in ['parent_epoch100','continuation_control']+VARIANTS}
            parent,zero=audits['parent_epoch100'],audits['continuation_control'];assert parent['quality']['passed']
            eligible=[]
            for p in VARIANTS:
                a=audits[p]
                if a['quality']['passed'] and a['original_A']['qualified'] and \
                   a['original_A']['score']<=1.10*min(parent['original_A']['score'],zero['original_A']['score']) and \
                   a['common_A']['loss']<=.95*min(parent['common_A']['loss'],zero['common_A']['loss']) and \
                   a['tail_DI_group_mean_abs_bias_A']<=min(parent['tail_DI_group_mean_abs_bias_A'],zero['tail_DI_group_mean_abs_bias_A']) and \
                   a['noise_sensitivity']>=.5*max(parent['noise_sensitivity'],zero['noise_sensitivity']):
                    score=.8*a['common_A']['loss']/max(parent['common_A']['loss'],1e-12)+.2*a['original_A']['score']/max(parent['original_A']['score'],1e-12)
                    eligible.append((score,p))
            if eligible:chosen=min(eligible)[1];reason='common raw-transition A and tail DI guards pass'
            elif zero['quality']['passed'] and zero['original_A']['qualified'] and \
                 zero['original_A']['score']<=1.10*parent['original_A']['score'] and \
                 zero['common_A']['loss']<=.95*parent['common_A']['loss'] and \
                 zero['tail_DI_group_mean_abs_bias_A']<=parent['tail_DI_group_mean_abs_bias_A'] and \
                 zero['noise_sensitivity']>=.5*parent['noise_sensitivity']:
                chosen='continuation_control';reason='matched continuation only passes guards'
            else:chosen='parent_epoch100';reason='preserve prior qualified generator'
            decisions.append(dict(fold=fold,seed=seed,selected=chosen,reason=reason,
                audit_sha256=first.prev.sha(base/chosen/'generative_audit.json')))
            event('selection_frozen',fold=fold,seed=seed,selected=chosen)
    result=dict(timestamp=first.stamp(),decisions=decisions,common_benchmark='raw_transition',A_only=True,B_never_selects=True,
                no_downstream_selection=True,protocol_sha256=first.prev.sha(OUT/'protocol_before_training.json'))
    first.prev.dump(path,result);return result


def train_stage(device):
    import temporal_alignment_training as training
    from conditional_temporal_losses import ConditionalTemporalTargets
    for name in first.prev.FOLDS:
        fold,quotas=prepare_fold(name,device)
        for variant in VARIANTS:
            first.prev.dump(fold.folder/f'targets_{variant}.json',ConditionalTemporalTargets.from_fold(fold,quotas,variant=variant).metadata())
        for seed in first.prev.SEEDS:
            base=fold.folder/f'seed_{seed}'
            for reused in ['parent_epoch100','continuation_control','log_prev']:
                if not (base/reused/'generative_audit.json').exists():audit_generator(fold,quotas,seed,reused)
            for variant in NEW:
                folder=base/variant
                if not (folder/'training_complete.json').exists():
                    event('training_started',fold=name,seed=seed,variant=variant)
                    training.fine_tune(fold,quotas,checkpoint_path(name,seed,'parent_epoch100'),1.,seed,folder,additional_epochs=20,variant=variant)
                if not (folder/'generative_audit.json').exists():
                    a=audit_generator(fold,quotas,seed,variant)
                    event('generation_complete',fold=name,seed=seed,variant=variant,passed=a['quality']['passed'],
                          common_A=a['common_A']['loss'],tail_DI_bias_A=a['tail_DI_group_mean_abs_bias_A'])
    select();first.prev.dump(OUT/'generator_training_complete.json',dict(completed=True,new_GAN_fits=27,reused_generators=27,
        new_epochs_each=20,factorial_coefficient=1.,B_never_selects=True,no_outer_targets_loaded=True))


def predict_stage():
    frozen=first.prev.read_json(OUT/'generator_selection_frozen.json')
    selections={(r['fold'],r['seed']):r['selected'] for r in frozen['decisions']}
    oldmetrics=pd.read_csv(first.OUT/'validation_metrics.csv',float_precision='round_trip')
    oldspecs=first.prev.read_json(first.prev.OUT/'inner_selection_frozen.json')
    data=first.process.load_data();rows=[];bins=[];fits=[]
    for fold,(end,val_end,_) in first.prev.FOLDS.items():
        ids=pd.read_csv(first.OLD/f'fold_{fold}'/'eligible_training_clusters.csv').endpoint_id.to_numpy(int)
        real=data.iloc[ids].copy();val=data[data.date.gt(end)&data.date.le(val_end)]
        spec=oldspecs['decisions'][fold]['environment_history_26']['guarded']['spec']
        y=val.PM25.to_numpy(float)
        for seed in first.prev.SEEDS:
            base=OUT/f'fold_{fold}'/f'seed_{seed}';cache={}
            gate=joblib.load(first.prev.OUT/f'fold_{fold}'/f'seed_{seed}'/'environment_history_26/original_direction/guarded/predictor.joblib')['model'].gate
            for arm in ['parent_epoch100','continuation_control']+VARIANTS+['training_selected','bootstrap']:
                chosen=selections[(fold,seed)] if arm=='training_selected' else arm
                if chosen in REUSED:
                    quality=None if chosen=='bootstrap' else first.prev.read_json(base/chosen/'quality.json')['passed']
                else:quality=first.prev.read_json(base/chosen/'quality.json')['passed']
                if quality is False:
                    for w in first.SYNTHETIC_WEIGHTS:
                        for predictor in first.PREDICTORS:rows.append(dict(fold=fold,seed=seed,arm=arm,source_profile=chosen,
                            predictor=predictor,synthetic_weight=w,prediction_available=False,original_gate_passed=False))
                    continue
                for w in first.SYNTHETIC_WEIGHTS:
                    key=(chosen,w)
                    if key not in cache:
                        cache[key]={}
                        if chosen in REUSED:
                            source_arm=REUSED[chosen]
                            for predictor in first.PREDICTORS:
                                folder=first.OUT/f'fold_{fold}'/f'seed_{seed}'/'predictors'/source_arm/f'weight_{w:g}'/predictor
                                blob=joblib.load(folder/'predictor.joblib');pred=pd.read_csv(folder/'predictions.csv',float_precision='round_trip')
                                assert pred.date.tolist()==val.date.dt.strftime('%Y-%m-%d').tolist()
                                np.testing.assert_array_equal(pred.observed_pm25.to_numpy(),y)
                                cache[key][predictor]=(blob,pred.predicted_pm25.to_numpy())
                            fits.append(dict(fold=fold,seed=seed,source_profile=chosen,synthetic_weight=w,new_regressor_fits=0,existing_fits_reused=True))
                        else:
                            frame=pd.read_csv(base/chosen/'synthetic.csv',float_precision='round_trip')
                            frame[first.joint.FULL_NAMES]=frame[first.joint.FULL_NAMES].astype(np.float32)
                            context=frame.context_id.to_numpy(int);assert data.date.iloc[context].le(end).all()
                            for h in first.prev.HISTORY:frame[h]=data[h].iloc[context].to_numpy(float)
                            frame=first.process.add_process(frame,data,context)
                            history=first.FlexibleBank(real,frame,first.prev.FEATURES['environment_history_26'],seed,w);history.gate=gate
                            pbank=first.FlexibleBank(real,frame,first.process.NAMES,seed,w)
                            for predictor,model,names in [('history26_guarded',history.composite(spec),first.prev.FEATURES['environment_history_26']),
                                ('process38_level_unit',pbank.model('unit'),first.process.NAMES)]:
                                blob=dict(model=model,feature_names=names,real_only_gate_reused=True,history_cutoff='t-1',same_day=True,
                                          source_generator=chosen,synthetic_weight=w)
                                cache[key][predictor]=(blob,model.predict(val[names].to_numpy(float)))
                            fits.append(dict(fold=fold,seed=seed,source_profile=chosen,synthetic_weight=w,
                                new_regressor_fits=history.fit_count+pbank.fit_count,existing_fits_reused=False))
                    for predictor,(blob,p) in cache[key].items():
                        folder=base/'predictors'/arm/f'weight_{w:g}'/predictor;folder.mkdir(parents=True,exist_ok=True)
                        joblib.dump(blob,folder/'predictor.joblib',compress=3)
                        pd.DataFrame(dict(date=val.date.to_numpy(),observed_pm25=y,predicted_pm25=p)).to_csv(folder/'predictions.csv',index=False)
                        rows.append(dict(fold=fold,seed=seed,arm=arm,source_profile=chosen,predictor=predictor,synthetic_weight=w,
                            prediction_available=True,original_gate_passed=quality,n_train=len(real),**first.prev.metrics(y,p)))
                        for b,(lo,hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                            mask=(y>lo)&(y<=hi);e=p[mask]-y[mask]
                            bins.append(dict(fold=fold,seed=seed,arm=arm,predictor=predictor,synthetic_weight=w,bin_index=b,
                                n=int(mask.sum()),rmse=float(np.sqrt(np.mean(e*e))) if mask.any() else None,bias=float(e.mean()) if mask.any() else None))
                pd.DataFrame(rows).to_csv(OUT/'validation_metrics.csv',index=False)
                pd.DataFrame(bins).to_csv(OUT/'concentration_bin_metrics.csv',index=False)
                pd.DataFrame(fits).to_csv(OUT/'predictor_fit_counts.csv',index=False)
                event('prediction_complete',fold=fold,seed=seed,arm=arm,rows=len(rows))
    assert len(rows)==288
    first.prev.dump(OUT/'experiment_complete.json',dict(completed=True,new_GAN_fits=27,prior_GAN_fits_reused=27,
        prediction_rows=len(rows),available_predictions=sum(r['prediction_available'] for r in rows),
        new_regressor_fits=sum(r['new_regressor_fits'] for r in fits),new_gate_fits=0,old_incumbents_replaced=False,
        A_only_selection=True,no_test_scoring=True,not_a_new_blind_test=True))


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['train','predict'],required=True);a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(reason='first log/previous-state moment improvement did not reduce >75 prediction RMSE or correct accepted raw DI bias',
        factorial={'scale':['log1p_DI','raw_DI'],'group':['previous_PM3','joint_previous/current_REAL_training_PM75_4']},
        new_variants=NEW,reused_variant='first-round log_prev coefficient1',fixed_temporal_coefficient=1.,
        controls='same parent100 and same20epoch continuation0 reused, no extra control fit',seeds=first.prev.SEEDS,folds=first.prev.FOLDS,
        raw_transform='D_DIdelta=DI_t-DI_prev; H_DI=DI_prev; quota fixed real std standardization',
        transition_groups='2*(REAL_PMprev>75)+(REAL_training_endpoint_PM>75), fixed eligible positions, never fake/inference target',
        original_objectives_and_constraints_unchanged=True,epochs_each=20,same_seed=26011,optimizer_reset=True,
        moment_coefficients='mean+.5Dcov+.5DHcov, Dweights[.4,.2,.2,.2], same population/train-ddof1 scopes/min20/6',
        common_selection_benchmark='ALL profiles audited on same raw_transition census A/B, not unlike-objective comparison',
        A_guards='original gate+A qualify; original score<=1.10 min(parent,control); commonA<=.95 min(parent,control); tail DI abs-group-mean-bias<=min(parent,control); noise>=.5 max(parent,control)',
        ranking='.8 commonA/parent + .2 oldA/parent; lexical fixed variant ties',fallback='qualified control with time5%, DI nonworse and old-score10%/noise50% parent guards, else parent',
        B_never_selects=True,predictors=first.PREDICTORS,synthetic_weights=first.SYNTHETIC_WEIGHTS,
        hgb=first.prev.HGB,primary_weight=.25,no_outer_used_for_selection=True,no_test_scoring=True,
        source_sha256=first.prev.sha(first.prev.SOURCE),old_incumbents_replaced=False,
        limitations=['follow-up exploratory hypothesis after reused validation','statistical target alignment, not full chemical kinetics',
            'current real PM grouping exists only in GAN TRAINING loss/audit, no inference oracle','same-day observed-history estimation'])
    f=OUT/'protocol_before_training.json'
    if f.exists():assert first.prev.read_json(f)['protocol']==json.loads(json.dumps(protocol))
    else:first.prev.dump(f,dict(timestamp=first.stamp(),protocol=protocol))
    snapshot=OUT/'code_snapshot';snapshot.mkdir(exist_ok=True)
    for name in ['run_temporal_alignment_factorial.py','conditional_temporal_losses.py','temporal_alignment_training.py',
                 'run_temporal_consistency_gan.py','temporal_consistency_training.py','temporal_consistency_losses.py']:
        if not (snapshot/name).exists():shutil.copyfile(ROOT/name,snapshot/name)
    first.prev.dump(OUT/f'runtime_code_sha256_{a.stage}.json',{p.name:first.prev.sha(ROOT/p.name) for p in snapshot.iterdir()})
    torch.set_num_threads(4);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    with threadpool_limits(limits=4):
        if a.stage=='train':train_stage(device)
        else:predict_stage()


if __name__=='__main__':main()
