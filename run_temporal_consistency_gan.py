"""Paired GAN weight warm-start with train-only temporal moment selection."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import shutil
from datetime import datetime,timezone,timedelta
import run_high_concentration_optimization as prev  # sklearn before torch
import run_peak_process_optimization as process
import full_environment_gan as joint
import gan_checkpoint_control as control
import run_experiment as ex
from high_concentration_models import raw_tail_weights
import numpy as np
import pandas as pd
import torch
import joblib
from threadpoolctl import threadpool_limits

ROOT=prev.ROOT
OUT=ROOT/'outputs/temporal_consistency_gan_20261014'
OLD=prev.OLD
PROFILES={'continuation_control':0.,'temporal_0p1':.1,'temporal_1':1.}
PREDICTORS=['history26_guarded','process38_level_unit']
SYNTHETIC_WEIGHTS=[.25,1.]
ADDITIONAL_EPOCHS=20


def stamp():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def event(name,**values):
    row=dict(time=stamp(),event=name,**values)
    print(json.dumps(row,ensure_ascii=False),flush=True)
    with (OUT/'progress.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')


def load_training_prefix(end):
    dates=pd.to_datetime(pd.read_csv(prev.SOURCE,usecols=['Date']).Date.astype(str),format='%Y%m%d')
    assert dates.is_monotonic_increasing
    n=int(dates.le(end).sum())
    data=pd.read_csv(prev.SOURCE,nrows=n,float_precision='round_trip')
    data['date']=pd.to_datetime(data.Date.astype(str),format='%Y%m%d')
    assert data.date.max()==pd.Timestamp(end)
    return ex.engineer(data)


def prepare_fold(name,device):
    data=load_training_prefix(prev.FOLDS[name][0])
    folder=OUT/f'fold_{name}';folder.mkdir(exist_ok=True)
    old=OLD/f'fold_{name}'
    prep=prev.read_json(old/'fold_preprocessing.json')
    inventory=pd.read_csv(old/'eligible_training_clusters.csv',float_precision='round_trip')
    ids=inventory.endpoint_id.to_numpy(int);labels=inventory.cluster.to_numpy(int)
    minimum=np.asarray(prep['full_minimum']);span=np.asarray(prep['full_span'])
    np.testing.assert_allclose(data[joint.FULL_NAMES].min().to_numpy(),minimum,rtol=0,atol=1e-12)
    np.testing.assert_allclose(np.maximum(data[joint.FULL_NAMES].max().to_numpy()-minimum,1e-8),span,rtol=0,atol=1e-12)
    norm=((data[joint.FULL_NAMES].to_numpy()-minimum)/span).astype(np.float32)
    contexts,primitive,calculated_ids=ex.construct_windows(norm[:,:len(joint.PRIMITIVES)],7)
    np.testing.assert_array_equal(calculated_ids,ids)
    assert data.date.iloc[ids].tolist()==pd.to_datetime(inventory.date).tolist()
    parent=old/'seed_42/class_and_moments/checkpoints/epoch_100.pt'
    saved=torch.load(parent,map_location=device,weights_only=True)
    quotas=np.asarray(prev.read_json(old/'quota_capped_inverse.json')['quotas'],dtype=int)
    fold=SimpleNamespace(name=name,folder=folder,device=device,train=data,train_end=prev.FOLDS[name][0],ids=ids,labels=labels,
        context=contexts,primitive_real=primitive,real=norm[ids],minimum=minimum,span=span,
        cfg=saved['config'],selected=prep['selection']['selected'],cluster=prep['clustering'],
        centers=pd.read_csv(old/'cluster_centers.csv',float_precision='round_trip'),
        counts=np.asarray(prev.read_json(old/'quota_capped_inverse.json')['ap_counts'],dtype=int),
        mapping=joint.FullEnvironmentalMap(minimum,span,float(data.PM25.max())).to(device))
    np.testing.assert_allclose(fold.cfg['gan_class_probabilities'],quotas/quotas.sum(),rtol=0,atol=1e-15)
    prev.dump(folder/'training_prefix_audit.json',dict(train_end=str(data.date.max().date()),n_train=len(data),
        n_eligible=len(ids),no_outer_targets_loaded=True,ap_refit=False,preprocessing_reused=str(old),
        maximum_context_date=str(data.date.iloc[ids[-1]-1].date()),source_sha256=prev.sha(prev.SOURCE)))
    return fold,quotas


def load_g(path,fold):
    saved=torch.load(path,map_location=fold.device,weights_only=True)
    g=joint.BoundedGenerator(len(joint.PRIMITIVES),saved['config'],saved['generator']['class_means'].cpu().numpy()).to(fold.device)
    g.load_state_dict(saved['generator']);g.eval()
    for key,value in saved['mapping'].items():
        torch.testing.assert_close(fold.mapping.state_dict()[key],value,rtol=0,atol=0)
    return g,saved


def private_noise(count,dim,seed,device):
    gen=torch.Generator(device=device);gen.manual_seed(seed)
    return torch.randn(count,dim,generator=gen,device=device)


def raw_outputs(g,fold,positions,noise):
    values=[]
    with torch.no_grad():
        for ids in np.array_split(np.arange(len(positions)),max(1,int(np.ceil(len(positions)/512)))):
            pos=positions[ids]
            context=torch.as_tensor(fold.context[pos],device=fold.device,dtype=torch.float32)
            label=torch.as_tensor(fold.labels[pos],device=fold.device,dtype=torch.long)
            _,raw=fold.mapping(g(context,noise[ids],label));values.append(raw.cpu().numpy())
    return np.concatenate(values)


def temporal_and_noise_audit(g,fold,quotas,seed):
    from temporal_consistency_losses import TemporalMomentTargets
    targets=TemporalMomentTargets.from_fold(fold,quotas).to(fold.device)
    positions=np.arange(len(fold.ids));weights=ex.generator_sampling_weights(fold.labels,quotas);weights=weights/weights.sum()
    np.testing.assert_allclose(weights,targets.row_quota_probabilities.cpu().numpy(),rtol=1e-14,atol=1e-16)
    time={}
    for bank,offset in [('A',40001),('B',50001)]:
        noise=private_noise(len(positions),fold.cfg['noise_dim'],seed+offset,fold.device)
        raw=raw_outputs(g,fold,positions,noise)
        time[bank]=targets.audit(raw,positions,weights)
    rng=np.random.default_rng(seed+99001)
    sampled=rng.choice(positions,size=128,replace=True,p=weights)
    repeated=np.repeat(sampled,16)
    noise=private_noise(len(repeated),fold.cfg['noise_dim'],seed+99002,fold.device)
    raw=raw_outputs(g,fold,repeated,noise).reshape(128,16,len(joint.FULL_NAMES))
    sd=raw.std(axis=1,ddof=0).mean(axis=0)
    norm_sd=sd/fold.span
    field_weights=np.r_[.5,np.full(len(joint.FULL_NAMES)-1,.5/(len(joint.FULL_NAMES)-1))]
    sensitivity=float(norm_sd@field_weights)
    return dict(temporal_A=time['A'],temporal_B=time['B'],noise_sensitivity=sensitivity,
        noise_std_by_field=dict(zip(joint.FULL_NAMES,sd.tolist())),
        noise_probe=dict(contexts=128,noise_per_context=16,context_seed=seed+99001,noise_seed=seed+99002,
                         generator_eval=True,dropout_disabled=True),
        temporal_probe=dict(scope='all eligible training endpoints; fixed quota weights; no class rejection',
                            census_rows=len(positions),A_noise_seed=seed+40001,B_noise_seed=seed+50001,
                            covariance='weighted population',B_never_selects=True))


def audit_generator(path,fold,quotas,seed,folder,is_parent=False):
    folder.mkdir(parents=True,exist_ok=True)
    g,saved=load_g(path,fold)
    audit=temporal_and_noise_audit(g,fold,quotas,seed)
    for bank in ['A','B']:
        probe=control.TrainingProbe(fold,quotas,seed,bank)
        audit['original_'+bank]=probe.evaluate(g,int(saved['epoch']))
        prev.dump(folder/f'probe_inventory_{bank}.json',probe.metadata())
    if is_parent:
        src=OLD/f'fold_{fold.name}'/f'seed_{seed}'/'class_and_moments/final/synthetic.csv'
        frame=pd.read_csv(src,float_precision='round_trip');frame[joint.FULL_NAMES]=frame[joint.FULL_NAMES].astype(np.float32)
        completion=pd.read_csv(src.parent/'quota_completion.csv')
    else:
        frame,completion=joint.generate_fixed_set(g,fold.mapping,fold.context,fold.ids,fold.labels,fold.counts,
            quotas,fold.selected,fold.centers,fold.cluster,saved['config'],seed,fold.device)
    frame.to_csv(folder/'synthetic.csv',index=False);completion.to_csv(folder/'quota_completion.csv',index=False)
    q=joint.accepted_physics(frame,fold.train,int(quotas.sum()))
    prev.dump(folder/'quality.json',q)
    audit.update(quality=q,checkpoint=str(path),checkpoint_sha256=prev.sha(path),checkpoint_epoch=int(saved['epoch']),
                 selection_scope='training endpoints/noise only; no downstream validation')
    prev.dump(folder/'generative_audit.json',audit)
    del g
    return audit


def freeze_generator_selection():
    path=OUT/'generator_selection_frozen.json'
    if path.exists():return prev.read_json(path)
    decisions=[]
    for fold in prev.FOLDS:
        for seed in prev.SEEDS:
            base=OUT/f'fold_{fold}'/f'seed_{seed}'
            audits={name:prev.read_json(base/name/'generative_audit.json') for name in ['parent_epoch100']+list(PROFILES)}
            parent=audits['parent_epoch100'];zero=audits['continuation_control']
            assert parent['quality']['passed']
            eligible=[]
            def safe_score(value):
                return float(value) if value is not None and np.isfinite(value) else float('inf')
            parent_score=safe_score(parent['original_A']['score'])
            zero_score=safe_score(zero['original_A']['score'])
            for name in ['temporal_0p1','temporal_1']:
                a=audits[name]
                old_bound=1.10*min(parent_score,zero_score)
                time_bound=.95*min(parent['temporal_A']['loss'],zero['temporal_A']['loss'])
                noise_bound=.5*max(parent['noise_sensitivity'],zero['noise_sensitivity'])
                if a['quality']['passed'] and a['original_A']['qualified'] and a['original_A']['score']<=old_bound and \
                   a['temporal_A']['loss']<=time_bound and a['noise_sensitivity']>=noise_bound:
                    score=.8*a['temporal_A']['loss']/max(parent['temporal_A']['loss'],1e-12)+.2*a['original_A']['score']/max(parent_score,1e-12)
                    eligible.append((score,PROFILES[name],name))
            if eligible:selected=min(eligible)[2];reason='temporal term passes A guards against parent and matched continuation'
            elif zero['quality']['passed'] and zero['original_A']['qualified'] and \
                 zero['original_A']['score']<=1.10*parent_score and \
                 zero['temporal_A']['loss']<=.95*parent['temporal_A']['loss'] and \
                 zero['noise_sensitivity']>=.5*parent['noise_sensitivity']:
                selected='continuation_control';reason='continuation improves parent; no added temporal term eligible'
            else:selected='parent_epoch100';reason='no qualified training-only improvement; preserve parent'
            decisions.append(dict(fold=fold,seed=seed,selected=selected,reason=reason,
                selected_audit_sha256=prev.sha(base/selected/'generative_audit.json'),
                selected_synthetic_sha256=prev.sha(base/selected/'synthetic.csv')))
            event('generator_selection_frozen',fold=fold,seed=seed,selected=selected)
    frozen=dict(timestamp=stamp(),decisions=decisions,A_selects=True,B_audit_only=True,
                no_downstream_metrics_loaded=True,protocol_sha256=prev.sha(OUT/'protocol_before_training.json'))
    prev.dump(path,frozen)
    return frozen


def train_stage(device):
    import temporal_consistency_training as training
    from temporal_consistency_losses import TemporalMomentTargets
    source={str(prev.SOURCE):prev.sha(prev.SOURCE)}
    for fold_name in prev.FOLDS:
        fold,quotas=prepare_fold(fold_name,device)
        targets=TemporalMomentTargets.from_fold(fold,quotas)
        prev.dump(fold.folder/'temporal_moment_targets.json',targets.metadata())
        for seed in prev.SEEDS:
            parent=OLD/f'fold_{fold_name}'/f'seed_{seed}'/'class_and_moments/checkpoints/epoch_100.pt'
            source[str(parent)]=prev.sha(parent)
            base=fold.folder/f'seed_{seed}'
            if not (base/'parent_epoch100/generative_audit.json').exists():
                event('parent_audit_started',fold=fold_name,seed=seed)
                audit_generator(parent,fold,quotas,seed,base/'parent_epoch100',True)
            for name,weight in PROFILES.items():
                folder=base/name
                if not (folder/'training_complete.json').exists():
                    event('fine_tune_started',fold=fold_name,seed=seed,profile=name,weight=weight)
                    training.fine_tune(fold,quotas,parent,weight,seed,folder,additional_epochs=ADDITIONAL_EPOCHS)
                if not (folder/'generative_audit.json').exists():
                    audit=audit_generator(folder/'checkpoint.pt',fold,quotas,seed,folder)
                    event('generation_audited',fold=fold_name,seed=seed,profile=name,
                          passed=audit['quality']['passed'],time_A=audit['temporal_A']['loss'],noise=audit['noise_sensitivity'])
    assert all(prev.sha(p)==s for p,s in source.items())
    prev.dump(OUT/'training_source_integrity.json',dict(unchanged=True,sha256=source))
    freeze_generator_selection()
    prev.dump(OUT/'generator_training_complete.json',dict(completed=True,new_weight_warm_starts=27,
        temporal_arms=18,continuation_controls=9,epochs_each=20,optimizer_reset=True,precise_resume=False,
        old_test_targets_loaded=False,no_outer_targets_loaded_during_generator_training=True))


class FlexibleBank(prev.FitBank):
    def __init__(self,real,generated,names,seed,synthetic_weight):
        super().__init__(real,generated,names,seed);self.synthetic_weight=synthetic_weight

    def weights(self,scheme):
        raw=raw_tail_weights(self.real_y,scheme)
        return np.r_[raw/raw.mean(),np.full(self.n_generated,self.synthetic_weight)]


def predictor_stage():
    frozen=prev.read_json(OUT/'generator_selection_frozen.json')
    previous=prev.read_json(prev.OUT/'inner_selection_frozen.json')
    data=process.load_data();rows=[];bins=[];fit_rows=[]
    selections={(r['fold'],r['seed']):r['selected'] for r in frozen['decisions']}
    for fold,(end,val_end,_) in prev.FOLDS.items():
        ids=pd.read_csv(OLD/f'fold_{fold}'/'eligible_training_clusters.csv').endpoint_id.to_numpy(int)
        real=data.iloc[ids].copy();val=data[data.date.gt(end)&data.date.le(val_end)]
        assert len(val)==(549 if fold=='main' else 365)
        spec=previous['decisions'][fold]['environment_history_26']['guarded']['spec']
        for seed in prev.SEEDS:
            base=OUT/f'fold_{fold}'/f'seed_{seed}'
            # This gate was fitted on REAL data only; use identical gate in every GAN comparison.
            old_blob=joblib.load(prev.OUT/f'fold_{fold}'/f'seed_{seed}'/'environment_history_26/original_direction/guarded/predictor.joblib')
            gate=old_blob['model'].gate
            cache={}
            arms=['parent_epoch100']+list(PROFILES)+['training_selected','bootstrap']
            for arm in arms:
                chosen=selections[(fold,seed)] if arm=='training_selected' else arm
                if chosen=='bootstrap':
                    frame,_=prev.generated_set(data,fold,seed,'bootstrap',{},{});qualified=None
                else:
                    path=base/chosen
                    q=prev.read_json(path/'quality.json');qualified=bool(q['passed'])
                    if not qualified:
                        for predictor in PREDICTORS:
                            for weight in SYNTHETIC_WEIGHTS:
                                rows.append(dict(fold=fold,seed=seed,arm=arm,source_profile=chosen,predictor=predictor,
                                    synthetic_weight=weight,prediction_available=False,original_gate_passed=False))
                        event('prediction_skipped',fold=fold,seed=seed,arm=arm,reason='original qualification failed')
                        continue
                    frame=pd.read_csv(path/'synthetic.csv',float_precision='round_trip')
                    frame[joint.FULL_NAMES]=frame[joint.FULL_NAMES].astype(np.float32)
                    context_ids=frame.context_id.to_numpy(int)
                    assert data.date.iloc[context_ids].le(end).all()
                    for name in prev.HISTORY:frame[name]=data[name].iloc[context_ids].to_numpy(float)
                frame=process.add_process(frame,data,frame.context_id.to_numpy(int))
                for weight in SYNTHETIC_WEIGHTS:
                    key=(chosen,weight)
                    if key not in cache:
                        bank=FlexibleBank(real,frame,prev.FEATURES['environment_history_26'],seed,weight)
                        bank.gate=gate
                        history_model=bank.composite(spec)
                        process_bank=FlexibleBank(real,frame,process.NAMES,seed,weight)
                        process_model=process_bank.model('unit')
                        cache[key]={'history26_guarded':history_model,'process38_level_unit':process_model}
                        fit_rows.append(dict(fold=fold,seed=seed,source_profile=chosen,synthetic_weight=weight,
                                             actual_new_regressor_fits=bank.fit_count+process_bank.fit_count,
                                             gate_fits=0,gate_real_only_reused=True))
                    for predictor,model in cache[key].items():
                        names=prev.FEATURES['environment_history_26'] if predictor=='history26_guarded' else process.NAMES
                        p=model.predict(val[names].to_numpy(float));yv=val.PM25.to_numpy(float)
                        folder=base/'predictors'/arm/f'weight_{weight:g}'/predictor;folder.mkdir(parents=True,exist_ok=True)
                        pd.DataFrame(dict(date=val.date.to_numpy(),observed_pm25=yv,predicted_pm25=p)).to_csv(folder/'predictions.csv',index=False)
                        joblib.dump(dict(model=model,feature_names=names,real_only_gate_reused=True,history_cutoff='t-1',
                            same_day=True,source_generator=chosen,synthetic_weight=weight),folder/'predictor.joblib',compress=3)
                        rows.append(dict(fold=fold,seed=seed,arm=arm,source_profile=chosen,predictor=predictor,
                            synthetic_weight=weight,prediction_available=True,original_gate_passed=qualified,
                            n_train=len(real),n_generated=len(frame),**prev.metrics(yv,p)))
                        for b,(lo,hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                            mask=(yv>lo)&(yv<=hi);e=p[mask]-yv[mask]
                            bins.append(dict(fold=fold,seed=seed,arm=arm,predictor=predictor,synthetic_weight=weight,bin_index=b,
                                n=int(mask.sum()),rmse=float(np.sqrt(np.mean(e*e))) if mask.any() else None,
                                bias=float(e.mean()) if mask.any() else None))
                        if arm=='parent_epoch100' and weight==.25:
                            expected=old_blob['model'].predict(val[names].to_numpy(float)) if predictor=='history26_guarded' else \
                                joblib.load(process.OUT/f'fold_{fold}'/f'seed_{seed}'/'original_direction/process38_level_ablation/predictor.joblib')['model'].predict(val[process.NAMES].to_numpy(float))
                            np.testing.assert_allclose(p,expected,rtol=0,atol=1e-9)
                event('predictor_arm_complete',fold=fold,seed=seed,arm=arm,metric_rows=len(rows))
                pd.DataFrame(rows).to_csv(OUT/'validation_metrics.csv',index=False)
                pd.DataFrame(bins).to_csv(OUT/'concentration_bin_metrics.csv',index=False)
                pd.DataFrame(fit_rows).to_csv(OUT/'predictor_fit_counts.csv',index=False)
    assert len(rows)==3*3*6*2*2
    prev.dump(OUT/'experiment_complete.json',dict(completed=True,new_GAN_warm_starts=27,old_parent_generators_reused=9,
        prediction_rows=len(rows),prediction_available=sum(r['prediction_available'] for r in rows),
        actual_new_regressor_fits=sum(r['actual_new_regressor_fits'] for r in fit_rows),new_gate_fits=0,
        no_outer_used_for_selection=True,not_a_new_blind_test=True,no_test_scoring=True,
        all_unqualified_gans_preserved_and_not_fitted=True,old_incumbents_replaced=False))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['train','predict'],required=True);args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(seeds=prev.SEEDS,folds=prev.FOLDS,profiles=PROFILES,additional_adversarial_epochs=20,
        warm_start='original class_and_moments epoch100 G/D/map weights; fresh Adam, same old LR/betas; not exact resume',
        paired_rng='same seed+26011 in each coefficient arm, reset after model construction',
        old_objectives='reconstruction2/globalmoments5/physics.2/class100/within.1; no coefficients weakened',
        temporal_D=['delta_PM25','delta_log1pDI','delta_NO2','delta_RI_proxy'],
        temporal_H=['previous_PM25','previous_PM_change','previous_log1pDI','previous_NO2'],
        temporal_groups='fixed previous PM25 <=35, (35,75], >75; never fake-current grouping',
        temporal_calibration='training eligible q_c/Neligible,c weighted moments/scales; full weighted population targets',
        temporal_loss='mean_D_error + .5*Dcov_error + .5*DHcov_error; Dweights[.4,.2,.2,.2]',
        temporal_batch_cov='unbiased n-1; min batch6; min real group20; fixed global std floors1e-5; no batch double quota weighting',
        temporal_audit='A/B full eligible census, quota-weighted population cov, independently fixed noises',
        selector='temporal candidate original gate+A qualification; old A score<=1.10 min(parent,control); timeA<=.95 min(parent,control); noise>=.5 max(parent,control); min .8 time/parent+.2 oldscore/parent, smaller coefficient tie',
        fallback='qualified continuation if old A score<=1.10 parent, timeA<=.95parent, noise>=.5parent; else preserve parent',
        bank_B='audit only; cannot reselect',final_generation='same quotas, AP rejection/domains/WS-DI-RI identities/PM training-max bound; no extra screening/real fallback',
        downstream_predictors=PREDICTORS,downstream_hgb=prev.HGB,history26_policy='previous frozen guarded per fold; same reused real-only classifier per seed across all GAN arms',
        process38_policy='fixed previous 2x2 ablation level/unit/minleaf20, not selected on current outer errors',
        synthetic_weights=SYNTHETIC_WEIGHTS,primary_weight=.25,secondary_weight=1.,
        primary_loss_contrast='temporal_1 vs continuation_control; .1 secondary; all failures shown',
        selected_workflow='training-A-only coefficient selection, same evaluation cohort; no outer winner/seed selection',
        source_sha256=prev.sha(prev.SOURCE),no_test_scoring=True,old_incumbents_replaced=False,
        limitations=['explicit GAN loss/predictor extensions, not literal patent reproduction',
            'statistical diffusion/RI proxy priors, not full chemical kinetics or conservation',
            'rolling observed-history same-day estimation','reused exploratory validation',
            'training probe histories participate in GAN learning; A/B are noise audits, not unseen data splits',
            'upstream final CTGAN fit scope unknown'])
    path=OUT/'protocol_before_training.json'
    if path.exists():assert prev.read_json(path)['protocol']==json.loads(json.dumps(protocol))
    else:prev.dump(path,dict(timestamp=stamp(),protocol=protocol))
    snapshot=OUT/'code_snapshot';snapshot.mkdir(exist_ok=True)
    for name in ['run_temporal_consistency_gan.py','temporal_consistency_losses.py','temporal_consistency_training.py',
        'run_high_concentration_optimization.py','run_peak_process_optimization.py','high_concentration_models.py',
        'full_environment_gan.py','gan_checkpoint_control.py','class_consistency_losses.py','run_experiment.py']:
        dest=snapshot/name
        if not dest.exists():shutil.copyfile(ROOT/name,dest)
    prev.dump(OUT/f'runtime_code_sha256_{args.stage}.json',{p.name:prev.sha(ROOT/p.name) for p in snapshot.iterdir()})
    torch.set_num_threads(4);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    with threadpool_limits(limits=4):
        if args.stage=='train':train_stage(device)
        else:predictor_stage()


if __name__=='__main__':main()
