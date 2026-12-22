"""Frozen natural-reference RI / sparse chemical mean GAN experiment.

Original-direction vs natural-reference RI isolates the reference distribution;
the second new arm adds reliability-weighted sparse chemical mean matching.
Fixed epoch100 comparisons are primary. Secondary A selection keeps the score
but changes RI qualification to the explicitly declared natural reference.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import shutil

import run_experiment as ex
import full_environment_gan as joint
import run_full_environment_gan as suite
import gan_checkpoint_control as control
import natural_reference_training as training
import natural_reference_losses as reference_losses
from class_consistency_losses import APClassConsistency, ClassMomentTargets
import optimize_experiment as opt
import numpy as np
import pandas as pd
import torch
import joblib

ROOT=Path(__file__).resolve().parent
OLD=ROOT/'outputs'/'class_consistency_20261013'
DESIGN=ROOT/'outputs'/'class_consistency_design_20261013'
BOOK=Path('E:/Wechatfiles/xwechat_files/LOCAL_USER/msg/file/2026-10/cities_长株潭_长沙_ctgan_imputed_anomaly.xlsx')
SEEDS=[42,2026,3407]
EPOCHS=[25,30,35,40,60,80,100]
PROFILES={'natural_reference_ri':dict(class_consistency_weight=100.,within_class_weight=.1,sparse_chemical_mean_weight=0.),
          'natural_reference_ri_sparse_means':dict(class_consistency_weight=100.,within_class_weight=.1,sparse_chemical_mean_weight=1.)}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit_natural_reference(frame,fold,quotas):
    counts=np.bincount(fold.labels,minlength=len(quotas))
    if len(frame)==0:
        return dict(natural_reference_corr_pm_ri=None,natural_reference_cov_pm_ri=None,
            natural_reference_effective_sample_size=0.,natural_reference_support_fraction=0.)
    labels=frame.requested_cluster.to_numpy(int)
    observed=np.bincount(labels,minlength=len(quotas))
    if np.any((counts>0)&(observed<=0)):
        return dict(natural_reference_corr_pm_ri=None,natural_reference_cov_pm_ri=None,
            natural_reference_effective_sample_size=0.,natural_reference_support_fraction=float(counts[observed>0].sum()/counts.sum()))
    weights=counts[labels]/observed[labels]
    weights/=weights.sum()
    pm=frame.PM25.to_numpy(float);ri=frame.RI_proxy.to_numpy(float)
    corr=control.weighted_corr(pm,ri,weights)
    return dict(natural_reference_corr_pm_ri=corr,
        natural_reference_cov_pm_ri=float(weights@((pm-weights@pm)*(ri-weights@ri))),
        natural_reference_effective_sample_size=float(1/(weights@weights)),
        natural_reference_maximum_row_weight=float(weights.max()),natural_reference_support_fraction=1.)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=ROOT/'outputs'/'natural_reference_20261014')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    old_protocol=opt.read_json(OLD/'protocol_before_training.json')['protocol']
    design=opt.read_json(DESIGN/'class_design_audit.json')
    assert design['source_sha256']==sha(ROOT/'data'/'supplied_data.csv')
    cfg=dict(old_protocol['generator_base_config'],profile='natural_reference_ri_nested_ablation',
        reconstruction_weight=2.,physics_weight=.2,class_margin_fraction=.25,
        class_moment_min_real_count=10,class_moment_min_batch_count=4,class_moment_floor_fraction=.1)
    caps={d['fold']:.5*d['real_margin_quantiles']['0.1'] for d in design['folds']}
    protocol=dict(seeds=SEEDS,folds=suite.FOLDS,profiles=PROFILES,policy='capped_inverse',ratio=.05,synthetic_weight=.25,
        generator_base_config=cfg,checkpoint_candidates=EPOCHS,primary='Fixed epoch100, original->naturalRI->naturalRI+sparsemeans nested comparisons',
        secondary='Training A only, same reconstruction1+moments5 score; calibrated RI qualification, B audit only',
        margin_caps=caps,class_margin_fraction=.25,within_real_variance_ddof=0,within_fake_variance_ddof=1,
        within_min_real_count=10,within_min_batch_count=4,original_global_moment_weight=5.,physics_weight=.2,
        correlation_threshold=.3,imbalance_threshold=.6,shared_peak_hard_bound=True,
        ri_reference='Eligible training natural class frequencies via n_c/q_c importance weights',
        minibatch_ri_estimator='Self-normalized importance weighted population covariance / fixed natural real std product',
        reference_prior='Cov(PM25,RI)>=0 in natural class frequency reference; DI<=0 remains quota distribution',
        probe_reference='After class rejection, each matched row gets n_c/n_good_c; no B reselect',
        final_reference='Each accepted row gets n_c/q_c; original unweighted gate reported separately',
        sparse_mean_fields=['MDA8','NO2'],sparse_real_count_range=[2,9],sparse_min_batch_count=2,
        sparse_reliability='n_c/10 multiplies class error after represented-sparse quota normalization',
        sparse_chemical_mean_weight=1.,added_losses_active='Adversarial only; identical20epoch warmup',
        fixed_predictors='Original RF/HGB/SVR, all20 environmental fields, same_day, no calendar',
        n_new_gans=18,maximum_new_prediction_fits=108,prior_baseline_gans_reused=9,
        primary_fit_eligibility='Complete quota and finite; all direction failures retained diagnostically',
        no_validation_used_for_calibration_or_selection=True,no_test_evaluation=True,no_hyperparameter_search=True,
        source_csv_sha256=sha(ROOT/'data'/'supplied_data.csv'),original_xlsx_sha256=sha(BOOK),
        design_audit_sha256=sha(DESIGN/'class_design_audit.json'),
        limitations=['Explicit method extension; original B<.6 not triggered',
            'Original RI global sign gate may fail; new reference success is not original patent sign success',
            'Natural reference restores class frequencies, not full time-series or chemistry distribution',
            'All classes must have positive q; final importance ESS may be low',
            'Sparse chemical means estimated from2to9real points, reliability n/10 is a fixed heuristic',
            'Shared peak bound keeps soft peak loss zero; MDA8 RI proxy remains unconfirmed',
            'Reused validation periods; no fresh independent test claim'])
    frozen=out/'protocol_before_training.json'
    if frozen.exists():
        if not args.resume:raise FileExistsError('Use fresh directory or frozen --resume.')
        if opt.read_json(frozen)['protocol']!=protocol:raise RuntimeError('Frozen settings changed.')
    else:ex.dump_json(frozen,dict(timestamp=datetime.now(timezone(timedelta(hours=8))).isoformat(),protocol=protocol))
    snapshot=out/'code_snapshot'
    if not snapshot.exists():
        snapshot.mkdir()
        for filename in ['run_natural_reference.py','natural_reference_training.py','natural_reference_losses.py',
                         'class_consistency_training.py','class_consistency_losses.py',
                         'gan_checkpoint_control.py','run_full_environment_gan.py','full_environment_gan.py',
                         'run_experiment.py','physics.py','optimization_utils.py','optimize_experiment.py']:
            shutil.copyfile(ROOT/filename,snapshot/filename)
        ex.dump_json(out/'code_sha256.json',{f.name:sha(f) for f in snapshot.iterdir()})
    metrics=pd.read_csv(out/'validation_metrics.csv',float_precision='round_trip').to_dict('records') if (out/'validation_metrics.csv').exists() else []
    qualities=pd.read_csv(out/'accepted_quality.csv').replace({np.nan:None}).to_dict('records') if (out/'accepted_quality.csv').exists() else []
    references=pd.read_csv(OLD/'reference_metrics.csv',float_precision='round_trip')
    assert len(references)==54
    references.to_csv(out/'reference_metrics.csv',index=False)
    def reference_rows(filename):
        frame=pd.read_csv(OLD/filename,float_precision='round_trip')
        frame=frame[(frame.profile=='class_and_moments')&frame.checkpoint_strategy.isin(['final','training_selected'])].copy()
        frame['profile']='original_direction_baseline';frame['source_batch']=str(OLD)
        frame['source_folder']=[str(OLD/f'fold_{r.fold}'/f'seed_{int(r.seed)}'/'class_and_moments'/r.checkpoint_strategy) for r in frame.itertuples()]
        return frame
    prior_metrics=reference_rows('validation_metrics.csv');prior_quality=reference_rows('accepted_quality.csv')
    assert len(prior_metrics)==54 and len(prior_quality)==18
    prior_metrics.to_csv(out/'reference_gan_metrics.csv',index=False)
    prior_quality.to_csv(out/'reference_gan_quality.csv',index=False)
    incumbent=ROOT/'outputs'/'gan_checkpoint_reconstruction_20261013'
    incumbent_metrics=pd.read_csv(incumbent/'validation_metrics.csv',float_precision='round_trip')
    incumbent_metrics=incumbent_metrics[(incumbent_metrics.role=='covariance_gan')&(incumbent_metrics.policy=='patent_inverse')&(incumbent_metrics.reconstruction_weight==2.)].copy()
    assert len(incumbent_metrics)==54
    incumbent_metrics['source_batch']=str(incumbent);incumbent_metrics.to_csv(out/'incumbent_inverse_R2_context.csv',index=False)
    def event(name,**values):
        line=dict(timestamp=datetime.now(timezone(timedelta(hours=8))).isoformat(),event=name,**values)
        with (out/'progress.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(line,ensure_ascii=False)+'\n')
        print(name+' '+json.dumps(values,ensure_ascii=False),flush=True)
    torch.set_num_threads(4);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data=pd.read_csv(ROOT/'data'/'supplied_data.csv',float_precision='round_trip')
    data['date']=pd.to_datetime(data.Date.astype(str),format='%Y%m%d')
    data=ex.engineer(data[data.date<=pd.Timestamp('2023-08-31')].sort_values('date').reset_index(drop=True))
    for name in suite.FOLDS:
        event('fold_preparation_started',fold=name)
        fold=suite.Fold(name,data,cfg,out/f'fold_{name}',device)
        total=round(len(fold.ids)*.05);quotas=fold.quotas('capped_inverse',total)
        old_prep=opt.read_json(OLD/f'fold_{name}'/'fold_preprocessing.json')
        prep=opt.read_json(fold.folder/'fold_preprocessing.json')
        for key in ['train_end','validation_end','n_train','n_eligible','n_validation','full_minimum','full_span','selection','clustering','primitives','predictors']:
            assert prep[key]==old_prep[key],(name,key)
        np.testing.assert_array_equal(quotas,opt.read_json(OLD/f'fold_{name}'/'quota_capped_inverse.json')['quotas'])
        ex.dump_json(fold.folder/'quota_capped_inverse.json',dict(total=total,quotas=quotas.tolist(),ap_counts=fold.counts.tolist(),eligible_counts=np.bincount(fold.labels).tolist()))
        class_loss=APClassConsistency.from_fold(fold,margin=caps[name],margin_fraction=.25).to(device)
        ex.dump_json(fold.folder/'class_consistency_calibration.json',dict(margin_cap=caps[name],
            adaptive_margins=class_loss.class_margins.detach().cpu().tolist(),real_counts=np.bincount(fold.labels).tolist(),
            margin_source='Eligible real training AP classification gaps only',min_real_count=10,min_batch_count=4,
            eligible_moment_classes=np.flatnonzero(np.bincount(fold.labels)>=10).tolist(),
            all_real_endpoints_match_AP_request=True,original_trigger=fold.cluster['expansion_triggered']))
        del class_loss
        event('fold_prepared',fold=name,total=total,margin_cap=caps[name],B=fold.cluster['B'])
        for seed in SEEDS:
            for profile, additions in PROFILES.items():
                folder=fold.folder/f'seed_{seed}'/profile
                use_cfg=dict(fold.cfg,**additions,class_margin_cap=caps[name],gan_class_probabilities=(quotas/quotas.sum()).tolist())
                if not (folder/'training_complete.json').exists():
                    event('training_started',fold=name,seed=seed,profile=profile)
                    training.train_natural_reference(fold,quotas,use_cfg,seed,folder)
                choice=opt.read_json(folder/'checkpoint_choice.json')
                # Both new losses are off during warmup; verify RNG/order equivalence.
                old_logs=pd.read_csv(OLD/f'fold_{name}'/f'seed_{seed}'/'class_and_moments'/'training_losses.csv',float_precision='round_trip')
                new_logs=pd.read_csv(folder/'training_losses.csv',float_precision='round_trip')
                numeric=[c for c in old_logs.columns if c not in ['epoch','phase']]
                warm_diff=float(np.max(np.abs(old_logs.loc[:19,numeric].to_numpy()-new_logs.loc[:19,numeric].to_numpy())))
                assert warm_diff==0,(name,seed,profile,warm_diff)
                ex.dump_json(folder/'warmup_reference_audit.json',dict(maximum_difference=warm_diff,prior_source=str(OLD)))
                generated={}
                for strategy,epoch in [('final',100),('training_selected',choice['selected_epoch'])]:
                    destination=folder/strategy;destination.mkdir(parents=True,exist_ok=True)
                    base=dict(fold=name,seed=seed,profile=profile,policy='capped_inverse',role='covariance_gan',
                        reconstruction_weight=2.,physics_weight=.2,synthetic_weight=.25,checkpoint_strategy=strategy,checkpoint_epoch=epoch,
                        class_consistency_weight=additions['class_consistency_weight'],within_class_weight=additions['within_class_weight'],
                        sparse_chemical_mean_weight=additions['sparse_chemical_mean_weight'])
                    if any(all(r.get(k)==v for k,v in base.items() if k!='checkpoint_epoch') for r in qualities):continue
                    if epoch is None:
                        frame=None;q=dict(**base,n_generated=0,passed=False,finite=False,quota_complete=False,
                            selected_checkpoint_available=False,original_physics_passed=False,reference_constraint_passed=False,
                            reason='No qualified natural-reference A training checkpoint')
                        ex.dump_json(destination/'selection_failure.json',q)
                    else:
                        if epoch not in generated:
                            g,loaded=control.load_checkpoint(folder/'checkpoints'/f'epoch_{epoch:03d}.pt',fold)
                            assert loaded==use_cfg
                            frame,completion=joint.generate_fixed_set(g,fold.mapping,fold.context,fold.ids,fold.labels,fold.counts,
                                quotas,fold.selected,fold.centers,fold.cluster,loaded,seed,device)
                            generated[epoch]=(frame,completion);del g
                        frame,completion=generated[epoch]
                        frame.to_csv(destination/'synthetic.csv',index=False);completion.to_csv(destination/'quota_completion.csv',index=False)
                        q=dict(**base,**joint.accepted_physics(frame,fold.train,total),
                            **audit_natural_reference(frame,fold,quotas),selected_checkpoint_available=True)
                        q['original_physics_passed']=q['passed']
                        q['reference_constraint_passed']=bool(q['quota_complete'] and q.get('finite',False) and q.get('domain_passed',False)
                            and q.get('corr_pm_di') is not None and q['corr_pm_di']<=0
                            and q.get('natural_reference_corr_pm_ri') is not None and q['natural_reference_corr_pm_ri']>=0
                            and q.get('peak_exceedance_rate')==0 and q.get('class_mismatch_rate')==0
                            and q.get('identity_WS_max_abs_error',1)<=1e-4 and q.get('identity_DI_max_abs_error',1)<=.02
                            and q.get('identity_RI_max_abs_error',1)<=.001 and q.get('generated_pm_std',0)>1e-6)
                    if frame is not None and q['quota_complete'] and q.get('finite',False):
                        for kind in ['rf','hgb','svr']:
                            if any(r['fold']==name and r['seed']==seed and r['profile']==profile and r['checkpoint_strategy']==strategy and r['kind']==kind for r in metrics):continue
                            existing=next((r for r in metrics if r['fold']==name and r['seed']==seed and r['profile']==profile and r['checkpoint_epoch']==epoch and r['kind']==kind),None)
                            if existing is None:
                                result,prediction,model=fold.evaluate(kind,seed,frame,.25)
                                baseline=references[(references.fold==name)&(references.seed==seed)&(references.kind==kind)&(references.role=='no_augmentation')].iloc[0].to_dict()
                                row=dict(**base,kind=kind,n_generated=len(frame),physics_passed=q['passed'],
                                    original_physics_passed=q['original_physics_passed'],reference_constraint_passed=q['reference_constraint_passed'],fit_reused=False,
                                    score=opt.validation_score(result,baseline),prediction_guard=opt.passes_guard(result,baseline),**result)
                                pd.DataFrame(dict(date=fold.validation.date.to_numpy(),observed_pm25=fold.yval,predicted_pm25=prediction)).to_csv(destination/f'predictions_{kind}.csv',index=False)
                                joblib.dump(dict(model=model,predictors=joint.PREDICTORS,task='same_day'),destination/f'predictor_{kind}.joblib')
                            else:
                                for filename in [f'predictions_{kind}.csv',f'predictor_{kind}.joblib']:
                                    shutil.copyfile(folder/existing['checkpoint_strategy']/filename,destination/filename)
                                row=dict(existing,**base,fit_reused=True,fit_reused_from_strategy=existing['checkpoint_strategy'])
                            metrics.append(row);pd.DataFrame(metrics).to_csv(out/'validation_metrics.csv',index=False)
                    qualities.append(q);pd.DataFrame(qualities).to_csv(out/'accepted_quality.csv',index=False)
                    event('generation_complete',fold=name,seed=seed,profile=profile,strategy=strategy,epoch=epoch,
                        n_generated=q['n_generated'],original_passed=q['original_physics_passed'],
                        reference_passed=q['reference_constraint_passed'],quota_complete=q['quota_complete'])
                event('profile_complete',fold=name,seed=seed,profile=profile,metric_rows=len(metrics))
        ex.dump_json(fold.folder/'fold_complete.json',dict(completed=True,new_gans=6))
    assert sha(BOOK)==protocol['original_xlsx_sha256']
    ex.dump_json(out/'natural_reference_complete.json',dict(completed=True,new_gans=18,generation_sets=len(qualities),
        prediction_rows=len(metrics),new_prediction_fits=sum(not r['fit_reused'] for r in metrics),prediction_copies=sum(r['fit_reused'] for r in metrics),
        baseline_reference_gan_rows=len(prior_metrics),baseline_reference_quality_rows=len(prior_quality),test_evaluations=0,
        original_excel_unchanged=True,source_csv_sha256=sha(ROOT/'data'/'supplied_data.csv')))
    event('experiment_complete',new_gans=18,new_fits=sum(not r['fit_reused'] for r in metrics),test_evaluations=0)


if __name__=='__main__':main()
