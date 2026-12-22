"""Frozen nested ablation for class drift and within-class contraction.

Class-only vs the exact prior physical GAN isolates the added class hinge;
class+moments vs class-only isolates the added standardized within-class term.
All primary comparisons are at epoch100, with identical secondary A selection.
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
import class_consistency_training as training
from class_consistency_losses import APClassConsistency, ClassMomentTargets
import optimize_experiment as opt
import numpy as np
import pandas as pd
import torch
import joblib

ROOT=Path(__file__).resolve().parent
OLD=ROOT/'outputs'/'capped_recon2_physics_20261013'
DESIGN=ROOT/'outputs'/'class_consistency_design_20261013'
BOOK=Path('E:/Wechatfiles/xwechat_files/LOCAL_USER/msg/file/2026-10/cities_长株潭_长沙_ctgan_imputed_anomaly.xlsx')
SEEDS=[42,2026,3407]
EPOCHS=[25,30,35,40,60,80,100]
PROFILES={'class_only':dict(class_consistency_weight=100.,within_class_weight=0.),
          'class_and_moments':dict(class_consistency_weight=100.,within_class_weight=.1)}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=ROOT/'outputs'/'class_consistency_20261013')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    old_protocol=opt.read_json(OLD/'protocol_before_training.json')['protocol']
    design=opt.read_json(DESIGN/'class_design_audit.json')
    assert design['source_sha256']==sha(ROOT/'data'/'supplied_data.csv')
    cfg=dict(old_protocol['generator_base_config'],profile='class_consistency_nested_ablation',
        reconstruction_weight=2.,physics_weight=.2,class_margin_fraction=.25,
        class_moment_min_real_count=10,class_moment_min_batch_count=4,class_moment_floor_fraction=.1)
    caps={d['fold']:.5*d['real_margin_quantiles']['0.1'] for d in design['folds']}
    protocol=dict(seeds=SEEDS,folds=suite.FOLDS,profiles=PROFILES,policy='capped_inverse',ratio=.05,synthetic_weight=.25,
        generator_base_config=cfg,checkpoint_candidates=EPOCHS,primary='Fixed epoch100 nested loss comparisons',
        secondary='Same seven-epoch A-only selector as previous capped study; unchanged reconstruction1+moments5 score and physical guards; B audit only',
        class_hinge='100*mean(relu(max_wrong_similarity-requested_similarity+class_margin)^2)',
        classifier='Same AP Gaussian PM25 difference times cosine of selected normalized environmental features',
        class_margin_rule='min(.5*p10(training eligible positive requested-vs-other margin), .25*exemplar achievable margin)',
        margin_caps=caps,class_margin_fraction=.25,
        within_class_loss='Quota-renormalized mean and std matching on all21 normalized fields; means/global eligible std; std/max(class population std,.1*global std,1e-5)',
        within_real_variance_ddof=0,within_fake_variance_ddof=1,within_min_real_count=10,within_min_batch_count=4,
        added_losses_active='Adversarial phase only; same first20 supervised epochs',
        original_global_moment_weight=5.,physics_weight=.2,shared_peak_hard_bound=True,
        fixed_predictors='Original RF/HGB/SVR, all20 environmental fields, same_day, no calendar',
        n_new_gans=18,maximum_new_prediction_fits=108,
        prior_baseline_gans_reused=9,prior_baseline_selection_candidates=EPOCHS,
        primary_fit_eligibility='Complete quota and finite; physical-sign failure retained diagnostically',
        no_validation_used_for_calibration_or_selection=True,no_test_evaluation=True,no_hyperparameter_search=True,
        source_csv_sha256=sha(ROOT/'data'/'supplied_data.csv'),original_xlsx_sha256=sha(BOOK),
        design_audit_sha256=sha(DESIGN/'class_design_audit.json'),
        limitations=['Extension beyond disclosure; original B threshold does not trigger augmentation',
            'MDA8 used as RI proxy; global covariance is a prior, not chemical conservation',
            'Reused validation dates, no independent blind-test claim',
            'Exact full class moments may conflict with quota-weighted global RI sign; class moments are soft and sparse classes excluded',
            'Matching unbiased variance then taking sqrt leaves finite-batch std bias',
            'Peak soft loss remains zero because common hard peak bound',
            'Upstream supplied-data CTGAN scope unknown'])
    frozen=out/'protocol_before_training.json'
    if frozen.exists():
        if not args.resume:raise FileExistsError('Use fresh directory or frozen --resume.')
        if opt.read_json(frozen)['protocol']!=protocol:raise RuntimeError('Frozen settings changed.')
    else:ex.dump_json(frozen,dict(timestamp=datetime.now(timezone(timedelta(hours=8))).isoformat(),protocol=protocol))
    snapshot=out/'code_snapshot'
    if not snapshot.exists():
        snapshot.mkdir()
        for filename in ['run_class_consistency.py','class_consistency_training.py','class_consistency_losses.py',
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
        frame=frame[(frame.physics_weight==.2)&frame.checkpoint_strategy.isin(['final','dense_selected'])].copy()
        frame['profile']='baseline';frame['source_batch']=str(OLD)
        frame['source_folder']=[str(OLD/f'fold_{r.fold}'/f'seed_{int(r.seed)}'/'capped_inverse'/'recon_2'/'physics_0.2'/r.checkpoint_strategy) for r in frame.itertuples()]
        frame['checkpoint_strategy']=frame.checkpoint_strategy.replace({'dense_selected':'training_selected'})
        return frame
    prior_metrics=reference_rows('validation_metrics.csv');prior_quality=reference_rows('accepted_quality.csv')
    assert len(prior_metrics)==51 and len(prior_quality)==18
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
                    training.train_with_consistency(fold,quotas,use_cfg,seed,folder)
                choice=opt.read_json(folder/'checkpoint_choice.json')
                # Both new losses are off during warmup; verify RNG/order equivalence.
                old_logs=pd.read_csv(OLD/f'fold_{name}'/f'seed_{seed}'/'capped_inverse'/'recon_2'/'physics_0.2'/'training_losses.csv',float_precision='round_trip')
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
                        class_consistency_weight=additions['class_consistency_weight'],within_class_weight=additions['within_class_weight'])
                    if any(all(r.get(k)==v for k,v in base.items() if k!='checkpoint_epoch') for r in qualities):continue
                    if epoch is None:
                        frame=None;q=dict(**base,n_generated=0,passed=False,finite=False,quota_complete=False,
                            selected_checkpoint_available=False,reason='No qualified A training checkpoint')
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
                        q=dict(**base,**joint.accepted_physics(frame,fold.train,total),selected_checkpoint_available=True)
                    if frame is not None and q['quota_complete'] and q.get('finite',False):
                        for kind in ['rf','hgb','svr']:
                            if any(r['fold']==name and r['seed']==seed and r['profile']==profile and r['checkpoint_strategy']==strategy and r['kind']==kind for r in metrics):continue
                            existing=next((r for r in metrics if r['fold']==name and r['seed']==seed and r['profile']==profile and r['checkpoint_epoch']==epoch and r['kind']==kind),None)
                            if existing is None:
                                result,prediction,model=fold.evaluate(kind,seed,frame,.25)
                                baseline=references[(references.fold==name)&(references.seed==seed)&(references.kind==kind)&(references.role=='no_augmentation')].iloc[0].to_dict()
                                row=dict(**base,kind=kind,n_generated=len(frame),physics_passed=q['passed'],fit_reused=False,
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
                        n_generated=q['n_generated'],passed=q['passed'],quota_complete=q['quota_complete'])
                event('profile_complete',fold=name,seed=seed,profile=profile,metric_rows=len(metrics))
        ex.dump_json(fold.folder/'fold_complete.json',dict(completed=True,new_gans=6))
    assert sha(BOOK)==protocol['original_xlsx_sha256']
    ex.dump_json(out/'class_consistency_complete.json',dict(completed=True,new_gans=18,generation_sets=len(qualities),
        prediction_rows=len(metrics),new_prediction_fits=sum(not r['fit_reused'] for r in metrics),prediction_copies=sum(r['fit_reused'] for r in metrics),
        baseline_reference_gan_rows=len(prior_metrics),baseline_reference_quality_rows=len(prior_quality),test_evaluations=0,
        original_excel_unchanged=True,source_csv_sha256=sha(ROOT/'data'/'supplied_data.csv')))
    event('experiment_complete',new_gans=18,new_fits=sum(not r['fit_reused'] for r in metrics),test_evaluations=0)


if __name__=='__main__':main()
