"""Accepted-set context diagnostics and a reviewable, unpromoted result bundle."""
from pathlib import Path
import zipfile
import run_temporal_consistency_gan as run
import numpy as np
import pandas as pd

OUT=run.OUT;REPORT=OUT/'report'


def accepted_context_bias():
    rows=[]
    for fold in run.prev.FOLDS:
        data=run.load_training_prefix(run.prev.FOLDS[fold][0])
        for seed in run.prev.SEEDS:
            base=OUT/f'fold_{fold}'/f'seed_{seed}'
            for profile in ['parent_epoch100']+list(run.PROFILES):
                path=base/profile/'synthetic.csv'
                fake=pd.read_csv(path,float_precision='round_trip')
                fake[run.joint.FULL_NAMES]=fake[run.joint.FULL_NAMES].astype(np.float32)
                ids=fake.context_id.to_numpy(int);real=data.iloc[ids].reset_index(drop=True)
                previous=data.iloc[ids-1].reset_index(drop=True)
                masks={'all':np.ones(len(fake),bool),'generated_pm_gt75':fake.PM25.to_numpy()>75,
                       'real_endpoint_pm_gt75':real.PM25.to_numpy()>75,
                       'previous_pm_gt75':previous.PM25.to_numpy()>75}
                for group,mask in masks.items():
                    for variable in ['PM25','DI','BLH','WS','NO2','RI_proxy']:
                        f=fake.loc[mask,variable].to_numpy(float);r=real.loc[mask,variable].to_numpy(float)
                        e=f-r
                        rows.append(dict(fold=fold,seed=seed,profile=profile,group=group,variable=variable,
                            n=int(mask.sum()),unique_contexts=int(np.unique(ids[mask]).size),
                            mean_paired_difference=float(e.mean()) if len(e) else None,
                            paired_rmse=float(np.sqrt(np.mean(e*e))) if len(e) else None,
                            fake_std=float(f.std(ddof=0)) if len(f) else None,
                            matched_real_std=float(r.std(ddof=0)) if len(r) else None,
                            std_ratio=float(f.std(ddof=0)/r.std(ddof=0)) if len(r) and r.std(ddof=0)>1e-12 else None,
                            original_gate_passed=run.prev.read_json(base/profile/'quality.json')['passed']))
    folder=OUT/'diagnostics';folder.mkdir(exist_ok=True)
    table=pd.DataFrame(rows);table.to_csv(folder/'accepted_context_bias.csv',index=False)
    summary=table.groupby(['fold','profile','group','variable'],sort=False).agg(
        n_seeds=('seed','nunique'),mean_paired_difference=('mean_paired_difference','mean'),
        paired_rmse=('paired_rmse','mean'),std_ratio=('std_ratio','mean')).reset_index()
    summary.to_csv(folder/'accepted_context_bias_three_seed.csv',index=False)
    run.prev.dump(folder/'accepted_context_bias_audit.json',dict(scope='accepted generated endpoints and their matched real TRAINING endpoints',
        rows=len(table),same_context_reference=True,raw_float32_restored=True,current_y_groups_diagnostic_only=True,
        selection_unchanged=True,no_test_or_validation_targets_loaded=True,no_new_fits=True))


def candidate_index():
    frozen=run.prev.read_json(OUT/'generator_selection_frozen.json');rows=[]
    for selected in frozen['decisions']:
        fold,seed,profile=[selected[k] for k in ['fold','seed','selected']]
        base=OUT/f'fold_{fold}'/f'seed_{seed}'
        checkpoint=run.OLD/f'fold_{fold}'/f'seed_{seed}'/'class_and_moments/checkpoints/epoch_100.pt' if profile=='parent_epoch100' else base/profile/'checkpoint.pt'
        q=run.prev.read_json(base/profile/'quality.json');assert q['passed']
        predictors=[]
        for name in run.PREDICTORS:
            folder=base/'predictors/training_selected/weight_0.25'/name
            predictors.append(dict(name=name,model=str(folder/'predictor.joblib'),
                model_sha256=run.prev.sha(folder/'predictor.joblib'),predictions=str(folder/'predictions.csv'),
                predictions_sha256=run.prev.sha(folder/'predictions.csv')))
        rows.append(dict(fold=fold,seed=seed,generator_profile=profile,checkpoint=str(checkpoint),
            checkpoint_sha256=run.prev.sha(checkpoint),original_generator_gate_passed=True,
            synthetic=str(base/profile/'synthetic.csv'),predictors=predictors))
    run.prev.dump(OUT/'research_candidate_index.json',dict(status='research_candidate_only',
        previous_incumbents_replaced=False,A_only_selection=True,B_never_selects=True,
        primary_predictor='history26_guarded',secondary_predictor='process38_level_unit',
        synthetic_weight=.25,information='same-day environment + observed history through t-1',
        not_a_new_blind_test=True,candidates=rows))


def package():
    assert run.prev.read_json(OUT/'integrity_audit.json')['verified']
    assert run.prev.read_json(REPORT/'report_integrity_audit.json')['status']=='passed'
    selection_audit=run.prev.read_json(OUT/'diagnostics/independent_generator_selection_audit.json')
    assert selection_audit['verified']
    top=Path('时序约束GAN优化结果_20261014');files={}
    for folder,label in [(REPORT,'结果与图'),(OUT/'diagnostics','生成诊断与核验')]:
        for p in folder.rglob('*'):
            if p.is_file():files[str(top/label/p.relative_to(folder))]=p
    for p in OUT.glob('*'):
        if p.is_file() and p.suffix in ['.csv','.json','.md']:files[str(top/'数据与协议'/p.name)]=p
    for fold in run.prev.FOLDS:
        folder=OUT/f'fold_{fold}'
        for name in ['training_prefix_audit.json','temporal_moment_targets.json']:
            files[str(top/'训练诊断'/fold/name)]=folder/name
        for seed in run.prev.SEEDS:
            for profile in ['parent_epoch100']+list(run.PROFILES):
                for p in (folder/f'seed_{seed}'/profile).glob('*'):
                    if p.is_file() and p.suffix in ['.csv','.json']:
                        files[str(top/'训练诊断'/fold/f'seed_{seed}'/profile/p.name)]=p
    for name in ['run_temporal_consistency_gan.py','temporal_consistency_training.py','temporal_consistency_losses.py',
        'report_temporal_consistency_gan.py','verify_temporal_consistency_gan.py','audit_temporal_generator_selection.py',
        'finalize_temporal_consistency_results.py','run_high_concentration_optimization.py','run_peak_process_optimization.py',
        'high_concentration_models.py','peak_process_models.py','full_environment_gan.py','class_consistency_losses.py',
        'gan_checkpoint_control.py','run_experiment.py']:
        p=run.ROOT/name
        if p.exists():files[str(top/'本轮脚本'/name)]=p
    for candidate in run.prev.read_json(OUT/'research_candidate_index.json')['candidates']:
        folder=top/'保留研究候选'/candidate['fold']/f'seed_{candidate["seed"]}'
        files[str(folder/'generator.pt')]=Path(candidate['checkpoint'])
        files[str(folder/'synthetic.csv')]=Path(candidate['synthetic'])
        for prediction in candidate['predictors']:
            for key,name in [('model','predictor.joblib'),('predictions','predictions.csv')]:
                files[str(folder/prediction['name']/name)]=Path(prediction[key])
    manifest=dict(status='verified',new_GAN_warm_starts=27,continuation_controls=9,temporal_arms=18,
        A_selection=True,B_selection=False,old_incumbents_replaced=False,
        figures_visually_reviewed=[p.name for p in (REPORT/'figures').glob('*.png')],
        sha256={name:run.prev.sha(p) for name,p in files.items()})
    run.prev.dump(OUT/'delivery_manifest.json',manifest)
    files[str(top/'数据与协议/delivery_manifest.json')]=OUT/'delivery_manifest.json'
    delivery=run.ROOT.parent/'时序约束GAN优化结果_20261014.zip'
    with zipfile.ZipFile(delivery,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name,p in sorted(files.items()):z.write(p,arcname=name)
    with zipfile.ZipFile(delivery) as z:assert z.testzip() is None
    print(delivery)


if __name__=='__main__':
    assert run.prev.read_json(OUT/'experiment_complete.json')['completed']
    accepted_context_bias();candidate_index();print('saved accepted context diagnostics and unpromoted candidate index')
