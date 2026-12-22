"""Frozen cap-quota / low-reconstruction / covariance study.

Fixed epoch 100 is the primary loss ablation. Training-only sparse and dense
selectors are secondary diagnostics; covariance guards are identical in both
loss arms, so their selected populations cannot identify a pure loss effect.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import shutil

import gan_checkpoint_control as control
import full_environment_gan as joint
import run_full_environment_gan as suite
import run_experiment as ex
import optimize_experiment as opt
import numpy as np
import pandas as pd
import torch
import joblib

ROOT = Path(__file__).resolve().parent
SEEDS = [42, 2026, 3407]
SPARSE = [40, 60, 80, 100]
DENSE = [25, 30, 35, 40, 60, 80, 100]
BOOK = Path('E:/Wechatfiles/xwechat_files/LOCAL_USER/msg/file/2026-10/cities_长株潭_长沙_ctgan_imputed_anomaly.xlsx')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select_epochs(records, candidates):
    selected = control.choose_checkpoint([r for r in records if r['epoch'] in candidates])
    return None if selected is None else selected['epoch']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT/'outputs'/'capped_recon2_physics_20261013')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    reference = ROOT/'outputs'/'full_environment_gan_20261013'
    previous = ROOT/'outputs'/'gan_checkpoint_reconstruction_20261013'
    cfg = opt.read_json(previous/'protocol_before_training.json')['protocol']['generator_base_config']
    cfg = dict(cfg, profile='capped_recon2_paired_covariance', reconstruction_weight=2.)
    protocol = dict(seeds=SEEDS, folds=suite.FOLDS, policy='capped_inverse', cap_multiplier=3.,
        ratio=.05, synthetic_weight=.25, reconstruction_weight=2., moment_weight=5.,
        physics_weights=[0., .2], shared_hard_bounds_and_peak_weight=.2,
        checkpoint_candidates=DENSE, primary='Fixed epoch100 paired loss and quota comparisons',
        secondary_sparse_candidates=SPARSE, secondary_dense_candidates=DENSE,
        selector='Same training-only A reconstruction1+moments5 score and domain/DI/RI guards in both arms; B audit never reselects',
        primary_prediction_eligibility='Complete class quotas and finite values; failed covariance sign is explicitly diagnostic, never a deployable candidate',
        selected_prediction_eligibility='Same complete/finite condition; preserve selection and physical failures',
        final_control_scope='Isolates DI/RI soft-loss addition given shared domain/peak algebra and class matching, not all possible physics',
        fixed_predictors='Original RF/HGB/SVR parameters; all20 environmental features; same_day; no calendar',
        reuse_references='Full-environment exact noaug and capped-bootstrap weight.25, verified train preprocessing/cohort/quotas',
        inverse_reference='Previous inverse recon2 at final and sparse-selected, identical four sparse epochs',
        no_hyperparameter_search=True, no_test_evaluation=True, expected_new_gans=18,
        maximum_new_prediction_fits=162, source_csv_sha256=sha(ROOT/'data'/'supplied_data.csv'),
        original_xlsx_sha256=sha(BOOK), generator_base_config=cfg,
        limitations=['Forced augmentation extension; original B does not trigger in any fold',
            'Reused validation dates, not an independent blind test', 'RI=NO2+MDA8 remains a proxy',
            'Global covariance signs are prescribed priors, not mechanistic chemical conservation',
            'Hard peak bound makes peak soft penalty zero in both arms',
            'Selected-arm physics gates can change which checkpoints are available; primary fixed100 comparison takes precedence',
            'Supplied final-data upstream CTGAN scope unknown'])
    frozen = out/'protocol_before_training.json'
    if frozen.exists():
        if not args.resume: raise FileExistsError('Choose a fresh output or resume the frozen run.')
        if opt.read_json(frozen)['protocol'] != protocol: raise RuntimeError('Frozen settings changed.')
    else:
        ex.dump_json(frozen, dict(timestamp=datetime.now(timezone(timedelta(hours=8))).isoformat(), protocol=protocol))
    snapshot = out/'code_snapshot'
    if not snapshot.exists():
        snapshot.mkdir()
        for name in ['run_capped_recon2_physics.py', 'gan_checkpoint_control.py', 'full_environment_gan.py',
                     'run_experiment.py', 'run_full_environment_gan.py', 'optimize_experiment.py', 'optimization_utils.py', 'physics.py']:
            shutil.copyfile(ROOT/name, snapshot/name)
        ex.dump_json(out/'code_sha256.json', {p.name:sha(p) for p in snapshot.iterdir()})
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # Extra probes are RNG-isolated; primary fixed100/sparse results remain comparable.
    control.CANDIDATE_EPOCHS = list(DENSE)
    ref = pd.read_csv(reference/'validation_metrics.csv', float_precision='round_trip')
    ref = ref[(ref.role=='no_augmentation') | ((ref.policy=='capped_inverse')&(ref.role=='bootstrap')&(ref.synthetic_weight==.25))].copy()
    assert len(ref)==54 and not ref.duplicated(['fold','seed','role','kind']).any()
    ref['source_batch'] = str(reference)
    ref.to_csv(out/'reference_metrics.csv', index=False)
    old = pd.read_csv(previous/'validation_metrics.csv', float_precision='round_trip')
    old = old[(old.policy=='patent_inverse')&(old.reconstruction_weight==2.)&(old.role=='covariance_gan')].copy()
    assert len(old)==54
    old['source_batch'] = str(previous)
    old.to_csv(out/'inverse_recon2_reference_metrics.csv', index=False)
    metrics = pd.read_csv(out/'validation_metrics.csv', float_precision='round_trip').to_dict('records') if (out/'validation_metrics.csv').exists() else []
    quality = pd.read_csv(out/'accepted_quality.csv').replace({np.nan:None}).to_dict('records') if (out/'accepted_quality.csv').exists() else []
    reference_checks = []
    def event(name, **fields):
        record = dict(timestamp=datetime.now(timezone(timedelta(hours=8))).isoformat(), event=name, **fields)
        with (out/'progress.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, ensure_ascii=False)+'\n')
        print(name+' '+json.dumps(fields, ensure_ascii=False), flush=True)
    data = pd.read_csv(ROOT/'data'/'supplied_data.csv', float_precision='round_trip')
    data['date'] = pd.to_datetime(data.Date.astype(str), format='%Y%m%d')
    data = ex.engineer(data[data.date<=pd.Timestamp('2023-08-31')].sort_values('date').reset_index(drop=True))
    for name in suite.FOLDS:
        event('fold_preparation_started', fold=name)
        fold = suite.Fold(name, data, cfg, out/f'fold_{name}', device)
        total = round(len(fold.ids)*.05); quotas = fold.quotas('capped_inverse', total)
        original_quotas = fold.quotas('patent_inverse', total)
        old_prep = opt.read_json(reference/f'fold_{name}'/'fold_preprocessing.json')
        new_prep = opt.read_json(fold.folder/'fold_preprocessing.json')
        for key in ['train_end','validation_end','n_train','n_eligible','n_validation','full_minimum','full_span','selection','clustering','primitives','predictors']:
            assert new_prep[key]==old_prep[key], f'Reference cohort mismatch: {name}/{key}'
        np.testing.assert_array_equal(quotas, opt.read_json(reference/f'fold_{name}'/'quota_capped_inverse.json')['quotas'])
        ex.dump_json(fold.folder/'quota_capped_inverse.json', dict(total=total, quotas=quotas.tolist(),
            inverse_quotas=original_quotas.tolist(), ap_counts=fold.counts.tolist(), eligible_counts=np.bincount(fold.labels).tolist(),
            maximum_class_share=float(quotas.max()/total), inverse_maximum_class_share=float(original_quotas.max()/total),
            real_distribution=fold.real_diagnostics(quotas)))
        reference_checks.append(dict(fold=name, preprocessing_and_quota_exact_match=True, reference_metric_rows=int((ref.fold==name).sum())))
        ex.dump_json(out/'reference_cohort_checks.json', reference_checks)
        event('fold_prepared', fold=name, n_train=len(fold.ids), total=total, B=fold.cluster['B'], cap_max=int(quotas.max()), inverse_max=int(original_quotas.max()))
        for seed in SEEDS:
            for coefficient in [0., .2]:
                role = 'no_covariance' if coefficient==0 else 'covariance_gan'
                folder = fold.folder/f'seed_{seed}'/'capped_inverse'/'recon_2'/f'physics_{coefficient:g}'
                use_cfg = dict(fold.cfg, physics_weight=coefficient, reconstruction_weight=2., gan_class_probabilities=(quotas/quotas.sum()).tolist())
                if not (folder/'training_complete.json').exists():
                    event('training_started', fold=name, seed=seed, physics_weight=coefficient)
                    control.train_with_checkpoints(fold, quotas, use_cfg, seed, folder)
                records = opt.read_json(folder/'probe_A_scores.json')
                epochs = dict(final=100, sparse_selected=select_epochs(records, SPARSE), dense_selected=select_epochs(records, DENSE))
                ex.dump_json(folder/'selection_choices.json', dict(epochs=epochs, sparse_candidates=SPARSE, dense_candidates=DENSE,
                    selection_uses_A_only=True, B_does_not_reselect=True, validation_not_used=True, primary='final'))
                generated = {}
                for strategy, epoch in epochs.items():
                    dest = folder/strategy; dest.mkdir(parents=True, exist_ok=True)
                    base = dict(fold=name, seed=seed, policy='capped_inverse', role=role, reconstruction_weight=2.,
                        physics_weight=coefficient, synthetic_weight=.25, checkpoint_strategy=strategy, checkpoint_epoch=epoch)
                    q = next((r for r in quality if all(r.get(k)==v for k,v in base.items() if k!='checkpoint_epoch')), None)
                    if q is not None:
                        continue
                    if epoch is None:
                        q = dict(**base, n_generated=0, passed=False, finite=False, quota_complete=False,
                            selected_checkpoint_available=False, reason='No A-qualified checkpoint in frozen candidate set')
                        ex.dump_json(dest/'selection_failure.json', q)
                        frame = None
                    else:
                        if epoch not in generated:
                            g, loaded_cfg = control.load_checkpoint(folder/'checkpoints'/f'epoch_{epoch:03d}.pt', fold)
                            assert loaded_cfg==use_cfg
                            frame, completion = joint.generate_fixed_set(g, fold.mapping, fold.context, fold.ids, fold.labels,
                                fold.counts, quotas, fold.selected, fold.centers, fold.cluster, loaded_cfg, seed, device)
                            generated[epoch] = (frame, completion, strategy)
                            del g
                        frame, completion, first_strategy = generated[epoch]
                        frame.to_csv(dest/'synthetic.csv', index=False)
                        completion.to_csv(dest/'quota_completion.csv', index=False)
                        q = dict(**base, **joint.accepted_physics(frame, fold.train, total), selected_checkpoint_available=True,
                            data_reused_from_strategy=None if first_strategy==strategy else first_strategy)
                    # Final incomplete/nonphysical data are retained and explicitly flagged.
                    if frame is not None and q['quota_complete'] and q.get('finite', False):
                        for kind in ['rf','hgb','svr']:
                            reused = next((r for r in metrics if r['fold']==name and r['seed']==seed and r['physics_weight']==coefficient
                                and r['checkpoint_epoch']==epoch and r['kind']==kind), None)
                            if reused is None:
                                result, prediction, model = fold.evaluate(kind, seed, frame, .25)
                                baseline = ref[(ref.fold==name)&(ref.seed==seed)&(ref.role=='no_augmentation')&(ref.kind==kind)].iloc[0].to_dict()
                                row = dict(**base, kind=kind, n_generated=len(frame), physics_passed=q['passed'], fit_reused=False,
                                    score=opt.validation_score(result, baseline), prediction_guard=opt.passes_guard(result, baseline), **result)
                                pd.DataFrame(dict(date=fold.validation.date.to_numpy(), observed_pm25=fold.yval,
                                    predicted_pm25=prediction)).to_csv(dest/f'predictions_{kind}.csv', index=False)
                                joblib.dump(dict(model=model, predictors=joint.PREDICTORS, task='same_day'), dest/f'predictor_{kind}.joblib')
                            else:
                                source = folder/reused['checkpoint_strategy']
                                for filename in [f'predictions_{kind}.csv', f'predictor_{kind}.joblib']:
                                    shutil.copyfile(source/filename, dest/filename)
                                row = dict(reused, **base, physics_passed=q['passed'], fit_reused=True,
                                    fit_reused_from_strategy=reused['checkpoint_strategy'])
                            metrics.append(row)
                            pd.DataFrame(metrics).to_csv(out/'validation_metrics.csv', index=False)
                    quality.append(q); pd.DataFrame(quality).to_csv(out/'accepted_quality.csv', index=False)
                    event('generation_complete', fold=name, seed=seed, physics_weight=coefficient, strategy=strategy,
                        epoch=epoch, n_generated=q['n_generated'], passed=q['passed'], quota_complete=q['quota_complete'])
                event('profile_complete', fold=name, seed=seed, physics_weight=coefficient, metric_rows=len(metrics))
        ex.dump_json(fold.folder/'fold_complete.json', dict(completed=True, new_gans=6))
    assert sha(BOOK)==protocol['original_xlsx_sha256']
    ex.dump_json(out/'capped_recon2_physics_complete.json', dict(completed=True, new_gans=18,
        generation_sets=len(quality), prediction_rows=len(metrics), new_prediction_fits=sum(not r['fit_reused'] for r in metrics),
        prediction_copies=sum(r['fit_reused'] for r in metrics), reference_rows=len(ref), test_evaluations=0,
        original_excel_unchanged=True, source_csv_sha256=sha(ROOT/'data'/'supplied_data.csv')))
    event('experiment_complete', metric_rows=len(metrics), new_fits=sum(not r['fit_reused'] for r in metrics), test_evaluations=0)


if __name__=='__main__':
    main()
