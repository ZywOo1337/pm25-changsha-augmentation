"""Fixed endpoint-HGB / shared-bank augmentation mechanism experiment.

No GAN fitting and no inner or outer tuning. Reuse the nine fixed epoch100
physics_0 checkpoints. The local numeric CSV read ends at 2023-08-31.
"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import argparse
import ast
import hashlib
import json
import shutil
import time

import run_experiment as ex  # sklearn before torch on this workstation
import full_environment_gan as joint
import augmentation_mechanism_generation_20261016 as generation
import numpy as np
import pandas as pd
import torch
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/augmentation_mechanism_20261016'
SOURCE = ROOT / 'data/supplied_data.csv'
OLD = ROOT / 'outputs/capped_recon2_physics_20261013'
REFERENCE = ROOT / 'outputs/full_environment_gan_20261013'
FOLDS = {'main': ('2022-02-28', '2023-08-31'),
         'historical_2020': ('2020-02-29', '2021-02-28'),
         'historical_2021': ('2021-02-28', '2022-02-28')}
SEEDS = (42, 2026, 3407)
ARMS = ('R', 'B', 'G', 'G_S')
PARAMETERS = dict(loss='squared_error', max_iter=200, learning_rate=.05,
                  max_leaf_nodes=15, min_samples_leaf=20,
                  l2_regularization=1., early_stopping=False)
SOURCES, FITS, METRICS, PAIRS, CONTROLS = {}, [], [], [], []


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path = Path(path).resolve()
    digest = sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)] == digest, path
    SOURCES[str(path)] = digest
    return path


def js(path):
    return json.loads(track(path).read_text(encoding='utf-8'))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
        allow_nan=False), encoding='utf-8')


def array_sha(value):
    a = np.ascontiguousarray(value)
    return hashlib.sha256(a.tobytes()).hexdigest()


def event(name, **fields):
    row = dict(time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
               event=name, **fields)
    with (OUT / 'progress.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps(row, ensure_ascii=False), flush=True)


def read_known_data():
    # Obtain the safe numeric prefix length from previously frozen cohort metadata.
    preps = {f: js(OLD / f'fold_{f}/fold_preprocessing.json') for f in FOLDS}
    nrows = max(int(p['n_train']) + int(p['n_validation']) for p in preps.values())
    frame = pd.read_csv(track(SOURCE), nrows=nrows, float_precision='round_trip')
    frame['date'] = pd.to_datetime(frame.Date.astype(str), format='%Y%m%d')
    assert len(frame) == nrows and str(frame.date.iloc[-1].date()) == '2023-08-31'
    assert frame.date.diff().iloc[1:].eq(pd.Timedelta(days=1)).all()
    frame = ex.engineer(frame)
    frame['observed_lag1'] = frame.PM25.shift(1)
    assert np.isfinite(frame[joint.FULL_NAMES].to_numpy(float)).all()
    return frame, preps, nrows


def protocol():
    return dict(date='2026-10-16', experiment='fixed endpoint HGB, shared-bank set screening',
        folds=FOLDS, seeds=SEEDS, arms=ARMS, input_names=joint.PREDICTORS,
        target='same-day PM25 endpoint; all eligible training rows',
        parameters=PARAMETERS, synthetic_weight=.25, ratio=.05,
        generated_budget='frozen capped_inverse quotas in source folds',
        real_weights='one for every real row in every arm',
        R='real rows', B='real plus class-quota matched bootstrap, RNG seed+811',
        G='real plus first basic-qualified shared bank from physics_0 epoch100 GAN',
        G_S='same G plus first shared bank additionally passing global DI/RI sign gates',
        bank_count_cap=20, bank_seed='seed + 1000003*bank_id, bank IDs 0..19',
        generation_internal_rng='same original generate_fixed_set offset +811',
        stop_generation='after first G and G_S both found; never retry after max banks',
        stage_order='all nine generation selections frozen before any HGB fit or validation prediction',
        common_basic='complete AP quota, finite, domain, derived identities, train PM upper bound, nondegenerate PM',
        S_only='whole-set corr(PM25,DI)<=0 and corr(PM25,RI_proxy)>=0',
        screening_scope='candidate-set rejection, not individual-day causal signs or new training loss',
        shared_constraints='hard domain, PM bound and derived identities already embedded in both G and G_S',
        G_generator_source='capped_recon2_physics_20261013/physics_0/checkpoints/epoch_100.pt',
        generator_device='cuda if available, matching source generation; bank0 bitwise reproduction required',
        G_physics_training_weight=0., G_reconstruction_weight=2., G_moment_weight=5.,
        new_GAN_fits=0, checkpoint_or_hyperparameter_selection=False,
        max_HGB_fits=36, R_seeds='three actual fits, potentially identical deterministic predictions; not independent datasets',
        selected_bank_metadata_not_predictors=True, no_calendar_or_PM_history_in_predictor=True,
        no_classifiers_rise_heads_mixing_or_posthoc_calibration=True,
        failure_policy='save all incomplete/invalid banks; missing arm not fitted or imputed; keep R/B and available G',
        contrasts=['B-R','G-B','G_S-G'], complete_pair_reporting=True,
        descriptive_guards='all and clean RMSE point estimates nonworse; then high RMSE improvement; not a formal noninferiority test',
        no_method_adoption_or_outer_reselection=True,
        data_scope='supplied final imputed data; downstream temporal split only',
        task='same-day estimation, current environment available',
        inference='20 environment fields, no current PM25, current phase or candidate/cluster/context labels',
        exploratory_validation=True, no_new_blind_test=True,
        inner_generator_validation=False,
        reused_GANs='fitted to each entire outer training prefix; cannot be used for leakage-free inner folds',
        no_numeric_parse_after_20230831=True,
        physical_proxy_limit='DI/RI covariance priors, not transport/chemical conservation',
        patent_limit='forced augmentation extension; original imbalance trigger does not fire',
        original_pipeline_reference='affine_composition delta_q75 remains contextual, not a matched 20-feature contrast')


def snapshot():
    folder = OUT / 'code_snapshot'
    folder.mkdir()
    pending, seen = [Path(__file__).resolve()], set()
    while pending:
        p = pending.pop().resolve()
        if p in seen:
            continue
        seen.add(p)
        track(p)
        shutil.copy2(p, folder / p.name)
        for node in ast.walk(ast.parse(p.read_text(encoding='utf-8-sig'))):
            imports = [x.name for x in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            for name in imports:
                local = ROOT / (name.split('.')[0] + '.py')
                if local.is_file() and local.resolve() not in seen:
                    pending.append(local)
    dump(OUT / 'code_snapshot_hashes.json', {str(p):sha(p) for p in sorted(seen)})


def metrics(frame, pred, fast):
    y = frame.PM25.to_numpy(float)
    error = pred-y
    delta = y-frame.observed_lag1.to_numpy(float)
    high, clean = y > 75, y <= 75
    result = dict(n=len(y), n_high=int(high.sum()), n_clean=int(clean.sum()),
        rmse_all=float(np.sqrt(np.mean(error**2))), mae=float(np.mean(abs(error))),
        r2=float(r2_score(y,pred)), false_alarm_count=int(((pred>75)&clean).sum()),
        missed_high_count=int(((pred<=75)&high).sum()))
    for name, mask in [('high',high), ('clean',clean), ('gt115',y>115),
                       ('gt150',y>150), ('high_rise',high&(delta>0)),
                       ('high_fall',high&(delta<0)), ('high_fast',high&(delta>=fast))]:
        e = error[mask]
        result['n_'+name] = int(mask.sum())
        result['rmse_'+name] = float(np.sqrt(np.mean(e**2))) if len(e) else None
        result['bias_'+name] = float(e.mean()) if len(e) else None
        result['mae_'+name] = float(abs(e).mean()) if len(e) else None
    result['below_fraction_high'] = float((pred[high] < y[high]).mean())
    tp = int(((pred>75)&high).sum())
    result['pollution_precision'] = tp/max(tp+result['false_alarm_count'],1)
    result['pollution_recall'] = tp/max(int(high.sum()),1)
    observed_peak, predicted_peak = int(y.argmax()), int(pred.argmax())
    result.update(peak_date=str(frame.date.iloc[observed_peak].date()),
        peak_observed=float(y[observed_peak]), peak_prediction=float(pred[observed_peak]),
        maximum_prediction=float(pred[predicted_peak]),
        maximum_prediction_date=str(frame.date.iloc[predicted_peak].date()),
        global_peak_date_offset_days=int((frame.date.iloc[predicted_peak]-frame.date.iloc[observed_peak]).days))
    return result


def bootstrap(fold, seed):
    rng = np.random.default_rng(seed+811)
    chosen = np.concatenate([rng.choice(np.flatnonzero(fold.labels==c), int(q), replace=True)
        for c,q in enumerate(fold.quotas) if q])
    ids = fold.ids[chosen]
    frame = fold.train.iloc[ids][joint.FULL_NAMES].copy().reset_index(drop=True)
    frame['context_id'] = ids
    frame['requested_cluster'] = fold.labels[chosen]
    frame['assigned_cluster'] = fold.labels[chosen]
    return frame


def compare_old(fold_name, seed, arm, frame, pred, bank):
    if arm == 'R':
        path = REFERENCE / f'fold_{fold_name}/seed_{seed}/none/no_augmentation/weight_0/predictions_hgb.csv'
    elif arm == 'B':
        path = REFERENCE / f'fold_{fold_name}/seed_{seed}/capped_inverse/bootstrap/weight_0.25/predictions_hgb.csv'
    elif arm == 'G' and bank == 0:
        path = OLD / f'fold_{fold_name}/seed_{seed}/capped_inverse/recon_2/physics_0/final/predictions_hgb.csv'
    else:
        return
    if not path.is_file():
        CONTROLS.append(dict(fold=fold_name, seed=seed, arm=arm, source=str(path), checked=False))
        return
    saved = pd.read_csv(track(path), float_precision='round_trip')
    np.testing.assert_array_equal(saved.observed_pm25.to_numpy(),frame.PM25.to_numpy(float))
    diff = float(np.max(abs(saved.predicted_pm25.to_numpy()-pred)))
    assert diff < 1e-10, (fold_name, seed, arm, diff)
    CONTROLS.append(dict(fold=fold_name, seed=seed, arm=arm, source=str(path), checked=True,
                         maximum_prediction_difference=diff))


def fit_arm(fold_name, seed, arm, fold, val, extra, bank, fast):
    real = fold.train.iloc[fold.ids]
    x, y = real[joint.PREDICTORS].to_numpy(float), real.PM25.to_numpy(float)
    nr = len(y)
    weights = np.ones(nr)
    folder = OUT / f'fold_{fold_name}/seed_{seed}/arm_{arm}'
    folder.mkdir(parents=True)
    if extra is not None:
        assert len(extra) == int(np.sum(fold.quotas))
        np.testing.assert_array_equal(np.bincount(extra.requested_cluster.to_numpy(int),
            minlength=len(fold.quotas)),fold.quotas)
        x = np.vstack([x, extra[joint.PREDICTORS].to_numpy(float)])
        y = np.r_[y, extra.PM25.to_numpy(float)]
        weights = np.r_[weights, np.full(len(extra),.25)]
        extra.to_csv(folder/'generated_training.csv',index=False)
    assert x.shape[1] == 20 and np.isfinite(x).all() and np.isfinite(y).all()
    xv, yv = val[joint.PREDICTORS].to_numpy(float), val.PM25.to_numpy(float)
    np.savez_compressed(folder/'fit_arrays.npz',X=x,y=y,weights=weights,
        X_validation=xv,y_validation=yv,real_endpoint_ids=fold.ids)
    audit = dict(fold=fold_name,seed=seed,arm=arm,bank=bank,n_real=nr,n_generated=len(y)-nr,
        n_fit=len(y),real_weight_sum=float(weights[:nr].sum()),
        generated_weight_sum=float(weights[nr:].sum()),parameters=dict(PARAMETERS,random_state=seed),
        feature_names=joint.PREDICTORS,train_end=FOLDS[fold_name][0],
        input_sha256=array_sha(x),target_sha256=array_sha(y),weight_sha256=array_sha(weights),
        real_X_sha256=array_sha(x[:nr]),real_y_sha256=array_sha(y[:nr]),
        validation_X_sha256=array_sha(xv),validation_y_sha256=array_sha(yv),
        no_current_PM25_in_predictors=True,no_generated_metadata_in_predictors=True,
        actual_new_HGB_fits=1,actual_new_GAN_fits=0)
    dump(folder/'fit_audit.json',audit)
    start = time.perf_counter()
    model = HistGradientBoostingRegressor(**PARAMETERS,random_state=seed).fit(x,y,sample_weight=weights)
    pred = model.predict(xv)
    assert np.isfinite(pred).all()
    joblib.dump(dict(model=model,feature_names=joint.PREDICTORS,task='same_day',
        adopted=False,protocol_sha256=sha(OUT/'protocol_before_training.json')),folder/'predictor.joblib',compress=3)
    np.testing.assert_array_equal(joblib.load(folder/'predictor.joblib')['model'].predict(xv),pred)
    pd.DataFrame(dict(date=val.date.to_numpy(),observed_pm25=yv,predicted_pm25=pred,
        observed_lag1=val.observed_lag1.to_numpy(float))).to_csv(folder/'predictions.csv',index=False)
    METRICS.append(dict(fold=fold_name,seed=seed,arm=arm,selected_bank=bank,n_train=nr,
        n_generated=len(y)-nr,**metrics(val,pred,fast)))
    FITS.append(dict(fold=fold_name,seed=seed,arm=arm,actual_new_fits=1,
        folder=str(folder),seconds=time.perf_counter()-start))
    pd.DataFrame(METRICS).to_csv(OUT/'validation_metrics.csv',index=False)
    pd.DataFrame(FITS).to_csv(OUT/'model_fit_counts.csv',index=False)
    compare_old(fold_name,seed,arm,val,pred,bank)
    pd.DataFrame(CONTROLS).to_csv(OUT/'old_control_reproduction.csv',index=False)
    event('HGB_fit_complete',fold=fold_name,seed=seed,arm=arm,n_generated=len(y)-nr,
        rmse_all=METRICS[-1]['rmse_all'],rmse_high=METRICS[-1]['rmse_high'])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',action='store_true')
    p.add_argument('--print-protocol',action='store_true')
    args=p.parse_args()
    if args.print_protocol:
        print(json.dumps(protocol(),ensure_ascii=False,indent=2)); return
    if not args.run:
        p.error('Explicit --run required; use --print-protocol for a read-only preview.')
    if OUT.exists():
        raise FileExistsError('Fresh output required; do not overwrite a completed or partial run.')
    OUT.mkdir(parents=True)
    dump(OUT/'protocol_before_training.json',protocol())
    snapshot()
    data,preps,safe_nrows=read_known_data()
    torch.set_num_threads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ex.seed_everything(42)  # restore original deterministic cuDNN flags as well
    bundles=[]
    with threadpool_limits(limits=4):
        for fold_name,(train_end,val_end) in FOLDS.items():
            train=data.loc[data.date.le(train_end)].copy().reset_index(drop=True)
            val=data.loc[data.date.gt(train_end)&data.date.le(val_end)].copy().reset_index(drop=True)
            assert len(train)==preps[fold_name]['n_train'] and len(val)==preps[fold_name]['n_validation']
            fold=generation.restore_frozen_fold(train,fold_name,device,track=track)
            assert len(fold.ids)==preps[fold_name]['n_eligible']
            real_delta=train.PM25.diff().iloc[fold.ids].to_numpy(float)
            fast=float(np.quantile(real_delta[real_delta>0],.75))
            dump(OUT/f'{fold_name}_training_thresholds.json',dict(fast_positive_delta_q75=fast,
                train_end=train_end,n_real=len(fold.ids),n_generated=int(sum(fold.quotas))))
            for seed in SEEDS:
                event('pair_generation_started',fold=fold_name,seed=seed)
                result=generation.generate_shared_banks(fold,seed,OUT/f'fold_{fold_name}/seed_{seed}/generation',
                    max_banks=20,track=track)
                for source,digest in result.get('source_hashes',{}).items():
                    assert sha(track(source))==digest
                g,s=result['G'],result['G_S']
                paired=g is not None and s is not None
                PAIRS.append(dict(fold=fold_name,seed=seed,status='paired' if paired else 'missing_G_S' if g is not None else 'missing_G_and_G_S',
                    G_bank=result['G_bank'],G_S_bank=result['G_S_bank'],
                    n_requested=result['n_requested'],n_G=0 if g is None else len(g),
                    n_G_S=0 if s is None else len(s),bank_count=result['bank_count'],
                    S_same_as_G=bool(paired and result['G_bank']==result['G_S_bank']),
                    bank0_exact=result['bank0_exact']))
                pd.DataFrame(PAIRS).to_csv(OUT/'generation_pairs.csv',index=False)
                bundles.append((fold_name,seed,fold,val,result,fast))
                event('pair_generation_complete',**PAIRS[-1])
        assert len(PAIRS)==9 and len(FITS)==len(METRICS)==0
        dump(OUT/'all_generation_selections_frozen.json',dict(
            pairs=PAIRS,new_HGB_fits_so_far=0,new_GAN_fits=0,
            generation_pairs_sha256=sha(OUT/'generation_pairs.csv'),
            before_any_validation_prediction=True,
            note='Fixed generator-selection rules; no inner validation or outer outcome selection'))
        event('all_generation_selections_frozen',pair_count=9)
        for fold_name,seed,fold,val,result,fast in bundles:
            extras={'R':None,'B':bootstrap(fold,seed),'G':result['G'],'G_S':result['G_S']}
            for arm in ARMS:
                if arm in ('G','G_S') and extras[arm] is None:
                    event('arm_not_fitted_qualification_failure',fold=fold_name,seed=seed,arm=arm)
                    continue
                bank=result['G_bank'] if arm=='G' else result['G_S_bank'] if arm=='G_S' else None
                fit_arm(fold_name,seed,arm,fold,val,extras[arm],bank,fast)
            event('pair_fit_complete',fold=fold_name,seed=seed)
    assert len(PAIRS)==9 and len(FITS)==len(METRICS) <= 36
    assert not pd.DataFrame(METRICS).duplicated(['fold','seed','arm']).any()
    for path,digest in SOURCES.items():
        assert sha(path)==digest,path
    dump(OUT/'source_hashes.json',SOURCES)
    dump(OUT/'run_complete.json',dict(completed=True,new_GAN_fits=0,new_HGB_fits=len(FITS),
        qualification_bundles=len(PAIRS),paired_bundles=sum(r['status']=='paired' for r in PAIRS),
        prediction_rows=len(METRICS),local_numeric_nrows=safe_nrows,
        max_local_numeric_date='2023-08-31',source_files_unchanged=True,
        source_files_checked=len(SOURCES),no_method_adoption=True,exploratory=True))
    event('experiment_complete',new_HGB_fits=len(FITS),paired_bundles=sum(r['status']=='paired' for r in PAIRS))


if __name__=='__main__':
    main()
