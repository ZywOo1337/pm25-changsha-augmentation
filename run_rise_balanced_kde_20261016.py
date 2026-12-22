"""Fixed MSE / Gaussian-prior Balanced-MSE rising-head comparison; no selection."""
from pathlib import Path
import argparse
import ast
import json
import shutil
import time
import run_peak_rise_process_20261016 as prior  # sklearn before torch
import run_context_expansion_predictions_20261016 as helper
from rise_anchor_models_20261016 import RiseAnchorComposite
from balanced_kde_loss_20261016 import BalancedKDELoss
from check_balanced_kde_loss_20261016 import check as loss_check
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/rise_balanced_kde_20261016'
SOURCE = ROOT / 'outputs/density_rise_20261015'
BASELINE = ROOT / 'outputs/peak_rise_process_20261016'
NAMES, BASE = list(prior.NAMES), list(prior.BASE)
CELLS = {name: ('delta', list(range(38))) for name in ('delta38','mse38','balanced_kde38')}
NEW = ('mse38','balanced_kde38')
SOURCES, FITS = {}, []


def track(path):
    path = Path(path).resolve()
    digest = prior.prev.sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)] == digest, path
    SOURCES[str(path)] = digest
    return path


def merge_sources():
    for path, digest in prior.SOURCES.items():
        track(path)
        assert SOURCES[path] == digest


def js(path):
    return json.loads(track(path).read_text(encoding='utf-8-sig'))


def csv(path):
    return pd.read_csv(track(path), float_precision='round_trip')


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2,
        allow_nan=False), encoding='utf-8')


def event(name, **values):
    record = dict(event=name, **values)
    with (OUT / 'progress.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False)+'\n')
    print(json.dumps(record, ensure_ascii=False), flush=True)


def protocol():
    return dict(client_date='2026-10-16',experiment='fixed conditional-rise Gaussian-smoothed-prior Balanced MSE',
        methods=list(CELLS),reused_q75_reference='old rise_q75_38_soft',matched_loss_contrast='balanced_kde38 minus mse38',
        prior_paper='Ren et al., Balanced MSE for Imbalanced Visual Regression, CVPR 2022, eq.3.12',
        primary_source='https://arxiv.org/html/2203.16427',
        training_source='exact audited density_y_delta_q75_fit_arrays.npz',
        all_methods_same_X38_delta_positive_mask_density_weights=True,
        prior='Gaussian KDE with centers at all unique actual fitting positive deltas; aggregate the same real density and .25 synthetic risk weights, then normalize',
        sigma=20.,prior_bandwidth=20.,scales_chosen_before_current_results=True,scales_are_not_claimed_optimal=True,
        scaled_loss='.5*(mu-y)^2 + sigma^2*logsumexp(log(a_j)-.5*(mu-delta_j)^2/(sigma^2+h^2)); omit prediction-independent terms',
        gradient='h^2/v*mu+sigma^2/v*E_pi(delta)-y',hessian='h^2/v+sigma^2/v^2*Var_pi(delta)',
        v='sigma^2+h^2',hessian_lower_bound=.5,no_hessian_clipping=True,
        initialization='unique root of weighted aggregate gradient by 100 bisection iterations inside analytic bounds',
        new_parameters=dict(prior.prev.HGB,loss='squared_error or BalancedKDELoss instance',quantile=None),
        parameter_changes_from_q75_reference=['loss','quantile'],parameters_between_new_methods_differ_only_in_loss=True,
        fixed_capacity=dict(min_samples_leaf=20,max_leaf_nodes=15),
        prior_has_negative_delta_support=True,final_rise_floor_zero=True,
        artificial_weighted_label_balance_is_not_natural_validation_unbiasedness=True,
        literature_label_shift_assumption_unverified_for_this_dataset=True,
        new_output_is_location_not_q75=True,final_composite_not_conditional_quantile=True,
        frozen='same-arm same-seed p38/base/gate/mix/nonrise,GAN/AP/physics/quotas,all rows and weights',
        formula='up=max(0,pred_delta); tail=max(0,lag+p38*up-(1-p38)*nonrise); final=base+mix*(tail-base)',
        new_fits=42,actual_fit_bundles=21,saved_prediction_collections=81,
        folds=prior.prev.FOLDS,arms=prior.ARMS,seeds=prior.prev.SEEDS,
        real_only_display_slots_reuse_single_seed42_fit_per_fold=True,
        no_method_selection=True,no_incumbent_replacement=True,no_new_GAN_or_data_generation=True,
        no_new_physical_constraints_or_relaxations=True,no_novelty_claim=True,no_upper_prediction_clamp=True,
        task='same-day estimation using current environment and observed past PM',
        existing_validation_is_exploratory=True,no_new_blind_test_evidence=True,
        no_numeric_test_parse_after_20230831=True,source_referenced_models_not_portable=True)


def snapshot():
    folder = OUT / 'code_snapshot'
    folder.mkdir()
    pending, seen = [Path(__file__).resolve()], set()
    while pending:
        path = pending.pop().resolve()
        if path in seen:
            continue
        seen.add(path)
        track(path)
        shutil.copy2(path, folder / path.name)
        tree = ast.parse(path.read_text(encoding='utf-8-sig'))
        for node in ast.walk(tree):
            names = [n.name for n in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            for name in names:
                local = ROOT / (name.split('.')[0]+'.py')
                if local.is_file() and local.resolve() not in seen:
                    pending.append(local)
    dump(OUT / 'code_snapshot_hashes.json', {str(p):prior.prev.sha(p) for p in sorted(seen)})


def preflight():
    for root in (SOURCE, BASELINE):
        check = js(root / 'integrity_audit.json')
        assert check['verified'] and check['status'] == 'passed'
        assert js(root / 'experiment_complete.json')['completed']
    records = []
    for fold in prior.prev.FOLDS:
        for arm in prior.ARMS:
            for seed in ([42] if arm == 'real_only' else prior.prev.SEEDS):
                parent = SOURCE / f'fold_{fold}/seed_{seed}' / arm
                arrays, audit, path = prior.load_source_arrays(parent)
                assert audit['fit_seed'] == seed
                assert audit['train_end'] == prior.prev.FOLDS[fold][0]
                if arm == 'parent_epoch100':
                    assert js(parent / 'generator_quality.json')['passed']
                baseline = BASELINE / f'fold_{fold}/seed_{seed}' / arm / 'fitted_rises/rise_q75_38.joblib'
                track(baseline)
                records.append(dict(fold=fold,arm=arm,seed=seed,n_rise=int(arrays['rise_mask'].sum()),
                    n_real=audit['n_real'],n_generated=audit['n_generated'],source_npz_sha256=prior.prev.sha(path)))
    merge_sources()
    assert len(records) == 21
    return dict(verified=True, new_fits=0, outer_numeric_values_read=False,
        actual_fit_bundles=21, expected_new_fits=42, source_training_checks=records)


def fit_heads(folder, parent, baseline_folder, seed, source):
    arrays, audit, source_path = prior.load_source_arrays(parent)
    merge_sources()
    assert audit['fit_seed'] == seed
    folder.mkdir(parents=True)
    shutil.copy2(source_path, folder / 'source_fit_arrays.npz')
    assert prior.prev.sha(folder / 'source_fit_arrays.npz') == prior.prev.sha(source_path)
    frozen = prior.frozen_hashes(source)
    common_audit = dict(source_npz_path=str(source_path), source_npz_sha256=prior.prev.sha(source_path),
        fit_seed=seed, n_real=audit['n_real'], n_generated=audit['n_generated'],
        n_rise=int(arrays['rise_mask'].sum()), train_end=audit['train_end'],
        all_array_sha256={k:prior.common.array_sha(v) for k,v in arrays.items()}, frozen_hashes=frozen)
    dump(folder / 'training_audit.json', common_audit)
    paths = {'delta38': track(baseline_folder / 'fitted_rises/rise_q75_38.joblib')}
    mask = arrays['rise_mask']
    for mode in NEW:
        target, columns = CELLS[mode]
        x = arrays['full_x38'][mask][:, columns]
        y = arrays['full_y' if target == 'endpoint' else 'full_delta'][mask]
        weight = arrays['changed_full_weights'][mask]
        params = dict(prior.prev.HGB, random_state=seed, loss='squared_error', quantile=None)
        if mode == 'balanced_kde38':
            params['loss'] = BalancedKDELoss.from_samples(y, weight, sigma=20., bandwidth=20.)
            np.savez_compressed(folder / 'balanced_prior.npz', centers=params['loss'].centers, probabilities=params['loss'].probabilities)
        expected = source.rise.get_params()
        expected.update(loss=params['loss'],quantile=None)
        assert HistGradientBoostingRegressor(**params).get_params() == expected
        record = dict(common_audit, mode=mode, target=target, columns=columns,
            feature_names=[NAMES[i] for i in columns],
            parameters={**params, 'loss':params['loss'].metadata() if mode=='balanced_kde38' else params['loss']},
            fit_X_sha256=prior.common.array_sha(x), fit_y_sha256=prior.common.array_sha(y),
            fit_weight_sha256=prior.common.array_sha(weight), fit_weight_sum=float(weight.sum()),
            actual_new_rise_fits=1)
        dump(folder / f'{mode}_fit_audit.json', record)
        start = time.perf_counter()
        model = HistGradientBoostingRegressor(**params).fit(x, y, sample_weight=weight)
        path = folder / f'{mode}.joblib'
        joblib.dump(model, path, compress=3)
        np.testing.assert_array_equal(joblib.load(path).predict(x), model.predict(x))
        paths[mode] = path
        FITS.append(dict(mode=mode, fit_seed=seed, actual_new_rise_fits=1,
            model_path=str(path), source_npz_path=str(source_path), seconds=time.perf_counter()-start))
        pd.DataFrame(FITS).to_csv(OUT / 'fit_counts.csv', index=False)
        assert prior.frozen_hashes(source) == frozen
        event('rise_fitted', mode=mode, cumulative_fits=len(FITS))
    return paths, common_audit


def run():
    assert not OUT.exists(), 'Refusing overwrite'
    checked = preflight()
    OUT.mkdir(parents=True)
    snapshot()
    dump(OUT / 'protocol_before_fitting.json', protocol())
    dump(OUT / 'preflight.json', checked)
    dump(OUT / 'loss_math_checks.json',loss_check())
    dump(OUT / 'source_integrity_before.json', SOURCES)
    rows, pairings = [], []
    for fold,(cutoff,_,_) in prior.prev.FOLDS.items():
        val_path = SOURCE / f'fold_{fold}/validation_inputs.csv'
        val = csv(val_path)
        assert val.context_date.min() > cutoff
        assert val.context_date.max() == prior.prev.FOLDS[fold][1]
        assert val.context_date.max() <= '2023-08-31'
        assert len(val) == (549 if fold == 'main' else 365)
        fold_folder = OUT / f'fold_{fold}'
        fold_folder.mkdir()
        shutil.copy2(val_path, fold_folder / 'validation_inputs.csv')
        cache = {}
        for seed in prior.prev.SEEDS:
            for arm in prior.ARMS:
                parent = SOURCE / f'fold_{fold}/seed_{seed}' / arm
                actual_seed = 42 if arm == 'real_only' else seed
                actual_parent = SOURCE / f'fold_{fold}/seed_{actual_seed}' / arm
                baseline_folder = BASELINE / f'fold_{fold}/seed_{actual_seed}' / arm
                source_path = track(parent / 'density_y_delta_q75/predictor.joblib')
                source = joblib.load(source_path)['model']
                assert source.feature_names == NAMES and source.rise.random_state == actual_seed
                folder = fold_folder / f'seed_{seed}' / arm
                folder.mkdir(parents=True)
                key = (arm,actual_seed)
                reused = key in cache
                if reused:
                    paths, audit = cache[key]
                else:
                    paths, audit = fit_heads(folder / 'fitted_rises', actual_parent,
                        baseline_folder, actual_seed, source)
                    cache[key] = paths, audit
                assert audit['train_end'] == cutoff
                assert prior.frozen_hashes(source) == audit['frozen_hashes']
                with np.load(track(actual_parent / 'fitted_rises/density_y_delta_q75_fit_arrays.npz'), allow_pickle=False) as z:
                    delta = z['full_delta'][:audit['n_real']]
                    fast = float(np.quantile(delta[delta>0], .9))
                pairings.append(dict(fold=fold,seed=seed,arm=arm,fit_seed=actual_seed,
                    actual_new_rise_fits=0 if reused else 2,cache_reused=reused,
                    source_density_model=str(source_path),source_training_parent=str(actual_parent),
                    frozen_hashes=prior.frozen_hashes(source),rise_model_paths={k:str(v) for k,v in paths.items()}))
                x = val[NAMES].to_numpy(float)
                for mode,(target,columns) in CELLS.items():
                    model = RiseAnchorComposite(str(source_path),prior.prev.sha(source_path),
                        str(paths[mode]),prior.prev.sha(paths[mode]),NAMES,BASE,columns,target,mode)
                    dest = folder / mode
                    prediction = helper.save_prediction(dest,model,val,source)
                    if mode == 'delta38':
                        old = csv(BASELINE / f'fold_{fold}/seed_{seed}' / arm / 'rise_q75_38_soft/predictions.csv')
                        np.testing.assert_array_equal(old.observed_pm25.to_numpy(float),val.PM25.to_numpy(float))
                        np.testing.assert_array_equal(old.predicted_pm25.to_numpy(float),prediction)
                        np.testing.assert_array_equal(old.date.to_numpy(str),val.context_date.to_numpy(str))
                    rows.append(dict(fold=fold,seed=seed,arm=arm,mode=mode,target=target,
                        rise_dimension=len(columns),predictions_path=str(dest / 'predictions.csv'),
                        n_real=audit['n_real'],n_generated=audit['n_generated'],
                        **helper.metrics(val,prediction,fast)))
                pd.DataFrame(rows).to_csv(OUT / 'validation_metrics.csv',index=False)
                dump(OUT / 'pairing_audits.json', pairings)
                event('arm_complete',fold=fold,seed=seed,arm=arm)
    merge_sources()
    assert len(FITS)==42 and len(rows)==81 and len(pairings)==27
    assert all(prior.prev.sha(path)==digest for path,digest in SOURCES.items())
    dump(OUT / 'source_integrity_after.json',dict(unchanged=True,source_sha256=SOURCES))
    dump(OUT / 'experiment_complete.json',dict(completed=True,actual_new_rise_regressor_fits=42,
        actual_fit_bundles=21,prediction_collections=81,baseline_collections_exactly_reproduced=27,
        new_GAN_fits=0,new_generated_rows=0,new_classifier_base_gate_nonrise_fits=0,
        no_selection=True,no_incumbent_replacement=True,no_test_read_or_scoring=True,
        existing_validation_is_exploratory=True))
    event('experiment_complete',actual_new_rise_regressor_fits=42)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--print-protocol',action='store_true')
    args = parser.parse_args()
    if sum((args.run,args.preflight,args.print_protocol)) != 1:
        parser.error('Choose exactly one action')
    with threadpool_limits(4):
        if args.run: run()
        elif args.preflight: print(json.dumps(dict(preflight=preflight(),loss_math=loss_check()),ensure_ascii=False,indent=2))
        else: print(json.dumps(protocol(),ensure_ascii=False,indent=2))
