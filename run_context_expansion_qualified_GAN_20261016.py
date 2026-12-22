"""Separate unpaired exploration using only self-qualified frozen-GAN sets.

The original paired experiments remain failed and unfitted. Eligibility for
this additional exploration is frozen from generation quality before reading
saved outer validation inputs. No invalid donor control is fitted.
"""
from pathlib import Path
import ast
import json
import shutil
import time
import run_context_expansion_predictions_20261016 as helper
from peak_rise_process_models_20261016 import PeakRiseProcessComposite
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

ROOT = helper.ROOT
RUN = ROOT / 'outputs/context_expansion_screened_20261016'
OUT = RUN / 'unpaired_GAN_exploration'
SOURCES = helper.SOURCES
track, csv, js, dump, sha = helper.track, helper.csv, helper.js, helper.dump, helper.sha


def snapshot():
    folder = OUT / 'code_snapshot'; folder.mkdir()
    pending, seen = [Path(__file__).resolve()], set()
    while pending:
        path = pending.pop().resolve()
        if path in seen: continue
        seen.add(path); track(path); shutil.copy2(path, folder / path.name)
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8-sig'))):
            names = [v.name for v in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            for name in names:
                candidate = ROOT / (name.split('.')[0] + '.py')
                if candidate.is_file() and candidate.resolve() not in seen: pending.append(candidate)
    dump(OUT / 'code_snapshot_hashes.json', {str(p): sha(p) for p in sorted(seen)})


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    if not parser.parse_args().run: parser.error('Explicit --run required')
    assert js(RUN / 'generation_complete.json')['completed']
    assert js(RUN / 'prediction/experiment_complete.json')['actual_new_rise_regressor_fits'] == 0
    assert not OUT.exists()
    OUT.mkdir(); snapshot()
    dump(OUT / 'protocol_before_fitting.json', dict(
        client_date='2026-10-16', stage='separate self-qualified GAN-only exploration',
        paired_experiment_remains_failed_and_unfitted=True,
        reason='Matched donor pools failed original physical proxy direction and/or quotas; never train those controls.',
        eligibility='Full original N and GAN own unchanged accepted_physics passed; freeze all9 status rows before loading outer inputs.',
        no_new_generation_or_quality_relaxation=True, qualified_subset_not_all_nine_effect=True,
        principal_contrast='Qualified new GAN versus same-seed old GAN with frozen nuisance components; combined coverage and screening policy, not isolated GAN contribution.',
        fixed_head=dict(helper.old.HGB, loss='quantile', quantile=.75), dimension=26,
        real_weights='exact old density_y_delta_q75 real block; unchanged', generated_per_row_weight=.25,
        delta='new current PM25 minus new history lag1', rise_mask='delta>0 recomputed',
        no_effective_rise_mass_renormalization=True,
        frozen='p38/base/gate/nonrise/spec from same-seed old parent_GAN density composite',
        no_inner_selection=True, no_outer_selection=True, no_incumbent_replacement=True,
        existing_validation_is_exploratory=True, task='same-day estimation',
        no_old_test_numeric_parse_after_20230831=True, no_invalid_donor_training=True,
        no_new_independent_observed_events=True, max_new_rise_fits=9))
    data, eligible, states = {}, [], []
    # This loop uses only training prefixes, generated sets, and quality receipts.
    for fold in helper.old.FOLDS:
        frame = helper.prefix(fold); frame.attrs['fold'] = fold; data[fold] = frame
        for seed in helper.old.SEEDS:
            parent = RUN / f'generation/fold_{fold}/seed_{seed}'
            q = js(parent / 'paired_quality.json')
            g = csv(parent / 'context_gan/generated.csv')
            g[helper.joint.FULL_NAMES] = g[helper.joint.FULL_NAMES].astype(np.float32)
            with np.load(track(parent / 'paired_accepted_arrays.npz'), allow_pickle=False) as saved:
                np.testing.assert_array_equal(g[helper.joint.FULL_NAMES].to_numpy(np.float32), saved['gan_full21'])
            actual = helper.joint.accepted_physics(g, frame, q['requested_total'])
            assert actual['passed'] == q['quality']['context_gan']['passed']
            ok = bool(len(g) == q['requested_total'] and actual['passed'])
            states.append(dict(fold=fold, seed=seed, paired_qualified=q['paired_qualified'],
                own_GAN_qualified=ok, n_generated=len(g), requested_total=q['requested_total'],
                corr_pm_di=actual['corr_pm_di'], corr_pm_ri_proxy=actual['corr_pm_ri_proxy'],
                matched_donor_qualified=q['quality']['context_donor']['passed']))
            if ok: eligible.append((fold, seed))
    pd.DataFrame(states).to_csv(OUT / 'all9_generation_eligibility.csv', index=False)
    dump(OUT / 'eligibility_frozen_before_fitting.json', dict(eligible=eligible, all9_status=states,
        before_outer_numeric_inputs_read=True, no_performance_based_selection=True,
        eligibility_csv_sha256=sha(OUT / 'all9_generation_eligibility.csv')))
    eligibility_sha = sha(OUT / 'eligibility_frozen_before_fitting.json')
    rows, fits = [], []
    with threadpool_limits(4):
        for fold, seed in eligible:
            source_parent = helper.SOURCE / f'fold_{fold}/seed_{seed}/parent_epoch100'
            source_path = track(source_parent / 'density_y_delta_q75/predictor.joblib')
            source = joblib.load(source_path)['model']
            frozen = helper.density.frozen_hashes(source.reference)
            training = js(source_parent / 'fitted_rises/training_audit.json')
            old_npz = track(source_parent / 'fitted_rises/density_y_delta_q75_fit_arrays.npz')
            with np.load(old_npz, allow_pickle=False) as z: arrays = {k: z[k].copy() for k in z.files}
            nr = training['n_real']
            extra = helper.prepare_extra(RUN / f'generation/fold_{fold}/seed_{seed}/context_gan/generated.csv', data[fold])
            assert len(extra) == training['n_generated']
            x = np.vstack([arrays['full_x38'][:nr], extra[helper.NAMES].to_numpy(float)])
            y = np.r_[arrays['full_y'][:nr], extra.PM25.to_numpy(float)]
            delta = y - x[:, helper.BASE.index('PM25_lag1')]
            rise = delta > 0
            weights = np.r_[arrays['changed_full_weights'][:nr], np.full(len(extra), .25)]
            np.testing.assert_array_equal(delta[:nr], arrays['full_delta'][:nr])
            folder = OUT / f'fold_{fold}/seed_{seed}/context_gan'
            fit_dir = folder / 'fitted_rise'; fit_dir.mkdir(parents=True)
            extra.to_csv(folder / 'generated_training.csv', index=False)
            np.savez_compressed(fit_dir / 'fit_arrays.npz', full_x38=x, full_x26=x[:, :26], full_y=y,
                full_delta=delta, rise_mask=rise, full_weights=weights,
                context_id=np.r_[arrays['context_id'][:nr], extra.context_id.to_numpy(int)])
            params = dict(helper.old.HGB, random_state=seed, loss='quantile', quantile=.75)
            assert source.rise.get_params() == HistGradientBoostingRegressor(**params).get_params()
            record = dict(fold=fold, seed=seed, arm='qualified_context_gan', parameters=params, n_real=nr,
                n_generated=len(extra), n_generated_rise=int(rise[nr:].sum()),
                generated_total_weight=float(.25*len(extra)), generated_rise_weight=float(.25*rise[nr:].sum()),
                fit_weight_sum=float(weights[rise].sum()),
                fit_effective_sample_size=float(weights[rise].sum()**2 / np.sum(weights[rise]**2)),
                source_model_path=str(source_path), source_model_sha256=sha(source_path),
                source_training_arrays_path=str(old_npz), source_training_arrays_sha256=sha(old_npz),
                frozen_components=frozen, new_fits=1,
                full_x38_sha256=helper.common.array_sha(x), full_y_sha256=helper.common.array_sha(y),
                full_delta_sha256=helper.common.array_sha(delta), rise_mask_sha256=helper.common.array_sha(rise),
                full_weight_sha256=helper.common.array_sha(weights),
                fit_x_sha256=helper.common.array_sha(x[rise, :26]), fit_y_sha256=helper.common.array_sha(delta[rise]),
                fit_weight_sha256=helper.common.array_sha(weights[rise]))
            dump(fit_dir / 'training_audit.json', record)
            start = time.perf_counter()
            model = HistGradientBoostingRegressor(**params).fit(x[rise, :26], delta[rise], sample_weight=weights[rise])
            path = fit_dir / 'rise.joblib'; joblib.dump(model, path, compress=3)
            np.testing.assert_array_equal(model.predict(x[rise, :26]), joblib.load(path).predict(x[rise, :26]))
            fits.append(dict(fold=fold, seed=seed, new_fits=1, model_path=str(path), folder=str(fit_dir), seconds=time.perf_counter()-start))
            pd.DataFrame(fits).to_csv(OUT / 'fit_counts.csv', index=False)
            composite = PeakRiseProcessComposite(str(source_path), sha(source_path), str(path), sha(path),
                helper.NAMES, helper.BASE, 'qualified_context_gan', 26, .75, 'soft')
            val = csv(helper.SOURCE / f'fold_{fold}/validation_inputs.csv')
            assert val.context_date.le(helper.old.FOLDS[fold][1]).all()
            old_prediction = csv(source_path.parent / 'predictions.csv')
            source_details = source.predict_details(val[helper.NAMES].to_numpy(float))
            for key, values in source_details.items(): np.testing.assert_array_equal(values, old_prediction[key])
            real_delta = arrays['full_delta'][:nr]
            fast = float(np.quantile(real_delta[real_delta > 0], .9))
            pred = helper.save_prediction(folder / 'predictor', composite, val, source)
            assert helper.density.frozen_hashes(source.reference) == frozen
            for arm, prediction, pred_path in [
                ('old_GAN_matched', old_prediction.predicted_pm25.to_numpy(float), source_path.parent / 'predictions.csv'),
                ('qualified_context_gan', pred, folder / 'predictor/predictions.csv')]:
                rows.append(dict(fold=fold, seed=seed, arm=arm, new_fits=int(arm != 'old_GAN_matched'),
                    predictions_path=str(pred_path), **helper.metrics(val, prediction, fast)))
            pd.DataFrame(rows).to_csv(OUT / 'validation_metrics.csv', index=False)
            assert sha(OUT / 'eligibility_frozen_before_fitting.json') == eligibility_sha
            print(json.dumps(dict(event='qualified_GAN_fitted', fold=fold, seed=seed, cumulative_fits=len(fits)), ensure_ascii=False), flush=True)
    assert len(fits) == len(eligible) and len(rows) == 2*len(fits)
    assert all(sha(path) == digest for path, digest in SOURCES.items())
    dump(OUT / 'source_integrity_after.json', dict(unchanged=True, source_sha256=SOURCES))
    dump(OUT / 'experiment_complete.json', dict(completed=True, actual_new_rise_regressor_fits=len(fits),
        qualified_GAN_sets=len(eligible), all_generation_sets=9, saved_prediction_collections=len(rows),
        paired_experiment_success=False, no_invalid_donor_fits=True, no_new_generation=True, new_GAN_fits=0,
        eligibility_frozen_before_outer=True, no_outer_selection=True, no_incumbent_replacement=True,
        existing_validation_is_exploratory=True, no_test_read_or_scoring=True))


if __name__ == '__main__': main()
