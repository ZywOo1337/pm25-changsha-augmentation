"""Independent zero-fit report of v1 and v2 paired context expansion.

Only saved plans, ledgers, accepted arrays, training-prefix tables and saved
validation predictions are read. No original dataset loader, model loading,
new random draw, model fitting, source threshold change or sample generation.
"""
from pathlib import Path
import hashlib
import json
import itertools
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import report_peak_rise_process_20261016 as helper

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'outputs/context_expansion_screened_20261016'
V1 = ROOT / 'outputs/context_expansion_20261016'
PRED = RUN / 'prediction'
REPORT = RUN / 'report'
SOURCE = ROOT / 'outputs/density_rise_20261015'
PLAN = ROOT / 'diagnostics/context_expansion_design_20261016/v1_corrected_RH'
ORIGINAL = ROOT / 'outputs/class_consistency_20261013'
UNPAIRED = RUN / 'unpaired_GAN_exploration'
FOLDS, SEEDS = helper.FOLDS, helper.SEEDS
OLD_ARMS = ('real_only', 'bootstrap', 'parent_epoch100')
NEW_ARMS = ('context_gan', 'context_donor')
ARMS = (*OLD_ARMS, *NEW_ARMS)
LABEL = dict(real_only='原真实数据', bootstrap='原配额重采样', parent_epoch100='原GAN',
             context_gan='v2新历史GAN', context_donor='v2同历史映射donor')
NAMES = ('PM25', 'MDA8', 'NO2', 'BLH', 'RH', 'SLP', 'SSR', 'T2m', 'TCC',
         'U10', 'V10', 'U100', 'V100', 'U500', 'V500', 'U850', 'V850', 'TP', 'WS', 'DI', 'RI_proxy')
KEYS = ['fold', 'seed', 'arm']
METRICS = helper.METRICS
HASHES = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path = Path(path).resolve()
    assert path.name != 'supplied_data.csv' and path.suffix.lower() != '.xlsx'
    digest = sha(path)
    assert str(path) not in HASHES or HASHES[str(path)] == digest
    HASHES[str(path)] = digest
    return path


def csv(path):
    return pd.read_csv(track(path), float_precision='round_trip')


def js(path):
    return json.loads(track(path).read_text(encoding='utf-8'))


def npz(path):
    with np.load(track(path), allow_pickle=False) as z:
        return {key: z[key].copy() for key in z.files}


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def save(name, frame):
    frame.to_csv(REPORT / name, index=False, encoding='utf-8-sig')


def booleans(values):
    if values.dtype == bool:
        return values.to_numpy(bool)
    mapping = {True: True, False: False, 'True': True, 'False': False, 'true': True, 'false': False, 1: True, 0: False}
    result = values.map(mapping)
    assert result[values.notna()].notna().all(), 'Unrecognised boolean values'
    return result.fillna(False).to_numpy(bool)


def check(a, b):
    return helper.error(a, b)


def weighted_group_ess(labels, weights):
    if not len(weights):
        return np.nan
    mass = pd.Series(weights).groupby(pd.Series(labels).astype(str), sort=False).sum().to_numpy(float)
    return float(mass.sum()**2/np.sum(mass**2))


def coverage_record(frame, metadata, fold, seed, version, arm, qualified):
    ids = frame.context_id.to_numpy(int)
    meta = metadata.set_index('context_id').loc[ids]
    weights = np.full(len(frame), .25)
    y, lag = frame.PM25.to_numpy(float), meta.lag1.to_numpy(float)
    delta = y-lag
    history_sources = meta.history_source_event.astype(str).to_numpy()
    sources = meta.source_unit.astype(str).to_numpy()
    donor_defined = 'donor_endpoint_id' in frame
    donor_ids = frame.donor_endpoint_id.to_numpy(int) if donor_defined else np.array([], int)
    donor_meta = metadata.set_index('context_id').loc[donor_ids] if donor_defined else None
    history_events = {value for value in history_sources if value.startswith('event_')}
    row = dict(fold=fold, seed=seed, version=version, arm=arm, pool_qualified=bool(qualified),
        n_rows=len(frame), assigned_candidate_weight_mass=float(weights.sum()), independent_new_real_events=0,
        distinct_context_ids=int(pd.Series(ids).nunique()), distinct_history_source_units=int(pd.Series(history_sources).nunique()),
        distinct_history_high_event_ids=len(history_events), distinct_source_units=int(pd.Series(sources).nunique()),
        row_weight_ESS=float(len(frame)), context_aggregated_weight_ESS=weighted_group_ess(ids, weights),
        history_source_aggregated_weight_ESS=weighted_group_ess(history_sources, weights),
        source_unit_aggregated_weight_ESS=weighted_group_ess(sources, weights),
        donor_anchor_defined=donor_defined, distinct_donor_ids=int(len(set(donor_ids))) if donor_defined else np.nan,
        distinct_donor_source_units=int(donor_meta.endpoint_source_event.nunique()) if donor_defined else np.nan,
        donor_id_aggregated_weight_ESS=weighted_group_ess(donor_ids, weights) if donor_defined else np.nan,
        donor_source_aggregated_weight_ESS=weighted_group_ess(donor_meta.endpoint_source_event.to_numpy(), weights) if donor_defined else np.nan,
        positive_delta_rows=int((delta > 0).sum()), positive_delta_candidate_weight_mass=.25*int((delta > 0).sum()),
        history_lag_le35=int((lag <= 35).sum()), history_lag_35to75=int(((lag > 35) & (lag <= 75)).sum()),
        history_lag_gt75=int((lag > 75).sum()), highlag_gt75_delta_gt100=int(((lag > 75) & (delta > 100)).sum()),
        distinct_contexts_highlag_gt75_delta_gt100=int(len(set(ids[(lag > 75) & (delta > 100)]))),
        generated_gt150=int((y > 150).sum()), generated_gt200=int((y > 200).sum()))
    ledger = pd.DataFrame(dict(fold=fold, seed=seed, version=version, arm=arm,
        row_index=np.arange(len(frame)), context_id=ids, history_source=history_sources, source_unit=sources,
        candidate_weight=weights, generated_PM25=y, observed_history_lag1=lag, generated_delta=delta))
    if donor_defined:
        ledger['donor_endpoint_id'] = donor_ids
        ledger['donor_source'] = donor_meta.endpoint_source_event.to_numpy()
    return row, ledger


def generation_data():
    statuses, rejects, coverage, coverage_rows, audit_rows = [], [], [], [], []
    generation_tables = {}
    for version, run in [('v1', V1), ('v2', RUN)]:
        complete = js(run / 'generation_complete.json')
        assert complete['completed'] and complete['seed_pair_attempts'] == 9 and complete['new_GAN_fits'] == 0
        table = csv(run / 'generation_summary.csv')
        assert len(table) == 9 and set(map(tuple, table[['fold', 'seed']].to_numpy())) == set(itertools.product(FOLDS, SEEDS))
        generation_tables[version] = table
        for row in table.itertuples():
            folder = run / f'generation/fold_{row.fold}/seed_{row.seed}'
            q = js(folder / 'paired_quality.json')
            assert bool(q['paired_qualified']) == bool(row.paired_qualified)
            assert q['requested_total'] == row.requested_total
            assert row.status != 'runtime_failed', 'Report runtime errors separately before scientific interpretation'
            hashes = js(folder / 'generated_output_hashes.json')
            assert all(sha(track(folder / name)) == value for name, value in hashes.items())
            slots, attempts = csv(folder / 'slot_summary.csv'), csv(folder / 'all_candidate_attempts.csv')
            arrays = npz(folder / 'paired_accepted_arrays.npz')
            accepted = booleans(slots.pair_accepted)
            assert accepted.sum() == q['n_accepted_pair'] == len(arrays['context_id'])
            assert len(slots) == q['requested_total']
            assert bool(q['quota_complete']) == bool(accepted.all())
            if version == 'v1':
                static = ~booleans(slots.control_passed)
                exhausted = ~accepted & ~static
                assert slots.loc[static, 'G_candidates_evaluated'].eq(0).all()
                assert slots.loc[exhausted, 'G_candidates_evaluated'].eq(64).all()
                counts = dict(accepted_primary=int(accepted.sum()), accepted_fallback=0,
                              static_control_rejected=int(static.sum()), noise_exhausted=int(exhausted.sum()))
            else:
                stage = slots.accepted_stage.to_numpy(int)
                assert ((stage == -1) == ~accepted).all()
                counts = dict(accepted_primary=int((stage == 0).sum()), accepted_fallback=int((stage == 1).sum()),
                              static_control_rejected=0, noise_exhausted=int((~accepted).sum()))
                assert q['accepted_primary_slots'] == counts['accepted_primary']
                assert q['accepted_fallback_slots'] == counts['accepted_fallback']
            assert sum(counts.values()) == len(slots)
            statuses.append(dict(version=version, fold=row.fold, seed=row.seed, requested_total=len(slots),
                accepted_pairs=int(accepted.sum()), paired_qualified=bool(q['paired_qualified']), **counts,
                acceptance_fraction=float(accepted.mean()),
                accepted_cross_AP_slots=int(q['accepted_cross_AP_slots']),
                G_candidates_evaluated=int(q['generator_candidates_evaluated']),
                pool_GAN_passed=bool(q['quality']['context_gan']['passed']),
                pool_donor_passed=bool(q['quality']['context_donor']['passed']),
                gan_corr_pm_di=q['quality']['context_gan'].get('corr_pm_di'),
                gan_corr_pm_ri=q['quality']['context_gan'].get('corr_pm_ri_proxy'),
                donor_corr_pm_di=q['quality']['context_donor'].get('corr_pm_di'),
                donor_corr_pm_ri=q['quality']['context_donor'].get('corr_pm_ri_proxy')))
            generated_attempt = booleans(attempts.generator_attempted)
            good = booleans(attempts.pair_accepted)
            assert generated_attempt.sum() == q['generator_candidates_evaluated']
            assert good.sum() == accepted.sum() and (good <= generated_attempt).all()
            assert attempts.loc[good].slot_id.nunique() == good.sum()
            assert attempts.loc[generated_attempt, 'attempt_index'].between(0, 63).all()
            assert attempts.loc[~generated_attempt, 'attempt_index'].eq(-1).all()
            count_table = attempts.assign(evaluated=generated_attempt).groupby(
                ['slot_id']+(['candidate_stage'] if version == 'v2' else []), sort=False).evaluated.sum()
            for slot in slots.itertuples():
                if version == 'v1':
                    assert int(count_table.loc[slot.slot_id]) == slot.G_candidates_evaluated
                else:
                    for stage_value in (0, 1):
                        actual_count = int(count_table.get((slot.slot_id, stage_value), 0))
                        assert actual_count == getattr(slot, f'stage{stage_value}_G_candidates_evaluated')
            if version == 'v2':
                primary_success_ids = set(attempts.loc[good & attempts.candidate_stage.eq(0), 'slot_id'])
                assert not primary_success_ids.intersection(attempts.loc[attempts.candidate_stage.eq(1), 'slot_id'])
            group_fields = ['slot_id'] + (['candidate_stage'] if version == 'v2' else [])
            for _, group in attempts.groupby(group_fields, sort=False):
                evaluated = group.loc[booleans(group.generator_attempted)]
                if len(evaluated):
                    np.testing.assert_array_equal(evaluated.attempt_index.to_numpy(int), np.arange(len(evaluated)))
                    successes = np.flatnonzero(booleans(evaluated.pair_accepted))
                    assert not len(successes) or (len(successes) == 1 and successes[0] == len(evaluated)-1)
            accepted_ledger = attempts.loc[good].copy()
            if version == 'v1':
                accepted_ledger['slot_index'] = accepted_ledger.slot_id.map(dict(zip(slots.slot_id, np.arange(len(slots)))))
            accepted_ledger = accepted_ledger.sort_values('slot_index')
            np.testing.assert_array_equal(accepted_ledger.slot_index.to_numpy(int), arrays['slot_id'])
            np.testing.assert_array_equal(accepted_ledger.context_id.to_numpy(int), arrays['context_id'])
            np.testing.assert_array_equal(accepted_ledger.requested_cluster.to_numpy(int), arrays['target_AP'])
            if version == 'v2':
                np.testing.assert_array_equal(accepted_ledger.candidate_stage.to_numpy(int), arrays['accepted_stage'])
                np.testing.assert_array_equal(slots.accepted_stage.to_numpy(int)[arrays['slot_id']], arrays['accepted_stage'])
            for arm, array_key, prefix in [('context_gan', 'gan_full21', 'gan_actual_'), ('context_donor', 'donor_full21', 'control_actual_')]:
                f = csv(folder / arm / 'generated.csv')
                assert arrays[array_key].dtype == np.float32
                np.testing.assert_array_equal(f[list(NAMES)].to_numpy(np.float32), arrays[array_key])
                np.testing.assert_array_equal(accepted_ledger[[prefix+n for n in NAMES]].to_numpy(np.float32), arrays[array_key])
                for column, key in [('context_id', 'context_id'), ('slot_id', 'slot_id'), ('requested_cluster', 'target_AP')]:
                    np.testing.assert_array_equal(f[column].to_numpy(int), arrays[key])
                metadata = csv(PLAN / f'fold_{row.fold}/training_context_metadata.csv')
                f[list(NAMES)] = f[list(NAMES)].astype(np.float32)
                c, ledger = coverage_record(f, metadata, row.fold, row.seed, version, arm, q['paired_qualified'])
                coverage.append(c)
                coverage_rows.append(ledger)
            # Rejection flags overlap; denominators differ between actual G
            # candidates and entered static-control slots. Never sum them.
            for stage_value, subset in attempts.groupby('candidate_stage', sort=False) if version == 'v2' else [(0, attempts)]:
                static_rows = subset.groupby('slot_id', sort=False).head(1)
                for arm, data, prefix in [('context_donor', static_rows, 'control_reject_'),
                                          ('context_gan', subset.loc[booleans(subset.generator_attempted)], 'gan_reject_')]:
                    for field in [name for name in data if name.startswith(prefix)]:
                        rejects.append(dict(version=version, fold=row.fold, seed=row.seed, candidate_stage=int(stage_value),
                            arm=arm, rejection_rule=field[len(prefix):], denominator=len(data),
                            n_rejected=int(booleans(data[field]).sum()),
                            rejection_fraction=float(booleans(data[field]).mean()) if len(data) else np.nan,
                            unit='evaluated_G_candidates' if arm == 'context_gan' else 'entered_static_control_slots'))
            audit_rows.append(dict(version=version, fold=row.fold, seed=row.seed,
                candidate_rows=len(attempts), G_rows=int(generated_attempt.sum()), accepted_rows=int(good.sum()),
                accepted_arrays_equal_CSV_and_ledger=True, source_hashes_verified=True))
    for fold, seed in itertools.product(FOLDS, SEEDS):
        f = csv(ORIGINAL / f'fold_{fold}/seed_{seed}/class_and_moments/final/synthetic.csv')
        f[list(NAMES)] = f[list(NAMES)].astype(np.float32)
        metadata = csv(PLAN / f'fold_{fold}/training_context_metadata.csv')
        quality = js(SOURCE / f'fold_{fold}/seed_{seed}/parent_epoch100/generator_quality.json')
        assert quality['passed']
        c, ledger = coverage_record(f, metadata, fold, seed, 'original', 'parent_epoch100', True)
        coverage.append(c)
        coverage_rows.append(ledger)
    return pd.DataFrame(statuses), pd.DataFrame(rejects), pd.DataFrame(coverage), pd.concat(coverage_rows, ignore_index=True), pd.DataFrame(audit_rows), generation_tables


def prediction_data(generation_tables):
    completed = js(PRED / 'experiment_complete.json')
    assert completed['completed'] and completed['new_GAN_fits'] == 0
    old_completed = js(V1 / 'prediction/experiment_complete.json')
    assert old_completed['completed'] and old_completed['actual_new_rise_regressor_fits'] == 0
    fits, supplied = csv(PRED / 'fit_counts.csv'), csv(PRED / 'validation_metrics.csv')
    qualified = {(r.fold, int(r.seed)) for r in generation_tables['v2'].itertuples() if r.paired_qualified}
    assert len(fits) == 2*len(qualified) == completed['actual_new_rise_regressor_fits']
    assert len(supplied) == 27+len(fits) and not supplied.duplicated(KEYS).any()
    assert set(map(tuple, supplied[supplied.arm.isin(NEW_ARMS)][['fold', 'seed']].to_numpy())) == qualified
    frames, rows, maximum = {}, [], 0.
    fast = {}
    for fold in FOLDS:
        real = csv(SOURCE / f'fold_{fold}/real_training_inputs.csv')
        delta = real.PM25.to_numpy(float)-real.PM25_lag1.to_numpy(float)
        fast[fold] = float(np.quantile(delta[delta > 0], .9, method='linear'))
    for row in supplied.itertuples():
        f = csv(row.predictions_path)
        values = helper.recompute(f, fast[row.fold])
        maximum = max(maximum, helper.verify_routing(f, 'rise_q75_26_soft'))
        for name, value in values.items():
            if name in supplied.columns:
                if isinstance(value, str):
                    assert value == str(getattr(row, name))
                else:
                    maximum = max(maximum, check(value, getattr(row, name)))
        rows.append(dict(fold=row.fold, seed=row.seed, arm=row.arm, **values))
        frames[row.fold, row.seed, row.arm] = f
    for fold, seed in itertools.product(FOLDS, SEEDS):
        reference = frames[fold, seed, 'parent_epoch100']
        for arm in ARMS:
            if (fold, seed, arm) not in frames:
                assert arm in NEW_ARMS and (fold, seed) not in qualified
                continue
            pd.testing.assert_frame_equal(frames[fold, seed, arm][['date', 'observed_pm25', 'observed_lag1']],
                                          reference[['date', 'observed_pm25', 'observed_lag1']], check_exact=True)
    for fold, seed in itertools.product(FOLDS, SEEDS[1:]):
        pd.testing.assert_frame_equal(frames[fold, 42, 'real_only'], frames[fold, seed, 'real_only'], check_exact=True)
    table = pd.DataFrame(rows)
    summary = []
    for fold, arm in itertools.product(FOLDS, ARMS):
        g = table[table.fold.eq(fold) & table.arm.eq(arm)]
        row = dict(fold=fold, arm=arm, n_display_seed_slots=len(g),
                   independent_models=1 if arm == 'real_only' else len(g),
                   status='not_fitted_no_qualified_pair' if not len(g) else 'saved_models')
        for metric in METRICS:
            row[metric+'_mean'], row[metric+'_sd'] = float(g[metric].mean()), float(g[metric].std(ddof=1))
        summary.append(row)
    return table, pd.DataFrame(summary), frames, fits, qualified, maximum


def matched_contrasts(table, qualified):
    pairs = [('new_GAN_minus_matched_donor', 'context_gan', 'context_donor'),
             ('new_GAN_minus_old_GAN', 'context_gan', 'parent_epoch100'),
             ('matched_donor_minus_old_GAN', 'context_donor', 'parent_epoch100')]
    rows, summaries = [], []
    for fold in FOLDS:
        seeds = [seed for seed in SEEDS if (fold, seed) in qualified]
        for contrast, new, reference in pairs:
            for seed in seeds:
                group = table[table.fold.eq(fold) & table.seed.eq(seed)].set_index('arm')
                values = {'difference_'+m: float(group.loc[new, m]-group.loc[reference, m]) for m in METRICS}
                rows.append(dict(fold=fold, seed=seed, contrast=contrast, new=new, reference=reference, **values))
            group = pd.DataFrame([r for r in rows if r['fold'] == fold and r['contrast'] == contrast])
            summary = dict(fold=fold, contrast=contrast, qualified_seeds=json.dumps(seeds), n_qualified_seeds=len(seeds))
            for metric in METRICS:
                summary['difference_'+metric+'_mean'] = float(group['difference_'+metric].mean()) if len(group) else np.nan
                summary['difference_'+metric+'_sd'] = float(group['difference_'+metric].std(ddof=1)) if len(group) else np.nan
            summaries.append(summary)
    event = csv(PRED / 'event_audit/all9_event_intervals.csv')
    assert js(PRED / 'event_audit/integrity_audit.json')['verified']
    assert len(event) == 9
    result = pd.DataFrame(summaries)
    for r in event.itertuples():
        row = result[result.fold.eq(r.fold) & result.contrast.eq(r.contrast)].iloc[0]
        assert r.n_qualified_seeds == row.n_qualified_seeds
        check(r.difference_high_rmse, row.difference_rmse_high_mean)
    columns = ['fold', 'seed', 'contrast', 'new', 'reference']+['difference_'+m for m in METRICS]
    return pd.DataFrame(rows, columns=columns), result, event


def array_sha(value):
    value = np.ascontiguousarray(value)
    return hashlib.sha256(str(value.dtype).encode()+str(value.shape).encode()+value.tobytes()).hexdigest()


def unpaired_data(statuses):
    """Separate self-qualified G exploration; never rehabilitates donor pools."""
    complete = js(UNPAIRED / 'experiment_complete.json')
    assert complete['completed'] and complete['no_new_generation'] and complete['no_invalid_donor_fits']
    assert complete['paired_experiment_success'] is False and complete['eligibility_frozen_before_outer']
    eligibility = csv(UNPAIRED / 'all9_generation_eligibility.csv')
    frozen = js(UNPAIRED / 'eligibility_frozen_before_fitting.json')
    assert frozen['before_outer_numeric_inputs_read'] and frozen['no_performance_based_selection']
    assert frozen['eligibility_csv_sha256'] == sha(UNPAIRED / 'all9_generation_eligibility.csv')
    assert len(eligibility) == 9
    expected = statuses[statuses.version.eq('v2')].set_index(['fold', 'seed'])
    for row in eligibility.itertuples():
        original = expected.loc[(row.fold, row.seed)]
        valid = bool(original.pool_GAN_passed and original.accepted_pairs == original.requested_total)
        assert bool(row.own_GAN_qualified) == valid
        assert not row.paired_qualified and not row.matched_donor_qualified
    allowed = {(r.fold, int(r.seed)) for r in eligibility.itertuples() if r.own_GAN_qualified}
    assert allowed == set(map(tuple, frozen['eligible']))
    fits, supplied = csv(UNPAIRED / 'fit_counts.csv'), csv(UNPAIRED / 'validation_metrics.csv')
    assert len(fits) == len(allowed) == complete['actual_new_rise_regressor_fits']
    assert len(supplied) == 2*len(fits) and set(supplied.arm) == {'old_GAN_matched', 'qualified_context_gan'}
    assert set(map(tuple, supplied[['fold', 'seed']].to_numpy())) == allowed
    fast = {}
    for fold in FOLDS:
        train = csv(SOURCE / f'fold_{fold}/real_training_inputs.csv')
        delta = train.PM25.to_numpy(float)-train.PM25_lag1.to_numpy(float)
        fast[fold] = float(np.quantile(delta[delta > 0], .9, method='linear'))
    rows, frames, maximum, training = [], {}, 0., []
    for row in supplied.itertuples():
        f = csv(row.predictions_path)
        values = helper.recompute(f, fast[row.fold])
        maximum = max(maximum, helper.verify_routing(f, 'rise_q75_26_soft'))
        for name, value in values.items():
            if name in supplied.columns:
                if isinstance(value, str):
                    assert value == str(getattr(row, name))
                else:
                    maximum = max(maximum, check(value, getattr(row, name)))
        rows.append(dict(fold=row.fold, seed=row.seed, arm=row.arm, **values))
        frames[row.fold, row.seed, row.arm] = f
    for row in fits.itertuples():
        folder = Path(row.folder)
        audit, arrays = js(folder / 'training_audit.json'), npz(folder / 'fit_arrays.npz')
        old = npz(audit['source_training_arrays_path'])
        n = int(audit['n_real'])
        np.testing.assert_array_equal(arrays['full_x38'][:n], old['full_x38'][:n])
        np.testing.assert_array_equal(arrays['full_y'][:n], old['full_y'][:n])
        np.testing.assert_array_equal(arrays['full_weights'][:n], old['changed_full_weights'][:n])
        np.testing.assert_array_equal(arrays['full_delta'], arrays['full_y']-arrays['full_x38'][:, 20])
        np.testing.assert_array_equal(arrays['rise_mask'], arrays['full_delta'] > 0)
        assert (arrays['full_weights'][n:] == .25).all()
        for key, value in [('full_x38_sha256', arrays['full_x38']), ('full_y_sha256', arrays['full_y']),
                           ('full_delta_sha256', arrays['full_delta']), ('rise_mask_sha256', arrays['rise_mask']),
                           ('full_weight_sha256', arrays['full_weights'])]:
            assert audit[key] == array_sha(value)
        check(audit['generated_rise_weight'], .25*arrays['rise_mask'][n:].sum())
        real_fit_mass = arrays['full_weights'][:n][arrays['rise_mask'][:n]].sum()
        training.append(dict(fold=row.fold, seed=row.seed, n_real=n, n_generated=len(arrays['full_y'])-n,
            n_generated_rise=int(arrays['rise_mask'][n:].sum()), generated_total_weight=float(arrays['full_weights'][n:].sum()),
            generated_rise_weight=float(audit['generated_rise_weight']), real_rise_weight_mass=float(real_fit_mass),
            exact_original_real_inputs_targets_weights=True, no_fake_mass_renormalization=True))
        oldf, newf = frames[row.fold, row.seed, 'old_GAN_matched'], frames[row.fold, row.seed, 'qualified_context_gan']
        pd.testing.assert_frame_equal(oldf[['date', 'observed_pm25', 'observed_lag1']], newf[['date', 'observed_pm25', 'observed_lag1']], check_exact=True)
        for name in ('rise_probability', 'raw_nonrise_magnitude', 'nonrise_magnitude', 'base_prediction', 'gate_probability', 'mixing_fraction'):
            np.testing.assert_array_equal(oldf[name], newf[name])
    table = pd.DataFrame(rows)
    contrasts = []
    for fold, seed in sorted(allowed):
        pair = table[table.fold.eq(fold) & table.seed.eq(seed)].set_index('arm')
        contrasts.append(dict(fold=fold, seed=seed, **{'difference_'+m: float(pair.loc['qualified_context_gan', m]-pair.loc['old_GAN_matched', m]) for m in METRICS}))
    event = csv(UNPAIRED / 'event_audit/all3_event_intervals.csv')
    assert len(event) == 3 and js(UNPAIRED / 'event_audit/integrity_audit.json')['verified']
    point_differences = pd.DataFrame(contrasts)
    for row in event.itertuples():
        selected = point_differences[point_differences.fold.eq(row.fold)]
        assert len(selected) == row.n_qualified_seeds
        assert json.loads(row.qualified_seeds) == selected.seed.tolist()
        check(row.difference_high_rmse, selected.difference_rmse_high.mean())
    return dict(table=table, frames=frames, eligibility=eligibility, fits=fits, training=pd.DataFrame(training),
                contrasts=pd.DataFrame(contrasts), metric_error=maximum, event=event)


def figure_acceptance(statuses):
    helper.drawing.style()
    mm = 1/25.4
    fig, axes = plt.subplots(2, 3, figsize=(160*mm, 90*mm))
    fig.subplots_adjust(left=.085, right=.99, bottom=.10, top=.85, wspace=.26, hspace=.90)
    row_configs = [('v1', [('accepted_primary', '#009E73', '联合接受'),
                            ('static_control_rejected', '#999999', '静态donor拒绝'), ('noise_exhausted', '#D55E00', 'G 64次耗尽')]),
                   ('v2', [('accepted_primary', '#009E73', 'primary接受'),
                            ('accepted_fallback', '#56B4E9', 'native回退接受'), ('noise_exhausted', '#D55E00', '两候选均失败')])]
    for i, (version, definitions) in enumerate(row_configs):
        handles = [Patch(facecolor=color, label=label) for _, color, label in definitions]
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.55, .995 if i == 0 else .48), ncol=3, frameon=False, fontsize=6.8)
        for j, fold in enumerate(FOLDS):
            ax = axes[i, j]
            g = statuses[statuses.version.eq(version) & statuses.fold.eq(fold)].set_index('seed').loc[list(SEEDS)]
            bottom = np.zeros(3)
            for key, color, _ in definitions:
                value = g[key].to_numpy(float)/g.requested_total.to_numpy(float)*100
                ax.bar(np.arange(3), value, bottom=bottom, color=color, width=.58, linewidth=0)
                bottom += value
            np.testing.assert_allclose(bottom, 100, rtol=0, atol=1e-12)
            ax.set_ylim(0, 112)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.set_xticks(np.arange(3), [str(seed) for seed in SEEDS])
            for k, row in enumerate(g.itertuples()):
                ax.text(k, 103, f'{row.accepted_pairs}/{row.requested_total}', ha='center', va='bottom', fontsize=6.5)
            ax.set_title(f'{version} · {helper.FLABEL[fold]}（{int(g.paired_qualified.sum())}/3合格）', fontsize=7.2, pad=5)
            if j == 0:
                ax.set_ylabel('slot占比/%')
            helper.drawing.open_axes(ax)
    fig.text(.55, .025, '固定保存种子；柱顶为接受slot数/原预算，接受不等于整池合格', ha='center', fontsize=7.)
    figures = REPORT / 'figures'
    figures.mkdir()
    fig.savefig(figures / 'Fig01_v1与v2全部种子接受和资格.png', dpi=600)
    fig.savefig(figures / 'Fig01_v1与v2全部种子接受和资格.svg')
    plt.close(fig)


def figure_peak(frames, qualified):
    seeds = [seed for seed in SEEDS if ('main', seed) in qualified]
    if not seeds:
        return False
    helper.drawing.style()
    fig, ax = plt.subplots(figsize=(160/25.4, 90/25.4))
    fig.subplots_adjust(left=.11, right=.985, bottom=.20, top=.77)
    f = frames['main', seeds[0], 'parent_epoch100']
    mask = pd.to_datetime(f.date).between('2023-01-05', '2023-01-15')
    window = f.loc[mask, ['date', 'observed_pm25']].reset_index(drop=True)
    assert window.date.tolist() == pd.date_range('2023-01-05', '2023-01-15').strftime('%Y-%m-%d').tolist()
    dates = pd.to_datetime(window.date)
    ax.plot(dates, window.observed_pm25, color='black', lw=1., marker='o', markersize=3, label='观测')
    raw, summaries = [], []
    maximum, minimum = float(window.observed_pm25.max()), float(window.observed_pm25.min())
    for arm, color, marker in [('parent_epoch100', '#555555', 's'), ('context_gan', '#D55E00', '^'), ('context_donor', '#0072B2', 'D')]:
        values = []
        for seed in seeds:
            current = frames['main', seed, arm].loc[mask].copy()
            pd.testing.assert_frame_equal(current[['date', 'observed_pm25']].reset_index(drop=True), window, check_exact=True)
            values.append(current.predicted_pm25.to_numpy(float))
            raw.append(current.assign(seed=seed, arm=arm))
        values = np.stack(values)
        mean, low, high = values.mean(axis=0), values.min(axis=0), values.max(axis=0)
        maximum, minimum = max(maximum, float(high.max())), min(minimum, float(low.min()))
        ax.fill_between(dates, low, high, color=color, alpha=.14, linewidth=0)
        ax.plot(dates, mean, color=color, marker=marker, markerfacecolor='white', markersize=3, lw=.9, label=LABEL[arm])
        summaries.append(window.assign(arm=arm, qualified_seed_count=len(seeds), prediction_mean=mean, prediction_seed_min=low, prediction_seed_max=high))
    ax.axvline(pd.Timestamp('2023-01-10'), color='.55', ls='--', lw=.6)
    upper, lower = np.ceil(maximum/50)*50, min(0, np.floor(minimum/50)*50)
    ax.set_ylim(lower, upper*1.03)
    ax.set_yticks(np.arange(lower, upper+1, 50))
    ticks = dates.iloc[::2]
    ax.set_xticks(ticks, [value.strftime('%m-%d') for value in ticks])
    ax.set_xlabel('日期（2023年）', labelpad=4)
    ax.set_ylabel('PM₂.₅/(μg·m⁻³)', labelpad=4)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.35), ncol=2, frameon=False, fontsize=7.)
    ax.text(.5, 1.05, f'相同合格种子子集 n={len(seeds)}；阴影为全范围（非置信区间）', transform=ax.transAxes,
            ha='center', va='bottom', fontsize=8.)
    helper.drawing.open_axes(ax)
    fig.savefig(REPORT / 'figures/Fig02_同合格种子峰值过程.png', dpi=600)
    fig.savefig(REPORT / 'figures/Fig02_同合格种子峰值过程.svg')
    plt.close(fig)
    save('matched_qualified_main_peak_process_per_seed.csv', pd.concat(raw, ignore_index=True))
    save('matched_qualified_main_peak_process_mean_range.csv', pd.concat(summaries, ignore_index=True))
    return True


def figure_unpaired_peak(data):
    main = data['table'][data['table'].fold.eq('main')]
    seeds = sorted(main.seed.unique().tolist())
    assert len(seeds) == 1, 'Current exploration has one prequalified main seed; do not imply three-seed repeats'
    seed = int(seeds[0])
    helper.drawing.style()
    fig, ax = plt.subplots(figsize=(160/25.4, 90/25.4))
    fig.subplots_adjust(left=.11, right=.985, bottom=.20, top=.77)
    reference = data['frames']['main', seed, 'old_GAN_matched']
    mask = pd.to_datetime(reference.date).between('2023-01-05', '2023-01-15')
    window = reference.loc[mask, ['date', 'observed_pm25']].reset_index(drop=True)
    dates = pd.to_datetime(window.date)
    assert window.date.tolist() == pd.date_range('2023-01-05', '2023-01-15').strftime('%Y-%m-%d').tolist()
    ax.plot(dates, window.observed_pm25, color='black', marker='o', markersize=3, lw=1, label='观测')
    raw = []
    maximum, minimum = float(window.observed_pm25.max()), float(window.observed_pm25.min())
    for arm, label, color, marker in [('old_GAN_matched', '同seed原GAN', '#555555', 's'),
                                      ('qualified_context_gan', '仅G自身合格探索', '#D55E00', '^')]:
        f = data['frames']['main', seed, arm].loc[mask].copy()
        pd.testing.assert_frame_equal(f[['date', 'observed_pm25']].reset_index(drop=True), window, check_exact=True)
        values = f.predicted_pm25.to_numpy(float)
        maximum, minimum = max(maximum, float(values.max())), min(minimum, float(values.min()))
        ax.plot(dates, values, color=color, marker=marker, markerfacecolor='white', markersize=3, lw=.9, label=label)
        raw.append(f.assign(seed=seed, arm=arm))
    upper, lower = np.ceil(maximum/50)*50, min(0, np.floor(minimum/50)*50)
    ax.set_ylim(lower, upper*1.03)
    ax.set_yticks(np.arange(lower, upper+1, 50))
    ax.axvline(pd.Timestamp('2023-01-10'), color='.55', ls='--', lw=.6)
    ticks = dates.iloc[::2]
    ax.set_xticks(ticks, [value.strftime('%m-%d') for value in ticks])
    ax.set_xlabel('日期（2023年）', labelpad=4)
    ax.set_ylabel('PM₂.₅/(μg·m⁻³)', labelpad=4)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.35), ncol=2, frameon=False, fontsize=7.)
    ax.text(.5, 1.05, f'仅seed{seed}；GAN自身合格探索（无合格donor）', transform=ax.transAxes,
            ha='center', va='bottom', fontsize=8.)
    helper.drawing.open_axes(ax)
    fig.savefig(REPORT / 'figures/Fig03_仅GAN自身合格探索_单种子峰值.png', dpi=600)
    fig.savefig(REPORT / 'figures/Fig03_仅GAN自身合格探索_单种子峰值.svg')
    plt.close(fig)
    save('unpaired_main_single_seed_peak_process.csv', pd.concat(raw, ignore_index=True))


def write_report(statuses, summary, contrast, intervals, coverage, fits, peak_drawn, unpaired):
    def labeled(frame):
        frame = frame.copy()
        frame['验证期'] = frame.fold.map(helper.FLABEL)
        return frame
    status = labeled(statuses)
    metric = labeled(summary)
    metric['数据臂'] = metric.arm.map(LABEL)
    event = labeled(intervals)
    fields = ['验证期', '数据臂', 'n_display_seed_slots', 'rmse_high_mean', 'rmse_clean_mean',
              'rmse_high_rise_mean', 'rmse_high_fall_mean', 'false_alarm_count_mean', 'peak_prediction_mean']
    names = dict(n_display_seed_slots='可用模型槽数', rmse_high_mean='高值RMSE', rmse_clean_mean='普通日RMSE',
                 rmse_high_rise_mean='高值上升RMSE', rmse_high_fall_mean='高值回落RMSE',
                 false_alarm_count_mean='误报日数', peak_prediction_mean='真实峰日预测')
    n1, n2 = int(statuses[statuses.version.eq('v1')].paired_qualified.sum()), int(statuses[statuses.version.eq('v2')].paired_qualified.sum())
    lines = ['# 历史条件扩充：v1失败与v2筛选链的完整记录', '',
             f'2026-10-16。v1为{n1}/9组配对整池合格，新增配对上升专家拟合0次；v2为{n2}/9组配对整池合格，新增配对拟合{len(fits)}次。另行GAN自身合格探索新增{len(unpaired["fits"])}次拟合，单独报告，不算配对实验成功。9个原GAN及AP、定义物化验收和每行0.25权重冻结；新增的转移包络是训练统计验收，不能称为闭合物理定律。', '',
             'v1按每slot固定单历史生成，静态donor失败或64次G耗尽均不换历史；v2是另一个已标版本的实验：先按相同映射/域/AP/21维转移包络筛真实donor候选，再预声明primary→同donor原生历史两阶段，每阶段最多64独立噪声，取首个联合通过。v2的回退改变了算法，不能把v2输出说成v1成功。', '',
             '任何缺quota或任一臂整池物化方向失败的seed，两新臂均不拟合；未拟合结果保留NA，不填0。整池相关方向通过也不等于每个生成过程具有化学因果解释。', '',
             '## 全部9个seed状态', '',
             helper.md_table(status, ['version', '验证期', 'seed', 'requested_total', 'accepted_pairs', 'paired_qualified',
                 'accepted_primary', 'accepted_fallback', 'static_control_rejected', 'noise_exhausted'],
                 dict(requested_total='原预算', accepted_pairs='实际接受', paired_qualified='整池合格',
                      accepted_primary='primary接受', accepted_fallback='native回退接受',
                      static_control_rejected='静态控制拒绝', noise_exhausted='噪声/候选耗尽')), '',
             '![全部固定种子接受率](figures/Fig01_v1与v2全部种子接受和资格.png)', '',
             'v1的静态控制拒绝与G64次耗尽分开记；控制未通过时G attempted=false，不当成G拒绝。v2的primary与原生回退接受分别记，原生回退不计新增跨AP历史覆盖。各个拒绝维度可以重叠，不能加起来当总拒绝率；G分母是实际候选次数，静态控制分母是进入阶段的slot。', '',
             '## 满quota之后仍须通过整池物化验收', '',
             helper.md_table(status, ['version', '验证期', 'seed', 'accepted_pairs', 'pool_GAN_passed', 'pool_donor_passed',
                 'gan_corr_pm_di', 'gan_corr_pm_ri', 'donor_corr_pm_di', 'donor_corr_pm_ri'],
                 dict(accepted_pairs='接受数', pool_GAN_passed='G整池通过', pool_donor_passed='donor整池通过',
                      gan_corr_pm_di='G ρPM,DI', gan_corr_pm_ri='G ρPM,RI',
                      donor_corr_pm_di='donor ρPM,DI', donor_corr_pm_ri='donor ρPM,RI')), '',
             '相关方向仍固定为PM–DI≤0、PM–RI代理量≥0；没有放宽阈值。即使某个GAN池自身通过，只要其匹配donor未通过，两臂的配对实验仍不得拟合，不能将N/N接受解释为整池合格。', '',
             '## 保存的预测结果：全部数据臂', '',
             helper.md_table(metric, fields, names), '',
             '真实数据三个展示槽复用同一seed42模型；新两臂仅使用整池共同合格seed。旧真实/重采样模型的其他组件不同，只是上下文参考；机制比较以新GAN减同历史mapped donor为主，并与同一合格seed子集的原GAN配对。', '',
             '## 同一合格seed子集的事件区间', '',
             helper.md_table(event, ['验证期', 'contrast', 'n_qualified_seeds', 'qualified_seeds', 'difference_high_rmse',
                 'conditional_95pct_lower', 'conditional_95pct_upper'],
                 dict(n_qualified_seeds='合格seed数', qualified_seeds='固定子集', difference_high_rmse='高值RMSE差',
                      conditional_95pct_lower='条件区间下限', conditional_95pct_upper='条件区间上限')), '',
             '差值为新臂减参考，负RMSE差表示改善。区间复用既有5000次事件索引，不新增抽样；条件于固定保存模型、联合生成资格及反复查看的验证资料。它不是新盲测，也不包含重新训练的不确定性。没有合格seed的折保留NA，不能据此声称零误差。', '',
             '## 峰值过程', '']
    if peak_drawn:
        lines += ['![同合格子集峰值过程](figures/Fig02_同合格种子峰值过程.png)', '',
                  '固定2023-01-05—15窗口。原GAN、新GAN与同历史donor使用相同合格seed子集，均值及全范围同时展示，失败seed不填0；阴影不是置信区间。真实峰当天预测与预测最大日观测另存，避免将滞后抬高当作跟上真实峰。', '']
    else:
        lines += ['主期没有配对合格模型，不绘制配对新预测曲线，也不编造配对主期RMSE或峰值收益。', '']
    exploratory = labeled(unpaired['table'])
    exploratory['数据臂'] = exploratory.arm.map({'old_GAN_matched': '同seed原GAN', 'qualified_context_gan': '仅G自身合格探索'})
    unpaired_events = labeled(unpaired['event'])
    lines += ['## 独立章节：仅GAN自身合格集的非配对探索', '',
              '原两次配对实验仍失败，未拟合任何不合格donor。另按“原完整N＋GAN池自身通过原物化验收”在读取验证之前冻结全部9组资格，保留3组，分别拟合一个同结构q75/26升幅专家。这个资格子集不代表全部9组效果，也不能识别纯GAN贡献。', '',
              helper.md_table(exploratory, ['验证期', 'seed', '数据臂', 'rmse_high', 'rmse_clean', 'rmse_high_rise',
                    'rmse_high_fall', 'false_alarm_count', 'peak_prediction'],
                    dict(rmse_high='高值RMSE', rmse_clean='普通日RMSE', rmse_high_rise='高值上升RMSE',
                         rmse_high_fall='高值回落RMSE', false_alarm_count='误报', peak_prediction='真实峰日预测')), '',
              '每个时期仅一个固定seed；不把三个时期当作三个同分布重复，不与原GAN三seed均值混用。对照为相同seed的原GAN，其他模型组件和真实权重冻结；只能评价覆盖安排、筛选与GAN端点联合策略的探索差异，缺少合格donor模型，因此不能据此证明GAN相对匹配对照有效。', '',
              helper.md_table(unpaired_events, ['验证期', 'qualified_seeds', 'n_qualified_seeds', 'n_event_clusters',
                    'difference_high_rmse', 'conditional_95pct_lower', 'conditional_95pct_upper'],
                    dict(qualified_seeds='自身合格seed', n_qualified_seeds='模型数', n_event_clusters='高值事件簇数',
                         difference_high_rmse='新G减同seed原G的高值RMSE', conditional_95pct_lower='条件区间下限',
                         conditional_95pct_upper='条件区间上限')), '',
              '这3条区间同样复用旧事件抽样索引，条件于该训练生成资格子集与固定单模型；不代表种子变异，不是新的盲测确认。不能把它们当作已失败的配对GAN贡献检验。', '',
              '![仅GAN自身合格探索](figures/Fig03_仅GAN自身合格探索_单种子峰值.png)', '',
              '主期只有seed2026，图为该单模型与同seed原GAN的保存预测，没有三seed范围或置信区间。它不是上文配对实验的预测结果。', '',
              '[全部9组自身资格](unpaired_all9_eligibility.csv) · [6行同seed保存指标](unpaired_same_seed_prediction_metrics.csv) · [3组点差](unpaired_same_seed_contrasts.csv) · [3次拟合的真实权重/正增量假质量核验](unpaired_training_weight_checks.csv)。', '',
              '## 实际历史与来源覆盖', '',
              '覆盖表包括原GAN、v1候选池和v2候选池；未合格池的0.25质量仅作候选权重诊断，并未进入拟合。按实际最终context统计原生回退，不能按primary计划冒充已实现的跨AP覆盖。', '',
              '同一来源聚合权重ESS=(总质量)²/Σ(来源质量²)，分别按context ID、历史事件/背景单元、donor锚点ID与donor来源计算。这个ESS只是质量集中度，不是独立事件数；新增独立真实事件始终为0。原GAN没有显式真实donor锚点，其donor项保留NA；新GAN的donor也是匹配重组对照锚点，不是GAN读入的真实端点。', '',
              '[45组逐seed覆盖与来源ESS](all_versions_source_coverage_and_ESS.csv) · [逐候选来源与质量](all_versions_candidate_source_weights.csv) · [完整拒绝维度](all_versions_rejection_dimensions.csv) · [全部逐seed预测指标](all_per_seed_prediction_metrics.csv) · [同合格子集配对差](matched_qualified_contrasts_per_seed.csv) · [峰幅和峰日偏移](peak_amplitude_and_timing_per_seed.csv)。', '',
              '样本数与总权重固定，并不保证上升专家的有效假样本质量相同：它只拟合Δ>0行。覆盖表和训练审计分别保留正增量假样本数与对应0.25质量，不进行额外重归一化。', '',
              '## 复核范围', '',
              '报告独立核验所有slot/候选尝试计数、首个接受顺序、CSV/NPZ/已接受ledger逐值一致、全部保存预测公式和误差指标；源SHA保持不变。未调用原始数据loader、模型或GAN，没有新增拟合、噪声或事件抽样。完整生成/训练实现核验由独立审计另存，报告不能用统计时序验收替代机理证明。', '']
    (REPORT / '完整结果.md').write_text('\n'.join(lines), encoding='utf-8')
    short = ['# 扩充实验结果', '', f'v1配对整池合格{n1}/9，新增配对拟合0；v2配对整池合格{n2}/9，新增配对拟合{len(fits)}。另行仅GAN自身合格探索拟合{len(unpaired["fits"])}次，不能算配对成功。', '',
             helper.md_table(metric[metric.fold.eq('main')], ['数据臂', 'n_display_seed_slots', 'rmse_high_mean', 'rmse_clean_mean', 'peak_prediction_mean'], names), '',
             '仅GAN自身合格探索另列：', '',
             helper.md_table(exploratory, ['验证期', 'seed', '数据臂', 'rmse_high', 'rmse_clean', 'peak_prediction'],
                 dict(rmse_high='高值RMSE', rmse_clean='普通日RMSE', peak_prediction='真实峰日预测')), '',
             '没有合格donor模型，不能识别纯GAN收益。未合格seed不填0；原生回退不计新增历史覆盖，同来源重复扩充不等于新增真实事件。这些仍是同一验证上的探索，正式模型未自动替换。']
    (REPORT / '简短汇报.md').write_text('\n'.join(short), encoding='utf-8')


def main():
    assert not REPORT.exists(), 'Refusing to overwrite report'
    track(__file__)
    track(helper.__file__)
    statuses, rejects, coverage, source_weights, audit, generation_tables = generation_data()
    table, summary, frames, fits, qualified, metric_error = prediction_data(generation_tables)
    contrasts, contrast_summary, event = matched_contrasts(table, qualified)
    unpaired = unpaired_data(statuses)
    assert all(sha(path) == digest for path, digest in HASHES.items())
    REPORT.mkdir()
    save('all_versions_generation_status.csv', statuses)
    save('all_versions_rejection_dimensions.csv', rejects)
    save('all_versions_source_coverage_and_ESS.csv', coverage)
    save('all_versions_candidate_source_weights.csv', source_weights)
    save('independent_slot_and_accepted_array_checks.csv', audit)
    save('all_per_seed_prediction_metrics.csv', table)
    save('all_method_arm_mean_sd.csv', summary)
    save('matched_qualified_contrasts_per_seed.csv', contrasts)
    save('matched_qualified_contrasts_mean_sd.csv', contrast_summary)
    save('conditional_event_intervals.csv', event)
    save('actual_new_rise_fit_counts.csv', fits)
    save('unpaired_all9_eligibility.csv', unpaired['eligibility'])
    save('unpaired_same_seed_prediction_metrics.csv', unpaired['table'])
    save('unpaired_same_seed_contrasts.csv', unpaired['contrasts'])
    save('unpaired_training_weight_checks.csv', unpaired['training'])
    save('unpaired_actual_new_fit_counts.csv', unpaired['fits'])
    save('unpaired_conditional_event_intervals.csv', unpaired['event'])
    peak_fields = KEYS+['peak_date', 'peak_observed', 'peak_prediction', 'maximum_prediction_date',
                        'maximum_prediction', 'observed_at_maximum_prediction', 'global_peak_date_offset_days']
    save('peak_amplitude_and_timing_per_seed.csv', table[peak_fields])
    figure_acceptance(statuses)
    peak_drawn = figure_peak(frames, qualified)
    figure_unpaired_peak(unpaired)
    write_report(statuses, summary, contrast_summary, event, coverage, fits, peak_drawn, unpaired)
    assert all(sha(path) == digest for path, digest in HASHES.items())
    dump(REPORT / 'report_integrity.json', dict(verified=True, new_fits=0, new_generated_rows=0, new_random_draws=0,
        generation_seed_version_checks=len(audit), coverage_rows=len(coverage), prediction_rows=len(table),
        actual_rise_fit_records=len(fits), qualified_seed_pairs=len(qualified), main_peak_plot_drawn=peak_drawn,
        prediction_formula_and_metric_max_abs_difference=metric_error,
        unpaired_rise_fit_records=len(unpaired['fits']), unpaired_formula_and_metric_max_abs_difference=unpaired['metric_error'],
        raw_dataset_read=False, old_test_numeric_read=False, source_unchanged=True, source_sha256=HASHES,
        output_sha256={str(path.relative_to(REPORT)): sha(path) for path in REPORT.rglob('*') if path.is_file()}))
    print(summary[['fold', 'arm', 'n_display_seed_slots', 'rmse_high_mean', 'rmse_clean_mean', 'peak_prediction_mean']].to_string(index=False))


if __name__ == '__main__':
    main()
