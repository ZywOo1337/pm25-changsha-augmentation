"""Independent read-only replay of train-only residual shrinkage (no fitting)."""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

import aligned_reference_pipeline_20261021 as data

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'outputs/patent_aligned_reference_20261021'
PREV = BASE / 'allocation_repair'
OUT = ROOT / 'outputs/patent_oof_residual_shrink_20261021'
SEEDS = [42, 2026, 3407]
ARM_MAP = {'R22': 'R22', 'G_phys': 'G_phys_pool',
           'G_no_cov': 'G_no_cov_pool', 'D_phys': 'D_phys_pool'}
ARMS = ['Nmean'] + [k+'_raw' for k in ARM_MAP] + [k+'_oof' for k in ARM_MAP]
TOL = 1e-10
ERRORS = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def js(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def csv(path, date=None):
    if date:
        dates = pd.read_csv(path, usecols=[date], dtype=str)[date]
        assert dates.notna().all() and dates.max() <= data.CAP
    return pd.read_csv(path, float_precision='round_trip', dtype={'fold': str})


def close(a, b, label):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, (label, a.shape, b.shape)
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b), err_msg=label)
    good = np.isfinite(a) & np.isfinite(b)
    err = float(np.max(abs(a[good]-b[good]))) if good.any() else 0.
    ERRORS[label] = max(ERRORS.get(label, 0.), err)
    np.testing.assert_allclose(a, b, rtol=0, atol=TOL, equal_nan=True, err_msg=label)


def scalar(a, b, label):
    if a is None or (isinstance(a, float) and np.isnan(a)):
        assert b is None or pd.isna(b), (label, a, b)
    elif isinstance(a, (bool, np.bool_)):
        assert bool(a) == bool(b), (label, a, b)
    elif isinstance(a, (int, float, np.integer, np.floating)):
        close([a], [b], label)
    else:
        assert str(a) == str(b), (label, a, b)


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    assert sklearn.__version__ == '1.7.2'
    assert (OUT/'completion.json').is_file(), 'Run only after completion'
    assert not (OUT/'independent_verification.json').exists(), 'Do not overwrite audit'
    before = {str(p): sha(p) for p in OUT.rglob('*') if p.is_file()}
    protected = js(OUT/'protected_sources.json')
    assert all(sha(p) == h for p, h in protected.items())
    protocol = js(OUT/'protocol_before_training.json')
    completion = js(OUT/'completion.json')
    frozen = js(OUT/'coefficients_frozen_before_evaluation.json')
    alphas = js(OUT/'alphas.json')
    assert protocol['status'] == 'frozen_before_new_fitting'
    assert protocol['numeric_cap'] == data.CAP and protocol['arms'] == ARMS
    assert protocol['seeds'] == SEEDS
    assert frozen['alphas_sha256'] == sha(OUT/'alphas.json')
    assert sha(ROOT/'run_patent_oof_shrink_20261021.py') == completion['runner_sha256']
    assert sha(OUT/'code_snapshot/run_patent_oof_shrink_20261021.py') == completion['runner_sha256']
    for x in (frozen, completion):
        assert x['new_HGB_fits'] == 9 and x['new_GAN_fits'] == 0
    assert frozen['no_outer_evaluation_rows_used']
    assert completion['alpha_frozen_before_historical_evaluation'] and not completion['outer_test_read']
    ft = datetime.fromisoformat(frozen['frozen_at'])
    pt = datetime.fromisoformat(protocol['frozen_at'])
    assert pt < ft <= datetime.fromisoformat(completion['completed_at'])
    frame, calendar, _ = data.load()
    assert list(data.FEATURES) == list(frame[data.FEATURES].columns)
    assert 'PM25' not in data.FEATURES
    xx, bb = data.inputs(frame.iloc[np.flatnonzero(calendar.evaluable)[:10]])
    hidden = frame.iloc[np.flatnonzero(calendar.evaluable)[:10]].copy()
    hidden['PM25'] = np.nan
    xh, bh = data.inputs(hidden)
    close(xx, xh, 'target_hidden_input'); close(bb, bh, 'target_hidden_baseline')
    original_ledger = csv(PREV/'fit_ledger.csv')
    inner_ledger = csv(OUT/'inner_fit_ledger.csv')
    all_oof = csv(OUT/'all_inner_oof_predictions.csv', 'date')
    assert len(inner_ledger) == 9 and not inner_ledger.duplicated(['fold', 'block']).any()
    assert len(list(OUT.glob('fold_*/inner_*/R22_inner.joblib'))) == 9
    assert not list(OUT.glob('**/*.pt')) and not list(OUT.glob('**/*.pth'))
    expected_oof = []
    for fold in data.FOLDS:
        name = fold[0]
        train = csv(BASE/f'fold_{name}/real_train.csv', 'Date')
        ids, _, _ = data.fold_ids(calendar, fold)
        assert train.Date.tolist() == frame.Date.iloc[ids].tolist()
        close(train[data.FULL+data.NEIGH], frame.iloc[ids][data.FULL+data.NEIGH], 'outer_training_values')
        td = pd.to_datetime(train.Date)
        source = pd.to_datetime(calendar.source_stamp_last.iloc[ids]).reset_index(drop=True)
        assert (source == td+pd.Timedelta(days=1)).all()
        assert (source <= pd.Timestamp(fold[1])+pd.Timedelta(hours=23)).all()
        days = pd.date_range(td.max()-pd.Timedelta(days=364), td.max(), freq='D')
        rows = []
        for block_id, block in enumerate(np.array_split(days, 3)):
            start, end = pd.Timestamp(block[0]), pd.Timestamp(block[-1])
            cutoff = start-pd.Timedelta(days=8)+pd.Timedelta(hours=23)
            ti = np.flatnonzero(source.le(cutoff))
            vi = np.flatnonzero(td.between(start, end))
            assert len(ti) >= 200 and len(vi) and np.intersect1d(ti, vi).size == 0
            assert source.iloc[ti].max() < start
            bd = OUT/f'fold_{name}/inner_{block_id}'
            receipt, pre = js(bd/'fit_receipt.json'), js(bd/'before_fit.json')
            assert pt < datetime.fromisoformat(receipt['completed_at']) < ft
            for key, value in pre.items():
                scalar(value, receipt[key], 'receipt_'+key)
            expected = dict(fold=name, block=block_id, block_start=str(start.date()), block_end=str(end.date()),
                source_cutoff=str(cutoff), first_training_label=train.Date.iloc[ti[0]],
                last_training_label=train.Date.iloc[ti[-1]], last_training_source=str(source.iloc[ti].max()),
                n_train=len(ti), n_oof=len(vi), n_oof_high=int((train.PM25.iloc[vi]>75).sum()),
                oof_first_available=train.Date.iloc[vi[0]], oof_last_available=train.Date.iloc[vi[-1]],
                first_source_gap_days=float((start-source.iloc[ti].max())/pd.Timedelta(days=1)),
                no_GAN_or_AP_in_inner_fit=True, random_state=42)
            ledger_row = inner_ledger[(inner_ledger.fold==name)&(inner_ledger.block==block_id)].iloc[0]
            for key, value in expected.items():
                scalar(value, receipt[key], 'inner_receipt_'+key)
                scalar(value, ledger_row[key], 'inner_ledger_'+key)
            mp = bd/'R22_inner.joblib'
            assert sha(mp) == receipt['checkpoint_sha256'] == ledger_row.checkpoint_sha256
            model = joblib.load(mp)
            assert list(model.feature_names_in_) == data.FEATURES
            old = original_ledger[(original_ledger.fold==name)&(original_ledger.seed==42)&(original_ledger.arm=='R22')].iloc[0]
            assert model.get_params() == joblib.load(old.path).get_params()
            val = train.iloc[vi]
            with threadpool_limits(limits=2):
                q = model.predict(val[data.FEATURES])
            b = (val.XT_same_day_PM.to_numpy()+val.ZZ_same_day_PM.to_numpy())/2
            r = val.PM25.to_numpy()-b
            witness = csv(bd/'oof_predictions.csv', 'date')
            assert witness.date.tolist() == val.Date.tolist()
            for key, value in {'reference_pm25':val.PM25, 'neighbour_mean':b,
                               'target_residual':r, 'predicted_residual':q}.items():
                close(value, witness[key], 'inner_'+key)
            for key, value in {'sum_rq':float(np.sum(r*q)), 'sum_q2':float(np.sum(q*q)),
                               'alpha1_mse':float(np.mean((r-q)**2)), 'alpha0_mse':float(np.mean(r*r))}.items():
                scalar(value, receipt[key], 'inner_'+key)
            witness.insert(0, 'block', block_id); witness.insert(0, 'fold', name)
            rows.append(witness)
        joined = pd.concat(rows, ignore_index=True)
        assert joined.date.is_unique
        expected_oof.append(joined)
        r, q = joined.target_residual.to_numpy(), joined.predicted_residual.to_numpy()
        num, den = float(np.sum(r*q)), float(np.sum(q*q))
        raw = num/den if den>1e-12 else 0.
        alpha = float(min(1., max(0., raw)))
        a = alphas[name]
        for key, value in {'sum_rq':num,'sum_q2':den,'raw_alpha':raw,'alpha':alpha,
            'n_oof':len(joined),'n_oof_high':int((joined.reference_pm25>75).sum()),
            'oof_first':joined.date.min(),'oof_last':joined.date.max(),
            'calibration_mse_alpha0':float(np.mean(r*r)),
            'calibration_mse_alpha1':float(np.mean((r-q)**2)),
            'calibration_mse_alpha_fitted':float(np.mean((r-alpha*q)**2)),
            'n_negative_before_projection':int((joined.neighbour_mean+alpha*q<0).sum())}.items():
            scalar(value, a[key], 'alpha_'+key)
        assert a['source_training_sha256'] == sha(BASE/f'fold_{name}/real_train.csv')
        assert a['calibration_not_independent_validation']
    combined = pd.concat(expected_oof, ignore_index=True)
    pd.testing.assert_frame_equal(combined, all_oof, check_exact=False, rtol=0, atol=TOL)

    saved = csv(OUT/'predictions_full_calendar.csv', 'date')
    old_predictions = csv(PREV/'predictions_full_calendar.csv', 'date')
    old_mean_path = ROOT/'diagnostics/result_evidence_20261021/零训练邻城均值_完整日历.csv'
    old_mean = csv(old_mean_path, 'date')
    mean_hash = sha(old_mean_path)
    fm, em = csv(OUT/'fold_metrics.csv'), csv(OUT/'event_metrics.csv')
    reuse = csv(OUT/'outer_model_reuse.csv')
    assert len(saved) == 1089*27 and len(fm) == 81 and len(reuse) == 36
    assert not saved.duplicated(['fold','seed','arm','date']).any()
    assert not fm.duplicated(['fold','seed','arm']).any()
    computed_metrics, computed_events = [], []
    group_count = raw_count = 0
    for fold in data.FOLDS:
        name = fold[0]
        _, _, ev = data.fold_ids(calendar, fold)
        ok = calendar.evaluable.iloc[ev].to_numpy(bool)
        dates = calendar.date.iloc[ev].to_numpy()
        val = frame.iloc[ev[ok]]
        b = (val.XT_same_day_PM.to_numpy()+val.ZZ_same_day_PM.to_numpy())/2
        y = frame.PM25.iloc[ev].to_numpy()
        oldb = old_mean[old_mean.fold==name]
        assert oldb.date.tolist() == dates.tolist()
        close(b, oldb.predicted_neighbour_mean.to_numpy()[ok], 'old_alpha0_mean')
        for seed in SEEDS:
            outputs = {'Nmean': b}
            for short, inherited in ARM_MAP.items():
                lr = original_ledger[(original_ledger.fold==name)&(original_ledger.seed==seed)&(original_ledger.arm==inherited)].iloc[0]
                rr = reuse[(reuse.fold==name)&(reuse.seed==seed)&(reuse.arm==short)].iloc[0]
                assert rr.path == lr.path and sha(lr.path) == lr.model_sha256 == rr.checkpoint_sha256
                assert int(rr.added_rows) == int(lr.added_rows)
                model = joblib.load(lr.path)
                assert list(model.feature_names_in_) == data.FEATURES
                with threadpool_limits(limits=2):
                    q = model.predict(val[data.FEATURES])
                outputs[short+'_raw'] = np.maximum(0, b+q)
                outputs[short+'_oof'] = np.maximum(0, b+alphas[name]['alpha']*q)
                prior = old_predictions[(old_predictions.fold==name)&(old_predictions.seed==seed)&(old_predictions.arm==inherited)]
                assert prior.date.tolist() == dates.tolist()
                np.testing.assert_array_equal(prior.evaluable, ok)
                close(prior.reference_pm25, y, 'frozen_reference')
                close(prior.predicted_pm25.to_numpy()[ok], outputs[short+'_raw'], 'old_raw_replay')
                assert prior.predicted_pm25.isna().to_numpy()[~ok].all()
                raw_count += 1
            for arm in ARMS:
                expected = np.full(len(ev), np.nan); expected[ok] = outputs[arm]
                sp = saved[(saved.fold==name)&(saved.seed==seed)&(saved.arm==arm)]
                assert sp.date.tolist() == dates.tolist()
                np.testing.assert_array_equal(sp.evaluable, ok)
                close(y, sp.reference_pm25, 'full_calendar_reference')
                close(expected, sp.predicted_pm25, 'outer_replay')
                expected_alpha = 0 if arm=='Nmean' else (1 if arm.endswith('_raw') else alphas[name]['alpha'])
                close(sp.alpha, np.full(len(sp), expected_alpha), 'all_shared_alphas')
                metric, events = data.evaluate_calendar(dates, y, expected, ok)
                stored = fm[(fm.fold==name)&(fm.seed==seed)&(fm.arm==arm)].iloc[0]
                for key, value in metric.items(): scalar(value, stored[key], 'fold_'+key)
                computed_metrics.append(dict(fold=name, seed=seed, arm=arm, **metric))
                computed_events.extend(dict(fold=name, seed=seed, arm=arm, **e) for e in events)
                group_count += 1
    expected_events = pd.DataFrame(computed_events)
    assert len(expected_events) == len(em)
    for key in expected_events:
        for a, b in zip(expected_events[key], em[key]): scalar(a, b, 'event_'+key)
    comp_fm = pd.DataFrame(computed_metrics)
    pooled = csv(OUT/'pooled_metrics.csv')
    sums = ['n_observed_events','n_matched_events','n_missed_events','n_false_predicted_events',
            'matched_peak_time_absolute_error_sum','n_boundary_censored_events','false_alarm_count','missed_high_count']
    for (seed, arm), g in saved.groupby(['seed','arm']):
        valid = g[g.evaluable]
        y, p = valid.reference_pm25.to_numpy(), valid.predicted_pm25.to_numpy()
        e, high = p-y, y>75
        assert len(y)==1020 and high.sum()==117
        row = pooled[(pooled.seed==seed)&(pooled.arm==arm)].iloc[0]
        vals = dict(n=len(y), calendar_n=len(g), n_high=int(high.sum()),
            rmse_all=float(np.sqrt(np.average(e**2))), rmse_high=float(np.sqrt(np.average(e[high]**2))),
            rmse_clean=float(np.sqrt(np.average(e[~high]**2))), mae=float(np.average(abs(e))),
            bias=float(np.average(e)), r2=float(1-np.sum(e**2)/np.sum((y-np.mean(y))**2)))
        ff = comp_fm[(comp_fm.seed==seed)&(comp_fm.arm==arm)]
        vals.update({k:int(ff[k].sum()) for k in sums})
        vals['matched_peak_time_mae'] = vals['matched_peak_time_absolute_error_sum']/vals['n_matched_events']
        for key, value in vals.items(): scalar(value, row[key], 'pooled_'+key)
    means = csv(OUT/'mean_seed_metrics.csv').set_index('arm')
    expected_means = pooled.drop(columns='seed').groupby('arm').mean(numeric_only=True)
    close(means.loc[ARMS,expected_means.columns], expected_means.loc[ARMS], 'seed_mean_metrics')
    fixed = csv(OUT/'fixed_dates_all_seeds.csv','date')
    selected = saved[saved.date.isin(['2018-12-01','2019-09-21','2021-01-05','2020-12-28','2021-01-28'])].reset_index(drop=True)
    pd.testing.assert_frame_equal(fixed, selected, check_exact=False, rtol=0, atol=TOL)
    assert not fixed[fixed.date=='2019-09-21'].evaluable.any()
    peaks = csv(OUT/'highest_peaks_all_seeds.csv')
    for col in peaks:
        for a, b in zip(comp_fm[col], peaks[col]): scalar(a, b, 'highest_'+col)
    banks = js(PREV/'all_qualifications.json')
    nqual = sum(x['qualified'] for x in banks if x['route']=='phys')
    decision = js(OUT/'adoption_decision.json')
    assert nqual==5 and decision['physics_banks_qualified']==5 and decision['physics_banks_total']==9
    assert not decision['adopt'] and not decision['old_all_bank_qualification_gate_met']
    assert decision['original_main_model_retained'] and not decision['second_peak_solved']
    assert group_count==81 and raw_count==36
    assert all(sha(p)==h for p,h in protected.items())
    assert all(sha(p)==h for p,h in before.items()) and sha(old_mean_path)==mean_hash
    result = dict(passed=True, no_new_training_in_audit=True, new_inner_HGB_checkpoints=9,
        new_GAN_checkpoints=0, inner_model_replays=9, old_raw_model_replays=36,
        fold_seed_arm_replays=81, pooled_groups=27, numeric_cap=data.CAP,
        outer_test_read=False, complete_calendar_and_missingness_identical=True,
        inner_calendar_and_actual_source_cutoffs_verified=True,
        alpha_formula_recomputed_from_real_only_inner_OOF=True,
        alpha_frozen_before_historical_scoring=True, current_target_absent_from_features=True,
        alpha0_matches_frozen_neighbour_mean=True, alpha1_matches_frozen_models=True,
        protected_sources_unchanged=True, all_run_artifacts_unchanged=True,
        physics_qualification_unchanged='5/9', adoption_false=True,
        errors=ERRORS, max_numeric_difference=max(ERRORS.values()),
        audit_script_sha256=sha(__file__), runtime=dict(python=sys.executable,numpy=np.__version__,sklearn=sklearn.__version__),
        audit_sources_sha256=before, additional_source_sha256={str(old_mean_path):mean_hash},
        caveat='Event definition reuses independently reviewed evaluate_calendar; replay checks receipts and saved models, not unrecorded historical process execution.')
    (OUT/'independent_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['errors','audit_sources_sha256','additional_source_sha256']},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
