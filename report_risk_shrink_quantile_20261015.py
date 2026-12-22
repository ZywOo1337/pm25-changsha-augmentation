"""Saved-prediction-only report and independent arithmetic audit of risk shrinkage.

No estimators are loaded or fitted. No policy is selected from outer results.
"""
from pathlib import Path
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import report_high_concentration_optimization as drawing

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/risk_shrink_quantile_20261015'
REPORT, FIGURES = OUT / 'report', OUT / 'report/figures'
FOLDS = ('main', 'historical_2020', 'historical_2021')
SEEDS = (42, 2026, 3407)
ARMS = ('real_only', 'bootstrap', 'parent_epoch100')
FIXED = ('squared_error', 'quantile_0p75', 'risk_power1', 'risk_power2')
OBJECTIVES = (*FIXED, 'training_selected')
KEYS, GROUPS = ('fold', 'seed', 'arm', 'objective'), ('fold', 'arm', 'objective')
LABELS = {'squared_error': '原平方误差', 'quantile_0p75': '直接q75',
          'risk_power1': '风险收缩k=1', 'risk_power2': '风险收缩k=2',
          'training_selected': '训练内选定'}
ARM_LABELS = {'real_only': '真实数据', 'bootstrap': '配额重采样', 'parent_epoch100': '原物化约束GAN'}
COLORS = ('#444444', '#D55E00', '#0072B2', '#009E73')
MARKERS = ('o', '^', 's', 'D')
FOLD_LABELS = drawing.FOLD_LABELS
METRICS = ('rmse_all', 'rmse_pollution', 'rmse_clean', 'bias_pollution',
           'below_fraction_pollution', 'rmse_gt115', 'rmse_gt150', 'peak_prediction')
MM, UNIT, HASHES = 1 / 25.4, 'μg·m⁻³', {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    path = Path(path); HASHES[str(path)] = sha(path)
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path):
    path = Path(path); HASHES[str(path)] = sha(path)
    return pd.read_csv(path, float_precision='round_trip')


def save(name, frame):
    frame.to_csv(REPORT / name, index=False, encoding='utf-8-sig')


def recompute(y, p):
    """Independent NumPy implementation of every saved scalar metric."""
    e = p - y
    result = dict(n=len(y), rmse_all=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(abs(e))),
                  r2=float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)),
                  bias_all=float(e.mean()), n_negative_prediction=int((p < 0).sum()),
                  largest_5_error_SSE_fraction=float(np.sort(e ** 2)[-5:].sum() / np.sum(e ** 2)))
    for tag, mask in [('pollution', y > 75), ('clean', y <= 75), ('gt115', y > 115), ('gt150', y > 150)]:
        error = e[mask]
        result.update({f'n_{tag}': int(mask.sum()), f'rmse_{tag}': float(np.sqrt(np.mean(error ** 2))),
                       f'mae_{tag}': float(np.mean(abs(error))), f'bias_{tag}': float(error.mean())})
        if tag != 'clean':
            below, above = float((error < 0).mean()), float((error > 0).mean())
            result.update({f'below_fraction_{tag}': below, f'above_fraction_{tag}': above,
                           f'sign_imbalance_{tag}': abs(below - above), f'median_error_{tag}': float(np.median(error))})
    high, predicted_high = y > 75, p > 75
    tp, fp, fn = int((high & predicted_high).sum()), int((~high & predicted_high).sum()), int((high & ~predicted_high).sum())
    result.update(pollution_precision=tp / (tp + fp) if tp + fp else 0.,
                  pollution_recall=tp / (tp + fn) if tp + fn else 0.,
                  pollution_f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.,
                  peak_observed=float(y[np.argmax(y)]), peak_prediction=float(p[np.argmax(y)]))
    return result


def scalar_check(record, values):
    error = 0.
    for name, value in values.items():
        if name not in record.index:
            continue
        old = record[name]
        if pd.isna(value):
            assert pd.isna(old), (name, old, value)
        else:
            error = max(error, abs(float(old) - float(value)))
            np.testing.assert_allclose(old, value, rtol=1e-12, atol=1e-10, err_msg=name)
    return error


def policy_check(frame, objective):
    p = frame.predicted_pm25.to_numpy(float)
    a, b, r = (frame[name].to_numpy(float) for name in ('original_prediction', 'quantile_prediction', 'risk_score'))
    assert np.isfinite(frame.drop(columns=['date']).to_numpy(float)).all()
    assert ((r >= 0) & (r <= 1)).all()
    power = int(objective[-1]) if objective.startswith('risk_power') else None
    expected = a if objective == 'squared_error' else b if objective == 'quantile_0p75' else a + r ** power * (b - a)
    formula_error = float(np.max(abs(p - expected)))
    np.testing.assert_allclose(p, expected, rtol=0, atol=1e-10)
    np.testing.assert_allclose(frame.correction, p - a, rtol=0, atol=1e-10)
    bound_error = max(0., float(np.max(np.minimum(a, b) - p)), float(np.max(p - np.maximum(a, b))))
    assert bound_error < 1e-10
    return formula_error, bound_error


def audit_inner(frozen, protocol):
    inner = read_csv(OUT / 'inner_metrics.csv')
    comparisons = read_csv(OUT / 'inner_comparisons.csv')
    assert len(inner) == 20 and len(comparisons) == 12
    assert frozen['protocol_sha256'] == sha(OUT / 'protocol_before_fitting.json')
    assert frozen['inner_metrics_sha256'] == sha(OUT / 'inner_metrics.csv')
    assert frozen['inner_comparisons_sha256'] == sha(OUT / 'inner_comparisons.csv')
    maximum = formula = convex = 0.
    for row in inner.itertuples(index=False):
        frame = read_csv(OUT / 'inner' / f'year_{row.year}' / row.spec_id / row.objective / 'predictions.csv')
        maximum = max(maximum, scalar_check(pd.Series(row._asdict()), recompute(frame.observed_pm25.to_numpy(), frame.predicted_pm25.to_numpy())))
        f, c = policy_check(frame, row.objective); formula, convex = max(formula, f), max(convex, c)
    for fold in FOLDS:
        decision = frozen['decisions'][fold]
        eligible = []
        for method in ('risk_power1', 'risk_power2'):
            passed, scores = [], []
            for year in decision['inner_years']:
                group = inner.loc[inner.year.eq(year) & inner.spec_id.eq(decision['spec']['id'])].set_index('objective')
                old, new = group.loc['squared_error'], group.loc[method]
                near_zero = abs(old.bias_pollution) < 1
                values = dict(high_ratio=new.rmse_pollution / old.rmse_pollution,
                              bias_ratio=abs(new.bias_pollution) / max(abs(old.bias_pollution), 1e-8),
                              all_ratio=new.rmse_all / old.rmse_all,
                              clean_ratio=new.rmse_clean / old.rmse_clean,
                              sign_change=new.sign_imbalance_pollution - old.sign_imbalance_pollution)
                bias_pass = abs(new.bias_pollution) <= abs(old.bias_pollution) if near_zero else values['bias_ratio'] <= .9
                result = values['high_ratio'] <= .95 and bias_pass and values['all_ratio'] <= 1.05 and values['clean_ratio'] <= 1.10 and values['sign_change'] <= 1e-12
                record = comparisons.loc[comparisons.fold.eq(fold) & comparisons.year.eq(year) & comparisons.method.eq(method)]
                assert len(record) == 1
                record = record.iloc[0]
                maximum = max(maximum, scalar_check(record, values))
                assert bool(record.passed) == bool(result)
                assert bool(record.near_zero_bias) == bool(near_zero)
                assert bool(record.absolute_bias_pass) == bool(bias_pass)
                passed.append(result)
                scores.append(.6 * values['high_ratio'] + .3 * values['bias_ratio'] + .1 * values['all_ratio'])
            if all(passed):
                eligible.append((float(np.mean(scores)), method))
        expected = min(eligible)[1] if eligible else 'squared_error'
        assert decision['selected'] == expected and decision['fallback'] == (not bool(eligible))
        assert sorted(decision['eligible']) == sorted([list(x) for x in eligible])
    save('inner_metrics_all_20_rows.csv', inner)
    save('inner_guards_all_12_rows.csv', comparisons)
    return dict(inner_prediction_files_recomputed=20, inner_decisions_independently_reproduced=True,
                maximum_inner_metric_difference=maximum, maximum_inner_formula_difference=formula,
                maximum_inner_convex_bound_violation=convex)


def completed_data():
    done = read_json(OUT / 'experiment_complete.json')
    assert done['completed'] and done['actual_new_model_fits'] == 0
    assert done['new_GAN_fits'] == done['new_regressor_fits'] == done['new_risk_fits'] == 0
    assert done['no_test_scoring'] and not done['old_incumbents_replaced']
    assert done['only_training_inner_selection'] and done['existing_validation_is_exploratory']
    protocol = read_json(OUT / 'protocol_before_fitting.json')
    frozen = read_json(OUT / 'inner_selection_frozen.json')
    assert frozen['no_outer_data_used'] and protocol['no_outer_selection'] and protocol['no_fits']
    assert protocol['fixed_powers'] == [1, 2] and not protocol['prediction_clipping']
    inner_checks = audit_inner(frozen, protocol)
    source = read_csv(OUT / 'validation_metrics.csv')
    bins = read_csv(OUT / 'concentration_bin_metrics.csv')
    risks = read_csv(OUT / 'risk_bin_diagnostics.csv')
    assert len(source) == done['outer_prediction_rows'] == 135
    assert len(bins) == done['outer_bin_rows'] == len(risks) == 675
    assert not source.duplicated(list(KEYS)).any()
    assert set(source.fold) == set(FOLDS) and set(source.arm) == set(ARMS)
    assert set(source.seed) == set(SEEDS) and set(source.objective) == set(OBJECTIVES)
    frames, rows, new_bins, new_risks, peaks, observations, fold_risk = {}, [], [], [], [], {}, {}
    metric_error = bin_error = risk_error = formula_error = convex_error = 0.
    expected_n = {'main': 549, 'historical_2020': 365, 'historical_2021': 365}
    for fold in FOLDS:
        chosen = frozen['decisions'][fold]['selected']
        for seed in SEEDS:
            for arm in ARMS:
                baseline_components = None
                for objective in OBJECTIVES:
                    key = fold, seed, arm, objective
                    record = source.loc[source.fold.eq(fold) & source.seed.eq(seed) & source.arm.eq(arm) & source.objective.eq(objective)]
                    assert len(record) == 1
                    record = record.iloc[0]
                    effective = chosen if objective == 'training_selected' else objective
                    assert record.selected == effective
                    frame = read_csv(OUT / f'fold_{fold}' / f'seed_{seed}' / arm / objective / 'predictions.csv')
                    assert len(frame) == expected_n[fold] and frame.date.is_unique
                    policy = read_json(OUT / f'fold_{fold}' / f'seed_{seed}' / arm / objective / 'policy.json')
                    assert policy['selected'] == effective and policy['new_fits'] == 0 and not policy['prediction_clipping']
                    obs = frame[['date', 'observed_pm25']]
                    if fold in observations:
                        pd.testing.assert_frame_equal(obs, observations[fold], check_exact=True)
                        np.testing.assert_array_equal(frame.risk_score, fold_risk[fold])
                    else:
                        observations[fold], fold_risk[fold] = obs, frame.risk_score.to_numpy()
                    components = frame[['original_prediction', 'quantile_prediction', 'risk_score']]
                    if objective == 'squared_error':
                        baseline_components = components
                    else:
                        pd.testing.assert_frame_equal(components, baseline_components, check_exact=True)
                    if objective == 'training_selected':
                        pd.testing.assert_frame_equal(frame, frames[fold, seed, arm, chosen], check_exact=True)
                    if arm == 'real_only' and seed != 42:
                        pd.testing.assert_frame_equal(frame, frames[fold, 42, arm, objective], check_exact=True)
                    fe, ce = policy_check(frame, effective)
                    formula_error, convex_error = max(formula_error, fe), max(convex_error, ce)
                    y, p, r = (frame[name].to_numpy(float) for name in ('observed_pm25', 'predicted_pm25', 'risk_score'))
                    values = recompute(y, p)
                    assert (p >= 0).all()
                    metric_error = max(metric_error, scalar_check(record, values))
                    row = {k: record[k] for k in KEYS}
                    row.update(selected=effective, peak_date=frame.date.iloc[int(np.argmax(y))], **values)
                    assert record.peak_date == row['peak_date']
                    rows.append(row); frames[key] = frame
                    pi = int(np.argmax(y))
                    peaks.append({**{k: record[k] for k in KEYS}, 'date': row['peak_date'],
                                  'observed_pm25': y[pi], 'predicted_pm25': p[pi],
                                  'original_prediction': frame.original_prediction.iloc[pi],
                                  'quantile_prediction': frame.quantile_prediction.iloc[pi],
                                  'risk_score': r[pi], 'error': p[pi] - y[pi]})
                    selector = bins.fold.eq(fold) & bins.seed.eq(seed) & bins.arm.eq(arm) & bins.objective.eq(objective)
                    reference_bins = bins.loc[selector]
                    reference_risks = risks.loc[risks.fold.eq(fold) & risks.seed.eq(seed) & risks.arm.eq(arm) & risks.objective.eq(objective)]
                    assert len(reference_bins) == len(reference_risks) == 5
                    for index, (lo, hi) in enumerate([(-np.inf, 35), (35, 75), (75, 115), (115, 150), (150, np.inf)]):
                        mask = (y > lo) & (y <= hi); e = p[mask] - y[mask]
                        value = dict(bin_index=index, n=int(mask.sum()), rmse=float(np.sqrt(np.mean(e ** 2))) if len(e) else np.nan,
                                     bias=float(e.mean()) if len(e) else np.nan, below_fraction=float((e < 0).mean()) if len(e) else np.nan)
                        bin_error = max(bin_error, scalar_check(reference_bins.loc[reference_bins.bin_index.eq(index)].iloc[0], value))
                        new_bins.append({**{k: record[k] for k in KEYS}, **value})
                    for index in range(5):
                        mask = (r >= index * .2) & ((r < (index + 1) * .2) if index < 4 else (r <= 1))
                        e = p[mask] - y[mask]
                        value = dict(risk_bin=index, n=int(mask.sum()), mean_score=float(r[mask].mean()) if mask.any() else np.nan,
                                     high_fraction=float((y[mask] > 75).mean()) if mask.any() else np.nan,
                                     rmse=float(np.sqrt(np.mean(e ** 2))) if len(e) else np.nan,
                                     mean_abs_correction=float(abs(p[mask] - frame.original_prediction.to_numpy()[mask]).mean()) if mask.any() else np.nan)
                        risk_error = max(risk_error, scalar_check(reference_risks.loc[reference_risks.risk_bin.eq(index)].iloc[0], value))
                        new_risks.append({**{k: record[k] for k in KEYS}, **value})
    bounds = read_csv(OUT / 'diagnostics/convex_family_lower_bound_diagnostic.csv')
    bound_error = 0.
    for record in bounds.itertuples(index=False):
        frame = frames[record.fold, record.seed, record.arm, 'squared_error']
        mask = frame.observed_pm25.to_numpy() > record.threshold
        y, a, b = (frame[name].to_numpy()[mask] for name in ('observed_pm25', 'original_prediction', 'quantile_prediction'))
        upper, lower = np.maximum(a, b), np.minimum(a, b)
        closest_with_outcome = np.clip(y, lower, upper)
        values = dict(n=int(mask.sum()), mse_rmse=float(np.sqrt(np.mean((a - y) ** 2))),
                      q75_rmse=float(np.sqrt(np.mean((b - y) ** 2))),
                      outcome_aware_convex_RMSE_lower_bound=float(np.sqrt(np.mean((closest_with_outcome - y) ** 2))),
                      observed_above_both_count=int((y > upper).sum()), observed_above_both_fraction=float((y > upper).mean()),
                      mean_risk_score=float(frame.risk_score.to_numpy()[mask].mean()))
        bound_error = max(bound_error, scalar_check(pd.Series(record._asdict()), values))
        assert record.bound_is_outcome_aware_not_model_result
    assert len(bounds) == 81
    rows, bins, risks, peaks = (pd.DataFrame(x) for x in (rows, new_bins, new_risks, peaks))
    save('all_135_prediction_configurations_per_seed.csv', rows)
    save('all_675_concentration_bins_per_seed.csv', bins)
    save('all_675_risk_bins_per_seed.csv', risks)
    save('all_fold_peak_dates_per_seed.csv', peaks)
    save('outcome_aware_convex_bounds_not_model_results.csv', bounds)
    return rows, bins, risks, peaks, bounds, frames, protocol, frozen, done, dict(
        **inner_checks, prediction_files_recomputed=135, concentration_bins_recomputed=675, risk_bins_recomputed=675,
        maximum_metric_difference=metric_error, maximum_bin_difference=bin_error, maximum_risk_bin_difference=risk_error,
        maximum_formula_difference=formula_error, maximum_convex_bound_violation=convex_error,
        diagnostic_bound_rows_recomputed=81, maximum_diagnostic_bound_difference=bound_error,
        selected_predictions_equal_frozen_candidate_exact=True, real_only_three_seed_slots_share_predictions_exact=True,
        common_real_prefix_risk_across_all_arms_and_seeds_exact=True,
        observations_same_across_all_configurations=True, no_model_fits_or_model_loads_in_report=True,
        observations_sha256={fold: hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest() for fold, frame in observations.items()})


def summarize(rows, fields=METRICS, groups=GROUPS):
    result = []
    for key, group in rows.groupby(list(groups), sort=False):
        item = dict(zip(groups, key)); item['display_seed_slots'] = len(group)
        item['independent_models'] = 1 if item.get('arm') == 'real_only' else len(group)
        for field in fields:
            item[field + '_mean'] = float(group[field].mean())
            item[field + '_sd'] = float(group[field].std(ddof=1))
        result.append(item)
    return pd.DataFrame(result)


def contrast_values(old, direct, new):
    """Tradeoff measured in RMSE units; percentage ratios only when denominator >0."""
    gain = old.rmse_pollution - direct.rmse_pollution
    cost = direct.rmse_clean - old.rmse_clean
    retained = old.rmse_pollution - new.rmse_pollution
    removed = direct.rmse_clean - new.rmse_clean
    return dict(direct_q75_high_gain=gain, retained_high_gain=retained,
                retained_high_gain_pct=100 * retained / gain if gain > 0 else np.nan,
                direct_q75_clean_cost=cost, remaining_clean_cost=new.rmse_clean - old.rmse_clean,
                removed_clean_cost=removed, removed_clean_cost_pct=100 * removed / cost if cost > 0 else np.nan)


def contrasts(rows, summary):
    paired, tradeoffs = [], []
    for (fold, seed, arm), group in rows.groupby(['fold', 'seed', 'arm'], sort=False):
        group = group.set_index('objective')
        for objective in OBJECTIVES:
            new = group.loc[objective]
            for reference in ('squared_error', 'quantile_0p75'):
                old = group.loc[reference]
                item = dict(fold=fold, seed=seed, arm=arm, objective=objective, reference=reference)
                for field in METRICS:
                    item[field + '_difference'] = float(new[field] - old[field])
                    if field.startswith('rmse'):
                        item[field + '_change_pct'] = float(100 * (new[field] / old[field] - 1))
                paired.append(item)
            if objective.startswith('risk_power'):
                tradeoffs.append(dict(fold=fold, seed=seed, arm=arm, objective=objective,
                    **contrast_values(group.loc['squared_error'], group.loc['quantile_0p75'], new)))
    paired, tradeoffs = pd.DataFrame(paired), pd.DataFrame(tradeoffs)
    save('all_paired_differences_vs_MSE_and_direct_q75_per_seed.csv', paired)
    save('all_paired_differences_vs_MSE_and_direct_q75_mean_sd.csv', summarize(paired,
        [c for c in paired if c not in (*KEYS, 'reference')], ('fold', 'arm', 'objective', 'reference')))
    save('q75_clean_cost_removed_and_high_gain_retained_per_seed.csv', tradeoffs)
    mean_tradeoffs = []
    for (fold, arm), group in summary.groupby(['fold', 'arm'], sort=False):
        group = group.set_index('objective')
        simple = {method: pd.Series({field: group.loc[method, field + '_mean'] for field in METRICS}) for method in FIXED}
        for objective in ('risk_power1', 'risk_power2'):
            mean_tradeoffs.append(dict(fold=fold, arm=arm, objective=objective,
                **contrast_values(simple['squared_error'], simple['quantile_0p75'], simple[objective])))
    mean_tradeoffs = pd.DataFrame(mean_tradeoffs)
    save('q75_tradeoff_ratios_from_three_seed_mean_metrics.csv', mean_tradeoffs)
    increments = []
    for (fold, seed, objective), group in rows.groupby(['fold', 'seed', 'objective'], sort=False):
        group = group.set_index('arm'); gan = group.loc['parent_epoch100']
        for reference in ('real_only', 'bootstrap'):
            other = group.loc[reference]
            item = dict(fold=fold, seed=seed, objective=objective, reference=reference)
            for field in METRICS:
                item[field + '_difference'] = float(gan[field] - other[field])
                if field.startswith('rmse'):
                    item[field + '_change_pct'] = float(100 * (gan[field] / other[field] - 1))
            increments.append(item)
    increments = pd.DataFrame(increments)
    save('GAN_increment_vs_real_and_bootstrap_per_seed.csv', increments)
    save('GAN_increment_vs_real_and_bootstrap_mean_sd.csv', summarize(increments,
        [c for c in increments if c not in ('fold', 'seed', 'objective', 'reference')], ('fold', 'objective', 'reference')))
    return mean_tradeoffs


def figure_metrics(summary):
    drawing.style()
    fig, axes = plt.subplots(4, 3, figsize=(180 * MM, 185 * MM), sharex=True, sharey='row')
    fig.subplots_adjust(left=.10, right=.985, top=.89, bottom=.065, wspace=.18, hspace=.18)
    fields = ('rmse_pollution', 'rmse_clean', 'bias_pollution', 'below_fraction_pollution')
    ylabels = ('>75 RMSE/(' + UNIT + ')', '≤75 RMSE/(' + UNIT + ')', '>75平均偏差/(' + UNIT + ')', '>75在线下日比例/%')
    for i, (field, ylabel) in enumerate(zip(fields, ylabels)):
        scale = 100 if field.startswith('below') else 1
        global_low, global_high = [], []
        for j, fold in enumerate(FOLDS):
            ax = axes[i, j]
            for k, objective in enumerate(FIXED):
                group = summary.loc[summary.fold.eq(fold) & summary.objective.eq(objective)].set_index('arm').loc[list(ARMS)]
                mean, sd = (scale * group[field + suffix].to_numpy(float) for suffix in ('_mean', '_sd'))
                ax.errorbar(np.arange(3) + (k - 1.5) * .08, mean, yerr=sd, color=COLORS[k],
                            marker=MARKERS[k], linestyle='none', markerfacecolor='white', markersize=3.0,
                            markeredgewidth=.6, elinewidth=.55, capsize=1.3, capthick=.5)
                global_low.extend(mean - sd); global_high.extend(mean + sd)
            if j == 0:
                ax.set_ylabel(ylabel, labelpad=3)
            if i == 0:
                ax.set_title(FOLD_LABELS[fold] + '\n训练内选定：原平方误差', fontsize=7, pad=5)
            ax.text(.025, .965, chr(97 + i * 3 + j) + '.', transform=ax.transAxes, va='top', fontsize=7)
            ax.set_xticks(np.arange(3), ['真实', '重采样', 'GAN']); ax.set_xlim(-.35, 2.35)
            if field == 'bias_pollution':
                ax.axhline(0, color='.5', lw=.5, ls='--')
            if field.startswith('below'):
                ax.axhline(50, color='.5', lw=.5, ls='--')
            drawing.open_axes(ax)
        if field.startswith('rmse'):
            axes[i, 0].set_ylim(0, max(global_high) * 1.15)
        elif field == 'bias_pollution':
            axes[i, 0].set_ylim(min(-5, min(global_low) * 1.17), max(3, max(global_high) * 1.17))
        else:
            axes[i, 0].set_ylim(0, 100)
    handles = [Line2D([], [], color=color, marker=marker, markerfacecolor='white', linestyle='none', markersize=3.2, label=LABELS[obj])
               for obj, color, marker in zip(FIXED, COLORS, MARKERS)]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.55, .99), ncol=2, columnspacing=1.4,
               handletextpad=.5, labelspacing=.6, fontsize=7)
    return fig


def figure_scatter(frames):
    fig, axes = plt.subplots(2, 2, figsize=(180 * MM, 175 * MM), sharex=True, sharey=True)
    fig.subplots_adjust(left=.105, right=.98, top=.945, bottom=.115, wspace=.20, hspace=.24)
    exported = []
    for index, objective in enumerate(FIXED):
        i, j = divmod(index, 2); ax = axes[i, j]
        frame = frames['main', 42, 'parent_epoch100', objective]
        y, p = frame.observed_pm25.to_numpy(float), frame.predicted_pm25.to_numpy(float)
        high = y > 75; error = p[high] - y[high]; peak = int(np.argmax(y))
        ax.scatter(y[~high], p[~high], s=6.5, color='.67', alpha=.65, linewidths=0)
        ax.scatter(y[high], p[high], s=18., facecolors='none', edgecolors='black', linewidths=.6)
        ax.scatter([y[peak]], [p[peak]], s=30, facecolors='none', edgecolors=COLORS[1], marker='s', linewidths=.8)
        ax.plot([0, 250], [0, 250], color='black', ls='--', lw=.65)
        ax.set(xlim=(0, 250), ylim=(0, 250)); ax.set_aspect('equal', adjustable='box')
        ax.set_xticks([0, 50, 100, 150, 200, 250]); ax.set_yticks([0, 50, 100, 150, 200, 250])
        ax.set_title(LABELS[objective], fontsize=8, pad=5)
        if j == 0:
            ax.set_ylabel('估计PM₂.₅/(' + UNIT + ')', labelpad=4)
        if i == 1:
            ax.set_xlabel('观测PM₂.₅/(' + UNIT + ')', labelpad=4)
        ax.text(.035, .97, chr(97 + index) + '.', transform=ax.transAxes, va='top', fontsize=8)
        ax.text(.08, .84, f'>75 RMSE={np.sqrt(np.mean(error**2)):.2f}\n偏差={error.mean():.2f}\n最高日：231.2 → {p[peak]:.2f}',
                transform=ax.transAxes, va='top', fontsize=7, linespacing=1.3)
        drawing.open_axes(ax)
        exported.append(frame.assign(arm='parent_epoch100', objective=objective, fixed_seed=42))
    handles = [Line2D([], [], marker='o', color='.67', linestyle='none', markersize=3, label='观测≤75'),
               Line2D([], [], marker='o', color='black', markerfacecolor='white', linestyle='none', markersize=3, label='观测>75'),
               Line2D([], [], marker='s', color=COLORS[1], markerfacecolor='white', linestyle='none', markersize=3, label='当期最高日'),
               Line2D([], [], color='black', linestyle='--', lw=.65, label='1∶1线')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.54, .015), ncol=4, fontsize=7,
               handletextpad=.6, columnspacing=1.4)
    save('main_parent_seed42_all_four_scatter_predictions.csv', pd.concat(exported, ignore_index=True))
    return fig


def table(frame, columns, rename):
    return frame.loc[:, columns].rename(columns=rename).round(3).to_markdown(index=False)


def write_reports(summary, tradeoffs, rows, peaks, bounds, frozen, done):
    work = summary.copy()
    work['验证期'], work['数据'], work['方法'] = work.fold.map(FOLD_LABELS), work.arm.map(ARM_LABELS), work.objective.map(LABELS)
    work['高值线下比例/%'] = 100 * work.below_fraction_pollution_mean
    fields = ['验证期', '数据', '方法', 'rmse_pollution_mean', 'rmse_clean_mean', 'bias_pollution_mean', '高值线下比例/%', 'peak_prediction_mean']
    renames = {'rmse_pollution_mean': '>75 RMSE', 'rmse_clean_mean': '≤75 RMSE', 'bias_pollution_mean': '>75偏差', 'peak_prediction_mean': '当期最高日预测'}
    parent = table(work.loc[work.arm.eq('parent_epoch100') & work.objective.isin(FIXED)], fields, renames)
    tr = tradeoffs.copy(); tr['验证期'] = tr.fold.map(FOLD_LABELS); tr['方法'] = tr.objective.map(LABELS)
    tf = ['验证期', '方法', 'direct_q75_high_gain', 'retained_high_gain', 'retained_high_gain_pct', 'direct_q75_clean_cost', 'remaining_clean_cost', 'removed_clean_cost_pct']
    tn = dict(direct_q75_high_gain='直接q75高值收益', retained_high_gain='收缩后高值收益', retained_high_gain_pct='高值收益保留/%',
              direct_q75_clean_cost='直接q75普通日代价', remaining_clean_cost='收缩后普通日代价', removed_clean_cost_pct='普通日代价消除/%')
    tradeoff_parent = table(tr.loc[tr.arm.eq('parent_epoch100')], tf, tn)
    p = summary.loc[summary.arm.eq('parent_epoch100')].set_index(['fold', 'objective'])
    s = {k: p.loc[('main', k)] for k in FIXED}
    t = tradeoffs.loc[tradeoffs.fold.eq('main') & tradeoffs.arm.eq('parent_epoch100')].set_index('objective')
    actual = (f"主验证期原物化约束GAN臂：直接q75将高值RMSE从{s['squared_error'].rmse_pollution_mean:.2f}降到{s['quantile_0p75'].rmse_pollution_mean:.2f}，"
              f"普通日RMSE从{s['squared_error'].rmse_clean_mean:.2f}升到{s['quantile_0p75'].rmse_clean_mean:.2f}。"
              f"风险收缩k=1后，高值RMSE为{s['risk_power1'].rmse_pollution_mean:.2f}、普通日为{s['risk_power1'].rmse_clean_mean:.2f}；"
              f"保留直接q75高值RMSE收益的{t.loc['risk_power1'].retained_high_gain_pct:.1f}%，消除其普通日额外RMSE的{t.loc['risk_power1'].removed_clean_cost_pct:.1f}%。"
              f"k=2分别为{s['risk_power2'].rmse_pollution_mean:.2f}和{s['risk_power2'].rmse_clean_mean:.2f}，收益保留{t.loc['risk_power2'].retained_high_gain_pct:.1f}%，"
              f"普通日代价消除{t.loc['risk_power2'].removed_clean_cost_pct:.1f}%。这说明收缩能降低直接q75的普通日成本，但不代表已通过采用条件。")
    short = f'''# 风险收缩分位数校正

2026-10-15。复用旧模型完成两个固定收缩策略的135组预测，新增拟合为0。

{actual}

三个验证折的训练期内筛选均回退原平方误差方案，两个收缩策略都没有同时通过各自两个更早年度的完整门槛，原模型保留。本轮结果属于已查看验证期上的探索性比较。

主验证期最高日观测231.2，固定seed42原GAN臂原预测为{float(peaks.loc[peaks.fold.eq('main') & peaks.seed.eq(42) & peaks.arm.eq('parent_epoch100') & peaks.objective.eq('squared_error'), 'predicted_pm25'].iloc[0]):.2f}、直接q75为{float(peaks.loc[peaks.fold.eq('main') & peaks.seed.eq(42) & peaks.arm.eq('parent_epoch100') & peaks.objective.eq('quantile_0p75'), 'predicted_pm25'].iloc[0]):.2f}。收缩预测必在两者之间，无法解决该极端峰值低估。

以下均为三个显示种子的均值，单位μg/m³；偏差为预测减观测。

{parent}

real_only每折每方法复用一个实际seed42模型，三个显示槽位不是三个独立训练重复。SD描述种子差异，不是置信区间；训练内选定分支与所选固定方法完全相同。
'''
    (REPORT / '简短汇报.md').write_text(short, encoding='utf-8')
    guard = read_csv(OUT / 'inner_comparisons.csv').copy()
    guard['验证期'], guard['方法'] = guard.fold.map(FOLD_LABELS), guard.method.map(LABELS)
    guards = table(guard, ['验证期', 'year', '方法', 'high_ratio', 'bias_ratio', 'all_ratio', 'clean_ratio', 'sign_change', 'passed'],
                   dict(year='内层年度', high_ratio='高值RMSE比', bias_ratio='绝对偏差比', all_ratio='整体RMSE比', clean_ratio='普通日RMSE比', sign_change='符号失衡变化', passed='通过'))
    extreme = table(work, ['验证期', '数据', '方法', 'rmse_gt115_mean', 'rmse_gt150_mean', 'rmse_all_mean'],
                    {'rmse_gt115_mean': '>115 RMSE', 'rmse_gt150_mean': '>150 RMSE', 'rmse_all_mean': '整体RMSE'})
    main_bounds = bounds.loc[bounds.fold.eq('main') & bounds.arm.eq('parent_epoch100') & bounds.threshold.eq(150)]
    assert len(main_bounds) == 3 and main_bounds.n.eq(3).all() and main_bounds.observed_above_both_count.eq(3).all()
    bound_text = (f"额外边界诊断显示，主验证期原GAN臂的3个>150日，观测均高于两种旧模型的预测。原MSE的RMSE为{main_bounds.mse_rmse.mean():.2f}，"
                  f"直接q75为{main_bounds.q75_rmse.mean():.2f}；即便逐日查看真实观测再选任意最有利凸组合，RMSE的诊断下界仍为"
                  f"{main_bounds.outcome_aware_convex_RMSE_lower_bound.mean():.2f}。该下界使用了真实结果，仅用于说明这类凸组合的局限，"
                  "不是可部署预测或模型成绩，不参与方法排名。继续只调风险指数不能根治这些峰值。")
    full = short + f'''

## 固定方法与筛选

公式为 p(k)=p(MSE)+rᵏ×[p(q75)−p(MSE)]，k固定为1或2。r为相同训练前缀上、自然频率真实样本训练的已有风险分类器输出；同折全部数据臂和种子共用该r。没有新训练或新概率校准。p(MSE)、p(q75)、原base/gate、输入数据、样本权重及GAN物化验收全部复用；没有新生成样本。本轮是既有分位数校正的风险收缩消融，不能将变化全部归于GAN。

{bound_text}

只允许k=1和k=2进入训练内选择，直接q75和原MSE是固定对照。每折两个更早真实年度均须满足：高值RMSE比≤0.95、绝对高值偏差比≤0.90、整体RMSE比≤1.05、普通日RMSE比≤1.10、误差符号失衡不增加。原绝对高值偏差<1时改为绝对偏差不增加。通过后按固定分数排序，无合格方案则回退原MSE。冻结文件在外层预测前保存，外层结果未用于重新选法。

{guards}

## 相比直接q75减少多少代价、保留多少收益

“高值收益”=原MSE高值RMSE−相应方法高值RMSE；“普通日代价”=相应方法普通日RMSE−原MSE普通日RMSE。百分比以三个种子平均RMSE计算，非逐种子百分比的平均；仅当直接q75对应收益/代价为正才定义百分比。接近零的分母会放大比例，应同时看绝对RMSE。收益保留>100%表示收缩方案的该指标比直接q75更优，不表示显著性。所有数据臂和逐种子结果另存CSV。

{tradeoff_parent}

## 所有数据臂与方法

{table(work, fields, renames)}

同方法下GAN相对真实数据及配额重采样的逐种子配对差异、均值与SD分别保存在GAN_increment CSV中；同数据臂内的策略效果与GAN数据增量分开计算。不能凭GAN臂的一组策略收益证明GAN本身有效。

## 更高阈值与整体误差

{extreme}

主验证期>75共33日；>150三个验证折分别仅3、2、7日。峰值结果未突破原MSE与直接q75组成的凸组合上界；接近50%的高值误差符号比例不等于足够准确。所有散点是保存的真实预测，未移动或修饰。

## 实验边界与核验

本轮没有读取或重评分旧测试期，没有替换原主方案。验证期此前已经查看，故属于探索性结果，不能视为独立盲测。任务仍为使用同日环境变量与已观测t−1及更早历史的同日浓度估计。旧GAN物化约束沿用，其方向性统计先验与代理RI不能等同完整化学动力学或守恒。

报告程序不加载估计器，不拟合模型，不从外层选择方案。独立复算135个外层预测文件全部保存指标、675个浓度分段、675个风险分段、20个内层预测文件，并复核收缩公式、逐点凸组合界、共同r及冻结选择映射。全部结果与保存文件在绝对容差10⁻¹⁰内一致；源文件哈希核对通过。
'''
    (REPORT / '完整结果.md').write_text(full, encoding='utf-8')
    captions = '''图1 三个验证折中风险收缩与数据臂的完整对照。列依次为主、2020、2021验证期，行依次为观测>75 μg/m³的RMSE、观测≤75的RMSE、观测>75的平均偏差与低估日比例。四种标记为原平方误差、直接q75、风险收缩k=1和k=2。均值±样本SD来自三个显示种子槽位；real_only每折每方法仅一个实际模型，在三个槽位复用，不具有三个独立训练重复。SD不是置信区间。训练内选定分支三个折均严格等于原平方误差，避免重叠标记未另绘，但全部指标保存在135组结果和表格中。最后一行50%虚线只表示误差符号平衡。

图2 主验证期原物化约束GAN数据臂、固定seed42的四种方法散点。每图同549个日期，共用0–250等比例轴；灰点为观测≤75 μg/m³、黑色空心点为观测>75、橙色方框叠标当期最高日，虚线为1∶1线。所有点均来自保存的预测，未移动；最高日标注为实际观测与预测。图内高值指标针对33日；该固定种子不是按验证期效果选择。训练内选定分支与原平方误差完全重合，未重复绘制。新策略是旧两种预测的逐点凸组合，不能突破两者峰值上界。其余数据臂的全部散点数据保存在逐配置预测文件中。
'''
    (REPORT / '图注.md').write_text(captions, encoding='utf-8')


def main():
    if not (OUT / 'experiment_complete.json').exists():
        raise RuntimeError('Wait for complete inference before reporting.')
    FIGURES.mkdir(parents=True, exist_ok=True)
    rows, bins, risks, peaks, bounds, frames, protocol, frozen, done, checks = completed_data()
    summary = summarize(rows)
    save('all_45_groups_three_seed_mean_sd.csv', summary)
    tradeoffs = contrasts(rows, summary)
    write_reports(summary, tradeoffs, rows, peaks, bounds, frozen, done)
    drawing.style()
    figures = [('Fig01_三验证期风险收缩与数据臂完整对照', figure_metrics(summary)),
               ('Fig02_主验证期GAN固定种子四方法共同轴散点', figure_scatter(frames))]
    dimensions = []
    for name, fig in figures:
        for ext in ('png', 'svg'):
            fig.savefig(FIGURES / (name + '.' + ext), dpi=600)
        dimensions.append(dict(name=name, width_mm=fig.get_figwidth() / MM, height_mm=fig.get_figheight() / MM))
        plt.close(fig)
    HASHES[str(Path(__file__))] = sha(__file__)
    assert all(sha(path) == digest for path, digest in HASHES.items())
    audit = dict(status='passed', checks=checks, actual_new_model_fits=0,
                 source_sha256=HASHES, source_files_unchanged=True,
                 output_sha256={str(p.relative_to(REPORT)): sha(p) for p in REPORT.rglob('*') if p.is_file() and p.name != 'report_integrity_audit.json'},
                 figures=dimensions, font_size_pt=7, raster_dpi=600, pdf_written=False,
                 no_outer_selection=True, no_incumbent_replacement=True,
                 independent_real_only_model_per_fold_method=1, visual_review_required=True)
    (REPORT / 'report_integrity_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(dict(status='passed', predictions_recomputed=135, bins_recomputed=675, risk_bins_recomputed=675,
                         maximum_metric_difference=checks['maximum_metric_difference'], figures=2), ensure_ascii=False))


if __name__ == '__main__':
    main()
