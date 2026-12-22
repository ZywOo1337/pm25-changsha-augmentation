"""Completed-only report of smooth tail predictors and separately identifiable GAN effects.

This script reads saved predictions only. No fitting, estimator loading, new
selection, old test reads, or incumbent replacement occurs in this report.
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
OUT = ROOT / 'outputs/smooth_tail_20261015'
REPORT, FIGURES = OUT / 'report', OUT / 'report/figures'
FOLDS = ('main', 'historical_2020', 'historical_2021')
SEEDS = (42, 2026, 3407)
ARMS = ('real_only', 'bootstrap', 'parent_epoch100')
FIXED = ('original_hgb', 'linear_ridge', 'quadratic_ridge')
OBJECTIVES = (*FIXED, 'training_selected')
KEYS = ('fold', 'seed', 'arm', 'objective')
GROUPS = ('fold', 'arm', 'objective')
LABELS = {'original_hgb': '原HGB', 'linear_ridge': '线性Ridge',
          'quadratic_ridge': '二次Ridge', 'training_selected': '训练内选定'}
ARM_LABELS = {'real_only': '真实数据', 'bootstrap': '配额重采样', 'parent_epoch100': '物化约束GAN'}
SHORT_LABELS = {'original_hgb': '原HGB', 'linear_ridge': '线性Ridge', 'quadratic_ridge': '二次Ridge'}
FOLD_LABELS = drawing.FOLD_LABELS
COLORS = ('#4b4b4b', '#0072B2', '#D55E00', '#009E73')
MARKERS = ('o', 's', '^', 'D')
TAGS = ('all', 'high', 'clean', 'gt115', 'gt150')
METRICS = tuple(f'{name}_{tag}' for tag in TAGS for name in ('rmse', 'bias', 'below_fraction')) + ('peak_prediction', 'tail_raw_negative_count', 'floor_high_count', 'floor_clean_count', 'tail_above_real_training_max_count', 'composite_above_real_training_max_count', 'max_composite_prediction')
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
    result = {}
    for tag, mask in [('all', np.ones(len(y), bool)), ('high', y > 75), ('clean', y <= 75),
                      ('gt115', y > 115), ('gt150', y > 150)]:
        e = p[mask] - y[mask]
        result['n_' + tag] = int(mask.sum())
        result['rmse_' + tag] = float(np.sqrt(np.mean(e ** 2)))
        result['bias_' + tag] = float(e.mean())
        result['below_fraction_' + tag] = float((e < 0).mean())
    peak = int(np.argmax(y))
    result.update(peak_observed=float(y[peak]), peak_prediction=float(p[peak]))
    return result


def same_prediction_frame(left, right):
    """Saved deterministic Ridge aliases must agree, within only a numeric tolerance."""
    varied = ['predicted_pm25', 'tail_prediction', 'raw_tail_prediction']
    pd.testing.assert_frame_equal(left.drop(columns=varied), right.drop(columns=varied), check_exact=True)
    a, b = left[varied].to_numpy(float), right[varied].to_numpy(float)
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)
    return float(np.max(abs(a - b)))


def completed_data():
    done = read_json(OUT / 'experiment_complete.json')
    assert done['completed'] and done['actual_new_regressor_fits'] == 50
    assert done['new_inner_tail_fits'] == 8 and done['new_outer_tail_fits'] == 42
    assert done['new_StandardScaler_fits'] == 100 and done['new_PolynomialFeatures_metadata_fits'] == 50
    assert done['new_GAN_fits'] == done['new_gate_fits'] == 0
    assert done['no_test_scoring'] and not done['old_incumbents_replaced']
    assert done['only_training_inner_selection'] and done['existing_validation_is_exploratory']
    protocol = read_json(OUT / 'protocol_before_fitting.json')
    frozen = read_json(OUT / 'inner_selection_frozen.json')
    assert frozen['no_outer_data_used'] and protocol['no_outer_selection']
    assert protocol['synthetic_weight'] == .25 and protocol['no_incumbent_replacement']
    source = read_csv(OUT / 'validation_metrics.csv')
    bins = read_csv(OUT / 'concentration_bin_metrics.csv')
    inner = read_csv(OUT / 'inner_metrics.csv')
    fit_counts = read_csv(OUT / 'fit_counts.csv')
    assert len(source) == done['outer_prediction_rows'] == 108
    assert len(bins) == done['outer_bin_rows'] == 540
    assert len(inner) == 15 and len(fit_counts) == 50
    assert fit_counts.groupby('stage').actual_new_fits.sum().to_dict() == {'inner': 8, 'outer': 42}
    assert not source.duplicated(list(KEYS)).any()
    assert set(source.fold) == set(FOLDS) and set(source.arm) == set(ARMS)
    assert set(source.seed) == set(SEEDS) and set(source.objective) == set(OBJECTIVES)
    frames, rows, new_bins, peaks, observations = {}, [], [], [], {}
    diagnostic_rows, floor_dates, maximum_dates = [], [], []
    real_data = read_csv(ROOT / 'data/supplied_data.csv').iloc[7:].copy()
    metric_error = bin_error = selected_roundoff = real_only_roundoff = 0.
    expected_n = {'main': 549, 'historical_2020': 365, 'historical_2021': 365}
    expected_gt150 = {'main': 3, 'historical_2020': 2, 'historical_2021': 7}
    for fold in FOLDS:
        chosen = frozen['decisions'][fold]['selected_candidate']
        assert chosen in FIXED
        assert source.loc[source.fold.eq(fold), 'selected_candidate'].eq(chosen).all()
        for seed in SEEDS:
            for arm in ARMS:
                base = None
                for objective in OBJECTIVES:
                    key = fold, seed, arm, objective
                    record = source.loc[source.fold.eq(fold) & source.seed.eq(seed) & source.arm.eq(arm) & source.objective.eq(objective)]
                    assert len(record) == 1
                    record = record.iloc[0]
                    frame = read_csv(OUT / f'fold_{fold}' / f'seed_{seed}' / arm / objective / 'predictions.csv')
                    assert len(frame) == expected_n[fold] and frame.date.is_unique
                    obs = frame[['date', 'observed_pm25']]
                    if fold in observations:
                        pd.testing.assert_frame_equal(obs, observations[fold], check_exact=True)
                    else:
                        observations[fold] = obs
                    fixed = frame[['base_prediction', 'gate_probability', 'mixing_fraction']]
                    if objective == 'original_hgb':
                        base = fixed
                    else:
                        pd.testing.assert_frame_equal(fixed, base, check_exact=True)
                    if objective == 'training_selected':
                        selected_roundoff = max(selected_roundoff, same_prediction_frame(frame, frames[fold, seed, arm, chosen]))
                    if arm == 'real_only' and seed != 42:
                        real_only_roundoff = max(real_only_roundoff, same_prediction_frame(frame, frames[fold, 42, arm, objective]))
                    y, p = frame.observed_pm25.to_numpy(float), frame.predicted_pm25.to_numpy(float)
                    assert np.isfinite(p).all() and (p >= 0).all()
                    values = recompute(y, p)
                    raw = frame.raw_tail_prediction.to_numpy(float)
                    tail = frame.tail_prediction.to_numpy(float)
                    floor = frame.tail_floor_applied.to_numpy(bool)
                    np.testing.assert_array_equal(floor, raw < 0)
                    np.testing.assert_array_equal(tail, np.maximum(0., raw))
                    fraction = frame.mixing_fraction.to_numpy(float)
                    composite = (1.-fraction)*frame.base_prediction.to_numpy(float)+fraction*tail
                    np.testing.assert_allclose(p, composite, rtol=0, atol=1e-10)
                    train = real_data.loc[real_data.date.le(protocol['folds'][fold][0])]
                    assert len(train) == int(record.n_real)
                    training_max = float(train.PM25.max())
                    diag = dict(tail_raw_negative_count=int(floor.sum()), floor_high_count=int((floor & (y>75)).sum()),
                                floor_clean_count=int((floor & (y<=75)).sum()),
                                tail_above_real_training_max_count=int((tail>training_max).sum()),
                                composite_above_real_training_max_count=int((p>training_max).sum()),
                                max_composite_prediction=float(p.max()))
                    for name in ('tail_raw_negative_count','tail_above_real_training_max_count','composite_above_real_training_max_count','max_composite_prediction'):
                        np.testing.assert_allclose(diag[name], record[name], rtol=0, atol=1e-10)
                    diagnostic_rows.append({**{k:record[k] for k in KEYS}, 'training_real_max':training_max,
                        'raw_tail_min':float(raw.min()), 'raw_tail_max':float(raw.max()), **diag})
                    if floor.any():
                        floor_dates.append(frame.loc[floor].assign(fold=fold, seed=seed, arm=arm, objective=objective,
                            observed_gt75=y[floor]>75, training_real_max=training_max))
                    maximum = int(np.argmax(p)); peak_index = int(np.argmax(y))
                    maximum_dates.append({**{k:record[k] for k in KEYS},
                        'maximum_predicted_date':frame.date.iloc[maximum], 'maximum_prediction':float(p[maximum]),
                        'observed_at_maximum_predicted_date':float(y[maximum]), 'error_at_maximum_predicted_date':float(p[maximum]-y[maximum]),
                        'maximum_observed_date':frame.date.iloc[peak_index], 'maximum_observation':float(y[peak_index]),
                        'prediction_at_maximum_observed_date':float(p[peak_index]), 'error_at_maximum_observed_date':float(p[peak_index]-y[peak_index]),
                        'maximum_prediction_occurs_on_maximum_observed_date':maximum==peak_index})
                    values.update(diag)
                    assert values['n_gt150'] == expected_gt150[fold]
                    for field, value in values.items():
                        if field in ('floor_high_count', 'floor_clean_count'):
                            continue
                        metric_error = max(metric_error, abs(float(record[field]) - value))
                        np.testing.assert_allclose(record[field], value, rtol=1e-12, atol=1e-10)
                    row = {k: record[k] for k in KEYS}
                    row.update(selected_candidate=chosen, n_real=int(record.n_real), n_generated=int(record.n_generated),
                               peak_date=frame.date.iloc[int(np.argmax(y))], **values)
                    rows.append(row); frames[key] = frame
                    peaks.append({**{k: record[k] for k in KEYS}, 'date': row['peak_date'],
                                  'observed_pm25': values['peak_observed'], 'predicted_pm25': values['peak_prediction'],
                                  'error': values['peak_prediction'] - values['peak_observed']})
                    reference_bins = bins.loc[bins.fold.eq(fold) & bins.seed.eq(seed) & bins.arm.eq(arm) & bins.objective.eq(objective)]
                    assert len(reference_bins) == 5
                    for index, (lo, hi) in enumerate([(-np.inf, 35), (35, 75), (75, 115), (115, 150), (150, np.inf)]):
                        mask = (y > lo) & (y <= hi); e = p[mask] - y[mask]
                        value = dict(bin_index=index, n=int(mask.sum()), rmse=float(np.sqrt(np.mean(e ** 2))) if len(e) else np.nan,
                                     bias=float(e.mean()) if len(e) else np.nan)
                        old = reference_bins.loc[reference_bins.bin_index.eq(index)].iloc[0]
                        assert old.n == value['n']
                        for name in ('rmse', 'bias'):
                            if pd.isna(value[name]):
                                assert pd.isna(old[name])
                            else:
                                bin_error = max(bin_error, abs(float(old[name]) - value[name]))
                                np.testing.assert_allclose(old[name], value[name], rtol=1e-12, atol=1e-10)
                        new_bins.append({**{k: record[k] for k in KEYS}, **value})
    rows, bins, peaks = pd.DataFrame(rows), pd.DataFrame(new_bins), pd.DataFrame(peaks)
    save('all_108_prediction_configurations_per_seed.csv', rows)
    save('all_540_concentration_bins_per_seed.csv', bins)
    save('all_fold_peak_dates_per_seed.csv', peaks)
    save('inner_metrics_complete.csv', inner)
    save('actual_fit_counts.csv', fit_counts)
    save('all_108_floor_and_extrapolation_diagnostics.csv', pd.DataFrame(diagnostic_rows))
    save('all_floor_applied_dates_with_observed_high_flag.csv', pd.concat(floor_dates, ignore_index=True) if floor_dates else pd.DataFrame())
    save('all_108_maximum_prediction_day_vs_maximum_observation_day.csv', pd.DataFrame(maximum_dates))
    return rows, bins, peaks, frames, protocol, frozen, done, dict(
        prediction_files_recomputed=108, concentration_bins_recomputed=540,
        maximum_metric_difference=metric_error, maximum_bin_difference=bin_error,
        fixed_base_gate_and_mixing_fraction_exact=True,
        raw_tail_nonnegative_floor_and_composite_formula_verified=True, floor_and_extrapolation_rows=108, selected_predictions_equal_frozen_candidate_within_1e_minus9=True,
        selected_maximum_roundoff=selected_roundoff, real_only_maximum_roundoff=real_only_roundoff,
        real_only_three_seed_slots_share_predictions_within_1e_minus9=True,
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


def contrasts(rows):
    capacity = []
    for (fold, seed, arm), group in rows.groupby(['fold', 'seed', 'arm'], sort=False):
        group = group.set_index('objective'); old = group.loc['original_hgb']
        for objective in OBJECTIVES[1:]:
            new = group.loc[objective]
            item = dict(fold=fold, seed=seed, arm=arm, objective=objective)
            for field in METRICS:
                item[field + '_difference'] = float(new[field] - old[field])
                if field.startswith('rmse'):
                    item[field + '_change_pct'] = float(100 * (new[field] / old[field] - 1))
            capacity.append(item)
    capacity = pd.DataFrame(capacity)
    save('smooth_tail_vs_same_arm_original_per_seed.csv', capacity)
    save('smooth_tail_vs_same_arm_original_mean_sd.csv', summarize(capacity, [c for c in capacity if c not in KEYS]))
    increment = []
    for (fold, seed, objective), group in rows.groupby(['fold', 'seed', 'objective'], sort=False):
        group = group.set_index('arm')
        gan = group.loc['parent_epoch100']
        for reference in ('real_only', 'bootstrap'):
            other = group.loc[reference]
            item = dict(fold=fold, seed=seed, objective=objective, reference=reference)
            for field in METRICS:
                item[field + '_difference'] = float(gan[field] - other[field])
                if field.startswith('rmse'):
                    item[field + '_change_pct'] = float(100 * (gan[field] / other[field] - 1))
            increment.append(item)
    increment = pd.DataFrame(increment)
    save('GAN_increment_vs_same_predictor_controls_per_seed.csv', increment)
    save('GAN_increment_vs_same_predictor_controls_mean_sd.csv', summarize(increment,
         [c for c in increment if c not in ('fold', 'seed', 'objective', 'reference')], ('fold', 'objective', 'reference')))


def figure_metrics(summary, frozen):
    drawing.style()
    fig, axes = plt.subplots(4, 3, figsize=(180 * MM, 185 * MM), sharex=True, sharey='row')
    fig.subplots_adjust(left=.10, right=.985, top=.89, bottom=.065, wspace=.18, hspace=.18)
    fields = ('rmse_high', 'rmse_clean', 'bias_high', 'below_fraction_high')
    ylabels = ('>75 RMSE/(' + UNIT + ')', '≤75 RMSE/(' + UNIT + ')', '>75平均偏差/(' + UNIT + ')', '>75在线下日比例/%')
    for i, (field, ylabel) in enumerate(zip(fields, ylabels)):
        scale = 100 if field.startswith('below') else 1
        global_low, global_high = [], []
        for j, fold in enumerate(FOLDS):
            ax = axes[i, j]
            for k, objective in enumerate(OBJECTIVES):
                group = summary.loc[summary.fold.eq(fold) & summary.objective.eq(objective)].set_index('arm').loc[list(ARMS)]
                mean = scale * group[field + '_mean'].to_numpy(float)
                sd = scale * group[field + '_sd'].to_numpy(float)
                ax.errorbar(np.arange(3) + (k - 1.5) * .08, mean, yerr=sd, color=COLORS[k],
                            marker=MARKERS[k], linestyle='none', markerfacecolor='white', markersize=3.0,
                            markeredgewidth=.6, elinewidth=.55, capsize=1.3, capthick=.5)
                global_low.extend(mean - sd); global_high.extend(mean + sd)
            if j == 0:
                ax.set_ylabel(ylabel, labelpad=3)
            if i == 0:
                choice = frozen['decisions'][fold]['selected_candidate']
                ax.set_title(FOLD_LABELS[fold] + '\n训练内选定：' + SHORT_LABELS[choice], fontsize=7, pad=5)
            ax.text(.025, .965, chr(97 + i * 3 + j) + '.', transform=ax.transAxes, va='top', fontsize=7)
            ax.set_xticks(np.arange(3), ['真实', '重采样', 'GAN'])
            ax.set_xlim(-.35, 2.35)
            if field == 'bias_high':
                ax.axhline(0, color='.5', lw=.5, ls='--')
            if field.startswith('below'):
                ax.axhline(50, color='.5', lw=.5, ls='--')
            drawing.open_axes(ax)
        if field.startswith('rmse'):
            axes[i, 0].set_ylim(0, max(global_high) * 1.15)
        elif field == 'bias_high':
            axes[i, 0].set_ylim(min(-5, min(global_low) * 1.17), max(3, max(global_high) * 1.17))
        else:
            axes[i, 0].set_ylim(0, 100)
    handles = [Line2D([], [], color=color, marker=marker, markerfacecolor='white', linestyle='none', markersize=3.2, label=LABELS[obj])
               for obj, color, marker in zip(OBJECTIVES, COLORS, MARKERS)]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.55, .99), ncol=2, columnspacing=1.4,
               handletextpad=.5, labelspacing=.6, fontsize=7)
    return fig


def figure_scatter(frames):
    fig, axes = plt.subplots(1, 3, figsize=(180 * MM, 72 * MM), sharex=True, sharey=True)
    fig.subplots_adjust(left=.085, right=.99, top=.85, bottom=.27, wspace=.13)
    exported = []
    for i, objective in enumerate(FIXED):
        ax = axes[i]; frame = frames['main', 42, 'parent_epoch100', objective]
        y, p = frame.observed_pm25.to_numpy(float), frame.predicted_pm25.to_numpy(float)
        high = y > 75; error = p[high] - y[high]
        ax.scatter(y[~high], p[~high], s=4.0, color='.67', alpha=.65, linewidths=0)
        ax.scatter(y[high], p[high], s=10., facecolors='none', edgecolors='black', linewidths=.5)
        ax.plot([0,250],[0,250],color='black',ls='--',lw=.55)
        ax.set(xlim=(0,250),ylim=(0,250)); ax.set_aspect('equal',adjustable='box')
        ax.set_xticks([0,50,100,150,200,250]); ax.set_yticks([0,50,100,150,200,250])
        ax.tick_params(labelsize=6)
        ax.set_title(LABELS[objective],fontsize=7,pad=5)
        ax.set_xlabel('观测PM₂.₅/(' + UNIT + ')',labelpad=3)
        if i==0: ax.set_ylabel('估计PM₂.₅/(' + UNIT + ')',labelpad=3)
        ax.text(.035,.97,chr(97+i)+'.',transform=ax.transAxes,va='top',fontsize=7)
        ax.text(.08,.84,f'>75 RMSE={np.sqrt(np.mean(error**2)):.2f}\n偏差={error.mean():.2f}',
                transform=ax.transAxes,va='top',fontsize=6.2,linespacing=1.2)
        drawing.open_axes(ax)
        exported.append(frame.assign(arm='parent_epoch100',objective=objective,fixed_seed=42))
    handles=[Line2D([],[],marker='o',color='.67',linestyle='none',markersize=3,label='观测≤75'),
             Line2D([],[],marker='o',color='black',markerfacecolor='white',linestyle='none',markersize=3,label='观测>75'),
             Line2D([],[],color='black',linestyle='--',lw=.55,label='1∶1线')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.54,.015),ncol=3,fontsize=6.5,handletextpad=.6,columnspacing=1.5)
    save('main_GAN_fixed_seed42_all_three_scatter_predictions.csv',pd.concat(exported,ignore_index=True))
    return fig


def figure_peak_process(frames):
    fig, ax=plt.subplots(figsize=(180*MM,80*MM))
    fig.subplots_adjust(left=.10,right=.985,top=.84,bottom=.22)
    observed=frames['main',42,'parent_epoch100','original_hgb']
    mask=observed.date.between('2023-01-05','2023-01-15')
    window=observed.loc[mask,['date','observed_pm25']].reset_index(drop=True)
    dates=pd.to_datetime(window.date)
    ax.plot(dates,window.observed_pm25,color='black',lw=1,marker='o',markersize=3,label='观测')
    raw_rows=[]; summary_rows=[]
    for i,objective in enumerate(FIXED):
        predictions=[]
        for seed in SEEDS:
            frame=frames['main',seed,'parent_epoch100',objective].loc[mask].copy()
            pd.testing.assert_frame_equal(frame[['date','observed_pm25']].reset_index(drop=True),window,check_exact=True)
            predictions.append(frame.predicted_pm25.to_numpy(float))
            raw_rows.append(frame.assign(fold='main',seed=seed,arm='parent_epoch100',objective=objective))
        predictions=np.stack(predictions)
        mean=predictions.mean(axis=0); lower=predictions.min(axis=0); upper=predictions.max(axis=0)
        ax.fill_between(dates,lower,upper,color=COLORS[i],alpha=.13,linewidth=0)
        ax.plot(dates,mean,color=COLORS[i],lw=.9,marker=MARKERS[i],markerfacecolor='white',markersize=3,label=LABELS[objective])
        summary_rows.append(window.assign(objective=objective,prediction_three_seed_mean=mean,prediction_seed_min=lower,prediction_seed_max=upper))
    ax.axvline(pd.Timestamp('2023-01-10'),color='.55',ls='--',lw=.6)
    ticks=pd.to_datetime(['2023-01-05','2023-01-07','2023-01-09','2023-01-11','2023-01-13','2023-01-15'])
    ax.set_xticks(ticks,[d.strftime('%m-%d') for d in ticks])
    ax.set_ylim(0,260); ax.set_yticks([0,50,100,150,200,250])
    ax.set_xlabel('日期（2023年）',labelpad=4); ax.set_ylabel('PM₂.₅/('+UNIT+')',labelpad=4)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.20),ncol=4,frameon=False,fontsize=7)
    drawing.open_axes(ax)
    save('peak_process_20230105_15_all_methods_all_seeds.csv',pd.concat(raw_rows,ignore_index=True))
    save('peak_process_20230105_15_three_seed_mean_range.csv',pd.concat(summary_rows,ignore_index=True))
    return fig


def table(frame, columns, rename):
    return frame.loc[:, columns].rename(columns=rename).round(3).to_markdown(index=False)


def write_reports(summary, rows, peaks, frozen, done):
    work=summary.copy()
    work['验证期']=work.fold.map(FOLD_LABELS); work['数据']=work.arm.map(ARM_LABELS); work['方法']=work.objective.map(LABELS)
    work['高值线下比例/%']=100*work.below_fraction_high_mean
    fields=['验证期','数据','方法','rmse_high_mean','rmse_clean_mean','bias_high_mean','高值线下比例/%','peak_prediction_mean']
    renames={'rmse_high_mean':'>75 RMSE','rmse_clean_mean':'≤75 RMSE','bias_high_mean':'>75偏差','peak_prediction_mean':'当期最高日预测'}
    parent=table(work.loc[work.arm.eq('parent_epoch100')],fields,renames)
    all_table=table(work,fields,renames)
    choices='；'.join(FOLD_LABELS[f]+'：'+LABELS[frozen['decisions'][f]['selected_candidate']] for f in FOLDS)
    guard_rows=[]
    for fold in FOLDS:
        decision=frozen['decisions'][fold]
        for candidate in decision['comparisons']:
            for outcome in candidate['outcomes']:
                guard_rows.append(dict(fold=fold,candidate=candidate['candidate'],eligible=candidate['eligible'],
                    selected=candidate['candidate']==decision['selected_candidate'],fallback=decision['fallback'],
                    mean_high_ratio=candidate['mean_high_ratio'],mean_abs_bias_ratio=candidate['mean_abs_bias_ratio'],
                    mean_overall_ratio=candidate['mean_overall_ratio'],score=candidate['score'],**outcome))
    save('chronological_inner_guards_all_candidates_and_years.csv',pd.DataFrame(guard_rows))
    extreme=table(work,['验证期','数据','方法','rmse_gt115_mean','rmse_gt150_mean','rmse_all_mean'],
        {'rmse_gt115_mean':'>115 RMSE','rmse_gt150_mean':'>150 RMSE','rmse_all_mean':'整体RMSE'})
    increments=[]
    for fold in FOLDS:
        for objective in OBJECTIVES:
            g=summary.loc[summary.fold.eq(fold)&summary.objective.eq(objective)].set_index('arm')
            item={'验证期':FOLD_LABELS[fold],'方法':LABELS[objective]}
            for reference,name in [('real_only','真实'),('bootstrap','重采样')]:
                item['高值ΔRMSE vs'+name]=float(g.loc['parent_epoch100','rmse_high_mean']-g.loc[reference,'rmse_high_mean'])
                item['普通日ΔRMSE vs'+name]=float(g.loc['parent_epoch100','rmse_clean_mean']-g.loc[reference,'rmse_clean_mean'])
            increments.append(item)
    increments=pd.DataFrame(increments); save('GAN_mean_metric_differences_vs_both_controls.csv',increments)
    increment_table=increments.round(3).to_markdown(index=False)
    p=summary.loc[summary.arm.eq('parent_epoch100')].set_index(['fold','objective'])
    main=p.loc['main']
    actual=f"物化约束GAN臂主验证期高值RMSE，原HGB为{main.loc['original_hgb','rmse_high_mean']:.3f}，线性Ridge为{main.loc['linear_ridge','rmse_high_mean']:.3f}，二次Ridge为{main.loc['quadratic_ridge','rmse_high_mean']:.3f}；最高浓度日观测231.2，对应三种子预测均值依次为{main.loc['original_hgb','peak_prediction_mean']:.2f}、{main.loc['linear_ridge','peak_prediction_mean']:.2f}、{main.loc['quadratic_ridge','peak_prediction_mean']:.2f}。这两种平滑回归器没有解决主验证期高浓度低估。三个折均未有候选满足完整训练内门槛，全部回退原HGB。"
    qfloor=rows.loc[rows.fold.eq('main')&rows.arm.eq('parent_epoch100')&rows.objective.eq('quadratic_ridge')].sort_values('seed')
    floor_counts='、'.join(str(int(v)) for v in qfloor.tail_raw_negative_count)
    floor_high_total=int(rows.floor_high_count.sum())
    brief=f"""# 平滑尾部回归对照

2026-10-15。完成50次新Ridge回归拟合（内层8次、外层42次）；另有100次StandardScaler拟合及50次PolynomialFeatures元数据fit。新增GAN和风险分类器均为0。

{actual}

{parent}

单位μg/m³；偏差为预测减观测。表中为三个显示槽位均值；real_only三个槽位复用同一个实际模型。选定方案：{choices}。本轮沿用原物化约束合成样本，仅替换尾部预测器；二次统计交互不代表新增化学机理。

二次模型在2023-01-11的三种子预测均值为190.92，当天观测128.3；而真实最高日2023-01-10观测231.2，二次预测均值只有120.19。这说明该峰值过程存在日期错位，不能推广为全部高值均滞后。主折GAN二次模型三个种子的负tail下限处理分别涉及{floor_counts}日，均为观测≤75的日期；全部配置被floor的观测>75日总数为{floor_high_total}。二次模型能够输出比旧模型更高的部分估计值，但最高预测日未必是真实最高浓度日。全部108个配置的“最高预测日—真实最高日”对照已保存；输出范围扩大本身不表示峰值预测更准。没有读取或重新评分旧测试集，当前是已查看验证期上的探索性比较，没有替换原方案。
"""
    common=brief+f"""
## 方法与时间边界

保留旧base、旧gate、原路由、history26输入、真实flat8权重在原真实行内归一，以及每条原合成样本0.25权重。只替换尾部：候选一为线性Ridge（26基函数），候选二为二次Ridge（377基函数，含平方和两两交互）。第一级StandardScaler、基函数后的第二级StandardScaler均仅在真实训练前缀按自然频率拟合；Ridge使用全部对应训练行及原权重，固定alpha=0.1×真实样本数，solver=SVD，截距不惩罚。候选确定性拟合不使用随机种子；种子标记表示GAN/重采样来源差异。

两个候选将尾部原始输出做max(0,raw_tail)，没有上限裁切。原始tail、floor标记、非负tail及合成预测均保存。最终预测仍是冻结混合比例下base与非负tail的组合。负值floor是数值可行性处理，不是物化方向、单调性或守恒约束。

每个候选使用相应折的两个更早真实年度核对：任一年度高值RMSE比例≤1.05、两年均值≤0.98；任一年度整体RMSE比例≤1.05、普通日RMSE比例≤1.10；两年平均绝对高值偏差比例≤0.95。原绝对偏差<1时改为不恶化并排除相对偏差比。符合全部条件后按固定加权分数选择；无合格候选则回退原HGB。此为拟合前冻结的本轮guard，不能与此前分位数轮每年高值比例≤0.95的门槛混同。逐候选、逐年度结果另存CSV。

选择在外层预测前冻结，同折所有数据臂使用同一方法，其余固定候选仅作为预定消融对照。108行=3验证折×3显示种子×3数据臂×4分支；训练内选定分支复用固定模型，不增加拟合。

## 物化约束与GAN增量

原GAN的DI/RI统计方向、定义一致性、取值范围、峰值及AP配额验收保持不变；未新训练GAN，未放宽验收。RI仍是NO₂+MDA8代理量，不能称为完整化学动力学或守恒。二次多项式只增加统计曲面，不保证任何物化导数方向。

同一数据臂下比较新尾部与原HGB，反映回归器改变；同一尾部下GAN与真实/配额重采样相比，才是合成数据增量。以下为“GAN减对照”的误差差值，负数表示GAN误差较小，不表示显著性或正式采用。

{increment_table}

## 全部数据臂与方法

{all_table}

## 各阈值与整体误差

{extreme}

主验证期>75共33日；>150三个验证折仅3、2、7日。误差符号比例接近50%本身不能证明准确，须同时检查RMSE、偏差和普通日代价。三槽SD是描述性来源差异，不是置信区间；real_only每折每方法一个实际模型，其重复槽位不代表三次独立训练。按真实已观测t−1及更早历史更新输入，任务仍是同日浓度估计。

## floor与外推诊断

all_108_floor_and_extrapolation_diagnostics.csv记录每配置原始tail范围、负值/floor天数、其中观测>75和≤75的天数，以及tail/最终预测超过真实训练最大值的次数。all_floor_applied_dates_with_observed_high_flag.csv保留全部floor日期与观测高值标记；任何高值日期被floor也不删除。all_108_maximum_prediction_day_vs_maximum_observation_day.csv并列保存最高预测日期与其观测、真实最高日期与其预测。不能把“某天估计更高”替代“真实峰值当天估计更准”。本轮报告只读取保存结果并复算，没有新增模型拟合、加载模型或外层重新选择。
"""
    (REPORT/'简短汇报.md').write_text(brief,encoding='utf-8')
    (REPORT/'完整结果.md').write_text(common,encoding='utf-8')
    captions=f"""图1 三个验证折的平滑尾部与数据臂完整对照。列为主、2020、2021验证期；行依次为观测>75 μg/m³的RMSE、观测≤75的RMSE、高值平均偏差、低估日比例。四种标记为原HGB、线性Ridge、二次Ridge、训练内选定分支，均值±三个显示槽位样本SD。real_only每折每方法仅一个实际模型，在三槽复用；SD不是置信区间。50%虚线仅表示符号平衡。训练内选择：{choices}。所有108配置均纳入，不按外层结果挑选。

图2 主验证期物化约束GAN臂固定seed42的三种尾部预测散点。左至右原HGB、线性Ridge、二次Ridge；同549日、0—250等比例共轴。灰点为观测≤75 μg/m³，空心点为观测>75，虚线为1∶1线。图内指标针对33个高值日，属于固定seed42，不是图1三槽均值。训练内选定分支等于原HGB，未重复画相同散点。>150仅3日，不能据少数极端点推断稳定收益。真实及重采样完整指标列于图1和全部表格，所有逐日预测均保存。
"""
    captions+='\n\n图3 主验证期物化约束GAN臂2023-01-05至15日的峰值过程。黑线为观测，三种方法线为三个来源种子的逐日平均，淡色带为三个种子的最小—最大范围，并非置信区间；1月10日竖虚线标记真实最高日。窗口按事后已知最高观测日±5天固定，仅用于病例诊断，不参与选择或形成新评价集。该过程展示二次模型在真实峰值翌日估计偏高，不能据此认定所有高值都存在同样时差。\n'
    (REPORT/'图注.md').write_text(captions,encoding='utf-8')


def main():
    if not (OUT / 'experiment_complete.json').exists():
        raise RuntimeError('Wait for complete training before producing the report.')
    FIGURES.mkdir(parents=True, exist_ok=True)
    rows, bins, peaks, frames, protocol, frozen, done, checks = completed_data()
    summary = summarize(rows)
    save('all_36_groups_three_seed_mean_sd.csv', summary)
    contrasts(rows)
    write_reports(summary, rows, peaks, frozen, done)
    drawing.style()
    figures = [('Fig01_三验证期平滑尾部与数据臂完整对照', figure_metrics(summary, frozen)),
               ('Fig02_主验证期GAN固定种子三方法共同轴散点', figure_scatter(frames)),
               ('Fig03_最高浓度过程时序', figure_peak_process(frames))]
    dimensions = []
    for name, fig in figures:
        for ext in ('png', 'svg'):
            fig.savefig(FIGURES / (name + '.' + ext), dpi=600)
        dimensions.append(dict(name=name, width_mm=fig.get_figwidth() / MM, height_mm=fig.get_figheight() / MM))
        plt.close(fig)
    HASHES[str(Path(__file__))] = sha(__file__)
    assert all(sha(path) == digest for path, digest in HASHES.items())
    audit = dict(status='passed', checks=checks, actual_new_tail_fits=50, new_StandardScaler_fits=100, new_PolynomialFeatures_metadata_fits=50, new_GAN_fits=0, new_gate_fits=0,
                 source_sha256=HASHES, source_files_unchanged=True,
                 output_sha256={str(p.relative_to(REPORT)): sha(p) for p in REPORT.rglob('*') if p.is_file() and p.name != 'report_integrity_audit.json'},
                 figures=dimensions, font_size_pt=7, raster_dpi=600, pdf_written=False,
                 no_outer_selection=True, no_incumbent_replacement=True,
                 independent_real_only_model_per_fold_method=1, visual_review_required=True)
    (REPORT / 'report_integrity_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(dict(status='passed', predictions_recomputed=108, bins_recomputed=540,
                         maximum_metric_difference=checks['maximum_metric_difference'], figures=3), ensure_ascii=False))


if __name__ == '__main__':
    main()
