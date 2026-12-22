"""Zero-fit report: frozen seven-day context experiment and two cached controls.

Reads only saved CSV/JSON outcomes inside the authorized internal year. Reporting
does not load a checkpoint, raw source data, or arrays, and never trains a model.
"""
from pathlib import Path
import json
import hashlib
import argparse

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import report_epl_mlp_20261017 as design

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT/'outputs/sequence_context_20261018'
OLD = ROOT/'outputs/peak_environment_delta_20261018'
AUDIT = ROOT/'diagnostics/sequence_context_review_audit_20261018/audit_receipt.json'
SEEDS = [42, 2026, 3407]
ARMS = ['D_mse', 'D_p01', 'P_pool', 'O_order', 'B_boundary']
NEW = ['P_pool', 'O_order', 'B_boundary']
POLICIES = ['rmse_selected', 'timing_selected', 'fixed200']
LABEL = {'D_mse': 'MSE对照', 'D_p01': '邻日排序', 'P_pool': '池化上下文',
         'B_boundary': '有序＋边界', 'O_order': '有序上下文'}
SHORT = {'D_mse':'MSE', 'D_p01':'排序', 'P_pool':'池化', 'B_boundary':'边界', 'O_order':'有序'}
COLOR = {'D_mse':'#777777', 'D_p01':'#0072B2', 'P_pool':'#009E73',
         'B_boundary':'#8D63A6', 'O_order':'#D55E00'}
LINE = {'D_mse':'--', 'D_p01':':', 'P_pool':'-.', 'B_boundary':'--', 'O_order':'-'}
METRICS = ['rmse_all', 'rmse_high', 'rmse_clean', 'rmse_gt150', 'weighted_timing_cost',
           'matched_peak_time_mae', 'n_missed_events', 'n_false_predicted_events',
           'on_time_events', 'event_peak_amplitude_rmse', 'peak_prediction',
           'highest_event_offset_days', 'global_peak_date_offset_days',
           'n_high','bias_high','n_high_rise','rmse_high_rise','bias_high_rise',
           'n_high_fall','rmse_high_fall','bias_high_fall',
           'n_transition_down','rmse_transition_down','bias_transition_down']
HASHES = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path = Path(path).resolve()
    if path.suffix.lower() not in ('.csv', '.json', '.py', '.md') or path.name == 'supplied_data.csv':
        raise ValueError('Report reads only saved outcome tables and text metadata.')
    digest = sha(path)
    assert str(path) not in HASHES or HASHES[str(path)] == digest, path
    HASHES[str(path)] = digest
    return path


def csv(path):
    return pd.read_csv(track(path), float_precision='round_trip')


def js(path):
    return json.loads(track(path).read_text(encoding='utf-8-sig'))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def save_table(folder, name, frame):
    frame.to_csv(folder/name, index=False, encoding='utf-8-sig')


def boolean(value):
    return str(value).lower() == 'true'


def fmt(value, n=2):
    return '—' if pd.isna(value) else f'{float(value):.{n}f}'


def offset(value):
    return '漏报' if pd.isna(value) else f'{int(value):+d}' if value else '0'


def runs(mask):
    mask = np.asarray(mask, dtype=bool)
    return list(zip(np.flatnonzero(mask & ~np.r_[False, mask[:-1]]),
                    np.flatnonzero(mask & ~np.r_[mask[1:], False])))


def event_assignment(frame):
    """Independently preserve existing first-argmax, ±1-day Hungarian rule."""
    y, p = frame.observed_pm25.to_numpy(), frame.predicted_pm25.to_numpy()
    observed, predicted = runs(y > 75), runs(p > 75)
    yp = [lo+int(np.argmax(y[lo:hi+1])) for lo, hi in observed]
    pp = [lo+int(np.argmax(p[lo:hi+1])) for lo, hi in predicted]
    n, m = len(observed), len(predicted)
    cost = np.full((n, m+n), 1e9)
    for i, (lo, hi) in enumerate(observed):
        for j, (pl, ph) in enumerate(predicted):
            if ph >= max(0, lo-1) and pl <= min(len(y)-1, hi+1):
                cost[i, j] = abs(pp[j]-yp[i]) + j*1e-7
        cost[i, m+i] = 10000.
    chosen = {i:j for i,j in zip(*linear_sum_assignment(cost)) if j < m and cost[i,j] < 10000}
    return observed, predicted, yp, pp, chosen


def read_all(out):
    complete = js(out/'run_complete.json')
    audit = js(AUDIT)
    assert complete['completed'] and complete['actual_new_predictor_fits'] == 9
    assert audit['verified'], 'Independent audit must pass before reporting.'
    if 'source_files_unchanged' in audit:
        assert audit['source_files_unchanged']
    protocol = js(out/'protocol_before_training.json')
    decision = js(out/'screening_decision.json')
    assert decision['primary'] == 'O_order'
    for name in ['source_hashes.json', 'context_support.json', 'initialization_check.json', 'pretraining_check.json']:
        js(out/name)
    controls = csv(out/'cached_controls.csv')
    assert set(controls.arm) == {'D_mse','D_p01'}
    new = csv(out/'validation_metrics.csv')
    assert set(new.arm) == set(NEW)
    table = pd.concat([controls, new], ignore_index=True)
    assert not table.duplicated(['seed','arm','policy']).any()
    table['reused'] = table.arm.isin(['D_mse','D_p01'])
    old_events = csv(OLD/'event_metrics.csv')
    old_events = old_events[old_events.arm.isin(['D_mse','D_p01'])].copy()
    events = pd.concat([old_events, csv(out/'event_metrics.csv')], ignore_index=True)
    assert len(events) == 12*len(table)
    for idx,row in table.iterrows():
        ee=events[events.seed.eq(row.seed)&events.arm.eq(row.arm)&events.policy.eq(row.policy)]
        peak=ee.sort_values(['observed_peak','event_id'],ascending=[False,True]).iloc[0]
        assert peak.observed_peak_date==row.peak_date
        table.loc[idx,'highest_event_predicted_peak_date']=peak.predicted_peak_date if boolean(peak.matched) else ''
        table.loc[idx,'highest_event_predicted_peak']=float(peak.predicted_peak) if boolean(peak.matched) else np.nan
    fits = csv(out/'fit_inventory.csv')
    assert len(fits) == 9 and fits.actual_new_fits.sum() == 9 and set(fits.arm) == set(NEW)
    histories = []
    for arm in ARMS:
        source = OLD if arm.startswith('D_') else out
        for seed in SEEDS:
            h = csv(source/f'predictor/seed_{seed}/arm_{arm}/training_history.csv')
            assert h.epoch.tolist() == list(range(1,201))
            h['seed'], h['arm'], h['reused'] = seed, arm, arm.startswith('D_')
            histories.append(h)
    history = pd.concat(histories, ignore_index=True)
    frames, checks = {}, []
    reference = None
    for row in table.itertuples(index=False):
        frame = csv(row.prediction_path)
        frame.date = pd.to_datetime(frame.date)
        assert frame.date.tolist() == list(pd.date_range('2021-03-01','2022-02-28'))
        assert len(frame) == 365 and np.isfinite(frame[['observed_pm25','predicted_pm25','observed_lag1']]).all().all()
        if reference is None:
            reference = frame
        else:
            np.testing.assert_array_equal(frame.observed_pm25, reference.observed_pm25)
            np.testing.assert_array_equal(frame.observed_lag1, reference.observed_lag1)
        error = frame.predicted_pm25.to_numpy()-frame.observed_pm25.to_numpy()
        y, p = frame.observed_pm25.to_numpy(), frame.predicted_pm25.to_numpy()
        high = y > 75
        numerical = dict(rmse_all=np.sqrt(np.mean(error**2)), rmse_high=np.sqrt(np.mean(error[high]**2)),
                         rmse_clean=np.sqrt(np.mean(error[~high]**2)),
                         missed_high_count=((p <= 75)&high).sum(), false_alarm_count=((p > 75)&~high).sum())
        observed, predicted, yp, pp, matched = event_assignment(frame)
        assert len(observed) == 12
        e = events[events.seed.eq(row.seed)&events.arm.eq(row.arm)&events.policy.eq(row.policy)].sort_values('event_id')
        assert e.event_id.tolist() == list(range(12))
        for i, er in enumerate(e.itertuples(index=False)):
            assert str(frame.date.iloc[yp[i]].date()) == er.observed_peak_date
            assert boolean(er.matched) == (i in matched)
            np.testing.assert_allclose([er.observed_peak,er.prediction_at_observed_peak], [y[yp[i]],p[yp[i]]], atol=1e-10,rtol=1e-12)
            if i in matched:
                j = matched[i]
                assert int(er.predicted_event_id) == j
                assert int(er.peak_offset_days) == pp[j]-yp[i]
                assert er.predicted_peak_date == str(frame.date.iloc[pp[j]].date())
        weights = np.maximum(y[yp]-75,1)
        costs = [abs(pp[matched[i]]-yp[i]) if i in matched else 3 for i in range(12)]
        numerical.update(weighted_timing_cost=np.dot(weights,costs)/weights.sum(),
                         n_missed_events=12-len(matched),n_false_predicted_events=len(predicted)-len(matched))
        discrepancies = [abs(float(value)-float(getattr(row,key))) for key,value in numerical.items()]
        assert max(discrepancies) < 1e-9
        frames[int(row.seed),row.arm,row.policy] = frame
        checks.append(dict(seed=row.seed,arm=row.arm,policy=row.policy,rows=365,
                           final_date='2022-02-28',maximum_metric_discrepancy=max(discrepancies),verified=True))
    for arm in ARMS:
        for policy in ['rmse_selected','fixed200']:
            assert set(table.loc[table.arm.eq(arm)&table.policy.eq(policy),'seed']) == set(SEEDS)
    return table, events, fits, history, frames, pd.DataFrame(checks), protocol, decision, audit


def summarize(table, columns):
    rows = []
    for arm in ARMS:
        for policy in POLICIES:
            g = table[table.arm.eq(arm)&table.policy.eq(policy)]
            available = sorted(set(g.seed.astype(int)))
            complete = available == SEEDS
            row = dict(arm=arm,label=LABEL[arm],policy=policy,n_available=len(available),
                       available_seeds=','.join(map(str,available)),
                       missing_seeds=','.join(map(str,sorted(set(SEEDS)-set(available)))),complete_three_seeds=complete)
            for key in columns:
                row[key+'_mean'] = float(g[key].mean()) if complete and g[key].notna().all() else np.nan
                row[key+'_sd'] = float(g[key].std(ddof=1)) if complete and g[key].notna().all() else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def detection_diagnostics(table, events, frames):
    daily, truth_rows, predicted_rows = [], [], []
    for row in table.itertuples(index=False):
        frame = frames[int(row.seed),row.arm,row.policy]
        y, p = frame.observed_pm25.to_numpy(), frame.predicted_pm25.to_numpy()
        yh, ph = y > 75, p > 75
        tp, fn, fp, tn = (int(m.sum()) for m in [yh&ph,yh&~ph,~yh&ph,~yh&~ph])
        precision = tp/(tp+fp) if tp+fp else 0.
        recall = tp/(tp+fn) if tp+fn else 0.
        f1 = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.
        obs, pred, yp, pp, matched = event_assignment(frame)
        prefix = dict(seed=int(row.seed),arm=row.arm,policy=row.policy)
        ee = events[events.seed.eq(row.seed)&events.arm.eq(row.arm)&events.policy.eq(row.policy)]
        missed_with_detection = missed_with_peak = merged_count = bridged = 0
        for i, ((lo,hi), peak) in enumerate(zip(obs,yp)):
            e = ee.loc[ee.event_id.eq(i)].iloc[0]
            unmatched = not boolean(e.matched)
            any_detection, peak_detected = bool(ph[lo:hi+1].any()), bool(ph[peak])
            strict_ids = [j for j,(pl,pr) in enumerate(pred) if pr >= lo and pl <= hi]
            if unmatched:
                missed_with_detection += int(any_detection)
                missed_with_peak += int(peak_detected)
            truth_rows.append(dict(**prefix,event_id=i,observed_start=str(frame.date.iloc[lo].date()),
                observed_end=str(frame.date.iloc[hi].date()),observed_peak_date=str(frame.date.iloc[peak].date()),
                observed_peak=float(y[peak]),matched=not unmatched,unmatched_true_event=unmatched,
                any_prediction_above75_inside_true_interval=any_detection,
                prediction_above75_at_true_peak=peak_detected,prediction_at_true_peak=float(p[peak]),
                strict_overlapping_predicted_ids=','.join(map(str,strict_ids)),
                unmatched_but_interval_detected=unmatched and any_detection,
                unmatched_but_peak_detected=unmatched and peak_detected))
        for j, (lo,hi) in enumerate(pred):
            ids = [i for i,(tl,tr) in enumerate(obs) if tr >= lo and tl <= hi]
            merged = len(ids) >= 2
            bridge_indices = np.array([],dtype=int)
            if merged:
                merged_count += 1
                first_end, last_start = obs[ids[0]][1], obs[ids[-1]][0]
                candidates = np.arange(max(lo,first_end+1),min(hi,last_start-1)+1)
                bridge_indices = candidates[~yh[candidates]]
                bridged += len(bridge_indices)
            predicted_rows.append(dict(**prefix,predicted_event_id=j,
                predicted_start=str(frame.date.iloc[lo].date()),predicted_end=str(frame.date.iloc[hi].date()),
                predicted_peak_date=str(frame.date.iloc[pp[j]].date()),predicted_peak=float(p[pp[j]]),
                predicted_duration_days=int(hi-lo+1),strict_overlap_true_count=len(ids),
                strict_overlap_true_ids=','.join(map(str,ids)),merged_strict_true_events=merged,
                associated_true_start=str(frame.date.iloc[obs[ids[0]][0]].date()) if ids else '',
                associated_true_end=str(frame.date.iloc[obs[ids[-1]][1]].date()) if ids else '',
                associated_true_peaks=','.join(str(frame.date.iloc[yp[i]].date()) for i in ids),
                bridged_ordinary_days=int(len(bridge_indices)),
                bridged_ordinary_dates=','.join(str(frame.date.iloc[k].date()) for k in bridge_indices),
                assigned_to_true_id=next((i for i,jj in matched.items() if jj==j),np.nan)))
        daily.append(dict(**prefix,TP=tp,FN=fn,FP=fp,TN=tn,precision=precision,recall=recall,F1=f1,
            n_true_high_days=int(yh.sum()),n_predicted_high_days=int(ph.sum()),
            unmatched_true_events=int(row.n_missed_events),
            unmatched_but_interval_detected=missed_with_detection,unmatched_but_peak_detected=missed_with_peak,
            strict_merged_predicted_runs=merged_count,bridged_ordinary_days=bridged))
        assert tp+fn+fp+tn == 365 and tp+fn == 39
    return pd.DataFrame(daily),pd.DataFrame(truth_rows),pd.DataFrame(predicted_rows)


def epoch_diagnostics(history):
    rows = []
    for (seed,arm), h in history.groupby(['seed','arm'],sort=False):
        eligible = h.timing_eligible.map(boolean)
        on_time = h.highest_event_matched.map(boolean)&h.highest_event_offset_days.eq(0)
        same_max = h.maximum_prediction_date.eq(h.peak_date)
        rows.append(dict(seed=int(seed),arm=arm,reused=arm.startswith('D_'),epochs=200,
            timing_eligible_epochs=int(eligible.sum()),highest_event_same_day_epochs=int(on_time.sum()),
            highest_event_same_day_and_eligible_epochs=int((on_time&eligible).sum()),
            annual_max_same_day_epochs=int(same_max.sum()),
            annual_max_same_day_and_eligible_epochs=int((same_max&eligible).sum())))
    return pd.DataFrame(rows)


def make_figures(report,table,events,frames,summary,daily,counts,history):
    design.style()
    folder = report/'figures'
    folder.mkdir(exist_ok=True)
    paths = []
    reference = frames[42,'D_mse','rmse_selected']
    y = reference.observed_pm25.to_numpy()
    display_max=max(float(y.max()),max(float(frames[seed,arm,'rmse_selected'].predicted_pm25.max())
        for seed in SEEDS for arm in ARMS))
    shared_ymax=max(100.,25.*np.ceil(1.08*display_max/25.))
    assert shared_ymax>display_max,'All selected predictions must remain inside figure axes.'
    dump(report/'figure_axis_limits.json',dict(ymin=0.,shared_ymax=float(shared_ymax),
        maximum_visible_observation_or_prediction=float(display_max),
        scope='All365days;allthree seeds;allfive methods;rmse_selected;displayonly',
        event_window_selection_uses_observations_only=True))
    truth = runs(y > 75)
    peaks = [lo+int(np.argmax(y[lo:hi+1])) for lo,hi in truth]
    top = sorted(sorted(peaks,key=lambda i:(-y[i],i))[:2])
    selected = []
    handles = [Line2D([],[],c='black',lw=1.2,marker='o',ms=3,label='观测')]+[
        Line2D([],[],c=COLOR[a],lw=1.15 if a=='O_order' else .85,ls=LINE[a],label=LABEL[a]) for a in ARMS]
    # Two strongest observed high-run maxima; every seed and every method.
    fig,axs = plt.subplots(2,3,figsize=(8.5,5.25),sharey=True)
    fig.subplots_adjust(left=.08,right=.965,bottom=.17,top=.95,hspace=.49,wspace=.20)
    for r,peak in enumerate(top):
        date = reference.date.iloc[peak]
        window = (date-pd.Timedelta(days=4),date+pd.Timedelta(days=4))
        selected.append(dict(rank_by_observed_peak=1+sorted(peaks,key=lambda i:(-y[i],i)).index(peak),
            observed_peak_date=str(date.date()),observed_peak=float(y[peak]),
            window_start=str(window[0].date()),window_end=str(window[1].date()),rule='top2 observed >75 runs; firstargmax; +/-4days'))
        for c,seed in enumerate(SEEDS):
            ax = axs[r,c];design.axes_style(ax)
            mask = reference.date.between(*window)
            ax.plot(reference.loc[mask,'date'],reference.loc[mask,'observed_pm25'],'o-',c='#202020',lw=1.15,ms=3,zorder=5)
            for arm in ARMS:
                f = frames[seed,arm,'rmse_selected'];q=f.loc[mask]
                ax.plot(q.date,q.predicted_pm25,c=COLOR[arm],ls=LINE[arm],
                        lw=1.2 if arm=='O_order' else .85,marker='s' if arm=='O_order' else None,ms=2.2)
            ax.axvline(date,c='#222222',lw=.65,ls=':')
            ax.axhline(75,c='#999999',lw=.55,ls=':')
            er = events[events.seed.eq(seed)&events.arm.eq('O_order')&events.policy.eq('rmse_selected')&events.observed_peak_date.eq(str(date.date()))].iloc[0]
            ax.text(.04,.96,f'有序：{offset(er.peak_offset_days)} 天' if boolean(er.matched) else '有序：漏报',
                    transform=ax.transAxes,va='top',fontproperties=design.cjk(7.5))
            ax.set_title(f'({chr(97+r*3+c)}) seed {seed} · {date:%m-%d}',loc='left',fontsize=8)
            ax.set(xlim=window,ylim=(0,shared_ymax))
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
            ax.set_xlabel(f'{date.year}年',fontproperties=design.cjk(7.5))
            if c==0:ax.set_ylabel('PM₂.₅ / (μg·m⁻³)',fontproperties=design.cjk(8))
    fig.legend(handles=handles,ncol=3,loc='lower center',bbox_to_anchor=(.52,.005),prop=design.cjk(7.5),handlelength=2.8,columnspacing=1.8)
    fig.text(.52,.09,'按整体RMSE选轮次；竖线为真实峰日，水平线为75 μg·m⁻³。',
             ha='center',fontproperties=design.cjk(6.8))
    paths += design.save_figure(fig,folder,'Fig01_两个最强过程_全部种子与方案')

    fig,axs = plt.subplots(1,3,figsize=(8.5,3.0))
    fig.subplots_adjust(left=.085,right=.985,bottom=.24,top=.90,wspace=.25)
    finite = events.loc[events.policy.eq('rmse_selected'),'peak_offset_days'].dropna()
    limit = max(2,int(np.ceil(abs(finite).max())))
    cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('#969696')
    norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit)
    for ax,seed in zip(axs,SEEDS):
        matrix=np.full((len(ARMS),12),np.nan)
        for i,arm in enumerate(ARMS):
            q=events[events.seed.eq(seed)&events.arm.eq(arm)&events.policy.eq('rmse_selected')].sort_values('event_id')
            for j,er in enumerate(q.itertuples(index=False)):
                if boolean(er.matched):matrix[i,j]=er.peak_offset_days
        ax.imshow(matrix,cmap=cmap,norm=norm,aspect='auto')
        for (i,j),value in np.ndenumerate(matrix):
            ax.text(j,i,'漏' if np.isnan(value) else offset(value),ha='center',va='center',fontproperties=design.cjk(6.5),
                    color='white' if np.isnan(value) or abs(value)>=.6*limit else '#222222')
        dates=events[events.seed.eq(seed)&events.arm.eq('D_mse')&events.policy.eq('rmse_selected')].sort_values('event_id').observed_peak_date
        ax.set_xticks(range(12),[d[5:] for d in dates],rotation=90,fontsize=6.5)
        ax.set_yticks(range(5),[SHORT[a] for a in ARMS],fontproperties=design.cjk(7))
        ax.set_title(f'seed {seed}',loc='left',fontsize=8)
        ax.set_xlabel('真实峰日（月-日）',fontproperties=design.cjk(7.5));ax.tick_params(length=0)
    fig.text(.53,.03,'负值：提前；0：同日；正值：滞后（天）；灰色：漏报。均按整体RMSE选轮次。',ha='center',fontproperties=design.cjk(7.2))
    paths += design.save_figure(fig,folder,'Fig02_全部12个过程_峰日偏差')

    fig,axs=plt.subplots(2,3,figsize=(8.5,5.4))
    fig.subplots_adjust(left=.085,right=.985,bottom=.11,top=.92,wspace=.36,hspace=.50)
    compare=[('weighted_timing_cost','含漏报惩罚的峰时误差 / 天'),('matched_peak_time_mae','已匹配峰时MAE / 天'),
             ('n_missed_events','漏报过程 / 12个'),('rmse_all','整体RMSE / (μg·m⁻³)'),
             ('rmse_high','高值日RMSE / (μg·m⁻³)'),('rmse_clean','普通日RMSE / (μg·m⁻³)')]
    for ax,(key,title),letter in zip(axs.flat,compare,'abcdef'):
        design.axes_style(ax)
        for i,arm in enumerate(ARMS):
            g=table[table.arm.eq(arm)&table.policy.eq('rmse_selected')].set_index('seed').loc[SEEDS]
            ax.scatter(i+np.array([-.13,0,.13]),g[key],c=COLOR[arm],s=15,marker='o',alpha=.7)
            ax.plot([i-.2,i+.2],[g[key].mean()]*2,c=COLOR[arm],lw=1.6)
        ax.set_xticks(range(5),[SHORT[a] for a in ARMS],fontproperties=design.cjk(7))
        ax.set_xlim(-.5,4.5);ax.set_title(f'({letter}) {title}',loc='left',fontproperties=design.cjk(7.5))
    fig.text(.53,.025,'圆点：全部三个seed；横线：三个seed均值。选择规则固定为内部整体RMSE最低轮次。',ha='center',fontproperties=design.cjk(7.2))
    paths += design.save_figure(fig,folder,'Fig03_峰时与浓度误差_完整三次结果')

    fig,axs=plt.subplots(3,1,figsize=(8.5,5.5),sharex=True,sharey=True)
    fig.subplots_adjust(left=.075,right=.985,bottom=.10,top=.89,hspace=.28)
    for ax,seed in zip(axs,SEEDS):
        design.axes_style(ax)
        ax.plot(reference.date,reference.observed_pm25,c='#202020',lw=.85,label='观测',zorder=5)
        for arm in ARMS:
            f=frames[seed,arm,'rmse_selected']
            ax.plot(f.date,f.predicted_pm25,c=COLOR[arm],ls=LINE[arm],lw=.8 if arm=='O_order' else .6,label=LABEL[arm])
        ax.axhline(75,c='#999999',lw=.5,ls=':');ax.set_title(f'seed {seed}',loc='left',fontsize=8)
        ax.set_ylabel('μg·m⁻³',fontsize=8);ax.set_ylim(0,shared_ymax)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    axs[-1].set_xlim(reference.date.min(),reference.date.max())
    fig.legend(handles=handles,ncol=3,loc='upper center',bbox_to_anchor=(.53,1),prop=design.cjk(7.3),handlelength=2.8)
    paths += design.save_figure(fig,folder,'Fig04_完整365天_真实值与预测值')

    fig,axs=plt.subplots(1,2,figsize=(8.5,3.0))
    fig.subplots_adjust(left=.07,right=.985,bottom=.20,top=.89,wspace=.34)
    ax=axs[0]
    qualification=np.zeros((5,3))
    text=np.empty((5,3),dtype=object)
    for i,arm in enumerate(ARMS):
        for j,seed in enumerate(SEEDS):
            g=table[table.arm.eq(arm)&table.seed.eq(seed)&table.policy.eq('timing_selected')]
            qualification[i,j]=int(len(g)>0)
            text[i,j]='未合格' if not len(g) else f'{int(g.iloc[0].epoch)}轮\n{g.iloc[0].weighted_timing_cost:.2f}天'
    ax.imshow(qualification,cmap=matplotlib.colors.ListedColormap(['#E2E2E2','#BDD9DF']),vmin=0,vmax=1,aspect='auto')
    for (i,j),value in np.ndenumerate(text):ax.text(j,i,value,ha='center',va='center',fontproperties=design.cjk(7))
    ax.set_xticks(range(3),[str(s) for s in SEEDS]);ax.set_yticks(range(5),[SHORT[a] for a in ARMS],fontproperties=design.cjk(7))
    ax.tick_params(length=0);ax.set_title('(a) 峰时优先：资格与轮次',loc='left',fontproperties=design.cjk(8))
    ax=axs[1];design.axes_style(ax)
    for i,arm in enumerate(ARMS):
        g=table[table.arm.eq(arm)&table.policy.eq('timing_selected')]
        for seed,delta in zip(SEEDS,[-.12,0,.12]):
            q=g[g.seed.eq(seed)]
            if len(q):ax.scatter(i+delta,q.iloc[0].weighted_timing_cost,c=COLOR[arm],s=20)
        if set(g.seed)==set(SEEDS):ax.plot([i-.2,i+.2],[g.weighted_timing_cost.mean()]*2,c=COLOR[arm],lw=1.7)
    ax.set_xticks(range(5),[SHORT[a] for a in ARMS],fontproperties=design.cjk(7));ax.set_xlim(-.5,4.5)
    ax.set_ylabel('含漏报惩罚的峰时误差 / 天',fontproperties=design.cjk(7.5))
    ax.set_title('(b) 缺失seed不补值、不算均值',loc='left',fontproperties=design.cjk(8))
    fig.text(.53,.045,'沿用预先固定的误差、漏报和误报保护条件；未合格结果保留。',ha='center',fontproperties=design.cjk(7.2))
    paths += design.save_figure(fig,folder,'Fig05_峰时优先_资格与缺失')

    fig,axs=plt.subplots(1,3,figsize=(8.5,2.9))
    fig.subplots_adjust(left=.075,right=.985,bottom=.22,top=.88,wspace=.38)
    for ax,key,title in zip(axs,['recall','FP','strict_merged_predicted_runs'],
                           ['高值日召回率','误报普通日 / 天','跨多个真实过程的预测段 / 个']):
        design.axes_style(ax)
        for i,arm in enumerate(ARMS):
            g=daily[daily.arm.eq(arm)&daily.policy.eq('rmse_selected')].set_index('seed').loc[SEEDS]
            ax.scatter(i+np.array([-.13,0,.13]),g[key],c=COLOR[arm],s=16,alpha=.7)
            ax.plot([i-.2,i+.2],[g[key].mean()]*2,c=COLOR[arm],lw=1.6)
        ax.set_xticks(range(5),[SHORT[a] for a in ARMS],fontproperties=design.cjk(7));ax.set_xlim(-.5,4.5)
        ax.set_title(title,loc='left',fontproperties=design.cjk(7.5))
        if key=='recall':ax.set_ylim(0,1.03)
    fig.text(.53,.045,'逐日检测与严格区间重叠仅作诊断；原一对一事件匹配和合格判据保持不变。',ha='center',fontproperties=design.cjk(7.2))
    paths += design.save_figure(fig,folder,'Fig06_逐日检测与过程合并诊断')
    return paths,selected


def table_lines(frame, keys, headers):
    rows=['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(keys))+'|']
    for _,q in frame.iterrows():
        values=[]
        for key in keys:
            value=q[key]
            if key=='arm':value=LABEL[value]
            elif key.endswith('_days'):value=offset(value)
            elif isinstance(value,(float,np.floating)):value=fmt(value)
            elif pd.isna(value):value='—'
            values.append(str(value))
        rows.append('| '+' | '.join(values)+' |')
    return rows


def markdown(report,table,summary,decision,daily,ds,counts,selected,support):
    rows=['# 7日环境与浓度上下文实验（2026-10-18）','',
          '本轮新增9次预测器训练，池化、有序、有序加边界三个方案各3个seed；没有重新训练GAN。既有同输入MSE与邻日排序结果直接复用。', '',
          '**预设主检验是有序上下文 O_order 对同容量池化上下文 P_pool；B_boundary 是单列的次要边界监督检验。**', '',
          f'三个seed均通过峰时改善判据：{"是" if decision["timing_improved_all_three"] else "否"}；三个seed均满足最高峰时间解决判据：{"是" if decision["lag_solved_all_three"] else "否"}。本轮不自动替换主方案。','',
          '## 完整三个seed结果','',
          '下表统一按内部整体RMSE最低轮次选择，三个seed完整才计算均值；数值为各seed指标的算术平均。匹配峰时MAE只含已分配过程，加权峰时误差对漏报计3天，并按真实峰超出75的幅度加权。漏报与误报均为过程数。浓度误差单位为μg·m⁻³。','',
          '| 方法 | 整体RMSE | 高值RMSE | 普通日RMSE | 加权峰时/天 | 匹配峰时MAE/天 | 同日/12 | 漏报/12 | 误报 |',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    keys=['rmse_all','rmse_high','rmse_clean','weighted_timing_cost','matched_peak_time_mae',
          'on_time_events','n_missed_events','n_false_predicted_events']
    for arm in ARMS:
        q=summary[summary.arm.eq(arm)&summary.policy.eq('rmse_selected')].iloc[0]
        rows.append('|'+LABEL[arm]+'|'+'|'.join(fmt(q[k+'_mean']) for k in keys)+'|')
    a=summary[summary.arm.eq('P_pool')&summary.policy.eq('rmse_selected')].iloc[0]
    b=summary[summary.arm.eq('O_order')&summary.policy.eq('rmse_selected')].iloc[0]
    old=summary[summary.arm.eq('D_mse')&summary.policy.eq('rmse_selected')].iloc[0]
    rows+=['',f'池化背景结果：相对旧46维MSE，整体RMSE {old.rmse_all_mean:.2f}→{a.rmse_all_mean:.2f}；高值日 {old.rmse_high_mean:.2f}→{a.rmse_high_mean:.2f}；加权峰时 {old.weighted_timing_cost_mean:.3f}→{a.weighted_timing_cost_mean:.3f}天。池化同时增加聚合历史与模型容量，只能作为描述性改善，不能归因为环境历史或某个机理。',
           '',f'同容量主对照：整体RMSE {a.rmse_all_mean:.2f}→{b.rmse_all_mean:.2f}；高值日RMSE {a.rmse_high_mean:.2f}→{b.rmse_high_mean:.2f}；含漏报惩罚的加权峰时 {a.weighted_timing_cost_mean:.3f}→{b.weighted_timing_cost_mean:.3f}天；漏报 {a.n_missed_events_mean:.2f}→{b.n_missed_events_mean:.2f}，误报 {a.n_false_predicted_events_mean:.2f}→{b.n_false_predicted_events_mean:.2f}。',
           '',f'相对旧46维MSE：整体RMSE {old.rmse_all_mean:.2f}→{b.rmse_all_mean:.2f}；加权峰时 {old.weighted_timing_cost_mean:.3f}→{b.weighted_timing_cost_mean:.3f}天。此对照同时改变容量与历史输入，不能单独证明时间顺序的作用。','',
           '## 最高真实过程峰日与全年最大预测日期','',
           '真实最高峰由保存观测确定。事件偏差是匹配预测过程峰日减真实峰日，负值提前、正值滞后；未匹配填“漏报”。全年最大预测日期另列，不把另一个过程的较大预测误当最高真实过程已对齐。','']
    for policy,title in [('rmse_selected','整体RMSE选轮次'),('timing_selected','峰时优先选轮次')]:
        rows+=['### '+title,'',
               '| seed | 方法 | 轮次 | 真实峰日 | 匹配事件预测峰日 | 事件偏差/天 | 匹配事件预测峰值 | 真实峰日预测 | 全年最大预测日期 | 全年最大预测 |',
               '|---|---|---:|---|---|---:|---:|---:|---|---:|']
        for seed in SEEDS:
            for arm in ARMS:
                q=table[table.seed.eq(seed)&table.arm.eq(arm)&table.policy.eq(policy)]
                if q.empty:
                    rows.append(f'|{seed}|{LABEL[arm]}|未合格|—|—|—|—|—|—|—|')
                else:
                    q=q.iloc[0]
                    eventdate=q.highest_event_predicted_peak_date or '漏报'
                    rows.append(f'|{seed}|{LABEL[arm]}|{int(q.epoch)}|{q.peak_date}|{eventdate}|{offset(q.highest_event_offset_days)}|{fmt(q.highest_event_predicted_peak)}|{fmt(q.peak_prediction)}|{q.maximum_prediction_date}|{fmt(q.maximum_prediction)}|')
        rows+=['']
    rows+=['## 峰时优先资格与预设主判据','',
           '每个seed先按旧A无扩充模型的保护条件筛轮次：整体RMSE≤1.10倍，普通日RMSE≤1.05倍，事件漏报不增加、事件误报最多增加1个；合格后依次按加权峰时、同日比例、误报、过程峰幅误差、整体RMSE和最早轮次选择。无合格轮次保留缺失，不补其他轮次，不对幸存seed求平均。','',
           '| 方法 | 合格seed/3 | 加权峰时均值/天 | 匹配峰时MAE/天 | 漏报均值 | 误报均值 | 缺失seed |',
           '|---|---:|---:|---:|---:|---:|---|']
    for arm in ARMS:
        q=summary[summary.arm.eq(arm)&summary.policy.eq('timing_selected')].iloc[0]
        rows.append(f'|{LABEL[arm]}|{int(q.n_available)}|{fmt(q.weighted_timing_cost_mean,3)}|{fmt(q.matched_peak_time_mae_mean,3)}|{fmt(q.n_missed_events_mean)}|{fmt(q.n_false_predicted_events_mean)}|{q.missing_seeds or "—"}|')
    rows+=['',
           '有序对池化的主改善要求：三seed分别满足加权峰时更低、漏报与误报均不增加、已匹配绝对峰时误差总和不增，高值RMSE与过程峰幅RMSE均不超过同seed对照的1.10倍。宣布“解决”还要求三seed的最高真实过程偏差均为0，且全年预测最大日期等于真实最大日期。局部改善不能替代这些条件。','',
           '预设主比较的逐seed结果：','',
           '| seed | 两臂均有合格轮次 | 峰时改善全部条件 | 最高峰与全年日期均解决 |',
           '|---|---|---|---|']
    for q in decision['results']:
        rows.append(f'|{q["seed"]}|{"是" if q["qualified"] else "否"}|{"是" if q["timing_improved"] else "否"}|{"是" if q["solved"] else "否"}|')
    rows+=['', '同策略对旧D_mse的实用参考与B_boundary对O_order的次要比较完整保留在screening_decision.json，不能用较有利次要方案改写本轮主假设。','',
           '## 高值日检测与污染过程合并','',
           '原事件匹配是±1天候选范围内的一对一匹配。同一预测高值段跨两个真实过程时，可能有真实过程未分配独立预测段；“事件漏报”与“整个过程没有一天被检出”需分别检查。以下是按整体RMSE选轮次的完整三seed均值。','',
           '| 方法 | TP/39高值日 | FN | FP普通日 | 召回率 | 精确率 | F1 | 未匹配但区间有检测 | 跨过程预测段 | 桥接普通日 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        q=ds[ds.arm.eq(arm)&ds.policy.eq('rmse_selected')].iloc[0]
        keys=['TP','FN','FP','recall','precision','F1','unmatched_but_interval_detected','strict_merged_predicted_runs','bridged_ordinary_days']
        rows.append('|'+LABEL[arm]+'|'+'|'.join(fmt(q[k+'_mean'],3 if k in ['recall','precision','F1'] else 2) for k in keys)+'|')
    rows+=['',
           '严格合并定义：同一个预测>75连续段在未经扩展的原始区间内，与至少两个真实>75连续段重叠；桥接普通日计其覆盖的、位于这些真实段之间的真实≤75日。它只用于诊断，不改变原峰时匹配、选轮次或成功判据。','',
           '## 高值系统偏差与上涨、回落误差','',
           '偏差=预测−观测，负值表示整体偏低。上涨/回落依据观测相对前日的真实变化分组；转低日定义为昨日观测>75而当日≤75。这些分组只用于事后描述，不输入推理，也不改变选轮次或成功条件。单位均为μg·m⁻³。','',
           '| 方法 | 高值偏差 | 上涨RMSE | 上涨偏差 | 回落RMSE | 回落偏差 | 转低RMSE | 转低偏差 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        q=summary[summary.arm.eq(arm)&summary.policy.eq('rmse_selected')].iloc[0]
        cols=['bias_high','rmse_high_rise','bias_high_rise','rmse_high_fall','bias_high_fall','rmse_transition_down','bias_transition_down']
        rows.append('|'+LABEL[arm]+'|'+'|'.join(fmt(q[k+'_mean']) for k in cols)+'|')
    q=summary[summary.arm.eq('D_mse')&summary.policy.eq('rmse_selected')].iloc[0]
    rows+=['',f'共同观测分组日数：高值{fmt(q.n_high_mean,0)}天，高值上涨{fmt(q.n_high_rise_mean,0)}天，高值回落{fmt(q.n_high_fall_mean,0)}天，跨阈值转低{fmt(q.n_transition_down_mean,0)}天。空组保留缺失；phase_error_complete_three_seed_summary.csv同时保存三seed均值、SD、完整性与缺失seed。','',
           '## 本轮处理与可检验假设','',
           '- 原46维当天环境、环境日变化和既有PM历史原样保留。新增窗口由环境ENV20(t−6…t)和PM(t−7…t−1)组成21×7；每列PM相对该列环境再滞后一天。环境标准化复用旧训练前缀均值与尺度，PM复用训练y_min/y_span，不在验证期重新拟合尺度。',
           '- 两个主臂都输入42×7：P_pool使用21通道七日均值和标准差，各重复7次；O_order使用真实21通道有序轨迹加相同重复标准差。因此两臂保留相同聚合信息、相同参数量，主要差别是原始变化顺序。相对旧46维模型改善只能说明新增上下文与容量组合有效；相对P_pool改善才支持有序信息有用。',
           '- 分支为42→16、kernel=3、dilation=1的左填充卷积，接16→16、kernel=3、dilation=2卷积，均接ReLU；最后时刻16维通过零初始化无偏置映射加到旧第一隐藏层64维。初始输出严格等于旧模型，全部参数共同训练。两层卷积感受野7日。这是小型适配分支，不是完整作者TCN结构复现。',
           '- 端点只使用截至当天可用的信息；重复到各隐时刻的窗口标准差包含整个已知历史窗，因此不宣称所有中间隐时刻都有严格原时间因果性。当前端点输出仍没有使用任何当前日之后的数值。',
           f'- B_boundary为次要方案，在O_order上增加真实相邻训练日越过75阈值的端点BCE，共{int(support["boundary_pairs"])}对、{int(support["boundary_positions"])}位置；logit=(预测浓度−75)/10，系数0.002。它没有额外阶段分类器，推理不输入真实阶段。此项监督的是污染段阈值边界，不等于直接识别峰顶，也不包装为全新通用损失。',
           '- 三臂均用200轮、1800次Adam更新，真实与辅助点顺序相同；相同初始状态和8961个可训练参数。保留全部9次结果，不根据seed单独改权重，不事后平移预测曲线。','',
           '## 文献依据','',
           '- [Bai、Kolter与Koltun，2018，TCN原论文](https://arxiv.org/abs/1803.01271)及[作者代码](https://github.com/locuslab/TCN/blob/master/TCN/tcn.py)提供因果扩张卷积建模历史序列的依据，不能据此预先保证污染峰顶准时。',
           '- [Zhang等，2021，Computers & Geosciences，ST-CausalConvNet](https://doi.org/10.1016/j.cageo.2021.104869)及[作者仓库](https://github.com/leizhang-geo/ST-CausalConvNet)用多站点小时历史预测下一小时；本项目只有单城日值及当天环境，不能直接移植其性能结论。',
           '- 上一轮DILATE式短窗形状时间与斜率损失未带来稳定峰时改善。本轮优先分开检验输入时序辨识信息，未继续叠加这些已试目标。',
           '- TCN、历史窗口和BCE均为已有工具；保留物化软约束并不自动构成创新。若结果有利，仍需独立消融与新时段检验才能支持方法贡献。','',
           '## 扩充、数据与结论边界','',
           '- 每seed仍复用原109条R1物化/季节/历史软约束GAN辅助点，点损失权重0.10，无新GAN拟合或新生成。合成上下文复制其真实来源的过去，只替换最后位置的20个环境通道为生成端点；过去PM不变。它是条件拼接的独立辅助端点，不是GAN生成的完整连续过程。',
           '- DI与RI代理约束的追溯记录保留。RI=NO₂+MDA8不是化学守恒量，已有配额筛选相关方向局限没有由本轮消除，不能把网络输出改善等同机制正确。',
           '- 训练截止2021-02-21，7天空档；内部验证2021-03-01至2022-02-28，共365天、39个高值日、12个过程。本轮没有读取后续数值或评估外层测试。',
           '- 当天环境需要当天可用，所以这是当天浓度估计；不能写成提前一天预报。提前预报需要另设协议和真正提前可用的环境预报量。没有用未来真实PM、未来环境或真实阶段门控推理，也没有曲线平移。',
           '- 同一个内部验证年份已经多次使用，本轮固定协议不等于盲预注册。结果是探索证据；用户提供的最终CTGAN插补数据，其上游全过程独立性不能由当前试验认证。',
           '- 独立核验通过后才生成本报告。报告仅读取已保存CSV与JSON/文本，不读取原始数据、数组或checkpoint，0次训练、0次参数更新。均值只在三个seed齐全时给出，未合格保留缺失。','',
           '## 图与明细','',
           '- Fig01展示真实观测定义的两个最强过程，各真实峰日±4天，全部seed、全部五方案；Fig02保留12个过程所有偏差与漏报；Fig03比较峰时和浓度误差；Fig04展示完整365天；Fig05展示峰时优先的资格与缺失；Fig06展示召回、普通日误报和过程合并。',
           '- 所有图片提供600dpi PNG与SVG。图中的主比较统一使用整体RMSE选轮次，峰时优先另图展示，避免混用选择规则。',
           '- all_validation_results.csv、all_event_records.csv、all_training_histories.csv保留所有策略；complete_three_seed_summary.csv只计算完整三seed均值；highest_peak_all_policies.csv分别保留事件峰日与全年预测最大日期。',
           '- daily_threshold_detection.csv、true_event_detection_diagnostics.csv和predicted_run_overlap_diagnostics.csv记录逐日与事件合并明细。原合格判据不因诊断结果变化。','']
    (report/'本轮结论.md').write_text('\n'.join(rows),encoding='utf-8')
    status='尚未稳定解决峰值时间偏移' if not decision['lag_solved_all_three'] else '达到本轮内部验证预设的峰时解决判据'
    concise=[f'# {status}','',
             f'新增9次训练，0次新GAN训练。预设主方案为有序上下文，对照为同容量池化上下文。完整三seed、整体RMSE选轮次结果：', '',
             f'池化相对旧46维MSE：整体RMSE {old.rmse_all_mean:.2f}→{a.rmse_all_mean:.2f}，高值RMSE {old.rmse_high_mean:.2f}→{a.rmse_high_mean:.2f}，加权峰时 {old.weighted_timing_cost_mean:.3f}→{a.weighted_timing_cost_mean:.3f}天。这同时改变容量与聚合历史，不能单独归因为环境历史。','',
             '| 指标 | 池化上下文 | 有序上下文 |','|---|---:|---:|']
    for key,title in [('rmse_all','整体RMSE'),('rmse_high','高值RMSE'),('weighted_timing_cost','含漏报惩罚峰时/天'),
                      ('matched_peak_time_mae','已匹配峰时MAE/天'),('n_missed_events','漏报过程/12'),('n_false_predicted_events','误报过程')]:
        concise.append(f'|{title}|{fmt(a[key+"_mean"],3)}|{fmt(b[key+"_mean"],3)}|')
    concise+=['',f'是否三seed都达到预设改善条件：{"是" if decision["timing_improved_all_three"] else "否"}。是否三seed最高真实峰和全年最大预测日期都解决：{"是" if decision["lag_solved_all_three"] else "否"}。', '',
              '当前是使用当天环境的同日估计；内部验证年份已多次使用，未评估外层测试。完整结果和全部失败/未合格条目见本轮结论.md。','']
    (report/'简短结论.md').write_text('\n'.join(concise),encoding='utf-8')


def verify_audit_daily(path,daily):
    checked=csv(path).rename(columns={'n_detectable_but_unmatched':'unmatched_but_interval_detected',
        'n_peak_detected_but_unmatched':'unmatched_but_peak_detected',
        'n_merged_predicted_runs':'strict_merged_predicted_runs','ordinary_bridge_days':'bridged_ordinary_days'})
    keys=['seed','arm','policy'];columns=[c for c in daily if c in checked and c not in keys]
    assert columns,'Independent daily audit must include actual diagnostic columns.'
    if 'D_mse' not in set(checked.arm):
        daily=daily[daily.arm.isin(NEW)]
    left=daily.set_index(keys).sort_index();right=checked.set_index(keys).sort_index()
    assert left.index.equals(right.index),'Daily diagnostic inventories differ.'
    for c in columns:
        if pd.api.types.is_numeric_dtype(left[c]):np.testing.assert_allclose(left[c],right[c],rtol=1e-12,atol=1e-10,equal_nan=True)
        else:pd.testing.assert_series_equal(left[c].astype(str),right[c].astype(str),check_names=False)
    return dict(compared=True,rows=len(left),columns=columns)


def verify_audit_merges(path,predicted):
    checked=csv(path).rename(columns={'strict_true_event_ids':'strict_overlap_true_ids',
        'n_strict_true_events':'strict_overlap_true_count','ordinary_bridge_days':'bridged_ordinary_days'})
    keys=['seed','arm','policy','predicted_event_id']
    cols=['predicted_start','predicted_end','strict_overlap_true_ids','strict_overlap_true_count','bridged_ordinary_days']
    actual=predicted[predicted.merged_strict_true_events].copy()
    left=actual.set_index(keys).sort_index();right=checked.set_index(keys).sort_index()
    assert left.index.equals(right.index),'Independent merged-run inventories differ.'
    for c in cols:
        if c in ['strict_overlap_true_count','bridged_ordinary_days']:
            np.testing.assert_array_equal(left[c].to_numpy(int),right[c].to_numpy(int))
        else:
            np.testing.assert_array_equal(left[c].astype(str),right[c].astype(str))
    return dict(compared=True,rows=len(left),columns=cols)


def main():
    global AUDIT
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=DEFAULT_OUT)
    parser.add_argument('--audit',type=Path,default=AUDIT)
    parser.add_argument('--audit-daily',type=Path,default=None)
    args=parser.parse_args();AUDIT=args.audit.resolve();out=args.out.resolve();report=out/'report'
    assert out==DEFAULT_OUT.resolve(),'Report targets this unique authorized study only.'
    report.mkdir(exist_ok=True)
    track(Path(__file__));track(ROOT/'report_epl_mlp_20261017.py')
    table,events,fits,history,frames,checks,protocol,decision,audit=read_all(out)
    support=js(out/'context_support.json')
    summary=summarize(table,METRICS)
    daily,truth,predicted=detection_diagnostics(table,events,frames)
    daily_check=verify_audit_daily(args.audit_daily or AUDIT.parent/'independent_daily_detection.csv',daily)
    merge_check=verify_audit_merges(AUDIT.parent/'independent_merged_predicted_runs.csv',predicted)
    ds=summarize(daily,['TP','FN','FP','TN','precision','recall','F1','unmatched_true_events',
        'unmatched_but_interval_detected','unmatched_but_peak_detected','strict_merged_predicted_runs','bridged_ordinary_days'])
    counts=epoch_diagnostics(history)
    phasekeys=['n_high','bias_high','n_high_rise','rmse_high_rise','bias_high_rise',
               'n_high_fall','rmse_high_fall','bias_high_fall',
               'n_transition_down','rmse_transition_down','bias_transition_down']
    phasecols=['arm','label','policy','n_available','available_seeds','missing_seeds','complete_three_seeds']
    phasecols+=[k+'_'+suffix for k in phasekeys for suffix in ['mean','sd']]
    peakkeys=['seed','arm','policy','epoch','peak_date','peak_observed','peak_prediction',
              'highest_event_matched','highest_event_predicted_peak_date','highest_event_predicted_peak','highest_event_offset_days',
              'maximum_prediction_date','maximum_prediction','global_peak_date_offset_days']
    peakkeys=[k for k in peakkeys if k in table]
    for name,frame in [('all_validation_results.csv',table),('all_event_records.csv',events),
        ('new9_training_inventory.csv',fits),('all_training_histories.csv',history),
        ('saved_prediction_verification.csv',checks),('complete_three_seed_summary.csv',summary),
        ('phase_error_complete_three_seed_summary.csv',summary[phasecols]),
        ('highest_peak_all_policies.csv',table[peakkeys]),('daily_threshold_detection.csv',daily),
        ('daily_detection_complete_three_seed_summary.csv',ds),('true_event_detection_diagnostics.csv',truth),
        ('predicted_run_overlap_diagnostics.csv',predicted),('all200_epoch_diagnostics.csv',counts),
        ('strict_merged_predicted_runs.csv',predicted[predicted.merged_strict_true_events])]:
        save_table(report,name,frame)
    paths,windows=make_figures(report,table,events,frames,summary,daily,counts,history)
    dump(report/'observed_only_figure_window_selection.json',windows)
    markdown(report,table,summary,decision,daily,ds,counts,windows,support)
    assert all(sha(p)==h for p,h in HASHES.items()),'Report inputs changed.'
    dump(report/'report_input_hashes.json',HASHES)
    products={str(p.resolve()):sha(p) for p in report.rglob('*') if p.is_file() and p.name not in
        ['report_integrity.json','交付核验.json','figure_visual_QA.json']}
    dump(report/'report_integrity.json',dict(verified=True,report_fits=0,report_optimizer_steps=0,
        actual_new_predictor_fits=9,new_GAN_fits=0,reused_control_predictor_fits=6,
        evaluation_rows=len(table),event_rows=len(events),new_training_fits_not_repeated=True,
        numeric_date_cap='2022-02-28',no_outer_evaluation=True,complete_three_seed_means_only=True,
        original_event_matching_unchanged=True,diagnostics_do_not_change_qualification=True,
        timing_improved_all_three=decision['timing_improved_all_three'],lag_solved_all_three=decision['lag_solved_all_three'],
        independent_audit_verified=True,independent_daily_check=daily_check,independent_merge_check=merge_check,
        report_inputs_unchanged=True,input_file_count=len(HASHES),figures=paths,outputs=products))
    print(json.dumps(dict(completed=True,report=str(report),figures=len(paths)//2,
        new_predictor_fits=9,report_fits=0,lag_solved_all_three=decision['lag_solved_all_three']),ensure_ascii=False))


if __name__=='__main__':main()


