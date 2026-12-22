"""Zero-fit report: frozen real-window timing experiment and two cached controls.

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
DEFAULT_OUT = ROOT/'outputs/peak_window_timing_20261018'
OLD = ROOT/'outputs/peak_environment_delta_20261018'
AUDIT = ROOT/'diagnostics/peak_window_timing_review_20261018/audit_receipt.json'
SEEDS = [42, 2026, 3407]
ARMS = ['D_mse', 'D_p01', 'S_slope', 'T_dilate', 'J_joint']
NEW = ['S_slope', 'T_dilate', 'J_joint']
POLICIES = ['rmse_selected', 'timing_selected', 'fixed200']
LABEL = {'D_mse': 'MSE对照', 'D_p01': '邻日排序', 'S_slope': '短窗斜率',
         'T_dilate': '形状与时间', 'J_joint': '斜率＋形状时间'}
SHORT = {'D_mse':'MSE', 'D_p01':'排序', 'S_slope':'斜率', 'T_dilate':'形时', 'J_joint':'联合'}
COLOR = {'D_mse':'#777777', 'D_p01':'#0072B2', 'S_slope':'#009E73',
         'T_dilate':'#8D63A6', 'J_joint':'#D55E00'}
LINE = {'D_mse':'--', 'D_p01':':', 'S_slope':'-.', 'T_dilate':'--', 'J_joint':'-'}
METRICS = ['rmse_all', 'rmse_high', 'rmse_clean', 'rmse_gt150', 'weighted_timing_cost',
           'matched_peak_time_mae', 'n_missed_events', 'n_false_predicted_events',
           'on_time_events', 'event_peak_amplitude_rmse', 'peak_prediction',
           'highest_event_offset_days', 'global_peak_date_offset_days']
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
    assert decision['primary'] == 'J_joint'
    for name in ['source_hashes.json', 'window_support.json', 'pretraining_check.json']:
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
        precision = tp/(tp+fp) if tp+fp else np.nan
        recall = tp/(tp+fn) if tp+fn else np.nan
        f1 = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan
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
    truth = runs(y > 75)
    peaks = [lo+int(np.argmax(y[lo:hi+1])) for lo,hi in truth]
    top = sorted(sorted(peaks,key=lambda i:(-y[i],i))[:2])
    selected = []
    handles = [Line2D([],[],c='black',lw=1.2,marker='o',ms=3,label='观测')]+[
        Line2D([],[],c=COLOR[a],lw=1.15 if a=='J_joint' else .85,ls=LINE[a],label=LABEL[a]) for a in ARMS]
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
                        lw=1.2 if arm=='J_joint' else .85,marker='s' if arm=='J_joint' else None,ms=2.2)
            ax.axvline(date,c='#222222',lw=.65,ls=':')
            ax.axhline(75,c='#999999',lw=.55,ls=':')
            er = events[events.seed.eq(seed)&events.arm.eq('J_joint')&events.policy.eq('rmse_selected')&events.observed_peak_date.eq(str(date.date()))].iloc[0]
            ax.text(.04,.96,f'联合：{offset(er.peak_offset_days)} 天' if boolean(er.matched) else '联合：漏报',
                    transform=ax.transAxes,va='top',fontproperties=design.cjk(7.5))
            ax.set_title(f'({chr(97+r*3+c)}) seed {seed} · {date:%m-%d}',loc='left',fontsize=8)
            ax.set(xlim=window,ylim=(0,190))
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
            ax.plot(f.date,f.predicted_pm25,c=COLOR[arm],ls=LINE[arm],lw=.8 if arm=='J_joint' else .6,label=LABEL[arm])
        ax.axhline(75,c='#999999',lw=.5,ls=':');ax.set_title(f'seed {seed}',loc='left',fontsize=8)
        ax.set_ylabel('μg·m⁻³',fontsize=8);ax.set_ylim(0,195)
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


def markdown(report,table,summary,decision,daily,ds,counts,selected):
    rows=['# 短窗峰时实验（2026-10-18）','',
          '新增9次预测器训练，三个seed全部完成；未重新训练GAN。复用同输入MSE和邻日排序两个对照，原27次训练不重复。', '',
          '**预设主方案：斜率＋形状时间（J_joint）。是否改善、是否解决，按冻结的筛选判据判断。**','',
          f'三个seed均通过改善判据：{"是" if decision["timing_improved_all_three"] else "否"}；三个seed均解决最高峰时间：{"是" if decision["lag_solved_all_three"] else "否"}。本轮不自动替换主方案。','',
          '## 完整三次结果','',
          '均按内部整体RMSE最低轮次选择。峰时MAE只含匹配过程；加权峰时误差对漏报计3天，并按真实峰超出75的幅度加权。漏报和误报均为过程数。','',
          '| 方法 | 整体RMSE | 高值RMSE | 普通日RMSE | 加权峰时/天 | 匹配峰时MAE/天 | 同日/12 | 漏报/12 | 误报 |',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        q=summary[summary.arm.eq(arm)&summary.policy.eq('rmse_selected')].iloc[0]
        keys=['rmse_all','rmse_high','rmse_clean','weighted_timing_cost','matched_peak_time_mae',
              'on_time_events','n_missed_events','n_false_predicted_events']
        rows.append('|'+LABEL[arm]+'|'+'|'.join(fmt(q[k+'_mean']) for k in keys)+'|')
    old=summary[summary.arm.eq('D_mse')&summary.policy.eq('rmse_selected')].iloc[0]
    new=summary[summary.arm.eq('J_joint')&summary.policy.eq('rmse_selected')].iloc[0]
    rows += ['',f'主方案相对同输入MSE：整体RMSE {old.rmse_all_mean:.2f}→{new.rmse_all_mean:.2f}，高值日 {old.rmse_high_mean:.2f}→{new.rmse_high_mean:.2f}，加权峰时误差 {old.weighted_timing_cost_mean:.3f}→{new.weighted_timing_cost_mean:.3f}天；漏报 {old.n_missed_events_mean:.2f}→{new.n_missed_events_mean:.2f}个，误报 {old.n_false_predicted_events_mean:.2f}→{new.n_false_predicted_events_mean:.2f}个。',
             '', '## 最高峰与三个seed','',
             '真实全年最高峰由保存观测确定；正偏差为滞后，负偏差为提前。事件峰日与全年最大预测日期分别列出。','',
             '| seed | 方法 | 轮次 | 真实峰日 | 事件偏差/天 | 真实峰日预测 | 全年最大预测日期 | 全年最大预测 |',
             '|---|---|---:|---|---:|---:|---|---:|']
    for seed in SEEDS:
        for arm in ARMS:
            q=table[table.seed.eq(seed)&table.arm.eq(arm)&table.policy.eq('rmse_selected')].iloc[0]
            rows.append(f'|{seed}|{LABEL[arm]}|{int(q.epoch)}|{q.peak_date}|{offset(q.highest_event_offset_days)}|{fmt(q.peak_prediction)}|{q.maximum_prediction_date}|{fmt(q.maximum_prediction)}|')
    rows += ['', '## 按峰时优先选择','',
             '先检查整体RMSE≤旧无扩充模型1.10倍、普通日RMSE≤1.05倍、漏报不增加、误报最多增加1个；通过后按加权峰时、同日比例、误报、峰值幅度误差、整体误差和最早轮次依次选择。没有合格轮次就保留缺失，缺少任一seed的组合不计算三次均值。','',
             '| seed | 方法 | 合格轮次 | 加权峰时/天 | 漏报 | 误报 | 最高峰偏差/天 |',
             '|---|---|---:|---:|---:|---:|---:|']
    for seed in SEEDS:
        for arm in ARMS:
            q=table[table.seed.eq(seed)&table.arm.eq(arm)&table.policy.eq('timing_selected')]
            if q.empty:rows.append(f'|{seed}|{LABEL[arm]}|无|—|—|—|—|')
            else:
                q=q.iloc[0]
                rows.append(f'|{seed}|{LABEL[arm]}|{int(q.epoch)}|{fmt(q.weighted_timing_cost,3)}|{int(q.n_missed_events)}|{int(q.n_false_predicted_events)}|{offset(q.highest_event_offset_days)}|')
    aligned=table[table.arm.eq('T_dilate')&table.policy.eq('timing_selected')&table.highest_event_offset_days.eq(0)]
    if len(aligned):
        rows += ['', '形状时间方案的次要结果（不作为成功宣告）：']
        for q in aligned.itertuples(index=False):
            control=table[table.seed.eq(q.seed)&table.arm.eq('D_mse')&table.policy.eq('timing_selected')].iloc[0]
            rows += [f'- seed {int(q.seed)}第{int(q.epoch)}轮，最高污染过程内的预测峰日与{q.peak_date}同日；但全年最大预测在{q.maximum_prediction_date}，真实峰日预测仅{q.peak_prediction:.2f} μg·m⁻³。整体RMSE为{q.rmse_all:.2f}（同seed MSE峰时对照{control.rmse_all:.2f}），漏报{int(q.n_missed_events)}个（对照{int(control.n_missed_events)}个）。局部峰日对齐不等于全年最高峰预测成功。']
    rows += ['', '## 漏报需要分开检查','',
             '原事件指标是一对一匹配。一个长预测污染段跨越多个真实过程时，其中真实过程可能未分配到独立预测段，形成事件漏报；它不一定代表该过程内所有日预测都≤75。新增逐日混淆矩阵、未匹配过程内部检测及严格重叠合并诊断，原事件指标与合格判据保持不变。','',
             '| 方法 | TP/39高值日 | FN | FP普通日 | 召回率 | 精确率 | F1 | 未匹配但区间有检测 | 跨过程预测段 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        q=ds[ds.arm.eq(arm)&ds.policy.eq('rmse_selected')].iloc[0]
        keys=['TP','FN','FP','recall','precision','F1','unmatched_but_interval_detected','strict_merged_predicted_runs']
        rows.append('|'+LABEL[arm]+'|'+'|'.join(fmt(q[k+'_mean'],3 if k in ['recall','precision','F1'] else 2) for k in keys)+'|')
    rows += ['', '严格合并定义：同一个预测>75连续段与至少两个真实>75连续段在原始区间内重叠，不扩展±1天。桥接普通日只计被该预测段覆盖、位于首个真实段结束与最后真实段开始之间的真实≤75日；详表保留真实过程ID、跨度与日期。',
             '', '本轮联合方案的高值日召回率提高，却出现更多跨真实过程的预测段；它更容易维持较宽的高值区间，不能据此说明峰顶转折识别变准。在固定当前输入下，这组短窗损失没有带来稳定改善，继续叠加损失权重的依据不足。下一项应独立检验真实历史环境序列对转折的辨识信息，并保留过程边界与峰日评价，暂不扩大GAN样本量。',
             '', '## 方法与文献','',
             '- 保留46维输入、正输出MLP、初始状态、Adam、200轮、真实与合成批次顺序。三方案分别增加短窗斜率、DILATE式形状时间、两者组合；新损失系数在训练前固定，不按seed调整。',
             '- 从训练期129个真实>75过程中取首个最高日±2天，共129个5日窗、645个位置、583个不同日期。只在真实连续训练窗上计算时间目标，GAN独立扩充行不拼成时间窗。',
             '- 斜率项比较相邻预测输出和真实值的变化，区别于把回归头改成单日差分目标。形状时间项采用5×5的全部321条单调匹配路径，平方距离、gamma=0.01、形状/5，时间代价按5²归一化；两项等权。',
             '- 参考[Le Guen与Thome，NeurIPS 2019，DILATE原论文](https://thome.isir.upmc.fr/papers/DILATE_neurips19.pdf)及[作者代码](https://github.com/vincent-leguen/DILATE/blob/master/loss/dilate_loss.py)。本轮采用短窗精确路径期望并显式平均，区别于作者实现的批次求和；属于工程适配，不是原多步预报设置复现，不宣称已有方法本身的创新。',
             '- 另核对[CosDir预印本及作者代码](https://github.com/seunghan96/cosdir)的变化向量方向思路，本轮没有实现CosDir。原文多步预测损失不能直接按长度1标量余弦移植。',
             '', '## 数据和结论边界','',
             '- 训练截止2021-02-21，7天空档；内部验证2021-03-01至2022-02-28，共365天、39个高值日、12个过程。未读取后续数值、未评估外层测试。',
             '- 输入为当天环境、当天相对昨日的环境变化和截至昨日PM历史。各日独立输出，不使用未来真实值/环境，不做曲线平移。这是有当天环境的浓度估计，不能直接称提前一天预报。',
             '- 物化、季节及历史软约束GAN的既有R1修正池原样复用，每seed109条，权重0.10。RI=NO₂+MDA8只是代理，不能称化学守恒；既有池的配额筛选相关方向局限仍保留。',
             '- 内部验证年份已多次使用。本轮即使改善，也只是探索性证据，不能代替独立时段检验；最终数据CTGAN插补的原始独立性尚未证实。',
             '- 独立核验通过后才生成本报告；报告仅读取保存的预测、历史与元数据，0次拟合、0次参数更新。全部合格与未合格结果均保留。',
             '- 9次训练、结果及完成状态均已写盘后，末尾状态日志因重复time字段报错；新脚本仅补记logging_resolution.json，未改冻结训练代码、未重训，结果已通过独立核验。',
             '', '## 图与原始结果','',
             '- Fig01：按真实过程峰值选最大的两个过程，各±4天，全部三个seed和五方案；Fig02：全部12过程偏差；Fig03：时间与浓度指标；Fig04：完整365天；Fig05：资格与缺失；Fig06：逐日检测和过程合并。PNG为600dpi，另存SVG。',
             '- all_validation_results.csv、all_event_records.csv、all_training_histories.csv保留所有选择策略；complete_three_seed_summary.csv只对完整三seed计算均值。',
             '- daily_threshold_detection.csv、true_event_detection_diagnostics.csv、predicted_run_overlap_diagnostics.csv、strict_merged_predicted_runs.csv保留逐日及合并诊断。', '']
    (report/'本轮结论.md').write_text('\n'.join(rows),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=DEFAULT_OUT)
    args=parser.parse_args();out=args.out.resolve();report=out/'report'
    assert out == DEFAULT_OUT.resolve(), 'This frozen report targets the unique authorized run.'
    report.mkdir(exist_ok=True)
    track(Path(__file__));track(ROOT/'report_epl_mlp_20261017.py')
    table,events,fits,history,frames,checks,protocol,decision,audit=read_all(out)
    resolution=js(out/'logging_resolution.json')
    assert resolution['completion_artifacts_intact'] and resolution['recovery_fits']==0
    summary=summarize(table,METRICS)
    daily,true_diagnostics,pred_diagnostics=detection_diagnostics(table,events,frames)
    ds=summarize(daily,['TP','FN','FP','TN','precision','recall','F1','unmatched_true_events',
                       'unmatched_but_interval_detected','unmatched_but_peak_detected',
                       'strict_merged_predicted_runs','bridged_ordinary_days'])
    counts=epoch_diagnostics(history)
    outputs=[('all_validation_results.csv',table),('all_event_records.csv',events),
             ('new9_training_inventory.csv',fits),('all_training_histories.csv',history),
             ('saved_prediction_verification.csv',checks),('complete_three_seed_summary.csv',summary),
             ('daily_threshold_detection.csv',daily),('daily_detection_complete_three_seed_summary.csv',ds),
             ('true_event_detection_diagnostics.csv',true_diagnostics),('predicted_run_overlap_diagnostics.csv',pred_diagnostics),
             ('strict_merged_predicted_runs.csv',pred_diagnostics[pred_diagnostics.merged_strict_true_events]),
             ('all200_epoch_diagnostics.csv',counts)]
    for name,frame in outputs:save_table(report,name,frame)
    paths,windows=make_figures(report,table,events,frames,summary,daily,counts,history)
    dump(report/'observed_only_figure_window_selection.json',windows)
    markdown(report,table,summary,decision,daily,ds,counts,windows)
    assert all(sha(p)==h for p,h in HASHES.items()),'Report inputs changed.'
    dump(report/'report_input_hashes.json',HASHES)
    products={str(p.resolve()):sha(p) for p in report.rglob('*') if p.is_file() and p.name not in ['report_integrity.json','交付核验.json']}
    dump(report/'report_integrity.json',dict(verified=True,report_fits=0,report_optimizer_steps=0,
        actual_new_predictor_fits=9,new_GAN_fits=0,reused_control_predictor_fits=6,
        evaluation_rows=len(table),event_rows=len(events),new_training_fits_not_repeated=True,
        numeric_date_cap='2022-02-28',no_outer_evaluation=True,complete_three_seed_means_only=True,
        original_event_matching_unchanged=True,diagnostics_do_not_change_qualification=True,
        timing_improved_all_three=decision['timing_improved_all_three'],lag_solved_all_three=decision['lag_solved_all_three'],
        independent_audit_verified=True,report_inputs_unchanged=True,input_file_count=len(HASHES),
        figures=paths,outputs=products))
    print(json.dumps(dict(completed=True,report=str(report),figures=len(paths)//2,
        new_predictor_fits=9,report_fits=0,lag_solved_all_three=decision['lag_solved_all_three']),ensure_ascii=False))


if __name__=='__main__':
    main()
