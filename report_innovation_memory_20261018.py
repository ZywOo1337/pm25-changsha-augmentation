"""Zero-fit report: frozen innovation-memory experiment, cause diagnostics, and four cached controls.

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
DEFAULT_OUT = ROOT/'outputs/innovation_memory_20261018'
OLD = ROOT/'outputs/peak_environment_delta_20261018'
AUDIT = ROOT/'diagnostics/innovation_memory_review_20261018/audit_receipt.json'
SEEDS = [42, 2026, 3407]
ARMS = ['D_mse','D_p01','P_pool','O_order','L_level','R_delta','J_joint']
CACHED = ['D_mse','D_p01','P_pool','O_order']
NEW = ['L_level','R_delta','J_joint']
CURVES = ['P_pool','L_level','R_delta','J_joint']
POLICIES = ['rmse_selected','timing_selected','fixed200']
LABEL = {'D_mse':'旧MSE','D_p01':'邻日排序','P_pool':'池化上下文','O_order':'有序上下文',
         'L_level':'水平记忆隔离','R_delta':'变化记忆隔离','J_joint':'变化记忆联合'}
SHORT = {'D_mse':'MSE','D_p01':'排序','P_pool':'池化','O_order':'有序','L_level':'水平','R_delta':'变化','J_joint':'联合'}
COLOR = {'D_mse':'#777777','D_p01':'#0072B2','P_pool':'#009E73','O_order':'#B89C62',
         'L_level':'#8D63A6','R_delta':'#D55E00','J_joint':'#CC6677'}
LINE = {'D_mse':'--','D_p01':':','P_pool':'-.','O_order':':','L_level':'--','R_delta':'-','J_joint':'-.'}
SEQUENCE_OLD=ROOT/'outputs/sequence_context_20261018'
CAUSE=ROOT/'diagnostics/lag_root_cause_20261018'
CAUSE_INPUTS = ['date_alignment_audit.md','date_alignment_audit.json','history_dependence_诊断说明.md',
    'history_dependence_receipt.json','history_dependence_complete_three_seed_means.csv',
    'history_dependence_highest_peak_transitions.csv','文献对照.md','author_sources.json',
    'training_change_support.json','peak_environment_context.json',
    'anomaly_context.json','anomaly_context.md','anomaly_context_peak12.csv']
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
    assert decision['primary'] == 'R_delta'
    for name in ['source_hashes.json', 'initialization_check.json', 'pretraining_check.json']:
        js(out/name)
    controls = csv(out/'cached_controls.csv')
    assert set(controls.arm) == set(CACHED)
    new = csv(out/'validation_metrics.csv')
    assert set(new.arm) == set(NEW)
    table = pd.concat([controls, new], ignore_index=True)
    assert not table.duplicated(['seed','arm','policy']).any()
    table['reused'] = table.arm.isin(CACHED)
    old_events = csv(OLD/'event_metrics.csv')
    old_events = old_events[old_events.arm.isin(['D_mse','D_p01'])].copy()
    seq_events=csv(SEQUENCE_OLD/'event_metrics.csv')
    seq_events=seq_events[seq_events.arm.isin(['P_pool','O_order'])].copy()
    events = pd.concat([old_events,seq_events,csv(out/'event_metrics.csv')],ignore_index=True)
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
        source=OLD if arm.startswith('D_') else SEQUENCE_OLD if arm in ['P_pool','O_order'] else out
        for seed in SEEDS:
            h = csv(source/f'predictor/seed_{seed}/arm_{arm}/training_history.csv')
            assert h.epoch.tolist() == list(range(1,201))
            h['seed'], h['arm'], h['reused'] = seed,arm,arm in CACHED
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
        rows.append(dict(seed=int(seed),arm=arm,reused=arm in CACHED,epochs=200,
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
        scope='All365days;allthree seeds;allseven methods;rmse_selected;displayonly',
        event_window_selection_uses_observations_only=True))
    truth = runs(y > 75)
    peaks = [lo+int(np.argmax(y[lo:hi+1])) for lo,hi in truth]
    top = sorted(sorted(peaks,key=lambda i:(-y[i],i))[:2])
    selected = []
    handles = [Line2D([],[],c='black',lw=1.2,marker='o',ms=3,label='观测')]+[
        Line2D([],[],c=COLOR[a],lw=1.15 if a=='R_delta' else .85,ls=LINE[a],label=LABEL[a]) for a in CURVES]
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
            for arm in CURVES:
                f = frames[seed,arm,'rmse_selected'];q=f.loc[mask]
                ax.plot(q.date,q.predicted_pm25,c=COLOR[arm],ls=LINE[arm],
                        lw=1.2 if arm=='R_delta' else .85,marker='s' if arm=='R_delta' else None,ms=2.2)
            ax.axvline(date,c='#222222',lw=.65,ls=':')
            ax.axhline(75,c='#999999',lw=.55,ls=':')
            er = events[events.seed.eq(seed)&events.arm.eq('R_delta')&events.policy.eq('rmse_selected')&events.observed_peak_date.eq(str(date.date()))].iloc[0]
            ax.text(.04,.96,f'变化隔离：{offset(er.peak_offset_days)} 天' if boolean(er.matched) else '变化隔离：漏报',
                    transform=ax.transAxes,va='top',fontproperties=design.cjk(7.5))
            ax.set_title(f'({chr(97+r*3+c)}) seed {seed} · {date:%m-%d}',loc='left',fontsize=8)
            ax.set(xlim=window,ylim=(0,shared_ymax))
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
            ax.set_xlabel(f'{date.year}年',fontproperties=design.cjk(7.5))
            if c==0:ax.set_ylabel('PM₂.₅ / (μg·m⁻³)',fontproperties=design.cjk(8))
    fig.legend(handles=handles,ncol=3,loc='lower center',bbox_to_anchor=(.52,.005),prop=design.cjk(7.5),handlelength=2.8,columnspacing=1.8)
    fig.text(.52,.09,'按整体RMSE选轮次；展示池化和三个新臂；竖线是真实峰日，水平线为75 μg·m⁻³。',
             ha='center',fontproperties=design.cjk(6.8))
    paths += design.save_figure(fig,folder,'Fig01_两个最强过程_全部种子与方案')

    fig,axs = plt.subplots(1,3,figsize=(8.5,3.35))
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
        ax.set_yticks(range(len(ARMS)),[SHORT[a] for a in ARMS],fontproperties=design.cjk(7))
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
        ax.set_xticks(range(len(ARMS)),[SHORT[a] for a in ARMS],fontproperties=design.cjk(7))
        ax.set_xlim(-.5,len(ARMS)-.5);ax.set_title(f'({letter}) {title}',loc='left',fontproperties=design.cjk(7.5))
    fig.text(.53,.025,'圆点：全部三个seed；横线：三个seed均值。选择规则固定为内部整体RMSE最低轮次。',ha='center',fontproperties=design.cjk(7.2))
    paths += design.save_figure(fig,folder,'Fig03_峰时与浓度误差_完整三次结果')

    fig,axs=plt.subplots(3,1,figsize=(8.5,5.5),sharex=True,sharey=True)
    fig.subplots_adjust(left=.075,right=.985,bottom=.10,top=.89,hspace=.28)
    for ax,seed in zip(axs,SEEDS):
        design.axes_style(ax)
        ax.plot(reference.date,reference.observed_pm25,c='#202020',lw=.85,label='观测',zorder=5)
        for arm in CURVES:
            f=frames[seed,arm,'rmse_selected']
            ax.plot(f.date,f.predicted_pm25,c=COLOR[arm],ls=LINE[arm],lw=.8 if arm=='R_delta' else .6,label=LABEL[arm])
        ax.axhline(75,c='#999999',lw=.5,ls=':');ax.set_title(f'seed {seed}',loc='left',fontsize=8)
        ax.set_ylabel('μg·m⁻³',fontsize=8);ax.set_ylim(0,shared_ymax)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    axs[-1].set_xlim(reference.date.min(),reference.date.max())
    fig.legend(handles=handles,ncol=3,loc='upper center',bbox_to_anchor=(.53,1),prop=design.cjk(7.3),handlelength=2.8)
    paths += design.save_figure(fig,folder,'Fig04_完整365天_真实值与预测值')

    paths += cause_figure(report,folder)

    fig,axs=plt.subplots(1,3,figsize=(8.5,2.9))
    fig.subplots_adjust(left=.075,right=.985,bottom=.22,top=.88,wspace=.38)
    for ax,key,title in zip(axs,['recall','FP','strict_merged_predicted_runs'],
                           ['高值日召回率','误报普通日 / 天','跨多个真实过程的预测段 / 个']):
        design.axes_style(ax)
        for i,arm in enumerate(ARMS):
            g=daily[daily.arm.eq(arm)&daily.policy.eq('rmse_selected')].set_index('seed').loc[SEEDS]
            ax.scatter(i+np.array([-.13,0,.13]),g[key],c=COLOR[arm],s=16,alpha=.7)
            ax.plot([i-.2,i+.2],[g[key].mean()]*2,c=COLOR[arm],lw=1.6)
        ax.set_xticks(range(len(ARMS)),[SHORT[a] for a in ARMS],fontproperties=design.cjk(7));ax.set_xlim(-.5,len(ARMS)-.5)
        ax.set_title(title,loc='left',fontproperties=design.cjk(7.5))
        if key=='recall':ax.set_ylim(0,1.03)
    fig.text(.53,.045,'逐日检测与严格区间重叠仅作诊断；原一对一事件匹配和合格判据保持不变。',ha='center',fontproperties=design.cjk(7.2))
    paths += design.save_figure(fig,folder,'Fig06_逐日检测与过程合并诊断')
    return paths,selected


def cause_figure(report,folder):
    witness=csv(CAUSE/'history_dependence_highest_peak_transitions.csv')
    witness=witness[witness.transition.eq('peak_to_next')].copy()
    assert len(witness)==9 and set(witness.arm)=={'D_mse','P_pool','O_order'}
    assert set(witness.peak_date)=={'2021-12-08'}
    save_table(report,'frozen_model_highest_peak_transition_diagnostic.csv',witness)
    fig,axs=plt.subplots(1,3,figsize=(8.5,3.6),sharey=True)
    fig.subplots_adjust(left=.085,right=.985,bottom=.31,top=.88,wspace=.20)
    components=[('PM_history_contribution','PM历史','#D55E00'),
                ('current_ENV_contribution','当天环境','#0072B2'),
                ('past_ENV_contribution','过去环境','#009E73')]
    limit=max(abs(witness[['PM_history_contribution','current_ENV_contribution','past_ENV_contribution',
                          'predicted_change','observed_change']].to_numpy(float)).max()*1.3,20.)
    for ax,seed in zip(axs,SEEDS):
        design.axes_style(ax)
        q=witness[witness.seed.eq(seed)].set_index('arm').loc[['D_mse','P_pool','O_order']]
        pos=np.zeros(3);neg=np.zeros(3)
        for key,label,color in components:
            vals=q[key].to_numpy(float);bottom=np.where(vals>=0,pos,neg)
            ax.bar(np.arange(3),vals,bottom=bottom,width=.55,color=color,alpha=.80,label=label)
            pos+=np.maximum(vals,0);neg+=np.minimum(vals,0)
        ax.scatter(np.arange(3),q.predicted_change,c='#202020',marker='D',s=18,zorder=5)
        ax.axhline(float(q.observed_change.iloc[0]),c='#202020',ls='--',lw=.85)
        ax.axhline(0,c='#777777',lw=.5)
        ax.set_xticks(range(3),['旧MSE','池化','有序'],fontproperties=design.cjk(7))
        ax.set_title(f'seed {seed}',loc='left',fontsize=8)
        ax.set_ylim(-limit,limit)
        if seed==SEEDS[0]:ax.set_ylabel('峰日→次日的预测变化 / (μg·m⁻³)',fontproperties=design.cjk(7.5))
    handles=[Patch(color=c,alpha=.8,label=label) for _,label,c in components]
    handles+=[Line2D([],[],c='#202020',marker='D',lw=0,ms=4,label='模型总变化'),
              Line2D([],[],c='#202020',ls='--',lw=.85,label='真实变化：−11.50')]
    fig.legend(handles=handles,ncol=3,loc='lower center',bbox_to_anchor=(.53,.08),prop=design.cjk(7),handlelength=2.4)
    fig.text(.53,.018,'2021-12-08→12-09；冻结旧模型的原生输入路径归因，解释模型响应，不能解释物理因果。',
             ha='center',fontproperties=design.cjk(6.8))
    return design.save_figure(fig,folder,'Fig05_峰后为何仍上涨_冻结模型路径诊断')


def read_cause(report):
    for name in CAUSE_INPUTS:track(CAUSE/name)
    alignment=js(CAUSE/'date_alignment_audit.json');dependence=js(CAUSE/'history_dependence_receipt.json')
    assert alignment['verified'] and dependence['passed']
    assert alignment['new_fits']==0 and dependence['new_model_fits']==0
    assert alignment['numerical_cap']=='2022-02-28' and dependence['numeric_cap']=='2022-02-28'
    for original,dest in [('date_alignment_audit.md','日期与索引核验.md'),
                         ('history_dependence_诊断说明.md','冻结模型依赖诊断.md'),('文献对照.md','文献对照.md')]:
        (report/dest).write_text(track(CAUSE/original).read_text(encoding='utf-8-sig'),encoding='utf-8')
    means=csv(CAUSE/'history_dependence_complete_three_seed_means.csv')
    save_table(report,'frozen_model_history_dependence_complete_three_seed_means.csv',means)
    training=js(CAUSE/'training_change_support.json');peakenv=js(CAUSE/'peak_environment_context.json')
    assert training['last_training_date']=='2021-02-21' and training['training_rows']==2178
    assert all(pd.Timestamp(r['date'])<=pd.Timestamp('2022-02-28') for r in peakenv['rows'])
    dump(report/'training_change_support.json',training);dump(report/'peak_environment_context.json',peakenv)
    anomaly=js(CAUSE/'anomaly_context.json')
    assert anomaly['passed'] and anomaly['raw_numeric_end']=='2022-02-28' and anomaly['new_model_fits']==0
    dump(report/'anomaly_context.json',anomaly)
    save_table(report,'anomaly_context_peak12.csv',csv(CAUSE/'anomaly_context_peak12.csv'))
    (report/'anomaly_context.md').write_text(track(CAUSE/'anomaly_context.md').read_text(encoding='utf-8-sig'),encoding='utf-8')
    return alignment,dependence,means


def read_repair_dependence(report):
    receipt=js(CAUSE/'repair_dependence_receipt.json')
    assert receipt['passed'] and receipt['new_model_fits']==0 and receipt['optimizer_steps']==0
    assert receipt['numeric_cap']=='2022-02-28' and receipt['derivative_detach_memory'] is False
    assert receipt['all_training_modes_forward_identical'] and receipt['training_stop_gradient_not_treated_as_independence']
    for p in CAUSE.glob('repair_dependence_*'):
        if p.suffix=='.csv':save_table(report,p.name,csv(p))
        elif p.suffix=='.json':dump(report/p.name,js(p))
        elif p.suffix=='.md':(report/p.name).write_text(track(p).read_text(encoding='utf-8-sig'),encoding='utf-8')
    means=csv(CAUSE/'repair_dependence_complete_three_seed_means.csv')
    highest=csv(CAUSE/'repair_dependence_highest_peak_transitions.csv')
    return receipt,means,highest


def markdown(report,table,summary,decision,ds,support,cause_means,repair_means,repair_highest):
    change_support=js(CAUSE/'training_change_support.json')
    peakcontext=pd.DataFrame(js(CAUSE/'peak_environment_context.json')['rows'])
    truepeak=pd.Timestamp(table.peak_date.iloc[0]);dates=[str((truepeak+pd.Timedelta(days=i)).date()) for i in [-1,0,1]]
    context=peakcontext.set_index('date').loc[dates]
    support_text=(f'训练2178个端点中，>75日有{change_support["high_gt75"]}个'
        f'（{100*change_support["high_gt75"]/2178:.2f}%）；日增幅≥69.1只有{change_support["rise_ge69_1"]}个'
        f'（{100*change_support["rise_ge69_1"]/2178:.2f}%），绝对日变化≤10有{change_support["absolute_change_le10"]}个。'
        '这表明陡升状态支持较少，但数量本身不能证明MSE忽视这些天，平方误差也会放大大残差。')
    selected_summary=summary[summary.policy.eq('rmse_selected')].set_index('arm')
    primary_summary=selected_summary.loc['R_delta'];practical_summary=selected_summary.loc['P_pool']
    pcoef=repair_means[repair_means.arm.eq('P_pool')&repair_means.group.eq('all')].iloc[0].mean_d_prediction_d_native_PM_lag1
    rcoef=repair_means[repair_means.arm.eq('R_delta')&repair_means.group.eq('all')].iloc[0].mean_d_prediction_d_native_PM_lag1
    rnext=repair_highest[repair_highest.arm.eq('R_delta')&repair_highest.transition.eq('peak_to_next')].sort_values('seed')
    remaining_rises='、'.join(fmt(q) for q in rnext.predicted_change)
    status=('本轮主修复达到预设内部判据，但仍需独立时段检验。' if decision['lag_solved_all_three'] else
            '本轮主修复未解决峰时问题，不采用；保留旧池化方案作为当前参考。')
    rows=['# 峰值滞后：原因核验、文献对照与记忆结构修复（2026-10-18）','',
          '本轮先检查日期与模型响应，再训练9个新预测器检验一个结构假设；0次新GAN训练，没有移动预测日期。模型训练和评价输入严格截至2022-02-28，没有外层评价。','',
          '**'+status+'**','',
          '## 目前为什么还晚一天','',
          '**当前代码的一天日期错位已经排除。原池化模型在峰前增幅不足、峰后被历史高PM向上拉；新修复确实降低了这种依赖，却没有修好峰值。这说明“只去掉历史复制即可解决”没有得到支持，不能把滞后归为单一原因。**','',
          '日期核验逐行检查原Excel前缀、CSV、标签、lag1、环境差分、上下文及15份冻结预测。51140个数值单元格及2557日日期匹配，没有发现当前标签、绘图或导出统一错一天。日值表不能证明上游PM与环境是否采用同一UTC/北京时间日界，也不能认证最终CTGAN插补独立性。','',
          '并非所有过程都晚一天。五个旧方案×三个seed×12个过程的180条局部三日峰比较中，同日85条、晚一天68条、提前一天27条；局部窗口强制取最大也不等于已形成峰顶。因此保留原事件匹配，不能为了看起来对齐而另换指标。','',
          '最高真实峰后一天观测下降11.50 μg·m⁻³，冻结池化模型的三个seed却继续上升12.96、30.16、16.60。路径积分归因中，PM历史正贡献分别34.49、46.25、37.54，环境负贡献没有完全抵消。图5展示这种响应失衡。','',
           support_text,'',
           '同时存在输入信息与简单瞬时物化代理的限制，不能全归于“复制昨日”。最高峰前后实际输入如下：','',
           '| 日期 | PM₂.₅ | DI | BLH | WS | NO₂ |','|---|---:|---:|---:|---:|---:|']
    for date,q in context.iterrows():
        rows.append(f'|{date}|{fmt(q.PM25)}|{fmt(q.DI)}|{fmt(q.BLH)}|{fmt(q.WS)}|{fmt(q.NO2)}|')
    rows+=['',
           '真实峰日DI反而升高、NO₂下降；次日DI大幅降低、NO₂上升，而PM已经回落。只用“DI越低越积累”的瞬时方向，不能保证识别这次峰日。可能涉及排放、输送、垂直混合、日平均聚合或资料时效，本轮未判定具体原因；这不是证明物化规律违反或日期错了，也不等于模型全部环境贡献都为正。','',
           '日尺度偏差1天表示峰日差了一个日样本，不证明整段物理过程统一晚24小时。最高峰后两日观测仍为156.6、154.0，连续高平台使argmax对相邻日误差较敏感；本轮不据此放宽零日峰时判据，峰日低估和高值RMSE仍需同时改善。','',
           '附带的anomaly_score没有找到生成算法、方向定义或逐单元格插补标记；12个真实峰的数值都处于训练经验分布5%–95%内。它没有作为新特征或删样依据，不能解释为“假峰”或已确认插补峰。附加检查曾意外显示既有source_audit元数据中的一个2024年RH示例，未加载后续原始数据行，未用于训练、评价、选轮或协议调整；分数分析本身只读前2557行。详见anomaly_context.md/json。','',
          '完整高值上涨阶段也存在增幅压缩：','',
          '| 冻结方案 | 真实平均增量 | 模型平均增量 | 全年RMSE | 持久性RMSE |','|---|---:|---:|---:|---:|']
    for arm in ['D_mse','P_pool','O_order']:
        rise=cause_means[cause_means.arm.eq(arm)&cause_means.group.eq('high_rising')]
        allq=cause_means[cause_means.arm.eq(arm)&cause_means.group.eq('all')].iloc[0]
        if rise.empty:raise ValueError('Expected frozen high-rise diagnostic missing.')
        q=rise.iloc[0]
        rows.append(f'|{LABEL[arm]}|{fmt(q.observed_mean_increment)}|{fmt(q.predicted_mean_increment)}|{fmt(allq.model_RMSE)}|{fmt(allq.persistence_RMSE)}|')
    rows+=['',
           '增量统一为当天值减同一天的真实昨日PM。模型全年已经优于持久性基线，不能写成完全照抄昨日；但在尖峰与转折，历史状态对模型的影响仍可能过强。归因依赖模型、路径和输入分组，路径可能离开真实数据分布，不能等同大气污染成因。MSE的条件均值会在不可辨识的两种状态间折中，这与压峰相容，但不能证明MSE必然造成固定一天偏移。','',
           '## 别人遇到的类似问题及差别','',
           '| 原始案例 | 如何处理 | 与当前实验的关键差别 |','|---|---|---|',
           '| [MST-Net，Remote Sensing 2026](https://doi.org/10.3390/rs18091301) | 小时PM₂.₅的T+6小时过程显示LSTM相位滞后；增加激光雷达及探空垂直结构 | 它有额外的快速物理状态信息。资料年龄编码并非把曲线左移；我们的日BLH与多层风不等于气溶胶/温度剖面 |',
           '| [KbBcM，ESWA 2024](https://doi.org/10.1016/j.eswa.2024.124508) | 日城市用水预测把滞后与普通RMSE分开评价，结合注意力与掩码马尔可夫校正 | 本次只核对出版方摘要与节选，完整后校正输入时效与作者代码未确认；不能使用未知的当日真实误差照搬 |',
           '| [Copycat，ECCV 2022](https://arxiv.org/abs/2207.09705) | 当前观测回归绝对动作，历史记忆单独学动作变化，停止梯度后融合 | 作者detach与两路损失代码已核对；是驾驶/机器人，不是污染领域。过去PM本有物理意义，不满足自动迁移其因果保证的条件 |','',
           'Copycat论文的直接“上一动作＋残差”控制器消融失败，所以可借鉴的是记忆学习职责和梯度路径分离。当前修复也保留绝对浓度头，区别于已经失败的直接差分回归。详细来源、代码位置与核对限制见文献对照.md。','',
           '## 本轮修复具体检验什么','',
           '原环境与PM信息继续保留，但切断过去PM直通最终绝对浓度头的入口。最终头直接输入当前20环境及20环境差分，原46维标准化数组的PM列20:26置0；过去PM通过42×7环境/浓度上下文的16维记忆保留。模型最终输出当天非负绝对浓度，推理没有用当日真值，也不采用昨日浓度加预测差分的公式。','',
           '| 新方案 | 记忆监督目标 | 绝对浓度主损失能否更新记忆编码器 | 角色 |','|---|---|---|---|',
           '| L_level | 当天真实浓度的归一化水平 | 不能，停止梯度 | 同容量主对照 |',
           '| R_delta | 当天真实PM减昨日真实PM，再除以训练y_span | 不能，停止梯度 | 预设主方案 |',
           '| J_joint | 与R_delta相同 | 可以 | 梯度路径消融 |','',
           '三臂均8978个参数，复用相同旧初始化并加入相同新记忆头；初始函数等于旧模型在PM掩码输入上的函数，不等于旧完整46维输出。真实与GAN点损失顺序一致，200轮、1800次Adam更新。记忆MSE系数1，只监督真实批次；水平和增量目标方差不同，不能称完全相同的任务难度或归一化梯度强度，没有根据结果再缩放。',
           f'训练记忆目标的归一化标准差：水平{support["targets"]["level"]["std"]:.4f}，增量{support["targets"]["delta"]["std"]:.4f}。二者监督含义不同，独立记忆任务误差只作诊断，不按其大小评选两种目标或轮次。','',
           '原109条/seed物化、季节及历史软约束GAN端点仍以0.10权重进入绝对点损失；0次新GAN训练。合成端点拼接真实来源过去，不视为生成的连续轨迹，不用于合成增量记忆监督。RI=NO₂+MDA8仍是代理，不能称化学守恒。','',
           '停止梯度只隔离训练优化路径；推理的前向数值仍依赖历史。不能用detach造成的自动微分零梯度证明模型已不依赖历史，也不从数学上保证记忆中完全没有浓度水平信息。即使修复有效，也不能说已证明过去PM是伪相关；缺少排放、输送和垂直结构的信息上限仍存在。','',
           '## 修复后前向函数是否仍依赖历史','',
           '下表使用冻结RMSE选轮次的前向函数，一律用detach_memory=False计算输入敏感性；已经核对其预测与训练模式逐比特相同，并用同一历史PM在各派生通道中的共同扰动做有限差分。它量化前向依赖，不把停止训练梯度误当不依赖。','',
           '| 方案 | 全年昨日PM局部系数 | 真实峰日昨日PM局部系数 | 真实峰日平均增量 | 模型峰日平均增量 | 峰日偏差 |',
           '|---|---:|---:|---:|---:|---:|']
    for arm in ['P_pool','L_level','R_delta','J_joint']:
        aa=repair_means[repair_means.arm.eq(arm)&repair_means.group.eq('all')].iloc[0]
        pp=repair_means[repair_means.arm.eq(arm)&repair_means.group.eq('true_peak')].iloc[0]
        rows.append(f'|{LABEL[arm]}|{fmt(aa.mean_d_prediction_d_native_PM_lag1,4)}|{fmt(pp.mean_d_prediction_d_native_PM_lag1,4)}|{fmt(pp.observed_mean_increment)}|{fmt(pp.predicted_mean_increment)}|{fmt(pp.bias)}|')
    rows+=['',f'关键反证：R_delta把实际前向函数的昨日PM局部系数从{pcoef:.4f}降至{rcoef:.6f}，这不是停止梯度造成的假零值。但最高峰后仍分别上涨{remaining_rises} μg·m⁻³（观测回落11.50），历史环境路径仍贡献上涨；整体/高值RMSE为{primary_summary.rmse_all_mean:.2f}/{primary_summary.rmse_high_mean:.2f}，劣于旧池化的{practical_summary.rmse_all_mean:.2f}/{practical_summary.rmse_high_mean:.2f}。因此，去掉历史浓度牵引不充分：PM也包含必要的污染存量信息，而现有日尺度驱动与转折还未被充分识别。这不证明当前数据原则上无法预测，也不证明物理因果关系。','',
           '最高真实峰→次日的同一前向函数路径诊断，保留所有seed：','',
           '| 方案 | seed | 预测变化 | PM历史贡献 | 当天环境贡献 | 过去环境贡献 | 积分余差 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for q in repair_highest[repair_highest.transition.eq('peak_to_next')].itertuples(index=False):
        rows.append(f'|{LABEL[q.arm]}|{q.seed}|{fmt(q.predicted_change)}|{fmt(q.PM_history_contribution)}|{fmt(q.current_ENV_contribution)}|{fmt(q.past_ENV_contribution)}|{fmt(q.integration_residual,3)}|')
    rows+=['','这些系数及贡献仍只解释冻结模型。降低局部历史依赖，同时降低真实峰幅或增加漏报，同样不能叫修复成功；所有结论还须看完整时间、幅度和检测代价。详细重放与有限差分误差见repair_dependence_receipt.json。','',
           '## 预设主结果','',
           f'峰时优先策略下，R_delta对L_level三个seed均通过改善条件：{"是" if decision["timing_improved_all_three"] else "否"}；三个seed均满足最高过程与全年最大日期解决条件：{"是" if decision["lag_solved_all_three"] else "否"}。本轮不自动替换原方案。','',
           '下表统一为整体RMSE最低轮次，均值只有三个seed齐全且该指标非空时计算。含漏报峰时对未匹配真实过程计3天，按真实峰超出75的幅度加权；匹配MAE只含已匹配过程，不能单独判断成功。浓度单位μg·m⁻³。','',
           '| 方案 | 整体RMSE | 高值RMSE | 普通日RMSE | 含漏报峰时/天 | 匹配MAE/天 | 漏报/12 | 误报过程 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    cols=['rmse_all','rmse_high','rmse_clean','weighted_timing_cost','matched_peak_time_mae','n_missed_events','n_false_predicted_events']
    qsum=selected_summary
    for arm in ARMS:rows.append('|'+LABEL[arm]+'|'+'|'.join(fmt(qsum.loc[arm,k+'_mean']) for k in cols)+'|')
    for control,label in [('L_level','同容量主对照'),('P_pool','旧池化实用参考')]:
        a=qsum.loc[control];b=qsum.loc['R_delta']
        rows+=['',f'{label}→R_delta：整体RMSE {fmt(a.rmse_all_mean)}→{fmt(b.rmse_all_mean)}；高值RMSE {fmt(a.rmse_high_mean)}→{fmt(b.rmse_high_mean)}；含漏报峰时 {fmt(a.weighted_timing_cost_mean,3)}→{fmt(b.weighted_timing_cost_mean,3)}天；漏报 {fmt(a.n_missed_events_mean)}→{fmt(b.n_missed_events_mean)}，误报 {fmt(a.n_false_predicted_events_mean)}→{fmt(b.n_false_predicted_events_mean)}。']
    if (primary_summary.rmse_all_mean>practical_summary.rmse_all_mean and
            primary_summary.rmse_high_mean>practical_summary.rmse_high_mean):
        rows+=['', '主方案相对旧池化的整体和高值误差均增加。即使已匹配峰时MAE更小，仍须结合漏报、误报和最高峰日期；从滞后改成提前并不等于对齐。这轮结果不支持用当前的变化记忆替代完整PM状态。PM历史可能同时携带必要的污染存量信息，不能把它全部视为应移除的捷径。该结果也不单独否定物化软约束，因为三个新臂复用了同一批既有GAN辅助点。']
    rows+=['','## 最高真实峰：事件日期、幅度与全年最大日期分开','']
    for policy,title in [('rmse_selected','整体RMSE选轮次'),('timing_selected','峰时优先选轮次')]:
        rows+=['### '+title,'','| seed | 方案 | 轮次 | 匹配事件峰日 | 偏差/天 | 事件预测峰值 | 真实最高峰日预测 | 全年最大预测日期 | 全年最大预测 |',
               '|---|---|---:|---|---:|---:|---:|---|---:|']
        for seed in SEEDS:
            for arm in ARMS:
                z=table[table.seed.eq(seed)&table.arm.eq(arm)&table.policy.eq(policy)]
                if z.empty:rows.append(f'|{seed}|{LABEL[arm]}|未合格|—|—|—|—|—|—|')
                else:
                    q=z.iloc[0];date=q.highest_event_predicted_peak_date or '漏报'
                    rows.append(f'|{seed}|{LABEL[arm]}|{int(q.epoch)}|{date}|{offset(q.highest_event_offset_days)}|{fmt(q.highest_event_predicted_peak)}|{fmt(q.peak_prediction)}|{q.maximum_prediction_date}|{fmt(q.maximum_prediction)}|')
        rows+=['']
    ypeak=float(table.peak_observed.iloc[0]);peakdate=str(table.peak_date.iloc[0])
    rows +=[f'真实最高峰为{peakdate}、{ypeak:.2f}。真实峰日预测是固定在这个日期取值，事件预测峰值可能在另一日；全年的最大值又可能属于另一污染过程。三者不能混用。','',
             '## 峰时资格与失败结果','',
             '沿用旧A保护条件：整体RMSE≤1.10倍、普通日RMSE≤1.05倍，事件漏报不增、事件误报最多增1。合格轮次再按加权峰时、同日比例、误报、峰幅误差、整体RMSE和最早轮次排序；不合格不补值，不对幸存seed求均值。','',
             '| 方案 | 合格seed/3 | 缺失seed | 含漏报峰时均值/天 | 漏报均值 | 误报均值 |','|---|---:|---|---:|---:|---:|']
    for arm in ARMS:
        q=summary[summary.arm.eq(arm)&summary.policy.eq('timing_selected')].iloc[0]
        rows.append(f'|{LABEL[arm]}|{int(q.n_available)}|{q.missing_seeds or "—"}|{fmt(q.weighted_timing_cost_mean,3)}|{fmt(q.n_missed_events_mean)}|{fmt(q.n_false_predicted_events_mean)}|')
    rows+=['',
           '主改善还要求R相对L每seed加权峰时更低、漏报和误报不增加、匹配绝对峰时总和不增，高值和过程峰幅RMSE均≤对照1.10倍。称“解决”还要求全部三seed的最高真实过程偏差为0，全年最大预测日期也与真实最大日期相同。J_joint仅作消融，不能结果出来后改为主方案。','',
           '## 分阶段误差与检测代价','',
           '偏差=预测−观测，负值为低估；高值上涨/回落由真实值相对前日变化事后分组，转低为昨日>75且当日≤75。空组与不完整seed保留缺失。','',
           '| 方案 | 高值偏差 | 上涨RMSE | 上涨偏差 | 回落RMSE | 回落偏差 | 转低RMSE | 转低偏差 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    phase=['bias_high','rmse_high_rise','bias_high_rise','rmse_high_fall','bias_high_fall','rmse_transition_down','bias_transition_down']
    for arm in ARMS:rows.append('|'+LABEL[arm]+'|'+'|'.join(fmt(qsum.loc[arm,k+'_mean']) for k in phase)+'|')
    rows+=['','| 方案 | TP/39 | FN | 普通日FP | 召回率 | 未匹配但段内检出 | 合并预测段 | 桥接普通日 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        q=ds[ds.arm.eq(arm)&ds.policy.eq('rmse_selected')].iloc[0]
        keys=['TP','FN','FP','recall','unmatched_but_interval_detected','strict_merged_predicted_runs','bridged_ordinary_days']
        rows.append('|'+LABEL[arm]+'|'+'|'.join(fmt(q[k+'_mean'],3 if k=='recall' else 2) for k in keys)+'|')
    rows+=['',
           '合并指一个预测>75连续段严格重叠至少两个真实>75段，不做±1天扩展；桥接普通日为其覆盖的真实段间普通日。它们是诊断，不改变原一对一事件匹配。回落误差、误报和合并增加时，不能只凭高值日召回提高宣称修复。','',
           '## 图和实验边界','',
           '- Fig01：观测定义的两个最强过程、真实峰日±4天，三个seed；为辨识曲线，只画池化和L/R/J三新臂。Fig04同样画这四方案完整365天。其余旧对照完整保留在结果、事件和指标图。',
           '- Fig02：七方案×三seed×12事件峰日偏差；Fig03：完整三seed的时间与幅度指标；Fig05：旧冻结模型峰后仍上涨的路径归因；Fig06：逐日召回、误报和过程合并。六组600dpi PNG及SVG逐张核验。',
           '- 训练至2021-02-21，7天空档，内部验证2021-03-01至2022-02-28。该年份已反复使用，本轮固定协议不是盲预注册，没有独立外层结论。',
           '- 当天环境已知的设定是同日估计，不能称提前一天预报。过去PM始终只到t−1；没有未来真值/环境、真实阶段门控或事后时间平移。',
           '- 当前日期代码错误已排除，但上游UTC日界和CTGAN插补来源独立性仍需小时原始时间戳及处理记录，不能在无证据时承诺排除。',
           '- 独立核验通过后生成报告；报告仅读保存CSV/JSON/文本，0次拟合、0次参数更新、不加载checkpoint或原始数据。',
           '- 所有3个seed、rmse_selected/timing_selected/fixed200、全部12事件、最高事件日期/幅度和全年最大日期均见CSV。complete_three_seed_summary.csv不对缺失seed求均值；timing_qualification_matrix.csv明确每一格是否合格。',
           '- 文献是借鉴依据。当前为梯度分离记忆的PM回归适配，不称复现原视觉模仿方法，也不宣称已有TCN/残差监督/停止梯度本身构成创新。','']
    (report/'本轮结论.md').write_text('\n'.join(rows),encoding='utf-8')
    a=qsum.loc['L_level'];b=qsum.loc['R_delta'];p=qsum.loc['P_pool']
    concise=['# 峰值滞后修复结果','', '**'+status+'**','',
             f'日期索引和绘图未发现错一天。新模型实际前向的昨日PM系数{pcoef:.4f}→{rcoef:.6f}，但最高峰后仍上涨{remaining_rises}，浓度误差反而增大。因此，“只消除历史复制即可修好”未获支持；PM存量信息与当日驱动的辨识都需要保留。','',
             '参考Copycat原论文的分离记忆监督，完成9次训练，0次新GAN训练。主方案用真实变化监督历史记忆，最终仍预测绝对浓度。','',
             '| 指标 | 水平记忆对照 | 变化记忆隔离 | 旧池化参考 |','|---|---:|---:|---:|']
    for key,label in [('rmse_all','整体RMSE'),('rmse_high','高值RMSE'),('weighted_timing_cost','含漏报峰时/天'),
                      ('n_missed_events','漏报过程/12'),('n_false_predicted_events','误报过程')]:
        concise.append(f'|{label}|{fmt(a[key+"_mean"],3)}|{fmt(b[key+"_mean"],3)}|{fmt(p[key+"_mean"],3)}|')
    concise+=['',f'预设主改善条件全部3seed通过：{"是" if decision["timing_improved_all_three"] else "否"}；最高过程及全年最大预测日期全部3seed解决：{"是" if decision["lag_solved_all_three"] else "否"}。',
              '', '历史PM是有物理意义的污染存量；减少其梯度入口并未自动改善转折。匹配峰时变小或个别seed峰日对齐，不能抵消全期误差和误报恶化。',
              '', '当前是同日估计，内部验证年多次使用。完整日期、幅度、漏报/误报及未合格结果见本轮结论.md。','']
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
    parser.add_argument('--audit',type=Path,default=AUDIT);parser.add_argument('--audit-daily',type=Path,default=None)
    args=parser.parse_args();AUDIT=args.audit.resolve();out=args.out.resolve();report=out/'report'
    assert out==DEFAULT_OUT.resolve(),'Unique frozen study report only.'
    report.mkdir(exist_ok=True)
    track(Path(__file__));track(ROOT/'report_epl_mlp_20261017.py')
    table,events,fits,history,frames,checks,protocol,decision,audit=read_all(out)
    assert decision['matched_control']=='L_level'
    assert js(out/'run_complete.json')['maximum_evaluation_numeric_date']=='2022-02-28'
    assert js(out/'run_complete.json')['new_GAN_fits']==0
    support=js(out/'memory_support.json')
    alignment,dependence,cause_means=read_cause(report)
    repair_receipt,repair_means,repair_highest=read_repair_dependence(report)
    summary=summarize(table,METRICS)
    daily,truth,predicted=detection_diagnostics(table,events,frames)
    daily_check=verify_audit_daily(args.audit_daily or AUDIT.parent/'independent_daily_detection.csv',daily)
    merge_check=verify_audit_merges(AUDIT.parent/'independent_merged_predicted_runs.csv',predicted)
    memorydiag=AUDIT.parent/'independent_memory_diagnostics.csv'
    if memorydiag.exists():
        save_table(report,'independent_memory_diagnostics_not_a_selection_metric.csv',csv(memorydiag))
    ds=summarize(daily,['TP','FN','FP','TN','precision','recall','F1','unmatched_true_events',
        'unmatched_but_interval_detected','unmatched_but_peak_detected','strict_merged_predicted_runs','bridged_ordinary_days'])
    counts=epoch_diagnostics(history)
    phasekeys=['n_high','bias_high','n_high_rise','rmse_high_rise','bias_high_rise','n_high_fall',
               'rmse_high_fall','bias_high_fall','n_transition_down','rmse_transition_down','bias_transition_down']
    phasecols=['arm','label','policy','n_available','available_seeds','missing_seeds','complete_three_seeds']
    phasecols+=[k+'_'+suffix for k in phasekeys for suffix in ['mean','sd']]
    peakkeys=['seed','arm','policy','epoch','peak_date','peak_observed','peak_prediction','highest_event_matched',
              'highest_event_predicted_peak_date','highest_event_predicted_peak','highest_event_offset_days',
              'maximum_prediction_date','maximum_prediction','global_peak_date_offset_days']
    peakkeys=[k for k in peakkeys if k in table]
    qualification=[]
    for arm in ARMS:
        for seed in SEEDS:
            q=table[table.arm.eq(arm)&table.seed.eq(seed)&table.policy.eq('timing_selected')]
            qualification.append(dict(seed=seed,arm=arm,qualified=len(q)==1,epoch=int(q.iloc[0].epoch) if len(q) else np.nan))
    for name,frame in [('all_validation_results.csv',table),('all_event_records.csv',events),
        ('new9_training_inventory.csv',fits),('all_training_histories.csv',history),
        ('saved_prediction_verification.csv',checks),('complete_three_seed_summary.csv',summary),
        ('phase_error_complete_three_seed_summary.csv',summary[phasecols]),('highest_peak_all_policies.csv',table[peakkeys]),
        ('daily_threshold_detection.csv',daily),('daily_detection_complete_three_seed_summary.csv',ds),
        ('true_event_detection_diagnostics.csv',truth),('predicted_run_overlap_diagnostics.csv',predicted),
        ('all200_epoch_diagnostics.csv',counts),('timing_qualification_matrix.csv',pd.DataFrame(qualification)),
        ('strict_merged_predicted_runs.csv',predicted[predicted.merged_strict_true_events])]:
        save_table(report,name,frame)
    paths,windows=make_figures(report,table,events,frames,summary,daily,counts,history)
    dump(report/'observed_only_figure_window_selection.json',windows)
    markdown(report,table,summary,decision,ds,support,cause_means,repair_means,repair_highest)
    assert all(sha(p)==h for p,h in HASHES.items()),'Report inputs changed.'
    dump(report/'report_input_hashes.json',HASHES)
    products={str(p.resolve()):sha(p) for p in report.rglob('*') if p.is_file() and p.name not in
        ['report_integrity.json','交付核验.json','figure_visual_QA.json']}
    dump(report/'report_integrity.json',dict(verified=True,report_fits=0,report_optimizer_steps=0,
        actual_new_predictor_fits=9,new_GAN_fits=0,reused_control_predictor_fits=12,
        evaluation_rows=len(table),event_rows=len(events),new_training_fits_not_repeated=True,
        numeric_date_cap='2022-02-28',no_outer_evaluation=True,complete_three_seed_means_only=True,
        original_event_matching_unchanged=True,diagnostics_do_not_change_qualification=True,
        primary='R_delta',matched_control='L_level',practical_reference='P_pool',
        timing_improved_all_three=decision['timing_improved_all_three'],lag_solved_all_three=decision['lag_solved_all_three'],
        independent_audit_verified=True,independent_daily_check=daily_check,independent_merge_check=merge_check,
        cause_date_alignment_verified=alignment['verified'],cause_history_dependence_passed=dependence['passed'],
        actual_repair_forward_dependence_verified=repair_receipt['passed'],
        actual_repair_dependence_autograd_detach_disabled=True,
        cause_diagnostics_are_not_physical_causal_effects=True,
        report_inputs_unchanged=True,input_file_count=len(HASHES),figures=paths,outputs=products))
    print(json.dumps(dict(completed=True,report=str(report),figures=len(paths)//2,new_predictor_fits=9,
        report_fits=0,lag_solved_all_three=decision['lag_solved_all_three']),ensure_ascii=False))


if __name__=='__main__':main()


