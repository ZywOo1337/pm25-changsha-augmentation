"""Read-only training-prefix coverage diagnostics; no models or outer targets.

Inputs are the completed process-phase round's saved original/GAN/bootstrap
training CSVs only. All calculations describe existing samples, not selection.
"""
from pathlib import Path
import hashlib
import json
import shutil
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT/'outputs/process_phase_20261015'
OUT = ROOT/'outputs/literature_method_review_20261015/training_support'
FOLDS = {'main':'2022-02-28', 'historical_2020':'2020-02-29', 'historical_2021':'2021-02-28'}
SEEDS = (42, 2026, 3407)
SYNTHETIC_NAMES = ['PM25', 'MDA8', 'NO2', 'BLH', 'RH', 'SLP', 'SSR', 'T2m', 'TCC',
    'U10', 'V10', 'U100', 'V100', 'U500', 'V500', 'U850', 'V850', 'TP', 'WS', 'DI', 'RI_proxy']
SOURCES = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path, synthetic=False):
    path = Path(path).resolve(); digest = sha(path)
    if str(path) in SOURCES:
        assert SOURCES[str(path)] == digest
    SOURCES[str(path)] = digest
    frame = pd.read_csv(path, float_precision='round_trip')
    if synthetic:
        frame[SYNTHETIC_NAMES] = frame[SYNTHETIC_NAMES].astype(np.float32)
    ids = frame.context_id.to_numpy()
    assert np.isfinite(ids).all() and np.equal(ids, np.floor(ids)).all()
    assert np.isfinite(frame[['PM25', 'PM25_lag1']].to_numpy(float)).all()
    frame['context_id'] = ids.astype(int)
    frame['delta'] = frame.PM25.to_numpy(float)-frame.PM25_lag1.to_numpy(float)
    return frame


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def kde(query, reference, lower, bandwidth=20.):
    """Independent query kernel implementation, self included for real queries."""
    query, reference = np.asarray(query, float), np.asarray(reference, float)
    product = np.ones((len(query), len(reference)))
    for axis, bound in enumerate(lower):
        left, right = query[:, axis, None], reference[None, :, axis]
        a, b = (left-right)/bandwidth, (left+right-2*bound)/bandwidth
        product *= (np.exp(-a*a/2)+np.exp(-b*b/2))/np.sqrt(2*np.pi)
    return product.sum(axis=1)/(len(reference)*bandwidth**reference.shape[1])


def high_events(real, fold):
    high = real[real.PM25.gt(75)].sort_values('context_date').copy()
    day_gap = pd.to_datetime(high.context_date).diff().dt.days
    high['event_number'] = (day_gap.isna() | day_gap.gt(7)).cumsum()
    high['real_high_event'] = [f'{fold}_E{int(n):03}' for n in high.event_number]
    mapping = high.set_index('context_id').real_high_event.to_dict()
    records = []
    for event, group in high.groupby('real_high_event', sort=False):
        records.append(dict(fold=fold, real_high_event=event, first_high_day=group.context_date.min(),
            last_high_day=group.context_date.max(), n_high_days=len(group),
            maximum_pm25=float(group.PM25.max()), maximum_delta=float(group.delta.max()),
            high_context_ids='|'.join(map(str, group.context_id))))
    return mapping, records


def conditions(frame, fast):
    y, delta = frame.PM25.to_numpy(float), frame.delta.to_numpy(float)
    return {'all':np.ones(len(frame), bool), 'y_gt75':y>75, 'y_gt115':y>115,
        'y_gt150':y>150, 'y_gt200':y>200, 'y_gt75_rise':(y>75)&(delta>0),
        'y_gt75_fast':(y>75)&(delta>=fast), 'delta_gt80':delta>80, 'delta_gt100':delta>100,
        'y_gt75_delta_gt80':(y>75)&(delta>80), 'y_gt75_delta_gt100':(y>75)&(delta>100)}


def main():
    if OUT.exists():
        raise FileExistsError('Refusing overwrite: '+str(OUT))
    OUT.mkdir(parents=True)
    script = Path(__file__).resolve(); SOURCES[str(script)] = sha(script)
    shutil.copy2(script, OUT/script.name)
    dump(OUT/'protocol_before_diagnostics.json', dict(no_fit=True, no_outer_or_test_target_read=True,
        only_saved_process_training_csv=True, real_fast_threshold='q90 of all strictly positive real deltas, numpy linear',
        real_group='y>75 and delta>0', event_definition='real high (>75) days linked when adjacent high-day gap<=7 calendar days',
        context_assignment='only actual high context dates get event ID; nonhigh context never forced into enclosing event',
        bandwidth=20., reflected_lower_bounds=[75.,0.], same_real_R_reference_for_1d_2d=True,
        descriptive_quantiles='within-real-R y and delta empirical percentile; tail threshold real-R q90; joint-density low cutoff real-self-rho2 q10',
        nearest_distance='Euclidean (y,delta)/20 to real-R; k=10 rows with distinct real events counted',
        no_selection_or_physics_relaxation=True, generated_rows_are_not_new_independent_events=True))
    counts, events, thresholds, locations, extremes, nearest, armsummary = [], [], [], [], [], [], []
    for fold, cutoff in FOLDS.items():
        parent = PRIOR/f'fold_{fold}'
        real = read(parent/'real_training_inputs.csv')
        assert real.context_date.le(cutoff).all() and real.context_id.is_unique
        eventmap, ev = high_events(real, fold); events.extend(ev)
        source_by_id = real.set_index('context_id')
        positive = real.delta.to_numpy(float); positive = positive[positive>0]
        fast = float(np.quantile(positive, .9, method='linear'))
        reference = real.loc[(real.PM25>75)&(real.delta>0), ['PM25','delta']].to_numpy(float)
        refrows = real.loc[(real.PM25>75)&(real.delta>0)].reset_index(drop=True)
        rho1 = kde(reference[:,[0]], reference[:,[0]], [75.])
        rho2 = kde(reference, reference, [75.,0.])
        y90, delta90 = (float(np.quantile(reference[:,axis], .9, method='linear')) for axis in (0,1))
        sparse = float(np.quantile(rho2, .1, method='linear'))
        thresholds.append(dict(fold=fold, train_end=cutoff, n_real=len(real), n_real_high_rise=len(reference),
            n_real_high_events=len(ev), fast_delta_q90=fast, n_positive_real_delta=len(positive),
            y_q90_within_real_R=y90, delta_q90_within_real_R=delta90,
            density1_q10_real_self=float(np.quantile(rho1,.1)), density2_q10_real_self=sparse))
        real_weights = np.where(real.PM25.to_numpy(float)>75, 8., 1.)
        real_weights /= real_weights.mean()
        frames = [(None, 'real_only', real, real_weights)]
        for seed in SEEDS:
            g = read(parent/f'seed_{seed}'/'parent_epoch100/generated_training.csv', synthetic=True)
            b = read(parent/f'seed_{seed}'/'bootstrap/generated_training.csv')
            assert len(g)==len(b)
            assert g.requested_cluster.value_counts().sort_index().to_dict()==b.requested_cluster.value_counts().sort_index().to_dict()
            frames.extend([(seed,'parent_epoch100',g,np.full(len(g),.25)), (seed,'bootstrap',b,np.full(len(b),.25))])
        for seed, arm, frame0, weights in frames:
            frame = frame0.copy()
            assert frame.context_date.le(cutoff).all()
            assert set(frame.context_id).issubset(set(real.context_id))
            actual = source_by_id.loc[frame.context_id]
            np.testing.assert_array_equal(actual.context_date.to_numpy(), frame.context_date.to_numpy())
            for col in ('PM25_lag1','PM25_lag2','PM25_lag3','PM25_past_mean3','PM25_past_mean7','PM25_past_std7'):
                np.testing.assert_array_equal(actual[col].to_numpy(float),frame[col].to_numpy(float))
            frame['real_high_event'] = frame.context_id.map(eventmap).fillna('no_event_nonhigh_context')
            cond = conditions(frame, fast)
            for name, mask in cond.items():
                subset = frame[mask]
                ids = subset.real_high_event
                counts.append(dict(fold=fold, seed=seed, arm=arm, condition=name,
                    n_rows=int(mask.sum()), denominator=len(frame), fraction=float(mask.mean()),
                    original_loss_weight_mass=float(weights[mask].sum()),
                    distinct_contexts=int(subset.context_id.nunique()),
                    distinct_actual_high_context_events=int(ids[ids.ne('no_event_nonhigh_context')].nunique()),
                    n_nonhigh_context=int(ids.eq('no_event_nonhigh_context').sum())))
            qmask = cond['y_gt75_rise']; qrows = frame[qmask].copy()
            query = qrows[['PM25','delta']].to_numpy(float)
            query_rho1 = kde(query[:,[0]], reference[:,[0]], [75.])
            query_rho2 = kde(query, reference, [75.,0.])
            distances = np.sqrt(np.sum(((query[:,None,:]-reference[None,:,:])/20.)**2, axis=2))
            order = np.argsort(distances,axis=1,kind='stable')[:,:min(10,len(reference))]
            location = pd.DataFrame(dict(fold=fold,seed=seed,arm=arm,
                context_id=qrows.context_id.to_numpy(int), context_date=qrows.context_date,
                pm25=query[:,0], delta=query[:,1], observed_lag1=qrows.PM25_lag1,
                real_high_context_event=qrows.real_high_event,
                actual_context_pm25=source_by_id.loc[qrows.context_id].PM25.to_numpy(float),
                percentile_y_vs_real_R=(reference[None,:,0]<=query[:,None,0]).mean(axis=1),
                percentile_delta_vs_real_R=(reference[None,:,1]<=query[:,None,1]).mean(axis=1),
                reflected_density_y=query_rho1,reflected_density_y_delta=query_rho2,
                y_tail_q90=query[:,0]>=y90, delta_tail_q90=query[:,1]>=delta90,
                both_tail_q90=(query[:,0]>=y90)&(query[:,1]>=delta90),
                low_joint_density=query_rho2<=sparse,
                nearest_distance_h20=distances[np.arange(len(query)),order[:,0]] if len(query) else np.array([]),
                mean10_distance_h20=np.take_along_axis(distances,order,axis=1).mean(axis=1) if len(query) else np.array([])))
            location['distinct_events_in_nearest10'] = [len({eventmap[int(refrows.context_id.iloc[j])] for j in row}) for row in order]
            locations.extend(location.to_dict('records'))
            armsummary.append(dict(fold=fold,seed=seed,arm=arm,n_real_budget=len(real),n_rows=len(frame),
                original_total_loss_weight=float(weights.sum()), n_high_rise=int(qmask.sum()),
                n_y_tail_q90=int(location.y_tail_q90.sum()),n_delta_tail_q90=int(location.delta_tail_q90.sum()),
                n_both_tail_q90=int(location.both_tail_q90.sum()),n_low_joint_density=int(location.low_joint_density.sum()),
                n_high_rise_actual_context_events=int(qrows.real_high_event[qrows.real_high_event.ne('no_event_nonhigh_context')].nunique()),
                n_high_rise_nonhigh_context=int(qrows.real_high_event.eq('no_event_nonhigh_context').sum()),
                max_pm25=float(frame.PM25.max()), max_delta=float(frame.delta.max())))
            for ranking in ('delta','PM25'):
                top = frame.sort_values(ranking,ascending=False,kind='stable').head(10)
                for rank, (_, row) in enumerate(top.iterrows(),1):
                    source = source_by_id.loc[int(row.context_id)]
                    record=dict(fold=fold,seed=seed,arm=arm,ranking=ranking,rank=rank,
                        context_id=int(row.context_id),context_date=row.context_date,
                        pm25=float(row.PM25),delta=float(row.delta),actual_context_pm25=float(source.PM25),
                        actual_context_delta=float(source.delta),real_high_context_event=row.real_high_event)
                    for col in ('PM25_lag1','PM25_lag2','PM25_lag3','PM25_past_mean3','PM25_past_mean7','PM25_past_std7','BLH','DI','NO2','RI_proxy','RH'):
                        record[col]=float(row[col])
                    extremes.append(record)
            if arm=='parent_epoch100' and len(qrows):
                for ranking, axis in [('maximum_delta',1),('maximum_pm25',0)]:
                    i=int(np.argmax(query[:,axis]))
                    for rank,j in enumerate(order[i],1):
                        nearest.append(dict(fold=fold,seed=seed,ranking=ranking,
                            generated_context_id=int(qrows.context_id.iloc[i]),generated_context_date=qrows.context_date.iloc[i],
                            generated_pm25=float(query[i,0]),generated_delta=float(query[i,1]),
                            generated_real_high_context_event=qrows.real_high_event.iloc[i],
                            neighbor_rank=rank,distance_h20=float(distances[i,j]),
                            real_context_id=int(refrows.context_id.iloc[j]),real_context_date=refrows.context_date.iloc[j],
                            real_pm25=float(reference[j,0]),real_delta=float(reference[j,1]),
                            real_high_event=eventmap[int(refrows.context_id.iloc[j])] ))
    tables=dict(condition_counts=counts,real_high_events=events,real_training_thresholds=thresholds,
        high_rise_locations=locations,most_extreme_rows_and_history=extremes,
        extreme_GAN_nearest_real_high_rise=nearest,arm_summary=armsummary)
    for name,rows in tables.items():
        pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False)
    source_rows=len(SOURCES)-1
    assert source_rows==21
    assert all(sha(path)==digest for path,digest in SOURCES.items())
    dump(OUT/'integrity.json',dict(verified=True,no_fit=True,no_outer_or_test_target_read=True,
        source_files_unchanged=True,n_training_csv_sources=21,source_sha256=SOURCES,
        n_rows_by_table={name:len(rows) for name,rows in tables.items()}))
    text=['# 训练端高值上升样本覆盖诊断','',
        '仅使用既有训练CSV；0拟合，不读取外层目标或测试数据，不选择模型或调整物化约束。',
        '高值事件定义为实际PM₂.₅>75的日期，邻接高日间隔≤7天时相连。生成行仅在其真实context本身为高值时映射到该事件；实际context非高值标为无事件。',
        '生成行数量代表既有扩充预算，不代表新增独立污染过程。真实与生成样本数量和原损失权重均单列。', '',
        '## 真实训练阈值','',pd.DataFrame(thresholds).to_markdown(index=False),'',
        '## 既有GAN与同配额重采样落点','',pd.DataFrame(armsummary).to_markdown(index=False),'',
        '一维尾部指真实高值上升组的浓度q90；二维诊断同时检查真实组的浓度/增量q90、下界反射h=20乘积核密度和联合近邻。它们是描述位置的固定统计量，不构成可采用性或物理可行性判据。',
        '真实行最近距离包含自身，因此该列0是定义结果；GAN近邻是统计相似关系，不是排放或化学因果证据。', '',
        '## 文件','',
        '- condition_counts.csv：所有计数、占比、原损失质量、context/事件数。',
        '- high_rise_locations.csv：逐行一维/二维落点与最近10个真实高值上升样本覆盖的事件数。',
        '- most_extreme_rows_and_history.csv：每臂最高增量和最高浓度前10行，附真实历史和当前context实际浓度。',
        '- extreme_GAN_nearest_real_high_rise.csv：GAN最高增量/浓度行的联合近邻。',
        '- integrity.json：仅21份训练CSV的源SHA及0拟合声明。']
    (OUT/'训练端覆盖诊断.md').write_text('\n'.join(text),encoding='utf-8')
    print(json.dumps(dict(completed=True,no_fit=True,path=str(OUT),rows={name:len(rows) for name,rows in tables.items()}),ensure_ascii=False))


if __name__=='__main__':
    main()
