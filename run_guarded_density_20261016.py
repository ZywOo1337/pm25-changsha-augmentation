"""Zero-fit paired signed-density shrinkage, using existing saved models."""
from pathlib import Path
import json
import shutil
import run_high_concentration_optimization as prev
import run_density_rise_20261015 as density
import run_tail_augmentation_hgb_20261015 as common
from density_guard_models_20261016 import DensityGuardComposite
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits

ROOT=prev.ROOT
OUT=ROOT/'outputs/guarded_density_20261016'
SOURCE=ROOT/'outputs/density_rise_20261015'
OLD=ROOT/'outputs/process_phase_20261015'
NAMES=list(density.NAMES)
FIXED=('original_hgb','q75_process_phase','density_y_delta_q75','process_guarded','density_guarded')
ARMS=('real_only','bootstrap','parent_epoch100')
SOURCES={}


def sha(path):return prev.sha(path)
def track(path):
    path=Path(path).resolve(); digest=sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)]==digest
    SOURCES[str(path)]=digest
    return path
def csv(path):return pd.read_csv(track(path),float_precision='round_trip')
def js(path):return json.loads(track(path).read_text(encoding='utf-8'))
def dump(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def evaluate(source, old, inputs, destination, selected=None):
    destination.mkdir(parents=True)
    frames, paths={},{}
    for mode in FIXED[:-1]:
        parent=old if mode=='process_guarded' else source
        f=csv(parent/mode/'predictions.csv'); path=track(parent/mode/'predictor.joblib')
        assert f.date.tolist()==inputs.context_date.tolist()
        np.testing.assert_array_equal(f.observed_pm25.to_numpy(float),inputs.PM25.to_numpy(float))
        # Load each frozen control once to verify saved predictions too.
        np.testing.assert_array_equal(joblib.load(path)['model'].predict(inputs[NAMES].to_numpy(float)),f.predicted_pm25.to_numpy(float))
        frames[mode],paths[mode]=f,str(path)
    f=frames['density_y_delta_q75']; p=f.rise_probability.to_numpy(float)
    original=frames['original_hgb'].predicted_pm25.to_numpy(float)
    q=f.predicted_pm25.to_numpy(float)
    anchor=joblib.load(paths['density_y_delta_q75'])['model']
    model=DensityGuardComposite(anchor,list(NAMES))
    details=model.predict_details(inputs[NAMES].to_numpy(float))
    prediction=original+p*(q-original)
    np.testing.assert_array_equal(details['predicted_pm25'],prediction)
    np.testing.assert_array_equal(p,frames['process_guarded'].rise_probability.to_numpy(float))
    assert (prediction>=np.minimum(original,q)-1e-12).all() and (prediction<=np.maximum(original,q)+1e-12).all()
    parent=destination/'density_guarded';parent.mkdir()
    joblib.dump(dict(model=model,feature_names=NAMES,mode='density_guarded',task='same_day',exploratory=True),parent/'predictor.joblib',compress=3)
    np.testing.assert_array_equal(joblib.load(parent/'predictor.joblib')['model'].predict(inputs[NAMES].to_numpy(float)),prediction)
    frames['density_guarded']=pd.DataFrame(dict(date=inputs.context_date.to_numpy(),observed_pm25=inputs.PM25.to_numpy(float),
        observed_lag1=inputs.PM25_lag1.to_numpy(float),**details))
    paths['density_guarded']=str(parent/'predictor.joblib')
    if selected is not None:
        frames['training_selected']=frames[selected];paths['training_selected']=paths[selected]
    result=[]
    y=inputs.PM25.to_numpy(float); change=y-inputs.PM25_lag1.to_numpy(float)
    for mode,frame in frames.items():
        target=destination/mode;target.mkdir(exist_ok=True)
        frame.to_csv(target/'predictions.csv',index=False)
        pred=frame.predicted_pm25.to_numpy(float); error=pred-y;peak=int(np.argmax(y))
        record=dict(objective=mode,model_path=paths[mode],predictions_path=str(target/'predictions.csv'),
            peak_observed=float(y[peak]),peak_prediction=float(pred[peak]),**common.metrics(y,pred))
        record['false_alarm_count']=int(((y<=75)&(pred>75)).sum())
        for phase,mask in [('high_rise',(y>75)&(change>0)),('high_fall',(y>75)&(change<0))]:
            record['n_'+phase]=int(mask.sum());record['rmse_'+phase]=float(np.sqrt(np.mean(error[mask]**2)))
        result.append(record)
    return result


def select(rows,specs):
    choices={};table=pd.DataFrame(rows)
    for fold,(_,_,years) in prev.FOLDS.items():
        candidates=[]
        for mode in FIXED[1:]:
            stats=[]
            for year in years:
                pair=table[table.year.eq(year)&table.spec_id.eq(specs[fold]['id'])].set_index('objective')
                a,b=pair.loc['original_hgb'],pair.loc[mode];ob,nb=abs(a.bias_high),abs(b.bias_high)
                stats.append(dict(year=year,h=float(b.rmse_high/a.rmse_high),a=float(b.rmse_all/a.rmse_all),
                    c=float(b.rmse_clean/a.rmse_clean),b=float(nb/ob) if ob>=1 else None,nz=bool(nb<=ob) if ob<1 else True))
            mh=float(np.mean([s['h'] for s in stats]));ma=float(np.mean([s['a'] for s in stats]));bs=[s['b'] for s in stats if s['b'] is not None];mb=float(np.mean(bs)) if bs else 1.
            eligible=bool(max(s['h'] for s in stats)<=1.05 and mh<=.98 and max(s['a'] for s in stats)<=1.05 and max(s['c'] for s in stats)<=1.10 and (mb<=.95 if bs else True) and all(s['nz'] for s in stats))
            candidates.append(dict(candidate=mode,eligible=eligible,score=.6*mh+.3*mb+.1*ma,outcomes=stats))
        valid=[c for c in candidates if c['eligible']]
        choice=min(valid,key=lambda c:(c['score'],c['candidate']))['candidate'] if valid else 'original_hgb'
        choices[fold]=dict(selected_candidate=choice,comparisons=candidates,spec=specs[fold],inner_years=years)
    dump(OUT/'inner_selection_frozen.json',dict(decisions=choices,no_outer_data_used=True,
        inner_metrics_sha256=sha(OUT/'inner_metrics.csv'),protocol_sha256=sha(OUT/'protocol_before_execution.json')))
    return choices


def main():
    assert not OUT.exists(), 'Refusing to overwrite'
    OUT.mkdir(parents=True)
    for path in (Path(__file__),ROOT/'density_guard_models_20261016.py'):
        track(path)
    specs={f:r['spec'] for f,r in js(SOURCE/'inner_selection_frozen.json')['decisions'].items()}
    dump(OUT/'protocol_before_execution.json',dict(client_date='2026-10-16',new_fits=0,fixed_methods=FIXED,
        formula='original+p38*(density-original), signed corrections, no new power/threshold',
        matched_previous_guard='original+p38*(q75_process_phase-original)',
        original_physics_GAN_and_all_models_frozen=True,score_is_not_calibrated_probability=True,
        guards=dict(max_high=1.05,mean_high=.98,max_all=1.05,max_clean=1.10,mean_abs_bias=.95),
        fallback='original_hgb',inner_selection_before_outer=True,no_test_numeric=True,
        existing_validation_exploratory=True,no_incumbent_replacement=True))
    inner=[];needed={}
    with threadpool_limits(4):
        for fold,(_,_,years) in prev.FOLDS.items():
            for year in years:needed.setdefault(year,{})[specs[fold]['id']]=specs[fold]
        for year,routes in sorted(needed.items()):
            inputs=csv(SOURCE/'inner'/f'year_{year}'/'validation_inputs.csv')
            for sid in routes:
                records=evaluate(SOURCE/'inner'/f'year_{year}'/sid,OLD/'inner'/f'year_{year}'/sid,
                    inputs,OUT/'inner'/f'year_{year}'/sid)
                inner.extend(dict(year=year,spec_id=sid,**r) for r in records)
        assert len(inner)==25
        pd.DataFrame(inner).to_csv(OUT/'inner_metrics.csv',index=False);choices=select(inner,specs)
        outer=[]
        for fold in prev.FOLDS:
            inputs=csv(SOURCE/f'fold_{fold}'/'validation_inputs.csv')
            for seed in prev.SEEDS:
                for arm in ARMS:
                    tail=Path(f'fold_{fold}')/f'seed_{seed}'/arm
                    records=evaluate(SOURCE/tail,OLD/tail,inputs,OUT/tail,choices[fold]['selected_candidate'])
                    outer.extend(dict(fold=fold,seed=seed,arm=arm,selected_candidate=choices[fold]['selected_candidate'],**r) for r in records)
                    pd.DataFrame(outer).to_csv(OUT/'validation_metrics.csv',index=False)
        assert len(outer)==162
    table=pd.DataFrame(outer)
    metrics=['rmse_high','rmse_all','rmse_clean','rmse_high_rise','rmse_high_fall','bias_high','peak_prediction','false_alarm_count']
    summary=table.groupby(['fold','arm','objective'],sort=False)[metrics].agg(['mean','std'])
    summary.columns=[f'{k}_{s}' for k,s in summary.columns];summary=summary.reset_index()
    summary.to_csv(OUT/'mean_sd.csv',index=False)
    lines=['# 联合密度修正的判相分数收缩','',
        '2026-10-16。0次新拟合，使用既有p38进行有符号修正收缩；这是已有收缩公式应用于新密度模型的对照。', '',
        '| 验证期 | 方法（GAN臂） | 高值RMSE | 普通日RMSE | 高值回落RMSE | 最高观测日预测 |',
        '|---|---|---:|---:|---:|---:|']
    for r in summary[summary.arm.eq('parent_epoch100')].itertuples():
        lines.append(f'| {r.fold} | {r.objective} | {r.rmse_high_mean:.3f} | {r.rmse_clean_mean:.3f} | {r.rmse_high_fall_mean:.3f} | {r.peak_prediction_mean:.3f} |')
    lines+=['','内层冻结选择：'+str({f:r['selected_candidate'] for f,r in choices.items()}),'',
        'p38是带权判相分数，收缩不保证组内误差优于两端模型；最高峰的可达幅度仍受两端预测区间限制。真实臂三个展示种子共享实际模型，不能当独立训练。旧验证期仍属探索，正式模型未替换。','']
    (OUT/'结果.md').write_text('\n'.join(lines),encoding='utf-8')
    assert all(sha(p)==h for p,h in SOURCES.items())
    dump(OUT/'integrity_audit.json',dict(verified=True,new_fits=0,inner_rows=25,outer_rows=162,
        all_saved_controls_reload_exact=True,all_new_guard_reload_and_formula_exact=True,
        original_all_sources_unchanged=True,source_sha256=SOURCES))
    dump(OUT/'experiment_complete.json',dict(completed=True,new_fits=0,inner_rows=25,outer_rows=162))
    print(summary[summary.arm.eq('parent_epoch100')].to_string(index=False))


if __name__=='__main__':main()
