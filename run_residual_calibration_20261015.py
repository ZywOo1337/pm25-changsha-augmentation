"""Chronological OOF process residual calibration, with fixed physical priors."""
from pathlib import Path
import argparse,json,shutil
import run_quantile_tail_optimization as q
from high_concentration_models import ConcentrationRegressor
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits

ROOT=q.ROOT;OUT=ROOT/'outputs/residual_calibration_20261015'
NAMES=q.NAMES+['NO2lag1','DIlag1']
METHODS={'scalar_expanding':'scalar','process_ridge':'ridge','process_ridge_physical':'signconstrained'}
GATE_SPEC=dict(id='gate_flat_8_p1',mode='gate',scheme='flat_8',power=1.)
BLEND_SPEC=dict(id='blend_flat_8_a0.5',mode='blend',scheme='flat_8',alpha=.5)


def event(name,**kwargs):
    value=dict(event=name,**kwargs);print(json.dumps(value,ensure_ascii=False),flush=True)
    with (OUT/'progress.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(value,ensure_ascii=False)+'\n')


def add_lags(data):
    data=data.copy();data['NO2lag1']=data.NO2.shift(1);data['DIlag1']=data.DI.shift(1)
    return data


def processes(data,p):
    return np.column_stack([data.PM25_lag1.to_numpy()-p,
        (data.PM25_lag1-data.PM25_lag2).to_numpy(),(data.NO2-data.NO2lag1).to_numpy(),
        np.log1p(data.DI.to_numpy())-np.log1p(data.DIlag1.to_numpy())])


def oof_stage():
    if (OUT/'oof_manifest.json').exists():
        manifest=q.prev.read_json(OUT/'oof_manifest.json');assert len(manifest)==5
        for year in range(2017,2022):
            for route in ['gate','blend']:
                folder=OUT/'oof'/f'year_{year}'/route
                assert (folder/'predictions.csv').exists() and (folder/'predictor.joblib').exists()
            assert (OUT/'oof'/f'year_{year}'/'risk.joblib').exists()
        event('oof_reused',new_reg=0,new_risk=0)
        return
    data=add_lags(q.data_prefix('2022-02-28'));manifest=[]
    for year in range(2017,2022):
        start=pd.Timestamp(f'{year}-03-01');end=start+pd.DateOffset(years=1)-pd.Timedelta(days=1)
        train=data.iloc[7:][data.iloc[7:].date.lt(start)];val=data[data.date.between(start,end)]
        folder=OUT/'oof'/f'year_{year}';folder.mkdir(parents=True,exist_ok=True)
        if year==2017:
            bank=q.prev.FitBank(train,None,q.NAMES,42);gate_model=bank.composite(GATE_SPEC)
            risk=gate_model.gate;new_reg,new_gate=2,1;source=None
        else:
            route='blend_flat_8_a0.5' if year==2018 else 'gate_flat_8_p1'
            source=q.OUT/'inner'/f'year_{year}'/route/'squared_error/predictor.joblib'
            reference=joblib.load(source)['model'];new_reg=0
            if year==2018:
                bank=q.prev.FitBank(train,None,q.NAMES,42);risk=bank.classifier();new_gate=1
            else:risk=reference.gate;new_gate=0
            gate_model=ConcentrationRegressor(reference.base,reference.tail,risk,dict(GATE_SPEC),list(q.NAMES))
        joblib.dump(risk,folder/'risk.joblib',compress=3)
        risk_prob=risk.predict_proba(val[q.NAMES].to_numpy(float))[:,1]
        for route,spec in [('gate',GATE_SPEC),('blend',BLEND_SPEC)]:
            model=ConcentrationRegressor(gate_model.base,gate_model.tail,risk if route=='gate' else None,dict(spec),list(q.NAMES))
            p=model.predict(val[q.NAMES].to_numpy(float));D=processes(val,p)
            target=folder/route;target.mkdir(exist_ok=True)
            frame=pd.DataFrame(dict(date=val.date.dt.strftime('%Y-%m-%d').to_numpy(),observed=val.PM25.to_numpy(),
                predicted=p,risk=risk_prob,gap=D[:,0],pm_change=D[:,1],no2_change=D[:,2],log_di_change=D[:,3]))
            frame.to_csv(target/'predictions.csv',index=False)
            joblib.dump(dict(model=model,feature_names=q.NAMES),target/'predictor.joblib',compress=3)
            existing=q.OUT/'inner'/f'year_{year}'/spec['id']/'squared_error/predictions.csv'
            if existing.exists():
                old=pd.read_csv(existing,float_precision='round_trip')
                np.testing.assert_array_equal(p,old.predicted_pm25.to_numpy())
        manifest.append(dict(year=year,train_end=str(train.date.max().date()),holdout_start=str(start.date()),
            holdout_end=str(end.date()),n_train=len(train),n_holdout=len(val),new_regressor_fits=new_reg,
            new_risk_gate_fits=new_gate,source_model=str(source) if source else None,
            source_sha256=q.prev.sha(source) if source else None))
        event('oof_completed',year=year,new_reg=new_reg,new_risk=new_gate)
    q.prev.dump(OUT/'oof_manifest.json',manifest)


def pool(route,last_year):
    tables=[pd.read_csv(OUT/'oof'/f'year_{year}'/route/'predictions.csv',float_precision='round_trip') for year in range(2017,last_year+1)]
    frame=pd.concat(tables,ignore_index=True);assert not frame.date.duplicated().any()
    return frame


def fit(method,frame):
    from residual_calibration_models import fit_calibrator
    cal,audit=fit_calibrator(METHODS[method],frame.predicted.to_numpy(),frame.risk.to_numpy(),
        frame[['gap','pm_change','no2_change','log_di_change']].to_numpy(),frame.observed.to_numpy())
    audit=json.loads(json.dumps(audit,default=lambda value:value.item() if isinstance(value,np.generic) else value.tolist()))
    return cal,audit


def calibrate(cal,frame):
    D=frame[['gap','pm_change','no2_change','log_di_change']].to_numpy()
    return np.maximum(0.,frame.predicted.to_numpy()+cal.correction(frame.risk.to_numpy(),D))


def inner_stage():
    rows=[];audits=[]
    for year in range(2018,2022):
        for route in ['gate','blend']:
            source=pool(route,year-1);validation=pd.read_csv(OUT/'oof'/f'year_{year}'/route/'predictions.csv',float_precision='round_trip')
            assert pd.to_datetime(source.date).max()<pd.to_datetime(validation.date).min()
            for objective in ['uncalibrated']+list(METHODS):
                if objective=='uncalibrated':p=validation.predicted.to_numpy()
                else:
                    cal,audit=fit(objective,source);p=calibrate(cal,validation)
                    folder=OUT/'inner'/f'year_{year}'/route/objective;folder.mkdir(parents=True,exist_ok=True)
                    joblib.dump(cal,folder/'calibrator.joblib');q.prev.dump(folder/'fit_audit.json',audit)
                    audits.append(dict(year=year,route=route,objective=objective,calibration_end=source.date.max(),**audit))
                folder=OUT/'inner'/f'year_{year}'/route/objective;folder.mkdir(parents=True,exist_ok=True)
                pd.DataFrame(dict(date=validation.date,observed_pm25=validation.observed,predicted_pm25=p)).to_csv(folder/'predictions.csv',index=False)
                rows.append(dict(year=year,route=route,objective=objective,**q.calibrated_metrics(validation.observed.to_numpy(),p)))
    table=pd.DataFrame(rows);table.to_csv(OUT/'inner_metrics.csv',index=False);decisions={};checks=[]
    for fold,(_,_,years) in q.prev.FOLDS.items():
        route='blend' if fold=='historical_2020' else 'gate';eligible=[]
        for method in METHODS:
            annual=[];ranks=[]
            for year in years:
                pair=table[table.year.eq(year)&table.route.eq(route)].set_index('objective')
                old,new=pair.loc['uncalibrated'],pair.loc[method]
                ratios=dict(high_ratio=float(new.rmse_pollution/old.rmse_pollution),bias_ratio=float(abs(new.bias_pollution)/max(abs(old.bias_pollution),1e-8)),
                    all_ratio=float(new.rmse_all/old.rmse_all),clean_ratio=float(new.rmse_clean/old.rmse_clean),
                    sign_change=float(new.sign_imbalance_pollution-old.sign_imbalance_pollution))
                bias_pass=abs(new.bias_pollution)<=abs(old.bias_pollution) if abs(old.bias_pollution)<1 else ratios['bias_ratio']<=.9
                passed=ratios['high_ratio']<=.95 and bias_pass and ratios['all_ratio']<=1.05 and ratios['clean_ratio']<=1.10 and ratios['sign_change']<=1e-12
                annual.append(passed);ranks.append(.6*ratios['high_ratio']+.3*ratios['bias_ratio']+.1*ratios['all_ratio'])
                checks.append(dict(fold=fold,year=year,method=method,passed=passed,**ratios))
            if all(annual):eligible.append((float(np.mean(ranks)),method))
        chosen=min(eligible)[1] if eligible else 'uncalibrated'
        decisions[fold]=dict(selected=chosen,route=route,inner_years=years,eligible=eligible,outer_never_selects=True)
    pd.DataFrame(checks).to_csv(OUT/'inner_comparisons.csv',index=False)
    q.prev.dump(OUT/'inner_selection_frozen.json',dict(decisions=decisions,protocol_sha256=q.prev.sha(OUT/'protocol_before_fitting.json')))
    event('selection_frozen',decisions=decisions)


def outer_stage():
    from residual_calibration_models import CalibratedRegressor
    frozen=q.prev.read_json(OUT/'inner_selection_frozen.json');data=add_lags(q.prev.load_data());rows=[];bins=[];cal_audits=[]
    for fold,(end,val_end,years) in q.prev.FOLDS.items():
        route=frozen['decisions'][fold]['route'];source=pool(route,max(years))
        assert pd.to_datetime(source.date).max()<=pd.Timestamp(end)
        fitted={}
        for method in METHODS:
            cal,audit=fit(method,source);fitted[method]=cal
            folder=OUT/f'fold_{fold}'/'calibrators';folder.mkdir(parents=True,exist_ok=True)
            joblib.dump(cal,folder/f'{method}.joblib');q.prev.dump(folder/f'{method}_audit.json',audit)
            cal_audits.append(dict(fold=fold,objective=method,source_start=source.date.min(),source_end=source.date.max(),**audit))
        if fold=='historical_2020':risk_source=OUT/'oof/year_2020/risk.joblib';risk=joblib.load(risk_source)
        else:
            risk_source=q.old_model_folder(fold,42,'real_only')/'predictor.joblib';risk=joblib.load(risk_source)['model'].gate
        assert risk is not None
        val=data[data.date.gt(end)&data.date.le(val_end)];X=val[NAMES].to_numpy(float);y=val.PM25.to_numpy(float)
        for seed in q.prev.SEEDS:
            for arm in q.ARMS:
                base_source=q.old_model_folder(fold,seed,arm);base=joblib.load(base_source/'predictor.joblib')['model']
                saved=pd.read_csv(base_source/'predictions.csv',float_precision='round_trip')
                for objective in ['uncalibrated']+list(METHODS)+['training_selected']:
                    chosen=frozen['decisions'][fold]['selected'] if objective=='training_selected' else objective
                    model=base if chosen=='uncalibrated' else CalibratedRegressor(base,risk,fitted[chosen],NAMES)
                    names=q.NAMES if chosen=='uncalibrated' else NAMES
                    p=model.predict(val[names].to_numpy(float))
                    if chosen=='uncalibrated':np.testing.assert_array_equal(p,saved.predicted_pm25.to_numpy())
                    folder=OUT/f'fold_{fold}'/f'seed_{seed}'/arm/objective;folder.mkdir(parents=True,exist_ok=True)
                    joblib.dump(dict(model=model,feature_names=names,selected=chosen,calibration_uses_real_training_OOF_only=True),folder/'predictor.joblib',compress=3)
                    original=base.predict(X[:,:26]);g=risk.predict_proba(X[:,:26])[:,1]
                    pd.DataFrame(dict(date=val.date.to_numpy(),observed_pm25=y,predicted_pm25=p,original_prediction=original,
                        correction=p-original,risk_probability=g)).to_csv(folder/'predictions.csv',index=False)
                    rows.append(dict(fold=fold,seed=seed,arm=arm,objective=objective,selected=chosen,**q.calibrated_metrics(y,p)))
                    for index,(lo,hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                        mask=(y>lo)&(y<=hi);e=p[mask]-y[mask]
                        bins.append(dict(fold=fold,seed=seed,arm=arm,objective=objective,bin_index=index,n=int(mask.sum()),
                            rmse=float(np.sqrt(np.mean(e*e))) if len(e) else None,bias=float(e.mean()) if len(e) else None))
                event('outer_arm_completed',fold=fold,seed=seed,arm=arm)
                pd.DataFrame(rows).to_csv(OUT/'validation_metrics.csv',index=False);pd.DataFrame(bins).to_csv(OUT/'concentration_bin_metrics.csv',index=False)
    q.prev.dump(OUT/'calibration_source_audits.json',cal_audits)
    assert len(rows)==180 and len(bins)==900
    q.prev.dump(OUT/'experiment_complete.json',dict(completed=True,new_GAN_fits=0,new_HGB_regressor_fits=2,new_real_only_risk_gate_fits=2,
        inner_calibrator_fits=24,final_calibrator_fits=9,prediction_rows=180,bin_rows=900,old_incumbents_replaced=False,
        no_test_scoring=True,existing_validation_is_exploratory=True,only_chronological_inner_selection=True))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['inner','outer'],required=True);args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    protocol=dict(methods=METHODS,correction='p+clipped c(g,D); output>=0',OOF='2017..Y-1 calibrates Y; all source dates strictly earlier',
        D=['PMlag1-p','PMlag1-PMlag2','NO2-NO2lag1','log((DI+1)/(DIlag1+1))'],ridge_lambda='.01*N; intercept unpenalized',
        coefficient_signs='intercept free, gap>=0, PMchange>=0,NO2change>=0,logDIchange<=0',
        physics_scope='residual coefficient priors, not end-to-end monotonicity or chemical conservation',
        cap='earlier OOF high75 abs residual95th percentile; min20 high else disabled',weights='real high75=8 else1, normalizedmean1',
        risk='real-only prefix classifier, same fold risk head across all augmentation arms and seeds',
        feature_names=NAMES,original_p_uses_only_first26=True,folds=q.prev.FOLDS,seeds=q.prev.SEEDS,arms=q.ARMS,
        annual_guards=dict(high_rmse_max=.95,high_absbias_max=.9,overall_max=1.05,clean_max=1.10,sign_imbalance_not_worse=True),
        near_zero_bias_rule='original absbias<1 then require new absbias nonworse',both_annuals_required=True,
        rank='.6high ratio+.3absolute bias ratio+.1overall ratio; lexical method tie',fallback='uncalibrated',
        no_outer_selection=True,no_test_score=True,old_GAN_qualification_unchanged=True,old_incumbents_replaced=False,
        limits=['exploratory reused validation','same-day rolling observed history','same fitted object does not imply same correction across GAN arms'])
    path=OUT/'protocol_before_fitting.json';serial=json.loads(json.dumps(protocol))
    if path.exists():assert q.prev.read_json(path)['protocol']==serial
    else:q.prev.dump(path,dict(protocol=protocol))
    snapshot=OUT/('code_snapshot_repaired_v2' if (OUT/'implementation_repair.json').exists() else 'code_snapshot');snapshot.mkdir(exist_ok=True)
    for name in ['run_residual_calibration_20261015.py','residual_calibration_models.py','run_quantile_tail_optimization.py','high_concentration_models.py']:
        target=snapshot/name
        if target.exists():assert q.prev.sha(target)==q.prev.sha(ROOT/name)
        else:shutil.copyfile(ROOT/name,target)
    with threadpool_limits(4):
        if args.stage=='inner':oof_stage();inner_stage()
        else:outer_stage()


if __name__=='__main__':main()
