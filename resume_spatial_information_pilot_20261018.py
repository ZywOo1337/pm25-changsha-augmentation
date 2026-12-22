"""One explicit recovery from a post-fit receipt-only NumPy string-max error.

Frozen original source/protocol and first completed model stay byte-identical.
Exactly five remaining fits are performed; the first fit is not repeated.
"""
import time
import run_spatial_information_pilot_20261018 as b
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool


def main():
    O=b.OUT
    assert (O/'training_started.json').exists() and not (O/'run_complete.json').exists()
    assert not (O/'recovery_started.json').exists(),'One explicit recovery only.'
    frozen=b.read(O/'source_hashes.json')
    for p,h in frozen.items():assert b.sha(p)==h,p
    first=O/f'oof/fold_2018/{b.ARMS[1]}'
    assert not (first/'fit_receipt.json').exists()
    first_files={str(p.resolve()):b.sha(p) for p in first.iterdir() if p.is_file()}
    assert set(p.rsplit('\\',1)[-1].rsplit('/',1)[-1] for p in first_files)=={
        'fit_arrays.npz','model.cbm','model.json','effective_parameters.json','learn_metrics.json','predictions.csv'}
    assert len(b.read(first/'model.json')['oblivious_trees'])==1200
    assert len(b.read(first/'learn_metrics.json')['learn']['RMSE'])==1200
    assert not (O/f'oof/fold_2018/{b.ARMS[2]}').exists()
    b.dump(O/'failed_execution.json',dict(recorded_at=b.now(),
        error="numpy UFuncNoLoopError: maximum has no loop for dtype U10, at train_last=str(b['dates'][ti].max())",
        phase='First model and predictions fully saved, before fit receipt and completion log.',
        actual_fits_before_error=1,first_fit_files=first_files,
        repair='Use last sorted date instead of unsupported Unicode ndarray.max; recover completed first fit without refitting.',
        source_protocol_parameters_objective_features_unchanged=True))
    recovery=dict(time=b.now(),original_training_started_sha256=b.sha(O/'training_started.json'),
        original_runner_sha256=b.sha(b.ROOT/'run_spatial_information_pilot_20261018.py'),
        recovery_runner_sha256=b.sha(__file__),first_model_files=first_files,
        planned_remaining_new_fits=5,total_planned_new_fits=6,first_fit_repeated=False)
    b.dump(O/'recovery_started.json',recovery)
    a=b.bank(O/'training_features.npz'); names=b.read(O/'feature_names.json')
    metrics=[];events=[];inventory=[];daily=[]
    for fold,_,_ in b.FOLDS:
        folder=O/f'oof/fold_{fold}'; split=b.bank(folder/'split.npz')
        ti,vi=split['train_positions'],split['validation_positions']
        for arm in b.ARMS:
            dest=folder/arm;X=a[arm]
            if arm!=b.ARMS[0]:
                recovered=fold=='2018' and arm==b.ARMS[1]
                if recovered:
                    with np.load(dest/'fit_arrays.npz',allow_pickle=False) as z:
                        np.testing.assert_array_equal(z['X'],X[ti]);np.testing.assert_array_equal(z['y'],a['y'][ti])
                    seconds=None
                    for p,h in first_files.items():assert b.sha(p)==h,p
                else:
                    assert not dest.exists();dest.mkdir();start=time.perf_counter()
                    np.savez_compressed(dest/'fit_arrays.npz',X=X[ti],y=a['y'][ti],weight=np.ones(len(ti)),feature_names=np.asarray(names[arm]))
                    b.log('fit_started',fold=fold,arm=arm,seed=42,features=X.shape[1],rows=len(ti),recovery_run=True)
                    model=CatBoostRegressor(**b.PARAMS,random_seed=42)
                    model.fit(Pool(X[ti],a['y'][ti],weight=np.ones(len(ti)),feature_names=names[arm]),use_best_model=False,verbose=False)
                    assert model.tree_count_==1200 and set(model.get_evals_result())=={'learn'}
                    model.save_model(str(dest/'model.cbm'));model.save_model(str(dest/'model.json'),format='json')
                    b.dump(dest/'effective_parameters.json',model.get_all_params());b.dump(dest/'learn_metrics.json',model.get_evals_result())
                    raw=model.predict(X[vi])
                    pd.DataFrame(dict(date=a['dates'][vi],observed_pm25=a['y'][vi],observed_lag1=a['lag'][vi],
                        predicted_pm25=np.maximum(raw,0.),unclipped_prediction=raw)).to_csv(dest/'predictions.csv',index=False)
                    seconds=time.perf_counter()-start
                receipt=dict(fold=fold,arm=arm,seed=42,new_fits=1,trees=1200,features=X.shape[1],
                    ntrain=len(ti),nvalidation=len(vi),train_last=str(a['dates'][ti][-1]),
                    validation_passed_to_fit=False,early_stopping=False,best_tree_selection=False,
                    seconds=seconds,catboost_version=b.catboost.__version__,
                    recovered_after_receipt_error=recovered,actual_refits=0)
                b.dump(dest/'fit_receipt.json',receipt);inventory.append(receipt)
                pd.DataFrame(inventory).to_csv(O/'fit_inventory.csv',index=False)
                b.log('fit_receipt_recovered' if recovered else 'fit_completed',**receipt)
            f=pd.read_csv(dest/'predictions.csv',float_precision='round_trip')
            assert f.date.tolist()==a['dates'][vi].tolist()
            np.testing.assert_array_equal(f.observed_pm25,a['y'][vi]);np.testing.assert_array_equal(f.observed_lag1,a['lag'][vi])
            m,ee=b.scoring.scores(a['dates'][vi],a['y'][vi],a['lag'][vi],f.predicted_pm25.to_numpy(),42,arm,'fixed1200')
            metrics.append(dict(fold=fold,arm=arm,seed=42,**m))
            for e in ee:e.update(fold=fold)
            events.extend(ee);f['fold']=fold;f['arm']=arm;daily.append(f)
            pd.DataFrame(metrics).to_csv(O/'fold_metrics.csv',index=False)
    table=pd.DataFrame(metrics);ev=pd.DataFrame(events);df=pd.concat(daily,ignore_index=True)
    ev.to_csv(O/'event_metrics.csv',index=False);df.to_csv(O/'all_daily_predictions.csv',index=False)
    pooled={}
    for arm in b.ARMS:
        pooled[arm]=b.pool_metrics(df[df.arm.eq(arm)],ev[ev.arm.eq(arm)])
        for key in ['n_missed_events','n_false_predicted_events','matched_peak_time_absolute_error_sum','on_time_events']:
            pooled[arm][key]=int(table.loc[table.arm.eq(arm),key].sum())
        nmatch=int(table.loc[table.arm.eq(arm),'n_matched_events'].sum())
        pooled[arm]['matched_peak_time_mae']=pooled[arm]['matched_peak_time_absolute_error_sum']/nmatch if nmatch else None
    b.dump(O/'pooled_metrics.json',pooled);decision=b.screen(table,pooled);b.dump(O/'screening_decision.json',decision)
    for p,h in frozen.items():assert b.sha(p)==h,p
    for p,h in first_files.items():assert b.sha(p)==h,p
    for p,h in b.read(O/'legacy_protection_hashes.json').items():assert b.sha(p)==h,p
    assert b.sha(__file__)==recovery['recovery_runner_sha256']
    b.dump(O/'recovery_complete.json',dict(completed=True,time=b.now(),additional_actual_fits=5,
        total_actual_fits=6,first_model_files_unchanged=True,original_code_protocol_sources_unchanged=True,
        original_error_retained=True,no_parameter_or_data_change=True))
    b.dump(O/'run_complete.json',dict(completed=True,time=b.now(),new_predictor_fits=len(inventory),
        cached_local_baselines=3,new_GAN_fits=0,maximum_numeric_date='2021-02-21',
        old_internal_validation_read=False,outer_evaluation=False,signal_gate=decision['signal_gate'],
        screen_solved=decision['screen_solved'],final_problem_solved=False,adopted=False,
        receipt_error_recovered=True,actual_refits=0))
    b.log('completed',new_fits=len(inventory),signal_gate=decision['signal_gate'],screen_solved=decision['screen_solved'])


if __name__=='__main__':main()
