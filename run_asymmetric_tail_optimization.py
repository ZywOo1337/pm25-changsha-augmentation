"""Fixed underprediction penalty3 versus squared-loss high-risk expert."""
from pathlib import Path
import argparse
import json
import shutil
import run_quantile_tail_optimization as q
from high_concentration_models import ConcentrationRegressor
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits

ROOT = q.ROOT
OUT = ROOT / 'outputs/asymmetric_tail_optimization_20261014'
OBJECTIVE = 'asymmetric_squared_3to1'
PENALTY = 3.


def event(name, **values):
    record = dict(event=name, **values)
    print(json.dumps(record, ensure_ascii=False), flush=True)
    with (OUT/'progress.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False)+'\n')


def selection(table):
    decisions = {}
    comparisons = []
    for fold, (_, _, years) in q.prev.FOLDS.items():
        spec = q.specs()[fold]
        accepted_years = []
        for year in years:
            pair = table[table.year.eq(year) & table.spec_id.eq(spec['id'])].set_index('objective')
            old, new = pair.loc['squared_error'], pair.loc[OBJECTIVE]
            ratios = dict(high_rmse_ratio=float(new.rmse_pollution/old.rmse_pollution),
                high_abs_bias_ratio=float(abs(new.bias_pollution)/max(abs(old.bias_pollution),1e-8)),
                overall_rmse_ratio=float(new.rmse_all/old.rmse_all),
                clean_rmse_ratio=float(new.rmse_clean/old.rmse_clean),
                sign_imbalance_change=float(new.sign_imbalance_pollution-old.sign_imbalance_pollution))
            bias_pass = abs(new.bias_pollution)<=abs(old.bias_pollution) if abs(old.bias_pollution)<1 else ratios['high_abs_bias_ratio']<=.9
            accepted = ratios['high_rmse_ratio']<=.95 and bias_pass and ratios['overall_rmse_ratio']<=1.05 and \
                ratios['clean_rmse_ratio']<=1.10 and ratios['sign_imbalance_change']<=1e-12
            accepted_years.append(accepted)
            comparisons.append(dict(fold=fold,year=year,spec_id=spec['id'],guard_passed=accepted,
                near_zero_original_bias=abs(old.bias_pollution)<1.,absolute_bias_guard_passed=bias_pass,**ratios))
        decisions[fold] = dict(selected_objective=OBJECTIVE if all(accepted_years) else 'squared_error',
            underprediction_penalty=PENALTY if all(accepted_years) else None,
            inner_years=years,spec=spec,all_inner_guards_passed=all(accepted_years))
    pd.DataFrame(comparisons).to_csv(OUT/'inner_comparisons.csv', index=False)
    q.prev.dump(OUT/'inner_selection_frozen.json', dict(decisions=decisions,
        original_spec_fixed=True,only_real_data_used=True,no_outer_data_used=True,no_penalty_search=True,
        both_annual_guards_required=True,protocol_sha256=q.prev.sha(OUT/'protocol_before_fitting.json'),
        metrics_sha256=q.prev.sha(OUT/'inner_metrics.csv')))
    return decisions


def inner_stage():
    from asymmetric_tail_models import fit_asymmetric_tail
    assert not (OUT/'inner_selection_frozen.json').exists()
    assert q.prev.read_json(q.OUT/'inner_complete.json')['completed']
    data = q.data_prefix('2022-02-28')
    records = []
    fits = 0
    for annual in sorted((q.OUT/'inner').glob('year_*')):
        year = int(annual.name.split('_')[1])
        start = pd.Timestamp(f'{year}-03-01')
        end = start+pd.DateOffset(years=1)-pd.Timedelta(days=1)
        train = data.iloc[7:][data.iloc[7:].date.lt(start)]
        validation = data[data.date.between(start,end)]
        source_folders = sorted(annual.glob('*/squared_error'))
        assert source_folders
        reference_blob = joblib.load(source_folders[0]/'predictor.joblib')
        reference = reference_blob['model']
        bank = q.first.FlexibleBank(train,None,q.NAMES,reference.tail.random_state,.25)
        modified,audit = fit_asymmetric_tail(reference,bank.x,bank.y,bank.weights(reference.spec['scheme']),under_penalty=PENALTY)
        fits += 1
        for source in source_folders:
            blob = joblib.load(source/'predictor.joblib')
            mse = blob['model']
            assert joblib.hash(mse.tail)==joblib.hash(reference.tail)
            new = ConcentrationRegressor(mse.base,modified.tail,mse.gate,dict(mse.spec),list(q.NAMES))
            saved = pd.read_csv(source/'predictions.csv',float_precision='round_trip')
            for objective,model in [('squared_error',mse),(OBJECTIVE,new)]:
                folder = OUT/'inner'/f'year_{year}'/mse.spec['id']/objective
                prediction = q.save_predictions(folder,model,q.NAMES,validation)
                if objective=='squared_error':
                    np.testing.assert_array_equal(prediction,saved.predicted_pm25.to_numpy())
                records.append(dict(year=year,spec_id=mse.spec['id'],objective=objective,n_train=len(train),
                    train_end=str(train.date.max().date()),validation_start=str(start.date()),validation_end=str(end.date()),
                    **q.calibrated_metrics(validation.PM25.to_numpy(float),prediction)))
            q.prev.dump(OUT/'inner'/f'year_{year}'/mse.spec['id']/'pairing_audit.json',dict(
                training_X_sha256=q.array_sha(bank.x),training_y_sha256=q.array_sha(bank.y),
                tail_weights_sha256=q.array_sha(bank.weights(mse.spec['scheme'])),
                source_reference=str(source),source_reference_sha256=q.prev.sha(source/'predictor.joblib'),
                actual_route_base_hash=joblib.hash(mse.base),actual_route_gate_hash=joblib.hash(mse.gate),
                new_base_hash=joblib.hash(new.base),new_gate_hash=joblib.hash(new.gate),
                tail_fitting_reference=str(source_folders[0]),shared_fitted_tail_audit=audit))
        pd.DataFrame(records).to_csv(OUT/'inner_metrics.csv',index=False)
        event('inner_year_completed',year=year,new_tail_fits=1)
    assert fits==4
    decisions = selection(pd.DataFrame(records))
    q.prev.dump(OUT/'inner_complete.json',dict(completed=True,new_regressor_fits=fits,new_real_only_gate_fits=0,
        q75_round_MSE_controls_reused=True))
    event('inner_selection_frozen',decisions=decisions)


def outer_stage():
    from asymmetric_tail_models import fit_asymmetric_tail
    frozen=q.prev.read_json(OUT/'inner_selection_frozen.json')
    data=q.prev.load_data()
    rows=[];bins=[];fits=[];pairings=[]
    for fold,(end,val_end,_) in q.prev.FOLDS.items():
        ids=pd.read_csv(q.first.OLD/f'fold_{fold}'/'eligible_training_clusters.csv').endpoint_id.to_numpy(int)
        real=data.iloc[ids];validation=data[data.date.gt(end)&data.date.le(val_end)]
        cache={}
        for seed in q.prev.SEEDS:
            for arm in q.ARMS:
                source=q.old_model_folder(fold,seed,arm)
                blob=joblib.load(source/'predictor.joblib');mse=blob['model']
                assert mse.spec==frozen['decisions'][fold]['spec']
                frame=q.outer_frame(data,fold,seed,arm)
                bank=q.first.FlexibleBank(real,frame,q.NAMES,mse.tail.random_state,.25)
                weights=bank.weights(mse.spec['scheme'])
                key=(arm,joblib.hash(mse));actual_fit=key not in cache
                if actual_fit:
                    new,audit=fit_asymmetric_tail(mse,bank.x,bank.y,weights,under_penalty=PENALTY)
                    cache[key]=(new,audit)
                else:new,audit=cache[key]
                assert joblib.hash(mse.base)==joblib.hash(new.base) and joblib.hash(mse.gate)==joblib.hash(new.gate)
                pairings.append(dict(fold=fold,seed=seed,arm=arm,source=str(source),
                    source_model_sha256=q.prev.sha(source/'predictor.joblib'),X_sha256=q.array_sha(bank.x),
                    y_sha256=q.array_sha(bank.y),weights_sha256=q.array_sha(weights),n_real=len(real),
                    n_generated=bank.n_generated,real_weight_total=float(weights[:len(real)].sum()),
                    synthetic_weight_total=float(weights[len(real):].sum()),synthetic_per_row_weight=.25,
                    base_model_hash=joblib.hash(mse.base),gate_model_hash=joblib.hash(mse.gate),
                    source_tail_hash=joblib.hash(mse.tail),new_tail_hash=joblib.hash(new.tail),
                    fit_seed=mse.tail.random_state,helper_audit=audit))
                fits.append(dict(fold=fold,seed=seed,arm=arm,new_regressor_fits=int(actual_fit),new_gate_fits=0))
                saved=pd.read_csv(source/'predictions.csv',float_precision='round_trip')
                for objective,model in [('squared_error',mse),(OBJECTIVE,new),('training_selected',
                    new if frozen['decisions'][fold]['selected_objective']==OBJECTIVE else mse)]:
                    folder=OUT/f'fold_{fold}'/f'seed_{seed}'/arm/objective
                    prediction=q.save_predictions(folder,model,q.NAMES,validation)
                    if objective=='squared_error':np.testing.assert_array_equal(prediction,saved.predicted_pm25.to_numpy())
                    y=validation.PM25.to_numpy(float)
                    rows.append(dict(fold=fold,seed=seed,arm=arm,objective=objective,n_train=len(real),
                        n_generated=bank.n_generated,selected_objective=frozen['decisions'][fold]['selected_objective'],
                        original_generator_gate_passed=True if arm in ['parent_epoch100','raw_transition'] else None,
                        **q.calibrated_metrics(y,prediction)))
                    for index,(lo,hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                        mask=(y>lo)&(y<=hi);error=prediction[mask]-y[mask]
                        bins.append(dict(fold=fold,seed=seed,arm=arm,objective=objective,bin_index=index,
                            n=int(mask.sum()),rmse=float(np.sqrt(np.mean(error**2))) if len(error) else None,
                            bias=float(error.mean()) if len(error) else None,
                            below_fraction=float(np.mean(error<0)) if len(error) else None))
                pd.DataFrame(rows).to_csv(OUT/'validation_metrics.csv',index=False)
                pd.DataFrame(bins).to_csv(OUT/'concentration_bin_metrics.csv',index=False)
                pd.DataFrame(fits).to_csv(OUT/'fit_counts.csv',index=False)
                q.prev.dump(OUT/'outer_pairing_audits.json',pairings)
                event('outer_arm_completed',fold=fold,seed=seed,arm=arm,actual_fit=actual_fit)
    assert len(rows)==108 and len(bins)==540
    q.prev.dump(OUT/'experiment_complete.json',dict(completed=True,new_GAN_fits=0,GAN_models_reused=18,
        new_inner_regressor_fits=4,new_inner_gate_fits=0,new_outer_regressor_fits=sum(r['new_regressor_fits'] for r in fits),
        new_outer_gate_fits=0,prediction_rows=len(rows),bin_rows=len(bins),old_test_scored=False,
        only_inner_selection=True,existing_validation_is_exploratory=True,old_incumbents_replaced=False))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['inner','outer'],required=True)
    args=parser.parse_args();OUT.mkdir(exist_ok=True)
    protocol=dict(hypothesis='q75 inner reduces bias but may degrade high RMSE or clean days; squared magnitude penalization is a separate fixed test',
        triggered_only_by_q75_inner_results=True,q75_inner_comparisons_sha256=q.prev.sha(q.OUT/'inner_comparisons.csv'),
        fixed_underprediction_penalty=PENALTY,overprediction_penalty=1.,loss='0.5*a*(prediction-observation)^2; a=3 if pred<obs else1',
        changed_component='tail only',altered_HGB_param_names=['loss'],
        same_X_y_real_and_synthetic_weights=True,base_gate_spec_frozen=True,
        inner_MSE_sources='saved chronological q75-round MSE models, no new inner gate or base fits',
        q75_models_not_used_as_controls=True,fixed_original_spec=q.specs(),folds=q.prev.FOLDS,seeds=q.prev.SEEDS,arms=q.ARMS,
        guards_each_annual=dict(high_rmse_ratio_max=.95,high_abs_bias_ratio_max=.9,overall_ratio_max=1.05,
            clean_ratio_max=1.10,sign_imbalance_not_worse=True),near_zero_bias_rule='if original abs bias<1 ug/m3 require new abs bias nonworse',
        both_inner_years_required=True,no_penalty_search=True,outer_never_selects=True,
        fixed_loss_ablation_evaluated_even_if_inner_rejects=True,
        physical_constraints_and_GAN_sets_unchanged=True,synthetic_weight=.25,
        real_weight_scheme='same flat8 mean1, no extra synthetic tail weight',
        no_test_score=True,not_a_new_blind_test=True,old_incumbents_replaced=False,
        implementation='new Python BaseLoss subclass against installed scikit-learn1.7.2, no library patch')
    path=OUT/'protocol_before_fitting.json';serial=json.loads(json.dumps(protocol))
    if path.exists():assert q.prev.read_json(path)['protocol']==serial
    else:q.prev.dump(path,dict(protocol=protocol))
    snapshot=OUT/'code_snapshot';snapshot.mkdir(exist_ok=True)
    for name in ['run_asymmetric_tail_optimization.py','asymmetric_tail_models.py','run_quantile_tail_optimization.py',
        'high_concentration_models.py','run_high_concentration_optimization.py']:
        target=snapshot/name
        if target.exists():assert q.prev.sha(target)==q.prev.sha(ROOT/name)
        else:shutil.copyfile(ROOT/name,target)
    q.prev.dump(OUT/f'runtime_code_sha256_{args.stage}.json',{p.name:q.prev.sha(p) for p in snapshot.iterdir()})
    with threadpool_limits(4):
        if args.stage=='inner':inner_stage()
        else:outer_stage()


if __name__=='__main__':main()
