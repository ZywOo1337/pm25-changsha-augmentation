"""Independent zero-fit audit of the conditional-rise capacity factorial.

The fitting runner and its construction helpers are not imported. Existing
independent source reconstruction, binning and pinball equations are reused.
"""
from pathlib import Path
import argparse
import json
import traceback
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
import audit_context_expansion_predictions_20261016 as P

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/rise_capacity_factorial_20261016'
SOURCE=ROOT/'outputs/density_rise_20261015'
BASELINE=ROOT/'outputs/peak_rise_process_20261016'
ORIGINAL=ROOT/'outputs/class_consistency_20261013'
A=P.A;NAMES=list(A.NAMES);BASE=list(A.BASE);LAG=BASE.index('PM25_lag1');FOLDS=A.FOLDS
CAPACITY={'delta38':dict(min_samples_leaf=20,max_leaf_nodes=15),
          'leaf5_leaves15':dict(min_samples_leaf=5,max_leaf_nodes=15),
          'leaf20_leaves31':dict(min_samples_leaf=20,max_leaf_nodes=31),
          'leaf5_leaves31':dict(min_samples_leaf=5,max_leaf_nodes=31)}
CELLS={mode:('delta',list(range(38))) for mode in CAPACITY}
NEW=('leaf5_leaves15','leaf20_leaves31','leaf5_leaves31');ARMS=('real_only','bootstrap','parent_epoch100')
SOURCES={};P.SOURCES=SOURCES;A.SOURCES=SOURCES;A.core.SOURCES=SOURCES;A.process.SOURCES=SOURCES
track=A.track;js=A.js;csv=A.csv;load=A.load;npz=A.npz;same=A.same
FIT_CHECKS=[];PRED_CHECKS=[]


def parameters(seed,mode='delta38'):
    return dict(max_iter=200,learning_rate=.05,**CAPACITY[mode],
        l2_regularization=1.,early_stopping=False,random_state=seed,loss='quantile',quantile=.75)


def check_training(folder,parent,real,extra,cutoff,seed,source):
    source_path=parent/'fitted_rises/density_y_delta_q75_fit_arrays.npz'
    arrays=A.check_source_arrays(source_path,real,extra,cutoff)
    old=js(parent/'fitted_rises/training_audit.json')
    old_fit=js(parent/'fitted_rises/density_y_delta_q75_fit_audit.json')
    assert old['train_end']==cutoff and old['fit_seed']==seed
    assert old_fit['full_weights_sha256']==A.core.array_sha(arrays['changed_full_weights'])
    for key,name in [('full_x38','full_x38_sha256'),('full_x26','full_x26_sha256'),
                     ('full_y','full_y_sha256'),('full_delta','full_delta_sha256'),
                     ('rise_mask','rise_mask_sha256'),('context_id','context_id_sha256')]:
        assert A.core.array_sha(arrays[key])==old[name]
    copied=folder/'source_fit_arrays.npz'
    assert A.core.sha(track(copied))==A.core.sha(source_path)
    shared=js(folder/'training_audit.json')
    assert Path(shared['source_npz_path']).resolve()==source_path.resolve()
    assert shared['source_npz_sha256']==A.core.sha(source_path)
    assert shared['fit_seed']==seed and shared['train_end']==cutoff
    assert shared['n_real']==len(real) and shared['n_generated']==(0 if extra is None else len(extra))
    assert shared['frozen_hashes']==A.frozen_hashes(source)
    for key,value in arrays.items():assert shared['all_array_sha256'][key]==A.core.array_sha(value)
    x,y,delta,mask,w=(arrays[k] for k in ('full_x38','full_y','full_delta','rise_mask','changed_full_weights'))
    same(delta,y-x[:,LAG]);same(mask,delta>0)
    assert shared['n_rise']==int(mask.sum())
    models={}
    for mode in NEW:
        target,columns=CELLS[mode]
        xx=x[mask][:,columns];yy=(y if target=='endpoint' else delta)[mask];ww=w[mask]
        audit=js(folder/f'{mode}_fit_audit.json');model=load(folder/f'{mode}.joblib')
        assert audit['mode']==mode and audit['target']==target and audit['columns']==columns
        assert audit['feature_names']==[NAMES[i] for i in columns]
        assert audit['parameters']==parameters(seed,mode) and audit['actual_new_rise_fits']==1
        assert audit['fit_seed']==seed and audit['frozen_hashes']==A.frozen_hashes(source)
        assert audit['source_npz_sha256']==A.core.sha(source_path)
        for key,value in [('fit_X',xx),('fit_y',yy),('fit_weight',ww)]:
            assert audit[key+'_sha256']==A.core.array_sha(value)
        same(audit['fit_weight_sum'],ww.sum())
        assert type(model) is HistGradientBoostingRegressor
        assert model.n_features_in_==len(columns) and model.n_iter_==200
        assert len(model._predictors)==200 and model.n_trees_per_iteration_==1
        assert not model.warm_start and not model.do_early_stopping_
        for key,value in parameters(seed,mode).items():assert model.get_params()[key]==value
        leaf_counts=[];leaf_sizes=[]
        for stage in model._predictors:
            assert len(stage)==1
            nodes=stage[0].nodes;is_leaf=nodes['is_leaf'].astype(bool)
            sizes=nodes['count'][is_leaf]
            assert len(sizes)<=CAPACITY[mode]['max_leaf_nodes']
            assert (sizes>=CAPACITY[mode]['min_samples_leaf']).all() and sizes.sum()==len(yy)
            leaf_counts.append(len(sizes));leaf_sizes.extend(sizes.tolist())
        baseline_error=same(model._baseline_prediction.ravel()[0],A.quantile(yy,ww,.75),1e-10)
        bin_error=A.check_bins(model,xx)
        leaf_error,leaves=A.check_pinball_leaves(model,xx,yy,ww)
        FIT_CHECKS.append(dict(folder=str(folder),mode=mode,fit_seed=seed,dimension=len(columns),
            exact_source_rows_weights_delta_rise_mask_and_target=True,
            weighted_q75_baseline_abs_error=baseline_error,all_bin_threshold_max_abs_error=bin_error,
            first5_pinball_leaf_max_abs_error=leaf_error,first5_leaves=leaves))
        FIT_CHECKS[-1].update(capacity=CAPACITY[mode],
            actual_maximum_leaves_per_tree=max(leaf_counts),
            trees_using_full_leaf_budget=int((np.asarray(leaf_counts)==CAPACITY[mode]['max_leaf_nodes']).sum()),
            actual_minimum_leaf_rows=min(leaf_sizes),
            leaves_using_minimum_row_budget=int((np.asarray(leaf_sizes)==CAPACITY[mode]['min_samples_leaf']).sum()))
        models[mode]=model
    return models,arrays


def check_prediction(folder,mode,val,source_path,models,model_paths):
    blob=load(folder/'predictor.joblib');model=blob['model'];saved=csv(folder/'predictions.csv')
    target,columns=CELLS[mode]
    assert blob['feature_names']==NAMES and blob['mode']==mode and blob['task']=='same_day'
    assert not blob['formally_adopted'] and blob['source_referenced_not_standalone']
    assert model.feature_names==NAMES and model.base_names==BASE and model.columns==columns
    assert model.target==target and model.mode==mode
    assert Path(model.source_path).resolve()==source_path.resolve()
    assert model.source_sha256==A.core.sha(source_path)
    assert Path(model.rise_path).resolve()==Path(model_paths[mode]).resolve()
    assert model.rise_sha256==A.core.sha(model.rise_path)
    assert A.core.semantic_hash(model.rise)==A.core.semantic_hash(models[mode])
    x=val[NAMES].to_numpy(float);lag=x[:,LAG]
    same(saved.date,val.context_date);same(saved.observed_pm25,val.PM25);same(saved.observed_lag1,lag)
    source=load(source_path)['model'];ref=source.predict_details(x)
    learner=models[mode].predict(x[:,columns])
    raw_up=learner if target=='delta' else learner-lag
    up=np.maximum(0.,raw_up);p=ref['rise_probability']
    raw=lag+p*raw_up-(1-p)*ref['raw_nonrise_magnitude']
    before_floor=lag+p*up-(1-p)*ref['nonrise_magnitude'];tail=np.maximum(0.,before_floor)
    prediction=ref['base_prediction']+ref['mixing_fraction']*(tail-ref['base_prediction'])
    expected=dict(ref)
    expected.update(predicted_pm25=prediction,tail_prediction=tail,raw_tail_prediction=raw,
        raw_phase_tail_prediction=raw,phase_tail_prediction=tail,raw_rise_magnitude=raw_up,
        rise_magnitude=up,rise_floor_applied=raw_up<0,predicted_tail_increment=tail-lag,
        phase_predicted_increment=tail-lag,phase_q75_prediction=prediction,correction_weight=np.ones(len(x)),
        correction_before_shrink=prediction-ref['original_prediction'],
        correction_after_shrink=prediction-ref['original_prediction'],tail_floor_applied=np.zeros(len(x),bool),
        phase_tail_floor_applied=before_floor<0,phase_weight_used=p.copy(),
        source_density_raw_rise_magnitude=ref['raw_rise_magnitude'].copy(),
        rise_learner_prediction=learner,implied_rise_endpoint=lag+raw_up)
    actual=model.predict_details(x)
    assert actual.keys()==expected.keys()
    for key,value in expected.items():
        same(saved[key],value);same(actual[key],value)
    same(model.predict(x),prediction)
    for key,component in zip(('predicted_pm25','base_prediction','tail_prediction','gate_probability','mixing_fraction'),model.predict_components(x)):
        same(component,expected[key])
    assert np.isfinite(prediction).all() and (prediction>=0).all()
    PRED_CHECKS.append(dict(folder=str(folder),mode=mode,n=len(val),
        all_reload_details_and_independent_delta_soft_formula_exact=True,
        rise_floor_count=int((raw_up<0).sum())))
    return prediction


def smoke():
    assert all(target=='delta' and columns==list(range(38)) for target,columns in CELLS.values())
    for mode in CELLS:
        differences={k for k in parameters(42) if parameters(42)[k]!=parameters(42,mode)[k]}
        assert differences<={'min_samples_leaf','max_leaf_nodes'}
    path=SOURCE/'fold_main/seed_42/real_only/fitted_rises/density_y_delta_q75_fit_arrays.npz'
    z=npz(path);mask=z['full_delta']>0
    same(mask,z['rise_mask']);x=z['full_x38'];lag=x[:,LAG]
    same(z['full_y']-lag,z['full_delta'])
    assert x[mask].shape==(int(mask.sum()),38)
    return dict(verified=True,new_fits=0,GAN_forward_calls=0,outer_numeric_inputs_read=False,
        capacity_cells=CAPACITY,same38_positive_delta_target_weight_source=True)


def main():
    assert OUT.is_dir() and js(OUT/'experiment_complete.json')['completed']
    assert not (OUT/'integrity_audit.json').exists(),'Refusing audit overwrite'
    track(__file__);track(A.__file__);track(P.__file__)
    complete=js(OUT/'experiment_complete.json')
    assert complete['actual_new_rise_regressor_fits']==63 and complete['actual_fit_bundles']==21
    assert complete['prediction_collections']==108 and complete['baseline_collections_exactly_reproduced']==27
    assert complete['new_GAN_fits']==complete['new_generated_rows']==complete['new_classifier_base_gate_nonrise_fits']==0
    assert complete['no_selection'] and complete['no_incumbent_replacement'] and complete['no_test_read_or_scoring']
    protocol=js(OUT/'protocol_before_fitting.json')
    assert protocol['new_cells']==list(NEW) and protocol['cells']==CAPACITY
    assert protocol['base_parameters']=={k:v for k,v in parameters(42).items() if k!='random_state'}
    assert protocol['changed_parameters_only']==['min_samples_leaf','max_leaf_nodes']
    assert protocol['training_target']=='full_delta[rise_mask]'
    assert protocol['input_columns']==list(range(38)) and protocol['feature_names']==NAMES
    assert protocol['same_X38_delta_positive_mask_density_weights_all_cells']
    assert protocol['no_inner_or_outer_method_selection'] and protocol['no_incumbent_replacement']
    for prior in (SOURCE,BASELINE):
        prior_audit=js(prior/'integrity_audit.json');assert prior_audit['verified'] and prior_audit['status']=='passed'
    integrity=js(OUT/'source_integrity_after.json');assert integrity['unchanged']
    for path,digest in integrity['source_sha256'].items():assert A.core.sha(track(path))==digest
    for path,digest in js(OUT/'code_snapshot_hashes.json').items():
        assert A.core.sha(path)==digest and A.core.sha(OUT/'code_snapshot'/Path(path).name)==digest
    fits=csv(OUT/'fit_counts.csv');assert len(fits)==63 and fits.actual_new_rise_fits.eq(1).all()
    assert set(fits['mode'])==set(NEW) and fits.model_path.is_unique
    assert fits.source_npz_path.nunique()==21
    metrics=csv(OUT/'validation_metrics.csv');assert len(metrics)==108
    assert not metrics[['fold','seed','arm','mode']].duplicated().any()
    pairings=js(OUT/'pairing_audits.json');assert len(pairings)==27
    assert sum(p['actual_new_rise_fits'] for p in pairings)==63
    assert not (OUT/'inner_selection_frozen.json').exists() and not (OUT/'inner').exists()
    data=A.core.load_data('2023-08-31');physical=[];aliases=0;baseline_checks=0;metric_error=0.
    for fold,(cutoff,val_end,_) in FOLDS.items():
        inv=csv(ORIGINAL/f'fold_{fold}/eligible_training_clusters.csv');ids=inv.endpoint_id.to_numpy(int)
        real=A.process.frame38(data.iloc[ids],data,ids)
        v0=data.loc[data.date.gt(cutoff)&data.date.le(val_end)]
        val=A.process.frame38(v0,data,v0.index.to_numpy(int));assert val.context_date.max()<='2023-08-31'
        A.process.input_file(OUT/f'fold_{fold}/validation_inputs.csv',val,data)
        assert A.core.sha(OUT/f'fold_{fold}/validation_inputs.csv')==A.core.sha(track(SOURCE/f'fold_{fold}/validation_inputs.csv'))
        quota=js(ORIGINAL/f'fold_{fold}/quota_capped_inverse.json')
        prep=js(ORIGINAL/f'fold_{fold}/fold_preprocessing.json')
        centers=csv(ORIGINAL/f'fold_{fold}/cluster_centers.csv')
        real_models=None;real_arrays=None;real_predictions=None
        fast=float(np.quantile((real.PM25-real.PM25_lag1).loc[real.PM25.gt(real.PM25_lag1)],.9))
        for seed in (42,2026,3407):
            for arm in ARMS:
                parent=SOURCE/f'fold_{fold}/seed_{seed}/{arm}'
                actual_seed=42 if arm=='real_only' else seed
                actual_parent=SOURCE/f'fold_{fold}/seed_{actual_seed}/{arm}'
                source_path=parent/'density_y_delta_q75/predictor.joblib';source=load(source_path)['model']
                dest=OUT/f'fold_{fold}/seed_{seed}/{arm}'
                pairing=next(p for p in pairings if p['fold']==fold and p['seed']==seed and p['arm']==arm)
                assert pairing['fit_seed']==actual_seed and pairing['frozen_hashes']==A.frozen_hashes(source)
                assert Path(pairing['source_training_parent']).resolve()==actual_parent.resolve()
                assert Path(pairing['source_density_model']).resolve()==source_path.resolve()
                extra=A.core.generated(data,fold,actual_seed,arm,cutoff)
                if extra is not None:
                    extra=A.process.frame38(extra,data,extra.context_id.to_numpy(int))
                    if arm=='parent_epoch100':
                        quality=A.core.physical_quality(extra,data.loc[data.date.le(cutoff)],quota['total'])
                        A.core.check_numbers(quality,js(parent/'generator_quality.json'));assert quality['passed']
                        same(A.core.classify(extra,prep['selection']['selected'],centers,prep['clustering']),extra.assigned_cluster.to_numpy(int))
                        counts=np.bincount(extra.requested_cluster.to_numpy(int),minlength=len(quota['quotas']))
                        same(counts,np.asarray(quota['quotas']));assert (counts<=3*np.asarray(quota['ap_counts'])).all()
                        physical.append(dict(fold=fold,seed=seed,AP_and_original_physics_unchanged=True,**quality))
                reused=arm=='real_only' and seed!=42
                assert pairing['cache_reused']==reused and pairing['actual_new_rise_fits']==(0 if reused else 3)
                if reused:
                    aliases+=1;assert not (dest/'fitted_rises').exists()
                    models,arrays=real_models,real_arrays
                else:
                    models,arrays=check_training(dest/'fitted_rises',actual_parent,real,extra,cutoff,actual_seed,source)
                    baseline_path=BASELINE/f'fold_{fold}/seed_{actual_seed}/{arm}/fitted_rises/rise_q75_38.joblib'
                    models['delta38']=load(baseline_path)
                    if arm=='real_only':real_models,real_arrays=models,arrays
                model_paths=pairing['rise_model_paths'];assert set(model_paths)==set(CELLS)
                assert Path(model_paths['delta38']).resolve()==(BASELINE/f'fold_{fold}/seed_{actual_seed}/{arm}/fitted_rises/rise_q75_38.joblib').resolve()
                group=metrics[metrics.fold.eq(fold)&metrics.seed.eq(seed)&metrics.arm.eq(arm)]
                assert len(group)==4 and set(group['mode'])==set(CELLS)
                predictions={}
                for mode in CELLS:
                    row=group[group['mode'].eq(mode)].iloc[0]
                    assert Path(row.predictions_path).resolve()==(dest/mode/'predictions.csv').resolve()
                    assert row.target==CELLS[mode][0] and row.rise_dimension==len(CELLS[mode][1])
                    assert row.min_samples_leaf==CAPACITY[mode]['min_samples_leaf'] and row.max_leaf_nodes==CAPACITY[mode]['max_leaf_nodes']
                    assert row.n_real==len(real) and row.n_generated==(0 if extra is None else len(extra))
                    p=check_prediction(dest/mode,mode,val,source_path,models,model_paths)
                    predictions[mode]=p
                    mm=P.independent_metrics(val,p,fast)
                    metric_error=max(metric_error,A.core.check_numbers({k:v for k,v in mm.items() if k in row},row))
                    if mode=='delta38':
                        old=csv(BASELINE/f'fold_{fold}/seed_{seed}/{arm}/rise_q75_38_soft/predictions.csv')
                        same(old.date,val.context_date);same(old.observed_pm25,val.PM25);same(old.predicted_pm25,p)
                        baseline_checks+=1
                if arm=='real_only':
                    if real_predictions is None:real_predictions=predictions
                    else:
                        for mode in CELLS:same(predictions[mode],real_predictions[mode])
                print(f'Rise-capacity audit passed {fold}/{seed}/{arm}: capacity, histories, weights and 4 predictions.',flush=True)
    assert len(FIT_CHECKS)==63 and len(PRED_CHECKS)==108 and len(physical)==9 and aliases==6 and baseline_checks==27
    assert len(list(OUT.glob('fold_*/seed_*/*/fitted_rises/*_fit_audit.json')))==63
    assert len(list(OUT.glob('fold_*/seed_*/*/*/predictor.joblib')))==108
    expected_models={str(Path(r['folder'])/(r['mode']+'.joblib')) for r in FIT_CHECKS}
    assert {str(Path(x)) for x in fits.model_path}==expected_models
    progress=[json.loads(s) for s in track(OUT/'progress.jsonl').read_text(encoding='utf-8').splitlines()]
    fitted=[x for x in progress if x['event']=='rise_fitted']
    assert len(fitted)==63 and [x['cumulative_fits'] for x in fitted]==list(range(1,64))
    assert len([x for x in progress if x['event']=='arm_complete'])==27
    assert progress[-1]['event']=='experiment_complete'
    assert all(A.core.sha(p)==h for p,h in SOURCES.items())
    result=dict(verified=True,status='passed',new_fits_by_audit=0,GAN_forward_calls_by_audit=0,
        actual_new_rise_fits=63,actual_training_bundles=21,predictions_verified=108,
        all_original_source_NPZ_bytecopies_and_training_rows_weights_masks_exact=True,
        all_fixed_delta_targets_38_inputs_and_capacity_only_parameter_changes_verified=True,
        all_q75_baselines_38_bins_and_first5_pinball_leaves_verified=True,
        all_200_tree_leaf_budgets_minimum_rows_and_leaf_count_sums_verified=True,
        all_frozen_nuisance_components_and_independent_soft_phase_formula_exact=True,
        old_delta38_predictions_exactly_reproduced=baseline_checks,real_only_shared_seed42_aliases=aliases,
        original_9_GAN_physics_AP_and_quotas_recomputed=True,metrics_max_abs_error=metric_error,
        no_method_selection_or_incumbent_replacement=True,no_numeric_parse_after_20230831=True,
        existing_validation_is_exploratory=True,source_snapshots_unchanged=True,
        fit_checks=FIT_CHECKS,prediction_checks=PRED_CHECKS,physical_checks=physical,
        source_sha256=SOURCES,auditor_script_sha256=A.core.sha(__file__))
    (OUT/'integrity_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_sha256','fit_checks','prediction_checks','physical_checks')},ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    with threadpool_limits(4):
        if args.smoke:print(json.dumps(smoke(),ensure_ascii=False,indent=2))
        else:main()
