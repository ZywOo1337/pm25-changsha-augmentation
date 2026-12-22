"""Independent zero-fit audit of the separately self-qualified GAN exploration."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
import audit_context_expansion_predictions_20261016 as P

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'outputs/context_expansion_screened_20261016'
OUT=RUN/'unpaired_GAN_exploration'
SOURCE=ROOT/'outputs/density_rise_20261015'
OLD=ROOT/'outputs/class_consistency_20261013'
A=P.A;NAMES=P.NAMES;BASE=P.BASE;FULL=P.FULL;LAG=P.LAG;FOLDS=P.FOLDS
SOURCES={};P.SOURCES=SOURCES;A.SOURCES=SOURCES;A.core.SOURCES=SOURCES;A.process.SOURCES=SOURCES
track=A.track;js=A.js;csv=A.csv;load=A.load;npz=A.npz;same=A.same


def run():
    assert OUT.is_dir() and js(OUT/'experiment_complete.json')['completed']
    assert not (OUT/'integrity_audit.json').exists(),'Refusing overwrite'
    track(__file__);track(P.__file__);track(A.__file__)
    generation_audit=js(RUN/'generation_integrity_audit.json')
    assert generation_audit['verified'] and generation_audit['status']=='passed'
    paired=js(RUN/'prediction/experiment_complete.json')
    assert paired['actual_new_rise_regressor_fits']==0
    complete=js(OUT/'experiment_complete.json')
    assert not complete['paired_experiment_success'] and complete['no_invalid_donor_fits']
    assert complete['no_new_generation'] and complete['new_GAN_fits']==0
    protocol=js(OUT/'protocol_before_fitting.json')
    assert protocol['dimension']==26 and protocol['generated_per_row_weight']==.25
    assert protocol['fixed_head']['loss']=='quantile' and protocol['fixed_head']['quantile']==.75
    assert protocol['no_inner_selection'] and protocol['no_outer_selection'] and protocol['no_effective_rise_mass_renormalization']
    integrity=js(OUT/'source_integrity_after.json');assert integrity['unchanged']
    for path,digest in integrity['source_sha256'].items():assert A.core.sha(track(path))==digest
    for path,digest in js(OUT/'code_snapshot_hashes.json').items():
        assert A.core.sha(path)==digest and A.core.sha(OUT/'code_snapshot'/Path(path).name)==digest
    frozen=js(OUT/'eligibility_frozen_before_fitting.json')
    assert frozen['before_outer_numeric_inputs_read'] and frozen['no_performance_based_selection']
    assert frozen['eligibility_csv_sha256']==A.core.sha(OUT/'all9_generation_eligibility.csv')
    recorded=csv(OUT/'all9_generation_eligibility.csv');assert len(recorded)==9
    eligible=[];training={};eligibility_checks=[]
    # Eligibility is independently rebuilt exclusively from training prefixes
    # and the already generated arrays before any outer target is read here.
    for fold,(cutoff,_,_) in FOLDS.items():
        data=A.core.load_data(cutoff);training[fold]=data
        for seed in (42,2026,3407):
            parent=RUN/f'generation/fold_{fold}/seed_{seed}'
            q=js(parent/'paired_quality.json');frame=csv(parent/'context_gan/generated.csv')
            frame[FULL]=frame[FULL].astype(np.float32)
            saved=npz(parent/'paired_accepted_arrays.npz');same(frame[FULL].to_numpy(np.float32),saved['gan_full21'])
            same(frame.context_id,saved['context_id']);same(frame.slot_id,saved['slot_id'])
            if len(frame):
                actual=A.core.physical_quality(frame,data,q['requested_total'])
                A.core.check_numbers(actual,q['quality']['context_gan'])
            else:actual=dict(passed=False)
            ok=bool(len(frame)==q['requested_total'] and actual['passed'])
            rr=recorded[recorded.fold.eq(fold)&recorded.seed.eq(seed)];assert len(rr)==1;rr=rr.iloc[0]
            assert bool(rr.own_GAN_qualified)==ok and rr.n_generated==len(frame) and rr.requested_total==q['requested_total']
            assert bool(rr.paired_qualified)==q['paired_qualified']
            assert bool(rr.matched_donor_qualified)==q['quality']['context_donor']['passed']
            same(rr.corr_pm_di,actual['corr_pm_di']);same(rr.corr_pm_ri_proxy,actual['corr_pm_ri_proxy'])
            if ok:eligible.append([fold,seed])
            eligibility_checks.append(dict(fold=fold,seed=seed,own_GAN_qualified=ok,
                n_generated=len(frame),requested=q['requested_total'],independent_old_physics_recomputed=True))
    assert eligible==frozen['eligible']
    assert len(eligible)==complete['qualified_GAN_sets']
    fits=csv(OUT/'fit_counts.csv');assert len(fits)==len(eligible)==complete['actual_new_rise_regressor_fits']
    assert fits.new_fits.eq(1).all()
    print(f'Independent all9 eligibility rebuilt: {len(eligible)} self-qualified G pools; no outer inputs read yet.',flush=True)
    data=A.core.load_data('2023-08-31')
    metrics=csv(OUT/'validation_metrics.csv');assert len(metrics)==2*len(eligible)==complete['saved_prediction_collections']
    fit_checks=[];prediction_checks=[]
    for fold,seed in eligible:
        cutoff,val_end,_=FOLDS[fold]
        parent=SOURCE/f'fold_{fold}/seed_{seed}/parent_epoch100'
        source_path=parent/'density_y_delta_q75/predictor.joblib';source=load(source_path)['model']
        old=npz(parent/'fitted_rises/density_y_delta_q75_fit_arrays.npz')
        oldaudit=js(parent/'fitted_rises/training_audit.json')
        oldweights=js(parent/'fitted_rises/density_y_delta_q75_fit_audit.json')
        assert oldweights['full_weights_sha256']==A.core.array_sha(old['changed_full_weights'])
        inv=csv(OLD/f'fold_{fold}/eligible_training_clusters.csv');ids=inv.endpoint_id.to_numpy(int)
        real=A.process.frame38(data.iloc[ids],data,ids);nr=len(real)
        assert oldaudit['n_real']==nr and oldaudit['train_end']==cutoff
        same(old['full_x38'][:nr],real[NAMES].to_numpy(float));same(old['full_y'][:nr],real.PM25)
        genparent=RUN/f'generation/fold_{fold}/seed_{seed}'
        frame=csv(genparent/'context_gan/generated.csv');frame[FULL]=frame[FULL].astype(np.float32)
        cids=frame.context_id.to_numpy(int)
        for name in A.core.HISTORY:frame[name]=data.iloc[cids][name].to_numpy(float)
        extra=A.process.frame38(frame,data,cids);assert extra.context_date.le(cutoff).all()
        folder=OUT/f'fold_{fold}/seed_{seed}/context_gan'
        A.process.input_file(folder/'generated_training.csv',extra,data,generated=True)
        x=np.vstack([old['full_x38'][:nr],extra[NAMES].to_numpy(float)])
        y=np.r_[old['full_y'][:nr],extra.PM25.to_numpy(float)]
        delta=y-x[:,LAG];mask=delta>0;w=np.r_[old['changed_full_weights'][:nr],np.full(len(extra),.25)]
        expected=dict(full_x38=x,full_x26=x[:,:26],full_y=y,full_delta=delta,rise_mask=mask,
            full_weights=w,context_id=np.r_[old['context_id'][:nr],cids])
        actual=npz(folder/'fitted_rise/fit_arrays.npz');assert set(actual)==set(expected)
        for key,value in expected.items():same(actual[key],value)
        audit=js(folder/'fitted_rise/training_audit.json')
        params=dict(max_iter=200,learning_rate=.05,max_leaf_nodes=15,min_samples_leaf=20,
            l2_regularization=1.,early_stopping=False,random_state=seed,loss='quantile',quantile=.75)
        assert audit['parameters']==params and audit['arm']=='qualified_context_gan'
        assert audit['source_model_sha256']==A.core.sha(source_path)
        assert audit['source_training_arrays_sha256']==A.core.sha(parent/'fitted_rises/density_y_delta_q75_fit_arrays.npz')
        frozen_expected={k:v for k,v in A.frozen_hashes(source).items() if k not in ('source_density_rise','whole_source_density')}
        assert audit['frozen_components']==frozen_expected
        for key,value in [('full_x38',x),('full_y',y),('full_delta',delta),('rise_mask',mask),
            ('full_weight',w),('fit_x',x[mask,:26]),('fit_y',delta[mask]),('fit_weight',w[mask])]:
            assert audit[key+'_sha256']==A.core.array_sha(value)
        A.core.check_numbers(dict(n_real=nr,n_generated=len(extra),n_generated_rise=int(mask[nr:].sum()),
            generated_total_weight=.25*len(extra),generated_rise_weight=.25*int(mask[nr:].sum()),
            fit_weight_sum=float(w[mask].sum()),fit_effective_sample_size=float(w[mask].sum()**2/np.sum(w[mask]**2))),audit)
        rise=load(folder/'fitted_rise/rise.joblib')
        assert type(rise) is HistGradientBoostingRegressor and rise.n_features_in_==26 and rise.n_iter_==200
        assert not rise.warm_start and not rise.do_early_stopping_
        for key,value in params.items():assert rise.get_params()[key]==value
        baseline=same(rise._baseline_prediction.ravel()[0],A.quantile(delta[mask],w[mask],.75),1e-10)
        bins=A.check_bins(rise,x[mask,:26]);leaf_error,leaves=A.check_pinball_leaves(rise,x[mask,:26],delta[mask],w[mask])
        fit_checks.append(dict(fold=fold,seed=seed,inputs_labels_masks_real_and_fake_weights_exact=True,
            baseline_abs_error=baseline,bin_threshold_max_abs_error=bins,first5_pinball_leaf_max_abs_error=leaf_error,
            first5_leaves=leaves,positive_fake_rows=int(mask[nr:].sum()),positive_fake_weight=.25*int(mask[nr:].sum())))
        v0=data.loc[data.date.gt(cutoff)&data.date.le(val_end)]
        val=A.process.frame38(v0,data,v0.index.to_numpy(int));xv=val[NAMES].to_numpy(float)
        model=load(folder/'predictor/predictor.joblib')['model']
        assert model.mode=='qualified_context_gan' and model.dimension==26 and model.quantile==.75 and model.route=='soft'
        assert model.source_sha256==A.core.sha(source_path) and model.rise_sha256==A.core.sha(folder/'fitted_rise/rise.joblib')
        assert A.core.semantic_hash(model.rise)==A.core.semantic_hash(rise)
        pred=csv(folder/'predictor/predictions.csv');same(pred.date,val.context_date);same(pred.observed_pm25,val.PM25)
        details=model.predict_details(xv)
        for key,value in details.items():same(pred[key],value)
        ref=source.predict_details(xv);raw_up=rise.predict(xv[:,:26]);lag=val.PM25_lag1.to_numpy(float)
        tail=np.maximum(0.,lag+ref['rise_probability']*np.maximum(0.,raw_up)-(1-ref['rise_probability'])*ref['nonrise_magnitude'])
        prediction=ref['base_prediction']+ref['mixing_fraction']*(tail-ref['base_prediction'])
        same(pred.predicted_pm25,prediction)
        for key in ('rise_probability','raw_nonrise_magnitude','nonrise_magnitude','base_prediction',
                    'gate_probability','mixing_fraction','original_prediction'):same(pred[key],ref[key])
        oldpred=csv(source_path.parent/'predictions.csv')
        for key,value in ref.items():same(oldpred[key],value)
        fast=float(np.quantile(old['full_delta'][:nr][old['full_delta'][:nr]>0],.9))
        group=metrics[metrics.fold.eq(fold)&metrics.seed.eq(seed)];assert len(group)==2
        for arm,values in [('old_GAN_matched',oldpred.predicted_pm25.to_numpy(float)),('qualified_context_gan',prediction)]:
            row=group[group.arm.eq(arm)];assert len(row)==1;row=row.iloc[0]
            assert row.new_fits==int(arm=='qualified_context_gan')
            A.core.check_numbers({k:v for k,v in P.independent_metrics(val,values,fast).items() if k in row},row)
            prediction_checks.append(dict(fold=fold,seed=seed,arm=arm,independent_predictions_and_metrics_verified=True))
        print(f'Self-qualified GAN audit passed {fold}/{seed}: frozen nuisance and rise-only fit.',flush=True)
    for fold in FOLDS:
        for seed in (42,2026,3407):
            if [fold,seed] not in eligible:assert not (OUT/f'fold_{fold}/seed_{seed}').exists()
    assert not list(OUT.glob('fold_*/seed_*/context_donor'))
    assert len(fit_checks)==len(eligible) and len(prediction_checks)==2*len(eligible)
    assert all(A.core.sha(path)==digest for path,digest in SOURCES.items())
    result=dict(verified=True,status='passed',new_fits_by_audit=0,GAN_forward_calls_by_audit=0,
        actual_new_rise_fits=len(eligible),all9_own_GAN_quality_and_eligibility_states_verified=True,
        eligibility_reconstructed_before_outer_numeric_reads=True,eligible=eligible,
        all_real_blocks_and_density_weights_exact=True,all_generated_histories_float32_values_masks_and_point25_weights_exact=True,
        all_q75_baselines_26bins_and_first5_pinball_leaves_verified=True,
        all_frozen_nuisance_components_preserved=True,all6_same_seed_new_old_predictions_and_metrics_verified=True,
        paired_experiment_still_failed=True,no_invalid_donor_models_fitted=True,
        no_old_test_numeric_parse_after_20230831=True,source_snapshots_unchanged=True,
        single_eligible_seed_per_fold_not_three_repeats=True,existing_validation_is_exploratory=True,
        eligibility_checks=eligibility_checks,fit_checks=fit_checks,prediction_checks=prediction_checks,
        source_sha256=SOURCES,auditor_script_sha256=A.core.sha(__file__))
    (OUT/'integrity_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_sha256','eligibility_checks','fit_checks','prediction_checks')},ensure_ascii=False,indent=2))


if __name__=='__main__':
    with threadpool_limits(4):run()
