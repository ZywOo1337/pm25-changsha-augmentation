"""Zero-fit downstream audit for a jointly gated context-expansion experiment."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
import joblib
from threadpoolctl import threadpool_limits
import audit_peak_rise_process_20261016 as A

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'outputs/density_rise_20261015'
OLD=ROOT/'outputs/class_consistency_20261013'
BASE=list(A.BASE);NAMES=list(A.NAMES);FULL=list(A.core.FULL);LAG=BASE.index('PM25_lag1')
FOLDS=A.FOLDS
SOURCES={};A.SOURCES=SOURCES;A.core.SOURCES=SOURCES;A.process.SOURCES=SOURCES
track=A.track;js=A.js;csv=A.csv;load=A.load;npz=A.npz;same=A.same
NEW=('context_donor','context_gan');CONTROLS=('real_only','bootstrap','parent_epoch100')


def independent_metrics(frame,p,fast):
    y=frame.PM25.to_numpy(float);delta=y-frame.PM25_lag1.to_numpy(float)
    mm=A.core.metrics(y,p)
    for name,mask in [('high_rise',(y>75)&(delta>0)),('high_fall',(y>75)&(delta<0)),
                      ('high_fast',(y>75)&(delta>=fast))]:
        e=p[mask]-y[mask]
        mm['n_'+name]=int(mask.sum())
        mm['rmse_'+name]=float(np.sqrt(np.mean(e**2))) if len(e) else None
        mm['bias_'+name]=float(e.mean()) if len(e) else None
    peak,maximum=int(np.argmax(y)),int(np.argmax(p))
    mm.update(peak_date=frame.context_date.iloc[peak],peak_observed=float(y[peak]),
        peak_prediction=float(p[peak]),maximum_prediction=float(p[maximum]),
        maximum_prediction_date=frame.context_date.iloc[maximum],observed_at_maximum_prediction=float(y[maximum]),
        global_peak_date_offset_days=int((pd.Timestamp(frame.context_date.iloc[maximum])-pd.Timestamp(frame.context_date.iloc[peak])).days),
        false_alarm_count=int(((p>75)&(y<=75)).sum()),missed_high_count=int(((p<=75)&(y>75)).sum()))
    return mm


def run(run_root):
    run_root=Path(run_root).resolve();out=run_root/'prediction';gen=run_root/'generation'
    assert run_root.parent==ROOT/'outputs'
    assert run_root.name in ('context_expansion_20261016','context_expansion_screened_20261016')
    assert not (out/'integrity_audit.json').exists(),'Refusing overwrite'
    track(__file__);track(A.__file__)
    generation_audit=js(run_root/'generation_integrity_audit.json')
    assert generation_audit['verified'] and generation_audit['status']=='passed'
    complete=js(out/'experiment_complete.json');assert complete['completed']
    protocol=js(out/'protocol_before_fitting.json')
    assert protocol['fixed_new_arms']==list(NEW) and protocol['fixed_old_arms']==list(CONTROLS)
    assert protocol['unchanged']['rise_dimension']==26 and protocol['unchanged']['rise_quantile']==.75
    assert not protocol['inner_method_or_GAN_selection'] and protocol['no_fake_weight_renormalization']
    integrity=js(out/'source_integrity_after.json');assert integrity['unchanged']
    for path,digest in integrity['source_sha256'].items():assert A.core.sha(track(path))==digest
    for path,digest in js(out/'code_snapshot_hashes.json').items():
        assert A.core.sha(path)==digest and A.core.sha(out/'code_snapshot'/Path(path).name)==digest
    fits=csv(out/'fit_counts.csv');metrics=csv(out/'validation_metrics.csv');skips=js(out/'skipped_pairings.json')
    assert len(fits)==complete['actual_new_rise_regressor_fits']==18-2*len(skips)
    assert len(metrics)==complete['saved_prediction_collections']==27+len(fits)
    assert not complete['outer_selection_performed'] and complete['no_incumbent_replacement']
    assert complete['new_GAN_fits']==0 and complete['new_base_phase_nonrise_fits']==0
    data=A.core.load_data('2023-08-31');fit_checks=[];prediction_checks=[];qual_count=0
    for fold,(cutoff,val_end,_) in FOLDS.items():
        inv=csv(OLD/f'fold_{fold}/eligible_training_clusters.csv');ids=inv.endpoint_id.to_numpy(int)
        real=A.process.frame38(data.iloc[ids],data,ids)
        v0=data.loc[data.date.gt(cutoff)&data.date.le(val_end)]
        val=A.process.frame38(v0,data,v0.index.to_numpy(int))
        delta_real=real.PM25.to_numpy(float)-real.PM25_lag1.to_numpy(float)
        fast=float(np.quantile(delta_real[delta_real>0],.9))
        for seed in (42,2026,3407):
            q=js(gen/f'fold_{fold}/seed_{seed}/paired_quality.json')
            group=metrics[metrics.fold.eq(fold)&metrics.seed.eq(seed)]
            for arm in CONTROLS:
                row=group[group.arm.eq(arm)];assert len(row)==1;row=row.iloc[0]
                assert row.new_fits==0 and row.status=='frozen_reference'
                path=SOURCE/f'fold_{fold}/seed_{seed}/{arm}/density_y_delta_q75/predictor.joblib'
                model=load(path)['model'];pred=csv(path.parent/'predictions.csv')
                same(pred.date,val.context_date);same(pred.observed_pm25,val.PM25)
                same(model.predict(val[NAMES].to_numpy(float)),pred.predicted_pm25)
                A.core.check_numbers({k:v for k,v in independent_metrics(val,pred.predicted_pm25.to_numpy(float),fast).items() if k in row},row)
                prediction_checks.append(dict(fold=fold,seed=seed,arm=arm,frozen_reference_verified=True))
            if not q['paired_qualified']:
                skipped=[r for r in skips if r['fold']==fold and r['seed']==seed]
                assert len(skipped)==1 and skipped[0]['skipped_arms']==list(NEW)
                assert len(group)==3
                for arm in NEW:
                    assert not (out/f'fold_{fold}/seed_{seed}/{arm}').exists()
                continue
            qual_count+=1;assert len(group)==5
            assert not [r for r in skips if r['fold']==fold and r['seed']==seed]
            parent=SOURCE/f'fold_{fold}/seed_{seed}/parent_epoch100'
            source_path=parent/'density_y_delta_q75/predictor.joblib'
            source=load(source_path)['model']
            oldarrays=npz(parent/'fitted_rises/density_y_delta_q75_fit_arrays.npz')
            nr=len(real);same(oldarrays['full_x38'][:nr],real[NAMES].to_numpy(float));same(oldarrays['full_y'][:nr],real.PM25)
            rw=oldarrays['changed_full_weights'][:nr]
            accepted=npz(gen/f'fold_{fold}/seed_{seed}/paired_accepted_arrays.npz')
            keys=None
            for arm in NEW:
                folder=out/f'fold_{fold}/seed_{seed}/{arm}'
                raw=csv(gen/f'fold_{fold}/seed_{seed}/{arm}/generated.csv')
                raw[FULL]=raw[FULL].astype(np.float32)
                cids=raw.context_id.to_numpy(int)
                same(raw[FULL].to_numpy(np.float32),accepted['gan_full21' if arm=='context_gan' else 'donor_full21'])
                for name in A.core.HISTORY:raw[name]=data.iloc[cids][name].to_numpy(float)
                extra=A.process.frame38(raw,data,cids)
                A.process.input_file(folder/'generated_training.csv',extra,data,generated=True)
                assert extra.context_date.le(cutoff).all()
                pairs=extra[['slot_id','context_id','requested_cluster']].to_numpy(int)
                if keys is None:keys=pairs
                else:same(keys,pairs)
                x=np.vstack([oldarrays['full_x38'][:nr],extra[NAMES].to_numpy(float)])
                y=np.r_[oldarrays['full_y'][:nr],extra.PM25.to_numpy(float)]
                delta=y-x[:,LAG];mask=delta>0;weight=np.r_[rw,np.full(len(extra),.25)]
                saved=npz(folder/'fitted_rise/fit_arrays.npz')
                expected=dict(full_x38=x,full_x26=x[:,:26],full_y=y,full_delta=delta,rise_mask=mask,
                    full_weights=weight,context_id=np.r_[oldarrays['context_id'][:nr],cids])
                assert set(saved)==set(expected)
                for key,value in expected.items():same(saved[key],value)
                audit=js(folder/'fitted_rise/training_audit.json')
                params=dict(max_iter=200,learning_rate=.05,max_leaf_nodes=15,min_samples_leaf=20,
                    l2_regularization=1.,early_stopping=False,random_state=seed,loss='quantile',quantile=.75)
                assert audit['parameters']==params and audit['n_generated']==len(extra)==q['requested_total']
                assert audit['source_model_sha256']==A.core.sha(source_path)
                assert audit['source_training_arrays_sha256']==A.core.sha(parent/'fitted_rises/density_y_delta_q75_fit_arrays.npz')
                expected_frozen=A.frozen_hashes(source)
                # Runner stores the frozen process composite hash dictionary,
                # excluding the replaced density rise itself.
                recorded={k:v for k,v in expected_frozen.items() if k not in ('source_density_rise','whole_source_density')}
                assert audit['frozen_components']==recorded
                for key,value in [('full_x38',x),('full_y',y),('full_delta',delta),('rise_mask',mask),
                    ('full_weight',weight),('fit_x',x[mask,:26]),('fit_y',delta[mask]),('fit_weight',weight[mask])]:
                    assert audit[key+'_sha256']==A.core.array_sha(value)
                A.core.check_numbers(dict(n_real=nr,n_real_rise=int(mask[:nr].sum()),n_generated_rise=int(mask[nr:].sum()),
                    generated_total_weight=float(weight[nr:].sum()),generated_rise_weight=float(weight[nr:][mask[nr:]].sum()),
                    real_weight_sum=float(rw.sum()),fit_weight_sum=float(weight[mask].sum()),
                    fit_effective_sample_size=float(weight[mask].sum()**2/np.sum(weight[mask]**2))),audit)
                rise=load(folder/'fitted_rise/rise.joblib')
                assert type(rise) is HistGradientBoostingRegressor and rise.n_features_in_==26 and rise.n_iter_==200
                assert not rise.warm_start and not rise.do_early_stopping_
                for key,value in params.items():assert rise.get_params()[key]==value
                baseline_error=same(rise._baseline_prediction.ravel()[0],A.quantile(delta[mask],weight[mask],.75),1e-10)
                bin_error=A.check_bins(rise,x[mask,:26])
                leaf_error,leaves=A.check_pinball_leaves(rise,x[mask,:26],delta[mask],weight[mask])
                fit_checks.append(dict(fold=fold,seed=seed,arm=arm,all_arrays_and_SHA_exact=True,
                    positive_fake_count=int(mask[nr:].sum()),positive_fake_weight=float(weight[nr:][mask[nr:]].sum()),
                    weighted_q75_baseline_abs_error=baseline_error,all26_bin_error=bin_error,
                    first5_pinball_leaf_max_error=leaf_error,first5_verified_leaves=leaves))
                blob=load(folder/'predictor/predictor.joblib');model=blob['model']
                assert model.mode==arm and model.dimension==26 and model.quantile==.75 and model.route=='soft'
                assert model.source_sha256==A.core.sha(source_path) and model.rise_sha256==A.core.sha(folder/'fitted_rise/rise.joblib')
                assert A.core.semantic_hash(model.rise)==A.core.semantic_hash(rise)
                pred=csv(folder/'predictor/predictions.csv');xv=val[NAMES].to_numpy(float)
                same(pred.date,val.context_date);same(pred.observed_pm25,val.PM25)
                details=model.predict_details(xv)
                for key,value in details.items():same(pred[key],value)
                ref=source.predict_details(xv)
                raw_up=rise.predict(xv[:,:26]);lag=val.PM25_lag1.to_numpy(float);p=ref['rise_probability']
                tail=np.maximum(0.,lag+p*np.maximum(0.,raw_up)-(1-p)*ref['nonrise_magnitude'])
                prediction=ref['base_prediction']+ref['mixing_fraction']*(tail-ref['base_prediction'])
                same(pred.predicted_pm25,prediction);same(pred.raw_rise_magnitude,raw_up)
                for key in ('rise_probability','raw_nonrise_magnitude','nonrise_magnitude','base_prediction',
                            'gate_probability','mixing_fraction','original_prediction'):same(pred[key],ref[key])
                row=group[group.arm.eq(arm)];assert len(row)==1;row=row.iloc[0]
                assert row.new_fits==1 and row.status=='qualified_fixed_comparison'
                A.core.check_numbers({k:v for k,v in independent_metrics(val,prediction,fast).items() if k in row},row)
                prediction_checks.append(dict(fold=fold,seed=seed,arm=arm,independent_soft_formula_and_reload_exact=True))
        print(f'Prediction audit verified fold {fold}, with only qualified pair fits.',flush=True)
    assert qual_count==complete['qualified_seed_pairs'] and len(skips)==complete['skipped_seed_pairs']
    assert len(fit_checks)==len(fits) and len(prediction_checks)==len(metrics)
    assert all(A.core.sha(path)==digest for path,digest in SOURCES.items())
    result=dict(verified=True,status='passed',new_fits_by_audit=0,GAN_forward_calls_by_audit=0,
        actual_new_rise_fits=len(fits),qualified_seed_pairs=qual_count,skipped_seed_pairs=len(skips),
        all_failed_pairs_blocked_both_fits=True,all_fixed_reference_rows_verified=27,
        all_new_real_blocks_weights_histories_masks_and_q75_state_checked=True,
        all_new_baselines_bins_first5_pinball_leaves_checked=True,all_predictions_and_metrics_verified=True,
        all_nuisance_phase_base_gate_nonrise_components_frozen=True,no_outer_method_selection=True,
        no_old_test_numeric_parse_after_20230831=True,source_files_unchanged=True,
        existing_validation_is_exploratory=True,fit_checks=fit_checks,prediction_checks=prediction_checks,
        source_sha256=SOURCES,auditor_script_sha256=A.core.sha(__file__))
    (out/'integrity_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('fit_checks','prediction_checks','source_sha256')},ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root',type=Path,default=ROOT/'outputs/context_expansion_20261016')
    args=parser.parse_args()
    with threadpool_limits(4):run(args.run_root)
