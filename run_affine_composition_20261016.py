"""42 fixed fits comparing rise-delta loss and same-source affine-risk surrogates."""
from pathlib import Path
import argparse,ast,json,shutil,time
import run_peak_rise_process_20261016 as prior  # sklearn before torch
import run_context_expansion_predictions_20261016 as helper
from affine_composition_math_20261016 import transformed_arrays,identity_checks,pinball
from affine_composition_models_20261016 import AffineCompositionComposite
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/affine_composition_20261016'
SOURCE=ROOT/'outputs/density_rise_20261015'
BASELINE=ROOT/'outputs/peak_rise_process_20261016'
MSE=ROOT/'outputs/rise_balanced_kde_20261016'
NAMES,BASE=list(prior.NAMES),list(prior.BASE)
CELLS=('delta_q75','delta_mse','affine_q75','affine_mse','tail_only_q75')
NEW=('affine_q75','affine_mse')
SOURCES,FITS={},[]


def track(path):
    path=Path(path).resolve();sha=prior.prev.sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)]==sha,path
    SOURCES[str(path)]=sha;return path
def js(path):return json.loads(track(path).read_text(encoding='utf-8-sig'))
def csv(path):return pd.read_csv(track(path),float_precision='round_trip')
def dump(path,obj):Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def merge_sources():
    for path,sha in prior.SOURCES.items():track(path);assert SOURCES[str(Path(path).resolve())]==sha
def event(name,**values):
    row=dict(event=name,**values)
    with (OUT/'progress.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)


def protocol():
    return dict(client_date='2026-10-16',cells=list(CELLS),new_heads=list(NEW),
        design='matched delta versus affine-risk surrogate under q75 and MSE; one fixed m=1 inference diagnostic',
        primary_contrasts=[['affine_q75','delta_q75'],['affine_mse','delta_mse']],
        structural_contrast=['tail_only_q75','delta_q75'],
        original_training='same source X38, delta>0 mask, labels, context IDs, density risk weights',
        affine_a='(1-m)*base+m*(lag-(1-p)*down)',affine_k='m*p',pseudo_target='z=(y-a)/k',
        q75_fit_weight='original_risk_weight*k',mse_fit_weight='original_risk_weight*k**2',
        no_weight_renormalization=True,absolute_weight_scale_changes_relative_regularization=True,
        original_risk_weights_not_effective_weights=True,synthetic_original_risk_weight=.25,
        no_k_floor_or_target_clipping_or_row_deletion=True,strict_assert_positive_finite_k=True,
        exact_identity='unclipped affine squared or pinball risk only',
        negative_z_retained_and_counted=True,deployment_rise_floor_zero=True,
        deployed_clipping_can_break_training_surrogate_identity=True,
        nuisance_source='same original training bundle fitted models, in-sample; not OOF',
        nuisance_optimism_and_shift_to_validation_not_resolved=True,
        objective='mechanism ablation, not calibrated distribution or rigorous constrained-risk optimum',
        q75_parameters=dict(prior.prev.HGB,loss='quantile',quantile=.75),
        mse_parameters=dict(prior.prev.HGB,loss='squared_error',quantile=None),
        frozen='all old base,gate,phase,nonrise,spec; samples,GAN/AP/physical proxies/quotas and original risk weights',
        exception='tail_only_q75 sets mixing fraction to1 on every inference row; keeps phase/down/base/up unchanged',
        tail_only_is_not_true_phase_oracle=True,
        inference='base+mix*(max(0,lag+p*max(0,up)-(1-p)*down)-base)',
        input_names=NAMES,task='same-day estimation with current environment and observed past history',
        folds=prior.prev.FOLDS,seeds=prior.prev.SEEDS,arms=prior.ARMS,
        actual_training_bundles=21,new_fits=42,saved_predictions=135,old_controls_exact=54,
        real_only_three_display_slots_share_actual_seed42_fit=True,
        new_GAN_fits=0,new_generated_rows=0,new_phase_base_gate_nonrise_fits=0,
        no_upper_prediction_clamp=True,no_method_selection=True,no_incumbent_replacement=True,
        repeated_validation_is_exploratory=True,no_new_blind_test_evidence=True,
        no_numeric_parse_after_20230831=True,no_new_physical_law_or_global_novelty_claim=True,
        source_referenced_models_not_portable=True)


def snapshot():
    folder=OUT/'code_snapshot';folder.mkdir();pending=[Path(__file__).resolve()];seen=set()
    while pending:
        path=pending.pop().resolve()
        if path in seen:continue
        seen.add(path);track(path);shutil.copy2(path,folder/path.name)
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8-sig'))):
            names=[n.name for n in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for name in names:
                local=ROOT/(name.split('.')[0]+'.py')
                if local.is_file() and local.resolve() not in seen:pending.append(local)
    dump(OUT/'code_snapshot_hashes.json',{str(p):prior.prev.sha(p) for p in sorted(seen)})


def read_bundle(fold,arm,seed):
    parent=SOURCE/f'fold_{fold}/seed_{seed}'/arm
    a,audit,npz=prior.load_source_arrays(parent);merge_sources()
    path=track(parent/'density_y_delta_q75/predictor.joblib');source=joblib.load(path)['model']
    assert source.feature_names==NAMES and source.rise.random_state==seed
    assert audit['fit_seed']==seed and audit['train_end']==prior.prev.FOLDS[fold][0]
    if arm=='parent_epoch100':assert js(parent/'generator_quality.json')['passed']
    return parent,a,audit,npz,path,source


def reused_paths(fold,arm,seed):
    return dict(delta_q75=track(BASELINE/f'fold_{fold}/seed_{seed}'/arm/'fitted_rises/rise_q75_38.joblib'),
        delta_mse=track(MSE/f'fold_{fold}/seed_{seed}'/arm/'fitted_rises/mse38.joblib'))


def preflight():
    for run in (SOURCE,BASELINE,MSE):
        assert js(run/'integrity_audit.json')['verified'] and js(run/'experiment_complete.json')['completed']
    checks=[]
    for fold in prior.prev.FOLDS:
        for arm in prior.ARMS:
            for seed in ([42] if arm=='real_only' else prior.prev.SEEDS):
                _,a,audit,_,_,source=read_bundle(fold,arm,seed)
                t=transformed_arrays(a,source.predict_details(a['full_x38']))
                check=identity_checks(a,t);reused_paths(fold,arm,seed)
                checks.append(dict(fold=fold,arm=arm,seed=seed,**check))
    assert len(checks)==21
    return dict(verified=True,new_fits=0,new_GAN_calls=0,new_outer_values_read=False,
        expected_new_fits=42,expected_saved_predictions=135,checks=checks)


def make_model(source_path,rise_path,mode):
    return AffineCompositionComposite(str(source_path),prior.prev.sha(source_path),
        str(rise_path),prior.prev.sha(rise_path),NAMES,BASE,mode,mode=='tail_only_q75')


def training_diagnostics(folder,a,paths,source_path):
    x=a['full_x38'];mask=a['rise_mask'];y=a['full_y'][mask];w=a['changed_full_weights'][mask]
    rows=[]
    for mode in CELLS:
        path=paths['delta_q75' if mode=='tail_only_q75' else mode]
        d=make_model(source_path,path,mode).predict_details(x[mask])
        u=d['raw_rise_magnitude'];aa=d['affine_offset'];k=d['affine_coefficient'];z=(y-aa)/k
        raw=aa+k*u;final=d['predicted_pm25'];clipped=np.maximum(0,u)
        np.testing.assert_allclose(final,aa+k*clipped,rtol=1e-13,atol=1e-12)
        q_direct=w*pinball(y-raw);q_pseudo=w*k*pinball(z-u)
        mse_direct=w*.5*(y-raw)**2;mse_pseudo=w*k*k*.5*(z-u)**2
        np.testing.assert_allclose(q_direct,q_pseudo,rtol=1e-12,atol=1e-10)
        np.testing.assert_allclose(mse_direct,mse_pseudo,rtol=1e-12,atol=1e-9)
        rows.append(dict(mode=mode,n_positive=len(y),negative_raw_u=int((u<0).sum()),
            negative_pseudo_target=int((z<0).sum()),original_risk_weight_sum=float(w.sum()),
            mean_unweighted_up_delta_squared_error=float(np.mean((clipped-a['full_delta'][mask])**2)),
            raw_affine_weighted_q75=float(q_direct.sum()),deployed_weighted_q75=float(np.sum(w*pinball(y-final))),
            raw_affine_weighted_half_squared=float(mse_direct.sum()),deployed_weighted_half_squared=float(np.sum(w*.5*(y-final)**2)),
            q75_identity_max_abs_error=float(np.max(abs(q_direct-q_pseudo))),
            mse_identity_max_abs_error=float(np.max(abs(mse_direct-mse_pseudo))),
            clip_final_max_change=float(np.max(abs(final-raw)))))
        pd.DataFrame(dict(row_id=np.flatnonzero(mask),context_id=a['context_id'][mask],observed_y=y,
            observed_delta=a['full_delta'][mask],original_risk_weight=w,affine_a=aa,affine_k=k,
            pseudo_z=z,raw_u=u,clipped_u=clipped,raw_affine_final=raw,deployed_final=final)).to_csv(folder/f'{mode}_training_predictions.csv',index=False)
    pd.DataFrame(rows).to_csv(folder/'training_risk_summary.csv',index=False)


def fit_heads(folder,fold,arm,seed,source_path,source,a,audit,npz):
    folder.mkdir(parents=True);shutil.copy2(npz,folder/'source_fit_arrays.npz')
    assert prior.prev.sha(npz)==prior.prev.sha(folder/'source_fit_arrays.npz')
    t=transformed_arrays(a,source.predict_details(a['full_x38']));checks=identity_checks(a,t)
    np.savez_compressed(folder/'affine_arrays.npz',**t)
    frozen=prior.frozen_hashes(source)
    shared=dict(fold=fold,arm=arm,fit_seed=seed,train_end=audit['train_end'],n_real=audit['n_real'],
        n_generated=audit['n_generated'],n_rise=int(a['rise_mask'].sum()),
        source_npz_path=str(npz),source_npz_sha256=prior.prev.sha(npz),
        source_model_path=str(source_path),source_model_sha256=prior.prev.sha(source_path),
        full_array_sha256={k:prior.common.array_sha(v) for k,v in a.items()},
        affine_array_sha256={k:prior.common.array_sha(v) for k,v in t.items()},
        frozen_hashes=frozen,identity_checks=checks,nuisance_in_sample_not_OOF=True)
    dump(folder/'training_audit.json',shared);paths=reused_paths(fold,arm,seed)
    x=a['full_x38'][a['rise_mask']];z=t['target_affine']
    for mode in NEW:
        quantile=mode=='affine_q75';weight=t['effective_weight_q75' if quantile else 'effective_weight_mse']
        params=dict(prior.prev.HGB,random_state=seed,loss='quantile' if quantile else 'squared_error',quantile=.75 if quantile else None)
        estimator=HistGradientBoostingRegressor(**params)
        expected=source.rise.get_params();expected.update(loss=params['loss'],quantile=params['quantile'])
        assert estimator.get_params()==expected
        record=dict(shared,mode=mode,feature_names=NAMES,parameters=params,
            fit_X_sha256=prior.common.array_sha(x),fit_y_sha256=prior.common.array_sha(z),
            fit_weight_sha256=prior.common.array_sha(weight),fit_weight_sum=float(weight.sum()),actual_new_fits=1)
        dump(folder/f'{mode}_fit_audit.json',record)
        started=time.perf_counter();estimator.fit(x,z,sample_weight=weight)
        path=folder/f'{mode}.joblib';joblib.dump(estimator,path,compress=3)
        np.testing.assert_array_equal(estimator.predict(x),joblib.load(path).predict(x));paths[mode]=path
        FITS.append(dict(fold=fold,arm=arm,fit_seed=seed,mode=mode,actual_new_fits=1,
            model_path=str(path),source_npz_path=str(npz),seconds=time.perf_counter()-started))
        pd.DataFrame(FITS).to_csv(OUT/'fit_counts.csv',index=False)
        assert prior.frozen_hashes(source)==frozen;event('learner_fitted',mode=mode,cumulative_fits=len(FITS))
    training_diagnostics(folder,a,paths,source_path)
    return paths,shared


def save_prediction(folder,model,val,source):
    folder.mkdir(parents=True);x=val[NAMES].to_numpy(float)
    d=model.predict_details(x);ref=source.predict_details(x)
    for field in ('rise_probability','reference_rise_probability','raw_nonrise_magnitude','nonrise_magnitude','base_prediction','gate_probability','original_prediction'):
        np.testing.assert_array_equal(d[field],ref[field])
    np.testing.assert_array_equal(d['source_mixing_fraction'],ref['mixing_fraction'])
    np.testing.assert_array_equal(d['mixing_fraction'],np.ones(len(val)) if model.tail_only else ref['mixing_fraction'])
    joblib.dump(dict(model=model,feature_names=NAMES,formally_adopted=False,source_referenced_not_standalone=True),folder/'predictor.joblib',compress=3)
    reloaded=joblib.load(folder/'predictor.joblib')['model'].predict_details(x)
    assert reloaded.keys()==d.keys()
    for key in d:np.testing.assert_array_equal(d[key],reloaded[key])
    pd.DataFrame(dict(date=val.context_date.to_numpy(),observed_pm25=val.PM25.to_numpy(float),
        observed_lag1=val.PM25_lag1.to_numpy(float),**d)).to_csv(folder/'predictions.csv',index=False)
    return d


def run():
    assert not OUT.exists(),'Refusing overwrite';checked=preflight();OUT.mkdir(parents=True);snapshot()
    dump(OUT/'protocol_before_fitting.json',protocol());dump(OUT/'preflight.json',checked)
    dump(OUT/'source_integrity_before.json',SOURCES);rows=[];pairings=[]
    for fold,(cutoff,_,_) in prior.prev.FOLDS.items():
        val_path=track(SOURCE/f'fold_{fold}/validation_inputs.csv');val=csv(val_path)
        assert val.context_date.min()>cutoff and val.context_date.max()==prior.prev.FOLDS[fold][1]
        assert val.context_date.max()<='2023-08-31';folder=OUT/f'fold_{fold}';folder.mkdir()
        shutil.copy2(val_path,folder/'validation_inputs.csv');cache={}
        for seed in prior.prev.SEEDS:
            for arm in prior.ARMS:
                actual_seed=42 if arm=='real_only' else seed;key=(arm,actual_seed)
                source_path=track(SOURCE/f'fold_{fold}/seed_{seed}'/arm/'density_y_delta_q75/predictor.joblib')
                source=joblib.load(source_path)['model'];dest=folder/f'seed_{seed}'/arm;dest.mkdir(parents=True)
                reused=key in cache
                if reused:paths,audit,fast=cache[key]
                else:
                    _,a,old,npz,actual_path,actual_source=read_bundle(fold,arm,actual_seed)
                    assert prior.frozen_hashes(source)==prior.frozen_hashes(actual_source)
                    paths,audit=fit_heads(dest/'fitted_rises',fold,arm,actual_seed,actual_path,actual_source,a,old,npz)
                    delta=a['full_delta'][:old['n_real']];fast=float(np.quantile(delta[delta>0],.9))
                    cache[key]=paths,audit,fast
                assert prior.frozen_hashes(source)==audit['frozen_hashes']
                pairings.append(dict(fold=fold,seed=seed,arm=arm,fit_seed=actual_seed,
                    actual_new_fits=0 if reused else 2,cache_reused=reused,
                    source_density_model=str(source_path),rise_paths={k:str(v) for k,v in paths.items()},frozen_hashes=audit['frozen_hashes']))
                for mode in CELLS:
                    path=paths['delta_q75' if mode=='tail_only_q75' else mode]
                    model=make_model(source_path,path,mode);d=save_prediction(dest/mode,model,val,source)
                    if mode in ('delta_q75','delta_mse'):
                        old_path=(BASELINE/f'fold_{fold}/seed_{seed}'/arm/'rise_q75_38_soft/predictions.csv') if mode=='delta_q75' else (MSE/f'fold_{fold}/seed_{seed}'/arm/'mse38/predictions.csv')
                        old_prediction=csv(old_path)
                        np.testing.assert_array_equal(old_prediction.date.to_numpy(str),val.context_date.to_numpy(str))
                        np.testing.assert_array_equal(old_prediction.observed_pm25.to_numpy(float),val.PM25.to_numpy(float))
                        np.testing.assert_array_equal(old_prediction.predicted_pm25.to_numpy(float),d['predicted_pm25'])
                    rows.append(dict(fold=fold,seed=seed,arm=arm,mode=mode,n_real=audit['n_real'],n_generated=audit['n_generated'],
                        predictions_path=str(dest/mode/'predictions.csv'),
                        n_rise_floor=int(d['rise_floor_applied'].sum()),n_negative_unclipped_final=int((d['affine_unclipped_prediction']<0).sum()),
                        **helper.metrics(val,d['predicted_pm25'],fast)))
                pd.DataFrame(rows).to_csv(OUT/'validation_metrics.csv',index=False);dump(OUT/'pairing_audits.json',pairings)
                event('arm_complete',fold=fold,seed=seed,arm=arm)
    merge_sources();assert len(FITS)==42 and len(rows)==135 and len(pairings)==27
    assert all(prior.prev.sha(p)==sha for p,sha in SOURCES.items())
    dump(OUT/'source_integrity_after.json',dict(unchanged=True,source_sha256=SOURCES))
    dump(OUT/'experiment_complete.json',dict(completed=True,actual_new_fits=42,actual_training_bundles=21,
        prediction_collections=135,old_control_exact_reproductions=54,new_GAN_fits=0,new_generated_rows=0,
        new_phase_base_gate_nonrise_fits=0,no_method_selection=True,no_incumbent_replacement=True,
        no_numeric_parse_after_20230831=True,existing_validation_is_exploratory=True,
        nuisance_in_sample_not_OOF=True,unclipped_affine_surrogate_not_strict_clipped_risk=True))
    event('experiment_complete',actual_new_fits=42)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight',action='store_true');parser.add_argument('--print-protocol',action='store_true');parser.add_argument('--run',action='store_true')
    args=parser.parse_args()
    if sum((args.preflight,args.print_protocol,args.run))!=1:parser.error('Choose exactly one action')
    with threadpool_limits(4):
        if args.run:run()
        elif args.preflight:print(json.dumps(preflight(),ensure_ascii=False,indent=2))
        else:print(json.dumps(protocol(),ensure_ascii=False,indent=2))
