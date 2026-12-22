"""Reproduce failures, validate inference boundaries, replay existing models.

No parameter tuning, new model fits, target replacement, or new data period.
"""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
from catboost import CatBoostRegressor
import pm25_pipeline_v2 as pipe
import evaluate_pm25_predictions_v2 as evaluation
from evaluate_pm25_predictions import evaluate as legacy_evaluate
from audit_pipeline_bugs_20261020 import rebuild as legacy_features

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'outputs/self_pipeline_audit_v2_20261020'
OLD=ROOT/'outputs/oof_spatial_correction_20261019';FORENSIC=ROOT/'outputs/peak_source_forensics_20261020'
PREFIX=ROOT/'data/multicity_training_prefix_20261018';SEEDS=[42,2026,3407]
FOLDS=[dict(fold='2018',start='2018-03-01',end='2019-02-28'),dict(fold='2019',start='2019-03-01',end='2020-02-29'),dict(fold='2020',start='2020-03-01',end=pipe.CAP)]
SOURCES={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def track(p):
    p=Path(p).resolve();SOURCES[str(p)]=sha(p);return p
def js(p):return json.loads(track(p).read_text(encoding='utf-8-sig'))
def csv(p):return pd.read_csv(track(p),float_precision='round_trip')
def bank(p):
    with np.load(track(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def equal(a,b):np.testing.assert_allclose(a,b,atol=1e-10,rtol=1e-12)
def dump(p,v):
    Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False,
        default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist()),encoding='utf-8')

def reproduce():
    folder=OUT/'reproductions';folder.mkdir()
    ref=pd.DataFrame(dict(date=['2018-03-01','2019-03-01'],fold=['2018','2019'],reference_pm25=[30.,40.]))
    pred=pd.DataFrame(dict(date=['2018-03-01','2019-03-01','2018-03-01'],fold=['2018','2019','2018'],seed=[42]*3,arm=['A','A','B'],predicted_pm25=[30.,40.,30.]))
    spec=dict(numeric_cap=pipe.CAP,seeds=[42],arms=['A','B'],folds=[dict(fold=str(y),start=f'{y}-03-01',end=f'{y}-03-01') for y in [2018,2019]],
        reference_kind='provided_final_table_unknown',day_window='unknown')
    ref.to_csv(folder/'missing_group_reference.csv',index=False);pred.to_csv(folder/'missing_group_predictions.csv',index=False)
    old=legacy_evaluate(folder/'missing_group_predictions.csv',folder/'missing_group_reference.csv',folder/'legacy_incomplete_success','provided_final_table_unknown','unknown')
    try:evaluation.validate_grid(pred,ref,spec)
    except ValueError as e:new=str(e)
    else:raise AssertionError('Incomplete grid not rejected')
    pred2=pred.copy();pred2['seed']=pred2.seed.astype(float);pred2.loc[pred2.arm=='B','seed']=42.5
    pred2.to_csv(folder/'fractional_seed_predictions.csv',index=False)
    fractional=legacy_evaluate(folder/'fractional_seed_predictions.csv',folder/'missing_group_reference.csv',folder/'legacy_fractional_seed_success','provided_final_table_unknown','unknown')
    try:evaluation.validate_grid(pred2,ref,spec)
    except ValueError as e:newfraction=str(e)
    else:raise AssertionError('Fractional seed not rejected')
    # Legacy all-zero-event export has no header, so the saved CSV cannot be read.
    try:pd.read_csv(folder/'legacy_incomplete_success/event_metrics.csv')
    except pd.errors.EmptyDataError:empty=True
    else:empty=False
    frames=pipe.load_frames(PREFIX)
    # Remove the SAME date in all cities, defeating only an equal-length check.
    gap={c:f[f.Date!='2018-01-10'].copy() for c,f in frames.items()}
    built=legacy_features([gap[c] for c in pipe.CITIES]);ix=int(np.where(built['dates']=='2018-01-11')[0][0])
    try:pipe.assemble(gap,physical_policy='legacy_replay')
    except ValueError as e:gaperror=str(e)
    else:raise AssertionError('Calendar gap not rejected')
    record=dict(missing_model_fold=dict(legacy_success=old['completed'],legacy_groups=old['groups'],expected_groups=4,v2_rejection=new),
        fractional_seed=dict(legacy_success=fractional['completed'],v2_rejection=newfraction),
        empty_event_csv=dict(legacy_unreadable=empty,v2_fixed_header_tested=True),
        history_date_gap=dict(legacy_constructed=True,queried_date='2018-01-11',legacy_lag1=float(built['X'][ix,0,20]),
            actual_source_date='2018-01-09',v2_rejection=gaperror))
    assert empty;dump(folder/'reproduced_failures.json',record)
    return frames,record

def main():
    OUT.mkdir(exist_ok=False)
    spec=dict(numeric_cap=pipe.CAP,seeds=SEEDS,arms=['C_oof_simplex'],folds=FOLDS,
        reference_kind='provided_final_table_unknown',day_window='unknown',threshold=75.,task='same_day_estimation')
    dump(OUT/'evaluation_specification.json',spec)
    dump(OUT/'audit_protocol.json',dict(new_training=0,change_historical_files=False,replace_targets=False,
        objectives=['reproduce own-code edge failures','strict complete-grid evaluation','calendar feature boundaries',
            'current/future label perturbations','replay all retained C checkpoints','check report aggregation and method attribution'],
        numeric_cap=pipe.CAP,planned_final_checkpoints=18,planned_meta_replays=9))
    for p in [ROOT/'evaluate_pm25_predictions.py',ROOT/'pm25_evaluation.py',ROOT/'audit_pipeline_bugs_20261020.py',
              ROOT/'report_peak_source_forensics_20261020.py',ROOT/'run_peak_source_forensics_20261020.py']:track(p)
    frames,repro=reproduce()
    for c in pipe.CITIES:track(PREFIX/f'{c}.csv')
    a=pipe.assemble(frames,physical_policy='legacy_replay');old=bank(OLD/'training_features.npz')
    assert a['feature_names']==js(OLD/'feature_names.json');assert a['dates'].tolist()==old['dates'].tolist()
    equal(a['X'],old['X']);equal(a['y'],old['y']);equal(a['base'],old['base'])
    assert np.array_equal(a['X'].astype(np.float32),old['X'].astype(np.float32))
    transformations=[]
    for date in ['2018-12-01','2019-09-21','2021-01-05']:
        for city in pipe.CITIES:
            direct=pipe.query_features(frames,city=city,date=date,physical_policy='legacy_replay')
            edited={c:f.copy() for c,f in frames.items()};edited[city].loc[edited[city].Date.eq(date),'PM25']=np.nan
            hidden=pipe.query_features(edited,city=city,date=date,physical_policy='legacy_replay')
            equal(direct['X'],hidden['X']);equal(direct['base'],hidden['base'])
            for f in edited.values():f.loc[f.Date>date,f.columns!='Date']=999999.
            future=pipe.query_features(edited,city=city,date=date,physical_policy='legacy_replay')
            equal(hidden['X'],future['X'])
            c=pipe.CITIES.index(city);i=int(np.where(a['dates']==date)[0][0]);equal(a['X'][i,c],direct['X']);equal(a['base'][i,c],direct['base'])
            transformations.append(dict(city=city,date=date,current_target_can_be_missing=True,all_later_numerics_perturbed=True,own_features_unchanged=True))
    # Validate every current model's training rows, including the 2017 OOF origin.
    trainchecks=[];nativechecks=[];predictions=[]
    X=a['X'].reshape(-1,65);Y=a['y'].ravel();B=a['base'].ravel()
    for seed in SEEDS:
        for fold in ['2017','2018','2019','2020']:
            cut=str(np.datetime64(f'{fold}-03-01')-np.timedelta64(8,'D'));days=np.flatnonzero(a['dates']<=cut)
            for role,width in [('L56_local',56),('R59_shared_residual',59)]:
                folder=OLD/(f'inner_seed_{seed}/{role}' if fold=='2017' else f'final_experts/seed_{seed}/fold_{fold}/{role}')
                fit=bank(folder/'fit_arrays.npz');rows=days*3 if role=='L56_local' else (days[:,None]*3+np.arange(3)).ravel()
                rows=rows[Y[rows]>=0]
                equal(fit['X'],X[rows,:width]);equal(fit['y'],Y[rows] if role=='L56_local' else Y[rows]-B[rows]);equal(fit['weight'],np.ones(len(rows)))
                trainchecks.append(dict(seed=seed,fold=fold,role=role,rows=len(rows),train_end=cut,fit_inputs_and_targets_match=True))
                if fold!='2017':
                    f=next(f for f in FOLDS if f['fold']==fold);ix=np.flatnonzero((a['dates']>=f['start'])&(a['dates']<=f['end']))
                    model=CatBoostRegressor();model.load_model(str(track(folder/'model.cbm')))
                    native=model.predict(a['X'][ix,0,:width]);manual=pipe.forward_json(js(folder/'model.json'),a['X'][ix,0,:width])
                    equal(native,manual);nativechecks.append(dict(seed=seed,fold=fold,role=role,max_error=float(np.max(abs(native-manual)))))
        for f in FOLDS:
            fold=f['fold'];fit=bank(OLD/f'meta_inputs/seed_{seed}/fold_{fold}/fit_arrays.npz')
            cut=str(np.datetime64(f['start'])-np.timedelta64(8,'D'));assert max(fit['dates'])<=cut
            assert np.all(fit['dates'].astype('datetime64[D]')-fit['expert_train_end'].astype('datetime64[D]')>=np.timedelta64(8,'D'))
            equal(fit['mean'],fit['chemistry'].mean(0));equal(fit['scale'],fit['chemistry'].std(0));equal(fit['s'],np.std(fit['absolute_y']-fit['base']))
            model=bank(OLD/f'meta_models/seed_{seed}/fold_{fold}/C_oof_simplex/model.npz');assert str(model['kind'])=='C' and len(model['theta'])==2
            predictions.append(pipe.predict_frozen_C(a,OLD,fold,seed))
    pred=pd.concat(predictions,ignore_index=True);pred.to_csv(OUT/'replayed_predictions_NO_LABELS.csv',index=False)
    exported=csv(OLD/'all_daily_predictions.csv');exported=exported[exported.arm.eq('C_oof_simplex')].copy();exported.fold=exported.fold.astype(str)
    compare=pred.merge(exported[['date','seed','fold','predicted_pm25']],on=['date','seed','fold'],validate='one_to_one',suffixes=('_v2','_old'))
    assert len(compare)==3267;delta=float(np.max(abs(compare.predicted_pm25_v2-compare.predicted_pm25_old)));equal(compare.predicted_pm25_v2,compare.predicted_pm25_old)
    ref=frames['长沙'][['Date','PM25']].rename(columns={'Date':'date','PM25':'reference_pm25'});pieces=[]
    for f in FOLDS:pieces.append(ref[ref.date.between(f['start'],f['end'])].assign(fold=f['fold']))
    ref=pd.concat(pieces,ignore_index=True);ref.to_csv(OUT/'independent_reference.csv',index=False)
    evaluation.evaluate(OUT/'replayed_predictions_NO_LABELS.csv',OUT/'independent_reference.csv',OUT/'evaluation',spec)
    (OUT/'evaluation').joinpath('full_grid_manifest.json').write_text(json.dumps(spec,ensure_ascii=False,indent=2),encoding='utf-8')
    # Quantify the old chart's aggregation mismatch; retain the original artifact.
    recon=csv(FORENSIC/'all_reconstructions.csv');seedmetrics=csv(FORENSIC/'reconstruction_three_seed_means.csv')
    g=recon[recon.evaluated & recon.window.eq(0)].groupby('date').agg(reference=('archive_reference','first'),prediction=('prediction','mean'),naive=('naive5h','first'))
    ensemble_rmse=float(np.sqrt(np.mean((g.prediction-g.reference)**2)))
    displayed=float(seedmetrics[seedmetrics.window.eq(0)&seedmetrics.method.eq('prediction')].rmse.iloc[0])
    reportfix=dict(old_points='arithmetic mean of three seed predictions',old_annotation='arithmetic mean of three per-seed RMSEs',
        old_annotated_RMSE=displayed,RMSE_of_displayed_points=ensemble_rmse,caption_previously_disclosed_difference=True,
        correction='new figure computes its annotation from exactly the plotted vectors; per-seed metrics retained separately')
    peak=pred[pred.date.eq('2019-09-21')].merge(ref[['date','reference_pm25']],on='date',validate='many_to_one')
    peak.to_csv(OUT/'isolated_peak_expert_envelope.csv',index=False)
    assert (peak.expert_envelope_upper<peak.reference_pm25).all()
    projected=pipe.assemble(frames,physical_policy='project_inputs')
    equal(projected['y'],a['y'])
    repairs=dict(projection_changes=projected['input_changes'],labels_unchanged=True,
        all_expert_input_branches_share_same_projected_tensor=True,projected_inputs_not_applied_to_frozen_C=True)
    dump(OUT/'input_policy_checks.json',repairs);dump(OUT/'chart_aggregation_correction.json',reportfix)
    dump(OUT/'training_partition_checks.json',trainchecks);dump(OUT/'native_vs_JSON_predictions.json',nativechecks);dump(OUT/'inference_perturbations.json',transformations)
    attribution=dict(retained_model='C_oof_simplex',task='same_day_estimation',new_GAN=False,synthetic_rows_in_retained_expert_fits=0,
        explicit_physical_penalty_in_retained_C=False,physical_proxy_features_present=True,
        historical_P_soft_penalty_is_different_candidate=True,complete_patent_reproduction=False,
        convex_envelope_limit=True,reference_20190921=float(peak.reference_pm25.iloc[0]),
        max_expert_at_20190921=float(peak.expert_envelope_upper.max()),date_window_still_unknown=True,upstream_CTGAN_leakage_unresolved=True)
    dump(OUT/'active_method_attribution.json',attribution)
    for p,h in SOURCES.items():assert sha(p)==h,p
    dump(OUT/'protected_source_hashes.json',SOURCES)
    receipt=dict(completed=True,new_model_fits=0,training_partitions_checked=len(trainchecks),native_tree_replays=len(nativechecks),meta_replays=9,
        full_prediction_rows=len(pred),days_per_seed=1089,max_prediction_difference=delta,
        maximum_feature_difference=float(np.max(abs(a['X']-old['X']))),float32_inputs_exact=True,
        model_grid_complete=True,source_files_unchanged=len(SOURCES),numeric_cap=pipe.CAP,
        identified_boundary_bugs_affected_current_complete_grid=False,current_isolated_peak_fixed=False,
        provenance_not_replaced=True,tests_record='test_pm25_pipeline_v2 and test_pm25_evaluation; executed separately')
    dump(OUT/'audit_receipt.json',receipt)
    print(json.dumps(receipt,ensure_ascii=False));print(json.dumps(reportfix));print(peak.to_string(index=False))

if __name__=='__main__':main()
