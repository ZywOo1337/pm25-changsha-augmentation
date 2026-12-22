"""Read-only model/source checks for the peak follow-up experiment.

No fitting or experiment main is called. A success audit is written only after
all frozen-selection, temporal, context, reload and metric checks pass.
"""
from pathlib import Path
import argparse
import itertools
import hashlib
import json
from datetime import datetime, timezone, timedelta

import run_experiment  # Keep sklearn ahead of torch in the Windows environment.
import run_peak_process_optimization as peak
import verify_high_concentration_optimization as independent_old
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/peak_followup_20261014'
PAST=ROOT/'outputs/high_concentration_optimization_20261014'
OLD=ROOT/'outputs/class_consistency_20261013'
SOURCE=ROOT/'data/supplied_data.csv'
FOLDS=independent_old.FOLDS
HISTORY26=independent_old.ENVIRONMENT+independent_old.HISTORY
PROCESS=['PM25_change1','PM25_change_mean3','DI_lag1','log_DI_ratio1',
         'NO2_lag1','NO2_change1','RI_change1','BLH_change1','RH_change1',
         'TP_past_sum3','doy_sin','doy_cos']
NAMES=HISTORY26+PROCESS
FEATURES={'history26':HISTORY26,'process38':NAMES}
PROFILES=['real_only','bootstrap','original_direction']
SEEDS=[42,2026,3407]
POLICIES=['incumbent','history26_level_ablation','history26_delta_ablation',
          'process38_level_ablation','process38_delta_ablation','guarded','peak_tradeoff']
KEYS=['fold','seed','augmentation','policy']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def direct_process(frame,data,ids):
    """Independent slice-based construction; includes no current PM target."""
    frame=frame.copy().reset_index(drop=True);ids=np.asarray(ids,int)
    assert len(ids)==len(frame) and ids.min()>=7 and ids.max()<len(data)
    level=data.PM25.to_numpy(float)
    frame['PM25_change1']=level[ids-1]-level[ids-2]
    frame['PM25_change_mean3']=np.array([level[i-1]-level[i-3:i].mean() for i in ids])
    frame['DI_lag1']=data.DI.to_numpy(float)[ids-1]
    frame['log_DI_ratio1']=np.log1p(frame.DI.to_numpy(float))-np.log1p(data.DI.to_numpy(float)[ids-1])
    frame['NO2_lag1']=data.NO2.to_numpy(float)[ids-1]
    for output,current in [('NO2_change1','NO2'),('RI_change1','RI_proxy'),('BLH_change1','BLH'),('RH_change1','RH')]:
        frame[output]=frame[current].to_numpy(float)-data[current].to_numpy(float)[ids-1]
    rain=data.TP.to_numpy(float)
    frame['TP_past_sum3']=np.array([rain[i-3:i].sum() for i in ids])
    day=data.date.iloc[ids].dt.dayofyear.to_numpy(float)
    frame['doy_sin']=np.sin(2*np.pi*day/365.25);frame['doy_cos']=np.cos(2*np.pi*day/365.25)
    assert np.isfinite(frame[NAMES].to_numpy(float)).all()
    return frame


def independent_specs():
    rows=[]
    for feature,target,leaf,scheme in itertools.product(FEATURES,['level','delta'],[20,8],['unit','flat_2','flat_4']):
        raw=dict(id=f'{feature}_{target}_leaf{leaf}_{scheme}',features=feature,target=target,
                 min_samples_leaf=leaf,scheme=scheme)
        for alpha in [.5,1.]:rows.append(dict(raw,alpha=alpha,candidate=f'{raw["id"]}_a{alpha:g}'))
    return rows


def independent_outer_specs(frozen,fold):
    rows={'incumbent':dict(candidate='incumbent',id='incumbent')}
    specs=independent_specs()
    for feature,target in itertools.product(FEATURES,['level','delta']):
        rows[f'{feature}_{target}_ablation']=next(s for s in specs if s['features']==feature and s['target']==target
            and s['min_samples_leaf']==20 and s['scheme']=='unit' and s['alpha']==1.)
    for policy in ['guarded','peak_tradeoff']:rows[policy]=frozen['decisions'][fold][policy]['spec']
    return rows


def check_data():
    original,audit=independent_old.check_data_and_history()
    built=direct_process(original.iloc[7:],original,np.arange(7,len(original)))
    actual=peak.load_data()  # read-only data API, not fit/main.
    assert peak.NAMES==NAMES and peak.FEATURES==FEATURES
    assert len(actual)==len(original)==3106 and actual.date.max()==pd.Timestamp('2023-08-31')
    for name in HISTORY26:np.testing.assert_allclose(actual[name].iloc[7:],original[name].iloc[7:],atol=1e-10,rtol=0)
    error=float(np.max(abs(built[PROCESS].to_numpy(float)-actual.iloc[7:][PROCESS].to_numpy(float))))
    assert error<1e-8
    assert len(set(NAMES))==38 and 'PM25' not in NAMES and 'Date' not in NAMES and 'anomaly_score' not in NAMES
    # The two PM process inputs contain differences among previous observations.
    assert np.max(abs(actual.PM25_change1.iloc[7:].to_numpy()-(original.PM25.shift(1)-original.PM25.shift(2)).iloc[7:].to_numpy()))==0
    audit.update(process_rows_checked=len(built),maximum_process_input_difference=error,
                 current_PM25_excluded_from_model_inputs=True,past_rain_slice='TP[t-3:t]',
                 process_lag_driver_index='context_id-1',calendar_period=365.25)
    return actual,audit


def check_inner(out,protocol,frozen,data,events):
    table=pd.read_csv(out/'inner_metrics.csv',float_precision='round_trip')
    summary=pd.read_csv(out/'inner_candidate_summary.csv',float_precision='round_trip')
    fits=pd.read_csv(out/'inner_fit_counts.csv')
    old_table=pd.read_csv(PAST/'inner_real_only_metrics.csv',float_precision='round_trip')
    old_frozen=read_json(PAST/'inner_selection_frozen.json')
    assert len(table)==3*2*49 and len(summary)==3*49 and len(fits)==4
    assert not table.duplicated(['fold','year','candidate']).any()
    assert not summary.duplicated(['fold','candidate']).any()
    assert frozen['real_only'] and frozen['no_outer_selection']
    assert frozen['source_sha256']==sha(SOURCE) and frozen['inner_metrics_sha256']==sha(out/'inner_metrics.csv')
    assert frozen['protocol_sha256']==sha(out/'protocol_before_training.json')
    fullspec={s['candidate']:s for s in independent_specs()}
    fullspec['incumbent']=dict(candidate='incumbent',id='incumbent')
    maximum=0.
    for fold,(end,_,years) in FOLDS.items():
        subset=table[table.fold.eq(fold)]
        assert set(subset.year)==set(years)
        ref=subset[subset.candidate.eq('incumbent')].set_index('year').loc[years]
        old_candidate=old_frozen['decisions'][fold]['environment_history_26']['guarded']['spec']['id']
        for year in years:
            start=pd.Timestamp(year,3,1);stop=pd.Timestamp(year+1,3,1)-pd.Timedelta(days=1)
            assert stop<=pd.Timestamp(end)
            val=data[data.date.between(start,stop)]
            assert ref.loc[year,'n']==len(val) and ref.loc[year,'n_pollution']==int((val.PM25>75).sum())
            old=old_table[old_table.year.eq(year)&old_table.feature_set.eq('environment_history_26')&old_table.candidate.eq(old_candidate)]
            assert len(old)==1
            for name in independent_old.independent_metrics(val.PM25.to_numpy(),np.zeros(len(val))).keys():
                maximum=max(maximum,independent_old.close(ref.loc[year,name],old.iloc[0][name]))
        available=[]
        for candidate,group in subset.groupby('candidate',sort=False):
            g=group.set_index('year').loc[years]
            spec=json.loads(g.iloc[0]['spec'])
            assert spec==fullspec[candidate]
            assert all(json.loads(v)==spec for v in group.spec)
            ratios={name:g[name].to_numpy()/ref[name].to_numpy() for name in ['rmse_all','rmse_clean','rmse_pollution','rmse_gt115']}
            bias=abs(g.bias_pollution.to_numpy())/np.maximum(abs(ref.bias_pollution.to_numpy()),1e-8)
            row=dict(candidate=candidate,score=float(.45*ratios['rmse_pollution'].mean()+.35*ratios['rmse_gt115'].mean()+.1*bias.mean()+.1*ratios['rmse_all'].mean()),
                     max_all=float(ratios['rmse_all'].max()),max_clean=float(ratios['rmse_clean'].max()),
                     max_high=float(ratios['rmse_pollution'].max()),mean_high=float(ratios['rmse_pollution'].mean()),
                     mean_gt115=float(ratios['rmse_gt115'].mean()),mean_bias=float(bias.mean()))
            available.append(row)
            saved=summary[summary.fold.eq(fold)&summary.candidate.eq(candidate)]
            assert len(saved)==1 and json.loads(saved.iloc[0]['spec'])==spec
            for name,value in row.items():
                if name!='candidate':maximum=max(maximum,independent_old.close(value,saved.iloc[0][name]))
        for policy in ['guarded','peak_tradeoff']:
            guards=protocol[policy]
            eligible=[r for r in available if r['candidate']!='incumbent' and all(r[name]<=value for name,value in guards.items())]
            chosen=min(eligible,key=lambda r:(r['score'],r['candidate'])) if eligible else next(r for r in available if r['candidate']=='incumbent')
            saved=frozen['decisions'][fold][policy]
            assert saved['spec']==fullspec[chosen['candidate']] and saved['inner_years']==years
            assert saved['fallback']==(not bool(eligible))
            maximum=max(maximum,independent_old.close(saved['score'],chosen['score']))
    for row in fits.itertuples():
        assert row.stage=='inner' and row.new_models==24
        relevant=[f for f,v in FOLDS.items() if row.year in v[2]]
        oldspecs=[old_frozen['decisions'][f]['environment_history_26']['guarded']['spec'] for f in relevant]
        schemes={'unit'}|{s['scheme'] for s in oldspecs if s['mode']!='base'}
        expected=len(schemes)+int(any(s['mode']=='gate' for s in oldspecs))
        assert row.incumbent_models==expected
    inner_events=[e for e in events if e['event']=='inner_year_complete']
    assert len(inner_events)==4
    assert sum(e['new_models']+e['incumbent_models'] for e in inner_events)==107
    assert int(fits.new_models.sum())==96 and int(fits.incumbent_models.sum())==11
    return dict(metric_rows=len(table),candidate_summary_rows=len(summary),new_raw_learner_fits=96,
                incumbent_component_refits=11,total_inner_fits=107,independent_frozen_decisions=6,
                maximum_inner_statistic_difference=maximum,inner_models_not_refitted_by_verifier=True,
                inner_uses_synthetic=False)


def verify(out):
    out=Path(out)
    complete=read_json(out/'experiment_complete.json')
    rows=pd.read_csv(out/'outer_metrics.csv',float_precision='round_trip')
    bins=pd.read_csv(out/'concentration_bin_metrics.csv',float_precision='round_trip')
    fits=pd.read_csv(out/'outer_fit_counts.csv')
    assert complete['completed'] and len(rows)==189 and len(bins)==945 and len(fits)==27
    assert not rows.duplicated(KEYS).any() and not bins.duplicated(KEYS+['bin_index']).any()
    assert set(rows[KEYS].itertuples(index=False,name=None))==set(itertools.product(FOLDS,SEEDS,PROFILES,POLICIES))
    frozen=read_json(out/'inner_selection_frozen.json');protocol=read_json(out/'protocol_before_training.json')['protocol']
    assert protocol['features']==FEATURES and protocol['delta_target']=='PM25[t]-PM25[t-1]'
    assert not protocol['outer_used_for_selection'] and protocol['no_test_scoring']
    assert len(protocol['raw_candidates'])==24 and protocol['mixture_alpha']==[.5,1.]
    hashes=dict(read_json(out/'source_integrity.json')['sha256'])
    hashes[str(PAST/'inner_selection_frozen.json')]=sha(PAST/'inner_selection_frozen.json')
    hashes[str(PAST/'inner_real_only_metrics.csv')]=sha(PAST/'inner_real_only_metrics.csv')
    assert all(sha(p)==h for p,h in hashes.items())
    source_audit=read_json(ROOT/'data/source_audit.json');book=Path(source_audit['source'])
    assert sha(book)==source_audit['source_sha256'];hashes[str(book)]=sha(book)
    stage_hashes={}
    for stage in ['inner','outer']:
        mapping=read_json(out/f'runtime_code_sha256_{stage}.json')
        for name,digest in mapping.items():
            assert sha(ROOT/name)==digest and sha(out/'code_snapshot'/name)==digest
        stage_hashes[stage]=mapping
    assert stage_hashes['inner']==stage_hashes['outer']
    events=[json.loads(line) for line in (out/'progress.jsonl').read_text(encoding='utf-8').splitlines() if line]
    starts=[pd.Timestamp(e['time']) for e in events if e['event']=='outer_started']
    assert pd.Timestamp(frozen['timestamp'])<min(starts)
    data,data_audit=check_data()
    inner_audit=check_inner(out,protocol,frozen,data,events)
    model_audits,context_audits=[],[]
    cached_generated={};prediction_by_group={}
    maxima=dict(prediction=0.,components=0.,metrics=0.,bins=0.,training_target_mean=0.,synthetic_process=0.)
    for fold,(end,val_end,_) in FOLDS.items():
        ids=pd.read_csv(OLD/f'fold_{fold}'/'eligible_training_clusters.csv').endpoint_id.to_numpy(int)
        np.testing.assert_array_equal(ids,np.arange(7,int(data.date.le(end).sum())))
        real=data.iloc[ids];val=data[data.date.gt(end)&data.date.le(val_end)]
        assert real.date.max()<val.date.min() and val.date.max()<=pd.Timestamp('2023-08-31')
        x=val[NAMES].to_numpy(float);y=val.PM25.to_numpy(float)
        selected=independent_outer_specs(frozen,fold)
        subset=rows[rows.fold.eq(fold)]
        for row in subset.itertuples(index=False):
            spec=selected[row.policy]
            assert json.loads(row.spec)==spec and row.candidate==spec['candidate']
            key=(fold,row.seed,row.augmentation)
            if key not in cached_generated:
                frame,flags,quality=independent_old.generation_for_audit(data,fold,row.seed,row.augmentation,hashes)
                if frame is not None:
                    context_ids=frame.context_id.to_numpy(int)
                    expected=direct_process(frame,data,context_ids)
                    actual=peak.add_process(frame,data,context_ids)  # no fitting; independently compared to slices.
                    error=float(np.max(abs(expected[NAMES].to_numpy(float)-actual[NAMES].to_numpy(float))))
                    assert error<1e-8
                    assert data.date.iloc[context_ids].le(end).all() and data.date.iloc[context_ids-1].lt(end).all()
                    np.testing.assert_allclose(expected.PM25_lag1,data.PM25.iloc[context_ids-1],atol=0,rtol=0)
                    maxima['synthetic_process']=max(maxima['synthetic_process'],error)
                    frame=expected
                    context_audits.append(dict(fold=fold,seed=row.seed,augmentation=row.augmentation,
                        n_generated=len(frame),maximum_process_difference=error,
                        generated_residual_definition='generated PM25 - real PM25[context_id-1]',
                        endpoint_maximum_date=str(data.date.iloc[context_ids].max().date()),
                        previous_driver_maximum_date=str(data.date.iloc[context_ids-1].max().date()),
                        original_constraint_passed=flags[0],reference_constraint_passed=flags[1],
                        float32_restored_for_GAN=row.augmentation=='original_direction'))
                cached_generated[key]=(frame,flags)
            frame,flags=cached_generated[key]
            assert row.n_train==len(real) and row.n_generated==(0 if frame is None else len(frame))
            assert independent_old.flag(row.original_constraint_passed)==flags[0] and independent_old.flag(row.reference_constraint_passed)==flags[1]
            folder=out/f'fold_{fold}'/f'seed_{row.seed}'/row.augmentation/row.policy
            mp,cp=folder/'predictor.joblib',folder/'predictions.csv'
            mh,ch=sha(mp),sha(cp)
            saved=pd.read_csv(cp,float_precision='round_trip')
            np.testing.assert_array_equal(pd.to_datetime(saved.date).to_numpy(),val.date.to_numpy())
            np.testing.assert_array_equal(saved.observed_pm25.to_numpy(),y)
            np.testing.assert_array_equal(saved.previous_observed_pm25.to_numpy(),val.PM25_lag1.to_numpy())
            payload=joblib.load(mp);model=payload['model']
            assert payload['spec']==spec and payload['feature_names']==NAMES==model.input_names
            assert payload['history_cutoff']=='t-1' and payload['same_day']
            assert model.incumbent_names==HISTORY26
            old_folder=PAST/f'fold_{fold}'/f'seed_{row.seed}'/'environment_history_26'/row.augmentation/'guarded'
            op,oc=old_folder/'predictor.joblib',old_folder/'predictions.csv'
            hashes[str(op)]=sha(op);hashes[str(oc)]=sha(oc)
            previous_payload=joblib.load(op)
            incumbent=previous_payload['model'].predict(val[HISTORY26].to_numpy(float))
            embedded=model.incumbent.predict(val[HISTORY26].to_numpy(float))
            np.testing.assert_allclose(incumbent,embedded,atol=1e-10,rtol=0)
            previous_csv=pd.read_csv(oc,float_precision='round_trip')
            np.testing.assert_allclose(incumbent,previous_csv.predicted_pm25,atol=1e-10,rtol=0)
            target_difference=0.
            if spec['candidate']=='incumbent':
                assert model.learner is None and model.alpha==0. and model.target_kind=='level'
                raw=incumbent.copy();mixed=incumbent.copy()
            else:
                assert model.learner_names==FEATURES[spec['features']] and model.target_kind==spec['target'] and model.alpha==spec['alpha']
                learner=model.learner
                assert learner.n_features_in_==len(model.learner_names)
                cfg=dict(protocol['hgb'],min_samples_leaf=spec['min_samples_leaf'])
                for name,value in cfg.items():assert learner.get_params()[name]==value
                raw=learner.predict(val[model.learner_names].to_numpy(float))
                if spec['target']=='delta':raw=raw+val.PM25_lag1.to_numpy(float)
                mixed=incumbent+spec['alpha']*(raw-incumbent)
                real_w=independent_old.independent_tail_weights(real.PM25.to_numpy(float),spec['scheme'])
                assert abs(real_w.mean()-1)<1e-12
                levels=real.PM25.to_numpy(float)
                lag=real.PM25_lag1.to_numpy(float)
                weights=real_w
                if frame is not None:
                    levels=np.r_[levels,frame.PM25.to_numpy(float)]
                    lag=np.r_[lag,frame.PM25_lag1.to_numpy(float)]
                    weights=np.r_[weights,np.full(len(frame),.25)]
                target=levels-lag if spec['target']=='delta' else levels
                assert np.isfinite(target).all() and len(target)==len(real)+(0 if frame is None else len(frame))
                # Default squared-error HGB initialization exposes the weighted
                # training target mean; this checks the level/delta target and
                # corresponding fixed synthetic context without refitting.
                mean=float(np.average(target,weights=weights))
                target_difference=independent_old.close(mean,float(np.asarray(learner._baseline_prediction).ravel()[0]))
                maxima['training_target_mean']=max(maxima['training_target_mean'],target_difference)
            predicted=np.maximum(mixed,0.)
            component_error=max(float(np.max(abs(v-saved[k].to_numpy()))) for k,v in
                dict(incumbent_prediction=incumbent,learner_level_prediction=raw,preclip_prediction=mixed,
                     predicted_pm25=predicted).items())
            assert component_error<1e-8
            again=model.predict(x)
            prediction_error=float(np.max(abs(again-saved.predicted_pm25.to_numpy())))
            assert prediction_error<1e-8 and np.max(abs(again-predicted))<1e-8
            assert np.isfinite(again).all()
            # Actual level inputs and model reconstruction contain lag1 only,
            # not observed PM at the endpoint or at any future endpoint.
            metric_values=independent_old.independent_metrics(y,again)
            metric_error=max(independent_old.close(value,getattr(row,name)) for name,value in metric_values.items())
            group=bins
            for name in KEYS:group=group[group[name].eq(getattr(row,name))]
            assert len(group)==5
            bin_error=0.
            for bi,(lo,hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                mask=(y>lo)&(y<=hi);error=again[mask]-y[mask]
                b=group[group.bin_index.eq(bi)].iloc[0]
                for name,value in dict(n=int(mask.sum()),rmse=float(np.sqrt(np.mean(error*error))) if mask.any() else None,
                                       bias=float(error.mean()) if mask.any() else None).items():
                    bin_error=max(bin_error,independent_old.close(value,b[name]))
            assert sha(mp)==mh and sha(cp)==ch
            maxima['prediction']=max(maxima['prediction'],prediction_error)
            maxima['components']=max(maxima['components'],component_error)
            maxima['metrics']=max(maxima['metrics'],metric_error);maxima['bins']=max(maxima['bins'],bin_error)
            prediction_by_group[(fold,row.seed,row.augmentation,row.policy)]=again
            model_audits.append(dict(zip(KEYS,[getattr(row,n) for n in KEYS]),
                candidate=row.candidate,maximum_prediction_difference=prediction_error,maximum_component_difference=component_error,
                maximum_metric_difference=metric_error,maximum_bin_difference=bin_error,
                training_target_mean_difference=target_difference,preclip_negative_count=int((mixed<0).sum()),
                level_reconstruction_uses_lag1=model.target_kind=='delta',model_sha256=mh,prediction_sha256=ch))
        print(f'verified {fold}: {len(subset)} models',flush=True)
    assert len(model_audits)==189 and len(context_audits)==18
    for record in fits.itertuples():
        specs=independent_outer_specs(frozen,record.fold)
        expected_count=len({s['id'] for s in specs.values() if s['candidate']!='incumbent'})
        reused=record.augmentation=='real_only' and record.seed!=42
        assert bool(record.real_fit_reused)==reused and record.actual_new_fits==(0 if reused else expected_count)
    outer_count=int(fits.actual_new_fits.sum())
    assert outer_count==complete['outer_new_fits'] and complete['inner_fits']==107
    duplicates=[]
    for fold,policy in itertools.product(FOLDS,POLICIES):
        base=prediction_by_group[(fold,42,'real_only',policy)]
        error=max(float(np.max(abs(prediction_by_group[(fold,s,'real_only',policy)]-base))) for s in SEEDS[1:])
        assert error==0
        duplicates.append(dict(fold=fold,policy=policy,identical_real_seed_predictions=True))
    assert all(sha(p)==h for p,h in hashes.items())
    audit=dict(verified=True,verified_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),models_reloaded=189,
        outer_metric_rows=189,concentration_bin_rows=945,inner_actual_fits=107,outer_actual_fits=outer_count,
        total_actual_component_fits=107+outer_count,new_GAN_fits=0,old_results_unchanged=True,
        maximum_differences=maxima,data_process_audit=data_audit,inner_selection_audit=inner_audit,
        source_sha256=hashes,sources_unchanged=True,original_workbook_unchanged=True,runtime_code_sha256_by_stage=stage_hashes,
        frozen_sha256=sha(out/'inner_selection_frozen.json'),generated_context_audit=context_audits,
        real_seed_duplicate_predictions=duplicates,real_seed_rows_are_independent_fits=False,seed_SD_is_confidence_interval=False,
        residual_target='current training PM25 - observed PM25 at context_id-1',residual_reconstruction='predicted residual + input PM25_lag1',
        clipping='all mixed outputs clipped at zero after level reconstruction; preclip values saved',
        training_weights='original real concentration tail weights mean 1; each synthetic row exactly .25',
        no_fit_called=True,no_old_test_scoring=True,CPU_threads=4,verifier_sha256=sha(Path(__file__)),
        limitations=['Inner selection statistics and incumbent reproduction independently checked; new inner learner models were not saved or refitted.',
                     'Outer training target weighted means checked against fitted squared-error HGB baseline; no training refit.',
                     'Uses previously observed PM and current environmental inputs for rolling same-day estimation.',
                     'Validation periods previously reused; no new independent test claim.'])
    encoded=json.dumps(audit,ensure_ascii=False,indent=2,allow_nan=False)
    pd.DataFrame(model_audits).to_csv(out/'independent_model_reload_audit.csv',index=False)
    pd.DataFrame(context_audits).to_csv(out/'independent_context_process_audit.csv',index=False)
    (out/'integrity_audit.json').write_text(encoded,encoding='utf-8')
    return audit


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=OUT);args=parser.parse_args()
    with threadpool_limits(limits=4):audit=verify(args.output)
    print(json.dumps({k:audit[k] for k in ['verified','models_reloaded','inner_actual_fits','outer_actual_fits',
                     'total_actual_component_fits','maximum_differences']},ensure_ascii=False))


if __name__=='__main__':main()
