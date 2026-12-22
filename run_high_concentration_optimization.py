"""Train-only nested optimisation of high-concentration PM2.5 estimation.

The saved constrained GANs are reused at their fixed epoch 100. Inner selection
uses real temporal prefixes exclusively. The old test period is never scored.
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import time
from datetime import datetime, timezone, timedelta

import run_experiment as ex  # sklearn before torch, required by local OpenMP.
import full_environment_gan as joint
import optimize_experiment as opt
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from high_concentration_models import ConcentrationRegressor, raw_tail_weights, candidate_specs

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/high_concentration_optimization_20261014'
SOURCE=ROOT/'data/supplied_data.csv'
OLD=ROOT/'outputs/class_consistency_20261013'
NATURAL=ROOT/'outputs/natural_reference_20261014'
SEEDS=[42,2026,3407]
FOLDS={'main':('2022-02-28','2023-08-31',[2020,2021]),
       'historical_2020':('2020-02-29','2021-02-28',[2018,2019]),
       'historical_2021':('2021-02-28','2022-02-28',[2019,2020])}
HISTORY=['PM25_lag1','PM25_lag2','PM25_lag3','PM25_past_mean3','PM25_past_mean7','PM25_past_std7']
FEATURES={'environment_20':joint.PREDICTORS,
          'environment_history_26':joint.PREDICTORS+HISTORY}
PROFILES=['real_only','bootstrap','original_direction','natural_reference_sparse']
HGB=dict(max_iter=200,learning_rate=.05,max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=1.,early_stopping=False)
GATE=dict(max_iter=200,learning_rate=.05,max_leaf_nodes=7,min_samples_leaf=20,l2_regularization=1.,early_stopping=False)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def dump(path,value):ex.dump_json(path,value)
def event(name,**kw):
    line=dict(time=datetime.now(timezone(timedelta(hours=8))).isoformat(),event=name,**kw)
    print(json.dumps(line,ensure_ascii=False),flush=True)
    with (OUT/'progress.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(line,ensure_ascii=False)+'\n')


def load_data():
    source_dates=pd.to_datetime(pd.read_csv(SOURCE,usecols=['Date']).Date.astype(str),format='%Y%m%d')
    assert source_dates.is_monotonic_increasing
    # Locate the prefix using dates alone, then exclude old test targets at read.
    nrows=int(source_dates.le('2023-08-31').sum())
    d=pd.read_csv(SOURCE,nrows=nrows,float_precision='round_trip')
    d['date']=pd.to_datetime(d.Date.astype(str),format='%Y%m%d')
    d=d.loc[d.date.le('2023-08-31')].sort_values('date').reset_index(drop=True)
    d=ex.engineer(d)
    assert d.date.diff().iloc[1:].eq(pd.Timedelta(days=1)).all()
    shifted=d.PM25.shift(1)
    d['PM25_lag1']=shifted;d['PM25_lag2']=d.PM25.shift(2);d['PM25_lag3']=d.PM25.shift(3)
    d['PM25_past_mean3']=shifted.rolling(3,min_periods=3).mean()
    d['PM25_past_mean7']=shifted.rolling(7,min_periods=7).mean()
    d['PM25_past_std7']=shifted.rolling(7,min_periods=7).std(ddof=0)
    # Every historical concentration input ends before its prediction endpoint.
    for i in [7,len(d)-1,2557,1827,2192]:
        np.testing.assert_allclose(d.iloc[i][HISTORY].to_numpy(float),
            [d.PM25.iloc[i-1],d.PM25.iloc[i-2],d.PM25.iloc[i-3],
             d.PM25.iloc[i-3:i].mean(),d.PM25.iloc[i-7:i].mean(),d.PM25.iloc[i-7:i].std(ddof=0)],rtol=1e-12)
    return d


def metrics(y,p):
    result=ex.metrics(y,p)
    for tag,mask in [('clean',y<=75),('gt115',y>115),('gt150',y>150)]:
        e=p[mask]-y[mask]
        result[f'n_{tag}']=int(mask.sum())
        result[f'rmse_{tag}']=float(np.sqrt(np.mean(e**2))) if len(e) else None
        result[f'mae_{tag}']=float(np.mean(abs(e))) if len(e) else None
        result[f'bias_{tag}']=float(np.mean(e)) if len(e) else None
    e=p-y
    result['bias_all']=float(e.mean());result['n_negative_prediction']=int((p<0).sum())
    result['largest_5_error_SSE_fraction']=float(np.sort(e**2)[-5:].sum()/np.sum(e**2))
    for tag,mask in [('pollution',y>75)]:result[f'mae_{tag}']=float(np.mean(abs(e[mask])))
    return result


class FitBank:
    def __init__(self,real,generated,names,seed):
        self.names=names;self.seed=seed
        self.real_x=real[names].to_numpy(float);self.real_y=real.PM25.to_numpy(float)
        if generated is None:
            self.x=self.real_x;self.y=self.real_y;self.n_generated=0
        else:
            self.x=np.concatenate([self.real_x,generated[names].to_numpy(float)])
            self.y=np.concatenate([self.real_y,generated.PM25.to_numpy(float)])
            self.n_generated=len(generated)
        self.cache={};self.gate=None;self.fit_count=0

    def weights(self,scheme):
        raw=raw_tail_weights(self.real_y,scheme)
        real_w=raw/raw.mean()
        # Tail emphasis applies to real observed targets only in this experiment.
        # Synthetic rows retain exactly .25; total real weight stays N_real.
        weights=np.concatenate([real_w,np.full(self.n_generated,.25)])
        assert np.isclose(real_w.sum(),len(self.real_y))
        return weights

    def model(self,scheme):
        if scheme not in self.cache:
            w=self.weights(scheme)
            model=HistGradientBoostingRegressor(**HGB,random_state=self.seed).fit(self.x,self.y,sample_weight=w)
            self.cache[scheme]=model;self.fit_count+=1
        return self.cache[scheme]

    def classifier(self):
        if self.gate is None:
            # Gate sees real natural-frequency data only, no synthetic examples.
            self.gate=HistGradientBoostingClassifier(**GATE,random_state=self.seed).fit(
                self.real_x,(self.real_y>75).astype(int))
            self.fit_count+=1
        return self.gate

    def composite(self,spec):
        return ConcentrationRegressor(self.model('unit'),None if spec['mode']=='base' else self.model(spec['scheme']),
            self.classifier() if spec['mode']=='gate' else None,spec,self.names)

    def weight_audit(self,spec):
        w=self.weights(spec['scheme']);real=w[:len(self.real_y)];fake=w[len(self.real_y):]
        return dict(real_weight_total=float(real.sum()),synthetic_weight_total=float(fake.sum()),
            real_tail_weight_total=float(real[self.real_y>75].sum()),
            real_gt150_weight_total=float(real[self.real_y>150].sum()),
            synthetic_tail_weight_total=float(fake[self.y[len(real):]>75].sum()),
            real_weight_minimum=float(real.min()),real_weight_maximum=float(real.max()),
            synthetic_per_row_weight=.25 if len(fake) else 0.)


def inner_selection(data):
    path=OUT/'inner_selection_frozen.json'
    if path.exists():return read_json(path)
    rows=[]
    for year in [2018,2019,2020,2021]:
        start=pd.Timestamp(f'{year}-03-01');end=start+pd.DateOffset(years=1)-pd.Timedelta(days=1)
        train=data.iloc[7:][data.iloc[7:].date.lt(start)]
        val=data.loc[data.date.between(start,end)]
        for feature_set,names in FEATURES.items():
            event('inner_started',year=year,features=feature_set,n_train=len(train),n_validation=len(val))
            bank=FitBank(train,None,names,42);x=val[names].to_numpy(float);y=val.PM25.to_numpy(float)
            for spec in candidate_specs():
                model=bank.composite(spec)
                prediction,*_=model.predict_components(x)
                rows.append(dict(year=year,feature_set=feature_set,candidate=spec['id'],spec=json.dumps(spec,sort_keys=True),
                    train_end=str(train.date.max().date()),validation_start=str(start.date()),validation_end=str(end.date()),
                    n_train=len(train),**metrics(y,prediction)))
            pd.DataFrame(rows).to_csv(OUT/'inner_real_only_metrics.csv',index=False)
            event('inner_complete',year=year,features=feature_set,actual_model_fits=bank.fit_count)
    table=pd.DataFrame(rows)
    decisions={};selection_rows=[]
    for fold,(_,_,years) in FOLDS.items():
        decisions[fold]={}
        for feature_set in FEATURES:
            sub=table[table.year.isin(years)&table.feature_set.eq(feature_set)]
            ref=sub[sub.candidate.eq('unweighted')].set_index('year')
            candidates=[]
            for candidate,group in sub.groupby('candidate',sort=False):
                s=group.set_index('year').loc[years]
                all_ratio=(s.rmse_all/ref.loc[years].rmse_all).to_numpy()
                high_ratio=(s.rmse_pollution/ref.loc[years].rmse_pollution).to_numpy()
                bias_ratio=(abs(s.bias_pollution)/np.maximum(abs(ref.loc[years].bias_pollution),1e-8)).to_numpy()
                clean_ratio=(s.rmse_clean/ref.loc[years].rmse_clean).to_numpy()
                score=float(.6*high_ratio.mean()+.3*bias_ratio.mean()+.1*all_ratio.mean())
                spec=json.loads(group.iloc[0].spec)
                rec=dict(fold=fold,feature_set=feature_set,candidate=candidate,spec=spec,
                    score=score,mean_high_ratio=float(high_ratio.mean()),mean_bias_ratio=float(bias_ratio.mean()),
                    maximum_all_ratio=float(all_ratio.max()),maximum_high_ratio=float(high_ratio.max()),
                    maximum_clean_ratio=float(clean_ratio.max()),inner_years=years)
                candidates.append(rec);selection_rows.append(dict(rec,spec=json.dumps(spec,sort_keys=True)))
            choices={}
            for policy,all_guard,clean_guard in [('guarded',1.05,1.10),('tail_tradeoff',1.15,1.20)]:
                eligible=[r for r in candidates if r['maximum_all_ratio']<=all_guard and
                    r['maximum_clean_ratio']<=clean_guard and r['maximum_high_ratio']<=1.05 and
                    r['mean_high_ratio']<=.98 and r['mean_bias_ratio']<=.95]
                chosen=min(eligible,key=lambda r:(r['score'],r['candidate'])) if eligible else next(r for r in candidates if r['candidate']=='unweighted')
                choices[policy]=dict(spec=chosen['spec'],candidate=chosen['candidate'],score=chosen['score'],
                    fallback_to_baseline=not bool(eligible),overall_guard=all_guard,clean_guard=clean_guard,
                    inner_years=years)
            choices['unweighted']=dict(spec=dict(id='unweighted',mode='base',scheme='unit'))
            choices['fixed_w2']=dict(spec=dict(id='flat_2',mode='weighted',scheme='flat_2'))
            decisions[fold][feature_set]=choices
            event('selection_frozen',fold=fold,features=feature_set,guarded=choices['guarded']['candidate'],
                  tradeoff=choices['tail_tradeoff']['candidate'])
    pd.DataFrame(selection_rows).to_csv(OUT/'inner_candidate_summary.csv',index=False)
    frozen=dict(frozen_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),decisions=decisions,
        source_sha256=sha(SOURCE),inner_uses_real_only=True,outer_validation_used_for_selection=False,
        metrics_sha256=sha(OUT/'inner_real_only_metrics.csv'))
    dump(path,frozen)
    return frozen


def generated_set(data,fold,seed,profile,quality,source_manifest):
    if profile=='real_only':return None,dict(original_constraint_passed=None,reference_constraint_passed=None)
    prefix=OLD/f'fold_{fold}'
    if profile=='bootstrap':
        labels=pd.read_csv(prefix/'eligible_training_clusters.csv')
        quotas=np.asarray(read_json(prefix/'quota_capped_inverse.json')['quotas'],dtype=int)
        rng=np.random.default_rng(seed+811)
        chosen=np.concatenate([rng.choice(np.flatnonzero(labels.cluster.to_numpy()==c),size=q,replace=True)
                               for c,q in enumerate(quotas) if q])
        ids=labels.endpoint_id.to_numpy()[chosen]
        frame=data.iloc[ids][joint.FULL_NAMES+HISTORY].copy().reset_index(drop=True)
        frame['context_id']=ids;frame['requested_cluster']=labels.cluster.to_numpy()[chosen]
        return frame,dict(original_constraint_passed=None,reference_constraint_passed=None)
    branch='class_and_moments' if profile=='original_direction' else 'natural_reference_ri_sparse_means'
    batch=OLD if profile=='original_direction' else NATURAL
    path=batch/f'fold_{fold}'/f'seed_{seed}'/branch/'final'/'synthetic.csv'
    source_manifest[str(path)]=sha(path)
    frame=pd.read_csv(path,float_precision='round_trip')
    # Recover original float32 generator endpoint values before estimator fitting.
    frame[joint.FULL_NAMES]=frame[joint.FULL_NAMES].astype(np.float32)
    ids=frame.context_id.to_numpy(int)
    assert ids.min()>=7
    assert data.date.iloc[ids].le(FOLDS[fold][0]).all()
    for name in HISTORY:frame[name]=data[name].iloc[ids].to_numpy(float)
    q=quality[profile].loc[quality[profile].fold.eq(fold)&quality[profile].seed.eq(seed)&
        quality[profile].profile.eq(branch)&quality[profile].checkpoint_strategy.eq('final')]
    assert len(q)==1
    row=q.iloc[0]
    assert bool(row.quota_complete) and bool(row.finite) and bool(row.domain_passed)
    assert int(row.n_generated)==len(frame)
    flags=dict(original_constraint_passed=bool(row.passed),
        reference_constraint_passed=bool(row.reference_constraint_passed) if profile!='original_direction' else None)
    assert flags['original_constraint_passed'] if profile=='original_direction' else flags['reference_constraint_passed']
    return frame,flags


def outer_evaluation(data,frozen):
    results=[];fit_events=[];bins=[]
    quality={'original_direction':pd.read_csv(OLD/'accepted_quality.csv'),
             'natural_reference_sparse':pd.read_csv(NATURAL/'accepted_quality.csv')}
    source_manifest={str(SOURCE):sha(SOURCE),str(OLD/'accepted_quality.csv'):sha(OLD/'accepted_quality.csv'),
                     str(NATURAL/'accepted_quality.csv'):sha(NATURAL/'accepted_quality.csv')}
    old_metrics=pd.read_csv(OLD/'validation_metrics.csv',float_precision='round_trip')
    natural_metrics=pd.read_csv(NATURAL/'validation_metrics.csv',float_precision='round_trip')
    old_refs=pd.read_csv(OLD/'reference_metrics.csv',float_precision='round_trip')
    reproduction=[]
    for fold,(train_end,val_end,_) in FOLDS.items():
        ids=pd.read_csv(OLD/f'fold_{fold}'/'eligible_training_clusters.csv')
        train=data.iloc[ids.endpoint_id.to_numpy()].copy()
        assert train.date.to_numpy().tolist()==pd.to_datetime(ids.date).to_numpy().tolist()
        assert train.date.le(train_end).all()
        val=data.loc[data.date.gt(train_end)&data.date.le(val_end)].copy()
        assert len(val)==(549 if fold=='main' else 365)
        real_cache={}
        for feature_set,names in FEATURES.items():
            specs=frozen['decisions'][fold][feature_set]
            xv=val[names].to_numpy(float);yv=val.PM25.to_numpy(float)
            for seed in SEEDS:
                for profile in PROFILES:
                    event('outer_fit_started',fold=fold,seed=seed,profile=profile,features=feature_set)
                    frame,flags=generated_set(data,fold,seed,profile,quality,source_manifest)
                    # The unaugmented deterministic learner is fitted once per fold/features.
                    reused=profile=='real_only' and feature_set in real_cache
                    bank=real_cache[feature_set] if reused else FitBank(train,frame,names,seed)
                    if profile=='real_only':real_cache[feature_set]=bank
                    before=bank.fit_count
                    for policy,choice in specs.items():
                        spec=choice['spec'];model=bank.composite(spec)
                        pred,base,tail,prob,fraction=model.predict_components(xv)
                        assert np.isfinite(pred).all() and np.isfinite(prob).all()
                        folder=OUT/f'fold_{fold}'/f'seed_{seed}'/feature_set/profile/policy
                        folder.mkdir(parents=True,exist_ok=True)
                        df=pd.DataFrame(dict(date=val.date.to_numpy(),observed_pm25=yv,predicted_pm25=pred,
                            base_prediction=base,tail_prediction=tail,gate_probability=prob,mixing_fraction=fraction))
                        df.to_csv(folder/'predictions.csv',index=False)
                        joblib.dump(dict(model=model,feature_names=names,spec=spec,task='same_day',
                            history_information='previous observations through t-1; rolling observed-history evaluation'),
                            folder/'predictor.joblib',compress=3)
                        row=dict(fold=fold,seed=seed,feature_set=feature_set,augmentation=profile,policy=policy,
                            candidate=spec['id'],spec=json.dumps(spec,sort_keys=True),n_train=len(train),
                            n_generated=0 if frame is None else len(frame),real_fit_reused=reused,
                            **flags,**bank.weight_audit(spec),**metrics(yv,pred))
                        results.append(row)
                        for b,(lo,hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                            mask=(yv>lo)&(yv<=hi);e=pred[mask]-yv[mask]
                            bins.append(dict(fold=fold,seed=seed,feature_set=feature_set,augmentation=profile,policy=policy,
                                bin_index=b,n=int(mask.sum()),rmse=float(np.sqrt(np.mean(e**2))) if mask.any() else None,
                                bias=float(e.mean()) if mask.any() else None,mae=float(abs(e).mean()) if mask.any() else None))
                        if feature_set=='environment_20' and policy=='unweighted':
                            if profile in ['real_only','bootstrap']:
                                ref=old_refs[old_refs.fold.eq(fold)&old_refs.seed.eq(seed)&old_refs.kind.eq('hgb')&
                                    old_refs.role.eq('no_augmentation' if profile=='real_only' else 'bootstrap')]
                            else:
                                source=old_metrics if profile=='original_direction' else natural_metrics
                                branch='class_and_moments' if profile=='original_direction' else 'natural_reference_ri_sparse_means'
                                ref=source[source.fold.eq(fold)&source.seed.eq(seed)&source.kind.eq('hgb')&
                                    source.profile.eq(branch)&source.checkpoint_strategy.eq('final')]
                            assert len(ref)==1
                            diff=max(abs(row[k]-float(ref.iloc[0][k])) for k in
                                ['rmse_all','rmse_pollution','mae','r2','bias_pollution'])
                            reproduction.append(dict(fold=fold,seed=seed,profile=profile,maximum_metric_difference=diff))
                            assert diff<1e-8,(fold,seed,profile,diff)
                    fit_events.append(dict(fold=fold,seed=seed,features=feature_set,profile=profile,
                                           actual_new_fits=bank.fit_count-before,reused=reused))
                    pd.DataFrame(results).to_csv(OUT/'outer_validation_metrics.csv',index=False)
                    pd.DataFrame(bins).to_csv(OUT/'concentration_bin_metrics.csv',index=False)
                    pd.DataFrame(fit_events).to_csv(OUT/'actual_fit_counts.csv',index=False)
                    event('outer_profile_complete',fold=fold,seed=seed,profile=profile,features=feature_set,
                          result_rows=len(results),actual_new_fits=bank.fit_count-before)
    pd.DataFrame(reproduction).to_csv(OUT/'legacy_reproduction_audit.csv',index=False)
    assert len(results)==3*3*2*4*4
    assert all(sha(p)==h for p,h in source_manifest.items())
    dump(OUT/'source_integrity.json',dict(source_sha256=source_manifest,unchanged=True))
    dump(OUT/'experiment_complete.json',dict(completed=True,outer_prediction_rows=len(results),
        outer_actual_new_fits=sum(r['actual_new_fits'] for r in fit_events),
        reproduction_maximum_difference=max(r['maximum_metric_difference'] for r in reproduction),
        new_GAN_fits=0,existing_epoch100_constrained_GANs_reused=18,no_test_evaluation=True,
        outer_selection_frozen_before_evaluation=True,previous_observations_used_for_history_only=True))
    event('experiment_complete',result_rows=len(results),new_fits=sum(r['actual_new_fits'] for r in fit_events))


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['inner','outer','all'],default='all')
    args=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(seeds=SEEDS,folds=FOLDS,feature_sets=FEATURES,candidates=candidate_specs(),hgb_parameters=HGB,
        gate_parameters=GATE,inner_validation='two annual chronological real-only blocks independently selected per outer fold',
        inner_uses_synthetic=False,gate_uses_synthetic=False,gate_uses_real_targets_at_inference=False,
        feature_extension='six PM historical features using t-1 or earlier observations only; separate from original 20-field experiment',
        history_validation='rolling one-day estimation with prior observed concentration available',
        real_weights='tail factor / mean tail factor over REAL training rows; sum=N_real',
        synthetic_weights='fixed 0.25 each; no extra tail multiplier',
        guarded_selection='each inner RMSE_all <=1.05 and RMSE_clean <=1.10; high max<=1.05; mean high<=.98; mean |bias_high|<=.95',
        tradeoff_selection='each inner RMSE_all <=1.15 and RMSE_clean <=1.20; other high gates identical',
        selection_score='.6*mean(RMSE_high ratio)+.3*mean(abs(bias_high) ratio)+.1*mean(RMSE_all ratio)',
        no_outer_validation_used_for_selection=True,no_test_scoring=True,new_generator_training=False,
        constrained_generators='class_and_moments original-direction and natural_reference_ri_sparse_means; fixed final epoch100',
        source_csv_sha256=sha(SOURCE),limitations=['same-day estimation, not next-day forecast',
            'previously reused forward validation periods; exploratory evidence, not a fresh blind test',
            'history features are a disclosed predictor extension; lag contribution is distinct from GAN contribution',
            'natural-reference gate is distinct from original gate',
            'upstream CTGAN fit scope of supplied final data unknown'])
    frozen=OUT/'protocol_before_training.json'
    if frozen.exists():assert read_json(frozen)['protocol']==json.loads(json.dumps(protocol)), 'Frozen protocol changed'
    else:dump(frozen,dict(timestamp=datetime.now(timezone(timedelta(hours=8))).isoformat(),protocol=protocol))
    snapshot=OUT/'code_snapshot';snapshot.mkdir(exist_ok=True)
    for f in ['run_high_concentration_optimization.py','high_concentration_models.py','run_experiment.py','full_environment_gan.py','optimize_experiment.py']:
        dest=snapshot/f
        if not dest.exists():shutil.copyfile(ROOT/f,dest)
    dump(OUT/'code_sha256.json',{p.name:sha(p) for p in snapshot.iterdir()})
    runtime_snapshot=OUT/f'code_snapshot_{args.stage}';runtime_snapshot.mkdir(exist_ok=True)
    for f in ['run_high_concentration_optimization.py','high_concentration_models.py']:
        shutil.copyfile(ROOT/f,runtime_snapshot/f)
    dump(OUT/f'runtime_code_sha256_{args.stage}.json',{p.name:sha(p) for p in runtime_snapshot.iterdir()})
    data=load_data()
    with threadpool_limits(limits=4):
        if args.stage in ['inner','all']:selection=inner_selection(data)
        else:selection=read_json(OUT/'inner_selection_frozen.json')
        if args.stage in ['outer','all']:outer_evaluation(data,selection)


if __name__=='__main__':main()
