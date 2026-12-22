"""Frozen, chronological comparison of level and persistence-residual learning.

Reuse the original constrained generators. No new scoring of the old test.
"""
from pathlib import Path
import argparse
import json
import shutil
from datetime import datetime, timezone, timedelta
import run_high_concentration_optimization as prev  # sklearn before torch
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from high_concentration_models import raw_tail_weights
from peak_process_models import ProcessRegressor

ROOT=prev.ROOT
OUT=ROOT/'outputs/peak_followup_20261014'
PAST=prev.OUT
HISTORY_NAMES=prev.FEATURES['environment_history_26']
PROCESS=['PM25_change1','PM25_change_mean3','DI_lag1','log_DI_ratio1',
         'NO2_lag1','NO2_change1','RI_change1','BLH_change1','RH_change1',
         'TP_past_sum3','doy_sin','doy_cos']
NAMES=HISTORY_NAMES+PROCESS
FEATURES={'history26':HISTORY_NAMES,'process38':NAMES}
PROFILES=['real_only','bootstrap','original_direction']


def stamp():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def event(name,**kw):
    line=dict(time=stamp(),event=name,**kw)
    print(json.dumps(line,ensure_ascii=False),flush=True)
    with (OUT/'progress.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(line,ensure_ascii=False)+'\n')


def add_process(frame,data,ids):
    """Current driver values may be generated; all lagged drivers are real."""
    frame=frame.copy().reset_index(drop=True);ids=np.asarray(ids,dtype=int)
    assert len(ids)==len(frame) and ids.min()>=7
    lag=data.iloc[ids-1].reset_index(drop=True)
    frame['PM25_change1']=frame.PM25_lag1-frame.PM25_lag2
    frame['PM25_change_mean3']=frame.PM25_lag1-frame.PM25_past_mean3
    frame['DI_lag1']=lag.DI.to_numpy(float)
    # Fixed +1 m²/s safeguard; a statistical ventilation-change input.
    frame['log_DI_ratio1']=np.log1p(frame.DI.to_numpy(float))-np.log1p(lag.DI.to_numpy(float))
    frame['NO2_lag1']=lag.NO2.to_numpy(float)
    frame['NO2_change1']=frame.NO2.to_numpy(float)-lag.NO2.to_numpy(float)
    frame['RI_change1']=frame.RI_proxy.to_numpy(float)-lag.RI_proxy.to_numpy(float)
    for column in ['BLH','RH']:
        frame[column+'_change1']=frame[column].to_numpy(float)-lag[column].to_numpy(float)
    frame['TP_past_sum3']=data.TP.shift(1).rolling(3,min_periods=3).sum().iloc[ids].to_numpy(float)
    doy=data.date.iloc[ids].dt.dayofyear.to_numpy(float)
    frame['doy_sin']=np.sin(2*np.pi*doy/365.25);frame['doy_cos']=np.cos(2*np.pi*doy/365.25)
    assert np.isfinite(frame[NAMES].to_numpy(float)).all()
    return frame


def load_data():
    data=prev.load_data()
    full=data.copy()
    built=add_process(data.iloc[7:],data,np.arange(7,len(data)))
    for name in PROCESS:full.loc[7:,name]=built[name].to_numpy(float)
    return full


def raw_specs():
    rows=[]
    for feature in FEATURES:
        for target in ['level','delta']:
            for leaf in [20,8]:
                for scheme in ['unit','flat_2','flat_4']:
                    rows.append(dict(id=f'{feature}_{target}_leaf{leaf}_{scheme}',features=feature,
                                     target=target,min_samples_leaf=leaf,scheme=scheme))
    return rows


def choices():
    return [dict(spec,alpha=a,candidate=f'{spec["id"]}_a{a:g}') for spec in raw_specs() for a in [.5,1.]]


class Bank:
    def __init__(self,real,generated,seed):
        self.real=real;self.seed=seed;self.frame=real if generated is None else pd.concat([real,generated],ignore_index=True)
        self.n_generated=0 if generated is None else len(generated)
        self.cache={};self.count=0

    def fit(self,spec):
        key=spec['id']
        if key not in self.cache:
            y=self.frame.PM25.to_numpy(float)
            if spec['target']=='delta':y=y-self.frame.PM25_lag1.to_numpy(float)
            raw=raw_tail_weights(self.real.PM25.to_numpy(float),spec['scheme'])
            weights=np.r_[raw/raw.mean(),np.full(self.n_generated,.25)]
            assert np.isclose(weights[:len(self.real)].sum(),len(self.real))
            cfg=dict(prev.HGB,min_samples_leaf=spec['min_samples_leaf'])
            self.cache[key]=HistGradientBoostingRegressor(**cfg,random_state=self.seed).fit(
                self.frame[FEATURES[spec['features']]].to_numpy(float),y,sample_weight=weights)
            self.count+=1
        return self.cache[key]


def compose(bank,spec,incumbent):
    if spec['candidate']=='incumbent':
        return ProcessRegressor(None,incumbent,NAMES,HISTORY_NAMES,HISTORY_NAMES,'level',0.)
    return ProcessRegressor(bank.fit(spec),incumbent,NAMES,FEATURES[spec['features']],
                            HISTORY_NAMES,spec['target'],spec['alpha'])


def select_inner(data):
    if (OUT/'inner_selection_frozen.json').exists():return prev.read_json(OUT/'inner_selection_frozen.json')
    previous=prev.read_json(PAST/'inner_selection_frozen.json')
    old_rows=pd.read_csv(PAST/'inner_real_only_metrics.csv',float_precision='round_trip')
    rows=[];fits=[]
    incumbent_spec=dict(candidate='incumbent',id='incumbent')
    for year in [2018,2019,2020,2021]:
        start=pd.Timestamp(f'{year}-03-01');end=start+pd.DateOffset(years=1)-pd.Timedelta(days=1)
        real=data.iloc[7:][data.iloc[7:].date.lt(start)]
        val=data[data.date.between(start,end)]
        x=val[NAMES].to_numpy(float);y=val.PM25.to_numpy(float)
        bank=Bank(real,None,42);oldbank=prev.FitBank(real,None,HISTORY_NAMES,42)
        relevant=[fold for fold,(_,_,years) in prev.FOLDS.items() if year in years]
        refs={}
        for fold in relevant:
            spec=previous['decisions'][fold]['environment_history_26']['guarded']['spec']
            model=oldbank.composite(spec);refs[fold]=model
            pred=model.predict(val[HISTORY_NAMES].to_numpy(float))
            met=prev.metrics(y,pred)
            old=old_rows[old_rows.year.eq(year)&old_rows.feature_set.eq('environment_history_26')&old_rows.candidate.eq(spec['id'])]
            assert len(old)==1 and abs(met['rmse_all']-old.iloc[0].rmse_all)<1e-10
            rows.append(dict(fold=fold,year=year,candidate='incumbent',spec=json.dumps(incumbent_spec),**met))
        event('inner_year_started',year=year,n_train=len(real),n_validation=len(val))
        for raw in raw_specs():
            for alpha in [.5,1.]:
                spec=dict(raw,alpha=alpha,candidate=f'{raw["id"]}_a{alpha:g}')
                for fold,oldmodel in refs.items():
                    model=compose(bank,spec,oldmodel);pred=model.predict(x)
                    rows.append(dict(fold=fold,year=year,candidate=spec['candidate'],spec=json.dumps(spec,sort_keys=True),**prev.metrics(y,pred)))
        fits.append(dict(stage='inner',year=year,new_models=bank.count,incumbent_models=oldbank.fit_count))
        pd.DataFrame(rows).to_csv(OUT/'inner_metrics.csv',index=False)
        pd.DataFrame(fits).to_csv(OUT/'inner_fit_counts.csv',index=False)
        event('inner_year_complete',year=year,new_models=bank.count,incumbent_models=oldbank.fit_count)
    table=pd.DataFrame(rows);summaries=[];decisions={}
    for fold,(_,_,years) in prev.FOLDS.items():
        sub=table[table.fold.eq(fold)];ref=sub[sub.candidate.eq('incumbent')].set_index('year').loc[years]
        available=[]
        for name,group in sub.groupby('candidate',sort=False):
            values=group.set_index('year').loc[years];ratios={}
            for metric in ['rmse_all','rmse_clean','rmse_pollution','rmse_gt115']:
                ratios[metric]=(values[metric]/ref[metric]).to_numpy(float)
                assert np.isfinite(ratios[metric]).all()
            bias=(abs(values.bias_pollution)/np.maximum(abs(ref.bias_pollution),1e-8)).to_numpy(float)
            score=float(.45*ratios['rmse_pollution'].mean()+.35*ratios['rmse_gt115'].mean()+.10*bias.mean()+.10*ratios['rmse_all'].mean())
            row=dict(fold=fold,candidate=name,spec=json.loads(values.iloc[0].spec),score=score,
                     max_all=float(ratios['rmse_all'].max()),max_clean=float(ratios['rmse_clean'].max()),
                     max_high=float(ratios['rmse_pollution'].max()),mean_high=float(ratios['rmse_pollution'].mean()),
                     mean_gt115=float(ratios['rmse_gt115'].mean()),mean_bias=float(bias.mean()))
            available.append(row);summaries.append(dict(row,spec=json.dumps(row['spec'],sort_keys=True)))
        decisions[fold]={}
        for policy,a,c,h,m,t in [('guarded',1.05,1.10,1.05,.99,.98),('peak_tradeoff',1.10,1.15,1.10,1.02,.95)]:
            eligible=[r for r in available if r['candidate']!='incumbent' and r['max_all']<=a and
                      r['max_clean']<=c and r['max_high']<=h and r['mean_high']<=m and r['mean_gt115']<=t]
            chosen=min(eligible,key=lambda r:(r['score'],r['candidate'])) if eligible else next(r for r in available if r['candidate']=='incumbent')
            decisions[fold][policy]=dict(spec=chosen['spec'],inner_years=years,fallback=not bool(eligible),score=chosen['score'])
            event('selection_frozen',fold=fold,policy=policy,candidate=chosen['candidate'],fallback=not bool(eligible))
    pd.DataFrame(summaries).to_csv(OUT/'inner_candidate_summary.csv',index=False)
    frozen=dict(timestamp=stamp(),decisions=decisions,real_only=True,
                source_sha256=prev.sha(prev.SOURCE),inner_metrics_sha256=prev.sha(OUT/'inner_metrics.csv'),
                protocol_sha256=prev.sha(OUT/'protocol_before_training.json'),no_outer_selection=True)
    prev.dump(OUT/'inner_selection_frozen.json',frozen)
    return frozen


def outer_specs(frozen,fold):
    rows={'incumbent':dict(candidate='incumbent',id='incumbent')}
    for feature in FEATURES:
        for target in ['level','delta']:
            spec=next(x for x in raw_specs() if x['features']==feature and x['target']==target and
                      x['min_samples_leaf']==20 and x['scheme']=='unit')
            rows[f'{feature}_{target}_ablation']=dict(spec,alpha=1.,candidate=spec['id']+'_a1')
    for policy in ['guarded','peak_tradeoff']:rows[policy]=frozen['decisions'][fold][policy]['spec']
    return rows


def evaluate_outer(data,frozen):
    rows=[];bins=[];fits=[];source={str(prev.SOURCE):prev.sha(prev.SOURCE)}
    quality={'original_direction':pd.read_csv(prev.OLD/'accepted_quality.csv')}
    for fold,(end,val_end,_) in prev.FOLDS.items():
        ids=pd.read_csv(prev.OLD/f'fold_{fold}'/'eligible_training_clusters.csv').endpoint_id.to_numpy(int)
        real=data.iloc[ids].copy();val=data[data.date.gt(end)&data.date.le(val_end)]
        assert real.date.le(end).all()
        x=val[NAMES].to_numpy(float);y=val.PM25.to_numpy(float);realbank=None
        for seed in prev.SEEDS:
            for profile in PROFILES:
                old_folder=PAST/f'fold_{fold}'/f'seed_{seed}'/'environment_history_26'/profile/'guarded'
                old_path=old_folder/'predictor.joblib';source[str(old_path)]=prev.sha(old_path)
                incumbent=joblib.load(old_path)['model']
                old_pred=pd.read_csv(old_folder/'predictions.csv',float_precision='round_trip')
                np.testing.assert_allclose(incumbent.predict(val[HISTORY_NAMES].to_numpy(float)),old_pred.predicted_pm25,rtol=0,atol=1e-10)
                frame,flags=prev.generated_set(data,fold,seed,profile,quality,source)
                if frame is not None:frame=add_process(frame,data,frame.context_id.to_numpy(int))
                reused=profile=='real_only' and realbank is not None
                bank=realbank if reused else Bank(real,frame,seed)
                if profile=='real_only':realbank=bank
                before=bank.count
                event('outer_started',fold=fold,seed=seed,profile=profile)
                for policy,spec in outer_specs(frozen,fold).items():
                    model=compose(bank,spec,incumbent);pred,old,raw,mixed=model.predict_components(x)
                    assert np.isfinite(pred).all()
                    folder=OUT/f'fold_{fold}'/f'seed_{seed}'/profile/policy;folder.mkdir(parents=True,exist_ok=True)
                    pd.DataFrame(dict(date=val.date.to_numpy(),observed_pm25=y,predicted_pm25=pred,
                        incumbent_prediction=old,learner_level_prediction=raw,preclip_prediction=mixed,
                        previous_observed_pm25=val.PM25_lag1.to_numpy(float))).to_csv(folder/'predictions.csv',index=False)
                    joblib.dump(dict(model=model,feature_names=NAMES,spec=spec,history_cutoff='t-1',same_day=True),folder/'predictor.joblib',compress=3)
                    rows.append(dict(fold=fold,seed=seed,augmentation=profile,policy=policy,candidate=spec['candidate'],
                        spec=json.dumps(spec,sort_keys=True),n_train=len(real),n_generated=bank.n_generated,
                        **flags,**prev.metrics(y,pred)))
                    for b,(lo,hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                        mask=(y>lo)&(y<=hi);e=pred[mask]-y[mask]
                        bins.append(dict(fold=fold,seed=seed,augmentation=profile,policy=policy,bin_index=b,n=int(mask.sum()),
                            rmse=float(np.sqrt(np.mean(e*e))) if mask.any() else None,bias=float(e.mean()) if mask.any() else None))
                fits.append(dict(fold=fold,seed=seed,augmentation=profile,actual_new_fits=bank.count-before,real_fit_reused=reused))
                pd.DataFrame(rows).to_csv(OUT/'outer_metrics.csv',index=False)
                pd.DataFrame(bins).to_csv(OUT/'concentration_bin_metrics.csv',index=False)
                pd.DataFrame(fits).to_csv(OUT/'outer_fit_counts.csv',index=False)
                event('outer_complete',fold=fold,seed=seed,profile=profile,new_fits=bank.count-before,metric_rows=len(rows))
    assert len(rows)==3*3*3*7
    assert all(prev.sha(p)==s for p,s in source.items())
    prev.dump(OUT/'source_integrity.json',dict(unchanged=True,sha256=source))
    inner=pd.read_csv(OUT/'inner_fit_counts.csv')
    prev.dump(OUT/'experiment_complete.json',dict(completed=True,new_GAN_fits=0,reused_original_generators=9,
        inner_fits=int(inner.new_models.sum()+inner.incumbent_models.sum()),
        outer_new_fits=int(sum(r['actual_new_fits'] for r in fits)),outer_rows=len(rows),no_test_scoring=True,
        old_results_unchanged=True,not_a_new_blind_test=True))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['inner','outer'],required=True);args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(features=FEATURES,raw_candidates=raw_specs(),mixture_alpha=[.5,1.],seeds=prev.SEEDS,folds=prev.FOLDS,
        hgb=dict(prev.HGB),baseline='previous history26 real-training-selected guarded, same saved generator',
        real_weights='unit/flat2/flat4 based on ORIGINAL observed level >75, normalized sum=Nreal',
        synthetic_weights='0.25 each, no tail multiplier',delta_target='PM25[t]-PM25[t-1]',
        delta_reconstruction='previous observed PM25 + predicted delta; nonnegative final output',
        generator_constraints='original gate, domains, identities, quotas and training PM maximum unchanged',
        process_inputs='current driver minus previous REAL driver; generated current driver used for fake endpoints',
        date_season='training context endpoint date, sin/cos fixed period365.25',
        inner='two chronological annual real-only blocks; earlier incumbent policy fixed from previous round',
        guarded=dict(max_all=1.05,max_clean=1.10,max_high=1.05,mean_high=.99,mean_gt115=.98),
        peak_tradeoff=dict(max_all=1.10,max_clean=1.15,max_high=1.10,mean_high=1.02,mean_gt115=.95),
        score='.45*mean(high ratio)+.35*mean(>115 ratio)+.10*mean(abs high bias ratio)+.10*mean(all ratio)',
        fallback='incumbent if no candidate eligible',no_test_scoring=True,outer_used_for_selection=False,
        limitations=['rolling observed-history same-day estimation','reused exploratory validation',
                     'DI/RI statistical priors are not full chemical conservation','upstream final CTGAN scope unknown'])
    path=OUT/'protocol_before_training.json'
    if path.exists():assert prev.read_json(path)['protocol']==json.loads(json.dumps(protocol))
    else:prev.dump(path,dict(timestamp=stamp(),protocol=protocol))
    snapshot=OUT/'code_snapshot';snapshot.mkdir(exist_ok=True)
    for name in ['run_peak_process_optimization.py','peak_process_models.py','run_high_concentration_optimization.py','high_concentration_models.py']:
        dest=snapshot/name
        if not dest.exists():shutil.copyfile(ROOT/name,dest)
    prev.dump(OUT/f'runtime_code_sha256_{args.stage}.json',{name:prev.sha(ROOT/name) for name in
        ['run_peak_process_optimization.py','peak_process_models.py','run_high_concentration_optimization.py','high_concentration_models.py']})
    data=load_data()
    with threadpool_limits(limits=4):
        if args.stage=='inner':select_inner(data)
        else:evaluate_outer(data,prev.read_json(OUT/'inner_selection_frozen.json'))


if __name__=='__main__':main()
