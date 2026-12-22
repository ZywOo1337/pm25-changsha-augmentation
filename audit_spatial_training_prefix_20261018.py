"""Zero-predictive-fit quality and information audit of three capped CSVs.

No workbook, late-period result, predictor, or internal validation is read.
Nearest-pair geometry is descriptive; it does not establish conditional signal.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import itertools
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data/multicity_training_prefix_20261018'
OUT=ROOT/'diagnostics/spatial_data_audit_20261018'
CITIES=['长沙','湘潭','株洲']
ENV=['MDA8','NO2','BLH','RH','SLP','SSR','T2m','TCC','U10','V10','U100','V100','U500','V500','U850','V850','TP']
FOLDS=[('2018','2018-03-01','2019-02-28'),('2019','2019-03-01','2020-02-29'),('2020','2020-03-01','2021-02-21')]
SOURCES={}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path=Path(path).resolve();h=sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)]==h,path
    SOURCES[str(path)]=h
    return path


def dump(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def correlation(x,y):
    x,y=np.asarray(x,float),np.asarray(y,float)
    keep=np.isfinite(x)&np.isfinite(y);x,y=x[keep],y[keep]
    if len(x)<3 or np.std(x)==0 or np.std(y)==0:
        return dict(n=len(x),pearson=None,spearman=None)
    return dict(n=len(x),pearson=float(np.corrcoef(x,y)[0,1]),spearman=float(spearmanr(x,y).statistic))


def main():
    if OUT.exists():raise FileExistsError('Existing audit preserved; no overwrite.')
    OUT.mkdir(parents=True)
    track(__file__)
    dump(OUT/'protocol_before_audit.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),
        numeric_sources=[str(DATA/f'{city}.csv') for city in CITIES],numeric_cap='2021-02-21',new_predictive_fits=0,
        workbooks_read=False,no_internal_or_outer_validation=True,
        primary_features='Each neighbor lag1,lag2,lag3,lag1-lag2: eight fixed tree features, last feature algebraically redundant',
        correlation_lags=list(range(-3,4)),lag_convention='corr(Changsha_PM_t,neighbor_PM_t_minus_lag); negative lags are retrospective training-only descriptions, never predictors',
        matching='Queries from 2018-03-01 onward. Match only earlier date at least8days away with Changsha_previous_PM difference<=5, choosing minimum RMS standardized current ENV20 distance; expanding earlier-reference scaler only. No current PM target used to choose pair.',
        matching_limit='Approximate matching does not control ENV exactly, overlapping pairs are dependent, no conditional-independence/predictive/transport-causality claim',
        matching_threshold=.75,symmetric_score_sensitivity='Exclude rows touching either 1% score tail in any city at date and previous3dates; direction/meaning unknown; descriptive only, no primary data removal',
        score_fences='Within complete capped training prefix, not an operational threshold or validation statistic'))
    manifest=json.loads(track(DATA/'source_manifest.json').read_text(encoding='utf-8'))
    assert manifest['completed'] and manifest['numeric_cap']=='2021-02-21'
    expected={row['city']:row for row in manifest['workbooks']}
    tables={};quality=[];columns=None
    for city in CITIES:
        path=track(DATA/f'{city}.csv')
        assert sha(path)==expected[city]['prefix_sha256']
        table=pd.read_csv(path,float_precision='round_trip')
        if columns is None:columns=list(table.columns)
        assert list(table.columns)==columns
        dates=pd.to_datetime(table.Date,format='%Y-%m-%d',errors='raise')
        assert len(table)==2185 and dates.iloc[0]==pd.Timestamp('2015-03-01') and dates.iloc[-1]==pd.Timestamp('2021-02-21')
        assert (dates.diff().dropna()==pd.Timedelta(days=1)).all()
        numeric=table.drop(columns='Date').apply(pd.to_numeric,errors='coerce')
        original_nonmissing=table.drop(columns='Date').notna()
        invalid_cast=int((numeric.isna()&original_nonmissing).sum().sum())
        finite=np.isfinite(numeric.to_numpy())
        domains={}
        for name in ['PM25','MDA8','NO2','BLH','SSR','TP']:
            domains[name+'_negative']=int((numeric[name]<0).sum())
            domains[name+'_below_minus_1e8']=int((numeric[name] < -1e-8).sum())
        domains['RH_outside_0_100']=int(((numeric.RH<0)|(numeric.RH>100)).sum())
        domains['TCC_outside_0_1']=int(((numeric.TCC<0)|(numeric.TCC>1)).sum())
        quality.append(dict(city=city,rows=len(table),first_date=str(dates.iloc[0].date()),last_date=str(dates.iloc[-1].date()),
            missing_cells=int(table.isna().sum().sum()),invalid_numeric_casts=invalid_cast,
            nonfinite_numeric_cells=int((~finite).sum()),duplicate_dates=int(dates.duplicated().sum()),
            duplicate_complete_rows=int(table.duplicated().sum()),duplicate_numeric_rows=int(numeric.duplicated().sum()),
            constant_columns=[name for name in numeric if numeric[name].nunique(dropna=False)<=1],domains=domains,
            PM_min=float(numeric.PM25.min()),PM_max=float(numeric.PM25.max()),PM_high_count=int((numeric.PM25>75).sum()),
            location_provenance='City inferred from user-supplied filename; no in-sheet coordinate/site identifier',
            imputation_provenance='Final CTGAN-imputed dataset; no per-cell imputation mask or original data supplied in these capped CSVs'))
        tables[city]=table
    assert all(row['missing_cells']==0 and row['nonfinite_numeric_cells']==0 and row['invalid_numeric_casts']==0 for row in quality)
    for city in CITIES[1:]:np.testing.assert_array_equal(tables[city].Date,tables['长沙'].Date)
    dump(OUT/'quality.json',dict(passed_basic_finite_date_checks=True,cities=quality,source_manifest_verified=True))
    all_identity=[];row_identity=[]
    for left,right in itertools.combinations(CITIES,2):
        a,b=tables[left],tables[right]
        equal=[]
        for name in columns[1:]:
            x,y=a[name].to_numpy(float),b[name].to_numpy(float)
            eq=x==y;equal.append(eq)
            all_identity.append(dict(left_city=left,right_city=right,column=name,all_values_identical=bool(eq.all()),
                exact_equal_rows=int(eq.sum()),exact_equal_fraction=float(eq.mean()),
                mean_absolute_difference=float(abs(x-y).mean()),maximum_absolute_difference=float(abs(x-y).max()),
                **correlation(x,y)))
        all_equal=np.stack(equal,axis=1).all(axis=1)
        row_identity.append(dict(left_city=left,right_city=right,numeric_rows_all_identical=int(all_equal.sum()),
                                 complete_numeric_tables_identical=bool(all_equal.all())))
    pd.DataFrame(all_identity).to_csv(OUT/'cross_city_column_identity.csv',index=False)
    dump(OUT/'cross_city_row_identity.json',row_identity)
    pm={city:tables[city].PM25.to_numpy(float) for city in CITIES}
    dates=tables['长沙'].Date.to_numpy(str);n=len(dates)
    score_clean=np.ones(n,bool);score_fences=[]
    for city in CITIES:
        score=tables[city].anomaly_score.to_numpy(float);low,high=np.quantile(score,[.01,.99])
        inside=(score>=low)&(score<=high);score_clean &= inside
        score_fences.append(dict(city=city,q01=float(low),q99=float(high),outside_count=int((~inside).sum()),
                                 score_direction_known=False,no_primary_rows_removed=True))
    touch_clean=score_clean.copy()
    for lag in [1,2,3]:touch_clean[lag:] &= score_clean[:-lag]
    touch_clean[:3]=False
    dump(OUT/'score_sensitivity_definition.json',dict(fences=score_fences,score_clean_dates=int(score_clean.sum()),
         date_and_past3_allcities_clean_dates=int(touch_clean.sum()),not_imputation_flags=True,
         no_primary_data_excluded=True,highly_selected_subgroup_not_unbiased_evaluation=True))
    correlations=[]
    for city in ['湘潭','株洲']:
        for lag in range(-3,4):
            target=np.arange(max(lag,0),min(n,n+lag));source=target-lag
            for subset,mask in [('all_prefix',np.ones(len(target),bool)),('symmetric_score_central98',touch_clean[target]&touch_clean[source])]:
                correlations.append(dict(city=city,lag=lag,subgroup=subset,**correlation(pm['长沙'][target[mask]],pm[city][source[mask]])))
    pd.DataFrame(correlations).to_csv(OUT/'PM_crosscorrelations.csv',index=False)
    gradient=[]
    intervals=[('all_prefix',dates[3],dates[-1])]+FOLDS
    for label,start,end in intervals:
        ids=np.flatnonzero((dates>=start)&(dates<=end)&(np.arange(n)>=3))
        for city in ['湘潭','株洲']:
            for lag in [1,2,3]:
                x=pm[city][ids-lag]-pm['长沙'][ids-1]
                y=pm['长沙'][ids]-pm['长沙'][ids-1]
                for subgroup,mask in [('all',np.ones(len(ids),bool)),('symmetric_score_central98',touch_clean[ids])]:
                    gradient.append(dict(period=label,city=city,lag=lag,subgroup=subgroup,
                        definition='neighbor_PM_t-lag minus Changsha_PM_t-1 versus Changsha_current_increment',
                        **correlation(x[mask],y[mask])))
    pd.DataFrame(gradient).to_csv(OUT/'past_regional_difference_vs_local_increment.csv',index=False)
    local=tables['长沙'];env=local[ENV].to_numpy(float)
    ws=np.sqrt(local.U10.to_numpy()**2+local.V10.to_numpy()**2)
    env=np.column_stack([env,ws,ws*local.BLH.to_numpy(),local.NO2.to_numpy()+local.MDA8.to_numpy()])
    pairs=[]
    for q in np.flatnonzero(dates>='2018-03-01'):
        refs=np.arange(3,q-7)
        if not len(refs):continue
        scale=env[refs].std(axis=0,ddof=0);scale[scale==0]=1
        candidates=refs[abs(pm['长沙'][refs-1]-pm['长沙'][q-1])<=5]
        if not len(candidates):continue
        distance=np.sqrt(np.mean(((env[candidates]-env[q])/scale)**2,axis=1))
        pick=int(distance.argmin());r=int(candidates[pick]);dist=float(distance[pick])
        row=dict(query_date=dates[q],reference_date=dates[r],query_position=int(q),reference_position=r,
            environment_RMS_standardized_distance=dist,local_lag1_difference=float(pm['长沙'][q-1]-pm['长沙'][r-1]),
            local_current_difference=float(pm['长沙'][q]-pm['长沙'][r]),
            score_sensitivity_clean=bool(touch_clean[q]&touch_clean[r]),
            local_lag2_difference=float(pm['长沙'][q-2]-pm['长沙'][r-2]),
            local_lag3_difference=float(pm['长沙'][q-3]-pm['长沙'][r-3]))
        for city in ['湘潭','株洲']:
            for lag in [1,2,3]:row[f'{city}_lag{lag}_difference']=float(pm[city][q-lag]-pm[city][r-lag])
            row[f'{city}_lag1minuslag2_difference']=float((pm[city][q-1]-pm[city][q-2])-(pm[city][r-1]-pm[city][r-2]))
        pairs.append(row)
    pairs=pd.DataFrame(pairs);pairs.to_csv(OUT/'local_state_environment_matched_pairs.csv',index=False)
    pair_corr=[]
    features=['local_lag1_difference','local_lag2_difference','local_lag3_difference']+[name for name in pairs if ('湘潭' in name or '株洲' in name)]
    for label,start,end in intervals:
        period=pairs.query_date.between(start,end)
        for scope,scope_mask in [('nearest_earlier',np.ones(len(pairs),bool)),('ENV_RMS_le_0_75',pairs.environment_RMS_standardized_distance.le(.75).to_numpy())]:
            for subgroup,clean in [('all',np.ones(len(pairs),bool)),('symmetric_score_central98',pairs.score_sensitivity_clean.to_numpy())]:
                mask=period.to_numpy()&scope_mask&clean
                for feature in features:
                    pair_corr.append(dict(period=label,matching_scope=scope,subgroup=subgroup,feature=feature,
                        mean_ENV_RMS_distance=float(pairs.loc[mask,'environment_RMS_standardized_distance'].mean()) if mask.any() else None,
                        **correlation(pairs.loc[mask,feature],pairs.loc[mask,'local_current_difference'])))
    pd.DataFrame(pair_corr).to_csv(OUT/'matched_difference_correlations.csv',index=False)
    dump(OUT/'matching_support.json',dict(queries=len(pairs),unique_reference_days=int(pairs.reference_date.nunique()),
         ENV_RMS_quantiles={str(q):float(pairs.environment_RMS_standardized_distance.quantile(q)) for q in [0,.25,.5,.75,1]},
         median_abs_local_lag1_difference=float(pairs.local_lag1_difference.abs().median()),
         strict_RMS_le_0_75_pairs=int(pairs.environment_RMS_standardized_distance.le(.75).sum()),
         targets_not_used_for_pair_choice=True,expanding_reference_only_ENV_scaler=True,
         predictive_models_fitted=0,conditional_independence_established=False))
    for path,h in SOURCES.items():assert sha(path)==h,path
    dump(OUT/'source_hashes.json',SOURCES)
    products={str(path.resolve()):sha(path) for path in OUT.rglob('*') if path.is_file()}
    dump(OUT/'completion_receipt.json',dict(completed=True,passed=True,new_predictive_fits=0,new_GAN_fits=0,
         numeric_cap='2021-02-21',rows_per_city=2185,no_workbook_read=True,no_internal_or_outer_validation_read=True,
         all_original_sources_unchanged=True,products=products))
    print(pd.DataFrame(quality)[['city','rows','missing_cells','nonfinite_numeric_cells','duplicate_dates','PM_min','PM_max','PM_high_count']].to_string(index=False))
    print(pd.DataFrame(all_identity).query('column=="PM25"')[['left_city','right_city','exact_equal_fraction','pearson','spearman']].to_string(index=False))
    print(pd.DataFrame(correlations).query('subgroup=="all_prefix"').to_string(index=False))
    print(pd.DataFrame(pair_corr).query('period=="all_prefix" and matching_scope=="ENV_RMS_le_0_75" and subgroup=="all"').to_string(index=False))


if __name__=='__main__':main()
