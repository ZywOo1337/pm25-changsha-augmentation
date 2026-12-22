"""Independent raw-data mutation check for fixed probabilistic gate forecasts."""
from pathlib import Path
import hashlib,json,sys
import numpy as np,pandas as pd,joblib
from threadpoolctl import threadpool_limits
from audit_forecast_trajectory_20261025 import independent_data,independent_environment
from audit_forecast_hourly_chem_20261027 import independent_chem,chem_from_clock
from audit_forecast_retention_20261026 import anchor_from_clock,explicit_concentration_columns
from audit_forecast_recency_sensitivity_20261024 import one_row

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/forecast_regime_gate_20261027';PREV=ROOT/'outputs/forecast_hourly_chem_20261027'
def js(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def build(day,hourly,chemical,stamps,env):
    pm,ready,_,_=one_row(hourly,day,3);assert ready
    a,_=anchor_from_clock(hourly,day);normalized=explicit_concentration_columns()
    for c in normalized:pm[c]/=a
    e=independent_environment(pd.DatetimeIndex([day]),env).iloc[0].to_dict()
    c=chem_from_clock(stamps,chemical,day)
    return a,pd.DataFrame([{**pm,**e,**c}])

def predict(item,x,a):
    classifier=joblib.load(item['classifier']['path'])
    with threadpool_limits(limits=2):prob=classifier.predict_proba(x)[0,1]
    blocks=np.empty((2,4))
    for entry in item['experts']:
        assert sha(entry['path'])==entry['sha256'];m=joblib.load(entry['path'])
        with threadpool_limits(limits=2):blocks[entry['state'],entry['head']]=max(m.predict(x)[0],0)*a
    def blend(p):return float(np.mean((1-p)*blocks[0]+p*blocks[1]))
    return np.array([prob,blend(prob),blend(item['train_frequency'])])

def main():
    assert js(PREV/'independent_verification.json')['passed'] and js(OUT/'completion.json')['completed']
    protected=js(OUT/'protected_sources.json');assert all(sha(p)==v for p,v in protected.items())
    dates,days,hourly,labels,target,complete,pm,paired,env=independent_data()
    cdates,stamps,chem=independent_chem();np.testing.assert_array_equal(dates,cdates)
    saved=pd.read_csv(PREV/'features_CHEM_REGION.csv',float_precision='round_trip');columns=js(OUT/'feature_names.json');assert list(saved.columns)==columns
    ledger=js(OUT/'fit_ledger.json');records=[]
    samples={'2018':['2018-03-01','2018-12-01'],'2019':['2019-09-21','2020-02-29'],'2020':['2020-12-28','2021-01-05']}
    for item in ledger:
        assert sha(item['classifier']['path'])==item['classifier']['sha256']
        for date in samples[item['fold']]:
            day=pd.Timestamp(date);i=int(np.flatnonzero(dates==date)[0]);assert paired[i]
            a,base=build(day,hourly,chem,stamps,env);base=base[columns]
            np.testing.assert_allclose(base.to_numpy(),saved.iloc[[i]].to_numpy(),atol=1e-8,rtol=1e-12,equal_nan=True)
            initial=predict(item,base,a)
            for fill in [np.nan,987654.321]:
                past=hourly.copy();past.loc[past.index>day-pd.Timedelta(hours=3),:]=fill
                c=chem.copy();c[stamps>day-pd.Timedelta(hours=3)]=fill
                daily=env.copy();daily.loc[daily.index>=day-pd.Timedelta(days=1),:]=fill
                a2,x=build(day,past,c,stamps,daily);x=x[columns]
                np.testing.assert_allclose(a,a2,rtol=0,atol=0);np.testing.assert_allclose(x,base,atol=1e-8,rtol=1e-12,equal_nan=True)
                pred=predict(item,x,a2);np.testing.assert_allclose(pred,initial,rtol=0,atol=0)
                records.append(dict(fold=item['fold'],date=date,fill='NaN' if np.isnan(fill) else fill,probability=initial[0],gate_prediction=initial[1],constant_prediction=initial[2],same_after_mutation=True))
    assert len(records)==12 and all(sha(p)==v for p,v in protected.items())
    result=dict(passed=True,numeric_cap='2021-02-21',independently_reconstructed_input_columns=len(columns),cases=records,mutation_checks=len(records),latest_pollutant_allowed='D-1 21:00',latest_daily_environment='D-2',mutated_PM_NO2_O3_history_after_cutoff_and_environment_after_lag2=True,model_probability_and_both_mixture_predictions_unchanged=True,protected_sources_unchanged=True,limitations=['3h real latency and archive timezone remain assumptions','prior already independently audited state labels and numerical model replays'])
    (OUT/'future_mutation_independent_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
