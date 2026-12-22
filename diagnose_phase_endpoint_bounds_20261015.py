"""Post-fit, outcome-aware diagnostics, never deployable or selectable models.

Only saved validation predictions are read. No fitting or estimator imports.
The interval projection is a mathematical lower error bound for arbitrary phase
probabilities with these *fixed learned endpoints*, not achievable performance.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/phase_increment_20261015'
DEST=OUT/'endpoint_diagnostics'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    assert json.loads((OUT/'experiment_complete.json').read_text(encoding='utf-8'))['completed']
    if DEST.exists():raise FileExistsError('Refusing to overwrite fixed diagnostics')
    DEST.mkdir()
    protected=json.loads((OUT/'source_integrity_after.json').read_text(encoding='utf-8'))['source_sha256']
    assert all(sha(path)==value for path,value in protected.items())
    sources={str(Path(__file__).resolve()):sha(__file__)}
    paths=sorted(OUT.glob('fold_*/seed_*/*/phase_increment/predictions.csv'))
    assert len(paths)==27
    rows,summary,bins,peaks=[],[],[],[]
    for path in paths:
        sources[str(path.resolve())]=sha(path)
        d=pd.read_csv(path,float_precision='round_trip')
        fold=path.parents[3].name.removeprefix('fold_');seed=int(path.parents[2].name.removeprefix('seed_'));arm=path.parents[1].name
        y=d.observed_pm25.to_numpy(float);lag=d.observed_lag1.to_numpy(float)
        p=d.rise_probability.to_numpy(float);rise=d.rise_magnitude.to_numpy(float);fall=d.nonrise_magnitude.to_numpy(float)
        base=d.base_prediction.to_numpy(float);fraction=d.mixing_fraction.to_numpy(float)
        assert ((p>=0)&(p<=1)).all() and ((fraction>=0)&(fraction<=1)).all()
        assert (rise>=0).all() and ((fall>=0)&(fall<=lag)).all()
        low=base+fraction*(lag-fall-base);high=base+fraction*(lag+rise-base)
        prediction=low+p*(high-low)
        np.testing.assert_allclose(prediction,d.predicted_pm25.to_numpy(float),rtol=0,atol=1e-10)
        assert (low<=high+1e-12).all()
        known_phase=np.where(y>lag,high,low)
        projection=np.clip(y,low,high)
        # A samplewise necessary bound, including cases where learned phase is right.
        assert (abs(projection-y)<=abs(prediction-y)+1e-10).all()
        key=dict(fold=fold,seed=seed,arm=arm)
        trace=pd.DataFrame(dict(**key,date=d.date,observed_pm25=y,observed_lag1=lag,
            learned_probability=p,observed_rise=y>lag,phase_class_prediction=p>=.5,
            learned_prediction=prediction,lower_endpoint=low,upper_endpoint=high,
            true_phase_counterfactual=known_phase,outcome_projection_lower_bound=projection,
            target_above_upper=y>high,target_below_lower=y<low,
            above_upper_gap=np.maximum(0.,y-high),below_lower_gap=np.maximum(0.,low-y)))
        rows.append(trace)
        for label,mask in [('all',np.ones(len(y),bool)),('high',y>75),('gt115',y>115),('gt150',y>150)]:
            error=prediction[mask]-y[mask];ke=known_phase[mask]-y[mask];oe=projection[mask]-y[mask]
            record=dict(**key,band=label,n=int(mask.sum()),n_above_upper=int((y[mask]>high[mask]).sum()),
                n_below_lower=int((y[mask]<low[mask]).sum()),
                learned_rmse=float(np.sqrt(np.mean(error**2))) if len(error) else None,
                known_phase_counterfactual_rmse=float(np.sqrt(np.mean(ke**2))) if len(ke) else None,
                interval_oracle_rmse_lower_bound=float(np.sqrt(np.mean(oe**2))) if len(oe) else None)
            summary.append(record)
        for index,(lo,hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
            mask=(y>lo)&(y<=hi)
            bins.append(dict(**key,bin_index=index,n=int(mask.sum()),n_above_upper=int((y[mask]>high[mask]).sum()),
                n_below_lower=int((y[mask]<low[mask]).sum()),
                interval_oracle_rmse_lower_bound=float(np.sqrt(np.mean((projection[mask]-y[mask])**2))) if mask.any() else None))
        peak=int(np.argmax(y));peaks.append(trace.iloc[peak].to_dict())
    pd.concat(rows,ignore_index=True).to_csv(DEST/'all_dates_fixed_endpoint_trace.csv',index=False)
    pd.DataFrame(summary).to_csv(DEST/'fixed_endpoint_bounds_by_band.csv',index=False)
    pd.DataFrame(bins).to_csv(DEST/'fixed_endpoint_bounds_by_bin.csv',index=False)
    pd.DataFrame(peaks).to_csv(DEST/'actual_highest_day_endpoint_trace.csv',index=False)
    assert all(sha(path)==value for path,value in sources.items())
    assert all(sha(path)==value for path,value in protected.items())
    result=dict(verified=True,new_fits=0,configurations=27,date_rows=sum(len(x) for x in rows),
        band_rows=len(summary),bin_rows=len(bins),peak_rows=len(peaks),
        diagnostic_only=True,outcome_aware=True,not_achievable_performance=True,
        selection_or_hyperparameters_changed=False,source_sha256=sources)
    (DEST/'diagnostic_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'},ensure_ascii=False))


if __name__=='__main__':main()
