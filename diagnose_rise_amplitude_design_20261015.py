"""Read-only, zero-fit inventory for a prospective rise-amplitude ablation.

Thresholds are computed from each real training prefix only. Validation groups
are posthoc diagnostics and are never used to choose the quantile or multiplier.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'outputs/phase_increment_20261015'
OUT = ROOT / 'diagnostics/rise_amplitude_design_20261015'
FULL_NAMES = ['PM25','MDA8','NO2','BLH','RH','SLP','SSR','T2m','TCC',
              'U10','V10','U100','V100','U500','V500','U850','V850','TP',
              'WS','DI','RI_proxy']
SOURCES = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    path = Path(path).resolve()
    SOURCES[str(path)] = sha(path)
    frame = pd.read_csv(path, float_precision='round_trip')
    if 'context_date' in frame:
        dates = pd.to_datetime(frame.context_date)
    elif 'date' in frame:
        dates = pd.to_datetime(frame.date)
    else:
        raise ValueError('No audited date column')
    assert dates.max() <= pd.Timestamp('2023-08-31')
    return frame


def episodes_and_windows(dates):
    """Distinct contiguous target-day episodes; max cardinality 8-day windows.

    A history plus target occupies [target-7days,target], requiring target
    separation >=8 days for disjoint intervals. Equal interval lengths make
    chronological greedy selection maximum cardinality.
    """
    days = sorted(set(pd.to_datetime(dates)))
    episodes = sum(i == 0 or (day-days[i-1]).days != 1 for i,day in enumerate(days))
    counts = []
    for gap in (7,8):
        accepted = []
        for day in days:
            if not accepted or (day-accepted[-1]).days >= gap:
                accepted.append(day)
        counts.append(len(accepted))
    return episodes, *counts


def inventory(frame, threshold, label, stage, family, arm='real_only', seed=None):
    y = frame.PM25.to_numpy(float)
    delta = y-frame.PM25_lag1.to_numpy(float)
    positive = delta[delta>0]
    dates = frame.context_date
    masks = dict(positive=delta>0, fast=delta>=threshold,
                 high_fast=(delta>=threshold)&(y>75), increment_gt80=delta>80,
                 increment_gt100=delta>100, high_positive=(delta>0)&(y>75))
    result = dict(stage=stage, prefix=label, family=family, arm=arm, seed=seed,
                  n=len(y), n_positive=len(positive), real_positive_q90=threshold,
                  positive_q50=float(np.quantile(positive,.5)),
                  positive_q75=float(np.quantile(positive,.75)),
                  positive_q90=float(np.quantile(positive,.9)),
                  maximum_increment=float(delta.max()))
    for group,mask in masks.items():
        event_n, history_disjoint_n, disjoint_n = episodes_and_windows(dates[mask])
        result[f'{group}_n'] = int(mask.sum())
        result[f'{group}_unique_context_n'] = int(frame.loc[mask,'context_id'].nunique())
        result[f'{group}_contiguous_episodes'] = event_n
        result[f'{group}_disjoint_prior7day_windows'] = history_disjoint_n
        result[f'{group}_disjoint_8day_windows'] = disjoint_n
    return result


def error_summary(error, mask):
    n = int(mask.sum())
    return dict(n=n, RMSE=float(np.sqrt(np.mean(error[mask]**2))) if n else None,
                MAE=float(np.mean(abs(error[mask]))) if n else None,
                bias=float(error[mask].mean()) if n else None)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    training = []
    validation = []
    generated = []
    mass = []
    metrics = []
    dates_rows = []
    training_paths = (sorted(SOURCE.glob('inner/year_*/real_training_inputs.csv')) +
                      sorted(SOURCE.glob('fold_*/real_training_inputs.csv')))
    for path in training_paths:
        prefix = path.parent.name
        stage = 'inner' if path.parent.parent.name == 'inner' else 'outer'
        real = read(path)
        y = real.PM25.to_numpy(float)
        delta = y-real.PM25_lag1.to_numpy(float)
        positive = delta>0
        threshold = float(np.quantile(delta[positive],.9,method='linear'))
        training.append(inventory(real,threshold,prefix,stage,'real_training'))
        for i in np.flatnonzero(delta>=threshold):
            dates_rows.append(dict(prefix=prefix,stage=stage,date=real.context_date.iloc[i],
                                   context_id=int(real.context_id.iloc[i]),PM25=y[i],
                                   observed_lag1=float(real.PM25_lag1.iloc[i]),increment=delta[i],
                                   threshold=threshold))
        old_weight = np.where(y>75,8.,1.)
        old_weight /= old_weight.mean()
        multiplier = np.where(delta>=threshold,4.,1.)
        new_weight = old_weight.copy()
        scale = old_weight[positive].sum() / np.sum(old_weight[positive]*multiplier[positive])
        new_weight[positive] *= multiplier[positive]*scale
        np.testing.assert_allclose(new_weight[positive].sum(),old_weight[positive].sum(),atol=1e-12)
        np.testing.assert_array_equal(new_weight[~positive],old_weight[~positive])
        fast = delta>=threshold
        mass.append(dict(prefix=prefix,stage=stage,threshold=threshold,
                         old_real_weight_total=float(old_weight.sum()),
                         new_real_weight_total=float(new_weight.sum()),
                         old_real_rise_mass=float(old_weight[positive].sum()),
                         new_real_rise_mass=float(new_weight[positive].sum()),
                         old_fast_mass=float(old_weight[fast].sum()),
                         new_fast_mass=float(new_weight[fast].sum()),
                         old_fast_fraction_of_real_rise_mass=float(old_weight[fast].sum()/old_weight[positive].sum()),
                         new_fast_fraction_of_real_rise_mass=float(new_weight[fast].sum()/new_weight[positive].sum()),
                         real_rise_normalizer=scale,
                         ordinary_positive_multiplier=scale,
                         fast_positive_multiplier=4*scale,
                         synthetic_per_row_weight_unchanged=.25))
        val = read(path.parent/'validation_inputs.csv')
        validation.append(inventory(val,threshold,prefix,stage,'validation_posthoc'))
        for gpath in sorted(path.parent.glob('seed_*/*/generated_training.csv')):
            extra = read(gpath)
            extra[FULL_NAMES] = extra[FULL_NAMES].astype(np.float32)
            seed = int(gpath.parent.parent.name.split('_')[1])
            generated.append(inventory(extra,threshold,prefix,stage,'generated',gpath.parent.name,seed))
        pred_paths = sorted(path.parent.glob('*/phase_increment/predictions.csv'))
        if stage == 'outer':
            pred_paths = sorted(path.parent.glob('seed_*/*/phase_increment/predictions.csv'))
        for ppath in pred_paths:
            pred = read(ppath)
            np.testing.assert_array_equal(pred.date.astype(str),val.context_date.astype(str))
            obs = pred.observed_pm25.to_numpy(float)
            lag = pred.observed_lag1.to_numpy(float)
            np.testing.assert_array_equal(obs,val.PM25.to_numpy(float))
            np.testing.assert_array_equal(lag,val.PM25_lag1.to_numpy(float))
            d = obs-lag
            masks = dict(all_rise=d>0, high_rise=(d>0)&(obs>75),
                         fast_rise=d>=threshold, high_fast=(d>=threshold)&(obs>75),
                         increment_gt80=d>80,increment_gt100=d>100)
            for group,mask in masks.items():
                for estimate,target in [('rise_magnitude',d),('predicted_pm25',obs),
                                        ('tail_prediction',obs)]:
                    row = dict(prefix=prefix,stage=stage,
                               configuration=str(ppath.parent.parent.relative_to(path.parent)),
                               group=group, estimate=estimate, threshold=threshold,
                               scope='saved validation predictions only; no train resubstitution metrics',
                               **error_summary(pred[estimate].to_numpy(float)-target,mask))
                    if mask.any():
                        row['mean_observed_increment'] = float(d[mask].mean())
                        row['mean_rise_probability'] = float(pred.rise_probability.to_numpy(float)[mask].mean())
                    metrics.append(row)
    pd.DataFrame(training).to_csv(OUT/'real_training_inventory.csv',index=False)
    pd.DataFrame(validation).to_csv(OUT/'validation_posthoc_inventory.csv',index=False)
    pd.DataFrame(generated).to_csv(OUT/'generated_inventory_float32_restored.csv',index=False)
    pd.DataFrame(mass).to_csv(OUT/'prospective_weight4_preserved_real_rise_mass.csv',index=False)
    pd.DataFrame(metrics).to_csv(OUT/'saved_phase_rise_expert_validation_group_errors.csv',index=False)
    pd.DataFrame(dates_rows).to_csv(OUT/'real_training_fast_rise_dates.csv',index=False)
    qcode = ROOT/'run_quantile_tail_optimization.py'
    qhelper = ROOT/'quantile_tail_models.py'
    phasecode = ROOT/'run_phase_increment_20261015.py'
    bankcode = ROOT/'run_high_concentration_optimization.py'
    for path in (qcode,qhelper,phasecode,bankcode):
        SOURCES[str(path.resolve())] = sha(path)
    qtext = qcode.read_text(encoding='utf-8')
    ptext = phasecode.read_text(encoding='utf-8')
    assert 'fit_quantile_tail(reference, bank.x, bank.y' in qtext
    assert 'self.real_y=real.PM25.to_numpy(float)' in bankcode.read_text(encoding='utf-8')
    assert "('rise_magnitude',rise,delta,'regressor')" in ptext
    summary = dict(actual_new_fits=0, source_files=len(SOURCES),
                   real_prefixes=len(training),generated_configurations=len(generated),
                   validation_error_rows=len(metrics),
                   fast_threshold='linear q90 of strictly positive delta on each real training prefix only',
                   event_definition='consecutive distinct selected context target dates',
                   disjoint_definition='Greedy maximum cardinality; prior7day history only separated >=7days; complete target plus prior7day separated >=8days',
                   generated_float32_restored=FULL_NAMES,
                   proposed_weight4='Only real positive rows; multiply fast by4, rescale all real-positive weights to preserve their original total; real nonrise and generated .25 unchanged',
                   prior_quantile_scope='Prior q75 applied to PM25 concentration on all tail rows, not rise-only positive increment; previous phase rise expert used squared-error on delta>0',
                   validation_scope='Posthoc diagnosis with stored predictions; no thresholds or model selection based on validation',
                   no_read_after_date='2023-08-31',
                   source_sha256=SOURCES)
    assert all(sha(path)==digest for path,digest in SOURCES.items())
    summary['source_files_unchanged'] = True
    (OUT/'inventory_audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='source_sha256'},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
