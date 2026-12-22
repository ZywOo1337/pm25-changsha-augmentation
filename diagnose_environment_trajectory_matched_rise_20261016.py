"""Zero-fit train/validation comparison of the same rise amplitude target."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'outputs/environment_trajectory_20261016'
BASE=ROOT/'diagnostics/environment_trajectory_result_review_20261016'
OUT=BASE/'matched_rise_target'
FOLDS=('main','historical_2020','historical_2021')
SEEDS=(42,2026,3407)
MODES=('baseline','stats_rise','raw_rise')
HASHES={}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path=Path(path).resolve();digest=sha(path)
    assert str(path) not in HASHES or HASHES[str(path)]==digest
    HASHES[str(path)]=digest
    return path


def read(path):return pd.read_csv(track(path),float_precision='round_trip')


def write(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def main():
    complete=json.loads(track(RUN/'experiment_complete.json').read_text(encoding='utf-8'))
    assert complete['completed'] and complete['actual_new_fits']==84
    assert not OUT.exists(),'Refusing overwrite'
    OUT.mkdir()
    track(__file__)
    write(OUT/'protocol_before_matched_target_diagnosis.json',dict(new_fits=0,new_draws=0,
        validation_subset='observed_pm25>75 and observed_pm25-observed_lag1>0',
        prediction_target='rise_magnitude=max(0,q75 rise head); target=observed_pm25-observed_lag1',
        training_comparison='Existing training_only high_rise group, same rise magnitude target and grouping rule',
        aggregation='Each seed metric first, then three fixed seed mean; not ensemble RMSE',
        cases='3 folds x3 GAN seeds x3 fixed rise head configurations =27 seed rows,9 means',
        final_concentration_metrics_kept_separate=True,
        caveat='Training/validation covariate and target distributions differ. Training heads optimize weighted q75; RMSE is descriptive. No causal proof or model selection.',
        phase_score_is_tail_weighted_not_naturally_calibrated=True,
        no_numeric_parse_after_20230831=True))
    training=read(BASE/'training_only/all81_training_group_metrics.csv')
    training=training[training.group.eq('high_rise')]
    assert len(training)==27
    rows=[]
    for fold in FOLDS:
        for seed in SEEDS:
            old=None
            for mode in MODES:
                frame=read(RUN/f'fold_{fold}/seed_{seed}/parent_epoch100/{mode}/predictions.csv')
                assert frame.date.max()<='2023-08-31' and frame.date.is_unique
                y=frame.observed_pm25.to_numpy(float)
                delta=y-frame.observed_lag1.to_numpy(float)
                mask=(y>75)&(delta>0)
                up=frame.rise_magnitude.to_numpy(float)
                p=frame.rise_probability.to_numpy(float)
                if old is None:old=frame
                else:
                    for key in ('date','observed_pm25','observed_lag1','rise_probability','base_prediction',
                                'mixing_fraction','nonrise_magnitude'):
                        np.testing.assert_array_equal(frame[key],old[key])
                error=up[mask]-delta[mask]
                concentration_error=frame.predicted_pm25.to_numpy(float)[mask]-y[mask]
                tr=training[training.fold.eq(fold)&training.seed.eq(seed)&training['mode'].eq(mode)]
                assert len(tr)==1
                tr=tr.iloc[0]
                rows.append(dict(fold=fold,seed=seed,mode=mode,n_validation_high_rise=int(mask.sum()),
                    observed_delta_mean=float(np.mean(delta[mask])),predicted_up_mean=float(np.mean(up[mask])),
                    rise_delta_rmse=float(np.sqrt(np.mean(error**2))),rise_delta_bias=float(np.mean(error)),
                    rise_delta_mae=float(np.mean(np.abs(error))),rise_delta_below_fraction=float(np.mean(error<0)),
                    rise_delta_above_fraction=float(np.mean(error>0)),rise_delta_equal_fraction=float(np.mean(error==0)),
                    mean_phase_score=float(np.mean(p[mask])),fraction_phase_score_lt_half=float(np.mean(p[mask]<.5)),
                    mean_mixing_fraction=float(np.mean(frame.mixing_fraction.to_numpy(float)[mask])),
                    final_concentration_rmse=float(np.sqrt(np.mean(concentration_error**2))),
                    final_concentration_bias=float(np.mean(concentration_error)),
                    n_train_high_rise=int(tr.n_real_group),train_rise_delta_rmse=float(tr.rmse),
                    train_rise_delta_bias=float(tr.bias),train_rise_delta_below_fraction=float(tr.below_fraction),
                    train_observed_delta_mean=float(tr.observed_delta_mean),
                    train_predicted_up_mean=float(tr.predicted_up_mean)))
    table=pd.DataFrame(rows)
    assert len(table)==27
    table.to_csv(OUT/'all27_seed_matched_rise_metrics.csv',index=False)
    mean=table.groupby(['fold','mode'],sort=False).mean(numeric_only=True).drop(columns='seed').reset_index()
    assert len(mean)==9
    mean.to_csv(OUT/'all9_group_matched_rise_means.csv',index=False)
    contrast=[]
    for fold in FOLDS:
        b=mean[mean.fold.eq(fold)&mean['mode'].eq('baseline')].iloc[0]
        for mode in MODES[1:]:
            a=mean[mean.fold.eq(fold)&mean['mode'].eq(mode)].iloc[0]
            contrast.append(dict(fold=fold,mode=mode,
                train_rise_delta_rmse_difference=float(a.train_rise_delta_rmse-b.train_rise_delta_rmse),
                validation_rise_delta_rmse_difference=float(a.rise_delta_rmse-b.rise_delta_rmse),
                validation_rise_delta_bias_difference=float(a.rise_delta_bias-b.rise_delta_bias),
                validation_final_concentration_rmse_difference=float(a.final_concentration_rmse-b.final_concentration_rmse)))
    pd.DataFrame(contrast).to_csv(OUT/'all6_fixed_matched_target_differences.csv',index=False)
    assert all(sha(path)==digest for path,digest in HASHES.items())
    write(OUT/'integrity_audit.json',dict(verified=True,new_fits=0,new_random_draws=0,
        predictions_checked=27,seed_rows=27,group_means=9,
        phase_base_mix_nonrise_unchanged_between_rise_methods=True,
        training_target_equals_validation_target=True,no_numeric_parse_after_20230831=True,
        source_unchanged=True,source_sha256=HASHES))
    print(mean[['fold','mode','n_train_high_rise','n_validation_high_rise','train_rise_delta_rmse',
        'rise_delta_rmse','rise_delta_bias','mean_phase_score','final_concentration_rmse']].to_string(index=False))
    print(pd.DataFrame(contrast).to_string(index=False))


if __name__=='__main__':main()
