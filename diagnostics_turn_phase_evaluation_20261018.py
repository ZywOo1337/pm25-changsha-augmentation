"""Zero-fit independent checks and probability diagnostics of the six phase fits."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'diagnostics/turn_phase_training_20261018'
SOURCE = ROOT / 'outputs/sequence_context_20261018/training_arrays.npz'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                     allow_nan=False), encoding='utf-8')


def calendar(dates):
    d = pd.DatetimeIndex(dates)
    annual = 2*np.pi*(d.dayofyear.to_numpy()-1)/np.where(d.is_leap_year, 366, 365)
    weekly = 2*np.pi*d.dayofweek.to_numpy()/7
    return np.column_stack([np.sin(annual), np.cos(annual), np.sin(weekly), np.cos(weekly)])


def main():
    receipt = json.loads((OUT / 'completion_receipt.json').read_text(encoding='utf-8'))
    assert receipt['actual_new_fits'] == 6
    assert sha(SOURCE) == receipt['source_sha256']
    for path, expected in receipt['product_hashes'].items():
        assert sha(path) == expected, path
    with np.load(SOURCE, allow_pickle=False) as z:
        a = {k: z[k].copy() for k in z.files}
    dates = a['dates'].astype('datetime64[D]')
    assert dates[-1] == np.datetime64('2021-02-21')
    full = np.column_stack([a['X_raw'], calendar(a['dates'])])
    y = a['y_raw']
    label = np.full(len(y), -1, dtype=int)
    for i in range(1, len(y)-1):
        if dates[i]-dates[i-1] != np.timedelta64(1,'D') or dates[i+1]-dates[i] != np.timedelta64(1,'D'):
            continue
        left, right = y[i]-y[i-1], y[i+1]-y[i]
        if left > 5 and right > 5:
            label[i] = 0
        elif left > 5 and right < -5:
            label[i] = 1
        elif left < -5 and right < -5:
            label[i] = 2
        elif left < -5 and right > 5:
            label[i] = 3
        else:
            label[i] = 4
    rows, max_replay = [], 0.
    for fold, start, end in [('2018','2018-03-01','2019-02-28'),('2019','2019-03-01','2020-02-29'),('2020','2020-03-01','2021-02-21')]:
        folder = OUT / f'fold_{fold}'
        with np.load(folder / 'split.npz', allow_pickle=False) as z:
            ti, vi, ty, vy = [z[k] for k in ['training_positions','validation_positions','training_labels','validation_labels']]
        expected_ti = np.asarray([i for i in range(1,len(y)-1) if label[i]>=0 and dates[i+1] <= np.datetime64(start)-np.timedelta64(8,'D')])
        expected_vi = np.asarray([i for i in range(1,len(y)-1) if label[i]>=0 and dates[i]>=np.datetime64(start) and dates[i+1]<=np.datetime64(end)])
        np.testing.assert_array_equal(ti, expected_ti)
        np.testing.assert_array_equal(vi, expected_vi)
        np.testing.assert_array_equal(ty, label[ti])
        np.testing.assert_array_equal(vy, label[vi])
        predictions = pd.read_csv(folder / 'predictions.csv', float_precision='round_trip')
        np.testing.assert_array_equal(predictions.date.to_numpy(str), a['dates'][vi])
        np.testing.assert_array_equal(predictions.true_phase, vy)
        np.testing.assert_array_equal(predictions.concentration, y[vi])
        peak = vy == 1
        prevalence = float(peak.mean())
        for arm, X in [('PM6', a['X_raw'][:,20:26]), ('Full50',full)]:
            model = CatBoostClassifier()
            model.load_model(str(folder / f'{arm}.cbm'))
            assert model.tree_count_ == 500
            pp = model.predict_proba(X[vi])
            saved = predictions[[f'{arm}_p_{name}' for name in ['rise','peak','fall','trough','other']]].to_numpy()
            max_replay = max(max_replay, float(abs(saved-pp).max()))
            np.testing.assert_allclose(pp, saved, rtol=0, atol=2e-15)
            np.testing.assert_array_equal(predictions[arm], pp.argmax(axis=1))
            high = y[vi] > 75
            for scope, mask in [('all_days',np.ones(len(vi),bool)), ('true_high_days',high)]:
                truth, score = peak[mask], pp[mask,1]
                rows.append(dict(fold=fold, arm=arm, subgroup=scope, n=int(mask.sum()),
                                 true_peak_count=int(truth.sum()), prevalence=float(truth.mean()),
                                 peak_ROC_AUC=float(roc_auc_score(truth,score)),
                                 peak_AP=float(average_precision_score(truth,score)),
                                 AP_divided_by_prevalence=float(average_precision_score(truth,score)/truth.mean())))
        majority = int(np.bincount(ty, minlength=5).argmax())
        np.testing.assert_array_equal(predictions.Prior, np.full(len(vi),majority))
        for scope, mask in [('all_days',np.ones(len(vi),bool)),('true_high_days',y[vi]>75)]:
            truth=peak[mask]
            rows.append(dict(fold=fold,arm='Prior',subgroup=scope,n=int(mask.sum()),
                             true_peak_count=int(truth.sum()),prevalence=float(truth.mean()),
                             peak_ROC_AUC=.5,peak_AP=float(truth.mean()),AP_divided_by_prevalence=1.))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / 'peak_probability_diagnostics.csv',index=False)
    means=frame.groupby(['arm','subgroup']).mean(numeric_only=True).reset_index()
    means.to_csv(OUT / 'peak_probability_fold_means.csv',index=False)
    dump(OUT / 'independent_check_receipt.json', dict(passed=True,new_fits=0,optimizer_steps=0,
                                                   checked_models=6,checked_trees=3000,
                                                   maximum_prediction_replay_abs_error=max_replay,
                                                   split_rebuilt_independently=True,labels_rebuilt_by_scalar_loop=True,
                                                   source_sha256=sha(SOURCE),script_sha256=sha(__file__),
                                                   original_products_unchanged=True,maximum_numeric_date='2021-02-21',
                                                   no_internal_validation_read=True))
    print(frame.to_string(index=False))
    print(means.to_string(index=False))


if __name__=='__main__':
    main()
