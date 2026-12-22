"""Training-prefix-only, fixed six-fit feasibility test for local phase labels.

This is a diagnostic classifier experiment, not a PM concentration repair.
The training cache is the only numeric input; no internal/outer validation.
"""
from pathlib import Path
import json
import hashlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import (balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score)

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'outputs/sequence_context_20261018/training_arrays.npz'
OUT = ROOT / 'diagnostics/turn_phase_training_20261018'
PHASES = ['rise', 'peak', 'fall', 'trough', 'other']
FOLDS = [('2018', '2018-03-01', '2019-02-28'),
         ('2019', '2019-03-01', '2020-02-29'),
         ('2020', '2020-03-01', '2021-02-21')]
PARAMS = dict(iterations=500, depth=5, learning_rate=.03, thread_count=2,
              random_seed=42, loss_function='MultiClass',
              allow_writing_files=False, verbose=False)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                     allow_nan=False), encoding='utf-8')


def counts(labels):
    return {name: int((labels == i).sum()) for i, name in enumerate(PHASES)}


def calendar(dates):
    dates = pd.DatetimeIndex(dates)
    annual = 2 * np.pi * (dates.dayofyear.to_numpy() - 1) / np.where(dates.is_leap_year, 366, 365)
    weekly = 2 * np.pi * dates.dayofweek.to_numpy() / 7
    return np.column_stack([np.sin(annual), np.cos(annual),
                            np.sin(weekly), np.cos(weekly)])


def metrics(target, pred, concentrations):
    peak = target == 1
    called_peak = pred == 1
    high = concentrations > 75
    def ratio(numerator, denominator):
        return float(numerator / denominator) if denominator else None
    return dict(n=len(target), macro_F1=float(f1_score(target, pred, labels=np.arange(5), average='macro', zero_division=0)),
                balanced_accuracy=float(balanced_accuracy_score(target, pred)),
                peak_precision=ratio((peak & called_peak).sum(), called_peak.sum()),
                peak_recall=ratio((peak & called_peak).sum(), peak.sum()),
                peak_count=int(peak.sum()), predicted_peak_count=int(called_peak.sum()),
                high_true_peak_count=int((peak & high).sum()),
                high_predicted_peak_count=int((called_peak & high).sum()),
                high_peak_precision=ratio((peak & called_peak & high).sum(), (called_peak & high).sum()),
                high_peak_recall=ratio((peak & called_peak & high).sum(), (peak & high).sum()),
                high_day_count=int(high.sum()))


def main():
    if OUT.exists():
        raise FileExistsError('Existing diagnostic preserved; use a new directory.')
    OUT.mkdir(parents=True)
    frozen_source_sha = sha(SOURCE)
    frozen_script_sha = sha(__file__)
    protocol = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                    numeric_source=str(SOURCE), numeric_cap='2021-02-21',
                    input_sha256=frozen_source_sha, script_sha256=frozen_script_sha,
                    planned_model_fits=6, new_GAN_fits=0, seed=42,
                    folds=FOLDS, parameters=PARAMS,
                    no_eval_set=True, no_early_stopping=True, no_hyperparameter_selection=True,
                    epsilon=5., classes=PHASES,
                    labels='rise=(yt-y_prev>5 and y_next-yt>5); peak=(>5 and <-5); fall=(<-5 and <-5); trough=(<-5 and >5); otherwise other',
                    train_split='endpoint t+1 <= validation_start-8days; seven empty calendar days before validation_start',
                    validation_split='t in validation range, t+1 <= validation_end; consecutive triples required',
                    predictors={'Full50': 'original46 plus four known annual/weekday sine/cosine features',
                                'PM6': 'original46 columns20:26 only'},
                    limitation='Full50 vs PM6 is environment+calendar bundle, not isolated environment effect; local phase not event-matching peak metric',
                    prior='constant training-majority class, no fitted model',
                    high_subgroup='true observed concentration>75 for diagnostic stratification only, never model input or inference gate',
                    intended_scope='training-period OOF phase identifiability only; not PM regression performance, not internal validation or outer evaluation')
    dump(OUT / 'protocol_before_training.json', protocol)

    with np.load(SOURCE, allow_pickle=False) as z:
        a = {k: z[k].copy() for k in z.files}
    dates = a['dates'].astype('datetime64[D]')
    assert dates[-1] == np.datetime64('2021-02-21')
    assert a['X_raw'].shape == (2178, 46)
    assert len(np.unique(dates)) == len(dates)
    y = a['y_raw']
    ids = np.arange(1, len(y) - 1)
    consecutive = ((dates[ids] - dates[ids-1]).astype(int) == 1) & ((dates[ids+1] - dates[ids]).astype(int) == 1)
    ids = ids[consecutive]
    left = y[ids] - y[ids-1]
    right = y[ids+1] - y[ids]
    labels = np.full(len(ids), 4, dtype=np.int64)
    labels[(left > 5) & (right > 5)] = 0
    labels[(left > 5) & (right < -5)] = 1
    labels[(left < -5) & (right < -5)] = 2
    labels[(left < -5) & (right > 5)] = 3
    full = np.column_stack([a['X_raw'], calendar(a['dates'])])
    pm6 = a['X_raw'][:, 20:26]
    label_frame = pd.DataFrame(dict(endpoint_position=ids, date=a['dates'][ids],
                                   previous_date=a['dates'][ids-1], next_date=a['dates'][ids+1],
                                   concentration=y[ids], previous=y[ids-1], following=y[ids+1],
                                   left_delta=left, right_delta=right,
                                   phase_id=labels, phase=np.asarray(PHASES)[labels]))
    label_frame.to_csv(OUT / 'training_phase_labels.csv', index=False)
    dump(OUT / 'support.json', dict(rows=len(y), first_date=a['dates'][0], last_date=a['dates'][-1],
                                   eligible_triples=len(ids), classes=counts(labels),
                                   high_classes=counts(labels[y[ids] > 75])))

    all_metrics = []
    fit_count = 0
    for name, start, end in FOLDS:
        start, end = np.datetime64(start), np.datetime64(end)
        cutoff = start - np.timedelta64(8, 'D')
        train_mask = dates[ids+1] <= cutoff
        val_mask = (dates[ids] >= start) & (dates[ids] <= end) & (dates[ids+1] <= end)
        ti, vi = ids[train_mask], ids[val_mask]
        ty, vy = labels[train_mask], labels[val_mask]
        folder = OUT / f'fold_{name}'
        folder.mkdir()
        assert len(np.unique(ty)) == len(PHASES)
        assert dates[ti+1].max() <= cutoff
        assert dates[vi+1].max() <= end
        np.savez_compressed(folder / 'split.npz', training_positions=ti, validation_positions=vi,
                            training_labels=ty, validation_labels=vy)
        dump(folder / 'split_receipt.json', dict(train_cutoff=str(cutoff), latest_train_endpoint=str(dates[ti].max()),
                                                latest_train_label_dependency=str(dates[ti+1].max()),
                                                validation_start=str(dates[vi].min()), validation_end=str(dates[vi].max()),
                                                latest_validation_label_dependency=str(dates[vi+1].max()),
                                                ntrain=len(ti), nvalidation=len(vi),
                                                training_classes=counts(ty), validation_classes=counts(vy)))
        majority = int(np.bincount(ty, minlength=5).argmax())
        prior = np.full(len(vi), majority, dtype=np.int64)
        row = dict(fold=name, arm='Prior', seed=42, **metrics(vy, prior, y[vi]))
        all_metrics.append(row)
        prediction = pd.DataFrame(dict(date=a['dates'][vi], true_phase=vy,
                                       concentration=y[vi], Prior=prior))
        for arm, X in [('PM6', pm6), ('Full50', full)]:
            print(json.dumps(dict(event='fit_started', fold=name, arm=arm, ntrain=len(ti), nvalidation=len(vi))), flush=True)
            model = CatBoostClassifier(**PARAMS)
            model.fit(X[ti], ty)
            fit_count += 1
            assert model.tree_count_ == PARAMS['iterations']
            np.testing.assert_array_equal(model.classes_, np.arange(5))
            proba = model.predict_proba(X[vi])
            pred = proba.argmax(axis=1)
            model.save_model(str(folder / f'{arm}.cbm'))
            model.save_model(str(folder / f'{arm}.json'), format='json')
            dump(folder / f'{arm}_effective_parameters.json', model.get_all_params())
            row = dict(fold=name, arm=arm, seed=42, **metrics(vy, pred, y[vi]))
            all_metrics.append(row)
            dump(folder / f'{arm}_classification_report.json', classification_report(vy, pred, labels=np.arange(5), target_names=PHASES, output_dict=True, zero_division=0))
            dump(folder / f'{arm}_confusion_matrix.json', confusion_matrix(vy, pred, labels=np.arange(5)).tolist())
            prediction[arm] = pred
            for ci, phase in enumerate(PHASES):
                prediction[f'{arm}_p_{phase}'] = proba[:, ci]
            print(json.dumps(dict(event='fit_completed', **row)), flush=True)
        prediction.to_csv(folder / 'predictions.csv', index=False)
    frame = pd.DataFrame(all_metrics)
    frame.to_csv(OUT / 'metrics.csv', index=False)
    assert fit_count == 6
    assert sha(SOURCE) == frozen_source_sha
    assert sha(__file__) == frozen_script_sha
    products = {str(p.resolve()): sha(p) for p in OUT.rglob('*') if p.is_file()}
    dump(OUT / 'completion_receipt.json', dict(completed=True, actual_new_fits=fit_count,
                                              maximum_numeric_date='2021-02-21', no_internal_validation_read=True,
                                              source_sha256=frozen_source_sha, script_sha256=frozen_script_sha,
                                              product_hashes=products))
    print(frame.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
