"""Zero-fit phase diagnosis after the paired concentration experiment completes.

Independent NumPy forward supplies every reported concentration and softmax
score. Future values construct retrospective labels only, never model inputs.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, roc_auc_score)
import torch
import turn_phase_math_20261018 as independent

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / 'outputs/turn_phase_shared_20261018'
OUT = STUDY / 'phase_diagnostics'
PHASES = ['rise', 'peak_turn', 'fall', 'trough_turn', 'other']
CAP = '2022-02-28'
SOURCES = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path = Path(path).resolve()
    value = sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)] == value, path
    SOURCES[str(path)] = value
    return path


def read(path):
    return json.loads(track(path).read_text(encoding='utf-8'))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                     allow_nan=False), encoding='utf-8')


def bank(path):
    with np.load(track(path), allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def labels_from_scalar_loop(y, dates):
    dates = np.asarray(dates).astype('datetime64[D]')
    labels = np.full(len(y), -1, dtype=np.int64)
    valid = np.zeros(len(y), bool)
    for t in range(1, len(y)-1):
        if dates[t] - dates[t-1] != np.timedelta64(1,'D') or dates[t+1] - dates[t] != np.timedelta64(1,'D'):
            continue
        before, after = y[t]-y[t-1], y[t+1]-y[t]
        if before > 5 and after > 5:
            value = 0
        elif before > 5 and after < -5:
            value = 1
        elif before < -5 and after < -5:
            value = 2
        elif before < -5 and after > 5:
            value = 3
        else:
            value = 4
        labels[t] = value
        valid[t] = True
    return labels, valid


def softmax(logits):
    logits = logits-logits.max(axis=1, keepdims=True)
    probability = np.exp(logits)
    return probability/probability.sum(axis=1,keepdims=True)


def phase_metrics(labels, probability):
    pred = probability.argmax(axis=1)
    peak, called = labels == 1, pred == 1
    peak_count, ncalled = int(peak.sum()), int(called.sum())
    hits = int((peak & called).sum())
    available_binary = 0 < peak_count < len(labels)
    prior = peak_count/len(labels)
    return dict(n=len(labels), macro_F1=float(f1_score(labels,pred,labels=np.arange(5),average='macro',zero_division=0)),
                balanced_accuracy=float(balanced_accuracy_score(labels,pred)),
                peak_ROC_AUC=float(roc_auc_score(peak,probability[:,1])) if available_binary else None,
                peak_AP=float(average_precision_score(peak,probability[:,1])) if peak_count else None,
                peak_class_prior=float(prior),constant_score_AP=float(prior),constant_score_ROC_AUC=.5 if available_binary else None,
                peak_AP_divided_by_prior=float(average_precision_score(peak,probability[:,1])/prior) if peak_count else None,
                peak_recall=float(hits/peak_count) if peak_count else None,
                peak_precision=float(hits/ncalled) if ncalled else None,
                true_peak_count=peak_count,predicted_peak_count=ncalled,
                argmax_accuracy=float((pred==labels).mean()),
                unweighted_CE=float(-np.log(np.maximum(probability[np.arange(len(labels)),labels],1e-300)).mean()),
                peak_Brier_score=float(((probability[:,1]-peak)**2).mean()))


def main():
    assert (STUDY/'run_complete.json').exists(), 'Run only after root confirms training completion.'
    complete = read(STUDY/'run_complete.json')
    assert complete['completed'] and complete['actual_new_predictor_fits'] == 6
    assert complete['maximum_evaluation_date'] == CAP
    if OUT.exists():
        raise FileExistsError('Existing completed or partial diagnosis is preserved; no silent rerun.')
    OUT.mkdir()
    track(__file__)
    track(ROOT/'turn_phase_math_20261018.py')
    track(ROOT/'sequence_context_math_20261018.py')
    dump(OUT/'protocol_before_diagnosis.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),
         new_fits=0,optimizer_steps=0,numeric_cap=CAP,training_cap='2021-02-21',
         independent_forward='turn_phase_math.forward, NumPy, frozen checkpoint model_state',
         labels='independent scalar loop of incoming and outgoing +/-5 changes; no cross-split triples',
         train_phase_rows=2176,validation_phase_rows=363,
         phase0_caveat='T0 phase head receives no phase supervision, so its scores do not assess a trained phase classifier',
         validation_scope='retrospective diagnosis only, not tuning/checkpoint selection or a deployment gate',
         high_scope='true current PM>75 for posthoc stratification only; never treated as known inference input',
         softmax_scope='weighted CE scores are not calibrated empirical class probabilities',
         all_policies=True,all_seeds=True,no_outer_evaluation=True))
    a, v = bank(STUDY/'training_arrays.npz'), bank(STUDY/'validation_arrays.npz')
    tc, vc = bank(STUDY/'train_context.npz')['pooled'], bank(STUDY/'validation_context.npz')['pooled']
    assert str(a['dates'][-1]) == '2021-02-21' and str(v['dates'][-1]) == CAP
    assert len(a['dates']) == 2178 and len(v['dates']) == 365
    assert np.isfinite(a['X_normalized']).all() and np.isfinite(v['X_raw']).all()
    tx = a['X_normalized']
    vx = (v['X_raw']-a['X_mean'])/a['X_scale']
    lab = bank(STUDY/'training_phase_labels.npz')
    train_labels, train_valid = labels_from_scalar_loop(a['y_raw'],a['dates'])
    val_labels, val_valid = labels_from_scalar_loop(v['y_raw'],v['dates'])
    np.testing.assert_array_equal(train_labels[train_valid],lab['labels'][train_valid])
    np.testing.assert_array_equal(train_valid,lab['valid'])
    assert int(train_valid.sum())==2176 and int(val_valid.sum())==363
    np.savez_compressed(OUT/'independent_phase_labels.npz',
                        train_dates=a['dates'],train_labels=train_labels,train_valid=train_valid,
                        validation_dates=v['dates'],validation_labels=val_labels,validation_valid=val_valid)
    true_peak_position = int(v['y_raw'].argmax())
    peak_date = pd.Timestamp(str(v['dates'][true_peak_position]))
    peak_window = np.abs((pd.to_datetime(v['dates'])-peak_date).days) <= 4
    assert val_labels[true_peak_position] == 1, 'Disclose a non-turning highest day rather than silently assuming peak label.'
    all_metrics, all_confusion, windows, peak_summaries, available = [],[],[],[],[]
    max_pred_error = max_probability_error = 0.
    for seed in [42,2026,3407]:
        for arm in ['T0_point','T_phase']:
            for policy in ['rmse_selected','timing_selected','fixed200']:
                folder=STUDY/f'predictor/seed_{seed}/arm_{arm}'/policy
                cp_path=folder/'model.pt'
                if not cp_path.exists():
                    missing=read(folder/'not_eligible.json')
                    available.append(dict(seed=seed,arm=arm,policy=policy,checkpoint_exists=False,reason=missing))
                    continue
                cp=torch.load(track(cp_path),weights_only=False,map_location='cpu')
                state={k:value.detach().cpu().numpy() for k,value in cp['model_state'].items()}
                saved=pd.read_csv(track(folder/'predictions.csv'),float_precision='round_trip')
                np.testing.assert_array_equal(saved.date.to_numpy(str),v['dates'])
                np.testing.assert_array_equal(saved.observed_pm25.to_numpy(),v['y_raw'])
                meta=dict(seed=seed,arm=arm,policy=policy,epoch=int(cp['epoch']),
                          phase_head_supervised=arm=='T_phase',phase_coefficient=float(cp['phase_coefficient']))
                available.append(dict(**meta,checkpoint_exists=True))
                outputs={}
                for split,x,context,y,dates,labels,valid in [
                        ('train',tx,tc,a['y_raw'],a['dates'],train_labels,train_valid),
                        ('validation',vx,vc,v['y_raw'],v['dates'],val_labels,val_valid)]:
                    _,raw,logits=independent.forward(x,context,state)
                    probability=softmax(logits)
                    assert np.isfinite(raw).all() and np.isfinite(probability).all()
                    frame=pd.DataFrame(dict(date=dates,observed_pm25=y,predicted_pm25=raw,
                                            phase_label_valid=valid,true_phase_id=labels,
                                            predicted_phase_id=probability.argmax(axis=1)))
                    for k,name in enumerate(PHASES):
                        frame[f'phase_probability_{k}']=probability[:,k]
                    for k,value in meta.items():
                        frame[k]=value
                    frame.to_csv(OUT/f'{split}_seed{seed}_{arm}_{policy}.csv',index=False)
                    for subset,mask in [('all_days',valid),('true_high_days',valid & (y>75))]:
                        all_metrics.append(dict(**meta,split=split,subgroup=subset,**phase_metrics(labels[mask],probability[mask])))
                        cm=confusion_matrix(labels[mask],probability[mask].argmax(axis=1),labels=np.arange(5))
                        for actual in range(5):
                            for pred in range(5):
                                all_confusion.append(dict(**meta,split=split,subgroup=subset,true_class=PHASES[actual],
                                                          predicted_class=PHASES[pred],count=int(cm[actual,pred])))
                    outputs[split]=(frame,probability,raw)
                val_frame,probability,raw=outputs['validation']
                pred_error=float(abs(raw-saved.predicted_pm25.to_numpy()).max())
                probability_error=float(abs(probability-saved[[f'phase_probability_{k}' for k in range(5)]].to_numpy()).max())
                max_pred_error=max(max_pred_error,pred_error)
                max_probability_error=max(max_probability_error,probability_error)
                np.testing.assert_allclose(raw,saved.predicted_pm25.to_numpy(),atol=2e-10,rtol=0)
                np.testing.assert_allclose(probability,saved[[f'phase_probability_{k}' for k in range(5)]].to_numpy(),atol=2e-12,rtol=0)
                window=val_frame[peak_window].copy()
                window['relative_day']=(pd.to_datetime(window.date)-peak_date).dt.days
                window['true_phase_name']=[PHASES[i] if i>=0 else 'invalid_boundary' for i in window.true_phase_id]
                window['predicted_phase_name']=[PHASES[i] for i in window.predicted_phase_id]
                windows.append(window)
                before,true,nextday=true_peak_position-1,true_peak_position,true_peak_position+1
                local_max=int(np.flatnonzero(peak_window)[raw[peak_window].argmax()])
                peak_summaries.append(dict(**meta,true_peak_date=str(v['dates'][true]),true_peak_value=float(v['y_raw'][true]),
                      true_peak_class='peak_turn',predicted_true_peak_class=PHASES[int(probability[true].argmax())],
                      true_peak_phase_correct=bool(probability[true].argmax()==1),
                      true_peak_probability=float(probability[true,1]),previous_peak_probability=float(probability[before,1]),
                      nextday_peak_probability=float(probability[nextday,1]),
                      predicted_pm_on_true_peak=float(raw[true]),predicted_pm_previous=float(raw[before]),predicted_pm_nextday=float(raw[nextday]),
                      actual_incoming_change=float(v['y_raw'][true]-v['y_raw'][before]),
                      predicted_incoming_change=float(raw[true]-raw[before]),
                      actual_outgoing_change=float(v['y_raw'][nextday]-v['y_raw'][true]),
                      predicted_outgoing_change=float(raw[nextday]-raw[true]),
                      window_prediction_max_date=str(v['dates'][local_max]),
                      window_prediction_max_offset_days=int((np.datetime64(v['dates'][local_max])-np.datetime64(v['dates'][true])).astype(int)),
                      annual_prediction_max_date=str(v['dates'][raw.argmax()]),
                      note='window argmax is descriptive and does not replace existing event matching'))
    metric_frame=pd.DataFrame(all_metrics)
    metric_frame.to_csv(OUT/'phase_classification_metrics.csv',index=False)
    gap_keys=['seed','arm','policy','epoch','subgroup']
    gap_values=['macro_F1','balanced_accuracy','peak_ROC_AUC','peak_AP','peak_class_prior',
                'peak_recall','peak_precision','argmax_accuracy','unweighted_CE','peak_Brier_score']
    train_gap=metric_frame[metric_frame.split.eq('train')][gap_keys+gap_values].rename(columns={k:'train_'+k for k in gap_values})
    val_gap=metric_frame[metric_frame.split.eq('validation')][gap_keys+gap_values].rename(columns={k:'validation_'+k for k in gap_values})
    gap_frame=train_gap.merge(val_gap,on=gap_keys,validate='one_to_one')
    for key in gap_values:
        gap_frame['validation_minus_train_'+key]=gap_frame['validation_'+key]-gap_frame['train_'+key]
    gap_frame.to_csv(OUT/'phase_train_validation_gap.csv',index=False)
    pd.DataFrame(all_confusion).to_csv(OUT/'phase_confusion_long.csv',index=False)
    pd.concat(windows,ignore_index=True).to_csv(OUT/'highest_true_peak_plusminus4_all_seeds_policies.csv',index=False)
    pd.DataFrame(peak_summaries).to_csv(OUT/'highest_peak_phase_concentration_summary.csv',index=False)
    dump(OUT/'checkpoint_availability.json',available)
    for path,expected in SOURCES.items():
        assert sha(path)==expected,path
    dump(OUT/'source_hashes.json',SOURCES)
    products={str(path.resolve()):sha(path) for path in OUT.rglob('*') if path.is_file()}
    dump(OUT/'completion_receipt.json',dict(passed=True,completed=True,completed_utc=datetime.now(timezone.utc).isoformat(),
          new_fits=0,optimizer_steps=0,models_replayed=sum(row['checkpoint_exists'] for row in available),
          missing_checkpoints=sum(not row['checkpoint_exists'] for row in available),
          train_labeled_rows=2176,validation_labeled_rows=363,maximum_numeric_date=CAP,
          maximum_concentration_replay_absolute_error=max_pred_error,
          maximum_phase_probability_replay_absolute_error=max_probability_error,
          no_phase_labels_as_inputs=True,no_parameter_or_checkpoint_selection=True,
          no_outer_evaluation=True,original_sources_unchanged=True,products=products))
    print(pd.DataFrame(peak_summaries).to_string(index=False))
    print(json.dumps(dict(passed=True,models_replayed=sum(row['checkpoint_exists'] for row in available),
                          concentration_replay_max=max_pred_error,probability_replay_max=max_probability_error)))


if __name__=='__main__':
    main()
