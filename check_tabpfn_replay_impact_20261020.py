"""Zero-fit sensitivity to observed serialization replay discrepancies."""
import run_tabpfn_increment_20261020 as r
import numpy as np,pandas as pd
import audit_shared_spatial_20261019 as sh
O=r.OUT
def main():
    assert (O/'audit_receipt.json').exists()
    d=r.frame(O/'all_daily_predictions.csv');a=r.bank(r.BANK);fm=r.frame(O/'fold_metrics.csv');rows=[]
    for fold,start,end in r.FOLDS:
        vi=np.flatnonzero((a['dates']>=start)&(a['dates']<=end));b=np.maximum(a['base'][vi,0],0)
        for seed in r.SEEDS:
            pR=r.frame(O/f'audit_replayed_predictions/{fold}/{seed}/R.csv').predicted_pm25.to_numpy()
            for arm in ['PFN_D_direct','PFN_R_increment','PFN_A_calibrated','PFN_P_softphysics']:
                old=d[(d.fold==int(fold))&(d.seed==seed)&(d.arm==arm)];saved=fm[(fm.fold==int(fold))&(fm.seed==seed)&(fm.arm==arm)].iloc[0]
                if arm=='PFN_D_direct':p=r.frame(O/f'audit_replayed_predictions/{fold}/{seed}/D.csv').predicted_pm25.to_numpy()
                elif arm=='PFN_R_increment':p=pR
                else:
                    kind='A' if arm=='PFN_A_calibrated' else 'P';m=r.bank(O/f'meta/{fold}/{seed}/{kind}/model.npz')
                    h=np.c_[(pR-b)/float(m['s']),np.zeros(len(pR)),np.ones(len(pR)),(a['X'][vi,0,62:65]-m['mean'])/m['scale']]
                    p=np.maximum(b+float(m['s'])*(h@m['theta']),0)
                met,_=sh.metric_oracle.scores(old.date.to_numpy(str),old.observed_pm25.to_numpy(),old.observed_lag1.to_numpy(),p)
                keys=['n_missed_events','n_false_predicted_events','highest_event_matched','highest_event_offset_days','maximum_prediction_date','weighted_timing_cost']
                same={k:bool((pd.isna(met[k]) and pd.isna(saved[k])) or met[k]==saved[k]) for k in keys}
                rows.append(dict(fold=fold,seed=seed,arm=arm,max_prediction_difference=float(abs(p-old.predicted_pm25.to_numpy()).max()),
                  **{'delta_'+k:float(met[k]-saved[k]) for k in ['rmse_all','rmse_high','rmse_clean']},**{'unchanged_'+k:v for k,v in same.items()}))
    t=pd.DataFrame(rows);t.to_csv(O/'replay_metric_impact.csv',index=False)
    r.dump(O/'replay_impact.json',dict(fits=0,original_predictions_preserved=True,original_numerical_audit_not_overridden=True,
      maximum_RMSE_difference=float(t.filter(like='delta_').abs().to_numpy().max()),
      all_event_and_highest_date_checks_unchanged=bool(t.filter(like='unchanged_').to_numpy().all()),
      interpretation='Small sensitivity does not convert failed numerical replay to a pass. Model is not adopted.'))
if __name__=='__main__':main()
