"""All five predeclared composition contrasts on the existing fixed event draw bank."""
import json
import numpy as np
import pandas as pd
import audit_peak_rise_events_20261016 as common

RUN = common.ROOT / 'outputs/affine_composition_20261016'
PAIRS = [('delta_mse','delta_q75'),('affine_q75','delta_q75'),('affine_mse','delta_q75'),('tail_only_q75','delta_q75'),('affine_mse','delta_mse')]


def main():
    complete = json.loads(common.track(RUN / 'experiment_complete.json').read_text(encoding='utf-8'))
    assert complete['completed'] and complete['actual_new_fits'] == 42
    metrics = common.read(RUN / 'validation_metrics.csv')
    assert len(metrics) == 135
    assert common.sha(common.BANK) == common.EXPECTED_BANK
    common.track(__file__); common.track(common.__file__)
    out = RUN / 'event_audit'
    assert not out.exists(); out.mkdir()
    protocol = dict(new_fits=0,new_random_draws=0,comparisons=PAIRS,expected_rows=45,
        main_matched_loss_contrasts=['affine_q75 minus delta_q75','affine_mse minus delta_mse'],
        statistic='Mean of three paired seed-slot RMSE differences on whole high-day event clusters; not ensemble RMSE.',
        event_rule='Observed >75; high dates gap<=7 days share an event; only high-day SSE/count enter RMSE.',
        uncertainty='Fixed-model conditional event intervals on repeatedly viewed exploratory validation, not blind-test or training uncertainty.',
        real_only_reuses_one_actual_seed42_fit=True,all_contrasts_retained=True,
        source_draw_bank_sha256=common.EXPECTED_BANK)
    (out / 'protocol_before_audit.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    rows, clusters_table, max_difference = [], [], 0.
    with np.load(common.track(common.BANK),allow_pickle=False) as bank:
        for fold in ('main','historical_2020','historical_2021'):
            base = common.read(RUN / f'fold_{fold}/seed_42/real_only/delta_q75/predictions.csv')
            y, dates = base.observed_pm25.to_numpy(float), base.date.to_numpy()
            assert base.date.is_unique
            assert np.all(np.diff(pd.to_datetime(base.date).to_numpy()) == np.timedelta64(1,'D'))
            high = np.flatnonzero(y>75)
            clusters = np.split(high,np.flatnonzero(np.diff(high)>7)+1)
            draws = bank[fold]
            assert draws.shape == (5000,len(clusters))
            counts = np.array([len(c) for c in clusters])
            denominator = counts[draws].sum(axis=1)
            for index,c in enumerate(clusters):
                clusters_table.append(dict(fold=fold,event_index=index,first_high_day=dates[c[0]],last_high_day=dates[c[-1]],n_high=len(c)))
            for arm in ('real_only','bootstrap','parent_epoch100'):
                for method,reference in PAIRS:
                    errors = []
                    for seed in (42,2026,3407):
                        pair = []
                        for mode in (reference,method):
                            frame = common.read(RUN / f'fold_{fold}/seed_{seed}/{arm}/{mode}/predictions.csv')
                            np.testing.assert_array_equal(frame.date,dates)
                            np.testing.assert_array_equal(frame.observed_pm25,y)
                            pair.append(frame.predicted_pm25.to_numpy(float)-y)
                        errors.append(np.stack(pair))
                    errors = np.stack(errors)
                    sse = np.stack([np.sum(errors[:,:,c]**2,axis=2) for c in clusters])
                    boot = np.sqrt(sse[draws].sum(axis=1)/denominator[:,None,None])
                    differences = (boot[:,:,1]-boot[:,:,0]).mean(axis=1)
                    point_rmse = np.sqrt(sse.sum(axis=0)/counts.sum())
                    point = float((point_rmse[:,1]-point_rmse[:,0]).mean())
                    subset = metrics[metrics.fold.eq(fold)&metrics.arm.eq(arm)]
                    expected = subset[subset['mode'].eq(method)].rmse_high.mean()-subset[subset['mode'].eq(reference)].rmse_high.mean()
                    assert abs(point-expected)<1e-12
                    for i in range(50):
                        selected = np.concatenate([clusters[j] for j in draws[i]])
                        direct = np.sqrt(np.mean(errors[:,:,selected]**2,axis=2))
                        difference = float(np.max(abs(direct-boot[i])))
                        max_difference = max(max_difference,difference)
                        assert difference<1e-12
                    lower,upper = np.quantile(differences,[.025,.975],method='linear')
                    rows.append(dict(fold=fold,arm=arm,method=method,reference=reference,
                        n_high=len(high),n_event_clusters=len(clusters),difference_high_rmse=point,
                        conditional_95pct_lower=float(lower),conditional_95pct_upper=float(upper)))
    assert len(rows)==45
    table = pd.DataFrame(rows)
    table.to_csv(out / 'all45_event_intervals.csv',index=False)
    pd.DataFrame(clusters_table).to_csv(out / 'event_clusters.csv',index=False)
    assert all(common.sha(path)==digest for path,digest in common.HASHES.items())
    result = dict(verified=True,new_fits=0,new_random_draws=0,rows=45,
        first50_direct_check_max_difference=max_difference,point_estimates_equal_saved_metric_differences=True,
        source_unchanged=True,source_sha256=common.HASHES)
    (out / 'integrity_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(table[table.arm.eq('parent_epoch100')].to_string(index=False))


if __name__ == '__main__': main()
