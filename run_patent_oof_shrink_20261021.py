"""Train-only OOF residual shrinkage, reusing every frozen outer model/bank.

Exactly nine real-only HGB fits. No GAN fitting or outer-evaluation selection.
"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import hashlib
import json
import shutil
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from threadpoolctl import threadpool_limits

import aligned_reference_pipeline_20261021 as data

ROOT = Path(__file__).resolve().parent
BASE = ROOT/"outputs/patent_aligned_reference_20261021"
PREV = BASE/"allocation_repair"
OUT = ROOT/"outputs/patent_oof_residual_shrink_20261021"
PLAN = ROOT/"diagnostics/method_rationality_20261021/next_experiment_protocol.json"
SEEDS = [42, 2026, 3407]
SOURCES = {"R22": "R22", "G_phys": "G_phys_pool",
           "G_no_cov": "G_no_cov_pool", "D_phys": "D_phys_pool"}
ARMS = ["Nmean"]+[x+"_raw" for x in SOURCES]+[x+"_oof" for x in SOURCES]


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def js(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def csv(path):
    return pd.read_csv(path, float_precision="round_trip", dtype={"fold": str})


def training_frame(fold):
    path = BASE/f"fold_{fold[0]}/real_train.csv"
    dates = pd.read_csv(path, usecols=["Date"], dtype=str).Date
    assert dates.max() <= min(fold[1], data.CAP)
    assert dates.is_unique and dates.is_monotonic_increasing
    frame = csv(path)
    source_time = pd.to_datetime(frame.Date)+pd.Timedelta(days=1)
    assert (source_time <= pd.Timestamp(fold[1])+pd.Timedelta(hours=23)).all()
    return frame, source_time


def freeze_protocol():
    if sklearn.__version__ != "1.7.2":
        raise RuntimeError("Use D:/anaconda/envs/myproject/python.exe matching old checkpoints")
    OUT.mkdir(exist_ok=False)
    ledger = csv(PREV/"fit_ledger.csv")
    selected = ledger[ledger.arm.isin(SOURCES.values())]
    files = [PLAN, PREV/"fit_ledger.csv", PREV/"predictions_full_calendar.csv",
             PREV/"all_qualifications.json", PREV/"pooled_metrics.csv",
             ROOT/"aligned_reference_pipeline_20261021.py", ROOT/"pm25_evaluation.py"]
    files += [BASE/f"fold_{fold[0]}/real_train.csv" for fold in data.FOLDS]
    files += [Path(p) for p in selected.path.unique()]
    files += [data.REF/f"{c}.csv" for c in data.CITIES]+[data.OLD/"长沙.csv"]
    hashes = {str(p): sha(p) for p in files}
    for row in selected.itertuples():
        assert hashes[row.path] == row.model_sha256
    protocol = js(PLAN)
    assert protocol["status"] == "design_only_not_trained"
    protocol.update(status="frozen_before_new_fitting", frozen_at=now(),
        parent_protocol_sha256=sha(PLAN), folds=data.FOLDS, seeds=SEEDS, arms=ARMS,
        exact_calendar_anchor="Actual final available real training label in each outer fold.",
        cutoff_implementation="Last source timestamp Date+1day <= inner block start-8days+23hours.",
        decision_interpretation="Report every seed check and require all3seeds for declared performance/timing success; bank adoption gate remains all9qualified.",
        alpha_objective="Closed-form unprojected residual squared loss, then clipped to[0,1]; count nonnegative output projections separately.",
        runtime=dict(python=sys.executable, numpy=np.__version__, sklearn=sklearn.__version__, joblib=joblib.__version__))
    dump(OUT/"protocol_before_training.json", protocol)
    dump(OUT/"protected_sources.json", hashes)
    (OUT/"code_snapshot").mkdir()
    for path in [Path(__file__), ROOT/"aligned_reference_pipeline_20261021.py", ROOT/"pm25_evaluation.py"]:
        shutil.copy2(path, OUT/"code_snapshot"/path.name)
    return ledger, hashes


def train_coefficients(ledger):
    fit_ledger, oof_rows, alphas = [], [], {}
    for fold in data.FOLDS:
        name = fold[0]
        train, source_time = training_frame(fold)
        dates = pd.to_datetime(train.Date)
        days = pd.date_range(end=dates.max(), periods=365, freq="D")
        old = ledger[(ledger.fold==name)&(ledger.seed==42)&(ledger.arm=="R22")].iloc[0]
        template = joblib.load(old.path)
        assert list(template.feature_names_in_) == data.FEATURES
        params = template.get_params()
        assert params["max_iter"]==200 and params["learning_rate"]==.05
        assert params["max_leaf_nodes"]==15 and params["l2_regularization"]==1
        assert params["early_stopping"] is False
        fd = OUT/f"fold_{name}"
        fd.mkdir()
        block_metadata, fold_oof = [], []
        for block_id, block in enumerate(np.array_split(days, 3)):
            start, stop = pd.Timestamp(block[0]), pd.Timestamp(block[-1])
            cutoff = start-pd.Timedelta(days=8)+pd.Timedelta(hours=23)
            ti = np.flatnonzero((source_time<=cutoff).to_numpy())
            vi = np.flatnonzero(dates.between(start, stop).to_numpy())
            assert len(ti) >= 200 and len(vi)>0
            assert np.intersect1d(ti, vi).size==0
            assert source_time.iloc[ti].max()<start
            bd = fd/f"inner_{block_id}"
            bd.mkdir()
            tr, val = train.iloc[ti], train.iloc[vi]
            metadata = dict(fold=name, block=block_id, block_start=str(start.date()),
                block_end=str(stop.date()), source_cutoff=str(cutoff),
                first_training_label=tr.Date.iloc[0], last_training_label=tr.Date.iloc[-1],
                last_training_source=str(source_time.iloc[ti].max()),
                n_train=len(tr), n_oof=len(val), n_oof_high=int((val.PM25>75).sum()),
                oof_first_available=val.Date.iloc[0], oof_last_available=val.Date.iloc[-1],
                first_source_gap_days=float((start-source_time.iloc[ti].max())/pd.Timedelta(days=1)),
                no_GAN_or_AP_in_inner_fit=True, random_state=42)
            dump(bd/"before_fit.json", metadata)
            model = clone(template).set_params(random_state=42)
            bt = tr[data.NEIGH].mean(axis=1).to_numpy()
            bv = val[data.NEIGH].mean(axis=1).to_numpy()
            target = tr.PM25.to_numpy()-bt
            with threadpool_limits(limits=2):
                model.fit(tr[data.FEATURES], target, sample_weight=np.ones(len(tr)))
                q = model.predict(val[data.FEATURES])
            mp = bd/"R22_inner.joblib"
            joblib.dump(model, mp)
            residual = val.PM25.to_numpy()-bv
            witness = pd.DataFrame(dict(date=val.Date.to_numpy(), reference_pm25=val.PM25.to_numpy(),
                neighbour_mean=bv, target_residual=residual, predicted_residual=q))
            witness.to_csv(bd/"oof_predictions.csv", index=False)
            metadata.update(sum_rq=float(residual@q), sum_q2=float(q@q),
                alpha1_mse=float(np.mean((residual-q)**2)), alpha0_mse=float(np.mean(residual**2)),
                checkpoint_sha256=sha(mp), completed_at=now())
            dump(bd/"fit_receipt.json", metadata)
            fit_ledger.append(dict(**metadata, path=str(mp)))
            witness.insert(0, "block", block_id)
            witness.insert(0, "fold", name)
            fold_oof.append(witness)
            block_metadata.append(metadata)
            print(f"{name} inner{block_id}: train={len(tr)} OOF={len(val)} complete", flush=True)
        joined = pd.concat(fold_oof, ignore_index=True)
        assert joined.date.is_unique
        r = joined.target_residual.to_numpy()
        q = joined.predicted_residual.to_numpy()
        numerator, denominator = float(r@q), float(q@q)
        raw_alpha = numerator/denominator if denominator>1e-12 else 0.0
        alpha = float(np.clip(raw_alpha, 0, 1))
        alphas[name] = dict(alpha=alpha, raw_alpha=raw_alpha, sum_rq=numerator,
            sum_q2=denominator, n_oof=len(joined), n_oof_high=int((joined.reference_pm25>75).sum()),
            oof_first=joined.date.min(), oof_last=joined.date.max(),
            calibration_mse_alpha0=float(np.mean(r*r)), calibration_mse_alpha1=float(np.mean((r-q)**2)),
            calibration_mse_alpha_fitted=float(np.mean((r-alpha*q)**2)),
            calibration_not_independent_validation=True,
            n_negative_before_projection=int(np.sum(joined.neighbour_mean+alpha*q<0)),
            source_training_sha256=sha(BASE/f"fold_{name}/real_train.csv"), blocks=block_metadata)
        oof_rows.append(joined)
        print(f"{name}: train-only alpha={alpha:.6f} (raw {raw_alpha:.6f})", flush=True)
    assert len(fit_ledger)==9
    pd.DataFrame(fit_ledger).to_csv(OUT/"inner_fit_ledger.csv", index=False)
    pd.concat(oof_rows).to_csv(OUT/"all_inner_oof_predictions.csv", index=False)
    dump(OUT/"alphas.json", alphas)
    dump(OUT/"coefficients_frozen_before_evaluation.json", dict(frozen_at=now(),
        alphas_sha256=sha(OUT/"alphas.json"), new_HGB_fits=9, new_GAN_fits=0,
        no_outer_evaluation_rows_used=True, old_model_paths_only_used_as_parameter_templates=True))
    return alphas


def score_and_predict(ledger, alphas):
    # Historical evaluation is accessed for scoring only after all coefficients are fixed.
    frozen = js(OUT/"coefficients_frozen_before_evaluation.json")
    assert frozen["alphas_sha256"] == sha(OUT/"alphas.json")
    f, calendar, _ = data.load()
    previous = csv(PREV/"predictions_full_calendar.csv")
    pred_rows, metric_rows, event_rows, reuse = [], [], [], []
    max_replay = 0.0
    for fold in data.FOLDS:
        name = fold[0]
        _, _, ev = data.fold_ids(calendar, fold)
        ok = calendar.evaluable.iloc[ev].to_numpy(bool)
        val = f.iloc[ev[ok]]
        b = val[data.NEIGH].mean(axis=1).to_numpy()
        y = f.PM25.iloc[ev].to_numpy()
        dates = calendar.date.iloc[ev].to_numpy()
        alpha = alphas[name]["alpha"]
        for seed in SEEDS:
            outputs = {"Nmean": (b, 0., None)}
            for label, original_arm in SOURCES.items():
                old = ledger[(ledger.fold==name)&(ledger.seed==seed)&(ledger.arm==original_arm)].iloc[0]
                assert sha(old.path)==old.model_sha256
                model = joblib.load(old.path)
                with threadpool_limits(limits=2):
                    q = model.predict(val[data.FEATURES])
                raw = np.maximum(0, b+q)
                oldp = previous[(previous.fold==name)&(previous.seed==seed)&(previous.arm==original_arm)]
                assert oldp.date.tolist()==dates.tolist()
                assert np.array_equal(oldp.evaluable.to_numpy(bool), ok)
                diff = float(np.max(abs(raw-oldp.predicted_pm25.to_numpy()[ok])))
                assert diff<1e-10
                max_replay = max(max_replay, diff)
                outputs[label+"_raw"] = (raw, 1., q)
                outputs[label+"_oof"] = (np.maximum(0,b+alpha*q), alpha, q)
                reuse.append(dict(fold=name, seed=seed, arm=label, inherited_arm=original_arm,
                    path=old.path, checkpoint_sha256=old.model_sha256, added_rows=int(old.added_rows),
                    old_reason=old.reason, alpha=alpha,
                    raw_negative_before_projection=int(np.sum(b+q<0)),
                    oof_negative_before_projection=int(np.sum(b+alpha*q<0)), raw_replay_error=diff))
            for arm in ARMS:
                pp, a, q = outputs[arm]
                whole = np.full(len(ev), np.nan)
                whole[ok] = pp
                key = dict(fold=name, seed=seed, arm=arm)
                m, ee = data.evaluate_calendar(dates, y, whole, ok)
                metric_rows.append(dict(**key, alpha=a, **m))
                event_rows.extend(dict(**key, **e) for e in ee)
                pred_rows.extend(dict(**key, date=str(d), reference_pm25=float(ref),
                    predicted_pm25=float(p), evaluable=bool(v), alpha=a)
                    for d,ref,p,v in zip(dates,y,whole,ok))
    p, fm = pd.DataFrame(pred_rows), pd.DataFrame(metric_rows)
    assert len(p)==1089*len(SEEDS)*len(ARMS)
    p.to_csv(OUT/"predictions_full_calendar.csv", index=False)
    fm.to_csv(OUT/"fold_metrics.csv", index=False)
    pd.DataFrame(event_rows).to_csv(OUT/"event_metrics.csv", index=False)
    pd.DataFrame(reuse).to_csv(OUT/"outer_model_reuse.csv", index=False)
    pooled = []
    sumkeys = ["n_observed_events", "n_matched_events", "n_missed_events", "n_false_predicted_events",
               "matched_peak_time_absolute_error_sum", "n_boundary_censored_events", "false_alarm_count", "missed_high_count"]
    for (seed,arm), g in p.groupby(["seed", "arm"]):
        a = g[g.evaluable]
        yy, pp = a.reference_pm25.to_numpy(), a.predicted_pm25.to_numpy()
        err, high = pp-yy, yy>75
        assert len(yy)==1020 and high.sum()==117
        r = dict(seed=int(seed), arm=arm, n=len(a), calendar_n=len(g), n_high=int(high.sum()),
            rmse_all=float(np.sqrt(np.mean(err**2))), rmse_high=float(np.sqrt(np.mean(err[high]**2))),
            rmse_clean=float(np.sqrt(np.mean(err[~high]**2))),
            mae=float(np.mean(abs(err))), bias=float(np.mean(err)),
            r2=float(1-np.sum(err**2)/np.sum((yy-yy.mean())**2)))
        ff = fm[(fm.seed==seed)&(fm.arm==arm)]
        for k in sumkeys:
            r[k] = int(ff[k].sum())
        r["matched_peak_time_mae"] = r["matched_peak_time_absolute_error_sum"]/r["n_matched_events"] if r["n_matched_events"] else None
        pooled.append(r)
    pool = pd.DataFrame(pooled)
    pool.to_csv(OUT/"pooled_metrics.csv", index=False)
    means = pool.drop(columns="seed").groupby("arm").mean(numeric_only=True).reindex(ARMS)
    means.to_csv(OUT/"mean_seed_metrics.csv")
    fixed = ["2018-12-01", "2019-09-21", "2021-01-05", "2020-12-28", "2021-01-28"]
    p[p.date.isin(fixed)].to_csv(OUT/"fixed_dates_all_seeds.csv", index=False)
    peakcols = ["fold", "seed", "arm", "peak_date", "peak_observed", "peak_prediction", "maximum_prediction_date",
                "maximum_prediction", "global_peak_date_offset_days", "highest_event_matched", "highest_event_offset_days"]
    fm[peakcols].to_csv(OUT/"highest_peaks_all_seeds.csv", index=False)
    return pool, means, fm, max_replay


def decide(pool, means, folds):
    seed_checks, content = [], []
    for seed in SEEDS:
        pm = pool[pool.seed==seed].set_index("arm")
        new, mean, original = pm.loc["G_phys_oof"], pm.loc["Nmean"], pm.loc["R22_raw"]
        ss = dict(seed=seed, overall_not_worse_than_mean=bool(new.rmse_all<=mean.rmse_all),
            ordinary_not_worse_than_mean=bool(new.rmse_clean<=mean.rmse_clean),
            high_gain_5pct_vs_mean=bool(new.rmse_high<=.95*mean.rmse_high),
            timing_not_worse=bool(new.matched_peak_time_mae<=original.matched_peak_time_mae),
            missed_not_worse=bool(new.n_missed_events<=original.n_missed_events),
            false_not_worse=bool(new.n_false_predicted_events<=original.n_false_predicted_events))
        ff = folds[folds.seed==seed].pivot(index="fold",columns="arm",values="rmse_high")
        ratios = ff.G_phys_oof/ff.Nmean
        ss.update(at_least_two_folds_high_not_worse=bool((ratios<=1).sum()>=2),
                  no_fold_high_deterioration_over_1pct=bool((ratios<=1.01).all()))
        ss["all_performance_and_timing_checks"] = all(v for k,v in ss.items() if k!="seed")
        seed_checks.append(ss)
        for baseline in ["R22_oof", "G_no_cov_oof", "D_phys_oof", "G_phys_raw"]:
            ref = pm.loc[baseline]
            content.append(dict(seed=seed, baseline=baseline,
                overall_change_pct=float(100*(new.rmse_all/ref.rmse_all-1)),
                high_change_pct=float(100*(new.rmse_high/ref.rmse_high-1)),
                ordinary_change_pct=float(100*(new.rmse_clean/ref.rmse_clean-1)),
                timing_change_days=float(new.matched_peak_time_mae-ref.matched_peak_time_mae)))
    banks = js(PREV/"all_qualifications.json")
    physics = [q for q in banks if q["route"]=="phys"]
    checks = all(r["all_performance_and_timing_checks"] for r in seed_checks)
    all_qualified = all(q["qualified"] for q in physics)
    decision = dict(adopt=checks and all_qualified, performance_timing_checks_pass=checks,
        physics_banks_qualified=sum(q["qualified"] for q in physics), physics_banks_total=len(physics),
        old_all_bank_qualification_gate_met=all_qualified, seed_checks=seed_checks,
        second_peak_solved=False, original_main_model_retained=True,
        historical_evaluation_independent=False, new_method_claim=False,
        conclusion="Evaluate decoder effects separately from GAN content; original whole-bank gate preserved.")
    dump(OUT/"adoption_decision.json", decision)
    pd.DataFrame(seed_checks).to_csv(OUT/"declared_success_checks.csv", index=False)
    pd.DataFrame(content).to_csv(OUT/"matched_decoder_comparisons.csv", index=False)
    return decision


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ledger, hashes = freeze_protocol()
    alphas = train_coefficients(ledger)
    assert all(sha(p)==h for p,h in hashes.items())
    pool, means, folds, replay = score_and_predict(ledger, alphas)
    decision = decide(pool, means, folds)
    assert all(sha(p)==h for p,h in hashes.items())
    dump(OUT/"completion.json", dict(completed=True, completed_at=now(), new_HGB_fits=9,
        new_GAN_fits=0, old_models_unchanged=True, original_sources_unchanged=True,
        alpha_frozen_before_historical_evaluation=True, inherited_raw_prediction_max_difference=replay,
        forecast_claim=False, outer_test_read=False, independent_audit_pending=True,
        runner_sha256=sha(__file__)))
    print(means[["rmse_all", "rmse_high", "rmse_clean", "n_missed_events", "n_false_predicted_events", "matched_peak_time_mae"]].round(6).to_string(), flush=True)
    print(json.dumps(decision,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
