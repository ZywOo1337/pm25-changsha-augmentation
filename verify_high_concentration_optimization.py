"""Independent artifact verification; never calls fit or the experiment main.

Requires all 288 outer result rows and 1,440 concentration-bin rows before
verification. All audit files are written only after every check succeeds.
"""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
from datetime import datetime, timezone, timedelta

import run_experiment  # sklearn must precede torch in this Windows runtime.
import run_high_concentration_optimization as runner
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/high_concentration_optimization_20261014"
KEYS = ["fold", "seed", "feature_set", "augmentation", "policy"]
FOLDS = {"main": ("2022-02-28", "2023-08-31", [2020, 2021]),
         "historical_2020": ("2020-02-29", "2021-02-28", [2018, 2019]),
         "historical_2021": ("2021-02-28", "2022-02-28", [2019, 2020])}
ENVIRONMENT = ["MDA8", "NO2", "BLH", "RH", "SLP", "SSR", "T2m", "TCC",
               "U10", "V10", "U100", "V100", "U500", "V500", "U850", "V850", "TP", "WS", "DI", "RI_proxy"]
HISTORY = ["PM25_lag1", "PM25_lag2", "PM25_lag3", "PM25_past_mean3", "PM25_past_mean7", "PM25_past_std7"]
FEATURES = {"environment_20": ENVIRONMENT, "environment_history_26": ENVIRONMENT + HISTORY}
PROFILES = ["real_only", "bootstrap", "original_direction", "natural_reference_sparse"]
POLICIES = ["guarded", "tail_tradeoff", "unweighted", "fixed_w2"]
SEEDS = [42, 2026, 3407]
SOURCE = ROOT / "data/supplied_data.csv"
OLD = ROOT / "outputs/class_consistency_20261013"
NATURAL = ROOT / "outputs/natural_reference_20261014"
FULL = ["PM25"] + ENVIRONMENT[:17] + ["WS", "DI", "RI_proxy"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def number_difference(a, b):
    if a is None or (isinstance(a, float) and np.isnan(a)):
        assert b is None or pd.isna(b), (a, b)
        return 0.
    assert b is not None and np.isfinite(float(a)) and np.isfinite(float(b)), (a, b)
    return abs(float(a) - float(b))


def close(a, b, tolerance=1e-8):
    difference = number_difference(a, b)
    assert difference <= tolerance, (a, b, difference)
    return difference


def flag(a):
    if pd.isna(a):
        return None
    assert isinstance(a, (bool, np.bool_)) or a in [0, 1], (type(a), a)
    return bool(a)


def independent_metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    error = p - y
    high = y > 75
    positive = p > 75
    tp = int(np.count_nonzero(high & positive))
    fp = int(np.count_nonzero(~high & positive))
    fn = int(np.count_nonzero(high & ~positive))
    precision = tp / (tp + fp) if tp + fp else 0.
    recall = tp / (tp + fn) if tp + fn else 0.
    sse = float(np.dot(error, error))
    denominator = float(np.dot(y - y.mean(), y - y.mean()))
    result = dict(n=len(y), n_pollution=int(high.sum()), rmse_all=float(np.sqrt(np.mean(error ** 2))),
                  rmse_pollution=float(np.sqrt(np.mean(error[high] ** 2))) if high.any() else None,
                  mae=float(np.mean(abs(error))), r2=1. - sse / denominator,
                  bias_pollution=float(error[high].mean()) if high.any() else None,
                  pollution_precision=precision, pollution_recall=recall,
                  pollution_f1=2 * precision * recall / (precision + recall) if precision + recall else 0.,
                  bias_all=float(error.mean()), n_negative_prediction=int((p < 0).sum()),
                  largest_5_error_SSE_fraction=float(np.sort(error ** 2)[-5:].sum() / sse),
                  mae_pollution=float(np.mean(abs(error[high]))))
    for tag, mask in [("clean", y <= 75), ("gt115", y > 115), ("gt150", y > 150)]:
        e = error[mask]
        result.update({f"n_{tag}": int(mask.sum()),
                       f"rmse_{tag}": float(np.sqrt(np.mean(e ** 2))) if len(e) else None,
                       f"mae_{tag}": float(np.mean(abs(e))) if len(e) else None,
                       f"bias_{tag}": float(e.mean()) if len(e) else None})
    return result


def independent_tail_weights(y, scheme):
    if scheme == "unit":
        raw = np.ones(len(y))
    else:
        family, value = scheme.split("_")
        factor = float(value)
        if family == "flat":
            raw = np.where(y > 75, factor, 1.)
        else:
            assert family == "tiered"
            raw = np.ones(len(y))
            raw[y > 75] = factor
            raw[y > 115] = factor * 2
            raw[y > 150] = factor * 4
    return raw / np.mean(raw)


def check_data_and_history():
    dates = pd.to_datetime(pd.read_csv(SOURCE, usecols=["Date"]).Date.astype(str), format="%Y%m%d")
    assert dates.is_monotonic_increasing and not dates.duplicated().any()
    count = int(dates.le("2023-08-31").sum())
    raw = pd.read_csv(SOURCE, nrows=count, float_precision="round_trip")
    data = runner.load_data()  # read-only API; no fit or experiment main.
    assert len(raw) == len(data) == count == 3106
    assert str(data.date.max().date()) == "2023-08-31"
    np.testing.assert_array_equal(raw.PM25.to_numpy(float), data.PM25.to_numpy(float))
    assert data.date.diff().iloc[1:].eq(pd.Timedelta(days=1)).all()
    ws = np.hypot(raw.U10.to_numpy(float), raw.V10.to_numpy(float))
    for name, expected in [("WS", ws), ("DI", raw.BLH.to_numpy(float) * ws),
                           ("RI_proxy", raw.NO2.to_numpy(float) + raw.MDA8.to_numpy(float)),
                           ("RH", raw.RH.clip(0, 100).to_numpy(float))]:
        np.testing.assert_array_equal(data[name].to_numpy(float), expected)
    pm = raw.PM25.to_numpy(float)
    direct = np.array([[pm[i-1], pm[i-2], pm[i-3], pm[i-3:i].mean(),
                        pm[i-7:i].mean(), pm[i-7:i].std(ddof=0)] for i in range(7, count)])
    error = float(np.max(abs(direct - data.iloc[7:][HISTORY].to_numpy(float))))
    assert error < 1e-8
    assert runner.FEATURES == FEATURES
    assert all("PM25" not in names and "anomaly_score" not in names and "Date" not in names for names in FEATURES.values())
    return data, dict(prefix_rows=count, date_only_rows=len(dates), excluded_old_test_target_rows=len(dates)-count,
                      maximum_history_difference=error, all_history_endpoints_checked=count-7,
                      concentration_history_slice="PM25[t-7:t]; current PM25[t] excluded", old_test_targets_loaded=False,
                      rolling_observed_history=True, current_environment_is_contemporaneous=True)


def check_inner(out, protocol, frozen, data, events):
    table = pd.read_csv(out / "inner_real_only_metrics.csv", float_precision="round_trip")
    summary = pd.read_csv(out / "inner_candidate_summary.csv", float_precision="round_trip")
    assert len(table) == 4 * 2 * 14 and len(summary) == 3 * 2 * 14
    assert not table.duplicated(["year", "feature_set", "candidate"]).any()
    assert frozen["inner_uses_real_only"] and not frozen["outer_validation_used_for_selection"]
    assert frozen["metrics_sha256"] == sha(out / "inner_real_only_metrics.csv")
    assert frozen["source_sha256"] == sha(SOURCE)
    specs_by_id = {s["id"]: s for s in protocol["candidates"]}
    for record in table.itertuples():
        start = pd.Timestamp(record.year, 3, 1)
        end = pd.Timestamp(record.year + 1, 3, 1) - pd.Timedelta(days=1)
        train = data.iloc[7:][data.iloc[7:].date < start]
        val = data[data.date.between(start, end)]
        assert pd.Timestamp(record.train_end) == train.date.max() < start
        assert pd.Timestamp(record.validation_start) == start and pd.Timestamp(record.validation_end) == end
        assert record.n_train == len(train) and record.n == len(val)
        assert record.n_pollution == int((val.PM25 > 75).sum())
        assert json.loads(record.spec) == specs_by_id[record.candidate]
    max_difference = 0.
    for fold, (train_end, _, years) in FOLDS.items():
        for feature_set in FEATURES:
            subset = table[table.year.isin(years) & table.feature_set.eq(feature_set)]
            assert pd.to_datetime(subset.validation_end).max() <= pd.Timestamp(train_end)
            reference = subset[subset.candidate.eq("unweighted")].set_index("year").loc[years]
            candidates = []
            for candidate, group in subset.groupby("candidate", sort=False):
                g = group.set_index("year").loc[years]
                ar = g.rmse_all.to_numpy() / reference.rmse_all.to_numpy()
                hr = g.rmse_pollution.to_numpy() / reference.rmse_pollution.to_numpy()
                br = abs(g.bias_pollution.to_numpy()) / np.maximum(abs(reference.bias_pollution.to_numpy()), 1e-8)
                cr = g.rmse_clean.to_numpy() / reference.rmse_clean.to_numpy()
                record = dict(candidate=candidate, score=float(.6*hr.mean()+.3*br.mean()+.1*ar.mean()),
                              mean_high_ratio=float(hr.mean()), mean_bias_ratio=float(br.mean()),
                              maximum_all_ratio=float(ar.max()), maximum_high_ratio=float(hr.max()),
                              maximum_clean_ratio=float(cr.max()))
                candidates.append(record)
                saved = summary[summary.fold.eq(fold) & summary.feature_set.eq(feature_set) & summary.candidate.eq(candidate)]
                assert len(saved) == 1
                for key, value in record.items():
                    if key != "candidate":
                        max_difference = max(max_difference, close(value, saved.iloc[0][key]))
            for policy, ag, cg in [("guarded", 1.05, 1.10), ("tail_tradeoff", 1.15, 1.20)]:
                eligible = [r for r in candidates if r["maximum_all_ratio"] <= ag and r["maximum_clean_ratio"] <= cg
                            and r["maximum_high_ratio"] <= 1.05 and r["mean_high_ratio"] <= .98 and r["mean_bias_ratio"] <= .95]
                chosen = min(eligible, key=lambda r: (r["score"], r["candidate"])) if eligible else next(r for r in candidates if r["candidate"] == "unweighted")
                f = frozen["decisions"][fold][feature_set][policy]
                assert f["inner_years"] == years and f["candidate"] == chosen["candidate"]
                assert f["spec"] == specs_by_id[chosen["candidate"]]
                assert f["fallback_to_baseline"] == (not bool(eligible))
                close(f["score"], chosen["score"])
    inner_events = [r for r in events if r["event"] == "inner_complete"]
    assert len(inner_events) == 8 and sum(r["actual_model_fits"] for r in inner_events) == 56
    assert all(r["actual_model_fits"] == 7 for r in inner_events)
    return dict(metric_rows=len(table), candidate_summary_rows=len(summary), independently_recomputed_decisions=12,
                inner_actual_component_fits=56, maximum_selection_statistic_difference=max_difference,
                independent_per_outer_fold_years={f: v[2] for f, v in FOLDS.items()},
                no_inner_synthetic=True, inner_models_not_saved_or_refitted=True)


def classify_from_archive(frame, fold):
    prep = read_json(OLD / f"fold_{fold}" / "fold_preprocessing.json")
    names = prep["selection"]["selected"]
    info = prep["clustering"]
    centers = pd.read_csv(OLD / f"fold_{fold}" / "cluster_centers.csv", float_precision="round_trip")
    minimum, span = np.asarray(info["feature_minimum"]), np.asarray(info["feature_span"])
    env = (frame[names].to_numpy(float)-minimum)/span
    center_env = (centers[names].to_numpy(float)-minimum)/span
    env /= np.maximum(np.linalg.norm(env, axis=1, keepdims=True), 1e-8)
    center_env /= np.maximum(np.linalg.norm(center_env, axis=1, keepdims=True), 1e-8)
    scores = np.exp(-.5*((frame.PM25.to_numpy(float)[:,None]-centers.PM25.to_numpy(float))/info["sigma_y"])**2)
    scores *= env @ center_env.T
    return scores.argmax(1)


def generation_for_audit(data, fold, seed, profile, source_hashes):
    if profile == "real_only":
        return None, (None, None), None
    prefix = OLD / f"fold_{fold}"
    labels = pd.read_csv(prefix / "eligible_training_clusters.csv")
    quotas = np.asarray(read_json(prefix / "quota_capped_inverse.json")["quotas"], int)
    for p in [prefix / "eligible_training_clusters.csv", prefix / "quota_capped_inverse.json", prefix / "fold_preprocessing.json", prefix / "cluster_centers.csv"]:
        source_hashes[str(p)] = sha(p)
    if profile == "bootstrap":
        rng = np.random.default_rng(seed + 811)
        chosen = np.concatenate([rng.choice(np.flatnonzero(labels.cluster.to_numpy() == c), size=q, replace=True)
                                 for c, q in enumerate(quotas) if q])
        ids = labels.endpoint_id.to_numpy(int)[chosen]
        frame = data.iloc[ids][FULL + HISTORY].copy().reset_index(drop=True)
        frame["context_id"] = ids
        frame["requested_cluster"] = labels.cluster.to_numpy(int)[chosen]
        return frame, (None, None), None
    batch, branch = (OLD, "class_and_moments") if profile == "original_direction" else (NATURAL, "natural_reference_ri_sparse_means")
    path = batch / f"fold_{fold}" / f"seed_{seed}" / branch / "final/synthetic.csv"
    source_hashes[str(path)] = sha(path)
    frame = pd.read_csv(path, float_precision="round_trip")
    frame[FULL] = frame[FULL].astype(np.float32)
    ids = frame.context_id.to_numpy(int)
    assert ids.min() >= 7 and data.date.iloc[ids].le(FOLDS[fold][0]).all()
    for name in HISTORY:
        frame[name] = data[name].iloc[ids].to_numpy(float)
    expected = np.bincount(frame.requested_cluster.to_numpy(int), minlength=len(quotas))
    np.testing.assert_array_equal(expected, quotas)
    np.testing.assert_array_equal(classify_from_archive(frame, fold), frame.requested_cluster.to_numpy(int))
    pm, di, ri = [frame[k].to_numpy(float) for k in ["PM25", "DI", "RI_proxy"]]
    corr_di, corr_ri = float(np.corrcoef(pm, di)[0,1]), float(np.corrcoef(pm, ri)[0,1])
    ws = np.hypot(frame.U10.to_numpy(float), frame.V10.to_numpy(float))
    iw = float(np.max(abs(frame.WS.to_numpy(float)-ws)))
    idiff = float(np.max(abs(di-frame.BLH.to_numpy(float)*ws)))
    ir = float(np.max(abs(ri-frame.NO2.to_numpy(float)-frame.MDA8.to_numpy(float))))
    train = data[data.date.le(FOLDS[fold][0])]
    domain = bool((frame[["PM25","MDA8","NO2","BLH","SLP","SSR","T2m","TP"]].to_numpy(float)>=0).all()
                  and frame.RH.between(0,100).all() and frame.TCC.between(0,1).all())
    shared = bool(len(frame)==quotas.sum() and np.isfinite(frame[FULL].to_numpy(float)).all() and domain
                  and (pm<=train.PM25.max()).all() and corr_di<=0 and iw<=1e-4 and idiff<=.02 and ir<=.001 and pm.std()>1e-6)
    original = shared and corr_ri>=0
    counts = np.bincount(labels.cluster.to_numpy(int), minlength=len(quotas))
    importance = counts[frame.requested_cluster.to_numpy(int)] / expected[frame.requested_cluster.to_numpy(int)]
    importance /= importance.sum()
    centered_pm, centered_ri = pm-importance@pm, ri-importance@ri
    covariance = float(importance@(centered_pm*centered_ri))
    natural_corr = covariance/np.sqrt(float(importance@(centered_pm**2))*float(importance@(centered_ri**2)))
    natural = bool(shared and natural_corr>=0) if profile == "natural_reference_sparse" else None
    q = pd.read_csv(batch / "accepted_quality.csv", float_precision="round_trip")
    saved = q[q.fold.eq(fold)&q.seed.eq(seed)&q.profile.eq(branch)&q.checkpoint_strategy.eq("final")]
    assert len(saved)==1 and original==bool(saved.iloc[0].passed)
    for key, val in [("corr_pm_di",corr_di),("corr_pm_ri_proxy",corr_ri),
                     ("identity_WS_max_abs_error",iw),("identity_DI_max_abs_error",idiff),("identity_RI_max_abs_error",ir)]:
        close(val, saved.iloc[0][key])
    if natural is not None:
        assert natural==bool(saved.iloc[0].reference_constraint_passed)
        close(natural_corr,saved.iloc[0].natural_reference_corr_pm_ri)
        close(covariance,saved.iloc[0].natural_reference_cov_pm_ri)
    assert original if profile == "original_direction" else natural
    diagnostic = dict(fold=fold,seed=seed,augmentation=profile,n_generated=len(frame),float32_restored=True,
                      original_constraint_passed=bool(original),reference_constraint_passed=natural,
                      corr_pm_di=corr_di,corr_pm_ri_proxy=corr_ri,natural_reference_corr_pm_ri=natural_corr,
                      history_context_maximum_date=str(data.date.iloc[ids-1].max().date()),
                      endpoint_maximum_date=str(data.date.iloc[ids].max().date()))
    return frame, (bool(original), natural), diagnostic


def verify(out):
    out = Path(out)
    complete = read_json(out / "experiment_complete.json")
    rows = pd.read_csv(out / "outer_validation_metrics.csv", float_precision="round_trip")
    bins = pd.read_csv(out / "concentration_bin_metrics.csv", float_precision="round_trip")
    fits = pd.read_csv(out / "actual_fit_counts.csv")
    assert complete["completed"] and len(rows)==288 and len(bins)==1440 and len(fits)==72
    assert not rows.duplicated(KEYS).any() and not bins.duplicated(KEYS+["bin_index"]).any()
    expected = set(itertools.product(FOLDS, SEEDS, FEATURES, PROFILES, POLICIES))
    assert set(rows[KEYS].itertuples(index=False,name=None))==expected
    protocol = read_json(out / "protocol_before_training.json")["protocol"]
    frozen = read_json(out / "inner_selection_frozen.json")
    assert protocol["folds"]=={k:list(v) for k,v in FOLDS.items()} and protocol["feature_sets"]==FEATURES
    assert protocol["source_csv_sha256"]==sha(SOURCE)==frozen["source_sha256"]
    assert not protocol["inner_uses_synthetic"] and not protocol["gate_uses_synthetic"] and not protocol["gate_uses_real_targets_at_inference"]
    source_hashes = dict(read_json(out / "source_integrity.json")["source_sha256"])
    assert all(sha(path)==hash_ for path,hash_ in source_hashes.items())
    source_audit = read_json(ROOT / "data/source_audit.json")
    book = Path(source_audit["source"])
    assert sha(book)==source_audit["source_sha256"]
    source_hashes[str(book)] = sha(book)
    events = [json.loads(line) for line in (out / "progress.jsonl").read_text(encoding="utf-8").splitlines() if line]
    outer_started = [pd.Timestamp(e["time"]) for e in events if e["event"]=="outer_fit_started"]
    assert pd.Timestamp(frozen["frozen_at"]) < min(outer_started)
    repair = read_json(out / "implementation_repairs_before_outer.json")
    assert repair["selection_sha256"]==sha(out / "inner_selection_frozen.json") and repair["frozen_protocol_unchanged"]
    stage_code = {}
    for stage in ["inner", "outer"]:
        path = out / f"runtime_code_sha256_{stage}.json"
        if path.exists():
            mapping = read_json(path)
            for name, digest in mapping.items():
                assert sha(out / f"code_snapshot_{stage}" / name)==digest
            stage_code[stage] = mapping
    assert "outer" in stage_code
    for name,digest in stage_code["outer"].items():
        assert sha(ROOT/name)==digest==repair["runtime_source_sha256"][name]
    initial_code = read_json(out / "code_sha256.json")
    assert all(sha(out / "code_snapshot" / name)==digest for name,digest in initial_code.items())
    data, data_audit = check_data_and_history()
    inner_audit = check_inner(out, protocol, frozen, data, events)
    model_records, quality_records = [], []
    generated_cache, base_consistency, tail_consistency, gate_consistency = {}, {}, {}, {}
    max_prediction_difference=max_component_difference=max_metric_difference=max_bin_difference=0.
    for fold,(train_end,val_end,_) in FOLDS.items():
        labels = pd.read_csv(OLD / f"fold_{fold}" / "eligible_training_clusters.csv")
        ids = labels.endpoint_id.to_numpy(int)
        np.testing.assert_array_equal(ids,np.arange(7,int(data.date.le(train_end).sum())))
        train = data.iloc[ids]
        val = data[data.date.gt(train_end)&data.date.le(val_end)]
        assert train.date.max()<val.date.min() and val.date.max()<=pd.Timestamp("2023-08-31")
        subset = rows[rows.fold.eq(fold)]
        for row in subset.itertuples(index=False):
            names = FEATURES[row.feature_set]
            spec = frozen["decisions"][fold][row.feature_set][row.policy]["spec"]
            assert json.loads(row.spec)==spec and row.candidate==spec["id"]
            cache_key=(fold,row.seed,row.augmentation)
            if cache_key not in generated_cache:
                frame,flags,diagnostic=generation_for_audit(data,fold,row.seed,row.augmentation,source_hashes)
                generated_cache[cache_key]=(frame,flags)
                if diagnostic is not None:quality_records.append(diagnostic)
            frame,flags=generated_cache[cache_key]
            assert flag(row.original_constraint_passed)==flags[0] and flag(row.reference_constraint_passed)==flags[1]
            assert row.n_train==len(train) and row.n_generated==(0 if frame is None else len(frame))
            weights=independent_tail_weights(train.PM25.to_numpy(float),spec["scheme"])
            fake=np.full(0 if frame is None else len(frame),.25)
            assert abs(weights.mean()-1)<1e-12
            weight_stats=dict(real_weight_total=float(weights.sum()),synthetic_weight_total=float(fake.sum()),
                              real_tail_weight_total=float(weights[train.PM25.to_numpy()>75].sum()),
                              real_gt150_weight_total=float(weights[train.PM25.to_numpy()>150].sum()),
                              synthetic_tail_weight_total=0. if frame is None else float(fake[frame.PM25.to_numpy()>75].sum()),
                              real_weight_minimum=float(weights.min()),real_weight_maximum=float(weights.max()),
                              synthetic_per_row_weight=.25 if len(fake) else 0.)
            for key,value in weight_stats.items():close(value,getattr(row,key))
            folder=out/f"fold_{fold}"/f"seed_{row.seed}"/row.feature_set/row.augmentation/row.policy
            model_path,csv_path=folder/"predictor.joblib",folder/"predictions.csv"
            model_hash,csv_hash=sha(model_path),sha(csv_path)
            payload=joblib.load(model_path);model=payload["model"]
            assert payload["feature_names"]==names==model.feature_names and payload["spec"]==spec==model.spec
            assert payload["task"]=="same_day" and model.base.n_features_in_==len(names)
            for estimator in [model.base,model.tail]:
                if estimator is not None:
                    assert estimator.n_features_in_==len(names)
                    for k,v in protocol["hgb_parameters"].items():assert estimator.get_params()[k]==v
            x=val[names].to_numpy(float);y=val.PM25.to_numpy(float)
            assert np.isfinite(x).all()
            base=model.base.predict(x)
            tail=base if model.tail is None else model.tail.predict(x)
            if spec["mode"]=="gate":
                assert model.gate is not None and model.gate.n_features_in_==len(names)
                for k,v in protocol["gate_parameters"].items():assert model.gate.get_params()[k]==v
                np.testing.assert_array_equal(model.gate.classes_,[0,1])
                probability=model.gate.predict_proba(x)[:,1]
                fraction=probability**spec["power"]
            else:
                assert model.gate is None
                probability=np.zeros(len(y))
                fraction=np.ones(len(y)) if spec["mode"]=="weighted" else np.full(len(y),spec.get("alpha",0.))
            assert ((probability>=0)&(probability<=1)).all() and ((fraction>=0)&(fraction<=1)).all()
            independent=tail if spec["mode"]=="weighted" else base+fraction*(tail-base) if spec["mode"] in ["blend","gate"] else base
            saved=pd.read_csv(csv_path,float_precision="round_trip")
            np.testing.assert_array_equal(pd.to_datetime(saved.date).to_numpy(),val.date.to_numpy())
            np.testing.assert_array_equal(saved.observed_pm25.to_numpy(),y)
            components=dict(predicted_pm25=independent,base_prediction=base,tail_prediction=tail,
                            gate_probability=probability,mixing_fraction=fraction)
            component_error=max(float(np.max(abs(values-saved[k].to_numpy()))) for k,values in components.items())
            assert component_error<1e-8
            predicted=model.predict(x)
            prediction_error=float(np.max(abs(predicted-saved.predicted_pm25.to_numpy())))
            assert prediction_error<1e-8 and np.max(abs(predicted-independent))<1e-8
            base_key=(fold,row.seed,row.feature_set,row.augmentation)
            if base_key in base_consistency:np.testing.assert_allclose(base,base_consistency[base_key],atol=1e-12,rtol=0)
            else:base_consistency[base_key]=base
            tail_key=base_key+(spec["scheme"],)
            if tail_key in tail_consistency:np.testing.assert_allclose(tail,tail_consistency[tail_key],atol=1e-12,rtol=0)
            else:tail_consistency[tail_key]=tail
            if model.gate is not None:
                gate_key=(fold,row.seed,row.feature_set)
                if gate_key in gate_consistency:np.testing.assert_allclose(probability,gate_consistency[gate_key],atol=1e-12,rtol=0)
                else:gate_consistency[gate_key]=probability
            metrics=independent_metrics(y,predicted)
            metric_error=max(close(value,getattr(row,key)) for key,value in metrics.items())
            chosen_bins=bins
            for k in KEYS:chosen_bins=chosen_bins[chosen_bins[k].eq(getattr(row,k))]
            assert len(chosen_bins)==5
            bin_error=0.
            for bi,(lo,hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                mask=(y>lo)&(y<=hi);error=predicted[mask]-y[mask]
                b=chosen_bins[chosen_bins.bin_index.eq(bi)].iloc[0]
                for k,value in dict(n=int(mask.sum()),rmse=float(np.sqrt(np.mean(error**2))) if mask.any() else None,
                                    bias=float(error.mean()) if mask.any() else None,mae=float(abs(error).mean()) if mask.any() else None).items():
                    bin_error=max(bin_error,close(value,b[k]))
            assert sha(model_path)==model_hash and sha(csv_path)==csv_hash
            max_prediction_difference=max(max_prediction_difference,prediction_error)
            max_component_difference=max(max_component_difference,component_error)
            max_metric_difference=max(max_metric_difference,metric_error)
            max_bin_difference=max(max_bin_difference,bin_error)
            model_records.append(dict(zip(KEYS,[getattr(row,k) for k in KEYS]),
                                      prediction_maximum_difference=prediction_error,component_maximum_difference=component_error,
                                      metric_maximum_difference=metric_error,bin_maximum_difference=bin_error,
                                      model_sha256=model_hash,prediction_csv_sha256=csv_hash))
        print(f"verified {fold}: {len(subset)} models",flush=True)
    assert len(model_records)==288 and len(quality_records)==18
    for row in fits.itertuples():
        choices=frozen["decisions"][row.fold][row.features]
        required={"unit"}|{c["spec"]["scheme"] for c in choices.values() if c["spec"]["mode"]!="base"}
        expected_count=len(required)+int(any(c["spec"]["mode"]=="gate" for c in choices.values()))
        reused=row.profile=="real_only" and row.seed!=42
        assert bool(row.reused)==reused and row.actual_new_fits==(0 if reused else expected_count)
    outer_fits=int(fits.actual_new_fits.sum())
    assert outer_fits==complete["outer_actual_new_fits"]==260
    baseline_duplicates=[]
    for fold in FOLDS:
        for feature in FEATURES:
            for policy in POLICIES:
                paths=[out/f"fold_{fold}"/f"seed_{s}"/feature/"real_only"/policy/"predictions.csv" for s in SEEDS]
                ref=pd.read_csv(paths[0],float_precision="round_trip").predicted_pm25.to_numpy()
                difference=max(float(np.max(abs(pd.read_csv(p,float_precision="round_trip").predicted_pm25.to_numpy()-ref))) for p in paths[1:])
                assert difference==0
                baseline_duplicates.append(dict(fold=fold,feature_set=feature,policy=policy,seed_predictions_identical=True))
    assert all(sha(path)==digest for path,digest in source_hashes.items())
    audit=dict(verified=True,verified_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),models_reloaded=288,
               outer_metric_rows=288,concentration_bin_rows=1440,fit_event_rows=72,
               inner_actual_component_fits=56,outer_actual_component_fits=outer_fits,total_actual_component_fits=56+outer_fits,
               new_GAN_fits=0,maximum_prediction_difference=max_prediction_difference,
               maximum_component_difference=max_component_difference,maximum_metric_difference=max_metric_difference,
               maximum_bin_difference=max_bin_difference,data_history_audit=data_audit,inner_selection_audit=inner_audit,
               fixed_generator_qualification_records=quality_records,source_sha256=source_hashes,
               sources_unchanged=True,original_workbook_unchanged=True,runtime_code_sha256_by_stage=stage_code,
               initial_snapshot_code_sha256=initial_code,repairs_before_outer=repair,
               inner_selection_sha256=sha(out/"inner_selection_frozen.json"),
               real_baseline_duplicates=baseline_duplicates,
               real_seed_rows_are_independent_fits=False,seed_spread_is_confidence_interval=False,
               provenance_limits=["Inner metrics and selection were independently recalculated from saved inner records; inner models were not saved and not refitted.",
                                  "Training weights are verified from frozen runtime source and independently recomputed weight audits; no training refit performed.",
                                  "Historical PM inputs use prior observed concentrations, requiring rolling observations at inference.",
                                  "Existing forward validation periods are exploratory, not newly blind test data."],
               no_fit_called=True,no_old_test_scoring=True,CPU_threads=4,
               verifier_sha256=sha(Path(__file__)))
    # No success audit is emitted before all reload, metric, temporal and hash checks pass.
    pd.DataFrame(model_records).to_csv(out/"independent_model_reload_audit.csv",index=False)
    pd.DataFrame(quality_records).to_csv(out/"independent_fixed_generator_qualification.csv",index=False)
    (out/"integrity_audit.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    return audit


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=OUT)
    args=parser.parse_args()
    with threadpool_limits(limits=4):
        audit=verify(args.output)
    print(json.dumps({k:audit[k] for k in ["verified","models_reloaded","inner_actual_component_fits",
          "outer_actual_component_fits","total_actual_component_fits","maximum_prediction_difference",
          "maximum_component_difference","maximum_metric_difference","maximum_bin_difference"]},ensure_ascii=False))


if __name__=="__main__":
    main()
