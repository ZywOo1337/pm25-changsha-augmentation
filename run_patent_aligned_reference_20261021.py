"""New-reference, fixed factorial; preserves all historical experiments."""
from pathlib import Path
import sys, json, hashlib, shutil
import run_experiment as ex
import numpy as np
import pandas as pd
import joblib
import torch
from threadpoolctl import threadpool_limits
import aligned_reference_pipeline_20261021 as data
import patent_regional_gan_20261020 as gan
from audit_patent_core_20261020 import AP_CONFIG
from class_consistency_losses import APClassConsistency
from physics import exact_quotas
from run_patent_lipschitz_repair_20261020 import row_gate, bank_quality
from run_patent_anchor_mass_20261020 import anchor_weights

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/patent_aligned_reference_20261021"
SEEDS = [42, 2026, 3407]
ARMS = ["E20", "R22", "G_no_cov", "G_phys", "D_no_cov", "D_phys"]
ROUTES = ["no_cov", "phys"]
FULL, NEIGH, FEATURES = data.FULL, data.NEIGH, data.FEATURES

def dump(p, x): ex.dump_json(p, x)
def read(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def log(x): print(x, flush=True)


def prepare():
    OUT.mkdir(exist_ok=False)
    dump(OUT/"protocol_before_training.json", dict(
        task="retrospective full-day Changsha estimation after next00 publication; not advance forecast",
        target="separate archived city-hour aggregate; not verified official daily target or original-table repair",
        numeric_cap=data.CAP, folds=data.FOLDS, seeds=SEEDS, arms=ARMS,
        hypothesis="Remove the detected pollutant-window ambiguity, then test whether DI/RI soft constraints improve conditional augmentation beyond an identical-input baseline.",
        intervention="Change the input adapter and reference provenance; reuse the existing regional cGAN trainer unchanged.",
        evaluation="All arms same predeclared complete-pollutant calendar cohort; retain excluded dates, no target imputation. Event matching split at missing dates, boundary events marked.",
        main_comparisons="G_phys versus R22, G_no_cov, D_phys; E20 is an information-control only",
        generator=gan.DEFAULT_CONFIG, new_GAN_fits=18,
        model="HGB200 lr.05 leaves15 L2=1; same fixed parameters; regional arms predict local residual to neighbour mean",
        covariance_ablation="Only DI/RI soft covariance loss on/off; nonnegative domain map and peak penalty retained in BOTH arms; same acceptance physics gates",
        patent="Training-only Pearson/VIF then AP, B<.6, inverse low-frequency quotas, seven-day LSTM GAN, DI/RI and peak soft constraints",
        AP_config=AP_CONFIG, expansion="Keep B<.6 unchanged. If not triggered, all GAN arms explicitly forced mechanism ablations.",
        quotas="floor(.3*n_available_train_days), inverse AP counts over all available training days; eligible GAN contexts must include all preceding7 calendar days",
        generation="64 fixed candidates per quota slot; paired context/noise, first eligible; fixed final epoch only",
        qualification="Unchanged prior support/AP/history/complete quotas/natural-prior DI-RI/moment/spread tests; residual support and regional covariance error<=.20",
        fallback="Whole unqualified bank admits zero rows and uses R22 checkpoint; no seed/threshold cherry picking",
        mass="Each real parent and its k derivatives weighted1/(1+k); paired real duplicates control binning effects",
        adoption="All9 physics banks qualify; for every seed pooled overall and high error improve versus R22/G_no_cov/D_phys, high>=5% versus R22, ordinary<=1% deterioration, observed-segment missed/false counts do not increase",
        original_task="No original label or checkpoint changes; new-reference RMSE cannot be advertised as old-task improvement",
        limitations="Weather remains original supplied data, daily window/upstream CTGAN provenance unverified; archived city coverage not station-quality certification; historical years repeatedly used",
        RI="NO2 daily mean + MDA8 daily max8h is a statistical proxy with different averaging operators, not conservation",
        DI="BLH times speed from daily U10/V10 remains original meteorological proxy; daily mean of product not established",
        no_prediction_shift=True, no_future_target_inference=True, no_outer_test=True))
    sources = [ROOT/n for n in [
        "aligned_reference_pipeline_20261021.py", "run_patent_aligned_reference_20261021.py",
        "patent_regional_gan_20261020.py", "run_experiment.py", "physics.py",
        "class_consistency_losses.py", "run_patent_lipschitz_repair_20261020.py",
        "run_patent_core_repair_20261020.py", "run_patent_anchor_mass_20261020.py",
        "audit_patent_core_20261020.py", "pm25_evaluation.py"]]
    sources += list(data.REF.glob("*.csv")) + [data.REF/"contract_before_build.json"]
    sources += list(data.OLD.glob("*.csv"))
    dump(OUT/"protected_sources.json", {str(p): sha(p) for p in sources})
    snap = OUT/"code_snapshot"; snap.mkdir()
    for p in sources:
        if p.suffix == ".py": shutil.copyfile(p, snap/p.name)
    dump(OUT/"self_checks.json", data.self_checks())
    f, calendar, changes = data.load()
    calendar.to_csv(OUT/"calendar_manifest.csv", index=False)
    dump(OUT/"input_projection_log.json", changes)
    availability = []
    for fold in data.FOLDS:
        name, end, start, stop = fold
        trids, ids, ev = data.fold_ids(calendar, fold)
        tr = f.iloc[trids].reset_index(drop=True)
        # Restrict AP to declared patent local variables, not metadata/neighbours.
        ap_frame = tr[["Date"]+FULL]
        selected, selection = ex.fit_feature_selection(ap_frame, AP_CONFIG)
        with threadpool_limits(limits=2):
            labels, counts, centers, info = ex.cluster_training(ap_frame, selected, AP_CONFIG)
        label_by_calendar = np.full(len(f), -1, dtype=int)
        label_by_calendar[trids] = labels
        eligible_labels = label_by_calendar[ids]
        if np.any(np.bincount(eligible_labels, minlength=len(counts)) == 0):
            raise ValueError("AP class has no contiguous history; do not invent contexts")
        raw = f[FULL].to_numpy(float)
        lo = raw[trids].min(0)
        span = np.maximum(np.ptp(raw[trids], axis=0), 1e-8)
        z = ((raw-lo)/span).astype(np.float32)
        regions = f[NEIGH].to_numpy(float)
        rlo = regions[trids].min(0); rs = np.maximum(np.ptp(regions[trids], axis=0), 1e-8)
        context_ids = ids[:, None] + np.arange(-7, 0)
        assert np.all(calendar.evaluable.to_numpy()[context_ids])
        q = exact_quotas(counts, int(np.floor(.3*len(trids))))
        fd = OUT/f"fold_{name}"; fd.mkdir()
        tr.to_csv(fd/"real_train.csv", index=False)
        centers.to_csv(fd/"centers.csv", index=False)
        pd.DataFrame(dict(date=tr.Date, label=labels, calendar_id=trids)).to_csv(fd/"AP_labels.csv", index=False)
        dump(fd/"selection.json", selection)
        metadata = dict(fold=name, train_cutoff=end, last_training_label=str(tr.Date.iloc[-1]),
                        latest_source_stamp=str(calendar.source_stamp_last.iloc[trids[-1]]),
                        numeric_cap=data.CAP, reference_kind="archive_hourly_aggregate",
                        selected=selected, regional_minimum=rlo.tolist(), regional_span=rs.tolist(),
                        n_train_days=len(trids), n_GAN_endpoints=len(ids),
                        weather_window="unverified_original", day_window="D01 through D+1 00")
        dump(fd/"training_metadata.json", dict(metadata=metadata, AP=info, quotas=q.tolist(),
             maximum=float(raw[trids, 0].max()),
             forcing_ablation=not info["expansion_triggered"],
             eligible_class_counts=np.bincount(eligible_labels, minlength=len(counts)).tolist(),
             full_train_corr_DI=float(tr.PM25.corr(tr.DI)), full_train_corr_RI=float(tr.PM25.corr(tr.RI_proxy)),
             eligible_corr_DI=float(np.corrcoef(raw[ids,0],raw[ids,19])[0,1]),
             eligible_corr_RI=float(np.corrcoef(raw[ids,0],raw[ids,20])[0,1])))
        means = np.stack([z[ids, :18][eligible_labels == c].mean(0) for c in range(len(counts))])
        parent_positions = np.searchsorted(trids, ids)
        assert np.array_equal(trids[parent_positions], ids)
        np.savez_compressed(fd/"training_bundle.npz", context=z[context_ids, :18], real=z[ids],
            labels=eligible_labels, regional=((regions[ids]-rlo)/rs).astype(np.float32),
            minimum=lo, span=span, class_means=means, raw=raw[ids], previous=raw[ids-1],
            quotas=q, calendar_ids=ids, context_calendar_ids=context_ids, train_calendar_ids=trids,
            parent_positions=parent_positions, dates=f.Date.to_numpy()[ids].astype(str), regions=regions[ids])
        availability.append(dict(fold=name, n_train=len(trids), n_context=len(ids),
            calendar_eval=len(ev), evaluable=int(calendar.evaluable.iloc[ev].sum()),
            B=info["B"], n_clusters=len(counts), strict_trigger=info["expansion_triggered"]))
    pd.DataFrame(availability).to_csv(OUT/"availability.csv", index=False)
    dump(OUT/"preparation_complete.json", dict(complete=True, new_fits=0))
    log(pd.DataFrame(availability).to_string(index=False))


def state(fd):
    meta = read(fd/"training_metadata.json")
    with np.load(fd/"training_bundle.npz", allow_pickle=False) as a:
        z = {k: a[k] for k in a.files}
    bundle = {k: z[k] for k in ["context","real","labels","regional","minimum","span","class_means"]}
    bundle.update(maximum=meta["maximum"], primitive_names=data.PRIMITIVES, full_names=FULL,
                  metadata=meta["metadata"])
    ap = APClassConsistency(meta["metadata"]["selected"], pd.read_csv(fd/"centers.csv"), meta["AP"])
    return bundle, z, ap, meta


def generate(fd, seed, route, bundle, z, ap, plan):
    dest = fd/f"seed_{seed}"/route
    if not (dest/"model.pt").exists():
        gan.train_generator(bundle, True, route=="phys", seed, dest)
    elif not read(dest/"fit_audit.json")["completed"]:
        raise RuntimeError("Incomplete GAN must not be silently reused")
    if (dest/"qualification.json").exists():
        return read(dest/"qualification.json")
    g, mp = gan.restore_generator(dest/"model.pt")
    ids = plan["context_ids"].ravel()
    labels = np.repeat(plan["requested"], 64)
    noise = plan["noise"].reshape(-1, 8)
    generated = []
    for s in range(0, len(ids), 512):
        ix = ids[s:s+512]
        with torch.no_grad():
            _, raw = mp(g(torch.tensor(bundle["context"][ix]), torch.tensor(noise[s:s+512]),
                          torch.tensor(labels[s:s+512]), torch.tensor(bundle["regional"][ix])))
        generated.append(raw.numpy())
    raw = np.concatenate(generated).astype(float)
    good, parts = row_gate(raw, labels, ids, z["raw"], z["previous"], ap)
    b = z["regions"].mean(1); r = z["raw"][:, 0]-b
    fr = raw[:, 0]-b[ids]; tol = 1e-6*max(np.ptp(r), 1e-8)
    parts["regional_residual_support"] = (fr>=r.min()-tol)&(fr<=r.max()+tol)
    good &= parts["regional_residual_support"]
    grid = good.reshape(len(plan["requested"]), 64); has = grid.any(1)
    pick = np.flatnonzero(has)*64 + grid.argmax(1)[has]
    idx, accepted, lab = ids[pick], raw[pick], labels[pick]
    qa = bank_quality(accepted, lab, z["raw"], z["labels"], ap, z["quotas"],
                      bundle["minimum"], bundle["span"])
    if len(idx):
        nr = np.bincount(z["labels"], minlength=len(z["quotas"]))
        nf = np.bincount(lab, minlength=len(z["quotas"]))
        w = nr[lab]/nf[lab]; w /= w.sum()
        std = max(z["raw"][:,0].std()*b.std(), 1e-8)
        refcov = np.mean((z["raw"][:,0]-z["raw"][:,0].mean())*(b-b.mean()))/std
        fakecov = np.sum(w*(accepted[:,0]-w@accepted[:,0])*(b[idx]-w@b[idx]))/std
        qa.update(regional_covariance_reference=float(refcov),
                  regional_covariance_generated=float(fakecov),
                  regional_covariance_absolute_error=float(abs(fakecov-refcov)))
        qa["qualified"] = bool(qa["qualified"] and abs(fakecov-refcov)<=.20)
    else:
        qa["qualified"] = False
    qa.update(fold=fd.name.removeprefix("fold_"), seed=seed, route=route,
              requested=len(plan["requested"]), candidate_n=len(raw),
              accepted=len(idx), admitted_rows=len(idx) if qa["qualified"] else 0,
              model_sha256=sha(dest/"model.pt"))
    for name, values in [("accepted", accepted), ("matched_real", z["raw"][idx])]:
        t = pd.DataFrame(values, columns=FULL)
        t[NEIGH] = z["regions"][idx]
        t["parent_index"] = z["parent_positions"][idx]
        t["calendar_id"] = z["calendar_ids"][idx]
        t["context_endpoint"] = z["dates"][idx]
        t["requested_class"] = lab
        t.to_csv(dest/f"{name}.csv", index=False)
    np.savez_compressed(dest/"all_candidates.npz", raw=raw, eligible=good, selected_flat=pick,
                        **{f"pass_{k}":v for k,v in parts.items()})
    dump(dest/"qualification.json", qa)
    log(f"BANK {fd.name} {seed} {route}: {len(idx)}/{len(plan['requested'])}, qualified={qa['qualified']}")
    return qa


def train():
    if (OUT/"completion.json").exists():
        raise FileExistsError("Completed experiment; use report/audit, never train again")
    assert read(OUT/"preparation_complete.json")["complete"]
    hashes = read(OUT/"protected_sources.json")
    assert all(sha(p)==h for p,h in hashes.items())
    banks = []
    for fold in data.FOLDS:
        fd = OUT/f"fold_{fold[0]}"
        bundle, z, ap, meta = state(fd)
        for seed in SEEDS:
            sd = fd/f"seed_{seed}"; sd.mkdir(exist_ok=True)
            pp = sd/"fixed_generation_plan.npz"
            if not pp.exists():
                rng = np.random.default_rng(seed+411020)
                requested = np.repeat(np.arange(len(z["quotas"])), z["quotas"])
                context_ids = np.stack([rng.choice(np.flatnonzero(z["labels"]==c),64,replace=True) for c in requested])
                noise = rng.normal(size=(len(requested),64,8)).astype(np.float32)
                np.savez_compressed(pp, requested=requested, context_ids=context_ids, noise=noise)
            with np.load(pp) as n: plan = {k:n[k] for k in n.files}
            for route in ROUTES:
                banks.append(generate(fd,seed,route,bundle,z,ap,plan))
            a = torch.load(sd/"no_cov/initial_state.pt", weights_only=False)
            b = torch.load(sd/"phys/initial_state.pt", weights_only=False)
            assert all(torch.equal(a[k][v], b[k][v]) for k in ["generator","critic"] for v in a[k])
            with np.load(sd/"no_cov/shared_plan.npz") as a, np.load(sd/"phys/shared_plan.npz") as b:
                assert all(np.array_equal(a[k],b[k]) for k in a.files)
    dump(OUT/"all_qualifications.json", banks)
    dump(OUT/"all_generation_complete_before_scoring.json", dict(complete=True, GAN_fits=18))
    f, calendar, _ = data.load()
    predictions, ledger, metrics, events = [], [], [], []
    for fold in data.FOLDS:
        name = fold[0]; fd = OUT/f"fold_{name}"
        trids, _, ev = data.fold_ids(calendar, fold)
        tr = f.iloc[trids].reset_index(drop=True)
        ok = calendar.evaluable.iloc[ev].to_numpy(bool)
        val = f.iloc[ev[ok]]
        all_dates = calendar.date.iloc[ev].to_numpy()
        for seed in SEEDS:
            sd = fd/f"seed_{seed}"
            fitted = {}
            for arm in ARMS:
                residual = arm != "E20"
                columns = FEATURES if residual else FULL[1:]
                path = sd/f"{arm}.joblib"; fit = not path.exists()
                weights = np.ones(len(tr)); frame = tr; added = 0
                reason = "real-only"
                if arm.startswith(("G_","D_")):
                    route = arm[2:]
                    qa = read(sd/route/"qualification.json")
                    if not qa["qualified"]:
                        path = sd/"R22.joblib"; fit = False; reason = "entire bank rejected; no augmentation"
                    else:
                        extra = pd.read_csv(sd/route/("accepted.csv" if arm.startswith("G_") else "matched_real.csv"),
                                            float_precision="round_trip")
                        parents = extra.parent_index.to_numpy(int)
                        assert np.array_equal(tr.Date.to_numpy()[parents], extra.context_endpoint)
                        np.testing.assert_array_equal(extra[NEIGH], tr[NEIGH].to_numpy()[parents])
                        weights, _ = anchor_weights(len(tr), parents)
                        frame = pd.concat([tr, extra], ignore_index=True); added = len(extra)
                        np.savez_compressed(sd/f"{arm}_weights.npz", weights=weights, parent_ids=parents)
                        reason = "qualified synthesis" if arm.startswith("G_") else "matched real duplication"
                if fit:
                    target = frame.PM25.to_numpy()-(frame[NEIGH].mean(axis=1).to_numpy() if residual else 0)
                    with threadpool_limits(limits=2):
                        model = ex.model_factory("hgb",seed,{})
                        model.fit(frame[columns],target,sample_weight=weights)
                    joblib.dump(model,path)
                else: model = joblib.load(path)
                with threadpool_limits(limits=2):
                    p = model.predict(val[columns])
                if residual: p += val[NEIGH].mean(axis=1).to_numpy()
                p = np.maximum(p,0)
                whole = np.full(len(ev),np.nan); whole[ok] = p
                target = f.PM25.iloc[ev].to_numpy()
                m, ee = data.evaluate_calendar(all_dates,target,whole,ok)
                key = dict(fold=name,seed=seed,arm=arm)
                metrics.append(dict(**key,**m)); events.extend(dict(**key,**e) for e in ee)
                predictions.extend(dict(**key,date=d,reference_pm25=float(y),predicted_pm25=float(v),evaluable=bool(o))
                                   for d,y,v,o in zip(all_dates,target,whole,ok))
                ledger.append(dict(**key,path=str(path),model_sha256=sha(path),fitted_this_invocation=fit,
                                   added_rows=added,reason=reason,residual_decoder=residual))
                fitted[arm] = model
    pd.DataFrame(predictions).to_csv(OUT/"predictions_full_calendar.csv",index=False)
    pd.DataFrame(ledger).to_csv(OUT/"fit_ledger.csv",index=False)
    pd.DataFrame(metrics).to_csv(OUT/"fold_metrics.csv",index=False)
    pd.DataFrame(events).to_csv(OUT/"event_metrics.csv",index=False)
    assert all(sha(p)==h for p,h in hashes.items())
    dump(OUT/"completion.json",dict(completed=True,GAN_fits=18,
        unique_HGB_checkpoints=len(set(r["path"] for r in ledger)),n_groups=len(metrics),
        original_sources_unchanged=True,outer_test_read=False))
    log("Training and fixed-calendar scoring complete.")


if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    torch.set_num_threads(1)
    {"prepare":prepare,"train":train}[sys.argv[1]]()
