"""Training-prefix audit of the disclosed AP trigger and covariance mixture."""
from pathlib import Path
import json
import sys
import hashlib
import run_experiment as ex
import numpy as np
import pandas as pd
from pm25_pipeline_v2 import load_frames, daily_dates
from physics import exact_quotas

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/patent_core_repair_20261020"
AP_CONFIG = dict(correlation_threshold=.3, vif_threshold=10.,
                 ap_preference_quantile=.1, ap_damping=.9,
                 ap_max_iter=500, ap_convergence_iter=30,
                 imbalance_threshold=.6)

def covariance(x, y, weights):
    return float(np.sum(weights * (x - weights @ x) * (y - weights @ y)))

def main():
    OUT.mkdir(exist_ok=False)
    sources = [ROOT/"data/multicity_training_prefix_20261018/长沙.csv",
               ROOT/"run_experiment.py", ROOT/"physics.py",
               ROOT/"seasonal_conditional_gan_20261017.py",
               ROOT.parent/"样本不平衡-专利申请技术交底书0410(2).docx"]
    hashes = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    ex.dump_json(OUT/"protected_sources.json", hashes)
    cs = load_frames(ROOT/"data/multicity_training_prefix_20261018")["长沙"]
    dates = daily_dates(cs.Date)
    if not np.all(np.diff(dates) == np.timedelta64(1, "D")):
        raise ValueError("Noncontiguous calendar")
    rows, classes = [], []
    for fold, end in [("2018","2018-02-21"),("2019","2019-02-21"),("2020","2020-02-22")]:
        train = ex.engineer(cs.loc[cs.Date <= end].reset_index(drop=True))
        selected, selection = ex.fit_feature_selection(train, AP_CONFIG)
        labels, counts, centers, ap = ex.cluster_training(train, selected, AP_CONFIG)
        d = OUT/f"audit_fold_{fold}";d.mkdir()
        ex.dump_json(d/"selection.json", selection)
        ex.dump_json(d/"AP.json", ap)
        centers.to_csv(d/"centers.csv", index=False)
        pd.DataFrame(dict(date=train.Date, label=labels)).to_csv(d/"training_labels.csv", index=False)
        # Quotas follow all-row AP counts; contexts require seven earlier dates.
        eligible = train.iloc[7:].reset_index(drop=True)
        el = labels[7:]; ec = np.bincount(el, minlength=len(counts))
        if min(ec) == 0: raise ValueError("AP class has no valid seven-day context")
        total = int(np.floor(.3 * len(train)))
        q = exact_quotas(counts, total)
        w_natural = np.full(len(eligible), 1/len(eligible))
        w_quota = q[el] / (total * ec[el])
        y = eligible.PM25.to_numpy()
        for mode,w in [("natural",w_natural),("inverse_quota",w_quota)]:
            for feature in ["DI","RI_proxy"]:
                v=eligible[feature].to_numpy()
                meansy=np.array([y[el==c].mean() for c in range(len(counts))])
                meansv=np.array([v[el==c].mean() for c in range(len(counts))])
                mass=np.array([w[el==c].sum() for c in range(len(counts))])
                within=sum(mass[c]*np.mean((y[el==c]-meansy[c])*(v[el==c]-meansv[c])) for c in range(len(counts)))
                between=covariance(meansy,meansv,mass)
                totalcov=covariance(y,v,w)
                assert abs(totalcov-within-between) < 1e-6 * max(1,abs(totalcov))
                rows.append(dict(fold=fold,train_end=end,n=len(train),classes=len(counts),
                                 B=ap["B"],patent_trigger=ap["expansion_triggered"],
                                 population=mode,feature=feature,covariance=totalcov,
                                 within_covariance=within,between_covariance=between,
                                 correlation=totalcov / np.sqrt(covariance(y,y,w)*covariance(v,v,w)),
                                 high_fraction=float(w @ (y>75)), mean_PM25=float(w @ y)))
        for c in range(len(counts)):
            f=eligible.loc[el==c]
            classes.append(dict(fold=fold,cluster=c,n_all=int(counts[c]),n_eligible=int(ec[c]),quota=int(q[c]),
                                pm_mean=float(f.PM25.mean()),pm_max=float(f.PM25.max()),
                                high_fraction=float((f.PM25>75).mean()),
                                DI_corr=float(f.PM25.corr(f.DI)),
                                RI_corr=float(f.PM25.corr(f.RI_proxy))))
        print(f"fold={fold} B={ap['B']:.6f} trigger={ap['expansion_triggered']} k={len(counts)} selected={selected}", flush=True)
    pd.DataFrame(rows).to_csv(OUT/"covariance_mixture_audit.csv",index=False)
    pd.DataFrame(classes).to_csv(OUT/"AP_class_quota_audit.csv",index=False)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    ex.dump_json(OUT/"audit_manifest.json", dict(cap="2021-02-21",ap_config=AP_CONFIG,
                 augmentation_ratio_for_diagnostic=.3,training_only=True,
                 note="Inverse quota population is a diagnostic, not a claim that augmentation was triggered."))
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
