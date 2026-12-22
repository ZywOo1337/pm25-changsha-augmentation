"""Audit row expansion versus effective class influence; no fitting."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
BASE = ROOT/"outputs/patent_aligned_reference_20261021"
REPAIR = BASE/"allocation_repair"
OUT = ROOT/"diagnostics/method_rationality_20261021"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    outputs = [OUT/"类别行数与有效权重.csv", OUT/"扩充实际影响汇总.csv", OUT/"quota_verification.json"]
    if any(p.exists() for p in outputs):
        raise FileExistsError("Existing audit is immutable")
    source = REPAIR/"all_qualifications.json"
    qualifications = json.loads(source.read_text(encoding="utf-8"))
    protected = {str(source): sha(source)}
    classes, banks = [], []
    for qa in qualifications:
        if not qa["qualified"]:
            continue
        fold, seed, route = str(qa["fold"]), qa["seed"], qa["route"]
        train_file = BASE/f"fold_{fold}/real_train.csv"
        ap_file = BASE/f"fold_{fold}/AP_labels.csv"
        bundle_file = BASE/f"fold_{fold}/training_bundle.npz"
        extra_file = REPAIR/f"fold_{fold}/seed_{seed}/{route}/accepted.csv"
        for path in [train_file, ap_file, bundle_file, extra_file]:
            protected[str(path)] = sha(path)
        dates = pd.read_csv(train_file, usecols=["Date"], dtype=str).Date
        assert dates.max() <= "2021-02-21"
        tr = pd.read_csv(train_file, float_precision="round_trip")
        ap = pd.read_csv(ap_file)
        assert ap.date.tolist() == dates.tolist()
        extra = pd.read_csv(extra_file, float_precision="round_trip")
        parent = extra.parent_index.to_numpy(int)
        assert np.array_equal(extra.context_endpoint, dates.to_numpy()[parent])
        original_labels = ap.label.to_numpy(int)
        fake_labels = extra.requested_class.to_numpy(int)
        assert np.array_equal(original_labels[parent], fake_labels)
        counts = np.bincount(original_labels)
        added = np.bincount(fake_labels, minlength=len(counts))
        with np.load(bundle_file, allow_pickle=False) as z:
            eligible_counts = np.bincount(z["labels"], minlength=len(counts))
            quotas = z["quotas"]
        np.testing.assert_array_equal(added, quotas)
        copies = np.bincount(parent, minlength=len(tr))
        rw = 1/(1+copies)
        fw = rw[parent]
        effective = np.bincount(np.r_[original_labels, fake_labels],
            weights=np.r_[rw, fw], minlength=len(counts))
        np.testing.assert_allclose(effective, counts, rtol=0, atol=1e-10)
        high_before = int((tr.PM25>75).sum())
        high_after = float(rw[tr.PM25>75].sum()+fw[extra.PM25>75].sum())
        key = dict(fold=fold, seed=seed, route=route)
        for c in range(len(counts)):
            values = tr.PM25.to_numpy()[original_labels==c]
            classes.append(dict(**key, AP_class=c, real_count=int(counts[c]),
                eligible_context_count=int(eligible_counts[c]), added_count=int(added[c]),
                apparent_total_count=int(counts[c]+added[c]), effective_weight=float(effective[c]),
                real_PM_mean=float(values.mean()), real_PM_max=float(values.max()),
                real_high_fraction=float(np.mean(values>75))))
        banks.append(dict(**key, real_count=len(tr), added_count=len(extra),
            unique_parent_count=len(np.unique(parent)), synthetic_effective_weight=float(fw.sum()),
            total_effective_weight=float(rw.sum()+fw.sum()), high_weight_before=high_before,
            high_weight_after=high_after, max_class_mass_error=float(np.max(abs(effective-counts)))))
    assert len(banks)==9
    assert all(sha(p)==h for p,h in protected.items())
    pd.DataFrame(classes).to_csv(outputs[0], index=False, encoding="utf-8-sig")
    pd.DataFrame(banks).to_csv(outputs[1], index=False, encoding="utf-8-sig")
    result = dict(new_fits=0, qualified_banks=len(banks), parent_class_matches_requested=True,
        class_mass_preserved=True, numeric_cap="2021-02-21", all_sources_unchanged=True,
        max_class_mass_error=max(x["max_class_mass_error"] for x in banks),
        conclusion="Inverse quotas increase within-class rows; anchor weights preserve natural class total influence.",
        source_sha256=protected)
    outputs[2].write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(pd.DataFrame(banks).round(6).to_string(index=False))


if __name__=="__main__":
    main()
