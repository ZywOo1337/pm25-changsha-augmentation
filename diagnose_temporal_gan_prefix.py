"""Archive-only paired DI/noise diagnostics using outer training prefixes."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/temporal_consistency_gan_20261014/diagnostics"
OLD = ROOT / "outputs/class_consistency_20261013"
RAW = ROOT / "outputs/natural_reference_20261014/train_only_raw_diagnostics"
FOLDS = ("main", "historical_2020", "historical_2021")
SEEDS = (42, 2026, 3407)
FIELDS = ("PM25", "NO2", "DI", "BLH", "WS")
HASHES = {}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def csv(path):
    HASHES[str(path)] = sha(path)
    return pd.read_csv(path, float_precision="round_trip")
def js(path):
    HASHES[str(path)] = sha(path)
    return json.loads(Path(path).read_text(encoding="utf-8"))
def save(name, data):data.to_csv(OUT/name, index=False, encoding="utf-8-sig")


def physical(frame, fake=False):
    frame = frame.copy()
    if fake:
        for name in ("PM25", "NO2", "BLH", "U10", "V10"):
            frame[name] = frame[name].astype(np.float32).astype(float)
    frame["WS"] = np.hypot(frame.U10.to_numpy(float), frame.V10.to_numpy(float))
    frame["DI"] = frame.BLH.to_numpy(float)*frame.WS.to_numpy(float)
    return frame


def paired_di(fake, real, fold, seed, source_kind):
    ids = fake.context_id.to_numpy(int)
    actual = real.iloc[ids]
    fB, fW = fake.BLH.to_numpy(float), fake.WS.to_numpy(float)
    rB, rW = actual.BLH.to_numpy(float), actual.WS.to_numpy(float)
    total = fB*fW-rB*rW
    from_B = .5*(fW+rW)*(fB-rB)
    from_W = .5*(fB+rB)*(fW-rW)
    assert np.allclose(total, from_B+from_W, rtol=0, atol=1e-8)
    return pd.DataFrame({"fold": fold, "seed": seed, "source_kind": source_kind, "context_id": ids,
                         "real_context_PM25": actual.PM25.to_numpy(float), "generated_PM25": fake.PM25,
                         "real_BLH": rB, "generated_BLH": fB, "real_WS": rW, "generated_WS": fW,
                         "real_DI": rB*rW, "generated_DI": fB*fW, "DI_shift": total,
                         "BLH_symmetric_contribution": from_B, "wind_symmetric_contribution": from_W})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = csv(ROOT/"data/supplied_data.csv")
    source["date"] = pd.to_datetime(source.date)
    source = physical(source.loc[source.date.le("2022-02-28")].reset_index(drop=True))
    inventories = js(RAW/"raw_probe_inventory_C.json")
    pairs, shifts, class_variance, context_noise, paired_summaries = [], [], [], [], []
    for fold in FOLDS:
        meta = js(OLD/f"fold_{fold}/fold_preprocessing.json")
        training = source.loc[source.date.le(meta["train_end"])].reset_index(drop=True)
        labels = csv(OLD/f"fold_{fold}/eligible_training_clusters.csv")
        eligible_ids = labels.endpoint_id.to_numpy(int)
        eligible = training.iloc[eligible_ids].copy().reset_index(drop=True)
        assert np.array_equal(eligible.date.dt.strftime("%Y-%m-%d"), labels.date)
        label = labels.cluster.to_numpy(int)
        quotas = np.array(js(OLD/f"fold_{fold}/quota_capped_inverse.json")["quotas"], dtype=int)
        counts = np.bincount(label, minlength=len(quotas))
        weighted_real = quotas[label]/counts[label]
        weighted_real /= weighted_real.sum()
        for seed in SEEDS:
            accepted = physical(csv(OLD/f"fold_{fold}/seed_{seed}/class_and_moments/final/synthetic.csv"), fake=True)
            inventory = next(x for x in inventories if x["fold"] == fold and x["seed"] == seed)
            raw = physical(csv(RAW/f"raw_samples/{fold}_seed{seed}_original_direction_baseline.csv"), fake=True)
            raw["context_id"] = np.array(inventory["endpoint_ids"], dtype=int)
            assert np.array_equal(raw.requested_cluster, inventory["requested_classes"])
            assert np.array_equal(training.iloc[raw.context_id].date.le(meta["train_end"]), np.ones(len(raw), dtype=bool))
            for kind, fake in (("accepted_quota", accepted), ("archived_raw_C", raw)):
                pair = paired_di(fake, training, fold, seed, kind)
                pairs.append(pair)
                for group, mask in (("all", np.ones(len(pair), dtype=bool)), ("real_context_gt75", pair.real_context_PM25.gt(75)),
                                    ("real_context_gt150", pair.real_context_PM25.gt(150)), ("generated_gt150", pair.generated_PM25.gt(150))):
                    s = pair.loc[mask]
                    absolute = np.abs(s.BLH_symmetric_contribution).mean()+np.abs(s.wind_symmetric_contribution).mean()
                    paired_summaries.append({"fold": fold, "seed": seed, "source_kind": kind, "group": group, "n": len(s),
                        "mean_DI_shift": s.DI_shift.mean(), "mean_BLH_contribution": s.BLH_symmetric_contribution.mean(),
                        "mean_wind_contribution": s.wind_symmetric_contribution.mean(),
                        "mean_abs_BLH_contribution": np.abs(s.BLH_symmetric_contribution).mean(),
                        "mean_abs_wind_contribution": np.abs(s.wind_symmetric_contribution).mean(),
                        "absolute_wind_share": np.abs(s.wind_symmetric_contribution).mean()/absolute if absolute else np.nan})
            # Separate quota allocation from context selection and generation.
            matching = training.iloc[accepted.context_id.to_numpy(int)]
            for field in FIELDS:
                natural = float(eligible[field].mean())
                quota_reference = float(weighted_real@eligible[field].to_numpy(float))
                context_mean = float(matching[field].mean())
                fake_mean = float(accepted[field].mean())
                components = [quota_reference-natural, context_mean-quota_reference, fake_mean-context_mean]
                assert abs(sum(components)-(fake_mean-natural)) < 1e-8
                shifts.append({"fold": fold, "seed": seed, "field": field, "real_natural_mean": natural,
                    "real_quota_reference_mean": quota_reference, "real_matched_context_mean": context_mean,
                    "generated_mean": fake_mean, "quota_allocation_shift": components[0],
                    "context_selection_shift": components[1], "conditional_generation_shift": components[2],
                    "total_shift_from_natural": fake_mean-natural})
            # Archived C has identical history/class per context but independent
            # latent noise. Repeat-context variation therefore isolates noise.
            for c, q in enumerate(quotas):
                if not q:continue
                r = eligible.loc[label == c]
                f = raw.loc[raw.requested_cluster.eq(c)]
                for field in ("PM25", "NO2", "DI"):
                    class_mean = f[field].mean()
                    between, within, repeated_noise_variance, repeated_rows = 0., 0., 0., 0
                    for context_id, same_context in f.groupby("context_id", sort=False):
                        n = len(same_context)
                        variance = float(same_context[field].var(ddof=0))
                        mean = float(same_context[field].mean())
                        within += n/len(f)*variance
                        between += n/len(f)*(mean-class_mean)**2
                        if n >= 2:
                            repeated_noise_variance += n*float(same_context[field].var(ddof=1))
                            repeated_rows += n
                        context_noise.append({"fold": fold, "seed": seed, "cluster": c, "field": field,
                            "context_id": int(context_id), "n_noise_draws": n, "mean": mean,
                            "population_noise_std": np.sqrt(variance),
                            "sample_noise_std": float(same_context[field].std(ddof=1)) if n >= 2 else np.nan,
                            "real_context_value": float(training[field].iloc[int(context_id)])})
                    raw_var = float(f[field].var(ddof=0))
                    assert np.isclose(raw_var, within+between, rtol=1e-8, atol=1e-8)
                    class_variance.append({"fold": fold, "seed": seed, "cluster": c, "field": field, "quota": int(q),
                        "n_real": len(r), "n_raw": len(f), "n_unique_contexts": f.context_id.nunique(),
                        "raw_variance": raw_var, "real_variance": float(r[field].var(ddof=0)),
                        "within_context_noise_variance_empirical": within, "between_context_mean_variance": between,
                        "noise_fraction_empirical": within/raw_var if raw_var > 0 else np.nan,
                        "repeat_context_row_fraction": repeated_rows/len(f),
                        "repeat_context_noise_variance_unbiased": repeated_noise_variance/repeated_rows if repeated_rows else np.nan})
    decomposition = pd.DataFrame(paired_summaries)
    save("DI_paired_context_rows.csv", pd.concat(pairs, ignore_index=True))
    save("DI_paired_context_summary.csv", decomposition)
    save("natural_quota_context_generation_shift.csv", pd.DataFrame(shifts))
    variance = pd.DataFrame(class_variance)
    save("raw_C_class_variance_decomposition.csv", variance)
    save("raw_C_same_context_noise.csv", pd.DataFrame(context_noise))
    aggregate_rows = []
    for (fold, seed, field), part in variance.groupby(["fold", "seed", "field"]):
        p = part.quota.to_numpy(float)/part.quota.sum()
        real_var = p@part.real_variance
        raw_var = p@part.raw_variance
        empirical_noise = p@part.within_context_noise_variance_empirical
        between = p@part.between_context_mean_variance
        aggregate_rows.append({"fold": fold, "seed": seed, "field": field,
            "real_quota_within_class_sd_RMS": np.sqrt(real_var), "raw_within_class_sd_RMS": np.sqrt(raw_var),
            "raw_vs_real_within_sd_ratio": np.sqrt(raw_var/real_var) if real_var else np.nan,
            "noise_sd_RMS_empirical": np.sqrt(empirical_noise), "between_context_mean_sd_RMS": np.sqrt(between),
            "empirical_noise_share_of_raw_variance": empirical_noise/raw_var if raw_var else np.nan,
            "repeat_context_noise_sd_RMS_unbiased": np.sqrt(p@part.repeat_context_noise_variance_unbiased),
            "quota_weighted_repeat_context_row_fraction": p@part.repeat_context_row_fraction})
    aggregate = pd.DataFrame(aggregate_rows)
    save("quota_weighted_noise_class_summary.csv", aggregate)
    high = decomposition.loc[decomposition.source_kind.eq("accepted_quota") & decomposition.group.eq("real_context_gt150")]
    high_grouped = high.groupby("fold", as_index=False).agg(n_mean=("n", "mean"), DI_shift=("mean_DI_shift", "mean"),
        BLH_contribution=("mean_BLH_contribution", "mean"), wind_contribution=("mean_wind_contribution", "mean"),
        absolute_wind_share=("absolute_wind_share", "mean"))
    noise_grouped = aggregate.groupby(["fold", "field"], as_index=False).agg(
        raw_vs_real_within_sd_ratio=("raw_vs_real_within_sd_ratio", "mean"),
        empirical_noise_share=("empirical_noise_share_of_raw_variance", "mean"),
        repeat_context_noise_sd_RMS=("repeat_context_noise_sd_RMS_unbiased", "mean"),
        between_context_mean_sd_RMS=("between_context_mean_sd_RMS", "mean"))
    text = ["同一真实训练context的高值组（真实端点PM₂.₅>150），三个种子均值：", "", high_grouped.round(3).to_markdown(index=False), "",
            "DI差精确拆分为½(WS生成＋WS真实)×ΔBLH和½(BLH生成＋BLH真实)×ΔWS。这是乘积的对称代数分解，不是大气因果推断。absolute_wind_share使用逐行绝对贡献之和的比例，反映波动幅度；它不是风速对平均净位移的贡献比例，逐行正负抵消会使两者不同。", "",
            "已有未拒绝raw C探针的类内分布及固定context噪声：", "", noise_grouped.round(3).to_markdown(index=False), "",
            "raw C为每个AP类128次固定训练历史/噪声抽样。相同context的重复行只改变噪声，可以区分噪声波动与历史之间的输出均值变化；单次context不能估计噪声，经验方差份额偏低，另给重复context无偏方差估计。raw C不是最终配额接受集，不能将其数值当成最终扩充样本数量或质量。", "",
            "自然总体到配额总体的差、所选context到配额参考的差、生成对配对context的差，单独保存在natural_quota_context_generation_shift.csv，避免把逆频率配额变化归因于时序漂移。", "",
            "建议用按真实历史划组的条件均值和Δ/历史协方差匹配来恢复时间关系，避免再堆逐点重构；逐点Δ重构抵消共同历史后等价于终点重构，可能进一步压缩噪声与类内宽度。以λ=0同样warm-start对照区分继续训练收益，λ=.1/1匹配时间关系时，同时记录原物化门槛、配额、类内宽度、同context噪声和高值条件DI位移。若噪声塌缩，不能仅增加匹配权重；保留类内矩约束与噪声多样性审计。", "",
            "只分析外层真实训练前缀、旧accepted和旧raw C；未拟合、未运行新的生成器推理、未读取验证预测或旧测试时段。"]
    (OUT/"时序与噪声诊断.md").write_text("\n".join(text), encoding="utf-8")
    assert all(sha(p) == h for p, h in HASHES.items())
    (OUT/"temporal_prefix_diagnostic_audit.json").write_text(json.dumps({"status": "passed", "sources_sha256": HASHES,
        "source_files_unchanged": True, "training_prefix_only": True, "no_fits": True, "no_new_inference": True,
        "no_validation_prediction_reads": True, "no_old_test_analysis": True,
        "DI_symmetric_product_decomposition_verified": True, "raw_variance_within_between_identity_verified": True,
        "quota_shift_separate_from_context_generation_shift": True}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "passed", "output": str(OUT), "high_DI_decomposition": high_grouped.to_dict("records")}, ensure_ascii=False))


if __name__ == "__main__":main()
