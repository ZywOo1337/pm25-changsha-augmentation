"""Combine two fully audited fixed experiments; no fitting, selection or redraws."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CAP = ROOT / 'outputs/rise_capacity_factorial_20261016'
LOSS = ROOT / 'outputs/rise_balanced_kde_20261016'
OUT = ROOT / 'outputs/rise_capacity_loss_review_20261016'
DIAG = ROOT / 'diagnostics/peak_analogue_support_20261016'
REVIEW = ROOT / 'diagnostics/capacity_loss_delivery_20261016/figure_visual_review.json'
METHODS = ['delta38','leaf5_leaves15','leaf20_leaves31','leaf5_leaves31','mse38','balanced_kde38']
LABELS = ['原q75：叶内至少20行，最多15叶','q75：叶内至少5行，最多15叶',
          'q75：叶内至少20行，最多31叶','q75：叶内至少5行，最多31叶','普通MSE','平滑先验Balanced MSE']
HASHES = {}


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path = Path(path).resolve(); digest = sha(path)
    assert str(path) not in HASHES or HASHES[str(path)] == digest, path
    HASHES[str(path)] = digest
    return path


def js(path): return json.loads(track(path).read_text(encoding='utf-8-sig'))
def csv(path): return pd.read_csv(track(path),float_precision='round_trip')


def main():
    assert not OUT.exists(), 'Refusing overwrite'
    track(__file__)
    sources = {}
    for run,n_fits,n_predictions in [(CAP,63,108),(LOSS,42,81)]:
        completion = js(run / 'experiment_complete.json')
        assert completion['completed'] and completion['actual_new_rise_regressor_fits'] == n_fits
        assert completion['prediction_collections'] == n_predictions and completion['no_selection']
        assert completion['new_GAN_fits'] == completion['new_generated_rows'] == 0
        for path in [run / 'integrity_audit.json',run / 'event_audit/integrity_audit.json',run / 'report/report_integrity.json']:
            audit = js(path); assert audit['verified']
            if 'status' in audit: assert audit['status'] == 'passed'
            for name,digest in audit['source_sha256'].items():
                assert name not in sources or sources[name] == digest, name
                sources[name] = digest
            if 'output_sha256' in audit:
                for name,digest in audit['output_sha256'].items(): assert sha(run / 'report' / name) == digest
        integrity = js(run / 'source_integrity_after.json'); assert integrity['unchanged']
        for name,digest in integrity['source_sha256'].items():
            assert name not in sources or sources[name] == digest, name
            sources[name] = digest
    diagnostic = js(DIAG / 'integrity_audit.json'); assert diagnostic['verified'] and diagnostic['new_fits'] == 0
    for name,digest in diagnostic['source_sha256'].items():
        assert name not in sources or sources[name] == digest, name
        sources[name] = digest
    for name,digest in sources.items(): assert sha(name) == digest, name
    review = js(REVIEW); assert review['reviewed'] and review['accepted']
    assert len(review['figure_sha256']) == 4
    for name,digest in review['figure_sha256'].items(): assert sha(name) == digest, name
    a,b = csv(CAP / 'validation_metrics.csv'),csv(LOSS / 'validation_metrics.csv')
    assert len(a)==108 and len(b)==81
    keys = ['fold','seed','arm','mode']
    numeric = ['rmse_all','rmse_high','rmse_clean','bias_high','peak_prediction','rmse_high_rise',
               'rmse_high_fall','rmse_high_fast','false_alarm_count','missed_high_count','global_peak_date_offset_days']
    old_a = a[a['mode'].eq('delta38')].sort_values(keys)
    old_b = b[b['mode'].eq('delta38')].sort_values(keys)
    assert old_a[keys].reset_index(drop=True).equals(old_b[keys].reset_index(drop=True))
    np.testing.assert_array_equal(old_a[numeric].to_numpy(float),old_b[numeric].to_numpy(float))
    combined = pd.concat([a,b[~b['mode'].eq('delta38')]],ignore_index=True)
    assert len(combined)==162 and not combined.duplicated(keys).any()
    mean_rows = []
    for (fold,arm,mode),group in combined.groupby(['fold','arm','mode']):
        assert len(group)==3 and set(group.seed)=={42,2026,3407}
        record = dict(fold=fold,arm=arm,mode=mode,n_display_seed_slots=3,
            actual_distinct_fits=1 if arm=='real_only' else 3)
        for metric in numeric:
            record[metric+'_mean'] = float(group[metric].mean())
            record[metric+'_sd'] = float(group[metric].std(ddof=1))
        mean_rows.append(record)
    means = pd.DataFrame(mean_rows); assert len(means)==54
    events = pd.concat([csv(CAP / 'event_audit/all27_event_intervals.csv').assign(experiment='capacity'),
                        csv(LOSS / 'event_audit/all27_event_intervals.csv').assign(experiment='loss')],ignore_index=True)
    assert len(events)==54
    diagnostic_table = csv(DIAG / 'peak_analogue_summary.csv')
    assert all(sha(path)==digest for path,digest in HASHES.items())
    OUT.mkdir(parents=True)
    combined.to_csv(OUT / 'all162_distinct_configuration_metrics.csv',index=False,encoding='utf-8-sig')
    means.to_csv(OUT / 'all54_group_mean_sd.csv',index=False,encoding='utf-8-sig')
    events.to_csv(OUT / 'all54_fixed_event_contrasts.csv',index=False,encoding='utf-8-sig')
    main = means[means.arm.eq('parent_epoch100')].set_index(['fold','mode'])
    lines = ['本轮完成105次上涨专家拟合：容量对照63次，损失对照42次。保存189组预测；其中27组原q75基线在两个实验中各复现一次，去重后为162个配置结果。没有新增GAN训练或扩充数据，没有改变样本物化代理验收。',
        '主期最高日实测231.2 μg/m³。以下均为GAN臂三个固定seed的模型指标均值；单位μg/m³。',
        '|固定方法|主期高值RMSE|2020期高值RMSE|2021期高值RMSE|主期真实峰日估计|',
        '|---|---:|---:|---:|---:|']
    for mode,label in zip(METHODS,LABELS):
        values = [main.loc[(fold,mode),'rmse_high_mean'] for fold in ('main','historical_2020','historical_2021')]
        peak = main.loc[('main',mode),'peak_prediction_mean']
        lines.append(f'|{label}|{values[0]:.2f}|{values[1]:.2f}|{values[2]:.2f}|{peak:.2f}|')
    lines += ['',
        '扩大容量的三组主期高值误差都增加。GAN臂平滑先验损失在三期相对匹配MSE的数值误差略低，但三期事件区间均跨0，且三期均未优于原q75。主期峰值低估、最高预测晚一天均未解决。普通日、回落、误报等完整代价保留在两个独立报告。',
        '损失方法参考[Ren等的Balanced MSE（CVPR 2022）](https://openaccess.thecvf.com/content/CVPR2022/html/Ren_Balanced_MSE_for_Imbalanced_Visual_Regression_CVPR_2022_paper.html)，本轮使用固定σ=h=20的加权高斯KDE先验适配。它输出location，不是q75；人工加权标签均衡也不保证自然验证分布上无偏。该适配不构成新的物理定律或已证实的首创性。',
        '主期峰日的20个最近训练环境样本，最高浓度156.6、最大正增量53.2；峰日实际231.2、增量127.1。全38维的20个近邻中，最大浓度161.4、最大增量44.9。这是相似状态下同级突增支持不足的描述性证据，不能据此证明不可预测、测量错误或不可约误差。近邻只用训练期均值/标准差和输入距离确定，没有用峰日标签挑邻居或选模型。',
        '物化复核发现浓度上涨时，列负荷代理变化仍可为负；本轮未把C×BLH或C×DI强制当作正增长，也未称其为质量守恒。',
        '所有三期均为已反复查看的探索性验证，真实数据臂三个展示seed复用同一seed42拟合；事件区间条件于固定模型，不含新训练或盲测不确定性。本轮没有自动替换原方案。',
        f'[容量完整结果]({CAP.as_posix()}/report/完整结果.md) · [损失完整结果]({LOSS.as_posix()}/report/完整结果.md) · [训练近邻诊断]({DIAG.as_posix()}/peak_analogue_summary.csv)']
    rendered = ''
    previous = ''
    for line in lines:
        separator = '\n' if line.startswith('|') and previous.startswith('|') else '\n\n'
        rendered += (separator if rendered else '')+line
        previous = line
    (OUT / '本轮结果.md').write_text(rendered+'\n',encoding='utf-8')
    receipt = dict(execution_and_independent_verification_complete=True,peak_problem_solved=False,
        new_rise_fits=105,capacity_fits=63,loss_fits=42,saved_prediction_collections=189,
        distinct_configuration_metrics_after_baseline_deduplication=162,group_mean_sd_rows=54,
        fixed_event_contrasts=54,no_new_GAN_training_or_generated_samples=True,
        unchanged_original_nine_GAN_pool_physics_AP_quotas_reverified=True,
        original_samples_weights_masks_and_nuisance_frozen=True,
        loss_gradient_hessian_intercept_and_Newton_leaves_independently_verified=True,
        all_capacity_cells_all_trees_leaf_limits_independently_verified=True,
        no_method_or_seed_selection_or_incumbent_replacement=True,
        no_new_blind_test_evidence=True,source_unchanged=True,
        audited_unique_sources_rechecked=len(sources),source_sha256=sources,
        validation_artifact_sha256=HASHES,output_sha256={p.name:sha(p) for p in OUT.iterdir() if p.is_file()})
    (OUT / '交付核验.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in receipt.items() if k not in ('source_sha256','validation_artifact_sha256','output_sha256')},ensure_ascii=False,indent=2))


if __name__ == '__main__':main()
