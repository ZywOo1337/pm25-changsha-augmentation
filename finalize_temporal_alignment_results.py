"""Package two completed, independently verified GAN optimization rounds.

No fitting, no new validation selection, and no test scoring occur here.
"""
from pathlib import Path
import importlib.metadata
import platform
import zipfile
import numpy as np
import pandas as pd
import run_temporal_alignment_factorial as run

first = run.first
OUT = run.OUT
DELIVERY = OUT / 'delivery'
REPORT = OUT / 'report'


def accepted_context_bias():
    """Audit saved accepted endpoints on their matched TRAINING contexts."""
    rows = []
    for fold in first.prev.FOLDS:
        data = first.load_training_prefix(first.prev.FOLDS[fold][0])
        for seed in first.prev.SEEDS:
            base = OUT / f'fold_{fold}' / f'seed_{seed}'
            for arm in ['parent_epoch100', 'continuation_control'] + run.VARIANTS:
                fake = pd.read_csv(base / arm / 'synthetic.csv', float_precision='round_trip')
                fake[first.joint.FULL_NAMES] = fake[first.joint.FULL_NAMES].astype(np.float32)
                ids = fake.context_id.to_numpy(int)
                assert (ids >= 1).all() and (ids < len(data)).all()
                real = data.iloc[ids].reset_index(drop=True)
                previous = data.iloc[ids - 1].reset_index(drop=True)
                qualification = first.prev.read_json(base / arm / 'quality.json')['passed']
                masks = {
                    'all': np.ones(len(fake), bool),
                    'generated_pm_gt75': fake.PM25.to_numpy() > 75,
                    'real_endpoint_pm_gt75': real.PM25.to_numpy() > 75,
                    'previous_pm_gt75': previous.PM25.to_numpy() > 75,
                }
                for group, mask in masks.items():
                    for variable in ['PM25', 'DI', 'BLH', 'WS', 'NO2', 'RI_proxy']:
                        f = fake.loc[mask, variable].to_numpy(float)
                        r = real.loc[mask, variable].to_numpy(float)
                        error = f - r
                        rows.append(dict(fold=fold, seed=seed, arm=arm, group=group,
                            variable=variable, n=int(mask.sum()),
                            unique_contexts=int(np.unique(ids[mask]).size),
                            mean_paired_difference=float(error.mean()) if len(error) else None,
                            paired_rmse=float(np.sqrt(np.mean(error * error))) if len(error) else None,
                            fake_std=float(f.std(ddof=0)) if len(f) else None,
                            matched_real_std=float(r.std(ddof=0)) if len(r) else None,
                            std_ratio=float(f.std(ddof=0) / r.std(ddof=0))
                                if len(r) and r.std(ddof=0) > 1e-12 else None,
                            original_gate_passed=qualification))
    table = pd.DataFrame(rows)
    assert len(table) == 1296
    table.to_csv(DELIVERY / 'accepted_context_bias.csv', index=False)
    qualified = table[table.original_gate_passed]
    summary = qualified.groupby(['fold', 'arm', 'group', 'variable'], sort=False).agg(
        qualified_seed_count=('seed', 'nunique'),
        mean_paired_difference=('mean_paired_difference', 'mean'),
        paired_rmse=('paired_rmse', 'mean'), std_ratio=('std_ratio', 'mean')).reset_index()
    summary['planned_seed_count'] = 3
    summary.to_csv(DELIVERY / 'accepted_context_bias_qualified_seed_mean.csv', index=False)
    first.prev.dump(DELIVERY / 'accepted_context_bias_scope.json', dict(
        rows=len(table), scope='saved generated endpoints paired to real TRAINING endpoints',
        failed_original_gate_sets_preserved_in_raw_table=True,
        qualified_summary_excludes_failed_sets=True,
        high_group_is_diagnostic_only=True, selection_unchanged=True,
        no_validation_or_test_targets_loaded=True, no_new_fits=True,
        distinct_from_common_pre_rejection_A_B_census=True))


def candidate_index():
    selected = first.prev.read_json(OUT / 'generator_selection_frozen.json')['decisions']
    candidates = []
    for row in selected:
        fold, seed, arm = (row[k] for k in ['fold', 'seed', 'selected'])
        base = OUT / f'fold_{fold}' / f'seed_{seed}'
        assert first.prev.read_json(base / arm / 'quality.json')['passed']
        checkpoint = run.checkpoint_path(fold, seed, arm)
        predictors = []
        for name in first.PREDICTORS:
            folder = base / 'predictors' / 'training_selected' / 'weight_0.25' / name
            predictors.append(dict(name=name,
                model=str(folder / 'predictor.joblib'),
                model_sha256=first.prev.sha(folder / 'predictor.joblib'),
                predictions=str(folder / 'predictions.csv'),
                predictions_sha256=first.prev.sha(folder / 'predictions.csv')))
        candidates.append(dict(fold=fold, seed=seed, arm=arm,
            checkpoint=str(checkpoint), checkpoint_sha256=first.prev.sha(checkpoint),
            original_generator_gate_passed=True, synthetic=str(base / arm / 'synthetic.csv'),
            predictors=predictors))
    assert len(candidates) == 9
    first.prev.dump(OUT / 'research_candidate_index.json', dict(
        status='research_candidate_only', previous_incumbents_replaced=False,
        A_only_selection=True, B_never_selects=True, outer_validation_never_selects=True,
        primary_predictor='history26_guarded', secondary_predictor='process38_level_unit',
        synthetic_weight=.25, information='same-day environment + observed history through t-1',
        not_a_new_blind_test=True, candidates=candidates))


def combined_report():
    primary = pd.read_csv(REPORT / 'primary_history26_weight0p25.csv')
    changes = pd.read_csv(REPORT / 'primary_matched_control_changes.csv').set_index('fold')
    labels = {'main': '主验证期（2022.03—2023.08）',
              'historical_2020': '2020.03—2021.02',
              'historical_2021': '2021.03—2022.02'}
    text = '''本次完成两轮实验：54次GAN权重续接训练、426次新增回归拟合，未重新训练门控。所有GAN从原100轮权重出发，每组额外20轮并新建Adam；原非负、物理恒等式、类别、DI/RI方向及训练峰值门槛均保留。

第一轮加入前日浓度分组下的变化量均值、协方差与历史关联约束，对比同样增加20轮的零系数对照。训练生成探针的时序矩偏差明显下降，但三个验证期PM₂.₅>75 μg/m³日期的RMSE均未改善。

第二轮固定约束系数1，交叉比较DI原尺度/对数尺度与前日三组/污染升降四组。主对照预先固定为“原尺度DI＋转变分组”，回归仍用冻结的history26方案，合成样本权重0.25。每格为三个种子的RMSE均值；变化率先按相同种子配对计算再平均。

| 验证期 | 同轮数零系数对照 | 原DI＋转变组 | 高浓度RMSE变化 |
|:--|--:|--:|--:|
'''
    for fold in first.prev.FOLDS:
        subset = primary[primary.fold.eq(fold)].set_index('arm')
        control = subset.loc['continuation_control', 'rmse_pollution_mean']
        candidate = subset.loc['raw_transition', 'rmse_pollution_mean']
        change = changes.loc[fold, 'rmse_pollution_change_pct_mean']
        text += f'| {labels[fold]} | {control:.2f} | {candidate:.2f} | {change:+.2f}% |\n'
    text += '''
RMSE单位为μg/m³。结果只有主验证期小幅改善，另两个验证期变差，尚无稳定预测收益，原主方案保留。

2023-01-10观测峰值231.2 μg/m³，固定seed42：原100轮生成器对应预测132.89，零系数对照131.75，原DI＋转变组133.54；训练探针A选定的分支为124.27。高值低估仍明显，不能据这一天重选分支。

共同原尺度生成探针B的矩偏差下降约48%—56%，但这不等于预测误差下降。该探针使用参与GAN训练的历史和独立固定噪声，不是未见时间样本；其高值DI组均值偏差也不等于最终接受样本逐日偏差。最终接受样本另做同训练context配对诊断。

第二轮有1个生成分支未通过原RI方向资格，对应4个预测槽保留缺测。共288个槽、284组有效预测，四格交互只使用四臂均合格的相同种子。没有降低门槛、补0或以真实行替换失败样本。

两轮模型重载、指标复算、初始状态、物化资格和训练内选择均通过独立核验；首轮911个已有文件保持不变。数据表、600dpi PNG和SVG、训练日志、协议、代码快照及9套训练内选定研究候选随包保存，候选未替换旧模型。

目前证据支持：生成端的低阶矩改善尚不能稳定传递到预测端。后续应先定位极值在训练条件空间中的支持度，以及回归器和门控对高值输出的压缩，再决定修改生成器或预测器。现有DI/RI约束属于统计物化先验，RI仍为NO₂＋MDA8代理，不是完整化学动力学。

这里使用当日气象与前日及更早实测历史进行滚动估计，验证期已反复探索，不能作为新的独立测试结果。>150 μg/m³的日期三组仅3、2、7天。
'''
    components_path = DELIVERY / 'peak_seed42_prediction_components.csv'
    if components_path.exists():
        components = pd.read_csv(components_path).set_index('arm').loc['raw_transition']
        text += (f'\n补充无拟合组件诊断：同一天同seed，原DI＋转变组门控概率'
            f'{components.gate_probability:.3f}，普通回归分支{components.ordinary_regressor:.2f}，'
            f'高值加权分支{components.high_weight_regressor:.2f}，混合后{components.predicted:.2f} μg/m³。'
            f'门控相对高值分支只降低{components.high_weight_regressor-components.predicted:.2f} μg/m³；'
            '这一例的主要缺口已存在于高值回归分支。所有高值日期的组件输出另存CSV，'
            '71个保存模型重新推理与原预测完全一致，未拟合或重选。这支持优先检验高值分支训练目标，'
            '但不能由单日分解断言所有极值的唯一成因。\n')
    (DELIVERY / '两轮优化汇总.md').write_text(text, encoding='utf-8')
    (DELIVERY / '文件说明.md').write_text('''先阅读“两轮优化汇总.md”；“第二轮结果与图”包含完整结果、成对/交互CSV和3张图。“第一轮结果包”保留上一轮完整包，作为同轮数对照和原尺度实验的来源。

“保留研究候选”仅按冻结训练探针A选定，未依据外层误差改选；不表示比旧主方案更好。复用log_prev模型的元数据source_generator为temporal_1，两者是同一来源。

“训练时实际代码快照”是修复字典键名后的正式运行版本；“初始草稿快照”保留训练开始前的错误版本。implementation_repair_before_training.json记录此修复发生于任何新增GAN训练之前。使用实际快照复现，勿把草稿作为运行代码。

predictor.joblib需要随包脚本在Python模块路径中；GAN checkpoint保留G/D/map及原目标缓冲。全部生成模型和284套预测模型仍保存在原工作目录，本包只额外携带9套A选定生成器及18套权重0.25预测器。原始数据路径及SHA、协议、审计和依赖版本均随包提供。
''', encoding='utf-8')
    versions = {}
    for package_name in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'torch', 'joblib', 'threadpoolctl']:
        versions[package_name] = importlib.metadata.version(package_name)
    first.prev.dump(DELIVERY / 'environment_versions.json', dict(
        python=platform.python_version(), packages=versions,
        canonical_feature_arithmetic='runner pandas rolling path',
        existing_independent_audits_passed=True))


def package():
    assert first.prev.read_json(OUT / 'experiment_complete.json')['completed']
    assert first.prev.read_json(OUT / 'integrity_audit.json')['verified']
    assert first.prev.read_json(OUT / 'diagnostics' / 'independent_generator_selection_audit.json')['verified']
    assert first.prev.read_json(REPORT / 'report_integrity_audit.json')['status'] == 'passed'
    top = Path('时序物化约束交叉优化_20261014')
    files = {}

    def add_tree(folder, label):
        for path in folder.rglob('*'):
            if path.is_file() and path.name != 'archive_integrity.json':
                files[str(top / label / path.relative_to(folder))] = path

    for folder, label in [(DELIVERY, '汇总与接受集诊断'), (REPORT, '第二轮结果与图'),
            (OUT / 'diagnostics', '独立核验'), (OUT / 'code_snapshot_train', '训练时实际代码快照'),
            (OUT / 'code_snapshot', '初始草稿快照')]:
        add_tree(folder, label)
    for path in OUT.iterdir():
        if path.is_file() and path.suffix in ['.csv', '.json', '.md'] and path.name != 'delivery_manifest.json':
            files[str(top / '数据与协议' / path.name)] = path
    for fold in first.prev.FOLDS:
        folder = OUT / f'fold_{fold}'
        for path in folder.glob('*.json'):
            files[str(top / '训练诊断' / fold / path.name)] = path
        for seed in first.prev.SEEDS:
            for arm in ['parent_epoch100', 'continuation_control'] + run.VARIANTS:
                for path in (folder / f'seed_{seed}' / arm).glob('*'):
                    if path.is_file() and path.suffix in ['.csv', '.json']:
                        files[str(top / '训练诊断' / fold / f'seed_{seed}' / arm / path.name)] = path
    source_names = ['run_temporal_alignment_factorial.py', 'conditional_temporal_losses.py',
        'temporal_alignment_training.py', 'report_temporal_alignment_factorial.py',
        'verify_temporal_alignment_factorial.py', 'finalize_temporal_alignment_results.py',
        'diagnose_temporal_prediction_components.py',
        'run_temporal_consistency_gan.py', 'temporal_consistency_training.py', 'temporal_consistency_losses.py',
        'run_high_concentration_optimization.py', 'run_peak_process_optimization.py',
        'high_concentration_models.py', 'peak_process_models.py', 'full_environment_gan.py',
        'class_consistency_losses.py', 'gan_checkpoint_control.py', 'run_experiment.py']
    source_names += [p.name for p in first.ROOT.glob('*alignment*audit*.py')]
    for name in source_names:
        path = first.ROOT / name
        assert path.exists(), path
        files[str(top / '脚本' / name)] = path
    for candidate in first.prev.read_json(OUT / 'research_candidate_index.json')['candidates']:
        folder = top / '保留研究候选' / candidate['fold'] / f'seed_{candidate["seed"]}'
        files[str(folder / 'generator.pt')] = Path(candidate['checkpoint'])
        files[str(folder / 'synthetic.csv')] = Path(candidate['synthetic'])
        for predictor in candidate['predictors']:
            for key, name in [('model', 'predictor.joblib'), ('predictions', 'predictions.csv')]:
                files[str(folder / predictor['name'] / name)] = Path(predictor[key])
    first_zip = first.ROOT.parent / '时序约束GAN优化结果_20261014.zip'
    assert first_zip.exists()
    files[str(top / '第一轮结果包' / first_zip.name)] = first_zip
    files = {name.replace('\\', '/'): path for name, path in files.items()}
    manifest = dict(status='verified', combined_new_GAN_weight_warm_starts=54,
        combined_new_regressor_fits=426, new_gate_fits=0,
        second_round_prediction_slots=288, second_round_available_predictions=284,
        previous_incumbents_replaced=False, first_round_archive_unchanged=True,
        A_selects=True, B_selects=False, no_new_blind_test=True,
        figures_root_visually_reviewed=[p.name for p in (REPORT / 'figures').glob('*.png')],
        sha256={name: first.prev.sha(path) for name, path in files.items()})
    first.prev.dump(OUT / 'delivery_manifest.json', manifest)
    files[str(top / '数据与协议' / 'delivery_manifest.json').replace('\\', '/')] = OUT / 'delivery_manifest.json'
    archive = first.ROOT.parent / '时序物化约束交叉优化_20261014.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for name, path in sorted(files.items()):
            z.write(path, arcname=name)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for name, expected in manifest['sha256'].items():
            import hashlib
            assert hashlib.sha256(z.read(name)).hexdigest() == expected, name
    first.prev.dump(DELIVERY / 'archive_integrity.json', dict(
        verified=True, archive=str(archive), sha256=first.prev.sha(archive),
        files=len(files), all_manifest_hashes_verified=True, crc_test_passed=True))
    print(archive, flush=True)


if __name__ == '__main__':
    DELIVERY.mkdir(exist_ok=True)
    accepted_context_bias()
    candidate_index()
    combined_report()
    package()
