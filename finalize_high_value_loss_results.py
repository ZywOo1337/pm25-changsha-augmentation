"""Deliver verified loss experiments without overwriting an incumbent."""
from pathlib import Path
import ast
import importlib.metadata
import zipfile
import hashlib
import json
import run_asymmetric_tail_optimization as asymmetric

q=asymmetric.q
ROOT=q.ROOT
DELIVERY=asymmetric.OUT/'delivery'


def candidate_index():
    frozen=q.prev.read_json(asymmetric.OUT/'inner_selection_frozen.json')
    candidates=[]
    for fold in q.prev.FOLDS:
        objective=frozen['decisions'][fold]['selected_objective']
        for seed in q.prev.SEEDS:
            folder=asymmetric.OUT/f'fold_{fold}'/f'seed_{seed}'/'parent_epoch100'/objective
            candidates.append(dict(fold=fold,seed=seed,augmentation='original qualified parent_epoch100',
                objective=objective,model=str(folder/'predictor.joblib'),
                model_sha256=q.prev.sha(folder/'predictor.joblib'),predictions=str(folder/'predictions.csv'),
                predictions_sha256=q.prev.sha(folder/'predictions.csv')))
    q.prev.dump(asymmetric.OUT/'research_candidate_index.json',dict(
        status='research_pipeline_candidate_only',old_incumbents_replaced=False,
        selection_uses_only_frozen_chronological_real_inner_results=True,
        fixed_primary_augmentation='parent_epoch100',secondary_GAN='raw_transition ablation only',
        q75_not_selected_by_outer_comparison=True,candidates=candidates))


def package():
    DELIVERY.mkdir(exist_ok=True)
    candidate_index()
    q_complete=q.prev.read_json(q.OUT/'experiment_complete.json')
    as_complete=q.prev.read_json(asymmetric.OUT/'experiment_complete.json')
    assert q_complete['new_inner_regressor_fits']+q_complete['new_outer_quantile_regressor_fits']==42
    assert as_complete['new_inner_regressor_fits']+as_complete['new_outer_regressor_fits']==34
    assert q_complete['new_inner_real_only_gate_fits']==3 and as_complete['new_inner_gate_fits']==0
    assert q_complete['prediction_rows']+as_complete['prediction_rows']==216
    assert q_complete['bin_rows']+as_complete['bin_rows']==1080
    (DELIVERY/'文件说明.md').write_text('''先看“固定低估平方惩罚/report/两轮综合简短汇报.md”。两轮都是预先固定目标的对照实验：q75高值分支、低估/高估平方惩罚3:1。旧基础分支、门控、history26、真实权重和合成权重0.25保持。

两种改动都没有通过每个内层年度须同时满足的采用门槛，training_selected因此仍为原平方损失；独立图中的新目标是固定消融，不表示已经替换正式模型。新改动属于交底书回归步骤的扩展，GAN与原物化资格保留；收益不能记为新增GAN约束的因果效果。

真实数据新增回归拟合76次、内层真实前缀门控3次、外层门控0次、GAN0次。实现验证用的人工数据smoke另记：1次成功、1次在建树前停止的接口尝试，不混入真实实验拟合数。

未增强真实数据的三个显示seed复用同一实际seed42模型，每折每目标只有1个独立拟合，不能当成3份独立样本。其他数据臂三seed变化反映生成随机性。高浓度分箱按实测值仅用于诊断，不进入推理路由，散点未做移动或筛选。

保存的9套研究候选对应预冻结内层流程及固定原GAN，未覆盖旧主方案；全部实验模型仍在工作目录。重载joblib需随包high_concentration_models.py、asymmetric_tail_models.py及其依赖在模块路径中，并使用记录的scikit-learn版本。不对称损失使用本机1.7.2 BaseLoss接口，库本身未修改。

当前利用当日环境变量和前日及更早实测历史估计当日PM₂.₅，验证期已多次探索，未对旧测试期重新评分。
''',encoding='utf-8')
    q.prev.dump(DELIVERY/'environment_versions.json',dict(
        packages={name:importlib.metadata.version(name) for name in ['numpy','pandas','scipy','scikit-learn','joblib','threadpoolctl']},
        scientific_figures='PNG/SVG 600dpi; no PDF',old_incumbents_replaced=False))
    q.prev.dump(DELIVERY/'visual_review.json',dict(passed=True,
        root_reviewed_asymmetric_comparison_figures=['Fig01_三目标高值收益及普通日成本.png',
            'Fig02_三目标主验证期浓度段.png','Fig03_三目标固定种子共同轴散点.png'],
        root_reviewed_q75_figure='Fig03_固定种子真实散点及误差分布.png',
        all_six_figures_reviewed_by_report_author=True,
        scatter_same_seed_same_days_equal_axes=True,no_point_locations_manually_changed=True))
    files={}
    top=Path('高浓度回归目标优化_20261014')
    for folder,label in [(q.OUT,'固定分位损失'),(asymmetric.OUT,'固定低估平方惩罚')]:
        assert q.prev.read_json(folder/'experiment_complete.json')['completed']
        assert q.prev.read_json(folder/'integrity_audit.json')['verified']
        assert q.prev.read_json(folder/'report/report_integrity_audit.json')['status']=='passed'
        for path in folder.rglob('*'):
            if not path.is_file() or path.suffix not in ['.csv','.json','.md','.png','.svg','.py']:
                continue
            if path.name in ['delivery_manifest.json','archive_integrity.json']:
                continue
            files[str(top/label/path.relative_to(folder)).replace('\\','/')]=path
    for name in ['run_quantile_tail_optimization.py','quantile_tail_models.py',
        'run_asymmetric_tail_optimization.py','asymmetric_tail_models.py',
        'high_concentration_models.py','run_high_concentration_optimization.py',
        'run_temporal_consistency_gan.py','run_temporal_alignment_factorial.py',
        'run_peak_process_optimization.py','peak_process_models.py','full_environment_gan.py',
        'run_experiment.py','gan_checkpoint_control.py','class_consistency_losses.py',
        'finalize_high_value_loss_results.py']:
        path=ROOT/name
        assert path.exists(),path
        files[str(top/'复现脚本'/name).replace('\\','/')]=path
    for pattern in ['audit*tail*optimization.py','report*tail*optimization.py','verify*asymmetric*.py']:
        for path in ROOT.glob(pattern):
            files[str(top/'复现脚本'/path.name).replace('\\','/')]=path
    queue=[path for path in files.values() if path.suffix=='.py' and path.parent==ROOT]
    seen=set()
    while queue:
        source=queue.pop()
        if source in seen:continue
        seen.add(source)
        tree=ast.parse(source.read_text(encoding='utf-8-sig'))
        for node in ast.walk(tree):
            names=[]
            if isinstance(node,ast.Import):names=[item.name for item in node.names]
            elif isinstance(node,ast.ImportFrom) and node.module:names=[node.module]
            for module in names:
                dependency=ROOT/(module.split('.')[0]+'.py')
                if dependency.exists():
                    files[str(top/'复现脚本'/dependency.name).replace('\\','/')]=dependency
                    if dependency not in seen:queue.append(dependency)
    files[str(top/'数据/supplied_data.csv')]=q.prev.SOURCE
    for row in q.prev.read_json(asymmetric.OUT/'research_candidate_index.json')['candidates']:
        for key,name in [('model','predictor.joblib'),('predictions','predictions.csv')]:
            files[str(top/'训练内选定研究候选'/row['fold']/f'seed_{row["seed"]}'/name).replace('\\','/')]=Path(row[key])
    files={name.replace('\\','/'):path for name,path in files.items()}
    manifest=dict(status='verified',new_GAN_fits=0,old_incumbents_replaced=False,
        q75_real_data_regressor_fits=42,q75_inner_gate_fits=3,
        asymmetric_real_data_regressor_fits=34,asymmetric_gate_fits=0,
        implementation_smoke_fits_are_separate_from_experiment=True,
        total_new_real_data_regressor_fits=76,total_prediction_rows=216,total_bin_rows=1080,
        q75_quantile_fixed=.75,asymmetric_under_over_penalty=[3.,1.],
        outer_does_not_select_loss_or_GAN=True,
        not_a_new_blind_test=True,sha256={name:q.prev.sha(path) for name,path in files.items()})
    q.prev.dump(asymmetric.OUT/'delivery_manifest.json',manifest)
    files[str(top/'delivery_manifest.json').replace('\\','/')]=asymmetric.OUT/'delivery_manifest.json'
    archive=ROOT.parent/'高浓度回归目标优化_20261014.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name,path in sorted(files.items()):z.write(path,arcname=name)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for name,expected in manifest['sha256'].items():
            assert hashlib.sha256(z.read(name)).hexdigest()==expected,name
    q.prev.dump(DELIVERY/'archive_integrity.json',dict(verified=True,archive=str(archive),
        sha256=q.prev.sha(archive),files=len(files),all_manifest_hashes_verified=True,crc_passed=True))
    print(archive,flush=True)


if __name__=='__main__':package()
