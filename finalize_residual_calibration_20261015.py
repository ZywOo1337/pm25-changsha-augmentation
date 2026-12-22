"""Package only completed, independently audited and root-reviewed results.

Importing this module writes nothing. Default CLI mode only checks readiness;
--package builds and verifies the archive without fitting or loading models.
"""
from pathlib import Path,PurePosixPath
from datetime import datetime,timezone,timedelta
import argparse
import ast
import hashlib
import importlib.metadata
import json
import os
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/residual_calibration_20261015'
REPORT=OUT/'report'
DELIVERY=OUT/'delivery'
ARCHIVE=ROOT.parent/'过程残差校正优化_20261015.zip'
TOP=PurePosixPath('过程残差校正优化_20261015')
WORKSPACE=TOP/'pm25_experiment'
NN=ROOT/'diagnostics/neighbor_support_20261015'
RISK=ROOT/'outputs/risk_residual_diagnostics_20261015'
FOLDS=['main','historical_2020','historical_2021']
SEEDS=[42,2026,3407]
EXTENSIONS={'.csv','.json','.md','.txt','.png','.svg','.py','.joblib','.pt'}
EXCLUDED={'delivery_manifest.json','archive_integrity.json','archive_integrity_audit.json'}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def archive_name(*parts):
    name=str(PurePosixPath(*[str(p).replace('\\','/') for p in parts]))
    if '\\' in name or name.startswith('/') or '..' in PurePosixPath(name).parts:
        raise ValueError(f'Unsafe or non-forward archive path: {name}')
    return name


def readiness(visual_path=None):
    visual_path=visual_path or REPORT/'root_visual_review.json'
    required=[OUT/'experiment_complete.json',OUT/'integrity_audit.json',REPORT/'report_integrity_audit.json',
              visual_path,OUT/'implementation_repair.json',OUT/'inner_selection_frozen.json',
              NN/'neighbor_support_audit.json',RISK/'diagnostic_integrity_audit.json',
              RISK/'residual_calibration_helper_smoke.json']
    missing=[str(p).replace('\\','/') for p in required if not p.exists()]
    if missing:return dict(ready=False,missing=missing)
    complete=read(required[0]);integrity=read(required[1]);report=read(required[2]);visual=read(visual_path)
    assert complete['completed'] and integrity['verified'] and report['status']=='passed'
    assert visual['passed'] and visual['root_confirmed'],'Root visual review must be explicit.'
    assert complete['prediction_rows']==180 and complete['bin_rows']==900
    assert complete['inner_calibrator_fits']==24 and complete['final_calibrator_fits']==9
    assert complete['new_HGB_regressor_fits']==2 and complete['new_real_only_risk_gate_fits']==2 and complete['new_GAN_fits']==0
    assert complete['old_incumbents_replaced'] is False and complete['no_test_scoring']
    repair=read(OUT/'implementation_repair.json')
    assert repair['scientific_protocol_unchanged'] and repair['model_hyperparameters_unchanged']
    assert repair['actual_final_code_snapshot']=='code_snapshot_repaired_v2'
    assert repair['extra_scalar_calibration_attempts_before_record_failures']==2
    for label in ['code_snapshot','code_snapshot_repaired','code_snapshot_repaired_v2']:
        assert (OUT/label).is_dir() and list((OUT/label).glob('*.py')),label
    actual={}
    for path in (OUT/'code_snapshot_repaired_v2').glob('*.py'):
        assert sha(path)==sha(ROOT/path.name),f'Live source differs from used v2: {path.name}'
        actual[path.name]=sha(path)
    images=sorted(REPORT.rglob('Fig*.png')) or sorted(REPORT.rglob('*.png'))
    assert images,'Published PNG figures are required.'
    names=visual.get('reviewed_figures',visual.get('names',[]))
    if isinstance(names,dict):names=list(names)
    normalized={str(v).replace('\\','/') for v in names}
    if not visual.get('reviewed_all_report_figures',False):
        assert all(p.name in normalized or p.relative_to(REPORT).as_posix() in normalized for p in images),'Published figures were not all root-reviewed.'
    expected=visual.get('sha256',visual.get('hash',visual.get('hashes',{})))
    if isinstance(expected,dict):
        for key,digest in expected.items():
            key=str(key).replace('\\','/');p=REPORT/key
            if not p.exists():
                matches=list(REPORT.rglob(PurePosixPath(key).name));assert len(matches)==1,key
                p=matches[0]
            assert p.resolve().is_relative_to(REPORT.resolve()) and p.is_file()
            assert sha(p)==digest,f'Visual-review image changed: {key}'
    assert visual_path.stat().st_mtime>=max(p.stat().st_mtime for p in images),'A figure changed after root review.'
    assert read(NN/'neighbor_support_audit.json')['completed']
    assert read(RISK/'residual_calibration_helper_smoke.json')['status']=='passed'
    risk=read(RISK/'diagnostic_integrity_audit.json')
    assert risk.get('verified',risk.get('status')=='passed')
    return dict(ready=True,root_visual_review_path=visual_path.as_posix(),root_visual_review_sha256=sha(visual_path),
                actual_used_snapshot='code_snapshot_repaired_v2',actual_live_source_sha256=actual,
                completed_unique_calibrator_fits=33,extra_scalar_recording_attempts=2,
                total_calibrator_fit_invocations_including_recording_attempts=35,
                new_HGB_regressor_fits=2,new_real_only_risk_gate_fits=2,new_GAN_fits=0,
                old_incumbents_replaced=False)


def add_tree(files,folder):
    for path in folder.rglob('*'):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS or path.name in EXCLUDED:
            continue
        if '__pycache__' in path.parts or '.git' in path.parts or path.is_relative_to(DELIVERY):continue
        name=archive_name(WORKSPACE,path.relative_to(ROOT).as_posix())
        files[name]=path


def source_closure(seeds):
    found={};queue=list(seeds)
    while queue:
        path=queue.pop().resolve()
        if path in found or not path.is_file():continue
        assert path.is_relative_to(ROOT),'Only local project sources may enter the import closure.'
        found[path]=True
        syntax=ast.parse(path.read_text(encoding='utf-8-sig'),filename=str(path))
        for node in ast.walk(syntax):
            names=[a.name for a in node.names] if isinstance(node,ast.Import) else \
                  ([node.module] if isinstance(node,ast.ImportFrom) and node.module else [])
            for name in names:
                dependency=ROOT/(name.split('.')[0]+'.py')
                if dependency.exists() and dependency not in found:queue.append(dependency)
    return sorted(found)


def supporting_assets(files):
    """Include saved MSE prerequisites at their original relative locations."""
    for row in read(OUT/'oof_manifest.json'):
        path=row.get('source_model')
        if path:
            p=Path(path);assert p.resolve().is_relative_to(ROOT) and sha(p)==row['source_sha256']
            files[archive_name(WORKSPACE,p.relative_to(ROOT).as_posix())]=p
            csv=p.with_name('predictions.csv')
            if csv.exists():files[archive_name(WORKSPACE,csv.relative_to(ROOT).as_posix())]=csv
    for fold in FOLDS:
        for seed in SEEDS:
            for arm in ['real_only','bootstrap','parent_epoch100','raw_transition']:
                if arm in ['real_only','bootstrap']:
                    folder=ROOT/f'outputs/high_concentration_optimization_20261014/fold_{fold}/seed_{seed}/environment_history_26/{arm}/guarded'
                else:
                    phase='temporal_consistency_gan_20261014' if arm=='parent_epoch100' else 'temporal_alignment_factorial_20261014'
                    folder=ROOT/f'outputs/{phase}/fold_{fold}/seed_{seed}/predictors/{arm}/weight_0.25/history26_guarded'
                for filename in ['predictor.joblib','predictions.csv']:
                    p=folder/filename;assert p.exists(),p
                    files[archive_name(WORKSPACE,p.relative_to(ROOT).as_posix())]=p
    for phase in ['high_concentration_optimization_20261014','quantile_tail_optimization_20261014',
                  'temporal_consistency_gan_20261014','temporal_alignment_factorial_20261014']:
        folder=ROOT/'outputs'/phase
        for filename in ['inner_selection_frozen.json','generator_selection_frozen.json','protocol_before_fitting.json',
                         'protocol_before_training.json','integrity_audit.json']:
            p=folder/filename
            if p.exists():files[archive_name(WORKSPACE,p.relative_to(ROOT).as_posix())]=p


def indices(files,include_physical=True):
    frozen=read(OUT/'inner_selection_frozen.json');candidates=[];ablations=[]
    for fold in FOLDS:
        decision=frozen['decisions'][fold];assert decision['outer_never_selects']
        for seed in SEEDS:
            choices=[('training_selected','训练内选定研究候选',candidates)]+(
                [('process_ridge_physical','固定物理符号校正_仅消融',ablations)] if include_physical else [])
            for objective,label,destination in choices:
                folder=OUT/f'fold_{fold}'/f'seed_{seed}'/'parent_epoch100'/objective
                model=folder/'predictor.joblib';pred=folder/'predictions.csv';assert model.exists() and pred.exists()
                model_arc=archive_name(TOP,label,fold,f'seed_{seed}','predictor.joblib')
                pred_arc=archive_name(TOP,label,fold,f'seed_{seed}','predictions.csv')
                files[model_arc]=model;files[pred_arc]=pred
                destination.append(dict(fold=fold,seed_label=seed,fixed_augmentation='qualified original parent_epoch100',
                    saved_objective=objective,inner_selected_objective=decision['selected'],route=decision['route'],
                    status='research_pipeline_candidate_only' if objective=='training_selected' else 'fixed_ablation_only_not_promoted',
                    applied_calibrator=decision['selected'] if objective=='training_selected' else 'process_ridge_physical',
                    model_archive_path=model_arc,predictions_archive_path=pred_arc,
                    model_sha256=sha(model),predictions_sha256=sha(pred),old_incumbents_replaced=False))
    assert len(candidates)==9 and len(ablations)==(9 if include_physical else 0)
    value=dict(old_incumbents_replaced=False,selection_scope='frozen chronological real OOF inner validation only',
               parent100_training_selected_candidates=candidates,fixed_physical_calibration_ablations=ablations)
    write(DELIVERY/'research_candidate_index.json',value)
    files[archive_name(TOP,'research_candidate_index.json')]=DELIVERY/'research_candidate_index.json'
    return value


def package(include_physical=True,visual_path=None):
    guard=readiness(visual_path)
    if not guard['ready']:raise RuntimeError(f'Package is not ready: {guard["missing"]}')
    DELIVERY.mkdir(parents=True,exist_ok=True)
    files={}
    for folder in [OUT,NN,RISK]:add_tree(files,folder)
    # Scientific outputs are copied byte-for-byte; no model is unpickled here.
    seed_names=['run_residual_calibration_20261015.py','residual_calibration_models.py',
        'audit_residual_calibration_20261015.py','report_residual_calibration_20261015.py',
        'diagnose_neighbor_support.py','diagnose_inner_risk_residual_20261015.py',
        'validate_residual_calibration_models.py','finalize_residual_calibration_20261015.py']
    sources=source_closure([ROOT/name for name in seed_names if (ROOT/name).exists()])
    assert ROOT/'run_residual_calibration_20261015.py' in sources and ROOT/'residual_calibration_models.py' in sources
    for p in sources:files[archive_name(WORKSPACE,p.relative_to(ROOT).as_posix())]=p
    supporting_assets(files)
    source=ROOT/'data/supplied_data.csv';files[archive_name(WORKSPACE,'data/supplied_data.csv')]=source
    source_audit=ROOT/'data/source_audit.json'
    if source_audit.exists():files[archive_name(WORKSPACE,'data/source_audit.json')]=source_audit
    index=indices(files,include_physical)
    candidates=index['parent100_training_selected_candidates']
    uncalibrated=sum(row['applied_calibrator']=='uncalibrated' for row in candidates)
    intro=(f'先看 pm25_experiment/outputs/residual_calibration_20261015/report。\n\n'
        f'9套训练内选定研究候选中，{uncalibrated}套回退为未校正模型；它们没有替换旧主方案。'
        '“固定物理符号校正_仅消融”是预固定消融，不能作为已选中方法汇报。全部180套预测和模型、900行分箱、OOF、内层选择及审计均保留。\n\n'
        '完成33个唯一校正器拟合（24个内层、9个最终）；另有2次标量校正记录失败前的额外解析调用，总调用35次。'
        '新增HGB回归2次、真实风险门控2次、GAN0次；两次实现修复复用已完成OOF，没有增加HGB或GAN拟合。'
        '人工数据helper检查另列在风险诊断审计，不混入真实实验数。\n\n'
        'code_snapshot、code_snapshot_repaired、code_snapshot_repaired_v2全部保留；实际运行使用repaired_v2。'
        '科学协议、超参数与旧模型保持，修复涉及JSON标量和重复字段记录。\n\n'
        '校正符号是保持原预测和风险概率不变时的条件过程斜率先验，不代表整个复合模型全局单调，也不是化学动力学或守恒模型。'
        '当前用当日环境及t−1及更早实测历史估计当日浓度；验证期多次探索，未评分旧测试期。\n\n'
        '未增强真实数据的三个seed标签复用实际seed42模型，不能当作三个独立拟合。其他seed变化反映固定增强样本差异；误差条不是置信区间。'
        'NN诊断仅描述已观察验证，距离不含当前PM；邻域差与残差共享观测项的相关不能作为因果证据。\n\n'
        '重载模型请将pm25_experiment加入Python模块路径，使用environment_versions.json中的库版本。'
        '本轮与所引用MSE控制的必要文件保持相对目录，提供data/supplied_data.csv及SHA；完整原数据含旧测试期，复制归档不等于测试期重新评分。\n')
    (DELIVERY/'文件说明.md').write_text(intro,encoding='utf-8')
    files[archive_name(TOP,'文件说明.md')]=DELIVERY/'文件说明.md'
    versions={}
    for name in ['numpy','pandas','scipy','scikit-learn','joblib','threadpoolctl','torch','matplotlib','openpyxl']:
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]=None
    write(DELIVERY/'environment_versions.json',dict(packages=versions,plots='PNG/SVG; publication PNG 600dpi',
         source_csv_sha256=sha(source),source_csv_archive_path=archive_name(WORKSPACE,'data/supplied_data.csv'),
         local_import_dependency_closure=[archive_name(WORKSPACE,p.relative_to(ROOT).as_posix()) for p in sources]))
    files[archive_name(TOP,'environment_versions.json')]=DELIVERY/'environment_versions.json'
    write(DELIVERY/'readiness_at_packaging.json',guard)
    files[archive_name(TOP,'readiness_at_packaging.json')]=DELIVERY/'readiness_at_packaging.json'
    # Existing delivery/archive manifests are deliberately excluded, preventing
    # a package from recursively hashing its prior self or an earlier archive.
    files={archive_name(name):path for name,path in files.items()}
    assert all('\\' not in name for name in files)
    hashes={name:sha(path) for name,path in sorted(files.items())}
    manifest=dict(status='verified',created_at=now(),old_incumbents_replaced=False,
        prediction_rows=180,bin_rows=900,completed_unique_calibrator_fits=33,
        inner_calibrator_fits=24,final_calibrator_fits=9,extra_scalar_recording_attempts=2,
        total_calibrator_fit_invocations_including_recording_attempts=35,
        new_HGB_regressor_fits=2,new_real_only_risk_gate_fits=2,new_GAN_fits=0,
        helper_synthetic_smoke_separate_from_real_experiment=True,
        actual_used_code_snapshot='code_snapshot_repaired_v2',all_snapshot_versions_preserved=True,
        selected_parent100_research_candidates=9,selected_candidates_without_calibrator=uncalibrated,
        fixed_physical_ablation_models=9 if include_physical else 0,outer_never_selects=True,
        not_a_new_blind_test=True,no_old_test_scoring=True,
        root_visual_review_sha256=guard['root_visual_review_sha256'],
        manifest_self_hash_omitted=True,existing_delivery_and_archive_manifests_excluded=True,
        sha256=hashes)
    manifest_path=DELIVERY/'delivery_manifest.json';write(manifest_path,manifest)
    manifest_arc=archive_name(TOP,'delivery_manifest.json');files[manifest_arc]=manifest_path
    fd,tmp_name=tempfile.mkstemp(prefix='residual_calibration_verified_',suffix='.tmp.zip',dir=DELIVERY)
    os.close(fd);temporary=Path(tmp_name)
    try:
        with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for name,path in sorted(files.items()):z.write(path,arcname=name)
        with zipfile.ZipFile(temporary) as z:
            assert z.testzip() is None,'ZIP CRC failed.'
            assert len(z.namelist())==len(set(z.namelist()))==len(files)
            assert all('\\' not in name for name in z.namelist())
            loaded=json.loads(z.read(manifest_arc).decode('utf-8'));assert loaded==manifest
            for name,digest in hashes.items():assert hashlib.sha256(z.read(name)).hexdigest()==digest,name
        assert all(sha(path)==hashes[name] for name,path in files.items() if name!=manifest_arc),'A source changed during packaging.'
        assert ARCHIVE.resolve().parent==ROOT.parent.resolve()
        os.replace(temporary,ARCHIVE)
    except BaseException:
        if temporary.exists():temporary.unlink()
        raise
    archive_audit=dict(verified=True,archive=ARCHIVE.as_posix(),archive_sha256=sha(ARCHIVE),
        archive_size_bytes=ARCHIVE.stat().st_size,archive_files=len(files),manifest_hash_entries=len(hashes),
        CRC_passed=True,all_manifest_hashes_verified=True,all_paths_forward_slash=True,
        scientific_files_unchanged_during_packaging=True,old_incumbents_replaced=False,created_at=now())
    write(DELIVERY/'archive_integrity.json',archive_audit)
    print(json.dumps(archive_audit,ensure_ascii=False),flush=True)
    return archive_audit


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--package',action='store_true')
    parser.add_argument('--exclude-physical-ablation',action='store_true')
    parser.add_argument('--visual-confirmation',type=Path);args=parser.parse_args()
    if args.package:package(not args.exclude_physical_ablation,args.visual_confirmation)
    else:print(json.dumps(readiness(args.visual_confirmation),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
