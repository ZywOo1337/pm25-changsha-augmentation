"""Package a completed audited experiment; never import or fit its predictors."""
import argparse
import ast
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import zipfile

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
OUT = ROOT/'outputs/tail_augmentation_hgb_20261015'
ARCHIVE = WORKSPACE/'小样本扩充与权重对照_20261015.zip'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--package', action='store_true')
    parser.add_argument('--root-visual-confirmed', action='store_true')
    args = parser.parse_args()
    complete = read(OUT/'experiment_complete.json')
    assert complete['completed'] and complete['actual_new_HGB_fits'] == 18
    assert complete['prediction_rows'] == 21 and complete['bin_rows'] == 105
    assert complete['no_test_scoring'] and not complete['old_incumbents_replaced']
    assert read(OUT/'integrity_audit.json')['verified']
    assert read(OUT/'report/report_integrity_audit.json')['status'] == 'passed'
    figure = OUT/'report/figures/Fig01_小样本追加与GAN权重对照.png'
    if not args.package:
        print(json.dumps(dict(ready=True, no_fits=True, archive=str(ARCHIVE)), ensure_ascii=False))
        return
    if ARCHIVE.exists():
        raise FileExistsError('Refusing to overwrite existing delivery: '+str(ARCHIVE))
    if args.root_visual_confirmed:
        dump(OUT/'report/root_visual_review.json', dict(passed=True, root_confirmed=True,
            figure=figure.name, figure_sha256=sha(figure), no_crop_overlap_or_missing_scheme=True))
    visual = read(OUT/'report/root_visual_review.json')
    assert visual['passed'] and visual['root_confirmed'] and visual['figure_sha256'] == sha(figure)
    delivery = OUT/'delivery'
    delivery.mkdir(exist_ok=True)
    readme = delivery/'文件说明.md'
    readme.write_text(
        '# 小样本扩充与GAN权重对照\n\n'
        '2026-10-15完成：18次新HGB尾部拟合、3个复用基线，共21组预测、105组分段指标。'
        '新增GAN与风险分类器拟合均为0；未选择外层胜者，原主方案保留。\n\n'
        '先阅读report/简短汇报.md及四面板图。每个seed下均有完整predictor.joblib与predictions.csv，'
        '新候选另有拟合输入哈希和实际训练权重；training_inputs保存原GAN、父样本重复与完整时序混合输入。\n\n'
        'protocol_before_fitting.json为拟合前固定规则；integrity_audit.json独立重建输入并重载所有模型；'
        'binning_diagnostic.json说明新增行还改变了HGB分箱，不能将指标变化直接归因新增物化信息。\n\n'
        '附带源数据CSV、所需旧模型与生成样本、局部扩充完整8日窗口及源代码依赖。'
        '均为研究候选，不代表正式采用；本轮是已查看主验证期的探索性比较，无新盲测。\n\n'
        'ZIP内目录相对工作区保留。审计脚本不拟合模型；训练脚本拒绝覆盖已完成实验。'
        '完整运行环境版本见delivery_manifest.json，字体依赖本机。\n', encoding='utf-8')
    files = {p.resolve() for p in OUT.rglob('*') if p.is_file() and 'delivery' not in p.relative_to(OUT).parts
             and '__pycache__' not in p.parts}
    files.add(readme.resolve())
    source_map = read(OUT/'source_integrity_after.json')['source_sha256']
    for path, digest in source_map.items():
        path = Path(path)
        assert sha(path) == digest
        files.add(path.resolve())
    for directory in ('diagnostics/tail_augmentation_feasibility_20261015',
                      'diagnostics/tail_augmentation_design_20261015'):
        files.update(p.resolve() for p in (ROOT/directory).rglob('*') if p.is_file())
    for fold in ('main', 'historical_2020', 'historical_2021'):
        old = ROOT/'outputs/class_consistency_20261013'/('fold_'+fold)
        for name in ('eligible_training_clusters.csv', 'fold_preprocessing.json', 'cluster_centers.csv',
                     'quota_capped_inverse.json'):
            files.add((old/name).resolve())
        for seed in (42, 2026, 3407):
            files.add((old/f'seed_{seed}/class_and_moments/final/synthetic.csv').resolve())
    for name in ('run_tail_augmentation_hgb_20261015.py', 'audit_tail_augmentation_hgb_20261015.py',
                 'report_tail_augmentation_hgb_20261015.py', 'diagnose_tail_hgb_binning_20261015.py',
                 'diagnose_tail_augmentation_design.py', 'audit_tail_local_augmentation_20261015.py',
                 'audit_tail_augmentation_trace_20261015.py', Path(__file__).name,
                 '高浓度小样本扩充流程_20261015.md'):
        files.add((ROOT/name).resolve())
    pending = [p for p in files if p.suffix == '.py']
    visited = set()
    while pending:
        path = pending.pop()
        if path in visited:
            continue
        visited.add(path)
        tree = ast.parse(path.read_text(encoding='utf-8-sig'))
        for node in ast.walk(tree):
            modules = [a.name for a in node.names] if isinstance(node, ast.Import) else (
                [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for module in modules:
                local = ROOT/(module.split('.')[0]+'.py')
                if local.is_file() and local.resolve() not in files:
                    files.add(local.resolve())
                    pending.append(local.resolve())
    disclosure = WORKSPACE/'样本不平衡-专利申请技术交底书0410(2).docx'
    if disclosure.is_file():
        files.add(disclosure.resolve())
    entries = {}
    for path in sorted(files):
        assert path.is_file()
        name = path.relative_to(WORKSPACE.resolve()).as_posix()
        assert '\\' not in name and not name.startswith('/') and '..' not in Path(name).parts
        entries[name] = dict(sha256=sha(path), bytes=path.stat().st_size)
    versions = {'python': platform.python_version()}
    for package in ('numpy', 'pandas', 'scikit-learn', 'scipy', 'torch', 'joblib', 'matplotlib'):
        versions[package] = importlib.metadata.version(package)
    manifest = dict(date='2026-10-15', fits=18, new_GAN_fits=0, new_gate_fits=0,
        prediction_sets=21, bin_rows=105, old_incumbents_replaced=False, versions=versions,
        archive_entry_hashes=entries, manifest_excluded_from_own_hash=True)
    manifest_path = delivery/'delivery_manifest.json'
    dump(manifest_path, manifest)
    manifest_name = manifest_path.relative_to(WORKSPACE).as_posix()
    with zipfile.ZipFile(ARCHIVE, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(files):
            archive.write(path, path.relative_to(WORKSPACE).as_posix())
        archive.write(manifest_path, manifest_name)
    with zipfile.ZipFile(ARCHIVE) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist()) == len(entries)+1
        assert all('\\' not in name for name in archive.namelist())
        for name, record in entries.items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == record['sha256']
    assert all(sha(path) == digest for path, digest in source_map.items())
    result = dict(verified=True, archive=str(ARCHIVE), archive_sha256=sha(ARCHIVE),
        archive_bytes=ARCHIVE.stat().st_size, archive_files=len(entries)+1,
        manifest_hash_entries=len(entries), CRC_passed=True, all_SHA256_verified=True,
        paths_forward_slash=True, no_fits_by_packager=True, scientific_inputs_unchanged=True)
    dump(delivery/'archive_integrity.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
