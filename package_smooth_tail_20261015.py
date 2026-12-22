"""Package the completed smooth-tail ablation without importing estimators."""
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
OUT = ROOT / 'outputs/smooth_tail_20261015'
ARCHIVE = WORKSPACE / '平滑尾部与峰值错位诊断_20261015.zip'
FIGURES = ('Fig01_三验证期平滑尾部与数据臂完整对照.png',
           'Fig02_主验证期GAN固定种子三方法共同轴散点.png',
           'Fig03_最高浓度过程时序.png')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--package', action='store_true')
    parser.add_argument('--root-visual-confirmed', action='store_true')
    args = parser.parse_args()
    complete = read(OUT / 'experiment_complete.json')
    assert complete['completed'] and complete['actual_new_regressor_fits'] == 50
    assert complete['new_inner_tail_fits'] == 8 and complete['new_outer_tail_fits'] == 42
    assert complete['outer_prediction_rows'] == 108 and complete['outer_bin_rows'] == 540
    assert complete['new_GAN_fits'] == 0 and complete['new_gate_fits'] == 0
    assert complete['new_StandardScaler_fits'] == 100 and complete['new_PolynomialFeatures_metadata_fits'] == 50
    assert complete['no_test_scoring'] and not complete['old_incumbents_replaced']
    assert read(OUT / 'integrity_audit.json')['verified']
    assert read(OUT / 'diagnostics/peak_timing_independent_audit_addendum.json')['verified']
    assert read(OUT / 'report/report_integrity_audit.json')['status'] == 'passed'
    assert read(OUT / 'source_integrity_after.json')['unchanged']
    if not args.package:
        print(json.dumps(dict(ready=True, no_fits=True, archive=str(ARCHIVE)), ensure_ascii=False))
        return
    partial = ARCHIVE.with_suffix('.zip.partial')
    if ARCHIVE.exists() or partial.exists():
        raise FileExistsError('Refusing to overwrite an existing delivery or partial archive.')
    figures = {name: sha(OUT / 'report/figures' / name) for name in FIGURES}
    if args.root_visual_confirmed:
        dump(OUT / 'report/root_visual_review.json', dict(
            passed=True, root_confirmed=True, figure_sha256=figures,
            common_axes_scatter_checked=True, all_arms_and_candidates_present=True,
            no_crop_overlap_or_missing_scheme=True))
    visual = read(OUT / 'report/root_visual_review.json')
    assert visual['passed'] and visual['root_confirmed'] and visual['figure_sha256'] == figures
    delivery = OUT / 'delivery'
    delivery.mkdir(exist_ok=True)
    readme = delivery / '文件说明.md'
    readme.write_text(
        '# 平滑尾部与峰值错位诊断\n\n'
        '2026-10-15完成：50次新尾部回归器拟合（内层8次、外层42次），'
        '108组外层预测、540行分段指标；新增GAN与风险分类器拟合均为0。\n\n'
        '另计100次StandardScaler拟合和50次PolynomialFeatures元数据fit。'
        '先看report/简短汇报.md和report/figures中的三张PNG；SVG可用于排版。'
        '完整结果同时提供逐种子指标、按数据臂的均值和相对配额重采样/真实数据的配对差值。\n\n'
        '本轮仅替换尾部模型：一阶与二阶Ridge，展开维数26与377。'
        '输入及展开基函数的两级标准化均只拟合真实训练前缀、无权重；'
        'Ridge使用完整配对训练输入和原权重，固定alpha=0.1×Nreal、未惩罚截距、SVD求解。'
        '新tail仅设非负下限，无上界截断；原始输出和下限处理标记均保存。'
        '旧base、旧gate、原26列输入、真实样本flat8权重和每条GAN样本0.25权重保留。'
        '数据臂包括真实数据、配额重采样和原物化约束GAN。\n\n'
        '训练期内三个折均未选中新候选，training_selected复用原HGB。外层结果未重新选模型。'
        'real_only三个显示种子槽位复用同一seed42模型，不是三次独立拟合。'
        'fit_counts.csv记录50次实际拟合；模型别名和训练内选定分支不额外计数。\n\n'
        'protocol_before_fitting.json与inner_selection_frozen.json记录预先固定规则及选择。'
        'integrity_audit.json核验输入、权重、真实前缀标准化、基函数、Ridge正规方程、全部预测和指标。'
        'diagnostics保存事后两日病例的基函数代数分解和独立审计；该分解不是因果归因，未用于拟合或选择。'
        'Fig03展示真实最高日±5天的病例，不能推广全部高值均滞后。审计和打包均不拟合模型。\n\n'
        '附带最终数据CSV、所需旧模型与GAN生成样本、全部新模型与预测、源代码依赖及交底书。'
        '文件按工作区相对路径保存。环境版本及逐文件SHA256见delivery_manifest.json。'
        '最终原始Excel位于原用户文件目录，包中保留实验实际读取且已核验哈希的CSV。\n\n'
        '验证年份此前已经查看，本轮属于探索性比较，没有新的独立盲测，旧测试集未重新评分。'
        '高值指PM2.5>75 μg/m³；主验证期仅33日，其中>150仅3日。'
        '物化方向与RI代理属于本实验的约束，不能称为完整化学动力学或守恒。\n',
        encoding='utf-8')
    files = {p.resolve() for p in OUT.rglob('*')
             if p.is_file() and 'delivery' not in p.relative_to(OUT).parts
             and '__pycache__' not in p.parts}
    files.add(readme.resolve())
    source_map = read(OUT / 'source_integrity_after.json')['source_sha256']
    for path, digest in source_map.items():
        path = Path(path)
        assert sha(path) == digest, str(path)
        files.add(path.resolve())
    for audit_path in (OUT / 'integrity_audit.json',
                       OUT / 'diagnostics/peak_timing_independent_audit_addendum.json',
                       OUT / 'report/report_integrity_audit.json'):
        for path, digest in read(audit_path).get('source_sha256', {}).items():
            assert sha(path) == digest, path
            files.add(Path(path).resolve())
    for name in ('run_smooth_tail_20261015.py', 'audit_smooth_tail_20261015.py',
                 'smooth_tail_models.py', 'diagnose_smooth_peak_timing_20261015.py',
                 'audit_smooth_peak_timing_20261015.py',
                 'report_smooth_tail_20261015.py', Path(__file__).name):
        files.add((ROOT / name).resolve())
    draft = ROOT / '混合层稀释代理_下一轮实验草案_20261015.md'
    if draft.is_file():
        files.add(draft.resolve())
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
                local = ROOT / (module.split('.')[0] + '.py')
                if local.is_file() and local.resolve() not in files:
                    files.add(local.resolve())
                    pending.append(local.resolve())
    disclosure = WORKSPACE / '样本不平衡-专利申请技术交底书0410(2).docx'
    if disclosure.is_file():
        files.add(disclosure.resolve())
    entries = {}
    for path in sorted(files):
        assert path.is_file(), str(path)
        name = path.relative_to(WORKSPACE.resolve()).as_posix()
        assert '\\' not in name and not name.startswith('/') and '..' not in Path(name).parts
        entries[name] = dict(sha256=sha(path), bytes=path.stat().st_size)
    versions = {'python': platform.python_version()}
    for package in ('numpy', 'pandas', 'scikit-learn', 'scipy', 'torch', 'joblib', 'matplotlib'):
        versions[package] = importlib.metadata.version(package)
    manifest = dict(date='2026-10-15', fits=50, inner_fits=8, outer_fits=42,
                    StandardScaler_fits=100, PolynomialFeatures_metadata_fits=50,
                    new_GAN_fits=0, new_gate_fits=0, prediction_sets=108, bin_rows=540,
                    old_incumbents_replaced=False, versions=versions,
                    archive_entry_hashes=entries, manifest_excluded_from_own_hash=True)
    manifest_path = delivery / 'delivery_manifest.json'
    dump(manifest_path, manifest)
    manifest_name = manifest_path.relative_to(WORKSPACE).as_posix()
    with zipfile.ZipFile(partial, 'x', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(files):
            archive.write(path, path.relative_to(WORKSPACE).as_posix())
        archive.write(manifest_path, manifest_name)
    with zipfile.ZipFile(partial) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist()) == len(entries) + 1
        assert all('\\' not in name for name in archive.namelist())
        assert read(manifest_path) == json.loads(archive.read(manifest_name))
        for name, record in entries.items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == record['sha256'], name
    assert all(sha(path) == digest for path, digest in source_map.items())
    assert all(sha(WORKSPACE / name) == record['sha256'] for name, record in entries.items())
    partial.rename(ARCHIVE)
    result = dict(verified=True, archive=str(ARCHIVE), archive_sha256=sha(ARCHIVE),
                  archive_bytes=ARCHIVE.stat().st_size, archive_files=len(entries) + 1,
                  manifest_hash_entries=len(entries), CRC_passed=True,
                  all_SHA256_verified=True, paths_forward_slash=True,
                  no_fits_by_packager=True, scientific_inputs_unchanged=True)
    dump(delivery / 'archive_integrity.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
