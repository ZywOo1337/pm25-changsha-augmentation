"""Package a zero-fit policy ablation after numerical and visual review."""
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
OUT = ROOT / 'outputs/risk_shrink_quantile_20261015'
ARCHIVE = WORKSPACE / '污染风险收缩对照_20261015.zip'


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
    assert complete['completed'] and complete['actual_new_model_fits'] == 0
    assert complete['outer_prediction_rows'] == 135 and complete['outer_bin_rows'] == 675
    assert complete['no_test_scoring'] and not complete['old_incumbents_replaced']
    assert read(OUT / 'integrity_audit.json')['verified']
    assert read(OUT / 'diagnostics/convex_bound_independent_audit.json')['verified']
    assert read(OUT / 'report/report_integrity_audit.json')['status'] == 'passed'
    if not args.package:
        print(json.dumps(dict(ready=True, archive=str(ARCHIVE), new_fits=0), ensure_ascii=False))
        return
    partial = ARCHIVE.with_suffix('.zip.partial')
    if ARCHIVE.exists() or partial.exists():
        raise FileExistsError('Refusing to overwrite delivery or partial archive')
    figures = sorted((OUT / 'report/figures').glob('*.png'))
    assert len(figures) == 2
    figure_hashes = {p.name: sha(p) for p in figures}
    if args.root_visual_confirmed:
        dump(OUT / 'report/root_visual_review.json', dict(passed=True, root_confirmed=True,
            figure_sha256=figure_hashes, shared_scatter_axes_checked=True,
            all_fixed_candidates_and_arms_present_in_main_comparison=True,
            no_crop_overlap_or_changed_data=True))
    visual = read(OUT / 'report/root_visual_review.json')
    assert visual['passed'] and visual['root_confirmed'] and visual['figure_sha256'] == figure_hashes
    delivery = OUT / 'delivery'
    delivery.mkdir(exist_ok=True)
    readme = delivery / '文件说明.md'
    readme.write_text(
        '# 污染风险收缩对照\n\n'
        '本轮为冻结模型的推理政策实验，新增拟合数为0；没有训练新的GAN、回归器或风险分类器。'
        '公式为p=MSE+r^k×(q75−MSE)，k固定为1或2。只让两种收缩政策参与训练期选择；'
        '直接q75是固定对照，不进入本轮候选选择。\n\n'
        '完成20行训练内指标、135组外层预测、675行浓度分段及675行风险分段诊断。'
        '三个时间折均未通过原定逐年门槛，training_selected全部复用MSE。'
        'real_only三个显示种子槽位复用同一实际seed42模型。\n\n'
        '先看report/简短汇报.md及两张PNG；SVG可排版。逐数据臂对照、逐种子原始结果、'
        '相对MSE与直接q75差值、GAN相对真实/配额重采样差值均完整保存。'
        '每fold/seed/arm的frozen_pair.joblib同时保存旧MSE、q75与共同真实前缀risk；'
        '可调用predict(X,power=1或2)。每政策目录的policy.json和predictions.csv记录实际输出。\n\n'
        'diagnostics中的凸组合下界使用已观测y寻找区间内最近值，仅是理论诊断，'
        '不能当作模型预测成绩，也未用于选择或拟合。主期>150仅3日。\n\n'
        'integrity_audit.json独立复算公式、风险前缀、选择及全部指标；'
        'diagnostics/convex_bound_independent_audit.json另行核验下界。'
        '原物化约束、生成样本及数据权重保持不变，本轮不增加新的物理化学解释。\n\n'
        '附最终CSV、所需旧模型与预测、风险来源、源代码及交底书。环境版本及逐文件SHA256'
        '见delivery_manifest.json。路径按原工作区结构保存；本机字体未打包。'
        '已有验证期属于探索性比较，未重新读取旧测试期目标或评分，旧主方案未替换。\n',
        encoding='utf-8')
    files = {p.resolve() for p in OUT.rglob('*') if p.is_file()
             and 'delivery' not in p.relative_to(OUT).parts and '__pycache__' not in p.parts}
    files.add(readme.resolve())
    source_map = read(OUT / 'source_integrity_after.json')['source_sha256']
    for path, digest in source_map.items():
        assert sha(path) == digest, path
        files.add(Path(path).resolve())
    for audit_path in (OUT / 'integrity_audit.json',
                       OUT / 'diagnostics/convex_bound_independent_audit.json',
                       OUT / 'report/report_integrity_audit.json'):
        for path, digest in read(audit_path).get('source_sha256', {}).items():
            assert sha(path) == digest, path
            files.add(Path(path).resolve())
    for name in ('run_risk_shrink_quantile_20261015.py', 'risk_shrink_quantile_models.py',
                 'audit_risk_shrink_quantile_20261015.py', 'diagnose_risk_shrink_bounds_20261015.py',
                 'audit_risk_shrink_bounds_20261015.py', 'report_risk_shrink_quantile_20261015.py',
                 Path(__file__).name):
        files.add((ROOT / name).resolve())
    pending = [p for p in files if p.suffix == '.py']
    visited = set()
    while pending:
        path = pending.pop()
        if path in visited:
            continue
        visited.add(path)
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8-sig'))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else (
                [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for name in names:
                local = ROOT / (name.split('.')[0] + '.py')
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
        assert '\\' not in name and '..' not in Path(name).parts and not name.startswith('/')
        entries[name] = dict(sha256=sha(path), bytes=path.stat().st_size)
    versions = {'python': platform.python_version()}
    for name in ('numpy', 'pandas', 'scikit-learn', 'scipy', 'torch', 'joblib', 'matplotlib'):
        versions[name] = importlib.metadata.version(name)
    manifest = dict(date='2026-10-15', new_model_fits=0, new_GAN_fits=0, new_risk_fits=0,
        prediction_sets=135, concentration_bin_rows=675, risk_bin_rows=675,
        versions=versions, archive_entry_hashes=entries, manifest_excluded_from_own_hash=True)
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
        assert json.loads(archive.read(manifest_name)) == read(manifest_path)
        for name, record in entries.items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == record['sha256'], name
    assert all(sha(WORKSPACE / name) == row['sha256'] for name, row in entries.items())
    partial.rename(ARCHIVE)
    result = dict(verified=True, archive=str(ARCHIVE), archive_sha256=sha(ARCHIVE),
        archive_bytes=ARCHIVE.stat().st_size, archive_files=len(entries) + 1,
        manifest_hash_entries=len(entries), CRC_passed=True, all_SHA256_verified=True,
        no_fits_by_packager=True, source_files_unchanged=True)
    dump(delivery / 'archive_integrity.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
