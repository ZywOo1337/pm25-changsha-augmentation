"""Package the completed phase-increment comparison without importing ML code.

Importing this module performs no reads, writes, fitting, or packaging. An
explicit --package action requires completed scientific and report audits.
"""
import argparse
import ast
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import zipfile


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
OUT = ROOT/'outputs/phase_increment_20261015'
ARCHIVE = WORKSPACE/'相位分解增量对照_20261015.zip'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   allow_nan=False), encoding='utf-8')


def csv_rows(path):
    with Path(path).open('r', encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def audit_passed(value):
    """Accept the established scientific or report audit success schema."""
    return value.get('verified') is True or value.get('status') == 'passed'


def protected_sources(*documents):
    protected = {}
    for document in documents:
        mapping = document.get('source_sha256', {})
        if not isinstance(mapping, dict):
            raise TypeError('source_sha256 must be a path-to-SHA256 map')
        for path, digest in mapping.items():
            if not isinstance(digest, str) or len(digest) != 64:
                raise ValueError(f'Invalid protected source hash: {path}')
            resolved = str(Path(path).resolve())
            if resolved in protected and protected[resolved] != digest:
                raise AssertionError(f'Conflicting protected source hashes: {path}')
            protected[resolved] = digest
    return protected


def check_complete():
    complete = read(OUT/'experiment_complete.json')
    expected = dict(actual_new_regressor_fits=75,
                    actual_new_phase_classifier_fits=25,
                    total_actual_new_fits=100,
                    new_GAN_fits=0, new_pollution_gate_fits=0,
                    inner_bundles=4, outer_bundles=21,
                    inner_metric_rows=15, outer_prediction_rows=108,
                    outer_bin_rows=540, phase_rows=648)
    assert complete['completed'] is True
    for name, count in expected.items():
        assert complete[name] == count, (name, complete.get(name), count)
    assert complete['no_test_scoring'] is True
    assert complete['only_training_inner_selection'] is True
    assert complete['existing_validation_is_exploratory'] is True
    assert complete['old_incumbents_replaced'] is False
    fits = csv_rows(OUT/'fit_counts.csv')
    assert len(fits) == 100
    assert sum(row['kind'] == 'regressor' for row in fits) == 75
    assert sum(row['kind'] == 'classifier' for row in fits) == 25
    assert sum(row['stage'] == 'inner' for row in fits) == 16
    assert sum(row['stage'] == 'outer' for row in fits) == 84
    assert all(int(row['actual_new_fits']) == 1 for row in fits)
    bundles = read(OUT/'training_bundles.json')
    assert len(bundles) == 25
    assert sum(row['stage'] == 'inner' for row in bundles) == 4
    assert sum(row['stage'] == 'outer' for row in bundles) == 21
    for filename, count in [('inner_metrics.csv', 15),
                            ('validation_metrics.csv', 108),
                            ('concentration_bin_metrics.csv', 540),
                            ('phase_metrics.csv', 648)]:
        assert len(csv_rows(OUT/filename)) == count, filename
    scientific = read(OUT/'integrity_audit.json')
    report = read(OUT/'report/report_integrity_audit.json')
    assert audit_passed(scientific), 'Independent scientific audit must pass'
    assert audit_passed(report), 'Report audit must pass'
    integrity = read(OUT/'source_integrity_after.json')
    assert integrity['unchanged'] is True
    protected = protected_sources(integrity, scientific, report)
    assert protected, 'Protected source map must not be empty'
    for path, digest in protected.items():
        assert sha(path) == digest, path
    return complete, protected


def add_local_python_closure(files):
    """Read AST imports only; never import the experiment or its dependencies."""
    pending = [path for path in files if path.suffix.lower() == '.py']
    visited = set()
    while pending:
        path = pending.pop()
        if path in visited:
            continue
        visited.add(path)
        tree = ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            else:
                names = []
            for name in names:
                local = ROOT/(name.split('.')[0]+'.py')
                if local.is_file() and local.resolve() not in files:
                    files.add(local.resolve())
                    pending.append(local.resolve())
    return visited


def archive_name(path):
    """Reject paths outside the intended workspace before archiving them."""
    name = Path(path).resolve().relative_to(WORKSPACE.resolve()).as_posix()
    assert '\\' not in name and '..' not in Path(name).parts
    assert not name.startswith('/') and Path(name).suffix.lower() != '.pdf'
    return name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--package', action='store_true')
    parser.add_argument('--root-visual-confirmed', action='store_true')
    args = parser.parse_args()
    if args.root_visual_confirmed and not args.package:
        parser.error('--root-visual-confirmed requires --package')
    complete, protected = check_complete()
    figures = sorted((OUT/'report/figures').glob('*.png'))
    vectors = sorted((OUT/'report/figures').glob('*.svg'))
    assert figures and {path.stem for path in figures} == {path.stem for path in vectors}
    figure_hashes = {path.name: sha(path) for path in figures+vectors}
    if not args.package:
        print(json.dumps(dict(ready=True, archive=str(ARCHIVE),
                              figure_pairs=len(figures), new_fits_by_packager=0),
                         ensure_ascii=False))
        return
    partial = ARCHIVE.with_suffix('.zip.partial')
    if ARCHIVE.exists() or partial.exists():
        raise FileExistsError('Refusing to overwrite a delivery or partial archive')
    if args.root_visual_confirmed:
        dump(OUT/'report/root_visual_review.json', dict(
            passed=True, root_confirmed=True, figure_sha256=figure_hashes,
            all_three_fixed_controls_preserved=True,
            axis_ranges_cover_all_points=True,
            no_crop_overlap_or_adjusted_observations=True))
    visual = read(OUT/'report/root_visual_review.json')
    assert visual['passed'] and visual['root_confirmed']
    assert visual['figure_sha256'] == figure_hashes

    delivery = OUT/'delivery'
    delivery.mkdir(exist_ok=True)
    explanation = delivery/'文件说明.md'
    explanation.write_text(
        '# 相位分解增量对照\n\n'
        '2026-10-15完成25套训练：内层4套、外层21套。每套包含增量回归器、相位分类器、'
        '上升幅度回归器及非上升幅度回归器，共75次回归拟合、25次相位分类拟合，总计100次。'
        '新增GAN和原污染风险gate拟合均为0。15行内层指标、108组外层预测、540行浓度分段、'
        '648行事后阶段诊断齐全。real-only的三个展示种子复用每折同一seed42训练套件。\n\n'
        '先看report/简短汇报.md、完整结果及PNG图；SVG供论文排版。固定对照为original_hgb、'
        'delta_hgb及phase_increment，training_selected按冻结内层规则选择，外层结果不用于选择。'
        '各折选择记录见inner_selection_frozen.json。原主方案与历史结果保留，未替换。\n\n'
        '所有推理输入都是原environment_history26。原base、污染风险gate和混合参数冻结，'
        '只替换tail。增量对照为max(0,lag1+delta预测)；相位分解为'
        'lag1+p×非负上升幅度−(1−p)×非上升幅度，后者限制在[0,lag1]，保证浓度非负。'
        '新tail没有人为设置预测浓度上限；保护标记和原始幅度预测一并保存。\n\n'
        '相位训练标签为当日PM与已观测前日PM的差值是否大于0，非上升包含差值为0。'
        '当日PM、真实增量和真实相位不作为推理输入。相位概率p属于训练样本尾部加权分布，'
        '不是自然频率校准概率。p≥0.5表示分类器的上升类别判断，并不等于重构浓度增量为正；'
        '净增量还同时取决于两种幅度。分类器与幅度专家使用同一原始权重，'
        '专家仅切片对应子集、不重新归一化或做类别平衡。\n\n'
        '真实数据权重沿用flat8：PM>75为8、其余为1，仅在真实样本内归一化至总和Nreal；'
        '每条bootstrap或GAN样本权重保持0.25。合成当日端点保持原float32数值，'
        '历史特征按整数context_id恢复对应真实历史，禁止按合成CSV行序生成滞后。'
        '原GAN的DI/RI物化方向、范围、定义一致性、训练峰值范围及AP准入和精确配额均保持不变。\n\n'
        '本轮是统计增量分解，不是新增物理化学守恒方程，也未创造独立污染事件。'
        '阶段误差按观测rise/fall/unchanged事后分组，不能作为已知推理阶段。'
        '高浓度病例图是事后诊断，不代替完整验证。任务仍为同期环境与截至t−1真实历史下的'
        '当日浓度估计。验证期已经重复用于探索，本轮不构成新盲测，旧测试期未重新评分。\n\n'
        'integrity_audit.json为独立科学核验，report_integrity_audit.json核对图表数据。'
        '审计、报告与打包均不拟合模型。附全部本轮输出、实际CSV、所需旧模型/预测、'
        '合格生成样本、代码及AST本地依赖闭包和交底书。按原工作区目录结构还原；字体未打包。'
        'delivery_manifest.json列出环境版本及逐文件SHA256，清单不记录自身哈希。'
        '外部archive_integrity.json记录ZIP哈希、CRC和逐文件核验结果，不自包含于ZIP。\n',
        encoding='utf-8')

    files = {path.resolve() for path in OUT.rglob('*') if path.is_file()
             and 'delivery' not in path.relative_to(OUT).parts
             and '__pycache__' not in path.parts
             and path.suffix.lower() != '.pdf'}
    files.add(explanation.resolve())
    for path in protected:
        candidate = Path(path).resolve()
        assert candidate.suffix.lower() != '.pdf', 'PDF source cannot enter this archive'
        archive_name(candidate)
        files.add(candidate)
    for name in ('run_phase_increment_20261015.py', 'phase_increment_models.py',
                 'audit_phase_increment_20261015.py', 'report_phase_increment_20261015.py',
                 Path(__file__).name):
        candidate = (ROOT/name).resolve()
        assert candidate.is_file(), str(candidate)
        files.add(candidate)
    python_closure = add_local_python_closure(files)
    disclosure = WORKSPACE/'样本不平衡-专利申请技术交底书0410(2).docx'
    assert disclosure.is_file(), 'Required disclosure document is missing'
    files.add(disclosure.resolve())

    entries = {}
    for path in sorted(files):
        assert path.is_file(), str(path)
        name = archive_name(path)
        assert name not in entries
        assert not name.endswith('/delivery/archive_integrity.json')
        entries[name] = dict(sha256=sha(path), bytes=path.stat().st_size)
    versions = dict(python=platform.python_version())
    for name in ('numpy', 'pandas', 'scikit-learn', 'scipy', 'torch', 'joblib', 'matplotlib'):
        versions[name] = importlib.metadata.version(name)
    manifest = dict(
        date='2026-10-15', total_actual_new_fits=100,
        regressor_fits=75, phase_classifier_fits=25,
        inner_bundles=4, outer_bundles=21,
        new_GAN_fits=0, new_pollution_gate_fits=0,
        inner_metric_rows=15, prediction_sets=108, bin_rows=540, phase_rows=648,
        versions=versions,
        local_python_dependency_files=sorted(archive_name(path) for path in python_closure),
        archive_entry_hashes=entries, manifest_excluded_from_own_hash=True,
        no_fits_by_packager=True)
    manifest_path = delivery/'delivery_manifest.json'
    dump(manifest_path, manifest)
    manifest_name = archive_name(manifest_path)
    with zipfile.ZipFile(partial, 'x', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(files):
            archive.write(path, archive_name(path))
        archive.write(manifest_path, manifest_name)
    with zipfile.ZipFile(partial) as archive:
        names = archive.namelist()
        assert archive.testzip() is None
        assert len(names) == len(entries)+1 and len(names) == len(set(names))
        assert all('\\' not in name and not name.lower().endswith('.pdf') for name in names)
        assert set(names) == set(entries) | {manifest_name}
        assert json.loads(archive.read(manifest_name)) == read(manifest_path)
        for name, row in entries.items():
            payload = archive.read(name)
            assert len(payload) == row['bytes'], name
            assert hashlib.sha256(payload).hexdigest() == row['sha256'], name
    assert all(sha(WORKSPACE/name) == row['sha256'] for name, row in entries.items())
    assert all(sha(path) == digest for path, digest in protected.items())
    partial.rename(ARCHIVE)
    result = dict(
        verified=True, archive=str(ARCHIVE), archive_sha256=sha(ARCHIVE),
        archive_bytes=ARCHIVE.stat().st_size, archive_files=len(entries)+1,
        manifest_hash_entries=len(entries), CRC_passed=True,
        all_SHA256_verified=True, source_files_unchanged=True,
        no_fits_by_packager=True, no_PDFs=True,
        local_python_dependency_file_count=len(python_closure))
    dump(delivery/'archive_integrity.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
