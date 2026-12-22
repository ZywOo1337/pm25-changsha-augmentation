"""Package the completed rise-amplitude comparison without importing ML code.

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
OUT = ROOT/'outputs/rise_amplitude_20261015'
DIAGNOSTICS = ROOT/'diagnostics/rise_amplitude_design_20261015'
ARCHIVE = WORKSPACE/'上升幅度专项优化_20261015.zip'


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
        mapping = document['source_sha256']
        if not isinstance(mapping, dict) or not mapping:
            raise TypeError('source_sha256 must be a nonempty path-to-SHA256 map')
        for path, digest in mapping.items():
            if (not isinstance(digest, str) or len(digest) != 64
                    or any(character not in '0123456789abcdef' for character in digest)):
                raise ValueError(f'Invalid protected source hash: {path}')
            resolved = str(Path(path).resolve())
            if resolved in protected and protected[resolved] != digest:
                raise AssertionError(f'Conflicting protected source hashes: {path}')
            protected[resolved] = digest
    return protected


def check_complete():
    complete = read(OUT/'experiment_complete.json')
    expected = dict(actual_new_regressor_fits=50,
                    new_inner_fits=8, new_outer_fits=42,
                    new_phase_classifier_fits=0, new_nonrise_fits=0,
                    new_base_fits=0, new_GAN_fits=0, new_pollution_gate_fits=0,
                    threshold_metadata_computations=7,
                    inner_metric_rows=20, outer_prediction_rows=135,
                    outer_bin_rows=675, phase_rows=810)
    assert complete['completed'] is True
    for name, count in expected.items():
        assert complete[name] == count, (name, complete.get(name), count)
    assert complete['no_test_scoring'] is True
    assert complete['only_training_inner_selection'] is True
    assert complete['existing_validation_is_exploratory'] is True
    assert complete['no_incumbent_replacement'] is True
    fits = csv_rows(OUT/'fit_counts.csv')
    assert len(fits) == 50
    assert {row['candidate'] for row in fits} == {'rise_q75','rise_fast4'}
    assert sum(row['stage'] == 'inner' for row in fits) == 8
    assert sum(row['stage'] == 'outer' for row in fits) == 42
    assert all(sum(row['candidate'] == candidate for row in fits) == 25
               for candidate in ('rise_q75','rise_fast4'))
    assert all(int(row['actual_new_fits']) == 1 for row in fits)
    bundles = {(row['stage'],row['key'],row['folder']) for row in fits}
    assert len(bundles) == 25
    assert sum(row[0] == 'inner' for row in bundles) == 4
    assert sum(row[0] == 'outer' for row in bundles) == 21
    for stage,key,folder in bundles:
        members = [row for row in fits if
                   (row['stage'],row['key'],row['folder']) == (stage,key,folder)]
        assert len(members) == 2
        assert {row['candidate'] for row in members} == {'rise_q75','rise_fast4'}
    thresholds = read(OUT/'training_thresholds.json')
    assert len(thresholds) == 7
    assert len({row['train_end'] for row in thresholds}) == 5
    assert all(row['quantile'] == .90 and row['method'] == 'linear'
               and row['comparison'] == '>='
               and row['only_real_eligible_training_endpoints'] is True
               for row in thresholds)
    fixed = {'original_hgb','phase_mse','rise_q75','rise_fast4'}
    for filename, count in [('inner_metrics.csv', 20),
                            ('validation_metrics.csv', 135),
                            ('concentration_bin_metrics.csv', 675),
                            ('phase_metrics.csv', 810)]:
        rows = csv_rows(OUT/filename)
        assert len(rows) == count, filename
        expected_methods = fixed if filename == 'inner_metrics.csv' else fixed|{'training_selected'}
        method_column = 'candidate' if filename == 'inner_metrics.csv' else 'objective'
        assert {row[method_column] for row in rows} == expected_methods, filename
    scientific = read(OUT/'integrity_audit.json')
    report = read(OUT/'report/report_integrity_audit.json')
    assert audit_passed(scientific), 'Independent scientific audit must pass'
    assert audit_passed(report), 'Report audit must pass'
    integrity = read(OUT/'source_integrity_after.json')
    assert integrity['unchanged'] is True
    diagnostic = read(DIAGNOSTICS/'inventory_audit.json')
    assert diagnostic['actual_new_fits'] == 0
    assert diagnostic['source_files'] == 68
    assert diagnostic['source_files_unchanged'] is True
    assert len(diagnostic['source_sha256']) == 68
    protected = protected_sources(integrity, scientific, report, diagnostic)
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
    assert len(figures) == len(vectors) == 3
    assert {path.stem for path in figures} == {path.stem for path in vectors}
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
            all_four_fixed_controls_preserved=True,
            axis_ranges_cover_all_points=True,
            no_crop_overlap_or_adjusted_observations=True))
    visual = read(OUT/'report/root_visual_review.json')
    assert visual['passed'] and visual['root_confirmed']
    assert visual['figure_sha256'] == figure_hashes

    delivery = OUT/'delivery'
    delivery.mkdir(exist_ok=True)
    explanation = delivery/'文件说明.md'
    explanation.write_text(
        '# 上升幅度专项优化\n\n'
        '2026-10-15完成50次新上升幅度回归拟合：内层8次、外层42次。'
        '4个内层训练前缀及21套外层实际训练输入各拟合固定rise_q75与rise_fast4两种专家。'
        '新相位分类器、非上升专家、基础分支、污染风险gate和GAN拟合均为0。'
        '7次阈值元数据计算涉及5个唯一截止日期，不能计为回归拟合。'
        '20行内层指标、135组外层预测、675行浓度分段、810行事后阶段诊断齐全。'
        'real-only三个展示种子复用每折同一seed42上升专家。\n\n'
        '先看report/简短汇报.md、完整结果及PNG图；SVG供论文排版。'
        '固定对照为original_hgb、phase_mse、rise_q75、rise_fast4；training_selected依据'
        '运行前固定的内层规则选择，外层结果不用于选择。'
        'phase_mse为既有0拟合参照，不代表新增完整阶段模型。'
        '各折选择记录见inner_selection_frozen.json；原正式方案没有替换。\n\n'
        '原26列输入、原base、污染风险gate、混合参数、既有相位分类器与非上升幅度专家冻结。'
        '相位重构沿用lag1+p×非负上升幅度−(1−p)×非上升幅度，'
        '非上升幅度限制在[0,lag1]；新tail不设人为预测浓度上限。'
        '当日真实PM、增量、真实阶段及快升标记均不作为推理输入。'
        '冻结的相位概率属于原训练尾部加权分布，不是自然频率校准概率。'
        '改变上升专家损失或权重后，概率和专家也不再对应同一个条件均值分布。\n\n'
        'rise_q75只在真实及生成的正增量行拟合加权条件增量的0.75分位数，'
        '保留原样本权重；最终混合浓度不是0.75分位数，也不保证无偏或残差两侧各半。'
        'HGB的L2参数仍为1，但sklearn分位数叶节点线搜索不使用L2，'
        '不能宣称两种损失具有完全相同的有效正则化。\n\n'
        'rise_fast4只按真实训练正增量的未加权线性q90定义快升，比较符号为>=。'
        '对应真实快升行先乘4，再将全部真实正增量行一起缩放，保持原真实上升分支的绝对权重总量。'
        '真实非上升日权重不变，所有bootstrap或GAN行仍每条0.25，不放大生成快升行。'
        '原真实权重为flat8：PM>75为8、其余为1，仅在真实样本内归一化至总和Nreal。'
        '具体归一因子与前后质量见fitted_rises/training_audit.json。\n\n'
        '合成当日端点保持原float32数值，历史按整数context_id恢复对应真实历史；'
        '禁止按合成CSV行顺序生成滞后。原GAN的DI/RI物化方向、范围、定义一致性、'
        '训练峰值范围、AP准入和精确配额均保持。'
        '本轮只是上升幅度的统计尾部或代价倾斜，没有新增独立污染事件，'
        '也不是新增物理化学守恒方程。事后rise/fall/unchanged和快升分组仅用于诊断，'
        '不能作为已知推理阶段或据此调阈值。\n\n'
        '任务仍为同期环境与截至t−1真实历史下的当日浓度估计。'
        '验证期已被反复用于探索，本轮不构成新盲测；旧测试期未重新评分。'
        '峰值病例图不替代全部日期验证，必须同时检查普通日误差与伪峰。\n\n'
        'integrity_audit.json为独立科学核验，report_integrity_audit.json另核对图表数据。'
        'diagnostics/rise_amplitude_design_20261015包含运行前0拟合样本清单，'
        '其68个来源文件与科学审计、报告审计的source_sha256保护并集合并核验。'
        '审计、报告及打包均不拟合模型。附本轮全部非delivery输出、实际CSV、'
        '所需旧模型/预测、合格生成数据、代码及AST本地依赖闭包和交底书。'
        '按原工作区目录结构还原，字体未打包，不含PDF。\n\n'
        'delivery_manifest.json记录环境版本及逐文件SHA256，清单不记录自身哈希。'
        '外置archive_integrity.json记录ZIP整体哈希、CRC与逐文件核验结果，不自包含于ZIP。\n',
        encoding='utf-8')

    files = {path.resolve() for path in OUT.rglob('*') if path.is_file()
             and 'delivery' not in path.relative_to(OUT).parts
             and '__pycache__' not in path.parts
             and path.suffix.lower() != '.pdf'}
    files.update(path.resolve() for path in DIAGNOSTICS.rglob('*')
                 if path.is_file() and '__pycache__' not in path.parts
                 and path.suffix.lower() != '.pdf')
    files.add(explanation.resolve())
    for path in protected:
        candidate = Path(path).resolve()
        assert candidate.suffix.lower() != '.pdf', 'PDF source cannot enter this archive'
        archive_name(candidate)
        files.add(candidate)
    for name in ('run_rise_amplitude_20261015.py', 'rise_amplitude_models.py',
                 'audit_rise_amplitude_20261015.py', 'report_rise_amplitude_20261015.py',
                 'diagnose_rise_amplitude_design_20261015.py',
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
        date='2026-10-15', total_actual_new_fits=50,
        regressor_fits=50, inner_fits=8, outer_fits=42,
        phase_classifier_fits=0, nonrise_expert_fits=0, base_fits=0,
        inner_bundles=4, outer_bundles=21,
        new_GAN_fits=0, new_pollution_gate_fits=0,
        threshold_metadata_computations=7, unique_threshold_cutoffs=5,
        inner_metric_rows=20, prediction_sets=135, bin_rows=675, phase_rows=810,
        fixed_methods=['original_hgb','phase_mse','rise_q75','rise_fast4'],
        protected_source_count=len(protected),
        diagnostic_source_file_count=68,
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
