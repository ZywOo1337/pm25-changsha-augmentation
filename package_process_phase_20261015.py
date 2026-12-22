"""Package completed process-phase results with stdlib only and zero fits.

Importing this module performs no file reads, writes, fits, or packaging. The
explicit --package action requires completed independent and report audits and
the root agent's visual inspection of the final figures.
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
OUT = ROOT/'outputs/process_phase_20261015'
ARCHIVE = WORKSPACE/'过程阶段识别与自适应修正_20261015.zip'
FIXED = ('original_hgb', 'phase_mse', 'rise_q75', 'rise_fast4',
         'q75_process_phase', 'old_phase_guarded', 'process_guarded')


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
    return value.get('verified') is True or value.get('status') == 'passed'


def protected_sources(*documents):
    """Merge only the singular source_sha256 maps, rejecting conflicts."""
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
    expected = dict(actual_new_phase_classifier_fits=25,
                    new_inner_classifier_fits=4, new_outer_classifier_fits=21,
                    actual_new_regressor_fits=0, new_base_fits=0,
                    new_GAN_fits=0, new_pollution_gate_fits=0,
                    inner_metric_rows=35, outer_prediction_rows=216,
                    outer_bin_rows=1080, phase_rows=1296,
                    inner_classifier_diagnostic_rows=10,
                    outer_classifier_diagnostic_rows=54)
    assert complete['completed'] is True
    for name, count in expected.items():
        assert complete[name] == count, (name, complete.get(name), count)
    assert complete['no_test_scoring'] is True
    assert complete['only_training_inner_selection'] is True
    assert complete['existing_validation_is_exploratory'] is True
    assert complete['no_incumbent_replacement'] is True
    fits = csv_rows(OUT/'fit_counts.csv')
    assert len(fits) == 25
    assert sum(row['stage'] == 'inner' for row in fits) == 4
    assert sum(row['stage'] == 'outer' for row in fits) == 21
    assert all(int(row['actual_new_classifier_fits']) == 1 for row in fits)
    bundles = {(row['stage'], row['key'], row['folder']) for row in fits}
    assert len(bundles) == 25
    assert sum(row[0] == 'inner' for row in bundles) == 4
    assert sum(row[0] == 'outer' for row in bundles) == 21
    protocol = read(OUT/'protocol_before_fitting.json')
    assert set(protocol['fixed_methods']) == set(FIXED)
    assert len(protocol['raw_input_names']) == 38
    assert len(protocol['base_gate_amplitude_names']) == 26
    assert protocol['new_phase_classifier_names'] == protocol['raw_input_names']
    assert protocol['signed_corrections_retained'] is True
    assert protocol['no_tuned_score_threshold_or_power'] is True
    for filename, count in [('inner_metrics.csv', 35),
                            ('validation_metrics.csv', 216),
                            ('concentration_bin_metrics.csv', 1080),
                            ('phase_metrics.csv', 1296)]:
        rows = csv_rows(OUT/filename)
        assert len(rows) == count, filename
        expected_methods = set(FIXED) if filename == 'inner_metrics.csv' else set(FIXED)|{'training_selected'}
        method_column = 'candidate' if filename == 'inner_metrics.csv' else 'objective'
        assert {row[method_column] for row in rows} == expected_methods, filename
    for filename, count in [('inner_classifier_diagnostics.csv', 10),
                            ('classifier_diagnostics.csv', 54)]:
        rows = csv_rows(OUT/filename)
        assert len(rows) == count, filename
        assert {row['classifier_variant'] for row in rows} == {'history26', 'process38'}, filename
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
    """Read AST imports only; never import ML or experiment dependencies."""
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
    """Reject paths outside the intended workspace and all PDF payloads."""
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
    delivery = OUT/'delivery'
    explanation = delivery/'文件说明.md'
    manifest_path = delivery/'delivery_manifest.json'
    if explanation.exists() or manifest_path.exists():
        raise FileExistsError('Refusing to overwrite an existing delivery explanation or manifest')
    if args.root_visual_confirmed:
        dump(OUT/'report/root_visual_review.json', dict(
            passed=True, root_confirmed=True, figure_sha256=figure_hashes,
            all_seven_fixed_controls_preserved=True,
            axis_ranges_cover_all_points=True,
            no_crop_overlap_or_adjusted_observations=True))
    visual = read(OUT/'report/root_visual_review.json')
    assert visual['passed'] and visual['root_confirmed']
    assert visual['figure_sha256'] == figure_hashes

    delivery.mkdir(exist_ok=True)
    explanation.write_text(
        '# 过程阶段识别与自适应修正\n\n'
        '2026-10-15完成25次新阶段分类器拟合：内层4次、外层21次。'
        '本轮新增回归、上升/非升幅度专家、基础分支、污染风险gate和GAN拟合均为0。'
        '35行内层指标、216组外层预测、1080行浓度分段、1296行事后阶段诊断齐全；'
        '另有10行内层及54行外层分类诊断。real-only三个展示种子复用每折同一seed42新分类器。\n\n'
        '先看report/简短汇报.md、完整结果及PNG图；SVG供论文排版。'
        '七项固定对照为original_hgb、phase_mse、rise_q75、rise_fast4、'
        'q75_process_phase、old_phase_guarded、process_guarded；另保留training_selected。'
        '选择只依据运行前固定的两个更早年度内层规则，外层结果不用于选择，'
        '也不根据外层结果重新设置概率阈值或幂次。原正式方案没有替换。\n\n'
        '序列化模型接收38列原始输入。只有新增阶段分类器使用全部process38输入；'
        '原基础分支、污染风险gate、全部上升和非升幅度专家、原相位分类器仍只接收原history26。'
        '新增12列过程特征沿用既有add_process，从当前环境驱动与严格对齐的真实历史计算。'
        '当日真实PM、真实增量和真实阶段均不作为推理输入。任务仍为同期环境和截至t−1观测历史下的当日浓度估计。\n\n'
        'q75_process_phase只把冻结q75相位重构中的p26换为p38：'
        'tail=lag1+p×非负上升幅度−(1−p)×非升幅度，非升幅度限制在[0,lag1]；'
        '再用冻结的base与污染混合参数合成浓度。'
        'old_phase_guarded=original+p26×(old_rise_q75−original)，为0拟合匹配收缩参照；'
        'process_guarded=original+p38×(q75_process_phase−original)。'
        '正负修正均保留，没有只上调、按观测选方向或事后移动散点。'
        '上述重复阶段分数门控是统计修正策略，不是条件期望恒等式。\n\n'
        '阶段分类目标为训练PM_t>观测lag1；相等属于非升类。'
        '真实权重为flat8：PM>75取8、其余取1，仅在真实样本内归一化至总和Nreal；'
        '每条bootstrap或GAN行权重始终0.25。新旧阶段概率均对应训练尾部加权分布，'
        '不能称为自然频率校准概率。AUC、Brier和log-loss仅为固定验证诊断。\n\n'
        '全部幅度专家冻结，因此改变阶段概率仍受现有幅度端点限制，'
        '不能凭分类改进创造幅度端点以外的新峰。guarded输出在原模型与对应相位模型的两个浓度端点之间。'
        '本轮不设人为预测浓度上限；这些模型端点限制不能称为物理浓度上限。\n\n'
        '合成当日端点保持原float32数值，历史按整数context_id恢复对应真实历史，'
        '禁止按合成CSV行顺序生成滞后。原GAN的DI/RI物化方向、范围、定义一致性、'
        '训练峰值范围、AP准入和精确配额均保持。过程输入是统计驱动或代理，'
        '没有新增独立污染事件或新增物理化学守恒方程。事后rise/fall/unchanged分组含当前观测，'
        '仅用于诊断，不能作为已知推理阶段或据此调阈值。\n\n'
        '验证期已经反复查看，本轮属于探索性比较，不构成新的独立盲测；旧测试期未重新评分。'
        '峰值病例图不替代全部日期验证，须同时检查普通日误差及伪峰。\n\n'
        'integrity_audit.json为独立科学核验，report_integrity_audit.json另核对图表数据。'
        'source_integrity_after.json与两个审计的单数字段source_sha256保护并集合并核验，'
        '重复来源哈希须完全一致。审计、报告及打包均不拟合模型。'
        '包含本轮全部非delivery输出、实际CSV、所需旧模型和预测、合格生成数据、'
        '五份主脚本与AST本地依赖闭包及交底书；按原工作区目录结构还原，字体未打包，不含PDF。\n\n'
        'delivery_manifest.json记录环境版本及逐文件SHA256，清单不记录自身哈希。'
        '外置archive_integrity.json记录ZIP整体哈希、CRC与逐文件核验结果，不自包含于ZIP。\n',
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
    for name in ('run_process_phase_20261015.py', 'process_phase_models.py',
                 'audit_process_phase_20261015.py', 'report_process_phase_20261015.py',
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
        date='2026-10-15', total_actual_new_fits=25,
        phase_classifier_fits=25, inner_fits=4, outer_fits=21,
        regressor_fits=0, rise_expert_fits=0, nonrise_expert_fits=0,
        base_fits=0, new_GAN_fits=0, new_pollution_gate_fits=0,
        inner_bundles=4, outer_bundles=21,
        inner_metric_rows=35, prediction_sets=216, bin_rows=1080, phase_rows=1296,
        inner_classifier_diagnostic_rows=10, outer_classifier_diagnostic_rows=54,
        raw_input_columns=38, frozen_base_gate_amplitude_columns=26,
        fixed_methods=list(FIXED), protected_source_count=len(protected),
        versions=versions,
        local_python_dependency_files=sorted(archive_name(path) for path in python_closure),
        archive_entry_hashes=entries, manifest_excluded_from_own_hash=True,
        no_fits_by_packager=True)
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
