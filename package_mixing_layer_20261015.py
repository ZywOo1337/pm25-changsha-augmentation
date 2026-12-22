"""Package the completed mixing-layer representation experiment, without fits."""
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
OUT = ROOT/'outputs/mixing_layer_20261015'
ARCHIVE = WORKSPACE/'混合层稀释代理对照_20261015.zip'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def dump(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--package',action='store_true')
    parser.add_argument('--root-visual-confirmed',action='store_true')
    args=parser.parse_args()
    complete=read(OUT/'experiment_complete.json')
    assert complete['completed'] and complete['actual_new_regressor_fits']==25
    assert complete['new_inner_tail_fits']==4 and complete['new_outer_tail_fits']==21
    assert complete['new_GAN_fits']==complete['new_gate_fits']==0
    assert complete['outer_prediction_rows']==135 and complete['outer_bin_rows']==675 and complete['phase_rows']==810
    assert complete['boundary_metadata_computations']==7
    assert complete['no_test_scoring'] and not complete['old_incumbents_replaced']
    assert read(OUT/'integrity_audit.json')['verified']
    assert read(OUT/'report/report_integrity_audit.json')['status']=='passed'
    if not args.package:
        print(json.dumps(dict(ready=True,archive=str(ARCHIVE),new_fits_by_packager=0),ensure_ascii=False))
        return
    partial=ARCHIVE.with_suffix('.zip.partial')
    if ARCHIVE.exists() or partial.exists():
        raise FileExistsError('Refusing to overwrite a delivery or partial archive')
    figures=sorted((OUT/'report/figures').glob('*.png'))
    assert len(figures)==3
    hashes={path.name:sha(path) for path in figures}
    if args.root_visual_confirmed:
        dump(OUT/'report/root_visual_review.json',dict(passed=True,root_confirmed=True,
            figure_sha256=hashes,all_four_fixed_controls_preserved=True,
            axis_ranges_cover_all_points=True,no_crop_overlap_or_adjusted_observations=True))
    visual=read(OUT/'report/root_visual_review.json')
    assert visual['passed'] and visual['root_confirmed'] and visual['figure_sha256']==hashes
    delivery=OUT/'delivery'; delivery.mkdir(exist_ok=True)
    explanation=delivery/'文件说明.md'
    explanation.write_text(
        '# 混合层稀释代理对照\n\n'
        '2026-10-15完成25次新HGB尾部拟合：内层4次、外层21次；新增GAN与风险分类器拟合为0。'
        '记录7次训练前缀数值边界计算（5个唯一截止日期）。135组外层预测、675行浓度分段、810行阶段诊断齐全。\n\n'
        '先看report/简短汇报.md及三张PNG，SVG可用于排版。新尾部在原26列基础上增加BLH_lag1、'
        'log_H_ratio与PM_dilution_proxy，共29列；序列化模型的原始推理输入为26列加真实前日BLH，共27列，'
        '模型内部用已冻结边界构造29列。旧base/gate始终读取原26列。\n\n'
        '混合层高度floor及比值min/max只从当前完整真实训练前缀计算，包含首7天上下文。'
        '合成当日BLH保留原float32生成值，前日BLH按context_id-1取真实历史；不改原始生成字段。'
        '零生成高度时raw比值无定义，CSV为空且defined标记为False；数值保护后的输入有限。'
        '新tail只设非负下限，不设预测上限。全部floor和比值截断记录另存。\n\n'
        '仅mixing_hgb参与训练内选择。proxy_routed和proxy_unrouted是0拟合机制近似对照，'
        '不作为候选选择。后者同折各数据臂/种子的预测相同，0SD和0GAN增量是定义所致。'
        '三个折均未通过采用门槛，training_selected复用原HGB；原主方案未替换。\n\n'
        '阶段rise/fall/unchanged按观测PM_t与昨日PM的差值事后分组，只用于评价，不能当作已知推理阶段。'
        '峰值±5天图是事后病例说明，不能代替完整验证。物化方向、范围、定义一致性及AP准入沿用原GAN规则，'
        '混合层比值只是日尺度代理，不是闭合质量收支或新增化学守恒。\n\n'
        'integrity_audit.json独立重建输入、权重、边界、全部29列HGB分箱、GAN物化及AP、选择、预测和指标。'
        'report_integrity_audit.json另行核对图表数据。审计和打包均不拟合模型。'
        '原实验草案保留运行前原文，其“未运行”字样是历史状态；实际完成情况以本轮experiment_complete.json为准。\n\n'
        '附实际CSV、所需旧模型/预测、原生成样本、全部新模型和结果、代码依赖及交底书；'
        '环境版本与逐文件SHA256见delivery_manifest.json。按原工作区目录结构还原，字体未打包。'
        '验证期已经多次用于探索，本轮没有新盲测，旧测试期未重新评分。\n',encoding='utf-8')
    files={path.resolve() for path in OUT.rglob('*') if path.is_file()
           and 'delivery' not in path.relative_to(OUT).parts and '__pycache__' not in path.parts}
    files.add(explanation.resolve())
    source_map=read(OUT/'source_integrity_after.json')['source_sha256']
    protected=dict(source_map)
    for audit_path in (OUT/'integrity_audit.json',OUT/'report/report_integrity_audit.json'):
        for path,digest in read(audit_path).get('source_sha256',{}).items():
            assert path not in protected or protected[path]==digest,path
            protected[path]=digest
    for path,digest in protected.items():
        assert sha(path)==digest,path
        files.add(Path(path).resolve())
    for name in ('run_mixing_layer_20261015.py','mixing_layer_models.py',
                 'audit_mixing_layer_20261015.py','report_mixing_layer_20261015.py',Path(__file__).name):
        files.add((ROOT/name).resolve())
    pending=[path for path in files if path.suffix=='.py']; visited=set()
    while pending:
        path=pending.pop()
        if path in visited:
            continue
        visited.add(path)
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8-sig'))):
            names=[alias.name for alias in node.names] if isinstance(node,ast.Import) else (
                [node.module] if isinstance(node,ast.ImportFrom) and node.module else [])
            for name in names:
                local=ROOT/(name.split('.')[0]+'.py')
                if local.is_file() and local.resolve() not in files:
                    files.add(local.resolve()); pending.append(local.resolve())
    disclosure=WORKSPACE/'样本不平衡-专利申请技术交底书0410(2).docx'
    if disclosure.is_file():
        files.add(disclosure.resolve())
    entries={}
    for path in sorted(files):
        assert path.is_file(),str(path)
        name=path.relative_to(WORKSPACE.resolve()).as_posix()
        assert '\\' not in name and '..' not in Path(name).parts and not name.startswith('/')
        entries[name]=dict(sha256=sha(path),bytes=path.stat().st_size)
    versions={'python':platform.python_version()}
    for name in ('numpy','pandas','scikit-learn','scipy','torch','joblib','matplotlib'):
        versions[name]=importlib.metadata.version(name)
    manifest=dict(date='2026-10-15',HGB_fits=25,inner_fits=4,outer_fits=21,new_GAN_fits=0,new_gate_fits=0,
        boundary_computations=7,unique_boundary_cutoffs=5,prediction_sets=135,bin_rows=675,phase_rows=810,
        versions=versions,archive_entry_hashes=entries,manifest_excluded_from_own_hash=True)
    manifest_path=delivery/'delivery_manifest.json'; dump(manifest_path,manifest)
    manifest_name=manifest_path.relative_to(WORKSPACE).as_posix()
    with zipfile.ZipFile(partial,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for path in sorted(files):
            archive.write(path,path.relative_to(WORKSPACE).as_posix())
        archive.write(manifest_path,manifest_name)
    with zipfile.ZipFile(partial) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist())==len(entries)+1
        assert all('\\' not in name for name in archive.namelist())
        assert json.loads(archive.read(manifest_name))==read(manifest_path)
        for name,row in entries.items():
            assert hashlib.sha256(archive.read(name)).hexdigest()==row['sha256'],name
    assert all(sha(WORKSPACE/name)==row['sha256'] for name,row in entries.items())
    partial.rename(ARCHIVE)
    result=dict(verified=True,archive=str(ARCHIVE),archive_sha256=sha(ARCHIVE),
        archive_bytes=ARCHIVE.stat().st_size,archive_files=len(entries)+1,manifest_hash_entries=len(entries),
        CRC_passed=True,all_SHA256_verified=True,source_files_unchanged=True,no_fits_by_packager=True)
    dump(delivery/'archive_integrity.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
