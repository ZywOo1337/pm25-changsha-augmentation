"""Deliver all project source/configuration faithfully; no model execution."""
from pathlib import Path
from datetime import datetime
import ast,collections,hashlib,json,os,subprocess,zipfile

ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'代码交付_20261022'
OUT.mkdir(exist_ok=True)
ARCHIVE=OUT/'PM25实验完整源码_20261022.zip'
SKIP={'.git','__pycache__','node_modules','.pytest_cache','.mypy_cache','.ruff_cache'}
CODE={'.py','.ps1','.bat','.cmd','.sh','.ipynb','.r','.m','.js','.mjs','.ts','.tsx','.html','.css','.toml','.yaml','.yml','.ini','.cfg'}
META_WORDS=['protocol','config','environment','preprocessing','derivation']
LATEST='outputs/patent_oof_residual_shrink_20261021/'
LATEST_FILES={'adoption_decision.json','independent_verification.json','completion.json','delivery_verification.json','alphas.json','coefficients_frozen_before_evaluation.json'}

def digest(blob):return hashlib.sha256(blob).hexdigest()
def include(p,rel):
    n=p.name.lower();ext=p.suffix.lower()
    if ext in CODE:return 'source'
    if ext in {'.md','.rst'}:return 'documentation'
    if n.startswith(('requirements','environment')) and ext=='.txt':return 'dependencies'
    if n in {'license','license.txt','copying','makefile','.gitignore'}:return 'project_metadata'
    if ext=='.json' and (len(rel.parts)==1 or rel.parts[0] in {'configs','tests'} or any(w in n for w in META_WORDS)):
        return 'configuration_or_protocol'
    if rel.as_posix().startswith(LATEST) and n in LATEST_FILES:return 'latest_verification_metadata'
    return None

def runtime_record(executable):
    code="""import importlib.metadata as m,json,sys
names=['numpy','pandas','scipy','scikit-learn','torch','joblib','threadpoolctl','matplotlib','openpyxl','statsmodels','requests','python-docx','pypdf','pypdfium2']
versions={}
for name in names:
    try:versions[name]=m.version(name)
    except m.PackageNotFoundError:versions[name]=None
print(json.dumps({'python':sys.version,'executable':sys.executable,'packages':versions}))
"""
    try:
        r=subprocess.run([executable,'-c',code],capture_output=True,text=True,timeout=40)
        if r.returncode==0:return json.loads(r.stdout)
        return {'executable':executable,'error':r.stderr[-500:]}
    except Exception as e:return {'executable':executable,'error':str(e)}

def main():
    selected=[]
    for base,dirs,files in os.walk(ROOT):
        dirs[:]=[n for n in dirs if n not in SKIP and not n.startswith(('.venv','venv'))]
        for name in files:
            p=Path(base)/name;rel=p.relative_to(ROOT);kind=include(p,rel)
            if kind:selected.append((p,rel,kind))
    selected.sort(key=lambda x:x[1].as_posix())
    assert selected and any(rel.as_posix()=='run_patent_oof_shrink_20261021.py' for _,rel,_ in selected)
    count=collections.Counter();manifest=[];extra={}
    envs=[runtime_record(p) for p in ['D:/anaconda/python.exe','D:/anaconda/envs/myproject/python.exe',
        'C:/Users/Public/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe']]
    extra['PACKING_ENVIRONMENTS.json']=json.dumps({'meaning':'Packaging-time versions, not an assertion of every historical fitting environment','runtimes':envs},ensure_ascii=False,indent=2).encode('utf-8')
    core=next(x for x in envs if x['executable'].replace('\\','/').lower()=='d:/anaconda/envs/myproject/python.exe')
    pins=['# Latest checkpoint-compatible training core; report generation has separate dependencies.']
    pins += [f'{n}=={core["packages"][n]}' for n in ['numpy','pandas','scipy','scikit-learn','torch','joblib','threadpoolctl','matplotlib'] if core.get('packages',{}).get(n)]
    extra['requirements_latest_core_lock.txt']=('\n'.join(pins)+'\n').encode('utf-8')
    readme='''# PM25实验源码交付说明

打包日期：2026年10月22日。此包是当前工程的完整源码、配置与协议快照，不是数据和模型文件的备份。

## 当前状态

最新完成的主线为“当天长沙浓度估计”，使用两邻城同日PM及当天环境，不能作为提前一天预报的成果。用户最新明确要求提前预测；向提前预报的改造尚未实施，也未为此新训练模型。本次按用户要求暂停改造，仅打包现有代码。

## 文件位置

- pm25_experiment/：保留原有相对目录结构，根目录源码、configs、tests、历史代码快照、诊断和作图代码均在其中。
- pm25_experiment/outputs/*/code_snapshot/：各阶段保存的历史源码，原样保留；不保证每个旧实验等同于当前实现。
- pm25_experiment/outputs/*/*protocol*.json 等：原训练协议和配置。
- SOURCE_MANIFEST.json：每个原始文件的路径、大小和SHA256。
- PACKING_ENVIRONMENTS.json：打包时读取的各Python环境版本；不代表所有历史训练都使用同一个环境。
- requirements_latest_core_lock.txt：最近一轮检查点兼容环境的核心依赖版本；原requirements.txt仍原样保留。

## 建议先阅读的当前入口

1. aligned_reference_pipeline_20261021.py：统一日参考、时间边界、同日输入和分段评价。
2. run_patent_aligned_reference_20261021.py：AP、条件GAN、物化损失、生成库验收及外层估计器。
3. repair_quota_allocation_20261021.py：同类候选配额补缺、父样本权重及回退。
4. run_patent_oof_shrink_20261021.py：真实样本训练内时间留出校准，复用此前外层模型和生成库。
5. audit_patent_oof_shrink_20261021.py：独立模型/指标重放核验。
6. report_patent_oof_shrink_20261021.py、build_latest_report_figures_20261021.py：最新图表。
7. patent_regional_gan_20261020.py、physics.py、pm25_evaluation.py：生成器、物化约束及评价基础模块。

这些入口依赖前阶段的数据、生成库及已训练模型，不能只运行最后一个脚本完成从零复现。源程序仍保留原工程路径及输出目录约束；没有为本次交付悄悄改成新的算法或路径。历史README及CURRENT_PIPELINE按原样保留，其中旧阶段说明应结合日期和对应协议阅读。

## 运行与依赖

最近一轮模型环境为 D:/anaconda/envs/myproject/python.exe，scikit-learn 1.7.2、NumPy 2.3.4。旧模型反序列化需要匹配环境。建议在独立环境中安装requirements_latest_core_lock.txt并按需补充文档、表格、PDF依赖；报告生成在单独的文档运行环境中完成。PACKING_ENVIRONMENTS.json列明各环境实际可用包。

示例命令仅说明入口，不是从源码包开箱即跑的承诺：

```powershell
& 'D:/anaconda/envs/myproject/python.exe' './run_patent_oof_shrink_20261021.py'
```

运行前必须准备脚本引用的输入，并使用新输出目录；不要覆盖已完成的原始结果。尚未执行本次代码包中的任何训练脚本。

## 另需准备的运行文件

- 原数据及 data/archived_day_reference_v1_20261021/、data/multicity_training_prefix_20261018/ 等数据目录。
- 前阶段的模型权重、joblib/pt/pth检查点、合成库、训练中间表及模型复用账本。
- 作图脚本对应的完整预测CSV和结果表；文档脚本引用的图片与文档渲染依赖。

本包不含上述数据表和模型二进制文件，也不含虚拟环境、缓存、训练日志和图像成品；打包它们属于完整工程备份，不属于本次源码交付。源程序以及协议中对这些文件的原始引用均保留。

## 核验

压缩包完成后检查所有条目的CRC及SHA256，并核对原文件未变。仅进行打包核验，不把“压缩包完整”表述为全部历史实验已重新运行通过。
'''
    extra['START_HERE_交付说明.md']=readme.encode('utf-8')
    with zipfile.ZipFile(ARCHIVE,'w',zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
        for p,rel,kind in selected:
            blob=p.read_bytes();arc='pm25_experiment/'+rel.as_posix();z.writestr(arc,blob)
            manifest.append({'path':arc,'bytes':len(blob),'sha256':digest(blob),'kind':kind});count[kind]+=1
        summary={'created_local':'2026-10-22','source_root':str(ROOT),'new_training':0,'source_files':len(manifest),'kind_counts':dict(count),'source_bytes':sum(x['bytes'] for x in manifest),'files':manifest}
        extra['SOURCE_MANIFEST.json']=json.dumps(summary,ensure_ascii=False,indent=2).encode('utf-8')
        for name,blob in extra.items():z.writestr(name,blob)
    with zipfile.ZipFile(ARCHIVE) as z:
        assert z.testzip() is None
        for row in manifest:assert digest(z.read(row['path']))==row['sha256']
        for name,blob in extra.items():assert z.read(name)==blob
        assert len(z.namelist())==len(manifest)+len(extra)
    for p,rel,kind in selected:
        row=next(x for x in manifest if x['path']=='pm25_experiment/'+rel.as_posix())
        assert digest(p.read_bytes())==row['sha256']
    archive_sha=digest(ARCHIVE.read_bytes())
    (OUT/(ARCHIVE.name+'.sha256')).write_text(archive_sha+'  '+ARCHIVE.name+'\n',encoding='utf-8')
    (OUT/'先读我_源码包说明.md').write_text(readme,encoding='utf-8')
    receipt={'archive':str(ARCHIVE),'bytes':ARCHIVE.stat().st_size,'sha256':archive_sha,'original_files':len(manifest),'archive_entries':len(manifest)+len(extra),'kind_counts':dict(count),'all_crc_checks_passed':True,'all_sha256_checks_passed':True,'original_sources_unchanged':True,'new_training':0,'data_and_model_binaries_included':False}
    (OUT/'打包核验.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(receipt,ensure_ascii=False))

if __name__=='__main__':main()
