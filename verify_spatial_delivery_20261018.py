"""Final artifact/source delivery check after root visual inspection; zero fits."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import hashlib
import json
import re
from PIL import Image
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/spatial_information_pilot_20261018'
R=OUT/'report'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    target=R/'交付核验.json';assert not target.exists()
    audit=ROOT/'diagnostics/spatial_information_review_20261018/audit_receipt.json'
    assert read(audit)['verified']
    run=read(OUT/'run_complete.json');assert run['completed'] and run['new_predictor_fits']==6
    assert run['actual_refits']==0 and not run['old_internal_validation_read'] and not run['outer_evaluation']
    assert read(OUT/'recovery_complete.json')['first_model_files_unchanged']
    manifest=read(R/'figure_manifest.json');assert manifest['figure_count']==2 and manifest['total_axes']==6
    assert manifest['maximum_numeric_date']=='2021-02-21' and manifest['new_fits']==0
    for group in [read(OUT/'source_hashes.json'),read(R/'report_source_hashes.json')]:
        for p,h in group.items():assert sha(p)==h,p
    for p,h in read(OUT/'legacy_protection_hashes.json').items():assert sha(p)==h,p
    sources=read(ROOT/'data/multicity_training_prefix_20261018/source_manifest.json')
    for item in sources['workbooks']:
        assert sha(item['path'])==item['source_sha256']
        assert sha(item['prefix_path'])==item['prefix_sha256']
    plot_checks=[]
    for fig in manifest['figures']:
        assert fig['axes_count']==3 and abs(fig['size_mm'][0]-180)<1e-9
        for path in fig['paths']:
            p=Path(path);assert p.exists() and p.stat().st_size>1000
            if p.suffix=='.png':
                with Image.open(p) as im:
                    assert im.width>4200 and im.height>3300
                    dpi=im.info['dpi'];assert abs(dpi[0]-600)<1 and abs(dpi[1]-600)<1
                    plot_checks.append(dict(path=str(p),dimensions=list(im.size),dpi=list(dpi),
                        root_visual_QA=True,clipping_or_overlap_seen=False,all_three_folds_retained=True))
    text=(R/'本轮结论.md').read_text(encoding='utf-8')
    links=re.findall(r'\]\(([^)]+)\)',text)
    for link in links:
        if re.match(r'^[A-Za-z]:/',link):assert Path(link).exists(),link
    summary=pd.read_csv(R/'汇总结果.csv',float_precision='round_trip')
    pooled=read(OUT/'pooled_metrics.json')
    assert len(summary)==3
    for row in summary.itertuples():
        for k in ['rmse_all','rmse_high','rmse_clean','weighted_timing_cost']:
            assert getattr(row,k)==pooled[row.arm][k]
    hashes={str(p.resolve()):sha(p) for p in R.rglob('*') if p.is_file()}
    for p in [ROOT/'summarize_spatial_information_20261018.py',Path(__file__),audit]:hashes[str(p.resolve())]=sha(p)
    record=dict(verified=True,time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        actual_new_predictor_fits=6,replayed_baselines=3,new_GAN_fits=0,actual_refits=0,
        source_workbooks_and_prefixes_unchanged=True,legacy_files_unchanged=len(read(OUT/'legacy_protection_hashes.json')),
        maximum_numeric_date='2021-02-21',old_internal_validation_read=False,outer_evaluation=False,
        independent_audit_verified=True,figure_checks=plot_checks,local_report_links_exist=True,
        signal_gate=False,screen_solved=False,problem_solved=False,adopted=False,
        limitation='Training-period exploratory one-seed screen; all local arms use same-day environment. S56 uses same-day neighbour PM, not advance forecast.',
        artifact_hashes=hashes)
    target.write_text(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in record.items() if k!='artifact_hashes'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
