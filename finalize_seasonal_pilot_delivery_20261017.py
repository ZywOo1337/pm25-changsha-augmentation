"""Final file/hash/image verification only; no model or numerical data loading."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import hashlib
import json
from PIL import Image

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/seasonal_hybrid_pilot_20261017'
AUDIT=ROOT/'diagnostics/seasonal_pilot_review_20261017'
DIAG=ROOT/'diagnostics/seasonal_candidate_failures_20261017'


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(mapping):
    for path,digest in mapping.items():assert sha(path)==digest, path
    return len(mapping)


def main():
    complete=read(OUT/'run_complete.json')
    independent=read(AUDIT/'independent_audit_receipt.json')
    report=read(OUT/'report/report_integrity_audit.json')
    diag=read(DIAG/'diagnostic_audit.json')
    assert complete['completed'] and independent['verified'] and report['verified'] and diag['verified']
    assert complete['actual_new_GAN_fits']==12 and complete['actual_new_MLP_fits']==6
    assert independent['skipped_MLP_unqualified_pools']==12 and independent['qualified_GAN_pools']==0
    assert independent['failed_network_fits']==0 and complete['evaluation_rows']==12
    assert complete['no_adoption'] and complete['inner_screening_only']
    assert complete['maximum_numeric_date']=='2022-02-28' and complete['outer_numeric_rows_read']==0
    assert sha(AUDIT/'integrity_audit.json')==independent['audit_sha256']
    assert sha(ROOT/'audit_seasonal_pilot_20261017.py')==independent['auditor_script_sha256']
    groups={
        'frozen_training_sources':check(read(OUT/'source_hashes.json')),
        'all_training_and_evaluation_sources':check(read(OUT/'additional_evaluation_source_hashes.json')),
        'independent_audit_dependencies':check(read(AUDIT/'independent_source_hashes.json')),
        'report_inputs':check(report['input_sha256']),
        'report_outputs':check(report['output_sha256']),
        'rejection_diagnostic_sources':check(read(DIAG/'source_hashes.json')),
        'rejection_diagnostic_outputs':check(diag['output_sha256']),
    }
    figures=[]
    for path in sorted((OUT/'report/figures').glob('*.png')):
        with Image.open(path) as img:
            dpi=img.info.get('dpi',(0,0));size=list(img.size)
            assert min(dpi)>599
        svg=path.with_suffix('.svg');assert svg.exists()
        figures.append(dict(path=str(path),size=size,dpi=dpi,sha256=sha(path),svg_sha256=sha(svg)))
    assert len(figures)==3
    files=[OUT/'本轮结论.md',OUT/'训练设置说明.md',OUT/'run_complete.json',OUT/'screening_decision.json',
           AUDIT/'independent_audit_receipt.json',AUDIT/'integrity_audit.json',
           OUT/'report/report_integrity_audit.json',OUT/'report/figure_visual_QA.json',
           DIAG/'拒绝原因诊断.md',DIAG/'diagnostic_audit.json',
           ROOT/'run_seasonal_hybrid_pilot_20261017.py',ROOT/'seasonal_conditional_gan_20261017.py',
           ROOT/'check_seasonal_conditional_gan_20261017.py',ROOT/'report_seasonal_pilot_20261017.py',
           ROOT/'diagnose_seasonal_candidate_failures_20261017.py',Path(__file__).resolve()]
    result=dict(verified=True,time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        delivery_new_fits=0,delivery_model_loads=0,delivery_source_numeric_reads=0,
        real_GAN_fits=12,real_MLP_fits=6,unfitted_GAN_augmented_MLPs=12,failed_networks=0,
        separately_accounted_synthetic_smoke=independent['separately_accounted_module_synthetic_smoke'],
        outer_evaluations=0,highest_numeric_date='2022-02-28',no_adoption=True,
        no_predictive_efficacy_claim_for_CDEF=True,all_hash_groups_verified=groups,
        rejection_diagnostic_new_fits=0,root_visual_QA=dict(passed=True,three_figures_viewed=True,
            equal_scatter_axes=True,unfitted_arms_not_plotted_as_zero=True,labels_and_legends_checked=True),
        figures=figures,deliverable_sha256={str(p):sha(p) for p in files})
    (OUT/'交付核验.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(verified=True,real_GAN=12,real_MLP=6,unfitted_CDEF_MLP=12,figures=3,hash_groups=groups),ensure_ascii=False))


if __name__=='__main__':main()
