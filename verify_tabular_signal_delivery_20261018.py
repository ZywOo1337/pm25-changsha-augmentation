"""Zero-fit final delivery integrity and complete-seed consistency checks."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import hashlib
import json
import numpy as np
import pandas as pd
from PIL import Image

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/tabular_signal_20261018'
AUDIT=ROOT/'diagnostics/tabular_signal_review_20261018'
REPORT=OUT/'report'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def csv(p):return pd.read_csv(p,float_precision='round_trip')


def main():
    checked={}
    def hashes(mapping):
        for p,h in mapping.items():
            assert sha(p)==h,p
            assert p not in checked or checked[p]==h,p
            checked[p]=h
    for p in [OUT/'legacy_protection_hashes.json',OUT/'source_hashes.json',AUDIT/'source_hashes.json',REPORT/'report_input_hashes.json']:
        hashes(js(p))
    c=js(OUT/'run_complete.json');a=js(AUDIT/'audit_receipt.json');r=js(REPORT/'report_integrity.json')
    hashes(r['outputs'])
    assert c['completed'] and a['verified'] and r['verified']
    assert c['actual_new_predictor_fits']==a['new_predictor_fits']==r['new_predictor_fits']==18
    assert c['new_GAN_fits']==a['new_GAN_fits']==r['new_GAN_fits']==0
    assert a['audit_fits']==a['audit_optimizer_steps']==r['report_fits']==r['report_optimizer_steps']==0
    assert c['training_OOF_fits']==a['training_OOF_fits']==6 and c['full_prefix_fits']==a['full_prefix_fits']==12
    assert c['maximum_evaluation_numeric_date']==a['maximum_evaluation_numeric_date']==r['numeric_cap']=='2022-02-28'
    assert c['no_outer_evaluation'] and a['no_outer_evaluation'] and r['no_outer_evaluation']
    assert c['lag_solved']==a['primary_solved']==r['primary_solved']
    assert c['metadata_scope_incident_documented'] and a['metadata_scope_incident_documented'] and r['metadata_scope_incident_documented']
    assert a['auditor_sha256']==sha(ROOT/'audit_tabular_signal_20261018.py')
    assert a['integrity_sha256']==sha(AUDIT/'integrity_audit.json')
    assert r['reporter_sha256']==sha(ROOT/'report_tabular_signal_20261018.py')
    inv=csv(OUT/'fit_inventory.csv');t=csv(REPORT/'all_results.csv');events=csv(REPORT/'all_events.csv')
    assert len(inv)==18 and inv.actual_new_fits.sum()==18 and (inv.trees==1200).all()
    assert inv.phase.eq('training_OOF').sum()==6 and inv.phase.eq('full_prefix').sum()==12
    assert not inv.validation_passed_to_fit.any() and not inv.early_stopping.any() and not inv.best_iteration_selection.any()
    assert len(t)==18 and len(events)==216 and not t.duplicated(['seed','arm']).any()
    means=csv(REPORT/'complete_three_seed_means.csv')
    for row in means.itertuples():
        q=t[t.arm.eq(row.arm)]
        full=len(q)==3 and set(q.seed)=={42,2026,3407} and q[row.metric].notna().all()
        assert bool(row.complete_three_seeds)==full
        if full:np.testing.assert_allclose(row.mean,q[row.metric].mean(),atol=1e-12,rtol=1e-12)
        else:assert pd.isna(row.mean)
    for row in csv(REPORT/'training_OOF_metrics.csv').itertuples():
        f=csv(row.prediction_path);assert f.date.max()<='2021-02-21'
        expected=np.sqrt(np.mean((f.observed_pm25-f.observed_lag1)**2))
        np.testing.assert_allclose(row.persistence_rmse,expected,atol=1e-12,rtol=1e-12)
    daily=csv(REPORT/'independent_daily_detection.csv')
    pd.testing.assert_frame_equal(daily,csv(AUDIT/'independent_daily_detection.csv'),check_exact=True)
    assert ((daily.TP+daily.FN)==39).all() and ((daily.TN+daily.FP)==326).all()
    qa=js(REPORT/'figure_visual_QA.json');assert qa['passed'] and qa['all_four_final_PNGs_visually_inspected']
    figs=[Path(p) for p in r['figures']]
    assert len(figs)==8 and sum(p.suffix=='.png' for p in figs)==4
    assert set(qa['figures_sha256'])=={str(p) for p in figs};hashes(qa['figures_sha256'])
    for p in figs:
        if p.suffix=='.png':
            with Image.open(p) as image:assert all(abs(v-600)<.1 for v in image.info['dpi'])
    result=dict(verified=True,time=datetime.now(timezone(timedelta(hours=8))).isoformat(),actual_new_predictor_fits=18,
        training_OOF_fits=6,full_prefix_fits=12,new_GAN_fits=0,blend_fits=0,audit_and_report_fits=0,audit_and_report_optimizer_steps=0,
        independent_JSON_forward_checked=True,JSON_forward_max_error=a['max_JSON_forward_error'],all_trees_fixed1200=True,
        final_validation_not_used_in_fit_or_tree_count_selection=True,fixed_blend_weight=.5,
        all_sources_and_prior_results_unchanged=True,legacy_files_protected=len(js(OUT/'legacy_protection_hashes.json')),
        files_hash_verified=len(checked),reported_predictions=18,reported_events=216,numeric_model_input_cap='2022-02-28',
        outer_evaluation=False,metadata_scope_incident_documented=True,primary_solved=c['lag_solved'],adopted=False,
        final_PNGs_visually_inspected=4,PNG_dpi=600,SVG_count=4,
        verifier_sha256=sha(__file__),report_integrity_sha256=sha(REPORT/'report_integrity.json'),visual_QA_sha256=sha(REPORT/'figure_visual_QA.json'))
    (REPORT/'交付核验.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
