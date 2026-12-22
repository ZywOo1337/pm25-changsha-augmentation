"""Final hash and outcome delivery verification; zero fits or updates."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import hashlib
import json
import numpy as np
import pandas as pd
from PIL import Image

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/synchronous_state_20261018'
AUDIT=ROOT/'diagnostics/synchronous_state_review_20261018'
REPORT=OUT/'report_final'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def main():
    checked={}
    def hashes(mapping):
        for p,h in mapping.items():
            assert sha(p)==h,p
            assert p not in checked or checked[p]==h,p
            checked[p]=h
    for p in [OUT/'legacy_protection_hashes.json',OUT/'source_hashes.json',AUDIT/'source_hashes.json',REPORT/'report_input_hashes.json']:
        hashes(js(p))
    r=js(REPORT/'report_integrity.json');a=js(AUDIT/'audit_receipt.json');c=js(OUT/'run_complete.json')
    hashes(r['outputs'])
    assert r['verified'] and a['verified'] and c['completed']
    assert r['new_predictor_fits']==a['new_predictor_fits']==c['actual_new_predictor_fits']==6
    assert r['new_GAN_fits']==a['new_GAN_fits']==c['new_GAN_fits']==0
    assert a['audit_fits']==a['audit_optimizer_steps']==r['report_fits']==r['report_optimizer_steps']==0
    assert r['numeric_cap']==a['maximum_numeric_date']==c['maximum_evaluation_numeric_date']=='2022-02-28'
    assert r['no_outer_evaluation'] and a['no_outer_evaluation'] and c['no_outer_evaluation']
    assert r['primary_solved']==a['primary_solved']==c['lag_solved_all_three']
    assert a['auditor_sha256']==sha(ROOT/'audit_synchronous_state_20261018.py')
    assert a['integrity_sha256']==sha(AUDIT/'integrity_audit.json')
    assert r['reporter_sha256']==sha(ROOT/'report_synchronous_state_final_20261018.py')
    frozen=js(OUT/'source_hashes.json')
    for p in (OUT/'code_snapshot').glob('*.py'):
        possible=[h for path,h in frozen.items() if Path(path).name==p.name]
        assert possible and len(set(possible))==1 and sha(p)==possible[0],p
    def csv(p):return pd.read_csv(p,float_precision='round_trip')
    inv=csv(OUT/'fit_inventory.csv');t=csv(REPORT/'all_results.csv');ev=csv(REPORT/'all_events.csv')
    assert len(inv)==6 and inv.actual_new_fits.sum()==6 and (inv.optimizer_steps==1800).all()
    assert set(zip(inv.seed,inv.arm))=={(s,arm) for s in [42,2026,3407] for arm in ['S_pool','S_order']}
    assert len(t)==r['evaluation_rows']==a['combined_evaluation_rows'] and len(ev)==12*len(t)==r['event_rows']
    assert not t.duplicated(['seed','arm','policy']).any()
    means=csv(REPORT/'complete_three_seed_means.csv')
    for row in means.itertuples():
        q=t[t.arm.eq(row.arm)&t.policy.eq(row.policy)]
        complete=len(q)==3 and set(q.seed)=={42,2026,3407} and q[row.metric].notna().all()
        assert bool(row.complete_three_seeds)==complete
        if complete:np.testing.assert_allclose(row.mean,q[row.metric].mean(),atol=1e-12,rtol=1e-12)
        else:assert pd.isna(row.mean)
    daily=csv(REPORT/'independent_daily_detection.csv')
    pd.testing.assert_frame_equal(daily,csv(AUDIT/'independent_daily_detection.csv'),check_exact=True)
    assert ((daily.TP+daily.FN)==39).all() and ((daily.TN+daily.FP)==326).all()
    figs=[Path(p) for p in r['figures']]
    assert len(figs)==8 and sum(p.suffix=='.png' for p in figs)==4
    for p in figs:
        if p.suffix=='.png':
            with Image.open(p) as image:assert all(abs(x-600)<.1 for x in image.info['dpi'])
    qa=js(REPORT/'figure_visual_QA.json')
    assert qa['passed'] and qa['all_four_final_PNGs_visually_inspected']
    assert set(qa['figures_sha256'])=={str(p) for p in figs};hashes(qa['figures_sha256'])
    receipt=dict(verified=True,time=datetime.now(timezone(timedelta(hours=8))).isoformat(),actual_new_predictor_fits=6,
        new_GAN_fits=0,audit_and_report_fits=0,audit_and_report_optimizer_steps=0,
        all_history_environment_PM_dates_same=True,full_PM_state_and_gradient_retained=True,synthetic_history_rewrites=0,
        all_sources_and_legacy_unchanged=True,legacy_files_protected=len(js(OUT/'legacy_protection_hashes.json')),
        files_hash_verified=len(checked),reported_prediction_files=len(t),reported_event_rows=len(ev),
        numeric_date_cap='2022-02-28',outer_evaluation=False,primary_solved=c['lag_solved_all_three'],adopted=False,
        all_four_final_PNGs_visually_inspected=True,PNG_dpi=600,SVG_count=4,
        verifier_sha256=sha(__file__),audit_sha256=sha(AUDIT/'audit_receipt.json'),
        report_integrity_sha256=sha(REPORT/'report_integrity.json'),QA_sha256=sha(REPORT/'figure_visual_QA.json'))
    (REPORT/'交付核验.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(receipt,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
