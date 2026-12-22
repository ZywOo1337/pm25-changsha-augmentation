"""Verify final report tables, complete-seed summaries, figure QA and hashes."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import hashlib
import json
import numpy as np
import pandas as pd
from PIL import Image
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/phase_coupled_decoder_20261018'
PREVIOUS=ROOT/'outputs/turn_phase_shared_20261018'
REPORT=OUT/'report'
AUDIT=ROOT/'diagnostics/phase_coupled_decoder_review_20261018'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def csv(p):return pd.read_csv(p,float_precision='round_trip')
def main():
    assert not (REPORT/'交付核验.json').exists()
    done=read(OUT/'run_complete.json');audit=read(AUDIT/'audit_receipt.json');rr=read(REPORT/'report_receipt.json')
    assert done['completed'] and done['actual_new_predictor_fits']==3 and done['optimizer_steps']==5400
    assert done['new_GAN_fits']==0 and audit['verified'] and rr['completed']
    for manifest in [OUT/'source_hashes.json',OUT/'legacy_protection_hashes.json',REPORT/'report_source_hashes.json']:
        for p,h in read(manifest).items():assert sha(p)==h,(str(manifest),p)
    expected=pd.concat([csv(OUT/'cached_controls.csv'),csv(OUT/'validation_metrics.csv')],ignore_index=True)
    t=csv(REPORT/'all_results.csv');key=['seed','arm','policy']
    for k in expected.columns:
        left=t.set_index(key)[k].sort_index() if k not in key else None
        if left is not None:
            right=expected.set_index(key)[k].sort_index()
            pd.testing.assert_series_equal(left,right,check_exact=True,check_dtype=False)
    expected_events=pd.concat([csv(PREVIOUS/'event_metrics.csv'),csv(OUT/'event_metrics.csv')],ignore_index=True)
    ev=csv(REPORT/'all_events.csv');ekey=key+['event_id']
    pd.testing.assert_frame_equal(ev.set_index(ekey).sort_index(),expected_events.set_index(ekey).sort_index(),check_exact=True,check_dtype=False)
    assert not t.duplicated(key).any() and len(t[t.policy.eq('rmse_selected')])==9
    means=csv(REPORT/'complete_three_seed_means.csv')
    for row in means.itertuples():
        q=t[t.arm.eq(row.arm)&t.policy.eq(row.policy)];complete=len(q)==3 and set(q.seed)=={42,2026,3407}
        assert bool(row.complete_three_seeds)==complete
        if complete:
            np.testing.assert_allclose(row.mean,q[row.metric].mean(),atol=1e-12,rtol=1e-12)
            np.testing.assert_allclose(row.sd,q[row.metric].std(),atol=1e-12,rtol=1e-12)
        else:assert pd.isna(row.mean) and pd.isna(row.sd)
    for row in t.itertuples():
        f=csv(row.prediction_path)
        assert f.date.tolist()==pd.date_range('2021-03-01','2022-02-28').strftime('%Y-%m-%d').tolist()
        err=f.predicted_pm25-f.observed_pm25
        for k,m in [('rmse_all',np.ones(365,bool)),('rmse_high',f.observed_pm25>75),('rmse_clean',f.observed_pm25<=75)]:
            np.testing.assert_allclose(getattr(row,k),np.sqrt(np.mean(err[m]**2)),atol=1e-11,rtol=1e-12)
        assert len(ev[ev.seed.eq(row.seed)&ev.arm.eq(row.arm)&ev.policy.eq(row.policy)])==12
    pm=read(REPORT/'figure_manifest.json');qa=read(REPORT/'figure_visual_QA.json')
    assert qa['passed'] and len(pm['paths'])==6 and pm['all_three_seeds']
    assert set(qa['viewed_pngs'])=={str(Path(p).resolve()) for p in pm['paths'] if p.endswith('.png')}
    for p in pm['paths']:
        assert Path(p).is_file()
        if p.endswith('.png'):
            with Image.open(p) as im:
                assert im.width>=3500 and im.height>=1500 and min(im.info['dpi'])>599
    assert read(OUT/'decoder_diagnostics/completion_receipt.json')['completed']
    protection=read(OUT/'legacy_protection_hashes.json')
    for p,h in protection.items():assert sha(p)==h,p
    products={}
    for folder in [OUT,AUDIT]:
        for p in folder.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts and p.name!='交付核验.json':products[str(p.resolve())]=sha(p)
    products[str(Path(__file__).resolve())]=sha(__file__)
    result=dict(verified=True,time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
       actual_new_concentration_fits=3,earlier_stage_concentration_fits=6,earlier_training_only_classifier_fits=6,
       new_GAN_fits=0,verification_fits=0,all_three_seeds=True,concentration_optimizer_steps=5400,
       result_rows=len(t),event_rows=len(ev),figures=3,immutable_legacy_files=len(protection),hashed_files=len(products),product_hashes=products,
       maximum_training_date='2021-02-21',maximum_evaluation_date='2022-02-28',no_outer_evaluation=True,
       solved=read(OUT/'screening_decision.json')['main']['solved_all_three'],exploratory=True)
    (REPORT/'交付核验.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='product_hashes'},ensure_ascii=False))
if __name__=='__main__':main()
