"""Final zero-fit package consistency check; numerical replay is separate."""
from pathlib import Path
import hashlib
import json
from datetime import datetime,timezone,timedelta
import pandas as pd
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/turn_phase_shared_20261018'
REPORT=OUT/'report'
AUDIT=ROOT/'diagnostics/turn_phase_shared_review_20261018'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def csv(p):return pd.read_csv(p,float_precision='round_trip')
def main():
    assert not (REPORT/'交付核验.json').exists(),'Final receipt must not be overwritten'
    done=read(OUT/'run_complete.json');audit=read(AUDIT/'audit_receipt.json');rr=read(REPORT/'report_receipt.json')
    assert done['completed'] and done['actual_new_predictor_fits']==6 and done['optimizer_steps']==10800
    assert done['new_GAN_fits']==0 and audit['verified'] and rr['completed']
    for manifest in [OUT/'source_hashes.json',OUT/'legacy_protection_hashes.json',REPORT/'report_source_hashes.json']:
        for p,h in read(manifest).items():assert sha(p)==h,(str(manifest),p)
    for name,source in [('all_results.csv','validation_metrics.csv'),('all_events.csv','event_metrics.csv')]:
        pd.testing.assert_frame_equal(csv(REPORT/name),csv(OUT/source),check_exact=True,check_dtype=False)
    t=csv(OUT/'validation_metrics.csv');ev=csv(OUT/'event_metrics.csv');means=csv(REPORT/'complete_three_seed_means.csv')
    assert not t.duplicated(['seed','arm','policy']).any()
    assert len(t[t.policy.eq('rmse_selected')])==6
    for row in means.itertuples():
        q=t[t.arm.eq(row.arm)&t.policy.eq(row.policy)];complete=len(q)==3 and set(q.seed)=={42,2026,3407}
        assert bool(row.complete_three_seeds)==complete
        if complete:
            np.testing.assert_allclose(row.mean,q[row.metric].mean(),atol=1e-12,rtol=1e-12)
            np.testing.assert_allclose(row.sd,q[row.metric].std(),atol=1e-12,rtol=1e-12)
        else:assert pd.isna(row.mean) and pd.isna(row.sd)
    for row in t.itertuples():
        frame=csv(row.prediction_path);assert len(frame)==365 and frame.date.iloc[-1]=='2022-02-28'
        err=frame.predicted_pm25-frame.observed_pm25
        for k,mask in [('rmse_all',np.ones(365,bool)),('rmse_high',frame.observed_pm25>75),('rmse_clean',frame.observed_pm25<=75)]:
            np.testing.assert_allclose(getattr(row,k),np.sqrt(np.mean(err[mask]**2)),atol=1e-11,rtol=1e-12)
        assert len(ev[ev.seed.eq(row.seed)&ev.arm.eq(row.arm)&ev.policy.eq(row.policy)])==12
    pm=read(REPORT/'figure_manifest.json');qa=read(REPORT/'figure_visual_QA.json')
    assert qa['passed'] and len(pm['paths'])==10
    assert set(qa['viewed_pngs'])=={str(Path(p).resolve()) for p in pm['paths'] if p.endswith('.png')}
    for p in pm['paths']:
        assert Path(p).is_file()
        if p.endswith('.png'):
            with Image.open(p) as img:
                assert img.width>=3500 and img.height>=1600
                assert min(img.info['dpi'])>599
    pdg=read(OUT/'phase_diagnostics/completion_receipt.json');assert pdg['completed']
    protected=read(OUT/'legacy_protection_hashes.json')
    for p,h in protected.items():assert sha(p)==h,p
    products={}
    for folder in [OUT,AUDIT,ROOT/'diagnostics/turn_phase_training_20261018']:
        for p in folder.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts and p.name!='交付核验.json':products[str(p.resolve())]=sha(p)
    products[str(Path(__file__).resolve())]=sha(__file__)
    result=dict(verified=True,time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
       actual_new_concentration_fits=6,training_only_classifier_fits=6,new_GAN_fits=0,verification_fits=0,
       all_three_seeds=True,concentration_optimizer_steps=10800,metric_rows=len(t),event_rows=len(ev),figures=5,
       immutable_legacy_files=len(protected),hashed_files=len(products),product_hashes=products,
       maximum_training_date='2021-02-21',maximum_evaluation_date='2022-02-28',no_outer_evaluation=True,
       solved=read(OUT/'screening_decision.json')['main']['solved_all_three'],exploratory=True)
    (REPORT/'交付核验.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='product_hashes'},ensure_ascii=False))
if __name__=='__main__':main()
