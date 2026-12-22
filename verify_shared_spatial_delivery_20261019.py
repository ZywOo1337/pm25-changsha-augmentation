"""Final zero-fit artifact verification after root review of rendered figures."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import hashlib
import json
import numpy as np
import pandas as pd
from PIL import Image

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/shared_spatial_pilot_20261019'
REPORT=OUT/'report'
REVIEW=ROOT/'diagnostics/shared_spatial_review_20261019'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    dest=REPORT/'交付核验.json';assert not dest.exists()
    audit=read(REVIEW/'audit_receipt.json');assert audit['verified']
    done=read(OUT/'run_complete.json');assert done['completed'] and done['new_predictor_fits']==24
    assert done['cached_baselines']==3 and done['new_GAN_fits']==0 and done['actual_refits']==0
    assert done['maximum_numeric_date']=='2021-02-21' and not done['old_internal_validation_read'] and not done['outer_evaluation']
    gate=read(OUT/'screening_decision.json');assert gate['primary']=='R59_shared_residual'
    assert done['primary_passed_all_three']==gate['primary_passed_all_three']
    assert done['training_screen_repaired']==gate['training_screen_repaired']
    manifest=read(REPORT/'figure_manifest.json');assert manifest['figure_count']==3 and manifest['total_axes']==10
    assert manifest['seeds']==[42,2026,3407] and manifest['per_seed_days']==1089 and manifest['per_seed_true_events']==54
    assert manifest['no_date_shift'] and manifest['no_favourable_seed_selection']
    assert manifest['maximum_numeric_date']=='2021-02-21' and manifest['new_fits']==0 and manifest['model_loads']==0
    for group in [read(OUT/'source_hashes.json'),read(REPORT/'report_source_hashes.json'),read(OUT/'legacy_protection_hashes.json')]:
        for p,h in group.items():assert sha(p)==h,p
    pools=pd.read_csv(OUT/'pooled_metrics.csv',float_precision='round_trip')
    means=pd.read_csv(OUT/'three_seed_means.csv',float_precision='round_trip').set_index('arm')
    assert len(pools)==9 and len(means)==3
    for arm,g in pools.groupby('arm'):
        for key in ['rmse_all','rmse_high','rmse_clean','weighted_timing_cost','n_missed_events','n_false_predicted_events']:
            np.testing.assert_allclose(g[key].mean(),means.loc[arm,key],rtol=1e-13,atol=1e-12)
    assert len(pd.read_csv(REPORT/'highest_process_all27_cases.csv'))==27
    assert len(pd.read_csv(OUT/'event_metrics.csv'))==486
    assert len(pd.read_csv(OUT/'all_daily_predictions.csv'))==9801
    figures=[]
    for fig in manifest['figures']:
        assert abs(fig['size_mm'][0]-180)<1e-8
        for value in fig['paths']:
            p=Path(value);assert p.exists() and p.stat().st_size>1000
            if p.suffix=='.png':
                with Image.open(p) as im:
                    assert im.width>4200 and im.height>2000
                    assert abs(im.info['dpi'][0]-600)<1 and abs(im.info['dpi'][1]-600)<1
                    figures.append(dict(path=str(p.resolve()),size=list(im.size),dpi=list(im.info['dpi']),
                        root_visual_QA=True,clipping_or_overlap_seen=False,all_three_seeds_and_folds_retained=True))
    assert len(figures)==3
    hashes={str(p.resolve()):sha(p) for p in REPORT.rglob('*') if p.is_file()}
    for p in [Path(__file__),REVIEW/'audit_receipt.json',ROOT/'report_shared_spatial_20261019.py']:
        hashes[str(p.resolve())]=sha(p)
    receipt=dict(verified=True,time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        new_predictor_fits=24,cached_baselines=3,new_GAN_fits=0,actual_refits=0,
        independent_model_input_metric_audit_verified=True,figure_QA=figures,
        maximum_numeric_date='2021-02-21',old_internal_validation_read=False,outer_evaluation=False,
        primary='R59_shared_residual',primary_passed_all_three=gate['primary_passed_all_three'],
        training_screen_repaired=gate['training_screen_repaired'],final_problem_solved=False,adopted=False,
        task='User-confirmed same-day concentration estimation, not advance forecasting',
        record_scope='Each seed:1089days/54runs; three seeds repeat these dates, not3times independent events.',
        artifact_hashes=hashes)
    dest.write_text(json.dumps(receipt,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in receipt.items() if k!='artifact_hashes'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
