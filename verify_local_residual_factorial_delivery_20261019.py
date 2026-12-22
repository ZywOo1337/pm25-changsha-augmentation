"""Zero-fit delivery verification after independent model audit and PNG review."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import hashlib
import json
import numpy as np
import pandas as pd
from PIL import Image

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/local_residual_factorial_20261019'
REPORT=OUT/'report'
REVIEW=ROOT/'diagnostics/local_residual_factorial_review_20261019'
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    dest=REPORT/'交付核验.json'; assert not dest.exists()
    audit=read(REVIEW/'audit_receipt.json'); assert audit['verified']
    base_audit=read(REVIEW/'deterministic_base_audit_receipt.json'); assert base_audit['verified']
    done=read(OUT/'run_complete.json'); assert done['completed']
    assert done['actual_new_tree_fits']==9 and done['cached_control_models']==27
    assert done['new_lowdim_fits']==0 and done['new_GAN_fits']==0 and done['actual_refits']==0
    assert done['maximum_numeric_date']=='2021-02-21'
    assert not done['old_internal_validation_read'] and not done['outer_evaluation']
    gate=read(OUT/'screening_decision.json'); assert gate['primary']=='L56_residual'
    assert done['primary_passed_all_three']==gate['primary_passed_all_three']
    assert done['training_screen_repaired']==gate['training_screen_repaired']
    manifest=read(REPORT/'figure_manifest.json')
    assert manifest['figure_count']==3 and manifest['total_axes']==10
    assert manifest['seeds']==[42,2026,3407]
    assert manifest['per_seed_days']==1089 and manifest['per_seed_true_events']==54
    assert manifest['no_date_shift'] and manifest['no_favourable_seed_selection']
    assert manifest['maximum_numeric_date']=='2021-02-21'
    assert manifest['new_fits']==0 and manifest['model_loads']==0
    for file in [OUT/'source_hashes.json',OUT/'legacy_protection_hashes.json',REPORT/'report_source_hashes.json']:
        for p,h in read(file).items(): assert sha(p)==h,p
    pools=pd.read_csv(OUT/'pooled_metrics.csv',float_precision='round_trip')
    means=pd.read_csv(OUT/'three_seed_means.csv',float_precision='round_trip').set_index('arm')
    assert len(pools)==12 and len(means)==4
    for arm,g in pools.groupby('arm'):
        for key in ['rmse_all','rmse_high','rmse_clean','weighted_timing_cost',
                    'n_missed_events','n_false_predicted_events','bias_high']:
            np.testing.assert_allclose(g[key].mean(),means.loc[arm,key],rtol=1e-13,atol=1e-12)
    assert len(pd.read_csv(REPORT/'highest_process_all36_cases.csv'))==36
    assert len(pd.read_csv(OUT/'event_metrics.csv'))==648
    assert len(pd.read_csv(OUT/'all_daily_predictions.csv'))==13068
    assert len(pd.read_csv(OUT/'fold_metrics.csv'))==36
    inv=pd.read_csv(OUT/'fit_inventory.csv')
    assert len(inv)==36 and inv.actual_new_fits.sum()==9
    interaction=pd.read_csv(OUT/'squared_error_interaction_daily.csv',float_precision='round_trip')
    assert len(interaction)==3267
    calc=(interaction.R59_shared_residual-interaction.S59_shared_direct)-(interaction.L56_residual-interaction.L56_local)
    np.testing.assert_allclose(calc,interaction.sharing_by_coordinate_SE_interaction,rtol=1e-12,atol=1e-10)
    figures=[]
    for fig in manifest['figures']:
        assert abs(fig['size_mm'][0]-180)<1e-8
        for value in fig['paths']:
            p=Path(value); assert p.exists() and p.stat().st_size>1000
            if p.suffix=='.png':
                with Image.open(p) as im:
                    assert im.width>4200 and im.height>2000
                    assert abs(im.info['dpi'][0]-600)<1 and abs(im.info['dpi'][1]-600)<1
                    figures.append(dict(path=str(p.resolve()),size=list(im.size),dpi=list(im.info['dpi']),
                        root_visual_QA=True,clipping_or_overlap_seen=False,all_three_seeds_and_folds_retained=True))
    assert len(figures)==3
    hashes={str(p.resolve()):sha(p) for p in REPORT.rglob('*') if p.is_file()}
    diagnosis=ROOT/'diagnostics/local_residual_factorial_interpretation_20261019'
    for p in [Path(__file__),REVIEW/'audit_receipt.json',REVIEW/'deterministic_base_audit_receipt.json',
              ROOT/'report_local_residual_factorial_20261019.py',diagnosis/'统一问题定位简报.md',
              diagnosis/'unified_brief_receipt.json',diagnosis/'completion_receipt.json',
              diagnosis/'deterministic_spatial_base_pooled_one_predictor.csv']:
        hashes[str(p.resolve())]=sha(p)
    receipt=dict(verified=True,time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        actual_new_tree_fits=9,cached_control_models=27,new_GAN_fits=0,actual_refits=0,
        independent_input_model_metric_audit_verified=True,deterministic_base_audit_verified=True,figure_QA=figures,
        maximum_numeric_date='2021-02-21',old_internal_validation_read=False,outer_evaluation=False,
        primary='L56_residual',primary_passed_all_three=gate['primary_passed_all_three'],
        training_screen_repaired=gate['training_screen_repaired'],final_problem_solved=False,adopted=False,
        task='Human-confirmed same-day estimation, not advance forecasting',
        record_scope='Each seed repeats the same1089dates/54runs; not3times independent evidence.',
        artifact_hashes=hashes)
    dest.write_text(json.dumps(receipt,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in receipt.items() if k!='artifact_hashes'},ensure_ascii=False,indent=2))


if __name__=='__main__': main()
