"""Final zero-fit checks after separate numerical audit and root figure review."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import argparse, hashlib, json
import numpy as np
import pandas as pd
from PIL import Image

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/context_pair_correction_20261019_repaired'
REPORT=OUT/'report'
REVIEW=ROOT/'diagnostics/context_pair_repaired_review_20261019'

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main(visual_qa):
    assert visual_qa,'Root must inspect all three PNGs first.'
    dest=REPORT/'交付核验.json';assert not dest.exists()
    assert read(REVIEW/'audit_receipt.json')['verified']
    synthetic=ROOT/'diagnostics/context_pair_review_20261019/synthetic_mathcheck.json'
    assert read(synthetic)['verified']
    assert read(REVIEW/'precheck_receipt.json')['verified']
    done=read(OUT/'run_complete.json');assert done['completed']
    assert done['actual_optimization_problems']==36 and done['cached_seed_arms']==5
    assert done['prior_interrupted_optimizer_calls']==3 and done['total_optimizer_calls_including_interrupted']==39
    repair=read(REVIEW/'packaging_repair_history.json')
    assert repair['completed_optimizer_calls_before_interruption']==3 and repair['models_saved']==0
    assert repair['metric_evaluations']==0 and not repair['result_based_selection']
    for path,h in repair['original_artifact_hashes'].items():assert sha(path)==h,path
    assert done['new_tree_fits']==done['new_GAN_fits']==done['expert_refits']==0
    assert done['maximum_numeric_date']=='2021-02-21'
    assert not done['old_internal_validation_read'] and not done['outer_evaluation']
    gate=read(OUT/'screening_decision.json');assert gate['primary']=='KP_pair_context_soft'
    gatekeys=['primary_passed_all_three','stable_beyond_spatial_base_all_three','stable_beyond_C_all_three',
              'all_nine_peak_cases_aligned','training_screen_repaired','adopted','final_problem_solved']
    for key in gatekeys:assert done[key]==gate[key]
    for name in ['source_hashes.json','legacy_protection_hashes.json']:
        for path,h in read(OUT/name).items():assert sha(path)==h,path
    for path,h in read(REPORT/'report_source_hashes.json').items():assert sha(path)==h,path
    pools=pd.read_csv(OUT/'pooled_metrics.csv',float_precision='round_trip')
    means=pd.read_csv(OUT/'three_seed_means.csv',float_precision='round_trip').set_index('arm')
    assert len(pools)==27 and len(means)==9
    for arm,g in pools.groupby('arm'):
        assert set(g.seed)=={42,2026,3407}
        for key in ['rmse_all','rmse_high','rmse_clean','weighted_timing_cost','n_missed_events','n_false_predicted_events']:
            np.testing.assert_allclose(g[key].mean(),means.loc[arm,key],atol=1e-12,rtol=1e-13)
    for name,n in [('fold_metrics.csv',81),('event_metrics.csv',1458),('all_daily_predictions.csv',29403),
                   ('context_pair_meta_coefficients.csv',36),('context_pair_output_contributions.csv',13068),
                   ('KP_K_daily_difference.csv',3267),('KP_K_coefficient_difference.csv',9),
                   ('B0_fold_metrics.csv',3),('B0_all54events.csv',54),('B0_all1089days.csv',1089),
                   ('B0_pooled_one_predictor.csv',1)]:
        assert len(pd.read_csv(OUT/name))==n,name
    inventory=pd.read_csv(OUT/'fit_inventory.csv');assert len(inventory)==81
    assert inventory.actual_optimization_problems.sum()==36 and inventory.cached_control.sum()==45
    assert len(list((OUT/'fits').glob('seed_*/fold_*/*/model.npz')))==36
    assert not list((OUT/'fits').rglob('model.cbm'))
    assert not list((OUT/'fits').rglob('failed_candidate.npz'))
    for seed in [42,2026,3407]:
        receipt=read(OUT/f'worker_seed_{seed}/complete.json')
        assert receipt['completed'] and receipt['actual_optimization_problems']==12 and receipt['restarts']==0
    assert len(pd.read_csv(REPORT/'highest_process_all81_cases.csv'))==81
    assert len(pd.read_csv(REPORT/'B0_highest_process_all3_cases.csv'))==3
    manifest=read(REPORT/'figure_manifest.json')
    assert manifest['figure_count']==3 and manifest['total_axes']==10
    assert manifest['seeds']==[42,2026,3407]
    assert manifest['per_seed_days']==1089 and manifest['per_seed_true_events']==54
    assert manifest['no_date_shift'] and manifest['no_favourable_seed_selection']
    assert manifest['new_fits']==manifest['model_loads']==0
    assert manifest['maximum_numeric_date']=='2021-02-21'
    figures=[]
    for fig in manifest['figures']:
        assert abs(fig['size_mm'][0]-180)<1e-8
        for value in fig['paths']:
            path=Path(value);assert path.exists() and path.stat().st_size>1000
            if path.suffix=='.png':
                with Image.open(path) as im:
                    assert im.width>4200 and im.height>2000
                    assert abs(im.info['dpi'][0]-600)<1 and abs(im.info['dpi'][1]-600)<1
                    figures.append(dict(path=str(path.resolve()),size=list(im.size),dpi=list(im.info['dpi']),
                        root_visual_QA=True,clipping_or_overlap_seen=False,all_seeds_folds_retained=True))
    assert len(figures)==3
    artifacts={str(path.resolve()):sha(path) for path in REPORT.rglob('*') if path.is_file()}
    for path in [Path(__file__),ROOT/'report_context_pair_correction_20261019.py',
                 REVIEW/'audit_receipt.json',REVIEW/'precheck_receipt.json',synthetic,
                 REVIEW/'packaging_repair_history.json',ROOT/'run_context_pair_correction_20261019_repaired.py',
                 ROOT/'diagnostics/local_excursion_design_20261019/本轮假设与边界.md',
                 ROOT/'diagnostics/local_excursion_design_20261019/SER与MATI文献核查.md',
                 ROOT/'diagnostics/residual_identifiability_20261019/completion_receipt.json',
                 ROOT/'diagnostics/residual_identifiability_20261019/零拟合诊断.md']:
        artifacts[str(path.resolve())]=sha(path)
    receipt=dict(verified=True,time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        actual_optimization_problems=36,prior_interrupted_optimizer_calls=3,total_optimizer_calls_including_interrupted=39,
        new_tree_fits=0,new_GAN_fits=0,expert_refits=0,
        independent_input_forward_KKT_metric_audit_verified=True,pure_synthetic_mathcheck_verified=True,
        figure_QA=figures,maximum_numeric_date='2021-02-21',old_internal_validation_read=False,
        outer_evaluation=False,task='Human-confirmed same-day estimation',primary=gate['primary'],
        **{key:gate[key] for key in gatekeys},
        record_scope='Three seeds repeat1089days/54events;singleB0;historicalfoldsreused;newpairedinformationseparatefromprior.',
        artifact_hashes=artifacts)
    dest.write_text(json.dumps(receipt,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({key:val for key,val in receipt.items() if key!='artifact_hashes'},ensure_ascii=False,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--visual-qa',action='store_true');main(parser.parse_args().visual_qa)
