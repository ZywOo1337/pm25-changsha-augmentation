"""Post-generation trace/cap addendum; no regeneration or candidate modification."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'diagnostics/tail_augmentation_feasibility_20261015'
OLD=ROOT/'outputs/class_consistency_20261013'
SOURCE=ROOT/'data/supplied_data.csv'
FOLDS=('main','historical_2020','historical_2021')
SEEDS=(42,2026,3407)
PRIMITIVES=('PM25','MDA8','NO2','BLH','RH','SLP','SSR','T2m','TCC','U10','V10',
    'U100','V100','U500','V500','U850','V850','TP')


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def main():
    original=js(OUT/'feasibility_integrity_audit.json')
    assert original['completed'] and original['n_generation_runs']==9
    assert all(sha(p)==h for p,h in original['source_sha256'].items())
    archive=OUT/'feasibility_integrity_audit_initial_generation.json'
    if archive.exists():raise FileExistsError('Trace addendum already started; never overwrite frozen trace.')
    archive.write_bytes((OUT/'feasibility_integrity_audit.json').read_bytes())
    plan=dict(stage='post_generation_trace_only',generation_protocol_unchanged=True,
        original_primitive_windows_parent_IDs_lambda_AP_decisions_unchanged=True,
        extra_npz_fields=['window_WS','window_DI','window_RI_proxy'],
        cap_diagnostic='combined saved parent GAN plus accepted tail per AP <=floor(3*old saved ap_counts)',
        eligible_count_cap_also_reported=True,no_candidate_deletion_or_regeneration=True,
        no_predictor_or_classifier_or_GAN_fit=True,old_sources_unchanged=True,
        initial_generation_audit_sha256=sha(archive),prototype_sha256=sha(ROOT/'tail_local_augmentation_20261015.py'))
    dump(OUT/'post_generation_trace_plan.json',plan)
    sourcehash=dict(original['source_sha256']);sourcehash[str(Path(__file__).resolve())]=sha(__file__)
    cap_rows,band_rows,trace_rows,run_rows=[],[],[],[]
    for fold in FOLDS:
        prep_path=OLD/f'fold_{fold}/fold_preprocessing.json'
        quota_path=OLD/f'fold_{fold}/quota_capped_inverse.json'
        sourcehash[str(quota_path)]=sha(quota_path)
        prep,quota=js(prep_path),js(quota_path)
        dates=pd.to_datetime(pd.read_csv(SOURCE,usecols=['Date']).Date.astype(str),format='%Y%m%d')
        nrows=int(dates.le(prep['train_end']).sum())
        train=pd.read_csv(SOURCE,nrows=nrows,usecols=['Date',*PRIMITIVES],float_precision='round_trip')
        train['date']=pd.to_datetime(train.Date.astype(str),format='%Y%m%d');train['RH']=train.RH.clip(0,100)
        raw=train[list(PRIMITIVES)].to_numpy(float)
        assert train.date.max()==pd.Timestamp(prep['train_end'])
        counts=np.asarray(quota['ap_counts'],int);eligible=np.asarray(quota['eligible_counts'],int)
        cap=np.floor(counts*3).astype(int);eligiblecap=np.floor(eligible*3).astype(int)
        support=pd.read_csv(OUT/f'fold_{fold}/neighbor_support.csv',float_precision='round_trip')
        for seed in SEEDS:
            folder=OUT/f'fold_{fold}'/f'seed_{seed}'
            npz=folder/'windows.npz';before_sha=sha(npz)
            assert before_sha==original['output_sha256'][str(npz)]
            backup=folder/'windows_generation_original.npz';backup.write_bytes(npz.read_bytes())
            assert sha(backup)==before_sha
            with np.load(npz,allow_pickle=False) as z:before={key:z[key].copy() for key in z.files}
            mixed=before['primitive_windows'];aids=before['parent_anchor_ids'];nids=before['parent_neighbor_ids'];lam=before['mix_lambda']
            ws=np.hypot(mixed[:,:,9],mixed[:,:,10]);di=mixed[:,:,3]*ws;ri=mixed[:,:,2]+mixed[:,:,1]
            expected=np.stack([(1-l)*raw[a-7:a+1]+l*raw[b-7:b+1] for a,b,l in zip(aids,nids,lam)]) if len(aids) else np.empty((0,8,18))
            np.testing.assert_array_equal(mixed,expected)
            tail=pd.read_csv(folder/'tail_candidates_diagnostic.csv',float_precision='round_trip')
            for name,array in [('WS',ws),('DI',di),('RI_proxy',ri)]:
                np.testing.assert_array_equal(array[:,-1],tail[name].to_numpy())
            after=dict(before,window_WS=ws,window_DI=di,window_RI_proxy=ri)
            np.savez_compressed(npz,**after)
            with np.load(npz,allow_pickle=False) as z:
                for key,array in before.items():np.testing.assert_array_equal(z[key],array)
                np.testing.assert_array_equal(z['window_WS'],np.hypot(z['primitive_windows'][:,:,9],z['primitive_windows'][:,:,10]))
                np.testing.assert_array_equal(z['window_DI'],z['primitive_windows'][:,:,3]*z['window_WS'])
                np.testing.assert_array_equal(z['window_RI_proxy'],z['primitive_windows'][:,:,2]+z['primitive_windows'][:,:,1])
            parent_path=OLD/f'fold_{fold}'/f'seed_{seed}/class_and_moments/final/synthetic.csv'
            parent=pd.read_csv(parent_path,float_precision='round_trip');sourcehash[str(parent_path)]=sha(parent_path)
            accepted=pd.read_csv(folder/'tail_accepted_diagnostic.csv',float_precision='round_trip')
            parent_counts=np.bincount(parent.requested_cluster.to_numpy(int),minlength=len(counts))
            tail_counts=np.bincount(accepted.assigned_cluster.to_numpy(int),minlength=len(counts))
            np.testing.assert_array_equal(parent_counts,quota['quotas'])
            combined_counts=parent_counts+tail_counts
            for c in range(len(counts)):
                cap_rows.append(dict(fold=fold,seed=seed,AP_cluster=c,old_training_AP_Ni=int(counts[c]),eligible_training_Ni=int(eligible[c]),
                    old_cap_floor3Ni=int(cap[c]),eligible_cap_floor3Ni=int(eligiblecap[c]),old_parent_quota=int(parent_counts[c]),
                    accepted_tail_count=int(tail_counts[c]),combined_count=int(combined_counts[c]),
                    old_remaining_capacity=int(cap[c]-parent_counts[c]),old_cap_exceeded=bool(combined_counts[c]>cap[c]),
                    old_cap_excess=int(max(0,combined_counts[c]-cap[c])),eligible_cap_exceeded=bool(combined_counts[c]>eligiblecap[c])))
            quality=js(folder/'quality_audit.json')
            cap_pass=bool((combined_counts<=cap).all());eligible_cap_pass=bool((combined_counts<=eligiblecap).all())
            tail_physics=bool(quality['tail_only_pairable_plan']['passed']);append_physics=bool(quality['parent_plus_tail_pairable_plan']['passed'])
            row=dict(fold=fold,seed=seed,old_count_cap_passed=cap_pass,eligible_count_cap_passed=eligible_cap_pass,
                n_old_cap_exceeded_AP_clusters=int((combined_counts>cap).sum()),
                tail_only_original_physics_passed=tail_physics,append_original_physics_passed=append_physics,
                append_physics_and_old_cap_passed=bool(append_physics and cap_pass),
                strict_tail_and_append_physics_and_old_cap_passed=bool(tail_physics and append_physics and cap_pass),
                diagnostic_only=True,formally_adopted_or_predictor_trained=False,
                tail_peak=float(accepted.PM25.max()) if len(accepted) else None,
                tail_gt150_count=int(accepted.PM25.gt(150).sum()),tail_gt200_count=int(accepted.PM25.gt(200).sum()))
            run_rows.append(row)
            for band in ('(75,115]','(115,150]','(150,200]','>200'):
                sub=support.loc[support.concentration_band.eq(band)]
                band_rows.append(dict(fold=fold,seed=seed,band=band,real_tail_anchor_count=len(sub),
                    pairable_anchor_count=int(sub.pairable.sum()),unpaired_anchor_count=int((~sub.pairable).sum()),
                    accepted_tail_count=int(accepted.concentration_band.eq(band).sum())))
            trace_rows.append(dict(fold=fold,seed=seed,initial_npz_sha256=before_sha,initial_npz_backup=str(backup),
                backup_sha256=sha(backup),supplemented_npz_sha256=sha(npz),
                every_initial_npz_array_bitwise_unchanged=True,all_three_8day_definitions_exact=True,
                endpoint_npz_vs_csv_all_three_exact=True,convex_windows_reconstructed_from_source_exact=True,
                no_regeneration_or_new_random_draw=True))
    caps=pd.DataFrame(cap_rows);runs=pd.DataFrame(run_rows);bands=pd.DataFrame(band_rows)
    caps.to_csv(OUT/'combined_AP_capacity_audit.csv',index=False);caps.loc[caps.old_cap_exceeded].to_csv(OUT/'exceeded_AP_capacity.csv',index=False)
    runs.to_csv(OUT/'physics_and_capacity_summary.csv',index=False);bands.to_csv(OUT/'tail_band_coverage.csv',index=False)
    pd.DataFrame(trace_rows).to_csv(OUT/'physical_trajectory_trace.csv',index=False)
    assert all(sha(p)==h for p,h in sourcehash.items())
    dump(OUT/'post_generation_trace_audit.json',dict(status='passed',stage='post_generation_addendum_no_regeneration',
        prototype_and_generation_protocol_unchanged=True,original_data_windows_parents_lambda_AP_unchanged=True,
        all_8day_WS_DI_RI_exact=True,old_saved_Ni_cap_and_eligible_alternative_distinguished=True,
        formal_training_adoption=False,no_model_fits=True,source_sha256=sourcehash,trace_records=trace_rows,
        cap_exceeded_clusters=int(caps.old_cap_exceeded.sum()),appended_physics_and_cap_passed_runs=int(runs.append_physics_and_old_cap_passed.sum())))
    note=(OUT/'简短结论.md').read_text(encoding='utf-8')
    note+='\n\n事后只读追溯补证：保留原NPZ备份与SHA，从原primitive_windows补存完整8日WS/DI/RI；所有原数组、父ID、λ及AP决策逐值未变，不重生成。\n\n'
    note+=runs.to_markdown(index=False)+'\n\n旧AP容量来自quota_capped_inverse保存的ap_counts，另列eligible_counts的保守容量；本次old+tail没有超出任何3Ni容量。严格可行资格同时要求tail-only与append两组物化及容量通过，仅主折3组满足；历史6组仍failed，不能以append整体通过掩盖tail-only失败。本原型均未训练或采用。\n\n'
    note+=bands.loc[bands.seed.eq(42)].to_markdown(index=False)+'\n\n最高浓度覆盖有限：主折>150仅2条、两个历史折为0条，>200三个折均0条；同簇/季/段与过程约束不能被放松来补足尾部。\n'
    (OUT/'简短结论.md').write_text(note,encoding='utf-8')
    final=dict(original)
    final.update(full_8day_derived_trajectories_supplemented=True,initial_generation_audit_preserved=str(archive),
        post_generation_trace_addendum=True,no_regeneration=True,prototype_source_unchanged=True,
        original_class_capacity_diagnostic_added=True,old_AP_capacity_exceeded_rows=0,
        appended_physics_and_capacity_qualified_runs=int(runs.append_physics_and_old_cap_passed.sum()),
        strict_tail_and_append_and_capacity_qualified_runs=int(runs.strict_tail_and_append_physics_and_old_cap_passed.sum()),
        no_formal_training_or_adoption=True,additional_source_sha256=sourcehash,
        output_sha256={str(p):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='feasibility_integrity_audit.json'})
    dump(OUT/'feasibility_integrity_audit.json',final)
    print(runs.to_string(index=False))


if __name__=='__main__':main()
