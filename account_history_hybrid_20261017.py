"""Zero-fit correction of planned versus actual candidate accounting.

The frozen runner's new_candidates field is the planned budget. Calibration
stops can prevent candidate generation, so this additive receipt records the
actual arrays without rewriting the original run_complete or training sources.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/history_compatible_hybrid_20261017'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    target=OUT/'candidate_accounting_correction.json'
    if target.exists():raise FileExistsError(target)
    complete=json.loads((OUT/'run_complete.json').read_text(encoding='utf-8'))
    assert complete['completed']
    fits=pd.read_csv(OUT/'fit_inventory.csv');gen=pd.read_csv(OUT/'generation_summary.csv')
    new=fits[(fits.fit_type=='GAN')&(fits.actual_new_fits==1)]
    assert len(new)==9
    rows=[];files={};g_updates=d_updates=0
    for r in new.itertuples():
        folder=Path(r.folder)
        h=pd.read_csv(folder/'training_history.csv')
        nb=h.n_batches.to_numpy(int)
        ng=int(nb.sum());nd=int(3*nb[h.phase.eq('adversarial')].sum())
        g_updates+=ng;d_updates+=nd
        if r.status=='completed':assert ng==900 and nd==2160
        else:
            assert r.status=='failed' and len(h)==20 and h.phase.eq('warmup').all()
            c=json.loads((folder/'history_calibration.json').read_text(encoding='utf-8'))
            assert c['enabled'] and not c['passed'] and c['history_gradient_rms']==0
            assert not (folder/'model.pt').exists()
            files[str(folder/'history_calibration.json')]=sha(folder/'history_calibration.json')
        files[str(folder/'training_history.csv')]=sha(folder/'training_history.csv')
        rows.append(dict(seed=int(r.seed),arm=r.arm,status=r.status,epochs_completed=len(h),
                         generator_updates=ng,critic_updates=nd))
    actual_new=actual_reused=0
    for r in gen.itertuples():
        p=OUT/f'generation/seed_{r.seed}/arm_{r.arm}/candidate_audit.npz'
        if p.exists():
            with np.load(p,allow_pickle=False) as z:n=len(z['raw'])
            assert n==109*64
            files[str(p)]=sha(p)
        else:
            assert r.reason=='GAN_training_failed';n=0
        if r.arm=='P0':actual_reused+=n
        else:actual_new+=n
    for p in [OUT/'run_complete.json',OUT/'fit_inventory.csv',OUT/'generation_summary.csv',Path(__file__)]:files[str(p)]=sha(p)
    receipt=dict(verified=True,correction_type='additive planned-versus-actual accounting clarification',
        original_fields_preserved=True,
        original_run_complete_field='new_candidates',original_field_value=complete['new_candidates'],
        corrected_interpretation='planned new candidate upper budget; not the actual count when calibration stops',
        planned_new_candidates=9*109*64,actual_new_candidates=actual_new,actual_reused_candidates=actual_reused,
        actual_total_candidates=actual_new+actual_reused,
        new_GAN_fit_attempts=len(new),new_GAN_complete=int(new.status.eq('completed').sum()),
        new_GAN_partial_calibration_stops=int(new.status.eq('failed').sum()),
        new_GAN_generator_updates=g_updates,new_GAN_critic_updates=d_updates,per_fit=rows,
        new_MLP_fits=int(fits.loc[fits.fit_type.eq('MLP'),'actual_new_fits'].sum()),
        receipt_network_fits=0,receipt_optimizer_steps=0,source_table_reads=0,source_hashes=files)
    target.write_text(json.dumps(receipt,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in receipt.items() if k not in ['source_hashes','per_fit']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
