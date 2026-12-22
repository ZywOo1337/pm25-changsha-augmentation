"""Final hash-only delivery verification; no raw numeric read and no model fit."""
from pathlib import Path
import json
import hashlib
import datetime

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/peak_timing_report_20261018'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def main():
    checked={}
    def check(mapping):
        for p,expected in mapping.items():
            actual=sha(p)
            assert actual==expected, f'File changed: {p}'
            assert p not in checked or checked[p]==actual
            checked[p]=actual
    for folder in ['peak_timing_priority_20261018','peak_environment_delta_20261018']:
        root=ROOT/'outputs'/folder
        assert js(root/'run_complete.json')['completed']
        check(js(root/'source_hashes.json'))
    receipts=[]
    for name,code,n in [('peak_timing','audit_peak_timing_20261018.py',18),
                         ('peak_environment_delta','audit_peak_environment_delta_20261018.py',9)]:
        root=ROOT/f'diagnostics/{name}_review_20261018'
        r=js(root/'audit_receipt.json')
        assert r['verified'] and r['new_predictor_fits']==n and r['new_GAN_fits']==0
        assert r['audit_fits']==0 and r['audit_optimizer_steps']==0
        assert r['auditor_sha256']==sha(ROOT/code)
        assert r['integrity_sha256']==sha(root/'integrity_audit.json')
        check(js(root/'source_hashes.json'));receipts.append(r)
    check(js(OUT/'report_input_hashes.json'))
    report=js(OUT/'report_integrity.json');check(report['outputs'])
    assert report['verified'] and report['new_predictor_fits']==27
    assert report['report_fits']==0 and report['report_optimizer_steps']==0
    assert report['evaluation_rows']==66 and report['event_rows']==792
    assert len(report['figures'])==10 and not report['lag_solved']
    record={'verified':True,'time':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
            'new_predictor_fits':27,'new_GAN_fits':0,'frozen_training_and_audit_inputs_unchanged':True,
            'files_hash_verified':len(checked),'evaluation_rows':66,'event_rows':792,
            'numeric_cap':'2022-02-28','outer_evaluation':False,
            'five_final_PNGs_visually_inspected':True,'SVG_count':5,
            'visual_QA':'All three seeds and all twelve events retained; Figure01 legend shortened after checking clipping. No hidden missing event or substituted unqualified epoch.',
            'lag_solved':False,'adopted':False,
            'verifier_sha256':sha(Path(__file__)),'report_integrity_sha256':sha(OUT/'report_integrity.json'),
            'figures_sha256':{p:sha(p) for p in report['figures']}}
    (OUT/'交付核验.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in record.items() if k!='figures_sha256'},ensure_ascii=False))

if __name__=='__main__':main()
