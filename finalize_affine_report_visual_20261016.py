"""Tick-only Fig03 visual repair, preserving all report data and prior figures."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import report_affine_composition_20261016 as r

ROOT=Path(__file__).resolve().parent
QA=ROOT/'diagnostics/affine_composition_report_visual_20261016'


def main():
    assert not QA.exists(),'Refusing overwrite'
    original_path=r.REPORT/'report_integrity.json'
    original_bytes=original_path.read_bytes()
    receipt=json.loads(original_bytes)
    script=str(Path(r.__file__).resolve())
    assert receipt['verified']
    for path,digest in receipt['source_sha256'].items():
        if str(Path(path).resolve())!=script:assert r.sha(path)==digest,path
    for path,digest in receipt['output_sha256'].items():assert r.sha(r.REPORT/path)==digest,path
    frames={}
    for seed in r.SEEDS:
        for mode in r.CELLS:
            path=r.OUT/f'fold_main/seed_{seed}/parent_epoch100/{mode}/predictions.csv'
            assert r.sha(path)==receipt['source_sha256'][str(path.resolve())]
            frames['main',seed,'parent_epoch100',mode]=pd.read_csv(path,float_precision='round_trip')
    styles={'delta_q75':('#666666','s','--'),'affine_q75':('#D55E00','^','-'),
            'tail_only_q75':('#009E73','D',':'),'delta_mse':('#666666','s','--'),
            'affine_mse':('#0072B2','^','-')}
    figures,display=r.expanded_figure(frames,r.REPORT/'figures',styles)
    expected=pd.read_csv(r.REPORT/'figure_peak_display_values.csv',float_precision='round_trip')
    expected=expected[expected.figure.eq('Fig03')].reset_index(drop=True)
    actual=pd.DataFrame(display)
    pd.testing.assert_frame_equal(actual,expected,check_exact=True)
    changed={str(path.relative_to(r.REPORT)) for path in figures}
    assert len(changed)==2
    for path,digest in receipt['output_sha256'].items():
        if path not in changed:assert r.sha(r.REPORT/path)==digest,path
    QA.mkdir()
    (QA/'report_integrity_before_tick_repair.json').write_bytes(original_bytes)
    receipt['source_sha256'][script]=r.sha(script)
    for path in changed:receipt['output_sha256'][path]=r.sha(r.REPORT/path)
    receipt['Fig03_explicit_date_ticks']=['2023-01-01','2023-01-05','2023-01-10','2023-01-15']
    receipt['Fig03_tick_only_visual_repair']=True
    r.dump(original_path,receipt)
    r.dump(QA/'visual_regeneration_receipt.json',dict(verified=True,new_fits=0,new_draws=0,
        change='Fig03 x ticks only, explicit Jan1/5/10/15; identical fixed curves and plotted numbers',
        figure_data_exactly_unchanged=True,Fig01_and_Fig02_bytes_unchanged=True,
        report_tables_text_source_predictions_models_unchanged=True,
        only_report_code_and_Fig03_two_formats_updated=True,
        updated_report_receipt=str(original_path),updated_report_receipt_sha256=r.sha(original_path),
        changed_output_sha256={path:r.sha(r.REPORT/path) for path in changed},
        final_new_Fig03_view_required=True))
    print('Fig03 ticks repaired; all plotted values and other outputs exact; receipt refreshed.')


if __name__=='__main__':main()
