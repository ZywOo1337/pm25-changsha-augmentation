"""Predeclared growth-target comparison; same fixed old event draw bank."""
from audit_peak_rise_events_20261016 import ROOT, audit, track


if __name__ == '__main__':
    track(__file__)
    audit(run_dir=ROOT / 'outputs/log_growth_rise_20261016', expected_fits=25,
          reference='rise_q75_38_soft',
          methods=['rise_q75_38_soft', 'log_growth_q75_38_soft'])
