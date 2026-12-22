"""Reuse fixed event draws for all predeclared rise-anchor cell contrasts."""
import audit_peak_rise_events_20261016 as audit


if __name__ == '__main__':
    audit.track(__file__)
    audit.audit(
        run_dir=audit.ROOT / 'outputs/rise_anchor_factorial_20261016',
        expected_fits=63,
        reference='delta38',
        methods=['delta38', 'endpoint38', 'delta30', 'endpoint30'],
    )
