"""Zero-fit conditional event contrasts of the fixed rising-head capacity cells."""
import audit_peak_rise_events_20261016 as audit


if __name__ == '__main__':
    audit.track(__file__)
    audit.audit(
        run_dir=audit.ROOT / 'outputs/rise_capacity_factorial_20261016',
        expected_fits=63,
        reference='delta38',
        methods=['delta38', 'leaf5_leaves15', 'leaf20_leaves31', 'leaf5_leaves31'],
    )
