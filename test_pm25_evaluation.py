"""Regression cases for actual legacy bugs, not snapshots of implementation."""
import unittest
import tempfile
from pathlib import Path
import numpy as np,pandas as pd
from pm25_evaluation import scores,align_by_date
def evaluate(d,y,p,**kw):return scores(d,y,p,reference_kind='provided_final_table_unknown',day_window='unknown',**kw)
class EvaluationRegression(unittest.TestCase):
    def test_no_high_days(self):
        m,e=evaluate(['2019-01-01','2019-01-02'],[20,25],[21,24]);self.assertEqual(m['rmse_all'],1);self.assertEqual(e,[]);self.assertIsNone(m['weighted_timing_cost']);self.assertEqual(m['n_observed_events'],0)
    def test_no_high_but_false_alarm(self):
        m,e=evaluate(['2019-01-01','2019-01-02'],[20,25],[80,24]);self.assertEqual(m['n_false_predicted_events'],1)
    def test_gap_does_not_match_two_day_offset(self):
        m,e=evaluate(['2019-01-01','2019-01-03'],[100,0],[0,100]);self.assertEqual(m['n_missed_events'],1);self.assertEqual(m['n_false_predicted_events'],1);self.assertFalse(e[0]['matched'])
    def test_gap_splits_two_true_events(self):
        m,e=evaluate(['2019-01-01','2019-01-03'],[100,110],[100,110]);self.assertEqual(m['n_observed_events'],2);self.assertEqual(m['on_time_events'],2)
    def test_real_one_day_lag(self):
        m,e=evaluate(['2019-01-01','2019-01-02','2019-01-03'],[100,0,0],[0,100,0]);self.assertEqual(e[0]['peak_offset_days'],1)
    def test_duplicate_dates_rejected(self):
        with self.assertRaises(ValueError):evaluate(['2019-01-01','2019-01-01'],[10,20],[10,20])
    def test_reversed_dates_rejected(self):
        with self.assertRaises(ValueError):evaluate(['2019-01-02','2019-01-01'],[10,20],[10,20])
    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError):evaluate(['2019-01-01'],[np.nan],[10])
    def test_column_vector_rejected(self):
        with self.assertRaises(ValueError):evaluate(['2019-01-01','2019-01-02'],[[10],[20]],[10,20])
    def test_empty_rejected(self):
        with self.assertRaises(ValueError):evaluate([],[],[])
    def test_exact_threshold_is_not_high(self):
        m,e=evaluate(['2019-01-01'],[75],[75]);self.assertEqual(m['n_high'],0);self.assertIsNone(m['r2'])
    def test_unknown_provenance_cannot_claim_verified(self):
        with self.assertRaises(ValueError):scores(['2019-01-01'],[10],[10],reference_kind='verified_observation',day_window='00-23')
    def test_nondefault_pandas_index(self):
        m,e=evaluate(pd.Series(['2019-01-01','2019-01-02'],index=[10,20]),[80,20],[80,20]);self.assertEqual(m['peak_date'],'2019-01-01')
    def test_shuffled_predictions_align_by_date(self):
        a=pd.DataFrame(dict(date=['2019-01-01','2019-01-02'],reference_pm25=[10,20]));b=pd.DataFrame(dict(date=['2019-01-02','2019-01-01'],predicted_pm25=[20,10]));j=align_by_date(a,b);m,_=evaluate(j.date,j.reference_pm25,j.predicted_pm25);self.assertEqual(m['rmse_all'],0)
    def test_join_does_not_drop_missing_prediction_day(self):
        a=pd.DataFrame(dict(date=['2019-01-01','2019-01-02'],reference_pm25=[10,20]));b=pd.DataFrame(dict(date=['2019-01-01'],predicted_pm25=[10]));
        with self.assertRaises(ValueError):align_by_date(a,b)
    def test_cli_uses_independent_reference(self):
        from evaluate_pm25_predictions import evaluate as cli
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            pd.DataFrame(dict(date=['2019-01-01','2019-01-02'],fold=['2019']*2,reference_pm25=[20,25])).to_csv(root/'ref.csv',index=False)
            pd.DataFrame(dict(date=['2019-01-02','2019-01-01'],fold=['2019']*2,seed=[42]*2,arm=['demo']*2,
                observed_pm25=[999,999],predicted_pm25=[24,21])).to_csv(root/'pred.csv',index=False)
            r=cli(root/'pred.csv',root/'ref.csv',root/'result','provided_final_table_unknown','unknown')
            self.assertTrue(r['embedded_reference_column_ignored'])
            self.assertEqual(pd.read_csv(root/'result/fold_metrics.csv').rmse_all.iloc[0],1)
    def test_cli_missing_fold_rejected(self):
        from evaluate_pm25_predictions import evaluate as cli
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            pd.DataFrame(dict(date=['2018-01-01'],fold=['2018'],reference_pm25=[20])).to_csv(root/'ref.csv',index=False)
            pd.DataFrame(dict(date=['2019-01-01'],fold=['2019'],seed=[42],arm=['demo'],predicted_pm25=[20])).to_csv(root/'pred.csv',index=False)
            with self.assertRaises(ValueError):cli(root/'pred.csv',root/'ref.csv',root/'result','provided_final_table_unknown','unknown')
if __name__=='__main__':unittest.main()
