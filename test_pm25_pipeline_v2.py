import copy,tempfile,unittest
from pathlib import Path
import numpy as np,pandas as pd
from pm25_pipeline_v2 import assemble,query_features,daily_dates,predict_frozen_C,CITIES,ENV
from evaluate_pm25_predictions_v2 import validate_grid,evaluate

def frames():
    d={}
    for c,city in enumerate(CITIES):
        n=24;f=pd.DataFrame({'Date':pd.date_range('2018-01-01',periods=n).strftime('%Y-%m-%d'),'PM25':np.arange(n,dtype=float)+20+c*5})
        for k,col in enumerate(ENV[:17]):f[col]=np.arange(n,dtype=float)*.2+10+k
        f['RH']=70.;d[city]=f
    return d

def small_grid():
    spec=dict(numeric_cap='2021-02-21',seeds=[42,2026],arms=['A','B'],
        folds=[dict(fold='2018',start='2018-03-01',end='2018-03-02'),dict(fold='2019',start='2019-03-01',end='2019-03-02')],
        reference_kind='provided_final_table_unknown',day_window='unknown',threshold=75.)
    ref=pd.DataFrame([dict(date=d,fold=f['fold'],reference_pm25=20.) for f in spec['folds'] for d in pd.date_range(f['start'],f['end']).strftime('%Y-%m-%d')])
    pred=pd.concat([ref.assign(seed=s,arm=a,predicted_pm25=21.).drop(columns='reference_pm25') for s in spec['seeds'] for a in spec['arms']],ignore_index=True)
    return spec,ref,pred

class Features(unittest.TestCase):
    def test_history_is_calendar_lag_not_current_target(self):
        f=frames();a=assemble(f,physical_policy='legacy_replay');i=3;original=i+7
        self.assertEqual(a['X'][i,0,20],f[CITIES[0]].PM25.iloc[original-1])
        self.assertAlmostEqual(a['X'][i,0,24],f[CITIES[0]].PM25.iloc[original-7:original].mean())
    def test_missing_day_rejected_even_if_all_cities_match(self):
        f={c:t.drop(index=10) for c,t in frames().items()}
        with self.assertRaises(ValueError):assemble(f,physical_policy='legacy_replay')
    def test_mismatched_city_dates_rejected(self):
        f=frames();f[CITIES[1]]=f[CITIES[1]].iloc[:-1]
        with self.assertRaises(ValueError):assemble(f,physical_policy='legacy_replay')
    def test_duplicate_dates_rejected(self):
        f=frames();f[CITIES[0]].loc[4,'Date']=f[CITIES[0]].loc[3,'Date']
        with self.assertRaises(ValueError):assemble(f,physical_policy='legacy_replay')
    def test_unsorted_city_rejected(self):
        f=frames();f[CITIES[1]]=f[CITIES[1]].iloc[::-1]
        with self.assertRaises(ValueError):assemble(f,physical_policy='legacy_replay')
    def test_no_current_target_in_own_query(self):
        for city in CITIES:
            f=frames();one=query_features(f,city=city,date='2018-01-16',physical_policy='legacy_replay')
            f[city].loc[15,'PM25']=np.nan
            two=query_features(f,city=city,date='2018-01-16',physical_policy='legacy_replay')
            np.testing.assert_array_equal(one['X'],two['X']);self.assertEqual(one['base'],two['base'])
    def test_no_future_observation_in_query(self):
        f=frames();one=query_features(f,city=CITIES[0],date='2018-01-16',physical_policy='legacy_replay')
        for t in f.values():t.loc[t.Date>'2018-01-16',t.columns!='Date']=999999.
        two=query_features(f,city=CITIES[0],date='2018-01-16',physical_policy='legacy_replay')
        np.testing.assert_array_equal(one['X'],two['X'])
    def test_neighbour_measurement_is_legitimate_same_day_input(self):
        f=frames();one=query_features(f,city=CITIES[0],date='2018-01-16',physical_policy='legacy_replay')
        f[CITIES[1]].loc[15,'PM25']+=10
        two=query_features(f,city=CITIES[0],date='2018-01-16',physical_policy='legacy_replay')
        self.assertEqual(two['X'][54]-one['X'][54],10);self.assertEqual(two['base']-one['base'],5)
    def test_project_input_preserves_raw_label(self):
        f=frames();f[CITIES[1]].loc[15,'PM25']=-2.;f[CITIES[2]].loc[15,'MDA8']=-1.
        a=assemble(f,physical_policy='project_inputs')
        self.assertEqual(a['y'][8,1],-2);self.assertEqual(a['X'][8,0,54],0);self.assertEqual(a['X'][8,2,0],0)
        self.assertEqual(f[CITIES[1]].loc[15,'PM25'],-2)
    def test_invalid_input_requires_policy(self):
        f=frames();f[CITIES[1]].loc[15,'PM25']=-2
        with self.assertRaises(ValueError):assemble(f,physical_policy='reject_invalid')
    def test_changed_preprocess_cannot_reuse_checkpoint(self):
        a=assemble(frames(),physical_policy='project_inputs')
        with self.assertRaises(ValueError):predict_frozen_C(a,'unused','2018',42)
    def test_timezone_and_intraday_dates_rejected(self):
        for value in ['2018-01-01T08:00:00+08:00','2018-01-01 12:00:00','01/02/2018']:
            with self.assertRaises(ValueError):daily_dates([value])
    def test_numeric_cap(self):
        with self.assertRaises(ValueError):daily_dates(['2021-02-22'])

class Grid(unittest.TestCase):
    def test_complete_grid_accepts_row_permutation(self):
        s,r,p=small_grid();self.assertEqual(validate_grid(p.sample(frac=1,random_state=1),r,s),8)
    def test_missing_whole_arm_fold_rejected(self):
        s,r,p=small_grid();p=p[~((p.arm=='B')&(p.fold=='2019')&(p.seed==42))]
        with self.assertRaises(ValueError):validate_grid(p,r,s)
    def test_missing_whole_seed_rejected_by_plan(self):
        s,r,p=small_grid()
        with self.assertRaises(ValueError):validate_grid(p[p.seed==42],r,s)
    def test_missing_one_prediction_day_rejected(self):
        s,r,p=small_grid()
        with self.assertRaises(ValueError):validate_grid(p.iloc[:-1],r,s)
    def test_duplicate_prediction_rejected(self):
        s,r,p=small_grid()
        with self.assertRaises(ValueError):validate_grid(pd.concat([p,p.iloc[:1]]),r,s)
    def test_fractional_seed_rejected(self):
        s,r,p=small_grid();p['seed']=p.seed.astype(float);p.loc[0,'seed']=42.1
        with self.assertRaises(ValueError):validate_grid(p,r,s)
    def test_reference_fold_overlap_rejected(self):
        s,r,p=small_grid();r.loc[2,'date']=r.loc[0,'date']
        with self.assertRaises(ValueError):validate_grid(p,r,s)
    def test_independent_reference_and_empty_event_csv(self):
        s,r,p=small_grid();p['observed_pm25']=999
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);r.to_csv(root/'r.csv',index=False);p.to_csv(root/'p.csv',index=False)
            result=evaluate(root/'p.csv',root/'r.csv',root/'out',s);self.assertEqual(result['groups'],8)
            metrics=pd.read_csv(root/'out/pooled_metrics.csv');self.assertTrue((metrics.rmse_all==1).all())
            events=pd.read_csv(root/'out/event_metrics.csv');self.assertEqual(len(events),0)
    def test_zero_high_and_zero_clean_subset_handled(self):
        s,r,p=small_grid();r.reference_pm25=80.;p.predicted_pm25=80.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);r.to_csv(root/'r.csv',index=False);p.to_csv(root/'p.csv',index=False)
            evaluate(root/'p.csv',root/'r.csv',root/'out',s)
            self.assertTrue(pd.read_csv(root/'out/pooled_metrics.csv').rmse_clean.isna().all())

if __name__=='__main__':unittest.main()
