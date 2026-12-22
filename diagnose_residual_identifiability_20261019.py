"""Zero-fit, chronological feature-support description for local residuals.

No prediction model, optimizer or runner is imported; no forecast is generated.
Nearest-past label composition is diagnostic only, never a truth-based route.
"""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import json,hashlib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

ROOT=Path(__file__).resolve().parent
DEST=ROOT/'diagnostics/residual_identifiability_20261019'
SOURCE=ROOT/'outputs/oof_spatial_correction_20261019'
FOLDS=[('2018','2018-03-01','2019-02-28'),('2019','2019-03-01','2020-02-29'),('2020','2020-03-01','2021-02-21')]
VIEWS={'all65':list(range(65)),'canonical59':list(range(56))+[59,60,61]}
K=20
CATEGORIES=['r_lt_minus50','r_minus50_to_minus25','r_minus25_to_zero','r_equal_zero',
            'r_zero_to_25','r_25_to_50','r_gt50']


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):
    assert not p.exists(),p
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def category(r):
    r=np.asarray(r,float)
    return np.select([r<-50,(r>=-50)&(r<-25),(r>=-25)&(r<0),r==0,(r>0)&(r<=25),(r>25)&(r<=50),r>50],
                     CATEGORIES,default='invalid')
def runs(mask):
    mask=np.asarray(mask,bool)
    return int(np.sum(mask&~np.r_[False,mask[:-1]]))
def counts(r):
    r=np.asarray(r,float);labels=category(r)
    result={name:int(np.sum(labels==name)) for name in CATEGORIES}
    result.update(n=len(r),negative=int((r<0).sum()),zero=int((r==0).sum()),positive=int((r>0).sum()),
                  negative_lt_minus25=int((r<-25).sum()),negative_lt_minus50=int((r<-50).sum()),
                  positive_gt25=int((r>25).sum()),positive_gt50=int((r>50).sum()),
                  positive_gt25_runs=runs(r>25),positive_gt50_runs=runs(r>50))
    assert sum(result[k] for k in CATEGORIES)==len(r)
    return result


def main():
    assert not DEST.exists(),'New zero-fit diagnostic directory required.'
    DEST.mkdir(parents=True)
    plan=dict(created=datetime.now(timezone(timedelta(hours=8))).isoformat(),model_fits=0,optimizers=0,numeric_cap='2021-02-21',
        folds=FOLDS,train_end='blockstart minus8days inclusive',target='CS PM minus mean(XT,ZZ current PM), raw baseline before any floor',
        query_rows='All1089originalhistoricaldates, never only selected peaks',neighbour_bank='CS original training days only, frozen withinfold',
        neighbour_count=K,views=VIEWS,constant_rule='drop training std<=1e-12; training population mean/std only',
        distance='Euclidean of training-standardized features divided by sqrt(active dimensions)',
        categories=CATEGORIES,thresholds=[-50,-25,0,25,50],exact_zero='r==0, no learned tolerance',
        tie_rule='distance then earlier training date',no_query_label_in_distance_or_neighbour_selection=True,
        no_model_prediction_or_threshold_selection=True,no_random_year_splits=True,
        limits='Geometry and training-label overlap are not a calibrated classifier or proof of Bayes information ceiling.',
        historical_disclosure='All three historical folds have already been examined in earlier experiments; exploratory support diagnosis.')
    dump(DEST/'protocol_before_diagnostic.json',plan)
    sources={};p=SOURCE/'training_features.npz';sources[str(p.resolve())]=sha(p)
    with np.load(p,allow_pickle=False) as z:a={k:z[k].copy() for k in z.files}
    p=SOURCE/'feature_names.json';sources[str(p.resolve())]=sha(p);names=json.loads(p.read_text(encoding='utf-8-sig'))
    assert a['X'].shape==(2178,3,65) and len(names)==65 and a['dates'][0]=='2015-03-08' and a['dates'][-1]=='2021-02-21'
    assert np.isfinite(a['X']).all() and np.isfinite(a['y']).all() and np.isfinite(a['base']).all()
    X=a['X'][:,0];y=a['y'][:,0];b=a['base'][:,0];r=y-b;dates=a['dates'];dt=dates.astype('datetime64[D]')
    assert (y>=0).all();np.testing.assert_array_equal(b,X[:,54:56].mean(1))
    summaries=[];support=[];neighbours=[];scalers=[];geometry_groups=[]
    for fold,start,end in FOLDS:
        ti=np.flatnonzero(dt<=np.datetime64(start)-np.timedelta64(8,'D'))
        vi=np.flatnonzero((dt>=np.datetime64(start))&(dt<=np.datetime64(end)))
        assert dt[vi[0]]-dt[ti[-1]]==np.timedelta64(8,'D')
        for group,ids in [('train',ti),('evaluation',vi)]:summaries.append(dict(fold=fold,role=group,first=str(dates[ids[0]]),last=str(dates[ids[-1]]),**counts(r[ids])))
        for view,cols in VIEWS.items():
            raw=X[ti][:,cols];mean=raw.mean(0);scale=raw.std(0,ddof=0);active=scale>1e-12
            assert active.any()
            train=(raw[:,active]-mean[active])/scale[active]
            query=(X[vi][:,cols][:,active]-mean[active])/scale[active]
            distance=cdist(query,train,metric='euclidean')/np.sqrt(active.sum())
            order=np.argsort(distance,axis=1,kind='stable')[:,:K]
            assert len(ti)>=K and distance.shape==(len(vi),len(ti))
            scalers.append(dict(fold=fold,view=view,train_end=str(dates[ti[-1]]),rows=len(ti),
                columns=cols,feature_names=[names[c] for c in cols],mean=mean.tolist(),population_std=scale.tolist(),
                active_columns=[int(cols[j]) for j in np.flatnonzero(active)],n_active=int(active.sum())))
            local=[]
            for row,pos in enumerate(vi):
                nn=ti[order[row]];nnr=r[nn]
                item=dict(fold=fold,view=view,date=str(dates[pos]),training_end=str(dates[ti[-1]]),
                    observed_pm25=float(y[pos]),regional_base=float(b[pos]),diagnostic_true_residual=float(r[pos]),
                    diagnostic_true_category=str(category([r[pos]])[0]),n_train=len(ti),n_active_features=int(active.sum()),
                    d_nearest=float(distance[row,order[row,0]]),d_20th=float(distance[row,order[row,-1]]),
                    nearest_train_date=str(dates[nn[0]]),nearest_train_r=float(nnr[0]),
                    neighbour_r_mean=float(nnr.mean()),neighbour_r_median=float(np.median(nnr)),
                    neighbour_r_min=float(nnr.min()),neighbour_r_max=float(nnr.max()),
                    neighbours_r_positive=int((nnr>0).sum()),neighbours_r_gt25=int((nnr>25).sum()),
                    neighbours_r_gt50=int((nnr>50).sum()),neighbours_r_lt_minus25=int((nnr<-25).sum()))
                for tail,mask in [('positive25',r[ti]>25),('positive50',r[ti]>50),('negative25',r[ti]<-25)]:
                    available=np.flatnonzero(mask);item['training_'+tail+'_count']=len(available)
                    if len(available):
                        nearest=available[int(np.argmin(distance[row,available]))]
                        item['nearest_'+tail+'_distance']=float(distance[row,nearest]);item['nearest_'+tail+'_date']=str(dates[ti[nearest]])
                    else:item['nearest_'+tail+'_distance']=None;item['nearest_'+tail+'_date']=None
                assert dates[nn[-1]]<=dates[ti[-1]] and (dates[nn]<=dates[ti[-1]]).all()
                local.append(item);support.append(item)
                for rank,trainpos in enumerate(nn,1):
                    neighbours.append(dict(fold=fold,view=view,date=str(dates[pos]),rank=rank,training_date=str(dates[trainpos]),
                        distance=float(distance[row,order[row,rank-1]]),training_r=float(r[trainpos]),training_category=str(category([r[trainpos]])[0])))
            frame=pd.DataFrame(local)
            for label,mask in [('all',np.ones(len(frame),bool)),('negative',frame.diagnostic_true_residual.lt(0)),
                    ('zero',frame.diagnostic_true_residual.eq(0)),('positive',frame.diagnostic_true_residual.gt(0)),
                    ('positive_gt25',frame.diagnostic_true_residual.gt(25)),('positive_gt50',frame.diagnostic_true_residual.gt(50)),
                    ('negative_lt_minus25',frame.diagnostic_true_residual.lt(-25))]:
                part=frame.loc[mask]
                record=dict(fold=fold,view=view,group=label,n=len(part),subgroup_is_diagnostic_only=True)
                for key in ['d_nearest','d_20th','neighbours_r_gt25','neighbours_r_gt50','neighbour_r_mean','nearest_positive25_distance','nearest_positive50_distance']:
                    record[key+'_mean']=float(part[key].mean()) if len(part) and part[key].notna().any() else None
                    record[key+'_median']=float(part[key].median()) if len(part) and part[key].notna().any() else None
                geometry_groups.append(record)
    counts_frame=pd.DataFrame(summaries);support_frame=pd.DataFrame(support);neighbor_frame=pd.DataFrame(neighbours)
    assert len(support_frame)==2178 and len(neighbor_frame)==43560
    assert support_frame.groupby('view').size().eq(1089).all()
    assert support_frame.groupby('view').date.nunique().eq(1089).all()
    assert neighbor_frame.groupby(['view','date']).size().eq(20).all()
    counts_frame.to_csv(DEST/'chronological_sign_tail_counts.csv',index=False)
    support_frame.to_csv(DEST/'all1089days_each_fixed_view_support.csv',index=False)
    neighbor_frame.to_csv(DEST/'all_past_neighbour_labels_20_per_day.csv',index=False)
    pd.DataFrame(geometry_groups).to_csv(DEST/'geometry_by_true_residual_group_DIAGNOSTIC_ONLY.csv',index=False)
    dump(DEST/'training_only_distance_scalers.json',scalers)
    for p,h in sources.items():assert sha(p)==h,p
    sources[str(Path(__file__).resolve())]=sha(__file__)
    sources[str((DEST/'protocol_before_diagnostic.json').resolve())]=sha(DEST/'protocol_before_diagnostic.json')
    dump(DEST/'source_hashes.json',sources)
    receipt=dict(verified=True,model_fits=0,optimizers=0,model_predictions_produced=0,numeric_cap='2021-02-21',
        original_workbooks_opened=0,old_internal_validation_read=False,outer_test_read=False,
        same_original_three_chronological_blocks=True,no_random_year_split=True,seven_day_training_gaps=True,
        query_dates_per_view=1089,fixed_feature_views=VIEWS,neighbours_per_query=K,past_only_neighbor_records=43560,
        query_labels_used_only_for_posthoc_groups=True,no_feature_or_score_threshold_selected=True,
        actual_model_information_ceiling_not_certified=True,scalers_use_only_each_training_prefix=True,
        all_inputs_unchanged=True,sources=sources)
    dump(DEST/'completion_receipt.json',receipt)
    print(counts_frame.to_string(index=False))
    print(json.dumps({k:v for k,v in receipt.items() if k not in ['sources','fixed_feature_views']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
