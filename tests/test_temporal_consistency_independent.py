"""Independent NumPy/math/gradient checks; no GAN or predictor fitting."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
import json
import hashlib

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import run_experiment  # sklearn before torch, required on this Windows host.
import numpy as np
import pandas as pd
import torch
from temporal_consistency_losses import TemporalMomentTargets

FULL=['PM25','MDA8','NO2','BLH','RH','SLP','SSR','T2m','TCC','U10','V10','U100','V100','U500','V500','U850','V850','TP','WS','DI','RI_proxy']
WEIGHTS=np.array([.4,.2,.2,.2])


def fixture():
    rng=np.random.default_rng(4011);n=72
    pm=np.r_[rng.uniform(4,34,24),rng.uniform(36,74,24),rng.uniform(76,160,24)]
    pm[0]=35.;pm[24]=75.
    previous=np.column_stack([pm,rng.uniform(0,700,n),rng.uniform(2,70,n),rng.uniform(80,180,n)])
    previous[1,1]=0.
    current=previous+np.column_stack([rng.normal(0,12,n),rng.normal(0,55,n),rng.normal(0,5,n),rng.normal(0,14,n)])
    current[:,0]=np.maximum(current[:,0],0);current[:,1]=np.maximum(current[:,1],0)
    previous2=np.maximum(pm-rng.normal(0,9,n),0)
    labels=np.r_[np.zeros(35,int),np.ones(20,int),np.full(17,2,int)]
    quotas=np.array([7.,11.,15.]);ids=np.arange(7,79)
    return current,previous,previous2,labels,quotas,ids


def raw_rows(current):
    out=np.zeros((len(current),21))
    out[:,[0,19,2,20]]=current
    return out


def moments(values,p):
    p=p/p.sum();mean=p@values;centered=values-mean
    return mean,(centered*p[:,None]).T@centered


def target_oracle(current,previous,previous2,labels,quotas):
    p=quotas[labels]/np.bincount(labels,minlength=len(quotas))[labels];p/=p.sum()
    d=current-previous;d[:,1]=np.log1p(current[:,1])-np.log1p(previous[:,1])
    h=np.column_stack([previous[:,0],previous[:,0]-previous2,np.log1p(previous[:,1]),previous[:,2]])
    dm,dc=moments(d,p);hm,hc=moments(h,p)
    ds=np.maximum(np.sqrt(np.maximum(np.diag(dc),0)),1e-5);hs=np.maximum(np.sqrt(np.maximum(np.diag(hc),0)),1e-5)
    zd=(d-dm)/ds;zh=(h-hm)/hs
    groups=np.digitize(previous[:,0],[35,75],right=True)
    masses=np.bincount(groups,weights=p,minlength=3);counts=np.bincount(groups,minlength=3)
    means=np.zeros((3,4));hmeans=np.zeros((3,4));dd=np.zeros((3,4,4));dh=np.zeros((3,4,4))
    for g in range(3):
        use=groups==g;w=p[use]/masses[g]
        means[g],dd[g]=moments(zd[use],w);hmeans[g],_=moments(zh[use],w)
        dh[g]=((zd[use]-means[g])*w[:,None]).T@(zh[use]-hmeans[g])
    return dict(p=p,dm=dm,ds=ds,hm=hm,hs=hs,means=means,hmeans=hmeans,dd=dd,dh=dh,
                groups=groups,masses=masses,counts=counts,history=zh)


def sample_oracle(fake,pos,fixture_values,min_real=20,min_batch=6,row_weights=None):
    current,previous,previous2,labels,quotas,_=fixture_values
    target=target_oracle(current,previous,previous2,labels,quotas)
    pfields=previous[pos]
    delta=np.column_stack([fake[:,0]-pfields[:,0],np.log1p(fake[:,19])-np.log1p(pfields[:,1]),
                           fake[:,2]-pfields[:,2],fake[:,20]-pfields[:,3]])
    delta=(delta-target['dm'])/target['ds'];history=target['history'][pos];groups=target['groups'][pos]
    errors=np.zeros((3,3));represented=np.zeros(3,bool)
    for g in range(3):
        use=groups==g;n=int(use.sum())
        represented[g]=target['counts'][g]>=min_real and n>=min_batch
        if not n:continue
        d,h=delta[use],history[use]
        if row_weights is None:
            dm=d.mean(0);hm=h.mean(0);div=max(n-1,1)
            dd=(d-dm).T@(d-dm)/div;dh=(d-dm).T@(h-hm)/div
        else:
            w=row_weights[use]/row_weights[use].sum()
            dm,dd=moments(d,w);hm,_=moments(h,w);dh=((d-dm)*w[:,None]).T@(h-hm)
        errors[g]=[np.sum((dm-target['means'][g])**2*WEIGHTS),
                   np.sum(((dd-target['dd'][g])**2).mean(1)*WEIGHTS),
                   np.sum(((dh-target['dh'][g])**2).mean(1)*WEIGHTS)]
    weights=target['masses']*represented
    if weights.sum():weights/=weights.sum()
    mean,dd,dh=weights@errors
    return dict(loss=mean+.5*dd+.5*dh,mean=mean,delta_cov=dd,history_cov=dh,
                weights=weights,represented=represented)


class TemporalIndependentTests(unittest.TestCase):
    def setUp(self):
        self.values=fixture();self.module=TemporalMomentTargets(*self.values,full_names=FULL)

    def test_frozen_target_numpy_oracle(self):
        t=target_oracle(*self.values[:5]);m=self.module
        mapping={'row_quota_probabilities':'p','global_delta_mean':'dm','global_delta_std':'ds',
                 'global_history_mean':'hm','global_history_std':'hs','group_delta_means':'means',
                 'group_history_means':'hmeans','group_delta_covariances':'dd',
                 'group_delta_history_covariances':'dh','group_masses':'masses','history_standardized':'history'}
        for name,key in mapping.items():np.testing.assert_allclose(getattr(m,name).cpu().numpy(),t[key],atol=1e-12,rtol=1e-12)
        np.testing.assert_array_equal(m.history_groups.numpy(),t['groups'])
        self.assertEqual(int(m.history_groups[0]),0);self.assertEqual(int(m.history_groups[24]),1)

    def test_ddof1_components_numpy_oracle(self):
        rng=np.random.default_rng(992);p=self.module.row_quota_probabilities.numpy()
        pos=rng.choice(72,96,replace=True,p=p);fake=raw_rows(self.values[0][pos])
        fake[:,0]+=rng.normal(0,4,len(pos));fake[:,19]=np.maximum(fake[:,19]+rng.normal(0,4,len(pos)),0)
        fake[:,2]+=1.;fake[:,20]-=2.
        expected=sample_oracle(fake,pos,self.values);result=self.module.components(torch.tensor(fake),torch.tensor(pos))
        for key in ['loss','mean','delta_cov','history_cov']:self.assertAlmostEqual(float(result[key]),float(expected[key]),places=11)
        np.testing.assert_allclose(result['group_weights'].numpy(),expected['weights'],atol=1e-12,rtol=0)
        np.testing.assert_array_equal(result['represented_mask'].numpy(),expected['represented'])

    def test_weighted_census_is_zero_and_ddof_scope_is_distinct(self):
        raw=raw_rows(self.values[0]);pos=np.arange(72);w=self.module.row_quota_probabilities.numpy()
        audit=self.module.audit(raw,pos,w)
        self.assertLess(audit['loss'],1e-25);self.assertTrue(audit['complete_eligible_census'])
        natural=self.module.audit(raw,pos,np.ones(72))
        self.assertGreater(natural['loss'],1e-8)
        doubled=self.module.audit(np.repeat(raw,2,axis=0),np.repeat(pos,2),np.repeat(w/2,2))
        self.assertLess(doubled['loss'],1e-25);self.assertFalse(doubled['complete_eligible_census'])
        changed=raw.copy();changed[:,0]+=4;changed[:,20]-=3
        expected=sample_oracle(changed,pos,self.values,row_weights=w)
        got=self.module.audit(changed,pos,w)
        for key in ['loss','mean','delta_cov','history_cov']:self.assertAlmostEqual(got[key],expected[key],places=11)

    def test_gradcheck_and_float32_upcast(self):
        pos=torch.tensor(np.r_[np.arange(6),np.arange(24,30),np.arange(48,54)],dtype=torch.long)
        raw=raw_rows(self.values[0][pos.numpy()]);raw[:,19]+=3.
        x=torch.tensor(raw,dtype=torch.float64,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda v:self.module(v,pos),x,eps=1e-6,atol=3e-5,rtol=2e-4,fast_mode=True))
        x32=x.detach().float().requires_grad_(True);loss=self.module(x32,pos);loss.backward()
        self.assertTrue(torch.isfinite(x32.grad).all());self.assertGreater(float(x32.grad.abs().sum()),0)
        self.assertEqual(x32.grad.dtype,torch.float32)

    def test_zero_DI_gradient_and_sparse_empty_groups(self):
        pos=torch.tensor(np.r_[np.arange(6),np.arange(24,30),np.arange(48,54)],dtype=torch.long)
        raw=raw_rows(self.values[0][pos.numpy()]);raw[0,19]=0.
        x=torch.tensor(raw,requires_grad=True);self.module(x,pos).backward();self.assertTrue(torch.isfinite(x.grad).all())
        for module,positions in [(self.module,torch.tensor([0,1,2])),
                                 (TemporalMomentTargets(*self.values,full_names=FULL,min_real_count=100),pos)]:
            v=torch.tensor(raw_rows(self.values[0][positions.numpy()]),requires_grad=True)
            loss=module(v,positions);self.assertEqual(float(loss),0.);loss.backward()
            self.assertTrue(torch.isfinite(v.grad).all());self.assertEqual(float(v.grad.abs().sum()),0.)
        empty=torch.empty((0,21),requires_grad=True)
        loss=self.module(empty,torch.empty(0,dtype=torch.long));self.assertEqual(float(loss),0.);loss.backward()
        self.assertEqual(tuple(empty.grad.shape),(0,21))

    def test_rng_and_frozen_buffers_are_unchanged(self):
        torch.manual_seed(331);np.random.seed(881)
        ts=torch.get_rng_state().clone();ns=np.random.get_state()
        module=TemporalMomentTargets(*self.values,full_names=FULL)
        self.assertTrue(torch.equal(ts,torch.get_rng_state()))
        actual=np.random.get_state();self.assertEqual(ns[0],actual[0]);np.testing.assert_array_equal(ns[1],actual[1]);self.assertEqual(ns[2:],actual[2:])
        before={k:v.clone() for k,v in module.state_dict().items()}
        pos=torch.arange(72);x=torch.tensor(raw_rows(self.values[0]),requires_grad=True)
        module(x,pos).backward();module.audit(x,pos,module.row_quota_probabilities)
        for name,value in before.items():self.assertTrue(torch.equal(value,module.state_dict()[name]))
        json.dumps(module.metadata(),allow_nan=False)

    def test_position_bounds_shapes_and_missing_class_rejected(self):
        x=torch.tensor(raw_rows(self.values[0][:6]))
        for positions in [torch.tensor([0,1,2,3,4,72]),torch.tensor([0,1,2,3,4,-1]),torch.arange(6,dtype=torch.float64)]:
            with self.assertRaises(ValueError):self.module(x,positions)
        bad=x.clone();bad[0,19]=-1
        with self.assertRaises(ValueError):self.module(bad,torch.arange(6))
        values=list(self.values);values[4]=np.r_[values[4],2.]
        with self.assertRaises(ValueError):TemporalMomentTargets(*values,full_names=FULL)

    def test_from_fold_training_only_and_contiguous_dates(self):
        rng=np.random.default_rng(733);n=90
        train=pd.DataFrame({'PM25':rng.uniform(4,150,n),'DI':rng.uniform(0,1000,n),
                            'NO2':rng.uniform(5,80,n),'RI_proxy':rng.uniform(80,160,n),
                            'date':pd.date_range('2018-03-01',periods=n)})
        class PrefixOnlyFold(SimpleNamespace):
            @property
            def validation(self):raise AssertionError('Validation must not be read')
        ids=np.arange(7,n);fold=PrefixOnlyFold(train=train,ids=ids,labels=np.arange(len(ids))%3,
            device='cpu',name='toy',train_end=str(train.date.max().date()),full_names=FULL)
        m=TemporalMomentTargets.from_fold(fold,[5,7,9],min_real_count=2)
        np.testing.assert_array_equal(m.previous_fields.numpy(),train[['PM25','DI','NO2','RI_proxy']].to_numpy()[ids-1])
        self.assertTrue(m.source_metadata['only_real_training_prefix'])
        broken=PrefixOnlyFold(**vars(fold));broken.train=train.copy();broken.train.loc[41:,'date']+=pd.Timedelta(days=1)
        with self.assertRaises(ValueError):TemporalMomentTargets.from_fold(broken,[5,7,9])
        late=PrefixOnlyFold(**vars(fold));late.train_end='2018-03-20'
        with self.assertRaises(ValueError):TemporalMomentTargets.from_fold(late,[5,7,9])

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda_forward_backward_matches_cpu(self):
        pos=np.r_[np.arange(6),np.arange(24,30),np.arange(48,54)]
        raw=raw_rows(self.values[0][pos]);raw[:,0]+=2.;raw[:,19]+=3.
        cpu=torch.tensor(raw,requires_grad=True);cpuloss=self.module(cpu,torch.tensor(pos,dtype=torch.long));cpuloss.backward()
        gpu=torch.tensor(raw,device='cuda',requires_grad=True);gm=TemporalMomentTargets(*self.values,full_names=FULL).cuda()
        gl=gm(gpu,torch.tensor(pos,device='cuda',dtype=torch.long));gl.backward()
        self.assertAlmostEqual(float(cpuloss),float(gl.cpu()),places=10)
        np.testing.assert_allclose(cpu.grad.numpy(),gpu.grad.cpu().numpy(),atol=2e-11,rtol=2e-10)


if __name__=='__main__':
    torch.set_num_threads(4)
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(TemporalIndependentTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    path=ROOT/'outputs/temporal_consistency_gan_20261014/diagnostics/independent_temporal_loss_smoke.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    report=dict(passed=result.wasSuccessful(),tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),
        skipped=len(result.skipped),CUDA_available=torch.cuda.is_available(),no_training=True,
        loss_module_sha256=hashlib.sha256((ROOT/'temporal_consistency_losses.py').read_bytes()).hexdigest(),
        smoke_test_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        oracle='Independent NumPy weighted ddof0 target/audit and unweighted minibatch ddof1 reductions; fixed D-axis matrix weights',
        checks=['history group boundaries','quota probabilities and population moments','no fake group','float64 gradcheck',
                'float32 upcast gradient','DI=0 finite gradients','empty/insufficient/excluded group zero gradients',
                'constructor RNG preserved','buffers unchanged','from_fold prefix and date guards','CPU/CUDA gradient equivalence'])
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    sys.exit(0 if result.wasSuccessful() else 1)
