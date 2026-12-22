"""Paired gradient-routing experiment; original trainer remains unmodified.

Only DI/RI covariance gradients into environmental output coordinates are
stopped. Forward losses, peak penalty, critic, reconstruction and moments are
unchanged. This is a surrogate-gradient extension, not the exact disclosed
objective gradient. Shared network parameters can still change environments.
Run sequentially: the legacy trainer's loss hook is temporarily patched.
"""
from pathlib import Path
from unittest.mock import patch
import seasonal_conditional_gan_20261017 as base
import torch
from torch.nn import functional as F

def physical_losses_pm_only(fake, train_std, peak_scaled, tolerance=.01):
    def cov(a,b):
        return ((a-a.mean())*(b-b.mean())).mean()
    y=fake[:,0]
    di=cov(y,fake[:,19].detach())/(train_std[0]*train_std[19])
    ri=cov(y,fake[:,20].detach())/(train_std[0]*train_std[20])
    return dict(peak=F.relu(y-peak_scaled).square().mean(),
                diffusion=F.relu(di-tolerance),chemistry=F.relu(-ri-tolerance),
                cov_di=di,cov_ri=ri)

def train(bundle, seed, out, route):
    if route not in {"joint", "pm_only"}:
        raise ValueError("Unplanned gradient route")
    fn=base.physical_losses if route=="joint" else physical_losses_pm_only
    with patch.object(base,"physical_losses",fn):
        result=base.train_generator(bundle,False,True,seed,out)
    base._json(Path(out)/"gradient_route.json",dict(
        route=route,season_conditioning=False,
        environmental_output_detached_for_covariance_only=route=="pm_only",
        environmental_outputs_still_trained_by_adversary_reconstruction_moments=True,
        shared_parameters_can_change_environment=True,
        final_epoch_only=True,source_trainer_sha256=base.sha256(base.__file__)))
    return result

def self_test():
    # Both violated directions are present. Scalars/PM gradients must match,
    # environmental direct gradients must vanish only in the proposed route.
    x=torch.zeros(4,21)
    x[:,0]=torch.tensor([0.,1.,2.,3.])
    x[:,19]=x[:,0];x[:,20]=3-x[:,0]
    a=x.clone().requires_grad_(True);b=x.clone().requires_grad_(True)
    std=torch.ones(21)
    old=base.physical_losses(a,std,2.)
    new=physical_losses_pm_only(b,std,2.)
    for key in old:torch.testing.assert_close(old[key],new[key],rtol=0,atol=0)
    ga=torch.autograd.grad(old["diffusion"]+old["chemistry"],a)[0]
    gb=torch.autograd.grad(new["diffusion"]+new["chemistry"],b)[0]
    torch.testing.assert_close(ga[:,0],gb[:,0],rtol=0,atol=0)
    assert ga[:,1:].abs().sum()>0 and gb[:,1:].abs().sum()==0
    # The soft peak term still penalizes an output above the training maximum.
    peak_grad=torch.autograd.grad(physical_losses_pm_only(b,std,2.)["peak"],b)[0]
    assert peak_grad[-1,0]>0
    # Satisfied constraints have zero gradient, not an attraction to the margin.
    z=x.clone();z[:,19]=-z[:,0];z[:,20]=z[:,0];z.requires_grad_(True)
    p=physical_losses_pm_only(z,std,10.)
    assert float(p["diffusion"]+p["chemistry"])==0
    assert torch.autograd.grad(p["diffusion"]+p["chemistry"],z)[0].abs().sum()==0
    return {"same_forward_loss":True,"same_direct_PM_gradient":True,
            "direct_environment_covariance_gradient_removed":True,
            "soft_peak_active":True,"satisfied_constraints_zero_gradient":True}

if __name__=="__main__":
    print(self_test())
