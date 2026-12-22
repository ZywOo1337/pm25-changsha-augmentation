"""Same-source, unclipped affine-risk surrogate; no fitting or file access."""
import numpy as np


def pinball(residual,q=.75):
    residual=np.asarray(residual,dtype=float)
    return np.maximum(q*residual,(q-1.)*residual)


def transformed_arrays(arrays,details):
    x=arrays['full_x38'];mask=arrays['rise_mask']
    p=np.asarray(details['rise_probability'],float)
    m=np.asarray(details['mixing_fraction'],float)
    base=np.asarray(details['base_prediction'],float)
    down=np.asarray(details['nonrise_magnitude'],float)
    lag=x[:,20]
    a=(1.-m)*base+m*(lag-(1.-p)*down)
    k=m*p
    if not np.isfinite(a).all() or not np.isfinite(k).all() or (k<=0).any():
        raise ValueError('Strict positive finite k required; no flooring or row deletion')
    z=(arrays['full_y'][mask]-a[mask])/k[mask]
    w=arrays['changed_full_weights'][mask]
    out=dict(full_a=a,full_k=k,full_p=p,full_m=m,full_base=base,full_down=down,
        target_affine=z,risk_weight_rise=w,effective_weight_q75=w*k[mask],
        effective_weight_mse=w*k[mask]**2)
    if any(not np.isfinite(v).all() for v in out.values()):
        raise ValueError('Nonfinite affine transform')
    if (out['effective_weight_q75']<=0).any() or (out['effective_weight_mse']<=0).any():
        raise ValueError('Effective weights underflow; do not silently rescale')
    return out


def identity_checks(arrays,t):
    mask=arrays['rise_mask'];y=arrays['full_y'][mask]
    a,k,z,w=(t[n] for n in ('full_a','full_k','target_affine','risk_weight_rise'))
    a,k=a[mask],k[mask]
    maximum=0.
    for u in (np.full(len(y),-20.),np.zeros(len(y)),np.full(len(y),50.),arrays['full_delta'][mask]):
        for direct,equivalent in ((w*.5*(y-(a+k*u))**2,t['effective_weight_mse']*.5*(z-u)**2),
            (w*pinball(y-(a+k*u)),t['effective_weight_q75']*pinball(z-u))):
            relative=float(np.max(abs(direct-equivalent)/np.maximum(1.,abs(direct))))
            maximum=max(maximum,relative)
            np.testing.assert_allclose(direct,equivalent,rtol=1e-12,atol=1e-10)
    return dict(verified=True,fixed_probes=4,max_relative_error=maximum,
        negative_target_count=int((z<0).sum()),n_rise=len(z),minimum_k=float(k.min()),
        target_min=float(z.min()),target_max=float(z.max()),
        negative_target_q75_effective_weight_share=float(t['effective_weight_q75'][z<0].sum()/t['effective_weight_q75'].sum()),
        negative_target_mse_effective_weight_share=float(t['effective_weight_mse'][z<0].sum()/t['effective_weight_mse'].sum()),
        effective_q75_weight_sum=float(t['effective_weight_q75'].sum()),
        effective_mse_weight_sum=float(t['effective_weight_mse'].sum()),
        equality_applies_to_unclipped_affine_surrogate_only=True)
