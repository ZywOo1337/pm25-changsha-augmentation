"""Make a preserved trainer variant with one scientific intervention + logging."""
from pathlib import Path
import hashlib,json

root=Path(__file__).resolve().parent
source=root/"seasonal_conditional_gan_20261017.py"
target=root/"patent_lipschitz_gan_20261020.py"
if target.exists():raise FileExistsError(target)
s=source.read_text(encoding="utf-8")
old='"gradient_penalty": 10.0, "reconstruction_weight": 2.0,'
assert s.count(old)==1
s=s.replace(old,'"gradient_penalty": 10.0, "gradient_penalty_mode": "lp", "reconstruction_weight": 2.0,')
old='gp = (gradients.norm(2, dim=1) - 1).square().mean()'
new='''norm = gradients.norm(2, dim=1)
                    if cfg["gradient_penalty_mode"] not in {"lp", "gp"}:
                        raise ValueError("Unplanned critic penalty")
                    gp = (F.relu(norm - 1) if cfg["gradient_penalty_mode"] == "lp" else norm - 1).square().mean()'''
assert s.count(old)==1;s=s.replace(old,new)
old='''                    optd.zero_grad(set_to_none=True)
                    ld.backward()'''
new='''                    first_d = epoch == cfg["warmup_epochs"] and ib == 0 and step == 0
                    if first_d:
                        d_before = _state(d)
                    optd.zero_grad(set_to_none=True)
                    ld.backward()
                    if first_d:
                        torch.save(dict(before=d_before, context=c, actual=actual,
                            fake=fake_d, labels=regime, seasons=season, alpha=alpha,
                            loss=float(ld.detach()), penalty=float(gp.detach()),
                            norms=norm.detach(), gradients={k:p.grad.detach().clone() for k,p in d.named_parameters()},
                            mode=cfg["gradient_penalty_mode"]), out / "first_critic_update_witness.pt")'''
assert s.count(old)==1;s=s.replace(old,new)
header='''# Derived from seasonal_conditional_gan_20261017.py; original preserved.
# Only scientific intervention: WGAN-LP versus WGAN-GP critic regularization.
# Petzka et al., ICLR 2018, arXiv:1709.08894v2, Eq.(8).
# All generator physics, architecture, sampling and optimizer settings unchanged.
'''
target.write_text(header+s,encoding="utf-8")
(root/"lipschitz_trainer_derivation_20261020.json").write_text(json.dumps({
    "source":str(source),"source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
    "target":str(target),"target_sha256":hashlib.sha256(target.read_bytes()).hexdigest(),
    "scientific_change":"squared(max(gradient_norm-1,0)) instead of squared(gradient_norm-1)",
    "instrumentation_change":"save first critic step for independent replay",
    "citation":"https://arxiv.org/pdf/1709.08894v2",
    "author_code":"https://github.com/lukovnikov/improved_wgan_training/blob/master/gan_toy.py#L95-L110"
},ensure_ascii=False,indent=2),encoding="utf-8")
print(target)
