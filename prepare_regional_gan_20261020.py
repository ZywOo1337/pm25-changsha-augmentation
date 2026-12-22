"""Create an auditable regional-conditioning derivative; never edit old trainer."""
from pathlib import Path
import hashlib,json

ROOT=Path(__file__).resolve().parent
def main():
    source=ROOT/"patent_lipschitz_gan_20261020.py"
    target=ROOT/"patent_regional_gan_20261020.py"
    if target.exists():raise FileExistsError(target)
    text=source.read_text(encoding="utf-8")
    # The old two-channel optional seasonal input becomes two real-valued
    # same-day neighbour inputs. Both-off has identical computation/parameters.
    text=text.replace("SeasonalGenerator","RegionalGenerator").replace("SeasonalCritic","RegionalCritic")
    text=text.replace("season_on","regional_on").replace("seasons","regional").replace("season","regional_state")
    old='    if not torch.all((regional == 0) | (regional == 1)) or not torch.all(regional.sum(1) == 1):\n        raise ValueError("regional require two exclusive one-hot columns even for off arms.")\n'
    assert old in text
    text=text.replace(old,'    # Regional channels are continuous training-scaled neighbour concentrations.\n')
    text=text.replace("regional[N,2] onehot","regional[N,2] continuous")
    header='''# Derived mechanically from patent_lipschitz_gan_20261020.py.
# Scientific intervention: optional same-day neighbour PM in G AND D.
# Two-channel capacity, losses, optimizers, budgets and RNG plans unchanged.
# Previous seasonal conditioning is not used by this experiment.
# Standard cGAN conditioning: https://arxiv.org/abs/1411.1784
'''
    text=header+text[text.index('"""'):]
    target.write_text(text,encoding="utf-8")
    receipt=dict(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                 target=str(target),target_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                 transformation="Rename optional two-channel conditioning; allow continuous values. Otherwise identical code.",
                 off_equivalence="When regional_on=False both channels are zero; old LP season_off checkpoints remain algebraically identical.")
    (ROOT/"regional_gan_derivation_20261020.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")
if __name__=="__main__":main()
