"""Latents from the fitted time-varying OU models, for --mode continuous.

Not an entry point: Condition_model.forecasting is the only one. This module
only answers "where do the latents come from" when --latent names an OU arm.

    constant a   z_k = a   z_{k-1} + sqrt(1 - a^2)   eps_k    (forecasting.get_latent_chain)
    OU arm       z_k = a_k z_{k-1} + sqrt(1 - a_k^2) eps_k    a_k = exp(-c2_k / 2)
                                                              from a fitted net

Both arms are c2-only fits: the latents are treated as unit variance, so only
alpha is modelled (Analysis/fit.py, c2_mle). Both were fitted on the Euler
latents of data/invert/from_val (the VAL split), so forecasting on test is
honest.

    ou_no_x0   Analysis/Models/c2_euler_withoutx0.pt   TimeVaryingOU
               c2(lead, ch, y), two Fourier modes in y (Analysis/tvOU.py).
               alpha varies with lead but is flat across the box, so this is
               effectively a per-lead scalar.
    ou_x0      Analysis/Models/c2_euler.pt             X0ConditionedOU
               c2(lead, ch, y, x0). The anchor state goes through a whole-box
               dilated CNN and tilts a per-pixel linear readout (FiLM-style:
               a conditional linear layer, base + A(lead,ch,y) . F(x0)).
               val nll 0.0115, a 7.5x reduction. Box-mean alpha is the SAME as
               the x0-free arm; what x0 buys is the spatial pattern (per-pixel
               alpha spans 0.35..0.92 against 0.767..0.774).
"""
import os
import sys
from pathlib import Path

import torch

# Analysis/ is not a package and fit.py does `from utils import *`, so it has to
# be imported with Analysis on sys.path. Put it FIRST: `utils` must resolve to
# Analysis/utils.py, not Condition_model/utils.py (which is only ever imported
# as Condition_model.utils, so the two never collide in sys.modules).
ANALYSIS = Path(__file__).resolve().parents[1] / 'Analysis'
if str(ANALYSIS) not in sys.path:
    sys.path.insert(0, str(ANALYSIS))
os.environ.setdefault('MPLBACKEND', 'Agg')          # Analysis/utils.py imports pyplot

from fit import CNNFeatures, TimeVaryingOU, X0ConditionedOU   # noqa: E402
from utils import get_latents as ou_latents                   # noqa: E402

MODELS = ANALYSIS / 'Models'

# Architectures must match the fits exactly, or the state dicts will not load.
# ou_no_x0 : the model of Analysis/tvOU.py (y_dim 4).
#            val_nll is the value recorded in data/forecasting/ou_no_x0/meta.json,
#            measured on the checkpoint that wrote that folder (sha 196dc9...);
#            the file on disk has since been refitted.
# ou_x0    : the CONFIG of Analysis/tvOU_x0.py; saved at the last epoch.
ARMS = {
    'ou_no_x0': dict(
        ckpt=MODELS / 'c2_euler_withoutx0.pt',
        build=lambda: TimeVaryingOU(emb_dim=64, hidden_dim=256, n_hidden=1,
                                    x_dim=0, y_dim=4, fit_sigma=False),
        needs_x0=False,
        note='c2(lead, ch, y), two Fourier modes in y: no x0 anywhere',
        val_nll=0.08694,
    ),
    'ou_x0': dict(
        ckpt=MODELS / 'c2_euler.pt',
        build=lambda: X0ConditionedOU(
            CNNFeatures(r=32, width=32, dilations=(1, 2, 4, 8, 16, 1),
                        hand=False, dropout=0.1),
            emb_dim=64, hidden_dim=256, n_hidden=1, x_dim=0, y_dim=2,
            fit_sigma=False),
        needs_x0=True,
        note='c2(lead, ch, y, x0): whole-box dilated CNN on the anchor state',
        val_nll=0.01154,
    ),
}


def load_arm(arm, device):
    """Build the architecture, load the checkpoint strictly, return it in eval mode."""
    spec = ARMS[arm]
    assert spec['ckpt'].exists(), f"missing checkpoint: {spec['ckpt']}"
    model = spec['build']()
    model.load_state_dict(torch.load(spec['ckpt'], map_location='cpu'), strict=True)
    model = model.to(device).eval()
    print(f"{arm}: {spec['ckpt'].name}, "
          f"{sum(p.numel() for p in model.parameters())} parameters, "
          f"val nll {spec['val_nll']:.5f}")
    print(f"  {spec['note']}")
    return model


class _Contiguous(torch.nn.Module):
    """Pass-through wrapper that makes the model's c2 contiguous. Needed for pairing.

    Both nets end in `h[..., 0]`, a strided VIEW of the (..., n_heads) tensor, so
    c2 comes back non-contiguous. Analysis.get_latents then builds alpha from it
    (also non-contiguous), and `alpha[:, :, k-1] * xi` inherits that layout, so
    the `torch.randn_like(xi)` of the NEXT step fills a non-contiguous tensor --
    which draws the same count of normals but lays them out in a different order,
    walking this arm off the innovation stream the other arms use.

    X0ConditionedOU is where it bites: its alpha has a full H, so the product
    keeps the odd layout. TimeVaryingOU's alpha has H=1, so broadcasting already
    produces a fresh contiguous result and the stream stays aligned either way.

    One .contiguous() on the model output costs 1.5 MB and nothing measurable,
    and keeps every arm bit-paired. Verified: with it, the whole 24-lead chain
    rebuilds exactly (max error 0.0) from the alpha=0 arm's innovations.
    """
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.fit_sigma = inner.fit_sigma        # get_latents reads this off the model

    def forward(self, lead, x0=None):
        out = self.inner(lead, x0)
        return (out[0].contiguous(), out[1].contiguous()) if self.fit_sigma \
            else out.contiguous()


def make_latent_fn(model, needs_x0):
    """A latent_fn for perform_continuous_forecasting, one window at a time.

    x0 arrives from the forecast loop already divided by NORM_STD (2660), which
    is exactly the scaling Analysis/utils.get_window used for training, so it
    goes to the net as is.

    One window per call (N=1) matters for the pairing: Analysis.get_latents then
    draws randn(1, ens, C, H, W) for lead 1 and one randn_like per lead, the
    same stream in the same order as forecasting.get_latent_chain. Same
    per-window seed therefore gives every arm the same innovations, and a
    bit-identical lead-1 latent.
    """
    model = _Contiguous(model).eval()

    def latent_fn(x0, ens, n_lead, device):
        x0_b = x0[None].to(device).float() if needs_x0 else None
        z = ou_latents((1, ens, n_lead, *x0.shape), model, x0=x0_b, device=device)
        return z[0]                                  # (ens, L, C, H, W)
    return latent_fn


def report_alpha(model, needs_x0, n_lead, device):
    """Print what the fitted chain does, so the log says which alpha ran."""
    lead = torch.arange(1, n_lead + 1, dtype=torch.float32, device=device)
    x0 = torch.zeros(1, 2, 64, 64, device=device) if needs_x0 else None
    with torch.no_grad():
        c2 = model(lead, x0)
    a = torch.exp(-0.5 * c2)[:, 1:]                  # transitions 2..L
    am = a.mean((2, 3, 4))[0]
    rho = torch.cumprod(am, 0)
    where = ' (at x0 = 0, so indicative only)' if needs_x0 else ''
    print(f'  alpha_2 {am[0]:.3f} -> alpha_{n_lead} {am[-1]:.3f}, '
          f'rho(1,{n_lead}) {rho[-1]:.4f}{where}')
