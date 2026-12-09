"""Time-varying OU models of the latents: data, models, losses, training, plots and sampling.
Library only; the entry point is OU_process/train_ou.py (./train_ou.sh)."""
import sys
import math
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.nn.functional import silu, softplus

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))                # Analysis and Condition_model live next to OU_process/
from Analysis.utils import load_invert
from Condition_model.forecasting import ALPHA_CONST


# ----------------------------------------------------------------------------- data
def get_window(meta, data_dir, std=2660):
    '''Expect meta is [N, 2]
    where N is the number of windows
    and for each n there would be a traj_idx, and anchor idx

    the input should be torch data and the output is also torch data.

    if you want to optimize this implement
    there would be multiple windows sample from one trajectory
    you can try to read each trajectory only once 
    '''

    if meta.device.type == 'cuda':
        meta = meta.cpu()


    N = meta.shape[0]
    traj_ids = meta[:, 0]
    anchor_ids = meta[:, 1]
    windows = torch.empty((N, 24, 2, 64, 64))
    X0s = torch.empty((N, 2, 64, 64))
    hit = {}
    
    for i in range(N):

        traj_id = traj_ids[i]
        if not isinstance(traj_id, int):
            traj_id = int(traj_id.item())

        if traj_id in hit: 
            traj = hit.get(traj_id)
        else:
            file_name = data_dir / f'sqg_N64_1hrly_{traj_id}.npy'
            traj = np.load(file_name)
            hit[traj_id] = traj

        anchor_id = anchor_ids[i]
        if not isinstance(anchor_id, int):
            anchor_id = int(anchor_id.item())

        physical_window = traj[(anchor_id+1):anchor_id+25, ... ]
        X0s[i] = torch.as_tensor(traj[anchor_id] / std)
        windows[i] = torch.as_tensor(physical_window.astype(np.float32) / std)
    return windows, X0s


class TrajDataset():
    """Trajectory-wise batches on the factored (lead, ch, x, y) grid.

    Z: (n, L, C, H, W) latents of the split, kept as is (no flattening, no index arrays).
    lead: (K,) = leads 2..L of the transitions; Z index k is lead k+1, so z_next = Z[:, 1:] is at `lead`.
    Optional X0 (condition=True): (n, 2, 64, 64) physical state at the anchor, standardised in get_window().
    A batch is (lead, z_prev, z_next, x0) with z_prev / z_next of shape (b, K, C, H, W) and x0 None
    when condition=False."""
    def __init__(self, path, split, device, traj_per_batch=8, physical_dir=PROJECT_ROOT / 'Data' / 'val',
                 condition=False, train_frac=0.8):
        Z, traj_ids, anchors = load_invert(path)
        n_train = int(len(Z) * train_frac)
        part = slice(None, n_train) if split == 'train' else slice(n_train, None)   # split exactly once
        self.meta = traj_ids[part]
        self.Z = torch.from_numpy(Z[part]).to(device)                   # (n, L, C, H, W)
        if condition:
            meta = torch.tensor(np.stack([traj_ids[part], anchors[part]], 1))
            _, X0 = get_window(meta, physical_dir)                      # only this split's windows are read
            self.X0 = X0.float().to(device)                             # (n, 2, 64, 64)
        else:
            self.X0 = None

        self.n, self.L, self.C, self.H, self.W = self.Z.shape
        self.lead = torch.arange(2, self.L + 1, dtype=torch.float32, device=device)   # (K,), K = L-1
        self.size = self.n * (self.L - 1) * self.C * self.H * self.W   # number of loss terms per epoch
        self.traj_per_batch = traj_per_batch                            # batch size in trajectories

    def iterate_batches(self):
        # one pass over the split in random order, without replacement
        perm = torch.randperm(self.n, device=self.Z.device)
        for start in range(0, self.n, self.traj_per_batch):
            idx = perm[start:start + self.traj_per_batch]
            z = self.Z[idx]                                             # (b, L, C, H, W)
            yield self.lead, z[:, :-1], z[:, 1:], None if self.X0 is None else self.X0[idx]


# ----------------------------------------------------------------------------- embeddings
class PositionalEmbedding(torch.nn.Module):
    def __init__(self, num_channels, max_positions=24, endpoint=False):
        super().__init__()
        self.num_channels = num_channels
        self.max_positions = max_positions
        self.endpoint = endpoint

    def forward(self, x):
        #FROMTRACE:
        # num_channels decide how long the output will be
        # max_position decides the slowest wave

        # Define the frequencies domain from [0, num_channels//2]
        # Normalise the frequencies domain to [0, 1]
        # For each f: x = x * max_positions^(-f)
        freqs = torch.arange(start=0, end=self.num_channels //
                             2, dtype=torch.float32, device=x.device)
        freqs = freqs / (self.num_channels // 2 - (1 if self.endpoint else 0))
        freqs = (1 / self.max_positions) ** freqs
        x = x.ger(freqs.to(x.dtype))
        x = torch.cat([x.cos(), x.sin()], dim=1)
        return x

class FourierEmbedding(torch.nn.Module):
    # num_channels = 0 gives an empty embedding (coordinate ignored)
    def __init__(self, num_channels, period=64):
        super().__init__()
        n_freq = num_channels // 2                    # F = num_channels / 2
        freqs = torch.arange(1, n_freq + 1, dtype=torch.float32) / period
        self.register_buffer('freqs', freqs)

    def forward(self, x):
        # Outer product
        x = x.ger((2 * np.pi * self.freqs).to(x.dtype))
        x = torch.cat([x.cos(), x.sin()], dim=1)
        return x


# ----------------------------------------------------------------------------- models
class TimeVaryingOU(torch.nn.Module):
    """x0-free model: sigma, c2 as a function of (lead, ch, y) only.

    lead -> positional embedding,
    ch -> nn.Embedding(2, d), 
    x / y -> Fourier embedding
    n_hidden MLP layers with SiLU, softplus heads.

    The MLP is evaluated on the factored grid: K leads x C channels x (H if x_dim else 1) x W.
    fit_sigma=True  -> forward returns (sigma, c2), each (1, K, C, H|1, W)
    fit_sigma=False -> forward returns c2 only
    out_dim overrides the head size when the MLP is used as a feature network (X0ConditionedOU)."""
    def __init__(self, emb_dim=64, hidden_dim=256, n_hidden=1, x_dim=0, y_dim=2, fit_sigma=True,
                 out_dim=None, C=2, H=64, W=64):
        super().__init__()
        self.fit_sigma = fit_sigma
        self.x_dim = x_dim
        self.t_emb = PositionalEmbedding(emb_dim)
        self.x_emb = FourierEmbedding(x_dim)
        self.y_emb = FourierEmbedding(y_dim)
        self.ch_emb = torch.nn.Embedding(C, emb_dim)
        # coordinate axes of the box (not saved in the state dict)
        self.register_buffer('chs', torch.arange(C, dtype=torch.float32), persistent=False)   # float: meshgrid needs one dtype
        self.register_buffer('xs', torch.arange(H, dtype=torch.float32), persistent=False)
        self.register_buffer('ys', torch.arange(W, dtype=torch.float32), persistent=False)

        in_dim = emb_dim + x_dim + y_dim + emb_dim
        dims = [in_dim] + [hidden_dim] * n_hidden
        self.layers = torch.nn.ModuleList(
            torch.nn.Linear(d_in, d_out) for d_in, d_out in zip(dims[:-1], dims[1:])
        )
        n_heads = 2 if fit_sigma else 1
        self.out = torch.nn.Linear(hidden_dim, out_dim or n_heads)
        torch.nn.init.zeros_(self.out.weight)
        torch.nn.init.zeros_(self.out.bias)
        # start exactly at the constant OU: alpha = ALPHA_CONST <=> c2 = -2 log(alpha),
        # and bias = softplus^-1(c2) = log(exp(c2) - 1)  (~ -0.035);  sigma = 1 (softplus(0.541) = 1)
        c2_bias = math.log(math.expm1(-2 * math.log(ALPHA_CONST)))
        self.out.bias.data[:n_heads] = torch.tensor([0.541, c2_bias] if fit_sigma else [c2_bias])

    def features(self, lead):
        """lead: (K,) -> MLP output (K, C, H|1, W, out_dim). Each (lead, ch, x, y) is evaluated once."""
        xs = self.xs if self.x_dim else self.xs[:1]                     # x ignored -> a single x
        t, c, x, y = torch.meshgrid(lead, self.chs, xs, self.ys, indexing='ij')
        h = torch.cat([self.t_emb(t.reshape(-1)), self.x_emb(x.reshape(-1)),
                       self.y_emb(y.reshape(-1)), self.ch_emb(c.reshape(-1).long())], dim=1)
        for layer in self.layers:
            h = silu(layer(h))
        return self.out(h).view(*t.shape, -1)

    def forward(self, lead, x0=None):                                   # x0 is accepted and ignored
        h = softplus(self.features(lead)[None]) + 1e-6                  # (1, K, C, H|1, W, n_heads)
        return (h[..., 0], h[..., 1]) if self.fit_sigma else h[..., 0]


class HandFeatures(torch.nn.Module):
    """Fixed per-pixel descriptors of x0: value, gradient magnitude and Laplacian of each
    channel (periodic central finite differences), standardised with train-set statistics.
    Output (b, 6, 64, 64)."""
    def __init__(self):
        super().__init__()
        self.r = 6
        self.register_buffer('mu', torch.zeros(self.r))
        self.register_buffer('sd', torch.ones(self.r))

    def raw(self, x0):
        dx = (torch.roll(x0, -1, 2) - torch.roll(x0, 1, 2)) / 2
        dy = (torch.roll(x0, -1, 3) - torch.roll(x0, 1, 3)) / 2
        lap = torch.roll(x0, -1, 2) + torch.roll(x0, 1, 2) + torch.roll(x0, -1, 3) + torch.roll(x0, 1, 3) - 4 * x0
        return torch.cat([x0, (dx**2 + dy**2).sqrt(), lap], 1)

    def fit(self, X0):
        with torch.no_grad():
            f = self.raw(X0)
            self.mu.copy_(f.mean((0, 2, 3)))
            self.sd.copy_(f.std((0, 2, 3)) + 1e-6)

    def forward(self, x0):
        return (self.raw(x0) - self.mu[None, :, None, None]) / self.sd[None, :, None, None]


class CNNFeatures(torch.nn.Module):
    """Fully convolutional net on x0 (optionally plus HandFeatures(x0)) -> (b, r, 64, 64) learned per-pixel features.
    3x3 convolutions with circular padding (periodic box) and increasing dilation, so the
    receptive field grows to ~63 px (the whole box) with dilations [1, 2, 4, 8, 16, 1]. Translation-equivariant:
    it reacts to the flow pattern around a pixel, never to the pixel's absolute position.
    Tuned (sigma + c2): whole-box context, dropout 0.1 -> val nll 0.066 with hand features, 0.067 without."""
    def __init__(self, r=32, width=32, dilations=(1, 2, 4, 8, 16, 1), hand=False, dropout=0.1):
        super().__init__()
        self.hand = HandFeatures() if hand else None
        c = 2 + (self.hand.r if hand else 0)
        layers = []
        for d in dilations:
            layers += [torch.nn.Conv2d(c, width, 3, padding=d, dilation=d, padding_mode='circular'), torch.nn.SiLU()]
            if dropout > 0:
                layers.append(torch.nn.Dropout2d(dropout))     # channel dropout: the wide net over-fits the 120 train x0 fields without it
            c = width
        layers += [torch.nn.Conv2d(c, r, 1)]
        self.net = torch.nn.Sequential(*layers)
        self.r = r

    def forward(self, x0):
        inp = x0 if self.hand is None else torch.cat([x0, self.hand(x0)], 1)
        return self.net(inp)


class X0ConditionedOU(torch.nn.Module):

    def __init__(self, feat=None, emb_dim=64, hidden_dim=256, n_hidden=1, x_dim=0, y_dim=2, fit_sigma=True):
        super().__init__()
        self.feat = feat if feat is not None else CNNFeatures()
        self.r = self.feat.r
        self.fit_sigma = fit_sigma
        self.n_heads = 2 if fit_sigma else 1
        self.point = TimeVaryingOU(emb_dim, hidden_dim, n_hidden, x_dim, y_dim, fit_sigma=fit_sigma,
                                   out_dim=self.n_heads * (1 + self.r))

    def forward(self, lead, x0):
        o = self.point.features(lead)                                   # (K, C, H|1, W, n + n*r)
        n = self.n_heads
        base, A = o[..., :n], o[..., n:].unflatten(-1, (n, self.r))     # (K,C,X,W,n), (K,C,X,W,n,r)
        F = self.feat(x0)                                               # (b, r, H, W)
        if A.shape[2] == 1:                                             # x ignored: A is the same for every x
            h = base[None] + torch.einsum('kcwor,brhw->bkchwo', A[:, :, 0], F)
        else:
            h = base[None] + torch.einsum('kchwor,brhw->bkchwo', A, F)
        h = softplus(h) + 1e-6                                          # (b, K, C, H, W, n)
        return (h[..., 0], h[..., 1]) if self.fit_sigma else h[..., 0]


# ----------------------------------------------------------------------------- losses
def sigma_c2_mle(batch, model):
    """Learn sigma and c2. The model is called once on leads 1..L (one CNN pass, one dropout mask),
    then sliced: sigma at lead k-1 and k, c2 on the interval [k-1, k]."""
    lead, z_prev, z_next, x0 = batch                                    # z: (b, K, C, H, W), leads 2..L
    sigma, c2 = model(torch.cat([lead[:1] - 1, lead]), x0)              # leads 1..L
    sigma_prev, sigma_next, c2 = sigma[:, :-1], sigma[:, 1:], c2[:, 1:]
    alpha = torch.exp(-0.5 * c2)                    # dt = 1 h
    one_m_a2 = -torch.expm1(-c2)                    # 1 - alpha^2, stable as alpha -> 1
    xi_prev, xi_next = z_prev / sigma_prev, z_next / sigma_next
    loss = 0.5 * (torch.log(sigma_next**2) + torch.log(one_m_a2) + (xi_next - alpha * xi_prev)**2 / one_m_a2)
    first = (lead == 2).float().view(1, -1, 1, 1, 1)   # transition 1 -> 2 also carries the lead-1 marginal
    loss = loss + first * 0.5 * (torch.log(sigma_prev**2) + xi_prev**2)
    return loss.mean(), loss.numel()


def c2_mle(batch, model):
    """Learn c2 only: z is treated as unit variance, so only alpha = exp(-c2/2) is fitted.
    Serves both models: TimeVaryingOU gets x0=None and ignores it, X0ConditionedOU uses it."""
    lead, z_prev, z_next, x0 = batch
    c2 = model(lead, x0)                            # c^2 on interval [k-1, k], broadcasts to (b, K, C, H, W)
    alpha = torch.exp(-0.5 * c2)                    # dt = 1 h
    one_m_a2 = -torch.expm1(-c2)                    # 1 - alpha^2
    loss = 0.5 * (torch.log(one_m_a2) + (z_next - alpha * z_prev)**2 / one_m_a2)
    return loss.mean(), loss.numel()


def constant_ou_nll(ds, alpha_ref=ALPHA_CONST):
    """Reference line: NLL per loss term of a constant OU (alpha = lag-1 correlation, nothing trained).
    Same loss as c2_mle, so it is only comparable to that one."""
    oma2_ref = 1 - alpha_ref**2
    total_ref = 0.0
    with torch.no_grad():
        for _, z_prev, z_next, _ in ds.iterate_batches():
            loss_ref = 0.5 * (math.log(oma2_ref) + (z_next - alpha_ref * z_prev)**2 / oma2_ref)
            total_ref += loss_ref.mean().item() * loss_ref.numel()
    return total_ref / ds.size


# ----------------------------------------------------------------------------- training
def train(model, train_ds, val_ds, loss_fn, epochs=150, lr=1e-3, weight_decay=1e-4, cosine=True,
          print_every=10, patience=None, min_delta=1e-5):
    """AdamW + cosine learning-rate schedule stepped every batch, as tuned in time-varying.ipynb.
    One epoch = n_traj / traj_per_batch optimizer steps (15 for 120 train trajectories), hence many epochs.

    history['train'/'val'/'lr'][e] is epoch e; epoch 0 is the untrained model (evaluated, not trained).
    The model is left at its LAST epoch. history['best_state'] holds a copy of the best-val state.
    Optional early stop: patience = epochs without val improving by more than min_delta (None = off).
    Note that val nll moves ~5e-4 between epochs and the cosine schedule plans for all `epochs`,
    so early stopping with a small patience cuts the low-lr phase."""
    device = train_ds.Z.device
    model = model.to(device)
    if getattr(getattr(model, 'feat', None), 'hand', None) is not None:
        model.feat.hand.fit(train_ds.X0)                         # standardise hand features with train stats
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = math.ceil(train_ds.n / train_ds.traj_per_batch)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * steps_per_epoch) if cosine else None

    # constant-OU reference: does not depend on the model, so computed once per split
    history = {'loss_ref_train': constant_ou_nll(train_ds), 'loss_ref': constant_ou_nll(val_ds)}
    print(f"constant OU reference  train nll {history['loss_ref_train']:.4f}  val nll {history['loss_ref']:.4f}")

    # epoch 0 = the untrained model, so list index = epoch number in history['train'/'val'/'lr']
    history['train'] = [evaluate(model, train_ds, loss_fn)]
    history['val'] = [evaluate(model, val_ds, loss_fn)]
    history['lr'] = [optimizer.param_groups[0]['lr']]
    print(f"epoch 0/{epochs}  train nll {history['train'][-1]:.4f}  val nll {history['val'][-1]:.4f}")
    best = (history['val'][0], {k: v.detach().clone() for k, v in model.state_dict().items()}, 0)   # (val, state, epoch)
    wait = 0                                                     # epochs since the last val improvement
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for batch in train_ds.iterate_batches():
            loss, n = loss_fn(batch, model)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            total += loss.item() * n
        history['train'].append(total / train_ds.size)
        history['lr'].append(optimizer.param_groups[0]['lr'])

        history['val'].append(evaluate(model, val_ds, loss_fn))
        if history['val'][-1] < best[0] - min_delta:
            best = (history['val'][-1], {k: v.detach().clone() for k, v in model.state_dict().items()}, epoch)
            wait = 0
        else:
            wait += 1

        if epoch % print_every == 0 or epoch == 1 or epoch == epochs:
            print(f"epoch {epoch}/{epochs}  train nll {history['train'][-1]:.4f}  val nll {history['val'][-1]:.4f}")
        if patience is not None and wait >= patience:
            print(f"early stop at epoch {epoch}: no val improvement for {patience} epochs")
            break
    print(f"best val nll {best[0]:.5f} at epoch {best[2]}, last val nll {history['val'][-1]:.5f}")
    history['best_state'] = best[1]
    history['best_epoch'] = best[2]                              # epoch number = index into history['val']; 0 = untrained
    return history


def evaluate(model, ds, loss_fn):
    """Mean loss per loss term over one split: eval mode, no gradients."""
    model.eval()
    total = 0.0
    with torch.no_grad():
        for batch in ds.iterate_batches():
            loss, n = loss_fn(batch, model)
            total += loss.item() * n
    return total / ds.size


def plot_history(history, path, title=''):
    """Train / val nll per epoch (top) and learning rate (bottom), saved to `path`."""
    fig, (ax, ax_lr) = plt.subplots(2, 1, figsize=(7, 6), sharex=True, gridspec_kw={'height_ratios': [3, 1]})
    epochs = np.arange(len(history['train']))                    # 0 = untrained model
    ax.plot(epochs, history['train'], label='train')
    ax.plot(epochs, history['val'], label='val')
    best = history.get('best_epoch', int(np.argmin(history['val'])))   # argmin only for old histories
    ax.scatter(epochs[best], history['val'][best], color='tab:red', zorder=3,
               label=f"best val {history['val'][best]:.4f} (epoch {best})")
    ax.set_ylabel('NLL per loss term')
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    ax_lr.plot(epochs, history['lr'], color='gray')
    ax_lr.set_xlabel('epoch')
    ax_lr.set_ylabel('lr')
    ax_lr.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_loss(history, path):
    """Train / val nll per epoch, saved to `path`."""
    fig, ax = plt.subplots(figsize=(7, 4))
    epochs = np.arange(len(history['train']))                    # 0 = untrained model
    ax.plot(epochs, history['train'], label='train', color='tab:blue')
    ax.plot(epochs, history['val'], label='validation', color='tab:orange')
    # dashed = constant OU on the same split, same colour as the curve it should be compared with
    ax.axhline(history['loss_ref_train'], color='tab:blue', ls='--', label=rf'constant OU, train ($\alpha$={ALPHA_CONST:.3f})')
    ax.axhline(history['loss_ref'], color='tab:orange', ls='--', label='constant OU, validation')
    best = history.get('best_epoch', int(np.argmin(history['val'])))   # argmin only for old histories
    ax.scatter(epochs[best], history['val'][best], color='tab:red', zorder=3,
               label=f"best val {history['val'][best]:.4f} (epoch {best})")
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Negative Log-Likelihood')
    ax.set_xlim(left=0)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- sampling
@torch.no_grad()
def get_latents(latent_shape, model, x0=None, device='cpu', batch=8):
    '''
    Sample latent trajectories from a trained time-varying OU model of fit.py (always with an ensemble).

    latent_shape = (N, E, L, C, H, W): N windows, E members, L leads (index 0 = lead 1).
    model: TimeVaryingOU or X0ConditionedOU from fit.py, already on `device`, called as model(lead, x0).
        fit_sigma=True  -> returns (sigma, c2)
        fit_sigma=False -> returns c2 only, and z is unit variance (sigma = 1), as in c2_mle
    x0: (N, C, H, W) physical state at the anchor, scaled like in training (get_window, std=2660).
        Needed for X0ConditionedOU; may be None for the x0-free TimeVaryingOU.

    Same chain the training loss scores, per pixel:
        xi_1 ~ N(0, 1)
        xi_k = alpha_k * xi_{k-1} + sqrt(1 - alpha_k^2) * noise,   alpha_k = exp(-c2_k / 2)
        z_k  = sigma(lead k) * xi_k
    so Var(z_k) = sigma_k^2 and corr(z_{k-1}, z_k) = alpha_k.
    Returns zs of shape (N, E, L, C, H, W).
    '''
    assert len(latent_shape) == 6, f"you need input a 6 elements tuple, now it's like {latent_shape}"
    N, E, L, C, H, W = latent_shape
    assert x0 is None or x0.shape[0] == N, "Generated latent space data should match the physical condition state."
    fit_sigma = getattr(model, 'fit_sigma', True)
    was_training = model.training
    model.eval()                                            # switch off dropout in the CNN

    lead = torch.arange(1, L + 1, dtype=torch.float32, device=device)   # leads 1..L, one model call
    zs = torch.empty(latent_shape, device=device)
    for s in range(0, N, batch):                            # chunk over windows to bound GPU memory
        x0_b = None if x0 is None else x0[s:s + batch].to(device).float()
        b = min(batch, N - s)
        out = model(lead, x0_b)                             # each (b or 1, L, C, H or 1, W)
        sigma, c2 = out if fit_sigma else (None, out)
        c2 = c2[:, 1:].unsqueeze(1)                         # c2 on [k-1, k] for leads k = 2..L; 1 = ensemble dim
        alpha = torch.exp(-0.5 * c2)
        std_innov = (-torch.expm1(-c2)).sqrt()              # sqrt(1 - alpha^2)
        if fit_sigma:
            sigma = sigma.unsqueeze(1)                      # (b or 1, 1, L, C, H or 1, W), broadcasts over E

        xi = torch.randn(b, E, C, H, W, device=device)      # lead 1 marginal
        zs[s:s + b, :, 0] = sigma[:, :, 0] * xi if fit_sigma else xi
        for k in range(1, L):                               # Z index k is lead k+1, uses c2 index k-1
            xi = alpha[:, :, k - 1] * xi + std_innov[:, :, k - 1] * torch.randn_like(xi)
            zs[s:s + b, :, k] = sigma[:, :, k] * xi if fit_sigma else xi

    model.train(was_training)
    return zs
