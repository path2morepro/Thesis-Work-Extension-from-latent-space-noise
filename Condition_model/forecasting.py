"""Every forecast goes through this module, and forecasting.sh calls only it.

    python -m Condition_model.forecasting --mode continuous --latent 0
    python -m Condition_model.forecasting --mode continuous --latent 1
    python -m Condition_model.forecasting --mode continuous --latent ou_no_x0
    python -m Condition_model.forecasting --mode continuous --latent ou_x0
    python -m Condition_model.forecasting --mode arci       --latent constant

    main()                          the only command line, dispatches on --mode
      arci       -> perform_arci_forecasting        whole test trajectories,
                                                    re-anchoring every 24 leads
      continuous -> perform_continuous_forecasting  leads 1..24 from one anchor
    forecasting()                   the only call to sampler.sample

--latent is 0 (uncorrelated), 1 (fixed), constant (ALPHA_CONST), any other
number as the constant alpha, or an OU arm of Condition_model.latents.
"""
import argparse
import json
import time

import numpy as np
import torch
from tqdm.asyncio import tqdm

from .samplers import CondSampler
from .config import SAVE_PATH, MAX_LEAD, DATA_PATH, DATA_TRAIN, DATA_VAL, DATA_TEST
from .dataset import SQGDataset
from .utils import plot_metrics, print_metrics, MetricAccumulator, _sha256


def get_latent_chain(ens, n, sample_shape, alpha=1.0, device='cpu'):
    """One AR(1) noise chain of length n per ensemble member.

        z_1 = eps_1,   z_k = alpha z_{k-1} + sqrt(1 - alpha^2) eps_k

    so corr(z_i, z_j) = alpha**|i-j|. The arci mode draws ONE chain over the
    whole rollout, so the correlation runs across the 24 / 48 / 72 / 96 window
    edges with no reset -- which is what the latent SDE we are fitting claims.
    The continuous mode draws one chain per window.

    Draw order: z_1 for every member, then one innovation per lead for every
    member. The per-window seed of perform_continuous_forecasting and the OU
    latents of Condition_model.latents rely on exactly this order.

    Variance preserving: every z[:, i] is standard normal.
    alpha=1.0 is fixed noise, alpha=0.0 is independent noise.

    Returns:
        z : (ens, n, C, H, W)
    """
    C, H, W = sample_shape

    z = torch.zeros((ens, n, C, H, W), device=device)
    z[:, 0] = torch.randn((ens, C, H, W), device=device)
    a = torch.tensor(float(alpha), device=device)

    for i in range(1, n):
        noise = torch.randn((ens, C, H, W), device=device)
        z[:, i] = a * z[:, i - 1] + (1 - a ** 2).sqrt() * noise

    return z


def forecasting(sampler, z, x0, max_lead=MAX_LEAD, micro_batch=None):
    """Direct forecast of leads 1..L from x0: the ONLY call to sampler.sample.

    Every lead is its own map Phi(x0, tau) from the same initial state; nothing
    is chained in the physical state here. arci() chains windows of this.

    Args:
        sampler     : CondSampler, already loaded
        z           : (ens, L, C, H, W) latents, lead 1 first
        x0          : (ens, C, H, W) one initial state per member, or
                      (C, H, W) shared by all members
        max_lead    : the lead label is k / max_lead. It is never divided by L:
                      the model has no notion of absolute time, so the first
                      step of a short final arci window is still 1/24.
        micro_batch : rows (member x lead) per sampler call; None sends the
                      whole window at once. Rows are independent conditional
                      samples and the network has no cross-batch operation (73
                      GroupNorm, zero BatchNorm), so this is exact in exact
                      arithmetic. In fp32 it is NOT bit-identical -- measured
                      max|diff| ~9e-6, because the batch size feeds into the
                      reduction order inside the conv/matmul kernels -- which is
                      ~3000x below the lead-1 RMSE (2.6e-2), so it cannot move
                      any metric. A genuine row misalignment would show at O(1)
                      (swapping two members gives 1.2).

    Returns:
        pred : (ens, L, C, H, W) on cpu
    """
    ens, L, C, H, W = z.shape
    if x0.dim() == 3:
        x0 = x0.unsqueeze(0).expand(ens, C, H, W)

    labels = torch.arange(1, L + 1, dtype=torch.float32, device=z.device) / max_lead

    # batch-major / lead-minor: [m0 l1..lL, m1 l1..lL, ...]
    # z0, x_t and lead_times must all agree on it.
    z0   = z.reshape(ens * L, C, H, W)
    x_t  = x0.repeat_interleave(L, dim=0)
    lead = labels.repeat(ens)

    # All three tensors are built in the same order and sliced identically, so
    # each chunk stays self-consistent and torch.cat restores the row order.
    rows = ens * L
    cap  = rows if micro_batch is None else micro_batch
    if cap >= rows:
        pred = sampler.sample(z0=z0, x_t=x_t, lead_times=lead)
    else:
        pred = torch.cat([
            sampler.sample(z0=z0[s:s + cap],
                           x_t=x_t[s:s + cap],
                           lead_times=lead[s:s + cap])
            for s in range(0, rows, cap)
        ], dim=0)

    return pred.reshape(ens, L, C, H, W)                         # sample() returns cpu


def arci(
    sampler,
    traj,
    anchor=0,
    max_lead=MAX_LEAD,
    alpha=0.5,
    ens=20,
    latent_fn=None,
    device='cpu',
    micro_ens=5,
):
    """AR + continuous-lead forecasting of ONE trajectory, from `anchor` to its end.

    The model only knows direct leads 1..max_lead, so reaching the end of a
    100-frame trajectory means re-anchoring on its own forecast every max_lead
    steps. There is no n_ar / max_ar knob: the number of windows is whatever it
    takes to cover the trajectory, ceil(n / max_lead). The old code derived
    n_ar with a floor division and silently dropped the tail -- with anchor=0 it
    stopped at state 96 and never forecast 97, 98, 99.

    Args:
        sampler   : CondSampler, already loaded and on `device`
        traj      : (T, C, H, W) ONE normalised trajectory
        anchor    : frame the forecast starts from. State `anchor` is the
                    initial condition and is NOT forecast.
        max_lead  : largest direct lead the model was trained on (24)
        ens       : ensemble members
        latent_fn : optional replacement for get_latent_chain, called as
                    latent_fn(x0, ens, n, device) -> (ens, n, C, H, W)
                    with x0 = traj[anchor]
        micro_ens : members per sampler call, i.e. micro_ens * max_lead rows.
                    A full window is ens * max_lead rows; 480 rows OOMs on a
                    6 GB card, so ens=20 needs 5 (120 rows, 2.2 GiB). The cap
                    is sized from the LARGEST window once: recomputing it per
                    window would cut the short final window into even smaller
                    pieces for no memory benefit. It does not touch the AR
                    structure -- windows stay sequential, because each one
                    re-anchors on the previous window's output.

    Returns:
        predicts : (n, ens, C, H, W)  flat over lead; index 0 is anchor+1
        truth    : (n, C, H, W)       the same frames from `traj`
        with n = T - 1 - anchor  (99 for a 100-frame trajectory from anchor 0)
    """
    T, C, H, W = traj.shape
    n = T - 1 - anchor
    if n <= 0:
        raise ValueError(
            f'anchor={anchor} leaves nothing to forecast in a {T}-frame trajectory'
        )

    # ONE chain over the whole rollout, not one per window.
    if latent_fn is None:
        z = get_latent_chain(ens, n, (C, H, W), alpha=alpha, device=device)
    else:
        z = latent_fn(traj[anchor], ens, n, device)
    assert z.shape == (ens, n, C, H, W), f'latents shape wrong: {tuple(z.shape)}'

    cap = micro_ens * max_lead

    truth    = traj[anchor + 1: anchor + 1 + n]
    predicts = torch.zeros(n, ens, C, H, W)

    # every member starts from the same (single, true) initial condition
    x = traj[anchor].unsqueeze(0).expand(ens, C, H, W).to(device)

    done = 0
    while done < n:
        L = min(max_lead, n - done)          # 24, 24, 24, 24, 3 for n=99

        pred = forecasting(sampler, z[:, done:done + L], x,
                           max_lead=max_lead, micro_batch=cap)
        predicts[done:done + L] = pred.transpose(0, 1)

        # each member re-anchors on ITS OWN last frame
        x = pred[:, -1].to(device)
        done += L

    return predicts, truth


# The pooled lag-1 correlation of the inverted val latents, measured over all
# 1200 windows by Analysis/utils.compute_scalar_alpha (raw, not centered):
#     alpha = S01 / sqrt(S00 * S11) = 0.7133258747
# Deliberately the CORRELATION and not the cubic MLE (0.7459660702): the cubic
# assumes unit-variance latents, and the measured per-lead variance runs
# 0.577 (lead 1) to 0.943 (lead 23), so that assumption does not hold.
# get_latent_chain is variance-preserving by construction, so the quantity it
# has to reproduce is the correlation.
ALPHA_CONST = 0.7133258747


def perform_arci_forecasting(n_traj=50, ens=20, alpha=ALPHA_CONST, micro_ens=5,
                             anchor=0, steps=100, model_path=SAVE_PATH,
                             dirname='predict_constant_alpha', device=None,
                             test_pl=False, resume=True):
    '''AR+continuous forecast of whole test trajectories with a constant-alpha
    latent chain, writing results and metrics as it goes.

    One trajectory at a time, saved and then dropped. The previous version
    collected every result in a list before doing anything with them, which at
    50 trajectories is 3.2 GiB of float32 held at once -- more than this
    machine has free. Peak is now one trajectory, about 65 MiB, so the run
    size is limited by disk rather than RAM.

    GIFs are not produced. Rendering 99 frames x 50 trajectories through
    matplotlib needed every result in memory at the end, which is exactly what
    this restructure removes; the saved .npy files can be animated afterwards.

    Args:
        n_traj        : test trajectories to forecast, from the start of the split
        ens           : ensemble members per trajectory
        alpha         : lag-1 correlation of the latent chain (see ALPHA_CONST)
        micro_ens     : members per sampler call (see arci). Throughput is flat
                        in batch size, so this costs nothing.
        anchor        : frame each forecast starts from. 0 means the whole
                        trajectory: 99 leads, re-anchoring every 24.
        test_pl       : 3-trajectory / ens-5 smoke run into a _smoketest
                        directory, so it cannot touch real output
        resume        : skip trajectories already on disk and rebuild their
                        contribution to the metrics by reading them back.
                        A 15 h run should not restart from zero, and the
                        metrics are plain sums over trajectories, so a
                        resumed run gives the same numbers as one pass.

    Writes to Data/{dirname}/:
        sample{NN}_predicts.npy  (n_lead, ens, C, H, W) float32
        sample{NN}_truth.npy     (n_lead,      C, H, W) float32
        traj_ids.npy             which trajectory each sample came from
        metrics.npz              rmse / crps / ssr / spread / counts / lead_times
        metrics.png              the three-panel plot
        meta.json                alpha, model hash, settings, timings
    '''
    if test_pl:
        n_traj, ens, dirname = 3, 5, dirname + '_smoketest'

    device   = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    save_dir = DATA_PATH / dirname
    save_dir.mkdir(parents=True, exist_ok=True)

    # limit= matters: SQGDataset loads eagerly, so asking for all 150 test
    # trajectories to forecast 50 of them would cost 330 MB for nothing.
    ds      = SQGDataset(DATA_TEST, limit=n_traj)
    n_traj  = min(n_traj, len(ds))
    sampler = CondSampler(model_path=model_path, device=device, steps=steps)

    print(f'Forecasting {n_traj} trajectories from {DATA_TEST}')
    print(f'  alpha={alpha!r} ens={ens} anchor={anchor} micro_ens={micro_ens} '
          f'steps={steps} device={device}')
    print(f'  -> {save_dir}')

    # Provenance guard, same reasoning as the invert stage: resume ADDS to
    # what is already there, so a folder written with a different alpha or a
    # different checkpoint must not be silently extended.
    prev = save_dir / 'meta.json'
    if resume and prev.exists():
        pm = json.loads(prev.read_text())
        mismatch = []
        if pm.get('alpha') != alpha:
            mismatch.append(f'alpha {pm.get("alpha")} != {alpha}')
        if pm.get('model', {}).get('sha256') not in (None, _sha256(model_path)):
            mismatch.append('model checkpoint differs')
        if pm.get('ens') not in (None, ens):
            mismatch.append(f'ens {pm.get("ens")} != {ens}')
        if pm.get('anchor') not in (None, anchor):
            mismatch.append(f'anchor {pm.get("anchor")} != {anchor}')
        if mismatch:
            raise SystemExit(
                f'{save_dir} was written with different settings:\n'
                + ''.join(f'  - {m}\n' for m in mismatch)
                + 'Move the directory aside, or pass --no-resume to overwrite it.'
            )

    acc, traj_ids = MetricAccumulator(), []
    t0 = time.time()
    done = 0
    for i in tqdm(range(n_traj), total=n_traj, desc='forecast'):
        pred_path  = save_dir / f'sample{i:02d}_predicts.npy'
        truth_path = save_dir / f'sample{i:02d}_truth.npy'

        # Already forecast: read it back into the accumulator instead of
        # spending 18 minutes of GPU redoing it. mmap so the 62 MiB file is
        # paged in rather than held twice.
        if resume and pred_path.exists() and truth_path.exists():
            acc.add(np.load(pred_path, mmap_mode='r'),
                    np.load(truth_path, mmap_mode='r'))
            traj_ids.append(int(ds.traj_ids[i]))
            done += 1
            continue

        traj, traj_id = ds[i]
        predicts, truth = arci(sampler, traj, anchor=anchor, ens=ens,
                               alpha=alpha, device=device, micro_ens=micro_ens)

        np.save(save_dir / f'sample{i:02d}_predicts.npy', predicts.numpy())
        np.save(save_dir / f'sample{i:02d}_truth.npy',    truth.numpy())
        acc.add(predicts, truth)
        traj_ids.append(int(traj_id))

        # Drop the big tensors before the next trajectory allocates its own.
        del predicts, truth
        np.save(save_dir / 'traj_ids.npy', np.asarray(traj_ids))

    elapsed = time.time() - t0
    if done:
        print(f'resumed: {done} of {n_traj} trajectories were already on disk')
    metrics = acc.finalize()

    np.savez(save_dir / 'metrics.npz', **metrics)
    plot_metrics(metrics, out_path=save_dir / 'metrics.png')
    print_metrics(metrics['lead_times'], metrics['rmse'],
                  metrics['crps'], metrics['ssr'])

    (save_dir / 'meta.json').write_text(json.dumps({
        'created':       time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'alpha':         alpha,
        'alpha_source':  'pooled lag-1 correlation of Data/invert/from_val '
                         '(1200 windows, raw, compute_scalar_alpha)',
        'latent_chain':  'get_latent_chain: one AR(1) chain over all leads, '
                         'variance preserving, not reset at AR boundaries',
        'n_traj':        n_traj,
        'ens':           ens,
        'anchor':        anchor,
        'steps':         steps,
        'micro_ens':     micro_ens,
        'data_dir':      str(DATA_TEST),
        'traj_ids':      traj_ids,
        'elapsed_seconds': round(elapsed, 1),
        'model': {
            'path':   str(model_path),
            'bytes':  model_path.stat().st_size,
            'sha256': _sha256(model_path),
        },
        'torch':  torch.__version__,
        'device': str(device),
    }, indent=2, sort_keys=True))

    print(f'\nSaved {n_traj} samples to {save_dir} in {elapsed/3600:.2f} h')
    print(f'  metrics.png / metrics.npz / meta.json written')
    return save_dir


# ── continuous forecasting (no ARCI), one anchor per window, leads 1..24 ─────
# The constant arms run on the SAME windows and the SAME innovation stream,
# differing only in alpha. 0 and 1 are the two EXTREMES of the
# variance-preserving chain z_t = a z_{t-1} + sqrt(1-a^2) eps_t:
#     uncorrelated   alpha = 0.0   z_t = eps_t    an independent latent per lead
#     fixed          alpha = 1.0   z_t = z_{t-1}  the SAME latent at every lead
# At alpha=1 the sqrt(1-a^2) factor is exactly 0, so the innovations are still
# DRAWN and then discarded. That is what keeps the arms paired: both consume
# the RNG identically, so z_1 is bit-identical and only the chain differs.
# Nothing is chained in the PHYSICAL state: every lead is its own map
# Phi(x0, tau) from the same anchor, which is what "no arci" means here.

class TDiffAccumulator:
    """Mean |x_k - x_{k-1}| per lag, over windows, members and pixels.

    The temporal difference of the CRPI appendix, the same quantity as
    Analysis/utils.temporal_difference, but accumulated one window at a time
    instead of stacking every window into memory (50 x 24 x 10 x 2 x 64 x 64
    floats is 393 MB). Every window has the same leads, members and pixels, so
    the mean of per-window means is exactly the mean over everything.

    finalize() returns the predicted and the truth curve, each (n_lead - 1,),
    indexed by lag 1..n_lead-1.
    """
    def __init__(self):
        self.pred = self.truth = None
        self.n = 0

    def add(self, pred, truth):
        p = np.asarray(pred,  dtype=np.float64)     # (L, ens, C, H, W)
        t = np.asarray(truth, dtype=np.float64)     # (L, C, H, W)
        dp = np.abs(np.diff(p, axis=0)).mean(axis=(1, 2, 3, 4))
        dt = np.abs(np.diff(t, axis=0)).mean(axis=(1, 2, 3))
        if self.pred is None:
            self.pred, self.truth = dp, dt
        else:
            self.pred  = self.pred + dp
            self.truth = self.truth + dt
        self.n += 1

    def finalize(self):
        assert self.n, 'no windows accumulated'
        return {'lags':       np.arange(1, len(self.pred) + 1),
                'pred_tdiff': self.pred / self.n,
                'truth_tdiff': self.truth / self.n,
                'n_windows':  np.array(self.n)}


def _window_seed(seed, traj_id, anchor):
    """Deterministic per-window torch seed.

    Seeding per window, not once per run, is what makes the noise arms a
    PAIRED comparison: get_latent_chain draws z[:, 0] and then one innovation
    per lead from the global RNG, so re-seeding identically before each call
    gives every arm bit-identical draws and leaves the chain as the only
    difference. It also makes a resumed run reproduce the windows it already has.
    """
    return (int(seed) * 1_000_003 + int(traj_id) * 1009 + int(anchor)) % (2**31 - 1)


def perform_continuous_forecasting(
    split='test', n_traj=50, anchors_per_traj=1, ens=10, alpha=0.0,
    n_lead=MAX_LEAD, steps=100, micro_ens=5, seed=0, model_path=SAVE_PATH,
    dirname=None, device=None, resume=True,
    latent_fn=None, latent_meta=None, plot=True,
    metrics=True, tdiff=False,
):
    '''Direct forecast of leads 1..n_lead from one anchor, for n_traj windows.

    Args:
        split            : which split to forecast. 'test' is the held-out one;
                           alpha was measured on val, so test keeps this honest.
        n_traj           : trajectories to use. Windows per arm is
                           n_traj * anchors_per_traj.
        anchors_per_traj : 1 means every window comes from a different
                           trajectory and shares no frames. Anchors come from
                           generate_invert_data.choose_anchors, so they are
                           nested in k and keyed on (seed, traj_id) only --
                           every arm therefore draws the SAME windows, and
                           raising either count only costs the new windows.
        ens              : ensemble members. 10 members x 24 leads = 240 rows;
                           at 0.0144 GiB/row that is 4.2 GiB in one call, which
                           fits a 6 GB card but leaves nothing spare, hence
                           micro_ens.
        alpha            : latent chain correlation. 0.0 uncorrelated (a
                           fresh latent each lead), 1.0 fixed (one latent
                           reused at every lead). ALPHA_CONST (0.7133258747)
                           is the measured lag-1, if ever wanted in between.
        micro_ens        : members per forward call. 5 -> 120 rows -> 2.2 GiB.
                           Members are independent given the latents, so this
                           changes nothing numerically; the full ens latents are
                           drawn FIRST and then sliced, so the draw does not
                           depend on the chunking.
        steps            : Euler steps for the forward ODE
        latent_fn        : where the latents come from. None = the constant-alpha
                           chain above. Otherwise a callable
                               latent_fn(x0, ens, n_lead, device) -> (ens,L,C,H,W)
                           called AFTER the per-window seed is set, so any latent
                           source inherits the pairing. `alpha` is then ignored
                           and recorded as null. See Condition_model.latents for
                           the fitted time-varying OU arms.
        latent_meta      : dict describing latent_fn, written to meta.json and
                           checked on resume the way alpha is.
        metrics          : compute rmse / crps / ssr into metrics.npz.
        tdiff            : compute the temporal difference, mean |x_k - x_k-1|
                           per lag over windows, members and pixels, into
                           temporal_difference.npz. Same quantity as
                           Analysis/utils.temporal_difference.
        plot             : write metrics.png (needs metrics). Never plots tdiff.
        resume           : skip windows whose two output files already exist

    Writes into Data/forecasting/<dirname>/:
        traj{T}initial{A}_predicts.npy   (n_lead, ens, C, H, W) normalised
        traj{T}initial{A}_truth.npy      (n_lead, C, H, W)      normalised
        metrics.npz / metrics.png        rmse, crps, ssr, spread, counts
        meta.json                        alpha, ens, steps, model, anchors

    Returns the directory written to.
    '''
    from .generate_invert_data import choose_anchors, existing_anchors

    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # alpha describes the latent chain only when the built-in one is used
    alpha_val = None if latent_fn is not None else float(alpha)
    if dirname is None:
        assert latent_fn is None, 'pass dirname when you pass latent_fn'
        dirname = ('uncorrelated_noise' if alpha_val == 0.0 else
                   'fixed_noise'        if alpha_val == 1.0 else
                   'correlated_noise')
    save_dir = DATA_PATH / 'forecasting' / dirname
    save_dir.mkdir(parents=True, exist_ok=True)

    split_dir = {'train': DATA_TRAIN, 'val': DATA_VAL, 'test': DATA_TEST}[split]
    ds = SQGDataset(split_dir, limit=n_traj)

    # Provenance guard. resume ADDS to what is already here, so a folder must
    # keep meaning one arm: mixing alpha=0 and alpha=0.713 windows would make
    # metrics.npz an average over two different experiments.
    prev = save_dir / 'meta.json'
    if resume and prev.exists():
        pm, bad = json.loads(prev.read_text()), []
        new_sha = _sha256(model_path)
        old_sha = pm.get('model', {}).get('sha256')
        if old_sha and old_sha != new_sha:
            bad.append(f'model {old_sha[:16]}... != {new_sha[:16]}...')
        for k, v in (('alpha', alpha_val), ('ens', ens), ('steps', steps),
                     ('n_lead', n_lead), ('split', split)):
            if pm.get(k) is not None and pm.get(k) != v:
                bad.append(f'{k} {pm.get(k)} != {v}')
        # The latent source, same rule: one folder means one arm. Folders written
        # before latent_fn existed have no 'latent' key, and compare equal to the
        # built-in chain, which is what wrote them.
        old_lat, new_lat = pm.get('latent') or {}, latent_meta or {}
        for k in ('kind', 'sha256'):
            if old_lat.get(k) != new_lat.get(k):
                bad.append(f'latent {k} {old_lat.get(k)} != {new_lat.get(k)}')
        if bad:
            raise SystemExit(f'{save_dir} was written with different settings:\n'
                             + ''.join(f'  - {b}\n' for b in bad)
                             + 'Move it aside, or pass --no-resume.')

    # Windows but no meta.json: the folder is from a run that was stopped before
    # it could write one (this function writes meta at the END), so the guard
    # above had nothing to compare. Say so rather than adopting them silently --
    # the meta written this time will claim THIS run's alpha for all of them.
    n_on_disk = len(list(save_dir.glob('*_predicts.npy')))
    if resume and n_on_disk and not prev.exists():
        print(f'  NOTE: {save_dir} holds {n_on_disk} windows but no meta.json '
              f'(interrupted run); adopting them as '
              f"{latent_meta['kind'] if latent_meta else f'alpha={alpha_val}'}.")

    plan = []
    for i in range(len(ds)):
        traj, tid = ds[i]
        tid = int(tid)
        have = existing_anchors(save_dir, tid) if resume else []
        for a in choose_anchors(traj.shape[0], anchors_per_traj, n_lead,
                                seed, tid, have):
            plan.append((i, tid, int(a)))

    def paths_for(tid, a):
        return (save_dir / f'traj{tid}initial{a}_predicts.npy',
                save_dir / f'traj{tid}initial{a}_truth.npy')

    todo = [w for w in plan
            if not (resume and all(p.exists() for p in paths_for(w[1], w[2])))]

    rows_per_window = ens * n_lead
    print(f'{dirname}: {len(plan)} windows, {len(todo)} to compute')
    print(f'  split={split} alpha={alpha} ens={ens} leads=1..{n_lead} '
          f'steps={steps} device={device}')
    print(f'  {rows_per_window} rows/window in chunks of {micro_ens * n_lead} '
          f'({micro_ens} members)')
    print(f'  -> {save_dir}')

    sampler = CondSampler(model_path=model_path, device=device,
                          steps=steps) if todo else None

    acc, tacc = MetricAccumulator(), TDiffAccumulator()
    t0 = time.time()
    for n, (i, tid, a) in enumerate(tqdm(plan, total=len(plan), desc='forecast'), 1):
        pred_path, truth_path = paths_for(tid, a)
        if resume and pred_path.exists() and truth_path.exists():
            # a finished window still counts towards every curve
            p, t = (np.load(pred_path,  mmap_mode='r'),
                    np.load(truth_path, mmap_mode='r'))
            if metrics:
                acc.add(p, t)
            if tdiff:
                tacc.add(p, t)
            continue

        traj  = ds[i][0]
        x0    = traj[a]                                  # (C,H,W) normalised
        truth = traj[a + 1: a + 1 + n_lead]              # (L,C,H,W) normalised
        assert truth.shape[0] == n_lead, (
            f'traj {tid} anchor {a}: only {truth.shape[0]} of {n_lead} leads available')
        C, H, W = x0.shape

        # Draw the FULL ensemble first, then slice, so the latents do not depend
        # on micro_ens. Seeded per window -> identical across every arm.
        torch.manual_seed(_window_seed(seed, tid, a))
        if latent_fn is None:
            z = get_latent_chain(ens, n_lead, (C, H, W), alpha=alpha_val, device=device)
        else:
            z = latent_fn(x0, ens, n_lead, device)
            assert z.shape == (ens, n_lead, C, H, W), \
                f'latent_fn returned {tuple(z.shape)}, want {(ens, n_lead, C, H, W)}'

        # The lead label here has always been k / n_lead, hence max_lead=n_lead.
        pred = forecasting(sampler, z, x0, max_lead=n_lead,
                           micro_batch=micro_ens * n_lead)
        pred = pred.transpose(0, 1).contiguous()                  # (L,ens,C,H,W)

        np.save(pred_path,  pred.numpy())
        np.save(truth_path, truth.numpy())
        if metrics:
            acc.add(pred, truth)
        if tdiff:
            tacc.add(pred, truth)
        del z, pred

    written = []
    if metrics:
        m = acc.finalize()
        np.savez(save_dir / 'metrics.npz', **m)
        written.append('metrics.npz')
        if plot:
            plot_metrics(m, out_path=save_dir / 'metrics.png')
            written.append('metrics.png')
        print_metrics(m['lead_times'], m['rmse'], m['crps'], m['ssr'])
    if tdiff:
        td = tacc.finalize()
        np.savez(save_dir / 'temporal_difference.npz', **td)
        written.append('temporal_difference.npz')
        print(f"temporal difference over {int(td['n_windows'])} windows "
              f'(mean |x_k - x_k-1|, no plot):')
        print('  lag   forecast     truth')
        for lag, pv, tv in zip(td['lags'], td['pred_tdiff'], td['truth_tdiff']):
            print(f'  {int(lag):3d}   {pv:.6f}   {tv:.6f}')

    elapsed = time.time() - t0
    (save_dir / 'meta.json').write_text(json.dumps({
        'created':   time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'kind':      'direct forecast, no arci: each lead its own map from one anchor',
        'split':     split,
        'alpha':     alpha_val,
        'alpha_note': {0.0: 'uncorrelated: an independent latent at every lead',
                       1.0: 'fixed: the SAME latent at every lead',
                       None: 'latents come from latent_fn, see "latent"'}.get(
                           alpha_val, 'variance-preserving AR(1) latent chain'),
        'latent':    latent_meta or {'kind': 'const_alpha', 'alpha': alpha_val},
        'ens':       ens,
        'n_lead':    n_lead,
        'steps':     steps,
        'order':     1,
        'integrator': 'euler',
        'n_traj':    len(ds),
        'anchors_per_traj': anchors_per_traj,
        'n_windows': len(plan),
        'n_computed_this_run': len(todo),
        'micro_ens': micro_ens,
        'seed':      seed,
        'units':     f'normalised (field / NORM_STD), truth from {split_dir}',
        'elapsed_seconds': round(elapsed, 1),
        'metric_files': sorted(
            f.name for f in save_dir.iterdir()
            if f.name in ('metrics.npz', 'metrics.png', 'temporal_difference.npz')),
        'model': {'path': str(model_path), 'sha256': _sha256(model_path)},
        'torch': torch.__version__,
        'device': str(device),
        'anchors': {str(t): sorted(x for _, tt, x in plan if tt == t)
                    for t in sorted({t for _, t, _ in plan})},
    }, indent=2, sort_keys=True))

    print(f'\n{len(plan)} windows in {save_dir}  ({elapsed/3600:.2f} h this run)')
    print('  ' + ' / '.join(written + ['meta.json']) + ' written')
    return save_dir


# --latent values that name a constant alpha; any other number is used as is
LATENT_ALPHA = {'0': 0.0, '1': 1.0, 'constant': ALPHA_CONST}
OU_LATENTS = ('ou_no_x0', 'ou_x0')          # the keys of Condition_model.latents.ARMS


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mode', required=True, choices=['continuous', 'arci'],
                   help='continuous: leads 1..n-lead from one anchor. '
                        'arci: whole trajectory, re-anchoring every 24 leads.')
    p.add_argument('--latent', required=True,
                   help=f'0 (uncorrelated) | 1 (fixed) | constant ({ALPHA_CONST}) '
                        f'| {" | ".join(OU_LATENTS)}')
    # both modes
    p.add_argument('--n-traj', type=int, default=50,
                   help='test trajectories (arci) / trajectories, windows = '
                        'n-traj * anchors (continuous)')
    p.add_argument('--ens', type=int, default=None,
                   help='ensemble members (default: 20 arci, 10 continuous)')
    p.add_argument('--steps', type=int, default=100,
                   help='Euler steps per sample; must match the inversion')
    p.add_argument('--micro-ens', type=int, default=5,
                   help='members per forward call. 5 -> 120 rows -> 2.2 GiB; '
                        'a full ens=10 window is 240 rows -> 4.2 GiB on a 6 GB card.')
    p.add_argument('--dirname', default=None,
                   help='output directory. arci: under Data/ (default '
                        'predict_constant_alpha). continuous: under '
                        'Data/forecasting/ (default by latent: uncorrelated_noise '
                        '/ fixed_noise / correlated_noise / the OU arm name)')
    p.add_argument('--no-resume', action='store_true',
                   help='recompute even if the output files exist')
    # continuous only
    p.add_argument('--split', default='test', choices=['train', 'val', 'test'],
                   help='[continuous] alpha was measured on val, so test keeps '
                        'this held out')
    p.add_argument('--anchors', type=int, default=1,
                   help='[continuous] anchors per trajectory. 1 = every window '
                        'from a different trajectory, sharing no frames.')
    p.add_argument('--n-lead', type=int, default=MAX_LEAD, help='[continuous] leads 1..n-lead')
    p.add_argument('--seed', type=int, default=0, help='[continuous] per-window seed base')
    p.add_argument('--tdiff', action='store_true',
                   help='[continuous] also write temporal_difference.npz, '
                        'mean |x_k - x_k-1| per lag (Analysis/utils.temporal_difference)')
    p.add_argument('--no-metrics', action='store_true',
                   help='[continuous] skip rmse / crps / ssr. With --tdiff on an '
                        'arm whose windows are all on disk this is a cheap '
                        'read-only pass that adds the temporal difference.')
    # arci only
    p.add_argument('--anchor', type=int, default=0,
                   help='[arci] frame each forecast starts from; 0 = whole trajectory')
    p.add_argument('--test-pl', action='store_true',
                   help='[arci] 3-trajectory / ens-5 smoke run into a _smoketest dir')
    a = p.parse_args()

    alpha = None
    if a.latent not in OU_LATENTS:
        alpha = LATENT_ALPHA[a.latent] if a.latent in LATENT_ALPHA else float(a.latent)

    if a.mode == 'arci':
        perform_arci_forecasting(
            n_traj    = a.n_traj,
            ens       = a.ens or 20,
            alpha     = alpha,
            micro_ens = a.micro_ens,
            anchor    = a.anchor,
            steps     = a.steps,
            dirname   = a.dirname or 'predict_constant_alpha',
            test_pl   = a.test_pl,
            resume    = not a.no_resume,
        )
        return

    common = dict(
        split            = a.split,
        n_traj           = a.n_traj,
        anchors_per_traj = a.anchors,
        ens              = a.ens or 10,
        n_lead           = a.n_lead,
        steps            = a.steps,
        micro_ens        = a.micro_ens,
        seed             = a.seed,
        resume           = not a.no_resume,
        metrics          = not a.no_metrics,
        tdiff            = a.tdiff,
    )

    if a.latent not in OU_LATENTS:
        perform_continuous_forecasting(alpha=alpha, dirname=a.dirname, **common)
        return

    # An OU arm: the fitted model drives the latent chain.
    from .latents import ARMS, load_arm, make_latent_fn, report_alpha, PROJECT_ROOT

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    spec  = ARMS[a.latent]
    model = load_arm(a.latent, device)
    report_alpha(model, spec['needs_x0'], a.n_lead, device)

    perform_continuous_forecasting(
        dirname     = a.dirname or a.latent,
        device      = device,
        latent_fn   = make_latent_fn(model, spec['needs_x0']),
        latent_meta = {
            'kind':     a.latent,
            'model':    str(spec['ckpt'].relative_to(PROJECT_ROOT)),
            'sha256':   _sha256(spec['ckpt']),
            'class':    type(model).__name__,
            'fit_data': 'Data/invert/from_val (Euler latents, val split)',
            'note':     spec['note'],
            'val_nll':  spec['val_nll'],
        },
        **common,
    )


if __name__ == '__main__':
    main()
