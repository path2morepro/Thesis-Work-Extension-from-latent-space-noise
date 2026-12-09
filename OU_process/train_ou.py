"""Train the time-varying OU models of the latents. Entry point: ./train_ou.sh.

    --x0 no   --fit c2        c2_{ds}_withoutx0   TimeVaryingOU, x0-free            (was Analysis/tvOU.py)
    --x0 own  --fit c2        c2_{ds}             X0ConditionedOU, own x0           (was Analysis/tvOU_x0.py own)
    --x0 same --fit c2        c2_{ds}_same_x0     X0ConditionedOU, one x0 for all   (was Analysis/tvOU_x0.py same)
    --x0 own  --fit sigma_c2  Sigma_n_c2_{ds}     X0ConditionedOU + hand features   (was Analysis/c2_n_sigma.ipynb)

{ds} is --dataset (euler by default). Every preset keeps the recipe it was trained with,
so the presets differ in learning-rate schedule, early stopping and which epoch is saved.
Writes OU_process/Models/<name>.pt and, in OU_process/Result, the loss plot and <name>_history.json.
Retraining overwrites the checkpoint, and Condition_model.latents loads c2_euler_withoutx0.pt
and c2_euler.pt, so a forecast folder written with the old file will refuse to resume (sha check).
"""
import argparse
import json
import matplotlib
matplotlib.use('Agg')                                   # no display needed
import matplotlib.pyplot as plt
import numpy as np
import torch

from OU_process.fit import (PROJECT_ROOT, TrajDataset, TimeVaryingOU, CNNFeatures, X0ConditionedOU,
                            c2_mle, sigma_c2_mle, train, plot_history, plot_loss)

DATASETS = {
    'euler': PROJECT_ROOT / 'Data' / 'invert' / 'from_val',        # Euler latents of the val split
    'rk4':   PROJECT_ROOT / 'Data' / 'invert' / 'from_val_rk4',    # RK4 latents of the val split
}
MODEL_DIR = PROJECT_ROOT / 'OU_process' / 'Models'
RESULT_DIR = PROJECT_ROOT / 'OU_process' / 'Result'

DATA = dict(train_frac=0.8,                 # first 80% of windows train, last 20% val
            traj_per_batch=8)               # trajectories per optimizer step
SEED = 0                                    # same seed -> same initial weights and batch order
LOSSES = {'c2': c2_mle, 'sigma_c2': sigma_c2_mle}
CNN = dict(r=32, width=32,                  # CNN readout features / channels
           dilations=(1, 2, 4, 8, 16, 1),   # whole-box receptive field
           dropout=0.1)                     # Dropout2d after every conv layer

# (--x0, --fit) -> recipe. model: the (lead, ch, y) MLP; cnn: features of x0 (None = x0-free).
# save: 'best' = best-val state, 'last' = last epoch. plot: 'loss' = plot_loss (with the constant-OU
# line, comparable to c2_mle only), 'history' = plot_history (nll and learning rate).
PRESETS = {
    ('no', 'c2'): dict(
        name='c2_{ds}_withoutx0',
        model=dict(emb_dim=64, hidden_dim=256, n_hidden=1, x_dim=0, y_dim=4, fit_sigma=False),   # two Fourier modes in y
        cnn=None,
        epochs=100, lr=1e-3, weight_decay=1e-4, cosine=False, patience=20,   # constant lr, early stop
        save='best', plot='loss'),
    ('own', 'c2'): dict(
        name='c2_{ds}',
        model=dict(emb_dim=64, hidden_dim=256, n_hidden=1, x_dim=0, y_dim=2, fit_sigma=False),   # one Fourier mode in y
        cnn=dict(CNN, hand=False),
        epochs=150, lr=1e-3, weight_decay=1e-4, cosine=True, patience=None,  # cosine stepped every batch
        save='last', plot='history'),
    ('same', 'c2'): dict(
        name='c2_{ds}_same_x0',
        model=dict(emb_dim=64, hidden_dim=256, n_hidden=1, x_dim=0, y_dim=2, fit_sigma=False),
        cnn=dict(CNN, hand=False),
        epochs=150, lr=1e-3, weight_decay=1e-4, cosine=True, patience=None,
        save='last', plot='history'),
    ('own', 'sigma_c2'): dict(
        name='Sigma_n_c2_{ds}',
        model=dict(emb_dim=64, hidden_dim=256, n_hidden=1, x_dim=0, y_dim=2, fit_sigma=True),
        cnn=dict(CNN, hand=True),                                            # x0 plus hand features
        epochs=150, lr=1e-3, weight_decay=1e-4, cosine=True, patience=None,
        save='best', plot='history'),
}
TITLES = {'c2': 'c2-only OU', 'sigma_c2': 'sigma + c2 OU'}
X0_TEXT = {'no': 'none', 'own': 'own', 'same': 'same for all'}


def run(x0, fit, ds, device):
    """Train one preset on one dataset and save its model, loss plot and history."""
    preset = PRESETS[(x0, fit)]
    name = preset['name'].format(ds=ds)
    torch.manual_seed(SEED)

    # Trajectory batches on the factored (lead, ch, x, y) grid: z_prev / z_next are (b, K, C, H, W),
    # lead is (K,) = leads 2..24. x0 in each batch is None for the x0-free model.
    kw = dict(device=device, traj_per_batch=DATA['traj_per_batch'], condition=x0 != 'no', train_frac=DATA['train_frac'])
    train_ds = TrajDataset(DATASETS[ds], split='train', **kw)
    val_ds = TrajDataset(DATASETS[ds], split='val', **kw)
    if x0 == 'same':
        fixed = train_ds.X0[:1]                          # x0 of the first training window, (1, 2, 64, 64)
        train_ds.X0 = fixed.expand(train_ds.n, -1, -1, -1)
        val_ds.X0 = fixed.expand(val_ds.n, -1, -1, -1)
    print(f'[{name}] {train_ds.n} train / {val_ds.n} val trajectories, {train_ds.L} leads, '
          f'x0: {X0_TEXT[x0]}, device {device}')

    if preset['cnn'] is None:
        model = TimeVaryingOU(**preset['model'])
    else:
        model = X0ConditionedOU(CNNFeatures(**preset['cnn']), **preset['model'])
    print(f'[{name}]', sum(p.numel() for p in model.parameters()), 'parameters')

    history = train(model, train_ds, val_ds, LOSSES[fit], epochs=preset['epochs'], lr=preset['lr'],
                    weight_decay=preset['weight_decay'], cosine=preset['cosine'], patience=preset['patience'])

    state = history['best_state'] if preset['save'] == 'best' else model.state_dict()
    torch.save(state, MODEL_DIR / f'{name}.pt')
    if preset['plot'] == 'loss':
        plot_path = RESULT_DIR / f'{name}.png'
        plot_loss(history, plot_path)
    else:
        plot_path = RESULT_DIR / f'{name}_loss.png'
        plot_history(history, plot_path, title=f"{name}: {TITLES[fit]}, x0 {X0_TEXT[x0]}, lr {preset['lr']}"
                                               f"{' cosine' if preset['cosine'] else ''}")
    with open(RESULT_DIR / f'{name}_history.json', 'w') as f:
        json.dump({'x0': x0, 'fit': fit, 'dataset': ds, 'data': str(DATASETS[ds]), 'seed': SEED, **DATA, **preset,
                   'train': history['train'], 'val': history['val'], 'lr': history['lr']}, f, indent=1)
    print(f'[{name}] saved', MODEL_DIR / f'{name}.pt', 'and', plot_path)


def plot_x0_effect(ds):
    """own vs same x0 (c2 only) on one axis: solid = val, dashed = train. Uses the saved histories."""
    files = {x0: RESULT_DIR / f"{PRESETS[(x0, 'c2')]['name'].format(ds=ds)}_history.json" for x0 in ('own', 'same')}
    if not all(f.exists() for f in files.values()):
        print('comparison plot skipped: train both --x0 own and --x0 same first')
        return
    hist = {key: json.load(open(f)) for key, f in files.items()}
    labels = {'own': 'own x0 per window', 'same': 'same x0 for all windows'}
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for key, color in [('own', 'tab:blue'), ('same', 'tab:orange')]:
        h = hist[key]
        epochs = np.arange(1, len(h['val']) + 1)
        ax.plot(epochs, h['val'], color=color, label=f"{labels[key]}: val (last {h['val'][-1]:.4f})")
        ax.plot(epochs, h['train'], color=color, ls='--', alpha=0.6, label=f'{labels[key]}: train')
    gap = hist['same']['val'][-1] - hist['own']['val'][-1]
    ax.set_title(f'x0 effect on val nll at the last epoch: {gap:+.4f}')
    ax.set_xlabel('epoch')
    ax.set_ylabel('nll per loss term')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / f'c2_{ds}_x0_effect.png', dpi=150)
    plt.close(fig)
    print('x0 effect (val nll, last epoch): same x0 - own x0 =', f'{gap:+.5f}')


def main():
    p = argparse.ArgumentParser(description='Train one time-varying OU model of the latents.')
    p.add_argument('--x0', required=True, choices=['no', 'own', 'same'],
                   help='no = x0-free, own = each window its own x0, same = one x0 for all windows')
    p.add_argument('--fit', required=True, choices=['c2', 'sigma_c2'],
                   help='c2 = alpha only (unit-variance latents), sigma_c2 = sigma and alpha')
    p.add_argument('--dataset', default='euler', choices=sorted(DATASETS))
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    run(args.x0, args.fit, args.dataset, device)
    if args.fit == 'c2' and args.x0 in ('own', 'same'):
        plot_x0_effect(args.dataset)


if __name__ == '__main__':
    main()
