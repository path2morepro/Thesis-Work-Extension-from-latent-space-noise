import matplotlib
matplotlib.use('Agg')                                   # no display needed
from fit import *

CONFIG = dict(
    # data
    data=str(invert_euler960),          # Euler latents (data/invert/from_val)
    train_frac=0.8,                     # first 80% of windows train, last 20% val
    traj_per_batch=8,                   # trajectories per optimizer step
    # model: TimeVaryingOU, x0-free, c2 only
    emb_dim=64, hidden_dim=256, n_hidden=1,   # (lead, ch, y) MLP: 1 hidden layer
    x_dim=0, y_dim=4,                   # x ignored, two Fourier modes in y
    # optimisation
    epochs=100, lr=1e-3, weight_decay=1e-4,
    cosine=False,                       # constant learning rate
    patience=20,                        # early stop after 20 epochs without val improvement
    seed=0,
)
NAME = 'c2_euler_withoutx0'


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(CONFIG['seed'])                    # same seed -> same initial weights and batch order

    # Trajectory batches on the factored (lead, ch, x, y) grid: z_prev / z_next are (b, K, C, H, W),
    # lead is (K,) = leads 2..24. x0-free: condition=False, so x0 in each batch is None.
    kw = dict(device=device, traj_per_batch=CONFIG['traj_per_batch'], condition=False, train_frac=CONFIG['train_frac'])
    train_ds = TrajDataset(CONFIG['data'], split='train', **kw)
    val_ds = TrajDataset(CONFIG['data'], split='val', **kw)
    print(f'[{NAME}] {train_ds.n} train / {val_ds.n} val trajectories, {train_ds.L} leads, device {device}')

    model = TimeVaryingOU(emb_dim=CONFIG['emb_dim'], hidden_dim=CONFIG['hidden_dim'], n_hidden=CONFIG['n_hidden'],
                          x_dim=CONFIG['x_dim'], y_dim=CONFIG['y_dim'], fit_sigma=False)
    print(f'[{NAME}]', sum(p.numel() for p in model.parameters()), 'parameters')

    history = train(model, train_ds, val_ds, c2_mle, epochs=CONFIG['epochs'], lr=CONFIG['lr'],
                    weight_decay=CONFIG['weight_decay'], cosine=CONFIG['cosine'], patience=CONFIG['patience'])

    plot_loss(history, result_path / f'{NAME}.png')
    torch.save(history['best_state'], model_save_path / f'{NAME}.pt')   # best-val state; model.state_dict() is the last epoch
    print(f'[{NAME}] saved', model_save_path / f'{NAME}.pt', 'and', result_path / f'{NAME}.png')


if __name__ == '__main__':
    main()
