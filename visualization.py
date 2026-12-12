"""Thesis figures, each written to the Result folder of the module it belongs to.

    python visualization.py [--figure metrics|td|sqg_gif|forecast_gif|ensemble_gif|latent_gif|ou_gif|gif|all]
                                                        (default all)

    metrics  RMSE / CRPS / SSR of the constant-alpha continuous forecast
             (Data/predict_constant_alpha, 50 trajectories x 99 leads), over the
             first 24 leads and over all leads
             -> Condition_model/Result/metrics24h.png, metrics.png
    td       temporal difference of the forecasts made with different latent
             dynamics (constant OU, time-varying OU, fixed and independent noise)
             -> OU_process/Result/overview.png, fits.png

Animations of trajectory 1350 of the test split (channel 0 unless stated):

    sqg_gif       the SQG data itself, both channels, 100 hours
                  -> SQG_generation/Result/sqg.gif
    forecast_gif  constant-alpha forecast (member 0) vs ground truth, 24 leads
                  -> Condition_model/Result/forecast.gif
    ensemble_gif  three ensemble members vs ground truth, 24 leads
                  -> Condition_model/Result/ensemble.gif
    latent_gif    constant OU, time-varying OU, independent and fixed noise vs
                  ground truth: the continuous arms, same window (anchor 29),
                  same innovations -> OU_process/Result/latent_dynamics.gif
    ou_gif        constant OU, time-varying OU vs ground truth
                  -> OU_process/Result/ou_vs_tvou.gif
    gif           every animation above

Only reads Data/; the figures of the chosen kind are overwritten.
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')                                   # no display needed
import numpy as np
from natsort import natsorted

import Condition_model.utils as cmu
from Condition_model.config import NORM_STD
from Analysis.utils import temporal_difference, plot_temporal_difference, visualize_results

ROOT = Path(__file__).resolve().parent
data_path = ROOT / 'Data'
forecasting_path = data_path / 'predict_constant_alpha'
fixed_noise_path = data_path / 'forecasting' / 'fixed_noise'
uncorrelated_noise_path = data_path / 'forecasting' / 'uncorrelated_noise'
ou_x0_path = data_path / 'forecasting' / 'ou_x0'
ou_no_x0_path = data_path / 'forecasting' / 'ou_no_x0'

constant_ou_path = data_path / 'forecasting' / 'constant_ou'   # one window, made for the gifs

metrics_figure_path = ROOT / 'Condition_model' / 'Result'
td_figure_path = ROOT / 'OU_process' / 'Result'
sqg_figure_path = ROOT / 'SQG_generation' / 'Result'

GIF_TRAJ = 1350                                         # first test trajectory, in every forecast
GIF_LEADS = 24
GIF_FPS = 20


# 1. continuous forecasting metrics
def plot_forecast_metrics(n_lead=None, filename='metrics'):
    """Metrics of the constant-alpha forecast over the first n_lead leads (None = all leads)."""
    pred_files  = natsorted(forecasting_path.glob('sample*_predicts.npy'))
    truth_files = natsorted(forecasting_path.glob('sample*_truth.npy'))
    preds = np.stack([np.load(f, mmap_mode='r')[:n_lead] for f in pred_files]).astype(np.float32, copy=False)
    truth = np.stack([np.load(f, mmap_mode='r')[:n_lead] for f in truth_files]).astype(np.float32, copy=False)

    acc = cmu.MetricAccumulator()
    for i in range(len(preds)):
        acc.add(preds[i], truth[i])
    metrics = acc.finalize()
    cmu.plot_metrics(metrics, metrics_figure_path / f'{filename}.png')


# 2. temporal difference
def load_data(path, type='predicts'):
    files = natsorted(path.glob(f'traj*initial*_{type}.npy'))
    x = np.stack([np.load(f).astype(np.float32) for f in files])
    return x


def plot_temporal_differences():
    # constant OU: the constant-alpha forecast, first 24 leads and first 10 members,
    # to match the 10-member runs below
    pred_files = natsorted(forecasting_path.glob('sample*_predicts.npy'))
    preds24_10 = np.stack([np.load(f, mmap_mode='r')[:24, :10] for f in pred_files]).astype(np.float32, copy=False)

    fnf = load_data(fixed_noise_path)
    ucnf = load_data(uncorrelated_noise_path)
    # ou_x0f = load_data(ou_x0_path)              # the x0 arm is not in the figures
    ou_no_x0f = load_data(ou_no_x0_path)

    truth = load_data(ou_no_x0_path, 'truth')

    td_fnf = temporal_difference(fnf)
    td_ucnf = temporal_difference(ucnf)
    # td_x0 = temporal_difference(ou_x0f)
    td_nox0 = temporal_difference(ou_no_x0f)
    td_tru = temporal_difference(truth)
    td_cons = temporal_difference(preds24_10)

    diff1 = {
        'Time-varying OU process': td_nox0,
        'Ground truth': td_tru,
        'Constant OU process': td_cons
    }

    diff2 = {
        'Fixed noise': td_fnf,
        'Independent noise': td_ucnf,
        'Ground truth': td_tru
    }

    plot_temporal_difference(diff1 | diff2, filename='overview', out_dir=td_figure_path)
    plot_temporal_difference(diff1, filename='fits', out_dir=td_figure_path)


# 3. animations
def save_gif(x, n_col, path, vmax):
    """x: dict label -> (frames, 64, 64); every panel on the colour range [-vmax, vmax]."""
    anim = visualize_results(x, n_col, vmax=vmax, interval=1000 // GIF_FPS)
    anim.save(str(path), writer='pillow', fps=GIF_FPS)
    print(f'Saved -> {path}')


def sqg_gif():
    X = np.load(data_path / 'test' / f'sqg_N64_1hrly_{GIF_TRAJ}.npy') / NORM_STD   # (100, 2, 64, 64)
    x = {'Channel 0': X[:, 0], 'Channel 1': X[:, 1]}
    save_gif(x, 2, sqg_figure_path / 'sqg.gif', vmax=np.abs(X).max())


def load_constant_alpha_window():
    """Member-wise forecast (24, 20, 64, 64) and truth (24, 64, 64), channel 0, of GIF_TRAJ."""
    preds = np.load(forecasting_path / 'sample00_predicts.npy', mmap_mode='r')[:GIF_LEADS, :, 0]
    truth = np.load(forecasting_path / 'sample00_truth.npy', mmap_mode='r')[:GIF_LEADS, 0]
    return np.asarray(preds, dtype=np.float32), np.asarray(truth, dtype=np.float32)


def forecast_gif():
    preds, truth = load_constant_alpha_window()
    x = {'Ground truth': truth, 'Forecast (member 0)': preds[:, 0]}
    save_gif(x, 2, metrics_figure_path / 'forecast.gif', vmax=np.abs(truth).max())


def ensemble_gif():
    preds, truth = load_constant_alpha_window()
    x = {'Ground truth': truth} | {f'Member {m}': preds[:, m] for m in range(3)}
    save_gif(x, 2, metrics_figure_path / 'ensemble.gif', vmax=np.abs(truth).max())


def load_window(path, type='predicts'):
    """Channel 0 of GIF_TRAJ's window of one continuous arm; member 0 for forecasts."""
    f, = path.glob(f'traj{GIF_TRAJ}initial*_{type}.npy')
    x = np.load(f).astype(np.float32)
    return x[:, 0, 0] if type == 'predicts' else x[:, 0]


def latent_gif():
    truth = load_window(ou_no_x0_path, 'truth')
    x = {'Ground truth': truth,
         'Constant OU': load_window(constant_ou_path),
         'Time-varying OU': load_window(ou_no_x0_path),
         'Independent noise': load_window(uncorrelated_noise_path),
         'Fixed noise': load_window(fixed_noise_path)}
    save_gif(x, 3, td_figure_path / 'latent_dynamics.gif', vmax=np.abs(truth).max())


def ou_gif():
    truth = load_window(ou_no_x0_path, 'truth')
    x = {'Ground truth': truth,
         'Constant OU': load_window(constant_ou_path),
         'Time-varying OU': load_window(ou_no_x0_path)}
    save_gif(x, 3, td_figure_path / 'ou_vs_tvou.gif', vmax=np.abs(truth).max())


GIFS = {'sqg_gif': sqg_gif, 'forecast_gif': forecast_gif, 'ensemble_gif': ensemble_gif,
        'latent_gif': latent_gif, 'ou_gif': ou_gif}


def main():
    p = argparse.ArgumentParser(description='Thesis figures, each in the Result folder of its module.')
    p.add_argument('--figure', default='all', choices=['metrics', 'td', *GIFS, 'gif', 'all'],
                   help='metrics -> Condition_model/Result, td -> OU_process/Result, '
                        'gif = every animation (default all)')
    args = p.parse_args()

    for path in (metrics_figure_path, td_figure_path, sqg_figure_path):
        path.mkdir(parents=True, exist_ok=True)

    if args.figure in ('metrics', 'all'):
        plot_forecast_metrics(n_lead=24, filename='metrics24h')
        plot_forecast_metrics(filename='metrics')
    if args.figure in ('td', 'all'):
        plot_temporal_differences()
    for name, make in GIFS.items():
        if args.figure in (name, 'gif', 'all'):
            make()


if __name__ == '__main__':
    main()
