"""Thesis figures, each written to the Result folder of the module it belongs to.

    python visualization.py [--figure metrics|td|all]          (default all)

    metrics  RMSE / CRPS / SSR of the constant-alpha continuous forecast
             (Data/predict_constant_alpha, 50 trajectories x 99 leads), over the
             first 24 leads and over all leads
             -> Condition_model/Result/metrics24h.png, metrics.png
    td       temporal difference of the forecasts made with different latent
             dynamics (constant OU, time-varying OU, fixed and independent noise)
             -> OU_process/Result/overview.png, fits.png

Only reads Data/; the figures of the chosen kind are overwritten.
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')                                   # no display needed
import numpy as np
from natsort import natsorted

import Condition_model.utils as cmu
from Analysis.utils import temporal_difference, plot_temporal_difference

ROOT = Path(__file__).resolve().parent
data_path = ROOT / 'Data'
forecasting_path = data_path / 'predict_constant_alpha'
fixed_noise_path = data_path / 'forecasting' / 'fixed_noise'
uncorrelated_noise_path = data_path / 'forecasting' / 'uncorrelated_noise'
ou_x0_path = data_path / 'forecasting' / 'ou_x0'
ou_no_x0_path = data_path / 'forecasting' / 'ou_no_x0'

metrics_figure_path = ROOT / 'Condition_model' / 'Result'
td_figure_path = ROOT / 'OU_process' / 'Result'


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


def main():
    p = argparse.ArgumentParser(description='Thesis figures, each in the Result folder of its module.')
    p.add_argument('--figure', default='all', choices=['metrics', 'td', 'all'],
                   help='metrics -> Condition_model/Result, td -> OU_process/Result (default all)')
    args = p.parse_args()

    if args.figure in ('metrics', 'all'):
        metrics_figure_path.mkdir(parents=True, exist_ok=True)
        plot_forecast_metrics(n_lead=24, filename='metrics24h')
        plot_forecast_metrics(filename='metrics')
    if args.figure in ('td', 'all'):
        td_figure_path.mkdir(parents=True, exist_ok=True)
        plot_temporal_differences()


if __name__ == '__main__':
    main()
