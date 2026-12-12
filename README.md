# Thesis code

Probabilistic forecasting of SQG turbulence with a conditional flow-matching
model, where the latent noise driving each forecast lead is modelled as an
Ornstein–Uhlenbeck (OU) process.


## Visualization

All animations show test trajectory 1350, hourly, channel 0 unless stated. The
panels of one animation share the colour scale of the ground truth.

**SQG data**: the trajectory itself, both channels, 100 hours.

![SQG data](SQG_generation/Result/sqg.gif)

**Forecast vs ground truth**: one ensemble member of the flow-matching
forecast (constant OU latent), leads +1 to +24 h.

![Forecast](Condition_model/Result/forecast.gif)

**Ensemble**: three members of the same forecast against the ground truth,
showing the spread between members.

![Ensemble](Condition_model/Result/ensemble.gif)

**Latent dynamics**: one window, the same random innovations, only the latent
chain differs: constant OU (a = 0.71), time-varying OU (a_k fitted),
independent noise (a = 0) and fixed noise (a = 1).

![Latent dynamics](OU_process/Result/latent_dynamics.gif)

**Constant vs time-varying OU**: the two OU chains against the ground truth.

![Constant vs time-varying OU](OU_process/Result/ou_vs_tvou.gif)

## Layout

```
SQG_generation/    SQG model that generates the trajectories
  Result/          SQG data animation
Condition_model/   flow-matching model: training, inversion, forecasting
  Models/          checkpoints (*.pth, not in git)
  Result/          forecast metric figures and animations
OU_process/        time-varying OU models of the latents
  Models/          OU checkpoints (*.pt)
  Result/          OU loss curves, temporal-difference figures and animations
Analysis/          distribution check of the inverted latents
  Result/          distribution-check figures
Tools/             notify.py, optional run notifications
Data/              all data (not in git), created by the scripts
```

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Every script uses `.venv/bin/python` by default. To use another interpreter,
set `PY`, e.g. `PY=/path/to/python ./train_ou.sh ...`.

`Data/` and the flow-matching checkpoints in `Condition_model/Models/` are not
tracked by git. Generate the data with the scripts below; the checkpoint has to
be trained or copied in (see `Condition_model/config.py` for the expected name).

## Pipeline

The whole workflow at a glance: one column per data split (training,
validation, test), the steps run on each, how their outputs feed the next step
(solid arrows), where the trained flow model b_θ is used (dashed arrows), and
which figures come out at the end (orange).

![Pipeline overview](pipeline.svg)

In order, each step reading what the previous ones wrote:

| Step | Command | Writes |
|---|---|---|
| 1. SQG trajectories | `./generate_sqg.sh --split train\|val\|test` | `Data/<split>/` |
| 2. Train the flow-matching model | `python -m Condition_model.train` | `Condition_model/Models/` |
| 3. Invert trajectories to latents | `python -m Condition_model.generate_invert_data` | `Data/invert/` |
| 4. Check the latent distribution | `./distribution_check.sh --dataset euler\|rk4` | `Analysis/Result/DistributionCheck/` |
| 5. Fit the OU models of the latents | `./train_ou.sh --x0 ... --fit ...` | `OU_process/Models/`, `OU_process/Result/` |
| 6. Forecast | `./forecasting.sh start` | `Data/forecasting/`, `Data/predict_constant_alpha/` |
| 7. Figures | `python visualization.py` | `*/Result/` |

Steps 2, 3, 7 have no shell wrapper; run them with `--help` for their options.

---

## `generate_sqg.sh`: SQG trajectories

```bash
./generate_sqg.sh --split train|val|test
```

The split fixes the trajectory ids, how many there are and where they go:

| Split | Trajectory ids | Files | Output |
|---|---|---|---|
| `train` | 0 – 1199 | 1200 | `Data/train/` |
| `val` | 1200 – 1349 | 150 | `Data/val/` |
| `test` | 1350 – 1499 | 150 | `Data/test/` |

- A trajectory whose `.npy` already exists is skipped. Existing files are
  never overwritten, and an interrupted run continues where it stopped.
- The initial noise is not seeded, so every run produces different
  trajectories.

## `distribution_check.sh`: distribution of the inverted latents

```bash
./distribution_check.sh --dataset euler|rk4
```

Runs every check for one dataset, in order: the rejection ratio, p-value
histograms (Shapiro–Wilk, z-test, chi-square), the global parameters (mean and
variance against N(0, 1)) and the power spectrum.

| Dataset | Reads | Writes |
|---|---|---|
| `euler` | `Data/invert/distribution_check_val` | `Analysis/Result/DistributionCheck/` |
| `rk4` | `Data/invert/from_val_rk4` | `Analysis/Result/DistributionCheck/RK4/` |

The figures of that dataset are overwritten.

## `train_ou.sh`: time-varying OU models of the latents

```bash
./train_ou.sh --x0 no|own|same --fit c2|sigma_c2 [--dataset euler|rk4]
```

| Command | Model | What it learns |
|---|---|---|
| `--x0 no --fit c2` | `c2_<ds>_withoutx0` | alpha from (lead, channel, y), no x0 |
| `--x0 own --fit c2` | `c2_<ds>` | alpha conditioned on each window's own initial state x0 |
| `--x0 same --fit c2` | `c2_<ds>_same_x0` | the same, with one x0 for all windows (control) |
| `--x0 own --fit sigma_c2` | `Sigma_n_c2_<ds>` | sigma and alpha, with hand-made features of x0 |

- `--fit c2` treats the latents as unit variance and fits only
  alpha_k = exp(-c2_k / 2); `--fit sigma_c2` fits the variance as well.
  `--x0 no --fit sigma_c2` does not exist.
- `--dataset` defaults to `euler` (`Data/invert/from_val`); `rk4` is
  `Data/invert/from_val_rk4`. `<ds>` in the model name is the dataset.
- Each preset keeps the recipe it was tuned with (learning-rate schedule,
  early stopping, best or last epoch); see `PRESETS` in
  `OU_process/train_ou.py`.
- Writes `OU_process/Models/<name>.pt`, and in `OU_process/Result` the loss
  plot and `<name>_history.json`. After both `--x0 own` and `--x0 same`
  (with `--fit c2`) have been trained, it also draws `c2_<ds>_x0_effect.png`.
- Existing files are overwritten. The forecasts use `c2_euler_withoutx0.pt`
  and `c2_euler.pt`; a forecast folder made with an older checkpoint will
  refuse to resume (its checkpoint fingerprint no longer matches).

## `forecasting.sh`: every forecast, detached

```bash
./forecasting.sh start                       # run every arm
./forecasting.sh start --mode M --latent L   # run only the matching arm(s)
./forecasting.sh status                      # which arm, how far, ETA
./forecasting.sh follow                      # tail the live log (Ctrl-C is safe)
./forecasting.sh stop                        # kill the run
./forecasting.sh notify-test                 # send a test notification
```

Each arm is one call of `python -m Condition_model.forecasting --mode M --latent L`.
`--mode` or `--latent` may be given alone (`--mode arci` runs every arci arm).

**`--mode continuous`**: leads 1–24 from one anchor per window, 10 members,
Euler with 100 steps, 50 windows of the test split. The arms differ only in the
latent chain z_k = a_k z_{k-1} + sqrt(1 - a_k²) eps_k:

| Arm | `--latent` | Latent chain |
|---|---|---|
| `uncorrelated_noise` | `0` | a = 0, a fresh latent every lead |
| `fixed_noise` | `1` | a = 1, one latent for every lead |
| `ou_no_x0` | `ou_no_x0` | a_k from `OU_process/Models/c2_euler_withoutx0.pt` |
| `ou_x0` | `ou_x0` | a_k from `OU_process/Models/c2_euler.pt`, conditioned on x0 |

All continuous arms use the same windows and the same random innovations, so
they differ in the latent correlation and nothing else. Each writes its
forecasts (`traj*_predicts.npy`, `traj*_truth.npy`), `temporal_difference.npz`
and `meta.json` to `Data/forecasting/<arm>/`; the two OU arms write no metrics
or plots.

**`--mode arci`**: whole 100-frame test trajectories from frame 0, 99 leads,
re-anchoring on its own forecast every 24 leads, 20 members, 50 trajectories,
one constant-alpha chain (a = 0.7133, the measured lag-1 correlation):

| Arm | `--latent` | Writes |
|---|---|---|
| `predict_constant_alpha` | `constant` | `Data/predict_constant_alpha/`: forecasts, `metrics.npz`, `metrics.png` |

Notes:

- **Resuming**: an arm whose output is complete is skipped, so starting again
  only runs what is missing. A folder refuses to grow if it was written with a
  different model checkpoint or settings (recorded in its `meta.json`).
- **Settings** are environment variables at the top of `forecasting.sh`, e.g.
  `DF_TRAJ` (windows per arm), `DF_ENS` (members), `DF_SPLIT`,
  `DF_MICRO_ENS` (members per GPU call, for memory). `DF_FORCE="ou_x0"`
  deletes and recomputes that arm, e.g. after swapping its model.
- **Detached**: the run survives closing the terminal or an SSH disconnect.
  Only `./forecasting.sh stop`, a reboot or the OOM killer ends it. Logs go to
  `logs/`.
- **Notifications** (optional): configure ntfy and/or email in
  `~/.config/thesis-notify.env`, outside the repo, as described at the top of
  `Tools/notify.py`. Without it, notifications are skipped.

## `visualization.py`: thesis figures

```bash
python visualization.py [--figure NAME]    # default all
```

| `--figure` | Figures | Written to |
|---|---|---|
| `metrics` | RMSE / CRPS / SSR of the constant-alpha forecast, first 24 leads (`metrics24h.png`) and all 99 leads (`metrics.png`) | `Condition_model/Result/` |
| `td` | temporal difference of the forecasts with different latent dynamics (`overview.png`, `fits.png`) | `OU_process/Result/` |
| `sqg_gif` | `sqg.gif` | `SQG_generation/Result/` |
| `forecast_gif`, `ensemble_gif` | `forecast.gif`, `ensemble.gif` | `Condition_model/Result/` |
| `latent_gif`, `ou_gif` | `latent_dynamics.gif`, `ou_vs_tvou.gif` | `OU_process/Result/` |
| `gif` | every animation | |
| `all` | everything above | |

Needs the forecasts of step 6. `latent_gif` and `ou_gif` also need a
constant-OU continuous forecast of the same window, which `forecasting.sh` does
not make:

```bash
python -m Condition_model.forecasting --mode continuous --latent constant --n-traj 1 --dirname constant_ou
```

It only reads `Data/` and overwrites the figures of the chosen kind. The
animation speed is `GIF_FPS` in `visualization.py`.
