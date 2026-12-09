"""Project-wide settings: paths, data constants and the model architecture.

Anything more than one module needs lives here, so a path or a number changes
in exactly one place. Importing this module is cheap: it does not pull in the
training code, the samplers or any data.
"""
from pathlib import Path

from .diffusion_networks import SongUNet


# ── paths ─────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH    = PROJECT_ROOT / 'Data'

# The split IS the directory — there is no in-folder split any more.
# Trajectory ids are global and never overlap between folders:
DATA_TRAIN = DATA_PATH / 'train'      # 1200 files, ids    0..1199
DATA_VAL   = DATA_PATH / 'val'        #  150 files, ids 1200..1349
DATA_TEST  = DATA_PATH / 'test'       #  150 files, ids 1350..1499

# The trained model. Every stage that loads it (forecasting, inversion) takes
# SAVE_PATH from here. conditional_flowmatching_v2.pth is the full training
# checkpoint at epoch 300 (all epochs, no early stop; weights under 'model').
# The data in Data/ (inverted and forecast) were made with the earlier
# early-stopped checkpoint (epoch 296, sha256 1a48dd3b80bb..., recorded in their
# meta.json); the thesis conclusions do not depend on which of the two is used.
MODEL_NAME = 'conditional_flowmatching_v2'
MODEL_DIR  = PROJECT_ROOT / 'Condition_model' / 'Models'
SAVE_PATH  = MODEL_DIR / f'{MODEL_NAME}.pth'                 # epoch 300, what everything loads
LAST_PATH  = MODEL_DIR / 'conditional_flowmatching_keeptraining.pth'   # resume the training from interruption
LOG_PATH   = MODEL_DIR / f'{MODEL_NAME}_training_log.csv'
PLOT_PATH  = MODEL_DIR / f'{MODEL_NAME}.png'


# ── data ──────────────────────────────────────────────────────────────────
NORM_STD = 2660     # every field is divided by this before it reaches the model
MAX_LEAD = 24       # direct leads 1..24 (lead 0 is not trained); label = k / MAX_LEAD


# ── model ─────────────────────────────────────────────────────────────────
IMG_CHANNELS   = 2
IMG_RESOLUTION = 64
FILTERS        = 32
LABEL_DROPOUT  = 0.0         # CFG not used — must be 0.0


def build_model(device):
    """The network, untrained: the ONE definition train.py and CondSampler share.

    SongUNet with in_channels=4: [z_s (2ch)] cat [x_t (2ch)].
    time_emb=1 enables the lead-time positional embedding (map_time); the
    checkpoint has map_time.freqs, so it must stay 1.
    label_dropout only acts in training mode, so it never touches sampling.
    """
    return SongUNet(
        img_resolution     = IMG_RESOLUTION,
        in_channels        = IMG_CHANNELS * 2,  # 2 (z_s) + 2 (x_t conditioning)
        out_channels       = IMG_CHANNELS,
        embedding_type     = 'positional',
        encoder_type       = 'residual',
        decoder_type       = 'standard',
        channel_mult_noise = 2,
        resample_filter    = [1, 3, 3, 1],
        model_channels     = FILTERS,
        channel_mult       = [2, 2, 2],
        attn_resolutions   = [32],
        label_dropout      = LABEL_DROPOUT,     # 0.0 — no CFG
        time_emb           = 1,                 # must be 1 for lead-time conditioning
    ).to(device)
