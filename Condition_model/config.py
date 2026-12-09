from pathlib import Path
from .diffusion_networks import SongUNet

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH    = PROJECT_ROOT / 'Data'

DATA_TRAIN = DATA_PATH / 'train'   
DATA_VAL   = DATA_PATH / 'val'        
DATA_TEST  = DATA_PATH / 'test'       


MODEL_NAME = 'conditional_flowmatching_v2'
MODEL_DIR  = PROJECT_ROOT / 'Condition_model' / 'Models'
SAVE_PATH  = MODEL_DIR / f'{MODEL_NAME}.pth'                 # epoch 300, what everything loads
LAST_PATH  = SAVE_PATH
LOG_PATH   = MODEL_DIR / f'{MODEL_NAME}_training_log.csv'
PLOT_PATH  = MODEL_DIR / f'{MODEL_NAME}.png'

NORM_STD = 2660   
MAX_LEAD = 24       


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
