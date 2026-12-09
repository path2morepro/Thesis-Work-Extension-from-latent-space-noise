#!/usr/bin/env bash
# Train one time-varying OU model of the latents (OU_process/train_ou.py).
#
#   ./train_ou.sh --x0 no|own|same --fit c2|sigma_c2 [--dataset euler|rk4]
#
#   --x0 no   --fit c2         c2_<ds>_withoutx0   x0-free
#   --x0 own  --fit c2         c2_<ds>             each window its own x0
#   --x0 same --fit c2         c2_<ds>_same_x0     one x0 for all windows (control)
#   --x0 own  --fit sigma_c2   Sigma_n_c2_<ds>     sigma and c2, hand features on x0
#
# --dataset defaults to euler (Data/invert/from_val); rk4 is Data/invert/from_val_rk4.
# Writes OU_process/Models/<name>.pt and its plot / history in OU_process/Result,
# overwriting what is there.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-$ROOT/.venv/bin/python}"
USAGE='usage: ./train_ou.sh --x0 no|own|same --fit c2|sigma_c2 [--dataset euler|rk4]'

X0=''
FIT=''
DATASET='euler'
while [[ $# -gt 0 ]]; do
    case "$1" in
        --x0)      X0="${2:-}"; shift 2 ;;
        --fit)     FIT="${2:-}"; shift 2 ;;
        --dataset) DATASET="${2:-}"; shift 2 ;;
        *) echo "$USAGE" >&2; exit 1 ;;
    esac
done

case "$X0" in no|own|same) ;; *) echo "$USAGE" >&2; exit 1 ;; esac
case "$FIT" in c2|sigma_c2) ;; *) echo "$USAGE" >&2; exit 1 ;; esac
case "$DATASET" in euler|rk4) ;; *) echo "$USAGE" >&2; exit 1 ;; esac

cd "$ROOT"
exec "$PY" -m OU_process.train_ou --x0 "$X0" --fit "$FIT" --dataset "$DATASET"
