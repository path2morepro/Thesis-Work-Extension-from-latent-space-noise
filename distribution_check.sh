#!/usr/bin/env bash
# Distribution check of the inverted latents: every experiment for one dataset.
#
#   ./distribution_check.sh --dataset euler|rk4
#
# Runs, in order: rejection ratio, p-value histograms (Shapiro-Wilk, z-test,
# chi-square), global parameters (mean / variance against N(0,1)) and the
# power spectrum.
#
#   euler   Data/invert/distribution_check_val   -> Analysis/Result/DistributionCheck
#   rk4     Data/invert/from_val_rk4             -> Analysis/Result/DistributionCheck/RK4
#
# The figures of that dataset are overwritten.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-$ROOT/.venv/bin/python}"
USAGE='usage: ./distribution_check.sh --dataset euler|rk4'

DATASET=''
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dataset) DATASET="${2:-}"; shift 2 ;;
        *) echo "$USAGE" >&2; exit 1 ;;
    esac
done

case "$DATASET" in
    euler|rk4) ;;
    *) echo "$USAGE" >&2; exit 1 ;;
esac

exec "$PY" "$ROOT/Analysis/distribution_check.py" --dataset "$DATASET"
