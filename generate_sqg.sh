#!/usr/bin/env bash
# Generate the SQG trajectories of one split.
#
#   ./generate_sqg.sh --split train|val|test
#
# The split fixes the trajectory ids, how many there are and where they go
# (the same table as Condition_model/config.py):
#
#   train   ids    0..1199   1200 files   Data/train
#   val     ids 1200..1349    150 files   Data/val
#   test    ids 1350..1499    150 files   Data/test
#
# A trajectory whose .npy already exists is skipped, so existing files are
# never overwritten and an interrupted run continues where it stopped.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-$ROOT/.venv/bin/python}"
USAGE='usage: ./generate_sqg.sh --split train|val|test'

SPLIT=''
while [[ $# -gt 0 ]]; do
    case "$1" in
        --split) SPLIT="${2:-}"; shift 2 ;;
        *) echo "$USAGE" >&2; exit 1 ;;
    esac
done

case "$SPLIT" in
    train) FIRST_ID=0;    COUNT=1200 ;;
    val)   FIRST_ID=1200; COUNT=150  ;;
    test)  FIRST_ID=1350; COUNT=150  ;;
    *) echo "$USAGE" >&2; exit 1 ;;
esac

exec "$PY" "$ROOT/SQG_generation/sqg_nature_run.py" \
    --out-dir "$ROOT/Data/$SPLIT" --first-id "$FIRST_ID" --count "$COUNT"
