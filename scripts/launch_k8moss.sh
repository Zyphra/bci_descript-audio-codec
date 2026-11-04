#!/usr/bin/env bash
# Canonical local launcher using the environments from the previous k8MOSS runs.
set -euo pipefail

if [[ $# -eq 0 ]]; then
    echo "Usage: bash scripts/launch_k8moss.sh --tokenizer_gpu 4 --args.load conf/k8moss_start_shorter_classifier.yml --save_path runs/test_k8moss"
    exit 0
fi

K8MOSS_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$K8MOSS_REPO_ROOT"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
export MPLCONFIGDIR="$PWD/runs/.cache/matplotlib"
export NUMBA_CACHE_DIR="$PWD/runs/.cache/numba"
export AUDIOTOOLS_FIF_INDEX_DIR="$PWD/runs/.cache/fif_index"
export WANDB_CACHE_DIR="$PWD/runs/.cache/wandb"
export WANDB_DATA_DIR="$PWD/runs/.cache/wandb-data"
export PYTHONPATH="$PWD:/data/groups/bci/jonhuml/workspace/bci_audiotools"

exec /data/groups/bci/chris/workspace/venv_dac/bin/python -u scripts/train_jrh.py \
    --classifier_python "$K8MOSS_REPO_ROOT/scripts/classifier_python.sh" "$@"
