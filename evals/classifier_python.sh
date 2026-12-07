#!/usr/bin/env bash
# Evaluation needs linear-attention-transformer, installed in the EEGFM environment.
# Keep the same evaluation environment and import paths as the previous runs.
set -euo pipefail

K8MOSS_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$K8MOSS_REPO_ROOT:/data/groups/bci/jonhuml/workspace/bci_audiotools:/data/groups/bci/jonhuml/venvs/eegfm/lib/python3.10/site-packages:/data/groups/bci/jonhuml/workspace/token_evals/miniFormer/.runtime/audio-deps"
exec /data/groups/bci/jonhuml/venvs/eegfm/bin/python "$@"
