#!/usr/bin/env bash
# Linux / RunPod setup: EndoDAC at the pinned commit, a venv with CUDA 12 PyTorch + xformers,
# and the Depth Anything ViT-B/14 weights EndoDAC starts from.
#
#   bash scripts/setup_env.sh            # venv in ./.venv (on RunPod keep the repo under /workspace)
#   EDX_VENV=/workspace/venvs/edx bash scripts/setup_env.sh
#
# EndoDAC pins torch 2.0.0/cu117 + xformers 0.0.18; CUDA 12 machines use torch 2.4.1/cu124 +
# xformers 0.0.28.post1 (cu124 index) instead (EndoDAC runs unchanged; xformers is optional for it).
# cuml, open3d and submitit (in EndoDAC's requirements) are only used by its visualisation
# scripts and are not installed. Validated on RunPod: python 3.11, torch 2.4.1+cu124.
set -euo pipefail
cd "$(dirname "$0")/.."

ENDODAC_URL=https://github.com/BeileiCui/EndoDAC
ENDODAC_COMMIT=22ec911b270d056fdd7f430474e4be407cce8287
DEPTH_ANYTHING_ID=163ILZcnz_-IUoIgy1UF_r7PAQBqgDbll
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu124}
VENV=${EDX_VENV:-.venv}
PY=${PYTHON:-python3}

# keep pip's cache on the RunPod network volume when there is one
if [ -d /workspace ] && [ -z "${PIP_CACHE_DIR:-}" ]; then export PIP_CACHE_DIR=/workspace/.cache/pip; fi

echo "== EndoDAC @ ${ENDODAC_COMMIT:0:7}"
if [ ! -d third_party/EndoDAC/.git ]; then
  git clone "$ENDODAC_URL" third_party/EndoDAC
fi
git -C third_party/EndoDAC fetch -q origin || true
git -C third_party/EndoDAC checkout -q "$ENDODAC_COMMIT"

echo "== Python environment in $VENV"
if [ ! -x "$VENV/bin/python" ]; then
  "$PY" -m venv "$VENV" || { apt-get update -qq && apt-get install -y -qq python3-venv && "$PY" -m venv "$VENV"; }
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
pip install -q --upgrade pip
pip install -q torch==2.4.1 torchvision==0.19.1 --index-url "$TORCH_INDEX"
pip install -q xformers==0.0.28.post1 --index-url "$TORCH_INDEX" \
  || echo "WARNING: xformers not installed; EndoDAC falls back to standard attention"
pip install -q -r requirements.txt

echo "== Depth Anything ViT-B/14 weights"
W=third_party/EndoDAC/pretrained_model/depth_anything_vitb14.pth
mkdir -p "$(dirname "$W")"
if [ ! -s "$W" ]; then
  gdown "$DEPTH_ANYTHING_ID" -O "$W"
fi

python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
from edx.endodac import import_endodac
import_endodac()
print("EndoDAC import OK")
PY
echo "== done. Activate with: source $VENV/bin/activate"
