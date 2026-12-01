#!/usr/bin/env bash
# setup -> download -> prepare -> train -> evaluate. Every step skips work already done, so the
# script can be re-run after an interruption (training itself restarts from epoch 0).
#
#   bash scripts/run_all.sh [extra EndoDAC training options, e.g. --num_epochs 20 --batch_size 8]
#
# Environment: COOKIES=cookies.txt (Google Drive cookies for C3VD), MODEL_NAME (default
# endodac_edx), DATA (default data), LOGS (default logs), EDX_VENV (default .venv).
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL_NAME=${MODEL_NAME:-endodac_edx}
DATA=${DATA:-data}
LOGS=${LOGS:-logs}
VENV=${EDX_VENV:-.venv}

[ -x "$VENV/bin/python" ] && [ -f third_party/EndoDAC/pretrained_model/depth_anything_vitb14.pth ] \
  || bash scripts/setup_env.sh
# shellcheck disable=SC1091
source "$VENV/bin/activate"

echo "== download"
python -m edx.download all --root "$DATA/raw" --prepared "$DATA/prepared" ${COOKIES:+--cookies "$COOKIES"} \
  || echo "WARNING: some downloads failed (see above); continuing with the data that is there"

echo "== prepare (train split only; raw archives are deleted afterwards)"
python -m edx.prepare --raw "$DATA/raw" --out "$DATA/prepared"

RUN="$LOGS/$MODEL_NAME"
if [ ! -f "$RUN/TRAINING_DONE" ]; then
  echo "== train"
  python -m edx.train --data_path "$DATA/prepared" --log_dir "$LOGS" --model_name "$MODEL_NAME" "$@"
  touch "$RUN/TRAINING_DONE"
fi

echo "== evaluate (internal hold-outs)"
# EndoDAC saves weights_<epoch> whenever the hold-out RMSE improves: the highest epoch is the best.
BEST=$(ls -d "$RUN"/models/weights_[0-9]* | awk -F_ '{print $NF, $0}' | sort -n | tail -1 | cut -d' ' -f2-)
python -m edx.evaluate --data_path "$DATA/prepared" --load_weights_folder "$BEST" --out "$RUN/internal_val.json"
echo "best weights: $BEST"
