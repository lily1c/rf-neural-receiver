#!/usr/bin/env bash
set -euo pipefail

# Quick-start runner for Google Colab / Kaggle / any Linux NVIDIA GPU instance.
# Usage (from repository root):
#   bash scripts/run_cloud_train.sh /path/to/speech-modulation-asr

CORPUS_ROOT="${1:-../speech-modulation-asr}"
MANIFEST="${CORPUS_ROOT}/data/master/master_manifest.json"

python3 -m pip install -q --upgrade pip
python3 -m pip install -q -r requirements.txt

python3 -m rf_rx.train_torch \
  --manifest "${MANIFEST}" \
  --corpus-root "${CORPUS_ROOT}" \
  --out-dir outputs/torch_rx \
  --epochs 25 \
  --batch-size 16 \
  --window-sec 1.0 \
  --channels 48

python3 -m rf_rx.benchmark \
  --manifest "${MANIFEST}" \
  --corpus-root "${CORPUS_ROOT}" \
  --onnx-path outputs/torch_rx/rf_neural_rx.onnx \
  --out-dir outputs/benchmark
