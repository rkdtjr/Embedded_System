#!/usr/bin/env bash
# Usage: ./demo.sh [--mp] [run.py options...]
set -euo pipefail
cd "$(dirname "$0")"

model=(
  --detector runs/simcc_pose/cropfix_1215/best_256_ncnn_model
  --pose runs/simcc_pose/joint_query3_1217/model/best_3d.onnx
  --det-threads 2 --pose-threads 2 --align --smooth-rotation
)
args=()
for arg in "$@"; do
  if [[ $arg == --mp ]]; then
    model=(--pose data/models/hand_landmarker.task)
  else
    args+=("$arg")
  fi
done

export PYTHONPATH=src DISPLAY="${DISPLAY:-:0}" QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"
exec .venv/bin/python -m shadowless_ai.run "${model[@]}" "${args[@]}"
