#!/usr/bin/env bash
# Usage: ./demo.sh [--mp] [run.py options...]
set -euo pipefail
cd "$(dirname "$0")"

model=(
  --detector models/hand_detector_320_ncnn_model
  --pose models/hand_pose_3d_192.onnx
  --det-imgsz 320 --det-interval 6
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

if [[ " $* " == *" --mp "* ]]; then
  if [[ ! -e data/models/hand_landmarker.task ]]; then
    echo "MediaPipe model missing: run ./setup.sh first." >&2
    exit 1
  fi
elif [[ " $* " != *" --pose "* && ! -e models/hand_pose_3d_192.onnx ]]; then
  echo "Models missing: copy hand_detector_320_ncnn_model/ and hand_pose_3d_192.onnx into models/, or use --mp." >&2
  exit 1
fi

export PYTHONPATH=src DISPLAY="${DISPLAY:-:0}" QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"
exec .venv/bin/python -m shadowless_ai.run "${model[@]}" "${args[@]}"
