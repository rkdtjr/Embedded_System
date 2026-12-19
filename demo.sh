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
elif [[ " $* " != *" --pose "* && " $* " != *" --pose="* && ! -e models/hand_pose_3d_192.onnx ]]; then
  echo "Missing bundled pose model. Run git restore -- models/hand_pose_3d_192.onnx" >&2
  exit 1
fi

if [[ " $* " != *" --mp "* && " $* " != *" --detector "* && " $* " != *" --detector="* ]]; then
  for file in models/hand_detector_320_ncnn_model/{metadata.yaml,model.ncnn.param,model.ncnn.bin}; do
    if [[ ! -f "$file" ]]; then
      echo "Missing bundled detector file. Run git restore -- $file" >&2
      exit 1
    fi
  done
fi

export PYTHONPATH=src DISPLAY="${DISPLAY:-:0}" QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"
exec .venv/bin/python -m shadowless_ai.run "${model[@]}" "${args[@]}"
