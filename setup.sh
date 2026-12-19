#!/usr/bin/env bash
# Usage: ./setup.sh [--ml]
set -euo pipefail
cd "$(dirname "$0")"

ml=0
case "${1:-}" in
  "") ;;
  --ml) ml=1 ;;
  *) echo "Usage: ./setup.sh [--ml]   (--ml adds training and check.sh tools)" >&2; exit 2 ;;
esac

if [[ ! -x .venv/bin/python ]]; then
  if python3 -c 'import picamera2' 2>/dev/null; then
    # picamera2 comes from apt and only works with the system Python.
    python3 -m venv --system-site-packages .venv
  elif command -v uv >/dev/null; then
    uv venv .venv
  else
    python3 -m venv .venv
  fi
fi

if [[ -x .venv/bin/pip ]]; then
  install=(.venv/bin/pip install)
  uninstall=(.venv/bin/pip uninstall -y)
else
  install=(uv pip install --python .venv/bin/python)
  uninstall=(uv pip uninstall --python .venv/bin/python)
fi

torch_build=$(.venv/bin/python -c 'import importlib.metadata as m; print(m.version("torch"))' 2>/dev/null || true)
if (( ml )); then
  # pip treats the CPU build as satisfying torch, so it would never switch to CUDA.
  if [[ $torch_build == *+cpu ]]; then "${uninstall[@]}" torch torchvision; fi
  "${install[@]}" -e '.[train,dev]'
else
  # ultralytics requires torch; the default Linux build adds gigabytes of CUDA libraries.
  if [[ -z $torch_build ]]; then
    "${install[@]}" --index-url https://download.pytorch.org/whl/cpu torch torchvision
  fi
  "${install[@]}" -e .
fi

mediapipe=data/models/hand_landmarker.task
if [[ ! -f $mediapipe ]]; then
  mkdir -p data/models
  curl -fL -o "$mediapipe.part" https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
  mv "$mediapipe.part" "$mediapipe"
fi
