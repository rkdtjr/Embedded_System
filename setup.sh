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

setup_pi() {
  sudo apt-get update
  sudo apt-get install -y build-essential curl dpkg-dev fakeroot gettext-base git libusb-1.0-0 \
    python3-venv python3-picamera2
  if [[ ! -f /usr/include/wiringSerial.h ]]; then
    local src
    src=$(mktemp -d)
    git clone --depth 1 https://github.com/WiringPi/WiringPi.git "$src"
    (cd "$src" && ./build debian)
    sudo apt-get install -y "$src"/debian-template/wiringpi*.deb
  fi
  if ! id -nG | grep -qw dialout; then
    sudo usermod -aG dialout "$(id -un)"
    echo "Log out and back in before starting the controller."
  fi

  # Keep the CLI local and leave the user's Arduino board index settings alone.
  mkdir -p build
  if [[ ! -x build/arduino-cli ]]; then
    curl -fL --retry 3 -o build/arduino-cli.tar.gz \
      https://github.com/arduino/arduino-cli/releases/download/v1.6.1/arduino-cli_1.6.1_Linux_ARM64.tar.gz
    echo '99d1399218d0ff6979356c922a90758829537ca69835dc0cd85244cf6bb985c6  build/arduino-cli.tar.gz' | sha256sum -c -
    tar -xzf build/arduino-cli.tar.gz -C build arduino-cli
  fi
  local index=https://github.com/earlephilhower/arduino-pico/releases/download/global/package_rp2040_index.json
  build/arduino-cli core update-index --additional-urls "$index"
  build/arduino-cli core install rp2040:rp2040@6.5.0 --additional-urls "$index"
}

if [[ -r /proc/device-tree/model ]] && grep -aq 'Raspberry Pi' /proc/device-tree/model; then
  if [[ $(uname -m) != aarch64 ]]; then
    echo "Use 64-bit Raspberry Pi OS for the Pico toolchain." >&2
    exit 1
  fi
  setup_pi
  /usr/bin/python3 -m venv --system-site-packages .venv
  .venv/bin/python -c 'import picamera2'
fi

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
