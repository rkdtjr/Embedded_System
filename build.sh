#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [[ ! -x build/arduino-cli ]]; then
  echo "Run ./setup.sh on the Raspberry Pi first." >&2
  exit 1
fi

gcc -O2 -Wall -o src/control/shadowless_ctrl \
  src/control/shadowless_ctrl.c src/control/shadowless_control.c -lwiringPi -lpthread -lm

# Arduino requires the sketch directory and the main .ino to share a name.
mkdir -p build/shadowless_pico
cp src/pico/shadowless_pico.ino build/shadowless_pico/
build/arduino-cli compile --fqbn rp2040:rp2040:rpipico2 \
  --output-dir "$PWD/build/firmware" build/shadowless_pico
