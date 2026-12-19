#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

firmware=build/firmware/shadowless_pico.ino.uf2
if [[ ! -s $firmware || src/pico/shadowless_pico.ino -nt $firmware ]]; then
  echo "Firmware missing or outdated. Run ./build.sh first." >&2
  exit 1
fi

# BOOTSEL exposes a USB volume. Never guess between multiple mounted boards.
mapfile -t targets < <(findmnt -rn -o TARGET -t vfat -S LABEL=RP2350)
if (( ${#targets[@]} != 1 )) || ! grep -qi RP2350 "${targets[0]}/INFO_UF2.TXT"; then
  echo "Connect one Pico 2 while holding BOOTSEL and mount its RP2350 volume." >&2
  exit 1
fi
cp "$firmware" "${targets[0]}/"
