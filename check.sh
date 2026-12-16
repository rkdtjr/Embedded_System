#!/usr/bin/env bash
set -euo pipefail

echo "=== 1. Ruff (Python lint) ==="
.venv/bin/ruff check src train tests

echo "=== 2. Pyright (Python static type check) ==="
.venv/bin/pyright

echo "=== 3. C strict compile + Clang Static Analyzer ==="
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
cat > "$TMP/wiringSerial.h" <<'H'
int serialOpen(const char *dev, int baud);
void serialFlush(int fd);
void serialPuts(int fd, const char *s);
void serialClose(int fd);
H
gcc -O2 -Wall -Wextra -Werror -Wshadow -Wconversion -I"$TMP" -Isrc/control \
  -c src/control/shadowless_ctrl.c -o "$TMP/ctrl.o"
gcc -O2 -Wall -Wextra -Werror -Wshadow -Wconversion -Isrc/control \
  -c src/control/shadowless_control.c -o "$TMP/control.o"
(cd "$TMP" && clang --analyze -Xanalyzer -analyzer-output=text -I"$TMP" -I"$OLDPWD/src/control" \
  "$OLDPWD/src/control/shadowless_ctrl.c" "$OLDPWD/src/control/shadowless_control.c") 2>&1 | tee "$TMP/clang.log"
test ! -s "$TMP/clang.log"

echo "=== 4. C invariant tests (ASan + UBSan) ==="
gcc -O2 -Wall -Wextra -Werror -Wshadow -fsanitize=address,undefined -Isrc/control \
  tests/test_control.c src/control/shadowless_control.c -o "$TMP/test_control" -lm
"$TMP/test_control"

echo "=== 5. Python invariant tests ==="
PYTHONPATH=src:. .venv/bin/python -m unittest discover -s tests -v
