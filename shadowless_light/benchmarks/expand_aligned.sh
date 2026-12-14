#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/handmpl YOLO_CONFIG_DIR=/tmp/handyolo
D=runs/simcc_pose/aligned_1212
R=results/aligned
until test -s "$R/D_hint.json"; do sleep 60; done
winner=$(.venv/bin/python -m benchmarks.select_pose)
echo "Selected $winner"
echo "$winner" > "$R/architecture"
align=(--align)
case "$winner" in
  A) head=simcc; align=();;
  B) head=simcc;;
  C) head=xy;;
  D) head=xyz;;
  *) exit 2;;
esac
ssh -o BatchMode=yes home "cd shadowless_light; test -e '$D/extra/ready' || exit 1; nohup bash '$D/run_expansion.sh' '$winner' >'$D/expansion.log' 2>&1 </dev/null & echo \$! >'$D/expansion.pid'"
for name in E F; do
    mkdir -p "$D/$name"
    until ssh -o BatchMode=yes -o ConnectTimeout=10 home "test -f shadowless_light/$D/$name/done"; do sleep 90; done
    model="$D/$name/best_${head}_192.onnx"
    for file in "$model" "$D/$name/best.pt" "$D/$name/train.log"; do
        scp -q "home:shadowless_light/$file" "$file.part"
        mv "$file.part" "$file"
    done
    for test in public hint; do
        .venv/bin/python -m "benchmarks.${test}_pose" --model "$model" "${align[@]}" --out "$R/${name}_$test.json" >"$R/${name}_$test.log" 2>&1
    done
    .venv/bin/python -m benchmarks.aligned_report
done
date -Is
