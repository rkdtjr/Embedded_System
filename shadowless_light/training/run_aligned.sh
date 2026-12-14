#!/usr/bin/env bash
set -eu
D=runs/simcc_pose/aligned_1212
export HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/$D:$PWD:$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for pair in B:simcc C:xy D:xyz; do
    name=${pair%:*}
    head=${pair#*:}
    if test -e "$D/$name/done"; then continue; fi
    date -Is
    echo "Starting $name"
    mkdir -p "$D/$name"
    .venv/bin/python -u "$D/train_simcc_pose.py" --data-dir data/datasets_amodal --composite-rgb runs/simcc_pose/mnv4_sets123_60/rgb --backbone mobilenetv4_conv_medium.e500_r256_in1k --img-size 192 --num-bins 384 --epochs 60 --batch-size 128 --lr 1e-3 --workers 8 --device cuda --align --head "$head" --out-dir "$D/$name" >"$D/$name/train.log" 2>&1
    touch "$D/$name/done"
    echo "Finished $name"
done
date -Is
