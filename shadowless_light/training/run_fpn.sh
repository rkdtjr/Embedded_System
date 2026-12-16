set -eu
D="$PWD/runs/simcc_pose/fpn_1216"
export PYTHONPATH="$D:$PWD/runs/simcc_pose/aligned_1212:$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
for mode in crop full; do
    test ! -e "$D/$mode/done" || continue
    date -Is
    echo "Starting $mode"
    mkdir -p "$D/$mode"
    .venv/bin/python -u "$D/training/train_fpn.py" "$mode" --out "$D/$mode" > "$D/$mode/train.log" 2>&1
done
date -Is
