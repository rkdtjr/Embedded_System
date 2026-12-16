set -eu
D=runs/simcc_pose/roi_1216
trap 'touch "$D/roi_finetune.failed"' ERR
until test -f "$D/cache.done"; do
    kill -0 "$(cat "$D/cache.pid")"
    sleep 15
done
export PYTHONPATH="$PWD/$D:$PWD/runs/simcc_pose/aligned_1212:$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
date -Is
.venv/bin/python -u "$D/training/train_fpn.py" crop --roi-dir "$D" --init runs/simcc_pose/fpn_1216/crop/best.pt --out "$D/roi_finetune" --epochs 25
date -Is
