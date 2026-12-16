set -eu
D="$PWD/runs/simcc_pose/roi_1216"
P="$PWD/.venv/bin/python"
trap 'touch "$D/extended_dataset/failed"' ERR
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
export PYTHONPATH="$D/extended_dataset:$PWD/runs/simcc_pose/aligned_1212:$PWD/src"
date -Is
"$P" -u "$D/extended_dataset/training/train_fpn.py" crop --out "$D/extended_dataset" --epochs 60 \
    --extra-train "$D/data/anyhand" "$D/data/interhand"
date -Is
cd "$D"
export PYTHONPATH="$D:$D/src"
for test in public boundary hint; do
    "$P" -u extended_dataset/benchmarks/eval_roi.py "$test" extended_dataset
done
touch extended_dataset/eval.done
date -Is
