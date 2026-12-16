set -eu
D="$PWD/runs/simcc_pose/roi_1216"
P="$PWD/.venv/bin/python"
trap 'touch "$D/A2/failed"' ERR
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
export PYTHONPATH="$D/A2:$PWD/runs/simcc_pose/aligned_1212:$PWD/src"
date -Is
"$P" -u "$D/A2/training/train_fpn.py" crop --out "$D/A2" --epochs 60 \
    --extra-train "$D/data/anyhand" "$D/data/interhand"
date -Is
cd "$D"
export PYTHONPATH="$D:$D/src"
for test in public boundary hint; do
    "$P" -u A2/benchmarks/eval_roi.py "$test" A2
done
touch A2/eval.done
date -Is
