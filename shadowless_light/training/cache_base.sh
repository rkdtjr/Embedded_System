set -eu
D=runs/simcc_pose/roi_1216
export PYTHONPATH="$PWD/$D:$PWD:$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for split in train val; do
    test -s "$D/$split.jsonl" || .venv/bin/python -u "$D/cache_roi.py" runs/simcc_pose/bend_1215/data "$split" "$D/$split.jsonl"
done
touch "$D/cache.done"
