set -eu
D=runs/simcc_pose/roi_1216
P=$PWD/.venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
until test -f "$D/roi_finetune/done"; do
    test ! -e "$D/roi_finetune.failed" || exit 1
    sleep 20
done
if test "$1" = eval; then
    cd "$D"
    export PYTHONPATH="$PWD:$PWD/src"
    for test in public boundary hint; do
        if test "$test" = hint; then
            until test -f val300.done || test -f eval_data.done; do sleep 15; done
        fi
        "$P" -u -m benchmarks.eval_roi "$test"
    done
    touch eval.done
else
    export PYTHONPATH="$PWD/$D:$PWD:$PWD/src"
    until test -e "$D/anyhand.jsonl" && test -e "$D/interhand.jsonl"; do
        for source in anyhand interhand; do
            if test -f "$D/data/$source/done" && test ! -f "$D/$source.jsonl"; then
                "$P" -u "$D/cache_roi.py" "$D/data/$source" train "$D/$source.jsonl"
            fi
        done
        sleep 20
    done
    touch "$D/extra_cache.done"
fi
