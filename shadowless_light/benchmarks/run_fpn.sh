set -eu
D=runs/simcc_pose/fpn_1216
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
for mode in crop full; do
    until ssh -o ConnectTimeout=8 -o BatchMode=yes home "test -f shadowless_light/$D/$mode/done"; do
        if ssh -o ConnectTimeout=8 -o BatchMode=yes home "grep -q 'Traceback (most recent call last)' shadowless_light/$D/$mode/train.log"; then exit 1; fi
        sleep 60
    done
    mkdir -p "$D/$mode"
    scp -q "home:shadowless_light/$D/$mode/best.onnx" "home:shadowless_light/$D/$mode/train.log" "$D/$mode/"
    opts=(--align)
    if [[ "$mode" == full ]]; then opts=(--full-fpn); fi
    .venv/bin/python -m benchmarks.public_pose --model "$D/$mode/best.onnx" "${opts[@]}" --out "results/aligned/fpn_${mode}_public.json"
done
