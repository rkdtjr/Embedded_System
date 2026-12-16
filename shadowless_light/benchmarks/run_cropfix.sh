set -eu
D=runs/simcc_pose/cropfix_1215
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
until ssh -o ConnectTimeout=8 -o BatchMode=yes home "test -f shadowless_light/$D/done"; do
    if ssh -o ConnectTimeout=8 -o BatchMode=yes home "grep -q 'Traceback (most recent call last)' shadowless_light/$D/train.log"; then exit 1; fi
    sleep 60
done
mkdir -p "$D"
for size in 320 256; do
    model=best_${size}_ncnn_model
    scp -qr "home:shadowless_light/$D/yolo/weights/$model" "$D/"
    .venv/bin/python -m benchmarks.public_pose --model "$D/$model" --yolo-size "$size" --out "results/aligned/cropfix${size}_public.json"
    .venv/bin/python -m benchmarks.articulation --model "$D/$model" --size "$size" --out "results/cropfix_bend_$size.json"
done
