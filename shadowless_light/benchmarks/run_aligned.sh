#!/usr/bin/env bash
# Run from the project root. Training outputs remain isolated from deployed models.
set -euo pipefail
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/handmpl YOLO_CONFIG_DIR=/tmp/handyolo
D=runs/simcc_pose/aligned_1212
R=results/aligned
mkdir -p "$D" "$R"
for pair in A:simcc MP:task B:simcc C:xy D:xyz; do
    name=${pair%:*}
    head=${pair#*:}
    align=()
    case "$name" in
        MP) model=data/models/hand_landmarker.task;;
        A) model=runs/mnv4_sets123_60/best_simcc_192.onnx;;
        *)
            align=(--align)
            mkdir -p "$D/$name"
            model="$D/$name/best_${head}_192.onnx"
            if [[ ! -s $model ]]; then
                echo "$(date -Is) waiting for $name"
                until ssh -o BatchMode=yes -o ConnectTimeout=10 home "test -f shadowless_light/$D/$name/done"; do
                    sleep 90
                done
                for file in "$model" "$D/$name/best.pt" "$D/$name/train.log"; do
                    scp -q "home:shadowless_light/$file" "$file.part"
                    mv "$file.part" "$file"
                done
            fi;;
    esac
    for test in public hint; do
        out="$R/${name}_$test.json"
        if [[ -s $out ]]; then continue; fi
        if [[ $test == hint ]]; then
            until [[ -e data/hint/verified ]]; do sleep 20; done
        fi
        echo "$(date -Is) $name $test"
        .venv/bin/python -m "benchmarks.${test}_pose" --model "$model" "${align[@]}" --out "$out" >"${out%.json}.log" 2>&1
    done
done
date -Is
