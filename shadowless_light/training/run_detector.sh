#!/usr/bin/env bash
set -eu
D="$PWD/runs/simcc_pose/aligned_1212"
test -f "$D/F/done"
test -f "$D/detector_data/data.yaml"
test ! -e "$D/yolo/weights/best.pt"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -u training/train_amodal_hand_pose.py --data "$D/detector_data/data.yaml" --model yolo11n-pose.pt --imgsz 320 --epochs 100 --batch 64 --device 0 --workers 8 --project "$D" --name yolo
test -f "$D/yolo/weights/best_256.onnx"
touch "$D/yolo/done"
