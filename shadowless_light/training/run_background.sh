set -eu
D="$PWD/runs/simcc_pose/background_1215"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -u "$D/prepare_background.py"
.venv/bin/python -u training/train_amodal_hand_pose.py --model runs/simcc_pose/aligned_1212/yolo/weights/best.pt --data "$D/data/data.yaml" --imgsz 320 --epochs 20 --batch 64 --device 0 --workers 8 --project "$D" --name yolo
test -f "$D/yolo/weights/best_256.onnx"
touch "$D/done"
