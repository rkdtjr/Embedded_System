#!/usr/bin/env bash
# Run from the project root with the webcam attached to WSL.
set -eu
case "${1:-cropfix}" in
    original) detector=data/models/yolo11n_amodal_256_ncnn_model ;;
    background) detector=runs/simcc_pose/background_1215/yolo/weights/best_256_ncnn_model ;;
    cropfix) detector=runs/simcc_pose/cropfix_1215/best_256_ncnn_model ;;
    *) echo "Usage: bash benchmarks/demo_fpn.sh [original|background|cropfix] [ort|ncnn]" >&2; exit 2 ;;
esac
case "${2:-ort}" in
    ort) pose=runs/simcc_pose/fpn_1216/crop/best.onnx; threads=2 ;;
    ncnn) pose=runs/simcc_pose/fpn_1216/crop/ncnn/model.ncnn.param; threads=4 ;;
    *) echo "Choose ort or ncnn" >&2; exit 2 ;;
esac
echo "Detector $detector, pose $pose"
exec .venv/bin/python -u -m shadowless_ai.run --source webcam --backend twostage \
    --model-path "$detector" --pose-model "$pose" --yolo-threads 2 --pose-threads "$threads" \
    --imgsz 256 --pose-imgsz 192 --align --smooth-rotation --track-mode always --no-filter --coast-ms 0 --preview-flip
