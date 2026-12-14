import argparse
from pathlib import Path

import torch.multiprocessing as mp
from ultralytics import YOLO


def main() -> None:
    # Avoid Docker 64MB /dev/shm exhaustion when using multi-worker DataLoaders
    mp.set_sharing_strategy("file_system")

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/datasets_aug/data.yaml"))
    parser.add_argument("--base-model", type=str, default="yolo11n-pose.pt")
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--project", type=str, default="runs/hand_pose")
    parser.add_argument("--name", type=str, default="yolo11n_closeup_edge_416")
    parser.add_argument("--skip-export", action="store_true")
    args = parser.parse_args()

    model = YOLO(args.base_model)
    results = model.train(
        data=str(args.data),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        patience=15,
        cos_lr=True,
        # Online geometric augmentation complements offline close-up/edge crops
        scale=0.6,
        translate=0.25,
        degrees=25.0,
        fliplr=0.5,
        mosaic=0.8,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    print(f"\nBest checkpoint: {best_pt}")

    if not args.skip_export and best_pt.exists():
        best_model = YOLO(str(best_pt))
        onnx_path = best_model.export(format="onnx", imgsz=args.imgsz, simplify=True)
        print(f"Exported ONNX: {onnx_path}")
        try:
            ncnn_path = best_model.export(format="ncnn", imgsz=args.imgsz)
            print(f"Exported NCNN (for Pi 5 ARM64): {ncnn_path}")
        except Exception as exc:
            print(f"NCNN export skipped ({exc}); export on Pi 5 or install ncnn.")

    print(
        "\nNext — benchmark against MediaPipe baseline:\n"
        f"  .venv/bin/python -m benchmarks.crop_benchmark "
        f"--yolo-pose-model {best_pt} --pose-imgsz {args.imgsz}"
    )


if __name__ == "__main__":
    main()
