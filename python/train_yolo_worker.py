import argparse
import contextlib
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any, Dict

import torch


def resolve_yolo_weights(target_model: str, task_type: str) -> str:
    m = target_model.strip().lower()
    is_seg = task_type == "instance-segmentation"

    if m.startswith("yolov11") or m.startswith("yolo11"):
        size = "m" if "m" in m else ("s" if "s" in m else "n")
        return f"yolo11{size}-seg.pt" if is_seg else f"yolo11{size}.pt"

    if m.startswith("yolov8"):
        size = "s" if "s" in m else "n"
        return f"yolov8{size}-seg.pt" if is_seg else f"yolov8{size}.pt"

    if m.startswith("yolov5"):
        return "yolo11n-seg.pt" if is_seg else "yolov5su.pt"

    if "nas" in m:
        return "yolo11s-seg.pt" if is_seg else "yolo11s.pt"

    return "yolo11n-seg.pt" if is_seg else "yolo11n.pt"


def pick_device_and_batch() -> tuple[Any, int, bool]:
    forced = (os.environ.get("VISION_DEVICE") or "").strip().lower()
    if forced == "cpu":
        return "cpu", 4, False
    if torch.cuda.is_available() and forced != "mps":
        props = torch.cuda.get_device_properties(0)
        vram_gb = float(props.total_memory) / (1024 ** 3)
        if vram_gb >= 20:
            batch = 16
        elif vram_gb >= 10:
            batch = 12
        elif vram_gb >= 6:
            batch = 8
        else:
            batch = 4
        return 0, batch, True

    mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return "mps", 8, False

    return "cpu", 4, False


def emit(payload: Dict[str, Any]) -> None:
    print(json.dumps(payload), flush=True)


def safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        if f != f or f == float("inf") or f == float("-inf"):
            return default
        return round(f, 4)
    except Exception:
        return default


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--project", required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()

    from ultralytics import YOLO  # type: ignore

    weights_name = resolve_yolo_weights(args.model, args.task)
    device, batch, use_amp = pick_device_and_batch()
    workers = 0 if platform.system() == "Windows" else 2

    emit(
        {
            "event": "start",
            "weightsName": weights_name,
            "device": str(device),
            "batch": batch,
            "amp": use_amp,
        }
    )

    with contextlib.redirect_stdout(sys.stderr):
        model = YOLO(weights_name)

    def on_fit_epoch_end(trainer: Any) -> None:
        epoch_num = int(getattr(trainer, "epoch", 0)) + 1
        metrics = getattr(trainer, "metrics", None) or {}
        loss_items = getattr(trainer, "tloss", None)

        # Ultralytics exposes both B (box) and M (mask) keys depending on task
        map50 = safe_float(
            metrics.get("metrics/mAP50(B)")
            or metrics.get("metrics/mAP50(M)")
            or metrics.get("metrics/mAP50")
            or 0.0
        )
        precision = safe_float(
            metrics.get("metrics/precision(B)")
            or metrics.get("metrics/precision(M)")
            or metrics.get("metrics/precision")
            or 0.0
        )
        recall = safe_float(
            metrics.get("metrics/recall(B)")
            or metrics.get("metrics/recall(M)")
            or metrics.get("metrics/recall")
            or 0.0
        )

        box_loss = 0.0
        cls_loss = 0.0
        obj_loss = 0.0
        if loss_items is not None:
            try:
                vals = loss_items.tolist() if hasattr(loss_items, "tolist") else list(loss_items)
                if len(vals) >= 1:
                    box_loss = safe_float(vals[0])
                if len(vals) >= 2:
                    cls_loss = safe_float(vals[-1] if len(vals) == 3 else vals[1])
                if len(vals) >= 3:
                    obj_loss = safe_float(vals[1] if len(vals) == 3 else vals[-1])
            except Exception:
                pass

        emit(
            {
                "event": "epoch",
                "epoch": epoch_num,
                "map50": map50,
                "precision": precision,
                "recall": recall,
                "boxLoss": box_loss,
                "classLoss": cls_loss,
                "objectLoss": obj_loss,
            }
        )

    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

    with contextlib.redirect_stdout(sys.stderr):
        model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=640,
            batch=batch,
            device=device,
            amp=use_amp,
            workers=workers,
            project=args.project,
            name=args.name,
            exist_ok=True,
            verbose=False,
            plots=False,
        )

    weights_dir = Path(args.project) / args.name / "weights"
    best_path = weights_dir / "best.pt"
    last_path = weights_dir / "last.pt"
    final_weights = best_path if best_path.exists() else last_path

    emit(
        {
            "event": "done",
            "bestWeightsPath": str(final_weights) if final_weights.exists() else "",
            "device": str(device),
        }
    )


if __name__ == "__main__":
    main()
