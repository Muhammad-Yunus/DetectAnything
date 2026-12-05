import argparse
import contextlib
import csv
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch

# Preserve original stdout so contextlib.redirect_stdout(sys.stderr)
# during Ultralytics model.train() never swallows our JSON event stream.
REAL_STDOUT = sys.stdout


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
    REAL_STDOUT.write(json.dumps(payload) + "\n")
    REAL_STDOUT.flush()


def safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        if f != f or f == float("inf") or f == float("-inf"):
            return default
        return round(f, 4)
    except Exception:
        return default


def pick_metric(metrics: Dict[str, Any], keys: List[str]) -> float:
    for key in keys:
        if key in metrics and metrics[key] is not None and str(metrics[key]).strip() != "":
            return safe_float(metrics[key])
    return 0.0


def extract_epoch_metrics(metrics: Dict[str, Any], is_seg: bool) -> tuple[float, float, float]:
    if is_seg:
        map_keys = ["metrics/mAP50(M)", "metrics/mAP50(B)", "metrics/mAP50"]
        prec_keys = ["metrics/precision(M)", "metrics/precision(B)", "metrics/precision"]
        rec_keys = ["metrics/recall(M)", "metrics/recall(B)", "metrics/recall"]
    else:
        map_keys = ["metrics/mAP50(B)", "metrics/mAP50(M)", "metrics/mAP50"]
        prec_keys = ["metrics/precision(B)", "metrics/precision(M)", "metrics/precision"]
        rec_keys = ["metrics/recall(B)", "metrics/recall(M)", "metrics/recall"]
    return (
        pick_metric(metrics, map_keys),
        pick_metric(metrics, prec_keys),
        pick_metric(metrics, rec_keys),
    )


def parse_results_csv(csv_path: Path, is_seg: bool) -> List[Dict[str, Any]]:
    if not csv_path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    try:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for idx, raw_row in enumerate(reader, start=1):
                clean_row = {
                    (k or "").strip(): (v or "").strip()
                    for k, v in raw_row.items()
                    if k is not None
                }
                ep_val = int(safe_float(clean_row.get("epoch"), float(idx)))
                if ep_val <= 0:
                    ep_val = idx

                map50, precision, recall = extract_epoch_metrics(clean_row, is_seg)
                box_loss = pick_metric(clean_row, ["train/box_loss", "val/box_loss"])
                cls_loss = pick_metric(clean_row, ["train/cls_loss", "val/cls_loss"])
                obj_loss = pick_metric(
                    clean_row,
                    ["train/seg_loss", "train/dfl_loss", "val/seg_loss", "val/dfl_loss"]
                    if is_seg
                    else ["train/dfl_loss", "val/dfl_loss", "train/obj_loss"],
                )
                rows.append(
                    {
                        "epoch": ep_val,
                        "map50": map50,
                        "precision": precision,
                        "recall": recall,
                        "boxLoss": box_loss,
                        "classLoss": cls_loss,
                        "objectLoss": obj_loss,
                    }
                )
    except Exception as exc:
        sys.stderr.write(f"[train_yolo_worker] results.csv parse warning: {exc}\n")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--project", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--mosaic", type=float, default=1.0)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=0)
    args = parser.parse_args()

    from ultralytics import YOLO  # type: ignore

    is_seg = args.task == "instance-segmentation"
    weights_name = resolve_yolo_weights(args.model, args.task)
    device, auto_batch, use_amp = pick_device_and_batch()
    batch = max(1, int(args.batch)) if int(args.batch) > 0 else auto_batch
    imgsz = max(256, min(1280, int(args.imgsz)))
    imgsz = ((imgsz + 16) // 32) * 32
    workers = 0 if platform.system() == "Windows" else 2

    emit(
        {
            "event": "start",
            "weightsName": weights_name,
            "device": str(device),
            "batch": batch,
            "imgsz": imgsz,
            "amp": use_amp,
        }
    )

    with contextlib.redirect_stdout(sys.stderr):
        model = YOLO(weights_name)

    def on_fit_epoch_end(trainer: Any) -> None:
        epoch_num = int(getattr(trainer, "epoch", 0)) + 1
        metrics = getattr(trainer, "metrics", None) or {}
        if not metrics and getattr(trainer, "validator", None) is not None:
            metrics = getattr(getattr(trainer.validator, "metrics", None), "results_dict", None) or {}

        map50, precision, recall = extract_epoch_metrics(metrics, is_seg)

        box_loss = 0.0
        cls_loss = 0.0
        obj_loss = 0.0
        loss_items = getattr(trainer, "tloss", None)
        if loss_items is not None:
            try:
                if hasattr(trainer, "label_loss_items"):
                    labeled = trainer.label_loss_items(loss_items, prefix="train") or {}
                    box_loss = pick_metric(labeled, ["train/box_loss"])
                    cls_loss = pick_metric(labeled, ["train/cls_loss"])
                    obj_loss = pick_metric(
                        labeled,
                        ["train/seg_loss", "train/dfl_loss"]
                        if is_seg
                        else ["train/dfl_loss", "train/obj_loss"],
                    )
                else:
                    vals = loss_items.tolist() if hasattr(loss_items, "tolist") else list(loss_items)
                    if len(vals) >= 4:
                        # Segmentation: [box, seg, cls, dfl]
                        box_loss = safe_float(vals[0])
                        obj_loss = safe_float(vals[1])
                        cls_loss = safe_float(vals[2])
                    elif len(vals) == 3:
                        # Detection: [box, cls, dfl]
                        box_loss = safe_float(vals[0])
                        cls_loss = safe_float(vals[1])
                        obj_loss = safe_float(vals[2])
                    elif len(vals) >= 1:
                        box_loss = safe_float(vals[0])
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
            imgsz=imgsz,
            batch=batch,
            device=device,
            amp=use_amp,
            workers=workers,
            mosaic=max(0.0, min(1.0, float(args.mosaic))),
            project=args.project,
            name=args.name,
            exist_ok=True,
            verbose=False,
            plots=False,
        )

    exp_dir = Path(args.project) / args.name
    csv_epochs = parse_results_csv(exp_dir / "results.csv", is_seg)
    if csv_epochs:
        emit(
            {
                "event": "epochs_summary",
                "epochs": csv_epochs,
            }
        )

    weights_dir = exp_dir / "weights"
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
