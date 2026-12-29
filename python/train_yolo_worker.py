import argparse
import contextlib
import csv
import json
import os
import platform
import signal
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch

# Preserve original stdout so contextlib.redirect_stdout(sys.stderr)
# during Ultralytics model.train() never swallows our JSON event stream.
REAL_STDOUT = sys.stdout

_STOP_REQUESTED = False
_ACTIVE_TRAINER: Any = None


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


def emit_log(message: str, level: str = "info") -> None:
    emit({"event": "log", "level": level, "message": message})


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


def prepare_resume_checkpoint(
    resume_path: Path,
    data_yaml: str,
    project_dir: str,
    run_name: str,
    total_epochs: int,
    device: Any,
    batch: int,
    imgsz: int,
) -> tuple[bool, Path, int]:
    """
    Patch Ultralytics last.pt train_args so resume=True works even after a server restart
    moved the dataset to a new temp directory.
    Returns (can_exact_resume, path_to_load, completed_epochs_in_ckpt).
    """
    try:
        ckpt = torch.load(str(resume_path), map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict):
            return False, resume_path, 0

        raw_epoch = ckpt.get("epoch", -1)
        saved_epoch = int(raw_epoch) + 1 if raw_epoch is not None and int(raw_epoch) >= 0 else 0
        train_args = ckpt.get("train_args")
        if not isinstance(train_args, dict) or raw_epoch is None or int(raw_epoch) < 0:
            return False, resume_path, saved_epoch

        if saved_epoch >= total_epochs:
            return False, resume_path, saved_epoch

        patched_args = dict(train_args)
        patched_args["data"] = str(data_yaml)
        patched_args["project"] = str(project_dir)
        patched_args["name"] = str(run_name)
        patched_args["epochs"] = int(total_epochs)
        patched_args["device"] = device
        patched_args["batch"] = int(batch)
        patched_args["imgsz"] = int(imgsz)
        patched_args["exist_ok"] = True
        patched_args["plots"] = False
        patched_args["verbose"] = False
        patched_args["save_dir"] = str(Path(project_dir) / run_name)
        ckpt["train_args"] = patched_args

        patched_path = Path(project_dir) / run_name / "weights" / "resume_ready.pt"
        patched_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(ckpt, str(patched_path))
        return True, patched_path, saved_epoch
    except Exception as exc:
        emit_log(f"Resume checkpoint inspection warning: {exc}", "warn")
        return False, resume_path, 0


def _handle_stop_signal(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    emit_log(f"Signal {signum} received — stopping training safely after saving state...", "warn")
    trainer = _ACTIVE_TRAINER
    if trainer is not None:
        try:
            setattr(trainer, "stop", True)
        except Exception:
            pass


def main() -> None:
    global _ACTIVE_TRAINER

    signal.signal(signal.SIGTERM, _handle_stop_signal)
    signal.signal(signal.SIGINT, _handle_stop_signal)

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
    parser.add_argument("--resume-weights", default="")
    parser.add_argument("--start-epoch", type=int, default=0)
    parser.add_argument("--checkpoint-interval", type=int, default=1)
    args = parser.parse_args()

    from ultralytics import YOLO  # type: ignore

    is_seg = args.task == "instance-segmentation"
    weights_name = resolve_yolo_weights(args.model, args.task)
    device, auto_batch, use_amp = pick_device_and_batch()
    batch = max(1, int(args.batch)) if int(args.batch) > 0 else auto_batch
    imgsz = max(256, min(1280, int(args.imgsz)))
    imgsz = ((imgsz + 16) // 32) * 32
    workers = 0 if platform.system() == "Windows" else 2

    exp_dir = Path(args.project) / args.name
    weights_dir = exp_dir / "weights"
    best_path = weights_dir / "best.pt"
    last_path = weights_dir / "last.pt"

    resume_mode = "fresh"
    resume_epoch_offset = 0
    exact_resume_path: Path | None = None

    resume_arg = (args.resume_weights or "").strip()
    if resume_arg:
        candidate = Path(resume_arg)
        if candidate.exists() and candidate.is_file():
            can_exact, prepared_path, ckpt_epoch = prepare_resume_checkpoint(
                resume_path=candidate,
                data_yaml=args.data,
                project_dir=args.project,
                run_name=args.name,
                total_epochs=args.epochs,
                device=device,
                batch=batch,
                imgsz=imgsz,
            )
            if can_exact:
                resume_mode = "exact"
                exact_resume_path = prepared_path
                resume_epoch_offset = 0
                emit_log(
                    f"Exact Ultralytics resume prepared from epoch {ckpt_epoch}/{args.epochs} ({candidate.name})."
                )
            else:
                resume_mode = "finetune"
                exact_resume_path = candidate
                resume_epoch_offset = max(int(args.start_epoch or 0), ckpt_epoch)
                emit_log(
                    f"Checkpoint loaded for continuation fine-tuning from epoch {resume_epoch_offset}/{args.epochs} ({candidate.name}).",
                    "warn",
                )
        else:
            emit_log(
                f"Resume checkpoint not found at {resume_arg}; starting fresh from epoch 1.",
                "warn",
            )

    emit(
        {
            "event": "start",
            "weightsName": str(exact_resume_path) if exact_resume_path else weights_name,
            "device": str(device),
            "batch": batch,
            "imgsz": imgsz,
            "amp": use_amp,
            "resumeMode": resume_mode,
        }
    )

    def emit_checkpoint(epoch_num: int) -> None:
        if last_path.exists() or best_path.exists():
            emit(
                {
                    "event": "checkpoint",
                    "epoch": epoch_num,
                    "lastWeightsPath": str(last_path) if last_path.exists() else "",
                    "bestWeightsPath": str(best_path) if best_path.exists() else "",
                }
            )

    def on_fit_epoch_end(trainer: Any) -> None:
        global _ACTIVE_TRAINER
        _ACTIVE_TRAINER = trainer

        raw_ep = int(getattr(trainer, "epoch", 0)) + 1
        epoch_num = raw_ep + resume_epoch_offset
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

        emit_log(
            f"Epoch {epoch_num}/{args.epochs} — mAP@50: {map50:.4f} | P: {precision:.4f} | R: {recall:.4f} | box: {box_loss:.4f} | cls: {cls_loss:.4f}"
        )

        interval = max(1, int(args.checkpoint_interval))
        if epoch_num == 1 or epoch_num % interval == 0 or epoch_num >= args.epochs or _STOP_REQUESTED:
            emit_checkpoint(epoch_num)

        if _STOP_REQUESTED:
            try:
                setattr(trainer, "stop", True)
            except Exception:
                pass

    def on_train_start(trainer: Any) -> None:
        global _ACTIVE_TRAINER
        _ACTIVE_TRAINER = trainer
        if _STOP_REQUESTED:
            try:
                setattr(trainer, "stop", True)
            except Exception:
                pass

    with contextlib.redirect_stdout(sys.stderr):
        if resume_mode == "exact" and exact_resume_path is not None:
            try:
                model = YOLO(str(exact_resume_path))
                model.add_callback("on_train_start", on_train_start)
                model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
                model.train(resume=True)
            except Exception as resume_exc:
                emit_log(
                    f"Exact resume failed ({resume_exc}); falling back to fine-tune from checkpoint weights.",
                    "warn",
                )
                resume_mode = "finetune"
                remaining = max(1, int(args.epochs) - max(int(args.start_epoch or 0), 0))
                resume_epoch_offset = max(int(args.start_epoch or 0), 0)
                model = YOLO(str(resume_arg))
                model.add_callback("on_train_start", on_train_start)
                model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
                model.train(
                    data=args.data,
                    epochs=remaining,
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
        elif resume_mode == "finetune" and exact_resume_path is not None:
            remaining = max(1, int(args.epochs) - resume_epoch_offset)
            model = YOLO(str(exact_resume_path))
            model.add_callback("on_train_start", on_train_start)
            model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
            model.train(
                data=args.data,
                epochs=remaining,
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
        else:
            model = YOLO(weights_name)
            model.add_callback("on_train_start", on_train_start)
            model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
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

    csv_epochs = parse_results_csv(exp_dir / "results.csv", is_seg)
    if csv_epochs:
        if resume_epoch_offset > 0:
            for row in csv_epochs:
                row["epoch"] = int(row["epoch"]) + resume_epoch_offset
        emit(
            {
                "event": "epochs_summary",
                "epochs": csv_epochs,
            }
        )

    final_weights = best_path if best_path.exists() else last_path
    emit_checkpoint(args.epochs if not _STOP_REQUESTED else -1)

    if _STOP_REQUESTED:
        emit(
            {
                "event": "terminated",
                "bestWeightsPath": str(final_weights) if final_weights.exists() else "",
                "lastWeightsPath": str(last_path) if last_path.exists() else "",
                "device": str(device),
            }
        )
        return

    emit(
        {
            "event": "done",
            "bestWeightsPath": str(final_weights) if final_weights.exists() else "",
            "lastWeightsPath": str(last_path) if last_path.exists() else "",
            "device": str(device),
        }
    )


if __name__ == "__main__":
    main()
