import argparse
import base64
import contextlib
import io
import json
import os
import sys
import traceback
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None


def clamp01(val: float) -> float:
    if val != val:
        return 0.0
    return float(max(0.0, min(1.0, val)))


def resolve_device(requested: str = "auto") -> Tuple[Any, str]:
    pref = (requested or "").strip().lower()
    if not pref or pref == "auto":
        pref = (os.environ.get("VISION_DEVICE") or "auto").strip().lower()

    mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
    mps_ok = mps_backend is not None and mps_backend.is_available()
    cuda_ok = torch.cuda.is_available()

    if pref == "cpu":
        return "cpu", "cpu"

    if pref in ("gpu", "cuda"):
        if cuda_ok:
            return 0, "cuda"
        if pref == "gpu" and mps_ok:
            return "mps", "mps"
        raise RuntimeError(
            "GPU inference requested, but CUDA/MPS is not available on this runtime."
        )

    if pref == "mps":
        if mps_ok:
            return "mps", "mps"
        raise RuntimeError("Apple MPS inference requested, but MPS is not available.")

    if cuda_ok:
        return 0, "cuda"
    if mps_ok:
        return "mps", "mps"
    return "cpu", "cpu"


def decode_image_b64(b64_data: str) -> Any:
    raw = base64.b64decode(b64_data)
    if cv2 is not None:
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None:
            return img
    with Image.open(io.BytesIO(raw)) as pil:
        return pil.convert("RGB")


def run_predict(
    model: Any,
    source: Any,
    conf: float,
    device: Any,
    device_label: str,
    imgsz: int = 640,
) -> List[Dict[str, Any]]:
    use_half = device_label == "cuda"
    with contextlib.redirect_stdout(sys.stderr):
        results = model.predict(
            source=source,
            conf=conf,
            imgsz=imgsz,
            half=use_half,
            device=device,
            verbose=False,
        )

    detections: List[Dict[str, Any]] = []
    if results:
        r = results[0]
        names = r.names or {}
        boxes = r.boxes
        masks = getattr(r, "masks", None)
        xyn_list = masks.xyn if masks is not None else None

        if boxes is not None and len(boxes) > 0:
            xyxyn = boxes.xyxyn.cpu().tolist()
            confs = boxes.conf.cpu().tolist()
            clss = boxes.cls.cpu().tolist()

            for idx in range(len(xyxyn)):
                x1, y1, x2, y2 = xyxyn[idx]
                nx = clamp01(float(x1))
                ny = clamp01(float(y1))
                nw = max(0.008, min(1.0 - nx, float(x2) - nx))
                nh = max(0.008, min(1.0 - ny, float(y2) - ny))
                cls_id = int(clss[idx])
                cls_name = str(names.get(cls_id, f"class_{cls_id}"))
                score = round(float(confs[idx]), 3)

                if xyn_list is not None and idx < len(xyn_list) and len(xyn_list[idx]) >= 3:
                    poly = xyn_list[idx]
                    if len(poly) > 32:
                        step = max(1, len(poly) // 32)
                        poly = poly[::step]
                    points = [
                        {
                            "x": round(clamp01(float(pt[0])), 4),
                            "y": round(clamp01(float(pt[1])), 4),
                        }
                        for pt in poly
                    ]
                else:
                    points = [
                        {"x": round(nx, 4), "y": round(ny, 4)},
                        {"x": round(clamp01(nx + nw), 4), "y": round(ny, 4)},
                        {"x": round(clamp01(nx + nw), 4), "y": round(clamp01(ny + nh), 4)},
                        {"x": round(nx, 4), "y": round(clamp01(ny + nh), 4)},
                    ]

                detections.append(
                    {
                        "classId": cls_id,
                        "className": cls_name,
                        "x": round(nx, 4),
                        "y": round(ny, 4),
                        "w": round(nw, 4),
                        "h": round(nh, 4),
                        "points": points,
                        "confidence": score,
                    }
                )
    return detections


def run_daemon() -> None:
    from ultralytics import YOLO  # type: ignore

    model_cache: Dict[str, Any] = {}
    warmed_keys: set[str] = set()
    print(json.dumps({"ready": True}), flush=True)

    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        req_id = None
        try:
            cmd = json.loads(raw)
            req_id = cmd.get("reqId")
            action = cmd.get("cmd") or "infer"

            if action == "shutdown":
                print(json.dumps({"reqId": req_id, "ok": True}), flush=True)
                break

            weights = str(cmd.get("weights") or "")
            image_path = str(cmd.get("image") or "")
            image_b64 = str(cmd.get("image_b64") or "")
            conf = float(cmd.get("conf") or 0.25)
            requested_device = str(cmd.get("device") or "auto")
            raw_imgsz = int(cmd.get("imgsz") or 640)
            imgsz = max(256, min(1280, raw_imgsz))

            if not weights or (not image_path and not image_b64):
                raise ValueError("Missing weights or image payload")

            device_arg, device_label = resolve_device(requested_device)

            if weights not in model_cache:
                if len(model_cache) >= 2:
                    oldest_key = next(iter(model_cache))
                    del model_cache[oldest_key]
                with contextlib.redirect_stdout(sys.stderr):
                    model_cache[weights] = YOLO(weights)

            warm_key = f"{weights}:{device_label}:{imgsz}"
            if warm_key not in warmed_keys:
                warmed_keys.add(warm_key)
                try:
                    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
                    with contextlib.redirect_stdout(sys.stderr):
                        model_cache[weights].predict(
                            source=dummy,
                            imgsz=imgsz,
                            half=(device_label == "cuda"),
                            device=device_arg,
                            verbose=False,
                        )
                except Exception:
                    pass

            source = decode_image_b64(image_b64) if image_b64 else image_path
            detections = run_predict(
                model_cache[weights],
                source,
                conf,
                device_arg,
                device_label,
                imgsz=imgsz,
            )
            resp: Dict[str, Any] = {
                "ok": True,
                "device": device_label,
                "detections": detections,
            }
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            resp = {"ok": False, "error": str(exc)}

        if req_id is not None:
            resp["reqId"] = req_id
        print(json.dumps(resp), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--daemon", action="store_true")
    parser.add_argument("--weights")
    parser.add_argument("--image")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    if args.daemon:
        run_daemon()
        return

    if not args.weights or not args.image:
        parser.error("--weights and --image are required unless --daemon is set")

    from ultralytics import YOLO  # type: ignore

    device_arg, device_label = resolve_device(args.device)
    with contextlib.redirect_stdout(sys.stderr):
        model = YOLO(args.weights)
    detections = run_predict(
        model, args.image, args.conf, device_arg, device_label, imgsz=args.imgsz
    )
    print(json.dumps({"ok": True, "device": device_label, "detections": detections}))


if __name__ == "__main__":
    main()
