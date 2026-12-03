import argparse
import contextlib
import json
import os
import sys
from typing import Any, Dict, List

import torch


def clamp01(val: float) -> float:
    if val != val:
        return 0.0
    return float(max(0.0, min(1.0, val)))


def resolve_device() -> Any:
    forced = (os.environ.get("VISION_DEVICE") or "").strip().lower()
    if forced == "cpu":
        return "cpu"
    if torch.cuda.is_available() and forced != "mps":
        return 0
    mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    from ultralytics import YOLO  # type: ignore

    device = resolve_device()
    with contextlib.redirect_stdout(sys.stderr):
        model = YOLO(args.weights)
        results = model.predict(
            source=args.image,
            conf=args.conf,
            imgsz=640,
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
                conf = round(float(confs[idx]), 3)

                if xyn_list is not None and idx < len(xyn_list) and len(xyn_list[idx]) >= 3:
                    poly = xyn_list[idx]
                    if len(poly) > 48:
                        step = max(1, len(poly) // 48)
                        poly = poly[::step]
                    points = [
                        {"x": round(clamp01(float(pt[0])), 5), "y": round(clamp01(float(pt[1])), 5)}
                        for pt in poly
                    ]
                else:
                    points = [
                        {"x": round(nx, 5), "y": round(ny, 5)},
                        {"x": round(clamp01(nx + nw), 5), "y": round(ny, 5)},
                        {"x": round(clamp01(nx + nw), 5), "y": round(clamp01(ny + nh), 5)},
                        {"x": round(nx, 5), "y": round(clamp01(ny + nh), 5)},
                    ]

                detections.append(
                    {
                        "classId": cls_id,
                        "className": cls_name,
                        "x": round(nx, 5),
                        "y": round(ny, 5),
                        "w": round(nw, 5),
                        "h": round(nh, 5),
                        "points": points,
                        "confidence": conf,
                    }
                )

    print(json.dumps({"ok": True, "device": str(device), "detections": detections}))


if __name__ == "__main__":
    main()
