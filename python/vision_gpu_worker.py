import argparse
import contextlib
import importlib.util
import inspect
import json
import os
import sys
import traceback
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageOps

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None


def clamp01(val: float) -> float:
    if not np.isfinite(val):
        return 0.0
    return float(max(0.0, min(1.0, val)))


def resolve_device() -> str:
    forced = (os.environ.get("VISION_DEVICE") or "").strip().lower()
    if forced == "cuda" and torch.cuda.is_available():
        return "cuda"
    if forced == "mps":
        mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return "mps"
    if forced == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return "mps"
    return "cpu"


def get_vram_gb(device: str) -> Optional[float]:
    if device == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        return round(float(props.total_memory) / (1024 ** 3), 2)
    return None


def pick_gd_model_id() -> str:
    return (os.environ.get("GDINO_MODEL") or "IDEA-Research/grounding-dino-base").strip()


def pick_sam_model_id(device: str) -> str:
    override = (os.environ.get("SAM_MODEL") or "").strip()
    if override and override.lower() != "auto":
        return override
    if device == "mps":
        return "sam2.1_l.pt"
    vram = get_vram_gb(device)
    if vram is not None and vram >= 4.0:
        return "sam2.1_l.pt"
    return "sam2.1_b.pt"


def get_hf_token() -> Optional[str]:
    from pathlib import Path

    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or "").strip()
    if tok:
        return tok
    for tok_file in [
        Path.home() / ".cache" / "huggingface" / "token",
        Path.home() / ".huggingface" / "token",
    ]:
        try:
            if tok_file.exists():
                val = tok_file.read_text(encoding="utf-8").strip()
                if val:
                    return val
        except Exception:
            pass
    return None


def is_sam3_id(model_id: str) -> bool:
    return "sam3" in (model_id or "").lower()


def resolve_sam3_pt_path(sam_id: str) -> str:
    from pathlib import Path

    cand_name = os.path.basename(sam_id)
    local_candidates = [
        Path(sam_id),
        Path.cwd() / ".model-cache" / "sam3" / cand_name,
        Path.home() / ".config" / "Ultralytics" / cand_name,
        Path.home() / ".cache" / "ultralytics" / cand_name,
    ]
    for p in local_candidates:
        if p.exists():
            return str(p)

    repo_id = "facebook/sam3.1" if "3.1" in cand_name else "facebook/sam3"
    hf_token = get_hf_token()

    # Download gated SAM 3 weights via huggingface_hub using HF_TOKEN
    try:
        from huggingface_hub import hf_hub_download  # type: ignore

        target_dir = Path.cwd() / ".model-cache" / "sam3"
        target_dir.mkdir(parents=True, exist_ok=True)
        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=cand_name,
            local_dir=str(target_dir),
            token=hf_token,
        )
        return str(downloaded)
    except Exception as exc:
        msg = " ".join(str(exc).split())
        if "401" in msg or "403" in msg or "gated" in msg.lower() or "unauthorized" in msg.lower():
            if not hf_token:
                raise RuntimeError(
                    f"HF_TOKEN is missing for gated {repo_id}/{cand_name}. "
                    f"1) Click 'Agree and access repository' at https://huggingface.co/{repo_id} , "
                    f"2) Create a Read token at https://huggingface.co/settings/tokens and paste it into HF_TOKEN in Vision Runtime & Models, "
                    f"3) Click Save & Apply (or choose sam2.1_l.pt which needs no token)."
                ) from exc
            raise RuntimeError(
                f"Hugging Face rejected HF_TOKEN for https://huggingface.co/{repo_id} ({cand_name}). "
                f"Ensure this exact repo (https://huggingface.co/{repo_id}) has been approved on your Hugging Face account and the token has Read access."
            ) from exc
        raise


def match_label_to_class_index(raw_label: str, classes: List[Dict[str, str]]) -> int:
    label = (raw_label or "").lower().strip().rstrip(".")
    if not label or not classes:
        return 0

    label_tokens = {t.strip() for t in label.split() if len(t.strip()) > 1}
    best_idx = 0
    best_score = -1

    for i, cls in enumerate(classes):
        prompt_norm = (cls.get("prompt") or cls.get("name") or "").lower().strip().rstrip(".")
        name_norm = (cls.get("name") or "").lower().strip().replace("_", " ").replace("-", " ")
        if label == prompt_norm or label == name_norm:
            return i

        score = 0
        if prompt_norm and (prompt_norm in label or label in prompt_norm):
            score += 10
        if name_norm and (name_norm in label or label in name_norm):
            score += 8

        cand_tokens = f"{prompt_norm} {name_norm}".split()
        for tok in cand_tokens:
            if len(tok) > 1 and tok in label_tokens:
                score += 3

        if score > best_score:
            best_score = score
            best_idx = i

    return best_idx


def box_area(b: Dict[str, Any]) -> float:
    return max(1.0, (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]))


def box_iou(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    ix1 = max(a["x1"], b["x1"])
    iy1 = max(a["y1"], b["y1"])
    ix2 = min(a["x2"], b["x2"])
    iy2 = min(a["y2"], b["y2"])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    return inter / (box_area(a) + box_area(b) - inter)


def box_containment(inner: Dict[str, Any], outer: Dict[str, Any]) -> float:
    ix1 = max(inner["x1"], outer["x1"])
    iy1 = max(inner["y1"], outer["y1"])
    ix2 = min(inner["x2"], outer["x2"])
    iy2 = min(inner["y2"], outer["y2"])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    return (iw * ih) / box_area(inner)


def filter_boxes(boxes: List[Dict[str, Any]], iou_thresh: float = 0.50) -> List[Dict[str, Any]]:
    # 1. Per-class NMS
    sorted_boxes = sorted(boxes, key=lambda b: b["confidence"], reverse=True)
    kept: List[Dict[str, Any]] = []
    for cand in sorted_boxes:
        if any(k["classId"] == cand["classId"] and box_iou(k, cand) > iou_thresh for k in kept):
            continue
        kept.append(cand)

    # 2. Suppress giant group-boxes enclosing >= 2 smaller boxes of the same class
    final_boxes: List[Dict[str, Any]] = []
    for idx, parent in enumerate(kept):
        p_area = box_area(parent)
        enclosed_children = []
        for jdx, child in enumerate(kept):
            if idx == jdx or child["classId"] != parent["classId"]:
                continue
            c_area = box_area(child)
            if p_area > c_area * 2.1 and box_containment(child, parent) >= 0.72:
                enclosed_children.append(child)
        if len(enclosed_children) >= 2:
            continue
        final_boxes.append(parent)

    return final_boxes[:40]


def clean_mask_and_contour(
    mask_bool: np.ndarray,
    img_w: int,
    img_h: int,
    box: Dict[str, Any],
) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    mask_u8 = (mask_bool > 0).astype(np.uint8)
    if mask_u8.shape[0] != img_h or mask_u8.shape[1] != img_w:
        if cv2 is not None:
            mask_u8 = cv2.resize(mask_u8, (img_w, img_h), interpolation=cv2.INTER_NEAREST)

    if cv2 is not None:
        kernel = np.ones((3, 3), np.uint8)
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel, iterations=1)
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel, iterations=1)

        # Keep the connected component with strongest overlap inside the Grounding DINO box
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
        if num_labels > 1:
            bx1 = max(0, int(np.floor(box["x1"])))
            by1 = max(0, int(np.floor(box["y1"])))
            bx2 = min(img_w, int(np.ceil(box["x2"])))
            by2 = min(img_h, int(np.ceil(box["y2"])))

            best_lbl = 1
            best_score = -1.0
            box_slice = labels[by1:by2, bx1:bx2]
            for lbl in range(1, num_labels):
                area = float(stats[lbl, cv2.CC_STAT_AREA])
                if area < 12:
                    continue
                overlap = float(np.count_nonzero(box_slice == lbl)) if box_slice.size else area
                score = overlap * 2.0 + area * 0.1
                if score > best_score:
                    best_score = score
                    best_lbl = lbl

            if best_score > 0:
                mask_u8 = (labels == best_lbl).astype(np.uint8)

        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) >= 16:
                peri = cv2.arcLength(largest, True)
                eps = max(1.2, 0.0055 * peri)
                approx = cv2.approxPolyDP(largest, eps, True)
                pts_arr = approx.reshape(-1, 2)
                if len(pts_arr) > 48:
                    idx = np.linspace(0, len(pts_arr) - 1, 48, dtype=int)
                    pts_arr = pts_arr[idx]
                if len(pts_arr) >= 3:
                    ys, xs = np.nonzero(mask_u8)
                    if len(xs) > 0 and len(ys) > 0:
                        min_x, max_x = int(xs.min()), int(xs.max())
                        min_y, max_y = int(ys.min()), int(ys.max())
                    else:
                        min_x, min_y = int(box["x1"]), int(box["y1"])
                        max_x, max_y = int(box["x2"]), int(box["y2"])

                    bx = clamp01(min_x / img_w)
                    by = clamp01(min_y / img_h)
                    bw = max(0.008, min(1.0 - bx, (max_x - min_x) / img_w))
                    bh = max(0.008, min(1.0 - by, (max_y - min_y) / img_h))
                    norm_pts = [
                        {"x": round(clamp01(float(px) / img_w), 5), "y": round(clamp01(float(py) / img_h), 5)}
                        for px, py in pts_arr
                    ]
                    return (
                        {"x": round(bx, 5), "y": round(by, 5), "w": round(bw, 5), "h": round(bh, 5)},
                        norm_pts,
                    )

    # Pure numpy fallback if cv2 missing or degenerate mask
    ys, xs = np.nonzero(mask_u8)
    if len(xs) < 16:
        nx = clamp01(box["x1"] / img_w)
        ny = clamp01(box["y1"] / img_h)
        nw = max(0.008, min(1.0 - nx, (box["x2"] - box["x1"]) / img_w))
        nh = max(0.008, min(1.0 - ny, (box["y2"] - box["y1"]) / img_h))
        return (
            {"x": round(nx, 5), "y": round(ny, 5), "w": round(nw, 5), "h": round(nh, 5)},
            [
                {"x": round(nx, 5), "y": round(ny, 5)},
                {"x": round(clamp01(nx + nw), 5), "y": round(ny, 5)},
                {"x": round(clamp01(nx + nw), 5), "y": round(clamp01(ny + nh), 5)},
                {"x": round(nx, 5), "y": round(clamp01(ny + nh), 5)},
            ],
        )

    min_x, max_x = int(xs.min()), int(xs.max())
    min_y, max_y = int(ys.min()), int(ys.max())
    bx = clamp01(min_x / img_w)
    by = clamp01(min_y / img_h)
    bw = max(0.008, min(1.0 - bx, (max_x - min_x) / img_w))
    bh = max(0.008, min(1.0 - by, (max_y - min_y) / img_h))
    return (
        {"x": round(bx, 5), "y": round(by, 5), "w": round(bw, 5), "h": round(bh, 5)},
        [
            {"x": round(bx, 5), "y": round(by, 5)},
            {"x": round(clamp01(bx + bw), 5), "y": round(by, 5)},
            {"x": round(clamp01(bx + bw), 5), "y": round(clamp01(by + bh), 5)},
            {"x": round(bx, 5), "y": round(clamp01(by + bh), 5)},
        ],
    )


class GpuVisionEngine:
    def __init__(self) -> None:
        self.device = resolve_device()
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.gd_model_id = pick_gd_model_id()
        self.sam_model_id = pick_sam_model_id(self.device)
        self.gd_processor: Any = None
        self.gd_model: Any = None
        self.sam_backend: Optional[str] = None
        self.sam_model: Any = None
        self.sam_processor: Any = None
        self.sam3_predictor_cls: Any = None
        self.sam3_pt_path: Optional[str] = None

    def ensure_gdino(self) -> None:
        if self.gd_model is not None and self.gd_processor is not None:
            return
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        hf_token = get_hf_token()
        with contextlib.redirect_stdout(sys.stderr):
            self.gd_processor = AutoProcessor.from_pretrained(self.gd_model_id, token=hf_token)
            self.gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(
                self.gd_model_id, token=hf_token
            )
            self.gd_model.to(self.device)
            if self.dtype == torch.float16:
                self.gd_model.half()
            self.gd_model.eval()

    def ensure_sam(self) -> None:
        if self.sam_model is not None or self.sam3_predictor_cls is not None:
            return

        hf_token = get_hf_token()
        with contextlib.redirect_stdout(sys.stderr):
            # 1. Hugging Face SAM 3 (Promptable Concept Segmentation: facebook/sam3)
            if "/" in self.sam_model_id and is_sam3_id(self.sam_model_id):
                try:
                    from transformers import Sam3Model, Sam3Processor  # type: ignore

                    self.sam_processor = Sam3Processor.from_pretrained(
                        self.sam_model_id, token=hf_token
                    )
                    load_kwargs: Dict[str, Any] = {"token": hf_token}
                    if self.dtype == torch.float16:
                        load_kwargs["torch_dtype"] = torch.float16
                    self.sam_model = Sam3Model.from_pretrained(
                        self.sam_model_id, **load_kwargs
                    ).to(self.device)
                    self.sam_model.eval()
                    self.sam_backend = "transformers-sam3-pcs"
                    return
                except ImportError as exc:
                    raise RuntimeError(
                        "Installed transformers package does not include Sam3Model yet. "
                        "Click 'Install GPU Python Deps (pip)' to upgrade transformers, or choose sam3.pt / sam2.1_l.pt."
                    ) from exc
                except Exception as exc:
                    msg = " ".join(str(exc).split())
                    if "401" in msg or "403" in msg or "gated" in msg.lower() or "unauthorized" in msg.lower():
                        if not hf_token:
                            raise RuntimeError(
                                f"HF_TOKEN is missing for gated https://huggingface.co/{self.sam_model_id}. "
                                f"Accept access at https://huggingface.co/{self.sam_model_id}, paste your Read token into HF_TOKEN in Vision Runtime & Models, or select sam2.1_l.pt."
                            ) from exc
                        raise RuntimeError(
                            f"Hugging Face rejected HF_TOKEN for https://huggingface.co/{self.sam_model_id}. "
                            f"Ensure you clicked 'Agree and access repository' on https://huggingface.co/{self.sam_model_id} and your token has Read access."
                        ) from exc
                    raise

            # 2. Ultralytics SAM 3 (.pt weight + SAM3SemanticPredictor or SAM box fallback)
            if is_sam3_id(self.sam_model_id) and self.sam_model_id.endswith(".pt"):
                resolved_pt = resolve_sam3_pt_path(self.sam_model_id)
                self.sam3_pt_path = resolved_pt
                if importlib.util.find_spec("ultralytics") is not None:
                    try:
                        from ultralytics.models.sam import SAM3SemanticPredictor  # type: ignore

                        sam_device: Any = 0 if self.device == "cuda" else self.device
                        overrides = dict(
                            conf=0.25,
                            task="segment",
                            mode="predict",
                            model=resolved_pt,
                            half=(self.device == "cuda"),
                            device=sam_device,
                            verbose=False,
                        )
                        self.sam_model = SAM3SemanticPredictor(overrides=overrides)
                        self.sam_backend = "ultralytics-sam3-pcs"
                        return
                    except Exception as exc:
                        print(f"[VisionGPU] SAM3SemanticPredictor init warning, trying SAM(): {exc}", file=sys.stderr)
                        from ultralytics import SAM  # type: ignore

                        self.sam_model = SAM(resolved_pt)
                        self.sam_backend = "ultralytics-sam"
                        return

            # 3. Ultralytics SAM 2.1 / SAM 1 when installed
            if importlib.util.find_spec("ultralytics") is not None and (
                self.sam_model_id.endswith(".pt") or "/" not in self.sam_model_id
            ):
                try:
                    from ultralytics import SAM  # type: ignore

                    self.sam_model = SAM(self.sam_model_id)
                    self.sam_backend = "ultralytics-sam"
                    return
                except Exception as exc:
                    print(f"[VisionGPU] Ultralytics SAM fallback warning: {exc}", file=sys.stderr)

            # 4. Fallback to HuggingFace SamModel (ViT-Large / ViT-Base)
            from transformers import SamModel, SamProcessor

            hf_sam_id = (
                self.sam_model_id
                if "/" in self.sam_model_id
                else (os.environ.get("HF_SAM_MODEL") or "facebook/sam-vit-large")
            )
            self.sam_processor = SamProcessor.from_pretrained(hf_sam_id, token=hf_token)
            self.sam_model = SamModel.from_pretrained(hf_sam_id, token=hf_token).to(self.device)
            if self.dtype == torch.float16:
                self.sam_model.half()
            self.sam_model.eval()
            self.sam_model_id = hf_sam_id
            self.sam_backend = "transformers-sam"

    def detect_boxes(
        self,
        pil_img: Image.Image,
        classes: List[Dict[str, str]],
        threshold: float = 0.28,
    ) -> List[Dict[str, Any]]:
        self.ensure_gdino()
        img_w, img_h = pil_img.size
        phrases = [
            (c.get("prompt") or c.get("name") or "object").strip().rstrip(".").lower()
            for c in classes
        ]
        caption = " ".join(f"{p}." for p in phrases if p)

        inputs = self.gd_processor(images=pil_img, text=caption, return_tensors="pt")
        moved_inputs = {}
        for k, v in inputs.items():
            if torch.is_tensor(v):
                if v.is_floating_point() and self.dtype == torch.float16:
                    moved_inputs[k] = v.to(device=self.device, dtype=torch.float16)
                else:
                    moved_inputs[k] = v.to(device=self.device)
            else:
                moved_inputs[k] = v

        with torch.inference_mode():
            outputs = self.gd_model(**moved_inputs)

        post_fn = self.gd_processor.post_process_grounded_object_detection
        sig = inspect.signature(post_fn)
        post_kwargs: Dict[str, Any] = {
            "text_threshold": max(0.18, min(0.35, threshold * 0.8)),
            "target_sizes": [(img_h, img_w)],
        }
        if "threshold" in sig.parameters:
            post_kwargs["threshold"] = threshold
        else:
            post_kwargs["box_threshold"] = threshold

        results = post_fn(outputs, moved_inputs["input_ids"], **post_kwargs)
        first = results[0] if results else {}
        raw_boxes = first.get("boxes", [])
        raw_scores = first.get("scores", [])
        raw_labels = first.get("labels") or first.get("text_labels") or []

        parsed: List[Dict[str, Any]] = []
        for idx in range(len(raw_boxes)):
            b = raw_boxes[idx].tolist() if hasattr(raw_boxes[idx], "tolist") else raw_boxes[idx]
            score = float(raw_scores[idx].item() if hasattr(raw_scores[idx], "item") else raw_scores[idx])
            label = str(raw_labels[idx]) if idx < len(raw_labels) else ""
            class_id = match_label_to_class_index(label, classes)

            x1 = max(0.0, min(float(img_w - 1), float(b[0])))
            y1 = max(0.0, min(float(img_h - 1), float(b[1])))
            x2 = max(x1 + 2.0, min(float(img_w), float(b[2])))
            y2 = max(y1 + 2.0, min(float(img_h), float(b[3])))

            area_ratio = ((x2 - x1) * (y2 - y1)) / max(1.0, float(img_w * img_h))
            if area_ratio > 0.96 and score < 0.50:
                continue

            parsed.append(
                {
                    "classId": class_id,
                    "className": classes[class_id].get("name") or label or "object",
                    "confidence": round(min(0.99, max(0.10, score)), 3),
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                }
            )

        return filter_boxes(parsed)

    def segment_boxes(
        self,
        file_path: str,
        pil_img: Image.Image,
        boxes: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        if not boxes:
            return []
        self.ensure_sam()
        img_w, img_h = pil_img.size

        if self.sam_backend == "ultralytics-sam":
            xyxy_list = [[b["x1"], b["y1"], b["x2"], b["y2"]] for b in boxes]
            sam_device: Any = 0 if self.device == "cuda" else self.device
            with contextlib.redirect_stdout(sys.stderr):
                sam_results = self.sam_model.predict(
                    source=file_path,
                    bboxes=xyxy_list,
                    device=sam_device,
                    verbose=False,
                )
            detections: List[Dict[str, Any]] = []
            if sam_results and getattr(sam_results[0], "masks", None) is not None:
                masks_tensor = sam_results[0].masks.data
                masks_np = masks_tensor.detach().cpu().numpy()
                for idx, b in enumerate(boxes):
                    if idx < len(masks_np):
                        bbox_norm, poly_pts = clean_mask_and_contour(masks_np[idx], img_w, img_h, b)
                    else:
                        bbox_norm, poly_pts = clean_mask_and_contour(
                            np.zeros((img_h, img_w), dtype=np.uint8), img_w, img_h, b
                        )
                    detections.append(
                        {
                            "classId": b["classId"],
                            "className": b["className"],
                            "confidence": b["confidence"],
                            "x": bbox_norm["x"],
                            "y": bbox_norm["y"],
                            "w": bbox_norm["w"],
                            "h": bbox_norm["h"],
                            "points": poly_pts,
                        }
                    )
                return detections

        # HuggingFace SamModel fallback
        input_boxes = [[[b["x1"], b["y1"], b["x2"], b["y2"]] for b in boxes]]
        sam_inputs = self.sam_processor(pil_img, input_boxes=input_boxes, return_tensors="pt")
        moved = {}
        for k, v in sam_inputs.items():
            if torch.is_tensor(v):
                if v.is_floating_point() and self.dtype == torch.float16:
                    moved[k] = v.to(device=self.device, dtype=torch.float16)
                else:
                    moved[k] = v.to(device=self.device)
            else:
                moved[k] = v

        with torch.inference_mode():
            sam_outputs = self.sam_model(**moved, multimask_output=True)

        masks = self.sam_processor.image_processor.post_process_masks(
            sam_outputs.pred_masks.cpu().float(),
            sam_inputs["original_sizes"].cpu(),
            sam_inputs["reshaped_input_sizes"].cpu(),
        )
        iou_scores = sam_outputs.iou_scores.cpu().numpy()[0]  # (num_boxes, 3)
        img_masks = masks[0].numpy()  # (num_boxes, 3, H, W)

        detections = []
        for idx, b in enumerate(boxes):
            best_m = int(np.argmax(iou_scores[idx]))
            mask_bool = img_masks[idx, best_m] > 0.0
            bbox_norm, poly_pts = clean_mask_and_contour(mask_bool, img_w, img_h, b)
            detections.append(
                {
                    "classId": b["classId"],
                    "className": b["className"],
                    "confidence": b["confidence"],
                    "x": bbox_norm["x"],
                    "y": bbox_norm["y"],
                    "w": bbox_norm["w"],
                    "h": bbox_norm["h"],
                    "points": poly_pts,
                }
            )
        return detections

    def segment_with_sam3_pcs(
        self,
        file_path: str,
        pil_img: Image.Image,
        classes: List[Dict[str, str]],
        threshold: float = 0.28,
    ) -> List[Dict[str, Any]]:
        self.ensure_sam()
        img_w, img_h = pil_img.size
        candidates: List[Dict[str, Any]] = []

        if self.sam_backend == "transformers-sam3-pcs":
            for cls_idx, cls in enumerate(classes):
                prompt = (cls.get("prompt") or cls.get("name") or "object").strip().rstrip(".")
                if not prompt:
                    continue
                inputs = self.sam_processor(images=pil_img, text=prompt, return_tensors="pt")
                moved: Dict[str, Any] = {}
                for k, v in inputs.items():
                    if torch.is_tensor(v):
                        if v.is_floating_point() and self.dtype == torch.float16:
                            moved[k] = v.to(device=self.device, dtype=torch.float16)
                        else:
                            moved[k] = v.to(device=self.device)
                    else:
                        moved[k] = v

                with torch.inference_mode():
                    if self.device == "cuda":
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            outputs = self.sam_model(**moved)
                    else:
                        outputs = self.sam_model(**moved)

                orig_sizes = moved.get("original_sizes")
                target_sizes = orig_sizes.tolist() if orig_sizes is not None else [(img_h, img_w)]
                res_list = self.sam_processor.post_process_instance_segmentation(
                    outputs,
                    threshold=threshold,
                    mask_threshold=0.5,
                    target_sizes=target_sizes,
                )
                first = res_list[0] if res_list else {}
                raw_masks = first.get("masks", [])
                raw_boxes = first.get("boxes", [])
                raw_scores = first.get("scores", [])

                for m_idx in range(len(raw_scores)):
                    score = float(raw_scores[m_idx].item() if hasattr(raw_scores[m_idx], "item") else raw_scores[m_idx])
                    box_arr = raw_boxes[m_idx].tolist() if hasattr(raw_boxes[m_idx], "tolist") else raw_boxes[m_idx]
                    mask_arr = (
                        raw_masks[m_idx].detach().cpu().numpy()
                        if hasattr(raw_masks[m_idx], "detach")
                        else np.asarray(raw_masks[m_idx])
                    )
                    x1 = max(0.0, min(float(img_w - 1), float(box_arr[0])))
                    y1 = max(0.0, min(float(img_h - 1), float(box_arr[1])))
                    x2 = max(x1 + 2.0, min(float(img_w), float(box_arr[2])))
                    y2 = max(y1 + 2.0, min(float(img_h), float(box_arr[3])))
                    candidates.append(
                        {
                            "classId": cls_idx,
                            "className": cls.get("name") or prompt,
                            "confidence": round(min(0.99, max(0.10, score)), 3),
                            "x1": x1,
                            "y1": y1,
                            "x2": x2,
                            "y2": y2,
                            "mask": mask_arr,
                        }
                    )

        elif self.sam_backend == "ultralytics-sam3-pcs":
            with contextlib.redirect_stdout(sys.stderr):
                if hasattr(self.sam_model, "overrides") and isinstance(self.sam_model.overrides, dict):
                    self.sam_model.overrides["conf"] = threshold
                self.sam_model.set_image(file_path)
                for cls_idx, cls in enumerate(classes):
                    prompt = (cls.get("prompt") or cls.get("name") or "object").strip().rstrip(".")
                    if not prompt:
                        continue
                    sam_res = self.sam_model(text=[prompt])
                    if not sam_res:
                        continue
                    r0 = sam_res[0]
                    masks_obj = getattr(r0, "masks", None)
                    boxes_obj = getattr(r0, "boxes", None)
                    if masks_obj is None or masks_obj.data is None:
                        continue
                    masks_np = masks_obj.data.detach().cpu().numpy()
                    xyxy_np = (
                        boxes_obj.xyxy.detach().cpu().numpy()
                        if boxes_obj is not None and getattr(boxes_obj, "xyxy", None) is not None
                        else None
                    )
                    conf_np = (
                        boxes_obj.conf.detach().cpu().numpy()
                        if boxes_obj is not None and getattr(boxes_obj, "conf", None) is not None
                        else None
                    )
                    for m_idx in range(len(masks_np)):
                        mask_arr = masks_np[m_idx]
                        score = float(conf_np[m_idx]) if conf_np is not None and m_idx < len(conf_np) else max(threshold, 0.8)
                        if xyxy_np is not None and m_idx < len(xyxy_np):
                            x1, y1, x2, y2 = [float(v) for v in xyxy_np[m_idx]]
                        else:
                            ys, xs = np.nonzero(mask_arr > 0)
                            if len(xs) == 0:
                                continue
                            x1, y1, x2, y2 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
                        candidates.append(
                            {
                                "classId": cls_idx,
                                "className": cls.get("name") or prompt,
                                "confidence": round(min(0.99, max(0.10, score)), 3),
                                "x1": max(0.0, min(float(img_w - 1), x1)),
                                "y1": max(0.0, min(float(img_h - 1), y1)),
                                "x2": max(x1 + 2.0, min(float(img_w), x2)),
                                "y2": max(y1 + 2.0, min(float(img_h), y2)),
                                "mask": mask_arr,
                            }
                        )

        kept = filter_boxes(candidates)
        detections: List[Dict[str, Any]] = []
        for item in kept:
            bbox_norm, poly_pts = clean_mask_and_contour(item["mask"], img_w, img_h, item)
            detections.append(
                {
                    "classId": item["classId"],
                    "className": item["className"],
                    "confidence": item["confidence"],
                    "x": bbox_norm["x"],
                    "y": bbox_norm["y"],
                    "w": bbox_norm["w"],
                    "h": bbox_norm["h"],
                    "points": poly_pts,
                }
            )
        return detections

    def infer_batch(self, cmd: Dict[str, Any]) -> Dict[str, Any]:
        images = cmd.get("images") or []
        classes = cmd.get("classes") or []
        need_masks = bool(cmd.get("need_masks"))
        threshold = float(cmd.get("threshold") or 0.28)
        use_sam3_native = need_masks and is_sam3_id(self.sam_model_id)

        if use_sam3_native:
            self.ensure_sam()
            use_sam3_pcs = self.sam_backend in ("transformers-sam3-pcs", "ultralytics-sam3-pcs")
        else:
            use_sam3_pcs = False

        out_results: List[Dict[str, Any]] = []
        for item in images:
            image_id = item["imageId"]
            file_path = item["filePath"]
            with Image.open(file_path) as raw_pil:
                pil_img = ImageOps.exif_transpose(raw_pil).convert("RGB")
            img_w, img_h = pil_img.size

            if use_sam3_pcs:
                dets = self.segment_with_sam3_pcs(file_path, pil_img, classes, threshold=threshold)
                out_results.append({"imageId": image_id, "detections": dets})
                continue

            boxes = self.detect_boxes(pil_img, classes, threshold=threshold)
            if not need_masks:
                dets = []
                for b in boxes:
                    nx = clamp01(b["x1"] / img_w)
                    ny = clamp01(b["y1"] / img_h)
                    nw = max(0.008, min(1.0 - nx, (b["x2"] - b["x1"]) / img_w))
                    nh = max(0.008, min(1.0 - ny, (b["y2"] - b["y1"]) / img_h))
                    dets.append(
                        {
                            "classId": b["classId"],
                            "className": b["className"],
                            "confidence": b["confidence"],
                            "x": round(nx, 5),
                            "y": round(ny, 5),
                            "w": round(nw, 5),
                            "h": round(nh, 5),
                            "points": [
                                {"x": round(nx, 5), "y": round(ny, 5)},
                                {"x": round(clamp01(nx + nw), 5), "y": round(ny, 5)},
                                {"x": round(clamp01(nx + nw), 5), "y": round(clamp01(ny + nh), 5)},
                                {"x": round(nx, 5), "y": round(clamp01(ny + nh), 5)},
                            ],
                        }
                    )
                out_results.append({"imageId": image_id, "detections": dets})
            else:
                dets = self.segment_boxes(file_path, pil_img, boxes)
                out_results.append({"imageId": image_id, "detections": dets})

        if use_sam3_pcs:
            engine_name = f"SAM 3 ({self.sam_model_id}) ({self.device.upper()})"
        elif need_masks:
            engine_name = f"{self.gd_model_id.split('/')[-1]} + {self.sam_model_id} ({self.device.upper()})"
        else:
            engine_name = f"{self.gd_model_id.split('/')[-1]} ({self.device.upper()})"
        return {"ok": True, "engine": engine_name, "results": out_results}


def run_daemon() -> None:
    engine = GpuVisionEngine()
    # Signal ready
    print(
        json.dumps(
            {
                "ready": True,
                "device": engine.device,
                "gdModel": engine.gd_model_id,
                "samModel": engine.sam_model_id,
            }
        ),
        flush=True,
    )

    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        req_id = None
        try:
            cmd = json.loads(raw)
            req_id = cmd.get("reqId")
            action = cmd.get("cmd")
            if action == "ping":
                resp = {"ok": True, "device": engine.device}
            elif action == "prepare":
                need_sam = bool(cmd.get("need_sam", True))
                if not (need_sam and is_sam3_id(engine.sam_model_id)):
                    engine.ensure_gdino()
                if need_sam:
                    engine.ensure_sam()
                resp = {
                    "ok": True,
                    "cached": True,
                    "device": engine.device,
                    "gdModel": engine.gd_model_id,
                    "samModel": engine.sam_model_id,
                }
            elif action == "infer":
                resp = engine.infer_batch(cmd)
            elif action == "shutdown":
                print(json.dumps({"reqId": req_id, "ok": True}), flush=True)
                break
            else:
                resp = {"ok": False, "error": f"Unknown command: {action}"}
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            resp = {"ok": False, "error": str(exc)}

        if req_id is not None:
            resp["reqId"] = req_id
        print(json.dumps(resp), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--daemon", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--no-sam", action="store_true")
    args = parser.parse_args()

    if args.daemon:
        run_daemon()
    elif args.prepare:
        eng = GpuVisionEngine()
        if not args.no_sam and is_sam3_id(eng.sam_model_id):
            print(f"[VisionGPU] Downloading/verifying SAM 3: {eng.sam_model_id}", file=sys.stderr, flush=True)
            eng.ensure_sam()
            print(f"[VisionGPU] SAM 3 ready ({eng.sam_model_id}) on {eng.device}", file=sys.stderr, flush=True)
        else:
            print(f"[VisionGPU] Downloading/verifying Grounding DINO: {eng.gd_model_id}", file=sys.stderr, flush=True)
            eng.ensure_gdino()
            print(f"[VisionGPU] Grounding DINO ready on {eng.device}", file=sys.stderr, flush=True)
            if not args.no_sam:
                print(f"[VisionGPU] Downloading/verifying SAM: {eng.sam_model_id}", file=sys.stderr, flush=True)
                eng.ensure_sam()
                print(f"[VisionGPU] SAM ready ({eng.sam_model_id})", file=sys.stderr, flush=True)
        print(json.dumps({"ok": True, "cached": True, "device": eng.device}))


if __name__ == "__main__":
    main()
