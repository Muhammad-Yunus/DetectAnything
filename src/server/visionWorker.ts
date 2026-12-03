import fs from 'node:fs/promises';
import path from 'node:path';
import {
  AutoModelForZeroShotObjectDetection,
  AutoProcessor,
  SamModel,
  RawImage,
  env,
} from '@huggingface/transformers';

export const MODEL_CACHE_DIR = '/tmp/da-model-cache';
export const GROUNDING_DINO_MODEL_ID = 'onnx-community/grounding-dino-tiny-ONNX';
export const SLIM_SAM_MODEL_ID = 'Xenova/slimsam-77-uniform';

export interface WorkerClassInput {
  name: string;
  prompt: string;
}

export interface WorkerImageInput {
  imageId: string;
  filePath: string;
}

export interface RawBoxDetection {
  classId: number;
  className: string;
  confidence: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  width: number;
  height: number;
}

export interface WorkerImageDetections {
  imageId: string;
  width: number;
  height: number;
  boxes: RawBoxDetection[];
}

export interface SegmentedDetection {
  classId: number;
  className: string;
  confidence: number;
  x: number;
  y: number;
  w: number;
  h: number;
  points: Array<{ x: number; y: number }>;
}

export interface WorkerImageResult {
  imageId: string;
  detections: SegmentedDetection[];
}

interface WorkerPayload {
  mode: 'prepare' | 'detect' | 'segment';
  classes?: WorkerClassInput[];
  images?: WorkerImageInput[];
  detectionsByImage?: WorkerImageDetections[];
  threshold?: number;
}

function clamp01(v: number): number {
  if (!Number.isFinite(v)) return 0;
  return Math.max(0, Math.min(1, v));
}

function matchLabelToClassIndex(
  rawLabel: string,
  classes: WorkerClassInput[]
): number {
  const label = rawLabel.toLowerCase().trim().replace(/\.+$/, '');
  if (!label) return 0;

  let bestIdx = 0;
  let bestScore = -1;

  const labelTokens = new Set(
    label
      .split(/\s+/)
      .map((t) => t.trim())
      .filter((t) => t.length > 1)
  );

  for (let i = 0; i < classes.length; i++) {
    const promptNorm = (classes[i].prompt || classes[i].name)
      .toLowerCase()
      .trim()
      .replace(/\.+$/, '');
    const nameNorm = classes[i].name.toLowerCase().trim().replace(/[_-]+/g, ' ');

    if (label === promptNorm || label === nameNorm) {
      return i;
    }

    let score = 0;
    if (promptNorm.includes(label) || label.includes(promptNorm)) score += 10;
    if (nameNorm.includes(label) || label.includes(nameNorm)) score += 8;

    const candidateTokens = `${promptNorm} ${nameNorm}`
      .split(/\s+/)
      .filter((t) => t.length > 1);
    for (const tok of candidateTokens) {
      if (labelTokens.has(tok)) score += 3;
    }

    if (score > bestScore) {
      bestScore = score;
      bestIdx = i;
    }
  }

  return bestIdx;
}

function boxIoU(a: RawBoxDetection, b: RawBoxDetection): number {
  const ix1 = Math.max(a.x1, b.x1);
  const iy1 = Math.max(a.y1, b.y1);
  const ix2 = Math.min(a.x2, b.x2);
  const iy2 = Math.min(a.y2, b.y2);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const areaA = Math.max(1, (a.x2 - a.x1) * (a.y2 - a.y1));
  const areaB = Math.max(1, (b.x2 - b.x1) * (b.y2 - b.y1));
  return inter / (areaA + areaB - inter);
}

function boxArea(b: RawBoxDetection): number {
  return Math.max(1, (b.x2 - b.x1) * (b.y2 - b.y1));
}

function boxContainment(inner: RawBoxDetection, outer: RawBoxDetection): number {
  const ix1 = Math.max(inner.x1, outer.x1);
  const iy1 = Math.max(inner.y1, outer.y1);
  const ix2 = Math.min(inner.x2, outer.x2);
  const iy2 = Math.min(inner.y2, outer.y2);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  return (iw * ih) / boxArea(inner);
}

function applyNms(boxes: RawBoxDetection[], iouThresh = 0.5): RawBoxDetection[] {
  const sorted = [...boxes].sort((a, b) => b.confidence - a.confidence);
  const kept: RawBoxDetection[] = [];
  for (const cand of sorted) {
    const overlaps = kept.some(
      (k) => k.classId === cand.classId && boxIoU(k, cand) > iouThresh
    );
    if (!overlaps) {
      kept.push(cand);
    }
  }

  // Suppress giant group-boxes that enclose >= 2 tighter same-class boxes
  const finalBoxes: RawBoxDetection[] = [];
  for (let i = 0; i < kept.length; i++) {
    const parent = kept[i];
    const pArea = boxArea(parent);
    let enclosedCount = 0;
    for (let j = 0; j < kept.length; j++) {
      if (i === j || kept[j].classId !== parent.classId) continue;
      const cArea = boxArea(kept[j]);
      if (pArea > cArea * 2.1 && boxContainment(kept[j], parent) >= 0.72) {
        enclosedCount++;
      }
    }
    if (enclosedCount >= 2) continue;
    finalBoxes.push(parent);
  }

  return finalBoxes.slice(0, 35);
}

function perpDist(
  pt: { x: number; y: number },
  a: { x: number; y: number },
  b: { x: number; y: number }
): number {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const lenSq = dx * dx + dy * dy;
  if (lenSq < 1e-6) return Math.hypot(pt.x - a.x, pt.y - a.y);
  const t = Math.max(0, Math.min(1, ((pt.x - a.x) * dx + (pt.y - a.y) * dy) / lenSq));
  return Math.hypot(pt.x - (a.x + t * dx), pt.y - (a.y + t * dy));
}

function rdpSimplify(
  pts: Array<{ x: number; y: number }>,
  epsilon: number
): Array<{ x: number; y: number }> {
  if (pts.length <= 4) return pts;
  let maxDist = 0;
  let index = 0;
  const end = pts.length - 1;
  for (let i = 1; i < end; i++) {
    const d = perpDist(pts[i], pts[0], pts[end]);
    if (d > maxDist) {
      maxDist = d;
      index = i;
    }
  }
  if (maxDist > epsilon) {
    const left = rdpSimplify(pts.slice(0, index + 1), epsilon);
    const right = rdpSimplify(pts.slice(index), epsilon);
    return [...left.slice(0, -1), ...right];
  }
  return [pts[0], pts[end]];
}

function extractMaskContour(
  maskData: Uint8Array,
  offset: number,
  imgW: number,
  imgH: number,
  box: RawBoxDetection
): {
  bbox: { x: number; y: number; w: number; h: number };
  points: Array<{ x: number; y: number }>;
} {
  const padX = (box.x2 - box.x1) * 0.06;
  const padY = (box.y2 - box.y1) * 0.06;
  const rx0 = Math.max(0, Math.floor(box.x1 - padX));
  const ry0 = Math.max(0, Math.floor(box.y1 - padY));
  const rx1 = Math.min(imgW - 1, Math.ceil(box.x2 + padX));
  const ry1 = Math.min(imgH - 1, Math.ceil(box.y2 + padY));
  const roiW = Math.max(1, rx1 - rx0 + 1);
  const roiH = Math.max(1, ry1 - ry0 + 1);

  // Connected-components BFS inside ROI to discard stray 1-2px noise specks
  const labels = new Int32Array(roiW * roiH);
  const queueX: number[] = [];
  const queueY: number[] = [];
  let currentLabel = 0;
  let bestLabel = 0;
  let bestScore = -1;
  let totalFg = 0;

  const bx1 = Math.floor(box.x1);
  const by1 = Math.floor(box.y1);
  const bx2 = Math.ceil(box.x2);
  const by2 = Math.ceil(box.y2);

  for (let ly = 0; ly < roiH; ly++) {
    const gy = ry0 + ly;
    const imgRow = offset + gy * imgW;
    const roiRow = ly * roiW;
    for (let lx = 0; lx < roiW; lx++) {
      const gx = rx0 + lx;
      if (maskData[imgRow + gx] === 0 || labels[roiRow + lx] !== 0) continue;

      currentLabel++;
      let area = 0;
      let innerOverlap = 0;
      let head = 0;
      queueX.length = 0;
      queueY.length = 0;
      queueX.push(lx);
      queueY.push(ly);
      labels[roiRow + lx] = currentLabel;

      while (head < queueX.length) {
        const cx = queueX[head];
        const cy = queueY[head];
        head++;
        area++;
        const absX = rx0 + cx;
        const absY = ry0 + cy;
        if (absX >= bx1 && absX <= bx2 && absY >= by1 && absY <= by2) {
          innerOverlap++;
        }

        for (let dy = -1; dy <= 1; dy++) {
          const ny = cy + dy;
          if (ny < 0 || ny >= roiH) continue;
          const nImgRow = offset + (ry0 + ny) * imgW;
          const nRoiRow = ny * roiW;
          for (let dx = -1; dx <= 1; dx++) {
            if (dx === 0 && dy === 0) continue;
            const nx = cx + dx;
            if (nx < 0 || nx >= roiW) continue;
            const nIdx = nRoiRow + nx;
            if (labels[nIdx] === 0 && maskData[nImgRow + (rx0 + nx)] > 0) {
              labels[nIdx] = currentLabel;
              queueX.push(nx);
              queueY.push(ny);
            }
          }
        }
      }

      totalFg += area;
      if (area >= 12) {
        const score = innerOverlap * 2 + area * 0.1;
        if (score > bestScore) {
          bestScore = score;
          bestLabel = currentLabel;
        }
      }
    }
  }

  let minX = imgW;
  let minY = imgH;
  let maxX = -1;
  let maxY = -1;
  let fgCount = 0;
  let startX = -1;
  let startY = -1;

  if (bestLabel > 0) {
    for (let ly = 0; ly < roiH; ly++) {
      const gy = ry0 + ly;
      const roiRow = ly * roiW;
      for (let lx = 0; lx < roiW; lx++) {
        if (labels[roiRow + lx] === bestLabel) {
          const gx = rx0 + lx;
          fgCount++;
          if (startX === -1) {
            startX = gx;
            startY = gy;
          }
          if (gx < minX) minX = gx;
          if (gx > maxX) maxX = gx;
          if (gy < minY) minY = gy;
          if (gy > maxY) maxY = gy;
        }
      }
    }
  }

  // Fallback to box corners if mask is degenerate
  if (totalFg < 16 || fgCount < 16 || maxX <= minX || maxY <= minY || startX === -1) {
    const nx = clamp01(box.x1 / imgW);
    const ny = clamp01(box.y1 / imgH);
    const nw = clamp01((box.x2 - box.x1) / imgW);
    const nh = clamp01((box.y2 - box.y1) / imgH);
    return {
      bbox: { x: nx, y: ny, w: nw, h: nh },
      points: [
        { x: nx, y: ny },
        { x: clamp01(nx + nw), y: ny },
        { x: clamp01(nx + nw), y: clamp01(ny + nh) },
        { x: nx, y: clamp01(ny + nh) },
      ],
    };
  }

  const isFg = (x: number, y: number): boolean => {
    if (x < rx0 || x > rx1 || y < ry0 || y > ry1) return false;
    return labels[(y - ry0) * roiW + (x - rx0)] === bestLabel;
  };

  // Moore-Neighbor 8-connected boundary trace (clockwise starting West)
  const dirs = [
    [-1, 0],
    [-1, -1],
    [0, -1],
    [1, -1],
    [1, 0],
    [1, 1],
    [0, 1],
    [-1, 1],
  ];

  const contour: Array<{ x: number; y: number }> = [{ x: startX, y: startY }];
  let cx = startX;
  let cy = startY;
  let enterFrom = 0; // Came from West since startX is leftmost on startY
  const maxSteps = Math.max(240, ((rx1 - rx0) + (ry1 - ry0)) * 7);

  for (let step = 0; step < maxSteps; step++) {
    let found = false;
    for (let k = 1; k <= 8; k++) {
      const dirIdx = (enterFrom + k) % 8;
      const nx = cx + dirs[dirIdx][0];
      const ny = cy + dirs[dirIdx][1];
      if (isFg(nx, ny)) {
        if (nx === startX && ny === startY && contour.length >= 4) {
          found = false;
          step = maxSteps; // Completed closed contour
          break;
        }
        contour.push({ x: nx, y: ny });
        cx = nx;
        cy = ny;
        enterFrom = (dirIdx + 4) % 8;
        found = true;
        break;
      }
    }
    if (!found) break;
  }

  let simplified: Array<{ x: number; y: number }>;
  if (contour.length >= 6) {
    const diag = Math.hypot(maxX - minX, maxY - minY);
    const eps = Math.max(1.2, diag * 0.011);
    simplified = rdpSimplify(contour, eps);
    if (simplified.length > 32) {
      const stride = Math.ceil(simplified.length / 28);
      simplified = simplified.filter((_, idx) => idx % stride === 0);
    }
  } else {
    // Radial ray boundary fallback for disconnected pixels
    const mcx = (minX + maxX) / 2;
    const mcy = (minY + maxY) / 2;
    const maxR = Math.hypot(maxX - minX, maxY - minY) * 0.6;
    simplified = [];
    const numRays = 18;
    for (let r = 0; r < numRays; r++) {
      const angle = (r / numRays) * Math.PI * 2;
      const cosA = Math.cos(angle);
      const sinA = Math.sin(angle);
      let farX = mcx;
      let farY = mcy;
      for (let dist = 1; dist <= maxR; dist += 1.5) {
        const px = Math.round(mcx + cosA * dist);
        const py = Math.round(mcy + sinA * dist);
        if (isFg(px, py)) {
          farX = px;
          farY = py;
        }
      }
      simplified.push({ x: farX, y: farY });
    }
  }

  if (simplified.length < 3) {
    simplified = [
      { x: minX, y: minY },
      { x: maxX, y: minY },
      { x: maxX, y: maxY },
      { x: minX, y: maxY },
    ];
  }

  const normPoints = simplified.map((p) => ({
    x: Number(clamp01(p.x / imgW).toFixed(5)),
    y: Number(clamp01(p.y / imgH).toFixed(5)),
  }));

  const bx = clamp01(minX / imgW);
  const by = clamp01(minY / imgH);
  const bw = Math.max(0.008, Math.min(1 - bx, (maxX - minX) / imgW));
  const bh = Math.max(0.008, Math.min(1 - by, (maxY - minY) / imgH));

  return {
    bbox: {
      x: Number(bx.toFixed(5)),
      y: Number(by.toFixed(5)),
      w: Number(bw.toFixed(5)),
      h: Number(bh.toFixed(5)),
    },
    points: normPoints,
  };
}

async function runPrepare() {
  env.cacheDir = MODEL_CACHE_DIR;
  await fs.mkdir(MODEL_CACHE_DIR, { recursive: true });
  const gdProc = await AutoProcessor.from_pretrained(GROUNDING_DINO_MODEL_ID);
  const gdModel = await AutoModelForZeroShotObjectDetection.from_pretrained(
    GROUNDING_DINO_MODEL_ID,
    { dtype: 'int8' }
  );
  await (gdModel as unknown as { dispose?: () => Promise<void> }).dispose?.();
  void gdProc;

  const samProc = await AutoProcessor.from_pretrained(SLIM_SAM_MODEL_ID);
  const samModel = await SamModel.from_pretrained(SLIM_SAM_MODEL_ID, {
    dtype: 'q8',
  });
  await (samModel as unknown as { dispose?: () => Promise<void> }).dispose?.();
  void samProc;

  return { ok: true, cached: true };
}

async function runDetect(payload: WorkerPayload): Promise<WorkerImageDetections[]> {
  env.cacheDir = MODEL_CACHE_DIR;
  const classes = payload.classes || [];
  const images = payload.images || [];
  const threshold = payload.threshold ?? 0.25;

  const phrases = classes.map((c) =>
    (c.prompt || c.name).trim().replace(/\.+$/, '').toLowerCase()
  );
  const caption = phrases.map((p) => `${p}.`).join(' ');

  const gdProcessor = await AutoProcessor.from_pretrained(GROUNDING_DINO_MODEL_ID);
  const gdModel = await AutoModelForZeroShotObjectDetection.from_pretrained(
    GROUNDING_DINO_MODEL_ID,
    { dtype: 'int8' }
  );

  const results: WorkerImageDetections[] = [];
  for (const item of images) {
    const rawImg = await RawImage.read(item.filePath);
    const gdInputs = await gdProcessor(rawImg, caption);
    const gdOutputs = await gdModel(gdInputs);
    const processed = (
      gdProcessor as unknown as {
        post_process_grounded_object_detection: (
          outputs: unknown,
          inputIds: unknown,
          opts: {
            threshold: number;
            text_threshold: number;
            target_sizes: number[][];
          }
        ) => Array<{
          boxes: number[][];
          scores: number[];
          labels: string[];
        }>;
      }
    ).post_process_grounded_object_detection(gdOutputs, gdInputs.input_ids, {
      threshold,
      text_threshold: 0.2,
      target_sizes: [[rawImg.height, rawImg.width]],
    });

    const first = processed[0];
    const rawBoxes: RawBoxDetection[] = [];
    if (first && Array.isArray(first.boxes)) {
      for (let i = 0; i < first.boxes.length; i++) {
        const b = first.boxes[i];
        const score = Number(first.scores[i] || 0);
        const label = String(first.labels[i] || '');
        const classId = matchLabelToClassIndex(label, classes);
        const x1 = Math.max(0, Math.min(rawImg.width - 1, b[0]));
        const y1 = Math.max(0, Math.min(rawImg.height - 1, b[1]));
        const x2 = Math.max(x1 + 2, Math.min(rawImg.width, b[2]));
        const y2 = Math.max(y1 + 2, Math.min(rawImg.height, b[3]));
        // Filter out giant full-frame spurious detections (>96% area) when multiple classes exist or score is weak
        const areaRatio = ((x2 - x1) * (y2 - y1)) / Math.max(1, rawImg.width * rawImg.height);
        if (areaRatio > 0.96 && score < 0.5) continue;

        rawBoxes.push({
          classId,
          className: classes[classId]?.name || label || 'object',
          confidence: Number(Math.min(0.99, Math.max(0.25, score)).toFixed(3)),
          x1,
          y1,
          x2,
          y2,
          width: rawImg.width,
          height: rawImg.height,
        });
      }
    }

    results.push({
      imageId: item.imageId,
      width: rawImg.width,
      height: rawImg.height,
      boxes: applyNms(rawBoxes),
    });
  }

  await (gdModel as unknown as { dispose?: () => Promise<void> }).dispose?.();
  return results;
}

async function runSegment(payload: WorkerPayload): Promise<WorkerImageResult[]> {
  env.cacheDir = MODEL_CACHE_DIR;
  const images = payload.images || [];
  const detsList = payload.detectionsByImage || [];
  const imagePathMap = new Map(images.map((i) => [i.imageId, i.filePath]));

  const hasAnyBoxes = detsList.some((d) => d.boxes.length > 0);
  if (!hasAnyBoxes) {
    return detsList.map((d) => ({ imageId: d.imageId, detections: [] }));
  }

  const samProcessor = await AutoProcessor.from_pretrained(SLIM_SAM_MODEL_ID);
  const samModel = await SamModel.from_pretrained(SLIM_SAM_MODEL_ID, {
    dtype: 'q8',
  });

  const results: WorkerImageResult[] = [];

  for (const detImg of detsList) {
    if (detImg.boxes.length === 0) {
      results.push({ imageId: detImg.imageId, detections: [] });
      continue;
    }

    const filePath = imagePathMap.get(detImg.imageId);
    if (!filePath) {
      results.push({ imageId: detImg.imageId, detections: [] });
      continue;
    }

    const rawImg = await RawImage.read(filePath);
    const baseInputs = await samProcessor(rawImg);
    const samCallable = samModel as unknown as ((
      inputs: Record<string, unknown>
    ) => Promise<{ pred_masks: unknown; iou_scores: { data: Float32Array } }>) & {
      get_image_embeddings: (inputs: unknown) => Promise<Record<string, unknown>>;
    };
    const embeddings = await samCallable.get_image_embeddings(baseInputs);

    const segDets: SegmentedDetection[] = [];

    for (const b of detImg.boxes) {
      const cx = (b.x1 + b.x2) / 2;
      const cy = (b.y1 + b.y2) / 2;
      const promptInputs = await samProcessor(rawImg, {
        input_points: [[[[b.x1, b.y1], [b.x2, b.y2], [cx, cy]]]],
        input_labels: [[[2, 3, 1]]],
      });

      const outputs = await samCallable({
        ...embeddings,
        input_points: promptInputs.input_points,
        input_labels: promptInputs.input_labels,
      });

      const masks = await (
        samProcessor as unknown as {
          post_process_masks: (
            masks: unknown,
            origSizes: unknown,
            reshapedSizes: unknown
          ) => Promise<Array<{ dims: number[]; data: Uint8Array }>>;
        }
      ).post_process_masks(
        outputs.pred_masks,
        promptInputs.original_sizes,
        promptInputs.reshaped_input_sizes
      );

      const iouScores = Array.from(outputs.iou_scores.data as Float32Array);
      let bestIdx = 0;
      for (let i = 1; i < iouScores.length; i++) {
        if (iouScores[i] > iouScores[bestIdx]) bestIdx = i;
      }

      const maskTensor = masks[0];
      const [, , H, W] = maskTensor.dims;
      const offset = bestIdx * H * W;
      const extracted = extractMaskContour(maskTensor.data, offset, W, H, b);

      segDets.push({
        classId: b.classId,
        className: b.className,
        confidence: b.confidence,
        x: extracted.bbox.x,
        y: extracted.bbox.y,
        w: extracted.bbox.w,
        h: extracted.bbox.h,
        points: extracted.points,
      });
    }

    results.push({
      imageId: detImg.imageId,
      detections: segDets,
    });
  }

  await (samModel as unknown as { dispose?: () => Promise<void> }).dispose?.();
  return results;
}

async function main() {
  const inputArg = process.argv[2];
  const outputArg = process.argv[3];
  if (!inputArg || !outputArg) {
    throw new Error('Usage: visionWorker.ts <input.json> <output.json>');
  }

  const inputAbs = path.resolve(inputArg);
  const outputAbs = path.resolve(outputArg);
  const raw = await fs.readFile(inputAbs, 'utf-8');
  const payload = JSON.parse(raw) as WorkerPayload;

  let result: unknown;
  if (payload.mode === 'prepare') {
    result = await runPrepare();
  } else if (payload.mode === 'detect') {
    result = await runDetect(payload);
  } else if (payload.mode === 'segment') {
    result = await runSegment(payload);
  } else {
    throw new Error(`Unknown worker mode: ${String(payload.mode)}`);
  }

  await fs.writeFile(outputAbs, JSON.stringify(result), 'utf-8');
}

if (process.env.DETECTANYTHING_VISION_WORKER === '1') {
  main()
    .then(() => {
      process.exit(0);
    })
    .catch((err) => {
      console.error('[VisionWorker] Error:', err);
      process.exit(1);
    });
}

