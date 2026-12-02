import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import crypto from 'node:crypto';
import { spawn } from 'node:child_process';
import sharp from 'sharp';
import type { ProjectClassDef, PolygonPoint } from '../db/schema.ts';
import {
  MODEL_CACHE_DIR,
  GROUNDING_DINO_MODEL_ID,
  SLIM_SAM_MODEL_ID,
  type WorkerImageDetections,
  type WorkerImageResult,
} from './visionWorker.ts';

export interface AutodistillDetection {
  className: string;
  classId: number;
  x: number;
  y: number;
  w: number;
  h: number;
  points: PolygonPoint[];
  confidence: number;
}

export interface BatchImageInput {
  imageId: string;
  imageBuffer: Buffer;
  mimeType: string;
}

export interface BatchAutodistillResult {
  imageId: string;
  detections: AutodistillDetection[];
  engine: string;
}

const VISION_TEMP_ROOT = path.resolve(os.tmpdir(), 'detectanything-vision-jobs');
const WORKER_SCRIPT_PATH = path.resolve(process.cwd(), 'src/server/visionWorker.ts');
const TSX_CLI_PATH = path.resolve(process.cwd(), 'node_modules/tsx/dist/cli.mjs');

// Serialize heavy ONNX worker invocations so two requests never load 2x SlimSAM concurrently
let visionQueue: Promise<unknown> = Promise.resolve();
let prepareInFlight: Promise<{ ok: boolean; cached: boolean }> | null = null;

function enqueueVisionJob<T>(fn: () => Promise<T>): Promise<T> {
  const next = visionQueue.then(fn, fn);
  visionQueue = next.catch(() => {});
  return next;
}

export function isExternalVisionConfigured(): boolean {
  const url = (process.env.VISION_API_URL || '').trim();
  if (!url) return false;
  try {
    const parsed = new URL(url);
    return parsed.protocol === 'http:' || parsed.protocol === 'https:';
  } catch {
    return false;
  }
}

export async function areLocalVisionModelsCached(): Promise<boolean> {
  try {
    const gdPath = path.join(MODEL_CACHE_DIR, ...GROUNDING_DINO_MODEL_ID.split('/'), 'onnx');
    const samPath = path.join(MODEL_CACHE_DIR, ...SLIM_SAM_MODEL_ID.split('/'), 'onnx');
    const [gdFiles, samFiles] = await Promise.all([
      fs.readdir(gdPath).catch(() => []),
      fs.readdir(samPath).catch(() => []),
    ]);
    const hasGd = gdFiles.some((f) => f.endsWith('.onnx'));
    const hasSam = samFiles.some((f) => f.endsWith('.onnx'));
    return hasGd && hasSam;
  } catch {
    return false;
  }
}

export async function getVisionEngineStatus() {
  const cached = await areLocalVisionModelsCached();
  return {
    mode: isExternalVisionConfigured() ? 'external-vision-api' : 'local-onnx',
    engine: isExternalVisionConfigured()
      ? 'External SAM / Grounding DINO / Detic API'
      : 'Grounding DINO + SlimSAM (ONNX)',
    detectionModel: GROUNDING_DINO_MODEL_ID,
    segmentationModel: SLIM_SAM_MODEL_ID,
    modelsCached: cached,
    preparing: Boolean(prepareInFlight),
    llmUsed: false,
  };
}

function clamp01(val: number): number {
  if (!Number.isFinite(val)) return 0;
  return Math.max(0, Math.min(1, val));
}

function runWorkerProcess<T>(payload: Record<string, unknown>, timeoutMs = 240_000): Promise<T> {
  return new Promise((resolve, reject) => {
    const jobId = crypto.randomUUID();
    const jobDir = path.resolve(VISION_TEMP_ROOT, jobId);
    if (!jobDir.startsWith(VISION_TEMP_ROOT + path.sep)) {
      reject(new Error('Invalid vision job path'));
      return;
    }

    const inputPath = path.resolve(jobDir, 'input.json');
    const outputPath = path.resolve(jobDir, 'output.json');

    fs.mkdir(jobDir, { recursive: true })
      .then(() => fs.writeFile(inputPath, JSON.stringify(payload), 'utf-8'))
      .then(() => {
        const child = spawn(process.execPath, [TSX_CLI_PATH, WORKER_SCRIPT_PATH, inputPath, outputPath], {
          cwd: process.cwd(),
          shell: false,
          stdio: ['ignore', 'pipe', 'pipe'],
          env: {
            ...process.env,
            NODE_OPTIONS: '',
            DETECTANYTHING_VISION_WORKER: '1',
          },
        });

        let stderrBuf = '';
        let stdoutBuf = '';
        child.stdout.on('data', (chunk: Buffer) => {
          stdoutBuf += chunk.toString('utf-8');
        });
        child.stderr.on('data', (chunk: Buffer) => {
          stderrBuf += chunk.toString('utf-8');
        });

        const timer = setTimeout(() => {
          child.kill('SIGKILL');
          reject(new Error('Vision model worker timed out.'));
        }, timeoutMs);

        child.on('error', async (err) => {
          clearTimeout(timer);
          await fs.rm(jobDir, { recursive: true, force: true }).catch(() => {});
          reject(err);
        });

        child.on('close', async (code) => {
          clearTimeout(timer);
          try {
            if (code !== 0) {
              const detail = (stderrBuf || stdoutBuf || `exit code ${code}`).trim().slice(-400);
              throw new Error(`Vision worker failed: ${detail}`);
            }
            const outRaw = await fs.readFile(outputPath, 'utf-8');
            const parsed = JSON.parse(outRaw) as T;
            resolve(parsed);
          } catch (err) {
            reject(err);
          } finally {
            await fs.rm(jobDir, { recursive: true, force: true }).catch(() => {});
          }
        });
      })
      .catch(reject);
  });
}

export function prepareVisionModels(): Promise<{ ok: boolean; cached: boolean }> {
  if (prepareInFlight) return prepareInFlight;
  prepareInFlight = enqueueVisionJob(async () => {
    const already = await areLocalVisionModelsCached();
    if (already) return { ok: true, cached: true };
    return runWorkerProcess<{ ok: boolean; cached: boolean }>({ mode: 'prepare' }, 300_000);
  }).finally(() => {
    prepareInFlight = null;
  });
  return prepareInFlight;
}

async function runViaExternalVisionApi(params: {
  imageBuffer: Buffer;
  mimeType: string;
  classes: ProjectClassDef[];
  taskType: string;
  baseModel: string;
}): Promise<AutodistillDetection[]> {
  const endpoint = (process.env.VISION_API_URL || '').trim();
  const token = (process.env.VISION_API_TOKEN || '').trim();
  const parsed = new URL(endpoint);
  if (!['http:', 'https:'].includes(parsed.protocol)) {
    throw new Error('VISION_API_URL must use http or https.');
  }

  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
  };
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }

  const res = await fetch(endpoint, {
    method: 'POST',
    headers,
    body: JSON.stringify({
      image_base64: params.imageBuffer.toString('base64'),
      mime_type: params.mimeType,
      task_type: params.taskType,
      base_model: params.baseModel,
      classes: params.classes.map((c) => ({
        name: c.name,
        prompt: c.prompt || c.name,
      })),
    }),
    signal: AbortSignal.timeout(60_000),
  });

  if (!res.ok) {
    const body = await res.text().catch(() => '');
    throw new Error(`External vision service returned ${res.status}: ${body.slice(0, 200)}`);
  }

  const data = (await res.json()) as {
    detections?: Array<{
      className?: string;
      class_name?: string;
      classId?: number;
      class_id?: number;
      x?: number;
      y?: number;
      w?: number;
      h?: number;
      bbox?: [number, number, number, number];
      points?: Array<{ x: number; y: number }>;
      polygon?: Array<{ x: number; y: number }>;
      confidence?: number;
    }>;
  };

  const items = Array.isArray(data.detections) ? data.detections : [];
  return items.map((item) => {
    const cname = String(item.className || item.class_name || params.classes[0]?.name || 'object');
    const matchedIdx = params.classes.findIndex(
      (c) => c.name.toLowerCase() === cname.toLowerCase()
    );
    const classId = matchedIdx >= 0 ? matchedIdx : Number(item.classId ?? item.class_id ?? 0);
    const className = params.classes[classId]?.name || cname;

    const x = clamp01(Number(item.x ?? item.bbox?.[0] ?? 0));
    const y = clamp01(Number(item.y ?? item.bbox?.[1] ?? 0));
    const w = Math.max(0.008, Math.min(1 - x, Number(item.w ?? item.bbox?.[2] ?? 0.1)));
    const h = Math.max(0.008, Math.min(1 - y, Number(item.h ?? item.bbox?.[3] ?? 0.1)));

    const rawPts = item.points || item.polygon;
    const points: PolygonPoint[] =
      Array.isArray(rawPts) && rawPts.length >= 3
        ? rawPts.map((p) => ({ x: clamp01(Number(p.x)), y: clamp01(Number(p.y)) }))
        : [
            { x, y },
            { x: clamp01(x + w), y },
            { x: clamp01(x + w), y: clamp01(y + h) },
            { x, y: clamp01(y + h) },
          ];

    return {
      className,
      classId,
      x,
      y,
      w,
      h,
      points,
      confidence: Number(Math.max(0.1, Math.min(0.99, Number(item.confidence ?? 0.85))).toFixed(3)),
    };
  });
}

export async function runAutodistillBatch(params: {
  images: BatchImageInput[];
  classes: ProjectClassDef[];
  taskType: string;
  baseModel: string;
}): Promise<BatchAutodistillResult[]> {
  const { images, classes, taskType, baseModel } = params;
  if (classes.length === 0) {
    throw new Error('At least one target class and prompt is required for Autodistill.');
  }
  if (images.length === 0) {
    return [];
  }

  // If external dedicated SAM 3 / Grounding DINO / Detic endpoint is configured, use it directly
  if (isExternalVisionConfigured()) {
    const out: BatchAutodistillResult[] = [];
    for (const img of images) {
      const detections = await runViaExternalVisionApi({
        imageBuffer: img.imageBuffer,
        mimeType: img.mimeType,
        classes,
        taskType,
        baseModel,
      });
      out.push({
        imageId: img.imageId,
        detections,
        engine: `External Vision API (${baseModel})`,
      });
    }
    return out;
  }

  // Built-in local non-LLM vision pipeline:
  // Stage 1: Grounding DINO (zero-shot object detection from text prompts)
  // Stage 2: SlimSAM (SAM mask prediction + polygon contour extraction for instance-segmentation)
  return enqueueVisionJob(async () => {
    const batchId = crypto.randomUUID();
    const imgDir = path.resolve(VISION_TEMP_ROOT, `batch-${batchId}`);
    if (!imgDir.startsWith(VISION_TEMP_ROOT + path.sep)) {
      throw new Error('Invalid vision batch directory');
    }
    await fs.mkdir(imgDir, { recursive: true });

    try {
      const workerImages: Array<{ imageId: string; filePath: string }> = [];
      for (const item of images) {
        const safeId = item.imageId.replace(/[^a-zA-Z0-9_-]/g, '');
        const filePath = path.resolve(imgDir, `${safeId}.jpg`);
        if (!filePath.startsWith(imgDir + path.sep)) {
          throw new Error('Invalid temporary image path');
        }
        // Auto-orient and normalize max dimension to 1024px for fast, accurate ONNX inference
        const normalizedJpeg = await sharp(item.imageBuffer)
          .rotate()
          .resize(1024, 1024, { fit: 'inside', withoutEnlargement: true })
          .jpeg({ quality: 92 })
          .toBuffer();
        await fs.writeFile(filePath, normalizedJpeg);
        workerImages.push({ imageId: item.imageId, filePath });
      }

      // Stage 1: Grounding DINO
      const gdDetections = await runWorkerProcess<WorkerImageDetections[]>({
        mode: 'detect',
        classes: classes.map((c) => ({
          name: c.name,
          prompt: c.prompt || c.name,
        })),
        images: workerImages,
        threshold: 0.25,
      });

      const needsSamMasks =
        taskType === 'instance-segmentation' ||
        baseModel.toLowerCase().includes('sam');

      if (!needsSamMasks) {
        return gdDetections.map((d) => ({
          imageId: d.imageId,
          engine: 'Grounding DINO (ONNX)',
          detections: d.boxes.map((b) => {
            const x = clamp01(b.x1 / d.width);
            const y = clamp01(b.y1 / d.height);
            const w = Math.max(0.008, Math.min(1 - x, (b.x2 - b.x1) / d.width));
            const h = Math.max(0.008, Math.min(1 - y, (b.y2 - b.y1) / d.height));
            return {
              className: b.className,
              classId: b.classId,
              x: Number(x.toFixed(5)),
              y: Number(y.toFixed(5)),
              w: Number(w.toFixed(5)),
              h: Number(h.toFixed(5)),
              points: [
                { x, y },
                { x: clamp01(x + w), y },
                { x: clamp01(x + w), y: clamp01(y + h) },
                { x, y: clamp01(y + h) },
              ],
              confidence: b.confidence,
            };
          }),
        }));
      }

      // Stage 2: SlimSAM segmentation mask decoder (runs in fresh worker after GD exits)
      const segmented = await runWorkerProcess<WorkerImageResult[]>({
        mode: 'segment',
        images: workerImages,
        detectionsByImage: gdDetections,
      });

      return segmented.map((s) => ({
        imageId: s.imageId,
        engine: 'Grounding DINO + SlimSAM (ONNX)',
        detections: s.detections.map((det) => ({
          className: det.className,
          classId: det.classId,
          x: det.x,
          y: det.y,
          w: det.w,
          h: det.h,
          points: det.points,
          confidence: det.confidence,
        })),
      }));
    } finally {
      await fs.rm(imgDir, { recursive: true, force: true }).catch(() => {});
    }
  });
}

export async function runAutodistillOnImage(params: {
  imageBuffer: Buffer;
  mimeType: string;
  classes: ProjectClassDef[];
  taskType: string;
  baseModel: string;
}): Promise<AutodistillDetection[]> {
  const results = await runAutodistillBatch({
    images: [
      {
        imageId: crypto.randomUUID(),
        imageBuffer: params.imageBuffer,
        mimeType: params.mimeType,
      },
    ],
    classes: params.classes,
    taskType: params.taskType,
    baseModel: params.baseModel,
  });
  return results[0]?.detections || [];
}
