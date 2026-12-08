import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import crypto from 'node:crypto';
import readline from 'node:readline';
import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import sharp from 'sharp';
import type { ProjectClassDef, PolygonPoint } from '../db/schema.ts';
import {
  MODEL_CACHE_DIR,
  GROUNDING_DINO_MODEL_ID,
  SLIM_SAM_MODEL_ID,
  type WorkerImageDetections,
  type WorkerImageResult,
} from './visionWorker.ts';
import { detectHardwareCapabilities } from './hardware.ts';

sharp.cache(false);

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
const GPU_WORKER_SCRIPT_PATH = path.resolve(process.cwd(), 'python/vision_gpu_worker.py');
const TSX_CLI_PATH = path.resolve(process.cwd(), 'node_modules/tsx/dist/cli.mjs');

// Serialize heavy vision worker invocations so GPU VRAM and CPU RAM stay stable
let visionQueue: Promise<unknown> = Promise.resolve();
let prepareInFlight: Promise<{ ok: boolean; cached: boolean }> | null = null;

function enqueueVisionJob<T>(fn: () => Promise<T>): Promise<T> {
  const next = visionQueue.then(fn, fn);
  visionQueue = next.catch(() => {});
  return next;
}

export function shouldRunSamMasks(taskType: string, baseModel: string): boolean {
  if (taskType !== 'instance-segmentation') {
    return false;
  }
  const norm = (baseModel || '').toLowerCase().trim();
  return norm !== 'grounding dino';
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

// ==========================================
// PERSISTENT PYTHON GPU DAEMON MANAGER
// ==========================================
interface PendingDaemonReq {
  resolve: (data: Record<string, unknown>) => void;
  reject: (err: Error) => void;
  timer: ReturnType<typeof setTimeout>;
}

class PythonGpuDaemon {
  private proc: ChildProcessWithoutNullStreams | null = null;
  private pythonBin: string | null = null;
  private starting: Promise<void> | null = null;
  private pending = new Map<string, PendingDaemonReq>();
  private rl: readline.Interface | null = null;

  private cleanupProcess(reason: string) {
    if (this.rl) {
      this.rl.close();
      this.rl = null;
    }
    if (this.proc) {
      try {
        this.proc.kill('SIGKILL');
      } catch {
        // ignore
      }
      this.proc = null;
    }
    for (const [id, req] of this.pending.entries()) {
      clearTimeout(req.timer);
      req.reject(new Error(reason));
      this.pending.delete(id);
    }
  }

  reset(reason = 'Runtime configuration updated') {
    this.cleanupProcess(reason);
    this.pythonBin = null;
  }

  async ensureStarted(pythonBin: string): Promise<void> {
    if (this.proc && !this.proc.killed && this.pythonBin === pythonBin) {
      return;
    }
    if (this.starting) return this.starting;

    this.starting = new Promise<void>((resolve, reject) => {
      this.cleanupProcess('Restarting GPU worker');
      this.pythonBin = pythonBin;

      const child = spawn(pythonBin, [GPU_WORKER_SCRIPT_PATH, '--daemon'], {
        cwd: process.cwd(),
        shell: false,
        stdio: ['pipe', 'pipe', 'pipe'],
        env: {
          ...process.env,
          PYTHONUNBUFFERED: '1',
        },
        windowsHide: true,
      });

      this.proc = child;
      let readyDone = false;
      let stderrTail = '';

      const readyTimer = setTimeout(() => {
        if (!readyDone) {
          this.cleanupProcess('GPU vision daemon startup timed out');
          reject(new Error(`GPU vision daemon timed out: ${stderrTail.slice(-300)}`));
        }
      }, 45_000);

      child.stderr.on('data', (chunk: Buffer) => {
        stderrTail = (stderrTail + chunk.toString('utf-8')).slice(-2000);
      });

      const rl = readline.createInterface({ input: child.stdout });
      this.rl = rl;

      rl.on('line', (line: string) => {
        const trimmed = line.trim();
        if (!trimmed) return;
        try {
          const msg = JSON.parse(trimmed) as Record<string, unknown>;
          if (!readyDone && msg.ready) {
            readyDone = true;
            clearTimeout(readyTimer);
            resolve();
            return;
          }
          const reqId = typeof msg.reqId === 'string' ? msg.reqId : '';
          const entry = this.pending.get(reqId);
          if (entry) {
            clearTimeout(entry.timer);
            this.pending.delete(reqId);
            if (msg.ok === false) {
              entry.reject(new Error(String(msg.error || 'GPU worker error')));
            } else {
              entry.resolve(msg);
            }
          }
        } catch {
          // Ignore malformed stdout lines from 3P libraries
        }
      });

      child.on('error', (err) => {
        clearTimeout(readyTimer);
        this.cleanupProcess(err.message);
        if (!readyDone) reject(err);
      });

      child.on('close', (code) => {
        clearTimeout(readyTimer);
        const errMsg = `GPU vision daemon exited (${code}): ${stderrTail.slice(-300)}`;
        this.cleanupProcess(errMsg);
        if (!readyDone) reject(new Error(errMsg));
      });
    }).finally(() => {
      this.starting = null;
    });

    return this.starting;
  }

  async sendCommand<T = Record<string, unknown>>(
    pythonBin: string,
    payload: Record<string, unknown>,
    timeoutMs = 300_000
  ): Promise<T> {
    await this.ensureStarted(pythonBin);
    if (!this.proc || !this.proc.stdin.writable) {
      throw new Error('GPU worker stdin is not writable');
    }

    const reqId = crypto.randomUUID();
    return new Promise<T>((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(reqId);
        this.cleanupProcess('GPU vision command timed out');
        reject(new Error('GPU vision inference timed out'));
      }, timeoutMs);

      this.pending.set(reqId, {
        resolve: (data) => resolve(data as T),
        reject,
        timer,
      });

      this.proc!.stdin.write(JSON.stringify({ ...payload, reqId }) + '\n');
    });
  }
}

const gpuDaemon = new PythonGpuDaemon();

export function resetGpuVisionRuntime(): void {
  gpuDaemon.reset('Runtime settings updated');
}

export interface VisionSetupState {
  installingDeps: boolean;
  preparingModels: boolean;
  activeTask: 'idle' | 'install-deps' | 'prepare-gpu' | 'prepare-onnx';
  lastStatus: 'idle' | 'running' | 'completed' | 'failed';
  lastMessage: string | null;
  lastError: string | null;
  logs: string[];
  updatedAt: number;
}

const setupState: VisionSetupState = {
  installingDeps: false,
  preparingModels: false,
  activeTask: 'idle',
  lastStatus: 'idle',
  lastMessage: null,
  lastError: null,
  logs: [],
  updatedAt: Date.now(),
};

function pushSetupLog(rawText: string): void {
  const lines = rawText
    .split(/[\r\n]+/)
    .map((l) => l.trim())
    .filter(Boolean);
  if (lines.length === 0) return;
  setupState.logs = [...setupState.logs, ...lines].slice(-80);
  setupState.updatedAt = Date.now();
}

export function getVisionSetupState(): VisionSetupState {
  return { ...setupState, logs: [...setupState.logs] };
}

export async function startPipInstallJob(): Promise<VisionSetupState> {
  if (setupState.installingDeps || setupState.preparingModels) {
    return getVisionSetupState();
  }

  const hw = await detectHardwareCapabilities(true);
  if (!hw.pythonAvailable || !hw.pythonBin) {
    throw new Error(
      'No Python binary found. Set PYTHON_BIN or install Python 3.10+ first.'
    );
  }

  const reqPath = path.resolve(process.cwd(), 'requirements-gpu.txt');
  const pythonBin = hw.pythonBin;

  setupState.installingDeps = true;
  setupState.activeTask = 'install-deps';
  setupState.lastStatus = 'running';
  setupState.lastError = null;
  setupState.lastMessage = `Running ${pythonBin} -m pip install -r requirements-gpu.txt`;
  setupState.logs = [`[DetectAnything] Installing GPU packages using ${pythonBin}...`];
  setupState.updatedAt = Date.now();

  void (async () => {
    try {
      await new Promise<void>((resolve, reject) => {
        const child = spawn(
          pythonBin,
          ['-m', 'pip', 'install', '--upgrade', '-r', reqPath],
          {
            cwd: process.cwd(),
            shell: false,
            stdio: ['ignore', 'pipe', 'pipe'],
            env: { ...process.env, PYTHONUNBUFFERED: '1' },
            windowsHide: true,
          }
        );

        child.stdout.on('data', (c: Buffer) => pushSetupLog(c.toString('utf-8')));
        child.stderr.on('data', (c: Buffer) => pushSetupLog(c.toString('utf-8')));

        const timer = setTimeout(() => {
          child.kill('SIGKILL');
          reject(new Error('pip install timed out after 12 minutes.'));
        }, 720_000);

        child.on('error', (err) => {
          clearTimeout(timer);
          reject(err);
        });
        child.on('close', (code) => {
          clearTimeout(timer);
          if (code === 0) resolve();
          else reject(new Error(`pip exited with code ${code}`));
        });
      });

      resetGpuVisionRuntime();
      const updatedHw = await detectHardwareCapabilities(true);
      setupState.lastStatus = 'completed';
      setupState.lastMessage = updatedHw.gpuVisionReady
        ? `GPU packages installed & ready (${updatedHw.gpuName || updatedHw.device.toUpperCase()}).`
        : 'Python packages installed cleanly.';
      pushSetupLog(`[DetectAnything] ${setupState.lastMessage}`);
    } catch (err) {
      setupState.lastStatus = 'failed';
      setupState.lastError = err instanceof Error ? err.message : String(err);
      pushSetupLog(`[Error] ${setupState.lastError}`);
    } finally {
      setupState.installingDeps = false;
      setupState.activeTask = 'idle';
      setupState.updatedAt = Date.now();
    }
  })();

  return getVisionSetupState();
}

export async function startVisionPrepareJob(options?: {
  needSam?: boolean;
  target?: 'auto' | 'gpu' | 'onnx';
}): Promise<VisionSetupState> {
  if (setupState.installingDeps || setupState.preparingModels) {
    return getVisionSetupState();
  }

  const needSam = options?.needSam !== false;
  const target = options?.target || 'auto';
  const hw = await detectHardwareCapabilities(true);
  const useGpuPrepare =
    target === 'gpu' || (target === 'auto' && hw.gpuVisionReady);

  if (useGpuPrepare && (!hw.pythonAvailable || !hw.pythonBin || !hw.transformersAvailable)) {
    throw new Error(
      'Python transformers/torch runtime is not installed yet. Click "Install GPU Dependencies" first or use CPU ONNX mode.'
    );
  }

  const isSam3 = hw.recommendedSamModel.toLowerCase().includes('sam3');
  setupState.preparingModels = true;
  setupState.activeTask = useGpuPrepare ? 'prepare-gpu' : 'prepare-onnx';
  setupState.lastStatus = 'running';
  setupState.lastError = null;
  setupState.lastMessage = useGpuPrepare
    ? needSam && isSam3
      ? `Downloading SAM 3 (${hw.recommendedSamModel})...`
      : `Downloading ${hw.recommendedDetectionModel}${needSam ? ` + ${hw.recommendedSamModel}` : ''}...`
    : 'Downloading ONNX Grounding DINO + SlimSAM weights...';
  setupState.logs = [`[DetectAnything] ${setupState.lastMessage}`];
  setupState.updatedAt = Date.now();

  void (async () => {
    try {
      if (useGpuPrepare && hw.pythonBin) {
        const args = [GPU_WORKER_SCRIPT_PATH, '--prepare'];
        if (!needSam) args.push('--no-sam');

        await new Promise<void>((resolve, reject) => {
          const child = spawn(hw.pythonBin!, args, {
            cwd: process.cwd(),
            shell: false,
            stdio: ['ignore', 'pipe', 'pipe'],
            env: { ...process.env, PYTHONUNBUFFERED: '1' },
            windowsHide: true,
          });
          child.stdout.on('data', (c: Buffer) => pushSetupLog(c.toString('utf-8')));
          child.stderr.on('data', (c: Buffer) => pushSetupLog(c.toString('utf-8')));

          const timer = setTimeout(() => {
            child.kill('SIGKILL');
            reject(new Error('Model download timed out after 10 minutes.'));
          }, 600_000);

          child.on('error', (err) => {
            clearTimeout(timer);
            reject(err);
          });
          child.on('close', (code) => {
            clearTimeout(timer);
            if (code === 0) resolve();
            else reject(new Error(`GPU prepare exited with code ${code}`));
          });
        });
        resetGpuVisionRuntime();
        await detectHardwareCapabilities(true);
      } else {
        await enqueueVisionJob(async () => {
          const already = await areLocalVisionModelsCached();
          if (!already) {
            await runWorkerProcess<{ ok: boolean; cached: boolean }>(
              { mode: 'prepare' },
              300_000
            );
          }
        });
      }

      setupState.lastStatus = 'completed';
      setupState.lastMessage = useGpuPrepare
        ? 'PyTorch Grounding DINO / SAM models cached & ready.'
        : 'ONNX Grounding DINO + SlimSAM weights cached & ready.';
      pushSetupLog(`[DetectAnything] ${setupState.lastMessage}`);
    } catch (err) {
      setupState.lastStatus = 'failed';
      setupState.lastError = err instanceof Error ? err.message : String(err);
      pushSetupLog(`[Error] ${setupState.lastError}`);
    } finally {
      setupState.preparingModels = false;
      setupState.activeTask = 'idle';
      setupState.updatedAt = Date.now();
    }
  })();

  return getVisionSetupState();
}

export async function getVisionEngineStatus() {
  const [onnxCached, hw] = await Promise.all([
    areLocalVisionModelsCached(),
    detectHardwareCapabilities(),
  ]);

  const externalConfigured = isExternalVisionConfigured();
  const mode = externalConfigured
    ? 'external-vision-api'
    : hw.gpuVisionReady
    ? 'python-gpu'
    : 'local-onnx';

  const gdModelName = hw.gpuVisionReady
    ? hw.recommendedDetectionModel
    : GROUNDING_DINO_MODEL_ID;
  const samModelName = hw.gpuVisionReady
    ? hw.recommendedSamModel
    : SLIM_SAM_MODEL_ID;

  const isSam3Gpu =
    hw.gpuVisionReady && samModelName.toLowerCase().includes('sam3');

  const engine = externalConfigured
    ? 'External SAM / Grounding DINO / Detic API'
    : hw.gpuVisionReady
    ? isSam3Gpu
      ? `${hw.gpuName || hw.device.toUpperCase()} · SAM 3 (${samModelName})`
      : `${hw.gpuName || hw.device.toUpperCase()} · ${gdModelName.split('/').pop()} + ${samModelName}`
    : 'CPU ONNX · Grounding DINO Tiny + SlimSAM';

  const modelsCached = externalConfigured
    ? true
    : hw.gpuVisionReady
    ? isSam3Gpu
      ? hw.gpuModelsCached.sam
      : hw.gpuModelsCached.gdino
    : onnxCached;

  return {
    mode,
    engine,
    detectionModel: gdModelName,
    segmentationModel: samModelName,
    modelsCached,
    onnxModelsCached: onnxCached,
    gpuModelsCached: hw.gpuModelsCached,
    preparing: Boolean(prepareInFlight) || setupState.preparingModels,
    llmUsed: false,
    gpuAvailable: hw.cudaAvailable || hw.mpsAvailable,
    gpuVisionReady: hw.gpuVisionReady,
    yoloTrainReady: hw.yoloTrainReady,
    device: hw.device,
    gpuName: hw.gpuName,
    vramGb: hw.vramGb,
    pythonAvailable: hw.pythonAvailable,
    pythonBin: hw.pythonBin,
    pythonVersion: hw.pythonVersion,
    transformersAvailable: hw.transformersAvailable,
    ultralyticsAvailable: hw.ultralyticsAvailable,
    cv2Available: hw.cv2Available,
    recommendedSetupCommand: 'npm run setup:gpu',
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

export function prepareVisionModels(needSam = true): Promise<{ ok: boolean; cached: boolean }> {
  if (prepareInFlight) return prepareInFlight;
  prepareInFlight = enqueueVisionJob(async () => {
    const hw = await detectHardwareCapabilities();
    if (hw.gpuVisionReady && hw.pythonBin) {
      const resp = await gpuDaemon.sendCommand<{ ok: boolean; cached: boolean }>(
        hw.pythonBin,
        { cmd: 'prepare', need_sam: needSam },
        420_000
      );
      return { ok: Boolean(resp.ok), cached: Boolean(resp.cached) };
    }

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
  threshold: number;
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
      threshold: params.threshold,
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
  threshold?: number;
  device?: 'auto' | 'cpu' | 'gpu';
}): Promise<BatchAutodistillResult[]> {
  const { images, classes, taskType, baseModel } = params;
  const devicePref: 'auto' | 'cpu' | 'gpu' =
    params.device === 'cpu' || params.device === 'gpu' ? params.device : 'auto';
  const threshold = Math.max(0.12, Math.min(0.85, Number(params.threshold ?? 0.28)));
  if (classes.length === 0) {
    throw new Error('At least one target class and prompt is required for Autodistill.');
  }
  if (images.length === 0) {
    return [];
  }

  // 1. External vision worker override if configured (unless forced CPU)
  if (devicePref !== 'cpu' && isExternalVisionConfigured()) {
    const out: BatchAutodistillResult[] = [];
    for (const img of images) {
      const detections = await runViaExternalVisionApi({
        imageBuffer: img.imageBuffer,
        mimeType: img.mimeType,
        classes,
        taskType,
        baseModel,
        threshold,
      });
      out.push({
        imageId: img.imageId,
        detections,
        engine: `External Vision API (${baseModel})`,
      });
    }
    return out;
  }

  const needsSamMasks = shouldRunSamMasks(taskType, baseModel);

  return enqueueVisionJob(async () => {
    const batchId = crypto.randomUUID();
    const imgDir = path.resolve(VISION_TEMP_ROOT, `batch-${batchId}`);
    if (!imgDir.startsWith(VISION_TEMP_ROOT + path.sep)) {
      throw new Error('Invalid vision batch directory');
    }
    await fs.mkdir(imgDir, { recursive: true });

    try {
      const hw = await detectHardwareCapabilities();
      if (devicePref === 'gpu') {
        if (!hw.cudaAvailable && !hw.mpsAvailable) {
          throw new Error(
            'GPU inference requested, but CUDA/MPS GPU is not available on this host. Switch inference device to Auto or CPU.'
          );
        }
        if (!hw.gpuVisionReady || !hw.pythonBin) {
          throw new Error(
            'GPU inference requested, but Python GPU vision runtime (PyTorch/Transformers/Ultralytics) is not ready.'
          );
        }
      }
      const useGpuDaemon =
        devicePref !== 'cpu' && hw.gpuVisionReady && Boolean(hw.pythonBin);
      const maxDim = useGpuDaemon ? 1536 : 1024;

      const workerImages: Array<{ imageId: string; filePath: string }> = [];
      for (const item of images) {
        const safeId = item.imageId.replace(/[^a-zA-Z0-9_-]/g, '');
        const filePath = path.resolve(imgDir, `${safeId}.jpg`);
        if (!filePath.startsWith(imgDir + path.sep)) {
          throw new Error('Invalid temporary image path');
        }
        const normalizedJpeg = await sharp(item.imageBuffer)
          .rotate()
          .resize(maxDim, maxDim, { fit: 'inside', withoutEnlargement: true })
          .jpeg({ quality: 94 })
          .toBuffer();
        await fs.writeFile(filePath, normalizedJpeg);
        workerImages.push({ imageId: item.imageId, filePath });
      }

      // 2. Python CUDA / MPS GPU Daemon (Grounding DINO Base + Ultralytics SAM 2.1)
      if (useGpuDaemon && hw.pythonBin) {
        try {
          const gpuResp = await gpuDaemon.sendCommand<{
            ok: boolean;
            engine: string;
            results: Array<{
              imageId: string;
              detections: AutodistillDetection[];
            }>;
          }>(hw.pythonBin, {
            cmd: 'infer',
            images: workerImages,
            classes: classes.map((c) => ({
              name: c.name,
              prompt: c.prompt || c.name,
            })),
            need_masks: needsSamMasks,
            base_model: baseModel,
            threshold,
          });

          if (gpuResp.ok && Array.isArray(gpuResp.results)) {
            return gpuResp.results.map((r) => ({
              imageId: r.imageId,
              engine: gpuResp.engine,
              detections: r.detections || [],
            }));
          }
        } catch (gpuErr) {
          console.warn(
            '[Autodistill] Python GPU daemon failed, falling back to CPU ONNX:',
            gpuErr instanceof Error ? gpuErr.message : gpuErr
          );
        }
      }

      // 3. Built-in local CPU ONNX fallback
      // Stage 1: Grounding DINO (zero-shot bounding boxes)
      const gdDetections = await runWorkerProcess<WorkerImageDetections[]>({
        mode: 'detect',
        classes: classes.map((c) => ({
          name: c.name,
          prompt: c.prompt || c.name,
        })),
        images: workerImages,
        threshold,
      });

      // Object Detection stops here — NEVER runs SAM!
      if (!needsSamMasks) {
        return gdDetections.map((d) => ({
          imageId: d.imageId,
          engine: 'Grounding DINO (CPU ONNX)',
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

      // Stage 2: SlimSAM mask decoder (Instance Segmentation only)
      const segmented = await runWorkerProcess<WorkerImageResult[]>({
        mode: 'segment',
        images: workerImages,
        detectionsByImage: gdDetections,
      });

      return segmented.map((s) => ({
        imageId: s.imageId,
        engine: 'Grounding DINO + SlimSAM (CPU ONNX)',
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
  threshold?: number;
  device?: 'auto' | 'cpu' | 'gpu';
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
    threshold: params.threshold,
    device: params.device,
  });
  return results[0]?.detections || [];
}
