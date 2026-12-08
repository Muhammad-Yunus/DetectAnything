import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';

const execFileAsync = promisify(execFile);

export interface HardwareCapabilities {
  checkedAt: number;
  platform: NodeJS.Platform;
  arch: string;
  cpuCount: number;
  systemRamGb: number;
  pythonAvailable: boolean;
  pythonBin: string | null;
  pythonVersion: string | null;
  torchAvailable: boolean;
  cudaAvailable: boolean;
  mpsAvailable: boolean;
  device: 'cuda' | 'mps' | 'cpu';
  gpuCount: number;
  gpuName: string | null;
  vramGb: number | null;
  cudaVersion: string | null;
  transformersAvailable: boolean;
  ultralyticsAvailable: boolean;
  cv2Available: boolean;
  gpuVisionReady: boolean;
  yoloTrainReady: boolean;
  recommendedDetectionModel: string;
  recommendedSamModel: string;
  gpuModelsCached: {
    gdino: boolean;
    sam: boolean;
  };
  probeError: string | null;
}

const CACHE_TTL_MS = 60_000;
let cachedCaps: HardwareCapabilities | null = null;
let inFlightProbe: Promise<HardwareCapabilities> | null = null;

async function fileExists(p: string): Promise<boolean> {
  try {
    await fs.access(p);
    return true;
  } catch {
    return false;
  }
}

async function resolvePythonCandidates(): Promise<string[]> {
  const candidates: string[] = [];
  const envPy = (process.env.PYTHON_BIN || '').trim();
  if (envPy) candidates.push(envPy);

  const cwd = process.cwd();
  const localVenvs = [
    path.resolve(cwd, '.venv/bin/python'),
    path.resolve(cwd, '.venv/bin/python3'),
    path.resolve(cwd, '.venv/Scripts/python.exe'),
    path.resolve(cwd, 'venv/bin/python'),
    path.resolve(cwd, 'venv/Scripts/python.exe'),
  ];

  for (const vp of localVenvs) {
    if (await fileExists(vp)) {
      candidates.push(vp);
    }
  }

  candidates.push('python3', 'python');
  return Array.from(new Set(candidates));
}

const PROBE_SCRIPT = `
import json, sys, os, importlib.util
from pathlib import Path

gd_id = (os.environ.get("GDINO_MODEL") or "IDEA-Research/grounding-dino-base").strip()
sam_env = (os.environ.get("SAM_MODEL") or "").strip()

info = {
  "pythonVersion": sys.version.split()[0],
  "torchAvailable": False,
  "cudaAvailable": False,
  "mpsAvailable": False,
  "gpuCount": 0,
  "gpuName": None,
  "vramGb": None,
  "cudaVersion": None,
  "transformersAvailable": importlib.util.find_spec("transformers") is not None,
  "ultralyticsAvailable": importlib.util.find_spec("ultralytics") is not None,
  "cv2Available": importlib.util.find_spec("cv2") is not None,
  "gdinoCached": False,
  "samCached": False,
}
if importlib.util.find_spec("torch") is not None:
  try:
    import torch
    info["torchAvailable"] = True
    info["cudaAvailable"] = bool(torch.cuda.is_available())
    if info["cudaAvailable"]:
      info["gpuCount"] = int(torch.cuda.device_count())
      props = torch.cuda.get_device_properties(0)
      info["gpuName"] = str(props.name)
      info["vramGb"] = round(float(props.total_memory) / (1024 ** 3), 2)
      info["cudaVersion"] = str(getattr(torch.version, "cuda", None) or "")
    mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
    if mps_backend is not None and bool(mps_backend.is_available()):
      info["mpsAvailable"] = True
  except Exception as e:
    info["torchError"] = str(e)

try:
  hf_home = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface"))
  hub_dir = hf_home / "hub" / ("models--" + gd_id.replace("/", "--"))
  if (hub_dir.exists() and any(hub_dir.rglob("*.safetensors"))) or (hub_dir.exists() and any(hub_dir.rglob("*.bin"))):
    info["gdinoCached"] = True
except Exception:
  pass

try:
  vram = info["vramGb"]
  mps_ok = bool(info["mpsAvailable"])
  hf_home = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface"))
  sam_file = sam_env if (sam_env and sam_env.lower() != "auto") else ("sam2.1_l.pt" if (mps_ok or (vram is not None and vram >= 4.0)) else "sam2.1_b.pt")
  if "/" in sam_file:
    sam_hub = hf_home / "hub" / ("models--" + sam_file.replace("/", "--"))
    if (sam_hub.exists() and any(sam_hub.rglob("*.safetensors"))) or (sam_hub.exists() and any(sam_hub.rglob("*.bin"))) or (sam_hub.exists() and any(sam_hub.rglob("*.pt"))):
      info["samCached"] = True
  elif Path(sam_file).exists():
    info["samCached"] = True
  else:
    for p in [
      Path.cwd() / ".model-cache" / "sam3" / sam_file,
      Path.home() / ".config" / "Ultralytics" / sam_file,
      Path.home() / ".cache" / "ultralytics" / sam_file,
    ]:
      if p.exists():
        info["samCached"] = True
        break
except Exception:
  pass

print(json.dumps(info))
`.trim();

function pickSamModel(vramGb: number | null, mpsAvailable = false): string {
  const override = (process.env.SAM_MODEL || '').trim();
  if (override && override.toLowerCase() !== 'auto') return override;
  if (mpsAvailable || (vramGb !== null && vramGb >= 4)) return 'sam2.1_l.pt';
  return 'sam2.1_b.pt';
}

function pickGdModel(): string {
  const override = (process.env.GDINO_MODEL || '').trim();
  if (override) return override;
  return 'IDEA-Research/grounding-dino-base';
}

async function runProbe(): Promise<HardwareCapabilities> {
  const base: HardwareCapabilities = {
    checkedAt: Date.now(),
    platform: os.platform(),
    arch: os.arch(),
    cpuCount: os.cpus().length,
    systemRamGb: Number((os.totalmem() / 1024 ** 3).toFixed(1)),
    pythonAvailable: false,
    pythonBin: null,
    pythonVersion: null,
    torchAvailable: false,
    cudaAvailable: false,
    mpsAvailable: false,
    device: 'cpu',
    gpuCount: 0,
    gpuName: null,
    vramGb: null,
    cudaVersion: null,
    transformersAvailable: false,
    ultralyticsAvailable: false,
    cv2Available: false,
    gpuVisionReady: false,
    yoloTrainReady: false,
    recommendedDetectionModel: pickGdModel(),
    recommendedSamModel: pickSamModel(null, false),
    gpuModelsCached: { gdino: false, sam: false },
    probeError: null,
  };

  const candidates = await resolvePythonCandidates();
  let lastErr: string | null = null;

  for (const bin of candidates) {
    try {
      const { stdout } = await execFileAsync(bin, ['-c', PROBE_SCRIPT], {
        timeout: 12_000,
        windowsHide: true,
        maxBuffer: 1024 * 1024,
      });

      const line = stdout.trim().split('\n').pop() || '';
      if (!line) continue;
      const parsed = JSON.parse(line) as {
        pythonVersion?: string;
        torchAvailable?: boolean;
        cudaAvailable?: boolean;
        mpsAvailable?: boolean;
        gpuCount?: number;
        gpuName?: string | null;
        vramGb?: number | null;
        cudaVersion?: string | null;
        transformersAvailable?: boolean;
        ultralyticsAvailable?: boolean;
        cv2Available?: boolean;
        gdinoCached?: boolean;
        samCached?: boolean;
      };

      const cudaAvailable = Boolean(parsed.cudaAvailable);
      const mpsAvailable = Boolean(parsed.mpsAvailable);
      const forcedDevice = (process.env.VISION_DEVICE || '').trim().toLowerCase();

      let device: 'cuda' | 'mps' | 'cpu' = 'cpu';
      if (forcedDevice === 'cuda' && cudaAvailable) device = 'cuda';
      else if (forcedDevice === 'mps' && mpsAvailable) device = 'mps';
      else if (forcedDevice === 'cpu') device = 'cpu';
      else if (cudaAvailable) device = 'cuda';
      else if (mpsAvailable) device = 'mps';

      const vramGb = parsed.vramGb ?? null;
      const torchAvailable = Boolean(parsed.torchAvailable);
      const transformersAvailable = Boolean(parsed.transformersAvailable);
      const ultralyticsAvailable = Boolean(parsed.ultralyticsAvailable);
      const cv2Available = Boolean(parsed.cv2Available);

      const hasGpuAccel = device === 'cuda' || device === 'mps';
      const allowCpuPythonVision = process.env.FORCE_PYTHON_VISION === 'true';
      const allowCpuYoloTrain = process.env.FORCE_REAL_YOLO_TRAIN === 'true';

      return {
        ...base,
        pythonAvailable: true,
        pythonBin: bin,
        pythonVersion: parsed.pythonVersion || null,
        torchAvailable,
        cudaAvailable,
        mpsAvailable,
        device,
        gpuCount: parsed.gpuCount || 0,
        gpuName: parsed.gpuName || (mpsAvailable ? 'Apple Silicon GPU (MPS)' : null),
        vramGb,
        cudaVersion: parsed.cudaVersion || null,
        transformersAvailable,
        ultralyticsAvailable,
        cv2Available,
        gpuVisionReady:
          torchAvailable &&
          transformersAvailable &&
          (hasGpuAccel || allowCpuPythonVision),
        yoloTrainReady:
          torchAvailable &&
          ultralyticsAvailable &&
          (hasGpuAccel || allowCpuYoloTrain),
        recommendedDetectionModel: pickGdModel(),
        recommendedSamModel: pickSamModel(vramGb, mpsAvailable),
        gpuModelsCached: {
          gdino: Boolean(parsed.gdinoCached),
          sam: Boolean(parsed.samCached),
        },
        probeError: null,
      };
    } catch (err) {
      lastErr = err instanceof Error ? err.message : String(err);
    }
  }

  return {
    ...base,
    probeError: lastErr,
  };
}

export async function detectHardwareCapabilities(
  forceRefresh = false
): Promise<HardwareCapabilities> {
  if (!forceRefresh && cachedCaps && Date.now() - cachedCaps.checkedAt < CACHE_TTL_MS) {
    return cachedCaps;
  }
  if (inFlightProbe) return inFlightProbe;
  inFlightProbe = runProbe()
    .then((caps) => {
      cachedCaps = caps;
      return caps;
    })
    .finally(() => {
      inFlightProbe = null;
    });
  return inFlightProbe;
}
