import fs from 'node:fs/promises';
import path from 'node:path';

export interface RuntimeConfigValues {
  pythonBin: string;
  visionDevice: 'auto' | 'cuda' | 'mps' | 'cpu';
  gdinoModel: string;
  samModel: string;
  visionApiUrl: string;
  visionApiToken: string;
  hfToken: string;
}

export interface RuntimeConfigPublic {
  pythonBin: string;
  visionDevice: 'auto' | 'cuda' | 'mps' | 'cpu';
  gdinoModel: string;
  samModel: string;
  visionApiUrl: string;
  hasVisionApiToken: boolean;
  hasHfToken: boolean;
}

const RUNTIME_CONFIG_PATH = path.resolve(process.cwd(), '.runtime-config.json');

const VALID_DEVICES = new Set(['auto', 'cuda', 'mps', 'cpu']);

function sanitizeString(val: unknown, maxLen = 260): string {
  if (typeof val !== 'string') return '';
  return val.trim().slice(0, maxLen);
}

export function validatePythonBinInput(val: string): string {
  const clean = sanitizeString(val, 260);
  if (!clean) return '';
  if (/[;&|`$<>!?\n\r]/.test(clean)) {
    throw new Error('Invalid characters in PYTHON_BIN path.');
  }
  return clean;
}

export function validateModelIdInput(val: string, fieldName: string): string {
  const clean = sanitizeString(val, 180);
  if (!clean) return '';
  if (!/^[a-zA-Z0-9._:/-]+$/.test(clean)) {
    throw new Error(`Invalid model identifier for ${fieldName}.`);
  }
  return clean;
}

export function validateVisionApiUrl(val: string): string {
  const clean = sanitizeString(val, 400);
  if (!clean) return '';
  let parsed: URL;
  try {
    parsed = new URL(clean);
  } catch {
    throw new Error('VISION_API_URL must be a valid http:// or https:// URL.');
  }
  if (!['http:', 'https:'].includes(parsed.protocol)) {
    throw new Error('VISION_API_URL must use http:// or https://.');
  }
  return clean;
}

function applyConfigToEnv(cfg: Partial<RuntimeConfigValues>): void {
  if (typeof cfg.pythonBin === 'string') {
    if (cfg.pythonBin) process.env.PYTHON_BIN = cfg.pythonBin;
    else delete process.env.PYTHON_BIN;
  }
  if (typeof cfg.visionDevice === 'string') {
    process.env.VISION_DEVICE = cfg.visionDevice || 'auto';
  }
  if (typeof cfg.gdinoModel === 'string') {
    if (cfg.gdinoModel) process.env.GDINO_MODEL = cfg.gdinoModel;
    else delete process.env.GDINO_MODEL;
  }
  if (typeof cfg.samModel === 'string') {
    if (cfg.samModel && cfg.samModel !== 'auto') process.env.SAM_MODEL = cfg.samModel;
    else delete process.env.SAM_MODEL;
  }
  if (typeof cfg.visionApiUrl === 'string') {
    if (cfg.visionApiUrl) process.env.VISION_API_URL = cfg.visionApiUrl;
    else delete process.env.VISION_API_URL;
  }
  if (typeof cfg.visionApiToken === 'string') {
    if (cfg.visionApiToken) process.env.VISION_API_TOKEN = cfg.visionApiToken;
    else delete process.env.VISION_API_TOKEN;
  }
  if (typeof cfg.hfToken === 'string') {
    if (cfg.hfToken) {
      process.env.HF_TOKEN = cfg.hfToken;
      process.env.HUGGINGFACE_HUB_TOKEN = cfg.hfToken;
    } else {
      delete process.env.HF_TOKEN;
      delete process.env.HUGGINGFACE_HUB_TOKEN;
    }
  }
}

export async function loadRuntimeConfigOnBoot(): Promise<void> {
  try {
    const raw = await fs.readFile(RUNTIME_CONFIG_PATH, 'utf-8');
    const parsed = JSON.parse(raw) as Partial<RuntimeConfigValues>;
    applyConfigToEnv(parsed);
  } catch {
    // No saved runtime config yet — use .env / environment defaults
  }
}

export function getPublicRuntimeConfig(): RuntimeConfigPublic {
  const rawDevice = (process.env.VISION_DEVICE || 'auto').trim().toLowerCase();
  const visionDevice = VALID_DEVICES.has(rawDevice)
    ? (rawDevice as RuntimeConfigPublic['visionDevice'])
    : 'auto';

  return {
    pythonBin: (process.env.PYTHON_BIN || '').trim(),
    visionDevice,
    gdinoModel: (
      process.env.GDINO_MODEL || 'IDEA-Research/grounding-dino-base'
    ).trim(),
    samModel: (process.env.SAM_MODEL || 'auto').trim() || 'auto',
    visionApiUrl: (process.env.VISION_API_URL || '').trim(),
    hasVisionApiToken: Boolean((process.env.VISION_API_TOKEN || '').trim()),
    hasHfToken: Boolean(
      (process.env.HF_TOKEN || process.env.HUGGINGFACE_HUB_TOKEN || '').trim()
    ),
  };
}

export async function updateRuntimeConfig(input: {
  pythonBin?: string;
  visionDevice?: string;
  gdinoModel?: string;
  samModel?: string;
  visionApiUrl?: string;
  visionApiToken?: string;
  clearVisionApiToken?: boolean;
  hfToken?: string;
  clearHfToken?: boolean;
}): Promise<RuntimeConfigPublic> {
  let existingToken = (process.env.VISION_API_TOKEN || '').trim();
  let existingHfToken = (
    process.env.HF_TOKEN ||
    process.env.HUGGINGFACE_HUB_TOKEN ||
    ''
  ).trim();
  try {
    const raw = await fs.readFile(RUNTIME_CONFIG_PATH, 'utf-8');
    const parsed = JSON.parse(raw) as Partial<RuntimeConfigValues>;
    if (typeof parsed.visionApiToken === 'string' && parsed.visionApiToken) {
      existingToken = parsed.visionApiToken;
    }
    if (typeof parsed.hfToken === 'string' && parsed.hfToken) {
      existingHfToken = parsed.hfToken;
    }
  } catch {
    // ignore
  }

  const pythonBin =
    input.pythonBin !== undefined
      ? validatePythonBinInput(input.pythonBin)
      : (process.env.PYTHON_BIN || '').trim();

  const rawDev = (
    input.visionDevice !== undefined
      ? input.visionDevice
      : process.env.VISION_DEVICE || 'auto'
  )
    .trim()
    .toLowerCase();
  const visionDevice = VALID_DEVICES.has(rawDev)
    ? (rawDev as RuntimeConfigValues['visionDevice'])
    : 'auto';

  const gdinoModel =
    input.gdinoModel !== undefined
      ? validateModelIdInput(input.gdinoModel, 'GDINO_MODEL') ||
        'IDEA-Research/grounding-dino-base'
      : (process.env.GDINO_MODEL || 'IDEA-Research/grounding-dino-base').trim();

  const samModel =
    input.samModel !== undefined
      ? validateModelIdInput(input.samModel, 'SAM_MODEL') || 'auto'
      : (process.env.SAM_MODEL || 'auto').trim() || 'auto';

  const visionApiUrl =
    input.visionApiUrl !== undefined
      ? validateVisionApiUrl(input.visionApiUrl)
      : (process.env.VISION_API_URL || '').trim();

  let visionApiToken = existingToken;
  if (input.clearVisionApiToken) {
    visionApiToken = '';
  } else if (typeof input.visionApiToken === 'string' && input.visionApiToken.trim()) {
    visionApiToken = input.visionApiToken.trim().slice(0, 500);
  }

  let hfToken = existingHfToken;
  if (input.clearHfToken) {
    hfToken = '';
  } else if (typeof input.hfToken === 'string' && input.hfToken.trim()) {
    hfToken = input.hfToken.trim().slice(0, 500);
  }

  const nextValues: RuntimeConfigValues = {
    pythonBin,
    visionDevice,
    gdinoModel,
    samModel,
    visionApiUrl,
    visionApiToken,
    hfToken,
  };

  await fs.writeFile(
    RUNTIME_CONFIG_PATH,
    JSON.stringify(nextValues, null, 2),
    { encoding: 'utf-8', mode: 0o600 }
  );
  applyConfigToEnv(nextValues);

  return getPublicRuntimeConfig();
}
