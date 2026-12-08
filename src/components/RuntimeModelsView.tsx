import { useEffect, useRef, useState, type FormEvent } from 'react';
import {
  Cpu,
  Download,
  Loader2,
  Play,
  RefreshCw,
  CheckCircle2,
  AlertCircle,
  Save,
  UploadCloud,
  Terminal,
  Package,
  Clock,
  ExternalLink,
  ShieldCheck,
} from 'lucide-react';
import { apiFetch } from '../lib/api';
import type {
  VisionEngineStatus,
  RuntimeConfigSnapshot,
  HardwareCapabilitiesSnapshot,
  VisionSetupStatus,
  PolygonPoint,
  HuggingFaceAccessStatus,
} from '../types';

interface SelfTestResult {
  ok: boolean;
  engine: string;
  mode: string;
  device: string;
  taskType: string;
  prompt: string;
  imageSource: string;
  latencyMs: number;
  previewBase64: string;
  detections: Array<{
    className: string;
    x: number;
    y: number;
    w: number;
    h: number;
    points: PolygonPoint[];
    confidence: number;
  }>;
}

const GDINO_PRESETS = [
  'IDEA-Research/grounding-dino-base',
  'IDEA-Research/grounding-dino-tiny',
];

const SAM_PRESETS = [
  'auto',
  'facebook/sam3',
  'sam3.pt',
  'sam3.1_multiplex.pt',
  'sam2.1_l.pt',
  'sam2.1_b.pt',
  'sam2.1_s.pt',
  'sam2.1_t.pt',
  'sam_l.pt',
  'sam_b.pt',
];

export function RuntimeModelsView() {
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [status, setStatus] = useState<VisionEngineStatus | null>(null);
  const [hardware, setHardware] = useState<HardwareCapabilitiesSnapshot | null>(null);
  const [setup, setSetup] = useState<VisionSetupStatus | null>(null);

  // Editable config fields
  const [pythonBin, setPythonBin] = useState('');
  const [visionDevice, setVisionDevice] = useState<'auto' | 'cuda' | 'mps' | 'cpu'>('auto');
  const [gdinoModel, setGdinoModel] = useState('IDEA-Research/grounding-dino-base');
  const [samModel, setSamModel] = useState('auto');
  const [hfToken, setHfToken] = useState('');
  const [hasHfToken, setHasHfToken] = useState(false);
  const [visionApiUrl, setVisionApiUrl] = useState('');
  const [visionApiToken, setVisionApiToken] = useState('');
  const [hasToken, setHasToken] = useState(false);
  const [savingConfig, setSavingConfig] = useState(false);
  const [configMsg, setConfigMsg] = useState<string | null>(null);
  const [configErr, setConfigErr] = useState<string | null>(null);

  const [checkingHfAccess, setCheckingHfAccess] = useState(false);
  const [hfAccess, setHfAccess] = useState<HuggingFaceAccessStatus | null>(null);
  const [hfAccessErr, setHfAccessErr] = useState<string | null>(null);

  const [actionErr, setActionErr] = useState<string | null>(null);

  // Self-test state
  const testFileRef = useRef<HTMLInputElement | null>(null);
  const [testTaskType, setTestTaskType] = useState<'object-detection' | 'instance-segmentation'>('object-detection');
  const [testPrompt, setTestPrompt] = useState('object');
  const [testThreshold, setTestThreshold] = useState(0.25);
  const [customTestImage, setCustomTestImage] = useState<string | null>(null);
  const [customTestName, setCustomTestName] = useState<string | null>(null);
  const [testing, setTesting] = useState(false);
  const [testErr, setTestErr] = useState<string | null>(null);
  const [testResult, setTestResult] = useState<SelfTestResult | null>(null);

  async function loadRuntime(forceProbe = false) {
    if (forceProbe) setRefreshing(true);
    try {
      const res = await apiFetch<{
        config: RuntimeConfigSnapshot;
        status: VisionEngineStatus;
        setup: VisionSetupStatus;
        hardware: HardwareCapabilitiesSnapshot;
      }>(`/api/vision/runtime${forceProbe ? '?refresh=1' : ''}`);

      setStatus(res.status);
      setHardware(res.hardware);
      setSetup(res.setup);
      setPythonBin(res.config.pythonBin);
      setVisionDevice(res.config.visionDevice);
      setGdinoModel(res.config.gdinoModel);
      setSamModel(res.config.samModel);
      setVisionApiUrl(res.config.visionApiUrl);
      setHasToken(res.config.hasVisionApiToken);
      const tokenConfigured = Boolean(res.config.hasHfToken);
      setHasHfToken(tokenConfigured);
      if (tokenConfigured) {
        void handleCheckHfAccess('');
      }
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }

  async function handleCheckHfAccess(overrideToken?: string) {
    setCheckingHfAccess(true);
    setHfAccessErr(null);
    try {
      const candidate =
        overrideToken !== undefined ? overrideToken.trim() : hfToken.trim();
      const res = await apiFetch<HuggingFaceAccessStatus>('/api/vision/hf-access', {
        method: 'POST',
        body: JSON.stringify({
          hfToken: candidate || undefined,
        }),
      });
      setHfAccess(res);
    } catch (err) {
      setHfAccessErr(
        err instanceof Error
          ? err.message
          : 'Failed to check Hugging Face gated repo status'
      );
    } finally {
      setCheckingHfAccess(false);
    }
  }

  useEffect(() => {
    void loadRuntime(false);
  }, []);

  // Poll live installation / model download logs while active
  useEffect(() => {
    if (!setup || (!setup.installingDeps && !setup.preparingModels)) return;
    const timer = window.setInterval(() => {
      apiFetch<{ setup: VisionSetupStatus; status: VisionEngineStatus }>(
        '/api/vision/setup-status'
      )
        .then((res) => {
          setSetup(res.setup);
          setStatus(res.status);
          if (!res.setup.installingDeps && !res.setup.preparingModels) {
            void loadRuntime(true);
          }
        })
        .catch(() => {});
    }, 1200);
    return () => window.clearInterval(timer);
  }, [setup?.installingDeps, setup?.preparingModels]);

  async function handleSaveConfig(e: FormEvent) {
    e.preventDefault();
    setSavingConfig(true);
    setConfigErr(null);
    setConfigMsg(null);
    try {
      const res = await apiFetch<{
        ok: boolean;
        config: RuntimeConfigSnapshot;
        status: VisionEngineStatus;
        hardware: HardwareCapabilitiesSnapshot;
      }>('/api/vision/runtime', {
        method: 'PUT',
        body: JSON.stringify({
          pythonBin,
          visionDevice,
          gdinoModel,
          samModel,
          visionApiUrl,
          visionApiToken: visionApiToken || undefined,
          hfToken: hfToken || undefined,
        }),
      });
      setStatus(res.status);
      setHardware(res.hardware);
      setHasToken(res.config.hasVisionApiToken);
      const tokenConfigured = Boolean(res.config.hasHfToken);
      setHasHfToken(tokenConfigured);
      setVisionApiToken('');
      setHfToken('');
      setConfigMsg('Runtime configuration saved and hardware re-probed.');
      if (tokenConfigured) {
        void handleCheckHfAccess('');
      }
    } catch (err) {
      setConfigErr(
        err instanceof Error ? err.message : 'Failed to save runtime settings'
      );
    } finally {
      setSavingConfig(false);
    }
  }

  async function handleClearApiToken() {
    setSavingConfig(true);
    setConfigErr(null);
    try {
      const res = await apiFetch<{
        config: RuntimeConfigSnapshot;
        status: VisionEngineStatus;
        hardware: HardwareCapabilitiesSnapshot;
      }>('/api/vision/runtime', {
        method: 'PUT',
        body: JSON.stringify({ clearVisionApiToken: true }),
      });
      setHasToken(res.config.hasVisionApiToken);
      setStatus(res.status);
      setHardware(res.hardware);
      setConfigMsg('Cleared external Vision API token.');
    } catch (err) {
      setConfigErr(err instanceof Error ? err.message : 'Failed to clear token');
    } finally {
      setSavingConfig(false);
    }
  }

  async function handleClearHfToken() {
    setSavingConfig(true);
    setConfigErr(null);
    try {
      const res = await apiFetch<{
        config: RuntimeConfigSnapshot;
        status: VisionEngineStatus;
        hardware: HardwareCapabilitiesSnapshot;
      }>('/api/vision/runtime', {
        method: 'PUT',
        body: JSON.stringify({ clearHfToken: true }),
      });
      setHasHfToken(Boolean(res.config.hasHfToken));
      setStatus(res.status);
      setHardware(res.hardware);
      setConfigMsg('Cleared Hugging Face token.');
      setHfAccess(null);
    } catch (err) {
      setConfigErr(err instanceof Error ? err.message : 'Failed to clear HF token');
    } finally {
      setSavingConfig(false);
    }
  }

  async function handleInstallDeps() {
    setActionErr(null);
    try {
      const res = await apiFetch<{ ok: boolean; setup: VisionSetupStatus }>(
        '/api/vision/install-deps',
        { method: 'POST', body: JSON.stringify({}) }
      );
      setSetup(res.setup);
    } catch (err) {
      setActionErr(
        err instanceof Error ? err.message : 'Failed to start dependency install'
      );
    }
  }

  async function handlePrepareModels(target: 'auto' | 'gpu' | 'onnx', needSam: boolean) {
    setActionErr(null);
    setConfigErr(null);
    try {
      // Save any pending runtime settings (including SAM_MODEL & HF_TOKEN) before starting download
      const saveRes = await apiFetch<{
        ok: boolean;
        config: RuntimeConfigSnapshot;
        status: VisionEngineStatus;
        hardware: HardwareCapabilitiesSnapshot;
      }>('/api/vision/runtime', {
        method: 'PUT',
        body: JSON.stringify({
          pythonBin,
          visionDevice,
          gdinoModel,
          samModel,
          visionApiUrl,
          visionApiToken: visionApiToken || undefined,
          hfToken: hfToken || undefined,
        }),
      });
      setStatus(saveRes.status);
      setHardware(saveRes.hardware);
      setHasToken(saveRes.config.hasVisionApiToken);
      setHasHfToken(Boolean(saveRes.config.hasHfToken));
      if (hfToken) setHfToken('');
      if (visionApiToken) setVisionApiToken('');

      const res = await apiFetch<{ ok: boolean; setup: VisionSetupStatus }>(
        '/api/vision/prepare',
        {
          method: 'POST',
          body: JSON.stringify({ async: true, target, needSam }),
        }
      );
      setSetup(res.setup);
    } catch (err) {
      setActionErr(
        err instanceof Error ? err.message : 'Failed to start model download'
      );
    }
  }

  async function handleRunSelfTest() {
    setTesting(true);
    setTestErr(null);
    try {
      const res = await apiFetch<SelfTestResult>('/api/vision/self-test', {
        method: 'POST',
        body: JSON.stringify({
          taskType: testTaskType,
          prompt: testPrompt.trim() || 'object',
          threshold: testThreshold,
          imageBase64: customTestImage || undefined,
        }),
      });
      setTestResult(res);
    } catch (err) {
      setTestErr(err instanceof Error ? err.message : 'Model self-test failed');
    } finally {
      setTesting(false);
    }
  }

  function handleSelectTestFile(file: File | undefined) {
    if (!file) return;
    setCustomTestName(file.name);
    const reader = new FileReader();
    reader.onload = () => {
      setCustomTestImage(String(reader.result || ''));
    };
    reader.readAsDataURL(file);
  }

  if (loading) {
    return (
      <div className="flex-1 flex items-center justify-center p-12 text-slate-500 text-sm">
        <Loader2 className="w-5 h-5 animate-spin mr-2 text-[#6927FF]" />
        <span>Inspecting Python, GPU & Vision models...</span>
      </div>
    );
  }

  const jobBusy = Boolean(setup?.installingDeps || setup?.preparingModels);

  return (
    <div className="flex-1 overflow-y-auto bg-[#F8FAFC] p-6 lg:p-10">
      <div className="max-w-6xl mx-auto space-y-6">
        {/* Top Header */}
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-6 border-b border-slate-200">
          <div>
            <h1 className="font-display text-2xl font-bold text-slate-900">
              Vision Runtime & Model Manager
            </h1>
            <p className="text-sm text-slate-500 mt-1">
              Prepare & download SAM 3, Grounding DINO, SAM 2.1, or ONNX models, configure GPU/Python runtime, and verify inference health.
            </p>
          </div>

          <button
            type="button"
            onClick={() => loadRuntime(true)}
            disabled={refreshing}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-200 bg-white hover:bg-slate-50 text-slate-700 text-xs font-semibold px-3.5 py-2 transition-colors cursor-pointer self-start"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${refreshing ? 'animate-spin' : ''}`} />
            <span>Re-probe Hardware</span>
          </button>
        </div>

        {/* Detected Hardware & Active Engine Summary */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <div className="rounded-xl border border-slate-200 bg-white p-4">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Active Vision Mode
            </div>
            <div className="font-display text-sm font-bold text-slate-900 mt-1">
              {status?.mode === 'python-gpu'
                ? 'Python CUDA / MPS GPU'
                : status?.mode === 'external-vision-api'
                ? 'External Vision API'
                : 'Built-in CPU ONNX'}
            </div>
            <div className="text-xs text-slate-500 mt-1 truncate">
              {status?.engine}
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-4">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              GPU Accelerator
            </div>
            <div className="font-display text-sm font-bold text-slate-900 mt-1 truncate">
              {hardware?.cudaAvailable || hardware?.mpsAvailable
                ? hardware.gpuName || hardware.device.toUpperCase()
                : 'CPU Only (No CUDA/MPS)'}
            </div>
            <div className="text-xs font-mono text-slate-500 mt-1 tabular-nums">
              {hardware?.vramGb
                ? `${hardware.vramGb} GB VRAM · CUDA ${hardware.cudaVersion || ''}`
                : `${hardware?.cpuCount || 0} CPU cores · ${hardware?.systemRamGb || 0} GB RAM`}
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-4">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Python & Libraries
            </div>
            <div className="font-mono text-xs font-semibold text-slate-900 mt-1 truncate">
              {hardware?.pythonAvailable
                ? `${hardware.pythonBin} (${hardware.pythonVersion})`
                : 'Python not detected'}
            </div>
            <div className="text-xs text-slate-500 mt-1 font-mono">
              torch:{hardware?.torchAvailable ? 'ok' : 'no'} · transformers:{hardware?.transformersAvailable ? 'ok' : 'no'} · yolo:{hardware?.ultralyticsAvailable ? 'ok' : 'no'}
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-4">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Model Cache Status
            </div>
            <div className="font-mono text-xs font-semibold text-slate-900 mt-1">
              GPU GDINO: {hardware?.gpuModelsCached?.gdino ? 'Cached' : 'Not cached'} · SAM: {hardware?.gpuModelsCached?.sam ? 'Cached' : 'Not cached'}
            </div>
            <div className="text-xs font-mono text-slate-500 mt-1">
              CPU ONNX: {status?.onnxModelsCached ? 'Cached' : 'Not cached'}
            </div>
          </div>
        </div>

        {/* Section 1: Prepare & Download Dependencies + Models */}
        <div className="rounded-xl border border-slate-200 bg-white p-6 space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div>
              <h2 className="font-display text-base font-bold text-slate-900">
                Prepare & Download Runtime & Models
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Install PyTorch/Transformers/Ultralytics packages and pre-download Grounding DINO & SAM weights directly from the app.
              </p>
            </div>
            {setup?.lastStatus === 'completed' && !jobBusy && (
              <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#0EA5A4]">
                <CheckCircle2 className="w-4 h-4" />
                <span>{setup.lastMessage}</span>
              </span>
            )}
          </div>

          {actionErr && (
            <div className="rounded-lg border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs text-red-700">
              {actionErr}
            </div>
          )}

          {setup?.lastStatus === 'failed' && setup.lastError && (
            <div className="rounded-lg border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs text-red-700">
              {setup.lastError}
            </div>
          )}

          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={handleInstallDeps}
              disabled={jobBusy || !hardware?.pythonAvailable}
              className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white hover:bg-slate-50 disabled:opacity-50 text-slate-800 text-xs font-semibold px-4 py-2.5 transition-colors cursor-pointer"
            >
              {setup?.installingDeps ? (
                <Loader2 className="w-4 h-4 animate-spin text-[#6927FF]" />
              ) : (
                <Package className="w-4 h-4 text-[#6927FF]" />
              )}
              <span>Install GPU Python Deps (pip)</span>
            </button>

            <button
              type="button"
              onClick={() => handlePrepareModels('gpu', false)}
              disabled={jobBusy || !hardware?.transformersAvailable}
              className="inline-flex items-center gap-2 rounded-lg border border-[#6927FF]/40 bg-[#F5F3FF] hover:bg-[#EDE9FE] disabled:opacity-50 text-[#5B21B6] text-xs font-semibold px-4 py-2.5 transition-colors cursor-pointer"
            >
              {setup?.preparingModels && setup.activeTask === 'prepare-gpu' ? (
                <Loader2 className="w-4 h-4 animate-spin" />
              ) : (
                <Download className="w-4 h-4" />
              )}
              <span>Download GPU Grounding DINO Only</span>
            </button>

            <button
              type="button"
              onClick={() => handlePrepareModels('gpu', true)}
              disabled={jobBusy || !hardware?.transformersAvailable}
              className="inline-flex items-center gap-2 rounded-lg bg-[#6927FF] hover:bg-[#571CE0] disabled:opacity-50 text-white text-xs font-semibold px-4 py-2.5 transition-colors cursor-pointer"
            >
              {setup?.preparingModels && setup.activeTask === 'prepare-gpu' ? (
                <Loader2 className="w-4 h-4 animate-spin" />
              ) : (
                <Download className="w-4 h-4" />
              )}
              <span>
                {samModel.toLowerCase().includes('sam3')
                  ? 'Download GPU SAM 3'
                  : 'Download GPU GDINO + SAM'}
              </span>
            </button>

            <button
              type="button"
              onClick={() => handlePrepareModels('onnx', true)}
              disabled={jobBusy}
              className="inline-flex items-center gap-2 rounded-lg border border-slate-200 bg-slate-50 hover:bg-slate-100 disabled:opacity-50 text-slate-700 text-xs font-semibold px-4 py-2.5 transition-colors cursor-pointer"
            >
              {setup?.preparingModels && setup.activeTask === 'prepare-onnx' ? (
                <Loader2 className="w-4 h-4 animate-spin text-[#0EA5A4]" />
              ) : (
                <Cpu className="w-4 h-4 text-[#0EA5A4]" />
              )}
              <span>Prepare CPU ONNX Fallback</span>
            </button>
          </div>

          {setup && setup.logs.length > 0 && (
            <div className="rounded-lg bg-[#130F26] text-slate-200 p-3.5 font-mono text-[11px] max-h-48 overflow-y-auto space-y-1">
              <div className="flex items-center gap-1.5 text-slate-400 pb-1 border-b border-white/10 mb-1.5">
                <Terminal className="w-3.5 h-3.5" />
                <span>Setup & Download Output</span>
              </div>
              {setup.logs.map((line, idx) => (
                <div key={idx} className="break-all leading-relaxed">
                  {line}
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Grid: Config Form + Live Self-Test */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Left: Runtime Env Configuration */}
          <form
            onSubmit={handleSaveConfig}
            className="lg:col-span-6 rounded-xl border border-slate-200 bg-white p-6 space-y-4"
          >
            <div className="flex items-center justify-between gap-3 pb-3 border-b border-slate-100">
              <div>
                <h2 className="font-display text-base font-bold text-slate-900">
                  Runtime & Endpoint Configuration
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Overrides take effect immediately without restarting the server.
                </p>
              </div>
              <button
                type="submit"
                disabled={savingConfig}
                className="inline-flex items-center gap-1.5 rounded-lg bg-[#6927FF] hover:bg-[#571CE0] disabled:opacity-60 text-white text-xs font-semibold px-4 py-2 cursor-pointer"
              >
                {savingConfig ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Save className="w-3.5 h-3.5" />
                )}
                <span>Save & Apply</span>
              </button>
            </div>

            {configErr && (
              <div className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
                {configErr}
              </div>
            )}
            {configMsg && (
              <div className="rounded-lg border border-teal-200 bg-teal-50 px-3 py-2 text-xs text-teal-800">
                {configMsg}
              </div>
            )}

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1">
                  PYTHON_BIN
                </label>
                <input
                  type="text"
                  value={pythonBin}
                  onChange={(e) => setPythonBin(e.target.value)}
                  placeholder="Auto (.venv / python3 / python)"
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs font-mono focus:border-[#6927FF] focus:outline-none"
                />
                <p className="text-[11px] text-slate-500 mt-1">
                  Path ke Python environment yang memiliki PyTorch/CUDA. Kosongkan untuk auto-detect.
                </p>
              </div>

              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1">
                  VISION_DEVICE
                </label>
                <select
                  value={visionDevice}
                  onChange={(e) =>
                    setVisionDevice(e.target.value as 'auto' | 'cuda' | 'mps' | 'cpu')
                  }
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs font-mono bg-white focus:border-[#6927FF] focus:outline-none"
                >
                  <option value="auto">auto (GPU CUDA/MPS if available)</option>
                  <option value="cuda">cuda (NVIDIA GPU)</option>
                  <option value="mps">mps (Apple Silicon)</option>
                  <option value="cpu">cpu (Force CPU ONNX)</option>
                </select>
                <p className="text-[11px] text-slate-500 mt-1">
                  Menentukan perangkat eksekusi model (otomatis pilih GPU jika tersedia).
                </p>
              </div>
            </div>

            <div>
              <label className="block text-xs font-semibold text-slate-700 mb-1">
                GDINO_MODEL (Zero-Shot Object Detector)
              </label>
              <div className="flex gap-2">
                <input
                  type="text"
                  list="gdino-presets"
                  value={gdinoModel}
                  onChange={(e) => setGdinoModel(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs font-mono focus:border-[#6927FF] focus:outline-none"
                />
                <datalist id="gdino-presets">
                  {GDINO_PRESETS.map((m) => (
                    <option key={m} value={m} />
                  ))}
                </datalist>
              </div>
              <p className="text-[11px] text-slate-500 mt-1">
                HuggingFace Grounding DINO checkpoint untuk mode GPU PyTorch.
              </p>
            </div>

            <div>
              <label className="block text-xs font-semibold text-slate-700 mb-1">
                SAM_MODEL (Instance Segmentation Mask Model)
              </label>
              <select
                value={SAM_PRESETS.includes(samModel) ? samModel : 'auto'}
                onChange={(e) => setSamModel(e.target.value)}
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs font-mono bg-white focus:border-[#6927FF] focus:outline-none"
              >
                <option value="auto">auto (sam2.1_l.pt on VRAM ≥ 4GB / MPS; ~2–4 GB VRAM)</option>
                <option value="facebook/sam3">facebook/sam3 (SAM 3 · Open-Vocab Concept + Mask · ~4 GB FP16)</option>
                <option value="sam3.pt">sam3.pt (SAM 3 Ultralytics · Concept + Box Masks · ~4 GB FP16)</option>
                <option value="sam3.1_multiplex.pt">sam3.1_multiplex.pt (SAM 3.1 Ultralytics · Multiplex)</option>
                <option value="sam2.1_l.pt">sam2.1_l.pt (SAM 2.1 Large · ~2–4 GB VRAM, no token)</option>
                <option value="sam2.1_b.pt">sam2.1_b.pt (SAM 2.1 Base+ · ~1.5–2.5 GB VRAM)</option>
                <option value="sam2.1_s.pt">sam2.1_s.pt (SAM 2.1 Small · fast)</option>
                <option value="sam2.1_t.pt">sam2.1_t.pt (SAM 2.1 Tiny · lightweight)</option>
                <option value="sam_l.pt">sam_l.pt (SAM 1 ViT-Large)</option>
                <option value="sam_b.pt">sam_b.pt (SAM 1 ViT-Base)</option>
              </select>
              <p className="text-[11px] text-slate-500 mt-1">
                SAM 3 (FP16 ~4 GB VRAM, muat di Colab T4 15GB & GPU ≥ 6GB) menjalankan Promptable Concept Segmentation langsung dari prompt kelas. SAM 2.1 Large (~2–4 GB VRAM) berjalan tanpa token HF.
              </p>
            </div>

            <div>
              <div className="flex items-center justify-between mb-1">
                <label className="text-xs font-semibold text-slate-700">
                  HF_TOKEN (Optional · Required for Gated SAM 3){' '}
                  {hasHfToken && <span className="text-[#0EA5A4] font-mono">(Configured)</span>}
                </label>
                {hasHfToken && (
                  <button
                    type="button"
                    onClick={handleClearHfToken}
                    className="text-[11px] font-semibold text-red-600 hover:underline cursor-pointer"
                  >
                    Clear HF Token
                  </button>
                )}
              </div>
              <div className="flex flex-col sm:flex-row gap-2">
                <input
                  type="password"
                  value={hfToken}
                  onChange={(e) => setHfToken(e.target.value)}
                  placeholder={
                    hasHfToken
                      ? '•••••••• (leave blank to keep existing)'
                      : 'hf_... (hanya perlu jika download facebook/sam3 atau sam3.pt)'
                  }
                  className="flex-1 rounded-lg border border-slate-300 px-3 py-2 text-xs font-mono focus:border-[#6927FF] focus:outline-none"
                />
                <button
                  type="button"
                  onClick={() => handleCheckHfAccess()}
                  disabled={checkingHfAccess}
                  className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-slate-300 bg-white hover:bg-slate-50 disabled:opacity-60 text-slate-800 text-xs font-semibold px-3 py-2 transition-colors cursor-pointer shrink-0"
                >
                  {checkingHfAccess ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin text-[#6927FF]" />
                  ) : (
                    <ShieldCheck className="w-3.5 h-3.5 text-[#6927FF]" />
                  )}
                  <span>Check SAM 3 / 3.1 Status</span>
                </button>
              </div>

              {hfAccessErr && (
                <div className="mt-2 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-[11px] text-red-700">
                  {hfAccessErr}
                </div>
              )}

              {hfAccess && (
                <div className="mt-2.5 rounded-lg border border-slate-200 bg-slate-50 p-3 space-y-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-slate-200/80 text-xs">
                    <div className="flex items-center gap-1.5 font-semibold">
                      {!hfAccess.hasToken ? (
                        <>
                          <AlertCircle className="w-3.5 h-3.5 text-slate-500" />
                          <span className="text-slate-700">HF Token belum diatur</span>
                        </>
                      ) : hfAccess.tokenValid ? (
                        <>
                          <CheckCircle2 className="w-3.5 h-3.5 text-[#0EA5A4]" />
                          <span className="text-slate-900">
                            Token Valid{hfAccess.username ? ` (@${hfAccess.username})` : ''}
                          </span>
                        </>
                      ) : (
                        <>
                          <AlertCircle className="w-3.5 h-3.5 text-red-600" />
                          <span className="text-red-700">HF Token Invalid (401)</span>
                        </>
                      )}
                    </div>
                    <div className="flex items-center gap-2 text-[11px] text-slate-500 font-mono">
                      <span>
                        src:{' '}
                        {hfAccess.tokenSource === 'input'
                          ? 'input'
                          : hfAccess.tokenSource === 'config'
                          ? 'saved'
                          : hfAccess.tokenSource === 'cli_cache'
                          ? 'hf-cli'
                          : 'none'}
                      </span>
                      <a
                        href="https://huggingface.co/settings/gated-repos"
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex items-center gap-1 text-[#6927FF] hover:underline font-sans font-semibold"
                      >
                        <span>HF Gated Status</span>
                        <ExternalLink className="w-3 h-3" />
                      </a>
                    </div>
                  </div>

                  {hfAccess.tokenValid && hfAccess.canReadGatedRepos === false && (
                    <div className="rounded border border-amber-300 bg-amber-50 px-2.5 py-2 text-[11px] text-amber-900">
                      Token fine-grained kamu belum mengaktifkan izin{' '}
                      <b>Read access to contents of all public gated repos</b>. Aktifkan di{' '}
                      <a
                        href="https://huggingface.co/settings/tokens"
                        target="_blank"
                        rel="noreferrer"
                        className="underline font-semibold"
                      >
                        HF Tokens
                      </a>{' '}
                      atau gunakan token Read klasik.
                    </div>
                  )}

                  <div className="space-y-1.5">
                    {hfAccess.repos.map((repo) => {
                      const isApproved = repo.status === 'approved';
                      const isPending = repo.status === 'pending_or_restricted';
                      return (
                        <div
                          key={repo.repoId}
                          className="rounded border border-slate-200 bg-white px-2.5 py-2 text-xs"
                        >
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <div className="flex items-center gap-2 min-w-0">
                              <a
                                href={repo.url}
                                target="_blank"
                                rel="noreferrer"
                                className="font-mono font-semibold text-slate-900 hover:text-[#6927FF] hover:underline truncate"
                              >
                                {repo.repoId}
                              </a>
                              <span className="text-[11px] font-mono text-slate-400">
                                ({repo.fileChecked})
                              </span>
                            </div>

                            <div className="flex items-center gap-1.5 font-mono text-[11px] font-bold shrink-0">
                              {isApproved ? (
                                <span className="inline-flex items-center gap-1 text-[#0EA5A4]">
                                  <CheckCircle2 className="w-3.5 h-3.5" />
                                  <span>APPROVED</span>
                                </span>
                              ) : isPending ? (
                                <span className="inline-flex items-center gap-1 text-amber-600">
                                  <Clock className="w-3.5 h-3.5" />
                                  <span>PENDING / RESTRICTED</span>
                                </span>
                              ) : (
                                <span className="inline-flex items-center gap-1 text-red-600">
                                  <AlertCircle className="w-3.5 h-3.5" />
                                  <span>
                                    {repo.status === 'no_token'
                                      ? 'NO TOKEN'
                                      : repo.status === 'invalid_token'
                                      ? 'INVALID TOKEN'
                                      : 'ERROR'}
                                  </span>
                                </span>
                              )}
                            </div>
                          </div>
                          <div className="text-[11px] text-slate-600 mt-1">
                            {repo.message}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              <p className="text-[11px] text-slate-500 mt-1.5">
                Meta membatasi repo SAM 3 / SAM 3.1 sebagai <b>gated model</b>. Ajukan &amp; pantau persetujuan di{' '}
                <a
                  href="https://huggingface.co/facebook/sam3"
                  target="_blank"
                  rel="noreferrer"
                  className="text-[#6927FF] underline"
                >
                  facebook/sam3
                </a>
                ,{' '}
                <a
                  href="https://huggingface.co/facebook/sam3.1"
                  target="_blank"
                  rel="noreferrer"
                  className="text-[#6927FF] underline"
                >
                  facebook/sam3.1
                </a>
                , atau{' '}
                <a
                  href="https://huggingface.co/settings/gated-repos"
                  target="_blank"
                  rel="noreferrer"
                  className="text-[#6927FF] underline"
                >
                  Gated Repos Status
                </a>
                , lalu buat token Read di{' '}
                <a
                  href="https://huggingface.co/settings/tokens"
                  target="_blank"
                  rel="noreferrer"
                  className="text-[#6927FF] underline"
                >
                  HF Tokens
                </a>
                .
              </p>
            </div>

            <div className="pt-3 border-t border-slate-100 space-y-3">
              <div>
                <div className="text-xs font-semibold text-slate-800">
                  Optional Remote Vision Worker (External GPU Microservice)
                </div>
                <p className="text-[11px] text-slate-500 mt-0.5">
                  Biarkan kosong jika GPU atau CPU berjalan di mesin yang sama dengan aplikasi ini. Isi hanya jika ingin mendelegasikan inferensi ke server GPU eksternal (misal container terpisah di RunPod/Colab/Modal).
                </p>
              </div>

              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1">
                  VISION_API_URL
                </label>
                <input
                  type="url"
                  value={visionApiUrl}
                  onChange={(e) => setVisionApiUrl(e.target.value)}
                  placeholder="https://your-gpu-worker.example.com/infer"
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs font-mono focus:border-[#6927FF] focus:outline-none"
                />
              </div>

              <div>
                <div className="flex items-center justify-between mb-1">
                  <label className="text-xs font-semibold text-slate-700">
                    VISION_API_TOKEN {hasToken && <span className="text-[#0EA5A4] font-mono">(Configured)</span>}
                  </label>
                  {hasToken && (
                    <button
                      type="button"
                      onClick={handleClearApiToken}
                      className="text-[11px] font-semibold text-red-600 hover:underline cursor-pointer"
                    >
                      Clear Token
                    </button>
                  )}
                </div>
                <input
                  type="password"
                  value={visionApiToken}
                  onChange={(e) => setVisionApiToken(e.target.value)}
                  placeholder={hasToken ? '•••••••• (leave blank to keep existing)' : 'Bearer secret token for VISION_API_URL'}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs font-mono focus:border-[#6927FF] focus:outline-none"
                />
              </div>
            </div>
          </form>

          {/* Right: Live Model Self-Test */}
          <div className="lg:col-span-6 rounded-xl border border-slate-200 bg-white p-6 space-y-4">
            <div>
              <h2 className="font-display text-base font-bold text-slate-900">
                Model Verification Self-Test
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Run a real inference check right now to verify Grounding DINO / SAM loads and detects objects cleanly.
              </p>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1">
                  Test Pipeline Mode
                </label>
                <select
                  value={testTaskType}
                  onChange={(e) =>
                    setTestTaskType(
                      e.target.value as 'object-detection' | 'instance-segmentation'
                    )
                  }
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs bg-white focus:border-[#6927FF] focus:outline-none"
                >
                  <option value="object-detection">Object Detection (Grounding DINO only)</option>
                  <option value="instance-segmentation">Instance Segmentation (Grounding DINO + SAM)</option>
                </select>
              </div>

              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1">
                  Target Prompt
                </label>
                <input
                  type="text"
                  value={testPrompt}
                  onChange={(e) => setTestPrompt(e.target.value)}
                  placeholder="e.g. tree trunk, red circle, person"
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs focus:border-[#6927FF] focus:outline-none"
                />
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex-1 min-w-[160px]">
                <div className="flex items-center justify-between text-[11px] font-medium text-slate-600 mb-1">
                  <span>Confidence Threshold</span>
                  <span className="font-mono font-semibold text-[#6927FF]">
                    {testThreshold.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0.15}
                  max={0.65}
                  step={0.05}
                  value={testThreshold}
                  onChange={(e) => setTestThreshold(Number(e.target.value))}
                  className="w-full accent-[#6927FF]"
                />
              </div>

              <input
                ref={testFileRef}
                type="file"
                accept="image/*"
                onChange={(e) => handleSelectTestFile(e.target.files?.[0])}
                className="hidden"
              />

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => testFileRef.current?.click()}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 cursor-pointer"
                >
                  <UploadCloud className="w-3.5 h-3.5" />
                  <span className="max-w-[120px] truncate">
                    {customTestName || 'Optional Image'}
                  </span>
                </button>

                <button
                  type="button"
                  onClick={handleRunSelfTest}
                  disabled={testing || jobBusy}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-[#6927FF] hover:bg-[#571CE0] disabled:opacity-50 text-white text-xs font-semibold px-4 py-2 cursor-pointer"
                >
                  {testing ? (
                    <>
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                      <span>Testing...</span>
                    </>
                  ) : (
                    <>
                      <Play className="w-3.5 h-3.5" />
                      <span>Run Self-Test</span>
                    </>
                  )}
                </button>
              </div>
            </div>

            {testErr && (
              <div className="rounded-lg border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs text-red-700 flex items-start gap-2">
                <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                <span>{testErr}</span>
              </div>
            )}

            {testResult && (
              <div className="space-y-3 pt-2 border-t border-slate-100">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span className="inline-flex items-center gap-1.5 font-semibold text-[#0EA5A4]">
                    <CheckCircle2 className="w-4 h-4" />
                    <span>{testResult.engine}</span>
                  </span>
                  <span className="font-mono text-slate-600 tabular-nums">
                    {testResult.latencyMs} ms · {testResult.detections.length} detections
                  </span>
                </div>

                <div className="text-[11px] text-slate-500">
                  Source: <span className="font-medium text-slate-700">{testResult.imageSource}</span> · Mode:{' '}
                  <span className="font-mono">{testResult.device.toUpperCase()}</span>
                </div>

                <div className="rounded-lg overflow-hidden bg-slate-950 border border-slate-200 max-h-72 flex items-center justify-center">
                  <div className="relative inline-block max-w-full">
                    <img
                      src={testResult.previewBase64}
                      alt="Model self-test output"
                      className="max-h-72 max-w-full w-auto h-auto block"
                    />
                    {testResult.detections.length > 0 && (
                      <svg
                        viewBox="0 0 1 1"
                        preserveAspectRatio="none"
                        className="absolute inset-0 w-full h-full pointer-events-none"
                      >
                        {testResult.detections.map((det, idx) => (
                          <g key={idx}>
                            {testResult.taskType === 'instance-segmentation' &&
                              det.points &&
                              det.points.length >= 3 && (
                                <polygon
                                  points={det.points.map((p) => `${p.x},${p.y}`).join(' ')}
                                  fill="#D4FF00"
                                  fillOpacity={0.35}
                                  stroke="#D4FF00"
                                  strokeWidth={2}
                                  vectorEffect="non-scaling-stroke"
                                />
                              )}
                            <rect
                              x={det.x}
                              y={det.y}
                              width={det.w}
                              height={det.h}
                              fill="transparent"
                              stroke="#D4FF00"
                              strokeWidth={2}
                              vectorEffect="non-scaling-stroke"
                            />
                          </g>
                        ))}
                      </svg>
                    )}
                  </div>
                </div>

                {testResult.detections.length > 0 ? (
                  <div className="rounded-lg border border-slate-200 divide-y divide-slate-100 text-xs">
                    {testResult.detections.map((d, i) => (
                      <div
                        key={i}
                        className="px-3 py-1.5 flex items-center justify-between"
                      >
                        <span className="font-semibold text-slate-800">
                          {d.className} #{i + 1}
                        </span>
                        <span className="font-mono text-[#0EA5A4] tabular-nums">
                          {(d.confidence * 100).toFixed(1)}%
                        </span>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-600">
                    Model ran cleanly without errors, but 0 objects matched prompt "{testResult.prompt}" at threshold {testThreshold.toFixed(2)}. Try lowering threshold or uploading a matching photo.
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
