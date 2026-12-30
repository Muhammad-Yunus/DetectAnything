import { useEffect, useRef, useState } from 'react';
import {
  Download,
  Copy,
  Check,
  UploadCloud,
  Loader2,
  Play,
  Square,
  Camera,
  Video,
  Cpu,
  Zap,
  Pause,
  Package,
  FileCode2,
  ChevronDown,
  CheckCircle2,
  XCircle,
  StopCircle,
  MinusCircle,
} from 'lucide-react';
import { apiFetch, buildAuthHeaders, getAuthToken } from '../lib/api';
import type {
  Project,
  DatasetVersion,
  TrainingRun,
  PolygonPoint,
  HardwareCapabilitiesSnapshot,
} from '../types';

interface ExportDeployViewProps {
  project: Project;
  versions: DatasetVersion[];
  trainingRuns: TrainingRun[];
  initialVersionId?: string | null;
}

type TestSourceMode = 'upload' | 'webcam' | 'rtsp';
type InferenceDeviceMode = 'auto' | 'cpu' | 'gpu';

interface TestDetectionItem {
  className: string;
  x: number;
  y: number;
  w: number;
  h: number;
  points: PolygonPoint[];
  confidence: number;
}

type StreamQualityPreset = 'fast' | 'balanced' | 'hd';

const STREAM_PRESETS: Record<
  StreamQualityPreset,
  { label: string; maxEdge: number; quality: number; imgsz: number }
> = {
  fast: {
    label: 'Fast 480px (Low Latency / Ngrok)',
    maxEdge: 480,
    quality: 0.58,
    imgsz: 480,
  },
  balanced: {
    label: 'Balanced 640px',
    maxEdge: 640,
    quality: 0.68,
    imgsz: 640,
  },
  hd: {
    label: 'HD 960px',
    maxEdge: 960,
    quality: 0.78,
    imgsz: 640,
  },
};

function encodeBinaryFrame(jpegBuf: ArrayBuffer, seq: number): ArrayBuffer {
  const out = new Uint8Array(16 + jpegBuf.byteLength);
  const view = new DataView(out.buffer);
  out[0] = 0x44; // 'D'
  out[1] = 0x41; // 'A'
  out[2] = 0x46; // 'F'
  out[3] = 0x52; // 'R'
  view.setUint32(4, seq >>> 0, false);
  view.setFloat64(8, Date.now(), false);
  out.set(new Uint8Array(jpegBuf), 16);
  return out.buffer;
}

const EXPORT_FORMATS = ['YOLOv11', 'YOLOv8', 'YOLOv5', 'YOLO-NAS'];

function sanitizeDownloadSegment(raw: string): string {
  return raw
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, '-')
    .replace(/-+/g, '-')
    .replace(/^-+|-+$/g, '');
}

function buildVersionExportBase(
  project: Project,
  version: DatasetVersion | undefined,
  run: TrainingRun | undefined
): string {
  const projectPart = sanitizeDownloadSegment(project.name || project.slug) || 'project';
  if (!version) {
    const modelPart = sanitizeDownloadSegment(run?.targetModel || project.targetModel) || 'yolo';
    return `${projectPart}-${modelPart}`;
  }
  const rawName = (version.name || '').trim();
  const vPrefix = `v${version.versionNumber}`;
  const cleanName = sanitizeDownloadSegment(rawName);
  const versionPart = cleanName
    ? cleanName.startsWith(vPrefix)
      ? cleanName
      : `${vPrefix}-${cleanName}`
    : `${vPrefix}-${sanitizeDownloadSegment(run?.targetModel || project.targetModel) || 'yolo'}`;
  return `${projectPart}-${versionPart}`;
}

function extractFilenameFromHeader(header: string | null): string | null {
  if (!header) return null;
  const utfMatch = header.match(/filename\*=UTF-8''([^;]+)/i);
  if (utfMatch?.[1]) {
    try {
      return decodeURIComponent(utfMatch[1].trim());
    } catch {
      // fallback to quoted match
    }
  }
  const match = header.match(/filename="([^"]+)"/i) || header.match(/filename=([^;]+)/i);
  return match?.[1] ? match[1].trim().replace(/^["']|["']$/g, '') : null;
}

function getLatestRunForVersion(
  runs: TrainingRun[],
  versionId: string
): TrainingRun | undefined {
  let latest: TrainingRun | undefined;
  let latestTs = -1;
  for (const r of runs) {
    if (r.versionId !== versionId) continue;
    const ts = Date.parse(r.startedAt || '') || 0;
    if (!latest || ts >= latestTs) {
      latest = r;
      latestTs = ts;
    }
  }
  return latest;
}

interface VersionStatusMeta {
  shortLabel: string;
  detailLabel: string;
  tone: 'success' | 'running' | 'failed' | 'terminated' | 'idle';
}

function getVersionStatusMeta(run: TrainingRun | undefined): VersionStatusMeta {
  if (!run) {
    return {
      shortLabel: 'No Training',
      detailLabel: 'Belum ada proses training pada versi ini.',
      tone: 'idle',
    };
  }
  if (run.status === 'completed') {
    const mapPct =
      Number.isFinite(run.map50) && run.map50 > 0
        ? ` · mAP50 ${(run.map50 * 100).toFixed(1)}%`
        : '';
    return {
      shortLabel: 'Success',
      detailLabel: `Training selesai (${run.targetModel}${mapPct}). Siap didownload.`,
      tone: 'success',
    };
  }
  if (run.status === 'queued') {
    return {
      shortLabel: 'On Progress · Queued',
      detailLabel: `Menunggu antrean training (${run.targetModel}).`,
      tone: 'running',
    };
  }
  if (
    run.status === 'preprocessing' ||
    run.status === 'augmenting' ||
    run.status === 'training'
  ) {
    const phase =
      run.status === 'preprocessing'
        ? 'Preprocessing'
        : run.status === 'augmenting'
        ? 'Augmenting'
        : `Training ${run.currentEpoch}/${run.totalEpochs}`;
    return {
      shortLabel: `On Progress · ${phase}`,
      detailLabel: `Proses masih berjalan (${run.targetModel} · ${phase}).`,
      tone: 'running',
    };
  }
  if (run.status === 'terminated') {
    return {
      shortLabel: 'Terminated',
      detailLabel: `Training dihentikan manual (${run.targetModel} · epoch ${run.currentEpoch}/${run.totalEpochs}).`,
      tone: 'terminated',
    };
  }
  if (run.failureType === 'server_shutdown') {
    return {
      shortLabel: 'Failed (Shutdown)',
      detailLabel: `Training terhenti karena server shutdown (${run.targetModel} · epoch ${run.currentEpoch}/${run.totalEpochs}).`,
      tone: 'failed',
    };
  }
  return {
    shortLabel: 'Failed',
    detailLabel: `Training gagal (${run.targetModel}${run.errorMessage ? ` · ${run.errorMessage.slice(0, 80)}` : ''}).`,
    tone: 'failed',
  };
}

function getStatusTextClass(tone: VersionStatusMeta['tone']): string {
  switch (tone) {
    case 'success':
      return 'text-emerald-700';
    case 'running':
      return 'text-amber-700';
    case 'failed':
      return 'text-red-600';
    case 'terminated':
      return 'text-orange-600';
    default:
      return 'text-slate-500';
  }
}

function renderStatusSymbol(
  tone: VersionStatusMeta['tone'],
  sizeClass = 'w-4 h-4'
) {
  switch (tone) {
    case 'success':
      return <CheckCircle2 className={`${sizeClass} text-emerald-600 shrink-0`} />;
    case 'running':
      return <Loader2 className={`${sizeClass} text-amber-500 animate-spin shrink-0`} />;
    case 'failed':
      return <XCircle className={`${sizeClass} text-red-600 shrink-0`} />;
    case 'terminated':
      return <StopCircle className={`${sizeClass} text-orange-500 shrink-0`} />;
    default:
      return <MinusCircle className={`${sizeClass} text-slate-400 shrink-0`} />;
  }
}

export function ExportDeployView({
  project,
  versions,
  trainingRuns,
  initialVersionId,
}: ExportDeployViewProps) {
  const [format, setFormat] = useState(
    project.targetModel.startsWith('YOLOv11')
      ? 'YOLOv11'
      : project.targetModel.startsWith('YOLOv8')
      ? 'YOLOv8'
      : 'YOLOv11'
  );
  const [selectedVersionId, setSelectedVersionId] = useState(
    initialVersionId || versions[0]?.id || ''
  );
  const [versionDropdownOpen, setVersionDropdownOpen] = useState(false);
  const versionDropdownRef = useRef<HTMLDivElement | null>(null);
  const [downloadingScope, setDownloadingScope] = useState<'full' | 'weights' | null>(null);
  const [downloadingOnnx, setDownloadingOnnx] = useState(false);
  const [snippetTab, setSnippetTab] = useState<'onnx' | 'train'>('onnx');
  const [copied, setCopied] = useState(false);
  const [downloadError, setDownloadError] = useState<string | null>(null);

  useEffect(() => {
    if (!versionDropdownOpen) return;
    function handlePointerDown(e: MouseEvent) {
      if (
        versionDropdownRef.current &&
        !versionDropdownRef.current.contains(e.target as Node)
      ) {
        setVersionDropdownOpen(false);
      }
    }
    function handleKeyDown(e: KeyboardEvent) {
      if (e.key === 'Escape') setVersionDropdownOpen(false);
    }
    document.addEventListener('mousedown', handlePointerDown);
    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('mousedown', handlePointerDown);
      document.removeEventListener('keydown', handleKeyDown);
    };
  }, [versionDropdownOpen]);

  useEffect(() => {
    if (initialVersionId && versions.some((v) => v.id === initialVersionId)) {
      setSelectedVersionId(initialVersionId);
      return;
    }
    if (
      versions.length > 0 &&
      (!selectedVersionId || !versions.some((v) => v.id === selectedVersionId))
    ) {
      setSelectedVersionId(versions[0].id);
    }
  }, [initialVersionId, versions, selectedVersionId]);

  // Shared Sandbox Inference Controls
  const [sourceMode, setSourceMode] = useState<TestSourceMode>('upload');
  const [inferenceDevice, setInferenceDevice] =
    useState<InferenceDeviceMode>('auto');
  const [confThreshold, setConfThreshold] = useState(0.25);
  const [streamPreset, setStreamPreset] = useState<StreamQualityPreset>('fast');
  const [hardware, setHardware] =
    useState<HardwareCapabilitiesSnapshot | null>(null);

  // Refs synced so live Webcam / RTSP loops pick up device/conf/preset changes immediately
  const deviceRef = useRef<InferenceDeviceMode>('auto');
  const confRef = useRef<number>(0.25);
  const presetRef = useRef(STREAM_PRESETS.fast);
  useEffect(() => {
    deviceRef.current = inferenceDevice;
  }, [inferenceDevice]);
  useEffect(() => {
    confRef.current = confThreshold;
  }, [confThreshold]);
  useEffect(() => {
    presetRef.current = STREAM_PRESETS[streamPreset];
  }, [streamPreset]);

  // Shared Detection Output State
  const [testing, setTesting] = useState(false);
  const [testError, setTestError] = useState<string | null>(null);
  const [testLatency, setTestLatency] = useState<number | null>(null);
  const [liveFps, setLiveFps] = useState<number | null>(null);
  const [activeDeviceLabel, setActiveDeviceLabel] = useState<string | null>(null);
  const [transportBadge, setTransportBadge] = useState<string | null>(null);
  const [testModelSource, setTestModelSource] = useState<string | null>(null);
  const [testDetections, setTestDetections] = useState<TestDetectionItem[]>([]);

  // Mode 1: Image Upload State
  const testFileRef = useRef<HTMLInputElement | null>(null);
  const [testPreview, setTestPreview] = useState<string | null>(null);
  const [testMime, setTestMime] = useState('image/jpeg');

  // Mode 2: Webcam Realtime State
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const webcamStreamRef = useRef<MediaStream | null>(null);
  const webcamWsRef = useRef<WebSocket | null>(null);
  const webcamInFlightRef = useRef(0);
  const webcamFrameTimesRef = useRef<number[]>([]);
  const webcamRunIdRef = useRef(0);
  const webcamAutoInferRef = useRef(true);
  const [webcamDevices, setWebcamDevices] = useState<MediaDeviceInfo[]>([]);
  const [selectedCameraId, setSelectedCameraId] = useState<string>('');
  const [webcamActive, setWebcamActive] = useState(false);
  const [webcamAutoInfer, setWebcamAutoInfer] = useState(true);
  const [webcamStarting, setWebcamStarting] = useState(false);

  useEffect(() => {
    webcamAutoInferRef.current = webcamAutoInfer;
  }, [webcamAutoInfer]);

  // Push live config changes over active WebSocket immediately
  useEffect(() => {
    const ws = webcamWsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(
        JSON.stringify({
          type: 'config',
          conf: confThreshold,
          device: inferenceDevice,
          imgsz: STREAM_PRESETS[streamPreset].imgsz,
        })
      );
    }
  }, [confThreshold, inferenceDevice, streamPreset]);

  // Mode 3: RTSP Realtime State
  const [rtspUrl, setRtspUrl] = useState('');
  const [rtspTransport, setRtspTransport] = useState<'tcp' | 'udp'>('tcp');
  const [rtspTargetFps, setRtspTargetFps] = useState<number>(6);
  const [rtspConnecting, setRtspConnecting] = useState(false);
  const [rtspActive, setRtspActive] = useState(false);
  const [rtspFrame, setRtspFrame] = useState<string | null>(null);
  const [rtspMaskedUrl, setRtspMaskedUrl] = useState<string | null>(null);
  const rtspSessionIdRef = useRef<string | null>(null);
  const rtspRunIdRef = useRef(0);

  const latestCompleted = trainingRuns.find((r) => r.status === 'completed');

  useEffect(() => {
    apiFetch<{ hardware: HardwareCapabilitiesSnapshot }>('/api/vision/runtime')
      .then((res) => setHardware(res.hardware))
      .catch(() => {});
  }, []);

  // Cleanup active streams on unmount
  useEffect(() => {
    return () => {
      webcamRunIdRef.current += 1;
      if (webcamWsRef.current) {
        try {
          webcamWsRef.current.close();
        } catch {
          // ignore
        }
        webcamWsRef.current = null;
      }
      if (webcamStreamRef.current) {
        webcamStreamRef.current.getTracks().forEach((t) => t.stop());
        webcamStreamRef.current = null;
      }
      rtspRunIdRef.current += 1;
      const sid = rtspSessionIdRef.current;
      if (sid) {
        rtspSessionIdRef.current = null;
        void fetch(`/api/projects/${project.id}/rtsp/stop`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            ...buildAuthHeaders(),
          },
          body: JSON.stringify({ sessionId: sid }),
          keepalive: true,
        }).catch(() => {});
      }
    };
  }, [project.id]);

  const selectedVersion = versions.find((v) => v.id === selectedVersionId);
  const selectedVersionRun = selectedVersionId
    ? getLatestRunForVersion(trainingRuns, selectedVersionId)
    : undefined;
  const selectedVersionStatus = getVersionStatusMeta(selectedVersionRun);

  const selectedVersionPt =
    selectedVersionRun &&
    selectedVersionRun.status === 'completed' &&
    Boolean(selectedVersionRun.weightsKey?.endsWith('.pt'))
      ? selectedVersionRun
      : undefined;

  const latestTrainedPt =
    selectedVersionPt ||
    trainingRuns.find(
      (r) => r.status === 'completed' && Boolean(r.weightsKey?.endsWith('.pt'))
    );
  const activeTargetName = latestTrainedPt?.targetModel || project.targetModel;
  const activePtFilename = `${activeTargetName.toLowerCase()}_best.pt`;

  const onnxSnippet = `from ultralytics import YOLO

# Memuat model ${activeTargetName} .pt
model = YOLO('/content/${activePtFilename}')

# Mengekspor model ke format ONNX
path_onnx = model.export(format='onnx')
print(f"Model berhasil diekspor ke: {path_onnx}")`;

  const trainSnippet = `from ultralytics import YOLO

# Load exported DetectAnything ${project.targetModel} config
model = YOLO("${project.targetModel.toLowerCase()}.pt")

# Train or fine-tune using your exported RustFS dataset bundle
results = model.train(data="data.yaml", epochs=50, imgsz=640)

# Run edge inference
preds = model.predict("sample.jpg", conf=${confThreshold.toFixed(2)}, device="${
    inferenceDevice === 'cpu' ? 'cpu' : '0'
  }")`;

  const activeSnippet = snippetTab === 'onnx' ? onnxSnippet : trainSnippet;

  async function handleDownloadZip(scope: 'full' | 'weights') {
    setDownloadingScope(scope);
    setDownloadError(null);
    try {
      const qs = new URLSearchParams({ format, scope });
      if (selectedVersionId) qs.set('versionId', selectedVersionId);

      const res = await fetch(
        `/api/projects/${project.id}/export?${qs.toString()}`,
        {
          headers: buildAuthHeaders(),
          credentials: 'include',
        }
      );
      if (!res.ok) {
        const errJson = (await res.json().catch(() => null)) as { error?: string } | null;
        throw new Error(errJson?.error || 'Export download failed');
      }
      const blob = await res.blob();
      const headerFilename = extractFilenameFromHeader(
        res.headers.get('Content-Disposition')
      );
      const exportBase = buildVersionExportBase(
        project,
        selectedVersion,
        selectedVersionRun
      );
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download =
        headerFilename ||
        (scope === 'weights'
          ? `${exportBase}-weights-yaml.zip`
          : `${exportBase}-${format.toLowerCase()}.zip`);
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      setDownloadError(
        err instanceof Error ? err.message : 'Failed to download ZIP'
      );
    } finally {
      setDownloadingScope(null);
    }
  }

  async function handleDownloadOnnx() {
    setDownloadingOnnx(true);
    setDownloadError(null);
    try {
      const qs = new URLSearchParams({ imgsz: '640' });
      if (selectedVersionId) qs.set('versionId', selectedVersionId);

      const res = await fetch(
        `/api/projects/${project.id}/export-onnx?${qs.toString()}`,
        {
          headers: buildAuthHeaders(),
          credentials: 'include',
        }
      );
      if (!res.ok) {
        const errJson = (await res.json().catch(() => null)) as { error?: string } | null;
        throw new Error(errJson?.error || 'Failed to export ONNX model');
      }
      const blob = await res.blob();
      const headerFilename = extractFilenameFromHeader(
        res.headers.get('Content-Disposition')
      );
      const exportBase = buildVersionExportBase(
        project,
        selectedVersion,
        selectedVersionRun
      );
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = headerFilename || `${exportBase}.onnx`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      setDownloadError(
        err instanceof Error ? err.message : 'Failed to download ONNX model'
      );
    } finally {
      setDownloadingOnnx(false);
    }
  }

  function handleCopyCode() {
    void navigator.clipboard.writeText(activeSnippet);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  }

  function resetLiveTelemetry() {
    setTestError(null);
    setTestDetections([]);
    setTestLatency(null);
    setLiveFps(null);
    setTransportBadge(null);
    webcamFrameTimesRef.current = [];
  }

  function recordCompletedFrameFps(): number {
    const now = performance.now();
    const list = webcamFrameTimesRef.current;
    list.push(now);
    while (list.length > 0 && now - list[0] > 1800) {
      list.shift();
    }
    if (list.length >= 2) {
      const spanSec = Math.max(0.2, (now - list[0]) / 1000);
      return Number(((list.length - 1) / spanSec).toFixed(1));
    }
    return 1.0;
  }

  function stopWebcam() {
    webcamRunIdRef.current += 1;
    webcamInFlightRef.current = 0;
    if (webcamWsRef.current) {
      try {
        webcamWsRef.current.close();
      } catch {
        // ignore
      }
      webcamWsRef.current = null;
    }
    if (webcamStreamRef.current) {
      webcamStreamRef.current.getTracks().forEach((t) => t.stop());
      webcamStreamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setWebcamActive(false);
    setTesting(false);
  }

  async function stopRtsp() {
    rtspRunIdRef.current += 1;
    const sid = rtspSessionIdRef.current;
    rtspSessionIdRef.current = null;
    setRtspActive(false);
    setTesting(false);
    if (sid) {
      await apiFetch(`/api/projects/${project.id}/rtsp/stop`, {
        method: 'POST',
        body: JSON.stringify({ sessionId: sid }),
      }).catch(() => {});
    }
  }

  function handleSwitchSourceMode(nextMode: TestSourceMode) {
    if (nextMode === sourceMode) return;
    if (webcamActive) stopWebcam();
    if (rtspActive) void stopRtsp();
    resetLiveTelemetry();
    setSourceMode(nextMode);
  }

  // ==========================================
  // MODE 1: IMAGE UPLOAD
  // ==========================================
  function handleSelectTestFile(file: File | undefined) {
    if (!file) return;
    setTestMime(file.type || 'image/jpeg');
    resetLiveTelemetry();
    const reader = new FileReader();
    reader.onload = () => {
      setTestPreview(String(reader.result || ''));
    };
    reader.readAsDataURL(file);
  }

  async function handleRunImageInference() {
    if (!testPreview) return;
    setTesting(true);
    setTestError(null);
    try {
      const res = await apiFetch<{
        detections: TestDetectionItem[];
        inferenceMs: number;
        device?: string;
        modelSource?: string;
      }>(`/api/projects/${project.id}/test-inference`, {
        method: 'POST',
        body: JSON.stringify({
          imageBase64: testPreview,
          mimeType: testMime,
          conf: confRef.current,
          device: deviceRef.current,
        }),
      });
      setTestDetections(res.detections);
      setTestLatency(res.inferenceMs);
      setLiveFps(null);
      setActiveDeviceLabel(res.device ? res.device.toUpperCase() : null);
      setTestModelSource(res.modelSource || null);
    } catch (err) {
      setTestError(
        err instanceof Error ? err.message : 'Inference test failed'
      );
    } finally {
      setTesting(false);
    }
  }

  // ==========================================
  // MODE 2: WEBCAM REALTIME (WS BINARY + HTTP FALLBACK)
  // ==========================================
  function drawWebcamToCanvas(): HTMLCanvasElement | null {
    const video = videoRef.current;
    if (!video || video.readyState < 2 || !video.videoWidth || !video.videoHeight) {
      return null;
    }
    let canvas = captureCanvasRef.current;
    if (!canvas) {
      canvas = document.createElement('canvas');
      captureCanvasRef.current = canvas;
    }
    const { maxEdge } = presetRef.current;
    const scale = Math.min(1, maxEdge / Math.max(video.videoWidth, video.videoHeight));
    const w = Math.max(64, Math.round(video.videoWidth * scale));
    const h = Math.max(64, Math.round(video.videoHeight * scale));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;
    ctx.drawImage(video, 0, 0, w, h);
    return canvas;
  }

  function captureWebcamFrameDataUrl(): string | null {
    const canvas = drawWebcamToCanvas();
    if (!canvas) return null;
    return canvas.toDataURL('image/jpeg', presetRef.current.quality);
  }

  function captureWebcamFrameBlob(): Promise<Blob | null> {
    const canvas = drawWebcamToCanvas();
    if (!canvas) return Promise.resolve(null);
    return new Promise((resolve) => {
      canvas.toBlob(
        (blob) => resolve(blob),
        'image/jpeg',
        presetRef.current.quality
      );
    });
  }

  function openLiveWebSocket(runId: number): Promise<WebSocket | null> {
    return new Promise((resolve) => {
      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const token = getAuthToken();
      const qs = new URLSearchParams({ projectId: project.id });
      if (token) qs.set('token', token);
      const wsUrl = `${proto}//${window.location.host}/ws/live-infer?${qs.toString()}`;

      let settled = false;
      const ws = new WebSocket(wsUrl);
      const timeout = window.setTimeout(() => {
        if (!settled) {
          settled = true;
          try {
            ws.close();
          } catch {
            // ignore
          }
          resolve(null);
        }
      }, 3500);

      ws.onopen = () => {
        if (webcamRunIdRef.current !== runId) {
          try {
            ws.close();
          } catch {
            // ignore
          }
          if (!settled) {
            settled = true;
            window.clearTimeout(timeout);
            resolve(null);
          }
          return;
        }
        ws.send(
          JSON.stringify({
            type: 'config',
            conf: confRef.current,
            device: deviceRef.current,
            imgsz: presetRef.current.imgsz,
          })
        );
        if (!settled) {
          settled = true;
          window.clearTimeout(timeout);
          resolve(ws);
        }
      };

      ws.onerror = () => {
        if (!settled) {
          settled = true;
          window.clearTimeout(timeout);
          resolve(null);
        }
      };
    });
  }

  async function runWebcamHttpLoop(runId: number) {
    setTransportBadge('HTTP');
    while (webcamRunIdRef.current === runId) {
      if (!webcamAutoInferRef.current) {
        await new Promise((r) => setTimeout(r, 120));
        continue;
      }

      const frameUrl = captureWebcamFrameDataUrl();
      if (!frameUrl) {
        await new Promise((r) => setTimeout(r, 80));
        continue;
      }

      setTesting(true);
      try {
        const res = await apiFetch<{
          detections: TestDetectionItem[];
          inferenceMs: number;
          device?: string;
          modelSource?: string;
        }>(`/api/projects/${project.id}/test-inference`, {
          method: 'POST',
          body: JSON.stringify({
            imageBase64: frameUrl,
            mimeType: 'image/jpeg',
            conf: confRef.current,
            device: deviceRef.current,
            imgsz: presetRef.current.imgsz,
          }),
        });
        if (webcamRunIdRef.current !== runId) break;
        setTestDetections(res.detections);
        setTestLatency(res.inferenceMs);
        setLiveFps(recordCompletedFrameFps());
        setActiveDeviceLabel(res.device ? res.device.toUpperCase() : null);
        setTestModelSource(res.modelSource || null);
        setTestError(null);
      } catch (err) {
        if (webcamRunIdRef.current !== runId) break;
        const msg =
          err instanceof Error ? err.message : 'Webcam inference error';
        setTestError(msg);
        if (/GPU inference requested/i.test(msg)) {
          setWebcamAutoInfer(false);
        }
        await new Promise((r) => setTimeout(r, 500));
      } finally {
        if (webcamRunIdRef.current === runId) {
          setTesting(false);
        }
      }
      await new Promise((r) => setTimeout(r, 15));
    }
  }

  async function runWebcamLoop(runId: number) {
    const ws = await openLiveWebSocket(runId);
    if (webcamRunIdRef.current !== runId) {
      if (ws) {
        try {
          ws.close();
        } catch {
          // ignore
        }
      }
      return;
    }

    if (!ws) {
      await runWebcamHttpLoop(runId);
      return;
    }

    webcamWsRef.current = ws;
    webcamInFlightRef.current = 0;
    setTransportBadge('WS Binary');

    let wsClosed = false;
    let seq = 0;

    ws.onmessage = (ev) => {
      if (webcamRunIdRef.current !== runId) return;
      webcamInFlightRef.current = Math.max(0, webcamInFlightRef.current - 1);
      setTesting(webcamInFlightRef.current > 0);
      try {
        const msg = JSON.parse(String(ev.data)) as {
          type?: string;
          detections?: TestDetectionItem[];
          inferenceMs?: number;
          device?: string;
          modelSource?: string;
          error?: string;
        };
        if (msg.type === 'detections') {
          setTestDetections(msg.detections || []);
          setTestLatency(msg.inferenceMs ?? null);
          setLiveFps(recordCompletedFrameFps());
          setActiveDeviceLabel(msg.device ? msg.device.toUpperCase() : null);
          setTestModelSource(msg.modelSource || null);
          setTestError(null);
        } else if (msg.type === 'error' && msg.error) {
          setTestError(msg.error);
          if (/GPU inference requested/i.test(msg.error)) {
            setWebcamAutoInfer(false);
          }
        }
      } catch {
        // ignore non-JSON
      }
    };

    ws.onclose = () => {
      wsClosed = true;
      if (webcamWsRef.current === ws) {
        webcamWsRef.current = null;
      }
    };

    while (webcamRunIdRef.current === runId && !wsClosed) {
      if (!webcamAutoInferRef.current || ws.readyState !== WebSocket.OPEN) {
        await new Promise((r) => setTimeout(r, 90));
        continue;
      }

      // Pipeline up to 2 frames so ngrok RTT overlaps inference while server keeps only latest frame
      if (webcamInFlightRef.current >= 2 || ws.bufferedAmount > 128 * 1024) {
        await new Promise((r) => setTimeout(r, 15));
        continue;
      }

      const blob = await captureWebcamFrameBlob();
      if (!blob || webcamRunIdRef.current !== runId || ws.readyState !== WebSocket.OPEN) {
        await new Promise((r) => setTimeout(r, 40));
        continue;
      }

      const buf = await blob.arrayBuffer();
      if (webcamRunIdRef.current !== runId || ws.readyState !== WebSocket.OPEN) break;

      seq += 1;
      webcamInFlightRef.current += 1;
      setTesting(true);
      ws.send(encodeBinaryFrame(buf, seq));

      await new Promise((r) => setTimeout(r, 30));
    }

    // Fallback to HTTP loop if WS unexpectedly dropped while camera stays active
    if (webcamRunIdRef.current === runId && wsClosed) {
      await runWebcamHttpLoop(runId);
    }
  }

  async function handleStartWebcam(cameraIdOverride?: string) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setTestError(
        'Browser camera API (getUserMedia) is unavailable in this context. Ensure HTTPS or localhost permission.'
      );
      return;
    }

    stopWebcam();
    setWebcamStarting(true);
    resetLiveTelemetry();

    try {
      const targetDeviceId = cameraIdOverride ?? selectedCameraId;
      const stream = await navigator.mediaDevices.getUserMedia({
        video: targetDeviceId
          ? { deviceId: { exact: targetDeviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }
          : { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });

      webcamStreamRef.current = stream;
      setWebcamActive(true);

      // Attach stream after video element renders
      requestAnimationFrame(() => {
        if (videoRef.current && webcamStreamRef.current === stream) {
          videoRef.current.srcObject = stream;
          void videoRef.current.play().catch(() => {});
        }
      });

      // Populate available cameras list
      const allDevs = await navigator.mediaDevices.enumerateDevices().catch(() => []);
      const videoInputs = allDevs.filter((d) => d.kind === 'videoinput');
      setWebcamDevices(videoInputs);
      const activeTrack = stream.getVideoTracks()[0];
      const activeId = activeTrack?.getSettings()?.deviceId;
      if (activeId) setSelectedCameraId(activeId);

      const runId = webcamRunIdRef.current + 1;
      webcamRunIdRef.current = runId;
      void runWebcamLoop(runId);
    } catch (err) {
      stopWebcam();
      const rawMsg = err instanceof Error ? err.message : 'Unable to start webcam';
      setTestError(
        /permission|denied|notallowed/i.test(rawMsg)
          ? 'Camera access permission was denied. Allow camera permission in browser settings and try again.'
          : rawMsg
      );
    } finally {
      setWebcamStarting(false);
    }
  }

  async function handleSingleWebcamSnapshot() {
    const frameUrl = captureWebcamFrameDataUrl();
    if (!frameUrl) return;
    setTesting(true);
    setTestError(null);
    try {
      const res = await apiFetch<{
        detections: TestDetectionItem[];
        inferenceMs: number;
        device?: string;
        modelSource?: string;
      }>(`/api/projects/${project.id}/test-inference`, {
        method: 'POST',
        body: JSON.stringify({
          imageBase64: frameUrl,
          mimeType: 'image/jpeg',
          conf: confRef.current,
          device: deviceRef.current,
        }),
      });
      setTestDetections(res.detections);
      setTestLatency(res.inferenceMs);
      setActiveDeviceLabel(res.device ? res.device.toUpperCase() : null);
      setTestModelSource(res.modelSource || null);
    } catch (err) {
      setTestError(err instanceof Error ? err.message : 'Frame inference failed');
    } finally {
      setTesting(false);
    }
  }

  // ==========================================
  // MODE 3: RTSP REALTIME STREAM
  // ==========================================
  async function runRtspLoop(runId: number, sessionId: string) {
    while (rtspRunIdRef.current === runId && rtspSessionIdRef.current === sessionId) {
      const tickStart = performance.now();
      setTesting(true);
      try {
        const res = await apiFetch<{
          frameBase64: string;
          frameSeq: number;
          maskedUrl: string;
          detections: TestDetectionItem[];
          inferenceMs: number;
          device?: string;
          modelSource?: string;
        }>(`/api/projects/${project.id}/rtsp/infer-frame`, {
          method: 'POST',
          body: JSON.stringify({
            sessionId,
            conf: confRef.current,
            device: deviceRef.current,
            imgsz: presetRef.current.imgsz,
          }),
        });
        if (rtspRunIdRef.current !== runId) break;
        setRtspFrame(res.frameBase64);
        setTestDetections(res.detections);
        setTestLatency(res.inferenceMs);
        setLiveFps(recordCompletedFrameFps());
        setActiveDeviceLabel(res.device ? res.device.toUpperCase() : null);
        setTestModelSource(res.modelSource || null);
        setTransportBadge('RTSP');
        setTestError(null);
      } catch (err) {
        if (rtspRunIdRef.current !== runId) break;
        const msg = err instanceof Error ? err.message : 'RTSP inference failed';
        setTestError(msg);
        if (/not active|expired|disconnected|GPU inference requested/i.test(msg)) {
          await stopRtsp();
          break;
        }
        await new Promise((r) => setTimeout(r, 600));
      } finally {
        if (rtspRunIdRef.current === runId) {
          setTesting(false);
        }
      }

      await new Promise((r) => setTimeout(r, 30));
    }
  }

  async function handleStartRtsp() {
    if (!rtspUrl.trim()) {
      setTestError('Masukkan URL stream RTSP terlebih dahulu (mis. rtsp://user:pass@ip:554/stream).');
      return;
    }

    await stopRtsp();
    setRtspConnecting(true);
    resetLiveTelemetry();

    try {
      const res = await apiFetch<{
        sessionId: string;
        maskedUrl: string;
        initialFrameBase64: string;
      }>(`/api/projects/${project.id}/rtsp/start`, {
        method: 'POST',
        body: JSON.stringify({
          rtspUrl: rtspUrl.trim(),
          transport: rtspTransport,
          fps: rtspTargetFps,
        }),
      });

      rtspSessionIdRef.current = res.sessionId;
      setRtspMaskedUrl(res.maskedUrl);
      setRtspFrame(res.initialFrameBase64);
      setRtspActive(true);

      const runId = rtspRunIdRef.current + 1;
      rtspRunIdRef.current = runId;
      void runRtspLoop(runId, res.sessionId);
    } catch (err) {
      setTestError(
        err instanceof Error ? err.message : 'Failed to connect RTSP stream'
      );
    } finally {
      setRtspConnecting(false);
    }
  }

  const gpuAvailable = Boolean(hardware?.cudaAvailable || hardware?.mpsAvailable);
  const gpuLabel = hardware?.cudaAvailable
    ? `GPU (${hardware.gpuName || 'CUDA'})`
    : hardware?.mpsAvailable
    ? 'GPU (MPS)'
    : 'GPU (Unavailable)';

  function renderDetectionsOverlay() {
    if (testDetections.length === 0) return null;
    return (
      <svg
        viewBox="0 0 1 1"
        preserveAspectRatio="none"
        className="absolute inset-0 w-full h-full pointer-events-none"
      >
        {testDetections.map((det, idx) => {
          const clsColor =
            project.classes.find((c) => c.name === det.className)?.color ||
            '#D4FF00';
          return (
            <g key={idx}>
              {det.points && det.points.length >= 3 && (
                <polygon
                  points={det.points.map((p) => `${p.x},${p.y}`).join(' ')}
                  fill={clsColor}
                  fillOpacity={0.32}
                  stroke={clsColor}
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
                stroke={clsColor}
                strokeWidth={2}
                vectorEffect="non-scaling-stroke"
              />
            </g>
          );
        })}
      </svg>
    );
  }

  function renderDetectionLabelsStrip() {
    if (testDetections.length === 0) return null;
    return (
      <div className="rounded-lg border border-slate-200 divide-y divide-slate-100 text-xs max-h-48 overflow-y-auto">
        {testDetections.map((d, i) => {
          const clsColor =
            project.classes.find((c) => c.name === d.className)?.color ||
            '#6927FF';
          return (
            <div
              key={i}
              className="px-3 py-2 flex items-center justify-between"
            >
              <div className="flex items-center gap-2 min-w-0">
                <span
                  className="w-2.5 h-2.5 rounded-sm shrink-0"
                  style={{ backgroundColor: clsColor }}
                />
                <span className="font-semibold text-slate-800 truncate">
                  {d.className}
                </span>
              </div>
              <span className="font-mono text-[#0EA5A4] tabular-nums shrink-0">
                {(d.confidence * 100).toFixed(1)}%
              </span>
            </div>
          );
        })}
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-display text-2xl font-bold text-slate-900">
          Export & Deploy
        </h1>
        <p className="text-sm text-slate-500 mt-1">
          Download your {format} TXT annotations, YAML config, and model artifacts from RustFS, or test detection live on Image, Webcam, or RTSP stream.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-start">
        {/* Export ZIP Card */}
        <div className="rounded-xl border border-slate-200 bg-white p-6 space-y-5">
          <div>
            <h2 className="font-display text-base font-bold text-slate-900">
              Download Dataset & Weights Bundle
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Packages train/valid/test images, normalized YOLO labels, data.yaml, and training manifest.
            </p>
          </div>

          <div className="space-y-4">
            <div>
              <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                Image and Annotation Format
              </label>
              <select
                value={format}
                onChange={(e) => setFormat(e.target.value)}
                className="w-full rounded-lg border border-slate-300 px-3.5 py-2 text-sm bg-white focus:border-[#6927FF] focus:outline-none"
              >
                {EXPORT_FORMATS.map((fmt) => (
                  <option key={fmt} value={fmt}>
                    {fmt}
                  </option>
                ))}
              </select>
              <div className="mt-2 rounded-md bg-slate-50 border border-slate-200 px-3 py-2 text-xs text-slate-600">
                TXT annotations and YAML config used with{' '}
                <span className="font-semibold text-[#6927FF]">{format}</span>.
              </div>
            </div>

            {versions.length > 0 && (
              <div ref={versionDropdownRef} className="relative">
                <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                  Dataset Version
                </label>

                <button
                  type="button"
                  aria-haspopup="listbox"
                  aria-expanded={versionDropdownOpen}
                  onClick={() => setVersionDropdownOpen((prev) => !prev)}
                  className={`w-full rounded-lg border px-3.5 py-2 text-sm bg-white flex items-center justify-between gap-2 text-left transition-colors cursor-pointer ${
                    versionDropdownOpen
                      ? 'border-[#6927FF] ring-2 ring-[#6927FF]/15'
                      : 'border-slate-300 hover:border-slate-400'
                  }`}
                >
                  <div className="flex items-center gap-2 min-w-0 flex-1">
                    {renderStatusSymbol(selectedVersionStatus.tone)}
                    <span className="truncate font-medium text-slate-900">
                      {selectedVersion
                        ? `v${selectedVersion.versionNumber} · ${selectedVersion.name}`
                        : 'Select version'}
                    </span>
                    {selectedVersion && (
                      <span className="text-xs text-slate-400 tabular-nums shrink-0">
                        ({selectedVersion.totalAugmentedImages} imgs)
                      </span>
                    )}
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <span
                      className={`text-xs font-semibold ${getStatusTextClass(
                        selectedVersionStatus.tone
                      )}`}
                    >
                      {selectedVersionStatus.shortLabel}
                    </span>
                    <ChevronDown
                      className={`w-4 h-4 text-slate-400 transition-transform ${
                        versionDropdownOpen ? 'rotate-180' : ''
                      }`}
                    />
                  </div>
                </button>

                {versionDropdownOpen && (
                  <div
                    role="listbox"
                    className="absolute z-30 mt-1.5 w-full rounded-lg border border-slate-200 bg-white shadow-lg max-h-72 overflow-y-auto divide-y divide-slate-100"
                  >
                    {versions.map((v) => {
                      const verRun = getLatestRunForVersion(trainingRuns, v.id);
                      const statusMeta = getVersionStatusMeta(verRun);
                      const isSelected = v.id === selectedVersionId;
                      return (
                        <button
                          key={v.id}
                          type="button"
                          role="option"
                          aria-selected={isSelected}
                          onClick={() => {
                            setSelectedVersionId(v.id);
                            setVersionDropdownOpen(false);
                          }}
                          className={`w-full px-3.5 py-2.5 text-left flex items-center justify-between gap-3 transition-colors cursor-pointer ${
                            isSelected
                              ? 'bg-[#6927FF]/8'
                              : 'hover:bg-slate-50'
                          }`}
                        >
                          <div className="flex items-center gap-2.5 min-w-0 flex-1">
                            {renderStatusSymbol(statusMeta.tone)}
                            <div className="min-w-0 flex items-baseline gap-1.5">
                              <span className="text-sm font-medium text-slate-900 truncate">
                                v{v.versionNumber} · {v.name}
                              </span>
                              <span className="text-xs text-slate-400 tabular-nums shrink-0">
                                ({v.totalAugmentedImages} imgs)
                              </span>
                            </div>
                          </div>
                          <span
                            className={`text-xs font-semibold shrink-0 ${getStatusTextClass(
                              statusMeta.tone
                            )}`}
                          >
                            {statusMeta.shortLabel}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                )}

                <div
                  className={`mt-2 rounded-md border px-3 py-2 text-xs flex items-center justify-between gap-2 ${
                    selectedVersionStatus.tone === 'success'
                      ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
                      : selectedVersionStatus.tone === 'running'
                      ? 'border-amber-200 bg-amber-50 text-amber-800'
                      : selectedVersionStatus.tone === 'failed'
                      ? 'border-red-200 bg-red-50 text-red-700'
                      : selectedVersionStatus.tone === 'terminated'
                      ? 'border-orange-200 bg-orange-50 text-orange-800'
                      : 'border-slate-200 bg-slate-50 text-slate-600'
                  }`}
                >
                  <div className="flex items-center gap-2 min-w-0">
                    {renderStatusSymbol(selectedVersionStatus.tone, 'w-3.5 h-3.5')}
                    <span className="truncate">{selectedVersionStatus.detailLabel}</span>
                  </div>
                  <span className="font-mono font-semibold text-[11px] shrink-0">
                    {selectedVersionStatus.shortLabel}
                  </span>
                </div>
              </div>
            )}

            {downloadError && (
              <div className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
                {downloadError}
              </div>
            )}

            <div className="space-y-2.5">
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                <button
                  type="button"
                  onClick={() => handleDownloadZip('weights')}
                  disabled={downloadingScope !== null || downloadingOnnx}
                  className="inline-flex items-center justify-center gap-2 rounded-lg bg-[#6927FF] hover:bg-[#571CE0] disabled:opacity-60 text-white text-xs font-semibold px-3.5 py-2.5 transition-colors cursor-pointer"
                >
                  {downloadingScope === 'weights' ? (
                    <>
                      <Loader2 className="w-4 h-4 animate-spin" />
                      <span>Zipping Weights...</span>
                    </>
                  ) : (
                    <>
                      <Zap className="w-4 h-4" />
                      <span>Weights + data.yaml Only</span>
                    </>
                  )}
                </button>

                <button
                  type="button"
                  onClick={handleDownloadOnnx}
                  disabled={
                    downloadingScope !== null ||
                    downloadingOnnx ||
                    !latestTrainedPt
                  }
                  title={
                    latestTrainedPt
                      ? `Convert ${activePtFilename} & download .onnx`
                      : 'Train model (.pt) first to export ONNX'
                  }
                  className="inline-flex items-center justify-center gap-2 rounded-lg border border-[#0EA5A4] bg-teal-50/70 hover:bg-teal-50 disabled:opacity-50 text-[#0F766E] text-xs font-semibold px-3.5 py-2.5 transition-colors cursor-pointer"
                >
                  {downloadingOnnx ? (
                    <>
                      <Loader2 className="w-4 h-4 animate-spin" />
                      <span>Converting ONNX...</span>
                    </>
                  ) : (
                    <>
                      <FileCode2 className="w-4 h-4" />
                      <span>Download ONNX (.onnx)</span>
                    </>
                  )}
                </button>
              </div>

              <button
                type="button"
                onClick={() => handleDownloadZip('full')}
                disabled={downloadingScope !== null || downloadingOnnx}
                className="w-full inline-flex items-center justify-center gap-2 rounded-lg border border-slate-300 bg-white hover:bg-slate-50 disabled:opacity-60 text-slate-800 text-xs font-semibold px-4 py-2.5 transition-colors cursor-pointer"
              >
                {downloadingScope === 'full' ? (
                  <>
                    <Loader2 className="w-4 h-4 animate-spin text-[#6927FF]" />
                    <span>Bundling Full Dataset + Weights from RustFS...</span>
                  </>
                ) : (
                  <>
                    <Package className="w-4 h-4 text-[#6927FF]" />
                    <span>Download Full Dataset + Weights ({format} ZIP)</span>
                  </>
                )}
              </button>

              <p className="text-[11px] text-slate-500">
                Gunakan <b>Weights + data.yaml Only</b> untuk download cepat tanpa menunggu bundling gambar dataset.
                {!latestTrainedPt && ' Selesaikan training .pt untuk mengaktifkan Download ONNX (.onnx).'}
              </p>
            </div>
          </div>

          {/* Code Snippets: Convert to ONNX | Train & Inference */}
          <div className="pt-4 border-t border-slate-100">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-2.5">
              <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5">
                <button
                  type="button"
                  onClick={() => setSnippetTab('onnx')}
                  className={`rounded-md px-2.5 py-1 text-[11px] font-semibold transition-colors cursor-pointer ${
                    snippetTab === 'onnx'
                      ? 'bg-white text-slate-900 shadow-xs border border-slate-200'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Convert .pt → ONNX
                </button>
                <button
                  type="button"
                  onClick={() => setSnippetTab('train')}
                  className={`rounded-md px-2.5 py-1 text-[11px] font-semibold transition-colors cursor-pointer ${
                    snippetTab === 'train'
                      ? 'bg-white text-slate-900 shadow-xs border border-slate-200'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Train &amp; Predict ({format})
                </button>
              </div>

              <button
                type="button"
                onClick={handleCopyCode}
                className="inline-flex items-center gap-1 text-xs font-semibold text-[#6927FF] cursor-pointer"
              >
                {copied ? (
                  <>
                    <Check className="w-3.5 h-3.5" />
                    <span>Copied</span>
                  </>
                ) : (
                  <>
                    <Copy className="w-3.5 h-3.5" />
                    <span>Copy</span>
                  </>
                )}
              </button>
            </div>
            <pre className="rounded-lg bg-[#130F26] text-slate-100 p-4 text-[11px] font-mono overflow-x-auto leading-relaxed">
              {activeSnippet}
            </pre>
          </div>
        </div>

        {/* Live Inference Sandbox */}
        <div className="rounded-xl border border-slate-200 bg-white p-6 space-y-4">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div>
              <h2 className="font-display text-base font-bold text-slate-900">
                Live Model Test Sandbox
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                {testModelSource
                  ? testModelSource
                  : latestCompleted
                  ? `${latestCompleted.targetModel} (${(latestCompleted.map50 * 100).toFixed(1)}% mAP${
                      latestCompleted.weightsKey?.endsWith('.pt') ? ' · best.pt' : ''
                    })`
                  : `Testing ${project.targetModel} classes via ${project.baseModel}`}
              </p>
            </div>
            {(testLatency !== null || liveFps !== null) && (
              <div className="font-mono text-xs text-[#0EA5A4] tabular-nums text-right">
                {testLatency !== null ? `${testLatency} ms` : ''}
                {liveFps !== null ? ` · ${liveFps} FPS` : ''}
                {` · ${testDetections.length} obj`}
                {activeDeviceLabel ? ` · ${activeDeviceLabel}` : ''}
                {transportBadge ? ` · ${transportBadge}` : ''}
              </div>
            )}
          </div>

          {/* Source Mode Tabs: Upload Image | Webcam Realtime | RTSP Stream */}
          <div className="grid grid-cols-3 rounded-lg border border-slate-200 bg-slate-50 p-1 gap-1">
            <button
              type="button"
              onClick={() => handleSwitchSourceMode('upload')}
              className={`inline-flex items-center justify-center gap-1.5 rounded-md px-2.5 py-2 text-xs font-semibold transition-colors cursor-pointer ${
                sourceMode === 'upload'
                  ? 'bg-white text-slate-900 shadow-xs border border-slate-200'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              <UploadCloud className="w-3.5 h-3.5 text-[#6927FF]" />
              <span>Upload Image</span>
            </button>
            <button
              type="button"
              onClick={() => handleSwitchSourceMode('webcam')}
              className={`inline-flex items-center justify-center gap-1.5 rounded-md px-2.5 py-2 text-xs font-semibold transition-colors cursor-pointer ${
                sourceMode === 'webcam'
                  ? 'bg-white text-slate-900 shadow-xs border border-slate-200'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              <Camera className="w-3.5 h-3.5 text-[#6927FF]" />
              <span>Webcam Live</span>
            </button>
            <button
              type="button"
              onClick={() => handleSwitchSourceMode('rtsp')}
              className={`inline-flex items-center justify-center gap-1.5 rounded-md px-2.5 py-2 text-xs font-semibold transition-colors cursor-pointer ${
                sourceMode === 'rtsp'
                  ? 'bg-white text-slate-900 shadow-xs border border-slate-200'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              <Video className="w-3.5 h-3.5 text-[#6927FF]" />
              <span>RTSP Stream</span>
            </button>
          </div>

          {/* Inference Runtime Controls: CPU / GPU Device + Confidence */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 rounded-lg border border-slate-200 bg-slate-50/70 p-3">
            <div>
              <div className="flex items-center justify-between mb-1">
                <label className="text-[11px] font-semibold text-slate-700">
                  Inference Device (CPU / GPU)
                </label>
                <span className="text-[10px] font-mono text-slate-500">
                  {gpuAvailable ? hardware?.device.toUpperCase() : 'CPU only'}
                </span>
              </div>
              <div className="grid grid-cols-3 rounded-md border border-slate-300 bg-white overflow-hidden">
                <button
                  type="button"
                  onClick={() => setInferenceDevice('auto')}
                  className={`py-1.5 text-[11px] font-semibold transition-colors cursor-pointer ${
                    inferenceDevice === 'auto'
                      ? 'bg-[#6927FF] text-white'
                      : 'text-slate-700 hover:bg-slate-50'
                  }`}
                >
                  Auto
                </button>
                <button
                  type="button"
                  onClick={() => setInferenceDevice('cpu')}
                  className={`inline-flex items-center justify-center gap-1 py-1.5 text-[11px] font-semibold border-l border-slate-200 transition-colors cursor-pointer ${
                    inferenceDevice === 'cpu'
                      ? 'bg-[#6927FF] text-white'
                      : 'text-slate-700 hover:bg-slate-50'
                  }`}
                >
                  <Cpu className="w-3 h-3" />
                  <span>CPU</span>
                </button>
                <button
                  type="button"
                  onClick={() => setInferenceDevice('gpu')}
                  title={gpuLabel}
                  className={`inline-flex items-center justify-center gap-1 py-1.5 text-[11px] font-semibold border-l border-slate-200 transition-colors cursor-pointer ${
                    inferenceDevice === 'gpu'
                      ? 'bg-[#6927FF] text-white'
                      : gpuAvailable
                      ? 'text-slate-700 hover:bg-slate-50'
                      : 'text-slate-400 hover:bg-slate-50'
                  }`}
                >
                  <Zap className="w-3 h-3" />
                  <span>GPU</span>
                </button>
              </div>
              <p className="text-[10px] text-slate-500 mt-1 truncate">
                {inferenceDevice === 'gpu'
                  ? gpuLabel
                  : inferenceDevice === 'cpu'
                  ? 'Forced CPU inference'
                  : gpuAvailable
                  ? `Auto -> ${gpuLabel}`
                  : 'Auto -> Built-in CPU'}
              </p>
            </div>

            <div>
              <div className="flex items-center justify-between mb-1">
                <label className="text-[11px] font-semibold text-slate-700">
                  Confidence Threshold
                </label>
                <span className="text-[11px] font-mono font-bold text-[#6927FF] tabular-nums">
                  {confThreshold.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0.15}
                max={0.85}
                step={0.05}
                value={confThreshold}
                onChange={(e) => setConfThreshold(Number(e.target.value))}
                className="w-full accent-[#6927FF] mt-1.5"
              />
              <div className="flex justify-between text-[10px] font-mono text-slate-400 mt-0.5">
                <span>0.15 (more boxes)</span>
                <span>0.85 (strict)</span>
              </div>
            </div>

            {sourceMode !== 'upload' && (
              <div className="sm:col-span-2 pt-2 border-t border-slate-200/80 flex flex-wrap items-center justify-between gap-2">
                <label className="text-[11px] font-semibold text-slate-700">
                  Stream Resolution & Bandwidth (Ngrok Speed)
                </label>
                <select
                  value={streamPreset}
                  onChange={(e) =>
                    setStreamPreset(e.target.value as StreamQualityPreset)
                  }
                  className="rounded-md border border-slate-300 bg-white px-2.5 py-1 text-[11px] font-mono text-slate-800 focus:border-[#6927FF] focus:outline-none"
                >
                  {(Object.keys(STREAM_PRESETS) as StreamQualityPreset[]).map(
                    (key) => (
                      <option key={key} value={key}>
                        {STREAM_PRESETS[key].label}
                      </option>
                    )
                  )}
                </select>
              </div>
            )}
          </div>

          <input
            ref={testFileRef}
            type="file"
            accept="image/*"
            onChange={(e) => handleSelectTestFile(e.target.files?.[0])}
            className="hidden"
          />

          {/* ================= MODE 1: UPLOAD IMAGE ================= */}
          {sourceMode === 'upload' && (
            <>
              {!testPreview ? (
                <button
                  type="button"
                  onClick={() => testFileRef.current?.click()}
                  className="w-full h-64 rounded-xl border-2 border-dashed border-slate-300 bg-slate-50 hover:border-[#6927FF]/60 flex flex-col items-center justify-center text-slate-500 transition-colors cursor-pointer"
                >
                  <UploadCloud className="w-8 h-8 text-[#6927FF] mb-2" />
                  <span className="text-sm font-semibold text-slate-800">
                    Upload a test image
                  </span>
                  <span className="text-xs text-slate-500 mt-1">
                    Detects: {project.classes.map((c) => c.name).join(', ')}
                  </span>
                </button>
              ) : (
                <div className="space-y-4">
                  <div className="rounded-lg overflow-hidden bg-slate-950 border border-slate-200 max-h-80 flex items-center justify-center">
                    <div className="relative inline-block max-w-full">
                      <img
                        src={testPreview}
                        alt="Inference test preview"
                        className="max-h-80 max-w-full w-auto h-auto block"
                      />
                      {renderDetectionsOverlay()}
                    </div>
                  </div>

                  {testError && (
                    <div className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
                      {testError}
                    </div>
                  )}

                  <div className="flex items-center justify-between gap-3">
                    <button
                      type="button"
                      onClick={() => testFileRef.current?.click()}
                      className="rounded-lg border border-slate-200 px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50 cursor-pointer"
                    >
                      Choose Another Image
                    </button>
                    <button
                      type="button"
                      onClick={handleRunImageInference}
                      disabled={testing}
                      className="inline-flex items-center gap-2 rounded-lg bg-[#6927FF] hover:bg-[#571CE0] disabled:opacity-60 text-white text-xs font-semibold px-4 py-2 cursor-pointer"
                    >
                      {testing ? (
                        <>
                          <Loader2 className="w-3.5 h-3.5 animate-spin" />
                          <span>Running Inference...</span>
                        </>
                      ) : (
                        <>
                          <Play className="w-3.5 h-3.5" />
                          <span>Run Detection</span>
                        </>
                      )}
                    </button>
                  </div>

                  {renderDetectionLabelsStrip()}
                </div>
              )}
            </>
          )}

          {/* ================= MODE 2: WEBCAM REALTIME ================= */}
          {sourceMode === 'webcam' && (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center gap-2">
                {webcamDevices.length > 0 && (
                  <select
                    value={selectedCameraId}
                    onChange={(e) => {
                      const nextId = e.target.value;
                      setSelectedCameraId(nextId);
                      if (webcamActive) {
                        void handleStartWebcam(nextId);
                      }
                    }}
                    className="flex-1 min-w-[160px] rounded-lg border border-slate-300 px-3 py-2 text-xs bg-white focus:border-[#6927FF] focus:outline-none"
                  >
                    {webcamDevices.map((d, i) => (
                      <option key={d.deviceId || i} value={d.deviceId}>
                        {d.label || `Camera ${i + 1}`}
                      </option>
                    ))}
                  </select>
                )}

                {!webcamActive ? (
                  <button
                    type="button"
                    onClick={() => handleStartWebcam()}
                    disabled={webcamStarting}
                    className="inline-flex items-center gap-2 rounded-lg bg-[#6927FF] hover:bg-[#571CE0] disabled:opacity-60 text-white text-xs font-semibold px-4 py-2 cursor-pointer"
                  >
                    {webcamStarting ? (
                      <>
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                        <span>Starting Camera...</span>
                      </>
                    ) : (
                      <>
                        <Camera className="w-3.5 h-3.5" />
                        <span>Start Webcam Realtime</span>
                      </>
                    )}
                  </button>
                ) : (
                  <>
                    <button
                      type="button"
                      onClick={() => setWebcamAutoInfer((v) => !v)}
                      className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-2 text-xs font-semibold cursor-pointer ${
                        webcamAutoInfer
                          ? 'border-[#0EA5A4]/40 bg-teal-50 text-[#0EA5A4]'
                          : 'border-slate-300 bg-white text-slate-700'
                      }`}
                    >
                      {webcamAutoInfer ? (
                        <>
                          <Pause className="w-3.5 h-3.5" />
                          <span>Pause Detection</span>
                        </>
                      ) : (
                        <>
                          <Play className="w-3.5 h-3.5" />
                          <span>Resume Live</span>
                        </>
                      )}
                    </button>

                    {!webcamAutoInfer && (
                      <button
                        type="button"
                        onClick={handleSingleWebcamSnapshot}
                        disabled={testing}
                        className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white hover:bg-slate-50 px-3 py-2 text-xs font-semibold text-slate-700 cursor-pointer"
                      >
                        <span>Snap Frame</span>
                      </button>
                    )}

                    <button
                      type="button"
                      onClick={stopWebcam}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-red-200 bg-red-50 hover:bg-red-100 text-red-700 text-xs font-semibold px-3.5 py-2 cursor-pointer ml-auto"
                    >
                      <Square className="w-3.5 h-3.5 fill-current" />
                      <span>Stop</span>
                    </button>
                  </>
                )}
              </div>

              <div className="rounded-lg overflow-hidden bg-slate-950 border border-slate-200 min-h-[240px] max-h-80 flex items-center justify-center">
                {webcamActive ? (
                  <div className="relative inline-block max-w-full">
                    <video
                      ref={videoRef}
                      autoPlay
                      playsInline
                      muted
                      className="max-h-80 max-w-full w-auto h-auto block"
                    />
                    {renderDetectionsOverlay()}
                  </div>
                ) : (
                  <div className="text-center p-6 text-slate-400 text-xs space-y-1.5">
                    <Camera className="w-8 h-8 mx-auto text-slate-500" />
                    <div className="font-semibold text-slate-300">
                      Webcam preview idle
                    </div>
                    <div>
                      Klik Start Webcam Realtime untuk uji inferensi langsung dari kamera perangkatmu.
                    </div>
                  </div>
                )}
              </div>

              {testError && (
                <div className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
                  {testError}
                </div>
              )}

              {renderDetectionLabelsStrip()}
            </div>
          )}

          {/* ================= MODE 3: RTSP STREAM ================= */}
          {sourceMode === 'rtsp' && (
            <div className="space-y-4">
              <div className="space-y-2.5">
                <div>
                  <label className="block text-[11px] font-semibold text-slate-700 mb-1">
                    RTSP / IP Camera Stream URL
                  </label>
                  <input
                    type="text"
                    value={rtspUrl}
                    onChange={(e) => setRtspUrl(e.target.value)}
                    disabled={rtspActive || rtspConnecting}
                    placeholder="rtsp://user:password@192.168.1.50:554/stream1"
                    className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs font-mono focus:border-[#6927FF] focus:outline-none disabled:bg-slate-50"
                  />
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <select
                    value={rtspTransport}
                    onChange={(e) =>
                      setRtspTransport(e.target.value === 'udp' ? 'udp' : 'tcp')
                    }
                    disabled={rtspActive || rtspConnecting}
                    className="rounded-lg border border-slate-300 px-2.5 py-2 text-xs font-mono bg-white focus:border-[#6927FF] focus:outline-none"
                  >
                    <option value="tcp">RTSP TCP (Reliable)</option>
                    <option value="udp">RTSP UDP (Low Latency)</option>
                  </select>

                  <select
                    value={rtspTargetFps}
                    onChange={(e) => setRtspTargetFps(Number(e.target.value))}
                    disabled={rtspActive || rtspConnecting}
                    className="rounded-lg border border-slate-300 px-2.5 py-2 text-xs font-mono bg-white focus:border-[#6927FF] focus:outline-none"
                  >
                    <option value={3}>Grab 3 FPS</option>
                    <option value={6}>Grab 6 FPS</option>
                    <option value={10}>Grab 10 FPS</option>
                  </select>

                  {!rtspActive ? (
                    <button
                      type="button"
                      onClick={handleStartRtsp}
                      disabled={rtspConnecting}
                      className="inline-flex items-center gap-2 rounded-lg bg-[#6927FF] hover:bg-[#571CE0] disabled:opacity-60 text-white text-xs font-semibold px-4 py-2 cursor-pointer ml-auto"
                    >
                      {rtspConnecting ? (
                        <>
                          <Loader2 className="w-3.5 h-3.5 animate-spin" />
                          <span>Connecting RTSP...</span>
                        </>
                      ) : (
                        <>
                          <Play className="w-3.5 h-3.5" />
                          <span>Connect & Run Stream</span>
                        </>
                      )}
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={() => void stopRtsp()}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-red-200 bg-red-50 hover:bg-red-100 text-red-700 text-xs font-semibold px-3.5 py-2 cursor-pointer ml-auto"
                    >
                      <Square className="w-3.5 h-3.5 fill-current" />
                      <span>Disconnect</span>
                    </button>
                  )}
                </div>

                {rtspMaskedUrl && rtspActive && (
                  <div className="text-[11px] font-mono text-[#0EA5A4] truncate">
                    Connected: {rtspMaskedUrl}
                  </div>
                )}
              </div>

              <div className="rounded-lg overflow-hidden bg-slate-950 border border-slate-200 min-h-[240px] max-h-80 flex items-center justify-center">
                {rtspFrame ? (
                  <div className="relative inline-block max-w-full">
                    <img
                      src={rtspFrame}
                      alt="RTSP live inference frame"
                      className="max-h-80 max-w-full w-auto h-auto block"
                    />
                    {renderDetectionsOverlay()}
                  </div>
                ) : (
                  <div className="text-center p-6 text-slate-400 text-xs space-y-1.5">
                    <Video className="w-8 h-8 mx-auto text-slate-500" />
                    <div className="font-semibold text-slate-300">
                      RTSP stream idle
                    </div>
                    <div>
                      Masukkan URL RTSP CCTV / NVR / stream kamera untuk menjalankan deteksi realtime.
                    </div>
                  </div>
                )}
              </div>

              {testError && (
                <div className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
                  {testError}
                </div>
              )}

              {renderDetectionLabelsStrip()}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
