import { useRef, useState } from 'react';
import {
  Download,
  Copy,
  Check,
  UploadCloud,
  Loader2,
  Play,
} from 'lucide-react';
import { apiFetch, buildAuthHeaders } from '../lib/api';
import type { Project, DatasetVersion, TrainingRun, PolygonPoint } from '../types';

interface ExportDeployViewProps {
  project: Project;
  versions: DatasetVersion[];
  trainingRuns: TrainingRun[];
  initialVersionId?: string | null;
}

const EXPORT_FORMATS = [
  'YOLOv11',
  'YOLOv8',
  'YOLOv5',
  'YOLO-NAS',
];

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
  const [downloading, setDownloading] = useState(false);
  const [copied, setCopied] = useState(false);
  const [downloadError, setDownloadError] = useState<string | null>(null);

  // Live Inference Test state
  const testFileRef = useRef<HTMLInputElement | null>(null);
  const [testPreview, setTestPreview] = useState<string | null>(null);
  const [testMime, setTestMime] = useState('image/jpeg');
  const [testing, setTesting] = useState(false);
  const [testError, setTestError] = useState<string | null>(null);
  const [testLatency, setTestLatency] = useState<number | null>(null);
  const [testModelSource, setTestModelSource] = useState<string | null>(null);
  const [testDetections, setTestDetections] = useState<
    Array<{
      className: string;
      x: number;
      y: number;
      w: number;
      h: number;
      points: PolygonPoint[];
      confidence: number;
    }>
  >([]);

  const latestCompleted = trainingRuns.find((r) => r.status === 'completed');

  const pythonSnippet = `from ultralytics import YOLO

# Load exported DetectAnything ${project.targetModel} config
model = YOLO("${project.targetModel.toLowerCase()}.pt")

# Train or fine-tune using your exported RustFS dataset bundle
results = model.train(data="data.yaml", epochs=50, imgsz=640)

# Run edge inference
preds = model.predict("sample.jpg", conf=0.35)`;

  async function handleDownloadZip() {
    setDownloading(true);
    setDownloadError(null);
    try {
      const qs = new URLSearchParams({ format });
      if (selectedVersionId) qs.set('versionId', selectedVersionId);

      const res = await fetch(
        `/api/projects/${project.id}/export?${qs.toString()}`,
        {
          headers: buildAuthHeaders(),
          credentials: 'include',
        }
      );
      if (!res.ok) throw new Error('Export download failed');
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${project.slug}-${format.toLowerCase()}.zip`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      setDownloadError(
        err instanceof Error ? err.message : 'Failed to download ZIP'
      );
    } finally {
      setDownloading(false);
    }
  }

  function handleCopyCode() {
    void navigator.clipboard.writeText(pythonSnippet);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  }

  function handleSelectTestFile(file: File | undefined) {
    if (!file) return;
    setTestMime(file.type || 'image/jpeg');
    setTestDetections([]);
    setTestLatency(null);
    setTestError(null);
    const reader = new FileReader();
    reader.onload = () => {
      setTestPreview(String(reader.result || ''));
    };
    reader.readAsDataURL(file);
  }

  async function handleRunInference() {
    if (!testPreview) return;
    setTesting(true);
    setTestError(null);
    try {
      const res = await apiFetch<{
        detections: Array<{
          className: string;
          x: number;
          y: number;
          w: number;
          h: number;
          points: PolygonPoint[];
          confidence: number;
        }>;
        inferenceMs: number;
        modelSource?: string;
      }>(`/api/projects/${project.id}/test-inference`, {
        method: 'POST',
        body: JSON.stringify({
          imageBase64: testPreview,
          mimeType: testMime,
        }),
      });
      setTestDetections(res.detections);
      setTestLatency(res.inferenceMs);
      setTestModelSource(res.modelSource || null);
    } catch (err) {
      setTestError(
        err instanceof Error ? err.message : 'Inference test failed'
      );
    } finally {
      setTesting(false);
    }
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-display text-2xl font-bold text-slate-900">
          Export & Deploy
        </h1>
        <p className="text-sm text-slate-500 mt-1">
          Download your {format} TXT annotations, YAML config, and model artifacts from RustFS, or test detection live.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-start">
        {/* Export ZIP Card matching Screenshot 20-32-20-596 */}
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
              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                  Dataset Version
                </label>
                <select
                  value={selectedVersionId}
                  onChange={(e) => setSelectedVersionId(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 px-3.5 py-2 text-sm bg-white focus:border-[#6927FF] focus:outline-none"
                >
                  {versions.map((v) => (
                    <option key={v.id} value={v.id}>
                      v{v.versionNumber} · {v.name} ({v.totalAugmentedImages} imgs)
                    </option>
                  ))}
                </select>
              </div>
            )}

            {downloadError && (
              <div className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
                {downloadError}
              </div>
            )}

            <button
              type="button"
              onClick={handleDownloadZip}
              disabled={downloading}
              className="w-full inline-flex items-center justify-center gap-2 rounded-lg bg-[#6927FF] hover:bg-[#571CE0] disabled:opacity-60 text-white text-sm font-semibold px-4 py-2.5 transition-colors cursor-pointer"
            >
              {downloading ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  <span>Bundling ZIP from RustFS...</span>
                </>
              ) : (
                <>
                  <Download className="w-4 h-4" />
                  <span>Download {format} ZIP Bundle</span>
                </>
              )}
            </button>
          </div>

          {/* Code Snippet */}
          <div className="pt-4 border-t border-slate-100">
            <div className="flex items-center justify-between mb-2">
              <span className="text-xs font-semibold text-slate-700">
                Ultralytics {format} Python Snippet
              </span>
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
              {pythonSnippet}
            </pre>
          </div>
        </div>

        {/* Live Inference Sandbox */}
        <div className="rounded-xl border border-slate-200 bg-white p-6 space-y-5">
          <div className="flex items-center justify-between">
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
            {testLatency !== null && (
              <span className="font-mono text-xs text-[#0EA5A4] tabular-nums">
                {testLatency} ms · {testDetections.length} objects
              </span>
            )}
          </div>

          <input
            ref={testFileRef}
            type="file"
            accept="image/*"
            onChange={(e) => handleSelectTestFile(e.target.files?.[0])}
            className="hidden"
          />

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
                  {testDetections.length > 0 && (
                    <svg
                      viewBox="0 0 1 1"
                      preserveAspectRatio="none"
                      className="absolute inset-0 w-full h-full pointer-events-none"
                    >
                      {testDetections.map((det, idx) => {
                        const clsColor =
                          project.classes.find((c) => c.name === det.className)
                            ?.color || '#D4FF00';
                        return (
                          <g key={idx}>
                            {det.points && det.points.length >= 3 && (
                              <polygon
                                points={det.points
                                  .map((p) => `${p.x},${p.y}`)
                                  .join(' ')}
                                fill={clsColor}
                                fillOpacity={0.35}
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
                  )}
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
                  onClick={handleRunInference}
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

              {testDetections.length > 0 && (
                <div className="rounded-lg border border-slate-200 divide-y divide-slate-100 text-xs">
                  {testDetections.map((d, i) => (
                    <div
                      key={i}
                      className="px-3 py-2 flex items-center justify-between"
                    >
                      <span className="font-semibold text-slate-800">
                        {d.className}
                      </span>
                      <span className="font-mono text-[#0EA5A4] tabular-nums">
                        {(d.confidence * 100).toFixed(1)}%
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
