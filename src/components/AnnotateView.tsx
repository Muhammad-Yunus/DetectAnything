import { useEffect, useMemo, useState } from 'react';
import {
  Zap,
  Check,
  XCircle,
  Loader2,
  Plus,
  Trash2,
  Edit3,
  ArrowRight,
  ChevronRight,
} from 'lucide-react';
import { apiFetch } from '../lib/api';
import type {
  Project,
  DatasetImage,
  Annotation,
  ProjectClassDef,
  VisionEngineStatus,
} from '../types';
import { AuthImage } from './AuthImage';

interface AnnotateViewProps {
  project: Project;
  images: DatasetImage[];
  annotations: Annotation[];
  onRefresh: () => Promise<void>;
  onOpenEditor: (imageId: string) => void;
  onProceedToTrain: () => void;
}

export function AnnotateView({
  project,
  images,
  annotations,
  onRefresh,
  onOpenEditor,
  onProceedToTrain,
}: AnnotateViewProps) {
  const [classes, setClasses] = useState<ProjectClassDef[]>(project.classes);
  const [threshold, setThreshold] = useState(0.28);
  const [visionStatus, setVisionStatus] = useState<VisionEngineStatus | null>(null);
  const [runningAutodistill, setRunningAutodistill] = useState(false);
  const [autodistillProgress, setAutodistillProgress] = useState<string | null>(null);
  const [autodistillError, setAutodistillError] = useState<string | null>(null);
  const [autodistillSummary, setAutodistillSummary] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<'all' | 'todo' | 'approved' | 'rejected'>('all');
  const [bulkLoading, setBulkLoading] = useState(false);
  const [showAddDatasetModal, setShowAddDatasetModal] = useState(false);
  const [thumbDims, setThumbDims] = useState<Record<string, { w: number; h: number }>>({});

  const isSegmentation =
    project.taskType === 'instance-segmentation' &&
    project.baseModel.toLowerCase().trim() !== 'grounding dino';

  useEffect(() => {
    let active = true;
    apiFetch<VisionEngineStatus>('/api/vision/status')
      .then((res) => {
        if (active) setVisionStatus(res);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, []);

  const annsByImage = useMemo(() => {
    const map = new Map<string, Annotation[]>();
    for (const ann of annotations) {
      const arr = map.get(ann.imageId) || [];
      arr.push(ann);
      map.set(ann.imageId, arr);
    }
    return map;
  }, [annotations]);

  const counts = useMemo(() => {
    return {
      all: images.length,
      todo: images.filter((i) => i.status === 'todo' || i.status === 'unannotated').length,
      approved: images.filter((i) => i.status === 'approved').length,
      rejected: images.filter((i) => i.status === 'rejected').length,
      annotated: images.filter((i) => (annsByImage.get(i.id)?.length || 0) > 0).length,
      unannotated: images.filter((i) => (annsByImage.get(i.id)?.length || 0) === 0).length,
    };
  }, [images, annsByImage]);

  const filteredImages = useMemo(() => {
    if (activeTab === 'todo') {
      return images.filter((i) => i.status === 'todo' || i.status === 'unannotated');
    }
    if (activeTab === 'approved') {
      return images.filter((i) => i.status === 'approved');
    }
    if (activeTab === 'rejected') {
      return images.filter((i) => i.status === 'rejected');
    }
    return images;
  }, [images, activeTab]);

  async function handleRunAutodistill(autoApprove: boolean) {
    setAutodistillError(null);
    setAutodistillSummary(null);
    setAutodistillProgress(null);
    const cleanClasses = classes.filter((c) => c.name.trim().length > 0);
    if (cleanClasses.length === 0) {
      setAutodistillError('Please define at least one class name and prompt.');
      return;
    }

    setRunningAutodistill(true);
    try {
      const status = await apiFetch<VisionEngineStatus>('/api/vision/status');
      setVisionStatus(status);

      const isSam3Active = (status.segmentationModel || '').toLowerCase().includes('sam3');
      const needsOnnxPrepare = status.mode === 'local-onnx' && !status.modelsCached;
      const needsGpuPrepare =
        status.mode === 'python-gpu' &&
        (isSegmentation && isSam3Active
          ? !status.gpuModelsCached?.sam
          : !status.gpuModelsCached?.gdino || (isSegmentation && !status.gpuModelsCached?.sam));

      if (needsOnnxPrepare || needsGpuPrepare) {
        const target = needsGpuPrepare ? 'gpu' : 'onnx';
        setAutodistillProgress(
          isSegmentation
            ? isSam3Active && needsGpuPrepare
              ? `Downloading SAM 3 (${status.segmentationModel}) weights...`
              : `Downloading Grounding DINO + ${needsGpuPrepare ? 'SAM' : 'SlimSAM'} weights...`
            : 'Downloading Grounding DINO weights...'
        );
        await apiFetch('/api/vision/prepare', {
          method: 'POST',
          body: JSON.stringify({ async: true, needSam: isSegmentation, target }),
        });

        // Poll setup status until background download finishes
        while (true) {
          await new Promise((r) => setTimeout(r, 1200));
          const poll = await apiFetch<{
            setup: {
              preparingModels: boolean;
              lastStatus: string;
              lastError: string | null;
              lastMessage: string | null;
              logs: string[];
            };
          }>('/api/vision/setup-status');

          const latestLine = poll.setup.logs[poll.setup.logs.length - 1];
          if (latestLine) {
            setAutodistillProgress(latestLine);
          } else if (poll.setup.lastMessage) {
            setAutodistillProgress(poll.setup.lastMessage);
          }

          if (!poll.setup.preparingModels) {
            if (poll.setup.lastStatus === 'failed') {
              throw new Error(poll.setup.lastError || 'Model preparation failed');
            }
            break;
          }
        }
      }

      // Use chunk size 1 on CPU to avoid reverse-proxy 504 timeouts, larger chunks on CUDA/MPS GPU
      const CHUNK_SIZE = status.gpuVisionReady ? 6 : 1;
      let processed = 0;
      let totalDetections = 0;
      let engineName = status.engine;
      const runStepLabel = isSegmentation ? 'Grounding DINO + SAM' : 'Grounding DINO';

      for (let i = 0; i < images.length; i += CHUNK_SIZE) {
        const chunkIds = images.slice(i, i + CHUNK_SIZE).map((img) => img.id);
        setAutodistillProgress(
          `Running ${runStepLabel} (${processed}/${images.length} images)...`
        );

        const res = await apiFetch<{
          ok: boolean;
          engine?: string;
          results: Array<{ imageId: string; filename: string; detections: number }>;
        }>(`/api/projects/${project.id}/autodistill`, {
          method: 'POST',
          body: JSON.stringify({
            imageIds: chunkIds,
            classes: cleanClasses,
            autoApprove,
            threshold,
          }),
        });

        if (res.engine) engineName = res.engine;
        processed += res.results.length;
        totalDetections += res.results.reduce((s, r) => s + r.detections, 0);
        await onRefresh();
      }

      setAutodistillSummary(
        `${engineName} labeled ${processed} images with ${totalDetections} ${
          isSegmentation ? 'object masks' : 'bounding boxes'
        }.`
      );
    } catch (err) {
      setAutodistillError(
        err instanceof Error ? err.message : 'Autodistill failed'
      );
    } finally {
      setRunningAutodistill(false);
      setAutodistillProgress(null);
    }
  }

  async function handleBulkStatus(status: 'approved' | 'rejected') {
    setBulkLoading(true);
    try {
      await apiFetch(`/api/projects/${project.id}/images/bulk-status`, {
        method: 'POST',
        body: JSON.stringify({ status }),
      });
      await onRefresh();
    } finally {
      setBulkLoading(false);
      setShowAddDatasetModal(false);
    }
  }

  if (images.length === 0) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-12 text-center">
        <h2 className="font-display text-lg font-bold text-slate-900">
          No images to annotate yet
        </h2>
        <p className="text-sm text-slate-500 mt-1">
          Upload images in the Upload Data tab first, then return here to run Autodistill or manual labeling.
        </p>
      </div>
    );
  }

  const activeDetectorLabel = visionStatus?.gpuVisionReady
    ? `Grounding DINO Base (${visionStatus.gpuName || visionStatus.device.toUpperCase()})`
    : 'Grounding DINO (CPU ONNX)';
  const activeSamLabel = visionStatus?.gpuVisionReady
    ? visionStatus.segmentationModel
    : 'SlimSAM (CPU ONNX)';

  const headerModelTitle = isSegmentation
    ? `Auto Label · ${activeDetectorLabel} + ${activeSamLabel}`
    : `Auto Label · ${activeDetectorLabel}`;

  return (
    <div className="space-y-6">
      {/* Top Action Header matching Roboflow Annotate header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl font-bold text-slate-900">
            Autodistill & Annotate
          </h1>
          <p className="text-sm text-slate-500 mt-1">
            {isSegmentation
              ? `Run ${project.baseModel} prompts across your batch, then inspect or edit masks manually.`
              : 'Run Grounding DINO bounding-box prompts across your batch (no SAM mask step needed for Object Detection).'}
          </p>
        </div>

        <div className="flex items-center gap-2.5 flex-wrap">
          <button
            type="button"
            onClick={() => handleBulkStatus('approved')}
            disabled={bulkLoading || counts.annotated === 0}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white hover:bg-slate-50 disabled:opacity-50 text-slate-700 text-xs font-semibold px-3.5 py-2 transition-colors cursor-pointer"
          >
            <Check className="w-3.5 h-3.5 text-[#0EA5A4]" />
            <span>Approve All</span>
          </button>

          <button
            type="button"
            onClick={() => setShowAddDatasetModal(true)}
            disabled={counts.approved === 0}
            className="inline-flex items-center gap-1.5 rounded-lg bg-[#6927FF] hover:bg-[#571CE0] disabled:opacity-50 text-white text-xs font-semibold px-4 py-2 transition-colors cursor-pointer"
          >
            <span>Add Approved to Dataset ({counts.approved})</span>
            <ChevronRight className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Autodistill Prompt Config Card (matching Screenshot 20-31-59-978) */}
      <div className="rounded-xl border border-slate-200 bg-white p-5">
        <div className="flex flex-col lg:flex-row lg:items-start justify-between gap-6">
          <div className="flex-1 space-y-3">
            <div className="flex items-center justify-between gap-3 flex-wrap">
              <div>
                <h2 className="font-display text-sm font-bold text-slate-900">
                  {headerModelTitle}
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  {isSegmentation
                    ? 'Zero-shot vision detection (Grounding DINO) + pixel mask segmentation (SAM) — runs without an LLM.'
                    : 'Zero-shot bounding-box detection (Grounding DINO only — SAM skipped for Object Detection).'}
                </p>
              </div>
              <button
                type="button"
                onClick={() =>
                  setClasses((prev) => [
                    ...prev,
                    {
                      id: crypto.randomUUID(),
                      name: '',
                      prompt: '',
                      color: '#38BDF8',
                    },
                  ])
                }
                className="inline-flex items-center gap-1 rounded-md border border-slate-200 px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50 cursor-pointer"
              >
                <Plus className="w-3.5 h-3.5" />
                <span>Add Class</span>
              </button>
            </div>

            <div className="space-y-2">
              {classes.map((cls, idx) => (
                <div
                  key={cls.id}
                  className="grid grid-cols-1 sm:grid-cols-12 gap-2 items-center"
                >
                  <div className="sm:col-span-4 flex items-center gap-2">
                    <span
                      className="w-3 h-3 rounded-full shrink-0"
                      style={{ backgroundColor: cls.color }}
                    />
                    <input
                      type="text"
                      value={cls.name}
                      onChange={(e) => {
                        const next = [...classes];
                        next[idx] = { ...next[idx], name: e.target.value };
                        setClasses(next);
                      }}
                      placeholder="Class name (e.g. pohon tumbang)"
                      className="w-full rounded-lg border border-slate-300 px-3 py-1.5 text-sm focus:border-[#6927FF] focus:outline-none"
                    />
                  </div>
                  <div className="sm:col-span-7">
                    <input
                      type="text"
                      value={cls.prompt}
                      onChange={(e) => {
                        const next = [...classes];
                        next[idx] = { ...next[idx], prompt: e.target.value };
                        setClasses(next);
                      }}
                      placeholder="Prompt (e.g. a tree trunk cross-section)"
                      className="w-full rounded-lg border border-slate-300 px-3 py-1.5 text-sm focus:border-[#6927FF] focus:outline-none"
                    />
                  </div>
                  <div className="sm:col-span-1 flex justify-end">
                    {classes.length > 1 && (
                      <button
                        type="button"
                        onClick={() =>
                          setClasses((prev) => prev.filter((_, i) => i !== idx))
                        }
                        aria-label="Delete class"
                        className="p-1.5 text-slate-400 hover:text-red-600 cursor-pointer"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Right CTA Column */}
          <div className="lg:w-76 shrink-0 rounded-lg border border-slate-200 bg-slate-50/70 p-4 flex flex-col justify-between space-y-3">
            <div className="text-xs text-slate-600 space-y-1.5">
              <div className="font-semibold text-slate-900">
                Batch Target ({images.length} images)
              </div>
              <p>
                {isSegmentation
                  ? 'Detects & segments objects matching your prompt. Edit any mask manually afterward.'
                  : 'Detects tight bounding boxes matching your prompt. Edit any box manually afterward.'}
              </p>
              <div className="pt-1">
                <div className="flex items-center justify-between text-[11px] font-medium text-slate-700 mb-1">
                  <span>Confidence Threshold</span>
                  <span className="font-mono font-semibold text-[#6927FF] tabular-nums">
                    {threshold.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0.15}
                  max={0.65}
                  step={0.05}
                  value={threshold}
                  onChange={(e) => setThreshold(Number(e.target.value))}
                  className="w-full accent-[#6927FF]"
                />
              </div>
            </div>

            <div className="space-y-2">
              <button
                type="button"
                onClick={() => handleRunAutodistill(false)}
                disabled={runningAutodistill}
                className="w-full inline-flex items-center justify-center gap-2 rounded-lg bg-[#6927FF] hover:bg-[#571CE0] disabled:opacity-60 text-white text-xs font-semibold px-4 py-2.5 transition-colors cursor-pointer"
              >
                {runningAutodistill ? (
                  <>
                    <Loader2 className="w-4 h-4 animate-spin" />
                    <span className="truncate">
                      {autodistillProgress ||
                        (isSegmentation
                          ? 'Running Grounding DINO + SAM...'
                          : 'Running Grounding DINO...')}
                    </span>
                  </>
                ) : (
                  <>
                    <Zap className="w-4 h-4" />
                    <span>Auto-Label Entire Batch</span>
                  </>
                )}
              </button>

              <button
                type="button"
                onClick={() => onOpenEditor(images[0].id)}
                className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg border border-slate-200 bg-white hover:bg-slate-50 text-slate-700 text-xs font-medium px-3 py-2 transition-colors cursor-pointer"
              >
                <Edit3 className="w-3.5 h-3.5" />
                <span>Label Manually in Editor</span>
              </button>
            </div>
          </div>
        </div>

        {autodistillError && (
          <div
            role="alert"
            className="mt-4 rounded-lg border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs text-red-700"
          >
            {autodistillError}
          </div>
        )}
        {autodistillSummary && (
          <div className="mt-4 rounded-lg border border-teal-200 bg-teal-50 px-3.5 py-2.5 text-xs text-teal-800 flex items-center justify-between">
            <span>{autodistillSummary}</span>
            <button
              type="button"
              onClick={() => setAutodistillSummary(null)}
              className="text-teal-700 font-semibold cursor-pointer"
            >
              Dismiss
            </button>
          </div>
        )}
      </div>

      {/* Review Workspace matching Screenshot 20-31-10-590 & 20-31-28-453 */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Progress Summary */}
        <div className="lg:col-span-3 rounded-xl border border-slate-200 bg-white p-5 space-y-5">
          <div>
            <h3 className="font-display text-sm font-bold text-slate-900 mb-2.5">
              Progress
            </h3>
            <div className="h-2.5 w-full rounded-full bg-slate-100 overflow-hidden flex">
              <div
                className="bg-[#0EA5A4] h-full transition-all"
                style={{
                  width: `${(counts.approved / Math.max(1, images.length)) * 100}%`,
                }}
              />
              <div
                className="bg-[#7C3AED] h-full transition-all"
                style={{
                  width: `${
                    (Math.max(0, counts.annotated - counts.approved) /
                      Math.max(1, images.length)) *
                    100
                  }%`,
                }}
              />
              <div
                className="bg-amber-500 h-full transition-all"
                style={{
                  width: `${(counts.rejected / Math.max(1, images.length)) * 100}%`,
                }}
              />
            </div>

            <div className="mt-3 space-y-1.5 text-xs text-slate-600 tabular-nums">
              <div className="font-semibold text-slate-900">
                {images.length} Images
              </div>
              <div className="flex items-center justify-between">
                <span>Approved</span>
                <span className="font-mono font-semibold text-[#0EA5A4]">
                  {counts.approved}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span>Rejected</span>
                <span className="font-mono font-semibold text-amber-600">
                  {counts.rejected}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span>Annotated</span>
                <span className="font-mono font-semibold text-[#6927FF]">
                  {counts.annotated}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span>Unannotated</span>
                <span className="font-mono text-slate-500">
                  {counts.unannotated}
                </span>
              </div>
            </div>
          </div>

          <div className="pt-4 border-t border-slate-100 text-xs space-y-2">
            <div className="font-semibold text-slate-900">Assignment</div>
            <div className="text-slate-600">
              {project.baseModel} Autodistill · Manual Review
            </div>
          </div>

          <div className="pt-4 border-t border-slate-100 flex flex-col gap-2">
            <button
              type="button"
              onClick={() => handleBulkStatus('rejected')}
              disabled={bulkLoading}
              className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg border border-slate-200 px-3 py-2 text-xs font-medium text-slate-600 hover:bg-slate-50 cursor-pointer"
            >
              <XCircle className="w-3.5 h-3.5" />
              <span>Reject All</span>
            </button>
          </div>
        </div>

        {/* Right Thumbnail Grid with SVG Polygon/Box Overlays */}
        <div className="lg:col-span-9 rounded-xl border border-slate-200 bg-white p-5">
          {/* Tabs */}
          <div className="flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-slate-100 mb-4">
            <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
              {(
                [
                  { id: 'all', label: `All (${counts.all})` },
                  { id: 'todo', label: `To Do (${counts.todo})` },
                  { id: 'approved', label: `Approved (${counts.approved})` },
                  { id: 'rejected', label: `Rejected (${counts.rejected})` },
                ] as const
              ).map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap cursor-pointer ${
                    activeTab === tab.id
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>

            <span className="text-xs text-slate-500">
              Click any image to edit boxes & masks manually
            </span>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 xl:grid-cols-5 gap-3.5">
            {filteredImages.map((img) => {
              const imgAnns = annsByImage.get(img.id) || [];
              const dims = thumbDims[img.id] || {
                w: Math.max(1, img.width || 1),
                h: Math.max(1, img.height || 1),
              };
              const isLandscape = dims.w >= dims.h;
              return (
                <button
                  key={img.id}
                  type="button"
                  onClick={() => onOpenEditor(img.id)}
                  className="group text-left rounded-lg border border-slate-200 overflow-hidden hover:border-[#6927FF] transition-colors bg-white cursor-pointer"
                >
                  <div className="aspect-square relative bg-slate-950 overflow-hidden">
                    <div className="absolute inset-0 flex items-center justify-center">
                      <div
                        className="relative"
                        style={{
                          aspectRatio: `${dims.w} / ${dims.h}`,
                          width: isLandscape ? '100%' : 'auto',
                          height: isLandscape ? 'auto' : '100%',
                          maxWidth: '100%',
                          maxHeight: '100%',
                        }}
                      >
                        <AuthImage
                          imageId={img.id}
                          alt={img.filename}
                          variant="thumbnail"
                          onDimensionsLoad={(nw, nh) =>
                            setThumbDims((prev) =>
                              prev[img.id]?.w === nw && prev[img.id]?.h === nh
                                ? prev
                                : { ...prev, [img.id]: { w: nw, h: nh } }
                            )
                          }
                          className="w-full h-full object-fill block"
                        />
                        {/* Real Annotation Overlay aligned 1:1 with image frame */}
                        {imgAnns.length > 0 && (
                          <svg
                            viewBox="0 0 1 1"
                            preserveAspectRatio="none"
                            className="absolute inset-0 w-full h-full pointer-events-none"
                          >
                            {imgAnns.map((ann) => {
                              const clsColor =
                                project.classes.find((c) => c.name === ann.className)
                                  ?.color || '#D4FF00';
                              if (
                                ann.type === 'polygon' &&
                                ann.points &&
                                ann.points.length >= 3
                              ) {
                                const pts = ann.points
                                  .map((p) => `${p.x},${p.y}`)
                                  .join(' ');
                                return (
                                  <polygon
                                    key={ann.id}
                                    points={pts}
                                    fill={clsColor}
                                    fillOpacity={0.42}
                                    stroke={clsColor}
                                    strokeWidth={1.6}
                                    vectorEffect="non-scaling-stroke"
                                  />
                                );
                              }
                              return (
                                <rect
                                  key={ann.id}
                                  x={ann.x}
                                  y={ann.y}
                                  width={ann.w}
                                  height={ann.h}
                                  fill={clsColor}
                                  fillOpacity={0.22}
                                  stroke={clsColor}
                                  strokeWidth={1.8}
                                  vectorEffect="non-scaling-stroke"
                                />
                              );
                            })}
                          </svg>
                        )}
                      </div>
                    </div>

                    {/* Subtle corner status tag */}
                    <span
                      className={`absolute bottom-1.5 left-1.5 px-1.5 py-0.5 rounded text-[10px] font-mono font-semibold ${
                        img.status === 'approved'
                          ? 'bg-emerald-600 text-white'
                          : img.status === 'rejected'
                          ? 'bg-red-600 text-white'
                          : 'bg-[#6927FF] text-white'
                      }`}
                    >
                      {imgAnns.length}
                    </span>
                  </div>

                  <div className="px-2.5 py-2">
                    <p className="text-xs font-medium text-slate-800 truncate">
                      {img.filename}
                    </p>
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {/* Add Approved to Dataset Modal matching Screenshot 20-31-28-453 */}
      {showAddDatasetModal && (
        <div className="fixed inset-0 z-50 bg-slate-900/50 flex items-center justify-center p-4">
          <div className="w-full max-w-md bg-white rounded-xl border border-slate-200 p-6 space-y-5 shadow-xl">
            <div>
              <h2 className="font-display text-lg font-bold text-slate-900">
                Add Images To Dataset
              </h2>
              <p className="text-xs text-slate-500 mt-1">
                Ready to proceed to Smart Preprocessing, Augmentation & YOLO Training.
              </p>
            </div>

            <div className="rounded-lg border border-slate-200 p-4 flex items-center justify-between">
              <span className="text-sm font-medium text-slate-700">
                Approved Labeled Images
              </span>
              <span className="font-mono text-lg font-bold text-slate-900 tabular-nums">
                {counts.approved}
              </span>
            </div>

            <div className="grid grid-cols-3 gap-3 text-center text-xs tabular-nums">
              <div className="rounded-lg bg-purple-50 p-2.5 text-[#5B21B6]">
                <div className="font-mono font-bold text-sm">
                  {images.filter((i) => i.status === 'approved' && i.split === 'train').length}
                </div>
                <div>Train</div>
              </div>
              <div className="rounded-lg bg-sky-50 p-2.5 text-sky-700">
                <div className="font-mono font-bold text-sm">
                  {images.filter((i) => i.status === 'approved' && i.split === 'valid').length}
                </div>
                <div>Valid</div>
              </div>
              <div className="rounded-lg bg-amber-50 p-2.5 text-amber-700">
                <div className="font-mono font-bold text-sm">
                  {images.filter((i) => i.status === 'approved' && i.split === 'test').length}
                </div>
                <div>Test</div>
              </div>
            </div>

            <div className="flex items-center justify-end gap-2.5 pt-2">
              <button
                type="button"
                onClick={() => setShowAddDatasetModal(false)}
                className="rounded-lg border border-slate-200 px-4 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50 cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={() => {
                  setShowAddDatasetModal(false);
                  onProceedToTrain();
                }}
                className="inline-flex items-center gap-1.5 rounded-lg bg-[#6927FF] hover:bg-[#571CE0] text-white text-xs font-semibold px-4 py-2 cursor-pointer"
              >
                <span>Proceed to Smart Train</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
