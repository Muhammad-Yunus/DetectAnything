import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
} from 'react';
import {
  ArrowLeft,
  ChevronLeft,
  ChevronRight,
  Check,
  X,
  MousePointer,
  Square,
  Pentagon,
  Trash2,
  Undo2,
  Sparkles,
  ZoomIn,
  ZoomOut,
  Loader2,
  Save,
  RotateCcw,
} from 'lucide-react';
import { apiFetch } from '../lib/api';
import type {
  Project,
  DatasetImage,
  Annotation,
  PolygonPoint,
  VisionEngineStatus,
} from '../types';
import { AuthImage } from './AuthImage';

interface ManualEditorModalProps {
  project: Project;
  images: DatasetImage[];
  allAnnotations: Annotation[];
  initialImageId: string;
  onClose: () => void;
  onRefresh: () => Promise<void>;
  onGoToTrain: () => void;
}

type ToolMode = 'select' | 'bbox' | 'polygon';

export function ManualEditorModal({
  project,
  images,
  allAnnotations,
  initialImageId,
  onClose,
  onRefresh,
  onGoToTrain,
}: ManualEditorModalProps) {
  const [currentIdx, setCurrentIdx] = useState(() => {
    const idx = images.findIndex((i) => i.id === initialImageId);
    return idx >= 0 ? idx : 0;
  });

  const currentImage = images[currentIdx];

  const [localAnns, setLocalAnns] = useState<Annotation[]>([]);
  const [history, setHistory] = useState<Annotation[][]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [tool, setTool] = useState<ToolMode>('select');
  const [activeClassIdx, setActiveClassIdx] = useState(0);
  const [zoom, setZoom] = useState(1);
  const [saving, setSaving] = useState(false);
  const [aiLoading, setAiLoading] = useState(false);
  const [confirmDeleteImg, setConfirmDeleteImg] = useState(false);
  const [threshold, setThreshold] = useState(0.28);
  const [visionStatus, setVisionStatus] = useState<VisionEngineStatus | null>(null);
  const [statusError, setStatusError] = useState<string | null>(null);
  const [naturalDims, setNaturalDims] = useState<{ w: number; h: number } | null>(null);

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

  // Drawing states (normalized 0..1)
  const [dragBox, setDragBox] = useState<{
    startX: number;
    startY: number;
    currX: number;
    currY: number;
  } | null>(null);
  const [polyPoints, setPolyPoints] = useState<PolygonPoint[]>([]);
  const [movingState, setMovingState] = useState<{
    annId: string;
    mode: 'move' | 'resize';
    startX: number;
    startY: number;
    orig: Annotation;
  } | null>(null);

  const canvasRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!currentImage) return;
    const imgAnns = allAnnotations
      .filter((a) => a.imageId === currentImage.id)
      .map((a) => ({ ...a, points: [...(a.points || [])] }));
    setLocalAnns(imgAnns);
    setHistory([]);
    setSelectedId(null);
    setPolyPoints([]);
    setDragBox(null);
    setStatusError(null);
    setNaturalDims(null);
    setConfirmDeleteImg(false);
  }, [currentImage?.id, allAnnotations]);

  // Keyboard shortcuts (A = Approve, R = Reject, B = Box, P = Polygon, V = Select, Delete = remove)
  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLTextAreaElement ||
        e.target instanceof HTMLSelectElement
      ) {
        return;
      }
      if (e.key === 'Escape') {
        if (polyPoints.length > 0) {
          setPolyPoints([]);
        } else {
          onClose();
        }
      } else if (e.key.toLowerCase() === 'a') {
        void handleSaveAndStatus('approved', true);
      } else if (e.key.toLowerCase() === 'r') {
        void handleSaveAndStatus('rejected', true);
      } else if (e.key.toLowerCase() === 'v') {
        setTool('select');
      } else if (e.key.toLowerCase() === 'b') {
        setTool('bbox');
      } else if (e.key.toLowerCase() === 'p') {
        setTool('polygon');
      } else if (
        (e.key === 'Delete' || e.key === 'Backspace') &&
        selectedId
      ) {
        pushHistory();
        setLocalAnns((prev) => prev.filter((a) => a.id !== selectedId));
        setSelectedId(null);
      }
    }
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [selectedId, polyPoints, localAnns, currentIdx]);

  const activeClass = project.classes[activeClassIdx] ||
    project.classes[0] || { id: 'default', name: 'object', prompt: 'object', color: '#D4FF00' };

  function pushHistory() {
    setHistory((prev) => [...prev.slice(-15), localAnns]);
  }

  function handleUndo() {
    if (history.length === 0) return;
    const prev = history[history.length - 1];
    setHistory((h) => h.slice(0, -1));
    setLocalAnns(prev);
  }

  function getNormCoords(e: ReactPointerEvent<SVGSVGElement>): PolygonPoint {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const y = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    return { x, y };
  }

  function handlePointerDown(e: ReactPointerEvent<SVGSVGElement>) {
    if (!currentImage) return;
    const pt = getNormCoords(e);

    if (tool === 'bbox') {
      setDragBox({ startX: pt.x, startY: pt.y, currX: pt.x, currY: pt.y });
      return;
    }

    if (tool === 'polygon') {
      // Check if clicking close to first vertex to close polygon
      if (polyPoints.length >= 3) {
        const first = polyPoints[0];
        const dist = Math.hypot(pt.x - first.x, pt.y - first.y);
        if (dist < 0.025) {
          finishPolygon(polyPoints);
          return;
        }
      }
      setPolyPoints((prev) => [...prev, pt]);
      return;
    }

    // Select mode: deselect if clicking empty space
    if (e.target === e.currentTarget) {
      setSelectedId(null);
    }
  }

  function handlePointerMove(e: ReactPointerEvent<SVGSVGElement>) {
    const pt = getNormCoords(e);
    if (dragBox) {
      setDragBox((prev) => (prev ? { ...prev, currX: pt.x, currY: pt.y } : null));
      return;
    }

    if (movingState) {
      const dx = pt.x - movingState.startX;
      const dy = pt.y - movingState.startY;
      setLocalAnns((prev) =>
        prev.map((a) => {
          if (a.id !== movingState.annId) return a;
          if (movingState.mode === 'move') {
            const nx = Math.max(0, Math.min(1 - a.w, movingState.orig.x + dx));
            const ny = Math.max(0, Math.min(1 - a.h, movingState.orig.y + dy));
            const actualDx = nx - movingState.orig.x;
            const actualDy = ny - movingState.orig.y;
            return {
              ...a,
              x: nx,
              y: ny,
              points: (movingState.orig.points || []).map((p) => ({
                x: Math.max(0, Math.min(1, p.x + actualDx)),
                y: Math.max(0, Math.min(1, p.y + actualDy)),
              })),
            };
          } else {
            const nw = Math.max(0.02, Math.min(1 - a.x, movingState.orig.w + dx));
            const nh = Math.max(0.02, Math.min(1 - a.y, movingState.orig.h + dy));
            const scaleX = nw / Math.max(0.001, movingState.orig.w);
            const scaleY = nh / Math.max(0.001, movingState.orig.h);
            return {
              ...a,
              w: nw,
              h: nh,
              points: (movingState.orig.points || []).map((p) => ({
                x: a.x + (p.x - movingState.orig.x) * scaleX,
                y: a.y + (p.y - movingState.orig.y) * scaleY,
              })),
            };
          }
        })
      );
    }
  }

  function handlePointerUp() {
    if (dragBox) {
      const x = Math.min(dragBox.startX, dragBox.currX);
      const y = Math.min(dragBox.startY, dragBox.currY);
      const w = Math.abs(dragBox.currX - dragBox.startX);
      const h = Math.abs(dragBox.currY - dragBox.startY);
      setDragBox(null);

      if (w > 0.015 && h > 0.015 && currentImage) {
        pushHistory();
        const newAnn: Annotation = {
          id: crypto.randomUUID(),
          imageId: currentImage.id,
          projectId: project.id,
          className: activeClass.name,
          classId: activeClassIdx,
          type: 'bbox',
          x,
          y,
          w,
          h,
          points: [
            { x, y },
            { x: x + w, y },
            { x: x + w, y: y + h },
            { x, y: y + h },
          ],
          confidence: 1,
          source: 'manual',
        };
        setLocalAnns((prev) => [...prev, newAnn]);
        setSelectedId(newAnn.id);
        setTool('select');
      }
      return;
    }

    if (movingState) {
      setMovingState(null);
    }
  }

  function finishPolygon(pts: PolygonPoint[]) {
    if (pts.length < 3 || !currentImage) {
      setPolyPoints([]);
      return;
    }
    const xs = pts.map((p) => p.x);
    const ys = pts.map((p) => p.y);
    const minX = Math.min(...xs);
    const minY = Math.min(...ys);
    const maxX = Math.max(...xs);
    const maxY = Math.max(...ys);

    pushHistory();
    const newAnn: Annotation = {
      id: crypto.randomUUID(),
      imageId: currentImage.id,
      projectId: project.id,
      className: activeClass.name,
      classId: activeClassIdx,
      type: 'polygon',
      x: minX,
      y: minY,
      w: Math.max(0.01, maxX - minX),
      h: Math.max(0.01, maxY - minY),
      points: pts,
      confidence: 1,
      source: 'manual',
    };
    setLocalAnns((prev) => [...prev, newAnn]);
    setSelectedId(newAnn.id);
    setPolyPoints([]);
    setTool('select');
  }

  async function handleSaveAndStatus(
    newStatus?: 'unannotated' | 'approved' | 'rejected' | 'todo',
    advanceNext = false
  ) {
    if (!currentImage) return;
    setSaving(true);
    setStatusError(null);
    try {
      await apiFetch(`/api/images/${currentImage.id}/annotations`, {
        method: 'PUT',
        body: JSON.stringify({
          annotations: localAnns,
          status: newStatus || currentImage.status,
        }),
      });
      await onRefresh();
      if (advanceNext && currentIdx < images.length - 1) {
        setCurrentIdx((i) => i + 1);
      }
    } catch (err) {
      setStatusError(
        err instanceof Error ? err.message : 'Failed to save annotations'
      );
    } finally {
      setSaving(false);
    }
  }

  async function handleResetImageAnnotations() {
    if (!currentImage) return;
    setSaving(true);
    setStatusError(null);
    try {
      await apiFetch(`/api/images/${currentImage.id}/annotations`, {
        method: 'PUT',
        body: JSON.stringify({
          annotations: [],
          status: 'unannotated',
        }),
      });
      pushHistory();
      setLocalAnns([]);
      setSelectedId(null);
      await onRefresh();
    } catch (err) {
      setStatusError(
        err instanceof Error ? err.message : 'Failed to clear annotations'
      );
    } finally {
      setSaving(false);
    }
  }

  async function handleChangeSplit(newSplit: 'train' | 'valid' | 'test') {
    if (!currentImage || currentImage.split === newSplit) return;
    setSaving(true);
    setStatusError(null);
    try {
      await apiFetch(`/api/images/${currentImage.id}/status`, {
        method: 'PATCH',
        body: JSON.stringify({ split: newSplit }),
      });
      await onRefresh();
    } catch (err) {
      setStatusError(
        err instanceof Error ? err.message : 'Failed to update split'
      );
    } finally {
      setSaving(false);
    }
  }

  async function handleDeleteCurrentImage() {
    if (!currentImage) return;
    setSaving(true);
    setStatusError(null);
    try {
      const remainingAfter = images.length - 1;
      await apiFetch(`/api/images/${currentImage.id}`, { method: 'DELETE' });
      setConfirmDeleteImg(false);
      await onRefresh();
      if (remainingAfter <= 0) {
        onClose();
      } else if (currentIdx >= remainingAfter) {
        setCurrentIdx(remainingAfter - 1);
      }
    } catch (err) {
      setStatusError(
        err instanceof Error ? err.message : 'Failed to delete image'
      );
    } finally {
      setSaving(false);
    }
  }

  async function handleFindObjectsWithAI() {
    if (!currentImage) return;
    setAiLoading(true);
    setStatusError(null);
    try {
      const res = await apiFetch<{ annotations: Annotation[] }>(
        `/api/images/${currentImage.id}/autodistill`,
        {
          method: 'POST',
          body: JSON.stringify({ threshold }),
        }
      );
      pushHistory();
      setLocalAnns(res.annotations);
      await onRefresh();
    } catch (err) {
      setStatusError(
        err instanceof Error ? err.message : 'AI object detection failed'
      );
    } finally {
      setAiLoading(false);
    }
  }

  const classCounts = useMemo(() => {
    const map = new Map<string, number>();
    for (const a of localAnns) {
      map.set(a.className, (map.get(a.className) || 0) + 1);
    }
    return map;
  }, [localAnns]);

  if (!currentImage) return null;

  const aspectRatio = naturalDims
    ? naturalDims.w / naturalDims.h
    : currentImage.width && currentImage.height
    ? currentImage.width / currentImage.height
    : 4 / 3;

  return (
    <div className="fixed inset-0 z-50 bg-[#0F172A] text-white flex flex-col">
      {/* Top Bar matching Screenshot 20-32-24-702 */}
      <header className="h-14 shrink-0 bg-[#131624] border-b border-white/10 px-4 flex items-center justify-between gap-4">
        <div className="flex items-center gap-3 min-w-0">
          <button
            type="button"
            onClick={onClose}
            className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-300 hover:text-white px-2.5 py-1.5 rounded-md hover:bg-white/10 cursor-pointer"
          >
            <ArrowLeft className="w-4 h-4" />
            <span className="hidden sm:inline">Back</span>
          </button>
          <div className="min-w-0">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400 truncate">
              {project.name} · ANNOTATE
            </div>
            <div className="text-xs font-medium text-white truncate">
              {currentImage.filename}
            </div>
          </div>
        </div>

        {/* Center Pagination */}
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={currentIdx <= 0}
            onClick={() => setCurrentIdx((i) => Math.max(0, i - 1))}
            aria-label="Previous image"
            className="p-1.5 rounded-md bg-white/5 hover:bg-white/15 disabled:opacity-30 cursor-pointer"
          >
            <ChevronLeft className="w-4 h-4" />
          </button>
          <span className="font-mono text-xs tabular-nums px-2 text-slate-200">
            {currentIdx + 1} / {images.length}
          </span>
          <button
            type="button"
            disabled={currentIdx >= images.length - 1}
            onClick={() =>
              setCurrentIdx((i) => Math.min(images.length - 1, i + 1))
            }
            aria-label="Next image"
            className="p-1.5 rounded-md bg-white/5 hover:bg-white/15 disabled:opacity-30 cursor-pointer"
          >
            <ChevronRight className="w-4 h-4" />
          </button>
        </div>

        {/* Right Actions */}
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => handleSaveAndStatus(undefined, false)}
            disabled={saving}
            className="inline-flex items-center gap-1.5 rounded-md bg-white/10 hover:bg-white/20 text-xs font-semibold px-3 py-1.5 cursor-pointer"
          >
            {saving ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <Save className="w-3.5 h-3.5" />
            )}
            <span className="hidden sm:inline">Save</span>
          </button>
          <button
            type="button"
            onClick={() => {
              onClose();
              onGoToTrain();
            }}
            className="inline-flex items-center gap-1.5 rounded-md bg-[#6927FF] hover:bg-[#571CE0] text-xs font-semibold px-3.5 py-1.5 cursor-pointer"
          >
            <span>Train</span>
          </button>
        </div>
      </header>

      {/* Main Editor Workspace */}
      <div className="flex-1 flex min-h-0 overflow-hidden">
        {/* Left Sidebar (#1A1E2E) */}
        <aside className="hidden md:flex w-64 shrink-0 bg-[#1A1E2E] border-r border-white/10 flex-col p-4 overflow-y-auto">
          <div className="flex items-center justify-between mb-3">
            <h2 className="text-xs font-semibold text-white">
              Annotations ({localAnns.length})
            </h2>
            <span className="text-[11px] font-mono text-slate-400">
              {currentImage.width}×{currentImage.height}
            </span>
          </div>

          {/* Active Class Selector */}
          <div className="mb-4">
            <label className="block text-[11px] text-slate-400 mb-1">
              Active Draw Class
            </label>
            <select
              value={activeClassIdx}
              onChange={(e) => setActiveClassIdx(Number(e.target.value))}
              className="w-full rounded-md bg-[#111420] border border-white/15 px-2.5 py-1.5 text-xs text-white focus:border-[#6927FF] focus:outline-none"
            >
              {project.classes.map((cls, idx) => (
                <option key={cls.id} value={idx}>
                  {cls.name} ({classCounts.get(cls.name) || 0})
                </option>
              ))}
            </select>
          </div>

          {/* Find Objects with AI button matching Screenshot 20-32-24-702 */}
          <div className="mb-2">
            <div className="flex items-center justify-between text-[10px] text-slate-400 mb-1">
              <span>Confidence</span>
              <span className="font-mono text-purple-300 tabular-nums">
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

          <button
            type="button"
            onClick={handleFindObjectsWithAI}
            disabled={aiLoading}
            title={
              isSegmentation
                ? 'Run Grounding DINO + SAM zero-shot detection & segmentation'
                : 'Run Grounding DINO zero-shot bounding box detection'
            }
            className="w-full inline-flex items-center justify-center gap-2 rounded-lg border border-[#7C3AED]/60 bg-[#6927FF]/20 hover:bg-[#6927FF]/35 text-xs font-semibold text-purple-200 py-2 px-3 mb-1.5 transition-colors cursor-pointer"
          >
            {aiLoading ? (
              <>
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
                <span>
                  {isSegmentation ? 'Grounding DINO + SAM...' : 'Grounding DINO...'}
                </span>
              </>
            ) : (
              <>
                <Sparkles className="w-3.5 h-3.5 text-[#D4FF00]" />
                <span>Find Objects with AI</span>
              </>
            )}
          </button>
          <p className="text-[10px] text-slate-400 text-center mb-4">
            {isSegmentation
              ? `Uses Grounding DINO + ${
                  visionStatus?.gpuVisionReady
                    ? visionStatus.segmentationModel
                    : 'SlimSAM (ONNX)'
                }`
              : `Uses Grounding DINO (${
                  visionStatus?.gpuVisionReady
                    ? visionStatus.device.toUpperCase()
                    : 'ONNX Boxes'
                })`}
          </p>

          {/* Annotation Instances List */}
          <div className="flex-1 space-y-1.5 overflow-y-auto">
            {localAnns.length === 0 ? (
              <p className="text-xs text-slate-500 py-4 text-center">
                No annotations yet. Use Box (B), Polygon (P), or Find Objects with AI.
              </p>
            ) : (
              localAnns.map((ann, idx) => {
                const clsColor =
                  project.classes.find((c) => c.name === ann.className)?.color ||
                  '#D4FF00';
                const isSel = selectedId === ann.id;
                return (
                  <div
                    key={ann.id}
                    onClick={() => setSelectedId(ann.id)}
                    className={`rounded-md px-2.5 py-2 flex items-center justify-between text-xs cursor-pointer transition-colors ${
                      isSel
                        ? 'bg-[#6927FF]/30 border border-[#7C3AED]'
                        : 'bg-white/5 hover:bg-white/10 border border-transparent'
                    }`}
                  >
                    <div className="flex items-center gap-2 min-w-0">
                      <span
                        className="w-2.5 h-2.5 rounded-full shrink-0"
                        style={{ backgroundColor: clsColor }}
                      />
                      <span className="truncate text-slate-200">
                        {ann.className} #{idx + 1}
                      </span>
                    </div>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        pushHistory();
                        setLocalAnns((prev) =>
                          prev.filter((item) => item.id !== ann.id)
                        );
                        if (selectedId === ann.id) setSelectedId(null);
                      }}
                      aria-label="Delete annotation"
                      className="p-1 text-slate-400 hover:text-red-400 cursor-pointer"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                );
              })
            )}
          </div>

          {/* Image Split & Manage Controls */}
          <div className="mt-4 pt-3 border-t border-white/10 space-y-2.5">
            <div>
              <label className="block text-[10px] uppercase tracking-wider text-slate-400 mb-1">
                Dataset Split
              </label>
              <select
                value={currentImage.split}
                onChange={(e) =>
                  handleChangeSplit(e.target.value as 'train' | 'valid' | 'test')
                }
                disabled={saving}
                className="w-full rounded-md bg-[#111420] border border-white/15 px-2.5 py-1.5 text-xs text-white focus:border-[#6927FF] focus:outline-none"
              >
                <option value="train">train</option>
                <option value="valid">valid</option>
                <option value="test">test</option>
              </select>
            </div>

            <button
              type="button"
              onClick={handleResetImageAnnotations}
              disabled={saving || (localAnns.length === 0 && currentImage.status === 'unannotated')}
              className="w-full inline-flex items-center justify-center gap-1.5 rounded-md border border-amber-500/30 bg-amber-950/40 hover:bg-amber-900/50 disabled:opacity-40 text-amber-200 text-[11px] font-semibold py-1.5 px-2.5 cursor-pointer"
            >
              <RotateCcw className="w-3 h-3" />
              <span>Reset Anotasi Gambar</span>
            </button>

            {confirmDeleteImg ? (
              <div className="rounded-md border border-red-500/40 bg-red-950/60 p-2 space-y-2">
                <p className="text-[10px] text-red-200">
                  Hapus gambar ini permanen dari dataset?
                </p>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => setConfirmDeleteImg(false)}
                    disabled={saving}
                    className="flex-1 rounded bg-white/10 hover:bg-white/20 text-[10px] font-semibold text-white py-1 cursor-pointer"
                  >
                    Batal
                  </button>
                  <button
                    type="button"
                    onClick={handleDeleteCurrentImage}
                    disabled={saving}
                    className="flex-1 rounded bg-red-600 hover:bg-red-700 text-[10px] font-semibold text-white py-1 cursor-pointer"
                  >
                    Hapus
                  </button>
                </div>
              </div>
            ) : (
              <button
                type="button"
                onClick={() => setConfirmDeleteImg(true)}
                disabled={saving}
                className="w-full inline-flex items-center justify-center gap-1.5 rounded-md border border-red-500/30 bg-red-950/40 hover:bg-red-900/60 disabled:opacity-40 text-red-200 text-[11px] font-semibold py-1.5 px-2.5 cursor-pointer"
              >
                <Trash2 className="w-3 h-3" />
                <span>Hapus Gambar Ini</span>
              </button>
            )}
          </div>
        </aside>

        {/* Center Canvas Area */}
        <div className="flex-1 relative bg-[#0F172A] flex flex-col items-center justify-center overflow-auto p-6">
          {/* Floating Reject (R) / Approve (A) Bar matching Screenshot 20-32-24-702 */}
          <div className="mb-3 flex items-center gap-2 bg-[#1A1E2E] border border-white/10 rounded-lg p-1.5 shadow-lg z-10">
            <button
              type="button"
              onClick={() => handleSaveAndStatus('rejected', true)}
              disabled={saving}
              className={`px-4 py-1.5 rounded-md text-xs font-semibold transition-colors cursor-pointer ${
                currentImage.status === 'rejected'
                  ? 'bg-red-600 text-white'
                  : 'bg-red-950/60 hover:bg-red-900/70 text-red-200 border border-red-500/30'
              }`}
            >
              Reject (R)
            </button>
            <button
              type="button"
              onClick={() => handleSaveAndStatus('approved', true)}
              disabled={saving}
              className={`px-4 py-1.5 rounded-md text-xs font-semibold transition-colors cursor-pointer ${
                currentImage.status === 'approved'
                  ? 'bg-emerald-600 text-white'
                  : 'bg-emerald-950/60 hover:bg-emerald-900/70 text-emerald-200 border border-emerald-500/30'
              }`}
            >
              Approve (A)
            </button>
          </div>

          {statusError && (
            <div className="mb-2 rounded-md bg-red-900/80 border border-red-500/50 px-3 py-1.5 text-xs text-red-100">
              {statusError}
            </div>
          )}

          {/* Polygon drawing hint */}
          {tool === 'polygon' && (
            <div className="mb-2 flex items-center gap-3 text-xs text-[#D4FF00] bg-[#1A1E2E] px-3 py-1.5 rounded-md border border-[#D4FF00]/40">
              <span>
                Click points to trace mask ({polyPoints.length} points). Click the first dot or Finish to close.
              </span>
              {polyPoints.length >= 3 && (
                <button
                  type="button"
                  onClick={() => finishPolygon(polyPoints)}
                  className="bg-[#D4FF00] text-slate-950 font-semibold px-2 py-0.5 rounded cursor-pointer"
                >
                  Finish Polygon
                </button>
              )}
              {polyPoints.length > 0 && (
                <button
                  type="button"
                  onClick={() => setPolyPoints([])}
                  className="text-slate-300 hover:text-white cursor-pointer"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              )}
            </div>
          )}

          {/* Interactive Image + SVG Annotation Layer */}
          <div
            ref={canvasRef}
            className="relative shadow-2xl border border-white/10 select-none"
            style={{
              width: `${Math.round(680 * zoom)}px`,
              maxWidth: '100%',
              aspectRatio: String(aspectRatio),
            }}
          >
            <AuthImage
              imageId={currentImage.id}
              alt={currentImage.filename}
              onDimensionsLoad={(w, h) => setNaturalDims({ w, h })}
              className="w-full h-full object-fill pointer-events-none block"
            />

            <svg
              viewBox="0 0 1 1"
              preserveAspectRatio="none"
              onPointerDown={handlePointerDown}
              onPointerMove={handlePointerMove}
              onPointerUp={handlePointerUp}
              className={`absolute inset-0 w-full h-full ${
                tool === 'select' ? 'cursor-default' : 'cursor-crosshair'
              }`}
            >
              {localAnns.map((ann) => {
                const clsColor =
                  project.classes.find((c) => c.name === ann.className)?.color ||
                  '#D4FF00';
                const isSel = selectedId === ann.id;
                const hasPoly =
                  ann.type === 'polygon' &&
                  ann.points &&
                  ann.points.length >= 3;

                return (
                  <g key={ann.id}>
                    {hasPoly ? (
                      <polygon
                        points={ann.points.map((p) => `${p.x},${p.y}`).join(' ')}
                        fill={clsColor}
                        fillOpacity={isSel ? 0.55 : 0.38}
                        stroke={clsColor}
                        strokeWidth={isSel ? 0.006 : 0.0035}
                        onPointerDown={(e) => {
                          if (tool !== 'select') return;
                          e.stopPropagation();
                          setSelectedId(ann.id);
                          pushHistory();
                          const pt = getNormCoords(
                            e as unknown as ReactPointerEvent<SVGSVGElement>
                          );
                          setMovingState({
                            annId: ann.id,
                            mode: 'move',
                            startX: pt.x,
                            startY: pt.y,
                            orig: { ...ann, points: [...ann.points] },
                          });
                        }}
                      />
                    ) : null}

                    {/* Bounding box outline */}
                    <rect
                      x={ann.x}
                      y={ann.y}
                      width={ann.w}
                      height={ann.h}
                      fill={hasPoly ? 'transparent' : clsColor}
                      fillOpacity={hasPoly ? 0 : isSel ? 0.32 : 0.18}
                      stroke={clsColor}
                      strokeWidth={isSel ? 0.005 : 0.0025}
                      strokeDasharray={hasPoly && !isSel ? '0.008 0.006' : undefined}
                      onPointerDown={(e) => {
                        if (tool !== 'select') return;
                        e.stopPropagation();
                        setSelectedId(ann.id);
                        pushHistory();
                        const rect =
                          e.currentTarget.ownerSVGElement!.getBoundingClientRect();
                        const x = (e.clientX - rect.left) / rect.width;
                        const y = (e.clientY - rect.top) / rect.height;
                        setMovingState({
                          annId: ann.id,
                          mode: 'move',
                          startX: x,
                          startY: y,
                          orig: { ...ann, points: [...(ann.points || [])] },
                        });
                      }}
                    />

                    {/* Resize handle on selected box */}
                    {isSel && (
                      <rect
                        x={ann.x + ann.w - 0.014}
                        y={ann.y + ann.h - 0.014}
                        width={0.022}
                        height={0.022}
                        fill="#FFFFFF"
                        stroke="#6927FF"
                        strokeWidth={0.004}
                        className="cursor-nwse-resize"
                        onPointerDown={(e) => {
                          e.stopPropagation();
                          pushHistory();
                          const rect =
                            e.currentTarget.ownerSVGElement!.getBoundingClientRect();
                          const x = (e.clientX - rect.left) / rect.width;
                          const y = (e.clientY - rect.top) / rect.height;
                          setMovingState({
                            annId: ann.id,
                            mode: 'resize',
                            startX: x,
                            startY: y,
                            orig: { ...ann, points: [...(ann.points || [])] },
                          });
                        }}
                      />
                    )}
                  </g>
                );
              })}

              {/* Active drag bounding box preview */}
              {dragBox && (
                <rect
                  x={Math.min(dragBox.startX, dragBox.currX)}
                  y={Math.min(dragBox.startY, dragBox.currY)}
                  width={Math.abs(dragBox.currX - dragBox.startX)}
                  height={Math.abs(dragBox.currY - dragBox.startY)}
                  fill={activeClass.color}
                  fillOpacity={0.25}
                  stroke={activeClass.color}
                  strokeWidth={0.004}
                />
              )}

              {/* Active polygon vertices preview */}
              {polyPoints.length > 0 && (
                <g>
                  <polyline
                    points={polyPoints.map((p) => `${p.x},${p.y}`).join(' ')}
                    fill="none"
                    stroke={activeClass.color}
                    strokeWidth={0.004}
                  />
                  {polyPoints.map((p, idx) => (
                    <circle
                      key={idx}
                      cx={p.x}
                      cy={p.y}
                      r={idx === 0 ? 0.012 : 0.007}
                      fill={idx === 0 ? '#FFFFFF' : activeClass.color}
                      stroke="#0F172A"
                      strokeWidth={0.002}
                    />
                  ))}
                </g>
              )}
            </svg>
          </div>

          {/* Bottom-Left Zoom Controls */}
          <div className="absolute bottom-4 left-4 flex items-center gap-1 bg-[#1A1E2E] border border-white/10 rounded-lg p-1 text-xs">
            <button
              type="button"
              onClick={() => setZoom((z) => Math.max(0.5, Number((z - 0.15).toFixed(2))))}
              aria-label="Zoom out"
              className="p-1.5 text-slate-300 hover:text-white hover:bg-white/10 rounded cursor-pointer"
            >
              <ZoomOut className="w-3.5 h-3.5" />
            </button>
            <span className="font-mono tabular-nums px-2 text-slate-200">
              {Math.round(zoom * 100)}%
            </span>
            <button
              type="button"
              onClick={() => setZoom((z) => Math.min(2, Number((z + 0.15).toFixed(2))))}
              aria-label="Zoom in"
              className="p-1.5 text-slate-300 hover:text-white hover:bg-white/10 rounded cursor-pointer"
            >
              <ZoomIn className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => setZoom(1)}
              className="px-2 py-1 text-[11px] font-semibold text-slate-300 hover:text-white hover:bg-white/10 rounded cursor-pointer"
            >
              RESET
            </button>
          </div>
        </div>

        {/* Right Vertical Tool Rail (#1A1E2E) matching Screenshot 20-32-24-702 */}
        <aside className="w-12 shrink-0 bg-[#1A1E2E] border-l border-white/10 flex flex-col items-center py-4 gap-2">
          <button
            type="button"
            onClick={() => setTool('select')}
            title="Select / Move / Resize (V)"
            className={`w-9 h-9 rounded-lg flex items-center justify-center transition-colors cursor-pointer ${
              tool === 'select'
                ? 'bg-[#0EA5A4] text-slate-950'
                : 'text-slate-300 hover:bg-white/10'
            }`}
          >
            <MousePointer className="w-4 h-4" />
          </button>

          <button
            type="button"
            onClick={() => setTool('bbox')}
            title="Draw Bounding Box (B)"
            className={`w-9 h-9 rounded-lg flex items-center justify-center transition-colors cursor-pointer ${
              tool === 'bbox'
                ? 'bg-[#0EA5A4] text-slate-950'
                : 'text-slate-300 hover:bg-white/10'
            }`}
          >
            <Square className="w-4 h-4" />
          </button>

          <button
            type="button"
            onClick={() => setTool('polygon')}
            title="Draw Polygon Mask (P)"
            className={`w-9 h-9 rounded-lg flex items-center justify-center transition-colors cursor-pointer ${
              tool === 'polygon'
                ? 'bg-[#0EA5A4] text-slate-950'
                : 'text-slate-300 hover:bg-white/10'
            }`}
          >
            <Pentagon className="w-4 h-4" />
          </button>

          <div className="w-6 h-px bg-white/10 my-1" />

          <button
            type="button"
            onClick={handleUndo}
            disabled={history.length === 0}
            title="Undo"
            className="w-9 h-9 rounded-lg flex items-center justify-center text-slate-300 hover:bg-white/10 disabled:opacity-30 cursor-pointer"
          >
            <Undo2 className="w-4 h-4" />
          </button>

          <button
            type="button"
            onClick={() => {
              if (!selectedId) return;
              pushHistory();
              setLocalAnns((prev) => prev.filter((a) => a.id !== selectedId));
              setSelectedId(null);
            }}
            disabled={!selectedId}
            title="Delete Selected (Del)"
            className="w-9 h-9 rounded-lg flex items-center justify-center text-slate-300 hover:bg-red-500/20 hover:text-red-400 disabled:opacity-30 cursor-pointer"
          >
            <Trash2 className="w-4 h-4" />
          </button>

          <div className="mt-auto">
            <button
              type="button"
              onClick={() => handleSaveAndStatus('approved', true)}
              title="Approve & Next (A)"
              className="w-9 h-9 rounded-lg bg-emerald-600/80 hover:bg-emerald-500 text-white flex items-center justify-center cursor-pointer"
            >
              <Check className="w-4 h-4" />
            </button>
          </div>
        </aside>
      </div>
    </div>
  );
}
