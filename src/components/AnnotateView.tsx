import { useEffect, useMemo, useRef, useState } from 'react';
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
  Square,
  Play,
  RotateCcw,
  Save,
  CheckSquare,
  AlertTriangle,
  Pencil,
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
  onProjectDeleted?: () => Promise<void>;
}

type ConfirmAction =
  | { kind: 'delete-selected'; ids: string[] }
  | { kind: 'delete-single'; id: string; filename: string }
  | { kind: 'reset-selected'; ids: string[] }
  | { kind: 'reset-all' }
  | { kind: 'delete-all-images' }
  | { kind: 'delete-project' };

export function AnnotateView({
  project,
  images,
  annotations,
  onRefresh,
  onOpenEditor,
  onProceedToTrain,
  onProjectDeleted,
}: AnnotateViewProps) {
  const [classes, setClasses] = useState<ProjectClassDef[]>(project.classes);
  const [classesDirty, setClassesDirty] = useState(false);
  const [savingClasses, setSavingClasses] = useState(false);
  const [threshold, setThreshold] = useState(0.28);
  const [visionStatus, setVisionStatus] = useState<VisionEngineStatus | null>(null);
  const [runningAutodistill, setRunningAutodistill] = useState(false);
  const [stoppingRequested, setStoppingRequested] = useState(false);
  const [autodistillProgress, setAutodistillProgress] = useState<string | null>(null);
  const [autodistillCurrent, setAutodistillCurrent] = useState<{
    done: number;
    total: number;
    runDone: number;
    runTotal: number;
  } | null>(null);
  const [autodistillError, setAutodistillError] = useState<string | null>(null);
  const [autodistillSummary, setAutodistillSummary] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<
    'all' | 'unprocessed' | 'todo' | 'approved' | 'rejected'
  >('all');
  const [bulkLoading, setBulkLoading] = useState(false);
  const [showAddDatasetModal, setShowAddDatasetModal] = useState(false);
  const [thumbDims, setThumbDims] = useState<Record<string, { w: number; h: number }>>({});
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set());
  const [confirmAction, setConfirmAction] = useState<ConfirmAction | null>(null);
  const [editingDatasetName, setEditingDatasetName] = useState(false);
  const [datasetNameDraft, setDatasetNameDraft] = useState(project.name);

  const stopRequestedRef = useRef(false);
  const abortControllerRef = useRef<AbortController | null>(null);

  const isSegmentation =
    project.taskType === 'instance-segmentation' &&
    project.baseModel.toLowerCase().trim() !== 'grounding dino';

  // Keep classes & project name synced when workspace updates externally
  useEffect(() => {
    setClasses(project.classes);
    setClassesDirty(false);
  }, [project.id, project.classes]);

  useEffect(() => {
    setDatasetNameDraft(project.name);
    setEditingDatasetName(false);
  }, [project.id, project.name]);

  // Drop stale selected IDs if images were deleted
  useEffect(() => {
    setSelectedIds((prev) => {
      if (prev.size === 0) return prev;
      const valid = new Set(images.map((i) => i.id));
      let changed = false;
      const next = new Set<string>();
      for (const id of prev) {
        if (valid.has(id)) next.add(id);
        else changed = true;
      }
      return changed ? next : prev;
    });
  }, [images]);

  // Abort ongoing fetch if component unmounts
  useEffect(() => {
    return () => {
      stopRequestedRef.current = true;
      abortControllerRef.current?.abort();
    };
  }, []);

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

  const isImageProcessed = (img: DatasetImage) =>
    img.status !== 'unannotated' || (annsByImage.get(img.id)?.length || 0) > 0;

  const unprocessedImages = useMemo(
    () => images.filter((i) => !isImageProcessed(i)),
    [images, annsByImage]
  );

  const counts = useMemo(() => {
    const processed = images.filter((i) => isImageProcessed(i)).length;
    const remaining = images.length - processed;
    return {
      all: images.length,
      processed,
      remaining,
      todo: images.filter((i) => i.status === 'todo' || i.status === 'unannotated').length,
      approved: images.filter((i) => i.status === 'approved').length,
      rejected: images.filter((i) => i.status === 'rejected').length,
      annotated: images.filter((i) => (annsByImage.get(i.id)?.length || 0) > 0).length,
      unannotated: images.filter((i) => (annsByImage.get(i.id)?.length || 0) === 0).length,
    };
  }, [images, annsByImage]);

  const filteredImages = useMemo(() => {
    if (activeTab === 'unprocessed') {
      return images.filter((i) => !isImageProcessed(i));
    }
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
  }, [images, activeTab, annsByImage]);

  async function handleSaveClasses() {
    const cleanClasses = classes.filter((c) => c.name.trim().length > 0);
    if (cleanClasses.length === 0) {
      setAutodistillError('Tambahkan minimal satu nama class sebelum menyimpan.');
      return;
    }
    setSavingClasses(true);
    setAutodistillError(null);
    setAutodistillSummary(null);
    try {
      await apiFetch(`/api/projects/${project.id}`, {
        method: 'PATCH',
        body: JSON.stringify({ classes: cleanClasses }),
      });
      await onRefresh();
      setClassesDirty(false);
      setAutodistillSummary('Perubahan class & prompt berhasil disimpan.');
    } catch (err) {
      setAutodistillError(
        err instanceof Error ? err.message : 'Gagal menyimpan class'
      );
    } finally {
      setSavingClasses(false);
    }
  }

  async function handleSaveDatasetName() {
    const trimmed = datasetNameDraft.trim();
    if (!trimmed) return;
    setBulkLoading(true);
    setAutodistillError(null);
    try {
      await apiFetch(`/api/projects/${project.id}`, {
        method: 'PATCH',
        body: JSON.stringify({ name: trimmed }),
      });
      await onRefresh();
      setEditingDatasetName(false);
      setAutodistillSummary(`Nama dataset diubah menjadi "${trimmed}".`);
    } catch (err) {
      setAutodistillError(
        err instanceof Error ? err.message : 'Gagal mengubah nama dataset'
      );
    } finally {
      setBulkLoading(false);
    }
  }

  function handleStopAutodistill() {
    if (!runningAutodistill) return;
    stopRequestedRef.current = true;
    setStoppingRequested(true);
    setAutodistillProgress('Menghentikan setelah proses saat ini selesai...');
    abortControllerRef.current?.abort();
  }

  async function handleRunAutodistill(options: {
    autoApprove: boolean;
    targetIds?: string[];
    forceReprocess?: boolean;
  }) {
    const { autoApprove, targetIds, forceReprocess = false } = options;
    setAutodistillError(null);
    setAutodistillSummary(null);
    setAutodistillProgress(null);
    setStoppingRequested(false);
    stopRequestedRef.current = false;

    const cleanClasses = classes.filter((c) => c.name.trim().length > 0);
    if (cleanClasses.length === 0) {
      setAutodistillError('Please define at least one class name and prompt.');
      return;
    }

    const queueImages = targetIds
      ? images.filter((img) => targetIds.includes(img.id))
      : forceReprocess
      ? images
      : unprocessedImages;

    if (queueImages.length === 0) {
      setAutodistillSummary(
        'Semua gambar sudah diproses. Pilih gambar tertentu atau reset anotasi jika ingin memproses ulang.'
      );
      return;
    }

    setRunningAutodistill(true);
    const alreadyDoneBeforeRun = forceReprocess
      ? targetIds
        ? Math.max(0, counts.processed - queueImages.filter(isImageProcessed).length)
        : 0
      : counts.processed;
    setAutodistillCurrent({
      done: alreadyDoneBeforeRun,
      total: images.length,
      runDone: 0,
      runTotal: queueImages.length,
    });

    let processedThisRun = 0;
    let skippedThisRun = 0;
    let totalDetections = 0;
    let engineName = 'Autodistill';
    let wasStopped = false;

    try {
      const status = await apiFetch<VisionEngineStatus>('/api/vision/status');
      setVisionStatus(status);
      engineName = status.engine;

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

        while (true) {
          if (stopRequestedRef.current) {
            wasStopped = true;
            break;
          }
          await new Promise((r) => setTimeout(r, 1200));
          if (stopRequestedRef.current) {
            wasStopped = true;
            break;
          }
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

      if (!wasStopped) {
        // Small chunks make Stop responsive and prevent losing progress or proxy timeouts
        const CHUNK_SIZE = status.gpuVisionReady ? 2 : 1;
        const runStepLabel = isSegmentation ? 'Grounding DINO + SAM' : 'Grounding DINO';

        for (let i = 0; i < queueImages.length; i += CHUNK_SIZE) {
          if (stopRequestedRef.current) {
            wasStopped = true;
            break;
          }

          const chunkIds = queueImages.slice(i, i + CHUNK_SIZE).map((img) => img.id);
          setAutodistillProgress(
            `Running ${runStepLabel} (${processedThisRun}/${queueImages.length} in queue · ${
              alreadyDoneBeforeRun + processedThisRun
            }/${images.length} total)...`
          );

          const controller = new AbortController();
          abortControllerRef.current = controller;

          try {
            const res = await apiFetch<{
              ok: boolean;
              engine?: string;
              skipped?: number;
              results: Array<{ imageId: string; filename: string; detections: number }>;
            }>(`/api/projects/${project.id}/autodistill`, {
              method: 'POST',
              signal: controller.signal,
              body: JSON.stringify({
                imageIds: chunkIds,
                classes: cleanClasses,
                autoApprove,
                threshold,
                skipProcessed: !forceReprocess,
                forceReprocess,
              }),
            });

            if (res.engine) engineName = res.engine;
            processedThisRun += res.results.length;
            skippedThisRun += res.skipped || 0;
            totalDetections += res.results.reduce((s, r) => s + r.detections, 0);
            setAutodistillCurrent({
              done: alreadyDoneBeforeRun + processedThisRun,
              total: images.length,
              runDone: processedThisRun,
              runTotal: queueImages.length,
            });
            setClassesDirty(false);
            await onRefresh();
          } catch (chunkErr) {
            if (
              stopRequestedRef.current ||
              (chunkErr instanceof DOMException && chunkErr.name === 'AbortError')
            ) {
              wasStopped = true;
              await onRefresh().catch(() => {});
              break;
            }
            throw chunkErr;
          } finally {
            abortControllerRef.current = null;
          }
        }
      }

      if (wasStopped) {
        const remainingAfterStop = Math.max(
          0,
          queueImages.length - processedThisRun - skippedThisRun
        );
        setAutodistillSummary(
          `Proses anotasi dihentikan (${processedThisRun} gambar baru diproses, ${totalDetections} ${
            isSegmentation ? 'mask' : 'box'
          } disimpan). Tersisa ${remainingAfterStop} gambar — klik Continue untuk melanjutkan tanpa mengulang dari awal.`
        );
      } else {
        const skipText =
          skippedThisRun > 0 ? ` (${skippedThisRun} gambar sudah ada dilewati)` : '';
        setAutodistillSummary(
          `${engineName} melabeli ${processedThisRun} gambar dengan ${totalDetections} ${
            isSegmentation ? 'object masks' : 'bounding boxes'
          }${skipText}.`
        );
      }
    } catch (err) {
      await onRefresh().catch(() => {});
      setAutodistillError(
        err instanceof Error ? err.message : 'Autodistill failed'
      );
    } finally {
      abortControllerRef.current = null;
      stopRequestedRef.current = false;
      setStoppingRequested(false);
      setRunningAutodistill(false);
      setAutodistillProgress(null);
      setAutodistillCurrent(null);
    }
  }

  async function handleBulkStatus(
    status: 'approved' | 'rejected',
    imageIds?: string[]
  ) {
    setBulkLoading(true);
    setAutodistillError(null);
    try {
      await apiFetch(`/api/projects/${project.id}/images/bulk-status`, {
        method: 'POST',
        body: JSON.stringify({ status, ...(imageIds?.length ? { imageIds } : {}) }),
      });
      await onRefresh();
    } catch (err) {
      setAutodistillError(
        err instanceof Error ? err.message : 'Bulk status update failed'
      );
    } finally {
      setBulkLoading(false);
      setShowAddDatasetModal(false);
    }
  }

  async function executeConfirmAction() {
    if (!confirmAction) return;
    const action = confirmAction;
    setConfirmAction(null);
    setBulkLoading(true);
    setAutodistillError(null);
    setAutodistillSummary(null);

    try {
      if (action.kind === 'delete-single') {
        await apiFetch(`/api/images/${action.id}`, { method: 'DELETE' });
        setSelectedIds((prev) => {
          const next = new Set(prev);
          next.delete(action.id);
          return next;
        });
        await onRefresh();
        setAutodistillSummary(`Gambar "${action.filename}" berhasil dihapus.`);
      } else if (action.kind === 'delete-selected') {
        const res = await apiFetch<{ deleted: number }>(
          `/api/projects/${project.id}/images/bulk-delete`,
          {
            method: 'POST',
            body: JSON.stringify({ imageIds: action.ids }),
          }
        );
        setSelectedIds(new Set());
        await onRefresh();
        setAutodistillSummary(`${res.deleted} gambar berhasil dihapus.`);
      } else if (action.kind === 'delete-all-images') {
        const res = await apiFetch<{ deleted: number }>(
          `/api/projects/${project.id}/images/bulk-delete`,
          {
            method: 'POST',
            body: JSON.stringify({ deleteAll: true }),
          }
        );
        setSelectedIds(new Set());
        await onRefresh();
        setAutodistillSummary(`Semua ${res.deleted} gambar di dataset telah dihapus.`);
      } else if (action.kind === 'reset-selected') {
        const res = await apiFetch<{ reset: number }>(
          `/api/projects/${project.id}/images/bulk-clear-annotations`,
          {
            method: 'POST',
            body: JSON.stringify({ imageIds: action.ids }),
          }
        );
        setSelectedIds(new Set());
        await onRefresh();
        setAutodistillSummary(
          `Anotasi pada ${res.reset} gambar telah direset dan siap diproses ulang.`
        );
      } else if (action.kind === 'reset-all') {
        const res = await apiFetch<{ reset: number }>(
          `/api/projects/${project.id}/images/bulk-clear-annotations`,
          {
            method: 'POST',
            body: JSON.stringify({ clearAll: true }),
          }
        );
        setSelectedIds(new Set());
        await onRefresh();
        setAutodistillSummary(
          `Semua anotasi (${res.reset} gambar) direset ke Unprocessed.`
        );
      } else if (action.kind === 'delete-project') {
        await apiFetch(`/api/projects/${project.id}`, { method: 'DELETE' });
        if (onProjectDeleted) {
          await onProjectDeleted();
        }
      }
    } catch (err) {
      setAutodistillError(
        err instanceof Error ? err.message : 'Operasi gagal dijalankan'
      );
    } finally {
      setBulkLoading(false);
    }
  }

  function toggleSelectImage(id: string) {
    setSelectedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }

  function selectFilteredAll() {
    setSelectedIds(new Set(filteredImages.map((i) => i.id)));
  }

  function selectAllUnprocessed() {
    setSelectedIds(new Set(unprocessedImages.map((i) => i.id)));
  }

  const confirmDialogCopy = useMemo(() => {
    if (!confirmAction) return null;
    switch (confirmAction.kind) {
      case 'delete-single':
        return {
          title: 'Hapus Gambar',
          body: `Hapus gambar "${confirmAction.filename}" beserta seluruh anotasinya dari dataset? Tindakan ini tidak bisa dibatalkan.`,
          confirmLabel: 'Hapus Gambar',
          destructive: true,
        };
      case 'delete-selected':
        return {
          title: `Hapus ${confirmAction.ids.length} Gambar Terpilih`,
          body: 'Gambar beserta seluruh anotasi yang terpilih akan dihapus permanen dari penyimpanan dan database.',
          confirmLabel: `Hapus (${confirmAction.ids.length})`,
          destructive: true,
        };
      case 'reset-selected':
        return {
          title: `Reset Anotasi (${confirmAction.ids.length} Gambar)`,
          body: 'Anotasi pada gambar terpilih akan dihapus dan statusnya dikembalikan ke Unprocessed sehingga bisa di-Continue/label ulang.',
          confirmLabel: 'Reset Anotasi',
          destructive: false,
        };
      case 'reset-all':
        return {
          title: 'Reset Semua Anotasi Dataset',
          body: `Semua anotasi pada ${images.length} gambar akan dihapus dan dikembalikan ke Unprocessed. File gambar tetap aman.`,
          confirmLabel: 'Reset Semua',
          destructive: false,
        };
      case 'delete-all-images':
        return {
          title: 'Hapus Semua Gambar di Dataset',
          body: `Seluruh ${images.length} gambar dan anotasinya akan dihapus permanen dari proyek "${project.name}". Proyek tetap ada agar Anda bisa upload ulang.`,
          confirmLabel: 'Hapus Semua Gambar',
          destructive: true,
        };
      case 'delete-project':
        return {
          title: 'Hapus Seluruh Dataset / Proyek',
          body: `Proyek "${project.name}" beserta seluruh gambar, anotasi, versi, dan histori training akan dihapus permanen.`,
          confirmLabel: 'Hapus Dataset Utuh',
          destructive: true,
        };
    }
  }, [confirmAction, images.length, project.name]);

  if (images.length === 0) {
    return (
      <div className="space-y-4">
        <div className="rounded-xl border border-slate-200 bg-white p-12 text-center">
          <h2 className="font-display text-lg font-bold text-slate-900">
            No images to annotate yet
          </h2>
          <p className="text-sm text-slate-500 mt-1">
            Upload images in the Upload Data tab first, then return here to run Autodistill or manual labeling.
          </p>
        </div>

        <div className="flex justify-end">
          <button
            type="button"
            onClick={() => setConfirmAction({ kind: 'delete-project' })}
            className="inline-flex items-center gap-1.5 rounded-lg border border-red-200 bg-white hover:bg-red-50 text-red-700 text-xs font-semibold px-3.5 py-2 transition-colors cursor-pointer"
          >
            <Trash2 className="w-3.5 h-3.5" />
            <span>Hapus Dataset Utuh</span>
          </button>
        </div>

        {confirmAction && confirmDialogCopy && (
          <div className="fixed inset-0 z-50 bg-slate-900/50 flex items-center justify-center p-4">
            <div className="w-full max-w-md bg-white rounded-xl border border-slate-200 p-6 space-y-4 shadow-xl">
              <div className="flex items-start gap-3">
                <div className="w-9 h-9 rounded-lg bg-red-50 text-red-600 flex items-center justify-center shrink-0">
                  <AlertTriangle className="w-5 h-5" />
                </div>
                <div>
                  <h2 className="font-display text-base font-bold text-slate-900">
                    {confirmDialogCopy.title}
                  </h2>
                  <p className="text-xs text-slate-600 mt-1">{confirmDialogCopy.body}</p>
                </div>
              </div>
              <div className="flex items-center justify-end gap-2 pt-2">
                <button
                  type="button"
                  onClick={() => setConfirmAction(null)}
                  className="rounded-lg border border-slate-200 px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50 cursor-pointer"
                >
                  Batal
                </button>
                <button
                  type="button"
                  onClick={executeConfirmAction}
                  disabled={bulkLoading}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-red-600 hover:bg-red-700 disabled:opacity-60 text-white text-xs font-semibold px-4 py-2 cursor-pointer"
                >
                  {bulkLoading && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                  <span>{confirmDialogCopy.confirmLabel}</span>
                </button>
              </div>
            </div>
          </div>
        )}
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

  const primaryCtaLabel =
    counts.remaining === 0
      ? 'Semua Gambar Sudah Diproses'
      : counts.processed > 0
      ? `Continue Auto-Label (${counts.remaining} tersisa)`
      : `Start Auto-Label (${counts.remaining} gambar)`;

  return (
    <div className="space-y-6">
      {/* Top Action Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div className="min-w-0">
          {editingDatasetName ? (
            <div className="flex items-center gap-2">
              <input
                type="text"
                value={datasetNameDraft}
                onChange={(e) => setDatasetNameDraft(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') void handleSaveDatasetName();
                  if (e.key === 'Escape') {
                    setDatasetNameDraft(project.name);
                    setEditingDatasetName(false);
                  }
                }}
                className="rounded-lg border border-slate-300 px-3 py-1 text-base font-bold text-slate-900 focus:border-[#6927FF] focus:outline-none"
                autoFocus
              />
              <button
                type="button"
                onClick={handleSaveDatasetName}
                disabled={bulkLoading || !datasetNameDraft.trim()}
                className="rounded-lg bg-[#6927FF] hover:bg-[#571CE0] disabled:opacity-50 text-white text-xs font-semibold px-3 py-1.5 cursor-pointer"
              >
                Simpan
              </button>
              <button
                type="button"
                onClick={() => {
                  setDatasetNameDraft(project.name);
                  setEditingDatasetName(false);
                }}
                className="rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-50 cursor-pointer"
              >
                Batal
              </button>
            </div>
          ) : (
            <div className="flex items-center gap-2">
              <h1 className="font-display text-2xl font-bold text-slate-900 truncate">
                Autodistill & Annotate
              </h1>
              <button
                type="button"
                onClick={() => setEditingDatasetName(true)}
                title="Ubah nama dataset"
                className="p-1.5 rounded-md text-slate-400 hover:text-slate-700 hover:bg-slate-100 cursor-pointer"
              >
                <Pencil className="w-3.5 h-3.5" />
              </button>
            </div>
          )}
          <p className="text-sm text-slate-500 mt-1">
            {isSegmentation
              ? `Run ${project.baseModel} prompts across unprocessed images — already-annotated data is skipped automatically.`
              : 'Run Grounding DINO bounding-box prompts across unprocessed images without restarting from zero.'}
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

      {/* Autodistill Prompt Config Card */}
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
              <div className="flex items-center gap-2">
                {classesDirty && (
                  <button
                    type="button"
                    onClick={handleSaveClasses}
                    disabled={savingClasses}
                    className="inline-flex items-center gap-1 rounded-md bg-emerald-600 hover:bg-emerald-700 disabled:opacity-60 px-2.5 py-1 text-xs font-semibold text-white cursor-pointer"
                  >
                    {savingClasses ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    ) : (
                      <Save className="w-3.5 h-3.5" />
                    )}
                    <span>Save Classes</span>
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => {
                    setClasses((prev) => [
                      ...prev,
                      {
                        id: crypto.randomUUID(),
                        name: '',
                        prompt: '',
                        color: '#38BDF8',
                      },
                    ]);
                    setClassesDirty(true);
                  }}
                  className="inline-flex items-center gap-1 rounded-md border border-slate-200 px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50 cursor-pointer"
                >
                  <Plus className="w-3.5 h-3.5" />
                  <span>Add Class</span>
                </button>
              </div>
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
                        setClassesDirty(true);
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
                        setClassesDirty(true);
                      }}
                      placeholder="Prompt (e.g. a tree trunk cross-section)"
                      className="w-full rounded-lg border border-slate-300 px-3 py-1.5 text-sm focus:border-[#6927FF] focus:outline-none"
                    />
                  </div>
                  <div className="sm:col-span-1 flex justify-end">
                    {classes.length > 1 && (
                      <button
                        type="button"
                        onClick={() => {
                          setClasses((prev) => prev.filter((_, i) => i !== idx));
                          setClassesDirty(true);
                        }}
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

          {/* Right CTA Column with Start / Continue / Stop */}
          <div className="lg:w-80 shrink-0 rounded-lg border border-slate-200 bg-slate-50/70 p-4 flex flex-col justify-between space-y-3">
            <div className="text-xs text-slate-600 space-y-2">
              <div className="flex items-center justify-between gap-2">
                <span className="font-semibold text-slate-900">
                  Resume Progress
                </span>
                <span className="font-mono text-[11px] font-semibold text-[#6927FF] tabular-nums">
                  {counts.processed} / {counts.all}
                </span>
              </div>
              <div className="h-2 w-full rounded-full bg-slate-200 overflow-hidden">
                <div
                  className="h-full bg-[#6927FF] transition-all duration-300"
                  style={{
                    width: `${
                      ((autodistillCurrent?.done ?? counts.processed) /
                        Math.max(1, images.length)) *
                      100
                    }%`,
                  }}
                />
              </div>
              <p className="text-[11px] text-slate-500 tabular-nums">
                {counts.remaining > 0
                  ? `${counts.processed} sudah diproses (dilewati otomatis) · ${counts.remaining} belum diproses.`
                  : 'Seluruh gambar sudah memiliki hasil proses/anotasi.'}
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
                  disabled={runningAutodistill}
                  className="w-full accent-[#6927FF] disabled:opacity-50"
                />
              </div>
            </div>

            <div className="space-y-2">
              {runningAutodistill ? (
                <>
                  <div className="rounded-lg border border-purple-200 bg-purple-50 px-3 py-2 text-[11px] text-purple-900 flex items-center gap-2">
                    <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0 text-[#6927FF]" />
                    <span className="truncate">
                      {autodistillProgress || 'Menjalankan autodistill...'}
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={handleStopAutodistill}
                    disabled={stoppingRequested}
                    className="w-full inline-flex items-center justify-center gap-2 rounded-lg bg-red-600 hover:bg-red-700 disabled:opacity-70 text-white text-xs font-semibold px-4 py-2.5 transition-colors cursor-pointer"
                  >
                    <Square className="w-3.5 h-3.5 fill-current" />
                    <span>
                      {stoppingRequested ? 'Stopping...' : 'Stop Annotation'}
                    </span>
                  </button>
                </>
              ) : (
                <button
                  type="button"
                  onClick={() => handleRunAutodistill({ autoApprove: false })}
                  disabled={counts.remaining === 0 || bulkLoading}
                  className="w-full inline-flex items-center justify-center gap-2 rounded-lg bg-[#6927FF] hover:bg-[#571CE0] disabled:opacity-55 text-white text-xs font-semibold px-4 py-2.5 transition-colors cursor-pointer"
                >
                  {counts.processed > 0 && counts.remaining > 0 ? (
                    <Play className="w-3.5 h-3.5 fill-current" />
                  ) : (
                    <Zap className="w-4 h-4" />
                  )}
                  <span>{primaryCtaLabel}</span>
                </button>
              )}

              <button
                type="button"
                onClick={() => onOpenEditor(unprocessedImages[0]?.id || images[0].id)}
                className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg border border-slate-200 bg-white hover:bg-slate-50 text-slate-700 text-xs font-medium px-3 py-2 transition-colors cursor-pointer"
              >
                <Edit3 className="w-3.5 h-3.5" />
                <span>
                  {unprocessedImages.length > 0 && counts.processed > 0
                    ? 'Continue Manually in Editor'
                    : 'Label Manually in Editor'}
                </span>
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
          <div className="mt-4 rounded-lg border border-teal-200 bg-teal-50 px-3.5 py-2.5 text-xs text-teal-800 flex items-center justify-between gap-3">
            <span>{autodistillSummary}</span>
            <button
              type="button"
              onClick={() => setAutodistillSummary(null)}
              className="text-teal-700 font-semibold shrink-0 cursor-pointer"
            >
              Dismiss
            </button>
          </div>
        )}
      </div>

      {/* Review Workspace */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Progress Summary & Dataset Controls */}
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
                    (Math.max(0, counts.processed - counts.approved - counts.rejected) /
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
                <span>Processed</span>
                <span className="font-mono font-semibold text-slate-800">
                  {counts.processed}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span>Unprocessed (Queue)</span>
                <span className="font-mono font-semibold text-sky-600">
                  {counts.remaining}
                </span>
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
                <span>With Boxes/Masks</span>
                <span className="font-mono font-semibold text-[#6927FF]">
                  {counts.annotated}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span>Empty (0 objects)</span>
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
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Dataset Controls
            </div>
            <button
              type="button"
              onClick={() => handleBulkStatus('rejected')}
              disabled={bulkLoading || runningAutodistill}
              className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg border border-slate-200 px-3 py-2 text-xs font-medium text-slate-600 hover:bg-slate-50 disabled:opacity-50 cursor-pointer"
            >
              <XCircle className="w-3.5 h-3.5" />
              <span>Reject All</span>
            </button>
            <button
              type="button"
              onClick={() => setConfirmAction({ kind: 'reset-all' })}
              disabled={bulkLoading || runningAutodistill || counts.processed === 0}
              className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg border border-slate-200 px-3 py-2 text-xs font-medium text-amber-700 hover:bg-amber-50 disabled:opacity-50 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>Reset All Annotations</span>
            </button>
            <button
              type="button"
              onClick={() => setConfirmAction({ kind: 'delete-all-images' })}
              disabled={bulkLoading || runningAutodistill}
              className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg border border-red-200 px-3 py-2 text-xs font-medium text-red-700 hover:bg-red-50 disabled:opacity-50 cursor-pointer"
            >
              <Trash2 className="w-3.5 h-3.5" />
              <span>Delete All Images</span>
            </button>
            <button
              type="button"
              onClick={() => setConfirmAction({ kind: 'delete-project' })}
              disabled={bulkLoading || runningAutodistill}
              className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg bg-red-50 border border-red-200 px-3 py-2 text-xs font-semibold text-red-700 hover:bg-red-100 disabled:opacity-50 cursor-pointer"
            >
              <Trash2 className="w-3.5 h-3.5" />
              <span>Delete Entire Dataset</span>
            </button>
          </div>
        </div>

        {/* Right Thumbnail Grid with Selection, Edit & Delete */}
        <div className="lg:col-span-9 rounded-xl border border-slate-200 bg-white p-5 space-y-4">
          {/* Tabs + Selection Helpers */}
          <div className="flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-slate-100">
            <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg overflow-x-auto">
              {(
                [
                  { id: 'all', label: `All (${counts.all})` },
                  { id: 'unprocessed', label: `Unprocessed (${counts.remaining})` },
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

            <div className="flex items-center gap-2 text-xs">
              <button
                type="button"
                onClick={selectFilteredAll}
                className="inline-flex items-center gap-1 rounded-md border border-slate-200 px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-50 cursor-pointer"
              >
                <CheckSquare className="w-3 h-3" />
                <span>Select Shown</span>
              </button>
              {counts.remaining > 0 && (
                <button
                  type="button"
                  onClick={selectAllUnprocessed}
                  className="rounded-md border border-slate-200 px-2.5 py-1 text-[11px] font-medium text-sky-700 hover:bg-sky-50 cursor-pointer"
                >
                  Select Unprocessed ({counts.remaining})
                </button>
              )}
              {selectedIds.size > 0 && (
                <button
                  type="button"
                  onClick={() => setSelectedIds(new Set())}
                  className="rounded-md px-2 py-1 text-[11px] font-medium text-slate-500 hover:text-slate-800 cursor-pointer"
                >
                  Clear ({selectedIds.size})
                </button>
              )}
            </div>
          </div>

          {/* Contextual Bulk Action Bar */}
          {selectedIds.size > 0 && (
            <div className="rounded-lg border border-purple-200 bg-purple-50/70 px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2.5">
              <span className="text-xs font-semibold text-purple-900 tabular-nums">
                {selectedIds.size} gambar dipilih
              </span>
              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  disabled={runningAutodistill || bulkLoading}
                  onClick={() =>
                    handleRunAutodistill({
                      autoApprove: false,
                      targetIds: Array.from(selectedIds),
                      forceReprocess: true,
                    })
                  }
                  className="inline-flex items-center gap-1 rounded-md bg-[#6927FF] hover:bg-[#571CE0] disabled:opacity-50 text-white text-[11px] font-semibold px-2.5 py-1.5 cursor-pointer"
                >
                  <Zap className="w-3 h-3" />
                  <span>Run AI (Re-label)</span>
                </button>
                <button
                  type="button"
                  disabled={runningAutodistill || bulkLoading}
                  onClick={() =>
                    handleBulkStatus('approved', Array.from(selectedIds))
                  }
                  className="inline-flex items-center gap-1 rounded-md bg-white border border-slate-200 hover:bg-emerald-50 text-emerald-700 text-[11px] font-semibold px-2.5 py-1.5 cursor-pointer"
                >
                  <Check className="w-3 h-3" />
                  <span>Approve</span>
                </button>
                <button
                  type="button"
                  disabled={runningAutodistill || bulkLoading}
                  onClick={() =>
                    handleBulkStatus('rejected', Array.from(selectedIds))
                  }
                  className="inline-flex items-center gap-1 rounded-md bg-white border border-slate-200 hover:bg-amber-50 text-amber-700 text-[11px] font-semibold px-2.5 py-1.5 cursor-pointer"
                >
                  <XCircle className="w-3 h-3" />
                  <span>Reject</span>
                </button>
                <button
                  type="button"
                  disabled={runningAutodistill || bulkLoading}
                  onClick={() =>
                    setConfirmAction({
                      kind: 'reset-selected',
                      ids: Array.from(selectedIds),
                    })
                  }
                  className="inline-flex items-center gap-1 rounded-md bg-white border border-slate-200 hover:bg-amber-50 text-amber-700 text-[11px] font-semibold px-2.5 py-1.5 cursor-pointer"
                >
                  <RotateCcw className="w-3 h-3" />
                  <span>Reset</span>
                </button>
                <button
                  type="button"
                  disabled={runningAutodistill || bulkLoading}
                  onClick={() =>
                    setConfirmAction({
                      kind: 'delete-selected',
                      ids: Array.from(selectedIds),
                    })
                  }
                  className="inline-flex items-center gap-1 rounded-md bg-red-600 hover:bg-red-700 disabled:opacity-50 text-white text-[11px] font-semibold px-2.5 py-1.5 cursor-pointer"
                >
                  <Trash2 className="w-3 h-3" />
                  <span>Delete</span>
                </button>
              </div>
            </div>
          )}

          {filteredImages.length === 0 ? (
            <div className="py-12 text-center text-xs text-slate-500">
              Tidak ada gambar pada filter ini.
            </div>
          ) : (
            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 xl:grid-cols-5 gap-3.5">
              {filteredImages.map((img) => {
                const imgAnns = annsByImage.get(img.id) || [];
                const dims = thumbDims[img.id] || {
                  w: Math.max(1, img.width || 1),
                  h: Math.max(1, img.height || 1),
                };
                const isLandscape = dims.w >= dims.h;
                const isSelected = selectedIds.has(img.id);
                const processed = isImageProcessed(img);

                return (
                  <div
                    key={img.id}
                    className={`group relative text-left rounded-lg border overflow-hidden transition-colors bg-white ${
                      isSelected
                        ? 'border-[#6927FF] ring-2 ring-[#6927FF]/25'
                        : 'border-slate-200 hover:border-[#6927FF]'
                    }`}
                  >
                    {/* Top-left selection checkbox */}
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        toggleSelectImage(img.id);
                      }}
                      aria-label={isSelected ? 'Deselect image' : 'Select image'}
                      className={`absolute top-1.5 left-1.5 z-10 w-5 h-5 rounded flex items-center justify-center border transition-colors cursor-pointer ${
                        isSelected
                          ? 'bg-[#6927FF] border-[#6927FF] text-white'
                          : 'bg-white/90 border-slate-300 text-transparent hover:border-[#6927FF]'
                      }`}
                    >
                      <Check className="w-3.5 h-3.5" />
                    </button>

                    {/* Top-right hover edit / delete quick actions */}
                    <div className="absolute top-1.5 right-1.5 z-10 flex items-center gap-1 opacity-0 group-hover:opacity-100 focus-within:opacity-100 transition-opacity">
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          onOpenEditor(img.id);
                        }}
                        title="Edit annotations"
                        className="w-6 h-6 rounded bg-slate-900/80 hover:bg-[#6927FF] text-white flex items-center justify-center cursor-pointer"
                      >
                        <Edit3 className="w-3 h-3" />
                      </button>
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          setConfirmAction({
                            kind: 'delete-single',
                            id: img.id,
                            filename: img.filename,
                          });
                        }}
                        title="Delete image"
                        className="w-6 h-6 rounded bg-slate-900/80 hover:bg-red-600 text-white flex items-center justify-center cursor-pointer"
                      >
                        <Trash2 className="w-3 h-3" />
                      </button>
                    </div>

                    <button
                      type="button"
                      onClick={() => onOpenEditor(img.id)}
                      className="w-full text-left cursor-pointer block"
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
                            {imgAnns.length > 0 && (
                              <svg
                                viewBox="0 0 1 1"
                                preserveAspectRatio="none"
                                className="absolute inset-0 w-full h-full pointer-events-none"
                              >
                                {imgAnns.map((ann) => {
                                  const clsColor =
                                    project.classes.find(
                                      (c) => c.name === ann.className
                                    )?.color || '#D4FF00';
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

                        {/* Corner count & status tag */}
                        <span
                          className={`absolute bottom-1.5 left-1.5 px-1.5 py-0.5 rounded text-[10px] font-mono font-semibold ${
                            !processed
                              ? 'bg-slate-700/90 text-slate-200'
                              : img.status === 'approved'
                              ? 'bg-emerald-600 text-white'
                              : img.status === 'rejected'
                              ? 'bg-red-600 text-white'
                              : 'bg-[#6927FF] text-white'
                          }`}
                        >
                          {!processed ? 'queue' : imgAnns.length}
                        </span>
                      </div>

                      <div className="px-2.5 py-2 flex items-center justify-between gap-1">
                        <p className="text-xs font-medium text-slate-800 truncate">
                          {img.filename}
                        </p>
                      </div>
                    </button>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>

      {/* Add Approved to Dataset Modal */}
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
                  {
                    images.filter(
                      (i) => i.status === 'approved' && i.split === 'train'
                    ).length
                  }
                </div>
                <div>Train</div>
              </div>
              <div className="rounded-lg bg-sky-50 p-2.5 text-sky-700">
                <div className="font-mono font-bold text-sm">
                  {
                    images.filter(
                      (i) => i.status === 'approved' && i.split === 'valid'
                    ).length
                  }
                </div>
                <div>Valid</div>
              </div>
              <div className="rounded-lg bg-amber-50 p-2.5 text-amber-700">
                <div className="font-mono font-bold text-sm">
                  {
                    images.filter(
                      (i) => i.status === 'approved' && i.split === 'test'
                    ).length
                  }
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

      {/* Confirmation Modal (no window.confirm) */}
      {confirmAction && confirmDialogCopy && (
        <div className="fixed inset-0 z-50 bg-slate-900/50 flex items-center justify-center p-4">
          <div className="w-full max-w-md bg-white rounded-xl border border-slate-200 p-6 space-y-4 shadow-xl">
            <div className="flex items-start gap-3">
              <div
                className={`w-9 h-9 rounded-lg flex items-center justify-center shrink-0 ${
                  confirmDialogCopy.destructive
                    ? 'bg-red-50 text-red-600'
                    : 'bg-amber-50 text-amber-600'
                }`}
              >
                <AlertTriangle className="w-5 h-5" />
              </div>
              <div>
                <h2 className="font-display text-base font-bold text-slate-900">
                  {confirmDialogCopy.title}
                </h2>
                <p className="text-xs text-slate-600 mt-1">
                  {confirmDialogCopy.body}
                </p>
              </div>
            </div>

            <div className="flex items-center justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setConfirmAction(null)}
                className="rounded-lg border border-slate-200 px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50 cursor-pointer"
              >
                Batal
              </button>
              <button
                type="button"
                onClick={executeConfirmAction}
                disabled={bulkLoading}
                className={`inline-flex items-center gap-1.5 rounded-lg text-white text-xs font-semibold px-4 py-2 disabled:opacity-60 cursor-pointer ${
                  confirmDialogCopy.destructive
                    ? 'bg-red-600 hover:bg-red-700'
                    : 'bg-amber-600 hover:bg-amber-700'
                }`}
              >
                {bulkLoading && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                <span>{confirmDialogCopy.confirmLabel}</span>
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
