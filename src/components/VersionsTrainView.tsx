import { useEffect, useMemo, useState } from 'react';
import {
  CheckCircle2,
  Play,
  Loader2,
  Sliders,
  Sparkles,
  Download,
  RotateCcw,
  Pencil,
  Trash2,
  Plus,
} from 'lucide-react';
import { apiFetch } from '../lib/api';
import {
  createAugmentationStepFromCatalog,
  createPreprocessingStepFromCatalog,
  formatAugmentationDetail,
  formatPreprocessingDetail,
} from '../lib/pipelineCatalog';
import {
  AugmentationCatalogModal,
  PreprocessingCatalogModal,
  PrepConfigModal,
  AugConfigModal,
  PipelineEffectPreviewTile,
} from './PipelinePreviewModals';
import type {
  Project,
  DatasetImage,
  DatasetVersion,
  TrainingRun,
  SmartPlan,
  VisionEngineStatus,
  PreprocessingStepConfig,
  PreprocessingStepId,
  AugmentationStepConfig,
  AugmentationStepId,
} from '../types';

interface VersionsTrainViewProps {
  project: Project;
  images: DatasetImage[];
  versions: DatasetVersion[];
  trainingRuns: TrainingRun[];
  smartPlan: SmartPlan | null;
  onRefresh: () => Promise<void>;
  onTrainingStarted: (runId: string) => void;
  onExportVersion: (versionId: string) => void;
}

const TARGET_MODELS = [
  'YOLOv11n',
  'YOLOv11s',
  'YOLOv11m',
  'YOLOv8n',
  'YOLOv8s',
  'YOLOv5s',
  'YOLO-NAS',
];

export function VersionsTrainView({
  project,
  images,
  versions,
  trainingRuns,
  smartPlan,
  onRefresh,
  onTrainingStarted,
  onExportVersion,
}: VersionsTrainViewProps) {
  const [targetModel, setTargetModel] = useState(project.targetModel);
  const canSwitchToBoxOnly =
    project.taskType === 'instance-segmentation' &&
    project.baseModel.toLowerCase().trim() !== 'grounding dino';
  const [trainTaskType, setTrainTaskType] = useState<Project['taskType']>(
    project.taskType
  );
  const [epochs, setEpochs] = useState(50);
  const [versionName, setVersionName] = useState('');
  const [batchSize, setBatchSize] = useState<number>(0); // 0 = auto GPU VRAM
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [visionStatus, setVisionStatus] = useState<VisionEngineStatus | null>(null);

  const [prepSteps, setPrepSteps] = useState<PreprocessingStepConfig[]>(
    () => smartPlan?.preprocessing || []
  );
  const [augSteps, setAugSteps] = useState<AugmentationStepConfig[]>(
    () => smartPlan?.augmentation || []
  );
  const [multiplier, setMultiplier] = useState<number>(
    () => smartPlan?.multiplier || 3
  );

  // Modal state machine for Preprocessing & Augmentation Add / Edit
  const [prepCatalogOpen, setPrepCatalogOpen] = useState(false);
  const [augCatalogOpen, setAugCatalogOpen] = useState(false);
  const [activePrepEdit, setActivePrepEdit] = useState<{
    id: PreprocessingStepId;
    fromCatalog: boolean;
  } | null>(null);
  const [activeAugEdit, setActiveAugEdit] = useState<{
    id: AugmentationStepId;
    fromCatalog: boolean;
  } | null>(null);

  useEffect(() => {
    setTargetModel(project.targetModel);
    setTrainTaskType(project.taskType);
  }, [project.id, project.targetModel, project.taskType]);

  useEffect(() => {
    if (!smartPlan) return;
    setPrepSteps(smartPlan.preprocessing);
    setAugSteps(smartPlan.augmentation);
    setMultiplier(smartPlan.multiplier);
  }, [project.id, smartPlan]);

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

  const usable = images.filter((i) => i.status !== 'rejected');
  const sampleImage =
    usable.find((i) => i.status === 'approved') || usable[0] || images[0] || null;

  const filterNullActive = prepSteps.some((p) => p.id === 'filter-null');
  const tileStep = prepSteps.find((p) => p.id === 'tile');
  const tileFactor = tileStep
    ? Math.max(1, Number(tileStep.params?.tileRows ?? 2)) *
      Math.max(1, Number(tileStep.params?.tileCols ?? 2))
    : 1;

  const baseForVersion = useMemo(() => {
    if (!filterNullActive) return usable;
    return usable.filter((i) => i.status !== 'unannotated');
  }, [filterNullActive, usable]);

  const trainCount = baseForVersion.filter((i) => i.split === 'train').length * tileFactor;
  const validCount = baseForVersion.filter((i) => i.split === 'valid').length * tileFactor;
  const testCount = baseForVersion.filter((i) => i.split === 'test').length * tileFactor;

  const anyAugActive = augSteps.length > 0;
  const effectiveMultiplier = anyAugActive ? multiplier : 1;
  const expectedTotal = trainCount * effectiveMultiplier + validCount + testCount;

  const resizeStep = prepSteps.find((p) => p.id === 'resize');
  const syncedImgsz = resizeStep
    ? Math.max(
        256,
        Math.min(
          1280,
          Math.max(
            Number(resizeStep.params?.targetWidth ?? resizeStep.params?.targetSize ?? 640),
            Number(resizeStep.params?.targetHeight ?? resizeStep.params?.targetSize ?? 640)
          )
        )
      )
    : 640;

  const isPrepCustomized = useMemo(() => {
    if (!smartPlan) return false;
    return JSON.stringify(prepSteps) !== JSON.stringify(smartPlan.preprocessing);
  }, [prepSteps, smartPlan]);

  const isAugCustomized = useMemo(() => {
    if (!smartPlan) return false;
    return (
      effectiveMultiplier !== smartPlan.multiplier ||
      JSON.stringify(augSteps) !== JSON.stringify(smartPlan.augmentation)
    );
  }, [augSteps, effectiveMultiplier, smartPlan]);

  const existingPrepIds = useMemo(
    () =>
      new Set(
        prepSteps
          .map((s) => s.id)
          .filter((id): id is PreprocessingStepId => Boolean(id))
      ),
    [prepSteps]
  );

  const existingAugIds = useMemo(
    () =>
      new Set(
        augSteps
          .map((s) => s.id)
          .filter((id): id is AugmentationStepId => Boolean(id))
      ),
    [augSteps]
  );

  function upsertPrepStep(next: PreprocessingStepConfig) {
    setPrepSteps((prev) => {
      const idx = prev.findIndex((item) => item.id === next.id);
      if (idx >= 0) {
        return prev.map((item, i) => (i === idx ? next : item));
      }
      return [...prev, next];
    });
  }

  function removePrepStep(id?: PreprocessingStepId) {
    if (!id) return;
    setPrepSteps((prev) => prev.filter((item) => item.id !== id));
  }

  function upsertAugStep(next: AugmentationStepConfig) {
    setAugSteps((prev) => {
      const idx = prev.findIndex((item) => item.id === next.id);
      if (idx >= 0) {
        return prev.map((item, i) => (i === idx ? next : item));
      }
      if (prev.length === 0 && multiplier === 1) {
        setMultiplier(smartPlan?.multiplier || 3);
      }
      return [...prev, next];
    });
  }

  function removeAugStep(id?: AugmentationStepId) {
    if (!id) return;
    setAugSteps((prev) => prev.filter((item) => item.id !== id));
  }

  function resetPrepToAuto() {
    if (!smartPlan) return;
    setPrepSteps(smartPlan.preprocessing);
  }

  function resetAugToAuto() {
    if (!smartPlan) return;
    setAugSteps(smartPlan.augmentation);
    setMultiplier(smartPlan.multiplier);
  }

  async function handleStartTrain() {
    setError(null);
    setStarting(true);
    try {
      const res = await apiFetch<{
        version: DatasetVersion;
        trainingRun: TrainingRun;
      }>(`/api/projects/${project.id}/train`, {
        method: 'POST',
        body: JSON.stringify({
          targetModel,
          trainTaskType: canSwitchToBoxOnly ? trainTaskType : project.taskType,
          epochs,
          versionName: versionName.trim() || undefined,
          imgsz: syncedImgsz,
          batchSize: batchSize > 0 ? batchSize : undefined,
          preprocessing: prepSteps.map((p) => ({ ...p, enabled: true })),
          augmentation: augSteps.map((a) => ({ ...a, enabled: true })),
          multiplier: effectiveMultiplier,
        }),
      });
      await onRefresh();
      onTrainingStarted(res.trainingRun.id);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : 'Failed to start training job'
      );
    } finally {
      setStarting(false);
    }
  }

  const activePrepInitialStep = activePrepEdit
    ? prepSteps.find((p) => p.id === activePrepEdit.id) ||
      createPreprocessingStepFromCatalog(activePrepEdit.id)
    : null;

  const activeAugInitialStep = activeAugEdit
    ? augSteps.find((a) => a.id === activeAugEdit.id) ||
      createAugmentationStepFromCatalog(activeAugEdit.id)
    : null;

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl font-bold text-slate-900">
            Versions & Smart Training
          </h1>
          <p className="text-sm text-slate-500 mt-1">
            Automated preprocessing and smart augmentation are preselected for your dataset — add, remove, or configure any step before training {targetModel}.
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Versions List */}
        <div className="lg:col-span-3 rounded-xl border border-slate-200 bg-white overflow-hidden">
          <div className="bg-[#130F26] text-white px-4 py-2.5 text-xs font-semibold">
            Versions ({versions.length})
          </div>
          <div className="p-3 space-y-2">
            {versions.length === 0 ? (
              <p className="text-xs text-slate-500 py-6 text-center">
                No versions created yet. Run Smart Train on the right to generate v1.
              </p>
            ) : (
              versions.map((ver) => {
                const run = trainingRuns.find((r) => r.versionId === ver.id);
                return (
                  <div
                    key={ver.id}
                    className="rounded-lg border border-slate-200 p-3 space-y-2 hover:border-[#6927FF]/60 transition-colors"
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-xs font-bold text-[#5B21B6]">
                        v{ver.versionNumber}
                      </span>
                      <span className="text-[11px] font-mono text-slate-400 tabular-nums">
                        {ver.totalAugmentedImages} imgs
                      </span>
                    </div>
                    <div className="text-xs text-slate-600 truncate">
                      {ver.name}
                    </div>
                    <div className="text-[11px] text-slate-400 tabular-nums">
                      {(ver.preprocessingConfig || []).length} prep · {(ver.augmentationConfig || []).length} aug
                    </div>
                    {run && (
                      <div className="flex items-center justify-between text-[11px] pt-1 border-t border-slate-100">
                        <span className="font-mono text-slate-700">
                          {run.targetModel}
                        </span>
                        <span
                          className={`font-mono font-semibold ${
                            run.status === 'completed'
                              ? 'text-[#0EA5A4]'
                              : run.status === 'failed'
                              ? 'text-red-600'
                              : 'text-[#6927FF]'
                          }`}
                        >
                          {run.status === 'completed'
                            ? `${(run.map50 * 100).toFixed(1)}% mAP`
                            : run.status}
                        </span>
                      </div>
                    )}
                    <button
                      type="button"
                      onClick={() => onExportVersion(ver.id)}
                      className="w-full inline-flex items-center justify-center gap-1 rounded border border-slate-200 py-1 text-[11px] font-medium text-slate-600 hover:bg-slate-50 cursor-pointer"
                    >
                      <Download className="w-3 h-3" />
                      <span>Download Dataset</span>
                    </button>
                  </div>
                );
              })
            )}
          </div>
        </div>

        {/* Right Pipeline Steps */}
        <div className="lg:col-span-9 space-y-4">
          {error && (
            <div
              role="alert"
              className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-xs text-red-700"
            >
              {error}
            </div>
          )}

          {/* Step 1: Train/Test Split */}
          <div className="rounded-xl border border-slate-200 bg-white p-5">
            <div className="flex items-start gap-4">
              <div className="w-7 h-7 rounded-full bg-[#6927FF] text-white flex items-center justify-center shrink-0">
                <CheckCircle2 className="w-4 h-4" />
              </div>
              <div className="flex-1 grid grid-cols-1 sm:grid-cols-2 gap-4 items-center">
                <div>
                  <h2 className="font-display text-sm font-bold text-slate-900">
                    Train / Test Split
                  </h2>
                  <p className="text-xs text-slate-500 mt-0.5">
                    Stratified automatically across uploaded dataset
                  </p>
                </div>
                <div className="space-y-1 text-xs text-slate-700 tabular-nums">
                  <div>
                    <span className="font-semibold">Training Set:</span>{' '}
                    {trainCount} images
                  </div>
                  <div>
                    <span className="font-semibold">Validation Set:</span>{' '}
                    {validCount} images
                  </div>
                  <div>
                    <span className="font-semibold">Testing Set:</span>{' '}
                    {testCount} images
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* Step 2: Automated Preprocessing (Auto-Applied, Add/Remove/Configure) */}
          <div className="rounded-xl border border-slate-200 bg-white p-5">
            <div className="flex items-start gap-4">
              <div className="w-7 h-7 rounded-full border-2 border-[#6927FF] text-[#6927FF] font-mono text-xs font-bold flex items-center justify-center shrink-0">
                2
              </div>
              <div className="flex-1 min-w-0">
                <div className="flex items-center justify-between gap-3 flex-wrap">
                  <div>
                    <h2 className="font-display text-sm font-bold text-slate-900">
                      Preprocessing ({prepSteps.length})
                    </h2>
                    <p className="text-xs text-slate-500 mt-0.5">
                      Preselected automatically for this dataset — add, remove, or configure any step.
                    </p>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <span
                      className={`inline-flex items-center gap-1 text-xs font-semibold ${
                        isPrepCustomized ? 'text-[#6927FF]' : 'text-[#0EA5A4]'
                      }`}
                    >
                      <Sliders className="w-3.5 h-3.5" />
                      {isPrepCustomized ? 'Custom Pipeline' : 'Auto-Applied'}
                    </span>

                    {isPrepCustomized && (
                      <button
                        type="button"
                        onClick={resetPrepToAuto}
                        className="inline-flex items-center gap-1 rounded-md border border-slate-200 hover:bg-slate-50 px-2.5 py-1.5 text-xs font-semibold text-slate-600 cursor-pointer whitespace-nowrap shrink-0"
                      >
                        <RotateCcw className="w-3 h-3" />
                        <span>Reset Auto</span>
                      </button>
                    )}

                    <button
                      type="button"
                      onClick={() => setPrepCatalogOpen(true)}
                      className="inline-flex items-center gap-1.5 rounded-md border border-[#6927FF]/40 bg-[#F5F3FF] hover:bg-[#EDE9FE] px-3 py-1.5 text-xs font-semibold text-[#5B21B6] transition-colors cursor-pointer whitespace-nowrap shrink-0"
                    >
                      <Plus className="w-3.5 h-3.5" />
                      <span>Add Preprocessing Step</span>
                    </button>
                  </div>
                </div>

                {prepSteps.length === 0 ? (
                  <div className="mt-4 rounded-lg border border-dashed border-slate-300 bg-slate-50/70 px-4 py-6 text-center">
                    <p className="text-xs text-slate-500">
                      No preprocessing steps selected — raw image pixels and dimensions will be kept as-is.
                    </p>
                    <button
                      type="button"
                      onClick={() => setPrepCatalogOpen(true)}
                      className="mt-2.5 inline-flex items-center gap-1.5 text-xs font-semibold text-[#6927FF] hover:underline cursor-pointer"
                    >
                      <Plus className="w-3.5 h-3.5" />
                      <span>Choose from Preprocessing Options</span>
                    </button>
                  </div>
                ) : (
                  <div className="mt-4 divide-y divide-slate-100 rounded-lg border border-slate-200">
                    {prepSteps.map((step) => {
                      const stepId = step.id;
                      const detailText = formatPreprocessingDetail(step);

                      return (
                        <div
                          key={stepId || step.step}
                          className="px-4 py-3 flex items-center justify-between gap-4 hover:bg-slate-50/80 transition-colors"
                        >
                          <button
                            type="button"
                            onClick={() =>
                              stepId && setActivePrepEdit({ id: stepId, fromCatalog: false })
                            }
                            className="flex items-center gap-3.5 min-w-0 flex-1 text-left cursor-pointer"
                          >
                            <div className="w-10 h-10 rounded-md overflow-hidden border border-slate-200 shrink-0 bg-slate-900">
                              {stepId && (
                                <PipelineEffectPreviewTile
                                  effectId={stepId}
                                  sampleImage={sampleImage}
                                  params={step.params as Record<string, unknown>}
                                />
                              )}
                            </div>
                            <div className="min-w-0">
                              <div className="text-xs font-semibold text-slate-900 flex items-center gap-1.5 flex-wrap">
                                <span>{step.step}</span>
                                <span className="text-slate-300">·</span>
                                <span className="font-normal text-slate-600">{detailText}</span>
                              </div>
                              <div className="text-[11px] text-slate-400 mt-0.5">
                                {step.autoSelected ? 'Auto-Selected' : 'Custom Configured'}
                              </div>
                            </div>
                          </button>

                          <div className="flex items-center gap-1.5 shrink-0">
                            <button
                              type="button"
                              onClick={() =>
                                stepId && setActivePrepEdit({ id: stepId, fromCatalog: false })
                              }
                              aria-label={`Configure ${step.step}`}
                              className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white hover:border-[#6927FF]/50 hover:text-[#5B21B6] px-2.5 py-1 text-[11px] font-semibold text-slate-700 cursor-pointer"
                            >
                              <Pencil className="w-3 h-3" />
                              <span>Edit</span>
                            </button>
                            <button
                              type="button"
                              onClick={() => removePrepStep(stepId)}
                              aria-label={`Remove ${step.step}`}
                              className="p-1.5 rounded-md border border-slate-200 bg-white text-slate-400 hover:text-red-600 hover:border-red-200 hover:bg-red-50 transition-colors cursor-pointer"
                            >
                              <Trash2 className="w-3.5 h-3.5" />
                            </button>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            </div>
          </div>

          {/* Step 3: Smart Auto-Augmentation (Smart Tuned, Add/Remove/Configure) */}
          <div className="rounded-xl border border-slate-200 bg-white p-5">
            <div className="flex items-start gap-4">
              <div className="w-7 h-7 rounded-full border-2 border-[#6927FF] text-[#6927FF] font-mono text-xs font-bold flex items-center justify-center shrink-0">
                3
              </div>
              <div className="flex-1 min-w-0">
                <div className="flex items-center justify-between gap-3 flex-wrap">
                  <div>
                    <h2 className="font-display text-sm font-bold text-slate-900">
                      Augmentation ({effectiveMultiplier}× Expansion · {augSteps.length} steps)
                    </h2>
                    <p className="text-xs text-slate-500 mt-0.5">
                      Smart tuned for {usable.length} images ({project.taskType}) — add image or object-level augmentations, remove any item, or edit exact ranges.
                    </p>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <span
                      className={`inline-flex items-center gap-1 text-xs font-semibold ${
                        isAugCustomized ? 'text-[#0EA5A4]' : 'text-[#6927FF]'
                      }`}
                    >
                      <Sparkles className="w-3.5 h-3.5" />
                      {isAugCustomized ? 'Custom Tuned' : 'Smart Tuned'}
                    </span>

                    {isAugCustomized && (
                      <button
                        type="button"
                        onClick={resetAugToAuto}
                        className="inline-flex items-center gap-1 rounded-md border border-slate-200 hover:bg-slate-50 px-2.5 py-1.5 text-xs font-semibold text-slate-600 cursor-pointer whitespace-nowrap shrink-0"
                      >
                        <RotateCcw className="w-3 h-3" />
                        <span>Reset Auto</span>
                      </button>
                    )}

                    <button
                      type="button"
                      onClick={() => setAugCatalogOpen(true)}
                      className="inline-flex items-center gap-1.5 rounded-md border border-[#6927FF]/40 bg-[#F5F3FF] hover:bg-[#EDE9FE] px-3 py-1.5 text-xs font-semibold text-[#5B21B6] transition-colors cursor-pointer whitespace-nowrap shrink-0"
                    >
                      <Plus className="w-3.5 h-3.5" />
                      <span>Add Augmentation</span>
                    </button>
                  </div>
                </div>

                {/* Outputs per training example bar */}
                <div className="mt-4 rounded-lg border border-slate-200 bg-slate-50/70 px-4 py-3 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                  <div>
                    <div className="text-xs font-semibold text-slate-900">
                      Outputs per Training Example
                    </div>
                    <div className="text-[11px] text-slate-500 tabular-nums">
                      {anyAugActive
                        ? `Generates ${effectiveMultiplier - 1} augmented variant(s) per train frame → ${expectedTotal} total dataset images.`
                        : 'Add at least one augmentation step to generate expanded training variants.'}
                    </div>
                  </div>
                  <div className="inline-flex rounded-lg border border-slate-200 bg-white p-0.5 shrink-0">
                    {[1, 2, 3, 4, 5].map((m) => {
                      const active = effectiveMultiplier === m;
                      return (
                        <button
                          key={m}
                          type="button"
                          disabled={!anyAugActive && m > 1}
                          onClick={() => setMultiplier(m)}
                          className={`px-2.5 py-1 text-xs font-mono font-semibold rounded-md transition-colors cursor-pointer disabled:opacity-40 ${
                            active
                              ? 'bg-[#6927FF] text-white'
                              : 'text-slate-600 hover:bg-slate-100'
                          }`}
                        >
                          {m}×
                        </button>
                      );
                    })}
                  </div>
                </div>

                {augSteps.length === 0 ? (
                  <div className="mt-3 rounded-lg border border-dashed border-slate-300 bg-slate-50/70 px-4 py-6 text-center">
                    <p className="text-xs text-slate-500">
                      No augmentations added — training will use only your preprocessed images (1×).
                    </p>
                    <button
                      type="button"
                      onClick={() => setAugCatalogOpen(true)}
                      className="mt-2.5 inline-flex items-center gap-1.5 text-xs font-semibold text-[#6927FF] hover:underline cursor-pointer"
                    >
                      <Plus className="w-3.5 h-3.5" />
                      <span>Add Augmentation Step</span>
                    </button>
                  </div>
                ) : (
                  <div className="mt-3 divide-y divide-slate-100 rounded-lg border border-slate-200">
                    {augSteps.map((aug) => {
                      const augId = aug.id;
                      const detailText = formatAugmentationDetail(aug);
                      const isBboxLevel =
                        aug.level === 'bbox' || Boolean(augId?.startsWith('bbox-'));

                      return (
                        <div
                          key={augId || aug.step}
                          className="px-4 py-3 flex items-center justify-between gap-4 hover:bg-slate-50/80 transition-colors"
                        >
                          <button
                            type="button"
                            onClick={() =>
                              augId && setActiveAugEdit({ id: augId, fromCatalog: false })
                            }
                            className="flex items-center gap-3.5 min-w-0 flex-1 text-left cursor-pointer"
                          >
                            <div className="w-10 h-10 rounded-md overflow-hidden border border-slate-200 shrink-0 bg-slate-900">
                              {augId && (
                                <PipelineEffectPreviewTile
                                  effectId={augId}
                                  sampleImage={sampleImage}
                                  isBboxLevel={isBboxLevel}
                                  params={aug.params as Record<string, unknown>}
                                />
                              )}
                            </div>
                            <div className="min-w-0">
                              <div className="text-xs font-semibold text-slate-900 flex items-center gap-1.5 flex-wrap">
                                <span>{aug.step}</span>
                                <span className="text-slate-300">·</span>
                                <span className="font-normal text-slate-600">{detailText}</span>
                              </div>
                              <div className="text-[11px] text-slate-400 mt-0.5 truncate">
                                {isBboxLevel ? 'Bounding Box Level · ' : ''}
                                {aug.autoSelected ? `Auto · ${aug.reason}` : aug.reason}
                              </div>
                            </div>
                          </button>

                          <div className="flex items-center gap-1.5 shrink-0">
                            <button
                              type="button"
                              onClick={() =>
                                augId && setActiveAugEdit({ id: augId, fromCatalog: false })
                              }
                              aria-label={`Configure ${aug.step}`}
                              className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white hover:border-[#6927FF]/50 hover:text-[#5B21B6] px-2.5 py-1 text-[11px] font-semibold text-slate-700 cursor-pointer"
                            >
                              <Pencil className="w-3 h-3" />
                              <span>Edit</span>
                            </button>
                            <button
                              type="button"
                              onClick={() => removeAugStep(augId)}
                              aria-label={`Remove ${aug.step}`}
                              className="p-1.5 rounded-md border border-slate-200 bg-white text-slate-400 hover:text-red-600 hover:border-red-200 hover:bg-red-50 transition-colors cursor-pointer"
                            >
                              <Trash2 className="w-3.5 h-3.5" />
                            </button>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            </div>
          </div>

          {/* Step 4: Generate Version & Train Target YOLO */}
          <div className="rounded-xl border border-slate-200 bg-white p-5">
            <div className="flex items-start gap-4">
              <div className="w-7 h-7 rounded-full border-2 border-[#6927FF] text-[#6927FF] font-mono text-xs font-bold flex items-center justify-center shrink-0">
                4
              </div>
              <div className="flex-1 space-y-4">
                <div>
                  <h2 className="font-display text-sm font-bold text-slate-900">
                    Generate Version & Train Target YOLO
                  </h2>
                  <p className="text-xs text-slate-500 mt-0.5 tabular-nums">
                    Creates snapshot v{versions.length + 1} ({expectedTotal} images at {syncedImgsz}px) in RustFS and trains your YOLO model.
                  </p>
                </div>

                <div
                  className={`grid grid-cols-1 sm:grid-cols-2 ${
                    canSwitchToBoxOnly ? 'lg:grid-cols-5' : 'lg:grid-cols-4'
                  } gap-4`}
                >
                  <div>
                    <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                      Version Label (Optional)
                    </label>
                    <input
                      type="text"
                      value={versionName}
                      onChange={(e) => setVersionName(e.target.value)}
                      placeholder={`v${versions.length + 1}-${targetModel.toLowerCase()}${
                        canSwitchToBoxOnly && trainTaskType === 'object-detection'
                          ? '-box'
                          : ''
                      }`}
                      maxLength={64}
                      className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm bg-white focus:border-[#6927FF] focus:outline-none"
                    />
                  </div>

                  <div>
                    <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                      Target YOLO Model
                    </label>
                    <select
                      value={targetModel}
                      onChange={(e) => setTargetModel(e.target.value)}
                      className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm bg-white focus:border-[#6927FF] focus:outline-none"
                    >
                      {TARGET_MODELS.map((m) => (
                        <option key={m} value={m}>
                          {m}
                        </option>
                      ))}
                    </select>
                  </div>

                  {canSwitchToBoxOnly && (
                    <div>
                      <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                        Training Output
                      </label>
                      <select
                        value={trainTaskType}
                        onChange={(e) =>
                          setTrainTaskType(e.target.value as Project['taskType'])
                        }
                        className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm bg-white focus:border-[#6927FF] focus:outline-none"
                      >
                        <option value="instance-segmentation">
                          Segmentation (Mask)
                        </option>
                        <option value="object-detection">
                          Object Detection (Box)
                        </option>
                      </select>
                    </div>
                  )}

                  <div>
                    <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                      Batch Size
                    </label>
                    <select
                      value={batchSize}
                      onChange={(e) => setBatchSize(Number(e.target.value))}
                      className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm bg-white focus:border-[#6927FF] focus:outline-none"
                    >
                      <option value={0}>Auto (GPU VRAM)</option>
                      <option value={4}>4</option>
                      <option value={8}>8</option>
                      <option value={12}>12</option>
                      <option value={16}>16</option>
                      <option value={32}>32</option>
                    </select>
                  </div>

                  <div>
                    <label className="block text-xs font-semibold text-slate-700 mb-1.5 tabular-nums">
                      Training Epochs ({epochs})
                    </label>
                    <input
                      type="range"
                      min={20}
                      max={150}
                      step={10}
                      value={epochs}
                      onChange={(e) => setEpochs(Number(e.target.value))}
                      className="w-full accent-[#6927FF] mt-2.5"
                    />
                  </div>
                </div>

                <div className="pt-2 flex items-center justify-between flex-wrap gap-3">
                  <div className="text-xs text-slate-500 tabular-nums space-y-0.5">
                    <div>
                      Output: <span className="font-mono text-slate-800">{expectedTotal} images</span> ·{' '}
                      <span className="font-mono text-slate-800">{syncedImgsz}px</span> ·{' '}
                      <span className="font-mono text-slate-800">{epochs} epochs</span>
                      {canSwitchToBoxOnly && (
                        <>
                          {' '}·{' '}
                          <span className="font-mono text-[#5B21B6]">
                            {trainTaskType === 'object-detection'
                              ? 'Box Only'
                              : 'Segmentation'}
                          </span>
                        </>
                      )}
                    </div>
                    {canSwitchToBoxOnly && trainTaskType === 'object-detection' && (
                      <div className="text-[11px] text-slate-500">
                        Mask anotasi SAM akan dikonversi otomatis menjadi bounding box ketat untuk training deteksi.
                      </div>
                    )}
                    <div className="text-[11px] font-mono text-slate-500">
                      {visionStatus?.yoloTrainReady
                        ? `Runtime: Ultralytics CUDA/GPU (${visionStatus.gpuName || visionStatus.device.toUpperCase()}) → best.pt`
                        : 'Runtime: Node CPU preview mode (install requirements-gpu.txt on CUDA server/PC/Colab for .pt weights)'}
                    </div>
                  </div>

                  <button
                    type="button"
                    onClick={handleStartTrain}
                    disabled={starting || usable.length === 0 || expectedTotal === 0}
                    className="inline-flex items-center gap-2 rounded-lg bg-[#6927FF] hover:bg-[#571CE0] disabled:opacity-50 text-white text-sm font-semibold px-5 py-2.5 transition-colors cursor-pointer"
                  >
                    {starting ? (
                      <>
                        <Loader2 className="w-4 h-4 animate-spin" />
                        <span>Initializing Pipeline...</span>
                      </>
                    ) : (
                      <>
                        <Play className="w-4 h-4" />
                        <span>
                          Generate & Train {targetModel}
                          {canSwitchToBoxOnly && trainTaskType === 'object-detection'
                            ? ' (Box)'
                            : ''}
                        </span>
                      </>
                    )}
                  </button>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Preprocessing Catalog Popup */}
      {prepCatalogOpen && (
        <PreprocessingCatalogModal
          existingIds={existingPrepIds}
          sampleImage={sampleImage}
          onSelectOption={(id) => {
            setPrepCatalogOpen(false);
            setActivePrepEdit({ id, fromCatalog: true });
          }}
          onClose={() => setPrepCatalogOpen(false)}
        />
      )}

      {/* Preprocessing Detail Config Modal */}
      {activePrepEdit && activePrepInitialStep && (
        <PrepConfigModal
          stepId={activePrepEdit.id}
          initialStep={activePrepInitialStep}
          isExisting={existingPrepIds.has(activePrepEdit.id)}
          cameFromCatalog={activePrepEdit.fromCatalog}
          sampleImage={sampleImage}
          projectClasses={project.classes}
          onApply={(next) => {
            upsertPrepStep(next);
            setActivePrepEdit(null);
          }}
          onRemove={() => {
            removePrepStep(activePrepEdit.id);
            setActivePrepEdit(null);
          }}
          onGoBack={() => {
            const returnToCat = activePrepEdit.fromCatalog;
            setActivePrepEdit(null);
            if (returnToCat) setPrepCatalogOpen(true);
          }}
          onClose={() => setActivePrepEdit(null)}
        />
      )}

      {/* Augmentation Catalog Popup */}
      {augCatalogOpen && (
        <AugmentationCatalogModal
          existingIds={existingAugIds}
          sampleImage={sampleImage}
          onSelectOption={(id) => {
            setAugCatalogOpen(false);
            setActiveAugEdit({ id, fromCatalog: true });
          }}
          onClose={() => setAugCatalogOpen(false)}
        />
      )}

      {/* Augmentation Detail Config Modal */}
      {activeAugEdit && activeAugInitialStep && (
        <AugConfigModal
          stepId={activeAugEdit.id}
          initialStep={activeAugInitialStep}
          isExisting={existingAugIds.has(activeAugEdit.id)}
          cameFromCatalog={activeAugEdit.fromCatalog}
          sampleImage={sampleImage}
          onApply={(next) => {
            upsertAugStep(next);
            setActiveAugEdit(null);
          }}
          onRemove={() => {
            removeAugStep(activeAugEdit.id);
            setActiveAugEdit(null);
          }}
          onGoBack={() => {
            const returnToCat = activeAugEdit.fromCatalog;
            setActiveAugEdit(null);
            if (returnToCat) setAugCatalogOpen(true);
          }}
          onClose={() => setActiveAugEdit(null)}
        />
      )}
    </div>
  );
}
