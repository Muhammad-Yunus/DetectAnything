import { useState } from 'react';
import {
  X,
  Check,
  Wand2,
  Images,
  Info,
  Trash2,
  Ban,
  Tags,
  Scan,
  Grid,
  Compass,
} from 'lucide-react';
import { AuthImage } from './AuthImage';
import {
  PREPROCESSING_CATALOG,
  AUGMENTATION_CATALOG,
  createPreprocessingStepFromCatalog,
  createAugmentationStepFromCatalog,
} from '../lib/pipelineCatalog';
import type {
  AugmentationStepConfig,
  AugmentationStepId,
  DatasetImage,
  PreprocessingStepConfig,
  PreprocessingStepId,
  ProjectClassDef,
} from '../types';

function SpecimenVisual({
  sampleImage,
  className = '',
  filter,
  transform,
  grayscaleOverlay,
}: {
  sampleImage?: DatasetImage | null;
  className?: string;
  filter?: string;
  transform?: string;
  grayscaleOverlay?: boolean;
}) {
  const combinedFilter = [filter, grayscaleOverlay ? 'grayscale(100%)' : '']
    .filter(Boolean)
    .join(' ');

  if (sampleImage) {
    return (
      <div
        className={`w-full h-full overflow-hidden ${className}`}
        style={{
          filter: combinedFilter || undefined,
          transform: transform || undefined,
        }}
      >
        <AuthImage
          imageId={sampleImage.id}
          alt={sampleImage.filename}
          variant="thumbnail"
          className="w-full h-full object-cover block"
        />
      </div>
    );
  }

  // Crisp inline SVG specimen fallback when dataset has 0 uploaded images yet
  return (
    <svg
      viewBox="0 0 160 160"
      className={`w-full h-full block ${className}`}
      style={{
        filter: combinedFilter || undefined,
        transform: transform || undefined,
      }}
    >
      <defs>
        <linearGradient id="specimenBg" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor="#4F46E5" />
          <stop offset="100%" stopColor="#0EA5A4" />
        </linearGradient>
      </defs>
      <rect width="160" height="160" fill="url(#specimenBg)" />
      <circle cx="80" cy="68" r="36" fill="#FDE68A" opacity="0.92" />
      <path d="M52 72 Q80 42 108 72 L100 122 L60 122 Z" fill="#F97316" opacity="0.88" />
      <rect x="64" y="58" width="32" height="18" rx="4" fill="#1E293B" opacity="0.7" />
    </svg>
  );
}

export function PipelineEffectPreviewTile({
  effectId,
  sampleImage,
  isBboxLevel = false,
  params,
}: {
  effectId: PreprocessingStepId | AugmentationStepId;
  sampleImage?: DatasetImage | null;
  isBboxLevel?: boolean;
  params?: Record<string, unknown>;
}) {
  if (effectId === 'filter-null') {
    return (
      <div className="w-full h-full bg-gradient-to-br from-sky-400 to-indigo-600 flex items-center justify-center text-white">
        <Ban className="w-9 h-9 stroke-[2.2]" />
      </div>
    );
  }

  if (effectId === 'modify-classes') {
    return (
      <div className="w-full h-full bg-gradient-to-br from-violet-500 to-cyan-500 flex items-center justify-center text-white">
        <Tags className="w-9 h-9 stroke-[2.2]" />
      </div>
    );
  }

  if (effectId === 'auto-orient') {
    return (
      <div className="w-full h-full relative bg-slate-900">
        <SpecimenVisual sampleImage={sampleImage} />
        <div className="absolute inset-0 bg-slate-950/35 flex items-center justify-center text-white">
          <Compass className="w-8 h-8 drop-shadow" />
        </div>
      </div>
    );
  }

  if (effectId === 'mosaic') {
    return (
      <div className="w-full h-full grid grid-cols-2 grid-rows-2 gap-0.5 bg-slate-900">
        <SpecimenVisual sampleImage={sampleImage} transform="scaleX(-1)" />
        <SpecimenVisual sampleImage={sampleImage} filter="brightness(1.15)" />
        <SpecimenVisual sampleImage={sampleImage} filter="saturate(1.3)" />
        <SpecimenVisual sampleImage={sampleImage} filter="contrast(1.15)" />
      </div>
    );
  }

  let filter = '';
  let transform = '';
  let overlay: React.ReactNode = null;

  switch (effectId) {
    case 'flip':
    case 'bbox-flip':
      transform = 'scaleX(-1)';
      break;
    case 'rotate90':
    case 'bbox-rotate90':
      transform = 'rotate(90deg)';
      break;
    case 'rotation':
    case 'bbox-rotation': {
      const deg = Number(params?.rotationDeg ?? 15);
      transform = `rotate(-${Math.min(24, deg)}deg) scale(1.08)`;
      break;
    }
    case 'shear':
    case 'bbox-shear':
      transform = 'skew(-10deg, 6deg) scale(1.08)';
      break;
    case 'crop':
    case 'bbox-crop':
      transform = 'scale(1.28)';
      break;
    case 'grayscale':
      filter = 'grayscale(100%)';
      break;
    case 'auto-contrast':
      filter = 'contrast(1.38) saturate(1.12)';
      break;
    case 'hue':
      filter = `hue-rotate(${Number(params?.hueDeg ?? 35)}deg)`;
      break;
    case 'saturation':
      filter = `saturate(${1 + Number(params?.saturationPct ?? 45) / 100})`;
      break;
    case 'brightness':
    case 'bbox-brightness':
      filter = `brightness(${1 + Number(params?.brightnessPct ?? 25) / 100})`;
      break;
    case 'exposure':
    case 'bbox-exposure':
      filter = `brightness(${1 + Number(params?.exposurePct ?? 20) / 100}) contrast(1.18)`;
      break;
    case 'blur':
    case 'bbox-blur':
      filter = `blur(${Math.max(1.5, Number(params?.blurPx ?? 2))}px)`;
      break;
    case 'noise':
    case 'bbox-noise':
      overlay = (
        <div
          className="absolute inset-0 pointer-events-none opacity-45 mix-blend-overlay"
          style={{
            backgroundImage:
              'radial-gradient(circle, #ffffff 1px, transparent 1px), radial-gradient(circle, #000000 1px, transparent 1px)',
            backgroundSize: '4px 4px',
            backgroundPosition: '0 0, 2px 2px',
          }}
        />
      );
      break;
    case 'cutout':
      overlay = (
        <div className="absolute right-2.5 bottom-3 w-7 h-7 bg-slate-950 border border-white/20 rounded-xs shadow-sm" />
      );
      break;
    case 'tile': {
      const rows = Number(params?.tileRows ?? 2);
      const cols = Number(params?.tileCols ?? 2);
      overlay = (
        <div
          className="absolute inset-0 grid pointer-events-none"
          style={{
            gridTemplateRows: `repeat(${rows}, minmax(0, 1fr))`,
            gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))`,
          }}
        >
          {Array.from({ length: rows * cols }).map((_, idx) => (
            <div key={idx} className="border border-white/80" />
          ))}
        </div>
      );
      break;
    }
    case 'static-crop':
      overlay = (
        <div className="absolute inset-0 bg-slate-950/35 pointer-events-none flex items-center justify-center">
          <div className="w-[72%] h-[72%] border-2 border-white rounded-xs bg-transparent shadow-sm" />
        </div>
      );
      break;
    case 'isolate-objects':
      overlay = (
        <div className="absolute inset-0 pointer-events-none flex items-center justify-center">
          <Scan className="w-8 h-8 text-white drop-shadow" />
        </div>
      );
      transform = 'scale(1.18)';
      break;
    case 'resize':
      overlay = (
        <div className="absolute inset-x-0 bottom-1 flex justify-center pointer-events-none">
          <span className="bg-slate-950/75 text-white font-mono text-[9px] px-1.5 py-0.5 rounded">
            {Number(params?.targetWidth ?? params?.targetSize ?? 640)}×
            {Number(params?.targetHeight ?? params?.targetSize ?? 640)}
          </span>
        </div>
      );
      break;
  }

  return (
    <div className="w-full h-full relative bg-slate-900 overflow-hidden">
      <SpecimenVisual sampleImage={sampleImage} filter={filter} transform={transform} />
      {overlay}
      {isBboxLevel && (
        <div className="absolute inset-[18%] border-2 border-emerald-400 pointer-events-none shadow-xs" />
      )}
    </div>
  );
}

export function PreprocessingCatalogModal({
  existingIds,
  sampleImage,
  onSelectOption,
  onClose,
}: {
  existingIds: Set<PreprocessingStepId>;
  sampleImage?: DatasetImage | null;
  onSelectOption: (id: PreprocessingStepId) => void;
  onClose: () => void;
}) {
  return (
    <div
      className="fixed inset-0 z-50 bg-slate-950/55 backdrop-blur-[1px] flex items-center justify-center p-4"
      onClick={onClose}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Preprocessing Options"
        className="w-full max-w-3xl rounded-xl border border-slate-200 bg-white shadow-2xl overflow-hidden flex flex-col max-h-[88vh]"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between px-6 py-4 border-b border-slate-200">
          <div className="flex items-center gap-2.5">
            <Wand2 className="w-5 h-5 text-slate-800" />
            <h2 className="font-display text-lg font-bold text-slate-900">
              Preprocessing Options
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close Preprocessing Options"
            className="p-1.5 rounded-lg text-slate-400 hover:text-slate-700 hover:bg-slate-100 cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <div className="px-6 py-3 bg-slate-50 border-b border-slate-200 text-xs text-slate-600 text-center">
          Preprocessing standardizes every dataset split before training to stabilize convergence and boost inference consistency.
        </div>

        <div className="p-6 overflow-y-auto">
          <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-5 gap-4">
            {PREPROCESSING_CATALOG.map((item) => {
              const added = existingIds.has(item.id);
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => onSelectOption(item.id)}
                  className="group flex flex-col items-center text-center focus:outline-none cursor-pointer"
                >
                  <div
                    className={`w-full aspect-square rounded-lg overflow-hidden border-2 transition-all relative ${
                      added
                        ? 'border-[#6927FF] ring-2 ring-[#6927FF]/20'
                        : 'border-slate-200 group-hover:border-[#6927FF]'
                    }`}
                  >
                    <PipelineEffectPreviewTile
                      effectId={item.id}
                      sampleImage={sampleImage}
                      params={item.defaultParams as Record<string, unknown>}
                    />
                    {added && (
                      <div className="absolute top-1.5 right-1.5 w-5 h-5 rounded-full bg-[#6927FF] text-white flex items-center justify-center shadow">
                        <Check className="w-3 h-3 stroke-[3]" />
                      </div>
                    )}
                  </div>
                  <span className="mt-2 text-xs font-medium text-slate-700 group-hover:text-[#5B21B6] leading-tight">
                    {item.label}
                  </span>
                </button>
              );
            })}
          </div>
        </div>

        <div className="px-6 py-3.5 border-t border-slate-200 bg-white flex items-center justify-between">
          <span className="text-xs text-slate-500">
            Click any tile to configure details and preview before applying
          </span>
          <button
            type="button"
            onClick={onClose}
            className="px-4 py-2 rounded-lg border border-slate-300 bg-white hover:bg-slate-50 text-xs font-semibold text-slate-700 cursor-pointer"
          >
            Cancel
          </button>
        </div>
      </div>
    </div>
  );
}

export function AugmentationCatalogModal({
  existingIds,
  sampleImage,
  onSelectOption,
  onClose,
}: {
  existingIds: Set<AugmentationStepId>;
  sampleImage?: DatasetImage | null;
  onSelectOption: (id: AugmentationStepId) => void;
  onClose: () => void;
}) {
  const imageLevel = AUGMENTATION_CATALOG.filter((a) => a.level === 'image');
  const bboxLevel = AUGMENTATION_CATALOG.filter((a) => a.level === 'bbox');

  return (
    <div
      className="fixed inset-0 z-50 bg-slate-950/55 backdrop-blur-[1px] flex items-center justify-center p-4"
      onClick={onClose}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Augmentation Options"
        className="w-full max-w-3xl rounded-xl border border-slate-200 bg-white shadow-2xl overflow-hidden flex flex-col max-h-[90vh]"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between px-6 py-4 border-b border-slate-200">
          <div className="flex items-center gap-2.5">
            <Images className="w-5 h-5 text-slate-800" />
            <h2 className="font-display text-lg font-bold text-slate-900">
              Augmentation Options
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close Augmentation Options"
            className="p-1.5 rounded-lg text-slate-400 hover:text-slate-700 hover:bg-slate-100 cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <div className="px-6 py-3 bg-slate-50 border-b border-slate-200 text-xs text-slate-600 text-center">
          Augmentations generate diverse training variants from your training split so your model generalizes across real-world conditions.
        </div>

        <div className="p-6 overflow-y-auto space-y-6">
          <div>
            <h3 className="text-xs font-bold tracking-wide text-slate-500 uppercase mb-3">
              Image Level Augmentations
            </h3>
            <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-5 gap-4">
              {imageLevel.map((item) => {
                const added = existingIds.has(item.id);
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => onSelectOption(item.id)}
                    className="group flex flex-col items-center text-center focus:outline-none cursor-pointer"
                  >
                    <div
                      className={`w-full aspect-square rounded-lg overflow-hidden border-2 transition-all relative ${
                        added
                          ? 'border-[#6927FF] ring-2 ring-[#6927FF]/20'
                          : 'border-slate-200 group-hover:border-[#6927FF]'
                      }`}
                    >
                      <PipelineEffectPreviewTile
                        effectId={item.id}
                        sampleImage={sampleImage}
                        params={item.defaultParams as Record<string, unknown>}
                      />
                      {added && (
                        <div className="absolute top-1.5 right-1.5 w-5 h-5 rounded-full bg-[#6927FF] text-white flex items-center justify-center shadow">
                          <Check className="w-3 h-3 stroke-[3]" />
                        </div>
                      )}
                    </div>
                    <span className="mt-2 text-xs font-medium text-slate-700 group-hover:text-[#5B21B6]">
                      {item.shortLabel}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="pt-2 border-t border-slate-100">
            <div className="flex items-center gap-2 mb-3">
              <h3 className="text-xs font-bold tracking-wide text-slate-500 uppercase">
                Bounding Box Level Augmentations
              </h3>
              <span
                title="Applies transforms strictly inside annotated object boxes while preserving surrounding scene background."
                className="text-slate-400 inline-flex items-center"
              >
                <Info className="w-3.5 h-3.5" />
              </span>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-5 gap-4">
              {bboxLevel.map((item) => {
                const added = existingIds.has(item.id);
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => onSelectOption(item.id)}
                    className="group flex flex-col items-center text-center focus:outline-none cursor-pointer"
                  >
                    <div
                      className={`w-full aspect-square rounded-lg overflow-hidden border-2 transition-all relative ${
                        added
                          ? 'border-[#6927FF] ring-2 ring-[#6927FF]/20'
                          : 'border-slate-200 group-hover:border-[#6927FF]'
                      }`}
                    >
                      <PipelineEffectPreviewTile
                        effectId={item.id}
                        sampleImage={sampleImage}
                        isBboxLevel
                        params={item.defaultParams as Record<string, unknown>}
                      />
                      {added && (
                        <div className="absolute top-1.5 right-1.5 w-5 h-5 rounded-full bg-[#6927FF] text-white flex items-center justify-center shadow">
                          <Check className="w-3 h-3 stroke-[3]" />
                        </div>
                      )}
                    </div>
                    <span className="mt-2 text-xs font-medium text-slate-700 group-hover:text-[#5B21B6]">
                      {item.shortLabel}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        <div className="px-6 py-3.5 border-t border-slate-200 bg-white flex items-center justify-between">
          <span className="text-xs text-slate-500">
            Click any tile to configure range, direction, or intensity
          </span>
          <button
            type="button"
            onClick={onClose}
            className="px-4 py-2 rounded-lg border border-slate-300 bg-white hover:bg-slate-50 text-xs font-semibold text-slate-700 cursor-pointer"
          >
            Cancel
          </button>
        </div>
      </div>
    </div>
  );
}

export function PrepConfigModal({
  stepId,
  initialStep,
  isExisting,
  cameFromCatalog,
  sampleImage,
  projectClasses,
  onApply,
  onRemove,
  onGoBack,
  onClose,
}: {
  stepId: PreprocessingStepId;
  initialStep: PreprocessingStepConfig;
  isExisting: boolean;
  cameFromCatalog: boolean;
  sampleImage?: DatasetImage | null;
  projectClasses: ProjectClassDef[];
  onApply: (next: PreprocessingStepConfig) => void;
  onRemove?: () => void;
  onGoBack: () => void;
  onClose: () => void;
}) {
  const catalogItem =
    PREPROCESSING_CATALOG.find((c) => c.id === stepId) || PREPROCESSING_CATALOG[0];
  const [params, setParams] = useState(() => ({
    ...catalogItem.defaultParams,
    ...(initialStep.params || {}),
  }));

  const targetW = Number(params.targetWidth ?? params.targetSize ?? 640);
  const targetH = Number(params.targetHeight ?? params.targetSize ?? 640);
  const resizeMode = params.resizeMode || 'fill';
  const contrastMode = params.contrastMode || 'stretch';
  const cropXMin = Number(params.cropXMin ?? 5);
  const cropXMax = Number(params.cropXMax ?? 95);
  const cropYMin = Number(params.cropYMin ?? 5);
  const cropYMax = Number(params.cropYMax ?? 95);
  const tileRows = Number(params.tileRows ?? 2);
  const tileCols = Number(params.tileCols ?? 2);
  const isolatePaddingPct = Number(params.isolatePaddingPct ?? 12);
  const omittedSet = new Set(params.omittedClasses || []);
  const remapClasses = params.remapClasses || {};

  function handleSave() {
    const next = createPreprocessingStepFromCatalog(stepId, params, false);
    onApply(next);
  }

  return (
    <div
      className="fixed inset-0 z-50 bg-slate-950/55 backdrop-blur-[1px] flex items-center justify-center p-4"
      onClick={onClose}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label={`Configure ${catalogItem.label}`}
        className="w-full max-w-4xl rounded-xl border border-slate-200 bg-white shadow-2xl overflow-hidden flex flex-col max-h-[90vh]"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between px-6 py-4 border-b border-slate-200">
          <h2 className="font-display text-lg font-bold text-slate-900">
            {catalogItem.label}
          </h2>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close"
            className="p-1.5 rounded-lg text-slate-400 hover:text-slate-700 hover:bg-slate-100 cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-12 flex-1 min-h-0 overflow-y-auto">
          {/* Left Visual Before / After Preview */}
          <div className="md:col-span-6 bg-[#D8DADF] p-6 flex flex-col items-center justify-center gap-5">
            <div className="flex flex-col items-center">
              <div className="w-44 h-44 rounded-lg overflow-hidden border border-slate-300 bg-slate-900 shadow-xs">
                <SpecimenVisual sampleImage={sampleImage} />
              </div>
              <span className="mt-1.5 text-xs font-medium text-slate-700">
                original {sampleImage ? `(${sampleImage.width}×${sampleImage.height})` : ''}
              </span>
            </div>

            <div className="flex flex-col items-center">
              <div className="w-44 h-44 rounded-lg overflow-hidden border border-slate-300 bg-[#727272] shadow-xs relative">
                {stepId === 'resize' && (
                  <div
                    className={`w-full h-full flex items-center justify-center ${
                      resizeMode === 'contain' || resizeMode === 'fit-reflect' ? 'p-3' : ''
                    }`}
                  >
                    <SpecimenVisual
                      sampleImage={sampleImage}
                      className={
                        resizeMode === 'contain' || resizeMode === 'fit-reflect'
                          ? '!h-[72%] rounded-xs'
                          : ''
                      }
                    />
                  </div>
                )}

                {stepId === 'auto-contrast' && (
                  <SpecimenVisual
                    sampleImage={sampleImage}
                    filter={
                      contrastMode === 'clahe'
                        ? 'contrast(1.45) saturate(1.18)'
                        : 'contrast(1.32)'
                    }
                  />
                )}

                {stepId === 'grayscale' && (
                  <SpecimenVisual sampleImage={sampleImage} grayscaleOverlay />
                )}

                {stepId === 'static-crop' && (
                  <div className="w-full h-full relative">
                    <SpecimenVisual sampleImage={sampleImage} />
                    <div
                      className="absolute border-2 border-[#D4FF00] bg-[#D4FF00]/10 pointer-events-none"
                      style={{
                        left: `${cropXMin}%`,
                        width: `${Math.max(5, cropXMax - cropXMin)}%`,
                        top: `${cropYMin}%`,
                        height: `${Math.max(5, cropYMax - cropYMin)}%`,
                      }}
                    />
                  </div>
                )}

                {stepId === 'tile' && (
                  <div className="w-full h-full relative">
                    <SpecimenVisual sampleImage={sampleImage} />
                    <div
                      className="absolute inset-0 grid pointer-events-none"
                      style={{
                        gridTemplateRows: `repeat(${tileRows}, minmax(0, 1fr))`,
                        gridTemplateColumns: `repeat(${tileCols}, minmax(0, 1fr))`,
                      }}
                    >
                      {Array.from({ length: tileRows * tileCols }).map((_, i) => (
                        <div key={i} className="border border-white/85" />
                      ))}
                    </div>
                  </div>
                )}

                {stepId === 'isolate-objects' && (
                  <SpecimenVisual
                    sampleImage={sampleImage}
                    transform={`scale(${Math.max(1.05, 1.45 - isolatePaddingPct / 100)})`}
                  />
                )}

                {(stepId === 'auto-orient' ||
                  stepId === 'filter-null' ||
                  stepId === 'modify-classes') && (
                  <PipelineEffectPreviewTile
                    effectId={stepId}
                    sampleImage={sampleImage}
                    params={params as Record<string, unknown>}
                  />
                )}
              </div>
              <span className="mt-1.5 text-xs font-medium text-slate-700">
                {stepId === 'resize'
                  ? `resized (${targetW}×${targetH})`
                  : stepId === 'tile'
                  ? `${tileRows * tileCols} tiles (${tileRows}×${tileCols})`
                  : 'preprocessed'}
              </span>
            </div>
          </div>

          {/* Right Controls Panel */}
          <div className="md:col-span-6 bg-[#F4F5F7] p-6 flex flex-col justify-between gap-6 border-t md:border-t-0 md:border-l border-slate-200">
            <div className="space-y-4">
              <div>
                <h3 className="text-sm font-bold text-slate-900">{catalogItem.label}</h3>
                <p className="text-xs text-slate-600 mt-1 leading-relaxed">
                  {catalogItem.description}
                </p>
              </div>

              {stepId === 'resize' && (
                <div className="space-y-3">
                  <select
                    value={resizeMode}
                    onChange={(e) =>
                      setParams((prev) => ({
                        ...prev,
                        resizeMode: e.target.value as 'fill' | 'contain' | 'cover' | 'fit-reflect',
                      }))
                    }
                    className="w-full rounded-lg border-2 border-[#6927FF]/60 bg-white px-3 py-2 text-sm font-medium text-slate-800 focus:border-[#6927FF] focus:outline-none"
                  >
                    <option value="fill">Stretch to</option>
                    <option value="contain">Fit within (Letterbox pad)</option>
                    <option value="cover">Fill (Center crop)</option>
                    <option value="fit-reflect">Fit (Reflect edges)</option>
                  </select>

                  <div className="flex items-center gap-2.5">
                    <input
                      type="number"
                      min={256}
                      max={1280}
                      step={32}
                      value={targetW}
                      onChange={(e) => {
                        const val = Number(e.target.value) || 640;
                        setParams((prev) => ({
                          ...prev,
                          targetWidth: val,
                          targetSize: Math.max(val, targetH),
                        }));
                      }}
                      className="w-24 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-sm font-mono text-slate-900 text-center focus:border-[#6927FF] focus:outline-none"
                    />
                    <span className="text-xs font-semibold text-slate-500">×</span>
                    <input
                      type="number"
                      min={256}
                      max={1280}
                      step={32}
                      value={targetH}
                      onChange={(e) => {
                        const val = Number(e.target.value) || 640;
                        setParams((prev) => ({
                          ...prev,
                          targetHeight: val,
                          targetSize: Math.max(targetW, val),
                        }));
                      }}
                      className="w-24 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-sm font-mono text-slate-900 text-center focus:border-[#6927FF] focus:outline-none"
                    />
                  </div>

                  <div className="flex flex-wrap gap-1.5 pt-1">
                    {[416, 512, 640, 800, 1024].map((preset) => (
                      <button
                        key={preset}
                        type="button"
                        onClick={() =>
                          setParams((prev) => ({
                            ...prev,
                            targetSize: preset,
                            targetWidth: preset,
                            targetHeight: preset,
                          }))
                        }
                        className={`px-2.5 py-1 rounded text-xs font-mono border cursor-pointer ${
                          targetW === preset && targetH === preset
                            ? 'bg-[#6927FF] text-white border-[#6927FF]'
                            : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-100'
                        }`}
                      >
                        {preset}×{preset}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {stepId === 'auto-contrast' && (
                <div className="space-y-2">
                  <label className="block text-xs font-semibold text-slate-700">
                    Contrast Algorithm
                  </label>
                  <div className="space-y-2">
                    {[
                      {
                        value: 'stretch',
                        title: 'Contrast Stretching',
                        desc: 'Fast global histogram normalization across channels',
                      },
                      {
                        value: 'clahe',
                        title: 'Adaptive Equalization (CLAHE)',
                        desc: 'Enhances fine edge contrast across local tiles',
                      },
                    ].map((opt) => (
                      <label
                        key={opt.value}
                        className={`flex items-start gap-2.5 rounded-lg border p-3 cursor-pointer ${
                          contrastMode === opt.value
                            ? 'border-[#6927FF] bg-white'
                            : 'border-slate-200 bg-white/60'
                        }`}
                      >
                        <input
                          type="radio"
                          name="contrastMode"
                          checked={contrastMode === opt.value}
                          onChange={() =>
                            setParams((prev) => ({
                              ...prev,
                              contrastMode: opt.value as 'stretch' | 'clahe',
                            }))
                          }
                          className="mt-0.5 accent-[#6927FF]"
                        />
                        <div>
                          <div className="text-xs font-semibold text-slate-900">{opt.title}</div>
                          <div className="text-[11px] text-slate-500">{opt.desc}</div>
                        </div>
                      </label>
                    ))}
                  </div>
                </div>
              )}

              {stepId === 'static-crop' && (
                <div className="space-y-4">
                  <div>
                    <div className="flex justify-between text-xs font-medium text-slate-700 mb-1">
                      <span>Horizontal Crop Window</span>
                      <span className="font-mono">{cropXMin}% – {cropXMax}%</span>
                    </div>
                    <div className="grid grid-cols-2 gap-3">
                      <label className="text-[11px] text-slate-500">
                        Left ({cropXMin}%)
                        <input
                          type="range"
                          min={0}
                          max={Math.max(0, cropXMax - 15)}
                          value={cropXMin}
                          onChange={(e) =>
                            setParams((p) => ({ ...p, cropXMin: Number(e.target.value) }))
                          }
                          className="w-full accent-[#6927FF]"
                        />
                      </label>
                      <label className="text-[11px] text-slate-500">
                        Right ({cropXMax}%)
                        <input
                          type="range"
                          min={Math.min(100, cropXMin + 15)}
                          max={100}
                          value={cropXMax}
                          onChange={(e) =>
                            setParams((p) => ({ ...p, cropXMax: Number(e.target.value) }))
                          }
                          className="w-full accent-[#6927FF]"
                        />
                      </label>
                    </div>
                  </div>

                  <div>
                    <div className="flex justify-between text-xs font-medium text-slate-700 mb-1">
                      <span>Vertical Crop Window</span>
                      <span className="font-mono">{cropYMin}% – {cropYMax}%</span>
                    </div>
                    <div className="grid grid-cols-2 gap-3">
                      <label className="text-[11px] text-slate-500">
                        Top ({cropYMin}%)
                        <input
                          type="range"
                          min={0}
                          max={Math.max(0, cropYMax - 15)}
                          value={cropYMin}
                          onChange={(e) =>
                            setParams((p) => ({ ...p, cropYMin: Number(e.target.value) }))
                          }
                          className="w-full accent-[#6927FF]"
                        />
                      </label>
                      <label className="text-[11px] text-slate-500">
                        Bottom ({cropYMax}%)
                        <input
                          type="range"
                          min={Math.min(100, cropYMin + 15)}
                          max={100}
                          value={cropYMax}
                          onChange={(e) =>
                            setParams((p) => ({ ...p, cropYMax: Number(e.target.value) }))
                          }
                          className="w-full accent-[#6927FF]"
                        />
                      </label>
                    </div>
                  </div>
                </div>
              )}

              {stepId === 'tile' && (
                <div className="space-y-3">
                  <div className="grid grid-cols-2 gap-4">
                    <div>
                      <label className="block text-xs font-semibold text-slate-700 mb-1">
                        Rows ({tileRows})
                      </label>
                      <input
                        type="range"
                        min={1}
                        max={4}
                        step={1}
                        value={tileRows}
                        onChange={(e) =>
                          setParams((p) => ({ ...p, tileRows: Number(e.target.value) }))
                        }
                        className="w-full accent-[#6927FF]"
                      />
                    </div>
                    <div>
                      <label className="block text-xs font-semibold text-slate-700 mb-1">
                        Columns ({tileCols})
                      </label>
                      <input
                        type="range"
                        min={1}
                        max={4}
                        step={1}
                        value={tileCols}
                        onChange={(e) =>
                          setParams((p) => ({ ...p, tileCols: Number(e.target.value) }))
                        }
                        className="w-full accent-[#6927FF]"
                      />
                    </div>
                  </div>
                  <div className="inline-flex items-center gap-2 text-xs text-slate-700 font-mono bg-white border border-slate-200 rounded-lg px-3 py-2">
                    <Grid className="w-3.5 h-3.5 text-[#6927FF]" />
                    <span>
                      Produces {tileRows * tileCols} tiles per frame with automatic annotation slicing
                    </span>
                  </div>
                </div>
              )}

              {stepId === 'isolate-objects' && (
                <div className="space-y-2">
                  <div className="flex items-center justify-between text-xs font-semibold text-slate-700">
                    <span>Context Padding Around Objects</span>
                    <span className="font-mono text-[#6927FF]">{isolatePaddingPct}%</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={40}
                    step={2}
                    value={isolatePaddingPct}
                    onChange={(e) =>
                      setParams((p) => ({ ...p, isolatePaddingPct: Number(e.target.value) }))
                    }
                    className="w-full accent-[#6927FF]"
                  />
                </div>
              )}

              {stepId === 'modify-classes' && (
                <div className="space-y-2.5">
                  <div className="text-xs font-semibold text-slate-700">
                    Project Classes ({projectClasses.length})
                  </div>
                  <div className="rounded-lg border border-slate-200 bg-white divide-y divide-slate-100 max-h-48 overflow-y-auto">
                    {projectClasses.map((cls) => {
                      const isOmitted = omittedSet.has(cls.name);
                      const mapped = remapClasses[cls.name] || '';
                      return (
                        <div key={cls.id} className="px-3 py-2 flex items-center gap-2 text-xs">
                          <input
                            type="checkbox"
                            checked={!isOmitted}
                            aria-label={`Include ${cls.name}`}
                            onChange={(e) => {
                              const nextSet = new Set(omittedSet);
                              if (e.target.checked) nextSet.delete(cls.name);
                              else nextSet.add(cls.name);
                              setParams((p) => ({
                                ...p,
                                omittedClasses: Array.from(nextSet),
                              }));
                            }}
                            className="accent-[#6927FF]"
                          />
                          <span
                            className={`font-mono font-semibold min-w-[90px] truncate ${
                              isOmitted ? 'line-through text-slate-400' : 'text-slate-800'
                            }`}
                          >
                            {cls.name}
                          </span>
                          <input
                            type="text"
                            disabled={isOmitted}
                            placeholder="Remap name (optional)"
                            value={mapped}
                            onChange={(e) => {
                              const val = e.target.value;
                              setParams((p) => ({
                                ...p,
                                remapClasses: {
                                  ...(p.remapClasses || {}),
                                  [cls.name]: val,
                                },
                              }));
                            }}
                            className="flex-1 rounded border border-slate-200 px-2 py-1 text-xs disabled:opacity-40 focus:border-[#6927FF] focus:outline-none"
                          />
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              <div className="rounded-lg bg-sky-100/70 border border-sky-200/80 p-3.5 text-xs text-slate-700 leading-relaxed">
                <div className="font-semibold text-slate-900 mb-0.5">
                  Pipeline Guidance
                </div>
                {catalogItem.guidance}
              </div>
            </div>

            <div className="text-[11px] text-slate-500">
              Applied uniformly across train, valid, and test splits during snapshot generation.
            </div>
          </div>
        </div>

        <div className="px-6 py-3.5 border-t border-slate-200 bg-white flex items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onGoBack}
              className="px-4 py-2 rounded-lg border border-slate-300 bg-white hover:bg-slate-50 text-xs font-semibold text-slate-700 cursor-pointer"
            >
              {cameFromCatalog ? 'Go Back' : 'Cancel'}
            </button>
            {isExisting && onRemove && (
              <button
                type="button"
                onClick={onRemove}
                className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg border border-red-200 bg-red-50 hover:bg-red-100 text-xs font-semibold text-red-700 cursor-pointer"
              >
                <Trash2 className="w-3.5 h-3.5" />
                <span>Remove</span>
              </button>
            )}
          </div>

          <button
            type="button"
            onClick={handleSave}
            className="px-5 py-2 rounded-lg bg-[#6927FF] hover:bg-[#571CE0] text-xs font-semibold text-white cursor-pointer"
          >
            Apply
          </button>
        </div>
      </div>
    </div>
  );
}

export function AugConfigModal({
  stepId,
  initialStep,
  isExisting,
  cameFromCatalog,
  sampleImage,
  onApply,
  onRemove,
  onGoBack,
  onClose,
}: {
  stepId: AugmentationStepId;
  initialStep: AugmentationStepConfig;
  isExisting: boolean;
  cameFromCatalog: boolean;
  sampleImage?: DatasetImage | null;
  onApply: (next: AugmentationStepConfig) => void;
  onRemove?: () => void;
  onGoBack: () => void;
  onClose: () => void;
}) {
  const catalogItem =
    AUGMENTATION_CATALOG.find((c) => c.id === stepId) || AUGMENTATION_CATALOG[0];
  const isBboxLevel = catalogItem.level === 'bbox';

  const [params, setParams] = useState(() => ({
    ...catalogItem.defaultParams,
    ...(initialStep.params || {}),
  }));

  const brightnessPct = Number(params.brightnessPct ?? 15);
  const exposurePct = Number(params.exposurePct ?? 15);
  const rotationDeg = Number(params.rotationDeg ?? 15);
  const hueDeg = Number(params.hueDeg ?? 15);
  const saturationPct = Number(params.saturationPct ?? 25);
  const shearXDeg = Number(params.shearXDeg ?? 10);
  const shearYDeg = Number(params.shearYDeg ?? 10);
  const blurPx = Number(params.blurPx ?? 1.5);
  const noisePct = Number(params.noisePct ?? 0.5);
  const grayscalePct = Number(params.grayscalePct ?? 20);
  const minZoomPct = Number(params.minZoomPct ?? 0);
  const maxZoomPct = Number(params.maxZoomPct ?? 20);
  const cutoutCount = Number(params.cutoutCount ?? 3);
  const cutoutSizePct = Number(params.cutoutSizePct ?? 10);
  const mosaicProb = Number(params.mosaicProb ?? 100);
  const brighten = params.brighten !== false;
  const darken = params.darken !== false;
  const horizontal = params.horizontal !== false;
  const vertical = Boolean(params.vertical ?? params.flipVertical);
  const clockwise = params.clockwise !== false;
  const counterClockwise = params.counterClockwise !== false;
  const upsideDown = Boolean(params.upsideDown);

  const isSymmetricRange =
    stepId === 'brightness' ||
    stepId === 'bbox-brightness' ||
    stepId === 'exposure' ||
    stepId === 'bbox-exposure' ||
    stepId === 'rotation' ||
    stepId === 'bbox-rotation' ||
    stepId === 'hue' ||
    stepId === 'saturation' ||
    stepId === 'shear' ||
    stepId === 'bbox-shear';

  function renderSymmetricBottomTiles() {
    if (stepId === 'brightness' || stepId === 'bbox-brightness') {
      const darkFactor = Math.max(0.15, 1 - brightnessPct / 100);
      const brightFactor = 1 + brightnessPct / 100;
      return (
        <div className="flex items-center justify-center gap-4">
          {darken && (
            <div className="flex flex-col items-center">
              <div className="w-36 h-36 rounded-md overflow-hidden border border-slate-300 bg-slate-900 relative">
                <SpecimenVisual
                  sampleImage={sampleImage}
                  filter={`brightness(${darkFactor})`}
                />
                {isBboxLevel && (
                  <div className="absolute inset-[18%] border-2 border-emerald-400 pointer-events-none" />
                )}
              </div>
              <span className="mt-1.5 text-xs font-mono text-slate-700">-{brightnessPct}%</span>
            </div>
          )}
          {brighten && (
            <div className="flex flex-col items-center">
              <div className="w-36 h-36 rounded-md overflow-hidden border border-slate-300 bg-slate-900 relative">
                <SpecimenVisual
                  sampleImage={sampleImage}
                  filter={`brightness(${brightFactor})`}
                />
                {isBboxLevel && (
                  <div className="absolute inset-[18%] border-2 border-emerald-400 pointer-events-none" />
                )}
              </div>
              <span className="mt-1.5 text-xs font-mono text-slate-700">+{brightnessPct}%</span>
            </div>
          )}
        </div>
      );
    }

    if (stepId === 'exposure' || stepId === 'bbox-exposure') {
      return (
        <div className="flex items-center justify-center gap-4">
          {darken && (
            <div className="flex flex-col items-center">
              <div className="w-36 h-36 rounded-md overflow-hidden border border-slate-300 bg-slate-900 relative">
                <SpecimenVisual
                  sampleImage={sampleImage}
                  filter={`brightness(${Math.max(0.35, 1 - exposurePct / 100)}) contrast(1.12)`}
                />
              </div>
              <span className="mt-1.5 text-xs font-mono text-slate-700">-{exposurePct}%</span>
            </div>
          )}
          {brighten && (
            <div className="flex flex-col items-center">
              <div className="w-36 h-36 rounded-md overflow-hidden border border-slate-300 bg-slate-900 relative">
                <SpecimenVisual
                  sampleImage={sampleImage}
                  filter={`brightness(${1 + exposurePct / 100}) contrast(1.15)`}
                />
              </div>
              <span className="mt-1.5 text-xs font-mono text-slate-700">+{exposurePct}%</span>
            </div>
          )}
        </div>
      );
    }

    if (stepId === 'rotation' || stepId === 'bbox-rotation') {
      return (
        <div className="flex items-center justify-center gap-4">
          <div className="flex flex-col items-center">
            <div className="w-36 h-36 rounded-md overflow-hidden border border-slate-300 bg-slate-900">
              <SpecimenVisual
                sampleImage={sampleImage}
                transform={`rotate(-${rotationDeg}deg) scale(1.1)`}
              />
            </div>
            <span className="mt-1.5 text-xs font-mono text-slate-700">-{rotationDeg}°</span>
          </div>
          <div className="flex flex-col items-center">
            <div className="w-36 h-36 rounded-md overflow-hidden border border-slate-300 bg-slate-900">
              <SpecimenVisual
                sampleImage={sampleImage}
                transform={`rotate(${rotationDeg}deg) scale(1.1)`}
              />
            </div>
            <span className="mt-1.5 text-xs font-mono text-slate-700">+{rotationDeg}°</span>
          </div>
        </div>
      );
    }

    if (stepId === 'hue') {
      return (
        <div className="flex items-center justify-center gap-4">
          <div className="flex flex-col items-center">
            <div className="w-36 h-36 rounded-md overflow-hidden border border-slate-300 bg-slate-900">
              <SpecimenVisual sampleImage={sampleImage} filter={`hue-rotate(-${hueDeg}deg)`} />
            </div>
            <span className="mt-1.5 text-xs font-mono text-slate-700">-{hueDeg}°</span>
          </div>
          <div className="flex flex-col items-center">
            <div className="w-36 h-36 rounded-md overflow-hidden border border-slate-300 bg-slate-900">
              <SpecimenVisual sampleImage={sampleImage} filter={`hue-rotate(${hueDeg}deg)`} />
            </div>
            <span className="mt-1.5 text-xs font-mono text-slate-700">+{hueDeg}°</span>
          </div>
        </div>
      );
    }

    if (stepId === 'saturation') {
      return (
        <div className="flex items-center justify-center gap-4">
          <div className="flex flex-col items-center">
            <div className="w-36 h-36 rounded-md overflow-hidden border border-slate-300 bg-slate-900">
              <SpecimenVisual
                sampleImage={sampleImage}
                filter={`saturate(${Math.max(0.1, 1 - saturationPct / 100)})`}
              />
            </div>
            <span className="mt-1.5 text-xs font-mono text-slate-700">-{saturationPct}%</span>
          </div>
          <div className="flex flex-col items-center">
            <div className="w-36 h-36 rounded-md overflow-hidden border border-slate-300 bg-slate-900">
              <SpecimenVisual
                sampleImage={sampleImage}
                filter={`saturate(${1 + saturationPct / 100})`}
              />
            </div>
            <span className="mt-1.5 text-xs font-mono text-slate-700">+{saturationPct}%</span>
          </div>
        </div>
      );
    }

    return (
      <div className="flex items-center justify-center gap-4">
        <div className="flex flex-col items-center">
          <div className="w-36 h-36 rounded-md overflow-hidden border border-slate-300 bg-slate-900">
            <SpecimenVisual
              sampleImage={sampleImage}
              transform={`skew(-${shearXDeg}deg, -${shearYDeg}deg) scale(1.08)`}
            />
          </div>
          <span className="mt-1.5 text-xs font-mono text-slate-700">-{shearXDeg}°</span>
        </div>
        <div className="flex flex-col items-center">
          <div className="w-36 h-36 rounded-md overflow-hidden border border-slate-300 bg-slate-900">
            <SpecimenVisual
              sampleImage={sampleImage}
              transform={`skew(${shearXDeg}deg, ${shearYDeg}deg) scale(1.08)`}
            />
          </div>
          <span className="mt-1.5 text-xs font-mono text-slate-700">+{shearXDeg}°</span>
        </div>
      </div>
    );
  }

  function handleSave() {
    const next = createAugmentationStepFromCatalog(
      stepId,
      params,
      false,
      isExisting && initialStep.reason ? initialStep.reason : 'Configured manually'
    );
    onApply(next);
  }

  return (
    <div
      className="fixed inset-0 z-50 bg-slate-950/55 backdrop-blur-[1px] flex items-center justify-center p-4"
      onClick={onClose}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label={`Configure ${catalogItem.label}`}
        className="w-full max-w-4xl rounded-xl border border-slate-200 bg-white shadow-2xl overflow-hidden flex flex-col max-h-[90vh]"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between px-6 py-4 border-b border-slate-200">
          <div className="flex items-center gap-2.5">
            <h2 className="font-display text-lg font-bold text-slate-900">
              {catalogItem.label}
            </h2>
            {isBboxLevel && (
              <span className="text-xs font-mono text-emerald-700">
                · Object-Level Region
              </span>
            )}
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close"
            className="p-1.5 rounded-lg text-slate-400 hover:text-slate-700 hover:bg-slate-100 cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-12 flex-1 min-h-0 overflow-y-auto">
          {/* Left Visual Comparison Preview */}
          <div className="md:col-span-6 bg-[#D8DADF] p-6 flex flex-col items-center justify-center gap-5 min-h-[380px]">
            <div className="flex flex-col items-center">
              <div className="w-40 h-40 rounded-md overflow-hidden border border-slate-300 bg-slate-900 shadow-xs relative">
                <SpecimenVisual sampleImage={sampleImage} />
                {isBboxLevel && (
                  <div className="absolute inset-[18%] border-2 border-emerald-400 pointer-events-none" />
                )}
              </div>
              <span className="mt-1.5 text-xs font-mono text-slate-700">
                {isSymmetricRange ? (stepId.includes('rotation') || stepId === 'hue' || stepId.includes('shear') ? '0°' : '0%') : 'original'}
              </span>
            </div>

            {isSymmetricRange ? (
              renderSymmetricBottomTiles()
            ) : (
              <div className="flex flex-col items-center">
                <div className="w-40 h-40 rounded-md overflow-hidden border border-slate-300 bg-slate-900 shadow-xs relative">
                  <PipelineEffectPreviewTile
                    effectId={stepId}
                    sampleImage={sampleImage}
                    isBboxLevel={isBboxLevel}
                    params={params as Record<string, unknown>}
                  />
                </div>
                <span className="mt-1.5 text-xs font-mono text-slate-700">
                  augmented preview
                </span>
              </div>
            )}
          </div>

          {/* Right Controls Panel */}
          <div className="md:col-span-6 bg-[#F4F5F7] p-6 flex flex-col justify-between gap-6 border-t md:border-t-0 md:border-l border-slate-200">
            <div className="space-y-5">
              <div>
                <h3 className="text-sm font-bold text-slate-900">{catalogItem.label}</h3>
                <p className="text-xs text-slate-600 mt-1 leading-relaxed">
                  {catalogItem.description}
                </p>
              </div>

              {(stepId === 'brightness' || stepId === 'bbox-brightness') && (
                <div className="space-y-4">
                  <div>
                    <div className="flex items-center justify-between mb-2">
                      <span className="inline-block rounded bg-[#6927FF] text-white font-mono text-xs font-bold px-2.5 py-0.5">
                        {brightnessPct}%
                      </span>
                      <span className="rounded bg-slate-200 text-slate-700 font-mono text-xs px-2 py-0.5">
                        99%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={1}
                      max={99}
                      step={1}
                      value={brightnessPct}
                      onChange={(e) =>
                        setParams((p) => ({ ...p, brightnessPct: Number(e.target.value) }))
                      }
                      className="w-full accent-[#6927FF]"
                    />
                  </div>
                  <div className="space-y-2">
                    <label className="flex items-center gap-2.5 text-xs font-medium text-slate-800 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={brighten}
                        onChange={(e) => {
                          const next = e.target.checked;
                          if (!next && !darken) return;
                          setParams((p) => ({ ...p, brighten: next }));
                        }}
                        className="accent-[#6927FF] w-4 h-4"
                      />
                      <span>Brighten</span>
                    </label>
                    <label className="flex items-center gap-2.5 text-xs font-medium text-slate-800 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={darken}
                        onChange={(e) => {
                          const next = e.target.checked;
                          if (!next && !brighten) return;
                          setParams((p) => ({ ...p, darken: next }));
                        }}
                        className="accent-[#6927FF] w-4 h-4"
                      />
                      <span>Darken</span>
                    </label>
                  </div>
                </div>
              )}

              {(stepId === 'exposure' || stepId === 'bbox-exposure') && (
                <div className="space-y-4">
                  <div>
                    <div className="flex items-center justify-between mb-2">
                      <span className="inline-block rounded bg-[#6927FF] text-white font-mono text-xs font-bold px-2.5 py-0.5">
                        {exposurePct}%
                      </span>
                      <span className="rounded bg-slate-200 text-slate-700 font-mono text-xs px-2 py-0.5">
                        60%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={1}
                      max={60}
                      step={1}
                      value={exposurePct}
                      onChange={(e) =>
                        setParams((p) => ({ ...p, exposurePct: Number(e.target.value) }))
                      }
                      className="w-full accent-[#6927FF]"
                    />
                  </div>
                  <div className="space-y-2">
                    <label className="flex items-center gap-2.5 text-xs font-medium text-slate-800 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={brighten}
                        onChange={(e) => {
                          const next = e.target.checked;
                          if (!next && !darken) return;
                          setParams((p) => ({ ...p, brighten: next }));
                        }}
                        className="accent-[#6927FF] w-4 h-4"
                      />
                      <span>Brighten</span>
                    </label>
                    <label className="flex items-center gap-2.5 text-xs font-medium text-slate-800 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={darken}
                        onChange={(e) => {
                          const next = e.target.checked;
                          if (!next && !brighten) return;
                          setParams((p) => ({ ...p, darken: next }));
                        }}
                        className="accent-[#6927FF] w-4 h-4"
                      />
                      <span>Darken</span>
                    </label>
                  </div>
                </div>
              )}

              {(stepId === 'flip' || stepId === 'bbox-flip') && (
                <div className="space-y-2.5">
                  <label className="flex items-center gap-2.5 text-xs font-medium text-slate-800 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={horizontal}
                      onChange={(e) => {
                        const next = e.target.checked;
                        if (!next && !vertical) return;
                        setParams((p) => ({ ...p, horizontal: next }));
                      }}
                      className="accent-[#6927FF] w-4 h-4"
                    />
                    <span>Horizontal Mirror</span>
                  </label>
                  <label className="flex items-center gap-2.5 text-xs font-medium text-slate-800 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={vertical}
                      onChange={(e) => {
                        const next = e.target.checked;
                        if (!next && !horizontal) return;
                        setParams((p) => ({ ...p, vertical: next, flipVertical: next }));
                      }}
                      className="accent-[#6927FF] w-4 h-4"
                    />
                    <span>Vertical Mirror</span>
                  </label>
                </div>
              )}

              {(stepId === 'rotate90' || stepId === 'bbox-rotate90') && (
                <div className="space-y-2.5">
                  <label className="flex items-center gap-2.5 text-xs font-medium text-slate-800 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={clockwise}
                      onChange={(e) => {
                        const next = e.target.checked;
                        if (!next && !counterClockwise && !upsideDown) return;
                        setParams((p) => ({ ...p, clockwise: next }));
                      }}
                      className="accent-[#6927FF] w-4 h-4"
                    />
                    <span>Clockwise (90°)</span>
                  </label>
                  <label className="flex items-center gap-2.5 text-xs font-medium text-slate-800 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={counterClockwise}
                      onChange={(e) => {
                        const next = e.target.checked;
                        if (!next && !clockwise && !upsideDown) return;
                        setParams((p) => ({ ...p, counterClockwise: next }));
                      }}
                      className="accent-[#6927FF] w-4 h-4"
                    />
                    <span>Counter-Clockwise (270°)</span>
                  </label>
                  <label className="flex items-center gap-2.5 text-xs font-medium text-slate-800 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={upsideDown}
                      onChange={(e) => {
                        const next = e.target.checked;
                        if (!next && !clockwise && !counterClockwise) return;
                        setParams((p) => ({ ...p, upsideDown: next }));
                      }}
                      className="accent-[#6927FF] w-4 h-4"
                    />
                    <span>Upside-Down (180°)</span>
                  </label>
                </div>
              )}

              {(stepId === 'crop' || stepId === 'bbox-crop') && (
                <div className="space-y-4">
                  <div>
                    <div className="flex justify-between text-xs font-semibold text-slate-700 mb-1">
                      <span>Minimum Zoom</span>
                      <span className="font-mono text-[#6927FF]">{minZoomPct}%</span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={Math.max(0, maxZoomPct - 5)}
                      step={1}
                      value={minZoomPct}
                      onChange={(e) =>
                        setParams((p) => ({ ...p, minZoomPct: Number(e.target.value) }))
                      }
                      className="w-full accent-[#6927FF]"
                    />
                  </div>
                  <div>
                    <div className="flex justify-between text-xs font-semibold text-slate-700 mb-1">
                      <span>Maximum Zoom</span>
                      <span className="font-mono text-[#6927FF]">{maxZoomPct}%</span>
                    </div>
                    <input
                      type="range"
                      min={Math.max(5, minZoomPct + 5)}
                      max={50}
                      step={1}
                      value={maxZoomPct}
                      onChange={(e) =>
                        setParams((p) => ({ ...p, maxZoomPct: Number(e.target.value) }))
                      }
                      className="w-full accent-[#6927FF]"
                    />
                  </div>
                </div>
              )}

              {(stepId === 'rotation' || stepId === 'bbox-rotation') && (
                <div>
                  <div className="flex items-center justify-between mb-2">
                    <span className="inline-block rounded bg-[#6927FF] text-white font-mono text-xs font-bold px-2.5 py-0.5">
                      ±{rotationDeg}°
                    </span>
                    <span className="rounded bg-slate-200 text-slate-700 font-mono text-xs px-2 py-0.5">
                      45°
                    </span>
                  </div>
                  <input
                    type="range"
                    min={1}
                    max={45}
                    step={1}
                    value={rotationDeg}
                    onChange={(e) =>
                      setParams((p) => ({ ...p, rotationDeg: Number(e.target.value) }))
                    }
                    className="w-full accent-[#6927FF]"
                  />
                </div>
              )}

              {(stepId === 'shear' || stepId === 'bbox-shear') && (
                <div className="space-y-4">
                  <div>
                    <div className="flex justify-between text-xs font-semibold text-slate-700 mb-1">
                      <span>Horizontal Shear</span>
                      <span className="font-mono text-[#6927FF]">±{shearXDeg}°</span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={30}
                      step={1}
                      value={shearXDeg}
                      onChange={(e) =>
                        setParams((p) => ({ ...p, shearXDeg: Number(e.target.value) }))
                      }
                      className="w-full accent-[#6927FF]"
                    />
                  </div>
                  <div>
                    <div className="flex justify-between text-xs font-semibold text-slate-700 mb-1">
                      <span>Vertical Shear</span>
                      <span className="font-mono text-[#6927FF]">±{shearYDeg}°</span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={30}
                      step={1}
                      value={shearYDeg}
                      onChange={(e) =>
                        setParams((p) => ({ ...p, shearYDeg: Number(e.target.value) }))
                      }
                      className="w-full accent-[#6927FF]"
                    />
                  </div>
                </div>
              )}

              {stepId === 'grayscale' && (
                <div>
                  <div className="flex items-center justify-between mb-2">
                    <span className="inline-block rounded bg-[#6927FF] text-white font-mono text-xs font-bold px-2.5 py-0.5">
                      {grayscalePct}%
                    </span>
                    <span className="rounded bg-slate-200 text-slate-700 font-mono text-xs px-2 py-0.5">
                      100%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={5}
                    max={100}
                    step={5}
                    value={grayscalePct}
                    onChange={(e) =>
                      setParams((p) => ({ ...p, grayscalePct: Number(e.target.value) }))
                    }
                    className="w-full accent-[#6927FF]"
                  />
                </div>
              )}

              {stepId === 'hue' && (
                <div>
                  <div className="flex items-center justify-between mb-2">
                    <span className="inline-block rounded bg-[#6927FF] text-white font-mono text-xs font-bold px-2.5 py-0.5">
                      ±{hueDeg}°
                    </span>
                    <span className="rounded bg-slate-200 text-slate-700 font-mono text-xs px-2 py-0.5">
                      45°
                    </span>
                  </div>
                  <input
                    type="range"
                    min={1}
                    max={45}
                    step={1}
                    value={hueDeg}
                    onChange={(e) =>
                      setParams((p) => ({ ...p, hueDeg: Number(e.target.value) }))
                    }
                    className="w-full accent-[#6927FF]"
                  />
                </div>
              )}

              {stepId === 'saturation' && (
                <div>
                  <div className="flex items-center justify-between mb-2">
                    <span className="inline-block rounded bg-[#6927FF] text-white font-mono text-xs font-bold px-2.5 py-0.5">
                      ±{saturationPct}%
                    </span>
                    <span className="rounded bg-slate-200 text-slate-700 font-mono text-xs px-2 py-0.5">
                      80%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={5}
                    max={80}
                    step={5}
                    value={saturationPct}
                    onChange={(e) =>
                      setParams((p) => ({ ...p, saturationPct: Number(e.target.value) }))
                    }
                    className="w-full accent-[#6927FF]"
                  />
                </div>
              )}

              {(stepId === 'blur' || stepId === 'bbox-blur') && (
                <div>
                  <div className="flex items-center justify-between mb-2">
                    <span className="inline-block rounded bg-[#6927FF] text-white font-mono text-xs font-bold px-2.5 py-0.5">
                      {blurPx.toFixed(1)} px
                    </span>
                    <span className="rounded bg-slate-200 text-slate-700 font-mono text-xs px-2 py-0.5">
                      10.0 px
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.5}
                    max={10}
                    step={0.5}
                    value={blurPx}
                    onChange={(e) =>
                      setParams((p) => ({ ...p, blurPx: Number(e.target.value) }))
                    }
                    className="w-full accent-[#6927FF]"
                  />
                </div>
              )}

              {(stepId === 'noise' || stepId === 'bbox-noise') && (
                <div>
                  <div className="flex items-center justify-between mb-2">
                    <span className="inline-block rounded bg-[#6927FF] text-white font-mono text-xs font-bold px-2.5 py-0.5">
                      {noisePct.toFixed(1)}%
                    </span>
                    <span className="rounded bg-slate-200 text-slate-700 font-mono text-xs px-2 py-0.5">
                      10.0%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.1}
                    max={10}
                    step={0.1}
                    value={noisePct}
                    onChange={(e) => {
                      const val = Number(e.target.value);
                      setParams((p) => ({
                        ...p,
                        noisePct: val,
                        noiseLevel: Math.max(1, Math.min(5, Math.round(val * 2))),
                      }));
                    }}
                    className="w-full accent-[#6927FF]"
                  />
                </div>
              )}

              {stepId === 'cutout' && (
                <div className="space-y-4">
                  <div>
                    <div className="flex justify-between text-xs font-semibold text-slate-700 mb-1">
                      <span>Count</span>
                      <span className="font-mono text-[#6927FF]">{cutoutCount} boxes</span>
                    </div>
                    <input
                      type="range"
                      min={1}
                      max={10}
                      step={1}
                      value={cutoutCount}
                      onChange={(e) =>
                        setParams((p) => ({ ...p, cutoutCount: Number(e.target.value) }))
                      }
                      className="w-full accent-[#6927FF]"
                    />
                  </div>
                  <div>
                    <div className="flex justify-between text-xs font-semibold text-slate-700 mb-1">
                      <span>Percent Size</span>
                      <span className="font-mono text-[#6927FF]">{cutoutSizePct}%</span>
                    </div>
                    <input
                      type="range"
                      min={2}
                      max={35}
                      step={1}
                      value={cutoutSizePct}
                      onChange={(e) =>
                        setParams((p) => ({ ...p, cutoutSizePct: Number(e.target.value) }))
                      }
                      className="w-full accent-[#6927FF]"
                    />
                  </div>
                </div>
              )}

              {stepId === 'mosaic' && (
                <div>
                  <div className="flex items-center justify-between mb-2">
                    <span className="inline-block rounded bg-[#6927FF] text-white font-mono text-xs font-bold px-2.5 py-0.5">
                      {mosaicProb}%
                    </span>
                    <span className="rounded bg-slate-200 text-slate-700 font-mono text-xs px-2 py-0.5">
                      100%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={10}
                    max={100}
                    step={10}
                    value={mosaicProb}
                    onChange={(e) =>
                      setParams((p) => ({ ...p, mosaicProb: Number(e.target.value) }))
                    }
                    className="w-full accent-[#6927FF]"
                  />
                </div>
              )}

              <div className="rounded-lg bg-sky-100/70 border border-sky-200/80 p-3.5 text-xs text-slate-700 leading-relaxed">
                <div className="font-semibold text-slate-900 mb-0.5">Best Practice</div>
                {catalogItem.guidance}
              </div>
            </div>

            <div className="text-[11px] text-slate-500">
              Applied only to the training split; validation and test images remain unaugmented.
            </div>
          </div>
        </div>

        <div className="px-6 py-3.5 border-t border-slate-200 bg-white flex items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onGoBack}
              className="px-4 py-2 rounded-lg border border-slate-300 bg-white hover:bg-slate-50 text-xs font-semibold text-slate-700 cursor-pointer"
            >
              {cameFromCatalog ? 'Go Back' : 'Cancel'}
            </button>
            {isExisting && onRemove && (
              <button
                type="button"
                onClick={onRemove}
                className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg border border-red-200 bg-red-50 hover:bg-red-100 text-xs font-semibold text-red-700 cursor-pointer"
              >
                <Trash2 className="w-3.5 h-3.5" />
                <span>Remove</span>
              </button>
            )}
          </div>

          <button
            type="button"
            onClick={handleSave}
            className="px-5 py-2 rounded-lg bg-[#6927FF] hover:bg-[#571CE0] text-xs font-semibold text-white cursor-pointer"
          >
            Apply
          </button>
        </div>
      </div>
    </div>
  );
}
