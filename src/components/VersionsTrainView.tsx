import { useEffect, useState } from 'react';
import {
  CheckCircle2,
  Play,
  Loader2,
  Sliders,
  Sparkles,
  Download,
} from 'lucide-react';
import { apiFetch } from '../lib/api';
import type {
  Project,
  DatasetImage,
  DatasetVersion,
  TrainingRun,
  SmartPlan,
  VisionEngineStatus,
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
  const [epochs, setEpochs] = useState(50);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [visionStatus, setVisionStatus] = useState<VisionEngineStatus | null>(null);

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
  const trainCount = usable.filter((i) => i.split === 'train').length;
  const validCount = usable.filter((i) => i.split === 'valid').length;
  const testCount = usable.filter((i) => i.split === 'test').length;

  const multiplier = smartPlan?.multiplier || 3;
  const expectedTotal = trainCount * multiplier + validCount + testCount;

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
          epochs,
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

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl font-bold text-slate-900">
            Versions & Smart Training
          </h1>
          <p className="text-sm text-slate-500 mt-1">
            Automated preprocessing and smart augmentation run automatically before training {targetModel}.
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Versions List matching Screenshot 20-32-53-644 */}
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
                      <span className="text-[11px] font-mono text-slate-400">
                        {ver.totalAugmentedImages} imgs
                      </span>
                    </div>
                    <div className="text-xs text-slate-600 truncate">
                      {ver.name}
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

        {/* Right Automated Pipeline Steps matching Screenshot 20-32-53-644 & 20-33-00-530 */}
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

          {/* Step 2: Automated Smart Preprocessing */}
          <div className="rounded-xl border border-slate-200 bg-white p-5">
            <div className="flex items-start gap-4">
              <div className="w-7 h-7 rounded-full border-2 border-[#6927FF] text-[#6927FF] font-mono text-xs font-bold flex items-center justify-center shrink-0">
                2
              </div>
              <div className="flex-1">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <h2 className="font-display text-sm font-bold text-slate-900">
                      Automated Preprocessing
                    </h2>
                    <p className="text-xs text-slate-500 mt-0.5">
                      Applied automatically via Sharp before tensor generation — zero manual configuration needed
                    </p>
                  </div>
                  <span className="inline-flex items-center gap-1 text-xs font-semibold text-[#0EA5A4]">
                    <Sliders className="w-3.5 h-3.5" />
                    Auto-Applied
                  </span>
                </div>

                <div className="mt-4 divide-y divide-slate-100 rounded-lg border border-slate-200">
                  {(smartPlan?.preprocessing || []).map((step) => (
                    <div
                      key={step.step}
                      className="px-4 py-3 flex items-center justify-between gap-4"
                    >
                      <div>
                        <div className="text-xs font-semibold text-slate-900">
                          {step.step}
                        </div>
                        <div className="text-xs text-slate-500 mt-0.5">
                          {step.detail}
                        </div>
                      </div>
                      <span className="text-[11px] font-mono text-[#6927FF] shrink-0">
                        Active
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>

          {/* Step 3: Smart Auto-Augmentation */}
          <div className="rounded-xl border border-slate-200 bg-white p-5">
            <div className="flex items-start gap-4">
              <div className="w-7 h-7 rounded-full border-2 border-[#6927FF] text-[#6927FF] font-mono text-xs font-bold flex items-center justify-center shrink-0">
                3
              </div>
              <div className="flex-1">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <h2 className="font-display text-sm font-bold text-slate-900">
                      Smart Auto-Augmentation ({multiplier}x Expansion)
                    </h2>
                    <p className="text-xs text-slate-500 mt-0.5">
                      Selected automatically based on your dataset size ({usable.length} images) and {project.taskType} task
                    </p>
                  </div>
                  <span className="inline-flex items-center gap-1 text-xs font-semibold text-[#6927FF]">
                    <Sparkles className="w-3.5 h-3.5" />
                    Smart Tuned
                  </span>
                </div>

                <div className="mt-4 divide-y divide-slate-100 rounded-lg border border-slate-200">
                  {(smartPlan?.augmentation || []).map((aug) => (
                    <div
                      key={aug.step}
                      className="px-4 py-3 flex flex-col sm:flex-row sm:items-center justify-between gap-2"
                    >
                      <div>
                        <div className="text-xs font-semibold text-slate-900">
                          {aug.step} ·{' '}
                          <span className="font-normal text-slate-600">
                            {aug.detail}
                          </span>
                        </div>
                        <div className="text-[11px] text-slate-500 mt-0.5">
                          {aug.reason}
                        </div>
                      </div>
                      <span className="text-[11px] font-mono text-[#0EA5A4] shrink-0">
                        Auto-Enabled
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>

          {/* Step 4: Target YOLO Architecture & Run */}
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
                  <p className="text-xs text-slate-500 mt-0.5">
                    Creates version snapshot ({expectedTotal} augmented images in RustFS) and trains your YOLO model.
                  </p>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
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

                  <div>
                    <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                      Training Epochs ({epochs})
                    </label>
                    <input
                      type="range"
                      min={20}
                      max={150}
                      step={10}
                      value={epochs}
                      onChange={(e) => setEpochs(Number(e.target.value))}
                      className="w-full accent-[#6927FF] mt-2"
                    />
                  </div>
                </div>

                <div className="pt-2 flex items-center justify-between flex-wrap gap-3">
                  <div className="text-xs text-slate-500 tabular-nums space-y-0.5">
                    <div>
                      Output: <span className="font-mono text-slate-800">{expectedTotal} images</span> ·{' '}
                      <span className="font-mono text-slate-800">{epochs} epochs</span>
                    </div>
                    <div className="text-[11px] font-mono text-slate-500">
                      {visionStatus?.yoloTrainReady
                        ? `Runtime: Ultralytics CUDA/GPU (${visionStatus.gpuName || visionStatus.device.toUpperCase()}) → best.pt`
                        : 'Runtime: Node CPU preview mode (install requirements-gpu.txt on CUDA server/PC/Colab for .pt weights)'}
                    </div>
                  </div>

                  <button
                    type="button"
                    onClick={handleStartTrain}
                    disabled={starting || usable.length === 0}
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
                        <span>Generate & Train {targetModel}</span>
                      </>
                    )}
                  </button>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
