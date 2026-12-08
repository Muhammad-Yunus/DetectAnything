import { useState } from 'react';
import {
  UploadCloud,
  Sparkles,
  Cpu,
  BarChart3,
  ArrowRight,
  Check,
  Loader2,
  Plus,
  Trash2,
} from 'lucide-react';
import { apiFetch } from '../lib/api';
import type {
  Project,
  DatasetImage,
  Annotation,
  TrainingRun,
  StorageSummary,
  ProjectClassDef,
} from '../types';
import { AutodistillFlowDiagram } from './BrandMark';

interface ProjectOverviewProps {
  project: Project;
  images: DatasetImage[];
  annotations: Annotation[];
  latestRun: TrainingRun | null;
  storage: StorageSummary | null;
  onNavigateTab: (tab: string) => void;
  onRefresh: () => Promise<void>;
}

const YOLO_OPTIONS = [
  'YOLOv11n',
  'YOLOv11s',
  'YOLOv11m',
  'YOLOv8n',
  'YOLOv8s',
  'YOLOv5s',
  'YOLO-NAS',
];

export function ProjectOverview({
  project,
  images,
  annotations,
  latestRun,
  storage,
  onNavigateTab,
  onRefresh,
}: ProjectOverviewProps) {
  const [targetModel, setTargetModel] = useState(project.targetModel);
  const [baseModel, setBaseModel] = useState(project.baseModel);
  const [classes, setClasses] = useState<ProjectClassDef[]>(project.classes);
  const [saving, setSaving] = useState(false);
  const [savedNotice, setSavedNotice] = useState(false);

  const annotatedImages = images.filter((i) => i.status !== 'unannotated').length;
  const approvedImages = images.filter((i) => i.status === 'approved').length;

  async function handleSaveConfig() {
    setSaving(true);
    setSavedNotice(false);
    try {
      await apiFetch(`/api/projects/${project.id}`, {
        method: 'PATCH',
        body: JSON.stringify({
          baseModel,
          targetModel,
          classes,
        }),
      });
      await onRefresh();
      setSavedNotice(true);
      setTimeout(() => setSavedNotice(false), 2500);
    } finally {
      setSaving(false);
    }
  }

  const steps = [
    {
      num: '01',
      title: 'Upload Datasheet',
      desc: `${images.length} images chunked & stored in ${storage?.mode === 'rustfs' ? 'RustFS' : 'RustFS Local'}`,
      done: images.length > 0,
      action: 'Upload Images',
      tab: 'upload',
      icon: UploadCloud,
    },
    {
      num: '02',
      title:
        project.taskType === 'object-detection'
          ? 'Grounding DINO & Edit'
          : 'SAM Autodistill & Edit',
      desc: `${annotatedImages}/${images.length} labeled · ${annotations.length} annotations`,
      done: annotatedImages > 0,
      action: 'Open Annotate',
      tab: 'annotate',
      icon: Sparkles,
    },
    {
      num: '03',
      title: 'Smart Preprocess & Train',
      desc: `Auto-orient, 640×640, smart augment → ${project.targetModel}`,
      done: Boolean(latestRun),
      action: 'Train YOLO',
      tab: 'versions',
      icon: Cpu,
    },
    {
      num: '04',
      title: 'Report & Export',
      desc:
        latestRun?.status === 'completed'
          ? `${(latestRun.map50 * 100).toFixed(1)}% mAP@50 ready to export`
          : 'View mAP/Loss curves & export weights',
      done: latestRun?.status === 'completed',
      action: latestRun ? 'View Report' : 'Export ZIP',
      tab: latestRun ? 'report' : 'export',
      icon: BarChart3,
    },
  ];

  return (
    <div className="space-y-6">
      {/* Page Title */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl font-bold text-slate-900">
            {project.name}
          </h1>
          <p className="text-sm text-slate-500 mt-1">
            {project.taskType === 'instance-segmentation'
              ? 'Instance Segmentation'
              : 'Object Detection'}{' '}
            · {project.baseModel} → {project.targetModel} · {approvedImages} approved images
          </p>
        </div>

        <button
          type="button"
          onClick={() =>
            onNavigateTab(
              images.length === 0
                ? 'upload'
                : annotatedImages === 0
                ? 'annotate'
                : 'versions'
            )
          }
          className="inline-flex items-center gap-2 rounded-lg bg-[#6927FF] hover:bg-[#571CE0] text-white text-sm font-semibold px-4 py-2.5 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
        >
          <span>
            {images.length === 0
              ? 'Upload First Images'
              : annotatedImages === 0
              ? project.taskType === 'object-detection'
                ? 'Run Grounding DINO'
                : 'Run SAM Autodistill'
              : 'Train Target YOLO'}
          </span>
          <ArrowRight className="w-4 h-4" />
        </button>
      </div>

      {/* 4-Step Straightforward Pipeline Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        {steps.map((s) => {
          const Icon = s.icon;
          return (
            <div
              key={s.num}
              className="rounded-xl border border-slate-200 bg-white p-4 flex flex-col justify-between"
            >
              <div>
                <div className="flex items-center justify-between mb-3">
                  <span className="font-mono text-xs font-semibold text-slate-400">
                    {s.num}
                  </span>
                  {s.done ? (
                    <span className="inline-flex items-center gap-1 text-xs font-medium text-[#0EA5A4]">
                      <Check className="w-3.5 h-3.5" />
                      Ready
                    </span>
                  ) : (
                    <Icon className="w-4 h-4 text-slate-400" />
                  )}
                </div>
                <h2 className="font-display text-sm font-bold text-slate-900">
                  {s.title}
                </h2>
                <p className="text-xs text-slate-500 mt-1 leading-relaxed">
                  {s.desc}
                </p>
              </div>
              <button
                type="button"
                onClick={() => onNavigateTab(s.tab)}
                className="mt-4 pt-3 border-t border-slate-100 text-xs font-semibold text-[#6927FF] hover:text-[#571CE0] inline-flex items-center gap-1 cursor-pointer"
              >
                <span>{s.action}</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
            </div>
          );
        })}
      </div>

      {/* Autodistill Base -> Target Flow Diagram */}
      <AutodistillFlowDiagram
        baseModel={baseModel}
        targetModel={targetModel}
        taskType={project.taskType}
      />

      {/* Quick Prompt & Model Target Configuration */}
      <div className="rounded-xl border border-slate-200 bg-white p-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-4 border-b border-slate-100">
          <div>
            <h2 className="font-display text-base font-bold text-slate-900">
              Detection Prompt & Target Model Settings
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Adjust your SAM visual prompts or switch your target YOLO version at any time.
            </p>
          </div>
          <button
            type="button"
            onClick={handleSaveConfig}
            disabled={saving}
            className="inline-flex items-center gap-2 rounded-lg bg-[#6927FF] hover:bg-[#571CE0] disabled:opacity-60 text-white text-xs font-semibold px-4 py-2 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            {saving ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : savedNotice ? (
              <Check className="w-3.5 h-3.5" />
            ) : null}
            <span>{savedNotice ? 'Saved' : 'Save Settings'}</span>
          </button>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mt-4">
          <div>
            <label className="block text-xs font-semibold text-slate-700 mb-1.5">
              Base Foundation Model (Teacher)
            </label>
            <select
              value={baseModel}
              onChange={(e) => setBaseModel(e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm bg-white focus:border-[#6927FF] focus:outline-none"
            >
              <option value="Grounding DINO + SAM">Grounding DINO + SAM 2.1 / SlimSAM (GPU or ONNX)</option>
              <option value="Grounding DINO">Grounding DINO (Fast Boxes Only)</option>
              <option value="SAM 3">SAM 3 (Promptable Concept Segmentation · GPU / External)</option>
              <option value="SAM 2">SAM 2.1 / SlimSAM (GPU or ONNX)</option>
            </select>
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-700 mb-1.5">
              Target YOLO Architecture (Student)
            </label>
            <select
              value={targetModel}
              onChange={(e) => setTargetModel(e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm bg-white focus:border-[#6927FF] focus:outline-none"
            >
              {YOLO_OPTIONS.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="mt-5">
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-semibold text-slate-700">
              Classes & Autodistill Prompts
            </span>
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
              className="inline-flex items-center gap-1 text-xs font-semibold text-[#6927FF] hover:text-[#571CE0] cursor-pointer"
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
                    className="w-3 h-3 rounded-full shrink-0 border border-slate-300"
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
                    placeholder="Class name"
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
                    placeholder="Visual prompt for SAM (e.g. a tree trunk cross-section)"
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
                      aria-label="Remove class"
                      className="p-1.5 text-slate-400 hover:text-red-600 cursor-pointer"
                    >
                      <Trash2 className="w-4 h-4" />
                    </button>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
