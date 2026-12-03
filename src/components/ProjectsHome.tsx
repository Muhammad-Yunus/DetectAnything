import { useState, type FormEvent } from 'react';
import {
  Plus,
  Search,
  Trash2,
  FolderOpen,
  ArrowRight,
  X,
  Loader2,
  Layers,
} from 'lucide-react';
import { apiFetch } from '../lib/api';
import type { Project, StorageSummary } from '../types';
import { AuthImage } from './AuthImage';

interface ProjectsHomeProps {
  projects: Project[];
  storage: StorageSummary | null;
  loading: boolean;
  onSelectProject: (projectId: string) => void;
  onRefresh: () => Promise<void>;
  externalOpenNewModal?: boolean;
  onCloseExternalModal?: () => void;
}

const YOLO_TARGETS = [
  'YOLOv11n',
  'YOLOv11s',
  'YOLOv11m',
  'YOLOv8n',
  'YOLOv8s',
  'YOLOv5s',
  'YOLO-NAS',
];

const BASE_MODELS = ['Grounding DINO + SAM', 'Grounding DINO', 'SAM 3'];

export function ProjectsHome({
  projects,
  storage,
  loading,
  onSelectProject,
  onRefresh,
  externalOpenNewModal,
  onCloseExternalModal,
}: ProjectsHomeProps) {
  const [search, setSearch] = useState('');
  const [showCreate, setShowCreate] = useState(false);

  const [name, setName] = useState('');
  const [taskType, setTaskType] = useState<'instance-segmentation' | 'object-detection'>(
    'instance-segmentation'
  );
  const [baseModel, setBaseModel] = useState('Grounding DINO + SAM');
  const [targetModel, setTargetModel] = useState('YOLOv11n');
  const [classRows, setClassRows] = useState([
    { name: '', prompt: '' },
  ]);
  const [creating, setCreating] = useState(false);
  const [createError, setCreateError] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const isModalOpen = showCreate || Boolean(externalOpenNewModal);

  function closeModal() {
    setShowCreate(false);
    onCloseExternalModal?.();
    setCreateError(null);
  }

  async function handleCreateProject(e: FormEvent) {
    e.preventDefault();
    setCreateError(null);
    const validClasses = classRows
      .filter((c) => c.name.trim().length > 0)
      .map((c) => ({
        name: c.name.trim(),
        prompt: (c.prompt || c.name).trim(),
      }));

    if (validClasses.length === 0) {
      setCreateError('Please enter at least one target object class.');
      return;
    }

    setCreating(true);
    try {
      const res = await apiFetch<{ project: Project }>('/api/projects', {
        method: 'POST',
        body: JSON.stringify({
          name: name.trim(),
          taskType,
          baseModel,
          targetModel,
          classes: validClasses,
        }),
      });
      await onRefresh();
      setName('');
      setClassRows([{ name: '', prompt: '' }]);
      closeModal();
      onSelectProject(res.project.id);
    } catch (err) {
      setCreateError(err instanceof Error ? err.message : 'Failed to create project');
    } finally {
      setCreating(false);
    }
  }

  async function handleDelete(id: string) {
    setDeletingId(id);
    try {
      await apiFetch(`/api/projects/${id}`, { method: 'DELETE' });
      await onRefresh();
    } finally {
      setDeletingId(null);
    }
  }

  const filtered = projects.filter((p) =>
    p.name.toLowerCase().includes(search.toLowerCase()) ||
    p.targetModel.toLowerCase().includes(search.toLowerCase())
  );

  return (
    <div className="flex-1 overflow-y-auto bg-[#F8FAFC] p-6 lg:p-10">
      <div className="max-w-6xl mx-auto">
        {/* Header Bar */}
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-6 border-b border-slate-200">
          <div>
            <h1 className="font-display text-2xl font-bold text-slate-900">
              Projects
            </h1>
            <p className="text-sm text-slate-500 mt-1">
              Autodistill SAM prompts into edge-ready YOLO models · Storage:{' '}
              <span className="font-mono text-xs text-slate-700">
                {storage?.mode === 'rustfs' ? `RustFS (${storage.bucket})` : `RustFS Local (${storage?.bucket || 'detectanything'})`}
              </span>
            </p>
          </div>

          <button
            type="button"
            onClick={() => setShowCreate(true)}
            className="inline-flex items-center justify-center gap-2 rounded-lg bg-[#6927FF] hover:bg-[#571CE0] text-white text-sm font-semibold px-4 py-2.5 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Plus className="w-4 h-4" />
            <span>New Project</span>
          </button>
        </div>

        {/* Search Toolbar */}
        <div className="flex items-center justify-between gap-4 my-6">
          <div className="relative flex-1 max-w-md">
            <Search className="w-4 h-4 text-slate-400 absolute left-3.5 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Filter projects by name or YOLO model..."
              className="w-full rounded-lg border border-slate-200 bg-white pl-10 pr-4 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-[#6927FF] focus:outline-none"
            />
          </div>
          <div className="text-xs text-slate-500 tabular-nums whitespace-nowrap">
            {filtered.length} {filtered.length === 1 ? 'project' : 'projects'}
          </div>
        </div>

        {/* Projects Grid */}
        {loading ? (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-5">
            {[1, 2, 3].map((i) => (
              <div
                key={i}
                className="h-56 rounded-xl border border-slate-200 bg-white animate-pulse"
              />
            ))}
          </div>
        ) : filtered.length === 0 ? (
          <div className="rounded-xl border border-slate-200 bg-white p-12 text-center">
            <div className="w-12 h-12 rounded-xl bg-[#F5F3FF] text-[#6927FF] flex items-center justify-center mx-auto mb-4">
              <Layers className="w-6 h-6" />
            </div>
            <h2 className="font-display text-lg font-semibold text-slate-900">
              {projects.length === 0 ? 'Create your first detection project' : 'No matching projects'}
            </h2>
            <p className="text-sm text-slate-500 max-w-md mx-auto mt-1.5 mb-6">
              Define what object you want to detect, pick your target YOLO architecture (YOLOv11, YOLOv8, YOLOv5), upload photos, and let SAM Autodistill label and train automatically.
            </p>
            <button
              type="button"
              onClick={() => setShowCreate(true)}
              className="inline-flex items-center gap-2 rounded-lg bg-[#6927FF] hover:bg-[#571CE0] text-white text-sm font-semibold px-4 py-2.5 transition-colors cursor-pointer"
            >
              <Plus className="w-4 h-4" />
              <span>Create New Project</span>
            </button>
          </div>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-5">
            {filtered.map((proj) => (
              <div
                key={proj.id}
                className="group rounded-xl border border-slate-200 bg-white overflow-hidden hover:border-[#6927FF]/60 transition-colors flex flex-col"
              >
                <button
                  type="button"
                  onClick={() => onSelectProject(proj.id)}
                  className="text-left flex-1 flex flex-col cursor-pointer"
                >
                  <div className="h-36 w-full bg-slate-100 border-b border-slate-200 overflow-hidden relative">
                    {proj.thumbnailImageId ? (
                      <AuthImage
                        imageId={proj.thumbnailImageId}
                        alt={proj.name}
                        className="w-full h-full object-cover group-hover:scale-[1.02] transition-transform duration-200"
                      />
                    ) : (
                      <div className="w-full h-full flex flex-col items-center justify-center text-slate-400 bg-slate-50">
                        <FolderOpen className="w-7 h-7 mb-1.5 text-slate-300" />
                        <span className="text-xs">No images uploaded yet</span>
                      </div>
                    )}
                  </div>

                  <div className="p-4 flex-1 flex flex-col justify-between">
                    <div>
                      <h3 className="font-display font-semibold text-base text-slate-900 truncate">
                        {proj.name}
                      </h3>
                      <p className="text-xs text-slate-500 mt-0.5 truncate">
                        {proj.taskType === 'instance-segmentation'
                          ? 'Instance Segmentation'
                          : 'Object Detection'}{' '}
                        · {proj.baseModel} → {proj.targetModel}
                      </p>
                    </div>

                    <div className="mt-4 pt-3 border-t border-slate-100 flex items-center justify-between text-xs text-slate-600 tabular-nums">
                      <span>
                        {proj.imageCount || 0} images · {proj.annotationCount || 0} labels
                      </span>
                      {proj.latestRun?.status === 'completed' ? (
                        <span className="font-mono font-semibold text-[#0EA5A4]">
                          {(proj.latestRun.map50 * 100).toFixed(1)}% mAP
                        </span>
                      ) : proj.latestRun ? (
                        <span className="font-mono text-[#6927FF]">
                          {proj.latestRun.status}
                        </span>
                      ) : (
                        <span className="text-slate-400">Untrained</span>
                      )}
                    </div>
                  </div>
                </button>

                <div className="px-4 py-2.5 bg-slate-50/70 border-t border-slate-100 flex items-center justify-between">
                  <button
                    type="button"
                    onClick={() => onSelectProject(proj.id)}
                    className="text-xs font-semibold text-[#6927FF] hover:text-[#571CE0] inline-flex items-center gap-1 cursor-pointer"
                  >
                    <span>Open Workspace</span>
                    <ArrowRight className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => handleDelete(proj.id)}
                    disabled={deletingId === proj.id}
                    aria-label={`Delete ${proj.name}`}
                    className="p-1.5 text-slate-400 hover:text-red-600 rounded-md hover:bg-red-50 transition-colors cursor-pointer"
                  >
                    {deletingId === proj.id ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    ) : (
                      <Trash2 className="w-3.5 h-3.5" />
                    )}
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Create Project Modal */}
      {isModalOpen && (
        <div className="fixed inset-0 z-50 bg-slate-900/50 backdrop-blur-[1px] flex items-center justify-center p-4">
          <div className="w-full max-w-xl bg-white rounded-xl border border-slate-200 overflow-hidden shadow-xl max-h-[92vh] flex flex-col">
            <div className="px-6 py-4 border-b border-slate-200 flex items-center justify-between">
              <div>
                <h2 className="font-display text-lg font-bold text-slate-900">
                  Create New Autodistill Project
                </h2>
                <p className="text-xs text-slate-500">
                  Set your detection prompt and target YOLO version
                </p>
              </div>
              <button
                type="button"
                onClick={closeModal}
                aria-label="Close modal"
                className="p-1.5 text-slate-400 hover:text-slate-700 rounded-lg hover:bg-slate-100 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <form
              onSubmit={handleCreateProject}
              className="p-6 space-y-5 overflow-y-auto"
            >
              {createError && (
                <div className="rounded-lg border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs text-red-700">
                  {createError}
                </div>
              )}

              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                  Project Name
                </label>
                <input
                  type="text"
                  required
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  placeholder="e.g. Deteksi Batang Pohon"
                  className="w-full rounded-lg border border-slate-300 px-3.5 py-2 text-sm focus:border-[#6927FF] focus:outline-none"
                />
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                <div>
                  <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                    Task Type
                  </label>
                  <select
                    value={taskType}
                    onChange={(e) => {
                      const nextTask = e.target.value as
                        | 'instance-segmentation'
                        | 'object-detection';
                      setTaskType(nextTask);
                      if (nextTask === 'object-detection') {
                        setBaseModel('Grounding DINO');
                      } else if (baseModel === 'Grounding DINO') {
                        setBaseModel('Grounding DINO + SAM');
                      }
                    }}
                    className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm bg-white focus:border-[#6927FF] focus:outline-none"
                  >
                    <option value="instance-segmentation">Instance Segmentation (SAM Masks)</option>
                    <option value="object-detection">Object Detection (Bounding Boxes)</option>
                  </select>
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
                    {YOLO_TARGETS.map((m) => (
                      <option key={m} value={m}>
                        {m}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div>
                <label className="block text-xs font-semibold text-slate-700 mb-1.5">
                  Base Autodistill Teacher Model
                </label>
                <div className="grid grid-cols-3 gap-2">
                  {BASE_MODELS.map((bm) => (
                    <button
                      key={bm}
                      type="button"
                      onClick={() => setBaseModel(bm)}
                      className={`py-2 px-3 rounded-lg border text-xs font-medium transition-colors cursor-pointer ${
                        baseModel === bm
                          ? 'border-[#6927FF] bg-[#F5F3FF] text-[#5B21B6]'
                          : 'border-slate-200 text-slate-600 hover:border-slate-300'
                      }`}
                    >
                      {bm}
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <div className="flex items-center justify-between mb-1.5">
                  <label className="text-xs font-semibold text-slate-700">
                    Object Classes & SAM Autodistill Prompts
                  </label>
                  <button
                    type="button"
                    onClick={() =>
                      setClassRows((prev) => [...prev, { name: '', prompt: '' }])
                    }
                    className="text-xs font-semibold text-[#6927FF] hover:text-[#571CE0] cursor-pointer"
                  >
                    + Add Class
                  </button>
                </div>
                <p className="text-[11px] text-slate-500 mb-2.5">
                  Enter the label name and an optional visual prompt for SAM (e.g. class: <span className="font-mono">pohon tumbang</span>, prompt: <span className="font-mono">a tree trunk cross-section</span>).
                </p>

                <div className="space-y-2.5">
                  {classRows.map((row, idx) => (
                    <div key={idx} className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                      <input
                        type="text"
                        required={idx === 0}
                        value={row.name}
                        onChange={(e) => {
                          const next = [...classRows];
                          next[idx].name = e.target.value;
                          setClassRows(next);
                        }}
                        placeholder="Class name (e.g. cup)"
                        className="rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-[#6927FF] focus:outline-none"
                      />
                      <div className="flex items-center gap-1.5">
                        <input
                          type="text"
                          value={row.prompt}
                          onChange={(e) => {
                            const next = [...classRows];
                            next[idx].prompt = e.target.value;
                            setClassRows(next);
                          }}
                          placeholder="Visual prompt for SAM"
                          className="flex-1 rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-[#6927FF] focus:outline-none"
                        />
                        {classRows.length > 1 && (
                          <button
                            type="button"
                            onClick={() =>
                              setClassRows((prev) => prev.filter((_, i) => i !== idx))
                            }
                            aria-label="Remove class"
                            className="p-2 text-slate-400 hover:text-red-600 cursor-pointer"
                          >
                            <X className="w-4 h-4" />
                          </button>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              <div className="pt-3 border-t border-slate-200 flex items-center justify-end gap-2.5">
                <button
                  type="button"
                  onClick={closeModal}
                  className="rounded-lg border border-slate-200 px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 cursor-pointer"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={creating}
                  className="inline-flex items-center gap-2 rounded-lg bg-[#6927FF] hover:bg-[#571CE0] disabled:opacity-60 text-white text-sm font-semibold px-5 py-2 cursor-pointer"
                >
                  {creating && <Loader2 className="w-4 h-4 animate-spin" />}
                  <span>Create Project</span>
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
