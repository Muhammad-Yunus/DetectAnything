import { useRef, useState, type DragEvent } from 'react';
import {
  UploadCloud,
  CheckCircle2,
  Loader2,
  Trash2,
  ArrowRight,
  HardDrive,
} from 'lucide-react';
import { apiFetch, uploadImageChunked } from '../lib/api';
import type { Project, DatasetImage, StorageSummary } from '../types';
import { AuthImage } from './AuthImage';

interface UploadViewProps {
  project: Project;
  images: DatasetImage[];
  storage: StorageSummary | null;
  onRefresh: () => Promise<void>;
  onProceedToAnnotate: () => void;
}

interface UploadQueueItem {
  id: string;
  filename: string;
  sizeBytes: number;
  uploadedChunks: number;
  totalChunks: number;
  status: 'pending' | 'uploading' | 'done' | 'error';
  error?: string;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function UploadView({
  project,
  images,
  storage,
  onRefresh,
  onProceedToAnnotate,
}: UploadViewProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [queue, setQueue] = useState<UploadQueueItem[]>([]);
  const [uploading, setUploading] = useState(false);
  const [batchName, setBatchName] = useState('');
  const [deletingId, setDeletingId] = useState<string | null>(null);

  async function processFiles(fileList: FileList | null) {
    if (!fileList || fileList.length === 0) return;
    const files = Array.from(fileList).filter((f) =>
      f.type.startsWith('image/')
    );
    if (files.length === 0) return;

    const initialQueue: UploadQueueItem[] = files.map((f) => ({
      id: `${f.name}-${f.size}-${Math.random()}`,
      filename: f.name,
      sizeBytes: f.size,
      uploadedChunks: 0,
      totalChunks: Math.max(1, Math.ceil(f.size / (256 * 1024))),
      status: 'pending',
    }));

    setQueue(initialQueue);
    setUploading(true);

    let sharedBatchId: string | undefined;

    for (let i = 0; i < files.length; i++) {
      const file = files[i];
      const qId = initialQueue[i].id;

      setQueue((prev) =>
        prev.map((item) =>
          item.id === qId ? { ...item, status: 'uploading' } : item
        )
      );

      try {
        const res = await uploadImageChunked({
          projectId: project.id,
          file,
          batchId: sharedBatchId,
          batchName: batchName.trim() || undefined,
          onChunkProgress: (uploadedChunks, totalChunks) => {
            setQueue((prev) =>
              prev.map((item) =>
                item.id === qId
                  ? { ...item, uploadedChunks, totalChunks }
                  : item
              )
            );
          },
        });
        sharedBatchId = res.batchId;

        setQueue((prev) =>
          prev.map((item) =>
            item.id === qId
              ? { ...item, status: 'done', uploadedChunks: item.totalChunks }
              : item
          )
        );
      } catch (err) {
        setQueue((prev) =>
          prev.map((item) =>
            item.id === qId
              ? {
                  ...item,
                  status: 'error',
                  error: err instanceof Error ? err.message : 'Upload error',
                }
              : item
          )
        );
      }
    }

    await onRefresh();
    setUploading(false);
  }

  function handleDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    setDragging(false);
    void processFiles(e.dataTransfer.files);
  }

  async function handleDeleteImage(imageId: string) {
    setDeletingId(imageId);
    try {
      await apiFetch(`/api/images/${imageId}`, { method: 'DELETE' });
      await onRefresh();
    } finally {
      setDeletingId(null);
    }
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl font-bold text-slate-900">
            Upload Data
          </h1>
          <p className="text-sm text-slate-500 mt-1">
            Each image is chunked (256 KB/chunk), verified, and persisted into{' '}
            <span className="font-mono text-xs text-slate-700">
              {storage?.bucket || 'detectanything'} ({storage?.mode === 'rustfs' ? 'RustFS S3' : 'RustFS Local Bucket'})
            </span>
          </p>
        </div>

        {images.length > 0 && (
          <button
            type="button"
            onClick={onProceedToAnnotate}
            className="inline-flex items-center gap-2 rounded-lg bg-[#6927FF] hover:bg-[#571CE0] text-white text-sm font-semibold px-4 py-2.5 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <span>Proceed to Annotate ({images.length})</span>
            <ArrowRight className="w-4 h-4" />
          </button>
        )}
      </div>

      {/* Batch Name + Dropzone */}
      <div className="rounded-xl border border-slate-200 bg-white p-6 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center gap-3">
          <div className="flex-1">
            <label className="block text-xs font-semibold text-slate-700 mb-1">
              Batch Name (optional)
            </label>
            <input
              type="text"
              value={batchName}
              onChange={(e) => setBatchName(e.target.value)}
              placeholder="e.g. Field Camera Batch 01"
              className="w-full rounded-lg border border-slate-300 px-3.5 py-2 text-sm focus:border-[#6927FF] focus:outline-none"
            />
          </div>
          <div className="flex items-center gap-2 text-xs text-slate-500 pt-4 sm:pt-5">
            <HardDrive className="w-4 h-4 text-slate-400" />
            <span>Auto-Split: 70% Train · 20% Valid · 10% Test</span>
          </div>
        </div>

        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
          className={`rounded-xl border-2 border-dashed p-10 text-center transition-colors ${
            dragging
              ? 'border-[#6927FF] bg-[#F5F3FF]'
              : 'border-slate-300 bg-slate-50/50 hover:border-[#6927FF]/60'
          }`}
        >
          <input
            ref={inputRef}
            type="file"
            multiple
            accept="image/*"
            onChange={(e) => void processFiles(e.target.files)}
            className="hidden"
          />
          <div className="w-12 h-12 rounded-xl bg-[#F5F3FF] text-[#6927FF] flex items-center justify-center mx-auto mb-3">
            <UploadCloud className="w-6 h-6" />
          </div>
          <p className="font-display text-base font-semibold text-slate-900">
            Drag and drop datasheet images here
          </p>
          <p className="text-xs text-slate-500 mt-1 mb-5">
            Supports JPG, PNG, WebP · Chunked per-image transfer directly to RustFS
          </p>
          <button
            type="button"
            onClick={() => inputRef.current?.click()}
            disabled={uploading}
            className="inline-flex items-center gap-2 rounded-lg bg-[#6927FF] hover:bg-[#571CE0] disabled:opacity-60 text-white text-sm font-semibold px-5 py-2.5 transition-colors cursor-pointer"
          >
            {uploading ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" />
                <span>Uploading Chunks...</span>
              </>
            ) : (
              <span>Select Image Files</span>
            )}
          </button>
        </div>

        {/* Per-Image Chunked Upload Progress List */}
        {queue.length > 0 && (
          <div className="pt-2 space-y-2">
            <div className="text-xs font-semibold text-slate-700">
              Chunked Transfer Queue ({queue.filter((q) => q.status === 'done').length}/{queue.length} complete)
            </div>
            <div className="divide-y divide-slate-100 rounded-lg border border-slate-200 max-h-56 overflow-y-auto">
              {queue.map((item) => {
                const pct = Math.round(
                  (item.uploadedChunks / Math.max(1, item.totalChunks)) * 100
                );
                return (
                  <div
                    key={item.id}
                    className="px-4 py-2.5 flex items-center justify-between gap-4 text-xs"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-medium text-slate-900 truncate">
                          {item.filename}
                        </span>
                        <span className="font-mono text-slate-500 tabular-nums shrink-0">
                          Chunk {item.uploadedChunks}/{item.totalChunks} · {formatBytes(item.sizeBytes)}
                        </span>
                      </div>
                      <div className="mt-1.5 h-1.5 w-full rounded-full bg-slate-100 overflow-hidden">
                        <div
                          className={`h-full transition-all duration-150 ${
                            item.status === 'error'
                              ? 'bg-red-500'
                              : item.status === 'done'
                              ? 'bg-[#0EA5A4]'
                              : 'bg-[#6927FF]'
                          }`}
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                      {item.error && (
                        <p className="text-red-600 mt-1">{item.error}</p>
                      )}
                    </div>

                    <div className="shrink-0">
                      {item.status === 'done' ? (
                        <CheckCircle2 className="w-4 h-4 text-[#0EA5A4]" />
                      ) : item.status === 'uploading' ? (
                        <Loader2 className="w-4 h-4 text-[#6927FF] animate-spin" />
                      ) : null}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>

      {/* Uploaded Images Grid */}
      <div className="rounded-xl border border-slate-200 bg-white p-6">
        <div className="flex items-center justify-between mb-4">
          <h2 className="font-display text-base font-bold text-slate-900">
            Uploaded Dataset Files ({images.length})
          </h2>
          <span className="text-xs text-slate-500 tabular-nums">
            {formatBytes(images.reduce((sum, i) => sum + i.sizeBytes, 0))} total
          </span>
        </div>

        {images.length === 0 ? (
          <p className="text-sm text-slate-500 py-8 text-center">
            No images uploaded to this project yet. Drop files above to start.
          </p>
        ) : (
          <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 gap-4">
            {images.map((img) => (
              <div
                key={img.id}
                className="group rounded-lg border border-slate-200 overflow-hidden bg-slate-50 flex flex-col"
              >
                <div className="aspect-[4/3] relative overflow-hidden bg-slate-100">
                  <AuthImage
                    imageId={img.id}
                    alt={img.filename}
                    variant="thumbnail"
                    className="w-full h-full object-cover"
                  />
                  <button
                    type="button"
                    onClick={() => handleDeleteImage(img.id)}
                    disabled={deletingId === img.id}
                    aria-label={`Delete ${img.filename}`}
                    className="absolute top-1.5 right-1.5 p-1 rounded-md bg-slate-900/70 text-white opacity-0 group-hover:opacity-100 hover:bg-red-600 transition-opacity cursor-pointer"
                  >
                    {deletingId === img.id ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    ) : (
                      <Trash2 className="w-3.5 h-3.5" />
                    )}
                  </button>
                </div>
                <div className="p-2 bg-white">
                  <p className="text-xs font-medium text-slate-800 truncate">
                    {img.filename}
                  </p>
                  <p className="text-[11px] text-slate-400 font-mono tabular-nums mt-0.5">
                    {img.width}×{img.height} · {img.split}
                  </p>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
