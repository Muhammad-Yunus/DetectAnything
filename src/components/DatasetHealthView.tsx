import { useEffect, useState } from 'react';
import { RefreshCw, Loader2 } from 'lucide-react';
import { apiFetch } from '../lib/api';
import type { Project, DatasetImage, Annotation, HealthMetrics } from '../types';
import { AuthImage } from './AuthImage';

interface DatasetHealthViewProps {
  project: Project;
  images: DatasetImage[];
  annotations: Annotation[];
  onOpenEditor: (imageId: string) => void;
}

export function DatasetHealthView({
  project,
  images,
  annotations,
  onOpenEditor,
}: DatasetHealthViewProps) {
  const [health, setHealth] = useState<HealthMetrics | null>(null);
  const [loading, setLoading] = useState(true);
  const [splitFilter, setSplitFilter] = useState<'all' | 'train' | 'valid' | 'test'>('all');

  async function loadHealth() {
    setLoading(true);
    try {
      const data = await apiFetch<HealthMetrics>(
        `/api/projects/${project.id}/health`
      );
      setHealth(data);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void loadHealth();
  }, [project.id, images.length, annotations.length]);

  const maxClassCount = Math.max(
    1,
    ...(health?.classBalance.map((c) => c.count) || [1])
  );
  const maxSizeCount = Math.max(
    1,
    health?.sizeDistribution.small || 0,
    health?.sizeDistribution.medium || 0,
    health?.sizeDistribution.large || 0,
    health?.sizeDistribution.jumbo || 0
  );

  const filteredImages =
    splitFilter === 'all'
      ? images
      : images.filter((i) => i.split === splitFilter);

  return (
    <div className="space-y-6">
      {/* Header matching IMG_5a8eb5a0 */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl font-bold text-slate-900">
            {project.name} · Dataset Health Check
          </h1>
          <p className="text-sm text-slate-500 mt-1 flex items-center gap-2">
            <span>Real-time statistics computed from PostgreSQL & RustFS</span>
            <button
              type="button"
              onClick={loadHealth}
              className="inline-flex items-center gap-1 text-xs font-semibold text-[#6927FF] hover:text-[#571CE0] cursor-pointer"
            >
              {loading ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <RefreshCw className="w-3.5 h-3.5" />
              )}
              <span>Regenerate</span>
            </button>
          </p>
        </div>
      </div>

      {/* 4 KPI Cards matching IMG_5a8eb5a0 */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="rounded-lg border border-slate-200 bg-white p-4">
          <div className="text-xs font-medium text-slate-500">Images</div>
          <div className="font-display text-3xl font-bold text-slate-900 tabular-nums mt-1">
            {health?.totalImages ?? images.length}
          </div>
          <div className="mt-2 space-y-0.5 text-xs text-slate-500 tabular-nums">
            <div>{health?.missingAnnotations ?? 0} missing annotations</div>
            <div>{health?.nullExamples ?? 0} rejected examples</div>
          </div>
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-4">
          <div className="text-xs font-medium text-slate-500">Annotations</div>
          <div className="font-display text-3xl font-bold text-slate-900 tabular-nums mt-1">
            {health?.totalAnnotations ?? annotations.length}
          </div>
          <div className="mt-2 space-y-0.5 text-xs text-slate-500 tabular-nums">
            <div>{health?.avgPerImage ?? 0} per image (average)</div>
            <div>across {project.classes.length} classes</div>
          </div>
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-4">
          <div className="text-xs font-medium text-slate-500">Average Image Size</div>
          <div className="font-display text-3xl font-bold text-slate-900 tabular-nums mt-1">
            {health?.avgMegapixels ?? 0} mp
          </div>
          <div className="mt-2 space-y-0.5 text-xs text-slate-500 tabular-nums">
            <div>
              from <span className="font-semibold text-[#6927FF]">{health?.minMegapixels ?? 0} mp</span>
            </div>
            <div>
              to <span className="font-semibold text-[#6927FF]">{health?.maxMegapixels ?? 0} mp</span>
            </div>
          </div>
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-4">
          <div className="text-xs font-medium text-slate-500">Median Image Ratio</div>
          <div className="font-display text-3xl font-bold text-slate-900 tabular-nums mt-1">
            {health?.medianWidth || 0}×{health?.medianHeight || 0}
          </div>
          <div className="mt-2 text-xs text-slate-500">
            {health && health.medianWidth === health.medianHeight
              ? 'square aspect'
              : health && health.medianWidth > health.medianHeight
              ? 'landscape aspect'
              : 'portrait aspect'}
          </div>
        </div>
      </div>

      {/* Class Balance Horizontal Teal Bars matching IMG_5a8eb5a0 */}
      <div className="rounded-lg border border-slate-200 bg-white p-5">
        <h2 className="font-display text-base font-bold text-slate-900 mb-4">
          Class Balance
        </h2>
        <div className="space-y-2.5">
          {(health?.classBalance || []).map((item) => {
            const pct = Math.max(4, Math.round((item.count / maxClassCount) * 100));
            return (
              <div
                key={item.name}
                className="grid grid-cols-12 items-center gap-3 text-xs"
              >
                <div className="col-span-4 sm:col-span-3 font-semibold text-[#5B21B6] truncate">
                  {item.name}
                </div>
                <div className="col-span-2 sm:col-span-1 text-right font-mono tabular-nums text-slate-700">
                  {item.count}
                </div>
                <div className="col-span-6 sm:col-span-8 h-2.5 rounded-full bg-slate-100 overflow-hidden">
                  <div
                    className="h-full rounded-full bg-[#14B8A6] transition-all duration-300"
                    style={{ width: `${pct}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Dimension Insights matching IMG_5a8eb5a0 */}
      <div className="rounded-lg border border-slate-200 bg-white p-5">
        <h2 className="font-display text-base font-bold text-slate-900 mb-1">
          Dimension Insights
        </h2>
        <p className="text-xs text-slate-500 mb-4">
          Size distribution across uploaded images (auto-resized to 640×640 during Smart Preprocessing)
        </p>

        <div className="space-y-2.5 max-w-2xl">
          {[
            {
              label: 'small (<400px)',
              val: health?.sizeDistribution.small || 0,
              color: 'bg-[#14B8A6]',
            },
            {
              label: 'medium (400-800px)',
              val: health?.sizeDistribution.medium || 0,
              color: 'bg-[#0EA5A4]',
            },
            {
              label: 'large (800-1024px)',
              val: health?.sizeDistribution.large || 0,
              color: 'bg-[#3B82F6]',
            },
            {
              label: 'jumbo (>1024px)',
              val: health?.sizeDistribution.jumbo || 0,
              color: 'bg-[#EC4899]',
            },
          ].map((row) => (
            <div
              key={row.label}
              className="grid grid-cols-12 items-center gap-3 text-xs"
            >
              <div className="col-span-5 sm:col-span-4 text-slate-600">
                {row.label}
              </div>
              <div className="col-span-2 sm:col-span-1 text-right font-mono tabular-nums text-slate-800">
                {row.val}
              </div>
              <div className="col-span-5 sm:col-span-7 h-2 rounded-full bg-slate-100 overflow-hidden">
                <div
                  className={`h-full rounded-full ${row.color}`}
                  style={{
                    width: `${Math.round((row.val / maxSizeCount) * 100)}%`,
                  }}
                />
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Dataset Split Gallery */}
      <div className="rounded-lg border border-slate-200 bg-white p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <h2 className="font-display text-base font-bold text-slate-900">
            Dataset Split Explorer
          </h2>
          <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
            {(['all', 'train', 'valid', 'test'] as const).map((sp) => (
              <button
                key={sp}
                type="button"
                onClick={() => setSplitFilter(sp)}
                className={`px-3 py-1 text-xs font-medium rounded-md capitalize cursor-pointer ${
                  splitFilter === sp
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {sp}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-3">
          {filteredImages.map((img) => (
            <button
              key={img.id}
              type="button"
              onClick={() => onOpenEditor(img.id)}
              className="text-left rounded-lg border border-slate-200 overflow-hidden hover:border-[#6927FF] transition-colors cursor-pointer"
            >
              <div className="aspect-square bg-slate-100">
                <AuthImage
                  imageId={img.id}
                  alt={img.filename}
                  variant="thumbnail"
                  className="w-full h-full object-cover"
                />
              </div>
              <div className="p-2 bg-white">
                <div className="text-xs font-medium text-slate-800 truncate">
                  {img.filename}
                </div>
                <div className="text-[11px] font-mono text-slate-400">
                  {img.split} · {img.status}
                </div>
              </div>
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
