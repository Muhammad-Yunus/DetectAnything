import { useEffect, useRef, useState } from 'react';
import { CheckCircle2, XCircle, Loader2, Download } from 'lucide-react';
import { apiFetch } from '../lib/api';
import type {
  Project,
  DatasetVersion,
  TrainingRun,
  TrainingEpoch,
  Annotation,
} from '../types';

interface TrainingReportViewProps {
  project: Project;
  versions: DatasetVersion[];
  trainingRuns: TrainingRun[];
  annotations: Annotation[];
  selectedRunId: string | null;
  onSelectRun: (runId: string) => void;
  onExportVersion: (versionId: string) => void;
  onGoToTrain: () => void;
  onRunFinished?: () => Promise<void> | void;
}

function MetricLineChart({
  title,
  legendLabel,
  data,
  minY,
  maxY,
  bounded01 = false,
  height = 220,
}: {
  title: string;
  legendLabel: string;
  data: Array<{ x: number; y: number }>;
  minY: number;
  maxY: number;
  bounded01?: boolean;
  height?: number;
}) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const width = 640;
  const padL = 44;
  const padR = 18;
  const padT = 18;
  const padB = 28;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  let effMinY = minY;
  let effMaxY = maxY;
  if (data.length > 0) {
    const rawMin = Math.min(...data.map((d) => d.y));
    const rawMax = Math.max(...data.map((d) => d.y));
    if (bounded01) {
      effMinY = rawMin < 0.55 ? 0 : Math.max(0, Math.floor(rawMin * 10) / 10 - 0.05);
      effMaxY = 1.0;
    } else {
      const span = Math.max(0.05, rawMax - rawMin);
      const pad = Math.max(0.04, span * 0.15);
      effMinY = Math.max(0, Math.floor((rawMin - pad) * 20) / 20);
      effMaxY = Math.max(effMinY + 0.1, Math.ceil((rawMax + pad) * 20) / 20);
    }
  }

  const maxEpoch = Math.max(1, ...data.map((d) => d.x));
  const spanY = Math.max(0.01, effMaxY - effMinY);

  const points = data.map((d) => {
    const px = padL + (d.x / maxEpoch) * plotW;
    const clampedY = Math.max(effMinY, Math.min(effMaxY, d.y));
    const py = padT + (1 - (clampedY - effMinY) / spanY) * plotH;
    return { px, py, ...d };
  });

  const pathD =
    points.length > 1
      ? points
          .map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.px.toFixed(1)} ${p.py.toFixed(1)}`)
          .join(' ')
      : '';

  const yTicks = 5;
  const xTickValues =
    data.length === 0
      ? []
      : maxEpoch <= 5
      ? Array.from({ length: maxEpoch + 1 }, (_, i) => i)
      : Array.from({ length: 6 }, (_, i) => Math.round((maxEpoch * i) / 5));

  return (
    <div className="rounded-lg border border-slate-200 bg-white p-4">
      <div className="flex items-center justify-between mb-2">
        <span className="font-display text-xs font-bold text-slate-900">
          {title}
        </span>
        <span className="inline-flex items-center gap-1.5 text-[11px] text-slate-600">
          <span className="w-5 h-2 rounded-xs bg-[#5B21B6]" />
          <span>{legendLabel}</span>
        </span>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-auto overflow-visible"
        onMouseLeave={() => setHoverIdx(null)}
      >
        {/* Horizontal Gridlines */}
        {Array.from({ length: yTicks + 1 }).map((_, idx) => {
          const val = effMinY + (spanY * idx) / yTicks;
          const yPos = padT + (1 - idx / yTicks) * plotH;
          return (
            <g key={idx}>
              <line
                x1={padL}
                y1={yPos}
                x2={width - padR}
                y2={yPos}
                stroke="#E2E8F0"
                strokeWidth="1"
              />
              <text
                x={padL - 8}
                y={yPos + 3}
                textAnchor="end"
                className="fill-slate-400 text-[10px] font-mono tabular-nums"
              >
                {val.toFixed(2)}
              </text>
            </g>
          );
        })}

        {/* Vertical Gridlines & Epoch Labels */}
        {xTickValues.map((ep, idx) => {
          const xPos = padL + (ep / maxEpoch) * plotW;
          return (
            <g key={`${ep}-${idx}`}>
              <line
                x1={xPos}
                y1={padT}
                x2={xPos}
                y2={height - padB}
                stroke="#F1F5F9"
                strokeWidth="1"
              />
              <text
                x={xPos}
                y={height - 8}
                textAnchor="middle"
                className="fill-slate-400 text-[10px] font-mono tabular-nums"
              >
                {ep}
              </text>
            </g>
          );
        })}

        {data.length === 0 && (
          <text
            x={padL + plotW / 2}
            y={padT + plotH / 2 + 4}
            textAnchor="middle"
            className="fill-slate-400 text-[11px]"
          >
            No epoch metrics recorded for this run yet
          </text>
        )}

        {/* Data Curve */}
        {pathD && (
          <path
            d={pathD}
            fill="none"
            stroke="#4C1D95"
            strokeWidth="2.2"
            strokeLinejoin="round"
            strokeLinecap="round"
          />
        )}

        {/* Interactive Hover Points */}
        {points.map((p, idx) => (
          <circle
            key={idx}
            cx={p.px}
            cy={p.py}
            r={hoverIdx === idx ? 4.5 : points.length <= 12 ? 3.2 : 2}
            fill={
              hoverIdx === idx
                ? '#6927FF'
                : points.length <= 12
                ? '#4C1D95'
                : 'transparent'
            }
            onMouseEnter={() => setHoverIdx(idx)}
            className="cursor-crosshair"
          />
        ))}

        {hoverIdx !== null && points[hoverIdx] && (
          <g
            transform={`translate(${Math.min(
              width - 110,
              Math.max(padL, points[hoverIdx].px - 45)
            )}, ${Math.max(4, points[hoverIdx].py - 32)})`}
          >
            <rect width="92" height="24" rx="4" fill="#130F26" />
            <text
              x="46"
              y="15"
              textAnchor="middle"
              className="fill-white text-[10px] font-mono tabular-nums"
            >
              Ep {points[hoverIdx].x}: {points[hoverIdx].y.toFixed(3)}
            </text>
          </g>
        )}
      </svg>
      <div className="text-center text-[10px] text-slate-400 -mt-1">
        Epochs
      </div>
    </div>
  );
}

export function TrainingReportView({
  project,
  versions,
  trainingRuns,
  annotations,
  selectedRunId,
  onSelectRun,
  onExportVersion,
  onGoToTrain,
  onRunFinished,
}: TrainingReportViewProps) {
  const activeRunId = selectedRunId || trainingRuns[0]?.id || null;
  const [runDetail, setRunDetail] = useState<TrainingRun | null>(null);
  const [epochs, setEpochs] = useState<TrainingEpoch[]>([]);
  const [loading, setLoading] = useState(false);
  const finishedNotifiedRef = useRef<string | null>(null);

  useEffect(() => {
    if (!activeRunId) return;
    let timer: number | undefined;
    let cancelled = false;
    setRunDetail(null);
    setEpochs([]);

    async function fetchRun() {
      try {
        setLoading((prev) => (epochs.length === 0 ? true : prev));
        const res = await apiFetch<{
          trainingRun: TrainingRun;
          epochs: TrainingEpoch[];
        }>(`/api/training-runs/${activeRunId}`);
        if (cancelled) return;
        setRunDetail(res.trainingRun);
        setEpochs(res.epochs);
        setLoading(false);

        const isTerminal =
          res.trainingRun.status === 'completed' ||
          res.trainingRun.status === 'failed';
        if (!isTerminal) {
          timer = window.setTimeout(fetchRun, 750);
        } else if (finishedNotifiedRef.current !== res.trainingRun.id) {
          finishedNotifiedRef.current = res.trainingRun.id;
          void onRunFinished?.();
        }
      } catch {
        if (!cancelled) setLoading(false);
      }
    }

    void fetchRun();
    return () => {
      cancelled = true;
      if (timer) window.clearTimeout(timer);
    };
  }, [activeRunId]);

  if (trainingRuns.length === 0) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-12 text-center">
        <h2 className="font-display text-lg font-bold text-slate-900">
          No training runs yet
        </h2>
        <p className="text-sm text-slate-500 mt-1 mb-5">
          Generate a dataset version and start YOLO training to inspect mAP, Precision, Recall, and Loss graphs.
        </p>
        <button
          type="button"
          onClick={onGoToTrain}
          className="rounded-lg bg-[#6927FF] hover:bg-[#571CE0] text-white text-sm font-semibold px-5 py-2.5 cursor-pointer"
        >
          Go to Versions & Train
        </button>
      </div>
    );
  }

  const activeRun =
    (runDetail && runDetail.id === activeRunId ? runDetail : null) ||
    trainingRuns.find((r) => r.id === activeRunId) ||
    trainingRuns[0];
  const activeVersion = versions.find((v) => v.id === activeRun.versionId);

  const mapData = epochs.map((e) => ({ x: e.epoch, y: e.map50 }));
  const boxLossData = epochs.map((e) => ({ x: e.epoch, y: e.boxLoss }));
  const classLossData = epochs.map((e) => ({ x: e.epoch, y: e.classLoss }));
  const objLossData = epochs.map((e) => ({ x: e.epoch, y: e.objectLoss }));
  const thirdLossLabel =
    activeRun.taskType === 'instance-segmentation' ? 'Seg Loss' : 'DFL / Obj Loss';

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
      {/* Left VERSIONS Column */}
      <div className="lg:col-span-3 rounded-xl border border-slate-200 bg-white overflow-hidden">
        <div className="bg-[#130F26] text-white px-4 py-2.5 text-xs font-semibold">
          VERSIONS
        </div>
        <div className="divide-y divide-slate-100">
          {trainingRuns.map((run) => {
            const displayRun =
              runDetail && runDetail.id === run.id ? runDetail : run;
            const ver = versions.find((v) => v.id === displayRun.versionId);
            const isSelected = displayRun.id === activeRun.id;
            return (
              <button
                key={displayRun.id}
                type="button"
                onClick={() => onSelectRun(displayRun.id)}
                className={`w-full text-left p-3.5 transition-colors flex items-center justify-between gap-2 cursor-pointer ${
                  isSelected
                    ? 'bg-[#F5F3FF] ring-1 ring-inset ring-[#6927FF]'
                    : 'hover:bg-slate-50'
                }`}
              >
                <div className="min-w-0">
                  <div className="text-xs font-semibold text-slate-900 truncate font-mono">
                    {new Date(displayRun.startedAt)
                      .toISOString()
                      .slice(0, 16)
                      .replace('T', ' ')}
                  </div>
                  <div className="text-[11px] text-slate-500 mt-0.5 tabular-nums">
                    v{ver?.versionNumber || 1} · {displayRun.targetModel}
                  </div>
                </div>
                {displayRun.status === 'completed' ? (
                  <CheckCircle2 className="w-4 h-4 text-[#0EA5A4] shrink-0" />
                ) : displayRun.status === 'failed' ? (
                  <XCircle className="w-4 h-4 text-red-500 shrink-0" />
                ) : (
                  <Loader2 className="w-4 h-4 text-[#6927FF] animate-spin shrink-0" />
                )}
              </button>
            );
          })}
        </div>
      </div>

      {/* Main Report Card */}
      <div className="lg:col-span-9 space-y-5">
        <div className="rounded-xl border border-slate-200 bg-white p-6 space-y-6">
          {/* Header Row with mAP / Precision / Recall bars */}
          <div className="flex flex-col xl:flex-row xl:items-center justify-between gap-6 pb-5 border-b border-slate-100">
            <div>
              <div className="flex items-center gap-3">
                <h1 className="font-display text-xl font-bold text-slate-900">
                  {project.slug}/v{activeVersion?.versionNumber || 1}
                </h1>
                <span
                  className={`text-xs font-mono font-semibold ${
                    activeRun.status === 'completed'
                      ? 'text-[#0EA5A4]'
                      : activeRun.status === 'failed'
                      ? 'text-red-600'
                      : 'text-[#6927FF]'
                  }`}
                >
                  {activeRun.status === 'completed'
                    ? activeRun.weightsKey?.endsWith('.pt')
                      ? 'Training Complete · best.pt ready'
                      : 'Training Complete'
                    : activeRun.status === 'failed'
                    ? 'Training Failed'
                    : `${activeRun.status}... (${activeRun.currentEpoch}/${activeRun.totalEpochs})`}
                </span>
              </div>
              {activeRun.status === 'failed' && activeRun.errorMessage && (
                <div className="mt-2 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
                  {activeRun.errorMessage}
                </div>
              )}
              <div className="text-xs text-slate-600 mt-1.5 space-y-0.5">
                <div>
                  <span className="font-semibold">Model Type:</span>{' '}
                  {activeRun.targetModel}{' '}
                  {activeRun.taskType === 'instance-segmentation'
                    ? 'Instance Segmentation'
                    : 'Object Detection'}
                </div>
                <div>
                  <span className="font-semibold">Teacher Checkpoint:</span>{' '}
                  {activeRun.baseModel} Autodistill
                </div>
              </div>
            </div>

            {/* 3 KPI Blocks with Vertical Colored Bars */}
            <div className="flex items-center gap-6 sm:gap-8 flex-wrap">
              <div className="flex items-center gap-2.5">
                <span className="w-1.5 h-10 rounded-full bg-[#6927FF]" />
                <div>
                  <div className="text-xs font-semibold text-slate-600">mAP</div>
                  <div className="font-mono text-lg font-bold text-slate-900 tabular-nums">
                    {(activeRun.map50 * 100).toFixed(1)}%
                  </div>
                </div>
              </div>

              <div className="flex items-center gap-2.5">
                <span className="w-1.5 h-10 rounded-full bg-[#38BDF8]" />
                <div>
                  <div className="text-xs font-semibold text-slate-600">
                    Precision
                  </div>
                  <div className="font-mono text-lg font-bold text-slate-900 tabular-nums">
                    {(activeRun.precision * 100).toFixed(1)}%
                  </div>
                </div>
              </div>

              <div className="flex items-center gap-2.5">
                <span className="w-1.5 h-10 rounded-full bg-[#F59E0B]" />
                <div>
                  <div className="text-xs font-semibold text-slate-600">
                    Recall
                  </div>
                  <div className="font-mono text-lg font-bold text-slate-900 tabular-nums">
                    {(activeRun.recall * 100).toFixed(1)}%
                  </div>
                </div>
              </div>

              {activeVersion && (
                <button
                  type="button"
                  onClick={() => onExportVersion(activeVersion.id)}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 hover:bg-slate-50 px-3 py-2 text-xs font-semibold text-slate-700 cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" />
                  <span>Export Bundle</span>
                </button>
              )}
            </div>
          </div>

          {loading && epochs.length === 0 ? (
            <div className="h-64 flex items-center justify-center text-slate-400 text-sm">
              <Loader2 className="w-5 h-5 animate-spin mr-2" />
              Loading training metrics...
            </div>
          ) : (
            <>
              {/* Large mAP Chart */}
              <MetricLineChart
                title="mAP@50"
                legendLabel="mAP@50"
                data={mapData}
                minY={0.0}
                maxY={1.0}
                bounded01
                height={250}
              />

              {/* 3 Loss Charts */}
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                <MetricLineChart
                  title="Box Loss"
                  legendLabel="Box Loss"
                  data={boxLossData}
                  minY={0.0}
                  maxY={2.0}
                  height={180}
                />
                <MetricLineChart
                  title="Class Loss"
                  legendLabel="Class Loss"
                  data={classLossData}
                  minY={0.0}
                  maxY={2.5}
                  height={180}
                />
                <MetricLineChart
                  title={thirdLossLabel}
                  legendLabel={thirdLossLabel}
                  data={objLossData}
                  minY={0.0}
                  maxY={2.0}
                  height={180}
                />
              </div>
            </>
          )}
        </div>

        {/* Per-Class Summary Table */}
        <div className="rounded-xl border border-slate-200 bg-white overflow-hidden">
          <div className="px-5 py-3.5 border-b border-slate-100">
            <h2 className="font-display text-sm font-bold text-slate-900">
              Per-Class Distillation Summary
            </h2>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-500 border-b border-slate-200">
                <tr>
                  <th className="py-2.5 px-5 font-semibold">Class</th>
                  <th className="py-2.5 px-4 font-semibold">
                    {project.taskType === 'instance-segmentation'
                      ? 'SAM Prompt'
                      : 'Vision Prompt'}
                  </th>
                  <th className="py-2.5 px-4 font-semibold text-right">Labels</th>
                  <th className="py-2.5 px-5 font-semibold text-right">Est. mAP@50</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 tabular-nums">
                {project.classes.map((cls) => {
                  const count = annotations.filter(
                    (a) => a.className === cls.name
                  ).length;
                  return (
                    <tr key={cls.id} className="hover:bg-slate-50/70">
                      <td className="py-2.5 px-5 font-semibold text-slate-900">
                        {cls.name}
                      </td>
                      <td className="py-2.5 px-4 text-slate-600 font-mono">
                        {cls.prompt || cls.name}
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono text-slate-800">
                        {count}
                      </td>
                      <td className="py-2.5 px-5 text-right font-mono font-semibold text-[#0EA5A4]">
                        {(activeRun.map50 * 100).toFixed(1)}%
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
