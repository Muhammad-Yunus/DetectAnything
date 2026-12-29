import { useEffect, useMemo, useRef, useState } from 'react';
import {
  CheckCircle2,
  XCircle,
  Loader2,
  Download,
  Square,
  Play,
  Terminal,
  BarChart3,
  Copy,
  Check,
  Search,
  AlertTriangle,
  PowerOff,
} from 'lucide-react';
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
          <g>
            <line
              x1={points[hoverIdx].px}
              y1={padT}
              x2={points[hoverIdx].px}
              y2={height - padB}
              stroke="#6927FF"
              strokeWidth="1"
              strokeDasharray="3 3"
              opacity={0.5}
            />
            <rect
              x={Math.min(width - 110, Math.max(padL, points[hoverIdx].px - 44))}
              y={Math.max(4, points[hoverIdx].py - 30)}
              width={88}
              height={22}
              rx={4}
              fill="#0F172A"
            />
            <text
              x={Math.min(width - 66, Math.max(padL + 44, points[hoverIdx].px))}
              y={Math.max(18, points[hoverIdx].py - 16)}
              textAnchor="middle"
              className="fill-white text-[10px] font-mono tabular-nums"
            >
              E{points[hoverIdx].x}: {points[hoverIdx].y.toFixed(3)}
            </text>
          </g>
        )}
      </svg>
    </div>
  );
}

function isTerminalStatus(status: TrainingRun['status']): boolean {
  return status === 'completed' || status === 'failed' || status === 'terminated';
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
  const [runDetail, setRunDetail] = useState<TrainingRun | null>(null);
  const [epochs, setEpochs] = useState<TrainingEpoch[]>([]);
  const [loading, setLoading] = useState(false);
  const [activeTab, setActiveTab] = useState<'report' | 'logs'>('report');
  const [actionBusy, setActionBusy] = useState<'terminate' | 'resume' | null>(null);
  const [confirmTerminate, setConfirmTerminate] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [actionMessage, setActionMessage] = useState<string | null>(null);
  const [pollTrigger, setPollTrigger] = useState(0);

  // Log console controls
  const [logFilter, setLogFilter] = useState('');
  const [autoScroll, setAutoScroll] = useState(true);
  const [copiedLogs, setCopiedLogs] = useState(false);
  const logContainerRef = useRef<HTMLDivElement | null>(null);
  const finishedNotifiedRef = useRef<string | null>(null);

  const activeRunId =
    selectedRunId && trainingRuns.some((r) => r.id === selectedRunId)
      ? selectedRunId
      : trainingRuns[0]?.id || null;

  useEffect(() => {
    setConfirmTerminate(false);
    setActionError(null);
    setActionMessage(null);
  }, [activeRunId]);

  useEffect(() => {
    if (!activeRunId) return;
    let cancelled = false;
    let timer: number | undefined;

    async function fetchRun() {
      try {
        setLoading((prev) => (epochs.length === 0 && !runDetail ? true : prev));
        const res = await apiFetch<{
          trainingRun: TrainingRun;
          epochs: TrainingEpoch[];
        }>(`/api/training-runs/${activeRunId}`);
        if (cancelled) return;
        setRunDetail(res.trainingRun);
        setEpochs(res.epochs);
        setLoading(false);

        if (!isTerminalStatus(res.trainingRun.status)) {
          finishedNotifiedRef.current = null;
          timer = window.setTimeout(fetchRun, 950);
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
  }, [activeRunId, pollTrigger]);

  const rawLogText = runDetail?.id === activeRunId ? runDetail?.logText || '' : '';
  const logLines = useMemo(() => {
    if (!rawLogText) return [];
    const lines = rawLogText.split('\n');
    const q = logFilter.trim().toLowerCase();
    if (!q) return lines;
    return lines.filter((line) => line.toLowerCase().includes(q));
  }, [rawLogText, logFilter]);

  useEffect(() => {
    if (activeTab === 'logs' && autoScroll && logContainerRef.current) {
      logContainerRef.current.scrollTop = logContainerRef.current.scrollHeight;
    }
  }, [activeTab, autoScroll, logLines.length]);

  async function handleTerminate(runId: string) {
    setActionBusy('terminate');
    setActionError(null);
    setActionMessage(null);
    setConfirmTerminate(false);
    try {
      const res = await apiFetch<{
        ok: boolean;
        wasActive: boolean;
        checkpointSaved: boolean;
        trainingRun: TrainingRun | null;
      }>(`/api/training-runs/${runId}/terminate`, {
        method: 'POST',
        body: JSON.stringify({}),
      });
      if (res.trainingRun) {
        setRunDetail(res.trainingRun);
      }
      setActionMessage(
        res.checkpointSaved
          ? 'Training berhasil dihentikan. Checkpoint terakhir tersimpan — Anda bisa menekan Resume Training kapan saja.'
          : 'Training berhasil dihentikan.'
      );
      setPollTrigger((n) => n + 1);
      await onRunFinished?.();
    } catch (err) {
      setActionError(
        err instanceof Error ? err.message : 'Gagal menghentikan training'
      );
    } finally {
      setActionBusy(null);
    }
  }

  async function handleResume(runId: string) {
    setActionBusy('resume');
    setActionError(null);
    setActionMessage(null);
    try {
      const res = await apiFetch<{
        ok: boolean;
        trainingRun: TrainingRun | null;
      }>(`/api/training-runs/${runId}/resume`, {
        method: 'POST',
        body: JSON.stringify({}),
      });
      if (res.trainingRun) {
        setRunDetail(res.trainingRun);
      }
      finishedNotifiedRef.current = null;
      setActionMessage('Resume Training dimulai. Pantau progres di Report atau Log Training.');
      setPollTrigger((n) => n + 1);
      await onRunFinished?.();
    } catch (err) {
      setActionError(
        err instanceof Error ? err.message : 'Gagal melanjutkan training'
      );
    } finally {
      setActionBusy(null);
    }
  }

  async function handleCopyLogs() {
    if (!rawLogText) return;
    try {
      await navigator.clipboard.writeText(rawLogText);
      setCopiedLogs(true);
      setTimeout(() => setCopiedLogs(false), 1800);
    } catch {
      // Clipboard API may be blocked in restricted contexts
    }
  }

  function handleDownloadLogs(runId: string, versionNumber: number) {
    const content = rawLogText || 'No training logs recorded yet.';
    const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${project.slug}-v${versionNumber}-${runId.slice(0, 8)}.log`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  if (trainingRuns.length === 0) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-12 text-center">
        <h2 className="font-display text-lg font-bold text-slate-900">
          No training runs yet
        </h2>
        <p className="text-sm text-slate-500 mt-1 mb-5">
          Generate a dataset version and start YOLO training to inspect mAP, Precision, Recall, Loss graphs, and live logs.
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
  const isRunInProgress = !isTerminalStatus(activeRun.status);
  const hasCheckpoint =
    Boolean(activeRun.checkpointKey) ||
    Boolean(activeRun.hasLocalCheckpoint) ||
    (activeRun.checkpointEpoch || 0) > 0;
  const canShowResume =
    (activeRun.status === 'failed' || activeRun.status === 'terminated') &&
    activeRun.currentEpoch < activeRun.totalEpochs;
  const isOrphanWarning = isRunInProgress && runDetail?.id === activeRun.id && runDetail.isActive === false;

  const failureKind = activeRun.failureType || (activeRun.status === 'terminated' ? 'terminated' : activeRun.status === 'failed' ? 'error' : null);

  const statusText = (() => {
    if (activeRun.status === 'completed') {
      return activeRun.weightsKey?.endsWith('.pt')
        ? 'Training Complete · best.pt ready'
        : 'Training Complete';
    }
    if (activeRun.status === 'terminated' || failureKind === 'terminated') {
      return `Terminated (${activeRun.currentEpoch}/${activeRun.totalEpochs})`;
    }
    if (activeRun.status === 'failed') {
      return failureKind === 'server_shutdown'
        ? `Failed · Server Shutdown (${activeRun.currentEpoch}/${activeRun.totalEpochs})`
        : `Failed · Error (${activeRun.currentEpoch}/${activeRun.totalEpochs})`;
    }
    return `${activeRun.status}... (${activeRun.currentEpoch}/${activeRun.totalEpochs})`;
  })();

  const statusClass =
    activeRun.status === 'completed'
      ? 'text-[#0EA5A4]'
      : activeRun.status === 'terminated' || failureKind === 'server_shutdown'
      ? 'text-amber-600'
      : activeRun.status === 'failed'
      ? 'text-red-600'
      : 'text-[#6927FF]';

  const mapData = epochs.map((e) => ({ x: e.epoch, y: e.map50 }));
  const boxLossData = epochs.map((e) => ({ x: e.epoch, y: e.boxLoss }));
  const classLossData = epochs.map((e) => ({ x: e.epoch, y: e.classLoss }));
  const objLossData = epochs.map((e) => ({ x: e.epoch, y: e.objectLoss }));
  const thirdLossLabel =
    activeRun.taskType === 'instance-segmentation' ? 'Seg Loss' : 'DFL / Obj Loss';

  const checkpointEpochLabel = activeRun.checkpointEpoch || activeRun.currentEpoch || 0;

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
            const rowFailureType = displayRun.failureType;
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
                  {displayRun.status === 'failed' && rowFailureType === 'server_shutdown' && (
                    <div className="text-[10px] font-semibold text-amber-600 mt-0.5">
                      Server shutdown
                    </div>
                  )}
                  {displayRun.status === 'terminated' && (
                    <div className="text-[10px] font-semibold text-amber-600 mt-0.5">
                      Terminated
                    </div>
                  )}
                </div>
                {displayRun.status === 'completed' ? (
                  <CheckCircle2 className="w-4 h-4 text-[#0EA5A4] shrink-0" />
                ) : displayRun.status === 'terminated' ? (
                  <Square className="w-3.5 h-3.5 text-amber-500 fill-amber-500 shrink-0" />
                ) : displayRun.status === 'failed' && rowFailureType === 'server_shutdown' ? (
                  <PowerOff className="w-4 h-4 text-amber-500 shrink-0" />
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

      {/* Main Report Card with Two Tabs */}
      <div className="lg:col-span-9 space-y-5">
        <div className="rounded-xl border border-slate-200 bg-white p-6 space-y-5">
          {/* Header Row with status, actions & KPIs */}
          <div className="flex flex-col xl:flex-row xl:items-start justify-between gap-5 pb-5 border-b border-slate-100">
            <div className="min-w-0 space-y-2">
              <div className="flex items-center flex-wrap gap-2.5">
                <h1 className="font-display text-xl font-bold text-slate-900">
                  {project.slug}/v{activeVersion?.versionNumber || 1}
                </h1>
                <span className={`text-xs font-mono font-semibold ${statusClass}`}>
                  {statusText}
                </span>
              </div>

              <div className="text-xs text-slate-600 space-y-0.5">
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

              {/* Action Controls: Terminate / Resume */}
              <div className="flex items-center flex-wrap gap-2 pt-1.5">
                {isRunInProgress && (
                  confirmTerminate ? (
                    <div className="inline-flex items-center gap-1.5 rounded-lg border border-red-200 bg-red-50 px-2.5 py-1.5 text-xs">
                      <span className="font-medium text-red-800">
                        Hentikan training?
                      </span>
                      <button
                        type="button"
                        onClick={() => handleTerminate(activeRun.id)}
                        disabled={actionBusy === 'terminate'}
                        className="rounded bg-red-600 hover:bg-red-700 disabled:opacity-60 text-white font-semibold px-2 py-0.5 cursor-pointer"
                      >
                        {actionBusy === 'terminate' ? 'Stopping...' : 'Ya, Hentikan'}
                      </button>
                      <button
                        type="button"
                        onClick={() => setConfirmTerminate(false)}
                        className="rounded border border-slate-200 bg-white hover:bg-slate-50 text-slate-700 font-medium px-2 py-0.5 cursor-pointer"
                      >
                        Batal
                      </button>
                    </div>
                  ) : (
                    <button
                      type="button"
                      onClick={() => setConfirmTerminate(true)}
                      disabled={actionBusy !== null}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-red-200 bg-red-50 hover:bg-red-100 disabled:opacity-50 text-red-700 text-xs font-semibold px-3 py-1.5 transition-colors cursor-pointer"
                    >
                      <Square className="w-3 h-3 fill-current" />
                      <span>Terminate Training</span>
                    </button>
                  )
                )}

                {canShowResume && (
                  <button
                    type="button"
                    onClick={() => handleResume(activeRun.id)}
                    disabled={actionBusy !== null}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-[#6927FF] hover:bg-[#571CE0] disabled:opacity-60 text-white text-xs font-semibold px-3.5 py-1.5 transition-colors cursor-pointer"
                  >
                    {actionBusy === 'resume' ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    ) : (
                      <Play className="w-3.5 h-3.5 fill-current" />
                    )}
                    <span>
                      {hasCheckpoint
                        ? `Resume Training (Epoch ${checkpointEpochLabel}/${activeRun.totalEpochs})`
                        : 'Restart Training'}
                    </span>
                  </button>
                )}

                {activeVersion && (
                  <button
                    type="button"
                    onClick={() => onExportVersion(activeVersion.id)}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 hover:bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-700 cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5" />
                    <span>Export Bundle</span>
                  </button>
                )}
              </div>
            </div>

            {/* 3 KPI Blocks with Vertical Colored Bars */}
            <div className="flex items-center gap-6 sm:gap-8 flex-wrap shrink-0">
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
            </div>
          </div>

          {/* Diagnostic Alerts (Shutdown vs Error vs Orphan vs Action feedback) */}
          {isOrphanWarning && (
            <div className="rounded-lg border border-amber-200 bg-amber-50 px-3.5 py-2.5 text-xs text-amber-900 flex items-start gap-2.5">
              <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-amber-600" />
              <div>
                <div className="font-semibold">
                  Proses worker training tidak aktif di server
                </div>
                <p className="mt-0.5 text-amber-800">
                  Status masih terlihat berjalan, namun tidak ada proses training aktif (kemungkinan server sempat restart). Klik <strong>Terminate Training</strong> untuk membersihkan status atau cek tab <strong>Log Training</strong>.
                </p>
              </div>
            </div>
          )}

          {activeRun.status === 'failed' && failureKind === 'server_shutdown' && (
            <div className="rounded-lg border border-amber-200 bg-amber-50 px-3.5 py-2.5 text-xs text-amber-900 flex items-start gap-2.5">
              <PowerOff className="w-4 h-4 shrink-0 mt-0.5 text-amber-600" />
              <div>
                <div className="font-semibold">
                  Terhenti karena Server Shutdown / Restart
                </div>
                <p className="mt-0.5 text-amber-800">
                  {activeRun.errorMessage ||
                    'Server dimatikan atau restart saat training berlangsung.'}
                </p>
              </div>
            </div>
          )}

          {activeRun.status === 'failed' && failureKind === 'error' && activeRun.errorMessage && (
            <div className="rounded-lg border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs text-red-700 flex items-start gap-2.5">
              <XCircle className="w-4 h-4 shrink-0 mt-0.5 text-red-600" />
              <div>
                <div className="font-semibold">Training Gagal (Error)</div>
                <p className="mt-0.5">{activeRun.errorMessage}</p>
              </div>
            </div>
          )}

          {activeRun.status === 'terminated' && (
            <div className="rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-xs text-slate-700 flex items-start gap-2.5">
              <Square className="w-3.5 h-3.5 shrink-0 mt-0.5 text-amber-600 fill-amber-600" />
              <div>
                <div className="font-semibold text-slate-900">
                  Training Dihentikan (Terminated)
                </div>
                <p className="mt-0.5">
                  {activeRun.errorMessage ||
                    'Training dihentikan secara manual.'}
                </p>
              </div>
            </div>
          )}

          {actionError && (
            <div
              role="alert"
              className="rounded-lg border border-red-200 bg-red-50 px-3.5 py-2 text-xs text-red-700"
            >
              {actionError}
            </div>
          )}

          {actionMessage && (
            <div className="rounded-lg border border-teal-200 bg-teal-50 px-3.5 py-2 text-xs text-teal-800 flex items-center justify-between gap-2">
              <span>{actionMessage}</span>
              <button
                type="button"
                onClick={() => setActionMessage(null)}
                className="font-semibold text-teal-700 shrink-0 cursor-pointer"
              >
                Tutup
              </button>
            </div>
          )}

          {/* Two Tabs: Report Training | Log Training */}
          <div className="flex items-center justify-between gap-3 border-b border-slate-200">
            <div className="flex items-center gap-1 -mb-px">
              <button
                type="button"
                onClick={() => setActiveTab('report')}
                className={`inline-flex items-center gap-1.5 px-4 py-2.5 text-xs font-semibold border-b-2 transition-colors cursor-pointer ${
                  activeTab === 'report'
                    ? 'border-[#6927FF] text-[#6927FF]'
                    : 'border-transparent text-slate-500 hover:text-slate-900'
                }`}
              >
                <BarChart3 className="w-3.5 h-3.5" />
                <span>Report Training</span>
              </button>
              <button
                type="button"
                onClick={() => setActiveTab('logs')}
                className={`inline-flex items-center gap-1.5 px-4 py-2.5 text-xs font-semibold border-b-2 transition-colors cursor-pointer ${
                  activeTab === 'logs'
                    ? 'border-[#6927FF] text-[#6927FF]'
                    : 'border-transparent text-slate-500 hover:text-slate-900'
                }`}
              >
                <Terminal className="w-3.5 h-3.5" />
                <span>Log Training</span>
                {rawLogText && (
                  <span className="ml-1 font-mono text-[10px] text-slate-400 tabular-nums">
                    ({rawLogText.split('\n').length})
                  </span>
                )}
              </button>
            </div>

            {activeTab === 'logs' && isRunInProgress && (
              <span className="inline-flex items-center gap-1.5 text-[11px] font-medium text-[#6927FF] pb-1">
                <Loader2 className="w-3 h-3 animate-spin" />
                <span>Live</span>
              </span>
            )}
          </div>

          {/* Tab 1: Report Training (Charts) */}
          {activeTab === 'report' ? (
            loading && epochs.length === 0 ? (
              <div className="h-64 flex items-center justify-center text-slate-400 text-sm">
                <Loader2 className="w-5 h-5 animate-spin mr-2" />
                Loading training metrics...
              </div>
            ) : (
              <div className="space-y-4">
                <MetricLineChart
                  title="mAP@50"
                  legendLabel="mAP@50"
                  data={mapData}
                  minY={0.0}
                  maxY={1.0}
                  bounded01
                  height={250}
                />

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
              </div>
            )
          ) : (
            /* Tab 2: Log Training Console */
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="relative flex-1 min-w-48 max-w-sm">
                  <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2" />
                  <input
                    type="text"
                    value={logFilter}
                    onChange={(e) => setLogFilter(e.target.value)}
                    placeholder="Filter log (mis. Epoch, error, checkpoint)..."
                    className="w-full rounded-lg border border-slate-200 pl-8 pr-3 py-1.5 text-xs text-slate-700 focus:border-[#6927FF] focus:outline-none"
                  />
                </div>

                <div className="flex items-center gap-2">
                  <label className="inline-flex items-center gap-1.5 text-xs text-slate-600 cursor-pointer select-none">
                    <input
                      type="checkbox"
                      checked={autoScroll}
                      onChange={(e) => setAutoScroll(e.target.checked)}
                      className="rounded border-slate-300 accent-[#6927FF]"
                    />
                    <span>Auto-scroll</span>
                  </label>
                  <button
                    type="button"
                    onClick={handleCopyLogs}
                    disabled={!rawLogText}
                    className="inline-flex items-center gap-1 rounded-lg border border-slate-200 hover:bg-slate-50 disabled:opacity-50 px-2.5 py-1.5 text-xs font-medium text-slate-700 cursor-pointer"
                  >
                    {copiedLogs ? (
                      <Check className="w-3.5 h-3.5 text-emerald-600" />
                    ) : (
                      <Copy className="w-3.5 h-3.5" />
                    )}
                    <span>{copiedLogs ? 'Copied' : 'Copy'}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      handleDownloadLogs(
                        activeRun.id,
                        activeVersion?.versionNumber || 1
                      )
                    }
                    className="inline-flex items-center gap-1 rounded-lg border border-slate-200 hover:bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-slate-700 cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5" />
                    <span>.log</span>
                  </button>
                </div>
              </div>

              <div
                ref={logContainerRef}
                className="rounded-lg bg-[#0F172A] border border-slate-800 p-4 h-[420px] overflow-y-auto font-mono text-[11.5px] leading-relaxed select-text"
              >
                {logLines.length === 0 ? (
                  <div className="text-slate-400 italic">
                    {rawLogText
                      ? 'Tidak ada baris log yang cocok dengan filter.'
                      : 'Belum ada log training tersimpan untuk run ini.'}
                  </div>
                ) : (
                  logLines.map((line, idx) => {
                    const isError =
                      line.includes('[ERROR]') ||
                      /traceback|exception|cuda out of memory/i.test(line);
                    const isWarn =
                      line.includes('[WARN]') ||
                      /shutdown|terminated|warning/i.test(line);
                    const isSuccess =
                      /selesai|complete|checkpoint last\.pt diamankan|disimpan ke storage/i.test(
                        line
                      );
                    const isEpoch = /\bEpoch \d+\/\d+/i.test(line);
                    const colorClass = isError
                      ? 'text-red-400'
                      : isWarn
                      ? 'text-amber-300'
                      : isSuccess
                      ? 'text-teal-300'
                      : isEpoch
                      ? 'text-purple-200'
                      : 'text-slate-300';
                    return (
                      <div key={idx} className={`${colorClass} whitespace-pre-wrap break-words`}>
                        {line}
                      </div>
                    );
                  })
                )}
              </div>
            </div>
          )}
        </div>

        {/* Per-Class Summary Table (shown in Report tab) */}
        {activeTab === 'report' && (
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
        )}
      </div>
    </div>
  );
}
