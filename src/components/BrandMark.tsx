export function BrandMark({ className = 'w-7 h-7' }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 32 32"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-hidden="true"
    >
      <rect x="2" y="2" width="28" height="28" rx="8" fill="#6927FF" />
      <path
        d="M10 11.5C10 10.6716 10.6716 10 11.5 10H14.5M22 11.5C22 10.6716 21.3284 10 20.5 10H17.5M10 20.5C10 21.3284 10.6716 22 11.5 22H14.5M22 20.5C22 21.3284 21.3284 22 20.5 22H17.5"
        stroke="white"
        strokeWidth="2"
        strokeLinecap="round"
      />
      <circle cx="16" cy="16" r="3" fill="#D4FF00" />
    </svg>
  );
}

export function AutodistillFlowDiagram({
  baseModel,
  targetModel,
  taskType,
}: {
  baseModel: string;
  targetModel: string;
  taskType: string;
}) {
  const baseNodes = [
    { id: 'Grounding DINO + SAM', label: 'GDINO + SAM', y: 56 },
    { id: 'SAM', label: 'SAM 3 / SlimSAM', y: 150 },
    { id: 'Grounding DINO', label: 'Grounding DINO', y: 244 },
  ];

  const targetNodes = [
    { id: 'YOLOv11n', label: 'YOLOv11n', sub: 'Fastest Edge', y: 38 },
    { id: 'YOLOv11s', label: 'YOLOv11s', sub: 'Balanced', y: 102 },
    { id: 'YOLOv8n', label: 'YOLOv8', sub: taskType === 'instance-segmentation' ? 'Segmentation' : 'Detection', y: 166 },
    { id: 'YOLOv5s', label: 'YOLOv5', sub: 'Legacy Edge', y: 230 },
    { id: 'YOLO-NAS', label: 'YOLO-NAS', sub: 'Quantized', y: 294 },
  ];

  const activeBaseY =
    baseNodes.find((b) => baseModel.toLowerCase().includes(b.id.toLowerCase()))?.y || 56;
  const activeTargetY =
    targetNodes.find((t) => targetModel.toLowerCase().startsWith(t.id.slice(0, 6).toLowerCase()))?.y || 38;

  return (
    <div className="w-full overflow-x-auto">
      <div className="min-w-[680px] rounded-xl border border-slate-200 bg-white p-6">
        <div className="flex items-center justify-between mb-4">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Autodistill Knowledge Transfer Graph
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Zero-shot foundation teacher ({baseModel}) distills labeled training tensors into edge-ready {targetModel}
            </p>
          </div>
          <div className="flex items-center gap-4 text-xs text-slate-500">
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-sm bg-[#6927FF]" />
              Base Teacher
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-sm bg-[#0EA5A4]" />
              Target YOLO
            </span>
          </div>
        </div>

        <svg
          viewBox="0 0 820 330"
          className="w-full h-auto max-h-[260px]"
          role="img"
          aria-label={`Autodistill diagram from ${baseModel} to ${targetModel}`}
        >
          <defs>
            <linearGradient id="distillGradActive" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stopColor="#6927FF" />
              <stop offset="100%" stopColor="#0EA5A4" />
            </linearGradient>
            <linearGradient id="distillGradMuted" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stopColor="#A78BFA" stopOpacity="0.28" />
              <stop offset="100%" stopColor="#5EEAD4" stopOpacity="0.28" />
            </linearGradient>
          </defs>

          {/* Left column caption */}
          <text x="16" y="138" className="fill-[#6927FF] text-[12px] font-bold">
            BASE MODEL
          </text>
          <text x="16" y="156" className="fill-slate-500 text-[10px]">
            Large zero-shot
          </text>
          <text x="16" y="170" className="fill-slate-500 text-[10px]">
            SAM / Prompt labeler
          </text>

          {/* Right column caption */}
          <text x="700" y="138" className="fill-[#0EA5A4] text-[12px] font-bold">
            TARGET MODEL
          </text>
          <text x="700" y="156" className="fill-slate-500 text-[10px]">
            Fast real-time YOLO
          </text>
          <text x="700" y="170" className="fill-slate-500 text-[10px]">
            for edge deployment
          </text>

          {/* Connecting Bezier Curves */}
          {baseNodes.map((b) =>
            targetNodes.map((t) => {
              const isPrimary = b.y === activeBaseY && t.y === activeTargetY;
              const startX = 258;
              const endX = 548;
              const c1 = startX + 130;
              const c2 = endX - 130;
              return (
                <path
                  key={`${b.id}-${t.id}`}
                  d={`M ${startX} ${b.y} C ${c1} ${b.y}, ${c2} ${t.y}, ${endX} ${t.y}`}
                  fill="none"
                  stroke={isPrimary ? 'url(#distillGradActive)' : 'url(#distillGradMuted)'}
                  strokeWidth={isPrimary ? 2.5 : 1.1}
                />
              );
            })
          )}

          {/* Base Model Cards */}
          {baseNodes.map((b) => {
            const isActive = b.y === activeBaseY;
            return (
              <g key={b.id} transform={`translate(132, ${b.y - 34})`}>
                <rect
                  width="126"
                  height="68"
                  rx="8"
                  fill="#FFFFFF"
                  stroke={isActive ? '#6927FF' : '#CBD5E1'}
                  strokeWidth={isActive ? 2 : 1.2}
                  strokeDasharray={isActive ? undefined : '3 3'}
                />
                <text
                  x="63"
                  y="38"
                  textAnchor="middle"
                  className={`text-[12px] font-semibold ${
                    isActive ? 'fill-[#5B21B6]' : 'fill-slate-400'
                  }`}
                >
                  {b.label}
                </text>
              </g>
            );
          })}

          {/* Target Model Cards */}
          {targetNodes.map((t) => {
            const isActive = t.y === activeTargetY;
            return (
              <g key={t.id} transform={`translate(548, ${t.y - 26})`}>
                <rect
                  width="134"
                  height="52"
                  rx="8"
                  fill="#FFFFFF"
                  stroke={isActive ? '#0EA5A4' : '#CBD5E1'}
                  strokeWidth={isActive ? 2 : 1.2}
                  strokeDasharray={isActive ? undefined : '3 3'}
                />
                <text
                  x="67"
                  y="23"
                  textAnchor="middle"
                  className={`text-[12px] font-bold ${
                    isActive ? 'fill-[#0F766E]' : 'fill-slate-400'
                  }`}
                >
                  {isActive ? targetModel : t.label}
                </text>
                <text
                  x="67"
                  y="39"
                  textAnchor="middle"
                  className={`text-[10px] ${
                    isActive ? 'fill-slate-600' : 'fill-slate-400'
                  }`}
                >
                  {t.sub}
                </text>
              </g>
            );
          })}
        </svg>
      </div>
    </div>
  );
}
