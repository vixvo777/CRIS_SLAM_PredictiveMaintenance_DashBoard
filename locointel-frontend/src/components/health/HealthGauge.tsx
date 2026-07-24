"use client";
// ============================================================
//  HealthGauge — SVG radial gauge for health score
// ============================================================

import { scoreColor, STATUS_COLORS } from "@/lib/health";
import { HealthStatus } from "@/types";

interface HealthGaugeProps {
  score:  number;
  status: HealthStatus;
  label?: string;
  size?:  number;
}

export default function HealthGauge({
  score, status, label = "Health", size = 128
}: HealthGaugeProps) {
  const cx = 64, cy = 64, r = 50;
  const color = STATUS_COLORS[status];

  // Arc: -210° to +30° = 240° sweep
  const toRad   = (d: number) => (d * Math.PI) / 180;
  const startDeg = -210;
  const sweepDeg = 240;
  const endDeg   = startDeg + (score / 100) * sweepDeg;

  const x1 = cx + r * Math.cos(toRad(startDeg));
  const y1 = cy + r * Math.sin(toRad(startDeg));
  const x2 = cx + r * Math.cos(toRad(endDeg));
  const y2 = cy + r * Math.sin(toRad(endDeg));
  const largeArc = endDeg - startDeg > 180 ? 1 : 0;

  // Track arc end points
  const tx1 = cx + r * Math.cos(toRad(startDeg));
  const ty1 = cy + r * Math.sin(toRad(startDeg));
  const tx2 = cx + r * Math.cos(toRad(startDeg + sweepDeg));
  const ty2 = cy + r * Math.sin(toRad(startDeg + sweepDeg));

  return (
    <div className="flex flex-col items-center gap-1">
      <svg width={size} height={size} viewBox="0 0 128 128">
        {/* Glow filter */}
        <defs>
          <filter id={`glow-${status}`} x="-50%" y="-50%" width="200%" height="200%">
            <feGaussianBlur stdDeviation="3" result="coloredBlur" />
            <feMerge>
              <feMergeNode in="coloredBlur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>

        {/* Background track */}
        <path
          d={`M ${tx1} ${ty1} A ${r} ${r} 0 1 1 ${tx2} ${ty2}`}
          fill="white" stroke="#1e293b" strokeWidth="10" strokeLinecap="round"
        />

        {/* Score arc */}
        {score > 0 && (
          <path
            d={`M ${x1} ${y1} A ${r} ${r} 0 ${largeArc} 1 ${x2} ${y2}`}
            fill="none"
            stroke={color}
            strokeWidth="10"
            strokeLinecap="round"
            filter={`url(#glow-${status})`}
            style={{ transition: "all 0.6s ease" }}
          />
        )}

        {/* Score text */}
        <text x="64" y="60" textAnchor="middle"
          fill={color} fontSize="22" fontWeight="700" fontFamily="system-ui">
          {score.toFixed(0)}
        </text>
        <text x="64" y="75" textAnchor="middle"
          fill="#64748b" fontSize="9" fontFamily="system-ui">
          / 100
        </text>
        <text x="64" y="90" textAnchor="middle"
          fill="#94a3b8" fontSize="8" fontFamily="system-ui">
          {status}
        </text>
      </svg>
      <span className="text-xs text-slate-400">{label}</span>
    </div>
  );
}
