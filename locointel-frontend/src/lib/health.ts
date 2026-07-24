// ============================================================
//  LocoIntel — lib/health.ts
//  Health score UI helpers: colors, labels, icons
// ============================================================

import { HealthStatus } from "@/types";

export const STATUS_COLORS: Record<HealthStatus, string> = {
  GOOD:     "#22c55e",   // green-500
  WARNING:  "#f59e0b",   // amber-500
  CRITICAL: "#ef4444",   // red-500
};

export const STATUS_BG: Record<HealthStatus, string> = {
  GOOD:     "bg-green-500/15 text-green-400 border-green-500/30",
  WARNING:  "bg-amber-500/15 text-amber-400 border-amber-500/30",
  CRITICAL: "bg-red-500/15 text-red-400 border-red-500/30",
};

export const STATUS_RING: Record<HealthStatus, string> = {
  GOOD:     "ring-green-500",
  WARNING:  "ring-amber-500",
  CRITICAL: "ring-red-500",
};

export const SUBSYSTEM_COLORS: Record<string, string> = {
  composite:  "#7dd3fc",   // sky-300
  thermal:    "#fb923c",   // orange-400
  electrical: "#facc15",   // yellow-400
  braking:    "#c084fc",   // purple-400
  traction:   "#34d399",   // emerald-400
};

export const SUBSYSTEM_LABELS: Record<string, string> = {
  composite:  "Overall",
  thermal:    "Thermal",
  electrical: "Electrical",
  braking:    "Braking",
  traction:   "Traction",
};

export function scoreToStatus(score: number): HealthStatus {
  if (score >= 80) return "GOOD";
  if (score >= 55) return "WARNING";
  return "CRITICAL";
}

export function scoreColor(score: number): string {
  return STATUS_COLORS[scoreToStatus(score)];
}

// Arc progress (SVG) for the radial gauge
export function arcPath(score: number, r = 52, cx = 64, cy = 64): string {
  const startAngle = -210;
  const sweep      = 240;
  const angle      = startAngle + (score / 100) * sweep;
  const toRad      = (d: number) => (d * Math.PI) / 180;

  const x1 = cx + r * Math.cos(toRad(startAngle));
  const y1 = cy + r * Math.sin(toRad(startAngle));
  const x2 = cx + r * Math.cos(toRad(angle));
  const y2 = cy + r * Math.sin(toRad(angle));
  const largeArc = angle - startAngle > 180 ? 1 : 0;

  return `M ${x1} ${y1} A ${r} ${r} 0 ${largeArc} 1 ${x2} ${y2}`;
}

export function faultCategoryLabel(cat: string): string {
  const map: Record<string, string> = {
    emergency_brake:    "Emergency Brake",
    traction_fault:     "Traction Fault",
    power_fault:        "Power Fault",
    communication_fault:"Communication",
    other:              "Other",
  };
  return map[cat] ?? cat;
}

export function faultCategoryColor(cat: string): string {
  const map: Record<string, string> = {
    emergency_brake:     "#ef4444",
    traction_fault:      "#f97316",
    power_fault:         "#eab308",
    communication_fault: "#8b5cf6",
    other:               "#64748b",
  };
  return map[cat] ?? "#64748b";
}

export function formatTimestamp(ts: string): string {
  try {
    return new Date(ts).toLocaleString("en-IN", {
      day: "2-digit", month: "short", year: "numeric",
      hour: "2-digit", minute: "2-digit", hour12: false,
    });
  } catch {
    return ts;
  }
}

export function timeAgo(ts: string): string {
  const diff = Date.now() - new Date(ts).getTime();
  const min  = Math.floor(diff / 60000);
  if (min < 1)  return "just now";
  if (min < 60) return `${min}m ago`;
  const hr = Math.floor(min / 60);
  if (hr < 24)  return `${hr}h ago`;
  return `${Math.floor(hr / 24)}d ago`;
}
