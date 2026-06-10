"use client";
// ============================================================
//  HealthTrendChart — Multi-line health score chart
//  Shows composite + all 4 subsystems over time
// ============================================================

import {
  LineChart, Line, XAxis, YAxis, CartesianGrid,
  Tooltip, Legend, ResponsiveContainer, ReferenceLine
} from "recharts";
import { HealthTrendPoint } from "@/types";
import { SUBSYSTEM_COLORS, SUBSYSTEM_LABELS } from "@/lib/health";

interface Props {
  data:           HealthTrendPoint[];
  showSubsystems: boolean;
}

const CustomTooltip = ({ active, payload, label }: any) => {
  if (!active || !payload?.length) return null;
  return (
    <div className="bg-slate-900 border border-slate-700 rounded-lg p-3 text-xs shadow-xl">
      <p className="text-slate-400 mb-2">
        {new Date(label).toLocaleString("en-IN", {
          month: "short", day: "2-digit",
          hour: "2-digit", minute: "2-digit", hour12: false
        })}
      </p>
      {payload.map((p: any) => (
        <div key={p.dataKey} className="flex items-center gap-2 mb-1">
          <span className="w-2 h-2 rounded-full" style={{ background: p.color }} />
          <span className="text-slate-400">{SUBSYSTEM_LABELS[p.dataKey] ?? p.dataKey}:</span>
          <span className="font-bold" style={{ color: p.color }}>
            {p.value?.toFixed(1)}
          </span>
        </div>
      ))}
    </div>
  );
};

export default function HealthTrendChart({ data, showSubsystems }: Props) {
  if (!data.length) {
    return (
      <div className="flex items-center justify-center h-48 text-slate-500 text-sm">
        No trend data available
      </div>
    );
  }

  const keys = showSubsystems
    ? ["composite", "thermal", "electrical", "braking", "traction"]
    : ["composite"];

  return (
    <ResponsiveContainer width="100%" height={220}>
      <LineChart data={data} margin={{ top: 4, right: 16, left: -20, bottom: 4 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />

        <XAxis
          dataKey="timestamp"
          tickFormatter={(t) => new Date(t).toLocaleTimeString("en-IN", {
            hour: "2-digit", minute: "2-digit", hour12: false
          })}
          tick={{ fill: "#475569", fontSize: 10 }}
          axisLine={{ stroke: "#1e293b" }}
          tickLine={false}
          interval="preserveStartEnd"
        />

        <YAxis
          domain={[0, 100]}
          tick={{ fill: "#475569", fontSize: 10 }}
          axisLine={false}
          tickLine={false}
        />

        {/* Warning and Critical thresholds */}
        <ReferenceLine y={80} stroke="#22c55e" strokeDasharray="4 4" strokeOpacity={0.4} />
        <ReferenceLine y={55} stroke="#f59e0b" strokeDasharray="4 4" strokeOpacity={0.4} />

        <Tooltip content={<CustomTooltip />} />

        {showSubsystems && (
          <Legend
            wrapperStyle={{ fontSize: 11, paddingTop: 8 }}
            formatter={(value) => (
              <span style={{ color: "#94a3b8" }}>{SUBSYSTEM_LABELS[value] ?? value}</span>
            )}
          />
        )}

        {keys.map((key) => (
          <Line
            key={key}
            type="monotone"
            dataKey={key}
            stroke={SUBSYSTEM_COLORS[key]}
            strokeWidth={key === "composite" ? 2.5 : 1.5}
            dot={false}
            strokeOpacity={key === "composite" ? 1 : 0.7}
            connectNulls
          />
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
}
