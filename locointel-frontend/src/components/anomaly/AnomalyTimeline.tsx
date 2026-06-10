"use client";
// ============================================================
//  AnomalyTimeline — Stacked area chart of anomaly scores (Phase 4)
// ============================================================

import { useState, useEffect } from "react";
import {
  AreaChart, Area, XAxis, YAxis, CartesianGrid,
  Tooltip, Legend, ResponsiveContainer,
} from "recharts";
import { AnomalyTimelinePoint } from "@/types";
import { getLocoAnomalyTimeline } from "@/lib/api";
import LoadingSpinner from "@/components/shared/LoadingSpinner";

const SUBSYSTEM_COLORS = {
  thermal:    "#fb923c",
  electrical: "#facc15",
  braking:    "#c084fc",
  traction:   "#34d399",
};

interface Props { locoid: string; hours?: number }

const CustomTooltip = ({ active, payload, label }: any) => {
  if (!active || !payload?.length) return null;
  return (
    <div className="bg-slate-900 border border-slate-700 rounded-lg p-3 text-xs shadow-xl">
      <p className="text-slate-400 mb-2">
        {new Date(label).toLocaleString("en-IN", { month: "short", day: "2-digit", hour: "2-digit", minute: "2-digit", hour12: false })}
      </p>
      {payload.map((p: any) => (
        <div key={p.dataKey} className="flex items-center gap-2 mb-1">
          <span className="w-2 h-2 rounded-full" style={{ background: p.color }} />
          <span className="text-slate-400 capitalize">{p.dataKey}:</span>
          <span className="font-bold" style={{ color: p.color }}>{(p.value * 100).toFixed(1)}%</span>
        </div>
      ))}
    </div>
  );
};

export default function AnomalyTimeline({ locoid, hours = 24 }: Props) {
  const [data,    setData]    = useState<AnomalyTimelinePoint[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    getLocoAnomalyTimeline(locoid, hours)
      .then(r => setData(r.timeline))
      .catch(console.error)
      .finally(() => setLoading(false));
  }, [locoid, hours]);

  if (loading) return <div className="h-40 flex items-center justify-center"><LoadingSpinner text="Loading timeline..." /></div>;

  if (!data.length) return (
    <div className="h-40 flex items-center justify-center text-slate-500 text-sm">
      No anomaly data for this loco
    </div>
  );

  // Flatten subsystem_scores into top-level for recharts
  const chartData = data.map(d => ({
    timestamp:  d.timestamp,
    thermal:    d.subsystem_scores.thermal,
    electrical: d.subsystem_scores.electrical,
    braking:    d.subsystem_scores.braking,
    traction:   d.subsystem_scores.traction,
  }));

  return (
    <ResponsiveContainer width="100%" height={180}>
      <AreaChart data={chartData} margin={{ top: 4, right: 8, left: -24, bottom: 0 }}>
        <defs>
          {Object.entries(SUBSYSTEM_COLORS).map(([key, color]) => (
            <linearGradient key={key} id={`grad-${key}`} x1="0" y1="0" x2="0" y2="1">
              <stop offset="5%"  stopColor={color} stopOpacity={0.4} />
              <stop offset="95%" stopColor={color} stopOpacity={0.05} />
            </linearGradient>
          ))}
        </defs>
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
        <XAxis
          dataKey="timestamp"
          tickFormatter={t => new Date(t).toLocaleTimeString("en-IN", { hour: "2-digit", minute: "2-digit", hour12: false })}
          tick={{ fill: "#475569", fontSize: 10 }}
          axisLine={false} tickLine={false}
          interval="preserveStartEnd"
        />
        <YAxis domain={[0, 1]} tickFormatter={v => `${(v * 100).toFixed(0)}%`}
          tick={{ fill: "#475569", fontSize: 10 }} axisLine={false} tickLine={false} />
        <Tooltip content={<CustomTooltip />} />
        <Legend wrapperStyle={{ fontSize: 11 }}
          formatter={(v) => <span style={{ color: "#94a3b8", textTransform: "capitalize" }}>{v}</span>} />
        {Object.entries(SUBSYSTEM_COLORS).map(([key, color]) => (
          <Area key={key} type="monotone" dataKey={key}
            stroke={color} strokeWidth={1.5}
            fill={`url(#grad-${key})`}
            stackId="1" connectNulls />
        ))}
      </AreaChart>
    </ResponsiveContainer>
  );
}
