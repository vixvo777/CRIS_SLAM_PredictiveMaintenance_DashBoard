"use client";
// ============================================================
//  AnomalySensorChart — Actual vs Reconstructed sensor chart (Phase 4)
// ============================================================

import { useState, useEffect } from "react";
import {
  ComposedChart, Line, Area, XAxis, YAxis,
  CartesianGrid, Tooltip, Legend, ResponsiveContainer, ReferenceLine,
} from "recharts";
import { SensorAnomalyPoint } from "@/types";
import { getSensorAnomaly } from "@/lib/api";
import LoadingSpinner from "@/components/shared/LoadingSpinner";

interface Props { locoid: string; sensor: string }

const CustomTooltip = ({ active, payload, label }: any) => {
  if (!active || !payload?.length) return null;
  const isAnomaly = payload[0]?.payload?.is_anomaly;
  return (
    <div className={`bg-slate-900 border rounded-lg p-3 text-xs shadow-xl
      ${isAnomaly ? "border-red-500/40" : "border-slate-700"}`}>
      <p className="text-slate-400 mb-2">
        {new Date(label).toLocaleTimeString("en-IN", { hour: "2-digit", minute: "2-digit", hour12: false })}
      </p>
      {payload.map((p: any) => (
        <div key={p.dataKey} className="flex items-center gap-2 mb-1">
          <span className="w-2 h-2 rounded-full" style={{ background: p.color }} />
          <span className="text-slate-400 capitalize">{p.name}:</span>
          <span className="font-bold" style={{ color: p.color }}>{Number(p.value).toFixed(3)}</span>
        </div>
      ))}
      {isAnomaly && <div className="mt-1 text-red-400 font-semibold">⚠ Anomaly Detected</div>}
    </div>
  );
};

export default function AnomalySensorChart({ locoid, sensor }: Props) {
  const [data,    setData]    = useState<SensorAnomalyPoint[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    setLoading(true);
    getSensorAnomaly(locoid, sensor)
      .then(r => setData(r.points))
      .catch(console.error)
      .finally(() => setLoading(false));
  }, [locoid, sensor]);

  if (loading) return <div className="h-40 flex items-center justify-center"><LoadingSpinner text="Loading sensor data..." /></div>;

  if (!data.length) return (
    <div className="h-40 flex items-center justify-center text-slate-500 text-sm">
      No sensor anomaly data available
    </div>
  );

  // Compute anomaly band regions for shading
  const anomalyData = data.map(d => ({
    ...d,
    anomaly_band: d.is_anomaly ? [d.actual, d.reconstructed] : [null, null],
  }));

  const anomalyCount = data.filter(d => d.is_anomaly).length;
  const maxError     = Math.max(...data.map(d => d.error));

  return (
    <div>
      <div className="flex items-center gap-4 mb-2 text-xs">
        <span className="text-slate-500">
          Anomalies: <span className="text-red-400 font-bold">{anomalyCount}</span>/{data.length} points
        </span>
        <span className="text-slate-500">
          Max error: <span className="text-amber-400 font-bold">{maxError.toFixed(4)}</span>
        </span>
      </div>

      <ResponsiveContainer width="100%" height={200}>
        <ComposedChart data={anomalyData} margin={{ top: 4, right: 8, left: -24, bottom: 0 }}>
          <defs>
            <linearGradient id="errorGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="5%"  stopColor="#ef4444" stopOpacity={0.3} />
              <stop offset="95%" stopColor="#ef4444" stopOpacity={0.02} />
            </linearGradient>
          </defs>

          <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
          <XAxis dataKey="timestamp"
            tickFormatter={t => new Date(t).toLocaleTimeString("en-IN", { hour: "2-digit", minute: "2-digit", hour12: false })}
            tick={{ fill: "#475569", fontSize: 10 }} axisLine={false} tickLine={false}
            interval="preserveStartEnd" />
          <YAxis tick={{ fill: "#475569", fontSize: 10 }} axisLine={false} tickLine={false} />
          <Tooltip content={<CustomTooltip />} />
          <Legend wrapperStyle={{ fontSize: 11 }}
            formatter={(v) => <span style={{ color: "#94a3b8" }}>{v}</span>} />

          {/* Reconstruction error area */}
          <Area type="monotone" dataKey="error" name="Error"
            fill="url(#errorGrad)" stroke="#ef444440" strokeWidth={0} connectNulls />

          {/* Reconstructed (expected) value */}
          <Line type="monotone" dataKey="reconstructed" name="Expected"
            stroke="#1cabfe" strokeWidth={1.5} dot={false}
            strokeDasharray="4 3" connectNulls />

          {/* Actual sensor value */}
          <Line type="monotone" dataKey="actual" name="Actual"
            stroke="#0c0c0c" strokeWidth={2} dot={(props: any) => {
              if (!props.payload?.is_anomaly) return <g key={props.key} />;
              return <circle key={props.key} cx={props.cx} cy={props.cy} r={3}
                fill="#ef4444" stroke="#ef4444" strokeWidth={1} />;
            }}
            connectNulls />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}
