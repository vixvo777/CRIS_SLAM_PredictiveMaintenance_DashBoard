"use client";
// ============================================================
//  LocoDetailPanel — Right-side panel showing full loco detail
//  Health gauges, sensor readings, trend chart, fault list
// ============================================================

import { useState, useEffect } from "react";
import { LocoDetail, HealthTrendPoint, FaultRecord } from "@/types";
import { getLocoDetail, getHealthTrend, getLocoFaults } from "@/lib/api";
import {
  STATUS_BG, STATUS_COLORS, SUBSYSTEM_LABELS,
  faultCategoryLabel, faultCategoryColor, formatTimestamp, timeAgo
} from "@/lib/health";
import HealthGauge from "./HealthGauge";
import HealthTrendChart from "./HealthTrendChart";

interface Props {
  locoid:   string;
  onClose:  () => void;
}

export default function LocoDetailPanel({ locoid, onClose }: Props) {
  const [detail,   setDetail]   = useState<LocoDetail | null>(null);
  const [trend,    setTrend]    = useState<HealthTrendPoint[]>([]);
  const [faults,   setFaults]   = useState<FaultRecord[]>([]);
  const [hours,    setHours]    = useState(24);
  const [showSubs, setShowSubs] = useState(false);
  const [loading,  setLoading]  = useState(true);
  const [tab,      setTab]      = useState<"health"|"sensors"|"faults">("health");

  useEffect(() => {
    if (!locoid) return;
    setLoading(true);
    Promise.all([
      getLocoDetail(locoid),
      getHealthTrend(locoid, hours),
      getLocoFaults(locoid, 30),
    ]).then(([d, t, f]) => {
      setDetail(d);
      setTrend(t.trend);
      setFaults(f.faults);
      setLoading(false);
    }).catch(() => setLoading(false));
  }, [locoid, hours]);

  if (loading) {
    return (
      <div className="w-96 h-full bg-slate-900 border-l border-slate-800 flex items-center justify-center">
        <div className="text-slate-400 animate-pulse text-sm">Loading loco data...</div>
      </div>
    );
  }

  if (!detail) return null;
  const h = detail.health;
  const s = detail.sensors;

  return (
    <div className="w-96 h-full bg-slate-900 border-l border-slate-800 flex flex-col overflow-hidden">

      {/* Header */}
      <div className="flex items-center justify-between px-4 py-3 border-b border-slate-800">
        <div>
          <div className="flex items-center gap-2">
            <span className="text-lg font-bold text-white">🚂 {locoid}</span>
            <span className={`text-xs font-semibold px-2 py-0.5 rounded-full border ${STATUS_BG[h.status]}`}>
              {h.status}
            </span>
            {h.degrading && (
              <span className="text-xs text-amber-400 animate-pulse">⚠ Degrading</span>
            )}
          </div>
          <div className="text-xs text-slate-500 mt-0.5">
            {detail.latitude?.toFixed(4)}, {detail.longitude?.toFixed(4)} ·{" "}
            {s.speed_kmh?.toFixed(1)} km/h · {timeAgo(detail.timestamp)}
          </div>
        </div>
        <button onClick={onClose}
          className="text-slate-500 hover:text-white w-7 h-7 rounded-full hover:bg-slate-800 flex items-center justify-center text-lg">
          ×
        </button>
      </div>

      {/* Tabs */}
      <div className="flex border-b border-slate-800">
        {(["health","sensors","faults"] as const).map((t) => (
          <button key={t} onClick={() => setTab(t)}
            className={`flex-1 py-2 text-xs font-semibold uppercase tracking-wide transition-colors
              ${tab === t
                ? "text-sky-400 border-b-2 border-sky-400 bg-sky-400/5"
                : "text-slate-500 hover:text-slate-300"
              }`}>
            {t}
          </button>
        ))}
      </div>

      {/* Content */}
      <div className="flex-1 overflow-y-auto px-4 py-3 space-y-4">

        {/* ── HEALTH TAB ── */}
        {tab === "health" && (
          <>
            {/* 4 Subsystem gauges */}
            <div className="grid grid-cols-2 gap-3">
              {(["thermal","electrical","braking","traction"] as const).map((sub) => (
                <div key={sub}
                  className="bg-slate-800/50 rounded-xl p-3 flex flex-col items-center border border-slate-700/50">
                  <div className="text-xs text-slate-400 mb-1 font-medium">
                    {SUBSYSTEM_LABELS[sub]}
                  </div>
                  <HealthGauge
                    score={h[sub]}
                    status={h[sub] >= 80 ? "GOOD" : h[sub] >= 55 ? "WARNING" : "CRITICAL"}
                    size={96}
                  />
                </div>
              ))}
            </div>

            {/* Trend chart controls */}
            <div>
              <div className="flex items-center justify-between mb-2">
                <span className="text-xs font-semibold text-slate-400 uppercase tracking-wide">
                  Health Trend
                </span>
                <div className="flex items-center gap-2">
                  <button
                    onClick={() => setShowSubs(!showSubs)}
                    className={`text-xs px-2 py-0.5 rounded border transition-colors
                      ${showSubs
                        ? "bg-sky-500/20 border-sky-500/40 text-sky-400"
                        : "border-slate-700 text-slate-500 hover:text-slate-300"
                      }`}>
                    Subsystems
                  </button>
                  {[6, 24, 48].map((h) => (
                    <button key={h} onClick={() => setHours(h)}
                      className={`text-xs px-2 py-0.5 rounded border transition-colors
                        ${hours === h
                          ? "bg-sky-500/20 border-sky-500/40 text-sky-400"
                          : "border-slate-700 text-slate-500 hover:text-slate-300"
                        }`}>
                      {h}h
                    </button>
                  ))}
                </div>
              </div>
              <div className="bg-slate-800/50 rounded-xl p-3 border border-slate-700/50">
                <HealthTrendChart data={trend} showSubsystems={showSubs} />
              </div>
            </div>
          </>
        )}

        {/* ── SENSORS TAB ── */}
        {tab === "sensors" && (
          <div className="space-y-2">
            {[
              { label: "Battery Voltage",    value: s.battery_voltage_V,   unit: "V",   warn: s.battery_voltage_V != null && (s.battery_voltage_V < 102 || s.battery_voltage_V > 125) },
              { label: "Motor Temperature",  value: s.max_motor_temp_C,    unit: "°C",  warn: (s.max_motor_temp_C ?? 0) > 70 },
              { label: "Brake Pressure",     value: s.brake_pressure_bar,  unit: "bar", warn: (s.brake_pressure_bar ?? 10) < 3.5 },
              { label: "Traction Demand",    value: s.traction_demand_pct, unit: "%",   warn: Math.abs(s.traction_demand_pct ?? 0) > 90 },
              { label: "Speed",              value: s.speed_kmh,           unit: "km/h",warn: false },
              { label: "Fault Count",        value: s.fault_count,         unit: "",    warn: s.fault_count > 0 },
            ].map(({ label, value, unit, warn }) => (
              <div key={label}
                className={`flex items-center justify-between px-3 py-2.5 rounded-lg border
                  ${warn ? "bg-red-500/5 border-red-500/20" : "bg-slate-800/50 border-slate-700/50"}`}>
                <span className="text-sm text-slate-400">{label}</span>
                <span className={`text-sm font-bold ${warn ? "text-red-400" : "text-white"}`}>
                  {value != null ? `${typeof value === "number" ? value.toFixed(1) : value} ${unit}` : "—"}
                </span>
              </div>
            ))}

            {/* Emergency brake alert */}
            {s.emergency_brake && (
              <div className="flex items-center gap-2 px-3 py-2.5 rounded-lg bg-red-500/15 border border-red-500/40">
                <span className="text-red-400 text-lg">🚨</span>
                <span className="text-red-400 font-semibold text-sm">Emergency Brake Active</span>
              </div>
            )}
          </div>
        )}

        {/* ── FAULTS TAB ── */}
        {tab === "faults" && (
          <div className="space-y-2">
            {faults.length === 0 ? (
              <div className="text-slate-500 text-sm text-center py-8">No recent faults</div>
            ) : faults.map((f, i) => (
              <div key={i}
                className="bg-slate-800/50 border border-slate-700/50 rounded-lg p-3 space-y-1">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold px-2 py-0.5 rounded-full"
                    style={{
                      background: `${faultCategoryColor(f.fault_category)}20`,
                      color:       faultCategoryColor(f.fault_category),
                      border:     `1px solid ${faultCategoryColor(f.fault_category)}40`,
                    }}>
                    {faultCategoryLabel(f.fault_category)}
                  </span>
                  <span className="text-xs text-slate-500">
                    {timeAgo(f.fault_time)}
                  </span>
                </div>
                <p className="text-xs text-slate-300 leading-relaxed">{f.fault_text}</p>
                <div className="text-xs text-slate-600">
                  Processor {f.processor_id} · {formatTimestamp(f.fault_time)}
                </div>
              </div>
            ))}
          </div>
        )}

      </div>
    </div>
  );
}
