"use client";
// ============================================================
//  LocoIntel — FaultPredictionFeed
//  7-day fault forecast dashboard
// ============================================================

import { useState, useEffect, useCallback } from "react";
import LoadingSpinner from "@/components/shared/LoadingSpinner";

const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

// ── Types ─────────────────────────────────────────────────────
interface ForecastEvent {
  locoid: string;
  fault_category: string;
  risk_level: "HIGH" | "MEDIUM" | "LOW";
  probability: number;
  confidence: string;
  forecast_time: string;
  window_label: string;
  hours_ahead: number;
  top_sensors: { sensor: string; impact: number; current_value: number }[];
  shap_explanation: string;
  model_ready: boolean;
}

interface LocoPrediction {
  locoid: string;
  risk_level: "HIGH" | "MEDIUM" | "LOW";
  fault_category: string;
  probability: number;
  confidence: string;
  predicted_in_minutes: number;
  forecast_events: number;
  high_risk_events: number;
  medium_risk_events: number;
  model_ready: boolean;
}

// ── Colours ───────────────────────────────────────────────────
const RISK_COLOR: Record<string, string> = {
  HIGH: "#ef4444", MEDIUM: "#f59e0b", LOW: "#22c55e",
};
const RISK_BG: Record<string, string> = {
  HIGH: "bg-red-500/10 border-red-500/30",
  MEDIUM: "bg-amber-500/10 border-amber-500/30",
  LOW: "bg-green-500/10 border-green-500/30",
};
const FAULT_ICON: Record<string, string> = {
  emergency_brake:     "🛑",
  pantograph_fault:    "⚡",
  vcb_fault:           "🔌",
  traction_fault:      "⚙️",
  power_fault:         "⚡",
  communication_fault: "📡",
  braking_fault:       "🛑",
  cooling_fault:       "🌡️",
  auxiliary_fault:     "🔧",
  speed_sensor_fault:  "📍",
  earth_fault:         "⚠️",
  compressor_fault:    "💨",
  battery_fault:       "🔋",
  fire_alarm:          "🔥",
  other:               "⚠️",
  normal:              "✅",
};
const FAULT_NAME: Record<string, string> = {
  emergency_brake:     "Emergency Brake",
  pantograph_fault:    "Pantograph Fault",
  vcb_fault:           "VCB Fault",
  traction_fault:      "Traction Fault",
  power_fault:         "Power Fault",
  communication_fault: "Comm Fault",
  braking_fault:       "Braking Fault",
  cooling_fault:       "Cooling Fault",
  auxiliary_fault:     "Auxiliary Fault",
  speed_sensor_fault:  "Speed Sensor",
  earth_fault:         "Earth Fault",
  compressor_fault:    "Compressor Fault",
  battery_fault:       "Battery Fault",
  fire_alarm:          "Fire Alarm",
  other:               "Other",
  normal:              "Normal",
};

function pct(p: number) { return `${Math.round(p * 100)}%`; }
function faultLabel(c: string) {
  return `${FAULT_ICON[c] ?? ""} ${FAULT_NAME[c] ?? c}`;
}

// ── Sub-components ────────────────────────────────────────────
function RiskBadge({ level }: { level: string }) {
  return (
    <span className="text-[10px] font-bold px-2 py-0.5 rounded-full border"
      style={{ color: RISK_COLOR[level], borderColor: RISK_COLOR[level], background: `${RISK_COLOR[level]}18` }}>
      {level}
    </span>
  );
}

function ProbBar({ prob, level }: { prob: number; level: string }) {
  return (
    <div className="w-full bg-slate-800 rounded-full h-1.5 mt-1">
      <div className="h-1.5 rounded-full transition-all duration-700"
        style={{ width: pct(Math.max(prob, 0.02)), background: RISK_COLOR[level] }} />
    </div>
  );
}

// ── Forecast event card ───────────────────────────────────────
function ForecastCard({ event, onClick }: { event: ForecastEvent; onClick: () => void }) {
  const hoursText = event.hours_ahead < 24
    ? `In ${event.hours_ahead}h`
    : `In ${Math.round(event.hours_ahead / 24)}d`;

  return (
    <button onClick={onClick}
      className={`w-full text-left p-4 rounded-xl border transition-all hover:brightness-110 hover:scale-[1.01] ${RISK_BG[event.risk_level]}`}>
      <div className="flex items-start justify-between gap-2">
        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2 mb-1">
            <span className="text-base">{FAULT_ICON[event.fault_category] ?? "⚠️"}</span>
            <span className="text-black font-semibold text-sm truncate">
              {FAULT_NAME[event.fault_category] ?? event.fault_category}
            </span>
          </div>
          <div className="text-slate-400 text-xs">Loco {event.locoid}</div>
          <div className="text-slate-500 text-[11px] mt-1">{event.window_label}</div>
        </div>
        <div className="flex flex-col items-end gap-1 flex-shrink-0">
          <RiskBadge level={event.risk_level} />
          <span className="text-xs font-bold" style={{ color: RISK_COLOR[event.risk_level] }}>
            {pct(event.probability)}
          </span>
          <span className="text-[10px] text-slate-500">{hoursText}</span>
        </div>
      </div>
      <ProbBar prob={event.probability} level={event.risk_level} />
      {event.shap_explanation && (
        <p className="text-slate-400 text-[11px] mt-2 leading-relaxed line-clamp-2">
          {event.shap_explanation}
        </p>
      )}
    </button>
  );
}

// ── Detail modal ──────────────────────────────────────────────
function EventDetailModal({ event, onClose }: { event: ForecastEvent; onClose: () => void }) {
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-sm p-4">
      <div className="bg-slate-900 border border-slate-700 rounded-2xl w-full max-w-md shadow-2xl p-6">
        <div className="flex items-start justify-between mb-5">
          <div>
            <div className="text-2xl mb-1">{FAULT_ICON[event.fault_category] ?? "⚠️"}</div>
            <div className="text-white font-bold text-lg">
              {FAULT_NAME[event.fault_category] ?? event.fault_category}
            </div>
            <div className="text-slate-400 text-sm">Loco {event.locoid}</div>
          </div>
          <button onClick={onClose} className="text-slate-500 hover:text-white text-xl">✕</button>
        </div>

        {/* Probability */}
        <div className="flex items-end gap-2 mb-2">
          <span className="text-4xl font-bold" style={{ color: RISK_COLOR[event.risk_level] }}>
            {pct(event.probability)}
          </span>
          <div className="mb-1">
            <RiskBadge level={event.risk_level} />
            <div className="text-slate-500 text-xs mt-1">fault probability</div>
          </div>
        </div>
        <ProbBar prob={event.probability} level={event.risk_level} />

        {/* Timing */}
        <div className="mt-4 p-3 bg-slate-800/60 rounded-lg">
          <div className="text-[10px] text-slate-500 uppercase tracking-wider mb-1">Forecast Window</div>
          <div className="text-white text-sm font-medium">{event.window_label}</div>
          <div className="text-slate-400 text-xs mt-0.5">
            {event.hours_ahead < 24
              ? `${event.hours_ahead} hours from now`
              : `${Math.round(event.hours_ahead / 24)} days from now`}
          </div>
        </div>

        {/* SHAP explanation */}
        {event.shap_explanation && (
          <div className="mt-4 p-3 bg-slate-800/40 rounded-lg text-slate-300 text-xs leading-relaxed">
            💡 {event.shap_explanation}
          </div>
        )}

        {/* Top sensors */}
        {event.top_sensors?.length > 0 && (
          <div className="mt-4">
            <div className="text-[10px] text-slate-500 uppercase tracking-wider mb-2">
              Contributing Sensors
            </div>
            {event.top_sensors.map((s, i) => (
              <div key={i} className="flex justify-between text-xs py-1.5 border-b border-slate-800/50">
                <span className="text-slate-400 truncate max-w-[55%]" title={s.sensor}>{s.sensor}</span>
                <div className="flex gap-3">
                  <span className="text-slate-500">{s.current_value != null ? Number(s.current_value).toFixed(2) : "—"}</span>
                  <span className="font-semibold w-14 text-right"
                    style={{ color: (s.impact ?? 0) >= 0 ? "#ef4444" : "#22c55e" }}>
                       {s.impact != null ? `${s.impact >= 0 ? "+" : ""}${Number(s.impact).toFixed(3)}` : "—"}
                  </span>
                </div>
              </div>
            ))}
          </div>
        )}

        <div className="mt-4 text-[10px] text-slate-600 text-right">
          Confidence: {event.confidence} · Model ready ✓
        </div>
      </div>
    </div>
  );
}

// ── Loco summary pill ─────────────────────────────────────────
function LocoPill({
  p, active, onClick,
}: { p: LocoPrediction; active: boolean; onClick: () => void }) {
  return (
    <button onClick={onClick}
      className={`flex items-center gap-2 px-3 py-1.5 rounded-full border text-xs font-medium transition-all
        ${active
          ? `${RISK_BG[p.risk_level]} text-white`
          : "border-slate-700 text-slate-400 hover:border-slate-500"
        }`}>
      <span className="w-2 h-2 rounded-full flex-shrink-0"
        style={{ background: RISK_COLOR[p.risk_level] }} />
      Loco {p.locoid}
      {p.high_risk_events > 0 && (
        <span className="bg-red-500/20 text-red-400 px-1.5 py-0.5 rounded-full text-[9px] font-bold">
          {p.high_risk_events} HIGH
        </span>
      )}
    </button>
  );
}

// ── Main ──────────────────────────────────────────────────────
export default function FaultPredictionFeed() {
  const [fleet,    setFleet]    = useState<LocoPrediction[]>([]);
  const [forecast, setForecast] = useState<ForecastEvent[]>([]);
  const [loading,  setLoading]  = useState(true);
  const [ready,    setReady]    = useState(true);
  const [selected, setSelected] = useState<ForecastEvent | null>(null);
  const [filter,   setFilter]   = useState<"ALL" | "HIGH" | "MEDIUM" | "LOW">("ALL");
  const [locoFilter, setLocoFilter] = useState<string>("ALL");

  const load = useCallback(async () => {
    try {
      const [fleetRes, forecastRes] = await Promise.all([
        fetch(`${API_BASE}/api/predictions`).then(r => r.json()),
        fetch(`${API_BASE}/api/predictions/forecast`).then(r => r.json()),
      ]);

      if (!fleetRes.model_ready) { setReady(false); return; }
      setFleet(fleetRes.predictions ?? []);
      setForecast(forecastRes.forecast ?? []);
      setReady(true);
    } catch {
      setReady(false);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
    const t = setInterval(load, 60_000);
    return () => clearInterval(t);
  }, [load]);

  const filtered = forecast.filter(e =>
    (filter === "ALL" || e.risk_level === filter) &&
    (locoFilter === "ALL" || e.locoid === locoFilter)
  );

  const counts = {
    HIGH:   forecast.filter(e => e.risk_level === "HIGH").length,
    MEDIUM: forecast.filter(e => e.risk_level === "MEDIUM").length,
    LOW:    forecast.filter(e => e.risk_level === "LOW").length,
  };

  if (loading) return (
    <div className="h-full flex items-center justify-center">
      <LoadingSpinner text="Loading 7-day forecast…" />
    </div>
  );

  if (!ready) return (
    <div className="h-full flex items-center justify-center text-center px-8">
      <div>
        <div className="text-4xl mb-4"></div>
        <div className="text-white font-semibold text-lg mb-2">Fault Model Not Trained</div>
        <div className="text-slate-400 text-sm mb-4">Run the training pipeline first.</div>
        <code className="text-xs bg-slate-800 text-sky-400 px-3 py-2 rounded-lg block">
          python run_train_fault.py
        </code>
      </div>
    </div>
  );

  return (
    <div className="h-full flex flex-col overflow-hidden">

      {/* Header */}
      <div className="px-5 pt-4 pb-3 border-b border-slate-800 flex-shrink-0">
        <div className="flex items-center justify-between mb-3">
          <div>
            <h2 className="text-black font-bold text-base">7-Day Fault Forecast</h2>
            <p className="text-slate-500 text-xs mt-0.5">
              {forecast.length} predicted events across {fleet.length} locomotive{fleet.length !== 1 ? "s" : ""}
            </p>
          </div>
          <div className="flex items-center gap-1.5 text-xs text-slate-500">
            <span className="w-1.5 h-1.5 rounded-full bg-green-500 animate-pulse" />
            Auto-refreshes every 60s
          </div>
        </div>

        {/* KPI row */}
        <div className="grid grid-cols-3 gap-2 mb-3">
          {(["HIGH", "MEDIUM", "LOW"] as const).map(level => (
            <button key={level} onClick={() => setFilter(filter === level ? "ALL" : level)}
              className={`rounded-lg border p-2.5 text-left transition-all hover:brightness-110
                ${filter === level ? RISK_BG[level] : "bg-gradient-to-r from-sky-500/10 to-red-500/0 hover:border-gradient-to-r-slate-800 to-red-500/0"}`}>
              <div className="text-[10px] text-slate-500 uppercase tracking-wider">{level}</div>
              <div className="text-xl font-bold mt-0.5" style={{ color: RISK_COLOR[level] }}>
                {counts[level]}
              </div>
              <div className="text-[9px] text-slate-600">events</div>
            </button>
          ))}
        </div>

        {/* Loco filter pills */}
        {fleet.length > 1 && (
          <div className="flex flex-wrap gap-1.5">
            <button onClick={() => setLocoFilter("ALL")}
              className={`px-3 py-1 rounded-full border text-xs transition-all
                ${locoFilter === "ALL" ? "border-sky-500 text-sky-400 bg-sky-500/10" : "border-slate-700 text-slate-500 hover:border-slate-500"}`}>
              All locos
            </button>
            {fleet.map(p => (
              <LocoPill key={p.locoid} p={p}
                active={locoFilter === p.locoid}
                onClick={() => setLocoFilter(locoFilter === p.locoid ? "ALL" : p.locoid)} />
            ))}
          </div>
        )}
      </div>

      {/* Event list */}
      <div className="flex-1 overflow-y-auto p-4">
        {filtered.length === 0 ? (
          <div className="text-center text-slate-500 text-sm py-16">
            {forecast.length === 0
              ? "No fault events predicted. All systems nominal."
              : `No ${filter !== "ALL" ? filter + " risk " : ""}events${locoFilter !== "ALL" ? ` for Loco ${locoFilter}` : ""}.`
            }
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-3">
            {filtered.map((event, i) => (
              <ForecastCard key={i} event={event} onClick={() => setSelected(event)} />
            ))}
          </div>
        )}
      </div>

      {/* Detail modal */}
      {selected && <EventDetailModal event={selected} onClose={() => setSelected(null)} />}
    </div>
  );
}