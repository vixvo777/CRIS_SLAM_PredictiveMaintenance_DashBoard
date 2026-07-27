"use client";
// ============================================================
//  AnomalyAlertFeed — Fleet-wide anomaly event list (Phase 4)
// ============================================================

import { useState, useEffect } from "react";
import { AnomalyEvent, FleetAnomalySummary } from "@/types";
import { getFleetAnomalies, getFleetAnomalySummary } from "@/lib/api";
import { timeAgo } from "@/lib/health";
import LoadingSpinner from "@/components/shared/LoadingSpinner";
import AnomalyTimeline from "./AnomalyTimeline";
import AnomalySensorChart from "./AnomalySensorChart";

const SEVERITY_COLORS = { HIGH: "#ef4444", MEDIUM: "#f59e0b", LOW: "#64748b" };
const SUBSYSTEM_ICONS: Record<string, string> = {
  thermal:             "🌡️",
  electrical:          "⚡",
  braking:             "🛑",
  traction:            "⚙️",
  // fault category icons (from anomaly events)
  cooling_fault:       "🌡️",
  power_fault:         "⚡",
  braking_fault:       "🛑",
  traction_fault:      "⚙️",
  emergency_brake:     "🛑",
  pantograph_fault:    "⚡",
  vcb_fault:           "🔌",
  communication_fault: "📡",
  auxiliary_fault:     "🔧",
  speed_sensor_fault:  "📍",
  earth_fault:         "⚠️",
  compressor_fault:    "💨",
  battery_fault:       "🔋",
  fire_alarm:          "🔥",
  other:               "⚠️",
};

const SUBSYSTEM_LABEL: Record<string, string> = {
  thermal:             "Thermal / Cooling",
  electrical:          "Electrical / Power",
  braking:             "Braking System",
  traction:            "Traction System",
  cooling_fault:       "Cooling Fault",
  power_fault:         "Power Fault",
  braking_fault:       "Braking Fault",
  traction_fault:      "Traction Fault",
  emergency_brake:     "Emergency Brake",
  pantograph_fault:    "Pantograph Fault",
  vcb_fault:           "VCB Fault",
  communication_fault: "Comm Fault",
  auxiliary_fault:     "Auxiliary Fault",
  speed_sensor_fault:  "Speed Sensor",
  earth_fault:         "Earth Fault",
  compressor_fault:    "Compressor Fault",
  battery_fault:       "Battery Fault",
  fire_alarm:          "Fire Alarm",
  other:               "Other",
};

export default function AnomalyAlertFeed() {
  const [events,    setEvents]    = useState<AnomalyEvent[]>([]);
  const [summary,   setSummary]   = useState<FleetAnomalySummary[]>([]);
  const [loading,   setLoading]   = useState(true);
  const [selected,  setSelected]  = useState<{ locoid: string; sensor: string } | null>(null);
  const [filterSev, setFilterSev] = useState<"ALL"|"HIGH"|"MEDIUM"|"LOW">("ALL");

  useEffect(() => {
    Promise.all([getFleetAnomalies(), getFleetAnomalySummary()])
      .then(([ev, sum]) => { setEvents(ev.anomalies); setSummary(sum.summary); })
      .catch(console.error)
      .finally(() => setLoading(false));
  }, []);

  if (loading) return <div className="flex items-center justify-center h-64"><LoadingSpinner text="Loading anomalies..." /></div>;

  const filtered = events.filter(e => filterSev === "ALL" || e.severity === filterSev);

  return (
    <div className="max-w-6xl mx-auto space-y-6">

      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-lg font-bold text-black-500/50"> Anomaly Detection</h2>
          <p className="text-xs text-slate-500 mt-0.5">LSTM Autoencoder — reconstruction error based detection</p>
        </div>
        <div className="flex gap-2">
          {(["ALL","HIGH","MEDIUM","LOW"] as const).map(s => (
            <button key={s} onClick={() => setFilterSev(s)}
              className={`text-xs px-3 py-1.5 rounded-lg border font-medium transition-colors
                ${filterSev === s
                  ? "bg-white border-sky-500/40 text-sky-400"
                  : "border-slate-700 text-slate-500 hover:text-slate-300"
                }`}>
              {s}
            </button>
          ))}
        </div>
      </div>

      {/* Fleet anomaly summary cards */}
      {summary.length > 0 && (
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
          {summary.map(s => (
            <div key={s.locoid}
              className="bg-sky-200/30 border border-blue rounded-xl p-3 cursor-pointer hover:border-yellow-600 hover:scale-[1.05] transition-colors"
              onClick={() => setSelected({ locoid: s.locoid, sensor: s.top_sensor })}>
              <div className="text-xs text-slate-500 mb-1">Loco {s.locoid}</div>
              // differnt from health score it is the score after pattern learning 
              <div className="text-xl font-bold text-black">{Math.round(s.max_anomaly_score)}</div>
              <div className="text-xs text-slate-500">anomaly score</div>
              <div className="mt-2 text-xs text-amber-400">{s.anomaly_count_24h} events / 24h</div>
              <div className="text-xs text-slate-500">{SUBSYSTEM_ICONS[s.top_subsystem]} {SUBSYSTEM_LABEL[s.top_subsystem] ?? s.top_subsystem}</div>
            </div>
          ))}
        </div>
      )}

      {/* Anomaly Timeline for selected loco */}
      {selected && (
        <div className="bg-sky-500/10 border border-black-600 rounded-xl p-4">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-sm font-bold text-gray">
              Anomaly Timeline — Loco {selected.locoid}
            </h3>
            <button onClick={() => setSelected(null)}
              className="text-slate-500 hover:text-white text-lg leading-none">×</button>
          </div>
          <AnomalyTimeline locoid={selected.locoid} />
          <div className="mt-4">
            <h4 className="text-xs font-semibold text-slate-400 uppercase tracking-wide mb-2">
              Sensor Reconstruction — {selected.sensor}
            </h4>
            <AnomalySensorChart locoid={selected.locoid} sensor={selected.sensor} />
          </div>
        </div>
      )}

      {/* Event list */}
      <div className="space-y-2">
        <h3 className="text-xs font-semibold text-slate-400 uppercase tracking-wide">
          {filtered.length} Anomaly Events
        </h3>
        {filtered.length === 0 ? (
          <div className="text-center text-slate-600 py-12 text-sm">
            No anomalies found{filterSev !== "ALL" ? ` for severity ${filterSev}` : ""}
          </div>
        ) : filtered.map((e, i) => (
          <div key={i}
            className="transition-all bg-sky-500/10 border border-gray-500/10 rounded-xl px-4 py-3
                       flex items-center gap-4 hover:border-slate-600 hover:scale-[1.01] transition-colors cursor-pointer"
            onClick={() => setSelected({ locoid: e.locoid, sensor: e.sensor })}>

            {/* Severity bar */}
            <div className="w-1 self-stretch rounded-full flex-shrink-0"
              style={{ background: SEVERITY_COLORS[e.severity] }} />

            {/* Subsystem icon */}
            <div className="text-xl flex-shrink-0">{SUBSYSTEM_ICONS[e.subsystem] ?? "🔍"}</div>

            {/* Main info */}
            <div className="flex-1 min-w-0">
              <div className="flex items-center gap-2">
                <span className="text-sm font-semibold text-black">Loco {e.locoid}</span>
                <span className="text-xs px-1.5 py-0.5 rounded font-medium"
                  style={{ background: `${SEVERITY_COLORS[e.severity]}20`, color: SEVERITY_COLORS[e.severity] }}>
                  {e.severity}
                </span>
                <span className="text-xs text-slate-500">{SUBSYSTEM_LABEL[e.subsystem] ?? e.subsystem}</span>
              </div>
              <div className="text-xs text-slate-400 mt-0.5">
                <span className="text-sky-400">{e.sensor_label}</span>
                {" — "}
                Actual: <span className="text-red-500/100 font-medium">{e.actual_value.toFixed(2)}</span>
                {" vs Expected: "}
                <span className="text-slate-400">{e.expected_value.toFixed(2)}</span>
              </div>
            </div>

            {/* Score + time */}
            <div className="text-right flex-shrink-0">
              <div className="text-sm font-bold" style={{ color: SEVERITY_COLORS[e.severity] }}>
                {(e.anomaly_score * 100).toFixed(0)}
              </div>
              <div className="text-xs text-slate-600">{timeAgo(e.timestamp)}</div>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
