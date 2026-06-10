"use client";
import { useState } from "react";
import { LocoOverview, HealthStatus } from "@/types";
import { STATUS_COLORS, STATUS_BG, timeAgo } from "@/lib/health";

interface Props {
  locos:          LocoOverview[];
  selectedLocoid: string | null;
  onSelectLoco:   (id: string) => void;
  summary:        { total_locos: number; status_counts: Record<HealthStatus, number>; last_updated: string | null };
}

const STATUS_FILTERS: (HealthStatus | "ALL")[] = ["ALL", "CRITICAL", "WARNING", "GOOD"];

export default function FleetSidebar({ locos, selectedLocoid, onSelectLoco, summary }: Props) {
  const [filter, setFilter] = useState<HealthStatus | "ALL">("ALL");
  const [search, setSearch] = useState("");

  const filtered = locos
    .filter(l => filter === "ALL" || l.health.status === filter)
    .filter(l => !search || l.locoid.toLowerCase().includes(search.toLowerCase()))
    .sort((a, b) => {
      const order = { CRITICAL: 0, WARNING: 1, GOOD: 2 };
      return order[a.health.status] - order[b.health.status];
    });

  return (
    <div className="w-64 h-full bg-slate-950 border-r border-slate-800 flex flex-col">

      {/* Logo / Header */}
      <div className="px-4 py-4 border-b border-slate-800">
        <div className="flex items-center gap-2 mb-1">
          <span className="text-xl">🚂</span>
          <span className="text-white font-bold text-lg tracking-tight">LocoIntel</span>
        </div>
        <div className="text-xs text-slate-500">
          {summary.last_updated ? `Updated ${timeAgo(summary.last_updated)}` : "Loading..."}
        </div>
      </div>

      {/* Fleet Summary */}
      <div className="px-3 py-3 border-b border-slate-800 grid grid-cols-3 gap-2">
        {(["GOOD", "WARNING", "CRITICAL"] as HealthStatus[]).map(s => (
          <div key={s} className="text-center">
            <div className="text-lg font-bold" style={{ color: STATUS_COLORS[s] }}>
              {summary.status_counts?.[s] ?? 0}
            </div>
            <div className="text-xs text-slate-600">{s}</div>
          </div>
        ))}
      </div>

      {/* Search */}
      <div className="px-3 py-2 border-b border-slate-800">
        <input
          value={search}
          onChange={e => setSearch(e.target.value)}
          placeholder="Search loco ID..."
          className="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-1.5
                     text-sm text-slate-300 placeholder-slate-600 outline-none
                     focus:border-sky-500/50 transition-colors"
        />
      </div>

      {/* Status filter */}
      <div className="px-3 py-2 flex gap-1 border-b border-slate-800">
        {STATUS_FILTERS.map(f => (
          <button key={f} onClick={() => setFilter(f)}
            className={`flex-1 text-xs py-1 rounded-md font-medium transition-colors
              ${filter === f
                ? f === "ALL"
                  ? "bg-sky-500/20 text-sky-400"
                  : `text-white`
                : "text-slate-600 hover:text-slate-400"
              }`}
            style={filter === f && f !== "ALL" ? { background: `${STATUS_COLORS[f as HealthStatus]}25`, color: STATUS_COLORS[f as HealthStatus] } : {}}>
            {f === "ALL" ? "All" : f[0] + f.slice(1).toLowerCase()}
          </button>
        ))}
      </div>

      {/* Loco List */}
      <div className="flex-1 overflow-y-auto">
        {filtered.length === 0 ? (
          <div className="text-center text-slate-600 text-sm py-8">No locos found</div>
        ) : filtered.map(loco => (
          <button key={loco.locoid} onClick={() => onSelectLoco(loco.locoid)}
            className={`w-full px-3 py-3 flex items-center gap-3 border-b border-slate-800/50
                        hover:bg-slate-900/60 transition-colors text-left
                        ${selectedLocoid === loco.locoid ? "bg-slate-900/80 border-l-2" : "border-l-2 border-l-transparent"}`}
            style={selectedLocoid === loco.locoid ? { borderLeftColor: STATUS_COLORS[loco.health.status] } : {}}>

            {/* Status dot */}
            <div className="w-2.5 h-2.5 rounded-full flex-shrink-0"
              style={{
                background: STATUS_COLORS[loco.health.status],
                boxShadow: `0 0 6px ${STATUS_COLORS[loco.health.status]}`,
              }} />

            <div className="flex-1 min-w-0">
              <div className="flex items-center justify-between">
                <span className="text-sm font-semibold text-slate-200">{loco.locoid}</span>
                <span className="text-xs font-bold" style={{ color: STATUS_COLORS[loco.health.status] }}>
                  {loco.health.composite.toFixed(0)}
                </span>
              </div>
              <div className="flex items-center justify-between mt-0.5">
                <span className="text-xs text-slate-500">{loco.speed_kmh.toFixed(0)} km/h</span>
                <span className="text-xs text-slate-600">{loco.faultnum} faults</span>
              </div>
            </div>
          </button>
        ))}
      </div>

      {/* Bottom: total count */}
      <div className="px-4 py-2 border-t border-slate-800 text-xs text-slate-600 text-center">
        {summary.total_locos} locomotive{summary.total_locos !== 1 ? "s" : ""} in fleet
      </div>
    </div>
  );
}
