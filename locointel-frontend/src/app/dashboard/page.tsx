"use client";
// ============================================================
//  LocoIntel — Dashboard Page
//  Layout: Sidebar | Map | Detail Panel
//  Tabs:   Fleet Map | Anomalies | Predictions
// ============================================================

import { useState, useEffect, useCallback } from "react";
import dynamic from "next/dynamic";
import { LocoOverview, FleetSummary } from "@/types";
import { getFleet, getFleetSummary } from "@/lib/api";
import FleetSidebar         from "@/components/map/FleetSidebar";
import LocoDetailPanel      from "@/components/health/LocoDetailPanel";
import AnomalyAlertFeed     from "@/components/anomaly/AnomalyAlertFeed";
import FaultPredictionFeed  from "@/components/predictions/FaultPredictionFeed";
import StatCard             from "@/components/shared/StatCard";
import LoadingSpinner       from "@/components/shared/LoadingSpinner";
import { STATUS_COLORS }    from "@/lib/health";

// Leaflet must be loaded client-side only
const FleetMap = dynamic(() => import("@/components/map/FleetMap"), { ssr: false });

type Tab = "map" | "anomalies" | "predictions";

const REFRESH_MS = 30_000;

export default function Dashboard() {
  const [locos,          setLocos]          = useState<LocoOverview[]>([]);
  const [summary,        setSummary]        = useState<FleetSummary>({ total_locos: 0, status_counts: { GOOD: 0, WARNING: 0, CRITICAL: 0 }, last_updated: null });
  const [selectedLocoid, setSelectedLocoid] = useState<string | null>(null);
  const [tab,            setTab]            = useState<Tab>("map");
  const [loading,        setLoading]        = useState(true);
  const [lastRefresh,    setLastRefresh]    = useState<Date | null>(null);

  const loadFleetData = useCallback(async () => {
    try {
      const [fleetRes, summaryRes] = await Promise.all([getFleet(), getFleetSummary()]);
      setLocos(fleetRes.locos);
      setSummary(summaryRes);
      setLastRefresh(new Date());
    } catch (e) {
      console.error("Fleet data load failed:", e);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadFleetData();
    const interval = setInterval(loadFleetData, REFRESH_MS);
    return () => clearInterval(interval);
  }, [loadFleetData]);

  if (loading) {
    return (
      <div className="h-screen flex items-center justify-center bg-[#020817]">
        <LoadingSpinner text="Loading fleet data..." />
      </div>
    );
  }

  return (
    <div className="h-screen flex flex-col bg-[#020817] overflow-hidden">

      {/* ── Top Navbar ──────────────────────────────────────────── */}
      <header className="flex items-center justify-between px-4 py-2 bg-slate-950 border-b border-slate-800 z-50 flex-shrink-0">
        <div className="flex items-center gap-3">
          <span className="text-xl">🚂</span>
          <span className="text-white font-bold text-base tracking-tight">LocoIntel</span>
          <span className="text-slate-600 text-xs hidden sm:block">Railway Fleet Intelligence</span>
        </div>

        {/* Tabs */}
        <div className="flex gap-1 bg-slate-900 rounded-lg p-1">
          {([
            { id: "map",         label: "🗺 Fleet Map"      },
            { id: "anomalies",   label: "⚡ Anomalies"      },
            { id: "predictions", label: "🔮 Predictions"    },
          ] as { id: Tab; label: string }[]).map(t => (
            <button key={t.id} onClick={() => setTab(t.id)}
              className={`px-3 py-1.5 rounded-md text-xs font-semibold transition-all
                ${tab === t.id
                  ? "bg-sky-500/20 text-sky-400 shadow"
                  : "text-slate-500 hover:text-slate-300"
                }`}>
              {t.label}
            </button>
          ))}
        </div>

        {/* KPI bar */}
        <div className="flex items-center gap-3">
          {(["GOOD", "WARNING", "CRITICAL"] as const).map(s => (
            <div key={s} className="flex items-center gap-1.5 text-xs">
              <span className="w-2 h-2 rounded-full"
                style={{ background: STATUS_COLORS[s], boxShadow: `0 0 6px ${STATUS_COLORS[s]}` }} />
              <span className="text-slate-400">{summary.status_counts[s]}</span>
              <span className="text-slate-600">{s}</span>
            </div>
          ))}
          <div className="text-xs text-slate-600 pl-2 border-l border-slate-800">
            {summary.total_locos} locos
          </div>
          <div className="flex items-center gap-1.5 text-xs text-slate-500">
            <span className="w-1.5 h-1.5 rounded-full bg-green-500 animate-pulse" />
            LIVE
          </div>
        </div>
      </header>

      {/* ── Main Content ─────────────────────────────────────────── */}
      <div className="flex flex-1 overflow-hidden">

        {/* Left Sidebar — hidden on predictions tab to give more space */}
        {tab !== "predictions" && (
          <FleetSidebar
            locos={locos}
            selectedLocoid={selectedLocoid}
            onSelectLoco={setSelectedLocoid}
            summary={summary}
          />
        )}

        {/* Center panel */}
        <div className="flex-1 relative overflow-hidden">
          {tab === "map" && (
            <FleetMap
              locos={locos}
              selectedLocoid={selectedLocoid}
              onSelectLoco={setSelectedLocoid}
            />
          )}
          {tab === "anomalies" && (
            <div className="h-full overflow-auto p-4">
              <AnomalyAlertFeed />
            </div>
          )}
          {tab === "predictions" && (
            <FaultPredictionFeed />
          )}
        </div>

        {/* Right: Loco Detail Panel (map/anomaly tabs only) */}
        {selectedLocoid && tab !== "predictions" && (
          <LocoDetailPanel
            locoid={selectedLocoid}
            onClose={() => setSelectedLocoid(null)}
          />
        )}
      </div>
    </div>
  );
}
