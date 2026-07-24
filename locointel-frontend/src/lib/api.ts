import {
  LocoOverview, LocoDetail, HealthTrendPoint,
  RoutePoint, FaultRecord, FleetSummary,
  AnomalyEvent, AnomalyTimelinePoint, SensorAnomalyPoint, FleetAnomalySummary
} from "@/types";

const BASE_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

async function fetchJSON<T>(path: string): Promise<T> {
  const res = await fetch(`${BASE_URL}${path}`, { cache: "no-store" });
  if (!res.ok) throw new Error(`API ${res.status}: ${path}`);
  return res.json();
}

export const getFleet        = () => fetchJSON<{ locos: LocoOverview[]; count: number }>("/api/fleet");
export const getFleetSummary = () => fetchJSON<FleetSummary>("/api/fleet/summary");
export const getLocoDetail   = (id: string) => fetchJSON<LocoDetail>(`/api/loco/${id}`);
export const getHealthTrend  = (id: string, hours = 24) =>
  fetchJSON<{ trend: HealthTrendPoint[]; points: number }>(`/api/loco/${id}/health?hours=${hours}`);
export const getLocoRoute    = (id: string, hours = 6) =>
  fetchJSON<{ points: RoutePoint[]; count: number }>(`/api/loco/${id}/route?hours=${hours}`);
export const getLocoFaults   = (id: string, limit = 20) =>
  fetchJSON<{ faults: FaultRecord[]; count: number }>(`/api/loco/${id}/faults?limit=${limit}`);
export const getAllFaults     = (limit = 50, category?: string) =>
  fetchJSON<{ faults: FaultRecord[]; count: number }>(
    `/api/faults?limit=${limit}${category ? `&category=${category}` : ""}`
  );

// Phase 4 — Anomaly
export const getLocoAnomalyTimeline = (id: string, hours = 24) =>
  fetchJSON<{ timeline: AnomalyTimelinePoint[] }>(`/api/loco/${id}/anomalies?hours=${hours}`);
export const getSensorAnomaly = (id: string, sensor: string) =>
  fetchJSON<{ points: SensorAnomalyPoint[] }>(`/api/loco/${id}/anomalies/sensor?sensor=${sensor}`);
export const getFleetAnomalies = () =>
  fetchJSON<{ anomalies: AnomalyEvent[] }>("/api/anomalies");
export const getFleetAnomalySummary = () =>
  fetchJSON<{ summary: FleetAnomalySummary[] }>("/api/anomalies/summary");
