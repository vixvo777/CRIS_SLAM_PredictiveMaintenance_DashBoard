"use client";
// ============================================================
//  LocoIntel — FleetMap.tsx
//  Fixed: Leaflet double-init error in React StrictMode
// ============================================================

import { useEffect, useRef, useState } from "react";
import { LocoOverview, RoutePoint } from "@/types";
import { STATUS_COLORS } from "@/lib/health";
import { getLocoRoute } from "@/lib/api";

interface FleetMapProps {
  locos:          LocoOverview[];
  selectedLocoid: string | null;
  onSelectLoco:   (locoid: string) => void;
}

export default function FleetMap({ locos, selectedLocoid, onSelectLoco }: FleetMapProps) {
  const mapRef     = useRef<any>(null);
  const mapDivRef  = useRef<HTMLDivElement>(null);
  const markersRef = useRef<Record<string, any>>({});
  const routeRef   = useRef<any>(null);
  const [mapReady, setMapReady] = useState(false);

  // ── Initialize map ───────────────────────────────────────
  useEffect(() => {
    if (!mapDivRef.current) return;
    // Already initialized — skip (fixes React StrictMode double-mount)
    if (mapRef.current) return;
    // Leaflet sets _leaflet_id on the container div when initialized
    if ((mapDivRef.current as any)._leaflet_id) return;

    let map: any = null;

    const init = async () => {
      const L = (await import("leaflet")).default;
      await import("leaflet/dist/leaflet.css");

      // Double-check after async gap
      if (mapRef.current || (mapDivRef.current as any)?._leaflet_id) return;

      map = L.map(mapDivRef.current!, {
        center: [22.5, 82.0],
        zoom:   6,
        zoomControl: true,
      });

      L.tileLayer(
        "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
        { attribution: "© OpenStreetMap © CARTO", subdomains: "abcd", maxZoom: 19 }
      ).addTo(map);

      mapRef.current = map;
      setMapReady(true);
    };

    init();

    return () => {
      // Cleanup on unmount
      if (mapRef.current) {
        mapRef.current.remove();
        mapRef.current = null;
        markersRef.current = {};
        setMapReady(false);
      }
    };
  }, []);

  // ── Render markers ───────────────────────────────────────
  useEffect(() => {
    if (!mapReady || !mapRef.current) return;

    const update = async () => {
      const L   = (await import("leaflet")).default;
      const map = mapRef.current;

      locos.forEach((loco) => {
        if (!loco.latitude || !loco.longitude) return;

        const color    = STATUS_COLORS[loco.health.status];
        const selected = loco.locoid === selectedLocoid;
        const size     = selected ? 22 : 16;

        const icon = L.divIcon({
          className: "",
          html: `<div style="
            width:${size}px;height:${size}px;
            background:${color};border-radius:50%;
            border:${selected ? "3px solid white" : "2px solid rgba(255,255,255,0.4)"};
            box-shadow:0 0 ${selected ? 12 : 6}px ${color};
            cursor:pointer;
          "></div>`,
          iconSize:   [size, size],
          iconAnchor: [size / 2, size / 2],
        });

        const popupHtml = `
          <div style="background:#0f172a;color:#e2e8f0;padding:12px 14px;
            border-radius:8px;font-family:system-ui,sans-serif;font-size:13px;
            border:1px solid ${color}40;min-width:180px;">
            <div style="font-weight:700;font-size:14px;color:${color};margin-bottom:8px;">
              🚂 Loco ${loco.locoid}
            </div>
            <div>Status: <span style="color:${color};font-weight:600;">${loco.health.status}</span></div>
            <div>Health: <b>${loco.health.composite.toFixed(1)}</b>/100</div>
            <div>Speed: <span style="color:#7dd3fc;">${loco.speed_kmh.toFixed(1)} km/h</span></div>
            <div>Faults: <span style="color:#fca5a5;">${loco.faultnum}</span></div>
            <button onclick="window.__selectLoco('${loco.locoid}')"
              style="margin-top:10px;width:100%;background:${color}20;
              border:1px solid ${color}60;color:${color};padding:5px;
              border-radius:5px;cursor:pointer;font-size:12px;font-weight:600;">
              View Details →
            </button>
          </div>`;

        if (markersRef.current[loco.locoid]) {
          markersRef.current[loco.locoid]
            .setLatLng([loco.latitude, loco.longitude])
            .setIcon(icon);
        } else {
          const marker = L.marker([loco.latitude, loco.longitude], { icon })
            .addTo(map)
            .bindPopup(L.popup({ className: "loco-popup" }).setContent(popupHtml));
          marker.on("click", () => onSelectLoco(loco.locoid));
          markersRef.current[loco.locoid] = marker;
        }
      });
    };

    (window as any).__selectLoco = onSelectLoco;
    update();
  }, [locos, mapReady, selectedLocoid, onSelectLoco]);

  // ── Draw route ───────────────────────────────────────────
  useEffect(() => {
    if (!mapReady || !mapRef.current || !selectedLocoid) return;

    const drawRoute = async () => {
      const L   = (await import("leaflet")).default;
      const map = mapRef.current;

      if (routeRef.current) {
        map.removeLayer(routeRef.current);
        routeRef.current = null;
      }

      try {
        const { points } = await getLocoRoute(selectedLocoid, 72);
        if (points.length < 2) return;
        const latlngs = points.map((p: RoutePoint) => [p.lat, p.lng] as [number, number]);
        routeRef.current = L.polyline(latlngs, {
          color: "#7dd3fc", weight: 3, opacity: 0.7, dashArray: "6,4",
        }).addTo(map);
        map.flyToBounds(routeRef.current.getBounds(), { padding: [40, 40], duration: 1.2 });
      } catch (e) {
        console.error("Route load failed:", e);
      }
    };

    drawRoute();
  }, [selectedLocoid, mapReady]);

  return (
    <div className="relative w-full h-full">
      <div ref={mapDivRef} className="w-full h-full rounded-xl" />
      {/* Legend */}
      <div className="absolute bottom-4 left-4 bg-slate-900/90 backdrop-blur
        border border-slate-700 rounded-lg px-3 py-2 text-xs space-y-1 z-[1000]">
        {(["GOOD", "WARNING", "CRITICAL"] as const).map((s) => (
          <div key={s} className="flex items-center gap-2">
            <span className="w-3 h-3 rounded-full inline-block"
              style={{ background: STATUS_COLORS[s], boxShadow: `0 0 6px ${STATUS_COLORS[s]}` }} />
            <span className="text-slate-300">{s}</span>
          </div>
        ))}
      </div>
      {/* No data message */}
      {mapReady && locos.filter(l => l.latitude && l.longitude).length === 0 && (
        <div className="absolute inset-0 flex items-center justify-center pointer-events-none">
          <div className="bg-slate-900/80 border border-slate-700 rounded-xl px-6 py-4 text-center">
            <div className="text-2xl mb-2">🚂</div>
            <div className="text-slate-300 font-semibold">No GPS data available</div>
            <div className="text-slate-500 text-xs mt-1">Locos may not have latitude/longitude in dataset</div>
          </div>
        </div>
      )}
    </div>
  );
}
