"use client";
// ============================================================
//  LocoIntel — FleetMap.tsx
//  Interactive fleet map using Leaflet + React-Leaflet
//  Shows all locos as color-coded markers by health status
//  Click → shows loco popup with health + route
// ============================================================

import { useEffect, useRef, useState } from "react";
import { LocoOverview, RoutePoint } from "@/types";
import { STATUS_COLORS } from "@/lib/health";
import { getLocoRoute } from "@/lib/api";

interface FleetMapProps {
  locos:            LocoOverview[];
  selectedLocoid:   string | null;
  onSelectLoco:     (locoid: string) => void;
}

// Dynamically import Leaflet (SSR-safe)
export default function FleetMap({ locos, selectedLocoid, onSelectLoco }: FleetMapProps) {
  const mapRef     = useRef<any>(null);
  const mapDivRef  = useRef<HTMLDivElement>(null);
  const markersRef = useRef<Record<string, any>>({});
  const routeRef   = useRef<any>(null);
  const [mapReady, setMapReady] = useState(false);

  // ── Initialize Leaflet map ─────────────────────────────────
  useEffect(() => {
    if (mapRef.current || !mapDivRef.current) return;

    const init = async () => {
      const L = (await import("leaflet")).default;
      await import("leaflet/dist/leaflet.css");

      const map = L.map(mapDivRef.current!, {
        center: [22.5, 82.0],    // Central India (loco operating region)
        zoom:   6,
        zoomControl: true,
      });

      // Dark tile layer (Carto Dark Matter)
      L.tileLayer(
        "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
        {
          attribution: "© OpenStreetMap © CARTO",
          subdomains:  "abcd",
          maxZoom:     19,
        }
      ).addTo(map);

      mapRef.current = map;
      setMapReady(true);
    };

    init();
    return () => {
      mapRef.current?.remove();
      mapRef.current = null;
    };
  }, []);

  // ── Render / update markers ────────────────────────────────
  useEffect(() => {
    if (!mapReady || !mapRef.current) return;

    const init = async () => {
      const L = (await import("leaflet")).default;
      const map = mapRef.current;

      locos.forEach((loco) => {
        if (!loco.latitude || !loco.longitude) return;

        const color   = STATUS_COLORS[loco.health.status];
        const isSelected = loco.locoid === selectedLocoid;
        const size    = isSelected ? 22 : 16;

        // Custom SVG marker
        const icon = L.divIcon({
          className: "",
          html: `
            <div style="
              width:${size}px; height:${size}px;
              background:${color};
              border-radius:50%;
              border: ${isSelected ? "3px solid white" : "2px solid rgba(255,255,255,0.4)"};
              box-shadow: 0 0 ${isSelected ? "12px" : "6px"} ${color};
              display:flex; align-items:center; justify-content:center;
              transition: all 0.2s;
            ">
              ${loco.speed_kmh > 2 ? `<div style="
                width:0; height:0;
                border-left:4px solid transparent;
                border-right:4px solid transparent;
                border-bottom:7px solid white;
                opacity:0.9;
              "></div>` : `<div style="width:4px;height:4px;background:white;border-radius:50%;"></div>`}
            </div>`,
          iconSize:   [size, size],
          iconAnchor: [size / 2, size / 2],
        });

        const popup = L.popup({ className: "loco-popup" }).setContent(`
          <div style="
            background:#0f172a; color:#e2e8f0;
            padding:12px 14px; border-radius:8px;
            font-family: system-ui, sans-serif; font-size:13px;
            border: 1px solid ${color}40;
            min-width: 180px;
          ">
            <div style="font-weight:700; font-size:14px; color:${color}; margin-bottom:8px;">
              🚂 Loco ${loco.locoid}
            </div>
            <div style="display:grid; gap:4px;">
              <div>Status: <span style="color:${color}; font-weight:600;">${loco.health.status}</span></div>
              <div>Health: <span style="color:#f1f5f9; font-weight:600;">${loco.health.composite.toFixed(1)}</span>/100</div>
              <div>Speed: <span style="color:#7dd3fc;">${loco.speed_kmh.toFixed(1)} km/h</span></div>
              <div>Faults: <span style="color:#fca5a5;">${loco.faultnum}</span></div>
            </div>
            <button
              onclick="window.selectLoco('${loco.locoid}')"
              style="
                margin-top:10px; width:100%;
                background:${color}20; border:1px solid ${color}60;
                color:${color}; padding:5px; border-radius:5px;
                cursor:pointer; font-size:12px; font-weight:600;
              "
            >View Details →</button>
          </div>
        `);

        if (markersRef.current[loco.locoid]) {
          markersRef.current[loco.locoid]
            .setLatLng([loco.latitude, loco.longitude])
            .setIcon(icon);
        } else {
          const marker = L.marker([loco.latitude, loco.longitude], { icon })
            .addTo(map)
            .bindPopup(popup);
          marker.on("click", () => onSelectLoco(loco.locoid));
          markersRef.current[loco.locoid] = marker;
        }
      });
    };

    init();

    // Bridge popup button to React
    (window as any).selectLoco = onSelectLoco;
  }, [locos, mapReady, selectedLocoid, onSelectLoco]);

  // ── Draw route when loco selected ─────────────────────────
  useEffect(() => {
    if (!mapReady || !mapRef.current || !selectedLocoid) return;

    const drawRoute = async () => {
      const L   = (await import("leaflet")).default;
      const map = mapRef.current;

      // Remove previous route
      if (routeRef.current) {
        map.removeLayer(routeRef.current);
        routeRef.current = null;
      }

      try {
        const { points } = await getLocoRoute(selectedLocoid, 6);
        if (points.length < 2) return;

        const latlngs = points.map((p: RoutePoint) => [p.lat, p.lng] as [number, number]);

        routeRef.current = L.polyline(latlngs, {
          color:   "#7dd3fc",
          weight:  3,
          opacity: 0.7,
          dashArray: "6, 4",
        }).addTo(map);

        // Fly to route bounds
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
      {/* Map legend */}
      <div className="absolute bottom-4 left-4 bg-slate-900/90 backdrop-blur border border-slate-700 rounded-lg px-3 py-2 text-xs space-y-1 z-[1000]">
        {(["GOOD", "WARNING", "CRITICAL"] as const).map((s) => (
          <div key={s} className="flex items-center gap-2">
            <span className="w-3 h-3 rounded-full inline-block"
              style={{ background: STATUS_COLORS[s], boxShadow: `0 0 6px ${STATUS_COLORS[s]}` }}
            />
            <span className="text-slate-300">{s}</span>
          </div>
        ))}
        <div className="flex items-center gap-2 pt-1 border-t border-slate-700">
          <span className="text-slate-500">━━</span>
          <span className="text-slate-400">Route (6h)</span>
        </div>
      </div>
    </div>
  );
}
