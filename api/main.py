# ============================================================
#  LocoIntel — api/main.py
#  FastAPI backend — Phase 2 + 3 + 4
#
#  Run from project root:
#    python run_api.py
# ============================================================

import sys as _sys, os as _os
_PROJECT_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _PROJECT_ROOT not in _sys.path:
    _sys.path.insert(0, _PROJECT_ROOT)

import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional

from locointel.core.data_store      import store
from locointel.models.anomaly_store import anomaly_store

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
)
logger = logging.getLogger("api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("LocoIntel API starting up...")
    store.load()
    store.start_auto_refresh()
    anomaly_store.load(signal_df=store._signal_df)

    # Fault Prediction Store — must be INSIDE lifespan so signal_df is ready
    try:
        from locointel.models.prediction_store import PredictionStore
        from api import predictions_router as _pr
        _prediction_store = PredictionStore()
        if store._signal_df is not None and not store._signal_df.empty:
            _prediction_store.load(signal_df=store._signal_df)
            logger.info("PredictionStore scored %d rows.", len(store._signal_df))
        else:
            logger.warning("signal_df is None/empty — PredictionStore not scored.")
        _pr._store = _prediction_store
    except Exception as e:
        logger.error("PredictionStore init failed (non-fatal): %s", e)

    yield
    logger.info("LocoIntel API shutting down.")


app = FastAPI(
    title="LocoIntel API",
    description="Railway Locomotive Health Monitoring & Fleet Intelligence",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from api.predictions_router import router as predictions_router
app.include_router(predictions_router)


# ════════════════════════════════════════════════════════════
#  FLEET — Phase 2
# ════════════════════════════════════════════════════════════

@app.get("/api/fleet", tags=["Fleet"])
def get_fleet():
    data = store.get_fleet_health()
    return {"locos": data, "count": len(data)}


@app.get("/api/fleet/summary", tags=["Fleet"])
def get_fleet_summary():
    return store.get_status_summary()


@app.get("/api/loco/{locoid}/route", tags=["Fleet"])
def get_loco_route(locoid: str, hours: int = Query(default=6, ge=1, le=72)):
    route = store.get_loco_route(locoid, hours=hours)
    if not route:
        raise HTTPException(404, f"No route data for loco {locoid}")
    return {"locoid": locoid, "points": route, "count": len(route)}


# ════════════════════════════════════════════════════════════
#  HEALTH SCORE — Phase 3
# ════════════════════════════════════════════════════════════

@app.get("/api/loco/{locoid}", tags=["Health"])
def get_loco_detail(locoid: str):
    latest = store.get_loco_latest(locoid)
    if latest is None:
        raise HTTPException(404, f"Loco {locoid} not found")
    health = {
        "composite":  _sf(latest.get("health_composite")),
        "thermal":    _sf(latest.get("health_thermal")),
        "electrical": _sf(latest.get("health_electrical")),
        "braking":    _sf(latest.get("health_braking")),
        "traction":   _sf(latest.get("health_traction")),
        "status":     str(latest.get("health_status", "GOOD")),
        "degrading":  bool(latest.get("health_degrading", False)),
    }
    sensors = {
        "battery_voltage_V":   _sf(latest.get("xu_battery")),
        "max_motor_temp_C":    _sf(latest.get("xtempmotor1_2")),
        "brake_pressure_bar":  _sf(latest.get("xadrucktr_2")),
        "traction_demand_pct": _sf(latest.get("ltedemand")),
        "speed_kmh":           _sf(latest.get("gpsspeed")),
        "fault_count":         int(latest.get("faultnum", 0) or 0),
        "emergency_brake":     bool(latest.get("mprswemgbk", 0)),
    }
    return {
        "locoid":    locoid,
        "timestamp": str(latest.get("devicetime", "")),
        "latitude":  _sf(latest.get("latitude")),
        "longitude": _sf(latest.get("longitude")),
        "health":    health,
        "sensors":   sensors,
    }


@app.get("/api/loco/{locoid}/health", tags=["Health"])
def get_loco_health_trend(locoid: str, hours: int = Query(default=24, ge=1, le=168)):
    trend = store.get_loco_health_trend(locoid, hours=hours)
    if not trend:
        raise HTTPException(404, f"No health data for loco {locoid}")
    return {"locoid": locoid, "hours": hours, "trend": trend, "points": len(trend)}


@app.get("/api/loco/{locoid}/faults", tags=["Health"])
def get_loco_faults(locoid: str, limit: int = Query(default=20, ge=1, le=200)):
    faults = store.get_fault_history(locoid=locoid, limit=limit)
    return {"locoid": locoid, "faults": faults, "count": len(faults)}


@app.get("/api/faults", tags=["Health"])
def get_all_faults(
    limit:    int           = Query(default=50, ge=1, le=500),
    category: Optional[str] = Query(default=None),
):
    faults = store.get_fault_history(limit=limit)
    if category:
        faults = [f for f in faults if f["fault_category"] == category]
    return {"faults": faults, "count": len(faults)}


# ════════════════════════════════════════════════════════════
#  ANOMALY DETECTION — Phase 4
# ════════════════════════════════════════════════════════════

@app.get("/api/anomalies", tags=["Anomaly"])
def get_fleet_anomalies(limit: int = Query(default=50, ge=1, le=200)):
    try:
        events = anomaly_store.get_top_anomaly_events(limit=limit)
        return {"anomalies": events, "count": len(events), "model_ready": anomaly_store._loaded}
    except Exception as e:
        logger.warning(f"Fleet anomalies error: {e}")
        return {"anomalies": [], "count": 0, "model_ready": False}


@app.get("/api/anomalies/summary", tags=["Anomaly"])
def get_fleet_anomaly_summary():
    try:
        summary = anomaly_store.get_fleet_anomaly_summary()
        return {"summary": summary}
    except Exception as e:
        logger.warning(f"Anomaly summary error: {e}")
        return {"summary": []}


@app.get("/api/loco/{locoid}/anomalies", tags=["Anomaly"])
def get_loco_anomaly_timeline(locoid: str, hours: int = Query(default=24, ge=1, le=168)):
    try:
        timeline = anomaly_store.get_loco_anomaly_timeline(locoid, hours=hours)
        return {"locoid": locoid, "timeline": timeline, "points": len(timeline),
                "model_ready": anomaly_store._loaded}
    except Exception as e:
        logger.warning(f"Anomaly timeline error for {locoid}: {e}")
        return {"locoid": locoid, "timeline": [], "points": 0, "model_ready": False}


@app.get("/api/loco/{locoid}/anomalies/sensor", tags=["Anomaly"])
def get_sensor_anomaly(
    locoid: str,
    sensor: str = Query(..., description="Sensor column name e.g. xu_battery"),
    limit:  int = Query(default=500, ge=50, le=2000),
):
    try:
        points = anomaly_store.get_sensor_anomaly(locoid, sensor, limit=limit)
        return {"locoid": locoid, "sensor": sensor, "points": points,
                "model_ready": anomaly_store._loaded}
    except Exception as e:
        logger.warning(f"Sensor anomaly error for {locoid}/{sensor}: {e}")
        return {"locoid": locoid, "sensor": sensor, "points": [], "model_ready": False}


# ════════════════════════════════════════════════════════════
#  SYSTEM
# ════════════════════════════════════════════════════════════

@app.get("/api/health", tags=["System"])
def api_health():
    summary = store.get_status_summary()
    return {
        "status":        "ok",
        "data_loaded":   store.signal_df is not None,
        "anomaly_ready": anomaly_store._loaded,
        "locos":         summary.get("total_locos", 0),
        "last_updated":  summary.get("last_updated"),
    }


@app.get("/", tags=["System"])
def root():
    return {"message": "LocoIntel API v1.0", "docs": "/docs", "health": "/api/health"}


def _sf(val) -> Optional[float]:
    try:
        f = float(val)
        return round(f, 3) if f == f else None
    except (TypeError, ValueError):
        return None
    
@app.get("/api/debug/anomalies-full")
def debug_anomalies_full():
    import traceback, json, math
    try:
        events = anomaly_store.get_top_anomaly_events(limit=5)
        # Check each field for serialization issues
        for i, e in enumerate(events):
            for k, v in e.items():
                try:
                    json.dumps(v)
                except Exception as ex:
                    return {"ok": False, "event_idx": i, "field": k, "value": str(v), "error": str(ex)}
        return {"ok": True, "events": events}
    except Exception as e:
        return {"ok": False, "error": str(e), "trace": traceback.format_exc()}