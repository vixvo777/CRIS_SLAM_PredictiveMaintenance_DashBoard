"""
LocoIntel — Fault Prediction API Endpoints
"""

import sys, os
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import logging
from typing import Any
from fastapi import APIRouter, Query

logger = logging.getLogger(__name__)

_store = None  # injected by main.py lifespan

def _get_store():
    global _store
    if _store is None:
        from locointel.models.prediction_store import PredictionStore
        _store = PredictionStore()
    return _store

router = APIRouter(prefix="/api", tags=["Fault Predictions"])


@router.get("/predictions")
async def get_fleet_predictions() -> dict[str, Any]:
    try:
        store = _get_store()
        if not store.model_ready:
            return {"model_ready": False, "count": 0, "predictions": [],
                    "message": "Fault model not trained. Run python run_train_fault.py."}
        predictions = store.get_fleet_predictions()
        return {"model_ready": True, "count": len(predictions), "predictions": predictions}
    except Exception as exc:
        logger.exception("Error in /api/predictions: %s", exc)
        return {"model_ready": False, "count": 0, "predictions": [], "error": str(exc)}


@router.get("/loco/{locoid}/predictions")
async def get_loco_prediction(locoid: str) -> dict[str, Any]:
    try:
        store = _get_store()
        if not store.model_ready:
            return {"locoid": locoid, "model_ready": False,
                    "message": "Fault model not trained."}
        return store.get_loco_prediction(locoid)
    except Exception as exc:
        logger.exception("Error in /api/loco/%s/predictions: %s", locoid, exc)
        return {"locoid": locoid, "model_ready": False, "error": str(exc)}


@router.get("/loco/{locoid}/predictions/forecast")
async def get_loco_forecast(
    locoid: str,
    days: int = Query(default=7, ge=1, le=30),
) -> dict[str, Any]:
    """7-day fault forecast — multiple predicted fault events per loco."""
    try:
        store = _get_store()
        if not store.model_ready:
            return {"locoid": locoid, "model_ready": False, "forecast": [],
                    "message": "Fault model not trained."}
        forecast = store.get_loco_forecast(locoid)
        return {"locoid": locoid, "model_ready": True,
                "days": days, "event_count": len(forecast), "forecast": forecast}
    except Exception as exc:
        logger.exception("Error in forecast for %s: %s", locoid, exc)
        return {"locoid": locoid, "model_ready": False, "forecast": [], "error": str(exc)}


@router.get("/predictions/forecast")
async def get_fleet_forecast() -> dict[str, Any]:
    """Fleet-wide 7-day forecast — all fault events across all locos."""
    try:
        store = _get_store()
        if not store.model_ready:
            return {"model_ready": False, "forecast": [],
                    "message": "Fault model not trained."}
        predictions = store.get_fleet_predictions()
        all_events  = []
        for p in predictions:
            events = store.get_loco_forecast(p["locoid"])
            all_events.extend(events)
        all_events.sort(key=lambda e: e["probability"], reverse=True)
        return {"model_ready": True, "event_count": len(all_events), "forecast": all_events}
    except Exception as exc:
        logger.exception("Error in fleet forecast: %s", exc)
        return {"model_ready": False, "forecast": [], "error": str(exc)}


@router.get("/loco/{locoid}/predictions/timeline")
async def get_prediction_timeline(
    locoid: str,
    hours: int = Query(default=6, ge=1, le=72),
) -> dict[str, Any]:
    try:
        store = _get_store()
        if not store.model_ready:
            return {"locoid": locoid, "model_ready": False, "timeline": []}
        timeline = store.get_prediction_timeline(locoid, hours=hours)
        return {"locoid": locoid, "model_ready": True,
                "interval_minutes": 5, "hours_requested": hours, "timeline": timeline}
    except Exception as exc:
        logger.exception("Error in timeline for %s: %s", locoid, exc)
        return {"locoid": locoid, "model_ready": False, "timeline": [], "error": str(exc)}