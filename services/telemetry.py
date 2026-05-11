"""Mocked product telemetry / status service (read-only)."""
from __future__ import annotations

from datetime import datetime
from dataclasses import dataclass


@dataclass
class ComponentStatus:
    name: str
    status: str  # operational | degraded | outage
    message: str
    updated_at: datetime


# Static snapshot for the demo. In production this would come from a status page API.
_STATUS = {
    "api": ComponentStatus("api", "operational", "All systems normal.", datetime.utcnow()),
    "dashboard": ComponentStatus("dashboard", "operational", "All systems normal.", datetime.utcnow()),
    "sync": ComponentStatus("sync", "degraded", "Elevated sync latency in EU region.", datetime.utcnow()),
    "billing": ComponentStatus("billing", "operational", "All systems normal.", datetime.utcnow()),
}


def get_status(component: str | None = None) -> dict:
    if component:
        s = _STATUS.get(component.lower())
        if not s:
            return {"error": f"Unknown component: {component}"}
        return {"component": s.name, "status": s.status, "message": s.message, "updated_at": s.updated_at.isoformat()}
    return {
        "components": [
            {"name": s.name, "status": s.status, "message": s.message}
            for s in _STATUS.values()
        ]
    }
