"""FastAPI backend and web dashboard for live/forecast telemetry and auditability."""

from __future__ import annotations

from typing import Any, Dict, List
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from .mqtt_security import AuditLogger, validate_command_payload


class TelemetryState(BaseModel):
    z1_temp_c: float = 24.0
    z2_temp_c: float = 24.0
    out_temp_c: float = 26.0
    co2_ppm: float = 450.0
    forecast_10m_c: float = 24.2
    forecast_20m_c: float = 24.5
    forecast_30m_c: float = 24.8
    intake_fan_pct: float = 15.0
    exhaust_fan_pct: float = 15.0
    damper1_deg: float = 20.0
    damper2_deg: float = 20.0
    energy_wh: float = 0.0
    action_reason: str = "System initialized"


def create_app(audit_log_path: str = "logs/audit.jsonl") -> FastAPI:
    app = FastAPI(title="AI-Controlled Building Ventilation System")
    state = TelemetryState()
    audit = AuditLogger(audit_log_path)
    history: List[Dict[str, Any]] = []

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        return """<!DOCTYPE html>
<html><head><title>AI Ventilation Dashboard</title>
<style>body{font-family:system-ui;margin:2rem;background:#0f172a;color:#e2e8f0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:1rem}
.card{background:#1e293b;padding:1rem;border-radius:8px}</style></head>
<body><h1>AI-Controlled Building Ventilation System</h1>
<div class="grid" id="cards">Loading...</div>
<script>
async function refresh(){
  const r = await fetch('/api/state'); const d = await r.json();
  document.getElementById('cards').innerHTML = `
    <div class="card"><h3>Zone 1 / Zone 2</h3><p>${d.z1_temp_c.toFixed(1)}°C / ${d.z2_temp_c.toFixed(1)}°C</p><small>Outdoor: ${d.out_temp_c.toFixed(1)}°C | CO2: ${d.co2_ppm.toFixed(0)} ppm</small></div>
    <div class="card"><h3>Forecast (10/20/30m)</h3><p>${d.forecast_10m_c.toFixed(1)} / ${d.forecast_20m_c.toFixed(1)} / ${d.forecast_30m_c.toFixed(1)} °C</p></div>
    <div class="card"><h3>Actuators</h3><p>Fans: ${d.intake_fan_pct.toFixed(0)}% / ${d.exhaust_fan_pct.toFixed(0)}%</p><small>Dampers: ${d.damper1_deg.toFixed(0)}° / ${d.damper2_deg.toFixed(0)}°</small></div>
    <div class="card"><h3>Energy & Reason</h3><p>${d.energy_wh.toFixed(2)} Wh</p><small>${d.action_reason}</small></div>`;
}
refresh(); setInterval(refresh, 2000);
</script></body></html>"""

    @app.get("/api/state", response_model=TelemetryState)
    def get_state() -> TelemetryState:
        return state

    @app.post("/api/state", response_model=TelemetryState)
    def update_state(new_state: TelemetryState) -> TelemetryState:
        nonlocal state
        state = new_state
        history.append(new_state.model_dump())
        if len(history) > 200:
            history.pop(0)
        return state

    @app.post("/api/command")
    def post_command(cmd: Dict[str, Any]) -> Dict[str, Any]:
        ok, msg = validate_command_payload(cmd)
        audit.record("api", "command", cmd, ok, msg)
        if not ok:
            raise HTTPException(status_code=400, detail=msg)
        state.intake_fan_pct = float(cmd["intake_fan_pct"])
        state.exhaust_fan_pct = float(cmd["exhaust_fan_pct"])
        state.damper1_deg = float(cmd["damper1_deg"])
        state.damper2_deg = float(cmd["damper2_deg"])
        state.action_reason = str(cmd.get("reason", "API command applied"))
        return {"status": "accepted", "reason": state.action_reason}

    return app
