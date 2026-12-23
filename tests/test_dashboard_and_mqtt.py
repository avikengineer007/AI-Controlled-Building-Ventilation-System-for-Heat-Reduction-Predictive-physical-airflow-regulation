"""Tests for Phase 6: FastAPI dashboard, command validation, and audit log."""

from fastapi.testclient import TestClient

from src.ventilation.dashboard import create_app
from src.ventilation.mqtt_security import validate_command_payload


def test_validate_command_payload():
    ok, _ = validate_command_payload(
        {"intake_fan_pct": 50, "exhaust_fan_pct": 50, "damper1_deg": 45, "damper2_deg": 45}
    )
    assert ok is True

    bad, _ = validate_command_payload(
        {"intake_fan_pct": 150, "exhaust_fan_pct": 50, "damper1_deg": 45, "damper2_deg": 45}
    )
    assert bad is False


def test_dashboard_endpoints_and_audit_log(tmp_path):
    audit_path = tmp_path / "audit.jsonl"
    app = create_app(str(audit_path))
    client = TestClient(app)

    r_html = client.get("/")
    assert r_html.status_code == 200
    assert "AI-Controlled Building Ventilation System" in r_html.text

    r_cmd = client.post(
        "/api/command",
        json={"intake_fan_pct": 60, "exhaust_fan_pct": 60, "damper1_deg": 70, "damper2_deg": 70, "reason": "test"},
    )
    assert r_cmd.status_code == 200
    assert audit_path.exists()

    r_bad = client.post(
        "/api/command",
        json={"intake_fan_pct": -10, "exhaust_fan_pct": 60, "damper1_deg": 70, "damper2_deg": 70},
    )
    assert r_bad.status_code == 400
